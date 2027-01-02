"""Single-sequence serving on the native gfx942 transformer kernels."""

from __future__ import annotations

import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from selkie.rope import RoPESpec
from selkie.serve.engine import BackendChecks, LogitsEngine

from . import _require_platform

if TYPE_CHECKING:
    from selkie.serve.hf_loader import BackendCapability, LoadedHFModel


def available() -> bool:
    if sys.platform == "win32" or not Path("/dev/kfd").exists() or not Path("/usr/bin/hipcc").exists():
        return False
    from .graph_runner import LiveHipGraphDriver
    try:
        with LiveHipGraphDriver() as driver:
            return driver.info()["gcnArchName"].split(":")[0] == "gfx942"
    except (OSError, RuntimeError, subprocess.SubprocessError):
        return False


def validate_checkpoint(raw, names, source, quant):
    from selkie.serve.hf_loader import normalized_text_config, require_full_attention

    text = normalized_text_config(raw)
    require_full_attention(text)
    family = text.get("model_type")
    if family in ("llama", "qwen3", "qwen3_moe"):
        for key in ("use_qk_norm", "qk_norm"):
            if text.get(key, family != "llama") != (family != "llama"):
                raise ValueError(f"Unsupported {key} for {family}")
    if family == "qwen3_moe" or text.get("num_experts"):
        if (text.get("norm_topk_prob", True) is not True or text.get("mlp_only_layers")
                or text.get("decoder_sparse_step", 1) != 1 or text.get("shared_expert_intermediate_size")
                or text.get("num_shared_experts") or text.get("n_shared_experts")
                or text.get("routed_scaling_factor", 1.) != 1. or text.get("scoring_func", "softmax") != "softmax"
                or text.get("topk_method", "greedy") != "greedy" or text.get("n_group", 1) != 1):
            raise ValueError("HIP requires all-sparse routing with normalized softmax top-k and no shared experts")
    for name in names:
        if name.endswith(".bias"):
            raise ValueError(f"HIP does not execute bias tensor {name}")
        if (".qkv_proj." in name or ".gate_up_proj" in name or ".switch_mlp." in name
                or ".experts." in name and not name.split(".experts.", 1)[1].split(".")[0].isdigit()):
            raise ValueError(f"HIP requires separate Q/K/V and per-expert projections, found {name}")


def _tensor_names(directory):
    from selkie.weight_stream import WeightStream
    if (directory / "model.safetensors.index.json").exists() or any(directory.glob("*.safetensors")):
        return WeightStream(directory).entries
    return ()


def accepts_checkpoint(directory, raw, source, quant):
    try:
        validate_checkpoint(raw, _tensor_names(directory), source, quant)
        _checkpoint_shape(directory, 1)
        return True
    except (ValueError, KeyError, TypeError, RuntimeError, OSError):
        return False


def supports_hf_family(family_name: str, quant_format: str = "bf16", *,
                       config=None, tensor_names=()) -> BackendCapability:
    from selkie.serve.hf_loader import BackendCapability, capability, normalize_quant

    formats = None
    if family_name in ("llama", "qwen3", "qwen3_moe"):
        formats = {"bf16", "q4_g64", "fp8_e4m3fnuz", "fp8_e4m3fn"}
        if config is not None or tensor_names:
            try:
                validate_checkpoint({"model_type": family_name, **(config or {})}, tensor_names,
                                    quant_format, quant_format)
            except ValueError as exc:
                return BackendCapability(False, "rocm_hip", family_name, normalize_quant(quant_format),
                                         str(exc), "Try cpu_sme.", ("HIP decoder layout",))
    return capability("rocm_hip", family_name, quant_format, formats,
                      "Fixed gfx942 shapes. Convert E4M3FN to E4M3FNUZ with doubled scales, "
                      "then widen to BF16. Optional runtime Q4 packing.")


@contextmanager
def _bundle_reader(loaded):
    from selkie.numeric import bf16_fence_np

    class Reader:
        def get_tensor_view(self, name):
            if name == "lm_head.weight" and loaded.hf_config.params["tie_word_embeddings"]:
                name = "model.embed_tokens.weight"
            value = loaded._decode(name, entries[name].scheme, planes[name])
            if len(dict(entries[name].parts[0][3])["codes"].shape) == 1:
                value = value.reshape(-1)
            return (bf16_fence_np(value).view(np.uint32) >> 16).astype(np.uint16)

    entries = loaded.bundle.entries
    with loaded.bundle.mapped() as planes:
        yield Reader()


def from_hf_bundle(loaded_hf: LoadedHFModel, **kwargs) -> LogitsEngine:
    _require_platform()
    from selkie.serve.hf_loader import adapter_options

    options = adapter_options(loaded_hf, "rocm_hip", kwargs)
    if options["quant"].startswith("fp8_"):
        options["quant"] = "bf16"
    return _create(loaded_hf.model_path, **options, loaded=loaded_hf)


def _validate_hip_rope(config, shape):
    """Every declaration must agree with the fixed, unscaled native kernel."""
    spec = RoPESpec("neox", shape.hd, shape.hd, shape.theta)
    expected = {
        "head_dim": spec.head_dim, "rotary_dim": spec.rotary_dim,
        "rope_theta": spec.theta, "rms_norm_eps": shape.eps,
        "partial_rotary_factor": 1., "factor": 1., "attention_factor": 1.,
    }
    nested = {}
    for name in ("config", "rope_parameters", "rope_scaling"):
        values = config if name == "config" else config.get(name)
        if values is None:
            continue
        if not isinstance(values, dict):
            raise ValueError(f"{name} must be an object or null")
        for key in ("rope_type", "type", "schedule_kind"):
            if values.get(key, "default") not in ("default", "base"):
                raise ValueError(f"HIP requires unscaled RoPE, got {name}.{key}={values[key]!r}")
        if values.get("rope_traditional", False) is not False:
            raise ValueError(f"{name}.rope_traditional must be boolean false for NeoX pairing")
        for key in ("rope_layout", "rope_pairing"):
            if values.get(key, spec.layout) != spec.layout:
                raise ValueError(f"{name}.{key} must be {spec.layout!r} for HIP")
        for key, target in expected.items():
            value = values.get(key, target)
            types = (int,) if key in ("head_dim", "rotary_dim") else (int, float)
            if type(value) not in types or value != target:
                raise ValueError(f"{name}.{key} must match {target} for this HIP checkpoint")
        for key in ("low_freq_factor", "high_freq_factor", "beta_fast", "beta_slow",
                    "original_max_position_embeddings", "mrope_section", "mrope_sections",
                    "schedule_params", "truncate", "trig_mode", "frequency_version"):
            if key in values:
                raise ValueError(f"{name}.{key} is unsupported for unscaled HIP RoPE")
        if name != "config":
            for key in values.keys() - {"rope_type", "type"}:
                if nested.setdefault(key, values[key]) != values[key]:
                    raise ValueError(f"conflicting rope_parameters and rope_scaling for {key}")
    return spec


def _checkpoint_shape(directory, max_model_len, checks=None):
    from .real_model import MODELS

    checks = checks or BackendChecks("rocm_hip", "ROCm HIP")
    config = checks.config(directory).copy()
    # Normalize all explicit theta values before matching the fixed kernel shapes.
    # A checkpoint can leave all three optional RoPE declarations unset.
    if all(key in config and config[key] is None for key in ("rope_theta", "rope_parameters", "rope_scaling")):
        del config["rope_theta"]
    thetas = [config["rope_theta"]] if "rope_theta" in config else []
    for key in ("rope_parameters", "rope_scaling"):
        rope = config.get(key)
        if rope is not None:
            if not isinstance(rope, dict):
                raise ValueError(f"Expected an object for {key}")
            if "rope_theta" in rope:
                thetas.append(rope["rope_theta"])
    for value in thetas:
        if type(value) not in (int, float) or not 0 < value < float("inf"):
            raise ValueError("Invalid rope_theta")
        if value != thetas[0]:
            raise ValueError("Conflicting rope_theta values")
    scaling = config.get("rope_scaling")
    if scaling and not ("type" in scaling or "rope_type" in scaling):
        raise ValueError("rope_scaling requires an explicit unscaled RoPE type")
    validate_checkpoint(config, (), None, None)

    matches = []
    for name, shape in MODELS.items():
        family = "qwen3_moe" if shape.experts else "qwen3" if shape.qk_norm else "llama"
        architecture = {"llama": "Llama", "qwen3": "Qwen3", "qwen3_moe": "Qwen3Moe"}[family]
        if config.get("architectures") and architecture + "ForCausalLM" not in config["architectures"]:
            continue
        fields = {
            "model_type": family,
            "num_hidden_layers": shape.layers,
            "hidden_size": shape.d,
            "num_attention_heads": shape.heads,
            "num_key_value_heads": shape.kv,
            "vocab_size": shape.vocab,
            "moe_intermediate_size" if shape.experts else "intermediate_size": shape.f,
            "num_experts": shape.experts,
            "num_experts_per_tok": shape.top,
        }
        if any(type(config.get(key, value)) is not type(value) or config.get(key, value) != value
               for key, value in fields.items()):
            continue
        if directory.name in (name, shape.folder) or config.get("architectures") or fields.keys() & config.keys():
            matches.append(shape)
    if len(matches) != 1 or config.get("use_sliding_window"):
        raise ValueError(f"Unsupported checkpoint in config.json with model_type={config.get('model_type')!r}, "
                         f"architectures={config.get('architectures')!r}, hidden_size={config.get('hidden_size')!r}")
    _validate_hip_rope(config, matches[0])
    # The prefill grid uses one y block per prompt token.
    limit = config.get("max_position_embeddings", 40960 if matches[0].qk_norm else 8192)
    if type(limit) is not int or limit <= 0:
        raise ValueError("max_position_embeddings must be a positive integer")
    checks.model_len(max_model_len, min(65535, limit))
    return matches[0]


def _check_driver_paths(checks):
    if not Path("/usr/bin/hipcc").exists():
        raise checks.error("compiler missing", "/usr/bin/hipcc",
                           "Install the ROCm toolkit with hipcc at /usr/bin/hipcc.")
    if not Path("/dev/kfd").exists():
        raise checks.error("kernel device missing", "/dev/kfd",
                           "Load the AMD kernel driver and check video and render group permissions.")


def load_cached_rocm_calibration(profile, root=None):
    """Return a compatible, fresh disk fit for this exact live profile, with no device work."""
    from ...learn_math import Design
    from ...runtime.learn_calibration import load_calibration
    from ...runtime.learn_contracts import LiveIdentity
    from ...runtime.learn_fit import physical_priors
    from .learn import rocm_identity_from_profile, rocm_probe_source_digest

    try:
        identity = profile if isinstance(profile, LiveIdentity) else rocm_identity_from_profile(profile)
        if identity.profile.key.backend != "rocm_hip":
            return None
        design = Design(key_digest=identity.key.digest, physical_priors=physical_priors(identity.profile))
        return load_calibration(identity, root=root, design_digest=design.design_digest,
                                implementation_digest=rocm_probe_source_digest())
    except (AttributeError, OSError, ValueError):
        return None


class _HipEngine(LogitsEngine):
    def __init__(self, tokenizer, model_path, driver, weights, resources, *,
                 calibrated_profile=None, calibration_fit=None, **options):
        super().__init__(tokenizer, model_path, backend="rocm_hip", **options)
        if calibration_fit is None:
            profile = calibrated_profile
            if profile is None:
                try:
                    from .learn import _identity
                    profile = _identity(driver.info())
                except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError):
                    profile = None
            if profile is not None:
                calibration_fit = load_cached_rocm_calibration(profile)
        self.calibrated_profile = calibrated_profile
        self.calibration_fit = calibration_fit
        self._driver = driver
        self._weights = weights
        self._resources = resources.pop_all()

    def _logits(self, prompt_ids, cancel_event):
        from .real_model import Session, _storage

        if cancel_event.is_set():
            return
        driver = self._driver
        with _storage(driver, {}) as (alloc, capture):
            # Projection planning needs the actual prefill shape. Only KV and
            # the route trace need space for the entire generation.
            session = Session(driver, alloc, self._weights, 1, len(prompt_ids),
                              capacity=self.info.max_model_len, calibrated_profile=self.calibrated_profile,
                              calibration_fit=self.calibration_fit)
            session.begin(np.asarray([prompt_ids], dtype=np.int32))
            session.forward(True)
            graph = None
            while not cancel_event.is_set():
                logits = driver.download(session.logits, self._weights.shape.vocab)
                if cancel_event.is_set():
                    break
                token = yield logits
                if cancel_event.is_set():
                    break
                # The kernel advances the position and writes its greedy choice.
                # Replace that choice with the sampler's token before replay.
                driver.write(session.tokens, np.array([token], dtype=np.int32))
                if graph is None:
                    graph = capture(lambda: session.forward(False))
                graph.replay()

    def close(self):
        self._resources.close()


def create_serve_engine(model_path, *, quant="auto", max_model_len=4096,
                        served_model_name=None, tokenizer=None, calibrated_profile=None, calibration_fit=None):
    """Load BF16 safetensors once, optionally packing projections to group-64 Q4."""
    return _create(model_path, quant=quant, max_model_len=max_model_len,
                   served_model_name=served_model_name, tokenizer=tokenizer,
                   calibrated_profile=calibrated_profile, calibration_fit=calibration_fit)


def _create(model_path, *, quant, max_model_len, served_model_name, tokenizer, loaded=None,
            calibrated_profile=None, calibration_fit=None):
    checks = BackendChecks("rocm_hip", "ROCm HIP")
    codec = {"auto": "bf16", "q4": "q4_g64", "fp8": "fp8_e4m3fn"}.get(quant, quant)
    if codec not in ("bf16", "q4_g64", "fp8_e4m3fn", "fp8_e4m3fnuz"):
        raise checks.error(f"does not support --quant {quant}",
                           "--quant auto, bf16, q4, q4_g64, fp8 or fp8_e4m3fn",
                           "Use --quant auto for BF16, --quant q4 for group-64 Q4, or --quant fp8 for FP8.")
    if sys.platform != "linux":
        raise checks.error(
            "requires Linux", "Linux with an AMD gfx942 GPU",
            "Use --backend metal4 on Apple Silicon, --backend cuda_cute on NVIDIA Linux, "
            "or `selkie serve demo --backend echo` for CPU testing.")
    directory = Path(model_path)
    if not directory.is_dir():
        raise checks.error(f"cannot open {directory}", "a local model directory",
                           "Pass a Hugging Face checkpoint directory with config.json and BF16 weights.")
    if codec.startswith("fp8_") and loaded is None:
        from selkie.serve.hf_loader import load_hf_model
        with load_hf_model(directory, "rocm_hip", quant=codec, strict_backend=False, tokenizer=tokenizer,
                           max_model_len=max_model_len, served_model_name=served_model_name) as model:
            return from_hf_bundle(model, calibrated_profile=calibrated_profile,
                                  calibration_fit=calibration_fit)
    with checks.require("cannot load the runtime", "ROCm HIP runtime", "Install the ROCm toolkit."):
        from .real_model import MODELS, LiveHipGraphDriver, SafetensorsShardReader, Weights, _storage

    with checks.require("cannot use the checkpoint layout in config.json",
                        f"llama, qwen3 or qwen3_moe with one of these shapes: {', '.join(MODELS)}",
                        "Select an unscaled BF16 checkpoint with full attention."):
        shape = _checkpoint_shape(directory, max_model_len, checks)
        if loaded is None:
            validate_checkpoint(checks.config(directory), _tensor_names(directory), "bf16", codec)
    with ExitStack() as resources, checks.require(
        f"cannot load weights from {directory}",
        "one BF16 .safetensors file or model.safetensors.index.json and all listed shards",
        "Check the BF16 weights and shard index against config.json.",
    ):
        with (_bundle_reader(loaded) if loaded else SafetensorsShardReader(directory)) as reader:
            if tokenizer is None:
                tokenizer = checks.tokenizer(directory)
            checks.vocabulary(tokenizer, shape.vocab)
            with checks.require("cannot initialize the GPU", "ROCm toolkit and a working AMD driver",
                                "Check /usr/bin/hipcc and /dev/kfd access for the video and render groups."):
                _check_driver_paths(checks)
                try:
                    driver = resources.enter_context(LiveHipGraphDriver())
                    arch = driver.info()["gcnArchName"]
                except (OSError, RuntimeError):
                    _check_driver_paths(checks)
                    raise
                checks.detected += f", gcnArchName={arch}"
                if arch.split(":")[0] != "gfx942":
                    raise checks.error(f"found GPU {arch}", "a gfx942 GPU",
                                       "Select an AMD MI300X (gfx942) device.")
            receipt = {}
            alloc, _ = resources.enter_context(_storage(driver, receipt))
            weights = Weights(driver, alloc, reader, shape, codec, 2, receipt)
        return _HipEngine(tokenizer, model_path, driver, weights, resources,
                          calibrated_profile=calibrated_profile, calibration_fit=calibration_fit,
                          quant=codec, max_model_len=max_model_len,
                          served_model_name=served_model_name)
