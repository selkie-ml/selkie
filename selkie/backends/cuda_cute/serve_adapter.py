"""Local Llama and Qwen serving on the CUDA driver API."""
from __future__ import annotations

from contextlib import ExitStack, closing, contextmanager
from contextvars import ContextVar
import math
from pathlib import Path
from typing import TYPE_CHECKING

from selkie.serve.engine import BackendChecks, LogitsEngine
from . import pure_decode, pure_moe, pure_serve_engine as native
from .pure_serve_engine import _Decoder, _unique

if TYPE_CHECKING:
    from selkie.serve.hf_loader import BackendCapability, LoadedHFModel


def available() -> bool:
    from .nvcc_probe import cuda_available
    return Path("/dev/nvidiactl").exists() and cuda_available()


def _check_q4(shapes):
    for name, shape in shapes.items():
        if name.endswith("_proj.weight") and (shape[0] % 4 or shape[1] % 64):
            raise ValueError(f"Cannot pack {name} {shape}. Q4 requires N divisible by 4 and K divisible by 64.")


def validate_checkpoint(raw, names, source, quant):
    if quant == "q4_g64":
        if source not in ("bf16", "fp16", "f32"):
            raise ValueError("CUDA Q4 requires floating source weights")
        _check_q4(_layout(raw).shapes)


def accepts_checkpoint(directory, raw, source, quant):
    try:
        validate_checkpoint(raw, (), source, quant)
        if not supports_hf_family(raw["model_type"], source):
            return False
        native._shards(directory, _layout(raw).shapes)
        return True
    except (ValueError, TypeError, KeyError, OSError):
        return False


def supports_hf_family(family_name: str, quant_format: str = "bf16") -> BackendCapability:
    from selkie.serve.hf_loader import capability

    formats = None
    notes = "Full attention and full RoPE. Q4 G64 is packed from floating weights."
    if family_name in ("llama", "qwen2", "qwen3"):
        formats = {"bf16", "fp16", "f32", "awq_g128"}
    elif family_name == "qwen3_moe":
        formats = {"ct_sym_g128", "gptq_sym"}
        notes = "All-sparse symmetric INT4 G128, no activation permutation."
    return capability("cuda_cute", family_name, quant_format, formats, notes)


def supports_runtime_quant(family_name: str, quant_format: str) -> BackendCapability:
    """Only the runtime packer accepts Q4. The file reader requires floating planes."""
    from selkie.serve.hf_loader import capability
    if family_name in ("llama", "qwen2", "qwen3") and quant_format == "q4_g64":
        return capability("cuda_cute", family_name, quant_format, {"q4_g64"},
                          "Pack floating projections with N % 4 == 0 and K % 64 == 0.")
    return supports_hf_family(family_name, quant_format)


def from_hf_bundle(loaded_hf: LoadedHFModel, **kwargs) -> LogitsEngine:
    from selkie.serve.hf_loader import adapter_options

    options = adapter_options(loaded_hf, "cuda_cute", kwargs)
    options["quant"] = {"awq_g128": "awq", "ct_sym_g128": "compressed_tensors",
                        "gptq_sym": "gptq", "f32": "auto"}.get(options["quant"], options["quant"])
    return create_serve_engine(loaded_hf.model_path, **options)


def _layout(config: dict) -> _Decoder:
    kind = config["model_type"]
    architectures = {"llama": "LlamaForCausalLM", "qwen2": "Qwen2ForCausalLM",
                     "qwen3": "Qwen3ForCausalLM", "qwen3_moe": "Qwen3MoeForCausalLM"}
    if kind not in architectures or (
        config.get("architectures") and config["architectures"] != [architectures[kind]]
    ):
        raise ValueError("expected a Llama, Qwen2, Qwen3 or Qwen3MoE causal LM")
    quant = config.get("quantization_config") or config.get("quantization")
    moe = kind == "qwen3_moe"
    group = 0
    if moe:
        options = pure_moe.config_options(config, quant)
        group = 128
    elif quant:
        if not isinstance(quant, dict):
            raise ValueError("expected an AWQ quantization configuration")
        group = quant.get("group_size")
        if (quant.get("quant_method") != "awq" or quant.get("version") != "gemm"
                or quant.get("bits") != 4 or quant.get("zero_point") is not True
                or type(group) is not int or group <= 0):
            raise ValueError("expected AWQ GEMM with 4 bits, positive group_size and zero_point")
    if (config.get("hidden_act", "silu") != "silu"
            or config.get("use_sliding_window", bool(config.get("sliding_window")))
            or any(t != "full_attention" for t in config.get("layer_types") or ())
            or config.get("partial_rotary_factor", 1) != 1):
        raise ValueError("expected SiLU weights with full attention and full RoPE")
    layers, width, vocab, ffn, heads = (config[key] for key in (
        "num_hidden_layers", "hidden_size", "vocab_size", "intermediate_size", "num_attention_heads"
    ))
    kv = config.get("num_key_value_heads", heads)
    if type(heads) is not int or heads <= 0:
        raise ValueError("invalid head count")
    dim = config.get("head_dim", width // heads)
    if (any(type(n) is not int or n <= 0 for n in (layers, width, vocab, ffn, heads, kv, dim))
            or heads % kv or dim % 2 or dim > 256 or (not config.get("head_dim") and width % heads)):
        raise ValueError("invalid decoder dimensions or grouped attention layout")
    rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
    theta = float(rope.get("rope_theta", config.get("rope_theta", 10000.0)))
    eps = float(config["rms_norm_eps"])
    scaling = 1.0
    mode = rope.get("rope_type", rope.get("type", "default"))
    if mode == "llama3":
        scaling = tuple(float(rope[key]) for key in (
            "factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings"
        ))
        if scaling[1] >= scaling[2] or not all(math.isfinite(x) and x > 0 for x in scaling):
            raise ValueError("invalid Llama 3 RoPE scaling")
    elif mode != "default":
        raise ValueError(f"unsupported RoPE scaling {mode!r}")
    if not all(math.isfinite(x) and x > 0 for x in (theta, eps)) or rope.get("partial_rotary_factor", 1) != 1:
        raise ValueError("invalid RMS normalization or unsupported rotary dimensions")

    shapes = {"model.embed_tokens.weight": (vocab, width), "model.norm.weight": (width,)}
    if not config.get("tie_word_embeddings", False):
        shapes["lm_head.weight"] = (vocab, width)
    for i in range(layers):
        prefix = f"model.layers.{i}."
        shapes[prefix + "input_layernorm.weight"] = (width,)
        shapes[prefix + "post_attention_layernorm.weight"] = (width,)
        for proj, n in (("q", heads), ("k", kv), ("v", kv)):
            key = prefix + f"self_attn.{proj}_proj."
            shapes[key + "weight"] = (n * dim, width)
            if kind == "qwen2" or config.get("attention_bias"):
                shapes[key + "bias"] = (n * dim,)
        if kind in ("qwen3", "qwen3_moe"):
            shapes[prefix + "self_attn.q_norm.weight"] = (dim,)
            shapes[prefix + "self_attn.k_norm.weight"] = (dim,)
        shapes[prefix + "self_attn.o_proj.weight"] = (width, heads * dim)
        if config.get("attention_bias") and kind != "qwen2":
            shapes[prefix + "self_attn.o_proj.bias"] = (width,)
        if moe:
            pure_moe.add_experts(shapes, prefix, width, options)
            continue
        for proj, shape in (("gate", (ffn, width)), ("up", (ffn, width)), ("down", (width, ffn))):
            key = prefix + f"mlp.{proj}_proj."
            shapes[key + "weight"] = shape
            if config.get("mlp_bias"):
                shapes[key + "bias"] = (shape[0],)
    if moe:
        pure_moe.quantize_shapes(shapes, options["quant_format"])
        return _Decoder(layers, heads, kv, dim, eps, theta, scaling, shapes, width, ffn, group, **options)
    if group:
        for key, shape in list(shapes.items()):
            if key.endswith("_proj.weight"):
                n, k = shapes.pop(key)
                if k % group or n % 8:
                    raise ValueError(f"incompatible AWQ dimensions for {key}")
                prefix = key.removesuffix("weight")
                shapes[prefix+"qweight"] = (k, n // 8)
                shapes[prefix+"qzeros"] = (k // group, n // 8)
                shapes[prefix+"scales"] = (k // group, n)
    return _Decoder(layers, heads, kv, dim, eps, theta, scaling, shapes, width, ffn, group,
                    quant_format="awq" if group else "")


_generation = ContextVar("cuda_generation", default=None)


def load_cached_cuda_calibration(profile, root=None):
    """Return a compatible, fresh disk fit for this exact live profile, with no device work."""
    from ...learn_math import Design
    from ...runtime.learn_calibration import load_calibration
    from ...runtime.learn_contracts import LiveIdentity
    from ...runtime.learn_fit import physical_priors
    from .learn import cuda_identity_from_profile, roof_probe_source_digest

    try:
        identity = profile if isinstance(profile, LiveIdentity) else cuda_identity_from_profile(profile)
        if identity.profile.key.backend != "cuda_cute":
            return None
        design = Design(key_digest=identity.key.digest, physical_priors=physical_priors(identity.profile))
        return load_calibration(identity, root=root, design_digest=design.design_digest,
                                implementation_digest=roof_probe_source_digest())
    except (OSError, ValueError):
        return None


class _CudaEngine(LogitsEngine):
    def __init__(self, tokenizer, model_path, driver, decoder, weights, resources,
                 *, attn_splits_override=None, calibrated_profile=None, calibration_fit=None, **options):
        super().__init__(tokenizer, model_path, backend="cuda_cute", **options)
        self.calibrated_profile = calibrated_profile
        self.calibration_fit = calibration_fit
        self._driver = driver
        self._decoder = decoder
        self._weights = weights
        self._attn_splits_override = dict(attn_splits_override or {})
        self._resources = resources.pop_all()
        self._episodes: set[native.Episode] = set()
        self._prefix_arenas = set()
        self._closed = False
        self._resources_closed = False

    def generate(self, request, cancel_event=None):
        # The parent resolves BOS/EOS and opens the episode on first next().
        # Never leave a binding installed across a yield to another request.
        with closing(super().generate(request, cancel_event)) as events:
            token = _generation.set((self, request.max_tokens))
            try:
                first = next(events, None)
            finally:
                _generation.reset(token)
            if first is not None:
                yield first
                yield from events

    def prefix_arena(self, **options):
        from .pure_prefix import PrefixArena
        with self._driver.lock:
            if self._closed:
                raise RuntimeError("CUDA engine is closed")
            options.setdefault("max_prefix_len", self.info.max_model_len)
            arena = PrefixArena(self._driver, self._decoder, self._weights, self.info.vocab_size, **options)
            self._prefix_arenas.add(arena)
            return arena

    @contextmanager
    def episode(self, prompt_len: int, capacity: int, *, batch_size=None, prefix_spec=None,
                prefix_arena=None, **options):
        with self._driver.lock:
            if self._closed:
                raise RuntimeError("CUDA engine is closed")
            if capacity > self.info.max_model_len:
                raise ValueError("invalid KV cache range")
            self._driver.bind()
            args = (self._driver, self._decoder, self._weights, capacity, prompt_len, self.info.vocab_size)
            if self._attn_splits_override:
                options.setdefault("attn_splits_override", self._attn_splits_override)
            if prefix_spec is not None:
                from .pure_prefix import PrefixEpisode
                if prefix_arena is None:
                    raise ValueError("prefix_spec requires prefix_arena")
                session = PrefixEpisode(self._driver, self._decoder, self._weights, self.info.vocab_size,
                                        prefix_arena, prefix_spec, **options)
            else:
                session = (native.Episode(*args, **options) if batch_size is None else
                           native.BatchEpisode(*args, batch_size, **options))
            self._episodes.add(session)
        try:
            yield session
        finally:
            with self._driver.lock:
                try:
                    session.close()
                finally:
                    if session.closed:
                        self._episodes.discard(session)

    def _logits(self, prompt_ids, cancel_event, max_new_tokens=None):
        if cancel_event.is_set():
            return
        capacity = self.info.max_model_len
        context = _generation.get()
        if max_new_tokens is None and context is not None and context[0] is self:
            max_new_tokens = context[1]
        if max_new_tokens is not None:
            capacity = min(capacity, len(prompt_ids) + max_new_tokens)
            if capacity <= len(prompt_ids):
                return
        with self.episode(len(prompt_ids), capacity) as session:
            ids, start = prompt_ids, 0
            while start < capacity and not cancel_event.is_set():
                logits = session.forward(ids, start, cancel_event)
                if logits is None or cancel_event.is_set():
                    return
                start += len(ids)
                token = yield logits
                ids = [token]

    def close(self):
        with self._driver.lock:
            if self._resources_closed:
                return
            self._closed = True
            errors = []
            for session in tuple(self._episodes):
                try:
                    session.close()
                except BaseException as error:
                    errors.append(error)
                finally:
                    if session.closed:
                        self._episodes.discard(session)
            if errors:
                raise errors[0]
            if self._episodes:
                raise RuntimeError("CUDA episodes still open")
            for arena in tuple(self._prefix_arenas):
                arena.close()
                self._prefix_arenas.discard(arena)

            self._driver.bind()
            try:
                self._resources.close()
            finally:
                self._weights.clear()
                self._resources_closed = True


def create_serve_engine(model_path, *, quant="auto", max_model_len=4096,
                        served_model_name=None, tokenizer=None, kernel_profile=None, attn_splits_override=None,
                        calibrated_profile=None, calibration_fit=None):
    if kernel_profile is not None:
        pure_decode.profile_config(kernel_profile)
    checks = BackendChecks("cuda_cute", "CUDA")
    formats = ("auto", "bf16", "fp16", "q4", "q4_g64", "awq", "compressed_tensors", "gptq")
    if quant not in formats:
        raise checks.error(f"does not support --quant {quant}", "--quant " + ", ".join(formats),
                           "Use --quant auto to select the checkpoint format.")
    path = Path(model_path)
    with ExitStack() as resources:
        with checks.require("device unavailable", "libcuda.so.1 and an NVIDIA GPU with a working CUDA driver",
                            "Run `nvidia-smi` and check the NVIDIA driver and GPU access in Linux or WSL2."):
            driver = native.Driver(resources)
        checks.detected += f", sm_{driver.compute_major}{driver.compute_minor}"
        config = checks.config(path, object_pairs_hook=_unique)
        with checks.require(
            f"cannot use config.json with model_type={config.get('model_type')!r}, "
            f"architectures={config.get('architectures')!r}",
            "dense floating-point or AWQ llama, qwen2 or qwen3, or symmetric INT4 qwen3_moe "
            "with SiLU, full attention and full RoPE",
            "Select a supported causal LM and a compatible --quant option.",
        ):
            decoder = _layout(config)
            if quant in ("q4", "q4_g64") and not decoder.group_size:
                _check_q4(decoder.shapes)
            checks.model_len(max_model_len, config.get("max_position_embeddings"))
            if decoder.moe_experts:
                quant = pure_moe.resolve_quant(decoder.quant_format, quant)
            elif quant in ("compressed_tensors", "gptq"):
                raise ValueError(f"--quant {quant} requires a matching Qwen3MoE checkpoint")
            elif decoder.group_size and quant not in ("auto", "awq"):
                raise ValueError("AWQ checkpoints require --quant auto or awq")
            if not decoder.group_size and quant == "awq":
                raise ValueError("--quant awq requires an AWQ GEMM checkpoint")
        dtype = config.get("dtype", config.get("torch_dtype"))
        if quant == "auto":
            quant = "awq" if decoder.group_size else (
                "fp16" if dtype == "float16" or driver.compute_major < 8 else "bf16")
        if quant == "q4":
            quant = "q4_g64"
        bf16 = quant == "bf16" or (driver.compute_major >= 8 and (
            quant == "q4_g64" or (quant == "awq" and dtype == "bfloat16")))
        if bf16 and driver.compute_major < 8:
            raise checks.error("cannot use BF16", "a GPU with BF16 support", "Use --quant fp16.")
        # AWQ repacking compiles the module before driver.prepare().
        driver.kernel_profile = native.select_kernel_profile(driver, decoder, bf16, kernel_profile)
        if tokenizer is None:
            tokenizer = checks.tokenizer(path)
        checks.vocabulary(tokenizer, config["vocab_size"])
        with checks.require(f"cannot load weights from {path}",
                            "one .safetensors file or model.safetensors.index.json and all listed shards",
                            "Check the shard names, tensor shapes and dtypes against config.json."):
            weights = native.load_weights(driver, path, decoder, bf16, quant == "q4_g64")
        with checks.require("cannot initialize kernels", "CUDA toolkit with NVRTC",
                            "Check CUDA_HOME, toolkit headers and GPU architecture support."):
            driver.prepare(decoder, bf16)
        return _CudaEngine(tokenizer, model_path, driver, decoder, weights, resources, quant=quant,
                           calibrated_profile=calibrated_profile, calibration_fit=calibration_fit,
                           attn_splits_override=attn_splits_override,
                           max_model_len=max_model_len, served_model_name=served_model_name)


def build_opt_in_loop(loop, *, enabled=False, arch, profile, kernel_bindings, cuda_version=None, **bounds):
    """Explicit Phase A hook. Absent confirmed capability keeps the host serving loop."""
    from .graph_runner import build_cuda_loop_plan, supports_cuda_conditional_graph
    confirmed = (cuda_version is not None or getattr(profile, "cuda_version", None) is not None
                 or getattr(profile, "supports_conditional_graph", None) is True)
    if not enabled or not confirmed or not supports_cuda_conditional_graph(arch, profile, cuda_version):
        return None
    return build_cuda_loop_plan(loop, arch=arch, profile=profile, kernel_bindings=kernel_bindings,
                                cuda_version=cuda_version, **bounds)
