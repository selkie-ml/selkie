"""Local CUDA driver serving for dense, sparse and latent-attention decoders."""
from __future__ import annotations

from contextlib import ExitStack, closing, contextmanager
from contextvars import ContextVar
import math
from pathlib import Path
import sys
from typing import TYPE_CHECKING

from selkie.serve.engine import BackendChecks, LogitsEngine
from . import cuda_libs, pure_batch, pure_decode, pure_deepseek_v2, pure_gguf, pure_gpt_oss, pure_moe
from . import pure_serve_engine as native
from .pure_serve_engine import _Decoder, _unique

if TYPE_CHECKING:
    from selkie.serve.hf_loader import BackendCapability, LoadedHFModel


def available() -> bool:
    from .nvcc_probe import cuda_available
    return (sys.platform == "win32" or Path("/dev/nvidiactl").exists()) and cuda_available()


def _check_q4(shapes):
    for name, shape in shapes.items():
        if name.endswith("_proj.weight") and (shape[0] % 4 or shape[1] % 64):
            raise ValueError(f"Cannot pack {name} {shape}. Q4 requires N divisible by 4 and K divisible by 64.")


def _family(raw):
    kind = raw.get("text_config", raw).get("model_type")
    return "deepseek_v3" if kind == "deepseek_v2" else kind


def validate_checkpoint(raw, names, source, quant):
    from selkie.frontend.hf_configs import parse_hf_config
    from selkie.serve.hf_loader import normalized_text_config
    family = _family(raw)
    if not supports_hf_family(family, source):
        raise ValueError(f"unsupported CUDA source {family} {source}")
    if family == "deepseek_v3":
        pure_deepseek_v2.validate(parse_hf_config(normalized_text_config(raw)).params)
    if family == "gpt_oss":
        parse_hf_config(dict(normalized_text_config(raw), mxfp4=source == "mxfp4_g32"))
    if family == "mistral" or source == "gguf":
        text = normalized_text_config(raw)
        if text.get("hidden_act", "silu") != "silu" or text.get("partial_rotary_factor", 1) != 1:
            raise ValueError("CUDA requires SiLU and full rotary dimensions")
    if quant == "q4_g64":
        if source not in ("bf16", "fp16", "f32") or not supports_runtime_quant(family, quant):
            raise ValueError("CUDA Q4 requires floating source weights")
        if family != "deepseek_v3":
            _check_q4(_layout(raw).shapes)


def accepts_checkpoint(directory, raw, source, quant):
    try:
        validate_checkpoint(raw, (), source, quant)
        if source == "gguf":
            path = Path(directory)
            return path.is_file() or any(path.glob("*.gguf"))
        if _family(raw) in ("gpt_oss", "deepseek_v3"):
            # The loader checks all canonical bindings before calling the adapter.
            return any(Path(directory).glob("*.safetensors"))
        native._shards(directory, _layout(raw).shapes)
        return True
    except (ValueError, TypeError, KeyError, OSError):
        return False


def supports_hf_family(family_name: str, quant_format: str = "bf16") -> BackendCapability:
    from selkie.serve.hf_loader import capability

    formats = None
    notes = "Floating or AWQ projections, or streamed GGUF. Mistral supports sliding attention."
    if family_name in ("llama", "qwen2", "qwen3", "mistral"):
        formats = {"bf16", "fp16", "f32", "awq_g128", "gguf"}
    elif family_name == "gpt_oss":
        formats = {"mxfp4_g32", "bf16", "fp16", "f32"}
        notes = "Interleaved experts with native MXFP4 or floating storage."
    elif family_name == "deepseek_v3":
        formats = {"bf16", "fp16", "f32", "gguf"}
        notes = "DeepSeek-V2-Lite with softmax greedy or group-limited routing."
    elif family_name == "qwen3_moe":
        formats = {"ct_sym_g128", "gptq_sym"}
        notes = "All-sparse symmetric INT4 G128, no activation permutation."
    return capability("cuda_cute", family_name, quant_format, formats, notes)


def supports_runtime_quant(family_name: str, quant_format: str) -> BackendCapability:
    """Q4 G64 is a runtime conversion of floating sources."""
    from selkie.serve.hf_loader import capability
    if family_name in ("llama", "qwen2", "qwen3", "mistral", "deepseek_v3") and quant_format == "q4_g64":
        return capability("cuda_cute", family_name, quant_format, {"q4_g64"},
                          "Pack floating projections with N % 4 == 0 and K % 64 == 0.")
    return supports_hf_family(family_name, quant_format)


def from_hf_bundle(loaded_hf: LoadedHFModel, **kwargs) -> LogitsEngine:
    from selkie.serve.hf_loader import adapter_options

    options = adapter_options(loaded_hf, "cuda_cute", kwargs)
    if loaded_hf.source_format == "gguf" or loaded_hf.family in ("gpt_oss", "deepseek_v3") or (
            loaded_hf.family == "mistral" and loaded_hf.source_format != "awq_g128"):
        return _streamed_engine(loaded_hf, **options)
    options["quant"] = {"awq_g128": "awq", "ct_sym_g128": "compressed_tensors",
                        "gptq_sym": "gptq", "f32": "auto"}.get(options["quant"], options["quant"])
    return create_serve_engine(loaded_hf.model_path, **options)


def _layout(config: dict) -> _Decoder:
    if _family(config) in ("gpt_oss", "deepseek_v3"):
        from selkie.serve.hf_loader import normalized_text_config
        text = normalized_text_config(config)
        packed = _family(config) == "gpt_oss" and text.get("mxfp4", True)
        decoder = pure_batch.layout(text, "mxfp4_g32" if packed else "bf16")
        if decoder.family == "deepseek_v3":
            pure_deepseek_v2.validate(decoder.params)
        return decoder
    kind = config["model_type"]
    architectures = {"llama": "LlamaForCausalLM", "mistral": "MistralForCausalLM", "qwen2": "Qwen2ForCausalLM",
                     "qwen3": "Qwen3ForCausalLM", "qwen3_moe": "Qwen3MoeForCausalLM"}
    if kind not in architectures or (
        config.get("architectures") and config["architectures"] != [architectures[kind]]
    ):
        raise ValueError("expected a Llama, Mistral, Qwen2, Qwen3 or Qwen3MoE causal LM")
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
    window = (config.get("sliding_window") or 0) if kind == "mistral" else 0
    if (config.get("hidden_act", "silu") != "silu" or type(window) is not int or window < 0
            or (kind != "mistral" and config.get("use_sliding_window", bool(config.get("sliding_window"))))
            or any(t != ("sliding_attention" if window else "full_attention") for t in config.get("layer_types") or ())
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
                    quant_format="awq" if group else "", sliding_window=window)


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
    except (AttributeError, OSError, ValueError):
        return None


class _CudaEngine(LogitsEngine):
    def __init__(self, tokenizer, model_path, driver, decoder, weights, resources,
                 *, attn_splits_override=None, calibrated_profile=None, calibration_fit=None,
                 runtime=native, **options):
        super().__init__(tokenizer, model_path, backend="cuda_cute", **options)
        if calibration_fit is None:
            profile = calibrated_profile
            if profile is None and getattr(driver, "lib", None) is not None:
                try:
                    from .learn import _live_identity
                    profile = _live_identity(getattr(driver, "device_ordinal", 0), ())
                except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError):
                    profile = None
            if profile is not None:
                calibration_fit = load_cached_cuda_calibration(profile)
        if calibrated_profile is not None or calibration_fit is not None:
            driver.calibrated_profile = calibrated_profile
            driver.calibration_fit = calibration_fit
        self.calibrated_profile = calibrated_profile
        self.calibration_fit = calibration_fit
        self._driver = driver
        self._runtime = runtime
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
                runtime = self._runtime
                if batch_size is not None and runtime is native and self.info.quant == "q4_g64":
                    # Existing HF Q4 checkpoints use the same panels. Keep the
                    # single-sequence kernels and load the batch module on demand.
                    runtime = pure_batch
                    if "panel_gemv_batch" not in self._driver.functions:
                        src = runtime.source(self._decoder, self._driver.bf16)
                        self._driver.functions.update(self._driver._module(src, runtime.KERNELS))
                session = (runtime.Episode(*args, **options) if batch_size is None else
                           runtime.BatchEpisode(*args, batch_size, **options))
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


def _streamed_engine(loaded, *, quant, tokenizer, max_model_len, served_model_name,
                     kernel_profile=None, **options):
    checks = BackendChecks("cuda_cute", "CUDA")
    config = loaded.hf_config.to_dict()
    family = loaded.family
    if family == "gpt_oss":
        config["mxfp4"] = loaded.source_format == "mxfp4_g32"
    if family in ("llama", "mistral") and loaded.source_format == "gguf":
        # GGUF omits attention.sliding_window on full-context exports.
        config["sliding_window"] = loaded.raw_config.get("text_config", loaded.raw_config).get("sliding_window")
    runtime = {"gpt_oss": pure_gpt_oss, "deepseek_v3": pure_deepseek_v2}.get(family, pure_batch)
    with ExitStack() as resources:
        with checks.require("device unavailable", "NVIDIA GPU and CUDA driver", "Check nvidia-smi."):
            driver = native.Driver(resources)
        if quant == "gguf":
            quant = "q4_g64"
        if quant == "f32":
            quant = "bf16" if driver.compute_major >= 8 else "fp16"
        if quant == "bf16" and driver.compute_major < 8:
            raise checks.error("cannot use BF16", "a GPU with BF16 support", "Use --quant fp16.")
        bf16 = quant != "fp16" and driver.compute_major >= 8
        cfg = pure_batch.layout(config, quant, max_model_len=max_model_len)
        checks.vocabulary(tokenizer, config["vocab_size"])
        with checks.require("cannot initialize kernels", "CUDA toolkit with NVRTC",
                            "Check CUDA_HOME, toolkit headers and GPU architecture support."):
            driver.bf16 = bf16
            driver.functions = driver._module(runtime.source(cfg, bf16), runtime.KERNELS)
        with checks.require("cannot stream checkpoint", "supported HF or GGUF weight planes",
                            "Check checkpoint geometry, dtypes and available device memory."):
            weights = pure_gguf.load_weights(driver, loaded, cfg, bf16)
            driver.prepare(cfg, bf16)
        return _CudaEngine(tokenizer, loaded.model_path, driver, cfg, weights, resources,
                           runtime=runtime, quant=quant, max_model_len=max_model_len,
                           served_model_name=served_model_name, **options)


def create_serve_engine(model_path, *, quant="auto", max_model_len=4096,
                        served_model_name=None, tokenizer=None, kernel_profile=None, attn_splits_override=None,
                        calibrated_profile=None, calibration_fit=None):
    if kernel_profile is not None:
        pure_decode.profile_config(kernel_profile)
    checks = BackendChecks("cuda_cute", "CUDA")
    path = Path(model_path)
    formats = ("auto", "bf16", "fp16", "q4", "q4_g64", "awq", "compressed_tensors", "gptq",
               "mxfp4_g32", "gguf", "f32")
    if quant not in formats:
        raise checks.error(f"does not support --quant {quant}", "--quant " + ", ".join(formats),
                           "Use --quant auto to select the checkpoint format.")
    gguf = path.suffix.lower() == ".gguf" or (
        path.is_dir() and not any(path.glob("*.safetensors")) and any(path.glob("*.gguf")))
    raw = checks.config(path, object_pairs_hook=_unique) if not gguf and (path/"config.json").is_file() else {}
    if gguf or _family(raw) in ("gpt_oss", "deepseek_v3") or (
            _family(raw) == "mistral" and not (raw.get("quantization_config") or raw.get("quantization"))):
        from selkie.serve.hf_loader import load_hf_model
        requested = quant if quant in ("q4", "q4_g64") and not gguf else "auto"
        with load_hf_model(path, "cuda_cute", quant=requested, strict_backend=False, tokenizer=tokenizer,
                           max_model_len=max_model_len, served_model_name=served_model_name) as loaded:
            if quant in ("auto", "q4", "q4_g64", loaded.source_format):
                quant = loaded.quant_format
            elif quant not in ("bf16", "fp16") or loaded.source_format not in ("f32", "bf16", "fp16"):
                raise checks.error(f"unsupported --quant {quant}", loaded.source_format, "Use --quant auto.")
            return _streamed_engine(loaded, quant=quant, tokenizer=loaded.tokenizer,
                                    max_model_len=loaded.max_model_len, served_model_name=served_model_name,
                                    attn_splits_override=attn_splits_override, calibrated_profile=calibrated_profile,
                                    calibration_fit=calibration_fit, kernel_profile=kernel_profile)
    if quant == "f32":
        quant = "auto"
    if quant in ("mxfp4_g32", "gguf"):
        raise checks.error(f"unsupported --quant {quant}", "matching checkpoint format", "Use --quant auto.")
    with ExitStack() as resources:
        with checks.require("device unavailable", f"{cuda_libs.driver_name()} and an NVIDIA GPU with a working CUDA driver",
                            "Run `nvidia-smi` and check the NVIDIA driver and GPU access in Windows, Linux or WSL2."):
            driver = native.Driver(resources)
        checks.detected += f", sm_{driver.compute_major}{driver.compute_minor}"
        config = raw or checks.config(path, object_pairs_hook=_unique)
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
        if quant == "q4_g64":
            decoder = pure_batch.Decoder(**dict(vars(decoder), quant_format=quant), family=config["model_type"],
                                         params=config, frequencies=(), amp=1., cache_width=decoder.head_dim,
                                         value_width=decoder.head_dim, windows=(decoder.sliding_window,)*decoder.layers)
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
    if not enabled or profile is None or not supports_cuda_conditional_graph(arch, profile, cuda_version):
        return None
    return build_cuda_loop_plan(loop, arch=arch, profile=profile, kernel_bindings=kernel_bindings,
                                cuda_version=cuda_version, **bounds)
