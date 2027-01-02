"""Local HF checkpoint discovery, verified text lowering and lazy serving adapters.

Capability queries describe family/codec support independently of the host.
They are truth-valued and carry diagnostics. Device, layout and shape checks
are separate, since two models in the same family may require different kernels.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from importlib import import_module
from inspect import signature
import json
from pathlib import Path
import re
from types import ModuleType

import numpy as np

from selkie.frontend import (
    FAMILIES, HFTextConfig, LoweredHFModel, WeightBinding, canonicalize_weight_keys,
    lower_hf_config_to_coreir, parse_hf_config,
)
from selkie.weight_bundle import (
    PackedPlanes, WeightBundle, convert_e4m3fn_to_e4m3fnuz, decode_bf16, decode_packed,
)
from . import jinja_mini
from .engine import BackendChecks, BackendUnavailableError, ServeEngine
from .tokenizer import Tokenizer

__all__ = [
    "BackendCapability", "LoadedHFModel", "backend_family_matrix", "load_hf_model", "gguf_metadata_to_hf_config",
    "normalize_backend_name", "resolve_backend_adapter", "validate_qwen4_ple_config", "load_checkpoint_tokenizer",
]

_BACKENDS = ("cuda_cute", "metal4", "rocm_hip", "tpu_pallas", "cpu_sme")
_ALIASES = dict(cuda="cuda_cute", metal="metal4", rocm="rocm_hip", hip="rocm_hip",
                tpu="tpu_pallas", cpu="cpu_sme")
_DENSE = {"bf16", "fp16", "f32"}
_FORMATS = _DENSE | {"q4_g64", "q4_g128", "q8", "awq_g128", "gptq_sym", "gptq_asym",
                     "ct_sym_g128", "ct_asym_g128", "mxfp4_g32", "nvfp4_g16",
                     "fp8_e4m3fn", "fp8_e4m3fnuz", "gguf"}
_QUANTS = dict(fp32="f32", float32="f32", f16="fp16", float16="fp16", bfloat16="bf16",
               q4="q4_g64", q8_g64="q8", int8="q8", awq="awq_g128", gptq="gptq_sym",
               mlx_affine_g64="q4_g64", mlx_affine_g128="q4_g128", mxfp4="mxfp4_g32",
               nvfp4="nvfp4_g16", fp8="fp8_e4m3fn", compressed_tensors="ct_sym_g128")
_MISSING = {
    "mamba2": "SSD scan", "qwen4_35b_a3b": "GatedDeltaNet and sparse indexer",
    "qwen3_next": "GatedDeltaNet", "gpt_oss": "sink attention and clamped SwiGLU",
    "inkling_2_mini": "CrossBlockMix and dynamic convolution", "deepseek_v3": "MLA",
    "gemma3_text": "alternating local attention and sandwich norms",
    "gemma2": "attention softcap", "mixtral": "routed experts",
}


def normalize_backend_name(backend: str) -> str:
    key = backend.strip().lower()
    key = _ALIASES.get(key, key)
    if key != "auto" and key not in _BACKENDS:
        raise BackendUnavailableError(f"Unknown backend {backend!r}. Choose from {', '.join(_BACKENDS)}.",
                                      backend=backend)
    return key


def normalize_quant(quant: str) -> str:
    key = quant.lower()
    return _QUANTS.get(key, key)


def resolve_backend_adapter(backend: str) -> ModuleType:
    key = normalize_backend_name(backend)
    if key == "auto":
        raise ValueError("Use load_hf_model to select a backend for a checkpoint")
    return import_module(f"selkie.backends.{key}.serve_adapter")


@dataclass(frozen=True)
class BackendCapability:
    supported: bool
    backend: str
    family: str
    quant_format: str
    reason: str = ""
    hint: str = ""
    missing_ops: tuple[str, ...] = ()
    notes: str = ""

    def __bool__(self) -> bool:
        return self.supported

    def require(self) -> None:
        if not self:
            raise BackendUnavailableError(
                f"{self.backend} cannot serve {self.family} ({self.quant_format}). {self.reason} {self.hint}",
                backend=self.backend, requirement=", ".join(self.missing_ops), hint=self.hint)


def _ple_error(backend, quant, detail):
    return BackendCapability(False, backend, "qwen4_35b_a3b", quant,
                             f"Missing PLE n-gram embedding lookup and injection for {detail}.",
                             "Use a PLE-capable runtime or a Qwen4 checkpoint trained without PLE.",
                             ("PLE",))


def capability(backend: str, family: str, quant: str, formats: set[str] | None,
               notes: str = "", *, ple_layer_ids=(), tensor_names=()) -> BackendCapability:
    quant = normalize_quant(quant)
    if family == "qwen4_35b_a3b":
        ple_names = tuple(n for n in tensor_names if _ple_tensor(n))
        if ple_layer_ids or ple_names:
            detail = f"ple_layer_ids={ple_layer_ids!r}" if ple_layer_ids else f"tensor {ple_names[0]}"
            valid = (backend == "metal4" and quant in ("bf16", "q4_g64", "auto")
                     and isinstance(ple_layer_ids, (list, tuple)) and len(ple_layer_ids) == 1
                     and type(ple_layer_ids[0]) is int and 1 <= ple_layer_ids[0] <= 40
                     and ple_layer_ids[0] % 4 != 0)
            if not valid or set(ple_names) - _ple_names(ple_layer_ids[0]-1, 128):
                return _ple_error(backend, quant, detail)
            if quant == "auto":
                quant = "q4_g64"
    if family not in FAMILIES or formats is None:
        missing = _MISSING.get(family, f"{family} decoder")
    elif quant not in formats:
        missing = f"{quant} weight reader or projection"
    else:
        return BackendCapability(True, backend, family, quant, notes=notes)
    hint = ("Try cpu_sme with this checkpoint." if family in FAMILIES and quant in _FORMATS
            else "Check model_type and use a supported checkpoint format.")
    if formats:
        hint += f" {backend} accepts {', '.join(sorted(formats))} for {family}."
    return BackendCapability(False, backend, family, quant, f"Missing {missing}.", hint, (missing,), notes)


def is_qwen4_config(raw: dict) -> bool:
    text = raw.get("text_config", raw)
    kind = text.get("model_type", raw.get("model_type"))
    return (isinstance(kind, str) and kind.startswith("qwen4")) or (
        kind is None and {"H_k", "H_v", "hc_rank", "experts"} <= text.keys())


def normalized_text_config(raw: dict) -> dict:
    """Merge HF rotary declarations without mutating the original checkpoint."""
    text = dict(raw.get("text_config", raw))
    scaling = {}

    def merge(target, key, value):
        if key == "rope_theta" and (type(value) not in (int, float) or not 0 < value < float("inf")):
            raise ValueError(f"Invalid rope_theta {value!r}. Use a finite positive number.")
        if key in target and target[key] is not None and target[key] != value:
            raise ValueError(f"Conflicting RoPE declarations for {key}: {target[key]!r} and {value!r}. "
                             "Align rope_parameters, rope_scaling and the text config.")
        target[key] = value

    declared = False
    for config in ((raw, text) if "text_config" in raw else (text,)):
        if config.get("rope_theta") is not None:
            merge(text, "rope_theta", config["rope_theta"])
        for label in ("rope_parameters", "rope_scaling"):
            params = config.get(label)
            if params is None:
                continue
            if not isinstance(params, dict):
                raise ValueError(f"{label} must be an object")
            declared = True
            for key, value in params.items():
                if isinstance(value, dict):
                    raise ValueError(f"Unsupported per-layer RoPE declaration {label}.{key}")
                if key in ("rope_theta", "partial_rotary_factor", "head_dim", "rope_dim"):
                    merge(text, key, value)
                else:
                    key = "rope_type" if key == "type" else key
                    if key == "rope_type" and value == "base":
                        value = "default"
                    merge(scaling, key, value)
    if declared:
        text["rope_scaling"] = scaling or None
    if text.get("model_type") in ("llama", "qwen2", "qwen3") and not text.get("num_experts"):
        for key in ("moe_intermediate_size", "num_experts_per_tok"):
            if text.get(key) == 0:
                del text[key]
        quant = text.get("quantization") or text.get("quantization_config") or {}
        if (text["model_type"] == "qwen2" and isinstance(quant, dict) and quant.get("bits") == 4
                and quant.get("mode", "affine") == "affine" and quant.get("quant_method", "mlx") == "mlx"):
            text.setdefault("attention_bias", False)
    return text


def _ple_tensor(name):
    return any(part == "ple" or part.startswith(("ngram_", "ple_")) for part in name.split("."))


def _ple_names(layer, parts):
    from selkie.models.qwen4 import ple_embedding_keys

    meta, shards = ple_embedding_keys(layer, parts)
    prefix = f"model.language_model.layers.{layer}.ple."
    return set(meta + shards) | {prefix + key + ".weight" for key in
                                 ("key_proj", "value_proj", "conv1d", "norm_query", "norm_key", "norm_conv")}


def _qwen4_fp32_source(name):
    # Match the Metal plan's FP32 bindings in both HF and native spelling.
    base = name.removesuffix(".weight")
    return (("norm" in base and not base.endswith((".linear_attn.norm", ".delta_norm")))
            or name.endswith((".A_log", ".dt_bias", ".mlp.gate.weight"))
            or base.endswith((".router", ".shared_expert_gate")))


def validate_qwen4_ple_config(raw, *, directory=None, names=(), quant="auto", source=None,
                              use_mtp: bool = True):
    """Validate the BF16 source independently of the requested runtime codec."""
    from selkie.models.qwen4 import ple_table_layout, qwen4_ple_weight_shapes, qwen4_weight_config
    from selkie.weight_stream import WeightStream

    text = raw.get("text_config", raw)
    try:
        if source is not None and normalize_quant(source) != "bf16":
            raise ValueError(f"expected BF16 source weights, got {source}")
        for config in (raw, text, text.get("mtp") if use_mtp else None):
            if isinstance(config, dict) and (config.get("quantization") is not None
                                             or config.get("quantization_config") is not None):
                raise ValueError("expected a BF16 source without checkpoint quantization")
        required = ("ngram_size", "heads_per_ngram", "ple_conv_kernel_size", "split_ngram_parts")
        if (any(type(text.get(k)) is not int or text[k] < 1 for k in required)
                or type(text.get("num_hidden_layers", text.get("layers"))) is not int
                or type(text.get("hidden_size", text.get("d_model"))) is not int
                or "eos_token_id" not in text and "eos" not in text
                or text.get("dtype", raw.get("dtype", "bfloat16")) not in ("bf16", "bfloat16")
                or any(k not in ("linear_attention", "full_attention") for k in text.get("layer_types", ()))):
            raise ValueError("missing or invalid PLE dimensions, layer types, dtype or EOS")
        quant = normalize_quant(quant)
        c, _, layer = qwen4_weight_config(text, "q4_g64" if quant == "auto" else quant, None, ...)
        if (layer is None or type(c.eos) is not int or type(c.ple_dim) is not int or c.d_model <= 0
                or c.streams < 1 or c.expert_codec not in (None, "bf16", "q4_g64")):
            raise ValueError("invalid PLE layer, EOS or embedding dimensions")
        if directory is not None:
            root = Path(directory)
            index = json.loads((root/"model.safetensors.index.json").read_bytes())["weight_map"]
            if c.split_ngram_parts > len(index):
                raise ValueError("missing PLE shards")
        if directory is None and not names:
            return layer
        expected = _ple_names(layer, c.split_ngram_parts)
        packed = (".scales", ".biases", ".qweight", ".qzeros")
        for name in names:
            if _ple_tensor(name) and name not in expected:
                raise ValueError(f"unknown PLE tensor {name}")
            if name.endswith(packed) and _text_tensor(name, include_mtp=use_mtp):
                raise ValueError(f"unexpected packed source plane {name}")
        if directory is not None:
            mismatch = expected ^ {n for n in index if _ple_tensor(n)}
            if mismatch:
                raise ValueError(f"missing or unexpected PLE tensor {min(mismatch)}")
            entries = WeightStream(root).entries
            # Inspect physical headers before WeightBundle combines affine planes
            # or filters out the draft. PLE hash metadata is separately checked as I64.
            for name, entry in entries.items():
                if name in expected or not _text_tensor(name, include_mtp=use_mtp):
                    continue
                if name.endswith(packed):
                    raise ValueError(f"unexpected packed source plane {name}")
                if entry.dtype != "BF16" and not (entry.dtype == "F32" and _qwen4_fp32_source(name)):
                    raise ValueError(f"expected BF16 source tensor {name}, got {entry.dtype}")
            for key, shape in qwen4_ple_weight_shapes(c, layer).items():
                entry = entries[key.replace(f"l{layer}.", f"model.language_model.layers.{layer}.")]
                if entry.dtype != "BF16" or entry.shape != shape:
                    raise ValueError(f"invalid PLE projection or gain {key}")
            metadata, _ = ple_table_layout(entries, layer, c.ngram_size, c.heads_per_ngram,
                                           c.ple_dim, c.split_ngram_parts)
            if int(max(metadata[0]))*(c.vocab-1) >= 1 << 63:
                raise ValueError("PLE multiplier exceeds the signed 64-bit token product bound")
        return layer
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError, OverflowError) as exc:
        _ple_error("metal4", quant, f"ple_layer_ids={text.get('ple_layer_ids')!r}: {exc}").require()


def check_qwen4_ple(raw, backend, quant, *, directory=None, names=(), source=None, use_mtp: bool = True):
    """Reject unsupported PLE evidence before any device or weight binding."""
    text = raw.get("text_config", raw)
    declared = next((v for config in (text, raw)
                     for v in (config.get("ple_layer_ids"), config.get("ple_layer_idx"))
                     if v is not None and v != [] and v != ()), None)
    if directory is not None and declared is None:
        index = Path(directory) / "model.safetensors.index.json"
        if index.is_file():
            names = json.loads(index.read_bytes())["weight_map"]
        else:
            from selkie.weight_stream import WeightStream
            names = [name for file in Path(directory).glob("*.safetensors") for name in WeightStream(file).entries]
    if declared is None:
        names = tuple(n for n in names if _ple_tensor(n))
        if not names:
            return None
    if (declared is None or backend not in ("auto", "metal4")
            or normalize_quant(quant) not in ("auto", "bf16", "q4_g64")):
        detail = f"ple_layer_ids={declared!r}" if declared is not None else f"tensor {names[0]}"
        _ple_error(backend, quant, detail).require()
    return validate_qwen4_ple_config(raw, directory=directory, names=names, quant=quant, source=source,
                                     use_mtp=use_mtp)


def backend_family_matrix(quant_format: str = "bf16") -> dict[str, dict[str, BackendCapability]]:
    """Return backend -> family -> verdict, without initializing any devices."""
    matrix = {}
    for key in _BACKENDS:
        adapter = resolve_backend_adapter(key)
        matrix[key] = {f: adapter.supports_hf_family(f, quant_format) for f in FAMILIES}
    return matrix


def _check_codec(backend, family, source, quant):
    """Explicit adapter calls and the loader must accept the same conversions."""
    if source != quant and not (source in _DENSE and quant in {"q4_g64", "q8"}):
        raise BackendUnavailableError(f"Cannot load {source} as {quant} on {backend} for {family}. Use quant='auto'.",
                                      backend=backend, requirement=source, hint="Use quant='auto'.")


def require_full_attention(text):
    """Common restrictions of the HIP and TPU serving kernels."""
    if any(text.get(k) for k in ("attention_bias", "mlp_bias", "use_bias", "qkv_bias")):
        raise ValueError("Projection biases are unsupported")
    if any(text.get(k, "silu") != "silu" for k in ("hidden_act", "hidden_activation")):
        raise ValueError("Expected SiLU activation")
    sliding = text.get("use_sliding_window")
    if sliding is not None and type(sliding) is not bool:
        raise ValueError("Expected boolean use_sliding_window")
    if (sliding is True or (sliding is None and text.get("sliding_window"))
            or any(kind != "full_attention" for kind in text.get("layer_types") or ())):
        raise ValueError("Expected full attention in every layer, sliding attention is unsupported")
    if text.get("partial_rotary_factor", 1.) != 1.:
        raise ValueError("Expected full RoPE (partial_rotary_factor=1.0)")


def _checkpoint_call(check, *args, use_mtp):
    """Keep the four-argument adapter API for backends without MTP options."""
    try:
        signature(check).bind(*args, use_mtp=use_mtp)
    except (TypeError, ValueError):
        return check(*args)
    return check(*args, use_mtp=use_mtp)


def _checkpoint_verdict(adapter, family, quant, source, raw, names, *, use_mtp=True):
    verdict = adapter.supports_hf_family(family, source)
    if verdict and source != quant:
        runtime = getattr(adapter, "supports_runtime_quant", adapter.supports_hf_family)
        verdict = runtime(family, quant)
    if verdict and hasattr(adapter, "validate_checkpoint"):
        try:
            _checkpoint_call(adapter.validate_checkpoint, raw, names, source, quant, use_mtp=use_mtp)
        except (ValueError, KeyError, TypeError) as exc:
            return BackendCapability(False, verdict.backend, family, quant, str(exc),
                                     "Use a compatible checkpoint or cpu_sme.", ("checkpoint layout",))
    return verdict


def adapter_options(loaded, backend, overrides):
    """Check direct adapter calls too, including a caller's runtime codec override."""
    options = dict(max_model_len=loaded.max_model_len, served_model_name=loaded.served_model_name,
                   tokenizer=loaded.tokenizer, quant=loaded.quant_format)
    options.update({k: v for k, v in overrides.items() if v is not None})
    if options["quant"] == "auto":
        options["quant"] = loaded.quant_format
    options["quant"] = normalize_quant(options["quant"])
    adapter = resolve_backend_adapter(backend)
    verdict = _checkpoint_verdict(adapter, loaded.family, options["quant"], loaded.source_format,
                                  loaded.raw_config, loaded.bundle.list_logical_tensors(),
                                  use_mtp=options.get("use_mtp", True))
    if loaded.family == "qwen4_35b_a3b":
        check_qwen4_ple(loaded.raw_config, verdict.backend, options["quant"],
                        names=loaded.bundle.list_logical_tensors(), source=loaded.source_format,
                        use_mtp=options.get("use_mtp", True))
    verdict.require()
    _check_codec(verdict.backend, loaded.family, loaded.source_format, options["quant"])
    BackendChecks(verdict.backend, verdict.backend).model_len(options["max_model_len"], loaded.max_model_len)
    return options


def _select(backend, family, quant, source, strict, directory, raw, names, *, use_mtp=True):
    candidates = _BACKENDS if backend == "auto" else (backend,)
    for key in candidates:
        adapter = resolve_backend_adapter(key)
        codec = quant
        if codec == "auto":
            codec = adapter.default_quant(family, source) if hasattr(adapter, "default_quant") else source
        verdict = _checkpoint_verdict(adapter, family, codec, source, raw, names, use_mtp=use_mtp)
        if not verdict:
            if backend != "auto" or key == "cpu_sme":
                verdict.require()
            continue
        if backend != "auto" and not strict:
            return key, adapter, codec
        if backend == "auto" and hasattr(adapter, "accepts_checkpoint"):
            if not _checkpoint_call(adapter.accepts_checkpoint, directory, raw, source, codec, use_mtp=use_mtp):
                continue
        if adapter.available():
            return key, adapter, codec
    requirement = {"tpu_pallas": "JAX with a TPU device", "cuda_cute": "CUDA driver and toolkit",
                   "rocm_hip": "gfx942 and hipcc", "metal4": "Apple Silicon with Metal 4",
                   "cpu_sme": "native CPU extension"}.get(backend, "an available serving backend")
    hint = "Try cpu_sme or install the matching runtime and check device access."
    raise BackendUnavailableError(f"{backend} unavailable for {family} ({codec}). Requires {requirement}. {hint}",
                                  backend=backend, requirement=requirement, hint=hint)


_GG_ARCH = dict(llama="llama", qwen2="qwen2", qwen3="qwen3", qwen3moe="qwen3_moe",
                mistral="mistral", gemma2="gemma2", gemma3="gemma3_text", phi3="phi3",
                deepseek2="deepseek_v2", mixtral="mixtral")
_GG_ROPE = {"short_factor": "rope_factors_short.weight", "long_factor": "rope_factors_long.weight"}


def _check_gg_geometry(layers, experts, shapes):
    if type(layers) is not int or not 1 <= layers <= 1024:
        raise ValueError("GGUF block_count must be between 1 and 1024")
    if type(experts) is not int or not 0 <= experts <= 4096:
        raise ValueError("GGUF expert_count must be between 0 and 4096")
    if shapes is None:
        return
    if layers > len(shapes):
        raise ValueError("GGUF block_count exceeds tensor inventory")
    stacked = False
    for name, shape in shapes.items():
        if len(shape) == 3 and ("_exps." in name or ".experts." in name):
            if shape[0] != experts:
                raise ValueError(f"GGUF expert_count disagrees with {name}")
            stacked = True
    if not stacked and experts > len(shapes):
        raise ValueError("GGUF expert_count exceeds tensor inventory")


def _gg_phi_rope(text, bundle):
    scaling = dict(text.get("rope_scaling") or {})
    names = set(bundle.list_logical_tensors())
    missing = {k: v for k, v in _GG_ROPE.items() if k not in scaling and v in names}
    if not missing:
        return
    if not (scaling.get("type") or scaling.get("rope_type")):
        scaling["rope_type"] = "longrope"
    with bundle.mapped(names=missing.values()) as planes:
        for key, name in missing.items():
            entry = bundle[name]
            if len(entry.shape) != 2 or entry.shape[0] != 1 or entry.shape[1] > 65536:
                raise ValueError(f"Invalid GGUF rotary vector {name}")
            scaling[key] = decode_packed(entry.scheme, planes[name]).reshape(-1).tolist()
    text["rope_scaling"] = scaling


def gguf_metadata_to_hf_config(meta: Mapping[str, object],
                               tensor_shapes: Mapping[str, tuple[int, ...]] | None = None) -> dict[str, object]:
    """Translate GGUF v3 text metadata and logical (rows, columns) tensor shapes."""
    arch = meta.get("general.architecture")
    if not isinstance(arch, str) or arch not in _GG_ARCH:
        raise ValueError(f"Unsupported GGUF general.architecture {arch!r}")
    fields = {k.removeprefix(arch+"."): v for k, v in meta.items() if k.startswith(arch+".")}
    experts = fields.get("expert_count", 0)
    _check_gg_geometry(fields.get("block_count", 1), experts, tensor_shapes)
    family = "mixtral" if arch == "llama" and experts else _GG_ARCH[arch]
    expert_key = {"deepseek_v2": "n_routed_experts", "mixtral": "num_local_experts"}.get(family, "num_experts")
    names = {
        "block_count": "num_hidden_layers", "embedding_length": "hidden_size",
        "attention.head_count": "num_attention_heads", "attention.head_count_kv": "num_key_value_heads",
        "attention.key_length": "head_dim", "feed_forward_length": "intermediate_size",
        "context_length": "max_position_embeddings", "attention.layer_norm_rms_epsilon": "rms_norm_eps",
        "rope.freq_base": "rope_theta", "rope.dimension_count": "rope_dim",
        "attention.sliding_window": "sliding_window", "attn_logit_softcapping": "attn_logit_softcapping",
        "final_logit_softcapping": "final_logit_softcapping", "vocab_size": "vocab_size",
        "expert_count": expert_key, "expert_used_count": "num_experts_per_tok",
        "expert_group_count": "n_group", "expert_group_used_count": "topk_group",
        "expert_feed_forward_length": "moe_intermediate_size", "expert_shared_count": "n_shared_experts",
        "expert_weights_norm": "norm_topk_prob", "expert_weights_scale": "routed_scaling_factor",
        "leading_dense_block_count": "first_k_dense_replace", "attention.kv_lora_rank": "kv_lora_rank",
        "attention.q_lora_rank": "q_lora_rank", "attention.value_length": "v_head_dim",
    }
    raw = {dest: fields[key] for key, dest in names.items() if key in fields}
    raw["model_type"] = family
    heads = raw.get("num_attention_heads")
    if heads:
        raw.setdefault("num_key_value_heads", heads)
        if "hidden_size" in raw:
            raw.setdefault("head_dim", raw["hidden_size"] // heads)
    if "rope_dim" in raw and raw.get("head_dim"):
        if arch == "deepseek2":
            raw["qk_rope_head_dim"] = raw["rope_dim"]
            if "attention.key_length" in fields:
                raw["qk_nope_head_dim"] = raw["head_dim"] - raw["rope_dim"]
        else:
            raw["partial_rotary_factor"] = raw["rope_dim"] / raw["head_dim"]
    if family in ("qwen2", "qwen3", "qwen3_moe") and raw.get("sliding_window"):
        raw["use_sliding_window"] = True
        if "num_hidden_layers" in raw:
            raw["max_window_layers"] = raw["num_hidden_layers"]
            # GGUF's global window applies to every layer, independent of
            # HF's version-dependent interpretation of max_window_layers.
            raw["layer_types"] = ["sliding_attention"] * raw["num_hidden_layers"]
    if arch == "deepseek2":
        raw.setdefault("q_lora_rank", None)
        gating = fields.get("expert_gating_func")
        if gating in (1, "softmax"):
            raw["scoring_func"] = "softmax"
        elif gating in (2, "sigmoid"):
            raw["scoring_func"] = "sigmoid"
        has_exp_bias = (tensor_shapes is not None
                        and any(k.endswith(".exp_probs_b.bias") for k in tensor_shapes))
        if raw.get("scoring_func") == "sigmoid" or has_exp_bias:
            raw["model_type"] = "deepseek_v3"
            raw.setdefault("scoring_func", "sigmoid")
            raw.setdefault("n_group", 1)
            raw.setdefault("topk_group", 1)
            raw["topk_method"] = "noaux_tc"
        elif raw.get("n_group", 1) > 1:
            raw.setdefault("topk_method", "group_limited_greedy")
    if arch == "mixtral" and "moe_intermediate_size" in raw:
        raw["intermediate_size"] = raw["moe_intermediate_size"]
    scaling = {k.removeprefix("rope.scaling."): v for k, v in fields.items() if k.startswith("rope.scaling.")}
    if "original_context_length" in scaling:
        scaling["original_max_position_embeddings"] = scaling.pop("original_context_length")
    if scaling.get("type") == "none":
        scaling.clear()
    raw["rope_scaling"] = scaling or None
    raw.setdefault("rope_theta", 10000.)
    for key in ("bos_token_id", "eos_token_id"):
        if "tokenizer.ggml."+key in meta:
            raw[key] = meta["tokenizer.ggml."+key]
    tokens = meta.get("tokenizer.ggml.tokens")
    if isinstance(tokens, (tuple, list)) and tokens:
        raw["vocab_size"] = len(tokens)
    if tensor_shapes is not None:
        if "token_embd.weight" in tensor_shapes:
            raw.setdefault("vocab_size", tensor_shapes["token_embd.weight"][0])
        raw["tie_word_embeddings"] = "output.weight" not in tensor_shapes
        raw["attention_bias"] = any(f"blk.0.attn_{k}.bias" in tensor_shapes for k in ("q", "k", "v", "qkv", "output"))
        raw["mlp_bias"] = any(f"blk.0.ffn_{k}.bias" in tensor_shapes for k in ("gate", "up", "down", "gate_up"))
    return raw


def _gg_tokenizer(meta, raw):
    fields = {k.removeprefix("tokenizer.ggml."): v for k, v in meta.items() if k.startswith("tokenizer.ggml.")}
    tokens = fields.get("tokens")
    if not isinstance(tokens, list) or not tokens or not all(isinstance(t, str) and t for t in tokens):
        raise ValueError("Expected GGUF tokenizer.ggml.tokens or an adjacent tokenizer.json or tokenizer.model")
    types = fields.get("token_type", [1] * len(tokens))
    scores = fields.get("scores", [0.] * len(tokens))
    if (not isinstance(types, list) or not isinstance(scores, list) or len(types) != len(tokens)
            or len(scores) != len(tokens) or any(k not in range(1, 7) for k in types)):
        raise ValueError("Invalid GGUF vocabulary, token types or scores")
    unused = {i: t for i, t in enumerate(tokens) if types[i] == 5}
    vocab = {word: i for i, word in enumerate(tokens) if i not in unused}
    if len(vocab)+len(unused) != len(tokens):
        raise ValueError("Duplicate GGUF vocabulary entry")
    model = dict(type="BPE", vocab=vocab, merges=fields.get("merges", []), unused_tokens=unused)
    kind = fields.get("model", "gpt2")
    pre = fields.get("pre")
    modern = pre in ("llama-bpe", "llama3", "qwen2", "deepseek-llm", "deepseek-r1-qwen")
    sp = kind in ("t5", "spm", "unigram", "llama") and not modern and not model["merges"]
    if sp:
        normal = {t: scores[i] for t, i in vocab.items() if types[i] == 1}
        byte_ids = {t: i for t, i in vocab.items() if types[i] == 6}
        model.update(byte_ids=byte_ids, byte_fallback=bool(byte_ids),
                     unk_id=types.index(2) if 2 in types else None)
        if kind == "llama":
            model["sp_scores"] = normal
        else:
            model.update(type="Unigram", vocab=[(i, t, scores[i]) for t, i in vocab.items()],
                         normal_tokens=set(normal))
    added = [dict(content=t, id=i, special=types[i] == 3) for t, i in vocab.items() if types[i] in (3, 4)]
    options = {k: fields[k] for k in ("bos_token_id", "eos_token_id", "add_bos_token", "add_eos_token")
               if k in fields}
    for key, dest in (("unknown_token_id", "unk_token_id"), ("padding_token_id", "pad_token_id")):
        if key in fields:
            options[dest] = fields[key]
    options["chat_template"] = meta.get("tokenizer.chat_template")
    data = dict(model=model, added_tokens=added)
    if modern:
        pattern = r"\d{1,3}" if pre in ("llama-bpe", "llama3") else r"\d"
        data["pre_tokenizer"] = dict(type="Sequence", pretokenizers=[
            dict(type="Split", pattern=pattern), dict(type="ByteLevel", add_prefix_space=fields.get("add_space_prefix", False))])
    elif "add_space_prefix" in fields or sp:
        data["pre_tokenizer"] = dict(type="Metaspace" if sp else "ByteLevel",
                                     add_prefix_space=fields.get("add_space_prefix", any(t.startswith("▁") for t in vocab)))
    tokenizer = Tokenizer(data, options, raw)
    stops = list(tokenizer.eos_token_ids)
    for key in ("eos_token_id", "eot_token_id", "eom_token_id", "eos_token_ids"):
        ids = fields.get(key, [])
        for i in ids if isinstance(ids, list) else [ids]:
            if type(i) is not int or not 0 <= i < len(tokens) or i in unused:
                raise ValueError(f"Invalid GGUF {key}")
            stops.append(i)
    tokenizer.eos_token_ids = tuple(dict.fromkeys(stops))
    return tokenizer


_GG_NAMES = {"token_embd": "embed_tokens", "output_norm": "norm", "output": "lm_head",
             "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm",
             "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
             "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
             "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
             "post_attention_norm": "post_attention_layernorm", "attn_post_norm": "post_attention_layernorm",
             "ffn_post_norm": "post_feedforward_layernorm", "post_ffw_norm": "post_feedforward_layernorm",
             "ffn_gate_inp": "mlp.gate",
             "attn_qkv": "self_attn.qkv_proj", "ffn_gate_up": "mlp.gate_up_proj",
             "attn_q_a": "self_attn.q_a_proj", "attn_q_b": "self_attn.q_b_proj",
             "attn_q_a_norm": "self_attn.q_a_layernorm", "attn_kv_a_norm": "self_attn.kv_a_layernorm",
             "attn_kv_a_mqa": "self_attn.kv_a_proj_with_mqa", "attn_kv_b": "self_attn.kv_b_proj",
             "ffn_gate_inp_shexp": "mlp.shared_expert_gate",
             **{f"ffn_{proj}{suffix}": f"mlp.{base}{proj}_proj"
                for proj in ("gate", "up", "down")
                for suffix, base in (("", ""), ("_exps", "experts."), ("_shexp", "shared_expert."))}}


def _gg_name(name):
    expert = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)\.(\d+)\.weight", name)
    if expert:
        return f"layers.{expert[1]}.mlp.experts.{expert[3]}.{expert[2]}_proj.weight"
    exp_bias = re.fullmatch(r"blk\.(\d+)\.exp_probs_b\.bias", name)
    if exp_bias:
        return f"layers.{exp_bias[1]}.mlp.gate.e_score_correction_bias"
    root, _, suffix = name.rpartition(".")
    layer = re.fullmatch(r"blk\.(\d+)\.(\w+)", root)
    label = layer[2] if layer else root
    if label not in _GG_NAMES:
        return name
    return (f"layers.{layer[1]}." if layer else "") + _GG_NAMES[label] + "." + suffix


@dataclass(frozen=True)
class _Source:
    name: str
    expert: int | None = None
    rows: tuple[int, int] | None = None


def _qwen4_key(key, kinds):
    """Map indexed Qwen4 short names and HF text names to the frontend ABI."""
    local_name = key.removeprefix("model.").removeprefix("language_model.")
    if local_name in ("embed_tokens", "lm_head"):
        return local_name + ".weight"
    if local_name == "mixer.hc_norm":
        return local_name + ".weight"
    short = re.fullmatch(r"l(\d+)\.(.+)", local_name)
    if short:
        layer, suffix = int(short[1]), short[2]
        if layer >= len(kinds):
            raise ValueError(f"Invalid Qwen4 layer {layer}")
        linear = kinds[layer] == "linear_attention"
        label = suffix.removesuffix(".weight")
        if label in ("attn_hc", "mlp_hc") or label.startswith(("attn_hc.", "mlp_hc.")):
            local = suffix + ".weight" if suffix.endswith(".hc_norm") else suffix
        elif label in ("moe_gu", "moe_down") or label.startswith("experts."):
            local = "mlp." + {"moe_gu": "experts.gate_up_proj", "moe_down": "experts.down_proj"}.get(label, label)
        elif label in ("gate_proj", "up_proj", "down_proj"):
            local = "mlp.shared_expert." + label + ".weight"
        elif label in ("router", "shared_expert_gate"):
            local = "mlp." + ("gate" if label == "router" else label) + ".weight"
        elif linear:
            label = {"o_proj": "out_proj", "delta_conv": "conv1d", "delta_norm": "norm"}.get(label, label)
            local = "linear_attn." + label + ("" if label in ("A_log", "dt_bias") else ".weight")
        else:
            local = "self_attn." + label + ".weight"
        return f"layers.{layer}.{local}"
    for old, new in (("linear_attn.in_proj_", "linear_attn."),
                     ("self_attn.q_proj", "self_attn.q_gate_proj"),
                     ("self_attn.indexer.index_qk_proj", "self_attn.index_qk"),
                     ("self_attn.indexer.q_layernorm", "self_attn.index_q_norm"),
                     ("self_attn.indexer.k_layernorm", "self_attn.index_k_norm"),
                     ("attn_hyper_connection", "attn_hc"), ("mlp_hyper_connection", "mlp_hc"),
                     ("hyper_connection_mixer", "mixer"), ("input_mix_weight_down.weight", "down"),
                     ("input_mix_weight_up.weight", "up"), ("block_inject_weight.weight", "block_inject")):
        key = key.replace(old, new)
    return key


def _text_tensor(name, *, include_mtp=False):
    parts = name.split(".")
    return not (name.endswith("rotary_emb.inv_freq") or (not include_mtp and "mtp" in parts)
                or any(part in parts for part in ("vision", "vision_tower", "visual", "vision_model",
                                                   "multi_modal_projector")))


def _inventory(bundle, config):
    gguf = bundle.source_manifest()["source_format_tag"] == "gguf_v3"
    shapes, sources, sizes = {}, {}, {}

    def add(key, shape, name, expert=None, rows=None):
        if gguf and config.model_type == "mixtral":
            key = key.replace(".mlp.", ".block_sparse_moe.")
            for proj, label in (("gate_proj", "w1"), ("down_proj", "w2"), ("up_proj", "w3")):
                key = key.replace("."+proj+".", "."+label+".")
        if key in shapes:
            raise ValueError(f"Duplicate tensor {key}")
        shapes[key], sources[key] = shape, _Source(name, expert, rows)

    for name, entry in bundle.entries.items():
        if gguf and (name == "rope_freqs.weight" or name in _GG_ROPE.values()):
            continue
        roles = dict(entry.parts[0][3])
        codes = roles["codes"]
        fmt = entry.scheme.format
        fmt = "fp8_" + entry.scheme.packing_order if fmt.startswith("fp8") else normalize_quant(fmt)
        sizes[fmt] = sizes.get(fmt, 0) + codes.nbytes
        if codes.name.endswith("_blocks"):
            for plane in roles.values():
                add(plane.name, plane.shape, name)
        else:
            key = _gg_name(name) if gguf else name
            shape = entry.shape
            if gguf and config.model_type.startswith("gemma") and ".ffn_norm." in name:
                key = key.replace("post_attention_layernorm", "pre_feedforward_layernorm")
            if gguf and config.model_type == "deepseek_v3":
                key = key.replace(".shared_expert.", ".shared_experts.")
            if gguf and config.model_type == "phi3" and ".ffn_up." in name:
                key = key.replace(".up_proj.", ".gate_up_proj.")
            if config.model_type == "qwen4_35b_a3b":
                key = _qwen4_key(key, config.params["layer_types"])
            # Stacked exporters supply one physical tensor for all the
            # per-expert HF keys. Gate and up occupy consecutive row ranges.
            if len(shape) == 3 and config.model_type in ("qwen3_moe", "qwen4_35b_a3b", "deepseek_v3", "mixtral"):
                match = re.fullmatch(r"(.+\.mlp\.)(?:switch_mlp|experts)\.(gate_up|gate|up|down)_proj(?:\.weight)?", key)
                if match:
                    labels = match[2].split("_")
                    count, n, k = shape
                    if n % len(labels):
                        raise ValueError(f"Invalid fused rows in {name}")
                    width = n // len(labels)
                    for expert in range(count):
                        for i, label in enumerate(labels):
                            dest = f"{match[1]}experts.{expert}.{label}_proj.weight"
                            add(dest, (width, k), name, expert, (i*width, (i+1)*width))
                    continue
            if len(codes.shape) == 1 or (gguf and shape[0] == 1 and ("norm" in key or key.endswith((".bias", ".e_score_correction_bias")))):
                shape = shape[1:]
            add(key, shape, name)
    if not sizes:
        raise ValueError("Empty text checkpoint")
    packed = sizes.keys() - _DENSE
    if not gguf and len(packed) > 1:
        raise ValueError(f"Mixed packed formats {sorted(packed)} require separate projection codecs")
    return shapes, sources, "gguf" if gguf else max(packed or sizes, key=sizes.get)


def _slice(array: np.ndarray, part: WeightBinding) -> np.ndarray:
    # Bundle vectors are promoted to rows. MXFP4 already has logical K.
    shape = part.source_shape
    if part.role == "blocks":
        shape = (*shape[:-2], shape[-2] * 32)
    array = array.reshape(shape)
    if part.rows or part.stride:
        index = [slice(None)] * array.ndim
        index[part.axis] = slice(*part.rows) if part.rows else slice(part.offset, None, part.stride)
        array = array[tuple(index)]
    return array.swapaxes(-1, -2) if part.transpose else array


@dataclass
class LoadedHFModel:
    model_path: Path
    raw_config: dict
    hf_config: HFTextConfig
    family: str
    quant_format: str
    _lowered: LoweredHFModel | None
    bundle: WeightBundle
    tokenizer: Tokenizer
    backend: str
    dtype: str
    max_model_len: int
    mechanics: frozenset[str]
    source_format: str
    served_model_name: str | None
    _sources: dict[str, _Source] = field(repr=False)
    has_ple: bool = False
    _closed: bool = field(default=False, init=False)

    @property
    def lowered(self) -> LoweredHFModel:
        if self.has_ple:
            raise BackendUnavailableError(
                "Generic CoreIR cannot represent PLE. Use the native metal4 adapter with "
                "instantiate_engine=True or from_hf_bundle.", backend="metal4", requirement="PLE")
        assert self._lowered is not None
        return self._lowered

    def _decode(self, name, scheme, planes):
        if self.backend == "rocm_hip" and scheme.packing_order == "e4m3fn":
            scales = planes.scales
            if scales.dtype == np.uint16:
                scales = decode_bf16(scales)
            codes, scales = convert_e4m3fn_to_e4m3fnuz(planes.codes, scales)
            planes = PackedPlanes(codes, scales)
            scheme = replace(scheme, packing_order="e4m3fnuz")
        return decode_packed(scheme, planes)

    def _layout(self, name, array):
        # GGML interleaves the two rotary halves for Llama-family Q/K projections.
        is_gg_qk = (re.fullmatch(r"blk\.\d+\.attn_[qk]\.weight", name)
                    or (self.source_format == "gguf"
                        and re.fullmatch(r"layers\.\d+\.self_attn\.[qk]_proj\.weight", name)))
        if self.family in ("llama", "mistral", "mixtral") and is_gg_qk:
            p = self.hf_config.params
            d = p["head_dim"]
            r = int(round(p.get("rope_dim", d * p.get("partial_rotary_factor", 1))))
            if r >= d:
                array = array.reshape(-1, d // 2, 2, array.shape[-1]).swapaxes(1, 2).reshape(array.shape)
            elif r > 0:
                heads = array.reshape(-1, d, array.shape[-1]).copy()
                heads[:, :r] = (heads[:, :r].reshape(-1, r // 2, 2, array.shape[-1])
                                .swapaxes(1, 2).reshape(-1, r, array.shape[-1]))
                array = heads.reshape(array.shape)
        return array

    def bind_weights(self, *, dtype=np.float32) -> dict[str, np.ndarray]:
        """Materialize owned canonical arrays, including tied aliases."""
        if self.has_ple:
            raise BackendUnavailableError(
                "Generic weight binding omits PLE. Use the native metal4 adapter with "
                "instantiate_engine=True or from_hf_bundle.", backend="metal4", requirement="PLE")
        return self._bind(dtype)

    def _bind(self, dtype, retain_packed=None, consume=None):
        """Read in shard order. A native consumer can take each completed binding.

        With dtype=None keep dense planes in wire precision (including BF16
        bits). No mmap-backed value escapes the shard callback.
        """
        if self._closed:
            raise RuntimeError("HF checkpoint closed")
        weights, entries = self.lowered.weights, self.bundle.entries
        uses = defaultdict(list)
        values, pending = {}, {}
        for key, parts in weights.parts.items():
            if key not in weights.aliases:
                for part in parts:
                    if part.role != "scales":
                        uses[self._sources[part.source].name].append((key, part))

        def visit(name, planes):
            scheme = entries[name].scheme
            decoded = None
            for key, part in uses[name]:
                parts, source = weights.parts[key], self._sources[part.source]
                if retain_packed and retain_packed(key, parts, source, scheme, planes):
                    continue
                if decoded is None:
                    raw = (planes.codes if dtype is None and scheme.format in _DENSE
                           else self._decode(name, scheme, planes))
                    if (self.source_format == "gguf" and self.family in ("gemma2", "gemma3_text")
                            and key.endswith("norm.weight")):
                        # GGML stores the effective gain. CoreIR adds the HF unit offset.
                        raw = decode_bf16(raw) if raw.dtype == np.uint16 else raw
                        raw = raw.astype(dtype or np.float32, copy=False) - 1.
                    decoded = np.asarray(raw, dtype=dtype)
                array = decoded
                if source.expert is not None:
                    array = array[source.expert, slice(*source.rows)]
                array = self._layout(key, _slice(array, part))
                if part.expert is not None:
                    if key not in pending:
                        formats = {entries[self._sources[p.source].name].scheme.format for p in parts}
                        precision = np.float32 if dtype is None and len(formats) > 1 else array.dtype
                        pending[key] = [np.empty((len(parts), *array.shape), precision), len(parts)]
                    stack = pending[key]
                    if array.dtype == np.uint16 and stack[0].dtype == np.float32:
                        array = decode_bf16(array)
                    stack[0][part.expert] = array
                    stack[1] -= 1
                    if stack[1]:
                        continue
                    array, _ = pending.pop(key)
                else:
                    array = array.copy()
                if consume is None or not consume(key, array):
                    values[key] = array

        self.bundle.visit_shards(uses, visit)
        if pending:
            raise ValueError(f"Incomplete expert stack {next(iter(pending))}")
        for key, other in weights.aliases.items():
            # A streaming consumer that took ownership also owns its aliases.
            if other in values:
                values[key] = values[other]
        return values

    def apply_chat_template(self, messages, **kwargs) -> str:
        return self.tokenizer.apply_chat_template(messages, **kwargs)

    def close(self) -> None:
        # WeightBundle holds descriptors only. All mmap borrows end inside bind_weights.
        self._closed = True

    def __enter__(self) -> LoadedHFModel:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def load_generation_eos_ids(path: Path, vocab_size: int) -> tuple[int, ...]:
    """Read generation stops without changing the model's EOS boundary."""
    if not path.is_file():
        return ()
    eos = json.loads(path.read_bytes()).get("eos_token_id", [])
    ids = eos if isinstance(eos, list) else [eos]
    return tuple(dict.fromkeys(i for i in ids if type(i) is int and 0 <= i < vocab_size))


def load_checkpoint_tokenizer(directory, checks):
    """Resolve local tokenizer assets and merge generation stops without changing model EOS."""
    root = Path(directory)
    compat = root / "tokenizer-compat"
    use_compat = (not (root / "tokenizer.json").is_file() and not (root / "tokenizer.model").is_file()
                  and (compat / "tokenizer.json").is_file())
    tokenizer = checks.tokenizer(compat if use_compat else root)
    if tokenizer.chat_template and {"<|im_start|>", "<|im_end|>"} <= tokenizer.vocab.keys():
        try:
            tokenizer.apply_chat_template([{"role": "user", "content": ""}], add_generation_prompt=True)
        except jinja_mini.UnsupportedChatTemplateError:
            tokenizer.chat_template = "chatml"
    generation = root / "generation_config.json"
    with checks.require(f"cannot load {generation}", "valid generation_config.json",
                        "Check the checkpoint's generation settings."):
        stops = load_generation_eos_ids(generation, tokenizer.vocab_size)
        if stops:
            tokenizer.eos_token_ids = tuple(dict.fromkeys((*tokenizer.eos_token_ids, *stops)))
    return tokenizer


def load_hf_model(model_dir: str | Path, backend: str = "auto", dtype: str = "auto", *,
                  quant: str = "auto", max_model_len: int | None = None,
                  served_model_name: str | None = None, tokenizer: Tokenizer | None = None,
                  instantiate_engine: bool = False, strict_backend: bool = True,
                  **engine_kwargs) -> LoadedHFModel | ServeEngine:
    """Load a local HF checkpoint or standalone GGUF with embedded metadata.

    Return a verified LoadedHFModel by default, or an independently owned
    ServeEngine with instantiate_engine=True. For offline inspection of a
    named backend strict_backend=False skips hardware discovery only.
    """
    path = Path(model_dir)
    is_directory = path.is_dir()
    directory = path if is_directory else path.parent
    backend = normalize_backend_name(backend)
    checks = BackendChecks(backend, "HF")
    if is_directory and not any(path.glob("*.safetensors")):
        files = [f for f in path.iterdir() if f.is_file() and f.suffix.lower() == ".gguf"]
        if len(files) > 1:
            raise ValueError("Multiple GGUF files. Select a single checkpoint file.")
        if files:
            path = files[0]
    gguf = path.is_file() and path.suffix.lower() == ".gguf"
    bundle = WeightBundle(path, include=_text_tensor) if gguf else None
    # An explicitly selected GGUF describes itself. Keep sidecars for older
    # exports without architecture metadata and HF directories with a config.
    embedded = gguf and (not (directory / "config.json").is_file()
                         or (not is_directory and "general.architecture" in bundle.gguf_metadata))
    if embedded:
        raw = gguf_metadata_to_hf_config(bundle.gguf_metadata, {k: e.shape for k, e in bundle.entries.items()})
        if "num_hidden_layers" not in raw:
            raise ValueError("Missing GGUF block_count")
    else:
        raw = checks.config(directory)
    text = raw.get("text_config", raw)
    if not isinstance(text, dict):
        raise ValueError("expected a text configuration")
    text = normalized_text_config(raw)
    if gguf:
        if not embedded:
            experts = text.get("num_local_experts", text.get("n_routed_experts", text.get("num_experts", 0)))
            _check_gg_geometry(text.get("num_hidden_layers"), experts, {k: e.shape for k, e in bundle.entries.items()})
        if text.get("model_type") == "phi3":
            _gg_phi_rope(text, bundle)
    ple = None
    use_mtp = engine_kwargs.get("use_mtp", True)
    if is_qwen4_config(raw):
        ple = check_qwen4_ple(raw, backend, quant, directory=directory if path.is_dir() else None,
                              use_mtp=use_mtp)
        if ple is not None:
            if not path.is_dir():
                _ple_error(backend, quant, "expected an indexed PLE directory").require()
            backend = "metal4"
            q = normalize_quant(quant)
            quant = "q4_g64" if q == "auto" else q
            from selkie.models.qwen4 import qwen4_weight_config
            c, _, _ = qwen4_weight_config(text, quant, None, ...)
            text.update(streams=c.streams, hc_rank=c.hc_rank, index_heads=c.index_heads,
                        index_dim=c.index_dim, budget=c.budget, rope_dim=c.rope_dim)
        text = dict(text, model_type="qwen4_35b_a3b")
        if text.get("layer_types") is not None:
            aliases = {"delta": "linear_attention", "linear": "linear_attention",
                       "deltanet": "linear_attention", "qsa": "full_attention",
                       "full": "full_attention", "sparse_attention": "full_attention"}
            text["layer_types"] = [aliases.get(k, k) for k in text["layer_types"]]
    config = parse_hf_config(dict(raw, text_config=text))
    family = config.model_type

    def include(name):
        if family == "qwen4_35b_a3b" and _ple_tensor(name):
            if ple is None:
                _ple_error(backend, quant, f"tensor {name}").require()
            return False
        return _text_tensor(name)

    if bundle is None:
        bundle = WeightBundle(path, include=include)
    shapes, sources, source = _inventory(bundle, config)
    if family == "qwen4_35b_a3b":
        check_qwen4_ple(raw, backend, quant, names=bundle.list_logical_tensors(), source=source,
                        use_mtp=use_mtp)
    quant = normalize_quant(quant)
    dtype = (source if source in _DENSE else "f32") if dtype == "auto" else normalize_quant(dtype)
    if dtype not in _DENSE:
        raise ValueError(f"Unsupported dtype {dtype!r}")
    backend, adapter, quant = _select(backend, family, quant, source, strict_backend, directory, raw,
                                      bundle.list_logical_tensors(), use_mtp=use_mtp)
    checks = BackendChecks(backend, "HF")
    _check_codec(backend, family, source, quant)
    limit = config.params.get("max_position_embeddings", config.params.get("max_len"))
    use_default = max_model_len is None or (gguf and max_model_len == 4096)
    length = min(4096, limit or 4096) if use_default else max_model_len
    checks.model_len(length, limit)
    weights = canonicalize_weight_keys(config, shapes)
    has_ple = ple is not None
    if has_ple:
        lowered = None
        mechanics = frozenset({"qwen4_ple"})
    else:
        entries = bundle.entries
        nvfp4 = frozenset(key for key, parts in weights.parts.items()
                          if any(entries[sources[part.source].name].scheme.format == "nvfp4_g16" for part in parts))
        lowered = lower_hf_config_to_coreir(config, weights, ring_cap=length, verify=True, nvfp4_weights=nvfp4)
        config, mechanics = lowered.config, lowered.mechanics
    if tokenizer is None:
        if gguf and not any((directory / f).is_file() for f in ("tokenizer.json", "tokenizer.model",
                                                                "tokenizer-compat/tokenizer.json")):
            tokenizer = _gg_tokenizer(bundle.gguf_metadata, raw)
        else:
            tokenizer = load_checkpoint_tokenizer(directory, checks)
    checks.vocabulary(tokenizer, config.params.get("unpadded_vocab_size") or config.params["vocab_size"])
    loaded = LoadedHFModel(path, raw, config, family, quant, lowered, bundle, tokenizer,
                           backend, dtype, length, mechanics, source, served_model_name, sources,
                           has_ple=has_ple)
    if not instantiate_engine:
        return loaded
    with loaded:
        return adapter.from_hf_bundle(loaded, **engine_kwargs)
