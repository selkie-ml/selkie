"""Pure signature construction and independent factory ABI reconstruction."""
from dataclasses import replace
from inspect import signature
import math

from .._schedule import Schedule
from ..contracts import require
from ..ir import KernelSpec, LastTileWins, QuantizedContract, SegmentedGridUnion, TensorSpec
from ..schedule import O_PROJ_SPLITS, PROJ6_SPLITS


def _t(name, dtype, *shape, layout="row_major"):
    return TensorSpec(name, dtype, shape, layout=layout)


BF, F, U, I = "bfloat16", "float32", "uint32", "int32"


class _Signature(Schedule):
    """Stop factory expansion at the typed ABI, before shader generation."""


def _stage_io(spec, sched):
    partials = TensorSpec("partials", "int32", (sched.split_k, spec.params["m"], spec.params["n"]))
    a = tuple(t for t in spec.inputs if t.name in ("x", "w"))
    b = (partials,) + tuple(t for t in spec.inputs if t not in a)
    return ((a, (replace(partials, space="device"),)), (b, spec.outputs))


def _arch_codec(arch):
    if isinstance(arch, SegmentedGridUnion) and arch.segments:
        arch = arch.segments[0]
    return arch.codec if isinstance(arch, QuantizedContract) else None


def _q_end(nq):
    require(type(nq) is int and nq in (3480, 6552), "invalid paired QKV width")
    return (nq + 63) // 64


def proj6_coeff_layout(has_bias, nq: int = 6552, *, codec="w8a8_nax", split_k=1):
    """FP32 views in the immutable coefficient buffer, in binding order."""
    require(codec in ("w8a8_nax", "w4a8_nax"), "invalid projection codec")
    _q_end(nq)
    widths = (("q", nq), ("k", 1024), ("v", 1024))
    if codec == "w4a8_nax":
        require(type(split_k) is int and split_k >= 1, "invalid projection split")
        scales = tuple((prefix + plane, (split_k, width)) for plane, width in widths for prefix in "sb")
    else:
        scales = tuple(("s" + plane, (width,)) for plane, width in widths)
    fields = (*scales, ("q_scale", (24, 128)), ("rel_scale", (24, 16)), ("config", (5,)),
              ("k_taps", (4, 1024)), ("k_bias", (1024,)),
              ("v_taps", (4, 1024)), ("v_bias", (1024,)))
    return tuple((key, shape) for key, shape in fields if has_bias or not key.endswith("_bias"))


def validate_projection_split(name, sched, *, k, m, local_quant=False):
    """Check a fused projection's INT32 piece, rendezvous and staging contract."""
    paired = name == "proj6_post_qkv_n64"
    gate = name == "o_gate_nax_n64"
    require(paired or gate or name == "o_proj_int32_splitk_conv_res", "unknown projection")
    require(type(local_quant) is bool and not ((paired or gate) and local_quant), "invalid local quantization")
    split = sched.split_k
    require(type(m) is int and 1 <= m <= 8 and type(k) is int and 0 < k < 131072,
            "invalid projection rows or overflowing INT32 dot")
    allowed = (1, 2, 4) if gate else PROJ6_SPLITS if paired else O_PROJ_SPLITS
    require(type(split) is int and split in allowed
            and k % (32 * split) == 0, "invalid or unaligned projection split")
    require(sched.sync_mode == ("none" if split == 1 else "ltw_slab"),
            "invalid projection split synchronization")
    if local_quant:
        require(m * (k // split) <= 32768, "staged local quantization exceeds 32 KiB")


def check_projection_params(name, sched, p):
    # Legacy prequantized outputs may use separate producer and reducer launches.
    if name == "proj6_post_qkv_n64":
        _q_end(p.get("nq", 6552))
        require(type(p.get("emit_oq", True)) is bool, "invalid emit_oq")
    if name in ("proj6_post_qkv_n64", "o_gate_nax_n64") or (
            name == "o_proj_int32_splitk_conv_res" and p.get("local_quant")):
        validate_projection_split(name, sched, k=p.get("k"), m=p.get("m"),
                                  local_quant=p.get("local_quant", False))
        require(p.get("split_k", sched.split_k) == sched.split_k, "projection split mismatch")


def paired_qkv_owners(nq: int = 6552) -> tuple[tuple[int, ...], ...]:
    """Each unsplit threadgroup owns a whole 128-column head or a Q suffix panel."""
    # K and V both restart pair parity at their odd plane origin.
    q_end = _q_end(nq)
    pairs = tuple((i, i + 1) for i in range(0, 48, 2))
    singles = tuple((i,) for i in range(48, q_end))
    kv = tuple((i, i + 1) for base in (q_end, q_end + 16) for i in range(base, base + 16, 2))
    return pairs + singles + kv


def kernel_signature(name, arch, inputs, outputs, sched, p, *, lpt_families, slab_words, stride):
    inputs, outputs = list(inputs), list(outputs)
    check_projection_params(name, sched, p)
    if name == "proj6_post_qkv_n64":
        if not p.get("emit_oq", True):
            outputs = [t for t in outputs if t.name != "oq"]
        else:
            names = {t.name for t in outputs}
            if {"query", "rel", "sinks", "k", "v", "k_history", "v_history"} <= names:
                require("oq" in names, "paired QKV requires oq when emit_oq is enabled")
        if sched.split_k == 1:
            nq = p.get("nq", 6552)
            q_end = _q_end(nq)
            require(arch.bounds == (q_end, q_end + 16, q_end + 32), "invalid unsplit QKV panel bounds")
            p = dict(p, panel_owners=paired_qkv_owners(nq))
    if name not in lpt_families:
        require(sched.grid_mode == "2d" and sched.channels_per_tg == 4 and
                not sched.interleaved and not sched.down_aligned, "LPT schedule for incompatible kernel")
    ltw = None
    if sched.sync_mode == "ltw_slab":
        qkv = name in ("proj6_nax", "proj6_post_qkv_n64")
        require((qkv or name in ("o_proj_int32_splitk_conv_res", "o_gate_nax_n64")) and sched.split_k > 1,
                "LTW requires a split projection")
        slots = arch.bounds[2] if qkv else (p["n"]+63)//64
        ltw = LastTileWins(slots, sched.split_k, stride)
        inputs.extend([_t("slab", U, slab_words), _t("base_word", U, 1)])
        scratch_dtype = F if _arch_codec(arch) == "w4a8_nax" else I
        outputs.append(_t("scratch", scratch_dtype, sched.split_k, p["m"], p.get("n", slots*64)))
    if any(type(n) is not int or not 0 < n < 2**32-256 for t in inputs + outputs for n in t.shape):
        raise ValueError("Expected positive integer tensor dimensions")
    if not 1 <= p["m"] <= 8:
        raise ValueError("Expected M in 1..8")
    if "top_k" in p and not (type(p["top_k"]) is int and 1 <= p["top_k"] <= min(8, p["n_experts"]) and p["n_experts"] <= 128):
        raise ValueError("Expected top_k <= 8 and <= 128 experts")
    for key in ("route_scale", "gate_cap", "up_cap", "softcap"):
        v = p.get(key, 1.)
        if key == "softcap" and v is None:
            continue
        if not isinstance(v, (int, float)) or not (math.isfinite(v) and 0 < v <= 3.4028234e38):
            raise ValueError(f"Invalid {key}")
    if not name.startswith("multipanel") and sched.panels_per_tg != 1:
        raise ValueError("Multiple panels require the LM head")
    spec = KernelSpec(name, arch, inputs, tuple(replace(t, space="device") for t in outputs), p, ltw=ltw)
    return spec


def check_bindings(spec, sched, *, factory, validate_specialization, stage_io=_stage_io):
    """Resolve the closed factory in the caller's registry, without compiling."""
    require(callable(factory), "unknown kernel family")
    keys = signature(factory).parameters
    params = {k: v for k, v in spec.params.items() if k in keys}
    if "codec" in keys:
        require(params.get("codec", "w8a8_nax") == _arch_codec(spec.archetype),
                "inconsistent projection codec")
    if "hot_k" in keys:
        require(type(params.get("hot_k", 0)) is int, "invalid hot_k")
    canonical = factory(_Signature(**vars(sched)), **params)
    require(canonical.ltw == spec.ltw, "inconsistent LTW counters")
    require(canonical.params == spec.params and canonical.archetype == spec.archetype,
            "inconsistent specialization or segment bounds")
    inputs, outputs = canonical.inputs, canonical.outputs
    if spec.stage:
        require(spec.stage in (1, 2) and sched.split_k > 1 and sched.sync_mode == "none", "invalid split stage")
        inputs, outputs = stage_io(canonical, sched)[spec.stage - 1]
    require((inputs, outputs) == (spec.inputs, spec.outputs), "tensor bounds or write signature mismatch")
    validate_specialization(spec, sched)
