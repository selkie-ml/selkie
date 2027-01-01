"""Frozen transform contracts and CPU reference algorithms for Tier-0 conditioning."""
from dataclasses import dataclass, fields
from hashlib import sha256
import json
import math
import re

import numpy as np

from .numeric import bf16_fence_np
from .repack_cache import build_manifest
from .rope import RoPESpec
from .weight_bundle import (
    WeightBundle, decode_bf16, is_moe_router_tensor, validate_moe_router_storage,
)


_TENSORS = {"smooth_s": np.float32, "gamma_fp32": np.float32, "kv_s_paired": np.float16}
_ALPHA = {"W4A16": .3, "W4A8": .5, "A8_all": .5, "W8A8": .5}
_MOE_ALPHA = {"W4A16": .0, "W4A8": .5, "A8_all": .5, "W8A8": .5}
_FP32_STORAGE = frozenset({"f32", "fp32", "float32"})
_BF16_STORAGE = frozenset({"bf16", "bfloat16"})
_QUANT_REGIME_TOKENS = ("W4", "W8", "Q4", "Q8", "A8", "FP8", "MXFP4", "NVFP4", "AWQ", "GPTQ", "GGUF")
_REGIME_BITS = {"W4A16": 4, "W4A8": 4, "W8A8": 8, "A8_all": 8}
_ALLOWED_OPS = frozenset({
    "none", "smoothquant", "lsq_sym_scale", "paired_smooth", "fwht_b64", "kv_fwht_b64",
    "fwht_b128", "rfwht_b128", "q5_svd", "q5_sparse",
})
_DYADIC = np.exp2(np.arange(-4, 5)).astype(np.float16)


def _check_common(chunk, regime, *flags):
    if type(chunk) is not int or not 1 <= chunk <= 2048:
        raise ValueError("res_fp32_chunk must be an integer in [1, 2048]")
    if type(regime) is not str or regime not in _ALPHA:
        raise ValueError("invalid quant_regime")
    if any(type(flag) is not bool for flag in flags):
        raise ValueError("expected boolean flags")


def _check_dyadic(s):
    if s.dtype != np.float16 or not np.isin(s, _DYADIC).all():
        raise ValueError("expected float16 paired scales 2^k with k in [-4, 4]")


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


@dataclass(frozen=True, slots=True)
class TransformManifest:
    bundle_sha256: str
    cal_sha256: str
    spec_sha256: str
    smooth_s: np.ndarray | None = None
    gamma_fp32: np.ndarray | None = None
    kv_s_paired: np.ndarray | None = None
    kv_mode: str = "fwht_b64"
    lsq_enabled: bool = True
    fp32_master_residual: bool = True
    res_fp32_chunk: int = 2048
    quant_regime: str = "W4A16"
    schema_version: int = 1
    _tensor_snapshots: tuple[tuple[str, tuple[int, ...], str, bytes], ...] = ()

    def __post_init__(self):
        _check_common(self.res_fp32_chunk, self.quant_regime, self.lsq_enabled,
                      self.fp32_master_residual)
        for digest in (self.bundle_sha256, self.cal_sha256, self.spec_sha256):
            if type(digest) is not str or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError("expected lowercase SHA256 hex digest")
        if type(self.schema_version) is not int or self.schema_version < 1:
            raise ValueError("invalid schema_version")
        layers = None
        snapshots = []
        parsed = {}
        for name, dtype in _TENSORS.items():
            a = object.__getattribute__(self, name)
            if a is None:
                continue
            if (not isinstance(a, np.ndarray) or a.dtype != dtype or a.ndim != 3
                    or not a.size or not np.isfinite(a).all()):
                raise ValueError(f"invalid {name} shape, dtype or values")
            if layers is not None and a.shape[0] != layers:
                raise ValueError("inconsistent layer counts")
            layers = a.shape[0]
            raw = a.astype(np.dtype(dtype).newbyteorder("<"), copy=False).tobytes()
            le_dtype = np.dtype(dtype).newbyteorder("<")
            frozen = np.frombuffer(raw, le_dtype).reshape(a.shape)
            frozen = frozen.astype(dtype, copy=False) if frozen.dtype != dtype else frozen
            object.__setattr__(self, name, frozen)
            snapshots.append((name, tuple(a.shape), np.dtype(dtype).name, raw))
            parsed[name] = frozen
        expected = "fwht_b64" if "kv_s_paired" not in parsed else "paired_smooth"
        if type(self.kv_mode) is not str or self.kv_mode != expected:
            raise ValueError("kv_mode inconsistent with kv_s_paired")
        if "smooth_s" in parsed and (parsed["smooth_s"] <= 0).any():
            raise ValueError("smooth_s must be positive")
        if "gamma_fp32" in parsed:
            if (parsed["gamma_fp32"].shape[1] != 2 or
                    "smooth_s" in parsed and parsed["gamma_fp32"].shape[2] != parsed["smooth_s"].shape[2]):
                raise ValueError("expected gamma_fp32 shape [L, 2, D]")
        if "kv_s_paired" in parsed:
            _check_dyadic(parsed["kv_s_paired"])
        object.__setattr__(self, "_tensor_snapshots", tuple(snapshots))

    def __getattribute__(self, name):
        if name in _TENSORS:
            for tname, shape, dtype_name, raw in object.__getattribute__(self, "_tensor_snapshots"):
                if tname == name:
                    le_dtype = np.dtype(dtype_name).newbyteorder("<")
                    arr = np.frombuffer(raw, le_dtype).reshape(shape)
                    return arr.astype(np.dtype(dtype_name), copy=False) if arr.dtype != np.dtype(dtype_name) else arr
            return None
        return object.__getattribute__(self, name)

    def __deepcopy__(self, memo):
        tensors = {name: getattr(self, name) for name in _TENSORS}
        return TransformManifest(
            bundle_sha256=self.bundle_sha256, cal_sha256=self.cal_sha256,
            spec_sha256=self.spec_sha256, kv_mode=self.kv_mode,
            lsq_enabled=self.lsq_enabled, fp32_master_residual=self.fp32_master_residual,
            res_fp32_chunk=self.res_fp32_chunk, quant_regime=self.quant_regime,
            schema_version=self.schema_version, **tensors)

    def _metadata(self):
        return {f.name: getattr(self, f.name) for f in fields(self)
                if f.name not in _TENSORS and f.name != "_tensor_snapshots"}

    def _tensors(self):
        for name, shape, dtype_name, raw in object.__getattribute__(self, "_tensor_snapshots"):
            yield name, dict(shape=list(shape), dtype=dtype_name), raw

    @property
    def content_sha256(self) -> str:
        h = sha256(b"selkie.transform_manifest.v1\0")
        h.update(_canonical(self._metadata()))
        for name, info, data in self._tensors():
            h.update(_canonical({name: info}))
            h.update(data)
        return h.hexdigest()

    def to_metadata_dict(self):
        tensors = {name: dict(info, sha256=sha256(data).hexdigest())
                   for name, info, data in self._tensors()}
        return dict(self._metadata(), content_sha256=self.content_sha256, tensors=tensors)


@dataclass(frozen=True, slots=True)
class EpilogueAttrs:
    res_fp32_chunk: int = 2048
    q_rope_mul_s: bool = False
    k_pack_op: str = "none"
    a8_all_rfwht128: bool = False
    quant_regime: str = "W4A16"

    def __post_init__(self):
        _check_common(self.res_fp32_chunk, self.quant_regime, self.q_rope_mul_s,
                      self.a8_all_rfwht128)
        if type(self.k_pack_op) is not str or self.k_pack_op not in (
                "none", "paired_dyadic_div", "fwht_b64"):
            raise ValueError("invalid k_pack_op")
        if self.q_rope_mul_s != (self.k_pack_op == "paired_dyadic_div"):
            raise ValueError("q_rope_mul_s must match paired_dyadic_div")
        if self.a8_all_rfwht128 and self.quant_regime != "A8_all":
            raise ValueError("a8_all_rfwht128 requires A8_all")


def epilogue_attrs_from_manifest(manifest: TransformManifest, *,
                                 a8_all_rfwht128: bool = False) -> EpilogueAttrs:
    paired = manifest.kv_mode == "paired_smooth"
    return EpilogueAttrs(manifest.res_fp32_chunk, paired,
                         "paired_dyadic_div" if paired else "fwht_b64",
                         a8_all_rfwht128, manifest.quant_regime)


def validate_quality_policy(*, quant_regime: str, transform_op: str | None = None,
                            zero_mode: str | None = None, tier: int = 0,
                            q5_svd_residual: bool = False,
                            tensor_role: str | None = None,
                            tensor_name: str | None = None,
                            tensor_shape: tuple[int, ...] | None = None,
                            storage_dtype: str | None = None,
                            storage_bits: int | None = None,
                            allow_bf16_router_weights: bool = False,
                            router_lsq: bool = False,
                            router_activation_quant: bool = False,
                            allow_requant: bool = False) -> None:
    if (type(quant_regime) is not str or not quant_regime or type(tier) is not int or tier < 0
            or type(q5_svd_residual) is not bool
            or type(allow_bf16_router_weights) is not bool
            or type(router_lsq) is not bool
            or type(router_activation_quant) is not bool
            or type(allow_requant) is not bool):
        raise ValueError("invalid quality policy")
    if transform_op is not None and (type(transform_op) is not str or transform_op not in _ALLOWED_OPS):
        raise ValueError(f"unknown transform_op: {transform_op!r}")
    regime_upper = quant_regime.upper()
    if (transform_op == "fwht_b128" and regime_upper == "W4A16"
            or transform_op == "rfwht_b128" and quant_regime != "A8_all"):
        raise ValueError(f"{transform_op} forbidden on {quant_regime}")
    if tier == 0 and zero_mode in ("int_zp", "fp16zp", "asym_int_u4", "affine_f16",
                                   "affine_f32", "affine_bf16", "asym_u8_1_16"):
        raise ValueError(f"{zero_mode} forbidden in Tier-0")
    if ("W4" in regime_upper or "Q4" in regime_upper) and (
            q5_svd_residual or transform_op in ("q5_svd", "q5_sparse")):
        raise ValueError(f"Q5 residual forbidden on {quant_regime}")
    if router_lsq:
        raise ValueError("MoE router forbids LSQ quantization")
    if router_activation_quant:
        raise ValueError("MoE router forbids activation quantization")
    is_router = (
        is_moe_router_tensor(tensor_name or "", shape=tensor_shape, role=tensor_role)
        if (tensor_name is not None or tensor_role is not None)
        else False
    )
    if is_router:
        if transform_op == "lsq_sym_scale":
            raise ValueError("MoE router forbids LSQ quantization")
        if zero_mode is not None:
            raise ValueError(f"MoE router forbids zero_mode={zero_mode!r}")
        if q5_svd_residual or transform_op in ("q5_svd", "q5_sparse"):
            raise ValueError("MoE router forbids Q5 residual quantization")
        if storage_bits is not None and (type(storage_bits) is not int or storage_bits <= 0):
            raise ValueError(f"invalid router storage_bits={storage_bits!r}")
        if storage_dtype is not None:
            dt = str(storage_dtype).lower()
            if dt in _FP32_STORAGE:
                if storage_bits not in (None, 32):
                    raise ValueError(f"MoE router FP32 storage conflicts with storage_bits={storage_bits}")
            elif dt in _BF16_STORAGE:
                if not allow_bf16_router_weights:
                    raise ValueError(
                        "MoE router BF16 storage requires explicit allow_bf16_router_weights=True"
                    )
                if storage_bits not in (None, 16):
                    raise ValueError(f"MoE router BF16 storage conflicts with storage_bits={storage_bits}")
            else:
                raise ValueError(
                    f"MoE router forbids storage_dtype={storage_dtype!r} (allow_requant={allow_requant}); "
                    "expected f32 (or explicit opt-in bf16)"
                )
        elif storage_bits is not None:
            if storage_bits == 32:
                pass
            elif storage_bits == 16:
                raise ValueError(
                    "MoE router 16-bit storage requires explicit storage_dtype='bf16' "
                    "and allow_bf16_router_weights=True"
                )
            else:
                raise ValueError(f"MoE router forbids {storage_bits}-bit storage")
        elif any(tok in regime_upper for tok in _QUANT_REGIME_TOKENS):
            raise ValueError(
                f"MoE router cannot inherit quantized regime {quant_regime!r}; "
                "specify unquantized storage_dtype='f32' (or explicit opt-in 'bf16')"
            )


def build_transform_repack_manifest(path, transform_manifest: TransformManifest, **kwargs):
    return build_manifest(path, transform_manifest_sha256=transform_manifest.content_sha256,
                          **kwargs)


def repack_bundle_with_manifest(bundle: WeightBundle, entry, dst, arena,
                                transform_manifest: TransformManifest | None = None, *,
                                allow_requant: bool = False, allow_rounding_widen: bool = True,
                                chunk_rows: int = 128, tier: int = 0,
                                tensor_role: str | None = None,
                                allow_bf16_router_weights: bool = False):
    """Admission-and-routing gate before delegating streaming repack to WeightBundle.

    Does not mutate or condition tensor payloads inline; apply offline SmoothQuant/LSQ
    via ``apply_smoothquant_then_lsq`` before packing.
    """
    regime = transform_manifest.quant_regime if transform_manifest is not None else "W4A16"
    role = tensor_role if tensor_role is not None else getattr(entry, "role", None)
    # Enforce unquantized MoE router storage BEFORE route planning or arena reservation.
    validate_moe_router_storage(
        entry.name, entry.scheme, dst, shape=entry.shape, role=role,
        parts=entry.parts, allow_bf16_router_weights=allow_bf16_router_weights,
    )
    validate_quality_policy(
        quant_regime=regime, zero_mode=dst.scheme.zero_mode, tier=tier,
        tensor_role=role, tensor_name=entry.name, tensor_shape=entry.shape,
        storage_dtype=dst.scheme.format if is_moe_router_tensor(entry.name, entry.shape, role) else None,
        storage_bits=dst.scheme.bits if is_moe_router_tensor(entry.name, entry.shape, role) else None,
        allow_bf16_router_weights=allow_bf16_router_weights,
        allow_requant=allow_requant,
    )
    if transform_manifest is not None:
        lossy = transform_manifest.lsq_enabled or transform_manifest.smooth_s is not None
        if lossy and entry.scheme.bits < 16 and not allow_requant:
            raise ValueError("preconditioning quantized weights requires allow_requant=True")
    return bundle.stream_repack(entry, dst, arena, allow_requant=allow_requant,
                                allow_rounding_widen=allow_rounding_widen, chunk_rows=chunk_rows,
                                allow_bf16_router_weights=allow_bf16_router_weights)


def _finite(x, name):
    a = np.asarray(x)
    if a.dtype.kind not in "fiu" or not a.size or not np.isfinite(a).all():
        raise ValueError(f"expected nonempty finite {name}")
    return a


def _fanout(weights, d):
    matrices = tuple(_finite(w, "weights") for w in weights)
    if not matrices or any(w.ndim != 2 or w.shape[1] != d for w in matrices):
        raise ValueError("expected a nonempty fanout of [N, D] weights")
    return matrices


def _check_group(group_size, d):
    if type(group_size) is not int or group_size <= 0 or d % group_size:
        raise ValueError("group_size must be a positive divisor of D")


def compute_smoothquant_scales(act_abs_max, weights, *, alpha=None, quant_regime="W4A16",
                               group_size=64, group_max_guard_c=1., s_min=.01, s_max=100.,
                               eps=1e-8, is_moe: bool = False) -> np.ndarray:
    """Share one input scale across the entire fanout of an RMSNorm.

    For W4A16 MoE (``is_moe=True``), default ``alpha=0.0`` (LSQ + FP32 router).
    """
    if type(is_moe) is not bool:
        raise ValueError("is_moe must be a boolean")
    if alpha is None:
        alpha = (_MOE_ALPHA if is_moe else _ALPHA).get(quant_regime)
    if alpha is None or not 0 <= alpha <= 1:
        raise ValueError("expected alpha in [0, 1]")
    if not (0 < s_min <= s_max and math.isfinite(s_max) and 0 <= eps < math.inf):
        raise ValueError("invalid clipping bounds or eps")
    act = _finite(act_abs_max, "act_abs_max").astype(np.float64, copy=False)
    if act.ndim != 1 or (act < 0).any():
        raise ValueError("expected nonnegative act_abs_max of shape [D]")
    if group_size is not None:
        _check_group(group_size, act.size)
        if not 0 < group_max_guard_c < math.inf:
            raise ValueError("expected finite positive group_max_guard_c")

    w_max = np.zeros_like(act)
    cap = np.full_like(act, np.inf)
    for w in _fanout(weights, act.size):
        magnitude = np.abs(w, dtype=np.float64)
        np.maximum(w_max, magnitude.max(axis=0), out=w_max)
        if group_size is not None:
            groups = magnitude.reshape(len(w), -1, group_size)
            limit = group_max_guard_c * groups.max(axis=-1, keepdims=True)
            # Every positive magnitude participates so no row's group max can exceed c * t_G.
            active = groups > 0.
            with np.errstate(over="ignore"):
                np.divide(limit, groups, out=groups, where=active)
            groups[~active] = np.inf
            np.minimum(cap, groups.min(axis=0).ravel(), out=cap)

    active = (act > eps) & (w_max > eps)
    s = np.ones_like(act)
    s[active] = np.clip(act[active] ** alpha / w_max[active] ** (1 - alpha), s_min, s_max)
    s = np.minimum(s, cap).astype(np.float32)
    # A cap rounded upward to FP32 could inflate a neighboring group's maximum.
    rounded_up = s > cap
    s[rounded_up] = np.nextafter(s[rounded_up], np.float32(0))
    if not np.isfinite(s).all() or (s <= 0).any():
        raise ValueError("invalid SmoothQuant scales")
    return s


def fold_smoothquant(gamma, weights, s) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    gamma = _finite(gamma, "gamma")
    s = _finite(s, "scales").astype(np.float64, copy=False)
    if gamma.ndim != 1 or gamma.shape != s.shape or (s <= 0).any():
        raise ValueError("expected gamma and positive scales of shape [D]")
    gamma_fp32 = (gamma.astype(np.float64) / s).astype(np.float32)
    scaled = tuple((w.astype(np.float64) * s).astype(np.float32)
                   for w in _fanout(weights, s.size))
    if not np.isfinite(gamma_fp32).all() or any(not np.isfinite(w).all() for w in scaled):
        raise ValueError("nonfinite SmoothQuant fold")
    return gamma_fp32, scaled


def lsq_sym_scale(a, *, bits=4, group_size=64, steps=2, scale_dtype=np.float16,
                  zero_mode="sym", tier=0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Alternate code and scale fits, retaining the best stored-scale MSE per group."""
    validate_quality_policy(quant_regime="W4A16" if bits == 4 else "W8A8",
                            zero_mode=zero_mode, tier=tier)
    if zero_mode != "sym" or type(bits) is not int or bits not in (4, 8):
        raise ValueError("expected symmetric 4-bit or 8-bit quantization")
    if type(steps) is not int or steps < 0 or scale_dtype not in (np.float16, np.float32):
        raise ValueError("invalid LSQ steps or scale_dtype")
    a = _finite(a, "weights").astype(np.float32, copy=False)
    if not a.ndim or not np.isfinite(a).all():
        raise ValueError("expected finite FP32 weights with a group axis")
    _check_group(group_size, a.shape[-1])
    g = a.reshape(*a.shape[:-1], -1, group_size)
    q_min, q_max = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    s0 = np.maximum(-g.min(-1) / -q_min, g.max(-1) / q_max)
    zero = s0 == 0
    s = np.where(zero, 1., s0).astype(scale_dtype)
    if not np.isfinite(s).all() or np.any((~zero) & (s <= 0)):
        raise ValueError("initial LSQ scale underflow or overflow")

    def recode(scale):
        divisor = np.where(scale > 0, scale, 1.)[..., None]
        q = np.clip(np.rint(g / divisor), q_min, q_max)
        with np.errstate(over="ignore"):
            recon = q * scale[..., None]
        error = np.subtract(g, recon, dtype=np.float64)
        mse = np.einsum("...i,...i->...", error, error) / group_size
        mse = np.where(np.isfinite(recon).all(-1), mse, np.inf)
        return q, mse

    best_s = s.copy()
    q, best_mse = recode(s)
    if not np.isfinite(best_mse).all():
        raise ValueError("nonfinite initial LSQ reconstruction")
    best_q = q.copy()
    for _ in range(steps):
        numer = np.einsum("...i,...i->...", g, q, dtype=np.float64)
        denom = np.einsum("...i,...i->...", q, q, dtype=np.float64)
        valid = (denom > 0) & (numer > 0) & np.isfinite(numer) & ~zero
        with np.errstate(over="ignore"):
            candidate = np.divide(numer, denom, out=s.copy(), where=valid)
        s = np.where(np.isfinite(candidate) & (candidate > 0), candidate, s)
        q, mse = recode(s)
        better = (mse <= best_mse) & np.isfinite(mse)
        np.copyto(best_mse, mse, where=better)
        np.copyto(best_s, s, where=better)
        np.copyto(best_q, q, where=better[..., None])
    with np.errstate(over="ignore"):
        dequant = best_q * best_s[..., None]
    if not np.isfinite(dequant).all():
        raise ValueError("nonfinite LSQ reconstruction")
    return best_q.astype(np.int8).reshape(a.shape), best_s, dequant.reshape(a.shape)


def apply_smoothquant_then_lsq(gamma, weights, act_abs_max, *, quant_regime="W4A16",
                               alpha=None, group_size=64, group_max_guard_c=1., bits=None,
                               steps=2, scale_dtype=np.float16, zero_mode="sym", tier=0,
                               is_moe: bool = False,
                               weight_names: tuple[str | None, ...] | None = None,
                               weight_roles: tuple[str | None, ...] | None = None):
    if quant_regime not in _REGIME_BITS:
        raise ValueError("invalid quant_regime")
    if type(is_moe) is not bool:
        raise ValueError("is_moe must be a boolean")
    expected_bits = _REGIME_BITS[quant_regime]
    if bits is None:
        bits = expected_bits
    elif type(bits) is not int or bits != expected_bits:
        raise ValueError(f"bits={bits} incompatible with quant_regime={quant_regime}")
    validate_quality_policy(quant_regime=quant_regime, zero_mode=zero_mode, tier=tier)
    n_weights = len(weights)
    if weight_names is not None and len(weight_names) != n_weights:
        raise ValueError("weight_names length must match weights")
    if weight_roles is not None and len(weight_roles) != n_weights:
        raise ValueError("weight_roles length must match weights")
    if is_moe and weight_names is None and weight_roles is None:
        raise ValueError(
            "apply_smoothquant_then_lsq with is_moe=True requires weight_names or weight_roles "
            "to exclude MoE router weights from LSQ"
        )
    router_mask = []
    bias_mask = []
    for i in range(n_weights):
        nm = "" if weight_names is None or weight_names[i] is None else weight_names[i]
        rl = None if weight_roles is None else weight_roles[i]
        if weight_names is None and weight_roles is None:
            router_mask.append(False)
            bias_mask.append(False)
            continue
        is_r = is_moe_router_tensor(nm, shape=np.asarray(weights[i]).shape, role=rl)
        is_b = is_r and (
            rl in ("moe_router_bias", "moe_router_correction")
            or nm.endswith((".bias", ".router_bias", ".e_score_correction_bias"))
        )
        router_mask.append(is_r)
        bias_mask.append(is_b)
    effective_moe = is_moe or any(router_mask)
    # Exclude router biases/corrections from SmoothQuant scaling & folding completely.
    fold_indices = [i for i, is_b in enumerate(bias_mask) if not is_b]
    fold_weights = tuple(weights[i] for i in fold_indices)
    s = compute_smoothquant_scales(act_abs_max, fold_weights, alpha=alpha, quant_regime=quant_regime,
                                   group_size=group_size, group_max_guard_c=group_max_guard_c,
                                   is_moe=effective_moe)
    gamma_fp32, scaled_subset = fold_smoothquant(gamma, fold_weights, s)
    scaled_map = {idx: w for idx, w in zip(fold_indices, scaled_subset, strict=True)}
    results = []
    for i, (is_r, is_b) in enumerate(zip(router_mask, bias_mask, strict=True)):
        if is_b:
            raw_b = np.asarray(weights[i], dtype=np.float32)
            results.append((None, None, raw_b))
        elif is_r:
            results.append((None, None, scaled_map[i]))
        else:
            results.append(lsq_sym_scale(
                scaled_map[i], bits=bits, group_size=group_size, steps=steps,
                scale_dtype=scale_dtype, zero_mode=zero_mode, tier=tier,
            ))
    return s, gamma_fp32, tuple(results)


def _rope_pair_indices(spec: RoPESpec) -> tuple[np.ndarray, np.ndarray]:
    r = spec.rotary_dim
    if spec.layout == "neox":
        return np.arange(r // 2), np.arange(r // 2, r)
    return np.arange(0, r, 2), np.arange(1, r, 2)


def _heads(x, spec):
    x = np.asarray(x)
    if x.ndim < 2 or x.shape[-1] != spec.head_dim:
        raise ValueError("expected [..., heads, head_dim]")
    return _finite(decode_bf16(x) if x.dtype == np.uint16 else x, "attention heads")


def kv_k_smooth_paired_dyadic(k_cal, q_cal, rope_spec: RoPESpec, *, k_min: int = -4,
                              k_max: int = 4, eps: float = 1e-12) -> np.ndarray:
    """Balance RoPE pair radii over all positions and all queries sharing a KV head."""
    if (type(k_min) is not int or type(k_max) is not int or not -4 <= k_min <= k_max <= 4
            or not 0 <= eps < math.inf):
        raise ValueError("invalid Tier-0 exponent bounds or eps")
    k, q = _heads(k_cal, rope_spec), _heads(q_cal, rope_spec)
    kv, h = k.shape[-2], q.shape[-2]
    if k.ndim < 3 or k.shape[:-2] != q.shape[:-2] or h % kv:
        raise ValueError("expected matching calibration axes and H divisible by KV")
    p0, p1 = _rope_pair_indices(rope_spec)

    def envelope(x):
        radius = np.hypot(x[..., p0], x[..., p1], dtype=np.float64)
        return radius.reshape(-1, kv, x.shape[-2] // kv, len(p0)).max(axis=(0, 2))

    a, b = envelope(k), envelope(q)
    active = (a > eps) & (b > eps)
    exponent = np.zeros(a.shape, np.int32)
    raw = np.sqrt(a[active] / b[active])
    exponent[active] = np.clip(np.rint(np.log2(raw)), k_min, k_max)
    return np.ldexp(np.ones_like(a), exponent).astype(np.float16)


def expand_paired_scales(s_pair: np.ndarray, rope_spec: RoPESpec) -> np.ndarray:
    s_pair = np.asarray(s_pair)
    p0, p1 = _rope_pair_indices(rope_spec)
    if not s_pair.ndim or s_pair.shape[-1] != len(p0):
        raise ValueError("expected one scale per rotary pair")
    _check_dyadic(s_pair)
    out = np.ones((*s_pair.shape[:-1], rope_spec.head_dim), np.float16)
    out[..., p0] = out[..., p1] = s_pair
    return out


def apply_dyadic_qk_scale(q: np.ndarray, k: np.ndarray, s_pair: np.ndarray,
                           rope_spec: RoPESpec) -> tuple[np.ndarray, np.ndarray]:
    """Apply reciprocal powers of two, accepting uint16 storage for BF16 heads."""
    q, k = np.asarray(q), np.asarray(k)
    q_values, k_values = _heads(q, rope_spec), _heads(k, rope_spec)
    scales = expand_paired_scales(s_pair, rope_spec)
    kv, h = k.shape[-2], q.shape[-2]
    if scales.shape != (kv, rope_spec.head_dim) or h % kv:
        raise ValueError("expected [KV, half_rot] scales and H divisible by KV")

    def store(values, dtype):
        if dtype == np.uint16:
            with np.errstate(over="ignore"):
                fenced = bf16_fence_np(values)
            if not np.isfinite(fenced).all():
                raise ValueError("nonfinite BF16 dyadic Q/K scale output")
            return (fenced.view(np.uint32) >> 16).astype(np.uint16)
        if dtype.kind != "f":
            raise ValueError("expected floating point or BF16 heads")
        with np.errstate(over="ignore"):
            out = values.astype(dtype, copy=False)
        if not np.isfinite(out).all():
            raise ValueError("nonfinite dyadic Q/K scale output")
        return out

    with np.errstate(over="ignore"):
        q_scaled = q_values * scales.repeat(h // kv, axis=0)
        k_scaled = k_values / scales
    return store(q_scaled, q.dtype), store(k_scaled, k.dtype)


def kv_fwht_b64(x: np.ndarray) -> np.ndarray:
    """Normalized, symmetric Walsh-Hadamard butterflies on independent 64-lane blocks."""
    x = _finite(x, "KV values")
    if x.dtype.kind != "f":
        raise ValueError("expected floating point KV values")
    if not x.ndim or x.shape[-1] % 64:
        raise ValueError("expected a positive multiple of 64 channels")
    y = x.astype(np.float64, order="C", copy=True)
    for stride in (1, 2, 4, 8, 16, 32):
        blocks = y.reshape(-1, 2, stride)
        a, b = blocks[:, 0], blocks[:, 1]
        a[:], b[:] = a + b, a - b
    y *= .125
    out = y if x.dtype == np.float64 else y.astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("nonfinite FWHT-64 output")
    return out
