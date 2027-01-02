"""Header-indexed weight bundles and bounded, transactional host repacking.

Logical names use the weight key (including '.weight' for qweight and
weight_packed). Mapped planes retain their physical wire layout. Arena plane
names follow PackedPlanes, with 'meta' for interleaved FP16/u4 pairs.
"""
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from enum import Enum
from hashlib import sha256
import json
from math import isfinite, prod
import mmap
import os
from pathlib import Path
import re
import struct
from types import MappingProxyType
from typing import Any, ContextManager, Mapping

import numpy as np

from .numeric import (bf16_fence_np, swar_e4m3fn_unpack, swar_e4m3fnuz_unpack,
                      swar_e4m3fn_pack, swar_e4m3fnuz_pack)
from .pack import (StreamingArena, pack_affine_f32_meta, pack_asym_int_u4_meta,
                   pack_q4_g64, prove_exact_affine_f16_bias)
from .weight_stream import (_DTYPES, WeightStream, madvise_dontneed, tensor_data_offset)


def _digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


class RepackRoute(str, Enum):
    IDENTITY = "IDENTITY"
    LOSSLESS_SHUFFLE = "LOSSLESS_SHUFFLE"
    LOSSLESS_G128_TO_2XG64 = "LOSSLESS_G128_TO_2XG64"
    LOSSLESS_WIDEN = "LOSSLESS_WIDEN"
    ROUNDING_WIDEN_BF16 = "ROUNDING_WIDEN_BF16"
    REQUANT = "REQUANT"

    @property
    def is_exact(self) -> bool:
        return self in {self.IDENTITY, self.LOSSLESS_SHUFFLE,
                        self.LOSSLESS_G128_TO_2XG64, self.LOSSLESS_WIDEN}


@dataclass(frozen=True, slots=True)
class QuantSchemeSpec:
    format: str
    bits: int
    group_size: int = 1
    group_axis: int = 1
    weight_axis: int = 0
    group_order: str = "seq"
    g_idx_mode: str = "none"
    zero_mode: str | None = None
    scale_dtype: str | None = None
    bias_dtype: str | None = None
    global_gain: float = 1.0
    packing_order: str = "row_major"

    def __post_init__(self):
        if (self.group_order not in ("seq", "desc_act")
                or self.g_idx_mode not in ("none", "explicit")
                or self.zero_mode not in (None, "sym", "sym_off8", "sym_off16", "asym_int_u4",
                                          "asym_u8_1_16", "affine_f16", "affine_f32",
                                          "affine_bf16")
                or not isfinite(self.global_gain)):
            raise ValueError("invalid quantization scheme")
        object.__setattr__(self, "global_gain", float(self.global_gain))

    def canonical_dict(self):
        return asdict(self)

    def scheme_digest(self) -> str:
        return _digest(self.canonical_dict())


Part = tuple[int, int, int, tuple[tuple[str, Any], ...]]


@dataclass(frozen=True, slots=True)
class TensorSliceEntry:
    name: str
    shape: tuple[int, ...]
    scheme: QuantSchemeSpec
    parts: tuple[Part, ...]
    role: str | None = None


@dataclass(frozen=True, slots=True)
class PackedPlanes:
    codes: np.ndarray
    scales: np.ndarray | None = None
    zeros: np.ndarray | None = None
    biases: np.ndarray | None = None
    g_idx: np.ndarray | None = None
    global_scales: np.ndarray | None = None

    def __post_init__(self):
        if self.zeros is not None and self.biases is not None:
            raise ValueError("zeros and biases are mutually exclusive")


@dataclass(frozen=True, slots=True)
class TargetSlotSpec:
    scheme: QuantSchemeSpec
    atom_digest: str | None = None
    exact_groups: bool = False
    allow_bf16_rounding: bool = True


_DENSE = {"bf16": np.uint16, "fp16": np.float16, "f32": np.float32}
_ROUTER_SLICE_RE = re.compile(r"\[\d+:\d+\]\Z")
_ROUTER_RE = re.compile(
    r"(?:^|\.)(?:"
    r"(?:(?:mlp|block_sparse_moe|feed_forward|moe)\.gate|router(?:\.classifier|\.gate)?)"
    r"\.(weight|bias|e_score_correction_bias)"
    r"|gate\.e_score_correction_bias"
    r"|(?:p\d+|layers\.\d+|layer\.\d+)\.(router|router_bias)"
    r"|blk\.\d+\.ffn_gate_inp\.(weight|bias)"
    r")\Z"
)
_ROUTER_POSITIVE_ROLES = frozenset({"moe_router", "moe_router_bias", "moe_router_correction"})
_ROUTER_NEGATIVE_ROLES = frozenset({"swiglu", "expert", "attention", "lm_head", "shared_expert_gate"})
_ROUTER_EXCLUDED_SEGMENTS = frozenset({
    "attn", "attention", "experts", "shared_expert", "shared_experts", "lm_head",
})


def _strip_router_slice(name: str) -> str:
    return _ROUTER_SLICE_RE.sub("", name)


def _router_name_match(name: str) -> tuple[bool, bool]:
    """Return (matched, is_bias) strictly from tensor name."""
    if not isinstance(name, str) or not name:
        return False, False
    logical = _strip_router_slice(name)
    for part in logical.split("."):
        if part in _ROUTER_EXCLUDED_SEGMENTS or part.endswith(("_attn", "_attention")):
            return False, False
    m = _ROUTER_RE.search(logical)
    if not m:
        return False, False
    tok = next((g for g in m.groups() if g is not None), "")
    is_bias = (tok in ("bias", "router_bias", "e_score_correction_bias")
               or logical.endswith((".bias", ".router_bias", ".e_score_correction_bias")))
    return True, is_bias


def _validate_router_shape(name: str, shape, is_bias: bool) -> None:
    if shape is None:
        return
    dims = tuple(shape)
    valid = (len(dims) == 1 or (len(dims) == 2 and dims[0] == 1)) if is_bias else len(dims) == 2
    if not valid or any(type(d) is not int or d <= 0 for d in dims):
        raise ValueError(f"invalid router shape: {name} {dims}")


def is_moe_router_tensor(name: str, shape=None, role: str | None = None) -> bool:
    """Classify MoE router gate weights/biases strictly, excluding SwiGLU and shared_expert_gate."""
    matched, name_is_bias = _router_name_match(name)
    if role in _ROUTER_NEGATIVE_ROLES:
        if matched:
            raise ValueError(
                f"contradictory role={role!r} for canonical MoE router tensor {name!r}"
            )
        return False
    if role in _ROUTER_POSITIVE_ROLES:
        is_bias = role != "moe_router"
        _validate_router_shape(name, shape, is_bias)
        return True
    if not matched:
        return False
    _validate_router_shape(name, shape, name_is_bias)
    return True


def _stack_member_names(name: str) -> tuple[str, ...]:
    if isinstance(name, str) and name.startswith("stack(") and name.endswith(")"):
        inner = name[6:-1]
        if inner:
            return tuple(part.strip() for part in inner.split(",") if part.strip())
    return ()


def find_moe_router_tensors(tensors, *, num_moe_layers: int | None = None,
                            include_biases: bool = False) -> tuple[str, ...]:
    """Return detected MoE router tensor names and optionally validate count == num_moe_layers."""
    found_all = []
    found_weights = []
    seen_all = set()
    seen_weights = set()
    items = tensors.items() if isinstance(tensors, Mapping) else ((n, None) for n in tensors)
    for name, info in items:
        if isinstance(info, TensorSliceEntry):
            shape, role = info.shape, info.role
        elif isinstance(info, (tuple, list)):
            shape, role = tuple(info), None
        else:
            shape, role = None, None
        if not is_moe_router_tensor(name, shape=shape, role=role):
            continue
        logical = _strip_router_slice(name)
        _, name_is_bias = _router_name_match(logical)
        is_bias = role in ("moe_router_bias", "moe_router_correction") or name_is_bias
        if logical not in seen_all:
            seen_all.add(logical)
            found_all.append(name)
        if not is_bias and logical not in seen_weights:
            seen_weights.add(logical)
            found_weights.append(name)
    if num_moe_layers is not None:
        if type(num_moe_layers) is not int or num_moe_layers < 0:
            raise ValueError("num_moe_layers must be a nonnegative integer")
        if len(found_weights) != num_moe_layers:
            raise ValueError(
                f"expected {num_moe_layers} MoE router weight tensors, detected {len(found_weights)}: "
                f"{found_weights}"
            )
    return tuple(found_all if include_biases else found_weights)


def _canonical_dense_router_pair(scheme: QuantSchemeSpec) -> tuple[str, int] | None:
    if (scheme.group_size != 1 or scheme.group_axis != 1 or scheme.weight_axis != 0
            or scheme.group_order != "seq" or scheme.g_idx_mode != "none"
            or scheme.packing_order != "row_major"
            or scheme.zero_mode is not None or scheme.scale_dtype is not None
            or scheme.bias_dtype is not None or scheme.global_gain != 1.0):
        return None
    return (_fmt(scheme.format), scheme.bits)


def validate_moe_router_storage(name: str, src: QuantSchemeSpec, dst: TargetSlotSpec, *,
                                shape=None, role: str | None = None,
                                parts=None,
                                allow_bf16_router_weights: bool = False) -> None:
    """Enforce unquantized dense FP32 (or explicit opt-in BF16) storage on MoE router tensors."""
    if type(allow_bf16_router_weights) is not bool:
        raise ValueError("allow_bf16_router_weights must be a boolean")
    members = _stack_member_names(name)
    if members:
        member_router = [is_moe_router_tensor(m) for m in members]
        if any(member_router):
            raise ValueError(f"MoE router tensor(s) cannot be stacked as experts: {members}")
    if not is_moe_router_tensor(name, shape=shape, role=role):
        return
    src_pair = _canonical_dense_router_pair(src)
    if src_pair not in (("f32", 32), ("bf16", 16)):
        raise ValueError(
            f"MoE router tensor {name!r} has forbidden quantized/non-canonical source "
            f"({src.format}, {src.bits}b); widening cannot restore discarded precision"
        )
    if parts is not None:
        expected_phys = {"F32", "f32"} if src_pair == ("f32", 32) else {"BF16", "bf16"}
        for _, _, _, roles in parts:
            role_map = dict(roles)
            if tuple(role_map.keys()) != ("codes",):
                raise ValueError(
                    f"MoE router tensor {name!r} has unexpected auxiliary planes "
                    f"{sorted(role_map.keys())}"
                )
            phys = role_map["codes"]
            phys_dtype = getattr(phys, "dtype", None)
            if phys_dtype is not None and phys_dtype not in expected_phys:
                raise ValueError(
                    f"MoE router tensor {name!r} physical dtype {phys_dtype!r} conflicts with "
                    f"declared source scheme {src.format!r}"
                )
    t = dst.scheme
    dst_pair = _canonical_dense_router_pair(t)
    allowed = {("f32", 32)}
    if allow_bf16_router_weights:
        allowed.add(("bf16", 16))
    if dst_pair not in allowed:
        if dst_pair == ("bf16", 16):
            raise ValueError(
                f"MoE router tensor {name!r} BF16 storage requires explicit "
                "allow_bf16_router_weights=True (default FP32)"
            )
        raise ValueError(
            f"MoE router tensor {name!r} forbids destination ({t.format}, {t.bits}b, "
            f"zero_mode={t.zero_mode!r}); MoE routers require unquantized FP32 "
            "(or explicit opt-in BF16)"
        )
_FLOATS = {"F16": "fp16", "BF16": "bf16", "F32": "f32"}
_Q4 = {"awq_g128", "gptq_sym", "gptq_asym", "ct_sym_g128", "ct_asym_g128",
       "mlx_affine_g64", "mlx_affine_g128", "q4_g64", "q4_g128"}
_FP4 = {"mxfp4_g32", "nvfp4_g16"}
_SYM = {"sym", "sym_off8"}
_AWQ_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)


def _fmt(name):
    name = name.lower()
    return {"f16": "fp16", "fp32": "f32", "float16": "fp16", "float32": "f32",
            "bfloat16": "bf16"}.get(name, name)


def _fnuz(s):
    return "fnuz" in (s.format + s.packing_order).lower()


def _scale_type(s):
    default = {"affine_f32": "f32", "affine_bf16": "bf16"}.get(s.zero_mode, "fp16")
    return _fmt(s.scale_dtype or default)


def classify_repack_route(src: QuantSchemeSpec, dst: TargetSlotSpec) -> RepackRoute:
    """Classify by layout. Value-dependent proofs must also pass before commit."""
    r = RepackRoute
    t = dst.scheme
    if src == t:
        return r.IDENTITY
    a, b = _fmt(src.format), _fmt(t.format)
    if b == "q8":
        raise ValueError("Q8 destination encoding is unsupported. Only identical Q8 layouts can be copied.")
    if (src.group_axis, src.weight_axis) != (t.group_axis, t.weight_axis):
        return r.REQUANT
    if b in _DENSE and t.global_gain == 1 and t.group_order == "seq":
        if a in _DENSE or a in _Q4 | _FP4 or a == "q8" or a.startswith(("fp8", "gguf_q")):
            if a == b or b == "f32" or (b == "bf16" and a == "mxfp4_g32"):
                return r.LOSSLESS_WIDEN
            if b == "bf16":
                return r.ROUNDING_WIDEN_BF16
            return r.REQUANT
    if src.global_gain != t.global_gain or src.group_order != "seq" or t.group_order != "seq":
        return r.REQUANT
    if (a.startswith("fp8") and b.startswith("fp8") and not _fnuz(src) and _fnuz(t)
            and src.group_size == t.group_size and src.bits == t.bits == 8):
        return r.LOSSLESS_SHUFFLE
    if a not in _Q4 or b not in _Q4 or src.bits != 4 or t.bits != 4:
        return r.REQUANT
    if (src.group_size <= 0 or t.group_size <= 0 or
            (t.g_idx_mode == "explicit" and not b.startswith("gptq"))):
        return r.REQUANT
    if t.zero_mode in _SYM and src.zero_mode not in _SYM:
        return r.REQUANT
    if t.zero_mode is None or src.zero_mode is None:
        return r.REQUANT
    if src.group_size == t.group_size:
        return r.LOSSLESS_SHUFFLE
    if src.group_size == 128 and t.group_size == 64:
        return r.LOSSLESS_G128_TO_2XG64
    return r.REQUANT


def plan_repack_route(src: QuantSchemeSpec, dst: TargetSlotSpec, *, allow_requant: bool = False,
                      allow_rounding_widen: bool = True) -> RepackRoute:
    route = classify_repack_route(src, dst)
    label = f"{src.format} -> {dst.scheme.format}"
    if route == RepackRoute.REQUANT and not allow_requant:
        raise ValueError(f"{label} requires --quant or allow_requant=True")
    if route == RepackRoute.ROUNDING_WIDEN_BF16 and not (
            allow_rounding_widen and dst.allow_bf16_rounding):
        raise ValueError(f"{label} requires --allow-bf16-widen or allow_rounding_widen=True")
    return route


def nvfp4_ref_effective_gain(global_gain: float) -> np.float32:
    """Adapt a physical scale to the gain convention of numpy_ref only."""
    return np.float32(global_gain) * np.float32(2688.0)


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _bytes(codes):
    a = np.asarray(codes)
    _check(a.dtype == np.uint8, "expected uint8 codes")
    return a


def decode_bf16(bits):
    bits = np.asarray(bits)
    _check(bits.dtype == np.uint16, "expected BF16 bits")
    return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _float(a):
    return decode_bf16(a) if a.dtype == np.uint16 else a.astype(np.float32, copy=False)


def _cast(x, dtype, *, exact=True):
    dtype = _fmt(dtype)
    with np.errstate(over="ignore"):
        if dtype == "bf16":
            out = (bf16_fence_np(x).view(np.uint32) >> 16).astype(np.uint16)
        else:
            out = x.astype(_DENSE[dtype], copy=False)
    if exact:
        _check(np.array_equal(x, _float(out), equal_nan=True), f"inexact {dtype} cast")
    return out


def decode_e4m3fn_u8(codes):
    return swar_e4m3fn_unpack(_bytes(codes))


def decode_e4m3fnuz_u8(codes):
    return swar_e4m3fnuz_unpack(_bytes(codes))


def encode_e4m3fn_u8(values, *, fnuz=False):
    """Encode exactly representable finite FP8 values without saturation."""
    values = np.asarray(values)
    codes = (swar_e4m3fnuz_pack if fnuz else swar_e4m3fn_pack)(values)
    decoded = (decode_e4m3fnuz_u8 if fnuz else decode_e4m3fn_u8)(codes)
    _check(np.isfinite(values).all() and np.array_equal(values, decoded), "inexact FP8 value")
    return codes


def convert_e4m3fn_to_e4m3fnuz(codes: np.ndarray, scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    codes = _bytes(codes)
    _check(not np.any((codes & 127) == 127), "E4M3FN NaN")
    scales = np.asarray(scales)
    _check(scales.dtype.kind == "f", "expected floating FP8 scales")
    with np.errstate(over="ignore"):
        doubled = scales.astype(np.float64) * 2
        out = doubled.astype(scales.dtype)
        if not np.isfinite(out).all() and scales.dtype == np.float16:
            out = doubled.astype(np.float32)
    _check(np.isfinite(out).all() and np.array_equal(out, doubled), "FP8 scale overflow")
    return np.where(codes == 128, np.uint8(0), codes), out


def decode_e8m0_u8(codes):
    exp = _bytes(codes)
    _check(not np.any(exp == 255), "invalid E8M0 exponent")
    return np.ldexp(np.ones_like(exp, dtype=np.float32), exp.astype(np.int32) - 127)


_LEVELS = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)


def decode_e2m1_u4(codes):
    codes = _bytes(codes)
    _check(not np.any(codes > 15), "invalid E2M1 nibble")
    return np.concatenate((_LEVELS, -_LEVELS))[codes]


def encode_e2m1_u4(values):
    values = np.asarray(values)
    idx = np.searchsorted(_LEVELS, np.abs(values))
    _check(np.all(idx < 8) and np.array_equal(_LEVELS[idx], np.abs(values)), "inexact E2M1")
    return (idx | (np.signbit(values).astype(np.uint8) << 3)).astype(np.uint8)


def encode_e8m0_u8(scales):
    frac, exp = np.frexp(scales)
    _check(np.all((frac == .5) & (exp >= -126) & (exp <= 128)), "invalid E8M0 scale")
    return (exp + 126).astype(np.uint8)


def unpack_u4(words, *, awq=False):
    """Unpack the final axis, preserving the physical order of other axes."""
    _check(words.dtype in (np.uint32, np.int32, np.uint8), "invalid u4 storage")
    width = words.itemsize * 2
    _check(not awq or width == 8, "AWQ requires 32-bit words")
    shifts = np.array(_AWQ_ORDER if awq else range(width), np.uint32) * 4
    values = (words.astype(np.uint32, copy=False)[..., None] >> shifts) & 15
    return values.reshape(*words.shape[:-1], -1).astype(np.uint8)


def pack_u4(codes, *, awq=False, byte_pairs=False):
    _check(not (awq and byte_pairs), "AWQ requires 32-bit words")
    width = 2 if byte_pairs else 8
    _check(codes.dtype.kind in "iu" and codes.shape[-1] % width == 0
           and not np.any(codes < 0) and not np.any(codes > 15), "u4 requires 0..15")
    shifts = np.array(_AWQ_ORDER if awq else range(width), np.uint32) * 4
    lanes = codes.reshape(*codes.shape[:-1], -1, width).astype(np.uint32)
    words = np.bitwise_or.reduce(lanes << shifts, axis=-1)
    return words.astype(np.uint8) if byte_pairs else words


# GGML type id -> (format, values per block, bytes per block, bits, group size)
_GGML = {
    0: ("f32", 1, 4, 32, 1), 1: ("fp16", 1, 2, 16, 1),
    30: ("bf16", 1, 2, 16, 1), 2: ("gguf_q4_0", 32, 18, 4, 32),
    3: ("gguf_q4_1", 32, 20, 4, 32), 6: ("gguf_q5_0", 32, 22, 5, 32),
    7: ("gguf_q5_1", 32, 24, 5, 32),
    8: ("gguf_q8_0", 32, 34, 8, 32), 12: ("gguf_q4_k", 256, 144, 4, 32),
    13: ("gguf_q5_k", 256, 176, 5, 32),
    14: ("gguf_q6_k", 256, 210, 6, 16),
}


@dataclass(frozen=True, slots=True)
class _GGEntry:
    path: Path
    name: str
    shape: tuple[int, ...]
    dtype: str
    offset: int
    nbytes: int


class _GGReader:
    """Hash exactly the consumed bytes and bound allocations across nested metadata."""
    _formats = "BbHhIifBxxQqd"
    def __init__(self, f, size):
        self.f, self.remaining = f, size
        self.digest = sha256()
        self.items_left = 4_000_000
        self.string_bytes_left = 128 << 20

    def read(self, n):
        _check(0 <= n <= self.remaining, "GGUF header out of bounds")
        raw = self.f.read(n)
        _check(len(raw) == n, "truncated GGUF header")
        self.remaining -= n
        self.digest.update(raw)
        return raw

    def number(self, fmt):
        return struct.unpack("<" + fmt, self.read(struct.calcsize("<" + fmt)))[0]

    def string(self):
        size = self.number("Q")
        _check(size <= self.string_bytes_left, "GGUF string data too large")
        self.string_bytes_left -= size
        return self.read(size).decode("utf8")

    def value(self, kind, depth=0):
        _check(kind <= 12 and depth <= 16, "invalid GGUF metadata type or nesting")
        if kind == 8:
            return self.string()
        if kind == 9:
            elem, n = self.number("I"), self.number("Q")
            _check(elem <= 12 and n <= min(self.remaining, self.items_left), "invalid GGUF array")
            self.items_left -= n
            if elem in (8, 9):
                return [self.value(elem, depth + 1) for _ in range(n)]
            fmt = "<" + self._formats[elem]
            raw = self.read(n * struct.calcsize(fmt))
            if elem == 7:
                _check(max(raw, default=0) <= 1, "invalid GGUF bool")
                return list(map(bool, raw))
            return [v for v, in struct.iter_unpack(fmt, raw)]
        value = self.number(self._formats[kind])
        if kind == 7:
            _check(value <= 1, "invalid GGUF bool")
            return bool(value)
        return value

    def metadata(self):
        _check(self.read(4) == b"GGUF" and self.number("I") == 3, "expected GGUF v3")
        count, kv = self.number("Q"), self.number("Q")
        _check(count * 32 + kv * 13 <= self.remaining and kv <= 100_000, "invalid GGUF counts")
        meta = {}
        for _ in range(kv):
            key, kind = self.string(), self.number("I")
            _check(key and key not in meta, "duplicate or empty GGUF key")
            value = self.value(kind)
            if key == "general.alignment":
                _check(kind == 4 and value > 0 and not value & (value - 1), "invalid GGUF alignment")
            meta[key] = value
        return count, meta


def read_gguf_metadata(path: str | Path) -> dict[str, object]:
    """Read bounded GGUF v3 key/value data without loading tensor payloads."""
    with Path(path).open("rb") as f:
        return _GGReader(f, os.fstat(f.fileno()).st_size).metadata()[1]


def _read_gguf(path):
    with path.open("rb", buffering=0) as f:
        stat = os.fstat(f.fileno())
        r = _GGReader(f, stat.st_size)
        count, meta = r.metadata()
        alignment = meta.get("general.alignment", 32)
        info = {}
        for _ in range(count):
            name, rank = r.string(), r.number("I")
            _check(name and name not in info and 1 <= rank <= 3, "invalid GGUF tensor")
            dims = tuple(r.number("Q") for _ in range(rank))
            kind, offset = r.number("I"), r.number("Q")
            _check(kind in _GGML, f"unknown GGUF tensor block type {kind}")
            fmt, block, size, bits, group = _GGML[kind]
            _check(all(dims) and dims[0] % block == 0 and offset % alignment == 0,
                   "invalid GGUF shape or offset")
            shape = dims[::-1] if rank > 1 else (1, dims[0])
            # _entry creates one descriptor per leading expert plane.
            _check(rank != 3 or shape[0] <= 4096, "GGUF expert tensor exceeds 4096 planes")
            info[name] = shape, fmt, bits, group, offset, prod(dims) // block * size
        base = (f.tell() + alignment - 1) // alignment * alignment
    entries, spans = {}, []
    for name, (shape, fmt, bits, group, offset, size) in info.items():
        start = base + offset
        _check(start + size <= stat.st_size, "truncated GGUF tensor")
        spans.append((start, start + size))
        dense = fmt in _DENSE
        raw_shape = shape if dense else (*shape[:-1], size // prod(shape[:-1]))
        physical = _GGEntry(path, name, raw_shape, fmt, start, size)
        scheme = QuantSchemeSpec(fmt, bits, group, packing_order="row_major" if dense else fmt,
                                 scale_dtype=None if dense else "fp16",
                                 zero_mode={"gguf_q4_0": "sym_off8", "gguf_q4_k": "affine_f32",
                                            "gguf_q4_1": "affine_f32", "gguf_q5_0": "sym_off16",
                                            "gguf_q5_1": "affine_f32", "gguf_q5_k": "affine_f32",
                                            "gguf_q6_k": "sym", "gguf_q8_0": "sym"}.get(fmt))
        entries[name] = _entry(name, shape, scheme, {"codes": physical})
    end = base
    for start, stop in sorted(spans):
        _check(start >= end, "overlapping GGUF tensors")
        end = stop
    return entries, r.digest.hexdigest(), [(path.name, stat.st_size, stat.st_mtime_ns)], meta


def encode_gguf_blocks(codes, fmt, d, *, scales=None, mins=None, dmin=None, m=None):
    """Pack prequantized GGML blocks. Affine Q4/Q5 codes are unsigned.

    Supply one d per block, plus m for Q4_1/Q5_1, dmin and eight scale/min
    pairs for Q4_K/Q5_K, or sixteen signed scales for Q6_K.
    """
    fmt = _fmt(fmt)
    layouts = {f: block for f, block, _, _, _ in _GGML.values() if f not in _DENSE}
    codes = np.asarray(codes)
    _check(fmt in layouts and codes.shape[-1] % layouts[fmt] == 0, "invalid GGUF block layout")
    count = codes.size // layouts[fmt]

    def integers(a, width, lo, hi):
        a = np.asarray(a)
        _check(a.dtype.kind in "iu" and a.size == count * width
               and np.all((a >= lo) & (a <= hi)), "invalid GGUF integer field")
        return a.reshape(count, width).astype(np.uint8)

    def halves(a):
        a = np.asarray(a)
        _check(a.dtype.kind in "fiu" and a.size == count and np.isfinite(a).all(),
               "invalid GGUF block scale")
        return _cast(a.reshape(count, 1), "fp16").view(np.uint8)

    if fmt == "gguf_q8_0":
        fields = halves(d), integers(codes, 32, -128, 127)
    elif fmt in ("gguf_q4_0", "gguf_q4_1", "gguf_q5_0", "gguf_q5_1"):
        levels = 32 if fmt.startswith("gguf_q5") else 16
        zero = levels // 2 if fmt.endswith("_0") else 0
        q = integers(codes, 32, -zero, levels-zero-1) + np.uint8(zero)
        fields = (halves(d),) if zero else (halves(d), halves(m))
        if levels == 32:
            fields += (np.packbits(q >> 4, axis=1, bitorder="little"),)
        fields += ((q[:, :16] & 15) | (q[:, 16:] << 4),)
    elif fmt in ("gguf_q4_k", "gguf_q5_k"):
        q = integers(codes, 256, 0, 31 if fmt == "gguf_q5_k" else 15).reshape(count, 8, 32)
        s, mn = integers(scales, 8, 0, 63), integers(mins, 8, 0, 63)
        fields = (halves(d), halves(dmin), s[:, :4] | ((s[:, 4:] >> 4) << 6),
                  mn[:, :4] | ((mn[:, 4:] >> 4) << 6), (s[:, 4:] & 15) | (mn[:, 4:] << 4))
        if fmt == "gguf_q5_k":
            fields += (np.packbits(q >> 4, axis=1, bitorder="little")[:, 0],)
        fields += (((q[:, ::2] & 15) | (q[:, 1::2] << 4)).reshape(count, 128),)
    else:
        q = (integers(codes, 256, -32, 31) + np.uint8(32)).reshape(count, 2, 4, 32)
        low = (q[:, :, :2] & 15) | (q[:, :, 2:] << 4)
        high = np.bitwise_or.reduce((q >> 4) << np.arange(0, 8, 2, dtype="u1")[:, None], axis=2)
        fields = (low.reshape(count, 128), high.reshape(count, 64),
                  integers(scales, 16, -128, 127), halves(d))
    return np.concatenate(fields, axis=1).reshape(*codes.shape[:-1], -1)


def decode_gguf_blocks(codes, fmt):
    """Decode whole GGML blocks along the final byte dimension."""
    fmt = _fmt(fmt)
    layouts = {f: size for f, _, size, _, _ in _GGML.values() if f not in _DENSE}
    _check(fmt in layouts and _bytes(codes).shape[-1] % layouts[fmt] == 0,
           "invalid GGUF block layout")
    b = codes.reshape(-1, layouts[fmt])

    def half(i):
        return b[:, i:i+2].view("<f2").astype(np.float32)

    if fmt == "gguf_q8_0":
        x = half(0) * b[:, 2:].view(np.int8)
    elif fmt in ("gguf_q4_0", "gguf_q4_1", "gguf_q5_0", "gguf_q5_1"):
        low = b[:, -16:]
        q = np.concatenate((low & 15, low >> 4), 1)
        five = fmt.startswith("gguf_q5")
        if five:
            q |= np.unpackbits(b[:, -20:-16], axis=1, bitorder="little") << 4
        if fmt.endswith("_0"):
            x = half(0) * (q.astype(np.int8) - (16 if five else 8))
        else:
            x = half(0) * q + half(2)
    elif fmt in ("gguf_q4_k", "gguf_q5_k"):
        lo, hi, tail = np.split(b[:, 4:16], 3, axis=1)
        sc = np.concatenate((lo & 63, (tail & 15) | ((lo >> 6) << 4)), 1)
        mn = np.concatenate((hi & 63, (tail >> 4) | ((hi >> 6) << 4)), 1)
        q = b[:, -128:].reshape(-1, 4, 32)
        q = np.stack((q & 15, q >> 4), axis=2).reshape(-1, 8, 32)
        if fmt == "gguf_q5_k":
            q |= ((b[:, None, 16:48] >> np.arange(8, dtype="u1")[:, None]) & 1) << 4
        x = (half(0) * sc)[..., None] * q - (half(2) * mn)[..., None]
    else:
        low = b[:, :128].reshape(-1, 2, 2, 32)
        high = b[:, 128:192].reshape(-1, 2, 1, 32)
        sc = b[:, 192:208].view(np.int8)
        q = np.concatenate((low & 15, low >> 4), axis=2)
        shifts = np.arange(0, 8, 2, dtype=np.uint8)[:, None]
        q |= ((high >> shifts) & 3) << 4
        x = (half(208) * sc)[..., None] * (q.reshape(-1, 16, 16).astype(np.int8) - 32)
    return x.reshape(*codes.shape[:-1], -1)


def _entry(name, shape, scheme, fields):
    roles = tuple(fields.items())
    experts = shape[0] if len(shape) == 3 else 1
    return TensorSliceEntry(name, shape, scheme, tuple((i, 0, shape[-2], roles)
                                                       for i in range(experts)))


def _float_type(tensor):
    _check(tensor.dtype in _FLOATS, f"invalid floating dtype for {tensor.name}")
    return _FLOATS[tensor.dtype]


def _safetensor_entry(name, key, fields):
    c, s, z, b, idx, gain = (fields.get(role) for role in PackedPlanes.__slots__)
    if key == "_blocks":
        _check(len(c.shape) in (3, 4) and all(c.shape) and c.shape[-1] == 16
               and c.dtype == "U8" and s is not None and s.dtype in ("F8_E8M0", "U8")
               and s.shape == c.shape[:-1] and z is b is idx is gain is None,
               f"invalid MXFP4 blocks for {name}")
        shape = (*c.shape[:-2], c.shape[-2] * 32)
        scheme = QuantSchemeSpec("mxfp4_g32", 4, 32, scale_dtype="e8m0", packing_order="lsb")
        return _entry(name, shape, scheme, fields)
    _check(len(c.shape) in (1, 2, 3) and all(c.shape), f"invalid shape for {name}")
    shape = c.shape if len(c.shape) > 1 else (1, *c.shape)
    n, k = shape[-2:]
    _check(z is None or b is None, "zeros and biases are mutually exclusive")
    if s is None:
        _check(len(fields) == 1, f"missing scales for {name}")
        fmt = _float_type(c)
        return _entry(name, shape, QuantSchemeSpec(fmt, 32 if fmt == "f32" else 16), fields)
    if len(shape) == 3 and c.dtype == "U32" and b is not None:
        _check(all(len(a.shape) == 3 and a.shape[0] == shape[0] for a in fields.values()),
               "invalid stacked affine planes")
        single = _safetensor_entry(name, key, {r: replace(a, shape=a.shape[1:]) for r, a in fields.items()})
        return _entry(name, (shape[0], *single.shape), single.scheme, fields)
    _check(len(shape) == 2 and len(c.shape) == 2 and all(s.shape), "invalid packed shape")
    if c.dtype == "I8":
        _check(s.shape in ((n,), (n, 1), (n, k // 64)) and (s.shape[-1] > 0)
               and (len(s.shape) == 1 or s.shape[1] == 1 or k % 64 == 0)
               and z is b is idx is gain is None, "expected per-row or G64 int8 scales")
        scheme = QuantSchemeSpec("q8", 8, k if s.shape in ((n,), (n, 1)) else 64,
                                 zero_mode="sym", scale_dtype=_float_type(s))
    elif key == "qweight":
        _check(c.dtype in ("I32", "U32") and len(s.shape) == 2 and b is gain is None,
               "invalid qweight")
        groups, cols = s.shape
        awq = k * 8 == cols
        n, k = cols, n if awq else n * 8
        _check(n % 8 == 0 and k % groups == 0 and (awq or c.shape[1] == n)
               and (z is None or (z.shape == (groups, n // 8) and z.dtype in ("I32", "U32"))),
               "invalid packed qweight or qzeros shape")
        group = k // groups
        if awq:
            _check(z is not None and group == 128 and idx is None, "invalid AWQ G128")
            fmt, mode = "awq_g128", "asym_int_u4"
        else:
            _check(idx is None or (idx.dtype == "I32" and idx.shape == (k,)), "invalid g_idx")
            fmt, mode = ("gptq_asym", "asym_u8_1_16") if z else ("gptq_sym", "sym_off8")
        scheme = QuantSchemeSpec(fmt, 4, group, zero_mode=mode, scale_dtype=_float_type(s),
                                 g_idx_mode="explicit" if idx else "none",
                                 packing_order="04152637" if awq else "gptq")
    elif key == "weight_packed" or c.dtype in ("I32", "U32"):
        _check(c.dtype in ("I32", "U32") and len(s.shape) == 2 and s.shape[0] == n
               and idx is gain is None, "invalid packed Q4 planes")
        k *= 8
        group = k // s.shape[1]
        _check(group * s.shape[1] == k, "invalid Q4 groups")
        bias_type = None
        if key == "weight_packed":
            _check(group == 128 and s.dtype in ("BF16", "F16") and b is None, "invalid CT G128")
            if z:
                _check((z.shape == s.shape and z.dtype in ("U8", "I8", "I32", "U32"))
                       or (z.dtype in ("U32", "I32") and z.shape in {
                           (n, (s.shape[1]+7)//8), ((n+7)//8, s.shape[1])}),
                       "invalid CT zeros")
            fmt, mode = ("ct_asym_g128", "asym_int_u4") if z else ("ct_sym_g128", "sym_off8")
        else:
            _check(c.dtype == "U32" and group in (64, 128) and b and b.shape == s.shape
                   and z is None, "invalid MLX affine planes")
            bias_type = _float_type(b)
            fmt, mode = f"mlx_affine_g{group}", "affine_" + bias_type.replace("fp16", "f16")
        scheme = QuantSchemeSpec(fmt, 4, group, zero_mode=mode, scale_dtype=_float_type(s),
                                 bias_dtype=bias_type, packing_order="lsb")
    else:
        _check(z is b is idx is None, "unexpected floating weight metadata")
        if gain or s.dtype in ("F8_E8M0", "U8"):
            group = 16 if gain else 32
            _check(c.dtype in ("U4", "U8") and s.dtype in (
                ("U8", "F8_E4M3", "F8_E4M3FN", "FP8") if gain else ("F8_E8M0", "U8")),
                "invalid FP4 storage")
            k *= 1 if c.dtype == "U4" else 2
            _check(k % group == 0 and s.shape == (n, k // group), "invalid FP4 scales")
            if gain:
                _check(gain.dtype == "F32" and prod(gain.shape) == 1, "invalid weight_scale_2")
            scheme = QuantSchemeSpec("nvfp4_g16" if gain else "mxfp4_g32", 4, group,
                                     scale_dtype="e4m3fn" if gain else "e8m0", packing_order="lsb")
        else:
            _check(c.dtype in ("F8_E4M3", "F8_E4M3FN", "F8_E4M3FNUZ", "FP8", "U8"), "invalid FP8 storage")
            grid = ((n+127)//128, (k+127)//128)
            if s.name.endswith("weight_scale_inv") and s.shape == grid:
                fmt, group = "fp8_block128", 128
            elif s.shape in ((), (1,), (1, 1)):
                fmt, group = "fp8_tensor", 0
            elif s.shape == (n, 1):
                fmt, group = "fp8_channel", 1
            else:
                _check(s.shape == grid, "invalid FP8 scale grid")
                fmt, group = "fp8_block128", 128
            order = "e4m3fnuz" if c.dtype == "F8_E4M3FNUZ" else "e4m3fn"
            scheme = QuantSchemeSpec(fmt, 8, group, scale_dtype=_float_type(s), packing_order=order)
    return _entry(name, (n, k), scheme, fields)


_ROLES = {"scales": "scales", "weight_scale": "scales", "weight_scale_inv": "scales",
          "weight_scale_2": "global_scales", "qzeros": "zeros", "weight_zero_point": "zeros",
          "biases": "biases", "g_idx": "g_idx"}


def _group_entries(tensors):
    entries, used = {}, set()
    for physical, c in tensors.items():
        if physical.endswith("_blocks"):
            base = physical[:-7]
            scales = tensors.get(base + "_scales")
            _check(base and scales is not None and base not in entries,
                   f"missing scales or duplicate logical weight for {physical}")
            fields = {"codes": c, "scales": scales}
            used.update((physical, base + "_scales"))
            entries[base] = _safetensor_entry(base, "_blocks", fields)
            continue
        stem, dot, key = physical.rpartition(".")
        if key not in ("qweight", "weight_packed", "weight"):
            continue
        name, fields = stem + dot + "weight", {"codes": c}
        _check(name not in entries, f"duplicate logical weight {name}")
        for suffix, role in _ROLES.items():
            plane = tensors.get(stem + dot + suffix)
            if plane:
                _check(role not in fields, f"duplicate {role} for {name}")
                fields[role] = plane
        used.update(v.name for v in fields.values())
        entries[name] = _safetensor_entry(name, key, fields)
    for name in tensors.keys() - used:
        c = tensors[name]
        if name.rpartition(".")[2] in _ROLES or name.endswith("_scales"):
            raise ValueError(f"orphan weight metadata {name}")
        if c.dtype in _FLOATS:
            _check(name not in entries, f"duplicate logical weight {name}")
            entries[name] = _safetensor_entry(name, "", {"codes": c})
    return entries


def _storage(physical):
    shape = physical.shape
    if isinstance(physical, _GGEntry):
        return physical.offset, np.dtype(_DENSE.get(physical.dtype, np.uint8)), shape
    if physical.dtype == "U4":
        shape = (*shape[:-1], shape[-1] // 2)
    return tensor_data_offset(physical), np.dtype(_DTYPES[physical.dtype]), shape


@contextmanager
def _maps():
    files = {}
    try:
        yield files
    finally:
        for mm in files.values():
            madvise_dontneed(mm, 0, len(mm))
            try:
                mm.close()
            except BufferError:
                # A borrowed NumPy view outlived the context. Its buffer export
                # owns the mapping until the last reference goes away.
                pass


def _view(files, physical, expert=0):
    if physical.path not in files:
        with physical.path.open("rb") as f:
            files[physical.path] = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    mm = files[physical.path]
    offset, dtype, shape = _storage(physical)
    _check(offset + physical.nbytes <= len(mm), "truncated weight")
    a = np.frombuffer(mm, dtype, prod(shape), offset).reshape(shape)
    if physical.name.endswith("_blocks"):
        if len(shape) == 4:
            return a.reshape(shape[0], shape[1], shape[2] * 16)[expert]
        return a.reshape(shape[0], shape[1] * 16)
    return a[expert] if len(shape) == 3 else a


def _planes(files, roles, expert=0):
    arrays = {role: _view(files, p, expert) for role, p in roles}
    if arrays["codes"].ndim == 1:
        arrays["codes"] = arrays["codes"][None, :]
    return PackedPlanes(**arrays)


def _resolve_scheme(s, roles, files):
    """Inspect only metadata that cannot be inferred from a tensor header."""
    parts = dict(roles)
    if "global_scales" in parts:
        gain = _view(files, parts["global_scales"]).item()
        s = replace(s, global_gain=gain)
    if "g_idx" in parts:
        idx = _view(files, parts["g_idx"])
        _check(idx.min() >= 0 and idx.max() < idx.size // s.group_size, "g_idx out of bounds")
        if not np.array_equal(idx, np.arange(idx.size) // s.group_size):
            s = replace(s, group_order="desc_act")
    if s.format == "gptq_asym":
        words = _view(files, parts["zeros"]).view(np.uint32).ravel()
        if all(np.all(words[i:i+65536] == 0x77777777) for i in range(0, words.size, 65536)):
            s = replace(s, format="gptq_sym", zero_mode="sym_off8")
    return s


def _word_columns(words, lo, hi, awq=False):
    block = unpack_u4(words[:, lo//8:(hi+7)//8], awq=awq)
    return block[:, lo % 8:lo % 8 + hi - lo].T


def _q4_rows(s, p, lo, hi):
    """Return logical [rows,K] nibbles and [rows,groups] metadata."""
    f = _fmt(s.format)
    z = b = None
    if f == "awq_g128" or f.startswith("gptq"):
        awq = f == "awq_g128"
        q = _word_columns(p.codes, lo, hi, True) if awq else unpack_u4(p.codes[:, lo:hi].T)
        scale = p.scales[:, lo:hi].T
        if p.zeros is not None:
            z = _word_columns(p.zeros, lo, hi, awq)
            if not awq:
                z += 1
    else:
        q = unpack_u4(p.codes[lo:hi])
        scale = p.scales[lo:hi]
        if p.biases is not None:
            b = _float(p.biases[lo:hi])
        if p.zeros is not None:
            if p.zeros.shape == p.scales.shape:
                z = p.zeros[lo:hi]
            elif p.zeros.shape[0] == p.scales.shape[0]:
                z = unpack_u4(p.zeros[lo:hi])[:, :scale.shape[1]]
            else:
                z = _word_columns(p.zeros.T, lo, hi)
            _check(z.min() >= 0 and z.max() <= 15, "u4 zero outside 0..15")
            z = z.astype(np.uint8)
    if s.zero_mode in _SYM:
        _check(z is None or np.all(z == 8), "invalid symmetric zero")
        z = np.full(scale.shape, 8, np.uint8)
    return q, _float(scale), z, b


def _rows(s, p):
    return p.scales.shape[1] if s.format == "awq_g128" or s.format.startswith("gptq") else p.codes.shape[0]


def _fp8_scale_rows(s, p, lo, hi):
    if s.group_size == 128:
        return p.scales[lo//128:(hi+127)//128]
    if s.group_size == 1 and p.scales.size != 1:
        return p.scales[lo:hi]
    return p.scales


def _validate_q8(s, p):
    codes, scales = p.codes, p.scales
    _check(s.bits == 8 and codes.dtype == np.int8 and codes.ndim in (2, 3) and all(codes.shape),
           "Q8 requires a signed int8 matrix or expert stack")
    k = codes.shape[-1]
    _check(type(s.group_size) is int and s.group_size > 0 and k % s.group_size == 0,
           "Q8 group size must be positive and divide K")
    groups = k // s.group_size
    _check(scales is not None and (scales.shape == (*codes.shape[:-1], groups)
                                   or groups == 1 and scales.shape == codes.shape[:-1]),
           "invalid Q8 scale shape")
    _check(scales.dtype in _DENSE.values() and
           (s.scale_dtype is None or _DENSE.get(_fmt(s.scale_dtype)) == scales.dtype),
           "invalid Q8 scale dtype")
    _check(p.zeros is p.biases is p.g_idx is p.global_scales is None
           and s.zero_mode in (None, "sym") and s.global_gain == 1 and s.group_order == "seq"
           and s.g_idx_mode == "none" and s.packing_order == "row_major"
           and (s.group_axis, s.weight_axis) == (1, 0),
           "unsupported Q8 metadata")


def _validate_rows(s, p, lo, hi):
    f = _fmt(s.format)
    if f in _Q4:
        scale = p.scales[:, lo:hi] if f.startswith(("awq", "gptq")) else p.scales[lo:hi]
        _check(np.isfinite(_float(scale)).all(), "nonfinite Q4 scale")
        if p.biases is not None:
            _check(np.isfinite(_float(p.biases[lo:hi])).all(), "nonfinite Q4 bias")
        if f.startswith("ct_") and p.zeros is not None and p.zeros.shape == p.scales.shape:
            z = p.zeros[lo:hi]
            _check(z.min() >= 0 and z.max() <= 15, "u4 zero outside 0..15")
    elif f == "q8":
        _validate_q8(s, p)
        _check(np.isfinite(_float(p.scales[lo:hi])).all(), "nonfinite Q8 scale")
    elif f.startswith("fp8"):
        codes = p.codes[lo:hi]
        bad = codes == 128 if _fnuz(s) else (codes & 127) == 127
        _check(not bad.any() and np.isfinite(_float(_fp8_scale_rows(s, p, lo, hi))).all(),
               "invalid FP8 code or scale")
    elif f == "mxfp4_g32":
        _check(not np.any(p.scales[lo:hi] == 255), "invalid E8M0 exponent")
    elif f == "nvfp4_g16":
        _check(not np.any((p.scales[lo:hi] & 127) == 127), "invalid NVFP4 E4M3FN scale")
    elif f.startswith("gguf_"):
        stride, offsets = {"gguf_q4_0": (18, (0,)), "gguf_q8_0": (34, (0,)),
                           "gguf_q4_1": (20, (0, 2)), "gguf_q5_0": (22, (0,)),
                           "gguf_q5_1": (24, (0, 2)), "gguf_q5_k": (176, (0, 2)),
                           "gguf_q4_k": (144, (0, 2)), "gguf_q6_k": (210, (208,))}[f]
        blocks = p.codes[lo:hi].reshape(-1, stride)
        for i in offsets:
            _check(np.isfinite(blocks[:, i:i+2].view("<f2")).all(), "nonfinite GGUF scale")


def _expert_planes(s: QuantSchemeSpec, p: PackedPlanes, i: int) -> PackedPlanes:
    n_experts = p.codes.shape[0]
    f = _fmt(s.format)
    scales = p.scales
    if scales is not None:
        if scales.ndim == 3 or f == "q8":
            scales = scales[i]
        elif f == "fp8_tensor" and scales.ndim == 1 and scales.shape[0] == n_experts:
            scales = scales[i:i + 1]
    zeros = None if p.zeros is None else (p.zeros[i] if p.zeros.ndim == 3 else p.zeros)
    biases = None if p.biases is None else (p.biases[i] if p.biases.ndim == 3 else p.biases)
    g_idx = None if p.g_idx is None else (p.g_idx[i] if p.g_idx.ndim == 2 else p.g_idx)
    gscales = p.global_scales
    if gscales is not None and gscales.ndim >= 1 and gscales.shape[0] == n_experts and gscales.size > 1:
        gscales = gscales[i:i + 1] if gscales.ndim == 1 else gscales[i]
    return PackedPlanes(
        codes=p.codes[i],
        scales=scales,
        zeros=zeros,
        biases=biases,
        g_idx=g_idx,
        global_scales=gscales,
    )


def decode_packed(scheme: QuantSchemeSpec, planes: PackedPlanes, row_start=0, row_end=None):
    """Decode a physical row interval to logical FP32 values."""
    s, p = scheme, planes
    if _fmt(s.format) == "q8":
        _validate_q8(s, p)
    if p.codes.ndim == 3:
        return np.stack([
            decode_packed(s, _expert_planes(s, p, i), row_start, row_end)
            for i in range(p.codes.shape[0])
        ])
    n = _rows(s, p)
    lo, hi = row_start, n if row_end is None else row_end
    _check(0 <= lo < hi <= n, "invalid row interval")
    _validate_rows(s, p, lo, hi)
    f = _fmt(s.format)
    raw = p.codes[lo:hi]
    if f in _DENSE:
        return _float(raw)
    if f.startswith("gguf_"):
        return decode_gguf_blocks(raw, f)
    if f == "q8":
        groups = raw.shape[-1] // s.group_size
        scale = _float(p.scales[lo:hi]).reshape(hi-lo, groups, 1)
        return (raw.reshape(hi-lo, groups, -1) * scale).reshape(raw.shape)
    if f in _Q4:
        q, scale, zero, bias = _q4_rows(s, p, lo, hi)
        idx = p.g_idx
        if idx is None:
            idx = np.arange(q.shape[1]) // s.group_size
        _check(idx.min() >= 0 and idx.max() < scale.shape[1], "g_idx out of bounds")
        q = q.astype(np.float32)
        if zero is not None:
            return (q - zero[:, idx]) * scale[:, idx]
        return q * scale[:, idx] + bias[:, idx]
    if f.startswith("fp8"):
        decoder = decode_e4m3fnuz_u8 if _fnuz(s) else decode_e4m3fn_u8
        scales = _float(_fp8_scale_rows(s, p, lo, hi))
        if s.group_size == 128:
            scales = scales[(np.arange(lo, hi)//128 - lo//128)[:, None], np.arange(raw.shape[1])//128]
        return decoder(raw) * scales
    _check(f in _FP4, f"unsupported format {f}")
    q = decode_e2m1_u4(unpack_u4(raw))
    scales = p.scales[lo:hi]
    if f == "mxfp4_g32":
        factors = decode_e8m0_u8(scales)
    else:
        gain = s.global_gain if p.global_scales is None else p.global_scales.item()
        factors = decode_e4m3fn_u8(scales) * np.float32(gain)
    with np.errstate(over="ignore"):
        out = q.reshape(*scales.shape, -1) * factors[..., None]
    _check(np.isfinite(out).all(), f"{f} product overflows F32")
    return out.reshape(hi-lo, -1)


def _pack_columns(values, lane, *, awq=False):
    """Pack output columns, possibly contributing only part of a word."""
    if lane == 0 and len(values) % 8 == 0:
        return pack_u4(values.T, awq=awq)
    order = _AWQ_ORDER if awq else range(8)
    shifts = np.array(order[lane:lane+len(values)], np.uint32) * 4
    return np.bitwise_or.reduce(values.T.astype(np.uint32) << shifts, axis=1, keepdims=True)


def _q4_output(t, q, scale, zero, bias, lane):
    """Prove an exact metadata change, then encode the destination wire order."""
    f, mode = _fmt(t.format), t.zero_mode
    transposed = f.startswith(("awq", "gptq"))
    if zero is None and not mode.startswith("affine"):
        # An affine source admits integer zeros only on its exact scale grid.
        ratio = np.divide(-bias.astype(np.float64), scale, out=np.zeros_like(scale, np.float64),
                          where=scale != 0)
        _check(np.all((ratio >= 0) & (ratio <= 16) & (ratio == np.floor(ratio)))
               and np.array_equal(-ratio * scale, bias), "nonintegral affine zero")
        zero = ratio.astype(np.uint8)
    if mode in _SYM:
        _check(np.all(zero == 8), "symmetric Q4 requires zero 8")
    if mode == "asym_int_u4" or f == "awq_g128":
        _check(not np.any(zero == 16), "GPTQ zero 16 cannot fit u4 (0..15)")
    if mode.startswith("affine") and zero is not None:
        if mode == "affine_f16":
            exact, bias = prove_exact_affine_f16_bias(scale, zero)
            _check(exact, "inexact affine_f16 scale or bias")
        else:
            scale, bias = pack_affine_f32_meta(scale, zero, require_exact=True)
    if bias is not None and zero is not None:
        # Rounding the intermediate q*s must not change the decoded result.
        values = q.reshape(*scale.shape, -1).astype(np.float32)
        _check(np.array_equal((values - zero[..., None]) * scale[..., None],
                              values * scale[..., None] + bias[..., None]),
               "inexact affine FP32 evaluation")
    if f == "awq_g128":
        codes = _pack_columns(q, lane, awq=True)
    elif f.startswith("gptq"):
        codes = pack_u4(q).T
    else:
        codes = pack_u4(q)
    out = {"codes": codes}
    if mode == "asym_int_u4" and not transposed and not f.startswith("ct"):
        out["meta"] = pack_asym_int_u4_meta(scale, zero)
        return out
    out["scales"] = _cast(scale.T if transposed else scale, _scale_type(t))
    if f == "awq_g128":
        out["zeros"] = _pack_columns(zero, lane, awq=True)
    elif f.startswith("gptq"):
        _check(np.all((zero >= 1) & (zero <= 16)), "GPTQ zeros require 1..16")
        out["zeros"] = _pack_columns(zero - 1, lane)
        if t.g_idx_mode == "explicit":
            out["g_idx"] = np.arange(q.shape[1], dtype=np.int32) // t.group_size
    elif mode.startswith("affine"):
        out["biases"] = _cast(bias, t.bias_dtype or mode[7:])
    elif mode not in _SYM:
        out["zeros"] = zero
    return out


def _requantize(t, values, lane):
    """Explicit lossy path. Preserve the established G64 affine quantizer."""
    f, mode = _fmt(t.format), t.zero_mode
    if f in _DENSE:
        was_finite = np.isfinite(values).all()
        out = _cast(values, f, exact=False)
        if was_finite:
            _check(np.isfinite(_float(out)).all(),
                   f"finite-to-nonfinite overflow casting to {f}")
        return {"codes": out}
    _check(f in _Q4 and mode and t.group_order == "seq", "unsupported requant target")
    dtype = _scale_type(t)
    if t.group_size == 64 and mode.startswith("affine"):
        q, scale, bias = pack_q4_g64(values, scale_dtype=_DENSE[dtype])
        bias = _cast(_float(bias), t.bias_dtype or mode[7:], exact=False)
        _check(np.isfinite(_float(bias)).all(), "Q4 bias overflow")
        return {"codes": q, "scales": scale, "biases": bias}
    _check(np.isfinite(values).all(), "nonfinite Q4 weights")
    groups = values.reshape(len(values), -1, t.group_size)
    low, high = groups.min(-1), groups.max(-1)
    if mode in _SYM:
        scale = np.maximum(-low/8, high/7)
    elif mode.startswith("affine"):
        scale = (high-low)/15
    else:
        scale = (np.maximum(high, 0)-np.minimum(low, 0))/15
    scale = _float(_cast(scale, dtype, exact=False))
    _check(np.isfinite(scale).all(), "Q4 scale overflow")
    divisor = np.where(scale == 0, 1, scale)
    zero = bias = None
    if mode.startswith("affine"):
        bias = _float(_cast(low, t.bias_dtype or mode[7:], exact=False))
        _check(np.isfinite(bias).all(), "Q4 bias overflow")
        offset = -bias
    else:
        if mode in _SYM:
            zero = np.full(scale.shape, 8, "u1")
        else:
            minimum = int(f.startswith("gptq"))
            zero = np.clip(np.rint(-low/divisor), minimum, 15).astype("u1")
        offset = zero * scale
    q = np.clip(np.rint((groups+offset[..., None])/divisor[..., None]), 0, 15)
    return _q4_output(t, q.reshape(values.shape).astype("u1"), scale, zero, bias, lane)


def _convert_rows(s, t, p, route, lo, hi, lane):
    f = _fmt(t.format)
    if route == RepackRoute.REQUANT:
        return _requantize(t, decode_packed(s, p, lo, hi), lane)
    if f in _DENSE:
        if route == RepackRoute.IDENTITY:
            return {"codes": p.codes[lo:hi]}
        x = decode_packed(s, p, lo, hi)
        if _fmt(s.format) not in _DENSE:
            _check(np.isfinite(x).all(), "nonfinite decoded weight")
        was_finite = np.isfinite(x).all()
        out = _cast(x, f, exact=route.is_exact)
        if was_finite:
            _check(np.isfinite(_float(out)).all(),
                   f"finite-to-nonfinite overflow casting {s.format} to {f}")
        return {"codes": out}
    _validate_rows(s, p, lo, hi)
    if f in _Q4:
        if route == RepackRoute.IDENTITY:
            return _slice_identity_q4(s, p, lo, hi, lane)
        q, scale, zero, bias = _q4_rows(s, p, lo, hi)
        if route == RepackRoute.LOSSLESS_G128_TO_2XG64:
            scale, zero, bias = (None if a is None else np.repeat(a, 2, axis=1)
                                 for a in (scale, zero, bias))
        return _q4_output(t, q, scale, zero, bias, lane)
    if f.startswith("fp8"):
        codes, scale = p.codes[lo:hi], _fp8_scale_rows(s, p, lo, hi)
        if route != RepackRoute.IDENTITY:
            codes, scale = convert_e4m3fn_to_e4m3fnuz(codes, _float(scale))
            scale = _cast(scale, t.scale_dtype or "f32")
        return {"codes": codes, "scales": scale}
    if f == "q8":
        return {"codes": p.codes[lo:hi], "scales": p.scales[lo:hi]}
    if f in _FP4:
        out = {"codes": p.codes[lo:hi], "scales": p.scales[lo:hi]}
        if p.global_scales is not None:
            out["global_scales"] = p.global_scales
        return out
    return {"codes": p.codes[lo:hi]}


def _ct_zero_layout(p):
    """Return ('full'|'hpack'|'vpack'|None) for compressed-tensors zeros."""
    if p.zeros is None:
        return None
    if p.zeros.shape == p.scales.shape:
        return "full"
    if p.zeros.shape[0] == p.scales.shape[0]:
        return "hpack"
    return "vpack"


def _slice_identity_q4(s, p, lo, hi, lane):
    """Preserve exact source plane presence, dtype, and packing layout on slices."""
    f = _fmt(s.format)
    q, scale, zero, bias = _q4_rows(s, p, lo, hi)
    if f == "awq_g128":
        return {
            "codes": _pack_columns(q, lane, awq=True),
            "scales": _cast(scale.T, _scale_type(s)),
            "zeros": _pack_columns(zero, lane, awq=True),
        }
    if f.startswith("gptq"):
        out = {
            "codes": p.codes[:, lo:hi],
            "scales": p.scales[:, lo:hi],
        }
        if p.zeros is not None:
            out["zeros"] = _pack_columns(zero - 1, lane)
        if p.g_idx is not None:
            out["g_idx"] = p.g_idx
        return out
    out = {"codes": p.codes[lo:hi], "scales": p.scales[lo:hi]}
    if p.biases is not None:
        out["biases"] = p.biases[lo:hi]
    if p.zeros is not None:
        kind = _ct_zero_layout(p)
        if kind in ("full", "hpack"):
            out["zeros"] = p.zeros[lo:hi]
        else:
            out["zeros"] = _pack_columns(zero, lane)
    return out


def _layout(t, role, *, source_planes=None, identity=False):
    """Logical row axis and number of logical rows per physical element."""
    f = _fmt(t.format)
    if role in ("global_scales", "g_idx"):
        return 0, 0
    if f.startswith("fp8") and role == "scales":
        return 0, t.group_size
    if f.startswith(("awq", "gptq")):
        return 1, 8 if role == "zeros" or (role == "codes" and f == "awq_g128") else 1
    if identity and f.startswith("ct_") and role == "zeros" and source_planes is not None:
        if _ct_zero_layout(source_planes) == "vpack":
            return 1, 8
    return 0, 1


def _plane_sizes(t, p, n, k, *, identity=False):
    """Destination bytes for one expert, known before the first value proof."""
    f = _fmt(t.format)
    if f in _DENSE:
        return {"codes": n*k*np.dtype(_DENSE[f]).itemsize}
    if f.startswith("gguf_"):
        return {"codes": n*p.codes.shape[-1]}
    if f == "q8":
        return {"codes": n*k, "scales": n*(k//t.group_size)*p.scales.dtype.itemsize}
    if f in _FP4:
        sizes = {"codes": n*k//2, "scales": n*k//t.group_size}
        if p.global_scales is not None:
            sizes["global_scales"] = 4
        return sizes
    if f.startswith("fp8"):
        count = ((n+127)//128)*((k+127)//128) if t.group_size == 128 else (n if t.group_size else 1)
        return {"codes": n*k, "scales": count*np.dtype(_DENSE[_fmt(t.scale_dtype or "f32")]).itemsize}
    _check(f in _Q4 and t.group_size > 0 and k % t.group_size == 0 and k % 8 == 0,
           "invalid Q4 target shape")
    if identity:
        sizes = {"codes": n * k // 2, "scales": (n * k // t.group_size) * p.scales.dtype.itemsize}
        if f.startswith(("awq", "gptq")):
            _check(n % 8 == 0, "packed columns require N divisible by 8")
        if p.zeros is not None:
            if f.startswith(("awq", "gptq")):
                sizes["zeros"] = (n // 8) * (k // t.group_size) * p.zeros.dtype.itemsize
            else:
                kind = _ct_zero_layout(p)
                if kind == "vpack":
                    _check(n % 8 == 0, "packed CT zero rows require N divisible by 8")
                    sizes["zeros"] = ((n + 7) // 8) * (k // t.group_size) * p.zeros.dtype.itemsize
                elif kind == "hpack":
                    sizes["zeros"] = n * p.zeros.shape[1] * p.zeros.dtype.itemsize
                else:
                    sizes["zeros"] = (n * k // t.group_size) * p.zeros.dtype.itemsize
        if p.biases is not None:
            sizes["biases"] = (n * k // t.group_size) * p.biases.dtype.itemsize
        if p.g_idx is not None:
            sizes["g_idx"] = k * p.g_idx.dtype.itemsize
        return sizes
    mode, groups = t.zero_mode, n*k//t.group_size
    if mode == "asym_int_u4" and f.startswith(("q4_", "mlx")):
        return {"codes": n*k//2, "meta": groups*4}
    sizes = {"codes": n*k//2, "scales": groups*np.dtype(_DENSE[_scale_type(t)]).itemsize}
    if f.startswith(("awq", "gptq")):
        _check(n % 8 == 0, "packed columns require N divisible by 8")
        sizes["zeros"] = groups//2
        if t.g_idx_mode == "explicit":
            sizes["g_idx"] = k*4
    elif mode and mode.startswith("affine"):
        sizes["biases"] = groups*np.dtype(_DENSE[_fmt(t.bias_dtype or mode[7:])]).itemsize
    elif mode not in _SYM:
        sizes["zeros"] = groups
    return sizes


def _write_rows(arena, name, role, a, expert, row, n, axis, unit):
    if unit == 0:
        if row == 0:
            arena.write_span(name, role, expert * a.nbytes, np.ascontiguousarray(a))
        return
    width, first = (n+unit-1)//unit, row//unit
    if axis == 0:
        if row % unit:
            # A partial FP8 block already emitted its scale in the last chunk.
            first += 1
            a = a[1:]
            if not len(a):
                return
        stride = a.nbytes // len(a)
        arena.write_span(name, role, (expert * width + first) * stride, np.ascontiguousarray(a))
    else:
        for i, line in enumerate(a):
            offset = ((expert * len(a) + i) * width + first) * a.itemsize
            arena.write_span(name, role, offset, np.ascontiguousarray(line))


def _write_converted(arena, name, expert, start, n, p, s, t, route, chunk_rows, files):
    identity = route == RepackRoute.IDENTITY
    _check(_layout(t, "scales")[1] != 128 or start % 128 == 0, "unaligned FP8 block slice")
    packed = _layout(t, "zeros", source_planes=p, identity=identity)[1] == 8
    pending = {}
    row = 0
    while row < n:
        step = min(n-row, chunk_rows)
        if packed:
            # Accumulate at most one unfinished word per physical row.
            step = step//8*8 if step >= 8 else min(step, 8 - row%8)
        lo = start + row
        out = _convert_rows(s, t, p, route, lo, lo+step, row%8)
        for role, a in out.items():
            axis, unit = _layout(t, role, source_planes=p, identity=identity)
            if unit == 8:
                if role in pending:
                    a |= pending.pop(role)
                if (row+step) % 8:
                    pending[role] = a
                    continue
            _write_rows(arena, name, role, a, expert, row, n, axis, unit)
        row += step
        del out, a
        for mm in files.values():
            madvise_dontneed(mm, 0, len(mm))


def _copy_planes(arena, name, expert, p, chunk_rows, n, files, roles):
    """Byte identity also preserves opaque metadata, padding bits and NaN payloads."""
    for role, physical in roles:
        a = getattr(p, role)
        offset = _storage(physical)[0]
        if len(physical.shape) == 4 or (len(physical.shape) == 3 and not physical.name.endswith("_blocks")):
            offset += expert * a.nbytes
        flat = a.reshape(-1).view(np.uint8)
        step = max(1, (flat.size * chunk_rows + n-1)//n)
        for i in range(0, flat.size, step):
            arena.write_span(name, role, expert * flat.size + i, flat[i:i+step])
            madvise_dontneed(files[physical.path], offset+i, min(step, flat.size-i))


def _is_gguf(path):
    if path.is_dir():
        return False
    if path.suffix.lower() == ".gguf":
        return True
    with path.open("rb", buffering=0) as f:
        return f.read(4) == b"GGUF"


def _header(path, *, allow_raw=False, include=None):
    """Keep the cache usable for legacy arbitrary WeightStream byte planes."""
    if _is_gguf(path):
        entries, digest, stats, metadata = _read_gguf(path)
        if include is not None:
            entries = {k: v for k, v in entries.items() if include(k)}
        tag, safe, gguf, headers = "gguf_v3", None, digest, {}
    else:
        metadata = {}
        stream = WeightStream(path)
        try:
            entries = _group_entries(stream.entries if include is None else
                                     {k: v for k, v in stream.entries.items() if include(k)})
        except ValueError:
            if not allow_raw:
                raise
            # The file and index are valid safetensors, but the keys do not
            # describe a supported logical layout. Never admit it for repack.
            entries = {}
        tag, safe, gguf = "safetensors", stream.header_sha256, None
        stats, headers = stream.shard_stats, stream.shard_headers
    header = dict(source_format_tag=tag, realpath=str(path),
                  safetensors_header_sha256=safe, gguf_header_sha256=gguf,
                  file_size=sum(size for _, size, _ in stats),
                  mtime_ns=max(mtime for _, _, mtime in stats),
                  gain_norm_version=1, tensor_count=len(entries),
                  shards=stats, shard_headers=headers)
    return dict(sorted(entries.items())), header, metadata


def _manifest(entries, header, resolved):
    schemes = {name: e.scheme.canonical_dict() for name, e in entries.items()}
    for name in entries.keys() - resolved:
        spec = schemes[name]
        if spec["format"] == "nvfp4_g16":
            spec["global_gain"] = None
        if spec["g_idx_mode"] == "explicit":
            spec["group_order"] = None
    return dict(header, source_quant_scheme_digest=_digest(schemes),
                shards=header["shards"].copy(), shard_headers=header["shard_headers"].copy())


class WeightBundle:
    """Immutable source descriptors. Only access to entries resolves payload metadata."""

    def __init__(self, path: str | Path, *, include=None):
        self.path = Path(path).resolve()
        self._entries, self._header, metadata = _header(self.path, include=include)
        # Keep tokenizer arrays out of the source manifest and its cache key.
        self.gguf_metadata = MappingProxyType(metadata)
        self._resolved = set()

    def source_manifest(self) -> dict[str, object]:
        """Hash known scheme fields without opening any payloads.

        A bare header cannot identify a stored NVFP4 gain or GPTQ permutation.
        Access entries first for a digest including those physical values.
        """
        return _manifest(self._entries, self._header, self._resolved)

    def list_logical_tensors(self) -> tuple[str, ...]:
        return tuple(self._entries)

    def _resolve(self, name, files):
        e = self._entries[name]
        if name not in self._resolved:
            s = _resolve_scheme(e.scheme, e.parts[0][3], files)
            e = self._entries[name] = replace(e, scheme=s)
            self._resolved.add(name)
        return e

    @property
    def entries(self) -> Mapping[str, TensorSliceEntry]:
        for name in self._entries.keys() - self._resolved:
            with _maps() as files:
                self._resolve(name, files)
        return MappingProxyType(self._entries)

    def __getitem__(self, name):
        with _maps() as files:
            return self._resolve(name, files)

    @contextmanager
    def mapped(self, prefix: str = "", *, names=None) -> ContextManager[Mapping[str, PackedPlanes]]:
        """Borrow read-only physical planes. Release all views before leaving."""
        with _maps() as files:
            result = {}
            try:
                for name in self._entries if names is None else names:
                    if name.startswith(prefix):
                        e = self._resolve(name, files)
                        fields = e.parts[0][3]
                        if e.scheme.format in _DENSE:
                            if len(e.parts) == 1 or all(part[3] == fields for part in e.parts):
                                result[name] = _planes(files, fields, slice(None))
                            else:
                                result[name] = PackedPlanes(np.stack([
                                    _planes(files, roles, expert).codes[lo:hi]
                                    for expert, lo, hi, roles in e.parts]))
                            continue
                        for expert, lo, hi, roles in e.parts:
                            p = _planes(files, roles, expert)
                            for row in range(lo, hi, 128):
                                _validate_rows(e.scheme, p, row, min(hi, row+128))
                                for mm in files.values():
                                    madvise_dontneed(mm, 0, len(mm))
                            del p
                        _check(all(part[3] == fields for part in e.parts),
                               "use stream_repack for a multipart packed stack")
                        result[name] = _planes(files, fields, slice(None))
                yield MappingProxyType(result)
            finally:
                result.clear()

    def visit_shards(self, names, consume):
        """Visit logical tensors with borrowed planes grouped by backing shard.

        A logical weight with metadata in a separate file needs both mappings
        for its group. No array returned by the callback may retain a mapping.
        """
        groups = {}
        for name in names:
            paths = frozenset(t.path for _, _, _, fields in self._entries[name].parts for _, t in fields)
            groups.setdefault(paths, []).append(name)
        for group in groups.values():
            with self.mapped(names=group) as planes:
                for name in group:
                    consume(name, planes[name])

    def slice_fused(self, name: str, sizes: tuple[int, ...]) -> tuple[TensorSliceEntry, ...]:
        e = self[name]
        _check(len(e.shape) in (2, 3) and all(type(i) is int and i > 0 for i in sizes)
               and sum(sizes) == e.shape[-2], "invalid fused row sizes")
        start, out = 0, []
        for size in sizes:
            stop = start + size
            parts = tuple((expert, start, stop, roles) for expert, _, _, roles in e.parts)
            out.append(TensorSliceEntry(f"{name}[{start}:{stop}]", (*e.shape[:-2], size, e.shape[-1]),
                                        e.scheme, parts, role=e.role))
            start = stop
        return tuple(out)

    def stack_experts(self, names: tuple[str, ...]) -> TensorSliceEntry:
        _check(names, "empty expert stack")
        entries = [self[name] for name in names]
        for e in entries:
            if is_moe_router_tensor(e.name, shape=e.shape, role=e.role):
                raise ValueError(f"cannot stack MoE router tensor {e.name!r} as an expert")
        first = entries[0]
        parts = []
        roles = {e.role for e in entries}
        for i, e in enumerate(entries):
            _check(len(e.shape) == 2 and e.shape == first.shape and
                   replace(e.scheme, global_gain=first.scheme.global_gain) == first.scheme,
                   "incompatible expert schemes or shapes")
            parts.append((i, 0, e.shape[0], e.parts[0][3]))
        return TensorSliceEntry("stack(" + ",".join(names) + ")", (len(names), *first.shape),
                                first.scheme, tuple(parts),
                                role=first.role if len(roles) == 1 else None)

    def stream_repack(self, entry: TensorSliceEntry, dst: TargetSlotSpec, arena: StreamingArena,
                      *, allow_requant: bool = False, allow_rounding_widen: bool = True,
                      chunk_rows: int = 128,
                      allow_bf16_router_weights: bool = False) -> RepackRoute:
        _check(type(chunk_rows) is int and chunk_rows > 0, "invalid chunk_rows")
        s, t, name = entry.scheme, dst.scheme, entry.name
        validate_moe_router_storage(name, s, dst, shape=entry.shape, role=entry.role,
                                    parts=entry.parts,
                                    allow_bf16_router_weights=allow_bf16_router_weights)
        route = plan_repack_route(s, dst, allow_requant=allow_requant,
                                  allow_rounding_widen=allow_rounding_widen)
        n, k = entry.shape[-2:]
        experts = len(entry.parts)
        reserved = False
        try:
            for expert, start, stop, roles in entry.parts:
                with _maps() as files:
                    p = _planes(files, roles, expert)
                    direct = route == RepackRoute.IDENTITY and start == 0 and stop == _rows(s, p)
                    sizes = ({role: getattr(p, role).nbytes for role, _ in roles}
                             if direct else _plane_sizes(t, p, n, k, identity=(route == RepackRoute.IDENTITY)))
                    if not reserved:
                        arena.reserve(name, {role: size * experts for role, size in sizes.items()})
                        reserved = True
                        expected = sizes
                    _check(sizes == expected, "incompatible expert storage")
                    if direct:
                        for row in range(start, stop, chunk_rows):
                            _validate_rows(s, p, row, min(stop, row+chunk_rows))
                            if _fmt(s.format) not in _DENSE:
                                for mm in files.values():
                                    madvise_dontneed(mm, 0, len(mm))
                        _copy_planes(arena, name, expert, p, chunk_rows, n, files, roles)
                    else:
                        _write_converted(arena, name, expert, start, n, p, s, t, route, chunk_rows, files)
                    del p
            arena.commit(name)
        except BaseException:
            if reserved:
                arena.abort(name)
            raise
        return route


def read_bundle_header_manifest(path):
    entries, header, _ = _header(Path(path).resolve(), allow_raw=True)
    return _manifest(entries, header, set())
