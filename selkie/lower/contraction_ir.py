"""Immutable contraction descriptions and a schedule-independent FP32 oracle."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from hashlib import sha256
import json
import math
import re

import numpy as np

from ..contracts import OrderPolicy
from ..numeric import bf16_fence_np, swar_e4m3fn_unpack, swar_e4m3fnuz_unpack
from .subgraph_ir import NumericContract


class CodecKind(str, Enum):
    BF16 = "bf16"
    FP16 = "fp16"
    FP8 = "fp8"
    Q4_G64 = "q4_g64"
    AWQ_U4 = "awq_u4"
    NVFP4 = "nvfp4"


class FP8Format(str, Enum):
    E4M3FN = "e4m3fn"
    E4M3FNUZ = "e4m3fnuz"


class EpilogueKind(str, Enum):
    NONE = "none"
    BIAS = "bias"
    RESIDUAL = "residual"
    DUAL_SWIGLU = "dual_swiglu"
    ARGMAX_PARTIAL = "argmax_partial"


class ContractionFamily(str, Enum):
    REG_VEC = "REG_VEC"
    MMA_MFMA = "MMA_MFMA"
    NAX_TCGEN05 = "NAX_TCGEN05"


class CoissueMode(str, Enum):
    NONE = "none"
    SAME_TG_SIMT_EPILOGUE = "same_tg_simt_epilogue"
    SAME_TG_HYBRID = "same_tg_hybrid"


def uses_mpp(target: str) -> bool:
    """Recognize the matrix execution ABI in a target or atom descriptor."""
    return any(tag in target.lower() for tag in ("apple10", "metal4", "mpp"))


_FLOAT = ("f32", "bf16", "f16", "fp16")
_ORDERS = ("linear", "row_major", "awq_interleaved")
_SPLITS = (1, 2, 4, 8)
_STRICT = NumericContract(atol=0.0, rtol=0.0, ulp_limit=0)
REPACK_EXACT_CONTRACT = NumericContract(atol=0.0, rtol=0.0, ulp_limit=0)
_LEAF = 32
_STACK = 10


@dataclass(frozen=True, slots=True)
class _FamilyArithmetic(NumericContract):
    """Non-strict family arithmetic, distinct from the strict FP32 oracle."""

    def __post_init__(self):
        if (any(dtype not in _FLOAT for dtype in
                (self.compute_dtype, self.acc_dtype, self.reduce_dtype))
                or type(self.allow_fast_math) is not bool or type(self.require_strict_order) is not bool):
            raise ValueError("invalid family arithmetic")
        # Keep the same bounds on tolerances as the shared strict contract.
        NumericContract(atol=self.atol, rtol=self.rtol, ulp_limit=self.ulp_limit)


def family_numeric_contract(family: ContractionFamily | str, *, ulp_limit: int = 0,
                            atol: float = 0.0, rtol: float = 0.0, compute_dtype: str = "f32",
                            acc_dtype: str = "f32", reduce_dtype: str = "f32",
                            allow_fast_math: bool = False,
                            require_strict_order: bool = True) -> NumericContract:
    """Declare a family's arithmetic budget under the shared numeric policy."""
    ContractionFamily(family)
    strict = (compute_dtype == acc_dtype == reduce_dtype == "f32"
              and allow_fast_math is False and require_strict_order is True)
    contract = NumericContract if strict else _FamilyArithmetic
    return contract(compute_dtype=compute_dtype, acc_dtype=acc_dtype,
                    reduce_dtype=reduce_dtype, allow_fast_math=allow_fast_math,
                    require_strict_order=require_strict_order,
                    atol=atol, rtol=rtol, ulp_limit=ulp_limit)


def is_repack_exact(contract: NumericContract) -> bool:
    return contract == REPACK_EXACT_CONTRACT


def _positive(**fields):
    for name, value in fields.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class CodecPackLayout:
    """Packing along K. FP8 format describes payloads for FP8 and scales for NVFP4."""

    codec: CodecKind
    pack_bits: int = 8
    order: str = "linear"
    group_size: int | None = None
    fp8_format: FP8Format | None = None
    scale_dtype: str | None = None
    zero_mode: str | None = None
    tensor_scale_dtype: str | None = None
    nibble_order: str = "low_first"

    def __post_init__(self):
        codec = CodecKind(self.codec)
        object.__setattr__(self, "codec", codec)
        _positive(pack_bits=self.pack_bits)
        if self.pack_bits not in (8, 32) or self.nibble_order != "low_first":
            raise ValueError("expected low_first packing in 8 or 32 bits")
        if self.order not in _ORDERS or (self.order == "awq_interleaved" and
                                         (codec != CodecKind.AWQ_U4 or self.pack_bits != 32)):
            raise ValueError("invalid packing order for codec and word size")

        if codec in (CodecKind.FP8, CodecKind.NVFP4):
            fmt = FP8Format.E4M3FN if self.fp8_format is None else FP8Format(self.fp8_format)
            object.__setattr__(self, "fp8_format", fmt)
        elif self.fp8_format is not None:
            raise ValueError("fp8_format requires fp8 or nvfp4")

        group = {CodecKind.Q4_G64: 64, CodecKind.AWQ_U4: 64,
                 CodecKind.NVFP4: 16, CodecKind.FP8: 32}.get(codec, 1)
        if self.group_size is None:
            object.__setattr__(self, "group_size", group)
        _positive(group_size=self.group_size)
        if codec in (CodecKind.Q4_G64, CodecKind.NVFP4) and self.group_size != group:
            raise ValueError(f"{codec.value} requires group_size={group}")

        scale = zero = tensor = None
        if codec == CodecKind.NVFP4:
            scale, tensor = self.fp8_format.value, "f32"
        elif codec == CodecKind.FP8:
            scale = "e8m0" if self.scale_dtype == "e8m0" else "f32"
        elif codec in (CodecKind.Q4_G64, CodecKind.AWQ_U4):
            scale = self.scale_dtype if self.scale_dtype in ("f16", "bf16") else "f32"
            zero = "offset" if codec == CodecKind.Q4_G64 else "zero_point"
            if codec == CodecKind.Q4_G64 and self.zero_mode == "scale_only":
                zero = "scale_only"
        for key, expected in (("scale_dtype", scale), ("zero_mode", zero),
                              ("tensor_scale_dtype", tensor)):
            if getattr(self, key) is None:
                object.__setattr__(self, key, expected)
            elif getattr(self, key) != expected:
                raise ValueError(f"incompatible {key} for {codec.value}")


@dataclass(frozen=True, slots=True)
class EpilogueSpec:
    kind: EpilogueKind = EpilogueKind.NONE
    out_dtype: str = "bf16"
    stage: str = "final"
    argmax_tile_n: int = 32
    bias_name: str = ""
    residual_name: str = ""

    def __post_init__(self):
        object.__setattr__(self, "kind", EpilogueKind(self.kind))
        if self.out_dtype not in _FLOAT or self.stage not in ("final", "stage1"):
            raise ValueError("invalid epilogue out_dtype or stage")
        if type(self.argmax_tile_n) is not int or self.argmax_tile_n != 32:
            raise ValueError("argmax_tile_n must be 32")
        if not isinstance(self.bias_name, str) or not isinstance(self.residual_name, str):
            raise ValueError("epilogue names must be strings")


@dataclass(frozen=True, slots=True)
class ContractionSchedule:
    family: ContractionFamily
    bm: int
    bn: int
    bk: int
    split_k: int
    waves_tg: int
    stage_b: str = "reg"
    dequant_site: str = "reg"
    transpose_mn: bool = False
    hoist_zero_point: bool = False
    hoist_bias: float = 0.0
    hoist_scope: str = "group"
    cache_policy: str = "default"
    coissue_mode: CoissueMode = CoissueMode.NONE
    prologue_ops: tuple[str, ...] = ()
    epilogue_ops: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "family", ContractionFamily(self.family))
        _positive(bm=self.bm, bn=self.bn, bk=self.bk, split_k=self.split_k, waves_tg=self.waves_tg)
        if self.bm & (self.bm - 1):
            raise ValueError("invalid bm")
        if self.bn & (self.bn - 1) and self.bn % 8:
            raise ValueError("bn must be a power of two or a multiple of 8")
        if self.bk % _LEAF:
            raise ValueError("bk must be a multiple of 32")
        if self.split_k not in _SPLITS:
            raise ValueError("split_k must be 1, 2, 4 or 8")
        if type(self.transpose_mn) is not bool or type(self.hoist_zero_point) is not bool:
            raise ValueError("transpose_mn and hoist_zero_point must be booleans")
        if (type(self.hoist_bias) not in (int, float) or not math.isfinite(self.hoist_bias)
                or self.hoist_bias < 0 or self.hoist_scope not in ("none", "group")):
            raise ValueError("invalid hoist_bias or hoist_scope")
        if self.cache_policy not in ("default", "cs_nc") or not isinstance(self.coissue_mode, CoissueMode):
            raise ValueError("invalid cache_policy or coissue_mode")
        for ops in (self.prologue_ops, self.epilogue_ops):
            if type(ops) is not tuple or any(type(op) is not str or not op.strip() for op in ops):
                raise ValueError("expected a tuple of nonempty operation names")

    @classmethod
    def from_dict(cls, data: dict) -> ContractionSchedule:
        """Restore enum and tuple types lost in a JSON round trip."""
        data = data.copy()
        for key in ("prologue_ops", "epilogue_ops"):
            if isinstance(data.get(key), list):
                data[key] = tuple(data[key])
        if "coissue_mode" in data:
            data["coissue_mode"] = CoissueMode(data["coissue_mode"])
        return cls(**data)

    @property
    def physical_mn(self) -> tuple[int, int]:
        return (self.bn, self.bm) if self.transpose_mn else (self.bm, self.bn)

    @property
    def requires_matrix_features(self) -> bool:
        return (self.transpose_mn or self.hoist_zero_point or self.coissue_mode != CoissueMode.NONE
                or bool(self.prologue_ops or self.epilogue_ops))

    @property
    def dispatch_family(self) -> ContractionFamily:
        return self.family

    @property
    def dispatch_rejection(self) -> str:
        if self.family == ContractionFamily.REG_VEC and self.bm > 8:
            return "REG_VEC requires bm <= 8. Select a matrix family for contraction_dispatch"
        return ""


@dataclass(frozen=True, slots=True)
class ContractionSpec:
    """A strict FP32 contraction. Disabling the firewall permits tolerance budgets."""

    m: int
    n: int
    k: int
    rhs_layout: CodecPackLayout
    lhs_dtype: str = "bf16"
    rhs_up_layout: CodecPackLayout | None = None
    out_aux_dtype: str | None = None
    epilogue: EpilogueSpec = field(default_factory=EpilogueSpec)
    leaf_k: int = _LEAF
    numeric: NumericContract = _STRICT
    approx_firewall: bool = True
    prologue_digest: str = ""
    epilogue_digest: str = ""

    def __post_init__(self):
        _positive(m=self.m, n=self.n, k=self.k, leaf_k=self.leaf_k)
        if self.leaf_k != _LEAF or self.k > _LEAF * (1 << _STACK):
            raise ValueError("expected leaf_k=32 and at most 1024 leaves")
        if self.lhs_dtype not in _FLOAT or not isinstance(self.rhs_layout, CodecPackLayout):
            raise ValueError("invalid lhs_dtype or rhs_layout")
        if not isinstance(self.epilogue, EpilogueSpec):
            raise ValueError("invalid epilogue")
        if self.epilogue.kind == EpilogueKind.DUAL_SWIGLU:
            if not isinstance(self.rhs_up_layout, CodecPackLayout):
                raise ValueError("dual_swiglu requires rhs_up_layout")
        elif self.rhs_up_layout is not None:
            raise ValueError("rhs_up_layout only applies to dual_swiglu")
        argmax = self.epilogue.kind == EpilogueKind.ARGMAX_PARTIAL
        if self.out_aux_dtype != ("i32" if argmax else None):
            raise ValueError("out_aux_dtype must be i32 for argmax_partial and absent otherwise")
        if type(self.approx_firewall) is not bool or not isinstance(self.numeric, NumericContract):
            raise ValueError("invalid approx_firewall or numeric contract")
        if self.approx_firewall and self.numeric != _STRICT:
            raise ValueError("strict FP32 and zero tolerances required by approx_firewall")
        for digest in (self.prologue_digest, self.epilogue_digest):
            if not isinstance(digest, str) or (digest and not re.fullmatch(r"[0-9a-fA-F]{64}", digest)):
                raise ValueError("invalid functor digest")

    def __getattribute__(self, name):
        # fields(ContractionSpec) includes all 13 fields. Like BoundedConditional,
        # fields(spec) omits empty functor digests to preserve legacy CoreIR asdict.
        value = object.__getattribute__(self, name)
        if name == "__dataclass_fields__":
            return {k: v for k, v in value.items()
                    if k not in ("prologue_digest", "epilogue_digest") or getattr(self, k)}
        return value

    def __getstate__(self):
        # Slot order must survive copies even when only the epilogue is present.
        return [getattr(self, k) for k in type(self).__dataclass_fields__]

    def __setstate__(self, state):
        self.__init__(*state)  # Older serialized specs end at approx_firewall.

    def validate_schedule(self, schedule: ContractionSchedule, *, order: OrderPolicy | None = None,
                          arch: str | None = None, atom_mnk: tuple[int, int, int] | None = None,
                          functor_verified: bool = False) -> None:
        if (self.prologue_digest or self.epilogue_digest) and not functor_verified:
            raise ValueError("unregistered_functor")
        self._validate_arithmetic(schedule, order, arch, atom_mnk)
        if schedule.dispatch_rejection:
            raise ValueError(schedule.dispatch_rejection)

    def _validate_arithmetic(self, schedule, order=None, arch=None, atom_mnk=None):
        """The CPU oracle supports arbitrary row tiles independently of the emitter ABI."""
        if not isinstance(schedule, ContractionSchedule):
            raise ValueError("expected a ContractionSchedule")
        if order is not None and not isinstance(order, OrderPolicy):
            raise ValueError("invalid order policy")
        vector = schedule.family == ContractionFamily.REG_VEC
        if vector and schedule.requires_matrix_features:
            raise ValueError("REG_VEC does not support matrix transformations")
        pm, pn = schedule.physical_mn
        if atom_mnk is not None:
            am, an, ak = atom_mnk
            _positive(am=am, an=an, ak=ak)
            if pm % am or pn % an or schedule.bk % ak:
                raise ValueError("physical tile is not atom aligned")
        if not vector and uses_mpp(arch or "") and pm % 16 and pn % 16:
            raise ValueError("MPP requires a multiple of 16 on at least one axis")
        for layout in (self.rhs_layout, self.rhs_up_layout):
            if layout is None:
                continue
            if schedule.transpose_mn:
                lhs = "fp16" if self.lhs_dtype == "f16" else self.lhs_dtype
                if layout.codec in (CodecKind.AWQ_U4, CodecKind.Q4_G64):
                    symmetric = lhs in ("fp16", "bf16") or lhs == layout.scale_dtype
                else:
                    symmetric = lhs == layout.codec.value
                if not symmetric:
                    raise ValueError("transpose_mn requires symmetric unpacked operands")
            if schedule.hoist_zero_point:
                self._validate_hoist(schedule, order, layout)
        if self.epilogue.kind == EpilogueKind.ARGMAX_PARTIAL:
            if schedule.split_k > 1 and self.epilogue.stage != "stage1":
                raise ValueError("argmax_partial with split_k > 1 requires stage1")
            if schedule.bn % self.epilogue.argmax_tile_n:
                raise ValueError("argmax_partial requires bn aligned to 32")

    def _validate_hoist(self, schedule, order, layout):
        if self.approx_firewall or order is OrderPolicy.EXACT:
            raise ValueError("zero-point hoisting requires approximate arithmetic")
        if self.numeric.acc_dtype != "f32" or self.numeric.reduce_dtype != "f32":
            raise ValueError("zero-point hoisting requires FP32 accumulation and reduction")
        if schedule.hoist_scope != "group" or self.epilogue.kind == EpilogueKind.ARGMAX_PARTIAL:
            raise ValueError("hoisting requires group scope and a non-argmax epilogue")
        group = layout.group_size
        if layout.codec != CodecKind.AWQ_U4 or not group or self.k % group:
            raise ValueError("hoisting requires whole AWQ groups")
        bias = schedule.hoist_bias
        if not (bias == 0 or (bias == 128 and self.lhs_dtype == "bf16")
                or (bias == 1024 and self.lhs_dtype in ("fp16", "f16"))):
            raise ValueError("invalid hoist_bias for operand dtype")
        error = (bias + 15) * (6 + group / 16) * 2**-24 * math.sqrt(group)
        if error > self.numeric.rtol:
            raise ValueError("hoisting error exceeds numeric.rtol")

    def digest(self) -> str:
        payload = asdict(self)
        data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return sha256(data.encode()).hexdigest()

    def split_partition(self, schedule: ContractionSchedule) -> tuple[int, int]:
        """Active splits and leaves per split in the zero-padded reduction tree."""
        leaves = (self.k + self.leaf_k - 1) // self.leaf_k
        padded = 1 << (leaves - 1).bit_length()
        active = min(schedule.split_k, padded)
        return active, padded // active

    def workspace_bytes(self, schedule: ContractionSchedule) -> int:
        if schedule.split_k == 1:
            return 0
        active, _ = self.split_partition(schedule)
        return active * self.m * self.n * (8 if self.rhs_up_layout else 4)


def decode_e4m3(codes, fmt=FP8Format.E4M3FN) -> np.ndarray:
    """Decode OCP bias-7 or unsigned-zero bias-8 bytes explicitly."""
    if FP8Format(fmt) == FP8Format.E4M3FN:
        return swar_e4m3fn_unpack(codes)
    return swar_e4m3fnuz_unpack(codes)


def decode_e2m1(codes) -> np.ndarray:
    q = np.asarray(codes, np.uint8)
    mag = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)[q & 7]
    return np.where(q & 8, -mag, mag)


def _trim(data, k):
    if k is None:
        return data
    _positive(k=k)
    if k > data.shape[-1]:
        raise ValueError("k exceeds available codes")
    return data[..., :k]


def unpack_nibbles_low_first(packed: np.ndarray, k: int | None = None, *,
                             order: str = "linear") -> np.ndarray:
    """Unpack the last axis. Interleaved words store even positions before odd ones."""
    data = np.asarray(packed)
    if data.ndim == 0 or data.dtype not in (np.uint8, np.uint32) or order not in _ORDERS:
        raise ValueError("expected uint8 or uint32 words and a valid order")
    shifts = np.arange(0, data.itemsize * 8, 4, dtype=data.dtype)
    if order == "awq_interleaved":
        if data.dtype != np.uint32:
            raise ValueError("awq_interleaved requires uint32 words")
        shifts = shifts[[0, 4, 1, 5, 2, 6, 3, 7]]
    q = ((data[..., None] >> shifts) & 15).astype(np.uint8)
    return _trim(q.reshape(*data.shape[:-1], -1), k)


def _decode_metadata(values, meta_dtype):
    """Raw uint16 defaults to BF16 even under the historical FP32 contract."""
    if meta_dtype not in ("bf16", "f16", "f32", None):
        raise ValueError("unknown metadata dtype")
    data = np.asarray(values)
    if data.dtype == np.uint16:
        if meta_dtype == "f16":
            return data.view(np.float16).astype(np.float32)
        return (data.astype(np.uint32) << np.uint32(16)).view(np.float32)
    if meta_dtype == "f16" and data.dtype != np.float16:
        raise ValueError("f16 metadata requires float16 or raw uint16")
    if meta_dtype == "bf16" and data.dtype == np.float16:
        raise ValueError("bf16 metadata cannot be float16")
    return np.asarray(data, np.float32)


def _groups(values, shape, size, meta_dtype=None):
    """Broadcast scalar or per-group metadata, including a short last group."""
    count = (shape[-1] + size - 1) // size
    groups = np.broadcast_to(_decode_metadata(values, meta_dtype), (*shape[:-1], count))
    return groups.repeat(size, axis=-1)[..., :shape[-1]]


def _integers(values, high, name):
    a = np.asarray(values)
    if a.dtype.kind not in "iu" or np.any(a < 0) or np.any(a > high):
        raise ValueError(f"{name} must be integers in [0, {high}]")
    return a.astype(np.uint8, copy=False)


def decode_weights(layout: CodecPackLayout, codes, scales=None, zeros=None, tensor_scale=None,
                   *, k: int | None = None, meta_dtype: str | None = None) -> np.ndarray:
    """Decode rows to FP32. Group metadata runs along K. Tensor gain defaults to one."""
    data = np.asarray(codes)
    codec = layout.codec
    if zeros is not None and layout.zero_mode is None:
        raise ValueError("unexpected zeros")
    if tensor_scale is not None and layout.tensor_scale_dtype is None:
        raise ValueError("unexpected tensor_scale")
    if scales is not None and layout.scale_dtype is None:
        raise ValueError("unexpected scales")
    if codec == CodecKind.BF16:
        return (_trim(data, k).astype(np.uint32) << np.uint32(16)).view(np.float32)
    if codec == CodecKind.FP16:
        half = data.view(np.float16) if data.dtype == np.uint16 else data
        return _trim(half, k).astype(np.float32)
    if codec == CodecKind.FP8:
        weights = decode_e4m3(_trim(data, k), layout.fp8_format)
        if scales is None:
            return weights
        if layout.scale_dtype == "e8m0":
            exponents = _integers(scales, 254, "e8m0 scales").astype(np.int32) - 127
            scales = np.ldexp(np.float32(1), exponents)
        return weights * _groups(scales, weights.shape, layout.group_size)

    if data.itemsize * 8 != layout.pack_bits:
        raise ValueError("packed word width does not match pack_bits")
    q = unpack_nibbles_low_first(data, k, order=layout.order)
    if scales is None:
        raise ValueError("packed weights require scales")
    if codec == CodecKind.NVFP4:
        s = _integers(scales, 255, "nvfp4 scales")
        invalid = s >= 127 if layout.fp8_format == FP8Format.E4M3FN else s >= 128
        if np.any(invalid):
            raise ValueError("invalid nvfp4 scale byte")
        gain = np.asarray(1 if tensor_scale is None else tensor_scale, np.float32)
        if gain.ndim or not np.isfinite(gain) or gain <= 0:
            raise ValueError("tensor_scale must be a positive finite scalar")
        scaled = decode_e4m3(s, layout.fp8_format) * gain
        return decode_e2m1(q) * _groups(scaled, q.shape, layout.group_size)
    if meta_dtype is None:
        meta_dtype = layout.scale_dtype
    scale = _groups(scales, q.shape, layout.group_size, meta_dtype)
    if layout.zero_mode == "scale_only":
        if zeros is not None:
            raise ValueError("unexpected bias for scale_only")
        return q.astype(np.float32) * scale
    if zeros is None:
        raise ValueError("affine weights require zeros")
    if codec == CodecKind.Q4_G64:
        return q.astype(np.float32) * scale + _groups(zeros, q.shape, layout.group_size, meta_dtype)
    zero = _integers(zeros, 15, "awq zeros")
    return (q.astype(np.float32) - _groups(zero, q.shape, layout.group_size)) * scale


def ctz_tree_reduce_leaves(leaves: np.ndarray, *, max_stack: int = _STACK) -> np.ndarray:
    """Sum axis zero in a perfect left-to-right FP32 tree with positive zero padding."""
    _positive(max_stack=max_stack)
    leaves = np.asarray(leaves, np.float32)
    if not leaves.ndim or not len(leaves):
        raise ValueError("expected at least one leaf")
    depth = (len(leaves) - 1).bit_length()
    if depth > max_stack:
        raise ValueError("leaf count exceeds stack capacity")
    padded = 1 << depth
    zero = np.zeros(leaves.shape[1:], np.float32)
    st = [zero] * max_stack
    for idx in range(padded):
        acc = leaves[idx] if idx < len(leaves) else zero
        bit = 0
        # The trailing ones of idx are the trailing zeros of idx + 1.
        while (idx >> bit) & 1:
            acc = st[bit] + acc
            bit += 1
        if idx == padded - 1:
            # At full capacity the root lives in the accumulator, outside st.
            return acc
        st[bit] = acc


def _merge_splits(leaves, split_k):
    if split_k == 1:
        return ctz_tree_reduce_leaves(leaves)
    padded = 1 << (len(leaves) - 1).bit_length()
    # Idle splits beyond the root have no nodes. Skip their +0 additions to
    # preserve even an all-negative-zero root for very short K.
    active = min(split_k, padded)
    chunk = padded // active
    if padded > len(leaves):
        full = np.zeros((padded, *leaves.shape[1:]), np.float32)
        full[:len(leaves)] = leaves
        leaves = full
    partial = [ctz_tree_reduce_leaves(leaves[i:i + chunk]) for i in range(0, padded, chunk)]
    return ctz_tree_reduce_leaves(np.stack(partial))


def _leaf_sums(x, w):
    # K first keeps each vectorized operation contiguous across output cells.
    p = np.ascontiguousarray(x.T)[:, :, None] * np.ascontiguousarray(w.T)[:, None, :]
    tail = -len(p) % _LEAF
    if tail:
        p = np.pad(p, ((0, tail), (0, 0), (0, 0)))
    pairs = p[::2] + p[1::2]
    quads = pairs[::2] + pairs[1::2]
    lanes = quads.reshape(-1, 8, *p.shape[1:])
    # Lane zero of the width-eight XOR butterfly, in mask order 4, 2, 1.
    for stride in (4, 2, 1):
        lanes = lanes[:, :stride] + lanes[:, stride:]
    return lanes[:, 0]


def _contract(x, w, schedule):
    m, k = x.shape
    n = len(w)
    out = np.empty((m, n), np.float32)
    # Batch whole tiles up to about 1M products. Clipped slices predicate both
    # axes of the last tile without accessing invalid input or output rows.
    cells = (1 << 20) // k
    cols = min(n, max(1, cells // (schedule.bm * schedule.bn)) * schedule.bn)
    rows = max(1, cells // (schedule.bm * cols)) * schedule.bm
    for i in range(0, m, rows):
        for j in range(0, n, cols):
            leaves = _leaf_sums(x[i:i + rows], w[j:j + cols])
            out[i:i + rows, j:j + cols] = _merge_splits(leaves, schedule.split_k)
    return out


def reference_contract_naive(x, w, *, split_k=1) -> np.ndarray:
    """Diagnostic linear folds within and across evenly divided, unpadded splits."""
    x, w = np.asarray(x, np.float32), np.asarray(w, np.float32)
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1] or not x.shape[1]:
        raise ValueError("expected [M,K] and [N,K] operands")
    if type(split_k) is not int or split_k not in _SPLITS:
        raise ValueError("invalid split_k")
    y = np.zeros((len(x), len(w)), np.float32)
    for indices in np.array_split(np.arange(x.shape[1]), split_k):
        if len(indices):
            part = slice(indices[0], indices[-1] + 1)
            p = x[:, None, part] * w[None, :, part]
            y += np.add.accumulate(p, axis=-1)[..., -1]
    return y


def _operand(name, value, shape):
    if value is None or np.shape(value) != shape:
        raise ValueError(f"{name} must have shape {shape}")
    return np.asarray(value, np.float32)


def reference_contract(spec: ContractionSpec, x, w, *, schedule: ContractionSchedule,
                       w_up=None, bias=None, residual=None) -> tuple[np.ndarray, np.ndarray | None]:
    """Contract decoded [M,K] inputs and [N,K] weights, returning uncast FP32.

    Inputs already reflect any storage rounding. Apply cast_output separately
    for the output fence. All epilogues run once after the split merge, including
    stage1 argmax, which returns FP32 maxima and global int32 indices per tile.
    """
    if spec.prologue_digest or spec.epilogue_digest:
        raise ValueError("unsupported_functor_reference")
    spec._validate_arithmetic(schedule)
    x = _operand("x", x, (spec.m, spec.k))
    w = _operand("w", w, (spec.n, spec.k))
    y = _contract(x, w, schedule)
    kind = spec.epilogue.kind
    if kind == EpilogueKind.BIAS:
        y += _operand("bias", bias, (spec.n,))
    elif kind == EpilogueKind.RESIDUAL:
        y += _operand("residual", residual, y.shape)
    elif kind == EpilogueKind.DUAL_SWIGLU:
        up = _contract(x, _operand("w_up", w_up, w.shape), schedule)
        e = np.exp(-np.abs(y))
        one = np.float32(1)
        prob = np.where(y >= 0, one, e) / (one + e)
        y = (y * prob) * up
    elif kind == EpilogueKind.ARGMAX_PARTIAL:
        width = spec.epilogue.argmax_tile_n
        if spec.n % width:
            y = np.pad(y, ((0, 0), (0, -spec.n % width)), constant_values=-np.inf)
        tiles = y.reshape(spec.m, -1, width)
        idx = tiles.argmax(axis=-1)
        values = np.take_along_axis(tiles, idx[..., None], axis=-1)[..., 0]
        idx += np.arange(tiles.shape[1]) * width
        return values, idx.astype(np.int32)
    return y, None


def cast_output(y, out_dtype: str) -> np.ndarray:
    """Apply the requested round-to-nearest-even storage fence, widening back to FP32."""
    y = np.asarray(y, np.float32)
    if out_dtype == "bf16":
        return bf16_fence_np(y)
    if out_dtype in ("fp16", "f16"):
        return y.astype(np.float16).astype(np.float32)
    if out_dtype == "f32":
        return y
    raise ValueError("invalid out_dtype")


def bitwise_equal_f32(a, b) -> bool:
    """Compare shapes and all FP32 bits, including signs of zero and NaN payloads."""
    return np.array_equal(np.asarray(a, np.float32).view(np.uint32),
                          np.asarray(b, np.float32).view(np.uint32))


def ordered_f32_ulp_diff(a, b) -> int:
    """Maximum FP32 ULP distance with a shared origin for both signed zeros."""
    def ordered(x):
        bits = np.asarray(x, np.float32).view(np.uint32).astype(np.int64)
        return np.where(bits >> 31, (1 << 31) - bits, bits)

    if np.shape(a) != np.shape(b):
        raise ValueError("ULP comparison requires equal shapes")
    return int(np.max(np.abs(ordered(a) - ordered(b)), initial=0))
