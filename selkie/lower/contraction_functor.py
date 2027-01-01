"""Frozen register-tile functors. Operand distances count back from the previous node."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from hashlib import sha256
import json
from math import isfinite
import re


__all__ = (
    "TileCoord", "FunctorOpKind", "PrologueSlot", "EpilogueSlot", "MainloopSkeleton",
    "ScatterMode", "FunctorParams", "FunctorNode", "PrologueDAG", "EpilogueDAG",
    "functor_digest", "encode_fused_slot", "decode_fused_slot", "resolve_slot_skeleton",
    "VALID_QUANT_GROUPS", "check_quant_legality", "check_mpp_execution_scope",
    "check_scatter_legality", "scatter_traffic_bytes", "classify_prologue_strategy",
)


class TileCoord(str, Enum):
    MK = "MK"
    M = "M"
    K = "K"
    MN = "MN"
    N = "N"
    TN = "TN"


class FunctorOpKind(str, Enum):
    INPUT = "INPUT"
    FULL_K_REDUCE = "FULL_K_REDUCE"
    SCALE_AFFINE = "SCALE_AFFINE"
    DUAL_SWIGLU = "DUAL_SWIGLU"
    LINEAR_COMB = "LINEAR_COMB"
    QUANT_INT8_TILE = "QUANT_INT8_TILE"
    SCATTER_ADD = "SCATTER_ADD"


class PrologueSlot(str, Enum):
    Identity = "Identity"
    ScaleAffineReg = "ScaleAffineReg"


class EpilogueSlot(str, Enum):
    LinearComb = "LinearComb"
    WarpQuant = "WarpQuant"
    WeightedScatter = "WeightedScatter"
    PartialF32Store = "PartialF32Store"


class MainloopSkeleton(str, Enum):
    SingleAcc_Unsplit = "SingleAcc_Unsplit"
    DualAcc_PairedRHS = "DualAcc_PairedRHS"
    SplitK_Stage1 = "SplitK_Stage1"
    AsyncCoissue = "AsyncCoissue"


class ScatterMode(str, Enum):
    ATOMIC_BF162 = "atomic_bf162"
    ATOMIC_F32_TWOPASS = "atomic_f32_twopass"
    EXCLUSIVE_GATHER = "exclusive_gather"


VALID_QUANT_GROUPS: tuple[int, ...] = (8, 16, 32, 64, 128)
_Op = FunctorOpKind
_SLOTS = {slot.value for slot in (*PrologueSlot, *EpilogueSlot)}


def _require(ok):
    if not ok:
        raise ValueError("bad_functor")


def _enum(cls, value):
    _require(isinstance(value, str))
    try:
        return cls(value)
    except ValueError:
        raise ValueError("bad_functor") from None


@dataclass(frozen=True, slots=True)
class FunctorParams:
    """Runtime operands, deliberately outside the structural DAG identity."""
    ptr_aux0: int = 0
    ptr_aux1: int = 0
    ptr_idx: int = 0
    alpha: float = 1.0
    eps: float = 0.0

    def __post_init__(self):
        for ptr in (self.ptr_aux0, self.ptr_aux1, self.ptr_idx):
            _require(type(ptr) is int and ptr >= 0)
        for value in (self.alpha, self.eps):
            _require(type(value) is int or (type(value) is float and isfinite(value)))


@dataclass(frozen=True, slots=True)
class FunctorNode:
    op: FunctorOpKind
    args: tuple[int, ...]
    coord: TileCoord
    dtype: str
    role: str = ""
    fence: str = ""
    act: str = ""
    group_size: int = 0
    pre_quant_fence: bool = True
    scatter_mode: ScatterMode | None = None
    top_k: int = 0

    def __post_init__(self):
        object.__setattr__(self, "op", _enum(FunctorOpKind, self.op))
        object.__setattr__(self, "coord", _enum(TileCoord, self.coord))
        if self.scatter_mode is not None:
            object.__setattr__(self, "scatter_mode", _enum(ScatterMode, self.scatter_mode))
        _require(type(self.args) is tuple and all(type(d) is int and d >= 0 for d in self.args))
        _require(all(isinstance(v, str) for v in (self.dtype, self.role, self.fence, self.act)))
        _require(self.dtype.strip() and type(self.group_size) is int and type(self.top_k) is int
                 and type(self.pre_quant_fence) is bool)


_FLOAT_DTYPES = frozenset(("f32", "fp32", "bf16", "f16", "fp16"))
_QUANT_DTYPES = frozenset(("i8", "int8", "fp8", "e4m3fn", "e4m3fnuz"))
_INPUT_DTYPES = _FLOAT_DTYPES | _QUANT_DTYPES | {"i32"}

# Each signature lists the phase, return coordinate and legal operand coordinates.
_SIGNATURES = {
    _Op.FULL_K_REDUCE: ("P", "M", (("MK",),)),
    _Op.SCALE_AFFINE: ("P", "MK", (("MK", "M", "K"),)),
    _Op.DUAL_SWIGLU: ("E", "MN", (("MN", "MN"),)),
    _Op.LINEAR_COMB: ("E", "MN", (("MN",), ("MN", "N"), ("MN", "MN"), ("MN", "N", "MN"))),
    _Op.QUANT_INT8_TILE: ("E", "MN", (("MN",),)),
    _Op.SCATTER_ADD: ("E", "TN", (("MN", "M", "M"),)),
}


def _validate(nodes, phase):
    _require(type(nodes) is tuple and nodes and all(isinstance(n, FunctorNode) for n in nodes))
    # With strictly backward edges, use by any later node suffices for reachability.
    used = set()
    for i, node in enumerate(nodes):
        op = node.op
        _require(all(d < i for d in node.args))
        indices = tuple(i - 1 - d for d in node.args)
        used.update(indices)
        args = tuple(nodes[j] for j in indices)
        _require(op == _Op.QUANT_INT8_TILE or (node.group_size == 0 and node.pre_quant_fence))
        _require(op == _Op.SCATTER_ADD or (node.scatter_mode is None and node.top_k == 0))
        _require(not node.act or op == _Op.LINEAR_COMB)
        _require(not node.fence or op in (_Op.SCALE_AFFINE, _Op.LINEAR_COMB,
                                          _Op.QUANT_INT8_TILE, _Op.DUAL_SWIGLU))
        if op == _Op.INPUT:
            _require(not args and node.dtype in _INPUT_DTYPES
                     and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", node.role))
            continue
        _require(node.role == ("lhs" if op == _Op.SCALE_AFFINE else ""))
        expected_phase, coord, signatures = _SIGNATURES[op]
        _require(phase == expected_phase and node.coord == coord
                 and tuple(a.coord for a in args) in signatures)
        operands = args[:2] if op == _Op.SCATTER_ADD else args
        _require(all(a.dtype in _FLOAT_DTYPES for a in operands))
        if op == _Op.QUANT_INT8_TILE:
            _require(node.group_size in VALID_QUANT_GROUPS and node.dtype in _QUANT_DTYPES)
        else:
            _require(node.dtype in ("f32", "fp32"))
        if op == _Op.SCATTER_ADD:
            _require(args[2].dtype == "i32" and node.scatter_mode is not None and node.top_k >= 1)
    _require(len(used) == len(nodes) - 1)


def _digest(dag, phase):
    data = json.dumps([1, phase, asdict(dag)], sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class PrologueDAG:
    nodes: tuple[FunctorNode, ...]

    def __post_init__(self):
        _validate(self.nodes, "P")

    def digest(self) -> str:
        return _digest(self, "P")


@dataclass(frozen=True, slots=True)
class EpilogueDAG:
    nodes: tuple[FunctorNode, ...]

    def __post_init__(self):
        _validate(self.nodes, "E")

    def digest(self) -> str:
        return _digest(self, "E")


def functor_digest(dag: PrologueDAG | EpilogueDAG | None) -> str:
    return "" if dag is None else dag.digest()


def _slot_fields(skeleton, slot, node_index, phase_digest):
    skeleton = _enum(MainloopSkeleton, skeleton)
    _require(isinstance(slot, str) and slot in _SLOTS)
    _require(type(node_index) is int and node_index >= 0)
    _require(isinstance(phase_digest, str) and re.fullmatch(r"[0-9a-fA-F]{64}", phase_digest))
    return skeleton.value, slot, node_index, phase_digest


def encode_fused_slot(skeleton: MainloopSkeleton | str, slot: PrologueSlot | EpilogueSlot | str,
                      node_index: int, phase_digest: str) -> str:
    fields = _slot_fields(skeleton, slot, node_index, phase_digest)
    return json.dumps([1, *fields], separators=(",", ":"), allow_nan=False)


def decode_fused_slot(entry: str) -> tuple[str, str, int, str]:
    _require(isinstance(entry, str))
    try:
        fields = json.loads(entry)
    except (ValueError, RecursionError):
        raise ValueError("bad_functor") from None
    _require(type(fields) is list and len(fields) == 5 and type(fields[0]) is int and fields[0] == 1)
    return _slot_fields(*fields[1:])


def resolve_slot_skeleton(skeleton: MainloopSkeleton | str, *, split_k=1, dual=False
                          ) -> tuple[MainloopSkeleton, EpilogueSlot | None]:
    """Return the mainloop and any forced store. Paired RHS collapses to one
    accumulator in the mainloop before LinearComb or WarpQuant sees its input.
    """
    skeleton = _enum(MainloopSkeleton, skeleton)
    _require(type(split_k) is int and split_k >= 1 and type(dual) is bool)
    if split_k > 1 or skeleton == MainloopSkeleton.SplitK_Stage1:
        return MainloopSkeleton.SplitK_Stage1, EpilogueSlot.PartialF32Store
    if dual:
        skeleton = MainloopSkeleton.DualAcc_PairedRHS
    return skeleton, None


def check_quant_legality(group_size: int, *, bn: int, n: int, codec_group_size: int | None = None,
                         warps_m: int = 4, warps_n: int = 1, pre_quant_fence: bool = True,
                         loose: bool = False) -> str | None:
    if not loose and not pre_quant_fence:
        return "numeric_fence"
    if (type(group_size) is not int or group_size not in VALID_QUANT_GROUPS
            or (codec_group_size is not None and group_size != codec_group_size)
            or bn <= 0 or n <= 0 or bn % group_size or n % group_size):
        return "quant_group"
    # Each aligned group must stay inside the row quad (XOR masks 1 and 2).
    if (type(warps_m) is not int or type(warps_n) is not int or warps_m < 1 or warps_n < 1
            or bn % warps_n or (bn // warps_n) % group_size):
        return "warp_split"
    return None


def check_mpp_execution_scope(arch: str, execution_scope: str, pm: int, pn: int, *,
                              is_matrix: bool = True) -> str | None:
    if any(tag in arch.lower() for tag in ("apple10", "metal4", "mpp")):
        if execution_scope not in ("uniform", "execution_simdgroup") or (is_matrix and pm % 16 and pn % 16):
            return "mpp_execution_scope"
    return None


def check_scatter_legality(mode: ScatterMode | str, *, target_arch: str, is_tpu: bool = False,
                           loose: bool = False, t: int, n: int, b_atomic: int, l2_bytes: int,
                           top_k: int, fixed_rank: bool = True) -> str | None:
    if mode == ScatterMode.EXCLUSIVE_GATHER:
        return None if fixed_rank else "scatter"
    arch = target_arch.lower().replace("_", "")
    if (not loose or is_tpu or any(tag in arch for tag in ("apple", "metal", "tpu"))
            or l2_bytes <= 0 or t * n * b_atomic > .65 * l2_bytes):
        return "scatter"
    if mode == ScatterMode.ATOMIC_BF162 and n % 2 == 0 and arch in ("sm90", "sm90a", "sm103", "sm103a", "gfx942"):
        return None
    if mode == ScatterMode.ATOMIC_F32_TWOPASS and top_k >= 4:
        return None
    return "scatter"


def scatter_traffic_bytes(mode: ScatterMode | str, *, t: int, n: int, top_k: int,
                          out_elem_bytes: int = 2, charge_zero_init: bool = False) -> tuple[int, int]:
    """Auxiliary traffic and launches, excluding atomic RMW. BF162 assumes
    pre-zeroed ping-pong output unless charge_zero_init is requested.
    """
    mode = _enum(ScatterMode, mode)
    if mode == ScatterMode.ATOMIC_F32_TWOPASS:
        return 10 * t * n, 1  # FP32 memset + FP32 read and BF16 write
    if mode == ScatterMode.ATOMIC_BF162:
        return (2 * t * n if charge_zero_init else 0), 0
    return 2 * top_k * t * n * out_elem_bytes, 1


def classify_prologue_strategy(
    pro: PrologueDAG | None, *, m: int, n: int, k: int, bm: int, bn: int, split_k: int = 1,
    b_x: int = 2, sram_free_bytes: int, fanout: int = 1, store_materialized: bool = False,
    uses_async_dma: bool = True, rf_pass: bool = True, specialized_sts: bool = False,
    has_fence_proxy_async: bool = False, stages_fit_cap: bool = True,
    has_residency_cliff: bool = False, issue_us: float = 0., drain_us: float = 0.,
    b_tier_bytes_us: float = 1., r_valu_ops_us: float = 1., async_loss_us: float = 0.,
) -> tuple[str, str | None]:
    if pro is None:
        return "identity", None
    ops = {node.op for node in pro.nodes}
    n_ctas = ((n + bn - 1) // bn) * split_k
    if _Op.FULL_K_REDUCE in ops:
        if n_ctas > 1 or bm * k * b_x > sram_free_bytes:
            return "reject", "full_k"
        if _Op.SCALE_AFFINE not in ops:
            return "full_k_in_sram", None
    if _Op.SCALE_AFFINE not in ops:
        return "identity", None
    if store_materialized:
        return "reuse_store", None
    if m > 64 or (uses_async_dma and fanout > 1):
        return "hoist_r1", None
    if ((rf_pass or (specialized_sts and has_fence_proxy_async)) and stages_fit_cap
            and not has_residency_cliff and b_tier_bytes_us > 0 and r_valu_ops_us > 0
            and issue_us + drain_us + 2 * m * k * b_x / b_tier_bytes_us
            > n_ctas * 2 * m * k / r_valu_ops_us + async_loss_us):
        return "rf_pass", None
    return "reject", "affine"
