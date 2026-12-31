"""Backward-only storage, fusion decisions and NumPy pointwise adjoints."""
from dataclasses import dataclass
from enum import Enum
from math import isfinite

import numpy as np

from ..contracts import require
from ..ir import AccessMode
from .deterministic_reduce import CanonicalMTreeSpec, canonical_m_tree_sum, mask_inactive_rows
from .execution_ir import BarrierKind, StorageClass
from .execution_plan import ExecutionPlan, compute_plan_digest


class BackwardStorageClass(Enum):
    CHECKPOINT_ACT = 5


@dataclass(frozen=True, slots=True)
class CheckpointSlotSpec:
    slot_id: int
    name: str
    nbytes: int
    align: int = 128
    dtype: str = "bf16"
    shape: tuple[int, ...] = ()
    storage_class: BackwardStorageClass = BackwardStorageClass.CHECKPOINT_ACT
    wipe_on_exit: bool = True
    last_consumer_step: int = 0
    is_protected_route: bool = False
    uses_rcb: bool = False


@dataclass(frozen=True, slots=True)
class CheckpointAccessSpec:
    step: int
    slot_id: int
    access: AccessMode
    op_id: str = ""
    is_retirement: bool = False
    pre_barrier: BarrierKind = BarrierKind.NONE


@dataclass(frozen=True, slots=True)
class CheckpointPoolSpec:
    slots: tuple[CheckpointSlotSpec, ...]
    uses_rcb: bool = False
    wipe_on_exit: bool = True
    forbid_atomic_add: bool = True
    cotangent_scratch_slot_ids: tuple[int, ...] = ()
    weight_slot_ids: tuple[int, ...] = ()
    grad_out_slot_ids: tuple[int, ...] = ()
    canonical_reduce_spec: CanonicalMTreeSpec = CanonicalMTreeSpec()


def _index(value):
    return type(value) is int and value >= 0


def verify_checkpoint_pool(pool, accesses=()):
    require(type(pool) is CheckpointPoolSpec and pool.uses_rcb is False
            and pool.wipe_on_exit is True and pool.forbid_atomic_add is True,
            "checkpoints require wiping, no RCB and no atomic adds")
    require(type(pool.canonical_reduce_spec) is CanonicalMTreeSpec, "invalid pool reduction spec")
    pool.canonical_reduce_spec.validate()
    reserved = set()
    for ids in (pool.cotangent_scratch_slot_ids, pool.weight_slot_ids, pool.grad_out_slot_ids):
        require(all(map(_index, ids)), "invalid reserved slot ID")
        reserved.update(ids)
    slots = {}
    for slot in pool.slots:
        require(type(slot) is CheckpointSlotSpec
                and slot.storage_class is BackwardStorageClass.CHECKPOINT_ACT
                and slot.wipe_on_exit is True and slot.uses_rcb is False,
                "expected wiped CHECKPOINT_ACT without RCB")
        require(_index(slot.slot_id) and slot.slot_id not in slots and slot.slot_id not in reserved,
                "duplicate or aliased checkpoint slot")
        require(type(slot.nbytes) is int and slot.nbytes > 0 and type(slot.align) is int
                and slot.align > 0 and slot.align & (slot.align - 1) == 0,
                "invalid checkpoint size or alignment")
        require(_index(slot.last_consumer_step), "invalid last consumer step")
        slots[slot.slot_id] = slot

    accesses = tuple(accesses)
    for event in accesses:
        require(type(event) is CheckpointAccessSpec and _index(event.step) and _index(event.slot_id)
                and type(event.access) is AccessMode and type(event.is_retirement) is bool
                and type(event.pre_barrier) is BarrierKind, "invalid checkpoint access")
    seen = set()
    for event in sorted(accesses, key=lambda a: a.step):
        key = event.slot_id
        if key in pool.weight_slot_ids:
            require(event.access is AccessMode.READ and not event.is_retirement, "weights are read-only")
        if key not in slots:
            continue
        require(event.access is not AccessMode.ATOMIC_ADD, "atomic checkpoint update")
        # A partial trace may start at a read of an already saved activation.
        if event.is_retirement or (event.access is AccessMode.WRITE and key in seen):
            require(event.step > slots[key].last_consumer_step, "checkpoint still live")
            require(event.pre_barrier is BarrierKind.EXEC_WAR, "retirement requires EXEC_WAR")
        seen.add(key)


def verify_inference_digest_unchanged(before_plan: ExecutionPlan, after_plan: ExecutionPlan) -> str:
    require(tuple(s.value for s in StorageClass) == tuple(range(5)), "inference storage ABI changed")
    require(type(before_plan) is ExecutionPlan and type(after_plan) is ExecutionPlan,
            "expected inference execution plans")
    digest = compute_plan_digest(before_plan)
    require(digest == compute_plan_digest(after_plan), "inference execution digest changed")
    return digest


@dataclass(frozen=True, slots=True)
class DualDxDwCandidate:
    arch: str
    split_k: int
    partial_rw_bytes: int
    live_vmem_bytes: int
    vmem_budget_bytes: int = 16 * 1024 * 1024
    mxu_fill_ratio: float = 1.0
    delta_vs_tuned_us: float = 0.0


def _finite(value):
    return type(value) is int or isinstance(value, (float, np.floating)) and isfinite(value)


def explain_dual_dx_dw(candidate: DualDxDwCandidate) -> tuple[bool, str]:
    if type(candidate.arch) is not str or candidate.arch != "tpu_v6e":
        return False, "requires tpu_v6e"
    if type(candidate.split_k) is not int or candidate.split_k != 1:
        return False, "requires split_k == 1"
    if not _index(candidate.partial_rw_bytes) or candidate.partial_rw_bytes != 0:
        return False, "requires zero partial_rw_bytes"
    if not _index(candidate.vmem_budget_bytes) or candidate.vmem_budget_bytes == 0:
        return False, "invalid vmem_budget_bytes"
    if not _index(candidate.live_vmem_bytes) or candidate.live_vmem_bytes > candidate.vmem_budget_bytes:
        return False, "invalid or over-budget live_vmem_bytes"
    if not _finite(candidate.mxu_fill_ratio) or candidate.mxu_fill_ratio < 1:
        return False, "requires full MXU utilization"
    if not _finite(candidate.delta_vs_tuned_us) or candidate.delta_vs_tuned_us <= 0:
        return False, "requires positive delta_vs_tuned_us"
    return True, "single split fits VMEM at full utilization and improves tuned time"


def can_emit_dual_dx_dw(candidate: DualDxDwCandidate) -> bool:
    return explain_dual_dx_dw(candidate)[0]


@dataclass(frozen=True, slots=True)
class PointwiseBackwardEpilogueSpec:
    name: str
    saved_residuals: tuple[str, ...]
    regenerates: tuple[str, ...]
    regen_fence: str = "bf16"
    uses_rcb: bool = False
    reduction_spec: CanonicalMTreeSpec | None = None


FusedSwiGLUBwd = PointwiseBackwardEpilogueSpec("FusedSwiGLUBwd", ("gate", "up"), ("sigmoid",))
FusedRMSNormResidualBwd = PointwiseBackwardEpilogueSpec(
    "FusedRMSNormResidualBwd", ("x",), ("inv_rms",), reduction_spec=CanonicalMTreeSpec())
FusedRoPEBwd = PointwiseBackwardEpilogueSpec("FusedRoPEBwd", (), ("cos", "sin"))


@dataclass(frozen=True, slots=True)
class BackwardPlan:
    name: str
    pool: CheckpointPoolSpec
    epilogues: tuple[PointwiseBackwardEpilogueSpec, ...]
    reduce_spec: CanonicalMTreeSpec = CanonicalMTreeSpec()
    dual_dx_dw_decisions: tuple[DualDxDwCandidate, ...] = ()
    uses_rcb: bool = False
    wipe_on_exit: bool = True


def verify_backward_plan(plan, accesses=()):
    require(type(plan) is BackwardPlan and plan.uses_rcb is False and plan.wipe_on_exit is True,
            "backward plans require wiping and no RCB")
    verify_checkpoint_pool(plan.pool, accesses)
    require(plan.reduce_spec == plan.pool.canonical_reduce_spec, "inconsistent reduction specs")
    for epilogue in plan.epilogues:
        require(type(epilogue) is PointwiseBackwardEpilogueSpec and epilogue.uses_rcb is False
                and epilogue.regen_fence == "bf16", "invalid regeneration contract")
        if epilogue.name == FusedRMSNormResidualBwd.name:
            require(epilogue.saved_residuals == ("x",) and epilogue.regenerates == ("inv_rms",)
                    and epilogue.reduction_spec == plan.reduce_spec, "invalid RMSNorm epilogue")
        else:
            require(epilogue in (FusedSwiGLUBwd, FusedRoPEBwd), "invalid pointwise epilogue")
    for candidate in plan.dual_dx_dw_decisions:
        require(type(candidate) is DualDxDwCandidate and can_emit_dual_dx_dw(candidate),
                "inadmissible dual dX/dW emission")


def cast_bf16_f32(values) -> np.ndarray:
    """Round to nearest even and store the BF16 result in the high half of FP32."""
    arr = np.asarray(values, dtype=np.float32)
    bits = arr.view(np.uint32)
    high, low = bits >> np.uint32(16), bits & np.uint32(0xffff)
    inc = (low > 0x8000) | ((low == 0x8000) & ((high & np.uint32(1)) != 0))
    rounded = (high + inc.astype(np.uint32)) << np.uint32(16)
    return np.where(np.isnan(arr), np.uint32(0x7fc00000), rounded).view(np.float32)


def _cap_and_grad(x, cap):
    if cap is None or cap == 0:
        return x, x.dtype.type(1)
    require(_finite(cap) and cap > 0, "invalid activation cap")
    z = x / x.dtype.type(cap)
    # sech²(z) expressed without subtracting a saturated tanh from one.
    t = np.exp(-2 * np.abs(z))
    return x.dtype.type(cap) * np.tanh(z), 4 * t / (1 + t) ** 2


def _swiglu(dy, gate, up, gate_cap, up_cap):
    require(dy.shape == gate.shape == up.shape, "SwiGLU shapes must agree")
    g, dg = _cap_and_grad(gate, gate_cap)
    u, du = _cap_and_grad(up, up_cap)
    t = np.exp(-np.abs(gate))
    sigmoid = np.where(gate >= 0, 1 / (1 + t), t / (1 + t))
    ds = t / (1 + t) ** 2
    return dy * u * (dg * sigmoid + g * ds), dy * g * sigmoid * du


def fused_swiglu_bwd_fp64(dy, gate, up, *, gate_cap=None, up_cap=None) -> tuple[np.ndarray, np.ndarray]:
    return _swiglu(np.asarray(dy, np.float64), np.asarray(gate, np.float64),
                   np.asarray(up, np.float64), gate_cap, up_cap)


def fused_swiglu_bwd_bf16_acc_f32(dy, gate, up, *, gate_cap=None, up_cap=None,
                                 fence_dy=False) -> tuple[np.ndarray, np.ndarray]:
    dy = cast_bf16_f32(dy) if fence_dy else np.asarray(dy, np.float32)
    return _swiglu(dy, cast_bf16_f32(gate), cast_bf16_f32(up), gate_cap, up_cap)


def _rms_rows(dy, x, weight, d_residual, eps, scale_offset):
    require(x.shape == dy.shape and x.ndim >= 1 and x.shape[-1] > 0
            and weight.shape == x.shape[-1:], "invalid RMSNorm shapes")
    require(_finite(eps) and eps > 0 and _finite(scale_offset), "invalid RMSNorm parameters")
    dtype = x.dtype.type
    inv = dtype(1) / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + dtype(eps))
    normalized = x * inv
    grad = dy * (weight + dtype(scale_offset))
    dx = inv * (grad - normalized * np.mean(grad * normalized, axis=-1, keepdims=True))
    if d_residual is not None:
        require(d_residual.shape == x.shape, "residual shape mismatch")
        dx += d_residual
    return dx, (dy * normalized).reshape(-1, x.shape[-1])


def fused_rmsnorm_residual_bwd_fp64(dy, x, weight, *, d_residual=None, eps=1e-6,
                                    scale_offset=0.0) -> tuple[np.ndarray, np.ndarray]:
    residual = None if d_residual is None else np.asarray(d_residual, np.float64)
    dx, rows = _rms_rows(np.asarray(dy, np.float64), np.asarray(x, np.float64),
                         np.asarray(weight, np.float64), residual, eps, scale_offset)
    return dx, rows.sum(axis=0)


def fused_rmsnorm_residual_bwd_bf16_acc_f32(
    dy, x, weight, *, d_residual=None, eps=1e-6, scale_offset=0.0, active_m=None,
    full_m=None, reduce_spec=CanonicalMTreeSpec(), split_factor=1, leaf_order=None,
    fence_dy=False, fence_weight=False,
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten leading token axes into M and zero inactive rows of the returned dX."""
    x = np.asarray(x)
    require(x.ndim >= 1 and x.shape[-1] > 0, "invalid RMSNorm input")
    m = x.size // x.shape[-1]
    full_m = m if full_m is None else full_m
    active_m = full_m if active_m is None else active_m
    require(_index(active_m) and _index(full_m) and active_m <= full_m <= m, "invalid RMSNorm M")

    def masked(arr):
        arr = np.asarray(arr)
        require(arr.shape == x.shape, "RMSNorm row shapes must agree")
        return mask_inactive_rows(arr.reshape(m, x.shape[-1]), active_m)

    dy = masked(dy)
    weight = cast_bf16_f32(weight) if fence_weight else np.asarray(weight, np.float32)
    residual = None if d_residual is None else masked(d_residual)
    dx, rows = _rms_rows(cast_bf16_f32(dy) if fence_dy else dy, cast_bf16_f32(masked(x)),
                         weight, residual, eps, scale_offset)
    dw, _ = canonical_m_tree_sum(rows, active_m=active_m, full_m=full_m, spec=reduce_spec,
                                 split_factor=split_factor, leaf_order=leaf_order)
    return dx.reshape(x.shape), dw


def _broadcasts_to(shape, target):
    return len(shape) <= len(target) and all(
        a in (1, b) for a, b in zip(reversed(shape), reversed(target)))


def _rope(dy, positions, rotary_dim, theta, scaling, interleaved, q_scale):
    require(dy.ndim >= 1, "RoPE requires a channel dimension")
    d = dy.shape[-1] if rotary_dim is None else rotary_dim
    require(_index(d) and d <= dy.shape[-1] and d % 2 == 0, "invalid rotary dimension")
    require(_finite(theta) and theta > 0 and _finite(q_scale), "invalid RoPE parameters")
    out = dy.copy()
    if d:
        # Generate fixed angles at position precision before rounding the rotation
        # coefficients to the accumulator dtype, including for long contexts.
        freq = theta ** (-np.arange(0, d, 2) / d)
        if isinstance(scaling, tuple):
            require(len(scaling) == 4 and all(map(_finite, scaling)), "invalid YaRN scaling")
            factor, low, high, context = scaling
            require(factor > 0 and high > low and context > 0, "invalid YaRN parameters")
            smooth = np.clip((context * freq / (2 * np.pi) - low) / (high - low), 0., 1.)
            freq *= smooth + (1 - smooth) / factor
        else:
            require(_finite(scaling) and scaling > 0, "invalid RoPE scaling")
            freq /= scaling
        pos = np.asarray(positions, dtype=np.float64)
        # A position can index a token with multiple heads, or a single vector.
        if dy.ndim >= 3 and _broadcasts_to(pos.shape, dy.shape[:-2]):
            pos = pos[..., None]
        require(_broadcasts_to(pos.shape, dy.shape[:-1]), "invalid RoPE positions")
        phase = pos[..., None] * freq
        c, s = np.cos(phase).astype(dy.dtype), np.sin(phase).astype(dy.dtype)
        first, second = (slice(0, d, 2), slice(1, d, 2)) if interleaved else (
            slice(0, d // 2), slice(d // 2, d))
        u, v = dy[..., first], dy[..., second]
        out[..., first] = u * c + v * s
        out[..., second] = v * c - u * s
    return out * dy.dtype.type(q_scale)


def fused_rope_bwd_fp64(dy, positions, *, rotary_dim=None, theta=10000.0, scaling=1.0,
                        interleaved=False, q_scale=1.0) -> np.ndarray:
    return _rope(np.asarray(dy, np.float64), positions, rotary_dim, theta, scaling, interleaved, q_scale)


def fused_rope_bwd_bf16_acc_f32(dy, positions, *, rotary_dim=None, theta=10000.0, scaling=1.0,
                                interleaved=False, q_scale=1.0, fence_dy=False) -> np.ndarray:
    dy = cast_bf16_f32(dy) if fence_dy else np.asarray(dy, np.float32)
    return _rope(dy, positions, rotary_dim, theta, scaling, interleaved, q_scale)
