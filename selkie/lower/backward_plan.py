"""Backward-only storage, fusion decisions and NumPy pointwise adjoints."""
from dataclasses import dataclass
from enum import Enum
from math import isfinite, prod

import numpy as np

from ..autodiff import _internal_residual_map, build_protected_remat_plan
from ..contracts import require
from ..ir import AccessMode, DTYPE_BYTES, TensorSpec
from ..ops import OpKind
from .deterministic_reduce import CanonicalMTreeSpec, canonical_m_tree_sum, mask_inactive_rows
from .execution_ir import BarrierKind, StorageClass
from .execution_plan import ExecutionPlan, compute_plan_digest


class BackwardStorageClass(Enum):
    CHECKPOINT_ACT = 5


@dataclass(frozen=True, slots=True)
class CheckpointViewSpec:
    tensor: TensorSpec
    offset_bytes: int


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
    views: tuple[CheckpointViewSpec, ...] = ()


@dataclass(frozen=True, slots=True)
class CheckpointAccessSpec:
    step: int
    slot_id: int
    access: AccessMode
    op_id: str = ""
    is_retirement: bool = False
    pre_barrier: BarrierKind = BarrierKind.NONE
    new_last_consumer_step: int | None = None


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


def _capacity(dtype, shape):
    require(type(dtype) is str and dtype in DTYPE_BYTES and type(shape) is tuple
            and all(_index(d) and d > 0 for d in shape), "invalid checkpoint tensor schema")
    return prod(shape) * DTYPE_BYTES[dtype]


def verify_checkpoint_pool(pool, accesses=()):
    require(type(pool) is CheckpointPoolSpec and pool.uses_rcb is False
            and pool.wipe_on_exit is True and pool.forbid_atomic_add is True,
            "checkpoints require wiping, no RCB and no atomic adds")
    require(type(pool.canonical_reduce_spec) is CanonicalMTreeSpec, "invalid pool reduction spec")
    pool.canonical_reduce_spec.validate()
    reserved = set()
    for ids in (pool.cotangent_scratch_slot_ids, pool.weight_slot_ids, pool.grad_out_slot_ids):
        require(all(map(_index, ids)) and reserved.isdisjoint(ids) and len(ids) == len(set(ids)),
                "invalid or aliased reserved slot ID")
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
        require(type(slot.name) is str and slot.name and type(slot.views) is tuple,
                "invalid checkpoint name or views")
        require(_capacity(slot.dtype, slot.shape) <= slot.nbytes, "undersized checkpoint")
        end = 0
        for view in slot.views:
            require(type(view) is CheckpointViewSpec and type(view.tensor) is TensorSpec
                    and _index(view.offset_bytes) and view.offset_bytes >= end, "invalid checkpoint view")
            t = view.tensor
            end = view.offset_bytes + _capacity(t.dtype, t.shape)
            require(end <= slot.nbytes and view.offset_bytes % DTYPE_BYTES[t.dtype] == 0
                    and t.strides == tuple(prod(t.shape[i + 1:]) for i in range(len(t.shape))),
                    "invalid checkpoint view extent or alignment")
        require(_index(slot.last_consumer_step), "invalid last consumer step")
        slots[slot.slot_id] = slot

    accesses = tuple(accesses)
    for event in accesses:
        require(type(event) is CheckpointAccessSpec and _index(event.step) and _index(event.slot_id)
                and type(event.access) is AccessMode and type(event.is_retirement) is bool
                and type(event.pre_barrier) is BarrierKind, "invalid checkpoint access")
    # A partial trace may start with an already saved generation.
    last = {key: slot.last_consumer_step for key, slot in slots.items()}
    previous = {}
    for event in sorted(accesses, key=lambda a: a.step):
        key = event.slot_id
        if key in slots or key in reserved:
            require(event.access is not AccessMode.ATOMIC_ADD, "atomic backward update")
        if key in pool.weight_slot_ids:
            require(event.access is AccessMode.READ and not event.is_retirement, "weights are read-only")
        if key not in slots:
            continue
        new_last = event.new_last_consumer_step
        if event.access is AccessMode.READ:
            require(not event.is_retirement and new_last is None and key in last
                    and event.step <= last[key], "read outside checkpoint lifetime")
        elif event.is_retirement or key in previous:
            if key in last:
                require(event.step > last.pop(key), "checkpoint still live")
                require(event.pre_barrier is BarrierKind.EXEC_WAR, "retirement requires EXEC_WAR")
            else:
                require(not event.is_retirement and new_last is not None and event.step > previous[key],
                        "checkpoint already retired")
            # An overwrite without a new lifetime is a terminal clobber.
            if new_last is not None:
                require(not event.is_retirement and _index(new_last) and event.step <= new_last,
                        "invalid checkpoint generation")
                last[key] = new_last
        else:
            require(new_last is None and event.step <= last[key], "save after last consumer")
        previous[key] = event.step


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
    if not _finite(candidate.mxu_fill_ratio) or candidate.mxu_fill_ratio != 1:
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
    epilogue_op_ids: tuple[str, ...] = ()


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


def verify_backward_bindings(graph, remat, plan, accesses=(), *, registry=None):
    """Bind global tensor schemas on the concatenated forward/VJP timeline.

    Epilogue IDs name backward ops in execution order. A packed private save
    uses its remat label as slot name and exposes typed, contiguous views.
    """
    accesses = tuple(accesses)
    verify_backward_plan(plan)
    build_protected_remat_plan(graph, remat, registry=registry)
    slots = {s.name: s for s in plan.pool.slots}
    require(len(slots) == len(plan.pool.slots), "duplicate checkpoint name")
    ids = plan.epilogue_op_ids
    require(len(ids) == len(plan.epilogues)
            and ids == tuple(b.op_id for b in graph.backward_ops if b.op_id in ids),
            "missing or unordered epilogue bindings")
    epilogues = dict(zip(ids, plan.epilogues))
    private = _internal_residual_map(graph)
    saved = set(remat.checkpoint_tensors)
    forward = {op.op_id: op for op in graph.forward_ops}
    index = {name: i for i, name in enumerate(forward)}
    producers = {t.name: (op.op_id, t) for op in graph.forward_ops for t in op.outputs}
    replay = set(remat.recompute_op_ids)
    # Native regions run immediately before their first VJP. A producer in
    # an earlier region is still unavailable while reversing a later region.
    replay_stop = {}
    ranges = dict(remat.segments).get("ranges")
    if ranges is not None and not remat.revolve_actions:
        end = 0
        for start, stop in ranges:
            require(end <= start < stop <= len(forward), "invalid replay range")
            replay_stop.update((op.op_id, stop) for op in graph.forward_ops[start:stop])
            end = stop
    for action in remat.revolve_actions:
        replay.update(action.turn_recompute_ops)
    reads = []

    def bind(tensor, label, producer, step, consumer):
        if label not in saved:
            require(producer in replay, "missing replay producer")
            if ranges is not None and not remat.revolve_actions:
                require(index[consumer.fwd_op_id] < replay_stop.get(producer, 0),
                        "replay occurs after consuming VJP")
            return
        # The grouped VJP reconstructs this logical save locally.
        if tensor.name.endswith(".moe_gu") and producer in remat.recompute_pair_ops:
            return
        require(label in slots, f"missing checkpoint slot for {label}")
        slot = slots[label]
        if label == tensor.name:
            require((slot.dtype, slot.shape) == (tensor.dtype, tensor.shape),
                    f"checkpoint schema mismatch for {label}")
        else:
            require(sum(v.tensor == tensor for v in slot.views) == 1,
                    f"missing packed checkpoint view for {tensor.name}")
        require(step <= slot.last_consumer_step, f"expired checkpoint {label}")
        reads.append(CheckpointAccessSpec(step, slot.slot_id, AccessMode.READ, consumer.op_id))

    for step, b in enumerate(graph.backward_ops, len(forward)):
        for tensor in b.saved_residuals:
            bind(tensor, private[b.fwd_op_id], b.fwd_op_id, step, b)
        if b.op_id not in epilogues:
            continue
        spec = epilogues[b.op_id]
        op = forward[b.fwd_op_id]
        attrs = dict(op.attrs)
        if spec == FusedRoPEBwd:
            require(op.op is OpKind.PositionalEncode and attrs.get("mode") == "rope"
                    and not b.saved, "invalid RoPE binding")
            continue
        shape = op.outputs[0].shape
        if spec == FusedSwiGLUBwd:
            require(op.op is OpKind.ElementwiseAct and attrs.get("op") == "swiglu"
                    and len(b.saved) in (1, 2), "invalid SwiGLU binding")
            if len(b.saved) == 1:  # Packed gate and up share the last axis.
                shape = (*shape[:-1], 2 * shape[-1])
        else:
            require(op.op is OpKind.RMSNorm and len(b.saved) == 1
                    and not attrs.get("rot128") and attrs.get("gate", "none") == "none"
                    and (attrs.get("group_size") or attrs.get("dim")) == shape[-1],
                    "invalid RMSNorm binding")
        for name in b.saved:
            producer, tensor = producers[name]
            require(tensor.shape == shape and tensor.dtype == spec.regen_fence,
                    "invalid epilogue input schema")
            bind(tensor, name, producer, step, b)
    verify_checkpoint_pool(plan.pool, (*accesses, *reads))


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
        require(not (dy.ndim == 3 and dy.shape[0] == dy.shape[1] > 1 and pos.shape == dy.shape[:1]),
                "ambiguous RoPE positions, use explicit token axes")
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
