"""CPU tests for backward storage, deterministic reductions and fused adjoints."""
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from selkie.contracts import VerificationError
from selkie.autodiff import build_training_graph
from selkie.ir import AccessMode
from selkie.lower.backward_plan import (
    BackwardPlan, BackwardStorageClass, CheckpointAccessSpec, CheckpointPoolSpec,
    CheckpointSlotSpec, CheckpointViewSpec, DualDxDwCandidate, FusedRMSNormResidualBwd, FusedRoPEBwd,
    FusedSwiGLUBwd, can_emit_dual_dx_dw, cast_bf16_f32, explain_dual_dx_dw,
    fused_rmsnorm_residual_bwd_bf16_acc_f32, fused_rmsnorm_residual_bwd_fp64,
    fused_rope_bwd_bf16_acc_f32, fused_rope_bwd_fp64, fused_swiglu_bwd_bf16_acc_f32,
    fused_swiglu_bwd_fp64, verify_backward_bindings, verify_backward_plan, verify_checkpoint_pool,
    verify_inference_digest_unchanged,
)
from selkie.lower.checkpointing import solve_remat
from selkie.lower.deterministic_reduce import (
    CanonicalMTreeSpec, build_canonical_m_tree_schedule, canonical_m_tree_dw,
    canonical_m_tree_reduce_leaves_f32, canonical_m_tree_sum, canonicalize_signed_zero_f32,
    is_zero_ulp_equal_f32, mask_inactive_rows, max_ulp_diff_f32, verify_canonical_m_tree_schedule,
)
from selkie.lower.execution_ir import BarrierKind, BufferSlot, EpochStep, FillNode, StorageClass
from selkie.lower.execution_plan import build_execution_plan, compute_plan_digest
from selkie.models import qwen3_30b_a3b, training_decoder, training_moe


CONFIGS = tuple(product((300, 384, 512, 1024), (1, 2, 4, 8), ("forward", "reversed", "shuffled")))
READ, WRITE, ATOMIC = AccessMode.READ, AccessMode.WRITE, AccessMode.ATOMIC_ADD


def test_dw_48_schedules():
    rng = np.random.default_rng(41)
    dy, x = (rng.standard_normal((1024, width), dtype=np.float32) for width in (384, 256))
    for operand in (dy, x):
        operand[:, 0] *= 100
        operand[::31] = -0.0
        operand[300:] = np.nan
    assert len(CONFIGS) == 48
    for full, split, order in CONFIGS:
        dw, schedule = canonical_m_tree_dw(dy, x, active_m=300, full_m=full,
                                           split_factor=split, leaf_order=order, seed=0)
        verify_canonical_m_tree_schedule(schedule)
        indices = tuple(range(len(schedule.leaves)))
        if order == "shuffled":
            assert schedule.leaf_order not in (indices, indices[::-1])
        else:
            assert schedule.leaf_order == (indices if order == "forward" else indices[::-1])
        assert [schedule.leaves[i].worker_id for i in schedule.leaf_order] == [i % split for i in indices]
        assert all(tile.access is WRITE for tile in schedule.leaves)
        assert all(node.access is WRITE for level in schedule.merge_levels for node in level)
        assert dw.shape == (384, 256) and dw.dtype == np.float32
        assert np.isfinite(dw).all() and not np.any(dw.view(np.uint32) == 0x80000000)
        if (full, split, order) == CONFIGS[0]:
            baseline = dw
            # Independent ordered outer products catch a deterministic but wrong result.
            partials = [np.zeros_like(dw) for _ in range(3)]
            for r in range(300):
                partials[r // 128] += dy[r, :, None] * x[r, None, :]
            assert is_zero_ulp_equal_f32(dw, partials[0] + partials[1] + partials[2])
        assert max_ulp_diff_f32(dw, baseline) == 0
        assert is_zero_ulp_equal_f32(dw, baseline)


def test_midpoint_drift_and_illegal_schedules():
    def midpoint(xs):
        if len(xs) == 1:
            return xs[0]
        mid = len(xs) // 2
        return midpoint(xs[:mid]) + midpoint(xs[mid:])

    leaves = np.array([1e10, -1e10, 1], np.float32)
    padded = np.append(leaves, np.float32(0))
    assert midpoint(leaves) != midpoint(padded)
    assert canonical_m_tree_reduce_leaves_f32(leaves) == canonical_m_tree_reduce_leaves_f32(padded) == 1
    schedule = build_canonical_m_tree_schedule(384, 300)
    a, b, c = schedule.leaves
    (left, right), root = schedule.merge_levels
    midpoint_level = (replace(left, child_slots=(0,)), replace(right, child_slots=(1, 2)))
    for bad in (
        replace(schedule, merge_levels=(midpoint_level, root)),
        replace(schedule, leaves=(replace(a, access=ATOMIC), b, c)),
        replace(schedule, leaves=(a, replace(b, row_start=127), c)),
        replace(schedule, leaves=(a, replace(b, out_slot=0), c)),
        replace(schedule, merge_levels=((replace(left, access=ATOMIC), right), root)),
        replace(schedule, merge_levels=((left, replace(right, out_slot=left.out_slot)), root)),
        replace(schedule, level_barriers=(BarrierKind.NONE, BarrierKind.DEVICE_RAW)),
        replace(schedule, output_slot=0),
    ):
        with pytest.raises(VerificationError):
            verify_canonical_m_tree_schedule(bad)


def test_mask_bits_and_general_tree():
    with np.errstate(invalid="ignore"):
        assert np.isnan(np.float32(0) * np.float32(np.nan))
    masked = mask_inactive_rows([[-0., np.nan, np.inf]], 1, axis=-1)
    assert masked.view(np.uint32).tolist() == [[0x80000000, 0, 0]]
    assert not canonicalize_signed_zero_f32(masked).view(np.uint32).any()
    a, b = np.array((0, 0x80000000), np.uint32).view(np.float32)
    assert not is_zero_ulp_equal_f32(a, b) and max_ulp_diff_f32(a, b) == 0
    a, b = np.array((0x7fc00000, 0x7fc00001), np.uint32).view(np.float32)
    assert not is_zero_ulp_equal_f32(a, b) and max_ulp_diff_f32(a, b) > 0
    spec = CanonicalMTreeSpec(leaf_m=1, arity=4)
    scalar, schedule = canonical_m_tree_sum([1, 2, 3, 4, 5, 6, np.inf], active_m=6, spec=spec,
                                             split_factor=3, leaf_order=(5, 0, 1, 4, 2, 3, 6))
    assert scalar.shape == () and scalar == 21
    assert schedule.merge_levels[0][1].child_slots == (4, 5, 6)
    for full in (0, 1, 8):
        zero, _ = canonical_m_tree_sum(np.full((8, 2), np.nan), active_m=0, full_m=full)
        assert not zero.view(np.uint32).any()
    for fields in (dict(leaf_m=True), dict(leaf_m=0), dict(arity=3), dict(acc_dtype="bf16")):
        with pytest.raises(VerificationError):
            CanonicalMTreeSpec(**fields)
    for kwargs in (dict(active_m=-1), dict(active_m=2, full_m=1), dict(active_m=0, full_m=4),
                   dict(active_m=2, split_factor=False), dict(active_m=1, leaf_order=(0, 0))):
        with pytest.raises(VerificationError):
            canonical_m_tree_dw(np.ones((3, 1)), np.ones((3, 2)), **kwargs)
    with pytest.raises(VerificationError):
        canonical_m_tree_reduce_leaves_f32([np.nan])


def test_bf16_ties_and_nan_payloads():
    bits = np.array([0x3f808000, 0x3f818000, 0xbf818000, 0x80000000, 0xffc12345], np.uint32)
    assert cast_bf16_f32(bits.view(np.float32)).view(np.uint32).tolist() == [
        0x3f800000, 0x3f820000, 0xbf820000, 0x80000000, 0x7fc00000]


def _rel_l2(actual, expected):
    return np.sqrt(np.sum((actual - expected) ** 2) / np.sum(expected ** 2))


def _max_rel(actual, expected):
    return np.max(np.abs(actual - expected) / np.maximum(np.abs(expected), 1e-30))


def _bf16_rank(arr):
    bits = (cast_bf16_f32(arr).view(np.uint32) >> 16).astype(np.int32)
    return np.where(bits < 0x8000, bits, 0x7fff - bits)


def _check_acc(actual, expected, *, dw=False):
    assert actual.dtype == np.float32 and expected.dtype == np.float64
    assert _rel_l2(actual, expected) <= 5e-3
    if dw:
        assert _max_rel(actual, expected) <= 1e-5
    else:
        ulps = np.abs(_bf16_rank(actual) - _bf16_rank(expected))
        assert np.mean(ulps <= 1) >= .999 and ulps.max() <= 2


def _central(fn, h):
    # Richardson extrapolation of central differences at h and 2h.
    return (8 * (fn(h) - fn(-h)) - (fn(2 * h) - fn(-2 * h))) / (12 * h)


@pytest.mark.parametrize("spike", [1, 100])
@pytest.mark.parametrize("caps", [{}, dict(gate_cap=5., up_cap=3.)])
def test_swiglu(spike, caps):
    gate, up, dy = np.random.default_rng(41).standard_normal((3, 256, 768), dtype=np.float32)
    gate[:, 0] *= spike
    up[:, 0] *= spike
    g, u, grad = (v.astype(np.float64) for v in (gate, up, dy))

    def cap(v, limit=None):
        return v if limit is None else limit * np.tanh(v / limit)

    def loss(a, b):
        return grad * cap(a, caps.get("gate_cap")) * cap(b, caps.get("up_cap")) / (1 + np.exp(-a))

    dg, du = fused_swiglu_bwd_fp64(dy, gate, up, **caps)
    assert _rel_l2(dg, _central(lambda h: loss(g + h, u), .0005)) <= 1e-10
    assert _rel_l2(du, _central(lambda h: loss(g, u + h), .0005)) <= 1e-10
    same = fused_swiglu_bwd_fp64(cast_bf16_f32(dy) if caps else dy, cast_bf16_f32(gate),
                                 cast_bf16_f32(up), **caps)
    actual = fused_swiglu_bwd_bf16_acc_f32(dy, gate, up, fence_dy=bool(caps), **caps)
    for result, reference in zip(actual, same):
        _check_acc(result, reference)


@pytest.mark.parametrize("spike", [1, 100])
def test_rmsnorm_central_differences(spike):
    rng = np.random.default_rng(41)
    x, dy, residual = rng.standard_normal((3, 16, 32))
    x[:, 0] *= spike
    w = rng.standard_normal(32)
    dx, dw = fused_rmsnorm_residual_bwd_fp64(dy, x, w, d_residual=residual, scale_offset=.1)

    def loss(a, b):
        norm = a / np.sqrt(np.mean(a ** 2, axis=-1, keepdims=True) + 1e-6)
        return dy * norm * (b + .1) + residual * a

    def perturb(h):
        return loss(x + h * np.eye(32)[:, None, :], w).sum(axis=-1).T

    assert _rel_l2(dx, _central(perturb, .001)) <= 1e-10
    assert _rel_l2(dw, _central(lambda h: loss(x, w + h).sum(axis=0), .001)) <= 1e-10


def _bf16_mean(rows):
    acc = np.zeros(len(rows), np.float32)
    for column in rows.T:
        acc = cast_bf16_f32(acc + column)
    return acc[:, None] / rows.shape[1]


@pytest.mark.parametrize("spike", [1, 100])
def test_rmsnorm_residual(spike):
    rng = np.random.default_rng(41)
    x, dy, residual = rng.standard_normal((3, 256, 768), dtype=np.float32)
    x[:, 0] *= spike
    # Keep per-channel sums well conditioned for the strict relative dW check.
    dy += np.sign(x) * np.float32(.25)
    w = rng.standard_normal(768, dtype=np.float32)
    bx, by, bw = map(cast_bf16_f32, (x, dy, w))
    dx, dw = fused_rmsnorm_residual_bwd_fp64(by, bx, bw, d_residual=residual, scale_offset=.1)
    plain_dx, plain_dw = fused_rmsnorm_residual_bwd_bf16_acc_f32(dy, x, w)
    ref_dx, ref_dw = fused_rmsnorm_residual_bwd_fp64(dy, bx, w)
    _check_acc(plain_dx, ref_dx)
    _check_acc(plain_dw, ref_dw, dw=True)

    def padded(a):
        return np.pad(a, ((0, 1024 - len(a)), (0, 0)), constant_values=np.nan)

    px, py, pr = map(padded, (x, dy, residual))
    for full, split, order in CONFIGS:
        actual, grad = fused_rmsnorm_residual_bwd_bf16_acc_f32(
            py, px, w, d_residual=pr, scale_offset=.1, active_m=256, full_m=full,
            split_factor=split, leaf_order=order, fence_dy=True, fence_weight=True)
        assert not actual[256:].any()
        if (full, split, order) == CONFIGS[0]:
            baseline = grad
            _check_acc(actual[:256], dx)
            _check_acc(grad, dw, dw=True)
        assert max_ulp_diff_f32(grad, baseline) == 0
    if spike == 100:
        unfenced = (by * x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)).sum(axis=0)
        assert _max_rel(unfenced, dw) > 1e-5
        inv = 1 / np.sqrt(_bf16_mean(bx * bx) + 1e-6)
        normalized = bx * inv
        g = by * (bw + .1)
        naive = inv * (g - normalized * _bf16_mean(g * normalized)) + residual
        assert _rel_l2(naive, dx) > 5e-3


@pytest.mark.parametrize("spike", [1, 100])
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("scaling", [2., (8., 1., 4., 8192)])
def test_rope_inverse(spike, interleaved, scaling):
    assert FusedRoPEBwd.saved_residuals == ()
    dy = np.random.default_rng(41).standard_normal((2, 32, 3, 64), dtype=np.float32)
    dy[..., 0] *= spike
    positions = np.arange(64).reshape(2, 32) * 17
    opts = dict(rotary_dim=48, interleaved=interleaved, scaling=scaling, q_scale=.75)
    freq = 10000. ** (-np.arange(24) / 24)
    if isinstance(scaling, tuple):
        blend = np.clip((8192 * freq / (2 * np.pi) - 1) / 3, 0, 1)
        freq = freq / 8 + blend * (freq - freq / 8)
    else:
        freq /= scaling
    phase = positions[..., None, None] * freq
    ref = dy.astype(np.float64)
    u, v = (ref[..., :48:2], ref[..., 1:48:2]) if interleaved else (ref[..., :24], ref[..., 24:48])
    rotated = (u + 1j * v) * np.exp(-1j * phase)
    u[:], v[:] = rotated.real, rotated.imag
    assert _rel_l2(fused_rope_bwd_fp64(dy, positions, **opts), ref * .75) <= 1e-10
    _check_acc(fused_rope_bwd_bf16_acc_f32(dy, positions, **opts),
               fused_rope_bwd_fp64(dy, positions, **opts))


def test_rope_broadcast_and_fence():
    dy = np.random.default_rng(41).standard_normal((2, 16, 3, 32), dtype=np.float32)
    positions = np.arange(16)
    actual = fused_rope_bwd_bf16_acc_f32(dy, positions[None, :], fence_dy=True)
    expected = fused_rope_bwd_fp64(cast_bf16_f32(dy), positions)
    _check_acc(actual, expected)
    assert is_zero_ulp_equal_f32(actual[0, :, 0], fused_rope_bwd_bf16_acc_f32(
        dy[0, :, 0], positions, fence_dy=True))
    with pytest.raises(VerificationError, match="ambiguous"):
        fused_rope_bwd_fp64(dy[:2, :2, 0], positions[:2])
    assert np.array_equal(fused_rope_bwd_fp64(dy[:2, :2, 0], positions[None, :2]),
                          fused_rope_bwd_fp64(dy[:2, :2], positions[:2])[:, :, 0])


MIB = 1024 * 1024
TPU = DualDxDwCandidate("tpu_v6e", 1, 0, 8 * MIB, delta_vs_tuned_us=1.)


@pytest.mark.parametrize("tokens,budget", [(2048, 16), (8192, 16), (32768, 48)])
def test_dual_admission(tokens, budget):
    candidate = replace(TPU, live_vmem_bytes=tokens * 1024, vmem_budget_bytes=budget * MIB)
    assert can_emit_dual_dx_dw(candidate)
    assert explain_dual_dx_dw(candidate)[0] is True


@pytest.mark.parametrize("change", [
    *(dict(arch=arch) for arch in ("mi300x", "mi300x_gfx942", "b300_mig", "b300_mig1g_sm103",
                                  "l4", "m5_ultra", "m5_ultra_80c")),
    dict(split_k=4, live_vmem_bytes=32 * MIB), dict(split_k=2), dict(split_k=0),
    dict(partial_rw_bytes=1), dict(partial_rw_bytes=-1), dict(live_vmem_bytes=16 * MIB + 1),
    dict(live_vmem_bytes=-1), dict(vmem_budget_bytes=0), dict(mxu_fill_ratio=.999),
    dict(delta_vs_tuned_us=0), dict(delta_vs_tuned_us=-1), dict(delta_vs_tuned_us=np.nan),
    dict(mxu_fill_ratio=np.inf), dict(mxu_fill_ratio=1.5), dict(split_k=True), dict(partial_rw_bytes=False),
    dict(live_vmem_bytes=True), dict(vmem_budget_bytes=True), dict(mxu_fill_ratio=True),
    dict(delta_vs_tuned_us=True),
])
def test_dual_rejection(change):
    candidate = replace(TPU, **change)
    allowed, reason = explain_dual_dx_dw(candidate)
    assert not allowed and reason and not can_emit_dual_dx_dw(candidate)


SLOT = CheckpointSlotSpec(4, "x", 1024, last_consumer_step=2)
POOL = CheckpointPoolSpec((SLOT,), cotangent_scratch_slot_ids=(1,), weight_slot_ids=(2,),
                          grad_out_slot_ids=(3,))
SAVE = CheckpointAccessSpec(0, 4, WRITE)
USE = CheckpointAccessSpec(2, 4, READ)
RETIRE = CheckpointAccessSpec(3, 4, WRITE, is_retirement=True, pre_barrier=BarrierKind.EXEC_WAR)
PLAN = BackwardPlan("gradients", POOL, (FusedSwiGLUBwd, FusedRMSNormResidualBwd, FusedRoPEBwd),
                    dual_dx_dw_decisions=(TPU,))


def _inference(value=0):
    slots = (BufferSlot(0, "rcb", StorageClass.CTRL_IO, 256),
             BufferSlot(1, "out", StorageClass.CTRL_IO, 128))
    epoch = EpochStep(0, False, BarrierKind.NONE, (), (FillNode("init", 1, 0, 128, value),))
    return build_execution_plan(1, slots, (epoch,), (), rcb_slot=0, out_slot=1)


def test_checkpoint_lifetime_and_inference_digest():
    before = _inference()
    assert [s.value for s in StorageClass] == list(range(5))
    assert SLOT.storage_class is BackwardStorageClass.CHECKPOINT_ACT and SLOT.storage_class.value == 5
    verify_backward_plan(PLAN, (SAVE, USE, CheckpointAccessSpec(2, 2, READ), RETIRE))
    verify_checkpoint_pool(POOL, (SAVE, USE, replace(RETIRE, is_retirement=False)))
    after = _inference()
    digest = verify_inference_digest_unchanged(before, after)
    assert digest == compute_plan_digest(before) == after.plan_digest
    assert digest == "f71a802e83419cf9d1f0120bb61d271865c2b1577ea717c07c4b44664d3e55e6"
    with pytest.raises(VerificationError):
        verify_inference_digest_unchanged(before, _inference(1))


@pytest.mark.parametrize("pool", [
    replace(POOL, slots=(SLOT, SLOT)), replace(POOL, wipe_on_exit=False),
    replace(POOL, uses_rcb=True), replace(POOL, forbid_atomic_add=False),
    *(replace(POOL, slots=(replace(SLOT, **change),)) for change in (
        dict(wipe_on_exit=False), dict(uses_rcb=True), dict(slot_id=1), dict(slot_id=2),
        dict(slot_id=3), dict(nbytes=0), dict(align=3), dict(storage_class=StorageClass.SCRATCH_TEMP))),
])
def test_invalid_checkpoint_pool(pool):
    with pytest.raises(VerificationError):
        verify_checkpoint_pool(pool)


@pytest.mark.parametrize("event", [
    replace(RETIRE, access=ATOMIC), replace(RETIRE, step=2),
    replace(RETIRE, pre_barrier=BarrierKind.NONE), replace(RETIRE, step=2, is_retirement=False),
    CheckpointAccessSpec(3, 4, WRITE), CheckpointAccessSpec(1, 2, WRITE), CheckpointAccessSpec(1, 2, ATOMIC),
])
def test_invalid_checkpoint_access(event):
    with pytest.raises(VerificationError):
        verify_checkpoint_pool(POOL, (SAVE, USE, event))


def test_checkpoint_capacity_and_generations():
    for fields in (dict(nbytes=1, dtype="f32", shape=(1024,)), dict(dtype="unknown"), dict(shape=(-1,))):
        with pytest.raises(VerificationError):
            verify_checkpoint_pool(replace(POOL, slots=(replace(SLOT, **fields),)))
    for slot in (1, 3, 4):
        with pytest.raises(VerificationError, match="atomic"):
            verify_checkpoint_pool(POOL, (CheckpointAccessSpec(1, slot, ATOMIC),))
    late = replace(USE, step=4)
    for events in ((SAVE, late), (SAVE, USE, RETIRE, late), (SAVE, USE, replace(RETIRE, access=READ))):
        with pytest.raises(VerificationError):
            verify_checkpoint_pool(POOL, events)
    reuse = replace(SAVE, step=4, new_last_consumer_step=6)
    verify_checkpoint_pool(POOL, (SAVE, USE, RETIRE, reuse, replace(USE, step=6)))
    with pytest.raises(VerificationError):
        verify_checkpoint_pool(POOL, (SAVE, USE, RETIRE, reuse, replace(USE, step=7)))


def _slot(i, t, last):
    return CheckpointSlotSpec(i, t.name, int(np.prod(t.shape)) * 4, dtype=t.dtype, shape=t.shape,
                              last_consumer_step=last)


def test_backward_bindings():
    graph = build_training_graph(training_decoder(tiny=True, loop_passes=1), seq_len=8)
    remat = solve_remat(graph, "tpu_v6e_1", policy="none")
    ids = ("bwd.l0.swiglu", "bwd.l0.mlp_norm", "bwd.l0.q_rope")
    specs = (FusedSwiGLUBwd, FusedRMSNormResidualBwd, FusedRoPEBwd)
    tensors = {t.name: t for op in graph.forward_ops for t in op.outputs}
    slots = []
    for step, b in enumerate(graph.backward_ops, len(graph.forward_ops)):
        for t in b.saved_residuals:
            slots.append(_slot(len(slots), t, step))
        if b.op_id in ids:
            for name in b.saved:
                slots.append(_slot(len(slots), tensors[name], step))
    plan = BackwardPlan("dense", CheckpointPoolSpec(tuple(slots)), specs, epilogue_op_ids=ids)
    verify_backward_bindings(graph, remat, plan)
    ce, gate, *rest = slots
    for bad in ((), (ce, *rest), (replace(ce, dtype="bf16"), gate, *rest),
                (ce, replace(gate, shape=(1,)), *rest),
                (ce, replace(gate, last_consumer_step=gate.last_consumer_step - 1), *rest)):
        with pytest.raises(VerificationError):
            verify_backward_bindings(graph, remat, replace(plan, pool=CheckpointPoolSpec(bad)))
    for bad in (replace(plan, epilogue_op_ids=ids[::-1]), replace(plan, epilogues=specs[::-1])):
        with pytest.raises(VerificationError):
            verify_backward_bindings(graph, remat, bad)
    # The layer replay supplies both SwiGLU inputs, the norm input and attention LSE.
    replay = solve_remat(graph, "tpu_v6e_1", policy="per_layer")
    verify_backward_bindings(graph, replay, replace(plan, pool=CheckpointPoolSpec((ce,))))
    cut = next(i for i, op in enumerate(graph.forward_ops) if op.op_id == "l0.swiglu")
    segments = dict(replay.segments)
    (left, right), = segments["ranges"]
    segments["ranges"] = ((left, cut), (cut, right))
    with pytest.raises(VerificationError, match="after consuming VJP"):
        verify_backward_bindings(graph, replace(replay, segments=tuple(segments.items())), plan)


@pytest.mark.parametrize("k", (2, 8))
def test_packed_moe_residual_binding(k):
    spec = training_moe(d_model=128, layers=1) if k == 2 else qwen3_30b_a3b(
        layers=1, d_model=128, n_heads=2, kv_heads=2, head_dim=64,
        experts=8, top_k=k, expert_dim=128, vocab=8192, codec="bf16")
    graph = build_training_graph(spec, seq_len=8)
    remat = solve_remat(graph, "tpu_v6e_1", policy="none")
    slots = [_slot(i, t, i) for i, b in enumerate(graph.backward_ops, len(graph.forward_ops))
             for t in b.saved_residuals]
    ce, moe, attn = slots
    without_pair = BackwardPlan("moe", CheckpointPoolSpec((ce, attn)), ())
    if k == 2:
        assert remat.recompute_pair_ops == {"l0.moe"}
        verify_backward_bindings(graph, remat, without_pair)
        for slot in (ce, attn):
            with pytest.raises(VerificationError, match="missing checkpoint slot"):
                verify_backward_bindings(graph, remat, BackwardPlan("moe", CheckpointPoolSpec((slot,)), ()))
        return
    assert not remat.recompute_pair_ops
    with pytest.raises(VerificationError, match="missing checkpoint slot"):
        verify_backward_bindings(graph, remat, without_pair)
    gu = next(t for b in graph.backward_ops for t in b.saved_residuals if t.name.endswith(".moe_gu"))
    view = CheckpointViewSpec(gu, 128)
    packed = replace(moe, name="internal.l0.moe", shape=(moe.nbytes // 2,), views=(view,))
    for bad in (moe, replace(packed, views=()), replace(packed, views=(replace(view, offset_bytes=moe.nbytes),)),
                replace(packed, views=(replace(view, tensor=replace(gu, shape=(1,), strides=())),))):
        with pytest.raises(VerificationError):
            verify_backward_bindings(graph, remat, BackwardPlan("moe", CheckpointPoolSpec((ce, bad, attn)), ()))
    verify_backward_bindings(graph, remat, BackwardPlan("moe", CheckpointPoolSpec((ce, packed, attn)), ()))


@pytest.mark.parametrize("change", [
    dict(uses_rcb=True), dict(wipe_on_exit=False), dict(reduce_spec=CanonicalMTreeSpec(64)),
    dict(epilogues=(replace(FusedRoPEBwd, saved_residuals=("x",)),)),
    dict(epilogues=(replace(FusedSwiGLUBwd, regen_fence="f32"),)),
    dict(dual_dx_dw_decisions=(replace(TPU, split_k=2),)),
])
def test_invalid_backward_plan(change):
    with pytest.raises(VerificationError):
        verify_backward_plan(replace(PLAN, **change))
