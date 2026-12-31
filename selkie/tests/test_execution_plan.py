"""CPU checks for whole-round capture, replay safety and the host/device ABI."""
import ast
from dataclasses import replace
from pathlib import Path
import struct

import pytest

from selkie.backends.base import EpisodeSession, RoundRunner
from selkie.contracts import VerificationError
from selkie.ir import AccessMode, ModelSpec, StateSlot
from selkie.lower import execution_plan as ep
from selkie.lower.execution_plan import (
    BarrierKind, BufferBinding, BufferSlot, CopyNode, EpochStep, FillNode,
    KernelArtifactRef, LaunchNode, RoundControlBlock, StorageClass,
    build_execution_plan, compute_plan_digest, make_rcb, verify_execution_plan,
)
from selkie.lower.plan import lower
from selkie.tests.test_dag_acyclic import GPU, _imports
from selkie.verifier import verify_static_isolation, verify_execution_plan_static_isolation


def test_rcb_binary_layout():
    assert (ep.RCB_SIZE, ep.RCB_ALIGN, ep.RCB_BUFFER_INDEX, ep.MAX_DATA_BINDINGS) == (256, 128, 30, 30)
    assert (ep.RCB_FLAG_COUPLED, ep.RCB_FLAG_LOGITS, ep.RCB_FLAG_DRAFT_ENABLED) == (1, 2, 4)
    assert (ep.RCB_INACTIVE_TOKEN, ep.RCB_INACTIVE_ANC) == (-1, -2)
    assert struct.calcsize(ep.RCB_STRUCT_FORMAT) == 256
    pos, seed, epoch = 2**40 + 1029, 2**63 + 3, 2**48 + 9
    rcb = make_rcb(pos=pos, seed=seed, ltw_epoch=epoch, active_M=3, bucket_M=4,
                   tree_depth=2, conv_cursor=1, kv_span=2048, flash_splits=32, flags=7,
                   max_ctx=4096, tokens=(97, 98, 99), anc=(-1, 0, 1),
                   row_pos=(1029, 1030, 1031), tree_mask=(1, 3, 7))
    raw = rcb.pack()
    assert isinstance(raw, bytes) and len(raw) == 256
    assert struct.unpack_from("<3Q", raw, 0) == (pos, seed, epoch)
    assert struct.unpack_from("<10I", raw, 24) == (3, 4, 2, 1, 5, 2048, 32, 7, 4096, 0)
    assert struct.unpack_from("<8i", raw, 64) == (97, 98, 99) + (-1,) * 5
    assert struct.unpack_from("<8i", raw, 96) == (-1, 0, 1) + (-2,) * 5
    assert struct.unpack_from("<8I", raw, 128) == (1029, 1030, 1031) + (0,) * 5
    assert struct.unpack_from("<8H", raw, 160) == (1, 3, 7) + (0,) * 5
    assert raw[176:] == bytes(80)
    assert RoundControlBlock.unpack(raw) == rcb
    with pytest.raises(ValueError):
        RoundControlBlock.unpack(raw[:-1] + b"\x01")


@pytest.mark.parametrize("active,bucket", [(0, 1), (5, 4), (1, 2), (8, 16)])
def test_rcb_invalid_width(active, bucket):
    with pytest.raises(ValueError):
        RoundControlBlock(active_M=active, bucket_M=bucket).pack()


@pytest.mark.parametrize("change", [
    dict(seed=2**64), dict(pos=-1), dict(kv_span=2**32),
    dict(tokens=(2**31,) + (-1,) * 7), dict(tree_mask=(65536,) + (0,) * 7),
])
def test_rcb_integer_overflow(change):
    with pytest.raises(ValueError):
        RoundControlBlock(**change).pack()


@pytest.mark.parametrize("field", ["tokens", "anc"])
def test_rcb_inactive_rows(field):
    rcb = make_rcb(active_M=1, bucket_M=8, tokens=(7,), anc=(-1,), row_pos=(8,), tree_mask=(1,))
    with pytest.raises(ValueError):
        replace(rcb, **{field: getattr(rcb, field)[:-1] + (1,)}).pack()


def test_rcb_factory_discards_stale_rows():
    rcb = make_rcb(active_M=1, bucket_M=8, tokens=(1, 2), anc=(-1, 0),
                   row_pos=(8, 9), tree_mask=(1, 3))
    assert rcb.tokens == (1,) + (-1,) * 7
    assert rcb.anc == (-1,) + (-2,) * 7
    assert rcb.row_pos == (8,) + (0,) * 7
    assert rcb.tree_mask == (1,) + (0,) * 7


@pytest.mark.parametrize("size", [255, 257])
def test_rcb_rejects_wrong_size(size):
    with pytest.raises(ValueError):
        RoundControlBlock.unpack(bytes(size))


RCB, OUT, WEIGHT, STATE, TEMP, RING, SLAB = range(7)
SLOTS = (
    BufferSlot(RCB, "rcb", StorageClass.CTRL_IO, 256),
    BufferSlot(OUT, "out", StorageClass.CTRL_IO, 128),
    BufferSlot(WEIGHT, "weights", StorageClass.WEIGHT_RO, 256, wipe_on_exit=False),
    BufferSlot(STATE, "state", StorageClass.EPISODE_RW, 256),
    BufferSlot(TEMP, "temp", StorageClass.SCRATCH_TEMP, 256),
    BufferSlot(RING, "ring", StorageClass.CTRL_IO, 1024),
)
COUNTERS = BufferSlot(SLAB, "slab", StorageClass.LTW_SLAB, 256)
READ, WRITE, ATOMIC = AccessMode.READ, AccessMode.WRITE, AccessMode.ATOMIC_ADD


def _launch(name, *bindings, groups=1):
    return LaunchNode(name, name, (groups, 1, 1), (32, 1, 1), 0, bindings)


def _epoch(index, *ops):
    return EpochStep(index, len(ops) > 1, BarrierKind.NONE, (), ops)


def _build(*epochs, slab=False, **kwargs):
    kernels = tuple(KernelArtifactRef(op.kernel_id, op.kernel_id, op.kernel_id,
                                      support_icb=op.kernel_id != "direct")
                    for epoch in epochs for op in epoch.ops if isinstance(op, LaunchNode))
    return build_execution_plan(8, SLOTS + ((COUNTERS,) if slab else ()), epochs, kernels,
                                rcb_slot=RCB, out_slot=OUT, ltw_slab_slot=SLAB if slab else -1,
                                **kwargs)


def _check_modified(plan, **changes):
    """Keep the digest valid so each rejection exercises the intended invariant."""
    modified = replace(plan, **changes)
    verify_execution_plan(replace(modified, plan_digest=compute_plan_digest(modified)))


CHILD = _launch("child_logits", BufferBinding(0, WEIGHT, 0, READ),
                BufferBinding(1, TEMP, 0, WRITE), BufferBinding(2, SLAB, 0, ATOMIC), groups=8)
HEAD = _launch("lm_head", BufferBinding(0, WEIGHT, 0, READ),
               BufferBinding(1, STATE, 0, WRITE), BufferBinding(2, SLAB, 128, ATOMIC), groups=3126)
OUTPUT = _launch("direct", BufferBinding(0, STATE, 0, READ),
                 BufferBinding(1, TEMP, 0, READ), BufferBinding(2, OUT, 0, WRITE))


@pytest.fixture
def hybrid():
    state = StateSlot("state", (64,), "float32", "recurrent", "episode", "overwrite")
    physical = lower(ModelSpec("test", 128, 64, 1, 4096, 8, (), (state,), (), (), ()))
    return _build(_epoch(0, FillNode("clear", SLAB, 0, 256)),
                  _epoch(1, HEAD, CHILD), _epoch(2, OUTPUT), slab=True, physical=physical)


def test_hybrid_plan(hybrid):
    verify_execution_plan(hybrid)
    verify_execution_plan_static_isolation(hybrid)
    proof = verify_static_isolation(hybrid.physical.model, hybrid.physical)
    assert proof.wipe_manifest == (("state", 0, 256),)
    assert set(hybrid.wipe_slots) == {RCB, OUT, STATE, TEMP, RING, SLAB}
    assert [s.kind for s in hybrid.segments] == ["blit", "icb", "direct"]
    assert [e.pre_barrier for e in hybrid.epochs] == [
        BarrierKind.NONE, BarrierKind.BLIT_TO_DISPATCH, BarrierKind.DEVICE_RAW]
    assert hybrid.plan_digest == compute_plan_digest(hybrid)


def test_concurrent_order(hybrid):
    assert ep.order_concurrent_ops((HEAD, CHILD)) == (CHILD, HEAD)
    clear, pair, output = hybrid.epochs
    assert pair.ops == (CHILD, HEAD)
    with pytest.raises(VerificationError):
        _check_modified(hybrid, epochs=(clear, replace(pair, ops=(HEAD, CHILD)), output))


@pytest.mark.parametrize("binding", [
    BufferBinding(1, TEMP, 0, WRITE),  # Siblings write the same scratch.
    BufferBinding(2, SLAB, 0, ATOMIC),  # Siblings share a counter line.
    BufferBinding(2, SLAB, 64, ATOMIC),
    BufferBinding(2, SLAB, 256, ATOMIC),
    BufferBinding(2, SLAB, 128, ATOMIC, 64),
])
def test_concurrent_conflicts_and_counter_bounds(hybrid, binding):
    clear, pair, output = hybrid.epochs
    bindings = tuple(binding if b.arg_index == binding.arg_index else b for b in HEAD.bindings)
    pair = replace(pair, ops=(CHILD, replace(HEAD, bindings=bindings)))
    with pytest.raises(VerificationError):
        _check_modified(hybrid, epochs=(clear, pair, output))


def test_missing_ltw_prologue():
    with pytest.raises(VerificationError):
        verify_execution_plan(_build(_epoch(0, CHILD, HEAD), _epoch(1, OUTPUT), slab=True))


def test_non_icb_kernel_in_icb(hybrid):
    kernels = tuple(replace(k, support_icb=False) if k.kernel_id == "lm_head" else k
                    for k in hybrid.kernels)
    with pytest.raises(VerificationError):
        _check_modified(hybrid, kernels=kernels)


def test_direct_fallback(hybrid):
    direct = _build(*hybrid.epochs, slab=True, physical=hybrid.physical, force_direct=True)
    verify_execution_plan(direct)
    assert [s.kind for s in direct.segments] == ["blit", "direct"]
    assert direct.epochs == hybrid.epochs
    assert direct.plan_digest != hybrid.plan_digest


@pytest.mark.parametrize("add_weight", [False, True])
def test_incorrect_wipe_manifest(hybrid, add_weight):
    missing = tuple(i for i in hybrid.wipe_slots if i != RING)
    extra = tuple(sorted(hybrid.wipe_slots + (WEIGHT,)))
    with pytest.raises(VerificationError):
        _check_modified(hybrid, wipe_slots=extra if add_weight else missing)


@pytest.mark.parametrize("change", [dict(nbytes=128), dict(name="unrelated")])
def test_missing_or_undersized_physical_allocation(hybrid, change):
    slots = tuple(replace(s, **change) if s.slot_id == STATE else s for s in hybrid.slots)
    with pytest.raises(VerificationError):
        _check_modified(hybrid, slots=slots)


@pytest.mark.parametrize("change", [dict(persistent_handles=(1,)), dict(wipe_manifest=())])
def test_recheck_physical_proof(hybrid, change):
    changed = replace(hybrid, physical=replace(hybrid.physical, **change))
    assert compute_plan_digest(changed) == hybrid.plan_digest
    with pytest.raises(VerificationError):
        verify_execution_plan(changed)


def test_stale_digest(hybrid):
    changed = replace(hybrid, slots=(replace(hybrid.slots[0], name="live"), *hybrid.slots[1:]))
    assert compute_plan_digest(changed) != hybrid.plan_digest
    with pytest.raises(VerificationError):
        verify_execution_plan(changed)


@pytest.mark.parametrize("binding", [
    BufferBinding(0, WEIGHT, 0, WRITE),
    BufferBinding(30, STATE, 0, READ),
    BufferBinding(0, STATE, 256, READ),
    BufferBinding(0, STATE, 128, READ, 129),
    BufferBinding(0, STATE, 0, WRITE, -1),
    BufferBinding(0, STATE, 0, WRITE, 1.5),
    BufferBinding(0, STATE, 0, WRITE, False),
])
def test_invalid_binding(binding):
    op = _launch("commit", binding, BufferBinding(1, OUT, 0, WRITE))
    with pytest.raises(VerificationError):
        verify_execution_plan(_build(_epoch(0, op)))


@pytest.mark.parametrize("before,after,required", [
    (WRITE, READ, BarrierKind.DEVICE_RAW),
    (WRITE, WRITE, BarrierKind.DEVICE_RAW),
    (READ, WRITE, BarrierKind.EXEC_WAR),
    (READ, READ, BarrierKind.NONE),
])
def test_byte_ranges_concurrent_and_serial(before, after, required):
    first = _launch("first", BufferBinding(0, STATE, 32, before, 64))
    # The legacy zero length covers [96, 256), touching the end of the first range.
    adjacent = _launch("last", BufferBinding(0, STATE, 96, after))
    concurrent = _build(_epoch(0, first, adjacent))
    serial = _build(_epoch(0, first), _epoch(1, adjacent))
    assert serial.epochs[1].pre_barrier is BarrierKind.NONE
    wider = _launch("first", BufferBinding(0, STATE, 32, before, 65))
    plan = _build(_epoch(0, wider), _epoch(1, adjacent))
    assert plan.epochs[1].pre_barrier is required
    changed = replace(concurrent.epochs[0], ops=(wider, adjacent))
    assert compute_plan_digest(replace(concurrent, epochs=(changed,))) != concurrent.plan_digest
    if required is BarrierKind.NONE:
        _check_modified(concurrent, epochs=(changed,))
    else:
        assert plan.epochs[1].barrier_slots == (STATE,)
        with pytest.raises(VerificationError, match="conflicting concurrent"):
            _check_modified(concurrent, epochs=(changed,))
        with pytest.raises(VerificationError, match="hazard"):
            _check_modified(serial, epochs=(plan.epochs[0], serial.epochs[1]))


def test_keep_disjoint_outstanding_writes_and_legacy_tail():
    epochs = (
        _epoch(0, _launch("tail", BufferBinding(0, TEMP, 160, WRITE))),
        _epoch(1, _launch("head", BufferBinding(0, TEMP, 0, WRITE, 32))),
        _epoch(2, _launch("gap", BufferBinding(0, TEMP, 32, READ, 128))),
        _epoch(3, _launch("end", BufferBinding(0, TEMP, 255, READ, 1))),
    )
    assert [e.pre_barrier for e in _build(*epochs).epochs] == [
        BarrierKind.NONE, BarrierKind.NONE, BarrierKind.NONE, BarrierKind.DEVICE_RAW]


def test_atomic_default_is_one_counter_line():
    clear = _epoch(0, FillNode("clear", SLAB, 0, 256))
    first = _launch("first", BufferBinding(0, SLAB, 0, ATOMIC))
    next_line = _launch("next", BufferBinding(0, SLAB, 128, ATOMIC, 128))
    plan = _build(clear, _epoch(1, first), _epoch(2, next_line), slab=True)
    assert plan.epochs[2].pre_barrier is BarrierKind.NONE
    read = _launch("read", BufferBinding(0, SLAB, 127, READ, 1))
    with pytest.raises(VerificationError, match="conflicting concurrent"):
        _build(clear, _epoch(1, first, read), slab=True)


@pytest.mark.parametrize("before,after,required", [
    (WRITE, READ, BarrierKind.DEVICE_RAW),
    (WRITE, WRITE, BarrierKind.DEVICE_RAW),
    (READ, WRITE, BarrierKind.EXEC_WAR),
])
@pytest.mark.parametrize("intervening", [False, True])
def test_hazards(before, after, required, intervening):
    epochs = [_epoch(0, _launch("first", BufferBinding(0, STATE, 0, before)))]
    if intervening:
        epochs.append(_epoch(1, _launch("independent", BufferBinding(0, TEMP, 0, WRITE))))
    last = _launch("last", BufferBinding(0, STATE, 0, after), BufferBinding(1, OUT, 0, WRITE))
    epochs.append(_epoch(len(epochs), last))
    plan = _build(*epochs)
    assert plan.epochs[-1].pre_barrier is required
    assert plan.epochs[-1].barrier_slots == (STATE,)
    verify_execution_plan(_build(*plan.epochs, auto_barriers=False))
    with pytest.raises(VerificationError):
        verify_execution_plan(_build(*epochs, auto_barriers=False))
    if before is WRITE:
        epochs[-1] = replace(epochs[-1], pre_barrier=BarrierKind.EXEC_WAR, barrier_slots=(STATE,))
        with pytest.raises(VerificationError):
            verify_execution_plan(_build(*epochs, auto_barriers=False))


@pytest.mark.parametrize("access", [READ, WRITE])
def test_pdl_visibility_is_local_to_one_opted_in_dispatch(access):
    ordinary = _epoch(0, _launch("producer", BufferBinding(0, TEMP, 0, WRITE)))
    producer = _epoch(0, replace(_launch("producer", BufferBinding(0, TEMP, 0, WRITE)), pdl_overlap=True))
    consumer = replace(_launch("consumer", BufferBinding(0, TEMP, 0, access)), pdl_overlap=True)
    step = replace(_epoch(1, consumer), pre_barrier=BarrierKind.PDL_OVERLAP)
    with pytest.raises(VerificationError, match="device visibility"):
        _build(ordinary, step, auto_barriers=False)
    sibling = replace(_launch("sibling", BufferBinding(0, STATE, 0, WRITE)), pdl_overlap=True)
    for bad in (replace(step, ops=(replace(consumer, pdl_overlap=False),)),
                replace(step, concurrent=True, ops=(consumer, sibling))):
        with pytest.raises(VerificationError, match="device visibility"):
            _build(producer, bad, auto_barriers=False)
    if access is WRITE:
        with pytest.raises(VerificationError, match="device visibility"):
            _build(producer, step, auto_barriers=False)
        step = replace(step, pre_barrier=BarrierKind.DEVICE_RAW)
    plan = _build(producer, step, auto_barriers=False)
    assert plan.epochs[1].pre_barrier is step.pre_barrier
    later = _epoch(2, _launch("later", BufferBinding(0, TEMP, 0, READ)))
    assert _build(producer, step, later).epochs[-1].pre_barrier is BarrierKind.DEVICE_RAW


@pytest.mark.parametrize("blit,access", [
    (FillNode("clear", TEMP, 0, 128), READ),
    (CopyNode("copy", TEMP, 0, RING, 0, 128), WRITE),
])
def test_pdl_does_not_fence_blits(blit, access):
    consumer = replace(_launch("consumer", BufferBinding(0, TEMP, 0, access)), pdl_overlap=True)
    step = replace(_epoch(1, consumer), pre_barrier=BarrierKind.PDL_OVERLAP)
    with pytest.raises(VerificationError, match="BLIT_TO_DISPATCH"):
        _build(_epoch(0, blit), step)
    producer = _epoch(0, _launch("producer", BufferBinding(0, TEMP, 0, WRITE)))
    with pytest.raises(VerificationError, match="device visibility"):
        _build(producer, replace(_epoch(1, blit), pre_barrier=BarrierKind.PDL_OVERLAP))


def test_staged_rcb_requires_visibility_even_without_explicit_binding():
    stage = _epoch(0, CopyNode("stage", RING, 768, RCB, 0, 256))
    commit = _epoch(1, _launch("commit", BufferBinding(0, OUT, 0, WRITE)))
    plan = _build(stage, commit)
    assert plan.epochs[1].pre_barrier is BarrierKind.BLIT_TO_DISPATCH
    assert plan.epochs[1].barrier_slots == (RCB,)
    with pytest.raises(VerificationError):
        verify_execution_plan(_build(stage, commit, auto_barriers=False))


@pytest.mark.parametrize("op", [
    FillNode("fill", WEIGHT, 0, 128),
    CopyNode("overlap", RING, 0, RING, 128, 256),
    CopyNode("overrun", RING, 896, RCB, 0, 256),
])
def test_invalid_blit(op):
    with pytest.raises(VerificationError):
        _build(_epoch(0, op), _epoch(1, OUTPUT))


def test_blit_fence_splits_compute_spans():
    stage = CopyNode("stage", RING, 0, RCB, 0, 256)
    independent = replace(_launch("early", BufferBinding(0, TEMP, 0, WRITE)), uses_rcb=False)
    read_rcb = _launch("late", BufferBinding(0, OUT, 0, WRITE))
    plan = _build(_epoch(0, stage), _epoch(1, independent), _epoch(2, read_rcb))
    assert plan.segments == (ep.SegmentSpan("blit", 0, 1), ep.SegmentSpan("icb", 1, 2),
                             ep.SegmentSpan("icb", 2, 3))
    with pytest.raises(VerificationError):
        _check_modified(plan, segments=(plan.segments[0], ep.SegmentSpan("icb", 1, 3)))


def test_dispatch_threads_requires_direct():
    op = replace(_launch("tail", BufferBinding(0, OUT, 0, WRITE)), dispatch_threads=True)
    plan = _build(_epoch(0, op))
    assert plan.segments == (ep.SegmentSpan("direct", 0, 1),)
    with pytest.raises(VerificationError):
        _check_modified(plan, segments=(ep.SegmentSpan("icb", 0, 1),))


def test_round_protocols_are_structural():
    class Session:
        def submit(self, bucket_m, rcb, *, sync=True, profile=False): ...
        def wait(self, ticket): ...
        def read_output(self): ...

    class Runner:
        def compile_buckets(self, plans, *, mode="hybrid_icb4"): ...
        def open_episode(self, compiled, bindings): ...
        def close_episode(self, session): ...

    assert isinstance(Session(), EpisodeSession) and not isinstance(Runner(), EpisodeSession)
    assert isinstance(Runner(), RoundRunner) and not isinstance(Session(), RoundRunner)


def test_execution_plan_is_sdk_free():
    path = Path(ep.__file__)
    tree = ast.parse(path.read_text(), filename=str(path))
    forbidden = GPU | {"objc", "Metal", "_selkie_mtl4"}
    for line, target in _imports(tree, ep.__package__):
        assert forbidden.isdisjoint(target.split(".")), f"{path}:{line} imports {target}"


def test_reject_nonconcurrent_multi_launch_and_conflicting_blits():
    a = _launch("a", BufferBinding(0, TEMP, 0, WRITE))
    b = _launch("b", BufferBinding(0, TEMP, 0, READ), BufferBinding(1, OUT, 0, WRITE))
    with pytest.raises(VerificationError, match="nonconcurrent"):
        _build(ep.EpochStep(0, False, BarrierKind.NONE, (), (a, b)))
    f1 = FillNode("f1", TEMP, 0, 128)
    c1 = CopyNode("c1", TEMP, 0, OUT, 0, 128)
    with pytest.raises(VerificationError, match="conflicting blit"):
        _build(ep.EpochStep(0, False, BarrierKind.NONE, (), (f1, c1)), _epoch(1, OUTPUT))


def test_blit_ranges_in_one_epoch_and_across_stages():
    copy = CopyNode("copy", TEMP, 64, STATE, 128, 64)
    fill = FillNode("fill", TEMP, 0, 64)
    another = CopyNode("another", TEMP, 64, STATE, 192, 64)
    epoch = EpochStep(0, False, BarrierKind.NONE, (), (copy, fill, another))
    _build(epoch)
    for conflict in (replace(fill, nbytes=65), replace(another, dst_off=191)):
        with pytest.raises(VerificationError, match="conflicting blit"):
            _build(replace(epoch, ops=(copy, conflict)))
    gap = _launch("gap", BufferBinding(0, TEMP, 128, WRITE, 8),
                  BufferBinding(1, STATE, 64, READ, 64))
    overlap = _launch("overlap", BufferBinding(0, TEMP, 127, WRITE, 1),
                      BufferBinding(1, STATE, 128, READ, 1))
    plan = _build(epoch, _epoch(1, gap), _epoch(2, overlap))
    assert plan.epochs[1].pre_barrier is BarrierKind.NONE
    assert plan.epochs[2].pre_barrier is BarrierKind.BLIT_TO_DISPATCH
    assert plan.epochs[2].barrier_slots == (STATE, TEMP)
    plan = _build(_epoch(0, gap), _epoch(1, copy), _epoch(2, fill))
    assert all(e.pre_barrier is BarrierKind.NONE for e in plan.epochs)
    assert _build(_epoch(0, overlap), _epoch(1, copy)).epochs[1].pre_barrier is BarrierKind.DEVICE_RAW
    assert _build(_epoch(0, copy), _epoch(1, replace(fill, nbytes=65))).epochs[1].pre_barrier is BarrierKind.EXEC_WAR


def test_ltw_slot_requires_declared_slab_and_bounded_counter():
    slots = SLOTS + (COUNTERS,)
    op_ok = _launch("atomic_ok", BufferBinding(0, SLAB, 0, ATOMIC))
    op_oob = _launch("atomic_oob", BufferBinding(0, SLAB, 192, ATOMIC))
    k_ok = KernelArtifactRef(op_ok.kernel_id, op_ok.kernel_id, op_ok.kernel_id)
    with pytest.raises(VerificationError, match="LTW"):
        ep.build_execution_plan(1, slots, (_epoch(0, FillNode("clr", SLAB, 0, 256)), _epoch(1, op_ok)),
                                (k_ok,), rcb_slot=RCB, out_slot=OUT, ltw_slab_slot=-1)
    with pytest.raises(VerificationError, match="out-of-bounds|unaligned"):
        _build(_epoch(0, FillNode("clr", SLAB, 0, 256)), _epoch(1, op_oob), slab=True)
    # Mixed blit+compute dependency requires BLIT_TO_DISPATCH (fencing both stages in runtime).
    f_b = FillNode("fill_b", RING, 0, 128)
    w_a = replace(_launch("write_a", BufferBinding(0, TEMP, 0, WRITE)), uses_rcb=False)
    r_ab = replace(_launch("read_ab", BufferBinding(0, TEMP, 0, READ), BufferBinding(1, RING, 0, READ),
                           BufferBinding(2, OUT, 0, WRITE)), uses_rcb=False)
    plan = _build(_epoch(0, f_b), _epoch(1, w_a), _epoch(2, r_ab))
    assert plan.epochs[2].pre_barrier is BarrierKind.BLIT_TO_DISPATCH


@pytest.mark.parametrize("first,second,barrier", [
    (WRITE, READ, BarrierKind.DEVICE_RAW), (READ, WRITE, BarrierKind.EXEC_WAR)])
def test_blit_read_war_and_stage_scoped_retirement(first, second, barrier):
    # Blit copy A->B followed by compute overwriting A must use BLIT_TO_DISPATCH,
    # not EXEC_WAR (which fences MTLStageDispatch only), even across an intervening
    # compute barrier on unrelated slots.
    copy_ab = CopyNode("copy_ab", STATE, 0, RING, 0, 128)
    a = replace(_launch("a", BufferBinding(0, TEMP, 0, first)), uses_rcb=False)
    b = replace(_launch("b", BufferBinding(0, TEMP, 0, second)), uses_rcb=False)
    overwrite_a = replace(_launch("overwrite_a", BufferBinding(0, STATE, 0, WRITE),
                                  BufferBinding(1, OUT, 0, WRITE)), uses_rcb=False)
    plan = _build(_epoch(0, copy_ab), _epoch(1, a), _epoch(2, b), _epoch(3, overwrite_a))
    assert plan.epochs[2].pre_barrier is barrier
    assert plan.epochs[3].pre_barrier is BarrierKind.BLIT_TO_DISPATCH
    verify_execution_plan(_build(*plan.epochs, auto_barriers=False))
    for bad_kind in (BarrierKind.NONE, BarrierKind.EXEC_WAR, BarrierKind.DEVICE_RAW):
        bad_epochs = list(plan.epochs)
        bad_epochs[3] = replace(bad_epochs[3], pre_barrier=bad_kind, barrier_slots=(STATE,))
        with pytest.raises(VerificationError, match="BLIT_TO_DISPATCH"):
            verify_execution_plan(_build(*bad_epochs, auto_barriers=False))


def test_blit_to_blit_device_raw_does_not_retire_compute_blit_hazard():
    # 128-byte fill followed by 64-byte overwrite (blit->blit DEVICE_RAW) followed by
    # a compute dispatch reading the untouched [64, 128) half MUST still emit BLIT_TO_DISPATCH.
    fill_full = FillNode("fill_full", TEMP, 0, 128, 1)
    fill_low = FillNode("fill_low", TEMP, 0, 64, 2)
    read_high = replace(_launch("read_high", BufferBinding(0, TEMP, 64, READ, 64),
                                BufferBinding(1, OUT, 0, WRITE)), uses_rcb=False)
    plan = _build(_epoch(0, fill_full), _epoch(1, fill_low), _epoch(2, read_high))
    assert plan.epochs[1].pre_barrier is BarrierKind.DEVICE_RAW
    assert plan.epochs[2].pre_barrier is BarrierKind.BLIT_TO_DISPATCH
    verify_execution_plan(_build(*plan.epochs, auto_barriers=False))
    for bad_kind in (BarrierKind.NONE, BarrierKind.EXEC_WAR, BarrierKind.DEVICE_RAW):
        bad_epochs = list(plan.epochs)
        bad_epochs[2] = replace(bad_epochs[2], pre_barrier=bad_kind, barrier_slots=(TEMP,))
        with pytest.raises(VerificationError, match="BLIT_TO_DISPATCH"):
            verify_execution_plan(_build(*bad_epochs, auto_barriers=False))


@pytest.mark.parametrize("first,second,expected", [
    (WRITE, READ, BarrierKind.DEVICE_RAW),
    (READ, WRITE, BarrierKind.EXEC_WAR),
])
def test_blit_fence_does_not_retire_dispatch_to_dispatch_hazard(first, second, expected):
    # Dispatch touches [0, 128), blit overwrites [0, 64) with a blit-only barrier,
    # then a second dispatch touches [64, 128). The blit-only barrier does not
    # synchronize dispatch->dispatch, so the final dispatch must still carry a fence.
    op1 = replace(_launch("op1", BufferBinding(0, TEMP, 0, first, 128)), uses_rcb=False)
    blit_low = FillNode("blit_low", TEMP, 0, 64, 1)
    op2 = replace(_launch("op2", BufferBinding(0, TEMP, 64, second, 64),
                          BufferBinding(1, OUT, 0, WRITE)), uses_rcb=False)
    plan = _build(_epoch(0, op1), _epoch(1, blit_low), _epoch(2, op2))
    assert plan.epochs[2].pre_barrier is expected
    verify_execution_plan(_build(*plan.epochs, auto_barriers=False))
    bad_epochs = list(plan.epochs)
    bad_epochs[2] = replace(bad_epochs[2], pre_barrier=BarrierKind.NONE, barrier_slots=())
    with pytest.raises(VerificationError):
        verify_execution_plan(_build(*bad_epochs, auto_barriers=False))


def test_buckets_reject_uninitialized_subrange_read_and_copyback():
    from selkie.backends.metal4.buckets import CapturedOp, capture_graph_to_execution_plan

    slots = (
        BufferSlot(0, "rcb", StorageClass.CTRL_IO, 256),
        BufferSlot(1, "out", StorageClass.CTRL_IO, 64),
        BufferSlot(2, "dst", StorageClass.EPISODE_RW, 64),
    )
    src = "kernel void k(device uint *a [[buffer(0)]]) { a[0] = 0u; }"
    w_lo = CapturedOp("w_lo", "k", "k", src, (1, 1, 1), (32, 1, 1), (), (("t", 0, 0, 4),),
                      uses_rcb=False, sibling_group="g")
    r_hi = CapturedOp("r_hi", "k", "k", src, (1, 1, 1), (32, 1, 1), (("t", 4, 0, 4),), (("out", 0, 1, 4),),
                      uses_rcb=False, sibling_group="g")
    with pytest.raises(VerificationError, match="temporary read before write"):
        capture_graph_to_execution_plan(1, (w_lo, r_hi), slots, {"t": 8}, rcb_slot=0, out_slot=1)
    with pytest.raises(VerificationError, match="unwritten copyback temporary"):
        capture_graph_to_execution_plan(1, (w_lo,), slots, {"t": 8}, rcb_slot=0, out_slot=1,
                                        copybacks=(("t", "dst", 0),))
