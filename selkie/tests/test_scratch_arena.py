"""Relocation equivalence checks and the full portable 16-layer audit."""
from dataclasses import replace

import pytest

from selkie.dsl import DeploymentOverlay, WorkWindow
from selkie.ir import AccessMode, ModelSpec, StateSlot
from selkie.lower.dsl import _metal_tape, lower_overlay_to_target
from selkie.lower.execution_ir import (
    BarrierKind, BoundedConditional, BufferBinding, BufferSlot, ByteSpan, CopyNode, EpochStep,
    FillNode, KernelArtifactRef, LaunchNode, PartitionProof, StorageClass, expand_binding_effects,
)
from selkie.lower.execution_plan import WipeContract, build_execution_plan, verify_execution_plan
from selkie.lower.plan import lower
from selkie.lower.scratch_arena import (
    ScratchArenaPlanner, _check_relocation, _lifetimes, logical_storage_witness,
)
from selkie.model_sim import resolve_profile
from selkie.models import llama3_8b


TEMP = StorageClass.SCRATCH_TEMP
RAW = BarrierKind.DEVICE_RAW
NONE = BarrierKind.NONE
READ, WRITE = AccessMode.READ, AccessMode.WRITE
CONTROLS = (BufferSlot(0, "rcb", StorageClass.CTRL_IO, 256),
            BufferSlot(1, "out", StorageClass.CTRL_IO, 128))


def _launch(name, slot, mode=WRITE, offset=0, spans=(), **kwargs):
    b = BufferBinding(0, slot, offset, mode, spans=spans)
    return LaunchNode(name, "k", (1, 1, 1), (32, 1, 1), 0, (b,), **kwargs)


def _plan(*steps, sizes=(256, 256), extra=(), physical=None, slab=-1):
    slots = CONTROLS + tuple(BufferSlot(i, f"tmp{i}", TEMP, size)
                             for i, size in enumerate(sizes, 2)) + extra
    epochs = tuple(EpochStep(i, len(ops) > 1, barrier, (), tuple(ops))
                   for i, (barrier, *ops) in enumerate(steps))
    return build_execution_plan(1, slots, epochs, (KernelArtifactRef("k", "k", "k"),),
                                rcb_slot=0, out_slot=1, physical=physical, ltw_slab_slot=slab,
                                cache_line_bytes=128)


def test_llama_16_portable_receipt():
    model = llama3_8b(layers=16)
    profile = resolve_profile("m5_ultra_80c")
    overlay = DeploymentOverlay()
    original = _metal_tape(lower(model, profile), overlay, 8, 8, cache_line_bytes=128)
    scheduled = original.with_epochs(original.epochs, schedule_dag_opt=True)
    result = ScratchArenaPlanner.plan(scheduled)
    plan = result.plan
    assert result.applied and result.reserved_before == 23941152
    assert result.reserved_after <= 2800000 and result.live_lower_bound == 2641920
    assert len(result.bindings) == sum(s.storage is TEMP for s in original.slots) == 276
    assert sum(s.storage is TEMP for s in plan.slots) == 1
    barriers = sum(e.pre_barrier is not NONE for e in plan.epochs)
    assert len(plan.epochs) <= 198 and barriers <= 197
    verify_execution_plan(plan, cache_line_bytes=128)
    report = lower_overlay_to_target(model, overlay, profile)
    assert report.execution_plan == plan
    witness = logical_storage_witness(result)
    assert report.logical_storage_witness == witness
    assert len(set(witness)) == len(result.bindings)
    print(f"llama3_8b 16L scratch=276/{result.reserved_before}B -> 1/{result.reserved_after}B "
          f"reduction={100*(1-result.reserved_after/result.reserved_before):.4f}% "
          f"live_lower_bound={result.live_lower_bound}B epochs={len(plan.epochs)} "
          f"barrier_epochs={barriers} verify_execution_plan=PASS witnesses={len(witness)}")


def test_concurrent_spans_tail_and_wipe_slack():
    span = ByteSpan(8, 40, WRITE)
    plan = _plan((NONE, _launch("a", 2), _launch("b", 3, offset=16, spans=(span,))),
                 (RAW, _launch("c", 4)), sizes=(130, 128, 512))
    r = ScratchArenaPlanner.plan(plan)
    assert r.applied and r.reserved_after == 512
    arena, = (s for s in r.plan.slots if s.storage is TEMP)
    assert arena.wipe_on_exit and arena.slot_id in r.plan.wipe_slots
    a, b = (op.bindings[0] for op in r.plan.epochs[0].ops)
    assert (a.nbytes, b.byte_offset, b.nbytes, b.spans) == (130, 272, 112, (span,))
    assert expand_binding_effects(arena, b) == ((280, 312, WRITE, None),)
    verify_execution_plan(r.plan, cache_line_bytes=128)
    forged = (r.bindings[0], replace(r.bindings[1], byte_offset=0), r.bindings[2])
    with pytest.raises(ValueError, match="overlapping"):
        _check_relocation(plan, r.plan, _lifetimes(plan, 128), forged)
    with pytest.raises(ValueError, match="argument"):
        _check_relocation(plan, replace(r.plan, epochs=plan.epochs), _lifetimes(plan, 128), r.bindings)


def test_blits_rebase_both_endpoints_and_dense_slab():
    slab = BufferSlot(5, "slab", StorageClass.LTW_SLAB, 128)
    plan = _plan((NONE, FillNode("clear", 5, 0, 128)),
                 (NONE, FillNode("init", 2, 8, 64)),
                 (RAW, CopyNode("copy", 2, 8, 3, 16, 64)),
                 (RAW, CopyNode("save", 3, 16, 1, 0, 64)),
                 (RAW, FillNode("reuse", 4, 0, 512)), sizes=(128, 128, 512), extra=(slab,), slab=5)
    r = ScratchArenaPlanner.plan(plan)
    assert r.applied and r.plan.ltw_slab_slot == 2
    copy, = r.plan.epochs[2].ops
    assert (copy.src_slot, copy.dst_slot, copy.src_off, copy.dst_off) == (3, 3, 8, 144)
    assert r.plan.epochs[3].ops[0].src_off == 144
    assert r.plan.wipe_slots == (0, 1, 2, 3)
    verify_execution_plan(r.plan)


def test_fail_closed_and_barrier_budget():
    plan = _plan((NONE, _launch("a", 2)), (NONE, _launch("b", 3)))
    invalid = replace(plan, plan_digest="bad")
    assert ScratchArenaPlanner.plan(invalid).plan is invalid
    result = ScratchArenaPlanner.plan(plan)
    assert not result.applied and result.plan is plan and "barrier" in result.reason
    extra = ScratchArenaPlanner.plan(plan, max_extra_barriers=1)
    assert extra.applied and extra.plan.epochs[1].pre_barrier is RAW
    assert ScratchArenaPlanner.plan(extra.plan).plan is extra.plan
    contract = WipeContract(tuple((s.slot_id, 0, s.nbytes) for s in plan.slots), True, True)
    strict = ScratchArenaPlanner.plan(plan, verification=dict(strict_wipes=True, wipe_contract=contract),
                                      max_extra_barriers=1)
    assert strict.plan is plan and "external" in strict.reason
    window = WorkWindow("a", 0, 1, 1)
    sliced = _plan((NONE, _launch("a", 2, work_window=window)), (RAW, _launch("b", 3)))
    assert ScratchArenaPlanner.plan(sliced).plan is sliced


def test_alias_group_and_representative_pinned():
    states = tuple(StateSlot(n, (64,), "float32", "recurrent", "episode", "overwrite", "pool")
                   for n in ("a", "b"))
    physical = lower(ModelSpec("alias", 128, 64, 1, 4096, 8, (), states, (), (), ()))
    aliases = tuple(BufferSlot(i, s.name, TEMP, 256) for i, s in enumerate(states, 4))
    plan = _plan(*((RAW, _launch(str(i), i)) for i in range(2, 6)), extra=aliases, physical=physical)
    r = ScratchArenaPlanner.plan(plan)
    assert r.applied and {b.original_slot for b in r.bindings} == {2, 3}
    assert [s.name for s in r.plan.slots[2:4]] == ["a", "b"]


def test_pdl_history_across_blit_and_live_in():
    plan = _plan((NONE, _launch("old", 2)), (RAW, _launch("producer", 3, pdl_overlap=True)),
                 (BarrierKind.PDL_OVERLAP, _launch("consumer", 3, READ, pdl_overlap=True)),
                 (NONE, FillNode("clear", 1, 0, 64)),
                 (RAW, _launch("live_in", 4, READ)), (RAW, _launch("next", 5)),
                 sizes=(256, 256, 256, 256))
    r = ScratchArenaPlanner.plan(plan)
    assert r.applied and {b.original_slot for b in r.bindings} == {2, 5}
    assert r.plan.epochs[2].pre_barrier is BarrierKind.PDL_OVERLAP
    verify_execution_plan(r.plan)


def test_counter_and_read_only_prefix_stay_outside_arena():
    profile = resolve_profile("b200_sm100")
    slots = CONTROLS + (BufferSlot(2, "SHARED_PREFIX_RO", StorageClass.WEIGHT_RO, 256, wipe_on_exit=False),
                        BufferSlot(3, "a", TEMP, 256), BufferSlot(4, "b", TEMP, 256),
                        BufferSlot(5, "counter", TEMP, 128, dtype="uint32"))
    body = _launch("body", 2, READ, conditional=BoundedConditional("IF", 0, 1, 5))
    epochs = tuple(EpochStep(i, False, RAW, (), (op,)) for i, op in enumerate(
        (_launch("a", 3), _launch("b", 4), body)))
    tape = build_execution_plan(1, slots, epochs, (KernelArtifactRef("k", "k", "k"),),
                                rcb_slot=0, out_slot=1, profile=profile)
    opts = dict(profile=profile, shared_prefix_slots=(2,))
    r = ScratchArenaPlanner.plan(tape, verification=opts)
    assert r.applied and {b.original_slot for b in r.bindings} == {3, 4}
    assert r.plan.epochs[2].ops[0].conditional.counter_slot == 3
    assert r.plan.slots[3].name == "counter" and 2 not in r.plan.wipe_slots
    verify_execution_plan(r.plan, **opts)


def test_partition_witness_and_barrier_ids_follow_pinned_owner():
    proof = PartitionProof("parts", 4, 0, 256, 128, (0, 1), (0, 1), source_op_id="init")
    ops = tuple(_launch(f"part{i}", 4, spans=(ByteSpan(i*128, (i+1)*128, WRITE, ("parts", i)),))
                for i in range(2))
    base = _plan((NONE, _launch("a", 2)), (RAW, _launch("b", 3)), (RAW, _launch("init", 4)),
                 sizes=(256, 256, 256))
    epoch = EpochStep(3, True, RAW, (4,), ops, (proof,))
    tape = base.with_epochs((*base.epochs, epoch))
    r = ScratchArenaPlanner.plan(tape)
    assert r.applied and r.plan.epochs[-1].partition_proofs == (replace(proof, slot_id=2),)
    assert r.plan.epochs[-1].barrier_slots == (2,)
    verify_execution_plan(r.plan, cache_line_bytes=128)
