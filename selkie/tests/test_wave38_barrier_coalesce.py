"""CPU checks for programmatic dependencies and physical visibility cuts."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from selkie import ir
from selkie.lower import (
    barrier_coalesce as bc, dag_scheduler as dag, execution_plan as ep, micro_islands as mi, plan,
)
from .test_w35_dag_scheduler import (
    KERNELS, NONE, PDL, RAW, READ, SLOTS, WAR, WRITE, _build, _epoch, _op,
)
from .test_w37_scheduler import _partition_tape

BLIT = ep.BarrierKind.BLIT_TO_DISPATCH
CUDA = dict(backend="cuda_cute", arch="sm103", has_pdl=True)
PROOF = dict(src="a", dst="c", resources=((2, 0, 64),), producer_unconditional_trigger=True,
             consumer_dep_sync=True, exact_binding_provenance=True)


def _cut(i, op, kind=RAW):
    return replace(_epoch(i, op, barrier=kind), barrier_slots=(2,))


def _schedule(tape, **kwargs):
    result = bc.coalesce_boundaries(tape, **kwargs)
    report = bc.verify_coalesced_boundaries(tape, result)
    assert report["ok"] and report["hazard_violations"] == 0
    assert report["retained_boundaries"] == len(result.boundaries)
    return result


def _sequence(*ops):
    return _build(tuple(_epoch(i, op) for i, op in enumerate(ops)))


def test_scoped_pdl_preserves_real_witness_and_global_only():
    producer = _op("p", 128, pdl=True)
    consumer = replace(_op("c", access=READ, pdl=True), bindings=(
        ep.BufferBinding(0, 2, 0, READ, 192),))
    epochs = (_epoch(0, _op("left", 256)), _cut(1, _op("right", 384)),
              _epoch(2, _op("global", 512), barrier=WAR), _epoch(3, _op("ordinary")),
              _cut(4, producer), _epoch(5, consumer, barrier=PDL))
    result = dag.schedule_dag(epochs, SLOTS, preserve_pdl=True, cost_guided=False)
    assert result.dependencies[1] == ()
    assert result.epochs[0].concurrent and result.epochs[0].pre_barrier is NONE
    assert [e.pre_barrier for e in result.epochs] == [NONE, WAR, NONE, RAW, PDL]
    assert not result.epochs[1].barrier_slots
    dag.verify_dag_schedule(result.orig_ops, result.epochs, SLOTS, fixed_deps=result.dependencies)


def test_pdl_waiver_requires_stream_adjacency():
    a, c = _op("a", pdl=True), _op("c", access=READ, pdl=True)
    b = _op("b", 128)
    with pytest.raises(ValueError, match="missing device visibility or execution barrier"):
        dag.verify_dag_schedule((a, b, c), (_epoch(0, a), _epoch(1, b), _epoch(2, c, barrier=PDL)), SLOTS)
    dag.verify_dag_schedule((a, c), (_epoch(0, a), _epoch(1, c, barrier=PDL)), SLOTS)


@pytest.mark.parametrize("before", [READ, WRITE])
def test_adjacent_pdl_cannot_waive_war_or_waw(before):
    a, b = _op("a", access=before, pdl=True), _op("b", pdl=True)
    with pytest.raises(ValueError, match="missing device visibility"):
        dag.verify_dag_schedule((a, b), (_epoch(0, a), _epoch(1, b, barrier=PDL)), SLOTS)


def test_unrelated_scoped_cut_cannot_witness_pdl():
    epochs = (_epoch(0, _op("w")), replace(_cut(1, _op("p", 128, pdl=True)), barrier_slots=(1,)),
              _epoch(2, _op("d", access=READ, pdl=True), barrier=PDL))
    with pytest.raises(ValueError, match="missing device visibility"):
        dag.schedule_annotated_epochs(epochs, SLOTS, cost_guided=False)


def test_pdl_witness_for_later_op_in_group():
    epochs = (_epoch(0, _op("w")), _cut(1, _op("p", 128, pdl=True)),
              _epoch(2, _op("first", 256, pdl=True), _op("d", access=READ, pdl=True), barrier=PDL))
    result, _ = dag.schedule_annotated_epochs(epochs, SLOTS, cost_guided=False)
    assert [e.pre_barrier for e in result.epochs] == [NONE, RAW, PDL, NONE]


def test_slot_specific_witness_outranks_unrelated_cut_after_writer():
    epochs = (_epoch(0, _op("ordinary")),
              replace(_cut(1, _op("free", 256)), barrier_slots=(1,)),
              _cut(2, _op("producer", 128, pdl=True)),
              _epoch(3, _op("consumer", access=READ, pdl=True), barrier=PDL))
    result = dag.schedule_dag(epochs, SLOTS, cost_guided=False)
    assert result.dependencies[1] == () and result.epochs[0].concurrent
    assert [e.pre_barrier for e in result.epochs] == [NONE, RAW, PDL]
    dag.verify_dag_schedule(result.orig_ops, result.epochs, SLOTS)


def test_pdl_preserves_distinct_slot_witnesses_for_multi_slot_conflict():
    writer = replace(_op("w"), bindings=(
        ep.BufferBinding(0, 1, 0, WRITE, 64),
        ep.BufferBinding(1, 2, 0, WRITE, 64),
    ))
    consumer = replace(_op("c", pdl=True), bindings=(
        ep.BufferBinding(0, 1, 0, READ, 64),
        ep.BufferBinding(1, 2, 0, READ, 64),
    ))
    cut1 = replace(_epoch(1, _op("f1", 128), barrier=RAW), barrier_slots=(1,))
    cut2 = replace(_epoch(2, _op("f2", 256, pdl=True), barrier=RAW), barrier_slots=(2,))
    epochs = (_epoch(0, writer), cut1, cut2, _epoch(3, consumer, barrier=PDL))
    result = dag.schedule_dag(epochs, SLOTS, preserve_pdl=True, cost_guided=False)
    assert [e.pre_barrier for e in result.epochs] == [NONE, RAW, RAW, PDL]
    dag.verify_dag_schedule(result.orig_ops, result.epochs, SLOTS)


@pytest.mark.parametrize("kind,stages,visible", [
    (NONE, 0, False), (WAR, 1, False), (RAW, 1, True), (BLIT, 3, True), (PDL, 1, True)])
def test_metal_visibility(kind, stages, visible):
    spec = bc.metal4_visibility_for_barrier(kind)
    assert spec.after_stages == spec.before_stages == stages
    assert spec.device_visibility is visible
    assert bc.metal4_order_blit() == bc.MetalVisibilitySpec(3, 2, True, "MTL4VisibilityOptionDevice")


def test_metal_baseline_split_redundancy_and_global():
    tape = _build((_epoch(0, _op("a")), _cut(1, _op("b", access=READ)),
                   _cut(2, _op("c", access=READ)), _epoch(3, _op("d", 128), barrier=RAW)))
    result = _schedule(tape, backend="metal4")
    assert result.encoder_splits == 0 and result.diagnostics == ()
    assert result.original_external_barriers == 3 and result.coalesced_external_barriers == 2
    assert result.redundant_barriers == 1 and result.estimated_saving_us == 3.341
    split = _schedule(tape, backend="metal4", encoder_ids=(0, 0, 1, 1))
    assert split.encoder_splits == 1 and split.estimated_saving_us == pytest.approx(7.406)
    assert split.diagnostics[0].code == "encoder_split"
    assert _schedule(tape, backend="metal4", single_encoder_active=False).encoder_splits == 3
    assert _schedule(tape, backend="cuda").estimated_saving_us == 1.024
    with pytest.raises(ValueError, match="global"):
        bc.verify_coalesced_boundaries(tape, replace(result, boundaries=result.boundaries[:1]))


def test_ltw_clear_hoist_stops_at_prior_use():
    slots = (*SLOTS, ep.BufferSlot(3, "slab", ep.StorageClass.LTW_SLAB, 256))
    use = replace(_op("use"), bindings=(ep.BufferBinding(0, 3, 0, ep.AccessMode.ATOMIC_ADD),))
    clear = ep.FillNode("clear", 3, 0, 256)
    ops = _op("start"), clear, use, replace(clear, op_id="again")
    tape = ep.build_execution_plan(1, slots, tuple(_epoch(i, o) for i, o in enumerate(ops)), KERNELS,
                                   rcb_slot=0, out_slot=1, ltw_slab_slot=3)
    result = _schedule(tape, backend="metal4")
    assert [(c.op_id, c.hoisted_to) for c in result.hoisted_ltw_clears] == [("clear", 0)]
    assert [b.kind for b in result.boundaries] == [BLIT, BLIT]
    assert not _schedule(tape, backend="metal4", hoist_ltw_clears=False).hoisted_ltw_clears


def test_cuda_exact_pdl_keeps_producer_live():
    tape = _sequence(_op("a", pdl=True), _op("c", access=READ, pdl=True), _op("later", access=READ))
    result = _schedule(tape, pdl_proofs=(SimpleNamespace(**PROOF),), **CUDA)
    assert [b.kind for b in result.boundaries] == [PDL, RAW]
    assert result.pdl_decisions[0].eligible
    assert result.boundaries[1].predecessors == ("a",)


def test_engine_capabilities_bound_caller_claims():
    tape = _sequence(_op("a", pdl=True), _op("c", access=READ, pdl=True))
    for engine in (replace(mi.l4_sm89_profile(), has_pdl=True),
                   replace(mi.b300_sm103_profile(), has_pdl=False)):
        result = _schedule(tape, engine=engine, pdl_proofs=(PROOF,), **CUDA)
        assert result.boundaries[0].kind is RAW and not result.pdl_decisions[0].eligible
    hip = _schedule(tape, engine=mi.mi300x_gfx942_profile(), backend="hip",
                    allow_hip_cross_xcd_persistent=True, hip_cross_xcd_certified=True)
    assert not hip.hip_stream_plan.cross_xcd_persistent_enabled


def test_pdl_verifier_rechecks_arch():
    tape = _sequence(_op("a", pdl=True), _op("c", access=READ, pdl=True))
    result = _schedule(tape, pdl_proofs=(PROOF,), **CUDA)
    assert result.arch == "sm103"
    with pytest.raises(ValueError, match="unsupported PDL"):
        bc.verify_coalesced_boundaries(tape, replace(result, arch="sm89"))


@pytest.mark.parametrize("options,proof,reason", [
    (dict(arch="sm89"), {}, "UNSUPPORTED_ARCH"),
    (dict(has_pdl=False), {}, "NO_PDL"),
    (dict(explicit_dag=False), {}, "NOT_EXPLICIT_DAG"),
    (dict(preserve_pdl=False), {}, "COMPLETION_REQUIRED"),
    ({}, dict(resources=((2, 0, 32),)), "INEXACT_BYTE_COVERAGE"),
    ({}, dict(producer_unconditional_trigger=False), "MISSING_UNCONDITIONAL_TRIGGER"),
    ({}, dict(consumer_dep_sync=False), "MISSING_DEP_SYNC"),
    ({}, dict(exact_binding_provenance=False), "INEXACT_BINDING_PROVENANCE"),
    ({}, dict(resource_plan_digest="stale"), "INEXACT_BINDING_PROVENANCE"),
])
def test_pdl_gates(options, proof, reason):
    tape = _sequence(_op("a", pdl=True), _op("c", access=READ, pdl=True))
    result = _schedule(tape, pdl_proofs=({**PROOF, **proof},), **{**CUDA, **options})
    assert result.boundaries[0].kind is RAW and result.pdl_decisions[0].reason == reason


@pytest.mark.parametrize("source,consumer,kind,reason", [
    (_op("a", access=READ, pdl=True), _op("c", pdl=True), WAR, "NOT_PURE_RAW"),
    (_op("a", pdl=True), _op("c", pdl=True), RAW, "NOT_PURE_RAW"),
    (ep.FillNode("a", 2, 0, 64), _op("c", access=READ, pdl=True), BLIT, "TRANSFER"),
])
def test_completion_edges(source, consumer, kind, reason):
    result = _schedule(_sequence(source, consumer), pdl_proofs=(PROOF,), **CUDA)
    assert result.boundaries[0].kind is kind and result.pdl_decisions[0].reason == reason


def test_nonadjacent_pdl_injection_and_conditional_pin():
    a, c = _op("a", pdl=True), _op("c", access=READ, pdl=True)
    tape = _sequence(a, _op("b", 128), c)
    result = _schedule(tape, pdl_proofs=(PROOF,), **CUDA)
    assert result.pdl_decisions[0].reason == "NON_ADJACENT"
    fake = replace(result.boundaries[0], kind=PDL, device_visibility=False)
    with pytest.raises(ValueError, match="PDL"):
        bc.verify_coalesced_boundaries(tape, replace(result, boundaries=(fake,)))
    # Exercise conditional metadata without requiring a target runtime.
    body = replace(c, conditional=ep.BoundedConditional("IF", 0, 1, 3), pdl_overlap=False)
    tape = replace(tape, epochs=(_epoch(0, a), _epoch(1, body), _epoch(2, _op("later", 256))))
    result = _schedule(tape, pdl_proofs=(PROOF,), **CUDA)
    assert result.pdl_decisions[0].reason == "CONDITIONAL"
    assert [b.kind for b in result.boundaries] == [RAW, RAW]


def test_hip_serialization_fork_join_and_dominance():
    tape = _build((_epoch(0, _op("a", pdl=True)), _epoch(1, _op("c", access=READ, pdl=True), barrier=PDL),
                   _epoch(2, _op("d", 128), _op("e", 256)), _epoch(3, _op("f", 128, READ))))
    result = _schedule(tape, backend="rocm_hip")
    assert result.boundaries[0].kind is RAW
    assert result.hip_stream_plan == bc.HipStreamPlan(4, 2, 1, 2, 1, False, 1)
    refused = _schedule(tape, backend="hip", allow_hip_cross_xcd_persistent=True)
    assert not refused.hip_stream_plan.cross_xcd_persistent_enabled
    assert refused.diagnostics[0].code == "HIP_CROSS_XCD_UNCERTIFIED"
    assert _schedule(tape, backend="hip", allow_hip_cross_xcd_persistent=True,
                     hip_cross_xcd_certified=True).hip_stream_plan.cross_xcd_persistent_enabled
    global_cut = _build((_epoch(0, _op("a"), _op("b", 128)),
                         _epoch(1, _op("c", 256), barrier=RAW)))
    assert _schedule(global_cut, backend="hip", hip_max_streams=1).hip_stream_plan.pruned_waits == 0


def test_fan_in_partial_overwrite_and_stage_union():
    read = replace(_op("read"), bindings=(ep.BufferBinding(0, 2, 0, READ, 192),))
    tape = _build((_epoch(0, _op("a"), _op("b", 128)), _epoch(1, read),
                   _epoch(2, _op("patch", 16)), _epoch(3, _op("tail", 128))))
    result = _schedule(tape, backend="hip")
    assert result.boundaries[0].predecessors == ("a", "b")
    assert result.hip_stream_plan.pruned_waits == 0
    assert [b.kind for b in result.boundaries] == [RAW, WAR]
    mixed = replace(read, bindings=(*read.bindings, ep.BufferBinding(1, 2, 256, WRITE, 64)))
    tape = _build((_epoch(0, _op("writer"), _op("reader", 256, READ)), _epoch(1, mixed)))
    assert _schedule(tape).boundaries[0].kind is RAW
    tape = _sequence(_op("writer"), ep.FillNode("fill", 2, 128, 64), mixed)
    b, = _schedule(tape).boundaries
    assert b.kind is BLIT and b.predecessors == ("fill", "writer")


def _alias_plan(epochs):
    states = tuple(ir.StateSlot(n, (64,), "float32", "recurrent", "episode", "overwrite", "pool")
                   for n in ("a", "b"))
    physical = plan.lower(ir.ModelSpec("alias", 128, 64, 1, 4096, 8, (), states, (), (), ()))
    slots = (*SLOTS, *(ep.BufferSlot(i, s.name, ep.StorageClass.EPISODE_RW, 256)
                       for i, s in enumerate(states, 3)))
    return ep.build_execution_plan(1, slots, epochs, KERNELS, rcb_slot=0, out_slot=1, physical=physical)


def test_scheduler_resolves_ties_through_names_absent_from_tape():
    a = ir.WeightSpec("a", (64,), "f32", tied_to="shared")
    shared = ir.WeightSpec("shared", (64,), "f32", alias_group="pool")
    weights = (a, shared, replace(shared, name="b"))
    model = ir.ModelSpec("alias", 128, 64, 1, 4096, 8, (ir.WeightPack(0, "global", weights),),
                         (), (), (), ())
    slots = tuple(replace(s, name=name) for s, name in zip(SLOTS, ("a", "out", "b")))
    tape = SimpleNamespace(slots=slots, physical=SimpleNamespace(model=model))
    assert dag._plan_alias_groups(tape) == ep._physical_alias_sets(tape)[0] == ((0, 2),)


@pytest.mark.parametrize("aliased_first", [False, True])
def test_reschedule_pdl_uses_physical_backing_and_separate_caches(aliased_first):
    w = replace(_op("w"), bindings=(ep.BufferBinding(0, 3, 0, WRITE, 64),))
    p = replace(_cut(1, _op("p", pdl=True)), barrier_slots=(3,))
    d = replace(_op("d", pdl=True), bindings=(ep.BufferBinding(0, 4, 0, READ, 64),
                                             ep.BufferBinding(1, 2, 0, READ, 64)))
    tape = _alias_plan((_epoch(0, w), p, _epoch(2, d, barrier=PDL)))
    dag.clear_scheduler_cache()
    for aliased in (aliased_first, not aliased_first, aliased_first):
        source = tape if aliased else replace(tape, physical=None)
        result = dag.reschedule_execution_plan(source, cost_guided=False)
        assert [e.pre_barrier for e in result.epochs] == [NONE, RAW if aliased else NONE, PDL]
        if aliased:
            assert result.epochs[1].barrier_slots == (3,)
        else:
            with pytest.raises(ValueError, match="missing device visibility"):
                dag.verify_dag_schedule((w, *p.ops, d), result.epochs, tape.slots, alias_groups=((3, 4),))


def test_alias_backing_and_partial_visibility():
    a = replace(_op("a"), bindings=(ep.BufferBinding(0, 3, 0, WRITE, 128),))
    b = replace(_op("b"), bindings=(ep.BufferBinding(0, 4, 0, WRITE, 64),))
    c = replace(_op("c"), bindings=(ep.BufferBinding(0, 4, 0, READ, 128),))
    tape = _alias_plan((_epoch(0, a), _epoch(1, b), _epoch(2, c)))
    scheduled = dag.reschedule_execution_plan(tape, cost_guided=False)
    assert [e.pre_barrier for e in scheduled.epochs] == [NONE, RAW, RAW]
    result = _schedule(tape)
    assert [(b.kind, b.slots) for b in result.boundaries] == [(RAW, (3,)), (RAW, (3,))]
    with pytest.raises(ValueError):
        bc.verify_coalesced_boundaries(tape, replace(result, boundaries=result.boundaries[1:]))


def test_nonadjacent_visibility_requires_covering_slot():
    a = replace(_op("a"), bindings=(ep.BufferBinding(0, 1, 0, WRITE, 64),
                                    ep.BufferBinding(1, 2, 0, WRITE, 64)))
    c = replace(_op("c"), bindings=(ep.BufferBinding(0, 1, 0, READ, 64),))
    tape = _sequence(a, _op("b", access=READ), c)
    result = _schedule(tape)
    first, second = result.boundaries
    assert (first.slots, second.slots) == ((2,), (1,))
    bad = replace(second, slots=(2,), predecessors=())
    with pytest.raises(ValueError, match="missing visibility"):
        bc.verify_coalesced_boundaries(tape, replace(result, boundaries=(first, bad)))
    for slots in ((), (1, 2)):
        assert bc.verify_coalesced_boundaries(
            tape, replace(result, boundaries=(replace(first, slots=slots),)))["ok"]


def test_dispatch_does_not_retire_blit_and_mutations():
    tape = _sequence(_op("a"), _op("b", access=READ), ep.CopyNode("copy", 2, 0, 1, 0, 64))
    result = _schedule(tape)
    dispatch, transfer = result.boundaries
    assert dispatch.kind is RAW and transfer.dst_stages == bc.STAGE_BLIT
    for boundaries in ((dispatch,), (transfer,), (replace(dispatch, kind=WAR, device_visibility=False), transfer),
                       (replace(dispatch, predecessors=()), transfer), (replace(dispatch, slots=(1,)), transfer),
                       (dispatch, replace(transfer, src_stages=1)), (dispatch, replace(transfer, dst_stages=1))):
        with pytest.raises(ValueError):
            bc.verify_coalesced_boundaries(tape, replace(result, boundaries=boundaries))
    with pytest.raises(ValueError, match="source_digest"):
        bc.verify_coalesced_boundaries(tape, replace(result, source_digest="stale"))


@pytest.mark.parametrize("runtime", [True, False])
def test_partition_producer_pinned(runtime):
    epochs, kernels = _partition_tape(runtime)
    tape = _build(epochs, kernels=kernels)
    result = _schedule(tape)
    assert "classifier" in result.boundaries[-1].predecessors
    with pytest.raises(ValueError, match="partition"):
        bc.verify_coalesced_boundaries(tape, replace(result, boundaries=result.boundaries[:-1]))


def test_contract_enclosure_and_zero_grid():
    tape = _sequence(_op("a"), _op("b", access=READ), _op("c"))
    contract = SimpleNamespace(first_epoch=0, stop_epoch=2, op_ids=("a", "b"),
                               entry_fence=NONE, exit_fence=RAW, exit_owner=2)
    result = _schedule(tape, contracts=(contract,))
    assert [b.before_epoch for b in result.boundaries] == [2]
    assert bc.verify_coalesced_boundaries(tape, result)["enclosed_edges"] == 1
    with pytest.raises(ValueError):
        bc.verify_coalesced_boundaries(tape, replace(result, boundaries=()))
    invalid = replace(tape, epochs=(_epoch(0, replace(_op("zero"), grid=(0, 1, 1))),))
    assert _schedule(invalid).diagnostics[0].code == "ZERO_GRID_SKIP"
