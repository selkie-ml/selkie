"""Regression tests and planted invalid inputs for the Selkie algebra contracts."""

from dataclasses import replace

import pytest

from selkie import contracts
from selkie.algebra import fidelity as f, resource_fabric as rf, timeline as tl, verify as v


def _timeline_fabric(*caches):
    main = rf.MemoryTier("main", 0, "main", "device_main", 4096, 4096, 100, 100, 100)
    gpu = rf.EngineNode("gpu", "gpu", 1, 1, False, rf.Scope.DEVICE, rf.Scope.NONE,
                        issue_us=2, serial_drain_us=1, peak_read_gbs=10)
    return rf.ResourceFabricGraph("test", (main, *caches), (gpu, replace(gpu, engine_id="other")),
                                  rf.SharedBus("main", 100))


def _lift_waves(*waves):
    from selkie.lower import execution_plan as ep

    slots = (ep.BufferSlot(0, "control", ep.StorageClass.CTRL_IO, 256),
             ep.BufferSlot(1, "data", ep.StorageClass.EPISODE_RW, 512))
    epochs = []
    for i, wave in enumerate(waves):
        ops = tuple(ep.LaunchNode(
            name, "k", (1, 1, 1), (1, 1, 1), 0,
            tuple(ep.BufferBinding(j, 1, offset, ep.AccessMode[mode], 4)
                  for j, (mode, offset) in enumerate(bindings)), uses_rcb=False,
        ) for name, *bindings in wave)
        epochs.append(ep.EpochStep(i, len(ops) > 1, ep.BarrierKind.NONE, (), ops))
    plan = ep.build_execution_plan(1, slots, epochs, (ep.KernelArtifactRef("k", "k", "k"),),
                                   rcb_slot=0, out_slot=0)
    return tl.lift_execution_plan(plan)


def test_device_fence_orders_later_consumers_without_another_barrier():
    graph = _lift_waves((("a",), ("producer", ("WRITE", 0))),
                        (("first", ("READ", 0)),), (("later", ("READ", 0)),))
    fabric = _timeline_fabric()
    assert not v.check_timeline_coherence(graph, fabric)
    report = tl.evaluate_timeline(graph, fabric)
    assert report.barrier_overhead_us == 3
    # Removing all fences must expose the original read/write hazard.
    assert "concurrent_read_write_race" in v.verify_formal_ir(None, fabric, replace(graph, edges=())).codes


@pytest.mark.parametrize("long_name", ["a", "z"])
def test_epoch_pre_barrier_delays_both_lanes_once(long_name):
    graph = _lift_waves((("producer", ("WRITE", 0)),),
                        ((long_name, ("READ", 0)), ("middle", ("READ", 0))))
    times = {"producer": 2, long_name: 10, "middle": 1}
    graph = replace(graph, nodes=tuple(replace(n, solo_compute_us=times[n.op_id]) for n in graph.nodes))
    report = tl.evaluate_timeline(graph, _timeline_fabric())
    assert report.barrier_overhead_us == 3
    assert sorted(dict(report.lane_finish_us).values()) == pytest.approx([6, 15])


@pytest.mark.parametrize("second_engine, duration", [("gpu", 2), ("other", 1)])
def test_lanes_share_only_their_physical_engine_peak(second_engine, duration):
    a = tl.TimelineNode("a", 0, "gpu", "x", "q", "cb", 0, dram_bytes=10000)
    b = replace(a, op_id="b", engine_id=second_engine, lane_id="y")
    report = tl.evaluate_timeline(tl.TimelineGraph((a, b)), _timeline_fabric())
    assert report.makespan_us == pytest.approx(duration)


@pytest.mark.parametrize("scope, reused", [("core_private", 64), ("chip_shared", 128)])
def test_weight_reuse_respects_cache_scope(scope, reused):
    cache = rf.MemoryTier("cache", 1, "hw_cache", scope, 64, 64, 200, 200, 200)
    fabric = _timeline_fabric(cache)
    w = f.SlotSlice(1, "weight_ro", 0, 64, "read_only")
    a = tl.TimelineNode("a", 0, "gpu", "x", "q", "cb", 0, dram_bytes=64, weight_slices=(w,))
    b = replace(a, op_id="b", engine_id="other")
    c = replace(a, op_id="c")
    # Shared-cache reuse requires the previous reader to have finished.
    edges = (tl.SyncEdge("a", "b", rf.Scope.DEVICE),
             tl.SyncEdge("b", "c", rf.Scope.DEVICE))
    report = tl.evaluate_timeline(tl.TimelineGraph((a, b, c), edges), fabric)
    assert report.reused_weight_bytes == reused
    assert fabric.outer_cache_tier() == (cache if scope == "chip_shared" else None)


@pytest.mark.parametrize("peer_write, conflict", [("ATOMIC_ADD", False), ("WRITE", True)])
def test_lift_mixed_writes_preserves_atomicity_per_binding(peer_write, conflict):
    graph = _lift_waves((("mixed", ("WRITE", 128), ("ATOMIC_ADD", 0)),
                         ("peer", (peer_write, 64))))
    codes = v.verify_formal_ir(None, _timeline_fabric(), graph).codes
    assert ("cache_line_false_sharing" in codes) is conflict


@pytest.mark.parametrize("invalid_side", ["upstream", "downstream", "budget"])
def test_joint_override_respects_bottom_and_strict_budget(invalid_side):
    a, joint = f.Fidelity.approx(0.4), f.Fidelity.approx(0.25)
    invalid = f.Fidelity.bottom("missing proof")
    upstream = invalid if invalid_side == "upstream" else a
    downstream = invalid if invalid_side == "downstream" else a
    limit = 0.25 if invalid_side == "budget" else 0.3
    assert f.compose_sequential(upstream, downstream, joint_override=joint, max_mbpb=limit).kind == "BOTTOM"
    assert f.compose_sequential(a, a, joint_override=joint, max_mbpb=0.3) == joint


def test_rejection_preserves_error_on_ordinary_path():
    draft = f.StochasticNode("draft", fidelity=f.Fidelity.approx(0.3), is_draft_only=True)
    ordinary = f.StochasticNode("ordinary", parents=("draft",))
    verify = f.StochasticNode("verify", parents=("draft",), verify_mode="rejection")
    assert f.StochasticTransitionDAG((draft, verify)).aggregate_fidelity() == f.Fidelity.distribution()
    merged = replace(verify, parents=("draft", "ordinary"))
    dag = f.StochasticTransitionDAG((draft, ordinary, merged))
    assert dag.aggregate_fidelity() == draft.fidelity


@pytest.mark.parametrize("draft_relay", [True, False])
@pytest.mark.parametrize("code", [
    "rng_lineage_conflict", "draft_rollback_required", "offer_not_measurable_pre_draw",
])
def test_draft_relay_does_not_hide_proof_obligations(code, draft_relay):
    rng = f.RngDomain("target", "independent_prng")
    draft = f.StochasticNode("draft", is_draft_only=True)
    relay = f.StochasticNode("relay", parents=("draft",), is_draft_only=draft_relay)
    target = f.StochasticNode("target", parents=("relay",), rng_domain=rng, verify_mode="rejection")
    assert v.check_stochastic_dag(f.StochasticTransitionDAG((draft, relay, target))) == ()
    if code == "rng_lineage_conflict":
        draft = replace(draft, rng_domain=rng)
    elif code == "draft_rollback_required":
        draft = replace(draft, state_writes=(f.SlotSlice(1, "episode_rw"),))
    else:
        draft = replace(draft, offer_measurable_pre_draw=False)
    dag = f.StochasticTransitionDAG((draft, relay, target))
    assert code in {error.code for error in v.check_stochastic_dag(dag)}
    assert dag.aggregate_fidelity().kind == "BOTTOM"


def test_rejection_discharges_draft_only_on_verified_paths():
    rng = f.RngDomain("proposal", "independent_prng")
    draft = f.StochasticNode("draft", is_draft_only=True, rng_domain=rng)
    verify = f.StochasticNode("verify", parents=("draft",), verify_mode="rejection")
    relay = f.StochasticNode("relay", parents=("verify",))
    target = f.StochasticNode("target", parents=("relay",), rng_domain=rng, verify_mode="rejection")
    valid = f.StochasticTransitionDAG((draft, verify, relay, target))
    assert v.check_stochastic_dag(valid) == ()
    assert valid.aggregate_fidelity() == f.Fidelity.distribution()
    bypass = replace(relay, parents=("verify", "draft"))
    invalid = f.StochasticTransitionDAG((draft, verify, bypass, target))
    assert "rng_lineage_conflict" in {e.code for e in v.check_stochastic_dag(invalid)}
    assert invalid.aggregate_fidelity().kind == "BOTTOM"


@pytest.mark.parametrize("mode", ["greedy", "coupled"])
def test_other_verifiers_do_not_certify_rejection_offers(mode):
    rng = f.RngDomain("field", "gumbel_field")
    draft = f.StochasticNode("draft", is_draft_only=True, rng_domain=rng,
                             has_rollback=True, rollback_kind="shadow_copy",
                             offer_measurable_pre_draw=False)
    relay = f.StochasticNode("relay", parents=("draft",), rng_domain=rng, verify_mode=mode)
    assert not v.check_stochastic_dag(f.StochasticTransitionDAG((draft, relay)))
    target = f.StochasticNode("target", parents=("relay",), verify_mode="rejection")
    dag = f.StochasticTransitionDAG((draft, relay, target))
    assert "offer_not_measurable_pre_draw" in {e.code for e in v.check_stochastic_dag(dag)}
    assert dag.aggregate_fidelity().kind == "BOTTOM"


@pytest.mark.parametrize("change", [
    {"target_codec": ""}, {"target_codec": "  "}, {"target_codec": None}, {"target_codec": "bogus"},
    {"delta_slice_id": 1}, {"exact_0ulp_reconstruction": "false"}, {"dominates_episode_exit": 1},
])
def test_refinement_witness_requires_distinct_slots_codec_and_booleans(change):
    witness = f.BitPlaneRefineWitness(1, 2, "nested_lattice", True, True)
    with pytest.raises(ValueError):
        replace(witness, **change)


@pytest.mark.parametrize("missing", ["delta", "reconstruction", "committed"])
def test_refinement_requires_delta_and_reconstruction(missing):
    coarse = f.SlotSlice(1, "episode_rw")
    delta = f.SlotSlice(2, "scratch_temp")
    writer = f.StochasticNode("write", fidelity=f.Fidelity.approx(0.2), state_writes=(coarse,))
    refine = f.StochasticNode("refine", parents=("write",), state_reads=(coarse, delta), state_writes=(coarse,),
                              bit_plane_witness=f.BitPlaneRefineWitness(1, 2, "nested_lattice", True, True))
    assert v.check_stochastic_dag(f.StochasticTransitionDAG((writer, refine))) == ()
    invalid = replace(refine, state_reads=(coarse,) if missing == "delta" else (coarse, delta),
                      kv_reconstructed=missing != "reconstruction", is_draft_only=missing == "committed")
    dag = f.StochasticTransitionDAG((writer, invalid))
    assert "unverified_approx_kv_commit" in {error.code for error in v.check_stochastic_dag(dag)}


def test_rollback_requires_an_actual_strategy():
    with pytest.raises(ValueError):
        f.StochasticNode("draft", is_draft_only=True, has_rollback=True, rollback_kind="none")


def test_strict_aggregate_ceiling_is_order_independent():
    bounds = [1.0 - 2**-52] + [2**-54] * 4
    nodes = tuple(f.StochasticNode(str(i), fidelity=f.Fidelity.approx(x)) for i, x in enumerate(bounds))
    for order in (nodes, nodes[::-1]):
        assert f.StochasticTransitionDAG(order).aggregate_fidelity().kind == "BOTTOM"
    assert f.StochasticTransitionDAG(nodes[:-2]).aggregate_fidelity().kind == "A"


@pytest.mark.parametrize("mode", ["greedy", "rejection"])
def test_verified_path_requires_prefix_invariance_upstream(mode):
    source = f.StochasticNode("source", row_coupling_axes=frozenset({1}))
    relay = f.StochasticNode("relay", parents=("source",))
    verify = f.StochasticNode("verify", parents=("relay",), verify_mode=mode)
    safe = replace(source, ancestor_mask=frozenset({1}))
    assert v.check_stochastic_dag(f.StochasticTransitionDAG((safe, relay, verify))) == ()
    dag = f.StochasticTransitionDAG((source, relay, verify))
    assert "prefix_invariant_violation" in {error.code for error in v.check_stochastic_dag(dag)}
    assert dag.aggregate_fidelity().kind == "BOTTOM"


@pytest.mark.parametrize("name", [
    "offer_measurable_pre_draw", "full_vocab_argmax", "has_rollback", "is_non_idempotent_state",
    "is_draft_only", "is_loop_skip", "kv_reconstructed", "joint_calibrated", "is_ephemeral_only",
    "wipes_on_exit", "has_persistent_write",
])
def test_stochastic_safety_flags_require_bool(name):
    with pytest.raises(ValueError):
        f.StochasticNode("unsafe", **{name: "false"})


@pytest.mark.parametrize("name", ["target_mismatches", "proposal_mismatches", "rng_mismatches"])
def test_draft_certificate_requires_explicit_zero_mismatches(name):
    evidence = dict(causal_error=0, history_changes=0, path_mismatches=0,
                    target_mismatches=0, proposal_mismatches=0, rng_mismatches=0)
    contracts.DraftKLNeutral().certify(**evidence)
    evidence[name] = None
    with pytest.raises(ValueError):
        contracts.DraftKLNeutral().certify(**evidence)


@pytest.mark.parametrize("name", ["stream_in_step", "funding_uses_expected"])
def test_credit_flags_require_bool(name):
    with pytest.raises(ValueError):
        f.RealizedCreditBudget("stream", 1, 1, 1, 0, 0, **{name: 1})


@pytest.mark.parametrize("case", ["infinite", "negative_infinite", "nan"])
def test_credit_rejects_nonfinite_derived_slack(case):
    credit = f.RealizedCreditBudget("stream", 1, 1, 1.0, 0, 0)
    assert credit.slack_ms() == 1.0
    with pytest.raises(ValueError):
        if case == "infinite":
            replace(credit, rate_tok_per_ms=1e-320).violations()
        elif case == "negative_infinite":
            replace(credit, elapsed_ms=1e308, step_ms=1e308).diagnostic_expected_slack_ms()
        else:
            replace(credit, rate_tok_per_ms=1e-320, stream_in_step=False,
                    min_self_step_ms=1e308, switch_ms=1e308).slack_ms()


def test_certificates_require_boolean_proof_flags():
    with pytest.raises(ValueError):
        contracts.StructuralCertificate(contracts.PrefixInvariant(), (), empirical_verified="false")
    with pytest.raises(ValueError):
        contracts.StaticIsolationProof("false", True, True, True, True, True, (), 0, 0)


def _verification_fabric(*, unified=True, zero_copy=True):
    main = rf.MemoryTier("memory", 0, "main", "device_main", 4096, 4096, 10, 10, 10)
    scratch = rf.MemoryTier("local", 1, "scratchpad", "group_shared", 256, 256,
                            50, 50, 50, alloc_cap_bytes=128)
    engine = rf.EngineNode("first", "gpu", 1, 1, True, rf.Scope.CB, rf.Scope.DEVICE)
    return rf.ResourceFabricGraph(
        "pair", (main, scratch), (engine, replace(engine, engine_id="second")),
        rf.SharedBus("bus", 10), (rf.HandoffLink("first", "second", 1, 1, zero_copy),), unified,
    )


def _visit(name, **changes):
    return replace(tl.TimelineNode(name, 0, "first", "lane", "queue", "buffer", 0), **changes)


@pytest.mark.parametrize("kind", ["ctrl_io", "ltw_slab", "episode_rw", "scratch_temp"])
@pytest.mark.parametrize("inferred", [True, False])
def test_wipe_every_mutable_destination(kind, inferred):
    slot = f.SlotSlice(1, kind)
    node = (_visit("write", is_blit=True, slot_slices=(slot,)) if inferred
            else _visit("write", write_slices=(slot,)))
    assert not v.check_static_isolation_timeline(tl.TimelineGraph((node,)))
    unsafe = tl.TimelineGraph((replace(node, wipes_on_exit=False),))
    assert "static_isolation_violation" in {e.code for e in v.check_static_isolation_timeline(unsafe)}


@pytest.mark.parametrize("reads", ["slot_slices", "weight_slices"])
def test_slot_kind_cannot_change_between_timeline_visits(reads):
    weight = f.SlotSlice(7, "weight_ro", coherence="read_only")
    read = _visit("read", **{reads: (weight,)})
    write = _visit("write", write_slices=(f.SlotSlice(7, "scratch_temp", offset=128),))
    graph = tl.TimelineGraph((read, write), (tl.SyncEdge("read", "write", rf.Scope.CB),))
    assert "slot_storage_kind_conflict" in v.verify_formal_ir(None, _verification_fabric(), graph).codes
    assert "slot_storage_kind_conflict" in {e.code for e in v.check_static_isolation_timeline(graph)}
    errors = v.check_timeline_coherence(graph, _verification_fabric())
    assert "slot_storage_kind_conflict" in {e.code for e in errors}
    separate = replace(write, write_slices=(f.SlotSlice(8, "scratch_temp"),))
    assert v.verify_formal_ir(None, _verification_fabric(), replace(graph, nodes=(read, separate))).ok


@pytest.mark.parametrize("cross_layer", [True, False])
def test_slot_kind_is_shared_across_dag_and_timeline(cross_layer):
    read = f.StochasticNode("read", state_reads=(f.SlotSlice(1, "weight_ro"),))
    slot = f.SlotSlice(1, "episode_rw")
    write = f.StochasticNode("write", parents=("read",), state_writes=(slot,))
    if cross_layer:
        graph = tl.TimelineGraph((_visit("writer", write_slices=(slot,)),))
        report = v.verify_formal_ir(f.StochasticTransitionDAG((read,)), _verification_fabric(), graph)
        assert "slot_storage_kind_conflict" in report.codes
    else:
        dag = f.StochasticTransitionDAG((read, write))
        assert "slot_storage_kind_conflict" in {e.code for e in v.check_stochastic_dag(dag)}


@pytest.mark.parametrize("flag", [
    "is_spin_pool", "uses_pdl", "is_blit", "is_atomic", "cross_tg_write",
    "is_persistent_write", "wipes_on_exit", "is_concurrent_epoch",
])
def test_timeline_requires_real_boolean_flags(flag):
    with pytest.raises(ValueError):
        _visit("bad", **{flag: "False"})


@pytest.mark.parametrize("owner,flag", [
    ("fabric", "unified_memory"), ("link", "zero_copy"),
    ("tier", "supports_streaming_bypass"), ("tier", "async_copy"),
    ("engine", "has_pdl"), ("engine", "has_atomic_ltw"), ("engine", "explicit_staging"),
    ("engine", "supports_indirect_cb"),
])
def test_fabric_requires_real_boolean_flags(owner, flag):
    fabric = _verification_fabric()
    objects = dict(fabric=fabric, link=fabric.links[0], tier=fabric.tiers[0], engine=fabric.engines[0])
    with pytest.raises(ValueError):
        replace(objects[owner], **{flag: 1})


def _memory_dependency(scope, mechanism, **placement):
    slot = f.SlotSlice(1, "episode_rw")
    writer = _visit("producer", write_slices=(slot,))
    reader = _visit("consumer", lane_id="other", slot_slices=(slot,), **placement)
    return tl.TimelineGraph((writer, reader), (tl.SyncEdge("producer", "consumer", scope, mechanism),))


@pytest.mark.parametrize("with_shared", [False, True])
def test_private_l1_requires_device_invalidation(with_shared):
    private = rf.MemoryTier("l1", 1, "hw_cache", "core_private", 64, 64, 200, 200, 200,
                            l1_read_invalidate_scope=rf.Scope.DEVICE)
    shared = rf.MemoryTier("l2", 2, "hw_cache", "chip_shared", 256, 256, 100, 100, 100)
    fabric = _timeline_fabric(private, shared) if with_shared else _timeline_fabric(private)
    slot = f.SlotSlice(1, "episode_rw", 0, 64, "noncoherent_l1")
    writer = _visit("write", engine_id="gpu", write_slices=(slot,))
    reader = _visit("read", engine_id="gpu", slot_slices=(slot,))
    fence = tl.SyncEdge("write", "read", rf.Scope.DEVICE)
    valid = tl.TimelineGraph((writer, reader), (fence,))
    assert v.verify_formal_ir(None, fabric, valid).ok
    weak = replace(valid, edges=(replace(fence, scope=rf.Scope.TG),))
    assert "noncoh_read_without_l1_invalidate" in v.verify_formal_ir(None, fabric, weak).codes


def test_private_l1_write_visibility_is_independent_of_shared_cache():
    private = rf.MemoryTier("l1", 1, "hw_cache", "core_private", 64, 64, 200, 200, 200)
    shared = rf.MemoryTier("l2", 2, "hw_cache", "chip_shared", 256, 256, 100, 100, 100,
                           l1_write_visibility_scope=rf.Scope.DEVICE)
    slot = f.SlotSlice(1, "episode_rw", 0, 64, "noncoherent_l1")
    writer = _visit("write", engine_id="gpu", write_slices=(slot,))
    reader = _visit("read", engine_id="gpu", slot_slices=(replace(slot, coherence="coherent_device"),))
    graph = tl.TimelineGraph((writer, reader), (tl.SyncEdge("write", "read", rf.Scope.THREAD),))
    through = replace(private, l1_write_visibility_scope=rf.Scope.DEVICE)
    assert v.verify_formal_ir(None, _timeline_fabric(through, shared), graph).ok
    report = v.verify_formal_ir(None, _timeline_fabric(private, shared), graph)
    assert "noncoh_write_without_visibility" in report.codes


def test_smaller_private_lines_preserve_shared_cache_false_sharing():
    private = rf.MemoryTier("l1", 1, "hw_cache", "core_private", 64, 64, 200, 200, 200,
                            cache_line_bytes=64)
    shared = rf.MemoryTier("l2", 2, "hw_cache", "chip_shared", 256, 256, 100, 100, 100,
                           cache_line_bytes=128)
    graph = _lift_waves((("a", ("WRITE", 0)), ("b", ("WRITE", 64))))
    assert "cache_line_false_sharing" in v.verify_formal_ir(None, _timeline_fabric(private, shared), graph).codes


@pytest.mark.parametrize("placement,minimum", [
    (dict(cb_id="other"), rf.Scope.QUEUE),
    (dict(queue_id="other"), rf.Scope.ENGINE),
    (dict(engine_id="second"), rf.Scope.DEVICE),
])
def test_dependency_requires_scope_and_mechanism_for_placement(placement, minimum):
    fabric = _verification_fabric()
    valid = _memory_dependency(minimum, "handoff", **placement)
    assert v.verify_formal_ir(None, fabric, valid).ok
    for scope, kind in [(rf.Scope.NONE, "handoff"), (rf.Scope(minimum - 1), "event"),
                        (rf.Scope.DEVICE, "data"), (rf.Scope.DEVICE, "barrier")]:
        graph = _memory_dependency(scope, kind, **placement)
        assert not v.verify_formal_ir(None, fabric, graph).ok, (scope, kind)


@pytest.mark.parametrize("unified,zero_copy", [(False, True), (True, False), (False, False)])
def test_event_cannot_replace_required_cross_engine_transfer(unified, zero_copy):
    fabric = _verification_fabric(unified=unified, zero_copy=zero_copy)
    event = _memory_dependency(rf.Scope.DEVICE, "event", engine_id="second")
    assert v.verify_formal_ir(None, _verification_fabric(), event).ok
    assert not v.verify_formal_ir(None, fabric, event).ok
    transfer = _memory_dependency(rf.Scope.DEVICE, "handoff", engine_id="second")
    assert v.verify_formal_ir(None, fabric, transfer).ok


@pytest.mark.parametrize("edge_only", [False, True])
def test_pdl_depends_on_engine_capability(edge_only):
    fabric = _verification_fabric()
    graph = (_memory_dependency(rf.Scope.DEVICE, "pdl") if edge_only
             else tl.TimelineGraph((_visit("launch", uses_pdl=True),)))
    assert not v.verify_formal_ir(None, fabric, graph).ok
    supported = replace(fabric, engines=(replace(fabric.engines[0], has_pdl=True), fabric.engines[1]))
    assert v.verify_formal_ir(None, supported, graph).ok


@pytest.mark.parametrize("spin", [False, True])
def test_unknown_engine_is_a_violation_even_without_spin(spin):
    graph = tl.TimelineGraph((_visit("missing", engine_id="absent", is_spin_pool=spin),))
    assert "unknown_engine" in v.verify_formal_ir(None, _verification_fabric(), graph).codes


@pytest.mark.parametrize("field", ["scratch_bytes_by_pool", "pinned_bytes_by_pool"])
@pytest.mark.parametrize("reservation", [(1, -1), (-1, 1), (True, 1), (1, 0.5)])
def test_reservations_cannot_cancel_pool_charges(field, reservation):
    with pytest.raises(ValueError):
        tl.TimelineGraph((), **{field: ((1, 129), reservation)})


def test_scratch_alone_is_bounded_by_allocatable_capacity():
    fabric = _verification_fabric()
    fitting = tl.TimelineGraph((), scratch_bytes_by_pool=((1, 128),))
    assert not v.check_pin_capacities(fitting, fabric)
    over = replace(fitting, scratch_bytes_by_pool=((1, 128), (1, 1)))
    assert "pin_exceeds_controllable_capacity" in {e.code for e in v.check_pin_capacities(over, fabric)}


def _work_in(fn, *args):
    """Count Python line events in the implementation module, independent of CPU speed."""
    import sys

    events = 0

    def trace(frame, event, arg):
        nonlocal events
        if frame.f_globals is not fn.__globals__:
            return None
        if event == "line":
            events += 1
        return trace

    previous = sys.gettrace()
    try:
        sys.settrace(trace)
        result = fn(*args)
    finally:
        sys.settrace(previous)
    return events, result


def test_dense_visibility_does_not_rescan_all_ancestors_per_edge():
    def work(n):
        nodes = tuple(_visit(str(i)) for i in range(n))
        edges = tuple(tl.SyncEdge(str(i), str(j), rf.Scope.CB)
                      for j in range(n) for i in range(j))
        events, errors = _work_in(v.check_timeline_coherence, tl.TimelineGraph(nodes, edges),
                                  _verification_fabric())
        assert not errors
        return events

    # Tripling the vertex count multiplies edges by about nine, triples by 27.
    assert work(96) < 16 * work(32)


def test_water_fill_many_freezes_stays_below_cubic_growth():
    def work(n):
        # Unit velocities and prefix ceilings i² give successive odd allocations.
        demands = [float(i * i) for i in range(1, n + 1)]
        events, rates = _work_in(rf._polymatroid_water_fill, demands,
                                  [1 / x for x in demands], demands[-1], 0.0)
        assert rates == pytest.approx(range(1, 2 * n, 2))
        return events

    assert work(90) < 18 * work(30)


def test_weight_history_search_skips_disjoint_intervals():
    def work(n):
        slices = tuple(f.SlotSlice(1, "weight_ro", 2 * i) for i in range(n))
        node = _visit("scan", dram_bytes=n, weight_slices=slices)
        history = {}
        cache = rf.MemoryTier("outer", 1, "hw_cache", "chip_shared", n, n, 10, 10, 10)
        events, cold = _work_in(tl._weight_reuse, node, cache, history, 0, 0, set())
        assert cold == (0, 0, n)
        hot = replace(node, op_id="repeat", weight_slices=slices[::-1])
        assert tl._weight_reuse(hot, cache, history, n, n, {"scan"}) == (n, 0, n)
        return events

    assert work(240) < 8 * work(60)


def test_pin_packing_evaluates_equivalent_occupancies_once():
    # Fill the 8192 exact DP entries. Repeated large items would otherwise
    # produce exponentially many branches with the same remaining capacity.
    small = tuple(tl.PinItem(str(i), 1 << i, 1 << i) for i in range(13))
    # These copies also exceed a bounded cache of 8192 (depth, occupancy) pairs.
    repeated = tuple(tl.PinItem(f"big{i}", 8192, 8192) for i in range(160))
    capacity = 8191 + 96 * 8192
    calls = 0

    def eviction(free):
        nonlocal calls
        calls += 1
        assert calls <= capacity + 1
        return 100 if free == 0 else 0

    plan = tl.solve_pin_packing(small + repeated, capacity, victim_eviction_fn=eviction)
    assert plan.net_benefit == plan.pinned_bytes == capacity - 1


def test_packing_assertion_detects_wrong_choice(monkeypatch):
    from selkie.tests import test_formal_ir_algebra as formal

    solve = tl.solve_pin_packing

    def wrong_choice(*args, **kwargs):
        return replace(solve(*args, **kwargs), pinned_ids=("a",))

    monkeypatch.setattr(formal, "solve_pin_packing", wrong_choice)
    with pytest.raises(AssertionError):
        formal.test_from_hardware_fail_closed_and_opaque_renaming_invariance()


def test_phase_pair_assertion_detects_broken_tie(monkeypatch):
    from selkie.tests import test_formal_ir_algebra as formal

    def broken_tie(*args, **kwargs):
        result = tl.synthesize_two_phase_pair(*args, **kwargs)
        if result.shared_weight_bytes:
            return result
        # Keep the weaker sibling < serial inequality true.
        return replace(result, sibling_cb_ms=(result.batch_seq_ms + result.serial_ms) / 2)

    monkeypatch.setattr(formal, "synthesize_two_phase_pair", broken_tie)
    with pytest.raises(AssertionError):
        formal.test_five_live_silicon_sign_inversions_and_overlap_mape()
