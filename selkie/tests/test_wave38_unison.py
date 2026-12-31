"""CPU-only replay and safety checks for coarse inter-engine schedules."""
from dataclasses import asdict, replace
from unittest.mock import patch

import pytest

import selkie.sim as sim
from selkie.algebra.resource_fabric import (
    EngineNode, HandoffLink, MemoryTier, ResourceFabricGraph, Scope, SharedBus,
)
from selkie.algebra.ring import RingProtocol
from selkie.algebra.timeline import TimelineEvalReport
from selkie.hw_knowledge import FabricSpec
from selkie.lower.unison_schedule import (
    M5U_PER_HOP_HANDOFF_US, UINT64_MAX, CoherencyProtocol, EngineRole, UnisonBranch,
    UnisonHandoff, UnisonSchedule, UnisonVerificationError, admit_unison,
    compute_schedule_digest, estimate_handoff_us, evaluate_unison_plan,
    observed_per_hop_handoff_us, select_unison_schedule, verify_unison_schedule,
)


GPU, CPU, NPU = EngineRole.GPU, EngineRole.CPU_SME2, EngineRole.NPU_ANE
ENGINES = {
    role: EngineNode(name, kind, 1, 1, False, Scope.DEVICE, Scope.DEVICE)
    for role, name, kind in ((GPU, "graphics", "gpu"), (CPU, "host", "pool"), (NPU, "matrix", "chain"))
}


def branch(name, role, order=0, us=100.0, **changes):
    engine = ENGINES[role]
    return replace(UnisonBranch(name, (f"op-{name}",), engine, role, f"q-{engine.engine_id}",
                                f"cb-{engine.engine_id}", order, us), **changes)


def handoff(src, dst, index=1, **changes):
    return replace(UnisonHandoff(
        f"h{index}", src.branch_id, dst.branch_id, src.engine.engine_id, dst.engine.engine_id,
        src.queue_id, dst.queue_id, src.cmdbuf_id, dst.cmdbuf_id,
        "ready", index, 2 * index, 2 * index + 1,
        CoherencyProtocol.ATOMIC_UINT_RELEASE_WAIT_EVENT_ACQUIRE,
        gpu_to_cpu_atomic_word=True, uses_wait_for_event_acquire=True,
    ), **changes)


def plan(branches, handoffs=(), **changes):
    return UnisonSchedule("test", "Apple10", branches, handoffs, **{
        "baseline_us": 200.0, "zero_handoff_makespan_us": 100.0, "replay_us": 110.0,
    } | changes)


def updated(schedule, **changes):
    return replace(schedule, schedule_digest="", **changes)


def invalid(schedule, match):
    report = verify_unison_schedule(schedule, strict=False)
    assert not report.passed and report.violations
    with pytest.raises(UnisonVerificationError, match=match) as caught:
        verify_unison_schedule(schedule)
    assert caught.value.violations == report.violations


def fabric(*links, cap=100.0):
    main = MemoryTier("dram", 0, "main", "device_main", 10**9, 10**9, 100., 100., 100.)
    return ResourceFabricGraph("test", (main,), tuple(ENGINES.values()), SharedBus("bus", cap), links)


def test_arm4a_one_shot():
    gpu, cpu, wall = 1.7572291717529298, 1.3198958282470703, 1.743208335876465
    g, c = branch("g", GPU, us=gpu * 1000), branch("c", CPU, us=cpu * 1000)
    join = branch("join", GPU, 1, 0.)
    schedule = plan((g, c, join), (handoff(c, join),), baseline_us=(gpu + cpu) * 1000,
                    zero_handoff_makespan_us=max(gpu, cpu) * 1000, replay_us=wall * 1000,
                    per_hop_handoff_us=M5U_PER_HOP_HANDOFF_US)
    assert verify_unison_schedule(schedule).passed
    winner, result = select_unison_schedule([schedule], baseline_us=schedule.baseline_us)
    assert winner is schedule and result.admitted
    assert result.overlap_us == pytest.approx(1319.8958)
    assert result.handoff_us == M5U_PER_HOP_HANDOFF_US
    assert result.required_overlap_us == pytest.approx(141.1797)
    assert result.predicted_speedup == pytest.approx(1.765207827814142)


def test_arm4b_layer_chained_even_ideal_overlap_is_insufficient():
    gpu, cpu, wall = 1.8230416641235352, 1.352229164123535, 4.304708335876465
    hop = observed_per_hop_handoff_us(wall, gpu, cpu, 16)
    assert hop == M5U_PER_HOP_HANDOFF_US == 70.58984422683717
    g, c = branch("g", GPU, us=gpu * 1000), branch("c", CPU, us=cpu * 1000)
    schedule = plan((g, c), (handoff(g, c, hops=16, measured_handoff_us=hop),),
                    baseline_us=(gpu + cpu) * 1000, zero_handoff_makespan_us=max(gpu, cpu) * 1000,
                    replay_us=wall * 1000)
    winner, result = select_unison_schedule([schedule], baseline_us=schedule.baseline_us)
    assert winner is None and not result.admitted and "overlap" in result.reason
    assert result.overlap_us == pytest.approx(1352.2292)
    assert result.handoff_us == 16 * hop
    assert result.required_overlap_us == pytest.approx(2258.8750)
    assert result.predicted_speedup == pytest.approx(0.7376274024847645)
    assert result == admit_unison((g.solo_us, c.solo_us), g.solo_us, [hop] * 16,
                                  schedule.replay_us, schedule.baseline_us)


def test_simulator_price_and_measured_payload_are_mutually_exclusive():
    spec = FabricSpec(10**9, 100., 1., 1., (1., 1.), 10., 2., 7., 12., use_handoff_proxy=True)
    forward = HandoffLink("graphics", "host", 11., 3.)
    back = HandoffLink("host", "graphics", 9., 4., zero_copy=False)
    payload = ((10000, True), (30000, False))
    options = dict(asynchronous=True, return_leg=(back, ((20000, False),)))
    expected = sim._handoff_us(spec, forward, payload, **options)
    with patch.object(sim, "_handoff_us", wraps=sim._handoff_us) as price:
        assert estimate_handoff_us(spec, forward, payload, **options) == expected == 18.
        price.assert_called_once_with(spec, forward, payload, **options)
        assert estimate_handoff_us(spec, forward, payload, measured_floor_us=5., **options) == 5.
        assert price.call_count == 1
    assert estimate_handoff_us(spec, None, payload) == 9.
    with pytest.raises(ValueError):
        estimate_handoff_us(spec, forward, ((True, False),))


@pytest.mark.parametrize("replay,pair,win", [
    (90., None, False), (100., 100., False), (95.1, 100., False),
    (95., 100., True), (92., 100., True), (18.05, 19., True),
])
def test_third_engine_comparison(replay, pair, win):
    schedule = plan((branch("g", GPU), branch("c", CPU), branch("n", NPU)),
                    replay_us=replay, two_engine_replay_us=pair)
    chosen, result = select_unison_schedule([schedule], baseline_us=200.)
    assert result.admitted is win and (chosen is schedule) is win
    if pair is None:
        assert "two_engine_replay_us" in result.reason and result.third_engine_gain_frac is None
    else:
        assert result.third_engine_gain_frac == pytest.approx((pair - replay) / pair)


def test_strict_overlap_and_noise_boundaries():
    assert not admit_unison((10., 10.), 10., (2., 3.), 17., 20.).admitted
    assert not admit_unison((10., 10.), 10., (4.,), 17., 20., noise_us=3.).admitted
    assert admit_unison((10., 10.), 10., (4.,), 17., 20., noise_us=2.99).admitted
    assert admit_unison((10.,), 30., (), 12., 15.).overlap_us == 0.


@pytest.mark.parametrize("wait", [1, 2])
def test_same_buffer_wait_must_follow_signal(wait):
    g = branch("g", GPU)
    c = branch("c", CPU, 1, queue_id=g.queue_id, cmdbuf_id=g.cmdbuf_id)
    invalid(plan((g, c), (handoff(g, c, wait_order=wait),)), "wait must strictly follow")


def test_queue_program_order_across_buffers_and_explicit_predecessors():
    g = branch("g", GPU, 2)
    c = branch("c", CPU, 1, queue_id=g.queue_id)
    invalid(plan((g, c), (handoff(g, c),)), "deadlock cycle")
    c = branch("c", CPU)
    invalid(plan((replace(g, predecessors=("c",)), c), (handoff(g, c),)), "deadlock cycle")


def test_signal_cannot_overtake_required_wait_in_same_buffer():
    g, d, n = branch("g", GPU), branch("d", CPU), branch("n", NPU)
    incoming = handoff(g, d, wait_order=8)
    outgoing = handoff(d, n, 2, event_id="done", signal_order=4)
    invalid(plan((g, d, n), (incoming, outgoing)), "deadlock cycle")
    assert verify_unison_schedule(plan((g, d, n), (incoming, replace(outgoing, signal_order=9)))).passed


def test_cross_queue_wait_cycle_requires_combined_graph():
    g, g2 = branch("g", GPU), branch("g2", GPU, 1)
    c, c2 = branch("c", CPU), branch("c2", CPU, 1)
    invalid(plan((g, c, g2, c2), (handoff(g2, c), handoff(c2, g, 2))), "deadlock cycle")


def test_waits_block_later_signals_even_when_both_producers_are_ready():
    g, g2 = branch("g", GPU), branch("g2", GPU, 1)
    c, c2 = branch("c", CPU), branch("c2", CPU, 1)
    edges = (handoff(g, c2, wait_order=0), handoff(c, g2, 2, wait_order=0))
    invalid(plan((g, c, g2, c2), edges), "deadlock cycle")
    assert verify_unison_schedule(plan((g, c, g2, c2), (edges[0], handoff(c, g2, 2)))).passed


@pytest.mark.parametrize("shared", ["queue_id", "cmdbuf_id", None])
def test_bidirectional_independence(shared):
    g, g2 = branch("g", GPU), branch("g2", GPU, 2, depends_on_handoffs=("h2",))
    c = branch("c", CPU, 1, **({shared: getattr(g, shared)} if shared else {}))
    schedule = plan((g, c, g2), (handoff(g, c), handoff(c, g2, 2)))
    if shared:
        # An unrelated queue must not mask the missing independent endpoint.
        invalid(updated(schedule, branches=schedule.branches + (branch("n", NPU),)), "bidirectional")
    else:
        report = verify_unison_schedule(schedule)
        assert report.passed and report.distinct_queues == report.distinct_cmdbufs == 2


@pytest.mark.parametrize("values", [
    (0,), (0, 1, 0), (1, 0, 1), (3, 3), (4, 3), (UINT64_MAX + 1,), (True,), (1.0,),
])
def test_invalid_event_values(values):
    g, c = branch("g", GPU), branch("c", CPU)
    edges = tuple(handoff(g, c, i, event_value=value) for i, value in enumerate(values, 1))
    invalid(plan((g, c), edges), "event")


@pytest.mark.parametrize("order,value", [(2, 2), (4, 2), (4, 1)])
def test_independent_signals_cannot_share_event(order, value):
    g, c, n = branch("g", GPU), branch("c", CPU), branch("n", NPU)
    edges = (handoff(g, n), handoff(c, n, 2, signal_order=order, event_value=value))
    invalid(plan((g, c, n), edges), "duplicate event" if value == 1 else "causal signal order")


def test_uint64_monotonic_per_event_in_signal_order():
    g, c = branch("g", GPU), branch("c", CPU)
    edges = (handoff(g, c, 2, event_value=UINT64_MAX), handoff(g, c),
             handoff(g, c, 3, event_id="other", event_value=1))
    assert verify_unison_schedule(plan((g, c), edges)).passed
    invalid(plan((g, c), (replace(edges[0], signal_order=0), *edges[1:])), "strictly increasing")


@pytest.mark.parametrize("change,match", [
    (dict(coherency=CoherencyProtocol.PLAIN_DEVICE_FLAG), "plain"),
    (dict(uses_plain_noncoherent_flag=True), "plain"),
    (dict(coherency=CoherencyProtocol.COHERENT_DEVICE_QUALIFIER), "coherent"),
    (dict(gpu_to_cpu_atomic_word=False), "atomic_uint"),
    (dict(uses_wait_for_event_acquire=False), "waitForEvent"),
])
def test_apple_event_coherency(change, match):
    g, c = branch("g", GPU), branch("c", CPU)
    a, b = (c, g) if "uses_wait_for_event_acquire" in change else (g, c)
    edge = handoff(a, b, coherency=CoherencyProtocol.DEVICE_ACQ_REL)
    schedule = plan((a, b), (edge,))
    assert verify_unison_schedule(schedule).passed
    for arch in ("Apple10", "APPLE10-family", "M5 Ultra"):
        invalid(updated(schedule, target_arch=arch, handoffs=(replace(edge, **change),)), match)


@pytest.mark.parametrize("arch", ["gfx942", "MI300X", "unknown"])
def test_uncertified_plain_device_flags(arch):
    g, c = branch("g", GPU), branch("c", CPU)
    schedule = updated(plan((g, c)), target_arch=arch)
    for change in (dict(coherency=CoherencyProtocol.PLAIN_DEVICE_FLAG),
                   dict(uses_plain_noncoherent_flag=True)):
        invalid(updated(schedule, handoffs=(handoff(g, c, **change),)), "plain")


@pytest.mark.parametrize("field,value", [("cross_episode_state", True), ("wipes_scratch_on_exit", False)])
def test_static_isolation(field, value):
    g = branch("g", GPU)
    invalid(plan((g,), **{field: value}), field)
    invalid(plan((replace(g, **{field: value}),)), field)


def test_gpu_cannot_be_a_host_pool():
    g = branch("g", GPU)
    for bad in (replace(g, is_gpu_claimed_as_host_pool=True), replace(g, engine=ENGINES[CPU]),
                replace(g, role=CPU)):
        invalid(plan((bad,)), "H4_ZERO_GPU")


def test_every_ring_is_verified():
    ring = RingProtocol(2, 5)
    schedule = plan((branch("g", GPU),), ring_protocols=(ring,))
    assert verify_unison_schedule(schedule).passed
    invalid(updated(schedule, ring_protocols=(ring, replace(ring, flip_on_wrap=False))), "ring 1")


def test_replay_preserves_join_and_charges_only_exposed_latency():
    g, c = branch("g", GPU), branch("c", CPU, us=80.)
    join = branch("join", GPU, 1, 10., cmdbuf_id="second")
    schedule = plan((join, c, g), (handoff(c, join),), baseline_us=125.)
    graph = fabric(HandoffLink("host", "graphics", 25., 3.))
    result, report = evaluate_unison_plan(schedule, graph)
    assert isinstance(report, TimelineEvalReport)
    assert report.handoff_overhead_us == 25.
    assert report.makespan_us == result.predicted_replay_us == max(100., 80. + 25.) + 10.
    assert result.overlap_us == 80. and result.admitted
    assert not evaluate_unison_plan(schedule, graph, noise_us=10.)[0].admitted


def test_asymmetric_async_and_copy_prices_with_overrides():
    g, c, tail = branch("g", GPU, us=40.), branch("c", CPU, us=10.), branch("tail", GPU, 1, 50.)
    edges = (handoff(g, c, asynchronous=True, handoff_bytes=100000, hops=2),
             handoff(c, tail, 2, handoff_bytes=100000))
    schedule = plan((g, c, tail), edges)
    graph = fabric(HandoffLink("graphics", "host", 9., 3.),
                   HandoffLink("host", "graphics", 11., 4., zero_copy=False))
    result, report = evaluate_unison_plan(schedule, graph)
    assert report.handoff_overhead_us == 2 * 3. + 11. + 2.
    assert report.makespan_us == 119.
    assert result.overlap_us == 0. and not result.admitted
    prices = {("graphics", "host"): 5., "h2": 6.}
    _, override = evaluate_unison_plan(schedule, graph, link_latencies_us=prices)
    assert override.handoff_overhead_us == 2 * 5. + 6. + 2.
    measured = updated(schedule, handoffs=(edges[0], replace(edges[1], measured_handoff_us=8.)),
                       per_hop_handoff_us=4.)
    _, observed = evaluate_unison_plan(measured, graph)
    assert observed.handoff_overhead_us == 2 * 4. + 8.
    with pytest.raises(ValueError, match="missing directed"):
        evaluate_unison_plan(schedule, fabric(graph.links[0]))


def test_three_engine_fanout_reuses_producer_once():
    g = branch("g", GPU, us=20., dram_bytes=100000)
    c, n = branch("c", CPU, us=90.), branch("n", NPU, us=80.)
    schedule = plan((g, c, n), (handoff(g, c), handoff(g, n, 2)), two_engine_replay_us=120.)
    graph = fabric(HandoffLink("graphics", "host", 3., 1.), HandoffLink("graphics", "matrix", 7., 2.))
    result, report = evaluate_unison_plan(schedule, graph)
    assert report.dram_bytes_total == g.dram_bytes
    assert dict(report.lane_finish_us) == {"graphics": 20., "host": 113., "matrix": 107.}
    assert result.predicted_replay_us == 113. and result.overlap_us == 80.
    assert result.admitted and result.third_engine_gain_frac == pytest.approx(7 / 120)
    slower, _ = evaluate_unison_plan(updated(schedule, two_engine_replay_us=118.), graph)
    assert not slower.admitted


def test_shared_bus_removes_available_overlap_even_in_zero_latency_replay():
    branches = tuple(branch(role.value, role, us=10., dram_bytes=10**6) for role in (CPU, GPU))
    schedule = plan(branches, baseline_us=21.)
    fast, free = evaluate_unison_plan(schedule, fabric(cap=200.))
    slow, busy = evaluate_unison_plan(schedule, fabric(cap=100.))
    assert free.makespan_us == 10. and fast.overlap_us == 10. and fast.admitted
    assert busy.makespan_us == 20. and busy.max_stretch == 2.
    assert slow.overlap_us == 0. and not slow.admitted
    assert busy.dram_bytes_total == free.dram_bytes_total == 2 * 10**6


def test_selection_ranks_valid_candidates_and_preserves_baseline():
    g, c = branch("g", GPU), branch("c", CPU)
    a = plan((g, c))
    b = updated(a, schedule_id="also fast")
    slow = updated(a, replay_us=150.)
    bad = updated(a, replay_us=90., wipes_scratch_on_exit=False)
    with pytest.raises(UnisonVerificationError):
        select_unison_schedule([slow, bad], baseline_us=200.)
    expected = min((a, b), key=lambda s: s.schedule_digest)
    for candidates in ([slow, a, b, bad], [bad, b, a, slow]):
        winner, result = select_unison_schedule(candidates, baseline_us=200., strict_verify=False)
        assert winner is expected and result.predicted_replay_us == 110.
    for candidates in ([], [a], [slow], [bad], [plan((g, c), (handoff(g, c),), replay_us=90.)]):
        winner, result = select_unison_schedule(candidates, baseline_us=110., strict_verify=False)
        assert winner is None and not result.admitted


def test_third_engine_must_beat_fastest_valid_gpu_cpu_candidate_by_five_percent():
    pair = plan((branch("g", GPU), branch("c", CPU)), replay_us=100.)
    triple = plan(pair.branches + (branch("n", NPU),), replay_us=96.)
    for candidates in ((pair, triple), (triple, pair)):
        winner, _ = select_unison_schedule(candidates, baseline_us=200., two_engine_replay_us=110.)
        assert winner is pair
    triple = updated(triple, replay_us=95.)
    winner, result = select_unison_schedule([triple, pair], baseline_us=200., two_engine_replay_us=110.)
    assert winner is triple and result.third_engine_gain_frac == 0.05


def test_deterministic_digest_covers_nested_placement_and_measurements():
    g, c = branch("g", GPU), branch("c", CPU)
    schedule = plan((g, c), (handoff(g, c),))
    digest = schedule.schedule_digest
    assert len(digest) == 64 and digest == compute_schedule_digest(schedule)
    assert digest == compute_schedule_digest(dict(reversed(asdict(schedule).items())))
    assert digest == compute_schedule_digest(dict(
        schedule_id="test", target_arch="Apple10", branches=(g, c), handoffs=(handoff(g, c),),
        baseline_us=200., zero_handoff_makespan_us=100., replay_us=110.,
    ))
    assert digest == plan((g, c), (handoff(g, c),)).schedule_digest
    for change in (dict(replay_us=112.), dict(branches=(replace(g, sram_bytes=1), c)),
                   dict(handoffs=(handoff(g, c, asynchronous=True),)),
                   dict(ring_protocols=(RingProtocol(2, 3),))):
        assert updated(schedule, **change).schedule_digest != digest
        invalid(replace(schedule, **change), "schedule_digest")
    invalid(replace(schedule, schedule_digest="0" * 64), "schedule_digest")


def test_structure_and_endpoint_consistency():
    g, c = branch("g", GPU), branch("c", CPU)
    edge = handoff(g, c)
    invalid(plan(()), "non-empty")
    invalid(plan((g, g)), "duplicate branch_id")
    invalid(plan((g, replace(c, op_ids=g.op_ids))), "duplicate op_id")
    invalid(plan((g, c), (edge, edge)), "duplicate handoff_id")
    invalid(plan((g, c), (handoff(g, g),)), "self-handoff")
    invalid(plan((g,), (edge,)), "unknown handoff branch")
    invalid(plan((g, c), (replace(edge, dst_queue_id="wrong"),)), "endpoint")
    invalid(plan((replace(g, predecessors=("missing",)), c)), "unknown predecessor")
    invalid(plan((replace(g, depends_on_handoffs=("h1",)), c), (edge,)), "misdirected")


@pytest.mark.parametrize("change", [
    dict(noise_us=-1), dict(replay_us=float("nan")), dict(baseline_us=float("inf")),
    dict(zero_handoff_makespan_us=True), dict(two_engine_replay_us=-1), dict(per_hop_handoff_us=-1),
])
def test_invalid_schedule_timings(change):
    invalid(plan((branch("g", GPU),), **change), "finite and nonnegative")


@pytest.mark.parametrize("change", [
    dict(solo_us=-1), dict(dram_bytes=True), dict(sram_bytes=1.0), dict(program_order=False),
])
def test_invalid_branch_costs(change):
    invalid(plan((branch("g", GPU, **change),)), "invalid")


@pytest.mark.parametrize("change", [
    dict(hops=True), dict(hops=0), dict(handoff_bytes=-1), dict(handoff_bytes=False),
    dict(wait_order=True), dict(signal_order=-1), dict(measured_handoff_us=float("inf")),
])
def test_invalid_handoff_costs_and_positions(change):
    g, c = branch("g", GPU), branch("c", CPU)
    invalid(plan((g, c), (handoff(g, c, **change),)), "invalid|positive")


def test_invalid_estimator_and_admission_inputs():
    for hops in (0, -1, 0.5, True):
        with pytest.raises(ValueError):
            observed_per_hop_handoff_us(3., 1., 1., hops)
    for price in (-1., float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            admit_unison((20., 10.), 20., (price,), 25., 30.)
    with pytest.raises(ValueError):
        admit_unison((20., 10.), 20., (), 25., 30., num_engines=True)
