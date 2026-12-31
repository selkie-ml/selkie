"""Regression tests for parallel serving infrastructure."""


def test_runtime_planning_respects_cpu_admission():
    from selkie.backends.selkie_rt import SelkieRtSession, load_selkie_rt_ext
    from selkie.runtime import SpecCurve, allocate_ragged_trees
    from selkie.tests.test_selkie_rt_cpp20 import PLAN, tree_dict
    from selkie.tests.test_unified_whole_m5u_serving import CPU, M1, M8

    calls = []

    class CountingCpu:
        def submit(self, args):
            calls.append("submit")
            return args["tick_id"]

        def wait(self, ticket, timeout):
            calls.append("wait")
            return ticket

        def wipe(self):
            return dict(verified_zero=True, verify_zero_u64=0, allocation_count=0,
                        residency_detached=True, live_resources=0, quarantined=False)

        def device_info(self):
            return dict(healthy=True)

    gpu = load_selkie_rt_ext(tracked=True).create_mock_engine_vtable("gpu", 0)
    curves = (SpecCurve(.8), SpecCurve(.51))
    with SelkieRtSession(PLAN, gpu=gpu, cpu=CountingCpu(), tracked=True) as session:
        for token in [0, 1, 2] * 10 + [0]:
            session.tier0_commit(token)
        # The higher bandwidth primary leaves no safe overlap for the CPU.
        for demand, budget in ((M8, 16), (M1, 8)):
            result = session.run_tick(primary_demand=demand, bg_candidates=(CPU,),
                                      tier0_root=1, kkt_curves=curves, kkt_row_budget=budget)
            if demand == M8:
                assert result["plan"]["rejected_bg"] == ((CPU.chunk_id, "no_safe_overlap"),)
                assert calls == []
                assert result["cpu_result"] is None and "cpu" not in result["timings"]
                assert result["overlap_ms"] == 0
            else:
                assert result["plan"]["bg_admitted"] == ("cpu",)
                assert calls == ["submit", "wait"]
                assert result["cpu_result"]["checksum"] == result["plan"]["tick_id"]
            assert result["tier0_candidates"]
            assert result["kkt_plan"] == tree_dict(allocate_ragged_trees(curves, budget))
            assert result["heap_allocs"] == 0


def _dispatch(name, start, end, **metrics):
    from selkie.counters import KernelCounterRecord

    return KernelCounterRecord(name, name, "in_situ_whole_graph", end - start,
                               granularity="dispatch", op_ids=(name,),
                               start_us=start, end_us=end, **metrics)


def test_counter_intervals_require_complete_consistent_timestamps():
    from dataclasses import replace

    import pytest

    from selkie.counters import ResidualCalibrator
    from selkie.target import SYNTHETIC_M5U_PROFILE

    row = _dispatch("compute", 0, 8)
    for change in (dict(start_us=None), dict(end_us=None), dict(start_us=-1, end_us=7),
                   dict(end_us=float("inf")), dict(start_us=float("nan")), dict(start_us=True),
                   dict(start_us=8), dict(start_us=9), dict(gpu_us=8.01)):
        with pytest.raises(ValueError):
            replace(row, **change)
    with pytest.raises(ValueError, match="cannot mix"):
        ResidualCalibrator(SYNTHETIC_M5U_PROFILE).attribute(
            [row, replace(row, start_us=None, end_us=None)], total_obs_us=10)


def test_counter_union_counts_gaps_and_preserves_measured_provenance():
    from dataclasses import replace

    from selkie.counters import CounterAttributionReport, ResidualCalibrator
    from selkie.target import SYNTHETIC_M5U_PROFILE

    cal = ResidualCalibrator(SYNTHETIC_M5U_PROFILE)
    rows = [_dispatch("late", 12, 14), _dispatch("copy", 2, 10),
            _dispatch("nested", 3, 4), _dispatch("compute", 0, 8)]
    report = cal.attribute(rows, total_obs_us=15)
    assert report.total_obs_is_measured and report.unattributed_us == 3
    assert CounterAttributionReport.from_dict(report.to_dict()) == report
    inferred = cal.attribute(rows)
    assert inferred.total_obs_us == 12 and not inferred.total_obs_is_measured
    legacy = cal.attribute([replace(r, start_us=None, end_us=None) for r in rows])
    assert legacy.total_obs_us == 19 and not legacy.total_obs_is_measured
    whole = cal.attribute([replace(rows[-1], granularity="whole_graph")])
    assert whole.total_obs_us == 8 and whole.total_obs_is_measured


def test_counter_rewrite_requires_credible_overlap_and_complete_evidence():
    from dataclasses import replace

    from selkie.counters import ResidualCalibrator
    from selkie.lower.counter_guided import diagnose_rewrites, verify_and_accept_rewrite
    from selkie.target import SYNTHETIC_M5U_PROFILE as profile

    cal = ResidualCalibrator(profile)
    base = _dispatch("compute", 0, 8, stack_spill_gbs=100.)
    clean = replace(base, stack_spill_gbs=20.)
    copy = _dispatch("copy", 2, 10)
    before = cal.attribute([base, copy], total_obs_us=12)
    proposal, = diagnose_rewrites(before, profile)

    def verify(*rows, baseline=before, total=10, **options):
        after = cal.attribute(rows, total_obs_us=total)
        return verify_and_accept_rewrite(baseline, after, proposal, profile, parity_ok=True, **options)

    accepted = verify(clean, copy)
    assert accepted.accepted and accepted.counter_improvement_pct == 80
    assert "numerical_parity" in verify(clean, copy, max_ulp=1).rejection_reasons
    assert "insufficient_counter_drop" in verify(replace(clean, stack_spill_gbs=51.), copy).rejection_reasons
    assert "perturbation" in verify(clean, replace(copy, perturbation_pct=3.),
                                    max_perturbation_pct=10).rejection_reasons
    hot = replace(copy, working_set_bytes=4 * profile.knowledge.memory.outer_cache().full_hit_bytes,
                  cache_hit_pct=95.)
    assert "mirage" in verify(clean, hot).rejection_reasons

    single = cal.attribute([base], total_obs_us=12)
    duplicate = cal.attribute([base, copy, copy], total_obs_us=12)
    untimed = [replace(r, start_us=None, end_us=None) for r in (clean, copy)]
    for outcome in (
        verify(*untimed),
        verify(replace(clean, gpu_us=15, end_us=15), _dispatch("copy", 2, 12)),
        verify(clean, _dispatch("copy", 4, 12)),  # Union exceeds the limit, both durations fit.
        verify(clean, _dispatch("copy", 11, 12)),  # Total work fits but one interval lies outside.
        verify(clean, copy, total=None),
        verify(clean),
        verify(clean, replace(copy, op_ids=())),
        verify(base, replace(base, op_ids=(), stack_spill_gbs=0.), baseline=single),
        verify(base, replace(base, start_us=1, end_us=9, stack_spill_gbs=0.), baseline=single),
        verify(clean, copy, replace(copy, op_ids=())),
        verify(clean, copy, replace(copy, start_us=1, end_us=9)),
        verify(clean, copy, baseline=duplicate),
        verify(clean, copy, copy, baseline=duplicate),
    ):
        assert not outcome.accepted and "incomplete_graph_coverage" in outcome.rejection_reasons


def test_counter_disjoint_intervals_still_require_summed_work_to_fit():
    from dataclasses import replace

    from selkie.counters import ResidualCalibrator
    from selkie.lower.counter_guided import diagnose_rewrites, verify_and_accept_rewrite
    from selkie.target import SYNTHETIC_M5U_PROFILE as profile

    cal = ResidualCalibrator(profile)
    compute = _dispatch("compute", 0, 8, stack_spill_gbs=100.)
    copy = _dispatch("copy", 8, 16)
    before = cal.attribute([compute, copy], total_obs_us=18)
    proposal, = diagnose_rewrites(before, profile)
    rows = [replace(compute, stack_spill_gbs=20.), copy]
    for total in (10, 16):
        after = cal.attribute(rows, total_obs_us=total)
        outcome = verify_and_accept_rewrite(before, after, proposal, profile, parity_ok=True)
        assert outcome.accepted == (total == 16)
        assert ("incomplete_graph_coverage" in outcome.rejection_reasons) == (total == 10)


def test_timeline_lane_exclusivity_is_local_to_engine_and_queue():
    from dataclasses import replace

    from selkie.algebra.timeline import Scope, SyncEdge, TimelineGraph, TimelineNode, evaluate_timeline
    from selkie.tests.test_hardening_algebra import _timeline_fabric

    fabric = _timeline_fabric()
    first = TimelineNode("a", 0, "gpu", "x", "q", "cb", 0, solo_compute_us=10)
    second = replace(first, op_id="b")
    other_queue = replace(second, queue_id="other")

    def check(node, expected, edges=()):
        report = evaluate_timeline(TimelineGraph((first, node), edges), fabric)
        assert report.makespan_us == expected
        assert report.lane_finish_us == (("x", expected),)

    check(other_queue, 10)
    check(second, 20)
    check(other_queue, 20, (SyncEdge("a", "b", Scope.ENGINE, "event"),))
    check(replace(second, engine_id="other", solo_compute_us=5), 10)


_DELTA_SEMANTICS = ("parallel", "parallel", "parallel", "arbitrary")


def test_chunked_delta_plan_parallelizes_heads():
    from dataclasses import replace

    from selkie.lower.tpu_plan import lower_tpu_execution_plan
    from selkie.models.qwen4 import Qwen4Config, qwen4_35b_a3b
    from selkie.ops import OpKind
    from selkie.target import TPU_HARDWARE_PROFILES

    # The portable verifier admits at most eight rows. Use an eight-row chunk
    # for this plan and exercise the full 64-row kernel separately below.
    model = qwen4_35b_a3b(Qwen4Config.tiny(max_verify_m=8, layers=1))
    visit, = model.visits
    delta = next(op for op in visit.ops if op.op is OpKind.GatedDeltaNet)
    chunked = replace(delta, attrs=tuple(dict(delta.attrs, chunk_c=8).items()))
    ops = tuple(chunked if op is delta else op for op in visit.ops)
    model = replace(model, visits=(replace(visit, ops=ops),))
    for arch, group in (("v5e", 2), ("v6e", 4)):
        plan = lower_tpu_execution_plan(model, TPU_HARDWARE_PROFILES[f"tpu_{arch}_1"])
        launch = next(x for x in plan.launches if x.family == "chunked_gated_deltanet")
        assert launch.grid == (1, 4 // group, group, 1)
        assert launch.semantics == _DELTA_SEMANTICS


def test_chunked_delta_kernel_parallelizes_heads():
    from functools import partial

    import numpy as np
    import pytest

    jax = pytest.importorskip("jax")
    from selkie import numpy_ref
    from selkie.backends.tpu_pallas.kernels.chunked_gated_deltanet import chunked_gated_deltanet
    from selkie.tests.test_tpu_pallas import _matrix_audit, _matrix_delta_fixture

    raw, args = _matrix_delta_fixture(71)
    expected_y, expected_state = numpy_ref.ref_gated_deltanet_chunked(*raw, dtype=np.float64)
    for arch, group in (("v5e", 2), ("v6e", 4)):
        fn = partial(chunked_gated_deltanet, arch=arch)
        graph = jax.make_jaxpr(fn)(*args)
        launch, = (eq.params for eq in graph.eqns if eq.primitive.name == "pallas_call")
        assert launch["grid_mapping"].grid == (1, 4 // group, group, 2)
        assert launch["compiler_params"].dimension_semantics == _DELTA_SEMANTICS
        _matrix_audit(fn, args, arch, 2.05)
        y, state = fn(*args, interpret=True)
        np.testing.assert_allclose(y, expected_y, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(state, expected_state, rtol=1e-4, atol=1e-4)
