"""CPU regressions for counter evidence, calibration replay and whole-chip scheduling."""
from dataclasses import replace

import pytest

from selkie.backends.metal4.counter_capture import normalize_xctrace_summary
from selkie.counters import (
    KernelCounterRecord, PredictedPhysics, ResidualCalibrator, validate_counter_record,
)
from selkie.lower.counter_guided import RewriteRuleId, diagnose_rewrites, verify_and_accept_rewrite
from selkie.runtime.whole_chip_conc import (
    EngineClass, EngineProfile, WholeChipFabric, WorkloadDemand, admit_bg_engines,
    attach_aux_engines, decide_whole_chip_schedule, predict_joint_rates,
)
from selkie.target import SYNTHETIC_M5U_PROFILE as M5


def _record(name="target", us=100, **metrics):
    return KernelCounterRecord(name, name, "in_situ_whole_graph", us, **metrics)


def _verify(before, after, totals, **options):
    calibrator = ResidualCalibrator(M5)
    baseline = calibrator.attribute(before, total_obs_us=totals[0])
    candidate = calibrator.attribute(after, total_obs_us=totals[1])
    proposal = diagnose_rewrites(baseline, M5)[0]
    return verify_and_accept_rewrite(baseline, candidate, proposal, M5, parity_ok=True, **options)


def test_omitted_partials_cannot_prove_elimination():
    before = _record(partials_bytes=67108864)
    data = dict(before.to_dict(), gpu_us=90)
    del data["partials_bytes"]
    after = KernelCounterRecord.from_dict(data)
    result = _verify([before], [after], (100, 90))
    assert not result.accepted
    assert after.partials_bytes is None
    assert "missing_counter" in result.rejection_reasons
    assert result.counter_improvement_pct is None


def test_measured_zero_partials_proves_elimination():
    before = _record(partials_bytes=67108864)
    after = KernelCounterRecord.from_dict(dict(before.to_dict(), gpu_us=90, partials_bytes=0))
    result = _verify([before], [after], (100, 90))
    assert result.accepted
    assert result.counter_improvement_pct == pytest.approx(100)


def test_metal_summary_preserves_missing_and_zero_partials():
    fields = dict(op_name="target", kernel_family="target", gpu_us=90)
    assert normalize_xctrace_summary({}, **fields).partials_bytes is None
    assert normalize_xctrace_summary({}, **fields, partials_bytes=0).partials_bytes == 0


@pytest.mark.parametrize("candidate_ids", [("first",), ()], ids=["duplicate", "omitted"])
def test_duplicate_dispatch_cannot_replace_missing_dispatch(candidate_ids):
    first = _record(granularity="dispatch", op_ids=("first",), stack_spill_gbs=100)
    second = replace(first, op_ids=("second",))
    improved = replace(first, gpu_us=90, stack_spill_gbs=0, op_ids=candidate_ids)
    result = _verify([first, second], [improved, improved], (200, 180))
    assert not result.accepted
    assert "incomplete_graph_coverage" in result.rejection_reasons


def test_repeated_dispatches_without_ids_use_counts():
    first = _record(granularity="dispatch", stack_spill_gbs=100)
    improved = replace(first, gpu_us=90, stack_spill_gbs=0)
    assert _verify([first, first], [improved, improved], (200, 180)).accepted


def test_measured_launch_fusion_may_remove_target_dispatch():
    before = _record(op_ids=("first", "second"), dispatch_count=2, launch_limiter_pct=60)
    after = replace(before, gpu_us=90, op_ids=("first",), dispatch_count=1, launch_limiter_pct=0)
    assert diagnose_rewrites([before], M5)[0].rule_id == RewriteRuleId.LAUNCH_FRAG_FUSE_OR_SIBLING_CB
    assert _verify([before], [after], (100, 90)).accepted


def test_explicitly_allowed_operation_may_disappear():
    target = _record(op_ids=("first",), stack_spill_gbs=100)
    other = _record("other", op_ids=("second",))
    improved = replace(target, gpu_us=90, stack_spill_gbs=0)
    assert _verify([target, other], [improved], (200, 90), allowed_removed_ops=("other",)).accepted


def test_summed_overlapping_dispatches_cannot_certify_elapsed_time():
    # Both dispatches start together. The second still determines the 100 us critical path.
    target = _record(granularity="dispatch", stack_spill_gbs=100)
    other = _record("other", granularity="dispatch")
    improved = replace(target, gpu_us=90, stack_spill_gbs=0)
    result = _verify([target, other], [improved, other], (None, None))
    assert not result.accepted
    assert "incomplete_graph_coverage" in result.rejection_reasons


def test_single_whole_graph_record_supplies_elapsed_time():
    target = _record(granularity="whole_graph", stack_spill_gbs=100)
    improved = replace(target, gpu_us=90, stack_spill_gbs=0)
    result = _verify([target], [improved], (None, None))
    assert result.accepted
    assert result.speedup_pct == pytest.approx(10)


def _verify_spill_cleanup(other, **changes):
    target = _record(stack_spill_gbs=100)
    improved = replace(target, gpu_us=90, stack_spill_gbs=0)
    return _verify([target, other], [improved, replace(other, **changes)], (200, 190))


@pytest.mark.parametrize("before,after", [(80, 80), (39, 40)])
def test_cache_hit_collapse_is_not_limiter_jitter(before, after):
    other = _record("other", working_set_bytes=1024, cache_limiter_pct=before, cache_hit_pct=95)
    result = _verify_spill_cleanup(other, cache_limiter_pct=after, cache_hit_pct=0)
    assert not result.accepted
    assert "other:slc_eviction" in result.new_pathologies


def test_empty_threadgroup_jump_is_not_launch_jitter():
    other = _record("other", launch_limiter_pct=29, empty_tg_fraction=0)
    result = _verify_spill_cleanup(other, launch_limiter_pct=30, empty_tg_fraction=.99)
    assert not result.accepted
    assert "other:launch_frag" in result.new_pathologies


def test_isolated_launch_threshold_jitter_is_allowed():
    other = _record("other", launch_limiter_pct=29, empty_tg_fraction=0)
    assert _verify_spill_cleanup(other, launch_limiter_pct=30).accepted


def test_pooled_mmu_jitter_cannot_hide_one_dispatch_spike():
    target = _record(stack_spill_gbs=100)
    improved = replace(target, gpu_us=90, stack_spill_gbs=0)
    first = _record("other", granularity="dispatch", op_ids=("first",), mmu_limiter_pct=24.3)
    second = replace(first, op_ids=("second",))
    after = [improved, replace(first, mmu_limiter_pct=20), replace(second, mmu_limiter_pct=31)]
    result = _verify([target, first, second], after, (300, 290))
    assert not result.accepted
    assert "other:mmu_thrash" in result.new_pathologies


def _replay(baseline, refreshed):
    records = [_record("a", 120), replace(_record("b", 120), kernel_family="a")]
    validated = [validate_counter_record(r, M5) for r in records]
    return ResidualCalibrator(M5).fit_overlay(validated, baseline, sim_evaluator=lambda _: refreshed)


def test_overlay_preserves_direct_prediction_for_operation_named_like_family():
    result = _replay({"a": PredictedPhysics(100), "b": PredictedPhysics(100)},
                     {"a": PredictedPhysics(240), "b": PredictedPhysics(120)})
    assert result.before_mape_pct == pytest.approx(100 / 6)
    assert result.after_mape_pct == pytest.approx(50)
    assert not result.accepted
    assert "No improvement" in result.rejection_reason


def test_overlay_shares_family_prediction_when_no_other_direct_match():
    result = _replay({"a": PredictedPhysics(200)}, {"a": PredictedPhysics(240)})
    assert result.before_mape_pct == pytest.approx(100 / 6)
    assert result.after_mape_pct == pytest.approx(0)
    assert result.accepted


@pytest.fixture
def fabric():
    gpu = EngineProfile("gpu", EngineClass.SIMT_GPU, 2, 100, 1, 1)
    return attach_aux_engines(WholeChipFabric(100, (gpu,)), cpu_bw_gbs=100, cpu_units=1,
                              accel_bw_gbs=100, accel_units=1)


@pytest.mark.parametrize("cpu_first", [False, True])
def test_indivisible_accelerator_chunk_must_fit_primary_overlap(fabric, cpu_first):
    primary = WorkloadDemand("primary", "gpu", 10, 0)
    cpu = WorkloadDemand("cpu", "cpu", 1, 0)
    accelerator = WorkloadDemand("accelerator", "accel", 20, 0, chunk_ms=20)
    assert predict_joint_rates(fabric, primary, accelerator).n_chunks_b == 0
    candidates = [cpu, accelerator] if cpu_first else [accelerator]
    decision = admit_bg_engines(fabric, primary, candidates)
    assert decision.bg_admitted == (("cpu",) if cpu_first else ())
    assert decision.predicted_union_ms == pytest.approx(10)


@pytest.mark.parametrize("chunk,expected", [(.5, ("cpu",)), (.6, ("cpu", "accel"))])
def test_complete_chunks_must_repay_handoff_after_cpu_admission(fabric, chunk, expected):
    # One chunk fits in 0.9 ms. Spatial handoff costs 0.575 ms more than a time slice.
    fabric = replace(fabric, handoff_spatial_us=600, handoff_timeslice_us=25)
    primary = WorkloadDemand("primary", "gpu", 10, 0)
    cpu = WorkloadDemand("cpu", "cpu", 1, 0)
    accelerator = WorkloadDemand("accelerator", "accel", .9, 0, chunk_ms=chunk)
    assert admit_bg_engines(fabric, primary, [cpu, accelerator]).bg_admitted == expected


@pytest.mark.parametrize("merged_ms,primary_sla", [(2.05, False), (1.5, True)],
                         ids=["slower-than-serial", "primary-stretch"])
def test_merge_must_beat_serial_and_respect_primary_stretch(fabric, merged_ms, primary_sla):
    a = WorkloadDemand("a", "gpu", 1, 100, shares_cold_weights=True, is_primary_sla=primary_sla)
    b = WorkloadDemand("b", "gpu", 1, 100, shares_cold_weights=True)
    decision = decide_whole_chip_schedule(fabric, a, b, mergeable=True, merged_solo_ms=merged_ms)
    assert decision.rates.union_ms == pytest.approx(2.09)
    assert decision.predicted_serial_ms == pytest.approx(2.025)
    assert decision.mode == "time_slice"
    assert decision.predicted_union_ms == pytest.approx(2.025)
    assert decision.predicted_speedup == pytest.approx(1)


def test_implicit_merge_duration_must_respect_primary_stretch(fabric):
    primary = WorkloadDemand("primary", "gpu", 1, 100, shares_cold_weights=True, is_primary_sla=True)
    other = WorkloadDemand("other", "gpu", 2, 100, shares_cold_weights=True)
    decision = decide_whole_chip_schedule(fabric, primary, other, mergeable=True)
    assert decision.mode == "time_slice"
    assert decision.predicted_union_ms == pytest.approx(3.025)
    assert decision.predicted_speedup == pytest.approx(1)
