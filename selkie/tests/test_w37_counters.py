"""CPU-only counter, schedule replay and training calibration checks."""
from dataclasses import dataclass, replace
from itertools import product
import json
import math
from unittest.mock import Mock, PropertyMock, patch

import pytest

from selkie.backends.apple_ane.counter_capture import normalize_ane_record, summarize_ane_stats
from selkie.backends.rocm_hip import stage_open
from selkie.calibrate import TrainingObservation, fit_training_hierarchy
from selkie.counters import (
    KernelCounterRecord, ResidualCalibrator, _platform_metric, counter_availability,
    normalize_record, resolve_counter_metric,
)
from selkie.lower.counter_guided import (
    CounterGuidedRewriteLoop, RewriteRuleId as Rule, _state_hash, diagnose_rewrites,
)
from selkie.models.llama import llama3_8b
from selkie.target import SYNTHETIC_M5U_PROFILE as M5
from selkie.train_sim import TrainingConfig, simulate_training


BASE = dict(op_name="dot", kernel_family="dense", capture_mode="in_situ_whole_graph", gpu_us=100.)
PRESSURES = {"launch_tax_ratio", "compute_pipe_util", "bw_util", "spill_pressure",
             "locality_miss_pressure", "occupancy_deficit"}


@pytest.mark.parametrize("backend,alias,vendor,metric", [
    ("metal4", "metal", "apple", "stack_spill_gbs"),
    ("cuda_cute", "cuda", "nvidia", "registers_per_thread"),
    ("rocm_hip", "rocm", "amd", "cycles"),
    ("tpu_pallas", "tpu", "google", "copy_overhead_pct"),
    ("cpu_sme", "cpu", "apple", "l1d_miss_rate_pct"),
    ("apple_ane", "ane", "apple", "host_enqueue_us"),
])
def test_backend_contract(backend, alias, vendor, metric):
    row = normalize_record(alias, **BASE, **{metric: 0})
    assert row.vendor == vendor
    assert row == normalize_record(backend, **BASE, **{metric: 0})
    assert KernelCounterRecord.from_dict(json.loads(json.dumps(row.to_dict()))) == row
    view = counter_availability(row, alias)
    assert view["backend"] == backend
    assert view["observed"] == {metric} <= view["supported"]
    assert view["missing"] == view["supported"] - {metric}
    empty = counter_availability(normalize_record(backend, **BASE), backend)
    assert empty["supported"] == view["supported"] == empty["missing"]
    assert not empty["observed"]
    assert empty["normalized_pressures"] == dict.fromkeys(PRESSURES)


def test_normalized_pressures_use_only_typed_fields():
    row = normalize_record("metal", **BASE, host_enqueue_us=0, hw_exec_us=25,
                           alu_f32_pct=20, alu_f16_pct=85, tensor_unit_pct=70,
                           dram_read_gbs=60, dram_write_gbs=80, stack_spill_gbs=18,
                           reg_spill_gbs=12, l1_hit_pct=80, cache_hit_pct=50,
                           occupancy_pct=60, target_occupancy_pct=80)
    with patch.object(KernelCounterRecord, "extra_vendor_metrics",
                      new_callable=PropertyMock, side_effect=AssertionError):
        view = counter_availability(row, "metal", peak_bw_gbs=100)
    assert view["normalized_pressures"] == pytest.approx(dict(
        launch_tax_ratio=0., compute_pipe_util=.85, bw_util=1., spill_pressure=.3,
        locality_miss_pressure=.2, occupancy_deficit=.25))
    fallback = replace(row, target_occupancy_pct=0, l1_hit_pct=None, ane_sram_spill=False)
    p = counter_availability(fallback)["normalized_pressures"]
    assert p["bw_util"] is None and p["spill_pressure"] == 0
    assert p["locality_miss_pressure"] == .5 and p["occupancy_deficit"] == .4
    p = counter_availability(replace(row, l1d_miss_rate_pct=0, ane_sram_spill=True,
                                     hw_exec_us=0))["normalized_pressures"]
    assert p["locality_miss_pressure"] == 0 and p["spill_pressure"] == 1
    assert p["launch_tax_ratio"] is None


def test_ingestion_conflicts_and_legacy_resolver_precedence():
    for backend, values in (
        ("unknown", {}),
        ("ane", dict(hw_exec_us=0, extra_vendor_metrics=(("ANE.HW_EXEC_US", 120),))),
        ("ane", dict(hw_exec_us=120, extra_vendor_metrics=(("ane.hw_exec_ns", 120),))),
        ("tpu", dict(copy_overhead_pct=10, extra_vendor_metrics=(("copy_pct", 5),))),
        ("tpu", dict(extra_vendor_metrics=(("hlo_copy_overhead_pct", 6), ("copy_pct", 5)))),
    ):
        with pytest.raises(ValueError):
            normalize_record(backend, **BASE, **values)
    row = normalize_record("ane", **BASE, hw_exec_us=0, extra_vendor_metrics=(
        ("ane.hw_exec_us", 0), ("custom", 10), ("ane.host_enqueue_us", 12)))
    assert resolve_counter_metric(row, "hw_exec_us", "custom") == 0
    assert resolve_counter_metric(row, "host_enqueue_us", "custom") == 10
    assert resolve_counter_metric(row, "host_enqueue_us") == 12
    assert "host_enqueue_us" not in counter_availability(row)["observed"]
    with pytest.raises(ValueError):
        counter_availability(row, "unknown")


def test_ane_dispatch_and_legacy_capture():
    row = normalize_ane_record("dot", dict(hw_exec_us=120, host_enqueue_us=45))
    assert (row.hw_exec_us, row.host_enqueue_us) == (120., 45.)
    assert counter_availability(row)["normalized_pressures"]["launch_tax_ratio"] == .375
    data = row.to_dict()
    del data["hw_exec_us"], data["host_enqueue_us"]
    legacy = KernelCounterRecord.from_dict(data)
    assert legacy.hw_exec_us is legacy.host_enqueue_us is None
    assert counter_availability(legacy, "ane")["normalized_pressures"] == dict.fromkeys(PRESSURES)
    for record in (row, legacy):
        for name, value in (("hw_exec_us", 120), ("host_enqueue_us", 45)):
            assert resolve_counter_metric(record, name) == resolve_counter_metric(record, "ane." + name) == value
        assert _platform_metric(record, "ane_enqueue_ratio") == pytest.approx(27.272727272727273, rel=1e-6)
        proposal, = diagnose_rewrites([record], M5)
        assert proposal.rule_id == Rule.ANE_BATCH_DISPATCH_AMORTIZE


def test_ane_zero_and_missing_timings():
    missing = normalize_ane_record("dot", dict(perf_stats_available=True, hw_exec_us=math.nan))
    raw = dict(missing.extra_vendor_metrics)
    assert missing.gpu_us == 1e-6 and missing.hw_exec_us is missing.host_enqueue_us is None
    assert raw["ane.synthetic_duration"] == 1 and raw["ane.perf_stats_available"] == 0
    assert "ane.hw_exec_us" not in raw and "ane.host_enqueue_us" not in raw
    sample = dict(hw_exec_us=0, hw_exec_ns=5000, host_enqueue_us=0)
    zero = normalize_ane_record("dot", sample)
    assert zero.hw_exec_us == zero.host_enqueue_us == 0
    assert dict(zero.extra_vendor_metrics)["ane.synthetic_duration"] == 1
    host = normalize_ane_record("dot", dict(host_total_us=15))
    assert host.gpu_us == 15 and host.hw_exec_us is None
    assert "ane.synthetic_duration" not in dict(host.extra_vendor_metrics)
    summary = summarize_ane_stats([{}, sample, dict(hw_exec_ns=8000, host_total_us=10)])
    assert summary["count"] == 3
    assert summary["hw_exec_us"] == {"min": 0., "max": 8., "median": 4.}
    assert summary["host_total_us"]["min"] == 10
    assert summary["hw_exec_frac"]["median"] == pytest.approx(.8)


def test_staged_counter_contract():
    audit, archive = stage_open.build()
    assert archive and audit["hits"] == 0
    source = stage_open.manifest()["selkie/counters.py"]
    assert b"def normalize_record(" in source and b"def counter_availability(" in source
    assert b"def _bank_counts" not in source


def _report(us, *metrics):
    rows = [normalize_record("metal", op_name=chr(97 + i), kernel_family="dense",
                             capture_mode="in_situ_whole_graph", gpu_us=us / len(metrics), **values)
            for i, values in enumerate(metrics)]
    return ResidualCalibrator(M5).attribute(rows, total_obs_us=us)


def test_structural_schedule_keys():
    @dataclass
    class Schedule:
        tiles: tuple

    tags = {Rule.MMU_COALESCE_OR_REPACK, "norm", 1}
    left = Schedule((dict(x=[tags], obs_us=2), frozenset({1, 2})))
    right = Schedule((dict(elapsed_ms=3, x=[set(reversed(list(tags)))]), frozenset({2, 1})))
    assert _state_hash(left) == _state_hash(right)
    assert _state_hash(left, lambda x: x) != _state_hash(right, lambda x: x)
    assert _state_hash([1, 2]) != _state_hash((1, 2))
    with pytest.raises(TypeError, match="state_key"):
        _state_hash(object())
    assert _state_hash(object(), lambda x: "fixed") == _state_hash("fixed")


def test_cycle_rejected_before_capture_and_passive_commit():
    reports = [
        _report(100, dict(launch_limiter_pct=90), dict(launch_limiter_pct=60)),
        _report(90, dict(launch_limiter_pct=0), dict(launch_limiter_pct=60)),
    ]
    capture, verify = Mock(side_effect=reports), Mock(return_value=True)
    commits = []

    def commit(state, report, proposal, outcome):
        commits.append((report, proposal, outcome))
        state.clear()

    loop = CounterGuidedRewriteLoop(M5)
    result = loop.run({"tile": 0}, capture, lambda s, p: dict(tile=1 - s["tile"], gpu_us=90),
                      verify, on_commit=commit)
    accepted, cycle = result.steps
    assert accepted.applied and not cycle.applied
    assert cycle.verification.rejection_reasons == ("cycle_detected",)
    assert capture.call_count == 2 and verify.call_count == 1
    assert commits == [(reports[1], accepted.proposal, accepted.verification)]
    assert loop.state["tile"] == 1 and result.final_report is reports[1]


def test_failed_candidate_is_also_visited():
    capture = Mock(side_effect=[
        _report(100, dict(launch_limiter_pct=90), dict(launch_limiter_pct=60)),
        _report(90, dict(launch_limiter_pct=0), dict(launch_limiter_pct=0)),
    ])
    verify, commit = Mock(return_value=False), Mock()
    result = CounterGuidedRewriteLoop(M5).run(0, capture, lambda s, p: 1, verify, on_commit=commit)
    assert result.steps[-1].verification.rejection_reasons == ("cycle_detected",)
    assert capture.call_count == 2 and verify.call_count == 1 and not commit.called


def test_cooldown_and_accepted_rule_cannot_repeat():
    reports = [
        _report(100, dict(launch_limiter_pct=100, mmu_limiter_pct=80), dict(launch_limiter_pct=40)),
        _report(90, dict(launch_limiter_pct=50, mmu_limiter_pct=80), dict(launch_limiter_pct=40)),
        _report(80, dict(launch_limiter_pct=50, mmu_limiter_pct=80), dict(launch_limiter_pct=0)),
        _report(70, dict(launch_limiter_pct=50, mmu_limiter_pct=0), dict(launch_limiter_pct=0)),
    ]
    result = CounterGuidedRewriteLoop(M5).run(
        0, reports.__getitem__, lambda s, p: s + 1, lambda *args: True, max_iters=6)
    assert [(p.op_name, p.expected_counter_target) for p in result.accepted_proposals] == [
        ("a", "launch_limiter_pct"), ("b", "launch_limiter_pct"), ("a", "mmu_limiter_pct")]
    assert len(result.steps) == 3


@pytest.mark.parametrize("after,minimum,accepted", [(98.5, 0., False), (98., 0., True), (98., 3., False)])
def test_noise_hysteresis(after, minimum, accepted):
    reports = [_report(100, dict(launch_limiter_pct=90)), _report(after, dict(launch_limiter_pct=0))]
    commit = Mock()
    loop = CounterGuidedRewriteLoop(M5, min_speedup_pct=minimum)
    result = loop.run(0, reports.__getitem__, lambda s, p: 1, lambda *args: True,
                      noise_pct=1., on_commit=commit)
    assert result.steps[0].applied is accepted and commit.called is accepted


def test_neutral_spill_cleanup_cannot_accumulate_slowdowns():
    reports = [
        _report(100, dict(stack_spill_gbs=150), dict(stack_spill_gbs=100)),
        _report(100.2, dict(stack_spill_gbs=0), dict(stack_spill_gbs=100)),
        _report(100.4, dict(stack_spill_gbs=0), dict(stack_spill_gbs=0)),
    ]
    loop = CounterGuidedRewriteLoop(M5, allow_neutral_timing_for_spill_cleanup=True)
    result = loop.run(0, reports.__getitem__, lambda s, p: s + 1, lambda *args: True)
    assert [s.applied for s in result.steps] == [True, False]
    assert result.final_report is reports[1]


@pytest.mark.parametrize("invalid", [-1, math.inf, math.nan])
def test_invalid_noise_and_ridge(invalid):
    with pytest.raises(ValueError, match="noise_pct"):
        CounterGuidedRewriteLoop(M5).run(0, None, None, None, noise_pct=invalid)
    with pytest.raises(ValueError, match="ridge"):
        fit_training_hierarchy(M5, [], ridge=invalid)


def _training_data():
    for receipt, hardware, family, revision, codec, batch in product(
            range(3), range(2), range(2), range(2), range(2), (1, 4)):
        offset = 2. + receipt
        work = (4. + receipt + family) * batch
        log_scale = (.12 + .03 * hardware + .04 * family - .02 * revision
                     + .05 * codec + .025 * math.log2(batch))
        yield TrainingObservation(
            f"run{receipt}", ("dense", "attn")[family], offset + work * math.exp(log_scale),
            offset + work, ("cpu", "gpu")[hardware], ("old", "new")[revision],
            ("bf16", "fp16")[codec], batch, offset)


def test_training_hierarchy_and_handoff():
    rows = tuple(_training_data())
    fit = fit_training_hierarchy(M5, rows, revision="new")
    assert fit.committed and fit.baseline_loo_mape_pct - fit.loo_mape_pct >= 1.
    assert fit.train_mape_pct < .1 and fit.loo_mape_pct < 10.
    assert fit.batch_slope == pytest.approx(.025, abs=.001)
    assert fit.revision == "new" and fit.handoff_offset_ms == 3.
    assert fit.family_betas == fit.coeffs.family_beta
    assert set(dict(fit.family_betas)) == {"dense_gemm", "attention"}
    assert all(.50 <= value <= 1.35 for _, value in fit.family_betas)
    exact = fit_training_hierarchy(M5, rows, ridge=0)
    assert exact.loo_mape_pct < 1e-10
    assert math.exp(exact.intercept) == pytest.approx(math.exp(.195))
    baseline = fit_training_hierarchy(M5, (replace(o, actual_ms=o.pred_ms) for o in rows))
    assert not baseline.committed and baseline.baseline_loo_mape_pct == baseline.loo_mape_pct == 0.


def test_grouped_holdout_and_bounds():
    rows = [TrainingObservation(receipt, "dense", actual, 10.) for receipt, actual in
            (("first", 20.), ("first", 20.), ("second", 10.), ("second", 10.))]
    fit = fit_training_hierarchy(M5, rows)
    assert fit.loo_mape_pct == pytest.approx(75.) and not fit.committed
    for actual, bound in ((30., 1.35), (2., .5)):
        row = TrainingObservation("same", "dense", actual, 10.)
        fit = fit_training_hierarchy(M5, [row, row])
        assert fit.committed and fit.loo_mape_pct < 1e-10
        assert fit.coeffs.beta("dense_gemm") == bound
    for sample in ([], rows[:1]):
        fit = fit_training_hierarchy(M5, sample)
        assert not fit.committed and fit.reason == "insufficient_observations"


def test_huber_outlier_and_sub_point_gain():
    typical = TrainingObservation("one", "dense", 12., 10.)
    outlier = replace(typical, receipt="two", actual_ms=1200.)
    fit = fit_training_hierarchy(M5, [typical] * 10 + [outlier])
    assert fit.intercept == pytest.approx(math.log(1.2) + .15 / 10, abs=1e-7)
    tiny = replace(typical, actual_ms=10.05)
    fit = fit_training_hierarchy(M5, [tiny, tiny])
    assert 0 < fit.baseline_loo_mape_pct - fit.loo_mape_pct < 1.
    assert not fit.committed


def test_training_baseline_from_spec_and_invalid_inputs():
    spec, cfg = llama3_8b(layers=1), TrainingConfig(seq_len=32)
    actual = simulate_training(spec, M5, cfg).step_ms
    row = TrainingObservation("one", "dense", actual, spec=spec, cfg=cfg)
    assert fit_training_hierarchy(M5, [row]).baseline_loo_mape_pct == 0.
    with pytest.raises(TypeError):
        fit_training_hierarchy(M5, [{}])
    for invalid in (dict(actual_ms=math.nan), dict(handoff_offset_ms=-1.), dict(batch_size=0),
                    dict(handoff_offset_ms=actual), dict(handoff_offset_ms=1., pred_ms=1.)):
        with pytest.raises(ValueError):
            fit_training_hierarchy(M5, [replace(row, **invalid)])
