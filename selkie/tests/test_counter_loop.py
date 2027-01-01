"""CPU-only regression tests for counter ingestion, calibration and verified rewrites."""
from copy import copy
from dataclasses import asdict, fields, replace
import json
import math
import plistlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import selkie
from selkie import cli
from selkie.backends.cuda_cute import counter_capture as cuda
from selkie.backends.metal4 import counter_capture as metal
from selkie.backends.metal4.runner import Metal4EpisodeSession, Metal4Runner
from selkie.backends.tpu_pallas.counter_capture import parse_xprof_trace
from selkie.counters import (
    GIB_TO_GB, CounterAttributionReport, KernelCounterRecord, PhysicsGapAlert,
    PredictedPhysics, ResidualCalibrator, ValidatedCounterRecord, detect_hot_cache_mirage,
    pathology_flags, validate_counter_record, validate_counter_records,
)
from selkie.lower.counter_guided import (
    CounterGuidedRewriteLoop, RewriteRuleId as Rule, diagnose_rewrites, verify_and_accept_rewrite,
)
from selkie.lower.execution_plan import make_rcb
from selkie.runtime.learn_calibration import resolve_physical_ceilings
from selkie.sim import MultiStreamSpec, SelkieSim
from selkie.target import SYNTHETIC_M5U_PROFILE as M5, TPU_HARDWARE_PROFILES


CACHE = M5.knowledge.memory.outer_cache().full_hit_bytes
IN_SITU = "in_situ_whole_graph"
COLD = "cold_flushed_micro"
HOT = "hot_isolated_invalid"


def record(name="proj6", us=100, **changes):
    return replace(KernelCounterRecord(name, name, IN_SITU, us), **changes)


@pytest.mark.parametrize("bad", [
    *[dict(gpu_us=v) for v in (0, -1, math.inf, -math.inf, math.nan, True)],
    dict(op_name=" "), dict(kernel_family=""), dict(vendor=""), dict(op_ids=("",)),
    dict(capture_mode="isolated"), dict(granularity="kernel"),
    dict(grid=(1, 0, 1)), dict(grid=(1, 1)), dict(threads=(1, 1, -1)), dict(threads=[1, 1, 1]),
    dict(dispatch_count=0), dict(sample_count=0), dict(dispatch_count=1.5), dict(sample_count=True),
    dict(per_iter_flush=1), dict(has_loop_carried_accum=0), dict(perturbation_pct=math.nan),
    dict(empty_tg_fraction=-.01), dict(empty_tg_fraction=1.01),
    dict(extra_vendor_metrics=(("x", 1), ("x", 2))), dict(extra_vendor_metrics=(("x", math.inf),)),
    dict(extra_vendor_metrics=(("x",),)), dict(extra_vendor_metrics=[]),
])
def test_invalid_record(bad):
    with pytest.raises(ValueError):
        record(**bad)


@pytest.mark.parametrize("field", [
    f.name for f in fields(KernelCounterRecord)
    if f.name.endswith(("_gbs", "_pct", "_bytes")) and f.name != "perturbation_pct"
] + ["expected_ops"])
def test_counter_bounds(field):
    percentage = field.endswith("_pct")
    for value in (0, 100 if percentage else 101):
        assert getattr(record(**{field: value}), field) == value
    for invalid in (-1, math.inf, math.nan, True, *([100.01] if percentage else [])):
        with pytest.raises(ValueError):
            record(**{field: invalid})


@pytest.mark.parametrize("fraction", [0, .5, 1])
def test_record_json_round_trip(fraction):
    r = record(grid=(4, 2, 3), threads=(128, 1, 1), op_ids=("a", "b"), dispatch_count=2,
               empty_tg_fraction=fraction, perturbation_pct=-1, extra_vendor_metrics=(("value", 7.),))
    assert KernelCounterRecord.from_dict(json.loads(json.dumps(r.to_dict(), allow_nan=False))) == r


@pytest.mark.parametrize("a,b,total", [(None, None, None), (0, None, 0), (None, 2, 2), (3, 4, 7)])
def test_presence_and_sums(a, b, total):
    r = record(dram_read_gbs=a, dram_write_gbs=b, stack_spill_gbs=a, reg_spill_gbs=b)
    assert r.dram_rw_gbs == r.total_spill_gbs == total
    assert replace(r, combined_spill_gbs=99).total_spill_gbs == (99 if total is None else total)


@pytest.fixture
def cold():
    return record(capture_mode=COLD, working_set_bytes=4 * CACHE, cache_hit_pct=9.81,
                  per_iter_flush=True, flush_bytes=256 << 20)


@pytest.mark.parametrize("changes,reason", [
    (dict(capture_mode=HOT), "hot_isolated_invalid"),
    (dict(per_iter_flush=False), "per_iter_flush"),
    (dict(flush_bytes=2 * CACHE - 1), "flush_bytes"),
    (dict(perturbation_pct=10.99), "perturbation"),
    (dict(perturbation_pct=-2.01), "perturbation"),
    (dict(cache_hit_pct=80.96), "cache_hit_pct"),
])
def test_mirage_rejections(cold, changes, reason):
    bad = replace(cold, **changes)
    check = detect_hot_cache_mirage(bad, M5)
    assert check.is_mirage and len(check.reasons) == 1 and reason in check.reasons[0]
    accepted, rejected = validate_counter_records([cold, bad], M5, max_perturbation_pct=100)
    assert [v.record for v in accepted] == [cold]
    assert rejected == ((bad, check),)
    with pytest.raises(ValueError, match=reason):
        validate_counter_record(bad, M5)


def test_mirage_graph_and_local_working_sets(cold):
    for pct in (-2, 2):
        valid = validate_counter_record(replace(cold, perturbation_pct=pct), M5)
        assert valid.mirage_check.expected_cold_hit_pct == 25
        assert valid.mirage_check.observed_hit_pct == 9.81
    small = record(working_set_bytes=CACHE // 2, cache_hit_pct=80.96)
    options = dict(full_graph_working_set_bytes=4 * CACHE)
    assert validate_counter_record(small, M5, **options).record == small
    isolated = replace(cold, working_set_bytes=CACHE // 2, cache_hit_pct=80.96)
    validated = validate_counter_record(isolated, M5)
    assert detect_hot_cache_mirage(isolated, M5, **options).is_mirage
    assert detect_hot_cache_mirage(replace(isolated, graph_working_set_bytes=4 * CACHE), M5).is_mirage
    overlay = ResidualCalibrator(M5).fit_overlay([validated], {"proj6": PredictedPhysics(95)}, **options)
    assert overlay.excluded_mirage_ops == ("proj6",)
    assert not overlay.accepted


def test_compulsory_bandwidth_without_cache_counters(cold):
    ceilings = resolve_physical_ceilings(M5)
    assert ceilings.dram_read_gbs == ceilings.dram_write_gbs == 1111.552
    limit = round(1.03 * ceilings.dram_read_gbs * 1000 * 1000)
    r = replace(cold, gpu_us=1000, cache_hit_pct=None, compulsory_read_bytes=limit - 1,
                compulsory_write_bytes=1)
    assert not detect_hot_cache_mirage(r, M5).is_mirage
    with pytest.raises(ValueError, match="bandwidth"):
        validate_counter_record(replace(r, compulsory_write_bytes=2), M5)


def test_validation_cannot_be_forged_or_replayed(cold):
    valid = validate_counter_record(cold, M5)
    with pytest.raises(PermissionError):
        ValidatedCounterRecord(cold, valid.mirage_check)
    with pytest.raises(PermissionError):
        replace(valid, record=replace(cold, cache_hit_pct=80.96))
    fit = ResidualCalibrator(M5).fit_overlay
    with pytest.raises(PermissionError):
        fit([copy(valid)], {})
    with pytest.raises(TypeError):
        fit([cold], {})


# Sparse MoE Stage 1 reconstruction, B=16. Use Metal simulator priors of 1300 and
# 780 us for the reported ~0.4% output projection error and 7.5x glue gap.
# Remaining times and counter magnitudes in this test are synthetic.
def test_stage1_residuals_separate_pathologies_from_timing():
    state = M5.to_dict(), M5.knowledge.to_dict()
    cal = ResidualCalibrator(M5, runtime="m4_direct")
    spec = MultiStreamSpec(16, max_ctx=2048)
    records = [
        record("proj6", 2200, stack_spill_gbs=120, has_loop_carried_accum=True),
        record("o_proj", 1305.2, stack_spill_gbs=95),
        record("glue", 5850),
        record("moe_nvfp4", 10800, launch_limiter_pct=45, reg_spill_gbs=90),
        record("attn", 5300),
    ]
    report = cal.attribute(records, spec)
    assert CounterAttributionReport.from_dict(report.to_dict()) == report
    assert report.canceling_error_index > 1.5
    assert report.pathology_count == 3
    rows = {r.op_name: r for r in report.residuals}
    assert {name: row.classification for name, row in rows.items()} == {
        "proj6": "pathology_rewrite", "o_proj": "pathology_rewrite",
        "moe_nvfp4": "pathology_rewrite", "glue": "model_spec_gap", "attn": "clean_fit",
    }
    assert rows["proj6"].pathology_flags == rows["o_proj"].pathology_flags == ("stack_spill",)
    assert abs(rows["o_proj"].rel_err) == pytest.approx(.004, abs=.0001)
    assert set(rows["moe_nvfp4"].pathology_flags) == {"launch_frag", "reg_spill"}
    alert, = report.physics_gap_alerts
    assert isinstance(alert, PhysicsGapAlert)
    assert (alert.op_name, alert.ratio) == ("glue", 7.5)
    validated, rejected = validate_counter_records(records, M5)
    assert not rejected
    update = cal.fit_overlay(validated, spec)
    assert update.accepted and update.alerts == (alert,)
    assert set(update.excluded_pathology_ops) == {"proj6", "o_proj", "moe_nvfp4"}
    assert update.excluded_spec_gap_ops == ("glue",)
    assert set(update.family_scales) == {"attn"}
    assert update.before_mape_pct == pytest.approx(100 * abs(rows["attn"].rel_err))
    assert update.after_mape_pct < update.before_mape_pct
    assert (M5.to_dict(), M5.knowledge.to_dict()) == state


def test_clean_rate_clamps_and_no_improvement_rejection():
    cal = ResidualCalibrator(M5)
    predictions = {"slow": PredictedPhysics(100), "fast": PredictedPhysics(100)}
    records = [record("slow", 200), record("fast", 50)]
    report = cal.attribute(records, predictions)
    assert [row.classification for row in report.residuals] == ["calibratable_rate"] * 2
    valid, _ = validate_counter_records(records, M5)
    update = cal.fit_overlay(valid, predictions)
    assert update.accepted and update.after_mape_pct < update.before_mape_pct
    assert update.family_scales == pytest.approx({"slow": 1.30, "fast": .70})
    assert all(.70 <= scale <= 1.30 for scale in update.family_scales.values())
    assert cal.base_coeffs == update.base_coeffs != update.updated_coeffs
    exact = cal.fit_overlay([validate_counter_record(record("fast"), M5)], predictions)
    assert not exact.accepted and "No improvement" in exact.rejection_reason
    assert exact.updated_coeffs == exact.base_coeffs and exact.family_scales == {}


def test_six_rewrites_depend_on_physics_only():
    # SM90's matrix throughput clears the pipe-mismatch rule's FP32 crossover.
    profile = selkie.resolve_profile("h100_sm90")
    hw = profile.knowledge
    records = [
        record("stack", stack_spill_gbs=200, has_loop_carried_accum=True),
        record("launch", launch_limiter_pct=50),
        record("register", reg_spill_gbs=220),
        record("mmu", mmu_limiter_pct=30),
        record("partials", partials_bytes=hw.memory.outer_cache().full_hit_bytes),
        record("pipe", expected_ops=1 << 30, compulsory_read_bytes=1 << 20,
               alu_f32_pct=50, tensor_unit_pct=2),
    ]
    proposals = diagnose_rewrites(records, profile)
    assert len(proposals) == 6
    assert {p.op_name: (p.rule_id, p.expected_counter_target) for p in proposals} == {
        "stack": (Rule.STACK_SPILL_UNROLL_OR_SPLIT_ACC, "stack_spill_gbs"),
        "launch": (Rule.LAUNCH_FRAG_FUSE_OR_SIBLING_CB, "launch_limiter_pct"),
        "register": (Rule.REG_PRESSURE_REDUCE_SG_OR_TILE, "reg_spill_gbs"),
        "mmu": (Rule.MMU_COALESCE_OR_REPACK, "mmu_limiter_pct"),
        "partials": (Rule.SLC_EVICTION_SHRINK_PARTIALS, "partials_bytes"),
        "pipe": (Rule.PIPE_MISMATCH_FP16_OR_TENSOR, "alu_f32_pct"),
    }
    assert all(p.recommended_params["action"] and p.guardrail_checks for p in proposals)
    assert list(proposals) == sorted(proposals, key=lambda p: -p.priority)
    # HardwareKnowledge carries the numbers. DeviceKey owns the two identity labels.
    key = replace(profile.key, sku="opaque_accel_99", arch="unknown_arch_z")
    # schedule_arch is restricted to valid ISA labels, independent of key.arch.
    renamed = replace(profile, key=key, hw=replace(hw, schedule_arch="sm99"))

    def encoded(target):
        items = [asdict(p) for p in diagnose_rewrites(records, target)]
        return json.dumps(items, default=lambda rule: rule.value, allow_nan=False).encode()

    assert encoded(renamed) == encoded(renamed.knowledge) == encoded(hw) == encoded(profile)


def verify_change(before, after, **opts):
    cal = ResidualCalibrator(M5)
    baseline = cal.attribute([before], total_obs_us=before.gpu_us)
    proposal, = diagnose_rewrites(baseline, M5)
    candidate = cal.attribute([after], total_obs_us=after.gpu_us)
    return verify_and_accept_rewrite(baseline, candidate, proposal, M5,
                                     **({"parity_ok": True} | opts))


@pytest.mark.parametrize("changes,opts,reason", [
    ({}, dict(parity_ok=False), "numerical_parity"),
    ({}, dict(max_ulp=1), "numerical_parity"),
    ({}, dict(teardown_ok=False), "teardown"),
    (dict(perturbation_pct=-2.01), {}, "perturbation"),
    (dict(cache_hit_pct=80.96, working_set_bytes=4 * CACHE), {}, "mirage"),
    (dict(capture_mode=COLD, per_iter_flush=True, flush_bytes=2 * CACHE), {}, "whole_graph_capture_required"),
    (dict(gpu_us=99.6), {}, "whole_graph_speedup"),
    (dict(stack_spill_gbs=51), {}, "insufficient_counter_drop"),
    (dict(stack_spill_gbs=None), {}, "missing_counter"),
    (dict(mmu_limiter_pct=50), {}, "new_pathologies"),
])
def test_rewrite_rejections(changes, opts, reason):
    after = replace(record(us=90, stack_spill_gbs=0), **changes)
    verdict = verify_change(record(stack_spill_gbs=100), after, **opts)
    assert not verdict.accepted and reason in verdict.rejection_reasons


def test_verified_rewrite_and_neutral_timing_exception():
    before, clean = record(stack_spill_gbs=100), record(us=90, stack_spill_gbs=0)
    passed = verify_change(before, clean)
    assert passed.accepted and not passed.rejection_reasons
    assert passed.speedup_pct == 10 and passed.counter_improvement_pct == 100
    assert verify_change(before, clean, max_ulp=1, require_zero_ulp=False).accepted
    neutral = replace(clean, gpu_us=100)
    assert not verify_change(before, neutral).accepted
    options = dict(allow_neutral_timing_for_spill_cleanup=True)
    assert verify_change(before, neutral, **options).accepted
    assert not verify_change(before, replace(clean, gpu_us=101), **options).accepted
    launch = verify_change(record(launch_limiter_pct=50), record(launch_limiter_pct=0), **options)
    assert not launch.accepted and launch.rejection_reasons == ("whole_graph_speedup",)


def test_loop_rolls_back_nested_edits_and_blocks_only_failed_pair():
    initial = {"tiles": {"proj6": [], "o_proj": []}}
    loop = CounterGuidedRewriteLoop(M5)
    cal = ResidualCalibrator(M5)

    def capture(state):
        rows = [
            record(op, us - 10, stack_spill_gbs=0) if state["tiles"][op]
            else record(op, us, stack_spill_gbs=100)
            for op, us in (("proj6", 120), ("o_proj", 80))
        ]
        return cal.attribute(rows, total_obs_us=200 - 10 * sum(bool(v) for v in state["tiles"].values()))

    def apply(state, proposal):
        assert state == {"tiles": {"proj6": [], "o_proj": []}}
        state["tiles"][proposal.op_name].append("split")

    def verify(before, candidate, proposal):
        assert before == initial and candidate != before
        return True, int(proposal.op_name == "proj6"), True

    result = loop.run(initial, capture, apply, verify, max_iters=5)
    rejected, accepted = result.steps
    assert rejected.verification.rejection_reasons == ("numerical_parity",)
    assert not rejected.applied and accepted.applied and accepted.verification.max_ulp == 0
    assert result.rejected_proposals == (rejected.proposal,)
    assert result.accepted_proposals == (accepted.proposal,)
    assert rejected.proposal.rule_id == accepted.proposal.rule_id == Rule.STACK_SPILL_UNROLL_OR_SPLIT_ACC
    assert initial == {"tiles": {"proj6": [], "o_proj": []}}
    assert loop.state == {"tiles": {"proj6": [], "o_proj": ["split"]}}
    assert result.final_report == capture(loop.state)
    remaining, = diagnose_rewrites(result.final_report, M5)
    assert (remaining.op_name, remaining.rule_id) == ("proj6", rejected.proposal.rule_id)
    assert result.net_speedup_pct == 5


def test_linux_profile13_settings(monkeypatch):
    monkeypatch.setattr(metal.sys, "platform", "linux")
    binary = metal.build_profile13_template_plist(75000)
    assert binary.startswith(b"bplist00")
    settings = plistlib.loads(binary)
    assert settings["sampleIntervalNS"] == 75000
    assert settings["counterprofile"] == settings["counterprofileinternal"] == 13
    assert settings["counterscounterprofile"] == 13


APPLE_XML = """<node>
<schema><col><mnemonic>start</mnemonic></col><col><mnemonic>duration</mnemonic></col>
<col><mnemonic>name</mnemonic></col><col><mnemonic>value</mnemonic></col></schema>
<row><t>0</t><d id="1">1000</d><s id="2" fmt="GPU Bandwidth">7</s><v>0.5</v></row>
<row><t id="3">1000</t><d ref="1"/><ref id="2"/><v>100</v></row>
<row><t ref="3"/><d ref="1"/><s>Stack L1 Read Bandwidth</s><v>1</v></row>
<row><t ref="3"/><d ref="1"/><s>Stack L1 Write Bandwidth</s><v>0</v></row>
<row><t ref="3"/><d ref="1"/><s>Register L1 Write Bandwidth</s><sentinel/></row>
<row><t>2000</t><d>3000</d><s ref="2"/><v>300</v></row>
<row><t>2000</t><d>3000</d><s>Last Level Cache Bandwidth</s><v>500</v></row>
</node>"""


def test_xctrace_references_idle_filter_and_weighted_intervals():
    trace = metal.parse_xctrace_gpu_counters_xml(APPLE_XML)
    assert len(trace["rows"]) == 3
    assert (trace["sample_count"], trace["start_ns"], trace["end_ns"]) == (2, 1000, 5000)
    assert GIB_TO_GB == 1.073741824
    assert trace["means"] == pytest.approx({"GPU Bandwidth": 250, "Last Level Cache Bandwidth": 500,
                                            "Stack L1 Read Bandwidth": 1.073741824,
                                            "Stack L1 Write Bandwidth": 0.0}, rel=1e-12)
    sliced = metal.slice_xctrace_samples(trace["rows"], 1500, 3500)
    assert sliced["GPU Bandwidth"] == 250  # 500 ns at 100 and 1500 ns at 300
    assert metal.slice_xctrace_samples(trace["rows"], 1500, 2500)["GPU Bandwidth"] == 200
    summary = metal.normalize_xctrace_summary(trace["counters"], op_name="stream",
                                             kernel_family="read", gpu_us=4)
    assert summary.stack_spill_gbs == pytest.approx(1.073741824, rel=1e-12)
    assert summary.reg_spill_gbs is None
    assert summary.dram_rw_gbs == 250 and summary.cache_bw_gbs == 500 and summary.cache_hit_pct == 50
    tg = metal.normalize_xctrace_summary({"Threadgroup Memory L1 Read Bandwidth": 2,
                                        "Threadgroup Memory L1 Write Bandwidth": 3},
                                       op_name="tg", kernel_family="tg", gpu_us=1)
    assert tg.scratchpad_bw_gbs == pytest.approx(5 * GIB_TO_GB)


def test_apple_stage1_spill_summary():
    # out_stage1_nax_peak_counters_v1/summary.json, phases[8], ilp4_reg8_s8_spill.
    counters = {
        "Buffer L1 Miss Rate": 0.7218367467296416,
        "Buffer L1 Read Bandwidth": 0.228082045260072,
        "Compute SIMD Groups Inflight": 14.378076570925595,
        "Compute Shader Launch Limiter": 26.713156657493744,
        "GPU Bandwidth": 15.654361653274385,
        "GPU Read Bandwidth": 6.417801310951654,
        "GPU Write Bandwidth": 9.236560341824427,
        "Last Level Cache Bandwidth": 2650.457067207794,
        "Neural Accelerator Utilization": 21.303446524439224,
        "Register L1 Read Bandwidth": 0.11902008288976512,
        "Register L1 Write Bandwidth": 0.12550645929161666,
        "Register Pressure Influence": 0.0,
        "Stack L1 Read Bandwidth": 3291.58893936128,
        "Stack L1 Write Bandwidth": 3291.2463183719615,
        "Threadgroup Memory L1 Read Bandwidth": 0.0,
        "Threadgroup Memory L1 Write Bandwidth": 0.0,
    }
    r = metal.normalize_xctrace_summary(counters, op_name="ilp4_reg8_s8_spill", kernel_family="nax",
                                         gpu_us=181.4154167077504 * 1000, sample_count=3)
    assert r.stack_spill_gbs == pytest.approx((3291.58893936128 + 3291.2463183719615) * GIB_TO_GB)
    assert r.reg_spill_gbs == pytest.approx((.11902008288976512 + .12550645929161666) * GIB_TO_GB)
    assert r.dram_read_gbs == 6.417801310951654 and r.dram_write_gbs == 9.236560341824427
    assert r.cache_hit_pct == pytest.approx(100 * (1 - 15.654361653274385 / 2650.457067207794))
    assert r.launch_limiter_pct == 26.713156657493744 and r.tensor_unit_pct == 21.303446524439224
    assert r.l1_hit_pct == pytest.approx(100 - .7218367467296416) and r.scratchpad_bw_gbs == 0
    assert dict(r.extra_vendor_metrics) == pytest.approx({
        "Register Pressure Influence": 0, "Compute SIMD Groups Inflight": 14.378076570925595,
        "Buffer L1 Read Bandwidth": .228082045260072 * GIB_TO_GB,
    })


def test_dispatch_window_budget_and_repeated_tape():
    assert metal.select_window_size(100, 1000, mark_cost_us=2, max_perturbation_pct=1) == 4
    assert metal.select_window_size(100, 1) == 1
    assert metal.select_window_size(100, 100000) == 64
    assert metal.select_window_size(2, 100000) == 2

    def window(start, gpu_ms, times):
        ops = [dict(index=i, op_id=f"op{i}", kernel_id="proj6" if i < 2 else "attn", gpu_us=t)
               for i, t in enumerate(times, start)]
        return dict(total_ops=3, cb_gpu_ms=gpu_ms, ops=ops)

    windows = [window(0, .99, [200, 100]), window(2, 1.01, [300]),
               window(0, 1.03, [220, 100]), window(2, .99, [320])]
    stitched = metal.aggregate_dispatch_windows(windows, baseline_uninst_us=1000)
    assert stitched["per_family"] == {"proj6": 310, "attn": 310}
    assert stitched["unattributed_us"] == 380
    assert stitched["mean_perturbation_pct"] == pytest.approx(1.5)
    proj, attn = stitched["records"]
    assert proj.op_ids == ("op0", "op1") and proj.dispatch_count == 2
    assert proj.sample_count == attn.sample_count == 2 and proj.perturbation_pct == 3
    session = Mock(spec=Metal4EpisodeSession)
    session.wait.return_value = {"gpu_ms": 1}
    session.capture_window.side_effect = windows
    result = metal.capture_session_dispatch_windows(session, 1, make_rcb(), window_size=2, repeats=2)
    assert session.submit.call_count == 3 and session.wait.call_count == 2
    assert [c.kwargs["start_op"] for c in session.capture_window.call_args_list] == [0, 2, 0, 2]
    assert result["records"] == stitched["records"] and not result["within_budget"]


def test_capture_window_validates_before_dispatch():
    ext = Mock()
    session = Metal4EpisodeSession(ext, object(), None)
    rcb = make_rcb()
    for bad in (dict(start_op=-1), dict(start_op=True), dict(window_size=0), dict(window_size=65),
                dict(plan_kind="bad\0kind"), dict(bucket_m=4), dict(rcb=b"short")):
        with pytest.raises(ValueError):
            session.capture_window(**(dict(bucket_m=1, rcb=rcb) | bad))
    ext.capture_window.assert_not_called()
    session.capture_window(1, rcb, window_size=64)
    assert ext.capture_window.call_args.kwargs["window_size"] == 64


def mock_extension(**wipe_changes):
    ext = Mock()
    ext.submit.side_effect = [dict(ticket_id=i, cpu_encode_us=1, completed=True, allocator_bytes=0,
                                   hw_gpu_ms=ms) for i, ms in enumerate([1, 1, 1, .2, 1, .4], 1)]
    state = {"wiped_bytes": 0}

    def _compile(_kernels, buckets, **_kw):
        first = next(iter(buckets.values()))
        state["wiped_slots"] = tuple(first["wipe_slots"])
        state["wiped_bytes"] = sum(
            s["nbytes"] for s in first["slots"] if s["slot_id"] in first["wipe_slots"]
        )
        return object()

    ext.compile_program.side_effect = _compile
    ext.close_episode.side_effect = lambda _ep: dict(
        wiped_slots=state["wiped_slots"],
        wipe_verified=True, residency_detached=True, wiped_bytes=state["wiped_bytes"],
        verify_zero_status=0, allocation_count=0, quarantine_triggered=False,
    ) | wipe_changes
    return ext


@pytest.mark.parametrize("mode", [COLD, HOT])
def test_streaming_probe_modes(mode):
    ext = mock_extension()
    r = metal.run_cold_flushed_micro_probe(M5, mode=mode, working_set_bytes=4096, iterations=2,
                                           flush_multiplier=1, runner=Metal4Runner(ext=ext))
    assert r.capture_mode == mode and r.sample_count == 2 and r.dram_read_gbs is None
    assert r.per_iter_flush == (mode == COLD)
    buckets = ext.compile_program.call_args.args[1]
    kinds = [c.kwargs.get("plan_kind") for c in ext.submit.call_args_list]
    assert kinds == ["initialize", None] + (["flush", None] if mode == COLD else [None]) * 2
    if mode == COLD:
        eviction, = [s for s in buckets["flush", 1]["slots"] if s["name"] == "eviction"]
        assert eviction["nbytes"] == r.flush_bytes >= 2 * CACHE
        assert r.gpu_us == pytest.approx(300)
    else:
        assert ("flush", 1) not in buckets and r.flush_bytes == 0
    assert detect_hot_cache_mirage(r, M5).is_mirage == (mode == HOT)
    ext.close_episode.assert_called_once()


@pytest.mark.parametrize("bad", [dict(verify_zero_status=1), dict(allocation_count=1), dict(wiped_bytes=0)])
def test_streaming_rejects_failed_teardown(bad):
    with pytest.raises(RuntimeError, match="teardown"):
        metal.run_cold_flushed_micro_probe(M5, iterations=1, runner=Metal4Runner(ext=mock_extension(**bad)))


H100_CSV = """ID,Kernel Name,Metric Name,Metric Unit,Metric Value
1,proj6,gpu__time_duration.sum,nsecond,"1,700,000"
1,proj6,dram__bytes_read.sum.per_second,byte/second,850000000000
1,proj6,dram__bytes_write.sum.per_second,Gbyte/second,20
1,proj6,lts__t_sector_hit_rate.pct,%,43
1,proj6,sm__warps_active.avg.pct_of_peak_sustained_active,%,58
1,proj6,l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum.per_second,GB/s,95
1,proj6,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum.per_second,GB/s,80
1,proj6,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,%,64
"""


def test_sm90_h100_vertical_metrics_and_combined_spill_rules():
    h100 = selkie.resolve_profile("h100_sm90")
    r, = cuda.parse_ncu_csv(H100_CSV, hw_or_profile=h100)
    assert r.vendor == "nvidia" and r.granularity == "dispatch" and r.gpu_us == 1700
    assert (r.dram_read_gbs, r.dram_write_gbs, r.dram_rw_gbs) == pytest.approx((850, 20, 870))
    assert (r.cache_hit_pct, r.occupancy_pct, r.tensor_unit_pct) == (43, 58, 64)
    assert r.combined_spill_gbs == r.total_spill_gbs == 175
    assert r.reg_spill_gbs is r.stack_spill_gbs is None
    assert r.per_iter_flush and r.flush_bytes == 2 * h100.knowledge.memory.outer_cache().full_hit_bytes
    pressure, = diagnose_rewrites([r], h100)
    stack, = diagnose_rewrites([replace(r, has_loop_carried_accum=True)], h100)
    assert pressure.rule_id == Rule.REG_PRESSURE_REDUCE_SG_OR_TILE
    assert stack.rule_id == Rule.STACK_SPILL_UNROLL_OR_SPLIT_ACC
    assert stack.expected_counter_target == pressure.expected_counter_target == "combined_spill_gbs"


def test_sm100_b200_wide_raw_units_and_inline_units():
    page = """Kernel Name,gpu__time_duration.sum,dram__bytes_read.sum.per_second,dram__bytes_write.sum.per_second [GiB/s]
,ms,GB/s,
attn,0.004,2500,128
"""
    r, = cuda.parse_ncu_csv(page, hw_or_profile=selkie.resolve_profile("b200_sm100"))
    assert r.gpu_us == 4 and r.dram_read_gbs == 2500
    assert r.dram_write_gbs == 128 * GIB_TO_GB
    assert r.total_spill_gbs is None


def test_sm80_a100_ncu_and_cupti_preserve_capture_provenance():
    a100 = selkie.resolve_profile("a100_sm80")
    payload = json.dumps({"kernels": [dict(name="attn", duration_us=12, metrics=[
        dict(name="dram__bytes_read.sum.per_second", value=800, unit="GB/s")])]})
    r, = cuda.parse_ncu_json(payload, hw_or_profile=a100, capture_mode=COLD,
                             cache_control_all=False, flush_bytes=0)
    assert r.capture_mode == HOT and not r.per_iter_flush and r.dram_read_gbs == 800
    assert detect_hot_cache_mirage(r, a100).is_mirage
    activity = dict(kernel_name="attn", start_ns=5000, end_ns=17000, grid=[16, 2], block={"x": 256})
    passive, = cuda.parse_cupti_records([activity], hw_or_profile=a100)
    assert passive.capture_mode == IN_SITU and passive.gpu_us == 12
    assert passive.grid == (16, 2, 1) and passive.threads == (256, 1, 1)
    assert passive.dram_rw_gbs is passive.total_spill_gbs is None


V6E_PROFILE = json.dumps({"op_profile": {"ops": [
    dict(name="attn", occurrences=2, self_time_us=5000, total_time_us=5200,
         hbm_bytes_read=3_000_000_000, hbm_bytes_written=1_000_000_000, memory_bandwidth_gbs=800,
         mxu_utilization_pct=70, vmem_bw_gbs=3000, vmem_spill_gbs=100, dma_stall_pct=3),
]}})


def assert_unmeasured_gpu_counters(r):
    assert r.cache_hit_pct is r.cache_limiter_pct is r.occupancy_pct is None
    assert r.launch_limiter_pct is r.mmu_limiter_pct is r.l1_hit_pct is None


def test_v6e_xprof_op_profile():
    r, = parse_xprof_trace(V6E_PROFILE)
    assert r.vendor == "google" and r.dispatch_count == 2 and r.gpu_us == 5000
    assert (r.dram_read_gbs, r.dram_write_gbs) == (600, 200)
    assert (r.tensor_unit_pct, r.scratchpad_bw_gbs, r.mem_stall_pct) == (70, 3000, 3)
    assert_unmeasured_gpu_counters(r)
    assert r.vmem_spill_gbs == 100
    assert r.stack_spill_gbs is None and r.reg_spill_gbs is None
    proposal, = diagnose_rewrites([r], TPU_HARDWARE_PROFILES["tpu_v6e_1"])
    assert proposal.rule_id == Rule.TPU_VMEM_SPILL_REDUCE_TILE


def test_v5e_xspace_resolves_metadata_and_skips_markers_and_host():
    payload = {"xspace": {"planes": [
        {"name": "/host:CPU", "lines": [{"events": [{"name": "host", "durationPs": "200000"}]}]},
        {"name": "/device:TPU:0", "eventMetadata": {"4": {"name": "dot"}},
         "statMetadata": {"8": {"name": "mxu_utilization_pct"}},
         "lines": [{"events": [
             {"metadataId": "4", "durationPs": "0"},
             {"metadataId": "4", "durationPs": "3250000",
              "stats": [{"metadataId": "8", "doubleValue": 52.5}]},
         ]}]},
    ]}}
    r, = parse_xprof_trace(json.dumps(payload))
    assert (r.op_name, r.gpu_us, r.tensor_unit_pct) == ("dot", 3.25, 52.5)
    assert_unmeasured_gpu_counters(r)
    assert r.stack_spill_gbs is r.total_spill_gbs is r.dram_rw_gbs is r.scratchpad_bw_gbs is None
    assert not diagnose_rewrites([r], TPU_HARDWARE_PROFILES["tpu_v5e_1"])


def test_public_counter_exports():
    assert selkie.KernelCounterRecord is KernelCounterRecord
    assert selkie.ResidualCalibrator is ResidualCalibrator
    assert selkie.CounterGuidedRewriteLoop is CounterGuidedRewriteLoop
    assert callable(selkie.load_counter_trace)


@pytest.mark.parametrize("filename,contents,vendor", [
    ("records.json", json.dumps({"records": [record("attn", 5300).to_dict()]}), "generic"),
    ("proj6.xml", APPLE_XML, "apple"),
    ("h100.csv", H100_CSV, "nvidia"),
    ("xprof.json", V6E_PROFILE, "google"),
], ids=["canonical", "xctrace", "ncu", "xprof"])
def test_profile_cli_autodetect_json_and_table(tmp_path, capsys, filename, contents, vendor):
    path = tmp_path / filename
    path.write_text(contents, encoding="utf-8")
    r, = selkie.load_counter_trace(path, hw_or_profile=M5)
    assert r.vendor == vendor
    args = ["profile", str(path), "--target", "m5_ultra_80c", "--multistream",
            "--m", "16", "--ctx", "2048", "--calibrate"]
    assert cli.main([*args, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    json.dumps(data, allow_nan=False)
    assert data["report"]["records"] == [r.to_dict()]
    assert data["report"]["target_sku"] == "m5_ultra_80c"
    assert data["report"]["total_pred_us"] > 0
    assert data["mirage_rejected_for_calibration"] == 0
    assert data["calibration"]["accepted"] == (vendor == "generic")
    if vendor in ("google", "nvidia"):
        assert data["proposals"][0]["op_name"] == r.op_name
    assert cli.main(args) == 0
    table = capsys.readouterr().out
    assert "Counter attribution on m5_ultra_80c" in table and "Calibration overlay" in table
    assert all(label in table for label in ("Family", "Obs ms", "Pred ms", "Class", r.op_name))
    assert data["report"]["residuals"][0]["classification"] in table


# ---------------------------------------------------------------------------
# Stage-4 Regression Guards (P0 #1–#10 & P1s)
# ---------------------------------------------------------------------------


def test_stage4_p0_mirage_working_set_consistency_and_max():
    # P0 #6: working_set > graph_working_set or working_set = 4*C with 95% hit must NEVER pass.
    bad = record("k", 500, capture_mode=COLD, per_iter_flush=True, flush_bytes=2 * CACHE,
                 working_set_bytes=4 * CACHE, graph_working_set_bytes=CACHE, cache_hit_pct=95.0)
    chk = detect_hot_cache_mirage(bad, M5)
    assert chk.is_mirage
    assert any("working_set" in r for r in chk.reasons)
    assert any("cache_hit_pct" in r for r in chk.reasons)


def test_stage4_p0_family_prediction_not_double_charged_and_transfers_to_sim():
    # P0 #7 & P1 sim.py transfer: two 860 us proj6 dispatches vs 1720 us family prediction = 0% error!
    cal = ResidualCalibrator(M5, runtime="m4_direct")
    spec = MultiStreamSpec(16, ctx=2048)
    pred_proj = cal.predict_multistream_physics(spec)["proj6"].pred_us
    half = pred_proj / 2.0
    recs = [record("proj_a", half, kernel_family="proj6"), record("proj_b", half, kernel_family="proj6")]
    rep = cal.attribute(recs, spec)
    assert rep.total_pred_us == pytest.approx(pred_proj)
    assert rep.mape_pct == pytest.approx(0.0, abs=1e-9)
    val, rej = validate_counter_records(recs, M5)
    assert not rej
    upd = cal.fit_overlay(val, spec)
    assert not upd.accepted  # Already 0% error; must NOT invent a 0.70 scale factor!

    # Now test 1.10x offset and verify updated_coeffs ACTUALLY transfers to SelkieSim.simulate_multistream!
    shifted = [record("proj_a", half * 1.10, kernel_family="proj6"),
               record("proj_b", half * 1.10, kernel_family="proj6")]
    val_s, _ = validate_counter_records(shifted, M5)
    upd_s = cal.fit_overlay(val_s, spec)
    assert upd_s.accepted and upd_s.after_mape_pct < upd_s.before_mape_pct
    sim_base = SelkieSim(M5, runtime="m4_direct").simulate_multistream(spec).breakdown_ms["proj6"]
    sim_cal = SelkieSim(M5, coeffs=upd_s.updated_coeffs, runtime="m4_direct").simulate_multistream(spec).breakdown_ms["proj6"]
    assert sim_cal == pytest.approx(sim_base * upd_s.updated_coeffs.beta("proj6"))
    assert sim_cal > sim_base * 1.05


def test_stage4_p0_graphwide_new_pathologies_and_coverage_and_pert_cap():
    # P0 #8, P0 #9, P1 2% cap
    cal = ResidualCalibrator(M5, runtime="m4_direct")
    base_recs = [
        record("proj", 1000, kernel_family="proj6", stack_spill_gbs=500.0),
        record("other", 1000, kernel_family="attn"),
    ]
    before = cal.attribute(base_recs, total_obs_us=2000.0)
    prop, = diagnose_rewrites(before, M5)

    # Introducing 70% MMU limiter on OTHER op must fail verification!
    after_mmu = cal.attribute([
        record("proj", 800, kernel_family="proj6", stack_spill_gbs=10.0),
        record("other", 1000, kernel_family="attn", mmu_limiter_pct=70.0),
    ], total_obs_us=1800.0)
    out_mmu = verify_and_accept_rewrite(before, after_mmu, prop, M5, parity_ok=True)
    assert not out_mmu.accepted and "new_pathologies" in out_mmu.rejection_reasons
    assert any(p.startswith("other:") for p in out_mmu.new_pathologies)

    # Dropping unrelated op to fake 30% speedup while slowing target must fail verification!
    after_drop = cal.attribute([
        record("proj", 1400, kernel_family="proj6", stack_spill_gbs=10.0),
    ])
    out_drop = verify_and_accept_rewrite(before, after_drop, prop, M5, parity_ok=True)
    assert not out_drop.accepted and "incomplete_graph_coverage" in out_drop.rejection_reasons

    # Hard 2% perturbation cap cannot be loosened to 10%!
    after_pert = cal.attribute([
        record("proj", 800, kernel_family="proj6", stack_spill_gbs=10.0, perturbation_pct=5.0),
        record("other", 1000, kernel_family="attn", perturbation_pct=5.0),
    ], total_obs_us=1800.0, max_perturbation_pct=10.0)
    out_pert = verify_and_accept_rewrite(before, after_pert, prop, M5, parity_ok=True, max_perturbation_pct=10.0)
    assert not out_pert.accepted and "perturbation" in out_pert.rejection_reasons


def test_stage4_p0_trace_provenance_empty_xml_and_cupti_flush(tmp_path):
    # P0 #3: standalone canonical Apple hot-invalid record preserves provenance
    hot_apple = record("k", 500, vendor="apple", capture_mode=HOT, perturbation_pct=11.0)
    p = tmp_path / "hot.json"
    p.write_text(json.dumps(hot_apple.to_dict()), encoding="utf-8")
    loaded, = selkie.load_counter_trace(p, hw_or_profile=M5)
    assert loaded == hot_apple and detect_hot_cache_mirage(loaded, M5).is_mirage

    # P0 #4: empty XML rejected (never fabricated 1000 us!)
    empty_xml = tmp_path / "empty.xml"
    empty_xml.write_text("<node></node>", encoding="utf-8")
    with pytest.raises(ValueError, match="no active GPU counter samples"):
        selkie.load_counter_trace(empty_xml)

    # P0 #4: metal4 summary JSON with start_ns/end_ns preserves 4 us duration & metadata
    m4_json = tmp_path / "m4.json"
    m4_json.write_text(json.dumps({
        "op_name": "proj6", "start_ns": 1000, "end_ns": 5000,
        "perturbation_pct": 3.5, "counters": {"GPU Bandwidth": 500.0},
    }), encoding="utf-8")
    m4_rec, = selkie.load_counter_trace(m4_json)
    assert m4_rec.gpu_us == pytest.approx(4.0) and m4_rec.perturbation_pct == 3.5
    assert m4_rec.dram_read_gbs is None and m4_rec.dram_write_gbs is None and m4_rec.dram_rw_gbs == 500.0

    # P0 #5: passive CUPTI activities NEVER get fabricated cache-flush proof in cold mode!
    h100 = selkie.resolve_profile("h100_sm90")
    cupti_path = tmp_path / "cupti.json"
    cupti_path.write_text(json.dumps({
        "activities": [{"kernel_name": "gemm", "start_ns": 0, "end_ns": 100000}]
    }), encoding="utf-8")
    c_rec, = selkie.load_counter_trace(cupti_path, capture_mode=COLD, hw_or_profile=h100)
    assert c_rec.capture_mode == HOT and not c_rec.per_iter_flush and c_rec.flush_bytes == 0
    assert detect_hot_cache_mirage(c_rec, h100).is_mirage


def test_stage4_p0_window_validation_and_stateful_snapshot():
    # P0 #2: missing baseline, partial coverage, zero duration, and > CB attribution rejected
    w0 = dict(total_ops=2, cb_gpu_ms=1.0, ops=[dict(index=0, op_id="a", kernel_id="k", gpu_us=600.0)])
    w1 = dict(total_ops=2, cb_gpu_ms=1.0, ops=[dict(index=1, op_id="b", kernel_id="k", gpu_us=900.0)])
    with pytest.raises(ValueError, match="baseline"):
        metal.aggregate_dispatch_windows([w0, w1])
    with pytest.raises(ValueError, match="incomplete tape coverage"):
        metal.aggregate_dispatch_windows([w0], baseline_uninst_us=1000.0)
    with pytest.raises(ValueError, match="exceeds command buffer"):
        metal.aggregate_dispatch_windows([w0, w1], baseline_uninst_us=1000.0)
    w_zero = dict(total_ops=1, cb_gpu_ms=1.0, ops=[dict(index=0, op_id="a", kernel_id="k", gpu_us=0.0)])
    with pytest.raises(ValueError, match="zero-duration"):
        metal.aggregate_dispatch_windows([w_zero], baseline_uninst_us=1000.0)

    # P0-A: stateful session forbids implicit Python KV/history byte snapshots; requires restore_state_fn or allow_stateful_replay
    from selkie.lower.execution_plan import BufferSlot, StorageClass

    session = Mock(spec=Metal4EpisodeSession)
    session.stats.return_value = {"prepared_count": 0}
    session.compiled = SimpleNamespace(plans=(SimpleNamespace(
        rcb_slot=0,
        slots=(BufferSlot(0, "rcb", StorageClass.CTRL_IO, 256),
               BufferSlot(1, "kv", StorageClass.EPISODE_RW, 16)),
    ),))
    with pytest.raises(ValueError, match="restore_state_fn"):
        metal.capture_session_dispatch_windows(session, 1, make_rcb(), window_size=1, repeats=1, warmup=1)
    session.read_slot_bytes.assert_not_called()

    # Pending prepared rounds rejected BEFORE any warmup submit
    session.stats.return_value = {"prepared_count": 1}
    with pytest.raises(ValueError, match="prepared rounds"):
        metal.capture_session_dispatch_windows(
            session, 1, make_rcb(), window_size=1, repeats=1, warmup=1, allow_stateful_replay=True
        )
    session.submit.assert_not_called()

    # Explicit restore_state_fn restores state before every warmup, baseline, window & exit
    session.stats.return_value = {"prepared_count": 0}
    restore_calls = [0]
    session.submit.return_value = object()
    session.wait.return_value = {"gpu_ms": 1.0}
    session.capture_window.return_value = dict(
        total_ops=1, cb_gpu_ms=1.0, ops=[dict(index=0, op_id="a", kernel_id="k", gpu_us=800.0)]
    )
    metal.capture_session_dispatch_windows(
        session, 1, make_rcb(), window_size=1, repeats=1, warmup=1,
        restore_state_fn=lambda: restore_calls.__setitem__(0, restore_calls[0] + 1),
    )
    assert restore_calls[0] == 4  # warmup + baseline + window + finally

    from selkie.registry import ModelRegistry

    def check_token(session, kind):
        if kind == "batch" and session.read_slot_bytes(1) == b"invalid":
            raise ValueError("uninitialized token")

    session.read_slot_bytes.return_value = b"invalid"
    registry = ModelRegistry().register_plan_validator("tokens", check_token)
    with pytest.raises(ValueError, match="uninitialized token"):
        metal.capture_session_dispatch_windows(
            session, 1, make_rcb(), plan_kind="batch", registry=registry,
            window_size=1, repeats=1, allow_stateful_replay=True,
        )

    # P1-2: individual impossible timing rejected even before median, and partial opt-out tagged invalid
    bad_rep = [
        dict(total_ops=1, cb_gpu_ms=1.0, ops=[dict(index=0, op_id="a", kernel_id="k", gpu_us=1500.0)]),
        dict(total_ops=1, cb_gpu_ms=1.0, ops=[dict(index=0, op_id="a", kernel_id="k", gpu_us=500.0)]),
        dict(total_ops=1, cb_gpu_ms=1.0, ops=[dict(index=0, op_id="a", kernel_id="k", gpu_us=500.0)]),
    ]
    with pytest.raises(ValueError, match="exceeds window CB"):
        metal.aggregate_dispatch_windows(bad_rep, baseline_uninst_us=1000.0)
    partial_out = metal.aggregate_dispatch_windows([w0], baseline_uninst_us=1000.0, require_full_coverage=False)
    assert partial_out["records"][0].capture_mode == HOT


def test_stage4_p1_double_conversion_and_pathology_parity_and_cli_models(tmp_path, capsys):
    # P1 double conversion on bare parsed["means"]
    parsed = metal.parse_xctrace_gpu_counters_xml(APPLE_XML)
    from_means = metal.normalize_xctrace_summary(parsed["means"], op_name="p", kernel_family="p", gpu_us=10.0)
    from_ctrs = metal.normalize_xctrace_summary(parsed["counters"], op_name="p", kernel_family="p", gpu_us=10.0)
    assert from_means.stack_spill_gbs == pytest.approx(from_ctrs.stack_spill_gbs)
    assert from_means.stack_spill_gbs == pytest.approx(1.0 * GIB_TO_GB)

    # P1 pathology parity (empty_tg_fraction & relative stack spill) + unmatched classification
    empty_r = record("e", 500, empty_tg_fraction=0.90)
    assert "launch_frag" in pathology_flags(empty_r, M5)
    assert any(p.rule_id == Rule.LAUNCH_FRAG_FUSE_OR_SIBLING_CB for p in diagnose_rewrites([empty_r], M5))
    rel_stack = record("s", 500, dram_read_gbs=30.0, dram_write_gbs=0.0, stack_spill_gbs=6.0)
    assert "stack_spill" in pathology_flags(rel_stack, M5)
    assert any(p.rule_id == Rule.STACK_SPILL_UNROLL_OR_SPLIT_ACC for p in diagnose_rewrites([rel_stack], M5))
    unmatched_rep = ResidualCalibrator(M5, runtime="m4_direct").attribute([record("foo", 100)])
    assert unmatched_rep.residuals[0].classification == "unmatched" and unmatched_rep.mape_pct == 0.0

    # P1 XSpace omitted duration marker skipped cleanly
    omitted = {"xspace": {"planes": [{"name": "/device:TPU:0", "lines": [{"events": [
        {"name": "marker_no_dur"},
        {"name": "real_op", "durationPs": "2000000", "memory_bandwidth_gbs": 500.0},
    ]}]}]}}
    t_rec, = parse_xprof_trace(json.dumps(omitted))
    assert t_rec.op_name == "real_op" and t_rec.dram_read_gbs is None and t_rec.dram_rw_gbs == 500.0

    # P0 #10 & P1 CLI: model & ctx honored across H100/TPU/M5, and malformed XML caught cleanly
    rec_path = tmp_path / "rec.json"
    rec_path.write_text(json.dumps([record("attn", 5000, kernel_family="attn").to_dict()]), encoding="utf-8")
    assert cli.main(["profile", str(rec_path), "--target", "m5_ultra_80c", "--multistream",
                     "--m", "16", "--ctx", "512", "--json"]) == 0
    ctx512 = json.loads(capsys.readouterr().out)["report"]["total_pred_us"]
    assert cli.main(["profile", str(rec_path), "--target", "m5_ultra_80c", "--multistream",
                     "--m", "16", "--ctx", "4096", "--json"]) == 0
    ctx4096 = json.loads(capsys.readouterr().out)["report"]["total_pred_us"]
    assert ctx4096 > ctx512

    # General model calibration uses canonical OP_FAMILIES ("attention") and transfers to simulate_model!
    from selkie.model_sim import simulate_model
    from selkie.models import build_model_spec
    from selkie.target import CalibrationCoeffs

    h100 = selkie.resolve_profile("h100_sm90")
    llama_spec = build_model_spec("llama3_8b")
    base_h100_attn_us = dict(simulate_model(llama_spec, h100, m=1, ctx=2048).breakdown)["attention"] * 1000.0
    llama_path = tmp_path / "llama_attn.json"
    llama_path.write_text(json.dumps([
        record("attention", base_h100_attn_us * 1.15, kernel_family="attention").to_dict()
    ]), encoding="utf-8")
    assert cli.main(["profile", str(llama_path), "--target", "h100_sm90", "--model", "llama3_8b",
                     "--m", "1", "--ctx", "2048", "--calibrate", "--json"]) == 0
    h100_out = json.loads(capsys.readouterr().out)
    assert h100_out["calibration"]["accepted"]
    cal_beta = h100_out["calibration"]["family_scales"]["attention"]
    replayed_us = dict(simulate_model(
        llama_spec, h100, m=1, ctx=2048,
        coeffs=CalibrationCoeffs(h100.key, family_beta=(("attention", cal_beta),)),
    ).breakdown)["attention"] * 1000.0
    assert replayed_us > base_h100_attn_us * 1.05

    assert cli.main(["profile", str(llama_path), "--target", "tpu_v6e_1", "--model", "llama3_8b",
                     "--m", "1", "--ctx", "2048", "--calibrate", "--json"]) == 0
    tpu_out = json.loads(capsys.readouterr().out)
    assert tpu_out["report"]["total_pred_us"] > 0

    bad_xml = tmp_path / "broken.xml"
    bad_xml.write_text("<node><unclosed>", encoding="utf-8")
    assert cli.main(["profile", str(bad_xml), "--json"]) == 1
    assert "error" in json.loads(capsys.readouterr().out)


def test_stage4_turn2_remaining_blockers(tmp_path, capsys):
    # P0-C: measured vs summed mismatch AND dropping one repeated dispatch of same (op, family) rejected!
    cal = ResidualCalibrator(M5, runtime="m4_direct")
    before = cal.attribute([
        record("proj", 100, kernel_family="proj6", stack_spill_gbs=500.0),
        record("proj", 100, kernel_family="proj6", stack_spill_gbs=500.0),
        record("other", 100, kernel_family="attn"),
    ], total_obs_us=300.0)
    prop, = diagnose_rewrites(before, M5)[:1]
    after_summed = cal.attribute([
        record("proj", 110, kernel_family="proj6", stack_spill_gbs=10.0),
        record("other", 100, kernel_family="attn"),
    ])  # total_obs_is_measured=False AND dropped second repeated proj!
    out = verify_and_accept_rewrite(before, after_summed, prop, M5, parity_ok=True)
    assert not out.accepted and "incomplete_graph_coverage" in out.rejection_reasons

    # P0-E: CUDA & TPU preserve explicit hot_isolated_invalid, perturbation_pct, and cache_control="none"
    h100 = selkie.resolve_profile("h100_sm90")
    ncu_none = json.dumps({
        "cache_control": "none",
        "kernels": [{"name": "k", "duration_us": 20, "capture_mode": "hot_isolated_invalid",
                     "perturbation_pct": 12.0}],
    })
    c_rec, = cuda.parse_ncu_json(ncu_none, hw_or_profile=h100)
    assert c_rec.capture_mode == HOT and c_rec.perturbation_pct == 12.0
    assert not c_rec.per_iter_flush and c_rec.flush_bytes == 0
    t_rec, = parse_xprof_trace(json.dumps({
        "ops": [{"name": "dot", "self_time_us": 50, "capture_mode": "hot_isolated_invalid",
                 "perturbation_pct": 12.0}]
    }))
    assert t_rec.capture_mode == HOT and t_rec.perturbation_pct == 12.0

    # P0-F: incomplete family (1 valid + 1 hot_invalid in same family) excluded by CLI calibration!
    spec = MultiStreamSpec(16, ctx=2048)
    pred_proj = cal.predict_multistream_physics(spec)["proj6"].pred_us
    half = pred_proj / 2.0
    mixed_path = tmp_path / "mixed.json"
    mixed_path.write_text(json.dumps([
        record("proj_a", half, kernel_family="proj6").to_dict(),
        record("proj_b", half, kernel_family="proj6", capture_mode=HOT).to_dict(),
    ]), encoding="utf-8")
    assert cli.main(["profile", str(mixed_path), "--target", "m5_ultra_80c", "--multistream",
                     "--m", "16", "--ctx", "2048", "--calibrate", "--json"]) == 0
    mixed_out = json.loads(capsys.readouterr().out)
    assert not mixed_out["calibration"]["accepted"]

    # P1-3: missing XML duration rejected instead of fabricated 1 ns
    nodur_xml = tmp_path / "nodur.xml"
    nodur_xml.write_text(
        "<node><schema><col><mnemonic>start</mnemonic></col><col><mnemonic>name</mnemonic></col>"
        "<col><mnemonic>value</mnemonic></col></schema>"
        "<row><t>1000</t><s>GPU Bandwidth</s><v>500</v></row></node>",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no active GPU counter samples"):
        selkie.load_counter_trace(nodur_xml)

    # P1-4: pipe_mismatch included in pathology_flags (blocks calibration!)
    pm_rec = record("pm", 500, expected_ops=10_000_000_000, compulsory_read_bytes=10_000_000,
                    alu_f32_pct=85.0, tensor_unit_pct=2.0)
    assert "pipe_mismatch" in pathology_flags(pm_rec, h100)

    # P1-5: auto-detection for Metal summary with all 4 fields + counters AND top-level XProf `ops`
    m4_full = tmp_path / "m4_full.json"
    m4_full.write_text(json.dumps({
        "op_name": "p", "kernel_family": "p", "capture_mode": IN_SITU, "gpu_us": 40.0,
        "counters": {"GPU Bandwidth": 400.0},
    }), encoding="utf-8")
    assert selkie.load_counter_trace(m4_full)[0].vendor == "apple"
    xprof_ops = tmp_path / "xprof_ops.json"
    xprof_ops.write_text(json.dumps({"ops": [{"name": "dot", "self_time_us": 25.0}]}), encoding="utf-8")
    assert selkie.load_counter_trace(xprof_ops)[0].vendor == "google"


def test_stage5_silicon_fixes_occ_collapse_and_median_window_perturbation():
    # Small-grid decode kernels and 0% Register Pressure Influence are grid-limited, not occ_collapse.
    small_grid = record("o_proj", 1200, grid=(36, 2, 1), threads=(256, 1, 1),
                        occupancy_pct=12.0, target_occupancy_pct=71.0)
    assert "occ_collapse" not in pathology_flags(small_grid, M5)
    zero_reg_inf = record("proj6", 1720, occupancy_pct=6.1, target_occupancy_pct=88.3,
                          extra_vendor_metrics=(("Register Pressure Influence", 0.0),))
    assert "occ_collapse" not in pathology_flags(zero_reg_inf, M5)
    assert not diagnose_rewrites([zero_reg_inf], M5)

    # Genuine GPR-throttled occupancy collapse still triggers both L2 pathology and L3 proposal.
    real_gpr = record("heavy", 2000, occupancy_pct=15.0, target_occupancy_pct=60.0,
                      extra_vendor_metrics=(("Register Pressure Influence", 25.0),))
    assert "occ_collapse" in pathology_flags(real_gpr, M5)
    assert diagnose_rewrites([real_gpr], M5)[0].rule_id == Rule.REG_PRESSURE_REDUCE_SG_OR_TILE

    h100 = selkie.resolve_profile("h100_sm90")
    wide_nv = record("wide_nv", 2000, grid=(256, 4, 1), threads=(256, 1, 1),
                     occupancy_pct=15.0, target_occupancy_pct=75.0)
    assert "occ_collapse" in pathology_flags(wide_nv, h100)

    # With >= 3 repeats per window, a single-shot OS spike is median-filtered while systematic
    # >= 3% overhead is still caught and rejected.
    def _win(cb_ms, us):
        return dict(total_ops=1, cb_gpu_ms=cb_ms, ops=[dict(index=0, op_id="op0", kernel_id="k", gpu_us=us)])

    one_spike = metal.aggregate_dispatch_windows(
        [_win(1.003, 500.0), _win(1.060, 520.0), _win(1.004, 500.0)], baseline_uninst_us=1000.0
    )
    assert one_spike["max_perturbation_pct"] == pytest.approx(0.4)
    assert one_spike["raw_max_perturbation_pct"] == pytest.approx(6.0)
    systematic = metal.aggregate_dispatch_windows(
        [_win(1.030, 500.0), _win(1.032, 500.0), _win(1.005, 500.0)], baseline_uninst_us=1000.0
    )
    assert systematic["max_perturbation_pct"] == pytest.approx(3.0)

    # Hysteresis absorbs knife-edge boundary jitter (24.3% -> 25.4% MMU limiter when DRAM BW rises)
    # while STILL rejecting genuine new pathologies (None -> 26%, or 24.3% -> 31%).
    cal = ResidualCalibrator(M5, runtime="m4_direct")
    b_rep = cal.attribute([
        record("proj6", 1900, stack_spill_gbs=1400.0),
        record("lm_head", 410, mmu_limiter_pct=24.3),
    ], total_obs_us=2310.0)
    prop, = diagnose_rewrites(b_rep, M5)
    a_jitter = cal.attribute([
        record("proj6", 1750, stack_spill_gbs=0.2),
        record("lm_head", 410, mmu_limiter_pct=25.4),
    ], total_obs_us=2160.0)
    assert verify_and_accept_rewrite(b_rep, a_jitter, prop, M5, parity_ok=True).accepted
    a_real = cal.attribute([
        record("proj6", 1750, stack_spill_gbs=0.2),
        record("lm_head", 410, mmu_limiter_pct=31.0),
    ], total_obs_us=2160.0)
    out_real = verify_and_accept_rewrite(b_rep, a_real, prop, M5, parity_ok=True)
    assert not out_real.accepted and "new_pathologies" in out_real.rejection_reasons


def test_parse_samples_keeps_multicadence_shader_core_counters():
    xml = """<node>
<schema><col><mnemonic>start</mnemonic></col><col><mnemonic>duration</mnemonic></col>
<col><mnemonic>name</mnemonic></col><col><mnemonic>value</mnemonic></col></schema>
<row><t>0</t><d>1000</d><s>GPU Bandwidth</s><v>0.2</v></row>
<row><t>0</t><d>1000</d><s>Neural Accelerator Utilization</s><v>10</v></row>
<row><t>100</t><d>900</d><s>Stack L1 Read Bandwidth</s><v>50</v></row>
<row><t>1000</t><d>1000</d><s>GPU Bandwidth</s><v>480</v></row>
<row><t>1000</t><d>950</d><s>Neural Accelerator Utilization</s><v>20</v></row>
<row><t>1500</t><d>1000</d><s>Stack L1 Read Bandwidth</s><v>8</v></row>
<row><t>2000</t><d>1000</d><s>GPU Bandwidth</s><v>520</v></row>
<row><t>2000</t><d>1001</d><s>Last Level Cache Bandwidth</s><v>1000</v></row>
<row><t>3000</t><d>1000</d><s>GPU Bandwidth</s><v>0.3</v></row>
<row><t>3001</t><d>999</d><s>Neural Accelerator Utilization</s><v>99</v></row>
</node>"""
    parsed = metal.parse_xctrace_gpu_counters_xml(xml)
    assert parsed["sample_count"] == 5
    assert parsed["means"]["GPU Bandwidth"] == pytest.approx(500.0)
    assert parsed["means"]["Neural Accelerator Utilization"] == pytest.approx(20.0)
    assert parsed["means"]["Stack L1 Read Bandwidth"] == pytest.approx(8.0 * GIB_TO_GB)
    assert parsed["means"]["Last Level Cache Bandwidth"] == pytest.approx(1000.0)
    assert parsed["counter_units"]["Stack L1 Read Bandwidth"] == "GB/s"
    assert parsed["counter_units"]["Last Level Cache Bandwidth"] == "GB/s"

    # All-idle GPU Bandwidth trace keeps zero active rows; traces without GPU Bandwidth keep all rows.
    all_idle = """<node>
<schema><col><mnemonic>start</mnemonic></col><col><mnemonic>duration</mnemonic></col>
<col><mnemonic>name</mnemonic></col><col><mnemonic>value</mnemonic></col></schema>
<row><t>0</t><d>1000</d><s>GPU Bandwidth</s><v>0.1</v></row>
<row><t>0</t><d>900</d><s>Neural Accelerator Utilization</s><v>5</v></row>
</node>"""
    empty_active = metal.parse_xctrace_gpu_counters_xml(all_idle)
    assert empty_active["sample_count"] == 0 and empty_active["means"] == {}

    no_bw = """<node>
<schema><col><mnemonic>start</mnemonic></col><col><mnemonic>duration</mnemonic></col>
<col><mnemonic>name</mnemonic></col><col><mnemonic>value</mnemonic></col></schema>
<row><t>0</t><d>1000</d><s>Neural Accelerator Utilization</s><v>12</v></row>
<row><t>1000</t><d>1000</d><s>Neural Accelerator Utilization</s><v>18</v></row>
</node>"""
    kept_all = metal.parse_xctrace_gpu_counters_xml(no_bw)
    assert kept_all["sample_count"] == 2 and kept_all["means"]["Neural Accelerator Utilization"] == pytest.approx(15.0)

    # Unsorted spans and None GPU Bandwidth are handled safely in _active_rows.
    unsorted = [
        dict(start_ns=2000, duration_ns=1000, counters={"GPU Bandwidth": 400.0}),
        dict(start_ns=2100, duration_ns=500, counters={"Kernel Occupancy": 42.0}),
        dict(start_ns=500, duration_ns=500, counters={"GPU Bandwidth": None}),
        dict(start_ns=500, duration_ns=500, counters={"Kernel Occupancy": 99.0}),
        dict(start_ns=1000, duration_ns=1000, counters={"GPU Bandwidth": 300.0}),
    ]
    kept = metal._active_rows(unsorted, 1.0)
    assert len(kept) == 3 and kept[1]["counters"] == {"Kernel Occupancy": 42.0}


def test_whole_graph_slc_reuse_mirage_and_negative_controls():
    ref_m5 = selkie.resolve_profile("m5_ultra_80c")
    ws = 19_700_894_899
    # Real M5 Ultra B=16 ragged64 whole-graph captures (default and NAX) stream ~30.1 GB from DRAM
    # (>1.5x full static model) while legitimately hitting 56-58% in SLC across rows/experts.
    ragged = KernelCounterRecord(
        op_name="sparse_moe_b16_ragged64_spec", kernel_family="whole_graph",
        capture_mode=IN_SITU, granularity="whole_graph", gpu_us=67_420.0,
        working_set_bytes=ws, graph_working_set_bytes=ws,
        compulsory_read_bytes=4_040_000_000, compulsory_write_bytes=10_000_000,
        dram_bw_gbs=446.827, cache_bw_gbs=1074.921, cache_hit_pct=58.432,
        perturbation_pct=0.2,
    )
    ragged_nax = replace(
        ragged, op_name="sparse_moe_b16_ragged64_spec_nax", gpu_us=67_070.0,
        dram_bw_gbs=449.821, cache_bw_gbs=1025.130, cache_hit_pct=56.121,
    )
    assert not detect_hot_cache_mirage(ragged, ref_m5, full_graph_working_set_bytes=ws).is_mirage
    assert not detect_hot_cache_mirage(ragged_nax, ref_m5, full_graph_working_set_bytes=ws).is_mirage

    # Active expert slice <= 2 * SLC stays accepted in-situ even without whole-graph DRAM totals.
    active_slice = replace(ragged, working_set_bytes=ref_m5.knowledge.memory.outer_cache().full_hit_bytes,
                           dram_bw_gbs=None, cache_bw_gbs=None)
    assert not detect_hot_cache_mirage(active_slice, ref_m5, full_graph_working_set_bytes=ws).is_mirage

    # Every negative control MUST still be rejected.
    rejected_cases = [
        replace(ragged, capture_mode=COLD, per_iter_flush=True, flush_bytes=512 << 20),
        replace(ragged, capture_mode=HOT),
        replace(ragged, granularity="family"),
        replace(ragged, granularity="dispatch"),
        replace(ragged, dram_bw_gbs=None, cache_bw_gbs=None),
        replace(ragged, gpu_us=20_000.0),  # 8.9 GB DRAM << 19.7 GB static graph
        replace(ragged, compulsory_read_bytes=35_000_000_000),  # 30.1 GB DRAM < 35.0 GB compulsory
        replace(ragged, dram_bw_gbs=50.0, gpu_us=500_000.0),  # < 15% of 780 GB/s peak DRAM BW
        replace(ragged, cache_hit_pct=80.96),  # > 75% extreme hit rate
    ]
    for case in rejected_cases:
        chk = detect_hot_cache_mirage(case, ref_m5, full_graph_working_set_bytes=ws)
        assert chk.is_mirage and any("cache_hit_pct" in r for r in chk.reasons), (case, chk)

    # Perturbation > 2% still triggers rejection on whole-graph ragged64.
    pert_chk = detect_hot_cache_mirage(replace(ragged, perturbation_pct=2.55), ref_m5,
                                       full_graph_working_set_bytes=ws)
    assert pert_chk.is_mirage and pert_chk.reasons == ("timing perturbation exceeds limit",)
