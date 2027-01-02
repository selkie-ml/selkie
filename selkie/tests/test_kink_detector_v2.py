"""Traffic, scale invariance and regressions from the published batch curves."""
from dataclasses import replace
import json
from math import inf, log, nan, nextafter
from pathlib import Path

import pytest

from selkie.lower.kink_detector import (
    DEFAULT_SMOOTH_RIDGE_RHO, ParetoPoint, RooflineParams, audit_benchmarks_json,
    detect_pareto_kinks,
)


def test_smooth_ridge_and_hard_max():
    roof = RooflineParams(1000., 100., 1e9, flops_per_token=1e10, overhead_ms=.25)
    smooth = replace(roof, smooth_ridge_rho=.9)
    p = log(2.) / log(2. - DEFAULT_SMOOTH_RIDGE_RHO)
    assert roof.latency_ms(20) == 2.25
    assert roof.smooth_latency_ms(10) == pytest.approx(1.35)
    assert smooth.latency_ms(20) == pytest.approx(.25 + (1 + 2**p)**(1 / p))
    assert smooth.smooth_latency_ms(10, rho=1.) == roof.latency_ms(10)
    assert smooth.smooth_latency_ms(10, rho=nextafter(1., 0.)) == pytest.approx(1.25)
    assert replace(smooth, base_bytes=0).latency_ms(20) == 2.25
    assert replace(smooth, base_bytes=1e280).latency_ms(1) == pytest.approx(1e271)


@pytest.mark.parametrize("value", [False, True, 0., -1., inf, nan, "1"])
def test_invalid_scales(value):
    roof = RooflineParams(1000, 100)
    with pytest.raises(ValueError):
        replace(roof, smooth_ridge_rho=value)
    with pytest.raises(ValueError):
        roof.smooth_latency_ms(1, rho=value)
    with pytest.raises(ValueError):
        detect_pareto_kinks([ParetoPoint(1, 1, 1), ParetoPoint(2, 1, 1)], chord_scale=value)
    if value != 0 or isinstance(value, bool):
        with pytest.raises(ValueError):
            ParetoPoint(1, 1, 1, observed_active_experts=value)
        with pytest.raises(ValueError):
            roof.memory_ms(1, observed_active_experts=value)


def test_observations_and_healthy_traffic():
    # Solve for a base such that (base + U4) / (base + U1) == 2.20.
    u4 = 128 * (1 - (1 - 8 / 128) ** 4)
    base = (u4 - 2.2 * 8) / 1.2
    roof = RooflineParams(917, 240, base * 1e8, num_experts=128, top_k=8,
                          expert_ffn_bytes=1e8, routing_mode="static_balanced", smooth_ridge_rho=.9)
    assert roof.traffic_bytes(4) == pytest.approx((base + u4) * 1e8)
    assert roof.traffic_bytes(4) / roof.traffic_bytes(1) == pytest.approx(2.2)
    assert roof.traffic_bytes(4, observed_active_experts=0) == roof.base_bytes
    assert roof.memory_ms(4, observed_active_experts=5.5) == pytest.approx((base + 5.5) * 100 / 917)
    assert replace(roof, routing_mode="upper_bound").traffic_bytes(4) == (base + 32) * 1e8
    ridge = RooflineParams(1000, 100, 1e9, flops_per_token=1e10, smooth_ridge_rho=.9)
    for model, obs in ((roof, {}), (roof, {4: 9., 16: 38.}), (ridge, {})):
        points = []
        for b in (1, 4, 8, 10, 16, 64):
            ms = 1.7 * model.latency_ms(b, observed_active_experts=obs.get(b))
            bw = model.traffic_bytes(b, observed_active_experts=obs.get(b)) / (ms * 1e6)
            points.append(ParetoPoint(b, ms, bw, observed_active_experts=obs.get(b)))
        report = detect_pareto_kinks(points, roofline=model)
        assert report == detect_pareto_kinks(points, roofline=model, policy="traffic_chord")
        assert not report.flagged_batches
        for f in report.findings:
            assert f.tau == pytest.approx(1.7)
            assert f.score < 1


@pytest.mark.parametrize("policy", ["traffic_chord", "envelope"])
def test_log_chord_scale_and_first_step(policy):
    def sweep(factor):
        points = [ParetoPoint(b, t, 100., roof_latency_ms=r * factor)
                  for b, t, r in [(1, 1., 1.), (4, 2.4, 2.), (8, 3., 4.)]]
        return detect_pareto_kinks(points, policy=policy).findings[1]

    for scale in (1., 1e-7, 1e8):
        f = sweep(scale)
        chord = log(1.2) - (log(4) / log(8)) * log(.75)
        assert f.tau == pytest.approx(1.2 / scale)
        assert f.chord_excess == pytest.approx(chord)
        assert f.score == f.chord_score == pytest.approx(chord / .12)
        assert f.excess_ratio == pytest.approx(.2)
        assert f.excess_env == pytest.approx(.2)
        assert f.reason == "chord_excess"


def test_first_interval_and_partial_roofs():
    pts = [ParetoPoint(b, t, 100 / t) for b, t in ((1, 1), (4, 1.55), (16, 1.6))]
    report = detect_pareto_kinks(pts, policy="traffic_chord")
    f = report.findings[1]
    assert f.flagged and f.score == pytest.approx(.55 / .12)
    assert f.chord_score > 1 and f.reason == "first_interval"
    f = detect_pareto_kinks(pts[:2], policy="traffic_chord", excess_step_scale=1).findings[1]
    assert f.score == pytest.approx(.55 / .15) and f.reason == "envelope_excess"
    assert f.chord_score is None
    pts[0] = replace(pts[0], roof_latency_ms=10.)
    pts[1] = replace(pts[1], roof_latency_ms=15.5)
    report = detect_pareto_kinks(pts, policy="traffic_chord")
    assert [f.tau for f in report.findings] == pytest.approx([.1, .1, 1.6 / 15.5])
    assert not report.flagged_batches


def test_benchmark_audit():
    summary = audit_benchmarks_json(Path(__file__).parents[2] / "site/data/benchmarks.json")
    assert (summary.total_tabs, summary.skipped_tabs, summary.audited_tabs) == (22, 3, 19)
    assert summary.flagged_tabs == sum(bool(t.flagged_batches) for t in summary.tabs)
    tabs = {}
    for tab in summary.tabs:
        if tab.skipped:
            assert tab.platform_id == "tpu" and tab.batches == (64,)
            assert tab.skip_reason == "single_point" and tab.report is None
        else:
            assert tab.batches == tuple(f.batch for f in tab.report.findings)
            assert tab.max_score == max(f.score for f in tab.report.findings)
            tabs[tab.platform_id, tab.tab_label.split(" (")[0], tab.precision] = tab
    for key, minimum, chord in [
        (("blackwell", "Qwen3-30B-A3B", "AWQ"), 2.0, 2.0),
        (("amd", "Qwen3-8B", "Q4"), 3.0, 1.2),
        (("amd", "Llama-3-8B", "Q4"), 3.0, 1.2),
        (("apple", "Mistral-Small-3.1-24B", "Q4_K_M"), 2.5, 0.5),
    ]:
        tab = tabs[key]
        f = tab.report.findings[1]
        assert 4 in tab.flagged_batches and f.batch == 4
        assert f.score >= minimum and f.chord_score >= chord
    for key in (("amd", "Qwen3-30B-A3B", "Q4"), ("blackwell", "Llama-3-8B", "BF16"),
                ("blackwell", "Qwen3-8B", "BF16"), ("ada", "Llama-3-8B", "BF16"),
                ("apple", "Qwen3-30B-A3B", "Q4")):
        assert tabs[key].flagged_batches == ()


def test_unknown_model_and_ms_precedence(tmp_path):
    series = {"style": "selkie", "points": [{"c": 4, "ms": 2, "x": 1}, {"c": 1, "x": 1000}]}
    tab = {"label": "Future", "series": [{"style": "other"}, series]}
    missing_tab = {"label": "NoSelkie", "series": [{"style": "coral", "points": [{"c": 1, "x": 10}]}]}
    bad_ms_tab = {"label": "BadMs", "series": [{"style": "selkie", "points": [{"c": 1, "ms": 0, "x": 10}, {"c": 4, "x": 0}]}]}
    path = tmp_path / "custom.json"
    path.write_text(json.dumps({"pareto_platforms": [
        {"id": "unknown_gpu", "hardware": "FutureGPU", "tabs": [tab, missing_tab, bad_ms_tab]}
    ]}))
    summary = audit_benchmarks_json(path)
    assert (summary.total_tabs, summary.audited_tabs, summary.skipped_tabs) == (3, 1, 2)
    result, missing, bad = summary.tabs
    assert result.latencies_ms == (1., 2.) and result.flagged_batches == (4,)
    assert missing.skipped and missing.skip_reason == "missing_selkie_series"
    assert bad.skipped and bad.skip_reason == "invalid_measurements"
