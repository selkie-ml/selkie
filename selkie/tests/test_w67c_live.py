"""Explicitly enabled live-silicon acceptance harnesses for Wave 67C (Metal 4, TPU v6e, Multi-CPU)."""
from __future__ import annotations

import os
from statistics import median
import sys
import time

import pytest


LIVE_ENABLED = os.environ.get("SELKIE_LIVE_W67C") == "1"


def _warm_cache_ms(session, expected_fit, repeats=25) -> float:
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        warm = session.calibrate(budget_s=2.0)
        samples.append((time.perf_counter_ns() - t0) / 1e6)
        assert warm == expected_fit
    return median(samples)


@pytest.mark.skipif(not LIVE_ENABLED, reason="Set SELKIE_LIVE_W67C=1 to run live silicon certs")
def test_live_cpu_calibration(tmp_path, capsys):
    import selkie
    from selkie.backends.cpu_sme.cost_model import _curves, select_cpu_choice

    t0 = time.perf_counter()
    with selkie.open_learning("host_cpu", root=tmp_path) as session:
        fit = session.calibrate(budget_s=45.0)
        assert fit is not None and fit.bw_accepted
        assert fit.persistable is True
        assert fit.dram_read_gbs > 0 and fit.dram_write_gbs > 0
        diag = session.provider_diagnostics
        assert diag.get("worker_scaling") and diag["worker_scaling"][0].get("working_sets")
        assert diag.get("wipe_ok") is True
        cold_choice = select_cpu_choice(1, 1024, 1024, calibration=fit, reuse=32)
        if sys.platform == "linux":
            perf = diag.get("perf") or {}
            assert perf.get("available") in (True, False)
            out, err = capsys.readouterr()
            assert err == ""
        elif sys.platform == "darwin":
            rusage = diag.get("rusage_v6") or {}
            assert rusage.get("available") is True
            assert (rusage.get("ipc") or 0) > 0
    wall_s = time.perf_counter() - t0
    assert wall_s < 59.0
    _curves.clear()
    with selkie.open_learning("host_cpu", root=tmp_path) as warm:
        warm_fit = warm.calibrate(budget_s=2.0)
        assert warm_fit == fit
        assert warm._calibration_report()["calibration_status"] == "cached"
        assert _warm_cache_ms(warm, fit) < 1.0
        warm_choice = select_cpu_choice(1, 1024, 1024, calibration=warm_fit, reuse=32)
        assert warm_choice == cold_choice


@pytest.mark.skipif(not LIVE_ENABLED or sys.platform != "darwin",
                    reason="Requires macOS Apple Silicon + SELKIE_LIVE_W67C=1")
def test_live_metal4_calibration(tmp_path):
    import selkie

    t0 = time.perf_counter()
    with selkie.open_learning("metal4", root=tmp_path) as session:
        fit = session.calibrate(budget_s=50.0)
        assert fit is not None and fit.bw_accepted
        assert fit.persistable is True
        assert fit.provenance.state in ("FULL_CALIBRATED", "PARTIAL_CALIBRATED")
        assert fit.dram_read_gbs > 0 and fit.dram_write_gbs > 0
    wall_s = time.perf_counter() - t0
    assert wall_s < 59.0
    with selkie.open_learning("metal4", root=tmp_path) as warm:
        assert warm.calibrate(budget_s=2.0) == fit
        assert warm._calibration_report()["calibration_status"] == "cached"
        assert _warm_cache_ms(warm, fit) < 1.0


@pytest.mark.skipif(not LIVE_ENABLED or not (os.environ.get("TPU_NAME") or os.environ.get("SELKIE_LIVE_TPU") == "1"),
                    reason="Requires TPU v6e + SELKIE_LIVE_W67C=1")
def test_live_tpu_v6e_calibration(tmp_path):
    from dataclasses import replace
    import selkie
    from selkie.lower.tpu_plan import lower_tpu_execution_plan, verify_tpu_execution_plan
    from selkie.lower.tpu_schedule import TpuSchedule, select_tpu_schedule
    from selkie import resolve_profile

    t0 = time.perf_counter()
    with selkie.open_learning("tpu_pallas", root=tmp_path) as session:
        fit = session.calibrate(budget_s=55.0)
        assert fit is not None and fit.bw_accepted
        assert fit.persistable is True
        diag = session.provider_diagnostics
        dma = diag.get("dma_read_gbs") or {}
        assert dma.get("2") and dma.get("4")
        assert dma["4"] >= 1.20 * dma["2"]
    wall_s = time.perf_counter() - t0
    assert wall_s < 59.0
    with selkie.open_learning("tpu_pallas", root=tmp_path) as warm:
        assert warm.calibrate(budget_s=2.0) == fit
        assert warm._calibration_report()["calibration_status"] == "cached"
        assert _warm_cache_ms(warm, fit) < 1.0
    spec = selkie.build_model_spec("decoder_fixture")
    profile = resolve_profile("tpu_v6e_1")
    cal_payload = {
        "decision": "enabled",
        "ranking_decision": "enabled",
        "competing_groups": 4,
        "dma_read_gbs": dma,
        "hbm_read_gbs": fit.dram_read_gbs,
        "hbm_write_gbs": fit.dram_write_gbs,
        "mxu_bf16_tflops": diag.get("mxu_bf16_tflops") or 160.0,
        "dispatch_us": diag.get("dispatch_us") or 25.0,
        "families": {"dense": {"decision": "enabled", "competing_groups": 4, "bw_scale": 1.0, "mxu_scale": 1.0}},
    }
    plan = lower_tpu_execution_plan(spec, profile, calibration=cal_payload)
    verify_tpu_execution_plan(plan, profile)
    # Constrained VMEM must reject 4-slot DMA and fall back to 2-slot / legacy
    from selkie.lower.tpu_schedule import dma_dense_candidates
    constrained = replace(profile, tpu=replace(profile.tpu, mosaic_limit_bytes=384 * 1024))
    cands = dma_dense_candidates(profile)
    picked = select_tpu_schedule(cands, profile=constrained, calibration=cal_payload,
                                 workload={"family": "dense", "m": 128, "n": 1024, "k": 1024, "dtype": "bf16"})
    assert picked.dma_slots != 4
