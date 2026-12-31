"""Offline collector-to-consumer replay with real parsers and device boundary fixtures."""
from contextlib import redirect_stdout
import ctypes as ct
from dataclasses import replace
from io import StringIO
import json
from math import isclose
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

from selkie import load_counter_trace, train_sim
from selkie.backends.cuda_cute import counter_capture as cuda, counter_driver as driver
from selkie.backends.metal4 import counter_capture as metal
from selkie.backends.tpu_pallas import counter_capture as tpu
from selkie.calibrate import PhysicalCalibrator
from selkie.cli import main
from selkie.counters import KernelCounterRecord, ResidualCalibrator, update_cusum_drift, validate_counter_batch
from selkie.lower.counter_guided import diagnose_rewrites, verify_and_accept_rewrite
from selkie.lower.fusion_cost import load_fusion_cost_profile, load_fusion_cost_profile_from_table
from selkie.lower.hw_solver import solve_hardware_plan
from selkie.model_sim import resolve_profile, simulate_model
from selkie.models import build_model_spec
from selkie.sim import SelkieSim
from selkie.target import (CounterSample, CusumDriftState, SkuFingerprint, apply_tier_b_overlay,
                           load_physical_overlay, save_physical_overlay)
from selkie.train_sim import TrainingConfig, simulate_training


def _cli(*args, status=0):
    output = StringIO()
    with redirect_stdout(output):
        code = main([*map(str, args), "--json"])
    assert code == status, output.getvalue()
    return json.loads(output.getvalue())


def _cuda_samples(profile):
    # Model only the driver ABI. The collector owns context, events and statistics.
    address = 2**44 + 7
    attrs = {75: 9, 76: 0, 16: 132, 38: 50 << 20, 81: 228 << 10, 1: 1024, 82: 65536, 10: 32}

    def put(out, value):
        out._obj.value = value
        return 0

    def launch(fn, *args):
        assert fn.value == address and args[-3].value == address
        assert ct.cast(args[-2][0], ct.POINTER(ct.c_uint64))[0] == address
        return 0

    cu = SimpleNamespace(
        cuInit=lambda flags: 0, cuDeviceGet=lambda out, ordinal: put(out, ordinal),
        cuDeviceGetName=lambda out, size, dev: setattr(out, "value", b"NVIDIA H100 80GB HBM3"),
        cuDeviceGetPCIBusId=lambda out, size, dev: setattr(out, "value", b"0000:43:00.0"),
        cuDriverGetVersion=lambda out: put(out, 12080),
        cuDeviceGetAttribute=lambda out, index, dev: put(out, attrs[index]),
        cuCtxGetCurrent=lambda out: put(out, 0), cuCtxSetCurrent=lambda ctx: 0,
        cuDevicePrimaryCtxRetain=lambda out, dev: put(out, address),
        cuDevicePrimaryCtxRelease_v2=lambda dev: 0,
        cuStreamCreate=lambda out, flags: put(out, address), cuStreamDestroy_v2=lambda stream: 0,
        cuStreamSynchronize=lambda stream: 0, cuEventCreate=lambda out, flags: put(out, address),
        cuEventRecord=lambda event, stream: 0, cuEventSynchronize=lambda event: 0,
        cuEventDestroy_v2=lambda event: 0, cuLaunchKernel=launch,
        cuEventElapsedTime_v2=lambda out, start, end: put(out, i / 8),
    )

    def load(name):
        if name == "libcuda.so.1":
            return cu
        raise OSError(name)

    rows = []
    with patch.object(ct, "CDLL", load), driver.CudaTier0Collector() as gpu:
        assert cu.cuLaunchKernel.argtypes == (ct.c_void_p, *(ct.c_uint,) * 7, ct.c_void_p,
                                              ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p))
        assert cu.cuLaunchKernel.restype is ct.c_int
        for i in range(1, 5):
            timing = gpu.launch_and_time(address, 1, 32, [address], repeats=5)
            rows.append(gpu.build_tier0_sample(
                kernel_class="dense_stream", group_id=str(i), candidate_id="event",
                timing=timing, parity_ok=True, anchor_drift_pct=.1,
                static_attrs={"read_bytes": int(125_000 * i * profile.dram_read_gbs * .8)}))
    activity = dict(kernel_name="read", start_ns=0, end_ns=125000, per_iter_flush=True,
                    flush_bytes=2 * profile.cache_bytes, capture_mode="cold_flushed_micro",
                    perturbation_pct=.1, compulsory_read_bytes=rows[0].static_attrs["read_bytes"])
    record, = cuda.parse_cupti_records(json.dumps({"activities": [activity]}))
    rows.append(cuda.cuda_record_to_counter_sample(
        record, sku=gpu.sku, tier="tier0_calibration", kernel_class="dense_stream",
        group_id="passive", candidate_id="cupti"))
    return rows


def _samples(backend, profile):
    if backend == "cuda_cute":
        return _cuda_samples(profile)
    sku = SkuFingerprint.from_target_profile(profile, driver_major=2)
    rows = []
    for i in range(1, 5):
        duration = i * 100
        size = round(duration * 1000 * profile.dram_read_gbs * .8)
        meta = dict(sku=sku, kernel_class="dense_stream", group_id=str(i), candidate_id="read",
                    parity_ok=True, anchor_drift_pct=.1, raw_us=[duration] * 5)
        if backend == "metal4":
            start = 2**60
            rows.append(metal.stage_timestamp_to_counter_sample(
                **meta, start_ticks=start, end_ticks=start + duration * 24, tick_freq_hz=24e6,
                pipeline_attrs={"threadExecutionWidth": 32, "shape_bytes": size}, perturbation_pct=.2))
        else:
            rows.append(tpu.tpu_compiled_sample(
                **meta, duration_us=duration, cost_analysis={"bytes accessed": size},
                memory_analysis={"temp_size_in_bytes": 4096}))
    return rows


def _closed_loop(root, backend, target):
    profile = resolve_profile(target)
    samples = _samples(backend, profile)
    sku = samples[0].sku
    payload = json.loads(json.dumps([s.to_dict() for s in samples], allow_nan=False))
    assert [CounterSample.from_dict(row) for row in payload] == samples
    batch = validate_counter_batch(samples, expected_sku=sku)
    assert batch.accepted and batch.accepted_samples == tuple(samples)
    fit = PhysicalCalibrator().fit(batch.accepted_samples, sku, profile)
    assert fit.accepted and isclose(fit.tier_b_map()["bw_stream_read_gbs"],
                                    .8 * profile.dram_read_gbs, rel_tol=.002)
    path = save_physical_overlay(fit, root / "fit.json")
    assert load_physical_overlay(path, sku) == fit
    source = root / "counters.json"
    out = root / "cli.json"
    for text in (json.dumps(payload, indent=2), json.dumps({"samples": payload}),
                 json.dumps({"sku": sku.to_dict(), "samples": [
                     {k: v for k, v in row.items() if k != "sku"} for row in payload]}),
                 "\n".join(map(json.dumps, payload))):
        source.write_text(text)
        assert _cli("calibrate", "--from-counters", source, "--out", out) == fit.to_dict()
        overlay = load_physical_overlay(out, sku)
        assert overlay == fit
        out.unlink()
    source.write_text(json.dumps(payload[0]))
    assert "DENSE_STREAM_MAPE" in _cli("calibrate", "--from-counters", source, "--validate-only",
                                      status=1)["rejection_reasons"]
    adjusted = apply_tier_b_overlay(profile, overlay, expected_sku=sku)
    opts = dict(physical_overlay=overlay, expected_sku=sku)
    cost = load_fusion_cost_profile(profile, physical=overlay, expected_sku=sku)
    assert cost.physical_overlay_sha256 == fit.payload_sha256
    assert cost.dram_read_gbs == adjusted.dram_read_gbs < profile.dram_read_gbs
    assert solve_hardware_plan(profile, **opts) == solve_hardware_plan(adjusted)
    assert SelkieSim(profile, **opts).profile == adjusted
    spec = build_model_spec("training_moe")
    cfg = TrainingConfig(seq_len=32)
    model = simulate_model(spec, profile, ctx=32, **opts)
    train = simulate_training(spec, profile, cfg, **opts)
    assert model.gpu_ms_per_round > simulate_model(spec, profile, ctx=32).gpu_ms_per_round
    assert train.step_ms > simulate_training(spec, profile, cfg).step_ms
    args = ("training_moe", "--target", target, "--physical-overlay", path)
    assert _cli("sim", *args, "--ctx", 32)["gpu_ms_per_round"] == model.gpu_ms_per_round
    assert _cli("train-sim", *args, "--seq-len", 32)["step_ms"] == train.step_ms


def test_closed_loop_without_frameworks(tmp_path):
    program = """
import runpy, sys
from pathlib import Path
attempts = []
class Block:
    def find_spec(self, fullname, *args):
        if fullname.partition('.')[0] in ('torch', 'scipy'):
            attempts.append(fullname)
            raise ImportError(fullname)
sys.meta_path.insert(0, Block())
loop = runpy.run_path(sys.argv[1])['_closed_loop']
for backend, target in [('cuda_cute', 'h100_80gb_sm90'), ('metal4', 'm5_max_40c'),
                        ('tpu_pallas', 'tpu_v5e_1')]:
    loop(Path(sys.argv[2]) / backend, backend, target)
assert not attempts, attempts
assert 'torch' not in sys.modules and 'scipy' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-B", "-c", program, __file__, tmp_path],
                            cwd=Path(__file__).resolve().parents[2], capture_output=True,
                            text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_profiler_records_cannot_be_promoted_on_replay(tmp_path):
    profile = resolve_profile("l4_sm89")
    sku = SkuFingerprint.from_target_profile(profile)
    ids = dict(kernel_class="dense_stream", group_id="g", candidate_id="c")
    row, = cuda.parse_ncu_json(dict(cache_control="all", kernels=[dict(name="k", gpu_us=10)],
                                    perturbation_pct=.1), hw_or_profile=profile)
    assert row.per_iter_flush and row.flush_bytes == 2 * profile.cache_bytes
    path = tmp_path / "ncu.json"
    path.write_text(json.dumps(row.to_dict()))
    restored, = load_counter_trace(path)
    assert restored == row
    ncu = cuda.cuda_record_to_counter_sample(restored, sku=sku, **ids, tier="tier0_calibration")
    records = tpu.parse_xprof_trace({"ops": [dict(name="k", gpu_us=10)]}, perturbation_pct=.1)
    xprof, = tpu.xprof_to_counter_samples(records, **ids, diagnostic_only=False,
                                          sku=SkuFingerprint.from_target_profile(resolve_profile("tpu_v5e_1")))
    xml = ("<node><row><start>0</start><duration>10000</duration><name>GPU Bandwidth</name>"
           "<value>100</value></row></node>")
    trace = metal.parse_xctrace_gpu_counters_xml(xml)
    prof = metal.profile13_to_counter_sample(trace, **ids, perturbation_pct=.1,
                                             sku=SkuFingerprint.from_target_profile(resolve_profile("m5_max_40c")))
    for sample in (ncu, xprof, prof):
        assert sample.diagnostic_only and sample.tier == "tier1_diagnostic"
        data = sample.to_dict()
        path.write_text(json.dumps(data))
        assert "TIER1_NOT_ALLOWED" in _cli("calibrate", "--from-counters", path, "--validate-only",
                                           status=1)["rejection_reasons"]
        data.update(tier="tier0_calibration", diagnostic_only=False)
        assert "DIAGNOSTIC_ONLY" in validate_counter_batch([CounterSample.from_dict(data)]).rejection_reasons


def test_cupti_embedded_evidence_and_mixed_driver_veto():
    profile = resolve_profile("h100_80gb_sm90")
    rows = _cuda_samples(profile)
    sample = rows[-1]
    other = replace(sample.sku, driver_major=13)
    assert "SKU_MISMATCH" in validate_counter_batch([sample, replace(sample, sku=other)]).rejection_reasons
    for changes, reason in (
        (dict(flush_bytes=1), "INVALID_CACHE_EVIDENCE"),
        (dict(capture_mode="hot_isolated_invalid"), "INVALID_CACHE_EVIDENCE"),
        (dict(perturbation_pct=5), "RECORD_MISMATCH"),
        (dict(gpu_us=999), "RECORD_MISMATCH"),
        (dict(vendor="apple"), "RECORD_MISMATCH"),
    ):
        bad = replace(sample, record=dict(sample.record, **changes))
        assert reason in validate_counter_batch([bad]).rejection_reasons
    for where in ("row", "container"):
        item = dict(name="k", gpu_us=125)
        payload = dict(kernels=[item])
        evidence = item if where == "row" else payload
        evidence.update(per_iter_flush=True, flush_bytes=2 * profile.cache_bytes)
        record, = cuda.parse_ncu_json(payload)
        assert record.capture_mode == "cold_flushed_micro" and record.per_iter_flush
        evidence.update(flush_bytes=0, cache_control="all")
        record, = cuda.parse_ncu_json(payload, hw_or_profile=profile)
        assert record.capture_mode == "hot_isolated_invalid" and not record.per_iter_flush


def test_jitter_and_drift_cannot_publish():
    profile = resolve_profile("tpu_v5e_1")
    rows = _samples("tpu_pallas", profile)
    sku = rows[0].sku
    ids = dict(kernel_class="dense_stream", group_id="g", candidate_id="x", raw_us=[10, 10, 10, 10, 20])
    compiled = tpu.tpu_compiled_sample(**ids, sku=sku, duration_us=10, static_attrs={"read_bytes": 5000})
    timed = metal.stage_timestamp_to_counter_sample(
        **ids, sku=SkuFingerprint.from_target_profile(resolve_profile("m5_max_40c")),
        start_ticks=0, end_ticks=10, tick_freq_hz=1e6, perturbation_pct=0.)
    for sample in (compiled, timed):
        assert "HIGH_P95_TAIL" in validate_counter_batch([sample]).rejection_reasons
    suspect = update_cusum_drift(CusumDriftState(), [7], driver_major=sku.driver_major)
    shifted = update_cusum_drift(suspect.state, [7])
    assert shifted.status == "REGIME_RECALIBRATE"
    assert update_cusum_drift(shifted.state, [0]).status == shifted.status
    for drift in (suspect, shifted):
        overlay = PhysicalCalibrator().fit(rows, sku, profile, cusum_state=drift.state)
        assert not overlay.accepted and not overlay.tier_b_params
        assert drift.status in overlay.rejection_reasons
    fused = [replace(row, kernel_class="fused_epilogue_elemwise") for row in rows]
    overlay = PhysicalCalibrator().fit(fused, sku, profile)
    assert overlay.tier_b_map()["bw_stream_read_gbs"] == profile.dram_read_gbs


def test_equal_geometry_and_missing_digest_do_not_replace_prior(tmp_path):
    profile = resolve_profile("tpu_v6e_1")
    rows = _samples("tpu_pallas", profile)
    path = tmp_path / "input.json"
    path.write_text(json.dumps([s.to_dict() for s in rows]))
    out = tmp_path / "out.json"
    args = ("calibrate", "--from-counters", path, "--out", out)
    data = _cli(*args)
    original = out.read_bytes()
    for option in (("--target", "tpu_v6e_4"), ("--driver-major", 3)):
        assert "SkuFingerprintMismatch" in _cli(*args, *option, status=1)["error"]
    for meta in ({"sku": replace(rows[0].sku, driver_major=7).to_dict()}, {"diagnostic_only": True}):
        path.write_text(json.dumps(dict(samples=[s.to_dict() for s in rows], **meta)))
        assert "error" in _cli(*args, status=1)
    del data["payload_sha256"]
    path.write_text(json.dumps(data))
    assert "payload_sha256" in _cli("calibrate", "--from-receipts", path, "--out", out, status=1)["error"]
    assert out.read_bytes() == original


def test_live_driver_and_cross_device_timing():
    import pytest

    profile = resolve_profile("h100_80gb_sm90")
    live = replace(profile, key=replace(profile.key, backend="cuda_cute", driver="CUDA-12080"))
    sku = SkuFingerprint.from_target_profile(live)
    assert sku.driver_major == 12
    with pytest.raises(ValueError, match="driver major"):
        replace(sku, driver_major=13).verify_profile(live)
    ids = dict(sku=sku, kernel_class="dense_stream", group_id="g", candidate_id="c")
    with pytest.raises(ValueError, match="SKU"):
        tpu.tpu_compiled_sample(**ids, duration_us=10)
    with pytest.raises(ValueError, match="SKU"):
        metal.stage_timestamp_to_counter_sample(**ids, start_ticks=0, end_ticks=10, tick_freq_hz=1e6)
    planes = [dict(name=f"/device:TPU:{core}", lines=[dict(timestamp_ns=10**18 + core * 2000,
                   events=[dict(name="dot", offset_ps=0, duration_ps=1_000_000)])]) for core in (0, 1)]
    assert [r.start_us for r in tpu.parse_xprof_trace({"planes": planes})] == [0., 2.]


def test_calibration_scope_and_stale_cost_guards():
    import pytest

    profile = resolve_profile("m5_max_40c")
    rows = _samples("metal4", profile)
    overlay = PhysicalCalibrator().fit(rows, rows[0].sku, profile)
    cost = load_fusion_cost_profile(profile, physical=overlay)
    with pytest.raises(ValueError, match="combine"):
        load_fusion_cost_profile(cost, overlay={"dram_read_gbs": 1.})
    with pytest.raises(ValueError, match="SKU"):
        load_fusion_cost_profile_from_table(profile.to_dict(), sku="m5_ultra_80c", physical=overlay)
    spec = build_model_spec("training_moe")
    cfg = TrainingConfig(seq_len=32)
    train_sim._costs.cache_clear()
    train_sim._plan.cache_clear()
    base = simulate_training(spec, profile, cfg)
    with train_sim._search_calibration(profile, None, overlay.payload_sha256):
        assert simulate_training(spec, profile, cfg) == base
    assert train_sim._costs.cache_info().currsize == train_sim._plan.cache_info().currsize == 1
    slow = replace(overlay, tier_b_params=dict(overlay.tier_b_params, tau_launch_us=1.5))
    assert simulate_training(spec, profile, cfg, physical_overlay=slow).step_ms > (
        simulate_training(spec, profile, cfg, physical_overlay=overlay).step_ms)

    def report(us, partials):
        row = KernelCounterRecord("proj", "proj", "in_situ_whole_graph", us, partials_bytes=partials)
        return ResidualCalibrator(profile).attribute([row], total_obs_us=us)

    before, after = report(100, 64 << 20), report(90, 0)
    args = (before, after, diagnose_rewrites(before, profile)[0], profile)
    with pytest.raises(ValueError, match="different physical overlays"):
        verify_and_accept_rewrite(*args, parity_ok=True, before_overlay=overlay, after_overlay=slow)
    result = verify_and_accept_rewrite(*args, parity_ok=True, physical_overlay=overlay)
    assert not result.accepted and "perturbation_missing" in result.rejection_reasons


def test_native_width_bindings():
    # Use actual ctypes callbacks for values above the 32-bit boundary.
    large = 2**44 + 123

    def store_value(out, value):
        out[0] = value
        return 0

    alloc = ct.CFUNCTYPE(ct.c_int, ct.POINTER(ct.c_uint64), ct.c_size_t)(store_value)
    size = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.POINTER(ct.c_size_t))(
        lambda handle, out: store_value(out, handle))
    mask = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.POINTER(ct.c_uint64))(
        lambda handle, out: store_value(out, handle))
    lib = SimpleNamespace(cuMemAlloc_v2=alloc, nvrtcGetCUBINSize=size,
                          nvmlDeviceGetCurrentClocksThrottleReasons=mask)
    with patch.object(ct, "CDLL", return_value=lib):
        for api in (driver._CUDA, driver._NVRTC, driver._NVML):
            driver._library("device", api)
    ptr, nbytes, reasons = ct.c_uint64(), ct.c_size_t(), ct.c_uint64()
    assert alloc(ct.byref(ptr), large) == size(large, ct.byref(nbytes)) == mask(large, ct.byref(reasons)) == 0
    assert ptr.value == nbytes.value == reasons.value == large
