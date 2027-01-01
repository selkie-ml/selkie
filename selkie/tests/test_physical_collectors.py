"""Offline checks for physical timings, profiler provenance and driver resource ownership."""

from contextlib import nullcontext
import ctypes as ct
from dataclasses import replace
import inspect
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import selkie
from selkie.backends.cuda_cute import counter_capture as cuda, counter_driver as driver
from selkie.backends.metal4 import counter_capture as metal
from selkie.backends.tpu_pallas import counter_capture as tpu
from selkie.counters import validate_counter_batch
from selkie.target import CounterSample, SkuFingerprint


CUDA = SkuFingerprint("nvidia", "sm_89", "l4", 58, 48 << 20, 12)
METAL = SkuFingerprint("apple", "apple10", "m5", 10, 0, 1)
TPU = SkuFingerprint("google", "v5e", "v5e", 1, 0, 0)
IDS = dict(kernel_class="dense", group_id="shape", candidate_id="tile")
COLD = "cold_flushed_micro"
HOT = "hot_isolated_invalid"
CSV = "Kernel Name,gpu_us,launch__occupancy_limit_warps\nk,10,48\n"


def diagnostic(sample):
    assert sample.tier == "tier1_diagnostic" and sample.diagnostic_only
    check = validate_counter_batch([sample])
    assert not check.accepted
    assert {"TIER1_NOT_ALLOWED", "DIAGNOSTIC_ONLY"} <= set(check.rejection_reasons)
    assert CounterSample.from_dict(sample.to_dict()) == sample


@pytest.mark.parametrize("aliases", [False, True])
def test_ncu_counters_rates_and_raw_evidence(aliases):
    metrics = {
        "registers_per_thread" if aliases else "launch__registers_per_thread": 64,
        "smem_bank_conflict_pct": 13, "smem_bank_conflict_count": 90,
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum": 50,
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum": 40,
        "dram__bytes_read.sum": 8000000, "dram__bytes_write.sum": 2000000,
        "sm__cycles_elapsed.avg": 9000.25, "vendor_flag": True, "vendor_type": "tile",
        "other__raw": 2**55 + 1, "launch__occupancy_limit_warps": 48,
    }
    for i, kind in enumerate(("mio_throttle", "wait", "barrier", "short_scoreboard")):
        key = f"stall_{kind}_pct" if aliases else f"smsp__warp_issue_stalled_{kind}_per_warp_active.pct"
        metrics[key] = 10 + i
    row, = cuda.parse_ncu_json(dict(name="k", gpu_us=10, metrics=metrics, device_id=1))
    assert row.registers_per_thread == 64 and row.smem_bank_conflict_pct == 13
    assert (row.stall_mio_throttle_pct, row.stall_wait_pct, row.stall_barrier_pct,
            row.stall_short_scoreboard_pct) == (10, 11, 12, 13)
    assert (row.dram_read_gbs, row.dram_write_gbs, row.cycles) == (800, 200, 9000)
    assert row.target_occupancy_pct is None
    assert dict(row.extra_vendor_metrics) == dict(metrics, device_id=1)
    assert not row.per_iter_flush and row.flush_bytes == 0 and row.perturbation_pct is None
    diagnostic(cuda.cuda_record_to_counter_sample(row, sku=CUDA, **IDS,
                                                  tier="tier0_calibration", diagnostic_only=False))


def test_ncu_csv_counts_and_explicit_rate_precedence():
    row, = cuda.parse_ncu_csv(CSV)
    assert row.target_occupancy_pct is None and row.perturbation_pct is None
    assert dict(row.extra_vendor_metrics)["launch__occupancy_limit_warps"] == 48
    diagnostic(cuda.cuda_record_to_counter_sample(row, sku=CUDA, **IDS))
    row, = cuda.parse_ncu_csv("""ID,Kernel Name,Metric Name,Metric Unit,Metric Value
1,k,gpu__time_duration.sum,ns,2000
1,k,dram__bytes_read.sum,byte,"10,000"
1,k,dram__bytes_write.sum,byte,4000
1,k,dram__bytes_read.sum.per_second,GB/s,12
1,k,cycles,,600
1,k,sm__cycles_elapsed.avg,,500
""")
    assert (row.dram_read_gbs, row.dram_write_gbs, row.cycles) == (12, 2, 600)
    assert dict(row.extra_vendor_metrics)["dram__bytes_read.sum"] == 10000


def test_raw_ncu_categorical_metrics_survive_canonical_loader(tmp_path):
    raw = {"tag": "dense", "cooperative": False, "smem_bank_conflict_count": 23}
    row, = cuda.parse_ncu_json(dict(name="k", gpu_us=1, extra_vendor_metrics=list(raw.items())))
    path = tmp_path / "capture.json"
    path.write_text(json.dumps(row.to_dict()))
    restored, = selkie.load_counter_trace(path)
    assert dict(restored.extra_vendor_metrics) == raw
    diagnostic(cuda.cuda_record_to_counter_sample(restored, sku=CUDA, **IDS))


def test_cupti_loader_forwards_explicit_cache_control(tmp_path):
    profile = selkie.resolve_profile("h100_sm90")
    path = tmp_path / "capture.json"
    path.write_text(json.dumps(dict(activities=[dict(name="k", gpu_us=5, capture_mode=COLD)])))
    row, = selkie.load_counter_trace(path, hw_or_profile=profile, cache_control_all=True)
    assert row.per_iter_flush and row.flush_bytes == 2 * profile.knowledge.memory.outer_cache().full_hit_bytes
    unproven, = selkie.load_counter_trace(path, hw_or_profile=profile, perturbation_pct=0.)
    assert unproven.capture_mode == HOT
    diagnostic(cuda.cuda_record_to_counter_sample(unproven, sku=CUDA, **IDS, tier="tier0_calibration"))


@pytest.mark.parametrize("parent,child,expected", [(None, None, None), (None, 3, 3), (-4, None, -4), (2, -5, -5)])
def test_nullable_perturbation_evidence(parent, child, expected):
    entry = dict(name="k", gpu_us=5, perturbation_pct=child)
    ncu, = cuda.parse_ncu_json(dict(kernels=[entry], perturbation_pct=parent))
    xprof, = tpu.parse_xprof_trace(dict(ops=[entry], perturbation_pct=parent))
    assert ncu.perturbation_pct == xprof.perturbation_pct == expected


@pytest.mark.parametrize("where", ["params", "row", "container", "profile"])
def test_cupti_requires_explicit_cold_evidence(where):
    profile = selkie.resolve_profile("h100_sm90")
    size = 2 * profile.knowledge.memory.outer_cache().full_hit_bytes
    row = dict(name="k", gpu_us=5, launch_limiter_pct=9, mmu_limiter_pct=10)
    payload = dict(activities=[row])
    kwargs = dict(capture_mode=COLD, hw_or_profile=profile)
    for incomplete in ({}, {"flush_bytes": size}, {"per_iter_flush": True}):
        invalid, = cuda.parse_cupti_records(payload, **kwargs, **incomplete)
        assert invalid.capture_mode == HOT and not invalid.per_iter_flush and invalid.flush_bytes == 0
    if where == "profile":
        kwargs["cache_control_all"] = True
    else:
        target = {"params": kwargs, "row": row, "container": payload}[where]
        target.update(per_iter_flush=True, flush_bytes=size)
    valid, = cuda.parse_cupti_records(payload, **kwargs, perturbation_pct=0.)
    assert valid.capture_mode == COLD and valid.per_iter_flush and valid.flush_bytes == size
    assert valid.launch_limiter_pct is valid.mmu_limiter_pct is None
    sample = cuda.cuda_record_to_counter_sample(valid, sku=CUDA, **IDS, tier="tier0_calibration")
    assert not sample.diagnostic_only and validate_counter_batch([sample]).accepted


def test_ncu_diagnostic_no_mig_subprocess_or_permission_retry():
    run = Mock(return_value=subprocess.CompletedProcess([], 1, "", "ERR_NVGPUCTRPERM"))
    for kwargs in (dict(sku=replace(CUDA, norm_device_name="l4 mig")),
                   dict(sku=CUDA, mig_parent_telemetry=True)):
        rows, report = driver.collect_ncu_diagnostic(["app"], **kwargs, run_fn=run)
        assert not rows and report["status"] == "skipped_mig"
    run.assert_not_called()
    rows, report = driver.collect_ncu_diagnostic(["app"], sku=CUDA, run_fn=run, timeout_s=3)
    assert not rows and report["status"] == "unavailable_perm"
    assert run.call_count == 1 and run.call_args.kwargs["timeout"] == 3
    run.return_value = subprocess.CompletedProcess([], 0, CSV, "")
    (sample,), report = driver.collect_ncu_diagnostic(["app"], sku=CUDA, run_fn=run, metrics=["cycles"])
    assert run.call_args.args[0][:2] == ["ncu", "--csv"]
    assert report["status"] == "ok" and sample.perturbation_pct is None
    assert sample.record["per_iter_flush"] is False
    diagnostic(sample)
    run.side_effect = subprocess.TimeoutExpired("app", 1)
    assert driver.collect_ncu_diagnostic(["app"], sku=CUDA, run_fn=run)[1]["status"] == "timeout"


def test_device_timers_are_diagnostic_even_with_negative_perturbation():
    sample = driver.device_timer_sample(sku=CUDA, **IDS, baseline_us=[49, 50, 200],
                                        instrumented_us=[48, 49, 100], cta_trace=[1, 2])
    assert sample.perturbation_pct == -2.0 and sample.duration_us == 49
    assert sample.static_attrs["cta_trace"] == (1, 2)
    diagnostic(sample)
    with pytest.raises(ValueError):
        driver.device_timer_sample(sku=CUDA, **IDS, baseline_us=[0], instrumented_us=[10])
    with pytest.raises(ValueError, match="at least 2"):
        driver.CudaTier0Collector().measure_anchor(lambda: None, warmup_launches=1)


def _set(out, value):
    out._obj.value = value
    return 0


def test_driver_identity_nvml_matches_pci_and_shuts_down(monkeypatch):
    attrs = {75: 10, 76: 3, 16: 36, 38: 4096, 81: 8192, 1: 1024, 82: 65536, 10: 32}
    bus = b"0000:43:00.0"
    cu = SimpleNamespace(
        cuInit=lambda flags: 0, cuDeviceGetCount=lambda out: _set(out, 2),
        cuDeviceGet=lambda out, ordinal: _set(out, ordinal),
        cuDeviceGetName=lambda out, size, dev: setattr(out, "value", b" NVIDIA  B300 "),
        cuDeviceGetPCIBusId=lambda out, size, dev: setattr(out, "value", bus),
        cuDriverGetVersion=lambda out: _set(out, 13020),
        cuDeviceGetAttribute=lambda out, index, dev: _set(out, attrs[index]),
    )
    nvml = SimpleNamespace(
        nvmlInit_v2=lambda: 0, nvmlShutdown=Mock(return_value=0),
        nvmlDeviceGetHandleByPciBusId_v2=Mock(side_effect=lambda pci, out: _set(out, 4)),
        nvmlDeviceGetClockInfo=lambda dev, kind, out: _set(out, 1100 + kind),
        nvmlDeviceGetMigMode=lambda dev, out, pending: _set(out, 1),
        nvmlDeviceGetCurrentClocksThrottleReasons=lambda dev, out: _set(out, 1 << 40),
    )
    monkeypatch.setattr(ct, "CDLL", {"libcuda.so.1": cu, "libnvidia-ml.so.1": nvml}.__getitem__)
    assert driver.cuda_driver_available()
    identity = driver.query_device_identity(1)
    assert identity["sku"] == SkuFingerprint("nvidia", "sm_103a", "nvidia b300 mig", 36, 4096, 13)
    assert identity["mig_parent_telemetry"] and identity["mig"] and identity["device"] == 1
    assert nvml.nvmlDeviceGetHandleByPciBusId_v2.call_args.args[0] == bus
    telemetry = driver.sample_nvml_telemetry(bus.decode())
    assert telemetry["sm_clock_mhz"] == 1101 and telemetry["throttle_reasons"] == 1 << 40
    assert telemetry["temp_c"] is None
    nvml.nvmlDeviceGetHandleByPciBusId_v2.side_effect = lambda *args: 1
    assert all(v is None for v in driver.sample_nvml_telemetry(bus).values())
    assert nvml.nvmlShutdown.call_count == 3
    cu.cuInit = lambda flags: 1
    assert not driver.cuda_driver_available()
    cu.cuInit = lambda flags: 0
    cu.cuDeviceGetCount = lambda out: _set(out, 0)
    assert not driver.cuda_driver_available()
    monkeypatch.setattr(ct, "CDLL", Mock(side_effect=OSError))
    assert not driver.cuda_driver_available()
    assert all(v is None for v in driver.sample_nvml_telemetry(bus).values())


@pytest.mark.parametrize("failure", [False, True])
def test_nvrtc_fallback_and_destroy(monkeypatch, failure):
    rtc = SimpleNamespace(
        nvrtcVersion=lambda major, minor: _set(major, 12) or _set(minor, 8),
        nvrtcCreateProgram=lambda out, *args: _set(out, 99),
        nvrtcCompileProgram=Mock(return_value=int(failure)), nvrtcDestroyProgram=Mock(return_value=0),
        nvrtcGetProgramLogSize=lambda p, size: _set(size, 10),
        nvrtcGetProgramLog=lambda p, buf: setattr(buf, "value", b"bad input"),
        nvrtcGetCUBINSize=lambda p, size: _set(size, 3),
        nvrtcGetCUBIN=lambda p, buf: setattr(buf, "raw", b"x\x00y"),
    )
    load = Mock(side_effect=[OSError, rtc])
    monkeypatch.setattr(ct, "CDLL", load)
    if failure:
        with pytest.raises(RuntimeError, match="bad input"):
            driver.compile_cubin_nvrtc("invalid", "sm_89")
    else:
        assert driver.compile_cubin_nvrtc("source", "sm_89") == (b"x\x00y", "12.8")
    assert [call.args[0] for call in load.call_args_list] == ["libnvrtc.so.13", "libnvrtc.so.12"]
    assert list(rtc.nvrtcCompileProgram.call_args.args[2]) == [b"--gpu-architecture=sm_89"]
    rtc.nvrtcDestroyProgram.assert_called_once()


@pytest.mark.parametrize("fail_enter", [False, True])
def test_event_timing_and_lifo_context_cleanup(monkeypatch, fail_enter):
    log = []
    events = iter([4, 5])
    times = iter([.099, .100, .101, .100])
    address = 2**40
    identity = dict(sku=CUDA, device=1, pci_bus_id="pci", mig_parent_telemetry=False)
    monkeypatch.setattr(driver, "query_device_identity", lambda ordinal: identity)
    monkeypatch.setattr(driver, "sample_nvml_telemetry", lambda bus: {"power_mw": 9000})

    def event(out, flags):
        value = next(events)
        return 1 if fail_enter and value == 5 else _set(out, value)

    cu = SimpleNamespace(
        cuCtxGetCurrent=lambda out: _set(out, 8), cuCtxSetCurrent=lambda ctx: log.append(ctx.value),
        cuDevicePrimaryCtxRetain=lambda out, dev: _set(out, 2),
        cuDevicePrimaryCtxRelease_v2=lambda dev: log.append("release"),
        cuStreamCreate=lambda out, flags: _set(out, 3),
        cuStreamDestroy_v2=lambda stream: log.append(stream.value), cuStreamSynchronize=lambda stream: 0,
        cuEventCreate=event, cuEventDestroy_v2=lambda e: log.append(e.value),
        cuEventElapsedTime=lambda out, start, end: _set(out, next(times)),
        cuEventRecord=Mock(return_value=0), cuEventSynchronize=Mock(return_value=0),
        cuModuleLoadData=lambda out, data: _set(out, 6), cuModuleUnload=lambda mod: log.append(mod.value),
        cuModuleGetFunction=lambda out, mod, sym: _set(out, 7),
        cuFuncGetAttribute=lambda out, field, fn: _set(out, 10 + field),
        cuOccupancyMaxActiveBlocksPerMultiprocessor=lambda out, fn, threads, mem: _set(out, 2),
        cuMemAlloc_v2=lambda out, size: _set(out, address), cuMemFree_v2=lambda ptr: log.append(ptr.value),
        cuMemcpyHtoD_v2=Mock(return_value=0), cuMemsetD8Async=Mock(return_value=0),
        cuMemcpyDtoH_v2=lambda out, ptr, size: setattr(out, "raw", b"data"),
        cuLaunchKernel=Mock(return_value=0),
    )
    monkeypatch.setattr(ct, "CDLL", lambda name: cu)
    collector = driver.CudaTier0Collector()
    if fail_enter:
        with pytest.raises(RuntimeError), collector:
            pytest.fail("second event should fail")
        assert log == [2, 4, 3, 8, "release"]
        return
    with collector as gpu:
        module = gpu.load_module_data(b"image")
        resources = gpu.query_kernel_resources(module, "k", (2, 4, 1))
        assert resources["regs"] == 14 and resources["block_threads"] == 8
        gpu.free(gpu.alloc(4))
        ptr = gpu.alloc(4)
        gpu.memset_d8_async(ptr, 1, 4)
        gpu.memcpy_htod(ptr, b"data")
        assert gpu.memcpy_dtoh(ptr, 4) == b"data"
        timing = gpu.launch_and_time(resources["fn"], 1, 8, [ptr, ct.c_int(4)], repeats=3)
        assert cu.cuLaunchKernel.call_count == 4
        assert timing["median_us"] == pytest.approx(100)
        assert timing["iqr_over_median"] == pytest.approx(.01, abs=1e-7)
        assert timing["p95_over_median"] == pytest.approx(1.009)
        anchor = Mock()
        assert gpu.measure_anchor(anchor, repeats=1)["iqr_over_median"] == 0
        assert anchor.call_count == 3 and cu.cuEventRecord.call_count == 8
        sample = gpu.build_tier0_sample(**IDS, timing=timing, resources=resources, parity_ok=True)
        assert validate_counter_batch([sample], expected_sku=CUDA).accepted
        assert sample.static_attrs["occupancy_blocks_per_sm"] == 2
        assert sample.static_attrs["nvml"]["power_mw"] == 9000
        assert sample.static_attrs["mig_parent_telemetry"] is False
    collector.close()
    assert log == [2, address, address, 6, 5, 4, 3, 8, "release"]


XML = """<node>
<row><start>0</start><duration>1000</duration><name>GPU Bandwidth</name><value>0</value></row>
<row><start>1000</start><duration>2000</duration><name>GPU Bandwidth</name><value>250</value></row>
<row><start>2000</start><duration>2000</duration><name>GPU Bandwidth</name><value>300</value></row>
<row><start>4000</start><duration>3000</duration><name>GPU Bandwidth</name><value>0</value></row>
<row><start>7000</start><duration>1000</duration><name>GPU Bandwidth</name><value>200</value></row>
<row><start>8000</start><duration>2000</duration><name>GPU Bandwidth</name><value>0</value></row>
</node>"""


@pytest.mark.parametrize("perturbation", [None, 2.55, 10.31])
def test_profile13_active_window_and_perturbation(tmp_path, perturbation):
    trace = metal.parse_xctrace_gpu_counters_xml(XML)
    assert trace["active_span_ns"] == trace["active_window_ns"] == 4000
    assert trace["whole_graph_span_ns"] == 10000 and trace["duration_scope"] == "active_window"
    assert (trace["start_ns"], trace["end_ns"]) == (1000, 8000)
    unfiltered = metal.parse_xctrace_gpu_counters_xml(XML.replace("GPU Bandwidth", "Other"))
    assert unfiltered["duration_scope"] == "whole_graph" and unfiltered["active_span_ns"] == 10000
    record = metal.normalize_xctrace_summary({}, op_name="k", kernel_family="k", gpu_us=1)
    assert record.perturbation_pct is None
    sample = metal.profile13_to_counter_sample(trace, sku=METAL, perturbation_pct=perturbation)
    diagnostic(sample)
    assert sample.duration_us == 4 and sample.static_attrs["active_window_ns"] == 4000
    assert sample.perturbation_pct == sample.record["perturbation_pct"] == perturbation
    path = tmp_path / "trace.xml"
    path.write_text(XML)
    loaded, = selkie.load_counter_trace(path)
    assert loaded.gpu_us == 4 and loaded.granularity != "whole_graph" and loaded.perturbation_pct is None


def test_dispatch_raw_totals_and_worst_perturbation_survive_rescaling():
    windows = [dict(total_ops=2, cb_gpu_ms=cb,
                    ops=[dict(index=i, op_id=f"op{i}", kernel_id="proj", gpu_us=510)])
               for i in range(2) for cb in (1.0, 1.004, 1.06)]
    report = metal.aggregate_dispatch_windows(windows, baseline_uninst_us=1000)
    assert report["rescaled"] and report["rescale_factor"] == pytest.approx(1000 / 1020)
    raw, = report["raw_records"]
    scaled, = report["records"]
    assert (raw.gpu_us, raw.perturbation_pct) == pytest.approx((1020, 6))
    assert (scaled.gpu_us, scaled.perturbation_pct) == pytest.approx((1000, .4))
    sample, = metal.dispatch_windows_to_counter_samples(report, sku=METAL, **IDS)
    assert sample.duration_us == 1020 and sample.perturbation_pct == report["raw_max_perturbation_pct"]
    adjusted, = metal.dispatch_windows_to_counter_samples(report, sku=METAL, use_raw=False, **IDS)
    assert adjusted.duration_us == pytest.approx(1000)
    diagnostic(adjusted)


def test_stage_timestamp_pipeline_and_tick_conversion():
    start = 2**60
    sample = metal.stage_timestamp_to_counter_sample(
        sku=METAL, **IDS, start_ticks=start, end_ticks=start + 240, tick_freq_hz=24e6,
        pipeline_attrs={"threadExecutionWidth": 32, "maxTotalThreadsPerThreadgroup": "1024",
                        "static_threadgroup_memory_length": 1024, "dynamicThreadgroupMemoryLength": 512},
        raw_us=(10, 10), perturbation_pct=.1, anchor_drift_pct=.2, parity_ok=True)
    assert sample.duration_us == 10 and sample.raw_us == (10, 10)
    assert sample.static_attrs == dict(thread_execution_width=32, max_total_threads_per_threadgroup=1024,
                                       static_threadgroup_memory_length=1024,
                                       dynamic_threadgroup_memory_length=512)
    assert validate_counter_batch([sample], expected_sku=METAL).accepted
    diagnostic(metal.stage_timestamp_to_counter_sample(
        sku=METAL, **IDS, start_ticks=1, end_ticks=2, tick_freq_hz=1e6, diagnostic_only=True))


@pytest.mark.parametrize("start,end,freq", [
    (0, 1, 1), (1, 1, 1), (1, 0, 1), (1, 2, 0), (1, 2, float("inf")), (1, 2, float("nan"))])
def test_stage_timestamp_invalid(start, end, freq):
    with pytest.raises(ValueError):
        metal.stage_timestamp_to_counter_sample(sku=METAL, **IDS, start_ticks=start, end_ticks=end,
                                                tick_freq_hz=freq)


def _plane(core=0):
    origin = 2**60 + 1

    def event(name, us, duration):
        return dict(name=name, offset_ps=str(origin + us * 10**6), duration_ps=duration * 10**6)

    leaves = [event("dot", 1, 3), event("copy", 4, 1), event("dot", 7, 3), event("copy", 10, 1)]
    wrappers = [event("selkie_profile_2_iters", 0, 12), event("jit_dot", 1, 4),
                event("unnamed_module", 7, 4), event("jit_copy", 10, 1)]
    return dict(name=f"/device:TPU:{core}", lines=[dict(events=wrappers), dict(events=leaves),
                                                    dict(events=leaves)])


def test_xprof_offsets_nested_wrappers_duplicate_lines_and_distinct_iterations():
    plane = _plane()
    rows = tpu.parse_xprof_trace(plane)
    assert [(r.op_name, r.start_us, r.end_us) for r in rows] == [
        ("dot", 1, 4), ("copy", 4, 5), ("dot", 7, 10), ("copy", 10, 11)]
    assert tpu.xprof_non_overlapping_us(rows) == 8
    assert len(tpu.parse_xprof_trace(plane, deduplicate_overlaps=False)) == 12
    both = tpu.parse_xprof_trace({"planes": [plane, _plane(1)]})
    assert len(both) == 8 and tpu.xprof_non_overlapping_us(both) == 16
    unpositioned = [dict(name=r.op_name, duration_us=r.gpu_us) for r in both]
    unpositioned.append(dict(name="jit_dot", duration_us=100))
    assert tpu.deduplicate_xprof_events(unpositioned) == unpositioned
    assert len(tpu.parse_xprof_trace(unpositioned)) == len(unpositioned)


def test_xprof_line_timestamps_and_partial_overlap_union():
    events = [dict(name="dot", offsetPs=0, durationPs=3_000_000)]
    plane = dict(name="/device:TPU:0", lines=[
        dict(timestamp_ns=10**18 + delta, events=events) for delta in (0, 1000, 1000, 6000)])
    rows = tpu.parse_xprof_trace(plane)
    assert [r.start_us for r in rows] == [0, 1, 6]
    assert tpu.xprof_non_overlapping_us(rows) == 7
    for field in (dict(offset_ps=2500000), dict(start_us=2.5), dict(start_ns=2500)):
        row = tpu.normalize_xprof_op(dict(name="dot", duration_us=2, **field))
        assert (row.start_us, row.end_us) == (2.5, 4.5)
        assert row.perturbation_pct is None


def test_tpu_analyses_and_tier_separation():
    analyses = dict(memory_analysis={"temp_size_in_bytes": 4096}, cost_analysis={"flops": 1024})
    rows = tpu.parse_xprof_trace(_plane(2), perturbation_pct=3.5)
    first, *rest = tpu.xprof_to_counter_samples(rows, sku=TPU, **analyses)
    diagnostic(first)
    assert first.candidate_id == "dot" and first.perturbation_pct == 3.5 and len(rest) == 3
    assert first.static_attrs == dict(tpu_core_id=2, start_us=1., end_us=4., **analyses)
    compiled = tpu.tpu_compiled_sample(sku=TPU, **IDS, duration_us=2, raw_us=[2, 2, 2],
                                       anchor_drift_pct=.2, parity_ok=True, **analyses)
    assert compiled.static_attrs == analyses and compiled.perturbation_pct == 0
    assert validate_counter_batch([compiled], expected_sku=TPU).accepted


@pytest.mark.skipif(not Path("/dev/shm").is_dir(), reason="live trace requires shared memory")
def test_xprof_live_defaults_rotation_and_plane_union(monkeypatch):
    assert inspect.signature(tpu.capture_live_xprof_trace).parameters["capture_mode"].default == "in_situ_whole_graph"
    calls = []

    def start_trace(directory):
        (Path(directory) / "fake.xplane.pb").write_bytes(b"fixture")

    profiler = SimpleNamespace(start_trace=start_trace, stop_trace=lambda: calls.append("stop"),
                               TraceAnnotation=lambda name: nullcontext())
    monkeypatch.setitem(sys.modules, "jax", SimpleNamespace(profiler=profiler, block_until_ready=lambda x: x))
    monkeypatch.setattr(tpu, "decode_xspace_pb", lambda data: dict(planes=[_plane()], errors=[]))
    report = tpu.capture_live_xprof_trace(lambda: calls.append("run"), profile_iters=2,
                                          buffer_rotation_fn=lambda: calls.append("rotate"),
                                          perturbation_pct=4.)
    assert calls == ["run", "rotate", "run", "rotate", "run", "stop"]
    assert report["buffer_rotated"] and report["trace_dir_wiped"]
    assert report["diagnostic_only"] and report["tier"] == "tier1_diagnostic"
    assert report["non_overlapping_us"] == {"/device:TPU:0": 8}
    assert len(report["records"]) == 4
    for row in report["records"]:
        assert row.capture_mode == "in_situ_whole_graph" and row.perturbation_pct == 4.
