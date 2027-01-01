"""Offline M5 counter fixtures, with one live unprivileged Darwin smoke test."""
import json
import math
from contextlib import ExitStack
from pathlib import Path
import stat
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from selkie.backends.apple_ane import build_ext, emit_linear_chain, gpu_bridge
from selkie.backends.apple_ane.counter_capture import normalize_ane_record, summarize_ane_stats
from selkie.backends.apple_ane.gpu_bridge import compile_and_arm_mil
from selkie.backends.cpu_sme import CpuSmeRunner, load_cpu_sme_ext
from selkie.backends.cpu_sme import counter_capture as cpu
from selkie.counters import KernelCounterRecord


TOC = """<trace-toc><run number="1"><info><target>
  <device><cpu core-count="36"><core-type name="Super" count="12"/>
    <core-type name="Performance" count="24"/></cpu></device>
  <process name="python3" pid="83999" path="/usr/bin/python3"/>
</target></info></run></trace-toc>"""

# The process definition is on a discarded row. The two precise rows have
# different durations and the last one refers to the earlier value array.
METRICS = """<trace-query-result><node>
  <row><start-time id="1" fmt="00:00.570.000">570000000</start-time>
    <duration id="2" fmt="10.00 ms">10000000</duration>
    <process id="3" fmt="python3 (83999)"><pid id="4" fmt="83999">83999</pid></process>
    <uint64-array id="6" fmt="0x8d9 0xaa6 0xcf3 0x688">2265 2726 3315 1672</uint64-array>
    <boolean id="7" fmt="No">0</boolean></row>
  <row><start-time>580000000</start-time><duration ref="2"/>
    <process><pid>37</pid></process><uint64-array>9 9 9 9</uint64-array>
    <boolean id="8" fmt="Yes">1</boolean></row>
  <row><start-time>590000000</start-time><duration>30000000</duration>
    <process ref="3"/><uint64-array>1 2 3 4</uint64-array><boolean ref="8"/></row>
  <row><start-time>620000000</start-time><duration ref="2"/>
    <process><pid ref="4"/></process><uint64-array ref="6"/><boolean ref="8"/></row>
</node></trace-query-result>"""

REMARKS = """<trace-query-result><node>
  <row><start-time>100</start-time><duration id="2">10</duration><boolean>1</boolean>
    <core id="3" fmt="CPU 19 (P Core)">19</core>
    <recount-remark-name id="4" fmt="High Discarded"><string>High Discarded</string>
      <next-counting-mode id="5" fmt="Discarded Sampling">
        <string>Discarded Sampling</string><string>discarded_sampling</string>
        <string>bottleneck</string></next-counting-mode></recount-remark-name>
    <event-concept id="6" fmt="Moderate">Moderate</event-concept>
    <string id="7">Inspect branches</string><next-counting-mode ref="5"/><string/>
  </row>
  <row><start-time>110</start-time><duration ref="2"/><boolean>0</boolean>
    <core ref="3"/><recount-remark-name ref="4"/><event-concept ref="6"/>
    <string ref="7"/><next-counting-mode ref="5"/><string/></row>
</node></trace-query-result>"""


def _process_table(tag, first, second, unrelated):
    return f"""<trace-query-result><node>
      <row><start-time>0</start-time><duration id="2">10</duration>
        <process id="3"><pid>83999</pid></process><{tag}>{first}</{tag}></row>
      <row><start-time>10</start-time><duration>30</duration>
        <process ref="3"/><{tag}>{second}</{tag}></row>
      <row><start-time>40</start-time><duration ref="2"/>
        <process><pid>37</pid></process><{tag}>{unrelated}</{tag}></row>
    </node></trace-query-result>"""


CORES = _process_table("uint64-array", "2781582 2536709", "9999209 0", "1 99999999")
USAGE = _process_table("system-cpu-percent", "50.000000000", "150.0", "900")
TABLES = {"CounterMetricAggregatedForProcess": METRICS, "RemarksByCore": REMARKS,
          "CoreTypeByProcess": CORES, "ProcessCPUUsage": USAGE}


def _toc_with_tables(schemas):
    data = "".join(f'<table schema="{name}"/>' for name in schemas)
    return TOC.replace("</run>", f"<data>{data}</data></run>")


def test_worker_tiers():
    ext = load_cpu_sme_ext()
    info = ext.device_info()
    fast = info["profile58"]["fast_cap"]
    wide = info["profile58"]["wide_cap"]
    assert info["fast_tier_workers"] == fast
    assert info["wide_tier_workers"] == wide
    assert info["max_spin_workers"] == wide
    for size in (0, (2 << 20) - 1, 2 << 20, 8 << 20, 32 << 20):
        assert ext.worker_count(size, 0) == fast
        for requested in (1, 12, 13, 24, 32, wide, wide + 1):
            assert ext.worker_count(size, requested) == min(requested, wide)


@pytest.mark.parametrize("length", [1, 7, 8, 9, 31, 32, 33, 63, 64, 73])
def test_bf16_panel_guard_boundaries(length):
    guard = load_cpu_sme_ext()._bf16_requires_portable
    threshold = (127 - 56) << 7
    # Offset the panel by one halfword and place tiny values outside both ends.
    storage = np.ones(length + 2, dtype=np.uint16)
    panel = storage[1:-1].reshape(1, 1, 1, length)
    for bits in (0, 0x8000, threshold, 0x8000 | threshold, 0x7fff, 0xffff):
        panel.fill(bits)
        assert not guard(panel)
    panel.fill(0)
    for index in range(length):
        for bits in (1, 0x8001, threshold - 1, 0x8000 | (threshold - 1)):
            panel.flat[index] = bits
            assert guard(panel)
        panel.flat[index] = 0


@pytest.mark.parametrize("tiny_left", [True, False])
def test_large_bf16_guard_both_operands(tiny_left):
    # Two packed 512 KiB panels. The last element of either may be tiny.
    a = np.zeros((1, 4096, 32, 2), np.uint16)
    b = np.zeros_like(a)
    tiny, large = (a, b) if tiny_left else (b, a)
    tiny.flat[-1] = 1  # 2**-133
    large.flat[-1] = (127 + 126) << 7
    out = np.empty((32, 32), np.float32)
    load_cpu_sme_ext().gemm(0, a, b, out, 8192, 0)
    expected = np.zeros_like(out)
    expected[-1, -1] = 2.**-7
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)


def test_recording_options():
    assert cpu.COUNTING_MODES == (
        "bottlenecks", "sme_streaming", "l1d_miss_sampling", "delivery",
        "processing", "discarded_sampling", "discarded_indirect_sampling",
    )
    for mode in cpu.COUNTING_MODES:
        assert cpu.build_recording_options(mode) == {"CPU Counters": {
            "allEventsAndFormulas": [],
            "configurationType": {"guided": {}}, "countingLevel": "EL0",
            "pmiEventAliasOrMnemonic": "", "pmiThreshold": 1000000,
            "processBucketSize": 10, "sampleByTime": True,
            "selectedCountingMode": {"analysisMode": "bottleneck", "countingMode": mode},
            "useDebuggingInformation": False, "useHighFrequencyForGuidedMode": False,
            "useHighFrequencyForManualMode": False,
        }}
    options = cpu.build_recording_options("processing", high_frequency=True, process_bucket_ms=5)
    assert options["CPU Counters"]["processBucketSize"] == 5
    assert options["CPU Counters"]["useHighFrequencyForGuidedMode"]
    with pytest.raises(ValueError):
        cpu.build_recording_options("invalid")


def _trace():
    return cpu.parse_xctrace_xml(TOC, counter_metrics_xml=METRICS, remarks_xml=REMARKS,
                                 core_type_xml=CORES, cpu_usage_xml=USAGE,
                                 counting_mode="sme_streaming", target_pid=83999)


def test_process_attribution_and_document_wide_references():
    trace = _trace()
    assert trace["device_core_types"] == {"Super": 12, "Performance": 24}
    metrics = trace["counter_metrics"]
    assert metrics["row_count"] == 3 and metrics["is_precise_count"] == 2
    assert metrics["totals"] == [2266, 2728, 3318, 1676]
    assert metrics["weighted_averages"] == pytest.approx([567, 683, 831, 421])
    assert trace["remark_counts"] == {"High Discarded": 2}
    remark = dict(core=19, duration_ns=10, name="High Discarded", severity="Moderate",
                  synopsis="Inspect branches", suggested_next_mode="discarded_sampling")
    assert trace["remarks"] == [dict(remark, is_precise=True), dict(remark, is_precise=False)]
    cores = trace["core_type_ns"]
    assert (cores["super_ns"], cores["performance_ns"]) == (12780791, 2536709)
    assert cores["super_core_pct"] == pytest.approx(100 * 12780791 / 15317500)
    assert cores["perf_core_pct"] == pytest.approx(100 - cores["super_core_pct"])
    assert trace["cpu_usage"]["cpu_usage_pct"] == pytest.approx(125)
    assert trace["cpu_usage"]["max_cpu_usage_pct"] == pytest.approx(150)


def test_use_imprecise_rows_only_when_needed():
    xml = METRICS.replace('fmt="Yes">1', 'fmt="No">0')
    metrics = cpu.parse_xctrace_xml(TOC, counter_metrics_xml=xml, target_pid=83999)["counter_metrics"]
    assert metrics["is_precise_count"] == 0
    assert metrics["totals"] == [4531, 5454, 6633, 3348]
    assert metrics["weighted_averages"][0] == pytest.approx((2 * 2265 + 3) / 5)


def test_process_rusage_delta():
    before = dict(supported=True, cycles=100, instructions=200, wall_ns=10, cntvct_ns=20.,
                  cntfrq_hz=10**9, freq_ghz=1.)
    after = dict(before, cycles=350, instructions=700, wall_ns=112, cntvct_ns=120.)
    delta = cpu.rusage_delta(before, after)
    assert delta["supported"] and delta["d_cycles"] == 250 and delta["d_instructions"] == 500
    assert delta["ipc"] == pytest.approx(2)
    assert delta["d_cntvct_ns"] == pytest.approx(100) and delta["d_wall_ns"] == 102
    assert delta["freq_ghz"] == pytest.approx(1.)
    idle = cpu.rusage_delta(before, before)
    assert not idle["available"] and idle["ipc"] is None
    ticks = 2**56
    precise = cpu.rusage_delta(dict(before, cntvct=ticks), dict(after, cntvct=ticks + 7))
    assert precise["d_cntvct_ns"] == pytest.approx(7)
    failed = cpu.rusage_delta(dict(before, supported=False), after)
    assert not failed["supported"] and failed["d_wall_ns"] == 102
    assert failed["d_cycles"] is failed["d_instructions"] is failed["ipc"] is None
    runner = Mock()
    runner.rusage_snapshot.side_effect = [before, after]
    assert cpu.measure_with_rusage(lambda: 42, runner) == (42, delta)


@pytest.mark.skipif(sys.platform != "linux", reason="portable Linux counter fallback")
def test_linux_rusage():
    snapshot = load_cpu_sme_ext().rusage_snapshot()
    assert snapshot.pop("wall_ns") > 0
    assert snapshot == dict(supported=False, available=False, cycles=None, instructions=None,
                            energy_nj=None, cntvct=None, cntfrq_hz=None, cntvct_ns=None,
                            freq_ghz=None, source="fallback")
    result, delta = CpuSmeRunner().measure_rusage(lambda: sum(range(1000)))
    assert result == 499500 and not delta["supported"] and delta["d_wall_ns"] > 0
    assert delta["d_cycles"] is delta["d_instructions"] is delta["ipc"] is None


@pytest.mark.skipif(sys.platform != "darwin", reason="requires Darwin process counters")
def test_darwin_rusage_ipc():
    runner = CpuSmeRunner()
    snapshot = runner.rusage_snapshot()
    assert snapshot["source"] == "proc_pid_rusage_v6" and snapshot["cntfrq_hz"] > 0
    result, delta = runner.measure_rusage(lambda: sum(i * i for i in range(100_000)))
    assert result > 0 and delta["supported"] and delta["d_cntvct_ns"] > 0
    assert delta["d_cycles"] > 0 and delta["d_instructions"] > 0
    assert delta["ipc"] == pytest.approx(delta["d_instructions"] / delta["d_cycles"])


def _metrics(record, *, vendor="apple"):
    assert record.vendor == vendor and record.gpu_us > 0
    assert KernelCounterRecord.from_dict(record.to_dict()) == record
    pairs = record.extra_vendor_metrics
    assert pairs == tuple(sorted(pairs)) and len(pairs) == len(dict(pairs))
    assert all(isinstance(v, float) and math.isfinite(v) for _, v in pairs)
    return dict(pairs)


def test_normalize_cpu():
    rusage = dict(d_cycles=42, d_instructions=84, ipc=2., d_cntvct_ns=50, freq_ghz=1.)
    record = cpu.normalize_cpu_sme_record("gemm", wall_us=100, workers=12, xctrace=_trace(),
                                          rusage=rusage, extra_metrics={"peak": 4, "bad": math.nan})
    metrics = _metrics(record, vendor=cpu.cpu_vendor())
    assert record.granularity == "family" and record.gpu_us == 100
    assert metrics["cpu_sme.cycles"] == 42 and metrics["cpu_sme.instructions"] == 84
    assert metrics["cpu_sme.workers"] == 12 and metrics["cpu_sme.ipc"] == 2
    assert metrics["cpu_sme.cntvct_ns"] == 50 and metrics["cpu_sme.freq_ghz"] == 1
    assert metrics["cpu_sme.metric.sme_streaming.0"] == pytest.approx(567)
    assert metrics["cpu_sme.remark_count"] == 2 and metrics["cpu_sme.cpu_usage_pct"] == 125
    assert metrics["cpu_sme.super_core_pct"] + metrics["cpu_sme.perf_core_pct"] == pytest.approx(100)
    assert metrics["cpu_sme.peak"] == 4
    assert cpu.normalize_cpu_sme_record("gemm", wall_us=0).gpu_us == pytest.approx(1e-6)


@pytest.mark.parametrize("failure", [None, "record", "export", "missing", "timeout"])
def test_capture_permissions_and_cleanup(monkeypatch, failure):
    roots, tables, handles = [], [], []

    def run(args, **kwargs):
        if args[1] == "record":
            options = Path(args[args.index("--recording-options") + 1])
            roots.append(options.parent)
            assert stat.S_IMODE(options.stat().st_mode) == 0o600
            assert stat.S_IMODE(options.parent.stat().st_mode) == 0o700
            assert json.loads(options.read_text()) == cpu.build_recording_options("delivery")
            assert args[args.index("--launch"):] == ["--launch", "--", "/usr/bin/python3", "work.py"]
            assert args[args.index("--template") + 1] == "CPU Counters"
            trace = Path(args[args.index("--output") + 1])
            trace.mkdir()
            (trace / "data").write_bytes(b"trace")
            handles.append(files.enter_context((trace / "data").open("rb")))
            if failure == "missing":
                raise FileNotFoundError("xctrace")
            if failure == "timeout":
                raise subprocess.TimeoutExpired(args, 90)
            if "--target-stdout" in args:
                Path(args[args.index("--target-stdout") + 1]).write_text("workload output")
            xml = "recorded"
        elif "--toc" in args:
            xml = _toc_with_tables(TABLES)
        else:
            xpath = args[args.index("--xpath") + 1]
            table, = [name for name in TABLES if name in xpath]
            tables.append(table)
            xml = TABLES[table]
        return subprocess.CompletedProcess(args, int(failure == args[1]), xml, "diagnostics")

    monkeypatch.setattr(subprocess, "run", run)

    def capture():
        return cpu.capture_xctrace_cpu_counters(["/usr/bin/python3", "work.py"], counting_mode="delivery")

    with ExitStack() as files:
        if failure:
            with pytest.raises(RuntimeError, match="xctrace"):
                capture()
        else:
            result = capture()
            assert sorted(tables) == sorted(TABLES)
            assert result["available_tables"] == sorted(TABLES)
            assert result["target_pid"] == 83999 and result["counter_metrics"]["row_count"] == 3
            assert "diagnostics" in result["stderr"] and "workload output" in result["target_stdout"]
        assert len(roots) == 1 and not roots[0].exists()
        assert handles[0].read() == bytes(5)


@pytest.mark.parametrize("mode", ["l1d_miss_sampling", "discarded_sampling", "discarded_indirect_sampling"])
def test_sampling_exports_only_advertised_tables(monkeypatch, mode):
    schemas = {"CountingModeSamples", "SamplingModeSamples", "pmi-sample", "CoreTypeByProcess"}
    exports = {"CoreTypeByProcess": CORES}
    if mode != "discarded_indirect_sampling":
        exports["MetricAggregationForProcess"] = METRICS
    if mode == "l1d_miss_sampling":
        exports.update(RemarksByCore=REMARKS, ProcessCPUUsage=USAGE)
    schemas.update(exports)
    called = []

    def run(args, **kwargs):
        if args[1] == "record":
            xml = ""
        elif "--toc" in args:
            xml = _toc_with_tables(schemas)
        else:
            xpath = args[args.index("--xpath") + 1]
            schema, = [key for key in exports if f'@schema="{key}"' in xpath]
            called.append(schema)
            xml = exports[schema]
        return subprocess.CompletedProcess(args, 0, xml, "")

    monkeypatch.setattr(subprocess, "run", run)
    result = cpu.capture_xctrace_cpu_counters(["/usr/bin/python3"], counting_mode=mode)
    assert result["available_tables"] == sorted(schemas)
    assert sorted(called) == sorted(exports)
    assert result["counter_metrics"]["row_count"] == (3 if "MetricAggregationForProcess" in exports else 0)
    assert result["core_type_ns"]["super_ns"] == 12780791
    if "RemarksByCore" not in exports:
        assert result["remarks"] == [] and result["cpu_usage"] == {}


def test_ane_counter_deltas_and_names():
    raw = " kANE_FP16_CYCLES:  "
    clean = "kANE_FP16_CYCLES"
    samples = [
        {"perf_counters": {raw: 100}, "perf_counters_delta": {}},
        {"perf_counters": {raw: 112}, "perf_counters_delta": {raw: 12, "bad": math.nan}},
        {"perf_counters": {clean: 130}, "perf_counters_delta": {clean: 18}},
        {"perf_counters": {clean: 3}, "perf_counters_delta": {}},
    ]
    metrics = _metrics(normalize_ane_record("linear", samples[1]))
    assert metrics[f"ane.hw.{clean}"] == 112
    assert metrics[f"ane.hw_delta.{clean}"] == 12
    assert "ane.hw_delta.bad" not in metrics
    assert f"ane.hw_delta.{clean}" not in _metrics(normalize_ane_record("linear", samples[0]))
    summary = summarize_ane_stats(samples)
    assert summary["perf_counters"] == {clean: 106}
    assert summary["delta_medians"] == {clean: 15}
    assert raw in samples[1]["perf_counters"]


def test_ane_normalization_and_summary():
    sample = dict(hw_exec_ns=8000, host_total_us=10, host_enqueue_us=3, perf_stats_mask=7,
                  perf_stats_available=True, perf_counters={"events": 11, "text": "x", "bad": math.inf})
    record = normalize_ane_record("linear", sample, extra_metrics={"ane.hw_exec_us": -1, "extra": 8})
    metrics = _metrics(record)
    assert record.granularity == "dispatch" and record.gpu_us == 8
    assert metrics["ane.hw.events"] == 11 and "ane.hw.text" not in metrics
    assert metrics["ane.perf_stats_available"] == 1 and metrics["ane.perf_stats_mask"] == 7
    assert metrics["ane.hw_exec_us"] == 8 and metrics["ane.dispatch_overhead_us"] == 2
    assert metrics["ane.dispatch_overhead_frac"] == pytest.approx(.2)
    assert metrics["ane.hw_exec_frac"] == pytest.approx(.8)
    missing = {"host_total_us": 17}
    fallback = normalize_ane_record("linear", missing)
    assert fallback.gpu_us == 17 and _metrics(fallback)["ane.perf_stats_available"] == 0
    assert "ane.hw_exec_frac" not in _metrics(normalize_ane_record("linear", None))
    second = dict(sample, hw_exec_us=12, host_enqueue_us=1, perf_counters={"events": 15, "other": 9})
    summary = summarize_ane_stats(iter([sample, second, missing]))
    assert summary["count"] == 3
    assert summary["hw_exec_us"] == {"median": 10, "min": 8, "max": 12}
    assert summary["host_total_us"]["max"] == 17 and summary["host_enqueue_us"]["median"] == 2
    assert summary["dispatch_overhead_frac"]["min"] == 0
    assert summary["hw_exec_frac"]["median"] == pytest.approx(1.)
    assert summary["perf_counters"] == {"events": 13, "other": 9}
    assert summarize_ane_stats([]) == {"count": 0, "perf_counters": {}, "delta_medians": {}}


@pytest.mark.parametrize("mask,mode", [(0, "readback"), (3, "readback"), (1, "attach")])
def test_ane_bridge_compile_and_stats(mask, mode):
    ext = Mock()
    ext.last_perf_stats.return_value = {"hw_exec_us": 2.} if mask else {}
    ext.close_bridge.return_value = dict(wiped_slots=(0,), verified_zero=True, verify_zero_status=0,
                                         wiped_bytes=128, residency_detached=True)
    ext.device_info.return_value = dict(quarantined=False, live_models=0, live_iosurfaces=0, live_events=0)
    artifact = emit_linear_chain((np.eye(64, dtype=np.float16),), spatial=32)
    with compile_and_arm_mil(artifact, perf_stats_mask=mask, perf_stats_mode=mode, ext=ext) as bridge:
        assert ext.compile_program.call_args.args[4:] == ((mask, mode) if mask else ())
        assert bridge.last_perf_stats() == ext.last_perf_stats.return_value
        ext.last_perf_stats.assert_called_once_with(ext.open_bridge.return_value)
    with pytest.raises(RuntimeError, match="closed"):
        bridge.last_perf_stats()


def test_native_safety_and_shared_record_contract():
    backends = Path(__file__).parents[1] / "backends"
    for module in (build_ext, gpu_bridge):
        assert {"-Wall", "-Wextra", "-Werror"} <= set(module.build_command("test.so"))
    wipe = (backends / "cpu_sme/wipe.h").read_text()
    assert "memset_s(" in wipe and "uint64_t verify_zero(" in wipe
    native = (backends / "cpu_sme/ext.cpp").read_text()
    assert "receipt.verify_zero_u64 |= nz" in native
    assert "if (erase_rc || receipt.verify_zero_u64)" in native and "g_quarantined.store(true" in native
    assert native.count("rusage_snapshot(") == 1
    for name in ("ane_runtime.cpp", "gpu_bridge_ext.cpp"):
        source = (backends / "apple_ane" / name).read_text()
        assert '#include "mil_wipe.h"' in source and "NSTemporaryDirectory()" in source
        unload = source.split("void unload()", 1)[1]
        assert unload.index("wipeDirectoryContentsAndRemove(") < unload.index("[model unloadWithQoS:")
        assert '"probe_perf_stats_support"' in source and '"last_perf_stats"' in source
    assert "extra_vendor_metrics" in KernelCounterRecord.__slots__
    assert {key for key in KernelCounterRecord.__slots__ if key.startswith(("ane_", "cpu_sme_"))} <= {"ane_sram_spill"}
