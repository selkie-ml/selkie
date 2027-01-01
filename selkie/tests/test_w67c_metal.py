"""Offline Metal 4 calibration through the production planner, fitter and store."""
from dataclasses import replace
from pathlib import Path
import plistlib
import shutil
from statistics import median
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from selkie.backends.metal4 import counter_capture as capture, learn, serve_adapter
from selkie.counters import KernelCounterRecord, timing_quality
from selkie.learn_math import Design
from selkie.runtime.learn_calibration import admit_roof_channels, calibration_regime, resolve_physical_ceilings
from selkie.runtime.learn_contracts import CHANNELS, BatchTimingV1, LaunchDiagnosticsV1, RoofPacket, RoofRequest
from selkie.runtime.learn_fit import physical_priors
from selkie.runtime.learn_registry import inspect_capabilities, resolve_learning_backend
from selkie.runtime.learn_session import LearningSession
from selkie.target import replace_profile_consistent


def device_info(cores=80):
    return dict(name="Apple M5 Ultra", gpu_core_count=cores, ram_bytes=128 << 30,
                supports_apple10=True, supports_metal4=True, registry_id=1234)


@pytest.fixture(autouse=True)
def offline_telemetry(monkeypatch):
    # Even on a configured Mac the simulated runner must never invoke sudo.
    monkeypatch.setattr(learn, "sample_apple_silicon_telemetry", lambda **kwargs: None)


@pytest.fixture
def identity():
    with patch.object(subprocess, "check_output", return_value="26.0"):
        return learn._live_identity(device_info())


class SimulatedMetal:
    """Generate ticks from traffic, dispatch and device dependency costs."""
    def __init__(self, identity):
        self.identity = lambda: identity
        self.ticks = 2**58
        self.calls = self.wipes = 0

    def row_us(self, window):
        r = window.row
        return (0.1 + r.launches * .55 + r.barriers * .12 +
                r.read_bytes / 900_000 + r.write_bytes / 950_000)

    def batch(self, windows, *, deadline_ns):
        assert deadline_ns > time.monotonic_ns()
        self.calls += 1
        results = []
        for w in windows:
            r, k = w.row, w.inner_rows
            assert not r.read_bytes or k == 1
            duration = self.row_us(w)
            start = self.ticks + 250
            self.ticks = start + round(duration * k * 1000 * (1 + (self.calls % 7 - 3) * .0005))
            checksums = []
            for i in range(r.launches):
                seed = checksums[-1] if r.barriers and i else 0x13579BDF
                checksums.append(seed + i + 1)
            if r.read_bytes:
                checksums = [0x13579BDF ^ 101, 102]
            result = learn.WindowResult(start, self.ticks, 1e9, tuple(checksums) * k,
                                        (0x13579BDF, 0) if r.read_bytes else (0,) * (r.launches * k),
                                        101, 102 ^ (r.write_bytes // 32 - 1))
            results.append(result)
        return tuple(results)

    def direct(self, launches, *, deadline_ns):
        return launches * (3.2 + (self.calls % 5 - 2) * .002), launches * .015

    def wipe_and_verify(self):
        self.wipes += 1
        return True


def acquisition(identity, runner=None):
    backend = learn.open_calibration_backend(identity=identity, runner=runner or SimulatedMetal(identity))
    design = Design(key_digest=identity.key.digest, physical_priors=physical_priors(identity.profile))
    digest = backend.probe_source_digest
    request = RoofRequest(identity.key.digest, design.design_digest, digest, "selkie.learn.roof.v2",
                          CHANNELS, calibration_regime(identity, digest))
    return backend, dict(identity=identity, design=design, request=request)


@pytest.fixture
def receipt(identity):
    runner = SimulatedMetal(identity)
    backend, kw = acquisition(identity, runner)
    packet = backend.calibration_packet(kw["request"], deadline_ns=time.monotonic_ns() + 5_000_000_000)
    assert runner.wipes == 1
    return packet, kw


def test_offline_import():
    subprocess.run([sys.executable, "-B", "-c", """
import sys
from selkie.backends.metal4 import learn, counter_capture, serve_adapter
assert not {'torch', 'mlx', 'Metal'} & sys.modules.keys()
sys.platform = 'linux'
assert learn.open_calibration_backend('auto') is None
assert learn.open_learning_backend('metal4') is None
"""], check=True)


@pytest.mark.parametrize("name", ("metal4", "metal4_nax", "metal3_simdgroup", "auto"))
def test_factory_registry(name, identity, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    backend = resolve_learning_backend(name, identity=identity)
    assert backend.identity() == identity
    assert inspect_capabilities(backend).roof_channels == frozenset(CHANNELS)
    assert not inspect_capabilities(backend).workload_compile
    assert learn.open_calibration_backend(identity.profile, runner=SimulatedMetal(identity)).identity() == identity
    assert learn.open_calibration_backend("unrelated", identity=identity) is None
    assert learn.open_calibration_backend(name, identity=replace(identity, sku=replace(identity.sku, n_cores=2))) is None
    assert backend.roof_packet(acquisition(identity)[1]["request"], deadline_ns=0) is None
    if name != "auto":
        profile = replace(identity.profile, key=replace(identity.profile.key, backend=name))
        bound = replace(identity, profile=profile)
        assert resolve_learning_backend(profile, identity=bound).identity() == bound


@pytest.mark.parametrize("cores", (64, 80))
def test_geometry_and_digest(monkeypatch, cores):
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "26.0")
    identity = learn._live_identity(device_info(cores))
    assert identity.profile.key.sku == f"m5_ultra_{cores}c"
    assert identity.profile.key.cores == identity.sku.n_cores == cores
    assert identity.profile.cache_bytes == identity.sku.l2_bytes == 64 << 20
    assert resolve_physical_ceilings(identity.profile).dram_read_gbs == 1111.552
    actual = learn._live_identity(dict(device_info(cores), l2_bytes=48 << 20))
    assert actual.sku.l2_bytes == actual.profile.cache_bytes == 48 << 20
    digest = learn.roof_probe_source_digest()
    assert len(digest) == 64 and int(digest, 16)
    monkeypatch.setattr(learn, "_HOST_SRC", learn._HOST_SRC + " ")
    changed = learn.roof_probe_source_digest()
    assert changed != digest
    monkeypatch.setattr(learn, "load_roof_probe_source", lambda: "different shader")
    assert learn.roof_probe_source_digest() != changed


def test_timestamp_units(identity):
    start = 2**60
    assert capture.timestamp_us(start, start + 48, 24e6, inner_rows=4) == .5
    sample = capture.stage_timestamp_to_counter_sample(
        sku=identity.sku, kernel_class="stream", group_id="g", candidate_id="c",
        start_ticks=start, end_ticks=start + 48, tick_freq_hz=24e6)
    assert sample.duration_us == 2.
    for a, b, hz, prior in ((0, 2, 1, 0), (1, 1, 1, 0), (2, 1, 1, 0), (1, 2**64 - 1, 1, 0),
                             (1, 2, 0, 0), (1, 2, -1, 0), (1, 2, None, 0), (1, 2, float("nan"), 0),
                             (1, 2, 1, 1), (1, 2, 1, 3)):
        with pytest.raises(ValueError):
            capture.timestamp_us(a, b, hz, previous_end=prior)


def test_batch_storage_and_smoke(identity):
    windows = [learn.BatchWindow(row, 64) for row in learn.build_metal_roof_plan(identity.sku.l2_bytes)[:3]]
    size = learn.batch_storage(windows)
    dispatches = 1 + (8 + 32 + 32) * 64
    assert size == dict(timestamp_entries=6, dispatch_capacity=dispatches, parameter_bytes=dispatches * 3 * 256)
    result = learn.run_live_roof_smoke(runner=SimulatedMetal(identity), repeats=5, warmups=1)
    assert result["wipe_verified"] and result["gpu_core_count"] == 80
    assert result["dispatch_capacity"] > 32 and result["l2_bytes"] == 64 << 20
    assert [r["name"] for r in result["rows"] + result["validation"]] == [f"P{i}" for i in range(7)]
    assert result["rows"][0]["batch_timing"]["batch_us"][0] > 200
    assert result["launch_quality"]["K"] == 64
    assert result["launch_quality"]["K_2K_convergence_pct"] < 1


def test_dispatch_words_and_chain(identity):
    plan = learn.build_metal_roof_plan(identity.sku.l2_bytes)
    graph, doubled, *_ = learn._windows(plan, 2)
    assert [w.inner_rows for w in doubled] == [4] * 5
    shader = learn.load_roof_probe_source().split("kernel void selkie_roof_raw_barrier")[0]
    assert "atomic" not in shader and "*output = *input + increment" in shader
    assert "first_word + row * w.launches + i" in learn._HOST_SRC
    assert "if (w.barriers && i)" in learn._HOST_SRC
    assert "visibilityOptions:MTL4VisibilityOptionDevice" in learn._HOST_SRC
    assert "input = output - sizeof(uint32_t)" in learn._HOST_SRC
    assert learn._HOST_SRC.count("{g_src, g_dst, g_flush_buf, g_checksum, g_sink, g_params}") == 2

    def run(windows, count, groups, budget, checksums, sinks, first, last, hz):
        assert len(checksums) == len(sinks) == 2 * (8 + 32 + 32 + 24 + 24)
        hz._obj.value = 1e9
        offset = 0
        for window in windows:
            for _ in range(window.inner_rows):
                for i in range(window.launches):
                    value = checksums[offset-1] if window.barriers and i else 0x13579BDF
                    checksums[offset] = value + i + 1
                    offset += 1
        return 0

    runner = learn._NativeRunner(SimpleNamespace(selkie_metal_roof_run_batch=run), 1, lambda: 0)
    results = runner.batch(graph, deadline_ns=1)
    for window, result in zip(graph, results, strict=True):
        learn._verify(window, result)
    for control, serial in ((1, 2), (3, 4)):
        assert graph[control].row.launches == graph[serial].row.launches
        assert results[control].checksums[1] == 0x13579BDF + 2
        assert results[serial].checksums[1] == 0x13579BDF + 3
        with pytest.raises(RuntimeError, match="checksum"):
            learn._verify(graph[serial], results[control])
        # Duplicated errors would cancel under a per-row XOR.
        bad = list(results[control].checksums)
        bad[1] ^= 1
        bad[2] ^= 1
        with pytest.raises(RuntimeError, match="checksum"):
            learn._verify(graph[control], replace(results[control], checksums=tuple(bad)))


@pytest.mark.skipif(sys.platform != "darwin", reason="requires Xcode 26 and Metal 4")
def test_metal4_native_build(tmp_path):
    if int(subprocess.check_output(["xcrun", "--show-sdk-version"], text=True).split(".")[0]) < 26:
        pytest.skip("macOS SDK 26 required")
    learn._build_metal_roof_lib(tmp_path)
    if subprocess.run(["xcrun", "metal", "--version"], capture_output=True).returncode:
        pytest.skip("Metal toolchain unavailable")
    source = Path(learn.__file__).with_name("learn_probes.metal")
    subprocess.run(["xcrun", "metal", "-std=metal4.0", "-Wall", "-Werror", "-c", str(source),
                    "-o", str(tmp_path / "probes.air")], check=True)


def test_barrier_and_stream_separate(receipt):
    packet, kw = receipt
    assert packet.schema == "selkie.learn.roof.v2"
    assert packet.safety.context_digest == kw["request"].key_digest
    assert packet.regime_digest == kw["request"].regime_digest
    samples = packet.training + packet.validation
    assert len({r.group_id for r in samples}) == len(samples)
    assert {s.static_attrs["block_id"] for s in samples} == {"0", "1", "2"}
    for s in samples:
        a = s.static_attrs
        assert s.parity_ok and not s.diagnostic_only and s.record is None
        assert len(s.raw_us) >= 15 and s.duration_us == median(s.raw_us)
        assert s.iqr_over_median == timing_quality(s.raw_us)["iqr_over_median"]
        if a["dispatch_mode"] == "direct":
            assert a["timer_domain"] == "host_wall" and "batch_timing" not in a
        else:
            timing = BatchTimingV1.from_dict(s.to_dict()["static_attrs"]["batch_timing"])
            assert timing.raw_us == s.raw_us
            if a["read_bytes"]:
                assert timing.inner_rows == 1 and a["flush_bytes"] >= 2 * s.sku.l2_bytes
                assert not a["barriers"]
            else:
                assert timing.inner_rows == 64
    diag = packet.launch_diagnostics
    assert isinstance(diag, LaunchDiagnosticsV1) and diag.drain_kind == "incremental"
    assert diag.raw_barrier_us is None
    assert (diag.direct_launch_us, diag.graphed_issue_us, diag.serial_drain_us,
            diag.serial_step_us) == pytest.approx((3.2, .55, .12, .67), rel=.005)
    fit = admit_roof_channels(RoofPacket.from_dict(packet.to_dict()), **kw)
    assert fit.persistable and fit.channels == CHANNELS, fit.provenance
    assert (fit.dram_read_gbs, fit.dram_write_gbs) == pytest.approx((900., 950.), rel=.005)
    for decision in fit.decisions:
        assert decision.candidate_mape <= .03 and decision.worst_group_error <= .05
        if decision.stock_mape is not None:
            assert decision.candidate_mape < decision.stock_mape
    missing = replace(packet, validation=tuple(s for s in packet.validation if not s.static_attrs["barriers"]))
    partial = admit_roof_channels(missing, **kw)
    assert partial.channels == CHANNELS[:3] and partial.persistable


@pytest.mark.parametrize("failure", ["convergence", "slope", "slope_2K", "serial", "direct"])
def test_launch_admission_requires_stable_contrasts(identity, failure):
    class Unstable(SimulatedMetal):
        repeat = 0

        def row_us(self, w):
            duration = super().row_us(w)
            if w.inner_rows == 128 and ((failure == "convergence" and w.row.name == "P1")
                                       or (failure == "serial" and w.row.name == "P2")):
                duration *= 1.08
            if w.row.name == "P1" and (failure, w.inner_rows) in (("slope", 64), ("slope_2K", 128)):
                duration *= 1. + (self.repeat % 3 - 1) * .025
                self.repeat += 1
            return duration

        def direct(self, launches, **kwargs):
            elapsed, overhead = super().direct(launches, **kwargs)
            if failure == "direct" and launches == 32:
                elapsed *= 1. + (self.repeat % 3 - 1) * .025
                self.repeat += 1
            return elapsed, overhead

    backend, kw = acquisition(identity, Unstable(identity))
    packet = backend.roof_packet(kw["request"], deadline_ns=time.monotonic_ns() + 5_000_000_000)
    packet = RoofPacket.from_dict(packet.to_dict())
    diag = backend.fit_calibration(packet)
    assert (diag["K_2K_convergence_pct"] > 3.) == (failure == "convergence")
    assert (diag["slope_iqr_over_median"] > .05) == failure.startswith("slope")
    assert diag["graphed_issue_accepted"] == (failure in ("serial", "direct"))
    assert diag["direct_launch_accepted"] == (failure != "direct")
    assert diag["drain_accepted"] == (failure == "direct")
    from selkie.runtime.learn_calibration import apply_provider_decision
    fit = apply_provider_decision(admit_roof_channels(packet, **kw), diag)
    assert fit.bw_accepted
    assert fit.graphed_issue_accepted == diag["graphed_issue_accepted"]
    assert fit.direct_launch_accepted == diag["direct_launch_accepted"]
    assert fit.drain_accepted == diag["drain_accepted"]
    # Vetoed channels must carry PROVIDER_REJECTED (not NOT_REQUESTED) so warm
    # cache reloads never re-probe an already-rejected channel.
    assert all("NOT_REQUESTED" not in d.reasons for d in fit.decisions)


def test_durable_session_and_warm_cache(identity, tmp_path):
    runner = SimulatedMetal(identity)
    with LearningSession(backend=learn.open_calibration_backend(runner=runner), root=tmp_path) as session:
        cold = session.calibrate(budget_s=5.)
        assert cold and cold.persistable and cold.channels == CHANNELS, session.calibration_provenance
    calls = runner.calls
    with LearningSession(backend=learn.open_calibration_backend(runner=runner), root=tmp_path) as session:
        assert session.calibrate() == cold
        assert session._calibration_report()["calibration_status"] == "cached"
        timings = []
        for _ in range(15):
            start = time.perf_counter_ns()
            fit = session.calibrate()
            timings.append(time.perf_counter_ns() - start)
            assert fit == cold
        assert median(timings) < 1_000_000, timings
    assert runner.calls == calls and runner.wipes == 1


def test_all_channels_improve_on_stock(identity):
    profile = replace_profile_consistent(identity.profile, direct_launch_us=5.1)
    backend, kw = acquisition(replace(identity, profile=profile))
    packet = backend.roof_packet(kw["request"], deadline_ns=time.monotonic_ns() + 5_000_000_000)
    fit = admit_roof_channels(packet, **kw)
    assert fit.persistable and fit.channels == CHANNELS
    for decision in fit.decisions:
        assert decision.candidate_mape < decision.stock_mape
        assert decision.candidate_mape <= .03 and decision.worst_group_error <= .05


@pytest.mark.parametrize("failure", ("checksum", "flush", "destination", "stale", "wipe", "deadline"))
def test_bad_evidence_fails_closed(identity, failure):
    class Broken(SimulatedMetal):
        def batch(self, windows, **kwargs):
            results = list(super().batch(windows, **kwargs))
            first = results[0]
            if failure == "checksum":
                results[0] = replace(first, checksums=(*first.checksums[:-1], 0))
            elif failure == "stale":
                results[0] = replace(first, start_ticks=1)
            elif failure == "flush" and windows[0].row.read_bytes:
                results[0] = replace(first, sinks=(0,))
            elif failure == "destination" and windows[0].row.read_bytes:
                results[0] = replace(first, dst_last=0)
            return results

        def wipe_and_verify(self):
            super().wipe_and_verify()
            return failure != "wipe"

    runner = Broken(identity)
    backend, kw = acquisition(identity, runner)
    deadline = 0 if failure == "deadline" else time.monotonic_ns() + 5_000_000_000
    error = dict(wipe=learn.TeardownWipeError, stale=ValueError, deadline=TimeoutError).get(failure, RuntimeError)
    with pytest.raises(error):
        backend.roof_packet(kw["request"], deadline_ns=deadline)
    assert runner.wipes == (failure != "deadline")


def studio_plist(pressure="Nominal", mhz=1511.46):
    gpu = dict(freq_hz=mhz, idle_ratio=.06, gpu_energy=99999.,
               dvfm_states=[dict(freq=1620, used_ns=700000, used_ratio=.7)])
    processor = dict(gpu_power=17560., cpu_power=3200., ane_power=0., combined_power=20760.,
                     gpu_energy=1756., clusters=[dict(name="P0-Cluster", freq_hz=4380000000.),
                                                dict(name="S1-Cluster", freq_hz=1750000000.)])
    return plistlib.dumps(dict(thermal_pressure=pressure, gpu=gpu, processor=processor))


def test_studio_plist_units_and_sources():
    raw = studio_plist()
    summary = capture.parse_apple_silicon_plist(raw)
    assert summary["thermal_pressure"] == "Nominal" and summary["throttled"] is False
    assert summary["gpu_freq_mhz"] == 1511.46
    assert summary["cluster_freq_mhz"] == {"P0-Cluster": 4380., "S1-Cluster": 1750.}
    assert summary["gpu_idle_ratio"] == .06
    assert summary["gpu_dvfm_states"] == [dict(freq=1620, used_ns=700000, used_ratio=.7)]
    assert summary["gpu_power_mw"] == 17560. and summary["gpu_energy_mj"] == 1756.
    assert summary["cpu_power_mw"] == 3200. and summary["ane_power_mw"] == 0.
    assert summary["combined_power_mw"] == 20760.
    data = plistlib.loads(raw)
    del data["processor"]["gpu_energy"]
    assert capture.parse_apple_silicon_plist(plistlib.dumps(data))["gpu_energy_mj"] is None


def test_studio_helper_zero_arguments(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        assert kwargs["timeout"] == 3. and kwargs["stdin"] == subprocess.DEVNULL
        assert kwargs["stderr"] == subprocess.DEVNULL and kwargs["stdout"] == subprocess.PIPE
        return subprocess.CompletedProcess(argv, 0, studio_plist())

    assert capture.sample_apple_silicon_telemetry(runner=run)["gpu_freq_mhz"] == 1511.46
    assert calls == [["sudo", "-n", "/usr/local/libexec/selkie-powermetrics-ro"]]


def test_studio_helper_unavailable(monkeypatch, capsys):
    sample = capture.sample_apple_silicon_telemetry
    with patch.object(subprocess, "run") as run:
        monkeypatch.setattr(sys, "platform", "linux")
        assert sample() is None
        monkeypatch.setattr(sys, "platform", "darwin")
        with patch.object(capture.os.path, "isfile", return_value=False):
            assert sample() is None
        with patch.object(capture.os.path, "isfile", return_value=True), patch.object(
                capture.os, "access", return_value=False):
            assert sample() is None
        run.assert_not_called()
    for exc in (OSError("unavailable"), subprocess.TimeoutExpired("sudo", 3)):
        with patch.object(subprocess, "run", side_effect=exc) as runner:
            assert sample(runner=runner) is None
    for code, raw in ((1, studio_plist()), (0, b"<plist><dict>"), (0, b""), (0, plistlib.dumps([])),
                      (0, plistlib.dumps({"thermal_pressure": "Nominal", "gpu": []}))):
        assert sample(runner=lambda *a, **kw: subprocess.CompletedProcess(a, code, raw, b"denied")) is None
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("pressure", ("Nominal", "Serious"))
def test_studio_thermal_admission(identity, monkeypatch, pressure, tmp_path):
    summary = capture.parse_apple_silicon_plist(studio_plist(pressure))
    throttled = pressure != "Nominal"
    assert summary["throttled"] is throttled
    monkeypatch.setattr(learn, "sample_apple_silicon_telemetry", lambda **kwargs: summary)
    backend, kw = acquisition(identity)
    packet = backend.calibration_packet(kw["request"], deadline_ns=time.monotonic_ns() + 5_000_000_000)
    assert packet.clock_core_mhz == 1511.46 and packet.throttled is throttled
    assert backend.sustained_clock_core_mhz == (None if throttled else 1511.46)
    assert all(s.record is None and "gpu_power_mw" not in s.static_attrs
               for s in packet.training + packet.validation)
    fit = admit_roof_channels(packet, **kw)
    assert fit.channels == CHANNELS and fit.persistable is not throttled
    with LearningSession(backend=backend, root=tmp_path) as session:
        fit = session.calibrate(budget_s=5.)
        assert fit.persistable is not throttled
        assert session.provider_diagnostics["apple_silicon_telemetry"] == summary
        assert session.calibrate() == fit
    fresh, _ = acquisition(identity)
    with LearningSession(backend=fresh, root=tmp_path) as session:
        assert session.calibrate(budget_s=5.).persistable is not throttled
        assert fresh.runner.wipes == int(throttled)


@pytest.mark.parametrize("mhz", (0., -10., float("inf"), float("nan"), None))
def test_studio_missing_clock_clears_stale_value(identity, monkeypatch, mhz):
    backend, kw = acquisition(identity)
    backend.sustained_clock_core_mhz = 1511.46
    summary = None if mhz is None else capture.parse_apple_silicon_plist(studio_plist(mhz=mhz))
    monkeypatch.setattr(learn, "sample_apple_silicon_telemetry", lambda **kwargs: summary)
    packet = backend.roof_packet(kw["request"], deadline_ns=time.monotonic_ns() + 5_000_000_000)
    assert packet.clock_core_mhz is None and backend.sustained_clock_core_mhz is None
    assert not packet.throttled and admit_roof_channels(packet, **kw).persistable


def test_process_scope(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    def snapshot(*pointers):
        for pointer, value in zip(pointers, (71683, 10000, 54770000)):
            pointer._obj.value = value
        return 0

    end = capture.process_usage_v6(SimpleNamespace(selkie_process_usage_v6=snapshot))
    telemetry = capture.process_usage_interval((0, 0, 0), end)
    assert telemetry == dict(source="proc_pid_rusage_v6", scope="process", instructions=71683,
                             cycles=10000, energy_mj=54.77, ipc=7.1683)
    assert capture.process_usage_interval(end, end)["ipc"] is None
    assert capture.process_usage_interval(end, (0, 0, 0)) is None
    assert capture.process_usage_interval(None, end) is None
    assert capture.process_usage_v6(SimpleNamespace(selkie_process_usage_v6=lambda *args: -1)) is None
    record = KernelCounterRecord("metal", "dense", "cold_flushed_micro", 100.)
    assert all(getattr(record, key, None) is None for key in ("ipc", "energy_mj", "instructions", "cycles"))


def test_late_feedback_quarantines_until_wipe(monkeypatch):
    pending, quarantine = [], []
    monkeypatch.setattr(learn, "_QUARANTINE", quarantine)
    monkeypatch.setattr(learn.threading, "Thread", lambda target, args, daemon:
                        SimpleNamespace(start=lambda: pending.append(lambda: target(*args))))
    replies = iter((-2, 0))
    lib = SimpleNamespace(selkie_metal_roof_wipe_and_verify=lambda: next(replies))
    with pytest.raises(TimeoutError):
        learn._wipe(lib)
    assert quarantine == [lib]
    pending.pop()()
    assert not quarantine
    with pytest.raises(RuntimeError):
        learn._check_native(-2)
    with pytest.raises(TimeoutError):
        learn._check_native(-10)


def test_counter_unavailable(monkeypatch):
    trace = capture.collect_xctrace_diagnostic
    cmd = ["workload"]
    assert trace(cmd)["status"] == "disabled"
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(capture.shutil, "which", lambda name: None)
    assert trace(cmd, enabled=True)["status"] == "missing_xcode"
    monkeypatch.setattr(capture.shutil, "which", lambda name: "/usr/bin/xcrun")
    for exc, status in ((PermissionError(), "permission_denied"), (subprocess.TimeoutExpired(cmd, 1), "timeout"),
                        (RuntimeError("trace contains no GPU counters"), "missing_schema"),
                        (subprocess.CalledProcessError(1, cmd, stderr=b"not authorized"), "permission_denied")):
        with patch.object(capture, "run_xctrace_profile13", side_effect=exc):
            result = trace(cmd, enabled=True)
            assert result["status"] == status and not result["available"]
    for schema in ("gpu-counters", "metal-gpu-counter-intervals"):
        data = dict(schema=schema, rows=[], sample_count=0)
        with patch.object(capture, "run_xctrace_profile13", return_value=data):
            assert trace(cmd, enabled=True)["status"] == "empty_intervals"
            data.update(rows=[dict(start_ns=1, duration_ns=10)], sample_count=1, active_span_ns=10)
            assert trace(cmd, enabled=True)["available"]
            data["schema"] = "unknown"
            assert trace(cmd, enabled=True)["status"] == "missing_schema"


def test_xctrace_export_requires_intervals(monkeypatch, tmp_path):
    monkeypatch.setattr(capture, "build_profile13_template_plist", lambda interval: b"template")
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(capture.shutil, "which", lambda name: "/usr/bin/xcrun")
    commands = []

    def execute(argv, **kwargs):
        commands.append(argv)
        assert 0 < kwargs["timeout"] <= 10
        if "--toc" in argv:
            return b'<trace-toc><table schema="gpu-counters"/></trace-toc>'
        if "--xpath" in argv:
            kwargs["stdout"].write(b"<node><row><start>1</start><duration>10</duration>"
                                   b"<name>GPU Active</name><value>42</value></row></node>")

    monkeypatch.setattr(subprocess, "run", execute)
    monkeypatch.setattr(subprocess, "check_output", execute)
    result = capture.collect_xctrace_diagnostic(["workload"], enabled=True, output_dir=tmp_path, timeout_s=10)
    assert result["available"] and result["result"]["sample_count"] == 1
    assert result["diagnostic_only"] and result["tier"] == "tier1_diagnostic"
    assert len(commands) == 3 and all(cmd[:2] == ["xcrun", "xctrace"] for cmd in commands)


def test_profile_reaches_serving(receipt, monkeypatch, tmp_path):
    from selkie.backends.metal4 import build_ext, hf_q4_engine
    from selkie.backends.metal4.hf_q4_kernels import HFQ4Config, weight_layout

    packet, kw = receipt
    fit = admit_roof_channels(packet, **kw)
    monkeypatch.setattr(learn, "_live_identity", lambda info: kw["identity"])
    ext = SimpleNamespace(device_info=device_info, is_quarantined=lambda: False,
                          compile_program=lambda kernels, buckets, mode: tuple(buckets),
                          program_pipeline_info=lambda program: program)
    profile = learn.serving_profile(fit, ext)
    assert profile.dram_read_gbs == fit.dram_read_gbs
    assert learn.serving_profile(profile, ext) is profile
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(serve_adapter.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(serve_adapter, "_host", lambda: "macOS")
    monkeypatch.setattr(serve_adapter.BackendChecks, "config", lambda *args: {"model_type": "qwen3"})
    monkeypatch.setattr(build_ext, "load_metal4_ext", lambda: ext)
    monkeypatch.setattr(hf_q4_engine, "is_hf_q4_checkpoint", lambda raw: True)
    config = HFQ4Config(model_type="qwen3", vocab_size=128, hidden_size=4096, intermediate_size=4096,
                        num_hidden_layers=1, num_attention_heads=32, num_key_value_heads=8,
                        head_dim=128, rms_norm_eps=1e-6, rope_theta=10000., group_size=64, bits=4,
                        has_qk_norm=True, tie_word_embeddings=False, max_position_embeddings=4096,
                        embed_quantized=True, lm_head_quantized=True)
    weights = SimpleNamespace(config=config, buffers={k: object() for k in weight_layout(config)[0]})
    monkeypatch.setattr(hf_q4_engine, "load_hf_q4_weights", lambda *a, **kw: weights)
    tokenizer = SimpleNamespace(vocab_size=128, eos_token_ids=(127,))
    engine = serve_adapter.create_serve_engine(tmp_path, tokenizer=tokenizer, calibration=fit)
    stock = serve_adapter.create_serve_engine(tmp_path, tokenizer=tokenizer, calibration=kw["identity"].profile)
    default = serve_adapter.create_serve_engine(tmp_path, tokenizer=tokenizer)
    assert engine.target_profile.graphed_issue_us == fit.graphed_issue_us
    assert default.target_profile is None
    # Exercise the real engine's plan builder through the extension boundary.
    for adapter, width in ((engine, 512), (stock, 128), (default, 1024)):
        plans = adapter._native.pipeline_info()
        assert [name for name, _ in plans if name.startswith("prefill")] == [f"prefill_c{width}"]


def test_serving_adapter_diff_budget():
    directory = Path(serve_adapter.__file__).parent
    if not shutil.which("git") or subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", "85a7fa4^{commit}"],
            cwd=directory, capture_output=True).returncode:
        pytest.skip("Wave 67C base commit unavailable")
    # On the release branch, exclude independent Qwen4 PLE/MTP and loader changes.
    has_mtp = subprocess.run(["git", "merge-base", "--is-ancestor", "da581de", "HEAD"],
                             cwd=directory, capture_output=True).returncode == 0
    if has_mtp and subprocess.run(["git", "rev-parse", "--verify", "--quiet", "11ea0c1^{commit}"],
                                  cwd=directory, capture_output=True).returncode == 0:
        diff = subprocess.check_output(["git", "diff", "--numstat", "85a7fa4", "11ea0c1", "--", "serve_adapter.py"],
                                       cwd=directory, text=True)
    else:
        has_ple = subprocess.run(["git", "merge-base", "--is-ancestor", "911c119", "HEAD"],
                                 cwd=directory, capture_output=True).returncode == 0
        base = "911c119" if has_ple else "85a7fa4"
        diff = subprocess.check_output(["git", "diff", "--numstat", base, "--", "serve_adapter.py"],
                                       cwd=directory, text=True)
    if diff:
        added, deleted, _ = diff.split("\t")
        assert int(added) + int(deleted) < 15
