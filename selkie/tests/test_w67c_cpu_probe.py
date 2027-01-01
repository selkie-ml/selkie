"""Offline CPU provider tests, including the real v2 admission and cache path."""
import ctypes
import errno
from statistics import median
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock
import warnings

import numpy as np
import pytest

import selkie
from selkie.backends.cpu_sme import counter_capture as counters, learn, probe_driver as probes, runner
from selkie.runtime.learn_calibration import v2_topology_digest


@pytest.fixture(autouse=True)
def perf_cache(monkeypatch):
    monkeypatch.setattr(counters, "_denied_pid", None)


def denial(code, capsys):
    opened = Mock(side_effect=OSError(code, "denied"))
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        for _ in range(2):
            result, metrics = counters.measure_with_perf(lambda: 42, opener=opened)
            assert result == 42 and not metrics["available"]
            assert metrics["ipc"] is metrics["d_instructions"] is metrics["d_cycles"] is None
        assert not seen
    assert not capsys.readouterr().err
    opened.assert_called_once_with(0, -1)


def test_perf_eacces_silent(capsys):
    denial(errno.EACCES, capsys)


def test_perf_eperm_silent(capsys):
    denial(errno.EPERM, capsys)


def test_perf_enosys_silent(capsys):
    denial(errno.ENOSYS, capsys)


@pytest.mark.parametrize("stage", ["open", "enable", "read", "syscall"])
def test_partial_fd_cleanup(monkeypatch, stage, capsys):
    closed = []
    failures = [errno.EOPNOTSUPP, errno.ENODEV]
    def opener(event, leader):
        if event and stage == "open":
            raise PermissionError()
        if event and stage == "syscall":
            ctypes.set_errno(errno.EACCES)
            return -1
        return 11 + event

    def ioctl(*args):
        if stage == "enable":
            raise OSError(failures[0], "unavailable")
        return 0

    fake = SimpleNamespace(close=closed.append, getpid=lambda: 99, strerror=lambda _: "denied",
                           read=Mock(side_effect=OSError(failures[1], "unavailable")))
    monkeypatch.setattr(counters, "os", fake)
    monkeypatch.setattr(counters.fcntl, "ioctl", ioctl)
    assert counters.measure_with_perf(lambda: True, opener=opener)[1]["ipc"] is None
    assert closed == ([11] if stage in ("open", "syscall") else [12, 11])
    assert not capsys.readouterr().err
    fake.getpid = lambda: 100
    with pytest.raises(OSError) as exc:
        counters.try_open_perf(Mock(side_effect=OSError(errno.EIO, "unexpected")))
    assert exc.value.errno == errno.EIO


def test_workload_exception_propagates(monkeypatch):
    closed = []
    monkeypatch.setattr(counters, "os", SimpleNamespace(getpid=lambda: 1, close=closed.append))
    monkeypatch.setattr(counters.fcntl, "ioctl", lambda *args: 0)
    workload = Mock(side_effect=PermissionError("user workload"))
    with pytest.raises(PermissionError, match="user workload"):
        counters.measure_with_perf(workload, opener=lambda event, leader: event)
    workload.assert_called_once()
    assert closed == [1, 0] and counters._denied_pid is None


def test_perf_success(monkeypatch):
    closed, controls = [], []
    fake = SimpleNamespace(close=closed.append, getpid=lambda: 1,
                           read=lambda fd, n: {7: 25, 8: 100}[fd].to_bytes(n, sys.byteorder))
    monkeypatch.setattr(counters, "os", fake)
    monkeypatch.setattr(counters.fcntl, "ioctl", lambda *args: controls.append(args))
    provider = counters.try_open_perf(lambda event, leader: 7 + event)
    assert provider.available
    value, delta = counters.measure_with_perf(lambda: 123, provider)
    assert value == 123 and delta["available"] and delta["ipc"] == 4
    assert controls == [(7, 0x2400, 1), (7, 0x2401, 1)]
    assert not provider.available and closed == [8, 7]


def test_v6_ipc_energy_delta():
    before = dict(available=True, cycles=100, instructions=200, energy_nj=700, wall_ns=10)
    after = dict(available=True, cycles=200, instructions=900, energy_nj=54770700, wall_ns=110)
    r = SimpleNamespace(rusage_snapshot=Mock(side_effect=[before, after]))
    value, delta = counters.measure_with_rusage(lambda: 3, r)
    record = counters.normalize_cpu_sme_record("dense", wall_us=.1, rusage=delta, vendor="arm")
    assert value == 3 and record.vendor == "arm"
    assert (record.cycles, record.instructions, record.ipc) == (100, 700, 7)
    assert dict(record.extra_vendor_metrics)["cpu_sme.energy_mj"] == pytest.approx(54.77)


def test_failed_snapshot_missing():
    ok = dict(available=True, cycles=10, instructions=30, energy_nj=123)
    for before, after in ((dict(available=False), ok), (ok, dict(available=False)),
                          (ok, ok), (ok, dict(ok, cycles=11, instructions=1))):
        delta = counters.rusage_delta(before, after)
        record = counters.normalize_cpu_sme_record("dense", wall_us=1, rusage=delta)
        assert record.cycles is record.instructions is record.ipc is None
        assert "cpu_sme.energy_mj" not in dict(record.extra_vendor_metrics)
        if sys.platform == "linux":
            assert record.vendor != "apple"


def test_cache_level_unknown():
    assert probes.cache_level(16384, {}) == "unknown"
    assert probes.cache_level(1 << 18, {3: 8 << 20}) == "unknown"
    assert probes.cache_level(128 << 20, {3: 96 << 20}) == "unknown"
    assert probes.cache_level(256 << 20, {3: 96 << 20}) == "DRAM"


def test_numpy_fallback():
    r = runner.CpuSmeRunner(portable=True)
    with probes.verified_episode(r) as session:
        points = probes._sweep(r, session, {}, [16384], lambda: None)
        assert r.barrier_bench() > 0
        assert all(p["implementation"] == "numpy" and p["gbs"] > 0 for p in points)
        assert points[-1]["working_set_bytes"] == 32768
    assert session.receipt.verified_zero


def test_actual_isa_recorded():
    info = dict(has_sme2=True, svl_bytes=64, has_neon=True)
    assert probes.detect_isa(info) == "sme2"
    assert probes.detect_isa(info, dict(kernel=2)) == "neon"
    assert probes.detect_isa(info, dict(kernel=1, fallback_reason="bf16_guard")) == "portable"
    x86 = dict(profile58=dict(tile=2, amx_tile_cfg_supported=True, usable=(3 << 23) | (1 << 18)))
    assert probes.detect_isa(x86) == "amx"
    assert probes.detect_isa(x86, dict(kernel=2)) == "avx512"
    assert probes.worker_tiers(dict(fast_tier_workers=8, wide_tier_workers=24), 2) == (
        [1, 2] if probes.cpu_limit() > 1 else [1])


def test_wipe_failure_quarantines(monkeypatch):
    monkeypatch.setattr(runner, "load_cpu_sme_ext", lambda: None)
    r = runner.CpuSmeRunner()
    try:
        with pytest.raises(RuntimeError, match="wipe"):
            with probes.verified_episode(r) as session:
                session.allocate(64).fill(9)
                r.inject_wipe_fault_for_test()
        assert r.quarantined and not session.receipt.verified_zero
    finally:
        r.reset_quarantine_for_test()


def deterministic_cpu(monkeypatch, *, noisy=False):
    """Known raw intervals including a 1% drift and 0.5% timer overhead."""
    monkeypatch.setenv("SELKIE_CPU_SME_PORTABLE", "1")
    backend = learn.CpuLearningBackend()
    identity = backend.identity()
    ultra = identity.sku.vendor == "apple" and "ultra" in identity.sku.norm_device_name
    unit = max(64 << 20 if ultra else 32 << 20, 2 * identity.sku.l2_bytes)
    if identity.sku.arch == "arm64_neon" and backend.regime_payload["threads"] == 1:
        unit *= learn.ARM_PASSES[backend.implementation]
    ceilings = backend.device_ceilings
    assert ceilings.topology_digest == v2_topology_digest(identity.profile)
    read, write = ceilings.dram_read_gbs * .73, ceilings.dram_write_gbs * .62

    def timestamps():
        def row(ns, spike=False):
            for i in range(15):
                duration = round(ns * (3 if spike and i == 0 else 1))
                yield 0
                yield 1
                yield duration + 1
                yield duration + round(duration * .005)
        yield from row(unit / read)
        for block in range(3):
            for scale in (1, 3, 2):
                yield from row(1000 + unit * scale / read, noisy and block == 0 and scale == 1)
                yield from row(1000 + unit * scale / write)
        yield from row(1.01 * unit / read)

    clock = Mock(side_effect=timestamps())
    monkeypatch.setattr(learn, "time", SimpleNamespace(monotonic_ns=time.monotonic_ns,
                        perf_counter_ns=clock))
    monkeypatch.setattr(runner, "load_cpu_sme_ext", lambda: None)
    monkeypatch.setattr(counters, "_denied_pid", counters.os.getpid())
    curve = dict(workers=1, fast_only=True, dispatch_us=.25, q4_gbs=15., implementation="numpy",
                 pack_us_per_byte=dict(bf16=.0001, fp32=.0002, int8=.0003, q4=.0004),
                 working_sets=[dict(mode=m, working_set_bytes=1 << 26, gbs=rate)
                               for m, rate in (("read", read), ("write", write))],
                 matrix=[dict(kind="bf16", variant="numpy", m=1, n=1024, k=1024,
                              isa="portable", tops=.08)])
    micro = Mock(return_value={"wipe_ok": True, "isa": "portable", "worker_scaling": [curve]})
    monkeypatch.setattr(learn, "micro_roof", micro)
    return backend, clock, micro


def test_noisy_first_repeat_is_retained(tmp_path, monkeypatch):
    _, clock, _ = deterministic_cpu(monkeypatch, noisy=True)
    with selkie.open_learning("host_cpu", root=tmp_path) as session:
        fit = session.calibrate(budget_s=15)
        row = session.backend._packet.training[0]
        assert len(row.raw_us) == 15 and row.raw_us[0] == pytest.approx(3 * median(row.raw_us), rel=1e-5)
        assert row.p95_over_median > 1.2
        assert clock.call_count == 4 * 15 * (18 + 2)
        assert fit is None or not fit.persistable
        assert not session.provider_diagnostics["selector_available"]
        assert not list(tmp_path.rglob("cpu_selector_*.json"))


def test_implementation_namespaces_and_ceilings():
    from dataclasses import replace
    native = learn.CpuLearningBackend(implementation="cpu58")
    portable = learn.CpuLearningBackend(implementation="numpy_portable")
    assert native.identity().key != portable.identity().key
    assert "measurement=numpy_portable" in portable.identity().profile.key.flags
    ident = native.identity()
    altered = replace(ident.profile, dram_read_gbs=500., dram_write_gbs=440.)
    assert learn._ceilings(replace(ident, profile=altered)) == native.device_ceilings
    for model, rate in (("m5 ultra", 1228.8), ("m5 max", 614.), ("m5 pro", 307.), ("m5", 153.)):
        sku = replace(ident.sku, vendor="apple", norm_device_name="apple " + model)
        assert learn._ceilings(replace(ident, sku=sku)).dram_read_gbs == rate


def test_host_cpu_warm_cache_roundtrip(tmp_path, monkeypatch):
    backend, clock, micro = deterministic_cpu(monkeypatch)
    identity, ceilings = backend.identity(), backend.device_ceilings
    with selkie.open_learning("host_cpu", root=tmp_path) as session:
        fit = session.calibrate(budget_s=15)
        assert fit and fit.persistable and fit.channels == ("bw",)
        assert fit.decisions[0].candidate_mape < fit.decisions[0].stock_mape
        packet = session.backend._packet
        assert packet.ceilings == ceilings and packet.safety.wipe_ok
        assert {s.static_attrs["block_id"] for s in packet.training} == {"0", "1", "2"}
        assert clock.call_count == 4 * 15 * (18 + 2)
        for row in packet.training + packet.validation:
            assert len(row.raw_us) == 15 and median(row.raw_us) == row.duration_us
            assert row.static_attrs["warmup_count"] == 5
            assert row.static_attrs["implementation"] == "numpy_portable"
            assert row.anchor_drift_pct == pytest.approx(1, abs=.001)
            assert row.perturbation_pct == pytest.approx(.5, abs=.001)
    assert (tmp_path / identity.key.digest / "physical.v2.json").is_file()
    elapsed = []
    for _ in range(5):
        with selkie.open_learning("host_cpu", root=tmp_path) as warm:
            start = time.perf_counter_ns()
            loaded = warm.calibrate()
            elapsed.append(time.perf_counter_ns() - start)
            assert loaded == fit and warm._cache_hit
    assert median(elapsed) < 1_000_000
    micro.assert_called_once()
    assert learn.cached_calibration(tmp_path) == fit
