"""Exercise the legacy engines through the same native table used by serving."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import gc
import importlib.util
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import sysconfig
import tempfile
from threading import Barrier, Event, Thread
import warnings
import weakref
from unittest.mock import Mock

import numpy as np
import pytest

from selkie.backends.cpu_sme import CpuSmeRunner, load_cpu_sme_ext
from selkie.backends.apple_ane.gpu_bridge import AneGpuBridge, BridgeMode
from selkie.backends.metal4.multi_cb_runner import MultiCbEpisodeSession
from selkie.backends.metal4.whole_m5u_serving import default_m5u_whole_chip_fabric
from selkie.backends.selkie_rt import SelkieRtSession
from selkie.backends.selkie_rt.build_ext import build_tracked_ext
from selkie.runtime import frozen_plan_from_fabric

BACKENDS = Path(__file__).resolve().parents[1] / "backends"
PLAN = frozen_plan_from_fabric(default_m5u_whole_chip_fabric())
NAME = b"selkie.rt.engine_vtable.v1"


class Table(ct.Structure):
    _fields_ = [("abi_version", ct.c_uint32), ("struct_size", ct.c_uint32),
                ("flags", ct.c_uint64)] + [(name, ct.c_void_p) for name in (
                    "ctx", "submit", "wait", "wipe_and_verify", "device_info", "destroy_ctx")]


class Receipt(ct.Structure):
    _fields_ = [("verify_zero_u64", ct.c_uint64), ("wiped_bytes", ct.c_uint64),
                ("allocation_count", ct.c_uint32), ("wiped_allocation_count", ct.c_uint32),
                ("verified_zero", ct.c_int32), ("residency_detached", ct.c_int32),
                ("quarantined", ct.c_int32), ("live_resources", ct.c_int32), ("status", ct.c_int32)]


class Device(ct.Structure):
    _fields_ = [("abi_version", ct.c_uint32), ("unit_cap", ct.c_uint32),
                ("healthy", ct.c_int32), ("quarantined", ct.c_int32),
                ("live_episodes", ct.c_int32), ("live_iosurfaces", ct.c_int32),
                ("live_events", ct.c_int32), ("live_models", ct.c_int32),
                ("engine_id", ct.c_char * 64)]


def table(cap):
    # Bind local signatures without changing ctypes.pythonapi's shared attributes.
    pointer = ct.PYFUNCTYPE(ct.c_void_p, ct.py_object, ct.c_char_p)(
        ("PyCapsule_GetPointer", ct.pythonapi))
    t = Table.from_address(pointer(cap, NAME))
    assert t.abi_version == 1 and t.struct_size >= ct.sizeof(Table)
    assert all((t.ctx, t.submit, t.wait, t.wipe_and_verify, t.device_info, t.destroy_ctx))
    return t


def wipe(cap):
    t = table(cap)
    fn = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.POINTER(Receipt))(t.wipe_and_verify)
    r = Receipt()
    return fn(t.ctx, ct.byref(r)), r


@pytest.fixture(scope="module")
def rt():
    return build_tracked_ext()


@pytest.fixture
def cpu():
    runner = CpuSmeRunner(workers=2)
    assert runner.ext is load_cpu_sme_ext()
    return runner


def matrices(kind="bf16"):
    rng = np.random.default_rng(17)

    def make(shape):
        if kind == "int8":
            return rng.integers(-51, 52, shape, dtype=np.int8)
        return rng.standard_normal(shape, dtype=np.float32)

    return make((35, 13)), make((13, 33))


def fnv1a(data):
    mask = (1 << 64) - 1
    off, prime = 14695981039346656037, 1099511628211
    h0, h1 = off, off ^ 0x9e3779b97f4a7c15
    h2, h3 = off ^ 0xbf58476d1ce4e5b9, off ^ 0x94d049bb133111eb
    n, i = len(data), 0
    import struct
    while i + 32 <= n:
        w0, w1, w2, w3 = struct.unpack_from("<4Q", data, i)
        h0 = ((h0 ^ w0) * prime) & mask
        h1 = ((h1 ^ w1) * prime) & mask
        h2 = ((h2 ^ w2) * prime) & mask
        h3 = ((h3 ^ w3) * prime) & mask
        i += 32
    while i + 8 <= n:
        (w,) = struct.unpack_from("<Q", data, i)
        h0 = ((h0 ^ w) * prime) & mask
        i += 8
    tail = 0
    for byte in data[i:]:
        tail = ((tail << 8) | byte) & mask
    if i < n:
        h1 = ((h1 ^ tail) * prime) & mask
    return (((((h0 ^ h1) * prime) & mask ^ h2) * prime & mask ^ h3) * prime & mask ^ n) & mask


@pytest.mark.parametrize("kind", ["bf16", "fp32", "int8"])
def test_direct_batch(cpu, rt, kind):
    assert rt.abi_info()["allocation_probe"] == 1
    a, b = matrices(kind)
    ref = getattr(cpu, kind + "_gemm")(a, b)
    expected = ref.tobytes()
    cap = cpu.export_gemm_vtable(a, b, kind=kind, ref_out=ref)
    table(cap)
    owners = [weakref.ref(x) for x in (a, b, ref)]
    a.fill(0)
    b.fill(0)
    ref.fill(0)
    del a, b, ref
    assert all(owner() is None for owner in owners)
    assert cpu.device_info()["live_episodes"] == 1
    with SelkieRtSession(PLAN, tracked=True, cpu=cap) as session:
        run = session.run_ticks_batch
        calls = []

        def profile(frame, event, arg):
            if event == "call":
                calls.append(frame.f_code.co_name)

        previous = sys.getprofile()
        sys.setprofile(profile)
        try:
            batch = run(200)
        finally:
            sys.setprofile(previous)
        assert calls == []
        assert batch["all_ok"] and batch["n_ticks"] == 200
        assert batch["heap_allocs_total"] == batch["heap_allocs_max"] == 0
        assert cpu.ext.read_vtable_output(cap) == expected
        stats = cpu.ext.vtable_last_stats(cap)
        assert stats["ticks"] == 200 and stats["hw_ns"] > 0
        assert stats["parity_ok"] and not stats["closed"] and not stats["quarantined"]
        result = session.run_tick()["cpu_result"]
        assert result["checksum"] == stats["checksum"] == fnv1a(expected)
        assert result["output_tokens"] == (1,) and result["status"] == 0
        assert result["start_ns"] <= result["hw_start_ns"] < result["hw_end_ns"] <= result["end_ns"]
        assert result["hw_ms"] == pytest.approx((result["hw_end_ns"] - result["hw_start_ns"]) * 1e-6)
    report = session.close()
    assert report["all_clean"] and not report["quarantined"]
    assert report["verify_zero_u64"] == report["allocation_count"] == report["live_resources"] == 0
    engine = report["engines"]["cpu"]
    assert engine["verified_zero"] and engine["residency_detached"] and engine["clean"]
    assert engine["wiped_allocation_count"] == 4 and engine["wiped_bytes"] >= 2 * len(expected)
    status, cached = wipe(cap)
    assert status == 0 and cached.verified_zero and cached.wiped_bytes == engine["wiped_bytes"]
    assert cpu.ext.close_vtable(cap)["wiped_bytes"] == cached.wiped_bytes
    assert cpu.ext.vtable_last_stats(cap)["closed"] and cpu.device_info()["live_episodes"] == 0
    with pytest.raises(RuntimeError):
        cpu.ext.read_vtable_output(cap)


@pytest.mark.parametrize("arena", [False, True])
def test_external_close_invalidates_capsule(cpu, rt, arena):
    a, b = matrices()
    if arena:
        with cpu.open_episode() as episode:
            cap = episode.export_gemm_vtable(a, b)
            with pytest.raises(RuntimeError):
                cpu.export_gemm_vtable(a, b)
            with pytest.raises(RuntimeError):
                cpu.bf16_gemm(a, b)
        assert episode.receipt.verified_zero
    else:
        cap = cpu.export_gemm_vtable(a, b)
        first = cpu.ext.close_vtable(cap)
        assert first["verified_zero"] and first == cpu.ext.close_vtable(cap)
    status, r = wipe(cap)
    assert status == -1 and not r.verified_zero and r.quarantined
    with pytest.raises(RuntimeError):
        cpu.ext.read_vtable_output(cap)
    session = SelkieRtSession(PLAN, tracked=True, cpu=cap).open_episode()
    with pytest.raises(RuntimeError, match="quarantined"):
        session.run_tick()
    assert session.close()["quarantined"]


def test_capsule_lifetime(cpu, rt):
    with cpu.open_episode() as episode:
        cap = episode.export_gemm_vtable(*matrices())
        del cap
        gc.collect()
        assert cpu.device_info()["live_episodes"] == 0
    with cpu.open_episode() as episode:
        cap = episode.export_gemm_vtable(*matrices())
        with SelkieRtSession(PLAN, tracked=True, cpu=cap) as session:
            del cap
            assert session.run_tick()["cpu_result"]["output_tokens"] == (1,)
        assert session.close()["all_clean"]
    assert episode.receipt.verified_zero


@pytest.mark.parametrize("external", [True, False])
def test_close_between_submit_and_wait(cpu, external):
    # CFUNCTYPE releases the GIL just as the native worker does. Submit and
    # result storage are oversized, aligned and zero initialized.
    cap = cpu.export_gemm_vtable(*matrices(), engine_id="portable")
    t = table(cap)
    check = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.POINTER(Device))(t.device_info)
    submit = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_uint64))(t.submit)
    wait = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_uint64, ct.c_double, ct.c_void_p)(t.wait)
    info, ticket = Device(), ct.c_uint64()
    args, output = (ct.c_uint64 * 8)(), (ct.c_uint64 * 16)()
    assert check(t.ctx, ct.byref(info)) == 0
    assert info.engine_id == b"portable" and info.abi_version == info.live_episodes == 1
    assert submit(t.ctx, args, ct.byref(ticket)) == 0
    assert submit(t.ctx, args, ct.byref(ct.c_uint64())) != 0
    if external:
        assert cpu.ext.close_vtable(cap)["verified_zero"]
    else:
        assert wipe(cap)[0] == 0
        assert check(t.ctx, ct.byref(info)) == 0 and info.healthy and not info.quarantined
        assert info.live_episodes == info.live_models == info.live_events == info.live_iosurfaces == 0
    assert wait(t.ctx, ticket, 1000., output) != 0
    assert submit(t.ctx, args, ct.byref(ticket)) != 0
    assert wipe(cap)[0] == (-1 if external else 0)


def test_wrong_reference_quarantines_session(cpu, rt):
    a, b = matrices()
    ref = cpu.bf16_gemm(a, b)
    ref.view(np.uint8)[0, 0] ^= 1
    cap = cpu.export_gemm_vtable(a, b, ref_out=ref.tobytes())
    session = SelkieRtSession(PLAN, tracked=True, cpu=cap).open_episode()
    with pytest.raises(RuntimeError, match="quarantined"):
        session.run_ticks_batch(2)
    assert session.is_quarantined() and session.close()["quarantined"]
    assert not cpu.ext.vtable_last_stats(cap)["parity_ok"]
    assert cpu.device_info()["live_episodes"] == 0


def test_larger_compatible_table(cpu, rt):
    class Extended(Table):
        _fields_ = [("extension", ct.c_uint64)]

    owner = cpu.export_gemm_vtable(*matrices())
    extended = Extended()
    ct.memmove(ct.addressof(extended), ct.addressof(table(owner)), ct.sizeof(Table))
    extended.struct_size = ct.sizeof(Extended)
    extended.flags = 7
    extended.extension = 123
    new = ct.PYFUNCTYPE(ct.py_object, ct.c_void_p, ct.c_char_p, ct.c_void_p)(
        ("PyCapsule_New", ct.pythonapi))
    cap = new(ct.addressof(extended), NAME, None)
    assert table(cap).struct_size > ct.sizeof(Table)
    with SelkieRtSession(PLAN, tracked=True, cpu=cap) as session:
        assert session.run_tick()["cpu_result"]["status"] == 0
    assert extended.flags == (1 << 63) | 7 and extended.extension == 123


def test_exclusive_across_runtime_builds(cpu, rt):
    cap = cpu.export_gemm_vtable(*matrices())
    with SelkieRtSession(PLAN, tracked=True, cpu=cap) as session:
        for tracked in (True, False):
            with pytest.raises(ValueError, match="engine vtable already bound"):
                SelkieRtSession(PLAN, tracked=tracked, cpu=cap)
        assert session.run_tick()["cpu_result"]["status"] == 0
    with pytest.raises(ValueError, match="engine vtable already bound"):
        SelkieRtSession(PLAN, cpu=cap)


def test_independent_engine_receipts(cpu, rt):
    with SelkieRtSession(PLAN, tracked=True, cpu=cpu.export_gemm_vtable(*matrices())) as first, \
            SelkieRtSession(PLAN, tracked=True, cpu=cpu.export_gemm_vtable(*matrices())) as second:
        assert cpu.device_info()["live_episodes"] == 2
        first.run_tick()
        assert first.close()["all_clean"]
        assert cpu.device_info()["live_episodes"] == 1
        assert second.run_tick()["cpu_result"]["status"] == 0
    assert second.close()["all_clean"] and cpu.device_info()["live_episodes"] == 0


@pytest.mark.skipif(sys.platform != "linux", reason="Linux fork lifecycle")
def test_inherited_session_abandoned(cpu, rt):
    cap = cpu.export_gemm_vtable(*matrices())
    session = rt.Session(PLAN.to_binary(), cpu=cap)
    session.open_episode()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        child = os.fork()
    if not child:
        signal.alarm(5)
        try:
            for name in ("run_tick", "close", "is_closed"):
                try:
                    getattr(session, name)()
                except RuntimeError:
                    continue
                os._exit(1)
            del session, cap
            gc.collect()
        except BaseException:
            os._exit(2)
        os._exit(0)
    try:
        assert os.waitpid(child, 0)[1] == 0
        assert session.run_tick()["cpu_result"]["status"] == 0
    finally:
        assert session.close()["all_clean"]


def test_native_wait_races_external_close(cpu):
    # Race the actual GIL-free callback with Python close. Either operation may
    # win the native mutex, but both must return and the receipt must be final.
    for _ in range(12):
        cap = cpu.export_gemm_vtable(*matrices())
        t = table(cap)
        submit = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_uint64))(t.submit)
        wait = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_uint64, ct.c_double, ct.c_void_p)(t.wait)
        ticket, output = ct.c_uint64(), (ct.c_uint64 * 16)()
        assert submit(t.ctx, (ct.c_uint64 * 8)(), ct.byref(ticket)) == 0
        gate = Barrier(2, timeout=5)
        result = {}

        def run():
            gate.wait()
            result["wait"] = wait(t.ctx, ticket, 5000., output)

        def close():
            gate.wait()
            result["receipt"] = cpu.ext.close_vtable(cap)

        threads = [Thread(target=fn, daemon=True) for fn in (run, close)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
            assert not thread.is_alive()
        assert result["receipt"]["clean"] and result["wait"] in (0, -1)
        assert cpu.ext.vtable_last_stats(cap)["ticks"] == int(result["wait"] == 0)
        assert wipe(cap)[0] == -1


def test_quarantine_blocks_native_export_and_submit(cpu, rt):
    panel = np.zeros((1, 2, 32, 2), np.uint16)
    cap = cpu.ext.export_gemm_vtable(0, panel, panel, 4)
    session = SelkieRtSession(PLAN, tracked=True, cpu=cap).open_episode()
    try:
        with cpu.open_episode() as episode:
            episode.allocate(32)
            episode.inject_wipe_fault_for_test()
        assert cpu.quarantined
        with pytest.raises(RuntimeError):
            cpu.ext.export_gemm_vtable(0, panel, panel, 4)
        with pytest.raises(RuntimeError):
            cpu.ext.read_vtable_output(cap)
        with pytest.raises(RuntimeError, match="quarantined"):
            session.run_tick()
        assert session.close()["quarantined"]
        assert cpu.ext.vtable_last_stats(cap)["ticks"] == 0
    finally:
        session.close()
        cpu.reset_quarantine_for_test()


def test_invalid_panels(cpu):
    panel = np.zeros((1, 2, 32, 2), np.uint16)
    for kind, a, k, kw in [(0, panel, 0, {}), (0, panel, 5, {}), (1, panel, 4, {}),
                          (0, panel[:, :, :31], 4, {}), (0, panel, 4, {"workers": -1}),
                          (0, panel, 4, {"ref_out": b"x"}), (0, panel, 4, {"engine_id": "a"*64})]:
        with pytest.raises((ValueError, BufferError)):
            cpu.ext.export_gemm_vtable(kind, a, panel, k, **kw)
    assert cpu.device_info()["live_episodes"] == 0


def test_abi_rejection(rt):
    new = ct.PYFUNCTYPE(ct.py_object, ct.c_void_p, ct.c_char_p, ct.c_void_p)(
        ("PyCapsule_New", ct.pythonapi))
    with pytest.raises(ValueError):
        new(None, NAME, None)
    owner = rt.create_mock_engine_vtable("cpu", 0)
    pointer = ct.PYFUNCTYPE(ct.c_void_p, ct.py_object, ct.c_char_p)(
        ("PyCapsule_GetPointer", ct.pythonapi))
    valid = Table.from_address(pointer(owner, NAME))
    with pytest.raises(ValueError):
        rt.Session(PLAN.to_binary(), cpu=new(ct.addressof(valid), b"wrong.name", None))
    for field, value in (("abi_version", 2), ("struct_size", ct.sizeof(Table)-1),
                         ("submit", None), ("wait", None), ("wipe_and_verify", None),
                         ("device_info", None)):
        bad = Table.from_buffer_copy(valid)
        setattr(bad, field, value)
        with pytest.raises(ValueError, match="invalid engine table"):
            rt.Session(PLAN.to_binary(), cpu=new(ct.addressof(bad), NAME, None))


def test_bridge_wrapper_excludes_python_and_keeps_receipt():
    ext = Mock()
    ext.device_info.return_value = dict(live_models=0, live_iosurfaces=0, live_events=0, quarantined=False)
    ext.close_bridge.return_value = dict(wiped_slots=(0, 1), verified_zero=True, verify_zero_status=0,
                                         wiped_bytes=128, allocation_count=0, wiped_allocation_count=7,
                                         residency_detached=True,
                                         temp_files_wiped=4, temp_wipe_status=0)
    with AneGpuBridge([object(), object()], mode=BridgeMode.BURST_D4_AUTONOMOUS, ext=ext) as bridge:
        output = bridge._own(bytearray(b"previous episode data"))

        def export(*args, **kwargs):
            assert not any(output) and not bridge._outputs
            return object()

        ext.export_engine_vtable.side_effect = export
        cap = bridge.export_engine_vtable([b"in"], ref_output=b"ok")
        assert bridge.vtable_last_stats(cap) is ext.vtable_last_stats.return_value
        with pytest.raises(RuntimeError):
            bridge.export_engine_vtable([b"in"])
        with pytest.raises(RuntimeError):
            bridge.run_autonomous_burst([b"in"])
        with pytest.raises(RuntimeError):
            bridge.arm_single_shot(0, b"in")
        with pytest.raises(RuntimeError):
            bridge.trigger_gpu_roundtrip(1)
    receipt = bridge.close()
    assert receipt is bridge.receipt and receipt.verified_zero
    assert receipt.temp_files_wiped == 4 and receipt.temp_wipe_status == 0
    assert receipt.wiped_slots == (0, 1) and receipt.wiped_bytes == 128
    assert receipt.allocation_count == 0 and receipt.wiped_allocation_count == 7
    ext.export_engine_vtable.assert_called_once()
    ext.close_bridge.assert_called_once()
    ext.run_autonomous_burst.assert_not_called()


@pytest.mark.parametrize("prior_failure", [False, True])
def test_bridge_failed_output_wipe_blocks_export(monkeypatch, prior_failure):
    ext = Mock()
    ext.device_info.return_value = dict(live_models=0, live_iosurfaces=0, live_events=0, quarantined=False)
    ext.close_bridge.return_value = dict(wiped_slots=(0,), verified_zero=True, verify_zero_status=0,
                                         wiped_bytes=64, residency_detached=True)
    bridge = AneGpuBridge([object()], mode=BridgeMode.BURST_D4_AUTONOMOUS, ext=ext)
    bridge._own(bytearray(b"old"))
    bridge._wipe_failed = prior_failure
    with monkeypatch.context() as patch:
        patch.setattr(bridge, "_wipe_outputs", lambda: prior_failure)
        with pytest.raises(RuntimeError):
            bridge.export_engine_vtable([b"in"])
    ext.export_engine_vtable.assert_not_called()
    assert bridge._wipe_failed
    with pytest.raises(RuntimeError):
        bridge.close()


def test_metal_concurrent_close():
    ext = Mock()
    ep = MultiCbEpisodeSession(ext, object())
    started, release = Event(), Event()
    receipts = []

    def finish(_):
        started.set()
        assert release.wait(5)
        return dict(verified_zero=True, verify_zero_status=0, wiped_bytes=64, allocation_count=0,
                    residency_detached=True, quarantine_triggered=False, live_episodes=0)

    ext.close_episode.side_effect = finish
    threads = [Thread(target=lambda: receipts.append(ep.close()), daemon=True) for _ in range(2)]
    threads[0].start()
    assert started.wait(5)
    threads[1].start()
    release.set()
    for thread in threads:
        thread.join(5)
        assert not thread.is_alive()
    assert len(receipts) == 2 and receipts[0] is receipts[1]
    ext.close_episode.assert_called_once()


def test_metal_wrapper_keeps_native_timing_and_receipt():
    ext = Mock()
    ep = MultiCbEpisodeSession(ext, object(), mutable_bytes=128)
    ext.close_episode.return_value = dict(verified_zero=True, verify_zero_status=0, wiped_bytes=128,
                                           allocation_count=0, residency_detached=True,
                                           quarantine_triggered=False, live_episodes=0)
    assert ep.export_engine_vtable(ref_a=b"a", ref_b=b"b") is ext.export_engine_vtable.return_value
    first = ep.close()
    assert first.verified_zero and first is ep.close()
    assert ep.vtable_last_timing() is ext.vtable_last_timing.return_value
    ext.close_episode.assert_called_once()
    with pytest.raises(RuntimeError):
        ep.export_engine_vtable()


def test_warning_clean_cpu():
    root = BACKENDS / "cpu_sme"
    assert "[[maybe_unused]] const bool fast_;" in (root / "hot_pool.h").read_text()
    compilers = {Path(path).resolve() for c in ("c++", "g++", "clang++") if (path := shutil.which(c))}
    assert compilers

    def check(compiler):
        subprocess.run([compiler, "-std=c++20", "-pthread", "-DSELKIE_PORTABLE", "-Wall", "-Wextra",
                        "-Werror", "-fsyntax-only", "-I" + sysconfig.get_path("include"),
                        root / "ext.cpp", root / "portable_kernels.cpp"], check=True)

    with ThreadPoolExecutor(max_workers=len(compilers)) as pool:
        list(pool.map(check, sorted(compilers)))


@pytest.mark.skipif(sys.platform != "linux", reason="ELF local symbol binding")
def test_cpu_and_runtime_share_allocation_counter():
    # The tracked runtime binds operator new locally. Link both extension
    # entry points into one image so CPU allocations are counted as well.
    root = BACKENDS / "cpu_sme"
    with tempfile.TemporaryDirectory() as tmp:
        image = Path(tmp) / "combined.so"
        sources = (root / "ext.cpp", root / "portable_kernels.cpp", BACKENDS / "selkie_rt/selkie_rt_ext.cpp")

        def compile_object(source):
            obj = image.parent / (source.stem + ".o")
            subprocess.run(["g++", "-std=c++20", "-fPIC", "-pthread", "-O2",
                            "-Wall", "-Wextra", "-Werror", "-DSELKIE_PORTABLE",
                            "-DSELKIE_RT_COUNT_ALLOCS", "-I" + sysconfig.get_path("include"),
                            "-c", source, "-o", obj], check=True)
            return obj

        with ThreadPoolExecutor(max_workers=len(sources)) as pool:
            objects = list(pool.map(compile_object, sources))
        subprocess.run(["g++", "-shared", "-pthread", "-Wl,-Bsymbolic-functions",
                        *objects, "-o", image], check=True)

        def load(name):
            spec = importlib.util.spec_from_file_location(name, image)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module

        native = load("_selkie_cpu_sme")
        runtime = load("_selkie_rt")
        assert runtime.abi_info()["allocation_probe"] == 1
        panel = np.zeros((1, 2, 32, 2), np.uint16)
        cap = native.export_gemm_vtable(0, panel, panel, 4, ref_out=bytes(32*32*4))
        session = runtime.Session(PLAN.to_binary(), cpu=cap)
        session.open_episode()
        try:
            batch = session.run_ticks_batch(200)
            assert batch["heap_allocs_total"] == batch["heap_allocs_max"] == 0
        finally:
            assert session.close()["all_clean"]


@pytest.mark.parametrize("file,names,helpers", [
    ("cpu_sme/ext.cpp", "cpu_submit cpu_wait cpu_wipe_and_verify cpu_device_info cpu_destroy_ctx", ""),
    ("metal4/multi_cb_ext.cpp", "metal_submit metal_wait metal_wipe metal_info metal_destroy",
     "with_engine encode_arm submit_pair_nogil commit_nogil fence_nogil drain_nogil close_episode_nogil "
     "wait_event_nogil wait_feedback_nogil quarantine_nogil"),
    ("apple_ane/gpu_bridge_ext.cpp", "submit wait wipe_and_verify device_info destroy_ctx",
     "nativeCall prearm_nogil submit_raw consume_raw drain_nogil burst close_nogil unload_nogil"),
])
def test_native_callback_contract(file, names, helpers):
    source = (BACKENDS / file).read_text()
    assert '#include "../selkie_rt/rt_engine_vtable.h"' in source
    assert "SELKIE_RT_VTABLE_CAPSULE_NAME" in source and "PyCapsule_New(" in source
    for name in names.split() + helpers.split():
        qualifier = "noexcept" if name in names.split() else "(?:noexcept)?"
        signature = rf"\b(?:int32_t|uint64_t|void|bool)\s+{name}\s*\([^;{{}}]*?\)\s*{qualifier}\s*\{{"
        definition = re.search(signature, source)
        assert definition, name
        start = definition.end()
        depth = 1
        for brace in re.finditer("[{}]", source[start:]):
            depth += 1 if brace.group() == "{" else -1
            if depth == 0:
                break
        assert depth == 0
        body = source[start:start + brace.start()]
        assert not re.search(r"GilRelease|ReleaseGil|PyEval_|PyGILState_|\bPy\w+\s*\(", body)
        if name.endswith(("submit", "wait")) or name in helpers.split():
            assert not re.search(r"\bnew\b|\b(?:make_shared|make_unique|vector|map)\b|\.(?:push_back|emplace)\(", body)
