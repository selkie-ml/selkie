"""CPU regressions for SME dispatch, ANE ownership and the prearmed bridge."""
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
from unittest.mock import Mock, patch

import numpy as np
import pytest

from selkie.backends.apple_ane import (
    emit_linear_chain, emit_swiglu_block, eval_mil_numpy, runner as ane, verify_package,
)
from selkie.backends.apple_ane.mil_emit import _Graph
from selkie.backends.base import EpisodeBindings
from selkie.backends.cpu_sme import build_ext, runner as cpu
from selkie.lower import execution_plan as ep
from selkie.tests.test_apple_ane import stub_episode
from selkie.tests.test_cpu_sme import _SME_GEMM, _SME_ZERO
from selkie.tests.test_hardening_cpu_ane import CPU, _driver, _run
from selkie.tests.test_hardening_native_audit import _bridge


ANE = Path(ane.__file__).parent
linux_cpp = pytest.mark.skipif(sys.platform != "linux" or not shutil.which("g++"),
                               reason="requires Linux g++")


def test_swiglu_large_negative_gate():
    weights = np.ones((256, 256), np.float16)
    artifact = emit_swiglu_block(weights * (-17.71875 / 256), weights, weights)
    verify_package(artifact)
    assert " = silu(" not in artifact.mil_text
    result = eval_mil_numpy(artifact, np.ones(artifact.input_shape, np.float16))
    np.testing.assert_allclose(result, -0.0234375, atol=5e-4, rtol=5e-3)

    # A valid digest must not conceal a damaged attenuation factor.
    text = artifact.mil_text.replace("fp16(-4.0)", "fp16(-2.0)")
    digest = sha256(text.encode() + artifact.weight_blob).hexdigest()
    with pytest.raises(ValueError):
        verify_package(replace(artifact, mil_text=text, digest_sha256=digest))


@pytest.mark.parametrize("prior, order", [(True, (3, 2, 1)), (False, (2, 1, 3)), (False, (1, 3, 2))])
def test_publish_latest_successful_submission(stub_episode, prior, order):
    session, x = stub_episode
    ext = session.runner.ext
    ext.submit_async = Mock(side_effect=[1, 2, 3, 4] if prior else [2, 3, 4])

    def wait(ep, ticket):
        if ticket == 4:
            raise RuntimeError("completion failed")
        return x * ticket, 10.

    ext.wait_async = wait
    if prior:
        # A previous round's output must not survive a later successful ticket.
        session.submit(32, x.tobytes())
    tickets = [session.submit(32, x.tobytes(), sync=False) for _ in order]
    for index in order:
        if index == 3:
            with pytest.raises(RuntimeError, match="completion failed"):
                session.wait(tickets[2])
        else:
            assert session.wait(tickets[index - 1]).ticket.completed
    np.testing.assert_allclose(np.frombuffer(session.read_output(), np.float16), 3, atol=1e-4)


@pytest.mark.parametrize("failure", ["ticket", "registry"])
def test_failed_registration_leaves_native_ring_reusable(stub_episode, monkeypatch, failure):
    session, x = stub_episode
    ext = session.runner.ext
    active = set()
    discarded = []

    def submit(*args):
        if active:
            raise RuntimeError("ring full")
        active.add(1)
        return 1

    def wait(ep, ticket):
        active.remove(ticket)
        discarded.append(x.copy())
        return discarded[-1], 10.

    class Full(dict):
        def __setitem__(self, key, value):
            raise MemoryError

    ext.submit_async, ext.wait_async = submit, wait
    with monkeypatch.context() as m:
        if failure == "ticket":
            m.setattr(ane, "RoundTicket", Mock(side_effect=MemoryError))
        else:
            m.setattr(session, "_pending", Full())
        with pytest.raises(MemoryError):
            session.submit(32, x.tobytes(), sync=False)
        assert not session._pending
    assert not active
    assert all(not out.any() for out in discarded)
    assert session.submit(32, x.tobytes()).completed


def test_close_wipes_without_allocating_callbacks(stub_episode):
    session, x = stub_episode
    ext = session.runner.ext
    ext.eval_sync = lambda ep, x: x.copy()
    ext.close_episode = Mock(wraps=ext.close_episode)
    outputs = [session.runner.eval_sync(session, x) for _ in range(2)]
    with patch.object(ane.ExitStack, "callback", side_effect=MemoryError):
        try:
            session.close()
        finally:
            assert all(not out.any() for out in outputs)
    ext.close_episode.assert_called_once()


def test_reject_incompatible_shards_before_native_compile():
    weights = np.eye(64, dtype=np.float16)
    left = emit_linear_chain([weights], spatial=64)
    graph = _Graph(64, 64, 30 << 20)
    graph.add("slice", (graph.conv("x", weights),), (1, 64, 1, 32),
              attrs=(("axis", 3), ("start", 0), ("end", 32)))
    right = graph.finish()
    verify_package(right)
    ext = Mock()
    with pytest.raises(ValueError):
        ane.AppleAneRunner(ext=ext).compile_sharded_pair((left, right), shard_mode="cout")
    ext.compile_program.assert_not_called()


def test_bridge_selector_can_close_before_native_trigger():
    with _bridge([bytearray(b"ok")]) as bridge:
        ticket = bridge.arm_single_shot(0, b"in")

        class Selector:
            def __bool__(self):
                # Fail promptly instead of hanging if native parsing re-enters close.
                assert bridge._lock.acquire(blocking=False)
                bridge._lock.release()
                bridge.close()
                return True

        def trigger(*args, use_m4_queue):
            bool(use_m4_queue)
            return {"output_bytes": bytearray(b"ok")}

        bridge._ext.trigger_gpu_roundtrip.side_effect = trigger
        with pytest.raises((TypeError, ValueError, RuntimeError)):
            bridge.trigger_gpu_roundtrip(ticket, use_m4_queue=Selector())
        bridge._ext.trigger_gpu_roundtrip.assert_not_called()


@pytest.mark.parametrize("name", ["ane_runtime.cpp", "gpu_bridge_ext.cpp"])
def test_ane_staging_uses_ns_temporary_directory(name):
    source = (ANE / name).read_text()
    stage = source[:source.index("stringByAppendingPathComponent:hex")]
    assert "NSTemporaryDirectory()" in stage
    assert 'getenv("TMPDIR")' not in stage


@linux_cpp
def test_bridge_method_table_is_warning_clean():
    include = Path(sysconfig.get_path("include"))
    if not (include / "Python.h").exists():
        pytest.skip("requires CPython headers")
    source = (ANE / "gpu_bridge_ext.cpp").read_text()
    start = source.index("PyMethodDef methods[]")
    table = source[start:source.index("} // namespace", start)]
    declarations = """
#include <Python.h>
enum Method {deviceInfo, compileProgram, unloadProgram, openBridge, closeBridge,
             armSingleShot, triggerGpuRoundtrip, runAutonomousBurst, shutdown};
template<auto Fn> PyObject *call(PyObject *, PyObject *);
template<auto Fn> PyObject *guard(PyObject *, PyObject *, PyObject *);
"""
    subprocess.run(["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
                    "-I", include, "-x", "c++", "-"], input=declarations + table,
                   text=True, check=True, timeout=30)


@linux_cpp
def test_native_close_scrubs_other_slots_after_uncertain_flight():
    # Exercise the real close body without Objective-C, including the case in
    # which a submitted slot moves to WAITING and then throws during close.
    src = (ANE / "ane_runtime.cpp").read_text()
    start = src.index("    void close()", src.index("struct AneEpisode :"))
    close = src[start:src.index("\n};", start)]
    with _driver(r"""
#include <cassert>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <vector>
using namespace std::chrono;
using std::runtime_error;
using Clock = steady_clock;
constexpr auto timeout = milliseconds(10);
constexpr auto nil = nullptr;
bool quarantined;
template<class F> void attemptCleanup(F f) { try { f(); } catch (...) { quarantined = true; } }
size_t IOSurfaceGetAllocSize(int) { return 64; }
struct Surface {
    int ref = 1;
    bool scrub(bool) { ref = 0; return true; }
    void release() { ref = 0; }
};
struct Slot {
    enum State { FREE, SUBMITTED, WAITING, DEVICE_DONE, SCRUBBING } state = FREE;
    Surface inSurf, outSurf;
    void *request = nil, *event = nil;
    std::shared_ptr<int> flight;
    bool fail = false;
    void fence(Clock::time_point) {
        state = WAITING;
        if (fail) throw runtime_error("uncertain");
        state = DEVICE_DONE;
    }
};
struct Lane { int users = 1; };
struct Registry { void erase(void*) {} } episodes;
struct Episode {
    int active_ops = 0;
    bool closing = false, closed = false, fault = false, verified = true;
    size_t wiped = 0;
    Slot slots_[3];
    std::vector<Slot*> slots{slots_, slots_+1, slots_+2};
    Lane lane;
    std::vector<Lane*> lanes{&lane};
    void *shared_from_this() { return this; }
""" + close + r"""
};
int main() {
    for (bool fail : {false, true}) {
        quarantined = false;
        Episode ep;
        auto &uncertain = ep.slots_[0];
        uncertain.state = fail ? Slot::SUBMITTED : Slot::WAITING;
        uncertain.fail = fail;
        ep.slots_[2].state = Slot::SUBMITTED;
        try { ep.close(); return 1; } catch (const runtime_error &) {}
        if (!quarantined || ep.verified || ep.closed || !ep.lane.users ||
            !uncertain.inSurf.ref || !uncertain.outSurf.ref)
            return 2;
        if (ep.wiped != 256 || ep.slots_[1].inSurf.ref || ep.slots_[2].outSurf.ref)
            return 3;
    }
}
""") as exe:
        _run(exe)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
def test_fallback_lock_reset_in_child():
    # Isolate the fork from pytest and any previously started native pools.
    subprocess.run([sys.executable, "-c", """
import os, signal, threading
from selkie.backends.cpu_sme import runner as cpu
cpu.load_cpu_sme_ext = lambda: None
held, release = threading.Event(), threading.Event()
def hold():
    with cpu._FALLBACK_LOCK:
        held.set()
        release.wait()
thread = threading.Thread(target=hold)
thread.start()
held.wait()
pid = os.fork()
if not pid:
    signal.alarm(2)
    with cpu.CpuSmeRunner().open_episode():
        os._exit(0)
release.set()
thread.join()
assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
"""], check=True, timeout=15)


@pytest.mark.parametrize("instruction", ["braa x8, x9", "blrabz x8", "bc.eq 0x44", "msr SVCR, xzr"])
def test_sme_control_transfers(instruction):
    asm = _SME_ZERO + _SME_GEMM.replace("24: cntw x1", "24: " + instruction)
    assert not build_ext._inspect_sme(asm)["passed"]


@pytest.mark.parametrize("body", [
    "48: smstart za\n  4c: ret",
    "48: smstart\n  4c: fmopa za0.s, p0/m, p0/m, z0.s, z1.s\n  50: smstop\n  54: ret",
])
def test_sme_helper_za_cleanup(body):
    assert not build_ext._inspect_sme(_SME_ZERO + _SME_GEMM + "\n<helper>:\n  " + body)["passed"]


def test_read_only_weight_alignment_and_isolation(monkeypatch):
    monkeypatch.setattr(cpu, "load_cpu_sme_ext", lambda: None)
    runner = cpu.CpuSmeRunner()
    storage = ep.StorageClass
    slots = (ep.BufferSlot(0, "ctrl", storage.CTRL_IO, 256),
             ep.BufferSlot(1, "out", storage.CTRL_IO, 4),
             ep.BufferSlot(2, "w", storage.WEIGHT_RO, 4, align=4096, wipe_on_exit=False))
    step = ep.EpochStep(0, False, ep.BarrierKind.NONE, (), (ep.CopyNode("copy", 2, 0, 1, 0, 4),))
    plan = ep.build_execution_plan(1, slots, (step,), (), rcb_slot=0, out_slot=1)
    data = bytearray(b"1234")
    bindings = EpisodeBindings(((2, memoryview(data).toreadonly()),))
    with runner.open_episode(runner.compile_buckets((plan,)), bindings) as session:
        snapshot = session.slots[2]
        data[:] = b"5678"
        assert snapshot.ctypes.data % 4096 == 0
        assert snapshot.tobytes() == b"1234"
        with pytest.raises(ValueError):
            snapshot.setflags(write=True)


@linux_cpp
@pytest.mark.parametrize("neon", [False, True], ids=["portable", "neon"])
def test_q4_ordered_cancellation(neon):
    flags = ["-fsanitize=address,undefined", CPU / "portable_kernels.cpp"]
    if neon:
        if platform.machine() != "aarch64" or "asimddp" not in Path("/proc/cpuinfo").read_text():
            pytest.skip("requires Arm dot product")
        flags += ["-DTEST_NEON", "-march=armv8.2-a+dotprod", CPU / "neon_moe_kernels.cpp"]
    with _driver(r"""
#include "hot_pool.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#ifdef TEST_NEON
void neon_moe(void*, int, int) noexcept;
constexpr Task moe = neon_moe;
#else
constexpr Task moe = portable_moe;
#endif
int main() {
    float x[3][320]{}, out[3][5]{}, scales[25];
    x[0][0] = 0x1p24f; x[0][1] = 1; x[0][2] = -0x1p24f;
    x[1][0] = 0x1p55f; x[1][1] = -0x1p55f; x[1][2] = 1;
    x[2][255] = 0x1p25f; x[2][256] = -0x1p25f; x[2][257] = 1;
    float expected[] = {0, 1, 0};
    int32_t ids[3]{};
    uint32_t words[200];
    std::fill_n(words, 200, 0x11111111u);
    std::fill_n(scales, 25, 1.f);
    Moe job{0, x, ids, words, scales, nullptr, nullptr, &out[0][0],
            3, 1, 5, 320, false, false, 1};
    moe(&job, 0, 1);
    for (int r = 0; r < 3; ++r) for (float val : out[r])
        if (!(std::abs(val - expected[r]) < 1e-4f)) {
            std::fprintf(stderr, "row %d expected %g got %g\n", r, expected[r], val);
            return 1;
        }
}
""", *flags) as exe:
        _run(exe)
