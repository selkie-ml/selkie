"""Portable MIL package tests and live Neural Engine correctness and isolation checks."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
from dataclasses import replace
import hashlib
from pathlib import Path
import platform
import shutil
from statistics import median
import struct
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
import threading
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.apple_ane import AppleAneRunner, apple_ane_available
from selkie.backends.apple_ane.build_ext import load_apple_ane_ext
from selkie.backends.apple_ane.mil_emit import (
    emit_linear_chain, emit_sharded_pair, emit_swiglu_block,
)
from selkie.backends.apple_ane.mil_verify import eval_mil_numpy, verify_package
from selkie.backends.apple_ane.weight_pack import pack_weights, unpack_weights
from selkie.backends.base import EpisodeBindings


def _weights(rng, *dims):
    return [(rng.standard_normal((out, inp), dtype=np.float32) / np.sqrt(inp)).astype(np.float16)
            for inp, out in zip(dims, dims[1:])]


def _input(rng, shape):
    return (rng.standard_normal(shape, dtype=np.float32) * 0.25).astype(np.float16)


def _linear(weights, x, biases=None):
    y = x[0, :, 0].astype(np.float32)
    for i, w in enumerate(weights):
        y = w.astype(np.float32) @ y
        if biases is not None:
            y += biases[i][:, None]
    return y[None, :, None, :]


def _swiglu(rng):
    gate, down = _weights(rng, 128, 256, 128)
    up, = _weights(rng, 128, 256)
    return gate, up, down


def _check_package(artifact):
    report = verify_package(artifact)
    assert report["input_shape"] == artifact.input_shape
    assert report["output_shape"] == artifact.output_shape
    assert report["chunk_count"] == len(artifact.chunks)
    assert report["op_count"] == len(artifact.ops)
    assert report["max_op_sram_bytes"] == artifact.max_op_sram_bytes
    assert report["sram_spilled"] is False
    digest = hashlib.sha256(artifact.mil_text.encode())
    digest.update(artifact.weight_blob)
    assert report["digest_sha256"] == artifact.digest_sha256 == digest.hexdigest()


@pytest.mark.parametrize("layers", [1, 4, 12])
def test_weight_chunks_roundtrip(layers):
    rng = np.random.default_rng(1)
    tensors = [(f"w{i}", _input(rng, (7 + i, 13))) for i in range(layers)]
    blob, entries = pack_weights(tensors)
    assert isinstance(blob, bytes)
    assert struct.unpack_from("<II", blob) == (layers, 2)
    offset = 64
    for (name, src), entry, (parsed, value) in zip(tensors, entries, unpack_weights(blob), strict=True):
        assert parsed == entry
        assert (entry.name, entry.shape) == (name, src.shape)
        assert (entry.chunk_offset, entry.data_offset, entry.data_bytes) == (offset, offset + 64, src.nbytes)
        assert struct.unpack_from("<IIQQ", blob, offset) == (0xDEADBEEF, 1, src.nbytes, offset + 64)
        assert value.dtype == np.float16 and not value.flags.writeable
        np.testing.assert_array_equal(value, src)
        offset = (entry.data_offset + src.nbytes + 63) & ~63
    assert offset == len(blob)


def test_weight_conversion_and_corruption():
    w = np.arange(35, dtype=np.float32).reshape(5, 7)
    blob, (first, second) = pack_weights([("a", w), ("b", w.T)])
    np.testing.assert_array_equal(unpack_weights(blob)[1][1], w.T.astype(np.float16))
    for pos, fmt, value in (
        (first.chunk_offset, "<I", 0),                 # sentinel
        (first.chunk_offset + 4, "<I", 2),             # dtype
        (first.chunk_offset + 8, "<Q", len(blob)),     # out of bounds
        (second.chunk_offset + 16, "<Q", first.data_offset),
        (first.data_offset, "<e", float("nan")),
        (second.data_offset, "<e", float("inf")),
        (first.data_offset + first.data_bytes, "<B", 1),
    ):
        damaged = bytearray(blob)
        struct.pack_into(fmt, damaged, pos, value)
        with pytest.raises(ValueError):
            unpack_weights(bytes(damaged))
    for damaged in (blob[:30], blob[:-1], blob + bytes(64)):
        with pytest.raises(ValueError):
            unpack_weights(damaged)
    for bad in (w.astype(np.complex64), np.full_like(w, np.inf), np.full_like(w, np.nan)):
        with pytest.raises(ValueError):
            pack_weights([("bad", bad)])


@pytest.mark.parametrize("layers", [1, 4, 12])
@pytest.mark.parametrize("bias", [False, True])
def test_linear_chain(layers, bias):
    rng = np.random.default_rng(2)
    dims = [64, *([96, 128, 64] * 4)[:layers]]
    weights = _weights(rng, *dims)
    biases = [_input(rng, (d,)) for d in dims[1:]] if bias else None
    artifact = emit_linear_chain(weights, spatial=64, biases=biases)
    _check_package(artifact)
    assert artifact.input_shape == (1, dims[0], 1, 64)
    assert artifact.output_shape == (1, dims[-1], 1, 64)
    assert artifact.spatial_bucket == 64
    x = _input(rng, artifact.input_shape)
    np.testing.assert_allclose(eval_mil_numpy(artifact, x), _linear(weights, x, biases),
                               atol=5e-3, rtol=5e-3)


def test_fused_swiglu():
    rng = np.random.default_rng(3)
    gate, up, down = _swiglu(rng)
    artifact = emit_swiglu_block(gate, up, down)
    _check_package(artifact)
    x = _input(rng, artifact.input_shape)
    g = _linear([gate], x)
    hidden = g / (1 + np.exp(-g)) * _linear([up], x)
    np.testing.assert_allclose(eval_mil_numpy(artifact, x), _linear([down], hidden),
                               atol=5e-4, rtol=5e-3)


def test_large_projection_sram_tiling():
    rng = np.random.default_rng(4)
    # Bound temporary FP32 allocations while exercising the actual 112 MiB projection.
    w = np.empty((14336, 4096), dtype=np.float16)
    x = _input(rng, (1, 4096, 1, 32))
    expected = np.empty((1, len(w), 1, 32), np.float32)
    for start in range(0, len(w), 512):
        block = w[start:start + 512]
        block[:] = rng.standard_normal(block.shape, dtype=np.float32) / 64
        expected[:, start:start + 512] = _linear([block], x)
    artifact = emit_linear_chain([w])
    _check_package(artifact)
    assert len(artifact.chunks) >= 4
    assert all(chunk.data_bytes < 24 << 20 for chunk in artifact.chunks)
    assert artifact.ops[-1].kind == "concat"
    assert not artifact.sram_spilled and 0 < artifact.max_op_sram_bytes <= 30 << 20
    assert sum(chunk.data_bytes for chunk in artifact.chunks) == w.nbytes
    np.testing.assert_allclose(eval_mil_numpy(artifact, x), expected, atol=1e-3, rtol=1e-3)


def test_configurable_sram_limit_and_invalid_inputs():
    rng = np.random.default_rng(13)
    weights = _weights(rng, 128, 512)
    biases = [_input(rng, (512,))]
    cap = 64 << 10
    artifact = emit_linear_chain(weights, biases=biases, max_op_live_bytes=cap)
    _check_package(artifact)
    assert artifact.max_op_sram_bytes <= cap
    assert len(artifact.chunks) > 2
    x = _input(rng, artifact.input_shape)
    np.testing.assert_allclose(eval_mil_numpy(artifact, x), _linear(weights, x, biases),
                               atol=1e-3, rtol=1e-3)
    for invalid in (x.astype(np.float32), x[:, :-1], np.full_like(x, np.inf)):
        with pytest.raises(ValueError):
            eval_mil_numpy(artifact, invalid)
    with pytest.raises(ValueError):
        emit_linear_chain(weights, max_op_live_bytes=1)
    with pytest.raises(ValueError):
        emit_linear_chain(weights * 2)
    with pytest.raises(ValueError):
        emit_linear_chain(weights, biases=[biases[0][:-1]])


@pytest.mark.parametrize("mode,axis", [("cout", 1), ("spatial", 3)])
def test_reconstruct_shards(mode, axis):
    rng = np.random.default_rng(5)
    weights = _weights(rng, 64, 128, 256)
    x = _input(rng, (1, 64, 1, 64))
    pair = emit_sharded_pair(weights, spatial=64 if axis == 1 else 32, shard_mode=mode)
    assert len(pair) == 2
    pieces = []
    for artifact, part in zip(pair, [x, x] if axis == 1 else np.split(x, 2, axis=3), strict=True):
        _check_package(artifact)
        assert artifact.input_shape == part.shape
        pieces.append(eval_mil_numpy(artifact, np.ascontiguousarray(part)))
    np.testing.assert_allclose(np.concatenate(pieces, axis=axis), _linear(weights, x),
                               atol=1e-3, rtol=1e-3)


def test_reject_corrupt_mil():
    artifact = emit_linear_chain(_weights(np.random.default_rng(6), 64, 128))
    for old, new in (("program(1.3)", "program(1.2)"), ("main<ios18>", "main<ios17>"),
                     ("{\n    func", "    func"), ("conv(", "add("),
                     ("uint64(64)", "uint64(128)"), ("[1, 128, 1, 32]", "[1, 64, 1, 32]"),
                     ("x = x)", "x = missing)"), ("weights/weight.bin", "weights/other.bin")):
        bad = artifact.mil_text.replace(old, new, 1)
        assert bad != artifact.mil_text
        digest = hashlib.sha256(bad.encode() + artifact.weight_blob).hexdigest()
        with pytest.raises(ValueError):
            verify_package(replace(artifact, mil_text=bad, digest_sha256=digest))
    duplicate = artifact.mil_text.replace("v0", "x")
    digest = hashlib.sha256(duplicate.encode() + artifact.weight_blob).hexdigest()
    with pytest.raises(ValueError, match="duplicate"):
        verify_package(replace(artifact, mil_text=duplicate, digest_sha256=digest))
    for damaged in (
        replace(artifact, digest_sha256="0" * 64),
        replace(artifact, chunks=()),
        replace(artifact, ops=()),
        replace(artifact, output_shape=artifact.input_shape),
        replace(artifact, max_op_sram_bytes=0),
    ):
        with pytest.raises(ValueError):
            verify_package(damaged)


@pytest.mark.parametrize("width", [1, 16, 31, 33, 48])
def test_reject_unaligned_spatial_width(width):
    weights = [np.eye(64, dtype=np.float16)]
    with pytest.raises(ValueError, match="spatial"):
        emit_linear_chain(weights, spatial=width)


def test_verify_rejects_self_consistent_unaligned_package():
    a = emit_linear_chain([np.eye(64, dtype=np.float16)])
    shape = (1, 64, 1, 16)
    text = a.mil_text.replace(str(list(a.input_shape)), str(list(shape)))
    bad = replace(a, input_shape=shape, output_shape=shape, spatial_bucket=16, mil_text=text,
                  ops=(replace(a.ops[0], out_shape=shape),), max_op_sram_bytes=2*(64*64 + 2*64*16),
                  digest_sha256=hashlib.sha256(text.encode() + a.weight_blob).hexdigest())
    with pytest.raises(ValueError, match="spatial"):
        verify_package(bad)


@pytest.mark.parametrize("field", ["input_shape", "output_shape"])
@pytest.mark.parametrize("dim", [True, 1., np.int64(1)])
def test_verify_rejects_non_integer_shape_metadata(field, dim):
    a = emit_linear_chain([np.eye(64, dtype=np.float16)])
    with pytest.raises(ValueError, match="shape"):
        verify_package(replace(a, **{field: (dim, *getattr(a, field)[1:])}))


@pytest.mark.skipif(sys.platform != "darwin" or platform.machine() != "arm64"
                    or int(platform.mac_ver()[0].split(".")[0] or 0) < 15,
                    reason="requires arm64 macOS 15+")
def test_darwin_extension_builds_on_supported_macos():
    # Device discovery treats compilation errors as hardware unavailability.
    assert load_apple_ane_ext() is not None


live = pytest.mark.skipif(not apple_ane_available(), reason="Apple Neural Engine unavailable")


def test_runner_contracts_before_device_access():
    from selkie.backends.apple_ane import AppleAneProbeDriver
    from selkie.backends.base import RoundRunner
    from selkie.probe import ProbeDriver

    runner = AppleAneRunner(depth=3, ext=object())
    assert isinstance(runner, RoundRunner)
    assert isinstance(AppleAneProbeDriver(), ProbeDriver)
    artifact = emit_linear_chain(_weights(np.random.default_rng(14), 64, 128))
    with pytest.raises(ValueError, match="digest"):
        runner.compile_artifact(replace(artifact, digest_sha256=""))
    with pytest.raises(ValueError, match="duplicate"):
        runner.compile_buckets((artifact, artifact))
    order = []

    def measure(v):
        order.append(v)
        return float(v)

    assert runner.benchmark_abba(lambda: measure(1), lambda: measure(2), blocks=2) == (1., 2.)
    assert order == [1, 2, 2, 1, 2, 1, 1, 2]


def _parity(outputs, expected, *, tol_abs=5e-3, tol_rel=5e-3):
    """Compare every element, norm and projection onto each reference independently."""
    assert len(outputs) == len(expected) > 0
    for actual, ref in zip(outputs, expected, strict=True):
        assert actual.shape == ref.shape and actual.dtype == np.float16
    y = np.asarray(outputs, np.float32).reshape(len(outputs), -1)
    ref = np.asarray(expected, np.float32).reshape(len(outputs), -1)
    delta = y - ref
    max_abs = float(np.max(np.abs(delta)))
    norm_sq = np.sum(ref * ref, axis=1, dtype=np.float64)
    assert np.all(norm_sq > 0)
    rel_l2 = float(np.sqrt(np.max(np.sum(delta * delta, axis=1, dtype=np.float64) / norm_sq)))
    dots = np.sum(y * ref, axis=1, dtype=np.float64)
    dot_match = bool(np.allclose(dots, norm_sq, rtol=max(5e-3, tol_rel), atol=0))
    assert max_abs <= tol_abs and rel_l2 <= tol_rel and dot_match, (max_abs, rel_l2, dot_match)
    return max_abs, rel_l2, dot_match


def _check_wipe(receipt):
    assert receipt.verified_zero is True and receipt.verify_zero_status == 0
    assert receipt.residency_detached and not receipt.quarantine_triggered
    assert receipt.wiped_bytes > 0 and receipt.slot_count > 0
    assert receipt.live_iosurfaces == 0


def _unload(runner, compiled):
    info = runner.unload(compiled)
    assert info["live_models"] == info["live_iosurfaces"] == 0


@contextmanager
def _episode(runner, compiled):
    try:
        with runner.open_episode(compiled, EpisodeBindings()) as session:
            yield session
        _check_wipe(session.receipt)
    finally:
        _unload(runner, compiled)


@pytest.fixture
def stub_episode():
    artifact = emit_linear_chain([np.eye(128, dtype=np.float16)])
    x = np.ones(artifact.input_shape, np.float16)
    ext = SimpleNamespace(
        compile_program=lambda *args: object(),
        unload_program=lambda program: None,
        device_info=lambda: dict(live_models=0, live_iosurfaces=0),
        open_episode=lambda *args: object(),
        submit_async=lambda ep, lane, x: 1,
        close_episode=lambda ep: dict(
            wiped_slots=(0,), verified_zero=True, verify_zero_status=0, wiped_bytes=x.nbytes,
            residency_detached=True, quarantine_triggered=False, live_models=1, live_iosurfaces=0),
    )
    runner = AppleAneRunner(ext=ext)
    with _episode(runner, runner.compile_artifact(artifact)) as session:
        yield session, x


def test_failed_native_wait_expires_only_its_ticket(stub_episode):
    session, x = stub_episode
    ext = session.runner.ext
    ext.submit_async = lambda *args: session._sequence + 1

    def wait(ep, ticket):
        if ticket == 1:
            raise RuntimeError("completion failed")
        return x.copy(), 10.

    ext.wait_async = wait
    failed, other = [session.submit(x.shape[-1], x.tobytes(), sync=False) for _ in range(2)]
    with pytest.raises(RuntimeError, match="completion failed"):
        session.wait(failed)
    with pytest.raises(ValueError, match="expired"):
        session.wait(failed)
    assert session.wait(other).ticket.completed
    assert session.read_output().tobytes() == x.tobytes()
    assert session.submit(x.shape[-1], x.tobytes()).completed


@pytest.fixture(scope="module")
def native_checks():
    """Exercise native ownership and buffer checks with CPU stand-ins for Apple APIs."""
    compiler = shutil.which("c++")
    include = Path(sysconfig.get_path("include"))
    if not compiler or not (include / "Python.h").exists() or sys.platform == "win32":
        pytest.skip("requires a C++ compiler and CPython headers")
    src = (Path(__file__).parents[1] / "backends/apple_ane/ane_runtime.cpp").read_text()

    def part(start, end):
        i = src.index(start)
        return src[i:src.index(end, i)]

    code = r"""
#include <Python.h>
#include <chrono>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>
using namespace std::chrono;
using Clock = steady_clock;
using std::runtime_error, std::string, std::vector;
using id = void*;
using IOSurfaceRef = unsigned char*;
using IOSurfaceLockOptions = int;
using dispatch_queue_t = int;
constexpr auto nil = nullptr;
constexpr int kIOSurfaceLockReadOnly = 1;
constexpr auto timeout = milliseconds(5000);
static bool quarantined, failLock, failCopy;
static int unsafeReleases, fences;
static size_t liveSurfaces;
static uint64_t sequence;
int IOSurfaceLock(IOSurfaceRef, int flags, void*) { return failLock || (flags && failCopy); }
int IOSurfaceUnlock(IOSurfaceRef, int, void*) { return 0; }
size_t IOSurfaceGetAllocSize(IOSurfaceRef) { return 64; }
void* IOSurfaceGetBaseAddress(IOSurfaceRef ref) { return ref; }
void CFRelease(IOSurfaceRef ref) { unsafeReleases += !!ref[0]; delete[] ref; }
#define memset_s(p, n, v, s) (memset(p, v, s), 0)
void requireHealthy() { if (quarantined) throw runtime_error("quarantine"); }
template<typename F> void attemptCleanup(F f) { try { f(); } catch (...) { quarantined = true; } }
""" + part("struct Decref", "template<typename Fn>") + r"""
struct AneProgram { Shape input{1,32}, output{1,32}; int users = 1; };
using Program = std::shared_ptr<AneProgram>;
""" + part("struct Surface {", "    void allocate") + r"""
    Surface() : ref(new uint8_t[64]()), count(64) { ++liveSurfaces; }
""" + part("    void copy(", "// The handler") + r"""
struct Flight { std::mutex mutex; string error; };
""" + part("struct Slot {", "    Slot(AneProgram") + r"""
    Slot(AneProgram *program) : p(program) {}
    void submit(int, void *input) {
        inSurf.copy(input, true);
        flight = std::make_shared<Flight>();
        state = SUBMITTED;
    }
    void fence(Clock::time_point) { ++fences; state = DEVICE_DONE; }
""" + part("    double consume(", "    AneEpisode(PyObject") + r"""
    AneEpisode() : queues{}, depth(2), scrub(false) {
        lanes.push_back(std::make_shared<AneProgram>());
        for (int i = 0; i < depth; ++i) slots.push_back(std::make_unique<Slot>(lanes[0].get()));
    }
""" + part("    Slot &acquire(", "AneEpisode &episode(") + r"""
AneEpisode *current;
AneEpisode &episode(PyObject *) { return *current; }
""" + part("PyObject *submitAsync(", "PyObject *testWipeFault(") + r"""
extern "C" int check(int mode, PyObject *obj) {
    quarantined = failLock = false;
    failCopy = mode == 4 || mode == 5;
    fences = unsafeReleases = 0;
    auto ep = std::make_shared<AneEpisode>();
    current = ep.get();
    if (mode == 0) {
        ep->slots[0]->inSurf.ref[0] = 1;
        failLock = true;
        ep->close();
        bool retained = quarantined && !ep->verified && ep->slots[0]->inSurf.ref;
        failLock = false;
        ep.reset();
        return retained && !unsafeReleases && !liveSurfaces;
    }
    if (mode == 1) {
        try { Shape::parse(obj); } catch (const runtime_error &) { PyErr_Clear(); return 1; }
        return 0;
    }
    Ref args(Py_BuildValue("(OOi)", Py_None, obj, 2));
    if (mode == 5) {
        ep->lanes.push_back(std::make_shared<AneProgram>());
        ep->slots.push_back(std::make_unique<Slot>(ep->lanes.back().get()));
        args.reset(Py_BuildValue("(OO)", Py_None, PyList_GetItem(obj, 0)));
    }
    try {
        Ref result(mode == 5 ? dualSharded(args.get()) : pipeline(args.get(), nullptr));
        return mode == 2 && result && fences == 2;
    } catch (const runtime_error &) {
        PyErr_Clear();
        for (auto &slot : ep->slots) if (slot->state != Slot::FREE) return 0;
        return mode >= 3 && fences == PyList_Size(obj) - (mode == 3) && !quarantined;
    }
}
"""
    flags = ["-undefined", "dynamic_lookup"] if sys.platform == "darwin" else []
    with TemporaryDirectory(prefix="native_ane_") as tmp:
        library = Path(tmp) / "check.so"
        subprocess.run([compiler, "-std=c++20", "-fPIC", "-shared", *flags, "-I", str(include),
                        "-x", "c++", "-", "-o", str(library)], input=code, text=True, check=True)
        check = ctypes.PyDLL(str(library)).check
        check.argtypes = (ctypes.c_int, ctypes.py_object)
        yield check


def test_native_scrub_retains_surface_after_lock_failure(native_checks):
    assert native_checks(0, None)


@pytest.mark.parametrize("shape", [(1, 1, 1, 16), (True, 1, 1, 32), (1, np.int64(1), 1, 32)])
def test_native_shape_rejects_invalid_dimensions(native_checks, shape):
    assert native_checks(1, shape)


def test_native_batch_accepts_native_endian_fp16(native_checks):
    x = np.ndarray((1, 1, 1, 32), np.float16, buffer=bytearray(65), offset=1)
    assert memoryview(x).format == "=e"
    assert native_checks(2, [x, x])


@pytest.mark.parametrize("count", [1, 2, 3])
def test_native_batch_drains_after_later_failure(native_checks, count):
    x = np.ones((1, 1, 1, 32), np.float16)
    assert native_checks(3, [x] * count + [x.astype(x.dtype.newbyteorder("S"))])


@pytest.mark.parametrize("mode", [4, 5], ids=["pipeline", "dual"])
def test_native_drains_after_output_copy_failure(native_checks, mode):
    assert native_checks(mode, [np.ones((1, 1, 1, 32), np.float16)] * 2)


@pytest.mark.parametrize("operation", ["eval_sync", "wait"])
def test_close_waits_for_output_registration(stub_episode, operation):
    session, x = stub_episode
    runner = session.runner
    output = x.copy()
    in_native = threading.Barrier(2, timeout=5)
    contended = threading.Event()
    lock = session._lock

    class ObservedLock:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                contended.set()
                assert lock.acquire(timeout=5)

        def __exit__(self, *args):
            lock.release()

    session._lock = ObservedLock()

    def complete(ep, arg):
        in_native.wait()
        # Release the result only when close has tried to take the busy lock.
        assert contended.wait(timeout=5)
        return output if operation == "eval_sync" else (output, 10.)

    def check_closed():
        assert session.closed and not session._owned and session._output is None
        assert not output.view(np.uint8).any()

    with ThreadPoolExecutor(max_workers=1) as pool:
        if operation == "eval_sync":
            runner.ext.eval_sync = complete
            future = pool.submit(runner.eval_sync, session, x)
        else:
            runner.ext.wait_async = complete
            ticket = session.submit(x.shape[-1], x.tobytes(), sync=False)
            future = pool.submit(session.wait, ticket)
        in_native.wait()
        _check_wipe(session.close())
        check_closed()
        result = future.result(timeout=5)
        if operation == "eval_sync":
            assert result is output
        else:
            assert result.ticket.completed
    check_closed()


def test_closed_session_wipes_late_output(stub_episode):
    session, x = stub_episode
    _check_wipe(session.close())
    output = x.copy()
    with pytest.raises(RuntimeError, match="^ANE episode closed$"):
        session._own(output)
    assert not output.view(np.uint8).any()
    assert not session._owned and session._output is None


@pytest.mark.parametrize("batch", [False, True])
def test_registration_failure_wipes_unpublished_outputs(stub_episode, batch):
    session, x = stub_episode
    runner = session.runner
    outputs = [x.copy() for _ in range(3 if batch else 1)]

    class FailingRegistry(list):
        def append(self, view):
            if not batch or self:
                raise MemoryError("registration failed")
            super().append(view)

    session._owned = FailingRegistry()
    runner.ext.eval_sync = lambda ep, x: outputs[0]
    runner.ext.run_async_pipeline = lambda ep, inputs, depth: (outputs, {})
    with pytest.raises(MemoryError, match="registration failed"):
        if batch:
            runner.eval_async_batch(session, [x] * len(outputs))
        else:
            runner.eval_sync(session, x)
    assert all(not y.view(np.uint8).any() for y in outputs)


@live
@pytest.mark.parametrize("layers", [1, 4])
def test_live_blob_header_comparison(layers):
    """Use the same complete reference for both encodings, including all 8192 values."""
    rng = np.random.default_rng(551)
    artifact = emit_linear_chain(_weights(rng, *([256] * (layers + 1))))
    x = _input(rng, artifact.input_shape)
    expected = eval_mil_numpy(artifact, x)
    ext = load_apple_ane_ext()
    outcomes = {}
    for count, dtype in ((1, 2), (layers, 1)):
        blob = bytearray(artifact.weight_blob)
        struct.pack_into("<I", blob, 0, count)
        for chunk in artifact.chunks:
            struct.pack_into("<I", blob, chunk.chunk_offset + 4, dtype)
        try:
            program = ext.compile_program(artifact.mil_text, bytes(blob),
                                          artifact.input_shape, artifact.output_shape)
        except RuntimeError as exc:
            outcomes[dtype] = str(exc)
            continue
        try:
            ep = ext.open_episode((program,), 1)
            try:
                actual = ext.eval_sync(ep, x)
                try:
                    outcomes[dtype] = _parity([actual], [expected])
                except AssertionError as exc:
                    outcomes[dtype] = str(exc)
                finally:
                    actual.fill(0)
            finally:
                receipt = ext.close_episode(ep)
                assert receipt["verified_zero"] and receipt["verify_zero_status"] == 0
        finally:
            ext.unload_program(program)
    print(f"Blob v2 {layers=} (count=1, dtype=2) {outcomes[2]} "
          f"(count=L, dtype=1) {outcomes[1]}")
    info = ext.device_info()
    assert info["live_models"] == info["live_iosurfaces"] == 0
    assert isinstance(outcomes[1], tuple), outcomes


@live
@pytest.mark.parametrize("kind", [1, 4, "swiglu"])
def test_live_sync(kind):
    rng = np.random.default_rng(7)
    if kind == "swiglu":
        artifact = emit_swiglu_block(*_swiglu(rng))
        # Post-RMSNorm unit-RMS activations; h17g ANE hardware sigmoid LUT
        # exhibits ~0.8% relative L2 at unit scale (0.27% at 2x scale).
        x = rng.standard_normal(artifact.input_shape, dtype=np.float32).astype(np.float16)
        tol = dict(tol_abs=2.5e-2, tol_rel=1.5e-2)
    else:
        artifact = emit_linear_chain(_weights(rng, *([128] * (kind + 1))))
        x = _input(rng, artifact.input_shape)
        tol = {}
    expected = eval_mil_numpy(artifact, x)
    runner = AppleAneRunner()
    with _episode(runner, runner.compile_artifact(artifact)) as session:
        y = runner.eval_sync(session, x)
        max_abs, rel_l2, dot_match = _parity([y], [expected], **tol)
        print(f"sync {kind=} {max_abs=} {rel_l2=} {dot_match=}")
    assert not y.view(np.uint8).any()


@live
def test_live_bridge_scrubs_shared_input_after_both_lanes_copy():
    from selkie.backends.apple_ane.gpu_bridge import BridgeMode, compile_and_arm_mil

    artifact = emit_linear_chain([np.eye(128, dtype=np.float16)])
    x = np.ones(artifact.input_shape, dtype=np.float16)
    with compile_and_arm_mil(artifact, mode=BridgeMode.BURST_D4_AUTONOMOUS) as bridge:
        outputs = bridge.run_autonomous_burst([x, x])["outputs"]
        assert len(outputs) == 2 and not x.any()
        for output in outputs:
            np.testing.assert_allclose(np.frombuffer(output, np.float16), 1., atol=5e-3)
    assert all(not any(output) for output in outputs)


@live
def test_live_dual_cout():
    rng = np.random.default_rng(8)
    weights = _weights(rng, 128, 256)
    full = emit_linear_chain(weights)
    x = _input(rng, full.input_shape)
    runner = AppleAneRunner()
    with _episode(runner, runner.compile_sharded_pair(emit_sharded_pair(weights))) as session:
        y = runner.eval_dual_sharded(session, x)
        max_abs, rel_l2, dot_match = _parity([y], [eval_mil_numpy(full, x)])
        print(f"dual Cout {max_abs=} {rel_l2=} {dot_match=}")


@live
@pytest.mark.parametrize("lanes", [1, 2])
def test_live_async_ring(lanes):
    rng = np.random.default_rng(9)
    # 24 MiB projection (3584x3584 -> 24.5 MiB FP16, SRAM-resident <28 MiB) is
    # genuinely DRAM-bound across 2 lanes (157 GB/s each), exercising real async
    # SharedEvent pipelining across D=1 vs D=4 on both 1 and 2 lanes.
    weights = _weights(rng, 3584, 3584)
    artifact = emit_linear_chain(weights)
    inputs = [_input(rng, artifact.input_shape) for _ in range(24)]
    refs = [eval_mil_numpy(artifact, x) for x in inputs]
    runner = AppleAneRunner(depth=4)
    placement = "single" if lanes == 1 else "dual_unbound"
    rates = {1: [], 4: []}
    errors = []
    compiled = (runner.compile_artifact(artifact) if lanes == 1 else
                runner.compile_sharded_pair(emit_sharded_pair(weights, shard_mode="spatial"),
                                            shard_mode="spatial"))
    with _episode(runner, compiled) as session:
        # Warm both depths, alternate order, and keep all validation outside the timer.
        for trial in range(5):
            for depth in ((1, 4) if trial % 2 == 0 else (4, 1)):
                start = perf_counter_ns()
                outputs, stats = runner.eval_async_batch(session, inputs, depth=depth)
                elapsed = perf_counter_ns() - start
                assert stats["placement"] == placement
                assert stats["depth"] == depth and stats["lanes"] == lanes
                errors.append(_parity(outputs, refs))
                if trial:
                    rates[depth].append(1e9 * len(inputs) / elapsed)
    d1, d4 = median(rates[1]), median(rates[4])
    max_abs, rel_l2, dot_match = (max(v) for v in zip(*errors))
    print(f"async {placement=} {d1=} {d4=} requests/s {max_abs=} {rel_l2=} {dot_match=}")
    assert d4 > d1, rates


@live
def test_live_repeated_load_and_episode_isolation():
    rng = np.random.default_rng(10)
    artifact = emit_linear_chain(_weights(rng, 128, 128))
    runner = AppleAneRunner()
    for cycle in range(5):
        compiled = runner.compile_buckets((artifact,))
        try:
            path = Path(runner.ext._test_model_path(compiled.handle.lanes[0].program))
            with runner.open_episode(compiled) as first:
                x = _input(rng, artifact.input_shape)
                ticket = first.submit(artifact.spatial_bucket, x.tobytes(), sync=False)
                assert first.wait(ticket).ticket.completed
                view = np.frombuffer(first.read_output(), np.float16).reshape(artifact.output_shape)
                _parity([view], [eval_mil_numpy(artifact, x)])
                # Leave work outstanding. Close must fence it before verifying the wipe.
                first.submit(artifact.spatial_bucket, x.tobytes(), sync=False)
            _check_wipe(first.receipt)
            assert not view.view(np.uint8).any()
            with runner.open_episode(compiled) as second:
                assert runner.ext._test_is_zero(second.episode_capsule)
                with pytest.raises(ValueError):
                    second.wait(ticket)
                assert not runner.eval_sync(second, np.zeros_like(x)).any()
            _check_wipe(second.receipt)
        finally:
            _unload(runner, compiled)
        assert not path.exists()
        print(f"load cycle {cycle + 1} {first.receipt=} {second.receipt=} live_models=0")


@live
def test_live_stale_native_ticket():
    rng = np.random.default_rng(11)
    artifact = emit_linear_chain(_weights(rng, 128, 128))
    runner = AppleAneRunner(depth=1)
    with _episode(runner, runner.compile_artifact(artifact)) as session:
        ep = session.episode_capsule
        x = _input(rng, artifact.input_shape)
        old = runner.ext.submit_async(ep, 0, x)
        result, wall_us = runner.ext.wait_async(ep, old)
        assert wall_us > 0
        _parity([result], [eval_mil_numpy(artifact, x)])
        result.fill(0)
        x = _input(rng, artifact.input_shape)
        current = runner.ext.submit_async(ep, 0, x)
        with pytest.raises(RuntimeError):
            runner.ext.wait_async(ep, old)
        for invalid in (current + 2**64, current - 2**64):
            with pytest.raises((OverflowError, RuntimeError)):
                runner.ext.wait_async(ep, invalid)
        result, _ = runner.ext.wait_async(ep, current)
        _parity([result], [eval_mil_numpy(artifact, x)])
        result.fill(0)


def _inject_wipe_fault():
    ext = load_apple_ane_ext()
    runner = AppleAneRunner(ext=ext)
    artifact = emit_linear_chain(_weights(np.random.default_rng(12), 128, 128))
    compiled = runner.compile_artifact(artifact)
    try:
        with pytest.raises(RuntimeError, match="quarantined"):
            with runner.open_episode(compiled) as session:
                runner.eval_sync(session, np.ones(artifact.input_shape, np.float16))
                ext._test_wipe_fault(session.episode_capsule)
        receipt = session.receipt
        assert receipt.verified_zero is False and receipt.verify_zero_status != 0
        assert receipt.quarantine_triggered and runner.quarantined
        assert ext.device_info()["quarantined"]
        with pytest.raises(RuntimeError):
            ext.open_episode((compiled.handle.lanes[0].program,), 1, False)
        print(f"forced wipe failure {receipt=}")
    finally:
        _unload(runner, compiled)


@live
def test_live_failed_wipe_quarantines_process():
    # Quarantine is irreversible. Exercise it in a fresh interpreter so test order is immaterial.
    subprocess.run([sys.executable, "-c",
                    "from selkie.tests.test_apple_ane import _inject_wipe_fault\n_inject_wipe_fault()"],
                   check=True, timeout=120, cwd=Path(__file__).resolve().parents[2])
    assert not load_apple_ane_ext().device_info()["quarantined"]
