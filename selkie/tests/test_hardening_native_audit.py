"""CPU reproductions and scoped source contracts for the native runner audit."""

from contextlib import suppress
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from selkie.backends.apple_ane.gpu_bridge import AneGpuBridge, BridgeMode
from selkie.backends.base import CompiledBuckets
from selkie.backends.metal4 import multi_cb_runner as pair, runner
from selkie.backends.metal4.runner import Metal4EpisodeSession, Metal4Runner
from selkie.lower.execution_plan import BufferSlot, StorageClass, make_rcb


_BACKENDS = Path(__file__).resolve().parents[1] / "backends"
_ANE = (_BACKENDS / "apple_ane/gpu_bridge_ext.cpp").read_text()
_METAL = (_BACKENDS / "metal4/runner.cpp").read_text()


def _body(source, signature):
    """Restrict each native assertion to the matching brace-delimited body."""
    source = re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', "", source, flags=re.S)
    source = "".join(source.split())
    start = source.index("{", source.index("".join(signature.split())))
    depth = 1
    for i in range(start + 1, len(source)):
        depth += (source[i] == "{") - (source[i] == "}")
        if not depth:
            return source[start + 1:i]
    raise AssertionError(f"unclosed {signature}")


def _bridge(outputs, burst=False):
    ext = Mock()
    ext.arm_single_shot.return_value = 1
    ext.trigger_gpu_roundtrip.return_value = {"output_bytes": outputs[0]}
    ext.run_autonomous_burst.return_value = {"outputs": outputs}
    ext.close_bridge.return_value = dict(wiped_slots=(0,), verified_zero=True,
                                         residency_detached=True, wiped_bytes=32, verify_zero_status=0)
    ext.device_info.return_value = dict(quarantined=False, live_models=0, live_iosurfaces=0, live_events=0)
    mode = BridgeMode.BURST_D4_AUTONOMOUS if burst else BridgeMode.SINGLE_SHOT_PREARMED
    return AneGpuBridge([object()], mode=mode, ext=ext)


@pytest.mark.parametrize("path", ["burst", "trigger", "own"])
def test_registration_failure_wipes_every_published_output(monkeypatch, path):
    outputs = [bytearray(x) for x in ([b"ab", b"cd", b"ef"] if path == "burst" else [b"ab"])]
    bridge = _bridge(outputs, burst=path == "burst")
    frombuffer = np.frombuffer
    attempts = 0

    def fail_registration(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == (2 if path == "burst" else 1):
            raise MemoryError("registration")
        return frombuffer(*args, **kwargs)

    try:
        with monkeypatch.context() as patch, pytest.raises(MemoryError, match="registration"):
            patch.setattr(np, "frombuffer", fail_registration)
            if path == "burst":
                bridge.run_autonomous_burst([b"in"] * 3)
            elif path == "trigger":
                bridge.trigger_gpu_roundtrip(bridge.arm_single_shot(0, b"in"))
            else:
                bridge._own(outputs[0])
        immediate = list(map(bytes, outputs))
    finally:
        receipt = bridge.close()
    assert receipt.verified_zero and receipt.verify_zero_status == 0
    assert outputs == [bytes(2)] * len(outputs)
    assert immediate == [bytes(2)] * len(outputs)


@pytest.mark.parametrize("failure", ["fill", "verification"])
def test_python_wipe_failure_invalidates_native_receipt(failure):
    class BrokenView(np.ndarray):
        def fill(self, value):
            if failure == "fill":
                raise OSError("fill failed")
            # A silent no-op must be detected by checking the bytes after fill.

    outputs = [bytearray(b"ab"), bytearray(b"cd")]
    bridge = _bridge(outputs, burst=True)
    bridge.run_autonomous_burst([b"in"] * 2)
    bridge._outputs[0] = bridge._outputs[0].view(BrokenView)
    with pytest.raises(RuntimeError):
        bridge.close()
    assert bridge.receipt is not None and not bridge.receipt.verified_zero
    assert bridge.receipt.verify_zero_status != 0
    assert outputs[1] == bytes(2)
    with pytest.raises(RuntimeError):
        bridge.close()
    bridge._ext.close_bridge.assert_called_once()
    assert not bridge.receipt.verified_zero and bridge.receipt.verify_zero_status != 0


@pytest.fixture
def runners():
    # Recreate the first external borrow even if an earlier test installed the guard.
    original = Metal4Runner.open_episode
    original_pair_guard = pair._GUARD
    original_single_guard = getattr(runner, "_EXTERNAL_LEASE_GUARD", None)
    try:
        pair._GUARD = pair._LeaseGuard()
        runner._EXTERNAL_LEASE_GUARD = None
        slots = (BufferSlot(0, "rcb", StorageClass.CTRL_IO, 256),
                 BufferSlot(1, "out", StorageClass.CTRL_IO, 32))
        plan = SimpleNamespace(rcb_slot=0, out_slot=1, slots=slots, wipe_slots=(0, 1))
        compiled = CompiledBuckets((plan,), handle=object())
        wipe = dict(residency_detached=True, wiped_bytes=288, verify_zero_status=0,
                    allocation_count=0, quarantine_triggered=False)
        single_ext = SimpleNamespace(open_episode=Mock(return_value=object()),
                                     close_episode=Mock(return_value=dict(wipe, wipe_verified=True,
                                                                          wiped_slots=(0, 1))),
                                     is_quarantined=Mock(return_value=False))
        pair_ext = Mock()
        pair_ext.is_quarantined.return_value = False
        pair_ext.close_episode.return_value = dict(wipe, verified_zero=True, live_episodes=0)
        dual = pair.MultiCbRunner(ext=pair_ext)
        program = dual.compile_builtin()
        pair_ext.close_episode.return_value["wiped_bytes"] = program.mutable_bytes
        owner = SimpleNamespace(__dlpack__=Mock(side_effect=lambda **kw: object()))
        yield Metal4Runner(ext=single_ext), compiled, dual, program, owner
    finally:
        Metal4Runner.open_episode = original
        runner._EXTERNAL_LEASE_GUARD = original_single_guard
        pair._GUARD = original_pair_guard


def test_saved_single_method_rejects_fresh_export_during_pair(runners):
    single, compiled, dual, program, owner = runners
    saved_open = single.open_episode
    with dual.open_episode(program, {1: owner}):
        with pytest.raises(ValueError, match="alias"), saved_open(compiled, {1: owner}):
            pass
        assert owner.__dlpack__.call_count == 2
        single.ext.open_episode.assert_not_called()
    with saved_open(compiled, {1: owner}):
        pass


def test_pair_rejects_already_entered_single_generator(runners):
    single, compiled, dual, program, owner = runners
    with single.open_episode(compiled, {1: owner}):
        assert runner._EXTERNAL_LEASE_GUARD is None
        with pytest.raises(ValueError, match="pre-existing"), dual.open_episode(program, {1: owner}):
            pass
        dual.ext.open_episode.assert_not_called()
    with dual.open_episode(program, {1: owner}):
        pass


@pytest.mark.parametrize("failure", ["quarantined", "missing_query", "raising_query", "receipt"])
def test_uncertain_single_close_pins_owner_and_blocks_pair(runners, failure):
    single, compiled, dual, program, owner = runners
    with dual.open_episode(program, {1: owner}):
        pass
    dual.ext.open_episode.reset_mock()
    if failure == "receipt":
        single.ext.close_episode.return_value["quarantine_triggered"] = True
        with suppress(RuntimeError), single.open_episode(compiled, {1: owner}):
            pass
    else:
        single.ext.close_episode.side_effect = RuntimeError("fence failed")
        if failure == "missing_query":
            del single.ext.is_quarantined
        elif failure == "raising_query":
            single.ext.is_quarantined.side_effect = RuntimeError("query failed")
        else:
            single.ext.is_quarantined.return_value = True
        with pytest.raises(RuntimeError, match="fence failed"), single.open_episode(compiled, {1: owner}):
            pass
    single.ext.close_episode.assert_called_once()
    with pytest.raises(ValueError, match="quarantin"), dual.open_episode(program, {1: owner}):
        pass
    dual.ext.open_episode.assert_not_called()
    assert pair._GUARD.quarantined and pair._GUARD.active[("owner", id(owner))]


def test_ane_drain_only_supplies_missing_producer():
    bridge = _body(_ANE, "struct Bridge :")
    drain_all = _body(bridge, "void drainAll(")
    read = re.search(r"std::lock_guard\w+\(armed->flight->mutex\);[^{}]*"
                     r"gpuCommitted=armed->flight->gpuCommitted;", drain_all)
    assert read and "boolgpuCommitted" in drain_all
    assert re.search(r"if\(!gpuCommitted\)\{?armed->advance\(armed->target\(\)-1\);", drain_all[read.end():])
    assert drain_all.count("advance(") == 1
    assert "m4Done.signaledValue=" not in drain_all and "setSignaledValue:" not in drain_all
    assert "gpuCommitted=false" in _body(_ANE, "struct Flight {")
    commit = _body(bridge, "void commit(")
    assert commit.index("f->gpuCommitted=true") < commit.index("[cbcommit]")
    drain = _body(_body(_ANE, "struct Slot {"), "bool drain(")
    assert "f->failed" not in drain and "rejected=f->rejected;" in drain
    assert re.search(r"if\(rejected\)\{?advance\(target\(\)\);", drain)
    wait = "if(![event.iowaitUntilSignaledValue:target()timeoutMS:ms])returnfalse;"
    assert drain.index("advance(target())") < drain.index(wait) < drain.index("f->gpuDone")


def test_capture_preserves_pending_ticket_and_output():
    ext = Mock()
    state = {"completed_ticket": 0, "output": b"A"}
    ext.submit.return_value = dict(ticket_id=1, cpu_encode_us=1, completed=False)
    ext.episode_stats.side_effect = lambda ep: dict(state)
    ext.read_output.side_effect = lambda ep: state["output"]

    def capture(*args, **kwargs):
        state.update(completed_ticket=1, output=b"B")

    def wait(ep, sequence):
        state["completed_ticket"] = sequence
        return dict(ticket_id=sequence, completed=True, allocator_bytes=0)

    ext.capture_window.side_effect = capture
    ext.wait.side_effect = wait
    session = Metal4EpisodeSession(ext, object(), None)
    ticket = session.submit(1, make_rcb(tokens=(1,)), sync=False)
    before = session.stats()
    with pytest.raises(ValueError, match="asynchronous round tickets are pending"):
        session.capture_window(1, make_rcb(tokens=(2,)))
    ext.capture_window.assert_not_called()
    assert session.stats() == before
    receipt = session.wait(ticket)
    assert receipt.ticket.completed and receipt.ticket.sequence == ticket.sequence
    assert session.stats()["completed_ticket"] == ticket.sequence
    assert session.read_output() == b"A"
    session.capture_window(1, make_rcb(tokens=(2,)))
    ext.capture_window.assert_called_once()


def _capture_body():
    return _body(_body(_METAL, "struct BoundEpisode {"), "PyObject *captureWindow(")


def test_native_capture_requires_idle_before_writing_control():
    capture = _capture_body()
    assert "retire(next_ticket)" not in capture
    check = capture[:capture.index("writeRCB(")]
    assert re.search(r"require\((?:completed_ticket==next_ticket|next_ticket==completed_ticket)", check)


def test_native_per_op_samples_within_command_buffer():
    loop = _body(_capture_body(), "for(size_t k=0;k<captured.size();++k)")
    check = loop[loop.index("ensure("):loop.index("doublegpu_us")]
    assert "t0!=UINT64_MAX" in check and "t1!=UINT64_MAX" in check
    assert "t1>=t0" in check or "t0<=t1" in check
    assert "t0>=samples[0].timestamp" in check or "samples[0].timestamp<=t0" in check
    assert "t1<=samples[1].timestamp" in check or "samples[1].timestamp>=t1" in check


def test_imported_event_counted_before_port_cleanup_error():
    create = _body(_body(_ANE, "struct Event {"), "void create(")
    imported = create.index("newSharedEventWithMachPort:")
    counted = re.search(r"if\(gpu\)\{?\+\+liveEvents;", create[imported:])
    assert counted and counted.start() < create[imported:].index("throw")


def test_unverified_surface_pinned_on_unwind_and_close():
    surface = _body(_ANE, "struct Surface {")
    assert "boolfailedScrub=false" in surface
    allocation = _body(surface, "void allocate(")
    failed = _body(allocation, "if(!scrub())")
    assert "failedScrub=true" in failed and "quarantined=true" in failed
    destructor = _body(surface, "~Surface()")
    assert "failedScrub" in destructor and "!scrub()" in destructor
    assert destructor.index("return;") < destructor.index("release();")
    close = _body(_body(_ANE, "struct Bridge :"), "void close(")
    assert close.index("surface->failedScrub") < close.index("if(!verified)") < close.index("surface->release()")
    assert "throw" in _body(close, "if(!verified)")
