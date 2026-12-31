"""Host regressions for Metal buffer lifetimes, counters, MIL and CPU dispatch."""
import os
import subprocess
import sys

import numpy as np
import pytest

from selkie.backends.apple_ane import emit_swiglu_block, eval_mil_numpy, verify_package
from selkie.backends.apple_ane.mil_emit import _Graph
from selkie.backends.metal4 import counter_capture
from selkie.backends.metal4_nax.qwen4_engine import PendingVerify
from selkie.tests.test_hardening_metal import engine_model


@pytest.mark.parametrize("readonly", [False, True])
def test_replaced_export_remains_in_close_verification(engine_model, readonly):
    ep = engine_model.open_episode()
    key = "target.wide_hidden"
    old = engine_model.dispatch.export_buffer_table(ep)[key]
    engine_model._publish([(ep.slots, key, None, np.full_like(old, 2))])
    old.fill(7)
    if readonly:
        old.setflags(write=False)
        try:
            with pytest.raises(RuntimeError, match="wipe"):
                engine_model.close_episode(ep)
            assert ep.receipt is None
        finally:
            old.setflags(write=True)
    receipt = engine_model.close_episode(ep)
    assert receipt.all_bitwise_zero
    assert not old.view(np.uint8).any()


def _pending(ep, tokens):
    pending = PendingVerify(ep.pos, None, tokens, external=True)
    ep.round_temps.bind_pending(pending)
    return pending


@pytest.mark.parametrize("overlap", ["view", "offset", "original", "rebound"])
def test_pending_release_protects_other_pending_storage(engine_model, overlap):
    with engine_model.open_episode() as ep:
        owned = np.array([[1]], np.int32)
        a = _pending(ep, owned)
        b = _pending(ep, np.array([[2]], np.int32))
        if overlap == "rebound":
            b.tokens = np.array([[3]], np.int32)
        if overlap == "offset":
            # Different starting addresses can still share part of an element.
            data = np.full(6, 2, np.uint8)
            b.tokens = data[:4].view(np.int32).reshape(1, 1)
            a.tokens = data[2:].view(np.int32).reshape(1, 1)
        else:
            a.tokens = b.tokens.view()
        live = b.tokens
        if overlap == "original":
            b.tokens = np.array([[3]], np.int32)
        before = live.copy()
        assert engine_model.commit_candidates(ep, a, []) == 0
        assert not owned.any()
        np.testing.assert_array_equal(live, before)
        assert b in ep.round_temps
    assert not a.tokens.any() and not live.any()


@pytest.mark.parametrize("owner", ["slot", "pending"])
def test_pending_release_wipes_disjoint_strides_immediately(engine_model, owner):
    with engine_model.open_episode() as ep:
        data = np.arange(1, 9, dtype=np.int32)[None]
        even, odd = data[:, ::2], data[:, 1::2]
        a = _pending(ep, even)
        if owner == "slot":
            ep.slots["live"] = odd
        else:
            _pending(ep, odd)
        assert engine_model.commit_candidates(ep, a, []) == 0
        np.testing.assert_array_equal(data, [[0, 2, 0, 4, 0, 6, 0, 8]])
    assert not data.any()


def test_counter_idle_bandwidth_does_not_mask_coincident_shader_sample():
    xml = """<node>
    <row><start>0</start><duration>10</duration><name>GPU Bandwidth</name><value>0</value></row>
    <row><start>0</start><duration>10</duration><name>ALU Utilization</name><value>80</value></row>
    <row><start>5</start><duration>10</duration><name>GPU Bandwidth</name><value>10</value></row>
    <row><start>10</start><duration>5</duration><name>ALU Utilization</name><value>20</value></row>
    </node>"""
    trace = counter_capture.parse_xctrace_gpu_counters_xml(xml)
    assert trace["means"]["GPU Bandwidth"] == pytest.approx(10)
    # Both ALU intervals overlap the active window [5, 15) for five ns.
    assert trace["means"]["ALU Utilization"] == pytest.approx(50)
    assert trace["rows"][0]["counters"]["GPU Bandwidth"] == 0


def test_counter_long_samples_do_not_rescan_every_window(monkeypatch):
    from selkie.tests.test_compile_scaling import _count

    monkeypatch.setattr(counter_capture, "_intervals", iter)

    def work(n):
        rows = [(2*i, 1, "GPU Bandwidth", 20) for i in range(n)]
        rows.extend((0, 2*n+i, "ALU Utilization", 5) for i in range(n))
        # Each long interval contributes n active ns, excluding all the gaps.
        rows.append((0, 1, "ALU Utilization", 85))
        lines, trace = _count(lambda: counter_capture._parse_samples(rows, 1))
        assert trace["means"]["ALU Utilization"] == pytest.approx(5 + 80 / (n*n + 1))
        return lines

    small, large = work(32), work(256)
    assert large <= 16 * small


@pytest.mark.parametrize("gate,up,down", [
    (-1.080078125, 8, 29904),
    (-17.71875, 256, 256),
    (-8., 2**-12, 65504),
])
def test_swiglu_finite_fp16_output(gate, up, down):
    w = np.eye(64, dtype=np.float16)
    artifact = emit_swiglu_block(gate*w, up*w, down*w)
    verify_package(artifact)
    assert " = silu(" not in artifact.mil_text
    expected = gate * up * down / (1 + np.exp(-gate))
    result = eval_mil_numpy(artifact, np.ones(artifact.input_shape, np.float16))
    np.testing.assert_allclose(result, expected, rtol=1e-3, atol=5e-5)


@pytest.mark.parametrize("intermediate", ["sigmoid", "scaled_up"])
def test_swiglu_intermediates_keep_logical_values(intermediate):
    w = np.eye(64, dtype=np.float16)
    graph = _Graph(64, 32, 30 << 20)
    gate = graph.conv("x", -w)
    up = graph.conv("x", w if intermediate == "sigmoid" else 2*w)
    shape = graph.shapes[gate]
    hidden = graph.add("swiglu", (gate, up), shape)
    sigmoid, scaled_up = graph.ops[-3:-1]
    other = sigmoid if intermediate == "sigmoid" else scaled_up
    graph.add("add", (hidden, other.name), shape)
    artifact = graph.finish()
    verify_package(artifact)
    result = eval_mil_numpy(artifact, np.ones(artifact.input_shape, np.float16))
    np.testing.assert_allclose(result, 0, atol=5e-4)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
def test_fork_resets_lock_on_inherited_runner():
    # Fork in a clean interpreter, with a deadline in case a lock is orphaned.
    subprocess.run([sys.executable, "-B", "-c", """
import os, signal, threading
from selkie.backends.cpu_sme import runner as cpu
cpu.load_cpu_sme_ext = lambda: None
runner = cpu.CpuSmeRunner()
held, release = threading.Event(), threading.Event()
def hold():
    with runner._lock:
        held.set()
        release.wait()
thread = threading.Thread(target=hold)
thread.start()
held.wait()
pid = os.fork()
if not pid:
    signal.alarm(2)
    with runner.open_episode():
        pass
    os._exit(0)
release.set()
thread.join()
status = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
assert status == 0, status
"""], check=True, timeout=15)


def test_dispatch_enforces_logical_width_inside_padded_bucket():
    from selkie.backends.metal4.qwen4_plan import Qwen4Ctrl, _control
    from selkie.tests.test_hardening_r2_metal import _compile_live, _compile_llama

    compiled = _compile_live(_compile_llama(vocab=96, max_verify_m=2))
    with compiled.open_episode() as ep:
        with pytest.raises(ValueError, match="width"):
            ep.dispatch("target_verify", _control(ep, (1, 2, 3)), Qwen4Ctrl(), False)
        assert not compiled.ext.submissions
        ep.dispatch("target_verify", _control(ep, (1, 2)), Qwen4Ctrl(), False)
        assert compiled.ext.submissions == [("target_verify", 4)]
