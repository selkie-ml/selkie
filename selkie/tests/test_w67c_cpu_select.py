"""CPU panel selection and numerical contracts, with a compiler-free panel ABI."""
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.cpu_sme import cpu58_ops, runner
from selkie.backends.cpu_sme.cost_model import select_cpu_choice
from selkie.backends.cpu_sme.serve_adapter import _CpuCoreIRExecutor, _Episode
from selkie.numeric import bf16_fence_np


def calibration():
    return dict(isa="neon", worker_scaling=[
        dict(workers=w, fast_only=w <= 4, bandwidth_gbs=bw, tops=1., dispatch_us=.25,
             pack_us_per_byte={"bf16": .00001})
        for w, bw in ((1, 30), (2, 60), (4, 100), (8, 101))])


def test_bandwidth_saturation_prefers_fewer_workers():
    choice = select_cpu_choice(1, 4096, 4096, calibration=calibration())
    assert choice.workers == 4 and choice.fast_only and choice.isa == "neon"
    assert len(choice.calibration_digest) == 64


def test_explicit_workers_win():
    data = calibration()
    assert select_cpu_choice(1, 4096, 4096, workers=3, calibration=data).workers == 3
    cpu = runner.CpuSmeRunner(workers=2, calibration=data, portable=True)
    a = np.ones((1, 64), np.float32)
    assert cpu.prepare_gemm(a, a.T).choice.workers == 2
    assert cpu.prepare_gemm(a, a.T, workers=1).choice.workers == 1


def test_panel_alignment():
    for m, n, k in ((1, 35, 19), (67, 257, 1023), (513, 64, 4096)):
        choice = select_cpu_choice(m, n, k, "int8", calibration=calibration())
        assert choice.tile_m % 32 == choice.tile_n % 32 == choice.tile_k % 4 == 0
        assert choice.tile_n >= n and choice.tile_k >= k


def test_pack_amortization():
    data = calibration()
    low = select_cpu_choice(1, 1024, 1024, calibration=data)
    high = select_cpu_choice(1, 1024, 1024, reuse=100, calibration=data)
    assert low.packing == "inline" and high.packing == "prepacked"
    assert low.predicted_us > high.predicted_us
    assert select_cpu_choice(1, 32, 64).packing == "raw"
    for codec in ("q4", "q8"):
        assert select_cpu_choice(1, 32, 64, codec).packing == "packed_" + codec
    with pytest.raises(ValueError):
        select_cpu_choice(1, 32, 63, "q4")


def test_dictionary_p95_veto():
    plan = object.__new__(cpu58_ops.Bf16DictPlan)
    plan.host = SimpleNamespace(requested=1)
    plan.params = (64, 64, 128)
    plan.enforce_gate = plan.gate_passed = True
    plan.gate_metrics = dict(median_raw_ns=120, median_dict_ns=100, p95_raw_ns=130, p95_dict_ns=131)
    def choice():
        return select_cpu_choice(1, 64, 64, dictionary=plan, workers=1, reuse=128)
    assert choice().packing == "raw"
    plan.gate_metrics["p95_dict_ns"] = 130
    assert choice().packing == "dictionary"
    plan.enforce_gate = False
    assert choice().packing == "raw"


def test_cache_footprint_and_scratch():
    points = [dict(mode=mode, working_set_bytes=size, gbs=bw)
              for mode in ("read", "write") for size, bw in ((16384, 200), (1 << 24, 10))]
    data = dict(worker_scaling=[dict(workers=1, tops=1., working_sets=points)])
    hot = select_cpu_choice(1, 32, 64, calibration=data)
    cold = select_cpu_choice(1, 32, 64, calibration=data, scratch_bytes=32768)
    assert cold.predicted_us > 10 * hot.predicted_us


class Panels:
    """Execute the packed ABI on NumPy so these tests also run without CPU58."""
    def __init__(self):
        self.calls = []

    def is_quarantined(self):
        return False

    def pack(self, kind, matrix, panel, transpose, workers, *args):
        source = matrix.T if transpose else matrix
        if kind == 0:
            source = (bf16_fence_np(source).view(np.uint32) >> 16).astype(np.uint16)
        logical = np.zeros((len(panel)*32, panel.shape[1]*panel.shape[3]), panel.dtype)
        logical[:len(source), :source.shape[1]] = source
        panel[:] = logical.reshape(len(panel), 32, panel.shape[1], -1).transpose(0, 2, 1, 3)

    def gemm(self, kind, a, b, out, k, workers, *args):
        def unpack(x, n):
            y = x.transpose(0, 2, 1, 3).reshape(len(x)*32, -1)[:n, :k]
            if kind == 0:
                return (y.astype(np.uint32) << 16).view(np.float32)
            return y.astype(out.dtype)
        self.calls.append((kind, workers, out.shape))
        out[:] = unpack(a, out.shape[0]) @ unpack(b, out.shape[1]).T

    def wipe(self, slabs, fault):
        for s in slabs:
            s.fill(0)
        return 0


def serving():
    ex = object.__new__(_CpuCoreIRExecutor)
    ex.ext = Panels()
    ex.explicit_workers = ex.choice_policy = None
    ex.calibration, ex.workers = calibration(), 8
    ex.stats, ex.panels, ex.packed, ex.dictionaries = defaultdict(int), {}, {}, {}
    return ex, _Episode(SimpleNamespace(_executor=ex, stats=ex.stats))


def test_bf16_residual_preserved():
    ex, ep = serving()
    w = np.eye(64, dtype=np.float32)
    ex.panels["w"] = 0, ex._pack(0, w)
    x = np.linspace(.001, 1.1, 64, dtype=np.float32)[None]
    y = ex._linear(ep, "w", x, 64)
    assert len(ex.ext.calls) == 3
    np.testing.assert_allclose(y, x, rtol=1e-6)


def test_q8_four_digits_preserved():
    ex, ep = serving()
    ex._pack_int8("w", np.eye(64, dtype=np.int8), np.ones((64, 1), np.float32))
    x = np.linspace(.001, 1.1, 64, dtype=np.float32)[None]
    y = ex._linear(ep, "w", x, 64)
    assert len(ex.ext.calls) == 4 and all(c[0] == 2 for c in ex.ext.calls)
    np.testing.assert_allclose(y, x, atol=1e-8)


def test_runner_serving_choice_agree():
    ex, ep = serving()
    cpu = runner.CpuSmeRunner(calibration=ex.calibration, portable=True)
    cpu.ext = ex.ext
    a = np.ones((2, 128), np.float32)
    b = np.ones((128, 258), np.float32)
    run = cpu.prepare_gemm(a, b)
    result = ex._gemm(ep, 0, a, ex._pack(0, b.T), 258)
    np.testing.assert_array_equal(run(), result)
    assert run.choice == ex.stats["last_choice"]
    assert all(workers == run.choice.workers for _, workers, _ in ex.ext.calls)
    inline = cpu.prepare_gemm(a, b, reuse=1)
    b.fill(0)
    np.testing.assert_array_equal(inline(), result)


def test_blocked_panel_execution_and_policy_override():
    from dataclasses import replace
    def policy(*args, **kwargs):
        return replace(select_cpu_choice(*args, **kwargs), workers=8, tile_m=64)

    ex, ep = serving()
    ex.explicit_workers, ex.choice_policy = 2, policy
    cpu = runner.CpuSmeRunner(workers=2, calibration=ex.calibration, portable=True, choice_policy=policy)
    cpu.ext = ex.ext
    a = np.ones((135, 37), np.float32)
    b = np.ones((37, 33), np.float32)
    run = cpu.prepare_gemm(a, b)
    result = ex._gemm(ep, 0, a, ex._pack(0, b.T), 33)
    assert run.choice == ex.stats["last_choice"]
    np.testing.assert_array_equal(run(), result)
    assert (result == 37).all()
    assert ex.ext.calls == [(0, 2, (rows, 33)) for rows in (64, 64, 7)] * 2


def test_selector_disk_roundtrip(tmp_path, monkeypatch):
    import json
    import stat
    import selkie
    from selkie.backends.cpu_sme import cost_model, learn
    from selkie.tests.test_w67c_cpu_probe import deterministic_cpu

    deterministic_cpu(monkeypatch)
    with selkie.open_learning("host_cpu", root=tmp_path) as session:
        fit = session.calibrate(budget_s=15)
        assert fit.persistable and session.provider_diagnostics["selector_available"]
        cold = select_cpu_choice(1, 1024, 1024, calibration=session.provider_diagnostics, reuse=32)
    path = tmp_path / fit.key_digest / f"cpu_selector_{fit.evidence_digest[:16]}.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert cold.packing == "prepacked"
    cost_model._curves.clear()
    assert select_cpu_choice(1, 1024, 1024, calibration=fit, reuse=32) == cold
    cost_model._curves.clear()
    warm = learn.cached_calibration(tmp_path)
    assert warm == fit
    assert select_cpu_choice(1, 1024, 1024, calibration=warm, reuse=32) == cold
    original = json.loads(path.read_text())
    for field in ("payload_sha256", "evidence_digest", "schema"):
        path.write_text(json.dumps(dict(original, **{field: "0" * 64})))
        cost_model._curves.clear()
        data = cost_model.resolve_calibration(learn.cached_calibration(tmp_path))
        assert not data["selector_available"] and "worker_scaling" not in data
    path.unlink()
    assert not cost_model.resolve_calibration(fit)["selector_available"]


def test_runner_auto_fresh_process(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys
    import selkie
    from selkie.tests.test_w67c_cpu_probe import deterministic_cpu

    deterministic_cpu(monkeypatch)
    with selkie.open_learning("host_cpu", root=tmp_path) as session:
        fit = session.calibrate(budget_s=15)
        choice = select_cpu_choice(1, 1024, 1024, calibration=fit, reuse=32)
    monkeypatch.delenv("SELKIE_CPU_SME_PORTABLE")
    script = """
import sys
from selkie.backends.cpu_sme.runner import CpuSmeRunner
assert 'selkie.backends.cpu_sme.learn' not in sys.modules
cpu = CpuSmeRunner(calibration='auto', portable=True)
assert cpu.calibration['selector_available']
print(cpu._choice(1, 1024, 1024, 'bf16', reuse=32))
import selkie
from selkie.backends.cpu_sme import cost_model
cost_model._curves.clear()
with selkie.open_learning("host_cpu") as session:
    warm = session.calibrate(budget_s=30)
    assert session._cache_hit and session.backend.implementation == "numpy_portable"
    assert cost_model.select_cpu_choice(1, 1024, 1024, calibration=warm, reuse=32) == cpu.last_choice
"""
    result = subprocess.run([sys.executable, "-c", script], check=True, capture_output=True,
                            text=True, env=dict(os.environ, SELKIE_LEARN_DIR=str(tmp_path)))
    assert result.stdout.strip() == repr(choice)
