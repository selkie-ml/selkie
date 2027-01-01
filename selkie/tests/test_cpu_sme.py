"""In-memory CPU checks against Selkie's NumPy oracles, including portable builds."""
import os
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from threading import Event
from time import perf_counter

import numpy as np
import pytest

from selkie import numpy_ref as ref
from selkie.backends.base import EpisodeBindings, EpisodeSession, RoundRunner
from selkie.backends.cpu_sme import build_ext, runner as cpu_runner
from selkie.backends.cpu_sme.probe_driver import CpuSmeProbeDriver
from selkie.backends.cpu_sme.runner import CpuSmeRunner
from selkie.contracts import OrderPolicy
from selkie.ir import AccessMode
from selkie.lower import execution_plan as ep
from selkie.numeric import bf16_fence_np
from selkie.pack import pack_q4_g64, unpack_q4_g64
from selkie.probe import ProbeDriver
from selkie.rope import RoPESpec, compute_inv_freq_f32
from selkie.target import TargetProfile


@pytest.fixture(scope="module")
def runner():
    return CpuSmeRunner()


def _error(actual, expected, atol):
    assert actual.shape == expected.shape
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0, equal_nan=True)
    finite = np.isfinite(expected)
    return float(np.max(np.abs(actual[finite] - expected[finite]), initial=0))


def test_cpu_build():
    ext = build_ext.load_cpu_sme_ext()
    assert ext is build_ext.load_cpu_sme_ext()
    assert build_ext.available()
    info = build_ext.device_info()
    if os.environ.get("SELKIE_CPU_SME_PORTABLE") == "1":
        assert info["portable_only"] and not build_ext.sme2_available()
    elif platform.system() == "Darwin" and platform.machine() == "arm64" and build_ext._has_sme2():
        assert info["has_neon"] and info["has_sme2"], build_ext.disassembly_check()
    fast = info["profile58"]["fast_cap"]
    wide = info["profile58"]["wide_cap"]
    assert info["fast_tier_workers"] == fast
    assert info["wide_tier_workers"] == wide
    assert info["max_spin_workers"] <= max(1, info["ncpu"] - 4)
    assert ext.worker_count((2 << 20) - 1, 0) == fast
    assert ext.worker_count(2 << 20, 0) == fast
    assert ext.worker_count((32 << 20) - 1, 0) == fast
    assert ext.worker_count(32 << 20, 0) == fast
    assert ext.worker_count(2 << 20, 12) == min(12, wide)
    assert ext.worker_count(1, 13) == min(13, wide)
    assert ext.worker_count(1, 24) == min(24, wide)
    assert ext.worker_count(1, 32) == min(32, wide)
    assert ext.worker_count(1, 33) == min(33, wide)
    if build_ext.sme2_available():
        check = build_ext.disassembly_check()
        assert check["checked"] and check["passed"], check
        assert check["nonstreaming_cntd_cntw"] == 0
        print(f"SME object {check}")
    print(f"CPU SME2 enabled={build_ext.sme2_available()} streaming bytes={info['svl_bytes']}")


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
def test_build_lock_after_fork():
    # Fork a fresh interpreter before any NumPy or native pool threads start.
    script = """
import os
import build_ext
with build_ext._BUILD_LOCK:
    pid = os.fork()
    if not pid:
        os._exit(0 if build_ext._BUILD_LOCK.acquire(blocking=False) else 1)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert build_ext._BUILD_LOCK.locked()
"""
    subprocess.run([sys.executable, "-B", "-c", script], cwd=build_ext._ROOT,
                   check=True, timeout=10)


_SME_ZERO = """
0000000000000000 <__Z8sme_zeroPvii>:
   0: cbz x8, 0x8 <__Z8sme_zeroPvii+0x8>
   4: bl 0x4 <__Z8sme_zeroPvii+0x4>
   8: smstart sm
   c: smstart za
  10: zero {za}
  14: smstop za
  18: smstop sm
  1c: ret
"""
_SME_GEMM = """
0000000000000020 <__Z8sme_gemmPvii>:
  20: smstart
  24: cntw x1
  28: zero {za}
  2c: bfmopa za0.s, p0/m, p0/m, z0.h, z1.h
  30: fmopa za1.s, p0/m, p0/m, z2.s, z3.s
  34: smopa za2.s, p0/m, p0/m, z4.b, z5.b
  38: b.ne 0x24 <__Z8sme_gemmPvii+0x4>
  3c: zero {za}
  40: smstop
  44: ret
"""


def test_sme_control_flow():
    check = build_ext._inspect_sme(_SME_ZERO + _SME_GEMM + """
0000000000000048 <helper>:
  48: b 0x50 <helper+0x8>
  4c: cntd x0
  50: ret
""")
    assert check["passed"] is True, check
    assert check["zero_za"] == 3 and check["bfmopa"] == 1
    assert check["nonstreaming_cntd_cntw"] == 0


@pytest.mark.parametrize("branch", ("b", "b.eq", "bl", "cbz w0,", "cbnz w0,",
                                    "tbz x1, #2,", "tbnz x1, #2,"))
def test_sme_branch_bypasses_start(branch):
    check = build_ext._inspect_sme(_SME_ZERO + _SME_GEMM + f"""
0000000000000048 <helper>:
  48: {branch} 0x50 <helper+0x8>
  4c: smstart
  50: cntw x0
  54: cbnz w0, 0x50
  58: smstop
  5c: ret
""")
    assert check["passed"] is False
    assert check["nonstreaming_cntd_cntw"] == 1


def test_sme_zero_and_gemm_require_cleanup_on_every_exit():
    empty = "0000000000000000 <sme_zero>:\n   0: ret\n"
    for asm in (_SME_GEMM, "<sme_zero>:\n" + _SME_GEMM, empty + _SME_GEMM,
                _SME_ZERO + _SME_GEMM.replace("smopa", "nop"),
                _SME_ZERO.replace("cbz x8, 0x8", "cbz x8, 0x1c") + _SME_GEMM,
                _SME_ZERO + _SME_GEMM.replace("b.ne 0x24", "b.ne 0x40"),
                _SME_ZERO + _SME_GEMM + "<helper>:\n  48: smstart sm\n  4c: ret\n"):
        assert build_ext._inspect_sme(asm)["passed"] is False, asm


@pytest.mark.parametrize("za_first", [False, True])
@pytest.mark.parametrize("za_last", [False, True])
def test_sme_split_start_and_stop(za_first, za_last):
    asm = _SME_ZERO
    if za_first:
        asm = asm.replace("smstart sm\n   c: smstart za", "smstart za\n   c: smstart sm")
    if za_last:
        asm = asm.replace("smstop za\n  18: smstop sm", "smstop sm\n  18: smstop za")
    assert build_ext._inspect_sme(asm + _SME_GEMM)["passed"] is True


def test_sme_requires_enabled_za_and_disables_it_at_exit():
    # Isolate products with ZA off but a valid final zero and stop.
    late_za = _SME_GEMM.replace("20: smstart", "20: smstart sm").replace(
        "28: zero {za}", "28: nop").replace("38: b.ne 0x24 <__Z8sme_gemmPvii+0x4>", "38: smstart za")
    for asm in (_SME_ZERO.replace("smstart za", "nop") + _SME_GEMM,
                _SME_ZERO + late_za,
                _SME_ZERO + _SME_GEMM.replace("smstop", "smstop sm")):
        assert build_ext._inspect_sme(asm)["passed"] is False, asm


def test_sme_za_slice_write_invalidates_last_zero():
    asm = _SME_ZERO.replace("smstart sm", "smstart").replace("smstart za", "zero {za}")
    read = asm.replace("10: zero {za}", "10: mova z0.s, p0/m, za0h.s[w12, 0]")
    write = asm.replace("10: zero {za}", "10: mova za0h.s[w12, 0], p0/m, z0.s")
    assert build_ext._inspect_sme(read + _SME_GEMM)["passed"] is True
    assert build_ext._inspect_sme(write + _SME_GEMM)["passed"] is False


@pytest.mark.parametrize("read", (
    "mova z0.s, p0/m, za0h.s[w12, 0]",
    "mov z0.s, p0/m, za1v.s[w13, 1]",
    "st1w {za0h.s[w12, 0]}, p0, [x0]",
    "st1h { za0v.h[w12, 1] }, p0, [x0]",
))
@pytest.mark.parametrize("mode", ("sm", "za"))
def test_sme_za_read_requires_both_modes(read, mode):
    # Only one path disables a mode before the read.
    asm = _SME_ZERO + _SME_GEMM + f"""
0000000000000048 <helper>:
  48: smstart
  4c: cbz w0, 0x54
  50: smstop {mode}
  54: {read}
  58: smstop
  5c: ret
"""
    assert build_ext._inspect_sme(asm.replace(f"50: smstop {mode}", "50: nop"))["passed"]
    assert not build_ext._inspect_sme(asm)["passed"]


def test_bf16_subnormal_dispatch_guard(runner):
    # Apply the native guard to packed data even on hosts without SME.
    panel = np.zeros((2, 3, 32, 2), np.uint16)
    panel[0, 0, 0] = [0x8000, 0x3F80]  # negative zero and one
    assert not runner.ext._bf16_requires_portable(panel)
    for bits in (0x0001, 0x807F, 0x0080, (127 - 64) << 7):
        panel[-1, -1, -1, -1] = bits
        assert runner.ext._bf16_requires_portable(panel)


@pytest.mark.parametrize("fallback", [False, True])
def test_bf16_subnormal_inputs_and_outputs(monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr(cpu_runner, "load_cpu_sme_ext", lambda: None)
    cpu = CpuSmeRunner()
    assert (cpu.ext is None) == fallback
    # Widen the smallest BF16 subnormal into the normal range. Also check
    # that two normal inputs can produce a nonzero subnormal result.
    for a, b in ((2.**-133, 2.**126), (2.**-63, 2.**-64)):
        left = np.array([[a], [-a]], np.float32)
        right = np.array([[b]], np.float32)
        expected = ref.blocked_matmul(left, right)
        for x, y in ((left, right), (right, left.T)):
            got = cpu.bf16_gemm(x, y)
            assert np.all(got != 0)
            np.testing.assert_allclose(got, expected.reshape(got.shape), rtol=5e-3, atol=0)


def test_fallback_fp32_fma_midpoint(monkeypatch):
    monkeypatch.setattr(cpu_runner, "load_cpu_sme_ext", lambda: None)
    cpu = CpuSmeRunner()
    # The second product is a binary32 midpoint. Rounding its sum with
    # the first term to binary64 first loses the direction of the tie.
    a = np.array([[2.**-44, (1 + 2.**-12) * 65536, -(1 + 2.**-11) * 65536]], np.float32)
    a = np.concatenate([a, -a])
    b = np.array([[1.], [1 + 2.**-12], [1.]], np.float32)
    expected = ref.blocked_matmul(a, b)
    assert np.all(np.abs(expected) > .007)
    _error(cpu.fp32_gemm(a, b), expected, 1e-5)


def test_gemm_tails(runner):
    rng = np.random.default_rng(404)
    worst = dict(bf16=0., fp32=0., int8=0)
    # Each M is a separate dispatch. Prefixes share the costly 128-row FMA oracle.
    for n in (17, 65, 512):
        for k in (15, 66, 512):
            a = rng.standard_normal((128, k), dtype=np.float32) * .5
            b = rng.standard_normal((k, n), dtype=np.float32) * .5
            ai = rng.integers(-128, 128, a.shape, dtype=np.int8)
            bi = rng.integers(-128, 128, b.shape, dtype=np.int8)
            ab, bb = bf16_fence_np(a), bf16_fence_np(b)
            expected_bf = ref.blocked_matmul(ab, bb)
            expected_fp = ref.blocked_matmul(a, b)
            expected_i = ref.blocked_matmul(ai, bi)
            for m in (1, 7, 33, 128):
                bf = runner.bf16_gemm(a[:m], b)
                fp = runner.fp32_gemm(a[:m], b)
                integer = runner.int8_gemm(ai[:m], bi)
                worst["bf16"] = max(worst["bf16"], _error(bf, expected_bf[:m], 5e-5))
                worst["fp32"] = max(worst["fp32"], _error(fp, expected_fp[:m], 1e-4))
                assert integer.dtype == np.int32
                np.testing.assert_array_equal(integer, expected_i[:m])
            bits_a = (ab.view(np.uint32) >> 16).astype(np.uint16)
            bits_b = (bb.view(np.uint32) >> 16).astype(np.uint16)
            bits = runner.bf16_gemm(bits_a, bits_b)
            worst["bf16"] = max(worst["bf16"], _error(bits, expected_bf, 5e-5))
    print(f"GEMM max_abs={worst}")


def test_gemm_rejects_overflow(runner):
    with pytest.raises(ValueError):
        runner.int8_gemm(np.full((1, 131072), -128, np.int8),
                         np.full((131072, 1), -128, np.int8))


@pytest.mark.parametrize("kind", ("bf16", "fp16"))
def test_za16_requires_explicit_bounded_policy(runner, kind):
    rng = np.random.default_rng(53)
    a = rng.standard_normal((7, 15), dtype=np.float32) * .125
    b = rng.standard_normal((15, 17), dtype=np.float32) * .125
    op = getattr(runner, kind + "_za16_gemm")
    with pytest.raises((TypeError, ValueError)):
        op(a, b)
    for policy in (OrderPolicy.EXACT, OrderPolicy.ORDERED):
        with pytest.raises(ValueError):
            op(a, b, order_policy=policy)
    if kind == "bf16":
        expected = ref.blocked_matmul(bf16_fence_np(a), bf16_fence_np(b))
    else:
        expected = ref.blocked_matmul(a.astype(np.float16), b.astype(np.float16))
    actual = op(a, b, order_policy=OrderPolicy.BOUNDED)
    error = _error(actual, expected, 5e-3 if kind == "bf16" else 5e-4)
    print(f"{kind} bounded 16-bit accumulation max_abs={error}")


def _experts():
    rng = np.random.default_rng(71)
    e, n, k = 5, 33, 384
    x = rng.standard_normal((7, k), dtype=np.float32) * .25
    ids = rng.integers(e, size=(len(x), 3), dtype=np.int32)
    ids[0] = (e - 1, 0, e - 1)
    weights = rng.standard_normal((e, n, k), dtype=np.float32) * .25
    return rng, x, ids, weights


def _gather(x, ids, w):
    return ref.blocked_matmul(x[:, None, None, :], w[ids].swapaxes(-1, -2)).squeeze(-2)


@pytest.mark.parametrize("dtype", (np.float16, np.float32))
def test_q4_experts(runner, dtype):
    _, x, ids, weights = _experts()
    words, scales, bias = pack_q4_g64(weights, scale_dtype=dtype)
    for offset in (None, bias):
        expected = _gather(x, ids, unpack_q4_g64(words, scales, offset))
        actual = runner.moe_gemv_q4_g64(x, ids, words, scales, offset)
        error = _error(actual, expected, 1e-4)
        print(f"Q4 {dtype.__name__} bias={offset is not None} max_abs={error}")


def test_q4_fp32_affine_cancellation(runner):
    # Each decoded weight rounds to zero. Factoring the affine transform
    # out of the dot product used to leave -0.00018024444580078125.
    x = np.full((1, 512), -15.75, np.float32)
    ids = np.zeros((1, 1), np.int32)
    words = np.full((1, 1, 64), 0xffffffff, np.uint32)
    scales = np.full((1, 1, 8), .1, np.float32)
    bias = np.full_like(scales, -1.5)
    expected = _gather(x, ids, unpack_q4_g64(words, scales, bias))
    actual = runner.moe_gemv_q4_g64(x, ids, words, scales, bias)
    assert _error(actual, expected, 1e-6) < 1e-6


def test_nvfp4_experts(runner):
    rng, x, ids, weights = _experts()
    e, n, k = weights.shape
    words = rng.integers(2**32, size=(e, n, k // 8), dtype=np.uint32)
    scales = rng.integers(127, size=(e, n, k // 16), dtype=np.uint8)
    for gain in (1.75, np.linspace(.5, 2.5, e, dtype=np.float32)):
        expected = _gather(x, ids, ref._weight((words, scales, gain), "nvfp4"))
        actual = runner.moe_gemv_nvfp4(x, ids, words, scales, gain=gain)
        error = _error(actual, expected, 1e-4)
        print(f"NVFP4 per-expert gain={bool(np.ndim(gain))} max_abs={error}")


def test_w8a8_experts(runner):
    _, x, ids, weights = _experts()
    x[1, 32] = np.nan
    x[2] = 0
    codes, scales = ref.quantize_int8(weights)
    rows, factors = ref.quantize_int8(x)
    with np.errstate(invalid="ignore"):  # poisoned rows intentionally compute 0 * inf
        expected = _gather(rows, ids, codes).astype(np.float32) * (factors[:, None, None] * scales[ids])
        actual = runner.moe_gemv_w8a8(x, ids, codes, scales)
    assert np.isnan(actual[1]).all()
    error = _error(actual, expected, 1e-4)
    print(f"W8A8 max_abs={error}")


@pytest.mark.parametrize("abort", [False, True])
def test_fallback_w8a8_wipes_scratch(monkeypatch, abort):
    monkeypatch.setattr(cpu_runner, "load_cpu_sme_ext", lambda: None)
    cpu = CpuSmeRunner()
    x = np.ones((1, 4), np.float32)
    ids = np.zeros((1, 1), np.int32)
    codes = np.ones((1, 1, 4), np.int8)
    scales = np.ones((1, 1), np.float32)
    retained = []
    track, gemm = cpu_runner._Temps.track, cpu_runner._numpy_gemm

    def retain(temps, array):
        retained.append(array)
        return track(temps, array)

    def capture_dot(temps, a, b, kind, out):
        gemm(temps, a, b, kind, out)
        assert out.dtype == np.int32 and out.item() == 508
        retained.append(out)
        if abort:
            raise LookupError("after int32 accumulation")

    monkeypatch.setattr(cpu_runner._Temps, "track", retain)
    monkeypatch.setattr(cpu_runner, "_numpy_gemm", capture_dot)
    with cpu.open_episode() as session:
        if abort:
            with pytest.raises(LookupError, match="after int32"):
                cpu.moe_gemv_w8a8(x, ids, codes, scales)
        else:
            result = cpu.moe_gemv_w8a8(x, ids, codes, scales)
            np.testing.assert_allclose(result, 4, atol=1e-5)
    assert session.receipt.verified_zero
    assert {np.dtype(t) for t in (np.float32, np.int8, np.int32)} <= {a.dtype for a in retained}
    assert all(not a.tobytes().strip(b"\x00") for a in retained)
    assert x.all() and codes.all() and scales.all()


@pytest.mark.parametrize("bad", (-1, 5))
def test_expert_id_bounds(runner, bad):
    _, x, ids, weights = _experts()
    ids[-1, -1] = bad
    words, scales, bias = pack_q4_g64(weights)
    with pytest.raises(ValueError):
        runner.moe_gemv_q4_g64(x, ids, words, scales, bias)
    with pytest.raises(ValueError):
        runner.moe_gemv_nvfp4(x, ids, words, np.zeros((*words.shape[:2], 24), np.uint8))
    with pytest.raises(ValueError):
        runner.moe_gemv_w8a8(x, ids, *ref.quantize_int8(weights))


def test_elementwise_and_norm(runner):
    rng = np.random.default_rng(57)
    x, g = rng.standard_normal((2, 7, 66), dtype=np.float32)
    x[1, 8] = g[2, 20] = np.nan
    x[0] = 0
    w = rng.standard_normal(66, dtype=np.float32)
    norm = 0.
    act = 0.
    with np.errstate(invalid="ignore"):
        for weight, kwargs in (
            (None, {}),
            (w, dict(eps=1e-5, scale_offset=1.)),
            (w[:22], dict(group_size=22, gate=g, scale_offset=.5)),
            (w, dict(group_size=22, gate=g, bf16_before_scale=True)),
        ):
            expected = ref.ref_rmsnorm(x, weight, **kwargs)
            norm = max(norm, _error(runner.rmsnorm(x, weight, **kwargs), expected, 5e-6))
        for caps in ({}, dict(gate_cap=1.25, up_cap=.75)):
            expected = ref._act((g, x), dict(op="swiglu", **caps))
            act = max(act, _error(runner.swiglu(g, x, **caps), expected, 5e-6))
    print(f"RMSNorm max_abs={norm} SwiGLU max_abs={act}")


def test_rope_full_and_partial(runner):
    x = np.random.default_rng(601).standard_normal((7, 66), dtype=np.float32)
    x[1, 2] = x[2, -1] = np.nan
    pos = np.array([0, 1, 2, 27, 52, 513, 4095], np.int32)
    for d in (66, 30):
        freq = compute_inv_freq_f32(RoPESpec("neox", 66, d))
        expected = ref._rope(x[:, None, :], pos, d, 10000.)[:, 0]
        actual = runner.rope(x, freq, pos, rotary_dim=0 if d == 66 else d)
        print(f"RoPE width={d} max_abs={_error(actual, expected, 5e-6)}")


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("heads", [2, 5])
def test_batched_rope_sequence_positions(monkeypatch, fallback, heads):
    if fallback:
        monkeypatch.setattr(cpu_runner, "load_cpu_sme_ext", lambda: None)
    cpu = CpuSmeRunner()
    assert (cpu.ext is None) == fallback
    x = np.random.default_rng(601).standard_normal((3, 5, heads, 10), dtype=np.float32)
    freq = compute_inv_freq_f32(RoPESpec("neox", 10, 8))
    seq = np.array([0, 2, 4, 13, 19], np.int32)
    for pos in (seq, seq[None, :], seq + np.arange(3)[:, None]):
        _error(cpu.rope(x, freq, pos, 8), ref._rope(x, pos, 8, 10000.), 5e-6)


def test_worker_invariance():
    rng, x, ids, weights = _experts()
    q4 = pack_q4_g64(weights)
    a = rng.standard_normal((97, 66), dtype=np.float32)
    b = rng.standard_normal((66, 193), dtype=np.float32)
    ai, bi = ref.quantize_int8(a)[0], ref.quantize_int8(b)[0]
    diffs = []
    for workers in (1, 12, 24, 32):
        runner = CpuSmeRunner(workers=workers)
        outputs = (runner.bf16_gemm(a, b), runner.fp32_gemm(a, b),
                   runner.moe_gemv_q4_g64(x, ids, *q4), runner.rmsnorm(a))
        integer = runner.int8_gemm(ai, bi)
        if workers == 1:
            baseline, exact = outputs, integer
        else:
            np.testing.assert_array_equal(integer, exact)
            diffs.extend(_error(got, expected, tol) for got, expected, tol in
                         zip(outputs, baseline, (5e-5, 1e-4, 1e-4, 5e-6), strict=True))
    print(f"1/12/24/32 workers max_diff={max(diffs)}")


def test_episode_wipe_and_reopen(runner):
    a = np.ones((7, 15), np.float32)
    b = np.ones((15, 17), np.float32)
    with runner.open_episode() as session:
        old = session.allocate(65)
        assert old.ctypes.data % 64 == 0 and old.dtype == np.uint8 and old.shape == (65,)
        old.fill(0xA5)
        run = runner.prepare_gemm(a, b, kind="bf16")
        out = run()
        assert np.allclose(out, 15, rtol=0, atol=5e-5)
    receipt = session.receipt
    assert receipt.verified_zero and receipt.verify_zero_status == 0
    assert receipt.wiped_bytes >= 128 + out.nbytes and receipt.wiped_bytes % 64 == 0
    assert not receipt.quarantine_triggered
    assert not old.any() and not out.view(np.uint8).any()
    assert a.all() and b.all()  # borrowed inputs stay intact
    with runner.open_episode() as second:
        fresh = second.allocate(65)
        assert not fresh.any()
        fresh.fill(5)
        assert not old.any()
    assert not fresh.any() and second.receipt.verify_zero_status == 0
    print(f"Episode wipe {receipt}")


def test_exception_and_quarantine(runner):
    with pytest.raises(LookupError):
        with runner.open_episode() as aborted:
            data = aborted.allocate(129)
            data.fill(91)
            raise LookupError("exercise exception cleanup")
    assert not data.any() and aborted.receipt.verify_zero_status == 0
    assert aborted.receipt.wiped_bytes >= 192 and aborted.receipt.wiped_bytes % 64 == 0
    try:
        peer = CpuSmeRunner()
        with peer.open_episode() as live:
            peer_data = live.allocate(7)
            peer_data.fill(17)
            with runner.open_episode() as failed:
                failed.allocate(65).fill(0xD5)
                failed.inject_wipe_fault_for_test()
            with pytest.raises(RuntimeError):
                live.allocate(1)
            with pytest.raises(RuntimeError):
                peer.barrier_us()
        assert live.receipt.verified_zero and not peer_data.any()
        receipt = failed.receipt
        assert not receipt.verified_zero and receipt.verify_zero_status != 0
        assert receipt.quarantine_triggered
        with pytest.raises(RuntimeError):
            with runner.open_episode():
                pytest.fail("quarantined runner accepted an episode")
        print(f"Injected wipe fault {receipt}")
    finally:
        runner.reset_quarantine_for_test()
    with runner.open_episode() as recovered:
        recovered.allocate(1).fill(1)
    assert recovered.receipt.verify_zero_status == 0


@pytest.mark.parametrize("fallback", [False, True])
def test_readonly_slab_does_not_prevent_wipe(monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr(cpu_runner, "load_cpu_sme_ext", lambda: None)
    cpu = CpuSmeRunner()
    assert (cpu.ext is None) == fallback
    try:
        with pytest.raises((ValueError, BufferError)):
            with cpu.open_episode() as session:
                for _ in range(4):
                    session.allocate(65)
                slabs = tuple(session.slabs)
                for slab in slabs:
                    slab.fill(0x5A)
                slabs[0].flags.writeable = slabs[2].flags.writeable = False
        assert not slabs[1].any() and not slabs[3].any()
        assert cpu.quarantined and not session.slabs
        assert session.receipt.quarantine_triggered and not session.receipt.verified_zero
        assert session.receipt.verify_zero_status != 0
        if cpu.ext is not None:
            assert cpu.ext.is_quarantined()
    finally:
        cpu.reset_quarantine_for_test()


def test_native_wipe_skips_invalid_slab(runner):
    first, last = np.full((2, 31), 0x5A, np.uint8)
    invalid = np.ones(9, np.int32)
    try:
        with pytest.raises((ValueError, BufferError)):
            runner.ext.wipe((first, bytes(7), invalid, last), False)
        assert not first.any() and not last.any()
        assert invalid.all()
        assert runner.ext.is_quarantined()
    finally:
        runner.reset_quarantine_for_test()


def test_native_quarantine_blocks_inflight_peer(monkeypatch, runner):
    """A peer already past Python's check must still fail at native submission."""
    peer = CpuSmeRunner()
    ext = runner.ext
    assert ext is not None and ext is peer.ext
    submit, verified = Event(), Event()
    gemm, wipe = ext.gemm, ext.wipe

    def paused_gemm(*args):
        submit.set()
        assert verified.wait(timeout=10)
        return gemm(*args)

    def paused_wipe(*args):
        status = wipe(*args)
        assert status
        verified.set()
        # Keep the Python caller from publishing quarantine until the peer
        # has attempted native dispatch. Native verification must suffice.
        with pytest.raises(RuntimeError, match="^CPU runtime quarantined$"):
            future.result(timeout=10)
        return status

    x = np.ones((2, 2), np.float32)
    run = peer.prepare_gemm(x, x, kind="fp32")
    monkeypatch.setattr(ext, "gemm", paused_gemm)
    monkeypatch.setattr(ext, "wipe", paused_wipe)
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(run)
            assert submit.wait(timeout=10)
            with runner.open_episode() as failed:
                failed.inject_wipe_fault_for_test()
            assert failed.receipt.quarantine_triggered and ext.is_quarantined()
            assert ext.device_info()["quarantined"] and runner.device_info()["quarantined"]
            assert runner.quarantined and peer.quarantined
            with pytest.raises(RuntimeError, match="^CPU runtime quarantined$"):
                ext.open_episode()
            with pytest.raises(RuntimeError, match="^CPU runtime quarantined$"):
                ext.barrier_us(1, False)
    finally:
        runner.reset_quarantine_for_test()
    assert not ext.is_quarantined() and not peer.quarantined


def test_fallback_quarantine_blocks_concurrent_peer_during_rewipe(monkeypatch):
    """Fallback quarantine must publish before rewipe and serialize peer admission."""
    monkeypatch.setattr(cpu_runner, "load_cpu_sme_ext", lambda: None)
    runner = CpuSmeRunner()
    peer = CpuSmeRunner()
    assert runner.ext is None and peer.ext is None
    in_rewipe, allow_finish = Event(), Event()
    observed = {}

    class _SpySlab:
        def __init__(self, buf):
            self._buf = buf
            self._fills = 0

        def fill(self, value):
            self._fills += 1
            if self._fills == 2:
                in_rewipe.set()
                assert allow_finish.wait(timeout=10)
            self._buf.fill(value)

        def any(self):
            return self._buf.any()

        def __len__(self):
            return len(self._buf)

        def __setitem__(self, idx, val):
            self._buf[idx] = val

    x = np.ones((1, 1), np.float32)

    def peer_call():
        assert in_rewipe.wait(timeout=10)
        observed["during_rewipe_quarantined"] = peer.quarantined
        allow_finish.set()
        with pytest.raises(RuntimeError, match="^CPU runtime quarantined$"):
            peer.fp32_gemm(x, x)

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(peer_call)
            with runner.open_episode() as failed:
                failed.allocate(64).fill(7)
                failed.slabs[-1] = _SpySlab(failed.slabs[-1])
                failed.inject_wipe_fault_for_test()
            future.result(timeout=10)
        assert observed["during_rewipe_quarantined"] is True
        assert failed.receipt.verify_zero_status == 1
        assert failed.receipt.quarantine_triggered is True
        assert not failed.slabs and peer.quarantined
        with pytest.raises(RuntimeError, match="^CPU runtime quarantined$"):
            with peer.open_episode():
                pytest.fail("quarantined fallback peer accepted an episode")
    finally:
        runner.reset_quarantine_for_test()
    assert not peer.quarantined


def test_live_cpu_probe():
    driver = CpuSmeProbeDriver()
    assert isinstance(driver, ProbeDriver)
    start = perf_counter()
    profile, rows = driver.probe()
    elapsed = perf_counter() - start
    if driver.native and "M5 Ultra" in profile.key.sku:
        assert elapsed < 3
        assert profile.matrix_rate("bf16") > .2 and profile.matrix_rate("s8") > .2
        assert max(profile.issue_us, profile.serial_drain_us) < 50
    assert profile.key == driver.device_key()
    assert TargetProfile.from_dict(profile.to_dict()) == profile
    assert driver.receipt.verify_zero_status == 0 and driver.receipt.verified_zero
    assert all(row.valid and not row.synthetic and row.wall_ns == row.gpu_ns for row in rows)
    samples = {(row.kind, row.variant): row for row in rows}
    for name, rate in (("read", profile.dram_read_gbs), ("write", profile.dram_write_gbs),
                       ("copy", profile.dram_rw_gbs)):
        row = samples["dram", name]
        assert rate == pytest.approx((row.read_bytes + row.write_bytes) / median(row.wall_ns))
    for name in ("bf16", "s8", "fp32"):
        row = samples["matrix", name]
        assert profile.matrix_rate(name) == pytest.approx(row.ops / (median(row.wall_ns) * 1000))
    assert profile.issue_us == median(samples["barrier", "fast"].wall_ns) / 1000
    assert profile.serial_drain_us == median(samples["barrier", "wide"].wall_ns) / 1000
    gather = samples["moe_gather", "q4_g64"]
    assert profile.bw_coh_1tg_gbs == pytest.approx(gather.read_bytes / median(gather.wall_ns))
    print(f"{profile.key.arch} probe seconds={elapsed} barrier fast/wide us={profile.issue_us}/{profile.serial_drain_us} "
          f"TOP/s={dict(profile.matrix_tops)} DRAM read/write/copy GB/s="
          f"{profile.dram_read_gbs}/{profile.dram_write_gbs}/{profile.dram_rw_gbs} "
          f"Q4 gather GB/s={profile.bw_coh_1tg_gbs} wipe={driver.receipt}")


@pytest.mark.parametrize("fallback", [False, True])
def test_bound_round_and_abba(fallback, monkeypatch):
    if fallback:
        monkeypatch.setattr(cpu_runner, "load_cpu_sme_ext", lambda: None)
    runner = CpuSmeRunner()
    assert (runner.ext is None) == fallback
    assert isinstance(runner, RoundRunner)
    ctrl, ro = ep.StorageClass.CTRL_IO, ep.StorageClass.WEIGHT_RO
    slots = (ep.BufferSlot(0, "control", ctrl, 256),
             ep.BufferSlot(1, "output", ctrl, 12, dtype="float32", shape=(1, 3)),
             ep.BufferSlot(2, "weights", ro, 24, dtype="float32", shape=(2, 3), wipe_on_exit=False),
             ep.BufferSlot(3, "row", ep.StorageClass.EPISODE_RW, 8, dtype="float32", shape=(1, 2)))
    args = (ep.BufferBinding(0, 3, 0, AccessMode.READ),
            ep.BufferBinding(1, 2, 0, AccessMode.READ),
            ep.BufferBinding(2, 1, 0, AccessMode.WRITE))
    node = ep.LaunchNode("product", "linear", (1, 1, 1), (1, 1, 1), 0, args)
    epochs = (ep.EpochStep(0, False, ep.BarrierKind.NONE, (), (node,)),)
    kernel = ep.KernelArtifactRef("linear", "fp32_gemm", "cpu")
    plan = ep.build_execution_plan(1, slots, epochs, (kernel,), rcb_slot=0, out_slot=1)
    assert runner.compile_and_verify(plan)
    weights = np.arange(6, dtype=np.float32).reshape(2, 3)
    row = np.array([[1, 2]], np.float32)
    bindings = EpisodeBindings(((2, memoryview(weights).toreadonly()), (3, row)))
    expected = ref.blocked_matmul(row, weights)
    rcb = ep.make_rcb().pack()
    with runner.open_episode(runner.compile_buckets((plan,)), bindings) as session:
        assert isinstance(session, EpisodeSession)
        run = runner.prepare_gemm(row, weights, kind="fp32")
        weights.fill(4)  # Before the first bound pack, while the snapshot is live.
        with pytest.raises(ValueError):
            session.submit(1, bytes(10))
        ticket = session.submit(1, rcb, sync=False)
        assert ticket.completed and session.wait(ticket).wall_ms >= 0
        output = session.read_output()
        assert output.readonly
        np.testing.assert_allclose(np.frombuffer(output, np.float32), expected[0], atol=1e-5)
        # A read-only view may still have a mutable exporter. Both bound
        # rounds and prepared calls use snapshots, direct calls see edits.
        weights.fill(7)
        _error(run(), expected, 1e-5)
        _error(runner.fp32_gemm(row, weights), ref.blocked_matmul(row, weights), 1e-5)
        ticket = session.submit(1, rcb)
        np.testing.assert_allclose(np.frombuffer(session.read_output(), np.float32),
                                   expected[0], atol=1e-5)
        arm = session, 1, rcb
        footprint = session.wait(ticket).allocator_bytes
        assert min(runner.benchmark_abba(arm, arm, blocks=2)) > 0
        assert session.wait(session.submit(1, rcb)).allocator_bytes == footprint
    assert session.receipt.wiped_slots == (0, 1, 3) and not any(output)
    assert session.receipt.verify_zero_status == 0
    assert weights.sum() == 42 and row.sum() == 3
    with pytest.raises(RuntimeError):
        session.submit(1, rcb)
    assert runner.benchmark_abba(lambda: 1.25, lambda: 2.5) == (1.25, 2.5)


@pytest.mark.parametrize("fallback", [False, True])
def test_packing_and_dense_mlp(fallback, monkeypatch):
    if fallback:
        def unavailable():
            raise RuntimeError("no compiler")
        monkeypatch.setattr("selkie.backends.cpu_sme.runner.load_cpu_sme_ext", unavailable)
    cpu = CpuSmeRunner()
    assert (cpu.ext is None) == fallback
    rng = np.random.default_rng(49)
    x = rng.standard_normal((3, 17), dtype=np.float32) / 4
    g, u = rng.standard_normal((2, 35, 17), dtype=np.float32) / 4
    d = rng.standard_normal((17, 35), dtype=np.float32) / 4
    with cpu.open_episode() as session:
        packed = cpu.pack_b(g.T)
        assert packed.shape == (2, 9, 2, 32)
        expected = (bf16_fence_np(g.T).view(np.uint32) >> 16).astype(np.uint16)
        panels = packed.transpose(1, 2, 0, 3).reshape(18, 64)
        np.testing.assert_array_equal(panels[:17, :35], expected)
        assert not panels[17].any() and not panels[:, 35:].any()
        active = ref._act((ref._linear(x, g), ref._linear(x, u)), dict(op="swiglu"))
        result = cpu.dense_mlp_block(x, g, u, d, kind="fp32")
        _error(result, ref._linear(active, d), 5e-6)
        run = cpu.prepare_gemm(x, g.T)
        _error(run(), ref.blocked_matmul(bf16_fence_np(x), bf16_fence_np(g.T)), 5e-5)
        if fallback:
            _, rows, ids, weights = _experts()
            data = pack_q4_g64(weights)
            _error(cpu.moe_gemv_q4_g64(rows, ids, *data),
                   _gather(rows, ids, unpack_q4_g64(*data)), 1e-4)
    assert session.receipt.verified_zero and not packed.any() and not result.any()
    with pytest.raises(RuntimeError):
        run()


def test_buffer_contract(runner):
    a = np.ones((2, 3), np.float32)
    b = np.ones((3, 4), np.float32)
    with pytest.raises(ValueError):
        runner.ext.gemm(0, a, b, np.empty((2, 4), np.float32), 3, 0)
    with pytest.raises(ValueError):
        runner.ext.vector(2, a, a.ravel(), None, a, 3, 0., 0., False, 0)
    with pytest.raises(ValueError):
        runner.rope(a, b, 1)
    with pytest.raises(ValueError):
        runner.int8_gemm(a, b)
    with pytest.raises(ValueError):
        runner.moe_gemv_q4_g64(a, np.array([[0], [1]], np.int32),
                               np.zeros((2, 3, 1), np.uint32), np.ones((2, 3, 1), np.float16))


def test_concurrent_runners_and_sleep_wakeup():
    from time import sleep

    def check(workers):
        runner = CpuSmeRunner(workers=workers)
        with runner.open_episode() as session:
            matrix = np.full((65, 33), workers, np.float32)
            call = runner.prepare_gemm(matrix, np.ones((33, 39), np.float32))
            for _ in range(6):
                np.testing.assert_allclose(call(), workers * 33, atol=1e-5)
            sleep(.002)  # longer than the spin budget
            result = call()
            np.testing.assert_allclose(result, workers * 33, atol=1e-5)
        assert not result.any() and session.receipt.verified_zero

    with ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(check, (1, 12, 24)))
