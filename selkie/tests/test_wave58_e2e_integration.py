"""Wave 58 Stage-4 end-to-end integration tests across Packages A, B, and C.

Exercises ext.cpp prepare58/run58 directly over Pkg B's multi-threaded HotPool
for all four Pkg C plan ops, plus quarantine fences, ABI aliasing rejection,
OrderPolicy EXACT/BOUNDED parity, LUT auto dispatch, and symbol-leak checks.
"""
from __future__ import annotations

import platform
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

import numpy as np
import pytest

from selkie.backends.cpu_sme import CpuSmeRunner, build_ext, cpu58_ops as ops
from selkie.backends.cpu_sme.runner import OrderPolicy


def _worker_counts(runner: CpuSmeRunner) -> list[int]:
    wide = runner.profile58["wide_cap"]
    return sorted({1, min(4, wide), min(8, wide)})


def _f32_from_bf16_bits(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _bf16_bits_from_f32(arr: np.ndarray) -> np.ndarray:
    u = np.asarray(arr, dtype=np.float32).view(np.uint32)
    return np.where(np.isnan(arr), 0x7FC0, (u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def test_e2e_masked_linear_block16_kn_q4_multithread():
    runner = CpuSmeRunner(max(1, min(8, CpuSmeRunner(1).profile58["wide_cap"])), fast_only=False)
    rng = np.random.default_rng(5801)
    m, n, k = 3, 64, 256
    x = rng.standard_normal((m, k), dtype=np.float32)
    w_bf16 = _bf16_bits_from_f32(rng.standard_normal((n, k), dtype=np.float32))
    w_f32 = _f32_from_bf16_bits(w_bf16)

    # Sparse BLOCK16 NK
    mask_blk = (rng.random((m, k // 16)) < 0.25).astype(np.uint8)
    ref_blk = ops.MaskedLinearPlan(m, n, k, kn=False, q4=False, workers=1).run(x, w_bf16, mask_blk)
    dense_mask = np.repeat(mask_blk, 16, axis=1).astype(np.float32)
    np.testing.assert_allclose(ref_blk, (x * dense_mask) @ w_f32.T, rtol=1e-5, atol=1e-4)

    for w in _worker_counts(runner):
        r = CpuSmeRunner(w, fast_only=False)
        out = np.empty((m, n), dtype=np.float32)
        plan = r.prepare58(
            ops.C58_MASKED_LINEAR, ops.C58_BLOCK16, (m, n, k, 0),
            (x, w_bf16, mask_blk), (out,), workers=w,
        )
        # Step through hysteresis (3+ steps) on real HotPool.
        for _ in range(4):
            out.fill(-999.0)
            r.run58(plan, (x, w_bf16, mask_blk), (out,))
            np.testing.assert_allclose(out, ref_blk, rtol=1e-5, atol=1e-4)

    # Sparse KN + Q4 (with scale & bias)
    mask_kn = (rng.random((m, k)) < 0.30).astype(np.uint8)
    codes = rng.integers(0, 16, (k, n), dtype=np.uint8)
    packed_kn = ops.pack_q4_kn(codes)
    groups = (k + 63) // 64
    scales_kn = rng.uniform(0.05, 0.2, (groups, n)).astype(np.float32)
    biases_kn = rng.uniform(-0.5, 0.5, (groups, n)).astype(np.float32)
    ref_kn = ops.MaskedLinearPlan(m, n, k, kn=True, q4=True, workers=1).run(
        x, packed_kn, mask_kn, scales_kn, biases_kn
    )
    w_q4 = codes.astype(np.float32) * np.repeat(scales_kn, 64, axis=0)[:k] + np.repeat(biases_kn, 64, axis=0)[:k]
    np.testing.assert_allclose(ref_kn, (x * mask_kn.astype(np.float32)) @ w_q4, rtol=1e-4, atol=1e-4)

    for w in _worker_counts(runner):
        r = CpuSmeRunner(w, fast_only=False)
        out = np.empty((m, n), dtype=np.float32)
        plan = r.prepare58(
            ops.C58_MASKED_LINEAR, ops.C58_KN | ops.C58_Q4, (m, n, k, 64),
            (x, packed_kn, mask_kn, scales_kn, biases_kn), (out,), workers=w,
        )
        for _ in range(4):
            out.fill(-999.0)
            r.run58(plan, (x, packed_kn, mask_kn, scales_kn, biases_kn), (out,))
            np.testing.assert_allclose(out, ref_kn, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
def test_e2e_kv_gather_prefetch_multithread(dtype):
    rng = np.random.default_rng(5802)
    t, d, page, count, ahead = 67, 48, 8, 12, 3
    if dtype is np.float32:
        k_buf = rng.standard_normal((t, d), dtype=np.float32)
        v_buf = rng.standard_normal((t, d), dtype=np.float32)
    else:
        k_buf = rng.integers(0, 65536, (t, d), dtype=np.uint16)
        v_buf = rng.integers(0, 65536, (t, d), dtype=np.uint16)
    page_ids = rng.integers(0, t // page, count, dtype=np.int32)
    ref_k, ref_v = ops.KvGatherPlan(page, ahead=ahead, prefetch=True).run(k_buf, v_buf, page_ids)

    base = CpuSmeRunner(1, fast_only=False)
    for w in _worker_counts(base):
        r = CpuSmeRunner(w, fast_only=False)
        k_out = np.empty_like(ref_k)
        v_out = np.empty_like(ref_v)
        plan = r.prepare58(
            ops.C58_KV_GATHER, ops.C58_PREFETCH, (t, d, page, count, ahead),
            (k_buf, v_buf, page_ids), (k_out, v_out), workers=w,
        )
        k_out.fill(0)
        v_out.fill(0)
        r.run58(plan, (k_buf, v_buf, page_ids), (k_out, v_out))
        np.testing.assert_array_equal(k_out, ref_k)
        np.testing.assert_array_equal(v_out, ref_v)

    # Out-of-bounds page id rejected cleanly without poisoning quarantine.
    bad_ids = page_ids.copy()
    bad_ids[-1] = t // page
    with pytest.raises(ValueError, match="CPU58 plan failed"):
        base.run58(plan, (k_buf, v_buf, bad_ids), (k_out, v_out))
    assert not base.ext.is_quarantined()


@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
def test_e2e_dfa_greedy_multithread(dtype):
    rng = np.random.default_rng(5803)
    states, vocab = 4, 256
    # State 0: 128 edges; State 1: tie-break edges; State 2: single edge; State 3: empty.
    edges = {
        0: (np.sort(rng.choice(vocab, 128, replace=False)).astype(np.int32),
            rng.integers(0, states, 128, dtype=np.int32)),
        1: (np.array([50, 12, 37, 5], dtype=np.int32), np.array([2, 0, 1, 3], dtype=np.int32)),
        2: (np.array([99], dtype=np.int32), np.array([0], dtype=np.int32)),
        3: (np.array([], dtype=np.int32), np.array([], dtype=np.int32)),
    }
    offsets = np.zeros(states + 1, dtype=np.uint32)
    toks, dsts = [], []
    for s in range(states):
        t_s, d_s = edges[s]
        toks.append(t_s)
        dsts.append(d_s)
        offsets[s + 1] = offsets[s] + len(t_s)
    legal_ids = np.concatenate(toks)
    dests = np.concatenate(dsts)

    if dtype is np.float32:
        logits = rng.standard_normal(vocab, dtype=np.float32)
        logits[[50, 12, 37, 5]] = [1.5, 4.0, 4.0, 2.0]
    else:
        logits = _bf16_bits_from_f32(rng.standard_normal(vocab, dtype=np.float32))
        logits[[50, 12, 37, 5]] = _bf16_bits_from_f32(np.array([1.5, 4.0, 4.0, 2.0], dtype=np.float32))

    ref = ops.DfaGreedyPlan(offsets, legal_ids, dests, vocab, dtype=dtype)
    expected_0 = ref.run(logits, 0)
    expected_1 = ref.run(logits, 1)
    assert expected_1 == (12, 0)  # lowest token id breaks tie

    base = CpuSmeRunner(1, fast_only=False)
    for w in _worker_counts(base):
        r = CpuSmeRunner(w, fast_only=False)
        out = np.full(2, -1, dtype=np.int32)
        plan = r.prepare58(
            ops.C58_DFA_GREEDY, ops.C58_FROZEN, (states, vocab, 0),
            (logits, offsets, legal_ids, dests), (out,), workers=w,
        )
        r.run58(plan, (logits, offsets, legal_ids, dests), (out,), (states, vocab, 0))
        assert (int(out[0]), int(out[1])) == expected_0
        r.run58(plan, (logits, offsets, legal_ids, dests), (out,), (states, vocab, 1))
        assert (int(out[0]), int(out[1])) == expected_1
        with pytest.raises(ValueError, match="CPU58 plan failed"):
            r.run58(plan, (logits, offsets, legal_ids, dests), (out,), (states, vocab, 3))
        assert not r.ext.is_quarantined()


def test_e2e_bf16_dict_all_modes_multithread():
    rng = np.random.default_rng(5804)
    n, k = 96, 512  # 3 panels of 32 cols each
    w_logical = np.empty((n, k), dtype=np.uint16)

    # Panel 0 (rows 0..31): TOP15 (only 6 exponents, tiny escapes).
    exps0 = rng.choice(np.arange(118, 124, dtype=np.uint16), size=(32, k))
    sm0 = rng.integers(0, 128, size=(32, k), dtype=np.uint16)
    w_logical[:32] = (exps0 << 7) | sm0

    # Panel 1 (rows 32..63): ROW_LOCAL_K256 (<= 16 exponents per (row, 256-tile), > 16 globally).
    for row in range(32):
        for tile in range(2):
            base_exp = 100 + (row % 8) * 10 + tile * 3
            exps = rng.integers(base_exp, base_exp + 12, size=256, dtype=np.uint16)
            sm = rng.integers(0, 128, size=256, dtype=np.uint16)
            w_logical[32 + row, tile * 256:(tile + 1) * 256] = (exps << 7) | sm

    # Panel 2 (rows 64..95): RAW (uniform random normal exponents, incompressible).
    exps2 = rng.integers(100, 145, size=(32, k), dtype=np.uint16)
    sm2 = rng.integers(0, 128, size=(32, k), dtype=np.uint16)
    w_logical[64:] = (exps2 << 7) | sm2

    w_packed = ops.pack_bf16_panel(w_logical)
    x_logical = _bf16_bits_from_f32(rng.standard_normal((1, k), dtype=np.float32))
    x_packed = ops.pack_bf16_panel(x_logical)

    ref_plan = ops.Bf16DictPlan(w_packed, n, k)
    modes = ref_plan.stats()["modes"]
    assert set(modes) == {ops.MODE_TOP15, ops.MODE_ROW_LOCAL_K256, ops.MODE_RAW}, modes
    ref_out = ref_plan.run(x_packed)
    # Compare against exact 256-element partial-drain ordered FMA reference.
    xf = _f32_from_bf16_bits(x_logical).reshape(-1)
    wf = _f32_from_bf16_bits(w_logical)
    oracle = np.zeros((1, n), dtype=np.float32)
    for start in range(0, k, 256):
        acc = np.zeros(n, dtype=np.float32)
        for idx_k in range(start, min(k, start + 256)):
            acc = (acc.astype(np.float64) + xf[idx_k].astype(np.float64) * wf[:, idx_k].astype(np.float64)).astype(np.float32)
        oracle[0] += acc
    np.testing.assert_allclose(ref_out, oracle, rtol=1e-5, atol=1e-4)

    base = CpuSmeRunner(1, fast_only=False)
    for w in _worker_counts(base):
        r = CpuSmeRunner(w, fast_only=False)
        out = np.empty((1, n), dtype=np.float32)
        plan = r.prepare58(
            ops.C58_BF16_DICT, ops.C58_ALLOW_DICT | ops.C58_FROZEN, (n, k, 0),
            (x_packed, w_packed), (out,), workers=w,
        )
        out.fill(-999.0)
        r.run58(plan, (x_packed, w_packed), (out,))
        np.testing.assert_allclose(out, ref_out, rtol=1e-5, atol=1e-4)


def test_e2e_aliasing_rejection_and_quarantine_fence():
    r = CpuSmeRunner(min(4, CpuSmeRunner(1).profile58["wide_cap"]), fast_only=False)
    rng = np.random.default_rng(5805)
    t, d, page, count = 16, 16, 4, 2
    k_buf = rng.standard_normal((t, d), dtype=np.float32)
    v_buf = rng.standard_normal((t, d), dtype=np.float32)
    ids = np.array([0, 1], dtype=np.int32)
    k_out = np.empty((count * page, d), dtype=np.float32)
    v_out = np.empty((count * page, d), dtype=np.float32)

    # Output overlapping input must be rejected.
    with pytest.raises(ValueError):
        r.prepare58(ops.C58_KV_GATHER, ops.C58_PREFETCH, (t, d, page, count, 1),
                    (k_buf, v_buf, ids), (k_buf[:count * page], v_out))
    # Two outputs overlapping each other must be rejected.
    with pytest.raises(ValueError):
        r.prepare58(ops.C58_KV_GATHER, ops.C58_PREFETCH, (t, d, page, count, 1),
                    (k_buf, v_buf, ids), (k_out, k_out))
    # Negative workers or workers > cap rejected.
    with pytest.raises(ValueError):
        r.prepare58(ops.C58_KV_GATHER, ops.C58_PREFETCH, (t, d, page, count, 1),
                    (k_buf, v_buf, ids), (k_out, v_out), workers=-1)
    with pytest.raises(ValueError):
        r.prepare58(ops.C58_KV_GATHER, ops.C58_PREFETCH, (t, d, page, count, 1),
                    (k_buf, v_buf, ids), (k_out, v_out), workers=r.profile58["wide_cap"] + 1)

    plan = r.prepare58(ops.C58_KV_GATHER, ops.C58_PREFETCH, (t, d, page, count, 1),
                       (k_buf, v_buf, ids), (k_out, v_out), workers=r.workers)
    # Foreign/non-capsule handle rejected.
    with pytest.raises(ValueError, match="foreign CPU58 plan"):
        r.run58(object(), (k_buf, v_buf, ids), (k_out, v_out))
    # Output overlapping input on run58 rejected without corrupting source.
    snap = k_buf.copy()
    with pytest.raises(ValueError):
        r.run58(plan, (k_buf, v_buf, ids), (k_buf[:count * page], v_out))
    np.testing.assert_array_equal(k_buf, snap)

    # Trigger quarantine via wipe fault; verify prepare58 & run58 both refuse.
    slab = bytearray(64)
    try:
        assert r.ext.wipe((slab,), True) == 1
        assert r.ext.is_quarantined()
        with pytest.raises(RuntimeError, match="quarantined"):
            r.run58(plan, (k_buf, v_buf, ids), (k_out, v_out))
        with pytest.raises(RuntimeError, match="quarantined"):
            r.prepare58(ops.C58_KV_GATHER, ops.C58_PREFETCH, (t, d, page, count, 1),
                        (k_buf, v_buf, ids), (k_out, v_out))
    finally:
        r.reset_quarantine_for_test()
    assert not r.ext.is_quarantined()
    assert not r.quarantined
    # Plan remains usable after quarantine is explicitly cleared in test.
    r.run58(plan, (k_buf, v_buf, ids), (k_out, v_out))
    np.testing.assert_array_equal(k_out, k_buf[:count * page])


def test_e2e_bench_full_default_workers_and_episode_guard():
    rng = np.random.default_rng(5808)
    m, n, k = 1, 16, 64
    x = rng.standard_normal((m, k), dtype=np.float32)
    w = _bf16_bits_from_f32(rng.standard_normal((n, k), dtype=np.float32))
    mask = np.ones((m, k // 16), dtype=np.uint8)
    out = np.empty((m, n), dtype=np.float32)

    # C58_BENCH_FULL is accepted as a scheduling flag across prepare58/run58.
    r_full = CpuSmeRunner(min(4, CpuSmeRunner(1).profile58["wide_cap"]), fast_only=False, benchmark_full=True)
    plan_full = r_full.prepare58(ops.C58_MASKED_LINEAR, ops.C58_BLOCK16 | ops.C58_BENCH_FULL,
                                 (m, n, k, 0), (x, w, mask), (out,))
    r_full.run58(plan_full, (x, w, mask), (out,))
    assert r_full.pool58["benchmark_full"] or r_full.pool58["active"] == 1

    # Default workers=0 on ext.prepare58 must resolve to fast_cap, not wide_cap.
    r = CpuSmeRunner(1, fast_only=False)
    plan_default = r.ext.prepare58(ops.C58_MASKED_LINEAR, ops.C58_BLOCK16,
                                   (m, n, k, 0), (x, w, mask), (out,), 0)
    r.ext.run58(plan_default, (x, w, mask), (out,))
    assert r.pool58["active"] <= r.profile58["fast_cap"]

    # prepare58 inside open_episode() is rejected so frozen weights cannot outlive wipe.
    with r.open_episode():
        with pytest.raises(RuntimeError, match="open_episode"):
            r.prepare58(ops.C58_MASKED_LINEAR, ops.C58_BLOCK16, (m, n, k, 0), (x, w, mask), (out,))


def test_e2e_order_policy_exact_and_bounded_parity():
    rng = np.random.default_rng(5806)
    a_f32 = rng.standard_normal((5, 130), dtype=np.float32)
    b_f32 = rng.standard_normal((130, 35), dtype=np.float32)
    a_i8 = rng.integers(-64, 64, (5, 128), dtype=np.int8)
    b_i8 = rng.integers(-64, 64, (128, 35), dtype=np.int8)
    a_bf = _f32_from_bf16_bits(_bf16_bits_from_f32(a_f32))
    b_bf = _f32_from_bf16_bits(_bf16_bits_from_f32(b_f32))
    ref_bf = a_bf @ b_bf

    r1 = CpuSmeRunner(1, fast_only=False)
    for w in _worker_counts(r1):
        rw = CpuSmeRunner(w, fast_only=False)
        for policy in ("ordered", OrderPolicy.BOUNDED):
            got_bf = rw.bf16_gemm(a_bf, b_bf, order_policy=policy)
            np.testing.assert_allclose(got_bf, ref_bf, rtol=1e-4, atol=2e-3)
        np.testing.assert_allclose(rw.fp32_gemm(a_f32, b_f32), a_f32 @ b_f32, rtol=1e-4, atol=1e-3)
        # Integer GEMM is bit-exact across worker counts and accepts OrderPolicy.EXACT via prepare_gemm.
        ref_i8 = a_i8.astype(np.int32) @ b_i8.astype(np.int32)
        np.testing.assert_array_equal(rw.int8_gemm(a_i8, b_i8), ref_i8)
        np.testing.assert_array_equal(
            rw.prepare_gemm(a_i8, b_i8, "int8", order_policy=OrderPolicy.EXACT)(), ref_i8
        )
    # NumPy fallback path also handles explicit OrderPolicy.EXACT for INT8.
    r_fb = CpuSmeRunner(1, fast_only=False)
    r_fb.ext = None
    np.testing.assert_array_equal(
        r_fb.prepare_gemm(a_i8, b_i8, "int8", order_policy=OrderPolicy.EXACT)(),
        a_i8.astype(np.int32) @ b_i8.astype(np.int32),
    )


def test_e2e_lut_byte16_and_packed4_auto_parity():
    r = CpuSmeRunner(1, fast_only=False)
    rng = np.random.default_rng(5807)
    table = rng.integers(0, 256, 16, dtype=np.uint8)
    codes = rng.integers(0, 16, 4096, dtype=np.uint8)
    expected = table[codes].tobytes()
    assert r.lut58_apply("byte_lut16", table, codes, len(codes), backend="auto").tobytes() == expected
    assert r.lut58_apply("byte_lut16", table, codes, len(codes), backend="scalar").tobytes() == expected
    packed4 = (codes[0::2] | (codes[1::2] << 4)).astype(np.uint8)
    assert r.lut58_apply("Q4", table, packed4, len(codes), backend="auto").tobytes() == expected
    assert r.lut58_apply("Q4", table, packed4, len(codes), backend="scalar").tobytes() == expected
    lut_info = r.ext.lut58_info()
    if lut_info["neon"]:
        assert r.lut58_apply("byte_lut16", table, codes, len(codes), backend="neon").tobytes() == expected
        assert r.lut58_apply("Q4", table, packed4, len(codes), backend="neon").tobytes() == expected
    if lut_info["luti4"]:
        assert r.lut58_apply("byte_lut16", table, codes, len(codes), backend="luti4").tobytes() == expected
        assert r.lut58_apply("Q4", table, packed4, len(codes), backend="luti4").tobytes() == expected


def test_e2e_pkg_c_zero_symbol_leaks_and_wheel_config():
    # Verify Pkg C standalone library exports strictly the 4 ABI symbols.
    lib_path = ops._library()._name
    nm_args = ["nm", "-gU", lib_path] if sys.platform == "darwin" else ["nm", "-D", "--defined-only", lib_path]
    out = subprocess.check_output(nm_args, text=True)
    exported = sorted(
        line.split()[-1].lstrip("_")
        for line in out.splitlines()
        if len(line.split()) >= 3 and line.split()[1] in ("T", "W")
    )
    assert exported == ["cpu58_c_init", "cpu58_c_run", "cpu58_c_size", "cpu58_c_work"], exported

    # Verify the integrated _selkie_cpu_sme links all 4 cpu58_c_* symbols with
    # zero selkie::cpu58::* namespace symbol leaks.
    root = Path(build_ext.__file__).resolve().parent
    compiler, flags, arch, mode = build_ext._matrix(True)
    features = build_ext._features((*compiler, *flags), arch, build_ext._digest(True))
    if arch == "arm" and "-DCPU58_HAS_NEON" in features:
        mode = "-DSELKIE_NEON"
    elif arch == "x86" and "-DCPU58_HAS_AVX2" in features:
        mode = "-DSELKIE_X86"
    else:
        mode = "-DSELKIE_PORTABLE"
    common = [*compiler, *flags, mode, "-DCPU58_EXE=nullptr", "-DSELKIE_CPU58_PLANS", *features]
    sources = [root / n for n in (
        "ext.cpp", "portable_kernels.cpp", "cpu58_profile.cpp",
        "cpu58_pick.cpp", "cpu58_lut.cpp", "cpu58_ragged.cpp",
        "cpu58_plans.cpp", "cpu58_sparse.cpp", "cpu58_kv.cpp",
        "cpu58_dfa.cpp", "cpu58_dict.cpp",
    )]
    if arch == "x86":
        common.append("-DCPU58_REPORT_ONLY")
        sources.append(root / "cpu58_probe_x86.cpp")
    if mode == "-DSELKIE_NEON":
        sources.extend((root / "cpu58_ordered_arm.cpp", root / "cpu58_arm_dot.cpp"))
    elif mode == "-DSELKIE_X86":
        sources.extend((root / "cpu58_ordered_x86.cpp", root / "cpu58_x86_dot.cpp"))
    link = ["-shared", "-undefined", "dynamic_lookup"] if sys.platform == "darwin" else ["-shared"]
    with tempfile.TemporaryDirectory(dir=build_ext._exec_build_root()) as tmp:
        so = Path(tmp, "_selkie_cpu_sme_symcheck.so")
        build_ext._run([*common, *link, "-I" + sysconfig.get_path("include"), *sources, "-o", so], tmp)
        nm_so = ["nm", "-gU", str(so)] if sys.platform == "darwin" else ["nm", "-D", "--defined-only", str(so)]
        text = subprocess.check_output(nm_so, text=True)
        syms = sorted({
            line.split()[-1].lstrip("_")
            for line in text.splitlines()
            if len(line.split()) >= 3 and line.split()[1] in ("T", "W", "D", "B", "R", "S")
        })
        for required in ("cpu58_c_init", "cpu58_c_run", "cpu58_c_size", "cpu58_c_work",
                         "PyInit__selkie_cpu_sme"):
            assert required in syms, f"missing {required} in {syms}"
        leaked_ns = [s for s in syms if "cpu58" in s and "selkie" in s and s != "PyInit__selkie_cpu_sme"]
        assert not leaked_ns, f"leaked internal cpu58 symbols: {leaked_ns}"

    # Verify pyproject.toml declares **/*.S for SME2 assembly assets.
    pyproject = Path(build_ext.__file__).resolve().parents[3] / "pyproject.toml"
    assert '"**/*.S"' in pyproject.read_text(), "pyproject.toml missing **/*.S package-data"
