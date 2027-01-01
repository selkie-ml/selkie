"""Wave 58 packed arithmetic, lookup primitives and microkernel parity."""
import os
import platform

import numpy as np
import pytest

from selkie.backends.cpu_sme import Contract58, CpuSmeRunner, build_ext
from selkie.contracts import OrderPolicy


@pytest.fixture(scope="module")
def r():
    return CpuSmeRunner(4)


def test_native_selection(r):
    if os.environ.get("SELKIE_CPU_SME_PORTABLE") == "1":
        assert r.info()["portable_only"] and r.profile58["usable"] == 0
    elif platform.machine().lower() in ("arm64", "aarch64"):
        assert r.info()["has_neon"], build_ext.disassembly_check()


@pytest.mark.parametrize("k", [1, 2, 3, 15, 16, 31, 32, 63, 64, 255, 256, 257, 4095, 4096])
def test_ordered_bf16(r, k):
    rng = np.random.default_rng(k)
    n = (k % 4)*32+17
    a = rng.normal(size=(1, k)).astype("f")
    b = rng.normal(size=(k, n)).astype("f")
    # ORDERED M>1 is the portable FMA oracle.
    ref = r.bf16_gemm(np.repeat(a, 2, axis=0), b, order_policy=OrderPolicy.ORDERED)[0]
    pa = np.full((1, (k+1)//2, 32, 2), 0, "H")
    pb = r.pack_b(b).swapaxes(-1, -2)
    r.ext.pack(0, a, pa, False, 1)
    if k%2:
        pa[:, -1, :, 1] = pb[:, -1, :, 1] = 0x4100
    dst = np.full(n+2, 7, "f")
    for workers in (1, 4):
        r.ext.gemm(0, pa, pb, dst[1:-1].reshape(1, n), k, workers, False, 1)
        assert dst[0] == dst[-1] == 7
        assert dst[1:-1].tobytes() == ref.tobytes()
        assert r.last58["contract"] == Contract58.ORDERED
        if r.info()["has_neon"]:
            assert r.last58["kernel"] == 2


@pytest.mark.parametrize("bits", [0x8000, 1, 0x8001, 0x7f80, 0xff80, 0x7fc1])
def test_guard_and_contracts(r, bits):
    a = np.array([[bits]], "H")
    b = np.array([[0x3f80]], "H")
    for x, y in ((a, b), (b, a)):
        out = r.bf16_gemm(x, y, order_policy=OrderPolicy.ORDERED)
        if bits != 0x8000:
            assert r.last58["fallback_reason"] == "bf16_guard"
        expected = r.bf16_gemm(np.repeat(x, 2, axis=0), y, order_policy=OrderPolicy.ORDERED)
        assert out.tobytes() == expected[0].tobytes()
    r.bf16_gemm(b, b)
    assert r.last58["contract"] == Contract58.BOUNDED
    r.bf16_gemm(b, b, order_policy=Contract58.FULL_K)
    assert r.last58["contract"] == Contract58.FULL_K


def test_partial_reset_and_full_k(r):
    a = np.ones((1, 258), "f")
    b = np.zeros((258, 1), "f")
    b[0], b[-2], b[-1] = 2**25, -(2**25), 1
    assert r.bf16_gemm(a, b, order_policy="ordered").item() == 0
    # An unmatched final term survives the full-K reduction.
    b = np.append(b[:257], np.array([[0], [1]], "f"), axis=0)
    assert r.bf16_gemm(np.ones((1, 259), "f"), b, order_policy="full_k").item() == 1


@pytest.mark.parametrize("k", [1, 3, 256, 257, 513])
def test_fp16_widening(r, k):
    rng = np.random.default_rng(k)
    a = rng.uniform(-1, 1, size=(3, k)).astype("e")
    b = rng.uniform(-1, 1, size=(k, 35)).astype("e")
    panels = r.pack_b(b, "fp16_f32")
    assert panels.shape == (2, (k+1)//2, 2, 32) and panels.dtype == np.float16
    ordered = r.fp16_f32_gemm(a, b, order_policy="ordered")
    assert ordered.dtype == np.float32
    np.testing.assert_allclose(ordered, a.astype("d") @ b.astype("d"), atol=2e-5, rtol=1e-5)
    np.testing.assert_allclose(r.prepare_gemm(a, b, "fp16_f32")(), ordered, atol=2e-5, rtol=1e-5)


@pytest.mark.parametrize("kind,bits,entries", [
    ("byte_lut16", 8, 16), ("byte_lut64", 8, 64), ("T2", 2, 3), ("Q2", 2, 4),
    ("Q3", 3, 8), ("Q4", 4, 16), ("V16", 4, 16)])
def test_lookup(r, kind, bits, entries):
    rng = np.random.default_rng(entries)
    table = rng.integers(0, 256, entries, dtype="B")
    codes = rng.integers(0, entries, 1031, dtype="B")
    values = (codes[:, None] >> np.arange(bits)) & 1
    src = np.packbits(values.astype("B"), bitorder="little")
    for backend, enabled in dict(r.ext.lut58_info(), auto=True).items():
        if not enabled or backend == "vbmi" and entries != 64:
            continue
        if backend.startswith("luti") and backend != f"luti{bits}":
            continue
        got = r.lut58_apply(kind, table, src, len(codes), backend=backend)
        assert got.tobytes() == table[codes].tobytes()
    with pytest.raises(ValueError):
        r.lut58_apply(kind, table[:-1], src, len(codes))
    with pytest.raises(ValueError):
        r.lut58_apply(kind, table, src[:-1], len(codes))
    if bits == 8 or kind == "T2":
        src[0] = 255
        with pytest.raises(ValueError):
            r.lut58_apply(kind, table, src, len(codes))


@pytest.mark.parametrize("m", [1, 2, 4, 8, 16, 32])
@pytest.mark.parametrize("n,k", [(64, 64), (64, 256), (64, 1024), (256, 512), (35, 67)])
def test_micro_shapes(r, m, n, k):
    rng = np.random.default_rng(m)
    a = rng.integers(-128, 128, (m, k), dtype="b")
    b = rng.integers(-128, 128, (k, n), dtype="b")
    op = "eagle" if n == 256 else "gemm"
    for inline in (True, False):
        out = r.micro58(op, a, b, kind="int8", inline=inline)
        np.testing.assert_array_equal(out, a.astype("i") @ b)
        out = r.micro58(op, a.astype("f"), b.astype("f"), inline=inline)
        np.testing.assert_array_equal(out, a.astype("i") @ b)


@pytest.mark.parametrize("hidden", [1024, 4096])
def test_lora_and_router(r, hidden):
    rng = np.random.default_rng(58)
    a = rng.choice([-1., 1.], (4, hidden)).astype("f")
    b = rng.choice([-.015625, .015625], (hidden, 32)).astype("f")
    up = rng.choice([-.125, .125], (32, hidden)).astype("f")
    ref = r.micro58("lora", a, b, up=up, variant="scalar")
    for variant in ("l1", "za_resident", "auto"):
        out = r.micro58("lora", a, b, up=up, variant=variant, repeats=2)
        np.testing.assert_allclose(out, ref, atol=1e-5)
        if r.info()["has_sme2"] and variant != "auto":
            assert r.last58["kernel"] == (5 if variant == "za_resident" else 6)
    scores, ids = r.micro58("router", a[:, :1024], np.tile(np.arange(64)%7, (1024, 1)).astype("f"))
    np.testing.assert_array_equal(ids, np.argsort(-scores, axis=1, kind="stable")[:, :8])


@pytest.mark.parametrize("name", ["c58_sme_micro", "c58_luti2", "c58_luti4"])
def test_new_streaming_objects_require_cleanup(name):
    body = ["bfmopa za0.s, p0/m, p0/m, z0.h, z0.h", "smopa za1.s, p0/m, p0/m, z0.b, z0.b"]
    if "luti" in name:
        body = ["ldr zt0, [x0]", f"{name[4:]} {{z0.b,z1.b}}, zt0, z4[0]", "zero {zt0}"]
    ops = ["smstart", *body, "zero {za}", "smstop", "ret"]

    def check(seq):
        asm = f"<{name}>:\n" + "".join(f" {4*i:x}: {op}\n" for i, op in enumerate(seq))
        return build_ext._inspect_sme(asm, required=(name,))["passed"]

    assert check(ops)
    for bad in ("fcmp s0, s1", "bl top8", "ret"):
        assert not check(ops[:1]+[bad]+ops[1:])
    assert not check([op for op in ops if op != "zero {za}"])
    if "luti" in name:
        assert not check([op for op in ops if op != "zero {zt0}"])


def test_signed_lora_and_router_ties(r):
    rng = np.random.default_rng(580)
    a = rng.integers(-4, 5, (32, 1024), dtype="b")
    down = rng.integers(-4, 5, (1024, 32), dtype="b")
    up = rng.integers(-4, 5, (32, 1024), dtype="b")
    x = (a.astype("i") @ down).astype("f")
    mid = np.rint(x/(1+np.exp(np.clip(-x, -80, 80)))).clip(-128, 127).astype("i")
    out = r.micro58("lora", a, down, up=up, kind="int8")
    np.testing.assert_array_equal(out, mid @ up)
    scores, ids = r.micro58("router", a.astype("f"), np.zeros((1024, 64), "f"))
    assert not scores.any()
    np.testing.assert_array_equal(ids, np.tile(np.arange(8), (32, 1)))


def test_micro_alias_and_bounds(r):
    a = np.ones((1, 64), "f")
    b = np.zeros((2, 32, 32, 2), "H")
    with pytest.raises(ValueError):
        r.ext.c58_micro_run(1, 0, a, b, a, 64)
    with pytest.raises(ValueError):
        r.ext.c58_micro_run(1, 0, a, b, np.empty((1, 65), "f"), 64)
    with pytest.raises(ValueError):
        r.ext.c58_micro_run(4, 0, a, b, np.empty_like(a), 64, ids=np.empty((1, 7), "i"))


def test_lora_extreme_negative_silu_and_int8_exact(r):
    # Regression for P1 SiLU clamping on large negative finite BF16 down-projection values (-2^120 -> -0.0f).
    a = np.full((1, 64), -np.float32(2.0**60), dtype=np.float32)
    b = np.full((64, 32), np.float32(2.0**54), dtype=np.float32)
    up = np.ones((32, 64), dtype=np.float32)
    ref = r.micro58("lora", a, b, up=up, variant="scalar")
    assert np.all(ref == 0.0)
    for variant in ("l1", "za_resident", "auto"):
        out = r.micro58("lora", a, b, up=up, variant=variant)
        np.testing.assert_allclose(out, ref, atol=0.0, rtol=0.0)
    # Regression for P2 OrderPolicy.EXACT on INT8 GEMM.
    xi = np.full((2, 64), 3, dtype=np.int8)
    yi = np.full((64, 32), -2, dtype=np.int8)
    assert np.all(r.int8_gemm(xi, yi) == -384)
    assert np.all(r.prepare_gemm(xi, yi, "int8", order_policy=OrderPolicy.EXACT)() == -384)
