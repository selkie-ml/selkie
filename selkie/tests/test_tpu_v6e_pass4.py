"""Pass 4 CPU contracts. Execute the production kernels with the Pass 2 DMA simulator."""
import importlib.util
import inspect
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from selkie.algebra.layout import tpu_dense_vmem_bytes
from selkie.backends.tpu_pallas import train_emit as train
from selkie.numeric import bf16_fence_np
from selkie.numpy_ref import quantize_int8
from selkie.tests.test_tpu_v6e_pass1 import numpy_jax  # noqa: F401
from selkie.tests.test_tpu_v6e_pass2 import sdk  # noqa: F401
from selkie.tests.test_tpu_v6e_pass3 import Shape, dense_kernel, moe_kernel, q4


@pytest.fixture
def bench():
    path = Path(__file__).resolve().parents[2] / "pass4_bench.py"
    if not path.exists():
        # The original live driver is external to the checkout. Exercise
        # its compatibility contracts against the in-tree successor.
        path = path.with_name("pass5_bench.py")
    if not path.exists():
        pytest.skip("external pass4/pass5 bench driver not in checkout")
    spec = importlib.util.spec_from_file_location("pass4_bench", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.np = np
    return module


def test_dense_defaults_and_limits(sdk):
    dense = dense_kernel(sdk, [])
    resolve = dense.resolve_w8a8_tiles
    for fused in (True, False):
        for n, k, split, tiles in ((4096, 4096, 1, (2048, 2048)), (777, 1023, 2, (512, 256)),
                                   (49, 63, 4, (128, 128)), (1024, 8192, 4, (1024, 2048))):
            rows, tn, tk = resolve(64, n, k, split_k=split, fused=fused)
            assert (tn, tk) == tiles
            assert tpu_dense_vmem_bytes(rows, tn, tk, k, split, scaled=True, fused=fused) < 48 << 20
        assert resolve(1, 4096, 4096, arch="v5e", fused=fused) == (8, 128, 128)
        w = np.broadcast_to(np.int8(1), (2048, 2048))
        assert dense.pack_w8a8_weight(w, fused=fused).data.shape == (1, 1, 2048, 2048)
    assert resolve(256, 4096, 4096, arch="v5e") == (256, 512, 512)
    assert resolve(64, 4096, 4096, fused=True, tile_n=256)[1:] == (256, 2048)
    assert resolve(64, 4096, 4096, fused=True, vmem_budget=4 << 20) == (64, 256, 256)
    r, n, k = resolve(512, 4096, 8192, fused=True, tile_m=512)
    assert n < 2048 and tpu_dense_vmem_bytes(r, n, k, 8192, scaled=True, fused=True) < 48 << 20


def test_wide_down_and_swiglu_quarantine(sdk):
    dense = dense_kernel(sdk, calls := [])
    rng = np.random.default_rng(99)
    x = rng.standard_normal((1, 14336), dtype=np.float32)
    w = rng.integers(-128, 128, (16, x.shape[1]), dtype=np.int8)
    sw = rng.random(16, dtype=np.float32)
    packed = dense.pack_w8a8_weight(w)
    codes, sx = quantize_int8(x)
    ref = dense.w8a8_dense(codes, packed, sx, sw)
    np.testing.assert_array_equal(dense.w8a8_dense(x, packed, weight_scale=sw, allow_wide_k=True), ref)
    assert calls == [(8, 14336)]
    for m, k, arch in ((65, 14336, "v6e"), (1, 16385, "v6e"), (1, 14336, "v5e")):
        with pytest.raises(ValueError):
            dense._resolve_tiles(m, 4096, k, True, arch, None, None, None, 1, None,
                                 allow_wide_k=True, scaled=True)
    seen = []
    def outside(x, w, **kw):
        seen.append(kw)
        return np.ones((64, 28672), np.float32)
    dense.w8a8_gate_up_silu.__globals__["w8a8_dense"] = outside
    y = dense.w8a8_gate_up_silu(np.ones((64, 128), np.float32),
                                np.zeros((28672, 128), np.int8), np.ones(28672))
    assert y.shape == (64, 14336) and len(seen) == 1


def test_auto_coarse_admission(sdk):
    moe = moe_kernel(sdk)
    def bank(d, arch="v6e", **kwargs):
        def abstract(n, k):
            meta = Shape((128, n, k//64), np.float16)
            return Shape((128, n, k//8), np.uint32), meta, meta
        return moe.pack_moe_weights_tpu(abstract(1536, d), abstract(d, 768), arch=arch,
                                        tile_n=768, tile_k=1024, fuse_multitile=True, **kwargs)

    assert bank(2048).coarse_panels
    assert not bank(2048, coarse_panels=False).coarse_panels
    assert not bank(2048, "v5e").coarse_panels
    assert bank(2048, "v5e", coarse_panels=True).coarse_panels
    assert not bank(16384).coarse_panels
    with pytest.raises(ValueError, match="VMEM"):
        bank(16384, coarse_panels=True)


@pytest.mark.parametrize("fused", [True, False])
def test_layer_idx_direct_bank(sdk, fused):
    dense = dense_kernel(sdk, [])
    rng = np.random.default_rng(139)
    x = rng.standard_normal((8, 257), dtype=np.float32)
    weights = rng.integers(-127, 128, (3, 253, 257), dtype=np.int8)
    scales = rng.random((3, 253), dtype=np.float32)
    data = np.stack([dense.pack_w8a8_weight(w, tile_n=128, tile_k=128).data for w in weights])
    bank = dense.PackedW8A8Weight(data, 253, 257, "v6e", 128, 128, 1)
    pl = sdk.env["pl"]
    call = pl.pallas_call

    def capture(fn, **kw):
        grid = kw["grid_spec"]
        assert grid.num_scalar_prefetch == 1
        assert grid.in_specs[1].shape == (None, None, None, 128, 128)
        run = call(fn, **kw)

        def execute(idx, a, w, *rest):
            assert w is data
            return run(idx, a, w, *rest)
        return execute

    pl.pallas_call = capture
    codes, sx = quantize_int8(x)
    for i in (2, 0, 1):
        actual = dense.w8a8_dense(x if fused else codes, bank, None if fused else sx, scales,
                                  layer_idx=np.int32(i))
        dots = codes.astype(np.int32) @ weights[i].T.astype(np.int32)
        np.testing.assert_array_equal(actual, dots.astype(np.float32)*(sx[:, None]*scales[i]))
    for opts in (dict(layer_idx=3), dict(layer_idx=1, persistent=True), dict(layer_idx=1, split_k=2),
                 dict(layer_idx=1.5), dict(layer_idx=np.array([1]))):
        with pytest.raises(ValueError, match="layer_idx"):
            dense.w8a8_dense(x, bank, weight_scale=scales, **opts)
    with pytest.raises(ValueError, match="scales"):
        dense.w8a8_dense(x, bank, weight_scale=scales[0], layer_idx=1)


MODES = ("w4a16_factored", "w4a16_factored_q", "w4a16_magic_bf16", "w4a8_int8",
         "w4a16_factored_q_fast", "w4a16_factored_q_k128", "w4a16_factored_q_k256",
         "w4a16_factored_bits", "w4a8_int8_fast")


def grouped_kernel(sdk):
    def dot(a, b, dims, *, precision, preferred_element_type):
        assert dims == (((2,), (1,)), ((0,), (0,)))
        assert precision == 0 and preferred_element_type == np.float32
        return a.astype(np.float32) @ b.astype(np.float32)

    def bitcast(a, dtype):
        if dtype == np.float16:
            halves = a.view(np.uint16).reshape(*a.shape, 2)
            return (halves.astype(np.uint32) << 16).view(np.float32).astype(np.float16)
        return a.view(dtype)

    sdk.env["lax"].dot_general = dot
    sdk.env["lax"].bitcast_convert_type = bitcast
    return moe_kernel(sdk)


@pytest.mark.parametrize("mode", MODES)
def test_group_affine_math(sdk, bench, mode):
    moe = grouped_kernel(sdk)
    rng = np.random.default_rng(42)
    words, scale, bias = q4(128, 256, rng=rng)
    scale[:] = rng.uniform(-.1, .1, scale.shape)
    bias[:] = rng.uniform(-.2, .2, bias.shape)
    raw = words, scale, bias
    panel = moe.pack_moe_weights_tpu(raw, tile_n=128, tile_k=256).gu_panels[0, 0]
    x = rng.standard_normal((8, 256)).astype(np.float16)
    x[0] = 0
    if mode.startswith("w4a8"):
        ref = bench.w4a8_reference(x, tuple(a[0] for a in raw))
        x, sx = quantize_int8(x)
    else:
        codes = ((words[0, ..., None] >> (4*np.arange(8, dtype=np.uint32))) & 15)
        rhs = codes.reshape(128, 4, 64).astype(np.float32) * scale[0, :, :, None] + bias[0, :, :, None]
        if mode == "w4a16_magic_bf16":
            rhs = rhs.astype(np.float16).astype(np.float32)
        ref = x.astype(np.float32) @ rhs.reshape(128, 256).T
    out = moe._q4_panel_dot(x, panel, 0, 256, np.zeros((8, 128), np.float32), mode, 256)
    if mode.startswith("w4a8"):
        out *= sx[:, None]
    np.testing.assert_allclose(out, ref, atol=4e-5, rtol=2e-5)


@pytest.mark.parametrize("mode", MODES)
def test_full_coarse_pipeline(sdk, mode):
    moe = grouped_kernel(sdk)
    rng = np.random.default_rng(84)
    gu, down = q4(512, 512, 3, rng), q4(512, 256, 3, rng)
    for _, scale, bias in (gu, down):
        scale[:] = rng.integers(1, 4, scale.shape) / 256
        bias[:] = -8*scale
    bank = moe.pack_moe_weights_tpu(gu, down, tile_n=256, tile_k=256, arch="v6e", fuse_multitile=True)
    leaves, aux = bank.tree_flatten()
    assert bank.tree_unflatten(aux, leaves).affine_bf16_exact
    x = rng.integers(-3, 4, (10, 512)).astype(np.float32)
    ids = np.stack((np.zeros(10, np.int32), np.arange(10, dtype=np.int32)%2 + 1), axis=1)
    probs = rng.random(ids.shape, dtype=np.float32)
    actual = moe.ragged_gmm_moe(x, bank, ids, probs, q4_decode=mode, k_chunk=256)

    def project(lhs, raw, e):
        words, scale, bias = (t[e] for t in raw)
        codes = (words[..., None] >> (4*np.arange(8, dtype=np.uint32))) & 15
        weight = codes.reshape(len(words), -1, 64).astype(np.float32)*scale[..., None] + bias[..., None]
        if mode.startswith("w4a8"):
            a, sx = quantize_int8(lhs)
            out = (a.astype(np.float32) @ weight.reshape(len(words), -1).T)*sx[:, None]
        else:
            out = lhs.astype(np.float32) @ weight.reshape(len(words), -1).T
        return out.astype(np.float16).astype(np.float32)

    ref = np.zeros_like(actual)
    for e in range(3):
        i, j = np.where(ids == e)
        g, u = np.split(project(x[i], gu, e), 2, axis=1)
        h = (sdk.env["jax"].nn.silu(g)*u).astype(np.float16)
        ref[i] += probs[i, j, None]*project(h, down, e)
    assert np.linalg.norm(actual-ref) / np.linalg.norm(ref) <= 5e-4
    if not mode.startswith("w4a8"):
        legacy = moe.ragged_gmm_moe(x, bank, ids, probs, k_chunk=256, q4_decode="legacy")
        assert np.linalg.norm(actual-legacy) / np.linalg.norm(legacy) <= 5e-4


def test_nonrepresentable_group_falls_back(sdk):
    moe = moe_kernel(sdk)
    rng = np.random.default_rng(101)
    gu, down = q4(512, 512, rng=rng), q4(512, 256, rng=rng)
    down[1][0, -1, -1] = .00317
    bank = moe.pack_moe_weights_tpu(gu, down, tile_n=256, tile_k=256, arch="v6e", fuse_multitile=True)
    assert not bank.affine_bf16_exact
    args = rng.standard_normal((2, 512)), bank, np.zeros((2, 1), np.int32), np.ones((2, 1))
    ref = moe.ragged_gmm_moe(*args)
    for mode in ("legacy", "auto", "w4a16_factored", "w4a16_factored_q", "w4a16_factored_q_fast"):
        np.testing.assert_array_equal(moe.ragged_gmm_moe(*args, q4_decode=mode), ref)


def test_auto_decode_and_coarse_probes(sdk):
    moe = moe_kernel(sdk)
    rng = np.random.default_rng(405)
    gu, down = q4(512, 512, rng=rng), q4(512, 256, rng=rng)
    x = rng.standard_normal((1, 512), dtype=np.float32)
    ids, probs = np.zeros((1, 1), np.int32), np.ones((1, 1))
    env = moe._q4_panel_dot.__globals__
    seen = []
    original = moe._q4_panel_dot

    def record(*args, **kwargs):
        seen.append(args[5])
        return original(*args, **kwargs)

    env["_q4_panel_dot"] = record
    for arch, coarse in (("v5e", True), ("v6e", False), ("v6e", True)):
        bank = moe.pack_moe_weights_tpu(gu, down, tile_n=256, tile_k=256, arch=arch,
                                        fuse_multitile=True, coarse_panels=coarse)
        for mode in (None, "auto", "legacy"):
            seen.clear()
            moe.ragged_gmm_moe(x, bank, ids, probs, q4_decode=mode)
            fast = arch == "v6e" and coarse and mode != "legacy"
            assert set(seen) == {"w4a16_factored_q" if fast else "legacy"}

    routes = moe._packed_routes(ids, 1, microtiles=True)
    rows = np.broadcast_to(x, (8, 512)).astype(np.float16)
    dot = env["_bf16_dot"]
    for mode in ("_unpack_only", "_dot_only"):
        sdk.copies.clear()
        calls = []
        def count(fn):
            def counted(*args):
                calls.append(fn)
                return fn(*args)
            return counted
        env["_bf16_dot"], env["_decode_rhs"] = count(dot), count(moe._decode_rhs)
        out = moe._project_fused_multitile_tpu(rows, routes, bank, False, mode, 64)
        assert np.isfinite(out).all() and out.any()
        assert calls == [dot if mode == "_dot_only" else moe._decode_rhs] * 12
        assert sdk.copies == [(8, 512), (72, 512), (40, 512), (8, 512)]


@pytest.mark.parametrize("mode", MODES)
def test_q4_dense_two_panels(sdk, bench, mode):
    bench.moe = grouped_kernel(sdk)
    bench.dense = NS(quantize_int8=quantize_int8)
    for key, value in sdk.env.items():
        setattr(bench, key, value)
    rng = np.random.default_rng(839)
    raw = q4(128, 2048, rng=rng)
    w = bench.moe.pack_moe_weights_tpu(raw, tile_n=128, tile_k=1024).gu_panels[0]
    x = rng.integers(-3, 4, (4, 2048)).astype(np.float32)
    out = bench.q4_dense_v6e(x, w, mode)
    if mode.startswith("w4a8"):
        ref = bench.w4a8_reference(x, tuple(t[0] for t in raw))
    else:
        codes = (raw[0][0, ..., None] >> (4*np.arange(8, dtype=np.uint32))) & 15
        ref = x @ ((codes.reshape(128, 2048).astype(np.float32)-8)/128).T
    np.testing.assert_allclose(out, ref, atol=2e-5)
    bank = np.stack((np.zeros_like(w), w))
    for prefetch in (False, True):
        actual = bench.q4_dense_v6e(x, bank, mode, np.int32(1), prefetch=prefetch)
        np.testing.assert_array_equal(actual, out)
    assert sdk.copies == [(144, 128)]*2


def test_rms_backward_stats_and_gradients(numpy_jax, monkeypatch):
    numpy_jax.lax.rsqrt = lambda a: 1 / np.sqrt(a)
    rng = np.random.default_rng(87)
    x, scale, weight, dy = [rng.standard_normal(s) for s in ((2, 3, 8), (8,), (5, 8), (6, 5))]
    calls, gradients = [], []
    stats = train._rms_stats

    def counted(x, eps):
        calls.append(x.shape)
        return stats(x, eps)

    class VJP:
        def __init__(self, fn):
            pass

        def defvjp(self, f, b):
            self.f, self.b = f, b

        def __call__(self, *args):
            y, saved = self.f(*args)
            calls.clear()
            gradients.extend(self.b(saved, dy))
            return y

    numpy_jax.custom_vjp = VJP
    monkeypatch.setattr(train, "_rms_stats", counted)
    y = train.rms_projection_vjp(x, scale, weight)
    assert calls == [(6, 8)]
    inv = 1 / np.sqrt(np.mean(x*x, -1, keepdims=True) + 1e-6)
    unit = (x*inv).reshape(6, 8)
    dh = dy @ weight
    du = dh*scale
    dx = (du-unit*(du*unit).mean(-1, keepdims=True))*inv.reshape(6, 1)
    np.testing.assert_array_equal(y.reshape(6, 5), (unit*scale) @ weight.T)
    for actual, ref in zip(gradients, (dx, (unit*dh).sum(0), dy.T @ (unit*scale)), strict=True):
        np.testing.assert_array_equal(actual, ref)


def test_training_defaults():
    gqa = inspect.signature(train._gqa).parameters
    ce = inspect.signature(train.tiled_linear_ce_vjp).parameters
    assert gqa["q_tile"].default == 256 and gqa["remat"].default is True
    assert gqa["bf16_matmul"].default is False
    assert ce["chunk_size"].default == ce["v_tile"].default == 1024


@pytest.mark.parametrize("remat", [True, False])
def test_window_bf16_mxu(numpy_jax, monkeypatch, remat):
    # Represent BF16 storage in FP32 and round at both contraction boundaries.
    monkeypatch.setattr(np, "bfloat16", np.float32, raising=False)
    numpy_jax.lax.Precision = NS(DEFAULT=0)

    def dot(a, b, dims, *, precision, preferred_element_type):
        assert dims == (((3,), (2,)), ((0, 1), (0, 1)))
        assert precision == 0 and preferred_element_type == np.float32
        assert np.isfinite(a).all() and np.isfinite(b).all()
        return bf16_fence_np(a) @ bf16_fence_np(b)

    numpy_jax.lax.dot_general = dot
    rng = np.random.default_rng(9)
    attrs = dict(H=4, KV=2, HD=4, window=5)
    xs = [rng.standard_normal((1, 23, n), dtype=np.float32) for n in (16, 8, 8)]
    q, k, v = (bf16_fence_np(x).reshape(1, 23, -1, 4).swapaxes(1, 2) for x in xs)
    scores = (q @ k.repeat(2, axis=1).swapaxes(2, 3)) / 2
    lag = np.arange(23)[:, None] - np.arange(23)
    probs = numpy_jax.nn.softmax(np.where((lag >= 0) & (lag < 5), scores, -np.inf))
    ref = (bf16_fence_np(probs) @ v.repeat(2, axis=1)).swapaxes(1, 2).reshape(1, 23, 16)
    opts = dict(q_tile=6, remat=remat, bf16_matmul=True)
    y = train._gqa(xs, attrs, **opts)
    assert y.dtype == np.float32
    np.testing.assert_allclose(y, ref, atol=1e-6)
    for i, bad in ((1, np.inf), (2, np.nan)):
        dirty = [x.copy() for x in xs]
        dirty[i][:, 7] = bad
        y = train._gqa(dirty, attrs, **opts)
        assert np.isnan(y[:, 7:12]).all()
        np.testing.assert_allclose(y[:, :7], ref[:, :7], atol=1e-6)
        np.testing.assert_allclose(y[:, 12:], ref[:, 12:], atol=1e-6)


@pytest.mark.parametrize("remat", [True, False])
def test_window_tile_guards(numpy_jax, remat):
    rng = np.random.default_rng(7)
    attrs = dict(H=4, KV=2, HD=2, window=7)
    xs = [rng.standard_normal((1, 31, n)) for n in (8, 4, 4)]
    ref = train._gqa(xs, attrs, bounded=False)
    checkpoints = []
    def checkpoint(fn):
        checkpoints.append(fn)
        return fn
    numpy_jax.checkpoint = checkpoint
    for tile in (4, 8, 16, 32):
        opts = dict(q_tile=tile, remat=remat)
        np.testing.assert_allclose(train._gqa(xs, attrs, **opts), ref, atol=1e-12)
        key = xs[1].copy()
        key[:, 9] = np.nan
        y = train._gqa((xs[0], key, xs[2]), attrs, **opts)
        np.testing.assert_allclose(y[:, :9], ref[:, :9], atol=1e-12)
        np.testing.assert_allclose(y[:, 16:], ref[:, 16:], atol=1e-12)
        assert np.isnan(y[:, 9:16]).all()
    assert len(checkpoints) == 8*remat


@pytest.mark.parametrize("chunk,width", [(3, 4), (512, 1024), (1024, 2048), (2048, 2048)])
def test_ce_scan_vs_direct(numpy_jax, chunk, width):
    class VJP:
        def __init__(self, fn):
            pass

        def defvjp(self, f, b):
            self.f, self.b = f, b

        def __call__(self, *args):
            value, saved = self.f(*args)
            return value, *self.b(saved, 1.)[:3]

    def stack(items):
        return tuple(map(np.stack, zip(*items))) if isinstance(items[0], tuple) else np.stack(items)

    def scan(fn, carry, xs):
        result = []
        for args in zip(*xs):
            carry, y = fn(carry, args)
            result.append(y)
        return carry, stack(result)

    numpy_jax.custom_vjp = VJP
    numpy_jax.lax.scan = scan
    numpy_jax.lax.map = lambda fn, xs: stack([fn(args) for args in zip(*xs)])
    rng = np.random.default_rng(39)
    x, w, bias = [rng.standard_normal(s) for s in ((2, 5, 8), (17, 8), (17,))]
    labels = np.arange(10).reshape(2, 5)
    x[0, 2], labels[0, 2] = np.nan, -100
    loss, dx, dw, db = train.tiled_linear_ce_vjp(x, w, labels, bias=bias, chunk_size=chunk, v_tile=width)
    keep = labels != -100
    logits = x[keep] @ w.T + bias
    p = numpy_jax.nn.softmax(logits)
    ids = np.arange(keep.sum()), labels[keep]
    assert loss == pytest.approx(-np.log(p[ids]).mean())
    p[ids] -= 1.
    p /= keep.sum()
    np.testing.assert_allclose(dx[keep], p @ w, atol=1e-12)
    assert not dx[~keep].any()
    np.testing.assert_allclose(dw, p.T @ x[keep], atol=1e-12)
    np.testing.assert_allclose(db, p.sum(0), atol=1e-12)


def test_native_cache_update_and_attention(bench, sdk):
    for key, value in sdk.env.items():
        setattr(bench, key, value)
    bench.train, bench.moe = train, NS(_bf16_dot=bench.jnp.dot)
    bench.jax.nn.softmax = lambda x, axis: np.exp(x-x.max(axis, keepdims=True)) / np.exp(
        x-x.max(axis, keepdims=True)).sum(axis, keepdims=True)
    bench.jnp.einsum = lambda spec, a, b, **kw: np.einsum(spec, a.astype("f"), b.astype("f"))
    def update(x, token, start):
        y = x.copy()
        y[tuple(slice(i, i+d) for i, d in zip(start, token.shape))] = token
        return y
    bench.lax.dynamic_update_slice = update
    rng = np.random.default_rng(481)
    x = rng.standard_normal((1, 6144), dtype=np.float32)
    cache = rng.standard_normal((2, 2, 1, 8, 128, 128)).astype(np.float16)
    q, y = bench.rope_update(x, cache, 1, np.int32(127), False)
    q0, base = bench.rope_update(x, cache.swapaxes(3, 4), 1, np.int32(127), True)
    np.testing.assert_array_equal(q, q0)
    np.testing.assert_array_equal(y, base.swapaxes(3, 4))
    _, mid = bench.rope_update(x, cache, 1, np.int32(17), False)
    np.testing.assert_array_equal(mid[0], cache[0])
    np.testing.assert_array_equal(mid[1, :, :, :, 18:], cache[1, :, :, :, 18:])
    ref = bench.attention(q, mid[1], 17, "xla")
    mid[1, :, :, :, 18:] = 100
    np.testing.assert_allclose(bench.attention(q, mid[1], 17, "pallas"), ref, atol=1e-5)


def test_help_and_cases(bench):
    cli = subprocess.run([sys.executable, "-S", bench.__file__, "--help"], capture_output=True,
                         text=True, check=True)
    assert all(section in cli.stdout for section in bench.SECTIONS)
    assert "jax" not in vars(bench)
    assert "fused_swiglu" not in dict(bench.decode_cases("decode_1l", 64))
    cases = dict(bench.decode_cases("decode_32l", 64, 32))
    assert {"fast_scan", "fast_layer_idx", "fast_unrolled", "fast_fp32attn"} <= cases.keys()
    assert cases["fast_layer_idx"]["execution"] == "layer_idx"
    q4_cases = dict(bench.decode_cases("decode_q4", 64, 32))
    assert q4_cases["w4a16_factored_q_fast_prefetch"]["prefetch"]
    assert q4_cases["w4a16_factored_q"]["execution"] == "layer_idx"
    assert {"repro64", "repro32", "external", "persistent_external"} == set(
        dict(bench.decode_cases("swiglu_repro", 64)))


def test_timer_and_receipts(bench, tmp_path):
    calls = []
    class Fake:
        def __init__(self, fn, args):
            self.cost = self.output = fn

        def execute(self, n):
            pass

        def ms(self, n):
            calls.append((self.cost, n))
            return .25 + n*self.cost
    bench.Timed = Fake
    timing = bench.measure_two_point_nonhoisted(1, (), baseline=Fake(2, ()), repeats=2)
    assert calls == [(cost, n) for cost in (2, 1, 1, 2) for n in (1, 11)] * 2
    assert timing["dev_ms"] == 1 and timing["paired_speedup"] == 2
    assert bench.licm_suspect(.01, .711, .235)
    assert not bench.licm_suspect(.1046, .4715, .3154, gb_s=1363.5, copy_gb_s=1200.)
    for metric in (dict(gb_s=1470), dict(tflops=1056), dict(tops=1290)):
        assert bench.licm_suspect(.75, 1., .25, **metric)
    bench.jax = NS(__version__="mock", devices=lambda: [NS(device_kind="mock")])
    suite = bench.Suite(tmp_path / "test.json")
    suite.case("roofline", "failure", lambda: 1/0)
    saved = json.loads(suite.path.read_text())
    assert "ZeroDivisionError" in saved["roofline"][0]["error"]
    base = suite.case("roofline", "copy", lambda: (2, (), dict(bytes=3_000_000_000, calibration=True)))
    suite.case("train", "nan", lambda: (1, (), {}), baseline=base,
               check=lambda y: dict(loss=float("nan"), **bench.diagnostics(dict(gqa=(9, 0)))))
    saved = json.loads(suite.path.read_text())
    assert saved["hbm_copy_GB_s"] == 1500
    assert saved["train"][0]["loss"] is saved["train"][0]["paired_speedup"] is None
    assert not list(tmp_path.glob("*.partial"))


@pytest.mark.parametrize("layers", [1, 32])
@pytest.mark.parametrize("execution", ["scan", "layer_idx", "unrolled"])
def test_cache_carry_and_distinct_layer_scan(bench, sdk, layers, execution):
    bench.jnp = np
    bench.lax = sdk.env["lax"]
    barriers = []
    def barrier(value):
        barriers.append(value)
        return value

    def scan(step, state, inputs):
        for item in (zip(*inputs, strict=True) if isinstance(inputs, tuple) else inputs):
            state, _ = step(state, item)
        return state, None

    bench.lax.optimization_barrier = barrier
    bench.lax.scan = scan
    bench.jax = NS(jit=lambda fn: fn, eval_shape=lambda fn, *args: fn(*args),
                   device_put=lambda x: x, block_until_ready=lambda x: x)

    def layer(x, weight, cache, i, pos, *, indexed=False):
        if indexed:
            assert weight is args[1]
            weight = weight[i]
        updated = cache.copy()
        updated[i, pos] += 1
        return x + weight, updated

    bench.layer = layer
    bank = np.arange(1, layers+1)
    args = np.ones(1), tuple(bank) if execution == "unrolled" else bank, 1, np.zeros((layers, 2))
    job = bench.Timed(bench.decoder_fn(layers, execution=execution), args)
    job.execute(3)
    np.testing.assert_array_equal(job.output, [1+layers*(layers+1)//2])
    assert len(barriers) == 6
    for i in range(3):
        index, operands = barriers[2*i]
        assert index == i
        np.testing.assert_array_equal(operands[-1][:, 1], np.full(layers, i))
        np.testing.assert_array_equal(barriers[2*i+1][1][:, 0], np.zeros(layers))
