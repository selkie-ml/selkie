"""Portable TPU contracts, CPU numerical parity and production Mosaic export."""
from dataclasses import replace
from functools import partial
import json

import numpy as np
import pytest


def test_attention_all_fp8_codes():
    jax = pytest.importorskip("jax")
    from jax.experimental import pallas as pl
    from selkie.numeric import swar_e4m3fn_unpack
    from selkie.backends.tpu_pallas.kernels.primitives import swar_e4m3fn_decode_jax

    def decode(x, out):
        out[...] = swar_e4m3fn_decode_jax(x[...])

    codes = np.tile(np.arange(256, dtype=np.uint8), (8, 1))
    expected = swar_e4m3fn_unpack(codes)
    got = pl.pallas_call(decode, out_shape=jax.ShapeDtypeStruct(codes.shape, np.float32),
                         interpret=True)(codes)
    # This checks a codec bit pattern, including signed zero and NaN payloads.
    np.testing.assert_array_equal(np.asarray(got).view(np.uint32), expected.view(np.uint32))


def test_attention_mosaic_rejection_cases():
    jax = pytest.importorskip("jax")
    from jax.experimental import pallas as pl
    from selkie.backends.tpu_pallas.kernels.primitives import audit_mosaic_jaxpr

    def check(update, dtype=np.float32, shape=(8, 128), **kwargs):
        def kernel(x, out):
            out[...] = update(x[...])
        arg = jax.ShapeDtypeStruct(shape, dtype)
        return audit_mosaic_jaxpr(pl.pallas_call(kernel, out_shape=arg), arg, **kwargs)

    with pytest.raises(ValueError, match="BlockSpec"):
        check(lambda x: x, shape=(4, 256))
    with pytest.raises(ValueError, match="VMEM"):
        check(lambda x: x, vmem_limit_bytes=4 * 8 * 128 * 4)
    with pytest.raises(ValueError, match="roll"):
        check(lambda x: jax.numpy.roll(x, 1, axis=0), np.int8)
    with pytest.raises(ValueError, match="unguarded"):
        check(lambda x: 0. * x)
    with pytest.raises(ValueError, match="unguarded"):
        check(lambda x: (x > 0).astype(x.dtype) * x)


@pytest.mark.parametrize("arch", ("v6e", "v5e"))
def test_attention_flash_mosaic_and_masked_fp8(arch):
    pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels.primitives import audit_mosaic_jaxpr, lower_to_tpu_mlir
    from selkie.backends.tpu_pallas.kernels.flash_attn_fp8_kv import flash_attn_fp8_kv
    from selkie.numeric import swar_e4m3fn_pack, swar_e4m3fn_unpack

    rng = np.random.default_rng(88)
    q = rng.standard_normal((1, 3, 16, 256), dtype=np.float32)
    k, v = (swar_e4m3fn_pack(rng.standard_normal((1, 519, 2, 256), dtype=np.float32) * scale)
            for scale in (16, 32))
    mask = np.zeros((1, 3, 519), bool)
    mask[0, 1, 257:300] = True
    mask[0, 2, ::2] = True
    k[:, 1] = v[:, 1] = 127
    args = q, k, v, mask
    call = partial(flash_attn_fp8_kv, arch=arch)
    report = audit_mosaic_jaxpr(call, *args)
    assert report["launches"] == 1 and 0 < report["vmem_bytes"] <= 1.66 * 2**20
    assert "@tpu_custom_call" in lower_to_tpu_mlir(call, *args, tpu_arch=arch)
    actual = call(*args, interpret=True)
    expected = np.zeros_like(q)
    for row in (1, 2):
        cols = mask[0, row]
        keys = swar_e4m3fn_unpack(k[0, cols]) / 16.
        values = swar_e4m3fn_unpack(v[0, cols]) / 32.
        scores = q[0, row].reshape(2, 8, 256) @ keys.transpose(1, 2, 0) / 16.
        p = np.exp(scores - scores.max(axis=-1, keepdims=True))
        expected[0, row] = ((p / p.sum(axis=-1, keepdims=True)) @ values.swapaxes(0, 1)).reshape(16, 256)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("arch", ("v6e", "v5e"))
def test_attention_sparse_mosaic_and_boundaries(arch):
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels.primitives import audit_mosaic_jaxpr, lower_to_tpu_mlir
    from selkie.backends.tpu_pallas.kernels.sparse_indexer_attn import sparse_indexer_attn
    from selkie.numpy_ref import ref_sparse_indexer_indices

    rng = np.random.default_rng(328)
    lengths = np.array([[*range(2047, 2054), 4096]], np.int32)
    qg = rng.standard_normal((1, 8, 8, 512), dtype=np.float32)
    k, v = (jax.numpy.asarray(rng.standard_normal((1, 4096, 1, 256)), jax.numpy.bfloat16)
            for _ in range(2))
    iq = rng.integers(-3, 4, (1, 8, 4, 128)).astype(np.float32)
    iq[0, 5] = 0  # A complete tie at first eviction must exclude block 512.
    ik = jax.numpy.asarray(rng.integers(-3, 4, (1, 1024, 128)), jax.numpy.bfloat16)
    args = qg.reshape(1, 8, -1), k, v, iq, ik, lengths
    call = partial(sparse_indexer_attn, arch=arch)
    report = audit_mosaic_jaxpr(call, *args)
    assert report["launches"] == 2 and 0 < report["vmem_bytes"] <= 1.66 * 2**20
    assert audit_mosaic_jaxpr(partial(call, fuse_gather=False), *args)["launches"] == 3
    assert report["vmem"][0]["bytes"] <= .22 * 2**20
    assert any(shape[-2:] == (8, 256) for shape in report["vmem"][1]["block_shapes"])
    assert lower_to_tpu_mlir(call, *args, tpu_arch=arch).count("@tpu_custom_call") >= 2
    out, ids = map(np.asarray, call(*args, interpret=True))
    np.testing.assert_array_equal((ids[0] >= 0).sum(-1), [2047, 2048, 2049, 2050, 2051, 2048, 2049, 2048])
    index_keys, keys, values = (np.asarray(x[0], np.float32) for x in (ik, k, v))
    for row, n in enumerate(lengths[0]):
        scores = np.maximum(iq[0, row] @ index_keys[:n//4].T, 0.).sum(axis=0) / np.sqrt(128.)
        _, expected = ref_sparse_indexer_indices(scores, n)
        np.testing.assert_array_equal(ids[0, row, :len(expected)], expected)
        assert (ids[0, row, len(expected):] == -1).all()
        q, gate = np.split(qg[0, row], 2, axis=-1)
        logits = q @ keys[expected, 0].T / 16.
        p = np.exp(logits - logits.max(axis=-1, keepdims=True))
        value = (p / p.sum(axis=-1, keepdims=True)) @ values[expected, 0]
        np.testing.assert_allclose(out[0, row], value / (1 + np.exp(-gate)), rtol=1e-4, atol=1e-5)


def test_attention_prepacked_partial_prefix():
    pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels.sparse_indexer_attn import pack_sparse_kv, sparse_indexer_attn

    pairs = np.zeros((1, 4, 8, 512), np.float32)
    pairs[:, 0] = np.nan
    k = np.zeros((1, 3, 1, 256), np.float32)
    v = k + np.arange(1, 4, dtype=np.float32)[None, :, None, None]
    keys = np.zeros((1, 0, 128), np.float32)
    query = np.ones((1, 4, 4, 128), np.float32)
    lengths = np.arange(4, dtype=np.int32)[None, :]
    out, ids = sparse_indexer_attn(pairs, pack_sparse_kv(k, v), None, query, keys, lengths,
                                   interpret=True)
    expected = np.array([0., .5, .75, 1.], np.float32)[None, :, None, None]
    np.testing.assert_allclose(out, np.broadcast_to(expected, out.shape), atol=1e-5)
    np.testing.assert_array_equal(np.asarray(ids >= 0).sum(axis=-1), lengths)


def _matrix_audit(fn, args, arch, limit_mib):
    from selkie.backends.tpu_pallas.kernels.primitives import audit_mosaic_jaxpr, lower_to_tpu_mlir

    report = audit_mosaic_jaxpr(fn, *args)
    assert report["launches"] >= 1 and 0 < report["vmem_bytes"] <= limit_mib * 2**20
    assert not report["unguarded_resets"] and not report["sub32_rolls"]
    text = lower_to_tpu_mlir(fn, *args, tpu_arch=arch)
    assert text.count("@tpu_custom_call") >= report["launches"]


@pytest.mark.parametrize("arch", ("v6e", "v5e"))
def test_matrix_w8a8_exact_and_fused(arch):
    jax = pytest.importorskip("jax")
    from selkie import numpy_ref as ref
    from selkie.backends.tpu_pallas.kernels.w8a8_dense import (
        hyper_connection_down_and_inject, max_abs_bits, quantize_int8, w8a8_dense)

    rng = np.random.default_rng(83)
    fn = partial(w8a8_dense, arch=arch)
    for k in (128, 256, 512, 513, 2048, 4096, 8192):
        x = rng.integers(-128, 128, (3, k), np.int8)
        w = rng.integers(-128, 128, (7, k), np.int8)
        x[0] = w[0] = -128
        x[0, -1] = w[0, -1] = -127  # Odd accumulator above the FP32 integer range.
        got = fn(x, w, interpret=True)
        assert got.dtype == np.int32
        np.testing.assert_array_equal(got, ref.blocked_matmul(x, w.T))
    _matrix_audit(fn, (x, w), arch, 1.56)
    trace = str(jax.make_jaxpr(fn)(x, w))
    assert "dot_general" in trace and "preferred_element_type=int32" in trace
    sx = rng.random(len(x), dtype=np.float32)
    sw = rng.random(len(w), dtype=np.float32)
    _matrix_audit(fn, (x, w, sx, sw), arch, 1.56)
    np.testing.assert_allclose(fn(x, w, sx, sw, interpret=True), np.asarray(got) * (sx[:, None]*sw),
                               rtol=1e-5)

    raw = rng.standard_normal((6, 259), dtype=np.float32)
    raw[:3, 0] = np.nan, np.inf, -np.inf
    raw[3] = -0.
    np.testing.assert_array_equal(max_abs_bits(raw), ref.max_abs_bits(raw))
    q, scale = quantize_int8(raw)
    expected, s = ref.quantize_int8(raw)
    np.testing.assert_array_equal(q, expected)
    np.testing.assert_allclose(scale, s, rtol=1e-6)
    down = rng.integers(-128, 128, (256, 259), np.int8)
    scales = rng.random(256, dtype=np.float32) * .001
    inject = rng.standard_normal((4, 259), dtype=np.float32)
    hc = partial(hyper_connection_down_and_inject, arch=arch)
    args = raw[3:], down, inject, scales
    _matrix_audit(hc, args, arch, 1.56)
    rank, alpha = hc(*args, interpret=True)
    low = ref._linear(raw[3:]*.25, (down, scales), "w8a8")
    np.testing.assert_allclose(rank, low / (1+np.exp(-low)), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(alpha, 2/(1+np.exp(-raw[3:] @ inject.T*.25)), atol=1e-5)


@pytest.mark.parametrize("arch", ("v6e", "v5e"))
@pytest.mark.parametrize("codec", ("q4_g64", "nvfp4"))
@pytest.mark.parametrize("mode", ("w4a8", "w4a16"))
def test_matrix_ragged_gmm_routes(arch, codec, mode):
    pytest.importorskip("jax")
    from selkie import numpy_ref as ref
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import ragged_gmm_moe

    rng = np.random.default_rng(221)
    m, e, n, k = 5, 5, 13, 320
    words = rng.integers(0, 2**32, (e, n, k//8), np.uint32)
    if codec == "nvfp4":
        scales = rng.integers(1, 72, (e, n, k//16), np.uint8)
        extra = rng.uniform(4, 20, size=e).astype(np.float32)
    else:
        scales = rng.uniform(.001, .02, size=(e, n, k//64)).astype(np.float16)
        scales[:, 0, 0] = 0
        extra = rng.uniform(-.1, .1, size=scales.shape).astype(np.float16)
    weights = words, scales, extra
    x = rng.standard_normal((m, k), dtype=np.float32)
    decoded = ref._weight(weights, codec)
    if mode == "w4a8":
        codes, sx = ref.quantize_int8(x)
        activations = codes * sx[:, None]
    else:
        activations, decoded = ref._bf(x), ref._bf(decoded)
    probs = rng.random((m, 3), dtype=np.float32)
    probs /= probs.sum(1, keepdims=True)
    skew = np.array([[2, 2, 0], [2, 3, 2], [2, 1, 1], [2, 2, 2], [2, 0, 2]], np.int32)
    fn = partial(ragged_gmm_moe, codec=codec, mode=mode, arch=arch)
    _matrix_audit(fn, (x, weights, skew, probs), arch, 1.31)
    for ids in (skew, np.full_like(skew, 4), np.arange(15, dtype=np.int32).reshape(m, 3) % e):
        got = fn(x, weights, ids, probs, interpret=True)
        expected = np.einsum("mk,mrnk,mr->mn", activations, decoded[ids], probs)
        np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)
    empty = fn(x, weights, skew[:, :0], probs[:, :0], interpret=True)
    np.testing.assert_allclose(empty, np.zeros((m, n)), atol=1e-5)


def test_moe_decoders_all_codes():
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import (
        e2m1_to_fp32_jax, fp16_u16_to_fp32_jax)

    # Compare codec bits including both signs of zero. NaN payloads are platform dependent.
    codes = np.arange(65536, dtype=np.uint16)
    with np.errstate(invalid="ignore"):
        expected = codes.view(np.float16).astype(np.float32)
    got = np.asarray(jax.jit(fp16_u16_to_fp32_jax)(codes.astype(np.uint32)))
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(got[finite].view(np.uint32), expected[finite].view(np.uint32))
    inf = np.isinf(expected)
    np.testing.assert_array_equal(got[inf].view(np.uint32), expected[inf].view(np.uint32))
    assert np.isnan(got[np.isnan(expected)]).all()
    levels = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.], np.float32)
    expected = np.concatenate([levels, -levels])
    got = np.asarray(jax.jit(e2m1_to_fp32_jax)(np.arange(16, dtype=np.uint32)))
    np.testing.assert_array_equal(got.view(np.uint32), expected.view(np.uint32))
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import _e2m1_nibble_fp32_fast
    nib_codes = np.arange(16, dtype=np.uint32)
    for s in range(8):
        word = (nib_codes << (4 * s)) | (np.uint32(0xFFFFFFFF) ^ (np.uint32(15) << (4 * s)))
        fast = np.asarray(jax.jit(lambda w, s=s: _e2m1_nibble_fp32_fast(w, s))(word))
        np.testing.assert_array_equal(fast.view(np.uint32), expected.view(np.uint32))


def _moe_weights(rng, codec, e, n, k):
    if codec == "bf16":
        return rng.standard_normal((e, n, k), dtype=np.float32) * np.float32(.65 / np.sqrt(k))
    words = rng.integers(0, 2**32, (e, n, k//8), np.uint32)
    if codec == "nvfp4":
        scales = rng.integers(36, 72, (e, n, k//16), np.uint8)
        gains = rng.uniform(20, 42, e).astype(np.float32)
        return words, scales, gains
    scales = rng.uniform(.004, .017, (e, n, k//64)).astype(np.float16)
    bias = (rng.uniform(-8, -7, scales.shape) * scales).astype(np.float16)
    return words, scales, bias


@pytest.mark.parametrize("codec", ("q4_g64", "nvfp4"))
def test_moe_packed_panel_layout(codec):
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import (
        PackedTpuMoeWeights, pack_moe_weights_tpu)

    weights = _moe_weights(np.random.default_rng(493), codec, 1, 1024, 512)
    words, scales, extra = weights
    packed = pack_moe_weights_tpu(weights, codec=codec, tile_k=512, tile_n=1024)
    assert isinstance(packed, PackedTpuMoeWeights)
    assert packed.gu_shape == (1, 1024, 512) and packed.dn_shape is None
    assert packed.gu_panels.shape[-2:] == (72, 1024)
    assert packed.gu_panels.dtype == np.uint32
    panel = np.asarray(packed.gu_panels).reshape(72, 1024)
    # Each packed row r holds lanes r + 8*s within a group of 64.
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    unpacked = ((panel[:64, :, None] >> shifts) & 15).reshape(8, 8, 1024, 8)
    recovered = unpacked.transpose(2, 0, 3, 1).reshape(1, 1024, 512)
    expected = ((words[..., None] >> shifts) & 15).reshape(1, 1024, 512)
    np.testing.assert_array_equal(recovered, expected)
    if codec == "q4_g64":
        meta = scales.view(np.uint16).astype(np.uint32) | (extra.view(np.uint16).astype(np.uint32) << 16)
    else:
        meta = scales.reshape(1, 1024, 8, 4).astype(np.uint32) << shifts[::2]
        meta = np.bitwise_or.reduce(meta, axis=-1)
        np.testing.assert_allclose(packed.gu_gains[0], extra / 2688, rtol=1e-6)
    np.testing.assert_array_equal(panel[64:], meta[0].T)
    restored = jax.jit(lambda w: w)(jax.device_put(packed))
    assert jax.tree.structure(restored) == jax.tree.structure(packed)
    before = jax.tree.leaves(packed)
    assert sum(a.size for a in before) <= panel.size + 2
    for a, b in zip(before, jax.tree.leaves(restored), strict=True):
        np.testing.assert_array_equal(a, b)


def test_moe_bf16_uint16_panel_order_and_padding():
    jnp = pytest.importorskip("jax.numpy")
    from selkie import numpy_ref as ref
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import pack_moe_weights_tpu

    weights = _moe_weights(np.random.default_rng(381), "bf16", 2, 131, 259)
    words = (ref._bf(weights).view(np.uint32) >> 16).astype(np.uint16)
    native = ref._weight(words, "bf16").astype(jnp.bfloat16)
    pack = partial(pack_moe_weights_tpu, codec="bf16", tile_n=128, tile_k=128)
    packed = pack(words)
    assert packed.gu_shape == words.shape and packed.gu_panels.dtype == jnp.bfloat16
    # Storage is [expert, N tile, K tile, K lane, N lane], including both tails.
    padded = np.pad(words, ((0, 0), (0, 256-131), (0, 384-259)))
    expected = padded.reshape(2, 2, 128, 3, 128).transpose(0, 1, 3, 4, 2)
    np.testing.assert_array_equal(packed.gu_panels.view(np.uint16), expected)
    np.testing.assert_array_equal(pack(native).gu_panels.view(np.uint16), expected)


def _moe_audit(fn, args, arch, *, launches=1):
    from selkie.backends.tpu_pallas.kernels.primitives import audit_mosaic_jaxpr, lower_to_tpu_mlir

    report = audit_mosaic_jaxpr(fn, *args, vmem_limit_bytes=16 << 20)
    assert report["launches"] == launches
    assert 0 < report["vmem_bytes"] < 4 << 20
    assert report["sub32_rolls"] == report["unguarded_resets"] == 0
    mlir = lower_to_tpu_mlir(fn, *args, tpu_arch=arch)
    assert mlir.count("@tpu_custom_call") >= launches


@pytest.mark.parametrize("arch", ("v5e", "v6e"))
@pytest.mark.parametrize("codec", ("q4_g64", "nvfp4", "bf16"))
@pytest.mark.parametrize("m,e,top_k,d,f", ((5, 3, 2, 128, 64), (64, 32, 8, 2048, 512)))
def test_moe_fused_mosaic(arch, codec, m, e, top_k, d, f):
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import (
        pack_moe_weights_tpu, ragged_gmm_moe)

    shape = jax.ShapeDtypeStruct

    def weight(n, k):
        if codec == "bf16":
            return shape((e, n, k), jax.numpy.bfloat16)
        words = shape((e, n, k//8), np.uint32)
        if codec == "nvfp4":
            return words, shape((e, n, k//16), np.uint8), shape((e,), np.float32)
        meta = shape((e, n, k//64), np.float16)
        return words, meta, meta

    packed = pack_moe_weights_tpu(weight(2*f, d), weight(d, f), codec=codec, arch=arch)
    assert packed.gu_shape == (e, 2*f, d) and packed.dn_shape == (e, d, f)
    if d == 2048:
        # Each logical matrix occurs exactly once in packed storage.
        panel_bytes = sum(a.size * a.dtype.itemsize for a in jax.tree.leaves(packed) if a.ndim >= 3)
        assert panel_bytes == 3*e*d*f * (2 if codec == "bf16" else 9/16)
    call = partial(ragged_gmm_moe, codec=codec, mode="w4a16", arch=arch)
    args = (shape((m, d), np.float32), packed, shape((m, top_k), np.int32),
            shape((m, top_k), np.float32))
    _moe_audit(call, args, arch)


@pytest.mark.parametrize("arch", ("v5e", "v6e"))
def test_moe_dispatch(arch):
    pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import select_tpu_moe_dispatch

    choose = partial(select_tpu_moe_dispatch, arch=arch)
    for codec in ("bf16", "fp8", "s8"):
        assert choose(codec)["backend"] == "ragged_dot"
        for option in ("prepacked", "fused_swiglu", "custom_epilogue"):
            assert choose(codec, **{option: True})["backend"] == "tpu_pallas"
    for codec in ("q4_g64", "nvfp4"):
        for m in (16, 96, 97, 256):
            assert choose(codec, m_per_expert=m) == {"backend": "tpu_pallas", "mode": "w4a16"}


@pytest.mark.parametrize("fused", (False, True))
def test_moe_ragged_dot_precomputed_routes(fused):
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import ragged_dot_moe
    from selkie import numpy_ref as ref

    rng = np.random.default_rng(620)
    x = rng.standard_normal((5, 64), dtype=np.float32)
    gu = _moe_weights(rng, "bf16", 4, 96, 64)
    down = _moe_weights(rng, "bf16", 4, 64, 48) if fused else None
    ids = np.array([[3, 3], [0, 1], [1, 3], [1, 0], [3, 0]], np.int32)
    probs = rng.random(ids.shape, dtype=np.float32)
    routed = np.einsum("mk,mrnk->mrn", ref._bf(x), ref._bf(gu)[ids])
    if fused:
        active = ref._act((routed,), {"op": "swiglu"})
        routed = np.einsum("mrk,mrnk->mrn", ref._bf(active), ref._bf(down)[ids])
    expected = (routed * probs[..., None]).sum(1)
    if fused:
        expected = ref._bf(expected)
    shared = rng.standard_normal(expected.shape, dtype=np.float32)
    sizes = np.bincount(ids.ravel(), minlength=len(gu)).astype(np.int32)
    order = np.argsort(ids.ravel(), kind="stable").astype(np.int32)
    for transposed in (False, True):
        call = jax.jit(partial(ragged_dot_moe, weights_transposed=transposed))
        w = gu.swapaxes(-1, -2) if transposed else gu
        out = down.swapaxes(-1, -2) if transposed and fused else down
        got = call(x, w, ids, probs, down=out, shared=shared,
                   precomputed_routes=(sizes, order) if transposed else None)
        np.testing.assert_allclose(got, expected + shared, atol=.005 if fused else 1e-5, rtol=1e-4)


@pytest.mark.parametrize("arch", ("v5e", "v6e"))
@pytest.mark.parametrize("codec", ("q4_g64", "nvfp4", "bf16"))
@pytest.mark.parametrize("fused", (False, True))
def test_moe_packed_projection(arch, codec, fused):
    jax = pytest.importorskip("jax")
    from selkie import numpy_ref as ref
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import (
        pack_moe_weights_tpu, ragged_gmm_moe)

    # Both the input and output projections have partial tiles. Expert 1 has no rows.
    rng = np.random.default_rng(607)
    m, e, d, f = 5, 4, 320, 128
    x = rng.standard_normal((m, d), dtype=np.float32)
    gu = _moe_weights(rng, codec, e, 2*f, d)
    down = _moe_weights(rng, codec, e, d, f) if fused else None
    packed = pack_moe_weights_tpu(gu, down, codec=codec, arch=arch, tile_n=256,
                                  tile_k=128 if arch == "v5e" else 256)
    ids = np.array([[0, 2], [2, 2], [3, 0], [0, 0], [2, 3]], np.int32)
    probs = rng.random(ids.shape, dtype=np.float32)
    probs /= probs.sum(1, keepdims=True)
    if fused:
        expected = ref._moe(x, ids, probs, (gu, down), {"E": e, "K": 2, "codec": codec})
    else:
        weights = ref._bf(ref._weight(gu, codec))
        routed = np.einsum("mk,mrnk->mrn", ref._bf(x), weights[ids])
        expected = (ref._bf(routed) * probs[..., None]).sum(1)
    shared = rng.standard_normal(expected.shape, dtype=np.float32)
    fn = partial(ragged_gmm_moe, codec=codec, mode="w4a16", arch=arch)
    call = jax.jit(partial(fn, interpret=True))
    args = x, jax.device_put(packed)
    if not fused:
        _moe_audit(fn, (*args, ids, probs), arch)
    got = call(*args, ids, probs, shared=shared)
    tolerance = .05 if fused else .02
    np.testing.assert_allclose(got, expected + shared, rtol=0, atol=tolerance)
    bad = ids.copy()
    bad[0, 1], bad[-1, 0] = -1, e
    invalid = np.asarray(call(*args, bad, probs, shared=shared))
    assert np.isnan(invalid[[0, -1]]).all()
    np.testing.assert_allclose(invalid[1:-1], (expected + shared)[1:-1], rtol=0, atol=tolerance)
    empty = call(*args, ids[:, :0], probs[:, :0], shared=shared)
    np.testing.assert_allclose(empty, shared, atol=1e-5)


def test_moe_route_chunk_sizes_and_overflow():
    pytest.importorskip("jax")
    from selkie import numpy_ref as ref
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import (
        _packed_routes, pack_moe_weights_tpu, ragged_gmm_moe)

    rng = np.random.default_rng(304)
    counts = [8, 16, 24, 32, 40, 48, 56, 64, 70, 0]
    e = len(counts)
    ids = rng.permutation(np.repeat(np.arange(e, dtype=np.int32), counts)).reshape(-1, 2)
    total, experts, starts, lengths, positions, padded = _packed_routes(ids, e, max_chunk_rows=64)
    assert int(total[0]) == 10
    np.testing.assert_array_equal(experts[:10], [*range(9), 8])
    np.testing.assert_array_equal(lengths[:10], [*range(8, 65, 8), 64, 8])
    np.testing.assert_array_equal(starts[1:10], np.cumsum(lengths[:9]))
    assert len(np.unique(positions)) == ids.size and int(positions.max()) < padded
    probs = rng.random(ids.shape, dtype=np.float32)
    probs /= probs.sum(1, keepdims=True)
    x = rng.standard_normal((len(ids), 128), dtype=np.float32)
    gu = _moe_weights(rng, "q4_g64", e, 128, 128)
    down = _moe_weights(rng, "q4_g64", e, 128, 64)
    packed = pack_moe_weights_tpu(gu, down)
    expected = ref._moe(x, ids, probs, (gu, down), {"E": e, "K": 2, "codec": "q4_g64"})
    got = ragged_gmm_moe(x, packed, ids, probs, interpret=True)
    np.testing.assert_allclose(got, expected, atol=.02, rtol=0)


def test_moe_single_chunk_two_projections():
    pytest.importorskip("jax")
    from selkie import numpy_ref as ref
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import (
        pack_moe_weights_tpu, ragged_gmm_moe)

    # The hidden width spans two K tiles, so the pair needs two launches.
    rng = np.random.default_rng(891)
    codec = "q4_g64"
    x = rng.standard_normal((7, 128), dtype=np.float32)
    gu = _moe_weights(rng, codec, 1, 384, 128)
    down = _moe_weights(rng, codec, 1, 128, 192)
    ids = np.zeros((7, 1), np.int32)
    probs = rng.random(ids.shape, dtype=np.float32)
    packed = pack_moe_weights_tpu(gu, down, codec=codec, tile_n=128, tile_k=128)
    assert packed.fused_panels is None
    args = x, packed, ids, probs
    call = partial(ragged_gmm_moe, arch="v5e", codec=codec)
    _moe_audit(call, args, "v5e", launches=2)
    expected = ref._moe(x, ids, probs, (gu, down), {"E": 1, "K": 1, "codec": codec})
    np.testing.assert_allclose(call(*args, interpret=True), expected, rtol=0, atol=.02)


def test_moe_packed_edge_cases_and_validation():
    pytest.importorskip("jax")
    from selkie import numpy_ref as ref
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import (
        pack_moe_weights_tpu, ragged_dot_moe, ragged_gmm_moe)

    rng = np.random.default_rng(912)
    # 1. FP32 Q4 scales/biases must be rejected rather than silently truncated to FP16.
    words = rng.integers(0, 2**32, (2, 128, 16), np.uint32)
    f32_meta = np.full((2, 128, 2), 100000.0, np.float32)
    with pytest.raises(ValueError, match="float16"):
        pack_moe_weights_tpu((words, f32_meta, f32_meta), codec="q4_g64")

    # 2. Oversized user-supplied tiles exceeding VMEM must be rejected up front.
    gu_ok = _moe_weights(rng, "q4_g64", 1, 128, 128)
    with pytest.raises(ValueError, match="VMEM"):
        pack_moe_weights_tpu(gu_ok, codec="q4_g64", arch="v5e", tile_n=4096, tile_k=4096)

    # 3. Narrow integer expert IDs (int8 with E=128, uint8 with E=256) must validate cleanly.
    for e_cnt, dt in ((128, np.int8), (256, np.uint8)):
        gu_small = _moe_weights(rng, "bf16", e_cnt, 128, 128)
        x_small = rng.standard_normal((2, 128), dtype=np.float32)
        ids_narrow = np.array([[0, 1], [31, e_cnt - 1]], dtype=dt)
        probs_small = np.full((2, 2), 0.5, np.float32)
        out_rd = ragged_dot_moe(x_small, gu_small, ids_narrow, probs_small)
        assert np.isfinite(out_rd).all()

    # 4. Precomputed routes shape mismatch must raise ValueError.
    gu_bf = _moe_weights(rng, "bf16", 4, 128, 128)
    with pytest.raises(ValueError, match="precomputed_routes"):
        ragged_dot_moe(np.zeros((2, 128), np.float32), gu_bf, np.zeros((2, 2), np.int32),
                       np.full((2, 2), 0.5, np.float32),
                       precomputed_routes=(np.ones(3, np.int32), np.arange(4, dtype=np.int32)))

    # 5. Simultaneous kt>1, nt>1 non-fused projection & forced fused vs two-launch parity.
    gu_m = _moe_weights(rng, "q4_g64", 3, 256, 256)
    dn_m = _moe_weights(rng, "q4_g64", 3, 256, 128)
    x_m = rng.standard_normal((4, 256), dtype=np.float32)
    ids_m = np.array([[0, 2], [2, 1], [1, 0], [0, 0]], np.int32)
    probs_m = np.full((4, 2), 0.5, np.float32)
    p_fused = pack_moe_weights_tpu(gu_m, dn_m, codec="q4_g64", arch="v5e", tile_n=256, tile_k=128)
    p_split = pack_moe_weights_tpu(gu_m, dn_m, codec="q4_g64", arch="v5e", tile_n=128, tile_k=128)
    assert p_fused.fused_panels is not None and p_split.fused_panels is None
    y_fused = ragged_gmm_moe(x_m, p_fused, ids_m, probs_m, interpret=True)
    y_split = ragged_gmm_moe(x_m, p_split, ids_m, probs_m, interpret=True)
    y_ref = ref._moe(x_m, ids_m, probs_m, (gu_m, dn_m), {"E": 3, "K": 2, "codec": "q4_g64"})
    np.testing.assert_allclose(y_fused, y_ref, rtol=0, atol=0.02)
    np.testing.assert_allclose(y_split, y_ref, rtol=0, atol=0.02)
    np.testing.assert_allclose(y_fused, y_split, rtol=0, atol=0.01)

    # 6. Multi-chunk single-step (steps=1) projection.
    gu_1 = _moe_weights(rng, "nvfp4", 2, 128, 128)
    x_1 = rng.standard_normal((40, 128), dtype=np.float32)
    ids_1 = np.zeros((40, 2), np.int32)  # 80 routes -> 2 chunks of 64 + 16 on expert 0
    probs_1 = np.full((40, 2), 0.5, np.float32)
    p_1 = pack_moe_weights_tpu(gu_1, codec="nvfp4", arch="v5e", tile_n=128, tile_k=128)
    got_1 = ragged_gmm_moe(x_1, p_1, ids_1, probs_1, interpret=True)
    w_dec = ref._bf(ref._weight(gu_1, "nvfp4"))
    exp_1 = (ref._bf(np.einsum("mk,mrnk->mrn", ref._bf(x_1), w_dec[ids_1])) * probs_1[..., None]).sum(1)
    np.testing.assert_allclose(got_1, exp_1, rtol=0, atol=0.02)


def _matrix_delta_fixture(m):
    from selkie import numpy_ref as ref

    rng = np.random.default_rng(482)

    def normal(*shape):
        return rng.standard_normal(shape, dtype=np.float32)

    state = normal(1, 4, 11, 7) * .2
    q, k = normal(1, m, 2, 7), normal(1, m, 2, 7)
    v = normal(1, m, 4, 11)
    a, b = normal(1, m, 4)-2, normal(1, m, 4)
    a[:, 1, :2] = 1000.
    b[:, 0, 0], b[:, 0, 1] = 100., -100.
    raw = state, q, k, v, a, b, normal(4), normal(4)
    _, query, key, _, beta, g = ref._delta_inputs(*raw, 1e-6, np.float32)
    return raw, (state, query[:, :, ::2], key, v, g, beta)


@pytest.mark.parametrize("arch", ("v6e", "v5e"))
def test_matrix_delta_wy_and_journal(arch):
    pytest.importorskip("jax")
    from selkie import numpy_ref as ref
    from selkie.backends.tpu_pallas.kernels.chunked_gated_deltanet import (
        chunked_gated_deltanet, commit_delta, verify_delta)

    raw, args = _matrix_delta_fixture(71)
    fn = partial(chunked_gated_deltanet, arch=arch)
    _matrix_audit(fn, args, arch, 2.05)
    y, final = fn(*args, interpret=True)
    reference = ref.ref_gated_deltanet_chunked(*raw, dtype=np.float64)
    s = raw[0].astype(np.float64)
    recurrent = []
    for i in range(71):
        out, s = ref.ref_gated_deltanet_step(s, *(x[:, i] for x in raw[1:6]), *raw[6:])
        recurrent.append(out)
    np.testing.assert_allclose(reference[0], np.stack(recurrent, axis=1), rtol=0, atol=1e-12)
    np.testing.assert_allclose(reference[1], s, rtol=0, atol=1e-12)
    np.testing.assert_allclose(y, reference[0], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(final, reference[1], rtol=1e-4, atol=1e-4)

    raw, args = _matrix_delta_fixture(4)
    verify = partial(verify_delta, arch=arch)
    commit = partial(commit_delta, arch=arch)
    _matrix_audit(verify, args, arch, .25)
    y, journal = verify(*args, interpret=True)
    assert journal[0].shape == (1, 4, 2, 7)
    expected, writes = ref.ref_gated_deltanet_verify_journal(*raw)
    np.testing.assert_allclose(y, expected, atol=1e-5, rtol=1e-5)
    _matrix_audit(commit, (args[0], journal, np.arange(4, dtype=np.int32)), arch, .34)
    for a in range(5):
        path = np.arange(a, dtype=np.int32)
        result = commit(args[0], journal, path, interpret=True)
        reference = ref.ref_gated_deltanet_commit_journal(raw[0], writes, [path])
        np.testing.assert_allclose(result, reference, atol=1e-5, rtol=1e-5)
        # The accepted bytes must be invariant to all rejected journal entries.
        poisoned = tuple(x.at[:, a:].set(np.nan) for x in journal)
        replay = commit(args[0], poisoned, path, interpret=True)
        np.testing.assert_array_equal(np.asarray(replay).view(np.uint32),
                                      np.asarray(result).view(np.uint32))

    parents = (-1, 0, 0, 2)
    args[3][:, 1] = np.nan
    y, tree = verify(*args, parents=parents, interpret=True)
    path = [0, 2, 3]
    result = commit(args[0], tree, path, parents=parents, interpret=True)
    expected, writes = ref.ref_gated_deltanet_verify_journal(*raw, parents=parents)
    np.testing.assert_allclose(y[:, np.array(path)], expected[:, path], atol=1e-5, rtol=1e-5)
    reference = ref.ref_gated_deltanet_commit_journal(raw[0], writes, [path])
    np.testing.assert_allclose(result, reference, atol=1e-5, rtol=1e-5)


def test_tpu_lifecycle_wipes_aliases_cancellation_and_exceptions():
    jnp = pytest.importorskip("jax.numpy")
    from selkie.backends.base import wipe_buffers
    from selkie.backends.tpu_pallas.wipe import TpuEpisodeWiper, wipe_jax_buffers

    buf = jnp.array([1., -1., jnp.inf, jnp.nan])
    with pytest.raises(TypeError, match="wipe_jax_buffers"):
        wipe_buffers(jnp, {"cache": buf})
    host = np.full(16, 0xff, np.uint8)
    readonly = host.copy()
    readonly.flags.writeable = False
    wipe_jax_buffers(buf, {"nested": [buf]}, host_buffers=(host, readonly))
    assert buf.is_deleted() and not host.any() and readonly.all()
    executor = TpuEpisodeWiper()
    with pytest.raises(KeyboardInterrupt), executor as owner:
        host.fill(3)
        owner.own_host(host)
        pending = owner.own(jnp.ones((4, 16, 128), jnp.bfloat16))
        raise KeyboardInterrupt()
    assert not host.any() and pending.is_deleted()
    with executor as owner:
        buf = owner.own(jnp.arange(128))
        owner.cancel()
    assert buf.is_deleted() and not executor.quarantined


def test_tpu_lifecycle_quarantine_and_canary():
    jnp = pytest.importorskip("jax.numpy")
    from selkie.backends.tpu_pallas.wipe import TpuEpisodeWiper, run_two_episode_canary

    def fail():
        raise RuntimeError("DMA fault")

    stale = jnp.ones(5)
    stale.delete()
    for wiper in (TpuEpisodeWiper(fence=fail), TpuEpisodeWiper(stale)):
        with pytest.raises(RuntimeError), wiper:
            pass
        assert wiper.quarantined
        with pytest.raises(RuntimeError, match="quarantined"), wiper:
            pass
    result = run_two_episode_canary(lambda x: (x+1, x.sum()), lambda: jnp.arange(16))
    assert result["leak_bytes"] == 0 and result["exact"]
    steps = iter((1, 2))
    with pytest.raises(AssertionError, match="mismatch"):
        run_two_episode_canary(lambda x: x + next(steps), lambda: jnp.zeros(2))


def test_tpu_lifecycle_host_shards():
    jnp = pytest.importorskip("jax.numpy")
    from selkie.backends.tpu_pallas.host_ple import HostPleTable
    shards = {str(i): np.full((2, 128), i, jnp.bfloat16) for i in reversed(range(12))}
    with HostPleTable(shards, shard_rows=2) as table:
        assert len(table.slots) == 2 and all(s.nbytes == 16384 for s in table.slots)
        assert not table.shards[10].flags.writeable
        shards["10"].fill(0)
        rows = np.arange(8, 24)
        first = table.gather_rows(rows)
        second = table.gather_rows(rows[::-1])
        np.testing.assert_array_equal(first[:, 0].astype(int), rows//2)
        np.testing.assert_array_equal(second[:, 0].astype(int), rows[::-1]//2)
        with pytest.raises(RuntimeError, match="busy"):
            table.gather_rows(rows)
        table.wipe_round()
        assert not first.any() and not second.any()
        with pytest.raises(ValueError):
            table.gather_rows(rows+1)
        table.gather_rows(rows)
    assert all(not slot.any() for slot in table.slots)


def test_tpu_lifecycle_probe_driver(tmp_path):
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.probe_driver import TpuProbeDriver
    from selkie.probe import ProbeDriver, probe

    driver = TpuProbeDriver(synthetic=True)
    assert isinstance(driver, ProbeDriver)
    profile, rows = driver.probe()
    assert profile.key == driver.device_key() == TpuProbeDriver(synthetic=True).device_key()
    assert {r.kind for r in rows} >= {
        "hbm", "vmem", "mxu", "dma_overlap", "ragged_moe", "gated_deltanet"}
    assert all(r.valid and r.synthetic and r.checksum for r in rows)
    assert profile.key.backend == "synthetic" and profile.tpu.dma_overlap_eff <= 1
    assert probe(driver, cache_dir=tmp_path) == profile
    if jax.devices()[0].platform == "cpu":
        with pytest.raises(RuntimeError, match="live TPU"):
            TpuProbeDriver()


def test_tpu_lifecycle_receipt_ingestion(tmp_path):
    pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.probe_driver import ingest_stage1_receipt

    path = tmp_path / "summary.json"
    target = dict(device_kind="TPU v6e", num_devices=1, platform="tpu", mxu_dim=256,
                  jax_version="1", jaxlib_version="2", TPU_ACCELERATOR_TYPE="v6e-1")
    rates = dict(hbm_read_gbs=1380., hbm_write_gbs=1220., hbm_rw_gbs=1290.,
                 dispatch_overhead_us=7., vmem_bw_gbs=17400., mxu_bf16_tflops=740.,
                 mxu_i8_tops=1380., dma_overlap_eff=1.25)
    receipt = dict(verdict="✓", synthetic=False, target=target, ceilings=rates,
                   mxu=dict(pallas_bf16_tflops=610., pallas_i8_tops=1120.))

    def read(**overrides):
        path.write_text(json.dumps(receipt | overrides))
        return ingest_stage1_receipt(path)

    profile = read()
    assert profile.key == read(tpu_profile={"key": {"device_uuid": "ignored"}}).key
    assert profile.key != read(target=target | {"libtpu_version": "new"}).key
    assert profile.tpu.dma_overlap_eff == 1.0
    assert profile.dram_rw_gbs == 1290. and profile.matrix_rate("s8_issued_256x256x256") == 1120.
    for bad in (dict(verdict="✗"), dict(synthetic=True), dict(target=target | {"num_devices": 2}),
                dict(ceilings=rates | {"dma_overlap_eff": float("nan")}),
                dict(ceilings=rates | {"mxu_bf16_tflops": 0.}),
                dict(ceilings=rates | {"vmem_bw_gbs": float("inf")})):
        with pytest.raises(ValueError):
            read(**bad)


@pytest.mark.parametrize("arch", ("v6e", "v5e"))
def test_matrix_production_footprints_and_expert_mlp(arch):
    jax = pytest.importorskip("jax")
    from selkie import numpy_ref as ref
    from selkie.backends.tpu_pallas.kernels.w8a8_dense import w8a8_dense
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import ragged_gmm_moe
    from selkie.backends.tpu_pallas.kernels.chunked_gated_deltanet import chunked_gated_deltanet

    shape = jax.ShapeDtypeStruct
    dense = partial(w8a8_dense, arch=arch)
    _matrix_audit(dense, (shape((128, 8192), np.int8), shape((256, 8192), np.int8),
                          shape((128,), np.float32), shape((256,), np.float32)), arch, 1.56)
    delta = partial(chunked_gated_deltanet, arch=arch)
    q = shape((1, 128, 16, 128), np.float32)
    gate = shape((1, 128, 32), np.float32)
    _matrix_audit(delta, (shape((1, 32, 128, 128), np.float32), q, q,
                          shape((1, 128, 32, 128), np.float32), gate, gate), arch, 2.05)

    def mlp(x, gate_up, down, ids, probs):
        return ragged_gmm_moe(x, gate_up, ids, probs, codec="q4_g64", down=down, arch=arch)

    def packed(n, k):
        meta = shape((256, n, k//64), np.float16)
        return shape((256, n, k//8), np.uint32), meta, meta

    _matrix_audit(mlp, (shape((64, 2048), np.float32), packed(1024, 2048), packed(2048, 512),
                        shape((64, 8), np.int32), shape((64, 8), np.float32)), arch, 1.31)

    rng = np.random.default_rng(428)
    x = rng.standard_normal((3, 64), dtype=np.float32)
    ids = np.array([[0, 0], [1, 2], [2, 2]], np.int32)
    probs = np.array([[.8, .2], [.3, .7], [.1, .9]], np.float32)
    gate_up = rng.standard_normal((3, 128, 64), dtype=np.float32)*.05
    down = rng.standard_normal((3, 64, 64), dtype=np.float32)*.05
    shared = rng.standard_normal((3, 64), dtype=np.float32)
    expected = ref._moe(x, ids, probs, (gate_up, down), {"K": 2, "E": 3, "codec": "bf16"})
    got = ragged_gmm_moe(x, gate_up, ids, probs, codec="bf16", down=down, shared=shared,
                         arch=arch, interpret=True)
    np.testing.assert_allclose(got, expected + shared, rtol=.02, atol=.005)


def test_tpu_lifecycle_synthetic_receipt(tmp_path):
    pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.probe_driver import ingest_stage1_receipt, stage1_receipt_exists

    path = tmp_path / "summary.json"
    assert not stage1_receipt_exists(path)
    report = dict(mode="synthetic", synthetic=True, verdict="✓", failure_reasons=[],
                  target=dict(device_kind="synthetic TPU v6e", platform="synthetic",
                              num_devices=1, jaxlib_version="0.12.1", jax_version="0.12.1",
                              mxu_dim=256, TPU_ACCELERATOR_TYPE=None),
                  hbm=dict(hbm_read_gbs=1380., hbm_write_gbs=1220., hbm_rw_gbs=1290.,
                           dispatch_overhead_us=7., dispatch_intercept_us=3.),
                  vmem=dict(vmem_bw_gbs=17400.),
                  mxu=dict(mxu_bf16_tflops=740., mxu_i8_tops=1380.,
                           pallas_bf16_tflops=610., pallas_i8_tops=1120.),
                  dma_overlap=dict(dma_overlap_eff=.75, parity=dict(passed=True)))
    path.write_text(json.dumps(report))
    fixture = ingest_stage1_receipt(path)
    assert fixture.key.backend == "synthetic" and fixture.tpu.dma_overlap_eff == .75
    assert not stage1_receipt_exists(path)
    report.update(mode="live", synthetic=False)
    report["target"].update(device_kind="TPU v6e", platform="tpu")
    path.write_text(json.dumps(report))
    assert stage1_receipt_exists(path)
    assert ingest_stage1_receipt(path).key != fixture.key


def test_tpu_moe_tiles_and_v5e_rates():
    from selkie.lower.tpu_plan import lower_tpu_execution_plan
    from selkie.lower.tpu_schedule import load_tpu_v1
    from selkie.models import sparse_decoder
    from selkie.target import TPU_HARDWARE_PROFILES

    assert load_tpu_v1("v5e").moe_tiles == (
        (64, 1024, 512), (64, 512, 512), (32, 1024, 512), (32, 128, 128), (8, 128, 128))
    assert load_tpu_v1("v6e").moe_tiles == (
        (128, 1024, 512), (64, 1024, 512), (64, 256, 256), (32, 256, 256), (8, 256, 256))
    p = TPU_HARDWARE_PROFILES["tpu_v5e_1"]
    assert (p.dram_read_gbs, p.dram_write_gbs, p.dram_rw_gbs) == (682.46, 603.33, 637.95)
    assert p.tpu.vmem_gbs == 3025.51 and p.tpu.mosaic_limit_bytes == 16 << 20
    for dtype, rate in (("bf16", 117.52), ("s8", 209.93)):
        assert p.matrix_rate_exact(f"{dtype}_issued_128x128x128") == rate
        key = f"{dtype}_useful_m16_n2048_k2048"
        assert p.matrix_rate_exact(key) == dict(p.tpu.small_m_rates)[key] == rate / 8
    plan = lower_tpu_execution_plan(sparse_decoder(), p)
    assert any(launch.family == "ragged_gmm_moe" for launch in plan.launches)


def test_tpu_profile_compatibility():
    from dataclasses import asdict
    from selkie.target import HARDWARE_PROFILES, TPU_HARDWARE_PROFILES, TargetProfile

    for profile in HARDWARE_PROFILES.values():
        original = asdict(profile)
        del original["tpu"]
        del original["hw"]
        for field in ("direct_launch_us", "rw_turnaround_us_per_gb",
                      "direct_serial_drain_us", "graphed_serial_drain_us"):
            if original[field] is None:
                del original[field]
        assert profile.ltw_enabled and profile.to_dict() == json.loads(json.dumps(original))
        assert TargetProfile.from_dict(profile.to_dict()) == profile
    for profile in TPU_HARDWARE_PROFILES.values():
        assert not profile.ltw_enabled
        data = profile.to_dict()
        assert TargetProfile.from_dict(json.loads(json.dumps(data))) == profile
        for bad in (data | {"extra": 1}, data | {"tpu": data["tpu"] | {"extra": 1}},
                    {k: v for k, v in data.items() if k != "issue_us"}):
            with pytest.raises(ValueError):
                TargetProfile.from_dict(bad)
        for bad in (dict(mxus_per_core=0), dict(mxu_dim=64), dict(dma_overlap_eff=1.1),
                    dict(mosaic_limit_bytes=49 << 20), dict(vmem_bytes=1024),
                    dict(mesh=(3,)), dict(ltw_enabled=True), dict(vmem_gbs=float("nan"))):
            with pytest.raises(ValueError):
                replace(profile.tpu, **bad)
        for bad in (dict(key=replace(profile.key, cores=3)), dict(cache_sweep=((128, 5.),)),
                    dict(cache_gbs=2.), dict(has_pdl=True), dict(matrix_tops=(("s8", 1.),))):
            with pytest.raises(ValueError):
                replace(profile, **bad)
        with pytest.raises(KeyError):
            profile.matrix_rate_exact("bf16")


def test_tpu_stage_work_bases_and_transfers():
    from selkie.sim import SelkieSim, TpuStage
    from selkie.target import TPU_HARDWARE_PROFILES

    p = TPU_HARDWARE_PROFILES["tpu_v6e_1"]
    sim = SelkieSim(p)
    stage = TpuStage("dense", 120000, 20000, 180000, 4096, 0, "s8_issued_256x256x256",
                     250000, "f32", 4, 2, logical_m=4, logical_n=2048, logical_k=2048,
                     block_shapes=((8, 128),))
    issued = sim.tpu_stage_cost(stage)
    assert issued.matrix_ops == 2*256*2048**2
    assert issued.matrix_us == pytest.approx(issued.matrix_ops / (1e6*1120))
    key = "s8_useful_m4_n2048_k2048"
    useful = sim.tpu_stage_cost(replace(stage, matrix_rate_key=key))
    assert useful.matrix_ops == 2*4*2048**2
    assert useful.matrix_us == pytest.approx(useful.matrix_ops / (1e6*p.matrix_rate_exact(key)))
    assert issued.hbm_us == pytest.approx((40000/1290 + 100000/1380)/1000)
    assert issued.vmem_us == pytest.approx(180/p.tpu.vmem_gbs)
    assert issued.vpu_us == pytest.approx(.25/dict(p.tpu.vpu_tops)["f32"])
    c = max(issued.vmem_us, issued.vpu_us, issued.matrix_us)
    expected = issued.hbm_us + c - p.tpu.dma_overlap_eff*.75*min(issued.hbm_us, c)
    assert issued.total_us == pytest.approx(expected + p.issue_us)
    assert sim.tpu_stage_cost(replace(stage, buffers=1)).overlap_us == 0
    assert sim.tpu_stage_cost(replace(stage, tiles=1)).overlap_us == 0
    serial = sim.tpu_stage_cost(replace(stage, sequential_steps=4, serial_edges=3))
    assert serial.total_us == pytest.approx(4*expected + p.issue_us + 3*p.serial_drain_us)
    for hidden in (0, 4, 80):
        result = sim.simulate_tpu_stages((stage,), ple_host_bytes=16384, overlapped_l0_us=hidden)
        stall = max(0., p.tpu.h2d_latency_us + 16.384/p.tpu.h2d_gbs - hidden)
        assert result["total_us"] == pytest.approx(issued.total_us + stall)
    for params in (dict(vmem_live_bytes=p.tpu.mosaic_limit_bytes), dict(vmem_live_bytes=0),
                   dict(block_shapes=((4, 256),)), dict(block_shapes=((8, 64),)),
                   dict(family="LastTileWins"), dict(family="atomic_add"), dict(split_k=2)):
        bad = replace(stage, **params)
        assert sim.check_tpu_guardrails(bad).failures == ("G5_TPU",)
        with pytest.raises(ValueError, match="G5_TPU"):
            sim.tpu_stage_cost(bad)


def test_matrix_delta_runtime_accepted_rows():
    pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels.chunked_gated_deltanet import commit_delta, verify_delta

    _, args = _matrix_delta_fixture(4)
    state, *features = (np.repeat(x, 4, axis=0) for x in args)
    counts = np.arange(1, 5, dtype=np.int32)
    live = np.arange(4)[None, :] < counts[:, None]
    path = np.where(live, np.arange(4, dtype=np.int32), -1)
    y, journal = verify_delta(state, *features, interpret=True)
    accepted = commit_delta(state, journal, path, interpret=True)
    for x in features:
        x[~live] = np.nan
    clean_y, clean_journal = verify_delta(state, *features, active_m=counts, interpret=True)
    clean = commit_delta(state, clean_journal, path, interpret=True)
    np.testing.assert_allclose(np.asarray(clean_y)[live], np.asarray(y)[live], atol=1e-5)
    np.testing.assert_allclose(np.asarray(clean_y)[~live], 0., atol=1e-5)
    # Rejected candidates have zero causal influence on committed bytes.
    np.testing.assert_array_equal(np.asarray(accepted).view(np.uint32), np.asarray(clean).view(np.uint32))
    invalid = commit_delta(state, journal, [0, 2], interpret=True)
    np.testing.assert_array_equal(np.asarray(invalid).view(np.uint32), state.view(np.uint32))


def test_tpu_lowering_and_full_round():
    from statistics import median
    from time import perf_counter_ns
    from selkie._schedule import Schedule
    from selkie.ir import LastTileWins
    from selkie.lower.plan import lower, verify_plan
    from selkie.lower.tpu_plan import lower_tpu_execution_plan, verify_tpu_execution_plan
    from selkie.lower.tpu_schedule import load_tpu_v1
    from selkie.models import shortlist_decoder, sparse_decoder
    from selkie.sim import SelkieSim
    from selkie.target import TPU_HARDWARE_PROFILES

    model = shortlist_decoder()
    for p in TPU_HARDWARE_PROFILES.values():
        table = load_tpu_v1(p)
        assert table == load_tpu_v1(p.key.arch) and not table.ltw_enabled
        portable = lower(model, p)
        assert not portable.counters and not portable.persistent_handles
        verify_plan(portable, p)
        for bad in (Schedule(sync_mode="ltw_slab"), Schedule(split_k=2), LastTileWins(1, 1)):
            with pytest.raises(ValueError):
                lower(model, p, (bad,) * len(model.ops))
    p = TPU_HARDWARE_PROFILES["tpu_v6e_1"]
    plan = lower_tpu_execution_plan(sparse_decoder(), p)
    assert len(plan.launches) == len(plan.stages) == len(plan.portable.model.ops)
    assert 0 < plan.peak_vmem_bytes < p.tpu.mosaic_limit_bytes
    with pytest.raises(ValueError):
        verify_tpu_execution_plan(replace(plan, stages=()), p)
    sim = SelkieSim(p)
    samples = []
    for i in range(300):
        start = perf_counter_ns()
        result = sim.simulate_tpu_stages(plan.stages, ple_host_bytes=4096, overlapped_l0_us=i/10)
        samples.append(perf_counter_ns() - start)
    assert result["total_us"] > 0 and median(samples) < 100_000


def test_tpu_runner_owns_outputs():
    pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.emit import KERNELS
    from selkie.backends.tpu_pallas.runtime import TpuBackendRunner
    from selkie.target import TPU_HARDWARE_PROFILES

    assert set(KERNELS) >= {"w8a8_dense", "ragged_gmm_moe", "chunked_gated_deltanet",
                            "flash_attn_fp8_kv", "sparse_indexer_attn"}
    runner = TpuBackendRunner(TPU_HARDWARE_PROFILES["tpu_v5e_1"], interpret=True)
    x = np.ones((8, 128), np.int8)
    with pytest.raises(RuntimeError):
        runner.run("w8a8_dense", x, x)
    with runner.episode():
        with runner.round():
            out = runner.run("w8a8_dense", x, x)
            np.testing.assert_array_equal(out, 128)
    assert out.is_deleted() and x.all()


def test_tpu_region_and_carrier_mapping():
    from selkie.ir import OpNode, TensorSpec
    from selkie.lower.tpu_plan import lower_tpu_execution_plan
    from selkie.models import shortlist_decoder
    from selkie.ops import OpKind
    from selkie.target import TPU_HARDWARE_PROFILES

    from selkie.tests.graphs import stencil_block
    model = stencil_block()
    first = model.visits[0]
    i = next(i for i, op in enumerate(first.ops) if op.op is OpKind.Linear)
    dot = first.ops[i]
    shape = (model.max_batch, model.max_verify_m, model.d_model)
    region = OpNode("region", OpKind.RegionEpoch, dot.inputs, (TensorSpec("region", "bf16", shape),),
                    attrs=(("disjoint_effects", True), ("mode", "serial")))
    carrier = OpNode("carrier", OpKind.DeferredCarrier, ("region",),
                     (TensorSpec("carrier", "bf16", shape),),
                     attrs=(("g2_guard", True), ("partial_monoid", "max_abs_bits"),
                            ("payload", "x"), ("slice_dep", (0,))))
    ops = (*first.ops[:i], region, carrier, replace(dot, inputs=("carrier",)), *first.ops[i+1:])
    model = replace(model, visits=(replace(first, ops=ops), *model.visits[1:]))
    for chips, mode in ((1, "tpu_pipeline"), (4, "tpu_ici_overlap")):
        plan = lower_tpu_execution_plan(model, TPU_HARDWARE_PROFILES[f"tpu_v6e_{chips}"])
        idx = next(i for i, launch in enumerate(plan.launches) if launch.family == mode)
        launch = plan.launches[idx+1]
        assert launch.op_ids == ("carrier", dot.op_id) and launch.dependencies == (idx,)
        assert launch.schedule.reduction == "vmem_fuse"
        assert launch.semantics == ("parallel", "parallel", "arbitrary")


def test_tpu_runner_quarantines_host_failure_and_scrubs_device():
    jnp = pytest.importorskip("jax.numpy")
    from selkie.backends.tpu_pallas.runtime import TpuBackendRunner
    from selkie.target import TPU_HARDWARE_PROFILES

    class FailedHost:
        def wipe_round(self):
            raise RuntimeError("host fence failed")

    runner = TpuBackendRunner(TPU_HARDWARE_PROFILES["tpu_v6e_1"], interpret=True, host_ple=FailedHost())
    with pytest.raises(RuntimeError, match="host fence failed"), runner.episode(), runner.round():
        value = runner.own(jnp.ones((8, 128)))
    assert value.is_deleted() and runner.quarantined
    with pytest.raises(RuntimeError, match="quarantined"), runner.episode():
        pass


def test_qwen4_tpu_prefetch_and_stage_accounting():
    from selkie.lower.tpu_plan import lower_tpu_execution_plan
    from selkie.models.qwen4 import qwen4_35b_a3b
    from selkie.sim import SelkieSim
    from selkie.target import TPU_HARDWARE_PROFILES

    model = qwen4_35b_a3b(max_verify_m=4)
    profile = TPU_HARDWARE_PROFILES["tpu_v6e_4"]
    plan = lower_tpu_execution_plan(model, profile)
    assert plan.host_ple_bytes == 0
    assert not any(s.family == "host_ple_prefetch" for s in plan.stages)
    assert sum(s.family == "verify_delta" for s in plan.stages) == 30
    assert sum(s.family == "sparse_indexer_attn" for s in plan.stages) == 10
    assert any("tpu_ici_overlap" in launch.schedule.phases for launch in plan.launches)
    sim = SelkieSim(profile)
    cold = sim.simulate_tpu_stages(plan.stages, ple_host_bytes=plan.host_ple_bytes)
    hidden = sim.simulate_tpu_stages(plan.stages, ple_host_bytes=plan.host_ple_bytes,
                                     overlapped_l0_us=70.)
    assert cold["total_us"] - hidden["total_us"] == pytest.approx(cold["ple_h2d_us"])
    assert hidden["ple_stall_us"] == 0
    assert hidden["device_us"] == pytest.approx(sum(c.total_us for c in hidden["stages"]))
    assert sum(c.ici_us for c in hidden["stages"]) > 0


def _training_decoder():
    from selkie.models import llama3_8b

    return llama3_8b(layers=1, d_model=8, vocab=256, head_dim=4, n_heads=2, kv_heads=1, ffn_dim=16)


def test_training_uint8_tokens_in_emitted_step():
    jax = pytest.importorskip("jax")
    from selkie import autodiff as ad
    from selkie.backends.tpu_pallas.train_emit import emit_jax_training_module

    graph = ad.build_training_graph(_training_decoder(), seq_len=3)
    module = {}
    exec(emit_jax_training_module(graph, None, ad.ShardingPlan()), module)
    step = jax.jit(module["build_jax_training_step"]())
    rng = np.random.default_rng(8)
    params = {w.name: rng.normal(0., .2, w.shape).astype(np.float32) for w in graph.canonical_weights}
    tokens = np.array([[255, 156, 2]], np.uint8)
    labels = np.array([[156, 2, -100]], np.int32)
    actual = step(params, tokens, labels)
    expected = step(params, tokens.astype(np.int32), labels)
    jax.tree.map(partial(np.testing.assert_allclose, atol=1e-5, rtol=1e-5), actual, expected)


def test_training_uint8_ce_padding_and_gradient():
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.train_emit import tiled_linear_ce_vjp

    rng = np.random.default_rng(11)
    x = rng.standard_normal((3, 4), dtype=np.float32)
    w = rng.standard_normal((200, 4), dtype=np.float32)
    labels = np.array([156, 2, 199], np.uint8)
    ce = partial(tiled_linear_ce_vjp, chunk_size=2, v_tile=31)
    run = jax.jit(jax.value_and_grad(ce, argnums=(0, 1)))
    actual = run(x, w, labels)
    expected = run(x, w, labels.astype(np.int32))
    jax.tree.map(partial(np.testing.assert_allclose, atol=1e-5, rtol=1e-5), actual, expected)
    assert np.isnan(ce(x, w, np.array([156, 2, 200], np.uint8)))
    assert np.isnan(ce(x, w, np.array([2**32 - 100, 2, 199], np.uint32)))


@pytest.mark.parametrize("bias", (False, True))
def test_training_split_vocabulary_head(bias):
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.train_emit import _run_op

    attrs = dict(bias=bias, rot128=False, chunk_size=2, v_tile=3, softcap=0., ignore_index=-100)
    targets = jax.numpy.array([[6, 1, 4]])
    rng = np.random.default_rng(91)
    args = tuple(rng.standard_normal(shape, dtype=np.float32)
                 for shape in ((1, 3, 4), (2, 4), (5, 4), (7,)))

    def loss(x, left, right, offset):
        ws = (left, right, offset) if bias else (left, right)
        return _run_op("FusedLinearCrossEntropy", attrs, ("x", "labels"), ("loss",), True,
                       (x, targets), ws)

    def reference(x, left, right, offset):
        scores = x @ jax.numpy.concatenate((left, right)).T + (offset if bias else 0.)
        return -jax.nn.log_softmax(scores)[0, jax.numpy.arange(3), targets[0]].mean()

    actual, expected = (jax.value_and_grad(fn, argnums=(0, 1, 2, 3))(*args) for fn in (loss, reference))
    jax.tree.map(partial(np.testing.assert_allclose, atol=1e-5, rtol=1e-5), actual, expected)


@pytest.mark.parametrize("kind,layout", (("CausalConv", (3, 4)), ("CausalConv", (4, 3)),
                                         ("GroupedMoE", (3, 4))))
def test_training_convolution_pullback(kind, layout):
    jax = pytest.importorskip("jax")
    from selkie import autodiff as ad
    from selkie.backends.tpu_pallas.train_emit import _run_op

    rng = np.random.default_rng(4)
    x = rng.standard_normal((2, 5, 4), dtype=np.float32)
    if kind == "CausalConv":
        attrs = dict(taps=3, dilation=2, dynamic_taps=True, tap_order="chronological",
                     res=True, bias=True, act="silu")
        shapes = ((2, 5, 6), layout, (4,))
        fixed = ()
    else:
        attrs = dict(E=2, K=1, f=3, gate_cap=0., up_cap=0., fused_conv=True)
        shapes = ((2, 5, 1), (2, 6, 4), (2, 4, 3), layout, (4,))
        fixed = (np.arange(10, dtype=np.int32).reshape(2, 5, 1) % 2,)
    args = (x, *(rng.standard_normal(shape, dtype=np.float32) for shape in shapes))

    def run(x, control, *ws):
        return _run_op(kind, attrs, (), ("y",), True, (x, *fixed, control), ws)

    def reference(x, control, *ws):
        return ad.kernel_numpy(kind, (x, *fixed, control), ws, attrs)[0]

    dy = rng.standard_normal(x.shape, dtype=np.float32)
    y, pullback = jax.vjp(run, *args)
    expected = ad.vjp_numpy(reference, *args, cotangent=dy)
    jax.tree.map(partial(np.testing.assert_allclose, atol=1e-5, rtol=1e-4), (y, pullback(dy)), expected)


def _training_row_program(monoid, suffix):
    from selkie import autodiff as ad
    from selkie.backends.tpu_pallas.train_emit import _program
    from selkie.ir import OpNode, TensorSpec
    from selkie.ops import OpKind

    spec = _training_decoder()
    norm, *tail = spec.post_ops
    inputs = (norm.outputs[0].name,) * (2 if monoid == "dot" else 1)
    out = TensorSpec("row", "f32", (1, spec.max_verify_m, *suffix))
    row = OpNode("row", OpKind.RowReduce, inputs, (out,), order=norm.order,
                 attrs=(("monoid", monoid), ("order", "ordered")))
    graph = ad.build_training_graph(replace(spec, post_ops=(norm, row, *tail)), seq_len=3)
    return _program(graph, None, ad.ShardingPlan(), "v6e")


@pytest.mark.parametrize("suffix", ((), (1,), (2,)))
def test_training_row_dot_shape_and_scaling(suffix):
    pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.train_emit import _run_op

    program = _training_row_program("dot", suffix)
    kind, inputs, _, outputs, attrs = next(op for op in program["tape"] if op[0] == "RowReduce")
    x = np.arange(24, dtype=np.float32).reshape(1, 3, 8)
    actual = _run_op(kind, attrs, inputs, outputs, True, (x, x), ())
    expected = (x * x).reshape(1, 3, *suffix, -1).sum(-1)
    if suffix:
        expected /= np.sqrt(8 // suffix[0])
    np.testing.assert_allclose(actual, expected, rtol=1e-5)


def test_training_unsupported_row_reduction_rejected_at_emission():
    with pytest.raises(ValueError, match="RowReduce.*lse"):
        _training_row_program("lse", ())


@pytest.mark.parametrize("promoted", (False, True))
def test_training_gated_bf16_rmsnorm_rounding(promoted):
    jnp = pytest.importorskip("jax.numpy")
    from selkie.backends.tpu_pallas.train_emit import _run_op
    from selkie.numpy_ref import ref_rmsnorm

    rng = np.random.default_rng(18)
    x, gate, w = (jnp.asarray(rng.normal(size=shape), jnp.bfloat16)
                  for shape in ((1, 4, 8), (1, 4, 8), (4,)))
    if promoted:
        x, gate = x.astype(jnp.float32), gate.astype(jnp.float32)
    attrs = dict(dim=8, group_size=4, eps=1e-6, gate="sigmoid", rot128=False,
                 scale_offset=1., bf16_before_scale=True)
    actual = _run_op("RMSNorm", attrs, ("x", "gate"), ("y",), True, (x, gate), (w,))
    expected = ref_rmsnorm(x, w, group_size=4, gate=gate, scale_offset=1., bf16_before_scale=True)
    np.testing.assert_allclose(np.asarray(actual, np.float32), expected, atol=1e-5, rtol=5e-3)


def test_training_deferred_rmsnorm_peak():
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.train_emit import _run_op
    from selkie.numpy_ref import max_abs_bits

    x = jax.numpy.arange(24, dtype=jax.numpy.float32).reshape(1, 3, 8) - 9
    attrs = dict(dim=8, eps=1e-6, rot128=False, defer_peak=True)

    def run(x):
        y, peak = _run_op("RMSNorm", attrs, ("x",), ("y", "peak"), True, (x,), ())
        return y.sum(), (y, peak)

    (_, (y, peak)), grad = jax.value_and_grad(run, has_aux=True)(x)
    np.testing.assert_array_equal(peak, max_abs_bits(y))
    assert np.isfinite(grad).all()
