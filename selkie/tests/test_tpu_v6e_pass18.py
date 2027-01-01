"""Pass 18 sequence-packed INT4 KV, native FP8 and persistent batch decode."""
import sys
from dataclasses import replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
j = jax.numpy
shape = jax.ShapeDtypeStruct

from selkie.backends.tpu_pallas import q4_decode as dec
from selkie.backends.tpu_pallas.kernels import flash_attn_fp8_kv as flash
from selkie.backends.tpu_pallas.kernels import ragged_gmm_moe as moe
from selkie.backends.tpu_pallas.kernels.primitives import audit_mosaic_jaxpr, lower_to_tpu_mlir
from selkie.tests.test_tpu_v6e_pass12 import WIDE, kernel_eqns
from selkie.tests.test_tpu_v6e_pass13 import BYTE, measure, stack
from selkie.tests.test_tpu_v6e_pass14 import SPECS, abstract_weights


RING = "v6e_batch_ring_decode"
REF = "xla_dequant_ref"
INT4 = "int4_g64"
VMEM = 48 << 20


def test_recommended_tile_n():
    for n in (6144, 4096, 28672, 24576, 2048):
        assert dec.recommended_tile_n(n) == dec.recommended_tile_n(n, batch=32) == 2048
        assert dec.recommended_tile_n(n, arch="v5e") == 1024
        for batch in (1, 16, 31):
            assert dec.recommended_tile_n(n, batch=batch) == 1024
    for n, tn in ((5120, 1024), (1536, 512), (768, 256), (384, 128)):
        assert dec.recommended_tile_n(n) == tn
    budget = 2 * 4 * moe.q4_packed_panel_rows(2048, 128) * 2048 * 4
    assert dec.recommended_tile_n(4096, tile_k=2048, vmem_limit_bytes=budget) == 2048
    assert dec.recommended_tile_n(4096, tile_k=2048, vmem_limit_bytes=budget-1) == 1024
    assert dec.recommended_tile_n(4096, tile_k=4096) == 2048
    assert dec.recommended_tile_n(4096, tile_k=8192) == 1024
    for n in (0, -256, 64, 129, 4096., True):
        with pytest.raises(ValueError):
            dec.recommended_tile_n(n)
    for opts in (dict(batch=0), dict(batch=True), dict(batch=65), dict(arch="v4"), dict(group_size=32),
                 dict(group_size=128.), dict(dma_slots=1), dict(dma_slots=7), dict(dma_slots=4.),
                 dict(tile_k=0), dict(tile_k=129), dict(tile_k=128.), dict(tile_k=True),
                 dict(group_size=64, tile_k=192),
                 dict(vmem_limit_bytes=0), dict(vmem_limit_bytes=1), dict(vmem_limit_bytes=1e9)):
        with pytest.raises(ValueError):
            dec.recommended_tile_n(4096, **opts)


def test_decode_policy():
    folded, chunked = "xla_folded_pmask", "xla_folded_pmask_chunked"
    for fmt in ("e5m2", "e4m3fn", "int8", "uint8"):
        assert dec.recommended_decode_config(64, kv_dtype=fmt) == (WIDE, folded, 128, fmt, 512, None)
        for length, ring, expected in ((2047, True, folded), (2047, False, folded),
                                       (2048, True, RING), (4096, False, chunked)):
            opts = dict(kv_dtype=fmt, context=length, batch_ring=ring)
            assert dec.recommended_decode_backend(**opts) == expected
            assert dec.recommended_decode_config(64, **opts).backend == expected
            assert dec.recommended_decode_config(64, parity_ok=False, **opts).backend == folded
        assert dec.recommended_decode_backend(4096, arch="v5e", kv_dtype=fmt) == folded
    assert dec.recommended_decode_config(1, kv_dtype=INT4) == (BYTE, REF, 128, INT4, 512, None)
    assert dec.recommended_decode_backend(128, kv_dtype=INT4) == REF
    assert dec.recommended_decode_backend(1024, kv_dtype=INT4) == RING
    assert dec.recommended_decode_config(64, context=4096, kv_dtype=INT4, batch_ring=False).backend == REF
    for opts in (dict(batch=True), dict(batch=0), dict(batch=65), dict(batch=1.), dict(batch_ring=1),
                 dict(kv_dtype="bf16"), dict(kv_dtype="bad"), dict(arch="v4"), dict(kv_dtype=INT4, arch="v5e")):
        with pytest.raises(ValueError):
            dec.recommended_decode_backend(2048, **opts)
        with pytest.raises(ValueError):
            dec.recommended_decode_config(**dict({"batch": 64}, **opts))
    for length in (True, 0, -1, 4096.):
        with pytest.raises(ValueError):
            dec.recommended_decode_config(1, context=length)


def test_int4_storage():
    spec = dec.LLAMA3_8B
    packed = spec.storage(64, 4096, kv_dtype=INT4)
    fp8 = spec.storage(64, 4096, kv_dtype="e5m2")
    assert packed["kv_bytes_per_layer"] == 268_435_456
    assert packed["kv_bytes_total"] == 8_589_934_592
    assert packed["kv_scale_bytes"] == 536_870_912
    assert packed["resident_bytes"] - packed["weight_bytes"] == 9_126_805_504
    assert fp8["resident_bytes"] - fp8["weight_bytes"] == 17_180_000_256
    with pytest.raises(ValueError):
        spec.storage(64, 4095, kv_dtype=INT4)
    with pytest.raises(ValueError):
        replace(spec, head_dim=96).storage(64, 4096, kv_dtype=INT4)


def test_fwht_b64():
    rng = np.random.default_rng(18)
    # Dyadic inputs allow bit-exact comparison despite the different summation order.
    x = rng.integers(-128, 128, size=(2, 3, 256)).astype(np.float32) / 64
    ref = x
    for width in (1, 2, 4, 8, 16, 32):
        a, b = np.split(ref.reshape(-1, 2*width), 2, axis=-1)
        ref = np.concatenate((a+b, a-b), axis=-1).reshape(x.shape)
    transform = jax.jit(flash.kv_fwht_b64_jax)
    y = transform(j.asarray(x))
    np.testing.assert_array_equal(y, ref/8)
    np.testing.assert_array_equal(transform(y), x)
    h = transform(j.eye(64))
    np.testing.assert_array_equal(h @ h.T, j.eye(64))
    for bad in (j.ones((1, 96)), j.ones((0, 64)), j.ones((1, 0)), j.ones((1, 64), j.int32)):
        with pytest.raises(ValueError):
            transform(bad)


def test_int4_levels():
    # All 16 levels in each token lane. The two halves exercise independent scales.
    levels = np.tile(np.arange(-15, 16, 2), 8).reshape(8, 16)
    x = np.repeat(levels, 8, axis=1).astype(np.float32)
    x[:, 64:] *= 2
    x = j.broadcast_to(j.asarray(x), (1, 2, 1, 1, 8, 128))
    cache = flash.quantize_kv_int4_g64(x)
    np.testing.assert_array_equal(flash.dequantize_kv_int4_g64(cache), x)
    np.testing.assert_array_equal(cache.codes[..., 0], 0x88888888)
    np.testing.assert_array_equal(cache.codes[..., -1], 0x77777777)
    zero = flash.quantize_kv_int4_g64(j.zeros_like(x))
    for a in (*zero, flash.dequantize_kv_int4_g64(zero)):
        np.testing.assert_array_equal(a, 0.)
    for bad in (x[..., :7, :], x[..., :127], x[0]):
        with pytest.raises(ValueError):
            flash.quantize_kv_int4_g64(bad)


@pytest.mark.parametrize("fwht", (False, True))
def test_int4_nonfinite_scales(fwht):
    x = j.zeros((1, 2, 1, 1, 8, 128))
    x = x.at[0, 0, 0, 0, 2, 5].set(j.nan).at[0, 0, 0, 0, 3, 70].set(j.inf)

    def quantize(x):
        return flash.quantize_kv_int4_g64(x, fwht_b64=fwht)

    for run in (quantize, jax.jit(quantize)):
        scales = run(x).scales[0, 0, 0, 0, :, :, 0].astype(j.float32)
        assert j.isnan(scales[0, 2])
        assert j.isposinf(scales[1, 3])
        np.testing.assert_array_equal(scales.at[0, 2].set(0.).at[1, 3].set(0.), 0.)


@pytest.mark.parametrize("fwht", (False, True))
def test_int4_roundtrip_append(fwht):
    rng = np.random.default_rng(18)
    x = j.asarray(rng.standard_normal((2, 2, 2, 3, 24, 128), dtype=np.float32))
    cache = flash.quantize_kv_int4_g64(x, fwht_b64=fwht)
    assert cache.codes.shape == (2, 2, 2, 3, 3, 128) and cache.codes.dtype == j.uint32
    assert cache.scales.shape == (2, 2, 2, 3, 2, 8, 3) and cache.scales.dtype == j.bfloat16
    assert len(jax.tree.leaves(cache)) == 2
    measure("roundtrip", flash.dequantize_kv_int4_g64(cache, fwht_b64=fwht), x, .12, .993)

    @jax.jit
    def append(cache, pos, pair):
        return dec.append_kv(cache, j.int32(1), pos, pair, fwht_b64=fwht)

    for pos in (0, 7, 8, 13, 23):
        pair = x[0, ..., pos, :]
        q, scale = flash.encode_kv_int4_g64_token(pair, fwht_b64=fwht)
        cache = append(cache, j.int32(pos), pair)
        np.testing.assert_array_equal((cache.codes[1, ..., pos//8, :] >> (4*(pos%8))) & 15, q)
        np.testing.assert_array_equal(cache.scales[1, ..., pos%8, pos//8], scale)
        x = x.at[1, ..., pos, :].set(pair)
        expected = flash.quantize_kv_int4_g64(x, fwht_b64=fwht)
        for actual, ref in zip(cache, expected):
            np.testing.assert_array_equal(actual, ref)
    with pytest.raises(ValueError):
        dec.append_kv(cache, 0, 1, pair, scale)


@pytest.mark.parametrize("jit", (False, True))
def test_int4_integer_scalar_indices(jit):
    cache = flash.quantize_kv_int4_g64(j.zeros((1, 2, 1, 1, 128, 128)))
    pair = j.ones((2, 1, 1, 128))
    q = j.ones((1, 1, 1, 128))

    def decode(bank, layer, pos):
        return flash.flash_attn_fp8_kv_decode(q, bank, None, pos, backend=RING, layer_idx=layer, interpret=True)

    append = flash.append_kv_int4_g64
    if jit:
        append, decode = jax.jit(append), jax.jit(decode)
    for bad in (-0.5, j.float32(j.nan), True, False, j.array([0])):
        with pytest.raises(ValueError, match="layer must be an integer scalar"):
            append(cache, bad, 0, pair)
        with pytest.raises(ValueError, match="pos must be an integer scalar"):
            append(cache, 0, bad, pair)
        with pytest.raises(ValueError, match="layer_idx must be an integer scalar"):
            decode(cache, bad, 0)
        with pytest.raises(ValueError, match="pos must be an integer scalar"):
            decode(cache, 0, bad)


def test_int4_append_x64():
    with jax.enable_x64():
        x = j.zeros((2, 2, 1, 1, 2048, 128), j.float32)
        cache = flash.quantize_kv_int4_g64(x)
        pair = j.full((2, 1, 1, 128), -30., j.float32)
        expected = flash.quantize_kv_int4_g64(x.at[1, ..., 1037, :].set(pair))
        for append in (flash.append_kv_int4_g64, jax.jit(flash.append_kv_int4_g64)):
            actual = append(cache, j.int64(1), j.int64(1037), pair)
            for a, ref in zip(actual, expected):
                np.testing.assert_array_equal(a, ref)


@pytest.mark.parametrize("s", (24, 128, 2048))
def test_int4_append_dynamic_bounds_and_windows(s):
    x = j.ones((2, 2, 1, 1, s, 128))
    cache = flash.quantize_kv_int4_g64(x)
    pair = j.full((2, 1, 1, 128), -30.)
    append = jax.jit(flash.append_kv_int4_g64)
    for layer, pos in ((1, -1), (1, s), (-1, 0), (2, s-1)):
        with pytest.raises(ValueError):
            flash.append_kv_int4_g64(cache, layer, pos, pair)
        actual = append(cache, j.int32(layer), j.int32(pos), pair)
        for a, ref in zip(actual, cache):
            np.testing.assert_array_equal(a, ref)
    for pos in (s//2-1, s//2, s-1):
        actual = append(cache, j.int32(1), j.int32(pos), pair)
        expected = flash.quantize_kv_int4_g64(x.at[1, ..., pos, :].set(pair))
        for a, ref in zip(actual, expected):
            np.testing.assert_array_equal(a, ref)


def test_int4_append_4k_tile_shapes():
    args = (abstract_cache(dec.LLAMA3_8B), shape((), j.int32), shape((), j.int32),
            shape((2, 64, 8, 128), j.float32))
    graph = jax.make_jaxpr(flash.append_kv_int4_g64)(*args)
    windows = [e.params["slice_sizes"] for e in graph.jaxpr.eqns if e.primitive.name == "dynamic_slice"]
    assert windows == [(1, 2, 64, 8, 8, 128), (1, 2, 64, 8, 2, 8, 128)]


@pytest.mark.parametrize("fmt,native,mask", [("e5m2", True, "auto"), ("e5m2", True, False),
                                           ("e4m3fn", False, "tail"), ("uint8", False, True)])
def test_fp8_ring_prefix(fmt, native, mask):
    rng = np.random.default_rng(17)
    s = 1024
    q = j.asarray(rng.normal(size=(4, 2, 4, 128)), j.float32)
    kv = j.asarray(rng.standard_normal((2, 4, 2, s, 128), dtype=np.float32))
    codes, scales = jax.vmap(lambda x: flash.quantize_kv(x, dtype=fmt))(kv)
    poison = j.asarray(127 if fmt == "uint8" else j.nan, codes.dtype)

    @jax.jit
    def run(q, bank, scales, pos):
        return dec.decode_attention(q, bank, pos, scales, backend=RING, layer_idx=j.int32(1),
                                    fp8_dot=native, v_mask=mask, interpret=True)

    @jax.jit
    def reference(q, codes, scales, pos):
        return dec.decode_attention(q, codes, pos, scales, backend="xla_fp8_dot_pmask" if native else REF)

    for pos in (-1, 0, 511, 512, s-20, s-1):
        dirty = j.where(j.arange(s)[:, None] <= pos, codes, poison)
        if mask is False:
            # The caller guarantees finite V padding when disabling the tail mask.
            dirty = dirty.at[1].set(codes[1])
        out = run(q, j.stack((j.zeros_like(codes), dirty)), scales, j.int32(pos))
        ref = reference(q, codes, scales, j.int32(pos))
        assert np.isfinite(out).all()
        if pos < 0:
            np.testing.assert_array_equal(out, 0.)
        elif native:
            np.testing.assert_allclose(out, ref, rtol=1.e-5, atol=1.e-6)
        else:
            measure(f"{fmt} {pos}", out, ref, .01, .9999)


@pytest.mark.parametrize("fmt,native,mask,complete", [
    ("e5m2", True, "auto", False), ("e5m2", False, "tail", False), ("e5m2", True, False, False),
    ("e5m2", True, True, True), ("int8", False, "auto", False),
])
def test_one_byte_auto_export(fmt, native, mask, complete):
    dtype = dec.resolve_kv_dtype(fmt)
    args = (shape((64, 8, 4, 128), j.float32), shape((32, 2, 64, 8, 4096, 128), dtype),
            shape((2, 64, 8, 1, 1), j.float32), shape((), j.int32), shape((), j.int32))

    def run(q, bank, scales, layer, pos):
        return dec.decode_attention(q, bank, 4095 if complete else pos, scales, layer_idx=layer,
                                    backend="auto", fp8_dot=native, v_mask=mask)

    module = lower_to_tpu_mlir(run, *args, vmem_limit_bytes=VMEM)
    assert module.count("@tpu_custom_call") == 1 and "stablehlo.dynamic_slice" not in module
    eqns = kernel_eqns(run, *args)
    dots = [e for e in eqns if e.primitive.name == "dot_general"]
    dot_type = j.float8_e5m2 if native else j.bfloat16
    assert all(v.aval.dtype == dot_type for dot in dots for v in dot.invars)
    assert all(dot.outvars[0].aval.dtype == j.float32 for dot in dots)
    assert [e.invars[0].aval.shape for e in dots] == [(8, 128)]*8 + [(8, 4096)]*8
    # Only the two DMA prefetch guards may branch. Neither returns an accumulator.
    assert all(not e.outvars for e in eqns if e.primitive.name == "cond")
    v_masks = [e for e in eqns if e.primitive.name == "select_n" and e.outvars[0].aval.shape == (4096, 128)]
    assert len(v_masks) == (8 if fmt == "e5m2" and mask and not complete else 0)
    assert all(e.primitive.name != "dynamic_slice" for e in eqns)


def test_ring_guards():
    q = j.ones((1, 1, 1, 128))
    kv = j.zeros((1, 2, 1, 1, 128, 128))
    packed = flash.quantize_kv_int4_g64(kv)
    for opts in (dict(v_mask="always"), dict(v_mask=1), dict(fp8_dot=1)):
        with pytest.raises(ValueError):
            dec.decode_attention(q, kv.astype(j.float8_e5m2), 0, backend=RING, layer_idx=0, **opts)
    for bank in (kv.astype(j.int8), kv.astype(j.uint8), packed):
        with pytest.raises(ValueError):
            dec.decode_attention(q, bank, 0, backend=RING, layer_idx=0, fp8_dot=True)
    with pytest.raises(ValueError):
        dec.decode_attention(q, kv.astype(j.float8_e5m2), 0, backend="v6e_batched_kv", layer_idx=0, fp8_dot=True)
    with pytest.raises(ValueError):
        dec.decode_attention(q, packed, 0, j.ones(2), backend=RING, layer_idx=0)
    with pytest.raises(ValueError):
        dec.decode_attention(q, packed._replace(scales=packed.scales[..., :-1]), 0, backend=RING, layer_idx=0)
    with pytest.raises(ValueError, match="batch_ring=False"):
        dec.decode_attention(q, packed, 0, backend=RING, layer_idx=0, batch_ring=False)
    with pytest.raises(ValueError, match="batch_ring=False"):
        dec.make_decode(dec.LLAMA3_8B, WIDE, backend=RING, batch_ring=False)


@pytest.mark.parametrize("packed", (False, True))
def test_ring_clamps_dynamic_layer(packed):
    q = j.ones((1, 1, 1, 128))
    kv = j.full((2, 2, 1, 1, 128, 128), 15.).at[1].set(-15.)
    bank = flash.quantize_kv_int4_g64(kv) if packed else kv.astype(j.int8)

    def run(bank, layer):
        return flash.flash_attn_fp8_kv_decode(q, bank, None, 0, backend=RING, layer_idx=layer, interpret=True)

    traced = jax.jit(run)
    for layer, expected in ((-1, 15.), (2, -15.)):
        with pytest.raises(ValueError, match="layer_idx"):
            run(bank, layer)
        np.testing.assert_array_equal(traced(bank, j.int32(layer)), expected)


@pytest.mark.parametrize("s", (1536, 1032))
def test_int4_ring_alignment(s):
    q = j.ones((1, 1, 1, 128))
    cache = flash.quantize_kv_int4_g64(j.ones((1, 2, 1, 1, s, 128)))
    assert dec.recommended_decode_backend(s, kv_dtype=INT4) == REF
    with pytest.raises(ValueError, match="S divisible by 1024"):
        dec.decode_attention(q, cache, 0, layer_idx=0, backend=RING)
    auto = dec.decode_attention(q, cache, 0, layer_idx=0, backend="auto")
    np.testing.assert_array_equal(auto, dec.decode_attention(q, cache, 0, layer_idx=0, backend=REF))


@pytest.mark.parametrize("backend", ("auto", "xla_folded_pmask"))
def test_folded_future_scale_nan(backend):
    q = j.ones((1, 2, 3, 128))
    kv = j.ones((1, 2, 1, 2, 2048, 128), j.int8)
    scales = j.ones((2, 1, 2, 4, 1))

    @jax.jit
    def run(q, kv, scales, pos):
        return dec.decode_attention(q, kv, pos, scales, backend=backend, layer_idx=0)

    for pos in (-1, 511, 512, 812):
        dirty = j.where(j.arange(4)[:, None]*512 <= pos, scales, j.nan)
        out = run(q, kv, dirty, j.int32(pos))
        assert np.isfinite(out).all()
        np.testing.assert_array_equal(out, run(q, kv, scales, j.int32(pos)))


def test_auto_fallbacks():
    rng = np.random.default_rng(18)
    q = j.asarray(rng.standard_normal((1, 1, 4, 128), dtype=np.float32))
    kv = j.asarray(rng.standard_normal((2, 1, 1, 2048, 128), dtype=np.float32))
    for block, ring, layer, expected in ((None, False, 0, "xla_folded_pmask_chunked"),
                                         (512, True, 0, "xla_folded_pmask"),
                                         (None, True, None, "xla_folded_pmask")):
        codes, scales = jax.vmap(lambda a: flash.quantize_kv(a, dtype="int8", block_size=block))(kv)
        bank = codes if layer is None else codes[None]
        args = q, bank, j.int32(812), scales
        out = dec.decode_attention(*args, layer_idx=layer, backend="auto", batch_ring=ring)
        np.testing.assert_array_equal(out, dec.decode_attention(*args, layer_idx=layer, backend=expected))
    args = q, kv.astype(j.bfloat16), j.int32(812)
    np.testing.assert_array_equal(dec.decode_attention(*args, backend="auto"), dec.decode_attention(*args))


@pytest.mark.parametrize("fwht", (False, True))
def test_int4_ring_prefix(fwht):
    rng = np.random.default_rng(18)
    s = 1024
    q = j.asarray(rng.standard_normal((2, 1, 4, 128), dtype=np.float32))
    kv = j.asarray(rng.standard_normal((2, 2, 2, 1, s, 128), dtype=np.float32))
    # Both planes have high-variance outlier channels, with a persistent V offset.
    kv = kv.at[..., ::64].multiply(8.).at[:, 1, ..., ::64].add(8.)
    cache = flash.quantize_kv_int4_g64(kv, fwht_b64=fwht)

    @jax.jit
    def run(q, bank, pos):
        return dec.decode_attention(q, bank, pos, backend="auto", layer_idx=1, fwht_b64=fwht, interpret=True)

    ids = 8*j.arange(s//8)[None, :] + j.arange(8)[:, None]
    for pos in (-1, 0, 511, s-20, s-1):
        dirty = cache._replace(scales=j.where(ids <= pos, cache.scales, j.bfloat16(j.nan)))
        out = run(q, dirty, j.int32(pos))
        ref = dec.decode_attention(q, cache, pos, backend=REF, layer_idx=1, fwht_b64=fwht)
        assert np.isfinite(out).all()
        if pos < 0:
            np.testing.assert_array_equal(out, 0.)
        else:
            measure(f"outliers FWHT={fwht} pos={pos}", out, ref, .08, .995)
            if fwht:
                raw = dec.decode_attention(q, kv[1], pos, backend=REF)
                measure(f"original FP32 pos={pos}", out, raw, .1, .995)
    opt_out = dec.decode_attention(q, cache, s-1, backend="auto", batch_ring=False, layer_idx=1, fwht_b64=fwht)
    np.testing.assert_array_equal(opt_out, ref)


def test_int4_4k_mixed_entropy():
    # Two peaks compete with 4094 low-probability tokens. At a 9-bit gap each
    # background weight rounds to zero in INT8, despite carrying ~80% of the mass.
    s, d = 4096, 128
    gaps = (0, 4, 8, 9, 10, 11, 12, 16)
    q = j.zeros((1, 1, len(gaps), d)).at[0, 0, :, 0].set(j.asarray(gaps) * (d**.5 * np.log(2.)))
    peaks = (j.arange(s) == 127) | (j.arange(s) == 3077)
    k = j.zeros((s, d)).at[:, 0].set(peaks.astype(j.float32))
    # Orthogonal peak and background values make lost mass change the direction.
    v = j.where(peaks[:, None] | (j.arange(d) % 2 == 0), 15., -15.)
    cache = flash.quantize_kv_int4_g64(j.stack((k, v))[None, :, None, None])
    out = dec.decode_attention(q, cache, s-1, layer_idx=0, backend=RING, interpret=True)
    ref = dec.decode_attention(q, cache, s-1, layer_idx=0, backend=REF)
    for gap, a, b in zip(gaps, out.reshape(-1, d), ref.reshape(-1, d)):
        measure(f"4K gap={gap}", a, b, .01, .9999)


@pytest.mark.parametrize("fwht", (False, True))
def test_int4_4k_needle(fwht):
    # A single hot key. Both values are exactly representable in their stored basis.
    s, needle = 4096, 3077
    q = j.ones((1, 1, 1, 128), j.float32) * 15.
    value = j.where(j.arange(128) % 2 == 0, 15., -15.)
    if fwht:
        value = flash.kv_fwht_b64_jax(value)
    kv = j.zeros((1, 2, 1, 1, s, 128)).at[0, 0, 0, 0, needle].set(q[0, 0, 0])
    kv = kv.at[0, 1, 0, 0, needle].set(value)
    cache = flash.quantize_kv_int4_g64(kv, fwht_b64=fwht)
    out = dec.decode_attention(q, cache, s-1, layer_idx=0, backend=RING, fwht_b64=fwht, interpret=True)
    np.testing.assert_array_equal(out[0], value)


def abstract_cache(spec, s=4096):
    prefix = (spec.layers, 2, 64, spec.kv_heads)
    return flash.PackedInt4KvCache(shape((*prefix, s//8, 128), j.uint32),
                                   shape((*prefix, 2, 8, s//8), j.bfloat16))


@pytest.mark.parametrize("packed,native,expected_mib", [(True, False, 40.5), (False, True, 44), (False, False, 40)])
def test_ring_vmem_large_bank(packed, native, expected_mib):
    q = shape((64, 32, 1, 128), j.float32)
    if packed:
        bank = abstract_cache(replace(dec.LLAMA3_8B, kv_heads=32))
        scales = None
    else:
        bank = shape((1, 2, 64, 32, 4096, 128), j.float8_e5m2)
        scales = shape((2, 64, 32, 1, 1), j.float32)

    def run(q, bank, scales):
        return dec.decode_attention(q, bank, 0, scales, backend=RING, layer_idx=0, fp8_dot=native)

    report = audit_mosaic_jaxpr(run, q, bank, scales, vmem_limit_bytes=VMEM)
    assert report["vmem_bytes"] == expected_mib * (1 << 20) < VMEM


@pytest.mark.parametrize("packed", (False, True))
def test_ring_vmem_auto_fallback(packed):
    # The double-buffered inputs and outputs alone consume 48 MiB.
    h, d = (48, 128) if packed else (32, 256)
    q = shape((64, h, 1, d), j.float32)
    if packed:
        bank = abstract_cache(replace(dec.LLAMA3_8B, kv_heads=h))
        scales = None
    else:
        bank = shape((1, 2, 64, h, 4096, d), j.int8)
        scales = shape((2, 64, h, 1, 1), j.float32)

    def trace(backend):
        def run(q, bank, scales):
            return dec.decode_attention(q, bank, 0, scales, backend=backend, layer_idx=0)
        return [e.primitive.name for e in jax.make_jaxpr(run)(q, bank, scales).jaxpr.eqns]

    with pytest.raises(ValueError, match="exceeds VMEM budget"):
        trace(RING)
    ops = trace("auto")
    assert "pallas_call" not in ops
    assert ("dot_general" if packed else "while") in ops


@pytest.mark.parametrize("fwht", (False, True))
def test_int4_ring_export(fwht):
    args = (shape((64, 8, 4, 128), j.float32), abstract_cache(dec.LLAMA3_8B),
            shape((), j.int32), shape((), j.int32))

    def run(q, bank, layer, pos):
        return dec.decode_attention(q, bank, pos, backend=RING, layer_idx=layer, fwht_b64=fwht)

    module = lower_to_tpu_mlir(run, *args, vmem_limit_bytes=VMEM)
    assert module.count("@tpu_custom_call") == 1 and "stablehlo.dynamic_slice" not in module
    assert module.count("stablehlo.dot_general") == (2 if fwht else 0)
    report = audit_mosaic_jaxpr(run, *args, vmem_limit_bytes=VMEM)
    assert report["vmem_bytes"] < VMEM
    assert len(report["block_shapes"]) == 4  # Q, codes, scales, output
    eqns = kernel_eqns(run, *args)
    assert all(e.primitive.name != "dynamic_slice" for e in eqns)
    dots = [e for e in eqns if e.primitive.name == "dot_general"]
    assert [e.invars[0].aval.shape for e in dots] == (
        [(512, 256)] + [(16, 128)]*16 + [(512, 256)] + [(16, 4096)]*16
    )
    assert all(v.aval.dtype == j.bfloat16 for dot in dots for v in dot.invars)
    assert all(dot.outvars[0].aval.dtype == j.float32 for dot in dots)


@pytest.mark.parametrize("spec", SPECS)
@pytest.mark.parametrize("burst", (False, True))
def test_int4_stack_export(spec, burst):
    def panel(n, k):
        # Qwen MoE's 5120-wide QKV needs 1024. All other dense projections use 2048.
        tn = dec.recommended_tile_n(n)
        tk = dec.recommended_tile_k(k, tile_n=tn)
        return shape((spec.layers, n//tn, k//tk, moe.q4_packed_panel_rows(tk, 128), tn), j.uint32)

    banks = tuple(panel(n, k) for n, k in spec.projections)
    weights = abstract_weights(spec, 128)._replace(projections=banks)
    args = (shape((64, spec.d_model), j.float32), weights, shape((), j.int32), None, abstract_cache(spec))
    opts = dict(backend="auto", group_size=128, fuse_post_qkv="split", fwht_b64=True, fuse_qkv_norm=True,
                fuse_o_residual_norm=bool(spec.experts), two_stage_moe=bool(spec.experts),
                k_chunk=512, expert_chunk=512, moe_workers=1)
    fn = (dec.make_decode_burst(spec, WIDE, burst_steps=16, **opts) if burst else
          dec.make_decode(spec, WIDE, **opts))
    module = lower_to_tpu_mlir(fn, *args, vmem_limit_bytes=VMEM)
    assert module.count("@tpu_custom_call") == (5 if spec.experts else 4)
    assert module.count("stablehlo.while") >= 1 + int(burst)
    assert audit_mosaic_jaxpr(fn, *args, vmem_limit_bytes=VMEM)["vmem_bytes"] < VMEM


@pytest.mark.parametrize("experts", (0, 4))
def test_int4_burst(experts):
    spec, x, weights, kv = stack(experts)
    cache = flash.quantize_kv_int4_g64(kv, fwht_b64=True)
    opts = dict(fwht_b64=True, interpret=True, fuse_post_qkv="split" if experts else False)
    burst = dec.make_decode_burst(spec, BYTE, backend="auto", burst_steps=4, return_history=True, **opts)
    with pytest.raises(ValueError, match="position"):
        burst(x, weights, 29, None, cache)
    with pytest.raises(ValueError, match="scales"):
        burst(x, weights, 28, cache.scales, cache)
    out, updated = jax.jit(burst, donate_argnums=(4,))(x, weights, j.int32(28), None, jax.tree.map(j.copy, cache))
    for backend in (RING, REF):
        step = jax.jit(dec.make_decode(spec, BYTE, backend=backend, **opts))
        cur, bank = x, cache
        history = []
        for pos in range(28, 32):
            cur, bank = step(cur, weights, j.int32(pos), None, bank)
            history.append(cur)
        if backend == RING:
            measure("INT4 burst", out, j.stack(history), .01, .9999)
        else:
            np.testing.assert_array_equal(out, j.stack(history))
            for actual, expected in zip(updated, bank):
                np.testing.assert_array_equal(actual, expected)


def test_no_torch_or_mlx():
    assert "torch" not in sys.modules and "mlx" not in sys.modules
