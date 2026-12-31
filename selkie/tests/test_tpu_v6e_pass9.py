"""Pass 9 CPU interpretation, numerical references and offline TPU export."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
j = jax.numpy

from selkie.backends.tpu_pallas import q4_decode as dec
from selkie.backends.tpu_pallas.kernels import flash_attn_fp8_kv as flash
from selkie.backends.tpu_pallas.kernels.primitives import lower_to_tpu_mlir


NEW = ("int8", "e5m2")
FOLDED = ("xla_folded_pmask", "xla_folded_pmask_exp2", "xla_folded_pmask_chunked")
PALLAS = ("v6e_batched_kv", "v6e_batched_kv_exp2", "v6e_pipelined_bf16",
          "v6e_pipelined_xla_block", "pallas_decode")
NATIVE = {"int8": ("xla_int8_dot_pmask", "v6e_int8_mxu_batched"),
          "e5m2": ("xla_fp8_dot_pmask", "v6e_fp8_mxu_batched")}


def test_unpack_law_and_formats():
    assert dec.DEFAULT_FAST_KV_DTYPE == flash.DEFAULT_FAST_KV_DTYPE == "int8"
    law = flash.TRILLIUM_V6E_KV_UNPACK_LAW
    for name, ms, gbs in (("bfloat16", .6896196, 1557.005955), ("float8_e4m3fn", .6526754, 822.569553),
                          ("float8_e5m2", .3554716, 1510.306061), ("int8", .3625518, 1480.811603)):
        row = law[name]
        assert row["source"] == "pass8_run2_fp8_attn.json"
        assert row["input_bytes"] == (1 << (30 if name == "bfloat16" else 29))
        assert row["dev_ms"] == pytest.approx(ms)
        assert row["gbs"] == pytest.approx(gbs)
        assert row["speedup_vs_bf16"] == pytest.approx(.6896196/ms)
        assert row["speedup_vs_e4m3fn"] == pytest.approx(.6526754/ms)
    for short, dtype in (("bf16", j.bfloat16), ("e4m3fn", j.float8_e4m3fn),
                         ("e5m2", j.float8_e5m2), ("uint8", j.uint8), ("int8", j.int8)):
        for spec in (short, dtype, dtype.__name__, j.dtype(dtype)):
            assert flash.resolve_kv_dtype(spec) == dtype
            assert dec.LLAMA3_8B.storage(64, 4096, kv_dtype=spec) == dec.LLAMA3_8B.storage(
                64, 4096, fp8=dtype != j.bfloat16)
    with pytest.raises(ValueError):
        flash.resolve_kv_dtype("int4")


def quantized(kv, fmt, block=None):
    return jax.vmap(lambda a: flash.quantize_kv(a, dtype=fmt, block_size=block))(kv)


def error(actual, expected):
    a, b = (np.asarray(x, np.float32).ravel() for x in (actual, expected))
    assert np.isfinite(a).all()
    return np.linalg.norm(a-b)/np.linalg.norm(b)


@pytest.mark.parametrize("fmt,limit", [("int8", 127.), ("e5m2", 57344.), ("e4m3fn", 448.), ("uint8", 448.)])
def test_quantization_and_append(fmt, limit):
    dtype = flash.resolve_kv_dtype(fmt)
    assert dtype in flash.FAST_KV_DTYPES and flash.kv_dtype_max(dtype) == limit
    x = j.asarray(np.random.default_rng(9).normal(size=(1, 2, 133, 128)), j.float32)
    x = x.at[:, 0, :128].set(0).at[..., 128:, :].multiply(8)
    codes, scale = flash.quantize_kv(x, dtype=dtype, block_size=128)
    assert codes.dtype == dtype and scale.shape == (1, 2, 2, 1) and scale.dtype == j.float32
    assert scale[0, 0, 0, 0] == 1 and not np.any(codes[0, 0, :128])
    np.testing.assert_allclose(scale[..., 1, 0], j.abs(x[..., 128:, :]).max((-1, -2))/limit)
    y = flash.dequantize_kv(codes, scale, block_size=128)
    assert error(y, x) < {"int8": .012, "e5m2": .056}.get(fmt, .03)
    extrema = flash.encode_kv(j.array([-j.inf, -1e20, 0., 1e20, j.inf]), 1., dtype)
    if dtype == j.uint8:
        extrema = jax.lax.bitcast_convert_type(extrema, j.float8_e4m3fn)
    np.testing.assert_array_equal(extrema.astype(j.float32), [-limit, -limit, 0., limit, limit])
    if fmt in NEW:
        with pytest.raises(ValueError, match="as_bytes"):
            flash.encode_kv(x, 1., dtype, as_bytes=True)
    else:
        old, factors = flash.quantize_fp8_kv(x, block_size=128, as_bytes=dtype == j.uint8)
        np.testing.assert_array_equal(codes, old)
        np.testing.assert_array_equal(flash.dequantize_fp8_kv(old, factors, block_size=128), y)
    if dtype == j.int8:
        assert codes.min() >= -127 and codes.max() <= 127
        np.testing.assert_array_equal(flash.encode_kv(j.array([-2.5, -.5, 1.5, j.nan]), 1., dtype),
                                      [-2, 0, 2, 0])
    cache = j.stack((codes, codes))[None]
    token = j.stack((x, x))[..., 128, :]
    with pytest.raises(ValueError, match="calibrated"):
        dec.append_kv(cache, 0, 132, token)
    updated = dec.append_kv(cache, 0, 132, token, j.stack((scale, scale)), block_size=128)
    np.testing.assert_array_equal(updated, cache.at[..., 132, :].set(cache[..., 128, :]))


@pytest.mark.parametrize("coherent", [False, True])
def test_int8_quantization_advantage(coherent):
    rng = np.random.default_rng(87)
    kv = rng.normal(size=(2, 2, 2, 256, 128))
    if coherent:
        kv += rng.normal(size=(2, 2, 2, 1, 128))
    kv = j.asarray(kv, j.bfloat16)
    errors = {}
    for fmt in ("int8", "e4m3fn", "e5m2"):
        codes, scales = quantized(kv, fmt)
        errors[fmt] = error(jax.vmap(flash.dequantize_kv)(codes, scales), kv)
    assert errors["int8"] < .45 * errors["e4m3fn"]
    assert errors["int8"] < .25 * errors["e5m2"]


@pytest.mark.parametrize("fmt", NEW)
def test_prefill(fmt):
    rng = np.random.default_rng(7)
    q = j.asarray(rng.normal(size=(1, 3, 4, 128)), j.float32)
    kv = j.asarray(rng.normal(size=(2, 1, 2, 133, 128)), j.float32)
    codes, scales = quantized(kv, fmt, 128)
    k, v = jax.vmap(lambda a, s: flash.dequantize_kv(a, s, block_size=128))(codes, scales)
    for mask in (None, j.asarray(rng.random((1, 3, 133)) < .5).at[:, 0].set(False)):
        out = flash.flash_attn_fp8_kv(q, *codes, mask, k_scale=scales[0], v_scale=scales[1],
                                      block_size=128, tile_kv=128, kv_heads_first=True, interpret=True)
        live = j.arange(133) <= 130+j.arange(3)[:, None] if mask is None else mask[0]
        logits = q[0].reshape(3, 2, 2, 128) @ k.swapaxes(-1, -2) * 128**-.5
        p = jax.nn.softmax(logits, where=live[:, None, None, :])
        np.testing.assert_allclose(out, (p @ v).reshape(q.shape), atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("fmt,backend", [(f, k) for f in NEW for k in (*PALLAS, NATIVE[f][1])])
def test_offline_bank_export(fmt, backend):
    def run(q, cache, scale, idx):
        return dec.decode_attention(q, cache, 4095, scale, layer_idx=idx, tile_kv=1024, backend=backend)
    shape = jax.ShapeDtypeStruct
    module = lower_to_tpu_mlir(run, shape((64, 8, 4, 128), j.float32),
                               shape((4, 2, 64, 8, 4096, 128), flash.resolve_kv_dtype(fmt)),
                               shape((2, 64, 8, 1, 1), j.float32), shape((), j.int32))
    assert "@tpu_custom_call" in module and "stablehlo.dynamic_slice" not in module


@pytest.mark.parametrize("fmt", NEW)
def test_native_dot_types_and_full_prefix(fmt):
    q = j.ones((1, 1, 4, 128))
    cache = j.ones((2, 1, 1, 256, 128), flash.resolve_kv_dtype(fmt))
    scale = j.ones((2, 1, 1, 1, 1))
    def lower(backend):
        return jax.jit(lambda q, a, s: dec.decode_attention(q, a, 255, s, backend=backend)
                       ).lower(q, cache, scale).as_text()
    hlo = lower(NATIVE[fmt][0])
    dots = [line for line in hlo.splitlines() if "stablehlo.dot_general" in line]
    assert len(dots) == 2
    assert all(line.count("xi8" if fmt == "int8" else "f8E5M2") == 2 for line in dots)
    if fmt == "int8":
        assert all("xi32" in line for line in dots) and "bf16" not in hlo
    exp2 = lower("xla_folded_pmask_exp2")
    # 0.11.2 lowers exp2(x) to exp(log(2)*x), 0.12.1 has a dedicated op.
    assert exp2.count("stablehlo.exp2 ") + exp2.count("stablehlo.exponential ") == 1
    assert "stablehlo.select" not in exp2
    for backend in NATIVE["e5m2" if fmt == "int8" else "int8"]:
        with pytest.raises(ValueError, match="require"):
            lower(backend)


@pytest.mark.parametrize("backend", NATIVE["int8"])
def test_int8_dot_extremes(backend):
    # A full row of maximum products overflows int16 for both contractions.
    key = j.full((1, 1, 4096, 128), 127, j.int8).at[..., 2048:, :].set(-127)
    cache = j.stack((key, -key))
    q = j.ones((1, 1, 4, 128)).at[:, :, 0].set(0.)
    scales = j.ones((2, 1, 1, 1, 1))
    out = dec.decode_attention(q, cache, 4095, scales, backend=backend, tile_kv=1024, interpret=True)
    # The zero query averages both halves. The other rows select the first
    # half, with small FP32 rounding error when centering large logits.
    np.testing.assert_array_equal(out[:, :128], 0.)
    np.testing.assert_allclose(out[:, 128:], -127., rtol=1e-4)


def attention_data(fmt, length, block):
    rng = np.random.default_rng(77)
    q = j.asarray(rng.normal(size=(1, 2, 4, 128)), j.float32)
    kv = j.asarray(rng.normal(size=(2, 1, 2, length, 128)), j.bfloat16).at[1].add(.5)
    if block:
        kv = kv.at[1, :, :, 128:256].multiply(3).at[0, :, :, 256:].multiply(.5)
    codes, scales = quantized(kv, fmt, block)
    return q, kv, codes, scales


@pytest.mark.parametrize("fmt", NEW)
@pytest.mark.parametrize("pos", [132, 255])
def test_decode_planes(fmt, pos):
    q, kv, codes, scales = attention_data(fmt, 256, None)
    dirty = codes.at[..., pos+1:, :].set(-127 if fmt == "int8" else j.nan)
    ref = dec.decode_attention(q, codes, pos, scales, backend="xla_dequant_ref")
    base = dec.decode_attention(q, kv, pos, backend="xla_dequant_ref")
    results = {}
    for backend in (*FOLDED, *PALLAS, *NATIVE[fmt], "xla", "chunked", "xla_folded_bf16",
                    "xla_bf16_scores", "xla_dequant_ref", "pallas"):
        out = dec.decode_attention(q, dirty, pos, scales, backend=backend, interpret=True, tile_kv=128)
        results[backend] = out
        native = backend in NATIVE[fmt]
        tol = (.008 if fmt == "int8" else .025) if native else .005
        assert error(out, ref) < tol, (backend, error(out, ref))
        assert error(out, base) < (.01 if fmt == "int8" else .035), (backend, error(out, base))
    assert error(results[FOLDED[0]], results[FOLDED[1]]) < .005


@pytest.mark.parametrize("fmt", NEW)
@pytest.mark.parametrize("block", [None, 128])
def test_carried_bank(fmt, block):
    q, _, codes, scales = attention_data(fmt, 389, block)
    k, v = jax.vmap(lambda a, s: flash.dequantize_kv(a, s, block_size=block))(codes, scales)
    cases = []
    for pos in (-1, 0, 127, 255, 264, 388):
        dirty = codes.at[..., pos+1:, :].set(127 if fmt == "int8" else j.nan)
        bank = j.stack((j.zeros_like(codes), dirty))
        logits = q @ k[..., :pos+1, :].swapaxes(-1, -2) * 128**-.5
        ref = jax.nn.softmax(logits) @ v[..., :pos+1, :] if pos >= 0 else None
        cases.append((j.int32(pos), bank, ref))
    for backend in (*FOLDED, *PALLAS, *NATIVE[fmt]):
        @jax.jit
        def run(q, bank, idx, pos, scales):
            return dec.decode_attention(q, bank, pos, scales, backend=backend, layer_idx=idx,
                                        block_size=block, tile_kv=256, interpret=True)
        for pos, bank, ref in cases:
            out = run(q, bank, j.int32(1), pos, scales)
            if ref is None:
                np.testing.assert_array_equal(out, 0.)
                continue
            tol = (.012 if fmt == "int8" else .035) if backend in NATIVE[fmt] else .005
            assert error(out, ref) < tol, (backend, pos, error(out, ref))


def tiny_weights(spec):
    rng = np.random.default_rng(904)
    layout = "byte_pair" if spec.experts else "bf16_pair"
    def panel(n, k, *, expert=False):
        # Independent uniform nibbles are already exchangeable in split layout.
        layers = spec.layers * (spec.experts if expert else 1)
        tn = n if expert else 512
        shape = (layers, n//tn, 1, dec.packed_panel_rows("q4_g64", k), tn)
        words = rng.integers(2**32, size=shape, dtype=np.uint32)
        words[..., k//8:, :] = np.array([1/512, -7.5/512], np.float16).view(np.uint32)[0]
        return j.asarray(words)

    norms = tuple(j.ones((2, width)) for width in spec.norm_widths)
    banks = tuple(panel(n, k) for n, k in spec.projections)
    router = experts = None
    if spec.experts:
        d, f, e = spec.d_model, spec.intermediate, spec.experts
        router = j.asarray(rng.normal(size=(2, e, d))*d**-.5, j.bfloat16)
        experts = dec.PackedTpuMoeWeights(
            "q4_g64", "v6e", f, d, (e, 2*f, d), (e, d, f),
            panel(2*f, d, expert=True), panel(d, f, expert=True), fused_multitile=True,
            coarse_panels=True, affine_bf16_exact=True, q4_layout=layout)
    return dec.DecodeWeights(norms, banks, router, experts)


@pytest.mark.parametrize("moe", [False, True])
def test_segmented_decode(moe):
    spec = dec.DecodeSpec(2, 512, 4, 2, 128, 512, 1e6, 1e-6, True, 8 if moe else 0, 4 if moe else 0)
    weights = tiny_weights(spec)
    rng = np.random.default_rng(11)
    x = j.asarray(rng.normal(size=(4, 512)), j.float32)
    kv = j.asarray(rng.normal(size=(2, 2, 4, 2, 128, 128)), j.bfloat16)
    mode = "w4a8_split_u8" if moe else "w4a16_mxu_pair"

    def build(backend):
        return jax.jit(dec.make_decode(spec, mode, backend=backend, tile_kv=128, interpret=True,
                                       compact_routes=moe, fuse_qkv_norm=moe, expert_chunk=256))

    base, _ = build("xla")(x, weights, 127, None, kv)
    decode = build("xla_folded_pmask")
    for fmt in NEW:
        codes, scales = jax.vmap(lambda layer: quantized(layer, fmt))(kv)
        out, cache = decode(x, weights, 127, scales, codes)
        hidden, chunks = x, []
        for i in (0, 1):
            hidden, updated = decode(hidden, weights, 127, scales[i:i+1], codes[i:i+1], first_layer=j.int32(i))
            chunks.append(updated)
        np.testing.assert_array_equal(cache, j.concatenate(chunks))
        np.testing.assert_array_equal(cache[..., :-1, :], codes[..., :-1, :])
        assert np.all(np.any(cache[..., -1, :] != codes[..., -1, :], axis=-1))
        assert np.isfinite(cache).all() and error(out, base) < .01
        np.testing.assert_allclose(out, hidden, atol=1e-6, rtol=1e-6)
