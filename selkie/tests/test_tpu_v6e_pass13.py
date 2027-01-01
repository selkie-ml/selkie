"""Pass 13 CPU parity and offline Trillium export for packed decode."""
import math
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
j = jax.numpy
shape = jax.ShapeDtypeStruct

from selkie.backends.tpu_pallas import q4_decode as dec
from selkie.backends.tpu_pallas.kernels import flash_attn_fp8_kv as flash
from selkie.backends.tpu_pallas.kernels import ragged_gmm_moe as moe
from selkie.backends.tpu_pallas.kernels.primitives import _bodies, lower_to_tpu_mlir
from selkie.tests.test_tpu_v6e_pass9 import attention_data
from selkie.tests.test_tpu_v6e_pass10 import FACT, check, gaussian_bank
from selkie.tests.test_tpu_v6e_pass12 import BATCHES, WIDE, expert_weights, kernel_eqns


BYTE = "w4a8_byte_factored_bf16"
I8 = "w4a8_byte_factored_i8"
CENTER = I8 + "_c"
INT_MODES = (I8, CENTER, "w4a8_split_u8_factored_i8", "w4a8_split_u8_factored_i8_c")
NATIVE = "v6e_native_kv_pipelined"
FORMATS = ("int8", "e5m2", "e4m3fn", "uint8")


def measure(label, out, ref, limit, cosine):
    a, b = (np.asarray(t, np.float64).ravel() for t in (out, ref))
    norm = np.linalg.norm
    cos, rel = (a @ b)/(norm(a)*norm(b)), norm(a-b)/norm(b)
    print(f"{label} cos={cos:.16g} rel_l2={rel:.16g}")
    assert cos >= cosine and rel <= limit, (cos, rel)


def test_defaults_and_bounds():
    for b in (1, 16, 17, 64):
        assert dec.recommended_dense_q4_mode(b, layout="byte_pair") == (BYTE if b <= 16 else WIDE)
    for bad in (True, 1., 0, -1, 2, 32, None):
        with pytest.raises(ValueError, match="burst_steps"):
            dec.make_decode_burst(dec.LLAMA3_8B, BYTE, burst_steps=bad)
        with pytest.raises(ValueError, match="group_size"):
            moe.q4_packed_panel_rows(1024, bad)
        with pytest.raises(ValueError, match="group_size"):
            dec.make_decode(dec.LLAMA3_8B, BYTE, group_size=bad)
    with pytest.raises(ValueError, match="trace"):
        dec.make_decode_burst(dec.LLAMA3_8B, BYTE, burst_steps=4, trace="routes")
    for n in (1, 4):
        fn = dec.make_decode_burst(dec.LLAMA3_8B, BYTE, burst_steps=n)
        for pos in (-1, 17-n):
            with pytest.raises(ValueError, match="position"):
                fn(None, None, pos, None, shape((16, 128), j.bfloat16))


@pytest.mark.parametrize("b", BATCHES)
def test_gaussian_g64(b):
    rng = np.random.default_rng(42)
    raw = gaussian_bank(rng, 1, 256, 2048, 256, 2048)
    x = j.asarray(rng.normal(size=(b, 2048)), j.float32)

    def run(mode):
        layout = "bf16_pair" if mode == FACT else "byte_pair"
        bank = j.asarray(moe.pack_q4_split_pairs(raw, 2048, layout))
        return moe.q4_fused_decode(x, (bank,), 0, tile_k=2048, mode=mode, q4_layout=layout,
                                   interpret=True, k_chunk=512)

    ref = run(FACT)
    for mode in INT_MODES:
        measure(f"G64 B={b} {mode}", run(mode), ref, .012, .99993)


@pytest.mark.parametrize("mode", INT_MODES)
def test_bias_elision_and_native_dots(mode, monkeypatch):
    rng = np.random.default_rng(19)
    raw = gaussian_bank(rng, 1, 128, 512, 128, 512)
    raw[..., 64:, :] &= 0xffff
    raw[..., 64:, 1::2] = np.array([1/256, -8/256], np.float16).view(np.uint32)[0]
    bank = j.asarray(moe.pack_q4_split_pairs(raw, 512))
    x = j.asarray(rng.normal(size=(4, 512)), j.float32)

    def run(x, w, skip=True, interpret=False):
        return moe.q4_fused_decode(x, (w,), 0, tile_k=512, mode=mode, q4_layout="byte_pair",
                                   symmetric_zero_bias=skip, interpret=interpret, k_chunk=512)

    check(run(x, bank, True, True), run(x, bank, False, True), 1e-5)
    assert lower_to_tpu_mlir(run, x, bank).count("@tpu_custom_call") == 1
    for skip in (True, False):
        eqns = kernel_eqns(lambda x, w: run(x, w, skip), x, bank)
        dots = [e for e in eqns if e.primitive.name == "dot_general"]
        assert len(dots) == 8 + int(not skip)
        for dot in dots[:8]:
            assert all(v.aval.dtype == j.int8 for v in dot.invars)
            assert dot.invars[0].aval.shape[1] == 64 and dot.outvars[0].aval.dtype == j.int32
        sums = [e for e in eqns if e.primitive.name == "reduce_sum"]
        if skip:
            assert not sums
        else:
            assert sums[-1].outvars[0].aval.dtype == j.int32
            assert dots[-1].params["precision"] == (jax.lax.Precision.HIGHEST,)*2
    monkeypatch.setattr(moe, "_decode_stream", lambda *args, **kw: kw)
    opts = run(x, bank)
    assert opts["integer"] and opts["q4_extra_bytes"] == 0


def gaussian_g128(rng, layers, n, k):
    w = rng.normal(0, .45/k**.5, (layers, n, k//128, 128)).astype(np.float32)
    bias = w.min(-1).astype(np.float16)
    scale = ((w.max(-1)-bias)/15).astype(np.float16)
    q = np.rint((w-bias[..., None])/scale[..., None]).clip(0, 15).astype(np.uint32)
    words = np.bitwise_or.reduce(q.reshape(layers, n, -1, 8) << (4*np.arange(8, dtype=np.uint32)), -1)
    ref = q.astype(np.float32)*scale[..., None] + bias[..., None]
    return (words, scale, bias), ref.reshape(layers, n, k)


def test_storage():
    for group, expected in [(64, [144, 288, 576]), (128, [136, 272, 544])]:
        assert [moe.q4_packed_panel_rows(k, group) for k in (1024, 2048, 4096)] == expected
    for spec in (dec.LLAMA3_8B, dec.QWEN3_8B, dec.QWEN3_30B_A3B):
        old = spec.storage(64, 1024, kv_dtype="int8")
        new = spec.storage(64, 1024, kv_dtype="int8", group_size=128)
        assert old["kv_bytes_total"] == new["kv_bytes_total"]
        if spec.experts:
            # F=768 rounds 12 G64 metadata rows up to 16, versus eight for G128.
            assert new["expert_panel_bytes"] == 4*(272*1536 + 104*2048)
            assert old["expert_panel_bytes"] == 4*(288*1536 + 112*2048)
        fixed = 4*sum(spec.norm_widths) + 2*spec.experts*spec.d_model
        assert (new["fixed_bytes_per_layer"]-fixed)*18 == (old["fixed_bytes_per_layer"]-fixed)*17
        assert new["weight_bytes"] == spec.layers*(
            new["fixed_bytes_per_layer"] + spec.experts*new["expert_panel_bytes"])


@pytest.mark.parametrize("b", BATCHES)
def test_gaussian_g128(b):
    rng = np.random.default_rng(42)
    raw, w = gaussian_g128(rng, 1, 256, 2048)
    packed = moe.pack_moe_weights_tpu(raw, arch="v6e", tile_k=1024, tile_n=256, group_size=128)
    legacy = packed.gu_panels
    split = moe.pack_q4_split_pairs(legacy, 1024, group_size=128)
    assert split.shape == (1, 1, 2, 136, 256)
    np.testing.assert_array_equal(split[..., 128:, :], legacy[..., 128:, :])
    with pytest.raises(ValueError):
        moe.pack_q4_split_pairs(legacy, 1024)
    x = j.asarray(rng.normal(size=(b, 2048)), j.float32)
    ref = np.asarray(x) @ w[0].T
    if b == 4:
        out = moe.ragged_gmm_moe(x, jax.tree.map(j.asarray, packed), j.zeros((b, 1), j.int32),
                                  j.ones((b, 1)), interpret=True)
        check(out, ref, .005)
    for mode in (WIDE, BYTE, I8, CENTER):
        out = moe.q4_fused_decode(x, (j.asarray(split),), 0, mode=mode, q4_layout="byte_pair",
                                   group_size=128, interpret=True)
        measure(f"G128 B={b} {mode}", out, ref, .003 if mode == BYTE else .013, .99991)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("block", (None, 128))
def test_native_attention(fmt, block):
    q, _, codes, scales = attention_data(fmt, 384, block)

    @jax.jit
    def run(q, bank, pos, scales):
        return dec.decode_attention(q, bank, pos, scales, layer_idx=j.int32(1), backend=NATIVE,
                                    tile_kv=128, block_size=block, interpret=True)

    for pos in (-1, 0, 127, 255, 264, 383):
        poison = 127 if fmt in ("int8", "uint8") else j.nan
        dirty = codes.at[..., pos+1:, :].set(poison)
        out = run(q, j.stack((j.zeros_like(codes), dirty)), j.int32(pos), scales)
        ref = dec.decode_attention(q, codes, pos, scales, backend="xla_dequant_ref", block_size=block)
        if pos < 0:
            np.testing.assert_array_equal(out, ref)
            np.testing.assert_array_equal(out, 0.)
        else:
            limit = {"int8": .012, "e5m2": .035}.get(fmt, .02)
            measure(f"KV {fmt} block={block} pos={pos}", out, ref, limit, .999)
    full = dec.decode_attention(q, codes, 383, scales, backend=NATIVE, tile_kv=128,
                                block_size=block, interpret=True)
    np.testing.assert_allclose(full, out, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("blocks", (1, 4))
def test_native_export(fmt, blocks):
    def run(q, bank, scales, idx, pos):
        return dec.decode_attention(q, bank, pos if blocks > 1 else 4095, scales, layer_idx=idx,
                                    tile_kv=1024, backend=NATIVE)

    args = (shape((64, 8, 4, 128), j.float32), shape((4, 2, 64, 8, 4096, 128), dec.resolve_kv_dtype(fmt)),
            shape((2, 64, 8, blocks, 1), j.float32), shape((), j.int32), shape((), j.int32))
    module = lower_to_tpu_mlir(run, *args)
    assert module.count("@tpu_custom_call") == 1 and "stablehlo.dynamic_slice" not in module
    eqns = kernel_eqns(run, *args)
    dots = [e for e in eqns if e.primitive.name == "dot_general"]
    dtype = j.float8_e4m3fn if fmt == "uint8" else dec.resolve_kv_dtype(fmt)
    assert dots and all(v.aval.dtype == dtype for dot in dots for v in dot.invars)
    assert any("dma_start" in e.primitive.name for e in eqns)


@pytest.mark.parametrize("fmt", FORMATS)
def test_native_gaussian_g64(fmt):
    # A projected G64 query against a shared Gaussian prefix, with the
    # current K/V token written by each batch row.
    rng = np.random.default_rng(77)
    raw = gaussian_bank(rng, 1, 768, 512, 256, 512)
    bank = j.asarray(moe.pack_q4_split_pairs(raw, 512))
    x = j.asarray(rng.normal(size=(64, 512)), j.float32)
    qkv = moe.q4_fused_decode(x, (bank,), 0, mode=BYTE, q4_layout="byte_pair", tile_k=512, interpret=True)
    spec = dec.DecodeSpec(1, 512, 4, 1, 128, 256, 5e5, 1e-5, False)
    q, pair = dec.rope_token(qkv, 255, spec, (None, None))
    prefix = j.asarray(rng.normal(0, .45, (2, 1, 1, 256, 128)), j.float32)
    kv = j.broadcast_to(prefix, (2, 64, 1, 256, 128)).at[..., -1, :].set(pair)
    codes, scales = jax.vmap(lambda a: flash.quantize_kv(a, dtype=fmt))(kv)
    ref = dec.decode_attention(q, codes, 255, scales, backend="xla_dequant_ref")
    out = dec.decode_attention(q, codes, 255, scales, backend=NATIVE, tile_kv=128, interpret=True)
    for b in BATCHES:
        limit = {"int8": .01, "e5m2": .065}.get(fmt, .035)
        measure(f"KV G64 B={b} {fmt}", out[:b], ref[:b], limit, .998)


def stack(experts, layers=1):
    rng = np.random.default_rng(89)
    spec = dec.DecodeSpec(layers, 512, 4, 2, 128, 256, 1e6, 1e-6, bool(experts), experts, 2 if experts else 0)
    norms = tuple(j.asarray(rng.uniform(.8, 1.2, (layers, n)), j.float32) for n in spec.norm_widths)
    banks = tuple(j.asarray(moe.pack_q4_split_pairs(gaussian_bank(rng, layers, n, k, 256, 256), 256))
                  for n, k in spec.projections)
    router = expert = None
    if experts:
        router = j.asarray(rng.normal(size=(layers, experts, 512)), j.bfloat16)
        expert = expert_weights(experts, 512, 256, layers=layers)
    x = j.asarray(rng.normal(size=(4, 512)), j.bfloat16 if layers == 1 else j.float32)
    cache = j.asarray(rng.normal(size=(layers, 2, 4, 2, 32, 128)), j.bfloat16)
    return spec, x, dec.DecodeWeights(norms, banks, router, expert), cache


@pytest.fixture(scope="module", params=(0, 4))
def sequential(request):
    spec, x, weights, cache = stack(request.param)
    opts = dict(interpret=True, fuse_post_qkv="inplace", fuse_qkv_norm=True,
                vmem_resident=bool(spec.experts), fuse_o_residual_norm=True)
    step = jax.jit(dec.make_decode(spec, BYTE, **opts))
    cur, kv = x, cache
    history, caches = [], []
    for t in range(16):
        cur, kv = step(cur, weights, j.int32(9+t), None, kv)
        history.append(cur)
        caches.append(kv)
    return spec, opts, (x, weights, j.int32(9), None, cache), j.stack(history), caches


@pytest.mark.parametrize("steps", (1, 4, 8, 16))
@pytest.mark.parametrize("history", (False, True))
def test_burst(sequential, steps, history):
    spec, opts, args, expected, caches = sequential
    fn = dec.make_decode_burst(spec, BYTE, burst_steps=steps, return_history=history, **opts)
    out, cache = jax.jit(fn, donate_argnums=(4,))(*args[:4], args[4].copy())
    ref = expected[:steps] if history else expected[steps-1]
    assert out.dtype == j.float32
    np.testing.assert_array_equal(out.argmax(-1), ref.argmax(-1))
    for actual, target in [(out, ref), (cache, caches[steps-1])]:
        np.testing.assert_array_equal(np.asarray(actual).view(np.uint8), np.asarray(target).view(np.uint8))


@pytest.mark.parametrize("spec,mode", [(dec.LLAMA3_8B, I8), (dec.QWEN3_8B, CENTER),
                                       (dec.QWEN3_30B_A3B, I8)])
def test_burst_g128_export(spec, mode):
    layers, d, h = spec.layers, spec.d_model, spec.kv_heads
    norms = tuple(shape((layers, n), j.float32) for n in spec.norm_widths)

    def bank(n, k, tk, count=layers):
        tn = n if count != layers else math.gcd(n, 2048)
        return shape((count, n//tn, k//tk, moe.q4_packed_panel_rows(tk, 128), tn), j.uint32)

    banks = tuple(bank(n, k, 2048) for n, k in spec.projections)
    router = experts = None
    if spec.experts:
        e, f = spec.experts, spec.intermediate
        router = shape((layers, e, d), j.bfloat16)
        experts = moe.PackedTpuMoeWeights(
            "q4_g64", "v6e", f, d, (e, 2*f, d), (e, d, f), bank(2*f, d, d, layers*e),
            bank(d, f, f, layers*e), fused_multitile=True, coarse_panels=True, q4_layout="byte_pair",
            group_size=128)
    fn = dec.make_decode_burst(spec, mode, burst_steps=4, group_size=128, backend=NATIVE,
                               fuse_post_qkv="inplace", fuse_qkv_norm=True, vmem_resident=bool(spec.experts),
                               fuse_o_residual_norm=True, k_chunk=512, expert_chunk=512)
    args = (shape((64, d), j.float32), dec.DecodeWeights(norms, banks, router, experts), shape((), j.int32),
            shape((layers, 2, 64, h, 1, 1), j.float32), shape((layers, 2, 64, h, 1024, 128), j.int8))
    module = lower_to_tpu_mlir(fn, *args, vmem_limit_bytes=48 << 20)
    assert module.count("func.func public @main") == 1
    assert module.count("stablehlo.while") >= 2  # outer burst and inner layer scan
    assert module.count("@tpu_custom_call") == (5 if spec.experts else 4)


@pytest.fixture(scope="module")
def resident_weights():
    return expert_weights(16, 512, 256)


@pytest.mark.parametrize("b", BATCHES)
def test_resident_gaussian(resident_weights, b):
    rng = np.random.default_rng(23)
    x = j.asarray(rng.normal(size=(b, 512)), j.float32)
    ids = j.asarray(rng.integers(16, size=(b, 8)), j.int32)
    probs = j.asarray(rng.uniform(size=(b, 8)), j.float32)
    opts = dict(q4_decode=BYTE, interpret=True, k_chunk=256)
    ref = moe.ragged_gmm_moe(x, resident_weights, ids, probs, **opts)
    out = moe.ragged_gmm_moe(x, resident_weights, ids, probs, **opts, vmem_resident=True, dma_slots=3)
    measure(f"resident G64 B={b}", out, ref, 1e-5, .99999)


@pytest.mark.parametrize("b,slots", [(4, 2), (16, 3), (64, 2)])
def test_resident_poison(resident_weights, b, slots):
    from dataclasses import replace

    # A single corrupt output lane must invalidate the entire selected row,
    # even if its route is weighted zero. Other tokens must remain finite.
    panels = resident_weights.dn_panels.at[1, 0, 0, 32, 0].set(j.uint32(0x7e000000))
    w = replace(resident_weights, dn_panels=panels)
    x = j.ones((b, 512)).at[1, 11].set(j.nan)
    ids = j.zeros((b, 8), j.int32).at[0, 0].set(1).at[2, 0].set(16)
    probs = j.ones((b, 8)).at[0, 0].set(0.)

    @jax.jit
    def run(x, w, ids, probs, index):
        return moe.ragged_gmm_moe(x, w, ids, probs, q4_decode=BYTE, layer_idx=index, compact_routes=True,
                                   interpret=True, vmem_resident=True, dma_slots=slots)

    out = run(x, w, ids, probs, j.int32(0))
    assert np.isnan(out[:3]).all() and np.isfinite(out[3:]).all()
    for idx in (-1, 1):
        assert np.isnan(run(x, w, ids, probs, j.int32(idx))).all()


@pytest.mark.parametrize("mode", (I8, CENTER, BYTE, WIDE))
def test_resident_g128(mode):
    rng = np.random.default_rng(238)
    gu, _ = gaussian_g128(rng, 4, 512, 1024)
    down, _ = gaussian_g128(rng, 4, 1024, 256)
    w = moe.pack_moe_weights_tpu(gu, down, arch="v6e", tile_n=256, tile_k=1024, group_size=128,
                                 q4_layout="byte_pair", fuse_multitile=True)
    w = jax.tree.map(j.asarray, w)
    assert w.group_size == 128 and w.gu_panels.shape[-2] == 136
    x = j.asarray(rng.normal(size=(16, 1024)), j.float32)
    ids = j.asarray(rng.integers(4, size=(16, 4)), j.int32).at[:, 0].set(0)
    probs = j.asarray(rng.uniform(size=(16, 4)), j.float32)
    opts = dict(q4_decode=mode, interpret=True, k_chunk=256)
    ref = moe.ragged_gmm_moe(x, w, ids, probs, **opts)
    out = moe.ragged_gmm_moe(x, w, ids, probs, **opts, vmem_resident=True)
    check(out, ref, 1e-5, .99999)


@pytest.mark.parametrize("b", (4, 64))
def test_resident_graph(b):
    def run(x, w, ids, probs):
        return moe.ragged_gmm_moe(x, w, ids, probs, q4_decode=BYTE, k_chunk=2048,
                                   vmem_resident=True, dma_slots=3)

    args = (shape((b, 2048), j.float32), expert_weights(128, 2048, 768, abstract=True),
            shape((b, 8), j.int32), shape((b, 8), j.float32))
    module = lower_to_tpu_mlir(run, *args, vmem_limit_bytes=32 << 20)
    assert module.count("@tpu_custom_call") == 1
    graph = jax.make_jaxpr(run)(*args).jaxpr
    forbidden = {(64, 8, 2048), (512, 2048), (1408, 2048), (176, 8, 128), (512, 128)}
    assert not any(v.aval.shape in forbidden for body in _bodies(graph) for eq in body.eqns for v in eq.outvars)
    dots = [eq for eq in kernel_eqns(run, *args) if eq.primitive.name == "dot_general"]
    mixes = [eq for eq in dots if eq.invars[0].aval.shape in ((64, 8), (64, 24))]
    if b == 4:
        assert not any(eq.invars[0].aval.shape == (8, 8) and eq.invars[1].aval.shape == (8, 2048)
                       for eq in dots)
    else:
        assert sorted(eq.invars[1].aval.shape for eq in mixes) == [(8, 128), (24, 2048)]
        for eq in mixes:
            assert eq.params["precision"] == (jax.lax.Precision.DEFAULT,)*2
            assert all(v.aval.dtype == j.bfloat16 for v in eq.invars)
            assert eq.outvars[0].aval.dtype == j.float32


def test_resident_cancellation():
    # Regression for P1 review finding: 2-term BF16 split flipped sign on opposing
    # expert outputs at B=9 with probs [0.3000001, 0.6999999]. Exact 3-term K=24
    # BF16 split covers all 24 FP32 significand bits.
    p = j.asarray([0.3000001, 0.6999999], j.float32)
    vals = j.asarray([[1792.0], [-768.0]], j.bfloat16)
    expected = (p[0] * vals[0].astype(j.float32) + p[1] * vals[1].astype(j.float32))
    high = p.astype(j.bfloat16)
    rem1 = p - high.astype(j.float32)
    mid = rem1.astype(j.bfloat16)
    low = (rem1 - mid.astype(j.float32)).astype(j.bfloat16)
    actual = jax.lax.dot_general(
        j.concatenate((high, mid, low)).reshape(1, 6),
        j.concatenate((vals, vals, vals), axis=0),
        (((1,), (0,)), ((), ())),
        precision=jax.lax.Precision.DEFAULT,
        preferred_element_type=j.float32,
    )[0]
    expected_f64 = float(np.float32(0.3000001)) * 1792.0 + float(np.float32(0.6999999)) * -768.0
    np.testing.assert_allclose(actual, [expected_f64], rtol=1e-6, atol=1e-6)
    # Also agrees with FP32 mul-add sign (whereas K=16 flipped negative!).
    assert float(actual[0]) > 0 and float(expected[0]) > 0


def test_native_vmem_overflow():
    from selkie.backends.tpu_pallas.kernels.flash_attn_fp8_kv import flash_attn_fp8_kv_decode
    q = shape((1, 2, 4, 256), j.float32)
    k = shape((1, 2, 262144, 256), j.int8)
    ks = shape((1, 2, 2048, 1), j.float32)
    with pytest.raises(ValueError, match="VMEM budget"):
        jax.eval_shape(lambda q, k, ks: flash_attn_fp8_kv_decode(
            q, k, k, j.int32(10), k_scale=ks, v_scale=ks, block_size=128,
            tile_kv=512, backend=NATIVE), q, k, ks)


def test_storage_tiled_g128_and_burst_guards():
    whole = dec.LLAMA3_8B.storage(1, 1024, kv_dtype="int8", group_size=128)["weight_bytes"]
    tiled = dec.LLAMA3_8B.storage(1, 1024, kv_dtype="int8", group_size=128, tile_k=512)["weight_bytes"]
    assert tiled > whole
    # At tile_k=1024, G128 metadata rows divide evenly into 8-row alignment.
    assert dec.LLAMA3_8B.storage(1, 1024, kv_dtype="int8", group_size=128, tile_k=1024)["weight_bytes"] == whole
    with pytest.raises(ValueError, match="trace"):
        dec.make_decode_burst(dec.LLAMA3_8B, BYTE, burst_steps=1, return_history=True, trace=True)
    spec, x, weights, cache = stack(0)
    short_cache = cache[..., :2, :]
    fn = dec.make_decode_burst(spec, BYTE, burst_steps=4, interpret=True)
    with pytest.raises(ValueError, match="shorter than burst_steps"):
        fn(x, weights, j.int32(0), None, short_cache)


def test_three_layer_moe():
    spec, x, weights, cache = stack(4, 3)

    def run(resident):
        fn = dec.make_decode(spec, BYTE, interpret=True, trace=True, fuse_post_qkv="inplace",
                             fuse_o_residual_norm=resident, vmem_resident=resident, compact_routes=True)
        return jax.jit(fn)(x, weights, j.int32(7), None, cache)

    (ref, ids), kv = run(False)
    (out, routes), updated = run(True)
    np.testing.assert_array_equal(routes, ids)
    np.testing.assert_array_equal(updated, kv)
    check(out, ref, 1e-5, .99999)


def test_no_torch():
    assert "torch" not in sys.modules and "mlx" not in sys.modules
