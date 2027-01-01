"""Pass 14 split attention, composite decode and parallel expert reductions."""
import math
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
from selkie.tests.test_tpu_v6e_pass10 import FACT
from selkie.tests.test_tpu_v6e_pass12 import BATCHES, WIDE, expert_weights, kernel_eqns
from selkie.tests.test_tpu_v6e_pass13 import BYTE, CENTER, FORMATS, gaussian_g128, measure, stack


SPLIT = "v6e_split_kv_decode"
SPECS = (dec.LLAMA3_8B, dec.QWEN3_8B, dec.QWEN3_30B_A3B)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("block", (None, 128))
@pytest.mark.parametrize("b", BATCHES)
def test_split_prefix(fmt, block, b):
    rng = np.random.default_rng(14)
    q = j.asarray(rng.normal(size=(b, 1, 4, 128)), j.float32)
    kv = j.asarray(rng.normal(size=(2, b, 1, 512, 128)), j.float32)
    kv = kv.at[1, :, :, 128:256].multiply(3.)
    codes, scales = jax.vmap(lambda a: flash.quantize_kv(a, dtype=fmt, block_size=block))(kv)

    @jax.jit
    def reference(q, codes, scales, pos):
        return dec.decode_attention(q, codes, pos, scales, backend="xla_dequant_ref", block_size=block)

    def run(q, bank, scales, pos, splits):
        return dec.decode_attention(q, bank, pos, scales, layer_idx=j.int32(1), backend=SPLIT,
                                    tile_kv=128, num_splits=splits, block_size=block, interpret=True)

    decode = jax.jit(run, static_argnums=4)
    poison = 127 if fmt in ("uint8", "int8") else j.nan
    for pos in (-1, 0, 127, 255, 264, 383):
        dirty = j.where(j.arange(512)[:, None] <= pos, codes, j.asarray(poison, codes.dtype))
        bank = j.stack((j.zeros_like(codes), dirty))
        ref = reference(q, codes, scales, j.int32(pos))
        for splits in (1, 2, 4, 8):
            out = decode(q, bank, scales, j.int32(pos), splits)
            assert np.isfinite(out).all()
            if pos == -1:
                np.testing.assert_array_equal(out, 0.)
            else:
                measure(f"split {fmt} B={b} block={block} pos={pos} n={splits}", out, ref, .01, .9999)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("length,b,h", [(1024, 1, 4), (4096, 1, 4), (1024, 16, 1), (4096, 64, 1)])
def test_split_complete(fmt, length, b, h):
    rng = np.random.default_rng(79)
    q = j.asarray(rng.normal(size=(b, h, 8, 128)), j.float32)
    kv = j.asarray(rng.standard_normal((2, b, h, length, 128), dtype=np.float32))
    for block in (None, 128):
        codes, scales = jax.vmap(lambda a: flash.quantize_kv(a, dtype=fmt, block_size=block))(kv)
        args = q, codes, length-1, scales
        ref = dec.decode_attention(*args, backend="xla_dequant_ref")
        out = dec.decode_attention(*args, backend=SPLIT, interpret=True, num_splits=3)
        measure(f"full {fmt} B={b} S={length} block={block}", out, ref, .01, .9999)


def check_grid(fn, args, grid):
    call, = (e for e in jax.make_jaxpr(fn)(*args).jaxpr.eqns if e.primitive.name == "pallas_call")
    assert call.params["grid_mapping"].grid == grid
    assert call.params["compiler_params"].dimension_semantics == ("parallel",)*len(grid)


@pytest.mark.parametrize("spec", SPECS)
@pytest.mark.parametrize("length", (1024, 4096))
@pytest.mark.parametrize("b,splits", [(1, None), (64, None), (64, 4)])
def test_split_export(spec, length, b, splits):
    h = spec.kv_heads
    args = (shape((b, h, spec.n_heads//h, 128), j.float32),
            shape((spec.layers, 2, b, h, length, 128), j.float8_e5m2),
            shape((2, b, h, 1, 1), j.float32), shape((), j.int32), shape((), j.int32))

    def run(q, bank, scales, layer, pos):
        return dec.decode_attention(q, bank, pos, scales, backend=SPLIT, layer_idx=layer, num_splits=splits)

    n = splits or (min(length//512, 32//h) if b == 1 else 1)
    check_grid(run, args, (b*h, n))
    module = lower_to_tpu_mlir(run, *args)
    assert module.count("@tpu_custom_call") == 1 and "stablehlo.dynamic_slice" not in module
    assert audit_mosaic_jaxpr(run, *args)["vmem_bytes"] == 274432 + (16384 if n > 1 else 0)
    eqns = kernel_eqns(run, *args)
    dots = [e for e in eqns if e.primitive.name == "dot_general"]
    assert dots and all(v.aval.dtype == j.bfloat16 for e in dots for v in e.invars)
    assert all(e.outvars[0].aval.dtype == j.float32 for e in dots)
    assert sum("dma_start" in e.primitive.name for e in eqns) == (2 if length//512 <= n else 4)
    assert ("stablehlo.exponential" in module) == (n > 1)


def test_config_and_guards():
    for b in BATCHES:
        cfg = dec.recommended_decode_config(b)
        assert cfg == (BYTE if b <= 16 else WIDE, "xla_folded_pmask", 128, "e5m2", 512, None)
        for opts in [dict(parity_ok=False), dict(group_size=32)]:
            assert dec.recommended_decode_config(b, **opts) == (BYTE, "xla_folded_pmask", 64, "e5m2", 512, None)
    assert dec.recommended_decode_config(64, layout="bf16_pair", parity_ok=False).mode == FACT
    with pytest.raises(ValueError, match="one-byte"):
        dec.recommended_decode_config(4, kv_dtype="bf16")
    for bad in (True, False, 0, -1, 1., "2"):
        with pytest.raises(ValueError, match="num_splits"):
            dec.make_decode_burst(dec.LLAMA3_8B, BYTE, num_splits=bad)
        with pytest.raises(ValueError, match="num_splits"):
            dec.decode_attention(None, None, 0, backend="xla", num_splits=bad)
        with pytest.raises(ValueError, match="num_splits"):
            flash.flash_attn_fp8_kv_decode(None, None, None, 0, num_splits=bad)
    q = shape((1, 2, 4, 256), j.float32)
    k = shape((1, 2, 262144, 256), j.int8)
    ks = shape((1, 2, 2048, 1), j.float32)
    with pytest.raises(ValueError, match="VMEM budget"):
        jax.eval_shape(lambda q, k, s: flash.flash_attn_fp8_kv_decode(
            q, k, k, 0, k_scale=s, v_scale=s, backend=SPLIT), q, k, ks)


@pytest.mark.parametrize("b", (1, 64))
def test_composite_g128(b):
    rng = np.random.default_rng(14)
    spec = dec.DecodeSpec(2, 512, 4, 2, 128, 256, 1e6, 1e-6, True)
    cfg = dec.recommended_decode_config(b)

    def panel(n, k):
        raw, _ = gaussian_g128(rng, spec.layers, n, k)
        w = moe.pack_moe_weights_tpu(raw, arch="v6e", tile_n=256, tile_k=256, group_size=128)
        return j.asarray(moe.pack_q4_split_pairs(w.gu_panels, 256, group_size=128))

    norms = tuple(j.ones((spec.layers, n)) for n in spec.norm_widths)
    weights = dec.DecodeWeights(norms, tuple(panel(n, k) for n, k in spec.projections))
    x = j.asarray(rng.normal(size=(b, 512)), j.float32)
    kv = j.asarray(rng.normal(size=(2, 2, b, 2, 256, 128)), j.float32)
    cache, scales = jax.vmap(jax.vmap(lambda a: flash.quantize_kv(a, dtype=cfg.kv_dtype)))(kv)

    def run(backend):
        fn = dec.make_decode_burst(spec, cfg.mode, burst_steps=4, backend=backend, group_size=cfg.group_size,
                                   num_splits=2, tile_kv=128, interpret=True, fuse_post_qkv="inplace")
        return jax.jit(fn)(x, weights, j.int32(252), scales, cache)[0]

    measure(f"composite B={b}", run(cfg.backend), run("xla_dequant_ref"), .01, .9999)


@pytest.fixture(scope="module", params=(64, 128))
def banks(request):
    if request.param == 64:
        return expert_weights(8, 512, 256, layers=2)
    rng = np.random.default_rng(51)
    gu, _ = gaussian_g128(rng, 16, 512, 512)
    dn, _ = gaussian_g128(rng, 16, 512, 256)
    w = moe.pack_moe_weights_tpu(gu, dn, tile_k=512, tile_n=256, group_size=128, arch="v6e",
                                 fuse_multitile=True, q4_layout="byte_pair")
    return jax.tree.map(j.asarray, replace(w, gu_shape=(8, 512, 512), dn_shape=(8, 512, 256)))


@pytest.mark.parametrize("b,slots", [(1, 2), (4, 3), (16, 2), (64, 3)])
def test_two_stage_gaussian(banks, b, slots):
    rng = np.random.default_rng(89)
    x = j.asarray(rng.normal(size=(b, 512)), j.float32)
    ids = j.asarray(rng.integers(8, size=(b, 8)), j.int32).at[:, :2].set(1)
    p = j.asarray(rng.uniform(size=ids.shape), j.float32)
    opts = dict(q4_decode=BYTE, interpret=True, k_chunk=256)
    # Use only layer one as an independent check on the dynamic bank offset.
    w = jax.tree.map(lambda a: a[8:], banks)
    ref = moe.ragged_gmm_moe(x, w, ids, p, **opts)
    out = moe.ragged_gmm_moe(x, banks, ids, p, **opts, layer_idx=j.int32(1),
                              two_stage_moe=True, dma_slots=slots)
    measure(f"two-stage G{banks.group_size} B={b}", out, ref, 1e-5, .99999)


@pytest.mark.parametrize("mode", (FACT, CENTER, WIDE))
def test_two_stage_modes(mode):
    w = expert_weights(4, 512, 256, layout="bf16_pair" if mode == FACT else "byte_pair")
    rng = np.random.default_rng(39)
    x = j.asarray(rng.normal(size=(16, 512)), j.float32)
    ids = j.asarray(rng.integers(4, size=(16, 4)), j.int32)
    p = j.asarray(rng.uniform(size=ids.shape), j.float32)
    args = x, w, ids, p
    opts = dict(q4_decode=mode, interpret=True)
    ref = moe.ragged_gmm_moe(*args, **opts)
    out = moe.ragged_gmm_moe(*args, **opts, two_stage_moe=True, moe_workers=3)
    measure(mode, out, ref, 1e-5, .99999)


def test_two_stage_poison(banks):
    # Corrupt a single down lane of expert 1, selected only with zero
    # probability or cancelling duplicates. Exercise idle workers as well.
    dn = banks.dn_panels.at[1, 0, 0, 32, 0].set(j.uint32(0x7e000000))
    w = replace(banks, dn_panels=dn)
    x = j.ones((16, 512)).at[2, 0].set(j.nan).at[3, 1].set(j.inf)
    ids = j.zeros((16, 4), j.int32).at[0, 0].set(1).at[1, :2].set(1)
    ids = ids.at[4, 0].set(-1).at[5, 1].set(8)
    p = j.ones(ids.shape).at[0, 0].set(0.).at[1, 0].set(-1.)

    @jax.jit
    def run(x, w, ids, p, layer):
        return moe.ragged_gmm_moe(x, w, ids, p, layer_idx=layer, q4_decode=BYTE, interpret=True,
                                   two_stage_moe=True, dma_slots=3)

    out = run(x, w, ids, p, j.int32(0))
    assert np.isnan(out[:6]).all() and np.isfinite(out[6:]).all()
    for layer in (-1, 2):
        assert np.isnan(run(x, w, ids, p, j.int32(layer))).all()


def test_two_stage_cancellation():
    # Constant affine panels produce gate=16, up=1, hidden=16 and exactly
    # +1792 and -768 in every lane. Compare with individually rounded FP32 products.
    def meta(value):
        return np.array([0., value], np.float16).view(np.uint32)[0]

    w = expert_weights(2, 512, 256)
    gu = j.zeros_like(w.gu_panels).at[..., 64:, :256].set(meta(16/512))
    gu = gu.at[..., 64:, 256:].set(meta(1/512))
    dn = j.zeros_like(w.dn_panels)
    for i, value in enumerate((1792, -768)):
        dn = dn.at[i, 0, 0, 32:, :].set(meta(value/4096))
    w = replace(w, gu_panels=gu, dn_panels=dn)
    ids = j.tile(j.arange(2), (9, 1))
    p = j.tile(j.array([.3000001, .6999999], j.float32), (9, 1))
    out = moe.ragged_gmm_moe(j.ones((9, 512)), w, ids, p, interpret=True, q4_decode=BYTE, two_stage_moe=True)
    ref = np.sum(np.asarray(p[0])*np.array([1792, -768], np.float32))
    assert ref > 0
    np.testing.assert_allclose(out, ref, rtol=1e-6, atol=0)


def test_two_stage_stack():
    spec, x, weights, cache = stack(4, 3)

    def run(enabled):
        fn = dec.make_decode(spec, BYTE, interpret=True, trace=True, fuse_post_qkv="inplace",
                             fuse_o_residual_norm=True, two_stage_moe=enabled, compact_routes=True)
        return jax.jit(fn)(x, weights, j.int32(7), None, cache)

    (ref, ids), kv = run(False)
    (out, routes), updated = run(True)
    np.testing.assert_array_equal(routes, ids)
    np.testing.assert_array_equal(updated, kv)
    measure("three layers", out, ref, 1e-5, .99999)


def test_two_stage_guards():
    w = expert_weights(4, 512, 256, abstract=True)
    for invalid in (None, replace(w, coarse_panels=False), replace(w, q4_layout="legacy")):
        with pytest.raises(ValueError, match="two_stage_moe"):
            moe.ragged_gmm_moe(None, invalid, None, None, two_stage_moe=True)
    with pytest.raises(ValueError, match="two_stage_moe"):
        dec.make_decode(dec.QWEN3_30B_A3B, BYTE, two_stage_moe=True, vmem_resident=True)
    with pytest.raises(ValueError, match="two_stage_moe"):
        dec.make_decode(dec.LLAMA3_8B, BYTE, two_stage_moe=True)
    for bad in (True, 0, -1, 1.5):
        with pytest.raises(ValueError, match="moe_workers"):
            moe.ragged_gmm_moe(shape((4, 512), j.float32), w, None, None, two_stage_moe=True, moe_workers=bad)


def abstract_weights(spec, group):
    layers, d = spec.layers, spec.d_model
    norms = tuple(shape((layers, n), j.float32) for n in spec.norm_widths)

    def bank(n, k, tk, count=layers):
        tn = math.gcd(n, 2048) if count == layers else n
        return shape((count, n//tn, k//tk, moe.q4_packed_panel_rows(tk, group), tn), j.uint32)

    banks = tuple(bank(n, k, 2048) for n, k in spec.projections)
    router = experts = None
    if spec.experts:
        e, f = spec.experts, spec.intermediate
        router = shape((layers, e, d), j.bfloat16)
        experts = moe.PackedTpuMoeWeights(
            "q4_g64", "v6e", f, d, (e, 2*f, d), (e, d, f), bank(2*f, d, d, layers*e),
            bank(d, f, f, layers*e), fused_multitile=True, coarse_panels=True, q4_layout="byte_pair",
            group_size=group)
    return dec.DecodeWeights(norms, banks, router, experts)


@pytest.mark.parametrize("group", (64, 128))
@pytest.mark.parametrize("slots", (2, 3))
def test_two_stage_export(group, slots):
    spec = dec.QWEN3_30B_A3B
    w = abstract_weights(spec, group).experts
    args = (shape((64, 2048), j.float32), w, shape((64, 8), j.int32),
            shape((64, 8), j.float32), shape((), j.int32))

    def run(x, weights, ids, p, layer):
        return moe.ragged_gmm_moe(x, weights, ids, p, layer_idx=layer, q4_decode=WIDE,
                                   k_chunk=512, two_stage_moe=True, dma_slots=slots)

    check_grid(run, args, (4,))
    module = lower_to_tpu_mlir(run, *args, vmem_limit_bytes=32 << 20)
    assert module.count("@tpu_custom_call") == 1 and "stablehlo.dynamic_slice" not in module
    assert "stablehlo.dot_general" not in module and "stablehlo.copy" not in module
    report = audit_mosaic_jaxpr(run, *args, vmem_limit_bytes=32 << 20)
    panel = spec.storage(64, 1024, group_size=group)["expert_panel_bytes"]
    assert report["vmem_bytes"] == slots*(panel + 2*8*2048*2) < 32 << 20
    eqns = kernel_eqns(run, *args)
    starts = [e for e in eqns if "dma_start" in e.primitive.name]
    # GU/down panel ring plus one chunk load and one staged store site.
    assert len(starts) == 2*slots + 2
    assert {e.invars[0].aval.shape for e in starts} == {
        w.gu_panels.shape, w.dn_panels.shape, (176, 8, 2048), (slots, 8, 2048)}
    dots = [e for e in eqns if e.primitive.name == "dot_general"]
    assert [e.invars[0].aval.shape for e in dots] == [(8, 512)]*5 + [(8, 256)]


@pytest.mark.parametrize("spec", SPECS)
@pytest.mark.parametrize("length", (1024, 4096))
def test_stack_export(spec, length):
    b = 64
    args = (shape((b, spec.d_model), j.float32), abstract_weights(spec, 128), shape((), j.int32),
            shape((spec.layers, 2, b, spec.kv_heads, 1, 1), j.float32),
            shape((spec.layers, 2, b, spec.kv_heads, length, 128), j.float8_e5m2))
    fn = dec.make_decode_burst(spec, WIDE, burst_steps=16, backend=SPLIT, group_size=128,
                               fuse_post_qkv="inplace", fuse_qkv_norm=True, fuse_o_residual_norm=True,
                               two_stage_moe=bool(spec.experts), k_chunk=512, expert_chunk=512)
    module = lower_to_tpu_mlir(fn, *args, vmem_limit_bytes=48 << 20)
    assert module.count("@tpu_custom_call") == (5 if spec.experts else 4)
    assert module.count("stablehlo.while") >= 2
    for line in module.splitlines():
        if "stablehlo.dynamic_slice" in line:
            assert "ui32>" not in line and "f8E5M2>" not in line


def test_no_torch_or_mlx():
    assert "torch" not in sys.modules and "mlx" not in sys.modules
