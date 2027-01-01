"""Pass 17 per-bank Q4 tiles, batched cache updates and folded prefix attention."""
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
j = jax.numpy
shape = jax.ShapeDtypeStruct

from selkie.backends.tpu_pallas import q4_decode as dec
from selkie.backends.tpu_pallas.kernels import flash_attn_fp8_kv as flash
from selkie.backends.tpu_pallas.kernels import ragged_gmm_moe as moe
from selkie.backends.tpu_pallas.kernels.post_qkv_rope import post_qkv_rope_kv_write
from selkie.backends.tpu_pallas.kernels.primitives import audit_mosaic_jaxpr, lower_to_tpu_mlir
from selkie.tests.test_tpu_v6e_pass12 import WIDE
from selkie.tests.test_tpu_v6e_pass13 import gaussian_g128, measure
from selkie.tests.test_tpu_v6e_pass14 import SPECS, abstract_weights


def test_recommended_tile_k():
    assert dec.recommended_tile_k(4096) == 4096
    assert dec.recommended_tile_k(14336) == 2048
    assert dec.recommended_tile_k(12288) == 4096
    assert dec.recommended_tile_k(4096, arch="v5e") == 2048
    budget = 2 * 4 * moe.q4_packed_panel_rows(2048, 128) * 1024 * 4
    assert dec.recommended_tile_k(4096, vmem_limit_bytes=budget) == 2048
    assert dec.recommended_tile_k(4096, vmem_limit_bytes=budget-1) == 1024
    assert dec.recommended_tile_k(768, group_size=256) == 256
    for k in (0, -256, 128, 4096., True):
        with pytest.raises(ValueError):
            dec.recommended_tile_k(k)
    for opts in (dict(arch="v4"), dict(group_size=32), dict(dma_slots=7), dict(dma_slots=4.),
                 dict(tile_n=0), dict(tile_n=129), dict(tile_n=128.), dict(vmem_limit_bytes=0),
                 dict(vmem_limit_bytes=1), dict(vmem_limit_bytes=1e9)):
        with pytest.raises(ValueError):
            dec.recommended_tile_k(4096, **opts)


def test_recommended_fuse_post_qkv():
    assert dec.recommended_fuse_post_qkv() == "split"


def tiled_weights(spec):
    def bank(n, k):
        tk = dec.recommended_tile_k(k)
        return shape((spec.layers, n//1024, k//tk, moe.q4_packed_panel_rows(tk, 128), 1024), j.uint32)

    banks = tuple(bank(n, k) for n, k in spec.projections)
    return abstract_weights(spec, 128)._replace(projections=banks)


@pytest.mark.parametrize("spec,down", [(dec.LLAMA3_8B, 2048), (dec.QWEN3_8B, 4096)])
def test_heterogeneous_tile_k_export(spec, down):
    def run(x, banks, norm, layer):
        return moe.q4_fused_decode(x, banks, layer, tile_k=(4096, 4096, down), residual=x, norm=norm,
                                   mode=WIDE, q4_layout="byte_pair", group_size=128, dma_slots=4, k_chunk=512)

    args = (shape((64, spec.d_model), j.float32), tiled_weights(spec).projections[1:],
            shape((spec.d_model,), j.float32), shape((), j.int32))
    module = lower_to_tpu_mlir(run, *args, vmem_limit_bytes=48 << 20)
    assert module.count("@tpu_custom_call") == 1 and "q4_stream_3" in module
    assert audit_mosaic_jaxpr(run, *args, vmem_limit_bytes=48 << 20)["vmem_bytes"] < 48 << 20


def test_heterogeneous_tile_k_guards():
    x = shape((1, 512), j.float32)
    gu = shape((1, 6, 1, moe.q4_packed_panel_rows(512, 128), 128), j.uint32)
    down = shape((1, 4, 1, moe.q4_packed_panel_rows(256, 128), 128), j.uint32)
    for tiles in ((512,), [512, 256], (512, True), (512, 0), (512, 128)):
        with pytest.raises(ValueError, match="panel layout"):
            moe.q4_fused_decode(x, (gu, down), 0, tile_k=tiles, group_size=128)
    # Gate/up produces 384 features, which cannot be covered by 256-wide down tiles.
    with pytest.raises(ValueError, match="bank tiles"):
        moe.q4_fused_decode(x, (gu, down), 0, tile_k=(512, 256), group_size=128)


def test_heterogeneous_tile_k_parity():
    rng = np.random.default_rng(17)
    spec = dec.DecodeSpec(1, 512, 4, 2, 128, 256, 1e6, 1e-6, False)

    def panel(n, k):
        raw, _ = gaussian_g128(rng, 1, n, k)
        w = moe.pack_moe_weights_tpu(raw, arch="v6e", tile_n=256, tile_k=k, group_size=128)
        return j.asarray(moe.pack_q4_split_pairs(w.gu_panels, k, group_size=128))

    weights = dec.DecodeWeights(tuple(j.ones((1, n)) for n in spec.norm_widths),
                                tuple(panel(n, k) for n, k in spec.projections))
    x = j.asarray(rng.normal(size=(2, 512)), j.float32)
    cache = j.zeros((1, 2, 2, 2, 8, 128), j.bfloat16)

    def run(fusion):
        fn = dec.make_decode(spec, WIDE, interpret=True, fusion=fusion, group_size=128)
        return jax.jit(fn)(x, weights, j.int32(0), None, cache)[0]

    ref = run(0)
    for fusion in (2, 3):
        measure(f"fusion={fusion}", run(fusion), ref, .001, .99999)


@pytest.mark.parametrize("spec", SPECS)
@pytest.mark.parametrize("length", (1024, 4096))
def test_stack_export_pass17(spec, length):
    b = 64
    args = (shape((b, spec.d_model), j.float32), tiled_weights(spec), shape((), j.int32),
            shape((spec.layers, 2, b, spec.kv_heads, 1, 1), j.float32),
            shape((spec.layers, 2, b, spec.kv_heads, length, 128), j.float8_e5m2))
    fn = dec.make_decode_burst(spec, WIDE, burst_steps=16, backend="xla_folded_pmask_chunked",
                               tile_kv=1024, group_size=128, fuse_post_qkv="inplace", dma_slots=4,
                               fuse_qkv_norm=True, fuse_o_residual_norm=bool(spec.experts),
                               two_stage_moe=bool(spec.experts), k_chunk=512, expert_chunk=512, moe_workers=1)
    module = lower_to_tpu_mlir(fn, *args, vmem_limit_bytes=48 << 20)
    assert module.count("@tpu_custom_call") == (4 if spec.experts else 3)
    assert module.count("stablehlo.while") >= 3


@pytest.mark.parametrize("fmt", ("int8", "uint8", "bf16", "e5m2", "e4m3fn"))
@pytest.mark.parametrize("b", (1, 9, 33))
def test_post_qkv_inplace_pipelined_parity(fmt, b):
    rng = np.random.default_rng(17)
    dtype = dec.resolve_kv_dtype(fmt)
    win = 8 if fmt == "bf16" else 32
    size = j.dtype(dtype).itemsize
    bits = rng.integers(256, size=(2, 2, b, 1, 64, 128*size), dtype=np.uint8)
    cache = j.asarray(bits.view(dtype))
    x = j.asarray(rng.normal(size=(b, 4*128)), j.float32)
    scales = None if fmt == "bf16" else j.full((2, b, 1, 1, 1), .03125)

    def run(x, cache, pos, mode):
        return post_qkv_rope_kv_write(x, pos, n_heads=2, kv_heads=1, cache=cache, layer_idx=1,
                                      scales=scales, fuse_kv_write=mode, interpret=True)

    apply = jax.jit(run, static_argnums=3)
    for pos in (0, win-1, win, 63):
        expected_q, expected = apply(x, cache, j.int32(pos), "split")
        q, actual = apply(x, cache, j.int32(pos), "inplace")
        np.testing.assert_array_equal(q, expected_q)
        np.testing.assert_array_equal(np.asarray(actual).view(np.uint8), np.asarray(expected).view(np.uint8))


@pytest.mark.parametrize("fmt", ("int8", "uint8", "e5m2"))
@pytest.mark.parametrize("tile", (512, 1024))
@pytest.mark.parametrize("block", (None, 2048))
def test_chunked_folded_pmask_parity(fmt, tile, block):
    rng = np.random.default_rng(17)
    length = 4096
    q = j.asarray(rng.normal(size=(1, 1, 4, 128)), j.float32)
    kv = j.asarray(rng.standard_normal((2, 1, 1, length, 128), dtype=np.float32))
    kv = kv.at[1, :, :, 2048:].multiply(3.)
    codes, scales = jax.vmap(lambda a: flash.quantize_kv(a, dtype=fmt, block_size=block))(kv)

    @jax.jit
    def run(q, bank, scales, pos):
        return dec.decode_attention(q, bank, pos, scales, layer_idx=j.int32(1), tile_kv=tile,
                                    backend="xla_folded_pmask_chunked", block_size=block)

    @jax.jit
    def reference(q, codes, scales, pos):
        return dec.decode_attention(q, codes, pos, scales, backend="xla_dequant_ref", block_size=block)

    poison = j.asarray(j.nan if fmt == "e5m2" else 127, codes.dtype)
    for pos in (-1, 0, 511, 512, 1023, 1024, 1031, length-20, length-1, length, 2**31-1):
        dirty = j.where(j.arange(length)[:, None] <= pos, codes, poison)
        out = run(q, j.stack((j.zeros_like(codes), dirty)), scales, j.int32(pos))
        ref = reference(q, codes, scales, j.int32(pos))
        if pos == -1:
            np.testing.assert_array_equal(out, 0.)
        else:
            measure(f"{fmt} tile={tile} block={block} pos={pos}", out, ref, .01, .9999)


@pytest.mark.parametrize("fmt", ("int8", "uint8", "e5m2"))
def test_batch_ring_decode_parity_and_export(fmt):
    rng = np.random.default_rng(17)
    length, b, h, g, d = 1024, 4, 2, 4, 128
    q = j.asarray(rng.normal(size=(b, h, g, d)), j.float32)
    kv = j.asarray(rng.standard_normal((2, b, h, length, d), dtype=np.float32))
    codes, scales = jax.vmap(lambda a: flash.quantize_kv(a, dtype=fmt))(kv)
    poison = j.asarray(j.nan if fmt == "e5m2" else 127, codes.dtype)

    @jax.jit
    def run(q, bank, scales, pos):
        return dec.decode_attention(q, bank, pos, scales, layer_idx=j.int32(1),
                                    backend="v6e_batch_ring_decode", interpret=True)

    @jax.jit
    def reference(q, codes, scales, pos):
        return dec.decode_attention(q, codes, pos, scales, backend="xla_dequant_ref")

    for pos in (-1, 0, 511, length - 20, length - 1):
        dirty = j.where(j.arange(length)[:, None] <= pos, codes, poison)
        out = run(q, j.stack((j.zeros_like(codes), dirty)), scales, j.int32(pos))
        ref = reference(q, codes, scales, j.int32(pos))
        if pos == -1:
            np.testing.assert_array_equal(out, 0.)
        else:
            measure(f"batch_ring {fmt} pos={pos}", out, ref, .01, .9999)

    args = (shape((64, 8, 4, 128), j.float32),
            shape((32, 2, 64, 8, 4096, 128), j.float8_e5m2),
            shape((2, 64, 8, 1, 1), j.float32), shape((), j.int32), shape((), j.int32))
    module = lower_to_tpu_mlir(
        lambda qq, bk, sc, li, p: dec.decode_attention(qq, bk, p, sc, backend="v6e_batch_ring_decode", layer_idx=li),
        *args, vmem_limit_bytes=48 << 20,
    )
    assert module.count("@tpu_custom_call") == 1 and "stablehlo.dynamic_slice" not in module


def test_batch_ring_decode_guards():
    q = shape((4, 2, 4, 128), j.float32)
    k = shape((4, 2, 1024, 128), j.float8_e5m2)
    s = shape((4, 2, 1, 1), j.float32)
    with pytest.raises(ValueError, match="layer-major bank"):
        jax.eval_shape(lambda qq, kk, ss: flash.flash_attn_fp8_kv_decode(
            qq, kk, kk, 0, k_scale=ss, v_scale=ss, backend="v6e_batch_ring_decode"), q, k, s)


def test_no_torch_or_mlx():
    assert "torch" not in sys.modules and "mlx" not in sys.modules
