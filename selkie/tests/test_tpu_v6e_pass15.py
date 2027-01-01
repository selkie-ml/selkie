"""Pass 15 staged expert reductions, G256 Q4 and deeper decode rings."""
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
from selkie.tests.test_tpu_v6e_pass10 import FACT, layout
from selkie.tests.test_tpu_v6e_pass12 import BATCHES, WIDE, kernel_eqns
from selkie.tests.test_tpu_v6e_pass13 import BYTE, CENTER, measure, stack
from selkie.tests.test_tpu_v6e_pass14 import SPECS, abstract_weights, check_grid


GROUPS = (64, 128, 256)
SLOTS = (2, 3, 4, 6)
MODES = (BYTE, CENTER, WIDE, FACT)


def gaussian(rng, layers, n, k, group, *, exact=False):
    w = rng.normal(0, .45/k**.5, (layers, n, k//group, group)).astype(np.float32)
    bias = w.min(-1).astype(np.float16)
    scale = ((w.max(-1)-bias)/15).astype(np.float16)
    if exact:
        # BF16 pairs require all 16 affine values to be exactly representable.
        scale[:] = 1/128
        bias[:] = -8/128
    q = np.rint((w-bias[..., None])/scale[..., None]).clip(0, 15).astype(np.uint32)
    words = np.bitwise_or.reduce(q.reshape(layers, n, -1, 8) << (4*np.arange(8, dtype=np.uint32)), -1)
    ref = q.astype(np.float32)*scale[..., None] + bias[..., None]
    return (words, scale, bias), ref.reshape(layers, n, k)


def expert_bank(group, mode, e=8, layers=2):
    rng = np.random.default_rng(15)
    gu, _ = gaussian(rng, layers*e, 512, 512, group, exact=mode == FACT)
    dn, _ = gaussian(rng, layers*e, 512, 256, group, exact=mode == FACT)
    w = moe.pack_moe_weights_tpu(gu, dn, arch="v6e", tile_n=256, tile_k=512, group_size=group,
                                 fuse_multitile=True, q4_layout=layout(mode))
    return jax.tree.map(j.asarray, replace(w, gu_shape=(e, 512, 512), dn_shape=(e, 512, 256)))


@pytest.fixture(scope="module", params=[(g, mode) for g in GROUPS for mode in MODES])
def bank(request):
    group, mode = request.param
    return expert_bank(group, mode), mode


@pytest.mark.parametrize("b", BATCHES)
def test_two_stage_gaussian(bank, b):
    w, mode = bank
    # Rotate ring depth and worker count across the batch/mode matrix.
    i = BATCHES.index(b) + MODES.index(mode)
    slots, workers = SLOTS[i % 4], (1, 3, 4)[(i + GROUPS.index(w.group_size)) % 3]
    rng = np.random.default_rng(89)
    x = j.asarray(rng.normal(size=(b, 512)), j.float32)
    ids = j.asarray(rng.integers(8, size=(b, 8)), j.int32).at[:, :2].set(1)
    p = j.asarray(rng.uniform(size=ids.shape), j.float32).at[0, 0].set(0.)
    opts = dict(q4_decode=mode, interpret=True, compact_routes=True)
    ref = moe.ragged_gmm_moe(x, jax.tree.map(lambda a: a[8:], w), ids, p, **opts)

    @jax.jit
    def run(x, w, ids, p, layer):
        return moe.ragged_gmm_moe(x, w, ids, p, layer_idx=layer, **opts, dma_slots=slots,
                                   two_stage_moe=True, moe_workers=workers)

    out = run(x, w, ids, p, j.int32(1))
    measure(f"{mode} G{w.group_size} B={b} slots={slots} workers={workers}", out, ref, 1e-5, .99999)


@pytest.mark.parametrize("mode", MODES)
def test_two_stage_poison(mode):
    w = expert_bank(256, mode, e=2)
    w = replace(w, dn_panels=w.dn_panels.at[1, 0, 0, 32, 19].set(j.uint32(0x7e000000)))
    x = j.ones((16, 512)).at[2, 1].set(j.nan).at[3, 3].set(j.inf)
    ids = j.zeros((16, 4), j.int32).at[0, 0].set(1).at[1, :2].set(1)
    ids = ids.at[4, 0].set(-1).at[5, 1].set(2)
    p = j.ones(ids.shape).at[0, 0].set(0.).at[1, 0].set(-1.)

    @jax.jit
    def run(x, w, ids, p, layer):
        return moe.ragged_gmm_moe(x, w, ids, p, layer_idx=layer, q4_decode=mode, interpret=True,
                                   two_stage_moe=True, dma_slots=5, moe_workers=4)

    out = run(x, w, ids, p, j.int32(0))
    assert np.isnan(out[:6]).all() and np.isfinite(out[6:]).all()
    for layer in (-1, 2):
        assert np.isnan(run(x, w, ids, p, j.int32(layer))).all()


@pytest.mark.parametrize("workers", (1, 4))
def test_two_stage_cancellation(workers):
    def meta(bias):
        return np.array([0., bias], np.float16).view(np.uint32)[0]

    w = expert_bank(256, BYTE, e=2, layers=1)
    gu = j.zeros_like(w.gu_panels).at[..., 64:, :256].set(meta(16/512))
    gu = gu.at[..., 64:, 256:].set(meta(1/512))
    dn = j.zeros_like(w.dn_panels)
    for i, value in enumerate((1792, -768)):
        dn = dn.at[i, 0, 0, 32:, :].set(meta(value/4096))
    w = replace(w, gu_panels=gu, dn_panels=dn)
    ids = j.tile(j.arange(2), (9, 1))
    p = j.tile(j.array([.3000001, .6999999], j.float32), (9, 1))
    out = moe.ragged_gmm_moe(j.ones((9, 512)), w, ids, p, interpret=True, q4_decode=BYTE,
                               two_stage_moe=True, moe_workers=workers)
    np.testing.assert_array_equal(out, .00018310546875)


def dense_banks(spec, rng):
    def panel(n, k):
        raw, _ = gaussian(rng, spec.layers, n, k, 256)
        w = moe.pack_moe_weights_tpu(raw, arch="v6e", tile_n=256, tile_k=256, group_size=256)
        return j.asarray(moe.pack_q4_split_pairs(w.gu_panels, 256, group_size=256))
    return tuple(panel(n, k) for n, k in spec.projections)


def test_three_layer_moe():
    spec, x, w, cache = stack(4, 3)
    weights = dec.DecodeWeights(w.norms, dense_banks(spec, np.random.default_rng(30)), w.router,
                                expert_bank(256, BYTE, e=4, layers=3))

    def run(enabled):
        fn = dec.make_decode(spec, BYTE, interpret=True, trace=True, fuse_post_qkv="inplace",
                             fuse_o_residual_norm=True, two_stage_moe=enabled, compact_routes=True,
                             group_size=256, moe_workers=3, dma_slots=5)
        return jax.jit(fn)(x, weights, j.int32(7), None, cache)

    (ref, ids), kv = run(False)
    (out, routes), updated = run(True)
    np.testing.assert_array_equal(routes, ids)
    np.testing.assert_array_equal(updated, kv)
    measure("G256 three layers", out, ref, 1e-5, .99999)


@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.parametrize("workers", (1, 4))
@pytest.mark.parametrize("slots", SLOTS)
def test_two_stage_export(group, workers, slots):
    spec = dec.QWEN3_30B_A3B
    w = abstract_weights(spec, group).experts
    args = (shape((64, 2048), j.float32), w, shape((64, 8), j.int32),
            shape((64, 8), j.float32), shape((), j.int32))

    def run(x, weights, ids, p, layer):
        return moe.ragged_gmm_moe(x, weights, ids, p, layer_idx=layer, q4_decode=WIDE, k_chunk=512,
                                   two_stage_moe=True, moe_workers=workers, dma_slots=slots)

    check_grid(run, args, (workers,))
    module = lower_to_tpu_mlir(run, *args, vmem_limit_bytes=32 << 20)
    assert module.count("@tpu_custom_call") == 1 and "stablehlo.dynamic_slice" not in module
    scatters = [e for e in jax.make_jaxpr(run)(*args).jaxpr.eqns if "scatter" in e.primitive.name]
    assert [(e.primitive.name, e.params["unique_indices"]) for e in scatters] == [("scatter", True)]
    report = audit_mosaic_jaxpr(run, *args, vmem_limit_bytes=32 << 20)
    panel = spec.storage(64, 1024, group_size=group)["expert_panel_bytes"]
    assert report["vmem_bytes"] == slots*(panel + 2*8*2048*2) < 32 << 20
    assert report["block_shapes"][-1] == (176, 8, 2048)
    eqns = kernel_eqns(run, *args)
    assert sum(e.primitive.name == "dma_start" for e in eqns) == 2*slots + 2
    # One whole BF16 input read and output write. No row gather or FP32 RMW.
    io = [(e.primitive.name, e.outvars[0].aval.shape) for e in eqns
          if e.primitive.name in ("get", "swap") and e.invars[0].aval.dtype == j.bfloat16]
    assert io == [("get", (8, 2048)), ("swap", (8, 2048))]
    assert sum(e.primitive.name == "swap" for e in eqns) == 1


def test_parallel_output_audit():
    from jax.experimental import pallas as pl

    def kernel(x, out):
        out[...] = x[...]

    arg = shape((8, 128), j.float32)
    fn = pl.pallas_call(kernel, grid=(2,), out_shape=arg, out_specs=pl.BlockSpec(memory_space=pl.ANY))
    with pytest.raises(ValueError, match="parallel output write race"):
        audit_mosaic_jaxpr(fn, arg)


def test_disjoint_chunk_ownership():
    # Skew, gaps in the active set and more workers than active experts.
    for counts in ([0, 9, 1, 0, 33, 8, 7, 6], [64, 0, 0, 0, 0, 0, 0, 0]):
        ids = np.repeat(np.arange(len(counts)), counts)
        np.random.default_rng(15).shuffle(ids)
        total, owners, begin, end, positions, capacity = moe._compact_routes(
            j.asarray(ids.reshape(8, 8)), len(counts), by_expert=True)
        assert np.unique(positions).size == ids.size
        for workers in (1, 3, 4):
            chunks = np.full(capacity//8, -1)
            for worker in range(workers):
                for i in range(worker, int(total[0]), workers):
                    assert 0 <= begin[i] < end[i] <= chunks.size
                    assert (chunks[begin[i]:end[i]] == -1).all()
                    chunks[begin[i]:end[i]] = owners[i]
            np.testing.assert_array_equal(chunks[positions//8], ids)


def test_g256_storage_and_defaults():
    assert [moe.q4_packed_panel_rows(k, 256) for k in (256, 512, 1024, 2048, 4096)] == [40, 72, 136, 264, 528]
    for spec in SPECS:
        g64, g128, g256 = [spec.storage(64, 1024, group_size=g, tile_k=2048) for g in GROUPS]
        assert g256["weight_bytes"] < g128["weight_bytes"] < g64["weight_bytes"]
        if spec.experts:
            assert g256["expert_panel_bytes"] == 4*(264*1536 + 104*2048)
    for b in BATCHES:
        cfg = dec.recommended_decode_config(b)
        assert cfg.group_size == 128 and cfg.backend == "xla_folded_pmask"
        assert dec.recommended_decode_config(b, group_size=256) == cfg._replace(group_size=256)
        for opts in (dict(group_size=32), dict(group_size=256, parity_ok=False)):
            assert dec.recommended_decode_config(b, **opts).group_size == 64


@pytest.mark.parametrize("mode", (BYTE, WIDE, FACT))
@pytest.mark.parametrize("slots", (5, 6))
def test_dense_g256(mode, slots):
    rng = np.random.default_rng(15)
    raw, ref = gaussian(rng, 1, 256, 2048, 256)
    packed = moe.pack_moe_weights_tpu(raw, arch="v6e", tile_k=512, tile_n=128, group_size=256)
    bank = j.asarray(moe.pack_q4_split_pairs(packed.gu_panels, 512, layout(mode), group_size=256))
    x = j.asarray(rng.normal(size=(16, 2048)), j.float32)

    def run(x, w, interpret=False):
        return moe.q4_fused_decode(x, (w,), 0, tile_k=512, mode=mode, q4_layout=layout(mode),
                                   group_size=256, dma_slots=slots, interpret=interpret)

    measure(f"{mode} slots={slots}", run(x, bank, True), np.asarray(x) @ ref[0].T, .013, .9999)
    if mode == BYTE and slots == 5:
        out = moe.ragged_gmm_moe(x, jax.tree.map(j.asarray, packed), j.zeros((16, 1), j.int32),
                                  j.ones((16, 1)), interpret=True)
        measure("G256 tiled", out, np.asarray(x) @ ref[0].T, .005, .9999)
    dots = [e for e in kernel_eqns(run, x, bank) if e.primitive.name == "dot_general"]
    assert [e.invars[0].aval.shape[-1] for e in dots] == ([256, 256, 2] if mode == BYTE else [256, 256])


def test_g256_guards():
    raw, _ = gaussian(np.random.default_rng(15), 1, 128, 256, 256)
    with pytest.raises(ValueError, match="group_size"):
        moe.pack_moe_weights_tpu(raw, tile_k=128, group_size=256)
    x = j.ones((1, 256))
    for tk, slots in ((128, 2), (256, 7), (256, 1), (256, True)):
        bank = j.zeros((1, 1, 256//tk, moe.q4_packed_panel_rows(tk, 256), 128), j.uint32)
        with pytest.raises(ValueError, match="dma_slots" if tk == 256 else "panel layout"):
            moe.q4_fused_decode(x, (bank,), 0, tile_k=tk, group_size=256, q4_layout="byte_pair",
                                mode=BYTE, dma_slots=slots, interpret=True)


@pytest.mark.parametrize("b", (1, 64))
def test_composite_g256(b):
    rng = np.random.default_rng(15)
    spec = dec.DecodeSpec(2, 512, 4, 2, 128, 256, 1e6, 1e-6, True)
    cfg = dec.recommended_decode_config(b, group_size=256)
    norms = tuple(j.ones((spec.layers, n)) for n in spec.norm_widths)
    weights = dec.DecodeWeights(norms, dense_banks(spec, rng))
    x = j.asarray(rng.normal(size=(b, 512)), j.float32)
    kv = j.asarray(rng.normal(size=(2, 2, b, 2, 256, 128)), j.float32)
    cache, scales = jax.vmap(jax.vmap(lambda a: flash.quantize_kv(a, dtype=cfg.kv_dtype)))(kv)

    def run(backend):
        fn = dec.make_decode_burst(spec, cfg.mode, burst_steps=4, backend=backend, group_size=cfg.group_size,
                                   dma_slots=6, interpret=True, fuse_post_qkv="inplace", return_history=True)
        return jax.jit(fn)(x, weights, j.int32(252), scales, cache)[0]

    measure(f"G256 e5m2 B={b}", run(cfg.backend), run("xla_dequant_ref"), .01, .9999)


@pytest.mark.parametrize("spec", SPECS)
@pytest.mark.parametrize("length", (1024, 4096))
def test_stack_export(spec, length):
    b = 64
    weights = abstract_weights(spec, 256)
    for (n, k), bank in zip(spec.projections, weights.projections, strict=True):
        raw = (shape((spec.layers, n, k//8), j.uint32),) + (shape((spec.layers, n, k//256), j.float16),)*2
        packed = moe.pack_moe_weights_tpu(raw, arch="v6e", tile_n=bank.shape[-1], tile_k=2048, group_size=256)
        assert packed.gu_panels == bank
    args = (shape((b, spec.d_model), j.float32), weights, shape((), j.int32),
            shape((spec.layers, 2, b, spec.kv_heads, 1, 1), j.float32),
            shape((spec.layers, 2, b, spec.kv_heads, length, 128), j.float8_e5m2))
    cfg = dec.recommended_decode_config(b, group_size=256)
    fn = dec.make_decode_burst(spec, cfg.mode, burst_steps=16, backend=cfg.backend, group_size=cfg.group_size,
                               fuse_post_qkv="inplace", fuse_qkv_norm=True, fuse_o_residual_norm=True,
                               two_stage_moe=bool(spec.experts), k_chunk=512, expert_chunk=512,
                               dma_slots=6, expert_dma_slots=4, moe_workers=1)
    module = lower_to_tpu_mlir(fn, *args, vmem_limit_bytes=48 << 20)
    assert module.count("@tpu_custom_call") == (4 if spec.experts else 3)
    assert module.count("stablehlo.while") >= 2
    assert all("ui32>" not in line for line in module.splitlines() if "stablehlo.dynamic_slice" in line)


def test_fp16_u16_to_bf16():
    h = j.arange(65536, dtype=j.uint32)
    ref = moe.fp16_u16_to_fp32_jax(h).astype(j.bfloat16)
    out = jax.jit(moe.fp16_u16_to_bf16_jax)(h | j.uint32(0xdead0000))
    assert out.dtype == j.bfloat16
    np.testing.assert_array_equal(j.isnan(out), j.isnan(ref))
    finite_or_inf = ~j.isnan(ref)
    np.testing.assert_array_equal(out.view(j.uint16)[finite_or_inf], ref.view(j.uint16)[finite_or_inf])


def test_no_torch_or_mlx():
    assert "torch" not in sys.modules and "mlx" not in sys.modules
