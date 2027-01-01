"""Pass 12 affine arithmetic, resident expert scheduling and offline v6e export."""
import math
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
j = jax.numpy
shape = jax.ShapeDtypeStruct

from selkie.backends.tpu_pallas import q4_decode as dec
from selkie.backends.tpu_pallas.kernels import ragged_gmm_moe as moe
from selkie.backends.tpu_pallas.kernels.post_qkv_rope import post_qkv_rope_kv_write
from selkie.backends.tpu_pallas.kernels.primitives import _bodies, lower_to_tpu_mlir
from selkie.tests.test_tpu_v6e_pass10 import FACT, check, gaussian_bank


FACTORED = ("w4a8_byte_factored_bf16", "w4a8_split_u8_factored_bf16")
EPI = ("w4a8_byte_factored_epi_bf16", "w4a8_split_u8_factored_epi_bf16")
S_ONLY = ("w4a8_byte_mxu_s_bf16", "w4a8_split_u8_mxu_s_bf16")
WIDE = "w4a8_byte_mxu_bf16"
BATCHES = (1, 4, 16, 64)


def kernel_eqns(fn, *args):
    graph = jax.make_jaxpr(fn)(*args).jaxpr
    call, = (e for e in graph.eqns if e.primitive.name == "pallas_call")
    return [e for body in _bodies(call.params["jaxpr"]) for e in body.eqns]


@pytest.fixture(scope="module", params=BATCHES)
def projection(request):
    rng = np.random.default_rng(42)
    raw = gaussian_bank(rng, 1, 256, 2048, 256, 2048)
    x = j.asarray(rng.normal(size=(request.param, 2048)), j.float32)
    banks = {key: j.asarray(moe.pack_q4_split_pairs(raw, 2048, key)) for key in ("byte_pair", "bf16_pair")}

    def run(mode, chunk=256):
        layout = "bf16_pair" if mode == FACT else "byte_pair"
        return moe.q4_fused_decode(x, (banks[layout],), 0, mode=mode, q4_layout=layout,
                                   tile_k=2048, k_chunk=chunk, interpret=True)

    return run, run(FACT), run(WIDE)


@pytest.mark.parametrize("mode", FACTORED + EPI + S_ONLY)
@pytest.mark.parametrize("chunk", (256, 512, 1024, 2048))
def test_gaussian_g64(projection, mode, chunk):
    run, factored, wide = projection
    out = run(mode, chunk)
    check(out, factored, 1e-4 if mode in FACTORED else .004, .99999)
    # Pass 11's full BF16 affine rounds scale and bias before cancellation.
    # Its own cosine to FACT is ~0.999977 on this bank.
    check(out, wide, .01, .99995)


@pytest.mark.parametrize("mode", FACTORED + EPI + S_ONLY)
def test_bias_elision(mode):
    rng = np.random.default_rng(19)
    raw = gaussian_bank(rng, 1, 128, 512, 128, 512)
    raw[..., 64:, :] &= 0xffff
    raw[..., 64:, 1::2] = np.array([1/256, -8/256], np.float16).view(np.uint32)[0]
    bank = j.asarray(moe.pack_q4_split_pairs(raw, 512))
    x = j.asarray(rng.normal(size=(4, 512)), j.float32)

    def run(x, bank, *, skip=True, interpret=False, variant=mode):
        return moe.q4_fused_decode(x, (bank,), 0, tile_k=512, mode=variant, q4_layout="byte_pair",
                                   symmetric_zero_bias=skip, interpret=interpret)

    check(run(x, bank, interpret=True), run(x, bank, skip=False, interpret=True), 1e-5)
    assert "@tpu_custom_call" in lower_to_tpu_mlir(run, x, bank, tpu_arch="v6e")
    fast = kernel_eqns(run, x, bank)
    full = kernel_eqns(lambda a, w: run(a, w, skip=False), x, bank)
    assert not any(e.primitive.name == "reduce_sum" for e in fast)
    for eqns, extra in ((fast, 0), (full, 1)):
        dots = [e for e in eqns if e.primitive.name == "dot_general"]
        assert len(dots) == (2 if mode in S_ONLY else 8) + extra
        assert sum(e.invars[0].aval.dtype == j.float32 for e in dots) == extra
    with pytest.raises(ValueError, match="symmetric_zero_bias"):
        run(x, bank, variant=WIDE)


def test_wide_vmem():
    def project(x, bank, **kw):
        return moe.q4_fused_decode(x, (bank,), 0, mode=S_ONLY[0], q4_layout="byte_pair",
                                   tile_k=4096, k_chunk=4096, **kw)

    args = shape((64, 4096), j.float32), shape((1, 3, 1, 576, 2048), j.uint32)
    assert "@tpu_custom_call" in lower_to_tpu_mlir(project, *args, tpu_arch="v6e", vmem_limit_bytes=48 << 20)
    for kw in (dict(vmem_budget=24 << 20), dict(dma_slots=4, vmem_budget=32 << 20)):
        with pytest.raises(ValueError, match="VMEM"):
            jax.eval_shape(lambda x, w: project(x, w, **kw), *args)
    with pytest.raises(ValueError, match="VMEM"):
        jax.eval_shape(project, args[0], shape((1, 1, 1, 576, 4096), j.uint32))


def expert_weights(e, d, f, *, layers=1, layout="byte_pair", abstract=False):
    rng = np.random.default_rng(33)

    def panel(n, k):
        dims = (layers*e, 1, 1, dec.packed_panel_rows("q4_g64", k), n)
        if abstract:
            return shape(dims, j.uint32)
        raw = gaussian_bank(rng, layers*e, n, k, n, k)
        if layout == "bf16_pair":
            raw[..., k//8:, :] = np.array([1/128, -8/128], np.float16).view(np.uint32)[0]
        return j.asarray(moe.pack_q4_split_pairs(raw, k, layout))

    return moe.PackedTpuMoeWeights(
        "q4_g64", "v6e", f, d, (e, 2*f, d), (e, d, f), panel(2*f, d), panel(d, f),
        fused_multitile=True, coarse_panels=True, affine_bf16_exact=layout == "bf16_pair", q4_layout=layout)


@pytest.fixture(scope="module")
def experts():
    return expert_weights(16, 512, 256)


@pytest.mark.parametrize("b", BATCHES)
@pytest.mark.parametrize("slots", (2, 3))
def test_resident_skew(experts, b, slots):
    rng = np.random.default_rng(22)
    x = j.asarray(rng.normal(size=(b, 512)), j.float32)
    ids = j.asarray(rng.choice([1, 1, 1, 15], size=(b, 8)), j.int32)
    probs = j.asarray(rng.uniform(size=(b, 8)), j.float32).at[:, 2].set(0.)
    ids = ids.at[0].set(15)
    if b > 1:
        ids = ids.at[-1, 2].set(16)
    opts = dict(q4_decode=FACTORED[0], interpret=True, k_chunk=512)
    ref = moe.ragged_gmm_moe(x, experts, ids, probs, **opts)
    out = moe.ragged_gmm_moe(x, experts, ids, probs, **opts, vmem_resident=True, dma_slots=slots)
    if b > 1:
        assert np.isnan(out[-1]).all()
        out, ref = out[:-1], ref[:-1]
    check(out, ref, 1e-5, .99999)
    count, owners, starts, ends, _, _ = moe._compact_routes(j.minimum(ids, 15), 16, by_expert=True)
    np.testing.assert_array_equal(owners[:count[0]], np.unique(j.minimum(ids, 15)))
    if b >= 16:
        assert max(ends-starts) > 1


@pytest.mark.parametrize("mode", FACTORED + EPI + S_ONLY + (WIDE, "w4a8_split_u8_mxu_bf16",
                                                            "w4a8_split_u8", FACT, "w4a16_mxu_pair"))
def test_resident_ring(experts, mode):
    if mode.startswith("w4a16"):
        experts = expert_weights(16, 512, 256, layout="bf16_pair")
    rng = np.random.default_rng(23)
    x = j.asarray(rng.normal(size=(16, 512)), j.float32)
    ids = j.asarray(rng.integers(16, size=(16, 8)), j.int32)
    probs = j.asarray(rng.uniform(size=(16, 8)), j.float32)

    def run(resident, slots):
        return moe.ragged_gmm_moe(x, experts, ids, probs, q4_decode=mode, interpret=True,
                                   vmem_resident=resident, dma_slots=slots, k_chunk=256)

    ref = run(False, 2)
    check(run(False, 3), ref, 1e-6)
    check(run(True, 3), ref, 1e-5, .99999)


def test_resident_invalid(experts):
    x = j.ones((4, 512)).at[0].set(j.nan)
    ids = j.full((4, 8), 2)
    probs = j.ones_like(ids, j.float32)
    for slots in (1, 4, True, 2.):
        with pytest.raises(ValueError, match="dma_slots"):
            moe.ragged_gmm_moe(x, experts, ids, probs, vmem_resident=True, dma_slots=slots)
    out = moe.ragged_gmm_moe(x, experts, ids, probs, vmem_resident=True, interpret=True)
    assert np.isnan(out[0]).all() and np.isfinite(out[1:]).all()


@pytest.mark.parametrize("slots,mode", [(2, FACTORED[0]), (3, EPI[1]), (3, S_ONLY[1])])
def test_resident_export(slots, mode):
    def run(x, w, ids, probs):
        return moe.ragged_gmm_moe(x, w, ids, probs, vmem_resident=True, dma_slots=slots,
                                   k_chunk=2048, q4_decode=mode)

    args = (shape((64, 2048), j.float32), expert_weights(128, 2048, 768, abstract=True),
            shape((64, 8), j.int32), shape((64, 8), j.float32))
    module = lower_to_tpu_mlir(run, *args, tpu_arch="v6e", vmem_limit_bytes=32 << 20)
    assert module.count("@tpu_custom_call") == 1
    for eq in jax.make_jaxpr(run)(*args).jaxpr.eqns:
        for var in eq.outvars:
            assert var.aval.shape not in ((64, 8, 2048), (512, 2048), (1408, 2048))


def test_resident_vmem_limit():
    def run(x, w, ids, probs):
        return moe.ragged_gmm_moe(x, w, ids, probs, vmem_resident=True, dma_slots=3, q4_decode=FACTORED[0])

    with pytest.raises(ValueError, match="VMEM"):
        jax.eval_shape(run, shape((64, 4096), j.float32), expert_weights(16, 4096, 2048, abstract=True),
                       shape((64, 8), j.int32), shape((64, 8), j.float32))


def test_o_residual_norm():
    rng = np.random.default_rng(48)
    raw = gaussian_bank(rng, 1, 512, 1024, 256, 512)
    bank = j.asarray(moe.pack_q4_split_pairs(raw, 512))
    x = j.asarray(rng.normal(size=(4, 1024)), j.float32)
    res = j.asarray(rng.normal(size=(4, 512)), j.float32)
    norm = j.asarray(rng.uniform(.7, 1.3, 512), j.float32)

    def run(x, w, **kw):
        return moe.q4_fused_decode(x, (w,), 0, tile_k=512, mode=FACTORED[0], q4_layout="byte_pair", **kw)

    ref = res + run(x, bank, interpret=True)
    skip, out = run(x, bank, residual=res, norm=norm, interpret=True)
    check(skip, ref, 1e-6)
    check(out, dec.rms_norm(ref, norm, 1e-5), 1e-6)
    for kw in (dict(residual=res), dict(norm=norm), dict(residual=x, norm=norm)):
        with pytest.raises(ValueError, match="residual"):
            run(x, bank, **kw)


def test_three_layer_moe():
    rng = np.random.default_rng(89)
    spec = dec.DecodeSpec(3, 512, 8, 2, 128, 256, 1e6, 1e-6, True, 4, 2)
    norms = tuple(j.asarray(rng.uniform(.8, 1.2, (3, n)), j.float32) for n in spec.norm_widths)
    banks = tuple(j.asarray(moe.pack_q4_split_pairs(gaussian_bank(rng, 3, n, k, 256, 256), 256))
                  for n, k in spec.projections)
    router = j.asarray(rng.normal(size=(3, 4, 512)), j.bfloat16)
    weights = dec.DecodeWeights(norms, banks, router, expert_weights(4, 512, 256, layers=3))
    x = j.asarray(rng.normal(size=(4, 512)), j.float32)
    cache = j.asarray(rng.normal(size=(3, 2, 4, 2, 16, 128)), j.bfloat16)

    def run(fuse, resident):
        fn = dec.make_decode(spec, FACTORED[0], trace=True, fuse_post_qkv="inplace", dma_slots=3,
                             fuse_o_residual_norm=fuse, vmem_resident=resident, interpret=True)
        return jax.jit(fn)(x, weights, 9, None, cache)

    (ref, routes), state = run(False, False)
    for resident in (False, True):
        (history, ids), updated = run(True, resident)
        np.testing.assert_array_equal(ids, routes)
        np.testing.assert_array_equal(updated, state)
        for a, b in zip(history, ref):
            check(a, b, 1e-5, .99999)


@pytest.mark.parametrize("b", BATCHES)
@pytest.mark.parametrize("h", (4, 8))
@pytest.mark.parametrize("fmt", ("bf16", "int8", "e5m2"))
def test_static_token_windows(b, h, fmt):
    rng = np.random.default_rng(57)
    spec = dec.DecodeSpec(1, 512, 2*h, h, 128, 512, 1e6, 1e-6, False)
    x = j.asarray(rng.normal(size=(b, 4*h*128)), j.float32)
    dtype = dec.resolve_kv_dtype(fmt)
    size = j.dtype(dtype).itemsize
    bits = rng.integers(256, size=(1, 2, b, h, 64, 128*size), dtype=np.uint8)
    cache = j.asarray(bits.view(dtype))
    scales = None if fmt == "bf16" else j.full((2, b, h, 1, 1), .03125)
    pos = j.int32(37)
    # Compile both rotations so a fused multiply-add near cancellation
    # has the same rounding boundary. Compare the entire cache bitwise.
    _, pair = jax.jit(lambda a, p: dec.rope_token(a, p, spec, (None, None)))(x, pos)
    expected = dec.append_kv(cache, 0, pos, pair, scales)

    def run(x, pos, cache, scales, *, interpret=False):
        return post_qkv_rope_kv_write(x, pos, n_heads=2*h, kv_heads=h, cache=cache, layer_idx=0,
                                      scales=scales, fuse_kv_write="inplace", interpret=interpret)

    args = x, pos, cache, scales
    _, actual = run(*args, interpret=True)
    np.testing.assert_array_equal(np.asarray(actual).view(np.uint8), np.asarray(expected).view(np.uint8))
    assert "@tpu_custom_call" in lower_to_tpu_mlir(run, *args, tpu_arch="v6e")
    win = 8 if size == 2 else 32
    eqns = kernel_eqns(run, *args)
    tokens, = (e.invars[0] for e in eqns if e.primitive.name == "swap" and len(e.invars[0].aval.shape) == 3
               and e.invars[0].aval.shape[0] == 2 and len(e.invars) == 2)
    reads = [e for e in eqns if e.primitive.name == "get" and e.invars[0] is tokens]
    assert len(reads) == 2*math.ceil(b*h/win)
    for e in reads:
        index, = e.params["tree"].unflatten(e.invars[1:])
        window = index.indices[1]
        assert isinstance(window.start, int) and window.start % win == 0 and window.size == win


@pytest.mark.parametrize("spec,tk,mode", [(dec.LLAMA3_8B, 2048, S_ONLY[0]),
                                          (dec.QWEN3_8B, 4096, FACTORED[1]),
                                          (dec.QWEN3_30B_A3B, 2048, FACTORED[0])])
def test_full_export(spec, tk, mode):
    l, d, h = spec.layers, spec.d_model, spec.kv_heads
    norms = tuple(shape((l, n), j.float32) for n in spec.norm_widths)

    def bank(n, k, tile):
        tn = math.gcd(n, 2048)
        return shape((l, n//tn, k//tile, dec.packed_panel_rows("q4_g64", tile), tn), j.uint32)

    banks = tuple(bank(n, k, k if i == 0 else tk) for i, (n, k) in enumerate(spec.projections))
    router = experts = None
    if spec.experts:
        router = shape((l, 128, d), j.bfloat16)
        experts = expert_weights(128, d, 768, layers=l, abstract=True)
    fn = dec.make_decode(spec, mode, k_chunk=4096, expert_chunk=2048, backend="xla_folded_pmask",
                         fuse_post_qkv="inplace", fuse_qkv_norm=True, vmem_resident=bool(spec.experts),
                         fuse_o_residual_norm=True)
    module = lower_to_tpu_mlir(fn, shape((64, d), j.float32), dec.DecodeWeights(norms, banks, router, experts),
                               shape((), j.int32), shape((l, 2, 64, h, 1, 1), j.float32),
                               shape((l, 2, 64, h, 1024, 128), j.int8),
                               tpu_arch="v6e", vmem_limit_bytes=48 << 20)
    assert module.count("@tpu_custom_call") == (4 if spec.experts else 3)


def test_no_torch():
    assert "torch" not in sys.modules
