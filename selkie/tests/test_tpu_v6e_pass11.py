"""Pass 11 CPU parity, ring scheduling and offline Trillium export."""
import math
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
j = jax.numpy

from selkie.backends.tpu_pallas import q4_decode as dec
from selkie.backends.tpu_pallas.emit import KERNELS, emit
from selkie.backends.tpu_pallas.kernels import ragged_gmm_moe as moe
from selkie.backends.tpu_pallas.kernels.post_qkv_rope import post_qkv_rope_kv_write
from selkie.backends.tpu_pallas.kernels.primitives import _bodies, lower_to_tpu_mlir
from selkie.backends.tpu_pallas.train_emit import _rope_tables
from selkie.tests.test_tpu_v6e_pass10 import FACT, MXU, check, gaussian_bank

BYTE, SPLIT = "w4a8_byte_factored_bf16", "w4a8_split_u8_factored_bf16"
WIDE = "w4a8_byte_mxu_bf16"
shape = jax.ShapeDtypeStruct


@pytest.mark.parametrize("b,h,fmt,norm,interleaved", [
    (1, 2, "bf16", False, False), (1, 4, "int8", True, True),
    (4, 4, "e5m2", True, False), (4, 2, "e4m3fn", False, True),
    (64, 2, "int8", False, False), (16, 4, "bf16", True, True),
    (16, 8, "e4m3fn", True, False), (64, 2, "e5m2", False, True),
    (1, 4, "uint8", True, True),
])
def test_post_qkv(b, h, fmt, norm, interleaved):
    rng = np.random.default_rng(11)
    spec = dec.DecodeSpec(2, 512, 2*h, h, 128, 512, 1e6, 1e-6, norm)
    x = j.asarray(rng.normal(size=(b, 4*h*128)), j.float32 if norm else j.bfloat16)
    pos = j.int32(13)
    weights = tuple(j.asarray(rng.uniform(.7, 1.3, 128), j.float32) for _ in range(2)) if norm else (None, None)
    dtype = dec.resolve_kv_dtype(fmt)
    seq = 32
    bits = rng.integers(256, size=(2, 2, b, h, seq, 128*j.dtype(dtype).itemsize), dtype=np.uint8)
    cache = j.asarray(bits.view(dtype))
    scales = None if fmt == "bf16" else j.asarray(rng.uniform(.01, .07, (2, b, h, 3, 1)), j.float32)
    q, pair = dec.rope_token(x, pos, spec, weights, interleaved=interleaved)
    expected = dec.append_kv(cache, 1, pos, pair, scales, block_size=12)

    for mode in ("split", "inplace"):
        def run(x, pos, cache, scales, weights, *, interpret=False):
            return post_qkv_rope_kv_write(
                x, pos, n_heads=2*h, kv_heads=h, interleaved=interleaved,
                q_norm=weights[0], k_norm=weights[1], cache=cache, layer_idx=1,
                scales=scales, block_size=12, fuse_kv_write=mode, interpret=interpret)

        args = x, pos, cache, scales, weights
        actual, updated = run(*args, interpret=True)
        np.testing.assert_allclose(actual, q, rtol=2e-6, atol=2e-6)
        # Includes random NaN payloads, the other layer and both tile edges.
        np.testing.assert_array_equal(np.asarray(updated).view(np.uint8), np.asarray(expected).view(np.uint8))
        module = lower_to_tpu_mlir(run, *args, tpu_arch="v6e")
        assert module.count("@tpu_custom_call") == 1
        graph = jax.make_jaxpr(run)(*args).jaxpr
        call, = (e for e in graph.eqns if e.primitive.name == "pallas_call")
        eqns = [e for body in _bodies(call.params["jaxpr"]) for e in body.eqns]
        assert all(v.aval.shape[-1:] != (2,) for e in eqns for v in e.outvars)
        assert sum(e.primitive.name == "dot_general" for e in eqns) == (9 if interleaved else 0)


def test_token_only_and_validation():
    assert KERNELS["post_qkv_rope_kv_write"] is post_qkv_rope_kv_write
    x = j.ones((1, 1024))
    pos = j.int32(7)
    opts = dict(n_heads=4, kv_heads=2)
    run = emit("post_qkv_rope_kv_write", **opts, interpret=True)
    scales = j.full((2, 1, 2, 1, 1), .1)
    q, pair = run(x, pos, scales=scales, kv_dtype="int8", cos_sin=_rope_tables(pos, 128, 1e6, 1.))
    assert q.shape == (1, 2, 2, 128) and pair.shape == (2, 1, 2, 128)
    assert pair.dtype == j.int8
    np.testing.assert_array_equal(pair[1], 10)
    for kw in (dict(fuse_kv_write="inplace"), dict(kv_dtype="int8"), dict(fuse_kv_write="bad"),
               dict(cache=j.zeros((1, 2, 1, 2, 15, 128), j.bfloat16), layer_idx=0, fuse_kv_write="inplace")):
        with pytest.raises(ValueError):
            run(x, pos, **kw)


@pytest.mark.parametrize("mode", (BYTE, SPLIT))
def test_bf16_carrier(monkeypatch, mode):
    monkeypatch.setattr(moe, "_decode_stream", lambda *args, **kwargs: kwargs)
    bank = shape((1, 1, 1, 288, 2048), j.uint32)
    for chunk in (256, 512, 1024, 2048):
        opts = moe.q4_fused_decode(j.ones((1, 2048)), (bank,), 0, mode=mode, tile_k=2048,
                                   q4_layout="byte_pair", k_chunk=chunk, dma_slots=4)
        assert opts["integer"] is False and opts["q4_extra_bytes"] == 0 and opts["dma_slots"] == 4


@pytest.fixture(scope="module")
def projection():
    rng = np.random.default_rng(42)
    raw = gaussian_bank(rng, 1, 128, 2048, 128, 2048)
    x = j.asarray(rng.normal(size=(4, 2048)), j.float32)
    banks = {key: j.asarray(moe.pack_q4_split_pairs(raw, 2048, key)) for key in ("byte_pair", "bf16_pair")}

    def project(mode, chunk=256, slots=2):
        layout = "byte_pair" if mode in (BYTE, SPLIT) else "bf16_pair"
        return moe.q4_fused_decode(x, (banks[layout],), 0, tile_k=2048, mode=mode, q4_layout=layout,
                                   k_chunk=chunk, dma_slots=slots, interpret=True)

    return project, project(MXU), project(FACT)


@pytest.mark.parametrize("mode", (BYTE, SPLIT))
@pytest.mark.parametrize("chunk", (256, 512, 1024, 2048))
def test_factored_projection(projection, mode, chunk):
    project, mxu, factored = projection
    out = project(mode, chunk)
    check(out, mxu, .01)
    check(out, factored, 1e-4)


@pytest.mark.parametrize("hidden,tk", ((256, 256), (512, 128), (384, 128)))
def test_ring(hidden, tk):
    # Warmup across a one-panel O, alternating gate/up and split-after order.
    rng = np.random.default_rng(15)
    x = j.asarray(rng.normal(size=(4, 256)), j.float32)
    banks = tuple(j.asarray(moe.pack_q4_split_pairs(gaussian_bank(rng, 1, n, k, 256, tk), tk))
                  for n, k in ((256, 256), (2*hidden, 256), (256, hidden)))
    opts = dict(tile_k=tk, mode=SPLIT, q4_layout="byte_pair", interpret=True)

    def project(a, bank):
        return moe.q4_fused_decode(a, (bank,), 0, **opts)

    def run(slots):
        return moe.q4_fused_decode(x, banks, 0, residual=x, norm=j.ones(256), dma_slots=slots, **opts)

    residual = x + project(x, banks[0])
    gate, up = j.split(project(dec.rms_norm(residual, j.ones(256), 1e-5), banks[1]), 2, axis=-1)
    ref = run(2)
    check(ref, residual + project(jax.nn.silu(gate)*up, banks[2]))
    for slots in (3, 4, 5, 6):
        check(run(slots), ref, 1e-6)
    for slots in (True, 2., 1, 7):
        with pytest.raises(ValueError, match="dma_slots"):
            run(slots)


@pytest.mark.parametrize("spec", (dec.LLAMA3_8B, dec.QWEN3_8B))
@pytest.mark.parametrize("tn,tk,slots", [(4096, 1024, 3), (2048, 2048, 4), (2048, 2048, 2)])
def test_stack_export(spec, tn, tk, slots):
    norms = tuple(shape((spec.layers, n), j.float32) for n in spec.norm_widths)
    banks = tuple(shape((spec.layers, n//math.gcd(n, tn), k//tk, dec.packed_panel_rows("q4_g64", tk),
                         math.gcd(n, tn)), j.uint32) for n, k in spec.projections)
    fn = dec.make_decode(spec, BYTE if slots == 3 else SPLIT, k_chunk=tk, dma_slots=slots,
                         fuse_post_qkv="inplace" if slots != 2 else True, fuse_qkv_norm=True,
                         interleaved_rope=slots == 4, backend="xla_folded_pmask")
    module = lower_to_tpu_mlir(fn, shape((64, 4096), j.float32), dec.DecodeWeights(norms, banks),
                               shape((), j.int32), shape((spec.layers, 2, 64, 8, 1, 1), j.float32),
                               shape((spec.layers, 2, 64, 8, 1024, 128), j.int8),
                               tpu_arch="v6e", vmem_limit_bytes=48 << 20)
    assert module.count("@tpu_custom_call") == 3


@pytest.mark.parametrize("qk,experts", [(False, 0), (True, 0), (True, 4)])
def test_three_layer_drift(qk, experts):
    rng = np.random.default_rng(38)
    d = 512
    spec = dec.DecodeSpec(3, d, 8 if experts else 4, 1, 128, 256, 1e6 if qk else 5e5,
                          1e-6 if qk else 1e-5, qk, experts, 2 if experts else 0)
    norms = tuple(j.asarray(rng.uniform(.8, 1.2, (3, w)), j.float32) for w in spec.norm_widths)

    def panel(n, k, tn, tk, layers=3):
        raw = gaussian_bank(rng, layers, n, k, tn, tk)
        return j.asarray(moe.pack_q4_split_pairs(raw, tk))

    banks = tuple(panel(n, k, 256, 256) for n, k in spec.projections)
    router = expert_bank = None
    if experts:
        f = spec.intermediate
        router = j.asarray(rng.normal(size=(3, experts, d))*d**-.5, j.bfloat16)
        expert_bank = moe.PackedTpuMoeWeights(
            "q4_g64", "v6e", f, d, (experts, 2*f, d), (experts, d, f),
            panel(2*f, d, 2*f, d, 3*experts), panel(d, f, d, f, 3*experts),
            fused_multitile=True, coarse_panels=True, q4_layout="byte_pair")
    weights = dec.DecodeWeights(norms, banks, router, expert_bank)
    x = j.asarray(rng.normal(size=(1, d)), j.float32)
    cache = j.asarray(rng.normal(size=(3, 2, 1, 1, 16, 128)), j.bfloat16)

    def run(mode, fuse, slots):
        fn = dec.make_decode(spec, mode, trace=True, fuse_post_qkv=fuse, dma_slots=slots,
                             expert_chunk=2048, compact_routes=bool(experts), interleaved_rope=bool(experts),
                             interpret=True)
        (history, ids), updated = jax.jit(fn)(x, weights, 9, None, cache)
        np.testing.assert_array_equal(updated[..., :9, :], cache[..., :9, :])
        np.testing.assert_array_equal(updated[..., 10:, :], cache[..., 10:, :])
        return history, ids

    ref, routes = run(BYTE, False, 2)
    for mode in (BYTE, WIDE):
        for fuse in ("split", "inplace"):
            out, ids = run(mode, fuse, 3)
            if experts:
                np.testing.assert_array_equal(ids, routes)
            for a, b in zip(out, ref):
                check(a, b, 1e-5 if mode == BYTE else .01)


def test_no_torch():
    assert "torch" not in sys.modules
