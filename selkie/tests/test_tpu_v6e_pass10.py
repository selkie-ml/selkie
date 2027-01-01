"""Dense Q4 split-panel arithmetic, decoder drift and offline v6e export."""
import math

import numpy as np
import pytest

jax = pytest.importorskip("jax")
j = jax.numpy

from selkie.backends.tpu_pallas import q4_decode as dec
from selkie.backends.tpu_pallas.kernels import ragged_gmm_moe as moe
from selkie.backends.tpu_pallas.kernels.primitives import lower_to_tpu_mlir


MXU, VEC = "w4a16_mxu_pair", "w4a16_mxu_pair_vec"
FACT, CENTER = "w4a16_factored_pair", "w4a16_centered_pair"
BYTE, SPLIT = "w4a8_byte_pair", "w4a8_split_u8"
MODES = (VEC, FACT, FACT+"_pipelined", CENTER, BYTE, BYTE+"_pipelined", SPLIT, SPLIT+"_pipelined")
WIDE_MXU = ("w4a16_mxu_pair_bf16", "w4a16_centered_mxu_bf16", "w4a8_byte_mxu_bf16",
            "w4a8_byte_mxu_f32", "w4a8_split_u8_mxu_bf16")


def layout(mode):
    return "byte_pair" if mode.startswith("w4a8") else "bf16_pair"


def check(out, ref, limit=2e-5, min_cos=.9999):
    a, b = (np.asarray(t, np.float64).ravel() for t in (out, ref))
    assert np.isfinite(a).all() and np.isfinite(b).all()
    norm = np.linalg.norm
    rel = norm(a-b)/norm(b)
    cos = (a @ b)/(norm(a)*norm(b))
    assert rel <= limit and cos >= min_cos, (rel, cos)


def gaussian_bank(rng, layers, n, k, tn, tk):
    # G64 min/max quantization. Scale AND bias vary across groups and columns.
    w = rng.normal(0, .45/k**.5, (layers, n, k//64, 64)).astype(np.float32)
    bias = w.min(-1).astype(np.float16)
    scale = ((w.max(-1)-bias)/15).astype(np.float16)
    q = np.rint((w-bias[..., None])/scale[..., None]).clip(0, 15).astype(np.uint32)
    words = np.bitwise_or.reduce(q.reshape(layers, n, -1, 8) << (4*np.arange(8, dtype=np.uint32)), -1)
    bank = moe.pack_moe_weights_tpu((words, scale, bias), tile_n=tn, tile_k=tk, arch="v6e")
    return bank.gu_panels


@pytest.mark.parametrize("b,expected", [(1, FACT), (4, FACT), (16, FACT), (64, "w4a16_centered_mxu_bf16")])
def test_mode(b, expected):
    assert dec.recommended_dense_q4_mode(b) == expected
    assert dec.recommended_dense_q4_mode(b, layout="bf16_pair") == expected
    expected_byte = "w4a8_byte_factored_bf16" if b <= 16 else "w4a8_byte_mxu_bf16"
    assert dec.recommended_dense_q4_mode(b, layout="byte_pair") == expected_byte
    with pytest.raises(ValueError):
        dec.recommended_dense_q4_mode(b, layout="legacy")
    with pytest.raises(ValueError):
        dec.recommended_dense_q4_mode(b+64)


@pytest.fixture(scope="module")
def projection():
    rng = np.random.default_rng(12)
    raw = gaussian_bank(rng, 1, 256, 2048, 256, 1024)
    x = j.asarray(rng.normal(size=(64, 2048)), j.float32)
    banks = {key: j.asarray(moe.pack_q4_split_pairs(raw, 1024, key)) for key in ("byte_pair", "bf16_pair")}
    assert all(bank.nbytes == raw.nbytes for bank in banks.values())

    def run(mode, chunk):
        return moe.q4_fused_decode(x, (banks[layout(mode)],), 0, mode=mode, q4_layout=layout(mode),
                                   k_chunk=chunk, interpret=True)

    refs = {mode: run(mode, 256) for mode in (MXU, FACT, BYTE)}
    # Activation quantization and BF16 rounding are distinct error sources.
    check(refs[BYTE], refs[MXU], .01)
    check(refs[FACT], refs[MXU], .003)
    return run, refs


@pytest.mark.parametrize("mode", WIDE_MXU)
def test_bf16_carrier(monkeypatch, mode):
    monkeypatch.setattr(moe, "_decode_stream", lambda *args, **kw: kw)
    bank = jax.ShapeDtypeStruct((1, 1, 1, 144, 2048), j.uint32)
    kw = moe.q4_fused_decode(j.ones((1, 1024)), (bank,), 0, mode=mode, q4_layout=layout(mode), k_chunk=1024)
    assert kw["integer"] is False and kw["q4_extra_bytes"] == (1024-256)*2048*2


@pytest.mark.parametrize("mode", MODES + WIDE_MXU)
@pytest.mark.parametrize("chunk", [256, 512, 1024])
def test_grouped_projection(projection, mode, chunk):
    run, refs = projection
    out = run(mode, chunk)
    if mode == "w4a16_mxu_pair_bf16":
        # Rounding the offset (bias - 16*scale) before cancellation can
        # exceed the serving gate. Bound the error of this ablation separately.
        check(out, refs[MXU], .025, .9997)
    elif mode in WIDE_MXU:
        check(out, refs[MXU], 2e-5 if mode.endswith("_f32") else .01)
    else:
        ref = MXU if mode == VEC else BYTE if layout(mode) == "byte_pair" else FACT
        check(out, refs[ref])

    def project(x, bank):
        return moe.q4_fused_decode(x, (bank,), 0, mode=mode, q4_layout=layout(mode), k_chunk=chunk)

    shape = jax.ShapeDtypeStruct
    module = lower_to_tpu_mlir(project, shape((64, 4096), j.float32),
                               shape((32, 3, 4, 144, 2048), j.uint32),
                               tpu_arch="v6e", vmem_limit_bytes=48 << 20)
    assert "@tpu_custom_call" in module


def test_uniform_centered_panel():
    rng = np.random.default_rng(38)
    words = rng.integers(2**32, size=(1, 1, 1, 144, 128), dtype=np.uint32)
    scale = 1/512
    words[..., 128:, :] = np.array([scale, -8*scale], np.float16).view(np.uint32)[0]
    bank = j.asarray(moe.pack_q4_split_pairs(words, 1024, "bf16_pair"))
    x = j.asarray(rng.normal(size=(4, 1024)), j.float32)

    def run(mode, **kw):
        return moe.q4_fused_decode(x, (bank,), 0, mode=mode, q4_layout="bf16_pair",
                                   k_chunk=1024, interpret=True, **kw)

    check(run(CENTER, uniform_symmetric_scale=scale), run(MXU))
    with pytest.raises(ValueError, match="centered"):
        run(VEC, uniform_symmetric_scale=scale)


@pytest.mark.parametrize("qk", [False, True])
def test_residual_drift(qk):
    # F=768 crosses the middle N tile, exercising the split-after path.
    spec = dec.DecodeSpec(3, 512, 4, 2, 128, 768, 1e6 if qk else 5e5, 1e-6 if qk else 1e-5, qk)
    rng = np.random.default_rng(83)
    norms = tuple(j.asarray(rng.uniform(.8, 1.2, (spec.layers, n)), j.float32) for n in spec.norm_widths)
    raw = [gaussian_bank(rng, spec.layers, n, k, 512, 256) for n, k in spec.projections]
    x = j.asarray(rng.normal(size=(4, 512)), j.float32)
    cache = j.asarray(rng.normal(size=(spec.layers, 2, 4, 2, 128, 128)), j.bfloat16)

    def run(mode, fusion, fused):
        weights = dec.DecodeWeights(norms, tuple(j.asarray(moe.pack_q4_split_pairs(a, 256, layout(mode)))
                                                 for a in raw))
        fn = dec.make_decode(spec, mode, trace=True, fusion=fusion, fuse_qkv_norm=fused,
                             k_chunk=512, interpret=True)
        (history, _), state = jax.jit(fn)(x, weights, 95, None, cache)
        np.testing.assert_array_equal(state[..., :95, :], cache[..., :95, :])
        np.testing.assert_array_equal(state[..., 96:, :], cache[..., 96:, :])
        return history, state[..., 95, :]

    ref, token = run(MXU, 0, False)
    for mode in WIDE_MXU:
        out, appended = run(mode, 3, True)
        assert np.isfinite(appended).all()
        for a, b in zip(out, ref):
            check(a, b, .01)
    byte, byte_token = run(BYTE, 0, False)
    for a, b in zip(byte, ref):
        check(a, b, .01)
    for fusion in (0, 2, 3):
        out, appended = run(VEC, fusion, True)
        check(out, ref)
        check(appended, token)
        out, appended = run(SPLIT+"_pipelined", fusion, True)
        check(out, byte, 5e-4)
        check(appended, byte_token, .003)


@pytest.mark.parametrize("spec", [dec.LLAMA3_8B, dec.QWEN3_8B])
@pytest.mark.parametrize("tn,tk", [(1024, 512), (2048, 1024), (4096, 1024)])
def test_fused_export(spec, tn, tk):
    shape = jax.ShapeDtypeStruct
    norms = tuple(shape((spec.layers, n), j.float32) for n in spec.norm_widths)
    banks = tuple(shape((spec.layers, n//math.gcd(n, tn), k//tk, dec.packed_panel_rows("q4_g64", tk),
                         math.gcd(n, tn)), j.uint32) for n, k in spec.projections)
    fn = dec.make_decode(spec, VEC, fuse_qkv_norm=True, fusion=3, k_chunk=tk,
                         backend="xla_folded_pmask")
    module = lower_to_tpu_mlir(fn, shape((64, 4096), j.float32), dec.DecodeWeights(norms, banks),
                               shape((), j.int32), shape((spec.layers, 2, 64, 8, 1, 1), j.float32),
                               shape((spec.layers, 2, 64, 8, 1024, 128), j.int8),
                               tpu_arch="v6e", vmem_limit_bytes=48 << 20)
    assert module.count("@tpu_custom_call") == 2
