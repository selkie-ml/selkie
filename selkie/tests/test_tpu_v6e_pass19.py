"""TPU v6e Pass 19 (v0.5.0) unit tests: 1A int4 ring unpack, 1B MoE DMA-4 & B<=4 routing,
2C Absorbed MLA, 2D Gemma-3 hd=256 finite-mask softcap, 2E Mamba-2 C=128 chunked SSD.
"""
from __future__ import annotations

from dataclasses import replace
from functools import partial

import numpy as np
import pytest

jax = pytest.importorskip("jax")
j = jax.numpy

from selkie.backends.tpu_pallas import q4_decode as dec
from selkie.backends.tpu_pallas.kernels import flash_attn_fp8_kv as flash
from selkie.backends.tpu_pallas.kernels import ragged_gmm_moe as moe
from selkie.backends.tpu_pallas.kernels.absorbed_mla import (
    absorbed_mla_attention,
    absorbed_mla_decode,
    quantize_mla_kv,
    unabsorbed_mha_reference,
)
from selkie.backends.tpu_pallas.kernels.gemma3_softcap_attn import (
    GEMMA3_DEFAULT_SOFTCAP,
    GEMMA3_FINITE_MASK_VALUE,
    gemma3_softcap_attention,
    gemma3_softcap_reference,
)
from selkie.backends.tpu_pallas.kernels.mamba2_ssd import (
    TRILLIUM_SSD_CHUNK_SIZE,
    mamba2_ssd_decode,
    mamba2_ssd_prefill,
    mamba2_ssd_recurrent,
)


def _parity(actual, expected):
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    assert np.isfinite(a).all(), "actual contains nonfinite values"
    assert np.isfinite(e).all(), "expected contains nonfinite values"
    diff = a - e
    max_abs = float(np.max(np.abs(diff)))
    rel_l2 = float(np.linalg.norm(diff.ravel()) / (np.linalg.norm(e.ravel()) + 1e-12))
    cos = float(np.sum(a * e) / (np.linalg.norm(a.ravel()) * np.linalg.norm(e.ravel()) + 1e-12))
    return max_abs, rel_l2, cos


# =====================================================================
# 2C: Absorbed MLA (DeepSeek-V2-Lite / V3)
# =====================================================================

@pytest.mark.parametrize("kv_dtype,min_cos_e2e", [("bf16", 0.9999), ("e5m2", 0.998)])
@pytest.mark.parametrize("pos", [None, 37, -1])
def test_absorbed_mla_parity_vs_unabsorbed_mha(kv_dtype, min_cos_e2e, pos):
    rng = np.random.default_rng(1901)
    b, h, s, d_nope, d_rope, d_c, d_v = 2, 4, 64, 32, 16, 64, 32
    q_nope = j.asarray(rng.normal(0, 0.5, (b, h, d_nope)), j.bfloat16)
    q_rope = j.asarray(rng.normal(0, 0.5, (b, h, d_rope)), j.bfloat16)
    c_kv = j.asarray(rng.normal(0, 0.5, (b, s, d_c)), j.bfloat16)
    k_pe = j.asarray(rng.normal(0, 0.5, (b, s, d_rope)), j.bfloat16)
    w_uk = j.asarray(rng.normal(0, d_c ** -0.5, (h, d_nope, d_c)), j.bfloat16)
    w_uv = j.asarray(rng.normal(0, d_c ** -0.5, (h, d_c, d_v)), j.bfloat16)

    c_q, pe_q, c_sc, pe_sc = quantize_mla_kv(c_kv, k_pe, dtype=kv_dtype)
    if pos == 37:
        # Poison tail slots beyond pos to verify zero 0*NaN leakage.
        c_q_in = c_q.at[:, 38:, :].set(j.asarray(np.nan, c_q.dtype))
        pe_q_in = pe_q.at[:, 38:, :].set(j.asarray(np.nan, pe_q.dtype))
    else:
        c_q_in, pe_q_in = c_q, pe_q

    pos_arg = None if pos is None else j.int32(pos)
    out = jax.jit(absorbed_mla_decode)(
        q_nope, q_rope, c_q_in, pe_q_in, w_uk, w_uv,
        pos=pos_arg, c_scale=c_sc, pe_scale=pe_sc,
    )
    assert np.isfinite(np.asarray(out)).all()
    if pos == -1:
        np.testing.assert_array_equal(np.asarray(out), 0.0)
        return

    # 1. Exact absorption equivalence on identical quantized cache (cos >= 0.9999)
    ref_quant = unabsorbed_mha_reference(
        q_nope, q_rope, c_q, pe_q, w_uk, w_uv,
        pos=pos_arg, c_scale=c_sc, pe_scale=pe_sc,
    )
    _, _, cos_abs = _parity(out, ref_quant)
    assert cos_abs >= 0.9999, f"MLA absorption {kv_dtype} pos={pos} cos={cos_abs} < 0.9999"

    # 2. End-to-end quantization parity against unquantized BF16 reference
    ref_e2e = unabsorbed_mha_reference(q_nope, q_rope, c_kv, k_pe, w_uk, w_uv, pos=pos_arg)
    _, _, cos_e2e = _parity(out, ref_e2e)
    assert cos_e2e >= min_cos_e2e, f"MLA e2e {kv_dtype} pos={pos} cos={cos_e2e} < {min_cos_e2e}"


def test_absorbed_mla_validation():
    z = j.zeros((2, 4, 16), j.bfloat16)
    with pytest.raises(ValueError, match="unsupported MLA KV dtype"):
        quantize_mla_kv(z, z, dtype="int4")
    with pytest.raises(ValueError, match="inconsistent"):
        absorbed_mla_attention(z, z, j.zeros((2, 8, 32), j.bfloat16), j.zeros((2, 8, 16), j.bfloat16))


# =====================================================================
# 2D: Gemma-3 head_dim=256 Soft-Cap Attention w/ Finite -1e9 Mask Guard
# =====================================================================

@pytest.mark.parametrize("seq_len", [64, 1024])
@pytest.mark.parametrize("softcap", [GEMMA3_DEFAULT_SOFTCAP, None])
def test_gemma3_softcap_prefill_finite_guard(seq_len, softcap):
    # S=1024 directly exercises rows >= 512 where JAX 0.11.2 / XLA TPU v6e
    # produced silent NaNs under -inf masking!
    rng = np.random.default_rng(1902)
    b, kv, g, d = 1, 2, 2, 256
    q = j.asarray(rng.normal(0, 1.0, (b, kv, g, seq_len, d)), j.bfloat16)
    k = j.asarray(rng.normal(0, 1.0, (b, kv, seq_len, d)), j.bfloat16)
    v = j.asarray(rng.normal(0, 1.0, (b, kv, seq_len, d)), j.bfloat16)

    out = jax.jit(partial(gemma3_softcap_attention, softcap=softcap, causal=True))(q, k, v)
    assert out.shape == q.shape
    assert np.isfinite(np.asarray(out)).all(), f"NaN/Inf detected at S={seq_len}, softcap={softcap}"
    if seq_len <= 64:
        ref = gemma3_softcap_reference(q, k, v, softcap=softcap, causal=True)
        max_abs, rel_l2, cos = _parity(out, ref)
        assert cos >= 0.9999 and rel_l2 <= 5e-3, (max_abs, rel_l2, cos)


@pytest.mark.parametrize("kv_dtype", [j.bfloat16, j.float8_e5m2])
def test_gemma3_softcap_decode_window_and_poison(kv_dtype):
    rng = np.random.default_rng(1903)
    b, kv, g, s, d = 2, 2, 4, 64, 256
    q = j.asarray(rng.normal(0, 1.0, (b, kv * g, 1, d)), j.bfloat16)
    k = j.asarray(rng.normal(0, 1.0, (b, kv, s, d)), kv_dtype)
    v = j.asarray(rng.normal(0, 1.0, (b, kv, s, d)), kv_dtype)
    # Poison inactive tail beyond pos=31
    k_poison = k.at[:, :, 32:, :].set(j.asarray(np.nan, kv_dtype))
    v_poison = v.at[:, :, 32:, :].set(j.asarray(np.nan, kv_dtype))

    out = jax.jit(partial(gemma3_softcap_attention, softcap=50.0, causal=True, window_size=16))(
        q, k_poison, v_poison, pos=j.int32(31),
    )
    ref = gemma3_softcap_reference(q, k, v, softcap=50.0, causal=True, window_size=16, pos=j.int32(31))
    assert np.isfinite(np.asarray(out)).all()
    _, rel_l2, cos = _parity(out, ref)
    assert cos >= 0.9999 and rel_l2 <= 5e-3

    # Empty prefix (pos=-1) must return exact zeros even with an all-true explicit mask.
    all_true = j.ones((1, s), j.bool_)
    empty = jax.jit(partial(gemma3_softcap_attention, softcap=50.0, causal=True))(
        q, k_poison, v_poison, mask=all_true, pos=j.int32(-1),
    )
    np.testing.assert_array_equal(np.asarray(empty), 0.0)

    # Per-token dequant scales must scale K/V directly rather than folding into Q/out.
    ks_tok = j.asarray(rng.uniform(0.5, 1.5, (b, kv, s, 1)), j.float32)
    vs_tok = j.asarray(rng.uniform(0.5, 1.5, (b, kv, s, 1)), j.float32)
    out_sc = jax.jit(partial(gemma3_softcap_attention, softcap=50.0, causal=False))(
        q, k, v, k_scale=ks_tok, v_scale=vs_tok,
    )
    ref_sc = gemma3_softcap_reference(q, k, v, softcap=50.0, causal=False, k_scale=ks_tok, v_scale=vs_tok)
    _, rel_sc, cos_sc = _parity(out_sc, ref_sc)
    assert cos_sc >= 0.9999 and rel_sc <= 5e-3, (rel_sc, cos_sc)
    assert GEMMA3_FINITE_MASK_VALUE == -1e9


# =====================================================================
# 2E: Mamba-2 Trillium C=128 Chunked SSD Prefill & O(1) Decode
# =====================================================================

@pytest.mark.parametrize("seq_len", [128, 256, 173])
@pytest.mark.parametrize("h_bc", [8, 2])
def test_mamba2_ssd_prefill_c128_vs_recurrent(seq_len, h_bc):
    assert TRILLIUM_SSD_CHUNK_SIZE == 128
    rng = np.random.default_rng(1904)
    b, h, p, n = 2, 8, 32, 64
    x = j.asarray(rng.normal(0, 0.5, (b, seq_len, h, p)), j.bfloat16)
    b_mat = j.asarray(rng.normal(0, n ** -0.5, (b, seq_len, h_bc, n)), j.bfloat16)
    c_mat = j.asarray(rng.normal(0, n ** -0.5, (b, seq_len, h_bc, n)), j.bfloat16)
    log_a = j.asarray(-rng.uniform(0.01, 0.08, (b, seq_len, h)), j.float32)
    init_state = j.asarray(rng.normal(0, 0.2, (b, h, p, n)), j.float32)

    y_ref, st_ref = mamba2_ssd_recurrent(x, b_mat, c_mat, log_a, initial_state=init_state)
    y_c128, st_c128 = jax.jit(partial(mamba2_ssd_prefill, chunk_size=128, bf16_mxu=True))(
        x, b_mat, c_mat, log_a, initial_state=init_state,
    )
    _, rel_y, cos_y = _parity(y_c128, y_ref)
    _, rel_s, cos_s = _parity(st_c128, st_ref)
    assert cos_y >= 0.9999 and rel_y <= 5e-3, (rel_y, cos_y)
    assert cos_s >= 0.9999 and rel_s <= 5e-3, (rel_s, cos_s)


@pytest.mark.parametrize("state_dtype", [j.bfloat16, j.float32])
def test_mamba2_ssd_decode_matches_recurrent(state_dtype):
    rng = np.random.default_rng(1905)
    b, h, p, n = 4, 8, 32, 64
    state = j.asarray(rng.normal(0, 0.3, (b, h, p, n)), state_dtype)
    x = j.asarray(rng.normal(0, 0.5, (b, 4, h, p)), j.bfloat16)
    b_mat = j.asarray(rng.normal(0, n ** -0.5, (b, 4, 2, n)), j.bfloat16)
    c_mat = j.asarray(rng.normal(0, n ** -0.5, (b, 4, 2, n)), j.bfloat16)
    log_a = j.asarray(-rng.uniform(0.01, 0.1, (b, 4, h)), j.float32)

    y_ref, st_ref = mamba2_ssd_recurrent(x, b_mat, c_mat, log_a, initial_state=state.astype(j.float32))
    cur = state
    ys = []
    step_fn = jax.jit(mamba2_ssd_decode)
    for t in range(4):
        yt, cur = step_fn(cur, x[:, t], b_mat[:, t], c_mat[:, t], log_a[:, t])
        assert cur.dtype == state_dtype
        ys.append(yt)
    y_dec = j.stack(ys, axis=1)
    min_cos = 0.9999 if state_dtype == j.float32 else 0.999
    _, _, cos_y = _parity(y_dec, y_ref)
    _, _, cos_s = _parity(cur, st_ref)
    assert cos_y >= min_cos and cos_s >= min_cos


# =====================================================================
# 1A: int4_g64 + fwht Ring Attention Fast BF16-Pair Unpack Parity
# =====================================================================

@pytest.mark.parametrize("fwht", [False, True])
@pytest.mark.parametrize("pos", [1023, 517, -1])
def test_int4_ring_bf16_pair_unpack_parity(fwht, pos):
    rng = np.random.default_rng(1907 + int(fwht) * 10 + (pos if pos >= 0 else 99))
    b, h, g, s, d = 1, 2, 4, 1024, 128
    kv = j.asarray(rng.normal(0, 0.7, (1, 2, b, h, s, d)), j.float32)
    q = j.asarray(rng.normal(0, 0.7, (b, h, g, d)), j.float32)
    cache = flash.quantize_kv_int4_g64(kv, fwht_b64=fwht)
    if 0 <= pos < s - 1:
        # Poison tail slots beyond pos to verify causal masking in pair order.
        bad_scales = cache.scales.at[..., (pos + 1) % 8, (pos + 1) // 8:].set(j.bfloat16(np.nan))
        cache_test = flash.PackedInt4KvCache(cache.codes, bad_scales)
    else:
        cache_test = cache

    pos_arg = pos if pos == s - 1 else j.int32(pos)
    out = dec.decode_attention(
        q, cache_test, pos_arg, backend="v6e_batch_ring_decode",
        layer_idx=0, fwht_b64=fwht, interpret=True,
    )
    assert np.isfinite(np.asarray(out)).all()
    if pos == -1:
        np.testing.assert_array_equal(np.asarray(out), 0.0)
        return

    ref = dec.decode_attention(
        q, cache, pos_arg, backend="xla_dequant_ref",
        layer_idx=0, fwht_b64=fwht,
    )
    max_abs, rel_l2, cos = _parity(out, ref)
    assert max_abs <= 1e-2 and rel_l2 <= 5e-3 and cos >= 0.9999, (max_abs, rel_l2, cos)


# =====================================================================
# 1B: Direct B <= 4 Routing + Staggered DMA-4 Two-Stage MoE + moe_workers
# =====================================================================

@pytest.mark.parametrize("b", [1, 2, 4])
def test_direct_small_batch_routing_bit_exact(b):
    rng = np.random.default_rng(1906 + b)
    experts, top_k = 128, 8
    # Include duplicate expert IDs and edge cases (including > 8 routes to one expert)
    ids = rng.integers(0, experts, size=(b, top_k), dtype=np.int32)
    ids[0, 1] = ids[0, 0]
    if b >= 2:
        ids[1, 0] = ids[0, 0]
    safe = j.asarray(ids)
    c_tot, c_own, c_beg, c_end, c_pos, c_cap = moe._compact_routes(safe, experts, by_expert=True)
    d_tot, d_own, d_beg, d_end, d_pos, d_cap = moe._direct_routes(safe, experts)
    assert int(d_tot[0]) == int(c_tot[0])
    assert d_cap == c_cap
    n_act = int(d_tot[0])
    assert set(np.asarray(d_own[:n_act]).tolist()) == set(np.asarray(c_own[:n_act]).tolist())
    pos_np = np.asarray(d_pos)
    assert np.unique(pos_np).size == safe.size
    for e_id, p_val in zip(ids.ravel(), pos_np):
        chunk = p_val // 8
        matches = [i for i in range(n_act) if int(d_beg[i]) <= chunk < int(d_end[i])]
        assert len(matches) == 1 and int(d_own[matches[0]]) == int(e_id)

    # Also test extreme skew: all routes hitting a single expert (> 8 rows for B >= 2)
    skew = j.full((b, top_k), 7, j.int32)
    s_tot, s_own, s_beg, s_end, s_pos, s_cap = moe._direct_routes(skew, experts)
    assert int(s_tot[0]) == 1 and int(s_own[0]) == 7
    assert int(s_beg[0]) == 0 and int(s_end[0]) == (b * top_k + 7) // 8
    np.testing.assert_array_equal(np.asarray(s_pos), np.arange(b * top_k, dtype=np.int32))


def _small_packed_moe_weights(e=8, d=512, f=256, group=128):
    rng = np.random.default_rng(1908)
    def make_q4(n_out, k_in):
        w = rng.normal(0, 0.3 / k_in ** 0.5, (e, n_out, k_in // group, group)).astype(np.float32)
        bias = w.min(-1).astype(np.float16)
        scale = ((w.max(-1) - bias) / 15.0).astype(np.float16)
        q = np.rint((w - bias[..., None]) / np.maximum(scale[..., None], 1e-6)).clip(0, 15).astype(np.uint32)
        words = np.bitwise_or.reduce(q.reshape(e, n_out, -1, 8) << (4 * np.arange(8, dtype=np.uint32)), -1)
        return (words, scale, bias)
    gu = make_q4(2 * f, d)
    dn = make_q4(d, f)
    w = moe.pack_moe_weights_tpu(gu, dn, arch="v6e", tile_n=f, tile_k=d, group_size=group,
                                 fuse_multitile=True, q4_layout="byte_pair")
    return jax.tree.map(j.asarray, w)


@pytest.mark.parametrize("b,workers", [(1, 1), (4, 1), (16, 4)])
def test_two_stage_moe_staggered_dma4_and_direct_routes_parity(b, workers):
    w = _small_packed_moe_weights(e=8, d=512, f=256, group=128)
    rng = np.random.default_rng(1909 + b)
    x = j.asarray(rng.normal(0, 0.5, (b, 512)), j.float32)
    ids = j.asarray(rng.integers(0, 8, size=(b, 4)), j.int32).at[0, 1].set(0).at[0, 0].set(0)
    probs = j.asarray(rng.uniform(0.1, 1.0, size=(b, 4)), j.float32)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    mode = dec.recommended_dense_q4_mode(b, layout="byte_pair")

    ref = moe.ragged_gmm_moe(x, w, ids, probs, compact_routes=True, q4_decode=mode,
                             two_stage_moe=False, interpret=True)
    out = moe.ragged_gmm_moe(x, w, ids, probs, compact_routes=True, q4_decode=mode,
                             two_stage_moe=True, dma_slots=4, moe_workers=workers, interpret=True)
    max_abs, rel_l2, cos = _parity(out, ref)
    assert max_abs <= 1e-5 and cos >= 0.99999, (max_abs, rel_l2, cos)


def test_recommended_moe_workers_policy():
    assert dec.recommended_moe_workers(1) == 1
    assert dec.recommended_moe_workers(4) == 1
    assert dec.recommended_moe_workers(16) == 4
    assert dec.recommended_moe_workers(64) == 1
    assert dec.recommended_moe_workers(16, arch="v5e") == 1
    with pytest.raises(ValueError):
        dec.recommended_moe_workers(0)
    with pytest.raises(ValueError):
        dec.recommended_moe_workers(65)

