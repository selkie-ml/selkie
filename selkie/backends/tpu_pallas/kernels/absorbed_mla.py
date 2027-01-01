"""Absorbed Multi-Head Latent Attention (DeepSeek-V2/V3) for TPU v6e.

Compresses KV traffic by absorbing W_UK into the query and W_UV into the
attention output, operating directly on the shared [B, S, D_c] latent cache
and [B, S, D_rope] positional key cache (bf16 or float8_e5m2).
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import lax

__all__ = (
    "MLA_SUPPORTED_KV_DTYPES",
    "quantize_mla_kv",
    "absorbed_mla_attention",
    "absorbed_mla_decode",
    "unabsorbed_mha_reference",
)

MLA_SUPPORTED_KV_DTYPES = (jnp.bfloat16, jnp.float8_e5m2)
_DTYPE_MAP = {
    "bf16": jnp.bfloat16,
    "bfloat16": jnp.bfloat16,
    "e5m2": jnp.float8_e5m2,
    "float8_e5m2": jnp.float8_e5m2,
}
_E5M2_MAX = 57344.0


def _resolve_mla_dtype(dtype):
    if isinstance(dtype, str):
        if dtype in _DTYPE_MAP:
            return _DTYPE_MAP[dtype]
    else:
        dt = jnp.dtype(dtype).type
        if dt in MLA_SUPPORTED_KV_DTYPES:
            return dt
    raise ValueError(f"unsupported MLA KV dtype {dtype!r}; expected bf16 or float8_e5m2")


def _einsum_f32(expr, *arrays):
    if jax.default_backend() == "cpu":
        # XLA CPU DotThunk does not implement batched BF16 x BF16 -> F32;
        # preserve BF16 input quantization while contracting in FP32 on CPU.
        return jnp.einsum(
            expr,
            *(a.astype(jnp.bfloat16).astype(jnp.float32) for a in arrays),
            precision=lax.Precision.DEFAULT,
            preferred_element_type=jnp.float32,
        )
    return jnp.einsum(
        expr,
        *arrays,
        precision=lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )


def quantize_mla_kv(c_kv, k_pe, *, dtype="e5m2"):
    """Encode shared MLA latent cache [B, S, D_c] and RoPE key [B, S, D_rope].

    Returns (c_q, pe_q, c_scale, pe_scale). For bf16, scales are None and arrays
    are cast directly. For float8_e5m2, per-batch scalar scales preserve full
    dynamic range with zero per-token metadata overhead.
    """
    dt = _resolve_mla_dtype(dtype)
    c_kv, k_pe = jnp.asarray(c_kv), jnp.asarray(k_pe)
    if c_kv.ndim != 3 or k_pe.ndim != 3 or c_kv.shape[:2] != k_pe.shape[:2]:
        raise ValueError("expected c_kv [B, S, D_c] and k_pe [B, S, D_rope] with matching (B, S)")
    if min(c_kv.shape) <= 0 or k_pe.shape[-1] <= 0:
        raise ValueError("MLA cache dimensions must be positive")
    if dt == jnp.bfloat16:
        return c_kv.astype(jnp.bfloat16), k_pe.astype(jnp.bfloat16), None, None

    def _encode_e5m2(x):
        x32 = x.astype(jnp.float32)
        peak = jnp.max(jnp.abs(x32), axis=(1, 2), keepdims=True)
        scale = jnp.where(peak > 0.0, peak / _E5M2_MAX, 1.0).astype(jnp.float32)
        q = jnp.clip(x32 / scale, -_E5M2_MAX, _E5M2_MAX).astype(jnp.float8_e5m2)
        return q, scale[:, 0, 0]

    c_q, c_scale = _encode_e5m2(c_kv)
    pe_q, pe_scale = _encode_e5m2(k_pe)
    return c_q, pe_q, c_scale, pe_scale


def _validate_scale(scale_arr, batch, name):
    if scale_arr is None:
        return None
    s = jnp.asarray(scale_arr, jnp.float32)
    if s.ndim == 0:
        return jnp.broadcast_to(s, (batch,))
    if s.shape == (batch,):
        return s
    raise ValueError(f"{name} must be scalar or shape ({batch},)")


def _live_mask(pos, batch, seq_len):
    if pos is None:
        return None
    p = jnp.asarray(pos, jnp.int32)
    if p.ndim == 0:
        return (jnp.arange(seq_len, dtype=jnp.int32)[None, :] <= p)
    if p.shape == (batch,):
        return (jnp.arange(seq_len, dtype=jnp.int32)[None, :] <= p[:, None])
    raise ValueError(f"pos must be scalar or shape ({batch},)")


def absorbed_mla_attention(q_absorbed, q_rope, c_kv, k_pe, *, pos=None,
                           c_scale=None, pe_scale=None, scale=None):
    """Run absorbed MLA attention directly on compressed latent cache [B, S, D_c].

    Args:
        q_absorbed: [B, H, D_c] (already projected by W_UK).
        q_rope: [B, H, D_rope].
        c_kv: [B, S, D_c] in bf16 or float8_e5m2.
        k_pe: [B, S, D_rope] in bf16 or float8_e5m2.
        pos: optional inclusive prefix position (scalar or [B] int32).
        c_scale: optional per-batch FP32 scale for c_kv (None implies 1.0).
        pe_scale: optional per-batch FP32 scale for k_pe (None implies 1.0).
        scale: optional attention logit scale (default 1/sqrt(D_qk), pass explicitly
               when D_nope differs from D_c).
    Returns:
        FP32 latent context [B, H, D_c].
    """
    q_absorbed, q_rope = jnp.asarray(q_absorbed), jnp.asarray(q_rope)
    c_kv, k_pe = jnp.asarray(c_kv), jnp.asarray(k_pe)
    if (q_absorbed.ndim != 3 or q_rope.ndim != 3 or c_kv.ndim != 3 or k_pe.ndim != 3):
        raise ValueError("expected rank-3 tensors q_absorbed, q_rope, c_kv, k_pe")
    b, h, d_c = q_absorbed.shape
    _, _, d_rope = q_rope.shape
    _, s, c_dim = c_kv.shape
    if (min(b, h, d_c, d_rope, s) <= 0
            or q_rope.shape[:2] != (b, h)
            or c_kv.shape != (b, s, d_c)
            or k_pe.shape != (b, s, d_rope)):
        raise ValueError("inconsistent absorbed MLA tensor shapes")
    if c_kv.dtype not in MLA_SUPPORTED_KV_DTYPES or k_pe.dtype not in MLA_SUPPORTED_KV_DTYPES:
        raise ValueError("c_kv and k_pe must be bfloat16 or float8_e5m2")
    cs = _validate_scale(c_scale, b, "c_scale")
    ps = _validate_scale(pe_scale, b, "pe_scale")
    inv_sqrt = float(1.0 / math.sqrt(d_c + d_rope)) if scale is None else float(scale)
    if not math.isfinite(inv_sqrt) or inv_sqrt <= 0.0:
        raise ValueError("scale must be a finite positive float")

    bf = jnp.bfloat16
    qa = q_absorbed.astype(jnp.float32) * inv_sqrt
    qr = q_rope.astype(jnp.float32) * inv_sqrt
    if cs is not None:
        qa = qa * cs[:, None, None]
    if ps is not None:
        qr = qr * ps[:, None, None]

    c_bf = c_kv.astype(bf)
    pe_bf = k_pe.astype(bf)
    live = _live_mask(pos, b, s)
    if live is not None:
        # Guard against uninitialized NaN/Inf tail slots in the KV cache.
        c_bf = jnp.where(live[:, :, None], c_bf, bf(0))
        pe_bf = jnp.where(live[:, :, None], pe_bf, bf(0))

    logits = _einsum_f32("bhc,bsc->bhs", qa.astype(bf), c_bf)
    logits = logits + _einsum_f32("bhd,bsd->bhs", qr.astype(bf), pe_bf)

    if live is not None:
        live_h = live[:, None, :]
        # Compute live-only maximum so extreme valid logits (< -1e9) are never
        # dominated by the mask sentinel, and handle empty prefixes cleanly.
        masked = jnp.where(live_h, logits, -jnp.inf)
        origin = jnp.max(masked, axis=-1, keepdims=True)
        origin = jnp.where(jnp.isfinite(origin), origin, jnp.float32(0.0))
        weights = jnp.where(live_h, jnp.exp(masked - origin), jnp.float32(0.0))
        denom = jnp.sum(weights, axis=-1, keepdims=True)
        prob = weights / jnp.where(denom > 0.0, denom, jnp.float32(1.0))
    else:
        prob = jax.nn.softmax(logits, axis=-1)

    latent = _einsum_f32("bhs,bsc->bhc", prob.astype(bf), c_bf)
    if cs is not None:
        latent = latent * cs[:, None, None]
    return latent


def absorbed_mla_decode(q_nope, q_rope, c_kv, k_pe, w_uk, w_uv, *, pos=None,
                        c_scale=None, pe_scale=None, scale=None):
    """End-to-end absorbed MLA decode: W_UK absorption -> latent attn -> W_UV projection.

    Args:
        q_nope: [B, H, D_nope].
        q_rope: [B, H, D_rope].
        c_kv: [B, S, D_c] (bf16 or float8_e5m2).
        k_pe: [B, S, D_rope] (bf16 or float8_e5m2).
        w_uk: [H, D_nope, D_c] up-projection weights for K_nope.
        w_uv: [H, D_c, D_v] up-projection weights for V.
        pos: optional inclusive prefix position (scalar or [B] int32).
        c_scale, pe_scale: optional per-batch FP32 scales for float8_e5m2 KV.
        scale: optional logit scale (default 1 / sqrt(D_nope + D_rope)).
    Returns:
        FP32 attention output [B, H, D_v].
    """
    q_nope, q_rope = jnp.asarray(q_nope), jnp.asarray(q_rope)
    w_uk, w_uv = jnp.asarray(w_uk), jnp.asarray(w_uv)
    if q_nope.ndim != 3 or w_uk.ndim != 3 or w_uv.ndim != 3:
        raise ValueError("expected rank-3 q_nope [B,H,D_nope], w_uk [H,D_nope,D_c], w_uv [H,D_c,D_v]")
    b, h, d_nope = q_nope.shape
    _, _, d_rope = q_rope.shape
    if w_uk.shape[:2] != (h, d_nope) or w_uv.shape[:2] != (h, w_uk.shape[2]):
        raise ValueError("w_uk or w_uv shape mismatch with q_nope")
    inv_sqrt = float(1.0 / math.sqrt(d_nope + d_rope)) if scale is None else float(scale)
    bf = jnp.bfloat16
    q_abs = _einsum_f32("bhd,hdc->bhc", q_nope.astype(bf), w_uk.astype(bf)).astype(bf)
    latent = absorbed_mla_attention(
        q_abs, q_rope, c_kv, k_pe,
        pos=pos, c_scale=c_scale, pe_scale=pe_scale, scale=inv_sqrt,
    )
    return _einsum_f32("bhc,hcv->bhv", latent.astype(bf), w_uv.astype(bf))


def unabsorbed_mha_reference(q_nope, q_rope, c_kv, k_pe, w_uk, w_uv, *,
                             pos=None, c_scale=None, pe_scale=None, scale=None):
    """Exact FP32 unabsorbed MHA reference oracle for MLA parity verification."""
    q_nope, q_rope = jnp.asarray(q_nope, jnp.float32), jnp.asarray(q_rope, jnp.float32)
    c_kv, k_pe = jnp.asarray(c_kv, jnp.float32), jnp.asarray(k_pe, jnp.float32)
    w_uk, w_uv = jnp.asarray(w_uk, jnp.float32), jnp.asarray(w_uv, jnp.float32)
    b, h, d_nope = q_nope.shape
    _, s, _ = c_kv.shape
    d_rope = q_rope.shape[-1]
    cs = _validate_scale(c_scale, b, "c_scale")
    ps = _validate_scale(pe_scale, b, "pe_scale")
    if cs is not None:
        c_kv = c_kv * cs[:, None, None]
    if ps is not None:
        k_pe = k_pe * ps[:, None, None]
    inv_sqrt = float(1.0 / math.sqrt(d_nope + d_rope)) if scale is None else float(scale)
    live = _live_mask(pos, b, s)
    if live is not None:
        c_kv = jnp.where(live[:, :, None], c_kv, jnp.float32(0.0))
        k_pe = jnp.where(live[:, :, None], k_pe, jnp.float32(0.0))
    prec = lax.Precision.HIGHEST
    k_nope = jnp.einsum("bsc,hdc->bhsd", c_kv, w_uk, precision=prec)
    k_full = jnp.concatenate((k_nope, jnp.broadcast_to(k_pe[:, None], (b, h, s, d_rope))), axis=-1)
    q_full = jnp.concatenate((q_nope, q_rope), axis=-1)
    v_full = jnp.einsum("bsc,hcv->bhsv", c_kv, w_uv, precision=prec)
    logits = jnp.einsum("bhd,bhsd->bhs", q_full, k_full, precision=prec) * inv_sqrt
    if live is not None:
        live_h = live[:, None, :]
        logits = jnp.where(live_h, logits, -jnp.inf)
        origin = jnp.max(logits, axis=-1, keepdims=True)
        origin = jnp.where(jnp.isfinite(origin), origin, jnp.float32(0.0))
        w = jnp.where(live_h, jnp.exp(logits - origin), jnp.float32(0.0))
        denom = jnp.sum(w, axis=-1, keepdims=True)
        p = w / jnp.where(denom > 0.0, denom, jnp.float32(1.0))
    else:
        p = jax.nn.softmax(logits, axis=-1)
    return jnp.einsum("bhs,bhsv->bhv", p, v_full, precision=prec)
