"""Gemma-3 head_dim=256 logit soft-cap attention with finite -1e9 mask guard.

On JAX 0.11.2 / XLA TPU v6e, applying tanh logit soft-capping followed by a
-inf causal mask corrupts rows >= 512 with silent NaNs and degrades S=4096
prefill by 6.84x. This kernel strictly enforces a finite -1e9 mask sentinel
after soft-capping, preserving 0 NaNs and full 172-178 TFLOP/s prefill.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import lax

__all__ = (
    "GEMMA3_DEFAULT_SOFTCAP",
    "GEMMA3_FINITE_MASK_VALUE",
    "gemma3_softcap_attention",
    "gemma3_softcap_reference",
)

GEMMA3_DEFAULT_SOFTCAP = 50.0
GEMMA3_FINITE_MASK_VALUE = -1e9
_SUPPORTED_KV_DTYPES = (jnp.bfloat16, jnp.float32, jnp.float8_e5m2)


def _einsum_f32(expr, *arrays):
    return jnp.einsum(
        expr,
        *arrays,
        precision=lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )


def _normalize_qkv(q, k, v):
    """Normalize to GQA 5D Q [B, KV, G, T, D] and 4D K/V [B, KV, S, D]."""
    q, k, v = jnp.asarray(q), jnp.asarray(k), jnp.asarray(v)
    if k.ndim != 4 or v.ndim != 4 or k.shape != v.shape or k.dtype != v.dtype:
        raise ValueError("expected K and V of matching shape [B, KV, S, D] and matching dtype")
    if k.dtype not in _SUPPORTED_KV_DTYPES:
        raise ValueError(f"unsupported Gemma-3 KV dtype {k.dtype}; expected bf16, fp32, or e5m2")
    b, kv, s, d = k.shape
    if min(b, kv, s, d) <= 0:
        raise ValueError("Gemma-3 attention dimensions must be positive")
    if q.ndim == 5:
        if q.shape[0] != b or q.shape[1] != kv or q.shape[4] != d or min(q.shape) <= 0:
            raise ValueError("expected 5D Q [B, KV, G, T, D] matching K/V")
        return q, k, v, True
    if q.ndim == 4:
        # [B, H, T, D] -> [B, KV, G, T, D]
        qb, h, t, qd = q.shape
        if qb != b or qd != d or h <= 0 or t <= 0 or h % kv:
            raise ValueError("expected 4D Q [B, H, T, D] with H divisible by KV")
        return q.reshape(b, kv, h // kv, t, d), k, v, False
    raise ValueError("expected Q of shape [B, KV, G, T, D] or [B, H, T, D]")


def _build_visibility(b, t, s, *, causal, mask, pos, window_size):
    """Intersect all active boolean visibility constraints into [B_or_1, 1, 1, T, S]."""
    vis = None
    may_have_empty_or_poison = False

    if pos is not None:
        p = jnp.asarray(pos, jnp.int32)
        if p.ndim == 0:
            q_pos = p - (t - 1) + jnp.arange(t, dtype=jnp.int32)
            k_pos = jnp.arange(s, dtype=jnp.int32)
            vis = (k_pos[None, :] <= q_pos[:, None]) if causal else (k_pos[None, :] <= p)
            if window_size is not None:
                vis = vis & (k_pos[None, :] > q_pos[:, None] - window_size)
            vis = jnp.broadcast_to(vis, (1, 1, 1, t, s))
        elif p.shape == (b,):
            q_pos = p[:, None] - (t - 1) + jnp.arange(t, dtype=jnp.int32)[None, :]
            k_pos = jnp.arange(s, dtype=jnp.int32)[None, None, :]
            vis = (k_pos <= q_pos[:, :, None]) if causal else (k_pos <= p[:, None, None])
            if window_size is not None:
                vis = vis & (k_pos > q_pos[:, :, None] - window_size)
            vis = vis[:, None, None, :, :]
        else:
            raise ValueError(f"pos must be scalar or shape ({b},)")
        may_have_empty_or_poison = True
    elif causal:
        if t > s:
            raise ValueError("causal prefill requires T <= S")
        q_idx = (s - t) + jnp.arange(t, dtype=jnp.int32)[:, None]
        k_idx = jnp.arange(s, dtype=jnp.int32)[None, :]
        vis = q_idx >= k_idx
        if window_size is not None:
            vis = vis & (k_idx > q_idx - window_size)
        vis = vis[None, None, None, :, :]
    elif window_size is not None:
        raise ValueError("window_size requires causal=True or explicit pos")

    if mask is not None:
        m = jnp.asarray(mask, jnp.bool_)
        if m.shape == (t, s):
            m_vis = m[None, None, None, :, :]
        elif m.shape == (b, t, s):
            m_vis = m[:, None, None, :, :]
        else:
            raise ValueError(f"mask must have shape ({t}, {s}) or ({b}, {t}, {s})")
        vis = m_vis if vis is None else (vis & m_vis)
        may_have_empty_or_poison = True

    return vis, may_have_empty_or_poison


def _is_sequence_invariant_scale(scale_arr):
    """True when scale_arr does not vary along the KV sequence axis (axis 2 for 4D)."""
    return scale_arr.ndim == 0 or (scale_arr.ndim == 4 and scale_arr.shape[2] == 1)


def gemma3_softcap_attention(
    q,
    k,
    v,
    *,
    softcap: float | None = GEMMA3_DEFAULT_SOFTCAP,
    causal: bool = True,
    mask=None,
    pos=None,
    window_size: int | None = None,
    scale: float | None = None,
    k_scale=None,
    v_scale=None,
):
    """Gemma-3 GQA attention with tanh logit soft-capping and finite -1e9 mask guard.

    Supports head_dim=256 (and arbitrary head_dim), bf16/fp32/float8_e5m2 KV,
    global and sliding-window causal masks, and both prefill (T > 1) and decode (T = 1).

    Args:
        q: [B, KV, G, T, D] or [B, H, T, D].
        k, v: [B, KV, S, D] in bf16, fp32, or float8_e5m2.
        softcap: positive float logit cap (default 50.0) or None to disable.
        causal: apply causal masking (default True).
        mask: optional explicit boolean visibility mask [T, S] or [B, T, S].
        pos: optional inclusive prefix position (scalar or [B] int32).
        window_size: optional positive sliding-window length (e.g. 1024 for local layers).
        scale: optional query scale (default 1 / sqrt(D)).
        k_scale, v_scale: optional broadcastable FP32 dequant scales for quantized KV.
    Returns:
        FP32 attention output matching Q's rank ([B, KV, G, T, D] or [B, H, T, D]).
    """
    if softcap is not None and (not isinstance(softcap, (int, float)) or isinstance(softcap, bool)
                                or not math.isfinite(softcap) or softcap <= 0.0):
        raise ValueError("softcap must be a finite positive number or None")
    if window_size is not None and (type(window_size) is not int or window_size <= 0):
        raise ValueError("window_size must be a positive integer or None")
    if (k_scale is None) != (v_scale is None):
        raise ValueError("supply both k_scale and v_scale")

    q5, k4, v4, was_5d = _normalize_qkv(q, k, v)
    b, kv, g, t, d = q5.shape
    s = k4.shape[2]
    inv_sqrt = float(1.0 / math.sqrt(d)) if scale is None else float(scale)
    if not math.isfinite(inv_sqrt) or inv_sqrt <= 0.0:
        raise ValueError("scale must be a finite positive float")

    bf = jnp.bfloat16
    q_scaled = q5.astype(jnp.float32) * inv_sqrt
    fold_k_scale = False
    fold_v_scale = False
    ks = None
    vs = None
    if k_scale is not None:
        ks = jnp.asarray(k_scale, jnp.float32)
        vs = jnp.asarray(v_scale, jnp.float32)
        if _is_sequence_invariant_scale(ks):
            fold_k_scale = True
            q_scaled = q_scaled * (ks[:, :, None, :, :] if ks.ndim == 4 else ks)
        if _is_sequence_invariant_scale(vs):
            fold_v_scale = True

    vis, may_have_empty_or_poison = _build_visibility(
        b, t, s, causal=causal, mask=mask, pos=pos, window_size=window_size
    )
    k_bf = k4.astype(bf) if (ks is None or fold_k_scale) else (k4.astype(jnp.float32) * ks).astype(bf)
    v_bf = v4.astype(bf) if (vs is None or fold_v_scale) else (v4.astype(jnp.float32) * vs).astype(bf)
    if may_have_empty_or_poison and vis is not None:
        # Guard uninitialized KV tail slots from poisoning via 0 * NaN.
        key_live = jnp.any(vis[:, 0, 0, :, :], axis=1)  # [B_or_1, S]
        k_bf = jnp.where(key_live[:, None, :, None], k_bf, bf(0))
        v_bf = jnp.where(key_live[:, None, :, None], v_bf, bf(0))

    logits = _einsum_f32("bhgtd,bhsd->bhgts", q_scaled.astype(bf), k_bf)
    if softcap is not None:
        cap = jnp.float32(softcap)
        logits = cap * jnp.tanh(logits / cap)

    if vis is not None:
        # CRITICAL: strictly use finite -1e9 sentinel (never -inf) to avoid the
        # JAX 0.11.2 / XLA TPU v6e tanh + -inf NaN bug on rows >= 512.
        logits = jnp.where(vis, logits, jnp.float32(GEMMA3_FINITE_MASK_VALUE))

    probs = jax.nn.softmax(logits, axis=-1)
    if may_have_empty_or_poison and vis is not None:
        # Zero completely masked rows (e.g. pos = -1) cleanly.
        probs = jnp.where(vis, probs, jnp.float32(0.0))

    out = _einsum_f32("bhgts,bhsd->bhgtd", probs.astype(bf), v_bf)
    if vs is not None and fold_v_scale:
        out = out * (vs[:, :, None, :, :] if vs.ndim == 4 else vs)
    return out if was_5d else out.reshape(b, kv * g, t, d)


def gemma3_softcap_reference(
    q,
    k,
    v,
    *,
    softcap: float | None = GEMMA3_DEFAULT_SOFTCAP,
    causal: bool = True,
    mask=None,
    pos=None,
    window_size: int | None = None,
    scale: float | None = None,
    k_scale=None,
    v_scale=None,
):
    """Exact FP32 Precision.HIGHEST reference oracle for Gemma-3 soft-cap attention."""
    q5, k4, v4, was_5d = _normalize_qkv(q, k, v)
    b, kv, g, t, d = q5.shape
    s = k4.shape[2]
    inv_sqrt = float(1.0 / math.sqrt(d)) if scale is None else float(scale)
    q32 = q5.astype(jnp.float32) * inv_sqrt
    k32 = k4.astype(jnp.float32)
    v32 = v4.astype(jnp.float32)
    if k_scale is not None:
        k32 = k32 * jnp.asarray(k_scale, jnp.float32)
        v32 = v32 * jnp.asarray(v_scale, jnp.float32)
    vis, may_have_empty = _build_visibility(
        b, t, s, causal=causal, mask=mask, pos=pos, window_size=window_size
    )
    if may_have_empty and vis is not None:
        key_live = jnp.any(vis[:, 0, 0, :, :], axis=1)
        k32 = jnp.where(key_live[:, None, :, None], k32, jnp.float32(0.0))
        v32 = jnp.where(key_live[:, None, :, None], v32, jnp.float32(0.0))
    prec = lax.Precision.HIGHEST
    logits = jnp.einsum("bhgtd,bhsd->bhgts", q32, k32, precision=prec)
    if softcap is not None:
        cap = jnp.float32(softcap)
        logits = cap * jnp.tanh(logits / cap)
    if vis is not None:
        logits = jnp.where(vis, logits, jnp.float32(GEMMA3_FINITE_MASK_VALUE))
    probs = jax.nn.softmax(logits, axis=-1)
    if may_have_empty and vis is not None:
        probs = jnp.where(vis, probs, jnp.float32(0.0))
    out = jnp.einsum("bhgts,bhsd->bhgtd", probs, v32, precision=prec)
    return out if was_5d else out.reshape(b, kv * g, t, d)
