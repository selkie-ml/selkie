"""Text-only Qwen4 inference with per-episode state and deferred tree commits."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import cache, lru_cache
from time import perf_counter
from typing import Any, Protocol, Sequence
from weakref import proxy

import numpy as np

from selkie.backends.base import WipeReceipt as BaseWipeReceipt, wipe_buffers
from selkie.backends.metal4_nax.emit_generalized import run_softmax_topk_router
from selkie.backends.metal_common.headers import _HEADER
from selkie.lower.execution_plan import resolve_index_budget_window
from selkie.models.qwen4 import (
    Qwen4Config, ShardedPLETable, _ancestors, qwen4_ple_weight_shapes, qwen4_weight_config, ple_forward_numpy,
)
from selkie.numeric import bf16_fence_np
from selkie.pack import unpack_q4_g64
from selkie.sim import OpSpec, SelkieSim
from selkie.target import HARDWARE_PROFILES


# Cache only program definitions. Arrays and accepted paths belong to the episode.
@lru_cache(maxsize=16)
def _compiled_ops(mx, streams: int = 4):
    inv_streams = 1.0 / float(streams)

    @mx.compile
    def swiglu(g, u):
        g32 = g.astype(mx.float32)
        return (g32 * mx.sigmoid(g32) * u.astype(mx.float32)).astype(mx.bfloat16)

    @mx.compile
    def hc_inject(h, alpha, y):
        return (h.astype(mx.float32)
                + alpha.astype(mx.float32)[..., None] * y.astype(mx.float32)[..., None, :]).astype(mx.bfloat16)

    @mx.compile
    def moe_add_shared(routed, shared, gate_logit):
        sg = mx.sigmoid(gate_logit.astype(mx.float32))
        return (routed.astype(mx.float32) + sg * shared.astype(mx.float32)).astype(mx.bfloat16)

    @mx.compile
    def hc_silu_div(low):
        v = low.astype(mx.float32) * inv_streams
        return v * mx.sigmoid(v)

    @mx.compile
    def hc_alpha(z):
        return (2.0 * mx.sigmoid(z.astype(mx.float32) * inv_streams)).astype(mx.bfloat16)

    @mx.compile
    def hc_mix_act(norm, up_out):
        gate = mx.sigmoid(up_out.astype(mx.float32)).reshape(norm.shape)
        return (norm.astype(mx.float32) * gate).mean(axis=-2).astype(mx.bfloat16)

    return swiglu, moe_add_shared, hc_inject, hc_silu_div, hc_alpha, hc_mix_act


@lru_cache(maxsize=4)
def _hc_norm_kernel(mx, inject):
    # The first target state is a broadcast of the embedding across C.
    # Read its strides directly so neither use of h needs a contiguous copy.
    update = """
        val = fma(float(alpha[row*C + c]), float(y[row*D + i]), val);
        h_new[base + i] = bfloat(val);
    """ if inject else ""
    source = f"""
    uint3 pos = thread_position_in_grid;
    uint tid = pos.x, lane = tid & 31u, c = pos.y, row = pos.z;
    ulong base = (ulong(row)*C + c)*D;
    ulong src = (row/h_shape[1])*h_strides[0] + (row%h_shape[1])*h_strides[1] + c*h_strides[2];
    threadgroup float partials[8];
    float vals[(D + TG - 1)/TG];
    float ss = 0.f;
    for (uint i = tid; i < D; i += TG) {{
        float val = float(h[src + i*h_strides[3]]);
        {update}
        vals[i/TG] = val;
        ss = fma(val, val, ss);
    }}
    float part = simd_sum(ss);
    if (!lane) partials[tid/32] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = simd_sum(lane < TG/32 ? partials[lane] : 0.f);
    float inv = rsqrt(total/float(D) + 1.e-6f);
    for (uint i = tid; i < D; i += TG) {{
        norm[base + i] = bfloat(vals[i/TG] * inv * float(norm_w[c*D + i]));
    }}
    """
    return mx.fast.metal_kernel(
        name="selkie_q4_hc_inject_norm" if inject else "selkie_q4_hc_norm",
        input_names=["h", "alpha", "y", "norm_w"] if inject else ["h", "norm_w"],
        output_names=["h_new", "norm"] if inject else ["norm"],
        source=source, ensure_row_contiguous=False)


def _hc_normalize(mx, h, norm_w, alpha=None, y=None):
    b, s, c, d = h.shape
    tg = min(256, (d + 31)//32 * 32)
    inject = alpha is not None
    outputs = 2 if inject else 1
    return _hc_norm_kernel(mx, inject)(
        inputs=[h, alpha, y, norm_w] if inject else [h, norm_w],
        template=[("C", c), ("D", d), ("TG", tg)],
        grid=(tg, c, b*s), threadgroup=(tg, 1, 1),
        output_shapes=[h.shape]*outputs, output_dtypes=[mx.bfloat16]*outputs)


def _hc_norm(mx, h, norm_w):
    return _hc_normalize(mx, h, norm_w)[0]


def _hc_inject_norm(mx, h, alpha, y, norm_w):
    """Store a BF16 residual but use the unrounded FP32 update for RMSNorm."""
    return _hc_normalize(mx, h, norm_w, alpha, y)


# One SIMD group owns a weight row. Every token uses the same lane assignment
# and reduction, whether it is the only token or part of a verification tree.
_gemv_begin = """
    uint3 pos = thread_position_in_grid;
    uint lane = pos.x, n = pos.y;
    if (n >= N) return;
    ulong first = ulong(pos.z) * M;
    uint valid_rows = Rows % M == 0 ? M : min(uint(M), uint(Rows - first));
    float acc[8] = {};
"""


def _gemv_end(value="total"):
    return f"""
    #pragma unroll
    for (uint m = 0; m < M; ++m) {{
        float total = simd_sum(acc[m]);
        if (!lane && m < valid_rows) out[(first + m)*N + n] = {value};
    }}
"""


@cache
def _q4_g64_gemv_kernel(mx):
    source = _gemv_begin + """
    constexpr uint K_groups = K / 64;
    for (uint w_idx = lane; w_idx < K/8; w_idx += 32) {
        uint word = words[ulong(n)*(K/8) + w_idx];
        ulong group = ulong(n)*K_groups + (w_idx >> 3);
        float sf = float(scales[group]), bf = float(biases[group]);
        float4 q0 = float4((uint4(word) >> uint4(0, 4, 8, 12)) & 15u);
        float4 q1 = float4((uint4(word) >> uint4(16, 20, 24, 28)) & 15u);
        #pragma unroll
        for (uint m = 0; m < M; ++m) {
            if (m >= valid_rows) continue;
            ulong i = (first + m)*K + 8*w_idx;
            float4 x0 = float4(vec<T, 4>(x[i], x[i+1], x[i+2], x[i+3]));
            float4 x1 = float4(vec<T, 4>(x[i+4], x[i+5], x[i+6], x[i+7]));
            float dot_q = dot(x0, q0) + dot(x1, q1);
            float sum_x = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
            acc[m] = fma(sf, dot_q, fma(bf, sum_x, acc[m]));
        }
    }
    """ + _gemv_end()
    return mx.fast.metal_kernel(name="selkie_q4_g64_gemv", source=source,
                                input_names=["x", "words", "scales", "biases"],
                                output_names=["out"], ensure_row_contiguous=True)


_dense_gemv = _gemv_begin + """
    for (uint i = lane; i < K; i += 32) {
        float w = float(weights[ulong(n)*K + i]);
        #pragma unroll
        for (uint m = 0; m < M; ++m)
            acc[m] = fma(float(x[(first + m)*K + i]), w, acc[m]);
    }
"""


@cache
def _f32_linear_m_invariant_kernel(mx):
    source = _dense_gemv + _gemv_end()
    return mx.fast.metal_kernel(name="selkie_q4_f32_linear", source=source,
                                input_names=["x", "weights"], output_names=["out"],
                                ensure_row_contiguous=True)


@cache
def _bf16_linear_m_invariant_kernel(mx):
    source = _dense_gemv + _gemv_end("bfloat(total)")
    return mx.fast.metal_kernel(name="selkie_q4_bf16_linear", source=source,
                                input_names=["x", "weights"], output_names=["out"],
                                ensure_row_contiguous=True)


def _decode_rows(x):
    # MTP fc_hidden projects [B, S, streams, K]. Split that extra work across
    # grid.z when necessary so B*S <= 8 still uses the decode reduction.
    if not x.ndim or min(x.shape) < 1:
        raise ValueError("Expected nonempty projection rows")
    rows = x.size // x.shape[-1]
    return x.shape[0] * x.shape[1] if x.ndim == 4 and rows > 8 else rows


def _decode_gemv(mx, kernel, x, weights, m, template, *, output_dtype=None):
    n, k = weights[0].shape[0], x.shape[-1]
    rows = x.size // k
    return kernel(inputs=[x, *weights], template=[("M", m), ("N", n), ("K", k), ("Rows", rows), *template],
                  grid=(32, (n + 3)//4 * 4, (rows + m - 1)//m), threadgroup=(32, 4, 1),
                  output_shapes=[(*x.shape[:-1], n)],
                  output_dtypes=[mx.float32 if output_dtype is None else output_dtype])[0]


def _linear_q4(mx, x, weight, act_dtype):
    """Round activations to act_dtype, accumulate and return FP32 at every length.

    Decode and short prefill share one launch with up to eight rows per SIMD
    group. Longer prefills widen the rounded input before the backend chooses the
    result dtype so a finite dot product can exceed the FP16 range.
    """
    x = x.astype(act_dtype)
    m = _decode_rows(x)
    if m <= 64:
        words, scales, biases = weight
        k = x.shape[-1]
        if (k % 64 or words.ndim != 2 or not words.size or words.shape[1] != k//8
                or scales.shape != (words.shape[0], k//64) or biases.shape != scales.shape):
            raise ValueError("Invalid Q4 affine projection geometry")
        return _decode_gemv(mx, _q4_g64_gemv_kernel(mx), x, weight, min(m, 8), [("T", act_dtype)])
    return mx.quantized_matmul(x.astype(mx.float32), *weight, transpose=True,
                               group_size=64, bits=4, mode="affine").astype(mx.float32)


def _linear_bf16(mx, x, weight):
    x = x.astype(mx.bfloat16)
    m = _decode_rows(x)
    if weight.ndim != 2 or not weight.size or weight.shape[1] != x.shape[-1]:
        raise ValueError("Invalid BF16 projection geometry")
    if m <= 8:
        return _decode_gemv(mx, _bf16_linear_m_invariant_kernel(mx), x, (weight,), m, [],
                            output_dtype=mx.bfloat16)
    return mx.matmul(x, weight.T)


def _linear_f32(xp, x, weight):
    if xp is np:
        return _project_np(x, weight)
    x, weight = _fp(xp, x), _fp(xp, weight)
    m = _decode_rows(x)
    if weight.ndim != 2 or not weight.size or weight.shape[1] != x.shape[-1]:
        raise ValueError("Invalid FP32 projection geometry")
    if m <= 8:
        return _decode_gemv(xp, _f32_linear_m_invariant_kernel(xp), x, (weight,), m, [])
    return x @ weight.T


def _hc_down_inject(mx, norm, down, block_inject=None, *, act_dtype=None):
    """Project normalized streams and compute the rank bottleneck and injection gains."""
    b, s, c, d = norm.shape
    flat = norm.reshape((b, s, c * d))
    _, _, _, hc_silu_div, hc_alpha, _ = _compiled_ops(mx, c)
    if isinstance(down, tuple):
        qdt = mx.float16 if act_dtype is None else act_dtype
        low = _linear_q4(mx, flat, down, qdt)
    else:
        low = _linear_bf16(mx, flat, down)
    u = hc_silu_div(low)
    alpha = None
    if block_inject is not None:
        z = _linear_bf16(mx, flat, block_inject)
        alpha = hc_alpha(z)
    return u, alpha


def _hc_up_mix(mx, norm, u, up, *, act_dtype=None):
    """Project the rank bottleneck and compute the sigmoid-weighted stream average."""
    c = norm.shape[-2]
    _, _, _, _, _, hc_mix_act = _compiled_ops(mx, c)
    if isinstance(up, tuple):
        qdt = mx.float16 if act_dtype is None else act_dtype
        up_out = _linear_q4(mx, u, up, qdt)
    else:
        up_out = _linear_bf16(mx, u, up)
    return hc_mix_act(norm, up_out)


@lru_cache(maxsize=16)
def _dn_kernel(mx, name, source, inputs, outputs):
    return mx.fast.metal_kernel(name=name, source=source, input_names=list(inputs),
                                output_names=list(outputs), ensure_row_contiguous=True)


def _dn_parents(parents, steps):
    if parents is None:
        return None
    if (len(parents) != steps or steps > 8
            or any(not isinstance(p, (int, np.integer)) or not -1 <= p < i
                   for i, p in enumerate(parents))):
        raise ValueError("Expected up to eight parents, each -1 or an earlier node")
    return parents


_dn_conv_source = """
    uint3 pos = thread_position_in_grid;
    uint c = pos.x, t = pos.y, batch = pos.z;
    uint steps = x_shape[1], channels = x_shape[2];
    if (c >= channels || t >= steps) return;
    constexpr int past = 3 * Dilation;
    float acc = 0.f;
    for (int tap = 0; tap < 4; ++tap) {
        int i = Tree ? sources[4 * t + tap] : int(t) + tap * Dilation;
        float sample = i < past ? float(hist[(batch * past + i) * channels + c])
                                : float(x[(batch * steps + i - past) * channels + c]);
        acc = fma(sample, float(w[c * 4 + tap]), acc);
    }
    y[(batch * steps + t) * channels + c] = static_cast<bfloat>(acc / (1.f + exp(-acc)));
"""


def conv1d_silu(xp, x, hist, w, dilation, parents=None):
    """Four taps in chronological order over committed history and each path."""
    batch, steps, channels = x.shape
    if (dilation not in (1, 3) or hist.shape != (batch, 3 * dilation, channels)
            or w.shape != (channels, 1, 4) or min(x.shape) < 1):
        raise ValueError("Invalid causal depthwise convolution geometry")
    parents = _dn_parents(parents, steps)
    # For short trees all channels and batches share the same tap offsets.
    # For prefill the kernel computes offsets directly, independent of length.
    if parents is not None:
        past = 3 * dilation
        sources = np.empty((steps, 4), np.int32)
        for t in range(steps):
            node = t
            for lag in range(past + 1):
                if lag % dilation == 0:
                    sources[t, 3 - lag // dilation] = past + node
                node = parents[node] if node >= 0 else node - 1
    elif xp is np:
        sources = np.arange(steps)[:, None] + dilation * np.arange(4)
    else:
        sources = [0]
    if xp is np:
        rows = np.concatenate((hist, x), axis=1)[:, sources]
        acc = (rows * w[:, 0, :].T).sum(axis=2, dtype=np.float32)
        return bf16_fence_np(acc * np.exp(-np.logaddexp(0., -acc)))
    kernel = _dn_kernel(xp, "selkie_q4_conv1d_silu", _dn_conv_source,
                        ("x", "hist", "w", "sources"), ("y",))
    return kernel(inputs=[x, hist, w, xp.array(sources, dtype=xp.int32)],
                  template=[("Dilation", dilation), ("Tree", parents is not None)],
                  grid=(channels, steps, batch), threadgroup=(min(256, channels), 1, 1),
                  output_shapes=[x.shape], output_dtypes=[xp.bfloat16])[0]


# A SIMD group owns one value row. Each lane carries its part of the key
# dimension privately across the scan, including partial final stripes.
_dn_row = """
    constexpr uint Stripe = (Dk + 31) / 32;
    uint3 pos = thread_position_in_grid;
    uint lane = pos.x, dv = pos.y, row = pos.z * Dv + dv;
    uint batch = pos.z / Hv, vh = pos.z % Hv, kh = vh / (Hv / Hk);
    float current[Stripe];
"""

_dn_load = """
    for (uint j = lane; j < Dk; j += 32)
        current[j / 32] = state[row * Dk + j];
"""

_dn_store = """
    for (uint j = lane; j < Dk; j += 32)
        updated[row * Dk + j] = current[j / 32];
"""

_dn_update = """
        uint token = batch * steps + t;
        uint qi = (token * Hk + kh) * Dk;
        uint head = token * Hv + vh, vi = head * Dv + dv;
        float qq = 0.f, kk = 0.f;
        for (uint j = lane; j < Dk; j += 32) {
            float qj = float(q[qi + j]), kj = float(k[qi + j]);
            qq += qj * qj;
            kk += kj * kj;
        }
        float qs = rsqrt(simd_sum(qq) + 1.e-6f) * rsqrt(float(Dk));
        float ks = rsqrt(simd_sum(kk) + 1.e-6f);
        float dt = float(a[head]) + float(bias[vh]);
        float tail = exp(-abs(dt));
        float sp = max(dt, 0.f) + (tail < .001f ? tail * (1.f - .5f * tail) : log(1.f + tail));
        float decay = exp(-exp(float(alog[vh])) * sp);
        float beta = 1.f / (1.f + exp(-float(b[head])));
        float pred = 0.f;
        float keys[Stripe];
        for (uint j = lane; j < Dk; j += 32) {
            uint r = j / 32;
            keys[r] = float(k[qi + j]) * ks;
            current[r] = decay * current[r];
            pred += current[r] * keys[r];
        }
        float u = beta * (float(v[vi]) - simd_sum(pred));
        float dotq = 0.f;
        for (uint j = lane; j < Dk; j += 32) {
            uint r = j / 32;
            current[r] = fma(u, keys[r], current[r]);
            dotq += current[r] * (float(q[qi + j]) * qs);
        }
        float value = simd_sum(dotq);
        if (lane == 0) y[vi] = value;
"""

_dn_scan_source = _dn_row + _dn_load + """
    uint steps = q_shape[1];
    for (uint t = 0; t < steps; ++t) {
""" + _dn_update + """
    }
""" + _dn_store

_dn_verify_source = _dn_row + """
    constexpr uint steps = Nodes;
    float candidates[Nodes][Stripe];
    for (uint t = 0; t < steps; ++t) {
        int parent = parents[t];
        for (uint j = lane; j < Dk; j += 32)
            current[j / 32] = parent < 0 ? state[row * Dk + j] : candidates[parent][j / 32];
""" + _dn_update + """
        for (uint j = lane; j < Dk; j += 32) {
            candidates[t][j / 32] = current[j / 32];
            if (dv == 0 && vh % (Hv / Hk) == 0) k_hat[qi + j] = keys[j / 32];
        }
        if (lane == 0) {
            updates[vi] = u;
            if (dv == 0) gamma[head] = decay;
        }
    }
"""

_dn_commit_source = _dn_row + _dn_load + """
    for (uint i = 0; i < uint(path_shape[0]); ++i) {
        int t = path[i];
        if (t < 0) break;
        uint token = batch * k_hat_shape[1] + t;
        uint head = token * Hv + vh, ki = (token * Hk + kh) * Dk;
        float decay = gamma[head], u = updates[head * Dv + dv];
        for (uint j = lane; j < Dk; j += 32) {
            uint r = j / 32;
            current[r] = fma(u, k_hat[ki + j], decay * current[r]);
        }
    }
""" + _dn_store


def _dn_layout(xp, state, k, v, a):
    batch, hv, dv, dk = state.shape
    _, steps, hk, _ = k.shape
    if (state.dtype != xp.float32 or min(batch, steps, hv, dv, dk, hk) < 1
            or hv % hk or k.shape != (batch, steps, hk, dk)
            or v.shape != (batch, steps, hv, dv) or a.shape != (batch, steps, hv)):
        raise ValueError("Inconsistent DeltaNet state or grouped head dimensions")
    return dict(template=[("Hk", hk), ("Hv", hv), ("Dk", dk), ("Dv", dv)],
                grid=(32, dv, batch * hv), threadgroup=(32, 1, 1))


def _scan_parents(final_state_only, parents, steps, verify=False):
    """Normalize an explicit prefill chain to the rolling scan path."""
    if type(final_state_only) is not bool:
        raise ValueError("final_state_only must be a boolean")
    if not final_state_only:
        return parents
    if verify or (parents is not None and (
            len(parents) != steps or any(not isinstance(p, (int, np.integer)) or p != i - 1
                                         for i, p in enumerate(parents)))):
        raise ValueError("final_state_only requires a prefill chain without a verify journal")
    return None


def _dn_numpy(state, q, k, v, a, b, alog, bias, parents, *, final_state_only: bool = False):
    parents = _scan_parents(final_state_only, parents, q.shape[1])
    q, k, v, a, b, alog, bias = (
        np.asarray(z, np.float32) for z in (q, k, v, a, b, alog, bias))
    ratio = v.shape[2] // k.shape[2]
    q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6) * np.float32(q.shape[-1] ** -.5)
    k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
    gamma = np.exp(-np.exp(alog) * np.logaddexp(np.float32(0), a + bias))
    beta = np.exp(-np.logaddexp(0., -b))
    y = np.empty_like(v)
    if parents is not None:
        updates = np.empty_like(v)
        candidates = []
    current = state
    for t in range(q.shape[1]):
        if parents is not None:
            current = state if parents[t] < 0 else candidates[parents[t]]
        key = k[:, t].repeat(ratio, axis=1)
        query = q[:, t].repeat(ratio, axis=1)
        prior = gamma[:, t, :, None, None] * current
        u = beta[:, t, :, None] * (v[:, t] - (prior @ key[..., None])[..., 0])
        current = prior + u[..., None] * key[:, :, None, :]
        y[:, t] = (current @ query[..., None])[..., 0]
        if parents is not None:
            updates[:, t] = u
            candidates.append(current)
    return y, current if parents is None else (k, updates, gamma)


def _dn_forward(xp, state, q, k, v, a, b, alog, bias, parents, *, final_state_only: bool = False):
    parents = _scan_parents(final_state_only, parents, q.shape[1])
    layout = _dn_layout(xp, state, k, v, a)
    if q.shape != k.shape or b.shape != a.shape or alog.shape != bias.shape or bias.shape != (a.shape[2],):
        raise ValueError("Invalid DeltaNet query or gate geometry")
    if xp is np:
        return _dn_numpy(state, q, k, v, a, b, alog, bias, parents,
                         final_state_only=final_state_only)
    names = ("state", "q", "k", "v", "a", "b", "alog", "bias")
    inputs = [state, q, k, v, a, b, alog, bias]
    if parents is None:
        # The chain kernel holds the recurrence in registers and stores it once.
        kernel = _dn_kernel(xp, "selkie_q4_delta_scan", _dn_scan_source, names, ("y", "updated"))
        return tuple(kernel(inputs=inputs, output_shapes=[v.shape, state.shape],
                            output_dtypes=[xp.float32] * 2, **layout))
    kernel = _dn_kernel(xp, "selkie_q4_delta_verify", _dn_verify_source, names + ("parents",),
                        ("y", "k_hat", "updates", "gamma"))
    layout["template"].append(("Nodes", len(parents)))
    y, keys, updates, gamma = kernel(
        inputs=inputs + [xp.array(parents, dtype=xp.int32)],
        output_shapes=[v.shape, k.shape, v.shape, a.shape], output_dtypes=[xp.float32] * 4,
        **layout)
    return y, (keys, updates, gamma)


def delta_scan(xp, state, q, k, v, a, b, A_log, dt_bias, *, final_state_only: bool = False):
    """Return every FP32 output and one final state, without a state history.

    The native chain scan already satisfies the explicit final_state_only contract.
    Verification uses a separate path because it must support partial commits.
    """
    return _dn_forward(xp, state, q, k, v, a, b, A_log, dt_bias, None,
                       final_state_only=final_state_only)


def delta_verify(xp, state, q, k, v, a, b, A_log, dt_bias, parents=None):
    """Verify a short tree, emitting only pre-repeat keys, innovations and decays."""
    steps = k.shape[1]
    if parents is None:
        parents = tuple(range(-1, steps - 1))
    return _dn_forward(xp, state, q, k, v, a, b, A_log, dt_bias, _dn_parents(parents, steps))


def delta_commit(xp, state, journal, path):
    """Replay the caller's validated root-to-node path into a fresh state."""
    keys, updates, gamma = journal
    layout = _dn_layout(xp, state, keys, updates, gamma)
    if any(not isinstance(t, (int, np.integer)) or not 0 <= t < keys.shape[1]
           or (i and t <= path[i - 1]) for i, t in enumerate(path)):
        raise ValueError("Invalid DeltaNet journal indices")
    if xp is np:
        out = state.copy()
        for t in path:
            key = keys[:, t].repeat(state.shape[1] // keys.shape[2], axis=1)
            prior = gamma[:, t, :, None, None] * out
            out = prior + updates[:, t, :, :, None] * key[:, :, None, :]
        return out
    kernel = _dn_kernel(xp, "selkie_q4_delta_commit", _dn_commit_source,
                        ("state", "k_hat", "updates", "gamma", "path"), ("updated",))
    indices = xp.array(path if len(path) else [-1], dtype=xp.int32)
    return kernel(inputs=[state, keys, updates, gamma, indices],
                  output_shapes=[state.shape], output_dtypes=[xp.float32], **layout)[0]


def _bf(xp, x):
    return bf16_fence_np(x) if xp is np else x.astype(xp.bfloat16)


def _fp(xp, x):
    return np.asarray(x, np.float32) if xp is np else x.astype(xp.float32)


def _sigmoid(xp, x):
    x = _fp(xp, x)
    return np.exp(-np.logaddexp(0., -x)) if xp is np else xp.sigmoid(x)


_gated_rmsnorm_source = """
    uint3 pos = thread_position_in_grid;
    uint batch = pos.z / y_shape[1], t = pos.z % y_shape[1];
    uint base = (pos.z * Hv + pos.y) * Dv;
    ulong iy = batch * y_strides[0] + t * y_strides[1] + pos.y * y_strides[2];
    ulong iz = batch * z_strides[0] + t * z_strides[1] + pos.y * z_strides[2];
    float ss = 0.f;
    for (uint j = pos.x; j < Dv; j += 32) {
        float v = float(y[iy + j * y_strides[3]]);
        ss = fma(v, v, ss);
    }
    float inv = rsqrt(simd_sum(ss) / float(Dv) + 1.e-6f);
    for (uint j = pos.x; j < Dv; j += 32) {
        float a = bf16_fence(float(y[iy + j * y_strides[3]]) * inv);
        a = bf16_fence(a * float(w[j * w_strides[0]]));
        float gate = float(z[iz + j * z_strides[3]]);
        out[base + j] = bfloat(bf16_fence(a / (1.f + exp(-gate))));
    }
"""


@lru_cache(maxsize=16)
def _gated_rmsnorm_kernel(mx):
    # z is a slice of the packed QKVZ output, with gaps between tokens.
    return mx.fast.metal_kernel(name="selkie_q4_gated_rmsnorm", header=_HEADER,
                                source=_gated_rmsnorm_source, input_names=["y", "w", "z"],
                                output_names=["out"], ensure_row_contiguous=False)


def _gated_rmsnorm(xp, y, w, z):
    """One SIMD group per DeltaNet head, retaining the FP32 scan output until RMS."""
    batch, steps, heads, width = y.shape
    if z.shape != y.shape or w.shape != (width,) or min(y.shape) < 1:
        raise ValueError("Invalid DeltaNet gated RMSNorm geometry")
    if xp is np:
        return _rms(xp, y, w, width, z)
    kernel = _gated_rmsnorm_kernel(xp)
    return kernel(inputs=[y, w, z], template=[("Hv", heads), ("Dv", width)],
                  grid=(32, heads, batch * steps), threadgroup=(32, 1, 1),
                  output_shapes=[y.shape], output_dtypes=[xp.bfloat16])[0]


def _rms(xp, x, weight, group=0, gate=None):
    """All gains except the gated DeltaNet gain already include the unit offset."""
    width = group or x.shape[-1]
    rows = x.reshape((*x.shape[:-1], -1, width))
    if xp is np:
        y = rows / np.sqrt(np.mean(rows * rows, axis=-1, keepdims=True) + 1e-6)
        if gate is not None:
            y = bf16_fence_np(y)
        y = y * weight.reshape(-1, width)
    elif gate is not None:
        return _gated_rmsnorm(xp, rows, weight, gate.reshape(rows.shape)).reshape(x.shape)
    elif group:
        y = xp.fast.rms_norm(_fp(xp, rows), None, 1e-6) * weight.reshape((-1, width))
    else:
        y = xp.fast.rms_norm(_fp(xp, rows), weight, 1e-6)
    y = _bf(xp, y.reshape(x.shape))
    if gate is not None:
        y = _bf(xp, _fp(xp, y) * _sigmoid(xp, gate))
    return y


def _router_topk(xp, x, w_gate, k):
    """FP32 projection and stable softmax_topk routing with NaN poisoning."""
    experts, width = w_gate.shape
    if x.shape[-1] != width or not 1 <= k <= experts:
        raise ValueError("Invalid expert router geometry")
    logits = _linear_f32(xp, x, w_gate)
    return run_softmax_topk_router(xp, logits, k, norm="softmax_topk")


def _tree_paths(parents):
    paths = []
    for i, p in enumerate(parents):
        if p >= i or p < (0 if i else -1):
            raise ValueError("Expected one root and preceding parents")
        paths.append([i] if p < 0 else paths[p] + [i])
    return paths


class HybridICB4DispatchHook(Protocol):
    """Dispatch boundary for a native runner. Implementations may cache definitions only."""

    def begin_round(self, episode, kind): ...
    def end_round(self, episode, kind): ...
    def linear_bf16(self, xp, x, weight): ...
    def linear_q4(self, xp, x, weight, act_dtype): ...
    def moe_grouped(self, xp, x, ids, probs, gu, down, act_dtype): ...
    def delta_scan(self, xp, state, q, k, v, a, b, A_log, dt_bias, *,
                   final_state_only: bool = False): ...
    def delta_verify(self, xp, state, q, k, v, a, b, A_log, dt_bias, parents): ...
    def delta_commit(self, xp, state, journal, path): ...
    def export_buffer_table(self, episode): ...


def _project_np(x, weight):
    # Independent matrix-vector products give a candidate the same reduction
    # regardless of its siblings, even on BLAS builds with distinct GEMM paths.
    return (x[..., None, :] @ weight.T)[..., 0, :]


class MetalDispatch:
    def begin_round(self, episode, kind):
        pass

    def end_round(self, episode, kind):
        pass

    def export_buffer_table(self, episode):
        if episode.closed:
            raise RuntimeError("Closed episode")
        table = dict(episode.slots)
        episode._remember(table, exported=True)
        return table

    def delta_scan(self, *args, final_state_only: bool = False):
        return delta_scan(*args, final_state_only=final_state_only)

    def delta_verify(self, *args):
        return delta_verify(*args)

    def delta_commit(self, *args):
        return delta_commit(*args)

    def linear_bf16(self, xp, x, weight):
        if xp is np:
            return _project_np(bf16_fence_np(x), bf16_fence_np(weight))
        return _linear_bf16(xp, x, weight)

    def linear_q4(self, xp, x, weight, act_dtype):
        if xp is np:
            rounded = x.astype(act_dtype, copy=False).astype(np.float32, copy=False)
            return _project_np(rounded, unpack_q4_g64(*weight))
        return _linear_q4(xp, x, weight, act_dtype)

    def moe_grouped(self, xp, x, ids, probs, gu, down, act_dtype):
        k, d = ids.shape[-1], x.shape[-1]
        rows = x.reshape((-1, d))
        route = ids.reshape((-1,))
        if xp is np:
            out = np.empty((route.size, d), np.float32)
            for expert in np.unique(route):
                def project(a, w):
                    if isinstance(w, tuple):
                        return self.linear_q4(np, a, tuple(t[expert] for t in w), act_dtype)
                    return self.linear_bf16(np, a, w[expert])

                loc = np.flatnonzero(route == expert)
                g, u = np.split(bf16_fence_np(project(rows[loc // k], gu)), 2, axis=-1)
                out[loc] = bf16_fence_np(project(bf16_fence_np(g * _sigmoid(np, g) * u), down))
        else:
            swiglu = _compiled_ops(xp)[0]
            sort = route.size >= 64
            if sort:
                order = xp.argsort(route)
                route = route[order].astype(xp.uint32)
                x_in = rows[order // k, None, :]
            else:
                route = route.astype(xp.uint32)
                if rows.shape[0] == 1:
                    x_in = xp.broadcast_to(rows[:, None, :], (k, 1, d))
                else:
                    x_in = xp.repeat(rows, k, axis=0)[:, None, :]

            def gather(a, w):
                if isinstance(w, tuple):
                    return xp.gather_qmm(a.astype(act_dtype), *w, rhs_indices=route,
                                         transpose=True, group_size=64, bits=4, mode="affine",
                                         sorted_indices=sort)
                return xp.gather_mm(a.astype(xp.bfloat16), w.swapaxes(-1, -2),
                                    rhs_indices=route, sorted_indices=sort)

            g, u = xp.split(gather(x_in, gu), 2, axis=-1)
            out = gather(swiglu(g, u), down)
            if sort:
                out = out[xp.argsort(order)]
        values = out.reshape((*ids.shape, d))
        if xp is np:
            return _bf(xp, (values * probs[..., None]).sum(axis=-2))
        return (values.astype(xp.float32) * probs[..., None]).sum(axis=-2).astype(xp.bfloat16)


@dataclass(frozen=True)
class StepResult:
    logits: Any
    next_token: Any
    wide_hidden: Any


@dataclass(frozen=True)
class PrefillResult(StepResult):
    mtp_seed_token: Any = None
    mtp_seed_prob: Any = None
    mtp_logits: Any = None
    mtp_wide_hidden: Any = None


@dataclass(frozen=True)
class DraftResult:
    tokens: list[int]
    probs: list[float]


@dataclass(frozen=True)
class TreeDraftResult:
    tokens: list[int]
    parents: tuple[int, ...]
    mtp_calls: int
    target_p_top1: float


@dataclass(frozen=True)
class VerifyResult:
    accepted: int
    bonus_token: int
    accepted_path: list[int]
    mtp_seed_token: int | None
    mtp_seed_prob: float | None
    emitted_tokens: tuple[int, ...] = ()
    target_p_top1: float = 0.0


@dataclass(frozen=True)
class GenerationResult:
    tokens: list[int]
    telemetry: dict


@dataclass(frozen=True)
class Qwen4WipeReceipt:
    slot_count: int
    all_bitwise_zero: bool
    wiped_bytes: int

    def to_base_receipt(self) -> BaseWipeReceipt:
        return BaseWipeReceipt(
            wiped_slots=tuple(range(self.slot_count)),
            verified_zero=self.all_bitwise_zero,
            residency_detached=True,
            wiped_bytes=self.wiped_bytes,
            verify_zero_status=0 if self.all_bitwise_zero else 1,
        )


WipeReceipt = Qwen4WipeReceipt


@dataclass(eq=False)
class PendingVerify:
    position: int
    parents: tuple[int, ...] | None
    tokens: np.ndarray
    logits: Any = None
    wide_hidden: Any = None
    fifo_ids: np.ndarray | None = None
    shortlist: bool = False
    external: bool = False
    delta_journals: dict = field(default_factory=dict)
    delta_states: dict = field(default_factory=dict)
    histories: dict = field(default_factory=dict)
    attention: dict = field(default_factory=dict)

    @property
    def journal_bytes(self):
        return sum(a.nbytes for journal in self.delta_journals.values() for a in journal)


class _EpisodeSlots(dict):
    """Retain each binding, including whole-handle replacements on Metal."""

    def __init__(self, episode, slots=()):
        self._episode = proxy(episode)
        self.update(slots)

    def __setitem__(self, key, value):
        self._episode._remember(value)
        super().__setitem__(key, value)

    def bind_pending(self, pending):
        # Pending storage lives until release or close. Keep original handles
        # alongside the live fields in case a caller rebinds one before commit.
        fields = vars(pending)
        if pending.external:
            fields = (fields, tuple(_arrays(fields)))
        super().__setitem__(pending, fields)

    # dict's bulk operations bypass __setitem__.
    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def __ior__(self, other):
        self.update(other)
        return self


@dataclass(eq=False)
class Qwen4Episode:
    """Array handles returned by the engine are valid only until episode close."""

    engine: Qwen4Engine
    slots: dict[str, Any]
    max_len: int
    batch_size: int
    round_temps: dict = field(default_factory=dict)
    pos: int = 0
    draft_pos: int = 0
    mtp_seed_token: Any = None
    mtp_seed_prob: Any = None
    mtp_seed_top2: tuple[tuple[int, float], tuple[int, float]] | None = None
    target_p_top1: float = 0.0
    draft_fifo: list[int] = field(default_factory=list)
    draft_fifo_set: set[int] = field(default_factory=set)
    draft_fifo_ver: int = 0
    draft_fifo_head: Any = None
    draft_fifo_head_ver: int = -1
    closed: bool = False
    receipt: WipeReceipt | None = None
    mtp_root: int | None = None
    _buffers: dict = field(default_factory=dict, init=False, repr=False)
    _exported: set[int] = field(default_factory=set, init=False, repr=False)
    _deferred: dict = field(default_factory=dict, init=False, repr=False)
    _wiped_bytes: int = field(default=0, init=False, repr=False)

    def __post_init__(self):
        self.slots = _EpisodeSlots(self, self.slots)
        self.round_temps = _EpisodeSlots(self, self.round_temps)

    def _remember(self, *items, exported=False):
        for value in _arrays(items):
            self._buffers[id(value)] = value
            if exported:
                self._exported.add(id(value))

    def _retire(self, items, *, forget=False, force=False):
        """Scrub retired owners in batches. Never overwrite a live slot through a view."""
        xp = self.engine.xp
        for a in _arrays(items):
            self._deferred[id(a)] = (a, forget or id(a) not in self._buffers)
        if (not force and not self.engine.wipe_round_temps and xp is not np
                and len(self._deferred) < 64
                and sum(a.nbytes for a, _ in self._deferred.values()) < (32 << 20)):
            return

        def storage(a):
            # The backend exports shared storage through the buffer protocol. NumPy
            # cannot interpret bfloat16, so view its bits without converting.
            if isinstance(a, np.ndarray):
                return a
            if a.dtype == xp.bfloat16:
                a = a.view(xp.uint16)
            return np.asarray(memoryview(a))

        # Release removes its own entry first. Other pendings still own both
        # their current fields and the original handles saved at export.
        live = _arrays((self.slots, self.mtp_seed_token, self.mtp_seed_prob,
                        self.draft_fifo_head, self.round_temps))
        protected = [storage(a) for a in live]
        retired = {}
        for key, (a, _) in self._deferred.items():
            view = storage(a)
            owner = next((other for other in protected if np.shares_memory(view, other)), None)
            if owner is not None:
                # A fully covered view will be scrubbed with its owner. A
                # partial overlap also owns bytes that need a close-time wipe.
                bounds = getattr(np.lib, "array_utils", np).byte_bounds
                lo, hi = bounds(view)
                if not owner.flags.forc or not (owner.ctypes.data <= lo and hi <= owner.ctypes.data + owner.nbytes):
                    self._remember(a)
                continue
            if isinstance(a, np.ndarray) and not a.flags.writeable:
                self._remember(a)
                continue
            retired[key] = a
        wipe_buffers(xp, retired)
        for key, a in retired.items():
            # A caller can write an exported handle again after this scrub.
            # Keep it for close-time wiping and count its bytes only then.
            if self._deferred[key][1] and key not in self._exported:
                if isinstance(a, np.ndarray) and a.ravel(order="K").view(np.uint8).any():
                    raise RuntimeError("Retired buffer wipe failed")
                self._buffers.pop(key, None)
                self._wiped_bytes += a.nbytes
        self._deferred.clear()

    def __enter__(self):
        self.engine._check(self)
        return self

    def __exit__(self, *exc):
        self.engine.close_episode(self)


def qwen4_slot_specs(config=None, *, max_len=None, batch_size=1, layer_types=None,
                     ple_layer_idx=..., mtp=True):
    """Describe storage without allocating the production caches."""
    c = config or Qwen4Config()
    L = c.max_len if max_len is None else max_len
    if not 1 <= batch_size <= c.max_batch or not 1 <= L <= c.max_len:
        raise ValueError("Invalid episode dimensions")
    types = (tuple("full_attention" if i % 4 == 3 else "linear_attention"
                   for i in range(c.layers)) if layer_types is None else tuple(layer_types))
    if len(types) != c.layers or set(types) - {"linear_attention", "full_attention"}:
        raise ValueError("Invalid layer schedule")
    _, _, ple_layer_idx = qwen4_weight_config(c, None, types, ple_layer_idx)
    slots = {}

    def add(key, *shape, dtype="bf16"):
        slots[key] = ((batch_size, *shape), dtype)

    def attention(p):
        add(p+"kv", 2, L, c.kv_heads, c.head_dim)
        add(p+"index_blocks", (L+3)//4, c.index_dim)
        add(p+"index_raw_tail", 3, c.index_dim)

    for i, kind in enumerate(types):
        p = f"l{i}."
        if i == ple_layer_idx:
            add(p+"ple_conv_hist", 9, c.streams*c.d_model)
            add(p+"ple_token_hist", c.ngram_size-1, dtype="int64")
        if kind == "linear_attention":
            add(p+"delta_state", c.H_v, c.D_v, c.D_k, dtype="float32")
            add(p+"delta_conv_hist", 3, 2*c.H_k*c.D_k + c.H_v*c.D_v)
        else:
            attention(p)
    if mtp:
        attention("mtp.l0.")
    for scope in ("target.", "draft.") if mtp else ("target.",):
        add(scope+"wide_hidden", c.streams, c.d_model)
        add(scope+"lengths", 1, dtype="int32")
        add(scope+"rng", 2, dtype="uint64")
    return slots


def _arrays(obj):
    if isinstance(obj, dict):
        for value in obj.values():
            yield from _arrays(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from _arrays(value)
    elif not isinstance(obj, np.generic) and hasattr(obj, "nbytes") and hasattr(obj, "shape"):
        yield obj


def _top2_lazy(xp, logits):
    """Build lazy top-2 indices & probabilities ranked strictly by logits with lowest-ID ties."""
    last = _fp(xp, logits[:, -1] if logits.ndim == 3 else logits)
    b, v = last.shape
    id0 = xp.argmax(last, axis=-1)
    peak = xp.max(last, axis=-1, keepdims=True)
    z = xp.sum(xp.exp(last - peak), axis=-1, keepdims=True)
    p0 = (1.0 / z)[:, 0]
    if v >= 2:
        mask = xp.arange(v, dtype=id0.dtype)[None, :] == id0[:, None]
        neg_inf = xp.array(-np.inf, dtype=xp.float32) if xp is not np else np.float32(-np.inf)
        masked = xp.where(mask, neg_inf, last)
        id1 = xp.argmax(masked, axis=-1)
        v1 = xp.take_along_axis(last, id1[:, None], axis=-1)
        p1 = (xp.exp(v1 - peak) / z)[:, 0]
        tied = xp.any((xp.sum(last == peak, axis=-1) > 1) | (xp.sum(last == v1, axis=-1) > 1))
    else:
        id1 = id0
        p1 = xp.zeros((b,), dtype=xp.float32)
        tied = xp.array(False) if xp is not np else np.bool_(False)
    return id0, p0, id1, p1, tied, last, v >= 2


def _map_vocab_id(raw_idx: int, static_ids: np.ndarray | None, fifo_ids: np.ndarray | None) -> int:
    if static_ids is None:
        return raw_idx
    n = int(static_ids.shape[0])
    return int(static_ids[raw_idx]) if raw_idx < n else int(fifo_ids[raw_idx - n])


def _top2_host(xp, id0, p0, id1, p1, tied, last, has_second: bool, *, static_ids=None, fifo_ids=None):
    """Convert evaluated top-2 tensors to per-batch [((id0, p0), (id1, p1)), ...]."""
    # When unsorted FIFO tokens are appended to the static shortlist and equal top logits
    # occur, break ties strictly by global vocabulary ID rather than local shortlist offset.
    if static_ids is not None and fifo_ids is not None and bool(np.asarray(tied).item()):
        vmap = np.concatenate([static_ids, fifo_ids], axis=0)
        if xp is not np:
            xp.eval(last)
        mat = np.asarray(last, dtype=np.float32)
        rows = []
        for row in mat:
            peak = float(np.max(row))
            ex = np.exp(row - peak)
            z = float(np.sum(ex))
            order = np.lexsort((vmap, -row))
            j0 = int(order[0])
            t0, q0 = int(vmap[j0]), float(ex[j0] / z)
            if has_second:
                j1 = int(order[1])
                t1, q1 = int(vmap[j1]), float(ex[j1] / z)
            else:
                t1, q1 = t0, 0.0
            rows.append(((t0, q0), (t1, q1)))
        return rows
    i0 = np.asarray(id0).reshape(-1).tolist()
    q0 = np.asarray(p0).reshape(-1).tolist()
    i1 = np.asarray(id1).reshape(-1).tolist()
    q1 = np.asarray(p1).reshape(-1).tolist()
    rows = []
    for a0, b0, a1, b1 in zip(i0, q0, i1, q1, strict=True):
        t0 = _map_vocab_id(int(a0), static_ids, fifo_ids)
        t1 = _map_vocab_id(int(a1), static_ids, fifo_ids) if has_second else t0
        rows.append(((t0, float(b0)), (t1, float(b1) if has_second else 0.0)))
    return rows


def _top2_from_logits(xp, logits, *, static_ids=None, fifo_ids=None):
    """Return per-batch [(id0, p0), (id1, p1)] from [B, 1, V] or [B, V] logits."""
    id0, p0, id1, p1, tied, last, has_second = _top2_lazy(xp, logits)
    if xp is not np:
        xp.eval(id0, p0, id1, p1, tied)
    return _top2_host(xp, id0, p0, id1, p1, tied, last, has_second,
                      static_ids=static_ids, fifo_ids=fifo_ids)


def _choice_lazy(xp, logits):
    """Build lazy argmax token and top-1 probability without forcing a sync."""
    last = _fp(xp, logits[:, -1])
    ids = xp.argmax(last, axis=-1)
    prob = 1 / xp.sum(xp.exp(last - xp.max(last, axis=-1, keepdims=True)), axis=-1)
    return ids, prob, last.shape[0]


def _choice_host(xp, ids, prob, batch):
    if batch == 1:
        return int(ids.item()), float(prob.item())
    return np.array(ids), np.array(prob)


def _choice(xp, logits):
    """Return only the winning token and its probability to the host."""
    ids, prob, batch = _choice_lazy(xp, logits)
    if xp is not np:
        xp.eval(ids, prob)
    return _choice_host(xp, ids, prob, batch)

# Checkpoint loading -----------------------------------------------------------

@dataclass(frozen=True, slots=True)
class WeightStats:
    """Count shared weights once."""
    codec: str
    total_bytes: int
    ple_bytes: int
    quantized_bytes: int
    unquantized_bytes: int
    shards_read: int
    tensors_loaded: int
    vision_excluded: int
    quantized_bytes_per_weight: float


@dataclass(frozen=True, slots=True)
class Qwen4Weights:
    config: Qwen4Config
    xp: Any
    stats: WeightStats
    target: dict[str, Any]
    draft: dict[str, Any] | None
    ple_shards: tuple[Any, ...]
    layer_types: tuple[str, ...]
    ple_layer_idx: int | None
    ple_table: ShardedPLETable | None = None
    generation_eos_ids: tuple[int, ...] = ()


_HF_SUFFIXES = {
    "embed_tokens": "embed_tokens.weight", "lm_head": "lm_head.weight",
    "qkv.weight": "linear_attn.in_proj_qkv.weight", "z.weight": "linear_attn.in_proj_z.weight",
    "a.weight": "linear_attn.in_proj_a.weight", "b.weight": "linear_attn.in_proj_b.weight",
    "delta_conv.weight": "linear_attn.conv1d.weight", "delta_norm.weight": "linear_attn.norm.weight",
    "A_log": "linear_attn.A_log", "dt_bias": "linear_attn.dt_bias",
    "q_gate_proj.weight": "self_attn.q_proj.weight",
    "index_qk.weight": "self_attn.indexer.index_qk_proj.weight",
    "index_q_norm.weight": "self_attn.indexer.q_layernorm.weight",
    "index_k_norm.weight": "self_attn.indexer.k_layernorm.weight",
    "router.weight": "mlp.gate.weight", "shared_expert_gate.weight": "mlp.shared_expert_gate.weight",
    **{k + ".weight": "self_attn." + k + ".weight" for k in ("k_proj", "v_proj", "q_norm", "k_norm")},
    **{k: "mlp." + k for k in ("experts.gate_up_proj", "experts.down_proj")},
    **{k + ".weight": "mlp.shared_expert." + k + ".weight" for k in ("gate_proj", "up_proj", "down_proj")},
    **{key + "." + suffix: prefix + "." + name + ".weight"
       for key, prefix in (("attn_hc", "attn_hyper_connection"), ("mlp_hc", "mlp_hyper_connection"),
                           ("mixer", "hyper_connection_mixer"))
       for suffix, name in (("hc_norm.weight", "hc_norm"), ("down", "input_mix_weight_down"),
                            ("up", "input_mix_weight_up"), ("block_inject", "block_inject_weight"))},
}


def _hf_key(name, layer_types):
    prefix = ""
    first, _, rest = name.partition(".")
    if first.startswith("l") and first[1:].isdigit():
        i = int(first[1:])
        prefix, name = f"layers.{i}.", rest
        if name == "o_proj.weight":
            linear = layer_types[i] == "linear_attention"
            return prefix + ("linear_attn.out_proj.weight" if linear else "self_attn.o_proj.weight")
    return prefix + _HF_SUFFIXES.get(name, name)


def _weight_shapes(config, layer_types, ple_layer_idx):
    """Reuse the graph's two block layouts even for non-periodic checkpoints."""
    from selkie.models.qwen4 import qwen4_35b_a3b, qwen4_mtp

    cycle = qwen4_35b_a3b(config, layers=4, ple_layer_ids=())
    shapes = {w.name: w.shape for w in cycle.weight_packs[-1].weights}
    for i, kind in enumerate(layer_types):
        block = cycle.weight_packs[0 if kind == "linear_attention" else 3]
        shapes.update({f"l{i}." + w.name[3:]: w.shape for w in block.weights})
    shapes.update(qwen4_ple_weight_shapes(config, ple_layer_idx))
    draft = {w.name: w.shape for p in qwen4_mtp(config).weight_packs for w in p.weights}
    return shapes, draft


def _loader_config(config, codec, layer_types, ple_layer_idx):
    return qwen4_weight_config(config, codec, layer_types, ple_layer_idx)


def _use_q4(name, shape, codec, quantize_lm_head, expert_codec=None):
    eff = (expert_codec or codec) if ".experts." in name else codec
    return (eff == "q4_g64" and len(shape) >= 2 and shape[-1] % 64 == 0
            and name != "embed_tokens" and (name != "lm_head" or quantize_lm_head)
            and ".ple." not in name and "norm" not in name
            and not name.endswith((".a.weight", ".b.weight", ".ab", ".router.weight",
                                   ".shared_expert_gate.weight", ".block_inject", "_conv.weight")))


def _encode_weight(xp, name, w, codec, quantize_lm_head, expert_codec=None):
    from selkie.pack import pack_q4_g64

    if xp is np:
        w = np.asarray(w)
        if w.dtype == np.uint16:
            w = np.left_shift(w, 16, dtype=np.uint32).view(np.float32)
        else:
            w = np.asarray(w, dtype=np.float32)
    elif not isinstance(w, xp.array):
        w = xp.array(w)
    if xp is not np and w.dtype == xp.uint16:
        w = w.view(xp.bfloat16)
    if "norm" in name and not name.endswith(".delta_norm.weight"):
        w = w.astype(xp.float32) + 1.0
    elif _use_q4(name, w.shape, codec, quantize_lm_head, expert_codec):
        if xp is np:
            return pack_q4_g64(w, scale_dtype=np.float16)
        w = tuple(xp.quantize(w.astype(xp.float16), group_size=64, bits=4, mode="affine"))
    elif xp is not np and name.endswith((".A_log", ".dt_bias", ".router.weight",
                                         ".shared_expert_gate.weight")):
        w = w.astype(xp.float32)
    elif xp is not np:
        w = w.astype(xp.bfloat16)
    if xp is not np:
        xp.eval(*(w if isinstance(w, tuple) else (w,)))
    return w


def _read_safetensors(path, keys, consume):
    """Read only requested byte ranges, including in mixed vision/text shards."""
    import json
    from math import prod

    dtypes = {"BF16": "<u2", "F16": "<f2", "F32": "<f4", "F64": "<f8",
              "I32": "<i4", "I64": "<i8", "U32": "<u4", "U64": "<u8"}
    size = path.stat().st_size
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if not 0 < length <= min(100_000_000, size - 8):
            raise ValueError(f"invalid safetensors header in {path.name}")
        header = json.loads(stream.read(length))
        for key in sorted(keys, key=lambda k: header[k]["data_offsets"][0]):
            entry = header[key]
            start, end = entry["data_offsets"]
            shape = tuple(entry["shape"])
            dtype = np.dtype(dtypes[entry["dtype"]])
            if (any(type(d) is not int or d <= 0 for d in shape)
                    or not 0 <= start < end <= size - 8 - length or end - start != prod(shape) * dtype.itemsize):
                raise ValueError(f"invalid safetensors extent for {key}")
            stream.seek(8 + length + start)
            value = np.fromfile(stream, dtype=dtype, count=prod(shape)).reshape(shape)
            consume(key, value)
            del value


def _fuse_rows(xp, dest, prefix, key, *names):
    """Join like-coded projections one group at a time, including Q4 affine metadata."""
    parts = [dest.pop(prefix + name + ".weight") for name in names]
    if isinstance(parts[0], tuple):
        fused = tuple(xp.concatenate(column, axis=0) for column in zip(*parts))
    else:
        fused = xp.concatenate(parts, axis=0)
    if xp is not np:
        # Materialize before joining the next group so the backend can free the source rows.
        xp.eval(*(fused if isinstance(fused, tuple) else (fused,)))
    dest[prefix + key] = fused


def _load_weights(config, sources, xp, codec, quantize_lm_head, layer_types, ple_layer_idx, directory=None):
    import gc

    if xp is None:
        xp = np
    c, kinds, ple = _loader_config(config, codec, layer_types, ple_layer_idx)
    generation_eos_ids = ()
    if directory is not None:
        from selkie.serve.hf_loader import load_generation_eos_ids
        generation_eos_ids = load_generation_eos_ids(directory / "generation_config.json", c.vocab)
    shapes = _weight_shapes(c, kinds, ple)
    aliases = []
    for names, types in zip(shapes, (kinds, ("full_attention",))):
        side_names = {}
        for name in names:
            short = name.removesuffix(".weight").replace("experts.gate_up_proj", "moe_gu")
            short = short.replace("experts.down_proj", "moe_down")
            for alias in (name, short, _hf_key(name, types)):
                side_names[alias] = name
        aliases.append(side_names)
    target, draft = {}, {}
    excluded = loaded = shards = 0
    for source_idx, source in enumerate(sources):
        if source is None:
            continue
        files, selected = {}, {}
        for key in source:
            if "vision" in key or "visual" in key:
                excluded += 1
                continue
            short = key.removeprefix("model.").removeprefix("language_model.")
            side = int(source_idx == 1 or short.startswith("mtp."))
            short = short.removeprefix("mtp.")
            if side and short in ("embed_tokens", "embed_tokens.weight", "lm_head", "lm_head.weight"):
                continue
            if short in aliases[side]:
                selected[key] = side, aliases[side].get(short, short)
                files.setdefault(source[key] if directory is not None else None, []).append(key)

        def consume(key, value):
            nonlocal loaded
            side, name = selected[key]
            dest = draft if side else target
            if name in dest:
                raise ValueError(f"duplicate Qwen4 tensor {key}")
            shape = shapes[side][name]
            if isinstance(value, tuple):
                # Canonical WeightSpec fixtures can already contain affine Q4.
                # Decode the few exceptions that this engine keeps dense.
                if (len(value) != 3 or shape[-1] % 64 or value[0].shape != (*shape[:-1], shape[-1]//8)
                        or any(a.shape != (*shape[:-1], shape[-1]//64) for a in value[1:])
                        or value[0].dtype != np.uint32 or any(a.dtype != np.float16 for a in value[1:])):
                    raise ValueError(f"invalid Q4 geometry for {key}")
                if _use_q4(name, shape, c.codec, quantize_lm_head, c.expert_codec):
                    dest[name] = value if xp is np else tuple(xp.array(a) for a in value)
                    if xp is not np:
                        xp.eval(*dest[name])
                    loaded += 1
                    return
                value = unpack_q4_g64(*value)
            if tuple(value.shape) != shape:
                if "norm" in name and value.size == shape[0]:
                    value = value.reshape(shape)
                else:
                    raise ValueError(f"{key} expected {shape}, got {value.shape}")
            dest[name] = _encode_weight(xp, name, value, c.codec, quantize_lm_head, c.expert_codec)
            loaded += 1

        if directory is None:
            for key in selected:
                consume(key, source[key])
        else:
            for filename, keys in files.items():
                if not filename or (directory / filename).parent != directory:
                    raise ValueError("expected a local checkpoint shard filename")
                _read_safetensors(directory / filename, keys, consume)
                shards += 1
                gc.collect()
                if xp is not np:
                    xp.clear_cache()

    packed_bytes = packed_count = dense_bytes = 0
    for side, dest in enumerate((target, draft)):
        if side and not dest:
            break
        shared = {"embed_tokens", "lm_head"} if side else set()
        missing = shapes[side].keys() - dest.keys() - shared
        if missing:
            raise ValueError(f"missing Qwen4 tensor {min(missing)}")
        for i in range(1 if side else c.layers):
            prefix = f"l{i}."
            _fuse_rows(xp, dest, prefix, "shared_gu", "gate_proj", "up_proj")
            if xp is not np:
                if side or kinds[i] == "full_attention":
                    _fuse_rows(xp, dest, prefix, "qkv_idx", "q_gate_proj", "k_proj", "v_proj", "index_qk")
                else:
                    _fuse_rows(xp, dest, prefix, "qkvz", "qkv", "z")
                    _fuse_rows(xp, dest, prefix, "ab", "a", "b")
                if c.codec == "bf16":
                    for hc in ("attn_hc", "mlp_hc"):
                        dk, ik = f"{prefix}{hc}.down", f"{prefix}{hc}.block_inject"
                        if not isinstance(dest[dk], tuple) and not isinstance(dest[ik], tuple):
                            merged = xp.concatenate((dest.pop(dk), dest.pop(ik)), axis=0)
                            xp.eval(merged)
                            dest[f"{prefix}{hc}.down_inject"] = merged
        for value in dest.values():
            if isinstance(value, tuple):
                packed_bytes += sum(int(v.nbytes) for v in value)
                packed_count += int(value[0].size) * 8
            else:
                dense_bytes += int(value.nbytes)
        for name in shared:
            dest[name] = target[name]
    table = ShardedPLETable.load(c, ple, sources[0], directory)
    stats = WeightStats(c.codec, dense_bytes + packed_bytes, table.nbytes if table else 0,
                        packed_bytes, dense_bytes, shards, loaded, excluded,
                        packed_bytes / packed_count if packed_count else 0.0)
    return Qwen4Weights(c, xp, stats, target, draft or None, (), kinds, ple, table, generation_eos_ids)


def load_qwen4_weights_from_mapping(config, target_weights, draft_weights=None, *, codec=None,
                                    xp=None, quantize_lm_head=True, layer_types=None, ple_layer_idx=...):
    """Load canonical or Hugging Face tensors. Draft tables alias the target."""
    return _load_weights(config, (target_weights, draft_weights), xp, codec, quantize_lm_head,
                         layer_types, ple_layer_idx)


def load_qwen4_weights(model_dir, *, config=None, codec=None, xp=None, quantize_lm_head=True,
                       layer_types=None, ple_layer_idx=...):
    """Stream a local indexed text checkpoint. No network access or model code execution."""
    import json
    from pathlib import Path

    directory = Path(model_dir)
    if config is None:
        config = json.loads((directory / "config.json").read_text())
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    return _load_weights(config, (index["weight_map"],), xp, codec, quantize_lm_head,
                         layer_types, ple_layer_idx, directory)


@lru_cache(maxsize=4)
def _qsa_pool(mx):
    """Fuse the FP32 four-key sum and BF16 rounding across any number of blocks."""
    @mx.compile
    def pool(a, b, c, d):
        total = a.astype(mx.float32) + b.astype(mx.float32)
        total = total + c.astype(mx.float32) + d.astype(mx.float32)
        return (total * 0.25).astype(mx.bfloat16)

    return pool


@lru_cache(maxsize=4)
def _qsa_rms_rope_kernel(mx):
    """One SIMD group per head, including strided slices of fused projections."""
    source = """
        uint3 pos = thread_position_in_grid;
        uint lane = pos.x, batch = pos.z / x_shape[1], t = pos.z % x_shape[1];
        ulong src = batch*x_strides[0] + t*x_strides[1] + pos.y*x_strides[2];
        ulong dst = (ulong(pos.z)*x_shape[2] + pos.y)*D;
        float ss = 0.f;
        for (uint j = lane; j < D; j += 32) {
            float v = float(x[src + j*x_strides[3]]);
            ss = fma(v, v, ss);
        }
        float inv = rsqrt(simd_sum(ss) / float(D) + 1.e-6f);
        for (uint j = lane; j < R/2; j += 32) {
            uint k = j + R/2;
            float a = bf16_fence(float(x[src + j*x_strides[3]]) * inv * float(gain[j*gain_strides[0]]));
            float b = bf16_fence(float(x[src + k*x_strides[3]]) * inv * float(gain[k*gain_strides[0]]));
            float freq = pow(1.e7f, -2.f * float(j) / float(R ? R : 1));
            float phase = float(times[t]) * freq;
            float co = cos(phase), si = sin(phase);
            out[dst + j] = bfloat(bf16_fence(a*co - b*si));
            out[dst + k] = bfloat(bf16_fence(a*si + b*co));
        }
        for (uint j = R + lane; j < D; j += 32) {
            float v = float(x[src + j*x_strides[3]]) * inv * float(gain[j*gain_strides[0]]);
            out[dst + j] = bfloat(bf16_fence(v));
        }
    """
    return mx.fast.metal_kernel(name="selkie_q4_qsa_rms_rope", header=_HEADER, source=source,
                                input_names=["x", "gain", "times"], output_names=["out"],
                                ensure_row_contiguous=False)


def _index_query_rows(budget, position, steps, paths):
    window = resolve_index_budget_window(budget, position, steps)
    if paths is None or window.zero_dispatch or window.active_start == 0:
        return range(window.active_start, steps)
    # A late sibling can still be under budget. Its depth determines visibility.
    return tuple(i for i in range(window.active_start, steps) if position + len(paths[i]) > budget)


def sparse_indexer_attention(xp, config, q_and_gate, k_proj, v_proj, q_idx, k_raw,
                             q_norm_w, k_norm_w, idx_q_w, idx_k_w, kv_cache, index_blocks,
                             index_raw_tail, position, parents=None, *, return_indices=True):
    """Grouped attention with folded gains, immutable caches and path-local block pooling.

    The first result is the unrounded FP32 product of attention and the output
    gate. The next four are pending K, V, complete blocks and raw index keys.
    Selected token indices are in logical sequence order within each chosen block.
    Index queries may be dense or compacted to just the rows above budget.
    """
    batch, steps = q_and_gate.shape[:2]
    heads, kv, width = config.n_heads, config.kv_heads, config.head_dim
    ih, dim, rope, budget = config.index_heads, config.index_dim, config.rope_dim, config.budget
    if (not steps or position < 0 or heads % kv or budget < 4 or budget % 4
            or rope % 2 or not 0 <= rope <= min(width, dim) or config.kv_codec != "bf16"):
        raise ValueError("Invalid sparse attention dimensions, position or BF16 cache codec")
    if parents is not None and (len(parents) != steps or steps > 8):
        raise ValueError("Expected one parent per tree node, up to eight nodes")
    paths = None if parents is None else _tree_paths(parents)
    lengths = (range(position + 1, position + steps + 1) if paths is None else
               [position + len(path) for path in paths])
    prefix, remainder = divmod(position, 4)

    token_times = xp.array([n - 1 for n in lengths], dtype=xp.int32)

    def project(x, gain, times=token_times):
        if xp is not np:
            b, s, h, d = x.shape
            if gain.shape != (d,):
                raise ValueError("Expected one sparse attention gain per channel")
            return _qsa_rms_rope_kernel(xp)(
                inputs=[x, gain, times], template=[("D", d), ("R", rope)],
                grid=(32, h, b * s), threadgroup=(32, 1, 1),
                output_shapes=[x.shape], output_dtypes=[xp.bfloat16])[0]
        x = _rms(xp, _fp(xp, x), gain)
        if not rope:
            return x
        freq = 1e7 ** (-xp.arange(0, rope, 2, dtype=xp.float32) / rope)
        phase = times.astype(xp.float32)[None, :, None, None] * freq
        co, si = xp.cos(phase), xp.sin(phase)
        x = _fp(xp, x)
        a, b = x[..., :rope // 2], x[..., rope // 2:rope]
        return _bf(xp, xp.concatenate([a * co - b * si, a * si + b * co, x[..., rope:]], axis=-1))

    paired = q_and_gate.reshape((batch, steps, heads, 2 * width))
    q = project(paired[..., :width], q_norm_w)
    k = project(k_proj.reshape((batch, steps, kv, width)), k_norm_w)
    v = _bf(xp, v_proj.reshape(k.shape))
    raw = _bf(xp, k_raw.reshape((batch, steps, dim)))

    # A candidate only writes a pending key when it completes a group of four.
    # The first such group can start in the left-aligned committed raw tail.
    ends = [i for i, length in enumerate(lengths) if length % 4 == 0]
    blocks = xp.zeros_like(raw)
    if ends:
        stream = xp.concatenate([index_raw_tail[:, :remainder], raw], axis=1)
        if paths is None:
            groups = stream[:, :4 * len(ends)].reshape((batch, len(ends), 4, dim))
        else:
            addresses = [(list(range(remainder)) + [remainder + j for j in paths[i]])[-4:]
                         for i in ends]
            groups = xp.take(stream, xp.array(addresses, dtype=xp.int32), axis=1)
        if xp is np:
            pooled = _bf(xp, _fp(xp, groups).mean(axis=2, keepdims=True))
        else:
            pooled = _qsa_pool(xp)(*xp.split(groups, 4, axis=2))
        block_times = xp.array([lengths[i] - 4 for i in ends], dtype=xp.int32)
        completed = project(pooled, idx_k_w, block_times)[:, :, 0]
        slots = np.zeros(steps, np.int32)
        slots[ends] = np.arange(1, len(ends) + 1)
        records = xp.concatenate([blocks[:, :1], completed], axis=1)
        blocks = xp.take(records, xp.array(slots), axis=1)

    active = _index_query_rows(budget, position, steps, paths)
    if active:
        times = token_times
        if len(active) < steps:
            rows = slice(active.start, None) if paths is None else xp.array(active, dtype=xp.int32)
            times = token_times[rows]
            if q_idx.shape[1] == steps:
                q_idx = q_idx[:, rows]
        query = project(q_idx.reshape((batch, len(active), ih, dim)), idx_q_w, times)
        if paths is None:
            all_blocks = index_blocks[:, :prefix]
            if ends:
                all_blocks = xp.concatenate([all_blocks, completed], axis=1)

    def chronological(start, stop):
        ids = xp.arange(start, stop, dtype=xp.int32)
        return xp.broadcast_to(ids, (batch, stop - start))

    def select(i, length):
        if length <= budget:
            return chronological(0, length)
        count = length // 4
        if paths is None:
            keys = all_blocks[:, :count]
        else:
            keys = index_blocks[:, :prefix]
            fresh = [j for j in paths[i] if lengths[j] % 4 == 0]
            if fresh:
                new = xp.take(blocks, xp.array(fresh, dtype=xp.int32), axis=1)
                keys = xp.concatenate([keys, new], axis=1)
        dots = _fp(xp, query[:, active.index(i)]) @ xp.swapaxes(_fp(xp, keys), 1, 2)
        scores = xp.maximum(dots, 0).sum(axis=1) * float(np.float32(dim ** -.5))
        # Stable descending sort breaks score ties by earliest block. Even when
        # all complete blocks fit, their score order matters above the budget.
        scores = xp.where(xp.isfinite(scores), scores, -float("inf"))
        if xp is np:
            order = np.argsort(-scores, axis=-1, kind="stable")
        else:
            # Scores are nonnegative. Reserve a whole uint for both the
            # descending score and the ascending block ID, with invalids last.
            bits = (scores + 0.0).view(xp.uint32)
            # Complementing zero gives UINT_MAX, colliding with the invalid sentinel.
            bits = xp.where(scores < 0, xp.array(0xffffffff, dtype=xp.uint32),
                            xp.array(0x7f800000, dtype=xp.uint32) - bits)
            order = xp.argsort((bits.astype(xp.uint64) << 32) | xp.arange(count, dtype=xp.uint64),
                               axis=-1)
        keep = order[:, :budget // 4].astype(xp.int32)
        selected = (keep[..., None] * 4 + xp.arange(4, dtype=xp.int32)).reshape((batch, budget))
        if length % 4:
            selected = xp.concatenate([selected, chronological(count * 4, length)], axis=1)
        return selected

    keys = xp.concatenate([kv_cache[:, 0, :position], k], axis=1)
    values = xp.concatenate([kv_cache[:, 1, :position], v], axis=1)
    results, indices = [], []
    # All decode widths use the same single-query SDPA as tree nodes.
    # Keep the batched causal kernel for long prefills.
    prefill = steps > 8 and paths is None and xp is not np
    dense = steps - len(active) if prefill else 0
    if dense:
        # The attention kernel aligns the causal diagonal at the right edge of the key sequence.
        y = xp.fast.scaled_dot_product_attention(
            xp.swapaxes(q[:, :dense], 1, 2), xp.swapaxes(keys[:, :position + dense], 1, 2),
            xp.swapaxes(values[:, :position + dense], 1, 2), scale=width ** -.5, mask="causal")
        results.append(xp.swapaxes(y, 1, 2))
        if return_indices:
            indices.extend(chronological(0, lengths[i]) for i in range(dense))

    batch_ids = xp.arange(batch, dtype=xp.int32)[:, None]
    for i in range(dense, steps):
        length = lengths[i]
        if xp is not np and paths is None and length <= budget:
            if return_indices:
                indices.append(chronological(0, length))
            key = xp.swapaxes(keys[:, :length], 1, 2)
            value = xp.swapaxes(values[:, :length], 1, 2)
        else:
            ids = select(i, length)
            if return_indices:
                indices.append(ids)
            if paths is not None:
                # Logical pending positions refer to ancestors, never to siblings.
                path = xp.array(paths[i], dtype=xp.int32)
                nodes = xp.take(path, xp.maximum(ids - position, 0), axis=0)
                ids = xp.where(ids < position, ids, nodes + position)
            key = xp.swapaxes(keys[batch_ids, ids], 1, 2)
            value = xp.swapaxes(values[batch_ids, ids], 1, 2)
        if xp is np:
            grouped = q[:, i].reshape(batch, kv, heads // kv, width)
            logits = (grouped @ key.swapaxes(-1, -2)) * np.float32(width ** -.5)
            peak = logits.max(axis=-1, keepdims=True)
            live = peak != -np.inf
            p = np.exp(logits - np.where(live, peak, 0))
            p /= np.where(live, p.sum(axis=-1, keepdims=True), 1)
            results.append((p @ value).reshape(batch, 1, heads, width))
        else:
            y = xp.fast.scaled_dot_product_attention(q[:, i, :, None, :], key, value, scale=width ** -.5)
            results.append(xp.swapaxes(y, 1, 2))

    mixed = results[0] if len(results) == 1 else xp.concatenate(results, axis=1)
    out = _fp(xp, mixed) * _sigmoid(xp, paired[..., width:])
    return out.reshape((batch, steps, heads * width)), k, v, blocks, raw, indices

class Qwen4Engine:
    """Immutable weights shared by independent, synchronous-batch episodes.

    The NumPy reference uses FP32 Q4 inputs by default.
    Specify q4_act_dtype to compare both backends at the same precision.
    """

    def __init__(self, config: Qwen4Config, weights: Qwen4Weights, *, xp=None,
                 layer_types=None, ple_layer_idx=..., q4_act_dtype=None,
                 dispatch_hook: HybridICB4DispatchHook | None = None,
                 wipe_round_temps: bool | None = None,
                 max_verify_m: int | None = None,
                 draft_shortlist_ids: Sequence[int] | None = None,
                 draft_fifo_cap: int = 2048):
        self.config, self.weights = config, weights
        self.xp = weights.xp if xp is None else xp
        self.layer_types = weights.layer_types if layer_types is None else tuple(layer_types)
        self.ple_layer_idx = weights.ple_layer_idx if ple_layer_idx is ... else ple_layer_idx
        if (self.xp is not weights.xp or self.layer_types != weights.layer_types
                or self.ple_layer_idx != weights.ple_layer_idx):
            raise ValueError("Backend or layer schedule disagrees with loaded weights")
        if (config.kv_codec != "bf16" or config.budget < 4 or config.budget % 4
                or config.n_heads % config.kv_heads or config.H_v % config.H_k
                or config.rope_dim % 2 or config.rope_dim > min(config.head_dim, config.index_dim)):
            raise ValueError("Invalid Qwen4 head geometry, cache codec or sparse budget")
        if q4_act_dtype is None:
            q4_act_dtype = "float32" if self.xp is np else "float16"
        if q4_act_dtype not in ("float16", "float32") and not (
                self.xp is not np and q4_act_dtype == "bfloat16"):
            raise ValueError("Expected float16 or float32 Q4 activations, or supported bfloat16")
        self.q4_act_dtype = getattr(self.xp, q4_act_dtype)
        self.dispatch = MetalDispatch() if dispatch_hook is None else dispatch_hook
        # Metal can batch internal scrubs. External pending and episode close
        # always fence and wipe synchronously.
        self.wipe_round_temps = (self.xp is np) if wipe_round_temps is None else bool(wipe_round_temps)
        self.max_verify_m = min(config.max_verify_m if max_verify_m is None else max_verify_m, 8)
        self.draft_fifo_cap = max(0, int(draft_fifo_cap))
        self._shortlist_ids_np: np.ndarray | None = None
        self._shortlist_set: set[int] = set()
        self._static_lm_head: Any = None
        if draft_shortlist_ids is not None:
            self.enable_draft_shortlist(draft_shortlist_ids)

    def enable_draft_shortlist(self, static_ids: Sequence[int] | int = 32768) -> None:
        """DraftKLNeutral shortlist head for MTP draft only; target stays full vocab."""
        if isinstance(static_ids, int):
            n = min(static_ids, self.config.vocab)
            tail = max(0, min(self.config.vocab - self.config.eos, 276)) if self.config.eos >= n else 0
            if tail and n > tail:
                ids = np.concatenate([
                    np.arange(n - tail, dtype=np.int32),
                    np.arange(self.config.eos, self.config.eos + tail, dtype=np.int32),
                ])
            else:
                ids = np.arange(n, dtype=np.int32)
        else:
            ids = np.unique(np.asarray(static_ids, dtype=np.int32))
        if not ids.size or int(ids.min()) < 0 or int(ids.max()) >= self.config.vocab:
            raise ValueError("Invalid draft shortlist token IDs")
        ids = np.array(ids, dtype=np.int32, copy=True)
        ids.setflags(write=False)
        self._shortlist_ids_np = ids
        self._shortlist_set = set(ids.tolist())
        lm = self.weights.target["lm_head"]
        xp = self.xp
        idx = ids if xp is np else xp.array(ids, dtype=xp.int32)
        if isinstance(lm, tuple):
            sliced = tuple(a[idx] for a in lm)
            if xp is not np:
                xp.eval(*sliced)
            self._static_lm_head = sliced
        else:
            sliced = lm[idx]
            if xp is not np:
                xp.eval(sliced)
            self._static_lm_head = sliced

    def _record_draft_fifo(self, ep: Qwen4Episode, tokens: Sequence[int]) -> None:
        if self._shortlist_ids_np is None or self.draft_fifo_cap <= 0:
            return
        changed = False
        for raw_t in tokens:
            t = int(raw_t)
            if t not in self._shortlist_set and t not in ep.draft_fifo_set:
                if len(ep.draft_fifo) >= self.draft_fifo_cap:
                    evicted = ep.draft_fifo.pop(0)
                    ep.draft_fifo_set.discard(evicted)
                ep.draft_fifo.append(t)
                ep.draft_fifo_set.add(t)
                changed = True
        if changed:
            ep.draft_fifo_ver += 1

    def _draft_lm_head_logits(self, ep: Qwen4Episode, read):
        """Evaluate MTP lm_head over 32K static + <=2K episode FIFO if shortlist enabled."""
        if self._shortlist_ids_np is None:
            return self._linear(read, self.weights.draft["lm_head"]), None
        xp = self.xp
        static_logits = self._linear(read, self._static_lm_head, raw=True)
        if not ep.draft_fifo:
            return static_logits, None
        fifo_np = np.asarray(ep.draft_fifo, dtype=np.int32).copy()
        if ep.draft_fifo_head_ver != ep.draft_fifo_ver or ep.draft_fifo_head is None:
            old_head = ep.draft_fifo_head
            lm = self.weights.target["lm_head"]
            idx = fifo_np if xp is np else xp.array(fifo_np, dtype=xp.int32)
            fifo_head = tuple(a[idx] for a in lm) if isinstance(lm, tuple) else lm[idx]
            if xp is not np:
                xp.eval(*(fifo_head if isinstance(fifo_head, tuple) else (fifo_head,)))
            ep.draft_fifo_head = fifo_head
            ep._remember(fifo_head)
            ep.draft_fifo_head_ver = ep.draft_fifo_ver
            if old_head is not None:
                ep._retire(old_head, forget=True, force=True)
        fifo_logits = self._linear(read, ep.draft_fifo_head, raw=True)
        both = xp.concatenate([static_logits, fifo_logits], axis=-1)
        return both, fifo_np

    def open_episode(self, *, max_len=None, batch_size=1):
        xp = self.xp
        length = self.config.max_len if max_len is None else max_len
        specs = qwen4_slot_specs(self.config, max_len=length, batch_size=batch_size,
                                  layer_types=self.layer_types, ple_layer_idx=self.ple_layer_idx,
                                  mtp=self.weights.draft is not None)
        slots = {}
        for name, (shape, dtype) in specs.items():
            if dtype == "bf16":
                dtype = "float32" if xp is np else "bfloat16"
            if name.endswith(".ple_token_hist"):
                slots[name] = np.full(shape, self.config.eos, np.int64)
            else:
                slots[name] = xp.zeros(shape, dtype=getattr(xp, dtype))
        return Qwen4Episode(self, slots, length, batch_size)

    def _check(self, ep):
        if ep.closed or ep.engine is not self:
            raise RuntimeError("Closed or foreign episode")

    def close_episode(self, episode):
        ep = episode
        if ep.engine is not self:
            raise RuntimeError("Foreign episode")
        if ep.receipt is not None:
            return ep.receipt
        ep.closed = True
        ep._remember(ep.slots, ep.round_temps, ep.mtp_seed_token, ep.mtp_seed_prob, ep.draft_fifo_head)
        ep._remember(tuple(a for a, _ in ep._deferred.values()))
        buffers = ep._buffers
        wipe_buffers(self.xp, buffers)

        def is_zero(a):
            if isinstance(a, np.ndarray):
                return not a.ravel(order="K").view(np.uint8).any()
            return not np.asarray(a.view(self.xp.uint8)).any()

        zero = all(is_zero(a) for a in buffers.values())
        ep.round_temps.clear()
        ep.mtp_seed_token = ep.mtp_seed_prob = ep.mtp_seed_top2 = None
        ep.mtp_root = None
        ep.target_p_top1 = 0.0
        ep.draft_fifo.clear()
        ep.draft_fifo_set.clear()
        ep.draft_fifo_head = None
        ep.draft_fifo_ver = 0
        ep.draft_fifo_head_ver = -1
        ep.pos = ep.draft_pos = 0
        if not zero:
            raise RuntimeError("Episode wipe failed")
        ep.receipt = WipeReceipt(len(ep.slots), zero, ep._wiped_bytes + sum(a.nbytes for a in buffers.values()))
        ep._deferred.clear()
        ep._exported.clear()
        buffers.clear()
        return ep.receipt

    def _linear(self, x, w, *, raw=False):
        xp = self.xp
        if isinstance(w, tuple):
            y = self.dispatch.linear_q4(xp, x, w, self.q4_act_dtype)
        else:
            y = self.dispatch.linear_bf16(xp, x, w)
        return _fp(xp, y) if raw else _bf(xp, y)

    def _read(self, h, w, p, norm=None):
        xp, c = self.xp, self.config
        if xp is not np:
            if norm is None:
                norm = _hc_norm(xp, h, w[p+"hc_norm.weight"])
            if p+"down_inject" in w:
                _, _, _, hc_silu_div, hc_alpha, _ = _compiled_ops(xp, c.streams)
                both = self.dispatch.linear_bf16(xp, norm.reshape((*h.shape[:2], -1)), w[p+"down_inject"])
                u = hc_silu_div(both[..., :c.hc_rank])
                alpha = hc_alpha(both[..., c.hc_rank:])
            else:
                u, alpha = _hc_down_inject(xp, norm, w[p+"down"], w.get(p+"block_inject"),
                                           act_dtype=self.q4_act_dtype)
            return _hc_up_mix(xp, norm, u, w[p+"up"], act_dtype=self.q4_act_dtype), alpha

        flat = h.reshape((*h.shape[:2], -1))
        norm = _rms(xp, flat, w[p+"hc_norm.weight"], c.d_model)

        def mix(x, weight):
            # HC has no BF16 fence inside the rank bottleneck.
            if not isinstance(weight, tuple):
                return _project_np(x, weight)
            return self._linear(x, weight, raw=True)

        low = mix(norm, w[p+"down"]) / c.streams
        gate = _sigmoid(xp, mix(low * _sigmoid(xp, low), w[p+"up"]))
        x = (_fp(xp, norm) * gate).reshape(h.shape).mean(axis=-2)
        alpha = None
        if p+"block_inject" in w:
            z = self._dot(norm, w[p+"block_inject"])
            alpha = _bf(xp, 2 * _sigmoid(xp, z / c.streams))
        return _bf(xp, x), alpha

    def _inject(self, h, alpha, y):
        xp = self.xp
        if xp is not np:
            return _compiled_ops(xp, self.config.streams)[2](h, alpha, y)
        return _bf(xp, _fp(xp, h) + _fp(xp, alpha)[..., None] * _fp(xp, y)[..., None, :])

    def _inject_next(self, h, alpha, y, w, next_hc):
        if self.xp is np or next_hc is None:
            return self._inject(h, alpha, y), None
        return _hc_inject_norm(self.xp, h, alpha, y, w[next_hc+"hc_norm.weight"])

    def _dot(self, x, weight):
        return _linear_f32(self.xp, x, weight)

    def _moe(self, x, w, p):
        xp = self.xp
        ids, probs = _router_topk(xp, x, w[p+"router.weight"], self.config.top_k)
        routed = self.dispatch.moe_grouped(xp, x, ids, probs, w[p+"experts.gate_up_proj"],
                                           w[p+"experts.down_proj"], self.q4_act_dtype)
        if xp is not np:
            swiglu, moe_add_shared, *_ = _compiled_ops(xp, self.config.streams)
            g, u = xp.split(self._linear(x, w[p+"shared_gu"]), 2, axis=-1)
            shared = self._linear(swiglu(g, u), w[p+"down_proj.weight"])
            return moe_add_shared(routed, shared, self._dot(x, w[p+"shared_expert_gate.weight"]))
        g, u = xp.split(_fp(xp, self._linear(x, w[p+"shared_gu"])), 2, axis=-1)
        shared = self._linear(_bf(xp, g * _sigmoid(xp, g) * u), w[p+"down_proj.weight"])
        z = self._dot(x, w[p+"shared_expert_gate.weight"])
        sg = _bf(xp, _sigmoid(xp, _bf(xp, z)))
        return _bf(xp, routed + _bf(xp, sg * shared))

    def _ple(self, h, p, slots, pending):
        table, xp = self.weights.ple_table, self.xp
        tokens, parents = pending.tokens, pending.parents
        history, context = p+"ple_conv_hist", p+"ple_token_hist"
        w = self.weights.target
        pending.histories[context] = tokens
        if xp is np:
            rows = []
            out, _, _, _ = ple_forward_numpy(
                h, tokens, w, table, slots[history], slots[context], parents=parents,
                bf16_fence=True, folded_norms=True, prefix=p+"ple.", pending=rows, linear=self._linear)
            pending.histories[history] = rows[0]
            return out

        ids, _ = table.hash(tokens, slots[context], parents)
        emb = xp.array(table.lookup_bf16_bits(ids)).view(xp.bfloat16)
        prefix, d = p+"ple.", self.config.d_model

        def norm(x, key):
            flat = x.reshape((*tokens.shape, -1))
            return _rms(xp, flat, w[prefix+key+".weight"], d).reshape(h.shape)

        key = norm(self._linear(emb, w[prefix+"key_proj.weight"]), "norm_key")
        value = self._linear(emb, w[prefix+"value_proj.weight"])
        def rounded(x):
            return _fp(xp, _bf(xp, x))

        products = rounded(_fp(xp, key)*_fp(xp, norm(h, "norm_query")))
        gate = rounded(products.sum(-1, keepdims=True))
        gate = rounded(gate / d**.5)
        gate = rounded(xp.sign(gate)*xp.sqrt(xp.maximum(xp.abs(gate), 1e-6)))
        skip = _bf(xp, rounded(_sigmoid(xp, gate))*_fp(xp, value)[:, :, None, :])
        rows = norm(skip, "norm_conv").reshape((*tokens.shape, -1))
        pending.histories[history] = rows
        # PLE rounds the convolution before activation. DeltaNet keeps its fused SiLU.
        history_rows = xp.concatenate((slots[history], rows), axis=1)
        taps = _fp(xp, w[prefix+"conv1d.weight"][:, 0, :])
        indices = 9 + _ancestors(tokens.shape[1], 9, parents)[::-3]
        acc = xp.zeros(rows.shape, dtype=xp.float32)
        for tap, at in enumerate(indices):
            sample = xp.take(history_rows, xp.array(at, dtype=xp.int32), axis=1)
            acc = acc + _fp(xp, sample)*taps[:, tap]
        conv = rounded(acc)
        conv = _bf(xp, conv * _sigmoid(xp, conv))
        return _bf(xp, h + _bf(xp, skip + conv.reshape(h.shape)))

    def _delta(self, x, p, slots, pending, verify, *, final_state_only: bool = False):
        parents = _scan_parents(final_state_only, pending.parents, pending.tokens.shape[1], verify)
        xp, c, w = self.xp, self.config, self.weights.target
        B, S = x.shape[:2]
        hist, state = p+"delta_conv_hist", p+"delta_state"
        width = c.H_k * c.D_k
        if xp is np:
            qkv = self._linear(x, w[p+"qkv.weight"])
            z = self._linear(x, w[p+"z.weight"])
            a, b = self._linear(x, w[p+"a.weight"]), self._linear(x, w[p+"b.weight"])
        else:
            qkv, z = xp.split(self._linear(x, w[p+"qkvz"]), [2*width + c.H_v*c.D_v], axis=-1)
            a, b = xp.split(self._linear(x, w[p+"ab"]), 2, axis=-1)
        pending.histories[hist] = qkv
        conv = conv1d_silu(xp, qkv, slots[hist], w[p+"delta_conv.weight"], 1, parents)
        q, k, v = xp.split(conv, [width, 2*width], axis=-1)
        args = (xp, slots[state], q.reshape((B,S,c.H_k,c.D_k)), k.reshape((B,S,c.H_k,c.D_k)),
                v.reshape((B,S,c.H_v,c.D_v)), a, b, w[p+"A_log"], w[p+"dt_bias"])
        if verify:
            y, pending.delta_journals[state] = self.dispatch.delta_verify(*args, pending.parents)
        elif final_state_only:
            y, pending.delta_states[state] = self.dispatch.delta_scan(*args, final_state_only=True)
        else:
            y, pending.delta_states[state] = self.dispatch.delta_scan(*args)
        return _rms(xp, y.reshape(z.shape), w[p+"delta_norm.weight"], c.D_v, z)

    def _qsa(self, x, w, p, cache, slots, pending):
        xp, c = self.xp, self.config
        if xp is np:
            q, k, v = (self._linear(x, w[p+key+".weight"]) for key in ("q_gate_proj", "k_proj", "v_proj"))
            paths = None if pending.parents is None else _tree_paths(pending.parents)
            active = _index_query_rows(c.budget, pending.position, x.shape[1], paths)
            weight = w[p+"index_qk.weight"]

            # Take whole output rows, including the corresponding Q4 scales and biases.
            def rows(part):
                return tuple(a[part] for a in weight) if isinstance(weight, tuple) else weight[part]

            if len(active) == x.shape[1]:
                idx = self._linear(x, weight)
                iq, raw = idx[..., :-c.index_dim], idx[..., -c.index_dim:]
            else:
                raw = self._linear(x, rows(slice(-c.index_dim, None)))
                iq = None
                if active:
                    samples = x[:, active.start:] if paths is None else x[:, active]
                    iq = self._linear(samples, rows(slice(None, -c.index_dim)))
        else:
            qg, kv = 2*c.n_heads*c.head_dim, c.kv_heads*c.head_dim
            q, k, v, idx = xp.split(self._linear(x, w[p+"qkv_idx"]), [qg, qg+kv, qg+2*kv], axis=-1)
            iq, raw = idx[..., :-c.index_dim], idx[..., -c.index_dim:]
        y, k, v, blocks, raw, _ = sparse_indexer_attention(
            xp, self.config, q, k, v, iq, raw, w[p+"q_norm.weight"], w[p+"k_norm.weight"],
            w[p+"index_q_norm.weight"], w[p+"index_k_norm.weight"], slots[cache+"kv"],
            slots[cache+"index_blocks"], slots[cache+"index_raw_tail"], pending.position,
            pending.parents, return_indices=False)
        pending.attention[cache] = (k, v, blocks, raw)
        return _bf(xp, y)


    def _tokens(self, ep, tokens, *, active_m=None):
        self._check(ep)
        a = np.asarray(tokens)
        if a.ndim <= 1:
            a = a.reshape(ep.batch_size, -1)
        if active_m is not None:
            if (a.ndim != 2 or not isinstance(active_m, (int, np.integer))
                    or not 1 <= active_m <= a.shape[1]):
                raise ValueError("Invalid active verification width")
            a = a[:, :active_m]
        if (a.ndim != 2 or a.shape[0] != ep.batch_size or not a.size or a.dtype.kind not in "iu"
                or np.any(a < 0) or np.any(a >= self.config.vocab)):
            raise ValueError("Expected nonempty [batch, steps] vocabulary IDs")
        return a.astype(np.int64, copy=True)

    @contextmanager
    def _dispatch_round(self, ep, pending, kind):
        ep.round_temps.bind_pending(pending)
        try:
            self.dispatch.begin_round(ep, kind)
            try:
                yield
            finally:
                self.dispatch.end_round(ep, kind)
        except BaseException:
            # There is no returned pending object for the caller to release.
            self._release(ep, pending, force=True)
            if kind == "mtp":
                self._release(ep, "tentative", force=True)
            raise

    def _forward(self, ep, tokens, *, parents=None, verify=False, features=None,
                 slots=None, position=None, last_only=False, final_state_only: bool = False):
        parents = _scan_parents(final_state_only, parents, tokens.shape[1], verify)
        xp, c = self.xp, self.config
        draft = features is not None
        slots = ep.slots if slots is None else slots
        if position is None:
            position = ep.draft_pos if draft else ep.pos
        depth = tokens.shape[1] if parents is None else max(map(len, _tree_paths(parents)))
        if position + depth > ep.max_len:
            raise ValueError("Episode capacity exceeded")
        w = self.weights.draft if draft else self.weights.target
        kind = "mtp" if draft else "verify" if verify else "scan"
        pending = PendingVerify(position, parents, tokens)
        with self._dispatch_round(ep, pending, kind):
            e = _bf(xp, w["embed_tokens"][xp.array(tokens.astype(np.int32))])
            if draft:
                e = self._linear(_rms(xp, e, w["pre_fc_norm_embedding.weight"]), w["fc_embedding.weight"])
                flat = features.reshape((*tokens.shape, -1))
                h = _rms(xp, flat, w["pre_fc_norm_hidden.weight"])
                h = self._linear(h.reshape(features.shape), w["fc_hidden.weight"])
                h = _bf(xp, e[:, :, None] + h)
            else:
                h = xp.broadcast_to(e[:, :, None], (*tokens.shape, c.streams, c.d_model))
            layers = ("full_attention",) if draft else self.layer_types
            norm = None
            for i, layer in enumerate(layers):
                p = f"l{i}."
                if not draft and i == self.ple_layer_idx:
                    h, norm = self._ple(h, p, slots, pending), None
                x, alpha = self._read(h, w, p+"attn_hc.", norm)
                if layer == "linear_attention":
                    y = self._delta(x, p, slots, pending, verify, final_state_only=final_state_only)
                else:
                    y = self._qsa(x, w, p, "mtp."+p if draft else p, slots, pending)
                y = self._linear(y, w[p+"o_proj.weight"])
                h, norm = self._inject_next(h, alpha, y, w, p+"mlp_hc.")
                x, alpha = self._read(h, w, p+"mlp_hc.", norm)
                next_hc = "mixer." if i+1 == len(layers) else f"l{i+1}.attn_hc."
                if not draft and i+1 == self.ple_layer_idx:
                    next_hc = None
                h, norm = self._inject_next(h, alpha, self._moe(x, w, p), w, next_hc)
            pending.wide_hidden = h
            if last_only and norm is not None:
                norm = norm[:, -1:]
            read, _ = self._read(h[:, -1:] if last_only else h, w, "mixer.", norm)
            if draft and self._shortlist_ids_np is not None:
                pending.logits, pending.fifo_ids = self._draft_lm_head_logits(ep, read)
                pending.shortlist = True
            else:
                pending.logits = self._linear(read, w["lm_head"])
                pending.fifo_ids = None
                pending.shortlist = False
            return pending

    def _release(self, ep, key, *, keep_outputs=False, force=False):
        buffers = ep.round_temps.get(key)
        if buffers is not None:
            if keep_outputs:
                # Public handles stay usable until the episode closes.
                ep._remember(key.logits, key.wide_hidden)
                buffers = {k: v for k, v in buffers.items() if k not in ("logits", "wide_hidden")}
            del ep.round_temps[key]
            pending = isinstance(key, PendingVerify)
            external = pending and isinstance(buffers, tuple)
            ep._retire(buffers, forget=not pending, force=force or external)

    def _stage(self, slots, pending, path, *, draft=False):
        """Build all writes before publishing any, with no full KV snapshot."""
        xp = self.xp
        start, end = pending.position, pending.position + len(path)
        scope = "draft." if draft else "target."
        indices = xp.array(path, dtype=xp.int32)
        writes = []

        def put(key, value, where=Ellipsis):
            writes.append((slots, key, where, value))

        for key, value in pending.delta_states.items():
            # When per-round scrub is active on device, decouple slot storage from
            # pending before wipe_buffers; otherwise transfer ownership with 0 copy.
            if xp is not np and self.wipe_round_temps:
                value = xp.take(value, xp.arange(value.shape[0]), axis=0)
            put(key, value, None if xp is not np else Ellipsis)
        for key, journal in pending.delta_journals.items():
            put(key, self.dispatch.delta_commit(xp, slots[key], journal, path),
                None if xp is not np else Ellipsis)
        for key, data in pending.histories.items():
            old = slots[key]
            mod = np if isinstance(old, np.ndarray) else xp
            ids = path if mod is np else indices
            tail = mod.concatenate([old, data[:, ids]], axis=1)
            put(key, tail[:, -old.shape[1]:], None if mod is not np else Ellipsis)
        for p, (k, v, blocks, raw) in pending.attention.items():
            put(p+"kv", xp.stack([k[:, indices], v[:, indices]], axis=1),
                (slice(None), slice(None), slice(start, end)))
            if end // 4 > start // 4:
                which = indices[3-start%4::4]
                put(p+"index_blocks", blocks[:, which], (slice(None), slice(start//4, end//4)))
            previous = slots[p+"index_raw_tail"]
            rem = end % 4
            tail = xp.zeros_like(previous)
            if rem:
                sequence = xp.concatenate([previous[:, :start%4], raw[:, indices]], axis=1)
                tail[:, :rem] = sequence[:, -rem:]
            put(p+"index_raw_tail", tail, None if xp is not np else Ellipsis)
        put(scope+"wide_hidden", xp.take(pending.wide_hidden, indices[-1:], axis=1)[:, 0],
            None if xp is not np else Ellipsis)
        put(scope+"lengths", xp.full(slots[scope+"lengths"].shape, end, dtype=xp.int32),
            None if xp is not np else Ellipsis)
        return writes

    def _rollback_draft_fifo(self, ep: Qwen4Episode, fifo_snap) -> None:
        ep.draft_fifo, ep.draft_fifo_set, ep.draft_fifo_ver = fifo_snap
        if ep.draft_fifo_head is not None and ep.draft_fifo_head_ver != ep.draft_fifo_ver:
            old_head = ep.draft_fifo_head
            ep.draft_fifo_head = None
            ep.draft_fifo_head_ver = -1
            ep._retire(old_head, forget=True, force=True)

    def _set_mtp_seed(self, ep: Qwen4Episode, seed, prob, top2, *, root=None) -> None:
        old_tok, old_prob = ep.mtp_seed_token, ep.mtp_seed_prob
        ep.mtp_root = root
        ep._remember(seed, prob)
        ep.mtp_seed_token, ep.mtp_seed_prob, ep.mtp_seed_top2 = seed, prob, top2
        if isinstance(old_tok, np.ndarray) or isinstance(old_prob, np.ndarray):
            ep._retire((old_tok, old_prob), forget=True, force=True)

    def _prepare_publish(self, writes, *, extra_eval=()):
        """Validate targets and materialize all slot updates before mutating any live slot."""
        xp = self.xp
        staged = []
        eval_list = []
        for container, key, where, value in writes:
            dest = container[key]
            if isinstance(dest, np.ndarray):
                if where is not None and (not dest.flags.writeable or dest[where].shape != value.shape):
                    raise ValueError("Invalid commit destination")
                staged.append((container, key, where, value, True))
                continue
            if where is None:
                new_val = value
            else:
                # Shallow refcount copy creates a distinct handle so slice-update does
                # not mutate container[key] until xp.eval succeeds across all writes.
                new_val = xp.array(dest)
                new_val[where] = value
            staged.append((container, key, None, new_val, False))
            if xp is not np and isinstance(new_val, xp.array):
                eval_list.append(new_val)
        if xp is not np:
            eval_list.extend(a for a in extra_eval if isinstance(a, xp.array))
            if eval_list:
                xp.eval(*eval_list)
        return staged

    def _apply_publish(self, prepared):
        """Apply already-validated, materialized writes into episode slots."""
        retired = []
        for container, key, where, value, is_np in prepared:
            if not is_np or where is None:
                if isinstance(container, _EpisodeSlots):
                    episode = container._episode
                    retired.append(container[key])
                container[key] = value
            else:
                container[key][where] = value
        if retired:
            episode._retire(retired, forget=True)

    def _publish(self, writes, *, extra_eval=()):
        prepared = self._prepare_publish(writes, extra_eval=extra_eval)
        self._apply_publish(prepared)

    def _prefill(self, ep, token_ids, init_mtp, last_only, *, final_state_only: bool = False):
        tokens = self._tokens(ep, token_ids)
        draft = init_mtp and self.weights.draft is not None
        if draft and ep.pos != ep.draft_pos:
            raise RuntimeError("MTP prefix is out of sync")
        if draft and ep.pos > 0:
            raise RuntimeError("MTP prefill requires a fresh episode; use verify_mtp to advance")
        if ep.pos + tokens.shape[1] > ep.max_len:
            raise ValueError("Episode capacity exceeded")
        fifo_snap = (list(ep.draft_fifo), set(ep.draft_fifo_set), ep.draft_fifo_ver)
        target = mtp = None
        try:
            if ep.batch_size == 1:
                self._record_draft_fifo(ep, tokens[0].tolist())
            path = list(range(tokens.shape[1]))
            target = self._forward(ep, tokens, last_only=last_only, final_state_only=final_state_only)
            writes = self._stage(ep.slots, target, path)
            seed = prob = top2 = draft_logits = draft_hidden = None
            if not draft:
                ids, prob_arr, batch = _choice_lazy(self.xp, target.logits)
                prepared = self._prepare_publish(writes, extra_eval=(ids, prob_arr))
                bonus, target_p = _choice_host(self.xp, ids, prob_arr, batch)
            else:
                bonus, target_p = _choice(self.xp, target.logits)
                if ep.batch_size == 1:
                    self._record_draft_fifo(ep, [int(bonus)])
                shifted = np.concatenate([tokens[:, 1:], np.asarray(bonus).reshape(-1, 1)], axis=1)
                mtp = self._forward(ep, shifted, features=target.wide_hidden, last_only=last_only)
                writes.extend(self._stage(ep.slots, mtp, path, draft=True))
                draft_logits, draft_hidden = mtp.logits, mtp.wide_hidden
                id0, p0, id1, p1, tied, last_l, has_second = _top2_lazy(self.xp, draft_logits)
                prepared = self._prepare_publish(writes, extra_eval=(draft_logits, id0, p0, id1, p1, tied))
                s_ids = self._shortlist_ids_np if mtp.shortlist else None
                rows = _top2_host(self.xp, id0, p0, id1, p1, tied, last_l, has_second,
                                  static_ids=s_ids, fifo_ids=mtp.fifo_ids)
                if ep.batch_size == 1:
                    top2 = rows[0]
                    seed, prob = top2[0]
                else:
                    seed = np.array([r[0][0] for r in rows])
                    prob = np.array([r[0][1] for r in rows])
            self._apply_publish(prepared)
            ep.pos += len(path)
            ep._remember(bonus)
            self._set_mtp_seed(ep, seed, prob, top2, root=bonus if draft and ep.batch_size == 1 else None)
            if ep.batch_size == 1:
                ep.target_p_top1 = float(target_p)
            if draft:
                ep.draft_pos = ep.pos
            return PrefillResult(target.logits, bonus, target.wide_hidden, seed, prob, draft_logits, draft_hidden)
        except Exception:
            self._rollback_draft_fifo(ep, fifo_snap)
            raise
        finally:
            if mtp is not None:
                self._release(ep, mtp, keep_outputs=True)
            if target is not None:
                self._release(ep, target, keep_outputs=True)

    def prefill(self, episode, token_ids, *, init_mtp=True, final_state_only: bool = False) -> PrefillResult:
        """Prefill all outputs, optionally requiring a chain-only DeltaNet scan."""
        return self._prefill(episode, token_ids, init_mtp, False, final_state_only=final_state_only)

    def step(self, episode, token_id) -> StepResult:
        self._check(episode)
        if np.size(token_id) != episode.batch_size:
            raise ValueError("Expected one token per batch member")
        result = self._prefill(episode, token_id, False, True)
        return StepResult(result.logits, result.next_token, result.wide_hidden)

    def _verify_candidates(self, episode, tokens, *, parents=None, active_m=None, external=True) -> PendingVerify:
        tokens = self._tokens(episode, tokens, active_m=active_m)
        if active_m is not None and parents is not None:
            parents = parents[:active_m]
        steps = tokens.shape[1]
        if steps > self.max_verify_m:
            raise ValueError("Verification width exceeds the configured limit")
        if parents is not None:
            parents = tuple(_dn_parents(parents, steps))
            _tree_paths(parents)
            if parents == tuple(range(-1, steps-1)):
                parents = None
        pending = self._forward(episode, tokens, parents=parents, verify=True)
        pending.external = external
        if external:
            episode.round_temps.bind_pending(pending)
        return pending

    def verify_candidates(self, episode, tokens, *, parents=None, active_m=None) -> PendingVerify:
        return self._verify_candidates(episode, tokens, parents=parents, active_m=active_m, external=True)

    def commit_candidates(self, episode, pending: PendingVerify, accepted_path: Sequence[int]) -> int:
        self._check(episode)
        if pending not in episode.round_temps or pending.position != episode.pos:
            raise RuntimeError("Stale or foreign verification")
        path = list(accepted_path)
        parent = -1
        for i in path:
            if (not isinstance(i, (int, np.integer)) or not 0 <= i < pending.tokens.shape[1]
                    or (i-1 if pending.parents is None else pending.parents[i]) != parent):
                raise ValueError("Expected a connected root-to-node path")
            parent = i
        if path:
            self._publish(self._stage(episode.slots, pending, path))
            episode.pos += len(path)
            self._set_mtp_seed(episode, None, None, None)
        self._release(episode, pending)
        return len(path)


    def _check_mtp(self, ep):
        self._check(ep)
        if ep.batch_size != 1:
            raise ValueError("Greedy MTP decoding requires one sequence")
        if self.weights.draft is None or ep.mtp_seed_token is None or ep.pos != ep.draft_pos:
            raise RuntimeError("MTP requires a target-conditioned draft prefix")

    def draft_mtp(self, episode, num_draft=1) -> DraftResult:
        ep, xp = episode, self.xp
        self._check_mtp(ep)
        if not 1 <= num_draft <= min(3, self.max_verify_m - 1):
            raise ValueError("Draft length must fit the verification window")
        if ep.pos + 1 + num_draft > ep.max_len:
            raise ValueError("Draft exceeds episode capacity")
        self._release(ep, "tentative")
        tokens, probs = [ep.mtp_seed_token], [ep.mtp_seed_prob]
        if num_draft == 1:
            return DraftResult(tokens, probs)
        # Leave the exact MTP prefix intact. Only the chained steps need a
        # speculative view, bounded to one layer and the current prefix.
        shadow = ep.round_temps["tentative"] = _EpisodeSlots(ep)
        for name, value in ep.slots.items():
            if name.startswith("mtp.") or name.startswith("draft."):
                limit = ep.pos + num_draft - 1
                if name.endswith(".kv"):
                    value = value[:, :, :limit]
                elif name.endswith(".index_blocks"):
                    value = value[:, :(limit+3)//4]
                shadow[name] = value.copy() if xp is np else xp.take(value, xp.arange(1), axis=0)
        for i in range(num_draft-1):
            item = self._forward(ep, np.array([[tokens[-1]]]), slots=shadow, position=ep.pos+i,
                                 features=shadow["draft.wide_hidden"][:, None], last_only=True)
            try:
                id0, p0, id1, p1, tied, last_l, has_second = _top2_lazy(xp, item.logits)
                prepared = self._prepare_publish(self._stage(shadow, item, [0], draft=True),
                                                 extra_eval=(id0, p0, id1, p1, tied))
                s_ids = self._shortlist_ids_np if item.shortlist else None
                token, prob = _top2_host(xp, id0, p0, id1, p1, tied, last_l, has_second,
                                         static_ids=s_ids, fifo_ids=item.fifo_ids)[0][0]
                self._apply_publish(prepared)
                tokens.append(token)
                probs.append(prob)
            finally:
                self._release(ep, item)
        return DraftResult(tokens, probs)

    def _batched_mtp_wave(self, ep, branch_tokens, branch_features, kv_b, blocks_b, tail_b, position):
        """Run one level-batched MTP forward pass across B independent sibling branches."""
        xp = self.xp
        b = len(branch_tokens)
        toks = np.asarray(branch_tokens, dtype=np.int64).reshape(b, 1)
        shadow = {
            "mtp.l0.kv": kv_b,
            "mtp.l0.index_blocks": blocks_b,
            "mtp.l0.index_raw_tail": tail_b,
        }
        w = self.weights.draft
        pending = PendingVerify(position, None, toks)
        fifo_ids = None
        with self._dispatch_round(ep, pending, "mtp"):
            e = _bf(xp, w["embed_tokens"][xp.array(toks.astype(np.int32))])
            e = self._linear(_rms(xp, e, w["pre_fc_norm_embedding.weight"]), w["fc_embedding.weight"])
            flat = branch_features.reshape((b, 1, -1))
            h = _rms(xp, flat, w["pre_fc_norm_hidden.weight"])
            h = self._linear(h.reshape(branch_features.shape), w["fc_hidden.weight"])
            h = _bf(xp, e[:, :, None] + h)
            x, alpha = self._read(h, w, "l0.attn_hc.")
            y = self._qsa(x, w, "l0.", "mtp.l0.", shadow, pending)
            y = self._linear(y, w["l0.o_proj.weight"])
            h, norm = self._inject_next(h, alpha, y, w, "l0.mlp_hc.")
            x, alpha = self._read(h, w, "l0.mlp_hc.", norm)
            h, norm = self._inject_next(h, alpha, self._moe(x, w, "l0."), w, "mixer.")
            read, _ = self._read(h, w, "mixer.", norm)
            if self._shortlist_ids_np is not None:
                logits, fifo_ids = self._draft_lm_head_logits(ep, read)
                pending.fifo_ids = fifo_ids
                s_ids = self._shortlist_ids_np
            else:
                logits, fifo_ids, s_ids = self._linear(read, w["lm_head"]), None, None
            top2 = _top2_from_logits(xp, logits, static_ids=s_ids, fifo_ids=fifo_ids)
            k, v, blocks, raw = pending.attention["mtp.l0."]
        # The caller transfers the wave results to the tentative tree. No
        # separate episode-long owner is needed for the wiped host metadata.
        ep.round_temps.pop(pending)
        if isinstance(fifo_ids, np.ndarray) and fifo_ids.flags.writeable:
            fifo_ids.fill(0)
        toks.fill(0)
        return top2, h, (k, v, blocks, raw)

    def draft_tree_mtp(self, episode, *, max_m=4, adaptive=True) -> TreeDraftResult:
        """Level-batched Best-First Sibling Tree-MTP (0-2 extra calls) with p_top1 gating."""
        ep, xp = episode, self.xp
        self._check_mtp(ep)
        if not 2 <= max_m <= self.max_verify_m:
            raise ValueError("Tree max_m must fit [2, max_verify_m]")
        self._release(ep, "tentative")
        p0 = float(ep.target_p_top1)
        if adaptive:
            if p0 < 0.55 and max_m >= 3:
                target_m = 3
            elif p0 < 0.78:
                target_m = min(4, max_m)
            else:
                target_m = max_m
        else:
            target_m = max_m
        if ep.max_len - ep.pos < 2:
            raise ValueError("Draft exceeds episode capacity")
        target_m = min(target_m, ep.max_len - ep.pos)
        if ep.mtp_seed_top2 is None or target_m <= 2:
            return TreeDraftResult([int(ep.mtp_seed_token)], (-1, 0), 0, p0)
        (c1, p1), (c2, p2) = ep.mtp_seed_top2
        if target_m == 3 or ep.pos + 1 >= ep.max_len:
            return TreeDraftResult([c1, c2], (-1, 0, 0), 0, p0)

        # Wave 1 (1 batched B=2 MTP call for both depth-1 siblings [c1, c2]).
        pos = ep.pos
        n_blk0 = pos // 4
        kv0 = ep.slots["mtp.l0.kv"][:, :, :pos]
        blk0 = ep.slots["mtp.l0.index_blocks"][:, :max(1, n_blk0)]
        tail0 = ep.slots["mtp.l0.index_raw_tail"]
        h0 = ep.slots["draft.wide_hidden"][:, None]
        kv_b2 = xp.broadcast_to(kv0, (2, *kv0.shape[1:]))
        blk_b2 = xp.broadcast_to(blk0, (2, *blk0.shape[1:]))
        tail_b2 = xp.broadcast_to(tail0, (2, *tail0.shape[1:]))
        h_b2 = xp.broadcast_to(h0, (2, *h0.shape[1:]))
        top2_w1, h_w1, attn_w1 = self._batched_mtp_wave(ep, [c1, c2], h_b2, kv_b2, blk_b2, tail_b2, pos)
        ep.round_temps["tentative"] = {"h_w1": h_w1, "attn_w1": attn_w1}
        mtp_calls = 1

        # Precomputed depth-2 candidates under c1 (idx 0) and c2 (idx 1).
        d1_probs = (p1, p2)
        d2_pool = sorted(
            [(d1_probs[bi] * q, tok, bi, ci)
             for bi in (0, 1) for ci, (tok, q) in enumerate(top2_w1[bi])],
            key=lambda row: -row[0],
        )
        # Wave 2 (1 batched B<=3 MTP call): for M=4 only when best depth-2 beats c2 (unlocks depth-3);
        # for M>=5 expand top min(3, target_m - 3) depth-2 nodes in one batched call.
        d3_map: dict[tuple[int, int], tuple[tuple[int, float], tuple[int, float]]] = {}
        need_w2 = ep.pos + 3 < ep.max_len and (
            target_m >= 5 or (target_m == 4 and d2_pool[0][0] > p2)
        )
        if need_w2:
            n_d2 = 1 if target_m == 4 else min(3, target_m - 3)
            chosen_d2 = d2_pool[:n_d2]
            src_idx = np.array([row[2] for row in chosen_d2], dtype=np.int32)
            src_arr = src_idx if xp is np else xp.array(src_idx, dtype=xp.int32)
            k1, v1, blk1, raw1 = attn_w1
            kv_new = xp.stack([k1[src_arr], v1[src_arr]], axis=1)
            kv_b3 = xp.concatenate([xp.broadcast_to(kv0, (n_d2, *kv0.shape[1:])), kv_new], axis=2)
            if (pos + 1) % 4 == 0:
                if n_blk0 == 0:
                    blk_b3 = blk1[src_arr]
                else:
                    blk_base = ep.slots["mtp.l0.index_blocks"][:, :n_blk0]
                    blk_b3 = xp.concatenate([xp.broadcast_to(blk_base, (n_d2, *blk_base.shape[1:])),
                                             blk1[src_arr]], axis=1)
                tail_b3 = xp.zeros((n_d2, *tail0.shape[1:]), dtype=tail0.dtype)
            else:
                blk_b3 = xp.broadcast_to(blk0, (n_d2, *blk0.shape[1:]))
                tail_b3 = xp.zeros((n_d2, *tail0.shape[1:]), dtype=tail0.dtype)
                prev_rem = pos % 4
                seq_r = xp.concatenate([
                    xp.broadcast_to(tail0[:, :prev_rem], (n_d2, prev_rem, tail0.shape[-1])),
                    raw1[src_arr],
                ], axis=1)
                if xp is np:
                    tail_b3[:, :prev_rem + 1] = seq_r
                else:
                    tail_b3 = xp.concatenate([seq_r, tail_b3[:, prev_rem + 1:]], axis=1)
            top2_w2, h_w2, attn_w2 = self._batched_mtp_wave(
                ep, [row[1] for row in chosen_d2], h_w1[src_arr], kv_b3, blk_b3, tail_b3, pos + 1,
            )
            ep.round_temps["tentative"]["h_w2"] = h_w2
            ep.round_temps["tentative"]["attn_w2"] = attn_w2
            mtp_calls = 2
            for idx_w2, (_, _, bi, ci) in enumerate(chosen_d2):
                d3_map[(bi, ci)] = top2_w2[idx_w2]

        # Global best-first connected subtree selection over Wave 1 + Wave 2 candidates.
        # Children have score <= parent score, so topological parent < child order is automatic.
        frontier = [(p1, c1, 0, ("d1", 0)), (p2, c2, 0, ("d1", 1))]
        draft_toks: list[int] = []
        parents: list[int] = [-1]
        while len(draft_toks) < target_m - 1 and frontier:
            best_i = max(range(len(frontier)), key=lambda i: frontier[i][0])
            score, tok, p_node, key = frontier.pop(best_i)
            nid = len(draft_toks) + 1
            draft_toks.append(tok)
            parents.append(p_node)
            if key is None:
                continue
            kind, meta = key
            if kind == "d1":
                for ci, (g_tok, g_q) in enumerate(top2_w1[meta]):
                    frontier.append((score * g_q, g_tok, nid, ("d2", (meta, ci))))
            elif kind == "d2" and meta in d3_map:
                for r_tok, r_q in d3_map[meta]:
                    frontier.append((score * r_q, r_tok, nid, None))
        return TreeDraftResult(draft_toks, tuple(parents), mtp_calls, p0)

    def verify_mtp(self, episode, root_token, draft_tokens, *, parents=None, commit=True) -> VerifyResult:
        ep, xp = episode, self.xp
        self._check_mtp(ep)
        if not isinstance(root_token, (int, np.integer)) or root_token != ep.mtp_root:
            raise ValueError("MTP root must match the target token conditioning the draft prefix")
        tokens = [root_token, *draft_tokens]
        pending = self._verify_candidates(ep, tokens, parents=parents, external=False)
        repair = None
        fifo_snap = (list(ep.draft_fifo), set(ep.draft_fifo_set), ep.draft_fifo_ver)
        try:
            log_m = _fp(xp, pending.logits[0])
            preds_arr = xp.argmax(log_m, axis=-1)
            probs_arr = 1.0 / xp.sum(xp.exp(log_m - xp.max(log_m, axis=-1, keepdims=True)), axis=-1)
            if xp is not np:
                xp.eval(preds_arr, probs_arr)
            preds = np.asarray(preds_arr).tolist()
            probs = np.asarray(probs_arr).tolist()
            path = [0]
            for i in range(1, len(tokens)):
                parent = i-1 if parents is None else parents[i]
                if parent == path[-1] and tokens[i] == preds[parent]:
                    path.append(i)
            bonus = int(preds[path[-1]])
            emitted = tuple([tokens[i] for i in path[1:]] + [bonus])
            t_p1 = float(probs[path[-1]])
            if commit:
                self._release(ep, "tentative")
                self._record_draft_fifo(ep, emitted)
                features = pending.wide_hidden[:, xp.array(path, dtype=xp.int32)]
                # Each exact feature conditions the *following* token, including
                # the new bonus. Only the last row needs a vocabulary projection.
                shifted = np.array([[preds[i] for i in path]], np.int64)
                repair = self._forward(ep, shifted, features=features, last_only=True)
                writes = self._stage(ep.slots, pending, path)
                writes.extend(self._stage(ep.slots, repair, list(range(len(path))), draft=True))
                id0, p0, id1, p1, tied, last_l, has_second = _top2_lazy(xp, repair.logits)
                prepared = self._prepare_publish(writes, extra_eval=(id0, p0, id1, p1, tied))
                s_ids = self._shortlist_ids_np if repair.shortlist else None
                top2 = _top2_host(xp, id0, p0, id1, p1, tied, last_l, has_second,
                                  static_ids=s_ids, fifo_ids=repair.fifo_ids)[0]
                seed, prob = top2[0]
                self._apply_publish(prepared)
                ep.pos += len(path)
                ep.draft_pos = ep.pos
                self._set_mtp_seed(ep, seed, prob, top2, root=bonus)
                ep.target_p_top1 = t_p1
            return VerifyResult(len(path)-1, bonus, path, ep.mtp_seed_token, ep.mtp_seed_prob,
                                emitted, t_p1)
        except Exception:
            self._rollback_draft_fifo(ep, fifo_snap)
            raise
        finally:
            if repair is not None:
                self._release(ep, repair)
            self._release(ep, pending)

    def generate_tree_mtp(self, prompt_ids, max_new_tokens, *, max_m=4, adaptive=True,
                          eos_ids=None, max_len=None) -> GenerationResult:
        """Greedy lossless generation using Level-Batched Sibling Tree-MTP + p_top1 gating."""
        if max_new_tokens < 0 or self.weights.draft is None or not 2 <= max_m <= self.max_verify_m:
            raise ValueError("Invalid tree MTP generation configuration")
        stop = set(self.weights.generation_eos_ids or (self.config.eos,)) if eos_ids is None else set(eos_ids)
        generated = []
        accepted = proposed = rounds = mtp_calls = 0
        start = perf_counter()
        with self.open_episode(max_len=max_len) as ep:
            first = self._prefill(ep, prompt_ids, True, True)
            root = first.next_token
            del first
            prefill = perf_counter() - start
            if max_new_tokens:
                generated.append(root)
            while len(generated) < max_new_tokens and generated[-1] not in stop and ep.pos < ep.max_len:
                rounds += 1
                avail = min(max_m, ep.max_len - ep.pos)
                if avail >= 2 and max_new_tokens - len(generated) >= 2:
                    draft = self.draft_tree_mtp(ep, max_m=avail, adaptive=adaptive)
                    mtp_calls += draft.mtp_calls
                    result = self.verify_mtp(ep, root, draft.tokens, parents=draft.parents)
                    accepted += result.accepted
                    proposed += len(draft.tokens)
                    root = result.bonus_token
                    output = list(result.emitted_tokens)
                else:
                    root = self.step(ep, root).next_token
                    output = [root]
                for token in output:
                    generated.append(token)
                    if token in stop or len(generated) >= max_new_tokens:
                        break
            seconds = perf_counter() - start
        return GenerationResult(generated, dict(
            seconds=seconds, prefill_seconds=prefill, decode_seconds=seconds - prefill,
            tok_s=len(generated) / max(seconds, 1e-12), rounds=rounds,
            accepted=accepted, proposed=proposed, avg_mtp_calls=mtp_calls / max(1, rounds),
            E_L=len(generated) / max(1, rounds),
        ))

    def _generate(self, prompt, count, num_draft, eos_ids, max_len):
        if count < 0:
            raise ValueError("Negative generation length")
        stop = set(self.weights.generation_eos_ids or (self.config.eos,)) if eos_ids is None else set(eos_ids)
        generated = []
        accepted = proposed = rounds = 0
        start = perf_counter()
        with self.open_episode(max_len=max_len) as ep:
            first = self._prefill(ep, prompt, bool(num_draft), True)
            root = first.next_token
            del first
            prefill = perf_counter() - start
            if count:
                generated.append(root)
            while len(generated) < count and generated[-1] not in stop and ep.pos < ep.max_len:
                rounds += 1
                k = min(num_draft, ep.max_len-ep.pos-1, count-len(generated)-1)
                if k > 0:
                    draft = self.draft_mtp(ep, k)
                    result = self.verify_mtp(ep, root, draft.tokens)
                    accepted += result.accepted
                    proposed += k
                    root = result.bonus_token
                    output = draft.tokens[:result.accepted] + [root]
                else:
                    root = self.step(ep, root).next_token
                    output = [root]
                for token in output:
                    generated.append(token)
                    if token in stop:
                        break
            seconds = perf_counter() - start
        return GenerationResult(generated, dict(seconds=seconds, prefill_seconds=prefill,
                                decode_seconds=seconds-prefill, tok_s=len(generated)/max(seconds, 1e-12),
                                rounds=rounds, accepted=accepted, proposed=proposed,
                                acceptance_rate=accepted/max(1, proposed)))

    def generate_ar(self, prompt_ids, max_new_tokens, *, eos_ids=None, max_len=None):
        return self._generate(prompt_ids, max_new_tokens, 0, eos_ids, max_len)

    def generate_mtp(self, prompt_ids, max_new_tokens, *, num_draft=1, eos_ids=None, max_len=None):
        if self.weights.draft is None or not 1 <= num_draft <= min(3, self.max_verify_m - 1):
            raise ValueError("Expected MTP weights and a supported draft length")
        return self._generate(prompt_ids, max_new_tokens, num_draft, eos_ids, max_len)



def predict_qwen4_selkie_sim(profile=None, config=None, *, codec="q4_g64", m=1, ctx=128,
                             e_l=1.0, mtp_steps=0, quantize_lm_head=True, expert_union_exp=0.56,
                             expert_codec=None):
    """Estimate one GPU round. The final MTP pass repairs the expected accepted rows.

    Count each distinct expert panel once per pass. Small decode products use
    the vector roofline, larger products the profile's tiled BF16 roofline.
    """
    c = config or Qwen4Config()
    eff_expert_codec = expert_codec if expert_codec is not None else (c.expert_codec or codec)
    if (codec not in ("bf16", "q4_g64") or eff_expert_codec not in ("bf16", "q4_g64")
            or type(m) is not int or m < 1
            or type(mtp_steps) is not int or mtp_steps < 0 or type(ctx) is not int or ctx < 0
            or not 0 < e_l <= m or not 0 <= expert_union_exp <= 1):
        raise ValueError("Invalid round dimensions, accepted length or codec")
    if profile is None or isinstance(profile, str):
        profile = HARDWARE_PROFILES[profile or "m5_ultra_80c"]
    sim = SelkieSim(profile)
    d, f, wide = c.d_model, c.expert_dim, c.streams*c.d_model
    k, v = c.H_k*c.D_k, c.H_v*c.D_v
    h, kv = c.n_heads*c.head_dim, c.kv_heads*c.head_dim
    families = dict.fromkeys(("deltanet", "qsa", "hc", "moe", "lm_head", "mtp",
                              "overhead", "serial_drain"), 0.)
    traffic = 0.

    def op(family, read, write, alu, grid, *, matrix=None):
        nonlocal traffic
        dims = {} if matrix is None else dict(zip(("M", "N", "K"), matrix))
        spec = OpSpec(family, max(1, int(grid)), read, write, alu_ops=alu, matrix="bf16", **dims)
        cost = sim.op_cost(spec)
        traffic += cost.dram_bytes
        families[family] += (cost.us - profile.issue_us) / 1000
        families["overhead"] += profile.issue_us / 1000

    def linear(family, rows, n, width, *, dense=False, experts=False):
        use_codec = eff_expert_codec if experts else codec
        quant = use_codec == "q4_g64" and not dense and width % 64 == 0
        panels = min(c.experts, c.top_k * rows**expert_union_exp) if experts else 1
        count = n * width * panels
        work = rows * (c.top_k if experts else 1)
        matrix = (work, n, width) if rows >= 8 else None
        alu = (2*count if quant else 0) + (0 if matrix else 2*work*n*width)
        op(family, count*(.5625 if quant else 2) + 2*work*width, 2*work*n, alu,
           n*panels, matrix=matrix)

    def mixer(rows, family, inject):
        linear(family, rows, c.hc_rank, wide)
        linear(family, rows, wide, c.hc_rank)
        if inject:
            linear(family, rows, c.streams, wide, dense=True)
        op(family, 4*wide + 2*rows*wide, 2*rows*d, 12*rows*wide, wide//32)

    def layer(rows, full, draft=False):
        hc, attn, moe = ("mtp",)*3 if draft else ("hc", "qsa" if full else "deltanet", "moe")
        mixer(rows, hc, True)
        if full:
            linear(attn, rows, 2*h + 2*kv + (c.index_heads+1)*c.index_dim, d)
            visible = min(ctx+rows, c.budget+3)
            index_read = 2*(ctx//4)*c.index_dim if ctx+rows > c.budget else 0
            op(attn, 4*visible*kv + index_read, rows*(4*kv+2*c.index_dim),
               rows*(4*visible*h + 2*c.index_heads*index_read), c.n_heads*rows)
            linear(attn, rows, d, h)
        else:
            linear(attn, rows, 2*k + 2*v, d)
            linear(attn, rows, 2*c.H_v, d, dense=True)
            state = 4*v*c.D_k
            journal = 4*rows*(k+v+c.H_v) if rows > 1 else 0
            op(attn, 2*(2*k+v)*(7+rows), 2*(2*k+v)*rows, 10*rows*(2*k+v), 2*k+v)
            op(attn, state, journal or state, 7*rows*v*c.D_k, v)
            if journal:
                op(attn, state+journal, state, 3*e_l*v*c.D_k, v)
            linear(attn, rows, d, v)
        mixer(rows, hc, True)
        linear(moe, rows, c.experts, d, dense=True)
        linear(moe, rows, 2*f, d, experts=True)
        linear(moe, rows, d, f, experts=True)
        linear(moe, rows, 1, d, dense=True)
        linear(moe, rows, 2*f, d)
        linear(moe, rows, d, f)
        op(moe, 2*rows*c.top_k*d, 2*rows*d, 3*rows*c.top_k*d, d)

    op("overhead", 2*m*d, 2*m*wide, 0, d)
    for i in range(c.layers):
        layer(m, i % 4 == 3)
    mixer(m, "hc", False)
    linear("lm_head", m, c.vocab, d, dense=not quantize_lm_head)
    for step in range(mtp_steps):
        rows = int(np.ceil(e_l)) if step == mtp_steps-1 else 1
        op("mtp", 2*rows*(wide+d), 2*rows*wide, 5*rows*wide, wide)
        linear("mtp", rows, d, d)
        linear("mtp", rows*c.streams, d, d)
        layer(rows, True, True)
        mixer(1, "mtp", False)
        linear("mtp", 1, c.vocab, d, dense=not quantize_lm_head)
    # Approximate the fused dependency chain through attention and MoE.
    # Every fourth target layer is QSA. Only DeltaNet needs journal replay.
    delta_layers = c.layers - c.layers // 4
    edges = 10 * (c.layers + mtp_steps) + 2
    if m > 1:
        edges += delta_layers
    families["serial_drain"] = sim.overhead_us(edges=edges) / 1000
    families["overhead"] += sim.overhead_us(graphs=1+mtp_steps) / 1000
    total = sum(families.values())
    return dict(gpu_ms_per_round=total, gpu_tok_s=1000*e_l/total, active_bytes_per_round=traffic,
                family_ms=families, **{k+"_ms": val for k, val in families.items()})
