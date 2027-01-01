"""Metal 3.2 SIMD-group kernels. Only static shader definitions are cached."""
from __future__ import annotations

import math
import operator
import struct
from string import Template

import numpy as np

from ...numeric import bf16_fence_np
from ..metal_common.headers import _FLASH_MATH, _HEADER
from ..metal_common.runtime import _definition
from .codec import E4M3FN_HEADER, decode_e4m3fn


_MATRIX = _HEADER + "\n#include <metal_simdgroup_matrix>\n"
K_FP8_SCALE, V_FP8_SCALE = 16.0, 32.0


def _backend(x, mx_mod):
    if isinstance(x, np.ndarray):
        return np
    if mx_mod is None:
        raise TypeError("expected a NumPy array or an explicit Metal kernel provider")
    return mx_mod


def _launch(mx, name, source, inputs, outputs, groups, threads, *, header=_MATRIX, **dims):
    kernel = _definition(mx, "selkie_m3_" + name, header, source, inputs, outputs)
    shapes, dtypes = zip(*outputs.values())
    return kernel(inputs=list(inputs.values()), template=list(dims.items()),
                  grid=(groups[0] * threads, *groups[1:]), threadgroup=(threads, 1, 1),
                  output_shapes=list(shapes), output_dtypes=list(dtypes))


def _scale(scale, d):
    value = d ** -0.5 if scale is None else float(scale)
    if not math.isfinite(value) or abs(value) > np.finfo(np.float32).max:
        raise ValueError("Expected finite FP32 attention scale")
    return value


def _bits(x):
    return struct.unpack("i", struct.pack("f", x))[0]


def _floating(mx, x):
    if mx is np:
        return x.dtype.name in ("float16", "bfloat16", "float32", "float64")
    return x.dtype in (mx.float16, mx.bfloat16, mx.float32)


def _store_dense(raw_i32):
    return ("out[row * N + col] = dot_i;" if raw_i32 else
            "out[row * N + col] = Out(float(dot_i) * (float(sx[row]) * float(sw[col])));")


def emit_w8a8_gemv_m1(*, raw_i32=False):
    """Each of eight stripes consumes four adjacent columns per load."""
    return r"""
    uint tid = thread_position_in_threadgroup.x, lane = tid & 31;
    uint panel = threadgroup_position_in_grid.x, group = tid & 15;
    uint col4 = panel * 64 + group * 4, row = 0;
    int4 sum = int4(0);
    auto stripe = w + long(panel) * K * 64 + group * 4;
    for (uint i = tid / 16; i < K; i += 8) {
        char4 weights = char4(*reinterpret_cast<device const packed_char4*>(stripe + i * 64));
        sum += int(x[i]) * int4(weights);
    }
    sum += simd_shuffle_xor(sum, ushort(16));
    threadgroup int4 partial[4 * 16];
    if (lane < 16) partial[(tid / 32) * 16 + group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16) {
        int4 total = partial[tid] + partial[tid+16] + partial[tid+32] + partial[tid+48];
        for (uint j = 0; j < 4 && col4 + j < N; ++j) {
            uint col = col4 + j;
            int dot_i = total[j];
            """ + _store_dense(raw_i32) + """
        }
    }
    """


def emit_w8a8_simdgroup_i32_drain(k_drain=512, *, raw_i32=False):
    """512 * 128**2 <= 2**23, so every FP32 partial is an exact integer."""
    if type(k_drain) is not int or k_drain not in (256, 512):
        raise ValueError("Expected k_drain of 256 or 512")
    return f"constexpr uint K_drain = {k_drain}u;\n" + r"""
    uint tid = thread_position_in_threadgroup.x, lane = tid % 32, sg = tid / 32;
    uint panel = threadgroup_position_in_grid.x, m0 = threadgroup_position_in_grid.y * 8;
    threadgroup half left[8 * 32], right[32 * 64];
    threadgroup float drained[8 * 64];
    int2 total = int2(0);
    for (uint start = 0; start < K; start += K_drain) {
        simdgroup_matrix<float,8,8> acc = make_filled_simdgroup_matrix<float,8,8>(0.f);
        for (uint base = start; base < min(uint(K), start + K_drain); base += 32) {
            uint m = m0 + tid / 32;
            left[tid] = m < M && base + lane < K ? half(x[m * K + base + lane]) : half(0);
            for (uint j = tid; j < 32 * 64; j += 256) {
                uint k = base + j / 64;
                right[j] = k < K ? half(w[(long(panel) * K + k) * 64 + j % 64]) : half(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0; i < 32; i += 8) {
                simdgroup_matrix<half,8,8> a, b;
                simdgroup_load(a, left + i, 32);
                simdgroup_load(b, right + i * 64 + sg * 8, 64);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc, drained + sg * 8, 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        total += int2(int(drained[tid]), int(drained[tid + 256]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < 2; ++j) {
        uint row = m0 + tid / 64 + j * 4, col = panel * 64 + tid % 64;
        if (row < M && col < N) {
            int dot_i = total[j];
            """ + _store_dense(raw_i32) + """
        }
    }
    """


def run_w8a8_dense_metal3(x, panels, sx=None, sw=None, *, n=None, k_drain=512,
                          out_dtype="float32", raw_i32=False, mx_mod=None):
    """Multiply [M,K] by signed col_panel64 [ceil(N/64),K,64]. NumPy stores BF16 in FP32."""
    mx = _backend(x, mx_mod)
    if x.ndim != 2 or panels.ndim != 3 or x.dtype != mx.int8 or panels.dtype != mx.int8:
        raise ValueError("Expected int8 activations and int8 col_panel64 weights")
    m, k = x.shape
    p = panels.shape[0]
    n = (p * 64 if sw is None else sw.size) if n is None else operator.index(n)
    if (m <= 0 or not 0 < k < 131072 or n <= 0 or panels.shape != ((n + 63) // 64, k, 64)
            or max(m * n, m * k) > 2**32 or type(k_drain) is not int or k_drain not in (256, 512)):
        raise ValueError("Invalid dense shape, int32 accumulation bound or k_drain")
    raw_i32 = raw_i32 or out_dtype in ("int32", mx.int32)
    bf16 = out_dtype == "bfloat16" or (mx is not np and out_dtype == mx.bfloat16)
    if not (raw_i32 or bf16 or out_dtype in ("float32", mx.float32)):
        raise ValueError("Expected int32, float32 or bfloat16 output")
    inputs = dict(x=x, w=panels)
    if not raw_i32:
        sx = mx.ones((m,), dtype=mx.float32) if sx is None else sx
        sw = mx.ones((n,), dtype=mx.float32) if sw is None else sw
        if sx.size != m or sw.size != n or not _floating(mx, sx) or not _floating(mx, sw):
            raise ValueError("Expected one scale per row and output column")
        inputs.update(sx=sx.reshape(m), sw=sw.reshape(n))
    if mx is np:
        # Exercise the same exact FP32-to-integer drain boundary on CPU.
        result = np.zeros((m, n), np.int32)
        a = x.astype(np.int32 if m == 1 else np.float32)
        interval = k if m == 1 else k_drain
        for index, panel in enumerate(panels):
            start = index * 64
            out = result[:, start:start + 64]
            for lo in range(0, k, interval):
                section = slice(lo, lo + interval)
                partial = a[:, section] @ panel[section, :out.shape[1]].astype(a.dtype)
                out += partial.astype(np.int32)
        if raw_i32:
            return result
        result = result.astype(np.float32) * (sx.astype(np.float32).reshape(m, 1)
                                             * sw.astype(np.float32).reshape(n))
        return bf16_fence_np(result) if bf16 else result
    dtype = mx.int32 if raw_i32 else mx.bfloat16 if bf16 else mx.float32
    if m == 1:
        name, source, threads = "col_i8_gemv", emit_w8a8_gemv_m1(raw_i32=raw_i32), 128
    else:
        name, threads = f"i32_drain_{k_drain}", 256
        source = emit_w8a8_simdgroup_i32_drain(k_drain, raw_i32=raw_i32)
    return _launch(mx, name + ("_raw" if raw_i32 else ""), source, inputs, dict(out=((m, n), dtype)),
                   (p, (m + 7) // 8, 1), threads, M=m, N=n, K=k, Out=dtype)[0]


# Decode storage: FP32 queries, shared K/V page, scratch and probabilities.
FLASH_SRAM_BYTES = 4 * (8 * 128 + 8 * 128 + 2 * 8 * 8)
assert FLASH_SRAM_BYTES <= 15770

# Each SIMD group owns eight rows. Write fragments to a row-major scratch
# array to avoid assumptions about undocumented lane-to-matrix mappings.
_ATTENTION = Template(r"""
    constexpr int Rows = $rows;
    using Tile = simdgroup_matrix<$element,8,8>;
    int tid = int(thread_position_in_threadgroup.x), sg = tid >> 5;
    int r = tid >> 2, c = (tid & 3) * 2;
    float scale = as_type<float>(int(ScaleBits));
    $setup
    threadgroup $element queries[Rows * D], kv[8 * D], prob[Rows * 8];
    threadgroup float scratch[Rows * 8];
    float acc[D / 4] = {};
    for (int d = c; d < D; d += 8) {
        for (int e = 0; e < 2; ++e)
            queries[r * D + d + e] = live ? $element(q[at * D + d + e]) : $element(0);
    }
    for (int base = start; base < stop; base += step) {
        for (int i = tid; i < 8 * D; i += Rows * 4) {
            int t = base + i / D, d = i % D;
            kv[i] = t < stop ? $key : $element(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float,8,8> dots = make_filled_simdgroup_matrix<float,8,8>(0.f);
        for (int d = 0; d < D; d += 8) {
            Tile a, b;
            simdgroup_load(a, queries + sg * 8 * D + d, D);
            simdgroup_load(b, kv + d, D, ulong2(0), true);
            simdgroup_multiply_accumulate(dots, a, b, dots);
        }
        simdgroup_store(dots, scratch + sg * 64, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = tid; i < 8 * D; i += Rows * 4) {
            int t = base + i / D, d = i % D;
            kv[i] = t < stop ? $value : $element(0);
        }
        float next = peak;
        float logits[2];
        for (int e = 0; e < 2; ++e) {
            int t = base + c + e, lag = last - t;
            float z = -INFINITY;
            if (live && t < stop && lag >= 0 $mask) {
                z = scratch[r * 8 + c + e] * scale;
                $bias
            }
            logits[e] = z;
            next = fmax_nan(next, z);
        }
        next = fmax_nan(next, simd_shuffle_xor(next, ushort(1)));
        next = fmax_nan(next, simd_shuffle_xor(next, ushort(2)));
        float alpha = mass == 0.f ? 0.f : flash_weight(peak, next);
        float subtotal = 0.f;
        for (int e = 0; e < 2; ++e) {
            float w = is_neg_inf_b(logits[e]) ? 0.f : flash_weight(logits[e], next);
            subtotal += w;
            prob[r * 8 + c + e] = $element(w);
        }
        subtotal += simd_shuffle_xor(subtotal, ushort(1));
        subtotal += simd_shuffle_xor(subtotal, ushort(2));
        mass = mass * alpha + subtotal;
        peak = next;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Tile weights;
        simdgroup_load(weights, prob + sg * 64, 8);
        for (int d = 0; d < D; d += 8) {
            // Each SIMD group checks the full value fragment under fast math.
            int index = (r % 8) * D + d + c;
            bool bad = false;
            for (int e = 0; e < 2; ++e)
                bad |= (as_type<$bits>(kv[index + e]) & $exponent) == $exponent;
            bool guarded_pv = simd_any(bad);
            if (!guarded_pv) {
                Tile values;
                simdgroup_load(values, kv + d, D);
                auto pv = make_filled_simdgroup_matrix<float,8,8>(0.f);
                simdgroup_multiply_accumulate(pv, weights, values, pv);
                simdgroup_store(pv, scratch + sg * 64, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (int e = 0; e < 2; ++e) {
                float sum = 0.f;
                if (guarded_pv) {
                    for (int j = 0; j < 8; ++j) {
                        float p = float(prob[r * 8 + j]);
                        if (p != 0.f) sum += p * float(kv[j * D + d + c + e]);
                    }
                } else sum = scratch[r * 8 + c + e];
                acc[d / 4 + e] = acc[d / 4 + e] * alpha + sum;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (live) {
        $stats
        for (int d = 0; d < D; d += 8) {
            for (int e = 0; e < 2; ++e) {
                float y = acc[d / 4 + e];
                int channel = d + c + e;
                $store
            }
        }
    }
""")


def emit_prefill_attention_metal3(*, gated=False):
    return _ATTENTION.substitute(
        rows=32, element="bfloat", bits="ushort", exponent="0x7f80u",
        setup="""
    int q0 = (LPT ? (Length-1)/Rows - int(threadgroup_position_in_grid.x)
                  : int(threadgroup_position_in_grid.x)) * Rows;
    int h = threadgroup_position_in_grid.y;
    long batch = long(threadgroup_position_in_grid.z) * Length;
    int last = q0 + r;
    bool live = last < Length;
    long at = (batch + last) * Heads + h;
    long kv0 = batch * KVHeads + h / (Heads / KVHeads);
    int start = max(0, q0 + 1 - Window), stop = min(q0 + Rows, int(Length)), step = 8;
    float peak = live ? float(sinks[at]) : -INFINITY, mass = is_neg_inf_b(peak) ? 0.f : 1.f;
    """,
        key="k[(kv0 + t * KVHeads) * D + d]", value="v[(kv0 + t * KVHeads) * D + d]",
        mask="&& lag < Window && runs[batch + t] == runs[batch + last]",
        bias="""
                if (lag < Extent) {
                    float bias = 0.f;
                    for (int i = 0; i < 16; ++i)
                        bias += float(rel[at * 16 + i]) * float(proj[i * Extent + lag]);
                    z += float(bfloat(bias));
                }""", stats="",
        store="y = mass == 0.f ? 0.f : y / mass;\n" + ("""
                long ix = (batch + last) * GateStride + GateOffset + h * D + channel;
                y = float(bfloat(y)) / (1.f + exp(-float(gate[ix])));""" if gated else "")
        + "out[at * D + channel] = bfloat(y);")


def _decode_body(q4):
    def load(name):
        base = "(long(j) * Capacity + ((t + Cursor) % Capacity))"
        if not q4:
            return f"unpack_e4m3fn_half({name}[{base} * D + d])"
        g = f"({base} * (D / GroupSize) + d / GroupSize)"
        return f"""(float(({name}[{base} * (D / 8) + d / 8] >> (4 * (d % 8))) & 15u)
            * float({name}_scales[{g}]) + float({name}_biases[{g}]))"""

    # Queries and affine Q4 values can exceed FP16's finite range. Keep the
    # whole QK/PV tile in float, including the nonfinite mask.
    return _ATTENTION.substitute(
        rows=8, element="float", bits="uint", exponent="0x7f800000u",
        setup="""
    int split = threadgroup_position_in_grid.x, j = threadgroup_position_in_grid.y;
    int row = int(threadgroup_position_in_grid.z) * Rows + r;
    bool live = row < M * Siblings;
    long at = long(j) * M * Siblings + row;
    int last = Length - M + row % M;
    int start = split * 8, stop = Length, step = Splits * 8;
    float peak = -INFINITY, mass = 0.f;
    """, key=load("k"), value=load("v"), mask="", bias="",
        stats="""
        long idx = at * Splits + split;
        if (!c) {
            states[2 * idx] = peak;
            states[2 * idx + 1] = mass;
        }""", store="partials[idx * D + channel] = y;")


def emit_flash_decoding_metal3():
    return _decode_body(False)


_MERGE = r"""
    long i = thread_position_in_grid.x, row = i / D;
    if (i >= Count) return;
    float peak = float(sinks[row]), mass = is_neg_inf_b(peak) ? 0.f : 1.f, acc = 0.f;
    for (int split = 0; split < Splits; ++split) {
        long idx = row * Splits + split;
        float pm = states[2 * idx], pl = states[2 * idx + 1];
        if (pl == 0.f && is_neg_inf_b(pm)) continue;
        float next = fmax_nan(peak, pm);
        float alpha = mass == 0.f ? 0.f : flash_weight(peak, next);
        float beta = flash_weight(pm, next);
        acc = acc * alpha + partials[idx * D + i % D] * beta;
        mass = mass * alpha + pl * beta;
        peak = next;
    }
    out[i] = Out(mass == 0.f ? 0.f : acc / (mass * float(VScale)));
"""


def _weighted_sum(weights, values):
    if np.isfinite(values).all():
        return weights @ values
    shape = np.broadcast_shapes(weights.shape + (1,), values.shape[:-2] + (1,) + values.shape[-2:])
    prod = np.zeros(shape, weights.dtype)
    np.multiply(weights[..., None], values[..., None, :, :], out=prod, where=weights[..., None] != 0)
    return prod.sum(axis=-2)


def _decode(q, k, v, *, scales, cursor, length, splits, scale, sinks, mx_mod):
    mx = _backend(q, mx_mod)
    if q.ndim != 3 or k.ndim != 3 or k.shape != v.shape:
        raise ValueError("Expected [H,M,D] queries and matching rank-three caches")
    h, m, d = q.shape
    j, capacity, width = k.shape
    length = capacity if length is None else operator.index(length)
    cursor, splits = operator.index(cursor), operator.index(splits)
    q4 = scales is not None
    dtype = mx.uint32 if q4 else mx.uint8
    if (min(h, j, m, d) < 1 or h % j or d % 8 or d > 128 or width != (d // 8 if q4 else d)
            or not _floating(mx, q) or k.dtype != dtype or v.dtype != dtype or not 0 <= length <= capacity
            or not 0 <= cursor < max(capacity, 1) or not 1 <= splits <= 1024):
        raise ValueError("Invalid cache layout, head ratio, cursor, length or split count")
    if sinks is None:
        sinks = mx.full((h, m), -math.inf, dtype=mx.float32)
    if sinks.shape != (h, m) or not _floating(mx, sinks):
        raise ValueError("Expected [H,M] sink logits")
    scale = _scale(scale, d) / (1 if q4 else K_FP8_SCALE)
    vscale = 1 if q4 else int(V_FP8_SCALE)
    inputs = dict(q=q, k=k, v=v)
    group = 1
    if q4:
        ks, vs, kb, vb, group = scales
        group = operator.index(group)
        if group <= 0 or d % group or any(x.shape != (j, capacity, d // group) or not _floating(mx, x)
                                          for x in (ks, vs, kb, vb)):
            raise ValueError("Expected affine Q4 scales and biases per group")
        inputs.update(k_scales=ks, v_scales=vs, k_biases=kb, v_biases=vb)
    if not length:
        return mx.zeros_like(q)
    if mx is np:
        slots = (np.arange(length) + cursor) % capacity
        if q4:
            def unpack(words, factors, offsets):
                codes = _nibbles(words[:, slots]).reshape(j, length, d // group, group)
                return (codes * factors[:, slots, :, None] + offsets[:, slots, :, None]).reshape(j, length, d)
            keys, values = unpack(k, ks, kb), unpack(v, vs, vb)
        else:
            keys, values = decode_e4m3fn(k[:, slots]), decode_e4m3fn(v[:, slots])
        dtype = np.float64 if q.dtype == np.float64 else np.float32
        query = q.astype(dtype).reshape(j, h // j, m, d)
        peak = sinks.astype(dtype).reshape(j, h // j, m, 1)
        mass = (~np.isneginf(peak)).astype(dtype)
        acc = np.zeros_like(query)
        # Merge interleaved eight-key tiles in split order. Entirely empty
        # splits are identities, as are empty rows within a nonempty split.
        times = np.arange(length)
        for split in range(min(splits, (length + 7) // 8)):
            idx = times[times // 8 % splits == split]
            scores = (query @ keys[:, None, idx].swapaxes(-2, -1)) * scale
            live = idx <= length - m + np.arange(m)[:, None]
            scores = np.where(live, scores, -np.inf)
            nxt = np.maximum(peak, scores.max(axis=-1, keepdims=True))
            reference = np.where(np.isneginf(nxt), 0, nxt)
            alpha = np.exp(peak - reference)
            p = np.where(live, np.exp(scores - reference), 0)
            mass = mass * alpha + p.sum(axis=-1, keepdims=True)
            acc = acc * alpha + _weighted_sum(p, values[:, None, idx])
            peak = nxt
        result = acc / (np.where(mass == 0, 1, mass) * vscale)
        return result.reshape(q.shape).astype(q.dtype)
    header = _MATRIX + _FLASH_MATH + ("" if q4 else E4M3FN_HEADER)
    source = emit_draft_q4_ring_metal3() if q4 else emit_flash_decoding_metal3()
    shape = (h, m, splits)
    states, partials = _launch(
        mx, "q4_ring" if q4 else "flash", source, inputs,
        dict(states=(shape + (2,), mx.float32), partials=(shape + (d,), mx.float32)),
        (splits, j, (m * (h // j) + 7) // 8), 32, header=header,
        D=d, M=m, Siblings=h // j, Capacity=capacity, Length=length, Cursor=cursor,
        ScaleBits=_bits(scale), Splits=splits, GroupSize=group)
    return _launch(mx, "merge", _MERGE, dict(states=states, partials=partials, sinks=sinks),
                   dict(out=(q.shape, q.dtype)), ((q.size + 31) // 32, 1, 1), 32,
                   header=_MATRIX + _FLASH_MATH, D=d, Count=q.size, Splits=splits, VScale=vscale, Out=q.dtype)[0]


def run_flash_decoding_metal3(q, k, v, *, splits=1, scale=None, length=None, sinks=None, mx_mod=None):
    """Causal [H,M,D] suffix of a length-token [J,T,D] E4M3FN cache."""
    return _decode(q, k, v, scales=None, cursor=0, length=length, splits=splits, scale=scale,
                   sinks=sinks, mx_mod=mx_mod)


def _prefill_np(q, k, v, rel, proj, sinks, runs, window, scale, gate, offset):
    b, t, h, d = q.shape
    j, extent = k.shape[2], proj.shape[1]
    wide = q.dtype == np.float64
    cast = np.asarray if wide else bf16_fence_np
    query, k, v, rel, proj, sinks = map(cast, (q, k, v, rel, proj, sinks))
    result = np.empty_like(query)
    for first in range(0, t, 32):
        qs = slice(first, min(t, first + 32))
        times = np.arange(first, qs.stop)
        query_tile = query[:, qs].reshape(b, -1, j, h // j, d).transpose(0, 2, 3, 1, 4)
        peak = sinks[:, qs].transpose(0, 2, 1)[..., None]
        mass = (~np.isneginf(peak)).astype(query.dtype)
        acc = np.zeros((b, h, len(times), d), query.dtype)
        for start in range(max(0, first + 1 - window), qs.stop, 8):
            ks = slice(start, min(qs.stop, start + 8))
            lag = times[:, None] - np.arange(start, ks.stop)
            valid = ((lag >= 0) & (lag < window) & (runs[:, qs, None] == runs[:, None, ks]))[:, None]
            dots = query_tile @ k[:, ks].transpose(0, 2, 3, 1)[:, :, None]
            scores = dots.reshape(b, h, len(times), -1) * scale
            if lag.min() < extent:
                bias = np.einsum("bqhr,rqk->bhqk", rel[:, qs], proj[:, lag.clip(0, extent - 1)])
                scores += np.where(lag < extent, cast(bias), 0)
            scores = np.where(valid, scores, -np.inf)
            nxt = np.maximum(peak, scores.max(axis=-1, keepdims=True))
            reference = np.where(np.isneginf(nxt), 0, nxt)
            alpha = np.exp(peak - reference)
            p = np.where(valid, np.exp(scores - reference), 0)
            mass = mass * alpha + p.sum(axis=-1, keepdims=True)
            peak = nxt
            weights = cast(p).reshape(b, j, h // j, len(times), -1)
            values = v[:, ks].transpose(0, 2, 1, 3)[:, :, None]
            acc = acc * alpha + _weighted_sum(weights, values).reshape(acc.shape)
        result[:, qs] = (acc / np.where(mass == 0, 1, mass)).transpose(0, 2, 1, 3)
    if gate is not None:
        with np.errstate(over="ignore"):
            result = cast(result).reshape(b, t, h * d) / (1 + np.exp(-cast(gate[..., offset:offset + h*d])))
    return cast(result).astype(q.dtype, copy=False)


def run_prefill_attention_metal3(q, k, v, rel, rel_proj, sinks, runs, *, sliding=False,
                                 sliding_window=1024, scale=None, o_gate=None, mx_mod=None,
                                 gate_offset=0, gate_stride=None, use_lpt=True):
    """Token-major BF16 GQA. NumPy FP64 bypasses BF16 fences for causality checks."""
    mx = _backend(q, mx_mod)
    if q.ndim != 4 or k.ndim != 4 or rel_proj.ndim != 2:
        raise ValueError("Expected token-major queries, keys and a [16,extent] projection")
    b, t, h, d = q.shape
    j = k.shape[2]
    if (min(h, j, d) <= 0 or h % j or d % 8 or d > 128 or k.shape != (b, t, j, d)
            or v.shape != k.shape or rel.shape != (b, t, h, 16)
            or rel_proj.shape[0] != 16 or rel_proj.shape[1] <= 0
            or sinks.shape != (b, t, h) or runs.shape != (b, t) or runs.dtype != mx.int32):
        raise ValueError("Invalid grouped prefill inputs or int32 document runs")
    allowed = q.dtype.name in ("float32", "float64", "bfloat16") if mx is np else q.dtype == mx.bfloat16
    if not allowed or any(x.dtype != q.dtype for x in (k, v, rel, rel_proj, sinks, o_gate) if x is not None):
        raise ValueError("Expected matching BF16 input arrays")
    scale = _scale(scale, d)
    window = min(t, operator.index(sliding_window)) if sliding else t
    if window < 0:
        raise ValueError("Expected nonnegative sliding window")
    offset = operator.index(gate_offset)
    stride = h * d if gate_stride is None else operator.index(gate_stride)
    if (offset < 0 or offset + h * d > stride or (o_gate is None and stride != h * d)
            or (o_gate is not None and o_gate.shape != (b, t, stride))):
        raise ValueError("Invalid packed gate layout")
    shape = q.shape if o_gate is None else (b, t, h * d)
    if not b or not t:
        return q.reshape(shape)
    if mx is np:
        return _prefill_np(q, k, v, rel, rel_proj, sinks, runs, window, scale, o_gate, offset)
    inputs = dict(q=q, k=k, v=v, rel=rel, proj=rel_proj, sinks=sinks, runs=runs)
    if o_gate is not None:
        inputs["gate"] = o_gate
    name = "prefill_gated" if o_gate is not None else "prefill"
    return _launch(mx, name, emit_prefill_attention_metal3(gated=o_gate is not None),
                   inputs, dict(out=(shape, q.dtype)), ((t + 31) // 32, h, b), 128,
                   header=_MATRIX + _FLASH_MATH, Length=t, D=d, Heads=h, KVHeads=j,
                   ScaleBits=_bits(scale), Extent=rel_proj.shape[1], Window=window,
                   GateOffset=offset, GateStride=stride, LPT=bool(use_lpt))[0]


def _nibbles(words):
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    return ((words[..., None] >> shifts) & 15).astype(np.float32)


_Q4_LINEAR = r"""
    int lane = thread_position_in_threadgroup.x;
    int col0 = int(threadgroup_position_in_grid.x) * 8;
    int row0 = int(threadgroup_position_in_grid.y) * 8;
    int col = col0 + lane % 8, row = row0 + lane / 8;
    int encoded = col < Ring ? ring_fifo[col] : 0;
    int id = encoded > 0 && encoded <= Vocab ? encoded - 1 : 0;
    threadgroup bfloat a[8 * 8], b[8 * 8];
    threadgroup float sums[8 * 8];
    auto acc = make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (int start = 0; start < D; start += 8) {
        long g = long(id) * (D / 64) + start / 64;
        uint word = codes[long(id) * (D / 8) + start / 8];
        for (int e = 0; e < 2; ++e) {
            int channel = lane / 8 + 4 * e;
            int m = row0 + channel;
            a[channel * 8 + lane % 8] = m < M ? bfloat(rot[long(m) * D + start + lane % 8]) : bfloat(0);
            uint code = (word >> (4 * channel)) & 15u;
            b[(lane % 8) * 8 + channel] = bfloat(float(code) * float(scales[g]) + float(offsets[g]));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<bfloat,8,8> x, w;
        simdgroup_load(x, a, 8);
        simdgroup_load(w, b, 8, ulong2(0), true);
        simdgroup_multiply_accumulate(acc, x, w, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, sums, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = 0; e < 2; ++e) {
        int m = row + 4 * e;
        if (m < M && col < Ring)
            out[long(m) * Ring + col] = float(bfloat(sums[lane + 32 * e])) + float(fold_b[id]);
    }
"""


def emit_draft_q4_ring_metal3(*, linear=False):
    return _Q4_LINEAR if linear else _decode_body(True)


def run_draft_q4_ring_linear_metal3(rot, codes, scales, offsets, ring_fifo, fold_b, *, mx_mod=None):
    """Project rotated rows directly onto a one-based FIFO. Invalid IDs use vocabulary row zero."""
    mx = _backend(rot, mx_mod)
    if rot.ndim != 2 or codes.ndim != 2 or ring_fifo.ndim != 1:
        raise ValueError("Expected two matrices and a flat FIFO")
    m, d = rot.shape
    vocab, ring = codes.shape[0], ring_fifo.size
    if (min(m, d, vocab, ring) <= 0 or d % 64 or codes.shape[1] != d // 8
            or codes.dtype != mx.uint32 or ring_fifo.dtype != mx.int32
            or scales.shape != (vocab, d // 64) or offsets.shape != scales.shape
            or fold_b.shape != (vocab,) or any(not _floating(mx, x) for x in (rot, scales, offsets, fold_b))):
        raise ValueError("Expected an affine group-64 Q4 head, int32 FIFO and fold bias")
    if mx is np:
        ids = np.where((ring_fifo > 0) & (ring_fifo <= vocab), ring_fifo, 1) - 1
        words = _nibbles(codes[ids]).reshape(ring, d // 64, 64)
        weights = bf16_fence_np(words * scales[ids, :, None] + offsets[ids, :, None])
        logits = bf16_fence_np(bf16_fence_np(rot) @ weights.reshape(ring, d).T)
        return logits + fold_b[ids].astype(np.float32)
    return _launch(mx, "q4_indexed_linear", emit_draft_q4_ring_metal3(linear=True),
                   dict(rot=rot, codes=codes, scales=scales, offsets=offsets, ring_fifo=ring_fifo,
                        fold_b=fold_b), dict(out=((m, ring), mx.float32)),
                   ((ring + 7) // 8, (m + 7) // 8, 1), 32, M=m, D=d, Vocab=vocab, Ring=ring)[0]


def run_draft_q4_ring_metal3(q, k, v, k_scales, v_scales, k_biases=None, v_biases=None, *,
                              cursor=0, length=None, group_size=64, scale=None, mx_mod=None):
    """Affine low-nibble-first Q4 KV attention. Cursor is the oldest physical slot."""
    mx = _backend(q, mx_mod)
    kb = mx.zeros_like(k_scales) if k_biases is None else k_biases
    vb = mx.zeros_like(v_scales) if v_biases is None else v_biases
    return _decode(q, k, v, scales=(k_scales, v_scales, kb, vb, group_size), cursor=cursor,
                   length=length, splits=1, scale=scale, sinks=None, mx_mod=mx)
