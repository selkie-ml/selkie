"""Host-side control ABI, codec models, and device primitives for CUDA decode."""
from operator import index

import numpy as np

from ...lower.execution_ir import RCB_SIZE, RoundControlBlock


ROUND_CONTROL_BLOCK_BYTES = RCB_SIZE


def pack_round_control_block(*, pos=0, seed=0, ltw_epoch=0, active_m=1, bucket_m=1,
                             tree_depth=1, conv_cursor=0, ring_cursor=0, kv_span=0,
                             flash_splits=16, flags=0, max_ctx=None, tokens=(), anc=(),
                             row_pos=(), tree_mask=()) -> bytes:
    """Pack a little-endian round descriptor. Discard stale data in inactive rows."""
    active_m, bucket_m = index(active_m), index(bucket_m)
    if not 1 <= active_m <= bucket_m <= 8:
        raise ValueError("expected 1 <= active_m <= bucket_m <= 8")

    def rows(values, default, inactive):
        values = tuple(values)
        if len(values) > 8:
            raise ValueError("at most eight control rows")
        prefix = tuple(map(index, values[:active_m]))
        return prefix + (default,) * (active_m - len(prefix)) + (inactive,) * (8 - active_m)

    positions = rows(row_pos, 0, 0)
    kv_span = index(kv_span)
    if max_ctx is None:
        max_ctx = max(active_m, kv_span, max(positions) + 1)
    return RoundControlBlock(
        pos=index(pos), seed=index(seed), ltw_epoch=index(ltw_epoch),
        active_M=active_m, bucket_M=bucket_m, tree_depth=index(tree_depth),
        conv_cursor=index(conv_cursor), ring_cursor=index(ring_cursor), kv_span=kv_span,
        flash_splits=index(flash_splits), flags=index(flags), max_ctx=index(max_ctx),
        tokens=rows(tokens, -1, -1), anc=rows(anc, -1, -2), row_pos=positions,
        tree_mask=rows(tree_mask, 0, 0),
    ).pack()


def prmt_swar_e4m3fn_unpack_ref(codes) -> np.ndarray:
    """Model byte expansion, including signed zero and both signed NaNs."""
    lanes = np.asarray(codes, np.uint8).astype(np.uint32)
    sign = (lanes & 128) << np.uint32(24)
    mag = lanes & 127
    normal = (mag + 960) << np.uint32(20)
    tiny = (mag.astype(np.float32) * np.float32(1 / 512)).view(np.uint32)
    body = np.where(mag == 127, np.uint32(0x7fc00000), np.where(mag < 8, tiny, normal))
    return np.asarray(sign | body, dtype=np.uint32).view(np.float32)


def prmt_swar_e4m3fn_pack_ref(values) -> np.ndarray:
    """Model saturating FP32 to E4M3FN round-to-nearest, ties-to-even."""
    raw = np.asarray(values, np.float32).view(np.uint32)
    mag = raw & np.uint32(0x7fffffff)
    sign = (raw >> np.uint32(24)) & 128
    retained = mag >> np.uint32(20)
    rnd = (mag + 0x7ffff + (retained & 1)) >> np.uint32(20)
    normal = np.maximum(rnd, np.uint32(960)) - np.uint32(960)
    tiny = np.where(mag < 0x3c800000, mag, np.uint32(0)).view(np.float32)
    code = np.where(mag < 0x3c800000, np.rint(tiny * 512).astype(np.uint32), normal)
    code = np.where(mag >= 0x43e00000, 126, code)
    return np.asarray(sign | np.where(mag > 0x7f800000, 127, code), dtype=np.uint8)


def mxfp8_scale_decode_ref(exponents) -> np.ndarray:
    """E8M0 has a subnormal FP32 minimum and one reserved NaN encoding."""
    exp = np.asarray(exponents, np.uint8).astype(np.uint32)
    bits = np.where(exp == 0, np.uint32(0x00400000), exp << np.uint32(23))
    return np.where(exp == 255, np.uint32(0x7fc00000), bits).view(np.float32)

_ABI = r"""#ifndef SELKIE_CUDA_OPS_CUH
#define SELKIE_CUDA_OPS_CUH
#if !defined(__CUDACC_RTC__)
#include <cuda_runtime.h>
#include <stdint.h>
#else
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef int int32_t;
typedef long long int64_t;
typedef decltype(sizeof(0)) size_t;
#endif

#if !defined(__CUDACC_RTC__) || (__has_include(<cuda_fp16.h>) && __has_include(<cuda_bf16.h>))
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#else
// Header-free NVRTC only needs the two storage formats and scalar conversions.
struct __half {
    uint16_t bits;
    __device__ operator float() const {
        float value;
        asm("cvt.f32.f16 %0,%1;" : "=f"(value) : "h"(bits));
        return value;
    }
};
struct __nv_bfloat16 {
    uint16_t bits;
    __device__ operator float() const { return __uint_as_float(uint32_t(bits) << 16); }
};
__device__ inline float __half2float(__half x) { return float(x); }
__device__ inline uint16_t __half_as_ushort(__half x) { return x.bits; }
__device__ inline __half __ushort_as_half(uint16_t x) { return {x}; }
__device__ inline uint16_t __bfloat16_as_ushort(__nv_bfloat16 x) { return x.bits; }
__device__ inline __nv_bfloat16 __ushort_as_bfloat16(uint16_t x) { return {x}; }
__device__ inline __half __float2half_rn(float x) {
    uint16_t bits;
    asm("cvt.rn.f16.f32 %0,%1;" : "=h"(bits) : "f"(x));
    return {bits};
}
#endif

struct alignas(128) RoundControlBlock {
    uint64_t pos, seed, ltw_epoch;
    uint32_t active_m, bucket_m, tree_depth, conv_cursor, ring_cursor;
    uint32_t kv_span, flash_splits, flags, max_ctx, reserved0;
    int32_t tokens[8], anc[8];
    uint32_t row_pos[8];
    uint16_t tree_mask[8];
    uint32_t reserved[20];
};
static_assert(sizeof(RoundControlBlock) == 256, "RoundControlBlock must be 256 bytes");

__device__ __forceinline__ bool finite_bits(float x) {
    return (__float_as_uint(x) & 0x7fffffffu) < 0x7f800000u;
}
__device__ __forceinline__ bool selkie_nan(float x) {
    return (__float_as_uint(x) & 0x7fffffffu) > 0x7f800000u;
}
__device__ __forceinline__ float bf16_fence(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    return __uint_as_float(selkie_nan(x) ? 0x7fc00000u : rounded);
}
__device__ __forceinline__ float fmax_nan(float a, float b) {
    return (selkie_nan(a) || selkie_nan(b)) ? __uint_as_float(0x7fc00000u) : fmaxf(a,b);
}
__device__ __forceinline__ float flash_weight(float logit, float peak) {
    if (__float_as_uint(logit) == 0xff800000u && !selkie_nan(peak)) return 0.f;
    return expf(logit - peak);
}
__device__ __forceinline__ float selkie_sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}
// All warp collectives in this header require a converged 32-lane warp.
__device__ __forceinline__ float selkie_warp_sum(float x) {
    #pragma unroll
    for (int bit = 16; bit; bit >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, bit);
    return x;
}
__device__ __forceinline__ unsigned selkie_warp_sum_u32(unsigned x) {
    #pragma unroll
    for (int bit = 16; bit; bit >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, bit);
    return x;
}
"""

_CODECS = r"""
__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t result;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(result) : "r"(a), "r"(b), "r"(sel));
    return result;
}
__device__ __forceinline__ float unpack_e4m3fn_to_f32(uint8_t code) {
    uint32_t mag = code & 127u, sign = (code & 128u) << 24;
    uint32_t bits = mag == 127u ? 0x7fc00000u :
                    mag < 8u ? __float_as_uint(float(mag) / 512.f) : (mag + 960u) << 20;
    return __uint_as_float(sign | bits);
}
__device__ __forceinline__ __nv_bfloat16 unpack_e4m3fn_to_bf16(uint8_t code) {
    return __ushort_as_bfloat16(uint16_t(__float_as_uint(unpack_e4m3fn_to_f32(code)) >> 16));
}
__device__ __forceinline__ float4 unpack_e4m3fn4_prmt(uint32_t packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && \
    (!defined(__CUDACC_VER_MAJOR__) || (__CUDACC_VER_MAJOR__ > 12 || \
    (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 4)))
    uint32_t h0, h1;
    uint16_t lo = uint16_t(packed), hi = uint16_t(packed >> 16);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(lo));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(hi));
    __half a = __ushort_as_half(uint16_t(h0)), b = __ushort_as_half(uint16_t(h0 >> 16));
    __half c = __ushort_as_half(uint16_t(h1)), d = __ushort_as_half(uint16_t(h1 >> 16));
    return make_float4(__half2float(a), __half2float(b), __half2float(c), __half2float(d));
#else
    uint32_t xy = prmt_b32(packed, 0u, 0x4140u);
    uint32_t zw = prmt_b32(packed, 0u, 0x4342u);
    return make_float4(unpack_e4m3fn_to_f32(xy), unpack_e4m3fn_to_f32(xy >> 16),
                       unpack_e4m3fn_to_f32(zw), unpack_e4m3fn_to_f32(zw >> 16));
#endif
}
__device__ __forceinline__ uint8_t pack_e4m3fn_from_f32(float x) {
    uint32_t raw = __float_as_uint(x), mag = raw & 0x7fffffffu, sign = (raw >> 24) & 128u;
    if (mag > 0x7f800000u) return uint8_t(sign | 127u);
    if (mag >= 0x43e00000u) return uint8_t(sign | 126u);
    if (mag < 0x3c800000u) return uint8_t(sign | __float2uint_rn(__uint_as_float(mag)*512.f));
    uint32_t rounded = (mag + 0x7ffffu + ((mag >> 20) & 1u)) >> 20;
    return uint8_t(sign | (rounded - 960u));
}
__device__ __forceinline__ uint32_t pack_e4m3fn4_prmt(float4 v) {
    uint32_t xy = pack_e4m3fn_from_f32(v.x) | (uint32_t(pack_e4m3fn_from_f32(v.y)) << 16);
    uint32_t zw = pack_e4m3fn_from_f32(v.z) | (uint32_t(pack_e4m3fn_from_f32(v.w)) << 16);
    return prmt_b32(xy, zw, 0x6420u);
}

__device__ __forceinline__ void dequant_q4_g64_word(
        uint32_t word, __half scale, __half bias, float out[8]) {
    const float sc = __half2float(scale), bi = __half2float(bias);
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i)
        out[i] = fmaf(float((word >> (4*i)) & 15u), sc, bi);
}
template<class T>
__device__ __forceinline__ float dot_q4_g64_warp(
        const T* x, const uint32_t* words, const __half* scales, const __half* biases,
        unsigned K, unsigned lane) {
    float sum = 0.f;
    const unsigned n_words = K / 8;
    const bool vec_f32 = sizeof(T) == 4 && ((reinterpret_cast<size_t>(x) & 15u) == 0);
    for (unsigned j = lane; j < n_words; j += 32) {
        float w[8];
        dequant_q4_g64_word(words[j], scales[j >> 3], biases[j >> 3], w);
        if constexpr (sizeof(T) == 4) {
            if (vec_f32) {
                const float* xf = reinterpret_cast<const float*>(x) + 8 * j;
                float4 x0 = *reinterpret_cast<const float4*>(xf);
                float4 x1 = *reinterpret_cast<const float4*>(xf + 4);
                sum = fmaf(x0.x, w[0], sum); sum = fmaf(x0.y, w[1], sum);
                sum = fmaf(x0.z, w[2], sum); sum = fmaf(x0.w, w[3], sum);
                sum = fmaf(x1.x, w[4], sum); sum = fmaf(x1.y, w[5], sum);
                sum = fmaf(x1.z, w[6], sum); sum = fmaf(x1.w, w[7], sum);
                continue;
            }
        }
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) sum = fmaf(float(x[8*j+i]), w[i], sum);
    }
    return selkie_warp_sum(sum);
}

__device__ __forceinline__ float4 rotate128_warp(float4 v, unsigned lane) {
    float4 a = make_float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = make_float4(a.x + a.z, a.y + a.w, a.x - a.z, a.y - a.w);
    #pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
        float x = __shfl_xor_sync(0xffffffffu, v.x, bit);
        float y = __shfl_xor_sync(0xffffffffu, v.y, bit);
        float z = __shfl_xor_sync(0xffffffffu, v.z, bit);
        float w = __shfl_xor_sync(0xffffffffu, v.w, bit);
        v = (lane & bit) ? make_float4(x-v.x, y-v.y, z-v.z, w-v.w)
                         : make_float4(v.x+x, v.y+y, v.z+z, v.w+w);
    }
    constexpr float scale = 0.08838834764831844f;
    return make_float4(v.x * ((0x81c3725bu >> lane) & 1u ? -scale : scale),
                       v.y * ((0x45ab239du >> lane) & 1u ? -scale : scale),
                       v.z * ((0x0379cae5u >> lane) & 1u ? -scale : scale),
                       v.w * ((0x9bd10687u >> lane) & 1u ? -scale : scale));
}
"""

_DELTA = r"""
__device__ __forceinline__ bool selkie_delta_valid_tree(const RoundControlBlock& ctrl) {
    if (!ctrl.active_m || ctrl.active_m > ctrl.bucket_m || ctrl.bucket_m > 8
            || ctrl.anc[0] != -1) return false;
    for (unsigned t = 1; t < ctrl.active_m; ++t)
        if (unsigned(ctrl.anc[t]) >= t) return false;
    return true;
}

// A warp owns one [value head, value dimension] row. Keep the two operations
// identical during verification, ordinary decoding, and accepted-path replay.
__device__ __forceinline__ float selkie_delta_update(float s, float k_hat, float u, float gamma) {
    return fmaf(u, k_hat, gamma * s);
}

template<unsigned Dk, bool Verify, unsigned MaxSteps=8>
__device__ __forceinline__ void selkie_delta_rows(
        const float* state, const float* q, const float* k, const float* v,
        const float* a, const float* b, const float* alog, const float* bias,
        float* y, float* updated, float* keys, float* updates, float* gammas,
        const RoundControlBlock* ctrl, unsigned Hk, unsigned Hv, unsigned Dv,
        unsigned row, unsigned lane, float eps) {
    constexpr unsigned stripe = (Dk + 31) / 32, steps = Verify ? MaxSteps : 1;
    unsigned vh = row / Dv, dv = row % Dv, ratio = Hv / Hk, kh = vh / ratio;
    bool write_key = dv == 0 && vh % ratio == 0;
    bool valid = !Verify || selkie_delta_valid_tree(*ctrl);
    const float exp_alog = expf(alog[vh]), bias_v = bias[vh];
    const float inv_sqrt_dk = rsqrtf(float(Dk));

#if defined(__CUDA_ARCH__)
    if constexpr (Dk == 128) {
        const size_t st_base = size_t(row) * 128 + lane * 4;
        const bool aligned = ((reinterpret_cast<size_t>(state) | reinterpret_cast<size_t>(q)
                             | reinterpret_cast<size_t>(k)
                             | (Verify ? reinterpret_cast<size_t>(keys) : reinterpret_cast<size_t>(updated))) & 15u) == 0;
        if (aligned) {
            float4 s0 = *reinterpret_cast<const float4*>(state + st_base);
            float4 candidates[steps];
            #pragma unroll
            for (unsigned t = 0; t < steps; ++t) {
                if (Verify && t >= ctrl->bucket_m) continue;
                unsigned qi = (t*Hk + kh)*128, head = t*Hv + vh, vi = head*Dv + dv;
                int parent = Verify ? ctrl->anc[t] : -1;
                if (Verify && (!valid || t >= ctrl->active_m)) {
                    if (!lane) y[vi] = updates[vi] = 0.f;
                    if (!lane && !dv) gammas[head] = 0.f;
                    if (write_key) *reinterpret_cast<float4*>(keys + qi + lane*4) = make_float4(0.f, 0.f, 0.f, 0.f);
                    continue;
                }
                float4 qv = *reinterpret_cast<const float4*>(q + qi + lane*4);
                float4 kv = *reinterpret_cast<const float4*>(k + qi + lane*4);
                float qq = qv.x*qv.x + qv.y*qv.y + qv.z*qv.z + qv.w*qv.w;
                float kk = kv.x*kv.x + kv.y*kv.y + kv.z*kv.z + kv.w*kv.w;
                float qs = rsqrtf(selkie_warp_sum(qq) + eps) * inv_sqrt_dk;
                float ks = rsqrtf(selkie_warp_sum(kk) + eps);
                float dt = a[head] + bias_v;
                float softplus = fmax_nan(dt, 0.f) + log1pf(expf(-fabsf(dt)));
                float gamma = expf(-exp_alog * softplus);
                float4 s = s0;
                #pragma unroll
                for (unsigned p = 0; p < steps; ++p)
                    if (p < t && int(p) == parent) s = candidates[p];
                float4 khat = make_float4(kv.x * ks, kv.y * ks, kv.z * ks, kv.w * ks);
                float pred = fmaf(gamma * s.x, khat.x, fmaf(gamma * s.y, khat.y,
                             fmaf(gamma * s.z, khat.z, (gamma * s.w) * khat.w)));
                float u = selkie_sigmoid(b[head]) * (v[vi] - selkie_warp_sum(pred));
                float4 next = make_float4(
                    selkie_delta_update(s.x, khat.x, u, gamma),
                    selkie_delta_update(s.y, khat.y, u, gamma),
                    selkie_delta_update(s.z, khat.z, u, gamma),
                    selkie_delta_update(s.w, khat.w, u, gamma));
                candidates[t] = next;
                if (!Verify) *reinterpret_cast<float4*>(updated + st_base) = next;
                else if (write_key) *reinterpret_cast<float4*>(keys + qi + lane*4) = khat;
                float res = selkie_warp_sum(fmaf(next.x, qv.x * qs, fmaf(next.y, qv.y * qs,
                            fmaf(next.z, qv.z * qs, next.w * (qv.w * qs)))));
                if (!lane) {
                    y[vi] = res;
                    if (Verify) {
                        updates[vi] = u;
                        if (!dv) gammas[head] = gamma;
                    }
                }
            }
            return;
        }
    }
#endif

    // Hoist initial state once per row (cuts state reads by M x).
    float state0[stripe] = {};
    #pragma unroll
    for (unsigned i = 0; i < stripe; ++i) {
        unsigned j = lane + 32*i;
        if (j < Dk) state0[i] = state[size_t(row)*Dk + j];
    }
    // Fully unrolled selection avoids dynamic indexing into the register file.
    float candidates[steps][stripe] = {};
    #pragma unroll
    for (unsigned t = 0; t < steps; ++t) {
        if (Verify && t >= ctrl->bucket_m) continue;
        unsigned qi = (t*Hk + kh)*Dk, head = t*Hv + vh, vi = head*Dv + dv;
        int parent = Verify ? ctrl->anc[t] : -1;
        if (Verify && (!valid || t >= ctrl->active_m)) {
            if (!lane) y[vi] = updates[vi] = 0.f;
            if (!lane && !dv) gammas[head] = 0.f;
            if (write_key)
                for (unsigned j = lane; j < Dk; j += 32) keys[qi+j] = 0.f;
            continue;
        }
        float q_reg[stripe], k_reg[stripe];
        float qq = 0.f, kk = 0.f;
        #pragma unroll
        for (unsigned i = 0; i < stripe; ++i) {
            unsigned j = lane + 32*i;
            if (j < Dk) {
                q_reg[i] = q[qi+j];
                k_reg[i] = k[qi+j];
                qq = fmaf(q_reg[i], q_reg[i], qq);
                kk = fmaf(k_reg[i], k_reg[i], kk);
            }
        }
        float qs = rsqrtf(selkie_warp_sum(qq) + eps) * inv_sqrt_dk;
        float ks = rsqrtf(selkie_warp_sum(kk) + eps);
        float dt = a[head] + bias_v;
        float softplus = fmax_nan(dt, 0.f) + log1pf(expf(-fabsf(dt)));
        float gamma = expf(-exp_alog * softplus);
        float pred = 0.f;
        #pragma unroll
        for (unsigned i = 0; i < stripe; ++i) {
            unsigned j = lane + 32*i;
            if (j >= Dk) continue;
            float s = state0[i];
            #pragma unroll
            for (unsigned p = 0; p < steps; ++p)
                if (p < t && int(p) == parent) s = candidates[p][i];
            candidates[t][i] = s;
            pred = fmaf(gamma * s, k_reg[i] * ks, pred);
        }
        float u = selkie_sigmoid(b[head]) * (v[vi] - selkie_warp_sum(pred));
        float result = 0.f;
        #pragma unroll
        for (unsigned i = 0; i < stripe; ++i) {
            unsigned j = lane + 32*i;
            if (j >= Dk) continue;
            float k_hat = k_reg[i] * ks;
            float next = selkie_delta_update(candidates[t][i], k_hat, u, gamma);
            candidates[t][i] = next;
            result = fmaf(next, q_reg[i] * qs, result);
            if (!Verify) updated[size_t(row)*Dk+j] = next;
            else if (write_key) keys[qi+j] = k_hat;
        }
        result = selkie_warp_sum(result);
        if (!lane) {
            y[vi] = result;
            if (Verify) {
                updates[vi] = u;
                if (!dv) gammas[head] = gamma;
            }
        }
    }
}

template<unsigned Dk>
__device__ __forceinline__ void gated_deltanet_step_device(
        const float* state, const float* q, const float* k, const float* v,
        const float* a, const float* b, const float* alog, const float* bias,
        float* y, float* updated, unsigned Hk, unsigned Hv, unsigned Dv,
        unsigned row, unsigned lane, float eps=1e-6f) {
    selkie_delta_rows<Dk,false>(state,q,k,v,a,b,alog,bias,y,updated,nullptr,nullptr,
                               nullptr,nullptr,Hk,Hv,Dv,row,lane,eps);
}

template<unsigned Dk>
__device__ __forceinline__ void gated_deltanet_verify_journal_device(
        const float* state, const float* q, const float* k, const float* v,
        const float* a, const float* b, const float* alog, const float* bias,
        float* y, float* keys, float* updates, float* gamma, const RoundControlBlock& ctrl,
        unsigned Hk, unsigned Hv, unsigned Dv, unsigned row, unsigned lane, float eps=1e-6f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1030
    if constexpr (Dk == 128) {
        if (ctrl.bucket_m <= 4) {
            selkie_delta_rows<Dk,true,4>(state,q,k,v,a,b,alog,bias,y,nullptr,keys,updates,gamma,
                                        &ctrl,Hk,Hv,Dv,row,lane,eps);
            return;
        }
    }
#endif
    selkie_delta_rows<Dk,true>(state,q,k,v,a,b,alog,bias,y,nullptr,keys,updates,gamma,
                              &ctrl,Hk,Hv,Dv,row,lane,eps);
}

template<unsigned Dk>
__device__ __forceinline__ void gated_deltanet_commit_journal_device(
        const float* state, const float* keys, const float* updates, const float* gamma,
        const int32_t* path, unsigned path_length, const RoundControlBlock& ctrl, float* updated,
        unsigned Hk, unsigned Hv, unsigned Dv, unsigned row, unsigned lane) {
    unsigned vh = row / Dv, kh = vh / (Hv / Hk);
    int parent = -1;
    bool valid = selkie_delta_valid_tree(ctrl) && path_length <= ctrl.active_m;
    for (unsigned i = 0; valid && i < path_length; ++i) {
        int t = path[i];
        valid = t > parent && unsigned(t) < ctrl.active_m && ctrl.anc[t] == parent;
        parent = t;
    }
#if defined(__CUDA_ARCH__)
    if constexpr (Dk == 128) {
        if (((reinterpret_cast<size_t>(state) | reinterpret_cast<size_t>(keys)
              | reinterpret_cast<size_t>(updated)) & 15u) == 0) {
            size_t st_base = size_t(row) * 128 + lane * 4;
            float4 s = *reinterpret_cast<const float4*>(state + st_base);
            for (unsigned i = 0; valid && i < path_length; ++i) {
                unsigned t = path[i];
                float4 khv = *reinterpret_cast<const float4*>(keys + (t*Hk+kh)*128 + lane*4);
                float u = updates[t*Hv*Dv+row], g = gamma[t*Hv+vh];
                s.x = selkie_delta_update(s.x, khv.x, u, g);
                s.y = selkie_delta_update(s.y, khv.y, u, g);
                s.z = selkie_delta_update(s.z, khv.z, u, g);
                s.w = selkie_delta_update(s.w, khv.w, u, g);
            }
            *reinterpret_cast<float4*>(updated + st_base) = s;
            return;
        }
    }
#endif
    for (unsigned j = lane; j < Dk; j += 32) {
        float s = state[size_t(row)*Dk+j];
        for (unsigned i = 0; valid && i < path_length; ++i) {
            unsigned t = path[i];
            s = selkie_delta_update(s, keys[(t*Hk+kh)*Dk+j], updates[t*Hv*Dv+row], gamma[t*Hv+vh]);
        }
        updated[size_t(row)*Dk+j] = s;
    }
}
"""

_ATTENTION = r"""
__device__ __forceinline__ float selkie_warp_dot(
        const float* x, const float* y, unsigned n, unsigned lane) {
    float sum = 0.f;
    for (unsigned i = lane; i < n; i += 32) sum = fmaf(x[i], y[i], sum);
    return selkie_warp_sum(sum);
}

__device__ __forceinline__ float sparse_index_score_device(
        const float* q, const float* k, unsigned heads, unsigned dim, unsigned lane) {
    float total = 0.f;
    for (unsigned h = 0; h < heads; ++h)
        total += fmax_nan(0.f, selkie_warp_dot(q+h*dim, k, dim, lane));
    return total * rsqrtf(float(dim));
}

// Reserve rank zero for nonfinite scores, strictly below either signed zero.
__device__ __forceinline__ unsigned sparse_index_rank(float score) {
    if (!finite_bits(score)) return 0u;
    return (__float_as_uint(score) & 0x7fffffffu) + 1u;
}

// Nonnegative IEEE values sort by unsigned bits. A radix threshold admits all
// strictly higher scores, then low-index ties, compacted in token order.
__device__ __forceinline__ void sparse_index_topk_device(
        const float* scores, unsigned blocks, unsigned keep, int32_t* chosen, unsigned lane) {
    if (!keep || !blocks) return;
    if (keep > blocks) keep = blocks;
    unsigned threshold = 0;
    for (int bit = 30; bit >= 0; --bit) {
        unsigned trial = threshold | (1u << bit), count = 0;
        for (unsigned m = lane; m < blocks; m += 32)
            count += sparse_index_rank(scores[m]) >= trial;
        if (selkie_warp_sum_u32(count) >= keep) threshold = trial;
    }
    unsigned above = 0;
    for (unsigned m = lane; m < blocks; m += 32)
        above += sparse_index_rank(scores[m]) > threshold;
    unsigned quota = keep - selkie_warp_sum_u32(above);
    unsigned tied = 0, written = 0, prior = (1u << lane) - 1u;
    for (unsigned start = 0; start < blocks; start += 32) {
        unsigned m = start + lane;
        unsigned bits = m < blocks ? sparse_index_rank(scores[m]) : 0;
        bool tie = m < blocks && bits == threshold;
        unsigned ties = __ballot_sync(0xffffffffu, tie);
        bool take = bits > threshold || (tie && tied + __popc(ties & prior) < quota);
        unsigned selected = __ballot_sync(0xffffffffu, take);
        if (take) chosen[written + __popc(selected & prior)] = int32_t(m);
        written += __popc(selected);
        tied += __popc(ties);
    }
}

// Warp zero publishes both lists. A CTA barrier in the caller releases all
// gather warps only after the final position (including any tail) is ready.
__device__ __forceinline__ void sparse_index_select_device(
        const float* scores, unsigned blocks, unsigned keep, int32_t* chosen,
        int32_t* positions, unsigned visible, unsigned lane) {
    sparse_index_topk_device(scores, blocks, keep, chosen, lane);
    __syncwarp();
    for (unsigned i = lane; i < visible; i += 32)
        positions[i] = 4*(i < 4*keep ? unsigned(chosen[i/4]) : blocks) + i%4;
}

// k and v start at the mapped KV head. Positions include the visible partial tail.
template<unsigned Dim>
__device__ __forceinline__ void sparse_gqa_gather_device(
        const float* q, const float* k, const float* v, const int32_t* positions,
        unsigned visible, unsigned stride, const float* o_gate, float* out, unsigned lane) {
    float acc[(Dim+31)/32] = {};
    float peak = __uint_as_float(0xff800000u), mass = 0.f;
    for (unsigned i = 0; i < visible; ++i) {
        uint64_t base = uint64_t(positions[i]) * stride;
        float s = selkie_warp_dot(q, k+base, Dim, lane) * rsqrtf(float(Dim));
        float next = fmax_nan(peak, s);
        float alpha = flash_weight(peak, next), p = flash_weight(s, next);
        mass = fmaf(alpha, mass, p);
        #pragma unroll
        for (unsigned j = lane; j < Dim; j += 32)
            acc[j/32] = fmaf(p, v[base+j], alpha*acc[j/32]);
        peak = next;
    }
    #pragma unroll
    for (unsigned j = lane; j < Dim; j += 32) {
        float y = mass == 0.f ? 0.f : acc[j/32] / mass;
        out[j] = o_gate ? y * selkie_sigmoid(o_gate[j]) : y;
    }
}
"""

_MIXING = r"""
__device__ __forceinline__ void rmsnorm_group_device(
        const float* x, const float* w, float* out, unsigned group, unsigned lane,
        float eps=1e-6f, float offset=1.f, const float* gate=nullptr, bool round_first=false) {
    float scale = rsqrtf(selkie_warp_dot(x, x, group, lane)/float(group) + eps);
    for (unsigned i = lane; i < group; i += 32) {
        float y = x[i] * scale;
        if (round_first) y = bf16_fence(y);
        y *= w[i] + offset;
        if (round_first) y = bf16_fence(y);
        if (gate) y *= selkie_sigmoid(gate[i]);
        out[i] = round_first && gate ? bf16_fence(y) : y;
    }
}

// One warp per normalized multi-stream row. The caller provides rank floats
// of warp-private scratch for mid. A final read omits the injection matrix.
__device__ __forceinline__ void hyper_connection_read_device(
        const float* normed, const float* down, const float* up, const float* inject,
        float* mid, float* alpha, float* out, unsigned C, unsigned d, unsigned rank, unsigned lane) {
    unsigned width = C*d;
    for (unsigned i = 0; i < rank; ++i) {
        float a = selkie_warp_dot(normed, down+i*width, width, lane) / float(C);
        if (!lane) mid[i] = a * selkie_sigmoid(a);
    }
    __syncwarp();
    if (inject) {
        for (unsigned c = 0; c < C; ++c) {
            float a = selkie_warp_dot(normed, inject+c*width, width, lane) / float(C);
            if (!lane) alpha[c] = 2.f * selkie_sigmoid(a);
        }
    }
    for (unsigned j = 0; j < d; ++j) {
        float y = 0.f;
        for (unsigned c = 0; c < C; ++c) {
            unsigned i = c*d+j;
            float g = selkie_warp_dot(mid, up+i*rank, rank, lane);
            y = fmaf(normed[i], selkie_sigmoid(g), y);
        }
        if (!lane) out[j] = y / float(C);
    }
}
__device__ __forceinline__ void hyper_connection_inject_device(
        const float* h, const float* alpha, const float* x, float* out,
        unsigned C, unsigned d, unsigned lane) {
    for (unsigned i = lane; i < C*d; i += 32)
        out[i] = fmaf(alpha[i/d], x[i%d], h[i]);
}
"""

_CONV = r"""
// seq starts at the oldest tap for this channel. stride is the row width.
__device__ __forceinline__ float dilated_conv4_device(
        const float* seq, const float* weights, unsigned stride, unsigned dilation, bool silu) {
    if (dilation != 1 && dilation != 3) return __uint_as_float(0x7fc00000u);
    float y = 0.f;
    #pragma unroll
    for (unsigned tap = 0; tap < 4; ++tap)
        y = fmaf(seq[tap*dilation*stride], weights[tap], y);
    return silu ? y * selkie_sigmoid(y) : y;
}
"""

_MOE = r"""
__device__ __forceinline__ float lop3_prmt_e2m1_decode(uint32_t nibble) {
    // Byte LUT of twice the exact E2M1 levels. lop3 computes mag | (shifted & sign).
    uint32_t level = prmt_b32(0x03020100u, 0x0c080604u, nibble & 7u) & 255u;
    uint32_t mag = __float_as_uint(float(level) * 0.5f), bits;
    asm("lop3.b32 %0, %1, %2, %3, 0xf8;" : "=r"(bits)
        : "r"(mag), "r"(nibble << 28), "r"(0x80000000u));
    return __uint_as_float(bits);
}
template<class T>
__device__ __forceinline__ float nvfp4_dot16_f32(
        const T* x, const uint32_t* words, uint8_t scale, float global_scale=1.f) {
    float acc = 0.f;
    #pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        float w = lop3_prmt_e2m1_decode(words[i/8] >> (4*(i%8)));
        acc = fmaf(float(x[i]), w, acc);
    }
    // The checkpoint gain is relative to the product of the two format maxima.
    return acc * (unpack_e4m3fn_to_f32(scale) * (global_scale / 2688.f));
}
__device__ __forceinline__ float mxfp8_scale_antiftz(uint8_t exponent) {
    uint32_t bits = exponent == 0 ? 0x00400000u :
                    exponent == 255 ? 0x7fc00000u : uint32_t(exponent) << 23;
    return __uint_as_float(bits);
}
template<class T>
__device__ __forceinline__ float mxfp8_dot32_f32(
        const T* x, const uint8_t* codes, uint8_t scale) {
    float acc = 0.f;
    #pragma unroll
    for (unsigned i = 0; i < 32; ++i)
        acc = fmaf(float(x[i]), unpack_e4m3fn_to_f32(codes[i]), acc);
    // Explicit non-FTZ multiplication preserves E8M0 zero even in fast-math builds.
    float result;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(acc), "f"(mxfp8_scale_antiftz(scale)));
    return result;
}

// Single thread per row. Stable insertion orders ties by increasing expert ID.
// With a selection bias use sigmoid scores, excluding the bias from weights.
__device__ __forceinline__ void topk_router_device(
        const float* logits, unsigned n, unsigned k, int32_t* ids, float* weights,
        const float* bias=nullptr, float scale=1.f) {
    if (!k || k > n) return;
    bool valid = true;
    for (unsigned i = 0; i < n; ++i) {
        float score = bias ? selkie_sigmoid(logits[i]) + bias[i] : logits[i];
        valid &= finite_bits(logits[i]) && finite_bits(score);
        unsigned j = i < k ? i : k;
        while (j && score > weights[j-1]) {
            if (j < k) {
                weights[j] = weights[j-1];
                ids[j] = ids[j-1];
            }
            --j;
        }
        if (j < k) {
            weights[j] = score;
            ids[j] = int32_t(i);
        }
    }
    float peak = weights[0], mass = 0.f;
    for (unsigned i = 0; i < k; ++i) {
        float x = logits[ids[i]];
        weights[i] = bias ? selkie_sigmoid(x) : expf(x-peak);
        mass += weights[i];
    }
    for (unsigned i = 0; i < k; ++i)
        weights[i] = valid ? weights[i] * (scale / (mass + 1.e-20f)) : __uint_as_float(0x7fc00000u);
}
__device__ __forceinline__ float swiglu_capped_device(float g, float u, float gc, float uc) {
    if (!finite_bits(g) || !finite_bits(u)) return __uint_as_float(0x7fc00000u);
    float gate = gc > 0.f ? gc * tanhf(g/gc) : g;
    float up = uc > 0.f ? uc * tanhf(u/uc) : u;
    return gate * selkie_sigmoid(g) * up;
}
"""

_VERIFY_ZERO = r"""
// Initialize status_out to zero before dispatch. Only a failure bit leaves the kernel.
extern "C" __global__ void selkie_verify_zero_u64_kernel(
        const uint64_t* ptr, uint64_t n_u64, const uint8_t* tail_ptr,
        uint32_t tail_bytes, uint32_t* status_out) {
    uint64_t start = uint64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    uint64_t stride = uint64_t(gridDim.x)*blockDim.x;
    uint64_t dirty = 0;
    for (uint64_t i = start; i < n_u64; i += stride) dirty |= ptr[i];
    for (uint64_t i = start; i < tail_bytes; i += stride) dirty |= tail_ptr[i];
    if (dirty) atomicOr(status_out, 1u);
}
#endif
"""


_PDL = r"""
#ifndef SELKIE_CUDA_PDL
#define SELKIE_CUDA_PDL
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && (!defined(__CUDACC_VER_MAJOR__) || __CUDACC_VER_MAJOR__ >= 12)
#if !defined(__CUDACC_RTC__)
#include <cuda_device_runtime_api.h>
#else
// NVRTC has no runtime library to resolve device calls against. Emit the
// same grid dependency instructions as the CUDA device runtime header.
static inline __device__ void cudaGridDependencySynchronize() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}
static inline __device__ void cudaTriggerProgrammaticLaunchCompletion() {
    asm volatile("griddepcontrol.launch_dependents;");
}
#endif
#endif
#endif
"""


def emit_ops_cuh(arch: str = "sm89", *, pdl_overlap: bool = False) -> str:
    """Return the self-contained device header for a supported architecture."""
    if arch not in ("sm75", "sm80", "sm89", "sm90", "sm100", "sm103"):
        raise ValueError(f"unsupported CUDA architecture {arch!r}")
    if pdl_overlap and arch not in ("sm90", "sm100", "sm103"):
        raise ValueError("PDL requires sm90 or sm100 or sm103")
    # A translation unit may mix ordinary and PDL kernels in either order.
    return "".join((_ABI, _CODECS, _DELTA, _ATTENTION, _MIXING, _CONV, _MOE,
                    _VERIFY_ZERO, _PDL if pdl_overlap else ""))
