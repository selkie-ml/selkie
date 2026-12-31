"""Reusable Metal source fragments. Importing this module loads no device SDK."""

_HEADER = """
#include <metal_stdlib>
using namespace metal;
inline float4 load4(device const bfloat* p) {
    // Packed storage needs only the two-byte alignment guaranteed by a BF16 slice.
    ushort4 raw=ushort4(*reinterpret_cast<device const packed_ushort4*>(p));
    return float4(as_type<bfloat4>(raw));
}
inline float4 load4(constant const bfloat* p) {
    ushort4 raw=ushort4(*reinterpret_cast<constant const packed_ushort4*>(p));
    return float4(as_type<bfloat4>(raw));
}
inline bool finite_bits(float probe) { return (as_type<uint>(probe)&0x7fffffffu)<0x7f800000u; }
inline float bf16_fence(float input_f) {
    uint bits_f=as_type<uint>(input_f);
    return as_type<float>((bits_f&0x7fffffffu)>0x7f800000u ? 0x7fc00000u :
                          (bits_f+0x7fffu+((bits_f>>16)&1u))&0xffff0000u);
}
inline float clip_norm(float sumsq, float bound) {
    return (as_type<uint>(sumsq)&0x7fffffffu)>0x7f800000u ? NAN : min(1.f,bound/(sqrt(sumsq)+1.e-6f));
}
inline float swiglu(float g, float u, float gc, float uc) {
    if (!finite_bits(g) || !finite_bits(u)) return NAN;
    return bf16_fence(tanh(clamp(g/gc,-15.f,15.f))*gc*(1.f/(1.f+exp(-g)))*(tanh(clamp(u/uc,-15.f,15.f))*uc));
}
"""
_PACKED = """
#include <metal_packed_numeric>
template<bool AlignedWeights> inline uint4 load_words(device const uint *w, ulong index) {
    if (AlignedWeights) return reinterpret_cast<device const uint4*>(w)[index];
    return uint4(reinterpret_cast<device const packed_uint4*>(w)[index]);
}
inline float4 e4m3(uint word) {
    using FP=packed_metal_fp8_e4m3<4>;
    return float4(unpack<bfloat>(FP(as_type<FP::storage_type>(word))));
}
inline uint pack_rne(float4 vec) {
    auto enc=pack<metal_fp8_e4m3_format, rounding_mode::to_nearest_even, saturation_mode::saturate>(vec);
    return as_type<uint>(enc.as_storage_type());
}
"""
_NV = """
inline float2 pair_e2m1(uint nibbles) {
    return float2(as_type<half2>(((nibbles&0x00080008u)<<12)|((nibbles&0x00070007u)<<9)));
}
inline void decode_e2m1(uint word4, thread float4 &lo, thread float4 &hi) {
    float2 qa=pair_e2m1(word4), qb=pair_e2m1(word4>>4), qc=pair_e2m1(word4>>8), qd=pair_e2m1(word4>>12);
    lo=float4(qa.x,qb.x,qc.x,qd.x);
    hi=float4(qa.y,qb.y,qc.y,qd.y);
}
inline float dot16(device const bfloat *p, float4 a, float4 b, float4 c, float4 d) {
    return (dot(a,load4(p))+dot(b,load4(p+4))) + (dot(c,load4(p+8))+dot(d,load4(p+12)));
}
"""

_ROTATE = r"""
#include <metal_stdlib>
using namespace metal;

inline float4 rotate128(float4 v, uint lane) {
    uint4 mask(0x81c3725bu, 0x45ab239du, 0x0379cae5u, 0x9bd10687u);
    float4 sign = 1.f - 2.f * float4((mask >> lane) & 1u);
    v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(v.xy + v.zw, v.xy - v.zw);
    #pragma unroll
    for (ushort bit = 1; bit < 32; bit <<= 1) {
        float4 peer = simd_shuffle_xor(v, bit);
        v = (lane & bit) ? peer - v : v + peer;
    }
    return (v * 0.08838834764831844f) * sign;
}
"""

_FLASH_MATH = """
inline bool is_nan_b(float x) {
    return (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u;
}
inline float fmax_nan(float x, float y) {
    return (is_nan_b(x) || is_nan_b(y)) ? as_type<float>(0x7fc00000u) : max(x, y);
}
inline bool is_neg_inf_b(float x) {
    return as_type<uint>(x) == 0xff800000u;
}
// Keep the empty state stable even with finite-math-only optimizations.
inline float flash_weight(float logit, float peak) {
    return (is_neg_inf_b(logit) && !is_nan_b(peak)) ? 0.f : exp(logit - peak);
}
"""

_FLASH_NAX = """
#include <metal_packed_numeric>
#if __has_include(<metal_tensor>)
#include <metal_tensor>
#endif
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

inline void flash_unpack8(threadgroup half* dest, uint2 bits) {
    using FP = packed_metal_fp8_e4m3<8>;
    auto v = unpack<half>(FP(as_type<FP::storage_type>(bits)));
    auto dst4 = reinterpret_cast<threadgroup half4*>(dest);
    dst4[0] = half4(v[0], v[1], v[2], v[3]);
    dst4[1] = half4(v[4], v[5], v[6], v[7]);
}
inline float4 flash_unpack4(device const uchar* src) {
    using FP = packed_metal_fp8_e4m3<4>;
    uint bits = *reinterpret_cast<device const uint*>(src);
    return float4(unpack<half>(FP(as_type<FP::storage_type>(bits))));
}
"""
