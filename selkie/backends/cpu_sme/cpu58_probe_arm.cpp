#include "cpu58_internal.h"
#include <arm_neon.h>
#include <cstring>

namespace {
// Keep both the input and the full result opaque to constant folding.
template<class T> inline T opaque(T x) noexcept {
    asm volatile("" : "+w"(x));
    return x;
}
template<class T> inline bool same(T x, T expected) noexcept {
    x = opaque(x);
    return !memcmp(&x, &expected, sizeof(x));
}

#ifdef CPU58_HAS_NEON
bool neon() noexcept {
    const auto x = opaque(vdupq_n_f32(1.5f));
    const uint8_t data[] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    const uint8_t idx[] = {15,7,2,16,0,5,6,1,14,10,11,13,8,9,4,255};
    const uint8_t ref[] = {15,7,2,0,0,5,6,1,14,10,11,13,8,9,4,0};
    return same(vaddq_f32(x, x), vdupq_n_f32(3)) &&
           same(vqtbl1q_u8(opaque(vld1q_u8(data)), opaque(vld1q_u8(idx))), vld1q_u8(ref));
}
#endif
#ifdef CPU58_HAS_DOT
__attribute__((noinline, target("+dotprod"))) bool dot() noexcept {
    const auto a = opaque(vdupq_n_s8(-2)), b = opaque(vdupq_n_s8(3));
    return same(vdotq_s32(vdupq_n_s32(1), a, b), vdupq_n_s32(-23));
}
#endif
#ifdef CPU58_HAS_I8MM
__attribute__((noinline, target("+i8mm"))) bool i8mm() noexcept {
    const auto a = opaque(vdupq_n_s8(-2)), b = opaque(vdupq_n_s8(3));
    return same(vmmlaq_s32(vdupq_n_s32(1), a, b), vdupq_n_s32(-47));
}
#endif
#ifdef CPU58_HAS_ARM_BF16
__attribute__((noinline, target("+bf16"))) bool bf16() noexcept {
    const auto a = vreinterpretq_bf16_u16(opaque(vdupq_n_u16(0x3fc0)));
    return same(vbfmmlaq_f32(vdupq_n_f32(1), a, a), vdupq_n_f32(10));
}
#endif
#ifdef CPU58_HAS_ARM_FP16
__attribute__((noinline, target("+fp16"))) bool fp16() noexcept {
    const auto a = vreinterpretq_f16_u16(opaque(vdupq_n_u16(0x3e00)));
    const auto sum = opaque(vaddq_f16(a, a));
    return same(vcvt_f32_f16(vget_low_f16(sum)), vdupq_n_f32(3)) &&
           same(vreinterpretq_u16_f16(sum), vdupq_n_u16(0x4200));
}
#endif

#ifdef CPU58_HAS_SME2_ASM
extern "C" {
uint64_t c58_sme_svl_bytes();
uint64_t c58_sme_probe_base();
void c58_sme_probe_sme2();
void c58_sme_probe_bfmopa(const void*, void*);
void c58_sme_probe_fmopa(const void*, void*);
void c58_sme_probe_smopa(const void*, void*);
void c58_sme_probe_b16b16(const void*, void*);
void c58_sme_probe_f16f16(const void*, void*);
void c58_sme_probe_luti2(const void*, const void*, void*);
void c58_sme_probe_luti4(const void*, const void*, void*);
void c58_sme_bench_pair(uint32_t);
void c58_sme_bench_zero(uint32_t);
void c58_sme_diag_sfp_in_sm(uint32_t);
void c58_sme_diag_sfp_outside(uint32_t);
}

bool lookup(bool two) noexcept {
    alignas(64) uint32_t table[16];
    alignas(64) uint8_t packed[64];
    // First the byte vectors, then the same number of word vectors.
    alignas(64) uint8_t out[64 + 512 + 64], expected[sizeof(out)];
    memset(out, 0xa5, sizeof(out));
    memcpy(expected, out, sizeof(out));
    for (unsigned i = 0; i < 16; ++i) table[i] = 11*i + 7;
    for (unsigned i = 0; i < 64; ++i) packed[i] = uint8_t(73*i + 29);
    const unsigned bits = two ? 2 : 4, bytes = 512 / bits;
    for (unsigned i = 0; i < bytes; ++i) {
        const auto index = (packed[i*bits/8] >> (i*bits%8)) & ((1u << bits) - 1);
        expected[64+i] = uint8_t(table[index]);
        if (i < bytes/4) memcpy(expected + 64 + bytes + 4*i, &table[index], 4);
    }
    (two ? c58_sme_probe_luti2 : c58_sme_probe_luti4)(table, packed, out + 64);
    return !memcmp(expected, out, sizeof(out));
}

bool product(uint32_t id) noexcept {
    alignas(64) uint32_t in[16], out[48];
    uint32_t value, expected;
    void (*fn)(const void*, void*);
    // One full row of a square outer product of ones. The widening
    // variants reduce pairs of halfwords or groups of four signed bytes.
    switch (id) {
    case B16F32: value = 0x3f803f80; expected = 0x40000000; fn = c58_sme_probe_bfmopa; break;
    case F16F32: value = 0x3c003c00; expected = 0x40000000; fn = c58_sme_probe_fmopa; break;
    case I8I32: value = 0xffffffff; expected = 4; fn = c58_sme_probe_smopa; break;
    case B16B16: value = expected = 0x3f803f80; fn = c58_sme_probe_b16b16; break;
    case F16F16: value = expected = 0x3c003c00; fn = c58_sme_probe_f16f16; break;
    default: return false;
    }
    for (auto& x : in) x = value;
    memset(out, 0xa5, sizeof(out));
    fn(in, out + 16);
    for (unsigned i = 0; i < 48; ++i)
        if (out[i] != (i >= 16 && i < 32 ? expected : 0xa5a5a5a5)) return false;
    return true;
}

bool sme(ProbeRecord& r) noexcept {
    r.svl_bytes = c58_sme_svl_bytes();
    switch (r.leaf_id) {
    case SME_BASE: return c58_sme_probe_base() == r.svl_bytes;
    case SME2: c58_sme_probe_sme2(); return true;
    case TIMING_SME: {
        r.pair_ns = c58_median_ns(c58_sme_bench_pair, 2048);
        r.zero_ns = c58_median_ns(c58_sme_bench_zero, 2048);
        const double outside = c58_median_ns(c58_sme_diag_sfp_outside, 8192);
        if (!(outside > 0)) return false;
        r.penalty = c58_median_ns(c58_sme_diag_sfp_in_sm, 8192) / outside;
        return r.penalty > 0;
    }
    default:
        if (r.svl_bytes != 64) return false;
        if (r.leaf_id == LUTI2 || r.leaf_id == LUTI4) return lookup(r.leaf_id == LUTI2);
        return product(r.leaf_id);
    }
}
#endif
}

bool c58_run_leaf(ProbeRecord& r) noexcept {
    switch (r.leaf_id) {
#ifdef CPU58_HAS_NEON
    case NEON: return neon();
#endif
#ifdef CPU58_HAS_DOT
    case DOT: return dot();
#endif
#ifdef CPU58_HAS_I8MM
    case I8MM: return i8mm();
#endif
#ifdef CPU58_HAS_ARM_BF16
    case ARM_BF16: return bf16();
#endif
#ifdef CPU58_HAS_ARM_FP16
    case ARM_FP16: return fp16();
#endif
#ifdef CPU58_HAS_SME2_ASM
    default: return sme(r);
#else
    default: return false;
#endif
    }
}
