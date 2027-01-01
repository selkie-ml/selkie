#include "cpu58_lut.h"
#include "cpu58_core.h"
#ifdef SELKIE_CPU58_PLANS
#include "w69b_stream.h"
namespace selkie::cpu58 {
void run_lut_stream(const uint8_t* table, const uint8_t* src, uint8_t* dst, size_t n, bool nt) {
    size_t i = 0;
    if (nt && aligned69(src) && aligned69(dst)) {
        for (; n-i >= 16; i+=16) {
            auto v = load69(src+i,true);
            auto bytes = reinterpret_cast<unsigned char*>(&v);
            for (unsigned j=0; j<16; ++j) bytes[j] = table[bytes[j]];
            store69(dst+i,v,true);
        }
    }
    for (; i<n; ++i) dst[i] = table[src[i]];
    publish69(nt);
}
} // namespace selkie::cpu58
#endif
#ifdef SELKIE_NEON
#include <arm_neon.h>
#endif
#ifdef SELKIE_SME2
extern "C" void c58_luti2(const void *, const void *, void *) noexcept;
extern "C" void c58_luti4(const void *, const void *, void *) noexcept;
#endif
#ifdef SELKIE_X86
#include <immintrin.h>
namespace {
__attribute__((target("avx2")))
size_t shuffle(const uint8_t *table, unsigned entries, const uint8_t *src, uint8_t *out, size_t n) {
    size_t i = 0;
    for (; i+32 <= n; i += 32) {
        const auto idx = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src+i));
        auto result = _mm256_setzero_si256();
        for (unsigned j = 0; j < entries; j += 16) {
            const auto t = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(table+j)));
            auto v = _mm256_shuffle_epi8(t,idx);
            if (entries == 64)
                v = _mm256_and_si256(v,_mm256_cmpeq_epi8(_mm256_and_si256(idx,_mm256_set1_epi8(48)),
                                                        _mm256_set1_epi8(j)));
            result = _mm256_or_si256(result,v);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(out+i), result);
    }
    return i;
}
__attribute__((target("avx2")))
size_t packed4(const uint8_t *table, const uint8_t *src, uint8_t *out, size_t n) {
    const auto t = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(table)));
    size_t i = 0;
    for (; i+32 <= n; i+=32) {
        const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src+i/2));
        const auto pairs = _mm256_cvtepu8_epi16(bytes);
        const auto mixed = _mm256_or_si256(pairs,_mm256_slli_epi16(pairs,4));
        const auto idx = _mm256_and_si256(mixed,_mm256_set1_epi16(0x0f0f));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(out+i),_mm256_shuffle_epi8(t,idx));
    }
    return i;
}
#ifdef CPU58_HAS_VBMI
__attribute__((target("avx512f,avx512bw,avx512vbmi")))
size_t vbmi(const uint8_t *table, const uint8_t *src, uint8_t *out, size_t n) {
    size_t i = 0;
    auto t = _mm512_loadu_si512(table);
    for (; i+64 <= n; i += 64)
        _mm512_storeu_si512(out+i,_mm512_permutexvar_epi8(_mm512_loadu_si512(src+i),t));
    return i;
}
#endif
}
#endif

namespace {
void lookup(const uint8_t *table, unsigned entries, const uint8_t *src, uint8_t *out,
            size_t n, [[maybe_unused]] uint64_t mask) noexcept {
    size_t i = 0;
#ifdef SELKIE_NEON
    if (mask & C58_NEON) {
        if (entries == 16) {
            auto t = vld1q_u8(table);
            for (; i+16 <= n; i+=16) vst1q_u8(out+i,vqtbl1q_u8(t,vld1q_u8(src+i)));
        } else {
            auto t = vld1q_u8_x4(table);
            for (; i+16 <= n; i+=16) vst1q_u8(out+i,vqtbl4q_u8(t,vld1q_u8(src+i)));
        }
    }
#elif defined(SELKIE_X86)
#ifdef CPU58_HAS_VBMI
    if (entries == 64 && has58(mask,C58_AVX512F|C58_AVX512BW|C58_VBMI)) i = vbmi(table,src,out,n);
#endif
    if (mask & C58_AVX2) i += shuffle(table,entries,src+i,out+i,n-i);
#else
    (void)entries;
#endif
    for (; i < n; ++i) out[i] = table[src[i]];
}
int bytes(const uint8_t *t, unsigned entries, const uint8_t *src, uint8_t *out,
          size_t n, uint64_t mask) noexcept {
    if (!t || !src || !out) return C58_EINVAL;
    for (size_t i = 0; i < n; ++i) if (src[i] >= entries) return C58_EBOUNDS;
#ifdef SELKIE_SME2
    // On Apple M5 Ultra, NEON vqtbl1q_u8 beats per-128B scalar-pack + luti4
    // (smstart/smstop + ldr zt0) by 19-29x. Keep luti4 when explicitly selected.
    if (entries == 16 && n >= 128 && !(mask & C58_NEON) && has58(mask,C58_SME2|C58_LUTI4) && sme_svl() == 64) {
        alignas(64) uint32_t slots[16];
        alignas(64) uint8_t packed[64];
        for (int i = 0; i < 16; ++i) slots[i] = t[i];
        while (n >= 128) {
            for (int i = 0; i < 64; ++i) packed[i] = src[2*i] | (src[2*i+1]<<4);
            c58_luti4(slots,packed,out);
            n -= 128;
            src += 128;
            out += 128;
        }
        erase58(slots,sizeof slots);
        erase58(packed,sizeof packed);
    }
#endif
    lookup(t,entries,src,out,n,mask);
    return C58_OK;
}
}
int byte_lut16(const uint8_t *t, const uint8_t *idx, uint8_t *out, size_t n, uint64_t mask) noexcept {
    return bytes(t,16,idx,out,n,mask);
}
int byte_lut64(const uint8_t *t, const uint8_t *idx, uint8_t *out, size_t n, uint64_t mask) noexcept {
    return bytes(t,64,idx,out,n,mask);
}

int packed_lut58(const uint8_t *table, unsigned entries, const uint8_t *src, unsigned bits,
                 uint8_t *out, size_t count, uint64_t mask) noexcept {
    if (!table || !src || !out || bits < 2 || bits > 4 || count > (SIZE_MAX-7)/bits ||
        (entries != (1u<<bits) && !(bits == 2 && entries == 3))) return C58_EINVAL;
    auto code = [=](size_t i) {
        const auto byte = i*bits/8, shift = i*bits%8;
        unsigned u = src[byte];
        if (shift+bits > 8) u |= unsigned(src[byte+1]) << 8;
        return (u>>shift)&((1u<<bits)-1);
    };
    if (entries == 3)
        for (size_t i = 0; i < count; ++i) if (code(i)==3) return C58_EBOUNDS;
    size_t i = 0;
#ifdef SELKIE_SME2
    // On Apple M5 Ultra, NEON packed4 beats per-128B luti4 by 9-12x; use luti4
    // here only when NEON is not selected (e.g. explicit backend="luti4").
    if ((bits == 2 || (bits == 4 && !(mask & C58_NEON))) &&
        has58(mask,C58_SME2|(bits == 2 ? C58_LUTI2 : C58_LUTI4))
        && sme_svl() == 64) {
        alignas(64) uint32_t slots[16]{};
        for (unsigned j = 0; j < entries; ++j) slots[j] = table[j];
        const size_t block = 512/bits;
        for (; i+block <= count; i += block)
            (bits == 2 ? c58_luti2 : c58_luti4)(slots,src+i*bits/8,out+i);
        erase58(slots,sizeof slots);
    }
#endif
#ifdef SELKIE_NEON
    if (bits == 4 && (mask & C58_NEON)) {
        auto t = vld1q_u8(table);
        for (; i+32 <= count; i += 32) {
            auto q = vld1q_u8(src+i/2);
            uint8x16x2_t pair{{vqtbl1q_u8(t,vandq_u8(q,vdupq_n_u8(15))),vqtbl1q_u8(t,vshrq_n_u8(q,4))}};
            vst2q_u8(out+i,pair);
        }
    }
#endif
#ifdef SELKIE_X86
    if (bits == 4 && (mask & C58_AVX2)) i = packed4(table,src,out,count);
#endif
    if (i == count) return C58_OK;
    if (!mask) {
        for (; i < count; ++i) out[i] = table[code(i)];
        return C58_OK;
    }
    alignas(64) uint8_t idx[256], padded[16]{};
    std::memcpy(padded,table,entries);
    while (i < count) {
        const auto n = std::min<size_t>(sizeof idx,count-i);
        for (size_t j = 0; j < n; ++j) idx[j] = code(i+j);
        lookup(padded,16,idx,out+i,n,mask);
        i += n;
    }
    erase58(padded,sizeof padded);
    erase58(idx,sizeof idx);
    return C58_OK;
}
