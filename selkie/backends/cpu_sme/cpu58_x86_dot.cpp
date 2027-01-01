#include "cpu58_core.h"
#include <immintrin.h>

#ifdef CPU58_HAS_VNNI
__attribute__((target("avx512f,avx512bw,avx512vnni")))
int x86_a8(const int8_t *a, const uint8_t *q, int &sum) noexcept {
    auto packed = _mm512_maskz_cvtepu8_epi16(0xffffffff,_mm256_loadu_si256(reinterpret_cast<const __m256i *>(q)));
    auto codes = _mm512_and_si512(_mm512_or_si512(packed,_mm512_maskz_slli_epi16(0xffffffff,packed,4)),
                                  _mm512_set1_epi16(0x0f0f));
    auto x = _mm512_loadu_si512(a);
    const auto zero = _mm512_setzero_si512();
    auto sums = _mm512_dpbusd_epi32(zero,_mm512_set1_epi8(1),x);
    auto dots = _mm512_dpbusd_epi32(zero,codes,x);
    sum = 0;
    int total = 0;
    for (int i = 0; i < 16; ++i) {
        sum += ((__v16si)sums)[i];
        total += ((__v16si)dots)[i];
    }
    return total;
}
#endif

namespace {
__attribute__((target("avx2")))
void avx2(const Gemm &g, const int8_t *a, const int8_t *b, int32_t *out) {
    for (int j = 0; j < 32; j += 4) {
        auto s = _mm256_setzero_si256();
        for (size_t k = 0; k < g.k/4; ++k) {
            int bits;
            std::memcpy(&bits,a+128*k,4);
            auto x = _mm256_cvtepi8_epi16(_mm_set1_epi32(bits));
            auto y = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b+128*k+j*4)));
            s = _mm256_add_epi32(s,_mm256_madd_epi16(x,y));
        }
        auto z = _mm_hadd_epi32(_mm256_castsi256_si128(s),_mm256_extracti128_si256(s,1));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(out+j),z);
    }
}
#ifdef CPU58_HAS_AVX512BW
__attribute__((target("avx512f,avx512bw")))
void bw(const Gemm &g, const int8_t *a, const int8_t *b, int32_t *out) {
    for (int j = 0; j < 32; j += 8) {
        auto s = _mm512_setzero_si512();
        for (size_t k = 0; k < g.k/4; ++k) {
            int bits;
            std::memcpy(&bits,a+128*k,4);
            auto x = _mm512_maskz_cvtepi8_epi16(0xffffffff,_mm256_set1_epi32(bits));
            auto y = _mm512_maskz_cvtepi8_epi16(0xffffffff,_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b+128*k+j*4)));
            s = _mm512_add_epi32(s,_mm512_madd_epi16(x,y));
        }
        auto z = _mm512_add_epi32(s,_mm512_maskz_srli_epi64(255,s,32));
        _mm512_mask_compressstoreu_epi32(out+j,0x5555,z);
    }
}
#endif
#ifdef CPU58_HAS_VNNI
__attribute__((target("avx512f,avx512bw,avx512vnni")))
void vnni(const Gemm &g, const int8_t *a, const int8_t *b, int32_t *out) {
    const auto bias = _mm512_set1_epi8(-128);
    for (int j = 0; j < 32; j += 16) {
        auto s = _mm512_setzero_si512();
        for (size_t k = 0; k < g.k/4; ++k) {
            int bits;
            std::memcpy(&bits,a+128*k,4);
            auto x = _mm512_xor_si512(_mm512_set1_epi32(bits),bias);
            auto y = _mm512_loadu_si512(b+128*k+j*4);
            // Non-saturating modular correction cancels the unsigned bias.
            s = _mm512_sub_epi32(_mm512_dpbusd_epi32(s,x,y),
                                 _mm512_dpbusd_epi32(_mm512_setzero_si512(),bias,y));
        }
        _mm512_storeu_si512(out+j,s);
    }
}
#endif
#ifdef CPU58_HAS_X86_BF16
__attribute__((target("avx512f,avx512bf16")))
void bf(const Gemm &g, const int8_t *a, const int8_t *b, int32_t *out) {
    for (int j = 0; j < 32; j += 16) {
        __m512 total = _mm512_setzero_ps();
        for (size_t start = 0; start < g.k/2; start += 128) {
            auto acc = _mm512_setzero_ps();
            for (size_t k = start; k < std::min(start+128,g.k/2); ++k) {
                int bits;
                std::memcpy(&bits,a+128*k,4);
                acc = _mm512_dpbf16_ps(acc,(__m512bh)_mm512_set1_epi32(bits),
                                       (__m512bh)_mm512_loadu_si512(b+128*k+j*4));
            }
            total = _mm512_add_ps(total,acc);
        }
        _mm512_storeu_ps(out+j,total);
    }
}
#endif
template<auto dot>
void panel(void *ctx, int tid, int w) noexcept {
    const auto &g = *static_cast<const Gemm *>(ctx);
    const auto across = (g.n+31)/32, groups = g.k/(g.kind ? 4 : 2);
    for (size_t i = tid; i < g.m*across; i += w) {
        const auto r = i/across, n = i%across*32;
        const auto a = static_cast<const int8_t *>(g.a)+(r/32*groups*32+r%32)*4;
        const auto b = static_cast<const int8_t *>(g.b)+n*groups*4;
        alignas(64) int32_t result[32];
        dot(g,a,b,result);
        std::memcpy(static_cast<char *>(g.out)+4*(r*g.n+n),result,4*std::min<size_t>(32,g.n-n));
        erase58(result,sizeof result);
    }
}
}
Task x86_dot58(uint64_t mask, int kind) noexcept {
#ifdef CPU58_HAS_X86_BF16
    if (!kind && has58(mask,C58_AVX512F|C58_X86_BF16)) return panel<bf>;
#endif
    if (kind != 2) return nullptr;
#ifdef CPU58_HAS_VNNI
    if (has58(mask,C58_AVX512F|C58_AVX512BW|C58_VNNI)) return panel<vnni>;
#endif
#ifdef CPU58_HAS_AVX512BW
    if (has58(mask,C58_AVX512F|C58_AVX512BW)) return panel<bw>;
#endif
    return mask & C58_AVX2 ? panel<avx2> : nullptr;
}
