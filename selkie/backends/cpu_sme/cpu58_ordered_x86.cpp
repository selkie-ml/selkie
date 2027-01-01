#include "cpu58_core.h"
#include <immintrin.h>

__attribute__((target("avx2,fma")))
void cpu58_ordered_avx2(void *ctx, int tid, int width) noexcept {
    const auto &g = *static_cast<const Gemm *>(ctx);
    auto a = static_cast<const uint16_t *>(g.a);
    const size_t stride = (g.k+1)/2*64;
    for (size_t t = tid; t*32 < g.n; t += width) {
        auto b = static_cast<const uint16_t *>(g.b) + t*stride;
        __m256 sums[4]{};
        for (size_t first = 0; first < g.k; first += 256) {
            __m256 acc[4]{};
            for (size_t k = first; k < std::min(first+256, g.k); ++k) {
                const __m256 x = _mm256_set1_ps(
                    std::bit_cast<float>(uint32_t(a[k/2*64+k%2]) << 16));
                const bool hi = (k % 2) != 0;
                const uint16_t *row = b + k/2*64;
                for (int j = 0; j < 4; ++j) {
                    auto raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(row + j*16));
                    auto bits = hi ? _mm256_and_si256(raw, _mm256_set1_epi32(-65536))
                                   : _mm256_slli_epi32(raw, 16);
                    acc[j] = _mm256_fmadd_ps(x, _mm256_castsi256_ps(bits), acc[j]);
                }
            }
            for (int j = 0; j < 4; ++j) sums[j] = _mm256_add_ps(sums[j], acc[j]);
        }
        std::memcpy(static_cast<float *>(g.out)+t*32, sums, 4*std::min<size_t>(32, g.n-t*32));
        erase58(sums, sizeof sums);
    }
}

__attribute__((target("avx512f,fma")))
void cpu58_ordered_avx512(void *ctx, int tid, int width) noexcept {
    const auto &g = *static_cast<const Gemm *>(ctx);
    auto a = static_cast<const uint16_t *>(g.a);
    const size_t stride = (g.k+1)/2*64;
    for (size_t t = tid; t*32 < g.n; t += width) {
        auto b = static_cast<const uint16_t *>(g.b) + t*stride;
        __m512 sums[2]{};
        for (size_t first = 0; first < g.k; first += 256) {
            __m512 acc[2]{};
            for (size_t k = first; k < std::min(first+256, g.k); ++k) {
                const __m512 x = _mm512_set1_ps(
                    std::bit_cast<float>(uint32_t(a[k/2*64+k%2]) << 16));
                const bool hi = (k % 2) != 0;
                const uint16_t *row = b + k/2*64;
                for (int j = 0; j < 2; ++j) {
                    auto raw = _mm512_loadu_si512(row + j*32);
                    auto bits = hi ? _mm512_and_si512(raw, _mm512_set1_epi32(-65536))
                                   : _mm512_maskz_slli_epi32(0xffff, raw, 16);
                    acc[j] = _mm512_fmadd_ps(x, _mm512_castsi512_ps(bits), acc[j]);
                }
            }
            for (int j = 0; j < 2; ++j) sums[j] = _mm512_add_ps(sums[j], acc[j]);
        }
        std::memcpy(static_cast<float *>(g.out)+t*32, sums, 4*std::min<size_t>(32, g.n-t*32));
        erase58(sums, sizeof sums);
    }
}
