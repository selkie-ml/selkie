#include "cpu58_core.h"
#include <arm_neon.h>

// A word holds the two K neighbours of one output. Select just the
// requested half, including for the unpaired final term.
void cpu58_ordered_arm(void *ctx, int tid, int width) noexcept {
    const Gemm &g = *static_cast<Gemm *>(ctx);
    auto a = static_cast<const uint16_t *>(g.a);
    const size_t stride = ((g.k+1)/2)*64;
    for (size_t t = tid; t*32 < g.n; t += width) {
        auto b = static_cast<const uint16_t *>(g.b) + t*stride;
        float32x4_t sums[8]{};
        for (size_t first = 0; first < g.k; first += 256) {
            float32x4_t acc[8]{};
            for (size_t k = first; k < std::min(first+256, g.k); ++k) {
                const auto x = vdupq_n_f32(std::bit_cast<float>(uint32_t(a[k/2*64+k%2]) << 16));
                for (int j = 0; j < 8; ++j) {
                    auto pair = vreinterpretq_u32_u16(vld1q_u16(b + k/2*64 + 8*j));
                    auto bits = k%2 ? vandq_u32(pair, vdupq_n_u32(0xffff0000)) : vshlq_n_u32(pair, 16);
                    acc[j] = vfmaq_f32(acc[j], x, vreinterpretq_f32_u32(bits));
                }
            }
            for (int j = 0; j < 8; ++j) sums[j] = vaddq_f32(sums[j], acc[j]);
        }
        std::memcpy(static_cast<float *>(g.out)+t*32, sums, 4*std::min<size_t>(32, g.n-t*32));
        erase58(sums, sizeof sums);
    }
}
