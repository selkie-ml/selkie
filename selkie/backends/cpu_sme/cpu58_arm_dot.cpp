#include "cpu58_core.h"
#include <arm_neon.h>

#ifdef CPU58_HAS_DOT
__attribute__((target("+dotprod")))
int arm_a8(const int8_t *a, const uint8_t *q, int &sum) noexcept {
    int32x4_t dot{}, total{};
    for (int i = 0; i < 64; i += 16) {
        auto pack = vld1_u8(q + i/2);
        auto codes = vzip_u8(vand_u8(pack, vdup_n_u8(15)), vshr_n_u8(pack,4));
        auto x = vld1q_s8(a+i);
        dot = vdotq_s32(dot, x, vreinterpretq_s8_u8(vcombine_u8(codes.val[0], codes.val[1])));
        total = vdotq_s32(total, x, vdupq_n_s8(1));
    }
    sum = vaddvq_s32(total);
    return vaddvq_s32(dot);
}

__attribute__((target("+dotprod")))
static void sdot(void *ctx, int tid, int w) noexcept {
    const auto &g = *static_cast<Gemm *>(ctx);
    const auto panels = (g.n+31)/32, groups = (g.k+3)/4;
    for (size_t i = tid; i < g.m*panels; i += w) {
        auto r = i/panels, n = i%panels*32;
        auto a = static_cast<const int8_t *>(g.a)+(r/32*groups*32+r%32)*4;
        auto b = static_cast<const int8_t *>(g.b)+n*groups*4;
        int32x4_t acc[8]{};
        for (size_t k = 0; k < groups; ++k) {
            uint32_t x = 0;
            std::memcpy(&x, a+k*128, std::min<size_t>(4,g.k-4*k));
            for (int j = 0; j < 8; ++j)
                acc[j] = vdotq_s32(acc[j], vreinterpretq_s8_u32(vdupq_n_u32(x)),
                                   vld1q_s8(b+k*128+j*16));
        }
        std::memcpy(static_cast<int32_t *>(g.out)+r*g.n+n, acc, 4*std::min<size_t>(32,g.n-n));
        erase58(acc, sizeof acc);
    }
}
#endif

#ifdef CPU58_HAS_I8MM
// Concatenate two packed quartets per row and column for the 2x8 x 8x2 dot.
__attribute__((target("+i8mm")))
static void i8mm(void *ctx, int tid, int width) noexcept {
    const auto &g = *static_cast<Gemm *>(ctx);
    const auto panels = (g.n+31)/32, groups = g.k/4;
    for (size_t i = tid; i < (g.m+1)/2*panels; i += width) {
        auto r = i/panels*2, n = i%panels*32;
        auto a = static_cast<const int8_t *>(g.a)+(r/32*groups*32+r%32)*4;
        auto b = static_cast<const int8_t *>(g.b)+n*groups*4;
        int32x4_t acc[16]{};
        auto pair = [](const int8_t *p) {
            auto halves = vzip_s32(vreinterpret_s32_s8(vld1_s8(p)), vreinterpret_s32_s8(vld1_s8(p+128)));
            return vreinterpretq_s8_s32(vcombine_s32(halves.val[0],halves.val[1]));
        };
        for (size_t k = 0; k < groups; k += 2) {
            auto x = pair(a+k*128);
            for (int j = 0; j < 16; ++j) {
                auto y = pair(b+k*128+j*8);
                acc[j] = vmmlaq_s32(acc[j], x, y);
            }
        }
        for (size_t y = 0; y < 2 && r+y < g.m; ++y)
            for (size_t j = 0; j < 32 && n+j < g.n; ++j)
                static_cast<int32_t *>(g.out)[(r+y)*g.n+n+j] = acc[j/2][y*2+j%2];
        erase58(acc, sizeof acc);
    }
}
#endif

#ifdef CPU58_HAS_ARM_BF16
__attribute__((target("+bf16")))
static void bfdot(void *ctx, int tid, int w) noexcept {
    const auto &g = *static_cast<Gemm *>(ctx);
    const auto panels = (g.n+31)/32, groups = g.k/2;
    for (size_t i = tid; i < g.m*panels; i += w) {
        auto r = i/panels, n = i%panels*32;
        auto a = static_cast<const uint16_t *>(g.a)+(r/32*groups*32+r%32)*2;
        auto b = static_cast<const uint16_t *>(g.b)+n*groups*2;
        float32x4_t sums[8]{};
        for (size_t first = 0; first < groups; first += 128) {
            float32x4_t acc[8]{};
            for (size_t k = first; k < std::min(first+128,groups); ++k) {
                uint32_t bits;
                std::memcpy(&bits, a+k*64, 4);
                auto x = vreinterpretq_bf16_u32(vdupq_n_u32(bits));
                for (int j = 0; j < 8; ++j)
                    acc[j] = vbfdotq_f32(acc[j], x, vreinterpretq_bf16_u16(vld1q_u16(b+k*64+j*8)));
            }
            for (int j = 0; j < 8; ++j) sums[j] = vaddq_f32(sums[j],acc[j]);
        }
        std::memcpy(static_cast<float *>(g.out)+r*g.n+n,sums,4*std::min<size_t>(32,g.n-n));
        erase58(sums, sizeof sums);
    }
}
#endif

Task arm_dot58([[maybe_unused]] uint64_t mask, [[maybe_unused]] int kind,
               [[maybe_unused]] size_t m) noexcept {
#ifdef CPU58_HAS_DOT
    if (kind == 2 && m == 1 && (mask & C58_DOT)) return sdot;
#endif
#ifdef CPU58_HAS_I8MM
    if (kind == 2 && (mask & C58_I8MM)) return i8mm;
#endif
#ifdef CPU58_HAS_DOT
    if (kind == 2 && (mask & C58_DOT)) return sdot;
#endif
#ifdef CPU58_HAS_ARM_BF16
    if (!kind && (mask & C58_ARM_BF16)) return bfdot;
#endif
    return nullptr;
}
