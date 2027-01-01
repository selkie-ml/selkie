// Isolated ARM64 +dotprod translation unit. These kernels never enter streaming mode.
#include "hot_pool.h"

#include <arm_neon.h>
#include <array>
#include <bit>
#include <cmath>

extern const std::array<float, 256> e4m3_table;
float rms_sum_squares(const float*, size_t) noexcept;
void vector_suffix(const Vector&, size_t, size_t, float) noexcept;

float parameter58(const void *, size_t, char) noexcept;
namespace {
float parameter(const void* p, size_t i, char format) {
    return parameter58(p, i, format);
}

// Two little-endian words encode 16 adjacent input channels, low nibble first.
// NVFP4's doubled levels fit in signed bytes. Undo the doubling on conversion.
template<bool NV>
int8x16_t decode(const uint8_t* p) {
    uint8x8_t bytes = vld1_u8(p);
    uint8x8x2_t halves = vzip_u8(vand_u8(bytes, vdup_n_u8(15)), vshr_n_u8(bytes, 4));
    uint8x16_t q = vcombine_u8(halves.val[0], halves.val[1]);
    if constexpr (NV) {
        const int8x16_t levels = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        return vqtbl1q_s8(levels, q);
    }
    return vreinterpretq_s8_u8(q);
}

// Decode weights in parallel, but carry one ordered FP32 FMA chain per
// output across all groups in the tile, as in numpy_ref.blocked_matmul.
template<bool NV>
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
float q4_dot16(int8x16_t q, const float32x4x4_t& x, float scale, float bias, float acc) {
#ifdef __clang__
#pragma clang fp contract(off)
#endif
    const int16x8_t lo = vmovl_s8(vget_low_s8(q)), hi = vmovl_high_s8(q);
    const int32x4_t codes[] = {vmovl_s16(vget_low_s16(lo)), vmovl_high_s16(lo),
                                vmovl_s16(vget_low_s16(hi)), vmovl_high_s16(hi)};
#ifdef __clang__
#pragma clang loop unroll(full)
#endif
    for (int j = 0; j < 4; ++j) {
        auto level = NV ? vcvtq_n_f32_s32(codes[j], 1) : vcvtq_f32_s32(codes[j]);
        auto weight = vmulq_n_f32(level, scale);
        if constexpr (!NV) weight = vaddq_f32(weight, vdupq_n_f32(bias));
        for (int lane = 0; lane < 4; ++lane)
            acc = std::fma(x.val[j][lane], weight[lane], acc);
    }
    return acc;
}

// Share input loads across four expert output rows.
template<int Rows, bool NV>
void packed4(const Moe& m, size_t row, size_t expert, size_t n, float* out) {
    constexpr size_t group = NV ? 16 : 64;
    const size_t w = expert * m.n + n;
    const auto* x = static_cast<const float*>(m.x) + row * m.k;
    const auto* codes = static_cast<const uint8_t*>(m.codes) + w * (m.k / 2);
    const float gain = NV && m.extra ? static_cast<const float*>(m.extra)[expert] : 1.f;
    float total[Rows]{}, acc[Rows]{};
    for (size_t i = 0; i < m.k; i += 16) {
        auto inputs = vld1q_f32_x4(x + i);
#ifdef __clang__
#pragma clang loop unroll(full)
#endif
        for (int r = 0; r < Rows; ++r) {
            const size_t z = ((w + r) * m.k + i) / group;
            auto q = decode<NV>(codes + (r * m.k + i) / 2);
            if constexpr (NV) {
                auto code = static_cast<const uint8_t*>(m.scales)[z];
                const float scale = e4m3_table[code] * (gain / 2688.f);
                acc[r] = q4_dot16<true>(q, inputs, scale, 0.f, acc[r]);
            } else {
                const float scale = parameter(m.scales, z, m.scale_format);
                const float bias = m.extra ? parameter(m.extra, z, m.bias_format) : 0.f;
                acc[r] = q4_dot16<false>(q, inputs, scale, bias, acc[r]);
            }
            if ((i + 16) % 256 == 0 || i + 16 == m.k) {
                total[r] += acc[r];
                acc[r] = 0;
            }
        }
    }
    for (int r = 0; r < Rows; ++r) out[r] = total[r];
    for (volatile float& s : total) s = 0;
    for (volatile float& s : acc) s = 0;
}

template<int Rows>
void int8_dot(const Moe& m, size_t row, size_t expert, size_t n, float* out) {
    const size_t w = expert * m.n + n;
    const auto* x = static_cast<const int8_t*>(m.x) + row * m.k;
    const auto* codes = static_cast<const int8_t*>(m.codes) + w * m.k;
    const auto* scales = static_cast<const float*>(m.scales) + w;
    int32x4_t dots[Rows]{};
    size_t k = 0;
    for (; k + 16 <= m.k; k += 16) {
        auto a = vld1q_s8(x + k);
#ifdef __clang__
#pragma clang loop unroll(full)
#endif
        for (int r = 0; r < Rows; ++r)
            dots[r] = vdotq_s32(dots[r], a, vld1q_s8(codes + r * m.k + k));
    }
    for (int r = 0; r < Rows; ++r) {
        int32_t s = vaddvq_s32(dots[r]);
        for (size_t j = k; j < m.k; ++j) s += x[j] * codes[r * m.k + j];
        out[r] = float(s) * (m.sx[row] * scales[r]);
    }
}

template<int Rows>
void project(Moe& m, size_t route, size_t n) {
    size_t row = route / m.top, expert = m.expert(route);
    float* out = m.out + route * m.n + n;
    if (m.kind == 0) packed4<Rows, false>(m, row, expert, n, out);
    else if (m.kind == 1) packed4<Rows, true>(m, row, expert, n, out);
    else int8_dot<Rows>(m, row, expert, n, out);
}
} // namespace

void neon_moe(void* ctx, int tid, int workers) noexcept {
    auto& m = *static_cast<Moe*>(ctx);
    if (!m.has_routes()) return;
    size_t blocks = (m.n + 3) / 4;
    for (size_t i = tid; i < m.m * m.top * blocks; i += workers) {
        size_t route = i / blocks, n = i % blocks * 4;
        if (n + 4 <= m.n) project<4>(m, route, n);
        else for (; n < m.n; ++n) project<1>(m, route, n);
    }
}

namespace {
float32x4_t bf16(float32x4_t a) {
    auto u = vreinterpretq_u32_f32(a);
    auto even = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1));
    auto rounded = vaddq_u32(u, vaddq_u32(even, vdupq_n_u32(0x7fff)));
    rounded = vandq_u32(rounded, vdupq_n_u32(0xffff0000));
    return vreinterpretq_f32_u32(vbslq_u32(vceqq_f32(a, a), rounded, vdupq_n_u32(0x7fc00000)));
}

template<class F>
float32x4_t lanes(float32x4_t a, F f) {
    return float32x4_t{f(a[0]), f(a[1]), f(a[2]), f(a[3])};
}

float32x4_t sigmoid(float32x4_t x) {
    // Use the log-domain reference on both sides of zero, including +/-inf.
    return lanes(x, [](float a) {
        return std::exp(std::min(a, 0.f) - std::log1p(std::exp(-std::abs(a))));
    });
}

float32x4_t cap(float32x4_t x, float limit) {
    if (!limit) return x;
    auto t = lanes(vdivq_f32(x, vdupq_n_f32(limit)), [](float a) { return std::tanh(a); });
    return vmulq_n_f32(t, limit);
}
} // namespace

void neon_vector(void* ctx, int tid, int workers) noexcept {
    const auto& v = *static_cast<const Vector*>(ctx);
    const size_t d = v.kind == 0 ? v.group : v.width;
    if (!d) return;
    for (size_t i = tid; i < v.rows * v.width / d; i += workers) {
        size_t base = i * d, j = 0;
        const float* x = v.x + base;
        float* y = v.out + base;
        float rms = 1;
        if (v.kind == 0) {
            rms = std::sqrt(rms_sum_squares(x, d) / d + v.p);
            const float* w = v.weight_size ? v.weight + base % v.weight_size : nullptr;
            for (; j + 4 <= d; j += 4) {
                auto z = vdivq_f32(vld1q_f32(x + j), vdupq_n_f32(rms));
                if (v.bf) z = bf16(z);
                if (w) {
                    z = vmulq_f32(z, vaddq_f32(vld1q_f32(w + j), vdupq_n_f32(v.q)));
                    if (v.bf) z = bf16(z);
                }
                if (v.aux) {
                    z = vmulq_f32(z, sigmoid(vld1q_f32(v.aux + base + j)));
                    if (v.bf) z = bf16(z);
                }
                vst1q_f32(y + j, z);
            }
        } else if (v.kind == 1) {
            size_t h = v.group / 2;
            for (; j + 4 <= h; j += 4) {
                auto p = vmulq_n_f32(vld1q_f32(v.weight + j), v.aux[i]);
                auto c = lanes(p, [](float a) { return std::cos(a); });
                auto s = lanes(p, [](float a) { return std::sin(a); });
                auto a = vld1q_f32(x + j), b = vld1q_f32(x + h + j);
                vst1q_f32(y + j, vsubq_f32(vmulq_f32(a, c), vmulq_f32(b, s)));
                vst1q_f32(y + h + j, vaddq_f32(vmulq_f32(b, c), vmulq_f32(a, s)));
            }
        } else {
            for (; j + 4 <= d; j += 4) {
                auto g = vld1q_f32(x + j), u = vld1q_f32(v.weight + base + j);
                auto finite = vandq_u32(vcltq_f32(vabsq_f32(g), vdupq_n_f32(INFINITY)),
                                        vcltq_f32(vabsq_f32(u), vdupq_n_f32(INFINITY)));
                auto z = vmulq_f32(vmulq_f32(cap(g, v.p), sigmoid(g)), cap(u, v.q));
                vst1q_f32(y + j, vbslq_f32(finite, z, vdupq_n_f32(NAN)));
            }
        }
        vector_suffix(v, base, j, rms);
    }
}

void neon_range58(Moe &m, size_t route, size_t n, size_t end) noexcept {
    for (; n + 4 <= end; n += 4) project<4>(m, route, n);
    for (; n < end; ++n) project<1>(m, route, n);
}
