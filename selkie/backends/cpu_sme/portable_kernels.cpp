// Portable kernels consume the same packed panels as the hardware backend.
#include "hot_pool.h"

#include <array>
#include <bit>
#include <cmath>
#include <type_traits>

// Only codec constants are shared between calls and between implementations.
extern constexpr std::array<float, 256> e4m3_table = [] {
    std::array<float, 256> table{};
    for (unsigned i = 0; i < table.size(); ++i) {
        unsigned m = i & 127;
        uint32_t bits = m == 127 ? 0x7fc00000u : (m + 960u) << 20;
        if (m < 8) bits = std::bit_cast<uint32_t>(m / 512.f);
        table[i] = std::bit_cast<float>(bits | ((i & 128u) << 24));
    }
    return table;
}();

namespace {
float bf16(float x) {
    uint32_t u = std::bit_cast<uint32_t>(x);
    if (std::isnan(x)) return std::bit_cast<float>(0x7fc00000u);
    return std::bit_cast<float>((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
}

float half_value(uint16_t u) {
// Windows SDK installations need not ship the compiler-rt half converters.
#if defined(__FLT16_MANT_DIG__) && !defined(_WIN32)
    return static_cast<float>(std::bit_cast<_Float16>(u));
#else
    const unsigned e = (u >> 10) & 31, m = u & 1023;
    float f = e ? std::bit_cast<float>(((e == 31 ? 255u : e + 112) << 23) | (m << 13))
                : m * 0x1p-24f;
    return u & 0x8000 ? -f : f;
#endif
}

float round_half(float x) {
#if defined(__FLT16_MANT_DIG__) && !defined(_WIN32)
    return static_cast<float>(static_cast<_Float16>(x));
#else
    if (!std::isfinite(x)) return x;
    if (std::abs(x) < 0x1p-14f) return std::nearbyint(x * 0x1p24f) * 0x1p-24f;
    if (std::abs(x) >= 65520.f) return std::copysign(INFINITY, x);
    uint32_t u = std::bit_cast<uint32_t>(x);
    return std::bit_cast<float>((u + 4095u + ((u >> 13) & 1u)) & 0xffffe000u);
#endif
}

template<int Kind>
auto operand(const void* base, size_t i) {
    if constexpr (Kind == 2) return static_cast<const int8_t*>(base)[i];
    else if constexpr (Kind == 1) return static_cast<const float*>(base)[i];
    else {
        uint16_t bits = static_cast<const uint16_t*>(base)[i];
        if constexpr (Kind == 4 || Kind == 5) return half_value(bits);
        return std::bit_cast<float>(uint32_t(bits) << 16);
    }
}

template<int Kind>
void matmul(const Gemm& g, int tid, int workers) {
    using Sum = std::conditional_t<Kind == 2, int32_t, float>;
    constexpr size_t step = Kind == 0 || Kind == 5 ? 2 : Kind == 2 ? 4 : 1;
    const size_t stride = ((g.k + step - 1) / step) * 32 * step;
    const size_t panels = (g.n + 31) / 32;
    const size_t tile = Kind == 3 || Kind == 4 || g.full_k ? g.k : 256;
    for (size_t t = tid; t < g.m * panels; t += workers) {
        size_t row = t / panels, col = t % panels * 32;
        const size_t a = row / 32 * stride + row % 32 * step;
        const size_t b = col / 32 * stride;
        Sum* out = static_cast<Sum*>(g.out) + row * g.n + col;
        const size_t count = std::min<size_t>(32, g.n - col);
        std::fill_n(out, count, Sum{});
        for (size_t first = 0; first < g.k; first += tile) {
            Sum acc[32]{};
            for (size_t k = first; k < std::min(first + tile, g.k); ++k) {
                size_t offset = k / step * 32 * step + k % step;
                auto x = operand<Kind>(g.a, a + offset);
                for (size_t j = 0; j < count; ++j) {
                    auto y = operand<Kind>(g.b, b + offset + j * step);
                    if constexpr (Kind == 2) acc[j] += x * y;
                    else {
                        float s = std::fma(x, y, acc[j]);
                        if constexpr (Kind == 3) s = bf16(s);
                        if constexpr (Kind == 4) s = round_half(s);
                        acc[j] = s;
                    }
                }
            }
            for (size_t j = 0; j < count; ++j) out[j] += acc[j];
            for (volatile Sum& x : acc) x = 0;
        }
    }
}

float parameter(const void* p, size_t i, char format) {
    if (format == 'H')
        return std::bit_cast<float>(uint32_t(static_cast<const uint16_t*>(p)[i]) << 16);
    const bool half = format == 'e';
    return half ? half_value(static_cast<const uint16_t*>(p)[i]) : static_cast<const float*>(p)[i];
}

// unpack_q4_g64 rounds the product to FP32 before adding the bias.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
float project(const Moe& m, size_t row, size_t expert, size_t n) {
#ifdef __clang__
#pragma clang fp contract(off)
#endif
    const size_t w = expert * m.n + n;
    if (m.kind == 2) {
        const auto* x = static_cast<const int8_t*>(m.x) + row * m.k;
        const auto* code = static_cast<const int8_t*>(m.codes) + w * m.k;
        int32_t sum = 0;
        for (size_t i = 0; i < m.k; ++i) sum += x[i] * code[i];
        return float(sum) * (m.sx[row] * static_cast<const float*>(m.scales)[w]);
    }
    constexpr float fp4[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
    const auto* x = static_cast<const float*>(m.x) + row * m.k;
    const auto* words = static_cast<const uint32_t*>(m.codes) + w * (m.k / 8);
    const size_t group = m.kind == 0 ? 64 : 16;
    const float gain = m.kind == 1 && m.extra ? static_cast<const float*>(m.extra)[expert] : 1.f;
    // Match blocked_matmul: ordered FP32 FMAs within each 256-channel tile.
    float total = 0, acc = 0;
    for (size_t i = 0; i < m.k; i += group) {
        const size_t z = (w * m.k + i) / group;
        if (m.kind == 0) {
            const float scale = parameter(m.scales, z, m.scale_format);
            const float bias = m.extra ? parameter(m.extra, z, m.bias_format) : 0.f;
            for (size_t j = i; j < i + group; ++j) {
                unsigned q = (words[j / 8] >> (4 * (j % 8))) & 15;
                const float weight = float(q) * scale + bias;
                acc = std::fma(x[j], weight, acc);
            }
        } else {
            const float scale = e4m3_table[static_cast<const uint8_t*>(m.scales)[z]] * (gain / 2688.f);
            for (size_t j = i; j < i + group; ++j) {
                unsigned q = (words[j / 8] >> (4 * (j % 8))) & 15;
                const float weight = fp4[q] * scale;
                acc = std::fma(x[j], weight, acc);
            }
        }
        if ((i + group) % 256 == 0 || i + group == m.k) {
            total += acc;
            acc = 0;
        }
    }
    return total;
}

float sigmoid(float x) {
    return std::exp(std::min(x, 0.f) - std::log1p(std::exp(-std::abs(x))));
}

float cap(float x, float limit) {
    return limit ? limit * std::tanh(x / limit) : x;
}
} // namespace

void portable_gemm(void* ctx, int tid, int workers) noexcept {
    const auto& g = *static_cast<const Gemm*>(ctx);
    switch (g.kind) {
        case 0: return matmul<0>(g, tid, workers);
        case 1: return matmul<1>(g, tid, workers);
        case 2: return matmul<2>(g, tid, workers);
        case 3: return matmul<3>(g, tid, workers);
        case 4: return matmul<4>(g, tid, workers);
        case 5: return matmul<5>(g, tid, workers);
    }
}

void portable_moe(void* ctx, int tid, int workers) noexcept {
    auto& m = *static_cast<Moe*>(ctx);
    if (!m.has_routes()) return;
    for (size_t i = tid; i < m.m * m.top * m.n; i += workers) {
        size_t route = i / m.n;
        m.out[i] = project(m, route / m.top, m.expert(route), i % m.n);
    }
}

// Small changes to the RMS can cross a BF16 rounding boundary. Match NumPy's
// pairwise eight-lane reduction in both vector implementations.
float rms_sum_squares(const float* x, size_t n) noexcept {
#ifdef __clang__
#pragma clang fp contract(off)
#endif
    if (n > 128) {
        size_t h = (n / 2) & ~size_t(7);
        return rms_sum_squares(x, h) + rms_sum_squares(x + h, n - h);
    }
    size_t i = 0;
    float sum = 0;
    if (n >= 8) {
        float s[8]{};
        for (; i + 8 <= n; i += 8) {
            for (size_t j = 0; j < 8; ++j) s[j] += x[i+j] * x[i+j];
        }
        sum = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
        for (volatile float& v : s) v = 0;
    }
    for (; i < n; ++i) sum += x[i] * x[i];
    return sum;
}

// Complete a scalar suffix of a normalization group, rotary half, or SwiGLU row.
void vector_suffix(const Vector& v, size_t base, size_t j, float rms) noexcept {
    const float* x = v.x + base;
    float* y = v.out + base;
    if (v.kind == 0) {
        for (; j < v.group; ++j) {
            float z = x[j] / rms;
            if (v.bf) z = bf16(z);
            if (v.weight_size) z *= v.weight[(base + j) % v.weight_size] + v.q;
            if (v.bf) z = bf16(z);
            if (v.aux) z *= sigmoid(v.aux[base + j]);
            y[j] = v.bf ? bf16(z) : z;
        }
    } else if (v.kind == 1) {
        size_t h = v.group / 2;
        for (; j < h; ++j) {
            float phase = v.aux[base / v.width] * v.weight[j];
            float c = std::cos(phase), s = std::sin(phase);
            y[j] = x[j] * c - x[j+h] * s;
            y[j+h] = x[j+h] * c + x[j] * s;
        }
        std::copy(x + v.group, x + v.width, y + v.group);
    } else {
        for (; j < v.width; ++j) {
            float g = x[j], u = v.weight[base + j];
            y[j] = std::isfinite(g) && std::isfinite(u)
                ? cap(g, v.p) * sigmoid(g) * cap(u, v.q) : NAN;
        }
    }
}

void portable_vector(void* ctx, int tid, int workers) noexcept {
    const auto& v = *static_cast<const Vector*>(ctx);
    size_t d = v.kind == 0 ? v.group : v.width;
    if (!d) return;
    for (size_t i = tid; i < v.rows * v.width / d; i += workers) {
        size_t base = i * d;
        float rms = v.kind == 0 ? std::sqrt(rms_sum_squares(v.x + base, d) / d + v.p) : 1;
        vector_suffix(v, base, 0, rms);
    }
}

float parameter58(const void *p, size_t i, char format) noexcept {
    return parameter(p, i, format);
}
void portable_range58(Moe &m, size_t route, size_t begin, size_t end) noexcept {
    const auto expert = m.expert(route);
    for (size_t n = begin; n < end; ++n)
        m.out[route*m.n+n] = project(m, route/m.top, expert, n);
}
