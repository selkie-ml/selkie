// Isolated +nosve+sme2 translation unit. The pool retains its normal ABI.
#include "hot_pool.h"
#include <arm_sme.h>
#include <cstddef>
#include <cstdint>

int sme_svl() noexcept {
    return static_cast<int>(svcntsb());  // RDSVL is legal outside streaming mode.
}

__arm_locally_streaming __arm_new("za")
void sme_zero(void*, int, int) noexcept {
    svzero_za();
}

namespace {
// Both panels are [tile][K group][32][step]. Each vector holds one
// 16-row half-panel, including pairs for BF16 and quartets for INT8.
template<class T>
inline auto load_half(const T* src, svbool_t pg) __arm_streaming __arm_preserves("za") {
    if constexpr (std::is_same_v<T, float16_t>) return svld1_f16(pg, src);
    else if constexpr (sizeof(T) == 2) return svreinterpret_bf16(svld1_u16(pg, src));
    else if constexpr (sizeof(T) == 4) return svld1_f32(pg, src);
    else return svld1_s8(pg, src);
}

template<class T>
inline void product(const T* a, const T* b, svbool_t pg) __arm_streaming __arm_inout("za") {
    constexpr int half = 64 / sizeof(T);
    auto a0 = load_half(a, pg);
    auto a1 = load_half(a + half, pg);
    auto b0 = load_half(b, pg);
    auto b1 = load_half(b + half, pg);
    if constexpr (std::is_same_v<T, float16_t>) {
        svmopa_za32_f16_m(0, pg, pg, a0, b0);
        svmopa_za32_f16_m(1, pg, pg, a0, b1);
        svmopa_za32_f16_m(2, pg, pg, a1, b0);
        svmopa_za32_f16_m(3, pg, pg, a1, b1);
    } else if constexpr (sizeof(T) == 2) {
        svmopa_za32_bf16_m(0, pg, pg, a0, b0);
        svmopa_za32_bf16_m(1, pg, pg, a0, b1);
        svmopa_za32_bf16_m(2, pg, pg, a1, b0);
        svmopa_za32_bf16_m(3, pg, pg, a1, b1);
    } else if constexpr (sizeof(T) == 4) {
        svmopa_za32_f32_m(0, pg, pg, a0, b0);
        svmopa_za32_f32_m(1, pg, pg, a0, b1);
        svmopa_za32_f32_m(2, pg, pg, a1, b0);
        svmopa_za32_f32_m(3, pg, pg, a1, b1);
    } else {
        svmopa_za32_s8_m(0, pg, pg, a0, b0);
        svmopa_za32_s8_m(1, pg, pg, a0, b1);
        svmopa_za32_s8_m(2, pg, pg, a1, b0);
        svmopa_za32_s8_m(3, pg, pg, a1, b1);
    }
}

template<int Tile>
inline void drain(unsigned char* out, size_t stride, size_t rows, size_t cols,
                  bool add) __arm_streaming __arm_in("za") {
    constexpr size_t y = Tile / 2 * 16, x = Tile % 2 * 16;
    if (cols <= x || rows <= y) return;
    auto pg = svwhilelt_b32_u64(x, cols);
    for (uint32_t i = 0; i < 16 && y+i < rows; ++i) {
        auto dst = out + 4 * ((y+i)*stride + x);
        if (add) {
            auto row = reinterpret_cast<float*>(dst);
            auto value = svread_hor_za32_f32_m(svdup_f32(0), pg, Tile, i);
            svst1_f32(pg, row, svadd_f32_x(pg, svld1_f32(pg, row), value));
        } else {
            svst1_hor_za32(Tile, i, pg, dst);
        }
    }
}

template<class T>
inline void tile32(const Gemm& g, size_t m, size_t n) __arm_streaming __arm_inout("za") {
    constexpr size_t step = 4 / sizeof(T);
    const size_t groups = (g.k + step - 1) / step;
    auto a = static_cast<const T*>(g.a) + m*groups*step;
    auto b = static_cast<const T*>(g.b) + n*groups*step;
    auto out = static_cast<unsigned char*>(g.out) + 4 * (m*g.n + n);
    // Combine floating partials in K order as in blocked_matmul. Validated
    // INT8 can stay in ZA throughout, since no accumulator can overflow.
    const size_t block = step == 4 || g.full_k ? groups : 256 / step;
    size_t begin = 0;
    do {
        svzero_za();
        const size_t end = groups - begin < block ? groups : begin + block;
        const size_t full = end == groups ? g.k / step : end;
        for (size_t k = begin; k < full; ++k)
            product(a + k*32*step, b + k*32*step, svptrue_b8());
        if (step > 1 && full != end) {
            // Ignore unused members of the last pair or quartet even when
            // padding in the supplied panel is nonzero.
            auto lane = svand_n_u8_x(svptrue_b8(), svindex_u8(0, 1), 3);
            auto pg = svcmplt_n_u8(svptrue_b8(), lane, (g.k % step)*sizeof(T));
            product(a + full*32*step, b + full*32*step, pg);
        }
        drain<0>(out, g.n, g.m-m, g.n-n, begin != 0);
        drain<1>(out, g.n, g.m-m, g.n-n, begin != 0);
        drain<2>(out, g.n, g.m-m, g.n-n, begin != 0);
        drain<3>(out, g.n, g.m-m, g.n-n, begin != 0);
        begin = end;
    } while (begin < groups);
}

// Explicit low-precision accumulation. A ZA16 tile already covers 32x32.
// Widen once at the output boundary, without a scratch panel.
template<bool BFloat>
inline void tile16(const Gemm& g, size_t m, size_t n) __arm_streaming __arm_inout("za") {
    auto a = static_cast<const uint16_t*>(g.a) + m*g.k;
    auto b = static_cast<const uint16_t*>(g.b) + n*g.k;
    auto rows = svwhilelt_b16_u64(m, g.m);
    auto cols = svwhilelt_b16_u64(n, g.n);
    svzero_za();
    for (size_t k = 0; k < g.k; ++k) {
        auto x = svld1_u16(rows, a + k*32);
        auto y = svld1_u16(cols, b + k*32);
        if constexpr (BFloat) {
            svmopa_za16_bf16_m(0, rows, cols, svreinterpret_bf16(x), svreinterpret_bf16(y));
        } else {
            svmopa_za16_f16_m(0, rows, cols, svreinterpret_f16(x), svreinterpret_f16(y));
        }
    }
    auto lo = svwhilelt_b32_u64(n, g.n);
    auto hi = svwhilelt_b32_u64(n + 16, g.n);
    for (uint32_t i = 0; i < 32 && m+i < g.m; ++i) {
        auto dst = static_cast<float*>(g.out) + (m+i)*g.n + n;
        auto bits = svread_hor_za16_u16_m(svdup_u16(0), cols, 0, i);
        if constexpr (BFloat) {
            svst1_f32(lo, dst, svreinterpret_f32(svlsl_n_u32_x(lo, svunpklo_u32(bits), 16)));
            if (n+16 < g.n)
                svst1_f32(hi, dst+16, svreinterpret_f32(svlsl_n_u32_x(hi, svunpkhi_u32(bits), 16)));
        } else {
            auto row = svreinterpret_f16(bits);
            svst1_f32(lo, dst, svcvt_f32_f16_x(lo, svzip1_f16(row, row)));
            if (n+16 < g.n)
                svst1_f32(hi, dst+16, svcvt_f32_f16_x(hi, svzip2_f16(row, row)));
        }
    }
}
}  // namespace

__arm_locally_streaming __arm_new("za")
void sme_gemm(void* ctx, int tid, int workers) noexcept {
    const auto& g = *static_cast<const Gemm*>(ctx);
    const size_t across = (g.n + 31) / 32;
    const size_t count = ((g.m + 31) / 32) * across;
    for (size_t i = tid; i < count; i += workers) {
        const size_t m = i / across * 32, n = i % across * 32;
        switch (g.kind) {
            case 0: tile32<uint16_t>(g, m, n); break;
            case 1: tile32<float>(g, m, n); break;
            case 2: tile32<int8_t>(g, m, n); break;
            case 3: tile16<true>(g, m, n); break;
            case 4: tile16<false>(g, m, n); break;
            case 5: tile32<float16_t>(g, m, n); break;
        }
    }
    svzero_za();
}
