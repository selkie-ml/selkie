#include "cpu58_core.h"
#ifdef SELKIE_AMX
#include <immintrin.h>

namespace {
// A, B and the destination each occupy a 16 x 64-byte tile. Zero-fill
// partial reduction groups before either product. All other tiles disabled.
struct alignas(64) Palette {
    uint8_t palette = 1, start = 0, reserved[14]{};
    uint16_t cols[16]{64,64,64};
    uint8_t rows[16]{16,16,16};
};
constexpr Palette config{};
static_assert(sizeof(config) == 64 && offsetof(Palette,rows) == 48 &&
              config.rows[2] * config.cols[2] == 1024);

template<bool S8>
void project(const Gemm &g, MicroScratch &s, int tid = 0, int workers = 1) noexcept {
    constexpr unsigned step = S8 ? 4 : 2;
    const auto groups = (g.k+step-1)/step;
    const size_t across = (g.n+15)/16;
    for (size_t tile = tid; tile < ((g.m+15)/16)*across; tile += workers) {
        const size_t r = tile/across*16, n = tile%across*16;
        const size_t rows = std::min<size_t>(16,g.m-r);
        const size_t cols = std::min<size_t>(16,g.n-n);
        _tile_zero(0);
        for (size_t base = 0; base < groups; base += 16) {
            const auto count = std::min<size_t>(16,groups-base);
            auto b = static_cast<const uint8_t *>(g.b)+((n/32*groups+base)*32+n%32)*4;
            auto a = static_cast<const uint8_t *>(g.a)+(r/32*groups+base)*128+r%32*4;
            if (rows < 16 || count < 16 || g.k%step) std::memset(s.rows,0,sizeof s.rows);
            for (size_t j = 0; j < count; ++j) {
                const size_t bytes = std::min<size_t>(step,g.k-(base+j)*step)*(4/step);
                for (size_t i = 0; i < rows; ++i)
                    std::memcpy(s.rows+i*64+j*4,a+j*128+i*4,bytes);
            }
            _tile_loadd(1,s.rows,64);
            if (count == 16 && cols == 16 && (base+count < groups || !(g.k%step))) {
                _tile_loadd(2,b,128);
            } else {
                std::memset(s.weights,0,sizeof s.weights);
                for (size_t j = 0; j < count; ++j) {
                    size_t bytes = std::min<size_t>(step,g.k-(base+j)*step)*(4/step);
                    for (size_t i = 0; i < cols; ++i)
                        std::memcpy(s.weights+j*64+i*4,b+j*128+i*4,bytes);
                }
                _tile_loadd(2,s.weights,64);
            }
            if constexpr (S8) _tile_dpbssd(0,1,2);
            else _tile_dpbf16ps(0,1,2);
        }
        _tile_stored(0,s.tail,64);
        for (size_t i = 0; i < rows; ++i)
            std::memcpy(static_cast<uint8_t *>(g.out)+((r+i)*g.n+n)*4,s.tail+i*16,cols*4);
    }
}

// exp(-x) by range reduction and an eighth-order polynomial on +/- ln(2)/2.
__m512 silu(__m512 x) {
    const auto lo = _mm512_set1_ps(-87), hi = _mm512_set1_ps(87);
    auto t = _mm512_maskz_max_ps(0xffff,lo,_mm512_maskz_min_ps(0xffff,hi,_mm512_sub_ps(_mm512_setzero_ps(),x)));
    auto n = _mm512_maskz_roundscale_ps(0xffff,_mm512_mul_ps(t,_mm512_set1_ps(1.44269504f)),0);
    auto r = _mm512_fnmadd_ps(n,_mm512_set1_ps(.69314718f),t);
    auto y = _mm512_set1_ps(1.f/40320);
    for (float c : {1.f/5040,1.f/720,1.f/120,1.f/24,1.f/6,.5f,1.f,1.f})
        y = _mm512_fmadd_ps(y,r,_mm512_set1_ps(c));
    auto out = _mm512_div_ps(x,_mm512_add_ps(_mm512_set1_ps(1),_mm512_maskz_scalef_ps(0xffff,y,n)));
    return _mm512_mask_blend_ps(_mm512_cmp_ps_mask(x,_mm512_set1_ps(-87),_CMP_LE_OQ),
                               out,_mm512_set1_ps(-0.f));
}

template<bool S8>
void fused(Micro58 &job) {
    auto &s = *job.scratch;
    Gemm g = job.g;
    if (job.up) {
        g.n = 32;
        g.out = s.down;
        project<S8>(g,s);
        for (size_t i = 0; i < g.m; ++i) {
            for (size_t j = 0; j < 32; j += 16) {
                auto p = s.down+i*32+j;
                auto value = _mm512_load_si512(p);
                auto y = silu(S8 ? _mm512_maskz_cvtepi32_ps(0xffff,value) : _mm512_castsi512_ps(value));
                if constexpr (S8) {
                    auto rounded = _mm512_maskz_cvt_roundps_epi32(0xffff,y,_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
                    _mm512_store_si512(p,_mm512_maskz_min_epi32(0xffff,rounded,_mm512_set1_epi32(127)));
                } else {
                    auto bits = _mm512_castps_si512(y);
                    auto even = _mm512_and_si512(_mm512_maskz_srli_epi32(0xffff,bits,16),_mm512_set1_epi32(1));
                    auto add = _mm512_add_epi32(even,_mm512_set1_epi32(0x7fff));
                    _mm512_store_si512(p,_mm512_maskz_srli_epi32(0xffff,_mm512_add_epi32(bits,add),16));
                }
            }
            for (size_t j = 0; j < 32; ++j) {
                if constexpr (S8) reinterpret_cast<int8_t *>(s.mid)[j/4*128+i*4+j%4] = int8_t(s.down[i*32+j]);
                else s.mid[j/2*64+i*2+j%2] = uint16_t(s.down[i*32+j]);
            }
        }
        g = {job.g.kind,s.mid,job.up,job.g.out,g.m,job.g.n,32};
    }
    project<S8>(g,s);
    if (job.ids) top8_58(static_cast<float *>(g.out),job.ids,g.m);
}
}

void c58_amx(Micro58 &job) noexcept {
    _tile_loadconfig(&config);
    if (job.g.kind == 2) fused<true>(job);
    else fused<false>(job);
    _tile_release();
    // The caller verifies and erases the complete private MicroScratch.
}
void c58_amx_gemm(void *ctx, int tid, int workers) noexcept {
    const auto &g = *static_cast<const Gemm *>(ctx);
    alignas(64) MicroScratch s{};
    _tile_loadconfig(&config);
    if (g.kind == 2) project<true>(g,s,tid,workers);
    else project<false>(g,s,tid,workers);
    _tile_release();
    erase58(&s,sizeof s);
}

// The scheduler supplies one expert and disjoint route/column rectangles.
void c58_amx_moe_chunk(Moe &m, const size_t *routes, size_t first, size_t last,
                       size_t begin, size_t end) noexcept {
    alignas(64) MicroScratch s{};
    const size_t expert = m.expert(routes[first]);
    const auto *weights = static_cast<const int8_t *>(m.codes)+expert*m.n*m.k;
    const auto *scales = static_cast<const float *>(m.scales)+expert*m.n;
    _tile_loadconfig(&config);
    for (size_t r = first; r < last; r += 16) {
        const size_t rows = std::min<size_t>(16,last-r);
        for (size_t n = begin; n < end; n += 16) {
            const size_t cols = std::min<size_t>(16,end-n);
            _tile_zero(0);
            for (size_t base = 0; base < m.k; base += 64) {
                const auto count = std::min<size_t>(64,m.k-base);
                if (count < 64 || rows < 16) std::memset(s.rows,0,sizeof s.rows);
                if (count < 64 || cols < 16) std::memset(s.weights,0,sizeof s.weights);
                for (size_t i = 0; i < rows; ++i) {
                    const auto row = routes[r+i]/m.top;
                    std::memcpy(s.rows+i*64,static_cast<const int8_t *>(m.x)+row*m.k+base,count);
                }
                for (size_t j = 0; j < cols; ++j) {
                    const auto *src = weights+(n+j)*m.k+base;
                    for (size_t k = 0; k < count; k += 4)
                        std::memcpy(s.weights+k*16+j*4,src+k,std::min<size_t>(4,count-k));
                }
                _tile_loadd(1,s.rows,64);
                _tile_loadd(2,s.weights,64);
                _tile_dpbssd(0,1,2);
            }
            _tile_stored(0,s.tail,64);
            for (size_t i = 0; i < rows; ++i) {
                const size_t route = routes[r+i];
                for (size_t j = 0; j < cols; ++j)
                    m.out[route*m.n+n+j] = float(std::bit_cast<int32_t>(s.tail[i*16+j])) *
                                           (m.sx[route/m.top]*scales[n+j]);
            }
        }
    }
    _tile_release();
    erase58(&s,sizeof s);
}
void c58_amx_release(void *, int, int) noexcept { _tile_release(); }
#endif
