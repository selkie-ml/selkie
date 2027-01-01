// This object has one streaming entry. In particular, router selection is
// a caller-side operation in the baseline TU, after streaming mode ends.
#include "cpu58_core.h"
#include <arm_sme.h>

namespace {
#define INLINE58 __attribute__((always_inline)) inline

// Keep constants in integer or scalable registers, including the polynomial
// coefficients. Reduce exp(-x) to +/-log(2)/2 before Horner evaluation.
#define F58(x) svreinterpret_f32(svdup_u32(std::bit_cast<uint32_t>(float(x))))
INLINE58 svfloat32_t silu(svfloat32_t x) __arm_streaming __arm_preserves("za") {
    auto pg = svptrue_b32();
    auto t = svmax_f32_x(pg,F58(-80),svmin_f32_x(pg,F58(80),svneg_f32_x(pg,x)));
    auto n = svrintn_f32_x(pg,svmul_f32_x(pg,t,F58(1.44269504f)));
    auto r = svmls_f32_x(pg,t,n,F58(.69314718f));
    auto y = F58(1.f/40320);
    y = svmla_f32_x(pg,F58(1.f/5040),y,r);
    y = svmla_f32_x(pg,F58(1.f/720),y,r);
    y = svmla_f32_x(pg,F58(1.f/120),y,r);
    y = svmla_f32_x(pg,F58(1.f/24),y,r);
    y = svmla_f32_x(pg,F58(1.f/6),y,r);
    y = svmla_f32_x(pg,F58(.5f),y,r);
    y = svmla_f32_x(pg,F58(1),y,r);
    y = svmla_f32_x(pg,F58(1),y,r);
    auto power = svlsl_n_u32_x(pg,svreinterpret_u32(svadd_n_s32_x(pg,svcvt_s32_f32_x(pg,n),127)),23);
    auto out = svdiv_f32_x(pg,x,svmla_f32_x(pg,F58(1),y,svreinterpret_f32(power)));
    // When x <= -80, exp(-x) overflows/saturates and true silu(x) underflows to -0.0f.
    return svsel_f32(svcmple_f32(pg,x,F58(-80)),F58(-0.f),out);
}

template<int Tile, bool S8>
INLINE58 svuint32_t activation(unsigned col) __arm_streaming __arm_in("za") {
    auto pg = svptrue_b32();
    auto value = svread_ver_za32_f32_m(F58(0),pg,Tile,col);
    if constexpr (S8) {
        auto x = silu(svcvt_f32_s32_x(pg,svreinterpret_s32(value)));
        auto q = svcvt_s32_f32_x(pg,svrintn_f32_x(pg,svmin_f32_x(pg,x,F58(127))));
        return svand_n_u32_x(pg,svreinterpret_u32(q),255);
    } else {
        auto bits = svreinterpret_u32(silu(value));
        auto even = svand_n_u32_x(pg,svlsr_n_u32_x(pg,bits,16),1);
        return svlsr_n_u32_x(pg,svadd_u32_x(pg,bits,svadd_n_u32_x(pg,even,0x7fff)),16);
    }
}

template<int Tile, bool S8>
INLINE58 svuint32_t pack(unsigned col) __arm_streaming __arm_in("za") {
    auto pg = svptrue_b32();
    auto lo = activation<Tile,S8>(col);
    auto hi = activation<Tile,S8>(col+1);
    if constexpr (S8) {
        auto v = svorr_u32_x(pg,lo,svlsl_n_u32_x(pg,hi,8));
        v = svorr_u32_x(pg,v,svlsl_n_u32_x(pg,activation<Tile,S8>(col+2),16));
        return svorr_u32_x(pg,v,svlsl_n_u32_x(pg,activation<Tile,S8>(col+3),24));
    } else return svorr_u32_x(pg,lo,svlsl_n_u32_x(pg,hi,16));
}

template<int Tile, bool S8>
INLINE58 void mopa(svuint32_t a, svuint32_t b) __arm_streaming __arm_inout("za") {
    auto pg = svptrue_b8();
    if constexpr (S8) svmopa_za32_s8_m(Tile,pg,pg,svreinterpret_s8(a),svreinterpret_s8(b));
    else svmopa_za32_bf16_m(Tile,pg,pg,svreinterpret_bf16(a),svreinterpret_bf16(b));
}

template<int Tile>
INLINE58 void drain(const Gemm &g, size_t row, size_t col) __arm_streaming __arm_in("za") {
    if (col >= g.n) return;
    auto pg = svwhilelt_b32_u64(col,g.n);
    for (unsigned j = 0; j < 16 && row+j < g.m; ++j)
        svst1_hor_za32(Tile,j,pg,static_cast<uint8_t *>(g.out)+4*((row+j)*g.n+col));
}

template<bool S8, bool Down>
INLINE58 void product(const Gemm &g, const uint32_t *a, const uint32_t *b,
                      size_t groups) __arm_streaming __arm_inout("za") {
    auto pg = svptrue_b32();
    for (size_t n = 0; n < (Down ? 32 : g.n); n += 32) {
        svzero_za();
        for (size_t k = 0; k < groups; ++k) {
            auto x = svld1_u32(pg,a+k*32);
            auto y = svld1_u32(pg,b+n*groups+k*32);
            auto z = svld1_u32(pg,b+n*groups+k*32+16);
            mopa<0,S8>(x,y);
            mopa<1,S8>(x,z);
            if (g.m > 16) {
                auto high = svld1_u32(pg,a+k*32+16);
                mopa<2,S8>(high,y);
                mopa<3,S8>(high,z);
            }
        }
        if constexpr (!Down) {
            drain<0>(g,0,n);
            drain<1>(g,0,n+16);
            drain<2>(g,16,n);
            drain<3>(g,16,n+16);
        }
    }
}

template<bool S8>
INLINE58 void micro(Micro58 &job) __arm_streaming __arm_inout("za") {
    const Gemm &g = job.g;
    constexpr unsigned step = S8 ? 4 : 2;
    auto a = static_cast<const uint32_t *>(g.a);
    auto b = static_cast<const uint32_t *>(g.b);
    if (!job.up) {
        product<S8,false>(g,a,b,g.k/step);
        return;
    }
    product<S8,true>(g,a,b,g.k/step);
    auto up = static_cast<const uint32_t *>(job.up);
    auto pg = svptrue_b32();
    if (!S8 && job.resident) {
        // Compress the activated columns into the first eight slices of
        // each bottleneck tile. Reads precede every overlapping write.
        for (unsigned j = 0; j < 8; ++j) {
            auto lo = pack<0,false>(2*j);
            auto hi = pack<1,false>(2*j);
            svwrite_ver_za32_u32_m(0,j,pg,lo);
            svwrite_ver_za32_u32_m(1,j,pg,hi);
        }
        for (size_t n = 0; n < g.n; n += 32) {
            svzero_mask_za(0xcc); // ZA2.S and ZA3.S only
            for (unsigned k = 0; k < 16; ++k) {
                auto x = k < 8 ? svread_ver_za32_u32_m(svdup_u32(0),pg,0,k)
                               : svread_ver_za32_u32_m(svdup_u32(0),pg,1,k-8);
                mopa<2,false>(x,svld1_u32(pg,up+n*16+k*32));
                mopa<3,false>(x,svld1_u32(pg,up+n*16+k*32+16));
            }
            drain<2>(g,0,n);
            drain<3>(g,0,n+16);
        }
    } else {
        auto mid = reinterpret_cast<uint32_t *>(job.scratch->mid);
        for (unsigned j = 0; j < 16; j += step) {
            auto dst = mid+j/step*32;
            svst1_u32(pg,dst,pack<0,S8>(j));
            svst1_u32(pg,dst+16/step*32,pack<1,S8>(j));
            if (g.m > 16) {
                svst1_u32(pg,dst+16,pack<2,S8>(j));
                svst1_u32(pg,dst+16/step*32+16,pack<3,S8>(j));
            }
        }
        product<S8,false>(g,mid,up,32/step);
    }
}
} // namespace

extern "C" __arm_locally_streaming __arm_new("za")
void c58_sme_micro(Micro58 *job) noexcept {
    if (job->g.kind == 2) micro<true>(*job);
    else micro<false>(*job);
    svzero_za();
}
