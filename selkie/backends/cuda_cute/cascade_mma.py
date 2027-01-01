"""Header-free NVRTC primitives for 16-bit cascade attention."""

CASCADE_V3_MMA = r"""
enum DtypeTag { BF16 = 0, FP16 = 1 };
using Mask = unsigned long long;
static_assert(sizeof(Mask) == 8, "Mask must be uint64");
using Index = unsigned long long;
using U16 = unsigned short;
#define DEV __device__ __forceinline__

DEV void copy16(void* dst, const void* src, bool live) {
    unsigned addr = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(addr), "l"(src), "r"(live ? 16 : 0) : "memory");
}
DEV unsigned pair16_bf16(float x, float y) {
    unsigned p;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(p) : "f"(y), "f"(x));
    return p;
}
DEV float unpack_bf16(U16 x) { return __uint_as_float(unsigned(x) << 16); }
DEV void split16_bf16(float x, float y, unsigned& hi, unsigned& lo) {
    hi = pair16_bf16(x,y);
    lo = pair16_bf16(x-unpack_bf16(hi), y-unpack_bf16(hi>>16));
}

DEV unsigned pair16_f16(float x, float y) {
    unsigned p;
    asm("cvt.rn.f16x2.f32 %0,%1,%2;" : "=r"(p) : "f"(y), "f"(x));
    return p;
}
DEV float unpack_f16(U16 x) {
    float f;
    asm("cvt.f32.f16 %0,%1;" : "=f"(f) : "h"(x));
    return f;
}
DEV bool range_guard_f16(float v) { return isfinite(v) && fabsf(v) <= 65504.0f; }
DEV void split16_f16(float x, float y, unsigned& hi, unsigned& lo) {
    // Probabilities are in [0,1]. Keep both terms in the same scaled domain.
    x *= 32768.0f;
    y *= 32768.0f;
    if (!range_guard_f16(x)) x = __uint_as_float(0x7fc00000u);
    if (!range_guard_f16(y)) y = __uint_as_float(0x7fc00000u);
    hi = pair16_f16(x,y);
    lo = pair16_f16(x-unpack_f16(hi), y-unpack_f16(hi>>16));
}
template<DtypeTag DT, bool EXACT_PV> DEV float pv_unscale() {
    return DT == FP16 && EXACT_PV ? 1.0f / 32768.0f : 1.0f;
}

template<DtypeTag DT> DEV float read_scalar_t(U16 x) {
    return DT == FP16 ? unpack_f16(x) : unpack_bf16(x);
}
template<DtypeTag DT> DEV unsigned pack_pair_t(float x, float y) {
    return DT == FP16 ? pair16_f16(x,y) : pair16_bf16(x,y);
}
template<DtypeTag DT> DEV void split16_t(float x, float y, unsigned& hi, unsigned& lo) {
    if constexpr (DT == FP16) split16_f16(x,y,hi,lo);
    else split16_bf16(x,y,hi,lo);
}
template<DtypeTag DT> DEV bool is_nonfinite_16(U16 x);
template<> DEV bool is_nonfinite_16<BF16>(U16 x) { return (x & 0x7fffu) >= 0x7f80u; }
template<> DEV bool is_nonfinite_16<FP16>(U16 x) { return (x & 0x7fffu) >= 0x7c00u; }
template<DtypeTag DT> DEV U16 sanitize_16(U16 x) {
    return is_nonfinite_16<DT>(x) ? 0 : x;
}
template<DtypeTag DT> DEV bool is_nonfinite_pair_16(unsigned x) {
    // Clear signs before adding, so neither half can carry into the next.
    constexpr unsigned bias = DT == FP16 ? 0x04000400u : 0x00800080u;
    return (((x & 0x7fff7fffu) + bias) & 0x80008000u) != 0;
}
template<DtypeTag DT> DEV bool clean_pair(unsigned& x) {
    if (!is_nonfinite_pair_16<DT>(x)) return false;
    x = unsigned(sanitize_16<DT>(x)) | (unsigned(sanitize_16<DT>(x>>16))<<16);
    return true;
}

DEV void trans16(const void* src, unsigned* b) {
    unsigned addr = __cvta_generic_to_shared(src);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b[0]), "=r"(b[1]) : "r"(addr));
}
DEV void load16(const void* src, unsigned* a) {
    unsigned addr = __cvta_generic_to_shared(src);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
template<DtypeTag DT> DEV void mma16(float* c, const unsigned* a, const unsigned* b);
template<> DEV void mma16<BF16>(float* c, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
                 : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
template<> DEV void mma16<FP16>(float* c, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
                 : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
// The small TC kernel only carries the first row of each lane's pair.
// The other row still participates in the hardware instruction.
template<DtypeTag DT> DEV void mma16_row(float* c, const unsigned* a, const unsigned* b) {
    float fragment[4]={c[0],c[1],0.f,0.f};
    mma16<DT>(fragment,a,b);
    c[0]=fragment[0];
    c[1]=fragment[1];
}
DEV float quad_max(float x) {
    x = fmaxf(x,__shfl_xor_sync(~0u,x,1));
    return fmaxf(x,__shfl_xor_sync(~0u,x,2));
}
DEV float quad_sum(float x) {
    x += __shfl_xor_sync(~0u,x,1);
    return x + __shfl_xor_sync(~0u,x,2);
}
"""
