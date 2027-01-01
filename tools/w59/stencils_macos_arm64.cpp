// Leaf functions use the Darwin AArch64 volatile registers only. The compiler
// supplies BTI before any prologue (-mbranch-protection=bti) and the final RET.
#include "../../selkie/jit/abi.h"

static_assert(offsetof(SjArgs, meta) == 24 && offsetof(SjArgs, n) == 48);
#define IMM(reg, i) "movz " reg ", #0x590" #i "\nmovk " reg ", #0xb159, lsl #16\n"

extern "C" uint64_t stencil_dfa_ranges(const SjArgs* a) {
    register uint64_t result asm("x0") = reinterpret_cast<uint64_t>(a);
    asm volatile(
        IMM("w1", 0) IMM("w2", 1)
        "ldr x3, [x0]\n"
        "ldp x4, x5, [x0, #16]\n"
        "add x5, x5, #8\n"
        "mov x0, x4\n"
        "cbz w1, 4f\n"
        "1: ldp w6, w7, [x5], #8\n"
        "sub w7, w7, w6\n"
        "cmp w2, #0\n"
        "csel w7, w7, w2, eq\n"
        "add x6, x3, w6, uxtw #2\n"
        "cbz w7, 3f\n"
        "2: ldr w8, [x6], #4\n"
        "str w8, [x4], #4\n"
        "subs w7, w7, #1\n"
        "b.ne 2b\n"
        "3: subs w1, w1, #1\n"
        "b.ne 1b\n"
        "4: sub x0, x4, x0\n"
        "lsr x0, x0, #2"
        : "+r"(result) : : "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "cc", "memory");
    return result;
}

template<bool meter>
static inline __attribute__((always_inline)) uint64_t arithmetic(const SjArgs* a) {
    register uint64_t hits asm("x0") = reinterpret_cast<uint64_t>(a);
    register const float* x asm("x1");
    register const float* r asm("x2");
    register float* y asm("x3");
    register uint64_t n asm("x4");
    register float scale asm("s0"), bias asm("s1"), low asm("s2"), high asm("s3");
    register float half asm("s4"), one asm("s5");
    asm volatile(
        IMM("w1", 0) IMM("w2", 1) IMM("w3", 2) IMM("w4", 3)
        "fmov s0, w1\nfmov s1, w2\nfmov s2, w3\nfmov s3, w4\n"
        "fmov s4, #0.5\nfmov s5, #1.0\n"
        "ldp x1, x2, [x0]\nldr x3, [x0, #16]\nldr x4, [x0, #48]\nmov x0, #0"
        : "+r"(hits), "=r"(x), "=r"(r), "=r"(y), "=r"(n),
          "=w"(scale), "=w"(bias), "=w"(low), "=w"(high), "=w"(half), "=w"(one)
        : : "memory");

    // Per-lane scalar comparisons keep unordered results and signed zeros.
#ifdef __clang__
#pragma clang loop vectorize(disable) unroll(disable)
#endif
    do {
        asm volatile(
            "cbz x4, 1f\n"
            "ldr s6, [x1], #4\nldr s7, [x2], #4\n"
            "fmul s16, s6, s0\nfadd s16, s16, s1\n"
            "fabs s17, s16\nfadd s17, s5, s17\n"
            "fmul s18, s4, s16\nfdiv s18, s18, s17\nfadd s18, s4, s18\n"
            "fmul s16, s16, s18\nfadd s16, s16, s7\n"
            "fcmp s16, s2\nfcsel s16, s2, s16, mi\n"
            "fcmp s16, s3\nfcsel s16, s3, s16, gt\n"
            "str s16, [x3], #4\n"
            ".if %c[measure]\n"
            "fmov w5, s6\nfmov w6, s7\nfmov w7, s16\n"
            "ubfx w5, w5, #23, #8\nubfx w6, w6, #23, #8\nubfx w7, w7, #23, #8\n"
            "cmp w5, #255\nb.eq 2f\ncmp w6, #255\nb.eq 2f\ncmp w7, #255\nb.ne 3f\n"
            "2: add x0, x0, #1\n3:\n.endif\n"
            "sub x4, x4, #1\n1:"
            : "+r"(hits), "+r"(x), "+r"(r), "+r"(y), "+r"(n)
            : "w"(scale), "w"(bias), "w"(low), "w"(high), "w"(half), "w"(one),
              [measure] "i"(int(meter))
            : "x5", "x6", "x7", "v6", "v7", "v16", "v17", "v18", "cc", "memory");
    } while (n);
    return hits;
}

extern "C" uint64_t stencil_fused_f32(const SjArgs* a) { return arithmetic<false>(a); }
extern "C" uint64_t stencil_fused_f32_nan(const SjArgs* a) { return arithmetic<true>(a); }

extern "C" uint64_t stencil_sparse_dot(const SjArgs* a) {
    register uint64_t result asm("x0") = reinterpret_cast<uint64_t>(a);
    asm volatile(
        IMM("w1", 0)
        "ldp x2, x3, [x0]\nldp x4, x5, [x0, #16]\nadd x5, x5, #16\n"
        "fmov s0, wzr\ncbz w1, 2f\n"
        "1: ldr w6, [x5], #4\nldr s1, [x2, w6, uxtw #2]\nldr s2, [x3], #4\n"
        "fmul s1, s1, s2\nfadd s0, s0, s1\nsubs w1, w1, #1\nb.ne 1b\n"
        "2: str s0, [x4]\nmov x0, #0"
        : "+r"(result) : : "x1", "x2", "x3", "x4", "x5", "x6", "v0", "v1", "v2", "cc", "memory");
    return result;
}

extern "C" uint64_t stencil_sparse_matvec(const SjArgs* a) {
    register uint64_t result asm("x0") = reinterpret_cast<uint64_t>(a);
    asm volatile(
        IMM("w1", 0)
        "ldp x2, x3, [x0]\nldp x4, x5, [x0, #16]\nadd x5, x5, #8\n"
        "add x6, x5, w1, uxtw #2\nadd x6, x6, #4\ncbz w1, 4f\n"
        "1: ldp w7, w8, [x5], #4\nfmov s0, wzr\ncmp w7, w8\nb.hs 3f\n"
        "2: ldr w9, [x6, w7, uxtw #2]\nldr s1, [x2, w9, uxtw #2]\nldr s2, [x3, w7, uxtw #2]\n"
        "fmul s1, s1, s2\nfadd s0, s0, s1\nadd w7, w7, #1\ncmp w7, w8\nb.lo 2b\n"
        "3: str s0, [x4], #4\nsubs w1, w1, #1\nb.ne 1b\n4: mov x0, #0"
        : "+r"(result) : : "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9",
                          "v0", "v1", "v2", "cc", "memory");
    return result;
}
