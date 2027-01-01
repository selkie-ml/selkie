// SysV leaf stencils. GCC emits ENDBR64 and RET. Keep markers together at
// entry, before any SSE instructions, so the runtime can decode every MOV.
#include "../../selkie/jit/abi.h"

static_assert(offsetof(SjArgs, meta) == 24 && offsetof(SjArgs, n) == 48);
#define IMM(name, reg, i) register uint32_t name asm(reg); \
    asm volatile("movl $0xb159590" #i ", %0" : "=r"(name))

extern "C" uint64_t stencil_dfa_ranges(const SjArgs* a) {
    IMM(count, "rcx", 0);
    IMM(span, "rdx", 1);
    uint64_t result;
    asm volatile(
        "movq 16(%%rdi), %%rax\n"
        "movq 24(%%rdi), %%rsi\n"
        "addq $8, %%rsi\n"
        "testl %%ecx, %%ecx\njz 4f\n"
        "1: movl (%%rsi), %%r8d\n"
        "movl 4(%%rsi), %%r9d\n"
        "subl %%r8d, %%r9d\n"
        "testl %%edx, %%edx\ncmovnz %%edx, %%r9d\n"
        "movq (%%rdi), %%r10\nleaq (%%r10,%%r8,4), %%r10\n"
        "testl %%r9d, %%r9d\njz 3f\n"
        "2: movl (%%r10), %%r11d\nmovl %%r11d, (%%rax)\n"
        "addq $4, %%r10\naddq $4, %%rax\ndecl %%r9d\njnz 2b\n"
        "3: addq $8, %%rsi\ndecl %%ecx\njnz 1b\n"
        "4: subq 16(%%rdi), %%rax\nshrq $2, %%rax"
        : "=a"(result), "+r"(count) : "D"(a), "r"(span)
        : "rsi", "r8", "r9", "r10", "r11", "cc", "memory");
    return result;
}

template<bool meter>
static inline __attribute__((always_inline)) uint64_t arithmetic(const SjArgs* a) {
    IMM(scale, "rcx", 0);
    IMM(bias, "rdx", 1);
    IMM(low, "r8", 2);
    IMM(high, "r9", 3);
    uint64_t hits;
    // Scalar SSE, with raw as the source of MAXSS/MINSS so NaN and the
    // original sign of equal zeros survive. Test the exponent once per lane.
    asm volatile(
        "movd %%ecx, %%xmm0\nmovd %%edx, %%xmm1\n"
        "movd %%r8d, %%xmm2\nmovd %%r9d, %%xmm3\n"
        "movl $0x3f000000, %%eax\nmovd %%eax, %%xmm4\n"
        "movl $0x3f800000, %%eax\nmovd %%eax, %%xmm5\n"
        "movl $0x7fffffff, %%eax\nmovd %%eax, %%xmm6\n"
        "xorl %%eax, %%eax\n"
        "movq (%%rdi), %%rcx\nmovq 8(%%rdi), %%rdx\n"
        "movq 16(%%rdi), %%r8\nmovq 48(%%rdi), %%r9\n"
        "testq %%r9, %%r9\njz 4f\n"
        "1: movss (%%rcx), %%xmm7\nmovss (%%rdx), %%xmm8\n"
        "movaps %%xmm7, %%xmm9\nmulss %%xmm0, %%xmm9\naddss %%xmm1, %%xmm9\n"
        "movaps %%xmm9, %%xmm10\nandps %%xmm6, %%xmm10\naddss %%xmm5, %%xmm10\n"
        "movaps %%xmm9, %%xmm11\nmulss %%xmm4, %%xmm11\n"
        "divss %%xmm10, %%xmm11\naddss %%xmm4, %%xmm11\n"
        "mulss %%xmm11, %%xmm9\naddss %%xmm8, %%xmm9\n"
        "movaps %%xmm2, %%xmm10\nmaxss %%xmm9, %%xmm10\n"
        "movaps %%xmm3, %%xmm11\nminss %%xmm10, %%xmm11\nmovss %%xmm11, (%%r8)\n"
        ".if %c[measure]\n"
        "movd %%xmm7, %%esi\naddl %%esi, %%esi\ncmpl $0xff000000, %%esi\njae 2f\n"
        "movd %%xmm8, %%esi\naddl %%esi, %%esi\ncmpl $0xff000000, %%esi\njae 2f\n"
        "movd %%xmm11, %%esi\naddl %%esi, %%esi\ncmpl $0xff000000, %%esi\njb 3f\n"
        "2: incq %%rax\n3:\n.endif\n"
        "addq $4, %%rcx\naddq $4, %%rdx\naddq $4, %%r8\ndecq %%r9\njnz 1b\n4:"
        : "=a"(hits), "+r"(scale), "+r"(bias), "+r"(low), "+r"(high)
        : "D"(a), [measure] "i"(int(meter))
        : "rsi", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
          "xmm8", "xmm9", "xmm10", "xmm11", "cc", "memory");
    return hits;
}

extern "C" uint64_t stencil_fused_f32(const SjArgs* a) { return arithmetic<false>(a); }
extern "C" __attribute__((optimize("no-tree-vectorize")))
uint64_t stencil_fused_f32_nan(const SjArgs* a) { return arithmetic<true>(a); }

extern "C" uint64_t stencil_sparse_dot(const SjArgs* a) {
    IMM(n, "rcx", 0);
    uint64_t result;
    asm volatile(
        "movq (%%rdi), %%rsi\nmovq 8(%%rdi), %%rdx\nmovq 24(%%rdi), %%r8\n"
        "xorps %%xmm0, %%xmm0\nxorl %%eax, %%eax\ntestl %%ecx, %%ecx\njz 2f\n"
        "1: movl 16(%%r8,%%rax,4), %%r9d\nmovss (%%rsi,%%r9,4), %%xmm1\n"
        "mulss (%%rdx,%%rax,4), %%xmm1\naddss %%xmm1, %%xmm0\n"
        "incq %%rax\ncmpl %%ecx, %%eax\njb 1b\n"
        "2: movq 16(%%rdi), %%r8\nmovss %%xmm0, (%%r8)\nxorl %%eax, %%eax"
        : "=a"(result) : "D"(a), "r"(n)
        : "rsi", "rdx", "r8", "r9", "xmm0", "xmm1", "cc", "memory");
    return result;
}

extern "C" uint64_t stencil_sparse_matvec(const SjArgs* a) {
    IMM(rows, "rcx", 0);
    uint64_t result;
    asm volatile(
        "movq (%%rdi), %%rsi\nmovq 8(%%rdi), %%rdx\n"
        "movq 16(%%rdi), %%r8\nmovq 24(%%rdi), %%r9\n"
        "leaq 12(%%r9,%%rcx,4), %%r10\ntestl %%ecx, %%ecx\njz 4f\n"
        "1: movl 8(%%r9), %%eax\nxorps %%xmm0, %%xmm0\ncmpl 12(%%r9), %%eax\njae 3f\n"
        "2: movl (%%r10,%%rax,4), %%r11d\nmovss (%%rsi,%%r11,4), %%xmm1\n"
        "mulss (%%rdx,%%rax,4), %%xmm1\naddss %%xmm1, %%xmm0\n"
        "incq %%rax\ncmpl 12(%%r9), %%eax\njb 2b\n"
        "3: movss %%xmm0, (%%r8)\naddq $4, %%r8\naddq $4, %%r9\ndecl %%ecx\njnz 1b\n"
        "4: xorl %%eax, %%eax"
        : "=a"(result), "+r"(rows) : "D"(a)
        : "rsi", "rdx", "r8", "r9", "r10", "r11", "xmm0", "xmm1", "cc", "memory");
    return result;
}
