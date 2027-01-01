#include "cpu58_internal.h"
#include <cerrno>
#ifdef _WIN32
#include "cpu58_win.h"
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#endif
#ifndef _MSC_VER
#include <cpuid.h>
#endif
#ifdef __linux__
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace {
constexpr unsigned tile_state = 3u << 17;
#ifdef _WIN32
// XGETBV is legal only after CPUID reports OSXSAVE.
__attribute__((target("xsave"), noinline))
unsigned xcr0() noexcept { return unsigned(_xgetbv(0)); }
#endif
void cpuid(unsigned leaf, unsigned subleaf, unsigned& a, unsigned& b,
           unsigned& c, unsigned& d) noexcept {
#ifdef _MSC_VER
    int regs[4];
    __cpuidex(regs, leaf, subleaf);
    a = regs[0]; b = regs[1]; c = regs[2]; d = regs[3];
#else
    __cpuid_count(leaf, subleaf, a, b, c, d);
#endif
}
}

uint64_t c58_reported() noexcept {
#ifdef __linux__
    // Avoid SIGSEGV when a Linux thread has CPUID faulting enabled (ARCH_SET_CPUID=0).
    constexpr unsigned long arch_get_cpuid = 0x1011;
    if (syscall(SYS_arch_prctl, arch_get_cpuid, 0UL) == 0) return 0;
#endif
    unsigned a, b, c, d;
    unsigned max_leaf;
    cpuid(0, 0, max_leaf, b, c, d);
    if (max_leaf < 1) return 0;
    cpuid(1, 0, a, b, c, d);
    if (!(c & (1u << 27)) || !(c & (1u << 28))) return 0;
#ifdef _WIN32
    const auto xcr = xcr0();
#else
    unsigned xcr, high;
    asm volatile("xgetbv" : "=a"(xcr), "=d"(high) : "c"(0));
#endif
    if ((xcr & 6) != 6) return 0;
    uint64_t mask = 0;
    if (c & (1u << 12)) mask |= C58_FMA;
    if (c & (1u << 29)) mask |= C58_F16C;
    if (max_leaf < 7) return mask;
    cpuid(7, 0, a, b, c, d);
    if (b & (1u << 5)) mask |= C58_AVX2;
    if ((xcr & 0xe6) == 0xe6 && (b & (1u << 16))) {
        mask |= C58_AVX512F;
        if (b & (1u << 17)) mask |= C58_AVX512DQ;
        if (b & (1u << 30)) mask |= C58_AVX512BW;
        if (b & (1u << 31)) mask |= C58_AVX512VL;
        if (c & (1u << 1)) mask |= C58_VBMI;
        if (c & (1u << 11)) mask |= C58_VNNI;
        if (d & (1u << 23)) mask |= C58_AVX512FP16;
        if (a >= 1) {
            unsigned sub, ebx, ecx, edx;
            cpuid(7, 1, sub, ebx, ecx, edx);
            if (sub & (1u << 5)) mask |= C58_X86_BF16;
        }
    }
    if (max_leaf >= 0xd && (xcr & tile_state) == tile_state && (d & (1u << 24))) {
        const unsigned flags = d;
        cpuid(0xd, 0, a, b, c, d);
        if ((a & tile_state) == tile_state) {
            mask |= C58_AMX_TILE;
            if (flags & (1u << 22)) mask |= C58_AMX_BF16;
            if (flags & (1u << 25)) mask |= C58_AMX_INT8;
        }
    }
    return mask;
}

bool c58_x86_request_amx_perm(int* error) noexcept {
#ifdef __linux__
    constexpr int req_xcomp_perm = 0x1023, get_xcomp_perm = 0x1022, xtiledata = 18;
    unsigned long granted = 0;
    if (syscall(SYS_arch_prctl, req_xcomp_perm, xtiledata) ||
        syscall(SYS_arch_prctl, get_xcomp_perm, &granted)) *error = errno;
    else *error = (granted & tile_state) == tile_state ? 0 : EACCES;
#elif defined(_WIN32)
    *error = (GetEnabledXStateFeatures() & tile_state) == tile_state ? 0 : ENOTSUP;
#else
    *error = ENOTSUP;
#endif
    return !*error;
}

#ifndef CPU58_REPORT_ONLY
#include <immintrin.h>
#include <cstring>

namespace {
#define TARGET58(isa) __attribute__((target(isa), noinline))
// Force real instruction execution, including all result lanes.
#define INPUT58(v) asm volatile("" : "+v"(v))
#define CHECK58(v, ref) do { auto result = (v); INPUT58(result); auto expected = (ref); \
    return !memcmp(&result, &expected, sizeof(result)); } while (0)

#ifdef CPU58_HAS_AVX2
TARGET58("avx2") bool avx2() {
    auto x = _mm256_set1_epi32(7);
    INPUT58(x);
    CHECK58(_mm256_add_epi32(x, x), _mm256_set1_epi32(14));
}
#endif
#ifdef CPU58_HAS_FMA
TARGET58("avx,fma") bool fma_test() {
    auto x = _mm256_set1_ps(3);
    INPUT58(x);
    CHECK58(_mm256_fmadd_ps(x, x, x), _mm256_set1_ps(12));
}
#endif
#ifdef CPU58_HAS_F16C
TARGET58("avx,f16c") bool f16c() {
    auto x = _mm_set1_epi16(0x3e00);
    INPUT58(x);
    CHECK58(_mm256_cvtph_ps(x), _mm256_set1_ps(1.5f));
}
#endif
#ifdef CPU58_HAS_AVX512F
TARGET58("avx512f") bool avx512f() {
    auto x = _mm512_set1_epi32(7);
    INPUT58(x);
    CHECK58(_mm512_add_epi32(x, x), _mm512_set1_epi32(14));
}
#endif
#ifdef CPU58_HAS_AVX512BW
TARGET58("avx512bw") bool bw() {
    auto x = _mm512_set1_epi8(11);
    INPUT58(x);
    CHECK58(_mm512_add_epi8(x, x), _mm512_set1_epi8(22));
}
#endif
#ifdef CPU58_HAS_AVX512VL
TARGET58("avx512vl") bool vl() {
    auto x = _mm256_set1_epi32(3);
    __mmask8 mask = 0x55;
    INPUT58(x);
    asm volatile("" : "+k"(mask));
    CHECK58(_mm256_maskz_add_epi32(mask, x, x), _mm256_setr_epi32(6,0,6,0,6,0,6,0));
}
#endif
#ifdef CPU58_HAS_AVX512DQ
TARGET58("avx512dq") bool dq() {
    auto x = _mm512_set1_epi64(13);
    INPUT58(x);
    CHECK58(_mm512_mullo_epi64(x, x), _mm512_set1_epi64(169));
}
#endif
#ifdef CPU58_HAS_AVX512FP16
TARGET58("avx512fp16") bool fp16() {
    auto x = _mm512_set1_ph(1.5f);
    INPUT58(x);
    CHECK58(_mm512_add_ph(x, x), _mm512_set1_ph(3));
}
#endif
#ifdef CPU58_HAS_VNNI
TARGET58("avx512vnni") bool vnni() {
    auto x = _mm512_set1_epi32(0x02020202);
    INPUT58(x);
    CHECK58(_mm512_dpbusd_epi32(_mm512_setzero_si512(), x, x), _mm512_set1_epi32(16));
}
#endif
#ifdef CPU58_HAS_X86_BF16
TARGET58("avx512bf16") bool bf16() {
    auto x = _mm512_set1_epi32(0x3f803f80);
    INPUT58(x);
    CHECK58(_mm512_dpbf16_ps(_mm512_setzero_ps(), (__m512bh)x, (__m512bh)x), _mm512_set1_ps(2));
}
#endif
#ifdef CPU58_HAS_VBMI
TARGET58("avx512vbmi") bool vbmi() {
    auto x = _mm512_set1_epi32(0x07050301);
    auto idx = _mm512_set1_epi8(63);
    INPUT58(x);
    INPUT58(idx);
    CHECK58(_mm512_maskz_permutexvar_epi8(~0ULL, idx, x), _mm512_set1_epi8(7));
}
#endif

#ifdef CPU58_HAS_AMX_TILE
struct alignas(64) TileConfig {
    uint8_t palette_id, start_row, reserved[14];
    uint16_t colsb[8], reserved2[8];
    uint8_t rows[8], reserved3[8];
};
static_assert(sizeof(TileConfig) == 64 && offsetof(TileConfig, rows) == 48);
constexpr TileConfig config = {1, 0, {}, {64,64,64,64,64,64,64,64}, {}, {16,16,16,16,16,16,16,16}, {}};

TARGET58("amx-tile") void pairs(uint32_t n) {
    while (n--) {
        _tile_loadconfig(&config);
        _tile_release();
    }
}
TARGET58("amx-tile") void zeros(uint32_t n) {
    _tile_loadconfig(&config);
    while (n--) {
        _tile_zero(0);
        _tile_zero(1);
        _tile_zero(2);
        _tile_zero(3);
    }
    _tile_release();
}
__attribute__((noinline)) void scalar(uint32_t n) {
    float x = 0;
    while (n--) x += 1;
    asm volatile("" : : "x"(x));
}
TARGET58("amx-tile") void inside(uint32_t n) {
    _tile_loadconfig(&config);
    scalar(n);
    _tile_release();
}
#ifdef CPU58_HAS_AMX_INT8
TARGET58("amx-tile,amx-int8") void int8_product() { _tile_dpbssd(0, 1, 2); }
#endif
#ifdef CPU58_HAS_AMX_BF16
TARGET58("amx-tile,amx-bf16") void bf16_product() { _tile_dpbf16ps(0, 1, 2); }
#endif

TARGET58("amx-tile") bool tile(uint32_t id) {
    alignas(64) uint32_t input[256], output[288];
    for (auto& x : input) x = id == AMX_INT8 ? 0xffffffff : 0x3f803f80;
    memset(output, 0xa5, sizeof(output));
    _tile_loadconfig(&config);
    _tile_zero(0);
    if (id != AMX_TILE) {
        _tile_loadd(1, input, 64);
        _tile_loadd(2, input, 64);
#ifdef CPU58_HAS_AMX_INT8
        if (id == AMX_INT8) int8_product();
#endif
#ifdef CPU58_HAS_AMX_BF16
        if (id == AMX_BF16) bf16_product();
#endif
    }
    _tile_stored(0, output+16, 64);
    _tile_release();
    // 64 signed byte products or 32 BF16 products (32.0f).
    const uint32_t expected = id == AMX_TILE ? 0 : id == AMX_INT8 ? 64 : 0x42000000;
    for (int i = 0; i < 288; ++i)
        if (output[i] != (i >= 16 && i < 272 ? expected : 0xa5a5a5a5)) return false;
    return true;
}
#endif
}

bool c58_run_leaf(ProbeRecord& r) noexcept {
#ifdef _WIN32
    if (((r.leaf_id >= AMX_TILE && r.leaf_id <= AMX_BF16) || r.leaf_id == TIMING_AMX) &&
        !c58_x86_request_amx_perm(&r.permission_errno)) return false;
#endif
    const auto mask = c58_reported();
    const uint64_t bit = r.leaf_id == TIMING_AMX ? C58_AMX_TILE : UINT64_C(1) << r.leaf_id;
    if (!(mask & bit)) return false;
    switch (r.leaf_id) {
#ifdef CPU58_HAS_AVX2
    case AVX2: return avx2();
#endif
#ifdef CPU58_HAS_FMA
    case FMA: return fma_test();
#endif
#ifdef CPU58_HAS_F16C
    case F16C: return f16c();
#endif
#ifdef CPU58_HAS_AVX512F
    case AVX512F: return avx512f();
#endif
#ifdef CPU58_HAS_AVX512BW
    case AVX512BW: return bw();
#endif
#ifdef CPU58_HAS_AVX512VL
    case AVX512VL: return vl();
#endif
#ifdef CPU58_HAS_AVX512DQ
    case AVX512DQ: return dq();
#endif
#ifdef CPU58_HAS_AVX512FP16
    case AVX512FP16: return fp16();
#endif
#ifdef CPU58_HAS_VNNI
    case VNNI: return vnni();
#endif
#ifdef CPU58_HAS_X86_BF16
    case X86_BF16: return bf16();
#endif
#ifdef CPU58_HAS_VBMI
    case VBMI: return vbmi();
#endif
#ifdef CPU58_HAS_AMX_TILE
    case AMX_TILE: case AMX_INT8: case AMX_BF16: case TIMING_AMX: {
#ifndef _WIN32
        if (!c58_x86_request_amx_perm(&r.permission_errno)) return false;
#endif
        r.amx_tile_cfg_supported = 1;
        if (r.leaf_id != TIMING_AMX) return tile(r.leaf_id);
        r.pair_ns = c58_median_ns(pairs, 2048);
        r.zero_ns = c58_median_ns(zeros, 2048);
        const double outside = c58_median_ns(scalar, 32768);
        if (!(outside > 0)) return false;
        r.penalty = c58_median_ns(inside, 32768) / outside;
        return r.penalty > 0;
    }
#endif
    default: return false;
    }
}
#endif
