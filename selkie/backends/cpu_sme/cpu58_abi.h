#ifndef SELKIE_CPU58_ABI_H
#define SELKIE_CPU58_ABI_H

#include <stdint.h>
#include <stddef.h>

/* Export only the ABI subset defined in this translation unit. Windows
 * requires the export on the first declaration as well as the definition. */
#ifdef _WIN32
#define CPU58_API __declspec(dllexport)
#else
#define CPU58_API __attribute__((visibility("default")))
#endif
#ifndef CPU58_PROFILE_API
#define CPU58_PROFILE_API
#endif
#ifndef CPU58_PICK_API
#define CPU58_PICK_API
#endif
#ifndef CPU58_PLAN_API
#define CPU58_PLAN_API
#endif

#ifdef __cplusplus
#define NX58 noexcept
#define ASSERT58(x) static_assert((x), #x)
extern "C" {
#else
#define NX58
#define ASSERT58(x) _Static_assert((x), #x)
#endif

#define CPU58_ABI UINT32_C(1)
#define CPU58_MAX_TIERS 8u
#define CPU58_MAX_IDS 512u
#define CPU58_MAX_TEAM 64u
#define CPU58_ALIGN 64u

enum Cpu58Error {
    C58_OK = 0,
    C58_EINVAL = -1, C58_EABI = -2, C58_EISA = -3,
    C58_EBOUNDS = -4, C58_EOVERFLOW = -5, C58_ESPACE = -6,
    C58_EEMPTY = -7, C58_EBUSY = -8, C58_EQUARANTINE = -9,
    C58_EFORK = -10, C58_EVERIFY = -11, C58_EFALLBACK = -12,
    C58_EINTERNAL = -13
};

enum Cpu58Arch {
    C58_GENERIC = 0, C58_ARM64 = 1, C58_X64 = 2
};
enum Cpu58Tile {
    C58_NO_TILE = 0, C58_SME = 1, C58_AMX = 2
};

#define C58_NEON       (UINT64_C(1) << 0)
#define C58_DOT        (UINT64_C(1) << 1)
#define C58_I8MM       (UINT64_C(1) << 2)
#define C58_ARM_BF16   (UINT64_C(1) << 3)
#define C58_ARM_FP16   (UINT64_C(1) << 4)
#define C58_SME_BASE   (UINT64_C(1) << 5)
#define C58_SME2       (UINT64_C(1) << 6)
#define C58_B16F32     (UINT64_C(1) << 7)
#define C58_F16F32     (UINT64_C(1) << 8)
#define C58_I8I32      (UINT64_C(1) << 9)
#define C58_B16B16     (UINT64_C(1) << 10)
#define C58_F16F16     (UINT64_C(1) << 11)
#define C58_LUTI2      (UINT64_C(1) << 12)
#define C58_LUTI4      (UINT64_C(1) << 13)
#define C58_FEAT_LUT   (UINT64_C(1) << 14)
#define C58_LUTV2      (UINT64_C(1) << 15)
#define C58_AVX2       (UINT64_C(1) << 16)
#define C58_FMA        (UINT64_C(1) << 17)
#define C58_AVX512F    (UINT64_C(1) << 18)
#define C58_AVX512BW   (UINT64_C(1) << 19)
#define C58_VNNI       (UINT64_C(1) << 20)
#define C58_X86_BF16   (UINT64_C(1) << 21)
#define C58_VBMI       (UINT64_C(1) << 22)
#define C58_AMX_TILE   (UINT64_C(1) << 23)
#define C58_AMX_INT8   (UINT64_C(1) << 24)
#define C58_AMX_BF16   (UINT64_C(1) << 25)
#define C58_AVX512VL   (UINT64_C(1) << 26)
#define C58_AVX512DQ   (UINT64_C(1) << 27)
#define C58_F16C       (UINT64_C(1) << 28)
#define C58_AVX512FP16 (UINT64_C(1) << 29)

enum Cpu58TierTag {
    C58_UNKNOWN = 0, C58_FAST = 1, C58_OTHER = 2
};
enum Cpu58TierFlags {
    C58_INFERRED = 1u, C58_PINNABLE = 2u,
    C58_SMT = 4u, C58_VIRTUAL = 8u
};
enum Cpu58Regime {
    C58_LOCAL = 1, C58_CLUSTER = 2, C58_WIDE = 3
};
enum Cpu58Contract {
    C58_ORDERED = 1, C58_BOUNDED = 2, C58_FULL_K = 3,
    C58_A8 = 4, C58_LOW16 = 5, C58_INT_EXACT = 6
};
enum Cpu58Kernel {
    C58_SCALAR = 1, C58_VECTOR = 2, C58_TILE_BLOCKED = 3,
    C58_TILE_FULL = 4, C58_ZA_RESIDENT = 5,
    C58_TILE_L1 = 6, C58_DOT_GROUPED = 7,
    C58_LOOKUP = 8, C58_SPARSE = 9, C58_DICTIONARY = 10
};
enum Cpu58Dtype {
    C58_U8 = 1, C58_I8 = 2, C58_U16 = 3,
    C58_BF16 = 4, C58_F16 = 5, C58_F32 = 6,
    C58_I32 = 7, C58_U32 = 8, C58_U64 = 9
};
enum Cpu58Op {
    C58_GEMM = 1, C58_MOE = 2, C58_LORA = 3,
    C58_ROUTER = 4, C58_EAGLE = 5, C58_BYTE_LUT = 6,
    C58_MASKED_LINEAR = 32, C58_KV_GATHER = 33,
    C58_DFA_GREEDY = 34, C58_BF16_DICT = 35
};
enum Cpu58Flags {
    C58_KN = 1u, C58_BLOCK16 = 2u, C58_Q4 = 4u,
    C58_FROZEN = 8u, C58_PREFETCH = 16u,
    C58_ALLOW_DICT = 32u, C58_BENCH_FULL = 64u,
    C58_FORCE_DENSE = 128u
};
enum Cpu58DfaRisk {
    C58_DFA_RISK_FORCED = 0,
    C58_DFA_RISK_PROSE  = 1,
    C58_DFA_RISK_STRUCT = 2,
    C58_DFA_RISK_ENUM   = 3
};

typedef struct CpuTier {
    uint32_t tag, cores, per_cluster, l1d_kib;
    uint32_t l2_kib, id0, nids, flags;
} CpuTier;

typedef struct CpuIsaProfile {
    uint32_t abi, size, arch, tile;
    uint64_t built, reported, tested, usable;
    uint32_t svl_bytes, amx_tile_cfg_supported, hard_affinity;
    uint32_t ncpu, allowed, fast_cap, wide_cap, ntier;
    double penalty, pair_ns, zero_ns, cross_ns;
    CpuTier tier[8];
    int32_t cpu_ids[512];
    double sync_ns[65];
} CpuIsaProfile;

typedef struct CpuCandidate {
    uint64_t needs, ops, traffic;
    uint32_t kernel, regime, contract, workers;
    double ops_ns, bytes_ns, fixed_ns, epi_ns, pairs, zeros;
} CpuCandidate;

typedef struct CpuView {
    void *data;
    uint64_t bytes;
    uint32_t dtype, ndim;
    uint64_t dim[4];
} CpuView;

typedef struct CpuCall {
    uint32_t abi, size, op, flags, nin, nout;
    int64_t p[8];
    const CpuView *in, *out;
} CpuCall;

typedef void (*CpuTask)(void *, int, int) NX58;

typedef struct CpuHost {
    uint32_t abi, size, cap, requested;
    const CpuIsaProfile *profile;
    void *ctx;
    int32_t (*parallel)(void *, CpuTask, void *, uint32_t) NX58;
} CpuHost;

CPU58_PROFILE_API int32_t cpu58_profile(CpuIsaProfile *dst, uint32_t bytes,
                      const char *probe_exe) NX58;
CPU58_PICK_API int32_t cpu58_pick(const CpuIsaProfile *profile,
                   const CpuCandidate *candidates, uint32_t count,
                   uint32_t contract, uint32_t cap,
                   uint32_t *index, double *cost_ns) NX58;
CPU58_PLAN_API int32_t cpu58_c_size(const CpuHost *host, const CpuCall *spec,
                     uint64_t *plan_bytes) NX58;
CPU58_PLAN_API int32_t cpu58_c_init(const CpuHost *host, const CpuCall *spec,
                     void *plan, uint64_t plan_bytes) NX58;
CPU58_PLAN_API int32_t cpu58_c_work(const CpuHost *host, const void *plan,
                     uint64_t plan_bytes, uint64_t *work_bytes) NX58;
CPU58_PLAN_API int32_t cpu58_c_run(const CpuHost *host, void *plan,
                    uint64_t plan_bytes, const CpuCall *call,
                    void *work, uint64_t work_bytes) NX58;

ASSERT58(sizeof(CpuTier) == 32);
ASSERT58(sizeof(CpuIsaProfile) == 2936);
ASSERT58(sizeof(CpuCandidate) == 88);
ASSERT58(sizeof(CpuView) == 56);
ASSERT58(sizeof(CpuCall) == 104);
ASSERT58(sizeof(CpuHost) == 40);
ASSERT58(offsetof(CpuIsaProfile, tier) == 112);
ASSERT58(offsetof(CpuIsaProfile, cpu_ids) == 368);
ASSERT58(offsetof(CpuIsaProfile, sync_ns) == 2416);
ASSERT58(offsetof(CpuCall, in) == 88);

#ifdef __cplusplus
}
#endif
#undef ASSERT58
#endif
