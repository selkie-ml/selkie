#ifndef SELKIE_CPU58_INTERNAL_H
#define SELKIE_CPU58_INTERNAL_H
#include "cpu58_abi.h"
#include <type_traits>

struct Cpu58ProbeInfo {
    int32_t status, permission_errno;
    uint64_t failed_mask;
    uint32_t inspection_passed;
};
extern "C" CPU58_PROFILE_API int32_t cpu58_profile_detailed(CpuIsaProfile*, uint32_t, const char*,
                                          Cpu58ProbeInfo*) noexcept;
extern "C" CPU58_PROFILE_API int32_t cpu58_profile_timeout(CpuIsaProfile*, uint32_t, const char*,
                                         Cpu58ProbeInfo*, uint32_t timeout_ms) noexcept;

constexpr uint32_t kMagic58 = 0x43353850u, kVersion58 = 1;
struct ProbeRecord {
    uint32_t magic, version;
    int32_t status;
    uint32_t leaf_id, passed, svl_bytes, amx_tile_cfg_supported;
    int32_t permission_errno;
    uint64_t tested_mask, failed_mask;
    double pair_ns, zero_ns, penalty;
    uint64_t aux_u64;
};
static_assert(sizeof(ProbeRecord) == 80 && std::is_trivial_v<ProbeRecord> &&
              std::is_standard_layout_v<ProbeRecord>);

// ISA leaf IDs are ABI bit positions. Diagnostics have no capability bit.
enum Leaf58 : uint32_t {
    NEON, DOT, I8MM, ARM_BF16, ARM_FP16, SME_BASE, SME2, B16F32, F16F32, I8I32,
    B16B16, F16F16, LUTI2, LUTI4,
    AVX2 = 16, FMA, AVX512F, AVX512BW, VNNI, X86_BF16, VBMI, AMX_TILE,
    AMX_INT8, AMX_BF16, AVX512VL, AVX512DQ, F16C, AVX512FP16,
    TIMING_SME, TIMING_AMX
};
struct LeafSpec58 {
    Leaf58 id;
    const char* name;
    constexpr uint64_t bit() const noexcept { return id < TIMING_SME ? UINT64_C(1) << id : 0; }
};

#define LEAF58(name) {name, #name}
inline constexpr LeafSpec58 kLeaves58[] = {
#ifdef CPU58_HAS_NEON
    LEAF58(NEON),
#endif
#ifdef CPU58_HAS_DOT
    LEAF58(DOT),
#endif
#ifdef CPU58_HAS_I8MM
    LEAF58(I8MM),
#endif
#ifdef CPU58_HAS_ARM_BF16
    LEAF58(ARM_BF16),
#endif
#ifdef CPU58_HAS_ARM_FP16
    LEAF58(ARM_FP16),
#endif
#ifdef CPU58_HAS_SME2_ASM
    LEAF58(SME_BASE), LEAF58(SME2), LEAF58(B16F32), LEAF58(F16F32), LEAF58(I8I32),
    LEAF58(B16B16), LEAF58(F16F16), LEAF58(LUTI2), LEAF58(LUTI4), LEAF58(TIMING_SME),
#endif
#ifdef CPU58_HAS_AVX2
    LEAF58(AVX2),
#endif
#ifdef CPU58_HAS_FMA
    LEAF58(FMA),
#endif
#ifdef CPU58_HAS_F16C
    LEAF58(F16C),
#endif
#ifdef CPU58_HAS_AVX512F
    LEAF58(AVX512F),
#endif
#ifdef CPU58_HAS_AVX512BW
    LEAF58(AVX512BW),
#endif
#ifdef CPU58_HAS_AVX512VL
    LEAF58(AVX512VL),
#endif
#ifdef CPU58_HAS_AVX512DQ
    LEAF58(AVX512DQ),
#endif
#ifdef CPU58_HAS_AVX512FP16
    LEAF58(AVX512FP16),
#endif
#ifdef CPU58_HAS_VNNI
    LEAF58(VNNI),
#endif
#ifdef CPU58_HAS_X86_BF16
    LEAF58(X86_BF16),
#endif
#ifdef CPU58_HAS_VBMI
    LEAF58(VBMI),
#endif
#ifdef CPU58_HAS_AMX_TILE
    LEAF58(AMX_TILE), LEAF58(TIMING_AMX),
#endif
#ifdef CPU58_HAS_AMX_INT8
    LEAF58(AMX_INT8),
#endif
#ifdef CPU58_HAS_AMX_BF16
    LEAF58(AMX_BF16),
#endif
    {NEON, nullptr}
};
#undef LEAF58
constexpr size_t kCount58 = sizeof(kLeaves58) / sizeof(LeafSpec58) - 1;

constexpr ProbeRecord failed58(LeafSpec58 leaf) noexcept {
    return {kMagic58, kVersion58, C58_EISA, leaf.id, 0, 0, 0, 0, 0, leaf.bit(), -1, -1, -1, 0};
}

uint64_t c58_reported() noexcept;
bool c58_x86_request_amx_perm(int* error) noexcept;
void c58_resolve(CpuIsaProfile& profile, bool parent_permission) noexcept;
bool c58_spawn(const char* path, const LeafSpec58* leaf, ProbeRecord* records,
               size_t count, uint32_t timeout_ms) noexcept;
bool c58_run_leaf(ProbeRecord& record) noexcept;
uint64_t c58_now_ns() noexcept;
double c58_median_ns(void (*fn)(uint32_t), uint32_t reps) noexcept;
#endif
