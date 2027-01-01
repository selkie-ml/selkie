#pragma once
#include "cpu58_abi.h"
#include <algorithm>
#include <bit>
#include <cstring>
#include <initializer_list>
#include <type_traits>

#pragma GCC visibility push(hidden)
namespace selkie::cpu58 {

// Native-endian POD mirror in cpu58_ops.py. No pointer survives a call.
// Offset 0: identity, 32: byte counts and checksum, 56: op parameters,
// 96: selector costs, 160: counters. The checksum covers all 256 bytes
// with the checksum field zeroed. Plan and scratch require exclusive use.
struct PlanHeader58 {
    uint32_t magic, version, op, flags, nin, dtype, workers, locality_class;
    uint64_t plan_bytes, work_bytes, checksum, p[5];
    double dense_est_ns, sparse_est_ns, ratio, last_row_density, last_union_density,
           ns_per_unit, threshold, sync_ns;
    uint64_t mode, streak, steps, used_sparse, switch_count, last_active_blocks,
             raw_total_bytes, compressed_total_bytes, panel_count, escape_count,
             edges, scanned;
};
static_assert(sizeof(PlanHeader58) == 256 && std::is_trivial_v<PlanHeader58> &&
              std::is_standard_layout_v<PlanHeader58>);

// Dictionary descriptors follow the header. All offsets are plan-relative.
struct Panel58 {
    uint64_t offset, bytes, escapes;
    uint32_t mode, cols;
};
static_assert(sizeof(Panel58) == 32);

inline uint64_t ceil_div(uint64_t n, uint64_t d) noexcept {
    return n / d + (n % d != 0);
}
inline bool add(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    return !__builtin_add_overflow(a, b, &out);
}
inline bool mul(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    return !__builtin_mul_overflow(a, b, &out);
}
inline bool shape(const CpuView& v, uint32_t type,
                  std::initializer_list<uint64_t> dims) noexcept {
    return v.dtype == type && v.ndim == dims.size() &&
           std::equal(dims.begin(), dims.end(), v.dim);
}
inline float widen(uint16_t bits) noexcept {
    return std::bit_cast<float>(uint32_t(bits) << 16);
}
inline uint32_t team(const CpuHost& h) noexcept {
    return std::min({h.cap, h.requested ? h.requested : h.cap, CPU58_MAX_TEAM});
}
inline int dispatch(const CpuHost& h, CpuTask task, void* ctx) noexcept {
    if (team(h) > 1) return h.parallel(h.ctx, task, ctx, team(h));
    task(ctx, 0, 1);
    return C58_OK;
}
inline uint64_t split(uint64_t n, int i, int count) noexcept {
    return n / count * i + std::min<uint64_t>(i, n % count);
}

int size_sparse(const CpuCall&, PlanHeader58&) noexcept;
int size_kv(const CpuCall&, PlanHeader58&) noexcept;
int size_dfa(const CpuCall&, PlanHeader58&) noexcept;
int size_dict(const CpuCall&, PlanHeader58&) noexcept;
int init_dfa(const CpuCall&, PlanHeader58&) noexcept;
int init_dict(const CpuCall&, PlanHeader58&) noexcept;
int run_sparse(const CpuHost&, const CpuCall&, PlanHeader58&, void*) noexcept;
int run_kv(const CpuHost&, const CpuCall&, PlanHeader58&, void*) noexcept;
int run_dfa(const CpuHost&, const CpuCall&, PlanHeader58&) noexcept;
int run_dict(const CpuHost&, const CpuCall&, PlanHeader58&) noexcept;
} // namespace selkie::cpu58
#pragma GCC visibility pop
