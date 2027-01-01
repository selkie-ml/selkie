#pragma once
#include "wipe.h"
#include "hot_pool.h"
#include <cmath>

inline std::atomic<bool> g_quarantined{false};
inline bool erase58(void *p, size_t bytes) noexcept {
    const int error = secure_erase(p, bytes);
    const auto nz = verify_zero(p, bytes);
    if (error || nz) g_quarantined.store(true, std::memory_order_release);
    return !error && !nz;
}

// The caller owns submit throughout c_init/c_run. No locks or Python calls
// inside callbacks. Reject recursion before even reading mutable pool state.
template<bool Full>
inline int32_t parallel58(void *ctx, CpuTask task, void *arg, uint32_t w) noexcept {
    if (HotPool::busy()) return C58_EBUSY;
    if (!ctx || !task || !w) return C58_EINVAL;
    auto &pool = *static_cast<Pools *>(ctx);
    if (w > uint32_t(pool.cap(Full))) return C58_EINVAL;
    if (g_quarantined.load()) return C58_EQUARANTINE;
    try { return pool.select(w,Full).dispatch(task,arg,w); }
    catch (...) { return C58_ESPACE; }
}
inline CpuHost host58(Pools &p, uint32_t requested, bool full = false) noexcept {
    return {CPU58_ABI, sizeof(CpuHost), uint32_t(p.cap(full)), requested, &p.profile, &p,
            full ? parallel58<true> : parallel58<false>};
}

inline bool has58(uint64_t mask, uint64_t need) noexcept { return (mask & need) == need; }
inline void record58(Pools &p, int op, int kernel, int contract, int w,
                     uint64_t start, uint64_t traffic, const char *reason = nullptr,
                     int64_t scan = -1, int64_t pack = -1) noexcept {
    p.stats = {op, kernel, contract, w == 1 ? C58_LOCAL :
               w <= int(p.profile.fast_cap) ? C58_CLUSTER : C58_WIDE,
               w, int64_t(timestamp_ns() - start), pack, scan, traffic, reason};
}
void cpu58_ordered_arm(void *, int, int) noexcept;
void cpu58_ordered_avx2(void *, int, int) noexcept;
void cpu58_ordered_avx512(void *, int, int) noexcept;
Task arm_dot58(uint64_t, int, size_t) noexcept;
Task x86_dot58(uint64_t, int) noexcept;
using DotA8 = int (*)(const int8_t *, const uint8_t *, int &) noexcept;
int arm_a8(const int8_t *, const uint8_t *, int &) noexcept;
int x86_a8(const int8_t *, const uint8_t *, int &) noexcept;
float parameter58(const void *, size_t, char) noexcept;
using Project58 = void (*)(Moe &, size_t, size_t, size_t) noexcept;
void portable_range58(Moe &, size_t, size_t, size_t) noexcept;
void neon_range58(Moe &, size_t, size_t, size_t) noexcept;
void ragged58(Pools &, Moe &, int, bool, int);

struct alignas(64) MicroScratch {
    alignas(64) uint32_t down[32*32];
    alignas(64) uint16_t mid[32*32];
    alignas(64) uint8_t rows[16*64];
    alignas(64) uint8_t weights[16*64];
    alignas(64) uint32_t tail[16*16];
};
struct Micro58 {
    Gemm g;
    const void *up;
    int32_t *ids;
    MicroScratch *scratch;
    bool resident;
};
inline void top8_58(const float *scores, int32_t *ids, size_t rows) noexcept {
    for (size_t r = 0; r < rows; ++r, scores += 64, ids += 8) {
        for (int i = 0; i < 64; ++i) {
            int j = std::min(i, 8);
            while (j && scores[i] > scores[ids[j-1]]) {
                if (j < 8) ids[j] = ids[j-1];
                --j;
            }
            if (j < 8) ids[j] = i;
        }
    }
}
extern "C" void c58_sme_micro(Micro58 *) noexcept;
void c58_amx(Micro58 &) noexcept;
void c58_amx_release(void *, int, int) noexcept;
