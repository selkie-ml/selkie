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
#ifdef SELKIE_AMX
inline bool amx_ready58(Pools &p, int kind) noexcept {
    int error = 0;
    const bool ready = (kind == 0 || kind == 2) && p.profile.tile == C58_AMX &&
        p.profile.amx_tile_cfg_supported &&
        has58(p.profile.usable,C58_AMX_TILE|C58_AVX512F|C58_AVX512BW|C58_AVX512VL|
              (kind ? C58_AMX_INT8 : C58_AMX_BF16)) && c58_x86_request_amx_perm(&error);
    if (error) p.probe.permission_errno = error;
    return ready;
}
void c58_amx(Micro58 &) noexcept;
void c58_amx_gemm(void *, int, int) noexcept;
void c58_amx_moe_chunk(Moe &, const size_t *, size_t, size_t, size_t, size_t) noexcept;
void c58_amx_release(void *, int, int) noexcept;
#endif

// Pinned, validated operands. No Python objects are accessed by pool workers.
namespace decode58 {
struct Input {
    const void *data = nullptr;
    char format = 0;
    double at(size_t i) const noexcept;
};
struct Rows {
    const void *x;
    void *out;
    size_t rows, width;
};
struct Norm {
    Rows a;
    Input weight;
    double eps, offset;
    bool center;
};
struct Rope {
    Rows a;
    Input pos, freq;
    size_t time, heads, dim;
    double amp;
    bool paired, interleaved;
};
struct Commit {
    uint8_t *ring;
    const uint8_t *added;
    uint8_t *out;
    size_t cap, batch, time, bytes, pos;
};
struct Pointwise {
    Rows a;
    const void *b;
    size_t stride;
    int kind;
    double p, q;
};
struct Selection {
    Rows a;
    int64_t *ids;
    size_t k;
    bool largest;
};
struct Softmax {
    Rows a;
    bool safe;
    double *scratch = nullptr;
    size_t stride = 0;
};
struct Attention {
    const void *q, *k, *v, *uv;
    void *out;
    Input sinks;
    size_t batch, time, heads, dim, kv_heads, length, context, dv;
    size_t pos, window, cap;
    double scale, softcap;
    bool causal, ring, mla;
    double *scratch = nullptr;
    size_t stride = 0;
};
void commit(void *, int, int) noexcept;
template<class T, class Job> void execute(void *, int, int) noexcept;
} // namespace decode58
