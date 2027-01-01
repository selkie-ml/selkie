#include "cpu58_plans.h"
#ifdef _WIN32
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif
#endif

namespace selkie::cpu58 {
int size_kv(const CpuCall& c, PlanHeader58& h) noexcept {
    const auto [t, d, p, l, ahead] = h.p;
    if (!t || !d || !p || (h.dtype != C58_F32 && h.dtype != C58_BF16))
        return C58_EINVAL;
    uint64_t rows;
    if (!mul(l, p, rows) || !add(rows, t % p, rows)) return C58_EOVERFLOW;
    if (!rows || !shape(c.in[2], C58_I32, {l})) return C58_EINVAL;
    for (int i = 0; i < 2; ++i)
        if (!shape(c.in[i], h.dtype, {t, d}) || !shape(c.out[i], h.dtype, {rows, d}))
            return C58_EINVAL;
    if (!mul(ceil_div(c.in[2].bytes, CPU58_ALIGN), CPU58_ALIGN, h.work_bytes))
        return C58_EOVERFLOW;
    return C58_OK;
}

namespace {
inline void prefetch(const void* p) noexcept {
#if defined(__aarch64__)
    __asm__ volatile("prfm pldl1keep, [%0]" :: "r"(p));
#elif defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#elif defined(__x86_64__)
    __asm__ volatile("prefetcht0 (%0)" :: "r"(p));
#else
    (void)p;
#endif
}

struct Gather {
    const CpuCall& call;
    const int32_t* ids;
    uint64_t row_bytes, page, count, tail, ahead;
};

void gather(void* data, int id, int workers) noexcept {
    const auto& g = *static_cast<Gather*>(data);
    const auto end = split(g.count, id + 1, workers);
    for (uint64_t i = split(g.count, id, workers); i < end; ++i) {
        const uint64_t bytes = g.page * g.row_bytes;
        for (int j = 0; j < 2; ++j) {
            auto src = static_cast<const uint8_t*>(g.call.in[j].data);
            auto dst = static_cast<uint8_t*>(g.call.out[j].data);
            if (g.ahead && g.ahead < g.count - i)
                prefetch(src + g.ids[i + g.ahead] * bytes);
            std::memcpy(dst + i * bytes, src + g.ids[i] * bytes, bytes);
        }
    }
    if (id == workers - 1 && g.tail) {
        const auto bytes = g.tail * g.row_bytes;
        for (int j = 0; j < 2; ++j) {
            const auto& src = g.call.in[j];
            const auto& dst = g.call.out[j];
            std::memcpy(static_cast<uint8_t*>(dst.data) + (dst.bytes - bytes),
                        static_cast<const uint8_t*>(src.data) + (src.bytes - bytes), bytes);
        }
    }
}
} // namespace

int run_kv(const CpuHost& host, const CpuCall& c, PlanHeader58& h, void* work) noexcept {
    const auto [t, d, p, l, ahead] = h.p;
    if (l) std::memcpy(work, c.in[2].data, c.in[2].bytes);
    const auto ids = static_cast<const int32_t*>(work);
    for (uint64_t i = 0; i < l; ++i)
        if (ids[i] < 0 || uint64_t(ids[i]) >= t / p) return C58_EBOUNDS;
    Gather g{c, ids, c.in[0].bytes / t, p, l, t % p, c.flags & C58_PREFETCH ? ahead : 0};
    return dispatch(host, gather, &g);
}
} // namespace selkie::cpu58
