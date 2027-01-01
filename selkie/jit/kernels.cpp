#include "abi.h"
#include "generated/linux_aarch64_stencils_gen.hpp"
#include "generated/linux_x86_64_stencils_gen.hpp"
#include "generated/macos_arm64_stencils_gen.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <memory>
#include <vector>

static_assert(sizeof(long) == 8 && std::endian::native == std::endian::little);
static_assert(sizeof(SjHole) == 16 && offsetof(SjHole, addend) == 8);
static_assert(sizeof(SjStencil) == 32 && offsetof(SjStencil, size) == 16);
static_assert(sizeof(SjArgs) == 64 && offsetof(SjArgs, context) == 40 && offsetof(SjArgs, n) == 48);
static_assert(sizeof(SjVariant) == 88 && offsetof(SjVariant, values) == 24);
static_assert(sizeof(SjProbe) == 48 && offsetof(SjProbe, page_size) == 32);

extern "C" {
uint64_t aot_dfa_ranges(const SjArgs*);
uint64_t aot_dfa_bitmask(const SjArgs*);
uint64_t aot_stripped(const SjArgs*);
uint64_t aot_instrumented(const SjArgs*);
uint64_t aot_sparse_packed_dot(const SjArgs*);
uint64_t aot_sparse_packed_matvec(const SjArgs*);
void aot_fused_restricted(const float*, const float*, float*, size_t, const float*);
void aot_fused_restricted_fixed(const float*, const float*, float*, size_t);
}

constexpr float defaults[4] = {1.37f, -0.25f, -4.f, 4.f};

struct SjPlan {
    SjSlot* slot = nullptr;
    uint32_t op = 0;
    size_t nx = 0, ny = 0;
    std::vector<uint32_t> meta;
    std::vector<float> weights;
    float p[4]{};
    std::atomic<uint64_t> calls{0}, hits{0};
};

static uint64_t plain(SjKernel f, const SjArgs* a) { return f(a); }

static uint64_t metered(SjKernel f, const SjArgs* a) {
    auto* plan = static_cast<SjPlan*>(a->context);
    auto hits = f(a);
    plan->hits.fetch_add(hits, std::memory_order_relaxed);
    plan->calls.fetch_add(1, std::memory_order_relaxed);
    return hits;
}

static uint64_t restricted(const SjArgs* a) {
    aot_fused_restricted(a->x, a->rhs, a->out, a->n, a->params);
    return 0;
}

static uint64_t fixed(const SjArgs* a) {
    aot_fused_restricted_fixed(a->x, a->rhs, a->out, a->n);
    return 0;
}

static bool configure(SjPlan& plan, SjVariant& v, const uint32_t* m, size_t nm,
                      const float* w, size_t nw, const float* p, size_t np) {
    v.invoke = plain;
    if (plan.op == SJ_TELEMETRY || plan.op == SJ_FUSED) {
        if (nm || nw || (np && np != 4)) return false;
        std::copy_n(np ? p : defaults, 4, plan.p);
        for (int i = 0; i < 4; ++i) {
            if (!std::isfinite(plan.p[i])) return false;
            v.values[i] = std::bit_cast<uint32_t>(plan.p[i]);
        }
        if (plan.p[2] > plan.p[3]) return false;
        v.aot = plan.op == SJ_TELEMETRY ? aot_stripped :
                std::equal(plan.p, plan.p+4, defaults) ? fixed : restricted;
    } else if (plan.op == SJ_DFA) {
        if (np || nw || nm < 2 || !m[0] || nm != 2 + 2ULL*m[1]) return false;
        plan.nx = m[0];
        v.aot = aot_dfa_ranges;
        v.values[0] = m[1];
        for (size_t i = 2; i < nm; i += 2) {
            if (m[i] >= m[i+1] || m[i+1] > m[0] || (i > 2 && m[i] <= m[i-1])) return false;
            size_t span = m[i+1] - m[i];
            if (i == 2) v.values[1] = span;
            if (span != v.values[1]) v.values[1] = 0;
            plan.ny += span;
        }
    } else if (plan.op == SJ_SPARSE_DOT || plan.op == SJ_SPARSE_MATVEC) {
        if (np || nm < 4 || !m[0] || !m[1] || nm != 3ULL + m[1] + nw || m[2]) return false;
        plan.nx = m[0];
        plan.ny = m[1];
        if (plan.op == SJ_SPARSE_DOT && plan.ny != 1) return false;
        const auto* row = m + 2;
        const auto* col = row + plan.ny + 1;
        if (row[plan.ny] != nw) return false;
        for (size_t j = 0; j < plan.ny; ++j) {
            if (row[j] > row[j+1] || row[j+1] > nw) return false;
            for (size_t k = row[j]; k < row[j+1]; ++k)
                if (col[k] >= plan.nx || (k > row[j] && col[k] <= col[k-1])) return false;
        }
        v.aot = plan.op == SJ_SPARSE_DOT ? aot_sparse_packed_dot : aot_sparse_packed_matvec;
        v.values[0] = plan.op == SJ_SPARSE_DOT ? nw : plan.ny;
        if (nw) plan.weights.assign(w, w+nw);
    } else {
        return false;
    }
    if (nm) plan.meta.assign(m, m+nm);
    return true;
}

static int install(SjPlan& p, SjVariant* pair) {
    if (p.op == SJ_TELEMETRY)
        return sj_create(SJ_ABI_VERSION, sizeof(SjVariant), pair, 2, &p.slot);
    int status = sj_create(SJ_ABI_VERSION, sizeof(SjVariant), nullptr, 0, &p.slot);
    if (status != SJ_OK) return status;
    uint64_t ticket;
    status = sj_publish(p.slot, pair, &ticket);
    if (status != SJ_OK) {
        sj_destroy(p.slot);
        p.slot = nullptr;
    }
    return status;
}

static bool buffer(const void* p, size_t n) {
    auto addr = reinterpret_cast<uintptr_t>(p);
    return !n || (addr && !(addr % 4) && n <= (UINTPTR_MAX - addr) / 4);
}

extern int sj_check_process_valid() noexcept;

int32_t sjb_create(uint32_t op, uint32_t jit, const uint32_t* m, size_t nm, const float* w,
                   size_t nw, const float* params, size_t np, SjPlan** out) try {
    if (sj_check_process_valid() != SJ_OK) return SJ_STALE;
    if (!out || jit > 1 || nw > UINT32_MAX || !buffer(m, nm) || !buffer(w, nw) ||
        !buffer(params, np)) return SJ_INVALID;
    *out = nullptr;
    auto plan = std::make_unique<SjPlan>();
    plan->op = op;
    SjVariant pair[2]{};
    if (!configure(*plan, pair[0], m, nm, w, nw, params, np)) return SJ_INVALID;
    // Dense fragmentation would otherwise require a separate copy per short run.
    if (op == SJ_DFA && !jit && m[1] > plan->nx / 16) {
        std::vector<uint32_t> bits((plan->nx + 31) / 32);
        for (size_t j = 2; j < nm; j += 2)
            for (size_t i = m[j]; i < m[j+1]; ++i) bits[i/32] |= 1u << (i%32);
        plan->meta.swap(bits);
        pair[0].aot = aot_dfa_bitmask;
    }
    pair[1] = pair[0];
    pair[1].aot = aot_instrumented;
    pair[1].invoke = metered;
#if (defined(__linux__) && defined(__aarch64__)) || defined(SJ_HAS_GENERATED_STENCILS)
    if (jit) {
        using namespace sj_generated;
        const SjStencil* images[] = {nullptr, &dfa_ranges_loop, &fused_f32_loop, &fused_f32_loop,
                                     &sparse_dot_loop, &sparse_matvec_loop};
        pair[0].stencil = images[op];
        pair[1].stencil = &fused_f32_nan_loop;
    }
#endif
    int status = install(*plan, pair);
    if (jit && (status == SJ_UNAVAILABLE || status == SJ_CAPACITY)) {
        pair[0].stencil = pair[1].stencil = nullptr;
        status = install(*plan, pair);
    }
    if (status == SJ_OK) *out = plan.release();
    return status;
} catch (const std::bad_alloc&) {
    return SJ_CAPACITY;
} catch (...) {
    return SJ_INTERNAL;
}

static bool overlap(const float* a, size_t n, const float* b, size_t m) {
    auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return n && m && x < y + 4*m && y < x + 4*n;
}

int32_t sjb_run(SjPlan* p, const float* x, size_t nx, const float* r, size_t nr,
                float* y, size_t ny, uint64_t* ticket) {
    if (!p || !ticket || !nx || !buffer(x, nx) || !buffer(r, nr) || !buffer(y, ny))
        return SJ_INVALID;
    SjArgs a{x, r, y, p->meta.data(), p->p, p, nx, p->ny};
    if (p->op == SJ_TELEMETRY || p->op == SJ_FUSED) {
        if (nx != nr || nx != ny) return SJ_INVALID;
        if (overlap(x, nx, y, ny) || overlap(r, nr, y, ny) || overlap(x, nx, r, nr)) {
            if ((x != y && overlap(x, nx, y, ny)) || (r != y && overlap(r, nr, y, ny)) ||
                (x != r && overlap(x, nx, r, nr))) return SJ_INVALID;
            if (p->op == SJ_FUSED) {
                if (sj_check_process_valid() != SJ_OK) return SJ_STALE;
                aot_stripped(&a);
                *ticket = 0;
                return SJ_OK;
            }
        }
    } else {
        if (nx != p->nx || ny != p->ny || nr || overlap(x, nx, y, ny)) return SJ_INVALID;
        a.rhs = p->weights.data();
        if (!ny) {
            if (sj_check_process_valid() != SJ_OK) return SJ_STALE;
            *ticket = 0;
            return SJ_OK;
        }
    }
    uint64_t result;
    return sj_call(p->slot, &a, &result, ticket);
}

int32_t sjb_toggle(SjPlan* p, uint32_t enabled, uint64_t* ticket) {
    if (sj_check_process_valid() != SJ_OK) return SJ_STALE;
    if (!p || p->op != SJ_TELEMETRY || enabled > 1 || !ticket) return SJ_INVALID;
    return sj_select(p->slot, enabled, ticket);
}

int32_t sjb_drained(SjPlan* p, uint64_t ticket) {
    if (sj_check_process_valid() != SJ_OK) return SJ_STALE;
    return p ? sj_drained(p->slot, ticket) : SJ_INVALID;
}

int32_t sjb_counts(SjPlan* p, uint64_t* calls, uint64_t* hits) {
    if (sj_check_process_valid() != SJ_OK) return SJ_STALE;
    if (!p || p->op != SJ_TELEMETRY || !calls || !hits) return SJ_INVALID;
    *calls = p->calls.load(std::memory_order_acquire);
    *hits = p->hits.load(std::memory_order_acquire);
    return SJ_OK;
}

int32_t sjb_destroy(SjPlan* p) {
    if (sj_check_process_valid() != SJ_OK) return SJ_STALE;
    if (!p) return SJ_INVALID;
    int status = sj_destroy(p->slot);
    if (status == SJ_OK) delete p;
    return status;
}
