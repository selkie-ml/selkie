#ifndef __STDC_WANT_LIB_EXT1__
#define __STDC_WANT_LIB_EXT1__ 1
#endif
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string.h>
#ifndef _WIN32
#pragma GCC visibility push(hidden)
#endif
#include "wipe.h"
#ifndef _WIN32
#pragma GCC visibility pop
#endif
#define CPU58_PLAN_API CPU58_API
#include "cpu58_plans.h"
#include <array>

namespace selkie::cpu58 {
namespace {
constexpr uint32_t magic = 0x43503538, version = 1;

int host_ok(const CpuHost* h) noexcept {
    if (!h || h->abi != CPU58_ABI || h->size < sizeof(CpuHost)) return C58_EABI;
    if (!h->cap || (team(*h) > 1 && !h->parallel)) return C58_EINVAL;
    if (h->profile && (h->profile->abi != CPU58_ABI ||
                       h->profile->size < sizeof(CpuIsaProfile))) return C58_EABI;
    return C58_OK;
}

bool wraps(const void* p, uint64_t n) noexcept {
    return n > UINTPTR_MAX - reinterpret_cast<uintptr_t>(p);
}

// Both ranges have already passed wraps().
bool overlaps(const void* a, uint64_t n, const void* b, uint64_t m) noexcept {
    auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return n && m && x < y + m && y < x + n;
}

int view_ok(const CpuView& v) noexcept {
    constexpr unsigned widths[] = {0, 1, 1, 2, 2, 2, 4, 4, 4, 8};
    if (v.dtype < C58_U8 || v.dtype > C58_U64 || !v.ndim || v.ndim > 4)
        return C58_EINVAL;
    uint64_t bytes = widths[v.dtype];
    for (unsigned i = 0; i < 4; ++i) {
        if (i < v.ndim) {
            if (!mul(bytes, v.dim[i], bytes)) return C58_EOVERFLOW;
        } else if (v.dim[i]) return C58_EINVAL;
    }
    if (v.bytes != bytes || (bytes && (!v.data ||
        reinterpret_cast<uintptr_t>(v.data) % widths[v.dtype]))) return C58_EINVAL;
    return wraps(v.data, bytes) ? C58_EOVERFLOW : C58_OK;
}

int describe(const CpuCall* c, PlanHeader58& h) noexcept {
    if (!c || c->abi != CPU58_ABI || c->size < sizeof(CpuCall)) return C58_EABI;
    if (!c->in || !c->out) return C58_EINVAL;
    unsigned flags = C58_FROZEN, params = 3, inputs, outputs = 1;
    switch (c->op) {
    case C58_MASKED_LINEAR:
        flags |= C58_KN | C58_BLOCK16 | C58_Q4 | C58_FORCE_DENSE;
        params = 4;
        inputs = (c->flags & C58_Q4) ? (c->nin == 5 ? 5 : 4) : 3;
        break;
    case C58_KV_GATHER:
        flags |= C58_PREFETCH;
        params = 5;
        inputs = 3;
        outputs = 2;
        break;
    case C58_DFA_GREEDY: inputs = (c->nin == 5 ? 5 : 4); break;
    case C58_BF16_DICT: flags |= C58_ALLOW_DICT; inputs = 2; break;
    default: return C58_EINVAL;
    }
    if ((c->flags & ~flags) || c->nin != inputs || c->nout != outputs) return C58_EINVAL;
    for (unsigned i = 0; i < 8; ++i) {
        if (i >= params && c->p[i]) return C58_EINVAL;
        if (c->p[i] < 0) return c->op == C58_DFA_GREEDY && i == 2 ? C58_EBOUNDS : C58_EINVAL;
        if (i < params) h.p[i] = c->p[i];
    }
    for (unsigned i = 0; i < inputs; ++i)
        if (int rc = view_ok(c->in[i])) return rc;
    for (unsigned i = 0; i < outputs; ++i) {
        const auto& a = c->out[i];
        if (int rc = view_ok(a)) return rc;
        for (unsigned j = 0; j < inputs + i; ++j) {
            const auto& b = j < inputs ? c->in[j] : c->out[j - inputs];
            if (overlaps(a.data, a.bytes, b.data, b.bytes)) return C58_EINVAL;
        }
    }
    h.magic = magic;
    h.version = version;
    h.op = c->op;
    h.flags = c->flags;
    h.nin = inputs;
    h.dtype = c->in[0].dtype;
    h.plan_bytes = sizeof(h);
    switch (c->op) {
    case C58_MASKED_LINEAR: return size_sparse(*c, h);
    case C58_KV_GATHER: return size_kv(*c, h);
    case C58_DFA_GREEDY: return size_dfa(*c, h);
    default: return size_dict(*c, h);
    }
}

int storage(const void* p, uint64_t n, uint64_t need) noexcept {
    if (n < need) return C58_ESPACE;
    if (n && (!p || reinterpret_cast<uintptr_t>(p) % CPU58_ALIGN)) return C58_EINVAL;
    return wraps(p, n) ? C58_EOVERFLOW : C58_OK;
}

bool meta_wraps(const CpuHost& h, const CpuCall& c) noexcept {
    if (wraps(&h, sizeof(h))) return true;
    if (h.profile && wraps(h.profile, sizeof(*h.profile))) return true;
    if (wraps(&c, sizeof(c))) return true;
    if (c.in && c.nin <= 5 && wraps(c.in, uint64_t(c.nin) * sizeof(CpuView))) return true;
    if (c.out && c.nout <= 2 && wraps(c.out, uint64_t(c.nout) * sizeof(CpuView))) return true;
    return false;
}

bool meta_aliases(const CpuHost& h, const CpuCall& c, const void* p, uint64_t n) noexcept {
    if (overlaps(p, n, &h, sizeof(h))) return true;
    if (h.profile && overlaps(p, n, h.profile, sizeof(*h.profile))) return true;
    if (overlaps(p, n, &c, sizeof(c))) return true;
    if (c.in && c.nin <= 5 && overlaps(p, n, c.in, uint64_t(c.nin) * sizeof(CpuView))) return true;
    if (c.out && c.nout <= 2 && overlaps(p, n, c.out, uint64_t(c.nout) * sizeof(CpuView))) return true;
    return false;
}

bool safe_describe_fail_aliases(const CpuHost& h, const CpuCall* c, const void* p, uint64_t n,
                                bool owned = false) noexcept {
    if (!c) return false;
    if (wraps(&h, sizeof(h)) || (h.profile && wraps(h.profile, sizeof(*h.profile)))) return true;
    if (overlaps(p, n, &h, sizeof(h)) ||
        (h.profile && overlaps(p, n, h.profile, sizeof(*h.profile)))) return true;
    // On incompatible ABI or undersized CpuCall, check only the header span
    // guaranteed to exist and never inspect in/out/nin/nout.
    const uint64_t call_bytes = std::min<uint64_t>(c->size, sizeof(CpuCall));
    if (c->abi != CPU58_ABI || c->size < sizeof(CpuCall))
        return wraps(c, call_bytes) || overlaps(p, n, c, call_bytes);
    if (meta_wraps(h, *c) || meta_aliases(h, *c, p, n)) return true;
    if (c->nin > 5 || c->nout > 2) return true;
    if (c->in && c->nin <= 5) {
        for (unsigned i = 0; i < c->nin; ++i) {
            if (owned && i && (c->op == C58_DFA_GREEDY || c->op == C58_BF16_DICT)) continue;
            const auto& v = c->in[i];
            if (wraps(v.data, v.bytes) || overlaps(p, n, v.data, v.bytes)) return true;
        }
    }
    if (c->out && c->nout <= 2) {
        for (unsigned i = 0; i < c->nout; ++i) {
            const auto& v = c->out[i];
            if (wraps(v.data, v.bytes) || overlaps(p, n, v.data, v.bytes)) return true;
        }
    }
    return false;
}

bool aliases(const CpuHost& h, const CpuCall& c, const void* p, uint64_t n,
             bool owned = false) noexcept {
    if (meta_aliases(h, c, p, n)) return true;
    for (unsigned i = 0; i < c.nin + c.nout; ++i) {
        // Frozen input descriptors may reference the plan itself at run
        // time. Only their shapes are used after preparation.
        if (owned && i && i < c.nin &&
            (c.op == C58_DFA_GREEDY || c.op == C58_BF16_DICT)) continue;
        const auto& v = i < c.nin ? c.in[i] : c.out[i - c.nin];
        if (overlaps(p, n, v.data, v.bytes)) return true;
    }
    return false;
}

uint64_t checksum(PlanHeader58 h) noexcept {
    h.checksum = 0;
    uint64_t value = 14695981039346656037ull;
    for (auto word : std::bit_cast<std::array<uint64_t, sizeof(h) / 8>>(h))
        value = (value ^ word) * 1099511628211ull;
    return value;
}

void reset_sparse(PlanHeader58& h) noexcept {
    if (h.op != C58_MASKED_LINEAR) return;
    h.mode = h.streak = h.used_sparse = 0;
    h.dense_est_ns = h.sparse_est_ns = h.ratio = 0;
    h.checksum = checksum(h);
}

int validate(const CpuHost* host, const void* p, uint64_t n) noexcept {
    if (int rc = host_ok(host)) return rc;
    if (int rc = storage(p, n, sizeof(PlanHeader58))) return rc;
    const auto& h = *static_cast<const PlanHeader58*>(p);
    if (h.magic != magic || h.version != version || h.op < C58_MASKED_LINEAR ||
        h.op > C58_BF16_DICT || h.plan_bytes < sizeof(h) || checksum(h) != h.checksum)
        return C58_EINVAL;
    return n < h.plan_bytes ? C58_ESPACE : C58_OK;
}

int initialize(const CpuHost* host, const CpuCall* c, void* p, uint64_t n,
               bool& safe_to_wipe) noexcept {
    safe_to_wipe = false;
    if (int rc = host_ok(host)) return rc;
    PlanHeader58 layout{};
    if (int rc = describe(c, layout)) {
        if (storage(p, n, 0) == C58_OK &&
            !safe_describe_fail_aliases(*host, c, p, n)) {
            safe_to_wipe = true;
        }
        return rc;
    }
    if (int rc = storage(p, n, layout.plan_bytes)) return rc;
    if (meta_wraps(*host, *c)) return C58_EOVERFLOW;
    if (aliases(*host, *c, p, n)) return C58_EINVAL;
    for (unsigned i = 0; i < c->nout; ++i)
        if (meta_aliases(*host, *c, c->out[i].data, c->out[i].bytes)) return C58_EINVAL;
    safe_to_wipe = true;
    auto& h = *static_cast<PlanHeader58*>(std::memcpy(p, &layout, sizeof(layout)));
    if (h.op == C58_DFA_GREEDY) {
        if (int rc = init_dfa(*c, h)) return rc;
    } else if (h.op == C58_BF16_DICT) {
        if (int rc = init_dict(*c, h)) return rc;
    }
    h.checksum = checksum(h);
    return C58_OK;
}
} // namespace
} // namespace selkie::cpu58

using namespace selkie::cpu58;

extern "C" CPU58_API int32_t cpu58_c_size(const CpuHost* host, const CpuCall* c, uint64_t* n) noexcept {
    if (!n) return C58_EINVAL;
    if (int rc = host_ok(host)) return rc;
    PlanHeader58 h{};
    if (int rc = describe(c, h)) return rc;
    if (meta_wraps(*host, *c)) return C58_EOVERFLOW;
    *n = h.plan_bytes;
    return C58_OK;
}

extern "C" CPU58_API int32_t cpu58_c_init(const CpuHost* host, const CpuCall* c,
                               void* p, uint64_t n) noexcept {
    bool safe_to_wipe = false;
    int rc = initialize(host, c, p, n, safe_to_wipe);
    if (rc && safe_to_wipe && p && n && !wraps(p, n)) {
        int error = secure_erase(p, n);
        if (verify_zero(p, n) || error) return C58_EVERIFY;
    }
    return rc;
}

extern "C" CPU58_API int32_t cpu58_c_work(const CpuHost* host, const void* p, uint64_t n,
                               uint64_t* bytes) noexcept {
    if (!bytes) return C58_EINVAL;
    if (int rc = validate(host, p, n)) return rc;
    *bytes = static_cast<const PlanHeader58*>(p)->work_bytes;
    return C58_OK;
}

extern "C" CPU58_API int32_t cpu58_c_run(const CpuHost* host, void* p, uint64_t n,
                              const CpuCall* c, void* work, uint64_t bytes) noexcept {
    if (int rc = validate(host, p, n)) return rc;
    auto& h = *static_cast<PlanHeader58*>(p);
    auto reject = [&](int code, bool may_reset) noexcept {
        if (may_reset) reset_sparse(h);
        return code;
    };
    PlanHeader58 next{};
    if (int rc = describe(c, next)) {
        const bool safe = c && !safe_describe_fail_aliases(*host, c, p, n, true);
        return reject(rc, safe);
    }
    if (meta_wraps(*host, *c)) return reject(C58_EOVERFLOW, false);
    if (aliases(*host, *c, p, n, true)) return reject(C58_EINVAL, false);
    if (next.op != h.op || next.plan_bytes != h.plan_bytes) return reject(C58_EINVAL, true);
    if (h.op != C58_MASKED_LINEAR) {
        if (h.op == C58_DFA_GREEDY) next.p[2] = h.p[2]; // runtime state
        if (next.nin != h.nin || next.flags != h.flags || next.dtype != h.dtype ||
            next.edges != h.edges || next.panel_count != h.panel_count ||
            next.raw_total_bytes != h.raw_total_bytes ||
            !std::equal(next.p, next.p + 5, h.p)) return C58_EINVAL;
    }
    if (int rc = storage(work, bytes, next.work_bytes)) return reject(rc, true);
    if (overlaps(p, n, work, bytes) || aliases(*host, *c, work, bytes))
        return reject(C58_EINVAL, !overlaps(p, n, work, bytes));
    for (unsigned i = 0; i < c->nout; ++i)
        if (meta_aliases(*host, *c, c->out[i].data, c->out[i].bytes))
            return reject(C58_EINVAL, true);
    // Snapshot ABI descriptors before dispatching callbacks across workers.
    CpuView in_snap[5]{}, out_snap[2]{};
    std::copy_n(c->in, c->nin, in_snap);
    std::copy_n(c->out, c->nout, out_snap);
    CpuCall snap = *c;
    snap.in = in_snap;
    snap.out = out_snap;
    int rc;
    switch (h.op) {
    case C58_MASKED_LINEAR:
        next.steps = h.steps;
        next.switch_count = h.switch_count;
        if (next.flags == h.flags && next.nin == h.nin && std::equal(next.p, next.p + 4, h.p))
            next = h;
        rc = run_sparse(*host, snap, next, work);
        if (!rc) h = next;
        else reset_sparse(h);
        break;
    case C58_KV_GATHER: rc = run_kv(*host, snap, h, work); break;
    case C58_DFA_GREEDY: rc = run_dfa(*host, snap, h); break;
    default: rc = run_dict(*host, snap, h); break;
    }
    if (!rc) {
        ++h.steps;
        h.workers = team(*host);
        h.checksum = checksum(h);
    }
    return rc;
}
