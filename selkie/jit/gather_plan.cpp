#include "arena.hpp"
#include <cmath>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_set>
#include <vector>

int sj_check_process_valid() noexcept;
namespace sj {
SjKernel publish_extent(const uint32_t *, size_t, size_t &);
bool release_extent(size_t, size_t);
}

struct SjGatherPlan {
    std::vector<uint32_t> ids;
    size_t blocks, width, offset = 0, used = 0;
    uint64_t ticket;
    SjKernel kernel = nullptr;
};

namespace {
// A shared lease spans the RX call. Retirement takes an exclusive lease before
// scrubbing. Look up the handle before dereferencing it, even on the info path.
std::shared_mutex leases;
std::unordered_set<SjGatherPlan *> live;
uint64_t generation = 0;

#if defined(__aarch64__)
std::vector<uint32_t> emit(const std::vector<uint32_t> &ids, size_t bytes) {
    std::vector<uint32_t> code;
    code.reserve(bytes / 4);
    code.insert(code.end(), {
        0xD503245F, // BTI c
        0xa9400801, // ldp x1,x2,[x0]  (x, rhs)
        0xf9400803, // ldr x3,[x0,#16] (out)
        0x4f000400, 0x4f000401  // movi v0.4s / v1.4s,#0
    });
    auto immediate = [&](uint32_t reg, uint32_t value) {
        code.push_back(0x52800000 | ((value & 65535) << 5) | reg);
        code.push_back(0x72a00000 | ((value >> 16) << 5) | reg);
    };
    for (uint32_t id : ids) {
        immediate(4, id);
        code.push_back(0x8b041c44); // add x4,x2,x4,lsl #7
        for (unsigned j = 0; j < 4; ++j) {
            code.push_back(0xacc11424); // ldp q4,q5,[x1],#32
            code.push_back(0xacc11c86); // ldp q6,q7,[x4],#32
            code.push_back(0x4e26cc80); // fmla v0.4s,v4.4s,v6.4s
            code.push_back(0x4e27cca1); // fmla v1.4s,v5.4s,v7.4s
        }
    }
    code.insert(code.end(), {0x4e21d400, 0x6e20d400, 0x7e30d800, 0xbd000060});
    immediate(0, uint32_t(ids.size()));
    code.push_back(0xd65f03c0); // ret
    return code;
}
#endif

float reduce(const SjGatherPlan &p, const SjArgs &a) {
    float lanes[8]{};
    const float *x = a.x;
    for (auto id : p.ids) {
        const float *y = a.rhs + size_t(id) * p.width;
        for (size_t j = 0; j < p.width; ++j)
            lanes[j % 8] = std::fma(*x++, y[j], lanes[j % 8]);
    }
    for (int i = 0; i < 4; ++i) lanes[i] += lanes[i + 4];
    return (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
}

int32_t create(uint32_t abi, const uint32_t *ids, size_t count, size_t blocks,
               uint32_t bytes, size_t budget, SjGatherPlan **out, bool jit) try {
    if (!out) return SJ_INVALID;
    *out = nullptr;
    if (sj_check_process_valid() != SJ_OK) return SJ_STALE;
    if (abi != SJ_ABI_VERSION || !ids || uintptr_t(ids) % 4 || !count || !blocks ||
        !bytes || bytes % 4 || blocks > PTRDIFF_MAX / bytes || count > PTRDIFF_MAX / bytes ||
        count > (SIZE_MAX - 48) / 76 || count > UINT32_MAX) return SJ_INVALID;
    // Five entry words, nineteen per block, seven exit words.
    const size_t used = 48 + count * 76;
    if (used > budget) return SJ_CAPACITY;
    for (size_t i = 0; i < count; ++i) if (ids[i] >= blocks) return SJ_INVALID;
    auto plan = std::make_unique<SjGatherPlan>();
    plan->ids.assign(ids, ids + count);
    plan->blocks = blocks;
    plan->width = bytes / 4;
    std::vector<uint32_t> code;
#if defined(__aarch64__)
    if (jit && bytes == 128 && used <= sj::Arena::bytes) {
        code = emit(plan->ids, used);
        if (code.size() * 4 != used || code.front() != 0xD503245F) return SJ_INTERNAL;
    }
#else
    (void)jit;
#endif
    std::unique_lock lock(leases);
    if (generation == UINT64_MAX) return SJ_OVERFLOW;
    plan->ticket = ++generation;
    live.insert(plan.get());
    try {
        if (!code.empty()) plan->kernel = sj::publish_extent(code.data(), used, plan->offset);
    } catch (...) {
        live.erase(plan.get());
        throw;
    }
    if (plan->kernel) plan->used = used;
    *out = plan.release();
    return SJ_OK;
} catch (...) { return SJ_INTERNAL; }

bool valid_buffer(const float *ptr, size_t size, uintptr_t dst) {
    uintptr_t start = uintptr_t(ptr);
    return start && !(start % 4) && size <= UINTPTR_MAX - start &&
           (dst < start || dst >= start + size);
}
} // namespace

int32_t sjg_create(uint32_t abi, const uint32_t *ids, size_t count, size_t blocks,
                   uint32_t bytes, size_t budget, SjGatherPlan **out) {
    return create(abi, ids, count, blocks, bytes, budget, out, true);
}
int32_t sjg_create_aot(uint32_t abi, const uint32_t *ids, size_t count, size_t blocks,
                       uint32_t bytes, SjGatherPlan **out) {
    return create(abi, ids, count, blocks, bytes, SIZE_MAX, out, false);
}
int32_t sjg_info(SjGatherPlan *p, size_t *bytes, uint32_t *jit) try {
    if (sj_check_process_valid() != SJ_OK) return SJ_STALE;
    std::shared_lock lock(leases);
    if (!bytes || !jit || !live.contains(p)) return SJ_INVALID;
    *bytes = p->used;
    *jit = p->kernel != nullptr;
    return SJ_OK;
} catch (...) { return SJ_INTERNAL; }

int32_t sjg_run(SjGatherPlan *p, const SjArgs *a, uint64_t *result, uint64_t *ticket) try {
    if (sj_check_process_valid() != SJ_OK) return SJ_STALE;
    std::shared_lock lock(leases);
    if (!live.contains(p) || !result || !ticket || !a || !a->out || uintptr_t(a->out) % 4 ||
        !valid_buffer(a->x, p->ids.size() * p->width * 4, uintptr_t(a->out)) ||
        !valid_buffer(a->rhs, p->blocks * p->width * 4, uintptr_t(a->out))) return SJ_INVALID;
    if (p->kernel) {
#if defined(__aarch64__)
        asm volatile("isb" ::: "memory");
#endif
        *result = p->kernel(a);
    } else {
        *a->out = reduce(*p, *a);
        *result = p->ids.size();
    }
    *ticket = p->ticket;
    return SJ_OK;
} catch (...) { return SJ_INTERNAL; }

int32_t sjg_destroy(SjGatherPlan *p) try {
    if (sj_check_process_valid() != SJ_OK) return SJ_STALE;
    std::unique_lock lock(leases);
    if (!live.contains(p)) return SJ_INVALID;
    if (p->kernel && !sj::release_extent(p->offset, p->used)) return SJ_BUSY;
    live.erase(p);
    delete p;
    return SJ_OK;
} catch (...) { return SJ_INTERNAL; }
