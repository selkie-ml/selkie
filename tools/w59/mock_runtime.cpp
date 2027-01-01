// Test-only AOT dispatch. No executable storage and no native feasibility claim.
#include "mock_abi.h"
#include <atomic>
#include <new>
#include <unistd.h>

struct SjSlot {
    bool fixed;
    SjVariant pair[2]{};
    // Low bit selects the bank. Every publication advances the generation.
    std::atomic<uint64_t> current{0}, pins[128]{};
    std::atomic_flag writer{};
};
static_assert(std::atomic<uint64_t>::is_always_lock_free);

uint32_t sj_abi_version() { return SJ_ABI_VERSION; }

int32_t sj_probe_all(SjProbe* out) {
    if (!out) return SJ_INVALID;
    *out = {};
    out->abi = SJ_ABI_VERSION;
    out->size = sizeof(SjProbe);
    out->page_size = sysconf(_SC_PAGESIZE);
    return SJ_UNAVAILABLE;
}

static bool valid(const SjVariant& v) { return v.aot && v.invoke; }

int32_t sj_create(uint32_t abi, uint32_t size, const SjVariant* fixed, uint32_t n, SjSlot** out) {
    if (!out || abi != SJ_ABI_VERSION || size != sizeof(SjVariant) ||
        (n && (n != 2 || !fixed || !valid(fixed[0]) || !valid(fixed[1])))) return SJ_INVALID;
    auto* s = new (std::nothrow) SjSlot{};
    if (!s) return SJ_CAPACITY;
    s->fixed = n != 0;
    if (n) {
        s->pair[0] = fixed[0];
        s->pair[1] = fixed[1];
        s->current = 2;
    }
    *out = s;
    return SJ_OK;
}

int32_t sj_select(SjSlot* s, uint32_t index, uint64_t* ticket) {
    if (!s || !s->fixed || index > 1 || !ticket) return SJ_INVALID;
    uint64_t prev = s->current.load();
    for (;;) {
        if (prev >= UINT64_MAX - 1) return SJ_OVERFLOW;
        uint64_t next = (prev & ~1ULL) + 2 + index;
        if (s->current.compare_exchange_weak(prev, next)) {
            *ticket = next;
            return SJ_OK;
        }
    }
}

int32_t sj_publish(SjSlot* s, const SjVariant* v, uint64_t* ticket) {
    if (!s || s->fixed || !v || !valid(*v) || !ticket) return SJ_INVALID;
    if (s->writer.test_and_set()) return SJ_BUSY;
    struct Unlock {
        SjSlot* slot;
        ~Unlock() { slot->writer.clear(); }
    } guard{s};
    auto prev = s->current.load();
    if (prev >= UINT64_MAX - 1) return SJ_OVERFLOW;
    unsigned bank = 1 - (prev & 1);
    for (auto& pin : s->pins) {
        auto t = pin.load();
        if (t && (t & 1) == bank) return SJ_BUSY;
    }
    s->pair[bank] = *v;
    s->current = *ticket = (prev & ~1ULL) + 2 + bank;
    return SJ_OK;
}

int32_t sj_call(SjSlot* s, const SjArgs* a, uint64_t* result, uint64_t* ticket) {
    if (!s || !a || !result || !ticket) return SJ_INVALID;
    // SC announce then revalidate before reading either descriptor. A stale
    // announcement cannot start execution even if its bank has been reused.
    for (auto& pin : s->pins) {
        uint64_t t = s->current.load(), free = 0;
        if (!t) return SJ_UNAVAILABLE;
        if (!pin.compare_exchange_strong(free, t)) continue;
        while (t != s->current.load()) pin = t = s->current.load();
        const auto& v = s->pair[t & 1];
        *result = v.invoke(v.aot, a);
        *ticket = t;
        pin = 0;
        return SJ_OK;
    }
    return SJ_CAPACITY;
}

int32_t sj_drained(SjSlot* s, uint64_t ticket) {
    if (!s || !ticket || ticket > s->current.load()) return SJ_INVALID;
    for (auto& pin : s->pins) {
        auto t = pin.load();
        if (t && t < ticket) return SJ_PENDING;
    }
    return SJ_OK;
}

int32_t sj_destroy(SjSlot* s) {
    if (!s) return SJ_INVALID;
    if (s->writer.test()) return SJ_BUSY;
    for (auto& pin : s->pins) if (pin.load()) return SJ_BUSY;
    delete s;
    return SJ_OK;
}
