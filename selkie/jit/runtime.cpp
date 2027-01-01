#include "slot.hpp"
#include <bit>
#include <memory>
#include <mutex>

static_assert(sizeof(long) == 8 && sizeof(void *) == 8 && std::endian::native == std::endian::little);
static_assert(sizeof(SjHole) == 16 && offsetof(SjHole, addend) == 8);
static_assert(sizeof(SjStencil) == 32 && offsetof(SjStencil, size) == 16 && offsetof(SjStencil, flags) == 28);
static_assert(sizeof(SjArgs) == 64 && offsetof(SjArgs, context) == 40 && offsetof(SjArgs, n) == 48);
static_assert(sizeof(SjVariant) == 88 && offsetof(SjVariant, invoke) == 16 && offsetof(SjVariant, values) == 24);
static_assert(sizeof(SjProbe) == 48 && offsetof(SjProbe, stage) == 28 && offsetof(SjProbe, features) == 40);

int sj_check_process_valid() noexcept;
struct SjSlot : sj::AtomicJitSlot {};

namespace {
struct Pool {
    sj::Arena arena;
    std::mutex mutex;
    unsigned stack[sj::Arena::count];
    unsigned available = 0;

    Pool() {
        SjProbe p;
        if (arena.create(p)) {
            for (unsigned i = 0; i < sj::Arena::count; ++i) stack[available++] = i;
        }
    }
    int reserve(SjSlot &s, unsigned count) {
        if (!arena.rw) return s.fixed ? SJ_UNAVAILABLE : SJ_OK;
        std::lock_guard lock(mutex);
        if (available < count) return SJ_CAPACITY;
        s.arena = &arena;
        while (s.reserved < count) s.slices[s.reserved++] = stack[--available];
        return SJ_OK;
    }
    void release(SjSlot &s) {
        std::lock_guard lock(mutex);
        while (s.reserved) stack[available++] = s.slices[--s.reserved];
    }
};
Pool &pool() {
    static Pool instance;
    return instance;
}

int reserve_slices(sj::AtomicJitSlot &s, unsigned count) noexcept {
    return pool().reserve(static_cast<SjSlot &>(s), count);
}

std::atomic<uint64_t> next_id{1};

template<class F>
int32_t boundary(F fn) noexcept {
    if (sj_check_process_valid() != SJ_OK) return SJ_STALE;
    try { return fn(); }
    catch (...) { return SJ_INTERNAL; }
}
} // namespace

uint32_t sj_abi_version() {
    return sj_check_process_valid() == SJ_OK ? SJ_ABI_VERSION : uint32_t(SJ_STALE);
}

int32_t sj_create(uint32_t abi, uint32_t variant_size, const SjVariant *fixed,
                  uint32_t nfixed, SjSlot **out) {
    return boundary([&]() -> int {
        if (!out) return SJ_INVALID;
        *out = nullptr;
        if (abi != SJ_ABI_VERSION || variant_size != sizeof(SjVariant) ||
            (nfixed && (nfixed != 2 || !fixed))) return SJ_INVALID;
        const auto id = next_id.fetch_add(1, std::memory_order_relaxed);
        if (id >= (1u << 24)) return SJ_OVERFLOW;
        auto s = std::make_unique<SjSlot>();
        s->slot_id = id;
        s->fixed = nfixed != 0;
        s->reserve_fn = reserve_slices;
        if (nfixed && (fixed[0].stencil || fixed[1].stencil)) {
            int rc = pool().reserve(*s, 2);
            if (rc != SJ_OK) return rc;
        }
        for (unsigned i = 0; i < nfixed; ++i) {
            int rc = s->install(i, fixed[i], sj::pack(s->slot_id, 1, i));
            if (rc != SJ_OK) {
                if (s->reserved) pool().release(*s);
                return rc;
            }
        }
        if (nfixed) {
            s->generation = 1;
            s->published.store(s->entries[0].ticket);
        }
        *out = s.release();
        return SJ_OK;
    });
}

int32_t sj_publish(SjSlot *s, const SjVariant *v, uint64_t *t) {
    return boundary([&] { return s && v && t ? s->update(v, 0, *t) : SJ_INVALID; });
}

int32_t sj_select(SjSlot *s, uint32_t i, uint64_t *t) {
    return boundary([&] { return s && t ? s->update(nullptr, i, *t) : SJ_INVALID; });
}

int32_t sj_call(SjSlot *s, const SjArgs *args, uint64_t *result, uint64_t *t) {
    return boundary([&] { return s && args && result && t ? s->call(args, *result, *t) : SJ_INVALID; });
}

int32_t sj_drained(SjSlot *s, uint64_t t) {
    return boundary([&] { return s ? s->drained(t) : SJ_INVALID; });
}

int32_t sj_destroy(SjSlot *s) {
    return boundary([&] {
        if (!s) return SJ_INVALID;
        // The owner must quiesce new API submissions before disposing of the handle.
        if (!s->begin_retire()) return SJ_BUSY;
        if (s->reserved) pool().release(*s);
        delete s;
        return SJ_OK;
    });
}
