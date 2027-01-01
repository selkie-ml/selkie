#include "slot.hpp"
#include <algorithm>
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
    bool occupied[sj::Arena::count]{};
    unsigned available = 0;

    Pool() {
        SjProbe p;
        if (arena.create(p)) available = sj::Arena::count;
    }
    int reserve(SjSlot &s, unsigned count) {
        if (!arena.rw) return s.fixed ? SJ_UNAVAILABLE : SJ_OK;
        std::lock_guard lock(mutex);
        if (count <= s.reserved) return SJ_OK;
        if (available < count - s.reserved) return SJ_CAPACITY;
        s.arena = &arena;
        for (unsigned i = sj::Arena::count; s.reserved < count;) {
            if (occupied[--i]) continue;
            occupied[i] = true;
            --available;
            s.slices[s.reserved++] = i;
        }
        return SJ_OK;
    }
    void release(SjSlot &s) {
        std::lock_guard lock(mutex);
        while (s.reserved) {
            occupied[s.slices[--s.reserved]] = false;
            ++available;
        }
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

namespace sj {
// Immutable images share the fixed-slot allocator. No executable alias is
// exposed until all writes and instruction cache maintenance have completed.
SjKernel publish_extent(const uint32_t *words, size_t used, size_t &offset) {
    auto &p = pool();
    std::lock_guard lock(p.mutex);
    if (!used || used > Arena::bytes || !p.arena.rw) return nullptr;
    unsigned n = (used + SJ_MAX_CODE_BYTES - 1) / SJ_MAX_CODE_BYTES;
    unsigned run = 0;
    for (unsigned i = 0; i < Arena::count; ++i) {
        run = p.occupied[i] ? 0 : run + 1;
        if (run != n) continue;
        unsigned first = i + 1 - n;
        offset = size_t(first) * SJ_MAX_CODE_BYTES;
        if (!p.arena.write(offset, words, used)) return nullptr;
        p.arena.synchronize(offset, used);
#if defined(__linux__) && defined(__aarch64__)
        // The RW/RX alias maintenance above must precede the compiler hook.
        auto *entry = reinterpret_cast<char *>(p.arena.rx + offset);
        __builtin___clear_cache(entry, entry + used);
#endif
        std::fill_n(p.occupied + first, n, true);
        p.available -= n;
        return reinterpret_cast<SjKernel>(p.arena.rx + offset);
    }
    return nullptr;
}

bool release_extent(size_t offset, size_t used) {
    auto &p = pool();
    std::lock_guard lock(p.mutex);
    static constexpr uint8_t zero[SJ_MAX_CODE_BYTES]{};
    if (!used || used > Arena::bytes || offset % sizeof zero != 0) return false;
    unsigned first = unsigned(offset / sizeof zero);
    unsigned n = unsigned((used + sizeof zero - 1) / sizeof zero);
    if (!n || first > Arena::count || n > Arena::count - first) return false;
    for (unsigned i = 0; i < n; ++i)
        if (!p.arena.write(offset + i * sizeof zero, zero, sizeof zero)) return false;
    p.arena.synchronize(offset, n * sizeof zero);
    std::fill_n(p.occupied + first, n, false);
    p.available += n;
    return true;
}
} // namespace sj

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
