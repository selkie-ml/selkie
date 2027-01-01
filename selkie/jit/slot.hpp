#pragma once
#include "arena.hpp"
#include "stitch.hpp"
#include <atomic>
#include <cstdint>
#if defined(__x86_64__)
#include <cpuid.h>
#endif

namespace sj {
constexpr unsigned R = 62;
constexpr unsigned K = 64;
static_assert(K == R + 2);
static_assert(std::atomic<uint64_t>::is_always_lock_free);
static_assert(std::atomic<bool>::is_always_lock_free);
static_assert(std::atomic<void *>::is_always_lock_free);

constexpr uint64_t generation_limit = 1ULL << 34;
constexpr unsigned ticket_index(uint64_t t) { return t & 63; }
constexpr uint64_t ticket_gen(uint64_t t) { return (t >> 6) & (generation_limit - 1); }
constexpr unsigned ticket_slot_id(uint64_t t) { return t >> 40; }
constexpr uint64_t pack(unsigned id, uint64_t gen, unsigned index) {
    return (uint64_t(id) << 40) | (gen << 6) | index;
}

struct alignas(64) Reader {
    std::atomic<uint64_t> live{0};
    // Low bit 1 = busy (non-stealable), 0 = free (0) or idle-cached (owner << 1).
    std::atomic<uint64_t> state{0};
    // Covers the interval before announcement, including an empty slot.
    std::atomic<const void *> calling{nullptr};
};
struct Registry { Reader readers[R]; };
inline constinit Registry registry;
inline constinit std::atomic<uint64_t> next_reader_id{1};
static_assert(std::is_trivially_destructible_v<Registry>);

struct Registration {
    Reader *reader = nullptr;
    uint64_t my_id = 0;
    bool active = false;
    bool claim() noexcept {
        if (!my_id) my_id = next_reader_id.fetch_add(1, std::memory_order_relaxed);
        const uint64_t busy = (my_id << 1) | 1u;
        const uint64_t idle = my_id << 1;
        if (reader) {
            uint64_t expected = idle;
            if (reader->state.compare_exchange_strong(expected, busy, std::memory_order_acq_rel))
                return true;
            reader = nullptr;
        }
        for (auto &r : registry.readers) {
            uint64_t expected = 0;
            if (r.state.compare_exchange_strong(expected, busy, std::memory_order_acq_rel)) {
                reader = &r;
                return true;
            }
        }
        for (auto &r : registry.readers) {
            uint64_t expected = r.state.load(std::memory_order_acquire);
            while ((expected & 1u) == 0) {
                if (r.state.compare_exchange_weak(expected, busy, std::memory_order_acq_rel)) {
                    reader = &r;
                    return true;
                }
            }
        }
        return false;
    }
    ~Registration() {
        if (reader) {
            uint64_t expected = my_id << 1;
            reader->state.compare_exchange_strong(expected, 0, std::memory_order_release);
        }
    }
};
inline thread_local Registration registration;

struct PinGuard {
    Registration &reg;
    ~PinGuard() {
        reg.reader->live.store(0);
        reg.reader->calling.store(nullptr);
        reg.reader->state.store(reg.my_id << 1, std::memory_order_release);
        reg.active = false;
    }
};

inline void sync_instruction_stream_if_changed(uint64_t ticket) noexcept {
    static thread_local uint64_t last_synced_ticket = 0;
    if (ticket == last_synced_ticket) return;
#if defined(__aarch64__)
    asm volatile("isb" ::: "memory");
#elif defined(__x86_64__)
    static const bool serialize = [] {
        unsigned a, b, c, d;
        return __get_cpuid_count(7, 0, &a, &b, &c, &d) && (d & (1u << 14));
    }();
    if (serialize) {
        asm volatile(".byte 0x0f, 0x01, 0xe8" ::: "memory");
    } else {
        unsigned a, b, c, d;
        asm volatile("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(0) : "memory");
    }
#endif
    last_synced_ticket = ticket;
}

struct Entry {
    SjKernel fn;
    SjInvoke invoke;
    uint64_t ticket;
    bool is_jit;
};
#ifdef SJ_ENABLE_TEST_HOOKS
enum class Phase { loaded, announced, validated, invoking };
inline thread_local void (*pause_reader)(Phase, const Entry *) = nullptr;
inline void checkpoint(Phase phase, const Entry *entry = nullptr) {
    if (pause_reader) pause_reader(phase, entry);
}
#endif

struct WriterGuard {
    std::atomic_flag &writer;
    ~WriterGuard() { writer.clear(std::memory_order_release); }
};

struct AtomicJitSlot {
    alignas(64) std::atomic<uint64_t> published{0};
    std::atomic<bool> retiring{false};
    unsigned slot_id = 0;
    bool fixed = false;
    alignas(64) std::atomic_flag writer{};
    uint64_t generation = 0;
    Arena *arena = nullptr;
    int (*reserve_fn)(AtomicJitSlot &, unsigned) noexcept = nullptr;
    unsigned reserved = 0;
    unsigned slices[K]{};
    Entry entries[K]{};

    int install(unsigned index, const SjVariant &v, uint64_t ticket) noexcept {
        if (!v.invoke) return SJ_INVALID;
        SjKernel fn = v.aot;
        if (v.stencil) {
            if (v.stencil->isa != native_isa || !native_isa) return SJ_INVALID;
            if (!reserved && reserve_fn) {
                int rrc = reserve_fn(*this, fixed ? 2 : K);
                if (rrc != SJ_OK) return rrc;
            }
            if (!arena) return SJ_UNAVAILABLE;
            const size_t offset = slices[index] * SJ_MAX_CODE_BYTES;
            auto *rx = arena->rx + offset;
            uint8_t scratch[SJ_MAX_CODE_BYTES];
            int rc = stitch(*v.stencil, v.values, scratch, uintptr_t(rx));
            if (rc != SJ_OK) return rc;
            if (!arena->write(offset, scratch, v.stencil->size)) return SJ_BUSY;
            arena->synchronize(offset, v.stencil->size);
            fn = reinterpret_cast<SjKernel>(rx);
        }
        if (!fn) return SJ_INVALID;
        entries[index] = {fn, v.invoke, ticket, v.stencil != nullptr};
        return SJ_OK;
    }

    // All publication and hazard operations use the default seq_cst ordering.
    int update(const SjVariant *variant, unsigned index, uint64_t &ticket) noexcept {
        if (writer.test_and_set(std::memory_order_acquire)) return SJ_BUSY;
        WriterGuard guard{writer};
        if (retiring.load()) return SJ_BUSY;
        if (fixed != (variant == nullptr) || (fixed && index >= 2)) return SJ_INVALID;
        if (generation + 1 >= generation_limit) return SJ_OVERFLOW;
        if (!fixed) {
            bool used[K]{};
            if (auto cur = published.load()) used[ticket_index(cur)] = true;
            for (auto &r : registry.readers) {
                auto live = r.live.load();
                if (ticket_slot_id(live) == slot_id) used[ticket_index(live)] = true;
            }
            // At most R hazards plus one current image, leaving at least one spare.
            for (index = 0; used[index]; ++index) {}
        }
        auto next = pack(slot_id, generation + 1, index);
        if (variant) {
            int rc = install(index, *variant, next);
            if (rc != SJ_OK) return rc;
        }
        ++generation;
        published.store(next);
        ticket = next;
        return SJ_OK;
    }

    int call(const SjArgs *args, uint64_t &result, uint64_t &ticket) {
        auto &reg = registration;
        if (reg.active) return SJ_BUSY;
        if (!reg.claim()) return SJ_CAPACITY;
        reg.active = true;
        PinGuard guard{reg};
        reg.reader->calling.store(this);
        if (retiring.load()) return SJ_BUSY;
        for (;;) {
            const uint64_t t = published.load();
            if (!t) return SJ_UNAVAILABLE;
#ifdef SJ_ENABLE_TEST_HOOKS
            checkpoint(Phase::loaded);
#endif
            reg.reader->live.store(t);
#ifdef SJ_ENABLE_TEST_HOOKS
            checkpoint(Phase::announced);
#endif
            if (published.load() != t) {
                reg.reader->live.store(0);
                continue;
            }
#ifdef SJ_ENABLE_TEST_HOOKS
            checkpoint(Phase::validated);
#endif
            const Entry &entry = entries[ticket_index(t)];
            Entry e = entry;
            if (!fixed && e.ticket != t) return SJ_INTERNAL;
            if (e.is_jit) sync_instruction_stream_if_changed(t);
#ifdef SJ_ENABLE_TEST_HOOKS
            checkpoint(Phase::invoking, &entry);
#endif
            result = e.invoke(e.fn, args);
            ticket = t;
            return SJ_OK;
        }
    }

    int drained(uint64_t t) const noexcept {
        auto cur = published.load();
        if (ticket_slot_id(t) != slot_id || !ticket_gen(t) || ticket_gen(t) > ticket_gen(cur) ||
            (ticket_gen(t) == ticket_gen(cur) && t != cur) || (fixed && ticket_index(t) >= 2))
            return SJ_INVALID;
        for (auto &r : registry.readers) {
            auto live = r.live.load();
            if (ticket_slot_id(live) == slot_id && ticket_gen(live) < ticket_gen(t))
                return SJ_PENDING;
        }
        return SJ_OK;
    }

    bool begin_retire() noexcept {
        if (writer.test_and_set(std::memory_order_acquire)) return false;
        retiring.store(true);
        for (auto &r : registry.readers) {
            if (r.calling.load() == this || ticket_slot_id(r.live.load()) == slot_id) {
                retiring.store(false, std::memory_order_release);
                writer.clear(std::memory_order_release);
                return false;
            }
        }
        return true;
    }
};
} // namespace sj
