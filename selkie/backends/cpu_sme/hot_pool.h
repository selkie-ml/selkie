#pragma once
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <bit>
#include <mutex>
#include <stdexcept>
#ifdef _WIN32
#include "cpu58_win.h"
#include <process.h>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif
#else
#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>
#endif
#include "cpu58_internal.h"
#ifdef __APPLE__
#include <mach/mach_time.h>
#include <pthread/qos.h>
#endif

struct Gemm {
    int kind;
    const void *a, *b;
    void *out;
    size_t m, n, k;
    bool full_k = false;
};
struct Moe {
    int kind;
    const void *x;
    const int32_t *ids;
    const void *codes, *scales, *extra;
    const float *sx;
    float *out;
    size_t m, top, n, k;
    char scale_format, bias_format;
    size_t experts;
    std::atomic<bool> invalid_id{false};

    // The invalid-ID fallback below requires an actual expert zero.
    bool has_routes() noexcept {
        if (!m || !top || !n) return false;
        if (experts) return true;
        invalid_id.store(true, std::memory_order_relaxed);
        return false;
    }

    // A mutable exporter can be changed while the GIL is released. Validate
    // the actual index used by each worker before following an expert offset.
    size_t expert(size_t route) noexcept {
        size_t id = ids[route];
        if (id < experts) return id;
        invalid_id.store(true, std::memory_order_relaxed);
        return 0;
    }
};
struct Vector {
    int kind;
    const float *x, *weight, *aux;
    float *out;
    size_t rows, width, group, weight_size;
    float p, q;
    bool bf;
};

using Task = void (*)(void *, int, int) noexcept;
void portable_gemm(void *, int, int) noexcept;
void portable_moe(void *, int, int) noexcept;
void portable_vector(void *, int, int) noexcept;
#ifdef SELKIE_NEON
void neon_moe(void *, int, int) noexcept;
void neon_vector(void *, int, int) noexcept;
#endif
#ifdef SELKIE_SME2
void sme_gemm(void *, int, int) noexcept;
void sme_zero(void *, int, int) noexcept;
int sme_svl() noexcept;
#endif

inline uint64_t timestamp_ns() noexcept {
#ifdef __APPLE__
    static const auto scale = [] {
        mach_timebase_info_data_t info{};
        mach_timebase_info(&info);
        return double(info.numer) / info.denom;
    }();
    return uint64_t(mach_absolute_time() * scale);
#elif defined(_WIN32)
    return win_time_ns();
#else
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
#endif
}
inline void relax_cpu() noexcept {
#if defined(__aarch64__)
    asm volatile("yield");
#elif defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    asm volatile("pause");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}
inline constexpr int max_workers = CPU58_MAX_TEAM;
inline long processor_count() noexcept {
#ifdef _WIN32
    return GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
#else
    return sysconf(_SC_NPROCESSORS_CONF);
#endif
}
inline int worker_cap() noexcept {
    return std::clamp<long>(processor_count() - 4, 1, max_workers);
}
struct Last58 {
    int op = 0, kernel = 0, contract = 0, regime = 0, workers = 0;
    int64_t wall = -1, pack = -1, scan = -1;
    uint64_t traffic = 0;
    const char *reason = nullptr;
};
struct alignas(64) ScanSlot { bool unsafe; };

// One producer under Pools::submit. The only shared state read by an idle
// worker is its own mailbox and the bounded-spin switch.
class HotPool {
    static constexpr uint64_t spin_ns = 500000;
    struct alignas(64) Worker {
        HotPool *pool{};
        int index{};
#ifdef _WIN32
        HANDLE thread{};
        SRWLOCK lock = SRWLOCK_INIT;
        CONDITION_VARIABLE wake = CONDITION_VARIABLE_INIT;
        void acquire() { AcquireSRWLockExclusive(&lock); }
        void release() { ReleaseSRWLockExclusive(&lock); }
        void sleep() { SleepConditionVariableSRW(&wake, &lock, INFINITE, 0); }
        void signal() { WakeConditionVariable(&wake); }
        void join() {
            WaitForSingleObject(thread, INFINITE);
            CloseHandle(thread);
        }
#else
        pthread_t thread{};
        pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
        pthread_cond_t wake = PTHREAD_COND_INITIALIZER;
        void acquire() { pthread_mutex_lock(&lock); }
        void release() { pthread_mutex_unlock(&lock); }
        void sleep() { pthread_cond_wait(&wake, &lock); }
        void signal() { pthread_cond_signal(&wake); }
        void join() { pthread_join(thread, nullptr); }
        ~Worker() {
            pthread_cond_destroy(&wake);
            pthread_mutex_destroy(&lock);
        }
#endif
        alignas(64) std::atomic<uint64_t> generation{0};
        std::atomic<bool> parked{false};
        Task fn{};
        void *ctx{};
        int width{};
        Task dirty{};
        alignas(64) std::atomic<uint64_t> done{0};
        uint64_t finish{};
    };
    std::unique_ptr<Worker[]> slots_;
    [[maybe_unused]] const CpuIsaProfile &profile_;
    const int capacity_;
    [[maybe_unused]] const bool fast_;
    int created_ = 0, active_ = 0;
    std::atomic<bool> hot_{false};
    std::atomic<int> pin_errors_{0}, qos_errors_{0};
    uint64_t generation_ = 0, dispatches_ = 0, barrier_ = 0, skew_ = 0;
    Task owner_dirty_ = nullptr;
    inline static thread_local bool executing_ = false;

    struct FpEnvGuard {
#if defined(__aarch64__)
        uint64_t saved = 0;
        bool changed = false;
        FpEnvGuard() noexcept {
            constexpr uint64_t kMask = (3ULL << 22) | (1ULL << 24) | (1ULL << 19) | 3ULL;
            asm volatile("mrs %0, fpcr" : "=r"(saved));
            if (saved & kMask) {
                uint64_t clean = saved & ~kMask;
                asm volatile("msr fpcr, %0" :: "r"(clean));
                changed = true;
            }
        }
        ~FpEnvGuard() {
            if (changed) asm volatile("msr fpcr, %0" :: "r"(saved));
        }
#elif defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
        const unsigned saved = _mm_getcsr();
        static constexpr unsigned mask = 0xe040u;
        FpEnvGuard() noexcept {
            if (saved & mask) _mm_setcsr(saved & ~mask);
        }
        ~FpEnvGuard() {
            if (saved & mask) _mm_setcsr(saved);
        }
#elif defined(__x86_64__)
        uint32_t saved = 0;
        bool changed = false;
        FpEnvGuard() noexcept {
            constexpr uint32_t kMask = 0xe040u;
            asm volatile("stmxcsr %0" : "=m"(saved));
            if (saved & kMask) {
                uint32_t clean = saved & ~kMask;
                asm volatile("ldmxcsr %0" :: "m"(clean));
                changed = true;
            }
        }
        ~FpEnvGuard() {
            if (changed) asm volatile("ldmxcsr %0" :: "m"(saved));
        }
#else
        FpEnvGuard() noexcept = default;
#endif
    };
    static void invoke(Task fn, void *ctx, int id, int width) noexcept {
        FpEnvGuard fp;
        executing_ = true;
        fn(ctx, id, width);
        executing_ = false;
    }
#ifdef _WIN32
    bool pin(int index, GROUP_AFFINITY *previous = nullptr) noexcept {
        const int id = profile_.cpu_ids[index];
        GROUP_AFFINITY target{};
        target.Group = WORD(id / 64);
        target.Mask = KAFFINITY(1) << (id % 64);
        if (SetThreadGroupAffinity(GetCurrentThread(), &target, previous)) return true;
        ++pin_errors_;
        return false;
    }
#elif defined(__linux__)
    bool pin(int index) noexcept {
        const int id = profile_.cpu_ids[index];
        cpu_set_t set;
        CPU_ZERO(&set);
        if (id >= 0 && id < CPU_SETSIZE) {
            CPU_SET(id, &set);
            if (!pthread_setaffinity_np(pthread_self(), sizeof(set), &set)) return true;
        }
        ++pin_errors_;
        return false;
    }
#endif
    struct OwnerPin {
#ifdef _WIN32
        HotPool &pool;
        GROUP_AFFINITY saved{};
        bool restore;
        // A single GROUP_AFFINITY cannot restore a Server 2022 caller's
        // default affinity across groups. Only pin workers on those hosts.
        explicit OwnerPin(HotPool &p) noexcept : pool(p),
            restore(p.profile_.hard_affinity && GetActiveProcessorGroupCount() == 1 &&
                    p.pin(0, &saved)) {}
        ~OwnerPin() {
            if (restore && !SetThreadGroupAffinity(GetCurrentThread(), &saved, nullptr))
                ++pool.pin_errors_;
        }
#elif defined(__linux__)
        HotPool &pool;
        cpu_set_t saved;
        bool restore = false;
        explicit OwnerPin(HotPool &p) noexcept : pool(p) {
            if (!p.profile_.hard_affinity) return;
            if (pthread_getaffinity_np(pthread_self(), sizeof(saved), &saved)) ++p.pin_errors_;
            else restore = p.pin(0);
        }
        ~OwnerPin() {
            if (restore && pthread_setaffinity_np(pthread_self(), sizeof(saved), &saved))
                ++pool.pin_errors_;
        }
#else
        explicit OwnerPin(HotPool &) noexcept {}
#endif
    };
#ifdef _WIN32
    static unsigned __stdcall start(void *p) noexcept {
#else
    static void *start(void *p) noexcept {
#endif
        auto &w = *static_cast<Worker *>(p);
        w.pool->run(w);
        return 0;
    }
    void run(Worker &w) noexcept {
#ifdef __APPLE__
        if (pthread_set_qos_class_self_np(fast_ ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_DEFAULT, 0))
            ++qos_errors_;
#elif defined(__linux__) || defined(_WIN32)
        if (profile_.hard_affinity) pin(w.index);
#endif
        uint64_t seen = 0;
        for (;;) {
            if (w.generation.load(std::memory_order_acquire) == seen) {
                w.acquire();
                // The two seq_cst operations pair with publish: either the
                // producer sees parked or the predicate sees its generation.
                w.parked.store(true);
                while (w.generation.load() == seen) w.sleep();
                w.parked.store(false);
                w.release();
            }
            seen = w.generation.load(std::memory_order_acquire);
            if (!w.fn) return;
            invoke(w.fn, w.ctx, w.index, w.width);
            w.finish = timestamp_ns();
            const auto end = w.finish + spin_ns;
            w.done.store(seen, std::memory_order_release);
            while (hot_.load(std::memory_order_relaxed) &&
                   w.generation.load(std::memory_order_acquire) == seen && timestamp_ns() < end)
                relax_cpu();
        }
    }
    void publish(Worker &w, Task fn, void *ctx, int width) noexcept {
        w.fn = fn;
        w.ctx = ctx;
        w.width = width;
        w.generation.store(generation_);
        if (w.parked.load()) {
            w.acquire();
            w.signal();
            w.release();
        }
    }
    void wait(Worker &w, uint64_t deadline) noexcept {
        while (w.done.load(std::memory_order_acquire) != generation_) {
            if (timestamp_ns() < deadline) relax_cpu();
#ifdef _WIN32
            else SwitchToThread();
#else
            else sched_yield();
#endif
        }
        w.ctx = nullptr;
    }
    void stop() noexcept {
        park();
        ++generation_;
        for (int i = 1; i <= created_; ++i) publish(slots_[i], nullptr, nullptr, 0);
        for (int i = 1; i <= created_; ++i) slots_[i].join();
    }
public:
    HotPool(const CpuIsaProfile &profile, int capacity, bool fast)
        : slots_(capacity > 1 ? new Worker[capacity] : nullptr),
          profile_(profile), capacity_(capacity), fast_(fast) {
        for (int i = 1; i < capacity; ++i) {
            auto &w = slots_[i];
            w.pool = this;
            w.index = i;
#ifdef _WIN32
            w.thread = reinterpret_cast<HANDLE>(_beginthreadex(nullptr, 0, start, &w, 0, nullptr));
            if (!w.thread) {
#else
            if (pthread_create(&w.thread, nullptr, start, &w)) {
#endif
                stop();
                throw std::runtime_error("could not start CPU workers");
            }
            ++created_;
        }
    }
    HotPool(const HotPool &) = delete;
    ~HotPool() { clear_tiles(); stop(); }
    static bool busy() noexcept { return executing_; }
    void park() noexcept { hot_.store(false, std::memory_order_release); }
    int dispatch(Task fn, void *ctx, int requested = 0, Task cleanup = nullptr) noexcept {
        if (busy()) return C58_EBUSY;
        if (!fn || requested < 0) return C58_EINVAL;
        const int width = requested ? std::min(requested, capacity_) : capacity_;
        active_ = width;
        if (width == 1) {
            barrier_ = skew_ = 0;
            invoke(fn, ctx, 0, 1);
            // Always clean owner-thread state on the submitting thread itself.
            if (cleanup) invoke(cleanup, nullptr, 0, 1);
            return C58_OK;
        }
        OwnerPin pin(*this);
        ++generation_;
        ++dispatches_;
        hot_.store(true, std::memory_order_release);
        for (int i = 1; i < width; ++i) {
            if (cleanup) slots_[i].dirty = cleanup;
            publish(slots_[i], fn, ctx, width);
        }
        const auto start = timestamp_ns();
        invoke(fn, ctx, 0, width);
        if (cleanup) invoke(cleanup, nullptr, 0, width);
        uint64_t first = timestamp_ns(), last = first;
        for (int i = 1; i < width; ++i) {
            auto &w = slots_[i];
            wait(w, start + spin_ns);
            first = std::min(first, w.finish);
            last = std::max(last, w.finish);
        }
        skew_ = last - first;
        barrier_ = timestamp_ns() - start;
        return C58_OK;
    }
    int capacity() const noexcept { return capacity_; }
    int active() const noexcept { return active_; }
    int qos_errors() const noexcept { return qos_errors_; }
    int pin_errors() const noexcept { return pin_errors_; }
    uint64_t dispatches() const noexcept { return dispatches_; }
    uint64_t barrier_ns() const noexcept { return barrier_; }
    uint64_t skew_ns() const noexcept { return skew_; }
    int parked() const noexcept {
        int n = 0;
        for (int i = 1; i <= created_; ++i) n += slots_[i].parked.load();
        return n;
    }
    void clear_tiles() noexcept {
        park();
        ++generation_;
        for (int i = 1; i <= created_; ++i)
            if (slots_[i].dirty) publish(slots_[i], slots_[i].dirty, nullptr, capacity_);
        for (int i = 1; i <= created_; ++i) {
            auto &w = slots_[i];
            if (w.dirty) {
                wait(w, 0);
                w.dirty = nullptr;
            }
        }
        owner_dirty_ = nullptr;
    }
};

class Pools {
public:
    std::mutex &submit;
    CpuIsaProfile profile{};
    Cpu58ProbeInfo probe{};
    Last58 stats{};
    ScanSlot flags[max_workers]{};
private:
    HotPool local_{profile, 1, true};
    std::unique_ptr<HotPool> fast_, wide_, benchmark_;
    HotPool *last_ = &local_;
    bool full_ = false;
public:
    explicit Pools(std::mutex &fence) : submit(fence) {
        profile.wide_cap = worker_cap();
        profile.fast_cap = std::min(12u, profile.wide_cap);
        profile.allowed = std::max(1L, processor_count());
    }
    int cap(bool full = false) const noexcept {
        return full ? std::min(CPU58_MAX_TEAM, profile.allowed) : profile.wide_cap;
    }
    int target(int requested, bool fast_only, bool full = false) const noexcept {
        if (fast_only) return std::min(requested ? requested : 10, int(profile.fast_cap));
        return requested ? std::min(requested, cap(full)) : full ? cap(true) : int(profile.fast_cap);
    }
    bool wide_allocated() const noexcept { return bool(wide_); }
    bool using_fast() const noexcept { return last_ == &local_ || last_ == fast_.get(); }
    bool benchmark_full() const noexcept { return full_; }
    const HotPool &last() const noexcept { return *last_; }
    HotPool &select(int workers, bool full = false) {
        if (HotPool::busy()) throw std::runtime_error("nested CPU submission");
        HotPool *next = &local_;
        if (workers > 1) {
            const bool fast = !full && workers <= int(profile.fast_cap);
            auto &tier = full ? benchmark_ : fast ? fast_ : wide_;
            if (!tier) tier = std::make_unique<HotPool>(profile, fast ? int(profile.fast_cap) : cap(full), fast);
            next = tier.get();
        }
        if (next != last_) last_->park();
        full_ = full;
        last_ = next;
        return *next;
    }
    void clear_tiles(bool = false) noexcept {
        for (auto tier : {&local_, fast_.get(), wide_.get(), benchmark_.get()})
            if (tier) tier->clear_tiles();
    }
};
