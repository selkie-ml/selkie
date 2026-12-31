#pragma once
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <bit>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <stdexcept>
#include <time.h>
#include <unistd.h>
#ifdef SELKIE_NEON
#include <mach/mach_time.h>
#include <pthread/qos.h>
#endif

struct Gemm {
    int kind;
    const void *a, *b;
    void *out;
    size_t m, n, k;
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
#ifdef SELKIE_NEON
    static const auto scale = [] {
        mach_timebase_info_data_t info{};
        mach_timebase_info(&info);
        return double(info.numer) / info.denom;
    }();
    return uint64_t(mach_absolute_time() * scale);
#else
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
#endif
}
inline void relax_cpu() noexcept {
#if defined(__aarch64__)
    asm volatile("yield");
#elif defined(__x86_64__) || defined(__i386__)
    asm volatile("pause");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}
inline int cpu_count() {
    static const int count = std::max(1L, sysconf(_SC_NPROCESSORS_ONLN));
    return count;
}
inline int worker_cap() { return std::max(1, cpu_count() - 4); }
inline constexpr int max_workers = 24;
inline int target_workers(size_t, int requested, bool fast_only = false) noexcept {
    if (fast_only) return std::min({requested ? requested : 10, 12, worker_cap()});
    // Large M5 Ultra kernels also run faster on the 12-worker high-QoS tier.
    return requested ? std::min(requested, max_workers) : 12;
}

// The owner serializes submissions. Publishing the generation releases the
// descriptor. Acquiring each completion makes the output stores visible.
class HotPool {
    struct alignas(64) Worker {
        HotPool *pool;
        int index;
        pthread_t thread;
        std::atomic<uint64_t> done{0};
    };
    Worker workers_[max_workers];
    alignas(64) std::atomic<uint64_t> generation_{0};
    alignas(64) std::atomic<bool> hot_{false};
    pthread_mutex_t lock_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t wake_ = PTHREAD_COND_INITIALIZER;
    Task fn_ = nullptr;
    void *ctx_ = nullptr;
    int active_ = 0;
    int count_ = 0;
    [[maybe_unused]] const bool fast_;
    int used_ = 0;
    std::atomic<int> qos_errors_{0};
    uint64_t dispatches_ = 0, last_barrier_ns_ = 0;

    static void *start(void *p) noexcept {
        auto &w = *static_cast<Worker *>(p);
        w.pool->run(w);
        return nullptr;
    }
    void run(Worker &w) noexcept {
#ifdef SELKIE_NEON
        if (pthread_set_qos_class_self_np(fast_ ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_DEFAULT, 0))
            ++qos_errors_;
#endif
        uint64_t seen = 0;
        for (;;) {
            if (generation_.load(std::memory_order_acquire) == seen) {
                pthread_mutex_lock(&lock_);
                while (generation_.load(std::memory_order_acquire) == seen)
                    pthread_cond_wait(&wake_, &lock_);
                pthread_mutex_unlock(&lock_);
            }
            seen = generation_.load(std::memory_order_acquire);
            if (!fn_) return;
            const bool active = w.index < active_;
            if (active) fn_(ctx_, w.index, active_);
            w.done.store(seen, std::memory_order_release);
            if (!active) continue;
            const uint64_t end = timestamp_ns() + 500000;
            while (hot_.load(std::memory_order_relaxed) &&
                   generation_.load(std::memory_order_acquire) == seen && timestamp_ns() < end)
                relax_cpu();
        }
    }
    void stop() noexcept {
        pthread_mutex_lock(&lock_);
        fn_ = nullptr;
        generation_.fetch_add(1, std::memory_order_release);
        pthread_cond_broadcast(&wake_);
        pthread_mutex_unlock(&lock_);
        for (int i = 0; i < count_; ++i) pthread_join(workers_[i].thread, nullptr);
        pthread_cond_destroy(&wake_);
        pthread_mutex_destroy(&lock_);
    }

public:
    explicit HotPool(bool fast) : fast_(fast) {
        const int n = std::min(fast ? 12 : max_workers, worker_cap());
        for (; count_ < n; ++count_) {
            auto &w = workers_[count_];
            w.pool = this;
            w.index = count_;
            if (pthread_create(&w.thread, nullptr, start, &w)) {
                stop();
                throw std::runtime_error("could not start CPU workers");
            }
        }
    }
    HotPool(const HotPool &) = delete;
    ~HotPool() { stop(); }
    void park() noexcept { hot_.store(false, std::memory_order_release); }
    void dispatch(Task fn, void *ctx, int requested = 0) noexcept {
        pthread_mutex_lock(&lock_);
        fn_ = fn;
        ctx_ = ctx;
        active_ = requested ? std::min(requested, count_) : count_;
        used_ = std::max(used_, active_);
        ++dispatches_;
        hot_.store(true, std::memory_order_release);
        const auto id = generation_.fetch_add(1, std::memory_order_release) + 1;
        pthread_cond_broadcast(&wake_);
        pthread_mutex_unlock(&lock_);
        const auto deadline = timestamp_ns() + 500000;
        for (int i = 0; i < count_; ++i) {
            while (workers_[i].done.load(std::memory_order_acquire) != id) {
                if (timestamp_ns() < deadline) relax_cpu();
                else sched_yield();
            }
        }
        last_barrier_ns_ = timestamp_ns() - (deadline - 500000);
        ctx_ = nullptr;
    }
    int active() const noexcept { return active_; }
    int qos_errors() const noexcept { return qos_errors_; }
    uint64_t dispatches() const noexcept { return dispatches_; }
    uint64_t barrier_ns() const noexcept { return last_barrier_ns_; }
    void clear_tiles() noexcept {
#ifdef SELKIE_SME2
        if (used_) dispatch(sme_zero, nullptr, used_);
#endif
        used_ = 0;
        park();
    }
};

// A single submission fence covers both tiers and every episode wipe.
class Pools {
    HotPool fast_{true};
    std::unique_ptr<HotPool> wide_;
    HotPool *last_ = &fast_;
public:
    std::mutex &submit;
    explicit Pools(std::mutex &fence) : submit(fence) {}
    bool wide_allocated() const noexcept { return bool(wide_); }
    bool using_fast() const noexcept { return last_ == &fast_; }
    const HotPool &last() const noexcept { return *last_; }
    HotPool &select(int workers) {
        if (workers > 12 && !wide_) wide_ = std::make_unique<HotPool>(false);
        HotPool *next = workers <= 12 ? &fast_ : wide_.get();
        if (next != last_) last_->park();
        last_ = next;
        return *next;
    }
    void clear_tiles(bool fast_only = false) noexcept {
        fast_.clear_tiles();
        if (!fast_only && wide_) wide_->clear_tiles();
    }
};
