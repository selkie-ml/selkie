#define __STDC_WANT_LIB_EXT1__ 1
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <bit>
#include <memory>
#include <vector>
#include "hot_pool.h"
#include "wipe.h"
#include "../selkie_rt/rt_engine_vtable.h"
#ifdef SELKIE_NEON
#include <arm_neon.h>
#endif
#ifdef __APPLE__
#include <libproc.h>
#include <mach/mach_time.h>
#include <sys/resource.h>
#endif
#ifdef SELKIE_SME2
#include <sys/sysctl.h>
#endif

namespace {
// Separate module instances of this extension share the quarantine fence.
std::mutex &g_submit() {
    static auto *fence = new std::mutex;
    return *fence;
}
std::atomic<bool> g_quarantined{false};
std::atomic<int> g_live_vtable_episodes{0};
struct State { std::shared_ptr<Pools> pools; pid_t owner; };
const std::shared_ptr<Pools> &get_pools(PyObject *module) {
    return static_cast<State *>(PyModule_GetState(module))->pools;
}

// Always release submit before restoring the GIL, including on exceptions.
struct ReleaseGil {
    PyThreadState *state = PyEval_SaveThread();
    ~ReleaseGil() { PyEval_RestoreThread(state); }
};
template<class F>
auto with_submission_lock(PyObject *module, F work) {
    Pools &p = *get_pools(module);
    ReleaseGil release;
    std::lock_guard guard(p.submit);
    return work(p);
}
template<class F>
void submit(PyObject *module, F work) {
    with_submission_lock(module, [&](Pools &p) {
        if (g_quarantined.load(std::memory_order_acquire))
            throw std::runtime_error("CPU runtime quarantined");
        work(p);
    });
}
PyObject *open_episode(PyObject *module, PyObject *) {
    submit(module, [](Pools &) {});
    Py_RETURN_NONE;
}
bool quarantined(PyObject *module) {
    return with_submission_lock(module, [](Pools &) {
        return g_quarantined.load(std::memory_order_acquire);
    });
}
PyObject *is_quarantined(PyObject *module, PyObject *) {
    return PyBool_FromLong(quarantined(module));
}
PyObject *reset_quarantine_for_test(PyObject *module, PyObject *) {
    with_submission_lock(module, [](Pools &) {
        g_quarantined.store(false, std::memory_order_release);
    });
    Py_RETURN_NONE;
}

#ifdef SELKIE_SME2
bool feature(const char *name) {
    int result = 0;
    size_t size = sizeof(result);
    return !sysctlbyname(name, &result, &size, nullptr, 0) && result == 1;
}
const bool bf16_tile = feature("hw.optional.arm.FEAT_SME_B16B16");
const bool fp16_tile = feature("hw.optional.arm.FEAT_SME_F16F16");
const int svl = sme_svl();
#else
constexpr int svl = 0;
constexpr bool bf16_tile = false, fp16_tile = false;
#endif
#ifdef SELKIE_NEON
constexpr bool neon = true;
#else
constexpr bool neon = false;
#endif

PyObject *info(PyObject *module, PyObject *) {
    struct Stats {
        int active, errors;
        bool wide, fast;
        uint64_t dispatches, barrier;
    };
    auto stats = with_submission_lock(module, [](Pools &p) {
        auto &pool = p.last();
        return Stats{pool.active(), pool.qos_errors(), p.wide_allocated(), p.using_fast(),
                     pool.dispatches(), pool.barrier_ns()};
    });
    auto boolean = [](bool b) { return b ? Py_True : Py_False; };
    return Py_BuildValue("{s:i,s:O,s:s,s:i,s:K,s:K,s:i,s:i,s:i,s:O,s:O,s:i,s:i,s:i,s:O,s:O,s:O,s:O,s:i}",
        "actual_workers", stats.active, "wide_pool_allocated", boolean(stats.wide),
        "qos", !neon ? "portable" : stats.fast ? "USER_INTERACTIVE" : "DEFAULT",
        "qos_errors", stats.errors, "wake_generations", (unsigned long long)stats.dispatches,
        "last_barrier_ns", (unsigned long long)stats.barrier, "spin_budget_ns", 500000,
        "ncpu", cpu_count(), "svl_bytes", svl, "has_sme2", boolean(svl == 64),
        "has_neon", boolean(neon), "max_spin_workers", worker_cap(),
        "fast_tier_workers", std::min(12, worker_cap()),
        "wide_tier_workers", std::min(max_workers, worker_cap()), "portable_only", boolean(!neon),
        "quarantined", boolean(quarantined(module)),
        "bf16_za16", boolean(svl == 64 && bf16_tile), "fp16_za16", boolean(svl == 64 && fp16_tile),
        "live_episodes", g_live_vtable_episodes.load());
}

// Process counters include all worker threads. Never sample inside a kernel.
PyObject *rusage_snapshot(PyObject *, PyObject *) {
    unsigned long long cycles = 0, instructions = 0, ticks = 0, hz = 0;
#if defined(__APPLE__) && defined(RUSAGE_INFO_V6)
    struct rusage_info_v6 usage{};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V6,
                        reinterpret_cast<rusage_info_t *>(&usage)) == 0) {
#if defined(__arm64__) || defined(__aarch64__)
        __asm__ volatile("isb\n\tmrs %0, CNTVCT_EL0" : "=r"(ticks) :: "memory");
        __asm__ volatile("mrs %0, CNTFRQ_EL0" : "=r"(hz));
#else
        mach_timebase_info_data_t scale{};
        if (mach_timebase_info(&scale) == KERN_SUCCESS && scale.numer) {
            ticks = mach_absolute_time();
            hz = 1000000000ULL * scale.denom / scale.numer;
        }
#endif
        if (hz) {
            cycles = usage.ri_cycles;
            instructions = usage.ri_instructions;
        }
    }
#endif
    const unsigned long long wall = timestamp_ns();
    return Py_BuildValue("{s:O,s:K,s:K,s:K,s:K,s:d,s:d,s:K,s:s}",
        "supported", hz ? Py_True : Py_False, "cycles", cycles, "instructions", instructions,
        "cntvct", hz ? ticks : 0ULL, "cntfrq_hz", hz, "cntvct_ns", hz ? ticks * (1e9 / hz) : 0.,
        "freq_ghz", hz / 1e9, "wall_ns", wall, "source", hz ? "proc_pid_rusage_v6" : "fallback");
}

PyObject *invalid(const char *message) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, message);
    return nullptr;
}
PyObject *worker_count(PyObject *, PyObject *args) {
    Py_ssize_t bytes;
    int workers;
    int fast_only = 0;
    if (!PyArg_ParseTuple(args, "ni|p", &bytes, &workers, &fast_only)) return nullptr;
    if (bytes < 0 || workers < 0) return invalid("invalid worker request");
    return PyLong_FromLong(std::min(worker_cap(), target_workers(bytes, workers, fast_only)));
}
struct View {
    Py_buffer v{};
    View() = default;
    View(const View &) = delete;
    ~View() { if (v.obj) PyBuffer_Release(&v); }
    bool get(PyObject *obj, const char *formats, int dims, bool write = false) {
        if (PyObject_GetBuffer(obj, &v, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT |
                               (write ? PyBUF_WRITABLE : 0))) return false;
        if (!v.buf || !v.shape || v.ndim != dims || !v.format || !v.format[0] || v.format[1] ||
            !strchr(formats, v.format[0])) return false;
        auto item = v.format[0] == 'B' || v.format[0] == 'b' ? 1 :
                    v.format[0] == 'e' || v.format[0] == 'H' ? 2 : 4;
        if (v.itemsize != item || uintptr_t(v.buf) % item) return false;
        Py_ssize_t bytes = item;
        for (int i = 0; i < dims; ++i) {
            if (v.shape[i] <= 0 || v.shape[i] > PY_SSIZE_T_MAX / bytes) return false;
            bytes *= v.shape[i];
        }
        return bytes == v.len;
    }
    size_t operator[](int i) const { return size_t(v.shape[i]); }
    template<class T> T *ptr() const { return static_cast<T *>(v.buf); }
    bool overlaps(const View &other) const {
        if (!other.v.obj) return false;
        return uintptr_t(v.buf) < uintptr_t(other.v.buf) + other.v.len &&
               uintptr_t(other.v.buf) < uintptr_t(v.buf) + v.len;
    }
};

void launch(PyObject *module, size_t bytes, int workers, Task task, void *ctx, bool fast_only) {
    submit(module, [&](Pools &p) {
        const int count = target_workers(bytes, workers, fast_only);
        p.select(count).dispatch(task, ctx, count);
    });
}

constexpr int steps[] = {2, 1, 4, 1, 1};
constexpr const char *formats[] = {"H", "f", "b", "H", "e"};

struct Pack {
    const View &src;
    View &dst;
    bool transpose;
    int step;
};
template<class T, bool round_bf = false>
void pack_panels(void *context, int tid, int workers) noexcept {
    auto &p = *static_cast<Pack *>(context);
    auto dst = p.dst.ptr<T>();
    const size_t rows = p.src[p.transpose], k = p.src[!p.transpose];
    const size_t stride = p.dst[1] * 32 * p.step;
    for (size_t block = tid; block < p.dst[0]; block += workers) {
        T *panel = dst + block * stride;
        std::memset(panel, 0, stride * sizeof(T));
        for (size_t j = 0; j < k; ++j) {
            auto base = panel + j / p.step * (32 * p.step) + j % p.step;
            for (size_t r = 0; r < std::min<size_t>(32, rows - block * 32); ++r) {
                size_t row = block * 32 + r;
                size_t i = p.transpose ? j * rows + row : row * k + j;
                if constexpr (round_bf) {
                    auto bits = std::bit_cast<uint32_t>(p.src.ptr<float>()[i]);
                    auto rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
                    base[r * p.step] = (bits & 0x7fffffff) > 0x7f800000 ? 0x7fc0 : rounded;
                } else {
                    base[r * p.step] = p.src.ptr<T>()[i];
                }
            }
        }
    }
}

PyObject *pack(PyObject *module, PyObject *args) {
    int kind, transpose, workers;
    PyObject *s, *d;
    int fast_only = 0;
    if (!PyArg_ParseTuple(args, "iOOpi|p", &kind, &s, &d, &transpose, &workers, &fast_only)) return nullptr;
    View src, dst;
    const bool bf = kind == 0 || kind == 3;
    if (kind < 0 || kind >= 5 || workers < 0 || !src.get(s, bf ? "Hf" : formats[kind], 2) ||
        !dst.get(d, formats[kind], 4, true) || dst.overlaps(src))
        return invalid("invalid panel storage");
    size_t step = steps[kind];
    if (dst[0] != (src[transpose] + 31) / 32 || dst[1] != (src[!transpose] + step - 1) / step ||
        dst[2] != 32 || dst[3] != step) return invalid("invalid panel dimensions");
    Pack job{src, dst, bool(transpose), int(step)};
    Task fn = bf && src.v.itemsize == 4 ? pack_panels<uint16_t, true> :
              kind == 1 ? pack_panels<float> : kind == 2 ? pack_panels<int8_t> : pack_panels<uint16_t>;
    launch(module, src.v.len + dst.v.len, workers, fn, &job, fast_only);
    Py_RETURN_NONE;
}

// Widening BFMOPA with FPCR.EBF=0 flushes subnormal inputs and results.
// Guard independently of each pool thread's FPCR. Nonzero BF16 magnitudes
// >= 2^-56 are multiples of 2^-63, hence products and sums are multiples of
// 2^-126 even after cancellation. Use portable FMA outside this safe range.
bool bf16_requires_portable(const void *panel, size_t bytes) noexcept {
    const auto *bits = static_cast<const uint16_t *>(panel);
    constexpr unsigned threshold = (127 - 56) << 7;
    const size_t n = bytes / sizeof(uint16_t);
    size_t i = 0;
    unsigned tiny = 0;
#ifdef SELKIE_NEON
    auto test = [](const uint16_t *p) {
        const auto magnitude = vandq_u16(vld1q_u16(p), vdupq_n_u16(0x7fff));
        // Both signs of zero wrap to 0xffff, outside the tiny range.
        return vcltq_u16(vsubq_u16(magnitude, vdupq_n_u16(1)), vdupq_n_u16(threshold - 1));
    };
    uint16x8_t t0 = vdupq_n_u16(0), t1 = t0, t2 = t0, t3 = t0;
    for (; i + 32 <= n; i += 32) {
        t0 = vorrq_u16(t0, test(bits + i));
        t1 = vorrq_u16(t1, test(bits + i + 8));
        t2 = vorrq_u16(t2, test(bits + i + 16));
        t3 = vorrq_u16(t3, test(bits + i + 24));
    }
    for (; i + 8 <= n; i += 8) t0 = vorrq_u16(t0, test(bits + i));
    tiny = vmaxvq_u16(vorrq_u16(vorrq_u16(t0, t1), vorrq_u16(t2, t3)));
#endif
    for (; i < n; ++i)
        tiny |= ((bits[i] & 0x7fffu) - 1u < threshold - 1u);
    return tiny != 0;
}

PyObject *check_bf16_panel(PyObject *, PyObject *arg) {
    View panel;
    if (!panel.get(arg, "H", 4)) return invalid("invalid BF16 panel");
    return PyBool_FromLong(bf16_requires_portable(panel.v.buf, panel.v.len));
}

#ifdef SELKIE_SME2
struct Bf16Scan {
    const void *a, *b;
    size_t a_bytes, b_bytes;
    bool flags[max_workers]{};

    static void scan(void *ctx, int tid, int workers) noexcept {
        auto &job = *static_cast<Bf16Scan *>(ctx);
        // Packed BF16 panels contain whole 64-byte blocks. Split both panels
        // in one dispatch, with one result store per worker before its fence.
        auto slice = [=](const void *panel, size_t bytes) {
            const size_t blocks = bytes / 64;
            const size_t first = blocks * tid / workers;
            const size_t end = blocks * (tid + 1) / workers;
            return bf16_requires_portable(static_cast<const uint16_t *>(panel) + first * 32,
                                          (end - first) * 64);
        };
        job.flags[tid] = slice(job.a, job.a_bytes) || slice(job.b, job.b_bytes);
    }
};
#endif

Task gemm_kernel([[maybe_unused]] int kind, [[maybe_unused]] const void *a,
                 [[maybe_unused]] size_t a_bytes, [[maybe_unused]] const void *b,
                 [[maybe_unused]] size_t b_bytes, [[maybe_unused]] Pools *pools = nullptr,
                 [[maybe_unused]] int workers = 0) noexcept {
#ifdef SELKIE_SME2
    if (svl != 64 || (kind == 3 && !bf16_tile) || (kind == 4 && !fp16_tile))
        return portable_gemm;
    if (kind != 0) return sme_gemm;
    if (pools && workers > 1 && a_bytes + b_bytes >= (1u << 20)) {
        Bf16Scan job{a, b, a_bytes, b_bytes};
        pools->select(12).dispatch(Bf16Scan::scan, &job, std::min(workers, 12));
        for (bool tiny : job.flags) if (tiny) return portable_gemm;
    } else if (bf16_requires_portable(a, a_bytes) || bf16_requires_portable(b, b_bytes)) {
        return portable_gemm;
    }
    return sme_gemm;
#else
    return portable_gemm;
#endif
}

PyObject *gemm(PyObject *module, PyObject *args) {
    int kind, workers;
    Py_ssize_t k;
    PyObject *left, *right, *dest;
    int fast_only = 0;
    if (!PyArg_ParseTuple(args, "iOOOni|p", &kind, &left, &right, &dest, &k, &workers, &fast_only)) return nullptr;
    if (kind < 0 || kind >= 5 || k <= 0 || workers < 0 || (kind == 2 && k >= 131072))
        return invalid("invalid GEMM or possible int32 overflow");
    View a, b, out;
    size_t step = steps[kind];
    if (!a.get(left, formats[kind], 4) || !b.get(right, formats[kind], 4) ||
        !out.get(dest, kind == 2 ? "i" : "f", 2, true) || out.overlaps(a) || out.overlaps(b) ||
        a[0] != (out[0]+31)/32 || b[0] != (out[1]+31)/32 ||
        a[1] != (k+step-1)/step || b[1] != a[1] || a[2] != 32 || b[2] != 32 ||
        a[3] != step || b[3] != step) return invalid("invalid packed GEMM operands");
    Gemm job{kind, a.v.buf, b.v.buf, out.v.buf, out[0], out[1], size_t(k)};
    const size_t a_bytes = a.v.len, b_bytes = b.v.len;
    const int count = target_workers(a_bytes + b_bytes + out.v.len, workers, fast_only);
    submit(module, [&](Pools &p) {
        Task fn = gemm_kernel(kind, job.a, a_bytes, job.b, b_bytes, &p, count);
        p.select(count).dispatch(fn, &job, count);
    });
    Py_RETURN_NONE;
}

// Every operation on the context uses the same fence as ordinary CPU work.
// Check the pid first, since a fork may have inherited a locked fence.
using Table = SelkieRtEngineVTable;
using Receipt = SelkieRtWipeReceipt;
struct Buffer {
    void *data = nullptr;
    size_t bytes = 0;
    void allocate(size_t n) {
        if (posix_memalign(&data, 64, n)) throw std::bad_alloc();
        bytes = n;
    }
    void reset() noexcept {
        std::free(data);
        data = nullptr;
        bytes = 0;
    }
    ~Buffer() { reset(); }
};

struct CpuEpisode {
    Table table{};
    const pid_t owner = getpid();
    std::shared_ptr<Pools> pools;
    char engine[64]{};
    Buffer a, b, out, ref;
    int kind = 0, count = 0;
    size_t m = 0, n = 0, k = 0;
    Task fn = nullptr;
    uint64_t ticks = 0, hw_ns = 0, checksum = 0;
    bool pending = false, parity_ok = true, closed = false, external = false;
    Receipt receipt{};

    bool active() const noexcept {
        return !closed && !g_quarantined.load(std::memory_order_acquire);
    }

    Receipt close(bool from_runtime) noexcept {
        if (!closed) {
            closed = true;
            external = !from_runtime;
            pools->clear_tiles(count <= 12);
            int erase_rc = 0;
            for (auto buf : {&a, &b, &out, &ref}) {
                if (!buf->data) continue;
                ++receipt.allocation_count;
                const int rc = secure_erase(buf->data, buf->bytes);
                erase_rc |= rc;
                const auto nz = verify_zero(buf->data, buf->bytes);
                receipt.verify_zero_u64 |= nz;
                if (!rc && !nz) {
                    ++receipt.wiped_allocation_count;
                    receipt.wiped_bytes += buf->bytes;
                }
            }
            if (erase_rc || receipt.verify_zero_u64) {
                receipt.status = -1;
                receipt.quarantined = receipt.live_resources = 1;
                g_quarantined.store(true, std::memory_order_release);
            } else {
                for (auto buf : {&a, &b, &out, &ref}) buf->reset();
                receipt.verified_zero = receipt.residency_detached = 1;
                receipt.allocation_count = 0;
                --g_live_vtable_episodes;
            }
        }
        auto result = receipt;
        if (from_runtime && external) {
            result.status = -1;
            result.verified_zero = 0;
            result.quarantined = 1;
        }
        return result;
    }
};

int32_t cpu_submit(void *ctx, const SelkieRtSubmitArgs *args, uint64_t *ticket) noexcept {
    try {
        auto &x = *static_cast<CpuEpisode *>(ctx);
        if (x.owner != getpid() || !args || !ticket) return -1;
        std::lock_guard guard(x.pools->submit);
        if (!x.active() || x.pending) return -1;
        x.pending = true;
        *ticket = x.ticks + 1;
        return 0;
    } catch (...) { return -1; }
}

inline uint64_t fast_checksum64(const void *ptr, size_t n) noexcept {
    constexpr uint64_t kOff = 14695981039346656037ULL;
    constexpr uint64_t kPrime = 1099511628211ULL;
    const auto *p = static_cast<const uint8_t *>(ptr);
    uint64_t h0 = kOff, h1 = kOff ^ 0x9e3779b97f4a7c15ULL;
    uint64_t h2 = kOff ^ 0xbf58476d1ce4e5b9ULL, h3 = kOff ^ 0x94d049bb133111ebULL;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        uint64_t w0, w1, w2, w3;
        std::memcpy(&w0, p + i, 8);
        std::memcpy(&w1, p + i + 8, 8);
        std::memcpy(&w2, p + i + 16, 8);
        std::memcpy(&w3, p + i + 24, 8);
        h0 = (h0 ^ w0) * kPrime;
        h1 = (h1 ^ w1) * kPrime;
        h2 = (h2 ^ w2) * kPrime;
        h3 = (h3 ^ w3) * kPrime;
    }
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h0 = (h0 ^ w) * kPrime;
    }
    uint64_t tail = 0;
    for (size_t j = i; j < n; ++j) tail = (tail << 8) | p[j];
    if (i < n) h1 = (h1 ^ tail) * kPrime;
    return (((h0 ^ h1) * kPrime ^ h2) * kPrime ^ h3) * kPrime ^ uint64_t(n);
}

int32_t cpu_wait(void *ctx, uint64_t ticket, double, SelkieRtWaitResult *result) noexcept {
    try {
        auto &x = *static_cast<CpuEpisode *>(ctx);
        if (x.owner != getpid() || !result) return -1;
        std::lock_guard guard(x.pools->submit);
        if (!x.active() || !x.pending || ticket != x.ticks + 1) return -1;
        x.pending = false;
        *result = {};
        Gemm job{x.kind, x.a.data, x.b.data, x.out.data, x.m, x.n, x.k};
        result->start_ns = result->hw_start_ns = timestamp_ns();
        x.pools->select(x.count).dispatch(x.fn, &job, x.count);
        result->hw_end_ns = timestamp_ns();
        x.hw_ns = result->hw_end_ns - result->hw_start_ns;
        result->hw_ms = x.hw_ns * 1.e-6;
        result->checksum = x.checksum = fast_checksum64(x.out.data, x.out.bytes);
        ++x.ticks;
        x.parity_ok = !x.ref.data || !std::memcmp(x.out.data, x.ref.data, x.out.bytes);
        result->output_tokens_count = 1;
        result->output_tokens[0] = x.parity_ok;
        result->status = x.parity_ok ? 0 : -1;
        result->end_ns = timestamp_ns();
        return result->status;
    } catch (...) { return -1; }
}

int32_t cpu_wipe_and_verify(void *ctx, Receipt *result) noexcept {
    try {
        auto &x = *static_cast<CpuEpisode *>(ctx);
        if (x.owner != getpid() || !result) return -1;
        std::lock_guard guard(x.pools->submit);
        *result = x.close(true);
        return result->status;
    } catch (...) { return -1; }
}

int32_t cpu_device_info(void *ctx, SelkieRtDeviceInfo *info) noexcept {
    try {
        auto &x = *static_cast<CpuEpisode *>(ctx);
        if (x.owner != getpid() || !info) return -1;
        std::lock_guard guard(x.pools->submit);
        *info = {};
        info->abi_version = SELKIE_RT_ABI_VERSION;
        info->unit_cap = 1;
        info->quarantined = g_quarantined.load() || x.receipt.quarantined || x.external;
        info->healthy = !info->quarantined;
        // A runtime close checks only the engine bound to its own session.
        info->live_episodes = (x.closed && !x.receipt.quarantined) ? 0 : 1;
        std::memcpy(info->engine_id, x.engine, sizeof(x.engine));
        return info->healthy ? 0 : -1;
    } catch (...) { return -1; }
}

void cpu_destroy_ctx(void *ctx) noexcept {
    try {
        auto *x = static_cast<CpuEpisode *>(ctx);
        if (x->owner != getpid()) return;
        {
            std::lock_guard guard(x->pools->submit);
            if (x->close(false).status) return;  // Pin every failed wipe.
        }
        delete x;
    } catch (...) { g_quarantined.store(true, std::memory_order_release); }
}

// PyCapsule has no weakref support. An optional second capsule borrows the
// original under the GIL. Invalidate the link before releasing any storage.
constexpr auto capsule_name = SELKIE_RT_VTABLE_CAPSULE_NAME;
constexpr auto weak_name = "selkie.cpu.weak_vtable";
struct WeakLink {
    PyObject *borrowed;
    size_t refs = 1;
    void drop() noexcept { if (!--refs) delete this; }
};
void destroy_link(PyObject *weak) noexcept {
    static_cast<WeakLink *>(PyCapsule_GetPointer(weak, weak_name))->drop();
}
void destroy_capsule(PyObject *cap) noexcept {
    if (auto link = static_cast<WeakLink *>(PyCapsule_GetContext(cap))) {
        link->borrowed = nullptr;
        link->drop();
    }
    auto *table = static_cast<Table *>(PyCapsule_GetPointer(cap, capsule_name));
    if (table) table->destroy_ctx(table->ctx);
}
CpuEpisode *episode(PyObject *cap) {
    if (!PyCapsule_IsValid(cap, capsule_name) || PyCapsule_GetDestructor(cap) != destroy_capsule) {
        invalid("expected a CPU GEMM vtable");
        return nullptr;
    }
    auto *table = static_cast<Table *>(PyCapsule_GetPointer(cap, capsule_name));
    auto *x = static_cast<CpuEpisode *>(table->ctx);
    if (x->owner == getpid()) return x;
    PyErr_SetString(PyExc_RuntimeError, "CPU vtable inherited across fork");
    return nullptr;
}
PyObject *weak_vtable(PyObject *, PyObject *cap) {
    if (!episode(cap)) return nullptr;
    auto link = static_cast<WeakLink *>(PyCapsule_GetContext(cap));
    if (!link) {
        link = new WeakLink{cap};
        PyCapsule_SetContext(cap, link);
    }
    auto weak = PyCapsule_New(link, weak_name, destroy_link);
    if (weak) ++link->refs;
    return weak;
}
PyObject *resolve_vtable(PyObject *, PyObject *link) {
    if (!PyCapsule_IsValid(link, weak_name) || PyCapsule_GetDestructor(link) != destroy_link)
        return invalid("expected a CPU vtable reference");
    auto cap = static_cast<WeakLink *>(PyCapsule_GetPointer(link, weak_name))->borrowed;
    return Py_NewRef(cap ? cap : Py_None);
}

PyObject *export_gemm_vtable(PyObject *module, PyObject *args, PyObject *kwargs) {
    static const char *names[] = {"kind", "a_packed", "b_packed", "k", "workers",
                                  "engine_id", "ref_out", "m", "n", "fast_only", nullptr};
    PyObject *type, *left, *right, *ref = Py_None, *rows = nullptr, *cols = nullptr;
    Py_ssize_t k;
    const char *engine = "cpu";
    int workers = 0, fast_only = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOOn|isOOOp", const_cast<char **>(names),
            &type, &left, &right, &k, &workers, &engine, &ref, &rows, &cols, &fast_only)) return nullptr;
    Py_ssize_t m = rows ? PyLong_AsSsize_t(rows) : 0;
    Py_ssize_t n = cols ? PyLong_AsSsize_t(cols) : 0;
    if ((rows && m <= 0) || (cols && n <= 0)) return invalid("invalid GEMM dimensions");
    int kind = -1;
    if (PyUnicode_Check(type)) {
        constexpr const char *kinds[] = {"bf16", "fp32", "int8", "bf16_za16", "fp16_za16"};
        for (int i = 0; i < 5; ++i)
            if (!PyUnicode_CompareWithASCIIString(type, kinds[i])) kind = i;
    } else {
        auto index = PyLong_AsLong(type);
        if (index >= 0 && index < 5) kind = int(index);
    }
    if (kind < 0 || k <= 0 || workers < 0 || (kind == 2 && k >= 131072) ||
        !*engine || std::strlen(engine) >= 64) return invalid("invalid GEMM export parameters");
    View a, b, reference;
    const size_t step = steps[kind];
    if (!a.get(left, formats[kind], 4) || !b.get(right, formats[kind], 4) ||
        a[1] != (k+step-1)/step || b[1] != a[1] || a[2] != 32 || b[2] != 32 ||
        a[3] != step || b[3] != step) return invalid("invalid packed GEMM operands");
    if (ref != Py_None) {
        const bool raw = PyBytes_Check(ref) || PyByteArray_Check(ref) ||
                         (PyMemoryView_Check(ref) && PyMemoryView_GET_BUFFER(ref)->itemsize == 1);
        if (!reference.get(ref, raw ? "B" : kind == 2 ? "i" : "f", raw ? 1 : 2))
            return invalid("invalid GEMM reference");
        if (!raw) {
            if (!m) m = reference[0];
            if (!n) n = reference[1];
            if (size_t(m) != reference[0] || size_t(n) != reference[1])
                return invalid("invalid GEMM reference shape");
        }
    }
    if (!m) m = a[0] * 32;
    if (!n) n = b[0] * 32;
    if (m <= 0 || n <= 0 || (size_t(m)+31)/32 != a[0] || (size_t(n)+31)/32 != b[0] ||
        m > PY_SSIZE_T_MAX / 4 / n || (ref != Py_None && reference.v.len != m*n*4))
        return invalid("invalid GEMM output dimensions or reference size");

    auto x = std::make_unique<CpuEpisode>();
    x->pools = get_pools(module);
    std::strcpy(x->engine, engine);
    x->kind = kind;
    x->m = m;
    x->n = n;
    x->k = k;
    x->table = {SELKIE_RT_ABI_VERSION, sizeof(Table), 0, x.get(), cpu_submit, cpu_wait,
                cpu_wipe_and_verify, cpu_device_info, cpu_destroy_ctx};
    // Finish all buffer allocations before copying any episode data.
    x->a.allocate(a.v.len);
    x->b.allocate(b.v.len);
    x->out.allocate(m*n*4);
    if (ref != Py_None) x->ref.allocate(reference.v.len);
    x->count = target_workers(x->a.bytes + x->b.bytes + x->out.bytes, workers, fast_only);
    {
        std::lock_guard guard(x->pools->submit);
        if (!x->active()) throw std::runtime_error("CPU runtime quarantined");
        x->pools->select(x->count);
        std::memcpy(x->a.data, a.v.buf, x->a.bytes);
        std::memcpy(x->b.data, b.v.buf, x->b.bytes);
        std::memset(x->out.data, 0, x->out.bytes);
        if (x->ref.data) std::memcpy(x->ref.data, reference.v.buf, x->ref.bytes);
        x->fn = gemm_kernel(kind, x->a.data, x->a.bytes, x->b.data, x->b.bytes);
        ++g_live_vtable_episodes;
    }
    auto *owner = x.release();
    auto cap = PyCapsule_New(&owner->table, capsule_name, destroy_capsule);
    if (!cap) cpu_destroy_ctx(owner);
    return cap;
}

PyObject *read_vtable_output(PyObject *, PyObject *cap) {
    auto x = episode(cap);
    if (!x) return nullptr;
    // Only the validated dimensions remain immutable across a concurrent wipe.
    const auto size = x->m * x->n * 4;
    std::unique_ptr<PyObject, decltype(&Py_DecRef)> bytes(
        PyBytes_FromStringAndSize(nullptr, size), Py_DecRef);
    if (!bytes) return nullptr;
    auto dst = PyBytes_AS_STRING(bytes.get());
    {
        ReleaseGil release;
        std::lock_guard guard(x->pools->submit);
        if (!x->active()) throw std::runtime_error("CPU vtable closed or quarantined");
        std::memcpy(dst, x->out.data, size);
    }
    return bytes.release();
}
PyObject *vtable_last_stats(PyObject *, PyObject *cap) {
    auto x = episode(cap);
    if (!x) return nullptr;
    // Building the dictionary can run GC and destroy another capsule.
    unsigned long long ticks, hw_ns, checksum;
    bool parity_ok, closed, quarantined;
    {
        ReleaseGil release;
        std::lock_guard guard(x->pools->submit);
        ticks = x->ticks;
        hw_ns = x->hw_ns;
        checksum = x->checksum;
        parity_ok = x->parity_ok;
        closed = x->closed;
        quarantined = x->receipt.quarantined || g_quarantined.load();
    }
    return Py_BuildValue("{s:K,s:K,s:K,s:O,s:O,s:O}",
        "ticks", ticks, "hw_ns", hw_ns, "checksum", checksum,
        "parity_ok", parity_ok ? Py_True : Py_False, "closed", closed ? Py_True : Py_False,
        "quarantined", quarantined ? Py_True : Py_False);
}
PyObject *close_vtable(PyObject *, PyObject *cap) {
    auto x = episode(cap);
    if (!x) return nullptr;
    Receipt r;
    {
        ReleaseGil release;
        std::lock_guard guard(x->pools->submit);
        r = x->close(false);
    }
    return Py_BuildValue("{s:K,s:K,s:I,s:I,s:O,s:O,s:O,s:i,s:i,s:O}",
        "verify_zero_u64", static_cast<unsigned long long>(r.verify_zero_u64),
        "wiped_bytes", static_cast<unsigned long long>(r.wiped_bytes),
        "allocation_count", r.allocation_count, "wiped_allocation_count", r.wiped_allocation_count,
        "verified_zero", r.verified_zero ? Py_True : Py_False,
        "residency_detached", r.residency_detached ? Py_True : Py_False,
        "quarantined", r.quarantined ? Py_True : Py_False, "live_resources", r.live_resources,
        "status", r.status, "clean", r.status ? Py_False : Py_True);
}

PyObject *moe(PyObject *module, PyObject *args) {
    int kind, workers;
    PyObject *px, *pi, *pc, *ps, *pe, *pq, *po;
    int fast_only = 0;
    if (!PyArg_ParseTuple(args, "iOOOOOOOi|p", &kind, &px, &pi, &pc, &ps, &pe, &pq, &po, &workers, &fast_only))
        return nullptr;
    View x, ids, codes, scales, extra, sx, out;
    const bool i8 = kind == 2;
    if (kind < 0 || kind > 2 || workers < 0 || !x.get(px, i8 ? "b" : "f", 2) ||
        !ids.get(pi, "i", 2) || !codes.get(pc, i8 ? "b" : "I", 3) ||
        !scales.get(ps, i8 ? "f" : kind ? "B" : "efH", i8 ? 2 : 3) ||
        !out.get(po, "f", 3, true)) return invalid("invalid routed operands");
    size_t m = x[0], k = x[1], n = codes[1], e = codes[0], top = ids[1];
    if (ids[0] != m || out[0] != m || out[1] != top || out[2] != n ||
        scales[0] != e || scales[1] != n || codes[2] != (i8 ? k : k/8) ||
        (i8 && (k >= 131072 || !sx.get(pq, "f", 1) || sx[0] != m || pe != Py_None)) ||
        (!i8 && (k % (kind ? 16 : 64) || scales[2] != k/(kind ? 16 : 64))) ||
        (kind == 1 && (!extra.get(pe, "f", 1) || extra[0] != e)) ||
        (!kind && pe != Py_None && (!extra.get(pe, "efH", 3) || extra[0] != e ||
                                    extra[1] != n || extra[2] != k/64)))
        return invalid("invalid routed dimensions or possible int32 overflow");
    for (auto src : {&x, &ids, &codes, &scales, &extra, &sx})
        if (out.overlaps(*src)) return invalid("aliased output");
    for (size_t i = 0; i < m * top; ++i)
        if (size_t(ids.ptr<int32_t>()[i]) >= e) return invalid("invalid expert index");
    if (!kind) {
        auto finite = [](const View &v) {
            if (!v.v.obj) return true;
            const auto fmt = v.v.format[0];
            const auto mask = fmt == 'H' ? 0x7f80u : fmt == 'e' ? 0x7c00u : 0x7f800000u;
            const auto size = size_t(v.v.len / v.v.itemsize);
            for (size_t j = 0; j < size; ++j) {
                auto bits = fmt == 'f' ? std::bit_cast<uint32_t>(v.ptr<float>()[j]) : v.ptr<uint16_t>()[j];
                if ((bits & mask) == mask) return false;
            }
            return true;
        };
        bool valid;
        {
            ReleaseGil release;
            valid = finite(scales) && finite(extra);
        }
        if (!valid) return invalid("nonfinite Q4 affine parameter");
    }
    Moe job{kind, x.v.buf, ids.ptr<int32_t>(), codes.v.buf, scales.v.buf, extra.v.buf,
            sx.ptr<float>(), out.ptr<float>(), m, top, n, k,
            scales.v.format[0], extra.v.obj ? extra.v.format[0] : char(0), e};
#ifdef SELKIE_NEON
    Task fn = neon_moe;
#else
    Task fn = portable_moe;
#endif
    launch(module, x.v.len + size_t(codes.v.len / e) * m * top + out.v.len, workers, fn, &job, fast_only);
    if (job.invalid_id.load()) return invalid("invalid expert index");
    Py_RETURN_NONE;
}

PyObject *vector_op(PyObject *module, PyObject *args) {
    int kind, workers, bf;
    Py_ssize_t group;
    float p, q;
    PyObject *px, *pw, *pa, *po;
    int fast_only = 0;
    if (!PyArg_ParseTuple(args, "iOOOOnffpi|p", &kind, &px, &pw, &pa, &po, &group,
                          &p, &q, &bf, &workers, &fast_only)) return nullptr;
    View x, weight, aux, out;
    if (kind < 0 || kind > 2 || workers < 0 || !x.get(px, "f", 2) ||
        !out.get(po, "f", 2, true) || x[0] != out[0] || x[1] != out[1] ||
        (pw != Py_None && !weight.get(pw, "f", 1)) ||
        (pa != Py_None && !aux.get(pa, "f", 1)) ||
        out.overlaps(x) || out.overlaps(weight) || out.overlaps(aux))
        return invalid("invalid vector storage");
    const size_t width = x[1], count = x[0] * width;
    size_t nw = weight.v.len/4, na = aux.v.len/4;
    if (group <= 0 || size_t(group) > width ||
        (!kind && (width % group || (nw && nw != width && nw != size_t(group)) || (na && na != count))) ||
        (kind == 1 && (nw * 2 != size_t(group) || na != x[0])) ||
        (kind == 2 && nw != count)) return invalid("invalid vector dimensions");
    Vector job{kind, x.ptr<float>(), weight.ptr<float>(), aux.ptr<float>(), out.ptr<float>(),
               x[0], width, size_t(group), nw, p, q, bool(bf)};
#ifdef SELKIE_NEON
    Task fn = neon_vector;
#else
    Task fn = portable_vector;
#endif
    launch(module, x.v.len + weight.v.len + aux.v.len + out.v.len, workers, fn, &job, fast_only);
    Py_RETURN_NONE;
}

PyObject *wipe(PyObject *module, PyObject *args) {
    PyObject *slabs;
    int fault;
    int fast_only = 0;
    if (!PyArg_ParseTuple(args, "O!p|p", &PyTuple_Type, &slabs, &fault, &fast_only)) return nullptr;
    const size_t count = PyTuple_GET_SIZE(slabs);
    std::vector<View> pinned(count);
    std::vector<View *> writable;
    writable.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        if (pinned[i].get(PyTuple_GET_ITEM(slabs, i), "B", 1, true))
            writable.push_back(&pinned[i]);
        else
            PyErr_Clear();  // Continue exporting the remaining slabs.
    }
    const bool failed = writable.size() != count;
    uint64_t nz = 0;
    int erase_rc = 0;
    // Cleanup remains available to other live episodes after quarantine.
    with_submission_lock(module, [&](Pools &p) {
        p.clear_tiles(fast_only);
        for (auto s : writable) erase_rc |= secure_erase(s->v.buf, s->v.len);
        if (fault && !writable.empty() && writable.back()->v.buf) {
            auto last = writable.back();
            last->ptr<uint8_t>()[last->v.len - 1] = 1;
        }
        for (auto s : writable) {
            if (s->v.buf) nz |= verify_zero(s->v.buf, s->v.len);
        }
        if (nz || failed || erase_rc) {
            g_quarantined.store(true, std::memory_order_release);
            if (nz || erase_rc) {
                for (auto s : writable) erase_rc |= secure_erase(s->v.buf, s->v.len);
            }
        }
    });
    if (failed) return invalid("expected writable byte slab");
    return PyLong_FromLong(erase_rc ? erase_rc : (nz != 0));
}

void noop(void *, int, int) noexcept {}
PyObject *barrier(PyObject *module, PyObject *args) {
    int repeats, wide, workers = 0;
    if (!PyArg_ParseTuple(args, "ip|i", &repeats, &wide, &workers)) return nullptr;
    if (workers < 0 || repeats <= 0 || repeats > 100000) return invalid("invalid repetition count");
    std::vector<uint64_t> samples(repeats);
    submit(module, [&](Pools &p) {
        auto &pool = p.select(wide ? max_workers : 12);
        pool.dispatch(noop, nullptr, workers);
        for (auto &sample : samples) {
            const auto start = timestamp_ns();
            pool.dispatch(noop, nullptr, workers);
            sample = timestamp_ns() - start;
        }
    });
    auto mid = samples.begin() + repeats / 2;
    std::nth_element(samples.begin(), mid, samples.end());
    return PyFloat_FromDouble(*mid / 1000.);
}

struct Sweep {
    const uint8_t *src;
    uint8_t *dst;
    size_t bytes;
    int mode;
    uint64_t sums[max_workers]{};
};
void sweep(void *ctx, int tid, int workers) noexcept {
    auto &s = *static_cast<Sweep *>(ctx);
    size_t start = s.bytes * tid / workers, end = s.bytes * (tid + 1) / workers;
    if (s.mode == 2) std::memcpy(s.dst + start, s.src + start, end - start);
    else if (s.mode == 1) std::memset(s.dst + start, 1, end - start);
    else {
        uint64_t sum = 0;
        for (size_t j = start; j < end; ++j) sum += s.src[j];
        s.sums[tid] = sum;
    }
}

PyObject *memory(PyObject *module, PyObject *args) {
    PyObject *src, *dst;
    int mode, workers;
    int fast_only = 0;
    if (!PyArg_ParseTuple(args, "OOii|p", &src, &dst, &mode, &workers, &fast_only)) return nullptr;
    View a, b;
    if (workers < 0 || mode < 0 || mode > 2 || !a.get(src, "B", 1) || !b.get(dst, "B", 1, true) ||
        a[0] != b[0] || b.overlaps(a)) return invalid("invalid sweep storage");
    Sweep job{a.ptr<uint8_t>(), b.ptr<uint8_t>(), a[0], mode};
    launch(module, a[0], workers, sweep, &job, fast_only);
    uint64_t total = 0;
    for (auto sum : job.sums) total += sum;
    return PyLong_FromUnsignedLongLong(total);
}

template<auto F, typename... Extra>
PyObject *checked(PyObject *module, PyObject *args, Extra... extra) {
    if (static_cast<State *>(PyModule_GetState(module))->owner != getpid()) {
        PyErr_SetString(PyExc_RuntimeError, "CPU pool inherited across fork, create a fresh runner");
        return nullptr;
    }
    try { return F(module, args, extra...); }
    catch (const std::bad_alloc &) { return PyErr_NoMemory(); }
    catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}
PyMethodDef methods[] = {
    {"device_info", checked<info>, METH_NOARGS, nullptr},
    {"rusage_snapshot", checked<rusage_snapshot>, METH_NOARGS, nullptr},
    {"worker_count", checked<worker_count>, METH_VARARGS, nullptr},
    {"open_episode", checked<open_episode>, METH_NOARGS, nullptr},
    {"is_quarantined", checked<is_quarantined>, METH_NOARGS, nullptr},
    {"reset_quarantine_for_test", checked<reset_quarantine_for_test>, METH_NOARGS, nullptr},
    {"pack", checked<pack>, METH_VARARGS, nullptr},
    {"gemm", checked<gemm>, METH_VARARGS, nullptr},
    {"export_gemm_vtable", _PyCFunction_CAST((checked<export_gemm_vtable, PyObject *>)),
        METH_VARARGS | METH_KEYWORDS, nullptr},
    {"read_vtable_output", checked<read_vtable_output>, METH_O, nullptr},
    {"vtable_last_stats", checked<vtable_last_stats>, METH_O, nullptr},
    {"close_vtable", checked<close_vtable>, METH_O, nullptr},
    {"_weak_vtable", checked<weak_vtable>, METH_O, nullptr},
    {"_resolve_vtable", checked<resolve_vtable>, METH_O, nullptr},
    {"_bf16_requires_portable", checked<check_bf16_panel>, METH_O, nullptr},
    {"moe", checked<moe>, METH_VARARGS, nullptr},
    {"vector", checked<vector_op>, METH_VARARGS, nullptr},
    {"wipe", checked<wipe>, METH_VARARGS, nullptr},
    {"barrier_us", checked<barrier>, METH_VARARGS, nullptr},
    {"memory_sweep", checked<memory>, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};

void shutdown(void *module) {
    auto state = static_cast<State *>(PyModule_GetState(static_cast<PyObject *>(module)));
    if (state && state->owner == getpid()) std::destroy_at(state);
}
PyModuleDef definition = {
    PyModuleDef_HEAD_INIT, "_selkie_cpu_sme", nullptr, sizeof(State),
    methods, nullptr, nullptr, nullptr, shutdown
};
}  // namespace

PyMODINIT_FUNC PyInit__selkie_cpu_sme() {
    auto module = PyModule_Create(&definition);
    if (!module) return nullptr;
    auto state = static_cast<State *>(PyModule_GetState(module));
    std::construct_at(state);
    state->owner = getpid();
    try { state->pools = std::make_shared<Pools>(g_submit()); }
    catch (const std::exception &e) {
        Py_DECREF(module);
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
    return module;
}
