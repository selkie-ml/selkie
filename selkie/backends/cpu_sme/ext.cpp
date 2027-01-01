#define __STDC_WANT_LIB_EXT1__ 1
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#ifdef _WIN32
#include <malloc.h>
#include <process.h>
static inline int process_id() noexcept { return _getpid(); }
#else
#include <unistd.h>
static inline pid_t process_id() noexcept { return getpid(); }
#endif
#include <bit>
#include <memory>
#include <vector>
#include "cpu58_core.h"
#include "cpu58_lut.h"
#include <cfenv>
#include <numeric>
#include "wipe.h"
#include "../selkie_rt/rt_engine_vtable.h"
#if defined(SELKIE_PORTABLE) && !defined(CPU58_EXE)
// The standalone vtable harness links only ext.cpp and portable_kernels.cpp.
// Keep the scalar leaves available in that two-source embedding as well.
#include "cpu58_lut.cpp"
#include "cpu58_ragged.cpp"
#include "cpu58_ops.cpp"
#endif
#ifdef SELKIE_NEON
#include <arm_neon.h>
#endif
#ifdef __APPLE__
#include <libproc.h>
#include <mach/mach_time.h>
#include <sys/resource.h>
#endif


namespace {
// Separate module instances of this extension share the quarantine fence.
std::mutex &g_submit() {
    static auto *fence = new std::mutex;
    return *fence;
}

std::atomic<int> g_live_vtable_episodes{0};
struct State { std::shared_ptr<Pools> pools; decltype(process_id()) owner; };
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
        try {
            work(p);
            if (g_quarantined.load(std::memory_order_acquire))
                throw std::runtime_error("CPU scratch verification failed");
        } catch (...) {
            p.clear_tiles();
            throw;
        }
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

PyObject *timing(double v) {
    return v < 0 ? Py_NewRef(Py_None) : PyFloat_FromDouble(v);
}
PyObject *profile_dict(const CpuIsaProfile &p) {
    auto tiers = PyList_New(p.ntier), ids = PyList_New(p.allowed), sync = PyList_New(CPU58_MAX_TEAM+1);
    if (!tiers || !ids || !sync) {
        Py_XDECREF(tiers); Py_XDECREF(ids); Py_XDECREF(sync);
        return nullptr;
    }
    for (unsigned i = 0; i < p.ntier; ++i) {
        const auto &t = p.tier[i];
        PyList_SET_ITEM(tiers, i, Py_BuildValue("{s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:I}",
            "tag", t.tag, "cores", t.cores, "per_cluster", t.per_cluster, "l1d_kib", t.l1d_kib,
            "l2_kib", t.l2_kib, "id0", t.id0, "nids", t.nids, "flags", t.flags));
    }
    for (unsigned i = 0; i < p.allowed; ++i) PyList_SET_ITEM(ids, i, PyLong_FromLong(p.cpu_ids[i]));
    for (unsigned i = 0; i <= CPU58_MAX_TEAM; ++i) PyList_SET_ITEM(sync, i, timing(p.sync_ns[i]));
    if (PyErr_Occurred()) {
        Py_DECREF(tiers); Py_DECREF(ids); Py_DECREF(sync);
        return nullptr;
    }
    return Py_BuildValue("{s:I,s:I,s:I,s:I,s:K,s:K,s:K,s:K,s:I,s:I,s:O,s:I,s:I,s:I,s:I,"
                         "s:N,s:N,s:N,s:N,s:N,s:N,s:N}",
        "abi",p.abi,"size",p.size,"arch",p.arch,"tile",p.tile,
        "built",(unsigned long long)p.built,"reported",(unsigned long long)p.reported,
        "tested",(unsigned long long)p.tested,"usable",(unsigned long long)p.usable,
        "svl_bytes",p.svl_bytes,"amx_tile_cfg_supported",p.amx_tile_cfg_supported,
        "hard_affinity",p.hard_affinity ? Py_True : Py_False,
        "ncpu",p.ncpu,"allowed",p.allowed,"fast_cap",p.fast_cap,"wide_cap",p.wide_cap,
        "scalar_fp_in_stream_penalty_x",timing(p.penalty),"pair_ns",timing(p.pair_ns),
        "zero_ns",timing(p.zero_ns),"cross_ns",timing(p.cross_ns),"tiers",tiers,"cpu_ids",ids,"sync_ns",sync);
}

PyObject *info(PyObject *module, PyObject *) {
    struct Stats {
        CpuIsaProfile profile;
        Cpu58ProbeInfo probe;
        Last58 last;
        int active, capacity, parked, pins, errors;
        bool wide, fast, full;
        unsigned long long dispatches, barrier, skew;
    };
    auto s = with_submission_lock(module, [](Pools &p) {
        auto &pool = p.last();
        return Stats{p.profile,p.probe,p.stats,pool.active(),pool.capacity(),pool.parked(),
            pool.pin_errors(),pool.qos_errors(),p.wide_allocated(),p.using_fast(),p.benchmark_full(),
            pool.dispatches(),pool.barrier_ns(),pool.skew_ns()};
    });
    const auto &p = s.profile;
    const auto &l = s.last;
    auto boolean = [](bool b) { return b ? Py_True : Py_False; };
    const bool sme = p.tile == C58_SME && (p.usable & C58_SME2);
    auto last = Py_BuildValue("{s:i,s:i,s:i,s:i,s:i,s:O,s:N,s:N,s:N,s:K,s:z}",
        "op",l.op,"kernel",l.kernel,"contract",l.contract,"regime",l.regime,"workers",l.workers,
        "predicted_ns",Py_None,"wall_ns",timing(l.wall),"pack_ns",timing(l.pack),"scan_ns",timing(l.scan),
        "traffic_bytes",(unsigned long long)l.traffic,"fallback_reason",l.reason);
    auto pool = Py_BuildValue("{s:i,s:i,s:O,s:i,s:i,s:i,s:K,s:O}",
        "capacity",s.capacity,"active",s.active,"owner_participates",Py_True,"parked",s.parked,
        "pin_errors",s.pins,"qos_errors",s.errors,"completion_skew_ns",s.skew,"benchmark_full",boolean(s.full));
    auto probe = Py_BuildValue("{s:i,s:K,s:i,s:O}","status",s.probe.status,
        "failed_mask",(unsigned long long)s.probe.failed_mask,"permission_errno",s.probe.permission_errno,
        "inspection_passed",boolean(s.probe.inspection_passed));
#ifdef __APPLE__
    const char *qos = s.fast ? "USER_INTERACTIVE" : "DEFAULT";
#else
    const char *qos = p.hard_affinity ? "affinity" : "default";
#endif
    return Py_BuildValue("{s:i,s:O,s:s,s:i,s:K,s:K,s:i,s:I,s:I,s:O,s:O,s:I,s:I,s:I,s:O,s:O,s:O,s:O,s:i,"
                         "s:N,s:N,s:N,s:N}",
        "actual_workers",s.active,"wide_pool_allocated",boolean(s.wide),"qos",p.usable ? qos : "portable",
        "qos_errors",s.errors,"wake_generations",s.dispatches,"last_barrier_ns",s.barrier,
        "spin_budget_ns",500000,"ncpu",p.ncpu,"svl_bytes",p.svl_bytes,"has_sme2",boolean(sme),
        "has_neon",boolean(p.usable & C58_NEON),"max_spin_workers",p.wide_cap,
        "fast_tier_workers",p.fast_cap,"wide_tier_workers",p.wide_cap,"portable_only",boolean(!p.usable),
        "quarantined",boolean(g_quarantined.load()),"bf16_za16",boolean(sme && (p.usable & C58_B16B16)),
        "fp16_za16",boolean(sme && (p.usable & C58_F16F16)),"live_episodes",g_live_vtable_episodes.load(),
        "profile58",profile_dict(p),"last58",last,"probe58",probe,"pool58",pool);
}

// Process counters include all worker threads. Never sample inside a kernel.
PyObject *rusage_snapshot(PyObject *, PyObject *) {
    unsigned long long cycles = 0, instructions = 0, energy = 0, ticks = 0, hz = 0;
    const char *source = "fallback";
#if defined(__APPLE__) && defined(RUSAGE_INFO_V2)
    bool sampled = false;
#ifdef RUSAGE_INFO_V6
    struct rusage_info_v6 v6{};
    if (proc_pid_rusage(process_id(), RUSAGE_INFO_V6, reinterpret_cast<rusage_info_t *>(&v6)) == 0) {
        cycles = v6.ri_cycles;
        instructions = v6.ri_instructions;
        energy = v6.ri_energy_nj;
        source = "proc_pid_rusage_v6";
        sampled = true;
    }
#endif
#ifdef RUSAGE_INFO_V4
    // The running kernel may predate the build SDK. Never use a partial V6 result.
    struct rusage_info_v4 v4{};
    if (!sampled && proc_pid_rusage(process_id(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t *>(&v4)) == 0) {
        cycles = v4.ri_cycles;
        instructions = v4.ri_instructions;
        source = "proc_pid_rusage_v4";
        sampled = true;
    }
#else
    struct rusage_info_v2 v2{};
    if (!sampled && proc_pid_rusage(process_id(), RUSAGE_INFO_V2, reinterpret_cast<rusage_info_t *>(&v2)) == 0) {
        source = "proc_pid_rusage_v2";  // No retired instruction or cycle fields.
        sampled = true;
    }
#endif
    if (sampled) {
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
    }
#endif
    const unsigned long long wall = timestamp_ns();
    const bool ok = cycles && instructions;
    auto number = [](unsigned long long value) {
        return value ? PyLong_FromUnsignedLongLong(value) : Py_NewRef(Py_None);
    };
    return Py_BuildValue("{s:O,s:O,s:N,s:N,s:N,s:N,s:N,s:N,s:N,s:K,s:s}",
        "supported", ok ? Py_True : Py_False, "available", ok ? Py_True : Py_False, "cycles", number(cycles),
        "instructions", number(instructions), "energy_nj", number(energy),
        "cntvct", number(ticks), "cntfrq_hz", number(hz),
        "cntvct_ns", hz ? PyFloat_FromDouble(ticks * (1e9 / hz)) : Py_NewRef(Py_None),
        "freq_ghz", hz ? PyFloat_FromDouble(hz / 1e9) : Py_NewRef(Py_None),
        "wall_ns", wall, "source", source);
}

PyObject *invalid(const char *message) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, message);
    return nullptr;
}
PyObject *worker_count(PyObject *module, PyObject *args) {
    Py_ssize_t bytes;
    int workers;
    int fast_only = 0, full = 0;
    if (!PyArg_ParseTuple(args, "ni|pp", &bytes, &workers, &fast_only, &full)) return nullptr;
    if (bytes < 0 || workers < 0) return invalid("invalid worker request");
    return PyLong_FromLong(get_pools(module)->target(workers, fast_only, full));
}
inline char canonical_buffer_format(char fmt, Py_ssize_t itemsize) noexcept {
    if (fmt == 'l' && itemsize == 8) return 'q';
    if (sizeof(long) == 4 && itemsize == 4) {
        if (fmt == 'l') return 'i';
        if (fmt == 'L') return 'I';
    }
    return fmt;
}

struct View {
    Py_buffer v{};
    View() = default;
    View(const View &) = delete;
    ~View() { if (v.obj) PyBuffer_Release(&v); }
    char format() const noexcept { return canonical_buffer_format(v.format[0], v.itemsize); }
    bool get(PyObject *obj, const char *formats, int dims, bool write = false) {
        if (PyObject_GetBuffer(obj, &v, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT |
                               (write ? PyBUF_WRITABLE : 0))) return false;
        if (dims == -1) dims = v.ndim;
        if (!v.buf || !v.shape || dims < 1 || v.ndim != dims || !v.format || !v.format[0] || v.format[1])
            return false;
        const char fmt = format();
        if (!strchr(formats, fmt)) return false;
        auto item = fmt == 'B' || fmt == 'b' ? 1 : fmt == 'e' || fmt == 'H' ? 2 :
                    fmt == 'd' || fmt == 'q' ? 8 : 4;
        if (v.itemsize != item || uintptr_t(v.buf) % item) return false;
        Py_ssize_t bytes = item;
        for (int i = 0; i < dims; ++i) {
            if (v.shape[i] <= 0 || v.shape[i] > PY_SSIZE_T_MAX / bytes) return false;
            bytes *= v.shape[i];
        }
        return bytes == v.len && uintptr_t(v.buf) <= UINTPTR_MAX - size_t(bytes);
    }
    size_t operator[](int i) const { return size_t(v.shape[i]); }
    size_t size() const { return size_t(v.len/v.itemsize); }
    bool same(const View &other, int start = 0) const {
        return format() == other.format() && v.ndim == other.v.ndim &&
               std::equal(v.shape+start,v.shape+v.ndim,other.v.shape+start);
    }
    decode58::Input input() const { return {v.buf,v.obj ? format() : char(0)}; }
    template<class T> T *ptr() const { return static_cast<T *>(v.buf); }
    bool overlaps(const View &other) const {
        if (!other.v.obj) return false;
        return uintptr_t(v.buf) < uintptr_t(other.v.buf) + other.v.len &&
               uintptr_t(other.v.buf) < uintptr_t(v.buf) + v.len;
    }
};

void launch(PyObject *module, size_t, int workers, Task task, void *ctx, bool fast_only, bool full) {
    submit(module, [&](Pools &p) {
        const int count = p.target(workers, fast_only, full);
        p.select(count, full).dispatch(task, ctx, count);
    });
}

constexpr int steps[] = {2, 1, 4, 1, 1, 2};
constexpr const char *formats[] = {"H", "f", "b", "H", "e", "e"};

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
    int fast_only = 0, full = 0;
    if (!PyArg_ParseTuple(args, "iOOpi|pp", &kind, &s, &d, &transpose, &workers, &fast_only, &full)) return nullptr;
    View src, dst;
    const bool bf = kind == 0 || kind == 3;
    if (kind < 0 || kind >= 6 || workers < 0 || !src.get(s, bf ? "Hf" : formats[kind], 2) ||
        !dst.get(d, formats[kind], 4, true) || dst.overlaps(src))
        return invalid("invalid panel storage");
    size_t step = steps[kind];
    if (dst[0] != (src[transpose] + 31) / 32 || dst[1] != (src[!transpose] + step - 1) / step ||
        dst[2] != 32 || dst[3] != step) return invalid("invalid panel dimensions");
    Pack job{src, dst, bool(transpose), int(step)};
    Task fn = bf && src.v.itemsize == 4 ? pack_panels<uint16_t, true> :
              kind == 1 ? pack_panels<float> : kind == 2 ? pack_panels<int8_t> : pack_panels<uint16_t>;
    launch(module, src.v.len + dst.v.len, workers, fn, &job, fast_only, full);
    Py_RETURN_NONE;
}

// Widening BFMOPA with FPCR.EBF=0 flushes subnormal inputs and results.
// Guard independently of each pool thread's FPCR. Nonzero BF16 magnitudes
// >= 2^-56 are multiples of 2^-63, hence products and sums are multiples of
// 2^-126 even after cancellation. Use portable FMA outside this safe range.
bool bf16_requires_portable(const void *panel, size_t bytes, [[maybe_unused]] bool exceptional = true) noexcept {
    const auto *bits = static_cast<const uint16_t *>(panel);
    constexpr unsigned threshold = (127 - 56) << 7;
    const size_t n = bytes / sizeof(uint16_t);
    size_t i = 0;
    unsigned tiny = 0;
#ifdef SELKIE_NEON
    auto test = [=](const uint16_t *p) {
        const auto magnitude = vandq_u16(vld1q_u16(p), vdupq_n_u16(0x7fff));
        // Both signs of zero wrap to 0xffff, outside the tiny range.
        auto bad = vcltq_u16(vsubq_u16(magnitude, vdupq_n_u16(1)), vdupq_n_u16(threshold - 1));
        return exceptional ? vorrq_u16(bad, vcgeq_u16(magnitude,vdupq_n_u16(0x7f80))) : bad;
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
        tiny |= ((bits[i] & 0x7fffu) - 1u < threshold - 1u) || (exceptional && (bits[i]&0x7fff) >= 0x7f80);
    return tiny != 0;
}

PyObject *check_bf16_panel(PyObject *, PyObject *arg) {
    View panel;
    if (!panel.get(arg, "H", 4)) return invalid("invalid BF16 panel");
    // Preserve the legacy diagnostic's tiny-value predicate. Dispatch also
    // excludes exceptional values and unsupported floating-point modes.
    return PyBool_FromLong(bf16_requires_portable(panel.v.buf, panel.v.len, false));
}

bool fp_env58() noexcept {
#if defined(__aarch64__)
    uint64_t fpcr;
    asm volatile("mrs %0, fpcr" : "=r"(fpcr));
    return !(fpcr & ((3u<<22)|(1u<<24)|(1u<<19)|3u));
#elif defined(_WIN32)
    return !(_mm_getcsr() & 0xe040u);
#elif defined(__x86_64__)
    uint32_t csr;
    asm volatile("stmxcsr %0" : "=m"(csr));
    return !(csr & 0xe040u);
#else
    return std::fegetround() == FE_TONEAREST;
#endif
}

struct Bf16Scan {
    const void *a, *b;
    size_t a_bytes, b_bytes;
    ScanSlot *flags;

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
        job.flags[tid].unsafe = !fp_env58() || slice(job.a, job.a_bytes) || slice(job.b, job.b_bytes);
    }
};

struct Choice {
    Task fn = portable_gemm;
    int kernel = C58_SCALAR;
    Task cleanup = nullptr;
    const char *reason = nullptr;
    int64_t scan = -1;
};

int contract58(int kind, int policy) {
    if (kind == 2) {
        return (policy == 0 || policy == C58_ORDERED || policy == C58_BOUNDED ||
                policy == C58_INT_EXACT) ? C58_INT_EXACT : 0;
    }
    if (policy < 0 || policy > C58_FULL_K || (policy == C58_FULL_K && kind != 0)) return 0;
    if (kind == 3 || kind == 4) return policy == C58_ORDERED ? 0 : C58_LOW16;
    return policy ? policy : C58_BOUNDED;
}
#ifdef SELKIE_SME2
void checked_sme(void *ctx, int tid, int width) noexcept {
    // Linux streaming vector length is thread-local. Never interpret a
    // 64-byte panel with another SVL.
    if (sme_svl() == 64) sme_gemm(ctx, tid, width);
    else {
        const auto &g = *static_cast<Gemm *>(ctx);
        const auto across = (g.n+31)/32;
        for (size_t i = tid; i < ((g.m+31)/32)*across; i += width) {
            const size_t m = i/across*32, n = i%across*32;
            const size_t step = steps[g.kind], stride = (g.k+step-1)/step*step*(g.kind == 2 ? 1 : g.kind == 1 ? 4 : 2);
            for (size_t j = m; j < std::min(m+32,g.m); ++j) {
                Gemm row = g;
                row.a = static_cast<const char *>(g.a)+m*stride;
                row.b = static_cast<const char *>(g.b)+n*stride;
                row.n = std::min<size_t>(32,g.n-n);
                row.m = j-m+1;
                row.out = static_cast<char *>(g.out)+4*(j*g.n+n-(j-m)*row.n);
                portable_gemm(&row, j-m, 32);
            }
        }
    }
}
#endif
Choice gemm_kernel(Pools &p, const Gemm &g, size_t ab, size_t bb,
                   int w, bool full, int contract) {
    Choice c;
    [[maybe_unused]] const auto mask = p.profile.usable;
    if (!g.kind) {
        const auto start = timestamp_ns();
        bool unsafe = !fp_env58();
        if (w > 1 && ab+bb >= (1u<<20)) {
            Bf16Scan scan{g.a,g.b,ab,bb,p.flags};
            for (int i = 0; i < w; ++i) p.flags[i].unsafe = false;
            p.select(w,full).dispatch(Bf16Scan::scan,&scan,w);
            for (int i = 0; i < w; ++i) unsafe |= p.flags[i].unsafe;
        } else unsafe |= bf16_requires_portable(g.a,ab) || bf16_requires_portable(g.b,bb);
        c.scan = timestamp_ns()-start;
        if (unsafe) {
            c.reason = "bf16_guard";
            return c;
        }
    }
#ifdef SELKIE_SME2
    constexpr uint64_t needs[] = {C58_B16F32,C58_SME_BASE,C58_I8I32,C58_B16B16,C58_F16F16,C58_F16F32};
    if (contract != C58_ORDERED && p.profile.tile == C58_SME &&
        has58(mask,C58_SME2|needs[g.kind]) && sme_svl() == 64) {
        c.fn = checked_sme;
        c.cleanup = sme_zero;
        c.kernel = g.full_k ? C58_TILE_FULL : C58_TILE_BLOCKED;
        return c;
    }
#endif
#ifdef SELKIE_AMX
    if (contract != C58_ORDERED && amx_ready58(p,g.kind)) {
        c.fn = c58_amx_gemm;
        c.cleanup = c58_amx_release;
        c.kernel = g.full_k ? C58_TILE_FULL : C58_TILE_BLOCKED;
        return c;
    }
#endif
    if (contract == C58_FULL_K) {
        c.reason = "full_k_scalar";
        return c;
    }
    Task fn = nullptr;
    if (!g.kind && g.m == 1) {
#ifdef SELKIE_NEON
        if (mask & C58_NEON) fn = cpu58_ordered_arm;
#elif defined(SELKIE_X86)
        if (has58(mask,C58_AVX512F|C58_FMA)) fn = cpu58_ordered_avx512;
        else if (has58(mask,C58_AVX2|C58_FMA)) fn = cpu58_ordered_avx2;
#endif
    }
    if (!fn && (g.kind == 2 || (!g.kind && contract == C58_BOUNDED && !(g.k%2)))) {
#ifdef SELKIE_NEON
        fn = arm_dot58(g.k%8 ? mask & ~C58_I8MM : mask,g.kind,g.m);
#elif defined(SELKIE_X86)
        if (g.kind != 2 || !(g.k%4)) fn = x86_dot58(mask,g.kind);
#endif
    }
    if (fn) {
        c.fn = fn;
        c.kernel = C58_VECTOR;
    } else c.reason = "portable";
    return c;
}

PyObject *gemm(PyObject *module, PyObject *args) {
    int kind, workers;
    Py_ssize_t k;
    PyObject *left, *right, *dest;
    int fast_only = 0, full = 0;
    int policy = 0;
    if (!PyArg_ParseTuple(args, "iOOOni|pip", &kind, &left, &right, &dest, &k, &workers,
                          &fast_only, &policy, &full)) return nullptr;
    const auto contract = contract58(kind,policy);
    if (!contract) return invalid("invalid GEMM contract");
    if (kind < 0 || kind >= 6 || k <= 0 || workers < 0 || (kind == 2 && k >= 131072))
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
    job.full_k = contract == C58_FULL_K;
    submit(module, [&](Pools &p) {
        const auto start = timestamp_ns();
        const int count = p.target(workers,fast_only,full);
        auto c = gemm_kernel(p,job,a_bytes,b_bytes,count,full,contract);
        p.select(count,full).dispatch(c.fn,&job,count,c.cleanup);
        record58(p,C58_GEMM,c.kernel,contract,count,start,a_bytes+b_bytes+out.v.len,c.reason,c.scan);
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
#ifdef _WIN32
        data = _aligned_malloc(n, 64);
        if (!data) throw std::bad_alloc();
#else
        if (posix_memalign(&data, 64, n)) throw std::bad_alloc();
#endif
        bytes = n;
    }
    void reset() noexcept {
#ifdef _WIN32
        _aligned_free(data);
#else
        std::free(data);
#endif
        data = nullptr;
        bytes = 0;
    }
    ~Buffer() { reset(); }
};

struct CpuEpisode {
    Table table{};
    const decltype(process_id()) owner = process_id();
    std::shared_ptr<Pools> pools;
    char engine[64]{};
    Buffer a, b, out, ref;
    int kind = 0, count = 0;
    size_t m = 0, n = 0, k = 0;
    Choice choice;
    int contract = 0;
    bool full = false;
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
            pools->clear_tiles();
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
        if (x.owner != process_id() || !args || !ticket) return -1;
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
        if (x.owner != process_id() || !result) return -1;
        std::lock_guard guard(x.pools->submit);
        if (!x.active() || !x.pending || ticket != x.ticks + 1) return -1;
        x.pending = false;
        *result = {};
        Gemm job{x.kind, x.a.data, x.b.data, x.out.data, x.m, x.n, x.k};
        result->start_ns = result->hw_start_ns = timestamp_ns();
        job.full_k = x.contract == C58_FULL_K;
        auto c = x.choice;
        if (!x.kind && !fp_env58()) c = {};
        x.pools->select(x.count,x.full).dispatch(c.fn,&job,x.count,c.cleanup);
        if (g_quarantined.load()) {
            x.pools->clear_tiles();
            return -1;
        }
        record58(*x.pools,C58_GEMM,c.kernel,x.contract,x.count,result->start_ns,
                 x.a.bytes+x.b.bytes+x.out.bytes,c.reason,0,0);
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
        if (x.owner != process_id() || !result) return -1;
        std::lock_guard guard(x.pools->submit);
        *result = x.close(true);
        return result->status;
    } catch (...) { return -1; }
}

int32_t cpu_device_info(void *ctx, SelkieRtDeviceInfo *info) noexcept {
    try {
        auto &x = *static_cast<CpuEpisode *>(ctx);
        if (x.owner != process_id() || !info) return -1;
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
        if (x->owner != process_id()) return;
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
    if (x->owner == process_id()) return x;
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
                                  "engine_id", "ref_out", "m", "n", "fast_only", "contract", "benchmark_full", nullptr};
    PyObject *type, *left, *right, *ref = Py_None, *rows = nullptr, *cols = nullptr;
    Py_ssize_t k;
    const char *engine = "cpu";
    int workers = 0, fast_only = 0, policy = 0, full = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOOn|isOOOpip", const_cast<char **>(names),
            &type, &left, &right, &k, &workers, &engine, &ref, &rows, &cols, &fast_only, &policy, &full)) return nullptr;
    Py_ssize_t m = rows ? PyLong_AsSsize_t(rows) : 0;
    Py_ssize_t n = cols ? PyLong_AsSsize_t(cols) : 0;
    if ((rows && m <= 0) || (cols && n <= 0)) return invalid("invalid GEMM dimensions");
    int kind = -1;
    if (PyUnicode_Check(type)) {
        constexpr const char *kinds[] = {"bf16", "fp32", "int8", "bf16_za16", "fp16_za16", "fp16_f32"};
        for (int i = 0; i < 6; ++i)
            if (!PyUnicode_CompareWithASCIIString(type, kinds[i])) kind = i;
    } else {
        auto index = PyLong_AsLong(type);
        if (index >= 0 && index < 6) kind = int(index);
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
    x->contract = contract58(kind,policy);
    if (!x->contract) return invalid("invalid GEMM contract");
    x->full = full;
    x->count = x->pools->target(workers,fast_only,full);
    {
        std::lock_guard guard(x->pools->submit);
        if (!x->active()) throw std::runtime_error("CPU runtime quarantined");
        x->pools->select(x->count,full);
        std::memcpy(x->a.data, a.v.buf, x->a.bytes);
        std::memcpy(x->b.data, b.v.buf, x->b.bytes);
        std::memset(x->out.data, 0, x->out.bytes);
        if (x->ref.data) std::memcpy(x->ref.data, reference.v.buf, x->ref.bytes);
        Gemm job{kind,x->a.data,x->b.data,x->out.data,x->m,x->n,x->k,x->contract == C58_FULL_K};
        x->choice = gemm_kernel(*x->pools,job,x->a.bytes,x->b.bytes,x->count,full,x->contract);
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
    int fast_only = 0, full = 0, mode = 0;
    if (!PyArg_ParseTuple(args, "iOOOOOOOi|pip", &kind, &px, &pi, &pc, &ps, &pe, &pq, &po, &workers, &fast_only, &mode, &full))
        return nullptr;
    View x, ids, codes, scales, extra, sx, out;
    const bool i8 = kind == 2;
    const bool a8 = kind == 3;
    if (mode < 0 || mode > 2 || kind < 0 || kind > 3 || workers < 0 || !x.get(px, i8 || a8 ? "b" : "f", 2) ||
        !ids.get(pi, "i", 2) || !codes.get(pc, i8 ? "b" : "I", 3) ||
        !scales.get(ps, i8 ? "f" : kind == 1 ? "B" : "efH", i8 ? 2 : 3) ||
        !out.get(po, "f", 3, true)) return invalid("invalid routed operands");
    size_t m = x[0], k = x[1], n = codes[1], e = codes[0], top = ids[1];
    if (ids[0] != m || out[0] != m || out[1] != top || out[2] != n ||
        scales[0] != e || scales[1] != n || codes[2] != (i8 ? k : k/8) ||
        (i8 && (k >= 131072 || !sx.get(pq, "f", 1) || sx[0] != m || pe != Py_None)) ||
        (!i8 && (k % (kind == 1 ? 16 : 64) || scales[2] != k/(kind == 1 ? 16 : 64))) ||
        (a8 && (!sx.get(pq,"f",1) || sx[0] != m)) ||
        (kind == 1 && (!extra.get(pe, "f", 1) || extra[0] != e)) ||
        ((!kind || a8) && pe != Py_None && (!extra.get(pe, "efH", 3) || extra[0] != e ||
                                    extra[1] != n || extra[2] != k/64)))
        return invalid("invalid routed dimensions or possible int32 overflow");
    for (auto src : {&x, &ids, &codes, &scales, &extra, &sx})
        if (out.overlaps(*src)) return invalid("aliased output");
    const char *error_msg = nullptr;
    submit(module, [&](Pools &p) {
        struct Routes {
            std::vector<int32_t> ids;
            ~Routes() { erase58(ids.data(), ids.size() * sizeof(int32_t)); }
        };
        {
            Routes snapshot{std::vector<int32_t>(m * top)};
            std::memcpy(snapshot.ids.data(), ids.v.buf, ids.v.len);
            for (auto id : snapshot.ids) {
                if (size_t(id) >= e) {
                    error_msg = "invalid expert index";
                    break;
                }
            }
            if (!error_msg && (!kind || a8)) {
                auto finite = [](const View &v) {
                    if (!v.v.obj) return true;
                    const auto fmt = v.format();
                    const auto mask = fmt == 'H' ? 0x7f80u : fmt == 'e' ? 0x7c00u : 0x7f800000u;
                    const auto size = size_t(v.v.len / v.v.itemsize);
                    for (size_t j = 0; j < size; ++j) {
                        auto bits = fmt == 'f' ? std::bit_cast<uint32_t>(v.ptr<float>()[j]) : v.ptr<uint16_t>()[j];
                        if ((bits & mask) == mask) return false;
                    }
                    return true;
                };
                if (!(finite(scales) && finite(extra))) error_msg = "nonfinite Q4 affine parameter";
            }
            if (!error_msg && a8) {
                for (size_t i = 0; i < m; ++i) {
                    if (!std::isfinite(sx.ptr<float>()[i]) || sx.ptr<float>()[i] <= 0) {
                        error_msg = "invalid A8 activation scale";
                        break;
                    }
                }
                if (!error_msg) {
                    for (size_t i = 0; i < size_t(scales.v.len / scales.v.itemsize); ++i) {
                        if (!(parameter58(scales.v.buf, i, scales.format()) > 0)) {
                            error_msg = "invalid A8 weight scale";
                            break;
                        }
                    }
                }
            }
            if (!error_msg) {
                Moe job{kind, x.v.buf, snapshot.ids.data(), codes.v.buf, scales.v.buf, extra.v.buf,
                        sx.ptr<float>(), out.ptr<float>(), m, top, n, k,
                        scales.format(), extra.v.obj ? extra.format() : char(0), e};
                ragged58(p, job, p.target(workers, fast_only, full), full, mode);
                if (job.invalid_id.load()) error_msg = "invalid expert index";
            }
        }
        // Snapshot wipe/verify has completed under the submission fence.
        if (g_quarantined.load(std::memory_order_acquire))
            throw std::runtime_error("CPU runtime quarantined");
    });
    if (error_msg) return invalid(error_msg);
    Py_RETURN_NONE;
}

PyObject *vector_op(PyObject *module, PyObject *args) {
    int kind, workers, bf;
    Py_ssize_t group;
    float p, q;
    PyObject *px, *pw, *pa, *po;
    int fast_only = 0, full = 0;
    if (!PyArg_ParseTuple(args, "iOOOOnffpi|pp", &kind, &px, &pw, &pa, &po, &group,
                          &p, &q, &bf, &workers, &fast_only, &full)) return nullptr;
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
#if defined(SELKIE_NEON) && defined(CPU58_HAS_DOT)
    Task fn = (get_pools(module)->profile.usable & C58_DOT) ? neon_vector : portable_vector;
#else
    Task fn = portable_vector;
#endif
    launch(module, x.v.len + weight.v.len + aux.v.len + out.v.len, workers, fn, &job, fast_only, full);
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
    int repeats, wide, workers = 0, full = 0;
    if (!PyArg_ParseTuple(args, "ip|ip", &repeats, &wide, &workers, &full)) return nullptr;
    if (workers < 0 || repeats <= 0 || repeats > 100000) return invalid("invalid repetition count");
    std::vector<uint64_t> samples(repeats);
    int batch = 1;
    submit(module, [&](Pools &p) {
        workers = p.target(workers ? workers : wide ? p.cap(full) : int(p.profile.fast_cap), !wide, full);
        // A single-owner call can be shorter than one timer tick.
        if (workers == 1) batch = 64;
        auto &pool = p.select(workers,full);
        pool.dispatch(noop, nullptr, workers);
        for (auto &sample : samples) {
            const auto start = timestamp_ns();
            for (int i = 0; i < batch; ++i) pool.dispatch(noop, nullptr, workers);
            sample = timestamp_ns() - start;
        }
    });
    auto mid = samples.begin() + repeats / 2;
    std::nth_element(samples.begin(), mid, samples.end());
    return PyFloat_FromDouble(*mid / (1000. * batch));
}

PyObject *calibrate(PyObject *module, PyObject *args) {
    int full = 0;
    if (!PyArg_ParseTuple(args,"|p",&full)) return nullptr;
    submit(module, [&](Pools &p) {
        for (int w = 2; w <= p.cap(full); ++w) {
            auto &pool = p.select(w,full);
            uint64_t samples[7];
            pool.dispatch(noop,nullptr,w);
            for (auto &v : samples) {
                const auto start = timestamp_ns();
                pool.dispatch(noop,nullptr,w);
                v = timestamp_ns()-start;
            }
            std::sort(samples,samples+7);
            p.profile.sync_ns[w] = samples[3];
        }
    });
    return info(module,nullptr);
}

struct Sweep {
    const uint8_t *src;
    uint8_t *dst;
    size_t bytes;
    int mode;
    int repeats;
    uint64_t sums[max_workers]{};
};
void sweep(void *ctx, int tid, int workers) noexcept {
    auto &s = *static_cast<Sweep *>(ctx);
    size_t start = s.bytes * tid / workers, end = s.bytes * (tid + 1) / workers;
    uint64_t sum = 0;
    for (int i = 0; i < s.repeats; ++i) {
        std::atomic_signal_fence(std::memory_order_seq_cst);
        if (s.mode >= 3) {
            // Word streams use the same checksum and store width as NumPy.
            // Partition whole words, including when the team size is odd.
            const size_t first = s.bytes / 8 * tid / workers * 8;
            const size_t last = s.bytes / 8 * (tid + 1) / workers * 8;
            if (s.mode == 3) {
                for (size_t j = first; j < last; j += 8) {
                    uint64_t word;
                    std::memcpy(&word, s.src + j, 8);
                    sum += word;
                }
            } else {
                const uint64_t one = 1;
                for (size_t j = first; j < last; j += 8) std::memcpy(s.dst + j, &one, 8);
            }
        } else if (s.mode == 2) std::memcpy(s.dst + start, s.src + start, end - start);
        else if (s.mode == 1) std::memset(s.dst + start, 1, end - start);
        else for (size_t j = start; j < end; ++j) sum += s.src[j];
    }
    s.sums[tid] = sum;
}

PyObject *memory(PyObject *module, PyObject *args) {
    PyObject *src, *dst;
    int mode, workers;
    int fast_only = 0, full = 0;
    int repeats = 1;
    if (!PyArg_ParseTuple(args, "OOii|ppi", &src, &dst, &mode, &workers, &fast_only, &full, &repeats)) return nullptr;
    View a, b;
    if (workers < 0 || mode < 0 || mode > 4 || !a.get(src, "B", 1) || !b.get(dst, "B", 1, true) ||
        a[0] != b[0] || (mode >= 3 && a[0] % 8) || b.overlaps(a)) return invalid("invalid sweep storage");
    if (repeats < 1) return invalid("invalid sweep repeat count");
    Sweep job{a.ptr<uint8_t>(), b.ptr<uint8_t>(), a[0], mode, repeats};
    launch(module, a[0], workers, sweep, &job, fast_only, full);
    uint64_t total = 0;
    for (auto sum : job.sums) total += sum;
    return PyLong_FromUnsignedLongLong(total);
}

struct PrivateBuffer : Buffer {
    ~PrivateBuffer() { if (data) erase58(data,bytes); }
};

// Package A defines SELKIE_CPU58_PLANS when all four C exports are linked.
// No weak references or dynamic symbol searches in the standalone B build.
#ifdef SELKIE_CPU58_PLANS
constexpr char plan_name[] = "selkie.cpu58.plan";
struct Plan58 {
    std::shared_ptr<Pools> pools;
    decltype(process_id()) owner = process_id();
    CpuCall spec{};
    uint32_t workers = 0;
    PrivateBuffer plan, work;
    bool full = false;
    CpuHost host() const { return host58(*pools,workers,full); }
};
void destroy_plan(PyObject *cap) {
    auto plan = static_cast<Plan58 *>(PyCapsule_GetPointer(cap,plan_name));
    if (!plan || plan->owner != process_id()) return;
    auto pools = plan->pools;
    std::lock_guard guard(pools->submit);
    pools->clear_tiles();
    delete plan;
}

struct Views58 {
    View pinned[10];
    CpuView input[8]{}, output[2]{};
    int count = 0;
    bool add(PyObject *values, bool write, CpuCall &call) {
        if (!PyTuple_Check(values) && !PyList_Check(values)) return false;
        const auto n = PySequence_Size(values);
        if (n <= 0 || n > (write ? 2 : 8)) return false;
        if (write) { call.nout = n; call.out = output; }
        else { call.nin = n; call.in = input; }
        for (int i = 0; i < n; ++i) {
            auto &v = pinned[count];
            auto &b = v.v;
            auto &dst = (write ? output : input)[i];
            std::unique_ptr<PyObject,decltype(&Py_DecRef)> obj(PySequence_GetItem(values,i),Py_DecRef);
            if (!obj || PyObject_GetBuffer(obj.get(),&b,PyBUF_FORMAT|PyBUF_C_CONTIGUOUS|
                    (write ? PyBUF_WRITABLE : 0))) return false;
            if (!b.format || !b.format[0] || b.format[1] || b.ndim < 1 || b.ndim > 4 || !b.shape ||
                b.len < 0 || (!b.buf && b.len)) return false;
            switch (v.format()) {
                case 'B': dst.dtype = C58_U8; break;
                case 'b': dst.dtype = C58_I8; break;
                case 'H': dst.dtype = C58_BF16; break;
                case 'e': dst.dtype = C58_F16; break;
                case 'f': dst.dtype = C58_F32; break;
                case 'i': dst.dtype = C58_I32; break;
                case 'I': dst.dtype = C58_U32; break;
                case 'L': case 'Q': dst.dtype = C58_U64; break;
                default: return false;
            }
            constexpr uint64_t sizes[] = {0,1,1,2,2,2,4,4,4,8};
            uint64_t bytes = sizes[dst.dtype];
            if (uint64_t(b.itemsize) != bytes || uintptr_t(b.buf)%bytes) return false;
            dst.ndim = b.ndim;
            for (int j = 0; j < b.ndim; ++j) {
                if (b.shape[j] < 0 || (bytes && v[j] > PY_SSIZE_T_MAX/bytes)) return false;
                bytes *= (dst.dim[j] = v[j]);
            }
            if (bytes != uint64_t(b.len) || uintptr_t(b.buf) > UINTPTR_MAX-bytes) return false;
            dst.data = b.buf;
            dst.bytes = bytes;
            if (write) for (int j = 0; j < count; ++j) if (v.overlaps(pinned[j])) return false;
            ++count;
        }
        return true;
    }
    bool get(CpuCall &call, PyObject *params, PyObject *in, PyObject *out) {
        if (params != Py_None) {
            auto n = PySequence_Size(params);
            if (n < 0 || n > 8) return false;
            std::fill_n(call.p,8,0);
            for (int i = 0; i < n; ++i) {
                auto value = PySequence_GetItem(params,i);
                if (!value) return false;
                call.p[i] = PyLong_AsLongLong(value);
                Py_DECREF(value);
                if (PyErr_Occurred()) return false;
            }
        }
        return add(in,false,call) && add(out,true,call);
    }
};
PyObject *plan_error(int rc) {
    PyErr_Format(rc == C58_EISA ? PyExc_NotImplementedError : PyExc_ValueError,
                 "CPU58 plan failed (%d)",rc);
    return nullptr;
}
PyObject *prepare58(PyObject *module, PyObject *args, PyObject *kwargs) {
    static const char *names[] = {"op","flags","p","inputs","outputs","workers",nullptr};
    PyObject *params,*in,*out;
    int op,flags,workers = 0;
    if (!PyArg_ParseTupleAndKeywords(args,kwargs,"iiOOO|i",const_cast<char **>(names),
            &op,&flags,&params,&in,&out,&workers)) return nullptr;
    auto x = std::make_unique<Plan58>();
    x->pools = get_pools(module);
    if (op < C58_MASKED_LINEAR || op > C58_BF16_DICT || (flags & ~255) || params == Py_None)
        return invalid("invalid CPU58 spec");
    const bool full = (flags & C58_BENCH_FULL) != 0;
    const uint32_t op_flags = uint32_t(flags & ~C58_BENCH_FULL);
    if (workers < 0 || workers > x->pools->cap(full))
        return invalid("invalid CPU58 spec");
    x->full = full;
    x->workers = uint32_t(x->pools->target(workers, false, full));
    x->spec = {CPU58_ABI,sizeof(CpuCall),uint32_t(op),op_flags,0,0,{},nullptr,nullptr};
    Views58 views;
    auto call = x->spec;
    if (!views.get(call,params,in,out)) return invalid("invalid CPU58 spec");
    std::copy_n(call.p,8,x->spec.p);
    int rc = 0;
    submit(module,[&](Pools &p) {
        auto host = x->host();
        uint64_t bytes = 0;
        rc = cpu58_c_size(&host,&call,&bytes);
        if (!rc && (!bytes || bytes > PY_SSIZE_T_MAX)) rc = C58_ESPACE;
        if (rc) return;
        x->plan.allocate(bytes);
        rc = cpu58_c_init(&host,&call,x->plan.data,bytes);
        uint64_t work = 0;
        if (!rc) rc = cpu58_c_work(&host,x->plan.data,bytes,&work);
        if (!rc && work > PY_SSIZE_T_MAX) rc = C58_ESPACE;
        if (!rc && work) x->work.allocate(work);
        if (rc == C58_EVERIFY || rc == C58_EQUARANTINE) g_quarantined.store(true);
        if (rc) p.clear_tiles();
    });
    if (rc) return plan_error(rc);
    auto cap = PyCapsule_New(x.get(),plan_name,destroy_plan);
    if (cap) x.release();
    return cap;
}
PyObject *run58(PyObject *module, PyObject *args, PyObject *kwargs) {
    static const char *names[] = {"plan","inputs","outputs","p",nullptr};
    PyObject *cap,*in,*out,*params = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args,kwargs,"OOO|O",const_cast<char **>(names),
            &cap,&in,&out,&params)) return nullptr;
    if (!PyCapsule_IsValid(cap,plan_name) || PyCapsule_GetDestructor(cap) != destroy_plan)
        return invalid("foreign CPU58 plan");
    auto x = static_cast<Plan58 *>(PyCapsule_GetPointer(cap,plan_name));
    if (!x || x->owner != process_id() || x->pools != get_pools(module))
        return invalid("foreign CPU58 plan");
    Views58 views;
    auto call = x->spec;
    if (!views.get(call,params,in,out)) return invalid("invalid CPU58 views");
    int rc = 0;
    submit(module,[&](Pools &p) {
        auto host = x->host();
        rc = cpu58_c_run(&host,x->plan.data,x->plan.bytes,&call,x->work.data,x->work.bytes);
        if (x->work.bytes) erase58(x->work.data,x->work.bytes);
        if (rc == C58_EVERIFY || rc == C58_EQUARANTINE || g_quarantined.load()) {
            g_quarantined.store(true);
            erase58(x->plan.data,x->plan.bytes);
            p.clear_tiles();
        }
    });
    if (rc) return plan_error(rc);
    Py_RETURN_NONE;
}
#else
PyObject *unavailable58(PyObject *module, PyObject *, PyObject *) {
    submit(module,[](Pools &){});
    PyErr_SetString(PyExc_NotImplementedError,"CPU58 plans unavailable (C58_EISA, Package C not linked)");
    return nullptr;
}
constexpr auto prepare58 = unavailable58, run58 = unavailable58;
#endif

PyObject *lut_info(PyObject *module, PyObject *) {
    const auto mask = get_pools(module)->profile.usable;
    return Py_BuildValue("{s:O,s:O,s:O,s:O,s:O,s:O}",
        "scalar",Py_True,"neon",mask&C58_NEON ? Py_True : Py_False,
        "vpshufb",mask&C58_AVX2 ? Py_True : Py_False,
        "vbmi",has58(mask,C58_VBMI|C58_AVX512BW) ? Py_True : Py_False,
        "luti2",mask&C58_LUTI2 ? Py_True : Py_False,"luti4",mask&C58_LUTI4 ? Py_True : Py_False);
}

PyObject *lut_apply(PyObject *module, PyObject *args, PyObject *kwargs) {
    static const char *names[] = {"kind","table","indices","count","backend","out",nullptr};
    const char *kind, *backend = "auto";
    PyObject *table, *indices, *dest = Py_None;
    Py_ssize_t count;
    if (!PyArg_ParseTupleAndKeywords(args,kwargs,"sOOn|sO",const_cast<char **>(names),
                                     &kind,&table,&indices,&count,&backend,&dest)) return nullptr;
    unsigned bits = 0, entries = 0;
    const struct { const char *name; unsigned width, size; } formats[] = {
        {"byte_lut16",8,16},{"byte_lut64",8,64},{"T2",2,3},{"Q2",2,4},
        {"Q3",3,8},{"Q4",4,16},{"V16",4,16}};
    for (auto f : formats) if (!strcmp(f.name,kind)) { bits = f.width; entries = f.size; }
    View t,src,out;
    if (!bits || count <= 0 || size_t(count) > (SIZE_MAX-7)/bits ||
        !t.get(table,"B",1) || t[0] != entries || !src.get(indices,"B",1) ||
        src[0] != (size_t(count)*bits+7)/8 ||
        (dest != Py_None && (!out.get(dest,"B",1,true) || out.v.len != count ||
                             out.overlaps(t) || out.overlaps(src)))) return invalid("invalid LUT storage");
    uint64_t mask = get_pools(module)->profile.usable;
    if (!strcmp(backend,"scalar")) mask = 0;
    else if (strcmp(backend,"auto")) {
        uint64_t needs = !strcmp(backend,"neon") ? C58_NEON :
            !strcmp(backend,"vpshufb") ? C58_AVX2 :
            !strcmp(backend,"vbmi") && entries == 64 ? C58_AVX512F|C58_AVX512BW|C58_VBMI :
            !strcmp(backend,"luti2") && bits == 2 ? C58_SME2|C58_LUTI2 :
            !strcmp(backend,"luti4") && entries == 16 ? C58_SME2|C58_LUTI4 : 0;
        if (!needs || !has58(mask,needs)) return invalid("unavailable LUT backend");
        mask = needs;
    }
    std::unique_ptr<PyObject,decltype(&Py_DecRef)> result(
        dest == Py_None ? PyBytes_FromStringAndSize(nullptr,count) : Py_NewRef(dest),Py_DecRef);
    if (!result) return nullptr;
    auto dst = dest == Py_None ? reinterpret_cast<uint8_t *>(PyBytes_AS_STRING(result.get())) : out.ptr<uint8_t>();
    int status = C58_OK;
    submit(module,[&](Pools &p) {
        PrivateBuffer copy;
        auto x = src.ptr<uint8_t>();
        if (bits == 8 || entries == 3) {
            copy.allocate(src.v.len);
            std::memcpy(copy.data,x,src.v.len);
            x = static_cast<uint8_t *>(copy.data);
        }
        const auto start = timestamp_ns();
        auto tbl = t.ptr<uint8_t>();
        if (bits == 8) status = (entries == 16 ? byte_lut16 : byte_lut64)(tbl,x,dst,count,mask);
        else status = packed_lut58(tbl,entries,x,bits,dst,count,mask);
        record58(p,C58_BYTE_LUT,mask ? C58_LOOKUP : C58_SCALAR,C58_INT_EXACT,1,start,
                 src[0]+count+entries);
    });
    if (status) return invalid("out-of-domain LUT index");
    return result.release();
}

void micro_reference(Micro58 &job, Task fn) noexcept {
    Gemm g = job.g;
    if (job.up) {
        auto &s = *job.scratch;
        g.n = 32;
        g.out = s.down;
        fn(&g,0,1);
        for (size_t r = 0; r < g.m; ++r) {
            for (size_t k = 0; k < 32; ++k) {
                const auto bits = s.down[r*32+k];
                const float x = g.kind ? float(std::bit_cast<int32_t>(bits)) : std::bit_cast<float>(bits);
                const float value = x/(1.f+std::exp(-x));
                if (g.kind) {
                    reinterpret_cast<int8_t *>(s.mid)[k/4*128+r*4+k%4] =
                        int8_t(std::nearbyint(std::clamp(value,-128.f,127.f)));
                } else {
                    auto u = std::bit_cast<uint32_t>(value);
                    s.mid[k/2*64+r*2+k%2] = (u+0x7fff+((u>>16)&1))>>16;
                }
            }
        }
        g = {job.g.kind,s.mid,job.up,job.g.out,g.m,job.g.n,32};
    }
    fn(&g,0,1);
    if (job.ids) top8_58(static_cast<float *>(g.out),job.ids,g.m);
}

struct MicroCall {
    Micro58 &job;
    int tile;
    Task fallback;
    static void run(void *ctx, int, int) noexcept {
        auto &c = *static_cast<MicroCall *>(ctx);
#ifdef SELKIE_SME2
        if (c.tile == C58_SME) {
            c58_sme_micro(&c.job);
            if (c.job.ids) top8_58(static_cast<float *>(c.job.g.out),c.job.ids,c.job.g.m);
            return;
        }
#endif
#ifdef SELKIE_AMX
        if (c.tile == C58_AMX) return c58_amx(c.job);
#endif
        micro_reference(c.job,c.fallback);
    }
};

PyObject *micro_run(PyObject *module, PyObject *args, PyObject *kwargs) {
    static const char *names[] = {"op","kind","a","b","out","k","up","ids","variant","repeats",nullptr};
    int op,kind,repeats = 1;
    const char *variant = "auto";
    PyObject *left,*right,*dest,*u = Py_None,*id = Py_None;
    Py_ssize_t k;
    if (!PyArg_ParseTupleAndKeywords(args,kwargs,"iiOOOn|OOsi",const_cast<char **>(names),
            &op,&kind,&left,&right,&dest,&k,&u,&id,&variant,&repeats)) return nullptr;
    if ((kind != 0 && kind != 2) || k <= 0 || (kind && k >= 131072) || repeats < 1 || repeats > 100000 ||
        (op != C58_GEMM && op != C58_LORA && op != C58_ROUTER && op != C58_EAGLE))
        return invalid("invalid microkernel");
    const bool resident = !strcmp(variant,"za_resident"), scalar = !strcmp(variant,"scalar");
    const bool vector = !strcmp(variant,"vector");
    if (!resident && !scalar && !vector && strcmp(variant,"auto") && strcmp(variant,"l1") &&
        strcmp(variant,"amx") && strcmp(variant,"sme")) return invalid("invalid microkernel variant");
    View a,b,out,up,ids;
    if (!out.get(dest,kind ? "i" : "f",2,true) || out[0]>32) return invalid("invalid micro output");
    size_t m = out[0], n = out[1], step = steps[kind], groups = (size_t(k)+step-1)/step;
    auto panel = [&](View &v, PyObject *o, size_t rows, size_t depth) {
        return v.get(o,formats[kind],4) && v[0] == (rows+31)/32 && v[1] == depth &&
               v[2] == 32 && v[3] == step;
    };
    const bool lora = op == C58_LORA, router = op == C58_ROUTER;
    if (!panel(b,right,lora ? 32 : n,groups) || lora != (u != Py_None) ||
        (lora && !panel(up,u,n,32/step)) || (resident && (!lora || kind || m>16)) ||
        router != (id != Py_None) || (router && (kind || n != 64 || !ids.get(id,"i",2,true) ||
                                               ids[0] != m || ids[1] != 8 || ids.overlaps(out))))
        return invalid("invalid micro weights or epilogue");
    Py_buffer peek{};
    if (PyObject_GetBuffer(left,&peek,PyBUF_ND)) return nullptr;
    const bool pack = peek.ndim == 2;
    PyBuffer_Release(&peek);
    if (pack ? (!a.get(left,kind ? "b" : "Hf",2) || a[0] != m || a[1] != size_t(k) ||
                groups > SIZE_MAX/128) : !panel(a,left,m,groups)) return invalid("invalid micro activation");
    for (auto v : {&a,&b,&up})
        if (out.overlaps(*v) || (router && ids.overlaps(*v))) return invalid("aliased micro output");
    double average = 0;
    submit(module,[&](Pools &p) {
        PrivateBuffer packed;
        if (pack) packed.allocate(groups*128);
        auto &pool = p.select(1);
        auto mask = p.profile.usable;
#ifdef SELKIE_AMX
        const bool amx = !scalar && !vector && !resident && strcmp(variant,"sme") &&
            amx_ready58(p,kind);
#endif
        const auto start = timestamp_ns();
        auto *data = pack ? packed.data : a.v.buf;
        MicroScratch scratch{};
        Micro58 job{{kind,data,b.v.buf,out.v.buf,m,n,size_t(k),!kind},up.v.buf,ids.ptr<int32_t>(),&scratch,resident};
        int64_t pack_ns = 0, scan_ns = 0;
        MicroCall call{job,C58_NO_TILE,portable_gemm};
        const char *reason = nullptr;
        for (int rep = 0; rep < repeats; ++rep) {
            if (pack) {
                auto before = timestamp_ns();
                View dst;
                Py_ssize_t shape[] = {1,Py_ssize_t(groups),32,Py_ssize_t(step)};
                dst.v.buf = data;
                dst.v.shape = shape;
                Pack task{a,dst,false,int(step)};
                if (kind) pack_panels<int8_t>(&task,0,1);
                else if (a.v.itemsize == 4) pack_panels<uint16_t,true>(&task,0,1);
                else pack_panels<uint16_t>(&task,0,1);
                pack_ns += timestamp_ns()-before;
            }
            const auto scan = timestamp_ns();
            const bool safe = kind || (fp_env58() && !bf16_requires_portable(data,groups*128) &&
                !bf16_requires_portable(b.v.buf,b.v.len) &&
                (!lora || !bf16_requires_portable(up.v.buf,up.v.len)));
            scan_ns += timestamp_ns()-scan;
            call.tile = C58_NO_TILE;
            call.fallback = portable_gemm;
            Task cleanup = nullptr;
            if (!safe) reason = "bf16_guard";
            if (!scalar && safe) {
#ifdef SELKIE_SME2
                if (!vector && strcmp(variant,"amx") && k%step == 0 && p.profile.tile == C58_SME &&
                    has58(mask,C58_SME2|(kind ? C58_I8I32 : C58_B16F32)) && sme_svl() == 64) {
                    call.tile = C58_SME;
                    cleanup = sme_zero;
                }
#endif
#ifdef SELKIE_AMX
                if (amx) {
                    call.tile = C58_AMX;
                    cleanup = c58_amx_release;
                }
#endif
                if (!call.tile && (vector || !strcmp(variant,"auto"))) {
                    Task fn = nullptr;
#ifdef SELKIE_NEON
                    if (kind || k%2 == 0) fn = arm_dot58(k%8 ? mask & ~C58_I8MM : mask,kind,m);
#elif defined(SELKIE_X86)
                    if (k%step == 0) fn = x86_dot58(mask,kind);
#else
                    (void)mask;
#endif
                    if (fn) call.fallback = fn;
                }
                if (!call.tile && !vector && strcmp(variant,"auto")) reason = "tile_unavailable";
            }
            pool.dispatch(MicroCall::run,&call,1,cleanup);
        }
        const auto elapsed = timestamp_ns()-start;
        average = double(elapsed)/repeats;
        erase58(&scratch,sizeof scratch);
        const auto kernel = call.tile ? (resident ? C58_ZA_RESIDENT : lora ? C58_TILE_L1 : C58_TILE_FULL)
                                     : call.fallback == portable_gemm ? C58_SCALAR : C58_VECTOR;
        record58(p,op,kernel,kind ? C58_INT_EXACT : C58_BOUNDED,1,start,
                 a.v.len+b.v.len+up.v.len+out.v.len,reason,scan_ns/repeats,pack_ns/repeats);
        p.stats.wall = elapsed/repeats;
    });
    return PyFloat_FromDouble(average);
}

struct DecodeTeam {
    int workers = 0, fast = 0, full = 0;

    template<class Job>
    PyObject *run(PyObject *module, char fmt, Job &job) const {
        if (workers < 0) return invalid("negative worker count");
        Task task = fmt == 'f' ? decode58::execute<float,Job> : decode58::execute<double,Job>;
        submit(module,[&](Pools &p) {
            int count = p.target(workers,fast,full);
            PrivateBuffer scratch;
            if constexpr (std::is_same_v<Job,decode58::Attention>) {
                count = int(std::min<size_t>(count,job.batch*job.time*job.heads));
                const size_t keys = (job.window && (job.causal || job.ring || job.cap))
                    ? std::min(job.length,job.window) : job.length;
                job.stride = (keys+job.context+7)/8*8;
                if (job.stride > SIZE_MAX/sizeof(double)/count) throw std::bad_alloc();
                scratch.allocate(job.stride*count*sizeof(double));
                job.scratch = static_cast<double *>(scratch.data);
            } else if constexpr (std::is_same_v<Job,decode58::Softmax>) {
                count = int(std::min<size_t>(count,job.a.rows));
                job.stride = (job.a.width+7)/8*8;
                if (job.stride > SIZE_MAX/sizeof(double)/count) throw std::bad_alloc();
                scratch.allocate(job.stride*count*sizeof(double));
                job.scratch = static_cast<double *>(scratch.data);
            } else if constexpr (!std::is_same_v<Job,decode58::Pointwise>) {
                count = int(std::min<size_t>(count,job.a.rows));
            }
            p.select(count,full).dispatch(task,&job,count);
        });
        Py_RETURN_NONE;
    }
};

bool output58(View &y, PyObject *obj, const View &x) {
    return y.get(obj,"fd",x.v.ndim,true) && y.same(x) && !y.overlaps(x);
}

PyObject *ops_rmsnorm(PyObject *module, PyObject *args, PyObject *kwargs) {
    static const char *names[] = {"x","weight","out","eps","weight_offset","subtract_mean",
                                  "workers","fast_only","full",nullptr};
    PyObject *px, *pw, *py;
    double eps, offset = 0;
    int center = 0;
    DecodeTeam team;
    if (!PyArg_ParseTupleAndKeywords(args,kwargs,"OOOd|dpipp",const_cast<char **>(names),
        &px,&pw,&py,&eps,&offset,&center,&team.workers,&team.fast,&team.full)) return nullptr;
    View x, weight, y;
    if (!x.get(px,"fd",2) || !output58(y,py,x) || !(eps >= 0) ||
        (pw != Py_None && (!weight.get(pw,"fd",1) || weight[0] != x[1] || y.overlaps(weight))))
        return invalid("invalid RMSNorm operands");
    decode58::Norm job{{x.v.buf,y.v.buf,x[0],x[1]},weight.input(),eps,offset,bool(center)};
    return team.run(module,x.format(),job);
}

PyObject *ops_rope(PyObject *module, PyObject *args, PyObject *kwargs) {
    static const char *names[] = {"x","pos","freqs","out","rot_dim","amp","paired","interleaved",
                                  "workers","fast_only","full",nullptr};
    PyObject *px, *pp, *pf, *py;
    Py_ssize_t dim;
    double amp = 1;
    int paired = 0, interleaved = 0;
    DecodeTeam team;
    if (!PyArg_ParseTupleAndKeywords(args,kwargs,"OOOOn|dppipp",const_cast<char **>(names),
        &px,&pp,&pf,&py,&dim,&amp,&paired,&interleaved,&team.workers,&team.fast,&team.full)) return nullptr;
    View x, pos, freq, y;
    if (!x.get(px,"fd",4) || !output58(y,py,x) || !pos.get(pp,"qifd",1) || !freq.get(pf,"fd",1) ||
        dim <= 0 || dim%2 || size_t(dim) > x[3] || pos[0] != x[1] || freq[0] != size_t(dim)/2 ||
        y.overlaps(pos) || y.overlaps(freq)) return invalid("invalid RoPE operands");
    decode58::Rope job{{x.v.buf,y.v.buf,x.size()/x[3],x[3]},pos.input(),freq.input(),
                        x[1],x[2],size_t(dim),amp,paired || interleaved,bool(interleaved)};
    return team.run(module,x.format(),job);
}

PyObject *ops_kv_commit(PyObject *module, PyObject *args, PyObject *kwargs) {
    static const char *names[] = {"ring","new_kv","out","logical_pos","workers","fast_only","full",nullptr};
    PyObject *pr, *px, *py;
    Py_ssize_t pos;
    DecodeTeam team;
    if (!PyArg_ParseTupleAndKeywords(args,kwargs,"OOOn|ipp",const_cast<char **>(names),
        &pr,&px,&py,&pos,&team.workers,&team.fast,&team.full)) return nullptr;
    View ring, x, y;
    if (pos < 0 || team.workers < 0 || !ring.get(pr,"fd",-1,true) || ring.v.ndim < 2 ||
        !x.get(px,"fd",ring.v.ndim) || !x.same(ring,2) || ring[1] != x[0] || ring.overlaps(x) ||
        (py != Py_None && (!y.get(py,"fd",ring.v.ndim,true) || !y.same(x,2) || y[0] != x[0] ||
                           y[1] != ring[0]+x[1] || y.overlaps(x) || y.overlaps(ring))))
        return invalid("invalid KV commit operands");
    decode58::Commit job{ring.ptr<uint8_t>(),x.ptr<uint8_t>(),y.ptr<uint8_t>(),ring[0],x[0],x[1],
                          size_t(x.v.len)/x[0]/x[1],size_t(pos)%ring[0]};
    launch(module,x.v.len,team.workers,decode58::commit,&job,team.fast,team.full);
    Py_RETURN_NONE;
}

template<bool MLA>
PyObject *attention58(PyObject *module, PyObject *args, PyObject *kwargs) {
    PyObject *pq, *pk, *py, *pv = Py_None, *pr = Py_None, *pu = Py_None, *ps = Py_None;
    Py_ssize_t pos = 0, window = 0, cap = 0, rank = 0;
    double scale, softcap = 0;
    int causal = 1;
    DecodeTeam team;
    if constexpr (MLA) {
        static const char *names[] = {"q","kv","out","rank","scale","logical_pos","window","softcap",
                                      "causal","ring_cap","ring_kv","uv","workers","fast_only","full",nullptr};
        if (!PyArg_ParseTupleAndKeywords(args,kwargs,"OOOnd|nndpnOOipp",const_cast<char **>(names),
            &pq,&pk,&py,&rank,&scale,&pos,&window,&softcap,&causal,&cap,&pr,&pu,
            &team.workers,&team.fast,&team.full)) return nullptr;
    } else {
        static const char *names[] = {"q","k","v","out","scale","logical_pos","window","softcap","sinks",
                                      "causal","ring_cap","ring_kv","workers","fast_only","full",nullptr};
        if (!PyArg_ParseTupleAndKeywords(args,kwargs,"OOOOd|nndOpnOipp",const_cast<char **>(names),
            &pq,&pk,&pv,&py,&scale,&pos,&window,&softcap,&ps,&causal,&cap,&pr,
            &team.workers,&team.fast,&team.full)) return nullptr;
    }
    View q, k, v, y, uv, sinks;
    const bool ring = pr != Py_None;
    if (pos < 0 || window < 0 || cap < 0 || !(softcap >= 0) || !q.get(pq,"fd",4) ||
        !y.get(py,"fd",4,true) || y.format() != q.format() || y[0] != q[0] || y[1] != q[1] ||
        y[2] != q[2] || !k.get(ring ? pr : pk,"fd",MLA ? 3 : 4) || k.format() != q.format() ||
        (ring && (pk != Py_None || pv != Py_None || (cap && size_t(cap) != k[0]))) ||
        k[ring ? 1 : 0] != q[0]) return invalid("invalid attention layout");
    const size_t length = k[ring ? 0 : 1], heads = MLA ? 1 : k[2];
    if (ring) cap = Py_ssize_t(length);
    if (cap && (!window || window > cap)) window = cap;
    if constexpr (MLA) {
        if (rank <= 0 || size_t(rank) > q[3] || k[2] != q[3] ||
            (pu == Py_None ? y[3] != size_t(rank) :
                !uv.get(pu,"fd",3) || uv.format() != q.format() || uv[0] != q[2] ||
                uv[1] != y[3] || uv[2] != size_t(rank))) return invalid("invalid MLA operands");
    } else {
        if (q[2]%heads || k[3] != q[3]+(ring ? y[3] : 0) ||
            (!ring && (!v.get(pv,"fd",4) || v.format() != q.format() || v[0] != q[0] ||
                       v[1] != length || v[2] != heads || v[3] != y[3])) ||
            (ps != Py_None && (!sinks.get(ps,"fd",1) || sinks[0] != q[2])))
            return invalid("invalid GQA operands");
    }
    for (const auto src : {&q,&k,&v,&uv,&sinks})
        if (y.overlaps(*src)) return invalid("aliased attention output");
    decode58::Attention job{q.v.buf,k.v.buf,v.v.buf,uv.v.buf,y.v.buf,sinks.input(),
        q[0],q[1],q[2],q[3],heads,length,MLA ? size_t(rank) : y[3],y[3],
        size_t(pos),size_t(window),size_t(cap),scale,softcap,bool(causal),ring,MLA};
    return team.run(module,q.format(),job);
}
constexpr auto ops_attention = attention58<false>;
constexpr auto ops_mla_attention = attention58<true>;

PyObject *ops_activation(PyObject *module, PyObject *args, PyObject *kwargs) {
    static const char *names[] = {"kind","a","b","out","p","q","workers","fast_only","full",nullptr};
    PyObject *pa, *pb, *py;
    int kind;
    double p = 0, q = 0;
    DecodeTeam team;
    if (!PyArg_ParseTupleAndKeywords(args,kwargs,"iOOO|ddipp",const_cast<char **>(names),
        &kind,&pa,&pb,&py,&p,&q,&team.workers,&team.fast,&team.full)) return nullptr;
    View a, b, y;
    if (kind < 0 || kind > 5 || (kind == 2 && !(p >= 0)) || !a.get(pa,"fd",-1) || !output58(y,py,a) ||
        (kind == 0 || kind == 3 ? pb != Py_None :
         !b.get(pb,"fd",a.v.ndim) || !a.same(b) || y.overlaps(b)))
        return invalid("invalid activation operands");
    decode58::Pointwise job{{a.v.buf,y.v.buf,1,a.size()},b.v.buf,0,kind,p,q};
    return team.run(module,a.format(),job);
}

PyObject *ops_residual_add(PyObject *module, PyObject *args, PyObject *kwargs) {
    static const char *names[] = {"a","b","out","scale","workers","fast_only","full",nullptr};
    PyObject *pa, *pb, *py;
    double scale = 1;
    DecodeTeam team;
    if (!PyArg_ParseTupleAndKeywords(args,kwargs,"OOO|dipp",const_cast<char **>(names),
        &pa,&pb,&py,&scale,&team.workers,&team.fast,&team.full)) return nullptr;
    View a, b, y;
    if (!a.get(pa,"fd",-1) || !output58(y,py,a) || !b.get(pb,"fd",-1) || y.overlaps(b) ||
        a.format() != b.format()) return invalid("invalid residual operands");
    size_t stride = 0;
    if (!a.same(b)) {
        stride = a[a.v.ndim-1];
        if (b.size() != stride) return invalid("invalid bias length");
        for (int i = 0; i < b.v.ndim; ++i)
            if (b[i] != 1 && b[i] != stride) return invalid("invalid bias shape");
    }
    decode58::Pointwise job{{a.v.buf,y.v.buf,1,a.size()},b.v.buf,stride,-1,scale,0};
    return team.run(module,a.format(),job);
}

PyObject *ops_softmax(PyObject *module, PyObject *args, PyObject *kwargs) {
    static const char *names[] = {"x","out","safe","workers","fast_only","full",nullptr};
    PyObject *px, *py;
    int safe = 1;
    DecodeTeam team;
    if (!PyArg_ParseTupleAndKeywords(args,kwargs,"OO|pipp",const_cast<char **>(names),
        &px,&py,&safe,&team.workers,&team.fast,&team.full)) return nullptr;
    View x, y;
    if (!x.get(px,"fd",2) || !output58(y,py,x)) return invalid("invalid softmax operands");
    decode58::Softmax job{{x.v.buf,y.v.buf,x[0],x[1]},bool(safe)};
    return team.run(module,x.format(),job);
}

PyObject *ops_topk(PyObject *module, PyObject *args, PyObject *kwargs) {
    static const char *names[] = {"x","vals_out","ids_out","k","largest","workers","fast_only","full",nullptr};
    PyObject *px, *py, *pi;
    Py_ssize_t k;
    int largest = 1;
    DecodeTeam team;
    if (!PyArg_ParseTupleAndKeywords(args,kwargs,"OOOn|pipp",const_cast<char **>(names),
        &px,&py,&pi,&k,&largest,&team.workers,&team.fast,&team.full)) return nullptr;
    View x, y, ids;
    if (!x.get(px,"fd",2) || k <= 0 || size_t(k) > x[1] || !y.get(py,"fd",2,true) ||
        y.format() != x.format() || !ids.get(pi,"q",2,true) || y[0] != x[0] || y[1] != size_t(k) ||
        ids[0] != x[0] || ids[1] != size_t(k) || y.overlaps(x) || ids.overlaps(x) || ids.overlaps(y))
        return invalid("invalid top-k operands");
    decode58::Selection job{{x.v.buf,y.v.buf,x[0],x[1]},ids.ptr<int64_t>(),size_t(k),bool(largest)};
    return team.run(module,x.format(),job);
}

template<auto F, typename... Extra>
PyObject *checked(PyObject *module, PyObject *args, Extra... extra) {
    if (static_cast<State *>(PyModule_GetState(module))->owner != process_id()) {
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
#define OPS58(fn) {#fn, _PyCFunction_CAST((checked<fn, PyObject *>)), METH_VARARGS | METH_KEYWORDS, nullptr}
PyMethodDef methods[] = {
    OPS58(ops_rmsnorm), OPS58(ops_rope), OPS58(ops_kv_commit),
    OPS58(ops_attention), OPS58(ops_mla_attention), OPS58(ops_activation),
    OPS58(ops_residual_add), OPS58(ops_softmax), OPS58(ops_topk),
#undef OPS58
    {"prepare58", _PyCFunction_CAST((checked<prepare58, PyObject *>)), METH_VARARGS | METH_KEYWORDS, nullptr},
    {"run58", _PyCFunction_CAST((checked<run58, PyObject *>)), METH_VARARGS | METH_KEYWORDS, nullptr},
    {"lut58_info", checked<lut_info>, METH_NOARGS, nullptr},
    {"lut58_apply", _PyCFunction_CAST((checked<lut_apply, PyObject *>)), METH_VARARGS | METH_KEYWORDS, nullptr},
    {"c58_micro_run", _PyCFunction_CAST((checked<micro_run, PyObject *>)), METH_VARARGS | METH_KEYWORDS, nullptr},
    {"calibrate58", checked<calibrate>, METH_VARARGS, nullptr},
    {"info", checked<info>, METH_NOARGS, nullptr},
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
    if (state && state->owner == process_id()) std::destroy_at(state);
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
    state->owner = process_id();
    try {
        state->pools = std::make_shared<Pools>(g_submit());
        auto &p = *state->pools;
#ifdef CPU58_EXE
        cpu58_profile_detailed(&p.profile, sizeof(p.profile), CPU58_EXE, &p.probe);
#else
        auto &profile = p.profile;
        profile.abi = CPU58_ABI;
        profile.size = sizeof(profile);
        profile.ncpu = profile.allowed;
        profile.allowed = std::min(CPU58_MAX_IDS,profile.allowed);
        profile.ntier = 1;
        profile.tier[0].cores = profile.tier[0].nids = profile.allowed;
        std::iota(profile.cpu_ids,profile.cpu_ids+profile.allowed,0);
        std::fill_n(profile.sync_ns,CPU58_MAX_TEAM+1,-1.);
        profile.sync_ns[1] = 0;
        profile.penalty = profile.pair_ns = profile.zero_ns = profile.cross_ns = -1;
#endif
        if (p.profile.ntier <= 1) p.profile.fast_cap = std::min(12u,p.profile.wide_cap);
#ifdef SELKIE_PORTABLE
        p.profile.built = p.profile.tested = p.profile.usable = 0;
        p.profile.tile = C58_NO_TILE;
        p.profile.amx_tile_cfg_supported = p.profile.svl_bytes = 0;
        p.probe = {};
#endif
#ifndef SELKIE_SME2
        if (p.profile.tile == C58_SME) p.profile.tile = C58_NO_TILE;
        p.profile.usable &= ~(C58_SME_BASE|C58_SME2|C58_B16F32|C58_F16F32|C58_I8I32|
                              C58_B16B16|C58_F16F16|C58_LUTI2|C58_LUTI4);
#endif
#ifndef SELKIE_AMX
        if (p.profile.tile == C58_AMX) p.profile.tile = C58_NO_TILE;
        p.profile.usable &= ~(C58_AMX_TILE|C58_AMX_INT8|C58_AMX_BF16);
#endif
    }
    catch (const std::exception &e) {
        Py_DECREF(module);
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
    return module;
}
