// Built as Objective-C++ with ARC. Programs never hold episode storage.
#define PY_SSIZE_T_CLEAN
#ifndef __STDC_WANT_LIB_EXT1__
#define __STDC_WANT_LIB_EXT1__ 1
#endif
#include "leases.h"
#include "zero_verify.h"  // generated from zero_verify_msl.h
#include "../selkie_rt/rt_engine_vtable.h"
#include <dispatch/dispatch.h>
#include <unistd.h>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <set>

namespace {
using Pipeline = id<MTLComputePipelineState>;
using Encoder = id<MTL4ComputeCommandEncoder>;
using Table = id<MTL4ArgumentTable>;
using CB = id<MTL4CommandBuffer>;
using Heap = id<MTL4CounterHeap>;
using Clock = std::chrono::steady_clock;
using U64 = unsigned long long;
using Size = NSUInteger;
static const pid_t module_owner = getpid();
static std::atomic<int> live_episodes{0};
static std::atomic<int> live_events{0};

static const char kBuiltin[] = R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// 256 threads. One lane per SIMD group publishes a partial. Exactly one
// thread writes each uint4 result, including all eight SIMD groups.
inline uint4 reduce8(uint4 v, threadgroup uint4 *partial, uint tid) {
    for (ushort off = 16; off; off >>= 1) v ^= simd_shuffle_xor(v, off);
    if ((tid & 31u) == 0u) partial[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        v = uint4(0u);
        for (uint i = 0; i < 8; ++i) v ^= partial[i];
    }
    return v;
}

kernel void cold_read_layer_v2(
    device const uint4 *slab [[buffer(0)]],
    device uint4 *acc_out [[buffer(1)]],
    constant uint4 &cfg [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid_v [[thread_position_in_threadgroup]]) {
    const uint tid = tid_v.x;
    threadgroup uint4 partial[8];
    uint4 s = uint4(0u);
    for (ulong i = ulong(tg.x) * 256 + tid; i < cfg.y; i += ulong(cfg.z) * 256)
        s ^= slab[ulong(cfg.x) + i];
    s = reduce8(s, partial, tid);
    if (tid == 0u) {
        uint4 prev = cfg.w ? acc_out[tg.x] : uint4(0u);
        acc_out[tg.x] = prev ^ s ^ uint4(cfg.w);
    }
}

// cfg = {layer, uint4s per expert, expert count, active count}.
// Each layer's compact index list holds only the distinct selected experts.
kernel void moe_gather_layer(
    device const uint4 *slab [[buffer(0)]],
    device uint4 *acc_out [[buffer(1)]],
    device const uint *indices [[buffer(2)]],
    constant uint4 &cfg [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint3 tid_v [[thread_position_in_threadgroup]]) {
    const uint tid = tid_v.x;
    threadgroup uint4 partial[8];
    const uint n_unique = cfg.w;
    uint4 s = uint4(0u);
    for (ulong i = ulong(tg.x) * 256 + tid; i < ulong(n_unique) * cfg.y; i += ulong(grid.x) * 256) {
        uint expert = indices[ulong(cfg.x) * n_unique + i / cfg.y] % cfg.z;
        s ^= slab[(ulong(cfg.x) * cfg.z + expert) * cfg.y + i % cfg.y];
    }
    s = reduce8(s, partial, tid);
    if (tid == 0u) {
        uint4 prev = cfg.x ? acc_out[tg.x] : uint4(0u);
        acc_out[tg.x] = prev ^ s ^ uint4(cfg.x);
    }
}

// P persistent threadgroups cover the same disjoint 16 x 64 output tiles
// as P == n_tiles. Neither scheduling nor the cap changes the K reduction.
kernel void prefill_nax_bounded(
    device const bfloat *A [[buffer(0)]],
    device const bfloat *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant uint4 &dims [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]]) {
    const int M = int(dims.x), N = int(dims.y), K = int(dims.z);
    const uint n_tiles = uint(M / 16) * uint(N / 64), P = grid.x;
    constexpr auto desc = matmul2d_descriptor(16, 64, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    for (uint tile = tg.x; tile < n_tiles; tile += P) {
        int m0 = int(tile / uint(N / 64)) * 16, n0 = int(tile % uint(N / 64)) * 64;
        auto tA = tensor(const_cast<device bfloat *>(A) + m0 * K, dextents<int, 2>{K, 16}, array<int, 2>{1, K});
        auto tB = tensor(const_cast<device bfloat *>(B) + n0 * K, dextents<int, 2>{K, 64}, array<int, 2>{1, K});
        auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma unroll
        for (int i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        for (uint r = 0; r < dims.w; ++r) op.run(tA, tB, acc);
        #pragma unroll
        for (int i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto coord = acc.get_multidimensional_index(i);
                C[(m0 + coord[1]) * N + n0 + coord[0]] = acc[i];
            }
        }
    }
}

kernel void ev_hop_write(device uint *counter [[buffer(0)]]) {
    counter[0] = counter[0] * 1664525u + 1013904223u;
}
)MSL";

void check(bool ok, const char *what) {
    if (!ok) throw std::invalid_argument(what);
}
void ensure(bool ok, const char *what, NSError *error = nil) {
    if (!ok) throw std::runtime_error(error ? std::string(what) + ": " + error.description.UTF8String : what);
}
void healthy() { ensure(!g_quarantined.load(), "Metal device quarantined"); }
PyObject *boolean(bool x) { return x ? Py_True : Py_False; }
PyObject *field(PyObject *d, const char *key, PyObject *fallback = nullptr) {
    check(PyDict_Check(d), "expected a dictionary");
    auto *v = PyDict_GetItemString(d, key);
    if (!v && !fallback) throw std::invalid_argument(std::string("missing ") + key);
    return v ? v : fallback;
}
std::string str(PyObject *v) {
    check(PyUnicode_Check(v), "expected a string");
    Py_ssize_t n;
    auto *s = PyUnicode_AsUTF8AndSize(v, &n);
    check(s && n && !memchr(s, 0, n), "expected nonempty string without NULs");
    return std::string(s, n);
}
Size number(PyObject *v, Size limit = PY_SSIZE_T_MAX) {
    check(PyLong_Check(v) && !PyBool_Check(v), "expected an integer");
    auto n = PyLong_AsUnsignedLongLong(v);
    check(!PyErr_Occurred() && n <= limit, "integer out of range");
    return n;
}
Size opt(PyObject *d, const char *key, Size fallback = 0) {
    auto *v = field(d, key, Py_None);
    return v == Py_None ? fallback : number(v);
}
bool flag(PyObject *d, const char *key, bool fallback = false) {
    auto *v = field(d, key, boolean(fallback));
    check(PyBool_Check(v), "expected a bool");
    return v == Py_True;
}
int queues(PyObject *mode) {
    if (!mode) return 1;
    if (PyUnicode_Check(mode)) {
        auto name = str(mode);
        check(name == "1q" || name == "2q", "expected 1q or 2q");
        return name == "1q" ? 1 : 2;
    }
    auto q = number(mode, 2);
    check(q > 0, "expected one or two queues");
    return int(q);
}
struct Seq {
    PyObject *v;
    Py_ssize_t n;
    explicit Seq(PyObject *seq) : v(seq) {
        check(PyList_Check(v) || PyTuple_Check(v), "expected tuple or list");
        n = PySequence_Fast_GET_SIZE(v);
    }
    PyObject *operator[](Py_ssize_t i) const {
        check(i >= 0 && i < n, "sequence too short");
        return PySequence_Fast_GET_ITEM(v, i);
    }
};
MTLSize dims(PyObject *v) {
    Seq d(v);
    check(d.n == 3, "expected a triple");
    auto size = MTLSizeMake(number(d[0], UINT32_MAX), number(d[1], UINT32_MAX), number(d[2], UINT32_MAX));
    check(size.width && size.height && size.depth, "zero dimension");
    return size;
}
MTLSize width(Size n) { return MTLSizeMake(n, 1, 1); }

struct Slot { int key, storage; Size bytes, align; };
struct Arg { Size index, slot, offset; };
struct Kernel { Pipeline pso = nil; MTLSize threads{}; };
struct Op {
    Kernel kernel;
    MTLSize grid{};
    std::vector<Arg> args;
    Size tgBytes = 0, tgIndex = 0, barrier = 0, fullGrid = 0;
    bool byThreads = false, fill = false;
    Size src = 0, dst = 0, srcOff = 0, dstOff = 0, bytes = 0;
    uint8_t value = 0;
};
struct Span { Size slot, begin, end; bool write; };
struct Builtin {
    std::string kind;
    uint32_t layers = 1, tgs = 0, words = 0, experts = 0, active = 0;
    uint32_t m = 0, n = 0, k = 0, repeats = 0;
};
struct Program {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTL4Compiler> compiler = nil;
    Pipeline wipe = nil, verify = nil, copy = nil, hop = nil;
    std::vector<Slot> slots;
    std::map<int, Size> indices;
    std::vector<Op> tapes[2];
    Builtin builtin[2];

    id<MTLLibrary> library(const char *source) const {
        auto opts = [MTLCompileOptions new];
        opts.languageVersion = (MTLLanguageVersion)((4 << 16) + 1);
        opts.mathMode = MTLMathModeSafe;
        auto desc = [MTL4LibraryDescriptor new];
        desc.source = [NSString stringWithUTF8String:source];
        desc.options = opts;
        NSError *error = nil;
        auto lib = [compiler newLibraryWithDescriptor:desc error:&error];
        ensure(lib != nil, "MSL 4.1 compilation failed", error);
        return lib;
    }
    Pipeline pipeline(id<MTLLibrary> lib, const char *name, MTLSize threads) const {
        auto limit = dev.maxThreadsPerThreadgroup;
        check(threads.width <= limit.width && threads.height <= limit.height && threads.depth <= limit.depth,
              "threadgroup dimensions exceed device limit");
        auto fn = [MTL4LibraryFunctionDescriptor new];
        fn.name = [NSString stringWithUTF8String:name];
        fn.library = lib;
        auto desc = [MTL4ComputePipelineDescriptor new];
        desc.computeFunctionDescriptor = fn;
        desc.requiredThreadsPerThreadgroup = threads;
        desc.supportIndirectCommandBuffers = MTL4IndirectCommandBufferSupportStateDisabled;
        NSError *error = nil;
        auto pso = [compiler newComputePipelineStateWithDescriptor:desc compilerTaskOptions:nil error:&error];
        ensure(pso != nil, name, error);
        check(threads.width * threads.height * threads.depth <= pso.maxTotalThreadsPerThreadgroup,
              "threadgroup exceeds pipeline limit");
        return pso;
    }
    Program() {
        healthy();
        ensure([dev supportsFamily:MTLGPUFamilyMetal4], "Metal 4 unavailable");
        NSError *error = nil;
        compiler = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&error];
        ensure(compiler != nil, "Metal 4 compiler unavailable", error);
        auto helpers = library(kZeroVerifySource);
        wipe = pipeline(helpers, "wipe_zero_bytes", width(128));
        verify = pipeline(helpers, "verify_zero_u64", width(128));
        copy = pipeline(helpers, "copy_slot_bytes", width(128));
    }
    Size add(int key, int storage, Size bytes, Size align = 16) {
        check_slot_spec(key, storage, bytes, align);
        check(bytes <= dev.maxBufferLength, "buffer exceeds device limit");
        auto i = slots.size();
        check(indices.emplace(key, i).second, "duplicate slot");
        slots.push_back({key, storage, bytes, align});
        return i;
    }
    Size index(int key) const {
        auto it = indices.find(key);
        check(it != indices.end(), "unknown slot");
        return it->second;
    }
    void custom(PyObject *definitions, PyObject *a, PyObject *b, PyObject *specs) {
        check(PyDict_Check(definitions), "expected a kernel dictionary");
        Seq layout(specs);
        for (Py_ssize_t i = 0; i < layout.n; ++i) {
            auto *s = layout[i];
            add(number(field(s, "slot_id"), INT_MAX), number(field(s, "storage"), 4),
                number(field(s, "nbytes")), opt(s, "align", 1));
        }
        std::map<std::string, Kernel> kernels;
        std::map<std::string, id<MTLLibrary>> libs;
        PyObject *key, *v;
        Py_ssize_t pos = 0;
        while (PyDict_Next(definitions, &pos, &key, &v)) {
            auto &lib = libs[str(field(v, "source"))];
            if (!lib) lib = library(str(field(v, "source")).c_str());
            auto tg = dims(field(v, "threads"));
            kernels[str(key)] = {pipeline(lib, str(field(v, "name")).c_str(), tg), tg};
        }
        std::vector<Span> first;
        for (int arm = 0; arm < 2; ++arm) {
            Seq ops(arm ? b : a);
            check(ops.n > 0, "empty command tape");
            auto ref = [&](PyObject *d, const char *name) { return index(number(field(d, name), INT_MAX)); };
            auto span = [&](Size slot, Size off, Size n, bool write) {
                const auto &s = slots[slot];
                check(off < s.bytes && n <= s.bytes - off, "slot view exceeds bounds");
                check(!write || s.storage, "write to read-only slot");
                Span cur{slot, off, n ? off + n : s.bytes, write};
                if (!arm) first.push_back(cur);
                else for (const auto &other : first)
                    check(slot != other.slot || (!write && !other.write) || off >= other.end ||
                          cur.end <= other.begin, "writable overlap between arms");
            };
            for (Py_ssize_t i = 0; i < ops.n; ++i) {
                auto *spec = ops[i];
                auto &op = tapes[arm].emplace_back();
                op.barrier = opt(spec, "pre_barrier", i ? 3 : 0);
                check(op.barrier <= 3, "unsupported Metal barrier");
                auto kind = str(field(spec, "kind"));
                if (kind == "copy" || kind == "fill") {
                    op.fill = kind == "fill";
                    op.bytes = number(field(spec, "nbytes"));
                    check(op.bytes, "empty blit");
                    op.dst = ref(spec, op.fill ? "slot_id" : "dst_slot");
                    op.dstOff = opt(spec, op.fill ? "offset" : "dst_off");
                    span(op.dst, op.dstOff, op.bytes, true);
                    if (op.fill) op.value = number(field(spec, "value"), 255);
                    else {
                        op.src = ref(spec, "src_slot");
                        op.srcOff = opt(spec, "src_off");
                        span(op.src, op.srcOff, op.bytes, false);
                        check(op.src != op.dst || op.srcOff + op.bytes <= op.dstOff ||
                              op.dstOff + op.bytes <= op.srcOff, "overlapping copy");
                    }
                    continue;
                }
                check(kind == "launch", "unknown tape operation");
                auto it = kernels.find(str(field(spec, "kernel_id")));
                check(it != kernels.end(), "unknown kernel");
                op.kernel = it->second;
                if (auto *t = PyDict_GetItemString(spec, "threads")) {
                    auto x = dims(t), y = op.kernel.threads;
                    check(x.width == y.width && x.height == y.height && x.depth == y.depth, "thread mismatch");
                }
                op.grid = dims(field(spec, "grid"));
                op.byThreads = flag(spec, "dispatch_threads");
                op.tgBytes = opt(spec, "tg_mem_bytes");
                op.tgIndex = opt(spec, "tg_mem_index");
                check(op.tgIndex < 4 && !(op.tgBytes % 16) &&
                      op.tgBytes + op.kernel.pso.staticThreadgroupMemoryLength <= dev.maxThreadgroupMemoryLength,
                      "invalid threadgroup memory");
                Seq bindings(field(spec, "bindings"));
                std::set<Size> used;
                for (Py_ssize_t j = 0; j < bindings.n; ++j) {
                    auto *arg = bindings[j];
                    auto argIndex = number(field(arg, "arg_index"), 30);
                    check(used.insert(argIndex).second, "duplicate argument");
                    auto slot = ref(arg, "slot_id"), off = opt(arg, "byte_offset");
                    auto access = str(field(arg, "access"));
                    check(access == "read" || access == "write" || access == "atomic_add", "invalid access");
                    span(slot, off, opt(arg, "nbytes"), access != "read");
                    op.args.push_back({argIndex, slot, off});
                }
                if (flag(spec, "uses_rcb", PyDict_GetItemString(spec, "rcb_slot") != nullptr)) {
                    auto rcb = ref(spec, "rcb_slot");
                    check(!used.count(30) && slots[rcb].bytes == 256, "invalid RCB");
                    span(rcb, 0, 256, false);
                    op.args.push_back({30, rcb, 0});
                }
            }
        }
    }
    void builtins(PyObject *config) {
        auto lib = library(kBuiltin);
        for (int arm = 0; arm < 2; ++arm) {
            auto *d = config ? field(config, arm ? "arm_b" : "arm_a", Py_None) : Py_None;
            auto param = [&](const char *name, uint32_t fallback, uint32_t maximum = INT_MAX) {
                auto n = d == Py_None ? fallback : opt(d, name, fallback);
                check(n <= maximum && (n || !fallback), "invalid builtin parameter");
                return uint32_t(n);
            };
            auto &s = builtin[arm];
            auto *kind = d == Py_None ? Py_None : field(d, "kind", Py_None);
            s.kind = kind == Py_None ? (arm ? "prefill" : "cold") : str(kind);
            int base = 10 * arm;
            if (s.kind == "prefill") {
                s.m = param("m", 128);
                s.n = param("n", 1024);
                s.k = param("k", 1024);
                s.repeats = param("repeats", 1);
                check(!(s.m % 16 || s.n % 64 || s.k % 16) && Size(s.m) * s.k <= INT_MAX &&
                      Size(s.n) * s.k <= INT_MAX && Size(s.m) * s.n <= INT_MAX,
                      "prefill needs complete 16x64 tiles, K multiple of 16 and int32 indices");
                Size n_tiles = Size(s.m / 16) * (s.n / 64);
                Size max_tgs = param("max_tgs", 0);
                s.tgs = max_tgs ? std::min(max_tgs, n_tiles) : n_tiles;
                auto a = add(base, 1, Size(s.m) * s.k * 2);
                auto out = add(base + 1, 1, Size(s.m) * s.n * 4);
                auto b = add(base + 2, 1, Size(s.n) * s.k * 2);
                auto cfg = add(base + 3, 0, 16);
                auto &op = tapes[arm].emplace_back();
                op.kernel = {pipeline(lib, "prefill_nax_bounded", width(128)), width(128)};
                op.grid = width(s.tgs);
                op.fullGrid = n_tiles;
                op.args = {{0, a, 0}, {1, b, 0}, {2, out, 0}, {3, cfg, 0}};
            } else {
                bool moe = s.kind == "moe";
                check(moe || s.kind == "cold", "expected cold, moe or prefill");
                s.layers = param("layers", 2, 65536);
                s.tgs = param("tgs", 16);
                s.experts = moe ? param("n_experts", 16) : 1;
                s.active = moe ? param("n_unique", 4, s.experts) : 1;
                Size bytes = moe ? param("expert_bytes", 65536, UINT32_MAX)
                                 : param("layer_bytes", 1048576, UINT32_MAX);
                check(!(bytes % 16) && bytes <= dev.maxBufferLength / s.experts / s.layers,
                      "invalid slab size or alignment");
                s.words = bytes / 16;
                check(moe || Size(s.words) * s.layers <= UINT32_MAX, "cold slab index overflow");
                auto slab = add(base, 1, bytes * s.experts * s.layers);
                auto out = add(base + 1, 1, Size(s.tgs) * 16);
                auto ids = moe ? add(base + 2, 1, Size(s.layers) * s.active * 4) : 0;
                auto cfg = add(base + 3, 0, Size(s.layers) * 16);
                auto pso = pipeline(lib, moe ? "moe_gather_layer" : "cold_read_layer_v2", width(256));
                ensure(pso.threadExecutionWidth == 32, "expected 32 lanes per SIMD group");
                for (Size i = 0; i < s.layers; ++i) {
                    auto &op = tapes[arm].emplace_back();
                    op.kernel = {pso, width(256)};
                    op.grid = width(s.tgs);
                    op.barrier = i ? 2 : 0;
                    op.args = {{0, slab, 0}, {1, out, 0}};
                    if (moe) op.args.push_back({2, ids, 0});
                    op.args.push_back({moe ? 3ul : 2ul, cfg, i * 16});
                }
            }
        }
    }
};
using Compiled = std::shared_ptr<const Program>;

struct GilRelease {
    PyThreadState *state = PyEval_SaveThread();
    GilRelease() = default;
    GilRelease(const GilRelease &) = delete;
    ~GilRelease() { PyEval_RestoreThread(state); }
};
struct Feedback {
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    NSError *error = nil;
};
struct Stamp { uint64_t start = 0, end = 0; };
Stamp timestamps(Heap heap) {
    auto data = [heap resolveCounterRange:NSMakeRange(0, 2)];
    auto *pair = static_cast<const MTL4TimestampHeapEntry *>(data.bytes);
    ensure(data.length >= 2 * sizeof(*pair) && pair[1].timestamp != UINT64_MAX &&
           pair[1].timestamp >= pair[0].timestamp, "invalid GPU timestamp pair");
    return {pair[0].timestamp, pair[1].timestamp};
}
struct Timing {
    uint64_t sequence = 0;
    Stamp a, b;
    double hz = 0, wall = 0, encode = 0;
    uint64_t first() const {
        return a.end && b.end ? std::min(a.start, b.start) : std::max(a.start, b.start);
    }
    uint64_t last() const { return std::max(a.end, b.end); }
    PyObject *dict() const {
        auto start = first(), end = last();
        auto lo = std::max(a.start, b.start), hi = std::min(a.end, b.end);
        double ms = hz ? 1000. / hz : 0;
        return Py_BuildValue("{s:K,s:K,s:K,s:K,s:K,s:d,s:d,s:d,s:d,s:d,s:d,s:d,s:d,s:d,s:d,s:d}",
            "sequence", U64(sequence), "a_start", U64(a.start), "a_end", U64(a.end),
            "b_start", U64(b.start), "b_end", U64(b.end), "timestamp_hz", hz,
            "a_ms", (a.end - a.start) * ms, "b_ms", (b.end - b.start) * ms,
            "union_ms", (end - start) * ms, "overlap_ms", (hi > lo ? hi - lo : 0) * ms,
            "wall_ms", wall, "cpu_encode_us", encode,
            "hw_a_ms", (a.end - a.start) * ms, "hw_b_ms", (b.end - b.start) * ms,
            "union_hw_ms", (end - start) * ms, "overlap_hw_ms", (hi > lo ? hi - lo : 0) * ms);
    }
};
struct Wipe {
    uint64_t bytes = 0, count = 0;
    uint32_t wiped = 0;
    uint32_t status = UINT32_MAX;
    bool detached = false, quarantine = false;
    PyObject *dict() const {
        return Py_BuildValue("{s:O,s:I,s:K,s:K,s:O,s:O,s:i}", "verified_zero", boolean(!status),
            "verify_zero_status", status, "wiped_bytes", U64(bytes), "allocation_count", U64(count),
            "residency_detached", boolean(detached), "quarantine_triggered", boolean(quarantine),
            "live_episodes", live_episodes.load());
    }
};
void barrier(Encoder enc, Size kind) {
    if (!kind) return;
    auto stages = kind == 3 ? (MTLStageBlit | MTLStageDispatch) : MTLStageDispatch;
    [enc barrierAfterEncoderStages:stages beforeEncoderStages:stages
                 visibilityOptions:(kind == 1 ? MTL4VisibilityOptionNone : MTL4VisibilityOptionDevice)];
}

struct PairEpisode {
    Compiled program;
    id<MTLDevice> dev;
    id<MTL4CommandQueue> q4a = nil, q4b = nil;
    id<MTL4CommandAllocator> allocA = nil, allocB = nil;
    CB cbA = nil, cbB = nil;
    Heap heapA = nil, heapB = nil;
    std::vector<Table> tblA, tblB;
    id<MTLSharedEvent> evA = nil, evB = nil;
    id<MTLEvent> dependency = nil;
    id<MTLResidencySet> res = nil;
    id<MTLBuffer> status = nil, lengths = nil;
    Table helperTable = nil;
    std::vector<SlotLease> combined;
    std::vector<CB> chain;
    // At most two commits per fence. A failed fence permanently pins both slots.
    std::shared_ptr<Feedback> feedback[2];
    bool feedbackPending[2] = {}, eventPending[2] = {};
    Size feedbackCount = 0;
    bool attached = false, uncertain = false;
    int pending = 0;
    uint64_t sequence = 0, fenceValue = 0;
    std::map<uint64_t, Timing> completed;
    Timing timing;
    Clock::time_point started;
    explicit PairEpisode(Compiled p) : program(std::move(p)), dev(program->dev) { ++live_episodes; }
    int event_count() const noexcept {
        return int(evA != nil) + int(evB != nil) + int(dependency != nil);
    }
    ~PairEpisode() {
        unregister_slot_intervals(this);
        live_events -= event_count();
        --live_episodes;
    }
    Table table() {
        auto d = [MTL4ArgumentTableDescriptor new];
        d.maxBufferBindCount = 31;
        d.initializeBindings = YES;
        NSError *e = nil;
        auto t = [dev newArgumentTableWithDescriptor:d error:&e];
        ensure(t != nil, "argument table unavailable", e);
        return t;
    }
    void *contents(Size slot) const {
        auto &s = combined[slot];
        ensure(s.buffer.storageMode == MTLStorageModeShared && s.buffer.contents, "slot is not shared");
        return static_cast<char *>(s.buffer.contents) + s.offset;
    }
    void initialize(int arm) {
        const auto &s = program->builtin[arm];
        int base = arm * 10;
        auto data = [&](int i) { return contents(program->index(base + i)); };
        auto *cfg = static_cast<uint32_t *>(data(3));
        uint32_t state = 12345u + arm;
        auto next = [&]() {
            state ^= state << 13;
            state ^= state >> 17;
            return state ^= state << 5;
        };
        if (s.kind == "prefill") {
            cfg[0] = s.m;
            cfg[1] = s.n;
            cfg[2] = s.k;
            cfg[3] = s.repeats;
            for (int key : {0, 2}) {
                auto *p = static_cast<uint16_t *>(data(key));
                Size count = Size(key ? s.n : s.m) * s.k;
                for (Size i = 0; i < count; ++i) p[i] = 0x3c00u | (next() & 0x81ffu);
            }
        } else {
            auto *slab = static_cast<uint32_t *>(data(0));
            for (Size j = 0; j < Size(s.layers) * s.experts * s.words * 4; ++j) slab[j] = next();
            bool moe = s.kind == "moe";
            auto *ids = moe ? static_cast<uint32_t *>(data(2)) : nullptr;
            for (Size l = 0; l < s.layers; ++l) {
                cfg[4*l] = moe ? l : l * s.words;
                cfg[4*l+1] = s.words;
                cfg[4*l+2] = moe ? s.experts : s.tgs;
                cfg[4*l+3] = moe ? s.active : l;
                if (moe) for (Size j = 0; j < s.active; ++j)
                    ids[l * s.active + j] = (l * 7 + (j % 2 ? s.experts - 1 - j/2 : j/2)) % s.experts;
            }
        }
    }
    void open(PyObject *bindings, int mode) {
        healthy();
        for (Size i = 0; i < 2; ++i) {
            feedback[i] = std::make_shared<Feedback>();
            ensure(feedback[i] && feedback[i]->done, "commit feedback unavailable");
        }
        std::map<Size, PyObject *> bound, initial;
        if (bindings && bindings != Py_None) {
            check(PyDict_Check(bindings), "expected a bindings dictionary");
            PyObject *key, *entry;
            Py_ssize_t pos = 0;
            while (PyDict_Next(bindings, &pos, &key, &entry))
                bound.emplace(program->index(number(key, INT_MAX)), entry);
        }
        check(bound.empty() || program->builtin[0].kind.empty(), "builtin bindings are internal");
        bool staging = false;
        for (auto &s : program->slots) {
            auto i = combined.size();
            bool shared = true;
            if (bound.count(i)) {
                Seq binding(bound[i]);
                check(binding.n == 3, "invalid slot binding");
                auto kind = str(binding[0]);
                if (kind == "dlpack") {
                    combined.push_back(import_dlpack_slot(binding[1], binding[2], s.key, s.storage, s.align, s.bytes));
                    staging |= combined.back().buffer.storageMode != MTLStorageModeShared;
                    continue;
                }
                auto modeName = str(binding[1]);
                shared = modeName == "shared";
                check(kind == "owned" && (shared || modeName == "private"), "invalid owned binding");
                if (binding[2] != Py_None) {
                    check(PyBytes_Check(binding[2]) && Size(PyBytes_GET_SIZE(binding[2])) == s.bytes,
                          "initial byte count differs from slot");
                    initial[i] = binding[2];
                }
            }
            staging |= !shared;
            combined.push_back(alloc_owned_slot(dev, s.key, s.storage, s.bytes, s.align, shared));
        }
        if (staging) {
            auto buf = [dev newBufferWithLength:1048576 options:MTLResourceStorageModeShared];
            combined.push_back(make_slot_lease(buf, INT_MAX, 2, 0, 1048576, 16, true));
        }
        // Neither write nor scrub an imported view until every lease is known safe.
        validate_slot_intervals(combined, dev, this);
        q4a = [dev newMTL4CommandQueue];
        if (mode == 2) q4b = [dev newMTL4CommandQueue];
        cbA = [dev newCommandBuffer];
        cbB = [dev newCommandBuffer];
        allocA = [dev newCommandAllocator];
        allocB = [dev newCommandAllocator];
        evA = [dev newSharedEvent];
        if (evA) ++live_events;
        evB = [dev newSharedEvent];
        if (evB) ++live_events;
        dependency = [dev newEvent];
        if (dependency) ++live_events;
        ensure(q4a && (mode == 1 || q4b) && cbA && cbB && allocA && allocB && evA && evB && dependency,
               "Metal queue, command buffer, allocator or event unavailable");
        NSError *e = nil;
        auto hd = [MTL4CounterHeapDescriptor new];
        hd.type = MTL4CounterHeapTypeTimestamp;
        hd.count = 2;
        heapA = [dev newCounterHeapWithDescriptor:hd error:&e];
        heapB = [dev newCounterHeapWithDescriptor:hd error:&e];
        ensure(heapA && heapB && [dev queryTimestampFrequency] > 0, "timestamp heaps unavailable", e);
        res = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&e];
        ensure(res != nil, "residency set unavailable", e);
        helperTable = table();
        status = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        lengths = [dev newBufferWithLength:(combined.size()+1)*16 options:MTLResourceStorageModeShared];
        ensure(status && lengths && status.contents && lengths.contents &&
               status.gpuAddress && lengths.gpuAddress, "verification buffers unavailable");
        auto *params = static_cast<uint64_t *>(lengths.contents);
        std::set<const void *> seen;
        auto add = [&](id<MTLAllocation> allocation) {
            if (allocation && seen.insert((__bridge const void *)allocation).second) [res addAllocation:allocation];
        };
        add(status);
        add(lengths);
        add(program->wipe);
        add(program->verify);
        add(program->copy);
        add(program->hop);
        for (Size i = 0; i < combined.size(); ++i) {
            add(combined[i].residency_alloc);
            params[2*i] = combined[i].nbytes;
            params[2*i+1] = combined[i].gpu_address & 7;
        }
        for (int arm = 0; arm < 2; ++arm) {
            auto &tables = arm ? tblB : tblA;
            for (auto &op : program->tapes[arm]) {
                Table t = nil;
                if (op.kernel.pso) {
                    add(op.kernel.pso);
                    t = table();
                    for (auto &arg : op.args)
                        [t setAddress:combined[arg.slot].gpu_address + arg.offset atIndex:arg.index];
                } else {
                    Size offsets = combined[op.dst].offset + op.dstOff;
                    if (!op.fill) offsets |= combined[op.src].offset + op.srcOff;
                    check(!((offsets | op.bytes) & 3), "unaligned Metal blit");
                }
                tables.push_back(t);
            }
        }
        [res commit];
        [res requestResidency];
        [q4a addResidencySet:res];
        [q4b addResidencySet:res];
        attached = true;
        for (auto &entry : initial)
            transfer(entry.first, 0, combined[entry.first].nbytes, PyBytes_AS_STRING(entry.second), true);
        if (!program->builtin[0].kind.empty()) {
            initialize(0);
            initialize(1);
        }
    }

    template<class Body>
    void encode(CB cb, id<MTL4CommandAllocator> alloc, Heap heap, Body body) {
        [cb beginCommandBufferWithAllocator:alloc];
        @try {
            if (heap) [cb writeTimestampIntoHeap:heap atIndex:0];
            auto enc = [cb computeCommandEncoder];
            ensure(enc != nil, "compute encoder unavailable");
            @try { body(enc); }
            @finally { [enc endEncoding]; }
            if (heap) [cb writeTimestampIntoHeap:heap atIndex:1];
        } @finally { [cb endCommandBuffer]; }
    }
    void encode_arm(int arm, bool fullGrid, const SlotLease *clear = nullptr) {
        auto alloc = arm ? allocB : allocA;
        [alloc reset];
        const auto &ops = program->tapes[arm];
        const auto &tables = arm ? tblB : tblA;
        encode(arm ? cbB : cbA, alloc, arm ? heapB : heapA, [&](Encoder enc) {
            if (clear && clear->storage_class) {
                const auto &dst = *clear;
                [enc fillBuffer:dst.buffer range:NSMakeRange(dst.offset, dst.nbytes) value:0];
                barrier(enc, 3);
            }
            for (Size i = 0; i < ops.size(); ++i) {
                const auto &op = ops[i];
                barrier(enc, op.barrier);
                if (!op.kernel.pso) {
                    const auto &dst = combined[op.dst];
                    if (op.fill) {
                        [enc fillBuffer:dst.buffer range:NSMakeRange(dst.offset + op.dstOff, op.bytes)
                                  value:op.value];
                    } else {
                        const auto &src = combined[op.src];
                        [enc copyFromBuffer:src.buffer sourceOffset:src.offset + op.srcOff
                                   toBuffer:dst.buffer destinationOffset:dst.offset + op.dstOff
                                       size:op.bytes];
                    }
                    continue;
                }
                [enc setComputePipelineState:op.kernel.pso];
                [enc setArgumentTable:tables[i]];
                if (op.tgBytes) [enc setThreadgroupMemoryLength:op.tgBytes atIndex:op.tgIndex];
                auto grid = fullGrid && op.fullGrid ? width(op.fullGrid) : op.grid;
                if (op.byThreads) [enc dispatchThreads:grid threadsPerThreadgroup:op.kernel.threads];
                else [enc dispatchThreadgroups:grid threadsPerThreadgroup:op.kernel.threads];
            }
        });
    }

    // The completion block owns only native feedback. It may outlive a timed-out wait.
    void commit_nogil(id<MTL4CommandQueue> queue, CB first, CB second = nil, bool attachFeedback = true) {
        id<MTL4CommandBuffer> __unsafe_unretained submitted[] = {first, second};
        if (!attachFeedback) {
            [queue commit:submitted count:(second ? 2 : 1)];
            return;
        }
        auto idx = feedbackCount;
        ensure(idx < 2 && !feedbackPending[idx], "commit without prior feedback drain");
        auto f = feedback[idx];
        f->error = nil;
        auto option = [[MTL4CommitOptions alloc] init];
        ensure(option != nil, "commit options unavailable");
        [option addFeedbackHandler:^(id<MTL4CommitFeedback> info) {
            f->error = info.error;
            dispatch_semaphore_signal(f->done);
        }];
        feedbackPending[idx] = true;
        feedbackCount = idx + 1;
        [queue commit:submitted count:(second ? 2 : 1) options:option];
    }
    void signal_nogil(id<MTL4CommandQueue> queue, int arm) {
        eventPending[arm] = true;
        [queue signalEvent:(arm ? evB : evA) value:fenceValue];
    }
    static Size remaining(Clock::time_point deadline) noexcept {
        auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now()).count();
        return left > 0 ? Size(left) : 0;
    }
    bool wait_event_nogil(int arm, Clock::time_point deadline) noexcept {
        if (!eventPending[arm]) return true;
        try {
            @try {
                auto event = arm ? evB : evA;
                if ([event waitUntilSignaledValue:fenceValue timeoutMS:remaining(deadline)])
                    eventPending[arm] = false;
            } @catch (...) {}
        } catch (...) {}
        return !eventPending[arm];
    }
    bool wait_feedback_nogil(Size i, Clock::time_point deadline) noexcept {
        if (!feedbackPending[i]) return true;
        auto limit = dispatch_time(DISPATCH_TIME_NOW, remaining(deadline) * NSEC_PER_MSEC);
        if (!dispatch_semaphore_wait(feedback[i]->done, limit)) feedbackPending[i] = false;
        return !feedbackPending[i];
    }
    void quarantine_nogil() noexcept {
        g_quarantined.store(true);
        // An earlier wait may have consumed only the first signal. Give all
        // outstanding signals a fresh shared deadline and never recycle them.
        auto deadline = Clock::now() + std::chrono::milliseconds(5000);
        bool complete = true;
        for (int arm = 0; arm < 2; ++arm) complete &= wait_event_nogil(arm, deadline);
        for (Size i = 0; i < feedbackCount; ++i) complete &= wait_feedback_nogil(i, deadline);
        if (complete) feedbackCount = 0;
    }
    // A partial submission or expired fence makes recycling any part of the
    // episode unsafe, including the allocator and all borrowed buffer owners.
    template<class Body>
    void guarded_gpu_call(Body body) {
        ensure(!uncertain, "Metal command completion unknown");
        uncertain = true;
        @try {
            body();
            uncertain = false;
        } @finally {
            if (uncertain) quarantine_nogil();
        }
    }
    void fence_nogil(Size ms) {
        auto deadline = Clock::now() + std::chrono::milliseconds(ms);
        guarded_gpu_call([&] {
            ensure(wait_event_nogil(0, deadline), "Metal A timeout");
            ensure(wait_event_nogil(1, deadline), "Metal B timeout");
            for (Size i = 0; i < feedbackCount; ++i) {
                ensure(wait_feedback_nogil(i, deadline), "Metal feedback timeout");
                ensure(!feedback[i]->error, "Metal commit failed", feedback[i]->error);
            }
            feedbackCount = 0;
        });
    }
    void drain_nogil(Size ms, bool measure) {
        if (!pending) return;
        int mask = pending;
        fence_nogil(ms);
        pending = 0;
        if (measure) {
            timing.wall = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
            if (mask & 1) timing.a = timestamps(heapA);
            if (mask & 2) timing.b = timestamps(heapB);
        }
    }
    void drain(Size ms, bool measure) {
        if (!pending) return;
        {
            GilRelease gil;
            drain_nogil(ms, measure);
        }
        if (measure) completed.emplace(timing.sequence, timing);
    }
    uint64_t submit_pair(int mask, bool dep_event, bool fullGrid = false) {
        healthy();
        // There is one allocator and timestamp heap per arm. Preserve receipts
        // for unconsumed tickets before reusing either resource.
        drain(5000, true);
        return submit_pair_nogil(mask, dep_event, fullGrid, nullptr, nullptr);
    }
    uint64_t submit_pair_nogil(int mask, bool dep_event, bool fullGrid,
                               const SlotLease *clearA, const SlotLease *clearB) {
        ensure(!pending && !uncertain && !feedbackCount, "Metal pair busy");
        timing = {};
        timing.sequence = ++sequence;
        timing.hz = [dev queryTimestampFrequency];
        ensure(timing.hz > 0 && std::isfinite(timing.hz), "invalid timestamp frequency");
        auto before = Clock::now();
        if (mask & 1) encode_arm(0, fullGrid, clearA);
        if (mask & 2) encode_arm(1, fullGrid, clearB);
        started = Clock::now();
        timing.encode = std::chrono::duration<double, std::micro>(started - before).count();
        ++fenceValue;
        guarded_gpu_call([&] {
            if (mask == 3 && !q4b && !dep_event) {
                commit_nogil(q4a, cbA, cbB);
            } else {
                auto qb = q4b ? q4b : q4a;
                if (mask & 1) commit_nogil(q4a, cbA);
                if (mask == 3 && dep_event) {
                    [q4a signalEvent:dependency value:fenceValue];
                    [qb waitForEvent:dependency value:fenceValue];
                }
                if (mask & 2) commit_nogil(qb, cbB);
            }
            if (!q4b || (mask & 1)) signal_nogil(q4a, 0);
            if (q4b && (mask & 2)) signal_nogil(q4b, 1);
            pending = mask;
        });
        return sequence;
    }
    Timing wait(uint64_t ticket, Size ms) {
        if (pending && ticket == timing.sequence) drain(ms, true);
        auto it = completed.find(ticket);
        check(it != completed.end(), "unknown or expired pair ticket");
        Timing result = it->second;
        completed.erase(it);
        return result;
    }

    template<class Body>
    void maintenance_nogil(Body body) {
        ensure(!pending && !uncertain, "pending Metal work");
        [allocA reset];
        encode(cbA, allocA, nil, body);
        guarded_gpu_call([&] {
            commit_nogil(q4a, cbA);
            ++fenceValue;
            signal_nogil(q4a, 0);
        });
        fence_nogil(5000);
    }
    template<class Body>
    void maintenance(Body body) {
        GilRelease gil;
        maintenance_nogil(body);
    }
    void helper(Encoder enc, Pipeline pso, Size size, uint64_t a, uint64_t b, uint64_t c = 0) {
        [helperTable setAddress:a atIndex:0];
        [helperTable setAddress:b atIndex:1];
        if (c) [helperTable setAddress:c atIndex:2];
        [enc setComputePipelineState:pso];
        [enc setArgumentTable:helperTable];
        [enc dispatchThreadgroups:width(std::min<Size>(65536, (size + 127) / 128))
            threadsPerThreadgroup:width(128)];
    }
    void transfer(Size i, Size off, Size n, char *bytes, bool write) {
        auto &s = combined[i];
        check(n && off <= s.nbytes && n <= s.nbytes - off, "invalid slot range");
        drain(5000, true);
        if (s.buffer.storageMode == MTLStorageModeShared) {
            auto *ptr = static_cast<char *>(contents(i)) + off;
            if (write) memcpy(ptr, bytes, n);
            else memcpy(bytes, ptr, n);
            return;
        }
        // One bounded resident staging lease, also covered by the final GPU wipe.
        auto &stage = combined.back();
        auto *ptr = static_cast<char *>(contents(combined.size() - 1));
        while (n) {
            Size chunk = std::min(n, stage.nbytes);
            if (write) memcpy(ptr, bytes, chunk);
            static_cast<uint64_t *>(lengths.contents)[2 * combined.size()] = chunk;
            auto addr = s.gpu_address + off;
            maintenance([&](Encoder enc) {
                helper(enc, program->copy, chunk, write ? stage.gpu_address : addr,
                       write ? addr : stage.gpu_address, lengths.gpuAddress + 16 * combined.size());
            });
            if (!write) memcpy(bytes, ptr, chunk);
            memset(ptr, 0, chunk);
            bytes += chunk;
            off += chunk;
            n -= chunk;
        }
    }
    void wipe_slot(Encoder enc, Size i) {
        const auto &s = combined[i];
        helper(enc, program->wipe, s.nbytes, s.gpu_address, lengths.gpuAddress + 16 * i);
    }
    void clear_slot(Size i) {
        check(combined[i].storage_class != 0, "cannot clear a read-only slot");
        drain(5000, true);
        maintenance([&](Encoder enc) { wipe_slot(enc, i); });
    }
    void close_episode_nogil(Wipe &receipt) {
        ensure(!uncertain, "Metal command completion unknown");
        drain_nogil(5000, false);
        if (attached) {
            auto *flags = static_cast<volatile uint32_t *>(status.contents);
            flags[0] = flags[1] = 0;
            maintenance_nogil([&](Encoder enc) {
                for (Size i = 0; i < combined.size(); ++i) {
                    if (!combined[i].storage_class) continue;
                    wipe_slot(enc, i);
                    receipt.bytes += combined[i].nbytes;
                    ++receipt.wiped;
                }
                barrier(enc, 2);
                for (Size i = 0; i < combined.size(); ++i) {
                    const auto &s = combined[i];
                    if (!s.storage_class) continue;
                    helper(enc, program->verify, (s.nbytes + 7) / 8, s.gpu_address,
                           status.gpuAddress, lengths.gpuAddress + 16 * i);
                }
                // Distinguish a completed zero check from an untouched status word.
                barrier(enc, 3);
                [enc fillBuffer:status range:NSMakeRange(4, 4) value:0xff];
            });
            std::atomic_thread_fence(std::memory_order_acquire);
            ensure(flags[1] == UINT32_MAX, "GPU verification did not complete");
            uint64_t expected = 0;
            for (const auto &slot : program->slots)
                if (slot.storage) expected += slot.bytes;
            if (combined.size() > program->slots.size()) expected += combined.back().nbytes;
            ensure(receipt.bytes == expected, "incomplete Metal pair wipe");
            receipt.status = flags[0];
            ensure(receipt.status == 0, "verify_zero_u64 failed");
            [q4a removeResidencySet:res];
            [q4b removeResidencySet:res];
            [res endResidency];
            [res removeAllAllocations];
            [res commit];
            receipt.count = res.allocationCount;
            ensure(receipt.count == 0, "residency set still holds allocations");
            attached = false;
        }
        receipt.detached = true;
        unregister_slot_intervals(this);
    }

    double cross_cb_event_hops(Size hops) {
        auto *counter = static_cast<uint32_t *>(contents(0));
        uint32_t expected = *counter = 1;
        [helperTable setAddress:combined[0].gpu_address atIndex:0];
        // N edges need N+1 dependent writes. Keep all recordings alive until
        // the final queue signals, with no host waits between successive hops.
        for (Size i = 0; i <= hops; ++i) {
            CB cb = [dev newCommandBuffer];
            ensure(cb != nil, "event chain command buffer unavailable");
            chain.push_back(cb);
            encode(cb, i % 2 ? allocB : allocA, nil, [&](Encoder enc) {
                [enc setComputePipelineState:program->hop];
                [enc setArgumentTable:helperTable];
                [enc dispatchThreadgroups:width(1) threadsPerThreadgroup:width(1)];
            });
            expected = expected * 1664525u + 1013904223u;
        }
        auto start = Clock::now();
        guarded_gpu_call([&] {
            for (Size i = 0; i <= hops; ++i) {
                auto queue = i % 2 ? q4b : q4a;
                if (i) [queue waitForEvent:dependency value:i];
                commit_nogil(queue, chain[i], nil, i == hops);
                if (i < hops) [queue signalEvent:dependency value:i + 1];
                else {
                    ++fenceValue;
                    signal_nogil(queue, 0);
                }
            }
        });
        {
            GilRelease gil;
            fence_nogil(5000);
        }
        double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        ensure(*counter == expected, "cross-queue counter mismatch");
        return us;
    }
};

struct Reference {
    std::unique_ptr<uint8_t[]> data;
    Size size = 0;
    bool erase() noexcept {
        if (!data) return true;
        bool ok = memset_s(data.get(), size, 0, size) == 0;
        volatile uint8_t *p = data.get();
        uint8_t bits = 0;
        for (Size i = 0; i < size; ++i) bits |= p[i];
        if (!ok || bits) {
            g_quarantined.store(true);
            (void)data.release();
            return false;
        }
        data.reset();
        return true;
    }
    ~Reference() { erase(); }
};
struct LastTick {
    Timing timing;
    uint64_t ticks = 0, checksum = 0;
    bool parity[2] = {true, true};
};

// A capsule can be closed explicitly, abandoned, or fail halfway through open.
// In all three cases use the same close path, even if another episode failed.
struct Session {
    const pid_t owner = getpid();
    std::mutex mutex;
    std::unique_ptr<PairEpisode> ep;
    Wipe receipt;
    std::atomic<bool> vtable_exported{false};
    bool vtable_closed = false;
    int pinned_events = 0;
    Reference refs[2];
    LastTick last;
    explicit Session(Compiled program) : ep(std::make_unique<PairEpisode>(std::move(program))) {}
    ~Session() {
        if (owner == getpid()) close();
        else {
            (void)ep.release();
            for (auto &ref : refs) (void)ref.data.release();
        }
    }
    int live_count() const noexcept { return (ep || receipt.quarantine) ? 1 : 0; }
    std::unique_lock<std::mutex> python_lock() {
        ensure(owner == getpid(), "cannot use an inherited Metal episode after fork");
        // A legacy Python operation can hold the lock across a GIL-free fence.
        std::unique_lock<std::mutex> lock(mutex, std::try_to_lock);
        if (!lock) {
            GilRelease gil;
            lock.lock();
        }
        return lock;
    }
    PairEpisode &get(bool read = false) {
        healthy();
        ensure(ep && !ep->uncertain, "episode is closed or unavailable");
        ensure(!vtable_exported.load() || (read && !ep->pending), "episode belongs to the native runtime");
        return *ep;
    }
    void close(bool by_vtable = false, std::unique_ptr<PairEpisode> *retired = nullptr) noexcept {
        if (owner != getpid()) return;
        auto episode = std::move(ep);
        if (!episode) return;
        vtable_closed = by_vtable;
        for (auto &ref : refs) {
            if (!ref.data) continue;
            if (ref.erase()) {
                receipt.bytes += ref.size;
                ++receipt.wiped;
            } else {
                receipt.quarantine = true;
                ++receipt.count;
            }
        }
        try {
            @try {
                Wipe gpu;
                episode->close_episode_nogil(gpu);
                receipt.bytes += gpu.bytes;
                receipt.wiped += gpu.wiped;
                receipt.detached = gpu.detached;
                receipt.status = gpu.status | uint32_t(receipt.quarantine);
                receipt.count += gpu.count;
                // Borrowed legacy leases may invoke Python when destroyed.
                if (retired) *retired = std::move(episode);
                return;
            } @catch (...) {}
        } catch (...) {}
        // Nothing can safely release the leases or interval reservations after
        // a failed drain, verification, or detach. Pin them until process exit.
        receipt.quarantine = true;
        pinned_events = episode->event_count();
        receipt.count += episode->combined.size() + (episode->status != nil) + (episode->lengths != nil);
        g_quarantined.store(true);
        (void)episode.release();
    }
};

using SessionPtr = std::shared_ptr<Session>;
struct MetalEngine {
    const pid_t owner = getpid();
    SelkieRtEngineVTable table{};
    SelkieRtWipeReceipt receipt{};
    bool wiped = false;
    SessionPtr session;
    const SlotLease *output[2] = {};
    int mask = 0;
    bool dep = false, clear = true;
    Size timeout = 5000;
    char name[64] = {};
    uint64_t start = 0;
};

static uint64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

// Runtime worker boundary. No Python objects or borrowed leases enter this path.
template<class Body>
int32_t with_engine(void *ctx, Body body) noexcept {
    if (!ctx) return -1;
    auto &engine = *static_cast<MetalEngine *>(ctx);
    if (engine.owner != getpid() || engine.session->owner != getpid()) return -1;
    try {
        @try {
            @autoreleasepool {
                auto &s = *engine.session;
                std::lock_guard<std::mutex> lock(s.mutex);
                return body(engine, s);
            }
        } @catch (...) {}
    } catch (...) {}
    return -1;
}
int32_t metal_submit(void *ctx, const SelkieRtSubmitArgs *args, uint64_t *ticket) noexcept {
    if (!args || !ticket) return -1;
    return with_engine(ctx, [&](MetalEngine &engine, Session &s) {
        if (!s.ep || s.ep->pending || g_quarantined.load()) return -1;
        engine.start = now_ns();
        *ticket = s.ep->submit_pair_nogil(engine.mask, engine.dep, false,
            engine.clear ? engine.output[0] : nullptr, engine.clear ? engine.output[1] : nullptr);
        return 0;
    });
}
int32_t metal_wait(void *ctx, uint64_t ticket, double ms, SelkieRtWaitResult *out) noexcept {
    if (out) {
        *out = {};
        out->status = -1;
    }
    return with_engine(ctx, [&](MetalEngine &engine, Session &s) {
        if (!s.ep || !s.ep->pending) return -1;
        auto &ep = *s.ep;
        if (!out || ticket != ep.timing.sequence || !std::isfinite(ms) || ms <= 0) return -1;
        Size limit = Size(std::ceil(std::min(ms, double(engine.timeout))));
        ep.drain_nogil(limit, true);
        if (g_quarantined.load()) return -1;
        auto &last = s.last;
        const auto &t = ep.timing;
        last.timing = t;
        ++last.ticks;
        uint64_t checksum = 14695981039346656037ULL;
        for (int arm = 0; arm < 2; ++arm) {
            auto *slot = engine.output[arm];
            if (slot) {
                auto *p = static_cast<const uint8_t *>(slot->buffer.contents) + slot->offset;
                constexpr uint64_t kOff = 14695981039346656037ULL;
                constexpr uint64_t kPrime = 1099511628211ULL;
                uint64_t h0 = kOff, h1 = kOff ^ 0x9e3779b97f4a7c15ULL;
                uint64_t h2 = kOff ^ 0xbf58476d1ce4e5b9ULL, h3 = kOff ^ 0x94d049bb133111ebULL;
                Size j = 0;
                for (; j + 32 <= slot->nbytes; j += 32) {
                    uint64_t w0, w1, w2, w3;
                    std::memcpy(&w0, p + j, 8);
                    std::memcpy(&w1, p + j + 8, 8);
                    std::memcpy(&w2, p + j + 16, 8);
                    std::memcpy(&w3, p + j + 24, 8);
                    h0 = (h0 ^ w0) * kPrime;
                    h1 = (h1 ^ w1) * kPrime;
                    h2 = (h2 ^ w2) * kPrime;
                    h3 = (h3 ^ w3) * kPrime;
                }
                for (; j + 8 <= slot->nbytes; j += 8) {
                    uint64_t w;
                    std::memcpy(&w, p + j, 8);
                    h0 = (h0 ^ w) * kPrime;
                }
                uint64_t tail = 0;
                for (Size t_i = j; t_i < slot->nbytes; ++t_i) tail = (tail << 8) | p[t_i];
                if (j < slot->nbytes) h1 = (h1 ^ tail) * kPrime;
                uint64_t part = (((h0 ^ h1) * kPrime ^ h2) * kPrime ^ h3) * kPrime ^ uint64_t(slot->nbytes);
                checksum = (checksum ^ part) * kPrime;
                const auto &ref = s.refs[arm];
                last.parity[arm] = !ref.data || memcmp(p, ref.data.get(), slot->nbytes) == 0;
            }
            out->output_tokens[arm] = last.parity[arm];
        }
        out->output_tokens_count = 2;
        out->checksum = last.checksum = checksum;
        out->start_ns = engine.start;
        out->end_ns = now_ns();
        double scale = 1e9 / t.hz;
        if (!(t.last() * scale < double(UINT64_MAX))) return -1;
        out->hw_start_ns = uint64_t(t.first() * scale);
        out->hw_end_ns = uint64_t(t.last() * scale);
        out->hw_ms = (t.last() - t.first()) * (1000. / t.hz);
        out->status = last.parity[0] && last.parity[1] ? 0 : -1;
        return 0;
    });
}
int32_t metal_wipe(void *ctx, SelkieRtWipeReceipt *out) noexcept {
    if (!out) return -1;
    *out = {};
    out->status = -1;
    return with_engine(ctx, [&](MetalEngine &engine, Session &s) {
        if (!engine.wiped) {
            s.close(true);
            engine.output[0] = engine.output[1] = nullptr;
            const auto &r = s.receipt;
            bool failed = !s.vtable_closed || r.quarantine || g_quarantined.load();
            engine.receipt = {r.status, r.bytes, uint32_t(r.count), r.wiped, !failed && !r.status,
                              r.detached, failed, s.live_count(), failed ? -1 : 0};
            engine.wiped = true;
        }
        *out = engine.receipt;
        return out->status;
    });
}
int32_t metal_info(void *ctx, SelkieRtDeviceInfo *out) noexcept {
    if (!out) return -1;
    *out = {};
    return with_engine(ctx, [&](MetalEngine &engine, Session &s) {
        bool abandoned = !s.ep && !s.vtable_closed;
        out->abi_version = SELKIE_RT_ABI_VERSION;
        out->unit_cap = 1;
        out->quarantined = abandoned || g_quarantined.load();
        out->healthy = !out->quarantined;
        out->live_episodes = s.live_count();
        out->live_events = s.ep ? s.ep->event_count() : s.pinned_events;
        memcpy(out->engine_id, engine.name, sizeof(engine.name));
        return abandoned ? -1 : 0;
    });
}
void metal_destroy(void *ctx) noexcept {
    if (!ctx || static_cast<MetalEngine *>(ctx)->owner != getpid()) return;
    try {
        @try {
            @autoreleasepool {
                SelkieRtWipeReceipt ignored{};
                metal_wipe(ctx, &ignored);
                delete static_cast<MetalEngine *>(ctx);
            }
        } @catch (...) { g_quarantined.store(true); }
    } catch (...) { g_quarantined.store(true); }
}

constexpr char program_name[] = "_selkie_multi_cb.Program";
constexpr char episode_name[] = "_selkie_multi_cb.Episode";
template<class T>
T &unwrap(PyObject *cap, const char *name) {
    check(PyCapsule_IsValid(cap, name), "invalid Metal pair capsule");
    return *static_cast<T *>(PyCapsule_GetPointer(cap, name));
}
Session &session(PyObject *cap) {
    auto &s = *unwrap<SessionPtr>(cap, episode_name);
    ensure(s.owner == getpid(), "cannot use an inherited Metal episode after fork");
    return s;
}

template<class Body>
PyObject *guard(Body body) {
    // Even entering an autorelease pool can touch inherited Objective-C locks.
    if (module_owner != getpid()) {
        PyErr_SetString(PyExc_RuntimeError, "cannot use an inherited Metal extension after fork");
        return nullptr;
    }
    @autoreleasepool {
        try {
            @try { return body(); }
            @catch (NSException *e) { PyErr_SetString(PyExc_RuntimeError, e.description.UTF8String); }
        } catch (const std::invalid_argument &e) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
        } catch (const std::bad_alloc &) {
            PyErr_NoMemory();
        } catch (const std::exception &e) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, e.what());
        } catch (...) {
            PyErr_SetString(PyExc_RuntimeError, "unexpected Metal exception");
        }
        return nullptr;
    }
}
void dispose(PyObject *cap) {
    if (module_owner != getpid()) return;
#if PY_VERSION_HEX >= 0x030C0000
    auto *exc = PyErr_GetRaisedException();
#else
    PyObject *type, *value, *trace;
    PyErr_Fetch(&type, &value, &trace);
#endif
    auto *result = guard([&]() -> PyObject * {
        if (PyCapsule_IsValid(cap, program_name)) delete &unwrap<Compiled>(cap, program_name);
        else delete &unwrap<SessionPtr>(cap, episode_name);
        Py_RETURN_NONE;
    });
    if (result) Py_DECREF(result);
    else PyErr_WriteUnraisable(Py_None);
#if PY_VERSION_HEX >= 0x030C0000
    PyErr_SetRaisedException(exc);
#else
    PyErr_Restore(type, value, trace);
#endif
}
template<class T>
PyObject *capsule(std::unique_ptr<T> obj, const char *name) {
    auto *cap = PyCapsule_New(obj.get(), name, dispose);
    if (cap) obj.release();
    return cap;
}
using PyRef = std::unique_ptr<PyObject, decltype(&Py_DecRef)>;
PyRef own(PyObject *v) {
    if (!v) throw std::bad_alloc();
    return PyRef(v, Py_DecRef);
}

PyObject *compile_builtin_pair_program(PyObject *config) {
    auto p = std::make_shared<Program>();
    p->builtins(config);
    return capsule(std::make_unique<Compiled>(p), program_name);
}
PyObject *compile_custom_pair_program(PyObject *args) {
    PyObject *kernels, *a, *b, *slots;
    if (!PyArg_ParseTuple(args, "OOOO", &kernels, &a, &b, &slots)) return nullptr;
    auto p = std::make_shared<Program>();
    p->custom(kernels, a, b, slots);
    return capsule(std::make_unique<Compiled>(p), program_name);
}
PyObject *open_episode(PyObject *args) {
    PyObject *program, *bindings, *mode;
    if (!PyArg_ParseTuple(args, "OOO", &program, &bindings, &mode)) return nullptr;
    auto s = std::make_shared<Session>(unwrap<Compiled>(program, program_name));
    s->get().open(bindings, queues(mode));
    return capsule(std::make_unique<SessionPtr>(std::move(s)), episode_name);
}
void dispose_engine(PyObject *cap) {
    if (module_owner != getpid()) return;
    auto *table = static_cast<SelkieRtEngineVTable *>(
        PyCapsule_GetPointer(cap, SELKIE_RT_VTABLE_CAPSULE_NAME));
    if (table && static_cast<MetalEngine *>(table->ctx)->owner == getpid()) {
        GilRelease gil;
        table->destroy_ctx(table->ctx);
    }
}
int arm_mask(PyObject *arm) {
    auto name = arm ? str(arm) : "both";
    int mask = name == "both" ? 3 : name == "a" ? 1 : name == "b" ? 2 : 0;
    check(mask, "invalid pair arm");
    return mask;
}
PyObject *export_engine_vtable(PyObject *, PyObject *args, PyObject *kwargs) {
    return guard([&]() -> PyObject * {
        static const char *keys[] = {"ep_cap", "arm", "dep_event", "timeout_ms", "clear_outputs",
                                     "ref_a", "ref_b", "engine_id", nullptr};
        PyObject *cap, *arm = nullptr, *dep = Py_False, *timeout = nullptr, *clear = Py_True;
        PyObject *refs[2] = {Py_None, Py_None}, *name = nullptr;
        if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|OOOOOOO", const_cast<char **>(keys),
                &cap, &arm, &dep, &timeout, &clear, &refs[0], &refs[1], &name)) return nullptr;
        auto engine = std::make_unique<MetalEngine>();
        engine->session = unwrap<SessionPtr>(cap, episode_name);
        engine->mask = arm_mask(arm);
        check(PyBool_Check(dep) && PyBool_Check(clear), "expected boolean pair options");
        engine->dep = dep == Py_True;
        engine->clear = clear == Py_True;
        if (timeout) engine->timeout = number(timeout, UINT32_MAX);
        check(engine->timeout, "expected a positive timeout");
        auto idString = name ? str(name) : "gpu";
        check(idString.size() < sizeof(engine->name), "engine_id too long");
        memcpy(engine->name, idString.data(), idString.size());
        struct Buffers {
            Py_buffer views[2] = {};
            ~Buffers() { for (auto &v : views) if (v.obj) PyBuffer_Release(&v); }
        } buffers;
        for (int i = 0; i < 2; ++i) {
            if (refs[i] != Py_None && PyObject_GetBuffer(refs[i], &buffers.views[i], PyBUF_SIMPLE) < 0)
                return nullptr;
        }
        auto &s = *engine->session;
        auto lock = s.python_lock();
        auto &ep = s.get();
        ensure(!ep.pending && ep.completed.empty(), "consume all pair tickets before export");
        const bool builtin = !ep.program->builtin[0].kind.empty();
        check(builtin || !engine->clear, "custom Metal tapes require clear_outputs=False");
        check(builtin || (refs[0] == Py_None && refs[1] == Py_None),
              "output references require built-in Metal tapes");
        for (const auto &slot : ep.combined)
            check(slot.owned && !slot.dl_managed && !slot.py_owner, "native runtime requires owned leases");
        Reference copies[2];
        for (int i = 0; i < 2; ++i) {
            if (builtin && (engine->mask & (1 << i))) {
                auto index = ep.program->index(1 + 10 * i);
                const auto &slot = ep.combined[index];
                if (slot.storage_class) {
                    ep.contents(index);  // Shared readback is required for the checksum.
                    engine->output[i] = &slot;
                    if (engine->clear) check(!((slot.offset | slot.nbytes) & 3), "unaligned output clear");
                }
            }
            if (refs[i] == Py_None) continue;
            auto &v = buffers.views[i];
            check(engine->output[i] && v.buf && Size(v.len) == engine->output[i]->nbytes,
                  "reference must match a selected writable output slot");
            copies[i].size = Size(v.len);
            copies[i].data = std::make_unique<uint8_t[]>(v.len);
            memcpy(copies[i].data.get(), v.buf, v.len);
        }
        engine->table = {SELKIE_RT_ABI_VERSION, sizeof(SelkieRtEngineVTable), 0, engine.get(),
                         metal_submit, metal_wait, metal_wipe, metal_info, metal_destroy};
        auto *result = PyCapsule_New(&engine->table, SELKIE_RT_VTABLE_CAPSULE_NAME, dispose_engine);
        if (!result) return nullptr;
        for (int i = 0; i < 2; ++i) {
            s.refs[i].size = copies[i].size;
            s.refs[i].data = std::move(copies[i].data);
        }
        s.vtable_exported.store(true);
        engine.release();
        return result;
    });
}
PyObject *vtable_last_timing(PyObject *cap) {
    Session *s;
    if (PyCapsule_IsValid(cap, SELKIE_RT_VTABLE_CAPSULE_NAME)) {
        check(PyCapsule_GetDestructor(cap) == dispose_engine, "expected a Metal engine capsule");
        auto &table = unwrap<SelkieRtEngineVTable>(cap, SELKIE_RT_VTABLE_CAPSULE_NAME);
        s = static_cast<MetalEngine *>(table.ctx)->session.get();
    } else {
        s = &session(cap);
    }
    auto lock = s->python_lock();
    auto last = s->last;
    bool closed = !s->ep, quarantined = s->receipt.quarantine || g_quarantined.load();
    lock.unlock();
    auto timing = own(last.timing.dict());
    auto extra = own(Py_BuildValue("{s:K,s:O,s:O,s:K,s:O,s:O}",
        "ticks", U64(last.ticks), "parity_a", boolean(last.parity[0]), "parity_b", boolean(last.parity[1]),
        "checksum", U64(last.checksum), "closed", boolean(closed), "quarantined", boolean(quarantined)));
    if (PyDict_Update(timing.get(), extra.get()) < 0) return nullptr;
    return timing.release();
}
PyObject *submit_pair(PyObject *args) {
    PyObject *cap, *arm, *dep;
    if (!PyArg_ParseTuple(args, "OOO", &cap, &arm, &dep)) return nullptr;
    int mask = arm_mask(arm);
    check(PyBool_Check(dep), "invalid pair submission");
    auto &s = session(cap);
    auto lock = s.python_lock();
    return PyLong_FromUnsignedLongLong(s.get().submit_pair(mask, dep == Py_True));
}
PyObject *wait(PyObject *args) {
    PyObject *cap, *seq, *timeout;
    if (!PyArg_ParseTuple(args, "OOO", &cap, &seq, &timeout)) return nullptr;
    Size ms = number(timeout, UINT32_MAX);
    check(ms > 0, "expected a positive timeout");
    auto &s = session(cap);
    auto lock = s.python_lock();
    return s.get().wait(number(seq, UINT64_MAX), ms).dict();
}
PyObject *read_slot_bytes(PyObject *args) {
    PyObject *cap, *slot, *offset, *size;
    if (!PyArg_ParseTuple(args, "OOOO", &cap, &slot, &offset, &size)) return nullptr;
    auto &s = session(cap);
    auto lock = s.python_lock();
    auto &ep = s.get(true);
    Size i = ep.program->index(number(slot, INT_MAX)), off = number(offset), n = number(size);
    auto bytes = ep.combined[i].nbytes;
    check(off < bytes && n <= bytes - off, "invalid slot range");
    if (!n) n = bytes - off;
    auto data = own(PyBytes_FromStringAndSize(nullptr, n));
    ep.transfer(i, off, n, PyBytes_AS_STRING(data.get()), false);
    return data.release();
}
PyObject *write_slot_bytes(PyObject *args) {
    PyObject *cap, *slot, *data, *offset;
    if (!PyArg_ParseTuple(args, "OOOO", &cap, &slot, &data, &offset)) return nullptr;
    Py_buffer view{};
    if (PyObject_GetBuffer(data, &view, PyBUF_SIMPLE) < 0) return nullptr;
    struct Release { Py_buffer *v; ~Release() { PyBuffer_Release(v); } } release{&view};
    auto &s = session(cap);
    auto lock = s.python_lock();
    auto &ep = s.get();
    Size i = ep.program->index(number(slot, INT_MAX));
    check(ep.combined[i].storage_class != 0, "cannot write a read-only slot");
    ep.transfer(i, number(offset), view.len, static_cast<char *>(view.buf), true);
    Py_RETURN_NONE;
}
PyObject *clear_slot(PyObject *args) {
    PyObject *cap, *slot;
    if (!PyArg_ParseTuple(args, "OO", &cap, &slot)) return nullptr;
    auto &s = session(cap);
    auto lock = s.python_lock();
    auto &ep = s.get();
    ep.clear_slot(ep.program->index(number(slot, INT_MAX)));
    Py_RETURN_NONE;
}
PyObject *close_episode(PyObject *cap) {
    auto &s = session(cap);
    std::unique_ptr<PairEpisode> retired;
    {
        GilRelease gil;
        std::lock_guard<std::mutex> lock(s.mutex);
        s.close(false, &retired);
    }
    retired.reset();
    return s.receipt.dict();
}
PyObject *dlpack_buffer_identity(PyObject *cap) {
    // A non-consuming peek for the Python lease guard. Import still validates
    // shape, byte range, device identity and overlap before touching storage.
    check(PyCapsule_IsValid(cap, "dltensor"), "expected an unused dltensor capsule");
    auto *managed = static_cast<DLManagedTensor *>(PyCapsule_GetPointer(cap, "dltensor"));
    const auto &t = managed->dl_tensor;
    check(t.device.device_type == kDLMetal && !t.device.device_id && t.data,
          "expected a DLPack Metal buffer on device 0");
    return PyLong_FromVoidPtr(t.data);
}
PyObject *device_info(PyObject *) {
    auto dev = MTLCreateSystemDefaultDevice();
    return Py_BuildValue("{s:s,s:K,s:O,s:K,s:O,s:i}",
        "name", dev ? dev.name.UTF8String : "", "registry_id", U64(dev.registryID),
        "supports_metal4", boolean([dev supportsFamily:MTLGPUFamilyMetal4]),
        "max_buffer_length", U64(dev.maxBufferLength),
        "is_quarantined", boolean(g_quarantined.load()), "live_episodes", live_episodes.load());
}
PyObject *is_quarantined(PyObject *) { return PyBool_FromLong(g_quarantined.load()); }

PyObject *cross_cb_event_hops(PyObject *count) {
    Size hops = number(count, 4096);
    check(hops > 0, "expected a positive hop count");
    auto p = std::make_shared<Program>();
    p->hop = p->pipeline(p->library(kBuiltin), "ev_hop_write", width(1));
    p->add(0, 1, 4);
    Session s(p);
    s.get().open(nullptr, 2);
    double us = s.get().cross_cb_event_hops(hops);
    s.close();
    ensure(!s.receipt.quarantine, "event probe cleanup failed");
    auto wipe = own(s.receipt.dict());
    return Py_BuildValue("{s:K,s:d,s:d,s:O,s:O}", "hops", U64(hops), "wall_us", us,
                         "us_per_hop", us / hops, "parity", Py_True, "wipe", wipe.get());
}

bool matches_reference(PairEpisode &ep, int arm) {
    Size i = ep.program->index(arm * 10 + 1);
    auto *actual = ep.contents(i);
    auto *ref = ep.contents(ep.program->index(20 + arm));
    auto n = ep.combined[i].nbytes;
    if (ep.program->builtin[arm].kind != "prefill") return !memcmp(actual, ref, n);
    auto *a = static_cast<const float *>(actual);
    auto *b = static_cast<const float *>(ref);
    for (Size j = 0; j < n / sizeof(float); ++j) {
        if (!std::isfinite(a[j]) || !std::isfinite(b[j]) ||
            std::abs(a[j] - b[j]) > 1e-5f + 1e-4f * std::abs(b[j])) return false;
    }
    return true;
}
PyObject *run_builtin_pair_cert(PyObject *args) {
    PyObject *config, *mode, *count;
    if (!PyArg_ParseTuple(args, "OOO", &config, &mode, &count)) return nullptr;
    Size repeats = number(count);
    check(repeats > 0, "expected positive repeats");
    auto p = std::make_shared<Program>();
    p->builtins(config);
    // Reference outputs are mutable episode slots, covered by the same wipe.
    for (int arm = 0; arm < 2; ++arm)
        p->add(20 + arm, 2, p->slots[p->index(arm * 10 + 1)].bytes);
    Session s(p);
    auto &ep = s.get();
    ep.open(nullptr, queues(mode));
    auto soloA = own(PyList_New(0));
    auto soloB = own(PyList_New(0));
    auto paired = own(PyList_New(0));
    // DVFS-locking warmup before any timed solo or concurrent sample.
    for (int w = 0; w < 2; ++w) {
        ep.wait(ep.submit_pair(3, false), 5000);
    }
    for (int arm = 0; arm < 2; ++arm) {
        ep.clear_slot(p->index(arm * 10 + 1));
        ep.wait(ep.submit_pair(1 << arm, false, true), 5000);
        auto i = p->index(arm * 10 + 1);
        memcpy(ep.contents(p->index(20 + arm)), ep.contents(i), ep.combined[i].nbytes);
    }
    bool parity = true;
    for (Size i = 0; i < repeats; ++i) {
        // Mirrored interleaving (A, B, AB vs AB, B, A) cancels thermal/DVFS drift.
        auto runSolo = [&](int arm) {
            auto t = own(ep.wait(ep.submit_pair(1 << arm, false, true), 5000).dict());
            return PyList_Append(arm ? soloB.get() : soloA.get(), t.get()) >= 0;
        };
        auto runPair = [&]() {
            ep.clear_slot(p->index(1));
            ep.clear_slot(p->index(11));
            auto t = own(ep.wait(ep.submit_pair(3, false), 5000).dict());
            if (PyList_Append(paired.get(), t.get()) < 0) return false;
            parity &= matches_reference(ep, 0);
            parity &= matches_reference(ep, 1);
            return true;
        };
        if (i % 2 == 0) {
            if (!runSolo(0) || !runSolo(1) || !runPair()) return nullptr;
        } else {
            if (!runPair() || !runSolo(1) || !runSolo(0)) return nullptr;
        }
    }
    s.close();
    ensure(!s.receipt.quarantine, "pair certification cleanup failed");
    auto wipe = own(s.receipt.dict());
    return Py_BuildValue("{s:O,s:O,s:O,s:O,s:O,s:O,s:O}",
                         "solo_a", PyList_GET_ITEM(soloA.get(), 0),
                         "solo_b", PyList_GET_ITEM(soloB.get(), 0),
                         "solo_a_samples", soloA.get(),
                         "solo_b_samples", soloB.get(),
                         "paired", paired.get(),
                         "parity", boolean(parity), "wipe", wipe.get());
}

template<PyObject *(*fn)(PyObject *)>
PyObject *entry(PyObject *, PyObject *args) {
    return guard([&] { return fn(args); });
}
#define METHOD(fn, flags) {#fn, entry<fn>, flags, nullptr}
PyMethodDef methods[] = {
    METHOD(compile_builtin_pair_program, METH_O),
    METHOD(compile_custom_pair_program, METH_VARARGS),
    METHOD(open_episode, METH_VARARGS),
    {"export_engine_vtable", _PyCFunction_CAST(export_engine_vtable), METH_VARARGS | METH_KEYWORDS, nullptr},
    METHOD(vtable_last_timing, METH_O),
    METHOD(submit_pair, METH_VARARGS),
    METHOD(wait, METH_VARARGS),
    METHOD(read_slot_bytes, METH_VARARGS),
    METHOD(write_slot_bytes, METH_VARARGS),
    METHOD(clear_slot, METH_VARARGS),
    METHOD(close_episode, METH_O),
    METHOD(cross_cb_event_hops, METH_O),
    METHOD(run_builtin_pair_cert, METH_VARARGS),
    METHOD(dlpack_buffer_identity, METH_O),
    METHOD(device_info, METH_NOARGS),
    METHOD(is_quarantined, METH_NOARGS),
    {nullptr, nullptr, 0, nullptr}
};
#undef METHOD
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_selkie_multi_cb", nullptr, -1, methods,
                      nullptr, nullptr, nullptr, nullptr};
} // namespace

PyMODINIT_FUNC PyInit__selkie_multi_cb() {
    return PyModule_Create(&module);
}
