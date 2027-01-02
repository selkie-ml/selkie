#define PY_SSIZE_T_CLEAN
#include <Python.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <algorithm>
#include <atomic>
#include <cfenv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
#include "leases.h"
#include "zero_verify.h"

namespace {
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Encoder = id<MTL4ComputeCommandEncoder>;
using Table = id<MTL4ArgumentTable>;
using Clock = std::chrono::steady_clock;
using U64 = unsigned long long;  // Py_BuildValue K

struct alignas(128) RoundControlBlock {
    uint64_t pos, seed, ltw_epoch;
    uint32_t active_M, bucket_M, tree_depth, conv_cursor, ring_cursor, kv_span;
    uint32_t flash_splits, flags, max_ctx, _rsv0;
    int32_t tokens[8], anc[8];
    uint32_t row_pos[8];
    uint16_t tree_mask[8];
    uint32_t _pad[20];
};
static_assert(sizeof(RoundControlBlock) == 256);
static_assert(offsetof(RoundControlBlock, tokens) == 64);
constexpr NSUInteger controlBytes = sizeof(RoundControlBlock);
constexpr int ringDepth = 3;
constexpr NSUInteger helperWidth = 128;

void require(bool ok, const char *why) {
    if (!ok) throw std::invalid_argument(why);
}
void ensure(bool ok, const char *why, NSError *error = nil) {
    if (!ok) throw std::runtime_error(error
        ? std::string(why) + ": " + error.description.UTF8String : std::string(why));
}
void healthy() { ensure(!g_quarantined.load(), "Metal device quarantined"); }

PyObject *field(PyObject *d, const char *key, PyObject *fallback = nullptr) {
    require(PyDict_Check(d), "expected a spec dictionary");
    PyObject *v = PyDict_GetItemString(d, key);
    if (!v && !fallback) throw std::invalid_argument(std::string("missing field ") + key);
    return v ? v : fallback;
}
struct Seq {
    PyObject *seq;
    Py_ssize_t count;
    explicit Seq(PyObject *v) : seq(v) {
        require(PyTuple_Check(v) || PyList_Check(v), "expected a list or tuple");
        count = PySequence_Fast_GET_SIZE(v);
    }
    PyObject *operator[](Py_ssize_t i) const {
        require(i >= 0 && i < count, "sequence too short");
        return PySequence_Fast_GET_ITEM(seq, i);
    }
};
NSUInteger number(PyObject *v, NSUInteger maximum = PY_SSIZE_T_MAX) {
    require(PyLong_Check(v) && !PyBool_Check(v), "expected an integer");
    auto n = PyLong_AsUnsignedLongLong(v);
    if (PyErr_Occurred()) {
        PyErr_Clear();
        throw std::invalid_argument("expected a nonnegative integer in range");
    }
    require(n <= maximum, "integer out of range");
    return n;
}
int indexOf(PyObject *v) { return int(number(v, INT_MAX)); }
NSUInteger option(PyObject *d, const char *key, NSUInteger fallback = 0) {
    auto *v = field(d, key, Py_None);
    return v == Py_None ? fallback : number(v);
}
bool flag(PyObject *d, const char *key, bool fallback) {
    auto *v = field(d, key, fallback ? Py_True : Py_False);
    require(PyBool_Check(v), "expected a boolean");
    return v == Py_True;
}
std::string stringOf(PyObject *v) {
    require(PyUnicode_Check(v), "expected a string");
    Py_ssize_t n;
    const char *s = PyUnicode_AsUTF8AndSize(v, &n);
    require(s && n && !memchr(s, 0, n), "expected a nonempty string without NULs");
    return std::string(s, n);
}
MTLSize dimensions(PyObject *v) {
    Seq dims(v);
    require(dims.count == 3, "expected three dimensions");
    MTLSize s = MTLSizeMake(number(dims[0], UINT32_MAX), number(dims[1], UINT32_MAX),
                           number(dims[2], UINT32_MAX));
    require(s.width && s.height && s.depth, "zero dimension");
    return s;
}

struct Kernel {
    Pipeline pso;
    MTLSize threads;
    bool support_icb;
};
struct Slot {
    int slot_id, storage;
    NSUInteger nbytes, align;
    bool operator==(const Slot &s) const {
        return slot_id == s.slot_id && storage == s.storage && nbytes == s.nbytes && align == s.align;
    }
};
struct IndirectGrid { uint32_t x, y, z; };
static_assert(sizeof(IndirectGrid) == 12);
struct Arg { NSUInteger index, slot, offset; bool writes = false, produces = false; };
enum class Kind { Launch, Fill, Copy };
enum Barrier { NONE, EXEC_WAR, DEVICE_RAW, BLIT_TO_DISPATCH, ORDER_BLIT };
struct Op {
    Kind kind;
    std::string op_id;
    std::string kernel_id;
    std::string grid_policy = "default";
    std::string grid_producer;
    size_t grid_slot = 0, grid_offset = 0;
    Kernel kernel{};
    MTLSize grid{};
    std::vector<Arg> args;
    NSUInteger tg_mem_bytes = 0, tg_mem_index = 0;
    bool dispatch_threads = false;
    NSUInteger src = 0, dst = 0, src_off = 0, dst_off = 0, nbytes = 0;
    uint8_t value = 0;
    Barrier before = NONE;
};
struct Segment {
    bool indirect;
    std::vector<Op> ops;
};
struct Bucket {
    std::vector<Segment> segments;
    bool fixed_rows = false;
    std::map<std::string, MTLSize> direct_limits;
    // Explicit split policies resize only X. Legacy producers keep their
    // original bounded overrides for the other axes.
    std::map<std::string, bool> flash_producers;
    std::map<std::string, int> bounded_active_m;
    int bma_slot = -1;
    std::string bma_producer;
    std::set<std::string> fixed_grids;
};
using TapeKey = std::pair<std::string, int>;

static const char kStridedWipeSource[] = R"MSL(
#include <metal_stdlib>
using namespace metal;
typedef ulong uint64_t;

// desc = {bytes per span, byte stride, count, first address modulo eight}.
kernel void wipe_zero_strided(device uchar *buf [[buffer(0)]],
                              constant uint64_t *desc [[buffer(1)]],
                              uint gid [[thread_position_in_grid]],
                              uint gsize [[threads_per_grid]]) {
    const ulong size = desc[0], stride = desc[1], count = desc[2];
    if (((size | stride | desc[3]) & 7ul) == 0) {
        device ulong *words = reinterpret_cast<device ulong *>(buf);
        const ulong width = size / 8;
        for (ulong i = gid; i < count * width; i += gsize)
            words[(i / width) * (stride / 8) + i % width] = 0;
    } else {
        for (ulong i = gid; i < count * size; i += gsize)
            buf[(i / size) * stride + i % size] = 0;
    }
}

kernel void verify_zero_strided_u64(device const uchar *buf [[buffer(0)]],
                                    device atomic_uint *nonzero_flag [[buffer(1)]],
                                    constant uint64_t *desc [[buffer(2)]],
                                    uint gid [[thread_position_in_grid]],
                                    uint gsize [[threads_per_grid]]) {
    const ulong size = desc[0], stride = desc[1], count = desc[2];
    ulong acc = 0;
    if (((size | stride | desc[3]) & 7ul) == 0) {
        device const ulong *words = reinterpret_cast<device const ulong *>(buf);
        const ulong width = size / 8;
        for (ulong i = gid; i < count * width; i += gsize)
            acc |= words[(i / width) * (stride / 8) + i % width];
    } else {
        for (ulong i = gid; i < count * size; i += gsize)
            acc |= buf[(i / size) * stride + i % size];
    }
    if (acc != 0ull)
        atomic_fetch_or_explicit(nonzero_flag, 1u, memory_order_relaxed);
}
)MSL";

// Programs contain only immutable plans and pipelines. All bound addresses
// (including indirect commands and argument tables) belong to one episode.
struct Program {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTL4Compiler> compiler;
    id<MTL4CommandQueue> q4;
    std::string mode;
    std::map<std::string, Kernel> kernels;
    std::map<TapeKey, Bucket> buckets;
    std::vector<Slot> slots;
    std::map<int, size_t> indices;
    size_t rcb_slot, out_slot;
    Pipeline verify, wipe, byte_copy, wipe_strided, verify_strided;

    size_t slot(int key) const {
        auto it = indices.find(key);
        require(it != indices.end(), "unknown slot_id");
        return it->second;
    }
    size_t ref(PyObject *d, const char *key) const { return slot(indexOf(field(d, key))); }

    id<MTLLibrary> library(const char *source) const {
        return selkie_compile_msl4_library(device, compiler, source);
    }
    Pipeline pipeline(id<MTLLibrary> lib, const char *name, MTLSize threads, bool support_icb) const {
        const auto limit = device.maxThreadsPerThreadgroup;
        require(threads.width <= limit.width && threads.height <= limit.height &&
                threads.depth <= limit.depth, "threadgroup dimensions exceed device limits");
        auto fn = [MTL4LibraryFunctionDescriptor new];
        fn.library = lib;
        fn.name = [NSString stringWithUTF8String:name];
        auto desc = [MTL4ComputePipelineDescriptor new];
        desc.computeFunctionDescriptor = fn;
        desc.requiredThreadsPerThreadgroup = threads;
        desc.supportIndirectCommandBuffers = support_icb ? MTL4IndirectCommandBufferSupportStateEnabled
                                                       : MTL4IndirectCommandBufferSupportStateDisabled;
        NSError *error = nil;
        auto pso = [compiler newComputePipelineStateWithDescriptor:desc compilerTaskOptions:nil error:&error];
        ensure(pso != nil, name, error);
        require(threads.width * threads.height * threads.depth <= pso.maxTotalThreadsPerThreadgroup,
                "threadgroup exceeds pipeline limit");
        return pso;
    }
    void compile(PyObject *spec, PyObject *plans, const char *requested) {
        mode = requested;
        require(mode == "hybrid_icb4" || mode == "direct_m4", "unknown mode");
        require(PyDict_Check(spec) && PyDict_Check(plans) && PyDict_Size(plans), "invalid kernel/bucket specs");
        ensure([device supportsFamily:MTLGPUFamilyMetal4], "Metal 4 unavailable");
        NSError *error = nil;
        compiler = [device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&error];
        ensure(compiler != nil, "Metal 4 compiler unavailable", error);
        q4 = [device newMTL4CommandQueue];
        ensure(q4 != nil, "Metal 4 queue unavailable");
        auto helpers = library(kZeroVerifySource);
        auto width = MTLSizeMake(helperWidth, 1, 1);
        verify = pipeline(helpers, "verify_zero_u64", width, false);
        wipe = pipeline(helpers, "wipe_zero_bytes", width, false);
        byte_copy = pipeline(helpers, "copy_slot_bytes", width, false);
        auto strided = library(kStridedWipeSource);
        wipe_strided = pipeline(strided, "wipe_zero_strided", width, false);
        verify_strided = pipeline(strided, "verify_zero_strided_u64", width, false);
        std::map<std::string, id<MTLLibrary>> libraries;
        PyObject *key, *v;
        Py_ssize_t pos = 0;
        while (PyDict_Next(spec, &pos, &key, &v)) {
            auto source = stringOf(field(v, "source"));
            auto &lib = libraries[source];
            if (!lib) lib = library(source.c_str());
            auto name = stringOf(field(v, "name"));
            auto threads = dimensions(field(v, "threads"));
            bool icb = (mode == "hybrid_icb4") && flag(v, "support_icb", true);
            kernels.emplace(stringOf(key), Kernel{pipeline(lib, name.c_str(), threads, icb), threads, icb});
        }
        pos = 0;
        while (PyDict_Next(plans, &pos, &key, &v)) {
            std::string plan_kind;
            PyObject *width = key;
            if (PyTuple_Check(key)) {
                Seq pair(key);
                require(pair.count == 2, "expected (plan_kind, bucket_m)");
                plan_kind = stringOf(pair[0]);
                width = pair[1];
            }
            int m = indexOf(width);
            require((m == 1 || m == 4 || m == 8) && option(v, "bucket_m", m) == NSUInteger(m),
                    "invalid bucket_m");
            parseSlots(v);
            require(buckets.emplace(TapeKey{plan_kind, m}, parseBucket(v)).second, "duplicate plan");
        }
    }
    void parseSlots(PyObject *plan) {
        Seq entries(field(plan, "slots"));
        std::vector<Slot> parsed;
        for (Py_ssize_t i = 0; i < entries.count; ++i) {
            auto *v = entries[i];
            auto *storage = field(v, "storage", Py_None);
            int cls = indexOf(storage == Py_None ? field(v, "storage_class") : storage);
            auto size = number(field(v, "nbytes"), device.maxBufferLength);
            auto align = option(v, "align", 128);
            require(cls <= 4 && size && align && !(align & (align - 1)), "invalid slot size/storage/alignment");
            require(flag(v, "wipe_on_exit", cls != 0) == (cls != 0), "invalid wipe_on_exit");
            parsed.push_back({indexOf(field(v, "slot_id")), cls, size, align});
        }
        std::sort(parsed.begin(), parsed.end(), [](const Slot &a, const Slot &b) { return a.slot_id < b.slot_id; });
        if (buckets.empty()) {
            slots = parsed;
            for (size_t i = 0; i < slots.size(); ++i)
                require(indices.emplace(slots[i].slot_id, i).second, "duplicate slot_id");
            rcb_slot = ref(plan, "rcb_slot");
            out_slot = ref(plan, "out_slot");
        }
        require(parsed == slots && rcb_slot == ref(plan, "rcb_slot") && out_slot == ref(plan, "out_slot"),
                "bucket slot layouts differ");
        require(rcb_slot != out_slot && slots[rcb_slot].nbytes == controlBytes &&
                slots[rcb_slot].storage && slots[out_slot].storage, "invalid control or output slot");
        Seq wipe_slots(field(plan, "wipe_slots"));
        std::set<size_t> covered;
        for (Py_ssize_t i = 0; i < wipe_slots.count; ++i)
            require(covered.insert(slot(indexOf(wipe_slots[i]))).second, "duplicate wipe slot");
        for (size_t i = 0; i < slots.size(); ++i)
            require(bool(covered.count(i)) == (slots[i].storage != 0), "wipe_slots must cover exactly mutable slots");
    }
    Op parseOp(PyObject *v, bool indirect, bool blit) const {
        Op op{};
        op.op_id = stringOf(field(v, "op_id"));
        auto kind = stringOf(field(v, "kind"));
        auto *grid_ref = field(v, "indirect_grid", Py_None);
        require(!blit || grid_ref == Py_None, "indirect grid requires direct compute");
        if (blit) {
            require(kind == "fill" || kind == "copy", "expected blit op");
            bool fill = kind == "fill";
            op.kind = fill ? Kind::Fill : Kind::Copy;
            op.nbytes = number(field(v, "nbytes"));
            op.dst = ref(v, fill ? "slot_id" : "dst_slot");
            op.dst_off = option(v, fill ? "offset" : "dst_off");
            auto fits = [&](size_t s, NSUInteger off) {
                return off <= slots[s].nbytes && op.nbytes <= slots[s].nbytes - off;
            };
            require(op.nbytes && slots[op.dst].storage && fits(op.dst, op.dst_off), "invalid blit destination");
            if (fill) {
                auto value = option(v, "value");
                require(value <= 255, "invalid fill value");
                op.value = uint8_t(value);
            } else {
                op.src = ref(v, "src_slot");
                op.src_off = option(v, "src_off");
                require(fits(op.src, op.src_off), "invalid copy source");
                require(op.src != op.dst || op.src_off + op.nbytes <= op.dst_off ||
                        op.dst_off + op.nbytes <= op.src_off, "overlapping copy");
            }
            return op;
        }
        require(kind == "launch", "expected launch op");
        op.kind = Kind::Launch;
        if (auto *policy = PyDict_GetItemString(v, "grid_policy"))
            op.grid_policy = stringOf(policy);
        if (grid_ref != Py_None) {
            require(op.grid_policy == "default" || op.grid_policy == "indirect_threadgroups",
                    "conflicting indirect grid policy");
            op.grid_policy = "indirect_threadgroups";
            op.grid_slot = ref(grid_ref, "slot_id");
            op.grid_offset = number(field(grid_ref, "byte_offset"));
            op.grid_producer = stringOf(field(grid_ref, "producer_op_id"));
            const auto &s = slots[op.grid_slot];
            require(s.storage && op.grid_slot != rcb_slot && op.grid_slot != out_slot &&
                    s.align >= 4 && !(op.grid_offset & 3) && op.grid_offset <= s.nbytes &&
                    sizeof(IndirectGrid) <= s.nbytes - op.grid_offset, "invalid indirect grid storage");
        } else require(op.grid_policy == "default" || op.grid_policy == "fixed" ||
                op.grid_policy == "flash_splits_x" || op.grid_policy == "bounded_active_m_x" ||
                op.grid_policy == "bounded_active_m_y" || op.grid_policy == "bounded_bma_groups_y",
                "invalid grid policy");
        require(!indirect || op.grid_policy == "default" || op.grid_policy == "fixed",
                "resizable grid requires a direct launch");
        auto it = kernels.find(stringOf(field(v, "kernel_id")));
        require(it != kernels.end(), "unknown kernel_id");
        op.kernel_id = it->first;
        op.kernel = it->second;
        auto *t = field(v, "threads", Py_None);
        if (t != Py_None) {
            auto a = dimensions(t), b = op.kernel.threads;
            require(a.width == b.width && a.height == b.height && a.depth == b.depth,
                    "launch threads differ from kernel");
        }
        op.dispatch_threads = flag(v, "dispatch_threads", false);
        require(op.grid_producer.empty() || !op.dispatch_threads, "indirect grid requires threadgroups");
        require(!indirect || (op.kernel.support_icb && !op.dispatch_threads), "unsupported indirect launch");
        op.grid = dimensions(field(v, "grid"));
        op.tg_mem_bytes = option(v, "tg_mem_bytes");
        op.tg_mem_index = option(v, "tg_mem_index");
        require(op.tg_mem_index < 4 && op.tg_mem_bytes % 16 == 0 &&
                op.tg_mem_bytes + op.kernel.pso.staticThreadgroupMemoryLength <= device.maxThreadgroupMemoryLength,
                "invalid threadgroup memory");
        Seq bindings(field(v, "bindings"));
        uint32_t mask = 0;
        for (Py_ssize_t i = 0; i < bindings.count; ++i) {
            auto *a = bindings[i];
            NSUInteger arg = number(field(a, "arg_index"), 29);
            size_t s = ref(a, "slot_id");
            auto off = option(a, "byte_offset");
            require(!(mask & (1u << arg)) && off < slots[s].nbytes, "duplicate argument or invalid byte offset");
            mask |= 1u << arg;
            auto *access = field(a, "access", Py_None);
            if (arg == 2 && (op.grid_policy == "bounded_bma_groups_y" || op.kernel_id == "ms_bma_mix_reduce"))
                require(slots[s].storage == 4 && slots[s].nbytes >= 8 && !off && s != rcb_slot &&
                        s != out_slot && access != Py_None && stringOf(access) == "read",
                        "expected read-only BMA control at argument 2");
            Arg binding{arg, s, off};
            if (access != Py_None) {
                auto access_mode = stringOf(access);
                require(access_mode == "read" || (slots[s].storage &&
                        (access_mode == "write" || access_mode == "atomic_add")),
                        "invalid access or write to read-only weight");
                binding.writes = access_mode != "read";
                binding.produces = access_mode == "write";
            }
            op.args.push_back(binding);
        }
        if (flag(v, "uses_rcb", true)) op.args.push_back({30, rcb_slot, 0});
        return op;
    }
    Bucket parseBucket(PyObject *v) const {
        Bucket bucket;
        bucket.fixed_rows = flag(v, "fixed_rows", false);
        Seq spans(field(v, "segments")), epochs(field(v, "epochs"));
        std::set<std::string> names;
        struct Writer { std::string id; Py_ssize_t epoch; NSUInteger offset; };
        std::map<size_t, Writer> writers;
        Py_ssize_t cursor = 0;
        for (Py_ssize_t i = 0; i < spans.count; ++i) {
            auto *span = spans[i];
            auto kind = stringOf(field(span, "kind"));
            require(kind == "blit" || kind == "icb" || kind == "direct", "unknown segment kind");
            auto start = number(field(span, "start_epoch"));
            Py_ssize_t end = number(field(span, "end_epoch"), epochs.count);
            require(start == NSUInteger(cursor) && end > cursor, "invalid segment coverage");
            Segment seg{kind == "icb" && mode == "hybrid_icb4", {}};
            for (; cursor < end; ++cursor) {
                auto *epoch = epochs[cursor];
                auto barrier = option(epoch, "pre_barrier");
                require(barrier <= BLIT_TO_DISPATCH, "unsupported barrier kind");
                require(!seg.indirect || seg.ops.empty() || barrier != BLIT_TO_DISPATCH,
                        "blit barrier inside ICB");
                Seq ops(field(epoch, "ops"));
                require(ops.count > 0, "empty epoch");
                bool concurrent = flag(epoch, "concurrent", false);
                if (kind != "blit" && !concurrent)
                    require(ops.count == 1, "nonconcurrent compute epoch must contain one launch");
                for (Py_ssize_t j = 0; j < ops.count; ++j) {
                    auto op = parseOp(ops[j], seg.indirect, kind == "blit");
                    require(names.insert(op.op_id).second, "duplicate op_id");
                    if (!op.grid_producer.empty()) {
                        auto it = writers.find(op.grid_slot);
                        require(kind == "direct" && barrier == DEVICE_RAW && it != writers.end() &&
                                it->second.epoch < cursor && it->second.id == op.grid_producer &&
                                it->second.offset <= op.grid_offset,
                                "indirect grid requires a dominating direct producer and DEVICE_RAW");
                        bucket.fixed_grids.insert(op.grid_producer);
                    }
                    if (op.kind != Kind::Launch) writers.erase(op.dst);
                    for (const auto &a : op.args) if (a.writes) {
                        require(op.grid_producer.empty() || a.slot != op.grid_slot,
                                "indirect grid aliases dispatch output");
                        if (kind == "direct" && op.grid_producer.empty() && a.produces && ops.count == 1)
                            writers[a.slot] = {op.op_id, cursor, a.offset};
                        else writers.erase(a.slot);
                    }
                    if (op.grid_policy == "bounded_bma_groups_y" || op.kernel_id == "ms_bma_mix_reduce") {
                        auto ctrl = std::find_if(op.args.begin(), op.args.end(), [](Arg a) { return a.index == 2; });
                        require(ctrl != op.args.end() && !op.dispatch_threads &&
                                (bucket.bma_slot < 0 || bucket.bma_slot == int(ctrl->slot)),
                                "missing or inconsistent BMA control");
                        bucket.bma_slot = int(ctrl->slot);
                    }
                    if (!seg.indirect && op.kind == Kind::Launch) {
                        if (op.grid_producer.empty()) bucket.direct_limits.emplace(op.op_id, op.grid);
                        bool legacy = op.grid_policy == "default";
                        bool uses_ltw_slab = false;
                        for (const auto &a : op.args)
                            if (slots[a.slot].storage == 3) uses_ltw_slab = true;
                        bool fixed_safety = uses_ltw_slab
                            || op.op_id.find("selkie_copyback_") != std::string::npos
                            || op.kernel_id.find("selkie_copyback_") != std::string::npos
                            || op.op_id.find("_ltw") != std::string::npos
                            || op.kernel_id.find("_ltw") != std::string::npos;
                        if (op.grid_policy == "flash_splits_x" ||
                            (legacy && (op.op_id.find("global_attn_producer") != std::string::npos ||
                                        op.op_id.find("flash_decoding_producer") != std::string::npos))) {
                            require(!fixed_safety, "fixed geometry launch cannot use flash_splits_x grid policy");
                            bucket.flash_producers.emplace(op.op_id, !legacy);
                        }
                        if (op.grid_policy == "bounded_active_m_x" || op.grid_policy == "bounded_active_m_y") {
                            require(!fixed_safety, "fixed geometry launch cannot use bounded_active_m grid policy");
                            bucket.bounded_active_m.emplace(op.op_id, op.grid_policy == "bounded_active_m_y" ? 1 : 0);
                        }
                        if (op.grid_policy == "bounded_bma_groups_y") {
                            require(!fixed_safety && bucket.bma_producer.empty(), "invalid BMA stage 1 grid");
                            bucket.bma_producer = op.op_id;
                        }
                        if (op.grid_policy == "fixed" || fixed_safety ||
                            (legacy && op.op_id.find("lm_head") != std::string::npos))
                            bucket.fixed_grids.insert(op.op_id);
                    }
                    // Only the first op carries the epoch boundary. Subsequent
                    // blit epochs may consume writes from either encoder stage.
                    if (!j) op.before = kind == "blit" && cursor ? ORDER_BLIT : Barrier(barrier);
                    seg.ops.push_back(std::move(op));
                }
            }
            bucket.segments.push_back(std::move(seg));
        }
        require(cursor && cursor == epochs.count, "incomplete segment coverage");
        return bucket;
    }
};

using Compiled = std::shared_ptr<const Program>;
using Overrides = std::map<std::string, MTLSize>;
struct PreparedSlot {
    bool valid = false;
    std::string plan_kind;
    int bucket_m = 0, profile_mode = 0;
    bool use_rcb_copy = false;
    double prepare_encode_us = 0;
    uint64_t allocator_bytes = 0;
    Overrides grid_overrides{};
};
struct BoundSegment {
    const Segment *plan;
    id<MTLIndirectCommandBuffer> icb;
    std::vector<Table> tables;
};

struct GilRelease {
    PyThreadState *state = PyEval_SaveThread();
    GilRelease() = default;
    GilRelease(const GilRelease &) = delete;
    ~GilRelease() { PyEval_RestoreThread(state); }
};
struct Feedback {
    std::atomic<bool> ready{false};
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    NSError *failure = nil;
    double agx_ms = 0;

    void wait() {
        intptr_t rc;
        {
            GilRelease gil;
            rc = dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5000*NSEC_PER_MSEC));
        }
        ensure(rc == 0, "Metal feedback timeout");
        ensure(failure == nil, "Metal dispatch failed", failure);
    }
};
struct Receipt {
    uint64_t ticket;
    int bucket;
    int ring_slot = 0;
    int profile_mode = 0;  // 0=off, 1=hw+feedback, 2=hw_only (no MTL4CommitFeedback)
    double encode_us = 0, hw_ms = 0, agx_ms = 0;
    uint64_t allocator_bytes = 0;
    double prepare_encode_us = -1;  // Ordinary submissions have no separate preparation phase.
    PyObject *dict(bool completed) const {
        auto *result = Py_BuildValue("{s:K,s:i,s:i,s:O,s:O,s:d,s:K,s:N,s:N}",
            "ticket_id", U64(ticket), "bucket_m", bucket, "ring_slot", ring_slot,
            "profile", profile_mode ? Py_True : Py_False,
            "completed", completed ? Py_True : Py_False, "cpu_encode_us", encode_us,
            "allocator_bytes", U64(allocator_bytes),
            "hw_gpu_ms", completed && profile_mode ? PyFloat_FromDouble(hw_ms) : Py_NewRef(Py_None),
            "agx_gpu_ms", completed && agx_ms > 0 ? PyFloat_FromDouble(agx_ms) : Py_NewRef(Py_None));
        if (result && prepare_encode_us >= 0) {
            auto *us = PyFloat_FromDouble(prepare_encode_us);
            if (!us || PyDict_SetItemString(result, "prepare_encode_us", us) < 0) Py_CLEAR(result);
            Py_XDECREF(us);
        }
        return result;
    }
};
struct WipeReceipt {
    std::vector<int> wiped_slots;
    uint64_t wiped_bytes = 0, allocation_count = 0;
    uint32_t status = UINT32_MAX;
    bool detached = false, quarantine = false, pooled_reuse = false;
    PyObject *dict() const {
        auto *ids = PyTuple_New(wiped_slots.size());
        if (!ids) return nullptr;
        for (size_t i = 0; i < wiped_slots.size(); ++i) {
            auto *value = PyLong_FromLong(wiped_slots[i]);
            if (!value) {
                Py_DECREF(ids);
                return nullptr;
            }
            PyTuple_SET_ITEM(ids, i, value);
        }
        auto *result = Py_BuildValue("{s:N,s:K,s:O,s:I,s:O,s:K,s:O}",
            "wiped_slots", ids,
            "wiped_bytes", U64(wiped_bytes), "wipe_verified", !status ? Py_True : Py_False,
            "verify_zero_status", status, "residency_detached", detached ? Py_True : Py_False,
            "allocation_count", U64(allocation_count), "quarantine_triggered", quarantine ? Py_True : Py_False);
        if (result && pooled_reuse && PyDict_SetItemString(result, "pooled_reuse", Py_True) < 0)
            Py_CLEAR(result);
        return result;
    }
};

void barrier(Encoder enc, Barrier kind) {
    if (kind == ORDER_BLIT)
        [enc barrierAfterEncoderStages:MTLStageBlit | MTLStageDispatch beforeEncoderStages:MTLStageBlit
                     visibilityOptions:MTL4VisibilityOptionDevice];
    else if (kind == BLIT_TO_DISPATCH)
        [enc barrierAfterEncoderStages:MTLStageBlit | MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch | MTLStageBlit
                     visibilityOptions:MTL4VisibilityOptionDevice];
    else if (kind == DEVICE_RAW || kind == EXEC_WAR)
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:(kind == EXEC_WAR ? MTL4VisibilityOptionNone : MTL4VisibilityOptionDevice)];
}

// Keep ARC-managed storage outside the raw Python object allocation.
struct ViewBacking { Buffer buffer; char *data; NSUInteger nbytes; };
struct WeightBuffer {
    PyObject_HEAD
    ViewBacking *backing;
    Py_ssize_t writable_exports;
    bool sealed;
};
constexpr PyTypeObject bufferType() {
    PyTypeObject type{};
    type.ob_base = {PyObject_HEAD_INIT(nullptr) 0};
    return type;
}
PyTypeObject weight_type = bufferType();

struct BoundEpisode {
    Compiled program;
    std::vector<SlotLease> leases;
    std::map<TapeKey, std::vector<BoundSegment>> tapes;
    id<MTLDevice> device;
    double timestamp_hz = 0.0;
    id<MTL4CommandQueue> q4;
    id<MTL4CommandAllocator> allocators[ringDepth];
    id<MTL4CommandBuffer> cbs[ringDepth];
    id<MTL4CounterHeap> heaps[ringDepth];
    id<MTL4CommandAllocator> window_allocator = nil;
    id<MTL4CommandBuffer> window_cb = nil;
    id<MTL4CounterHeap> window_heap = nil;
    NSUInteger window_heap_cap = 0;
    id<MTLSharedEvent> event, aux_event;
    id<MTLResidencySet> residency;
    Buffer rcb_ring, verify_status_buf, verify_len_buf, staging;
    Buffer reset_desc_buf = nil;
    std::shared_ptr<ViewBacking> output_backing;
    std::vector<std::vector<std::pair<NSUInteger, NSUInteger>>> host_dirty;
    std::vector<bool> host_dirty_full;
    Table helper_table;
    uint64_t slot_tickets[ringDepth]{};
    PreparedSlot prepared[ringDepth];
    std::shared_ptr<Feedback> feedback[ringDepth];
    Receipt recent[ringDepth]{};
    std::unordered_map<uint64_t, Receipt> pending;
    uint64_t next_ticket = 0, completed_ticket = 0, aux_ticket = 0;
    uint64_t burst_ticket = 0;
    int retiring = 0;
    bool collecting = false;
    NSUInteger icb_count = 0;
    bool resident = false, attached = false, wipe_required = false, uncertain = false;
    bool profile_failed = false;

    explicit BoundEpisode(Compiled p) : program(std::move(p)), device(program->device) {}
    ~BoundEpisode() {
        // Destruction (including failed opens) runs with the GIL held.
        // SlotLease releases DLPack owners with their producer's deleter.
        for (auto &lease : leases)
            if (!lease.dl_managed) Py_CLEAR(lease.py_owner);
    }

    Table table() const {
        auto desc = [MTL4ArgumentTableDescriptor new];
        desc.maxBufferBindCount = 31;
        desc.initializeBindings = YES;
        NSError *error = nil;
        auto t = [device newArgumentTableWithDescriptor:desc error:&error];
        ensure(t != nil, "argument table unavailable", error);
        return t;
    }
    Buffer shared(NSUInteger bytes) const {
        auto b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        ensure(b && b.contents && b.gpuAddress, "shared buffer unavailable");
        return b;
    }
    void bake(BoundSegment &bound) {
        const auto &seg = *bound.plan;
        if (seg.indirect) {
            auto desc = [MTLIndirectCommandBufferDescriptor new];
            desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
            desc.inheritPipelineState = NO;
            desc.inheritBuffers = NO;
            NSUInteger max_bind = 1;
            for (const auto &op : seg.ops)
                for (auto a : op.args)
                    max_bind = std::max(max_bind, a.index + 1);
            desc.maxKernelBufferBindCount = max_bind;
            if ([desc respondsToSelector:NSSelectorFromString(@"setMaxKernelThreadgroupMemoryBindCount:")])
                [desc setValue:@4 forKey:@"maxKernelThreadgroupMemoryBindCount"];
            bound.icb = [device newIndirectCommandBufferWithDescriptor:desc maxCommandCount:seg.ops.size()
                                                               options:MTLResourceStorageModeShared];
            ensure(bound.icb != nil, "indirect command buffer unavailable");
            [residency addAllocation:bound.icb];
            ++icb_count;
        }
        if (!bound.icb) bound.tables.resize(seg.ops.size());
        for (size_t i = 0; i < seg.ops.size(); ++i) {
            const auto &op = seg.ops[i];
            if (op.kind != Kind::Launch) {
                NSUInteger offsets = leases[op.dst].offset + op.dst_off;
                if (op.kind == Kind::Copy) offsets |= leases[op.src].offset + op.src_off;
                require(!((offsets | op.nbytes) & 3), "unaligned blit in plan");
                continue;
            }
            if (!bound.icb) {
                auto t = table();
                bound.tables[i] = t;
                for (auto a : op.args)
                    [t setAddress:leases[a.slot].gpu_address + a.offset atIndex:a.index];
                continue;
            }
            auto cmd = [bound.icb indirectComputeCommandAtIndex:i];
            ensure(cmd != nil, "indirect compute command unavailable");
            [cmd reset];
            [cmd setComputePipelineState:op.kernel.pso];
            for (auto a : op.args) {
                const auto &s = leases[a.slot];
                [cmd setKernelBuffer:s.buffer offset:s.offset + a.offset atIndex:a.index];
            }
            if (op.tg_mem_bytes)
                [cmd setThreadgroupMemoryLength:op.tg_mem_bytes atIndex:op.tg_mem_index];
            if (i && (op.before == DEVICE_RAW || op.before == EXEC_WAR)) [cmd setBarrier];
            [cmd concurrentDispatchThreadgroups:op.grid threadsPerThreadgroup:op.kernel.threads];
        }
    }

    template<class Body>
    void encode(int slot, id<MTL4CounterHeap> heap, Body body) {
        auto allocator = allocators[slot];
        auto cb = cbs[slot];
        [allocator reset];
        [cb beginCommandBufferWithAllocator:allocator];
        @try {
            if (heap) [cb writeTimestampIntoHeap:heap atIndex:0];
            auto enc = [cb computeCommandEncoder];
            ensure(enc != nil, "compute encoder unavailable");
            @try { body(enc); }
            @finally { [enc endEncoding]; }
            if (heap) [cb writeTimestampIntoHeap:heap atIndex:1];
        } @finally { [cb endCommandBuffer]; }
    }
    void commit(int slot, id<MTLSharedEvent> ev, uint64_t ticket, std::shared_ptr<Feedback> profile) {
        id<MTL4CommandBuffer> __unsafe_unretained submitted = cbs[slot];
        uncertain = true;
        @try {
            if (profile) {
                auto options = [MTL4CommitOptions new];
                [options addFeedbackHandler:^(id<MTL4CommitFeedback> info) {
                    profile->failure = info.error;
                    if ([info respondsToSelector:@selector(GPUStartTime)] &&
                        [info respondsToSelector:@selector(GPUEndTime)] && info.GPUStartTime > 0)
                        profile->agx_ms = (info.GPUEndTime - info.GPUStartTime) * 1000;
                    dispatch_semaphore_signal(profile->done);
                    profile->ready.store(true);
                }];
                [q4 commit:&submitted count:1 options:options];
            } else {
                [q4 commit:&submitted count:1];
            }
            [q4 signalEvent:ev value:ticket];
            uncertain = false;
        } @finally {
            if (uncertain) g_quarantined.store(true);
        }
    }
    void fence(id<MTLSharedEvent> ev, uint64_t ticket) {
        uncertain = true;
        @try {
            if ([ev signaledValue] >= ticket) {
                uncertain = false;
                return;
            }
            BOOL ok = NO;
            {
                GilRelease gil;
                auto deadline = Clock::now() + std::chrono::microseconds(150);
                while (Clock::now() < deadline) {
                    if (ev.signaledValue >= ticket) {
                        ok = YES;
                        break;
                    }
#if defined(__aarch64__)
                    asm volatile("yield" ::: "memory");
#endif
                }
                if (!ok) ok = [ev waitUntilSignaledValue:ticket timeoutMS:5000];
            }
            ensure(ok, "Metal shared event timeout");
            uncertain = false;
        } @finally {
            if (uncertain) g_quarantined.store(true);
        }
    }
    // Maintenance work runs only with the ring drained. Separate event values
    // leave the public ticket sequence independent of setup and diagnostics.
    template<class Body>
    void maintenance(Body body) {
        ensure(completed_ticket == next_ticket && !uncertain, "pending Metal work");
        prepared[0].valid = false;
        encode(0, nil, body);
        commit(0, aux_event, ++aux_ticket, nullptr);
        fence(aux_event, aux_ticket);
    }

    void open(PyObject *bindings) {
        timestamp_hz = [device queryTimestampFrequency];
        const auto &slots = program->slots;
        require(PyDict_Check(bindings) && size_t(PyDict_Size(bindings)) == slots.size(),
                "expected one binding per slot");
        leases.resize(slots.size());
        host_dirty.resize(leases.size());
        host_dirty_full.assign(leases.size(), false);
        std::vector<PyObject *> initial(slots.size(), nullptr);
        PyObject *key, *v;
        Py_ssize_t pos = 0;
        while (PyDict_Next(bindings, &pos, &key, &v)) {
            size_t i = program->slot(indexOf(key));
            require(!leases[i].buffer, "duplicate slot binding");
            const auto &s = slots[i];
            Seq binding(v);
            require(binding.count == 3, "expected a three-element slot binding");
            auto kind = stringOf(binding[0]);
            if (kind == "dlpack") {
                leases[i] = import_dlpack_slot(binding[1], binding[2], s.slot_id, s.storage, s.align, s.nbytes);
            } else if (kind == "weight_buf") {
                require(s.storage == 0, "weight_buf requires a read-only weight slot");
                require(Py_IS_TYPE(binding[1], &weight_type) && binding[2] == Py_None,
                        "expected a WeightBuffer and None");
                auto *weight = reinterpret_cast<WeightBuffer *>(binding[1]);
                require(weight->sealed, "WeightBuffer must be sealed before binding");
                require(weight->backing->nbytes == s.nbytes, "WeightBuffer size does not match slot");
                leases[i] = make_slot_lease(weight->backing->buffer, s.slot_id, s.storage, 0,
                                             s.nbytes, s.align, false);
                Py_INCREF(binding[1]);
                leases[i].py_owner = binding[1];
            } else {
                auto storage = stringOf(binding[1]);
                require(kind == "owned" && (storage == "shared" || storage == "private"), "invalid owned binding");
                if (binding[2] != Py_None) {
                    require(PyBytes_Check(binding[2]) && NSUInteger(PyBytes_GET_SIZE(binding[2])) == s.nbytes,
                            "incorrect init bytes size");
                    initial[i] = binding[2];
                }
                leases[i] = alloc_owned_slot(device, s.slot_id, s.storage, s.nbytes, s.align, storage == "shared");
            }
        }
        // Do not initialize or wipe any views before intra- & cross-episode alias rejection.
        validate_slot_intervals(leases, device, this);
        for (auto i : {program->rcb_slot, program->out_slot})
            require(leases[i].buffer.storageMode == MTLStorageModeShared && leases[i].buffer.contents,
                    "control and output must be shared");
        require(!(leases[program->rcb_slot].offset & 3), "unaligned control block");

        q4 = program->q4;
        event = [device newSharedEvent];
        aux_event = [device newSharedEvent];
        ensure(q4 && event && aux_event, "Metal queue or events unavailable");
        for (int i = 0; i < ringDepth; ++i) {
            allocators[i] = [device newCommandAllocator];
            cbs[i] = [device newCommandBuffer];
            ensure(allocators[i] && cbs[i], "command allocator or buffer unavailable");
        }
        NSError *error = nil;
        residency = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
        ensure(residency != nil, "residency set unavailable", error);
        helper_table = table();
        rcb_ring = shared(4 * controlBytes);
        verify_status_buf = shared(16);
        // One immutable pair per slot and the ring, plus a separate copy length.
        verify_len_buf = shared((slots.size() + 2) * 16);
        auto *params = static_cast<uint64_t *>(verify_len_buf.contents);
        std::set<const void *> seen_allocs;
        for (size_t i = 0; i < leases.size(); ++i) {
            if (seen_allocs.insert((__bridge const void *)leases[i].residency_alloc).second)
                [residency addAllocation:leases[i].residency_alloc];
            params[2*i] = leases[i].nbytes;
            params[2*i + 1] = leases[i].gpu_address & 7;
        }
        params[2*leases.size()] = rcb_ring.length;
        params[2*leases.size() + 1] = rcb_ring.gpuAddress & 7;
        [residency addAllocation:rcb_ring];
        [residency addAllocation:verify_status_buf];
        [residency addAllocation:verify_len_buf];
        [residency addAllocation:program->verify];
        [residency addAllocation:program->wipe];
        [residency addAllocation:program->verify_strided];
        [residency addAllocation:program->wipe_strided];
        [residency addAllocation:program->byte_copy];
        for (const auto &entry : program->kernels) [residency addAllocation:entry.second.pso];
        for (const auto &entry : program->buckets) {
            auto &bound = tapes[entry.first];
            for (const auto &seg : entry.second.segments) {
                bound.push_back({&seg, nil, {}});
                bake(bound.back());
            }
        }
        [residency commit];
        [residency requestResidency];
        resident = true;
        [q4 addResidencySet:residency];
        attached = true;
        wipe_required = true;
        if (icb_count) maintenance([&](Encoder enc) {
            for (const auto &entry : tapes)
                for (const auto &seg : entry.second)
                    if (seg.icb) [enc optimizeIndirectCommandBuffer:seg.icb
                                                        withRange:NSMakeRange(0, seg.plan->ops.size())];
        });
        for (size_t i = 0; i < leases.size(); ++i)
            if (initial[i]) transfer(i, 0, leases[i].nbytes, PyBytes_AS_STRING(initial[i]), true);
    }

    void dispatchGrid(Encoder enc, const Op &op, MTLSize grid, Table table) const {
        [enc setComputePipelineState:op.kernel.pso];
        [enc setArgumentTable:table];
        if (op.tg_mem_bytes)
            [enc setThreadgroupMemoryLength:op.tg_mem_bytes atIndex:op.tg_mem_index];
        if (!op.grid_producer.empty()) {
            [enc dispatchThreadgroupsWithIndirectBuffer:(leases[op.grid_slot].gpu_address + op.grid_offset)
                                  threadsPerThreadgroup:op.kernel.threads];
            return;
        }
        // Zero groups is an internal skip marker. Keep the epoch barrier and
        // capture timestamps, but never pass a zero-sized grid to Metal.
        if (!grid.height) return;
        if (op.dispatch_threads)
            [enc dispatchThreads:grid threadsPerThreadgroup:op.kernel.threads];
        else
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:op.kernel.threads];
    }
    void launch(Encoder enc, const BoundSegment &bound, const Overrides &grids) const {
        const auto &ops = bound.plan->ops;
        if (bound.icb) {
            barrier(enc, ops.front().before);
            [enc executeCommandsInBuffer:bound.icb withRange:NSMakeRange(0, ops.size())];
            return;
        }
        for (size_t i = 0; i < ops.size(); ++i) {
            const auto &op = ops[i];
            barrier(enc, op.before);
            if (op.kind != Kind::Launch) {
                const auto &dst = leases[op.dst];
                if (op.kind == Kind::Fill) {
                    [enc fillBuffer:dst.buffer range:NSMakeRange(dst.offset + op.dst_off, op.nbytes)
                              value:op.value];
                } else {
                    const auto &src = leases[op.src];
                    [enc copyFromBuffer:src.buffer sourceOffset:src.offset + op.src_off
                               toBuffer:dst.buffer destinationOffset:dst.offset + op.dst_off size:op.nbytes];
                }
                continue;
            }
            auto it = grids.find(op.op_id);
            auto grid = it == grids.end() ? op.grid : it->second;
            dispatchGrid(enc, op, grid, bound.tables[i]);
        }
    }

    int ticketSlot(uint64_t ticket) const {
        // Prepared slots can be submitted in any order. A slot is retired
        // before reuse, so every outstanding ticket still owns its slot.
        for (int i = 0; i < ringDepth; ++i)
            if (slot_tickets[i] == ticket) return i;
        throw std::invalid_argument("receipt already consumed");
    }
    void retire(uint64_t ticket, bool already_signaled = false) {
        // Both fence and feedback can drop the GIL. Keep the episode alive
        // through receipt publication, including the gap after the fence.
        struct RetireGuard {
            int &n;
            explicit RetireGuard(int &counter) : n(counter) { ++n; }
            ~RetireGuard() { --n; }
        } guard(retiring);
        if (ticket <= completed_ticket) return;
        if (!already_signaled) fence(event, ticket);
        while (completed_ticket < ticket) {
            int i = ticketSlot(completed_ticket + 1);
            ++completed_ticket;
            auto &r = recent[i];
            if (feedback[i]) {
                // Once feedback has been consumed, neither the ring nor the
                // pending map can retry this ticket. On error permit only close.
                profile_failed = true;
                auto f = std::move(feedback[i]);
                if (already_signaled) ensure(f->failure == nil, "Metal dispatch failed", f->failure);
                else f->wait();
                r.agx_ms = f->agx_ms;
                profile_failed = false;
            }
            if (r.profile_mode) {
                profile_failed = true;
                NSData *raw = [heaps[i] resolveCounterRange:NSMakeRange(0, 2)];
                auto *samples = static_cast<const MTL4TimestampHeapEntry *>(raw.bytes);
                double hz = timestamp_hz;
                ensure(raw.length >= 2*sizeof(*samples) && hz > 0 &&
                       samples[1].timestamp != UINT64_MAX && samples[1].timestamp >= samples[0].timestamp,
                       "invalid Metal timestamp pair");
                r.hw_ms = 1000.0 * (samples[1].timestamp - samples[0].timestamp) / hz;
                profile_failed = false;
            }
            auto it = pending.find(r.ticket);
            if (it != pending.end()) it->second = r;
        }
    }
    Receipt wait(uint64_t ticket, bool already_signaled = false) {
        require(ticket && ticket <= next_ticket, "invalid ticket_id");
        retire(ticket, already_signaled);
        auto it = pending.find(ticket);
        if (it != pending.end()) {
            auto r = it->second;
            pending.erase(it);
            return r;
        }
        return recent[ticketSlot(ticket)];
    }
    const Bucket &bucketFor(const PreparedSlot &round) const {
        auto it = program->buckets.find({round.plan_kind, round.bucket_m});
        require(it != program->buckets.end(), "unknown bucket_m or plan_kind");
        return it->second;
    }
    static void checkActiveGrid(MTLSize g, MTLSize lim, int axis, uint32_t active) {
        require(g.depth == lim.depth &&
                (axis == 0 ? g.height == lim.height && g.width >= active && g.width <= lim.width
                           : g.width == lim.width && g.height >= active && g.height <= lim.height),
                "bounded grid must cover active_M and preserve the other axes");
    }
    uint32_t bmaGroups(const Bucket &bucket) const {
        const auto &ctrl = leases[bucket.bma_slot];
        require(ctrl.buffer.storageMode == MTLStorageModeShared && ctrl.buffer.contents,
                "BMA control must be shared");
        uint32_t header[2];
        memcpy(header, static_cast<const char *>(ctrl.buffer.contents) + ctrl.offset, sizeof(header));
        require(header[0] == 1, "invalid BMA control version");
        return header[1];
    }
    void validateRCB(const PreparedSlot &round, const char *bytes) const {
        const auto &bucket = bucketFor(round);
        const auto &grids = round.grid_overrides;
        if (bucket.bma_slot >= 0) {
            // The reducer clears all inactive outputs, even on a tape with
            // no producer. Also reject a control changed after prepareRound.
            auto encoded = bucket.bma_producer.empty() ? 0 : grids.at(bucket.bma_producer).height;
            require(bmaGroups(bucket) == encoded, "BMA group count disagrees with encoded grid");
        }
        RoundControlBlock ctrl;
        memcpy(&ctrl, bytes, controlBytes);
        require(ctrl.bucket_M == uint32_t(round.bucket_m) && ctrl.active_M >= 1 && ctrl.active_M <= ctrl.bucket_M &&
                (!bucket.fixed_rows || ctrl.active_M == ctrl.bucket_M) &&
                ctrl.ring_cursor < 1024 && ctrl.ring_cursor == uint32_t(ctrl.pos & 1023u) &&
                ctrl.max_ctx > 0 && ctrl.max_ctx <= (1u << 29) && ctrl.kv_span <= ctrl.max_ctx &&
                ctrl.flash_splits <= 1024 && ctrl._rsv0 == 0 && (ctrl.flags & ~0x0fu) == 0,
                "invalid RCB control fields");
        for (const auto &[name, axis] : bucket.bounded_active_m) {
            auto lim = bucket.direct_limits.at(name);
            auto it = grids.find(name);
            checkActiveGrid(it == grids.end() ? lim : it->second, lim, axis, ctrl.active_M);
        }
        if (!bucket.flash_producers.empty()) {
            require(ctrl.flash_splits > 0, "flash producer requires positive rcb.flash_splits");
            for (const auto &[pname, x_only] : bucket.flash_producers) {
                auto lim = bucket.direct_limits.find(pname);
                require(lim != bucket.direct_limits.end() && ctrl.flash_splits <= lim->second.width,
                        "rcb.flash_splits exceeds allocated flash producer bounds");
                auto grid = grids.find(pname);
                require(grid == grids.end() ? (!x_only || lim->second.width == ctrl.flash_splits)
                                            : grid->second.width == ctrl.flash_splits,
                        "flash producer grid must match rcb.flash_splits");
                require(!x_only || grid == grids.end() ||
                        (grid->second.height == lim->second.height && grid->second.depth == lim->second.depth),
                        "flash producer grid can only resize X");
            }
        }
        for (uint32_t i = ctrl.active_M; i < 8; ++i)
            require(ctrl.tokens[i] == -1 && ctrl.anc[i] == -2, "invalid inactive RCB lane");
        for (int i = 0; i < 20; ++i)
            require(ctrl._pad[i] == 0, "nonzero RCB padding");
    }
    Overrides gridOverrides(const Bucket &bucket, PyObject *overrides) const {
        Overrides grids;
        if (overrides != Py_None) {
            require(PyDict_Check(overrides), "expected grid_overrides dictionary");
            PyObject *key, *v;
            Py_ssize_t pos = 0;
            while (PyDict_Next(overrides, &pos, &key, &v)) {
                auto name = stringOf(key);
                auto lim = bucket.direct_limits.find(name);
                require(lim != bucket.direct_limits.end(), "grid override requires a direct launch");
                auto g = dimensions(v);
                require(g.width <= lim->second.width && g.height <= lim->second.height &&
                        g.depth <= lim->second.depth, "grid override exceeds allocated launch bounds");
                if (bucket.fixed_grids.count(name))
                    require(g.width == lim->second.width && g.height == lim->second.height &&
                            g.depth == lim->second.depth, name.find("lm_head") == std::string::npos
                            ? "fixed geometry grid cannot be shortened" : "fixed lm_head panel grid cannot be shortened");
                if (auto it = bucket.bounded_active_m.find(name); it != bucket.bounded_active_m.end())
                    checkActiveGrid(g, lim->second, it->second, 1);  // active_M arrives at commit.
                if (auto it = bucket.flash_producers.find(name); it != bucket.flash_producers.end() && it->second)
                    require(g.height == lim->second.height && g.depth == lim->second.depth,
                            "flash producer grid can only resize X");
                grids.emplace(name, g);
            }
        }
        if (!bucket.bma_producer.empty()) {
            auto grid = bucket.direct_limits.at(bucket.bma_producer);
            auto groups = bmaGroups(bucket);
            require(groups <= grid.height, "BMA groups exceed stage 1 capacity");
            grid.height = groups;
            auto [it, inserted] = grids.emplace(bucket.bma_producer, grid);
            require(inserted || (it->second.width == grid.width && it->second.height == grid.height &&
                                 it->second.depth == grid.depth), "grid override disagrees with BMA control");
        }
        return grids;
    }
    void record_dirty(size_t i, NSUInteger offset, NSUInteger nbytes) {
        if (!nbytes || !leases[i].storage_class || host_dirty_full[i]) return;
        const auto cap = leases[i].nbytes;
        if (offset == 0 && nbytes >= cap) {
            host_dirty_full[i] = true;
            host_dirty[i].clear();
            return;
        }
        auto end = offset + nbytes;
        auto &v = host_dirty[i];
        v.emplace_back(offset, end);
        std::sort(v.begin(), v.end());
        size_t w = 0;
        for (const auto &iv : v) {
            if (w && iv.first <= v[w - 1].second)
                v[w - 1].second = std::max(v[w - 1].second, iv.second);
            else
                v[w++] = iv;
        }
        v.resize(w);
        if ((v.size() == 1 && v[0].first == 0 && v[0].second >= cap) || v.size() > 64) {
            host_dirty_full[i] = true;
            v.clear();
        }
    }
    void writeRCB(int ring_slot, const char *bytes, bool use_rcb_copy) {
        const auto &live = leases[program->rcb_slot];
        auto *dest = use_rcb_copy ? static_cast<char *>(rcb_ring.contents) + ring_slot * controlBytes
                                  : static_cast<char *>(live.buffer.contents) + live.offset;
        memcpy(dest, bytes, controlBytes);
        if (!use_rcb_copy) record_dirty(program->rcb_slot, 0, controlBytes);
        std::atomic_thread_fence(std::memory_order_release);
    }
    using Tape = std::vector<BoundSegment>;
    void encodeBurst(Encoder enc, const Tape &body, unsigned steps, const Tape *init,
                     const Tape *advance, const Tape *publish) const {
        require(steps >= 1 && steps <= 16 && !body.empty() && (!init || !init->empty()) &&
                (!advance || !advance->empty()) && (!publish || !publish->empty()), "invalid burst");
        auto run = [&](const Tape &tape) {
            for (const auto &seg : tape) launch(enc, seg, {});
            barrier(enc, DEVICE_RAW);
        };
        if (init) run(*init);
        for (unsigned i = 0; i < steps; ++i) {
            run(body);
            if (advance) run(*advance);
        }
        if (publish) run(*publish);
    }
    void encodeRound(int ring_slot, PreparedSlot &round, unsigned steps = 0,
                     const Tape *init = nullptr, const Tape *advance = nullptr, const Tape *publish = nullptr) {
        id<MTL4CounterHeap> heap = nil;
        if (round.profile_mode) {
            if (!heaps[ring_slot]) {
                auto desc = [MTL4CounterHeapDescriptor new];
                desc.type = MTL4CounterHeapTypeTimestamp;
                desc.count = 2;
                NSError *error = nil;
                heaps[ring_slot] = [device newCounterHeapWithDescriptor:desc error:&error];
                ensure(heaps[ring_slot] != nil, "timestamp heap unavailable", error);
            }
            heap = heaps[ring_slot];
            [heap invalidateCounterRange:NSMakeRange(0, 2)];
        }
        const auto &live = leases[program->rcb_slot];
        const auto &segments = tapes.at({round.plan_kind, round.bucket_m});
        auto start = Clock::now();
        encode(ring_slot, heap, [&](Encoder enc) {
            if (round.use_rcb_copy) {
                [enc copyFromBuffer:rcb_ring sourceOffset:ring_slot * controlBytes toBuffer:live.buffer
                  destinationOffset:live.offset size:controlBytes];
                barrier(enc, BLIT_TO_DISPATCH);
            }
            if (steps) encodeBurst(enc, segments, steps, init, advance, publish);
            else for (const auto &seg : segments) launch(enc, seg, round.grid_overrides);
        });
        round.prepare_encode_us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        for (auto allocator : allocators) round.allocator_bytes += [allocator allocatedSize];
    }
    const PreparedSlot &prepareRound(int ring_slot, int m, int profile_mode, bool use_rcb_copy,
                                     PyObject *overrides, const char *plan_kind) {
        PreparedSlot round{false, plan_kind, m, profile_mode, use_rcb_copy};
        round.grid_overrides = gridOverrides(bucketFor(round), overrides);
        retire(slot_tickets[ring_slot]);
        prepared[ring_slot].valid = false;
        encodeRound(ring_slot, round);
        round.valid = true;
        prepared[ring_slot] = std::move(round);
        return prepared[ring_slot];
    }
    Receipt submit(int m, const char *bytes, bool sync, int profile_mode, PyObject *overrides,
                   const char *plan_kind) {
        PreparedSlot round{false, plan_kind, m, profile_mode, !sync};
        round.grid_overrides = gridOverrides(bucketFor(round), overrides);
        validateRCB(round, bytes);
        int ring_slot = next_ticket % ringDepth;
        retire(sync ? next_ticket : slot_tickets[ring_slot]);
        prepared[ring_slot].valid = false;
        writeRCB(ring_slot, bytes, round.use_rcb_copy);
        encodeRound(ring_slot, round);
        return commitRound(ring_slot, round, sync);
    }
    Receipt submitBurst(int m, const char *bytes, unsigned steps, PyObject *inputs,
                        const char *kind, const char *init, const char *advance, const char *publish,
                        int profile_mode) {
        require(steps >= 1 && steps <= 16 && PyDict_Check(inputs), "invalid burst steps or inputs");
        require(program->mode == "direct_m4" && next_ticket == completed_ticket && !burst_ticket,
                "burst requires idle direct episode");
        auto tape = [&](const char *name, bool optional) -> const Tape * {
            if (optional && (!name || !*name)) return nullptr;
            require(name && *name, "missing burst body");
            auto it = tapes.find({name, m});
            require(it != tapes.end() && !it->second.empty(), "unknown burst plan");
            for (const auto &seg : it->second)
                require(!seg.icb && seg.plan && !seg.plan->ops.empty() &&
                        seg.plan->ops.front().kind == Kind::Launch, "burst requires direct compute");
            return &it->second;
        };
        tape(kind, false);
        auto start = tape(init, true), next = tape(advance, true), end = tape(publish, true);
        PreparedSlot round{false, kind, m, profile_mode, false};
        validateRCB(round, bytes);
        // Exclusive episode ownership fences the live control and publication slots.
        // No transfer(), implicit retirement or staging blit in this path.
        Py_ssize_t pos = 0;
        PyObject *key, *data;
        while (PyDict_Next(inputs, &pos, &key, &data)) {
            size_t i = program->slot(indexOf(key));
            const auto &s = leases[i];
            require(s.owned && s.storage_class && i != program->rcb_slot && i != program->out_slot &&
                    s.buffer.storageMode == MTLStorageModeShared && PyBytes_Check(data) &&
                    NSUInteger(PyBytes_GET_SIZE(data)) <= s.nbytes, "invalid burst input");
        }
        // Do not partially initialize the episode on a later invalid input.
        pos = 0;
        while (PyDict_Next(inputs, &pos, &key, &data)) {
            size_t i = program->slot(indexOf(key));
            const auto &s = leases[i];
            NSUInteger len = NSUInteger(PyBytes_GET_SIZE(data));
            memcpy(static_cast<char *>(s.buffer.contents) + s.offset, PyBytes_AS_STRING(data), len);
            record_dirty(i, 0, len);
        }
        int slot = next_ticket % ringDepth;
        prepared[slot].valid = false;
        writeRCB(slot, bytes, false);
        encodeRound(slot, round, steps, start, next, end);
        auto r = commitRound(slot, round, false, nullptr, true);
        burst_ticket = r.ticket;
        return r;
    }
    PyObject *collectBurst(uint64_t ticket, bool block) {
        require(ticket && ticket == burst_ticket && !collecting, "invalid or busy burst ticket");
        if (!block && (event.signaledValue < ticket || !feedback[ticketSlot(ticket)]->ready.load()))
            Py_RETURN_NONE;
        collecting = true;
        @try {
            return wait(ticket, !block).dict(true);
        } @finally {
            collecting = false;
            burst_ticket = 0;
        }
    }
    Receipt commitPrepared(int ring_slot, const char *bytes, bool sync) {
        auto &round = prepared[ring_slot];
        require(round.valid, "ring slot has no prepared round");
        validateRCB(round, bytes);
        round.valid = false;
        retire(round.use_rcb_copy ? slot_tickets[ring_slot] : next_ticket);
        return commitRound(ring_slot, round, sync, bytes);
    }
    Receipt commitRound(int ring_slot, const PreparedSlot &round, bool sync, const char *late_rcb = nullptr,
                        bool burst = false) {
        // submit measures encoding alone. Prepared commits measure the late
        // control write and queue submission, excluding both CPU waits.
        auto start = late_rcb ? Clock::now() : Clock::time_point{};
        if (late_rcb) writeRCB(ring_slot, late_rcb, round.use_rcb_copy);
        // A later async round reuses the same live control and scratch storage.
        if (round.use_rcb_copy && completed_ticket < next_ticket) [q4 waitForEvent:event value:next_ticket];
        feedback[ring_slot] = (burst || round.profile_mode == 1) ? std::make_shared<Feedback>() : nullptr;
        uint64_t ticket = ++next_ticket;
        slot_tickets[ring_slot] = ticket;
        auto &result = recent[ring_slot];
        result = Receipt{ticket, round.bucket_m, ring_slot, round.profile_mode,
                         round.prepare_encode_us, 0, 0, round.allocator_bytes};
        commit(ring_slot, event, ticket, feedback[ring_slot]);
        if (late_rcb) {
            result.encode_us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
            result.prepare_encode_us = round.prepare_encode_us;
        }
        if (sync) {
            retire(ticket);
        } else if (!burst) {
            // Retirement frees a ring slot. Only wait consumes its receipt.
            pending.emplace(ticket, result);
        }
        return result;
    }

    PyObject *captureWindow(int m, const char *bytes, const char *plan_kind,
                            PyObject *overrides, NSUInteger start_op, NSUInteger window_size) {
        require(window_size >= 1 && window_size <= 64, "window_size must be in [1, 64]");
        PreparedSlot round{false, plan_kind, m, 0, false};
        const auto &bucket = bucketFor(round);
        round.grid_overrides = gridOverrides(bucket, overrides);
        validateRCB(round, bytes);
        const auto &segments = tapes.at({round.plan_kind, round.bucket_m});
        NSUInteger total_ops = 0;
        for (const auto &seg : segments) {
            require(!seg.icb, "capture_window requires direct_m4 segments (no ICB)");
            total_ops += seg.plan->ops.size();
        }
        require(total_ops > 0 && start_op < total_ops, "start_op out of range");
        NSUInteger actual_window = std::min(window_size, total_ops - start_op);
        NSUInteger needed = actual_window + 3;  // [0]=CB start, [1]=CB end, [2..2+W]=Precise boundaries
        if (!window_heap || window_heap_cap < needed) {
            auto desc = [MTL4CounterHeapDescriptor new];
            desc.type = MTL4CounterHeapTypeTimestamp;
            desc.count = needed;
            NSError *error = nil;
            window_heap = [device newCounterHeapWithDescriptor:desc error:&error];
            ensure(window_heap != nil, "window timestamp heap unavailable", error);
            window_heap_cap = needed;
        }
        if (!window_allocator) {
            window_allocator = [device newCommandAllocator];
            ensure(window_allocator != nil, "window command allocator unavailable");
        }
        if (!window_cb) {
            window_cb = [device newCommandBuffer];
            ensure(window_cb != nil, "window command buffer unavailable");
        }
        for (int i = 0; i < ringDepth; ++i)
            require(!prepared[i].valid, "cannot run capture_window while a ring slot holds a prepared round");
        require(completed_ticket == next_ticket,
                "cannot run capture_window while asynchronous round tickets are pending");
        writeRCB(0, bytes, false);
        [window_heap invalidateCounterRange:NSMakeRange(0, needed)];

        struct OpMeta {
            NSUInteger index;
            const Op *op;
            MTLSize grid;
        };
        std::vector<OpMeta> captured;
        captured.reserve(actual_window);

        [window_allocator reset];
        [window_cb beginCommandBufferWithAllocator:window_allocator];
        @try {
            [window_cb writeTimestampIntoHeap:window_heap atIndex:0];
            auto enc = [window_cb computeCommandEncoder];
            ensure(enc != nil, "compute encoder unavailable");
            @try {
                NSUInteger global_idx = 0;
                for (const auto &seg : segments) {
                    const auto &ops = seg.plan->ops;
                    for (size_t i = 0; i < ops.size(); ++i, ++global_idx) {
                        const auto &op = ops[i];
                        barrier(enc, op.before);
                        bool in_win = (global_idx >= start_op && global_idx < start_op + actual_window);
                        if (global_idx == start_op) {
                            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                                      intoHeap:window_heap
                                                       atIndex:2];
                        }
                        MTLSize grid = op.grid;
                        if (op.kind != Kind::Launch) {
                            const auto &dst = leases[op.dst];
                            if (op.kind == Kind::Fill) {
                                [enc fillBuffer:dst.buffer range:NSMakeRange(dst.offset + op.dst_off, op.nbytes)
                                          value:op.value];
                            } else {
                                const auto &src = leases[op.src];
                                [enc copyFromBuffer:src.buffer sourceOffset:src.offset + op.src_off
                                           toBuffer:dst.buffer destinationOffset:dst.offset + op.dst_off size:op.nbytes];
                            }
                        } else {
                            auto it = round.grid_overrides.find(op.op_id);
                            if (it != round.grid_overrides.end()) grid = it->second;
                            dispatchGrid(enc, op, grid, seg.tables[i]);
                        }
                        if (in_win) {
                            NSUInteger offset = global_idx - start_op;
                            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                                      intoHeap:window_heap
                                                       atIndex:3 + offset];
                            captured.push_back({global_idx, &op, grid});
                        }
                    }
                }
            } @finally { [enc endEncoding]; }
            [window_cb writeTimestampIntoHeap:window_heap atIndex:1];
        } @finally { [window_cb endCommandBuffer]; }
        {
            id<MTL4CommandBuffer> __unsafe_unretained submitted = window_cb;
            uncertain = true;
            @try {
                [q4 commit:&submitted count:1];
                [q4 signalEvent:aux_event value:++aux_ticket];
                uncertain = false;
            } @finally {
                if (uncertain) g_quarantined.store(true);
            }
        }
        fence(aux_event, aux_ticket);

        NSData *raw = [window_heap resolveCounterRange:NSMakeRange(0, needed)];
        auto *samples = static_cast<const MTL4TimestampHeapEntry *>(raw.bytes);
        double hz = timestamp_hz;
        ensure(raw != nil && raw.length >= needed * sizeof(*samples) && hz > 0 &&
               samples[0].timestamp != UINT64_MAX && samples[1].timestamp != UINT64_MAX &&
               samples[1].timestamp >= samples[0].timestamp,
               "invalid Metal window CB timestamp pair");
        double cb_gpu_ms = 1000.0 * (samples[1].timestamp - samples[0].timestamp) / hz;

        PyObject *ops_list = PyList_New(Py_ssize_t(captured.size()));
        if (!ops_list) return nullptr;
        std::unique_ptr<PyObject, decltype(&Py_DecRef)> owned_ops(ops_list, Py_DecRef);
        for (size_t k = 0; k < captured.size(); ++k) {
            uint64_t t0 = samples[2 + k].timestamp;
            uint64_t t1 = samples[3 + k].timestamp;
            ensure(t0 != UINT64_MAX && t1 != UINT64_MAX && t1 >= t0 &&
                   t0 >= samples[0].timestamp && t1 <= samples[1].timestamp,
                   "invalid Metal per-op timestamp pair");
            double gpu_us = 1e6 * (t1 - t0) / hz;
            const auto &meta = captured[k];
            const char *kind_str = meta.op->kind == Kind::Launch ? "launch"
                                 : meta.op->kind == Kind::Fill ? "fill" : "copy";
            PyObject *item = Py_BuildValue(
                "{s:K,s:s,s:s,s:s,s:d,s:(K,K,K),s:(K,K,K)}",
                "index", U64(meta.index),
                "op_id", meta.op->op_id.c_str(),
                "kernel_id", meta.op->kernel_id.c_str(),
                "kind", kind_str,
                "gpu_us", gpu_us,
                "grid", U64(meta.grid.width), U64(meta.grid.height), U64(meta.grid.depth),
                "threads", U64(meta.op->kernel.threads.width),
                           U64(meta.op->kernel.threads.height),
                           U64(meta.op->kernel.threads.depth));
            if (!item) return nullptr;
            PyList_SET_ITEM(ops_list, Py_ssize_t(k), item);
        }
        return Py_BuildValue(
            "{s:d,s:d,s:K,s:K,s:K,s:N}",
            "cb_gpu_ms", cb_gpu_ms,
            "timestamp_hz", hz,
            "total_ops", U64(total_ops),
            "start_op", U64(start_op),
            "window_size", U64(actual_window),
            "ops", owned_ops.release());
    }

    void helper(Encoder enc, Pipeline pso, NSUInteger size, uint64_t a, uint64_t b, uint64_t c = 0) {
        [helper_table setAddress:a atIndex:0];
        [helper_table setAddress:b atIndex:1];
        if (c) [helper_table setAddress:c atIndex:2];
        [enc setComputePipelineState:pso];
        [enc setArgumentTable:helper_table];
        // Grid-stride kernels bound grid width even for multi-GiB views.
        auto groups = std::min<NSUInteger>(65536, (size + helperWidth - 1) / helperWidth);
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(helperWidth, 1, 1)];
    }
    void check_range(size_t i, NSUInteger offset, NSUInteger nbytes) const {
        auto size = leases[i].nbytes;
        require(nbytes && offset <= size && nbytes <= size - offset, "slot range out of bounds or empty");
    }
    void transfer(size_t i, NSUInteger offset, NSUInteger nbytes, char *bytes, bool write) {
        ensure(!burst_ticket, "outstanding burst");
        retire(next_ticket);
        const auto &s = leases[i];
        const auto start = s.offset + offset;
        if (write && s.storage_class) record_dirty(i, offset, nbytes);
        if (s.buffer.storageMode == MTLStorageModeShared) {
            auto *ptr = static_cast<char *>(s.buffer.contents) + start;
            if (write) memcpy(ptr, bytes, nbytes);
            else memcpy(bytes, ptr, nbytes);
            return;
        }
        staging = shared((nbytes + 3) & ~NSUInteger(3));
        [residency addAllocation:staging];
        [residency commit];
        @try {
            if (write) memcpy(staging.contents, bytes, nbytes);
            maintenance([&](Encoder enc) {
                Buffer src = write ? staging : s.buffer;
                Buffer dst = write ? s.buffer : staging;
                auto src_off = write ? 0 : start, dst_off = write ? start : 0;
                if ((start | nbytes) & 3) {
                    // Maintenance is fenced, so the last parameter can be reused.
                    auto idx = 2 * (leases.size() + 1);
                    static_cast<uint64_t *>(verify_len_buf.contents)[idx] = nbytes;
                    helper(enc, program->byte_copy, nbytes, src.gpuAddress + src_off,
                           dst.gpuAddress + dst_off, verify_len_buf.gpuAddress + idx * sizeof(uint64_t));
                } else {
                    [enc copyFromBuffer:src sourceOffset:src_off toBuffer:dst
                      destinationOffset:dst_off size:nbytes];
                }
            });
            if (!write) memcpy(bytes, staging.contents, nbytes);
        } @finally {
            if (!uncertain) {
                memset(staging.contents, 0, staging.length);
                [residency removeAllocation:staging];
                [residency commit];
                staging = nil;
            }
        }
    }

    // One immutable pair of ulongs per span. Rewriting a single shared length
    // between encoded dispatches would race the GPU when the buffer executes.
    uint32_t verify(size_t only, WipeReceipt *wipe) {
        if (wipe) wipe->wiped_slots.reserve(leases.size());
        auto *status = static_cast<volatile uint32_t *>(verify_status_buf.contents);
        status[0] = status[1] = 0;
        maintenance([&](Encoder enc) {
            if (wipe) {
                for (size_t i = 0; i <= leases.size(); ++i) {
                    bool ring = i == leases.size();
                    if (!ring && !leases[i].storage_class) continue;
                    Buffer buf = ring ? rcb_ring : leases[i].buffer;
                    NSUInteger offset = ring ? 0 : leases[i].offset;
                    NSUInteger nbytes = ring ? rcb_ring.length : leases[i].nbytes;
                    wipe->wiped_bytes += nbytes;
                    if (((offset | nbytes) & 3) == 0)
                        [enc fillBuffer:buf range:NSMakeRange(offset, nbytes) value:0];
                    else
                        helper(enc, program->wipe, nbytes, buf.gpuAddress + offset, verify_len_buf.gpuAddress + i*16);
                }
                [enc barrierAfterEncoderStages:MTLStageBlit | MTLStageDispatch
                           beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
            }
            for (size_t i = 0; i <= leases.size(); ++i) {
                bool ring = i == leases.size();
                if (wipe ? (!ring && !leases[i].storage_class) : i != only) continue;
                auto addr = ring ? rcb_ring.gpuAddress : leases[i].gpu_address;
                auto size = ring ? rcb_ring.length : leases[i].nbytes;
                helper(enc, program->verify, (size + 7)/8, addr,
                       verify_status_buf.gpuAddress, verify_len_buf.gpuAddress + i*16);
                if (wipe && !ring) wipe->wiped_slots.push_back(leases[i].slot_id);
            }
            // A skipped command buffer must not look like successful verification
            // merely because the host initialized the result word to zero.
            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageBlit
                         visibilityOptions:MTL4VisibilityOptionDevice];
            [enc fillBuffer:verify_status_buf range:NSMakeRange(4, 4) value:0xff];
        });
        std::atomic_thread_fence(std::memory_order_acquire);
        ensure(status[1] == UINT32_MAX, "GPU verification did not complete");
        return status[0];
    }
    WipeReceipt reset(PyObject *wipe_ranges_obj) {
        ensure(!uncertain && !burst_ticket && !retiring && !profile_failed && wipe_required,
               "episode cannot be reset");
        retire(next_ticket);
        completed_ticket = next_ticket;
        // A borrowed Python view must never observe a subsequent episode.
        // Full close remains safe because it detaches the wiped allocation.
        ensure(output_backing.use_count() <= 1, "cannot reuse an episode with live output views");
        for (auto &round : prepared) round.valid = false;

        std::vector<PyObject *> ranges(leases.size(), Py_None);
        if (wipe_ranges_obj != Py_None) {
            require(PyDict_Check(wipe_ranges_obj), "expected wipe_ranges dictionary or None");
            PyObject *key, *value;
            Py_ssize_t pos = 0;
            while (PyDict_Next(wipe_ranges_obj, &pos, &key, &value)) {
                auto i = program->slot(indexOf(key));
                require(leases[i].storage_class != 0, "cannot wipe a read-only weight");
                ranges[i] = value;
            }
        }
        struct Span {
            Buffer buf;
            NSUInteger offset, size, stride, count;
            uint64_t address() const { return buf.gpuAddress + offset; }
            NSUInteger work() const {
                return size * count / (((address() | size | stride) & 7) ? 1 : 8);
            }
        };
        WipeReceipt receipt;
        std::vector<Span> contig_spans, strided_spans;
        bool strided_overlap = false;
        for (size_t i = 0; i < leases.size(); ++i) {
            const auto &s = leases[i];
            if (!s.storage_class) continue;
            receipt.wiped_slots.push_back(s.slot_id);
            if (ranges[i] == Py_None || host_dirty_full[i]) {
                contig_spans.push_back({s.buffer, s.offset, s.nbytes, 0, 1});
                continue;
            }
            std::vector<std::pair<NSUInteger, NSUInteger>> intervals = host_dirty[i];
            std::vector<Span> slot_strided;
            Seq items(ranges[i]);
            for (Py_ssize_t j = 0; j < items.count; ++j) {
                Seq item(items[j]);
                require(item.count == 2 || item.count == 4, "expected 2 or 4 wipe span fields");
                auto offset = number(item[0]), size = number(item[1]);
                auto stride = item.count == 4 ? number(item[2]) : 0;
                auto count = item.count == 4 ? number(item[3]) : 1;
                require(offset <= s.nbytes && size <= s.nbytes - offset, "invalid or out-of-bounds wipe span");
                if (!size) {
                    require(count >= 1 || item.count == 2, "invalid zero-length wipe span");
                    continue;
                }
                require(count && (count == 1 || (stride >= size &&
                         count - 1 <= (s.nbytes - offset - size) / stride)),
                        "invalid or out-of-bounds wipe span");
                if (count == 1) intervals.emplace_back(offset, offset + size);
                else slot_strided.push_back({s.buffer, s.offset + offset, size, stride, count});
            }
            if (!intervals.empty()) {
                std::sort(intervals.begin(), intervals.end());
                NSUInteger cur_s = intervals[0].first, cur_e = intervals[0].second;
                for (size_t k = 1; k < intervals.size(); ++k) {
                    if (intervals[k].first <= cur_e) cur_e = std::max(cur_e, intervals[k].second);
                    else {
                        contig_spans.push_back({s.buffer, s.offset + cur_s, cur_e - cur_s, 0, 1});
                        cur_s = intervals[k].first;
                        cur_e = intervals[k].second;
                    }
                }
                contig_spans.push_back({s.buffer, s.offset + cur_s, cur_e - cur_s, 0, 1});
            }
            if (slot_strided.size() > 1) {
                for (size_t a = 0; a < slot_strided.size() && !strided_overlap; ++a) {
                    auto a0 = slot_strided[a].offset;
                    auto a1 = a0 + (slot_strided[a].count - 1) * slot_strided[a].stride + slot_strided[a].size;
                    for (size_t b = a + 1; b < slot_strided.size(); ++b) {
                        auto b0 = slot_strided[b].offset;
                        auto b1 = b0 + (slot_strided[b].count - 1) * slot_strided[b].stride + slot_strided[b].size;
                        if (a0 < b1 && b0 < a1) { strided_overlap = true; break; }
                    }
                }
            }
            for (const auto &sp : slot_strided) strided_spans.push_back(sp);
        }
        contig_spans.push_back({rcb_ring, 0, rcb_ring.length, 0, 1});
        std::vector<Span> spans;
        spans.reserve(contig_spans.size() + strided_spans.size());
        spans.insert(spans.end(), contig_spans.begin(), contig_spans.end());
        spans.insert(spans.end(), strided_spans.begin(), strided_spans.end());
        std::sort(receipt.wiped_slots.begin(), receipt.wiped_slots.end());

        // Only reuse descriptor storage after the preceding fence. The two
        // contiguous kernels read a pair, the strided kernels a quartet.
        constexpr NSUInteger desc_bytes = 4 * sizeof(uint64_t);
        const NSUInteger bytes = spans.size() * desc_bytes;
        if (!reset_desc_buf || reset_desc_buf.length < bytes) {
            Buffer replacement = shared(bytes);
            if (reset_desc_buf) [residency removeAllocation:reset_desc_buf];
            reset_desc_buf = replacement;
            [residency addAllocation:reset_desc_buf];
            [residency commit];
        }
        auto *desc = static_cast<uint64_t *>(reset_desc_buf.contents);
        for (const auto &s : spans) {
            const auto mod = s.address() & 7;
            desc[0] = s.size;
            desc[1] = s.count == 1 ? mod : s.stride;
            desc[2] = s.count == 1 ? 0 : s.count;
            desc[3] = s.count == 1 ? 0 : mod;
            desc += 4;
            require(s.size * s.count <= UINT64_MAX - receipt.wiped_bytes, "wipe byte count overflow");
            receipt.wiped_bytes += s.size * s.count;
        }
        auto *status = static_cast<volatile uint32_t *>(verify_status_buf.contents);
        status[0] = status[1] = 0;
        @try {
            maintenance([&](Encoder enc) {
                auto addr = reset_desc_buf.gpuAddress;
                for (size_t idx = 0; idx < contig_spans.size(); ++idx) {
                    const auto &s = spans[idx];
                    if ((s.offset | s.size) & 3)
                        helper(enc, program->wipe, s.size, s.address(), addr);
                    else
                        [enc fillBuffer:s.buf range:NSMakeRange(s.offset, s.size) value:0];
                    addr += desc_bytes;
                }
                if (!strided_spans.empty()) {
                    [enc barrierAfterEncoderStages:MTLStageBlit | MTLStageDispatch
                               beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                    for (size_t idx = contig_spans.size(); idx < spans.size(); ++idx) {
                        const auto &s = spans[idx];
                        if (strided_overlap && idx > contig_spans.size())
                            [enc barrierAfterEncoderStages:MTLStageDispatch
                                       beforeEncoderStages:MTLStageDispatch
                                         visibilityOptions:MTL4VisibilityOptionDevice];
                        helper(enc, program->wipe_strided, s.work(), s.address(), addr);
                        addr += desc_bytes;
                    }
                }
                [enc barrierAfterEncoderStages:MTLStageBlit | MTLStageDispatch
                           beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                addr = reset_desc_buf.gpuAddress;
                for (const auto &s : spans) {
                    helper(enc, s.count > 1 ? program->verify_strided : program->verify,
                           s.count > 1 ? s.work() : (s.size+7)/8, s.address(), verify_status_buf.gpuAddress, addr);
                    addr += desc_bytes;
                }
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageBlit
                             visibilityOptions:MTL4VisibilityOptionDevice];
                [enc fillBuffer:verify_status_buf range:NSMakeRange(4, 4) value:0xff];
            });
            std::atomic_thread_fence(std::memory_order_acquire);
            ensure(!uncertain && status[1] == UINT32_MAX && status[0] == 0,
                   "episode reset verification failed; device quarantined");
            receipt.status = 0;
        } @finally {
            if (uncertain || receipt.status) {
                g_quarantined.store(true);
                receipt.quarantine = true;
            }
        }
        for (auto &dirty : host_dirty) dirty.clear();
        std::fill(host_dirty_full.begin(), host_dirty_full.end(), false);
        receipt.allocation_count = residency.allocationCount;
        receipt.pooled_reuse = true;
        return receipt;
    }

    void finish(WipeReceipt &receipt) {
        @try {
            ensure(!uncertain, "Metal command completion unknown");
            if (wipe_required) {
                @try { retire(next_ticket); }
                @finally {
                    if (!uncertain) {
                        // A profile diagnostic can fail after the final fence.
                        completed_ticket = next_ticket;
                        receipt.status = verify(0, &receipt);
                        ensure(!receipt.status, "verify_zero_u64 failed; device quarantined");
                    }
                }
            }
        } @finally {
            if (!uncertain) {
                window_allocator = nil;
                window_cb = nil;
                window_heap = nil;
                window_heap_cap = 0;
                for (int i = 0; i < ringDepth; ++i) heaps[i] = nil;
                if (attached) [q4 removeResidencySet:residency];
                if (resident) [residency endResidency];
                if (reset_desc_buf) {
                    [residency removeAllocation:reset_desc_buf];
                    reset_desc_buf = nil;
                }
                [residency removeAllAllocations];
                [residency commit];
                receipt.allocation_count = residency.allocationCount;
                receipt.detached = receipt.allocation_count == 0;
                ensure(receipt.detached, "residency set still holds allocations");
            }
        }
    }
};

struct Session {
    std::unique_ptr<BoundEpisode> bound;
    std::string mode;
    uint64_t next = 0, completed = 0;
    WipeReceipt receipt;
    explicit Session(Compiled p) : bound(std::make_unique<BoundEpisode>(p)), mode(p->mode) {}
    BoundEpisode &get(bool burst = false) const {
        healthy();
        ensure(bool(bound), "episode is closed");
        ensure(burst || !bound->burst_ticket, "outstanding burst");
        ensure(!bound->uncertain, "Metal command completion unknown");
        ensure(!bound->profile_failed, "profile retirement failed; close the episode");
        return *bound;
    }
    void close() {
        auto ep = std::move(bound);
        if (!ep) return;
        next = ep->next_ticket;
        @try { ep->finish(receipt); }
        @finally {
            completed = ep->completed_ticket;
            bool retain = ep->uncertain || (ep->wipe_required && (receipt.status || !receipt.detached));
            if (retain) {
                g_quarantined.store(true);
                receipt.quarantine = true;
                // Keep the entire ownership chain and active interval reservations
                // pinned until process exit whenever completion or wipe failed.
                (void)ep.release();
            } else {
                unregister_slot_intervals(ep.get());
            }
        }
    }
};

// A memoryview can outlive close(). Retain the owned Metal allocation so
// existing views continue to reference the wiped bytes after teardown.
struct OutputView { PyObject_HEAD std::shared_ptr<ViewBacking> *backing; };
PyTypeObject output_type = bufferType();
int getbuffer(PyObject *obj, Py_buffer *view, int flags) {
    auto *b = reinterpret_cast<OutputView *>(obj)->backing->get();
    return PyBuffer_FillInfo(view, obj, b->data, b->nbytes, 1, flags);
}
void dealloc(PyObject *obj) {
    delete reinterpret_cast<OutputView *>(obj)->backing;
    Py_TYPE(obj)->tp_free(obj);
}
PyBufferProcs buffer_procs = {getbuffer, nullptr};

int weight_getbuffer(PyObject *obj, Py_buffer *view, int flags) {
    auto *w = reinterpret_cast<WeightBuffer *>(obj);
    auto *b = w->backing;
    // FillInfo rejects PyBUF_WRITABLE on a sealed buffer. Even a consumer
    // requesting a simple view can write if the returned view is writable.
    if (PyBuffer_FillInfo(view, obj, b->data, b->nbytes, w->sealed, flags) < 0) return -1;
    if (!view->readonly) ++w->writable_exports;
    return 0;
}
void weight_releasebuffer(PyObject *obj, Py_buffer *view) {
    if (!view->readonly) --reinterpret_cast<WeightBuffer *>(obj)->writable_exports;
}
void weight_dealloc(PyObject *obj) {
    delete reinterpret_cast<WeightBuffer *>(obj)->backing;
    Py_TYPE(obj)->tp_free(obj);
}
PyObject *weight_nbytes(PyObject *obj, void *) {
    return PyLong_FromSize_t(reinterpret_cast<WeightBuffer *>(obj)->backing->nbytes);
}
PyObject *weight_sealed(PyObject *obj, void *) {
    return PyBool_FromLong(reinterpret_cast<WeightBuffer *>(obj)->sealed);
}
PyObject *weight_seal(PyObject *obj, PyObject *) {
    auto *w = reinterpret_cast<WeightBuffer *>(obj);
    if (w->writable_exports) {
        PyErr_SetString(PyExc_BufferError, "cannot seal WeightBuffer with active writable exports");
        return nullptr;
    }
    w->sealed = true;
    Py_RETURN_NONE;
}
PyBufferProcs weight_procs = {weight_getbuffer, weight_releasebuffer};
PyGetSetDef weight_attrs[] = {
    {"nbytes", weight_nbytes, nullptr, nullptr, nullptr},
    {"sealed", weight_sealed, nullptr, nullptr, nullptr},
    {}
};
PyMethodDef weight_methods[] = {{"seal", weight_seal, METH_NOARGS, nullptr}, {}};

constexpr char program_name[] = "_selkie_mtl4.Program";
constexpr char session_name[] = "_selkie_mtl4.Episode";
template<class T>
T &unwrap(PyObject *capsule, const char *name) {
    require(PyCapsule_IsValid(capsule, name), "invalid Metal capsule");
    return *static_cast<T *>(PyCapsule_GetPointer(capsule, name));
}
Session &session(PyObject *v) { return unwrap<Session>(v, session_name); }
using Entry = PyObject *(*)(PyObject *, PyObject *);

// The GIL serializes access to all episode state. Metal completion blocks
// publish only native timing/error data and never enter Python.
template<class Body>
PyObject *guard(Body body) {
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
template<Entry fn>
PyObject *entry(PyObject *, PyObject *args, PyObject *kw) {
    return guard([&] { return fn(args, kw); });
}
void dispose(PyObject *capsule) {
    PyObject *type, *value, *trace;
    PyErr_Fetch(&type, &value, &trace);
    auto *result = guard([&]() -> PyObject * {
        if (PyCapsule_IsValid(capsule, program_name)) {
            delete &unwrap<Compiled>(capsule, program_name);
        } else {
            std::unique_ptr<Session> ep(&session(capsule));
            ep->close();
        }
        Py_RETURN_NONE;
    });
    if (result) Py_DECREF(result);
    else PyErr_WriteUnraisable(Py_None);
    PyErr_Restore(type, value, trace);
}

template<class... Args>
bool parse(PyObject *args, PyObject *kw, const char *fmt,
           std::initializer_list<const char *> names, Args... out) {
    const char *keys[sizeof...(Args) + 1]{};
    require(names.size() <= sizeof...(Args), "invalid argument list");
    std::copy(names.begin(), names.end(), keys);
    return PyArg_ParseTupleAndKeywords(args, kw, fmt, const_cast<char **>(keys), out...);
}
PyObject *device_info(PyObject *args, PyObject *kw) {
    if (!parse(args, kw, "", {})) return nullptr;
    auto device = MTLCreateSystemDefaultDevice();
    return Py_BuildValue("{s:s,s:K,s:O,s:O,s:K,s:O}",
        "name", device ? device.name.UTF8String : "", "registry_id", U64(device.registryID),
        "supports_metal4", [device supportsFamily:MTLGPUFamilyMetal4] ? Py_True : Py_False,
        "supports_apple10", [device supportsFamily:(MTLGPUFamily)1010] ? Py_True : Py_False,
        "max_buffer_length", U64(device.maxBufferLength), "quarantined", g_quarantined.load() ? Py_True : Py_False);
}
using OwnedPy = std::unique_ptr<PyObject, decltype(&Py_DecRef)>;
PyObject *device_counter_sets(PyObject *args, PyObject *kw) {
    if (!parse(args, kw, "", {})) return nullptr;
    auto device = MTLCreateSystemDefaultDevice();
    OwnedPy result(PyList_New(0), Py_DecRef);
    if (!result) return nullptr;
    for (id<MTLCounterSet> set in device.counterSets) {
        OwnedPy names(PyList_New(0), Py_DecRef);
        if (!names) return nullptr;
        for (id<MTLCounter> counter in set.counters) {
            OwnedPy name(PyUnicode_FromString(counter.name.UTF8String), Py_DecRef);
            if (!name || PyList_Append(names.get(), name.get()) < 0) return nullptr;
        }
        OwnedPy item(Py_BuildValue("{s:s,s:O}", "name", set.name.UTF8String,
                                   "counters", names.get()), Py_DecRef);
        if (!item || PyList_Append(result.get(), item.get()) < 0) return nullptr;
    }
    return result.release();
}
PyObject *program_pipeline_info(PyObject *args, PyObject *kw) {
    PyObject *cap;
    if (!parse(args, kw, "O", {"program_capsule"}, &cap)) return nullptr;
    const auto &program = unwrap<Compiled>(cap, program_name);
    OwnedPy result(PyDict_New(), Py_DecRef);
    if (!result) return nullptr;
    for (const auto &[key, kernel] : program->kernels) {
        auto threads = kernel.threads;
        OwnedPy info(Py_BuildValue("{s:K,s:K,s:K,s:[KKK]}",
            "static_tg_bytes", U64(kernel.pso.staticThreadgroupMemoryLength),
            "thread_execution_width", U64(kernel.pso.threadExecutionWidth),
            "max_total_threads_per_tg", U64(kernel.pso.maxTotalThreadsPerThreadgroup),
            "threads", U64(threads.width), U64(threads.height), U64(threads.depth)), Py_DecRef);
        if (!info || PyDict_SetItemString(result.get(), key.c_str(), info.get()) < 0) return nullptr;
    }
    return result.release();
}
PyObject *is_quarantined(PyObject *args, PyObject *kw) {
    if (!parse(args, kw, "", {})) return nullptr;
    return PyBool_FromLong(g_quarantined.load());
}
PyObject *newWeightBuffer(id<MTLDevice> device, NSUInteger nbytes) {
    require(nbytes && nbytes <= device.maxBufferLength, "invalid WeightBuffer size");
    auto lease = alloc_owned_slot(device, 0, 0, nbytes, 1, true);
    auto *data = static_cast<char *>(lease.buffer.contents);
    ensure(data != nullptr, "shared weight buffer unavailable");
    auto backing = std::make_unique<ViewBacking>(ViewBacking{lease.buffer, data, nbytes});
    auto *w = PyObject_New(WeightBuffer, &weight_type);
    if (!w) return nullptr;
    w->backing = backing.release();
    w->writable_exports = 0;
    w->sealed = false;
    return reinterpret_cast<PyObject *>(w);
}
PyObject *alloc_weight_buffer(PyObject *args, PyObject *kw) {
    PyObject *size;
    if (!parse(args, kw, "O", {"nbytes"}, &size)) return nullptr;
    healthy();
    return newWeightBuffer(MTLCreateSystemDefaultDevice(), number(size));
}

namespace q4 {
// Use memcpy for unaligned buffer exports and bit reinterpretation.
inline float bf16(const char *src) {
    uint16_t raw;
    memcpy(&raw, src, sizeof(raw));
    uint32_t bits = uint32_t(raw) << 16;
    float x;
    memcpy(&x, &bits, sizeof(x));
    return x;
}
inline float neighbor(float x, bool upward) {
    __fp16 h = x;
    uint16_t bits;
    memcpy(&bits, &h, sizeof(bits));
    if (!x) bits = upward ? 1 : 0x8001;
    else if (std::isfinite(x) || (x < 0) == upward)
        bits += (x > 0) == upward ? 1 : -1;
    memcpy(&h, &bits, sizeof(h));
    return h;
}
inline uint32_t code(float x, float b, float s) {
    return uint32_t(std::clamp(std::nearbyintf((x-b)/s), 0.f, 15.f));
}

// Mirror pack._recover_half_grid. Each candidate code constrains the scale
// to an interval that rounds to the input in FP32. Accept only exact replay.
void recover(const char *src, uint32_t *words, __fp16 &scale, __fp16 &bias) {
    float x[64], high = -INFINITY;
    for (int i = 0; i < 64; ++i) {
        x[i] = bf16(src + 2*i);
        high = std::max(high, x[i]);
    }
    for (float b : {float(bias), neighbor(bias, false)}) {
        for (int end = 15; end > 0; --end) {
            float step = (high-b)/end;
            if (!(step > 0 && std::isfinite(step))) continue;
            uint32_t q[64];
            double lo = 0, hi = INFINITY;
            for (int i = 0; i < 64; ++i) {
                q[i] = code(x[i], b, step);
                if (!q[i]) continue;
                float a = std::fabs(x[i]);
                double radius = (std::nextafterf(a, INFINITY)-a)*0.5;
                double delta = double(x[i])-b;
                lo = std::max(lo, (delta-radius)/q[i]);
                hi = std::min(hi, (delta+radius)/q[i]);
            }
            float mid = static_cast<__fp16>((lo+hi)*0.5);
            float found = 0;
            for (float s : {mid, neighbor(mid, false), neighbor(mid, true)}) {
                if (!(s > 0 && std::isfinite(s))) continue;
                int i = 0;
                while (i < 64 && q[i]*s+b == x[i]) ++i;
                if (i == 64) found = s;  // Last matching neighbor wins.
            }
            if (!found) continue;
            scale = found;
            bias = b;
            std::fill_n(words, 8, 0u);
            for (int i = 0; i < 64; ++i) words[i/8] |= q[i] << (4*(i%8));
            return;
        }
    }
}

enum Status { Ok, Recover, Nonfinite, Overflow };
Status encode(const char *src, uint32_t *words, __fp16 &scale, __fp16 &bias) {
    float x[64], low = INFINITY, high = -INFINITY;
    bool finite = true;
    for (int i = 0; i < 64; ++i) {
        x[i] = bf16(src + 2*i);
        finite &= std::isfinite(x[i]);
        low = std::min(low, x[i]);
        high = std::max(high, x[i]);
    }
    if (!finite) return Nonfinite;
    if (low == 0.f) {
        // Preserve the sign of a negative zero minimum in a mixed-zero group.
        for (float v : x) if (v == 0.f && std::signbit(v)) low = v;
    }
    scale = (high-low)/15.f;
    bias = low;
    if (scale == 0 && high > low) scale = 0x1p-24f;
    float s = scale, b = bias;
    if (!std::isfinite(s) || !std::isfinite(b)) return Overflow;
    if (!s) {
        std::fill_n(words, 8, 0u);
        return Ok;
    }
    for (int j = 0; j < 8; ++j) {
        uint32_t word = 0;
        for (int k = 0; k < 8; ++k) word |= code(x[8*j+k], b, s) << (4*k);
        words[j] = word;
    }
    if (s <= std::fabs(b)*0x1p-10f) {
        for (int i = 0; i < 64; ++i)
            if (((words[i/8] >> (4*(i%8))) & 15)*s+b != x[i]) return Recover;
    }
    return Ok;
}
struct Nearest {
    int saved = std::fegetround();
    Nearest() { if (saved != FE_TONEAREST) std::fesetround(FE_TONEAREST); }
    ~Nearest() { if (saved != FE_TONEAREST) std::fesetround(saved); }
};
} // namespace q4

PyObject *pack_q4_g64_bf16_weights(PyObject *args, PyObject *kw) {
    PyObject *input;
    if (!parse(args, kw, "O", {"bf16_buf"}, &input)) return nullptr;
    healthy();
    Py_buffer view{};
    if (PyObject_GetBuffer(input, &view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) != 0) return nullptr;
    struct Release { Py_buffer *v; ~Release() { PyBuffer_Release(v); } } guard{&view};
    const char *fmt = view.format;
    if (fmt && (*fmt == '@' || *fmt == '=' || *fmt == '<')) ++fmt;
    require(fmt && !strcmp(fmt, "H") && view.itemsize == 2 && view.len > 0 && view.len % 128 == 0,
            "expected a contiguous uint16 buffer of whole BF16 groups of 64");
    const size_t groups = size_t(view.len)/128;
    auto device = MTLCreateSystemDefaultDevice();
    OwnedPy result(PyTuple_New(3), Py_DecRef);
    if (!result) return nullptr;
    WeightBuffer *buffers[3];
    for (int i = 0; i < 3; ++i) {
        auto *obj = newWeightBuffer(device, groups*(i ? 2 : 32));
        if (!obj) return nullptr;
        PyTuple_SET_ITEM(result.get(), i, obj);
        buffers[i] = reinterpret_cast<WeightBuffer *>(obj);
    }
    auto *words = reinterpret_cast<uint32_t *>(buffers[0]->backing->data);
    auto *scales = reinterpret_cast<__fp16 *>(buffers[1]->backing->data);
    auto *biases = reinterpret_cast<__fp16 *>(buffers[2]->backing->data);
    auto *src = static_cast<const char *>(view.buf);
    {
        GilRelease gil;
        // Group-aligned chunks own disjoint bitmap words. No allocation,
        // Python calls or exceptions inside the dispatch block.
        std::vector<uint64_t> pending((groups+63)/64);
        auto *retry = pending.data();
        std::atomic<int> error{q4::Ok};
        auto *status = &error;
        dispatch_apply((groups+255)/256, DISPATCH_APPLY_AUTO, ^(size_t chunk) {
            q4::Nearest rounding;
            size_t stop = std::min(groups, (chunk+1)*256);
            for (size_t g = chunk*256; g < stop; ++g) {
                auto rc = q4::encode(src+128*g, words+8*g, scales[g], biases[g]);
                if (rc == q4::Recover) retry[g/64] |= uint64_t(1) << (g%64);
                else if (rc != q4::Ok) {
                    status->store(rc);
                    return;
                }
            }
        });
        require(error.load() != q4::Nonfinite, "nonfinite Q4 weights");
        require(error.load() != q4::Overflow, "Q4 parameter overflow");
        q4::Nearest rounding;
        for (size_t i = 0; i < pending.size(); ++i) {
            for (auto mask = retry[i]; mask; mask &= mask-1) {
                size_t g = 64*i + __builtin_ctzll(mask);
                q4::recover(src+128*g, words+8*g, scales[g], biases[g]);
            }
        }
    }
    for (auto *w : buffers) w->sealed = true;  // Never exported while writable.
    return result.release();
}
struct BufferExport {
    Py_buffer view{};
    ~BufferExport() { if (view.obj) PyBuffer_Release(&view); }
    bool get(PyObject *obj, int flags = PyBUF_SIMPLE) {
        return PyObject_GetBuffer(obj, &view, flags) == 0;
    }
};

PyObject *pack_rot128_col_panel_i8(PyObject *args, PyObject *kw) {
    PyObject *input, *rows, *cols;
    if (!parse(args, kw, "OOO", {"src_buf", "n_rows", "k_cols"}, &input, &rows, &cols)) return nullptr;
    healthy();
    const size_t n = number(rows), k = number(cols, 131072);
    require(n && k && k%128 == 0, "expected positive rows and whole rot128 blocks");
    BufferExport src;
    if (!src.get(input, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS)) return nullptr;
    auto &v = src.view;
    const char *fmt = v.format;
    if (fmt && (*fmt == '@' || *fmt == '=' || *fmt == '<')) ++fmt;
    const bool bf = fmt && !strcmp(fmt, "H") && v.itemsize == 2;
    require((bf || (fmt && !strcmp(fmt, "f") && v.itemsize == 4)) &&
            v.ndim == 2 && size_t(v.shape[0]) == n && size_t(v.shape[1]) == k &&
            n <= PY_SSIZE_T_MAX/(4*k) && size_t(v.len) == n*k*v.itemsize,
            "expected a contiguous [n_rows,k_cols] uint16 or float32 buffer");
    const char *data = static_cast<const char *>(v.buf);
    const size_t count = (n+63)/64;
    auto device = MTLCreateSystemDefaultDevice();
    OwnedPy result(PyTuple_New(2), Py_DecRef);
    if (!result) return nullptr;
    auto panels = reinterpret_cast<WeightBuffer *>(newWeightBuffer(device, count*k*64));
    if (!panels) return nullptr;
    PyTuple_SET_ITEM(result.get(), 0, reinterpret_cast<PyObject *>(panels));
    auto scales = reinterpret_cast<WeightBuffer *>(newWeightBuffer(device, n*4));
    if (!scales) return nullptr;
    PyTuple_SET_ITEM(result.get(), 1, reinterpret_cast<PyObject *>(scales));
    auto *out = reinterpret_cast<int8_t *>(panels->backing->data);
    auto *sx = reinterpret_cast<float *>(scales->backing->data);
    {
        GilRelease gil;
        std::atomic<bool> error{false};
        auto *failed = &error;
        dispatch_apply(count, DISPATCH_APPLY_AUTO, ^(size_t p) {
            q4::Nearest rounding;
            constexpr uint32_t masks[] = {0x81c3725bu, 0x45ab239du, 0x0379cae5u, 0x9bd10687u};
            auto *panel = out + p*k*64;
            const size_t live = std::min(size_t(64), n-p*64);
            if (live < 64) memset(panel, 0, k*64);
            // Keep a full row off the worker stack even for K=131072.
            float *x = static_cast<float *>(malloc(k*sizeof(float)));
            if (!x) { /* reported by the submitting thread */ failed->store(true); return; }
            for (size_t col = 0; col < live; ++col) {
                size_t r = 64*p + col;
                if (bf) {
                    for (size_t j = 0; j < k; ++j) x[j] = q4::bf16(data + 2*(r*k+j));
                } else memcpy(x, data + 4*r*k, k*4);
                float peak = 1.e-8f;
                for (size_t base = 0; base < k; base += 128) {
                    auto *y = x+base;
                    for (int s = 1; s < 128; s *= 2)
                        for (int i = 0; i < 128; i += 2*s)
                            for (int j = i; j < i+s; ++j) {
                                float a = y[j], b = y[j+s];
                                y[j] = a+b;
                                y[j+s] = a-b;
                            }
                    for (int j = 0; j < 128; ++j) {
                        bool neg = (masks[j%4] >> (j/4)) & 1u;
                        y[j] *= neg ? -0.08838834764831844f : 0.08838834764831844f;
                        peak = std::isfinite(y[j]) ? std::max(peak, std::fabs(y[j])) : INFINITY;
                    }
                }
                sx[r] = peak/127.f;
                float gain = 127.f/peak;
                for (size_t j = 0; j < k; ++j) {
                    float z = std::isfinite(peak) ? x[j]*gain : 0.f;
                    panel[j*64+col] = int8_t(std::clamp(std::nearbyintf(z), -127.f, 127.f));
                }
            }
            free(x);
        });
        if (error.load()) throw std::bad_alloc();
    }
    panels->sealed = scales->sealed = true;
    return result.release();
}

namespace gguf {
inline float half(const uint8_t *p) {
    __fp16 h;
    memcpy(&h, p, 2);
    return h;
}
inline uint16_t roundBF(float x) {
    uint32_t bits;
    memcpy(&bits, &x, 4);
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
inline float expand(uint16_t b) {
    return q4::bf16(reinterpret_cast<const char *>(&b));
}

struct Layout { size_t values, bytes; };
Layout layout(int type) {
    switch (type) {
        case 0: return {1,4};
        case 1: case 30: return {1,2};
        case 2: return {32,18};
        case 3: return {32,20};
        case 6: return {32,22};
        case 7: return {32,24};
        case 8: return {32,34};
        case 12: return {256,144};
        case 13: return {256,176};
        case 14: return {256,210};
        default: throw std::invalid_argument("unsupported GGML type");
    }
}

// Match weight_bundle.decode_gguf_blocks, including its FP32 operation order.
void decode(const uint8_t *p, int type, size_t count, float *x) {
    #pragma clang fp contract(off)
    if (type == 0) {
        memcpy(x, p, 4*count);
    } else if (type == 1 || type == 30) {
        for (size_t i = 0; i < count; ++i)
            x[i] = type == 1 ? half(p+2*i) : q4::bf16(reinterpret_cast<const char *>(p+2*i));
    } else if (type == 2 || type == 8) {
        for (size_t i = 0; i < count; i += 32, p += type == 2 ? 18 : 34) {
            float d = half(p);
            for (int j = 0; j < 32; ++j) {
                int q = type == 8 ? int(int8_t(p[2+j])) : ((p[2+j%16] >> (4*(j/16))) & 15)-8;
                x[i+j] = d*q;
            }
        }
    } else if (type == 3 || type == 6 || type == 7) {
        const size_t bytes = layout(type).bytes;
        for (size_t i = 0; i < count; i += 32, p += bytes) {
            const float d = half(p), m = type == 6 ? 0.f : half(p+2);
            const auto *qs = p + bytes - 16;
            const auto *qh = qs - 4;
            for (int j = 0; j < 32; ++j) {
                int q = (qs[j%16] >> (4*(j/16))) & 15;
                if (type != 3) q |= ((qh[j/8] >> (j%8)) & 1) << 4;
                x[i+j] = type == 6 ? d*(q-16) : d*q+m;
            }
        }
    } else if (type == 12 || type == 13) {
        const auto *qs = p + (type == 13 ? 48 : 16);
        for (int g = 0; g < 8; ++g) {
            int lo = p[4+g%4], hi = p[8+g%4], tail = p[12+g%4];
            int sc = g < 4 ? lo & 63 : (tail & 15) | ((lo >> 6) << 4);
            int mn = g < 4 ? hi & 63 : (tail >> 4) | ((hi >> 6) << 4);
            float d = half(p)*sc, m = half(p+2)*mn;
            for (int j = 0; j < 32; ++j) {
                int q = (qs[32*(g/2)+j] >> (4*(g%2))) & 15;
                if (type == 13) q |= ((p[16+j] >> g) & 1) << 4;
                x[g*32+j] = d*q-m;
            }
        }
    } else {
        for (int g = 0; g < 16; ++g) {
            float d = half(p+208)*int8_t(p[192+g]);
            for (int j = 0; j < 16; ++j) {
                int i = g*16+j;
                int lo = (p[64*(i/128)+i%64] >> (4*((i/64)%2))) & 15;
                int hi = (p[128+32*(i/128)+i%32] >> (2*((i/32)%4))) & 3;
                x[i] = d*((lo | (hi << 4))-32);
            }
        }
    }
}

bool affine(const float *x, uint8_t *words, uint8_t *scales, uint8_t *biases) {
    float low = x[0], high = x[0];
    for (int j = 1; j < 64; ++j) {
        low = std::min(low, x[j]);
        high = std::max(high, x[j]);
    }
    uint16_t bias = roundBF(low);
    float b = expand(bias);
    uint16_t scale = high > b ? roundBF((high-b)/15.f) : 0;
    if (high > b && !scale) scale = 0x0080;
    float s = expand(scale);
    if (!std::isfinite(b) || !std::isfinite(s)) return false;
    memcpy(biases, &bias, 2);
    memcpy(scales, &scale, 2);
    for (int j = 0; j < 8; ++j) {
        uint32_t word = 0;
        if (s) for (int i = 0; i < 8; ++i) word |= q4::code(x[j*8+i], b, s) << (4*i);
        memcpy(words+4*j, &word, 4);
    }
    return true;
}

PyObject *convert(PyObject *args, PyObject *kw, bool quant) {
    PyObject *input, *kind, *rows, *cols, *dim, *buf[3], *off[3];
    if (quant) {
        if (!parse(args, kw, "OOOOOOOOOOO", {"src_buf","ggml_type","n_rows","k_cols","rope_head_dim",
                   "words_buf","words_off","scales_buf","scales_off","biases_buf","biases_off"},
                   &input,&kind,&rows,&cols,&dim,&buf[0],&off[0],&buf[1],&off[1],&buf[2],&off[2])) return nullptr;
    } else if (!parse(args, kw, "OOOOOOO", {"src_buf","ggml_type","n_rows","k_cols","rope_head_dim",
                      "dst_buf","dst_off"}, &input,&kind,&rows,&cols,&dim,&buf[0],&off[0])) return nullptr;
    const int type = indexOf(kind);
    const Layout block = layout(type);
    const size_t n = number(rows), k = number(cols), head = number(dim);
    require(n && k && n <= PY_SSIZE_T_MAX/4/k && !(k%block.values) && (!quant || !(k%64)),
            "invalid GGUF dimensions");
    require(!head || (!(head%2) && !(n%head)), "invalid GGUF RoPE head dimension");
    const size_t stride = k/block.values*block.bytes;
    BufferExport src, dst[3];
    if (!src.get(input)) return nullptr;
    require(size_t(src.view.len) == n*stride, "incorrect GGUF source byte length");
    const auto *data = static_cast<const uint8_t *>(src.view.buf);
    uint8_t *targets[3] = {};
    const size_t sizes[] = {quant ? n*k/2 : n*k*2, n*k/32, n*k/32};
    for (int i = 0; i < (quant ? 3 : 1); ++i) {
        if (!dst[i].get(buf[i], PyBUF_WRITABLE)) return nullptr;
        size_t offset = number(off[i]), capacity = dst[i].view.len;
        require(offset <= capacity && sizes[i] <= capacity-offset, "GGUF destination too small");
        targets[i] = static_cast<uint8_t *>(dst[i].view.buf)+offset;
        uintptr_t start = uintptr_t(targets[i]), end = start+sizes[i];
        require(end <= uintptr_t(data) || start >= uintptr_t(data)+n*stride, "GGUF input overlaps output");
        for (int j = 0; j < i; ++j)
            require(end <= uintptr_t(targets[j]) || start >= uintptr_t(targets[j])+sizes[j],
                    "overlapping GGUF destinations");
    }
    auto *out = targets[0], *scales = targets[1], *biases = targets[2];
    {
        GilRelease gil;
        std::atomic<bool> error{false};
        auto *failed = &error;
        dispatch_apply(n, DISPATCH_APPLY_AUTO, ^(size_t r) {
            q4::Nearest rounding;
            size_t row = head ? r/head*head + 2*(r%(head/2)) + (r%head >= head/2) : r;
            float x[256];
            for (size_t col = 0; col < k; col += 256) {
                size_t len = std::min(size_t(256), k-col), index = r*k+col;
                decode(data+row*stride+col/block.values*block.bytes, type, len, x);
                for (size_t i = 0; i < len; ++i) {
                    if (!std::isfinite(x[i])) { failed->store(true); return; }
                    if (!quant) {
                        uint16_t bits = roundBF(x[i]);
                        if (!std::isfinite(expand(bits))) { failed->store(true); return; }
                        memcpy(out+2*(index+i), &bits, 2);
                    }
                }
                if (quant) for (size_t i = 0; i < len; i += 64) {
                    size_t group = (index+i)/64;
                    if (!affine(x+i, out+group*32, scales+group*2, biases+group*2)) {
                        failed->store(true);
                        return;
                    }
                }
            }
        });
        require(!error.load(), "nonfinite GGUF weight or parameter overflow");
    }
    Py_RETURN_NONE;
}
} // namespace gguf

PyObject *repack_gguf_to_q4_g64_into(PyObject *args, PyObject *kw) {
    return gguf::convert(args, kw, true);
}
PyObject *dequant_gguf_to_bf16_into(PyObject *args, PyObject *kw) {
    return gguf::convert(args, kw, false);
}

PyObject *seal_weight_buffer(PyObject *args, PyObject *kw) {
    PyObject *obj;
    if (!parse(args, kw, "O", {"wbuf"}, &obj)) return nullptr;
    require(Py_IS_TYPE(obj, &weight_type), "expected a WeightBuffer");
    return weight_seal(obj, nullptr);
}
PyObject *_reset_quarantine_for_test(PyObject *args, PyObject *kw) {
    if (!parse(args, kw, "", {})) return nullptr;
    g_quarantined.store(false);
    Py_RETURN_NONE;
}
PyObject *compile_program(PyObject *args, PyObject *kw) {
    PyObject *kernels, *buckets;
    const char *mode = "direct_m4";
    if (!parse(args, kw, "OO|s", {"kernels_spec", "buckets_spec", "mode"}, &kernels, &buckets, &mode))
        return nullptr;
    healthy();
    auto p = std::make_shared<Program>();
    p->compile(kernels, buckets, mode);
    auto handle = std::make_unique<Compiled>(p);
    auto *cap = PyCapsule_New(handle.get(), program_name, dispose);
    if (cap) handle.release();
    return cap;
}
PyObject *open_episode(PyObject *args, PyObject *kw) {
    PyObject *program, *bindings;
    if (!parse(args, kw, "OO", {"program_capsule", "bindings_spec"}, &program, &bindings)) return nullptr;
    healthy();
    auto ep = std::make_unique<Session>(unwrap<Compiled>(program, program_name));
    @try {
        ep->bound->open(bindings);
        auto *cap = PyCapsule_New(ep.get(), session_name, dispose);
        if (cap) ep.release();
        return cap;
    } @finally {
        if (ep) ep->close();
    }
}
int profileMode(PyObject *profile_obj) {
    if (PyBool_Check(profile_obj)) return profile_obj == Py_True ? 1 : 0;
    if (PyUnicode_Check(profile_obj)) {
        auto s = stringOf(profile_obj);
        require(s == "hw" || s == "full" || s == "off", "profile must be bool or 'off'/'hw'/'full'");
        return s == "hw" ? 2 : s == "full" ? 1 : 0;
    }
    return int(number(profile_obj, 2));
}
int ringSlot(PyObject *slot) {
    int i = indexOf(slot);
    require(i < ringDepth, "ring_slot out of range");
    return i;
}
const char *rcbBytes(PyObject *bytes) {
    require(PyBytes_Check(bytes) && PyBytes_GET_SIZE(bytes) == controlBytes, "expected 256 RCB bytes");
    return PyBytes_AS_STRING(bytes);
}
PyObject *submit(PyObject *args, PyObject *kw) {
    PyObject *cap, *bytes, *profile = Py_False, *overrides = Py_None;
    const char *plan_kind = "";
    int m, sync = 1;
    if (!parse(args, kw, "OiO|pOOs", {"episode_capsule", "bucket_m", "rcb_bytes", "sync",
               "profile", "grid_overrides", "plan_kind"}, &cap, &m, &bytes, &sync, &profile, &overrides,
               &plan_kind)) return nullptr;
    auto &ep = session(cap).get();
    return ep.submit(m, rcbBytes(bytes), sync, profileMode(profile), overrides, plan_kind).dict(sync);
}
PyObject *submit_burst(PyObject *args, PyObject *kw) {
    PyObject *cap, *bytes, *steps, *inputs, *profile = Py_False;
    const char *kind = "", *init = "", *advance = "", *publish = "";
    int m;
    if (!parse(args, kw, "OiOOO|ssssO", {"episode_capsule", "bucket_m", "rcb_bytes", "k", "inputs",
               "plan_kind", "init_kind", "advance_kind", "publish_kind", "profile"},
               &cap, &m, &bytes, &steps, &inputs, &kind, &init, &advance, &publish, &profile)) return nullptr;
    require(PyLong_CheckExact(steps), "expected integer burst steps");
    return session(cap).get().submitBurst(m, rcbBytes(bytes), number(steps, 16), inputs,
                                         kind, init, advance, publish, profileMode(profile)).dict(false);
}
template<bool block>
PyObject *collect_burst(PyObject *args, PyObject *kw) {
    PyObject *cap, *ticket;
    if (!parse(args, kw, "OO", {"episode_capsule", "ticket_id"}, &cap, &ticket)) return nullptr;
    return session(cap).get(true).collectBurst(number(ticket), block);
}
PyObject *wait_burst(PyObject *args, PyObject *kw) { return collect_burst<true>(args, kw); }
PyObject *try_collect_burst(PyObject *args, PyObject *kw) { return collect_burst<false>(args, kw); }
PyObject *capture_window(PyObject *args, PyObject *kw) {
    PyObject *cap, *bytes, *start_obj = nullptr, *win_obj = nullptr, *overrides = Py_None;
    const char *plan_kind = "";
    int m;
    if (!parse(args, kw, "OiO|$OOOs",
               {"episode_capsule", "bucket_m", "rcb_bytes", "start_op", "window_size",
                "grid_overrides", "plan_kind"},
               &cap, &m, &bytes, &start_obj, &win_obj, &overrides, &plan_kind))
        return nullptr;
    NSUInteger start_op = start_obj && start_obj != Py_None ? number(start_obj) : 0;
    NSUInteger window_size = win_obj && win_obj != Py_None ? number(win_obj) : 32;
    auto &ep = session(cap).get();
    return ep.captureWindow(m, rcbBytes(bytes), plan_kind, overrides, start_op, window_size);
}
PyObject *prepare_round(PyObject *args, PyObject *kw) {
    PyObject *cap, *slot, *m, *overrides = Py_None, *profile = Py_False;
    const char *plan_kind = "";
    int use_rcb_copy = 0;
    if (!parse(args, kw, "OOO|$OOps", {"episode_capsule", "ring_slot", "bucket_m", "grid_overrides",
               "profile", "use_rcb_copy", "plan_kind"}, &cap, &slot, &m, &overrides, &profile,
               &use_rcb_copy, &plan_kind)) return nullptr;
    int i = ringSlot(slot);
    const auto &round = session(cap).get().prepareRound(i, indexOf(m), profileMode(profile),
                                                       use_rcb_copy, overrides, plan_kind);
    return Py_BuildValue("{s:i,s:i,s:s,s:d,s:K,s:O}", "ring_slot", i, "bucket_m", round.bucket_m,
                         "plan_kind", round.plan_kind.c_str(), "prepare_encode_us", round.prepare_encode_us,
                         "allocator_bytes", U64(round.allocator_bytes),
                         "use_rcb_copy", round.use_rcb_copy ? Py_True : Py_False);
}
PyObject *commit_prepared(PyObject *args, PyObject *kw) {
    PyObject *cap, *slot, *bytes;
    int sync = 1;
    if (!parse(args, kw, "OOO|$p", {"episode_capsule", "ring_slot", "rcb_bytes", "sync"},
               &cap, &slot, &bytes, &sync)) return nullptr;
    return session(cap).get().commitPrepared(ringSlot(slot), rcbBytes(bytes), sync).dict(sync);
}
PyObject *wait_ticket(PyObject *args, PyObject *kw) {
    PyObject *cap, *ticket;
    if (!parse(args, kw, "OO", {"episode_capsule", "ticket_id"}, &cap, &ticket)) return nullptr;
    return session(cap).get().wait(number(ticket)).dict(true);
}
PyObject *episode_stats(PyObject *args, PyObject *kw) {
    PyObject *cap;
    if (!parse(args, kw, "O", {"episode_capsule"}, &cap)) return nullptr;
    auto &s = session(cap);
    auto *ep = s.bound.get();
    U64 bytes = 0, prep_cnt = 0, owned_bytes = 0;
    if (ep) {
        for (auto allocator : ep->allocators) bytes += [allocator allocatedSize];
        // Count only episode-owned MTLBuffer allocations. Borrowed buffers,
        // command allocators and overall process or system RAM are out of scope.
        for (const auto &lease : ep->leases)
            if (lease.owned) owned_bytes += [lease.buffer allocatedSize];
        for (int i = 0; i < ringDepth; ++i) if (ep->prepared[i].valid) ++prep_cnt;
    }
    return Py_BuildValue("{s:K,s:K,s:K,s:s,s:O,s:K,s:K,s:K,s:K}",
        "allocator_bytes", bytes, "residency_count", U64(ep ? ep->residency.allocationCount : 0),
        "icb_count", U64(ep ? ep->icb_count : 0), "mode", s.mode.c_str(), "closed", ep ? Py_False : Py_True,
        "completed_ticket", U64(ep ? ep->completed_ticket : s.completed),
        "next_ticket", U64(ep ? ep->next_ticket : s.next),
        "prepared_count", prep_cnt, "owned_buffer_bytes", owned_bytes);
}
PyObject *read_output(PyObject *args, PyObject *kw) {
    PyObject *cap;
    int slot = -1;
    if (!parse(args, kw, "O|i", {"episode_capsule", "slot_id"}, &cap, &slot)) return nullptr;
    auto &ep = session(cap).get();
    ensure(ep.next_ticket == ep.completed_ticket, "wait for all submitted rounds before reading output");
    auto &s = ep.leases[ep.program->out_slot];
    require(slot == -1 || slot == s.slot_id, "expected the shared output slot");
    PyObject *obj;
    if (s.owned) {
        auto *data = static_cast<char *>(s.buffer.contents) + s.offset;
        if (!ep.output_backing)
            ep.output_backing = std::make_shared<ViewBacking>(ViewBacking{s.buffer, data, s.nbytes});
        auto backing = std::make_unique<std::shared_ptr<ViewBacking>>(ep.output_backing);
        auto *v = PyObject_New(OutputView, &output_type);
        if (!v) return nullptr;
        v->backing = backing.release();
        obj = reinterpret_cast<PyObject *>(v);
    } else {
        // A DLPack producer can recycle a heap slice after close even while
        // the underlying Metal buffer is retained. Snapshot borrowed output.
        obj = PyBytes_FromStringAndSize(static_cast<char *>(s.buffer.contents) + s.offset, s.nbytes);
        if (!obj) return nullptr;
    }
    auto *view = PyMemoryView_FromObject(obj);
    Py_DECREF(obj);
    return view;
}
PyObject *read_bytes(BoundEpisode &ep, size_t i, NSUInteger offset, NSUInteger nbytes) {
    ep.check_range(i, offset, nbytes);
    auto *bytes = PyBytes_FromStringAndSize(nullptr, nbytes);
    if (!bytes) return nullptr;
    std::unique_ptr<PyObject, decltype(&Py_DecRef)> owned(bytes, Py_DecRef);
    ep.transfer(i, offset, nbytes, PyBytes_AS_STRING(bytes), false);
    return owned.release();
}
PyObject *read_slot_range(PyObject *args, PyObject *kw) {
    PyObject *cap, *slot, *offset, *size;
    if (!parse(args, kw, "OOOO", {"episode_capsule", "slot_id", "offset", "nbytes"},
               &cap, &slot, &offset, &size)) return nullptr;
    auto &ep = session(cap).get();
    return read_bytes(ep, ep.program->slot(indexOf(slot)), number(offset), number(size));
}
PyObject *write_slot_range(PyObject *args, PyObject *kw) {
    PyObject *cap, *slot, *off, *data;
    if (!parse(args, kw, "OOOO", {"episode_capsule", "slot_id", "offset", "data_bytes"},
               &cap, &slot, &off, &data)) return nullptr;
    auto &ep = session(cap).get();
    auto i = ep.program->slot(indexOf(slot));
    require(ep.leases[i].storage_class != 0, "cannot write a read-only weight");
    Py_buffer view{};
    if (PyObject_GetBuffer(data, &view, PyBUF_SIMPLE) != 0) return nullptr;
    struct Release { Py_buffer *v; ~Release() { PyBuffer_Release(v); } } guard{&view};
    auto offset = number(off);
    NSUInteger nbytes = NSUInteger(view.len);
    ep.check_range(i, offset, nbytes);
    ep.transfer(i, offset, nbytes, static_cast<char *>(view.buf), true);
    Py_RETURN_NONE;
}
PyObject *read_slot_bytes(PyObject *args, PyObject *kw) {
    PyObject *cap;
    int slot;
    if (!parse(args, kw, "Oi", {"episode_capsule", "slot_id"}, &cap, &slot)) return nullptr;
    auto &ep = session(cap).get();
    auto i = ep.program->slot(slot);
    return read_bytes(ep, i, 0, ep.leases[i].nbytes);
}
PyObject *write_slot_bytes(PyObject *args, PyObject *kw) {
    PyObject *cap, *data;
    int slot;
    if (!parse(args, kw, "OiO", {"episode_capsule", "slot_id", "data_bytes"}, &cap, &slot, &data)) return nullptr;
    auto &ep = session(cap).get();
    auto i = ep.program->slot(slot);
    require(ep.leases[i].storage_class != 0, "cannot write a read-only weight");
    require(PyBytes_Check(data) && NSUInteger(PyBytes_GET_SIZE(data)) == ep.leases[i].nbytes,
            "expected bytes matching slot size");
    ep.transfer(i, 0, ep.leases[i].nbytes, PyBytes_AS_STRING(data), true);
    Py_RETURN_NONE;
}
PyObject *_verify_slot_for_test(PyObject *args, PyObject *kw) {
    PyObject *cap;
    int slot;
    if (!parse(args, kw, "Oi", {"episode_capsule", "slot_id"}, &cap, &slot)) return nullptr;
    auto &ep = session(cap).get();
    ep.retire(ep.next_ticket);
    return PyLong_FromUnsignedLong(ep.verify(ep.program->slot(slot), nullptr));
}
PyObject *reset_episode(PyObject *args, PyObject *kw) {
    PyObject *cap, *ranges = Py_None;
    if (!parse(args, kw, "O|O", {"episode_capsule", "wipe_ranges"}, &cap, &ranges)) return nullptr;
    return session(cap).get().reset(ranges).dict();
}
PyObject *close_episode(PyObject *args, PyObject *kw) {
    PyObject *cap;
    if (!parse(args, kw, "O", {"episode_capsule"}, &cap)) return nullptr;
    auto &s = session(cap);
    ensure(!s.bound || (!s.bound->burst_ticket && !s.bound->retiring &&
                        (!s.bound->uncertain || g_quarantined.load())), "episode busy");
    s.close();
    return s.receipt.dict();
}

#define METHOD(fn) {#fn, (PyCFunction)(void(*)(void))entry<fn>, METH_VARARGS | METH_KEYWORDS, nullptr}
PyMethodDef methods[] = {
    METHOD(device_info), METHOD(is_quarantined), METHOD(_reset_quarantine_for_test),
    METHOD(device_counter_sets), METHOD(program_pipeline_info),
    METHOD(compile_program), METHOD(open_episode), METHOD(submit), METHOD(capture_window),
    METHOD(submit_burst), METHOD(wait_burst), METHOD(try_collect_burst),
    METHOD(prepare_round), METHOD(commit_prepared),
    {"wait", (PyCFunction)(void(*)(void))entry<wait_ticket>, METH_VARARGS | METH_KEYWORDS, nullptr},
    METHOD(episode_stats), METHOD(read_output), METHOD(read_slot_bytes), METHOD(write_slot_bytes),
    METHOD(read_slot_range), METHOD(write_slot_range), METHOD(alloc_weight_buffer), METHOD(seal_weight_buffer),
    METHOD(pack_q4_g64_bf16_weights),
    METHOD(pack_rot128_col_panel_i8), METHOD(repack_gguf_to_q4_g64_into),
    METHOD(dequant_gguf_to_bf16_into),
    METHOD(_verify_slot_for_test), METHOD(reset_episode), METHOD(close_episode), {nullptr, nullptr, 0, nullptr}
};
#undef METHOD
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_selkie_mtl4", nullptr, -1, methods,
                      nullptr, nullptr, nullptr, nullptr};
} // namespace

PyMODINIT_FUNC PyInit__selkie_mtl4() {
    return guard([]() -> PyObject * {
        output_type.tp_name = "_selkie_mtl4.OutputView";
        output_type.tp_basicsize = sizeof(OutputView);
        output_type.tp_flags = Py_TPFLAGS_DEFAULT;
        output_type.tp_dealloc = dealloc;
        output_type.tp_as_buffer = &buffer_procs;
        if (PyType_Ready(&output_type) < 0) return nullptr;
        weight_type.tp_name = "_selkie_mtl4.WeightBuffer";
        weight_type.tp_basicsize = sizeof(WeightBuffer);
        weight_type.tp_flags = Py_TPFLAGS_DEFAULT;
        weight_type.tp_dealloc = weight_dealloc;
        weight_type.tp_as_buffer = &weight_procs;
        weight_type.tp_getset = weight_attrs;
        weight_type.tp_methods = weight_methods;
        auto *m = PyModule_Create(&module);
        if (m && PyModule_AddType(m, &weight_type) < 0) {
            Py_DECREF(m);
            return nullptr;
        }
        return m;
    });
}
