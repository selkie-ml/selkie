// One owner, one CUDA device and one explicit DAG per episode. The caller
// serializes access and keeps external kernel modules alive through close.
#ifdef __CUDACC_RTC__
using uint64_t = unsigned long long;
#else
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <cstring>
#include <memory>
#include <new>
#include <vector>
#if CUDA_VERSION >= 12030
static_assert(CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION == 6);
static_assert(int(cudaLaunchAttributeProgrammaticStreamSerialization) ==
              int(CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION));
#endif
#if defined(SELKIE_ENABLE_CONDITIONS) && CUDA_VERSION >= 12040 && CUDART_VERSION >= 12040
#define SELKIE_HAS_CONDITIONS
#endif
#endif

#ifndef __CUDACC_RTC__
struct LoopState {
    uint32_t iter, taken, status, done, committed, emitted, pending, predicates;
    uint64_t checksum;
};
struct StepOutcome {
    uint32_t committed_delta, emitted_delta, done, status;
};
static_assert(sizeof(StepOutcome) == 16);
struct LoopConfig {
    uint32_t max_iters, requested, context_left, output_left;
    uint32_t n_ops, early_exit, seed, predicate_count, producers[32];
};
struct alignas(16) TapeOp {
    uint32_t code, target, limit, pred, phase, reserved[11];
};
static_assert(sizeof(TapeOp) == 64 && alignof(TapeOp) == 16 && offsetof(TapeOp, phase) == 16);
using FlatTape = TapeOp[64];
static_assert(sizeof(FlatTape) == 4096);

#ifndef SELKIE_CONDITIONS_ONLY
__constant__ TapeOp c_tape[64];

__device__ inline uint32_t tape_mix(uint32_t x) {
    x ^= x << 13;
    x ^= x >> 17;
    return x ^ (x << 5);
}
__device__ inline uint64_t tape_fnv(uint64_t h, uint32_t word) {
    return (h ^ uint64_t(word)) * 1099511628211ULL;
}

// One lane per state word. The only supported phase table is the built-in
// integer probe. Each bank remains immutable for the duration of a launch.
template<bool Constant>
__global__ void selkie_tape_cta(LoopState *state, const LoopConfig *config,
                                const TapeOp *__restrict__ tape) {
    if (blockIdx.x || blockIdx.y || blockIdx.z || !state) return;
    const unsigned i = threadIdx.x;
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 || !config ||
        (!Constant && !tape) || !config->n_ops || config->n_ops > 64 ||
        !config->max_iters || config->predicate_count > 32) {
        if (!i && !threadIdx.y && !threadIdx.z) state->status = 1;
        return;
    }
    __shared__ uint32_t x[256], sums[256], journal[256];
    __shared__ uint32_t pc, iter, taken, predicates, exiting, status, finished;
    const unsigned bound = config->max_iters;
    unsigned count = min(bound, config->requested);
    count = min(count, min(config->context_left, config->output_left));
    if (config->early_exit) count = min(count, bound == 4 ? 2u : bound == 16 ? 7u : 19u);
    // Both factors widened before addition/multiplication. At most 64 * 2^32.
    uint64_t fuel = uint64_t(config->n_ops) * (uint64_t(bound) + 1);
    x[i] = tape_mix((config->seed + i) * 1664525u + 1013904223u);
    journal[i] = 0;
    if (!i) {
        pc = iter = taken = predicates = exiting = status = 0;
        finished = !count;
    }
    __syncthreads();
    while (!finished && !status && fuel) {
        --fuel;
        if (pc >= config->n_ops) {
            __syncthreads();
            if (!i) status = 1;
            __syncthreads();
            break;
        }
        const TapeOp &op = Constant ? c_tape[pc] : tape[pc];
        const unsigned code = op.code;
        const bool forward = code == 3 || (code >= 7 && code <= 9);
        if (code > 15 || op.phase || op.pred > config->predicate_count ||
            (forward && (op.target <= pc || op.target >= config->n_ops)) ||
            (code == 5 && (!op.limit || op.limit > bound || op.target >= pc))) {
            __syncthreads();
            if (!i) status = 1;
            __syncthreads();
            break;
        }
        const bool pred = op.pred ? ((predicates >> (op.pred-1)) & 1u) : (x[0] & 1u);
        __syncthreads();
        switch (code) {
        case 1: case 11: case 12: { // GEMV, RUN, PROPOSE
            uint32_t w = (iter + 1) * 0x9e3779b9u + i * 0x85ebca6bu;
            uint32_t dot = x[i] * (w | 1u) + x[(i+37)&255] * (w ^ 0xc2b2ae35u);
            uint32_t v = tape_mix(dot ^ (w + 1013904223u));
            __syncthreads();
            if (code == 12) journal[i] = v; else x[i] = v;
            break;
        }
        case 2: case 13: { // NORM, VERIFY
            uint32_t v = code == 2 ? x[i] : journal[i];
            sums[i] = v * v;
            __syncthreads();
            for (unsigned stride = 128; stride; stride >>= 1) {
                if (i < stride) sums[i] += sums[i+stride];
                __syncthreads();
            }
            uint32_t e = sums[0];
            v = (v >> (1 + (e >> 29))) + tape_mix(e ^ (i * 0x27d4eb2du));
            if (code == 2) x[i] = v; else journal[i] = v;
            break;
        }
        case 4: x[i] = tape_mix(x[i] * 1664525u + 1013904223u + i); break;
        case 14: x[i] = journal[i]; break;
        case 15: journal[i] = 0; break;
        case 10: __syncthreads(); break;
        }
        __syncthreads();
        if (!i) {
            for (unsigned j = 0; j < config->predicate_count; ++j)
                if (config->producers[j] == pc)
                    predicates = (predicates & ~(1u << j)) | ((x[0]&1u) << j);
            unsigned next = pc + 1;
            switch (code) {
            case 0: break;
            case 3: if (!pred) next = op.target; break;
            case 4: if (taken == UINT32_MAX) status = 2; else ++taken; break;
            case 5:
                if (iter == UINT32_MAX) status = 2;
                else if (++iter < min(count, op.limit) && !exiting) next = op.target;
                break;
            case 6: finished = 1; break;
            case 7: next = op.target; break;
            case 8: if (pred) next = op.target; break;
            case 9: if (pred) { exiting = 1; next = op.target; } break;
            }
            pc = next;
        }
        __syncthreads();
    }
    if (!i) {
        uint64_t h = 14695981039346656037ULL;
        #pragma unroll 1
        for (unsigned j = 0; j < 256; ++j) h = tape_fnv(h, x[j]);
        *state = {iter, taken, status ? status : (finished ? 0u : 3u), 1, 0, 0, 0,
                  predicates, tape_fnv(tape_fnv(h, iter), taken)};
    }
}
template __global__ void selkie_tape_cta<true>(LoopState *, const LoopConfig *, const TapeOp *);
template __global__ void selkie_tape_cta<false>(LoopState *, const LoopConfig *, const TapeOp *);
#endif
#endif

#ifdef SELKIE_CONDITIONS_ONLY
#if CUDART_VERSION >= 12040
#include <cuda_device_runtime_api.h>
// The config is copied into graph node parameters, never borrowed from the host.
extern "C" __global__ void selkie_loop_control(cudaGraphConditionalHandle handle,
        const unsigned *seed, LoopState *state, LoopConfig config, uint32_t reset,
        unsigned *journal, size_t journal_words, LoopState *result) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const uint64_t pos = uint64_t(seed[0]) | (uint64_t(seed[1]) << 32);
        const uint32_t available = pos < seed[14] ? uint32_t(seed[14] - pos) : 0;
        const uint32_t context = config.context_left < available ? config.context_left : available;
        if (reset) {
            *state = {};
            for (size_t j = 0; j < journal_words; ++j) journal[j] = 0;
            if (journal_words < 4 || !seed[6] || seed[6] > seed[7] || seed[7] > 8)
                state->status = 1;
        } else if (!state->status && !state->done) {
            const StepOutcome step{journal[0], journal[1], journal[2], journal[3]};
            journal[0] = journal[1] = journal[2] = journal[3] = 0;
            // Validate the entire transaction before publishing either counter.
            if (step.status) {
                state->status = step.status;
            } else if (state->iter >= config.max_iters || state->iter >= config.requested ||
                       state->committed >= context || state->emitted >= config.output_left ||
                       step.committed_delta > context - state->committed ||
                       step.emitted_delta > config.output_left - state->emitted) {
                state->status = 2;
            } else if (step.done > 1 || (!step.done && !step.committed_delta && !step.emitted_delta)) {
                state->status = 3;
            } else {
                ++state->iter;
                state->committed += step.committed_delta;
                state->emitted += step.emitted_delta;
                state->done = step.done;
            }
        }
        bool again = !state->done && !state->status && state->iter < config.requested &&
            state->iter < config.max_iters && state->committed < context &&
            state->emitted < config.output_left;
        state->done = !again;
        *result = *state;
        cudaGraphSetConditional(handle, again ? 1u : 0u);
    }
}
// The compact classifier publishes a nonempty flag. The iteration word
// stays private to the preheader and latch, including on zero-trip replays.
extern "C" __global__ void selkie_graph_condition(cudaGraphConditionalHandle handle,
                                                 const unsigned *rcb, unsigned *counter,
                                                 unsigned first_row, unsigned max_iters,
                                                 unsigned reset, const unsigned *nonempty) {
    // Three uint64 fields precede active_m and bucket_m in ops_cuh.py.
    const unsigned active_m = rcb[6], bucket_m = rcb[7];
    const unsigned remaining = active_m > first_row ? active_m - first_row : 0;
    const unsigned trip = nonempty ? unsigned(*nonempty != 0) :
                          (remaining < max_iters ? remaining : max_iters);
    const unsigned iteration = reset ? 0u : *counter + 1u;
    *counter = iteration;
    cudaGraphSetConditional(handle, active_m <= bucket_m && bucket_m <= 8 &&
                            first_row + max_iters <= bucket_m && iteration < trip);
}
#else
#error Conditional graph kernels require CUDA 12.4 or newer
#endif
#else

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 12
#ifdef __CUDACC_RTC__
// NVRTC compiles the two device kernels without the host runtime headers.
static inline __device__ void cudaGridDependencySynchronize() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}
static inline __device__ void cudaTriggerProgrammaticLaunchCompletion() {
    asm volatile("griddepcontrol.launch_dependents;");
}
#else
#include <cuda_device_runtime_api.h>
#endif
#endif

constexpr size_t kRcbBytes = 256;
static_assert(sizeof(unsigned) == 4);

__global__ void selkie_verify_zero_u64_kernel(const unsigned char *data, size_t bytes,
                                              unsigned *status) {
    const size_t lane = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const auto *words = reinterpret_cast<const uint64_t *>(data);
    uint64_t bits = 0;
    for (size_t i = lane; i < bytes / 8; i += stride) bits |= words[i];
    if (lane < bytes % 8) bits |= data[(bytes / 8) * 8 + lane];
    if (bits) atomicOr(status, unsigned(bits) | unsigned(bits >> 32));
}

// Each sibling writes a private word, even for overlapping or byte-sized
// logical destinations. Eager verification reads the original staging row
// independently of the graph's copy into the live control block.
__global__ void selkie_graph_noop_touch_kernel(unsigned *word, const unsigned char *rcb,
                                               unsigned dst, bool pdl, bool trigger,
                                               unsigned *mismatches) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 12
    if (pdl) cudaGridDependencySynchronize();
    if (trigger) cudaTriggerProgrammaticLaunchCompletion();
#endif
    if (blockIdx.x || blockIdx.y || blockIdx.z || threadIdx.x || threadIdx.y || threadIdx.z) return;
    unsigned value = dst + 1;
    for (unsigned i = 0; i < kRcbBytes; ++i) value = (value * 33u) ^ rcb[i];
    if (!value) value = 1u;
    if (!mismatches) *word = value;
    else if (*word != value) atomicAdd(mismatches, 1u);
}

#ifndef __CUDACC_RTC__
constexpr size_t kRingBytes = 4 * kRcbBytes;
#define CHECK(call) do { cudaError_t err = (call); if (err != cudaSuccess) return err; } while (0)

struct Span {
    unsigned char *ptr = nullptr;
    size_t bytes = 0;

    bool contains(size_t off, size_t n) const {
        return n && off <= bytes && n <= bytes - off;
    }
    cudaError_t allocate(size_t n, cudaStream_t stream) {
        CHECK(cudaMalloc(&ptr, n));
        bytes = n;
        return cudaMemsetAsync(ptr, 0, n, stream);
    }
};

struct Node {
    cudaGraphNode_t handle = nullptr;
    bool kernel = false;
    bool pdl = false;
    bool demo = false;
    unsigned dst = 0;
    dim3 grid, block;
    unsigned shared = 0;
    bool trigger = false;
    // Incoming edges of a conditional must precede its counter reset.
    cudaGraphNode_t preheader = nullptr;
};

struct Session {
    int arch_sm = 0;
    bool pdl_overlap = false;
    unsigned count = 0;
    std::vector<Span> owned;
    Span &ring() { return owned[count]; }
    Span &demo() { return owned[size_t(count) + 1]; }
    unsigned *status = nullptr;
    std::vector<Node> nodes;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
#ifdef SELKIE_HAS_CONDITIONS
    CUmodule conditions = nullptr;
    CUfunction condition = nullptr;
#endif
    cudaGraphNode_t staging_copy = nullptr;
    unsigned char *live_rcb = nullptr;
    cudaStream_t stream_main = nullptr, stream_aux = nullptr;
    cudaEvent_t ready = nullptr, start = nullptr, stop = nullptr;
    unsigned char *host_ring = nullptr;
    size_t pending = 0;
    bool enqueue_failed = false;
    size_t staging_offset = 0, last_offset = 0, demo_count = 0;
    unsigned recaptures = 0, exec_updates = 0;
    bool launched = false, closed = false;

    bool valid(unsigned slot, size_t off, size_t n) const {
        return slot < count && owned[slot].contains(off, n);
    }
    template<class Add>
    cudaError_t append(Node node, Add add) {
        if (exec) return cudaErrorInvalidValue;
        try { nodes.push_back(node); }
        catch (...) { return cudaErrorMemoryAllocation; }
        cudaError_t error = add(&nodes.back().handle);
        if (error != cudaSuccess) nodes.pop_back();
        return error;
    }
    int selkie_graph_close_episode(unsigned &result, size_t &leaked) noexcept;
    ~Session() {
        unsigned result;
        size_t leaked;
        if (!closed) selkie_graph_close_episode(result, leaked);
    }
};

int Session::selkie_graph_close_episode(unsigned &result, size_t &leaked) noexcept {
    closed = true;
    // No payload can have been allocated before the status word.
    result = status ? ~0u : 0u;
    leaked = 0;
    cudaError_t first = cudaSuccess;
    auto record = [&](cudaError_t error) {
        if (first == cudaSuccess) first = error;
    };
    if (stream_aux) record(cudaStreamSynchronize(stream_aux));
    if (stream_main) record(cudaStreamSynchronize(stream_main));
    if (host_ring) {
        volatile unsigned char *p = host_ring;
        for (size_t i = 0; i < kRingBytes; ++i) p[i] = 0;
        cudaError_t error = cudaFreeHost(host_ring);
        host_ring = nullptr;
        if (error != cudaSuccess) leaked += kRingBytes;
        record(error);
    }
    // The status word is allocated before any payload. Keep scrubbing even
    // after a failed drain, verification or other cleanup operation.
    if (status) {
        record(cudaMemsetAsync(status, 0, sizeof(unsigned), stream_main));
        for (auto &span : owned) {
            if (!span.ptr || !span.bytes) continue;
            record(cudaMemsetAsync(span.ptr, 0, span.bytes, stream_main));
        }
        for (auto &span : owned) {
            if (!span.ptr || !span.bytes) continue;
            const size_t blocks = 1 + (span.bytes - 1) / (256 * sizeof(uint64_t));
            void *args[] = {&span.ptr, &span.bytes, &status};
            record(cudaLaunchKernel(reinterpret_cast<void *>(selkie_verify_zero_u64_kernel),
                                    dim3(blocks > 4096 ? 4096 : blocks), dim3(256),
                                    args, 0, stream_main));
        }
        record(cudaMemcpyAsync(&result, status, sizeof(result), cudaMemcpyDeviceToHost, stream_main));
        record(cudaStreamSynchronize(stream_main));
        if (result != 0) {
            record(cudaErrorUnknown);
            record(cudaMemsetAsync(status, 0, sizeof(unsigned), stream_main));
            record(cudaStreamSynchronize(stream_main));
        }
    }
    if (exec) record(cudaGraphExecDestroy(exec));
    if (graph) record(cudaGraphDestroy(graph));
#ifdef SELKIE_HAS_CONDITIONS
    if (conditions) record(static_cast<cudaError_t>(cuModuleUnload(conditions)));
#endif
    if (ready) record(cudaEventDestroy(ready));
    if (start) record(cudaEventDestroy(start));
    if (stop) record(cudaEventDestroy(stop));
    if (stream_aux) record(cudaStreamDestroy(stream_aux));
    if (stream_main) record(cudaStreamDestroy(stream_main));
    auto release = [&](void *ptr, size_t bytes) {
        if (!ptr) return;
        cudaError_t error = cudaFree(ptr);
        if (error != cudaSuccess) leaked += bytes;
        record(error);
    };
    for (auto &span : owned) release(span.ptr, span.bytes);
    release(status, sizeof(unsigned));
    return first;
}

namespace {
cudaMemcpy3DParms copy_params(void *dst, void *src, size_t n) {
    cudaMemcpy3DParms p{};
    p.srcPtr = make_cudaPitchedPtr(src, n, n, 1);
    p.dstPtr = make_cudaPitchedPtr(dst, n, n, 1);
    p.extent = make_cudaExtent(n, 1, 1);
    p.kind = cudaMemcpyDeviceToDevice;
    return p;
}

cudaKernelNodeParams kernel_params(const Node &node, void *fn, void **args) {
    cudaKernelNodeParams params{};
    params.func = fn;
    params.gridDim = node.grid;
    params.blockDim = node.block;
    params.sharedMemBytes = node.shared;
    params.kernelParams = args;
    return params;
}

cudaError_t bind_demo(Session *s, Node node, unsigned *word) {
    unsigned *check = nullptr;
    void *args[] = {&word, &s->live_rcb, &node.dst, &node.pdl, &node.trigger, &check};
    auto p = kernel_params(node, reinterpret_cast<void *>(selkie_graph_noop_touch_kernel), args);
    if (node.handle) return cudaGraphKernelNodeSetParams(node.handle, &p);
    return s->append(node, [&](cudaGraphNode_t *out) {
        return cudaGraphAddKernelNode(out, s->graph, nullptr, 0, &p);
    });
}
}  // namespace

#ifdef _WIN32
// GetProcAddress only sees exports from this DLL, not its cudart dependency.
extern "C" int selkie_graph_device(int *device) {
    return cudaGetDevice(device);
}
extern "C" int selkie_graph_function(void **function, const void *symbol) {
    if (!function) return cudaErrorInvalidValue;
    cudaFunction_t fn = nullptr;
    CHECK(cudaGetFuncBySymbol(&fn, symbol));
    *function = fn;
    return cudaSuccess;
}
#endif

extern "C" int selkie_graph_session_create(void **out, int arch_sm, int pdl_overlap,
                                           unsigned count, const size_t *sizes) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (!count || !sizes) return cudaErrorInvalidValue;
    if (arch_sm != 75 && arch_sm != 80 && arch_sm != 89 && arch_sm != 90 && arch_sm != 100 && arch_sm != 103)
        return cudaErrorInvalidValue;
    if (pdl_overlap != 0 && arch_sm < 90) return cudaErrorNotSupported;
    if (pdl_overlap) {
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 12 && CUDART_VERSION >= 12030
        int device, major;
        CHECK(cudaGetDevice(&device));
        CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        if (major < 9) return cudaErrorNotSupported;
#else
        return cudaErrorNotSupported;
#endif
    }
    std::unique_ptr<Session> s(new (std::nothrow) Session);
    if (!s) return cudaErrorMemoryAllocation;
    s->arch_sm = arch_sm;
    s->pdl_overlap = pdl_overlap;
    s->count = count;
    try { s->owned.resize(size_t(count) + 2); }
    catch (...) { return cudaErrorMemoryAllocation; }
    auto initialize = [&]() -> cudaError_t {
        CHECK(cudaStreamCreateWithFlags(&s->stream_main, cudaStreamNonBlocking));
        CHECK(cudaStreamCreateWithFlags(&s->stream_aux, cudaStreamNonBlocking));
        CHECK(cudaEventCreateWithFlags(&s->ready, cudaEventDisableTiming));
        CHECK(cudaEventCreate(&s->start));
        CHECK(cudaEventCreate(&s->stop));
        CHECK(cudaGraphCreate(&s->graph, 0));
        CHECK(cudaMalloc(&s->status, sizeof(unsigned)));
        for (unsigned i = 0; i < count; ++i) {
            if (!sizes[i]) return cudaErrorInvalidValue;
            CHECK(s->owned[i].allocate(sizes[i], s->stream_main));
        }
        CHECK(s->ring().allocate(kRingBytes, s->stream_main));
        CHECK(cudaMallocHost(&s->host_ring, kRingBytes));
        return cudaStreamSynchronize(s->stream_main);
    };
    cudaError_t error = initialize();
    if (error != cudaSuccess) {
        unsigned wipe_result;
        size_t leaked;
        int teardown = s->selkie_graph_close_episode(wipe_result, leaked);
        if (wipe_result != 0 || leaked != 0 || teardown != cudaSuccess)
            return cudaErrorIllegalState;
        return error;
    }
    *out = s.release();
    return cudaSuccess;
}

extern "C" int selkie_graph_slot_pointer(Session *s, unsigned slot, size_t off, void **out) {
    if (!s || !out || !s->valid(slot, off, 1)) return cudaErrorInvalidValue;
    *out = s->owned[slot].ptr + off;
    return cudaSuccess;
}

extern "C" int selkie_graph_transfer(Session *s, unsigned slot, void *host, size_t n, int upload) {
    if (!s || !host || s->pending || !s->valid(slot, 0, n)) return cudaErrorInvalidValue;
    void *ptr = s->owned[slot].ptr;
    CHECK(cudaMemcpyAsync(upload ? ptr : host, upload ? host : ptr, n,
                          upload ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost, s->stream_main));
    return cudaStreamSynchronize(s->stream_main);
}

extern "C" int selkie_graph_add_memset(Session *s, unsigned dst, size_t off, size_t n, unsigned value) {
    if (!s || !s->valid(dst, off, n) || value > 255) return cudaErrorInvalidValue;
    cudaMemsetParams p{};
    p.dst = s->owned[dst].ptr + off;
    p.elementSize = 1;
    p.value = value;
    p.width = n;
    p.height = 1;
    return s->append({}, [&](cudaGraphNode_t *out) {
        return cudaGraphAddMemsetNode(out, s->graph, nullptr, 0, &p);
    });
}

extern "C" int selkie_graph_add_memcpy(Session *s, unsigned dst, size_t dst_off,
                                       int src, size_t src_off, size_t n) {
    if (!s || !s->valid(dst, dst_off, n)) return cudaErrorInvalidValue;
    if (src == -1) {
        if (s->staging_copy || dst_off || n != kRcbBytes || src_off % kRcbBytes ||
            !s->ring().contains(src_off, n)) return cudaErrorInvalidValue;
    } else if (src < 0 || !s->valid(src, src_off, n) ||
               (unsigned(src) == dst && dst_off < src_off + n && src_off < dst_off + n)) {
        return cudaErrorInvalidValue;
    }
    auto *target = s->owned[dst].ptr + dst_off;
    auto *source = (src == -1 ? s->ring() : s->owned[src]).ptr + src_off;
    auto p = copy_params(target, source, n);
    CHECK(s->append({}, [&](cudaGraphNode_t *out) {
        return cudaGraphAddMemcpyNode(out, s->graph, nullptr, 0, &p);
    }));
    if (src == -1) {
        s->staging_copy = s->nodes.back().handle;
        s->live_rcb = target;
        s->staging_offset = src_off;
    }
    return cudaSuccess;
}

extern "C" int selkie_graph_add_kernel(Session *s, unsigned dst, unsigned rcb,
                                      unsigned gx, unsigned gy, unsigned gz,
                                      unsigned tx, unsigned ty, unsigned tz,
                                      unsigned shared, int pdl_overlap) {
    if (!s || dst >= s->count || !s->valid(rcb, 0, kRcbBytes) ||
        s->owned[rcb].ptr != s->live_rcb) return cudaErrorInvalidValue;
    if (pdl_overlap && !s->pdl_overlap) return cudaErrorNotSupported;
    Node node{nullptr, true, bool(pdl_overlap), true, dst, {gx, gy, gz}, {tx, ty, tz}, shared};
    // Bind private words once the final number of demo nodes is known.
    CHECK(bind_demo(s, node, nullptr));
    ++s->demo_count;
    return cudaSuccess;
}

extern "C" int selkie_graph_add_bound_kernel(Session *s, void *fn, void **args,
                                            unsigned gx, unsigned gy, unsigned gz,
                                            unsigned tx, unsigned ty, unsigned tz,
                                            unsigned shared, int pdl_overlap) {
    if (!s || !fn) return cudaErrorInvalidValue;
    if (pdl_overlap && !s->pdl_overlap) return cudaErrorNotSupported;
    Node node{nullptr, true, bool(pdl_overlap), false, 0, {gx, gy, gz}, {tx, ty, tz}, shared};
    auto p = kernel_params(node, fn, args);
    return s->append(node, [&](cudaGraphNode_t *out) {
        return cudaGraphAddKernelNode(out, s->graph, nullptr, 0, &p);
    });
}

extern "C" int selkie_graph_check_resources(Session *s, void *fn,
                                            unsigned static_bytes, unsigned dynamic_bytes) {
    if (!s || s->exec || !fn) return cudaErrorInvalidValue;
    int device, major, minor, limit;
    CHECK(cudaGetDevice(&device));
    CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    if (10 * major + minor != s->arch_sm) return cudaErrorInvalidDevice;
    CHECK(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    cudaFuncAttributes attrs{};
    CHECK(cudaFuncGetAttributes(&attrs, fn));
    if (attrs.sharedSizeBytes != static_bytes || limit < 0 ||
        uint64_t(static_bytes) + dynamic_bytes > unsigned(limit)) return cudaErrorInvalidValue;
    if (int(dynamic_bytes) > attrs.maxDynamicSharedSizeBytes) {
        CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(dynamic_bytes)));
        CHECK(cudaFuncGetAttributes(&attrs, fn));
        if (int(dynamic_bytes) > attrs.maxDynamicSharedSizeBytes) return cudaErrorInvalidValue;
    }
    return cudaSuccess;
}

extern "C" int selkie_graph_load_conditions(Session *s, const void *image) {
#ifdef SELKIE_HAS_CONDITIONS
    if (!s || !image || s->exec || s->conditions || s->pdl_overlap) return cudaErrorInvalidValue;
    CUresult error = cuModuleLoadData(&s->conditions, image);
    if (error != CUDA_SUCCESS) return error;
    return cuModuleGetFunction(&s->condition, s->conditions, "selkie_graph_condition");
#else
    return cudaErrorNotSupported;
#endif
}

struct LoopDesc {
    uint32_t control_slot, journal_slot, result_slot, max_iters, requested, context_left, output_left;
};
struct BoundKernel {
    void *fn;
    void **args;
    uint32_t gx, gy, gz, tx, ty, tz, shared;
};
#ifdef SELKIE_HAS_CONDITIONS
static bool conditional_arch(const Session *s) {
    return s->arch_sm == 89 || s->arch_sm == 90 || s->arch_sm == 100 || s->arch_sm == 103;
}
#endif

extern "C" int selkie_graph_add_loop(Session *s, const void *desc_ptr,
                                     const void *body_ptr, unsigned body_count) {
#ifdef SELKIE_HAS_CONDITIONS
    const auto *desc = static_cast<const LoopDesc *>(desc_ptr);
    const auto *body = static_cast<const BoundKernel *>(body_ptr);
    if (!s || !desc || !body || !body_count || !desc->max_iters || s->exec || s->pdl_overlap ||
        !s->live_rcb || !s->conditions || !conditional_arch(s)) return cudaErrorInvalidValue;
    auto c = desc->control_slot, j = desc->journal_slot, r = desc->result_slot;
    if (c == j || c == r || j == r || !s->valid(c, 0, sizeof(LoopState)) ||
        !s->valid(r, 0, sizeof(LoopState)) || !s->valid(j, 0, sizeof(StepOutcome)) ||
        s->owned[j].bytes % 4 || s->owned[c].ptr == s->live_rcb ||
        s->owned[j].ptr == s->live_rcb || s->owned[r].ptr == s->live_rcb)
        return cudaErrorInvalidValue;
    for (uint32_t i = 0; i < body_count; ++i) {
        const auto &b = body[i];
        if (!b.fn || !b.gx || !b.gy || !b.gz || !b.tx || !b.ty || !b.tz)
            return cudaErrorInvalidValue;
    }
    std::vector<CUgraphNode> launches;
    try { launches.resize(body_count); } catch (...) { return cudaErrorMemoryAllocation; }
    CUcontext ctx = nullptr;
    CUfunction fn = nullptr;
    CUresult err = cuCtxGetCurrent(&ctx);
    if (err != CUDA_SUCCESS) return err;
    err = cuModuleGetFunction(&fn, s->conditions, "selkie_loop_control");
    if (err != CUDA_SUCCESS) return err;
    CUgraphConditionalHandle handle;
    err = cuGraphConditionalHandleCreate(&handle, s->graph, ctx, 0, CU_GRAPH_COND_ASSIGN_DEFAULT);
    if (err != CUDA_SUCCESS) return err;
    LoopConfig config{};
    config.max_iters = desc->max_iters;
    config.requested = desc->requested;
    config.context_left = desc->context_left;
    config.output_left = desc->output_left;
    unsigned reset = 1;
    size_t words = s->owned[j].bytes / 4;
    void *args[] = {&handle, &s->live_rcb, &s->owned[c].ptr, &config, &reset,
                    &s->owned[j].ptr, &words, &s->owned[r].ptr};
    CUDA_KERNEL_NODE_PARAMS control{};
    control.func = fn;
    control.gridDimX = control.gridDimY = control.gridDimZ = 1;
    control.blockDimX = control.blockDimY = control.blockDimZ = 1;
    control.kernelParams = args;
    Node node{};
    err = cuGraphAddKernelNode(&node.preheader, s->graph, nullptr, 0, &control);
    if (err != CUDA_SUCCESS) return err;
    return s->append(node, [&](cudaGraphNode_t *out) -> cudaError_t {
        CUgraphNodeParams p{};
        p.type = CU_GRAPH_NODE_TYPE_CONDITIONAL;
        p.conditional.ctx = ctx;
        p.conditional.handle = handle;
        p.conditional.type = CU_GRAPH_COND_TYPE_WHILE;
        p.conditional.size = 1;
        err = cuGraphAddNode_v2(out, s->graph, &node.preheader, nullptr, 1, &p);
        if (err != CUDA_SUCCESS) return static_cast<cudaError_t>(err);
        CUgraph graph = p.conditional.phGraph_out[0];
        for (uint32_t i = 0; i < body_count; ++i) {
            const auto &b = body[i];
            Node kernel{nullptr, true, false, false, 0, {b.gx,b.gy,b.gz}, {b.tx,b.ty,b.tz}, b.shared};
            auto params = kernel_params(kernel, b.fn, b.args);
            CHECK(cudaGraphAddKernelNode(&launches[i], graph, i ? &launches[i-1] : nullptr,
                                         i ? 1 : 0, &params));
        }
        reset = 0;
        CUgraphNode latch;
        return static_cast<cudaError_t>(cuGraphAddKernelNode(&latch, graph, launches.data(),
                                                              launches.size(), &control));
    });
#else
    return cudaErrorNotSupported;
#endif
}

static int add_conditional(Session *s, void *fn, void **args,
                           unsigned gx, unsigned gy, unsigned gz,
                           unsigned tx, unsigned ty, unsigned tz,
                           unsigned shared, int pdl_overlap,
                           unsigned is_while, unsigned first_row,
                           unsigned max_iters, unsigned counter_slot,
                           const unsigned *nonempty) {
#ifdef SELKIE_HAS_CONDITIONS
    if (!s || !conditional_arch(s) ||
        !fn || s->exec || !s->live_rcb || !s->condition || pdl_overlap ||
        is_while > 1 || first_row >= 8 || !max_iters || max_iters > 8 - first_row ||
        (!is_while && max_iters != 1) || !s->valid(counter_slot, 0, sizeof(unsigned)) ||
        s->owned[counter_slot].ptr == s->live_rcb) return cudaErrorInvalidValue;
    CUcontext ctx = nullptr;
    CUresult error = cuCtxGetCurrent(&ctx);
    if (error != CUDA_SUCCESS) return error;
    CUgraphConditionalHandle handle;
    error = cuGraphConditionalHandleCreate(&handle, s->graph, ctx, 0, CU_GRAPH_COND_ASSIGN_DEFAULT);
    if (error != CUDA_SUCCESS) return error;

    // Driver functions come from the session's in-memory module. The certified
    // body is a runtime host symbol and must use the runtime kernel API.
    auto *counter = reinterpret_cast<unsigned *>(s->owned[counter_slot].ptr);
    unsigned reset = 1;
    void *control_args[] = {&handle, &s->live_rcb, &counter, &first_row, &max_iters, &reset, &nonempty};
    CUDA_KERNEL_NODE_PARAMS control{};
    control.func = s->condition;
    control.gridDimX = control.gridDimY = control.gridDimZ = 1;
    control.blockDimX = control.blockDimY = control.blockDimZ = 1;
    control.kernelParams = control_args;
    Node node{};
    error = cuGraphAddKernelNode(&node.preheader, s->graph, nullptr, 0, &control);
    if (error != CUDA_SUCCESS) return error;
    return s->append(node, [&](cudaGraphNode_t *out) -> cudaError_t {
        CUgraphNodeParams p{};
        p.type = CU_GRAPH_NODE_TYPE_CONDITIONAL;
        p.conditional.ctx = ctx;
        p.conditional.handle = handle;
        p.conditional.type = is_while ? CU_GRAPH_COND_TYPE_WHILE : CU_GRAPH_COND_TYPE_IF;
        p.conditional.size = 1;
        error = cuGraphAddNode_v2(out, s->graph, &node.preheader, nullptr, 1, &p);
        if (error != CUDA_SUCCESS) return static_cast<cudaError_t>(error);
        CUgraph body = p.conditional.phGraph_out[0];
        CUgraphNode launch, latch;
        Node kernel{nullptr, true, false, false, 0, {gx, gy, gz}, {tx, ty, tz}, shared};
        auto params = kernel_params(kernel, fn, args);
        CHECK(cudaGraphAddKernelNode(&launch, body, nullptr, 0, &params));
        reset = 0;
        return static_cast<cudaError_t>(cuGraphAddKernelNode(&latch, body, &launch, 1, &control));
    });
#else
    return cudaErrorNotSupported;
#endif
}

extern "C" int selkie_graph_add_conditional(Session *s, void *fn, void **args,
                                           unsigned gx, unsigned gy, unsigned gz,
                                           unsigned tx, unsigned ty, unsigned tz,
                                           unsigned shared, int pdl_overlap,
                                           unsigned is_while, unsigned first_row,
                                           unsigned max_iters, unsigned counter_slot) {
    return add_conditional(s, fn, args, gx, gy, gz, tx, ty, tz, shared, pdl_overlap,
                           is_while, first_row, max_iters, counter_slot, nullptr);
}

extern "C" int selkie_graph_add_device_if(Session *s, void *fn, void **args,
                                         unsigned gx, unsigned gy, unsigned gz,
                                         unsigned tx, unsigned ty, unsigned tz,
                                         unsigned shared, int pdl_overlap, unsigned counter_slot,
                                         unsigned table_slot, size_t flag_offset) {
    if (!s || table_slot == counter_slot || flag_offset % sizeof(unsigned) ||
        !s->valid(table_slot, flag_offset, sizeof(unsigned)) ||
        s->owned[table_slot].ptr == s->live_rcb) return cudaErrorInvalidValue;
    auto *flag = reinterpret_cast<const unsigned *>(s->owned[table_slot].ptr + flag_offset);
    return add_conditional(s, fn, args, gx, gy, gz, tx, ty, tz, shared, pdl_overlap,
                           0, 0, 1, counter_slot, flag);
}

extern "C" int selkie_graph_add_dep(Session *s, unsigned from, unsigned to, int pdl) {
    if (!s || s->exec || from >= s->nodes.size() || to >= s->nodes.size() || from == to)
        return cudaErrorInvalidValue;
    auto &a = s->nodes[from], &b = s->nodes[to];
    if (pdl && (!s->pdl_overlap || !a.kernel || !b.pdl)) return cudaErrorNotSupported;
    auto target = b.preheader ? b.preheader : b.handle;
#if CUDART_VERSION >= 12030
    // Explicit graphs express programmatic serialization using edge data.
    cudaGraphEdgeData edge{};
    if (pdl) {
        edge.type = cudaGraphDependencyTypeProgrammatic;
        edge.from_port = cudaGraphKernelNodePortProgrammatic;
    }
#if CUDART_VERSION >= 13000
    CHECK(cudaGraphAddDependencies(s->graph, &a.handle, &target, &edge, 1));
#else
    CHECK(cudaGraphAddDependencies_v2(s->graph, &a.handle, &target, &edge, 1));
#endif
    // The upstream demo may have ordinary incoming edges. It still needs
    // to issue the trigger for its programmatic successors.
    if (pdl) a.trigger = true;
    return cudaSuccess;
#else
    return cudaGraphAddDependencies(s->graph, &a.handle, &target, 1);
#endif
}

extern "C" int selkie_graph_instantiate(Session *s) {
    if (!s || s->exec || !s->staging_copy || s->demo().ptr) return cudaErrorInvalidValue;
    if (s->demo_count) {
        CHECK(s->demo().allocate(s->demo_count * sizeof(unsigned), s->stream_main));
        auto *word = reinterpret_cast<unsigned *>(s->demo().ptr);
        for (const auto &node : s->nodes) {
            if (node.demo) CHECK(bind_demo(s, node, word++));
        }
    }
#if CUDART_VERSION >= 12000
    return cudaGraphInstantiate(&s->exec, s->graph, 0);
#else
    return cudaGraphInstantiate(&s->exec, s->graph, nullptr, nullptr, 0);
#endif
}

extern "C" int selkie_graph_exec_update(Session *s, size_t staging_offset) {
    if (!s || !s->exec || staging_offset % kRcbBytes ||
        !s->ring().contains(staging_offset, kRcbBytes)) return cudaErrorInvalidValue;
    if (s->pending) return cudaErrorInvalidValue;
    if (staging_offset == s->staging_offset) return cudaSuccess;
    auto p = copy_params(s->live_rcb, s->ring().ptr + staging_offset, kRcbBytes);
#ifdef SELKIE_HAS_CONDITIONS
    if (s->conditions) {
        // Rotate only the staging source. Preserve the original graph's
        // conditional handles and body graphs throughout this episode.
        CHECK(cudaGraphExecMemcpyNodeSetParams(s->exec, s->staging_copy, &p));
        s->staging_offset = staging_offset;
        ++s->exec_updates;
        return cudaSuccess;
    }
#endif
    CHECK(cudaGraphMemcpyNodeSetParams(s->staging_copy, &p));
#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo info{};
    CHECK(cudaGraphExecUpdate(s->exec, s->graph, &info));
    auto result = info.result;
#else
    cudaGraphNode_t failed = nullptr;
    cudaGraphExecUpdateResult result{};
    CHECK(cudaGraphExecUpdate(s->exec, s->graph, &failed, &result));
#endif
    if (result != cudaGraphExecUpdateSuccess) return cudaErrorGraphExecUpdateFailure;
    s->staging_offset = staging_offset;
    ++s->exec_updates;
    return cudaSuccess;
}

extern "C" int selkie_graph_launch(Session *s, const void *host_rcb, float *gpu_us) {
    if (!s || !s->exec || !host_rcb || !gpu_us || s->pending) return cudaErrorInvalidValue;
    s->launched = false;
    CHECK(cudaMemcpyAsync(s->ring().ptr + s->staging_offset, host_rcb, kRcbBytes,
                          cudaMemcpyHostToDevice, s->stream_aux));
    // Even an event/launch error must fence the borrowed host pointer.
    auto submit = [&]() -> cudaError_t {
        CHECK(cudaEventRecord(s->ready, s->stream_aux));
        CHECK(cudaStreamWaitEvent(s->stream_main, s->ready, 0));
        if (s->demo_count) CHECK(cudaMemsetAsync(s->demo().ptr, 0, s->demo().bytes, s->stream_main));
        CHECK(cudaEventRecord(s->start, s->stream_main));
        CHECK(cudaGraphLaunch(s->exec, s->stream_main));
        CHECK(cudaEventRecord(s->stop, s->stream_main));
        return cudaEventSynchronize(s->stop);
    };
    cudaError_t error = submit();
    if (error != cudaSuccess) {
        cudaStreamSynchronize(s->stream_aux);
        cudaStreamSynchronize(s->stream_main);
        return error;
    }
    float ms;
    CHECK(cudaEventElapsedTime(&ms, s->start, s->stop));
    *gpu_us = ms * 1000.0f;
    s->last_offset = s->staging_offset;
    s->launched = true;
    return cudaSuccess;
}

extern "C" int selkie_graph_enqueue(Session *s, const void *host_rcb) {
    if (!s || !s->exec || !host_rcb || s->enqueue_failed ||
        s->pending >= kRingBytes / kRcbBytes) return cudaErrorInvalidValue;
    // Never lend a Python byte buffer to an asynchronous copy. Reserve its
    // pinned snapshot until wait, even if submission fails partway through.
    unsigned char *snapshot = s->host_ring + s->pending * kRcbBytes;
    std::memcpy(snapshot, host_rcb, kRcbBytes);
    s->launched = false;
    s->enqueue_failed = true;
    // A subsequent upload to this device row must follow the graph's D2D read.
    if (s->pending++)
        CHECK(cudaStreamWaitEvent(s->stream_aux, s->stop, 0));
    CHECK(cudaMemcpyAsync(s->ring().ptr + s->staging_offset, snapshot, kRcbBytes,
                          cudaMemcpyHostToDevice, s->stream_aux));
    CHECK(cudaEventRecord(s->ready, s->stream_aux));
    CHECK(cudaStreamWaitEvent(s->stream_main, s->ready, 0));
    if (s->demo_count) CHECK(cudaMemsetAsync(s->demo().ptr, 0, s->demo().bytes, s->stream_main));
    CHECK(cudaEventRecord(s->start, s->stream_main));
    CHECK(cudaGraphLaunch(s->exec, s->stream_main));
    CHECK(cudaEventRecord(s->stop, s->stream_main));
    s->last_offset = s->staging_offset;
    s->enqueue_failed = false;
    return cudaSuccess;
}

extern "C" int selkie_graph_wait(Session *s, float *gpu_us) {
    if (!s || !s->pending || s->enqueue_failed) return cudaErrorInvalidValue;
    CHECK(cudaEventSynchronize(s->stop));
    if (gpu_us) {
        float ms;
        CHECK(cudaEventElapsedTime(&ms, s->start, s->stop));
        *gpu_us = ms * 1000.0f;
    }
    s->pending = 0;
    s->launched = true;
    return cudaSuccess;
}

extern "C" int selkie_graph_check_eager(Session *s, int *mismatches) {
    if (!s || !mismatches || !s->launched || !s->demo_count) return cudaErrorInvalidValue;
    CHECK(cudaMemsetAsync(s->status, 0, sizeof(unsigned), s->stream_main));
    auto *word = reinterpret_cast<unsigned *>(s->demo().ptr);
    auto *rcb = s->ring().ptr + s->last_offset;
    for (auto &node : s->nodes) {
        if (!node.demo) continue;
        void *args[] = {&word, &rcb, &node.dst, &node.pdl, &node.trigger, &s->status};
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 12 && CUDART_VERSION >= 12030
        if (s->arch_sm >= 90 && s->pdl_overlap && node.pdl) {
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr.val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t config{};
            config.gridDim = node.grid;
            config.blockDim = node.block;
            config.dynamicSmemBytes = node.shared;
            config.stream = s->stream_main;
            config.attrs = &attr;
            config.numAttrs = 1;
            CHECK(cudaLaunchKernelExC(&config, reinterpret_cast<void *>(selkie_graph_noop_touch_kernel), args));
        } else
#endif
        {
            CHECK(cudaLaunchKernel(reinterpret_cast<void *>(selkie_graph_noop_touch_kernel),
                                   node.grid, node.block, args, node.shared, s->stream_main));
        }
        ++word;
    }
    CHECK(cudaMemcpyAsync(mismatches, s->status, sizeof(unsigned), cudaMemcpyDeviceToHost, s->stream_main));
    return cudaStreamSynchronize(s->stream_main);
}

extern "C" int selkie_graph_stats(Session *s, unsigned *recaptures, unsigned *exec_updates) {
    if (!s || !recaptures || !exec_updates) return cudaErrorInvalidValue;
    *recaptures = s->recaptures;
    *exec_updates = s->exec_updates;
    return cudaSuccess;
}

extern "C" int selkie_graph_wipe_and_destroy(Session *s, unsigned *status, size_t *leaked) {
    std::unique_ptr<Session> owner(s);
    if (!s || !status || !leaked) return cudaErrorInvalidValue;
    return s->selkie_graph_close_episode(*status, *leaked);
}
#endif  // !__CUDACC_RTC__
#endif  // !SELKIE_CONDITIONS_ONLY
