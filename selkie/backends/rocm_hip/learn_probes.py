"""Wave64 event probes and unprivileged AMDHSA resource measurements."""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re

from ...runtime.learn_contracts import KernelAttrsV1


ROCM_LEARN_PROBES_SOURCE = r"""
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstring>
#include <algorithm>

// Compile the dispatch registry in a private image. Resolve the actual specializations
// without ever launching the workload or allocating model buffers during a query.
#ifdef SELKIE_QUERY_WORKLOAD
static thread_local const void *selected_kernel;
static thread_local int selected_threads;
static thread_local size_t selected_smem;
static thread_local int selected_index;
static thread_local int selected_count;
static void select_kernel(const void *kernel, dim3 block, size_t smem) {
    if (selected_count++ != selected_index) return;
    selected_kernel = kernel;
    selected_threads = block.x * block.y * block.z;
    selected_smem = smem;
}
#undef hipLaunchKernelGGL
#define hipLaunchKernelGGL(kernel, grid, block, smem, ...) \
    select_kernel(reinterpret_cast<const void *>(kernel), dim3(block), smem)
#include "gfx942_kernels.hip"
#undef hipLaunchKernelGGL
#endif

#define CHECK_HIP(expr) do { hipError_t rc = (expr); if (rc != hipSuccess) return int(rc); } while (0)

extern "C" {
using Word = unsigned long long;

__global__ void selkie_hip_chain_noop(const Word *in_slot, Word *out_slot, Word tag) {
    if (blockIdx.x == 0 && threadIdx.x == 0) *out_slot = *in_slot + tag;
}

__device__ __forceinline__ Word fold_vec(uint4 v) {
    return (Word(v.x) | (Word(v.y) << 32)) + v.z + v.w;
}

__device__ __forceinline__ uint4 nt_load_u4(const uint4 *p) {
#if defined(__HIP_DEVICE_COMPILE__)
    using Words = unsigned int __attribute__((ext_vector_type(4)));
    Words v = __builtin_nontemporal_load(reinterpret_cast<const Words *>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return *p;
#endif
}

__device__ __forceinline__ void nt_store_u4(uint4 *p, uint4 val) {
#if defined(__HIP_DEVICE_COMPILE__)
    using Words = unsigned int __attribute__((ext_vector_type(4)));
    Words v = {val.x, val.y, val.z, val.w};
    __builtin_nontemporal_store(v, reinterpret_cast<Words *>(p));
#else
    *p = val;
#endif
}

// Keep four independent non-temporal HBM transactions in flight, bypassing
// MALL write-allocate/writeback knees across 32-96 MiB rotating sweeps.
__device__ __forceinline__ void stream_read(const uint4 *src, Word *sink, Word n) {
    Word i = Word(blockIdx.x) * Word(blockDim.x) + Word(threadIdx.x);
    Word stride = Word(gridDim.x) * Word(blockDim.x);
    Word acc = 0;
    for (; i + 3 * stride < n; i += 4 * stride) {
        uint4 a = nt_load_u4(src + i), b = nt_load_u4(src + i + stride);
        uint4 c = nt_load_u4(src + i + 2 * stride), d = nt_load_u4(src + i + 3 * stride);
        acc ^= fold_vec(a) ^ fold_vec(b) ^ fold_vec(c) ^ fold_vec(d);
    }
    for (; i < n; i += stride) acc ^= fold_vec(nt_load_u4(src + i));
    for (int delta = 32; delta; delta >>= 1)
        acc ^= __shfl_down(acc, delta, 64);
    if (!(threadIdx.x & 63)) sink[(Word(blockIdx.x) * Word(blockDim.x) + Word(threadIdx.x)) / 64] = acc;
}

__device__ __forceinline__ void stream_write(uint4 *dst, unsigned seed, Word n) {
    Word i = Word(blockIdx.x) * Word(blockDim.x) + Word(threadIdx.x);
    Word stride = Word(gridDim.x) * Word(blockDim.x);
    unsigned s = seed ^ unsigned(i);
    uint4 value = make_uint4(s, s + 1, s + 2, s + 3);
    for (; i + 3 * stride < n; i += 4 * stride) {
        nt_store_u4(dst + i, value);
        nt_store_u4(dst + i + stride, value);
        nt_store_u4(dst + i + 2 * stride, value);
        nt_store_u4(dst + i + 3 * stride, value);
    }
    for (; i < n; i += stride) nt_store_u4(dst + i, value);
}

__device__ __forceinline__ void stream_copy(const uint4 *src, uint4 *dst, Word n) {
    Word i = Word(blockIdx.x) * Word(blockDim.x) + Word(threadIdx.x);
    Word stride = Word(gridDim.x) * Word(blockDim.x);
    for (; i + 3 * stride < n; i += 4 * stride) {
        uint4 a = nt_load_u4(src + i), b = nt_load_u4(src + i + stride);
        uint4 c = nt_load_u4(src + i + 2 * stride), d = nt_load_u4(src + i + 3 * stride);
        nt_store_u4(dst + i, a);
        nt_store_u4(dst + i + stride, b);
        nt_store_u4(dst + i + 2 * stride, c);
        nt_store_u4(dst + i + 3 * stride, d);
    }
    for (; i < n; i += stride) nt_store_u4(dst + i, nt_load_u4(src + i));
}

__global__ void selkie_hip_stream_read(const uint4 *src, Word *sink, Word n_vec4) {
    stream_read(src, sink, n_vec4);
}
__global__ void selkie_hip_stream_write(uint4 *dst, unsigned seed, Word n_vec4) {
    stream_write(dst, seed, n_vec4);
}
__global__ void selkie_hip_stream_copy(const uint4 *src, uint4 *dst, Word n_vec4) {
    stream_copy(src, dst, n_vec4);
}
__global__ void selkie_hip_stream_mixed(const uint4 *src, uint4 *dst, Word *sink,
                                                    Word nr, Word nw, unsigned seed) {
    Word common = nr < nw ? nr : nw;
    Word i = Word(blockIdx.x) * Word(blockDim.x) + Word(threadIdx.x);
    Word stride = Word(gridDim.x) * Word(blockDim.x);
    if (nr == 2 * common && nw == common) {
        Word acc = 0;
        for (; i + 3 * stride < common; i += 4 * stride) {
            uint4 a = nt_load_u4(src + i), b = nt_load_u4(src + i + stride);
            uint4 c = nt_load_u4(src + i + 2 * stride), d = nt_load_u4(src + i + 3 * stride);
            uint4 ra = nt_load_u4(src + common + i), rb = nt_load_u4(src + common + i + stride);
            uint4 rc = nt_load_u4(src + common + i + 2 * stride), rd = nt_load_u4(src + common + i + 3 * stride);
            nt_store_u4(dst + i, a);
            nt_store_u4(dst + i + stride, b);
            nt_store_u4(dst + i + 2 * stride, c);
            nt_store_u4(dst + i + 3 * stride, d);
            acc ^= fold_vec(ra) ^ fold_vec(rb) ^ fold_vec(rc) ^ fold_vec(rd);
        }
        for (; i < common; i += stride) {
            nt_store_u4(dst + i, nt_load_u4(src + i));
            acc ^= fold_vec(nt_load_u4(src + common + i));
        }
        for (int delta = 32; delta; delta >>= 1)
            acc ^= __shfl_down(acc, delta, 64);
        if (!(threadIdx.x & 63)) sink[(Word(blockIdx.x) * Word(blockDim.x) + Word(threadIdx.x)) / 64] = acc;
        return;
    }
    if (nw == 2 * common && nr == common) {
        unsigned s = seed ^ unsigned(i);
        uint4 value = make_uint4(s, s + 1, s + 2, s + 3);
        for (; i + 3 * stride < common; i += 4 * stride) {
            uint4 a = nt_load_u4(src + i), b = nt_load_u4(src + i + stride);
            uint4 c = nt_load_u4(src + i + 2 * stride), d = nt_load_u4(src + i + 3 * stride);
            nt_store_u4(dst + i, a);
            nt_store_u4(dst + i + stride, b);
            nt_store_u4(dst + i + 2 * stride, c);
            nt_store_u4(dst + i + 3 * stride, d);
            nt_store_u4(dst + common + i, value);
            nt_store_u4(dst + common + i + stride, value);
            nt_store_u4(dst + common + i + 2 * stride, value);
            nt_store_u4(dst + common + i + 3 * stride, value);
        }
        for (; i < common; i += stride) {
            nt_store_u4(dst + i, nt_load_u4(src + i));
            nt_store_u4(dst + common + i, value);
        }
        return;
    }
    stream_copy(src, dst, common);
    if (nr > common) stream_read(src + common, sink, nr - common);
    if (nw > common) stream_write(dst + common, seed, nw - common);
}

__global__ void selkie_hip_init_pattern(uint4 *dst, Word n_vec4, unsigned seed) {
    Word stride = Word(gridDim.x) * Word(blockDim.x);
    for (Word i = Word(blockIdx.x) * Word(blockDim.x) + Word(threadIdx.x); i < n_vec4; i += stride) {
        unsigned v = seed ^ unsigned(i * 2654435761u);
        dst[i] = make_uint4(v, v ^ 0x9e3779b9u, v + 0x85ebca6bu, v ^ 0xc2b2ae35u);
    }
}
}

struct SelkieHipAttrsV1 {
    uint64_t local_bytes;
    uint64_t static_smem_bytes;
    int32_t regs;
    int32_t max_threads_per_block;
    int32_t occupancy_blocks_per_sm;
    uint32_t valid_mask;
    int32_t actual_block_threads;
    uint64_t dynamic_smem_bytes;
};

enum { VALID_LOCAL=1, VALID_SMEM=2, VALID_REGS=4, VALID_MAX_THREADS=8, VALID_OCC=16 };

extern "C" int selkie_hip_kernel_attrs(const char* op, int variant, const int* dims,
        int block_threads, size_t dynamic_smem_bytes, SelkieHipAttrsV1* out) {
    if (!out || !op || !dims || unsigned(variant) > 2) return -1;
    *out = {};
    const void *fn = nullptr;
#define PROBE(name) if (!std::strcmp(op, #name)) fn = reinterpret_cast<const void *>(name)
    PROBE(selkie_hip_chain_noop);
    PROBE(selkie_hip_stream_read);
    PROBE(selkie_hip_stream_write);
    PROBE(selkie_hip_stream_copy);
    PROBE(selkie_hip_stream_mixed);
    PROBE(selkie_hip_init_pattern);
#undef PROBE
#ifdef SELKIE_QUERY_WORKLOAD
    if (!fn) {
        // Aligned operands match Prepared. Mode 2 uses interleaved scale/offset panels.
        alignas(64) char storage[16][64]{};
        void *p[16];
        for (int i=0; i<16; ++i) p[i] = storage[i];
        float floats[8] = {1.f};
        const int q4[16] = {64,4096,4096,2,1};
        if (!std::strcmp(op, "q4_bf16_m64")) {
            if (variant != 2) return -1;
            op = "q4_g64_mfma_gemm";
            dims = q4;
        }
        if (dims[3] == 2 && !std::strncmp(op, "q4_g64_", 7)) p[3] = nullptr;
        const unsigned null_ptr_mask = unsigned(dims[14]);
        for (int i = 0; i < 16; ++i)
            if (null_ptr_mask & (1u << i)) p[i] = nullptr;
        selected_kernel = nullptr;
        selected_count = 0;
        // The bridge reserves the last word of the 16-int launch ABI for a dispatch index.
        selected_index = dims[15];
        int status = launch(op, nullptr, p, dims, floats, variant);
        if (status) return status;
        fn = selected_kernel;
        block_threads = selected_threads;
        dynamic_smem_bytes = selected_smem;
    }
#endif
    if (!fn) return -2;
    if (block_threads < 1) return -1;
    out->actual_block_threads = block_threads;
    out->dynamic_smem_bytes = dynamic_smem_bytes;
    hipFuncAttributes a{};
    if (hipFuncGetAttributes(&a, fn) == hipSuccess) {
        out->local_bytes = a.localSizeBytes;
        out->static_smem_bytes = a.sharedSizeBytes;
        out->valid_mask |= VALID_LOCAL | VALID_SMEM;
        if (a.numRegs > 0) { out->regs = a.numRegs; out->valid_mask |= VALID_REGS; }
        if (a.maxThreadsPerBlock > 0) {
            out->max_threads_per_block = a.maxThreadsPerBlock;
            out->valid_mask |= VALID_MAX_THREADS;
        }
    }
    int blocks = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, block_threads, dynamic_smem_bytes)
            == hipSuccess) {
        out->occupancy_blocks_per_sm = blocks;
        out->valid_mask |= VALID_OCC;
    }
    return out->valid_mask ? 0 : -3;
}

// Own only timing/capture objects. Python retains every allocation until verified wipe.
struct HipWindow {
    hipStream_t stream{}, worker[4]{};
    hipEvent_t start{}, stop{}, fork{}, join[4]{}, inner_start{}, inner_stop{};
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    bool capturing = false;
    explicit HipWindow(hipStream_t s) : stream(s) {}
    int close() {
        int status = 0;
        auto check = [&](hipError_t rc) {
            if (rc != hipSuccess && !status) status = int(rc);
        };
        if (capturing) check(hipStreamEndCapture(stream, &graph));
        check(hipStreamSynchronize(stream));
        if (exec) check(hipGraphExecDestroy(exec));
        if (graph) check(hipGraphDestroy(graph));
        for (auto e : {start,stop,fork,inner_start,inner_stop}) if (e) check(hipEventDestroy(e));
        for (auto e : join) if (e) check(hipEventDestroy(e));
        for (auto w : worker) if (w) check(hipStreamDestroy(w));
        return status;
    }

    int capture(Word *in, Word *out, int k, bool serial) {
        if (!serial) {
            CHECK_HIP(hipEventCreateWithFlags(&fork, hipEventDisableTiming));
            for (int i=0; i<4; ++i) {
                CHECK_HIP(hipStreamCreateWithFlags(&worker[i], hipStreamNonBlocking));
                CHECK_HIP(hipEventCreateWithFlags(&join[i], hipEventDisableTiming));
            }
        }
        CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        capturing = true;
        if (!serial) {
            CHECK_HIP(hipEventRecord(fork, stream));
            for (auto w : worker) CHECK_HIP(hipStreamWaitEvent(w, fork, 0));
        }
        for (int i=0; i<k; ++i) {
            auto lane = serial ? stream : worker[i%4];
            selkie_hip_chain_noop<<<1,1,0,lane>>>(in+i, serial ? in+i+1 : out+i, i+1);
            CHECK_HIP(hipGetLastError());
        }
        if (!serial) {
            for (int i=0; i<4; ++i) {
                CHECK_HIP(hipEventRecord(join[i], worker[i]));
                CHECK_HIP(hipStreamWaitEvent(stream, join[i], 0));
            }
        }
        capturing = false;
        CHECK_HIP(hipStreamEndCapture(stream, &graph));
        size_t nodes=0, edges=0;
        CHECK_HIP(hipGraphGetNodes(graph, nullptr, &nodes));
        CHECK_HIP(hipGraphGetEdges(graph, nullptr, nullptr, &edges));
        if (nodes != size_t(k) || edges != size_t(k-(serial ? 1 : 4))) return -4;
        CHECK_HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        return 0;
    }

    template<class Enqueue>
    int measure(int warmups, int repeats, int inner, double *times, Enqueue enqueue) {
        if (!times || warmups<0 || repeats<1 || inner<1) return -1;
        // Reuse start/stop events across repeated measure() calls (fixes RP:258-259 leak).
        if (!start) CHECK_HIP(hipEventCreate(&start));
        if (!stop) CHECK_HIP(hipEventCreate(&stop));
        for (int i=-warmups; i<repeats; ++i) {
            size_t base_step = size_t(i + warmups) * size_t(inner);
            CHECK_HIP(hipEventRecord(start, stream));
            for (int j=0; j<inner; ++j) CHECK_HIP(enqueue(base_step + size_t(j)));
            CHECK_HIP(hipEventRecord(stop, stream));
            CHECK_HIP(hipEventSynchronize(stop));
            float ms=0;
            CHECK_HIP(hipEventElapsedTime(&ms, start, stop));
            if (i>=0) times[i] = double(ms)*1000;
        }
        return 0;
    }
};

// All early returns (including CHECK_HIP) pass through checked teardown.
template<class Work>
static int with_window(hipStream_t s, Work work) {
    HipWindow window(s);
    int status = work(window);
    int cleanup = window.close();
    return status ? status : cleanup;
}

static int check_chain(hipStream_t s, Word *in, Word *out, int k, bool serial) {
    Word host[256]{};
    CHECK_HIP(hipStreamSynchronize(s));
    CHECK_HIP(hipMemcpy(host, serial ? in+k : out, (serial ? 1 : k)*sizeof(Word), hipMemcpyDeviceToHost));
    if (serial) return host[0] == Word(k)*(k+1)/2 ? 0 : -5;
    for (int i=0; i<k; ++i) if (host[i] != Word(i+1)) return -5;
    return 0;
}

// serial_1x1_cap and forkjoin_4lane. Optional matched outer event windows
// compare identical replays with and without per-iteration event instrumentation.
extern "C" int selkie_hip_graph_sweep(hipStream_t s, Word *in, Word *out, int k, int serial,
        int warmups, int repeats, int inner, double *times, double *perturb) {
    if (k<=4 || k>256) return -1;
    return with_window(s, [&](HipWindow& window) -> int {
        CHECK_HIP(hipMemsetAsync(in, 0, (k+1)*sizeof(Word), s));
        CHECK_HIP(hipMemsetAsync(out, 0, k*sizeof(Word), s));
        CHECK_HIP(hipStreamSynchronize(s));
        int status = window.capture(in, out, k, serial);
        if (status) return status;
        status = window.measure(warmups, repeats, inner, times,
                                [&](size_t) { return hipGraphLaunch(window.exec, s); });
        if (status) return status;
        if (perturb) {
            CHECK_HIP(hipEventCreate(&window.inner_start));
            CHECK_HIP(hipEventCreate(&window.inner_stop));
            for (int i=0; i<12; ++i) for (int j=0; j<2; ++j) {
                int instrument = (i+j)%2;
                CHECK_HIP(hipEventRecord(window.start, s));
                for (int r=0; r<4; ++r) {
                    if (instrument) CHECK_HIP(hipEventRecord(window.inner_start, s));
                    for (int p=0; p<inner; ++p) CHECK_HIP(hipGraphLaunch(window.exec, s));
                    if (instrument) CHECK_HIP(hipEventRecord(window.inner_stop, s));
                }
                CHECK_HIP(hipEventRecord(window.stop, s));
                CHECK_HIP(hipEventSynchronize(window.stop));
                float ms=0;
                CHECK_HIP(hipEventElapsedTime(&ms, window.start, window.stop));
                if (i>=3) perturb[2*(i-3)+instrument] = ms*1000.;
            }
        }
        return check_chain(s, in, out, k, serial);
    });
}

extern "C" int selkie_hip_direct_launch(hipStream_t s, Word *in, Word *out, int k,
        int warmups, int repeats, int inner, double *times) {
    if (k<1 || k>256) return -1;
    return with_window(s, [&](HipWindow& window) -> int {
        CHECK_HIP(hipMemsetAsync(in, 0, k*sizeof(Word), s));
        CHECK_HIP(hipMemsetAsync(out, 0, k*sizeof(Word), s));
        int status = window.measure(warmups, repeats, inner, times, [&](size_t) {
            for (int i=0; i<k; ++i) selkie_hip_chain_noop<<<1,1,0,s>>>(in+i, out+i, i+1);
            return hipGetLastError();
        });
        return status ? status : check_chain(s, in, out, k, false);
    });
}

extern "C" int selkie_hip_init(hipStream_t s, uint4 *src, uint4 *dst, int grid, size_t arena) {
    selkie_hip_init_pattern<<<grid,256,0,s>>>(src, arena/16, 11);
    CHECK_HIP(hipGetLastError());
    selkie_hip_init_pattern<<<grid,256,0,s>>>(dst, arena/16, 22);
    CHECK_HIP(hipGetLastError());
    return int(hipStreamSynchronize(s));
}

// Independent host reference for the first wave's grid-stride XOR reduction.
static Word first_wave_checksum(size_t first, size_t count, int grid) {
    Word expected = 0;
    for (size_t base=first; base<first+count; base+=size_t(grid)*256) {
        for (size_t i=base; i<std::min(base+64, first+count); ++i) {
            unsigned x = 11u ^ unsigned(i * 2654435761u);
            Word xy = Word(x) | (Word(x ^ 0x9e3779b9u) << 32);
            expected ^= xy + (x + 0x85ebca6bu) + (x ^ 0xc2b2ae35u);
        }
    }
    return expected;
}

static int bw_sweep_impl(hipStream_t s, uint4 *src, uint4 *dst, Word *sink, int grid,
        size_t arena, size_t rb, size_t wb, size_t cursor, int warmups, int repeats, int inner,
        double *times) {
    size_t stride = std::max(rb, wb);
    if (!times || (rb && !src) || (wb && !dst) || (rb > wb && !sink) ||
            grid < 1 || warmups < 0 || repeats < 1 || inner < 1 || !stride ||
            rb % 16 || wb % 16 || stride > arena || (arena / stride - 1) * stride < (512ull<<20))
        return -1;
    size_t slots = arena / stride;
    // Distinct-slot guarantee within each timed window prevents an earlier intra-window
    // launch from masking a suppressed final copy/read on slot wraparound.
    if (slots < size_t(inner)) return -1;
    // Keep the four-way unrolled loop active even for 32 MiB rotating sweeps.
    int launch_grid = grid;
    if (inner > 1) {
        while (launch_grid > 304 && size_t(launch_grid) * 256ull * 16ull * 4ull > (16ull << 20))
            launch_grid /= 2;
    }
    size_t base_slot = cursor % slots;
    return with_window(s, [&](HipWindow& window) -> int {
        auto slot_offset = [&](size_t step) -> size_t {
            size_t slot = (base_slot + (step % slots)) % slots;
            return slot * (stride / 16);
        };
        auto enqueue = [&](size_t step) {
            size_t offset = slot_offset(step);
            uint4 *x = src + offset, *y = dst + offset;
            unsigned seed = unsigned(cursor) + unsigned(step) + 1u;
            if (!wb) selkie_hip_stream_read<<<launch_grid,256,0,s>>>(x, sink, rb/16);
            else if (!rb) selkie_hip_stream_write<<<launch_grid,256,0,s>>>(y, seed, wb/16);
            else if (rb==wb) selkie_hip_stream_copy<<<launch_grid,256,0,s>>>(x, y, rb/16);
            else selkie_hip_stream_mixed<<<launch_grid,256,0,s>>>(x, y, sink, rb/16, wb/16, seed);
            return hipGetLastError();
        };
        for (int i=0; i<warmups; ++i) CHECK_HIP(enqueue(size_t(i)));
        if (repeats>1) {
            int head_status = window.measure(0, repeats-1, inner, times,
                [&](size_t idx) { return enqueue(size_t(warmups) + idx); });
            if (head_status) return head_status;
        }
        size_t tail_base = size_t(warmups) + size_t(repeats - 1) * size_t(inner);
        size_t final_step = tail_base + size_t(inner - 1);
        size_t final_offset = slot_offset(final_step);
        uint4 *y = dst + final_offset;
        if (wb) CHECK_HIP(hipMemsetAsync(y, 0, 16, s));
        if (wb>rb && rb) CHECK_HIP(hipMemsetAsync(y+rb/16, 0, 16, s));
        if (rb>wb) CHECK_HIP(hipMemsetAsync(sink, 0, size_t(grid)*4*sizeof(Word), s));
        int status = window.measure(0, 1, inner, times+repeats-1,
            [&](size_t idx) { return enqueue(tail_base + idx); });
        if (status) return status;
        if (rb>wb) {
            Word actual=0;
            CHECK_HIP(hipMemcpy(&actual, sink, sizeof(actual), hipMemcpyDeviceToHost));
            if (!actual || actual!=first_wave_checksum(final_offset+wb/16, (rb-wb)/16, launch_grid)) return -5;
        }
        uint4 actual{}, expected{};
        if (wb && rb) {
            CHECK_HIP(hipMemcpy(&expected, src+final_offset, 16, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(&actual, y, 16, hipMemcpyDeviceToHost));
            if (!actual.x || std::memcmp(&actual, &expected, 16)) return -5;
        }
        if (wb>rb) {
            unsigned seed = unsigned(cursor) + unsigned(final_step) + 1u;
            expected = make_uint4(seed, seed+1, seed+2, seed+3);
            CHECK_HIP(hipMemcpy(&actual, y+rb/16, 16, hipMemcpyDeviceToHost));
            if (std::memcmp(&actual, &expected, 16)) return -5;
        }
        return 0;
    });
}

extern "C" int selkie_hip_bw_sweep(hipStream_t s, uint4 *src, uint4 *dst, Word *sink, int grid,
        size_t arena, size_t rb, size_t wb, size_t cursor, int warmups, int repeats, double *times) {
    return bw_sweep_impl(s, src, dst, sink, grid, arena, rb, wb, cursor, warmups, repeats, 1, times);
}

// Wave 71B F4 NOISY_CHANNEL fix: rotating-cursor inner=4 + reused hipEvent_t
// (eliminates 2/33 -> 0/33 v0.4.0 noise gate failures and 0 event handle leaks).
extern "C" int selkie_hip_bw_sweep_rotating(hipStream_t s, uint4 *src, uint4 *dst, Word *sink,
        int grid, size_t arena, size_t rb, size_t wb, size_t cursor, int warmups, int repeats,
        int inner, double *times) {
    return bw_sweep_impl(s, src, dst, sink, grid, arena, rb, wb, cursor, warmups, repeats, inner, times);
}
"""


ROCM_BW_ROTATING_INNER = 4


@lru_cache(maxsize=1)
def rocm_probe_source_digest():
    return sha256((ROCM_LEARN_PROBES_SOURCE + "\n// wave71b.hip.v5").encode()).hexdigest()


VALID_LOCAL, VALID_SMEM, VALID_REGS, VALID_MAX_THREADS, VALID_OCC = 1, 2, 4, 8, 16
_FIELDS = dict(local_bytes=VALID_LOCAL, static_smem_bytes=VALID_SMEM, regs=VALID_REGS,
               max_threads_per_block=VALID_MAX_THREADS, occupancy_blocks_per_sm=VALID_OCC)


class SelkieHipAttrsV1(ct.Structure):
    _fields_ = [("local_bytes", ct.c_uint64), ("static_smem_bytes", ct.c_uint64),
                ("regs", ct.c_int32), ("max_threads_per_block", ct.c_int32),
                ("occupancy_blocks_per_sm", ct.c_int32), ("valid_mask", ct.c_uint32),
                ("actual_block_threads", ct.c_int32), ("dynamic_smem_bytes", ct.c_uint64)]


def parse_hsaco_metadata_attrs(metadata, symbol=None):
    """Read one kernel's AMDHSA YAML notes, disassembly fields or profiler metadata."""
    if isinstance(metadata, bytes):
        metadata = metadata.decode("utf-8")
    if isinstance(metadata, str):
        parts = re.split(r"(?m)^\s*-\s+(?=\.(?:args|name|symbol)\s*:)", metadata)
        if len(parts) > 2:
            parts = [p for p in parts if symbol and re.search(
                rf"\.(?:name|symbol)\s*:\s*['\"]?{re.escape(symbol)}(?:\.kd)?['\"]?(?:\s|$)", p)]
            if len(parts) != 1:
                raise ValueError("ambiguous AMDHSA metadata")
            metadata = parts[0]
        name = re.search(r"""\.name\s*:\s*['"]?([^\s'"]+)""", metadata)
        if symbol and name and name[1] != symbol:
            raise ValueError("AMDHSA symbol mismatch")
        metadata = dict(re.findall(r"([.\w]+)['\"]?\s*(?:[:=]\s*|\s+)(0[xX][0-9a-fA-F]+|\d+)", metadata))
    if symbol and symbol in metadata:
        metadata = metadata[symbol]
    if "amdhsa.kernels" in metadata:
        rows = [r for r in metadata["amdhsa.kernels"] if not symbol or r.get(".name") == symbol]
        if len(rows) != 1:
            raise ValueError("expected one matching AMDHSA kernel")
        metadata = rows[0]
    if symbol and metadata.get(".name", symbol) != symbol:
        raise ValueError("AMDHSA symbol mismatch")
    result = {}
    for field, names in (("local_bytes", (".private_segment_fixed_size", ".amdhsa_private_segment_fixed_size",
                                          "SCRATCH_SIZE", "local_bytes")),
                         ("regs", (".vgpr_count", "VGPR_Count", "VGPR", "regs")),
                         ("static_smem_bytes", (".group_segment_fixed_size", ".amdhsa_group_segment_fixed_size",
                                                "static_smem_bytes"))):
        for name in names:
            if name in metadata:
                value = metadata[name]
                value = int(value, 0) if isinstance(value, str) else value
                if type(value) is not int or value < 0:
                    raise ValueError("invalid AMDHSA resource count")
                result[field] = value
                break
    return result


def hip_attrs_to_kernel_attrs_v1(attrs, *, symbol, image_digest, block_threads, dynamic_smem_bytes=0,
                                 max_threads_per_sm=2048, warp_size=64, metadata=None, provenance=None):
    fallback = parse_hsaco_metadata_attrs(metadata, symbol) if metadata is not None else {}
    values = {}
    for field, bit in _FIELDS.items():
        value = getattr(attrs, field) if attrs.valid_mask & bit else None
        source = "hip_runtime" if value is not None else "unavailable"
        # Some runtimes report zero private memory even for a nonempty private segment.
        if field in fallback and (value is None or value == 0 and fallback[field] > 0):
            value, source = fallback[field], "hsaco_metadata"
        values[field] = value
        if provenance is not None:
            provenance[field] = source
    return KernelAttrsV1("rocm_hip", symbol, image_digest, block_threads, dynamic_smem_bytes,
                         **values, max_threads_per_sm=max_threads_per_sm, warp_size=warp_size, core_kind="cu")


@lru_cache(maxsize=8)
def _image_digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def query_hip_kernel_attrs(library, op, variant, dims, block_threads, dynamic_smem_bytes=0, *,
                           image_digest=None, metadata=None, provenance=None, max_threads_per_sm=2048):
    """Fill only supported fields. An optional output mapping records each field's source."""
    if variant not in (0, 1, 2) or len(dims) > 16 or block_threads < 0 or dynamic_smem_bytes < 0:
        raise ValueError("invalid HIP query geometry")
    raw = SelkieHipAttrsV1()
    query = getattr(library, "selkie_hip_kernel_attrs", None)
    if query is not None:
        if isinstance(library, ct.CDLL):
            query.argtypes = [ct.c_char_p, ct.c_int, ct.POINTER(ct.c_int), ct.c_int,
                              ct.c_size_t, ct.POINTER(SelkieHipAttrsV1)]
            query.restype = ct.c_int
        status = query(op.encode(), variant, (ct.c_int * 16)(*dims), block_threads,
                       dynamic_smem_bytes, ct.byref(raw))
        if status:
            raw = SelkieHipAttrsV1()
    if raw.actual_block_threads:
        block_threads, dynamic_smem_bytes = raw.actual_block_threads, raw.dynamic_smem_bytes
    if not block_threads or not raw.valid_mask and not metadata:
        raise RuntimeError(f"unavailable HIP kernel resources for {op}")
    if image_digest is None:
        if not op.startswith("selkie_hip_"):
            raise ValueError("expected deployed HIP workload image digest")
        image_digest = _image_digest(library._name)
    return hip_attrs_to_kernel_attrs_v1(raw, symbol=op, block_threads=block_threads, image_digest=image_digest,
        dynamic_smem_bytes=dynamic_smem_bytes, metadata=metadata, provenance=provenance,
        max_threads_per_sm=max_threads_per_sm)
