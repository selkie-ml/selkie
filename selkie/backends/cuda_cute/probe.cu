// CUDA microbenchmarks for the offline calibrator. No model or framework ABI.
#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

struct Trial {
    const char *name;
    uint32_t groups, threads, x, y, z;
    uint64_t gpu, wall, checksum;
};
struct Device {
    char name[256], pci[32];
    unsigned char uuid[16];
    int sm, cores, warp, threads, driver, runtime, sdk;
    uint64_t shared, l2, ram;
};

namespace {
void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
void checked(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
#endif

using U = unsigned;

// Varied data with a fixed sum of ten per uint4 modulo 2^32.
__device__ uint4 pattern(U i, U seed) {
    U a = (i + seed) * 2654435761u;
    U b = (a ^ 0x715af38bu) * 747796405u;
    return make_uint4(a, 5-a, b, 5-b);
}
__global__ void store4(uint4 *dst, U seed) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = pattern(i, seed);
}
__global__ void copy4(const uint4 *src, uint4 *dst) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = src[i];
}
__global__ void verify_rows(const uint4 *rows, U *bad, U seed, U fanin) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    U v = fanin ? 1 + blockIdx.x % fanin : 0;
    uint4 a = rows[i], b = fanin ? make_uint4(v,v,v,v) : pattern(i, seed);
    if (a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w) atomicExch(bad, 1u);
}

template<bool coherent>
__device__ void read_passes(const uint4 *src, U *sink, U count, U passes) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    U stride = gridDim.x * blockDim.x, shift = 0;
    uint4 sum = {};
    #pragma unroll 1
    for (U pass = 0; pass < passes; ++pass) {
        #pragma unroll 4
        for (U j = i; j < count; j += stride) {
            U index = j + shift;
            if (index >= count) index -= count;
            uint4 val = coherent ? __ldcg(src + index) : src[index];
            sum.x += val.x;
            sum.y += val.y;
            sum.z += val.z;
            sum.w += val.w;
        }
        shift += 1031u * 32u;
        if (shift >= count) shift -= count;
    }
    U total = sum.x + sum.y + sum.z + sum.w;
    for (U bit = 16; bit; bit /= 2) total += __shfl_down_sync(0xffffffff, total, bit);
    if ((i & 31) == 0) sink[i/32] = total;
}
__global__ void stream_read(const uint4 *src, U *sink, U count) {
    read_passes<false>(src, sink, count, 1);
}
__global__ void stream_l2(const uint4 *src, U *sink, U count, U passes) {
    read_passes<true>(src, sink, count, passes);
}
__global__ void coherent_read(const uint4 *src, U *sink, U count, U passes) {
    read_passes<true>(src, sink, count, passes);
}

__global__ void alu_fma4(const float *seeds, float4 *out, U rounds) {
    const float *s = seeds + 6*threadIdx.x;
    float a = s[0], b = s[1], c = s[2], d = s[3], scale = s[4], bias = s[5];
    #pragma unroll 16
    for (U i = 0; i < rounds; ++i) {
        a = fmaf(a, scale, bias);
        b = fmaf(b, scale, bias);
        c = fmaf(c, scale, bias);
        d = fmaf(d, scale, bias);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = make_float4(a,b,c,d);
}

enum Format { S8, BF16, FP16, FP8 };
template<Format fmt, class T>
__device__ __forceinline__ void mma(uint4 a, uint2 b, T *c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (fmt == S8) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                     : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                     : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y),
                       "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
    } else if constexpr (fmt == BF16) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                     : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
                     : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y),
                       "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
    } else if constexpr (fmt == FP16) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                     : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
                     : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y),
                       "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && \
    (!defined(__CUDACC_VER_MAJOR__) || (__CUDACC_VER_MAJOR__ > 12 || \
     (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 4)))
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                     : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
                     : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y),
                       "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
        // Unsupported trials leave zero accumulators so a mislaunch fails verification.
        return;
#endif
    }
#else
    // Turing splits each packed tile across K, and across M for INT8.
    if constexpr (fmt == S8) {
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                     "{%0,%1}, {%2}, {%3}, {%0,%1};"
                     : "+r"(c[0]), "+r"(c[1]) : "r"(a.x), "r"(b.x));
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                     "{%0,%1}, {%2}, {%3}, {%0,%1};"
                     : "+r"(c[0]), "+r"(c[1]) : "r"(a.z), "r"(b.y));
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                     "{%0,%1}, {%2}, {%3}, {%0,%1};"
                     : "+r"(c[2]), "+r"(c[3]) : "r"(a.y), "r"(b.x));
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                     "{%0,%1}, {%2}, {%3}, {%0,%1};"
                     : "+r"(c[2]), "+r"(c[3]) : "r"(a.w), "r"(b.y));
    } else if constexpr (fmt == FP16) {
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a.x), "r"(a.y), "r"(b.x));
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a.z), "r"(a.w), "r"(b.y));
    } else {
        return;
    }
#endif
}

template<Format> struct Accumulator { using type = float; };
template<> struct Accumulator<S8> { using type = int; };

// Eight warps own the eight N stripes. A step consists of prepacked A
// fragments (4 words per lane per 16 rows), then B (2 words per lane).
template<Format fmt, int M, bool reload>
__global__ void matrix(const U *data, float *out, U rounds) {
    constexpr int K = M == 16 ? 256 : 128;
    constexpr int step = fmt == S8 || fmt == FP8 ? 32 : 16;
    constexpr int strips = M/16, panel = strips*128 + 512, words = K/step*panel;
    static_assert(M*64*K == 262144 && words*4 <= 40960);
    __shared__ uint4 stage[reload ? 1 : words/4];
    U t = threadIdx.x;
    if constexpr (!reload) {
        for (U i = t; i < words/4; i += 256) stage[i] = reinterpret_cast<const uint4 *>(data)[i];
        __syncthreads();
    }
    using Acc = typename Accumulator<fmt>::type;
    Acc c[strips][4] = {};
    #pragma unroll 1
    for (U r = 0; r < rounds; ++r) {
        const U *tile = reload ? data + ((blockIdx.x + r) & 127u)*words
                               : reinterpret_cast<const U *>(stage);
        #pragma unroll
        for (int k = 0; k < K/step; ++k) {
            const U *p = tile + k*panel;
            auto bp = reinterpret_cast<const uint2 *>(p + strips*128) + t;
            uint2 b = reload ? __ldcg(bp) : *bp;
            #pragma unroll
            for (int j = 0; j < strips; ++j) {
                auto ap = reinterpret_cast<const uint4 *>(p + j*128) + (t & 31);
                uint4 a = reload ? __ldcg(ap) : *ap;
                mma<fmt>(a, b, c[j]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < strips; ++j)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            out[((blockIdx.x*strips + j)*256 + t)*4 + i] = float(c[j][i]);
}

__device__ uint4 add4(uint4 a, uint4 b) {
    return make_uint4(a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w);
}
template<char arm>
__device__ void produce(uint4 *rows, uint4 *out, U *counters, U fanin, U domains) {
    U g = blockIdx.x, t = threadIdx.x, d = g/fanin;
    U v = g%fanin + 1;
    uint4 row = make_uint4(v,v,v,v);
    if constexpr (arm == 'Q') rows[g*256+t] = row;
    else __stcg(rows + g*256+t, row);
    if constexpr (arm == 'A' || arm == 'J') {
        __shared__ U winner;
        __syncthreads();
        if (t == 0) {
            // Release all CTA stores, then acquire the device-scope RMW chain.
            __threadfence();
            U rank = atomicAdd(counters + 32*d, 1u);
            __threadfence();
            winner = rank+1 == fanin;
            if (winner) out[domains*256+d] = make_uint4(g+1, d+1, rank+1, 1);
        }
        __syncthreads();
        if (!winner) return;
        if constexpr (arm == 'J') {
            uint4 sum = {};
            for (U f = 0; f < fanin; ++f)
                sum = add4(sum, __ldcg(rows + (d*fanin+f)*256+t));
            out[d*256+t] = sum;
        }
    }
}
#define PRODUCER(name, arm) \
__global__ void name(uint4 *rows, uint4 *out, U *counters, U f, U d) { \
    produce<arm>(rows, out, counters, f, d); \
}
PRODUCER(ltwQ, 'Q')
PRODUCER(ltwX, 'X')
PRODUCER(ltwC, 'C')
PRODUCER(ltwA, 'A')
PRODUCER(ltwJ, 'J')
#undef PRODUCER

__global__ void striped4(const uint4 *rows, uint4 *out, U fanin) {
    U d = blockIdx.x, t = threadIdx.x;
    uint4 sum = {};
    for (U f = 0; f < fanin; ++f) sum = add4(sum, rows[(d*fanin+f)*256+t]);
    out[d*256+t] = sum;
}
__global__ void striped2(const uint2 *rows, uint2 *out, U fanin) {
    U i = blockIdx.x * 256 + threadIdx.x;
    uint2 sum = {};
    for (U f = 0; f < fanin; ++f) {
        uint2 v = rows[(i/512*fanin+f)*512+i%512];
        sum.x += v.x;
        sum.y += v.y;
    }
    out[i] = sum;
}
__global__ void striped(const U *rows, U *out, U fanin, U domains) {
    // Split the fan-in over contiguous power-of-two subgroups of warp lanes.
    U lanes = 1;
    while (lanes < 32 && lanes*4*domains < gridDim.x) lanes *= 2;
    U width = 32/lanes, rank = (threadIdx.x%32)/width;
    U start = (blockIdx.x*8+threadIdx.x/32)*width + threadIdx.x%width;
    for (U j = start; j < domains*1024; j += gridDim.x*8*width) {
        U sum = 0;
        for (U f = rank; f < fanin; f += lanes)
            sum += rows[(j/1024*fanin+f)*1024+j%1024];
        for (U mask = width; mask < 32; mask *= 2) sum += __shfl_xor_sync(0xffffffff, sum, mask);
        if (!rank) out[j] = sum;
    }
}

__global__ void tiny(const U *src, U *dst) {
    if (!threadIdx.x) *dst = *src + 1;
}

__global__ void wide(const U *src, U *dst) {
    U g = blockIdx.x, t = threadIdx.x;
    U partner = (g + gridDim.x/2) % gridDim.x;
    U v = __ldcg(src + partner*256+t);
    // Matched small uneven tail on both grids so an independent dispatch can
    // overlap while a RAW consumer waits for the final CTA without inflating
    // drain with synthetic ALU latency.
    if (g+1 == gridDim.x) {
        #pragma unroll 1
        for (int i = 0; i < 32; ++i)
            asm volatile("shf.l.wrap.b32 %0, %1, %1, 1;" : "=r"(v) : "r"(v));
    }
    __stcg(dst + g*256+t, v+1);
}

__global__ void fill_ones(U *words, U value) {
    words[blockIdx.x*256+threadIdx.x] = value;
}

#ifndef __CUDACC_RTC__
struct Resources {
    cudaStream_t stream{}, other{};
    cudaEvent_t begin{}, end{}, fork{}, join{};
    cudaGraph_t graph{};
    cudaGraphExec_t replay{};
    U *arena{};

    void init(size_t bytes) {
        size_t free_bytes, total;
        checked(cudaMemGetInfo(&free_bytes, &total));
        check(bytes <= (4ull << 30) && bytes+ (128ull << 20) <= free_bytes,
              "insufficient free VRAM for disjoint CUDA probe windows");
        checked(cudaMalloc(&arena, bytes));
        checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        checked(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking));
        checked(cudaEventCreate(&begin));
        checked(cudaEventCreate(&end));
        checked(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
        checked(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
        checked(cudaGraphCreate(&graph, 0));
        cudaKernelNodeParams node{};
        node.func = reinterpret_cast<void *>(tiny);
        node.gridDim = dim3(1);
        node.blockDim = dim3(32);
        void *args[] = {&arena, &arena};
        node.kernelParams = args;
        cudaGraphNode_t handle;
        checked(cudaGraphAddKernelNode(&handle, graph, nullptr, 0, &node));
#if CUDART_VERSION >= 12000
        checked(cudaGraphInstantiate(&replay, graph, 0));
#else
        checked(cudaGraphInstantiate(&replay, graph, nullptr, nullptr, 0));
#endif
    }

    ~Resources() {
        if (stream) cudaStreamSynchronize(stream);
        if (other) cudaStreamSynchronize(other);
        if (replay) cudaGraphExecDestroy(replay);
        if (graph) cudaGraphDestroy(graph);
        if (fork) cudaEventDestroy(fork);
        if (join) cudaEventDestroy(join);
        if (begin) cudaEventDestroy(begin);
        if (end) cudaEventDestroy(end);
        if (stream) cudaStreamDestroy(stream);
        if (other) cudaStreamDestroy(other);
        if (arena) cudaFree(arena);
    }

    template<class Launch>
    void time(Trial &q, Launch launch) {
        using Clock = std::chrono::steady_clock;
        checked(cudaStreamSynchronize(stream));
        auto start = Clock::now();
        checked(cudaEventRecord(begin, stream));
        launch();
        checked(cudaGetLastError());
        checked(cudaEventRecord(end, stream));
        checked(cudaEventSynchronize(end));
        q.wall = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
        float ms;
        checked(cudaEventElapsedTime(&ms, begin, end));
        check(std::isfinite(ms) && ms > 0, "invalid CUDA event duration");
        q.gpu = uint64_t(std::llround(ms*1e6));
    }

    void fork_other() {
        checked(cudaEventRecord(fork, stream));
        checked(cudaStreamWaitEvent(other, fork, 0));
    }
    void join_other() {
        checked(cudaEventRecord(join, other));
        checked(cudaStreamWaitEvent(stream, join, 0));
    }
};

template<class T>
std::vector<T> download(const T *src, size_t n) {
    std::vector<T> values(n);
    checked(cudaMemcpy(values.data(), src, n*sizeof(T), cudaMemcpyDeviceToHost));
    return values;
}

void verify_writes(Resources &r, const uint4 *rows, U groups, U seed, U fanin, U *flag) {
    checked(cudaMemsetAsync(flag, 0, sizeof(U), r.stream));
    verify_rows<<<groups,256,0,r.stream>>>(rows, flag, seed, fanin);
    checked(cudaGetLastError());
    checked(cudaStreamSynchronize(r.stream));
    check(download(flag, 1)[0] == 0, "CUDA producer or copy checksum");
}

#endif

// Validate all outputs outside the timed interval, transferring only a
// checksum and an error flag. Even the largest dot products fit in 17 bits.
struct Receipt {
    unsigned long long sum;
    U bad;
};
template<class T>
__global__ void validate(const T *src, U count, U value, U raw_stride,
                         const float *expected, Receipt *result) {
    U i = blockIdx.x*256 + threadIdx.x;
    U total = 0;
    if (i < count) {
        T v = src[i];
        if (expected) {
            if (!(fabsf(float(v)-expected[i%512]) < 1.e-5f)) atomicExch(&result->bad, 1u);
            else total = U(v*1024);
        } else {
            // All integer dot products of ones are exactly representable in
            // FP32. The equality also rejects infinities and NaNs.
            U target = raw_stride ? 1 + i/raw_stride : value;
            if (!(v > 0 && v == T(target))) atomicExch(&result->bad, 1u);
            else total = U(v);
        }
    }
    for (U bit = 16; bit; bit /= 2) total += __shfl_down_sync(0xffffffff, total, bit);
    if ((i & 31) == 0) atomicAdd(&result->sum, static_cast<unsigned long long>(total));
}

#ifndef __CUDACC_RTC__
template<class T>
uint64_t checksum(Resources &r, const T *src, U count, U value,
                  U raw_stride = 0, const float *expected = nullptr) {
    auto result = reinterpret_cast<Receipt *>(r.arena);
    checked(cudaMemsetAsync(result, 0, sizeof(Receipt), r.stream));
    validate<<<(count+255)/256,256,0,r.stream>>>(src, count, value, raw_stride, expected, result);
    checked(cudaGetLastError());
    checked(cudaStreamSynchronize(r.stream));
    auto report = download(result, 1)[0];
    check(!report.bad && report.sum, "invalid CUDA kernel checksum");
    return report.sum;
}

void run_stream(Resources &r, Trial &q, const std::string &name, size_t window, U *sink) {
    auto src = reinterpret_cast<uint4 *>(r.arena + window/4*q.z);
    auto dst = reinterpret_cast<uint4 *>(r.arena + window/4*(2+q.z));
    bool store = name == "store4", copy = name == "copy4";
    if (store || copy) {
        // Different payloads ensure that a skipped store or copy can't pass.
        checked(cudaMemsetAsync(dst, 0, window, r.stream));
        if (store) r.time(q, [&] { store4<<<q.groups,256,0,r.stream>>>(dst, q.z+3); });
        else r.time(q, [&] { copy4<<<q.groups,256,0,r.stream>>>(src, dst); });
        verify_writes(r, dst, q.groups, store ? q.z+3 : q.z, 0, sink);
        q.checksum = uint64_t(q.x)*10;
        return;
    }
    if (name == "stream_read")
        r.time(q, [&] { stream_read<<<q.groups,256,0,r.stream>>>(src, sink, q.x); });
    else if (name == "stream_l2")
        r.time(q, [&] { stream_l2<<<q.groups,256,0,r.stream>>>(src, sink, q.x, q.y); });
    else
        r.time(q, [&] { coherent_read<<<1,256,0,r.stream>>>(src, sink, q.x, q.y); });
    uint64_t total = 0;
    for (U v : download(sink, q.groups*8)) total += v;
    check(total == uint64_t(q.x)*q.y*10, "CUDA stream checksum");
    q.checksum = total;
}

void run_alu(Resources &r, Trial &q, float *sink) {
    float seeds[128*6], expected[128*4];
    for (int i = 0; i < 128; ++i) {
        float *s = seeds + i*6;
        s[4] = .999f + i*.000004f;
        s[5] = .001f + i*.000008f;
        for (int j = 0; j < 4; ++j) {
            float v = s[j] = .25f + float(i*4+j)/512;
            for (U k = 0; k < q.y; ++k) v = std::fma(v, s[4], s[5]);
            expected[i*4+j] = v;
        }
    }
    auto src = reinterpret_cast<float *>(r.arena);
    checked(cudaMemcpyAsync(src, seeds, sizeof(seeds), cudaMemcpyHostToDevice, r.stream));
    r.time(q, [&] {
        alu_fma4<<<q.groups,128,0,r.stream>>>(src, reinterpret_cast<float4 *>(sink), q.y);
    });
    checked(cudaMemcpyAsync(src+128*6, expected, sizeof(expected), cudaMemcpyHostToDevice, r.stream));
    q.checksum = checksum(r, sink, q.groups*512, 0, 0, src+128*6);
}

template<Format fmt, int M>
void run_tile(Resources &r, Trial &q, bool reload, float *sink) {
    constexpr U ones = fmt == S8 ? 0x01010101u : fmt == FP8 ? 0x38383838u :
                       fmt == BF16 ? 0x3f803f80u : 0x3c003c00u;
    constexpr int K = M == 16 ? 256 : 128;
    constexpr int bytes = (M+64)*K*(fmt == S8 || fmt == FP8 ? 1 : 2);
    fill_ones<<<bytes*128/1024,256,0,r.stream>>>(r.arena, ones);
    checked(cudaGetLastError());
    U count = q.groups*M*64;
    checked(cudaMemsetAsync(sink, 0, count*4, r.stream));
    r.time(q, [&] {
        if (reload) matrix<fmt,M,true><<<q.groups,256,0,r.stream>>>(r.arena, sink, q.y);
        else matrix<fmt,M,false><<<q.groups,256,0,r.stream>>>(r.arena, sink, q.y);
    });
    q.checksum = checksum(r, sink, count, q.y*K);
    check(q.checksum == uint64_t(count)*q.y*K, "incomplete CUDA matrix tile");
}

template<Format fmt>
void run_matrix(Resources &r, Trial &q, const std::string &name, float *sink) {
    bool reload = name.find("_reload") != std::string::npos;
    if (q.x == 16) run_tile<fmt,16>(r, q, reload, sink);
    else run_tile<fmt,32>(r, q, reload, sink);
}

void run_join(Resources &r, Trial &q, char arm, U *sink) {
    auto rows = reinterpret_cast<uint4 *>(r.arena);
    auto out = reinterpret_cast<uint4 *>(sink);
    U f = q.x, d = q.y;
    U *counter = sink + d*1028;
    checked(cudaMemsetAsync(sink, 0, d*(1028+32)*4, r.stream));
    checked(cudaMemsetAsync(rows, 0, size_t(q.groups)*4096, r.stream));
    r.time(q, [&] {
        switch (arm) {
            case 'Q': ltwQ<<<q.groups,256,0,r.stream>>>(rows,out,counter,f,d); break;
            case 'X': ltwX<<<q.groups,256,0,r.stream>>>(rows,out,counter,f,d); break;
            case 'C': ltwC<<<q.groups,256,0,r.stream>>>(rows,out,counter,f,d); break;
            case 'A': ltwA<<<q.groups,256,0,r.stream>>>(rows,out,counter,f,d); break;
            case 'J': ltwJ<<<q.groups,256,0,r.stream>>>(rows,out,counter,f,d); break;
            default: throw std::runtime_error("invalid CUDA join arm");
        }
        if (arm == 'Q' || arm == 'X') {
            if (q.z == d) striped4<<<q.z,256,0,r.stream>>>(rows, out, f);
            else if (q.z == 2*d)
                striped2<<<q.z,256,0,r.stream>>>(reinterpret_cast<uint2 *>(rows),
                                                reinterpret_cast<uint2 *>(out), f);
            else striped<<<q.z,256,0,r.stream>>>(r.arena, sink, f, d);
        }
    });
    if (arm == 'A' || arm == 'J') {
        auto counts = download(counter, d*32);
        auto markers = download(out+d*256, d);
        for (U i = 0; i < d; ++i) {
            uint4 v = markers[i];
            check(counts[i*32] == f && v.x > i*f && v.x <= (i+1)*f &&
                  v.y == i+1 && v.z == f && v.w == 1, "CUDA winner election checksum");
        }
    }
    if (arm == 'A' || arm == 'C') verify_writes(r, rows, q.groups, 0, f, sink);
    else {
        for (U v : download(sink, d*1024))
            check(v == f*(f+1)/2, "CUDA fold checksum");
    }
    // All arms have the same deterministic payload. The winning CTA can vary.
    q.checksum = uint64_t(d)*1024*f*(f+1)/2;
}

void run_dispatch(Resources &r, Trial &q, const std::string &name) {
    U n = q.groups, width = q.threads == 32 ? 1 : q.x*256;
    U *src = r.arena;
    checked(cudaMemsetAsync(src, 0, size_t(n+1)*width*4, r.stream));
    if (name == "replay") {
        r.time(q, [&] {
            for (U i = 0; i < n; ++i) checked(cudaGraphLaunch(r.replay, r.stream));
        });
        q.checksum = download(src, 1)[0];
        check(q.checksum == n, "CUDA graph replay checksum");
        return;
    }
    bool event = name == "fork_join", raw = name == "raw_wide";
    bool parallel = name == "independent_wide" || name == "independent";
    r.time(q, [&] {
        if (parallel) r.fork_other();
        for (U i = 0; i < n; ++i) {
            U *dst = src+(i+1)*width;
            if (width == 1) {
                if (event) r.fork_other();
                auto stream = event ? r.other : (parallel && (i & 1) ? r.other : r.stream);
                tiny<<<1,32,0,stream>>>(src, dst);
                if (event) r.join_other();
            } else {
                auto stream = parallel && (i & 1) ? r.other : r.stream;
                wide<<<q.x,256,0,stream>>>(raw ? dst-width : src, dst);
            }
        }
        if (parallel) r.join_other();
    });
    if (width > 1) q.checksum = checksum(r, src+width, n*width, 1, raw ? width : 0);
    else {
        for (U v : download(src+1, n)) check(v == 1, "CUDA tiny kernel checksum");
        q.checksum = n;
    }
}
}  // namespace

extern "C" __attribute__((visibility("default"))) int selkie_cuda_device_info(Device *out, char *error, size_t capacity) {
    try {
        checked(cudaSetDevice(0));
        cudaDeviceProp p{};
        checked(cudaGetDeviceProperties(&p, 0));
        std::snprintf(out->name, sizeof(out->name), "%s", p.name);
        checked(cudaDeviceGetPCIBusId(out->pci, sizeof(out->pci), 0));
        std::memcpy(out->uuid, p.uuid.bytes, sizeof(out->uuid));
        out->sm = p.major*10+p.minor;
        out->cores = p.multiProcessorCount;
        out->warp = p.warpSize;
        out->threads = p.maxThreadsPerBlock;
        out->shared = p.sharedMemPerBlockOptin;
        out->l2 = p.l2CacheSize;
        out->ram = p.totalGlobalMem;
        out->sdk = CUDART_VERSION;
        checked(cudaRuntimeGetVersion(&out->runtime));
        checked(cudaDriverGetVersion(&out->driver));
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(error, capacity, "%s", e.what());
        return -1;
    }
}

extern "C" __attribute__((visibility("default"))) int selkie_cuda_probe_run(Trial *trials, int count, char *error, size_t capacity) {
    const char *current = "initialization";
    try {
        checked(cudaSetDevice(0));
        cudaDeviceProp p{};
        checked(cudaGetDeviceProperties(&p, 0));
        check(count > 0 && trials, "missing CUDA trials");
        size_t window = size_t(trials[0].x)*16;
        check(window >= (256ull << 20) && window >= 4ull*p.l2CacheSize && window%4096 == 0,
              "invalid CUDA stream window");
        // The stream, matrix, dispatch and producer trials have disjoint
        // lifetimes. Reuse the four windows even at maximum fan-in.
        size_t arena = std::max(4*window, size_t(p.multiProcessorCount)*1024*4096);
        size_t scratch = std::max(size_t(32)<<20, size_t(p.multiProcessorCount)*32*128*16);
        Resources r;
        r.init(arena + scratch);
        U *sink = r.arena + arena/4;
        auto floats = reinterpret_cast<float *>(sink);
        for (U i = 0; i < 2; ++i)
            store4<<<window/4096,256,0,r.stream>>>(reinterpret_cast<uint4 *>(r.arena + i*window/4), i);
        checked(cudaGetLastError());
        for (int i = 0; i < count; ++i) {
            Trial &q = trials[i];
            current = q.name;
            std::string name(current);
            if (name == "stream_read" || name == "stream_l2" || name == "coherent_read" ||
                name == "store4" || name == "copy4") run_stream(r, q, name, window, sink);
            else if (name == "alu_fma4") run_alu(r, q, floats);
            else if (name.find("s8_") == 0) run_matrix<S8>(r, q, name, floats);
            else if (name.find("bf16_") == 0) run_matrix<BF16>(r, q, name, floats);
            else if (name.find("fp16_") == 0) run_matrix<FP16>(r, q, name, floats);
            else if (name.find("fp8_e4m3_") == 0) run_matrix<FP8>(r, q, name, floats);
            else if (name.find("ltw") == 0) run_join(r, q, name.at(3), sink);
            else if (name == "independent" || name == "raw_wide" || name == "independent_wide" ||
                     name == "replay" || name == "fork_join") run_dispatch(r, q, name);
            else throw std::runtime_error("unknown CUDA trial");
            check(q.checksum && q.gpu && q.wall, "empty CUDA measurement");
        }
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(error, capacity, "%s: %s", current, e.what());
        return -1;
    }
}
#endif
