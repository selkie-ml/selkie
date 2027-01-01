// wave67b.cuda.v2.1. Post-warmup verification of the first warp's reduction.
// Single NVRTC translation unit. Streaming blocks have 256 threads.
extern "C" __global__ void selkie_roof_launch_noop(unsigned int *checksum, unsigned int iters) {
    if (threadIdx.x == 0) atomicXor(checksum, iters ^ blockIdx.x ^ threadIdx.x);
}

extern "C" __global__ void selkie_roof_raw_barrier(unsigned int *checksum, unsigned int barriers) {
    __shared__ volatile unsigned int chain[2][256];
    unsigned int acc = threadIdx.x + 1u;
    for (unsigned int j = 0; j < barriers; ++j) {
        // Ping-pong to avoid racing the next producer against a late reader.
        chain[j & 1][threadIdx.x] = acc * 1664525u + 1013904223u;
        __threadfence_block();
        __syncthreads();
        acc = chain[j & 1][(threadIdx.x + 32u) & 255u];
    }
    if (threadIdx.x == 0) atomicXor(checksum, acc);
}

__device__ __forceinline__ void fold_block(unsigned int acc, unsigned int *sink) {
    __shared__ unsigned int warp_sum[32];
    unsigned int lane = threadIdx.x & 31;
    for (int d = 16; d; d >>= 1) acc ^= __shfl_xor_sync(0xffffffffu, acc, d);
    if (lane == 0) warp_sum[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x < 32) {
        acc = lane < blockDim.x / 32 ? warp_sum[lane] : 0u;
        for (int d = 16; d; d >>= 1) acc ^= __shfl_xor_sync(0xffffffffu, acc, d);
        if (lane == 0) atomicXor(sink, acc);
    }
}

extern "C" __global__ void selkie_roof_stream_rw(
        const uint4 *src, uint4 *dst, unsigned long long read_vec4,
        unsigned long long write_vec4, unsigned int *checksum, unsigned int seed) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int stride = gridDim.x * blockDim.x;
    unsigned int acc = tid == 0 ? seed : 0u;
    for (unsigned long long i = tid; i < read_vec4; i += stride) {
        uint4 v = src[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    for (unsigned long long i = tid; i < write_vec4; i += stride) {
        unsigned int v = seed ^ (unsigned int)i;
        dst[i] = make_uint4(v, v + 1u, v + 2u, v + 3u);
    }
    fold_block(acc, checksum);
}

extern "C" __global__ void selkie_roof_flush(
        uint4 *buf, unsigned long long n_vec4, unsigned int *sink) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int acc = 0;
    for (unsigned long long i = tid; i < n_vec4; i += gridDim.x * blockDim.x) {
        uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    fold_block(acc, sink);
}

extern "C" {
using Word = unsigned long long;

__global__ void selkie_roof_chain_noop(const Word *in_slot, Word *out_slot, Word tag) {
    if (blockIdx.x == 0 && threadIdx.x == 0) *out_slot = *in_slot + tag;
}

__device__ __forceinline__ Word fold_vec(uint4 v) {
    return (Word(v.x) | (Word(v.y) << 32)) + v.z + v.w;
}

// Keep four independent transactions in flight. The tail also covers non-grid multiples.
__device__ __forceinline__ void stream_read(const uint4 *src, Word *sink, Word n) {
    Word i = blockIdx.x * blockDim.x + threadIdx.x;
    Word stride = gridDim.x * blockDim.x;
    Word acc = 0;
    for (; i + 3 * stride < n; i += 4 * stride) {
        uint4 a = src[i], b = src[i + stride], c = src[i + 2 * stride], d = src[i + 3 * stride];
        acc ^= fold_vec(a) ^ fold_vec(b) ^ fold_vec(c) ^ fold_vec(d);
    }
    for (; i < n; i += stride) acc ^= fold_vec(src[i]);
    for (int delta = 16; delta; delta >>= 1)
        acc ^= __shfl_down_sync(0xffffffffu, acc, delta);
    if (!(threadIdx.x & 31)) sink[(blockIdx.x * blockDim.x + threadIdx.x) / 32] = acc;
}

__device__ __forceinline__ void stream_write(uint4 *dst, unsigned seed, Word n) {
    Word i = blockIdx.x * blockDim.x + threadIdx.x;
    Word stride = gridDim.x * blockDim.x;
    unsigned s = seed ^ unsigned(i);
    uint4 value = make_uint4(s, s + 1, s + 2, s + 3);
    for (; i + 3 * stride < n; i += 4 * stride) {
        dst[i] = value;
        dst[i + stride] = value;
        dst[i + 2 * stride] = value;
        dst[i + 3 * stride] = value;
    }
    for (; i < n; i += stride) dst[i] = value;
}

__device__ __forceinline__ void stream_copy(const uint4 *src, uint4 *dst, Word n) {
    Word i = blockIdx.x * blockDim.x + threadIdx.x;
    Word stride = gridDim.x * blockDim.x;
    for (; i + 3 * stride < n; i += 4 * stride) {
        uint4 a = src[i], b = src[i + stride], c = src[i + 2 * stride], d = src[i + 3 * stride];
        dst[i] = a;
        dst[i + stride] = b;
        dst[i + 2 * stride] = c;
        dst[i + 3 * stride] = d;
    }
    for (; i < n; i += stride) dst[i] = src[i];
}

__global__ void selkie_roof_stream_read(const uint4 *src, Word *sink, Word n_vec4) {
    stream_read(src, sink, n_vec4);
}
__global__ void selkie_roof_stream_write(uint4 *dst, unsigned seed, Word n_vec4) {
    stream_write(dst, seed, n_vec4);
}
__global__ void selkie_roof_stream_copy(const uint4 *src, uint4 *dst, Word n_vec4) {
    stream_copy(src, dst, n_vec4);
}
__global__ void selkie_roof_stream_mixed(const uint4 *src, uint4 *dst, Word *sink,
                                                    Word nr, Word nw, unsigned seed) {
    Word common = nr < nw ? nr : nw;
    stream_copy(src, dst, common);
    if (nr > common) stream_read(src + common, sink, nr - common);
    if (nw > common) stream_write(dst + common, seed, nw - common);
}

__global__ void selkie_roof_init_pattern(uint4 *dst, Word n_vec4, unsigned seed) {
    Word stride = gridDim.x * blockDim.x;
    for (Word i = blockIdx.x * blockDim.x + threadIdx.x; i < n_vec4; i += stride) {
        unsigned v = seed ^ unsigned(i * 2654435761u);
        dst[i] = make_uint4(v, v ^ 0x9e3779b9u, v + 0x85ebca6bu, v ^ 0xc2b2ae35u);
    }
}
}
