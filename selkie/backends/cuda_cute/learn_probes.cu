// Single NVRTC translation unit. Launch with 256 threads per block.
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
