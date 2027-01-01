#include <metal_stdlib>
using namespace metal;

// One threadgroup per dispatch. The host binds a private output and either
// the immutable seed (issue) or the preceding dispatch's result (drain).
kernel void selkie_roof_launch_noop(device uint *output [[buffer(0)]],
                                   constant uint &increment [[buffer(1)]],
                                   device const uint *input [[buffer(2)]],
                                   uint lane [[thread_index_in_threadgroup]]) {
    if (lane == 0) *output = *input + increment;
}

// Standalone threadgroup diagnostic only. The launch plan uses the kernel above.
kernel void selkie_roof_raw_barrier(device uint *checksum [[buffer(0)]],
                                   constant uint &barriers [[buffer(1)]],
                                   uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint chain[2][256];
    uint acc = lane + 1u;
    for (uint j = 0; j < barriers; ++j) {
        chain[j & 1][lane] = acc * 1664525u + 1013904223u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc = chain[j & 1][(lane + 32u) & 255u];
    }
    if (lane == 0) *checksum = acc;
}

kernel void selkie_roof_stream_rw(device const uint4 *src [[buffer(0)]],
                                  device uint4 *dst [[buffer(1)]],
                                  constant ulong &read_vec4 [[buffer(2)]],
                                  constant ulong &write_vec4 [[buffer(3)]],
                                  device atomic_uint *checksum [[buffer(4)]],
                                  constant uint &seed [[buffer(5)]],
                                  uint tid [[thread_position_in_grid]], uint stride [[threads_per_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint acc = tid == 0 ? seed : 0u;
    for (ulong i = tid; i < read_vec4; i += stride) {
        uint4 v = src[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    for (ulong i = tid; i < write_vec4; i += stride)
        dst[i] = uint4(seed ^ uint(i)) + uint4(0, 1, 2, 3);
    for (ushort off = 16; off; off >>= 1) acc ^= simd_shuffle_xor(acc, off);
    if (lane == 0) atomic_fetch_xor_explicit(checksum, acc, memory_order_relaxed);
}

kernel void selkie_roof_flush(device const uint4 *buf [[buffer(0)]],
                              constant ulong &n_vec4 [[buffer(1)]],
                              device atomic_uint *sink [[buffer(2)]],
                              uint tid [[thread_position_in_grid]], uint stride [[threads_per_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint acc = 0;
    for (ulong i = tid; i < n_vec4; i += stride) {
        uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    for (ushort off = 16; off; off >>= 1) acc ^= simd_shuffle_xor(acc, off);
    if (lane == 0) atomic_fetch_xor_explicit(sink, acc, memory_order_relaxed);
}
