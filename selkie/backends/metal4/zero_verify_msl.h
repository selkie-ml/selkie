#include <metal_stdlib>
using namespace metal;

typedef ulong uint64_t;

// Buffer 2 holds {logical byte count, GPU address modulo 8}. Limit every
// access to the view, even when its first aligned word lies past the end.
kernel void verify_zero_u64(device const uchar *buf [[buffer(0)]],
                            device atomic_uint *nonzero_flag [[buffer(1)]],
                            constant uint64_t *nbytes_ptr [[buffer(2)]],
                            uint gid [[thread_position_in_grid]],
                            uint gsize [[threads_per_grid]]) {
    const uint64_t nbytes = nbytes_ptr[0];
    const uint64_t head = min(nbytes, (8ul - nbytes_ptr[1]) & 7ul);
    const uint64_t words = (nbytes - head) / 8ul;
    const uint64_t tail = head + words * 8ul;
    uint64_t acc = 0;
    for (uint64_t i = gid; i < head; i += gsize)
        acc |= buf[i];
    if (words) {
        device const uint64_t *aligned = reinterpret_cast<device const uint64_t *>(buf + head);
        for (uint64_t i = gid; i < words; i += gsize)
            acc |= aligned[i];
    }
    for (uint64_t i = gid; i < nbytes - tail; i += gsize)
        acc |= buf[tail + i];
    if (acc != 0ull)
        atomic_fetch_or_explicit(nonzero_flag, 1u, memory_order_relaxed);
}

kernel void wipe_zero_bytes(device uchar *buf [[buffer(0)]],
                            constant uint64_t *nbytes_ptr [[buffer(1)]],
                            uint gid [[thread_position_in_grid]],
                            uint gsize [[threads_per_grid]]) {
    const uint64_t nbytes = nbytes_ptr[0];
    for (uint64_t i = gid; i < nbytes; i += gsize)
        buf[i] = 0;
}

kernel void copy_slot_bytes(device const uchar *src [[buffer(0)]],
                            device uchar *dst [[buffer(1)]],
                            constant ulong &nbytes [[buffer(2)]],
                            uint i [[thread_position_in_grid]],
                            uint stride [[threads_per_grid]]) {
    for (ulong j = i; j < nbytes; j += stride)
        dst[j] = src[j];
}
