"""Standalone NVRTC sources for SM103a."""
import sys

import numpy as np

from selkie.algebra.layout import Swizzle, check_b300_smem_bounds, check_b300_tmem_bounds

CLUSTER_PROBE = r"""
extern "C" __global__ void __cluster_dims__(2,1,1) probe_pair(int *out) {
    unsigned rank;
    asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    if (!threadIdx.x) out[blockIdx.x] = rank + 1;
}
"""

POINTWISE = r"""
extern "C" __global__ void rotate_pairs(const float *x, const float *cs,
        const float *sn, float *out, int width, int dim, int half_rot) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    int col = i % dim;
    if (col >= 2*half_rot) {
        int a = blockIdx.y * width + i;
        out[a] = x[a];
    } else if (col < half_rot) {
        int j = blockIdx.y * half_rot + col;
        int a = blockIdx.y * width + i;
        // Match the two rounded multiplications in each eager expression.
        float u = x[a], v = x[a+half_rot];
        out[a] = __fmul_rn(u, cs[j]) - __fmul_rn(v, sn[j]);
        out[a+half_rot] = __fmul_rn(u, sn[j]) + __fmul_rn(v, cs[j]);
    }
}
extern "C" __global__ void gated_silu(const float *x, const float *up,
        float *out, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) out[i] = (x[i] / (1.f + expf(-x[i]))) * up[i];
}
"""


def tensor_config(codec, n):
    """Winning (stages, width, depth, persistent CTAs) for the measured sizes."""
    if n not in (512, 2048, 4096) or codec not in ("nvfp4", "fp8", "bf16"):
        raise ValueError("unmeasured tensor geometry")
    if n == 512:
        return 4, 128, 2, 16
    return (3, 256, 2, 18) if codec == "nvfp4" else (3, 256, 1, 36)


def tensor_smem(codec, stages=4, width=128, depth=1):
    """Dynamic shared bytes for the operand ring, also reused for stores."""
    if codec not in ("bf16", "fp8", "nvfp4"):
        raise ValueError(f"unsupported tensor codec {codec!r}")
    if stages not in (3, 4) or width not in (128, 256) or depth not in (1, 2):
        raise ValueError("unsupported tensor tile")
    return stages * (128 + width) * depth * (72 if codec == "nvfp4" else 64)


def tensor_micro_source(codec):
    """Static two-buffer variant for the small square benchmark."""
    tensor_smem(codec)
    return _tensor_kernel(codec, 2, 128, 1, 0)


def tensor_source(codec, stages=4, width=128, depth=1):
    """Persistent 128 x width A @ B.T with FP32 output.

    Launch a 1D grid of 128-thread CTAs. The scale tensors for NVFP4 are
    contiguous [n,n/16] E4M3 bytes, one per group of 16 E2M1 values.
    Require n divisible by width and by K (32/64/128 times depth).
    """
    size = tensor_smem(codec, stages, width, depth)
    return _tensor_kernel(codec, stages, width, depth, size)


def _tensor_kernel(codec, stages, width, depth, size):
    return (
        f"#define {codec.upper()} 1\n"
        f"#define STAGES {stages}\n#define WIDTH {width}\n#define DEPTH {depth}\n"
        f"#define SHARED_BYTES {size}\n"
        + r"""
#if NVFP4
constexpr int K = 128 * DEPTH, columns = 2 * WIDTH;
// Align the scale rows for the 256-column B operand on eight columns.
constexpr int scale_stride = WIDTH / 16;
constexpr int b_scale = WIDTH / 32;
static_assert(WIDTH + STAGES * 2 * DEPTH * scale_stride <= columns);
constexpr unsigned types = (1u << 7) | (1u << 10);
#elif BF16
constexpr int K = 32 * DEPTH, columns = WIDTH;
constexpr unsigned types = (1u << 7) | (1u << 10) | (1u << 4);
#else
constexpr int K = 64 * DEPTH, columns = WIDTH;
constexpr unsigned types = 1u << 4;
#endif

struct Stage {
    uint4 a[4 * DEPTH][128];
    uint4 b[4 * DEPTH][WIDTH];
#if NVFP4
    uint2 scale[DEPTH][1 + WIDTH / 128][128];
#endif
};

// A warp reads all four 16-byte vectors of eight rows. Each group of eight
// lanes writes consecutive rows in a single unswizzled K-major panel.
__device__ __forceinline__ void fetch(Stage &s, int i, int steps,
        const uint4 *a, const uint4 *b,
#if NVFP4
        const uint2 *sa, const uint2 *sb,
#endif
        int m, int col) {
    int t = threadIdx.x, vec = (t >> 3) & 3;
    #pragma unroll
    for (int d = 0; d < DEPTH; ++d) {
        if (i < steps) {
            #pragma unroll
            for (int h = 0; h < 1 + WIDTH / 128; ++h) {
                int off = (h - 1) * 128;
                int base = h ? col + off : m;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int r = 32*j + (t >> 5)*8 + (t & 7);
                    int idx = ((base+r)*steps+i)*DEPTH+d;
                    const uint4 *src = (h ? b : a) + idx*4 + vec;
                    uint4 *p = h ? &s.b[4*d+vec][off+r] : &s.a[4*d+vec][r];
                    unsigned dst = __cvta_generic_to_shared(p);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                                 :: "r"(dst), "l"(src) : "memory");
                }
#if NVFP4
                const uint2 *sf = (h ? sb : sa) + ((base+t)*steps+i)*DEPTH+d;
                unsigned dst = __cvta_generic_to_shared(&s.scale[d][h][t]);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"
                             :: "r"(dst), "l"(sf) : "memory");
#endif
            }
        }
        // Empty groups at the tail retain the same wait distance.
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
}

__device__ __forceinline__ void retire(unsigned mba, int slot, unsigned &phases) {
    unsigned done;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; "
                     "selp.u32 %0, 1, 0, p; }" : "=r"(done)
                     : "r"(mba + slot*8), "r"((phases >> slot) & 1u) : "memory");
    } while (!done);
    phases ^= 1u << slot;
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

extern "C" __global__ __launch_bounds__(128)
void selkie_tc_pipe(const uint4 *a, const uint4 *b,
#if NVFP4
                    const uint2 *sa, const uint2 *sb,
#endif
                    float *out, int n) {
    union Scratch {
#if STAGES == 2
        Stage stage[2];
#else
        Stage stage[STAGES];
#endif
        float4 store[128][5];
    };
#if STAGES == 2
    __shared__ Scratch buf;
    constexpr int ahead = 2;
#else
    static_assert(sizeof(Scratch) == SHARED_BYTES);
    extern __shared__ uint4 storage[];
    Scratch &buf = *reinterpret_cast<Scratch *>(storage);
    // Keep one slot for an outstanding MMA while the others are loading.
    constexpr int ahead = STAGES - 1;
#endif
    __shared__ unsigned addr;
    __shared__ unsigned long long mma_done[STAGES];
    int t = threadIdx.x, lane = t & 31;
    unsigned mba = __cvta_generic_to_shared(mma_done);
    if (t < STAGES)
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mba+t*8) : "memory");
    if (t < 32) {
        unsigned p = __cvta_generic_to_shared(&addr);
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                     :: "r"(p), "n"(columns) : "memory");
    }
    __syncthreads();
    unsigned dest = addr, warp = (t >> 5) << 21, phases = 0;
    if (t < 32)
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    constexpr unsigned long long layout = (1ull<<46) | (8ull<<32);
    constexpr unsigned long long layout_a = layout | (128ull<<16);
    constexpr unsigned long long layout_b = layout | (1ull*WIDTH<<16);
    constexpr unsigned id = types | ((WIDTH/8u)<<17) | (8u<<24);
    int rows = n/128, tiles = n/WIDTH, steps = n/K;
    constexpr int group_m = 8;
    for (int tile = blockIdx.x; tile < rows*tiles; tile += gridDim.x) {
        int first = tile / (group_m*tiles) * group_m;
        int height = min(group_m, rows-first);
        int local = tile - first*tiles;
        int m = 128*(first + local%height), col = WIDTH*(local/height);
        #pragma unroll
        for (int i = 0; i < ahead; ++i)
            fetch(buf.stage[i], i, steps, a, b,
#if NVFP4
                  sa, sb,
#endif
                  m, col);
        for (int i = 0; i < steps; ++i) {
            int slot = i % STAGES;
            Stage &s = buf.stage[slot];
#if STAGES == 2
            asm volatile("cp.async.wait_group 1;" ::: "memory");
#else
            asm volatile("cp.async.wait_group %0;" :: "n"((ahead-1)*DEPTH) : "memory");
#endif
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#if NVFP4
            // Replicate each scale vector in the four TMEM subpartitions.
            unsigned sf = dest + WIDTH + slot * (2 * DEPTH * scale_stride);
            #pragma unroll
            for (int h = 0; h < 1 + WIDTH / 128; ++h) {
                unsigned offset = h ? b_scale + (h-1)*4 : 0;
                #pragma unroll
                for (int k = 0; k < 2 * DEPTH; ++k) {
                    const uint2 *p = s.scale[k/2][h] + lane;
                    asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};"
                        :: "r"(sf+warp+scale_stride*k+offset),
                           "r"(k&1 ? p[0].y : p[0].x), "r"(k&1 ? p[32].y : p[32].x),
                           "r"(k&1 ? p[64].y : p[64].x), "r"(k&1 ? p[96].y : p[96].x)
                        : "memory");
                }
            }
            asm volatile("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;"
                         ::: "memory");
            __syncthreads();
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#endif
            if (!t) {
                #pragma unroll
                for (int k = 0; k < 2 * DEPTH; ++k) {
                    auto ad = layout_a | (__cvta_generic_to_shared(s.a[2*k]) >> 4);
                    auto bd = layout_b | (__cvta_generic_to_shared(s.b[2*k]) >> 4);
                    asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0; "
#if NVFP4
                        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X "
                        "[%0], %1, %2, %3, [%5], [%6], p; }"
#elif BF16
                        "tcgen05.mma.cta_group::1.kind::f16 "
                        "[%0], %1, %2, %3, {%5,%5,%5,%5}, p; }"
#else
                        "tcgen05.mma.cta_group::1.kind::f8f6f4 "
                        "[%0], %1, %2, %3, {%5,%5,%5,%5}, p; }"
#endif
                        :: "r"(dest), "l"(ad), "l"(bd), "r"(id), "r"(i|k)
#if NVFP4
                           , "r"(sf+scale_stride*k), "r"(sf+scale_stride*k+b_scale)
#else
                           , "r"(0u)
#endif
                        : "memory");
                }
                asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                             :: "r"(mba+slot*8) : "memory");
            }
            // Only wait when about to overwrite a slot. In the ring, this
            // is the preceding MMA, leaving the new MMA free to overlap.
            int next = i + ahead, refill = next % STAGES;
            if (next < steps && next >= STAGES)
                retire(mba, refill, phases);
            if (i+1 < steps)
                fetch(buf.stage[refill], next, steps, a, b,
#if NVFP4
                      sa, sb,
#endif
                      m, col);
        }
        // Every issued stage still resident must finish before any warp
        // aliases the operand ring for stores. Preserve parity across tiles.
        for (int i = max(0, steps-STAGES); i < steps; ++i)
            retire(mba, i % STAGES, phases);
        // Exchange 16 columns within each warp for contiguous vector stores.
        // The extra float4 per row avoids bank conflicts on write.
        for (int c = 0; c < WIDTH; c += 16) {
            float v[16];
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                         "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                         "tcgen05.wait::ld.sync.aligned;"
                         : "=f"(v[0]),"=f"(v[1]),"=f"(v[2]),"=f"(v[3]),
                           "=f"(v[4]),"=f"(v[5]),"=f"(v[6]),"=f"(v[7]),
                           "=f"(v[8]),"=f"(v[9]),"=f"(v[10]),"=f"(v[11]),
                           "=f"(v[12]),"=f"(v[13]),"=f"(v[14]),"=f"(v[15])
                         : "r"(dest+warp+c) : "memory");
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                buf.store[t][j] = make_float4(v[4*j], v[4*j+1], v[4*j+2], v[4*j+3]);
            __syncwarp();
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int row = t-lane + 8*j + lane/4;
                reinterpret_cast<float4*>(out+(m+row)*n+col+c)[lane%4] = buf.store[row][lane%4];
            }
            __syncwarp();
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
    }
    if (t < 32)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                     :: "r"(dest), "n"(columns) : "memory");
}
"""
    )


def tma_config(codec, n, sms):
    """Persistent CTAs with 128-byte K-major tiles and a separate store warpgroup."""
    tensor_config(codec, n)
    if n == 512:
        return 3, 128, 2, min(sms, 16)
    return 4, 256, 2, sms


def tma_variant(codec, n):
    """Number of cooperating CTAs, early accumulator release and direct stores."""
    tensor_config(codec, n)
    return 1, n > 512 or codec != "nvfp4", n > 512


def tma_smem(codec, stages, width, depth, group=1, early=False, direct=False):
    """Operands and epilogue are live concurrently."""
    if group not in (1, 2) or (group == 2 and width != 256):
        raise ValueError("paired CTAs require a 256-column tile")
    size = tensor_smem(codec, stages, width, depth)
    # Both CTAs need all B scales, but each reads only half of B.
    if group == 2:
        size -= stages * 128 * depth * 64
    if not direct:
        size += (width if early else 128) * 5 * 16
    return size


def tensor_map_swizzle(box_bytes, box_rows, mode):
    """Match the K-major tensor map's 16-byte atom and swizzle mode."""
    if box_rows not in (128, 256) or (box_bytes, mode) not in ((64, 2), (128, 3)):
        raise ValueError("invalid tensor map box or swizzle mode")
    swizzle = Swizzle.from_cute(mode, 4, 3)
    swizzle.validate_atom_bits(128)
    return swizzle


def tma_source(codec, stages=4, width=128, depth=2, group=1, early=False, direct=False):
    """Launch 64 producer/MMA threads and 128 or 256 epilogue threads.

    Both operands have [n, row_bytes] storage with 64B or 128B TMA swizzle.
    Pack each NVFP4 scale matrix as [n/128, n/64, 32, 4, 4] in bytes.
    The last axes hold lane, row quartet member, and K group within an MMA.
    """
    shared = tma_smem(codec, stages, width, depth, group, early, direct)
    check_b300_smem_bounds(shared)
    if codec == "nvfp4":
        check_b300_tmem_bounds(2 if width == 128 else 1, width, stages, depth)
    for rows in (128, width // group):
        tensor_map_swizzle(64 * depth, rows, 3 if depth == 2 else 2)
    load = 128 if early else 16
    registers = ",".join(f"%{i}" for i in range(load))
    outputs = ",".join(f'"=f"(v[{i}])' for i in range(load))
    return (
        f"#define {codec.upper()} 1\n"
        f"#define STAGES {stages}\n#define WIDTH {width}\n#define DEPTH {depth}\n"
        f"#define SHARED_BYTES {shared}\n"
        f"#define GROUP {group}\n#define EARLY {int(early)}\n#define DIRECT {int(direct)}\n"
        f'#define MMA_GROUP "cta_group::{group}"\n'
        f'#define LOAD "tcgen05.ld.sync.aligned.32x32b.x{load}.b32 '
        f'{{{registers}}}, [%{load}];"\n#define OUTPUTS {outputs}\n'
        + r"""
using U64 = unsigned long long;
struct alignas(128) TensorMap { U64 opaque[16]; };
constexpr int bytes_k = 64 * DEPTH, mmas = 2 * DEPTH;
constexpr int readers = EARLY ? WIDTH : 128, chunk = EARLY ? 128 : 16;
#if NVFP4
constexpr int K = 128 * DEPTH, accumulators = WIDTH == 128 ? 2 : 1;
constexpr int sf_stride = WIDTH / 16, b_scale = WIDTH / 32;
constexpr unsigned types = (1u << 7) | (1u << 10);
static_assert(accumulators * WIDTH + STAGES * mmas * sf_stride <= 512);
#elif BF16
constexpr int K = 32 * DEPTH, accumulators = 2;
constexpr unsigned types = (1u << 7) | (1u << 10) | (1u << 4);
#else
constexpr int K = 64 * DEPTH, accumulators = 2;
constexpr unsigned types = 1u << 4;
#endif
constexpr unsigned id = types | ((WIDTH/8u)<<17) | ((8u*GROUP)<<24);
#if NVFP4
constexpr int columns = 512;
// Convert both row-major scale matrices in one launch. Each 32-bit value
// holds the four adjacent scale bytes consumed by one 64-element MMA.
extern "C" __global__ void selkie_pack_scales(
        const unsigned *a, const unsigned *b, uint4 *sa, uint4 *sb, int n) {
    __shared__ unsigned tile[4][32][33];
    int cols=n/64, first=blockIdx.y*32, width=min(32,cols-first);
    auto src=(blockIdx.z ? b : a)+blockIdx.x*128*cols;
    auto dst=(blockIdx.z ? sb : sa)+(blockIdx.x*cols+first)*32;
    for (int i=threadIdx.x; i<width*32; i+=blockDim.x) {
        int row=i/width, col=i%width;
        #pragma unroll
        for(int h=0;h<4;++h)
            tile[h][row][col]=src[(h*32+row)*cols+first+col];
    }
    __syncthreads();
    for (int i=threadIdx.x; i<width*32; i+=blockDim.x) {
        int row=i%32, col=i/32;
        dst[i]=make_uint4(tile[0][row][col], tile[1][row][col],
                          tile[2][row][col], tile[3][row][col]);
    }
}
#else
constexpr int columns = accumulators * WIDTH;
#endif
// K-major, 16-byte atoms. The swizzle pattern repeats every eight rows.
constexpr U64 layout = (1ull<<46) | (1ull<<16) | (U64(bytes_k/2)<<32)
                     | ((DEPTH == 2 ? 2ull : 4ull)<<61);
struct Stage {
    unsigned char a[128][bytes_k], b[WIDTH/GROUP][bytes_k];
#if NVFP4
    unsigned char scales[1 + WIDTH/128][mmas][512];
#endif
};
struct Storage {
    Stage stage[STAGES];
#if !DIRECT
    float4 store[readers][5];
#endif
};
static_assert(sizeof(Storage) == SHARED_BYTES);

__device__ __forceinline__ void wait_phase(unsigned barrier, unsigned phase) {
    unsigned done;
#if GROUP == 2
    unsigned long long start = clock64();
#endif
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; "
                     "selp.u32 %0, 1, 0, p; }" : "=r"(done)
                     : "r"(barrier), "r"(phase) : "memory");
#if GROUP == 2
        // Fail the launch on a stalled peer, never reuse an unfinished stage.
        if (!done && clock64()-start > 500000000ull) asm volatile("trap;");
#endif
    } while (!done);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void copy_tile(void *p, const TensorMap *map,
                                          int x, int y, unsigned ready) {
    unsigned dst = __cvta_generic_to_shared(p);
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];" :: "r"(dst), "l"(map),
                 "r"(x), "r"(y), "r"(ready) : "memory");
}

__device__ __forceinline__ void commit_mma(unsigned barrier) {
#if GROUP == 2
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster."
                 "multicast::cluster.b64 [%0], %1;"
                 :: "r"(barrier), "h"((unsigned short)3) : "memory");
#else
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(barrier) : "memory");
#endif
}

__device__ __forceinline__ void arrive_leader(unsigned bar) {
#if GROUP == 2
    unsigned peer;
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(peer) : "r"(bar));
    asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"
                 :: "r"(peer) : "memory");
#else
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
#endif
}

extern "C" __global__ __launch_bounds__(readers+64) void
#if GROUP == 2
__cluster_dims__(2,1,1)
#endif
selkie_tc_tma(const __grid_constant__ TensorMap a, const __grid_constant__ TensorMap b,
#if NVFP4
                   const unsigned char *sa, const unsigned char *sb,
#endif
                   float *out, int n) {
    extern __shared__ __align__(1024) unsigned char storage[];
    Storage &buf = *reinterpret_cast<Storage *>(storage);
    __shared__ unsigned addr;
    __shared__ U64 barriers[2 * STAGES + 2 * accumulators];
    unsigned full = __cvta_generic_to_shared(barriers);
    unsigned empty = full + 8*STAGES, ready = empty + 8*STAGES;
    unsigned free_acc = ready + 8*accumulators;
    int t = threadIdx.x, lane = t & 31;
    int rank = blockIdx.x % GROUP;
    if (t < 2 * STAGES + 2 * accumulators) {
        unsigned count = t >= 2 * STAGES + accumulators ? GROUP * readers/32 : 1;
        if (t < STAGES && !rank) count = GROUP;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                     :: "r"(full+t*8), "r"(count) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#if GROUP == 2
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
    }
#if GROUP == 2
    asm volatile("barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::: "memory");
#endif
    if (t >= readers+32) {
        unsigned p = __cvta_generic_to_shared(&addr);
        asm volatile("tcgen05.alloc." MMA_GROUP ".sync.aligned.shared::cta.b32 [%0], %1;"
                     :: "r"(p), "n"(columns) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit." MMA_GROUP ".sync.aligned;" ::: "memory");
    }
    __syncthreads();
    unsigned dest = addr;
    int rows = n/(128*GROUP), tiles = n/WIDTH, steps = n/K;
    // Ring positions continue across tile boundaries, even for partial laps.
    int slot = 0, iter = 0;
    unsigned phase = 0;
    for (int tile = blockIdx.x/GROUP; tile < rows*tiles; tile += gridDim.x/GROUP, ++iter) {
        int first = tile / (8*tiles) * 8;
        int local = tile - first*tiles, height = min(8, rows-first);
        int m = 128*(GROUP*(first + local%height) + rank), col = WIDTH*(local/height);
        int ab = iter % accumulators;
        unsigned acc = dest + ab*WIDTH, parity = (iter / accumulators) & 1;
        if (t == readers) {
            // One producer issues both operands and all scales per CTA.
            for (int i = 0; i < steps; ++i) {
                if (iter*steps+i >= STAGES)
                    wait_phase(empty+8*slot, phase^1u);
                Stage &s = buf.stage[slot];
                unsigned bar = full+8*slot;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(bar), "n"(sizeof(Stage)) : "memory");
                copy_tile(s.a, &a, i*bytes_k, m, bar);
                copy_tile(s.b, &b, i*bytes_k, col+rank*(WIDTH/GROUP), bar);
#if NVFP4
                #pragma unroll
                for (int h = 0; h < 1 + WIDTH/128; ++h) {
                    int group = h ? col/128+h-1 : m/128;
                    auto src = (h ? sb : sa) + (group*steps+i)*mmas*512;
                    unsigned dst = __cvta_generic_to_shared(s.scales[h]);
                    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                                 "[%0], [%1], %2, [%3];" :: "r"(dst), "l"(src),
                                 "n"(mmas*512), "r"(bar) : "memory");
                }
#endif
                if (++slot == STAGES) { slot = 0; phase ^= 1; }
            }
        } else if (t == readers+32 && rank) {
            // Only the leader issues MMA. Forward the peer's local TMA
            // completion before the leader reads either half of the stage.
            for (int i = 0; i < steps; ++i) {
                wait_phase(full+8*slot, phase);
                arrive_leader(full+8*slot);
                if (++slot == STAGES) { slot = 0; phase ^= 1; }
            }
        } else if (t == readers+32) {
            if (iter >= accumulators)
                wait_phase(free_acc+8*ab, parity^1u);
            for (int i = 0; i < steps; ++i) {
                Stage &s = buf.stage[slot];
                wait_phase(full+8*slot, phase);
                #pragma unroll
                for (int k = 0; k < mmas; ++k) {
                    U64 ad = layout | (__cvta_generic_to_shared(&s.a[0][k*32]) >> 4);
                    U64 bd = layout | (__cvta_generic_to_shared(&s.b[0][k*32]) >> 4);
#if NVFP4
                    unsigned sf = dest + accumulators*WIDTH + (slot*mmas+k)*sf_stride;
                    #pragma unroll
                    for (int h = 0; h < 1 + WIDTH/128; ++h) {
                        unsigned off = h ? b_scale + 4*(h-1) : 0;
                        U64 sd = (1ull<<46) | (8ull<<32) | (1ull<<16)
                               | (__cvta_generic_to_shared(s.scales[h][k]) >> 4);
                        asm volatile("tcgen05.cp." MMA_GROUP ".32x128b.warpx4 [%0], %1;"
                                     :: "r"(sf+off), "l"(sd) : "memory");
                    }
#endif
                    asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0; "
#if NVFP4
                        "tcgen05.mma." MMA_GROUP ".kind::mxf4nvf4.block_scale.scale_vec::4X "
                        "[%0], %1, %2, %3, [%5], [%6], p; }"
#elif BF16
                        "tcgen05.mma." MMA_GROUP ".kind::f16 "
#else
                        "tcgen05.mma." MMA_GROUP ".kind::f8f6f4 "
#endif
#if !NVFP4 && GROUP == 2
                        "[%0], %1, %2, %3, {%5,%5,%5,%5,%5,%5,%5,%5}, p; }"
#elif !NVFP4
                        "[%0], %1, %2, %3, {%5,%5,%5,%5}, p; }"
#endif
                        :: "r"(acc), "l"(ad), "l"(bd), "r"(id), "r"(i|k)
#if NVFP4
                           , "r"(sf), "r"(sf+b_scale)
#else
                           , "r"(0u)
#endif
                        : "memory");
                }
                commit_mma(empty+8*slot);
                if (++slot == STAGES) { slot = 0; phase ^= 1; }
            }
            commit_mma(ready+8*ab);
        } else if (t < readers) {
            wait_phase(ready+8*ab, parity);
            unsigned warp = ((t & 127) >> 5) << 21;
            for (int c = t & 128; c < WIDTH; c += chunk * (readers/128)) {
                float v[chunk];
                asm volatile(LOAD "tcgen05.wait::ld.sync.aligned;"
                             : OUTPUTS : "r"(acc+warp+c) : "memory");
#if EARLY
                // Each warpgroup now holds all 128 of its columns. The next
                // tile may reuse TMEM while we exchange and store registers.
                asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
                __syncwarp();
                if (!lane) arrive_leader(free_acc+8*ab);
#endif
#if DIRECT
                #pragma unroll
                for (int j = 0; j < chunk; j += 8) {
                    float *p = out + (m+(t & 127))*n + col+c+j;
                    asm volatile("st.global.v8.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                                 :: "l"(p), "f"(v[j]), "f"(v[j+1]), "f"(v[j+2]),
                                    "f"(v[j+3]), "f"(v[j+4]), "f"(v[j+5]),
                                    "f"(v[j+6]), "f"(v[j+7]) : "memory");
                }
#else
                #pragma unroll
                for (int h = 0; h < chunk; h += 16) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        buf.store[t][j] = make_float4(v[h+4*j],v[h+4*j+1],v[h+4*j+2],v[h+4*j+3]);
                    __syncwarp();
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int r = t-lane + 8*j + lane/4;
                        reinterpret_cast<float4*>(out+(m+(r & 127))*n+col+c+h)[lane%4] =
                            buf.store[r][lane%4];
                    }
                    __syncwarp();
                }
#endif
            }
#if !EARLY
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            __syncwarp();
            if (!lane) arrive_leader(free_acc+8*ab);
#endif
        }
    }
    __syncthreads();
#if GROUP == 2
    asm volatile("barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::: "memory");
#endif
    if (t >= readers+32)
        asm volatile("tcgen05.dealloc." MMA_GROUP ".sync.aligned.b32 %0, %1;"
                     :: "r"(dest), "n"(columns) : "memory");
}
"""
    )


def stream_config(rows, n, k):
    if k % 256 or n % 4:
        return None
    if k % 512:
        if k == 256 and n == 8192:
            return (1, "plain", 8) if rows == 1 else (1, "evict", 4)
        return 1, "cs" if rows == 4 else "evict", 2
    if rows >= 5:
        if n == 256 and k == 8192:
            return 4, "evict", 2
        return (1, "cs", 4) if k >= 14336 else (1, "evict", 2)
    if rows == 1:
        if n >= 14336:
            return 2, "cs", 8
        if k == 4096:
            return 2, "evict", 4
        return 2, "cs", 8 if n == 256 else 4 if k == 2048 else 2
    if n == 256 and k == 8192:
        return 2, "evict", 4
    return 2, ("evict" if n >= 14336 or k == 2048 else "cs"), 2


def panel_plan(rows, n, k):
    """Measured arithmetic, ILP, load hint, warp columns, warps and K splits."""
    # Reassociation passes the isolated FP64 check but changes downstream
    # logits across the stack. Restrict it to the terminal vocabulary matrix.
    if (n, k) == (128256, 4096):
        if rows == 1:
            return "fp32", 1, "plain", 8, 2, 1
        if rows == 4:
            return "tf32x2", 4, "cs", 16, 4, 1
    config = stream_config(rows, n, k)
    if config:
        i, h, w = config
        return "stream", i, h, 4, w, 1


def panel_config(rows, n, k):
    plan = panel_plan(rows, n, k)
    if plan:
        return plan[1], plan[2], plan[4]


def expert_config(m, f):
    """Eight columns won at the observed four-row fanouts of 28 and 12."""
    if f == 512:
        return "evict", 2
    return ("cs", 2) if m == 1 else ("evict", 4)


def _numpy_weights(weights):
    return tuple(np.ascontiguousarray(x.detach().cpu().numpy() if hasattr(x, "detach") else x)
                 for x in weights)


def _packed_like(original, *arrays):
    packed = tuple(np.ascontiguousarray(a) for a in arrays)
    # Preserve the caller's existing tensor ABI and device at the boundary.
    if type(original).__module__.partition(".")[0] == "torch":
        return tuple(sys.modules["torch"].from_numpy(a).to(original.device) for a in packed)
    return packed


def _panel_words(weights):
    codes, scale, bias = _numpy_weights(weights)
    n, g = scale.shape
    if (codes.dtype not in (np.uint8, np.uint32, np.int32) or codes.nbytes != n*g*32
            or bias.shape != scale.shape or scale.dtype != np.float16 or bias.dtype != scale.dtype):
        raise ValueError("expected Q4 words and FP16 scale/bias pairs")
    pairs = np.stack((scale, bias), -1).view(np.int32).reshape(n, g)
    return codes.view(np.int32).reshape(n, g*8), pairs


def pack_panel(weights):
    """Immutable device layout [N/4,K/8,4] with one half2 per group."""
    return _packed_like(weights[0], *(a.reshape(-1, 4, a.shape[1]).swapaxes(1, 2)
                                     for a in _panel_words(weights)))


_Q4_UNPACK = r"""
// Extract the two nibbles of a byte without integer-to-float conversions.
// The low 8 bits of this float's mantissa have unit spacing. Leave the
// high nibble in place and scale by 1/16 (exact for every FP16 scale).
__device__ __forceinline__ float q4_digit(unsigned byte, unsigned mask) {
    unsigned bits;
    // (byte & mask) | 0x4b000000. Keep the shared mask in a register.
    asm("lop3.b32 %0,%1,%2,0x4b000000,0xea;" : "=r"(bits) : "r"(byte), "r"(mask));
    return __uint_as_float(bits) - 8388608.f;
}
"""


def panel_source(rows, ilp=2, hint="plain", *, arch="sm103"):
    """K divisible by 256*ilp. X alignment is 16 bytes on Ada, 32 on SM103."""
    from . import emit

    if arch not in ("sm89", "sm103") or rows not in range(1, 9) or ilp not in (1, 2, 4):
        raise ValueError("invalid panel tile")
    cache = {"plain": "", "cs": ".cs", "evict": ".L1::evict_first"}[hint]
    activation = "a.lo=x[0]; a.hi=x[1];"
    if arch == "sm103" and rows < 4:
        activation = r"""
        asm("ld.global.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=f"(a.lo.x), "=f"(a.lo.y), "=f"(a.lo.z), "=f"(a.lo.w),
              "=f"(a.hi.x), "=f"(a.hi.y), "=f"(a.hi.z), "=f"(a.hi.w)
            : "l"(x));
"""
    return emit._source(
        arch,
        False,
        f"constexpr int R={rows}, I={ilp};\n"
        + _Q4_UNPACK
        + r"""
struct Q4Activation { float4 lo, hi; };
__device__ __forceinline__ Q4Activation q4_activation(const float4* x) {
    Q4Activation a;
    @activation
    return a;
}
extern "C" __global__ void selkie_q4_panel(const float4* __restrict__ x,
        const uint4* __restrict__ weights,const unsigned* __restrict__ meta,
        float* out,unsigned N,unsigned K) {
    unsigned t=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned lane=t&31, panel=t/32, m=blockIdx.y*R;
    if(panel>=N/4) return;
    float sums[R][4]={};
    for(unsigned k=0;k<K/8;k+=32*I) {
        uint4 codes[I], sb[I];
        #pragma unroll
        for(int i=0;i<I;++i) {
            unsigned j=k+32*i;
            auto p=weights+size_t(panel)*(K/8)+j+lane;
            asm("ld.global@cache.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(codes[i].x),"=r"(codes[i].y),"=r"(codes[i].z),"=r"(codes[i].w)
                : "l"(p));
            // Eight lanes share each naturally aligned group of four affine pairs.
            sb[i]=reinterpret_cast<const uint4*>(meta)[size_t(panel)*(K/64)+(j+lane)/8];
        }
        #pragma unroll
        for(int i=0;i<I;++i) {
            Q4Activation a[R];
            #pragma unroll
            for(int r=0;r<R;++r)
                a[r]=q4_activation(x+(m+r)*(K/4)+2*(k+32*i+lane));
            uint4 v=codes[i];
            unsigned words[4]={v.x,v.y,v.z,v.w};
            #pragma unroll
            for(int c=0;c<4;++c) {
                unsigned b=c==0 ? sb[i].x : c==1 ? sb[i].y : c==2 ? sb[i].z : sb[i].w;
                float sc=float(__ushort_as_half(b)), bi=float(__ushort_as_half(b>>16));
                float val[8];
                #pragma unroll
                for(int j=0;j<4;++j) {
                    unsigned byte=words[c]>>(8*j);
                    val[2*j]=fmaf(q4_digit(byte,15),sc,bi);
                    val[2*j+1]=fmaf(q4_digit(byte,240),sc*0.0625f,bi);
                }
                #pragma unroll
                for(int r=0;r<R;++r) {
                    float s=sums[r][c];
                    s=fmaf(a[r].lo.x,val[0],s); s=fmaf(a[r].lo.y,val[1],s);
                    s=fmaf(a[r].lo.z,val[2],s); s=fmaf(a[r].lo.w,val[3],s);
                    s=fmaf(a[r].hi.x,val[4],s); s=fmaf(a[r].hi.y,val[5],s);
                    s=fmaf(a[r].hi.z,val[6],s); s=fmaf(a[r].hi.w,val[7],s);
                    sums[r][c]=s;
                }
            }
        }
    }
    #pragma unroll
    for(int r=0;r<R;++r) {
        float4 y;
        y.x=selkie_warp_sum(sums[r][0]); y.y=selkie_warp_sum(sums[r][1]);
        y.z=selkie_warp_sum(sums[r][2]); y.w=selkie_warp_sum(sums[r][3]);
        if(!lane) reinterpret_cast<float4*>(out)[size_t(m+r)*(N/4)+panel]=y;
    }
}
""".replace("@cache", cache).replace("@activation", activation),
    )


def pack_mma_panel(weights):
    """Place both K halves of two eight-channel fragments in one uint4 per lane."""
    codes, pairs = _panel_words(weights)
    n, g = pairs.shape
    data = codes.reshape(n // 16, 2, 8, g, 2, 4)
    params = pairs.reshape(n // 16, 2, 8, g)
    return _packed_like(weights[0], data.transpose(0, 3, 2, 5, 4, 1), params.transpose(0, 3, 2, 1))


_PACK_TF32 = r"""
// Each warp forms both rounded terms of the four-row B fragment once
// per group of 64. A trailing float4 holds the four row sums.
extern "C" __global__ void selkie_pack_tf32(const float4* x, uint4* out, int K) {
    int lane=threadIdx.x, g=lane/4, t=lane%4, group=blockIdx.x;
    auto p=x+(g&3)*(K/4)+group*16+2*t;
    float total=0.f;
    #pragma unroll
    for(int h=0;h<4;++h) {
        float4 v=p[8*(h/2)+(h&1)];
        total+=(v.x+v.y)+(v.z+v.w);
        float a[4]={v.x,v.y,v.z,v.w};
        unsigned b[4];
        #pragma unroll
        for(int j=0;j<4;++j) {
            unsigned hi;
            asm("cvt.rna.tf32.f32 %0,%1;" : "=r"(hi) : "f"(a[j]));
            if (g>=4) {
                float rem=a[j]-__uint_as_float(hi&0xffffe000u);
                asm("cvt.rna.tf32.f32 %0,%1;" : "=r"(hi) : "f"(rem));
            }
            b[j]=hi;
        }
        out[group*128+h*32+lane]=make_uint4(b[0],b[1],b[2],b[3]);
    }
    total+=__shfl_xor_sync(0xffffffff,total,2,4);
    total+=__shfl_xor_sync(0xffffffff,total,1,4);
    if(g<4 && !t) reinterpret_cast<float*>(out+K*2)[4*group+g]=total;
}
"""


def factored_panel_source(rows, ilp=2, hint="plain", columns=4, split=False, mma=False):
    """Use pack_panel for FP32 or pack_mma_panel and selkie_pack_tf32 for MMA.

    With split, all warps of a CTA share those outputs and partition K.
    K must be divisible by (64 for MMA, otherwise 256) * ilp * splits.
    N must be divisible by both 4 and columns. Use at most eight warps.
    """
    from . import emit

    if rows not in (1, 4) or ilp not in (1, 2, 4):
        raise ValueError("invalid factored Q4 tile")
    if (mma and (rows, columns) != (4, 16)) or (not mma and columns not in (2, 4, 8)):
        raise ValueError("invalid factored Q4 columns")
    if hint not in ("plain", "cs", "evict"):
        raise ValueError("invalid weight cache policy")
    cache = {"plain": "", "cs": ".cs", "evict": ".L1::evict_first"}[hint]
    body = _FACTORED_TF32 if mma else _FACTORED_FP32
    return emit._source(
        "sm103",
        False,
        f"constexpr int R={rows}, I={ilp}, C={columns};\n"
        f"constexpr bool Split={int(split)};\n"
        + _Q4_UNPACK
        + (_PACK_TF32 if mma else "")
        + r"""
extern "C" __global__ void selkie_q4_panel(const float4* __restrict__ x,
        const unsigned* __restrict__ weights, const unsigned* __restrict__ meta,
        float* out, unsigned N, unsigned K) {
    unsigned warp=threadIdx.x/32, lane=threadIdx.x%32;
    unsigned stride=Split ? blockDim.x/32 : 1;
    unsigned col=C*(Split ? blockIdx.x : blockIdx.x*(blockDim.x/32)+warp);
    if (col>=N) return;
    x+=blockIdx.y*R*(K/4);
    out+=blockIdx.y*R*N+col;
    __shared__ float part[Split ? 8*R*C : 1];
"""
        + body.replace("@cache", cache)
        + r"""
    if constexpr (Split) {
        __syncthreads();
        unsigned t=threadIdx.x;
        if (t<R*C) {
            float s=part[t];
            for (unsigned w=1;w<stride;++w) s+=part[w*R*C+t];
            out[(t/C)*N+t%C]=s;
        }
    }
}
""",
    )


_FACTORED_FP32 = r"""
    float acc[R][C]={};
    for (unsigned base=Split ? warp*32 : 0;base<K/8;base+=32*I*stride) {
        unsigned words[I][C], pairs[I][C];
        #pragma unroll
        for (int i=0;i<I;++i) {
            unsigned k=base+i*32*stride+lane;
            #pragma unroll
            for (int j=0;j<C;j+=4) {
                unsigned c=col+j;
                size_t start=size_t(c/4)*(K/8);
                const unsigned* p=weights+4*(start+k)+(c&3);
                const unsigned* q=meta+4*((start+k)/8)+(c&3);
                if constexpr (C==2) {
                    asm("ld.global@cache.v2.u32 {%0,%1}, [%2];"
                        : "=r"(words[i][0]),"=r"(words[i][1]) : "l"(p));
                    uint2 b=*reinterpret_cast<const uint2*>(q);
                    pairs[i][0]=b.x; pairs[i][1]=b.y;
                } else {
                    asm("ld.global@cache.v4.u32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(words[i][j]),"=r"(words[i][j+1]),
                          "=r"(words[i][j+2]),"=r"(words[i][j+3]) : "l"(p));
                    uint4 b=*reinterpret_cast<const uint4*>(q);
                    pairs[i][j]=b.x; pairs[i][j+1]=b.y;
                    pairs[i][j+2]=b.z; pairs[i][j+3]=b.w;
                }
            }
        }
        #pragma unroll
        for (int i=0;i<I;++i) {
            float a[R][8], total[R];
            #pragma unroll
            for (int r=0;r<R;++r) {
                auto p=x+r*(K/4)+2*(base+i*32*stride+lane);
                float4 u=p[0], v=p[1];
                // Fold the high digit's /16 into X once for all columns.
                a[r][0]=u.x; a[r][1]=u.y*0.0625f; a[r][2]=u.z; a[r][3]=u.w*0.0625f;
                a[r][4]=v.x; a[r][5]=v.y*0.0625f; a[r][6]=v.z; a[r][7]=v.w*0.0625f;
                total[r]=((u.x+u.y)+(u.z+u.w))+((v.x+v.y)+(v.z+v.w));
            }
            #pragma unroll
            for (int c=0;c<C;++c) {
                unsigned b=pairs[i][c];
                float sc=float(__ushort_as_half(b)), bi=float(__ushort_as_half(b>>16));
                float dot[R]={};
                #pragma unroll
                for (int j=0;j<4;++j) {
                    unsigned byte=words[i][c]>>(8*j);
                    float lo=q4_digit(byte,15), hi=q4_digit(byte,240);
                    #pragma unroll
                    for (int r=0;r<R;++r)
                        dot[r]=fmaf(a[r][2*j+1],hi,fmaf(a[r][2*j],lo,dot[r]));
                }
                #pragma unroll
                for (int r=0;r<R;++r)
                    acc[r][c]=fmaf(sc,dot[r],fmaf(bi,total[r],acc[r][c]));
            }
        }
    }
    #pragma unroll
    for (int r=0;r<R;++r) {
        #pragma unroll
        for (int c=0;c<C;++c) {
            float s=selkie_warp_sum(acc[r][c]);
            if (!lane) {
                if constexpr (Split) part[(warp*R+r)*C+c]=s;
                else out[r*N+c]=s;
            }
        }
    }
"""


_FACTORED_TF32 = r"""
    // A holds 16 integer weight rows. B columns 0..3 hold rounded X and
    // columns 4..7 the rounded residual. Both halves accumulate in FP32.
    unsigned g=lane/4, t=lane%4;
    float sums[4]={};
    for (unsigned base=Split ? warp : 0;base<K/64;base+=I*stride) {
        #pragma unroll
        for (int i=0;i<I;++i) {
            unsigned group=base+i*stride;
            unsigned words[4];
            size_t panel=size_t(col/16)*(K/64)+group;
            auto data=reinterpret_cast<const uint4*>(weights)+panel*32+lane;
            asm("ld.global@cache.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(words[0]),"=r"(words[1]),"=r"(words[2]),"=r"(words[3]) : "l"(data));
            uint2 pair=reinterpret_cast<const uint2*>(meta)[8*panel+g];
            unsigned sb[2]={pair.x,pair.y};
            auto p=reinterpret_cast<const uint4*>(x)+group*128+lane;
            float4 totals=x[2*K+group];
            float dot[4]={};
            // The eight K positions of each MMA take the same digit of
            // eight different words. A and B use the same permutation.
            #pragma unroll
            for (int half=0;half<2;++half) {
                uint4 u=p[32*half], v=p[64+32*half];
                unsigned a[2][4]={{u.x,u.y,u.z,u.w},{v.x,v.y,v.z,v.w}};
                #pragma unroll
                for (int j=0;j<4;++j) {
                    unsigned b[2]={a[0][j],a[1][j]};
                    unsigned q[4];
                    #pragma unroll
                    for (int h=0;h<4;++h)
                        q[h]=__float_as_uint(q4_digit(words[h]>>(16*half+4*j),15));
                    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(dot[0]),"+f"(dot[1]),"+f"(dot[2]),"+f"(dot[3])
                        : "r"(q[0]),"r"(q[1]),"r"(q[2]),"r"(q[3]),"r"(b[0]),"r"(b[1]));
                }
            }
            #pragma unroll
            for (int j=0;j<2;++j) {
                float xs=t==0 ? (j ? totals.y : totals.x) : (j ? totals.w : totals.z);
                #pragma unroll
                for (int h=0;h<2;++h) {
                    float sc=float(__ushort_as_half(sb[h])), bi=float(__ushort_as_half(sb[h]>>16));
                    int d=2*h+j;
                    float s=t<2 ? fmaf(bi,xs,sums[d]) : sums[d];
                    sums[d]=fmaf(sc,dot[d],s);
                }
            }
        }
    }
    #pragma unroll
    for (int d=0;d<4;++d) {
        float s=sums[d]+__shfl_xor_sync(0xffffffff,sums[d],2,4);
        if (t<2) {
            unsigned r=2*t+d%2, c=g+8*(d/2);
            if constexpr (Split) part[(warp*R+r)*C+c]=s;
            else out[r*N+c]=s;
        }
    }
"""


def q4_config(m, n, k):
    """Lanes per row, weight vectors in flight, cache policy, warps, K splits."""
    if n == 256 and k == 8192:
        return {1: (8, 2, "plain", 8, 8), 4: (32, 4, "evict", 2, 1)}.get(
            m, (16, 4, "cs", 2, 1)
        )
    if k <= 512:
        return 8, 2, "evict" if m == 1 else "cs", 2, 1
    if m >= 5:
        return (8, 4, "evict", 4, 1) if k >= 4096 else (8, 4, "plain", 2, 1)
    return 16, 4 if m == 1 else 2, "cs", 2, 1


def q4_grid(m, n, rows, lanes, warps, splits):
    groups = 32 // lanes
    return (
        (n + groups * (warps // splits) - 1) // (groups * (warps // splits)),
        m // rows,
    )


def q4_dense_source(
    rows=8, lanes=8, ilp=2, hint="plain", *, aligned=False, split=False
):
    """One uint4 per lane per strip. Four independent partials per token.

    The 8-lane case preserves the scalar tree by reducing virtual lanes
    16, 8, 4 across threads and then 2, 1 within a register quartet.
    """
    from . import emit

    if rows not in range(1, 9) or lanes not in (8, 16, 32) or ilp not in (1, 2, 4):
        raise ValueError("invalid dense Q4 geometry")
    if hint not in ("plain", "cs", "evict"):
        raise ValueError("invalid weight cache policy")
    load = {"plain": "", "cs": ".cs", "evict": ".L1::evict_first"}[hint]
    return emit._source(
        "sm103",
        False,
        f"""
constexpr int R={rows}, L={lanes}, I={ilp};
constexpr bool Full={int(aligned)}, Split={int(split)};
"""
        + r"""
extern "C" __global__ void selkie_pack_x(const float4 *x, float4 *out, int K, int M) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<M*(K/4)) {
        int t=i%(K/4);
        out[i-t+(t&7)*(K/32)+t/8]=x[i];
    }
}

extern "C" __global__ void selkie_q4_dense(const float4* __restrict__ x,
        const uint4* __restrict__ codes, const __half* __restrict__ scale,
        const __half* __restrict__ bias, float* out, int N, int K) {
    int t=threadIdx.x, warp=t/32, lane=t%L;
    constexpr int G=32/L;
    int w=Split ? blockIdx.x : blockIdx.x*(blockDim.x/32)+warp;
    if (w*G>=N) return;
    int m=blockIdx.y*R, n=w*G+(t%32)/L;
    int stride=Split ? blockDim.x/32 : 1;
    float sums[R][4]={};
    int vectors=K/32;
    for (int k=(Split ? warp : 0)*L; k<vectors; k+=stride*L*I) {
        uint4 raw[I]={};
        unsigned meta[I]={};
        #pragma unroll
        for (int i=0;i<I;++i) {
            int j=k+i*stride*L+lane;
            if (Full || (j<vectors && n<N)) {
                auto ptr=codes+size_t(n)*vectors+j;
                asm("ld.global@cache.v4.u32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(raw[i].x),"=r"(raw[i].y),"=r"(raw[i].z),"=r"(raw[i].w)
                    : "l"(ptr));
                if (!(lane&1)) {
                    size_t g=(size_t(n)*vectors+j)/2;
                    meta[i]=unsigned(__half_as_ushort(scale[g])) |
                              (unsigned(__half_as_ushort(bias[g]))<<16);
                }
            }
        }
        #pragma unroll
        for (int i=0;i<I;++i) {
            int j=k+i*stride*L+lane;
            unsigned v=__shfl_sync(0xffffffff,meta[i],lane&~1,L);
            float sc=float(__ushort_as_half(v)), bi=float(__ushort_as_half(v>>16));
            unsigned words[4]={raw[i].x,raw[i].y,raw[i].z,raw[i].w};
            #pragma unroll
            for (int h=0;h<4;++h) {
                float val[8];
                #pragma unroll
                for (int p=0;p<8;++p) {
                    unsigned nib=(words[h]>>(4*p))&15u;
                    float q=__uint_as_float(0x4b000000u|nib)-8388608.f;
                    val[p]=fmaf(q,sc,bi);
                }
                #pragma unroll
                for (int r=0;r<R;++r) {
                    int a=((m+r)*8+2*h)*vectors+j;
                    float4 lo={},hi={};
                    if (Full || j<vectors) {lo=x[a]; hi=x[a+vectors];}
                    float s=sums[r][h];
                    s=fmaf(lo.x,val[0],s); s=fmaf(lo.y,val[1],s);
                    s=fmaf(lo.z,val[2],s); s=fmaf(lo.w,val[3],s);
                    s=fmaf(hi.x,val[4],s); s=fmaf(hi.y,val[5],s);
                    s=fmaf(hi.z,val[6],s); s=fmaf(hi.w,val[7],s);
                    sums[r][h]=s;
                }
            }
        }
    }
    __shared__ float part[Split ? R*G*8 : 1];
    #pragma unroll
    for(int r=0;r<R;++r) {
        #pragma unroll
        for(int h=0;h<4;++h) {
            #pragma unroll
            for(int b=L/2;b;b>>=1)
                sums[r][h]+=__shfl_xor_sync(0xffffffff,sums[r][h],b,L);
        }
        float s=(sums[r][0]+sums[r][2])+(sums[r][1]+sums[r][3]);
        if constexpr (Split) {
            if (!lane) part[r*G*8+t/L]=s;
        } else if (!lane && n<N) out[size_t(m+r)*N+n]=s;
    }
    if constexpr (Split) {
        __syncthreads();
        if (t<R*G && blockIdx.x*G+t%G<N) {
            float s=0;
            for(int w=0;w<stride;++w) s+=part[(t/G)*G*8+w*G+t%G];
            out[size_t(m+t/G)*N+blockIdx.x*G+t%G]=s;
        }
    }
}
""".replace("@cache", load),
    )


def pack_expert_lanes(weights, rows, k):
    """Permute swizzled codes and SfAtom halves without decoding or requantizing."""
    codes, scales, biases = _numpy_weights(weights)
    if (min(rows,k) <= 0 or rows % 128 or k % 256 or codes.dtype != np.uint8
            or scales.dtype != np.float16 or biases.dtype != np.float16
            or scales.shape != biases.shape or scales.size*32 != codes.size
            or not codes.size or codes.size % (rows*k//2)):
        raise ValueError("expected whole expert Q4 panels")
    experts = codes.size // (rows*k//2)
    # Undo the 1 KiB XOR in units of 16 bytes. In each 64-weight group
    # lane j needs bytes 4*i+j for i=0..7, in pairs for four MMAs.
    i = np.arange(64)
    plain = codes.reshape(-1,64,16)[:, i ^ (i >> 3)]
    lanes = plain.reshape(experts,rows//8,8,k//256,2,2,8,4)
    lanes = lanes.transpose(0,1,3,4,2,7,5,6)
    # [expert, eight columns, K tile, affine group, column, scale/bias]
    pairs = np.stack((scales,biases), -1).reshape(experts,rows//128,k//256,32,4,4,2)
    pairs = pairs.transpose(0,1,4,3,2,5,6).reshape(experts,rows//8,8,k//256,4,2)
    return _packed_like(weights[0], lanes, pairs.transpose(0,1,3,4,2,5))


def q4_expert_source(
    experts, top_k, d, f, gate_cap, up_cap, *, lanes=0, hint="plain", columns=8,
    lane_packed=False
):
    """Compact at most 64 routes to 8-row expert tiles, then project and reduce.

    Projection CTAs use whole warps. Each warp produces 8 or 16 columns with MMA
    (lanes=0) or 32//lanes columns with the vector dot. Grid Y spans all routes.
    """
    from . import emit

    emit.verify_cuda_moe(experts, top_k, d, f, "q4_g64", gate_cap, up_cap)
    if d % 256 or f % 256:
        raise ValueError("expert Q4 requires complete 256-wide panels")
    if lanes not in (0, 16, 32) or hint not in ("plain", "cs", "evict"):
        raise ValueError("unsupported expert Q4 lane count or load hint")
    if columns not in (8, 16) or (lanes and columns != 8):
        raise ValueError("invalid expert warp width")
    if lane_packed and (lanes or columns != 8):
        raise ValueError("lane packing requires eight-column MMA")
    if lane_packed:
        fetch = """
        #pragma unroll
        for (int p=0;p<Banks;++p) {
            size_t tile=((size_t(e)*Rows+col+p*N)/8)*(K/256)+base/256;
            codes_k[0][p]=q4_load(codes, tile*64+lane);
            codes_k[1][p]=q4_load(codes, tile*64+32+lane);
            meta[p]=tile*32+g;
        }"""
        affine = "reinterpret_cast<const unsigned*>(sc)[meta[p]+8*(2*h+group)]"
        fragment = """
                        unsigned u=group ? (s<2 ? v[p].z : v[p].w) : (s<2 ? v[p].x : v[p].y);
                        int byte=2*(s%2);
                        unsigned b[2]={q4_weight_pair(u,byte,scale[p],bias[p]),
                                       q4_weight_pair(u,byte+1,scale[p],bias[p])};"""
    else:
        fetch = """
        #pragma unroll
        for (int p=0;p<Banks;++p) {
            int n=col+g+(p/Per)*8+(p%Per)*N;
            meta[p]=q4_meta<Rows,K>(sc,bi,e,n,base,lane);
            size_t idx=(size_t(e)*Rows+n)*(K/32)+base/32+j;
            codes_k[0][p]=q4_load(codes,idx);
            codes_k[1][p]=q4_load(codes,idx+4);
        }"""
        affine = "__shfl_sync(0xffffffff,meta[p],2*h+group,4)"
        fragment = """
                        unsigned u=__shfl_sync(0xffffffff,s%2 ? v[p].z : v[p].x,2*group+s/2,4);
                        unsigned w=__shfl_sync(0xffffffff,s%2 ? v[p].w : v[p].y,2*group+s/2,4);
                        unsigned b[2]={q4_weight_pair(u,j,scale[p],bias[p]),
                                       q4_weight_pair(w,j,scale[p],bias[p])};"""
    cache = {"plain": "", "cs": ".cs", "evict": ".L1::evict_first"}[hint]
    return emit._source(
        "sm103",
        False,
        (f"""
constexpr int Experts={experts}, TopK={top_k}, D={d}, F={f};
constexpr float GateCap={float(gate_cap)}f, UpCap={float(up_cap)}f;
#define DOT_LANES {int(lanes)}
constexpr int Cols={columns};
#define BOUNDS {"__launch_bounds__(256,4)" if not lanes and columns == 8 else ""}
"""
        + _Q4_UNPACK
        + r"""
__device__ __forceinline__ unsigned q4_pair(float a, float b) {
    unsigned pair;
    asm("cvt.rn.bf16x2.f32 %0,%2,%1;" : "=r"(pair) : "f"(a), "f"(b));
    return pair;
}

// Transpose each 4x4 block of BF16 pairs so one vector load per lane
// supplies the A fragments for two successive m16n8k16 operations.
__device__ __forceinline__ int q4_activation_index(int i) {
    return (i&~15) | ((i&3)<<2) | ((i>>2)&3);
}

// Each tile stores expert, then up to eight original token*TopK+rank indices.
// Fixed buffers and launch bounds let every replay choose a different routing.
extern "C" __global__ void selkie_q4_compact(const int* ids, int* tiles, int count,
        const float4* x, uint2* packed) {
    int t=threadIdx.x, i=blockIdx.x*64+t;
    if (i<count/TopK*(D/4)) {
        float4 a=x[i];
        if constexpr (DOT_LANES) {
            packed[i]=make_uint2(q4_pair(a.x,a.y),q4_pair(a.z,a.w));
        } else {
            auto dst=reinterpret_cast<unsigned*>(packed);
            dst[q4_activation_index(2*i)]=q4_pair(a.x,a.y);
            dst[q4_activation_index(2*i+1)]=q4_pair(a.z,a.w);
        }
    }
    if (blockIdx.x) return;
    __shared__ int expert[64], tile[64], first_warp;
    int e=t<count ? ids[t] : -1;
    expert[t]=e;
    if (t<count) {
        #pragma unroll
        for (int j=0;j<9;++j) tiles[t*9+j]=-1;
    }
    __syncthreads();
    int rank=0, leader=t;
    for (int j=0;j<t;++j)
        if (expert[j]==e) {
            if (rank%8==0) leader=j;
            ++rank;
        }
    if (rank%8==0) leader=t;
    unsigned starts=__ballot_sync(0xffffffff,t<count && t==leader);
    if (!t) first_warp=__popc(starts);
    __syncthreads();
    tile[t]=(t>=32 ? first_warp : 0)+__popc(starts & ((1u<<(t%32))-1));
    __syncthreads();
    if (t<count) {
        int base=tile[leader]*9;
        if (t==leader) tiles[base]=e;
        tiles[base+1+rank%8]=t;
    }
}

// One four-lane group owns a weight row. Over K=256 each lane fetches one
// scale/bias pair and two different 16-byte code vectors. Byte Swizzle<3,4,3>
// becomes an XOR of bits 3..5 onto bits 0..2 in units of uint4.
template<int Rows,int K>
__device__ __forceinline__ unsigned q4_meta(const __half* sc, const __half* bi,
        int e, int n, int base, int lane) {
    size_t panel=(size_t(e)*(Rows/128)+n/128)*(K/256)+base/256;
    size_t sf=panel*512+(n%32)*16+((n/32)%4)*4+lane%4;
    return unsigned(__half_as_ushort(sc[sf])) | (unsigned(__half_as_ushort(bi[sf]))<<16);
}
__device__ __forceinline__ unsigned q4_weight_pair(unsigned word, int j, float sc, float bi) {
    unsigned u=word>>(8*j);
    return q4_pair(fmaf(q4_digit(u,15),sc,bi), fmaf(q4_digit(u,240),sc*0.0625f,bi));
}
__device__ __forceinline__ uint4 q4_load(const uint4* codes, size_t i) {
    const uint4* p=codes+@address;
    uint4 v;
    asm("ld.global@cache.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
"""
        + (r"""
// Each lane decodes 32 weights, sharing a 64-value group's metadata with
// its neighbour. An incomplete final panel still participates in the sum.
template<bool Down,int N,int K>
__device__ __forceinline__ void q4_project(const unsigned* x, const uint4* codes,
        const __half* sc, const __half* bi, const int* tiles, unsigned* out) {
    constexpr int L=DOT_LANES, Banks=Down ? 1 : 2, Rows=N*Banks;
    int lane=threadIdx.x%L, col=blockIdx.x*(blockDim.x/L)+threadIdx.x/L;
    tiles+=blockIdx.y*9;
    int e=tiles[0];
    if (unsigned(e)>=Experts || col>=N) return;
    int route[8];
    #pragma unroll
    for (int t=0;t<8;++t) route[t]=tiles[t+1];
    float acc[8][Banks]={};
    #pragma unroll 1
    for (int base=0;base<K;base+=L*32) {
        int k=base+lane*32;
        uint4 code[Banks];
        float scale[Banks], bias[Banks];
        #pragma unroll
        for (int p=0;p<Banks;++p) {
            int n=col+p*N;
            size_t index=(size_t(e)*Rows+n)*(K/32)+k/32;
            code[p]=k<K ? q4_load(codes,index) : uint4{};
            unsigned sb=0;
            if (k<K && !(lane&1)) sb=q4_meta<Rows,K>(sc,bi,e,n,k,lane/2);
            sb=__shfl_sync(0xffffffff,sb,0,2);
            scale[p]=float(__ushort_as_half(sb));
            bias[p]=float(__ushort_as_half(sb>>16));
        }
        #pragma unroll
        for (int w=0;w<4;++w) {
            float weight[Banks][8];
            #pragma unroll
            for (int p=0;p<Banks;++p) {
                uint4 v=code[p];
                unsigned word=w==0 ? v.x : w==1 ? v.y : w==2 ? v.z : v.w;
                #pragma unroll
                for (int j=0;j<4;++j) {
                    unsigned u=q4_weight_pair(word,j,scale[p],bias[p]);
                    weight[p][2*j]=__uint_as_float(u<<16);
                    weight[p][2*j+1]=__uint_as_float(u&0xffff0000u);
                }
            }
            #pragma unroll
            for (int t=0;t<8;++t) {
                if (route[t]<0) break;
                int token=Down ? route[t] : route[t]/TopK;
                size_t i=size_t(token)*(K/8)+k/8+w;
                uint4 a=k<K ? reinterpret_cast<const uint4*>(x)[i] : uint4{};
                unsigned pairs[4]={a.x,a.y,a.z,a.w};
                #pragma unroll
                for (int j=0;j<4;++j) {
                    float lo=__uint_as_float(pairs[j]<<16);
                    float hi=__uint_as_float(pairs[j]&0xffff0000u);
                    #pragma unroll
                    for (int p=0;p<Banks;++p) {
                        float s=fmaf(lo,weight[p][2*j],acc[t][p]);
                        acc[t][p]=fmaf(hi,weight[p][2*j+1],s);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int t=0;t<8;++t) {
        if (route[t]<0) break;
        #pragma unroll
        for (int s=L/2;s;s/=2)
            #pragma unroll
            for (int p=0;p<Banks;++p)
                acc[t][p]+=__shfl_down_sync(0xffffffff,acc[t][p],s,L);
        if (!lane) {
            float y=acc[t][0];
            if constexpr (!Down)
                y=swiglu_capped_device(bf16_fence(y),bf16_fence(acc[t][1]),GateCap,UpCap);
            reinterpret_cast<unsigned short*>(out)[size_t(route[t])*N+col]=q4_pair(y,0.f);
        }
    }
}
""" if lanes else r"""
template<bool Down,int N,int K>
__device__ __forceinline__ void q4_project(const unsigned* x, const uint4* codes,
        const __half* sc, const __half* bi, const int* tiles, unsigned* out) {
    constexpr int Per=Down ? 1 : 2, Rows=Per*N, Banks=Per*(Cols/8);
    tiles+=blockIdx.y*9;
    int e=tiles[0];
    if (unsigned(e)>=Experts) return;
    int lane=threadIdx.x%32, g=lane/4, j=lane%4;
    int col=(blockIdx.x*(blockDim.x/32)+threadIdx.x/32)*Cols;
    if (col>=N) return;
    int r=tiles[1+g];
    // Inactive MMA rows read the first row, and never write a result.
    int token=r<0 ? 0 : (Down ? r : r/TopK);
    auto input=reinterpret_cast<const uint4*>(x)+size_t(token)*(K/8)+j;
    float acc[Banks][4]={};
    for (int base=0;base<K;base+=256) {
        unsigned meta[Banks];
        // Fetch both halves before the first MMA. A second eight-column
        // fragment reuses each activation vector and the same route.
        uint4 codes_k[2][Banks];
        @fetch
        #pragma unroll
        for (int h=0;h<2;++h) {
            auto v=codes_k[h];
            #pragma unroll
            for (int group=0;group<2;++group) {
                uint4 x0=input[base/8+h*16+group*8], x1=input[base/8+h*16+group*8+4];
                unsigned pairs[8]={x0.x,x0.y,x0.z,x0.w,x1.x,x1.y,x1.z,x1.w};
                float scale[Banks], bias[Banks];
                #pragma unroll
                for (int p=0;p<Banks;++p) {
                    unsigned sb=@affine;
                    scale[p]=float(__ushort_as_half(sb));
                    bias[p]=float(__ushort_as_half(sb>>16));
                }
                #pragma unroll
                for (int s=0;s<4;++s) {
                    unsigned a[4]={pairs[2*s],0,pairs[2*s+1],0};
                    #pragma unroll
                    for (int p=0;p<Banks;++p) {
                        @fragment
                        float* c=acc[p];
                        @mma
                    }
                }
            }
        }
    }
    if (r<0) return;
    #pragma unroll
    for (int tile=0;tile<Cols/8;++tile) {
        int p=tile*Per;
        float y[2];
        #pragma unroll
        for (int i=0;i<2;++i) {
            y[i]=acc[p][i];
            if constexpr (!Down)
                y[i]=swiglu_capped_device(bf16_fence(y[i]),bf16_fence(acc[p+1][i]),GateCap,UpCap);
        }
        int pair=col/2+tile*4+j;
        out[size_t(r)*(N/2)+(Down ? pair : q4_activation_index(pair))]=q4_pair(y[0],y[1]);
    }
}
""")
        + r"""
extern "C" __global__ BOUNDS void selkie_q4_gate_up(const unsigned* x, const uint4* codes,
        const __half* sc, const __half* bi, const int* tiles, unsigned* mid) {
    q4_project<false,F,D>(x,codes,sc,bi,tiles,mid);
}
extern "C" __global__ BOUNDS void selkie_q4_down(const unsigned* mid, const uint4* codes,
        const __half* sc, const __half* bi, const int* tiles, unsigned* projected) {
    q4_project<true,D,F>(mid,codes,sc,bi,tiles,projected);
}
extern "C" __global__ void selkie_q4_reduce(const __nv_bfloat16* projected,
        const float* weights, float* out) {
    int token=blockIdx.y, n=blockIdx.x*blockDim.x+threadIdx.x;
    if (n>=D) return;
    float sum=0.f;
    #pragma unroll
    for (int i=0;i<TopK;++i) {
        int rank=token*TopK+i;
        sum+=float(projected[rank*D+n])*weights[rank];
    }
    out[token*D+n]=bf16_fence(sum);
}
""").replace("@mma", emit._mma("sm103", "bf16")).replace("@cache", cache)
        .replace("@address", "i" if lane_packed else "(i ^ ((i>>3)&7))")
        .replace("@fetch", fetch).replace("@affine", affine).replace("@fragment", fragment),
    )
