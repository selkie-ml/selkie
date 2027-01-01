// Wave64 kernels for gfx942. Host arguments are consumed synchronously at
// dispatch. All device storage, including workspace, belongs to the caller.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <type_traits>

#define HIP_CHECK(call) do {                                               \
    hipError_t status_ = (call);                                            \
    if (status_ != hipSuccess) {                                            \
        std::fprintf(stderr, "%s:%d %s failed: %s\n", __FILE__, __LINE__,   \
                     #call, hipGetErrorString(status_));                    \
        return int(status_);                                                \
    }                                                                       \
} while (0)
#define RUN(kernel, grid, block, ...) do {                                  \
    hipLaunchKernelGGL(kernel, grid, block, 0, stream, __VA_ARGS__);         \
    HIP_CHECK(hipGetLastError());                                           \
} while (0)

namespace {
using u32 = uint32_t;
using u64 = uint64_t;
using f4 = float __attribute__((ext_vector_type(4)));
using i4 = int __attribute__((ext_vector_type(4)));

template<int Width = 64>
__device__ inline float sum_lanes(float x) {
    #pragma unroll
    for (int offset = Width / 2; offset; offset /= 2)
        x += __shfl_xor(x, offset, Width);
    return x;
}

__device__ inline u32 mix_bits(u32 i, u32 seed) {
    u32 x = i ^ seed;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

__global__ void init_u32_xor_fill(u32 *x, u32 count, u32 seed) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] = mix_bits(i, seed);
}

__global__ void init_float(float *x, u32 count, u32 seed, float amplitude) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] = (float(mix_bits(i, seed) >> 8) * 0x1p-23f - 1) * amplitude;
}

template<class S, bool Interleaved = false>
__global__ void init_q4_g64_weights(u32 *w, S *s, S *z, size_t groups, u32 seed, float scale) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= groups * 8) return;
    w[i] = mix_bits(u32(i), seed ^ u32(i >> 32));
    if ((i & 7) == 0) {
        if constexpr (Interleaved) {
            s[i / 4] = S(scale);
            s[i / 4 + 1] = S(-8.f * scale);
        } else {
            s[i / 8] = S(scale);
            if (z) z[i / 8] = S(-8.f * scale);
        }
    }
}

// Each 64-bit A/B fragment contains four bfloat16s or eight bytes.
// lane % 16 selects row/column, lane / 16 selects a fragment in K.
// MFMA returns four consecutive rows at one column in each lane.
enum Format { BF16, FP8, I8 };
template<Format F>
using Acc = typename std::conditional<F == I8, i4, f4>::type;

template<Format F>
__device__ inline Acc<F> mma(u64 a, u64 b, Acc<F> c) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(sizeof(long) == 8, "requires LP64");
    if constexpr (F == BF16) {
        using b4 = __bf16 __attribute__((ext_vector_type(4)));
        return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
            __builtin_bit_cast(b4, a), __builtin_bit_cast(b4, b), c, 0, 0, 0);
    } else if constexpr (F == FP8) {
        // gfx942 uses E4M3FNUZ (bias 8).
        return __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(long(a), long(b), c, 0, 0, 0);
    } else {
        return __builtin_amdgcn_mfma_i32_16x16x32_i8(long(a), long(b), c, 0, 0, 0);
    }
#else
    return c;
#endif
}

template<Format F, int Tile>
__global__ void tiled_gemm(const u64 *a, const u64 *b, void *out,
                           int m, int n, int k, bool scaled, float scale) {
    // Four waves cover Tile x Tile. Transpose the 8-byte fragments into
    // padded LDS rows so each wave can fetch 16 adjacent rows of A and B.
    constexpr int R = Tile / 32;
    constexpr int Stride = Tile + 4;
    __shared__ u64 lhs[8][Stride], rhs[8][Stride];
    int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
    int y = blockIdx.y * Tile, x = blockIdx.x * Tile;
    int wy = (wave / 2) * Tile / 2, wx = (wave % 2) * Tile / 2;
    int fragments = k / (F == BF16 ? 4 : 8);
    Acc<F> c[R][R] = {};
    for (int base = 0; base < fragments; base += 8) {
        #pragma unroll
        for (int j = 0; j < Tile * 8; j += 256) {
            int row = (tid + j) / 8;
            int part = tid % 8;
            int t = base + part;
            lhs[part][row] = (y + row < m && t < fragments)
                ? a[size_t(y + row) * fragments + t] : 0;
            rhs[part][row] = (x + row < n && t < fragments)
                ? b[size_t(x + row) * fragments + t] : 0;
        }
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < 8; t += 4) {
            u64 av[R], bv[R];
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                av[i] = lhs[t + lane / 16][wy + 16 * i + lane % 16];
                bv[i] = rhs[t + lane / 16][wx + 16 * i + lane % 16];
            }
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                #pragma unroll
                for (int j = 0; j < R; ++j)
                    c[i][j] = mma<F>(av[i], bv[j], c[i][j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int row = y + wy + 16 * i + (lane / 16) * 4 + r;
                int col = x + wx + 16 * j + lane % 16;
                if (row < m && col < n) {
                    size_t off = size_t(row) * n + col;
                    if (F == I8 && !scaled)
                        static_cast<int *>(out)[off] = c[i][j][r];
                    else
                        static_cast<float *>(out)[off] = float(c[i][j][r]) * scale;
                }
            }
        }
    }
}

// Each LDS vector holds the same K fragment from two rows 16 apart.
// A vector covers four banks. Writes span all eight vector slots as the
// low three lane bits vary. For ds_read_b128, lanes 0..3 and 20..23
// (and each analogous phase) cover all eight row residues and have the
// same fragment / 2. XOR keeps both access patterns conflict-free.
using RowPair = u64 __attribute__((ext_vector_type(2)));

__device__ inline int panel_slot(int pair, int fragment) {
    return pair * 16 + (fragment % 2) * 8 + ((fragment / 2) ^ (pair % 8));
}

// Two 64-byte row segments share a 128-byte bank cycle. Fold pair bit 2
// into the bank bit freed by halving K. Adjacent groups of four writers
// use pairs 0,4 then 1,5 etc. The read phases still see pairs 0..7.
__device__ inline int ping_slot(int pair, int fragment) {
    return (pair / 8) * 64 + (panel_slot(pair % 4, fragment) ^ (pair & 4));
}

template<int Rows, int Threads, int Vectors = 8>
struct GemmPanel {
    static constexpr int Pairs = Threads / Vectors;
    static constexpr int Count = Rows / (2 * Pairs);
    static_assert(Rows % (2 * Pairs) == 0);
    uint4 first[Count], second[Count];

    __device__ inline int pair_id(int i) const {
        int t = threadIdx.x;
        if constexpr (Vectors == 4)
            return i * Pairs + (t / 32) * 8 + (t & 4) + ((t / 8) & 3);
        return i * Pairs + t / 8;
    }

    template<bool Full>
    __device__ inline void fetch(const uint4 *src, int start, int rows, int stride, int base) {
        int col = base + threadIdx.x % Vectors;
        #pragma unroll
        for (int i = 0; i < Count; ++i) {
            int pair = pair_id(i);
            int row = start + (pair / 16) * 32 + pair % 16;
            first[i] = (Full || (row < rows && col < stride))
                ? src[size_t(row) * stride + col] : uint4{};
            second[i] = (Full || (row + 16 < rows && col < stride))
                ? src[size_t(row + 16) * stride + col] : uint4{};
        }
    }

    __device__ inline void deposit(RowPair *dst) const {
        #pragma unroll
        for (int i = 0; i < Count; ++i) {
            int pair = pair_id(i);
            int fragment = 2 * (threadIdx.x % Vectors);
            int slot = Vectors == 4 ? ping_slot(pair, fragment) : panel_slot(pair, fragment);
            uint4 a = first[i], b = second[i];
            dst[slot] = RowPair{u64(a.x) | (u64(a.y) << 32), u64(b.x) | (u64(b.y) << 32)};
            dst[slot + 8] = RowPair{u64(a.z) | (u64(a.w) << 32), u64(b.z) | (u64(b.w) << 32)};
        }
    }
};

template<Format F, int M, int N, bool Full>
__global__ void panel_gemm(const uint4 *a, const uint4 *b, void *out,
                           int m, int n, int stride, bool scaled, float scale) {
    constexpr int Waves = M == 32 ? 1 : 4;
    constexpr int Y = M / (Waves == 1 ? 32 : 64);
    constexpr int X = N / (Waves == 1 ? 32 : 64);
    static_assert((M + N) * 8 * sizeof(RowPair) <= 32768);
    __shared__ RowPair lhs[M * 8], rhs[N * 8];
    int by = blockIdx.y, bx = blockIdx.x;
    // Eight round-robin XCDs. Give successive blocks on each XCD an
    // eight-row strip so neighboring CUs can reuse both panels in L2.
    int nx = (n - 1) / N + 1, ny = (m - 1) / M + 1;
    if (ny % 8 == 0) {
        u32 id = u32(by) * nx + bx;
        u32 local = (id / 8) + (id % 8) * (ny / 8) * nx;
        by = (local / 8 / nx) * 8 + local % 8;
        bx = (local / 8) % nx;
    }
    int y = by * M, x = bx * N;
    int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    int wy = (wave / 2) * Y * 32, wx = (wave % 2) * X * 32;
    GemmPanel<M, Waves * 64> left;
    GemmPanel<N, Waves * 64> right;
    left.template fetch<Full>(a, y, m, stride, 0);
    right.template fetch<Full>(b, x, n, stride, 0);
    Acc<F> c[2 * Y][2 * X] = {};
    for (int base = 0; base < stride; base += 8) {
        if (base) __syncthreads();
        left.deposit(lhs);
        right.deposit(rhs);
        __syncthreads();
        // Keep the next panel in registers while four MFMA steps consume LDS.
        if (base + 8 < stride) {
            left.template fetch<Full>(a, y, m, stride, base + 8);
            right.template fetch<Full>(b, x, n, stride, base + 8);
        }
        #pragma unroll
        for (int t = 0; t < 16; t += 4) {
            RowPair av[Y], bv[X];
            int slot = panel_slot(lane % 16, t + lane / 16);
            #pragma unroll
            for (int i = 0; i < Y; ++i) av[i] = lhs[(wy + 32 * i) * 8 + slot];
            #pragma unroll
            for (int j = 0; j < X; ++j) bv[j] = rhs[(wx + 32 * j) * 8 + slot];
            #pragma unroll
            for (int i = 0; i < 2 * Y; ++i) {
                #pragma unroll
                for (int j = 0; j < 2 * X; ++j)
                    c[i][j] = mma<F>(av[i / 2][i % 2], bv[j / 2][j % 2], c[i][j]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 2 * Y; ++i) {
        #pragma unroll
        for (int j = 0; j < 2 * X; ++j) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int row = y + wy + 16 * i + (lane / 16) * 4 + r;
                int col = x + wx + 16 * j + lane % 16;
                if (Full || (row < m && col < n)) {
                    size_t off = size_t(row) * n + col;
                    if (F == I8 && !scaled)
                        static_cast<int *>(out)[off] = c[i][j][r];
                    else
                        static_cast<float *>(out)[off] = float(c[i][j][r]) * scale;
                }
            }
        }
    }
}

__device__ inline void mat_store(void *out, const void *res, size_t idx, float x, bool bf16);

// These constrain the machine scheduler only. Workgroup barriers still
// protect every LDS handoff, including in the scheduling ablation.
template<int Mask, int Count>
__device__ inline void sched_group() {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(GFX942_DISABLE_SCHED_BARRIER) && \
    __has_builtin(__builtin_amdgcn_sched_group_barrier)
    __builtin_amdgcn_sched_group_barrier(Mask, Count, 0);
#endif
}

__device__ inline void sched_fence() {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(GFX942_DISABLE_SCHED_BARRIER) && \
    __has_builtin(__builtin_amdgcn_sched_barrier)
    __builtin_amdgcn_sched_barrier(0);
#endif
}

template<int Priority>
__device__ inline void wave_priority() {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_s_setprio)
    __builtin_amdgcn_s_setprio(Priority);
#endif
}

// Keep the previous pipeline and its launch attributes as a timing control.
template<Format F, int BM, int BN, int BK, int Waves, bool BfOut = false>
__global__ void p3_pingpong_gemm(const uint4 *__restrict__ a, const uint4 *__restrict__ b,
                              void *__restrict__ out,
                              int n, int stride, bool scaled, float scale, const void *res) {
    static_assert(!BfOut || F == BF16);
    static_assert(BM == 128 && (BN == 128 || BN == 256) && Waves == (BM / 64) * (BN / 64));
    static_assert(BK == (F == BF16 ? 32 : 64));
    constexpr int Y = 2, X = 2;  // Each wave owns 64 x 64 in either CTA shape.
    constexpr int Stage = (BM + BN) * 4;
    static_assert(2 * Stage * sizeof(RowPair) <= 65536);
    __shared__ RowPair lds[2][Stage];
    int by = blockIdx.y, bx = blockIdx.x;
    int nx = n / BN, ny = gridDim.y;
    // A round-robin XCD receives consecutive work in an eight-row strip.
    // Incomplete strips retain the ordinary rectangular launch order.
    if (ny % 8 == 0) {
        u32 id = u32(by) * nx + bx;
        u32 local = id / 8 + (id % 8) * (ny / 8) * nx;
        by = (local / 8 / nx) * 8 + local % 8;
        bx = (local / 8) % nx;
    }
    int y = by * BM, x = bx * BN;
    int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    int wy = (wave / (BN / 64)) * 64, wx = (wave % (BN / 64)) * 64;
    GemmPanel<BM, 256, 4> left;
    GemmPanel<BN, Waves * 64, 4> right;
    if (Waves == 4 || threadIdx.x < 256) left.template fetch<true>(a, y, 0, stride, 0);
    right.template fetch<true>(b, x, 0, stride, 0);
    if (Waves == 4 || threadIdx.x < 256) left.deposit(lds[0]);
    right.deposit(lds[0] + BM * 4);
    Acc<F> c[2 * Y][2 * X] = {};
    for (int base = 0; base < stride; base += 4) {
        int stage = (base / 4) & 1, next = base + 4;
        __syncthreads();
        if (next < stride) {
            if (Waves == 4 || threadIdx.x < 256) left.template fetch<true>(a, y, 0, stride, next);
            right.template fetch<true>(b, x, 0, stride, next);
        }
        const RowPair *lhs = lds[stage], *rhs = lhs + BM * 4;
        #pragma unroll
        for (int t = 0; t < 8; t += 4) {
            int slot = ping_slot(lane % 16, t + lane / 16);
            RowPair av[Y], bv[X];
            #pragma unroll
            for (int i = 0; i < Y; ++i) av[i] = lhs[(wy + i * 32) * 4 + slot];
            #pragma unroll
            for (int j = 0; j < X; ++j) bv[j] = rhs[(wx + j * 32) * 4 + slot];
            #pragma unroll
            for (int i = 0; i < 2 * Y; ++i) {
                #pragma unroll
                for (int j = 0; j < 2 * X; ++j)
                    c[i][j] = mma<F>(av[i / 2][i % 2], bv[j / 2][j % 2], c[i][j]);
            }
        }
        // The barrier at the top also retired all readers of this alternate
        // stage. No second barrier is needed before depositing into it.
        if (next < stride) {
            if (Waves == 4 || threadIdx.x < 256) left.deposit(lds[stage ^ 1]);
            right.deposit(lds[stage ^ 1] + BM * 4);
        }
    }
    #pragma unroll
    for (int i = 0; i < 2 * Y; ++i) {
        #pragma unroll
        for (int j = 0; j < 2 * X; ++j) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int row = y + wy + 16 * i + (lane / 16) * 4 + r;
                int col = x + wx + 16 * j + lane % 16;
                size_t off = size_t(row) * n + col;
                if constexpr (BfOut)
                    mat_store(out, res, off, c[i][j][r], true);
                else if (F == I8 && !scaled)
                    static_cast<int *>(out)[off] = c[i][j][r];
                else
                    static_cast<float *>(out)[off] = float(c[i][j][r]) * scale;
            }
        }
    }
}

// Invert ping_slot for a dword within a physical RowPair.
__device__ inline void direct_source(int slot, int component, int &row, int &word) {
    int pair = 8 * (slot / 64) + ((slot / 16) & 3) + (slot & 4);
    int fragment = 2 * ((slot & 3) ^ (pair & 3)) + ((slot >> 3) & 1);
    row = 32 * (pair / 16) + pair % 16 + 16 * (component / 2);
    word = 2 * fragment + (component & 1);
}

#if defined(GFX942_USE_DIRECT_LDS) && defined(__HIP_DEVICE_COMPILE__) && defined(__gfx942__) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_lds) && __has_builtin(__builtin_amdgcn_s_waitcnt)
#define GFX942_DIRECT_LDS_ACTIVE 1
// Invert ping_slot rather than changing the MFMA read layout. On gfx942 a
// load writes one dword per lane at a wave-uniform LDS base + 4*lane. Thus
// each 32-lane half writes every bank once. Four waves fill 128 x 64 bytes.
__device__ inline void direct_panel(RowPair *dst, const uint4 *src, int row0,
                                    int stride, int base) {
    // Buffer offsets are 32-bit bytes. Preserve full-width addressing for
    // panels too widely spaced to fit the descriptor's range.
    if (stride > int(UINT32_MAX / (128 * sizeof(uint4)))) {
        GemmPanel<128, 256, 4> panel;
        panel.fetch<true>(src, row0, 0, stride, base);
        panel.deposit(dst);
        return;
    }
    using LdsPtr = void __attribute__((address_space(3))) *;
    int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    int lane = threadIdx.x % 64;
    uintptr_t addr = uintptr_t(src + size_t(row0) * stride + base);
    i4 resource{int(addr), int(addr >> 32), -1, 0x00020000};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int first = 64 * i + 16 * wave;
        int row, word;
        direct_source(first + lane / 4, lane % 4, row, word);
        u32 offset = u32(row) * stride * 16 + word * 4;
        __builtin_amdgcn_raw_buffer_load_lds(resource, (LdsPtr)(dst + first), 4, offset, 0, 0, 0);
    }
}
#endif

template<Format F>
using Scalar = typename std::conditional<F == I8, int, float>::type;

// CDNA3 budget per CTA: 4 wave64s, 2 x 16 KiB LDS stages, 64 accumulator
// dwords/lane. Two CTAs fit the 64 KiB LDS. At two waves/SIMD budget
// up to 256 vector registers per lane, including accumulators. Check
// actual allocation and scratch with the target compiler. The fallback carries
// 16 dwords/lane of pending loads and 16 dwords per MFMA operand set.
template<Format F, bool BfOut, bool StreamK>
__device__ inline void pingpong_tile(const uint4 *a, const uint4 *b, void *out,
                                     int n, int stride, bool scaled, float scale,
                                     const void *res, RowPair (&lds)[2][1024],
                                     int y, int x, int begin, int end, Scalar<F> *edge) {
    int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    int wy = (wave / 2) * 64, wx = (wave % 2) * 64;
#ifdef GFX942_DIRECT_LDS_ACTIVE
    direct_panel(lds[0], a, y, stride, begin);
    direct_panel(lds[0] + 512, b, x, stride, begin);
#else
    GemmPanel<128, 256, 4> left, right;
    left.template fetch<true>(a, y, 0, stride, begin);
    right.template fetch<true>(b, x, 0, stride, begin);
    left.deposit(lds[0]);
    right.deposit(lds[0] + 512);
#endif
    Acc<F> c[4][4] = {};
    // Peel the drain so all four memory streams and both MFMA steps in a
    // steady-state iteration live in one schedulable basic block.
    auto consume = [&](int base, auto prefetch) {
        constexpr bool More = decltype(prefetch)::value;
        int stage = ((base - begin) / 4) & 1, next = base + 4;
#ifdef GFX942_DIRECT_LDS_ACTIVE
        // VMEM-to-LDS completion is counted by vmcnt, not just lgkmcnt.
        __builtin_amdgcn_s_waitcnt(0);
#endif
        __syncthreads();
        if constexpr (More) {
#ifdef GFX942_DIRECT_LDS_ACTIVE
            direct_panel(lds[stage ^ 1], a, y, stride, next);
            direct_panel(lds[stage ^ 1] + 512, b, x, stride, next);
#else
            left.template fetch<true>(a, y, 0, stride, next);
            right.template fetch<true>(b, x, 0, stride, next);
#endif
        }
        wave_priority<1>();
        #pragma unroll
        for (int t = 0; t < 8; t += 4) {
            int slot = ping_slot(lane % 16, t + lane / 16);
            const RowPair *lhs = lds[stage] + wy * 4 + slot;
            const RowPair *rhs = lds[stage] + 512 + wx * 4 + slot;
            RowPair av[2] = {lhs[0], lhs[128]}, bv[2] = {rhs[0], rhs[128]};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    c[i][j] = mma<F>(av[i / 2][i % 2], bv[j / 2][j % 2], c[i][j]);
            }
        }
        wave_priority<0>();
#ifndef GFX942_DIRECT_LDS_ACTIVE
        if constexpr (More) {
            left.deposit(lds[stage ^ 1]);
            right.deposit(lds[stage ^ 1] + 512);
        }
#endif
        // Read the first operand set, then hide the second set's LDS
        // latency under the first 16 MFMAs. Delay deposits to the back half.
        sched_group<0x100, 4>();
        #pragma unroll
        for (int group = 0; group < 4; ++group) {
            if constexpr (More) {
#ifdef GFX942_DIRECT_LDS_ACTIVE
                sched_group<0x20, 4>();
#else
                sched_group<0x20, 1>();
#endif
            }
            sched_group<0x8, 8>();
            if (group < 2) sched_group<0x100, 2>();
#ifndef GFX942_DIRECT_LDS_ACTIVE
            else if constexpr (More) sched_group<0x200, 2>();
#endif
        }
        sched_fence();
    };
    for (int base = begin; base < end - 4; base += 4)
        consume(base, std::true_type{});
    consume(end - 4, std::false_type{});
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int row = wy + 16 * i + (lane / 16) * 4 + r;
                int col = wx + 16 * j + lane % 16;
                size_t off = size_t(y + row) * n + x + col;
                if (StreamK && begin != 0)
                    edge[row * 128 + col] = c[i][j][r];
                else if (StreamK && end != stride)
                    static_cast<Scalar<F> *>(out)[off] = c[i][j][r];
                else if constexpr (BfOut)
                    mat_store(out, res, off, c[i][j][r], true);
                else if (F == I8 && !scaled)
                    static_cast<int *>(out)[off] = c[i][j][r];
                else
                    static_cast<float *>(out)[off] = float(c[i][j][r]) * scale;
            }
        }
    }
}

// Consecutive work on one XCD follows eight-row strips where possible.
__device__ inline void tile_origin(u32 tile, int ny, int nx, int &y, int &x) {
    if (ny % 8 == 0) {
        y = ((tile / 8 / nx) * 8 + tile % 8) * 128;
        x = (tile / 8 % nx) * 128;
    } else {
        y = (tile / nx) * 128;
        x = (tile % nx) * 128;
    }
}

template<Format F, bool BfOut = false>
__global__ __launch_bounds__(256, 2)
void pingpong_gemm(const uint4 *__restrict__ a, const uint4 *__restrict__ b,
                   void *__restrict__ out, int n, int stride, bool scaled,
                   float scale, const void *res) {
    __shared__ RowPair lds[2][1024];
    int nx = n / 128, ny = gridDim.y;
    u32 id = blockIdx.y * nx + blockIdx.x;
    if (ny % 8 == 0) id = id / 8 + (id % 8) * (ny / 8) * nx;
    int y, x;
    tile_origin(id, ny, nx, y, x);
    pingpong_tile<F, BfOut, false>(a, b, out, n, stride, scaled, scale, res,
                                   lds, y, x, 0, stride, nullptr);
}

struct StreamKPlan {
    u32 prefix, groups, tail_iters;
    u32 scratch_tiles() const { return groups ? groups - 1 : 0; }
};

inline StreamKPlan streamk_plan(u32 tiles, u32 steps) {
    // Two resident CTAs per CU. Reserve at least one CU-wide round for
    // the tail, so a boundary never needs more than two contributors.
    constexpr u32 CUs = 304, round = 2 * CUs;
    if (tiles <= CUs || tiles % CUs == 0 || steps == 1) return {tiles, 0, 0};
    u32 prefix = (tiles - CUs) / round * round;
    return {prefix, CUs, (tiles - prefix) * steps};
}

// Compact the usual eight XCD runs into the prefix. Each XCD still walks
// consecutive tiles in eight-row strips. The suffix starts at tile prefix.
__device__ inline u32 dp_tile(u32 id, u32 prefix, int ny) {
    return ny % 8 == 0 ? id / 8 + (id % 8) * (prefix / 8) : id;
}

template<Format F>
__global__ __launch_bounds__(256, 2)
void pingpong_gemm_dp(const uint4 *__restrict__ a, const uint4 *__restrict__ b,
                      void *__restrict__ out, int ny, int n, int stride, bool scaled, float scale) {
    __shared__ RowPair lds[2][1024];
    int y, x;
    tile_origin(dp_tile(blockIdx.x, gridDim.x, ny), ny, n / 128, y, x);
    pingpong_tile<F, false, false>(a, b, out, n, stride, scaled, scale, nullptr,
                                   lds, y, x, 0, stride, nullptr);
}

// Every group owns >= one tile worth of K iterations. Thus each boundary
// cuts at most one tile and no tile ever needs three contributors. Write
// the prefix unscaled into C, and the suffix into scratch[boundary - 1].
__device__ inline u32 stream_boundary(u32 g, u32 total, u32 groups) {
    return u32(u64(g) * total / groups);
}

template<Format F>
__global__ __launch_bounds__(256, 2)
void pingpong_gemm_streamk(const uint4 *__restrict__ a, const uint4 *__restrict__ b,
                           void *__restrict__ out, Scalar<F> *__restrict__ scratch,
                           int ny, int n, int stride, bool scaled, float scale, u32 prefix, u32 total) {
    __shared__ RowPair lds[2][1024];
    u32 groups = gridDim.x, g = blockIdx.x;
    u32 start = stream_boundary(g, total, groups), stop = stream_boundary(g + 1, total, groups);
    u32 steps = stride / 4;
    for (u32 pos = start; pos < stop;) {
        u32 tile = pos / steps, first = tile * steps;
        u32 limit = first + steps < stop ? first + steps : stop;
        int y, x;
        tile_origin(prefix + tile, ny, n / 128, y, x);
        auto edge = pos == first ? nullptr : scratch + (g - 1) * 128 * 128;
        pingpong_tile<F, false, true>(a, b, out, n, stride, scaled, scale, nullptr,
                                      lds, y, x, 4 * (pos - first), 4 * (limit - first), edge);
        pos = limit;
        if (pos < stop) __syncthreads();  // retire readers before reusing stage zero
    }
}

template<Format F>
__global__ void streamk_reduce(void *out, const Scalar<F> *scratch, int ny, int n,
                               u32 steps, bool scaled, float scale, u32 dp_tiles, u32 total) {
    u32 cut = stream_boundary(blockIdx.x + 1, total, gridDim.x + 1);
    if (cut % steps == 0) return;
    int y, x;
    tile_origin(dp_tiles + cut / steps, ny, n / 128, y, x);
    for (int p = threadIdx.x; p < 128 * 128; p += 256) {
        size_t off = size_t(y + p / 128) * n + x + p % 128;
        Scalar<F> prefix = static_cast<Scalar<F> *>(out)[off];
        Scalar<F> suffix = scratch[blockIdx.x * 128 * 128 + p];
        if constexpr (F == I8) {
            int sum = int(u32(prefix) + u32(suffix));
            if (!scaled) static_cast<int *>(out)[off] = sum;
            else static_cast<float *>(out)[off] = float(sum) * scale;
        } else {
            static_cast<float *>(out)[off] = (prefix + suffix) * scale;
        }
    }
}

template<Format F>
int streamk(hipStream_t stream, void **p, const int *d, const float *f, bool scaled) {
    constexpr int BK = F == BF16 ? 32 : 64;
    int m = d[0], n = d[1], k = d[2];
    if (m <= 0 || n <= 0 || k <= 0 || m % 128 || n % 128 || k % BK || (scaled && !f)
        || !p[0] || !p[1] || !p[2] || (uintptr_t(p[0]) | uintptr_t(p[1])) % 16
        || uintptr_t(p[2]) % 4) return hipErrorInvalidValue;
    size_t tiles = size_t(m / 128) * (n / 128);
    u32 steps = k / BK;
    if (tiles > UINT32_MAX / steps) return hipErrorInvalidValue;
    auto plan = streamk_plan(u32(tiles), steps);
    auto scratch = plan.groups ? static_cast<Scalar<F> *>(p[3]) : nullptr;
    if (plan.groups && (!scratch || uintptr_t(scratch) % 4 || scratch == p[2]))
        return hipErrorInvalidValue;
    auto a = static_cast<const uint4 *>(p[0]);
    auto b = static_cast<const uint4 *>(p[1]);
    float scale = scaled ? f[0] : 1.f;
    if (plan.prefix)
        RUN((pingpong_gemm_dp<F>), plan.prefix, 256, a, b, p[2], m / 128, n,
            int(steps * 4), scaled, scale);
    if (plan.groups) {
        RUN((pingpong_gemm_streamk<F>), plan.groups, 256, a, b, p[2], scratch, m / 128,
            n, int(steps * 4), scaled, scale, plan.prefix, plan.tail_iters);
        RUN((streamk_reduce<F>), plan.scratch_tiles(), 256, p[2], scratch, m / 128, n,
            steps, scaled, scale, plan.prefix, plan.tail_iters);
    }
    return hipSuccess;
}

template<Format F, int Tile, bool Ping = false, bool Previous = false>
int gemm(hipStream_t stream, void **p, const int *d, const float *f) {
    int m = d[0], n = d[1], k = d[2];
    if (m < 1 || n < 1 || k < 1 || k % (F == BF16 ? 16 : 32) || (d[3] && !f))
        return hipErrorInvalidValue;
    if constexpr (Tile == 128) {
        int stride = k / (F == BF16 ? 8 : 16);
        auto a = static_cast<const uint4 *>(p[0]);
        auto b = static_cast<const uint4 *>(p[1]);
        bool scaled = d[3] != 0;
        float scale = scaled ? f[0] : 1.f;
        if ((uintptr_t(p[0]) | uintptr_t(p[1])) % 16) {
            RUN((tiled_gemm<F, 64>), dim3((n - 1) / 64 + 1, (m - 1) / 64 + 1), 256,
                static_cast<u64 *>(p[0]), static_cast<u64 *>(p[1]), p[2], m, n, k, scaled, scale);
        } else if (Ping && size_t(m) * n > 2048 * 2048 &&
                   !(m % 128) && !(n % 128) && !(stride % 4)) {
#ifdef GFX942_WIDE_GEMM
            if (!(n % 256)) {
                RUN((p3_pingpong_gemm<F, 128, 256, F == BF16 ? 32 : 64, 8>),
                    dim3(n / 256, m / 128), 512, a, b, p[2], n, stride, scaled, scale, nullptr);
                return hipSuccess;
            }
#endif
            if constexpr (Previous) {
                RUN((p3_pingpong_gemm<F, 128, 128, F == BF16 ? 32 : 64, 4>),
                    dim3(n / 128, m / 128), 256, a, b, p[2], n, stride, scaled, scale, nullptr);
            } else {
                RUN((pingpong_gemm<F>), dim3(n / 128, m / 128), 256,
                    a, b, p[2], n, stride, scaled, scale, nullptr);
            }
        } else if (m % 128 || n % 64 || stride % 8 || size_t(m) * n < 1024 * 1024) {
            RUN((panel_gemm<F, 32, 32, false>), dim3((n - 1) / 32 + 1, (m - 1) / 32 + 1),
                64, a, b, p[2], m, n, stride, scaled, scale);
        } else if (n % 128 || size_t(m) * n < 4096 * 4096) {
            RUN((panel_gemm<F, 128, 64, true>), dim3(n / 64, m / 128),
                256, a, b, p[2], m, n, stride, scaled, scale);
        } else {
            RUN((panel_gemm<F, 128, 128, true>), dim3(n / 128, m / 128),
                256, a, b, p[2], m, n, stride, scaled, scale);
        }
        return hipSuccess;
    }
    dim3 grid((n - 1) / Tile + 1, (m - 1) / Tile + 1);
    RUN((tiled_gemm<F, Tile>), grid, 256, static_cast<u64 *>(p[0]), static_cast<u64 *>(p[1]),
        p[2], m, n, k, d[3] != 0, d[3] ? f[0] : 1.f);
    return hipSuccess;
}

template<class S>
struct Packed {
    const uint4 *words;
    const S *scales, *offsets;
    // Two adjacent lanes share one group. Low nibble is the first value.
    __device__ inline uint4 load(size_t i, float &s, float &z) const {
        s = float(scales[i / 2]);
        z = offsets ? float(offsets[i / 2]) : 0.f;
        return words[i];
    }
};

template<class S>
Packed<S> packed(void **p) {
    return {static_cast<uint4 *>(p[0]), static_cast<S *>(p[1]), static_cast<S *>(p[2])};
}

// 32 consecutive activations per uint4. Reuse each decoded weight across
// the token tile without materializing a dequantized matrix.
template<int Rows, int Width, class S>
__device__ inline void q4_dot(const float *x, Packed<S> w, size_t row, int k,
                              int live, float (&acc)[Rows]) {
    int lane = threadIdx.x % Width;
    for (int j = lane; j < k / 32; j += Width) {
        float scale, offset;
        uint4 bits = w.load(row * (k / 32) + j, scale, offset);
        u32 words[4] = {bits.x, bits.y, bits.z, bits.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int a = 0; a < 8; ++a) {
                float weight = fmaf(float((words[i] >> (4 * a)) & 15u), scale, offset);
                #pragma unroll
                for (int t = 0; t < Rows; ++t) {
                    if (t < live)
                        acc[t] = fmaf(weight, x[size_t(t) * k + 32 * j + 8 * i + a], acc[t]);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < Rows; ++t) acc[t] = sum_lanes<Width>(acc[t]);
}

template<int Rows, int Width, class S>
__global__ void q4_g64_gemm(const float *x, Packed<S> w, float *out, int m, int n, int k) {
    int col = (blockIdx.x * blockDim.x + threadIdx.x) / Width;
    if (col >= n) return;
    int base = blockIdx.y * Rows;
    float acc[Rows] = {};
    q4_dot<Rows, Width>(x + size_t(base) * k, w, col, k, m - base, acc);
    if (threadIdx.x % Width == 0) {
        #pragma unroll
        for (int t = 0; t < Rows; ++t)
            if (base + t < m) out[size_t(base + t) * n + col] = acc[t];
    }
}

__device__ inline float gated(float gate, float up) {
    return gate / (1.f + expf(-gate)) * up;
}

// Pass 2. A lane owns 32 adjacent nibbles. Decode four at a time to bound
// the live range of x and expose four independent FMA chains per token.
__device__ inline float4 q4_decode4(u32 word, float scale, float offset) {
    return make_float4(fmaf(float(word & 15), scale, offset),
                       fmaf(float((word >> 4) & 15), scale, offset),
                       fmaf(float((word >> 8) & 15), scale, offset),
                       fmaf(float((word >> 12) & 15), scale, offset));
}

__device__ inline void q4_accumulate(float4 &sum, float4 x, float4 weight) {
    sum.x = fmaf(x.x, weight.x, sum.x);
    sum.y = fmaf(x.y, weight.y, sum.y);
    sum.z = fmaf(x.z, weight.z, sum.z);
    sum.w = fmaf(x.w, weight.w, sum.w);
}

template<int Width>
__device__ inline float q4_reduce(float4 sum) {
    float value = (sum.x + sum.y) + (sum.z + sum.w);
    #pragma unroll
    for (int step = Width / 2; step; step >>= 1)
        value += __shfl_down(value, step, Width);
    return value;
}

__device__ inline float mat_f32(uint16_t x) {
    return __builtin_bit_cast(float, u32(x) << 16);
}

__host__ __device__ inline uint16_t mat_bf16(float x) {
    u32 bits = __builtin_bit_cast(u32, x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
    return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

// Proven-finite branchless FP32 -> BF16 RNE conversion for buffers certified
// by SubbyteDequantContractV1 (max(|b_0|, |b_0 + Q*s|) <= 32768.0).
// Bit-identical to mat_bf16() on every finite FP32 input (including -0.0).
// Generic mat_bf16() stays untouched for uncertified / NaN-sentinel paths.
__host__ __device__ inline uint16_t mat_bf16_finite(float x) {
    u32 bits = __builtin_bit_cast(u32, x);
    return uint16_t((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

__device__ inline float4 mat_unpack(u32 a, u32 b) {
    return {mat_f32(uint16_t(a)), mat_f32(uint16_t(a >> 16)),
            mat_f32(uint16_t(b)), mat_f32(uint16_t(b >> 16))};
}

__device__ inline void mat_load8(const uint16_t *x, float4 &a, float4 &b) {
    uint4 bits = *reinterpret_cast<const uint4 *>(x);
    a = mat_unpack(bits.x, bits.y);
    b = mat_unpack(bits.z, bits.w);
}

__device__ inline void mat_load8(const float *x, float4 &a, float4 &b) {
    a = reinterpret_cast<const float4 *>(x)[0];
    b = reinterpret_cast<const float4 *>(x)[1];
}

__device__ inline void mat_store(void *out, const void *res, size_t idx, float x, bool bf16) {
    if (bf16) {
        if (res) x += mat_f32(static_cast<const uint16_t *>(res)[idx]);
        static_cast<uint16_t *>(out)[idx] = mat_bf16(x);
    } else {
        if (res) x += static_cast<const float *>(res)[idx];
        static_cast<float *>(out)[idx] = x;
    }
}

template<class S>
struct alignas(2 * sizeof(S)) Q4Params { S scale, offset; };

template<bool Interleaved, class S>
__device__ inline void q4_params(Packed<S> w, size_t g, float &s, float &z) {
    if constexpr (Interleaved) {
        auto pair = reinterpret_cast<const Q4Params<S> *>(w.scales)[g];
        s = float(pair.scale);
        z = float(pair.offset);
    } else {
        s = float(w.scales[g]);
        z = w.offsets ? float(w.offsets[g]) : 0.f;
    }
}

// Use a native vector for clang's non-temporal intrinsic. HIP uint4 itself
// can be a struct. Activations and metadata use ordinary cached loads.
__device__ inline uint4 stream_weight(const uint4 *p) {
#if defined(__HIP_DEVICE_COMPILE__)
    using Words = u32 __attribute__((ext_vector_type(4)));
    Words v = __builtin_nontemporal_load(reinterpret_cast<const Words *>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return *p;
#endif
}

__device__ inline uint4 q4_weight(const uint4 *p) {
#if !defined(GFX942_Q4_CACHED_LOAD) || GFX942_Q4_CACHED_LOAD
    return *p;
#else
    return stream_weight(p);
#endif
}

template<bool Stream>
__device__ inline uint4 q4_load_weight(const uint4 *p) {
    if constexpr (Stream) return stream_weight(p);
    else return q4_weight(p);
}

__device__ inline float nibble_dot(u32 w, float4 a, float4 b) {
    // Two independent chains. The eight decoded nibbles die with this word.
    float lo = fmaf(float(w & 15), a.x, float((w >> 4) & 15) * a.y);
    float hi = fmaf(float((w >> 16) & 15), b.x, float((w >> 20) & 15) * b.y);
    lo = fmaf(float((w >> 8) & 15), a.z, lo);
    hi = fmaf(float((w >> 24) & 15), b.z, hi);
    return fmaf(float((w >> 12) & 15), a.w, lo) + fmaf(float(w >> 28), b.w, hi);
}

// Adjacent lanes stream adjacent 16-byte halves of one affine group.
// Keep a scalar product per token and panel, plus one shared activation sum.
template<int Width, int Panels, int Rows, bool Interleaved, bool Fast = false, bool Stream = false, class A, class S>
__device__ inline __attribute__((always_inline)) void q4_products(const A *const (&src)[Rows], const Packed<S> (&w)[Panels],
                                   const size_t (&row)[Panels], int k, float (&total)[Panels][Rows]) {
    static_assert(Rows <= 4);
    int stride = k / 32;
    for (int j = threadIdx.x % Width; j < stride; j += Width) {
        uint4 bits[Panels];
        float scale[Panels], bias[Panels];
        #pragma unroll
        for (int p = 0; p < Panels; ++p) {
            size_t index = row[p] * stride + j;
            bits[p] = Fast ? q4_load_weight<Stream>(w[p].words + index) : stream_weight(w[p].words + index);
            q4_params<Interleaved>(w[p], index / 2, scale[p], bias[p]);
        }
        float product[Panels][Rows] = {}, sum[Rows] = {};
        auto consume = [&](int word) {
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                float4 a, b;
                mat_load8(src[r] + 32 * j + 8 * word, a, b);
                sum[r] += ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
                #pragma unroll
                for (int p = 0; p < Panels; ++p)
                    product[p][r] += nibble_dot(bits[p].x, a, b);
            }
            #pragma unroll
            for (int p = 0; p < Panels; ++p)
                bits[p] = make_uint4(bits[p].y, bits[p].z, bits[p].w, 0);
        };
        // Only the single-token dense stream needs four words in flight.
        // Keep expert and multi-row live ranges bounded to one word.
        if constexpr (Fast && Width == 64 && Rows == 1) {
            #pragma unroll
            for (int word = 0; word < 4; ++word) consume(word);
        } else {
            #pragma unroll 1
            for (int word = 0; word < 4; ++word) consume(word);
        }
        #pragma unroll
        for (int p = 0; p < Panels; ++p) {
            #pragma unroll
            for (int r = 0; r < Rows; ++r)
                total[p][r] = fmaf(scale[p], product[p][r], fmaf(bias[p], sum[r], total[p][r]));
        }
    }
    #pragma unroll
    for (int p = 0; p < Panels; ++p) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r) total[p][r] = sum_lanes<Width>(total[p][r]);
    }
}

template<int Width, bool Dual, int Rows, bool Interleaved, bool Fast = false, bool Stream = false, class A, class S>
__device__ inline void q4_vec_dot(const A *const (&src)[Rows], Packed<S> w, Packed<S> w2,
                                  size_t row, size_t row2, int k, float (&result)[Rows]) {
    constexpr int Panels = Dual ? 2 : 1;
    Packed<S> weights[Panels];
    size_t rows[Panels];
    weights[0] = w;
    rows[0] = row;
    if constexpr (Dual) {
        weights[1] = w2;
        rows[1] = row2;
    }
    float total[Panels][Rows] = {};
    q4_products<Width, Panels, Rows, Interleaved, Fast, Stream>(src, weights, rows, k, total);
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        if constexpr (Dual) result[r] = gated(total[0][r], total[1][r]);
        else result[r] = total[0][r];
    }
}

template<int Rows, bool Dual, bool Interleaved, class A, class S, bool Fast = false, bool Stream = false>
__global__ void q4_vec_v2(const A *x, Packed<S> w, Packed<S> w2, void *out, const void *res,
                          int m, int n, int k, bool bf16) {
    int col = (blockIdx.x * blockDim.x + threadIdx.x) / 64;
    if (col >= n) return;
    int first = blockIdx.y * Rows;
    const A *src[Rows];
    float result[Rows];
    #pragma unroll
    for (int r = 0; r < Rows; ++r)
        src[r] = x + size_t(first + r < m ? first + r : first) * k;
    q4_vec_dot<64, Dual, Rows, Interleaved, Fast, Stream>(src, w, w2, col, col, k, result);
    #pragma unroll
    for (int r = 0; r < Rows; ++r)
        if (!(threadIdx.x % 64) && first + r < m)
            mat_store(out, res, size_t(first + r) * n + col, result[r], bf16);
}

template<int Rows, bool Dual, bool Interleaved, class A, class S, bool Stream = false>
__global__ void q4_vec_2col(const A *x, Packed<S> w, Packed<S> up, void *out, const void *res,
                            int m, int n, int k, bool bf16) {
    int col = blockIdx.x * 8 + (threadIdx.x / 64) * 2;
    if (col >= n) return;
    int first = blockIdx.y * Rows;
    const A *src[Rows];
    #pragma unroll
    for (int r = 0; r < Rows; ++r)
        src[r] = x + size_t(first + r < m ? first + r : first) * k;
    constexpr int Panels = Dual ? 4 : 2;
    Packed<S> weights[Panels];
    size_t cols[Panels];
    #pragma unroll
    for (int p = 0; p < Panels; ++p) {
        weights[p] = p < 2 ? w : up;
        cols[p] = col + ((p & 1) && col + 1 < n);
    }
    float total[Panels][Rows] = {};
    q4_products<64, Panels, Rows, Interleaved, true, Stream>(src, weights, cols, k, total);
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (!(threadIdx.x % 64) && col+c < n && first+r < m) {
                float value = total[c][r];
                if constexpr (Dual) value = gated(value, total[2+c][r]);
                mat_store(out, res, size_t(first+r) * n + col+c, value, bf16);
            }
        }
    }
}

template<int Rows, bool GateUp, bool Interleaved, class S>
__device__ inline void expert_rows_v2(const float *x, Packed<S> w, float *out, int expert,
                                     int top, int n, int k, int col, u64 mask) {
    int routes[Rows];
    const float *src[Rows];
    float result[Rows];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        routes[r] = mask ? __builtin_ctzll(mask) : -1;
        mask &= mask - 1;
        int slot = routes[r] < 0 ? 0 : routes[r];
        src[r] = x + size_t(GateUp ? slot / top : slot) * k;
    }
    size_t row = size_t(expert) * (GateUp ? 2 : 1) * n + col;
    q4_vec_dot<32, GateUp, Rows, Interleaved, true>(src, w, w, row, row + n, k, result);
    #pragma unroll
    for (int r = 0; r < Rows; ++r)
        if (!(threadIdx.x % 32) && routes[r] >= 0)
            out[size_t(routes[r]) * n + col] = result[r];
}

template<bool GateUp, bool Interleaved, class S>
__global__ void moe_stream_v2(const float *x, const int *ids, Packed<S> w,
                              float *out, int e, int top, int n, int k, int routes) {
    int route = blockIdx.y, expert = ids[route], lane = threadIdx.x % 64;
    u64 mask = __ballot(lane < routes && ids[lane] == expert);
    int col = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (col >= n) return;
    if (expert < 0 || expert >= e) {
        if (!(lane % 32)) out[size_t(route) * n + col] = NAN;
        return;
    }
    if (route != __builtin_ctzll(mask)) return;
    while (mask) {
        int count = __builtin_popcountll(mask);
        if (count == 1)
            expert_rows_v2<1, GateUp, Interleaved>(x, w, out, expert, top, n, k, col, mask);
        else if (count == 2)
            expert_rows_v2<2, GateUp, Interleaved>(x, w, out, expert, top, n, k, col, mask);
        else
            expert_rows_v2<4, GateUp, Interleaved>(x, w, out, expert, top, n, k, col, mask);
        #pragma unroll
        for (int i = 0; i < 4; ++i) mask &= mask - 1;
    }
}

// Eight float4 vectors per lane. XOR the vector-in-lane with the low
// lane bits so both contiguous writes and stride-eight reads spread over LDS.
__device__ inline int x_slot(int i) { return i ^ ((i >> 3) & 7); }

template<int Rows, int Width, bool Stage, class S, bool Interleaved = false>
__global__ void q4_stream(const float4 *x, Packed<S> w, float *out, int m, int n, int k) {
    constexpr int Chunk = Width * 8;  // float4s per row
    __shared__ float4 tile[Stage ? Rows * Chunk : 1];
    static_assert(!Stage || Rows * Chunk * sizeof(float4) <= 32768);
    int tid = threadIdx.x, lane = tid % Width;
    int col = (blockIdx.x * blockDim.x + tid) / Width;
    int first = blockIdx.y * Rows;
    int stride = k / 4;
    const float4 *src[Rows];
    float4 sums[Rows] = {};
    #pragma unroll
    for (int row = 0; row < Rows; ++row)
        src[row] = x + size_t(first + row < m ? first + row : first) * stride;

    // The staged specialization has no K tail. Every wave must reach both
    // barriers, even on the final partial block of output columns.
    if constexpr (!Stage) {
        if (col >= n) return;
    }
    for (int base = 0; base < stride; base += Chunk) {
        int j = base / 8 + lane;
        bool valid = col < n && j < k / 32;
        float s = 0.f, z = 0.f;
        uint4 bits{};
        if (valid) {
            size_t index = size_t(col) * (k / 32) + j;
            if constexpr (Interleaved) {
                q4_params<true>(w, index / 2, s, z);
                bits = w.words[index];
            } else {
                bits = w.load(index, s, z);
            }
        }
        if constexpr (Stage) {
            if (base) __syncthreads();
            #pragma unroll
            for (int row = 0; row < Rows; ++row) {
                #pragma unroll
                for (int i = 0; i < Chunk; i += 256) {
                    int v = i + tid;
                    tile[row * Chunk + x_slot(v)] = src[row][base + v];
                }
            }
            __syncthreads();
        }
        if (valid) {
            // Keep the packed words in a shift register instead of an
            // addressable array. The row count is static in the hot loop.
            #pragma unroll 2
            for (int word = 0; word < 4; ++word) {
                #pragma unroll
                for (int halfword = 0; halfword < 2; ++halfword) {
                    float4 weight = q4_decode4(bits.x >> (16 * halfword), s, z);
                    int v = 8 * lane + 2 * word + halfword;
                    #pragma unroll
                    for (int row = 0; row < Rows; ++row) {
                        float4 act;
                        if constexpr (Stage) act = tile[row * Chunk + x_slot(v)];
                        else act = src[row][base + v];
                        q4_accumulate(sums[row], act, weight);
                    }
                }
                bits = make_uint4(bits.y, bits.z, bits.w, 0);
            }
        }
    }
    #pragma unroll
    for (int row = 0; row < Rows; ++row) {
        float total = q4_reduce<Width>(sums[row]);
        if (!lane && col < n && first + row < m)
            out[size_t(first + row) * n + col] = total;
    }
}

// V adjacent lanes load one packed row strip.
// A 16-lane write phase varies vector and row % (16/V). Each contributes
// distinct bank bits. MFMA reads fix the fragment and vary row % 16.
template<int V, int Loaders = 16>
__host__ __device__ constexpr int q4_b_slot(int row, int frag) {
    static_assert(V == 2 || V == 4 || V == 8);
    int perm = (row % (16 / V)) * V + (row % 16) / (16 / V);
    // Eight loaders repeat the same four rows twice per write phase.
    // Leave the low two bank-pair bits for the vector and fragment.
    if constexpr (Loaders == 8) perm = (row % 4) * 4 + (row % 16) / 4;
    return row * (8 * V) + (((frag % 8) * V + frag / 8) ^ perm);
}

template<bool Finite = false>
__host__ __device__ inline u32 q4_b_pair_impl(u32 codes, float s, float z) {
    // Native unsigned-nibble v_cvt_f32_ubyte0 path (F3c: 17 insns vs 25, -32% VALU).
    float a = fmaf(float(codes & 15), s, z);
    float b = fmaf(float((codes >> 4) & 15), s, z);
    u32 lo = Finite ? mat_bf16_finite(a) : mat_bf16(a);
    u32 hi = Finite ? mat_bf16_finite(b) : mat_bf16(b);
    return lo | (hi << 16);
}

__host__ __device__ inline u32 q4_b_pair(u32 codes, float s, float z) {
    return q4_b_pair_impl<false>(codes, s, z);
}

__host__ __device__ inline u32 q4_b_pair_finite(u32 codes, float s, float z) {
    return q4_b_pair_impl<true>(codes, s, z);
}

template<bool Finite = false>
__host__ __device__ inline u64 q4_b_frag_impl(u32 codes, float s, float z) {
    return q4_b_pair_impl<Finite>(codes, s, z)
         | (u64(q4_b_pair_impl<Finite>(codes >> 8, s, z)) << 32);
}

__host__ __device__ inline u64 q4_b_frag(u32 codes, float s, float z) {
    return q4_b_frag_impl<false>(codes, s, z);
}

__host__ __device__ inline u64 q4_b_frag_finite(u32 codes, float s, float z) {
    return q4_b_frag_impl<true>(codes, s, z);
}

// A CTA consumes one K strip per barrier. Map consecutive 16-byte loads
// to two separate 64-bit LDS writes. Both row and vector vary on writes,
// only row varies on MFMA reads. Each 16-lane phase covers all bank pairs.
template<int BK>
__host__ __device__ constexpr int dense_slot(int row, int frag) {
    constexpr int V = BK / 8;
    constexpr int W = V < 16 ? V : 16;
    int perm = row % (16 / W) * W + row % 16 / (16 / W);
    return (row / 16 * (BK / 4) + frag) * 16 + (perm ^ ((frag / 2) % 16));
}

template<int Rows, int BK>
struct DenseStrip {
    static constexpr int V = BK / 8, Count = (Rows * V + 255) / 256;
    uint4 data[Count];

    __device__ void fetch(const uint4 *src, int y, int m, int stride, int start, int end) {
        #pragma unroll
        for (int j = 0; j < Count; ++j) {
            int v = threadIdx.x + 256 * j, row = y + v / V, col = start + v % V;
            data[j] = v < Rows * V && row < m && col < end
                ? src[size_t(row) * stride + col] : uint4{};
        }
    }
    __device__ void deposit(u64 *dst) const {
        #pragma unroll
        for (int j = 0; j < Count; ++j) {
            int v = threadIdx.x + 256 * j;
            if (v < Rows * V) {
                uint4 a = data[j];
                dst[dense_slot<BK>(v / V, 2 * (v % V))] = u64(a.x) | (u64(a.y) << 32);
                dst[dense_slot<BK>(v / V, 2 * (v % V) + 1)] = u64(a.z) | (u64(a.w) << 32);
            }
        }
    }
};

// Compact the eight round-robin XCD runs, including a ragged last round.
__device__ inline int xcd_column() {
    unsigned die = blockIdx.x % 8, extra = gridDim.x % 8;
    return blockIdx.x / 8 + die * (gridDim.x / 8) + (die < extra ? die : extra);
}

template<int BK, int BN, int Panels>
__device__ inline int strip_b_slot(int row, int frag) {
    if constexpr (BK == 32) return dense_slot<32>(row, frag);
    else return q4_b_slot<BK/32, BN*Panels*(BK/32)/4>(row, frag);
}

template<int BM, int BN, int BK, int MW, int NW, int Panels>
__device__ inline __attribute__((always_inline)) void strip_mma(const u64 *a, const u64 *b,
                                  f4 (&acc)[Panels][BM / (16*MW)][BN / (16*NW)]) {
    constexpr int M = BM / (16 * MW), N = BN / (16 * NW);
    int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    int y = wave / NW * M * 16 + lane % 16, x = wave % NW * N * 16 + lane % 16;
    #pragma unroll
    for (int t = 0; t < BK / 16; ++t) {
        int frag = t * 4 + lane / 16;
        u64 av[M];
        #pragma unroll
        for (int i = 0; i < M; ++i) av[i] = a[dense_slot<BK>(y + 16*i, frag)];
        #pragma unroll
        for (int p = 0; p < Panels; ++p) {
            #pragma unroll
            for (int j = 0; j < N; ++j) {
                int row = p * BN + x + 16*j;
                u64 bv = b[strip_b_slot<BK,BN,Panels>(row, frag)];
                #pragma unroll
                for (int i = 0; i < M; ++i)
                    acc[p][i][j] = mma<BF16>(av[i], bv, acc[p][i][j]);
            }
        }
    }
}

template<int Panels, int M, int N>
__device__ inline void strip_store(void *out, const void *res, int y, int x, int m, int n,
                                    bool bf16, const f4 (&acc)[Panels][M][N]) {
    int lane = threadIdx.x % 64;
    #pragma unroll
    for (int i = 0; i < M; ++i) {
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int row = y + 16*i + 4*(lane / 16) + r, col = x + 16*j + lane % 16;
                if (row < m && col < n) {
                    float value = acc[0][i][j][r];
                    if constexpr (Panels == 2)
                        value = gated(mat_f32(mat_bf16(value)), mat_f32(mat_bf16(acc[1][i][j][r])));
                    mat_store(out, res, size_t(row) * n + col, value, bf16);
                }
            }
        }
    }
}

template<int BM, int BN = 128>
__global__ __launch_bounds__(256, 2)
void bf16_mfma_gemm_smallm(const uint4 *x, const uint4 *w, void *out, const void *res,
                            int m, int n, int k, bool bf16) {
    constexpr int MW = BM == 16 ? 1 : 2, NW = 4 / MW;
    constexpr int M = BM / (16*MW), N = BN / (16*NW);
    __shared__ u64 stage[2][(BM + BN) * 8];
    int y = (blockIdx.y + blockIdx.z * gridDim.y) * BM, col = xcd_column() * BN;
    if (y >= m) return;
    DenseStrip<BM,32> a;
    DenseStrip<BN,32> b;
    f4 acc[1][M][N] = {};
    int stride = k / 8;
    a.fetch(x, y, m, stride, 0, stride);
    b.fetch(w, col, n, stride, 0, stride);
    for (int base = 0, s = 0; base < stride; base += 4, s ^= 1) {
        a.deposit(stage[s]);
        b.deposit(stage[s] + BM * 8);
        __syncthreads();
        if (base + 4 < stride) {
            a.fetch(x, y, m, stride, base + 4, stride);
            b.fetch(w, col, n, stride, base + 4, stride);
        }
        strip_mma<BM,BN,32,MW,NW>(stage[s], stage[s] + BM * 8, acc);
    }
    int wave = threadIdx.x / 64;
    strip_store(out, res, y + wave / NW * M * 16, col + wave % NW * N * 16, m, n, bf16, acc);
}

struct Q4Vector {
    uint4 bits;
    float scale, bias;

    template<bool Interleaved, bool AlwaysCached = false, class S>
    __device__ void fetch(Packed<S> w, int col, int n, int stride, int v, int end) {
        bits = {};
        scale = bias = 0;
        if (col < n && v < end) {
            size_t idx = size_t(col) * stride + v;
            bits = AlwaysCached ? w.words[idx] : q4_weight(w.words + idx);
            q4_params<Interleaved>(w, idx / 2, scale, bias);
        }
    }

    __device__ Q4Vector from_lane(int src) const {
        return {make_uint4(__shfl(bits.x,src,64), __shfl(bits.y,src,64),
                           __shfl(bits.z,src,64), __shfl(bits.w,src,64)),
                __shfl(scale,src,64), __shfl(bias,src,64)};
    }

    __device__ u64 fragment(int t) const {
        u32 word = t < 2 ? bits.x : t < 4 ? bits.y : t < 6 ? bits.z : bits.w;
        return q4_b_frag(word >> (16 * (t & 1)), scale, bias);
    }

    template<bool Finite>
    __device__ u64 fragment_t(int t) const {
        u32 word = t < 2 ? bits.x : t < 4 ? bits.y : t < 6 ? bits.z : bits.w;
        return q4_b_frag_impl<Finite>(word >> (16 * (t & 1)), scale, bias);
    }
};

using HalfPanel = Packed<__half>;

// BM16 needs no B sharing. Each wave owns a 16-column by 128-channel
// panel. Transpose the packed vectors within the wave, then consume eight
// fragments directly. A follows the same K permutation as B. At BM64 the
// M waves share the decoded B strip, and consume K in linear order.
template<int BM, int BN, int Panels, bool Finite = false>
struct Q4Tile {
    static constexpr bool Direct = BM == 16;
    static constexpr int NW = BN == 16 ? 1 : 2;
    static constexpr int Split = Direct ? 4 / NW : 1, MW = 4 / (Split * NW);
    static constexpr int M = BM / (16*MW), N = BN / (16*NW);
    // Two resident CTAs must fit in 64 KiB, including both stages.
    static constexpr int BK = Direct ? Split * 128 : (BN == 128 ? 32 : 64);
    static constexpr int V = BK / 32;
    static_assert(!Direct || (BN <= 32 && N == 1));
    static constexpr int Loaders = Direct ? 64 : BN * Panels * V / 4;
    static_assert(Loaders == 8 || Loaders == 16 || Loaders == 32 || Loaders == 64);
    union Storage {
        u64 stage[2][(BM + (Direct ? 0 : Panels * BN)) * (BK / 4)];
        f4 partial[4][Panels][64];
    };
    static_assert(sizeof(Storage) <= 32768);
    DenseStrip<BM,BK> a;
    Q4Vector weight[Direct ? Panels : 1];

    __device__ static int vector_id(int tid) {
        return tid / 64 * Loaders + tid % Loaders;
    }

    template<bool Interleaved, class S>
    __device__ void fetch(const uint4 *x, Packed<S> w, Packed<S> up, int m, int n, int k,
                          int y, int col, int64_t start, int64_t end) {
        a.fetch(x, y, m, k / 8, int(start / 8), int(end / 8));
        int tid = threadIdx.x;
        if constexpr (Direct) {
            int row = tid / 64 / Split * 16 + tid % 64 / 4;
            int v = int(start / 32) + tid / 64 % Split * 4 + tid % 4;
            #pragma unroll
            for (int p = 0; p < Panels; ++p)
                weight[p].template fetch<Interleaved, Finite>(p ? up : w, col + row, n, k/32, v, int(end/32));
        } else {
            int v = vector_id(tid), row = v / V;
            weight[0] = {};
            if (tid % 64 < Loaders)
                weight[0].template fetch<Interleaved, Finite>(row >= BN ? up : w, col + row % BN,
                                                              n, k/32, int(start/32) + v%V, int(end/32));
        }
    }

    template<bool Interleaved, class S>
    __device__ __attribute__((always_inline)) void run(Storage &lds, const uint4 *x, Packed<S> w, Packed<S> up, void *out,
                        const void *res, int m, int n, int k, bool bf16, int y, int col,
                        int begin, int end) {
        int tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
        f4 acc[Panels][M][N] = {};
        int64_t end64 = end;
        fetch<Interleaved>(x, w, up, m, n, k, y, col, int64_t(begin), end64);
        #pragma unroll 1
        for (int64_t base = begin, s = 0; base < end64; base += BK, s ^= 1) {
            u64 *a_tile = lds.stage[s], *b_tile = a_tile + BM * (BK / 4);
            Q4Vector current[Direct ? Panels : 1];
            #pragma unroll
            for (int p = 0; p < (Direct ? Panels : 1); ++p)
                current[p] = weight[p];
            a.deposit(a_tile);
            if (base + BK < end64) fetch<Interleaved>(x, w, up, m, n, k, y, col, base + BK, end64);
            if constexpr (Direct) {
                int src = (lane % 16) * 4 + lane / 16;
                #pragma unroll
                for (int p = 0; p < Panels; ++p) current[p] = current[p].from_lane(src);
                __syncthreads();
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    int frag = (wave % Split * 4 + lane / 16) * 8 + t;
                    u64 av = a_tile[dense_slot<BK>(lane % 16, frag)];
                    #pragma unroll
                    for (int p = 0; p < Panels; ++p)
                        acc[p][0][0] = mma<BF16>(av, current[p].template fragment_t<Finite>(t), acc[p][0][0]);
                }
            } else {
                // Keep coalesced 128-bit loads even for skinny panels. Share
                // each vector across up to eight lanes before doing the FMAs.
                constexpr int Frags = 8 * Loaders / 64;
                int v = vector_id(tid), first = lane / Loaders * Frags;
                if constexpr (Loaders < 64) current[0] = current[0].from_lane(lane % Loaders);
                #pragma unroll
                for (int j = 0; j < Frags; ++j) {
                    int t = first + j;
                    b_tile[strip_b_slot<BK,BN,Panels>(v/V, 8*(v%V) + t)] = current[0].template fragment_t<Finite>(t);
                }
                __syncthreads();
                strip_mma<BM,BN,BK,MW,NW>(a_tile, b_tile, acc);
            }
        }
        if constexpr (Direct) {
            __syncthreads();
            #pragma unroll
            for (int p = 0; p < Panels; ++p) lds.partial[wave][p][lane] = acc[p][0][0];
            __syncthreads();
            if (wave % Split) return;
            #pragma unroll
            for (int j = 1; j < Split; ++j) {
                #pragma unroll
                for (int p = 0; p < Panels; ++p) acc[p][0][0] += lds.partial[wave+j][p][lane];
            }
        }
        strip_store(out, res, y + wave / Split / NW * M * 16,
                    col + wave / Split % NW * N * 16, m, n, bf16, acc);
    }
};

template<int BM, int BN, bool Interleaved, class S>
__global__ __launch_bounds__(256, 2)
void q4_g64_mfma_gemm(const uint4 *x, Packed<S> w, void *out, const void *res,
                      int m, int n, int k, bool bf16, int splits) {
    using Tile = Q4Tile<BM,BN,1>;
    __shared__ typename Tile::Storage lds;
    int tile = blockIdx.y + blockIdx.z * gridDim.y;
    int y = tile / splits * BM, part = tile % splits;
    if (y >= m) return;
    if (splits > 1) out = static_cast<float *>(out) + size_t(part) * m * n;
    int span = k / splits;
    Tile{}.template run<Interleaved>(lds, x, w, w, out, res, m, n, k, bf16, y,
                                     xcd_column()*BN, part*span, (part+1)*span);
}

__global__ void q4_split_reduce(const float *partial, void *out, const void *res,
                                size_t count, int splits, bool bf16) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float sum = partial[i];
    for (int j = 1; j < splits; ++j) sum += partial[j * count + i];
    mat_store(out, res, i, sum, bf16);
}

template<int BM>
__global__ __launch_bounds__(256, 2)
void q4_g64_mfma_qkv(const uint4 *x, HalfPanel q, HalfPanel key, HalfPanel v,
                     uint16_t *yq, uint16_t *yk, uint16_t *yv, int m, int nq, int nk, int k) {
    using Tile = Q4Tile<BM,16,1>;
    __shared__ typename Tile::Storage lds;
    int col = xcd_column() * 16, y = blockIdx.y * BM;
    bool query = col < nq, value = col >= nq + nk;
    Tile{}.template run<true>(lds, x, query ? q : value ? v : key, q,
                              query ? yq : value ? yv : yk, nullptr, m, query ? nq : nk,
                              k, true, y, col - (query ? 0 : value ? nq + nk : nq), 0, k);
}

template<int BM>
__global__ __launch_bounds__(256, 2)
void q4_g64_mfma_dual(const uint4 *x, HalfPanel gate, HalfPanel up, uint16_t *out,
                      int m, int n, int k) {
    using Tile = Q4Tile<BM,32,2>;
    __shared__ typename Tile::Storage lds;
    Tile{}.template run<true>(lds, x, gate, up, out, nullptr, m, n, k, true,
                              blockIdx.y * BM, xcd_column() * 32, 0, k);
}

// Certified proven-finite MFMA entry points (F3c: SubbyteDequantContractV1,
// max(|b_0|, |b_0 + 15*s|) <= 32768.0). Always use cached MFMA loads (F2:
// immune to GFX942_Q4_CACHED_LOAD=0 via AlwaysCached=true).
template<int BM, int BN, bool Interleaved, class S>
__global__ __launch_bounds__(256, 2)
void q4_g64_mfma_finite_gemm(const uint4 *x, Packed<S> w, void *out, const void *res,
                             int m, int n, int k, bool bf16, int splits) {
    using Tile = Q4Tile<BM, BN, 1, true>;
    __shared__ typename Tile::Storage lds;
    int64_t tile = int64_t(blockIdx.y) + int64_t(blockIdx.z) * gridDim.y;
    int64_t y64 = (tile / splits) * BM;
    int part = int(tile % splits);
    if (y64 >= m) return;
    int y = int(y64);
    if (splits > 1) out = static_cast<float *>(out) + size_t(part) * size_t(m) * size_t(n);
    int span = k / splits;
    Tile{}.template run<Interleaved>(lds, x, w, w, out, res, m, n, k, bf16, y,
                                     xcd_column() * BN, part * span, (part + 1) * span);
}

template<int BM>
__global__ __launch_bounds__(256, 2)
void q4_g64_mfma_finite_qkv(const uint4 *x, HalfPanel q, HalfPanel key, HalfPanel v,
                            uint16_t *yq, uint16_t *yk, uint16_t *yv, int m, int nq, int nk, int k) {
    using Tile = Q4Tile<BM, 16, 1, true>;
    __shared__ typename Tile::Storage lds;
    int64_t col64 = int64_t(xcd_column()) * 16;
    int64_t y64 = int64_t(blockIdx.y) * BM;
    if (y64 >= m) return;
    int64_t nq64 = nq, nk64 = nk;
    bool query = col64 < nq64, value = col64 >= nq64 + nk64;
    int local_col = int(col64 - (query ? 0 : value ? nq64 + nk64 : nq64));
    Tile{}.template run<true>(lds, x, query ? q : value ? v : key, q,
                              query ? yq : value ? yv : yk, nullptr, m, query ? nq : nk,
                              k, true, int(y64), local_col, 0, k);
}

template<int BM>
__global__ __launch_bounds__(256, 2)
void q4_g64_mfma_finite_dual(const uint4 *x, HalfPanel gate, HalfPanel up, uint16_t *out,
                             int m, int n, int k) {
    using Tile = Q4Tile<BM, 32, 2, true>;
    __shared__ typename Tile::Storage lds;
    int64_t y64 = int64_t(blockIdx.y) * BM;
    if (y64 >= m) return;
    Tile{}.template run<true>(lds, x, gate, up, out, nullptr, m, n, k, true,
                              int(y64), xcd_column() * 32, 0, k);
}

// One wave elects the first route for an expert. All its outputs are
// scattered back to the original route slots, keeping the final sum ordered.
template<bool GateUp, int Width, int Rows, class S>
__device__ inline void expert_rows(const float4 *x, Packed<S> w, float *out, int expert,
                                   int top, int n, int k, int col, u64 mask) {
    constexpr int Panels = GateUp ? 2 : 1;
    int lane = threadIdx.x % Width;
    int routes[Rows];
    const float4 *src[Rows];
    float4 sums[Panels][Rows] = {};
    #pragma unroll
    for (int row = 0; row < Rows; ++row) {
        // The three-route tail uses a safe fourth read with no store.
        routes[row] = mask ? __builtin_ctzll(mask) : -1;
        mask &= mask - 1;
        int slot = routes[row] < 0 ? 0 : routes[row];
        src[row] = x + size_t(GateUp ? slot / top : slot) * (k / 4);
    }
    size_t first = size_t(expert) * Panels * n + col;
    for (int j = lane; j < k / 32; j += Width) {
        uint4 bits[Panels];
        float s[Panels], z[Panels];
        #pragma unroll
        for (int p = 0; p < Panels; ++p)
            bits[p] = w.load((first + p * n) * (k / 32) + j, s[p], z[p]);
        #pragma unroll 2
        for (int word = 0; word < 4; ++word) {
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                float4 weights[Panels];
                #pragma unroll
                for (int p = 0; p < Panels; ++p)
                    weights[p] = q4_decode4(bits[p].x >> (16 * part), s[p], z[p]);
                #pragma unroll
                for (int row = 0; row < Rows; ++row) {
                    float4 act = src[row][8 * j + 2 * word + part];
                    #pragma unroll
                    for (int p = 0; p < Panels; ++p)
                        q4_accumulate(sums[p][row], act, weights[p]);
                }
            }
            #pragma unroll
            for (int p = 0; p < Panels; ++p)
                bits[p] = make_uint4(bits[p].y, bits[p].z, bits[p].w, 0);
        }
    }
    #pragma unroll
    for (int row = 0; row < Rows; ++row) {
        float value = q4_reduce<Width>(sums[0][row]);
        if constexpr (GateUp) value = gated(value, q4_reduce<Width>(sums[1][row]));
        if (!lane && routes[row] >= 0)
            out[size_t(routes[row]) * n + col] = value;
    }
}

template<bool GateUp, int Width, class S>
__global__ void moe_stream(const float4 *x, const int *ids, Packed<S> w,
                           float *out, int e, int top, int n, int k, int routes) {
    int route = blockIdx.y, expert = ids[route];
    int lane = threadIdx.x % 64;
    u64 mask = __ballot(lane < routes && ids[lane] == expert);
    int col = (blockIdx.x * blockDim.x + threadIdx.x) / Width;
    if (col >= n) return;
    if (expert < 0 || expert >= e) {
        if (lane % Width == 0) out[size_t(route) * n + col] = NAN;
        return;
    }
    if (route != __builtin_ctzll(mask)) return;
    // At most four occurrences for top-k without replacement and m <= 4.
    // Also handle arbitrary repeated indices in larger windows.
    while (mask) {
        int count = __builtin_popcountll(mask);
        if (count == 1)
            expert_rows<GateUp, Width, 1>(x, w, out, expert, top, n, k, col, mask);
        else if (count == 2)
            expert_rows<GateUp, Width, 2>(x, w, out, expert, top, n, k, col, mask);
        else
            expert_rows<GateUp, Width, 4>(x, w, out, expert, top, n, k, col, mask);
        #pragma unroll
        for (int i = 0; i < 4; ++i) mask &= mask - 1;
    }
}

// A route is a (token, expert slot) pair. The gate/up pass fuses SwiGLU.
// The down pass stores per-route contributions for deterministic reduction.
template<bool GateUp, int Width, class S>
__global__ void moe_q4_g64_decode(const float *x, const int *ids, Packed<S> w,
                                  float *out, int e, int top, int n, int k) {
    int col = (blockIdx.x * blockDim.x + threadIdx.x) / Width;
    if (col >= n) return;
    int route = blockIdx.y;
    int expert = ids[route];
    size_t dest = size_t(route) * n + col;
    if (expert < 0 || expert >= e) {
        if (threadIdx.x % Width == 0) out[dest] = NAN;
        return;
    }
    x += size_t(GateUp ? route / top : route) * k;
    size_t row = size_t(expert) * (GateUp ? 2 : 1) * n + col;
    float a[1] = {}, b[1] = {};
    q4_dot<1, Width>(x, w, row, k, 1, a);
    if constexpr (GateUp) q4_dot<1, Width>(x, w, row + n, k, 1, b);
    if (threadIdx.x % Width == 0)
        out[dest] = GateUp ? gated(a[0], b[0]) : a[0];
}

__global__ void moe_sum(const float *partial, const float *probs, float *out, int top, int n) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) return;
    float value = 0;
    for (int t = 0; t < top; ++t) {
        size_t route = size_t(blockIdx.y) * top + t;
        value = fmaf(partial[route * n + col], probs[route], value);
    }
    out[size_t(blockIdx.y) * n + col] = value;
}

// Each split stores [max, mass, weighted sum[D]]. With zero mass the max
// field is ignored. This permits more splits than visible keys.
template<int D, int Chunk>
__global__ void cascade_attn_split(const float *q, const float *k, const float *v,
                                    float *tmp, int heads, int kv, int prefix, int splits) {
    constexpr int V = D / 64;
    int lane = threadIdx.x, row = blockIdx.y, split = blockIdx.x;
    int end = prefix + row / heads + 1;
    int key_head = (row % heads) / (heads / kv);
    int first = int(size_t(end) * split / splits);
    int last = int(size_t(end) * (split + 1) / splits);
    float query[V], value[V] = {};
    #pragma unroll
    for (int i = 0; i < V; ++i) query[i] = q[size_t(row) * D + i * 64 + lane];
    float peak = -INFINITY, mass = 0;
    for (int start = first; start < last; start += Chunk) {
        float dot[Chunk] = {};
        float next = peak;
        #pragma unroll
        for (int j = 0; j < Chunk; ++j) {
            if (start + j < last) {
                size_t off = (size_t(start + j) * kv + key_head) * D + lane;
                #pragma unroll
                for (int i = 0; i < V; ++i) dot[j] = fmaf(query[i], k[off + i * 64], dot[j]);
                dot[j] = sum_lanes(dot[j]) * rsqrtf(float(D));
                next = fmaxf(next, dot[j]);
            }
        }
        float keep = expf(peak - next);
        mass *= keep;
        #pragma unroll
        for (int i = 0; i < V; ++i) value[i] *= keep;
        #pragma unroll
        for (int j = 0; j < Chunk; ++j) {
            if (start + j < last) {
                float p = expf(dot[j] - next);
                mass += p;
                size_t off = (size_t(start + j) * kv + key_head) * D + lane;
                #pragma unroll
                for (int i = 0; i < V; ++i) value[i] = fmaf(p, v[off + i * 64], value[i]);
            }
        }
        peak = next;
    }
    tmp += (size_t(row) * splits + split) * (D + 2);
    if (!lane) {
        tmp[0] = peak;
        tmp[1] = mass;
    }
    #pragma unroll
    for (int i = 0; i < V; ++i) tmp[2 + i * 64 + lane] = value[i];
}

template<int D>
__global__ void cascade_attn_reduce(const float *tmp, float *out, int splits) {
    int row = blockIdx.x, col = threadIdx.x;
    tmp += size_t(row) * splits * (D + 2);
    float peak = -INFINITY, mass = 0, value = 0;
    for (int j = 0; j < splits; ++j, tmp += D + 2) {
        if (tmp[1] == 0) continue;
        float next = fmaxf(peak, tmp[0]);
        float keep = expf(peak - next), scale = expf(tmp[0] - next);
        mass = mass * keep + tmp[1] * scale;
        value = value * keep + tmp[2 + col] * scale;
        peak = next;
    }
    out[size_t(row) * D + col] = value / mass;
}

template<class... Ptr>
inline bool aligned4(Ptr... p) {
    return ((reinterpret_cast<uintptr_t>(p) | ...) & 15) == 0;
}

__device__ inline float dot4(float4 a, float4 b, float x = 0) {
    return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, fmaf(a.x, b.x, x))));
}

__device__ inline float4 weighted4(float4 a, float keep, float4 b, float weight) {
    return {fmaf(b.x, weight, a.x * keep), fmaf(b.y, weight, a.y * keep),
            fmaf(b.z, weight, a.z * keep), fmaf(b.w, weight, a.w * keep)};
}

// The two statistics make the split stride only 8-byte aligned.
// Merge interleaved token groups once, after their online softmax loops.
template<int Lanes>
__device__ inline float group_scale(float &peak, float mass) {
    float old = peak;
    #pragma unroll
    for (int bit = Lanes; bit < 64; bit *= 2)
        peak = fmaxf(peak, __shfl_xor(peak, bit, 64));
    return mass ? expf(old - peak) : 0.f;
}

template<int Lanes>
__device__ inline float group_sum(float x) {
    #pragma unroll
    for (int bit = Lanes; bit < 64; bit *= 2)
        x += __shfl_xor(x, bit, 64);
    return x;
}

template<int D, int Heads, bool Prefetch = false>
__global__ void cascade_attn_split_vec(const float4 *q, const float4 *k, const float4 *v,
                                        float2 *tmp, int heads, int kv, int prefix, int splits) {
    constexpr int Lanes = D == 256 ? 32 : 16;
    constexpr int Groups = 64 / Lanes, V = D / (4 * Lanes);
    int lane = threadIdx.x % Lanes, group = threadIdx.x / Lanes;
    int row = blockIdx.y * Heads, split = blockIdx.x;
    int end = prefix + row / heads + 1;
    int key_head = (row % heads) / (heads / kv);
    int first = int(size_t(end) * split / splits);
    int last = int(size_t(end) * (split + 1) / splits);
    float4 query[Heads][V], value[Heads][V] = {};
    float peak[Heads], mass[Heads] = {};
    #pragma unroll
    for (int h = 0; h < Heads; ++h) {
        peak[h] = -INFINITY;
        #pragma unroll
        for (int i = 0; i < V; ++i)
            query[h][i] = q[size_t(row + h) * (D / 4) + i * Lanes + lane];
    }
    float4 upcoming_key[V], upcoming_val[V];
    if constexpr (Prefetch) {
        if (first + group < last) {
            size_t off = (size_t(first + group) * kv + key_head) * (D / 4) + lane;
            #pragma unroll
            for (int i = 0; i < V; ++i) {
                upcoming_key[i] = k[off + i * Lanes];
                upcoming_val[i] = v[off + i * Lanes];
            }
        }
    }
    for (int t = first + group; t < last; t += Groups) {
        size_t off = (size_t(t) * kv + key_head) * (D / 4) + lane;
        float4 key[V], val[V];
        #pragma unroll
        for (int i = 0; i < V; ++i) {
            if constexpr (Prefetch) {
                key[i] = upcoming_key[i];
                val[i] = upcoming_val[i];
                // Stay inside this split, including the ragged causal end.
                if (t + Groups < last) {
                    size_t next = off + size_t(Groups) * kv * (D / 4) + i * Lanes;
                    upcoming_key[i] = k[next];
                    upcoming_val[i] = v[next];
                }
            } else {
                key[i] = k[off + i * Lanes];
                val[i] = v[off + i * Lanes];
            }
        }
        #pragma unroll
        for (int h = 0; h < Heads; ++h) {
            float dot = 0;
            #pragma unroll
            for (int i = 0; i < V; ++i) dot = dot4(query[h][i], key[i], dot);
            float score = sum_lanes<Lanes>(dot) * rsqrtf(float(D));
            float next = fmaxf(peak[h], score);
            float keep = expf(peak[h] - next), weight = expf(score - next);
            mass[h] = mass[h] * keep + weight;
            peak[h] = next;
            #pragma unroll
            for (int i = 0; i < V; ++i)
                value[h][i] = weighted4(value[h][i], keep, val[i], weight);
        }
    }
    #pragma unroll
    for (int h = 0; h < Heads; ++h) {
        auto dest = tmp + (size_t(row + h) * splits + split) * (D / 2 + 1);
        float scale = group_scale<Lanes>(peak[h], mass[h]);
        float total = group_sum<Lanes>(mass[h] * scale);
        if (!threadIdx.x) dest[0] = {peak[h], total};
        #pragma unroll
        for (int i = 0; i < V; ++i) {
            float4 x = value[h][i];
            float2 a = {group_sum<Lanes>(x.x * scale), group_sum<Lanes>(x.y * scale)};
            float2 b = {group_sum<Lanes>(x.z * scale), group_sum<Lanes>(x.w * scale)};
            if (!group) {
                int j = 1 + 2 * (i * Lanes + lane);
                dest[j] = a;
                dest[j + 1] = b;
            }
        }
    }
}

// One wave per 16 output columns, eight splits in flight. Each eight-lane
// group reads a contiguous 64 bytes from the weighted sum.
template<int D>
__global__ void cascade_attn_reduce_vec(const float2 *tmp, float2 *out, int splits) {
    int row = blockIdx.y, col = blockIdx.x * 8 + threadIdx.x % 8;
    int group = threadIdx.x / 8;
    float peak = -INFINITY, mass = 0;
    float2 value = {};
    for (int j = group; j < splits; j += 8) {
        auto src = tmp + (size_t(row) * splits + j) * (D / 2 + 1);
        float2 stats = src[0];
        if (!stats.y) continue;
        float2 x = src[1 + col];
        float next = fmaxf(peak, stats.x);
        float keep = expf(peak - next), weight = expf(stats.x - next);
        mass = mass * keep + stats.y * weight;
        value.x = value.x * keep + x.x * weight;
        value.y = value.y * keep + x.y * weight;
        peak = next;
    }
    float scale = group_scale<8>(peak, mass);
    float total = group_sum<8>(mass * scale);
    float a = group_sum<8>(value.x * scale), b = group_sum<8>(value.y * scale);
    if (!group) out[size_t(row) * (D / 2) + col] = {a / total, b / total};
}

template<int D, int Chunk, bool Prefetch>
int attention(hipStream_t stream, void **p, const int *d, bool split, bool reduce) {
    int m = d[0], heads = d[1], kv = d[2], prefix = d[4], splits = d[5];
    if (m < 1 || heads < 1 || kv < 1 || heads % kv || prefix < 0 || splits < 1)
        return hipErrorInvalidValue;
    auto tmp = static_cast<float *>(p[3]);
    if constexpr (Chunk == 4) {
        if (aligned4(tmp) && (!split || aligned4(p[0], p[1], p[2])) && (!reduce || aligned4(p[4]))) {
            auto partial = reinterpret_cast<float2 *>(tmp);
            if (split) {
                auto at = [p](int i) { return static_cast<const float4 *>(p[i]); };
                if ((heads / kv) % 4 == 0) {
                    RUN((cascade_attn_split_vec<D, 4, Prefetch>), dim3(splits, m * heads / 4), 64,
                        at(0), at(1), at(2), partial, heads, kv, prefix, splits);
                } else {
                    RUN((cascade_attn_split_vec<D, 1, Prefetch>), dim3(splits, m * heads), 64,
                        at(0), at(1), at(2), partial, heads, kv, prefix, splits);
                }
            }
            if (reduce) {
                RUN((cascade_attn_reduce_vec<D>), dim3(D / 16, m * heads), 64,
                    partial, static_cast<float2 *>(p[4]), splits);
            }
            return hipSuccess;
        }
    }
    if (split) {
        RUN((cascade_attn_split<D, Chunk>), dim3(splits, m * heads), 64,
            static_cast<float *>(p[0]), static_cast<float *>(p[1]), static_cast<float *>(p[2]),
            tmp, heads, kv, prefix, splits);
    }
    if (reduce) {
        RUN((cascade_attn_reduce<D>), m * heads, D, tmp, static_cast<float *>(p[4]), splits);
    }
    return hipSuccess;
}

// Each wave holds a value row of state in registers across all verification
// steps. The journal shares the normalized key and gamma arrays with the
// input. Only the residual writes u need a separate buffer.
template<int Width>
__global__ void deltanet_verify(const float *state, const float *q, const float *k,
                                 const float *v, const float *beta, const float *gamma,
                                 float *y, float *u, int m, int hv, int hk, int dv, int dk) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / Width;
    if (row >= hv * dv) return;
    int lane = threadIdx.x % Width, h = row / dv;
    float s[256 / Width];
    for (int i = lane; i < dk; i += Width) s[i / Width] = state[size_t(row) * dk + i];
    for (int t = 0; t < m; ++t) {
        size_t head = size_t(t) * hv + h;
        size_t key = (size_t(t) * hk + h / (hv / hk)) * dk;
        size_t value = size_t(t) * hv * dv + row;
        float projection = 0;
        for (int i = lane; i < dk; i += Width) {
            s[i / Width] *= gamma[head];
            projection = fmaf(s[i / Width], k[key + i], projection);
        }
        float residual = beta[head] * (v[value] - sum_lanes<Width>(projection));
        float output = 0;
        for (int i = lane; i < dk; i += Width) {
            s[i / Width] = fmaf(residual, k[key + i], s[i / Width]);
            output = fmaf(s[i / Width], q[key + i], output);
        }
        output = sum_lanes<Width>(output);
        if (!lane) {
            u[value] = residual;
            y[value] = output;
        }
    }
}

__global__ void deltanet_commit(const float *state, const float *k, const float *u,
                                 const float *gamma, float *out, int accepted,
                                 int hv, int hk, int dv, int dk, const int *length) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(hv) * dv * dk) return;
    int row = idx / dk, h = row / dv;
    if (length && *length < accepted) accepted = *length;
    float s = state[idx];
    for (int t = 0; t < accepted; ++t) {
        size_t key = (size_t(t) * hk + h / (hv / hk)) * dk + idx % dk;
        s = fmaf(u[size_t(t) * hv * dv + row], k[key], gamma[size_t(t) * hv + h] * s);
    }
    out[idx] = s;
}

__global__ void rmsnorm(const float *x, const float *w, float *y, int d, float eps) {
    __shared__ float waves[4];
    int tid = threadIdx.x;
    size_t base = size_t(blockIdx.x) * d;
    float total = 0;
    for (int i = tid; i < d; i += 256)
        total = fmaf(x[base + i], x[base + i], total);
    total = sum_lanes(total);
    if (tid % 64 == 0) waves[tid / 64] = total;
    __syncthreads();
    float norm = rsqrtf((waves[0] + waves[1] + waves[2] + waves[3]) / d + eps);
    for (int i = tid; i < d; i += 256)
        y[base + i] = x[base + i] * norm * (w ? w[i] : 1.f);
}

__global__ void swiglu(const float *gu, float *y, int rows, int width) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(rows) * width) return;
    size_t gate = i + i / width * width;
    y[i] = gated(gu[gate], gu[gate + width]);
}

__global__ void rope(const float *x, float *out, int heads, int d,
                     int rotary, int position, float theta) {
    size_t base = size_t(blockIdx.x) * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        if (i >= rotary) {
            out[base + i] = x[base + i];
        } else if (i < rotary / 2) {
            float angle = (position + int(blockIdx.x) / heads) * powf(theta, -2.f * i / rotary);
            float s, c;
            sincosf(angle, &s, &c);
            float a = x[base + i], b = x[base + i + rotary / 2];
            out[base + i] = a * c - b * s;
            out[base + i + rotary / 2] = b * c + a * s;
        }
    }
}

__global__ void vec_add(const float *x, const float *b, float *out, u32 count) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = x[i] + b[i];
}

// Caller zeroes the sticky flag before a series of checks.
__global__ void verify_zero_u64(const u64 *data, u32 *flag, size_t bytes) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < bytes / 8) {
        if (data[i]) atomicOr(flag, 1u);
    } else if (i == bytes / 8) {
        const auto *tail = reinterpret_cast<const unsigned char *>(data);
        for (size_t j = i * 8; j < bytes; ++j)
            if (tail[j]) atomicOr(flag, 1u);
    }
}

__global__ void check_finite(const float *x, u32 *flag, u32 count) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && !isfinite(x[i])) atomicOr(flag, 1u);
}

// Each row stays in registers through verification. Width divides both
// the physical wave and the number of four-float vectors in the row.
template<int D, int Width>
__global__ void deltanet_verify_vec(const float4 *state, const float4 *q, const float4 *k,
                                     const float *v, const float *beta, const float *gamma,
                                     float *y, float *u, int m, int hv, int hk, int dv) {
    constexpr int V = D / (4 * Width);
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / Width;
    if (row >= hv * dv) return;
    int lane = threadIdx.x % Width, h = row / dv, kh = h / (hv / hk);
    float4 s[V];
    #pragma unroll
    for (int i = 0; i < V; ++i) s[i] = state[size_t(row) * (D / 4) + lane + i * Width];
    for (int t = 0; t < m; ++t) {
        size_t head = size_t(t) * hv + h, value = size_t(t) * hv * dv + row;
        size_t key = (size_t(t) * hk + kh) * (D / 4) + lane;
        float decay = gamma[head], projection = 0;
        float4 key_part[V], query[V];
        #pragma unroll
        for (int i = 0; i < V; ++i) {
            key_part[i] = k[key + i * Width];
            query[i] = q[key + i * Width];
            float4 a = s[i];
            s[i] = {a.x * decay, a.y * decay, a.z * decay, a.w * decay};
            projection = dot4(s[i], key_part[i], projection);
        }
        float write = beta[head] * (v[value] - sum_lanes<Width>(projection));
        float output = 0;
        #pragma unroll
        for (int i = 0; i < V; ++i) {
            s[i] = weighted4(s[i], 1.f, key_part[i], write);
            output = dot4(s[i], query[i], output);
        }
        output = sum_lanes<Width>(output);
        if (!lane) {
            u[value] = write;
            y[value] = output;
        }
    }
}

template<int D>
__global__ void deltanet_commit_vec(const float4 *state, const float4 *k, const float *u,
                                     const float *gamma, float4 *out, int accepted,
                                     int hv, int hk, int dv, const int *length) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(hv) * dv * (D / 4)) return;
    int row = idx / (D / 4), h = row / dv, kh = h / (hv / hk);
    if (length && *length < accepted) accepted = *length;
    float4 s = state[idx];
    for (int t = 0; t < accepted; ++t) {
        size_t key = (size_t(t) * hk + kh) * (D / 4) + idx % (D / 4);
        s = weighted4(s, gamma[size_t(t) * hv + h], k[key], u[size_t(t) * hv * dv + row]);
    }
    out[idx] = s;
}

template<int Waves, int V>
__global__ void rmsnorm_vec(const float4 *x, const float4 *w, float4 *y, int width, float eps) {
    int tid = threadIdx.x;
    size_t base = size_t(blockIdx.x) * width;
    float4 values[V];
    float total = 0;
    #pragma unroll
    for (int i = 0; i < V; ++i) {
        int col = tid + i * Waves * 64;
        if (col < width) {
            values[i] = x[base + col];
            total = dot4(values[i], values[i], total);
        }
    }
    total = sum_lanes(total);
    if constexpr (Waves > 1) {
        __shared__ float partial[Waves];
        if (!(tid % 64)) partial[tid / 64] = total;
        __syncthreads();
        total = 0;
        #pragma unroll
        for (int i = 0; i < Waves; ++i) total += partial[i];
    }
    float norm = rsqrtf(total / (width * 4) + eps);
    #pragma unroll
    for (int i = 0; i < V; ++i) {
        int col = tid + i * Waves * 64;
        if (col < width) {
            float4 a = values[i];
            float4 b = w ? w[col] : float4{1.f, 1.f, 1.f, 1.f};
            y[base + col] = {a.x * norm * b.x, a.y * norm * b.y, a.z * norm * b.z, a.w * norm * b.w};
        }
    }
}

__global__ void swiglu_vec(const float4 *gu, float4 *y, int width) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    size_t i = size_t(blockIdx.y) * width + col;
    size_t gate = size_t(blockIdx.y) * (2 * width) + col;
    float4 a = gu[gate], b = gu[gate + width];
    y[i] = {gated(a.x, b.x), gated(a.y, b.y), gated(a.z, b.z), gated(a.w, b.w)};
}

__device__ inline float2 rotate_pair(float a, float b, int i, int rotary, int pos, float theta) {
    float s, c;
    sincosf(pos * powf(theta, -2.f * i / rotary), &s, &c);
    return {a * c - b * s, b * c + a * s};
}

__global__ void rope_vec(const float4 *x, float4 *out, int heads, int d,
                         int rotary, int position, float theta) {
    size_t base = size_t(blockIdx.x) * (d / 4);
    int half_vecs = rotary / 8, pos = position + int(blockIdx.x) / heads;
    for (int j = threadIdx.x; j < half_vecs; j += blockDim.x) {
        float4 a = x[base + j], b = x[base + j + half_vecs];
        float2 p = rotate_pair(a.x, b.x, 4 * j, rotary, pos, theta);
        float2 q = rotate_pair(a.y, b.y, 4 * j + 1, rotary, pos, theta);
        float2 r = rotate_pair(a.z, b.z, 4 * j + 2, rotary, pos, theta);
        float2 s = rotate_pair(a.w, b.w, 4 * j + 3, rotary, pos, theta);
        out[base + j] = {p.x, q.x, r.x, s.x};
        out[base + j + half_vecs] = {p.y, q.y, r.y, s.y};
    }
    if (x != out) {
        for (int j = rotary / 4 + threadIdx.x; j < d / 4; j += blockDim.x)
            out[base + j] = x[base + j];
    }
}

__global__ void vec_add4(const float4 *x, const float4 *b, float4 *out, u32 count) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float4 a = x[i], v = b[i];
    out[i] = {a.x + v.x, a.y + v.y, a.z + v.z, a.w + v.w};
}

inline unsigned blocks(size_t count, unsigned threads = 256) {
    return unsigned((count + threads - 1) / threads);
}

// Each eight-lane group computes one affine range and writes eight words.
// Encode against the rounded half parameters that the consumer will read.
__global__ void quantize_bf16_to_q4_g64(const uint16_t *x, u32 *packed, __half *s,
                                       __half *z, size_t words) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= words) return;
    uint4 bits = reinterpret_cast<const uint4 *>(x)[i];
    float4 a = mat_unpack(bits.x, bits.y), b = mat_unpack(bits.z, bits.w);
    float values[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float low = INFINITY, high = -INFINITY;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        low = fminf(low, values[j]);
        high = fmaxf(high, values[j]);
    }
    #pragma unroll
    for (int step = 4; step; step >>= 1) {
        low = fminf(low, __shfl_xor(low, step, 8));
        high = fmaxf(high, __shfl_xor(high, step, 8));
    }
    __half offset = __half(low), scale = __half((high - low) / 15.f);
    if (high > low && float(scale) == 0) scale = __half(0x1p-24f);
    if (!(i % 8)) {
        if (z) {
            s[i / 8] = scale;
            z[i / 8] = offset;
        } else {
            reinterpret_cast<Q4Params<__half> *>(s)[i / 8] = {scale, offset};
        }
    }
    u32 word = 0;
    float divisor = float(scale) > 0 ? float(scale) : 1.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float code = nearbyintf((values[j] - float(offset)) / divisor);
        word |= u32(fminf(15.f, fmaxf(0.f, code))) << (4 * j);
    }
    packed[i] = word;
}

__global__ void dequantize_q4_g64_to_bf16_vec(const u32 *data, const Q4Params<__half> *meta,
                                             uint4 *out, size_t words) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= words) return;
    auto pair = meta[i / 8];
    u32 word = data[i];
    float s = float(pair.scale), z = float(pair.offset);
    out[i] = make_uint4(q4_b_pair(word,s,z), q4_b_pair(word >> 8,s,z),
                        q4_b_pair(word >> 16,s,z), q4_b_pair(word >> 24,s,z));
}

__global__ void dequantize_q4_g64_to_bf16_finite_vec(const u32 *data, const Q4Params<__half> *meta,
                                                     uint4 *out, size_t words) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= words) return;
    auto pair = meta[i / 8];
    u32 word = data[i];
    float s = float(pair.scale), z = float(pair.offset);
    out[i] = make_uint4(q4_b_pair_finite(word, s, z), q4_b_pair_finite(word >> 8, s, z),
                        q4_b_pair_finite(word >> 16, s, z), q4_b_pair_finite(word >> 24, s, z));
}

__global__ void dequantize_q4_g64_to_bf16(const u32 *data, const Q4Params<__half> *meta,
                                         uint16_t *out, size_t words) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= words) return;
    auto pair = meta[i / 8];
    u32 word = data[i];
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        out[i * 8 + j] = mat_bf16(fmaf(float((word >> (4 * j)) & 15),
                                       float(pair.scale), float(pair.offset)));
}

// Reduce-scatter four rows in the same descending XOR order as sum_lanes.
// Each half keeps two rows, then each quarter keeps one. Only its leader
// stores. Wave64 needs 2 + 1 + 4 shuffles per panel instead of 4 * 6.
template<int Width>
__device__ inline float m4_reduce(float a, float b, float c, float d) {
    bool high = threadIdx.x & (Width / 2), odd = threadIdx.x & (Width / 4);
    float even_row = (high ? c : a) + __shfl_xor(high ? a : c, Width / 2, Width);
    float odd_row = (high ? d : b) + __shfl_xor(high ? b : d, Width / 2, Width);
    float row = (odd ? odd_row : even_row)
              + __shfl_xor(odd ? even_row : odd_row, Width / 4, Width);
    return sum_lanes<Width / 4>(row);
}

// CDNA3 packed FP32 helpers (2x FP32 FMA/inst on gfx942), with exact
// host-side fallback for CPU unit tests.
struct M4F2 {
    float x, y;
};

__device__ __host__ inline M4F2 m4_pk_fma(M4F2 a, M4F2 b, M4F2 c) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx942__)
    using f2 = float __attribute__((ext_vector_type(2)));
    f2 va = {a.x, a.y}, vb = {b.x, b.y}, vc = {c.x, c.y}, vr;
    asm("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(vr) : "v"(va), "v"(vb), "v"(vc));
    return {vr[0], vr[1]};
#else
    return {fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y)};
#endif
}

__device__ __host__ inline M4F2 m4_pk_add(M4F2 a, M4F2 b) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx942__)
    using f2 = float __attribute__((ext_vector_type(2)));
    f2 va = {a.x, a.y}, vb = {b.x, b.y}, vr;
    asm("v_pk_add_f32 %0, %1, %2" : "=v"(vr) : "v"(va), "v"(vb));
    return {vr[0], vr[1]};
#else
    return {a.x + b.x, a.y + b.y};
#endif
}

__device__ inline M4F2 m4_unpack2(u32 a) {
    return {__uint_as_float((a & 0xffffu) << 16), __uint_as_float(a & 0xffff0000u)};
}

__device__ __host__ inline u32 m4_select_word(uint4 bits, int word) {
    return word == 0 ? bits.x : word == 1 ? bits.y : word == 2 ? bits.z : bits.w;
}

// Flat-pointer CDNA3 packed FP32 core for M4 linear/dual/QKV. Keeping the
// base pointers flat and selecting words without shifting removes the
// HalfPanel indirection and 48 VGPR moves/iter seen on MI300X.
template<int Width, int Cols, bool Dual, bool Stream>
__device__ inline __attribute__((always_inline))
void m4_flat_dots(const uint16_t *__restrict__ x,
                  const uint4 *__restrict__ w0, const __half *__restrict__ m0,
                  const uint4 *__restrict__ w1, const __half *__restrict__ m1,
                  size_t col, int k, int span, float (&result)[Dual ? Cols * 2 : Cols]) {
    constexpr int Panels = Dual ? Cols * 2 : Cols;
    const uint4 *__restrict__ act = reinterpret_cast<const uint4 *__restrict__>(x);
    const Q4Params<__half> *__restrict__ meta0 = reinterpret_cast<const Q4Params<__half> *__restrict__>(m0);
    const Q4Params<__half> *__restrict__ meta1 = reinterpret_cast<const Q4Params<__half> *__restrict__>(m1);
    M4F2 total[Panels][4] = {};
    int begin = blockIdx.y * span, end = begin + span;
    int s32 = k / 32, s64 = k / 64, sk = k / 8;
    for (int j = begin + threadIdx.x % Width; j < end; j += Width) {
        uint4 bits[Panels];
        #pragma unroll
        for (int p = 0; p < Panels; ++p) {
            const uint4 *__restrict__ base = (Dual && p >= Cols) ? w1 : w0;
            const uint4 *__restrict__ ptr = base + (col + size_t(p % Cols)) * s32 + j;
            bits[p] = Stream ? stream_weight(ptr) : *ptr;
        }
        M4F2 product[Panels][4] = {}, sum[4] = {};
        #pragma unroll 1
        for (int word = 0; word < 4; ++word) {
            M4F2 a0[4], a1[4], a2[4], a3[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint4 raw = act[r * sk + 4*j + word];
                a0[r] = m4_unpack2(raw.x);
                a1[r] = m4_unpack2(raw.y);
                a2[r] = m4_unpack2(raw.z);
                a3[r] = m4_unpack2(raw.w);
                sum[r] = m4_pk_add(sum[r], m4_pk_add(m4_pk_add(a0[r], a1[r]), m4_pk_add(a2[r], a3[r])));
            }
            #pragma unroll
            for (int p = 0; p < Panels; ++p) {
                u32 code = m4_select_word(bits[p], word);
                M4F2 qw0 = {float(code & 15), float((code >> 4) & 15)};
                M4F2 qw1 = {float((code >> 8) & 15), float((code >> 12) & 15)};
                M4F2 qw2 = {float((code >> 16) & 15), float((code >> 20) & 15)};
                M4F2 qw3 = {float((code >> 24) & 15), float(code >> 28)};
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    M4F2 acc = product[p][r];
                    acc = m4_pk_fma(qw0, a0[r], acc);
                    acc = m4_pk_fma(qw1, a1[r], acc);
                    acc = m4_pk_fma(qw2, a2[r], acc);
                    acc = m4_pk_fma(qw3, a3[r], acc);
                    product[p][r] = acc;
                }
            }
        }
        #pragma unroll
        for (int p = 0; p < Panels; ++p) {
            const Q4Params<__half> *__restrict__ mb = (Dual && p >= Cols) ? meta1 : meta0;
            Q4Params<__half> pair = mb[(col + size_t(p % Cols)) * s64 + j / 2];
            M4F2 sc = {float(pair.scale), float(pair.scale)};
            M4F2 bz = {float(pair.offset), float(pair.offset)};
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                total[p][r] = m4_pk_fma(sc, product[p][r], m4_pk_fma(bz, sum[r], total[p][r]));
        }
    }
    #pragma unroll
    for (int p = 0; p < Panels; ++p)
        result[p] = m4_reduce<Width>(total[p][0].x + total[p][0].y,
                                    total[p][1].x + total[p][1].y,
                                    total[p][2].x + total[p][2].y,
                                    total[p][3].x + total[p][3].y);
}

// span counts 32-element half-groups per split. Always use full K as
// the row stride, including for the second and subsequent partials.
template<int Width, bool Stream, int Panels>
__device__ inline __attribute__((always_inline))
void m4_dots(const uint16_t *__restrict__ x, const HalfPanel (&w)[Panels], const size_t (&cols)[Panels],
             int k, int span, float (&result)[Panels]) {
    const uint4 *__restrict__ act = reinterpret_cast<const uint4 *__restrict__>(x);
    M4F2 total[Panels][4] = {};
    int begin = blockIdx.y * span, end = begin + span;
    int s32 = k / 32, s64 = k / 64, sk = k / 8;
    for (int j = begin + threadIdx.x % Width; j < end; j += Width) {
        uint4 bits[Panels];
        #pragma unroll
        for (int p = 0; p < Panels; ++p) {
            const uint4 *__restrict__ ptr = w[p].words + cols[p] * s32 + j;
            bits[p] = Stream ? stream_weight(ptr) : *ptr;
        }
        M4F2 product[Panels][4] = {}, sum[4] = {};
        // One word in flight. Unpack all four activations once per word and
        // reuse them across every panel using CDNA3 packed FP32 FMAs.
        #pragma unroll 1
        for (int word = 0; word < 4; ++word) {
            M4F2 a0[4], a1[4], a2[4], a3[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint4 raw = act[r * sk + 4*j + word];
                a0[r] = m4_unpack2(raw.x);
                a1[r] = m4_unpack2(raw.y);
                a2[r] = m4_unpack2(raw.z);
                a3[r] = m4_unpack2(raw.w);
                sum[r] = m4_pk_add(sum[r], m4_pk_add(m4_pk_add(a0[r], a1[r]), m4_pk_add(a2[r], a3[r])));
            }
            #pragma unroll
            for (int p = 0; p < Panels; ++p) {
                u32 code = m4_select_word(bits[p], word);
                M4F2 w0 = {float(code & 15), float((code >> 4) & 15)};
                M4F2 w1 = {float((code >> 8) & 15), float((code >> 12) & 15)};
                M4F2 w2 = {float((code >> 16) & 15), float((code >> 20) & 15)};
                M4F2 w3 = {float((code >> 24) & 15), float(code >> 28)};
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    M4F2 acc = product[p][r];
                    acc = m4_pk_fma(w0, a0[r], acc);
                    acc = m4_pk_fma(w1, a1[r], acc);
                    acc = m4_pk_fma(w2, a2[r], acc);
                    acc = m4_pk_fma(w3, a3[r], acc);
                    product[p][r] = acc;
                }
            }
        }
        // Form just one scale/offset pair at a time, after the packed words die.
        #pragma unroll
        for (int p = 0; p < Panels; ++p) {
            float scale, bias;
            q4_params<true>(w[p], cols[p] * s64 + j / 2, scale, bias);
            M4F2 sc = {scale, scale}, bz = {bias, bias};
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                total[p][r] = m4_pk_fma(sc, product[p][r], m4_pk_fma(bz, sum[r], total[p][r]));
        }
    }
    #pragma unroll
    for (int p = 0; p < Panels; ++p)
        result[p] = m4_reduce<Width>(total[p][0].x + total[p][0].y,
                                    total[p][1].x + total[p][1].y,
                                    total[p][2].x + total[p][2].y,
                                    total[p][3].x + total[p][3].y);
}

template<int Width, int Cols, bool Dual, bool Stream>
__device__ inline __attribute__((always_inline))
void m4_linear(const uint16_t *__restrict__ x, HalfPanel w, HalfPanel up, void *__restrict__ out,
               const void *__restrict__ res, int n, int k, int span, bool bf16) {
    int col = (blockIdx.x * (256 / Width) + threadIdx.x / Width) * Cols;
    if (col >= n) return;  // Multi-column launches require N divisible by Cols.
    constexpr int Panels = Cols * (Dual ? 2 : 1);
    float result[Panels];
    m4_flat_dots<Width, Cols, Dual, Stream>(x, w.words, w.scales, up.words, up.scales,
                                            size_t(col), k, span, result);
    if (threadIdx.x % (Width / 4) == 0) {
        int row = threadIdx.x % Width / (Width / 4);
        #pragma unroll
        for (int c = 0; c < Cols; ++c) {
            float value = result[c];
            if constexpr (Dual) value = gated(value, result[Cols+c]);
            mat_store(out, res, (size_t(blockIdx.y)*4 + row)*n + col+c, value, bf16);
        }
    }
}

// Fast flat-argument M4 specializations (unsplit): eliminating HalfPanel
// structs, span/blockIdx.y args, and unused residual args drops dual_m4 from
// 1.62 ms -> 1.40 ms on MI300X (36 layers, 2.04 GB cold L2).
template<int Cols, bool Dual, bool Stream>
__global__ __launch_bounds__(256)
void q4_g64_gemv_m4_flat(const uint4 *__restrict__ x,
                         const uint4 *__restrict__ w0, const Q4Params<__half> *__restrict__ m0,
                         const uint4 *__restrict__ w1, const Q4Params<__half> *__restrict__ m1,
                         uint16_t *__restrict__ out, const uint16_t *__restrict__ res, int n, int k) {
    int col = (blockIdx.x * 4 + threadIdx.x / 64) * Cols;
    if (col >= n) return;
    constexpr int P = Dual ? Cols * 2 : Cols;
    int s32 = k / 32, s64 = k / 64, sk = k / 8;
    M4F2 tot[P][4] = {};
    for (int j = threadIdx.x % 64; j < s32; j += 64) {
        uint4 bits[P];
        #pragma unroll
        for (int p = 0; p < P; ++p) {
            const uint4 *__restrict__ base = (Dual && p >= Cols) ? w1 : w0;
            const uint4 *__restrict__ wp = base + size_t(col + (p % Cols)) * s32 + j;
            bits[p] = Stream ? stream_weight(wp) : *wp;
        }
        M4F2 prod[P][4] = {}, sum[4] = {};
        #pragma unroll 1
        for (int word = 0; word < 4; ++word) {
            M4F2 a0[4], a1[4], a2[4], a3[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint4 rx = x[r * sk + 4 * j + word];
                a0[r] = m4_unpack2(rx.x);
                a1[r] = m4_unpack2(rx.y);
                a2[r] = m4_unpack2(rx.z);
                a3[r] = m4_unpack2(rx.w);
                sum[r] = m4_pk_add(sum[r], m4_pk_add(m4_pk_add(a0[r], a1[r]), m4_pk_add(a2[r], a3[r])));
            }
            #pragma unroll
            for (int p = 0; p < P; ++p) {
                u32 code = m4_select_word(bits[p], word);
                M4F2 qw0 = {float(code & 15), float((code >> 4) & 15)};
                M4F2 qw1 = {float((code >> 8) & 15), float((code >> 12) & 15)};
                M4F2 qw2 = {float((code >> 16) & 15), float((code >> 20) & 15)};
                M4F2 qw3 = {float((code >> 24) & 15), float(code >> 28)};
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    M4F2 acc = prod[p][r];
                    acc = m4_pk_fma(qw0, a0[r], acc);
                    acc = m4_pk_fma(qw1, a1[r], acc);
                    acc = m4_pk_fma(qw2, a2[r], acc);
                    acc = m4_pk_fma(qw3, a3[r], acc);
                    prod[p][r] = acc;
                }
            }
        }
        #pragma unroll
        for (int p = 0; p < P; ++p) {
            const Q4Params<__half> *__restrict__ mb = (Dual && p >= Cols) ? m1 : m0;
            Q4Params<__half> hp = mb[size_t(col + (p % Cols)) * s64 + j / 2];
            M4F2 sc = {float(hp.scale), float(hp.scale)};
            M4F2 bz = {float(hp.offset), float(hp.offset)};
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                tot[p][r] = m4_pk_fma(sc, prod[p][r], m4_pk_fma(bz, sum[r], tot[p][r]));
        }
    }
    float vals[Cols], ups[Cols];
    #pragma unroll
    for (int c = 0; c < Cols; ++c) {
        vals[c] = m4_reduce<64>(tot[c][0].x + tot[c][0].y, tot[c][1].x + tot[c][1].y,
                                tot[c][2].x + tot[c][2].y, tot[c][3].x + tot[c][3].y);
        if constexpr (Dual)
            ups[c] = m4_reduce<64>(tot[Cols+c][0].x + tot[Cols+c][0].y, tot[Cols+c][1].x + tot[Cols+c][1].y,
                                   tot[Cols+c][2].x + tot[Cols+c][2].y, tot[Cols+c][3].x + tot[Cols+c][3].y);
    }
    if ((threadIdx.x & 15) == 0) {
        int row = (threadIdx.x >> 4) & 3;
        #pragma unroll
        for (int c = 0; c < Cols; ++c) {
            float v = vals[c];
            size_t idx = size_t(row) * n + col + c;
            if constexpr (Dual) {
                v = gated(v, ups[c]);
            } else if (res) {
                v += mat_f32(res[idx]);
            }
            out[idx] = mat_bf16(v);
        }
    }
}

template<int Width, int Cols, bool Stream>
__global__ __launch_bounds__(256)
void q4_g64_gemv_m4(const uint16_t *__restrict__ x, HalfPanel w, void *__restrict__ out,
                    const void *__restrict__ res, int n, int k, int span, bool bf16) {
    m4_linear<Width, Cols, false, Stream>(x, w, w, out, res, n, k, span, bf16);
}

// One writer per element, with the residual and rounding applied exactly once.
__global__ void q4_m4_split_reduce(const float *partial, void *out, const void *res,
                                   int count, int splits, bool bf16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float value = partial[i] + partial[count+i];
    if (splits == 4) {
        value += partial[2*count+i];
        value += partial[3*count+i];
    }
    mat_store(out, res, i, value, bf16);
}

template<int Width, int Cols, bool Stream>
__global__ __launch_bounds__(256)
void q4_g64_gemv_dual_m4(const uint16_t *__restrict__ x, HalfPanel gate, HalfPanel up,
                         uint16_t *__restrict__ out, int n, int k) {
    m4_linear<Width, Cols, true, Stream>(x, gate, up, out, nullptr, n, k, k/32, true);
}

// Keep panel selection uniform across a CTA, including for ragged N. This
// lets scalar registers hold the selected input and output base addresses.
template<int Width, int Cols = 1>
__host__ __device__ inline unsigned m4_qkv_blocks(int n) {
    constexpr unsigned waves = 256 / Width;
    constexpr unsigned span = waves * Cols;
    return (unsigned(n) + span - 1) / span;
}

template<int Width, bool Stream, int Cols = 1>
__global__ __launch_bounds__(256)
void q4_g64_gemv_qkv_m4(const uint16_t *__restrict__ x, HalfPanel q, HalfPanel key, HalfPanel v,
                        uint16_t *__restrict__ yq, uint16_t *__restrict__ yk,
                        uint16_t *__restrict__ yv, int nq, int nk, int k) {
    unsigned qb = m4_qkv_blocks<Width, Cols>(nq), kb = m4_qkv_blocks<Width, Cols>(nk);
    bool query = blockIdx.x < qb, value = blockIdx.x >= qb + kb;
    unsigned block = blockIdx.x - (query ? 0 : value ? qb + kb : qb);
    unsigned col = (block * (256 / Width) + threadIdx.x / Width) * Cols;
    unsigned n = query ? nq : nk;
    if (col >= n) return;
    const uint4 *__restrict__ wp = query ? q.words : value ? v.words : key.words;
    const __half *__restrict__ mp = query ? q.scales : value ? v.scales : key.scales;
    float result[Cols];
    m4_flat_dots<Width, Cols, false, Stream>(x, wp, mp, wp, mp, size_t(col), k, k/32, result);
    if (threadIdx.x % (Width / 4) == 0) {
        int row = threadIdx.x % Width / (Width / 4);
        auto out = query ? yq : value ? yv : yk;
        #pragma unroll
        for (int c = 0; c < Cols; ++c)
            out[size_t(row)*n + col + c] = mat_bf16(result[c]);
    }
}

// BF16 vocabulary projection. Issue two independent streaming reads per
// iteration and reuse each cached activation across both output columns.
__global__ void bf16_gemv_m4(const uint4 *x, const uint4 *w, float *out, int n, int k) {
    int col = blockIdx.x * 8 + threadIdx.x / 64 * 2;
    if (col >= n) return;
    int stride = k / 8;
    w += size_t(col) * stride;
    float lo[2][4] = {}, hi[2][4] = {};
    #pragma unroll 1
    for (int j = threadIdx.x % 64; j < stride; j += 64) {
        uint4 bits[] = {stream_weight(w + j), stream_weight(w + stride + j)};
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint4 a = x[r*stride + j];
            float4 l = mat_unpack(a.x, a.y), h = mat_unpack(a.z, a.w);
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                lo[c][r] = dot4(l, mat_unpack(bits[c].x, bits[c].y), lo[c][r]);
                hi[c][r] = dot4(h, mat_unpack(bits[c].z, bits[c].w), hi[c][r]);
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        float value = m4_reduce<64>(lo[c][0]+hi[c][0], lo[c][1]+hi[c][1],
                                    lo[c][2]+hi[c][2], lo[c][3]+hi[c][3]);
        if (threadIdx.x % 16 == 0) out[size_t(threadIdx.x / 16 % 4)*n + col+c] = value;
    }
}

// Each weight vector serves the full token tile. Two independent dot chains
// cover the low and high halves, or the gate and up projections.
template<int Width, bool Gate, int Rows, class A>
__device__ inline void bf_stream_dot(const A *const (&src)[Rows], const uint4 *w, const uint4 *up,
                                     size_t row, int k, float (&result)[Rows]) {
    static_assert(Rows <= 4);
    constexpr int Loads = Rows == 1 && !Gate ? 2 : 1;
    float a[Rows] = {}, b[Rows] = {};
    int stride = k / 8;
    w += row * stride;
    if constexpr (Gate) up += row * stride;
    for (int j = threadIdx.x % Width; j < stride; j += Width * Loads) {
        uint4 first = stream_weight(w + j), second{};
        if constexpr (Gate) second = stream_weight(up + j);
        if constexpr (Loads == 2) {
            if (j + Width < stride) second = stream_weight(w + j + Width);
        }
        #pragma unroll
        for (int i = 0; i < Loads; ++i) {
            int index = j + Width * i;
            if (index >= stride) break;
            uint4 bits = i ? second : first;
            float4 lo = mat_unpack(bits.x, bits.y), hi = mat_unpack(bits.z, bits.w);
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                float4 x, y;
                mat_load8(src[r] + 8 * index, x, y);
                if constexpr (Gate) {
                    a[r] += dot4(x, lo) + dot4(y, hi);
                    b[r] += dot4(x, mat_unpack(second.x, second.y))
                          + dot4(y, mat_unpack(second.z, second.w));
                } else {
                    a[r] = dot4(x, lo, a[r]);
                    b[r] = dot4(y, hi, b[r]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        if constexpr (Gate) result[r] = gated(sum_lanes<Width>(a[r]), sum_lanes<Width>(b[r]));
        else result[r] = sum_lanes<Width>(a[r] + b[r]);
    }
}

template<int Rows, bool Gate, class A>
__device__ inline void bf_projection(const A *x, const uint4 *w, const uint4 *up,
                                     void *out, const void *res, int col, int m, int n, int k, bool bf16) {
    if (col >= n) return;
    int first = blockIdx.y * Rows;
    const A *src[Rows];
    float result[Rows];
    #pragma unroll
    for (int r = 0; r < Rows; ++r)
        src[r] = x + size_t(first + r < m ? first + r : first) * k;
    bf_stream_dot<64, Gate, Rows>(src, w, up, col, k, result);
    #pragma unroll
    for (int r = 0; r < Rows; ++r)
        if (!(threadIdx.x % 64) && first + r < m)
            mat_store(out, res, size_t(first + r) * n + col, result[r], bf16);
}

template<int Rows, class A>
__global__ void bf16_gemv_vec(const A *x, const uint4 *w, void *out, const void *res,
                              int m, int n, int k, bool bf16) {
    int col = blockIdx.x * 4 + threadIdx.x / 64;
    bf_projection<Rows, false>(x, w, nullptr, out, res, col, m, n, k, bf16);
}

template<int Rows>
__global__ void bf16_gemv_gate_up_silu(const uint16_t *x, const uint4 *gate, const uint4 *up,
                                      uint16_t *y, int m, int n, int k) {
    int col = blockIdx.x * 4 + threadIdx.x / 64;
    bf_projection<Rows, true>(x, gate, up, y, nullptr, col, m, n, k, true);
}

template<int Rows>
__global__ void bf16_gemv_qkv(const uint16_t *x, const uint4 *q, const uint4 *key, const uint4 *v,
                              uint16_t *yq, uint16_t *yk, uint16_t *yv, int m, int nq, int nk, int k) {
    int col = blockIdx.x * 4 + threadIdx.x / 64;
    bool query = col < nq, value = col >= nq + nk;
    int index = query ? col : col - nq - (value ? nk : 0);
    bf_projection<Rows, false>(x, query ? q : value ? v : key, nullptr,
                               query ? yq : value ? yv : yk, nullptr,
                               index, m, query ? nq : nk, k, true);
}

// The first nk rows produce three dots from one activation stream. The
// remaining rows only produce queries. All three matrices stay disjoint.
template<int Rows, bool Fast, bool Stream = false>
__global__ void q4_g64_gemv_qkv(const uint16_t *x, HalfPanel q, HalfPanel key, HalfPanel v,
                                uint16_t *yq, uint16_t *yk, uint16_t *yv, int m, int nq, int nk, int k) {
    unsigned col = blockIdx.x * 4 + threadIdx.x / 64;
    if (col >= unsigned(nq)) return;
    int first = blockIdx.y * Rows;
    const uint16_t *src[Rows];
    #pragma unroll
    for (int r = 0; r < Rows; ++r)
        src[r] = x + size_t(first + r < m ? first + r : first) * k;
    if (col < unsigned(nk)) {
        HalfPanel panels[] = {q, key, v};
        size_t indices[] = {col, col, col};
        float total[3][Rows] = {};
        q4_products<64, 3, Rows, true, Fast, Stream>(src, panels, indices, k, total);
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (!(threadIdx.x % 64) && first + r < m) {
                size_t token = first + r;
                yq[token * nq + col] = mat_bf16(total[0][r]);
                yk[token * nk + col] = mat_bf16(total[1][r]);
                yv[token * nk + col] = mat_bf16(total[2][r]);
            }
        }
    } else {
        float result[Rows];
        q4_vec_dot<64, false, Rows, true, Fast, Stream>(src, q, q, col, col, k, result);
        #pragma unroll
        for (int r = 0; r < Rows; ++r)
            if (!(threadIdx.x % 64) && first + r < m)
                yq[size_t(first + r) * nq + col] = mat_bf16(result[r]);
    }
}

// One wave computes 16x64, padding incomplete M/N fragments in registers.
// The FP32 input mode rounds each operand at the BF16 MFMA boundary.
template<class A>
__global__ void bf16_matmul_bf16w(const A *x, const u64 *w, void *out, const void *res,
                                  int m, int n, int k, bool bf16) {
    int lane = threadIdx.x, y = blockIdx.y * 16, x0 = blockIdx.x * 64 + lane % 16;
    int row = y + lane % 16;
    f4 c[4] = {};
    #pragma unroll 4
    for (int j = lane / 16; j < k / 4; j += 4) {
        u64 a = 0;
        if (row < m) {
            auto src = x + size_t(row) * k + 4 * j;
            if constexpr (std::is_same<A, float>::value) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) a |= u64(mat_bf16(src[i])) << (16 * i);
            } else {
                a = *reinterpret_cast<const u64 *>(src);
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int col = x0 + i * 16;
            u64 b = col < n ? w[size_t(col) * (k / 4) + j] : 0;
            c[i] = mma<BF16>(a, b, c[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int col = x0 + i * 16;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int token = y + (lane / 16) * 4 + r;
            if (token < m && col < n)
                mat_store(out, res, size_t(token) * n + col, c[i][r], bf16);
        }
    }
}

// Host-only choices, resolved at graph capture. A replay never reads the environment.
enum class M4Mode { One, Pair, HalfWave, Mfma };

inline M4Mode q4_m4_mode() {
    const char *pad = std::getenv("GFX942_Q4_M4_MFMA");
#if defined(GFX942_Q4_M4_MFMA) && GFX942_Q4_M4_MFMA
    if (!pad) return M4Mode::Mfma;
#endif
    if (pad && !std::strcmp(pad, "1")) return M4Mode::Mfma;
    const char *mode = std::getenv("GFX942_Q4_M4_MODE");
    if (mode && !std::strcmp(mode, "1col")) return M4Mode::One;
    if (mode && !std::strcmp(mode, "w32")) return M4Mode::HalfWave;
    return M4Mode::Pair;
}

// Separate instantiations keep the non-temporal hint on the load and
// eliminate any device-side policy branch inside the K loop.
template<class Launch>
inline int q4_m4_load_policy(Launch launch) {
    const char *flag = std::getenv("GFX942_Q4_M4_STREAM");
    return flag && !std::strcmp(flag, "0") ? launch(std::false_type{}) : launch(std::true_type{});
}

// F2: opt-in B=1 GEMV non-temporal load policy (never enabled for B>=16 MFMA).
inline bool q4_b1_stream_enabled() {
    const char *flag = std::getenv("GFX942_Q4_B1_STREAM");
    return flag && !std::strcmp(flag, "1");
}

// Fused projections use BF16 inputs and outputs. QKV dims are M, Nq, Nkv, K.
// Each Q4 projection supplies its packed words followed by interleaved halves.
template<int Rows, bool Fast, bool ForceStream = false>
int launch_projections(hipStream_t stream, void **p, const int *d, bool gate, bool q4,
                       M4Mode mode = M4Mode::One) {
    auto bf = [p](int i) { return static_cast<uint16_t *>(p[i]); };
    auto vec = [p](int i) { return static_cast<const uint4 *>(p[i]); };
    int m = d[0], n = d[1], k = d[gate ? 2 : 3];
    if (m < 1 || n < 1 || k < 1 || k % (q4 ? 64 : 8) ||
        (!gate && (d[2] < 1 || d[2] > n))) return hipErrorInvalidValue;
    for (int i = 0; i < (gate ? 4 : q4 ? 10 : 7); ++i)
        if (!p[i]) return hipErrorInvalidValue;
    if (!aligned4(p[0], p[1], p[q4 ? 3 : 2], p[gate ? 1 : q4 ? 5 : 3]))
        return hipErrorInvalidValue;
    dim3 grid(blocks(n, 4), blocks(m, Rows));
    if (gate) {
        RUN((bf16_gemv_gate_up_silu<Rows>), grid, 256, bf(0), vec(1), vec(2), bf(3), m, n, k);
    } else if (q4) {
        auto panel = [p, vec](int i) -> HalfPanel {
            return {vec(i), static_cast<__half *>(p[i+1]), nullptr};
        };
        if (Fast && m == 4) {
            return q4_m4_load_policy([&](auto policy) -> int {
                constexpr bool Stream = decltype(policy)::value;
                if (mode == M4Mode::HalfWave) {
                    unsigned grid = m4_qkv_blocks<32>(n) + 2*m4_qkv_blocks<32>(d[2]);
                    RUN((q4_g64_gemv_qkv_m4<32, Stream>), grid, 256, bf(0), panel(1), panel(3),
                        panel(5), bf(7), bf(8), bf(9), n, d[2], k);
                } else if (mode == M4Mode::Pair && !(n % 2) && !(d[2] % 2)) {
                    unsigned grid = m4_qkv_blocks<64, 2>(n) + 2*m4_qkv_blocks<64, 2>(d[2]);
                    RUN((q4_g64_gemv_qkv_m4<64, Stream, 2>), grid, 256, bf(0), panel(1), panel(3),
                        panel(5), bf(7), bf(8), bf(9), n, d[2], k);
                } else {
                    unsigned grid = m4_qkv_blocks<64>(n) + 2*m4_qkv_blocks<64>(d[2]);
                    RUN((q4_g64_gemv_qkv_m4<64, Stream>), grid, 256, bf(0), panel(1), panel(3),
                        panel(5), bf(7), bf(8), bf(9), n, d[2], k);
                }
                return hipSuccess;
            });
        }
        if constexpr (Fast && Rows == 1) {
            if (ForceStream || q4_b1_stream_enabled()) {
                RUN((q4_g64_gemv_qkv<1, true, true>), grid, 256, bf(0), panel(1), panel(3), panel(5),
                    bf(7), bf(8), bf(9), m, n, d[2], k);
                return hipSuccess;
            }
        }
        RUN((q4_g64_gemv_qkv<Rows, Fast>), grid, 256, bf(0), panel(1), panel(3), panel(5),
            bf(7), bf(8), bf(9), m, n, d[2], k);
    } else {
        RUN((bf16_gemv_qkv<Rows>), dim3(blocks(size_t(n) + 2 * d[2], 4), grid.y), 256,
            bf(0), vec(1), vec(2), vec(3), bf(4), bf(5), bf(6), m, n, d[2], k);
    }
    return hipSuccess;
}

template<class A>
int launch_bf16(hipStream_t stream, void **p, const int *d, bool matmul) {
    int m = d[0], n = d[1], k = d[2];
    auto x = static_cast<const A *>(p[0]);
    auto w = static_cast<const uint4 *>(p[1]);
    const void *res = d[5] ? p[3] : nullptr;
    if (matmul) {
        RUN((bf16_matmul_bf16w<A>), dim3(blocks(n, 64), blocks(m, 16)), 64, x,
            static_cast<const u64 *>(p[1]), p[2], res, m, n, k, bool(d[4]));
    } else if (m == 1) {
        RUN((bf16_gemv_vec<1, A>), blocks(n, 4), 256, x, w, p[2], res, m, n, k, bool(d[4]));
    } else {
        RUN((bf16_gemv_vec<4, A>), dim3(blocks(n, 4), blocks(m, 4)), 256,
            x, w, p[2], res, m, n, k, bool(d[4]));
    }
    return hipSuccess;
}

template<bool Dual, bool Interleaved, bool Fast, class A, class S, bool ForceStream = false>
int launch_q4_vec(hipStream_t stream, const A *x, Packed<S> w, Packed<S> w2, void *out,
                  const void *res, int m, int n, int k, bool bf16) {
    if constexpr (Fast) {
        if (m == 1) {
            const char *one_col = !Dual && n <= 4096 && !(n % 4) && k >= 4096
                                      ? std::getenv("GFX942_Q4_M1_1COL")
                                      : nullptr;
            bool stream_nt = ForceStream || q4_b1_stream_enabled();
            if (one_col && one_col[0] == '1') {
                if (stream_nt) {
                    RUN((q4_vec_v2<1, Dual, Interleaved, A, S, true, true>), blocks(n, 4), 256,
                        x, w, w2, out, res, m, n, k, bf16);
                } else {
                    RUN((q4_vec_v2<1, Dual, Interleaved, A, S, true>), blocks(n, 4), 256,
                        x, w, w2, out, res, m, n, k, bf16);
                }
            } else if (stream_nt) {
                RUN((q4_vec_2col<1, Dual, Interleaved, A, S, true>), blocks(n, 8), 256,
                    x, w, w2, out, res, m, n, k, bf16);
            } else {
                RUN((q4_vec_2col<1, Dual, Interleaved, A, S>), blocks(n, 8), 256,
                    x, w, w2, out, res, m, n, k, bf16);
            }
        } else {
            RUN((q4_vec_v2<4, Dual, Interleaved, A, S, true>), dim3(blocks(n, 4), blocks(m, 4)), 256,
                x, w, w2, out, res, m, n, k, bf16);
        }
    } else if (m == 1) {
        RUN((q4_vec_v2<1, Dual, Interleaved, A, S>), blocks(n, 4), 256,
            x, w, w2, out, res, m, n, k, bf16);
    } else {
        RUN((q4_vec_v2<4, Dual, Interleaved, A, S>), dim3(blocks(n, 4), blocks(m, 4)), 256,
            x, w, w2, out, res, m, n, k, bf16);
    }
    return hipSuccess;
}

template<bool Dual, int Width, int Cols, bool Stream>
int launch_q4_m4(hipStream_t stream, void **p, const int *d, int splits) {
    auto x = static_cast<const uint16_t *>(p[0]);
    auto w = packed<__half>(p + 1);
    unsigned grid = blocks(d[1], 256 / Width * Cols);
    if constexpr (Dual) {
        if constexpr (Width == 64) {
            auto up = packed<__half>(p + 4);
            RUN((q4_g64_gemv_m4_flat<Cols, true, Stream>), grid, 256,
                reinterpret_cast<const uint4 *>(x),
                w.words, reinterpret_cast<const Q4Params<__half> *>(w.scales),
                up.words, reinterpret_cast<const Q4Params<__half> *>(up.scales),
                static_cast<uint16_t *>(p[7]), nullptr, d[1], d[2]);
            return hipSuccess;
        }
        RUN((q4_g64_gemv_dual_m4<Width, Cols, Stream>), grid, 256, x, w, packed<__half>(p + 4),
            static_cast<uint16_t *>(p[7]), d[1], d[2]);
    } else {
        auto res = d[5] ? p[5] : nullptr;
        if constexpr (Width == 64) {
            if (splits == 1 && d[4]) {
                RUN((q4_g64_gemv_m4_flat<Cols, false, Stream>), grid, 256,
                    reinterpret_cast<const uint4 *>(x),
                    w.words, reinterpret_cast<const Q4Params<__half> *>(w.scales),
                    w.words, reinterpret_cast<const Q4Params<__half> *>(w.scales),
                    static_cast<uint16_t *>(p[4]), static_cast<const uint16_t *>(res), d[1], d[2]);
                return hipSuccess;
            }
        }
        RUN((q4_g64_gemv_m4<Width, Cols, Stream>), dim3(grid, splits), 256, x, w,
            splits > 1 ? p[6] : p[4], splits > 1 ? nullptr : res,
            d[1], d[2], d[2] / (32 * splits), splits == 1 && d[4]);
        if (splits > 1) {
            RUN(q4_m4_split_reduce, blocks(4*d[1]), 256, static_cast<float *>(p[6]),
                p[4], res, 4*d[1], splits, bool(d[4]));
        }
    }
    return hipSuccess;
}

template<bool Dual, bool Interleaved, bool Fast>
int launch_q4_bf16(hipStream_t stream, void **p, const int *d, M4Mode mode = M4Mode::One, int splits = 1) {
    if (Fast && Interleaved && d[0] == 4) {
        return q4_m4_load_policy([&](auto policy) {
            constexpr bool Stream = decltype(policy)::value;
            if (mode == M4Mode::HalfWave) return launch_q4_m4<Dual, 32, 1, Stream>(stream, p, d, splits);
            if constexpr (!Dual) {
                if (mode == M4Mode::Pair && d[2] >= 8192 && !(d[1] % 4))
                    return launch_q4_m4<false, 64, 4, Stream>(stream, p, d, splits);
            }
            if (mode == M4Mode::Pair && !(d[1] % 2)) return launch_q4_m4<Dual, 64, 2, Stream>(stream, p, d, splits);
            return launch_q4_m4<Dual, 64, 1, Stream>(stream, p, d, splits);
        });
    }
    auto w = packed<__half>(p + 1);
    auto up = Dual ? packed<__half>(p + 4) : w;
    return launch_q4_vec<Dual, Interleaved, Fast>(stream, static_cast<const uint16_t *>(p[0]),
        w, up, p[Dual ? 7 : 4], (!Dual && d[5]) ? p[5] : nullptr, d[0], d[1], d[2], bool(d[4]));
}

inline int q4_tile_hint(int m, int n, int hint) {
    if (hint) return hint;
    // Above 16 rows, BM64 avoids rereading weights across BM16 tiles.
    if (m <= 16) return n <= 4096 ? 16 : 32;
    if (m >= 128 && n >= 128) return 128;
    return n >= 16384 ? 6464 : n > 4096 ? 6432 : 64;
}

inline dim3 q4_grid(int m, int n, int bm, int bn, int splits = 1) {
    unsigned rows = blocks(m, bm) * splits;
    unsigned planes = blocks(rows, 65535);
    return dim3(blocks(n, bn), blocks(rows, planes), planes);
}

template<class S, bool Interleaved, bool Finite = false>
int launch_q4_mfma(hipStream_t stream, void **p, const int *d, int hint, int splits = 1) {
    int m = d[0], n = d[1], k = d[2];
    auto x = static_cast<const uint4 *>(p[0]);
    auto w = packed<S>(p + 1);
    const void *res = d[5] ? p[5] : nullptr;
    constexpr size_t meta_align = Interleaved ? alignof(Q4Params<S>) : alignof(S);
    size_t out_align = d[4] ? alignof(uint16_t) : alignof(float);
    if (uintptr_t(p[2]) % meta_align || uintptr_t(p[3]) % alignof(S) ||
        (uintptr_t(p[4]) | uintptr_t(res)) % out_align)
        return hipErrorInvalidValue;
    // Original hints 16/32/64/128 retain their meanings. 6432 and 6464
    // request the wider BM64 decode tiles explicitly.
    void *out = splits > 1 ? p[6] : p[4];
    const void *add = splits > 1 ? nullptr : res;
    bool bf16 = splits == 1 && d[4];
#define Q4_TILE(BM, BN) do { \
    if constexpr (Finite) { \
        RUN((q4_g64_mfma_finite_gemm<BM, BN, Interleaved, S>), \
            q4_grid(m, n, BM, BN, splits), 256, x, w, out, add, m, n, k, bf16, splits); \
    } else { \
        RUN((q4_g64_mfma_gemm<BM, BN, Interleaved, S>), \
            q4_grid(m, n, BM, BN, splits), 256, x, w, out, add, m, n, k, bf16, splits); \
    } \
} while (0)
    switch (q4_tile_hint(m, n, hint)) {
        case 16: Q4_TILE(16, 16); break;
        case 32: Q4_TILE(16, 32); break;
        case 64: Q4_TILE(64, 16); break;
        case 6432: Q4_TILE(64, 32); break;
        case 6464: Q4_TILE(64, 64); break;
        case 128: Q4_TILE(64, 128); break;
        default: return hipErrorInvalidValue;
    }
#undef Q4_TILE
    if (splits > 1) {
        RUN(q4_split_reduce, blocks(size_t(m)*n), 256, static_cast<float *>(out), p[4], res,
            size_t(m)*n, splits, bool(d[4]));
    }
    return hipSuccess;
}

template<int D>
int delta_vec(hipStream_t stream, void **p, const int *d, bool verify, bool dynamic) {
    constexpr int Width = D == 192 ? 16 : D / 4;
    int m = d[0], hv = d[1], hk = d[2], dv = d[3];
    auto at = [p](int i) { return static_cast<float *>(p[i]); };
    auto vec = [p](int i) { return static_cast<float4 *>(p[i]); };
    if (verify) {
        RUN((deltanet_verify_vec<D, Width>), blocks(size_t(hv) * dv, 128 / Width), 128,
            vec(0), vec(1), vec(2), at(3), at(4), at(5), at(6), at(7), m, hv, hk, dv);
    } else {
        RUN((deltanet_commit_vec<D>), blocks(size_t(hv) * dv * (D / 4), 128), 128,
            vec(0), vec(1), at(2), at(3), vec(4), m, hv, hk, dv,
            dynamic ? static_cast<const int *>(p[5]) : nullptr);
    }
    return hipSuccess;
}

template<class S, int Width, bool Vec = false, bool Interleaved = false>
int quantized(hipStream_t stream, void **p, const int *d, const float *f, bool init, bool moe) {
    if (init) {
        if (d[0] < 1 || d[1] < 1 || d[1] % 64 || !f) return hipErrorInvalidValue;
        size_t groups = size_t(d[0]) * (d[1] / 64);
        RUN((init_q4_g64_weights<S, Interleaved>), blocks(groups * 8), 256, static_cast<u32 *>(p[0]),
            static_cast<S *>(p[1]), static_cast<S *>(p[2]), groups, u32(d[3]), f[0]);
    } else if (moe) {
        int m = d[0], e = d[1], top = d[2], dim = d[3], hidden = d[4];
        if (m < 1 || top < 1 || e < top || dim < 1 || hidden < 1 || dim % 64 || hidden % 64)
            return hipErrorInvalidValue;
        auto ids = static_cast<int *>(p[1]);
        auto active = static_cast<float *>(p[9]);
        auto partial = static_cast<float *>(p[10]);
        if constexpr (Vec) {
            if (m <= 64 / top && aligned4(p[0], p[9])) {
                int routes = m * top;
                RUN((moe_stream_v2<true, Interleaved, S>), dim3(blocks(hidden, 8), routes),
                    256, static_cast<float *>(p[0]), ids, packed<S>(p + 3), active,
                    e, top, hidden, dim, routes);
                RUN((moe_stream_v2<false, Interleaved, S>), dim3(blocks(dim, 8), routes),
                    256, active, ids, packed<S>(p + 6), partial, e, top, dim, hidden, routes);
                RUN(moe_sum, dim3(blocks(dim), m), 256, partial, static_cast<float *>(p[2]),
                    static_cast<float *>(p[11]), top, dim);
                return hipSuccess;
            }
            if constexpr (Interleaved) return hipErrorInvalidValue;
        }
        if constexpr (Width == 32) {
            // One ballot covers a full m=8, top-8 window. Larger batches
            // retain the independent route path below.
            if (m <= 64 / top && aligned4(p[0], p[9])) {
                int routes = m * top;
                RUN((moe_stream<true, 32, S>), dim3(blocks(hidden, 8), routes), 256,
                    static_cast<float4 *>(p[0]), ids, packed<S>(p + 3), active,
                    e, top, hidden, dim, routes);
                if (hidden <= 512) {
                    RUN((moe_stream<false, 16, S>), dim3(blocks(dim, 16), routes), 256,
                        static_cast<float4 *>(p[9]), ids, packed<S>(p + 6), partial,
                        e, top, dim, hidden, routes);
                } else {
                    RUN((moe_stream<false, 32, S>), dim3(blocks(dim, 8), routes), 256,
                        static_cast<float4 *>(p[9]), ids, packed<S>(p + 6), partial,
                        e, top, dim, hidden, routes);
                }
                RUN(moe_sum, dim3(blocks(dim), m), 256, partial, static_cast<float *>(p[2]),
                    static_cast<float *>(p[11]), top, dim);
                return hipSuccess;
            }
        }
        RUN((moe_q4_g64_decode<true, Width, S>), dim3(blocks(hidden, 256 / Width), m * top), 256,
            static_cast<float *>(p[0]), ids, packed<S>(p + 3), active, e, top, hidden, dim);
        RUN((moe_q4_g64_decode<false, Width, S>), dim3(blocks(dim, 256 / Width), m * top), 256,
            active, ids, packed<S>(p + 6), partial, e, top, dim, hidden);
        RUN(moe_sum, dim3(blocks(dim), m), 256, partial, static_cast<float *>(p[2]),
            static_cast<float *>(p[11]), top, dim);
    } else {
        int m = d[0], n = d[1], k = d[2];
        if (m < 1 || n < 1 || k < 1 || k % 64) return hipErrorInvalidValue;
        auto x = static_cast<float *>(p[0]);
        auto out = static_cast<float *>(p[4]);
        auto w = packed<S>(p + 1);
        if constexpr (Width == 32) {
            if (!aligned4(x)) {
                if constexpr (Interleaved) return hipErrorInvalidValue;
                return quantized<S, 64>(stream, p, d, f, false, false);
            }
            auto input = static_cast<float4 *>(p[0]);
            if (m == 1) {
                if (k % 2048 == 0) {
                    RUN((q4_stream<1, 64, true, S, Interleaved>), blocks(n, 4), 256, input, w, out, m, n, k);
                } else {
                    RUN((q4_stream<1, 16, false, S, Interleaved>), blocks(n, 8), 128, input, w, out, m, n, k);
                }
            } else if (k % 2048 == 0) {
                RUN((q4_stream<4, 64, true, S, Interleaved>), dim3(blocks(n, 4), blocks(m, 4)), 256,
                    input, w, out, m, n, k);
            } else {
                RUN((q4_stream<4, 16, false, S, Interleaved>), dim3(blocks(n, 8), blocks(m, 4)), 128,
                    input, w, out, m, n, k);
            }
            return hipSuccess;
        }
        unsigned count = blocks(n, 256 / Width);
        if (m == 1) {
            RUN((q4_g64_gemm<1, Width, S>), count, 256, x, w, out, m, n, k);
        } else {
            RUN((q4_g64_gemm<4, Width, S>), dim3(count, blocks(m, 4)), 256, x, w, out, m, n, k);
        }
    }
    return hipSuccess;
}

template<int Width>
int delta(hipStream_t stream, void **p, const int *d, bool verify, bool dynamic) {
    int m = d[0], hv = d[1], hk = d[2], dv = d[3], dk = d[4];
    if (m < 0 || hv < 1 || hk < 1 || hv % hk || dv < 1 || dk < 1 || dk % 64 || dk > 256)
        return hipErrorInvalidValue;
    if constexpr (Width == 32) {
        if (aligned4(p[0], p[1], p[verify ? 2 : 4])) {
            switch (dk) {
                case 64: return delta_vec<64>(stream, p, d, verify, dynamic);
                case 128: return delta_vec<128>(stream, p, d, verify, dynamic);
                case 192: return delta_vec<192>(stream, p, d, verify, dynamic);
                case 256: return delta_vec<256>(stream, p, d, verify, dynamic);
            }
        }
    }
    auto at = [p](int i) { return static_cast<float *>(p[i]); };
    if (verify) {
        RUN((deltanet_verify<Width>), blocks(size_t(hv) * dv, 256 / Width), 256,
            at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7), m, hv, hk, dv, dk);
    } else {
        RUN(deltanet_commit, blocks(size_t(hv) * dv * dk), 256,
            at(0), at(1), at(2), at(3), at(4), m, hv, hk, dv, dk,
            dynamic ? static_cast<const int *>(p[5]) : nullptr);
    }
    return hipSuccess;
}

#include "transformer.hip"

template<int Variant>
int dispatch(const char *op, hipStream_t stream, void **p, const int *d, const float *f) {
    auto is = [op](const char *name) { return std::strcmp(op, name) == 0; };
    auto at = [p](int i) { return static_cast<float *>(p[i]); };
    constexpr int Tile = Variant ? 128 : 64;
    constexpr int Width = Variant ? 32 : 64;
    constexpr int Chunk = Variant ? 4 : 1;
    constexpr bool Vec = Variant == 2;
    if (is("bf16_gemm")) return gemm<BF16, Tile, Vec>(stream, p, d, f);
    if (is("fp8_gemm")) return gemm<FP8, Tile, Vec>(stream, p, d, f);
    if (is("i8_gemm")) return gemm<I8, Tile, Vec>(stream, p, d, f);
    if constexpr (Vec) {
        if (is("p3_bf16_gemm")) return gemm<BF16, Tile, true, true>(stream, p, d, f);
        if (is("p3_fp8_gemm")) return gemm<FP8, Tile, true, true>(stream, p, d, f);
        if (is("p3_i8_gemm")) return gemm<I8, Tile, true, true>(stream, p, d, f);
        bool generic = is("pingpong_gemm_streamk");
        if (is("bf16_gemm_streamk") || (generic && d[3] == BF16))
            return streamk<BF16>(stream, p, d, f, !generic && d[3]);
        if (is("fp8_gemm_streamk") || (generic && d[3] == FP8))
            return streamk<FP8>(stream, p, d, f, !generic && d[3]);
        if (is("i8_gemm_streamk") || (generic && d[3] == I8))
            return streamk<I8>(stream, p, d, f, !generic && d[3]);
        if (generic) return hipErrorInvalidValue;
    }
    if (is("quantize_bf16_to_q4_g64") || is("dequantize_q4_g64_to_bf16") ||
        (Vec && is("dequantize_q4_g64_to_bf16_finite"))) {
        if (d[0] < 1 || d[1] < 1 || d[1] % 64 || !p[0] || !p[1] || !p[2])
            return hipErrorInvalidValue;
        size_t words = size_t(d[0]) * (d[1] / 8);
        if (is("quantize_bf16_to_q4_g64")) {
            if (!aligned4(p[0])) return hipErrorInvalidValue;
            RUN(quantize_bf16_to_q4_g64, blocks(words), 256, static_cast<uint16_t *>(p[0]),
                static_cast<u32 *>(p[1]), static_cast<__half *>(p[2]), static_cast<__half *>(p[3]), words);
        } else if (Vec && is("dequantize_q4_g64_to_bf16_finite")) {
            if (!aligned4(p[2]) || (uintptr_t(p[0]) % alignof(u32)) ||
                (uintptr_t(p[1]) % alignof(Q4Params<__half>)))
                return hipErrorInvalidValue;
            RUN(dequantize_q4_g64_to_bf16_finite_vec, blocks(words), 256, static_cast<u32 *>(p[0]),
                static_cast<Q4Params<__half> *>(p[1]), static_cast<uint4 *>(p[2]), words);
        } else if (Vec && aligned4(p[2])) {
            RUN(dequantize_q4_g64_to_bf16_vec, blocks(words), 256, static_cast<u32 *>(p[0]),
                static_cast<Q4Params<__half> *>(p[1]), static_cast<uint4 *>(p[2]), words);
        } else {
            RUN(dequantize_q4_g64_to_bf16, blocks(words), 256, static_cast<u32 *>(p[0]),
                static_cast<Q4Params<__half> *>(p[1]), static_cast<uint16_t *>(p[2]), words);
        }
        return hipSuccess;
    }
    // Wave 71B certified proven-finite MFMA entry points (F3c) and B=1 GEMV NT opt-in (F2).
    if (Vec && (is("q4_g64_mfma_finite_gemm") || is("q4_g64_mfma_finite_split"))) {
        // Requires FP16 metadata (d[3] == 1 or 2) certified by SubbyteDequantContractV1.
        if (d[0] < 1 || d[1] < 1 || d[2] < 1 || d[2] % 64 || d[2] > INT32_MAX - 512 ||
            (d[3] != 1 && d[3] != 2) ||
            unsigned(d[4]) > 1 || unsigned(d[5]) > 1 || !p[0] || !p[1] || !p[2] || !p[4] ||
            (d[5] && !p[5]) || !aligned4(p[0], p[1]) || (d[3] == 2 && p[3]))
            return hipErrorInvalidValue;
        if (is("q4_g64_mfma_finite_split")) {
            int splits = d[7];
            if (d[3] != 2 || splits < 2 || splits > 8 || (splits & (splits - 1)) ||
                d[2] % (64 * splits) || !p[6] || !aligned4(p[6]))
                return hipErrorInvalidValue;
            return launch_q4_mfma<__half, true, true>(stream, p, d, d[6], splits);
        }
        if (d[3] == 1) return launch_q4_mfma<__half, false, true>(stream, p, d, d[6]);
        return launch_q4_mfma<__half, true, true>(stream, p, d, d[6]);
    }
    if (Vec && is("q4_g64_mfma_finite_qkv")) {
        int m = d[0], nq = d[1], nk = d[2], k = d[3];
        if (m < 1 || nq < 1 || nk < 1 || nk > nq || k < 1 || k % 64 || k > INT32_MAX - 512 ||
            nq % 16 || nk % 16 || int64_t(nq) + int64_t(2) * nk > INT32_MAX ||
            !aligned4(p[0], p[1], p[3], p[5])) return hipErrorInvalidValue;
        for (int i = 0; i < 10; ++i) if (!p[i]) return hipErrorInvalidValue;
        if (((uintptr_t(p[2]) | uintptr_t(p[4]) | uintptr_t(p[6])) % alignof(Q4Params<__half>)) ||
            ((uintptr_t(p[7]) | uintptr_t(p[8]) | uintptr_t(p[9])) % alignof(uint16_t)))
            return hipErrorInvalidValue;
        unsigned bm = m <= 16 ? 16u : 64u;
        unsigned rows_y = blocks(m, bm);
        if (rows_y > 65535u) return hipErrorInvalidValue;
        auto panel = [p](int j) -> HalfPanel {
            return {static_cast<uint4 *>(p[j]), static_cast<__half *>(p[j+1]), nullptr};
        };
        auto bf = [p](int j) { return static_cast<uint16_t *>(p[j]); };
        auto x = static_cast<uint4 *>(p[0]);
        unsigned tiles = unsigned((size_t(nq) + size_t(2) * nk) / 16);
        if (m <= 16) {
            RUN((q4_g64_mfma_finite_qkv<16>), dim3(tiles, rows_y), 256, x, panel(1), panel(3),
                panel(5), bf(7), bf(8), bf(9), m, nq, nk, k);
        } else {
            RUN((q4_g64_mfma_finite_qkv<64>), dim3(tiles, rows_y), 256, x, panel(1), panel(3),
                panel(5), bf(7), bf(8), bf(9), m, nq, nk, k);
        }
        return hipSuccess;
    }
    if (Vec && is("q4_g64_mfma_finite_dual")) {
        if (d[0] < 1 || d[1] < 1 || d[2] < 1 || d[2] % 64 || d[2] > INT32_MAX - 512 ||
            d[3] != 1 || d[4] != 1 ||
            !p[0] || !p[1] || !p[2] || p[3] || !p[4] || !p[5] || p[6] || !p[7] ||
            !aligned4(p[0], p[1], p[4]) ||
            ((uintptr_t(p[2]) | uintptr_t(p[5])) % alignof(Q4Params<__half>)) ||
            (uintptr_t(p[7]) % alignof(uint16_t)))
            return hipErrorInvalidValue;
        unsigned bm = d[0] <= 16 ? 16u : 64u;
        unsigned rows_y = blocks(d[0], bm);
        if (rows_y > 65535u) return hipErrorInvalidValue;
        auto x = static_cast<uint4 *>(p[0]);
        auto g = packed<__half>(p+1), u = packed<__half>(p+4);
        auto out = static_cast<uint16_t *>(p[7]);
        if (d[0] <= 16) {
            RUN((q4_g64_mfma_finite_dual<16>), dim3(blocks(d[1],32), rows_y), 256,
                x, g, u, out, d[0], d[1], d[2]);
        } else {
            RUN((q4_g64_mfma_finite_dual<64>), dim3(blocks(d[1],32), rows_y), 256,
                x, g, u, out, d[0], d[1], d[2]);
        }
        return hipSuccess;
    }
    if (Vec && (is("q4_g64_gemv_bf16_stream") || is("q4_g64_gemv_dual_stream") || is("q4_g64_gemv_qkv_stream"))) {
        // F2: streaming NT loads are strictly limited to B=1 GEMV (never B>=16 MFMA).
        // Note: independent legacy M4 streaming remains governed by GFX942_Q4_M4_STREAM.
        if (d[0] != 1) return hipErrorInvalidValue;
        if (is("q4_g64_gemv_qkv_stream")) {
            if (!p[2] || !p[4] || !p[6] || !p[7] || !p[8] || !p[9] ||
                ((uintptr_t(p[2]) | uintptr_t(p[4]) | uintptr_t(p[6])) % alignof(Q4Params<__half>)) ||
                ((uintptr_t(p[7]) | uintptr_t(p[8]) | uintptr_t(p[9])) % alignof(uint16_t)))
                return hipErrorInvalidValue;
            return launch_projections<1, true, true>(stream, p, d, false, true);
        }
        bool dual = is("q4_g64_gemv_dual_stream");
        if (d[1] < 1 || d[2] < 1 || d[2] % 64 || d[3] != 1 || unsigned(d[4]) > 1 ||
            !p[0] || !p[1] || !p[2] || !p[4] || !aligned4(p[0], p[1]))
            return hipErrorInvalidValue;
        size_t meta_align = p[3] ? alignof(__half) : alignof(Q4Params<__half>);
        if ((uintptr_t(p[2]) % meta_align) || (uintptr_t(p[3]) % alignof(__half)))
            return hipErrorInvalidValue;
        if (dual) {
            if (d[4] != 1 || !p[5] || !p[7] || !aligned4(p[4]) || bool(p[3]) != bool(p[6]) ||
                (uintptr_t(p[5]) % meta_align) || (uintptr_t(p[6]) % alignof(__half)) ||
                (uintptr_t(p[7]) % alignof(uint16_t)))
                return hipErrorInvalidValue;
            auto w = packed<__half>(p + 1), up = packed<__half>(p + 4);
            return p[3]
                ? launch_q4_vec<true, false, true, uint16_t, __half, true>(
                    stream, static_cast<const uint16_t *>(p[0]), w, up, p[7], nullptr, 1, d[1], d[2], true)
                : launch_q4_vec<true, true, true, uint16_t, __half, true>(
                    stream, static_cast<const uint16_t *>(p[0]), w, up, p[7], nullptr, 1, d[1], d[2], true);
        }
        if (unsigned(d[5]) > 1 || (d[5] && !p[5])) return hipErrorInvalidValue;
        size_t out_align = d[4] ? alignof(uint16_t) : alignof(float);
        if ((uintptr_t(p[4]) % out_align) || (d[5] && (uintptr_t(p[5]) % out_align)))
            return hipErrorInvalidValue;
        auto w = packed<__half>(p + 1);
        return p[3]
            ? launch_q4_vec<false, false, true, uint16_t, __half, true>(
                stream, static_cast<const uint16_t *>(p[0]), w, w, p[4], d[5] ? p[5] : nullptr,
                1, d[1], d[2], bool(d[4]))
            : launch_q4_vec<false, true, true, uint16_t, __half, true>(
                stream, static_cast<const uint16_t *>(p[0]), w, w, p[4], d[5] ? p[5] : nullptr,
                1, d[1], d[2], bool(d[4]));
    }
    // The explicit vector benchmark remains available in padded-M4 builds.
    bool split4 = Vec && is("q4_g64_gemv_m4_split");
    M4Mode mode = Vec && d[0] == 4 && (is("q4_g64_gemv_qkv") || is("q4_g64_gemv_dual") ||
                  is("q4_g64_gemv_bf16") || is("q4_g64_2col") || split4) ? q4_m4_mode() : M4Mode::One;
    bool pad4 = mode == M4Mode::Mfma;
    if (Vec && (is("q4_g64_mfma_qkv") || (pad4 && is("q4_g64_gemv_qkv")))) {
        int m = d[0], nq = d[1], nk = d[2], k = d[3];
        if (m < 1 || nq < 1 || nk < 1 || nk > nq || k < 1 || k % 64 ||
            !aligned4(p[0], p[1], p[3], p[5])) return hipErrorInvalidValue;
        for (int i = 0; i < 10; ++i) if (!p[i]) return hipErrorInvalidValue;
        if (nq % 16 || nk % 16)
            return launch_projections<4, true>(stream, p, d, false, true);
        auto panel = [p](int j) -> HalfPanel {
            return {static_cast<uint4 *>(p[j]), static_cast<__half *>(p[j+1]), nullptr};
        };
        auto bf = [p](int j) { return static_cast<uint16_t *>(p[j]); };
        auto x = static_cast<uint4 *>(p[0]);
        unsigned tiles = (size_t(nq) + size_t(2)*nk) / 16;
        if (m <= 16) {
            RUN((q4_g64_mfma_qkv<16>), dim3(tiles, blocks(m,16)), 256, x, panel(1), panel(3),
                panel(5), bf(7), bf(8), bf(9), m, nq, nk, k);
        } else {
            RUN((q4_g64_mfma_qkv<64>), dim3(tiles, blocks(m,64)), 256, x, panel(1), panel(3),
                panel(5), bf(7), bf(8), bf(9), m, nq, nk, k);
        }
        return hipSuccess;
    }
    if (is("bf16_gemv_qkv") || is("bf16_gemv_gate_up_silu") || is("q4_g64_gemv_qkv")) {
        bool gate = is("bf16_gemv_gate_up_silu"), q4 = is("q4_g64_gemv_qkv");
        return d[0] == 1 ? launch_projections<1, Vec>(stream, p, d, gate, q4)
                         : launch_projections<4, Vec>(stream, p, d, gate, q4, mode);
    }
    if (is("bf16_gemv_vec") || is("bf16_matmul_bf16w")) {
        bool matmul = is("bf16_matmul_bf16w");
        if (d[0] < 1 || d[1] < 1 || d[2] < 1 || d[2] % (matmul ? 16 : 8)
            || unsigned(d[3]) > 1 || unsigned(d[4]) > 1 || unsigned(d[5]) > 1
            || !p[0] || !p[1] || !p[2] || (d[5] && !p[3]) || !aligned4(p[0], p[1]))
            return hipErrorInvalidValue;
        // Only the BF16-input, FP32-logit head. Keep residuals and odd N on the generic path.
        if (Vec && !matmul && d[0] == 4 && d[3] && !d[4] && !d[5] && !(d[1] % 2)) {
            const char *head = std::getenv("GFX942_BF16_M4_MODE");
            auto x = static_cast<const uint4 *>(p[0]), w = static_cast<const uint4 *>(p[1]);
            if (head && !std::strcmp(head, "mfma") && !(d[1] % 128) && !(d[2] % 32)) {
                RUN((bf16_mfma_gemm_smallm<16>), q4_grid(4,d[1],16,128), 256,
                    x, w, p[2], nullptr, 4, d[1], d[2], false);
                return hipSuccess;
            }
            if (!head || std::strcmp(head, "1col")) {
                RUN(bf16_gemv_m4, blocks(d[1], 8), 256, x, w, at(2), d[1], d[2]);
                return hipSuccess;
            }
        }
        // Short, narrow prefill projections need more independent CTAs.
        if (Vec && matmul && d[3] && d[4] && d[0] >= 256 && !(d[0] % 128) &&
            !(d[1] % 128) && !(d[2] % 32) && size_t(d[0])*d[1] <= 1024*1024) {
            RUN((bf16_mfma_gemm_smallm<64,64>), dim3(d[1]/64,d[0]/64), 256,
                static_cast<const uint4 *>(p[0]), static_cast<const uint4 *>(p[1]),
                p[2], d[5] ? p[3] : nullptr, d[0], d[1], d[2], true);
            return hipSuccess;
        }
        if (Vec && matmul && d[3] && d[4] && !(d[0] % 128) && !(d[1] % 128) && !(d[2] % 32)) {
            RUN((pingpong_gemm<BF16, true>), dim3(d[1]/128, d[0]/128), 256,
                static_cast<const uint4 *>(p[0]), static_cast<const uint4 *>(p[1]), p[2],
                d[1], d[2]/8, false, 1.f, d[5] ? p[3] : nullptr);
            return hipSuccess;
        }
        if (Vec && matmul && d[3] && d[0] >= 16 && !(d[1] % 128) && !(d[2] % 32)) {
            auto x = static_cast<uint4 *>(p[0]), w = static_cast<uint4 *>(p[1]);
            if (d[0] < 64) {
                RUN((bf16_mfma_gemm_smallm<16>), q4_grid(d[0],d[1],16,128), 256,
                    x, w, p[2], d[5] ? p[3] : nullptr, d[0], d[1], d[2], bool(d[4]));
            } else {
                RUN((bf16_mfma_gemm_smallm<64>), q4_grid(d[0],d[1],64,128), 256,
                    x, w, p[2], d[5] ? p[3] : nullptr, d[0], d[1], d[2], bool(d[4]));
            }
            return hipSuccess;
        }
        if (d[3]) return launch_bf16<uint16_t>(stream, p, d, matmul);
        return launch_bf16<float>(stream, p, d, matmul);
    }
    if (Vec && (is("q4_g64_mfma_gemm") || is("q4_g64_mfma_split"))) {
        // BF16 input, packed words, metadata, optional offsets, output, optional residual.
        // Dimensions: M, N, K, metadata mode, BF16 output, add residual, tile hint.
        if (d[0] < 1 || d[1] < 1 || d[2] < 1 || d[2] % 64 || unsigned(d[3]) > 2 ||
            unsigned(d[4]) > 1 || unsigned(d[5]) > 1 || !p[0] || !p[1] || !p[2] || !p[4] ||
            (d[5] && !p[5]) || !aligned4(p[0], p[1]) || (d[3] == 2 && p[3]))
            return hipErrorInvalidValue;
        if (is("q4_g64_mfma_split")) {
            int splits = d[7];
            if (d[3] != 2 || splits < 2 || splits > 8 || d[2] % (64 * splits) ||
                !p[6] || !aligned4(p[6])) return hipErrorInvalidValue;
            return launch_q4_mfma<__half, true>(stream, p, d, d[6], splits);
        }
        if (d[3] == 0) return launch_q4_mfma<float, false>(stream, p, d, d[6]);
        if (d[3] == 1) return launch_q4_mfma<__half, false>(stream, p, d, d[6]);
        return launch_q4_mfma<__half, true>(stream, p, d, d[6]);
    }
    bool fused = Vec && is("q4_g64_mfma_dual");
    bool force_vec = Vec && is("q4_g64_2col");
    if (is("q4_g64_gemv_bf16") || is("q4_g64_gemv_dual") || fused || force_vec || split4) {
        bool dual = is("q4_g64_gemv_dual") || fused;
        if (d[0] < 1 || d[1] < 1 || d[2] < 1 || d[2] % 64 || d[3] != 1 || unsigned(d[4]) > 1
            || !p[0] || !p[1] || !p[2] || !p[4] || !aligned4(p[0], p[1]))
            return hipErrorInvalidValue;
        if (dual) {
            if (d[4] != 1 || !p[5] || !p[7] || !aligned4(p[4]) || bool(p[3]) != bool(p[6]))
                return hipErrorInvalidValue;
            if ((fused || pad4) && !p[3]) {
                auto x = static_cast<uint4 *>(p[0]);
                auto g = packed<__half>(p+1), u = packed<__half>(p+4);
                auto out = static_cast<uint16_t *>(p[7]);
                if (d[0] <= 16) {
                    RUN((q4_g64_mfma_dual<16>), dim3(blocks(d[1],32), blocks(d[0],16)), 256,
                        x, g, u, out, d[0], d[1], d[2]);
                } else {
                    RUN((q4_g64_mfma_dual<64>), dim3(blocks(d[1],32), blocks(d[0],64)), 256,
                        x, g, u, out, d[0], d[1], d[2]);
                }
                return hipSuccess;
            }
            return p[3] ? launch_q4_bf16<true, false, Vec>(stream, p, d)
                        : launch_q4_bf16<true, true, Vec>(stream, p, d, mode);
        }
        if (unsigned(d[5]) > 1 || (d[5] && !p[5])) return hipErrorInvalidValue;
        if (split4) {
            int splits = d[6];
            if (d[0] != 4 || d[1] > 4096 || p[3] || (splits != 2 && splits != 4) ||
                d[2] % (64 * splits) || !p[6] || !aligned4(p[6])) return hipErrorInvalidValue;
            return launch_q4_bf16<false, true, true>(stream, p, d, mode, splits);
        }
        if (Vec && !force_vec && (d[0] >= 16 || pad4))
            return p[3] ? launch_q4_mfma<__half, false>(stream, p, d, 0)
                        : launch_q4_mfma<__half, true>(stream, p, d, 0);
        return p[3] ? launch_q4_bf16<false, false, Vec>(stream, p, d)
                    : launch_q4_bf16<false, true, Vec>(stream, p, d, mode);
    }
    bool init = is("init_q4_g64_weights"), moe = is("moe_q4_g64_decode");
    if (init || moe || is("q4_g64_gemm")) {
        int fp16 = d[init ? 2 : moe ? 5 : 3];
        if (fp16 == 0) return quantized<float, Width, Vec>(stream, p, d, f, init, moe);
        if (fp16 == 1) return quantized<__half, Width, Vec>(stream, p, d, f, init, moe);
        if constexpr (Vec) {
            if (fp16 == 2) return quantized<__half, Width, true, true>(stream, p, d, f, init, moe);
        }
        return hipErrorInvalidValue;
    }
    bool split = is("cascade") || is("cascade_attn_split");
    bool reduce = is("cascade") || is("cascade_attn_reduce");
    if (split || reduce) {
#ifdef GFX942_CASCADE_PREFETCH
        constexpr bool Prefetch = Vec;
#else
        constexpr bool Prefetch = false;
#endif
        switch (d[3]) {
            case 64: return attention<64, Chunk, Prefetch>(stream, p, d, split, reduce);
            case 128: return attention<128, Chunk, Prefetch>(stream, p, d, split, reduce);
            case 256: return attention<256, Chunk, Prefetch>(stream, p, d, split, reduce);
            default: return hipErrorInvalidValue;
        }
    }
    if (is("deltanet_verify") || is("deltanet_commit") || is("deltanet_commit_prefix"))
        return delta<Width>(stream, p, d, is("deltanet_verify"), is("deltanet_commit_prefix"));
    if constexpr (Vec) {
        if ((is("embed_bf16") && d[0] > 65535) ||
            ((is("qk_norm_rope_kv_bf16") || is("qk_norm_rope_kv_table_bf16")) &&
             int64_t(d[0]) * d[1] > 65535))
            return launch_transformer<true, Vec>(op, stream, p, d, f);
    }
    int status = launch_transformer<false, Vec>(op, stream, p, d, f);
    if (status != -1) return status;
    int count = d[0];
    if (count < 1) return hipErrorInvalidValue;
    if (is("init_u32_xor_fill")) {
        RUN(init_u32_xor_fill, blocks(count), 256, static_cast<u32 *>(p[0]), count, u32(d[1]));
    } else if (is("init_float") && f) {
        RUN(init_float, blocks(count), 256, at(0), count, u32(d[1]), f[0]);
    } else if (is("rmsnorm") && d[1] > 0 && f) {
        if constexpr (Variant >= 1) {
            if (d[1] <= 4096 && !(d[1] % 4) && aligned4(p[0], p[1], p[2])) {
                auto vec = [p](int i) { return static_cast<float4 *>(p[i]); };
                if (d[1] <= 256) {
                    RUN((rmsnorm_vec<1, 1>), count, 64, vec(0), vec(1), vec(2), d[1] / 4, f[0]);
                } else {
                    RUN((rmsnorm_vec<4, 4>), count, 256, vec(0), vec(1), vec(2), d[1] / 4, f[0]);
                }
                return hipSuccess;
            }
        }
        RUN(rmsnorm, count, 256, at(0), at(1), at(2), d[1], f[0]);
    } else if (is("swiglu") && d[1] > 0) {
        if constexpr (Variant >= 1) {
            if (!(d[1] % 4) && aligned4(p[0], p[1])) {
                RUN(swiglu_vec, dim3(blocks(d[1] / 4, 64), count), 64,
                    static_cast<float4 *>(p[0]), static_cast<float4 *>(p[1]), d[1] / 4);
                return hipSuccess;
            }
        }
        RUN(swiglu, blocks(size_t(count) * d[1]), 256, at(0), at(1), count, d[1]);
    } else if (is("rope") && d[1] > 0 && d[2] > 0 && d[3] >= 0 && d[3] <= d[2] && !(d[3] % 2) && f) {
        if constexpr (Variant >= 1) {
            if (!(d[2] % 4) && !(d[3] % 8) && aligned4(p[0], p[1])) {
                RUN(rope_vec, count * d[1], 64, static_cast<float4 *>(p[0]),
                    static_cast<float4 *>(p[1]), d[1], d[2], d[3], d[4], f[0]);
                return hipSuccess;
            }
        }
        RUN(rope, count * d[1], 128, at(0), at(1), d[1], d[2], d[3], d[4], f[0]);
    } else if (is("vec_add")) {
        if constexpr (Variant >= 1) {
            if (!(count % 4) && aligned4(p[0], p[1], p[2])) {
                RUN(vec_add4, blocks(count / 4, 64), 64, static_cast<float4 *>(p[0]),
                    static_cast<float4 *>(p[1]), static_cast<float4 *>(p[2]), count / 4);
                return hipSuccess;
            }
        }
        RUN(vec_add, blocks(count), 256, at(0), at(1), at(2), count);
    } else if (is("verify_zero_u64")) {
        RUN(verify_zero_u64, blocks(count, 2048), 256, static_cast<u64 *>(p[0]),
            static_cast<u32 *>(p[1]), size_t(count));
    } else if (is("check_finite")) {
        RUN(check_finite, blocks(count), 256, at(0), static_cast<u32 *>(p[1]), count);
    } else {
        return hipErrorInvalidValue;
    }
    return hipSuccess;
}
} // namespace

extern "C" int launch(const char *op, hipStream_t stream, void **p, const int *d,
                      const float *f, int variant) {
    if (!op || !p || !d || unsigned(variant) > 2) return hipErrorInvalidValue;
    if (variant == 2) return dispatch<2>(op, stream, p, d, f);
    return variant ? dispatch<1>(op, stream, p, d, f) : dispatch<0>(op, stream, p, d, f);
}

#ifdef PROF_BENCH
namespace {
void cleanup(hipError_t status) {
    if (status != hipSuccess) std::fprintf(stderr, "cleanup: %s\n", hipGetErrorString(status));
}

// RAII covers partial initialization and early exit after a dispatch error.
struct Bench {
    hipStream_t stream = nullptr;
    hipEvent_t start = nullptr, end = nullptr;
    void *p[12] = {};
    int d[8] = {};
    float f[1] = {1.f};
    const char *op = nullptr;
    int variant = 0;

    ~Bench() {
        if (stream) cleanup(hipStreamSynchronize(stream));
        for (void *ptr : p) if (ptr) cleanup(hipFree(ptr));
        if (end) cleanup(hipEventDestroy(end));
        if (start) cleanup(hipEventDestroy(start));
        if (stream) cleanup(hipStreamDestroy(stream));
    }

    hipError_t alloc(int idx, size_t count, size_t bytes = 4) {
        return hipMalloc(&p[idx], count * bytes);
    }

    int input(int idx, int count, float scale = .125f) {
        HIP_CHECK(alloc(idx, count));
        int shape[] = {count, idx + 17};
        return launch("init_float", stream, p + idx, shape, &scale, 0);
    }

    int weights(int idx, int rows, int k) {
        HIP_CHECK(alloc(idx, size_t(rows) * k / 8));
        HIP_CHECK(alloc(idx + 1, size_t(rows) * k / 64, variant == 2 ? 4 : 2));
        if (variant != 2) HIP_CHECK(alloc(idx + 2, size_t(rows) * k / 64, 2));
        int shape[] = {rows, k, variant == 2 ? 2 : 1, idx + 37};
        float scale = .003f;
        return launch("init_q4_g64_weights", stream, p + idx, shape, &scale, variant);
    }

    int prepare(const char *name) {
        HIP_CHECK(hipStreamCreate(&stream));
        HIP_CHECK(hipEventCreate(&start));
        HIP_CHECK(hipEventCreate(&end));
        auto is = [name](const char *s) { return std::strcmp(name, s) == 0; };
        op = name;
        // Same inputs and output type across the three timing arms.
        struct DenseTarget { const char *small, *large, *op; };
        static constexpr DenseTarget dense[] = {
            {"bf16_gemm_4096", "bf16_gemm_8192", "bf16_gemm"},
            {"p3_bf16_gemm_4096", "p3_bf16_gemm_8192", "p3_bf16_gemm"},
            {"bf16_gemm_4096_streamk", "bf16_gemm_8192_streamk", "bf16_gemm_streamk"},
            {"fp8_gemm_4096", "fp8_gemm_8192", "fp8_gemm"},
            {"p3_fp8_gemm_4096", "p3_fp8_gemm_8192", "p3_fp8_gemm"},
            {"fp8_gemm_4096_streamk", "fp8_gemm_8192_streamk", "fp8_gemm_streamk"},
            {"i8_gemm_4096", "i8_gemm_8192", "i8_gemm"},
            {"p3_i8_gemm_4096", "p3_i8_gemm_8192", "p3_i8_gemm"},
            {"i8_gemm_4096_streamk", "i8_gemm_8192_streamk", "i8_gemm_streamk"},
        };
        int side = is("bf16_gemm") || is("fp8_gemm") || is("i8_gemm") ? 2048 : 0;
        if (variant == 2) {
            for (const auto &target : dense) {
                if (is(target.small) || is(target.large)) {
                    side = is(target.small) ? 4096 : 8192;
                    op = target.op;
                    break;
                }
            }
        }
        if (side) {
            d[0] = d[1] = d[2] = side;
            int count = d[0] * d[2];
            int bytes = std::strstr(op, "bf16") ? 2 : 1;
            for (int i = 0; i < 2; ++i) {
                HIP_CHECK(alloc(i, count, bytes));
                // Repeated 0x3c bytes are finite in both floating encodings.
                HIP_CHECK(hipMemsetAsync(p[i], 0x3c, size_t(count) * bytes, stream));
            }
            HIP_CHECK(alloc(2, count));
            if (std::strstr(op, "_streamk")) {
                auto plan = streamk_plan((side / 128) * (side / 128), side / (bytes == 2 ? 32 : 64));
                if (plan.groups) HIP_CHECK(alloc(3, plan.scratch_tiles() * 128 * 128));
            }
        } else if (variant == 2 && (is("bf16_lmhead_m4") || is("bf16_lmhead_m16") || is("bf16_lmhead_m64"))) {
            d[0] = is("bf16_lmhead_m4") ? 4 : is("bf16_lmhead_m16") ? 16 : 64;
            op = d[0] == 4 ? "bf16_gemv_vec" : "bf16_matmul_bf16w";
            d[1] = 151936;
            d[2] = 4096;
            d[3] = 1;
            for (int i = 0; i < 2; ++i) {
                size_t count = size_t(d[i])*d[2];
                HIP_CHECK(alloc(i, count, 2));
                HIP_CHECK(hipMemsetAsync(p[i], 0x3c, 2*count, stream));
            }
            HIP_CHECK(alloc(2, d[0]*d[1]));
        } else if (variant == 2 && (is("q4_bf16_m16") || is("q4_bf16_m64") ||
                   is("q4_bf16_qkv_m4") || is("q4_bf16_dual_m4") ||
                   is("q4_bf16_o_m4") || is("q4_bf16_down_m4") ||
                   is("q4_bf16_m16_n1024") || is("q4_bf16_m64_n1024") || is("q4_bf16_m64_bn64") ||
                   is("q4_bf16_dual_m16") || is("q4_bf16_dual_m64") || is("q4_bf16_qkv_m16") ||
                   is("q4_bf16_qkv_m64") || is("q4_bf16_m1_vec") || is("q4_bf16_m4_vec") ||
                   is("q4_bf16_m4_mfma") || is("q4_bf16_m16_split") || is("q4_bf16_m64_split"))) {
            bool dual = std::strstr(name,"dual"), qkv = std::strstr(name,"qkv");
            int m = d[0] = std::strstr(name,"_m16") ? 16 : std::strstr(name,"_m64") ? 64 :
                           is("q4_bf16_m1_vec") ? 1 : 4;
            int n = d[1] = dual ? 12288 : std::strstr(name,"n1024") ? 1024 : 4096;
            int k = d[2] = is("q4_bf16_down_m4") ? 12288 : 4096;
            HIP_CHECK(alloc(0, m*k, 2));
            HIP_CHECK(hipMemsetAsync(p[0], 0x3c, 2*m*k, stream));
            HIP_CHECK(hipError_t(weights(1, n, k)));
            if (qkv) {
                op = m == 4 ? "q4_g64_gemv_qkv" : "q4_g64_mfma_qkv";
                d[2] = 1024;
                d[3] = k;
                HIP_CHECK(hipError_t(weights(3, d[2], k)));
                HIP_CHECK(hipError_t(weights(5, d[2], k)));
                HIP_CHECK(alloc(7, m*n, 2));
                HIP_CHECK(alloc(8, m*d[2], 2));
                HIP_CHECK(alloc(9, m*d[2], 2));
            } else if (dual) {
                op = m == 4 ? "q4_g64_gemv_dual" : "q4_g64_mfma_dual";
                d[3] = d[4] = 1;
                HIP_CHECK(hipError_t(weights(4, n, k)));
                HIP_CHECK(alloc(7, m*n, 2));
            } else if (is("q4_bf16_o_m4") || is("q4_bf16_down_m4")) {
                op = "q4_g64_gemv_bf16";
                d[3] = d[4] = d[5] = 1;
                const char *override = std::getenv("GFX942_Q4_M4_SPLITS");
                int splits = override ? std::atoi(override) : k >= 8192 ? 4 : 2;
                if (splits != 1 && splits != 2 && splits != 4) return hipErrorInvalidValue;
                if (splits > 1 && q4_m4_mode() != M4Mode::Mfma) {
                    op = "q4_g64_gemv_m4_split";
                    d[6] = splits;
                    HIP_CHECK(alloc(6, splits*m*n));
                }
                HIP_CHECK(alloc(4, m*n, 2));
                HIP_CHECK(alloc(5, m*n, 2));
                HIP_CHECK(hipMemsetAsync(p[5], 0x3c, 2*m*n, stream));
            } else if (std::strstr(name, "_split")) {
                op = "q4_g64_mfma_split";
                d[3] = 2;
                d[4] = 1;
                d[6] = m == 64 ? 6432 : 32;
                d[7] = 4;
                HIP_CHECK(alloc(4, m*n, 2));
                HIP_CHECK(alloc(6, d[7]*m*n));
            } else {
                bool vec = std::strstr(name, "_vec");
                op = vec ? "q4_g64_2col" : "q4_g64_mfma_gemm";
                d[3] = vec ? 1 : 2;
                d[4] = 1;
                d[6] = is("q4_bf16_m64_bn64") ? 6464 : 0;
                HIP_CHECK(alloc(4, m*n, 2));
            }
        } else if (is("bf16_gemv_m1") || is("bf16_gemv_m4")) {
            op = "bf16_gemv_vec";
            d[0] = is("bf16_gemv_m1") ? 1 : 4;
            d[1] = d[2] = 4096;
            d[3] = d[4] = 1;
            for (int i = 0; i < 3; ++i) {
                size_t count = size_t(i == 1 ? d[1] : d[0]) * d[2];
                HIP_CHECK(alloc(i, count, 2));
                HIP_CHECK(hipMemsetAsync(p[i], 0x3c, 2 * count, stream));
            }
        } else if (is("q4_m1") || is("q4_m4")) {
            op = "q4_g64_gemm";
            d[0] = is("q4_m1") ? 1 : 4;
            d[1] = d[2] = 4096;
            d[3] = variant == 2 ? 2 : 1;
            HIP_CHECK(hipError_t(input(0, d[0] * d[2])));
            HIP_CHECK(hipError_t(weights(1, d[1], d[2])));
            HIP_CHECK(alloc(4, d[0] * d[1]));
        } else if (is("cascade") || (variant == 2 && is("cascade_prefetch"))) {
            int m = d[0] = 4, h = d[1] = 32, kv = d[2] = 8;
            int width = d[3] = 128, prefix = d[4] = 4096;
            int splits = d[5] = variant ? 76 : 16;
            HIP_CHECK(hipError_t(input(0, m * h * width)));
            HIP_CHECK(hipError_t(input(1, (prefix + m) * kv * width)));
            HIP_CHECK(hipError_t(input(2, (prefix + m) * kv * width)));
            HIP_CHECK(alloc(3, m * h * splits * (width + 2)));
            HIP_CHECK(alloc(4, m * h * width));
        } else if (is("deltanet")) {
            op = "deltanet_verify";
            int m = d[0] = 4, hv = d[1] = 16, hk = d[2] = 8;
            int dv = d[3] = 128, dk = d[4] = 128;
            HIP_CHECK(hipError_t(input(0, hv * dv * dk)));
            HIP_CHECK(hipError_t(input(1, m * hk * dk, .015625f)));
            HIP_CHECK(hipError_t(input(2, m * hk * dk)));
            HIP_CHECK(hipError_t(input(3, m * hv * dv)));
            for (int i = 4; i <= 5; ++i) {
                HIP_CHECK(alloc(i, m * hv));
                HIP_CHECK(hipMemsetAsync(p[i], 0x3f, m * hv * sizeof(float), stream));
            }
            HIP_CHECK(alloc(6, m * hv * dv));
            HIP_CHECK(alloc(7, m * hv * dv));
            HIP_CHECK(alloc(8, hv * dv * dk));
        } else if (is("moe")) {
            op = "moe_q4_g64_decode";
            int m = d[0] = 4, e = d[1] = 128, top = d[2] = 8;
            int dim = d[3] = 2048, hidden = d[4] = 768;
            d[5] = variant == 2 ? 2 : 1;
            HIP_CHECK(hipError_t(input(0, m * dim)));
            HIP_CHECK(alloc(1, m * top));
            HIP_CHECK(alloc(2, m * top));
            int ids[32];
            float probs[32];
            for (int i = 0; i < m * top; ++i) {
                ids[i] = (i * 19) % e;
                probs[i] = 1.f / top;
            }
            HIP_CHECK(hipMemcpy(p[1], ids, sizeof(ids), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(p[2], probs, sizeof(probs), hipMemcpyHostToDevice));
            HIP_CHECK(hipError_t(weights(3, e * 2 * hidden, dim)));
            HIP_CHECK(hipError_t(weights(6, e * dim, hidden)));
            HIP_CHECK(alloc(9, m * top * hidden));
            HIP_CHECK(alloc(10, m * top * dim));
            HIP_CHECK(alloc(11, m * dim));
        } else return hipErrorInvalidValue;
        return 0;
    }

    int step() {
        // Isolate prefetch at the same split count, seeds and launch shapes.
        if (!std::strcmp(op, "cascade_prefetch"))
            return attention<128, 4, true>(stream, p, d, true, true);
        if (variant == 2 && !std::strcmp(op, "cascade"))
            return attention<128, 4, false>(stream, p, d, true, true);
        HIP_CHECK(hipError_t(launch(op, stream, p, d, f, variant)));
        if (std::strcmp(op, "deltanet_verify") == 0) {
            void *args[] = {p[0], p[2], p[7], p[5], p[8]};
            return launch("deltanet_commit", stream, args, d, f, variant);
        }
        return 0;
    }
};
} // namespace

int main(int argc, char **argv) {
    Bench bench;
    int iters = 10;
    const char *name = nullptr;
    if (argc % 2 == 0) return 2;
    for (int i = 1; i < argc; i += 2) {
        if (!std::strcmp(argv[i], "--kernel")) name = argv[i + 1];
        else if (!std::strcmp(argv[i], "--variant")) {
            if (std::strcmp(argv[i + 1], "0") && std::strcmp(argv[i + 1], "1")
                && std::strcmp(argv[i + 1], "2")) return 2;
            bench.variant = std::atoi(argv[i + 1]);
        } else if (!std::strcmp(argv[i], "--iters")) {
            char *end;
            long value = std::strtol(argv[i + 1], &end, 10);
            if (*end || value < 1 || value > 1000000) return 2;
            iters = int(value);
        } else return 2;
    }
    if (!name) return 2;
    HIP_CHECK(hipError_t(bench.prepare(name)));
    HIP_CHECK(hipError_t(bench.step()));
    HIP_CHECK(hipEventRecord(bench.start, bench.stream));
    for (int i = 0; i < iters; ++i) HIP_CHECK(hipError_t(bench.step()));
    HIP_CHECK(hipEventRecord(bench.end, bench.stream));
    HIP_CHECK(hipEventSynchronize(bench.end));
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, bench.start, bench.end));
    std::printf("{\"kernel\":\"%s\",\"variant\":%d,\"iters\":%d,\"mean_ms\":%.9g}\n",
                name, bench.variant, iters, ms / iters);
    return 0;
}
#endif
