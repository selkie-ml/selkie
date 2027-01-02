"""Wave 66A offline verification: grouped MoE MFMA, 4x BM16 dense B=64, RoPE tables, B=1 occupancy."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.rocm_hip import real_model as real

REPO_ROOT = Path(__file__).resolve().parents[2]
HIP_DIR = REPO_ROOT / "selkie" / "backends" / "rocm_hip"


_EMULATOR_STUB = r"""
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <pthread.h>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct alignas(16) uint4 { unsigned x, y, z, w; };
struct alignas(16) float4 { float x, y, z, w; };
inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }

using hipStream_t = void *;
using hipError_t = int;
constexpr hipError_t hipSuccess = 0;
constexpr hipError_t hipErrorInvalidValue = 1;
inline const char *hipGetErrorString(hipError_t) { return "stub"; }
inline hipError_t hipGetLastError() { return hipSuccess; }

#define __global__
#define __device__
#define __host__
#define __shared__ static
#define __launch_bounds__(...)
#define ext_vector_type(n) vector_size(16)
using __half = _Float16;

inline float __uint_as_float(unsigned x) {
    float out;
    std::memcpy(&out, &x, 4);
    return out;
}
inline unsigned __float_as_uint(float x) {
    unsigned out;
    std::memcpy(&out, &x, 4);
    return out;
}
inline float rsqrtf(float x) { return 1.f / std::sqrt(x); }
template<class T> T __shfl_down(T v, int, int) { return v; }
inline void atomicOr(unsigned *addr, unsigned val) {
    std::atomic_ref<unsigned>(*addr).fetch_or(val, std::memory_order_relaxed);
}
using std::isnan; using std::isfinite;
struct alignas(8) uint2 { unsigned x, y; };
struct alignas(8) float2 { float x, y; };
inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }

inline int atomicAdd(int *addr, int val) {
    return std::atomic_ref<int>(*addr).fetch_add(val, std::memory_order_relaxed);
}

struct Barrier {
    pthread_barrier_t state;
    Barrier(int n) { assert(!pthread_barrier_init(&state, nullptr, n)); }
    ~Barrier() { pthread_barrier_destroy(&state); }
    void wait() { pthread_barrier_wait(&state); }
};

static dim3 blockIdx, gridDim, blockDim;
thread_local dim3 threadIdx;
static Barrier cta(256), waves[4]{{64},{64},{64},{64}}, halves[8]{{32},{32},{32},{32},{32},{32},{32},{32}};
static std::vector<std::string> g_launches;
static std::vector<dim3> g_grids;
static std::vector<dim3> g_blocks;

inline void __syncthreads() { cta.wait(); }
inline uint64_t __ballot(bool b) {
    static bool slots[256];
    int i = threadIdx.x;
    slots[i] = b;
    waves[i / 64].wait();
    uint64_t mask = 0;
    for (int j = 0; j < 64; ++j) mask |= uint64_t(slots[i / 64 * 64 + j]) << j;
    waves[i / 64].wait();
    return mask;
}
template<class T> T __shfl(T x, int src, int width) {
    static T slots[256];
    int i = threadIdx.x;
    Barrier &sync = (width == 64) ? waves[i / 64] : halves[i / 32];
    slots[i] = x;
    sync.wait();
    T y = slots[i / width * width + src];
    sync.wait();
    return y;
}
template<class T> T __shfl_xor(T x, int mask, int width) {
    return __shfl(x, (threadIdx.x % width) ^ mask, width);
}

#define hipLaunchKernelGGL(kernel, grid, block, shmem, stream, ...) \
    do { g_launches.emplace_back(#kernel); g_grids.push_back(dim3(grid)); g_blocks.push_back(dim3(block)); } while (0)

template<class V> V host_mma(uint64_t a, uint64_t b, V c) {
    static uint64_t left[256], right[256];
    int i = threadIdx.x, base = i / 64 * 64, lane = i % 64;
    left[i] = a; right[i] = b;
    waves[i / 64].wait();
    for (int r = 0; r < 4; ++r) {
        for (int h = 0; h < 4; ++h) {
            for (int j = 0; j < 4; ++j) {
                float x = __uint_as_float(unsigned(left[base + 16 * h + lane / 16 * 4 + r] >> (16 * j)) << 16);
                float y = __uint_as_float(unsigned(right[base + 16 * h + lane % 16] >> (16 * j)) << 16);
                c[r] = fmaf(x, y, c[r]);
            }
        }
    }
    waves[i / 64].wait();
    return c;
}

#include <functional>

static std::function<void()> g_pool_fn;
static int g_pool_active = 0;
static std::atomic<bool> g_pool_stop{false};
static pthread_barrier_t g_pool_start, g_pool_done;
static std::vector<std::thread> g_pool_threads;

static void ensure_pool() {
    if (!g_pool_threads.empty()) return;
    assert(!pthread_barrier_init(&g_pool_start, nullptr, 257));
    assert(!pthread_barrier_init(&g_pool_done, nullptr, 257));
    g_pool_threads.reserve(256);
    for (int t = 0; t < 256; ++t) {
        g_pool_threads.emplace_back([t] {
            threadIdx = dim3(t, 0, 0);
            for (;;) {
                pthread_barrier_wait(&g_pool_start);
                if (g_pool_stop.load(std::memory_order_relaxed)) break;
                if (t < g_pool_active) g_pool_fn();
                pthread_barrier_wait(&g_pool_done);
            }
        });
    }
}

static void shutdown_pool() {
    if (g_pool_threads.empty()) return;
    g_pool_stop.store(true, std::memory_order_relaxed);
    pthread_barrier_wait(&g_pool_start);
    for (auto &w : g_pool_threads) w.join();
    g_pool_threads.clear();
    pthread_barrier_destroy(&g_pool_start);
    pthread_barrier_destroy(&g_pool_done);
}

template<class Fn>
void run_cta(int threads, Fn fn, dim3 bidx = dim3(0, 0, 0), dim3 gdim = dim3(1, 1, 1)) {
    assert(threads == 64 || threads == 256);
    ensure_pool();
    blockIdx = bidx;
    gridDim = gdim;
    blockDim = dim3(threads);
    g_pool_active = threads;
    g_pool_fn = std::ref(fn);
    pthread_barrier_wait(&g_pool_start);
    pthread_barrier_wait(&g_pool_done);
}
"""


def _prepare_patched_hip(tmp_path: Path) -> Path:
    src = (HIP_DIR / "gfx942_kernels.hip").read_text()
    src = src.replace("#include <hip/hip_runtime.h>", "").replace("#include <hip/hip_fp16.h>", "")
    marker = "#else\n    return c;\n#endif"
    assert src.count(marker) == 1
    src = src.replace(marker, "#else\n    if constexpr (F == BF16) return host_mma(a, b, c);\n    return c;\n#endif")
    hip_copy = tmp_path / "gfx942_emu.hip"
    hip_copy.write_text(src)
    (tmp_path / "transformer.hip").write_text((HIP_DIR / "transformer.hip").read_text())
    return hip_copy


@pytest.mark.parametrize("routes,experts", [
    (8, 128), (32, 128), (128, 128), (512, 128), (1200, 128), (65536, 128), (524288, 128),
])
def test_moe_group_workspace_and_tile_bound(routes, experts):
    ws = real.moe_group_workspace_bytes(routes, experts)
    assert ws % 16 == 0
    max_tiles = min(routes, experts + 1 + routes // 16)
    # Verify worst-case bucket partitions never exceed max_tiles.
    rng = np.random.default_rng(routes + experts)
    for _ in range(32):
        ids = rng.integers(-1, experts + 1, size=routes, dtype=np.int32)
        buckets = np.where((ids >= 0) & (ids < experts), ids, experts)
        counts = np.bincount(buckets, minlength=experts + 1)
        total_tiles = int(np.sum((counts + 15) // 16))
        assert total_tiles <= max_tiles


def test_wave64_grouped_moe_bm16_and_rope_emulator(tmp_path):
    compiler = shutil.which("g++")
    if not compiler or not sys.platform.startswith("linux"):
        pytest.skip("Linux g++ not available")
    hip_file = _prepare_patched_hip(tmp_path)
    driver_cpp = tmp_path / "wave66a_emu.cpp"
    driver_cpp.write_text(
        _EMULATOR_STUB
        + f'\n#include "{hip_file}"\n'
        + r"""
using namespace transformer;
using std::vector;
using B = vector<bf>;

static B make_bf(int count, uint32_t seed) {
    B out(count);
    for (int i = 0; i < count; ++i)
        out[i] = mat_bf16((int(mix_bits(i, seed) % 31) - 15) / 32.f);
    return out;
}

struct Q4W {
    vector<u32> words;
    vector<Q4Params<__half>> meta;
    Q4W(int elems, uint32_t seed) : words(elems / 8), meta(elems / 64) {
        for (size_t i = 0; i < words.size(); ++i) words[i] = mix_bits(u32(i), seed);
        for (size_t i = 0; i < meta.size(); ++i)
            meta[i] = {__half((1 + int(i % 3)) / 64.f), __half(-(1 + int(i % 5)) / 32.f)};
    }
    HalfPanel panel() {
        return {reinterpret_cast<uint4 *>(words.data()),
                reinterpret_cast<__half *>(meta.data()), nullptr};
    }
    float at_bf16(size_t i) const {
        auto p = meta[i / 64];
        return mat_f32(mat_bf16(fmaf(float((words[i / 8] >> (4 * (i % 8))) & 15),
                                     float(p.scale), float(p.offset))));
    }
    float at_fp32(size_t i) const {
        auto p = meta[i / 64];
        return fmaf(float((words[i / 8] >> (4 * (i % 8))) & 15),
                    float(p.scale), float(p.offset));
    }
    double dot(const B &x, int row, size_t col_row, int k, bool round_w) const {
        double s = 0.0;
        for (int j = 0; j < k; ++j) {
            float w = round_w ? at_bf16(col_row * k + j) : at_fp32(col_row * k + j);
            s += double(mat_f32(x[size_t(row) * k + j])) * double(w);
        }
        return s;
    }
};

static vector<bf> run_grouped_moe_case(int m, int e, int top, int dim, int hidden,
                                       const vector<int> &ids, const vector<float> &probs,
                                       const B &x, const B &res,
                                       Q4W &gate_w, Q4W &up_w, Q4W &down_w,
                                       bool check_ref) {
    int routes = m * top;
    int max_t = int(moe_max_tiles(routes, e));
    MoeGroupOffsets off = moe_group_offsets(routes, e);
    vector<int> ws_buf((off.total_bytes + 3) / 4 + 4, 0x55);
    uintptr_t addr = uintptr_t(ws_buf.data());
    void *aligned_ws = reinterpret_cast<void *>((addr + 15) & ~uintptr_t(15));
    MoeGroupLayout layout = moe_group_bind(aligned_ws, off);

    run_cta(256, [&] {
        moe_group_build(ids.data(), routes, e, layout.counts, layout.offsets,
                        layout.route_order, layout.tile_count, layout.tiles);
    });

    // Verify histogram, prefix sums, tile bound, and ascending route order.
    assert(layout.offsets[0] == 0 && layout.offsets[e + 1] == routes);
    assert(*layout.tile_count <= max_t);
    vector<int> seen(routes, 0);
    for (int b = 0; b <= e; ++b) {
        int lo = layout.offsets[b], hi = layout.offsets[b + 1];
        assert(hi - lo == layout.counts[b]);
        for (int i = lo; i < hi; ++i) {
            int r = layout.route_order[i];
            assert(r >= 0 && r < routes && ++seen[r] == 1);
            int ex = ids[r];
            int bucket = (unsigned(ex) < unsigned(e)) ? ex : e;
            assert(bucket == b);
            if (i > lo) assert(layout.route_order[i - 1] < r);
        }
    }
    for (int c : seen) assert(c == 1);

    B active(size_t(routes) * hidden, 0xdead);
    vector<float> partial(size_t(routes) * dim, -12345.f);
    B out(size_t(m) * dim, 0xdead);

    bool use_mfma = (m >= 16);
    auto run_gate = [&](auto bn_tag) {
        constexpr int BN = decltype(bn_tag)::value;
        int nx = (hidden + BN - 1) / BN;
        for (int ty = 0; ty < *layout.tile_count; ++ty) {
            for (int bx = 0; bx < nx; ++bx) {
                run_cta(256, [&] {
                    if (use_mfma) {
                        experts_grouped_mfma<BN, true, true>(
                            x.data(), layout.route_order, layout.tile_count, layout.tiles,
                            gate_w.panel(), up_w.panel(), active.data(), top, hidden, dim);
                    } else {
                        experts_grouped_vec<BN, true, true>(
                            x.data(), layout.route_order, layout.tile_count, layout.tiles,
                            gate_w.panel(), up_w.panel(), active.data(), top, hidden, dim);
                    }
                }, dim3(bx, ty, 0), dim3(nx, *layout.tile_count, 1));
            }
        }
    };
    auto run_down = [&](auto bn_tag) {
        constexpr int BN = decltype(bn_tag)::value;
        int nx = (dim + BN - 1) / BN;
        for (int ty = 0; ty < *layout.tile_count; ++ty) {
            for (int bx = 0; bx < nx; ++bx) {
                run_cta(256, [&] {
                    if (use_mfma) {
                        experts_grouped_mfma<BN, false, true>(
                            active.data(), layout.route_order, layout.tile_count, layout.tiles,
                            down_w.panel(), Panel{}, partial.data(), top, dim, hidden);
                    } else {
                        experts_grouped_vec<BN, false, true>(
                            active.data(), layout.route_order, layout.tile_count, layout.tiles,
                            down_w.panel(), Panel{}, partial.data(), top, dim, hidden);
                    }
                }, dim3(bx, ty, 0), dim3(nx, *layout.tile_count, 1));
            }
        }
    };
    if (use_mfma && !(hidden % 32)) run_gate(std::integral_constant<int, 32>{});
    else run_gate(std::integral_constant<int, 16>{});
    if (use_mfma && !(dim % 32)) run_down(std::integral_constant<int, 32>{});
    else run_down(std::integral_constant<int, 16>{});

    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < dim; ++c) {
            blockIdx = dim3(c / 256, r, 0);
            gridDim = dim3((dim + 255) / 256, m, 1);
            blockDim = dim3(256);
            threadIdx = dim3(c % 256);
            combine(partial.data(), probs.data(), out.data(), res.data(), top, dim, m);
        }
    }

    if (check_ref) {
        for (int r = 0; r < routes; ++r) {
            int ex = ids[r];
            if (unsigned(ex) >= unsigned(e)) {
                for (int c = 0; c < hidden; ++c) assert(std::isnan(mat_f32(active[size_t(r) * hidden + c])));
                for (int c = 0; c < dim; ++c) assert(std::isnan(partial[size_t(r) * dim + c]));
                continue;
            }
            for (int c = 0; c < hidden; ++c) {
                double g = gate_w.dot(x, r / top, size_t(ex) * hidden + c, dim, use_mfma);
                double u = up_w.dot(x, r / top, size_t(ex) * hidden + c, dim, use_mfma);
                bf expect = use_mfma
                    ? mat_bf16(gated(mat_f32(mat_bf16(float(g))), mat_f32(mat_bf16(float(u)))))
                    : mat_bf16(gated(float(g), float(u)));
                bf got = active[size_t(r) * hidden + c];
                float diff = std::fabs(mat_f32(got) - mat_f32(expect));
                float tol = use_mfma ? 1e-3f * std::fmax(1.f, std::fabs(mat_f32(expect))) : 2e-5f * std::fmax(1.f, std::fabs(mat_f32(expect)));
                assert(diff <= tol);
            }
            for (int c = 0; c < dim; ++c) {
                double dval = down_w.dot(active, r, size_t(ex) * dim + c, hidden, use_mfma);
                float got = partial[size_t(r) * dim + c];
                float diff = std::fabs(got - float(dval));
                float tol = use_mfma ? 1e-3f * std::fmax(1.f, std::fabs(float(dval))) : 1e-5f * std::fmax(1.f, std::fabs(float(dval)));
                assert(diff <= tol);
            }
        }
        // Check ordered FP32 combine for valid rows.
        for (int tok = 0; tok < m; ++tok) {
            bool has_bad = false;
            for (int j = 0; j < top; ++j) has_bad |= (unsigned(ids[tok * top + j]) >= unsigned(e));
            for (int c = 0; c < dim; ++c) {
                float val = mat_f32(out[size_t(tok) * dim + c]);
                if (has_bad) { assert(std::isnan(val)); continue; }
                float total = 0.f;
                for (int j = 0; j < top; ++j) {
                    int rt = tok * top + j;
                    total = fmaf(probs[rt], partial[size_t(rt) * dim + c], total);
                }
                assert(out[size_t(tok) * dim + c] == mat_bf16(total + mat_f32(res[size_t(tok) * dim + c])));
            }
        }
    }
    return out;
}

static int j_mod(int r, int top) { return r % top; }

static void test_grouped_moe_matrix() {
    constexpr int E = 128, TOP = 8, D = 64, F = 64;
    Q4W gate_w(E * F * D, 11), up_w(E * F * D, 23), down_w(E * D * F, 37);

    // 1. B=1, 4, 16, 64 with dispersed + duplicate expert IDs (covering exact
    // bucket sizes 1, 2, 3, 4, 7, 8, 16, 17, 32, 35) and B=64 BN=32.
    // Note: on 4-vCPU hosts 256-thread barriers take ~ms each, so m=64 uses a
    // realistic skewed expert mix spanning all tile/branch regimes plus a
    // separate all-128-dispersed moe_group_build test below.
    for (int m : {1, 4, 16, 64}) {
        int routes = m * TOP;
        vector<int> ids(routes);
        vector<float> probs(routes);
        if (m == 64) {
            // Exact bucket counts summing to 512:
            // e=5:35, e=9:17, e=13:8, e=14:7, e=20:4, e=21:3, e=22:2, e=23:1,
            // e=40..52 (13 experts): 32 each = 416, e=127:19 -> total 512.
            int p = 0;
            auto fill = [&](int ex, int n) { for (int i = 0; i < n; ++i) ids[p++] = ex; };
            fill(5, 35); fill(9, 17); fill(13, 8); fill(14, 7);
            fill(20, 4); fill(21, 3); fill(22, 2); fill(23, 1);
            for (int k = 0; k < 13; ++k) fill(40 + k, 32);
            fill(127, routes - p);
            // Permute deterministically so routes are dispersed across tokens.
            for (int i = routes - 1; i > 0; --i) {
                int j = int(mix_bits(i, 4242) % (i + 1));
                std::swap(ids[i], ids[j]);
            }
        } else if (m == 16) {
            // 128 routes spanning m_e=1..17 across experts 0..127.
            int p = 0;
            auto fill = [&](int ex, int n) { for (int i = 0; i < n; ++i) ids[p++] = ex; };
            fill(0, 17); fill(7, 8); fill(8, 7); fill(15, 4); fill(16, 3); fill(17, 2); fill(18, 1);
            while (p < routes) { ids[p] = 30 + (p % 6); ++p; }
        } else {
            for (int r = 0; r < routes; ++r)
                ids[r] = int(mix_bits(r, 99 + m) % E);
        }
        for (int r = 0; r < routes; ++r) probs[r] = 1.f / TOP;
        B x = make_bf(m * D, 100 + m), res = make_bf(m * D, 200 + m);
        (void)run_grouped_moe_case(m, E, TOP, D, F, ids, probs, x, res, gate_w, up_w, down_w, true);
    }

    // 1b. Worst-case dispersed B=64 (all 128 experts hit) moe_group_build check.
    {
        int routes = 64 * TOP;
        vector<int> ids(routes);
        for (int r = 0; r < routes; ++r) ids[r] = r % E;
        MoeGroupOffsets off = moe_group_offsets(routes, E);
        vector<int> ws_buf((off.total_bytes + 3) / 4 + 4, 0);
        void *aligned_ws = reinterpret_cast<void *>((uintptr_t(ws_buf.data()) + 15) & ~uintptr_t(15));
        MoeGroupLayout layout = moe_group_bind(aligned_ws, off);
        run_cta(256, [&] {
            moe_group_build(ids.data(), routes, E, layout.counts, layout.offsets,
                            layout.route_order, layout.tile_count, layout.tiles);
        });
        assert(layout.offsets[E + 1] == routes && *layout.tile_count == E);
        for (int ex = 0; ex < E; ++ex) assert(layout.counts[ex] == 4);
    }

    // 2. Invalid expert sentinel (-1 and E) writes NaN only to invalid route slots.
    {
        int m = 4, routes = m * TOP;
        vector<int> ids(routes, 3);
        ids[1] = -1;
        ids[10] = E;
        ids[11] = E + 5;
        vector<float> probs(routes, 1.f / TOP);
        B x = make_bf(m * D, 303), res = make_bf(m * D, 404);
        (void)run_grouped_moe_case(m, E, TOP, D, F, ids, probs, x, res, gate_w, up_w, down_w, true);
    }

    // 3. Multi-chunk scatter (routes = 1200 > Chunk=1024).
    {
        int m = 150, routes = m * TOP;
        vector<int> ids(routes);
        for (int r = 0; r < routes; ++r) ids[r] = int(mix_bits(r, 777) % E);
        MoeGroupOffsets off = moe_group_offsets(routes, E);
        vector<int> ws_buf((off.total_bytes + 3) / 4 + 4, 0);
        void *aligned_ws = reinterpret_cast<void *>((uintptr_t(ws_buf.data()) + 15) & ~uintptr_t(15));
        MoeGroupLayout layout = moe_group_bind(aligned_ws, off);
        run_cta(256, [&] {
            moe_group_build(ids.data(), routes, E, layout.counts, layout.offsets,
                            layout.route_order, layout.tile_count, layout.tiles);
        });
        assert(layout.offsets[E + 1] == routes && *layout.tile_count <= int(moe_max_tiles(routes, E)));
        vector<int> seen(routes, 0);
        for (int b = 0; b <= E; ++b) {
            for (int i = layout.offsets[b]; i < layout.offsets[b + 1]; ++i) {
                int r = layout.route_order[i];
                assert(r >= 0 && r < routes && ++seen[r] == 1);
                if (i > layout.offsets[b]) assert(layout.route_order[i - 1] < r);
            }
        }
        for (int s : seen) assert(s == 1);
    }

    // 4. Forced 7->8 sibling transition & prefill suffix-mutation causality:
    // row 0's expert has 7 occurrences in batch A and 8 occurrences in batch B.
    // Batch-uniform dispatch guarantees EXACT bit-for-bit same_vs_distinct == 0.0!
    {
        int m = 16, routes = m * TOP;
        vector<int> ids_a(routes), ids_b(routes);
        vector<float> probs(routes, 1.f / TOP);
        for (int j = 0; j < TOP; ++j) ids_a[j] = ids_b[j] = j;
        // Siblings pack into 6 experts (total 120 routes).
        for (int r = TOP; r < routes; ++r) {
            ids_a[r] = 20 + (r % 4);
            ids_b[r] = 24 + (r % 4);
        }
        // Force expert 0 (used by token 0) to have m_e == 7 in batch A and m_e == 8 in batch B!
        for (int k = 0; k < 6; ++k) ids_a[TOP + k] = 0;
        for (int k = 0; k < 7; ++k) ids_b[TOP + k] = 0;
        B xa = make_bf(m * D, 501), xb = make_bf(m * D, 502);
        B ra = make_bf(m * D, 601), rb = make_bf(m * D, 602);
        std::copy_n(xa.data(), D, xb.data());
        std::copy_n(ra.data(), D, rb.data());
        B ya = run_grouped_moe_case(m, E, TOP, D, F, ids_a, probs, xa, ra, gate_w, up_w, down_w, false);
        B yb = run_grouped_moe_case(m, E, TOP, D, F, ids_b, probs, xb, rb, gate_w, up_w, down_w, false);
        for (int c = 0; c < D; ++c) assert(ya[c] == yb[c]);

        // Also verify m=4 (vec path) forced 7->8 transition across sibling routing.
        int m4 = 4, r4 = m4 * TOP;
        vector<int> i4a(r4, 10), i4b(r4, 10);
        vector<float> p4(r4, 1.f / TOP);
        for (int j = 0; j < TOP; ++j) i4a[j] = i4b[j] = j;
        for (int k = 0; k < 6; ++k) i4a[TOP + k] = 0;
        for (int k = 0; k < 7; ++k) i4b[TOP + k] = 0;
        B x4a = make_bf(m4 * D, 701), x4b = make_bf(m4 * D, 702);
        B r4a = make_bf(m4 * D, 801), r4b = make_bf(m4 * D, 802);
        std::copy_n(x4a.data(), D, x4b.data());
        std::copy_n(r4a.data(), D, r4b.data());
        B y4a = run_grouped_moe_case(m4, E, TOP, D, F, i4a, p4, x4a, r4a, gate_w, up_w, down_w, false);
        B y4b = run_grouped_moe_case(m4, E, TOP, D, F, i4b, p4, x4b, r4b, gate_w, up_w, down_w, false);
        for (int c = 0; c < D; ++c) assert(y4a[c] == y4b[c]);
    }
    puts("PASS: grouped MoE (B=1,4,16,64, skewed, invalid, multi-chunk, sibling isolation)");
}

static void test_4x_bm16_b64_and_rope() {
    // Compare 4x BM16 (BK=512 / BK=256) vs BM64 (BK=64) at B=64.
    constexpr int M = 64, N = 32, K = 576;
    B x = make_bf(M * K, 12), res = make_bf(M * N, 19);
    Q4W w(N * K, 29), g(N * K, 31), u(N * K, 41);
    B y16_n16(M * N), y64_n16(M * N), y16_n32(M * N), y64_n32(M * N);
    for (int by = 0; by < 4; ++by) {
        for (int bx = 0; bx < 2; ++bx) {
            run_cta(256, [&] {
                q4_g64_mfma_gemm<16, 16, true>(reinterpret_cast<const uint4 *>(x.data()),
                    w.panel(), y16_n16.data(), res.data(), M, N, K, true, 1);
            }, dim3(bx, by, 0), dim3(2, 4, 1));
        }
        run_cta(256, [&] {
            q4_g64_mfma_gemm<16, 32, true>(reinterpret_cast<const uint4 *>(x.data()),
                w.panel(), y16_n32.data(), res.data(), M, N, K, true, 1);
        }, dim3(0, by, 0), dim3(1, 4, 1));
    }
    for (int bx = 0; bx < 2; ++bx) {
        run_cta(256, [&] {
            q4_g64_mfma_gemm<64, 16, true>(reinterpret_cast<const uint4 *>(x.data()),
                w.panel(), y64_n16.data(), res.data(), M, N, K, true, 1);
        }, dim3(bx, 0, 0), dim3(2, 1, 1));
    }
    run_cta(256, [&] {
        q4_g64_mfma_gemm<64, 32, true>(reinterpret_cast<const uint4 *>(x.data()),
            w.panel(), y64_n32.data(), res.data(), M, N, K, true, 1);
    }, dim3(0, 0, 0), dim3(1, 1, 1));
    assert(y16_n16 == y64_n16);
    assert(y16_n32 == y64_n32);

    // Dual and QKV at M=64: 4x BM16 vs BM64 numerical execution parity.
    B d16(M * N), d64(M * N);
    for (int by = 0; by < 4; ++by) {
        run_cta(256, [&] {
            q4_g64_mfma_dual<16>(reinterpret_cast<const uint4 *>(x.data()),
                g.panel(), u.panel(), d16.data(), M, N, K);
        }, dim3(0, by, 0), dim3(1, 4, 1));
    }
    run_cta(256, [&] {
        q4_g64_mfma_dual<64>(reinterpret_cast<const uint4 *>(x.data()),
            g.panel(), u.panel(), d64.data(), M, N, K);
    }, dim3(0, 0, 0), dim3(1, 1, 1));
    assert(d16 == d64);

    Q4W qw_m(32 * K, 51), kw_m(16 * K, 53), vw_m(16 * K, 57);
    B yq16(M * 32), yk16(M * 16), yv16(M * 16);
    B yq64(M * 32), yk64(M * 16), yv64(M * 16);
    for (int by = 0; by < 4; ++by) {
        for (int bx = 0; bx < 4; ++bx) {
            run_cta(256, [&] {
                q4_g64_mfma_qkv<16>(reinterpret_cast<const uint4 *>(x.data()),
                    qw_m.panel(), kw_m.panel(), vw_m.panel(),
                    yq16.data(), yk16.data(), yv16.data(), M, 32, 16, K);
            }, dim3(bx, by, 0), dim3(4, 4, 1));
        }
    }
    for (int bx = 0; bx < 4; ++bx) {
        run_cta(256, [&] {
            q4_g64_mfma_qkv<64>(reinterpret_cast<const uint4 *>(x.data()),
                qw_m.panel(), kw_m.panel(), vw_m.panel(),
                yq64.data(), yk64.data(), yv64.data(), M, 32, 16, K);
        }, dim3(bx, 0, 0), dim3(4, 1, 1));
    }
    assert(yq16 == yq64 && yk16 == yk64 && yv16 == yv64);

    // Sibling isolation for 4x BM16: mutate rows 16..63, row 0..15 must be bit-identical.
    B x2 = x, res2 = res;
    for (int i = 16 * K; i < M * K; ++i) x2[i] ^= 0x0101;
    for (int i = 16 * N; i < M * N; ++i) res2[i] ^= 0x0040;
    B y16_b(M * N);
    for (int by = 0; by < 4; ++by) {
        run_cta(256, [&] {
            q4_g64_mfma_gemm<16, 32, true>(reinterpret_cast<const uint4 *>(x2.data()),
                w.panel(), y16_b.data(), res2.data(), M, N, K, true, 1);
        }, dim3(0, by, 0), dim3(1, 4, 1));
    }
    for (int i = 0; i < 16 * N; ++i) assert(y16_n32[i] == y16_b[i]);

    // Dispatch checks: q4_tile_hint, q4_g64_mfma_qkv, q4_g64_mfma_dual, B=1 1col, moe d[5]==2.
    assert(q4_tile_hint(16, 4096, 0) == 16 && q4_tile_hint(16, 12288, 0) == 32);
    assert(q4_tile_hint(32, 4096, 0) == 64 && q4_tile_hint(32, 12288, 0) == 6432);
    assert(q4_tile_hint(64, 4096, 0) == 64 && q4_tile_hint(64, 12288, 0) == 6432);
    assert(q4_tile_hint(65, 4096, 0) == 64);
    assert(q4_tile_hint(128, 4096, 0) == 128);
    assert(q4_tile_hint(64, 4096, 6432) == 6432);

    alignas(16) int span[64]{};
    void *p[14];
    for (auto &ptr : p) ptr = span;
    for (int m : {16, 17, 32, 64}) {
        const char *tile = m == 16 ? "<16>" : "<64>";
        p[3] = p[6] = span;
        int qkv_d[] = {m, 4096, 1024, 4096};
        g_launches.clear(); g_grids.clear();
        assert(launch("q4_g64_mfma_qkv", nullptr, p, qkv_d, nullptr, 2) == hipSuccess);
        assert(g_launches.front().find(std::string("q4_g64_mfma_qkv") + tile) != std::string::npos);
        assert(g_grids.front().x == 384 && g_grids.front().y == 1);

        p[3] = p[6] = nullptr;
        int dual_d[] = {m, 12288, 4096, 1, 1};
        g_launches.clear(); g_grids.clear();
        assert(launch("q4_g64_mfma_dual", nullptr, p, dual_d, nullptr, 2) == hipSuccess);
        assert(g_launches.front().find(std::string("q4_g64_mfma_dual") + tile) != std::string::npos);
        assert(g_grids.front().x == 384 && g_grids.front().y == 1);
    }

    // B=1 O/down occupancy knob: 512 blocks default vs 1024 blocks with GFX942_Q4_M1_1COL=1.
    p[3] = nullptr;
    int o_d[] = {1, 4096, 4096, 1, 1, 0};
    unsetenv("GFX942_Q4_M1_1COL");
    g_launches.clear(); g_grids.clear();
    assert(launch("q4_g64_gemv_bf16", nullptr, p, o_d, nullptr, 2) == hipSuccess);
    assert(g_launches.front().find("q4_vec_2col") != std::string::npos && g_grids.front().x == 512);
    setenv("GFX942_Q4_M1_1COL", "1", 1);
    g_launches.clear(); g_grids.clear();
    assert(launch("q4_g64_gemv_bf16", nullptr, p, o_d, nullptr, 2) == hipSuccess);
    assert(g_launches.front().find("q4_vec_v2") != std::string::npos && g_grids.front().x == 1024);
    unsetenv("GFX942_Q4_M1_1COL");

    // Exact-length legacy ABI ASan checks: legacy RoPE (7 dims, 8 ptrs) and
    // legacy MoE (6 dims, 13 ptrs) must never read past their documented bounds.
    {
        void *rp8[8] = {span, span, span, nullptr, nullptr, span, span, nullptr};
        int rd7[7] = {1, 1, 4, 2, 128, 64, 0};
        float rf2[2] = {1000000.f, 1e-6f};
        assert(launch("qk_norm_rope_kv_bf16", nullptr, rp8, rd7, rf2, 2) == hipSuccess);
        // Misaligned RoPE table pointers must be rejected.
        void *rt10[10] = {span, span, span, nullptr, nullptr, span, span, nullptr,
                          reinterpret_cast<char *>(span) + 2, span};
        assert(launch("qk_norm_rope_kv_table_bf16", nullptr, rt10, rd7, rf2, 2) == hipErrorInvalidValue);
        rt10[8] = span;
        assert(launch("qk_norm_rope_kv_table_bf16", nullptr, rt10, rd7, rf2, 2) == hipSuccess);

        void *mp13[13];
        for (auto &ptr : mp13) ptr = span;
        int md6[6] = {1, 128, 8, 2048, 768, 1};
        assert(launch("moe_bf16_decode", nullptr, mp13, md6, nullptr, 2) == hipSuccess);
        md6[5] = 2;
        assert(launch("moe_bf16_decode", nullptr, mp13, md6, nullptr, 2) == hipErrorInvalidValue);
    }

    // FP32 RoPE table parity vs inline powf/cosf/sinf across short & long positions
    // (including pos=40757, where FP64 vs FP32 phase diverges by > 0.02 BF16!).
    constexpr int heads = 4, kv = 2;
    float theta = 1000000.f, eps = 1e-6f;
    for (int test_pos : {37, 2048, 8192, 40757}) {
        int cap = test_pos + 1;
        vector<float> cos_tab(size_t(cap) * 64), sin_tab(size_t(cap) * 64);
        for (int l = 0; l < 64; ++l) {
            float inv = std::pow(theta, -float(l) / 64.f);
            float ang = float(test_pos) * inv;
            cos_tab[size_t(test_pos) * 64 + l] = std::cos(ang);
            sin_tab[size_t(test_pos) * 64 + l] = std::sin(ang);
        }
        B q1 = make_bf(heads * 128, 7), q2 = q1;
        B k1 = make_bf(kv * 128, 8), k2 = k1;
        B v1 = make_bf(kv * 128, 9), v2 = v1;
        if (test_pos == 40757) {
            q1[1] = q2[1] = mat_bf16(8.f);
            q1[65] = q2[65] = mat_bf16(0.f);
        }
        B qw = make_bf(128, 10), kw = make_bf(128, 11);
        B kc1(size_t(cap) * kv * 128, 0), kc2(size_t(cap) * kv * 128, 0);
        B vc1(size_t(cap) * kv * 128, 0), vc2(size_t(cap) * kv * 128, 0);
        int cur = test_pos;
        Context ctx{1, heads, kv, cap, 0, &cur};
        for (int h = 0; h < heads + kv; ++h) {
            run_cta(64, [&] {
                rotate<false>(q1.data(), k1.data(), v1.data(), test_pos == 40757 ? nullptr : qw.data(),
                              test_pos == 40757 ? nullptr : kw.data(), kc1.data(), vc1.data(), ctx, theta, eps);
            }, dim3(h, 0, 0), dim3(heads + kv, 1, 1));
            run_cta(64, [&] {
                rotate_table<false>(q2.data(), k2.data(), v2.data(), test_pos == 40757 ? nullptr : qw.data(),
                                    test_pos == 40757 ? nullptr : kw.data(), kc2.data(), vc2.data(), ctx, eps,
                                    cos_tab.data(), sin_tab.data());
            }, dim3(h, 0, 0), dim3(heads + kv, 1, 1));
        }
        for (size_t i = 0; i < q1.size(); ++i) assert(q1[i] == q2[i]);
        size_t slot = size_t(test_pos) * kv * 128;
        for (size_t i = 0; i < size_t(kv) * 128; ++i) {
            assert(kc1[slot + i] == kc2[slot + i]);
            assert(vc1[slot + i] == vc2[slot + i]);
        }
    }

    // moe_bf16_grouped dispatch, alignment, and validation checks.
    vector<int> moe_ws(4096, 0);
    void *mp[14];
    for (auto &ptr : mp) ptr = span;
    mp[9] = span;
    mp[13] = reinterpret_cast<void *>((uintptr_t(moe_ws.data()) + 15) & ~uintptr_t(15));
    int ws_bytes = int(moe_group_offsets(64 * 8, 128).total_bytes);
    int md[] = {64, 128, 8, 2048, 768, 2, ws_bytes};
    g_launches.clear(); g_grids.clear();
    assert(launch("moe_bf16_grouped", nullptr, mp, md, nullptr, 2) == hipSuccess);
    assert(g_launches.size() == 4);
    assert(g_launches[0] == "moe_group_build");
    assert(g_launches[1].find("experts_grouped_mfma<32, true") != std::string::npos);
    assert(g_grids[1].x == 24 && g_grids[1].y == 161);
    assert(g_launches[2].find("experts_grouped_mfma<32, false") != std::string::npos);
    assert(g_grids[2].x == 64 && g_grids[2].y == 161);
    assert(g_launches[3] == "combine");
    // m < 16 dispatches batch-uniform experts_grouped_vec.
    md[0] = 4;
    g_launches.clear();
    assert(launch("moe_bf16_grouped", nullptr, mp, md, nullptr, 2) == hipSuccess);
    assert(g_launches[1].find("experts_grouped_vec<16, true") != std::string::npos);
    assert(g_launches[2].find("experts_grouped_vec<16, false") != std::string::npos);
    md[0] = 64;
    // Reject undersized workspace, misaligned scalars, null workspace, and variant != 2.
    md[6] = ws_bytes - 1;
    assert(launch("moe_bf16_grouped", nullptr, mp, md, nullptr, 2) == hipErrorInvalidValue);
    md[6] = ws_bytes;
    assert(launch("moe_bf16_grouped", nullptr, mp, md, nullptr, 1) == hipErrorInvalidValue);
    mp[1] = reinterpret_cast<char *>(span) + 2;
    assert(launch("moe_bf16_grouped", nullptr, mp, md, nullptr, 2) == hipErrorInvalidValue);
    mp[1] = span;
    mp[8] = reinterpret_cast<char *>(span) + 1;
    assert(launch("moe_bf16_grouped", nullptr, mp, md, nullptr, 2) == hipErrorInvalidValue);
    mp[8] = span;
    mp[13] = nullptr;
    assert(launch("moe_bf16_grouped", nullptr, mp, md, nullptr, 2) == hipErrorInvalidValue);

    puts("PASS: 4x BM16 dense B=64, sibling isolation, QKV/dual/B1-1col, RoPE FP32 table, grouped MoE ABI");
}

int main() {
    test_grouped_moe_matrix();
    test_4x_bm16_b64_and_rope();
    shutdown_pool();
    return 0;
}
"""
    )
    binary = tmp_path / "wave66a_emu"
    subprocess.run(
        [compiler, "-std=c++20", "-O1", "-pthread", "-fno-strict-aliasing", "-ffp-contract=off",
         "-no-pie", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
         str(driver_cpp), "-o", str(binary)],
        check=True,
    )
    import os
    env = os.environ.copy()
    if not Path(f"/proc/{os.getpid()}/task").is_dir():
        env["LSAN_OPTIONS"] = env.get("LSAN_OPTIONS", "") + ":detect_leaks=0"
    res = subprocess.run([str(binary)], capture_output=True, text=True, check=True, env=env, timeout=180)
    assert "PASS: grouped MoE" in res.stdout
    assert "PASS: 4x BM16 dense B=64" in res.stdout


def test_real_model_wave66a_session_wiring():
    def make_driver(with_write=True):
        calls = []
        spans = {}

        def alloc(size):
            ptr = (len(spans) + 1) << 36
            spans[ptr] = size
            return ptr

        ns = dict(launch=lambda *args: calls.append(args))
        if with_write:
            ns["write"] = lambda ptr, data: None
        return SimpleNamespace(**ns), alloc, calls, spans

    def make_weights(model_name):
        c = real.MODELS[model_name]
        kv = c.kv * c.hd
        mat = lambda n, k: real.Matrix(128, 256, n, k)
        layer = dict(
            pre=16, post=16, qw=16 if c.qk_norm else None, kw=16 if c.qk_norm else None,
            q=mat(c.heads * c.hd, c.d), k=mat(kv, c.d), v=mat(kv, c.d), o=mat(c.d, c.heads * c.hd),
            gate=mat(c.f, c.d), up=mat(c.f, c.d), down=mat(c.d, c.f),
        )
        if c.experts:
            layer["router"] = 16
        return SimpleNamespace(shape=c, variant=2, q4=True, embed=16, norm=16,
                               layers=[layer], head=mat(c.vocab, c.d))

    for model_name in ("Qwen3-8B", "Llama-3-8B"):
        weights = make_weights(model_name)
        c = weights.shape
        for batch, hint in ((16, 32), (32, 6432), (64, 6432)):
            driver, alloc, calls, _ = make_driver()
            sess = real.Session(driver, alloc, weights, batch, 1024, capacity=2048)
            assert sess.q4_partial is not None
            assert sess.rope_cos is not None and sess.rope_sin is not None
            sess.forward(False)
            split = [(p[6], d[2], d[6]) for op, p, d, *_ in calls if op == "q4_g64_mfma_split"]
            assert split == [(sess.q4_partial, k, hint) for k in (c.d, c.f)]
            rope_call = next(c for c in calls if c[0] == "qk_norm_rope_kv_table_bf16")
            assert len(rope_call[1]) == 10 and len(rope_call[2]) == 7

    moe_w = make_weights("Qwen3-30B-A3B")
    assert real.moe_group_workspace_bytes(64 * 8, 128) == 5696
    for batch in (1, 4, 16, 64):
        driver, alloc, calls, spans = make_driver()
        # Wave 66 reserves eight-way MoE scratch independently of the chosen split.
        sess = real.Session(driver, alloc, moe_w, batch, 1024, capacity=2048, w71_binding=False)
        if batch in (1, 4):
            assert sess.q4_partial is None
        else:
            assert sess.q4_partial is not None
            assert spans[sess.q4_partial] == 4 * 8 * batch * moe_w.shape.d
        assert sess.moe_work_bytes == real.moe_group_workspace_bytes(batch * 1024 * 8, 128)
        assert spans[sess.moe_work] == sess.moe_work_bytes
        for prefill in (True, False):
            calls.clear()
            sess.forward(prefill)
            split = [(p[0], p[6], d[:3]) for op, p, d, *_ in calls if op == "q4_g64_mfma_split"]
            if not prefill and batch in (16, 64):
                assert split == [(sess.attn, sess.q4_partial, [batch, 2048, 4096])]
            else:
                assert not split
            [moe_call] = [c for c in calls if c[0].startswith("moe_bf16_")]
            if prefill or batch >= 16:
                assert moe_call[0] == "moe_bf16_grouped"
                assert len(moe_call[1]) == 14 and moe_call[1][13] == sess.moe_work
                assert moe_call[2][5:] == [2, sess.moe_work_bytes]
            else:
                assert moe_call[0] == "moe_bf16_decode"
                assert len(moe_call[1]) == 13 and moe_call[2][5:] == [1]

    driver, alloc, calls, _ = make_driver()
    sess = real.Session(driver, alloc, moe_w, 1, 15, capacity=2048)
    assert sess.moe_work_bytes == real.moe_group_workspace_bytes(15 * 8, 128)
    sess.forward(True)
    assert [op for op, *_ in calls if op.startswith("moe_bf16_")] == ["moe_bf16_grouped"]


def test_wave66a_analytic_reductions():
    # MoE B=64 Qwen3-30B-A3B (E=128, top=8, D=2048, F=768)
    routes = 64 * 8
    old_gu = ((768 + 7) // 8) * routes
    old_down = ((2048 + 7) // 8) * routes
    max_tiles = min(routes, 128 + 1 + routes // 16)
    new_gu = ((768 + 31) // 32) * max_tiles
    new_down = ((2048 + 31) // 32) * max_tiles
    assert old_gu == 49152 and old_down == 131072
    assert new_gu == 3864 and new_down == 10304
    assert (old_gu + old_down) / (new_gu + new_down) > 12.7

    # O/down need split-K to cover the MI300X, while wider projections can run unsplit.
    assert real.q4_decode_unsplit_blocks(16, 4096) == 256 < real.MI300X_CUS
    assert real.q4_decode_unsplit_blocks(64, 4096) == 256 < real.MI300X_CUS
    assert real.q4_decode_unsplit_blocks(64, 12288) == 384 >= real.MI300X_CUS
    assert real.q4_decode_unsplit_blocks(64, 16384) == 256
    assert real.q4_decode_unsplit_blocks(128, 4096) == 64
    # 64 K-stages (BM64 BK=64) -> 8 K-stages (BM16 BN=16 BK=512) / 16 (BM16 BN=32 BK=256).
    assert 4096 // 64 == 64 and 4096 // 512 == 8 and 4096 // 256 == 16
