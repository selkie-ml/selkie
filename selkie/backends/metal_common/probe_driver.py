"""Offline Metal calibration. Only timings, checksums and device metadata escape a run."""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter

from selkie.probe import join_delta
from selkie.target import (DeviceKey, ProbeMeasurement, TargetProfile,
                           cache_plateau_gbs, detect_cache_knee)


_MIB = 1 << 20
_FOOTPRINTS = (2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256)
_FANINS = (2, 4, 8, 16, 32, 64, 256, 1024)
_DOMAINS = (1, 16, 80)
_TILES = (("s8", 16, 256), ("s8", 32, 128), ("bf16", 32, 128))
_TILE_SG = {("s8", 16, 256): 4, ("s8", 32, 128): 4, ("bf16", 32, 128): 2}
_NAX_PEAK_TILES = (
    ("s8", 32, 64, 256, 64, 128),
    ("s8_i4", 32, 64, 256, 64, 128),
    ("bf16", 32, 32, 64, 512, 1024),
)
_BLOCKS = 7

_HEADER = r"""
#include <metal_stdlib>
#include <metal_atomic>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void word(device const uint *src [[buffer(0)]], device uint *dst [[buffer(1)]],
                 uint t [[thread_index_in_threadgroup]]) {
    if (!t) dst[0] = src[0] + 1u;
}

kernel void wide_word(device coherent(device) const uint *src [[buffer(0)]],
                      device coherent(device) uint *dst [[buffer(1)]],
                      device const uint4 *pool [[buffer(2)]],
                      constant uint &slice [[buffer(3)]],
                      uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]],
                      uint groups [[threadgroups_per_grid]]) {
    // 4-wave full-chip cross-die coherent activation handoff (320 TGs x 256 threads,
    // 8 KiB SRAM, 5 MiB coalesced uint4 read from a 160 MiB cold pool > 128 MiB SLC).
    // Final wave writes dst so a dependent dispatch exposes real multi-wave DRAM drain.
    threadgroup uint sram[2048];
    uint cores = groups / 4u;
    uint lane_g = g % cores;
    uint src_g = (lane_g + cores / 2u) % cores;
    uint v = src[256u * src_g + t];
    uint stride_u4 = groups * 256u;
    uint base = (slice & 31u) * (4u * stride_u4) + g * 256u + t;
    uint4 w0 = pool[base], w1 = pool[base + stride_u4],
          w2 = pool[base + 2u * stride_u4], w3 = pool[base + 3u * stride_u4];
    uint acc = w0.x ^ w0.y ^ w0.z ^ w0.w ^ w1.x ^ w1.y ^ w1.z ^ w1.w ^
               w2.x ^ w2.y ^ w2.z ^ w2.w ^ w3.x ^ w3.y ^ w3.z ^ w3.w;
    sram[t] = (v ^ 0x55555555u) ^ acc;
    sram[t + 1792u] = v & 0x55555555u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint hi = (sram[t] ^ 0x55555555u) & 0xaaaaaaaau;
    if (g >= 3u * cores) dst[256u * lane_g + t] = (hi | sram[t + 1792u]) + 1u;
    threadgroup_barrier(mem_flags::mem_device);
}

kernel void wide_word_alt(device coherent(device) const uint *src [[buffer(0)]],
                          device coherent(device) uint *dst [[buffer(1)]],
                          device const uint4 *pool [[buffer(2)]],
                          constant uint &slice [[buffer(3)]],
                          uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]],
                          uint groups [[threadgroups_per_grid]]) {
    // Distinct PSO for alternating multi-wave cross-die DRAM barrier measurement.
    threadgroup uint sram[2048];
    uint cores = groups / 4u;
    uint lane_g = g % cores;
    uint src_g = (lane_g + cores / 2u) % cores;
    uint v = src[256u * src_g + t];
    uint stride_u4 = groups * 256u;
    uint base = (slice & 31u) * (4u * stride_u4) + g * 256u + t;
    uint4 w0 = pool[base], w1 = pool[base + stride_u4],
          w2 = pool[base + 2u * stride_u4], w3 = pool[base + 3u * stride_u4];
    uint acc = w0.x ^ w0.y ^ w0.z ^ w0.w ^ w1.x ^ w1.y ^ w1.z ^ w1.w ^
               w2.x ^ w2.y ^ w2.z ^ w2.w ^ w3.x ^ w3.y ^ w3.z ^ w3.w;
    sram[t] = v & 0xaaaaaaaau;
    sram[t + 1792u] = (v ^ 0x55555555u) ^ acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lo = (sram[t + 1792u] ^ 0x55555555u) & 0x55555555u;
    if (g >= 3u * cores) dst[256u * lane_g + t] = (sram[t] | lo) + 1u;
    threadgroup_barrier(mem_flags::mem_device);
}

kernel void store4(device float4 *out [[buffer(1)]], constant uint4 &p [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    float k = float(1u + ((i + p.z) & 3u));
    out[i] = float4(k, 5.f - k, 1.f, 4.f);
}
kernel void copy4(device const float4 *src [[buffer(0)]], device float4 *out [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    out[i] = src[i];
}

kernel void alu(device const float2 *seed [[buffer(0)]], device float2 *out [[buffer(1)]],
                constant uint4 &p [[buffer(2)]],
                uint i [[thread_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    auto s = seed + 6*t;
    float2 a = s[0], b = s[1], c = s[2], d = s[3], scale = s[4], bias = s[5];
    #pragma clang loop unroll_count(8)
    for (uint r = 0; r < p.y; ++r) {
        a = fma(a, scale, bias);
        b = fma(b, scale, bias);
        c = fma(c, scale, bias);
        d = fma(d, scale, bias);
    }
    out[4*i] = a;
    out[4*i+1] = b;
    out[4*i+2] = c;
    out[4*i+3] = d;
}

kernel void burn_alu(device const float2 *seed [[buffer(0)]], device float2 *out [[buffer(1)]],
                     constant uint4 &p [[buffer(2)]],
                     uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    auto s = seed + 6 * t;
    float2 a = s[0], b = s[1], c = s[2], d = s[3], scale = s[4], bias = s[5];
    #pragma clang loop unroll_count(8)
    for (uint r = 0; r < p.y; ++r) {
        a = fma(a, scale, bias);
        b = fma(b, scale, bias);
        c = fma(c, scale, bias);
        d = fma(d, scale, bias);
    }
    float2 total = simd_sum((a + b) + (c + d));
    if ((t & 31u) == 0u) out[g * 4u + (t >> 5)] = total;
}
"""

_STREAM = r"""
kernel void NAME(device QUALIFIER const float4 *src [[buffer(0)]], device float *out [[buffer(1)]],
                 constant uint4 &p [[buffer(2)]],
                 uint i [[thread_position_in_grid]], uint stride [[threads_per_grid]]) {
    // Each pass rotates by a whole number of cache lines. Preserve coalescing,
    // including on the non-power-of-two footprints. p.y includes the warm pass.
    float4 sum = 0.f;
    uint shift = 0;
    #pragma clang loop unroll(disable)
    for (uint pass = 0; pass < p.y; ++pass) {
        for (uint j = i; j < p.x; j += stride) {
            uint index = j + shift;
            sum += src[index < p.x ? index : index - p.x];
        }
        shift += 1031u * 32u;
        if (shift >= p.x) shift -= p.x;
    }
    float total = simd_sum((sum.x + sum.y) + (sum.z + sum.w));
    if (!(i & 31u)) out[i / 32] = total;
}
"""


def _matrix(dtype: str, m: int, k: int, reload: bool) -> str:
    # The logical tile is wider than 8 KiB. Repeat K panels, never truncate
    # the work count. Each reload iteration addresses a different device panel.
    element, accum, panel = ("bfloat", "float", 32) if dtype == "bf16" else ("int8_t", "int32_t", 64)
    sg = _TILE_SG[(dtype, m, k)]
    threads = sg * 32
    assert k % panel == 0 and (m + 64) * panel * (2 if dtype == "bf16" else 1) <= 8192
    if reload:
        setup = "auto tile = src;"
        offset = "((r * Steps + step) & 127u) * Count"
    else:
        setup = f"""
        alignas(16) threadgroup {element} tile[Count];
        for (uint i = t; i < Count; i += {threads}) tile[i] = src[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
        offset = "0"
    return f"""
kernel void {dtype}_{m}x64x{k}_{'reload' if reload else 'resident'}(
        device {element} *src [[buffer(0)]], device float *dst [[buffer(1)]],
        constant uint4 &p [[buffer(2)]],
        uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {{
    constexpr int M = {m}, N = 64, K = {panel}, Steps = {k // panel}, Count = (M + N) * K;
    {setup}
    constexpr auto desc = matmul2d_descriptor(M,N,K,false,false,false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<{sg}>> op;
    using A = decltype(tensor(tile, dextents<int,2>{{K,M}}, array<int,2>{{1,K}}));
    using B = decltype(tensor(tile + M*K, dextents<int,2>{{N,K}}, array<int,2>{{1,N}}));
    auto acc = op.template get_destination_cooperative_tensor<A,B,{accum}>();
    #pragma unroll
    for (int i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0;
    #pragma clang loop unroll(disable)
    for (uint r = 0; r < p.y; ++r) {{
        #pragma unroll
        for (uint step = 0; step < Steps; ++step) {{
            auto base = tile + {offset};
            auto a = tensor(base, dextents<int,2>{{K,M}}, array<int,2>{{1,K}});
            auto b = tensor(base + M*K, dextents<int,2>{{N,K}}, array<int,2>{{1,N}});
            op.run(a,b,acc);
        }}
    }}
    #pragma unroll
    for (int i = 0; i < acc.get_capacity(); ++i) {{
        if (!acc.is_valid_element(i)) continue;
        auto coord = acc.get_multidimensional_index(i);
        dst[(g*M + coord[1])*N + coord[0]] = float(acc[i]);
    }}
}}
"""


def _peak_matrix(dtype: str, m: int, n: int, k: int) -> str:
    """Resident per-SIMD-group direct-device NT peak ceiling probe."""
    if dtype == "s8_i4":
        element, accum = "int8_t", "int32_t"
        b_decl = ("auto b = tensor<device int4b_format, dextents<int,2>, tensor_inline>("
                  "reinterpret_cast<device uchar*>(src + M * K), dextents<int,2>{K, N}, array<int,2>{1, K});")
    else:
        element, accum = ("bfloat", "float") if dtype == "bf16" else ("int8_t", "int32_t")
        b_decl = "auto b = tensor(src + M * K, dextents<int,2>{K, N}, array<int,2>{1, K});"
    return f"""
kernel void {dtype}_{m}x{n}x{k}_indep8(
        device {element} *src [[buffer(0)]], device float *dst [[buffer(1)]],
        constant uint4 &p [[buffer(2)]], device uint *chain [[buffer(3)]],
        uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {{
    uint token = (!g && !t) ? chain[0] : 0u;
    constexpr int M = {m}, N = {n}, K = {k};
    constexpr auto desc = matmul2d_descriptor(M, N, K, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = tensor(src, dextents<int,2>{{K, M}}, array<int,2>{{1, K}});
    {b_decl}
    auto acc = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), {accum}>();
    #pragma unroll
    for (int i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0;
    #pragma clang loop unroll(disable)
    for (uint r = 0; r < p.y; ++r) {{
        op.run(a, b, acc);
    }}
    uint base = (g * 8u + (t >> 5)) * uint(M * N);
    #pragma unroll
    for (int i = 0; i < acc.get_capacity(); ++i) {{
        if (!acc.is_valid_element(i)) continue;
        auto coord = acc.get_multidimensional_index(i);
        dst[base + uint(coord[1]) * uint(N) + uint(coord[0])] = float(acc[i]);
    }}
    if (!g && !t) chain[0] = token + 1u;
}}
"""


def _producer(arm: str, *, metal3=False) -> str:
    qualifier = "" if arm == "Q" else "coherent(device)"
    body = f"""
kernel void ltw{arm}(device {qualifier} float4 *rows [[buffer(0)]], device float4 *out [[buffer(1)]],
                     constant uint4 &p [[buffer(2)]], device coherent(device) atomic_uint *counter [[buffer(3)]],
                     uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {{
    rows[g*256 + t] = float4(float(p.w + 1 + g % p.x));
"""
    if arm in "AJ":
        # Metal 3.2 has device-scope fences but only relaxed atomic RMWs.
        fence = ("atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);"
                 if metal3 else "")
        order = "memory_order_relaxed" if metal3 else "memory_order_acq_rel, mem_flags::mem_device"
        body += f"""
    uint domain = g / p.x;
    threadgroup uint winner;
    threadgroup_barrier(mem_flags::mem_device);
    if (t == 0) {{
        {fence}
        uint rank = atomic_fetch_add_explicit(counter + 32*domain, 1u, {order});
        {fence}
        winner = (rank + 1 == p.x);
    }}
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!winner) return;
    // Consume the election even without a fold. Both election arms write
    // the same marker outside the payload, once per domain.
    if (t == 0) out[p.y*256 + domain] = float4(float(g + 1));
"""
    if arm == "J":
        body += """
    float4 sum = 0.f;
    for (uint f = 0; f < p.x; ++f) sum += rows[(domain*p.x + f)*256 + t];
    out[domain*256 + t] = sum;
"""
    return body + "}\n"


_REDUCE = r"""
// At one or two TGs per domain a scalar stripe would serialize four or
// two walks over the fan-in. Use the same vector layout as the winner.
template <typename T, uint Stripes>
inline void fold_stripe(device const T *rows, device T *out, uint fanin, uint g, uint t) {
    uint offset = (g / Stripes * fanin * Stripes + g % Stripes)*256 + t;
    T sum = T(0.f);
    for (uint f = 0; f < fanin; ++f) sum += rows[offset + f*Stripes*256];
    out[g*256 + t] = sum;
}
kernel void striped4(device const float4 *rows [[buffer(0)]], device float4 *out [[buffer(1)]],
                     constant uint4 &p [[buffer(2)]],
                     uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    fold_stripe<float4, 1>(rows, out, p.x, g, t);
}
kernel void striped2(device const float2 *rows [[buffer(0)]], device float2 *out [[buffer(1)]],
                     constant uint4 &p [[buffer(2)]],
                     uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    fold_stripe<float2, 2>(rows, out, p.x, g, t);
}
kernel void striped(device const float *rows [[buffer(0)]], device float *out [[buffer(1)]],
                    constant uint4 &p [[buffer(2)]],
                    uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]],
                    uint groups [[threadgroups_per_grid]]) {
    // Interleave columns over all G2 groups. Above four groups per domain,
    // split each column across lanes, with at most one SIMD group per column.
    // Round up so a non-power-of-two grid never leaves tail TGs idle.
    uint requested = min((groups - 1u) / (4u*p.y), 31u);
    uint lanes = requested ? 1u << (32u - clz(requested)) : 1u;
    uint width = 32u / lanes;
    uint rank = (t % 32u) / width;
    for (uint j = (g*8 + t/32)*width + t%width; j < p.y*1024; j += groups*8*width) {
        uint offset = (j/1024)*p.x*1024 + j%1024;
        float sum = 0.f;
        for (uint f = rank; f < p.x; f += lanes) sum += rows[offset + f*1024];
        for (uint mask = width; mask < 32; mask *= 2) sum += simd_shuffle_xor(sum, ushort(mask));
        if (!rank) out[j] = sum;
    }
}
"""


def _shaders() -> str:
    return "".join([
        _HEADER, _STREAM.replace("NAME", "stream").replace("QUALIFIER", ""),
        _STREAM.replace("NAME", "coherent_read").replace("QUALIFIER", "coherent(device)"),
        *(_matrix(*tile, reload) for tile in _TILES for reload in (False, True)),
        *(_peak_matrix(dtype, m, n, k) for dtype, m, n, k, _, _ in _NAX_PEAK_TILES),
        *(_producer(arm) for arm in "QXCAJ"), _REDUCE,
    ])


class _Trial(ct.Structure):
    _fields_ = [("name", ct.c_char_p), *((s, ct.c_uint32) for s in ("groups", "threads", "x", "y", "z")),
                *((s, ct.c_uint64) for s in ("gpu", "wall", "checksum"))]


# Own the command buffers from encoding through completion. There is no MLX
# Python array ABI dependency, retained allocation or per-trial Python callback.
_NATIVE = r"""
#include <mlx/primitives.h>
#include <mlx/allocator.h>
#include <mlx/backend/metal/device.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
namespace m = mlx::core;
using Buffer = id<MTLBuffer>;
using Clock = std::chrono::steady_clock;
struct Trial {
    const char *name;
    uint32_t groups, threads, x, y, z;
    uint64_t gpu, wall, checksum;
};
static void check(bool ok, NSString *why) {
    if (!ok) throw std::runtime_error(why.UTF8String ?: "Metal probe failure");
}

extern "C" int run(const char *source, Trial *cases, int count, const float *seed,
                   double *compile, uint64_t *limits, char *err, size_t capacity) {
  @autoreleasepool {
    @try {
      try {
        auto begin = Clock::now();
        auto stream = m::default_stream(m::Device::gpu);
        auto& enc = m::metal::get_command_encoder(stream);
        enc.synchronize();
        auto device = (__bridge id<MTLDevice>)m::metal::device(stream.device).mtl_device();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        NSString *ns_source = [NSString stringWithUTF8String:source];
        check(ns_source != nil, @"MSL source is not valid UTF-8");
        static std::mutex lang_mu;
        static std::unordered_map<uint64_t, uint32_t> lang_cache;
        const char *env_lang = std::getenv("SELKIE_METAL_LANG_VERSION");
        int env_mode = -1;
        if (env_lang && env_lang[0] && std::strcmp(env_lang, "auto") != 0) {
            if (std::strcmp(env_lang, "4.0") == 0) env_mode = 0;
            else if (std::strcmp(env_lang, "4.1") == 0) env_mode = 1;
            else throw std::invalid_argument("SELKIE_METAL_LANG_VERSION must be 'auto', '4.0', or '4.1'");
        }
        auto try_compile = [&](uint32_t minor, std::string &err_out) -> id<MTLLibrary> {
            MTLCompileOptions *options = [MTLCompileOptions new];
            options.languageVersion = static_cast<MTLLanguageVersion>((4u << 16) + minor);
            options.mathMode = MTLMathModeSafe;
            NSError *lib_error = nil;
            @try {
                auto out = [device newLibraryWithSource:ns_source options:options error:&lib_error];
                if (!out) {
                    const char *msg = lib_error && lib_error.description ? lib_error.description.UTF8String : nullptr;
                    err_out = msg && msg[0] ? msg : "unknown error";
                }
                return out;
            } @catch (NSException *exc) {
                const char *msg = exc.description ? exc.description.UTF8String : nullptr;
                err_out = msg && msg[0] ? msg : "Objective-C exception";
                return nil;
            }
        };
        auto label = [](uint32_t minor) { return minor == 0u ? "MSL 4.0" : "MSL 4.1"; };
        NSError *error = nil;
        id<MTLLibrary> lib = nil;
        if (env_mode == 0 || env_mode == 1) {
            std::string compile_err;
            lib = try_compile(static_cast<uint32_t>(env_mode), compile_err);
            if (!lib) throw std::runtime_error(std::string(label(static_cast<uint32_t>(env_mode))) + " compilation failed: " + compile_err);
        } else {
            uint32_t primary;
            {
                std::lock_guard<std::mutex> lock(lang_mu);
                auto it = lang_cache.find(device.registryID);
                primary = it != lang_cache.end() ? it->second : ([device supportsFamily:(MTLGPUFamily)1010] ? 1u : 0u);
            }
            const uint32_t fallback = primary == 1u ? 0u : 1u;
            std::string primary_err;
            lib = try_compile(primary, primary_err);
            if (lib) {
                std::lock_guard<std::mutex> lock(lang_mu);
                lang_cache[device.registryID] = primary;
            } else {
                std::string fallback_err;
                lib = try_compile(fallback, fallback_err);
                if (lib) {
                    std::lock_guard<std::mutex> lock(lang_mu);
                    lang_cache[device.registryID] = fallback;
                } else {
                    throw std::runtime_error(std::string(label(primary)) + " compilation failed: " + primary_err +
                                             " (fallback " + label(fallback) + " failed: " + fallback_err + ")");
                }
            }
        }
        NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipes = [NSMutableDictionary new];
        for (NSString *name in lib.functionNames) {
            auto ps = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
            check(ps != nil, error.description);
            check(ps.threadExecutionWidth == 32, @"unexpected SIMD width");
            pipes[name] = ps;
        }
        limits[0] = device.maxThreadsPerThreadgroup.width;
        limits[1] = device.maxThreadgroupMemoryLength;
        *compile = std::chrono::duration<double>(Clock::now()-begin).count();

        auto alloc = [&](size_t n) {
            auto b = [device newBufferWithLength:n options:MTLResourceStorageModeShared];
            check(b && b.contents, @"buffer allocation");
            return b;
        };
        constexpr size_t window = 256ull << 20;
        // 4 disjoint 256 MiB windows (1 GiB each) prevent read/write/copy trials
        // from reusing hot 128 MiB SLC lines across consecutive DRAM blocks.
        auto src = alloc(4*window), rows = alloc(4*window), sink = alloc(32ull << 20);
        auto counters = alloc(80*128), i8 = alloc(1<<20), bf = alloc(1<<20);
        auto i4 = alloc(32768);
        auto seeds = alloc(128*12*sizeof(float));
        auto burn_out = alloc(1<<20);
        memcpy(seeds.contents, seed, seeds.length);
        memset(i8.contents, 1, i8.length);
        memset(i4.contents, 1, 8192);
        memset((char*)i4.contents + 8192, 0x11, 8192);
        std::fill_n((uint16_t*)bf.contents, bf.length/2, uint16_t(0x3f80));

        // Separate resources are essential for MLX's buffer-level dependency tracker.
        std::vector<m::array> words;
        constexpr int cores = 80;
        constexpr int stride = 256;
        for (int i=0; i<161; ++i) {
            words.emplace_back(m::Shape{cores*stride}, m::uint32, nullptr, std::vector<m::array>{});
            words.back().set_data(m::allocator::malloc(cores*stride*sizeof(uint32_t)));
        }
        // 160 MiB cold zero pool (32 slices x 5 MiB = 4 * 4*cores*256 uint4) for 4-wave DRAM dispatch calibration.
        constexpr size_t pool_u32 = 32ull * 4ull * 4ull * cores * stride * 4ull;
        m::array slc_pool(m::Shape{int(pool_u32)}, m::uint32, nullptr, std::vector<m::array>{});
        slc_pool.set_data(m::allocator::malloc(pool_u32 * sizeof(uint32_t)));
        memset(slc_pool.data<void>(), 0, pool_u32 * sizeof(uint32_t));
        std::vector<m::array> slices;
        for (uint32_t s=0; s<32; ++s) {
            slices.emplace_back(m::Shape{1}, m::uint32, nullptr, std::vector<m::array>{});
            slices.back().set_data(m::allocator::malloc(sizeof(uint32_t)));
            *(uint32_t*)slices.back().data<void>() = s;
        }
        auto word = [&](int i) { return (__bridge Buffer)const_cast<void*>(words.at(i).buffer().ptr()); };
        auto values = [&](int i) { return (uint32_t*)word(i).contents; };
        // Keep the low seven bits free for chain length, distinguishing
        // both the originating buffer and the originating threadgroup.
        auto initial = [](int i, int g) { return 128u*(1 + i*cores + g); };

        auto run_burn = [&](uint32_t iters) {
            auto bcb = [queue commandBuffer];
            check(bcb != nil, @"no burn command buffer");
            auto be = [bcb computeCommandEncoder];
            check(be != nil, @"burn encoder allocation");
            auto bps = pipes[@"burn_alu"];
            check(bps != nil, @"missing burn_alu pipeline");
            uint32_t bp[4] = {0, iters, 0, 0};
            [be setComputePipelineState:bps];
            [be setBuffer:seeds offset:0 atIndex:0];
            [be setBuffer:burn_out offset:0 atIndex:1];
            [be setBytes:bp length:sizeof(bp) atIndex:2];
            [be dispatchThreadgroups:MTLSizeMake(32u * cores, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [be endEncoding];
            [bcb commit];
            // Wait for burn completion so it never overlaps timed CBs on disjoint buffers.
            [bcb waitUntilCompleted];
            check(bcb.status == MTLCommandBufferStatusCompleted, bcb.error.description);
        };

        uint32_t dram_slot = 0;
        bool slc_warmed = false;
        bool compute_warmed = false;
        bool wide_warmed = false;
        for (int index=0; index<count; ++index) @autoreleasepool {
            auto& q = cases[index];
            std::string name(q.name);
            bool raw = name=="raw_wide";
            bool wide = raw || name=="independent_wide";
            bool managed = wide || name=="independent" || name=="singleton" || name=="group";
            bool enc_chain = name=="one" || name=="switch";
            bool tiny = managed || enc_chain;
            uint32_t width = wide ? q.x : 1u;
            uint32_t lanes = wide ? stride : 1u;
            bool join = name.substr(0,3)=="ltw";
            bool two = name=="ltwQ" || name=="ltwX";
            bool read = name=="stream" || name=="coherent_read";
            bool store = name=="store4" || name=="copy4";
            bool init = name=="init";
            bool peak_indep = name.size() > 7 && name.compare(name.size() - 7, 7, "_indep8") == 0;
            if (peak_indep) {
                int end = index + 1;
                while (end < count && std::string(cases[end].name) == name) ++end;
                auto data = name.rfind("s8_i4_", 0) == 0 ? i4 : name[0] == 's' ? i8 : bf;
                auto ps = pipes[@(q.name)];
                check(ps && q.threads <= ps.maxTotalThreadsPerThreadgroup, @(q.name));
                size_t elems_per_slice = size_t(q.groups) * size_t(q.x) * 64ull;
                // 256-byte aligned slice stride inside one tracked MTLBuffer so every
                // burst dispatch writes its own output slice while sharing buffer hazards.
                size_t slice_bytes = ((elems_per_slice * sizeof(float) + 255ull) / 256ull) * 256ull;
                size_t burst_count = size_t(end - index);
                auto peak_sink = alloc(burst_count * slice_bytes);
                memset(peak_sink.contents, 0, peak_sink.length);
                // Lock boost clocks, then pipeline all warmup+measured CBs back-to-back.
                // Sharing burn_out (read+written by thread 0) enforces a true RAW GPU
                // dependency across consecutive CBs while each dispatch writes its own slice.
                run_burn(16384u);
                memset(burn_out.contents, 0, sizeof(uint32_t));
                auto burst_start = Clock::now();
                NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:burst_count];
                for (int k = index; k < end; ++k) {
                    check(cases[k].groups == q.groups && cases[k].x == q.x && cases[k].z == q.z,
                          @"inconsistent peak burst geometry");
                    auto bcb = [queue commandBuffer];
                    check(bcb != nil, @"no burst command buffer");
                    auto be = [bcb computeCommandEncoder];
                    check(be != nil, @"burst encoder allocation");
                    uint32_t bp[4] = {cases[k].x, cases[k].y, cases[k].z, 0};
                    [be setComputePipelineState:ps];
                    [be setBuffer:data offset:0 atIndex:0];
                    [be setBuffer:peak_sink offset:size_t(k - index) * slice_bytes atIndex:1];
                    [be setBytes:bp length:sizeof(bp) atIndex:2];
                    [be setBuffer:burn_out offset:0 atIndex:3];
                    [be dispatchThreadgroups:MTLSizeMake(cases[k].groups, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(cases[k].threads, 1, 1)];
                    [be endEncoding];
                    [bcb commit];
                    [cbs addObject:bcb];
                }
                [[cbs lastObject] waitUntilCompleted];
                check(((uint32_t*)burn_out.contents)[0] == uint32_t(burst_count), @"burst chain count");
                uint64_t burst_wall = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    Clock::now() - burst_start).count();
                uint64_t total_gpu = 0;
                double prev_end = 0.0;
                for (int k = index; k < end; ++k) {
                    id<MTLCommandBuffer> bcb = cbs[k - index];
                    check(bcb.status == MTLCommandBufferStatusCompleted, bcb.error.description);
                    check(bcb.GPUStartTime > 0 && bcb.GPUEndTime > bcb.GPUStartTime, @"invalid GPU clock");
                    if (k > index && bcb.GPUStartTime + 2e-6 < prev_end) {
                        check(false, [NSString stringWithFormat:@"burst GPU overlap %.3f us (k=%d)",
                                      (prev_end - bcb.GPUStartTime) * 1e6, k - index]);
                    }
                    prev_end = bcb.GPUEndTime;
                    cases[k].gpu = llround((bcb.GPUEndTime - bcb.GPUStartTime) * 1e9);
                    total_gpu += cases[k].gpu;
                }
                uint64_t residual = burst_wall > total_gpu ? (burst_wall - total_gpu) : 0;
                uint64_t extra_per = residual / uint64_t(burst_count);
                uint64_t rem = residual % uint64_t(burst_count);
                for (int k = index; k < end; ++k) {
                    cases[k].wall = cases[k].gpu + extra_per + (uint64_t(k - index) < rem ? 1u : 0u);
                    auto out = (const float*)((const char*)peak_sink.contents + size_t(k - index) * slice_bytes);
                    float expected = float(cases[k].y * cases[k].z);
                    uint64_t sum = 0;
                    for (size_t i = 0; i < elems_per_slice; ++i) {
                        check(std::abs(out[i] - expected) < 1e-4f, @"matrix checksum");
                        sum += uint64_t(out[i]);
                    }
                    cases[k].checksum = sum;
                }
                index = end - 1;
                continue;
            }
            bool compute_peak = !init && !tiny && !join && !read && !store;
            bool dram_trial = (read && q.y == 1u) || store;
            uint32_t slot = init ? (q.z & 3u)
                                 : (dram_trial ? ((dram_slot++) & 3u) : (q.z & 1u));
            size_t offset = size_t(slot)*window;
            // A dropped copy must not be masked by a matching earlier store.
            uint32_t params[] = {q.x, q.y, (name=="copy4" ? slot : q.z) + (name=="store4" ? 2u : 0u), 0};
            if (tiny) {
                check(q.groups<=80 && (!wide || width==cores), @"invalid chain dimensions");
                for (int i=0; i<q.groups; ++i) {
                    auto in = values(i), out = values(81+i);
                    for (uint32_t g=0; g<width; ++g) {
                        uint32_t v = initial(i, g);
                        for (uint32_t l=0; l<lanes; ++l) {
                            in[stride*g + l] = v;
                            out[stride*g + l] = 0;
                        }
                    }
                }
            }
            if (join) {
                // Salt every trial, including warmups. Keep integer sums exact
                // in FP32 and remove the salt from reported checksums below.
                params[3] = uint32_t(index + 1);
                check(uint64_t(q.x)*(params[3] + q.x) <= (1u<<24), @"join sum exceeds FP32 precision");
                memset(rows.contents, 0, size_t(q.groups)*4096);
                memset(counters.contents, 0, counters.length);
                memset(sink.contents, 0, q.y*(4096+16));
            }
            // Lock AGX boost clocks once before SLC, ALU/matrix, and wide-dispatch sections
            // (after long CPU verifications in DRAM) without overlapping timed CBs.
            if (read && q.y > 1u && !slc_warmed) {
                run_burn(16384u);
                slc_warmed = true;
            } else if (compute_peak && !compute_warmed) {
                run_burn(32768u);
                compute_warmed = true;
            } else if (wide && !wide_warmed) {
                run_burn(16384u);
                wide_warmed = true;
            }
            auto start = Clock::now();
            id<MTLCommandBuffer> cb;
            if (managed) {
                cb = (__bridge id<MTLCommandBuffer>)enc.get_command_buffer();
                auto p0 = pipes[wide ? @"wide_word" : @"word"];
                auto p1 = pipes[wide ? @"wide_word_alt" : @"word"];
                auto dispatch = [&](int i) {
                    auto pipeline = (wide && (i & 1)) ? p1 : p0;
                    enc.set_compute_pipeline_state((__bridge MTL::ComputePipelineState*)pipeline);
                    enc.set_input_array(words[raw && i ? 80+i : i], 0);
                    enc.set_output_array(words[81+i], 1);
                    if (wide) {
                        enc.set_input_array(slc_pool, 2);
                        enc.set_input_array(slices[i & 31], 3);
                    }
                    enc.dispatch_threadgroups(MTL::Size(wide ? 4u*width : width,1,1), MTL::Size(wide ? stride : 32,1,1));
                };
                if (raw) {
                    for (int i=0; i<q.groups; ++i) dispatch(i);
                } else {
                    int step = name=="singleton" ? 1 : q.groups;
                    for (int i=0; i<q.groups; i+=step) {
                        auto scope = enc.start_concurrent();
                        for (int j=i; j<i+step; ++j) dispatch(j);
                    }
                }
                enc.synchronize();
            } else {
                cb = [queue commandBuffer];
                check(cb != nil, @"no isolated command buffer");
                auto open = [&]() {
                    auto e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    check(e != nil, @"encoder allocation");
                    return e;
                };
                auto e = open();
                auto dispatch = [&](NSString *kernel, Buffer a, Buffer b, uint32_t groups,
                                    size_t inOffset=0, size_t outOffset=0) {
                    auto ps = pipes[kernel];
                    check(ps && q.threads<=ps.maxTotalThreadsPerThreadgroup, kernel);
                    [e setComputePipelineState:ps];
                    [e setBuffer:a offset:inOffset atIndex:0];
                    [e setBuffer:b offset:outOffset atIndex:1];
                    if (!tiny) [e setBytes:params length:sizeof(params) atIndex:2];
                    if (join) [e setBuffer:counters offset:0 atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(groups,1,1)
                        threadsPerThreadgroup:MTLSizeMake(q.threads,1,1)];
                };
                if (enc_chain) {
                    for (int i=0; i<q.groups; ++i) {
                        if (i && name=="switch") {
                            [e endEncoding];
                            e = open();
                        }
                        dispatch(@"word", word(i), word(81+i), 1);
                    }
                } else if (init) {
                    dispatch(@"store4", rows, src, q.groups, 0, offset);
                } else if (store) {
                    dispatch(@(q.name), src, rows, q.groups, offset, offset);
                } else if (read) {
                    dispatch(@(q.name), src, sink, q.groups, offset);
                } else if (join) {
                    dispatch(@(q.name), rows, sink, q.groups);
                    if (two) {
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        NSString *fold = q.z==q.y ? @"striped4" : q.z==2*q.y ? @"striped2" : @"striped";
                        dispatch(fold, rows, sink, q.z);
                    }
                } else {
                    auto data = name=="alu" ? seeds : name.rfind("s8_i4_", 0)==0 ? i4 : name[0]=='s' ? i8 : bf;
                    dispatch(@(q.name), data, sink, q.groups);
                }
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            q.wall = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
            check(cb.status==MTLCommandBufferStatusCompleted, cb.error.description);
            check(cb.GPUStartTime>0 && cb.GPUEndTime>cb.GPUStartTime, @"invalid GPU clock");
            q.gpu = llround((cb.GPUEndTime-cb.GPUStartTime)*1e9);
            if (init) continue;

            // All verification is after the isolated CB has completed.
            auto out = (float*)sink.contents;
            uint64_t sum = 0;
            if (tiny) {
                for (int i=0; i<q.groups; ++i) {
                    auto result = values(81+i);
                    uint32_t hops = raw ? i+1 : 1;
                    for (uint32_t g=0; g<width; ++g) {
                        uint32_t origin = (g + hops*(width/2)) % width;
                        uint32_t expect = initial(raw ? 0 : i, origin) + hops;
                        check(result[stride*g]==expect && result[stride*g + lanes - 1]==expect, @"word chain checksum");
                        sum += result[stride*g];
                    }
                }
            } else if (read) {
                for (int i=0; i<q.groups*q.threads/32; ++i) {
                    check(std::isfinite(out[i]) && out[i]>=0, @"read checksum");
                    sum += uint64_t(out[i]);
                }
                check(sum==uint64_t(q.x)*q.y*10, @"incomplete stream");
            } else if (store) {
                auto data = (float*)((char*)rows.contents + offset);
                for (size_t j=0; j<window/16; ++j) {
                    float k = 1+((j+params[2])&3);
                    if (data[4*j]!=k || data[4*j+1]!=5-k || data[4*j+2]!=1 || data[4*j+3]!=4)
                        throw std::runtime_error("write/copy checksum");
                    sum += uint64_t(data[4*j]+data[4*j+1]+data[4*j+2]+data[4*j+3]);
                }
            } else if (join) {
                for (int d=0; d<q.y; ++d) {
                    if (name=="ltwA" || name=="ltwJ") {
                        check(((uint32_t*)counters.contents)[32*d]==q.x, @"election count");
                        auto winner = out[q.y*1024 + d*4];
                        check(winner>d*q.x && winner<=(d+1)*q.x, @"missing election winner");
                    }
                    if (two || name=="ltwJ") {
                        for (int j=0; j<1024; ++j) {
                            float v = out[d*1024+j];
                            check(v==q.x*(q.x+1)/2 + q.x*params[3], @"winner fold checksum");
                            sum += uint64_t(v) - q.x*params[3];
                        }
                    } else {
                        for (int f=0; f<q.x; ++f) {
                            float v = ((float*)rows.contents)[(d*q.x+f)*1024 + (f%1024)];
                            check(v==f+1+params[3], @"producer checksum");
                            sum += uint64_t(v) - params[3];
                        }
                    }
                }
            } else if (name=="alu") {
                float expected[128*8];
                for (int i=0; i<128*8; ++i) {
                    auto s = seed + (i/8)*12;
                    float v = s[i%8];
                    for (int j=0; j<q.y; ++j) v = std::fma(v,s[8+i%2],s[10+i%2]);
                    expected[i] = v;
                }
                for (int i=0; i<q.groups*q.threads*8; ++i) {
                    if (!(std::abs(out[i]-expected[i%1024])<1e-4f))
                        throw std::runtime_error("FMA checksum");
                    sum += uint64_t(out[i]*1024);
                }
            } else {
                for (int i=0; i<q.groups*q.x*64; ++i) {
                    check(std::abs(out[i]-float(q.y*q.z))<1e-4f, @"matrix checksum");
                    sum += uint64_t(out[i]);
                }
            }
            q.checksum = sum;
        }
        return 0;
      } catch (const std::exception& ex) {
        snprintf(err,capacity,"%s",ex.what());
      }
    } @catch (NSException *ex) {
        snprintf(err,capacity,"%s",ex.description.UTF8String);
    }
    return -1;
  }
}
"""


@lru_cache(maxsize=1)
def _helper(root: Path):
    inc, lib = root / "include", root / "lib"
    with tempfile.TemporaryDirectory(prefix="selkie_metal_") as tmp:
        os.chmod(tmp, 0o700)
        source = Path(tmp, "probe.mm")
        selectors = Path(tmp, "selectors.cpp")
        dylib = Path(tmp, "probe.dylib")
        source.write_text(_NATIVE)
        # Keep metal-cpp's C declarations out of the Metal.h translation unit.
        selectors.write_text("#define NS_PRIVATE_IMPLEMENTATION\n#define MTL_PRIVATE_IMPLEMENTATION\n"
                             "#include <Metal/Metal.hpp>\n")
        cmd = ["xcrun", "clang++", "-std=c++17", "-O3", "-DNDEBUG", "-dynamiclib",
               "-DMETALCPP_SYMBOL_VISIBILITY_HIDDEN", "-fobjc-arc", "-fobjc-arc-exceptions",
               "-fblocks", "-mmacosx-version-min=26.0", f"-I{inc}", f"-I{inc/'metal_cpp'}",
               str(source), str(selectors), f"-L{lib}", f"-Wl,-rpath,{lib}", "-lmlx",
               "-framework", "Metal", "-framework", "Foundation", "-o", str(dylib)]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120,
                                env=dict(os.environ, TMPDIR=tmp, CLANG_MODULE_CACHE_PATH=tmp))
        if result.returncode:
            raise RuntimeError(result.stderr[-8000:])
        run = ct.CDLL(str(dylib)).run
        run.restype = ct.c_int
        run.argtypes = [ct.c_char_p, ct.POINTER(_Trial), ct.c_int, ct.POINTER(ct.c_float),
                        ct.POINTER(ct.c_double), ct.POINTER(ct.c_uint64), ct.c_char_p, ct.c_size_t]
        return run


def _plan(cores, *, include_nax_peak: bool = False):
    """One entry per sample. Reverse paired order in alternating blocks."""
    size = 256 * _MIB
    jobs = [_Trial(b"init", size // 4096, 256, 0, 0, i) for i in range(4)]
    recipes = []

    def series(kind, shape, variants):
        indices = [[] for _ in variants]
        for block in range(-2, _BLOCKS):
            for i in (reversed(range(len(variants))) if block % 2 else range(len(variants))):
                variant, kernel, grid, threads, x, passes, z, reads, writes, ops, launches = variants[i]
                if block >= 0:
                    indices[i].append(len(jobs))
                jobs.append(_Trial(kernel.encode(), grid, threads, x, passes,
                                   block % 2 if z is None else z))
        for (variant, _, _, _, _, passes, _, reads, writes, ops, launches), idx in zip(variants, indices):
            if kind == "ltw":
                passes = 1  # Shader parameter y carries domain count here.
            recipes.append(((kind, shape, variant, _BLOCKS, launches, passes, reads, writes, ops), idx))

    series("dram", (size,), [
        ("read", "stream", 4*cores, 256, size//16, 1, None, size, 0, 0, 1),
        ("write", "store4", size//4096, 256, size//16, 1, None, 0, size, 0, 1),
        ("copy", "copy4", size//4096, 256, size//16, 1, None, size, size, 0, 1),
    ])
    for mb in _FOOTPRINTS:
        footprint = mb * _MIB
        low = max(4, math.ceil(128/mb))
        series("slc", (footprint,), [
            (label, "stream", 4*cores, 256, footprint//16, p+1, None, footprint*(p+1), 0, 0, 1)
            for label, p in (("short", low), ("long", 2*low))
        ])
    for mb in (1, 2, 4):
        footprint = mb*_MIB
        series("coherent", (footprint,), [
            (label, "coherent_read", 1, 256, footprint//16, p+1, None, footprint*(p+1), 0, 0, 1)
            for label, p in (("short", 4), ("long", 8))
        ])
    groups = 32 * cores
    series("alu", (128, 4, 2), [
        (label, "alu", groups, 128, 0, p, 0, groups*128*48, groups*128*32,
         groups*128*4*2*2*p, 1) for label, p in (("short", 512), ("long", 1024))
    ])
    groups = 4 * cores
    for dtype, m, k in _TILES:
        tile = f"{dtype}_{m}x64x{k}"
        panel_bytes = (m + 64)*64
        tile_threads = _TILE_SG[(dtype, m, k)] * 32 if include_nax_peak else 256
        for mode in ("resident", "reload"):
            series("matrix", (m, 64, k, 8 if dtype == "s8" else 16), [
                (mode, tile+"_"+mode, groups, tile_threads, m, p, k,
                 groups * (panel_bytes if mode == "resident" else (m+64)*k*p*(2 if dtype=="bf16" else 1)),
                 groups*m*64*4, groups*2*m*64*k*p, 1) for p in (128, 256)
            ])
    if include_nax_peak:
        peak_groups = 2 * cores
        for dtype, m, n, k, p_short, p_long in _NAX_PEAK_TILES:
            tag = f"{dtype}_{m}x{n}x{k}_indep8"
            bits = 4 if dtype == "s8_i4" else (8 if dtype == "s8" else 16)
            read_tile = (m * k + (n * k) // 2) if dtype == "s8_i4" else (m + n) * k * (bits // 8)
            out_rows_64 = (8 * m * n) // 64
            series("matrix", (m, n, k, bits), [
                ("peak_indep8", tag, peak_groups, 256, out_rows_64, p, k,
                 peak_groups * 8 * read_tile,
                 peak_groups * 8 * m * n * 4,
                 peak_groups * 8 * 2 * m * n * k * p, 1) for p in (p_short, p_long)
            ])
    for kind, variants, counts in (("dispatch", ("independent",), (16, 64)),
                                   ("scope", ("group", "singleton"), (80,)),
                                   ("encoder", ("one", "switch"), (64,))):
        series(kind, (32,), [(v, v, n, 32, 0, 1, 0, n*4, n*4, 0, n)
                             for v in variants for n in counts])
    series("dispatch", (cores * 256, 256), [
        (v, v, n, 256, cores, 1, 0, n*cores*256*4, n*cores*256*4, 0, n)
        for v in ("independent_wide", "raw_wide") for n in (16, 64)
    ])
    for f in _FANINS:
        for d in _DOMAINS:
            g2 = min(4*cores, math.ceil(f/16)*d)
            if g2 % d:
                raise ValueError("unsupported reduction grid")
            series("ltw", (f, d, 4096), [
                (arm, "ltw"+arm, f*d, 256, f, d, g2, 4096*f*d if arm in "QXJ" else 0,
                 4096*d*(f + int(arm in "QXJ")) + 16*d*int(arm in "AJ"), 0, 2 if arm in "QX" else 1)
                for arm in "QXCAJ"
            ])
    return (_Trial*len(jobs))(*jobs), recipes


def _measurements(jobs, recipes):
    for fields, idx in recipes:
        checksums = {jobs[i].checksum for i in idx}
        if len(checksums) != 1 or not all(checksums):
            raise RuntimeError(f"inconsistent checksum for {fields[:3]}")
        yield ProbeMeasurement(*fields, tuple(jobs[i].gpu for i in idx), tuple(jobs[i].wall for i in idx),
                               checksums.pop(), True, False)


def _differences(short, long):
    return tuple(b-a for a, b in zip(short.gpu_ns, long.gpu_ns, strict=True))


def _rate(short, long):
    work = ((long.ops - short.ops)/1000 if long.ops else long.read_bytes - short.read_bytes)
    times = sorted(_differences(short, long))
    if work <= 0 or median(times) <= 0:
        raise RuntimeError(f"unresolved throughput slope for {short.kind} {short.shape}")
    # Exact 87.5% trimmed order-statistic median CI on 7 blocks (resilient to
    # a single OS jitter spike while still requiring separated bands).
    lo_t, hi_t = (times[1], times[-2]) if len(times) >= 5 else (times[0], times[-1])
    return work/median(times), (work/hi_t, work/lo_t if lo_t > 0 else math.inf)


def _profile(key, limits, ram, rows):
    def select(kind, shape=None, variant=None):
        return [r for r in rows if r.kind == kind and (shape is None or r.shape == shape)
                and (variant is None or r.variant == variant)]

    sweep, intervals = [], []
    for mb in _FOOTPRINTS:
        rate, interval = _rate(*select("slc", (mb*_MIB,)))
        sweep.append((mb*_MIB, rate))
        intervals.append(interval)
    finite = [(pt, band) for pt, band in zip(sweep, intervals, strict=True) if math.isfinite(band[1])]
    knee = (detect_cache_knee([pt for pt, _ in finite], [b for _, b in finite])
            if len(finite) >= 3 else None)
    matrix = []
    for dtype, m, k in _TILES:
        shape = (m, 64, k, 8 if dtype == "s8" else 16)
        tag = f"{dtype}_{m}x64x{k}"
        matrix.append((tag, _rate(*select("matrix", shape, "resident"))[0]))
        matrix.append((tag+"_reload", _rate(*select("matrix", shape, "reload"))[0]))
    for dtype, m, n, k, _, _ in _NAX_PEAK_TILES:
        bits = 4 if dtype == "s8_i4" else (8 if dtype == "s8" else 16)
        shape = (m, n, k, bits)
        peak_rows = select("matrix", shape, "peak_indep8")
        if peak_rows:
            matrix.append((f"{dtype}_{m}x{n}x{k}_indep8", _rate(*peak_rows)[0]))

    def dispatch_pair(variant, shape=None):
        pair = sorted(select("dispatch", shape, variant), key=lambda r: r.dispatches)
        if len(pair) != 2 or pair[1].dispatches <= pair[0].dispatches or any(
                r.blocks != _BLOCKS or r.read_bytes <= 0 or r.write_bytes <= 0 for r in pair):
            raise ValueError(f"missing or invalid {variant} dispatch pair for {shape}")
        if shape is not None and any(
                r.read_bytes != r.write_bytes
                or r.read_bytes != 4*r.dispatches*math.prod(r.shape[:-1]) for r in pair):
            raise ValueError(f"invalid {variant} byte count for {shape}")
        return _differences(*pair), (pair[1].dispatches - pair[0].dispatches)*1000, pair

    # Subtract matching full-chip work within each block using the same clock
    # and execution path. The single-TG independent slope measures issue only.
    indep_diffs, indep_slope, _ = dispatch_pair("independent", (32,))
    issue = median(indep_diffs)/indep_slope
    raw, raw_slope, raw_pair = dispatch_pair("raw_wide")
    independent, wide_slope, ind_pair = dispatch_pair("independent_wide")
    if (raw_slope != wide_slope
            or [(r.shape, r.dispatches, r.read_bytes, r.write_bytes) for r in raw_pair]
            != [(r.shape, r.dispatches, r.read_bytes, r.write_bytes) for r in ind_pair]):
        raise ValueError("mismatched raw_wide and independent_wide dispatch pairs")
    drain = median(a-b for a, b in zip(raw, independent, strict=True))/raw_slope
    scope = median(_differences(*select("scope")))/(79*1000)
    switch = median(_differences(*select("encoder")))/(63*1000)
    joins = []
    for f in _FANINS:
        for d in _DOMAINS:
            g2 = min(4*key.cores, math.ceil(f/16)*d)
            arms = select("ltw", (f, d, 4096))
            blocks = [join_delta("striped", f, d, 4096, g2,
                                 *(r.gpu_ns[b]/1000 for r in arms), issue+drain)
                      for b in range(_BLOCKS)]
            # Select the complete block at the median J-Q. Separate medians
            # of each term would generally break the signed additive identity.
            joins.append(sorted(blocks, key=lambda j: j.delta_us)[len(blocks)//2])
    read, write, copy = ((r.read_bytes + r.write_bytes)/median(r.gpu_ns) for r in select("dram"))
    # 128 is a conservative scheduling budget. Metal does not publish a
    # register ceiling or occupancy counters here. Empty tiers select one TG/core.
    return TargetProfile(
        key, 32, limits[0], limits[1], 128, 31, ram, False, read, write, copy, knee,
        cache_plateau_gbs(sweep, knee), tuple(sweep), _rate(*select("alu"))[0], tuple(matrix),
        median(_rate(*select("coherent", (mb*_MIB,)))[0] for mb in (1, 2, 4)),
        issue, drain, max(0., scope), switch if switch > 0 else None,
        0., 0., (), tuple(joins),
    )


def _query(*cmd):
    return subprocess.check_output(cmd, text=True, timeout=10).strip()


def available():
    import mlx.core as mx
    return mx.metal.is_available()


class MetalProbeDriver:
    """Live Apple M5 Ultra only. No synthetic fallback for missing hardware."""

    compile_s = 0.
    probe_elapsed_s = 0.

    def device_key(self) -> DeviceKey:
        if sys.platform != "darwin":
            raise RuntimeError("Metal calibration requires macOS and Apple M5 Ultra")
        import mlx.core as mx

        info = mx.device_info()
        if info.get("device_name") != "Apple M5 Ultra":
            raise RuntimeError(f"unsupported Metal probe device: {info.get('device_name')}")
        registry = _query("/usr/sbin/ioreg", "-r", "-c", "AGXAccelerator", "-l")
        device = re.search(r"\bid (0x[0-9a-fA-F]+),", registry)
        count = re.search(r'"gpu-core-count"\s*=\s*(?:<([0-9a-fA-F]{8})>|(\d+))', registry)
        cores = info.get("gpu_core_count") or info.get("gpu_cores") or info.get("num_gpu_cores")
        if not cores and count:
            cores = int.from_bytes(bytes.fromhex(count[1]), "little") if count[1] else int(count[2])
        if not device or int(cores or 0) != 80:
            raise RuntimeError("requires a verified 80-core Apple M5 Ultra registry entry")
        build = _query("/usr/bin/sw_vers", "-buildVersion")
        sdk = _query("xcrun", "--show-sdk-version")
        compiler = _query("xcrun", "clang++", "--version").splitlines()[0]
        return DeviceKey("metal4_nax", device[1], "m5_ultra_80c", "apple10", 80, 2, "full",
                         build, "Metal-"+build, "MLX-"+mx.__version__, sdk, compiler,
                         ("metal4.1", "math-safe", "-O3"), 1, 4)

    def probe(self) -> tuple[TargetProfile, tuple[ProbeMeasurement, ...]]:
        key = self.device_key()
        import mlx.core as mx

        ram = int(_query("/usr/sbin/sysctl", "-n", "hw.memsize"))
        start = perf_counter()
        run = _helper(Path(mx.__file__).resolve().parent)
        # Produce nonconstant FP32 seed, multiplier and bias values in MLX.
        # Only this small numeric fixture crosses the native interface.
        fixture = mx.fast.metal_kernel(
            name="selkie_fma_seed", input_names=["base"], output_names=["values"],
            source="""
            uint i = thread_position_in_grid.x;
            uint lane = i % 12u;
            float u = (float(i % 127u) + base[0]) / 128.f;
            values[i] = lane < 8u ? 0.25f + u : (lane < 10u ? 0.999f + u*0.0005f : 0.001f + u*0.001f);
            """,
        )
        seeds, = fixture(inputs=[mx.array([0.5], mx.float32)], output_shapes=[(128*12,)],
                         output_dtypes=[mx.float32], grid=(128*12, 1, 1), threadgroup=(128, 1, 1),
                         stream=mx.gpu)
        seed = (ct.c_float*(128*12))(*seeds.tolist())
        mx.synchronize(mx.gpu)
        self.compile_s = perf_counter()-start
        start = perf_counter()
        jobs, recipes = _plan(key.cores, include_nax_peak=True)
        compile_time, limits, error = ct.c_double(), (ct.c_uint64*2)(), ct.create_string_buffer(8192)
        if run(_shaders().encode(), jobs, len(jobs), seed, ct.byref(compile_time), limits, error, len(error)):
            raise RuntimeError(error.value.decode(errors="replace"))
        self.compile_s += compile_time.value
        rows = tuple(_measurements(jobs, recipes))
        profile = _profile(key, limits, ram, rows)
        self.probe_elapsed_s = perf_counter()-start-compile_time.value
        return profile, rows
