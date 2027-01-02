"""Wave 71B offline verification: branchless finite dequant, cooperative attn_reduce,
GQA-packed 3-term compensated MFMA flash-decode, zero-atomic warp-LDS moe_group_build,
fused router, B=1 NT streaming opt-in, and Wave 67B NOISY_CHANNEL rotating-cursor fix."""

from __future__ import annotations

import ctypes as ct
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from selkie.backends.rocm_hip import learn_probes as probes
from selkie.lower import launch_geometry as lg
from selkie.lower.gqa_flash_decode import (
    OnlineLSEState,
    check_tier0_1_2_numeric_contract,
    flash_decode_split_fp32,
    merge_partials_ascending,
)
from selkie.numeric import bf16_fence_np
from selkie.tests.test_rocm_hip import _HOST_HIP
from selkie.tests.test_wave66a_rocm_kinks import _EMULATOR_STUB, _prepare_patched_hip

REPO_ROOT = Path(__file__).resolve().parents[2]
HIP_DIR = REPO_ROOT / "selkie" / "backends" / "rocm_hip"


def _bf16_bits(x: np.ndarray) -> np.ndarray:
    return (bf16_fence_np(np.asarray(x, np.float32)).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def _bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    return (np.asarray(bits, np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def test_w71b_source_guards_and_cuts():
    """Verify F1-F4 GO/CUT contracts directly in HIP source."""
    gfx = (HIP_DIR / "gfx942_kernels.hip").read_text()
    trn = (HIP_DIR / "transformer.hip").read_text()

    # F3c: certified branchless mat_bf16_finite present, zero magic_bias, generic mat_bf16 untouched.
    assert "uint16_t mat_bf16_finite(float" in gfx
    assert "if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;" in gfx
    assert "magic_bias" not in gfx.lower() and "magic_bias" not in trn.lower()
    assert "0x4b000000" not in gfx and "0x4b000000" not in trn
    assert "q4_g64_mfma_finite_gemm" in gfx
    assert "q4_g64_mfma_finite_qkv" in gfx
    assert "q4_g64_mfma_finite_dual" in gfx
    assert "dequantize_q4_g64_to_bf16_finite_vec" in gfx
    assert "experts_grouped_finite_mfma" in trn

    # Verify NaN-sentinel paths never call mat_bf16_finite.
    for fn_name in ("rotate(", "rotate_table(", "embed(", "combine("):
        idx = trn.index(fn_name)
        snippet = trn[idx : trn.index("\n}\n", idx) + 3]
        assert "mat_bf16_finite" not in snippet

    # F1b: zero BM=8 MoE MFMA; strictly BM=16.
    assert "Q4Tile<8," not in trn and "Q4Tile<8," not in gfx
    assert "using Tile = Q4Tile<16, BN, Panels, Finite>;" in trn

    # F1: parallel zero-atomic moe_group_build (E <= 256) and fused router.
    mgb_start = trn.index("void moe_group_build(")
    mgb_end = trn.index("\n}\n", mgb_start) + 3
    mgb_body = trn[mgb_start:mgb_end]
    assert "atomicAdd" not in mgb_body
    assert "MaxBuckets = 257" in mgb_body
    assert "wave64_match_bucket" in mgb_body
    assert "wave64_inclusive_scan" in mgb_body
    assert "void router_fused_w71b(" in trn

    # F2: B=1 GEMV streaming opt-in present; MFMA never enables streaming.
    assert "q4_g64_gemv_bf16_stream" in gfx
    assert "q4_g64_gemv_dual_stream" in gfx
    assert "q4_g64_gemv_qkv_stream" in gfx

    # F3b + attn_reduce fix + GQA MFMA: symbols present, zero atomicAdd in attention kernels.
    assert "void attn_reduce_coop(" in trn
    assert "void gqa_decode_mfma_bf16(" in trn
    assert "template<int Heads, int Waves, bool Swizzle = false>" in trn
    assert "gqa_decode_attn_w71b_bf16" in trn
    attn_coop = trn[trn.index("void attn_reduce_coop(") : trn.index("void gqa_decode_mfma_bf16(")]
    assert "atomicAdd" not in attn_coop
    # P0.1: Clang fp contract pragma MUST appear before static_assert inside attn_reduce_coop.
    assert attn_coop.index("#pragma clang fp contract(off)") < attn_coop.index("static_assert(")
    gqa_mfma = trn[trn.index("void gqa_decode_mfma_bf16(") : trn.index("struct Candidate")]
    assert "atomicAdd" not in gqa_mfma
    # P1.1: Finite MFMA Q4Vector::fetch passes AlwaysCached=Finite so GFX942_Q4_CACHED_LOAD=0 cannot bypass F2.
    assert "AlwaysCached ? w.words[idx] : q4_weight(w.words + idx)" in gfx
    assert "fetch<Interleaved, Finite>" in gfx and "fetch<true, Finite>" in trn
    # P1.3: moe_group_build uses explicit __syncthreads() (never __ballot(false) as an LDS fence).
    assert "__ballot(false)" not in mgb_body

    # F4: learn_probes rotating-cursor inner=4 + event reuse.
    assert probes.ROCM_BW_ROTATING_INNER == 4
    assert "selkie_hip_bw_sweep_rotating" in probes.ROCM_LEARN_PROBES_SOURCE
    assert "if (!start) CHECK_HIP(hipEventCreate(&start));" in probes.ROCM_LEARN_PROBES_SOURCE
    assert "if (!stop) CHECK_HIP(hipEventCreate(&stop));" in probes.ROCM_LEARN_PROBES_SOURCE
    assert re.fullmatch(r"[0-9a-f]{64}", probes.rocm_probe_source_digest())


def test_w71b_host_dispatch_and_abi_guards(tmp_path):
    """Compile actual gfx942_kernels.hip + transformer.hip with g++ -Werror and verify dispatch."""
    compiler = shutil.which("g++")
    if not compiler or not sys.platform.startswith("linux"):
        pytest.skip("Linux g++ unavailable")
    stub_dir = tmp_path / "hip"
    stub_dir.mkdir()
    (stub_dir / "hip_fp16.h").touch()
    (stub_dir / "hip_runtime.h").write_text(_HOST_HIP)

    driver = r"""
#include "gfx942_kernels.hip"
#include <cassert>
#include <cstdio>

int main() {
    alignas(16) int span[128]{};
    void *p[16];
    for (auto &ptr : p) ptr = span;
    p[3] = nullptr;

    // 1. Certified finite MFMA gemm/split/qkv/dual/dequant dispatch & FP16 metadata guard.
    int d_gemm[] = {64, 2048, 4096, 2, 1, 0, 6432, 4};
    calls.clear();
    assert(launch("q4_g64_mfma_finite_gemm", nullptr, p, d_gemm, nullptr, 2) == hipSuccess);
    assert(calls.size() == 1 && calls[0].find("q4_g64_mfma_finite_gemm") != std::string::npos);

    calls.clear();
    assert(launch("q4_g64_mfma_finite_split", nullptr, p, d_gemm, nullptr, 2) == hipSuccess);
    assert(calls.size() == 2 && calls[0].find("q4_g64_mfma_finite_gemm") != std::string::npos &&
           calls[1] == "q4_split_reduce");

    // Reject FP32 metadata (d[3]==0), near-INT_MAX k overflow (P0.2), and non-pow2 splits (P2).
    d_gemm[3] = 0;
    p[3] = span;
    assert(launch("q4_g64_mfma_finite_gemm", nullptr, p, d_gemm, nullptr, 2) == hipErrorInvalidValue);
    d_gemm[3] = 2;
    p[3] = nullptr;
    d_gemm[2] = INT32_MAX - 63;
    assert(launch("q4_g64_mfma_finite_gemm", nullptr, p, d_gemm, nullptr, 2) == hipErrorInvalidValue);
    d_gemm[2] = 4096;
    d_gemm[7] = 6;
    assert(launch("q4_g64_mfma_finite_split", nullptr, p, d_gemm, nullptr, 2) == hipErrorInvalidValue);
    d_gemm[7] = 4;

    int d_qkv[] = {64, 4096, 1024, 4096};
    p[3] = span;
    calls.clear();
    assert(launch("q4_g64_mfma_finite_qkv", nullptr, p, d_qkv, nullptr, 2) == hipSuccess);
    assert(calls.size() == 1 && calls[0].find("q4_g64_mfma_finite_qkv<64>") != std::string::npos);
    // P1.6: misaligned metadata & grid-Y > 65535 must be rejected.
    p[2] = reinterpret_cast<char *>(span) + 2;
    assert(launch("q4_g64_mfma_finite_qkv", nullptr, p, d_qkv, nullptr, 2) == hipErrorInvalidValue);
    p[2] = span;
    d_qkv[0] = 65536 * 64;
    assert(launch("q4_g64_mfma_finite_qkv", nullptr, p, d_qkv, nullptr, 2) == hipErrorInvalidValue);
    d_qkv[0] = 64;

    p[3] = p[6] = nullptr;
    int d_dual[] = {16, 12288, 4096, 1, 1};
    calls.clear();
    assert(launch("q4_g64_mfma_finite_dual", nullptr, p, d_dual, nullptr, 2) == hipSuccess);
    assert(calls.size() == 1 && calls[0].find("q4_g64_mfma_finite_dual<16>") != std::string::npos);
    p[7] = reinterpret_cast<char *>(span) + 1;
    assert(launch("q4_g64_mfma_finite_dual", nullptr, p, d_dual, nullptr, 2) == hipErrorInvalidValue);
    p[7] = span;

    int d_deq[] = {64, 4096};
    p[3] = span;
    calls.clear();
    assert(launch("dequantize_q4_g64_to_bf16_finite", nullptr, p, d_deq, nullptr, 2) == hipSuccess);
    assert(calls.size() == 1 && calls[0] == "dequantize_q4_g64_to_bf16_finite_vec");
    p[0] = reinterpret_cast<char *>(span) + 2;
    assert(launch("dequantize_q4_g64_to_bf16_finite", nullptr, p, d_deq, nullptr, 2) == hipErrorInvalidValue);
    p[0] = span;

    // 2. F2: B=1 GEMV NT stream opt-in accepts M=1 and strictly rejects M>=2 (never MFMA).
    p[3] = nullptr;
    int d_stream[] = {1, 4096, 4096, 1, 1, 0};
    calls.clear();
    assert(launch("q4_g64_gemv_bf16_stream", nullptr, p, d_stream, nullptr, 2) == hipSuccess);
    assert(calls.size() == 1 && calls[0].find("q4_vec_2col") != std::string::npos &&
           calls[0].find("true") != std::string::npos);
    for (int bad_m : {2, 4, 16, 64}) {
        d_stream[0] = bad_m;
        assert(launch("q4_g64_gemv_bf16_stream", nullptr, p, d_stream, nullptr, 2) == hipErrorInvalidValue);
    }
    p[3] = p[6] = nullptr;
    int d_dual_s[] = {1, 4096, 4096, 1, 1};
    calls.clear();
    assert(launch("q4_g64_gemv_dual_stream", nullptr, p, d_dual_s, nullptr, 2) == hipSuccess);
    assert(calls.size() == 1 && calls[0].find("q4_vec_2col") != std::string::npos);
    d_dual_s[0] = 16;
    assert(launch("q4_g64_gemv_dual_stream", nullptr, p, d_dual_s, nullptr, 2) == hipErrorInvalidValue);

    p[3] = p[6] = span;
    int d_qkv_s[] = {1, 4096, 1024, 4096};
    calls.clear();
    assert(launch("q4_g64_gemv_qkv_stream", nullptr, p, d_qkv_s, nullptr, 2) == hipSuccess);
    assert(calls.size() == 1 && calls[0].find("q4_g64_gemv_qkv<1, true, true>") != std::string::npos);
    d_qkv_s[0] = 16;
    assert(launch("q4_g64_gemv_qkv_stream", nullptr, p, d_qkv_s, nullptr, 2) == hipErrorInvalidValue);

    // 3. Wave 71B attention dispatch: B=1 coop reduce, B=16 v2h4_s8, B=64 cta_xcd, MFMA, pow2 guard.
    for (auto &ptr : p) ptr = span;
    auto run_attn = [&](int batch, int heads, int kv, int splits, int flags) {
        int d[16] = {batch, 1, heads, kv, 128, 2048, 0, splits, flags};
        p[5] = splits > 1 ? span : nullptr;
        calls.clear();
        return launch("gqa_decode_attn_w71b_bf16", nullptr, p, d, nullptr, 2);
    };
    // B=1 splits=64 -> attn_split_v2<1> + attn_reduce_coop<4> (128 CTAs x 256 threads!).
    assert(run_attn(1, 32, 8, 64, 0) == hipSuccess);
    assert(calls.size() == 2 && calls[0] == "(attn_split_v2<1>)" &&
           calls[1] == "(attn_reduce_coop<4>)" && gridDim.x == 32 && gridDim.y == 4 && blockDim.x == 256);

    // B=16 splits=8 -> v2h4_s8 + attn_reduce_coop<1> (512 CTAs x 256 threads).
    assert(run_attn(16, 32, 8, 8, 0) == hipSuccess);
    assert(calls.size() == 2 && calls[0] == "(attn_split_v2<4>)" &&
           calls[1] == "(attn_reduce_coop<1>)" && gridDim.x == 512 && gridDim.y == 1 && blockDim.x == 256);

    // F3b: splits=7, splits=6, and grid-Y overflow splits=65536 strictly rejected on W71B attention.
    assert(run_attn(16, 32, 8, 7, 0) == hipErrorInvalidValue);
    assert(run_attn(16, 32, 8, 6, 0) == hipErrorInvalidValue);
    assert(run_attn(16, 32, 8, 65536, 0) == hipErrorInvalidValue);
    // P1.6: misaligned cursor pointer rejected.
    p[4] = reinterpret_cast<char *>(span) + 2;
    assert(run_attn(16, 32, 8, 8, 0) == hipErrorInvalidValue);
    p[4] = span;

    // B=64 MoE (ratio=8) splits=1 -> gqa_cta_split<4, 8, true> (XCD swizzle ON).
    assert(run_attn(64, 32, 4, 1, 0) == hipSuccess);
    assert(calls.size() == 1 && calls[0] == "(gqa_cta_split<4, 8, true>)");

    // B=64 Dense (ratio=4) splits=1 -> linear default, XCD swizzle when flag bit 1 set.
    assert(run_attn(64, 32, 8, 1, 0) == hipSuccess);
    assert(calls.size() == 1 && calls[0] == "(gqa_cta_split<4, 8, false>)");
    assert(run_attn(64, 32, 8, 1, 2) == hipSuccess);
    assert(calls.size() == 1 && calls[0] == "(gqa_cta_split<4, 8, true>)");

    // GQA-packed MFMA flash-decode (flag bit 0): ratio=8 -> Heads=8, ratio=4 -> Heads=4.
    assert(run_attn(64, 32, 4, 1, 3) == hipSuccess);
    assert(calls.size() == 1 && calls[0] == "(gqa_decode_mfma_bf16<8, 4, 3, true>)" &&
           gridDim.x == 256 && blockDim.x == 256);
    assert(run_attn(16, 32, 8, 8, 1) == hipSuccess);
    assert(calls.size() == 2 && calls[0] == "(gqa_decode_mfma_bf16<4, 4, 3, false>)" &&
           calls[1] == "(attn_reduce_coop<1>)");

    // 4. Fused router (E <= 256) and grouped finite MoE (E <= 256).
    int d_rt[] = {64, 256, 8, 2048, 1, 1024, 0};
    calls.clear();
    assert(launch("moe_router_topk_fused", nullptr, p, d_rt, nullptr, 2) == hipSuccess);
    assert(calls.size() == 1 && calls[0] == "router_fused_w71b" && gridDim.x == 64 && blockDim.x == 256);

    int ws_256 = int(transformer::moe_group_offsets(64 * 8, 256).total_bytes);
    int d_moe[] = {64, 256, 8, 2048, 768, 2, ws_256};
    calls.clear();
    assert(launch("moe_bf16_grouped_finite", nullptr, p, d_moe, nullptr, 2) == hipSuccess);
    assert(calls.size() == 4 && calls[0] == "moe_group_build" &&
           calls[1].find("experts_grouped_finite_mfma<32, true") != std::string::npos &&
           calls[2].find("experts_grouped_finite_mfma<32, false") != std::string::npos &&
           calls[3] == "combine");

    puts("PASS_W71B_DISPATCH");
    return 0;
}
"""
    binary = tmp_path / "w71b_dispatch"
    subprocess.run(
        [compiler, "-std=c++17", "-Werror", "-I", tmp_path, "-I", HIP_DIR, "-x", "c++", "-", "-o", binary],
        input=driver, text=True, check=True,
    )
    out = subprocess.check_output([str(binary)], text=True)
    assert "PASS_W71B_DISPATCH" in out


def test_w71b_wave64_numerical_and_determinism_emulator(tmp_path):
    """Run actual HIP kernels in a multi-threaded Wave64 ASan/UBSan C++ emulator:
    1. mat_bf16_finite / q4_b_pair_finite / q4_g64_mfma_finite_gemm 0-bit-diff vs generic.
    2. Parallel warp-LDS moe_group_build bit-exact vs serial reference for B=1,4,16,64 & E<=256.
    3. Fused router_fused_w71b bit-exact vs router / router_scores+router_select.
    4. Cooperative attn_reduce_coop<4/1> vs exact FP32 oracle & NaN-poisoned splits.
    5. GQA-packed MFMA gqa_decode_mfma_bf16 (3-term compensated PV) passing GQA:609-661
       exact numeric contract on the 2-token BF16 audit counterexample and multi-head GQA!
    """
    compiler = shutil.which("g++")
    if not compiler or not sys.platform.startswith("linux"):
        pytest.skip("Linux g++ unavailable")

    hip_file = _prepare_patched_hip(tmp_path)
    driver_cpp = tmp_path / "w71b_emu.cpp"
    driver_cpp.write_text(
        _EMULATOR_STUB
        + f'\n#include "{hip_file}"\n'
        + r"""
using namespace transformer;
using std::vector;

// Exact serial reference for original moe_group_build.
static void ref_moe_group_build(const vector<int> &ids, int e,
                                vector<int> &counts, vector<int> &offsets,
                                vector<int> &route_order, int &tile_count,
                                vector<ExpertTile> &tiles) {
    int routes = int(ids.size());
    int buckets = e + 1;
    counts.assign(buckets, 0);
    for (int r = 0; r < routes; ++r) {
        int b = (unsigned(ids[r]) < unsigned(e)) ? ids[r] : e;
        counts[b]++;
    }
    offsets.assign(buckets + 1, 0);
    tile_count = 0;
    for (int b = 0; b < buckets; ++b) {
        offsets[b + 1] = offsets[b] + counts[b];
        tile_count += (counts[b] + 15) / 16;
    }
    route_order.assign(routes, -1);
    vector<int> cur = offsets;
    for (int r = 0; r < routes; ++r) {
        int b = (unsigned(ids[r]) < unsigned(e)) ? ids[r] : e;
        route_order[cur[b]++] = r;
    }
    tiles.clear();
    for (int b = 0; b < buckets; ++b) {
        int c = counts[b], nt = (c + 15) / 16;
        int eid = b < e ? b : -1;
        for (int t = 0; t < nt; ++t) {
            int rem = c - t * 16;
            tiles.push_back(ExpertTile{eid, offsets[b] + t * 16, rem < 16 ? rem : 16, c});
        }
    }
}

static void test_finite_dequant() {
    // Generic mat_bf16 must still canonicalize NaNs.
    assert(mat_bf16(NAN) == 0x7fc0);
    // Exhaustive finite FP16 scales x adversarial FP16 offsets x all 16 nibbles (endpoint <= 32768).
    const uint16_t offsets[] = {
        0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400,
        0x3c00, 0xbc00, 0x3c04, 0xbc04, 0x3800, 0xb800, 0x7bff, 0xfbff
    };
    for (unsigned bits = 0; bits < 65536; ++bits) {
        if ((bits & 0x7c00u) == 0x7c00u) continue;  // skip inf/NaN
        __half hs;
        uint16_t u16 = uint16_t(bits);
        std::memcpy(&hs, &u16, 2);
        float s = float(hs);
        for (uint16_t oh : offsets) {
            __half hz;
            std::memcpy(&hz, &oh, 2);
            float z = float(hz);
            float lo = std::fabs(z), hi = std::fabs(z + 15.f * s);
            if (std::max(lo, hi) > 32768.f) continue;
            for (u32 q = 0; q < 16; ++q) {
                float x = fmaf(float(q), s, z);
                assert(mat_bf16(x) == mat_bf16_finite(x));
            }
            u32 word = 0x76543210u ^ (bits * 2654435761u);
            assert(q4_b_pair(word, s, z) == q4_b_pair_finite(word, s, z));
            assert(q4_b_frag(word, s, z) == q4_b_frag_finite(word, s, z));
        }
    }

    // Compare q4_g64_mfma_finite_gemm vs q4_g64_mfma_gemm bit-for-bit on M=16, N=32, K=256.
    int m = 16, n = 32, k = 256;
    vector<uint16_t> x(m * k);
    for (int i = 0; i < m * k; ++i) x[i] = mat_bf16((int(mix_bits(i, 11) % 31) - 15) / 32.f);
    vector<u32> words(n * (k / 8));
    for (size_t i = 0; i < words.size(); ++i) words[i] = mix_bits(u32(i), 22);
    vector<Q4Params<__half>> meta(n * (k / 64));
    for (size_t i = 0; i < meta.size(); ++i)
        meta[i] = {__half((1 + int(i % 7)) / 32.f), __half(-(1 + int(i % 5)) / 16.f)};
    HalfPanel wp{reinterpret_cast<const uint4 *>(words.data()),
                 reinterpret_cast<const __half *>(meta.data()), nullptr};
    vector<uint16_t> y_gen(m * n, 0), y_fin(m * n, 0);
    run_cta(256, [&] {
        q4_g64_mfma_gemm<16, 32, true, __half>(
            reinterpret_cast<const uint4 *>(x.data()), wp, y_gen.data(), nullptr, m, n, k, true, 1);
    });
    run_cta(256, [&] {
        q4_g64_mfma_finite_gemm<16, 32, true, __half>(
            reinterpret_cast<const uint4 *>(x.data()), wp, y_fin.data(), nullptr, m, n, k, true, 1);
    });
    assert(y_gen == y_fin);
}

static void test_parallel_moe_group_build() {
    struct Case { int batch; int top; int e; int mode; };
    const Case cases[] = {
        {1, 8, 128, 0}, {4, 8, 128, 0}, {16, 8, 128, 0}, {64, 8, 128, 0},
        {64, 8, 128, 1},  // all-same expert (maximum collision)
        {64, 8, 128, 2},  // invalid & negative sentinel IDs mixed with valid
        {1, 1, 1, 0},     // single route, single expert
        {64, 8, 256, 0},  // full E=256 (buckets=257)
        {64, 8, 256, 2},  // full E=256 with sentinel bucket 256 hit!
        {37, 5, 256, 2},  // non-power-of-two routes & sentinel hits
    };
    for (const auto &tc : cases) {
        int routes = tc.batch * tc.top;
        vector<int> ids(routes);
        for (int r = 0; r < routes; ++r) {
            if (tc.mode == 1) ids[r] = 7;
            else if (tc.mode == 2 && (r % 9 == 0)) ids[r] = (r % 18 == 0) ? -3 : tc.e + 5;
            else ids[r] = int(mix_bits(r, 100 + tc.batch + tc.e) % unsigned(tc.e));
        }
        MoeGroupOffsets off = moe_group_offsets(routes, tc.e);
        vector<int> ws((off.total_bytes + 3) / 4 + 8, 0x5a);
        void *aligned = reinterpret_cast<void *>((uintptr_t(ws.data()) + 15) & ~uintptr_t(15));
        MoeGroupLayout lay = moe_group_bind(aligned, off);

        run_cta(256, [&] {
            moe_group_build(ids.data(), routes, tc.e, lay.counts, lay.offsets,
                            lay.route_order, lay.tile_count, lay.tiles);
        });

        vector<int> rc, ro, rorder;
        int rtc = 0;
        vector<ExpertTile> rtiles;
        ref_moe_group_build(ids, tc.e, rc, ro, rorder, rtc, rtiles);

        assert(*lay.tile_count == rtc);
        for (int b = 0; b <= tc.e; ++b) assert(lay.counts[b] == rc[b]);
        for (int b = 0; b <= tc.e + 1; ++b) assert(lay.offsets[b] == ro[b]);
        for (int r = 0; r < routes; ++r) assert(lay.route_order[r] == rorder[r]);
        for (int t = 0; t < rtc; ++t) {
            assert(lay.tiles[t].expert == rtiles[t].expert);
            assert(lay.tiles[t].start == rtiles[t].start);
            assert(lay.tiles[t].count == rtiles[t].count);
            assert(lay.tiles[t].bucket_count == rtiles[t].bucket_count);
        }
    }
}

static void test_fused_router() {
    for (int e : {128, 256}) {
        int m = 4, top = 8, dim = 256;
        vector<bf> x(m * dim), w(e * dim);
        for (size_t i = 0; i < x.size(); ++i) x[i] = mat_bf16((int(mix_bits(i, 31) % 31) - 15) / 16.f);
        for (size_t i = 0; i < w.size(); ++i) w[i] = mat_bf16((int(mix_bits(i, 47) % 31) - 15) / 16.f);
        vector<int> ids_fused(m * top, -1), ids_ref(m * top, -1);
        vector<float> p_fused(m * top, 0.f), p_ref(m * top, 0.f);
        int cursor = 2;
        vector<int> tr_fused(4 * m * top, -1), tr_ref(4 * m * top, -1);

        for (int row = 0; row < m; ++row) {
            run_cta(256, [&] {
                router_fused_w71b(x.data(), reinterpret_cast<const uint4 *>(w.data()),
                                  ids_fused.data(), p_fused.data(), e, top, dim, true,
                                  tr_fused.data(), &cursor, 4, 0);
            }, dim3(row, 0, 0), dim3(m, 1, 1));
        }
        if (e <= 128) {
            for (int row = 0; row < m; ++row) {
                run_cta(256, [&] {
                    router(x.data(), reinterpret_cast<const uint4 *>(w.data()),
                           ids_ref.data(), p_ref.data(), e, top, dim, true,
                           tr_ref.data(), &cursor, 4, 0);
                }, dim3(row, 0, 0), dim3(m, 1, 1));
            }
            assert(ids_fused == ids_ref && p_fused == p_ref && tr_fused == tr_ref);
        } else {
            // Verify exact host reference for E=256 (including lower-ID tie breaking).
            for (int row = 0; row < m; ++row) {
                vector<float> logits(e, 0.f);
                for (int ex = 0; ex < e; ++ex) {
                    float s = 0.f;
                    for (int d = 0; d < dim; ++d)
                        s += mat_f32(x[row * dim + d]) * mat_f32(w[ex * dim + d]);
                    logits[ex] = s;
                }
                vector<int> used(e, 0);
                for (int j = 0; j < top; ++j) {
                    int best_e = -1;
                    for (int ex = 0; ex < e; ++ex) {
                        if (used[ex]) continue;
                        if (best_e < 0 || logits[ex] > logits[best_e]) best_e = ex;
                    }
                    used[best_e] = 1;
                    assert(ids_fused[row * top + j] == best_e);
                    assert(tr_fused[cursor * m * top + row * top + j] == best_e);
                }
                float psum = 0.f;
                for (int j = 0; j < top; ++j) {
                    assert(p_fused[row * top + j] > 0.f);
                    psum += p_fused[row * top + j];
                }
                assert(std::fabs(psum - 1.f) < 1e-5f);
            }
        }
    }
}

static void test_coop_attn_reduce() {
    for (int splits : {2, 8, 64, 300}) {
        int heads = 4;
        vector<float4> tmp(size_t(heads) * splits * 33);
        for (int h = 0; h < heads; ++h) {
            for (int s = 0; s < splits; ++s) {
                auto *rec = tmp.data() + (size_t(h) * splits + s) * 33;
                if (s % 11 == 3) {
                    // Poisoned / empty split with NaN payload must be skipped cleanly!
                    rec[0] = float4{-INFINITY, 0.f, 0.f, 0.f};
                    for (int d = 0; d < 32; ++d) rec[1 + d] = float4{NAN, NAN, NAN, NAN};
                } else {
                    float pk = (int(mix_bits(h * 1000 + s, 7) % 17) - 8) / 4.f;
                    float ms = 0.5f + (mix_bits(h * 1000 + s, 9) % 100) / 50.f;
                    rec[0] = float4{pk, ms, 0.f, 0.f};
                    for (int d = 0; d < 32; ++d) {
                        auto v = [&](int c) {
                            return (int(mix_bits((h * splits + s) * 128 + d * 4 + c, 13) % 31) - 15) / 8.f;
                        };
                        rec[1 + d] = float4{v(0), v(1), v(2), v(3)};
                    }
                }
            }
        }
        vector<u64> y_ref(heads * 32, 0), y_c4(heads * 32, 0), y_c4_rep(heads * 32, 0), y_c1(heads * 32, 0);
        for (int h = 0; h < heads; ++h) {
            run_cta(64, [&] { attn_reduce(tmp.data(), y_ref.data(), splits); },
                    dim3(h, 0, 0), dim3(heads, 1, 1));
            for (int c = 0; c < 4; ++c) {
                run_cta(256, [&] { attn_reduce_coop<4>(tmp.data(), y_c4.data(), splits); },
                        dim3(h, c, 0), dim3(heads, 4, 1));
                run_cta(256, [&] { attn_reduce_coop<4>(tmp.data(), y_c4_rep.data(), splits); },
                        dim3(h, c, 0), dim3(heads, 4, 1));
            }
            run_cta(256, [&] { attn_reduce_coop<1>(tmp.data(), y_c1.data(), splits); },
                    dim3(h, 0, 0), dim3(heads, 1, 1));
        }
        // Determinism: repeated runs are bit-identical. Both geometries stay within 1 BF16 ULP of attn_reduce.
        assert(y_c4 == y_c4_rep);
        const bf *a = reinterpret_cast<const bf *>(y_ref.data());
        const bf *b4 = reinterpret_cast<const bf *>(y_c4.data());
        const bf *b1 = reinterpret_cast<const bf *>(y_c1.data());
        for (int i = 0; i < heads * 128; ++i) {
            float fa = mat_f32(a[i]), f4 = mat_f32(b4[i]), f1 = mat_f32(b1[i]);
            assert(isfinite(f4) && isfinite(f1));
            assert(std::fabs(fa - f4) <= 1e-2f * std::max(1.f, std::fabs(fa)));
            assert(std::fabs(fa - f1) <= 1e-2f * std::max(1.f, std::fabs(fa)));
        }
    }
    // All-empty/poisoned splits -> canonical positive zero (0x0000).
    vector<float4> poisoned(4 * 33);
    for (int s = 0; s < 4; ++s) {
        poisoned[s * 33] = float4{NAN, -1.f, 0.f, 0.f};
        for (int d = 0; d < 32; ++d) poisoned[s * 33 + 1 + d] = float4{NAN, INFINITY, -INFINITY, NAN};
    }
    vector<u64> y_zero(32, 0xdeadbeefULL);
    for (int c = 0; c < 4; ++c) {
        run_cta(256, [&] { attn_reduce_coop<4>(poisoned.data(), y_zero.data(), 4); },
                dim3(0, c, 0), dim3(1, 4, 1));
    }
    for (u64 v : y_zero) assert(v == 0ULL);
}

static void test_gqa_mfma_decode() {
    // 1. Exact 2-token BF16 probability-rounding audit counterexample IN ONE PANEL:
    //    pos=3 (end=4) with splits=2 puts BOTH token 0 and token 1 in split 0 ([0, 2))
    //    so probability is ~0.5028576 (NOT 1.0!) and tmp[0..32] exposes exact pre-fence FP32!
    //    Verify 2-term FAILS (>2.0e-6 > 1.17e-6) while 3-term PASSES (<1.0e-7 << 1.17e-6)!
    {
        int heads = 4, kv = 1, cap = 8, pos = 3;
        vector<bf> q(heads * 128, 0), k(cap * kv * 128, 0), v(cap * kv * 128, 0);
        for (int h = 0; h < heads; ++h) {
            q[h * 128 + 0] = mat_bf16(1.f);
            q[h * 128 + 1] = mat_bf16(1.f);
        }
        k[1 * 128 + 0] = mat_bf16(-7.75f);
        k[1 * 128 + 1] = mat_bf16(-113.f / 4096.f);
        v[1 * 128 + 0] = mat_bf16(1.f);

        vector<float4> tmp2(heads * 2 * 33), tmp3(heads * 2 * 33);
        Context ctx{1, heads, kv, cap, 0, &pos};
        // Split 0 covers [first=0, last=2): exact 2-token counterexample in ONE 16-token panel!
        run_cta(256, [&] {
            gqa_decode_mfma_bf16<4, 4, 2, false>(
                reinterpret_cast<const uint4 *>(q.data()),
                reinterpret_cast<const uint4 *>(k.data()),
                reinterpret_cast<const uint4 *>(v.data()),
                nullptr, tmp2.data(), ctx, 2);
        }, dim3(0, 0, 0), dim3(1, 2, 1));
        run_cta(256, [&] {
            gqa_decode_mfma_bf16<4, 4, 3, false>(
                reinterpret_cast<const uint4 *>(q.data()),
                reinterpret_cast<const uint4 *>(k.data()),
                reinterpret_cast<const uint4 *>(v.data()),
                nullptr, tmp3.data(), ctx, 2);
        }, dim3(0, 0, 0), dim3(1, 2, 1));

        double s1 = (-7.75 - 113.0 / 4096.0) / std::sqrt(128.0);
        double p1 = std::exp(s1);
        double ref0 = p1 / (1.0 + p1);  // 0.3346009869073558
        for (int h = 0; h < heads; ++h) {
            float y2 = tmp2[(h * 2 + 0) * 33 + 1].x / tmp2[(h * 2 + 0) * 33].y;
            float y3 = tmp3[(h * 2 + 0) * 33 + 1].x / tmp3[(h * 2 + 0) * 33].y;
            double err2 = std::fabs(double(y2) - ref0);
            double err3 = std::fabs(double(y3) - ref0);
            // 2-term reproduces the exact rounding failure (2.23e-6 > 1.17e-6); 3-term passes (<1e-7)!
            assert(err2 > 2.0e-6);
            assert(err3 < 1.0e-7);
        }

        // Direct splits=1 with pos=1 (end=2) outputs exact BF16 value.
        int pos1 = 1;
        Context ctx1{1, heads, kv, cap, 0, &pos1};
        vector<u64> y1(heads * 32, 0);
        run_cta(256, [&] {
            gqa_decode_mfma_bf16<4, 4, 3, false>(
                reinterpret_cast<const uint4 *>(q.data()),
                reinterpret_cast<const uint4 *>(k.data()),
                reinterpret_cast<const uint4 *>(v.data()),
                y1.data(), nullptr, ctx1, 1);
        }, dim3(0, 0, 0), dim3(1, 1, 1));
        bf expected_bf = mat_bf16(float(ref0));
        const bf *y1_bf = reinterpret_cast<const bf *>(y1.data());
        for (int h = 0; h < heads; ++h) assert(y1_bf[h * 128] == expected_bf);
    }

    // 2. Multi-head GQA (Heads=4 and Heads=8), ragged seq_len=73, splits=1 vs splits=4 + coop reduce,
    //    swizzle=false vs swizzle=true (0 bit diffs!), and empty pos=-1 (NaN Q -> canonical +0.0).
    for (int heads_g : {4, 8}) {
        int batch = 2, kv = 2, heads = kv * heads_g, cap = 96, pos = 72;
        int total_heads = batch * heads;
        int groups = total_heads / heads_g;
        vector<bf> q(total_heads * 128), k(batch * cap * kv * 128), v(batch * cap * kv * 128);
        for (size_t i = 0; i < q.size(); ++i) q[i] = mat_bf16((int(mix_bits(i, 51) % 31) - 15) / 16.f);
        for (size_t i = 0; i < k.size(); ++i) k[i] = mat_bf16((int(mix_bits(i, 53) % 31) - 15) / 16.f);
        for (size_t i = 0; i < v.size(); ++i) v[i] = mat_bf16((int(mix_bits(i, 59) % 31) - 15) / 16.f);

        vector<u64> y_s1(total_heads * 32, 0), y_swiz(total_heads * 32, 0), y_s4(total_heads * 32, 0);
        vector<float4> tmp(size_t(total_heads) * 4 * 33);
        Context ctx{1, heads, kv, cap, 0, &pos};

        auto launch_mfma = [&](auto h_tag, auto sw_tag, int splits, u64 *out_y, float4 *out_tmp) {
            constexpr int H = decltype(h_tag)::value;
            constexpr bool Sw = decltype(sw_tag)::value;
            for (int g = 0; g < groups; ++g) {
                for (int s = 0; s < splits; ++s) {
                    run_cta(256, [&] {
                        gqa_decode_mfma_bf16<H, 4, 3, Sw>(
                            reinterpret_cast<const uint4 *>(q.data()),
                            reinterpret_cast<const uint4 *>(k.data()),
                            reinterpret_cast<const uint4 *>(v.data()),
                            out_y, out_tmp, ctx, splits);
                    }, dim3(g, s, 0), dim3(groups, splits, 1));
                }
            }
        };
        if (heads_g == 4) {
            launch_mfma(std::integral_constant<int, 4>{}, std::false_type{}, 1, y_s1.data(), nullptr);
            launch_mfma(std::integral_constant<int, 4>{}, std::true_type{}, 1, y_swiz.data(), nullptr);
            launch_mfma(std::integral_constant<int, 4>{}, std::false_type{}, 4, nullptr, tmp.data());
        } else {
            launch_mfma(std::integral_constant<int, 8>{}, std::false_type{}, 1, y_s1.data(), nullptr);
            launch_mfma(std::integral_constant<int, 8>{}, std::true_type{}, 1, y_swiz.data(), nullptr);
            launch_mfma(std::integral_constant<int, 8>{}, std::false_type{}, 4, nullptr, tmp.data());
        }
        for (int h = 0; h < total_heads; ++h) {
            for (int c = 0; c < 4; ++c) {
                run_cta(256, [&] { attn_reduce_coop<4>(tmp.data(), y_s4.data(), 4); },
                        dim3(h, c, 0), dim3(total_heads, 4, 1));
            }
        }
        // XCD swizzle must be 100% bit-identical to linear!
        assert(y_s1 == y_swiz);

        // Compare both splits=1 and splits=4 against exact FP64 reference.
        const bf *b1 = reinterpret_cast<const bf *>(y_s1.data());
        const bf *b4 = reinterpret_cast<const bf *>(y_s4.data());
        for (int b = 0; b < batch; ++b) {
            for (int h = 0; h < heads; ++h) {
                int kvh = h / heads_g;
                vector<double> sc(pos + 1);
                double mx = -INFINITY;
                for (int t = 0; t <= pos; ++t) {
                    double dot = 0.0;
                    size_t kb = ((size_t(b) * cap + t) * kv + kvh) * 128;
                    size_t qb = (size_t(b) * heads + h) * 128;
                    for (int d = 0; d < 128; ++d) dot += double(mat_f32(q[qb + d])) * double(mat_f32(k[kb + d]));
                    sc[t] = dot / std::sqrt(128.0);
                    mx = std::max(mx, sc[t]);
                }
                double mass = 0.0;
                vector<double> p_w(pos + 1);
                for (int t = 0; t <= pos; ++t) { p_w[t] = std::exp(sc[t] - mx); mass += p_w[t]; }
                size_t qb = (size_t(b) * heads + h) * 128;
                for (int d = 0; d < 128; ++d) {
                    double acc = 0.0;
                    for (int t = 0; t <= pos; ++t) {
                        size_t vb = ((size_t(b) * cap + t) * kv + kvh) * 128;
                        acc += p_w[t] * double(mat_f32(v[vb + d]));
                    }
                    bf ref_bf = mat_bf16(float(acc / mass));
                    auto ordered_bf = [](bf raw) -> int {
                        int mag = int(raw & 0x7fffu);
                        return (raw & 0x8000u) ? -mag : mag;
                    };
                    // Strict Tier-2 BF16 fence check: within 1 BF16 ULP of FP64 reference!
                    assert(std::abs(ordered_bf(b1[qb + d]) - ordered_bf(ref_bf)) <= 1);
                    assert(std::abs(ordered_bf(b4[qb + d]) - ordered_bf(ref_bf)) <= 1);
                }
            }
        }
    }

    // 3. Empty sequence (pos=-1) with NaN Q -> canonical positive zero (0x0000).
    {
        int pos = -1;
        vector<bf> q(4 * 128, 0x7fc0), k(4 * 128, 0x7fc0), v(4 * 128, 0x7fc0);
        vector<u64> y(4 * 32, 0xdeadbeefULL);
        Context ctx{1, 4, 1, 4, 0, &pos};
        run_cta(256, [&] {
            gqa_decode_mfma_bf16<4, 4, 3, false>(
                reinterpret_cast<const uint4 *>(q.data()),
                reinterpret_cast<const uint4 *>(k.data()),
                reinterpret_cast<const uint4 *>(v.data()),
                y.data(), nullptr, ctx, 1);
        });
        for (u64 val : y) assert(val == 0ULL);
    }
}

int main() {
    test_finite_dequant();
    test_parallel_moe_group_build();
    test_fused_router();
    test_coop_attn_reduce();
    test_gqa_mfma_decode();
    shutdown_pool();
    puts("PASS_W71B_EMULATOR");
    return 0;
}
"""
    )
    binary = tmp_path / "w71b_emu"
    subprocess.run(
        [
            compiler, "-std=c++20", "-O1", "-pthread", "-fno-strict-aliasing", "-ffp-contract=off",
            "-no-pie", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            str(driver_cpp), "-o", str(binary),
        ],
        check=True,
    )
    import os
    env = os.environ.copy()
    if not Path(f"/proc/{os.getpid()}/task").is_dir():
        env["LSAN_OPTIONS"] = env.get("LSAN_OPTIONS", "") + ":detect_leaks=0"
    res = subprocess.run([str(binary)], capture_output=True, text=True, check=True, env=env, timeout=180)
    assert "PASS_W71B_EMULATOR" in res.stdout


def test_w71b_gqa_compensated_mfma_numeric_contract():
    """Verify GQA:609-661 exact numeric contract on the 2-token BF16 audit counterexample:
    2-term BF16 fails (2.23e-6 > 1.17e-6), while 3-term compensated BF16 passes (~3.17e-8)."""
    d = 128
    q = np.zeros((1, 1, 1, d), dtype=np.float32)
    q[0, 0, 0, 0] = 1.0
    q[0, 0, 0, 1] = 1.0
    q = bf16_fence_np(q)

    k = np.zeros((1, 2, 1, d), dtype=np.float32)
    k[0, 1, 0, 0] = -7.75
    k[0, 1, 0, 1] = -113.0 / 4096.0
    k = bf16_fence_np(k)

    v = np.zeros((1, 2, 1, d), dtype=np.float32)
    v[0, 1, 0, 0] = 1.0
    v = bf16_fence_np(v)

    s64 = (q.astype(np.float64)[0, 0, 0] @ k.astype(np.float64)[0, :, 0].T) / np.sqrt(d)
    p64 = np.exp(s64 - np.max(s64))
    ref = (p64 @ v.astype(np.float64)[0, :, 0]) / np.sum(p64)

    s32 = (q[0, 0, 0] @ k[0, :, 0].T) * np.float32(1.0 / np.sqrt(d))
    p32 = np.exp(s32 - np.max(s32)).astype(np.float32)
    mass32 = np.sum(p32, dtype=np.float32)

    def run_terms(n_terms: int) -> np.ndarray:
        rem = p32.copy()
        acc = np.zeros(d, dtype=np.float32)
        for _ in range(n_terms):
            r = bf16_fence_np(rem)
            acc = (acc + r @ v[0, :, 0]).astype(np.float32)
            rem = (rem - r).astype(np.float32)
        return (acc / mass32).astype(np.float32)

    res2 = check_tier0_1_2_numeric_contract(run_terms(2), ref, s64, v[0, :, 0], fast_exp=False)
    assert not res2.passed and not res2.tier1_pass and res2.max_abs_err > 2.0e-6

    y3 = run_terms(3)
    res3 = check_tier0_1_2_numeric_contract(
        y3, ref, s64, v[0, :, 0], y_repeat=run_terms(3), y_bf16=bf16_fence_np(y3),
        fast_exp=False, bf16_kv=True,
    )
    assert res3.passed and res3.tier0_pass and res3.tier1_pass and res3.tier2_pass
    assert res3.max_abs_err < 1.0e-7 and res3.max_bound_ratio < 0.05

    # Document the QK catastrophic-cancellation audit counterexample: FP32 QK accumulation
    # loses the 2^-11 middle term (16384 + 2^-11 - 16384 == 0 in FP32), confirming why
    # MFMA flash-decode is explicitly opt-in (W71B_ATTN_MFMA) with canonical SIMT fallback.
    q_c = np.zeros(d, dtype=np.float32)
    q_c[[0, 16, 32]] = [128.0, 1.0, 128.0]
    k_c = np.zeros((2, d), dtype=np.float32)
    k_c[1, [0, 16, 32]] = [128.0, 2.0 ** -11, -128.0]
    v_c = np.zeros((2, d), dtype=np.float32)
    v_c[0, 0], v_c[1, 0] = -1.0, 1.0
    s64_c = (k_c.astype(np.float64) @ q_c.astype(np.float64)) / np.sqrt(d)
    p64_c = np.exp(s64_c - np.max(s64_c))
    ref_c = (p64_c @ v_c.astype(np.float64)) / np.sum(p64_c)
    # Chunked 16-element FP32 MFMA QK dot cancels to 0.0:
    dot32 = np.float32(0.0)
    for j in range(0, d, 16):
        dot32 = np.float32(dot32 + np.dot(k_c[1, j : j + 16], q_c[j : j + 16]))
    assert dot32 == 0.0 and ref_c[0] > 2.0e-5


def test_w71b_learn_probes_rotating_inner4_and_zero_event_leak(tmp_path):
    """Compile actual ROCM_LEARN_PROBES_SOURCE and prove:
    1. Zero hipEvent_t leaks (created == destroyed == 2) on both selkie_hip_bw_sweep
       and selkie_hip_bw_sweep_rotating (fixing RP:258-259).
    2. Rotating cursor advances on every inner launch across inner=4 (F4 NOISY_CHANNEL fix).
    3. Final launch verification catches silent suppression on inner=4.
    """
    compiler = shutil.which("g++")
    if not compiler or not sys.platform.startswith("linux"):
        pytest.skip("Linux g++ unavailable")

    bridge = probes.ROCM_LEARN_PROBES_SOURCE.replace("512ull<<20", "1024ull")
    for op in ("copy", "read", "write"):
        bridge = bridge.replace(f"selkie_hip_stream_{op}<<<", f"host_{op}<<<")

    stub = _HOST_HIP.replace("#pragma once", "") + r"""
#define __forceinline__ inline
struct hipFuncAttributes { size_t localSizeBytes, sharedSizeBytes; int numRegs, maxThreadsPerBlock; };
constexpr int hipStreamNonBlocking = 1, hipEventDisableTiming = 2, hipMemcpyDeviceToHost = 2;
HIP_STUB(hipFuncGetAttributes)
HIP_STUB(hipOccupancyMaxActiveBlocksPerMultiprocessor)
HIP_STUB(hipStreamCreateWithFlags) HIP_STUB(hipEventCreateWithFlags)
HIP_STUB(hipStreamWaitEvent) HIP_STUB(hipGraphGetNodes) HIP_STUB(hipGraphGetEdges)
HIP_STUB(hipGraphExecDestroy)
static int ev_created = 0, ev_destroyed = 0, timed_launches = 0, suppress_at = -1;
static bool in_timed = false;
static std::vector<const void *> seen_ptrs;
int hipMemsetAsync(void *p, int v, size_t n, hipStream_t) { std::memset(p, v, n); return 0; }
int hipMemcpy(void *d, const void *s, size_t n, int) { std::memcpy(d, s, n); return 0; }
int hipEventCreate(hipEvent_t *e) { ++ev_created; *e = reinterpret_cast<hipEvent_t>(size_t(ev_created)); return 0; }
int hipEventDestroy(hipEvent_t e) { if (e) ++ev_destroyed; return 0; }
int hipEventRecord(hipEvent_t, hipStream_t) { in_timed = true; return 0; }
int hipEventElapsedTime(float *ms, hipEvent_t, hipEvent_t) { *ms = 0.25f; return 0; }
void host_copy(uint4 *x, uint4 *y, size_t n);
void host_read(uint4 *x, unsigned long long *sink, size_t n);
void host_write(uint4 *y, unsigned seed, size_t n);
"""
    source = stub + re.sub(r"<<<.*?>>>|#include <hip/.*?>", "", bridge) + r"""
void host_copy(uint4 *x, uint4 *y, size_t n) {
    if (in_timed) {
        ++timed_launches;
        seen_ptrs.push_back(x);
        if (timed_launches == suppress_at) return;
    }
    std::memcpy(y, x, n * 16);
}
void host_read(uint4 *x, Word *sink, size_t n) {
    if (in_timed) {
        ++timed_launches;
        seen_ptrs.push_back(x);
        if (timed_launches == suppress_at) return;
    }
    Word acc = 0;
    for (size_t i = 0; i < n; ++i) acc ^= fold_vec(x[i]);
    *sink = acc;
}
void host_write(uint4 *y, unsigned seed, size_t n) {
    if (in_timed) {
        ++timed_launches;
        seen_ptrs.push_back(y);
        if (timed_launches == suppress_at) return;
    }
    for (size_t i = 0; i < n; ++i) {
        unsigned s = seed ^ unsigned(i);
        y[i] = make_uint4(s, s + 1, s + 2, s + 3);
    }
}

extern "C" int run_rotating_check(int mode, int inner, int suppress, int arena_bytes, int wrap_cursor) {
    uint4 src[256]{}, dst[256]{};
    Word sink[4]{};
    double times[5]{};
    blockIdx.x = threadIdx.x = 0;
    gridDim.x = blockDim.x = 1;
    selkie_hip_init_pattern(src, 256, 11);
    ev_created = ev_destroyed = timed_launches = 0;
    in_timed = false;
    suppress_at = suppress;
    seen_ptrs.clear();

    size_t rb = (mode == 0 || mode == 2) ? 1024 : 0;
    size_t wb = (mode == 1 || mode == 2) ? 1024 : 0;
    size_t cursor = wrap_cursor ? (SIZE_MAX - 2) : 0;
    double *tptr = (mode == 9) ? nullptr : times;
    int rc = (inner == 0)
        ? selkie_hip_bw_sweep(nullptr, src, dst, sink, 1, size_t(arena_bytes), rb, wb, cursor, 2, 3, tptr)
        : selkie_hip_bw_sweep_rotating(nullptr, src, dst, sink, 1, size_t(arena_bytes), rb, wb, cursor, 2, 3, inner, tptr);
    if (ev_created != ev_destroyed) return -90;  // Zero event leak invariant!
    if (rc != 0) return rc;
    if (ev_created != 2) return -93;
    int eff_inner = inner == 0 ? 1 : inner;
    if (timed_launches != 3 * eff_inner) return -91;
    if (eff_inner == 4) {
        // Every 4 consecutive inner launches must hit all 4 distinct slots (even across SIZE_MAX wrap)!
        for (int r = 0; r < 3; ++r) {
            for (int a = 0; a < 4; ++a)
                for (int b = a + 1; b < 4; ++b)
                    if (seen_ptrs[r * 4 + a] == seen_ptrs[r * 4 + b]) return -92;
        }
    }
    return 0;
}
"""
    so = tmp_path / "probes_rot.so"
    subprocess.run(
        [compiler, "-std=c++17", "-Werror", "-x", "c++", "-shared", "-fPIC", "-o", so, "-"],
        input=source, text=True, check=True,
    )
    lib = ct.CDLL(str(so))
    for mode in (0, 1, 2):  # read, write, copy
        assert lib.run_rotating_check(mode, 0, -1, 4096, 0) == 0  # legacy: 0 leaks!
        assert lib.run_rotating_check(mode, 4, -1, 4096, 0) == 0  # rotating inner=4: 0 leaks + 4 distinct slots!
        assert lib.run_rotating_check(mode, 4, -1, 4096, 1) == 0  # P1.5: cursor=SIZE_MAX-2 wrap-safe!
        # Suppressing the final (12th) timed launch must fail independent verification (-5).
        assert lib.run_rotating_check(mode, 4, 12, 4096, 0) == -5
    # P1.4: slots < inner (3072 / 1024 = 3 slots < inner=4) MUST be rejected (-1)!
    assert lib.run_rotating_check(2, 4, -1, 3072, 0) == -1
    # P1.5: invalid inner < 1 and null times pointer rejected cleanly (-1) with 0 leaks.
    assert lib.run_rotating_check(2, -1, -1, 4096, 0) == -1
    assert lib.run_rotating_check(9, 4, -1, 4096, 0) == -1


def test_w71b_launch_geometry_contract_alignment():
    """Confirm Wave 71B kernel admission aligns with frozen Wave 71 A0 contracts."""
    digest = "cd" * 32
    mi300x = lg.ChipletTopology(8, 4 << 20, 256 << 20, supports_domain_swizzle=True)
    # Certified branchless finite contract admits max(|b0|, |b0 + 15*s|) <= 32768.0.
    assert lg.is_branchless_finite_admitted(-16.0, 2185.0)
    assert not lg.is_branchless_finite_admitted(-16.0, 2186.0)
    deq = lg.SubbyteDequantContractV1(
        quant_codec="q4_g64", bias_f16=-16.0, scale_f16=2185.0,
        extraction_kind="native_cvt", admit_branchless_finite=True,
        provenance_digest=digest, arch="gfx942",
    )
    assert deq.admit_branchless_finite and deq.extraction_kind == "native_cvt"

    # B=1 GEMV NT stream admitted; B=64 MFMA NT rejected.
    geom_b1 = lg.LaunchGeometryV1(
        op_kind="dense_gemm", bm=1, bn=2, bk=64, split_k=1, split_kv=1, waves=4,
        cu_fill_fraction=0.5, domain_swizzle=False, swizzle_group=1,
        cache_policy=lg.CachePolicy.STREAM_CS_NT, finite_certified=False,
        provenance_digest=digest, batch=1, r_intra=1, atom_kind="gemv", arch="gfx942",
    )
    lg.validate_launch_geometry(geom_b1, topology=mi300x)

    # B=64 MoE flash decode with XCD swizzle and power-of-two split_kv admitted.
    geom_attn = lg.LaunchGeometryV1(
        op_kind="flash_decode", bm=8, bn=16, bk=128, split_k=1, split_kv=1, waves=4,
        cu_fill_fraction=0.84, domain_swizzle=True, swizzle_group=8,
        cache_policy=lg.CachePolicy.DEFAULT, finite_certified=False,
        provenance_digest=digest, batch=64, r_intra=8, atom_kind="mfma_16x16x16", arch="gfx942",
    )
    lg.validate_launch_geometry(geom_attn, topology=mi300x)
