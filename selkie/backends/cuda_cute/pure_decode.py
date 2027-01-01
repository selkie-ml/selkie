"""NVRTC decode specializations. All pointers, including scratch, are graph arguments."""

from dataclasses import dataclass, replace

from . import pure_wave48
from .w69b_stream import KV_HELPERS, check_policy

BATCHES = (1, 4, 16, 64)
AWQ_MODES = ("baseline", "fp32_hoist", "h2_w", "h2", "h2_row", "mma")
EPILOGUES = ("qkv", "gate_up_swiglu", "residual")
DEFAULT_PROFILE = "p4"
GROUPED_THREADS = 128
TC_GQA_WARPS = (1, 2, 4)
TC_GQA_G_TIERS = (4, 8, 16)
TC_GQA_TOKS_PER_WARP = 16
TC_GQA_SMEM_PER_WARP = 16384  # 2 buffers * (K+V) * 16 toks * 16 uint4 * 16B
TC_GQA_PART_FLOATS = 132
TC_GQA_STATIC_SMEM_LIMIT = 49152
TC_GQA_MIN_TOKS_PER_SPLIT = 64
TC_GQA_MAX_SPLITS = 32
TC_GQA_SPLIT_CANDIDATES = (1, 2, 4, 8, 16, 32)
TC_GQA_KERNELS = tuple(
    f"attention_decode_gqa_tc_swz_w{w}_g{g}"
    for w in TC_GQA_WARPS
    for g in TC_GQA_G_TIERS
) + ("merge_log2_fast",)
BF16_FUSION_KERNELS = ("qknorm_rope_kv_append_qkv", "swiglu_concat_vec8", "swiglu_concat")


def tc_gqa_smem_bytes(warps):
    if warps not in TC_GQA_WARPS:
        raise ValueError(f"unsupported TC GQA warp count {warps!r}")
    return TC_GQA_SMEM_PER_WARP * warps


def tc_gqa_kernel_name(warps, g_rows):
    if warps not in TC_GQA_WARPS or g_rows not in TC_GQA_G_TIERS:
        raise ValueError(f"unsupported TC GQA kernel specialization w={warps}, g={g_rows}")
    return f"attention_decode_gqa_tc_swz_w{warps}_g{g_rows}"


def tc_gqa_g_tier(group_size):
    if group_size <= 4:
        return 4
    if group_size <= 8:
        return 8
    return 16


def tc_gqa_active_splits(seq_len, splits):
    """Exact mirror of device tc_active_splits(len, splits)."""
    if seq_len <= 0 or splits <= 0:
        return 0
    return min(seq_len, min(splits, max(1, (seq_len + TC_GQA_MIN_TOKS_PER_SPLIT - 1) // TC_GQA_MIN_TOKS_PER_SPLIT)))


def select_tc_gqa_plan(
    *,
    compute_major,
    sm_count,
    max_smem_per_block,
    max_smem_per_sm,
    batch,
    h_kv,
    group_size,
    head_dim,
    seq_len,
    regs_per_sm=65536,
    max_warps_per_sm=32,
    live_blk_per_sm=None,
    splits_override=None,
    hbm_gbs=None,
):
    """Analytically select (warps, g_rows, splits) for attention_decode_gqa_tc_swz.

    Uses only hardware limits and tensor geometry (zero per-GPU lookup tables).
    Returns None when the GPU or geometry must fall back to a generic kernel.
    """
    if (compute_major < 8 or head_dim != 128 or not (1 <= group_size <= 16)
            or sm_count <= 0 or batch <= 0 or h_kv <= 0 or seq_len <= 0
            or max_smem_per_block < TC_GQA_SMEM_PER_WARP or max_smem_per_sm < TC_GQA_SMEM_PER_WARP):
        return None
    import math
    g_rows = tc_gqa_g_tier(group_size)
    # Conservative register estimates for occupancy when live driver query is absent.
    est_regs = 152 if g_rows <= 8 else 196
    regs_alloc = ((est_regs + 7) // 8) * 8

    warps_info = {}
    for w in TC_GQA_WARPS:
        smem = tc_gqa_smem_bytes(w)
        if smem > max_smem_per_block:
            continue
        dyn = smem if smem > TC_GQA_STATIC_SMEM_LIMIT else 0
        if live_blk_per_sm is not None and w in live_blk_per_sm:
            bps = int(live_blk_per_sm[w])
            if bps <= 0:
                continue
        else:
            by_smem = max_smem_per_sm // smem
            by_reg = regs_per_sm // (w * 32 * regs_alloc) if regs_per_sm > 0 else 1
            by_thr = max_warps_per_sm // w if max_warps_per_sm > 0 else 1
            bps = max(1, min(by_smem, by_reg, by_thr))
        warps_info[w] = (bps, smem, dyn)
    if not warps_info:
        return None

    n0 = batch * h_kv
    max_warps_avail = max(bps * w for w, (bps, _, _) in warps_info.items())
    # HBM latency saturates around ~7-8 active warps/SM on modern GPUs.
    target_warps_per_sm = min(max_warps_avail, 8)
    s_cap = min(TC_GQA_MAX_SPLITS, max(1, (seq_len + TC_GQA_MIN_TOKS_PER_SPLIT - 1) // TC_GQA_MIN_TOKS_PER_SPLIT))
    if splits_override is not None:
        if splits_override < 1:
            raise ValueError("splits_override must be positive")
        candidates = (int(splits_override),)
    else:
        candidates = tuple(s for s in TC_GQA_SPLIT_CANDIDATES if s <= s_cap) or (1,)

    # Dimensionless transfer model (normalized to DRAM time = 1 when hbm_gbs is None).
    bw_gbs = float(hbm_gbs) if (hbm_gbs is not None and hbm_gbs > 0) else 900.0
    kv_bytes = batch * h_kv * seq_len * head_dim * 2 * 2
    dram_us = kv_bytes / (bw_gbs * 1e9) * 1e6
    partial_bytes = batch * h_kv * group_size * TC_GQA_PART_FLOATS * 4
    w_sat = 2.2

    best = None
    for w, (bps, smem, dyn) in warps_info.items():
        c_wave = sm_count * bps
        toks_per_iter = TC_GQA_TOKS_PER_WARP * w
        for s in candidates:
            if splits_override is None and s > 1:
                toks_per_split = (seq_len + s - 1) // s
                if toks_per_split < max(32, toks_per_iter):
                    continue
                # Avoid splitting when single-CTA-per-KV already hits target warp saturation.
                if n0 * w >= sm_count * target_warps_per_sm:
                    continue
            n_cta = n0 * s
            waves = math.ceil(n_cta / c_wave)
            avg_blk_per_sm = n_cta / (waves * sm_count)
            warps_per_sm = min(bps * w, avg_blk_per_sm * w)
            bw_eff = 1.0 - math.exp(-warps_per_sm / w_sat)
            wave_eff = n_cta / (n_cta + 0.5 * (waves * c_wave - n_cta)) if waves > 1 else 1.0
            read_us = dram_us / (max(0.05, bw_eff) * wave_eff)
            # Launch + partial round-trip cost for split-K merge.
            merge_us = (4.5 + 2.0 * (s * partial_bytes) / (bw_gbs * 1e9) * 1e6) if s > 1 else 0.0
            # Small multi-warp barrier / smem reduction cost.
            cta_us = (2.5 + 0.12 * w + (0.6 if w > 1 else 0.0)) * waves
            toks_per_split = (seq_len + s - 1) // s
            sync_us = (0.0 if w == 1 else (0.08 * (w - 1))) * math.ceil(toks_per_split / toks_per_iter) * (waves / max(1, bps))
            cost = read_us + merge_us + cta_us + sync_us
            # Tie-break toward fewer splits (zero merge), then lower dynamic smem.
            rank = (cost, s, dyn > 0, w)
            if best is None or rank < best[0]:
                best = (rank, dict(
                    kernel=tc_gqa_kernel_name(w, g_rows),
                    merge_kernel="merge_log2_fast",
                    warps=w,
                    threads=w * 32,
                    g_rows=g_rows,
                    splits=s,
                    smem_bytes=smem,
                    dynamic_smem=dyn,
                    blk_per_sm=bps,
                    grid=n_cta,
                    estimated_us=cost,
                ))
    if best is None:
        w, (bps, smem, dyn) = next(iter(warps_info.items()))
        s = int(splits_override) if splits_override is not None else 1
        return dict(
            kernel=tc_gqa_kernel_name(w, g_rows),
            merge_kernel="merge_log2_fast",
            warps=w,
            threads=w * 32,
            g_rows=g_rows,
            splits=s,
            smem_bytes=smem,
            dynamic_smem=dyn,
            blk_per_sm=bps,
            grid=n0 * s,
            estimated_us=0.0,
        )
    return best[1]


@dataclass(frozen=True)
class Profile:
    vec_w: bool = False
    grouped_attn: bool = False
    fused_gate_up: bool = False
    wide_b64: int = 0
    b4_h2w_opt: bool = False
    b4_geo: tuple | None = None
    b16_geo: tuple | None = None
    b64_geo: tuple | None = None
    direct_mma: bool = False
    fused_b64: bool = False
    fused_tiles: tuple[int, ...] = ()

    def separate_gate_up(self, mode, tile):
        fused = tile in self.fused_tiles or self.fused_gate_up or (tile == 64 and self.fused_b64)
        return mode is not None and tile > 1 and not (mode == "mma" and fused)


PROFILES = {
    "p3": Profile(),
    # Vector loads, grouped attention, fusion, B64 layout, lean B4.
    "s_grp": Profile(False, True, False, 0, True),
    "s_fused": Profile(False, False, True, 0, True),
    "s_grp_fused": Profile(False, True, True, 0, True),
    "s_wm1_fused": Profile(False, True, True, 1281, True),
    "s_wm1_nogrp": Profile(False, False, True, 1281, True),
    "s_wm1_nf": Profile(False, True, False, 1281, True),
    "s_wm2_fused": Profile(False, True, True, 128, True),
    "v_grp": Profile(True, True, False, 0, True),
    "v_grp_fused": Profile(True, True, True, 0, True),
    "v_wm1_fused": Profile(True, True, True, 1281, True),
    "v_wm1_nogrp": Profile(True, False, True, 1281, True),
    "v_wm2_fused": Profile(True, True, True, 128, True),
    # Pass 4 zero-shuffle direct_mma winners (verified on live B300 MIG & L4, local_bytes=0).
    "p4": Profile(False, True, False, 0, False, b4_geo=(8, 2, 1, 1), b16_geo=(8, 2, 1, 1),
                  b64_geo=(8, 1, 2, 1), direct_mma=True, fused_b64=True),
    "p4_l4": Profile(False, False, False, 0, False, b4_geo=(4, 1, 2, 1), b16_geo=(4, 2, 1, 1),
                     b64_geo=(8, 2, 1, 1), direct_mma=True, fused_b64=False),
}
PROFILES["p4_wm1"] = PROFILES["v_wm1_fused"]
# Split-K fuses the activation in the mandatory reduction. Direct writes
# retain the corresponding device's legacy fusion policy. The co-compiled
# B64 fallback also stages just one group to stay within 34,816 bytes.
for _profile, _base in (("p48_mig", "p4"), ("p48_l4", "p4_l4")):
    PROFILES[_profile] = replace(PROFILES[_base], b64_geo=(8, 1, 1, 1), fused_tiles=tuple(
        b for b in pure_wave48.EXTENDED_BATCHES
        if pure_wave48.dispatch(_profile, b, "gate_up_swiglu").split_k > 1))


def device_profile(major, minor):
    return "p4_l4" if (major, minor) == (8, 9) else DEFAULT_PROFILE


def profile_config(profile):
    if profile not in PROFILES:
        raise ValueError(f"unknown kernel profile {profile!r}")
    return PROFILES[profile]


def linear_name(mode, epilogue, tile):
    prefix = ("awq_panel_gemv" if tile == 1 else "awq_panel_gemm") if mode else "gemv"
    return f"{prefix}_{epilogue}" + (f"_{mode}" if mode else "") + (f"_b{tile}" if tile > 1 else "")


def _variants(profile):
    config = profile_config(profile)
    for tile in BATCHES:
        for mode in (None, *AWQ_MODES):
            # Larger batches reuse the existing dense and SIMT tiles.
            if (not mode and tile > 4) or (tile == 64 and mode != "mma") or (tile == 1 and mode == "mma"):
                continue
            for epilogue in EPILOGUES:
                if epilogue == "gate_up_swiglu" and config.separate_gate_up(mode, tile):
                    epilogue = "gate_up"
                yield linear_name(mode, epilogue, tile), tile, mode, epilogue
    if profile in pure_wave48.DEVICES.values():
        yield linear_name("h2_w", "gate_up", 1), 1, "h2_w", "gate_up"
        for epilogue in ("qkv", "gate_up", "residual"):
            yield linear_name("h2_w", epilogue, 2), 2, "h2_w", epilogue


def kernel_names(profile):
    cfg = profile_config(profile)
    extra = (("attention_decode_grouped",) if cfg.grouped_attn else ()) + (
        ("repack_pair_to_mma",) if cfg.direct_mma else ()
    )
    if profile in pure_wave48.DEVICES.values():
        extra += ("rmsnorm", *pure_wave48.kernel_names(profile))
    return ("embed_lookup_batch", "angles_batch", "rmsnorm_fast", "qknorm_rope_kv_append", "attention_decode_fast",
            "merge_fast", "argmax_fast", "argmax_finish", "gemv_batch_b4", "gemv_batch_b16",
            "gemv_batch_tail", *TC_GQA_KERNELS, *BF16_FUSION_KERNELS,
            *extra, *(name for name, *_ in _variants(profile)))


KERNELS = kernel_names("p3")


def head_geometry(batch):
    """Return the logits kernel, CTA tiles per column and final ABI argument."""
    if batch % 16 == 0:
        return "gemv_batch_b16", batch // 16, batch // 16
    if batch % 4 == 0:
        return "gemv_batch_b4", batch // 4, batch // 4
    return "gemv_batch_tail", (batch + 3) // 4, batch


def mma_geometry(batch, epilogue):
    """Warps per CTA, eight-column tiles per warp, G128 groups per stage."""
    if batch == 64:
        return 8, 1, 1
    if batch == 4:
        return 4, (2 if epilogue == "gate_up" else 1), 2
    return 4, 2, (2 if epilogue == "gate_up" else 1)


def mma_geometry_2d(batch, epilogue, profile=DEFAULT_PROFILE):
    """Return WARPS, NT, KG, WARP_M. Each CTA covers WARPS / WARP_M column tiles."""
    cfg = profile_config(profile)
    if batch == 4 and cfg.b4_geo is not None:
        return cfg.b4_geo
    if batch == 16 and cfg.b16_geo is not None:
        return cfg.b16_geo
    if batch == 64 and cfg.b64_geo is not None:
        return cfg.b64_geo
    wide = cfg.wide_b64
    if batch == 64 and wide:
        wm, nt = {128: (2, 4), 1281: (1, 2)}[wide]
        return 8, nt, 1, wm
    op = "gate_up" if epilogue == "gate_up_swiglu" else epilogue
    return (*mma_geometry(batch, op), 1)


def _projection_sources(pair_packed, profile="p3"):
    # Instantiate named entry points so profiles identify both math and fusion.
    config = profile_config(profile)
    for name, tile, mode, epilogue in _variants(profile):
        if mode == "mma":
            warps, nt, kg, wm = mma_geometry_2d(tile, epilogue, profile)
            blocks = ",2" if tile == 64 and (config.wide_b64 or config.b64_geo or epilogue == "gate_up_swiglu") else ""
            bounds = f"__launch_bounds__({warps*32}{blocks}) "
            extra = f",{wm},{str(config.vec_w).lower()}" if config.vec_w or wm != 1 else ""
            project = f"project_mma<{tile},{epilogue.upper()},{warps},{nt},{kg}{extra}>"
        else:
            math = mode.upper() if mode else "DENSE"
            bounds = ""
            if mode == "h2_w" and tile > 1 and pair_packed and (tile == 4 or epilogue != "qkv"):
                if tile == 4 and config.b4_h2w_opt:
                    bounds = "__launch_bounds__(128,8) "
                else:
                    bounds = f"__launch_bounds__(128,{5 if tile == 4 else 4}) "
            project = f"project<{tile},{math},{epilogue.upper()}>"
        yield name, (f'extern "C" __global__ void {bounds}{name}(PROJECTION_ARGS) {{\n'
                     f'    {project}(PROJECTION_INPUTS);\n}}')


def source(bf16, pair_packed=False, profile=DEFAULT_PROFILE, *, cache_policy: str = "default"):
    cache_policy = check_policy(cache_policy)
    stream = cache_policy != "default"
    config = profile_config(profile)
    kernels = (code for _, code in _projection_sources(pair_packed, profile))
    flags = (f"#define IS_BF16 {int(bf16)}\n#define B4_H2W_OPT {int(config.b4_h2w_opt)}\n"
             f"#define DIRECT_MMA {int(config.direct_mma)}\n"
             f"#define WIDE_B64 {int(bool(config.wide_b64 or config.b64_geo))}\n"
             f"#define GROUPED_THREADS {GROUPED_THREADS}\n")
    weight = _LOAD + _DOT + _PROJECTION + _MMA_PTX + _MMA
    if cache_policy == "stream_cs":
        weight = weight.replace("ld.global.cs.nc.", "ld.global.cs.")
    kv = (_POINTWISE + _BF16_FUSION + _ATTENTION + _tc_gqa(stream)
          + (_GROUPED if config.grouped_attn else ""))
    if stream:
        kv = KV_HELPERS + kv.replace("keys[i], v=values[i]",
                                      "load_streaming(keys+i), v=load_streaming(values+i)")
        kv = kv.replace("(key ? keys : q)[dst]=a;",
                        "if(key) store_streaming(keys+dst,a); else q[dst]=a;")
        for value in ("v[src]", "qkv[b*row_u4+(H+KV+(h-H))*16+lane]"):
            kv = kv.replace(f"values[dst]={value};", f"store_streaming(values+dst,{value});")
    return (flags + weight + "\n".join(kernels) + kv
            + (_REPACK_DIRECT_MMA if config.direct_mma else "")
            + (pure_wave48.source(profile) if profile in pure_wave48.DEVICES.values() else ""))


def _tc_gqa(stream):
    if not stream:
        return _TC_GQA
    # No cp.async.cs exists. Keep the double buffer and its warp/CTA barriers.
    start = _TC_GQA.index('asm volatile("cp.async.cg.shared.global')
    end = _TC_GQA.index('    };', start)
    stage = """dk[dst_idx] = bytes ? load_streaming(keys+src) : uint4{};
            dv[dst_idx] = bytes ? load_streaming(values+src) : uint4{};
        }
"""
    tail = _TC_GQA[end:].replace('asm volatile("cp.async.wait_group 0;" ::: "memory");', '')
    return _TC_GQA[:start] + stage + tail


def tc_gqa_source(bf16, *, cache_policy: str = "default"):
    """Standalone NVRTC source for attention_decode_gqa_tc_swz_* and merge_log2_fast."""
    header = (
        "#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n"
        f"#define IS_BF16 {int(bf16)}\n"
        f"using B = {'__nv_bfloat16' if bf16 else '__half'};\n"
        "struct SoftmaxPart { float num[128], peak, mass, pad[2]; };\n"
    )
    cache_policy = check_policy(cache_policy)
    stream = cache_policy != "default"
    return header + (KV_HELPERS if stream else "") + _tc_gqa(stream)


_LOAD = r"""
__device__ __forceinline__ uint4 stream_weight(const uint4* p) {
    uint4 v;
    asm("ld.global.cs.nc.v4.u32 {%0,%1,%2,%3},[%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ __half2 half_bits(unsigned bits) {
    return *reinterpret_cast<__half2*>(&bits);
}
__device__ __forceinline__ __half2 biased_digits(unsigned word) {
    unsigned bits;
    asm("lop3.b32 %0,%1,0x000f000f,0x64006400,0xea;" : "=r"(bits) : "r"(word));
    return half_bits(bits);
}
__device__ __forceinline__ float2 pair_float(const uint4& a, int i) {
#if IS_BF16
    return __bfloat1622float2(((const __nv_bfloat162*)&a)[i]);
#else
    return __half22float2(((const __half2*)&a)[i]);
#endif
}
"""

_DOT = r"""
enum Math { DENSE, BASELINE, FP32_HOIST, H2_W, H2, H2_ROW };
struct Matrix {
    const uint4* w;
    const unsigned* zeros;
    const uint2* scales;
    const B* bias;
};

__device__ __forceinline__ float horizontal(__half2 v) {
    float2 a=__half22float2(v);
    return a.x+a.y;
}

template<int BM>
__device__ __forceinline__ void dense_dot(const uint4 (&a)[BM], uint4 words, float (&s)[BM][1]) {
    #pragma unroll
    for(int i=0;i<4;++i) {
        float2 w=pair_float(words,i);
        #pragma unroll
        for(int m=0;m<BM;++m) {
            float2 x=pair_float(a[m],i);
            s[m][0]=fmaf(x.y,w.y,fmaf(x.x,w.x,s[m][0]));
        }
    }
}

template<int BM, int MODE>
__device__ __forceinline__ void panel_word(const uint4 (&a)[BM], uint4 words, unsigned zero,
        uint2 scales, float (&sum)[BM][4], __half2 (&acc)[BM][4],
        float (&dot)[BM][4], float (&sx)[BM]) {
    if constexpr(MODE==BASELINE || MODE==FP32_HOIST) {
        #pragma unroll
        for(int c=0;c<8;++c) {
            float v[BM];
            #pragma unroll
            for(int m=0;m<BM;++m) {
                v[m]=float(((B*)&a[m])[c]);
                sx[m]+=v[m];
            }
            #pragma unroll
            for(int r=0;r<4;++r) {
                unsigned word=((unsigned*)&words)[r]>>(4*awq_nibble(c));
                float q=MODE==BASELINE ?
                    q4_digit(word,(zero>>(8*r))&15)*float(((B*)&scales)[r]) : q4_digit(word);
                #pragma unroll
                for(int m=0;m<BM;++m) {
                    if constexpr(MODE==BASELINE) sum[m][r]=fmaf(v[m],q,sum[m][r]);
                    else dot[m][r]=fmaf(v[m],q,dot[m][r]);
                }
            }
        }
    } else {
        #pragma unroll
        for(int c=0;c<4;++c) {
            __half2 v[BM];
            #pragma unroll
            for(int m=0;m<BM;++m) {
#if AWQ_PAIR
                v[m]=((const __half2*)&a[m])[c];
#else
                const __half* h=(const __half*)&a[m];
                v[m]=__halves2half2(h[c],h[c+4]);
#endif
            }
            #pragma unroll
            for(int r=0;r<4;++r) {
                unsigned z=(zero>>(8*r))&15;
                __half2 d=__hsub2(biased_digits(((unsigned*)&words)[r]>>(4*c)),
                                 half_bits(0x64006400u+z*0x10001u));
                #pragma unroll
                for(int m=0;m<BM;++m) acc[m][r]=__hfma2(v[m],d,acc[m][r]);
            }
        }
    }
}

// With G128, XOR reductions replicate each group's dot across its half warp.
// Only one cross-half addition is needed at the end of the K loop.
template<int BM, int MODE>
__device__ __forceinline__ void flush_group(unsigned zero, uint2 scales, float (&sum)[BM][4],
        __half2 (&acc)[BM][4], float (&dot)[BM][4], float (&sx)[BM]) {
    constexpr unsigned mask=0xffffffffu;
    #pragma unroll
    for(int m=0;m<BM;++m) {
        if constexpr(MODE==FP32_HOIST && AWQ_GROUP==128) {
            #pragma unroll
            for(int i=8;i;i>>=1) sx[m]+=__shfl_xor_sync(mask,sx[m],i);
        }
        #pragma unroll
        for(int r=0;r<4;++r) {
            float v;
            if constexpr(MODE==FP32_HOIST) {
                v=dot[m][r];
                if constexpr(AWQ_GROUP==128) {
                    #pragma unroll
                    for(int i=8;i;i>>=1) v+=__shfl_xor_sync(mask,v,i);
                }
                v=fmaf(-float((zero>>(8*r))&15),sx[m],v);
            } else {
                __half2 h=acc[m][r];
                if constexpr(MODE==H2) {
                    #pragma unroll
                    for(int i=8;i;i>>=1) {
                        unsigned bits=*(unsigned*)&h;
                        h=__hadd2(h,half_bits(__shfl_xor_sync(mask,bits,i)));
                    }
                }
                v=horizontal(h);
            }
            sum[m][r]=fmaf(float(((B*)&scales)[r]),v,sum[m][r]);
        }
    }
}

template<int BM, int MODE, int P=1>
__device__ __forceinline__ void multiply(const uint4* x, const Matrix (&mat)[P], int p, int K,
        int split, int splits, float (&sum)[P][BM][MODE==DENSE ? 1 : 4], int rows=BM) {
    constexpr bool c4=MODE==H2_W;
    constexpr int chunks=c4 ? 4 : (MODE==H2_ROW ? 16 : 1);
    constexpr bool group_reduce=MODE==H2 || (MODE==FP32_HOIST && AWQ_GROUP==128);
    int lane=threadIdx.x&31, cols=K>>3;
#if B4_H2W_OPT && AWQ_PAIR
    constexpr bool lean=c4 && BM==4 && P==1;
#else
    constexpr bool lean=false;
#endif
    // Bank-parallel FP32 sums leave registers for the half2 dot products.
    constexpr bool shared=lean || (BM==16 && MODE!=BASELINE && MODE!=DENSE);
    __shared__ volatile float running[shared ? BM*4 : 1][128];
    if constexpr(shared) {
        #pragma unroll
        for(int i=0;i<BM*4;++i) running[i][threadIdx.x]=0.f;
    }
    // Pad a final half warp with zero activations so the shuffle mask stays
    // constant even for an odd number of groups. Other modes need no padding.
    constexpr int outer_unroll=MODE==DENSE && BM==1 ? 2 : 1;
    #pragma unroll outer_unroll
    for(int base=split*32*chunks;base<cols;base+=32*splits*chunks) {
        // Eight G128 groups per warp, four lanes per group. Each load spans
        // two full sectors, then advances by four words within the same group.
        int j=base+(c4 ? (lane>>2)*16+(lane&3) : lane*chunks);
        bool valid=j<cols;
        if constexpr(group_reduce) j=valid ? j : 0;
        else if(!valid) break;
        int g=p*(K/AWQ_GROUP)+j/((AWQ_GROUP+7)/8);
        unsigned zero[P];
        uint2 scales[P];
        __half2 acc[P][BM][4];
        float dot[P][BM][4]={}, sx[P][BM]={};
        if constexpr(MODE!=DENSE) {
            #pragma unroll
            for(int i=0;i<P;++i) {
                zero[i]=mat[i].zeros[g];
                scales[i]=mat[i].scales[g];
                #pragma unroll
                for(int m=0;m<BM;++m)
                    for(int r=0;r<4;++r) acc[i][m][r]=half_bits(0u);
            }
        }
        constexpr int unroll=BM>1 ? 1 : (c4 ? 4 : 2);
        #pragma unroll unroll
        for(int chunk=0;chunk<chunks;++chunk) {
            int u=chunk*(c4 ? 4 : 1);
            if constexpr(lean) {
                // Keep one pair per batch row live and reuse each digit
                // across all four rows. Both chunk and pair loops stay rolled.
                uint4 words=stream_weight(mat[0].w+size_t(p)*cols+j+u);
                #pragma unroll 1
                for(int c=0;c<4;++c) {
                    __half2 d[4];
                    #pragma unroll
                    for(int r=0;r<4;++r) {
                        unsigned z=(zero[0]>>(8*r))&15;
                        d[r]=__hsub2(biased_digits(((unsigned*)&words)[r]>>(4*c)),
                                     half_bits(0x64006400u+z*0x10001u));
                    }
                    #pragma unroll
                    for(int m=0;m<BM;++m) {
                        __half2 v=((const __half2*)(x+m*cols+j+u))[c];
                        #pragma unroll
                        for(int r=0;r<4;++r) acc[0][m][r]=__hfma2(v,d[r],acc[0][m][r]);
                    }
                }
                continue;
            }
            uint4 a[BM];
            #pragma unroll
            for(int m=0;m<BM;++m)
                a[m]=valid && m<rows ? x[m*cols+j+u] : uint4{};
            // Gate and up share the same loaded activation tile.
            #pragma unroll
            for(int i=0;i<P;++i) {
                uint4 words=stream_weight(mat[i].w+size_t(p)*cols+j+u);
                if constexpr(MODE==DENSE) dense_dot(a,words,sum[i]);
                else panel_word<BM,MODE>(a,words,zero[i],scales[i],sum[i],acc[i],dot[i],sx[i]);
            }
        }
        if constexpr(MODE!=DENSE && MODE!=BASELINE) {
            #pragma unroll
            for(int i=0;i<P;++i) {
                if constexpr(shared) {
                    #pragma unroll
                    for(int m=0;m<BM;++m)
                        for(int r=0;r<4;++r) sum[i][m][r]=running[4*m+r][threadIdx.x];
                }
                flush_group<BM,MODE>(zero[i],scales[i],sum[i],acc[i],dot[i],sx[i]);
                if constexpr(shared) {
                    #pragma unroll
                    for(int m=0;m<BM;++m)
                        for(int r=0;r<4;++r) running[4*m+r][threadIdx.x]=sum[i][m][r];
                }
            }
        }
    }
    #pragma unroll
    for(int i=0;i<P;++i) {
        #pragma unroll
        for(int m=0;m<BM;++m) {
            #pragma unroll
            for(int r=0;r<(MODE==DENSE ? 1 : 4);++r) {
                float& v=sum[i][m][r];
                if constexpr(shared) v=running[4*m+r][threadIdx.x];
                if constexpr(group_reduce) v+=__shfl_xor_sync(0xffffffff,v,16);
                else v=warp_sum(v);
            }
        }
    }
}
"""

_PROJECTION = r"""
enum Epilogue { QKV, GATE_UP_SWIGLU, GATE_UP, RESIDUAL };
#define MATRIX_ARGS(i) const uint4* w##i, const unsigned* z##i, const uint2* s##i, const B* b##i
#define PROJECTION_ARGS const uint4* x, MATRIX_ARGS(0), MATRIX_ARGS(1), MATRIX_ARGS(2), \
    B* y0, B* y1, B* y2, int N, int K, int KV, int tiles, int splits
#define PROJECTION_INPUTS x,{w0,z0,s0,b0},{w1,z1,s1,b1},{w2,z2,s2,b2},y0,y1,y2,N,K,KV,tiles,splits

__device__ __forceinline__ float biased(float v, const B* bias, int i) {
    return bias ? float(B(float(B(v))+float(bias[i]))) : float(B(v));
}

template<int BM, int MODE, int OP>
__device__ __forceinline__ void project(const uint4* x, Matrix a, Matrix b, Matrix c,
        B* out, B* k, B* v, int N, int K, int KV, int tiles, int splits) {
    constexpr int R=MODE==DENSE ? 1 : 4;
#if B4_H2W_OPT && AWQ_PAIR
    // Larger h2_w batches use the B16 entry point. No B4 tile offset
    // needs to remain live through the dot loop.
    if constexpr(BM==4 && MODE==H2_W) tiles=1;
#endif
    int tile=blockIdx.x%tiles, warp=threadIdx.x/32, lane=threadIdx.x&31;
    int p=(blockIdx.x/tiles)*(blockDim.x/32)+warp;
    int split=0;
    if constexpr(OP==QKV) {
        if(p>=N/R) {
            p-=N/R;
            bool value=p>=(KV/R)*splits;
            if(value) p-=(KV/R)*splits;
            a=value ? c : b;
            out=value ? v : k;
            split=p%splits;
            p/=splits;
            N=KV;
        } else splits=1;
    } else splits=1;
    if constexpr(OP==GATE_UP) {
        if(p>=N/R) {
            p-=N/R;
            a=b;
            out=k;
        }
    }
    if(p>=N/R) return;
    x+=tile*BM*(K/8);
    constexpr int P=OP==GATE_UP_SWIGLU ? 2 : 1;
    Matrix mat[P];
    mat[0]=a;
    if constexpr(P==2) mat[1]=b;
    float sums[P][BM][R]={};
    multiply<BM,MODE,P>(x,mat,p,K,split,splits,sums);
    auto& sum=sums[0];
    if constexpr(OP==QKV && MODE!=DENSE) {
        // Split only complete CTAs of KV panels. All their warps reach the barrier.
        if(splits>1) {
            __shared__ float partial[4][BM][R];
            if(!lane) {
                #pragma unroll
                for(int m=0;m<BM;++m)
                    for(int r=0;r<R;++r) partial[warp][m][r]=sum[m][r];
            }
            __syncthreads();
            if(split) return;
            #pragma unroll
            for(int m=0;m<BM;++m)
                for(int r=0;r<R;++r)
                    for(int i=1;i<splits;++i) sum[m][r]+=partial[warp+i][m][r];
        }
    }
    if(lane) return;
    #pragma unroll
    for(int m=0;m<BM;++m) {
        #pragma unroll
        for(int r=0;r<R;++r) {
            int i=p*R+r, dst=(tile*BM+m)*N+i;
            float y=sum[m][r];
            if constexpr(OP==RESIDUAL)
                out[dst]=B(float(out[dst])+(float(B(y))+(a.bias ? float(a.bias[i]) : 0.f)));
            else if constexpr(OP==GATE_UP_SWIGLU) {
                float g=biased(y,a.bias,i);
                out[dst]=B((g/(1.f+expf(-g)))*biased(sums[P-1][m][r],b.bias,i));
            } else out[dst]=B(biased(y,a.bias,i));
        }
    }
}

template<int BM>
__device__ __forceinline__ void head_batch(const uint4* x, const uint4* w, float* logits,
                                           int N, int K, int tiles, int batch=0) {
    int tile=blockIdx.x%tiles, p=(blockIdx.x/tiles)*4+threadIdx.x/32;
    if(p>=N) return;
    float s[1][BM][1]={};
    Matrix mat[1]={{w,nullptr,nullptr,nullptr}};
    int rows=batch ? min(BM,batch-tile*BM) : BM;
    multiply<BM,DENSE>(x+tile*BM*(K/8),mat,p,K,0,1,s,rows);
    if(!(threadIdx.x&31)) {
        #pragma unroll
        for(int m=0;m<BM;++m) if(m<rows) logits[(tile*BM+m)*N+p]=s[0][m][0];
    }
}
#define HEAD_KERNEL(bm) extern "C" __global__ void gemv_batch_b##bm( \
    const uint4* x, const uint4* w, float* logits, int N, int K, int tiles) { \
    head_batch<bm>(x,w,logits,N,K,tiles); }
HEAD_KERNEL(4)
HEAD_KERNEL(16)
extern "C" __global__ void gemv_batch_tail(const uint4* x, const uint4* w, float* logits,
                                           int N, int K, int batch) {
    head_batch<4>(x,w,logits,N,K,(batch+3)/4,batch);
}
"""

_MMA_PTX = r"""
__device__ __forceinline__ unsigned stream_word(const unsigned* p) {
    unsigned v;
    asm volatile("ld.global.cs.nc.u32 %0,[%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(float (&d)[4],
        unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm volatile("trap;");
#endif
}
"""

_MMA = r"""
// Pad X by one uint4 per row for four consecutive banks per lane group.
template<int BM, int WARPS, int KG>
__device__ __forceinline__ void stage_x(uint4* dst, const uint4* x, int groups, int base) {
    #pragma unroll
    for(int i=threadIdx.x;i<KG*BM*16;i+=WARPS*32) {
        int g=base+i/(BM*16);
        if(KG>1 && g>=groups) continue;
        uint4* to=dst+(i/16)*17+i%16;
        const uint4* from=x+((i/16)%BM*groups+g)*16+i%16;
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                     :: "r"((unsigned)__cvta_generic_to_shared(to)), "l"(from) : "memory");
#else
        *to=*from;
#endif
    }
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

struct MmaWeight {
    unsigned words[4], zero, scale;
};

// Exchange the component whose index bit differs from the lane's row bit.
__device__ __forceinline__ void transpose_pair(unsigned& lo, unsigned& hi, bool high, int delta) {
    unsigned other=__shfl_xor_sync(0xffffffffu,high ? lo : hi,delta);
    if(high) lo=other;
    else hi=other;
}

template<bool VEC_W>
__device__ __forceinline__ MmaWeight issue_mma_weight(Matrix a, int col, int N, int g, int groups) {
    MmaWeight w={};
    // Both predicates are warp-uniform, including the final N and KG tiles.
    if(col<N && g<groups) {
        int lane=threadIdx.x%32, row=lane/4, pair=lane%4;
        int panel=col/4, idx=(panel+row/4)*groups+g;
#if DIRECT_MMA
        uint4 v=stream_weight(a.w+size_t((col/8)*groups+g)*32+lane);
        w.words[0]=v.x; w.words[1]=v.y; w.words[2]=v.z; w.words[3]=v.w;
#else
        if constexpr(VEC_W) {
            uint4 v=stream_weight(a.w+size_t(idx)*16+(lane&15));
            w.words[0]=v.x; w.words[1]=v.y; w.words[2]=v.z; w.words[3]=v.w;
        } else {
            const unsigned* p=(const unsigned*)(a.w+size_t(idx)*16+pair)+row%4;
            #pragma unroll
            for(int c=0;c<4;++c) w.words[c]=stream_word(p+16*c);
        }
#endif
        w.zero=(a.zeros[idx]>>(8*(row%4)))&15;
        // D's two columns follow the lane pair, not the B fragment's row.
        w.scale=((const unsigned*)a.scales)[2*((panel+pair/2)*groups+g)+pair%2];
    }
    return w;
}

template<bool VEC_W>
__device__ __forceinline__ void transpose_mma_weight(MmaWeight& w) {
#if !DIRECT_MMA
    if constexpr(VEC_W) {
        // Every lane participates, including tail warps with zero-filled
        // fragments. Exchange row bits without changing the low pair bits.
        int row=threadIdx.x/4;
        transpose_pair(w.words[0],w.words[1],row&1,4);
        transpose_pair(w.words[2],w.words[3],row&1,4);
        transpose_pair(w.words[0],w.words[2],row&2,8);
        transpose_pair(w.words[1],w.words[3],row&2,8);
    }
#endif
}

template<int BM, int NT, int MT, bool VEC_W, class Word=unsigned, bool WIDE=false>
__device__ __forceinline__ void mma_group(const uint4* x, MmaWeight* w,
                                          float (*sum)[MT][4]) {
    int lane=threadIdx.x%32, row=lane/4, pair=lane%4;
    __half2 zero[NT];
    float2 scale[NT];
    float acc[NT][MT][4]={};
    #pragma unroll
    for(int t=0;t<NT;++t) {
        transpose_mma_weight<VEC_W>(w[t]);
        zero[t]=half_bits(0x64006400u+w[t].zero*0x10001u);
        scale[t]=__half22float2(half_bits(w[t].scale));
    }
    // Wide CTAs keep a second fragment in flight. Unroll half a group
    // and rotate words after each pair of steps to avoid dynamic indexing.
#if WIDE_B64
    constexpr int steps=WIDE ? 4 : 8;
    #pragma unroll steps
#else
    // Preserve the original unroll directive for the Pass 3 control.
    #pragma unroll
#endif
    for(int step=0;step<8;++step) {
        unsigned b0[NT], b1[NT];
        #pragma unroll
        for(int t=0;t<NT;++t) {
            unsigned word=w[t].words[WIDE ? 0 : step/2];
            if constexpr(WIDE) {
                if(step&1) {
                    w[t].words[0]=w[t].words[1];
                    w[t].words[1]=w[t].words[2];
                    w[t].words[2]=w[t].words[3];
                }
            }
#if DIRECT_MMA
            int sh=(step&1)*8;
            __half2 l=__hsub2(biased_digits(word>>sh),zero[t]);
            __half2 h=__hsub2(biased_digits(word>>(sh+4)),zero[t]);
#else
            // Broadcast chunks 2*step and 2*step+1 within the same row.
            int src=row*4+(step*2)%4;
            unsigned lo=__shfl_sync(0xffffffffu,word,src);
            unsigned hi=__shfl_sync(0xffffffffu,word,src+1);
            __half2 l=__hsub2(biased_digits(lo>>(4*pair)),zero[t]);
            __half2 h=__hsub2(biased_digits(hi>>(4*pair)),zero[t]);
#endif
            b0[t]=*(unsigned*)&l;
            b1[t]=*(unsigned*)&h;
        }
        #pragma unroll
        for(int m=0;m<MT;++m) {
            int r=m*16+row, u=r*68+step*8+pair;
            const Word* ax=(const Word*)x;
            unsigned a0=r<BM ? ax[u] : 0, a2=r<BM ? ax[u+4] : 0;
            unsigned a1=0, a3=0;
            if constexpr(BM>=16) {
                a1=ax[u+8*68];
                a3=ax[u+8*68+4];
            }
            #pragma unroll
            for(int t=0;t<NT;++t)
                mma_m16n8k16_f32_f16(acc[t][m],a0,a1,a2,a3,b0[t],b1[t]);
        }
    }
    #pragma unroll
    for(int t=0;t<NT;++t) {
        #pragma unroll
        for(int m=0;m<MT;++m) {
            #pragma unroll
            for(int i=0;i<4;++i)
                sum[t][m][i]=fmaf(acc[t][m][i],i%2 ? scale[t].y : scale[t].x,sum[t][m][i]);
        }
    }
}

template<int BM, int OP, int WARPS, int NT, int STAGE_GROUPS, int WARP_M=1, bool VEC_W=false>
__device__ __forceinline__ void project_mma(const uint4* x, Matrix a, Matrix b, Matrix c,
        B* out, B* k, B* v, int N, int K, int KV, int tiles, int splits) {
    // The generic p4 B64 double buffer takes 68 KiB for two groups.
    // Keep the same CTA and output tile under the 48 KiB static limit.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
    constexpr int KG=BM==64 ? 1 : STAGE_GROUPS;
#else
    constexpr int KG=STAGE_GROUPS;
#endif
    constexpr int WARP_N=WARPS/WARP_M, MT=(BM+15)/16/WARP_M, W=NT*8;
    static_assert(WARP_N*WARP_M==WARPS && MT*WARP_M==(BM+15)/16);
    constexpr bool fused=OP==GATE_UP_SWIGLU;
    constexpr bool wide=NT>1 && NT*MT>2;
    constexpr bool single=fused || wide;
    __shared__ uint4 xs[2][KG*BM*17];
    int lane=threadIdx.x%32, row=lane/4, pair=lane%4;
    int warp=threadIdx.x/32;
    int warp_m=WARP_M==1 ? 0 : warp/WARP_N, warp_n=WARP_M==1 ? warp : warp%WARP_N;
    int p=blockIdx.x*WARP_N+warp_n, count=(N+W-1)/W;
    if constexpr(OP==QKV) {
        if(p>=count) {
            p-=count;
            int kv_count=(KV+W-1)/W;
            bool value=p>=kv_count;
            if(value) p-=kv_count;
            a=value ? c : b;
            out=value ? v : k;
            N=KV;
        }
    } else if constexpr(OP==GATE_UP) {
        if(p>=count) {
            p-=count;
            a=b;
            out=k;
        }
    }
    // Even tail warps must stage X and reach every CTA barrier.
    int col=p*W, groups=K/128;
    float sum[NT][MT][4]={}, up[fused ? NT : 1][MT][4]={};
    // Keep the Pass 3 stage pipeline for narrow, separate projections.
    // Fused and wide projections look ahead by just one fragment.
    MmaWeight pipe[KG][NT], next;
    stage_x<BM,WARPS,KG>(xs[0],x,groups,0);
    if constexpr(single) {
        next=issue_mma_weight<VEC_W>(a,col,N,0,groups);
    } else {
        #pragma unroll
        for(int s=0;s<KG;++s) {
            #pragma unroll
            for(int t=0;t<NT;++t) pipe[s][t]=issue_mma_weight<VEC_W>(a,col+8*t,N,s,groups);
        }
    }
    #pragma unroll 1
    for(int base=0;base<groups;base+=KG) {
        int buf=(base/KG)&1;
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        __syncthreads();
        if(base+KG<groups) stage_x<BM,WARPS,KG>(xs[buf^1],x,groups,base+KG);
        #pragma unroll
        for(int s=0;s<KG;++s) {
            if(KG>1 && base+s>=groups) continue;
            if constexpr(single) {
                const uint4* tile=xs[buf]+(s*BM+warp_m*MT*16)*17;
                // Issue up before consuming gate, then the following gate
                // before consuming up. Wrapping t advances one G128 group.
                #pragma unroll
                for(int t=0;t<NT;++t) {
                    MmaWeight cur=next;
                    if constexpr(fused) {
                        next=issue_mma_weight<VEC_W>(b,col+8*t,N,base+s,groups);
                        mma_group<BM,1,MT,VEC_W,volatile unsigned,wide>(tile,&cur,sum+t);
                        cur=next;
                    }
                    int next_t=(t+1)%NT, next_g=base+s+(t+1)/NT;
                    next=issue_mma_weight<VEC_W>(a,col+8*next_t,N,next_g,groups);
                    mma_group<BM,1,MT,VEC_W,volatile unsigned,wide>(tile,&cur,(fused ? up : sum)+t);
                }
            } else {
                MmaWeight current[NT];
                #pragma unroll
                for(int t=0;t<NT;++t) {
                    current[t]=pipe[s][t];
                    pipe[s][t]=issue_mma_weight<VEC_W>(a,col+8*t,N,base+s+KG,groups);
                }
                static_assert(WARP_M==1);
                mma_group<BM,NT,MT,VEC_W>(xs[buf]+s*BM*17,current,sum);
            }
        }
    }
    #pragma unroll
    for(int t=0;t<NT;++t) {
        if(col+8*t>=N) continue;
        #pragma unroll
        for(int m=0;m<MT;++m) {
            #pragma unroll
            for(int i=0;i<4;++i) {
                int r=(warp_m*MT+m)*16+row+8*(i/2), n=col+8*t+2*pair+i%2;
                if(r>=BM) continue;
                int dst=r*N+n;
                float y=sum[t][m][i];
                if constexpr(OP==RESIDUAL)
                    out[dst]=B(float(out[dst])+(float(B(y))+(a.bias ? float(a.bias[n]) : 0.f)));
                else if constexpr(fused) {
                    float g=biased(y,a.bias,n);
                    out[dst]=B((g/(1.f+expf(-g)))*biased(up[t][m][i],b.bias,n));
                } else out[dst]=B(biased(y,a.bias,n));
            }
        }
    }
}
"""

_POINTWISE = r"""
extern "C" __global__ void embed_lookup_batch(const uint4* w, const int* slot, uint4* x,
                                               int count, int cols) {
    int i=tid();
    if(i<count) x[i]=w[size_t(slot[2*(i/cols)])*cols+i%cols];
}
extern "C" __global__ void angles_batch(const float* freq, const int* slot, float2* table, int count) {
    int i=tid();
    if(i<count) {
        float phase=float(slot[2*(i/(D/2))+1])*freq[i%(D/2)];
        sincosf(phase,&table[i].y,&table[i].x);
    }
}
extern "C" __global__ void rmsnorm_fast(const uint4* x, const uint4* w, uint4* y, int d, float eps) {
    __shared__ float partial[8];
    int t=threadIdx.x, base=blockIdx.x*(d/8);
    float sum=0;
    for(int j=t;j<d/8;j+=256) {
        uint4 v=x[base+j];
        #pragma unroll
        for(int i=0;i<8;++i) {
            float a=float(((B*)&v)[i]);
            sum=fmaf(a,a,sum);
        }
    }
    sum=warp_sum(sum);
    if(!(t&31)) partial[t/32]=sum;
    __syncthreads();
    if(t<32) {
        float var=warp_sum(t<8 ? partial[t] : 0.f);
        if(!t) partial[0]=rsqrtf(var/d+eps);
    }
    __syncthreads();
    for(int j=t;j<d/8;j+=256) {
        uint4 v=x[base+j], g=w[j];
        #pragma unroll
        for(int i=0;i<8;++i)
            ((B*)&v)[i]=B(float(((B*)&v)[i])*partial[0]*float(((B*)&g)[i]));
        y[base+j]=v;
    }
}

// Each half warp handles one D=128 head. The two halves exchange values
// after rounding the normalized vector to storage precision, as in prefill.
__device__ __forceinline__ float sum16(float v) {
    const unsigned mask=0xffffu<<(threadIdx.x&16);
    #pragma unroll
    for(int i=8;i;i>>=1) v+=__shfl_xor_sync(mask,v,i,16);
    return v;
}
extern "C" __global__ void qknorm_rope_kv_append(uint4* q, const uint4* k, const uint4* v,
        uint4* keys, uint4* values, const float2* table, const int* slot,
        const uint4* qw, const uint4* kw, int H, int KV, int cap, float eps) {
    int b=blockIdx.x/(H+KV), h=blockIdx.x%(H+KV), lane=threadIdx.x;
    bool key=h>=H;
    int src=(key ? b*KV+h-H : b*H+h)*16+lane;
    size_t dst=key ? ((size_t(b)*KV+h-H)*cap+slot[2*b+1])*16+lane : src;
    uint4 a=key ? k[src] : q[src];
    if(key) values[dst]=v[src];
    const uint4* weight=key ? kw : qw;
    if(weight) {
        uint4 g=weight[lane];
        float ss=0.f;
        #pragma unroll
        for(int j=0;j<8;++j) {
            float f=float(((B*)&a)[j]);
            ss=fmaf(f,f,ss);
        }
        float scale=rsqrtf(sum16(ss)/128.f+eps);
        #pragma unroll
        for(int j=0;j<8;++j)
            ((B*)&a)[j]=B(float(((B*)&a)[j])*scale*float(((B*)&g)[j]));
    }
    #pragma unroll
    for(int j=0;j<8;++j) {
        float2 cs=table[b*64+(lane&7)*8+j];
        float a0=float(((B*)&a)[j]), a1=__shfl_xor_sync(0xffff,a0,8,16);
        float x=__fmul_rn(a0,cs.x), y=__fmul_rn(a1,cs.y);
        ((B*)&a)[j]=B(lane<8 ? __fsub_rn(x,y) : __fadd_rn(y,x));
    }
    (key ? keys : q)[dst]=a;
}

struct Candidate { float value; int index; };
__device__ __forceinline__ void take(Candidate& a, float v, int i) {
    if(v>a.value || (v==a.value && i<a.index)) a={v,i};
}
__device__ __forceinline__ Candidate best_warp(Candidate a) {
    #pragma unroll
    for(int i=16;i;i>>=1) take(a,__shfl_xor_sync(~0u,a.value,i),__shfl_xor_sync(~0u,a.index,i));
    return a;
}
__device__ __forceinline__ Candidate best_block(Candidate a) {
    __shared__ Candidate best[8];
    int t=threadIdx.x;
    a=best_warp(a);
    if(!(t&31)) best[t/32]=a;
    __syncthreads();
    if(t<32) a=best_warp(best[t&7]);
    return a;
}
extern "C" __global__ void argmax_fast(const float* logits, Candidate* partial, int n, int stride) {
    int b=blockIdx.x/64, t=threadIdx.x, i=(blockIdx.x%64)*256+t;
    const float* x=logits+size_t(b)*stride;
    // Tokenizer vocabularies need not be multiples of four.
    int lead=min(n,int((0-size_t(x)/sizeof(float))&3));
    Candidate best={x[0],0};
    if(i<lead) take(best,x[i],i);
    for(int j=lead+i*4;j<n;j+=64*256*4) {
        if(j+3<n) {
            float4 v=*(const float4*)(x+j);
            take(best,v.x,j);
            take(best,v.y,j+1);
            take(best,v.z,j+2);
            take(best,v.w,j+3);
        } else for(int k=j;k<n;++k) take(best,x[k],k);
    }
    best=best_block(best);
    if(!t) partial[blockIdx.x]=best;
}
extern "C" __global__ void argmax_finish(const Candidate* partial, int* token) {
    Candidate best=best_block(partial[blockIdx.x*64+(threadIdx.x&63)]);
    if(!threadIdx.x) token[blockIdx.x]=best.index;
}
"""

_ATTENTION = r"""
// 16 lanes per token, 16 independent streams per CTA. The reduction across
// streams stays in shared memory unless the context needs more than one CTA.
struct SoftmaxPart { float num[128], peak, mass, pad[2]; };

__device__ __forceinline__ void combine(const SoftmaxPart* in, int count, int lane,
                                         SoftmaxPart* part, uint4* out) {
    const unsigned mask=0xffffu<<(threadIdx.x&16);
    float peak=-3.402823466e38f, mass=0.f, num[8]={};
    for(int s=lane;s<count;s+=16) peak=fmaxf(peak,in[s].peak);
    #pragma unroll
    for(int i=8;i;i>>=1) peak=fmaxf(peak,__shfl_xor_sync(mask,peak,i,16));
    for(int base=0;base<count;base+=16) {
        int idx=base+lane;
        float weight=0.f;
        if(idx<count) {
            weight=expf(in[idx].peak-peak);
            mass=fmaf(weight,in[idx].mass,mass);
        }
        for(int s=0;s<min(16,count-base);++s) {
            float w=__shfl_sync(mask,weight,s,16);
            #pragma unroll
            for(int j=0;j<8;++j) num[j]=fmaf(in[base+s].num[lane*8+j],w,num[j]);
        }
    }
    mass=sum16(mass);
    if(part) {
        if(!lane) { part->peak=peak; part->mass=mass; }
        #pragma unroll
        for(int j=0;j<8;++j) part->num[lane*8+j]=num[j];
    } else {
        uint4 y;
        #pragma unroll
        for(int j=0;j<8;++j) ((B*)&y)[j]=B(num[j]/mass);
        out[lane]=y;
    }
}
extern "C" __global__ void attention_decode_fast(const uint4* q, const uint4* keys,
        const uint4* values, const int* slot, uint4* out, SoftmaxPart* parts,
        int H, int KV, int cap, int splits) {
    __shared__ SoftmaxPart tmp[16];
    int head=blockIdx.x/splits, b=head/H, h=head%H, s=blockIdx.x%splits;
    int len=slot[2*b+1]+1, active=min(len,splits);
    if(s>=active) return;
    int start=int((long long)s*len/active), end=int((long long)(s+1)*len/active);
    int row=threadIdx.x/16, lane=threadIdx.x%16;
    size_t base=(size_t(b)*KV+h/(H/KV))*cap;
    uint4 query=q[head*16+lane];
    float peak=-3.402823466e38f, mass=0.f, num[8]={};
    for(int t=start+row;t<end;t+=16) {
        size_t i=(base+t)*16+lane;
        uint4 k=keys[i], v=values[i];
        float dot=0.f;
        #pragma unroll
        for(int j=0;j<8;++j) dot=fmaf(float(((B*)&query)[j]),float(((B*)&k)[j]),dot);
        float score=sum16(dot)*rsqrtf(128.f);
        float next=fmaxf(peak,score);
        float a=expf(peak-next), w=expf(score-next);
        mass=fmaf(mass,a,w);
        #pragma unroll
        for(int j=0;j<8;++j) num[j]=fmaf(num[j],a,float(((B*)&v)[j])*w);
        peak=next;
    }
    if(!lane) { tmp[row].peak=peak; tmp[row].mass=mass; }
    #pragma unroll
    for(int j=0;j<8;++j) tmp[row].num[lane*8+j]=num[j];
    __syncthreads();
    if(!row) combine(tmp,min(16,end-start),lane,splits>1 ? parts+blockIdx.x : nullptr,out+head*16);
}
extern "C" __global__ void merge_fast(const SoftmaxPart* parts, const int* slot, uint4* out,
                                      int H, int splits) {
    int h=blockIdx.x;
    combine(parts+h*splits,min(slot[2*(h/H)+1]+1,splits),threadIdx.x,nullptr,out+h*16);
}
"""

_GROUPED = r"""
extern "C" __global__ void attention_decode_grouped(const uint4* q, const uint4* keys,
        const uint4* values, const int* slot, uint4* out, SoftmaxPart* parts,
        int H, int KV, int cap, int splits) {
    constexpr int SUBWARPS=GROUPED_THREADS/16;
    __shared__ SoftmaxPart tmp[SUBWARPS];
    int G=H/KV, tiles=(G+3)/4, tile=blockIdx.x/splits, s=blockIdx.x%splits;
    int kv=tile/tiles, b=kv/KV, g0=4*(tile%tiles), count=min(4,G-g0);
    int head=kv*G+g0, len=slot[2*b+1]+1, active=min(len,splits);
    if(s>=active) return;
    int start=int((long long)s*len/active), end=int((long long)(s+1)*len/active);
    int row=threadIdx.x/16, lane=threadIdx.x%16;
    uint4 query[4];
    float peak[4], mass[4]={}, num[4][8]={};
    #pragma unroll
    for(int gi=0;gi<4;++gi) {
        if(gi<count) query[gi]=q[(head+gi)*16+lane];
        peak[gi]=-3.402823466e38f;
    }
    for(int t=start+row;t<end;t+=SUBWARPS) {
        size_t i=(size_t(kv)*cap+t)*16+lane;
        uint4 k=keys[i], v=values[i];
        #pragma unroll
        for(int gi=0;gi<4;++gi) {
            if(gi>=count) continue;
            float dot=0.f;
            #pragma unroll
            for(int j=0;j<4;++j) {
                float2 a=pair_float(query[gi],j), x=pair_float(k,j);
                dot=fmaf(a.y,x.y,fmaf(a.x,x.x,dot));
            }
            float score=sum16(dot)*rsqrtf(128.f);
            float next=fmaxf(peak[gi],score);
            float a=expf(peak[gi]-next), w=expf(score-next);
            mass[gi]=fmaf(mass[gi],a,w);
            #pragma unroll
            for(int j=0;j<8;++j) num[gi][j]=fmaf(num[gi][j],a,float(((B*)&v)[j])*w);
            peak[gi]=next;
        }
    }
    // Reuse one reduction buffer. All lanes finish reading it before reuse.
    #pragma unroll
    for(int gi=0;gi<4;++gi) {
        if(gi>=count) continue;
        if(gi) __syncthreads();
        if(!lane) { tmp[row].peak=peak[gi]; tmp[row].mass=mass[gi]; }
        #pragma unroll
        for(int j=0;j<8;++j) tmp[row].num[lane*8+j]=num[gi][j];
        __syncthreads();
        int h=head+gi;
        if(!row) combine(tmp,min(SUBWARPS,end-start),lane,
                         splits>1 ? parts+h*splits+s : nullptr,out+h*16);
    }
}
"""

_REPACK_DIRECT_MMA = r"""
extern "C" __global__ void repack_pair_to_mma(const uint4* src, uint4* dst, int N, int groups) {
    int tid_i=blockIdx.x*blockDim.x+threadIdx.x;
    int tiles=N/8;
    if(tid_i>=tiles*groups*32) return;
    int lane=tid_i&31, tg=tid_i>>5;
    int tile=tg/groups, g=tg%groups;
    int row=lane>>2, pair=lane&3;
    int panel=tile*2+(row>>2), r=row&3;
    const uint4* base=src+size_t(panel*groups+g)*16;
    unsigned out[4]={};
    #pragma unroll
    for(int c=0;c<4;++c) {
        #pragma unroll
        for(int j=0;j<4;++j) {
            unsigned w=((const unsigned*)(base+4*c+j))[r];
            unsigned lo=(w>>(4*pair))&15u;
            unsigned hi=(w>>(4*(pair+4)))&15u;
            out[c]|=(lo<<(4*j))|(hi<<(16+4*j));
        }
    }
    dst[tid_i]=make_uint4(out[0],out[1],out[2],out[3]);
}
"""

_BF16_FUSION = r"""
// Fused QKNorm + RoPE + KV cache append reading packed [Q, K, V] rows directly.
extern "C" __global__ void qknorm_rope_kv_append_qkv(const uint4* qkv, uint4* q,
        uint4* keys, uint4* values, const float2* table, const int* slot,
        const uint4* qw, const uint4* kw, int H, int KV, int cap, float eps) {
    int b=blockIdx.x/(H+KV), h=blockIdx.x%(H+KV), lane=threadIdx.x;
    bool key=h>=H;
    int row_u4=(H+2*KV)*16;
    int qkv_src=b*row_u4+(key ? H+(h-H) : h)*16+lane;
    size_t dst=key ? ((size_t(b)*KV+h-H)*cap+slot[2*b+1])*16+lane : size_t(b*H+h)*16+lane;
    uint4 a=qkv[qkv_src];
    if(key) values[dst]=qkv[b*row_u4+(H+KV+(h-H))*16+lane];
    const uint4* weight=key ? kw : qw;
    if(weight) {
        uint4 g=weight[lane];
        float ss=0.f;
        #pragma unroll
        for(int j=0;j<8;++j) {
            float f=float(((B*)&a)[j]);
            ss=fmaf(f,f,ss);
        }
        float scale=rsqrtf(sum16(ss)/128.f+eps);
        #pragma unroll
        for(int j=0;j<8;++j)
            ((B*)&a)[j]=B(float(((B*)&a)[j])*scale*float(((B*)&g)[j]));
    }
    #pragma unroll
    for(int j=0;j<8;++j) {
        float2 cs=table[b*64+(lane&7)*8+j];
        float a0=float(((B*)&a)[j]), a1=__shfl_xor_sync(0xffff,a0,8,16);
        float x=__fmul_rn(a0,cs.x), y=__fmul_rn(a1,cs.y);
        ((B*)&a)[j]=B(lane<8 ? __fsub_rn(x,y) : __fadd_rn(y,x));
    }
    (key ? keys : q)[dst]=a;
}

extern "C" __global__ void swiglu_concat_vec8(const B* gu, B* out, int B_dim, int I_vec8) {
    int idx=tid();
    int total=B_dim*I_vec8;
    if(idx>=total) return;
    int b=idx/I_vec8, j=idx-b*I_vec8;
    const uint4* g_ptr=reinterpret_cast<const uint4*>(gu)+size_t(b)*(2*I_vec8)+j;
    uint4 gv=*g_ptr, uv=*(g_ptr+I_vec8), ov;
    #pragma unroll
    for(int k=0;k<8;++k) {
        float g=float(reinterpret_cast<const B*>(&gv)[k]);
        float u=float(reinterpret_cast<const B*>(&uv)[k]);
        reinterpret_cast<B*>(&ov)[k]=B((g/(1.f+expf(-g)))*u);
    }
    reinterpret_cast<uint4*>(out)[idx]=ov;
}

extern "C" __global__ void swiglu_concat(const B* gu, B* out, int B_dim, int I_dim) {
    int idx=tid();
    int total=B_dim*I_dim;
    if(idx>=total) return;
    int b=idx/I_dim, j=idx-b*I_dim;
    size_t off=size_t(b)*(2*size_t(I_dim))+j;
    float g=float(gu[off]), u=float(gu[off+I_dim]);
    out[idx]=B((g/(1.f+expf(-g)))*u);
}
"""

_TC_GQA = r"""
constexpr float TC_SCALE_LOG2 = 0.08838834764831845f * 1.4426950408889634f;
constexpr float TC_NEG_INF = -3.402823466e38f;

__device__ __forceinline__ int tc_active_splits(int len, int splits) {
    if (len <= 0 || splits <= 0) return 0;
    int by_len = max(1, (len + 63) / 64);
    return min(len, min(splits, by_len));
}

__device__ __forceinline__ float tc_fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ unsigned tc_pack2(float a, float b) {
    unsigned res;
#if IS_BF16
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(res) : "f"(a), "f"(b));
#else
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(res) : "f"(a), "f"(b));
#endif
    return res;
}

__device__ __forceinline__ void tc_mma_m16n8k16(
    float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1
) {
#if __CUDA_ARCH__ >= 800
#if IS_BF16
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#endif
#else
    asm volatile("trap;");
#endif
}

__device__ __forceinline__ void tc_ldmatrix_x4(unsigned (&r)[4], unsigned addr) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr)
    );
#else
    asm volatile("trap;");
#endif
}

__device__ __forceinline__ void tc_ldmatrix_x4_trans(unsigned (&r)[4], unsigned addr) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr)
    );
#else
    asm volatile("trap;");
#endif
}

// XOR-swizzled double-buffered cp.async.cg + ldmatrix.x4 / ldmatrix.x4.trans
// + mma.m16n8k16.{bf16,f16} GQA Flash-Decode (D=128, G <= 16, local_bytes = 0).
// For WARPS > 1, s_out/s_m/s_l reuse dead smem_k/smem_v after loop exit so total
// shared memory is strictly 16 KiB (w1), 32 KiB (w2), 64 KiB dynamic (w4).
template<int WARPS, int G_ROWS, bool USE_DYN_SMEM>
__device__ __forceinline__ void gqa_tc_swz_impl(
    const uint4* q, const uint4* keys, const uint4* values,
    const int* slot, uint4* out, SoftmaxPart* parts,
    int H, int KV, int cap, int splits
) {
#if __CUDA_ARCH__ >= 800
    static_assert(WARPS == 1 || WARPS == 2 || WARPS == 4);
    static_assert(G_ROWS == 4 || G_ROWS == 8 || G_ROWS == 16);
    constexpr int BLOCK_T = WARPS * 16;
    constexpr int THREADS = WARPS * 32;
    constexpr int BUF_U4 = BLOCK_T * 16;
    constexpr bool HAS_HI = (G_ROWS > 8);

    uint4* smem_k;
    uint4* smem_v;
    if constexpr (USE_DYN_SMEM) {
        extern __shared__ uint4 tc_dyn_smem[];
        smem_k = tc_dyn_smem;
        smem_v = tc_dyn_smem + 2 * BUF_U4;
    } else {
        __shared__ uint4 tc_static_smem[4 * BUF_U4];
        smem_k = tc_static_smem;
        smem_v = tc_static_smem + 2 * BUF_U4;
    }

    int kv = blockIdx.x / splits, s = blockIdx.x % splits, b = kv / KV;
    int raw_len = slot[2 * b + 1];
    int len = (raw_len < 0) ? 0 : min(cap, raw_len + 1);
    int active = tc_active_splits(len, splits);
    if (len <= 0) {
        if (splits == 1) {
            int G = H / KV;
            int lane = threadIdx.x & 31;
            if (lane < 16) {
                for (int g = threadIdx.x >> 5; g < G; g += WARPS) {
                    out[(size_t(kv) * size_t(G) + g) * 16 + lane] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        return;
    }
    if (s >= active) return;
    int span = len / active, extra = len % active;
    int start = s * span + min(s, extra), end = start + span + (s < extra);

    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, tid_q = lane & 3;
    int mat = lane >> 3, r_ld = (mat & 1) * 8 + (lane & 7), c_mat = mat >> 1;
    int G = H / KV;
    size_t head0 = size_t(kv) * size_t(G);

    unsigned q_a0[8], q_a2[8];
    if (gid < G) {
        const unsigned* qp = reinterpret_cast<const unsigned*>(q + (head0 + gid) * 16);
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) { q_a0[ks] = qp[ks * 8 + tid_q]; q_a2[ks] = qp[ks * 8 + tid_q + 4]; }
    } else {
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) { q_a0[ks] = 0u; q_a2[ks] = 0u; }
    }
    unsigned q_a1[HAS_HI ? 8 : 1], q_a3[HAS_HI ? 8 : 1];
    if constexpr (HAS_HI) {
        if (gid + 8 < G) {
            const unsigned* qp = reinterpret_cast<const unsigned*>(q + (head0 + gid + 8) * 16);
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) { q_a1[ks] = qp[ks * 8 + tid_q]; q_a3[ks] = qp[ks * 8 + tid_q + 4]; }
        } else {
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) { q_a1[ks] = 0u; q_a3[ks] = 0u; }
        }
    }

    float O0[16][2] = {};
    float row_m0 = TC_NEG_INF, row_l0 = 0.f;
    float O1[HAS_HI ? 16 : 1][2] = {};
    float row_m1 = TC_NEG_INF, row_l1 = 0.f;
    size_t base = size_t(kv) * size_t(cap) * 16;

    auto stage = [&](int buf, int pos, int rem) {
        uint4* dk = smem_k + buf * BUF_U4;
        uint4* dv = smem_v + buf * BUF_U4;
        #pragma unroll
        for (int i = threadIdx.x; i < BUF_U4; i += THREADS) {
            int tok = i >> 4, col = i & 15;
            int bytes = tok < rem ? 16 : 0;
            size_t src = base + size_t(pos) * 16 + (bytes ? size_t(i) : 0);
            int dst_idx = (tok << 4) | (col ^ (tok & 7));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"((unsigned)__cvta_generic_to_shared(dk + dst_idx)),
                            "l"(keys + src), "r"(bytes) : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"((unsigned)__cvta_generic_to_shared(dv + dst_idx)),
                            "l"(values + src), "r"(bytes) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    stage(0, start, end - start);
    int buf = 0;
    const unsigned gm = 0xfu << (lane & 28);
    for (int t = start; t < end; t += BLOCK_T, buf ^= 1) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        if constexpr (WARPS > 1) __syncthreads();
        else __syncwarp();
        if (t + BLOCK_T < end) stage(buf ^ 1, t + BLOCK_T, end - t - BLOCK_T);

        int w_t = t + warp * 16;
        int valid = end - w_t;
        if (valid > 0) {
            if (valid > 16) valid = 16;
            int row_off = (warp * 16 + r_ld) << 4;
            int xor_k = r_ld & 7;
            const uint4* tk = smem_k + buf * BUF_U4 + row_off;
            const uint4* tv = smem_v + buf * BUF_U4 + row_off;

            float S0[4] = {}, S1[4] = {};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int col = (ks * 2 + c_mat) ^ xor_k;
                unsigned kr[4];
                tc_ldmatrix_x4(kr, (unsigned)__cvta_generic_to_shared(tk + col));
                unsigned a1 = HAS_HI ? q_a1[ks] : 0u;
                unsigned a3 = HAS_HI ? q_a3[ks] : 0u;
                tc_mma_m16n8k16(S0, q_a0[ks], a1, q_a2[ks], a3, kr[0], kr[2]);
                tc_mma_m16n8k16(S1, q_a0[ks], a1, q_a2[ks], a3, kr[1], kr[3]);
            }

            float sc0 = (2 * tid_q + 0 < valid) ? (S0[0] * TC_SCALE_LOG2) : TC_NEG_INF;
            float sc1 = (2 * tid_q + 1 < valid) ? (S0[1] * TC_SCALE_LOG2) : TC_NEG_INF;
            float sc2 = (8 + 2 * tid_q + 0 < valid) ? (S1[0] * TC_SCALE_LOG2) : TC_NEG_INF;
            float sc3 = (8 + 2 * tid_q + 1 < valid) ? (S1[1] * TC_SCALE_LOG2) : TC_NEG_INF;
            float tm0 = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
            tm0 = fmaxf(tm0, __shfl_xor_sync(gm, tm0, 2, 4));
            tm0 = fmaxf(tm0, __shfl_xor_sync(gm, tm0, 1, 4));
            float next_m0 = fmaxf(row_m0, tm0);
            float alpha0 = (row_l0 > 0.f) ? tc_fast_exp2(row_m0 - next_m0) : 0.f;
            float p0 = (2 * tid_q + 0 < valid) ? tc_fast_exp2(sc0 - next_m0) : 0.f;
            float p1 = (2 * tid_q + 1 < valid) ? tc_fast_exp2(sc1 - next_m0) : 0.f;
            float p2 = (8 + 2 * tid_q + 0 < valid) ? tc_fast_exp2(sc2 - next_m0) : 0.f;
            float p3 = (8 + 2 * tid_q + 1 < valid) ? tc_fast_exp2(sc3 - next_m0) : 0.f;
            float tl0 = (p0 + p1) + (p2 + p3);
            tl0 += __shfl_xor_sync(gm, tl0, 2, 4);
            tl0 += __shfl_xor_sync(gm, tl0, 1, 4);
            row_l0 = fmaf(row_l0, alpha0, tl0);
            row_m0 = next_m0;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) { O0[nt][0] *= alpha0; O0[nt][1] *= alpha0; }
            unsigned p_a0 = tc_pack2(p0, p1), p_a2 = tc_pack2(p2, p3);

            unsigned p_a1 = 0u, p_a3 = 0u;
            if constexpr (HAS_HI) {
                float hc0 = (2 * tid_q + 0 < valid) ? (S0[2] * TC_SCALE_LOG2) : TC_NEG_INF;
                float hc1 = (2 * tid_q + 1 < valid) ? (S0[3] * TC_SCALE_LOG2) : TC_NEG_INF;
                float hc2 = (8 + 2 * tid_q + 0 < valid) ? (S1[2] * TC_SCALE_LOG2) : TC_NEG_INF;
                float hc3 = (8 + 2 * tid_q + 1 < valid) ? (S1[3] * TC_SCALE_LOG2) : TC_NEG_INF;
                float tm1 = fmaxf(fmaxf(hc0, hc1), fmaxf(hc2, hc3));
                tm1 = fmaxf(tm1, __shfl_xor_sync(gm, tm1, 2, 4));
                tm1 = fmaxf(tm1, __shfl_xor_sync(gm, tm1, 1, 4));
                float next_m1 = fmaxf(row_m1, tm1);
                float alpha1 = (row_l1 > 0.f) ? tc_fast_exp2(row_m1 - next_m1) : 0.f;
                float q0 = (2 * tid_q + 0 < valid) ? tc_fast_exp2(hc0 - next_m1) : 0.f;
                float q1 = (2 * tid_q + 1 < valid) ? tc_fast_exp2(hc1 - next_m1) : 0.f;
                float q2 = (8 + 2 * tid_q + 0 < valid) ? tc_fast_exp2(hc2 - next_m1) : 0.f;
                float q3 = (8 + 2 * tid_q + 1 < valid) ? tc_fast_exp2(hc3 - next_m1) : 0.f;
                float tl1 = (q0 + q1) + (q2 + q3);
                tl1 += __shfl_xor_sync(gm, tl1, 2, 4);
                tl1 += __shfl_xor_sync(gm, tl1, 1, 4);
                row_l1 = fmaf(row_l1, alpha1, tl1);
                row_m1 = next_m1;
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) { O1[nt][0] *= alpha1; O1[nt][1] *= alpha1; }
                p_a1 = tc_pack2(q0, q1);
                p_a3 = tc_pack2(q2, q3);
            }

            #pragma unroll
            for (int np = 0; np < 8; ++np) {
                int col = (np * 2 + c_mat) ^ xor_k;
                unsigned vr[4];
                tc_ldmatrix_x4_trans(vr, (unsigned)__cvta_generic_to_shared(tv + col));
                float d0[4] = {O0[2 * np][0], O0[2 * np][1], HAS_HI ? O1[2 * np][0] : 0.f, HAS_HI ? O1[2 * np][1] : 0.f};
                float d1[4] = {O0[2 * np + 1][0], O0[2 * np + 1][1], HAS_HI ? O1[2 * np + 1][0] : 0.f, HAS_HI ? O1[2 * np + 1][1] : 0.f};
                tc_mma_m16n8k16(d0, p_a0, p_a1, p_a2, p_a3, vr[0], vr[1]);
                tc_mma_m16n8k16(d1, p_a0, p_a1, p_a2, p_a3, vr[2], vr[3]);
                O0[2 * np][0] = d0[0]; O0[2 * np][1] = d0[1];
                O0[2 * np + 1][0] = d1[0]; O0[2 * np + 1][1] = d1[1];
                if constexpr (HAS_HI) {
                    O1[2 * np][0] = d0[2]; O1[2 * np][1] = d0[3];
                    O1[2 * np + 1][0] = d1[2]; O1[2 * np + 1][1] = d1[3];
                }
            }
        }
        if constexpr (WARPS > 1) __syncthreads();
        else __syncwarp();
    }

    if constexpr (WARPS == 1) {
        if (gid < G) {
            size_t h = head0 + gid;
            if (splits > 1) {
                SoftmaxPart* pt = parts + h * size_t(splits) + s;
                if (tid_q == 0) { pt->peak = row_m0; pt->mass = row_l0; }
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    pt->num[nt * 8 + 2 * tid_q + 0] = O0[nt][0];
                    pt->num[nt * 8 + 2 * tid_q + 1] = O0[nt][1];
                }
            } else {
                float inv = (row_l0 > 0.f) ? (1.f / row_l0) : 0.f;
                B* dst = reinterpret_cast<B*>(out + h * 16);
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    dst[nt * 8 + 2 * tid_q + 0] = B(O0[nt][0] * inv);
                    dst[nt * 8 + 2 * tid_q + 1] = B(O0[nt][1] * inv);
                }
            }
        }
        if constexpr (HAS_HI) {
            if (gid + 8 < G) {
                size_t h = head0 + gid + 8;
                if (splits > 1) {
                    SoftmaxPart* pt = parts + h * size_t(splits) + s;
                    if (tid_q == 0) { pt->peak = row_m1; pt->mass = row_l1; }
                    #pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        pt->num[nt * 8 + 2 * tid_q + 0] = O1[nt][0];
                        pt->num[nt * 8 + 2 * tid_q + 1] = O1[nt][1];
                    }
                } else {
                    float inv = (row_l1 > 0.f) ? (1.f / row_l1) : 0.f;
                    B* dst = reinterpret_cast<B*>(out + h * 16);
                    #pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        dst[nt * 8 + 2 * tid_q + 0] = B(O1[nt][0] * inv);
                        dst[nt * 8 + 2 * tid_q + 1] = B(O1[nt][1] * inv);
                    }
                }
            }
        }
    } else {
        // Reuse smem_k/smem_v after the trailing loop barrier (all cp.async ops finished).
        float* s_out = reinterpret_cast<float*>(smem_k);
        float* s_m = s_out + WARPS * G_ROWS * 128;
        float* s_l = s_m + WARPS * G_ROWS;
        if (gid < G) {
            if (tid_q == 0) { s_m[warp * G_ROWS + gid] = row_m0; s_l[warp * G_ROWS + gid] = row_l0; }
            float* so = s_out + (warp * G_ROWS + gid) * 128;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                so[nt * 8 + 2 * tid_q + 0] = O0[nt][0];
                so[nt * 8 + 2 * tid_q + 1] = O0[nt][1];
            }
        }
        if constexpr (HAS_HI) {
            if (gid + 8 < G) {
                int rg = gid + 8;
                if (tid_q == 0) { s_m[warp * G_ROWS + rg] = row_m1; s_l[warp * G_ROWS + rg] = row_l1; }
                float* so = s_out + (warp * G_ROWS + rg) * 128;
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    so[nt * 8 + 2 * tid_q + 0] = O1[nt][0];
                    so[nt * 8 + 2 * tid_q + 1] = O1[nt][1];
                }
            }
        }
        __syncthreads();
        if (warp == 0) {
            int active_w = min(WARPS, (end - start + 15) / 16);
            for (int g = 0; g < G; ++g) {
                float m = TC_NEG_INF;
                for (int w = 0; w < active_w; ++w) m = fmaxf(m, s_m[w * G_ROWS + g]);
                float l = 0.f, acc[4] = {};
                for (int w = 0; w < active_w; ++w) {
                    float wl = s_l[w * G_ROWS + g];
                    float wt = (wl > 0.f) ? tc_fast_exp2(s_m[w * G_ROWS + g] - m) : 0.f;
                    l = fmaf(wt, wl, l);
                    const float* so = s_out + (w * G_ROWS + g) * 128;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) acc[j] = fmaf(so[lane * 4 + j], wt, acc[j]);
                }
                size_t h = head0 + g;
                if (splits > 1) {
                    SoftmaxPart* pt = parts + h * size_t(splits) + s;
                    if (!lane) { pt->peak = m; pt->mass = l; }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) pt->num[lane * 4 + j] = acc[j];
                } else {
                    float inv = (l > 0.f) ? (1.f / l) : 0.f;
                    B* dst = reinterpret_cast<B*>(out + h * 16);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) dst[lane * 4 + j] = B(acc[j] * inv);
                }
            }
        }
    }
#else
    asm volatile("trap;");
#endif
}

#define DEFINE_TC_GQA(W, G, DYN) \
extern "C" __global__ \
void attention_decode_gqa_tc_swz_w##W##_g##G( \
    const uint4* q, const uint4* k, const uint4* v, const int* sl, uint4* o, SoftmaxPart* p, \
    int H, int KV, int cap, int sp) { \
    gqa_tc_swz_impl<W, G, DYN>(q, k, v, sl, o, p, H, KV, cap, sp); \
}

DEFINE_TC_GQA(1, 4, false)
DEFINE_TC_GQA(1, 8, false)
DEFINE_TC_GQA(1, 16, false)
DEFINE_TC_GQA(2, 4, false)
DEFINE_TC_GQA(2, 8, false)
DEFINE_TC_GQA(2, 16, false)
DEFINE_TC_GQA(4, 4, true)
DEFINE_TC_GQA(4, 8, true)
DEFINE_TC_GQA(4, 16, true)

extern "C" __global__ void merge_log2_fast(const SoftmaxPart* parts, const int* slot, uint4* out, int H, int splits) {
    int h = blockIdx.x, lane = threadIdx.x;
    int len = slot[2 * (h / H) + 1] + 1;
    int count = tc_active_splits(len, splits);
    if (count <= 0) {
        out[size_t(h) * 16 + lane] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const SoftmaxPart* in = parts + size_t(h) * size_t(splits);
    const unsigned mask = 0xffffu << (threadIdx.x & 16);
    float peak = TC_NEG_INF;
    for (int s = lane; s < count; s += 16) peak = fmaxf(peak, in[s].peak);
    #pragma unroll
    for (int i = 8; i; i >>= 1) peak = fmaxf(peak, __shfl_xor_sync(mask, peak, i, 16));
    float mass = 0.f, num[8] = {};
    for (int s = 0; s < count; ++s) {
        float sm = in[s].mass;
        float w = (sm > 0.f) ? tc_fast_exp2(in[s].peak - peak) : 0.f;
        mass = fmaf(w, sm, mass);
        #pragma unroll
        for (int j = 0; j < 8; ++j) num[j] = fmaf(in[s].num[lane * 8 + j], w, num[j]);
    }
    float inv_m = (mass > 0.f) ? (1.f / mass) : 0.f;
    uint4 y;
    #pragma unroll
    for (int j = 0; j < 8; ++j) ((B*)&y)[j] = B(num[j] * inv_m);
    out[size_t(h) * 16 + lane] = y;
}
"""
