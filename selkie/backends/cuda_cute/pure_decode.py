"""NVRTC decode specializations. All pointers, including scratch, are graph arguments."""

from dataclasses import dataclass, replace

from . import pure_wave48

BATCHES = (1, 4, 16, 64)
AWQ_MODES = ("baseline", "fp32_hoist", "h2_w", "h2", "h2_row", "mma")
EPILOGUES = ("qkv", "gate_up_swiglu", "residual")
DEFAULT_PROFILE = "p4"
GROUPED_THREADS = 128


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
            "gemv_batch_tail", *extra, *(name for name, *_ in _variants(profile)))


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


def source(bf16, pair_packed=False, profile=DEFAULT_PROFILE):
    config = profile_config(profile)
    kernels = (code for _, code in _projection_sources(pair_packed, profile))
    flags = (f"#define IS_BF16 {int(bf16)}\n#define B4_H2W_OPT {int(config.b4_h2w_opt)}\n"
             f"#define DIRECT_MMA {int(config.direct_mma)}\n"
             f"#define WIDE_B64 {int(bool(config.wide_b64 or config.b64_geo))}\n"
             f"#define GROUPED_THREADS {GROUPED_THREADS}\n")
    return (flags + _LOAD + _DOT + _PROJECTION + _MMA_PTX + _MMA +
            "\n".join(kernels) + _POINTWISE + _ATTENTION + (_GROUPED if config.grouped_attn else "")
            + (_REPACK_DIRECT_MMA if config.direct_mma else "")
            + (pure_wave48.source(profile) if profile in pure_wave48.DEVICES.values() else ""))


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

template<int BM, int OP, int WARPS, int NT, int KG, int WARP_M=1, bool VEC_W=false>
__device__ __forceinline__ void project_mma(const uint4* x, Matrix a, Matrix b, Matrix c,
        B* out, B* k, B* v, int N, int K, int KV, int tiles, int splits) {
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
