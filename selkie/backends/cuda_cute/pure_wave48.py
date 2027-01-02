"""FP16 G128 projection plans and NVRTC extensions to pure_decode."""

from dataclasses import dataclass, replace
from itertools import product
from math import isfinite

from selkie.lower.batch_regime_solver import (
    BackendCaps, BatchRegimeSolver, KernelCapability, MissingRegimeError, RegimeQuery,
    calibrated_backend_caps, sm103a_mig_caps, sm89_caps,
)

EXTENDED_BATCHES = (1, 2, 3, 4, 6, 8, 12, 16, 32, 64)
DEVICES = {(10, 3, 18): "p48_mig", (8, 9, 58): "p48_l4"}
EPILOGUES = ("qkv", "residual", "gate_up", "gate_up_swiglu")
B4_SPLIT_K_CHOICES = (1, 2, 4)
ATTENTION_SPLITS = (1, 2, 4, 8, 16)
PART_BYTES = 132 * 4
GQA_SMEM_BYTES = 2 * 2 * 16 * 128 * 2 + 8 * PART_BYTES

# (warps, 16-channel tiles per warp, groups per stage, K splits).
# B1 keeps the four-warp pair GEMV. B2 is a challenger on MIG.
_MIG = {
    1: (4, 1, 1, 1), 2: (4, 1, 2, 4), 3: (4, 1, 2, 4), 4: (4, 1, 2, 4),
    6: (4, 1, 2, 4), 8: (8, 1, 2, 4), 12: (4, 1, 2, 4), 16: (4, 1, 2, 4),
    32: (8, 1, 1, 1), 64: (8, 1, 1, 1),
}
_GEOMETRY = {"p48_mig": _MIG, "p48_l4": _MIG | {
    8: (4, 1, 2, 4),
}}
_SPLITS = {
    "p48_mig": dict(zip(EXTENDED_BATCHES, (8, 4, 4, 4, 2, 2, 1, 1, 1, 1))),
    "p48_l4": dict(zip(EXTENDED_BATCHES, (8, 8, 8, 8, 4, 4, 2, 2, 1, 1))),
}


# Default incremental costs for the split-K kernels in a replayed graph.
_TMMA_COSTS = dict(launch_us=0.5, barrier_us=0.3)


def cuda_backend_caps(driver, *, calibrated_profile=None, calibration_fit=None, tmma=False) -> BackendCaps:
    if calibrated_profile is None:
        calibrated_profile = getattr(driver, "calibrated_profile", None)
    if calibration_fit is None:
        calibration_fit = getattr(driver, "calibration_fit", None)
    base = _device_caps(driver)
    if tmma:
        base = replace(base, **_TMMA_COSTS)
    return calibrated_backend_caps(base, calibrated_profile, calibration_fit)


def _device_caps(driver) -> BackendCaps:
    major = getattr(driver, "compute_major", 0)
    sms = getattr(driver, "sm_count", None)
    device = major, getattr(driver, "compute_minor", None), sms
    if device == (10, 3, 18):
        return sm103a_mig_caps()
    if device == (8, 9, 58):
        return sm89_caps()
    base = sm103a_mig_caps() if major >= 10 else sm89_caps()
    try:
        bandwidth = driver.device_telemetry().get("theoretical_dram_gbs")
    except (AttributeError, OSError, RuntimeError, TypeError):
        bandwidth = None
    if type(bandwidth) not in (int, float) or not isfinite(bandwidth) or bandwidth <= 0:
        bandwidth = base.hbm_gbs
    return replace(base, cores=sms if type(sms) is int and sms > 0 else base.cores, hbm_gbs=bandwidth)


def device_profile(driver) -> str | None:
    return DEVICES.get((driver.compute_major, driver.compute_minor, getattr(driver, "sm_count", None)))


def eligible_tmma_abi(cfg, *, bf16, pair_packed) -> bool:
    return (not bf16 and pair_packed and cfg.group_size == 128 and cfg.head_dim == 128
            and cfg.quant_format in ("awq", "compressed_tensors", "gptq")
            and cfg.width % 128 == 0 and (cfg.heads * cfg.head_dim) % 128 == 0
            and (cfg.kv_heads * cfg.head_dim) % 128 == 0
            and (bool(cfg.moe_experts) or cfg.ffn % 128 == 0))


def eligible_gqa_db(cfg) -> bool:
    return not cfg.moe_experts and cfg.head_dim == 128 and cfg.heads == 4 * cfg.kv_heads


def eligible_profile(driver, cfg, *, bf16, pair_packed) -> str | None:
    return device_profile(driver) if eligible_tmma_abi(cfg, bf16=bf16, pair_packed=pair_packed) else None


def tmma_smem_bytes(batch, kg):
    size = 2 * kg * batch * 17 * 16
    assert size <= 34816, "TMMA X staging exceeds the selected shared memory budget"
    return size


def _ceil(n, d):
    return (n + d - 1) // d


@dataclass(frozen=True)
class Wave48Dispatch:
    batch: int
    epilogue: str
    warps: int
    nt_w: int
    kg: int
    split_k: int
    attn_splits: int
    use_tmma: bool
    use_double_buf_gqa: bool
    profile: str

    @property
    def _suffix(self):
        default_sk = _GEOMETRY[self.profile][self.batch][3]
        return "" if self.split_k == default_sk else f"_sk{self.split_k}"

    @property
    def name(self):
        if not self.use_tmma:
            return f"awq_panel_gemv_{self.epilogue}_h2_w"
        return f"tmma_{self.epilogue}_b{self.batch}{self._suffix}"

    @property
    def reduction(self):
        if self.split_k == 1:
            return None
        return f"tmma_splitk_reduce_{self.epilogue}_b{self.batch}{self._suffix}"

    def widths(self, n, kv):
        if self.epilogue == "qkv":
            return n, kv, kv
        if self.epilogue == "gate_up" or (self.epilogue == "gate_up_swiglu" and self.split_k > 1):
            return n, n
        return (n,)

    def grid(self, n, kv=0):
        width = 16*self.nt_w if self.use_tmma else 4
        count = sum(_ceil(w, width) for w in self.widths(n, kv))
        return _ceil(count, self.warps)*self.split_k, self.warps*32

    def partial_bytes(self, n, kv=0):
        return 4*self.batch*self.split_k*sum(self.widths(n, kv)) if self.reduction else 0

    def reduce_grid(self, n, kv=0):
        cols = n if self.epilogue == "gate_up_swiglu" else sum(self.widths(n, kv))
        return _ceil(cols*self.batch, 256), 256

    def attention(self, heads, kv_heads):
        if self.use_double_buf_gqa:
            return "attention_decode_gqa_db", self.batch*kv_heads*self.attn_splits, 128
        return "attention_decode_fast", self.batch*heads*self.attn_splits, 256

    def attention_bytes(self, heads):
        return PART_BYTES*self.batch*heads*self.attn_splits if self.attn_splits > 1 else 0


def dispatch(profile, batch, epilogue, attn_splits_override=None, *, split_k=None):
    if profile not in _GEOMETRY or batch not in EXTENDED_BATCHES or epilogue not in EPILOGUES:
        raise ValueError("unsupported Wave 48 dispatch")
    overrides = attn_splits_override or {}
    if any(type(b) is not int or type(s) is not int or b not in EXTENDED_BATCHES or s not in ATTENTION_SPLITS
           for b, s in overrides.items()):
        raise ValueError("invalid attention split override")
    splits = overrides.get(batch, _SPLITS[profile][batch])
    geom = _GEOMETRY[profile][batch]
    if split_k is not None:
        if batch != 4 or type(split_k) is not int or split_k not in B4_SPLIT_K_CHOICES:
            raise ValueError("unsupported Wave 48 split-K override")
        # Dual fused gate_up_swiglu at sk=1 uses kg=1 so both gate and up weight
        # pipes fit in 2 TmmaWeight structs (matching kg=2 single-matrix registers).
        kg = 1 if (epilogue == "gate_up_swiglu" and split_k == 1) else geom[2]
        geom = (geom[0], geom[1], kg, split_k)
    if batch > 1:
        tmma_smem_bytes(batch, geom[2])
    return Wave48Dispatch(batch, epilogue, *geom, splits, batch > 1, batch > 1, profile)


def solve_dense_mode(driver, batch: int, n_dims: tuple[int, ...], k: int) -> str:
    """Use BatchRegimeSolver to select SIMT GEMV ('h2_w') vs Tensor MMA ('mma')."""
    caps = cuda_backend_caps(driver)
    try:
        plan = BatchRegimeSolver(caps).solve(RegimeQuery("dense_proj", batch, n_dims, k, "awq_u4"))
    except MissingRegimeError:
        return "mma" if batch > 1 else "h2_w"
    return "h2_w" if plan.runs[0].engine_family == "simt_vec" else "mma"


def solve_dispatch(profile, batch, epilogue, n, k, kv=0, attn_splits_override=None, *, caps=None) -> Wave48Dispatch:
    if batch != 4:
        return dispatch(profile, batch, epilogue, attn_splits_override)
    if caps is None:
        caps = replace(sm103a_mig_caps() if profile == "p48_mig" else sm89_caps(), **_TMMA_COSTS)
    unsplit = KernelCapability("tmma_sk1", ("dense_proj",), "tensor_mma", (4,), (64,), (128, 256), (1,),
                               n_align=16, k_align=128, supports_dual=True, supports_qkv=True,
                               barriers_per_k_group=1)
    split = replace(unsplit, symbol="tmma_sk", supports_dual=False,
                    split_k_choices=(2,) if (profile == "p48_mig" and k <= 4096) else (2, 4))
    # Model two resident CTAs per SM.
    tmma_caps = replace(caps, cores=caps.cores * 2, kernels=(unsplit, split))
    if epilogue == "qkv":
        widths = (n, kv, kv)
    elif epilogue in ("gate_up", "gate_up_swiglu"):
        widths = (n, n)
    else:
        widths = (n,)
    try:
        plan = BatchRegimeSolver(tmma_caps).solve(RegimeQuery("dense_proj", 4, widths, k, "awq_u4"))
        sk = plan.runs[0].split_k
    except MissingRegimeError:
        sk = 1
    return dispatch(profile, batch, epilogue, attn_splits_override, split_k=sk)


def _entries(profile):
    yield "attention_decode_gqa_db", _GQA
    for batch in EXTENDED_BATCHES[1:]:
        for op, sk in product(EPILOGUES, B4_SPLIT_K_CHOICES if batch == 4 else (None,)):
            plan = dispatch(profile, batch, op, split_k=sk)
            params = f"{batch},{op.upper()},{plan.warps},{plan.nt_w},{plan.kg},{plan.split_k}"
            yield plan.name, (
                f'extern "C" __global__ __launch_bounds__({plan.warps*32}) void {plan.name}(TMMA_ARGS) {{\n'
                f'    tmma_smem_impl<{params}>(TMMA_INPUTS);\n}}')
            if plan.reduction:
                yield plan.reduction, (
                    f'extern "C" __global__ void {plan.reduction}(TMMA_ARGS) {{\n'
                    f'    tmma_reduce<{batch},{op.upper()},{plan.split_k}>(TMMA_INPUTS);\n}}')


def kernel_names(profile):
    return tuple(name for name, _ in _entries(profile))


def source(profile):
    return _TMMA + "\n".join(code for _, code in _entries(profile))


_TMMA = r"""
#define TMMA_ARGS const uint4* x, MATRIX_ARGS(0), MATRIX_ARGS(1), MATRIX_ARGS(2), \
    B* y0, B* y1, B* y2, float* partial, int N, int K, int KV
#define TMMA_INPUTS x,{w0,z0,s0,b0},{w1,z1,s1,b1},{w2,z2,s2,b2},y0,y1,y2,partial,N,K,KV

// The two N8 halves are separated by groups*32 uint4s in repack_pair_to_mma.
// Zeros and scales stay in their original [N/4,groups,4] panels.
struct TmmaWeight {
    uint4 lo, hi;
    __half2 z0, z1;
    float s0, s1;
};

__device__ __forceinline__ TmmaWeight tmma_load(Matrix a, int col, int n, int g, int groups) {
    TmmaWeight w={};
    if(col<n && g<groups) {
        int lane=threadIdx.x%32, row=lane/4;
        size_t off=size_t(col/8*groups+g)*32+lane;
        w.lo=stream_weight(a.w+off);
        w.hi=stream_weight(a.w+off+groups*32);
        int p=((col+row)/4)*groups+g, r=row%4;
        unsigned z0=(a.zeros[p]>>(8*r))&15u, z1=(a.zeros[p+2*groups]>>(8*r))&15u;
        w.z0=half_bits(0x64006400u+z0*0x10001u);
        w.z1=half_bits(0x64006400u+z1*0x10001u);
        w.s0=float(((const B*)a.scales)[4*p+r]);
        w.s1=float(((const B*)a.scales)[4*(p+2*groups)+r]);
    }
    return w;
}

__device__ __forceinline__ unsigned centered(unsigned word, __half2 zero) {
    __half2 v=__hsub2(biased_digits(word),zero);
    return *(unsigned*)&v;
}

template<int BM, int NB>
__device__ __forceinline__ void tmma_group(const uint4* tile, TmmaWeight w, float (&sum)[NB][4]) {
    int row=(threadIdx.x%32)/4, pair=threadIdx.x%4;
    if constexpr(NB>2) {
        // Keep accumulator live range bounded to one 8-row tile on large batches (zero sm_89 spills).
        #pragma unroll
        for(int j=0;j<NB;++j) {
            float acc[4]={};
            int b_row=8*j+row;
            #pragma unroll
            for(int step=0;step<8;++step) {
                int sh=(step&1)*8;
                unsigned lo=((unsigned*)&w.lo)[step/2]>>sh, hi=((unsigned*)&w.hi)[step/2]>>sh;
                unsigned a0=centered(lo,w.z0), a1=centered(hi,w.z1);
                unsigned a2=centered(lo>>4,w.z0), a3=centered(hi>>4,w.z1);
                unsigned b0=0, b1=0;
                if(b_row<BM) {
                    const unsigned* p=(const unsigned*)(tile+b_row*17)+step*8+pair;
                    b0=p[0]; b1=p[4];
                }
                mma_m16n8k16_f32_f16(acc,a0,a1,a2,a3,b0,b1);
            }
            #pragma unroll
            for(int i=0;i<4;++i)
                sum[j][i]=fmaf(acc[i],i<2 ? w.s0 : w.s1,sum[j][i]);
        }
        return;
    }
    float acc[NB][4]={};
    #pragma unroll
    for(int step=0;step<8;++step) {
        int sh=(step&1)*8;
        unsigned lo=((unsigned*)&w.lo)[step/2]>>sh, hi=((unsigned*)&w.hi)[step/2]>>sh;
        unsigned a0=centered(lo,w.z0), a1=centered(hi,w.z1);
        unsigned a2=centered(lo>>4,w.z0), a3=centered(hi>>4,w.z1);
        #pragma unroll
        for(int j=0;j<NB;++j) {
            int b_row=8*j+row;
            unsigned b0=0, b1=0;
            if(b_row<BM) {
                const unsigned* p=(const unsigned*)(tile+b_row*17)+step*8+pair;
                b0=p[0]; b1=p[4];
            }
            mma_m16n8k16_f32_f16(acc[j],a0,a1,a2,a3,b0,b1);
        }
    }
    #pragma unroll
    for(int j=0;j<NB;++j)
        #pragma unroll
        for(int i=0;i<4;++i)
            sum[j][i]=fmaf(acc[j][i],i<2 ? w.s0 : w.s1,sum[j][i]);
}

template<int OP>
__device__ __forceinline__ void tmma_store(B* out, int dst, int col, float y, float up,
                                            const B* bias, const B* up_bias) {
    if constexpr(OP==RESIDUAL)
        out[dst]=B(float(out[dst])+(float(B(y))+(bias ? float(bias[col]) : 0.f)));
    else if constexpr(OP==GATE_UP_SWIGLU) {
        float g=biased(y,bias,col);
        out[dst]=B((g/(1.f+expf(-g)))*biased(up,up_bias,col));
    } else out[dst]=B(biased(y,bias,col));
}

template<int BM, int OP, int WARPS, int NT_W, int KG, int SK>
__device__ __forceinline__ void tmma_smem_impl(const uint4* x, Matrix a, Matrix b, Matrix c,
        B* out, B* k, B* v, float* partial, int N, int K, int KV) {
    constexpr int NB=(BM+7)/8, W=16*NT_W;
    constexpr bool fused=OP==GATE_UP_SWIGLU, dual=fused && SK==1;
    __shared__ uint4 xs[2][KG*BM*17];
    static_assert(sizeof(xs)<=34816);
    int sp=blockIdx.x%SK, warp=(blockIdx.x/SK)*WARPS+threadIdx.x/32;
    int lane=threadIdx.x%32, groups=K/128, start=sp*KG;
    int n=N, offset=0, plane=0, width=N, count=(N+W-1)/W;
    if constexpr(OP==QKV) {
        width=N+2*KV;
        if(warp>=count) {
            warp-=count;
            int nk=(KV+W-1)/W;
            bool value=warp>=nk;
            if(value) warp-=nk;
            a=value ? c : b;
            out=value ? v : k;
            n=KV; offset=N+(value ? KV : 0);
        }
    } else if constexpr(OP==GATE_UP || (fused && SK>1)) {
        if constexpr(!fused) width=2*N;
        if(warp>=count) {
            warp-=count;
            a=b; out=k;
            if constexpr(fused) plane=1;
            else offset=N;
        }
    }
    int col=warp*W;
    float sum[NT_W][NB][4]={}, up[dual ? NT_W : 1][dual ? NB : 1][4]={};
    TmmaWeight pipe[KG][NT_W], pipe_b[dual && NB<=2 ? KG : 1][dual && NB<=2 ? NT_W : 1];
    if(start<groups) {
        stage_x<BM,WARPS,KG>(xs[0],x,groups,start);
        if constexpr(!(dual && NB>2)) {
            #pragma unroll
            for(int s=0;s<KG;++s)
                #pragma unroll
                for(int t=0;t<NT_W;++t) {
                    pipe[s][t]=tmma_load(a,col+16*t,n,start+s,groups);
                    if constexpr(dual) pipe_b[s][t]=tmma_load(b,col+16*t,n,start+s,groups);
                }
        }
    }
    constexpr int stride=SK*KG;
    int buf=0;
    #pragma unroll 1
    for(int base=start;base<groups;base+=stride,buf^=1) {
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        // All warps have also finished reading the buffer about to be reused.
        __syncthreads();
        if(base+stride<groups) stage_x<BM,WARPS,KG>(xs[buf^1],x,groups,base+stride);
        #pragma unroll
        for(int s=0;s<KG;++s) {
            int g=base+s;
            if(g>=groups) continue;
            const uint4* tile=xs[buf]+s*BM*17;
            #pragma unroll
            for(int t=0;t<NT_W;++t) {
                if constexpr(dual && NB>2) {
                    // Reload per-group weight when NB>2 to avoid holding pipe + second weight + dual acc live (0 sm_89 spills).
                    tmma_group<BM>(tile,tmma_load(a,col+16*t,n,g,groups),sum[t]);
                    tmma_group<BM>(tile,tmma_load(b,col+16*t,n,g,groups),up[t]);
                } else {
                    TmmaWeight cur=pipe[s][t];
                    pipe[s][t]=tmma_load(a,col+16*t,n,g+stride,groups);
                    tmma_group<BM>(tile,cur,sum[t]);
                    if constexpr(dual) {
                        TmmaWeight cur_b=pipe_b[s][t];
                        pipe_b[s][t]=tmma_load(b,col+16*t,n,g+stride,groups);
                        tmma_group<BM>(tile,cur_b,up[t]);
                    }
                }
            }
        }
    }
    // Empty splits still own their entire slice. Only padded rows/warps skip stores.
    #pragma unroll
    for(int t=0;t<NT_W;++t) {
        if(col+16*t>=n) continue;
        #pragma unroll
        for(int j=0;j<NB;++j) {
            #pragma unroll
            for(int i=0;i<4;++i) {
                int m=8*j+2*(lane%4)+i%2, r=col+16*t+lane/4+8*(i/2);
                if(m>=BM) continue;
                float y=sum[t][j][i];
                if constexpr(SK>1)
                    partial[((size_t(plane)*SK+sp)*BM+m)*size_t(width)+size_t(offset)+size_t(r)]=y;
                else {
                    float u=0.f;
                    if constexpr(dual) u=up[t][j][i];
                    tmma_store<OP>(out,m*n+r,r,y,u,a.bias,b.bias);
                }
            }
        }
    }
}

template<int BM, int OP, int SK>
__device__ __forceinline__ void tmma_reduce(const uint4*, Matrix a, Matrix b, Matrix c,
        B* out, B* k, B* v, const float* partial, int N, int, int KV) {
    int width=OP==QKV ? N+2*KV : (OP==GATE_UP ? 2*N : N);
    size_t idx=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    size_t stride=size_t(BM)*size_t(width);
    if(idx>=stride) return;
    float y=0.f, up=0.f;
    #pragma unroll
    for(int s=0;s<SK;++s) {
        y+=partial[size_t(s)*stride+idx];
        if constexpr(OP==GATE_UP_SWIGLU) up+=partial[size_t(SK+s)*stride+idx];
    }
    int row=idx/width, r=idx%width, n=N;
    if constexpr(OP==QKV) {
        if(r>=N) {
            r-=N;
            bool value=r>=KV;
            if(value) r-=KV;
            out=value ? v : k; a=value ? c : b; n=KV;
        }
    } else if constexpr(OP==GATE_UP) {
        if(r>=N) { r-=N; a=b; out=k; }
    }
    tmma_store<OP>(out,row*n+r,r,y,up,a.bias,b.bias);
}
"""


_GQA = r"""
__device__ __forceinline__ void stage_gqa(uint4* tile, const uint4* keys, const uint4* values,
                                          size_t base, int remaining) {
    #pragma unroll
    for(int i=threadIdx.x;i<256;i+=128) {
        bool valid=i/16<remaining;
        size_t src=base+(valid ? i : 0);
#if __CUDA_ARCH__ >= 800
        unsigned dst=(unsigned)__cvta_generic_to_shared(tile+i);
        int bytes=valid ? 16 : 0;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(keys+src), "r"(bytes) : "memory");
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst+4096), "l"(values+src), "r"(bytes) : "memory");
#else
        tile[i]=valid ? keys[src] : uint4{};
        tile[i+256]=valid ? values[src] : uint4{};
#endif
    }
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

extern "C" __global__ void attention_decode_gqa_db(const uint4* q, const uint4* keys,
        const uint4* values, const int* slot, uint4* out, SoftmaxPart* parts,
        int H, int KV, int cap, int splits) {
    __shared__ uint4 tiles[2][512];
    __shared__ SoftmaxPart tmp[8];
    static_assert(sizeof(tiles)+sizeof(tmp)==20608);
    int kv=blockIdx.x/splits, split=blockIdx.x%splits, b=kv/KV;
    int len=slot[2*b+1]+1, active=min(len,splits);
    if(split>=active) return;
    int span=len/active, extra=len%active;
    int start=split*span+min(split,extra), end=start+span+(split<extra);
    int sub=threadIdx.x/16, lane=threadIdx.x%16, head=kv*4+sub%4;
    size_t base=size_t(kv)*cap*16;
    stage_gqa(tiles[0],keys,values,base+start*16,end-start);
    uint4 query=q[head*16+lane];
    float peak=-3.402823466e38f, mass=0.f, num[8]={};
    int buf=0;
    for(int t=start;t<end;t+=16,buf^=1) {
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        __syncthreads();
        if(t+16<end) stage_gqa(tiles[buf^1],keys,values,base+(t+16)*16,end-t-16);
        int offset=(sub/4)*8, valid=end-t-offset;
        if(valid<=0) continue;
        const uint4* tile=tiles[buf]+offset*16+lane;
        float scores[8], next=peak;
        #pragma unroll
        for(int j=0;j<8;++j) {
            uint4 key=tile[j*16];
            float dot=0.f;
            #pragma unroll
            for(int i=0;i<4;++i) {
                float2 a=pair_float(query,i), k=pair_float(key,i);
                dot=fmaf(a.y,k.y,fmaf(a.x,k.x,dot));
            }
            scores[j]=sum16(dot)*rsqrtf(128.f);
            if(j<valid) next=fmaxf(next,scores[j]);
        }
        float a=expf(peak-next);
        mass*=a;
        #pragma unroll
        for(int i=0;i<8;++i) num[i]*=a;
        #pragma unroll
        for(int j=0;j<8;++j) {
            float p=j<valid ? expf(scores[j]-next) : 0.f;
            mass+=p;
            uint4 value=tile[256+j*16];
            #pragma unroll
            for(int i=0;i<4;++i) {
                float2 z=pair_float(value,i);
                num[2*i]=fmaf(z.x,p,num[2*i]);
                num[2*i+1]=fmaf(z.y,p,num[2*i+1]);
            }
        }
        peak=next;
    }
    // Interleave time halves so the same natural-log combine serves both merges.
    int index=2*(sub%4)+sub/4;
    if(!lane) { tmp[index].peak=peak; tmp[index].mass=mass; }
    #pragma unroll
    for(int j=0;j<8;++j) tmp[index].num[8*lane+j]=num[j];
    __syncthreads();
    if(sub<4) combine(tmp+index,1+(end-start>8),lane,
                       splits>1 ? parts+head*splits+split : nullptr,out+head*16);
}
"""
