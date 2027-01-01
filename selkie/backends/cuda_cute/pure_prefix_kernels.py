"""NVRTC kernels for sequence-major immutable prefixes and private suffixes."""
from __future__ import annotations

from .pure_serve_engine import _check


_THREADS = {
    "prefix_qknorm_rope_append": 16,
    "prefix_qknorm_rope_private_append": 16,
    "prefix_prefill_causal_attn": 32,
    "prefix_commit_gather": 256,
    "prefix_commit_scatter": 256,
    "prefix_wipe_range": 256,
    "prefix_fp32_to_out": 256,
}


def source(head_dim: int, bf16: bool) -> str:
    if head_dim <= 0 or head_dim % 2:
        raise ValueError("expected an even head dimension")
    return _SOURCE.replace("STORAGE", "__nv_bfloat16" if bf16 else "__half").replace(
        "HEAD_DIM", str(head_dim))


def compile_prefix_module(driver, cfg, bf16, cascade_desc=None):
    """Load once per driver and specialization. Entry names can repeat across modules."""
    if not hasattr(driver, "_prefix_modules"):
        driver._prefix_modules = {}
    cache = driver._prefix_modules

    def load(key, src, entries):
        if key not in cache:
            functions = driver._module(src, entries)
            driver.functions.update(functions)
            attrs = {}
            for name, (threads, smem) in entries.items():
                if smem:
                    _check(driver.lib.cuFuncSetAttribute, functions[name], 8, smem)
                info = driver.kernel_attributes(name, threads, smem)
                if info.get("local_size_bytes") != 0:
                    raise RuntimeError(f"expected zero local memory for {name}: {info}")
                attrs[name] = info
            cache[key] = functions, attrs
        return cache[key]

    base = ("prefix", cfg.head_dim, bf16)
    functions, attrs = load(base, source(cfg.head_dim, bf16),
                            {name: (threads, 0) for name, threads in _THREADS.items()})
    if cascade_desc is not None:
        entries = {k["name"]: (k["block"][0], k["dynamic_smem_bytes"])
                   for k in cascade_desc["kernels"]}
        kernels, info = load(cascade_desc["source_key"], cascade_desc["source"], entries)
        functions, attrs = functions | kernels, attrs | info
    return functions, attrs


_SOURCE = r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>
using B = STORAGE;
constexpr int D = HEAD_DIM;

__device__ __forceinline__ float sum16(float x) {
    #pragma unroll
    for(int i=8;i;i>>=1) x+=__shfl_xor_sync(0xffff,x,i,16);
    return x;
}

// One half warp per Q or K head. The normalized halves round before exchange.
__device__ __forceinline__ void append(B* q, const B* k, const B* v, B* sk, B* sv,
        const float2* table, const B* qw, const B* kw, int H, int KV,
        size_t r, int h, size_t t, float eps) {
    int lane=threadIdx.x;
    bool key=h>=H;
    size_t src=(key ? r*KV+h-H : r*H+h)*D;
    size_t dst=key ? (t*KV+h-H)*D : src;
    const B *in=(key ? k : q)+src, *weight=key ? kw : qw;
    B *out=(key ? sk : q)+dst;
    table+=r*(D/2);
    if constexpr(D==128) {
        uint4 a=((const uint4*)in)[lane];
        if(key) ((uint4*)(sv+dst))[lane]=((const uint4*)(v+src))[lane];
        if(weight) {
            uint4 g=((const uint4*)weight)[lane];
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
            float2 cs=table[(lane&7)*8+j];
            float a0=float(((B*)&a)[j]), a1=__shfl_xor_sync(0xffff,a0,8,16);
            float x=__fmul_rn(a0,cs.x), y=__fmul_rn(a1,cs.y);
            ((B*)&a)[j]=B(lane<8 ? __fsub_rn(x,y) : __fadd_rn(y,x));
        }
        ((uint4*)out)[lane]=a;
    } else {
        float scale=1.f;
        if(weight) {
            float ss=0.f;
            for(int j=lane;j<D;j+=16) ss=fmaf(float(in[j]),float(in[j]),ss);
            scale=rsqrtf(sum16(ss)/D+eps);
        }
        for(int j=lane;j<D/2;j+=16) {
            int hi=j+D/2;
            float a=float(in[j]), b=float(in[hi]);
            if(weight) {
                a=float(B(a*scale*float(weight[j])));
                b=float(B(b*scale*float(weight[hi])));
            }
            float2 cs=table[j];
            out[j]=B(__fsub_rn(__fmul_rn(a,cs.x),__fmul_rn(b,cs.y)));
            out[hi]=B(__fadd_rn(__fmul_rn(a,cs.y),__fmul_rn(b,cs.x)));
            if(key) { sv[dst+j]=v[src+j]; sv[dst+hi]=v[src+hi]; }
        }
    }
}

extern "C" __global__ void prefix_qknorm_rope_append(B* q, const B* k, const B* v,
        B* sk, B* sv, const float2* table, const B* qw, const B* kw,
        int H, int KV, int dst_offset, float eps) {
    size_t r=blockIdx.x/(H+KV);
    append(q,k,v,sk,sv,table,qw,kw,H,KV,r,blockIdx.x%(H+KV),dst_offset+r,eps);
}

extern "C" __global__ void prefix_qknorm_rope_private_append(B* q, const B* k, const B* v,
        B* sk, B* sv, const float2* table, const B* qw, const B* kw,
        const int* slen, const int* active_m, int H, int KV, int batch, int M, int S, float eps) {
    size_t r=blockIdx.x/(H+KV), b=r/M;
    if(b>=batch) return;
    int m=r%M, live=max(0,min(M,active_m[b]));
    int committed=max(0,min(S,slen[b])-live);
    size_t t=size_t(committed)+m;
    if(m>=live || t>=S) return;
    append(q,k,v,sk,sv,table,qw,kw,H,KV,r,blockIdx.x%(H+KV),b*S+t,eps);
}

// One warp per (row, query head), with FP32 online softmax and no score matrix.
extern "C" __global__ void prefix_prefill_causal_attn(const B* q, const B* pk, const B* pv,
        const B* sk, const B* sv, B* out, int H, int KV, int prefix_len) {
    constexpr int N=(D+31)/32;
    int lane=threadIdx.x, kv=(blockIdx.x%H)/(H/KV);
    size_t r=blockIdx.x/H, base=size_t(blockIdx.x)*D;
    float x[N]={}, acc[N]={};
    #pragma unroll
    for(int i=0;i<N;++i) if(lane+32*i<D) x[i]=float(q[base+lane+32*i]);
    float peak=-__int_as_float(0x7f800000), mass=0.f;
    for(size_t j=0;j<=prefix_len+r;++j) {
        bool shared=j<prefix_len;
        size_t idx=((shared ? j : j-prefix_len)*KV+kv)*D;
        const B *key=(shared ? pk : sk)+idx, *val=(shared ? pv : sv)+idx;
        float dot=0.f;
        #pragma unroll
        for(int i=0;i<N;++i) if(lane+32*i<D) dot=fmaf(x[i],float(key[lane+32*i]),dot);
        #pragma unroll
        for(int i=16;i;i>>=1) dot+=__shfl_xor_sync(0xffffffff,dot,i);
        float score=dot*rsqrtf(float(D)), next=fmaxf(peak,score);
        float a=expf(peak-next), b=expf(score-next);
        mass=mass*a+b;
        #pragma unroll
        for(int i=0;i<N;++i) if(lane+32*i<D)
            acc[i]=acc[i]*a+b*float(val[lane+32*i]);
        peak=next;
    }
    #pragma unroll
    for(int i=0;i<N;++i) if(lane+32*i<D) out[base+lane+32*i]=B(acc[i]/mass);
}

// Plane arguments point at the first candidate of one stream in one layer.
extern "C" __global__ void prefix_commit_gather(const B* sk, const B* sv, const int* path,
        B* tmp, int width, int count) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=count) return;
    size_t src=size_t(path[i/width])*width+i%width;
    tmp[i]=sk[src]; tmp[count+i]=sv[src];
}
extern "C" __global__ void prefix_commit_scatter(B* sk, B* sv, const B* tmp, int count) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<count) { sk[i]=tmp[i]; sv[i]=tmp[count+i]; }
}
extern "C" __global__ void prefix_wipe_range(B* sk, B* sv, int count) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<count) { sk[i]=B(0.f); sv[i]=B(0.f); }
}
extern "C" __global__ void prefix_fp32_to_out(const float* src, B* dst, int count) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<count) dst[i]=B(src[i]);
}
"""
