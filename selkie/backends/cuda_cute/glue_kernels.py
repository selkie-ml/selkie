"""BF16 CUDA glue emitters and an opt-in, in-memory Driver API runtime."""

from __future__ import annotations

import ctypes as ct
import math
import os
import re
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from glob import glob
from pathlib import Path

import numpy as np

from selkie.rope import RoPESpec, compute_inv_freq_f32, compute_rope_mscale_f32

__all__ = (
    "validate_cuda_rope_config", "emit_post_qkv_glue_cuda", "emit_post_proj_glue_cuda",
    "emit_rmsnorm_cuda", "emit_rope_spec_cuda", "build_glue_cuda_source",
    "CudaGlueRuntime", "nvrtc_targets",
)


def _positive_int(key, value):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


_ROPE_NUMBERS = (
    "rope_theta", "partial_rotary_factor", "factor", "low_freq_factor", "high_freq_factor",
    "original_max_position_embeddings", "beta_fast", "beta_slow", "attention_factor",
)
_SCHEDULE_KEYS = {
    "base": (),
    "linear": ("factor",),
    "llama3": ("factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings"),
    "yarn": ("factor", "original_max_position_embeddings"),
}


def _rope_declarations(cfg):
    """Merge aliases only after validating each occurrence (True compares equal to 1)."""
    merged = {}
    for source in ("config", "rope_parameters", "rope_scaling"):
        obj = cfg if source == "config" else cfg.get(source)
        if obj is None:
            continue
        if not isinstance(obj, dict):
            raise ValueError(f"{source} must be a dict or None")
        for key, value in obj.items():
            field = key
            if key in _ROPE_NUMBERS:
                if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{source}.{key} must be finite and positive")
            elif key in ("rotary_dim", "head_dim"):
                _positive_int(key, value)
            elif key in ("mrope_section", "mrope_sections", "schedule_params", "frequency_version",
                         "trig_mode"):
                raise ValueError(f"unsupported CUDA RoPE field {source}.{key}")
            elif key in ("rope_type", "type", "schedule_kind"):
                field = "rope_type"
                if not isinstance(value, str):
                    raise ValueError(f"{source}.{key} must be a schedule name")
                if value == "default":
                    value = "base"
            elif key in ("rope_traditional", "truncate"):
                if type(value) is not bool:
                    raise ValueError(f"{source}.{key} must be boolean")
                if key == "rope_traditional":
                    field, value = "rope_layout", "interleaved" if value else "neox"
            elif key in ("rope_layout", "rope_pairing"):
                field = "rope_layout"
                if value not in ("neox", "interleaved"):
                    raise ValueError(f"unknown {source}.{key}={value!r}")
            elif source == "config":
                continue
            if field in merged and merged[field] != value:
                raise ValueError(f"conflicting RoPE declarations for {field} at {source}.{key}")
            merged[field] = value
    return merged


def validate_cuda_rope_config(cfg: dict, *, allow_interleaved: bool = False,
                              allow_partial: bool = False,
                              allowed_schedules: tuple[str, ...] = ("base", "llama3")) -> RoPESpec:
    """Check checkpoint geometry and RoPE declarations before choosing a CUDA path."""
    if not isinstance(cfg, dict):
        raise ValueError("expected a checkpoint config dict")
    heads = _positive_int("num_attention_heads", cfg.get("num_attention_heads"))
    kv = _positive_int("num_key_value_heads", cfg.get("num_key_value_heads", heads))
    if heads % kv:
        raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
    width = _positive_int("hidden_size", cfg["hidden_size"]) if "hidden_size" in cfg else None
    if "head_dim" in cfg:
        dim = _positive_int("head_dim", cfg["head_dim"])
    else:
        if width is None or width % heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads to infer head_dim")
        dim = width // heads
    if dim % 2 or dim > 256:
        raise ValueError("head_dim must be even and at most 256")

    p = _rope_declarations(cfg)
    if p.get("head_dim", dim) != dim:
        raise ValueError("conflicting head_dim for CUDA RoPE")
    layout = p.get("rope_layout", "neox")
    if layout == "interleaved" and not allow_interleaved:
        raise ValueError("rope_traditional=True or interleaved pairing requires allow_interleaved")
    rotary = p.get("rotary_dim", dim)
    if "partial_rotary_factor" in p:
        length = dim * p["partial_rotary_factor"]
        if not 0 < length <= dim or int(length) != length or p.get("rotary_dim", length) != length:
            raise ValueError("partial_rotary_factor * head_dim must equal an integral rotary_dim <= head_dim")
        rotary = int(length)
    if rotary != dim and not allow_partial:
        raise ValueError("partial_rotary_factor != 1 or rotary_dim != head_dim requires allow_partial")

    kind = p.get("rope_type", "base")
    if kind not in allowed_schedules or kind not in _SCHEDULE_KEYS:
        raise ValueError(f"unsupported RoPE schedule {kind!r}")
    if kind == "base" and p.get("factor", 1.) != 1.:
        raise ValueError("a non-unit factor requires an explicit scaled rope_type")
    if "low_freq_factor" in p and "high_freq_factor" in p and p["low_freq_factor"] >= p["high_freq_factor"]:
        raise ValueError("low_freq_factor must be less than high_freq_factor")
    required = _SCHEDULE_KEYS[kind]
    for key in required:
        if key not in p:
            raise ValueError(f"{kind} RoPE requires {key}")
    params = tuple(p[key] for key in required)
    if kind == "yarn" and ("beta_fast" in p or "beta_slow" in p):
        params += (p.get("beta_fast", 32.), p.get("beta_slow", 1.))
    return RoPESpec(layout, dim, rotary, p.get("rope_theta", 10000.), kind, params,
                    truncate=p.get("truncate", True), attention_factor=p.get("attention_factor"))


_COMMON = r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>
using B = __nv_bfloat16;
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int i=16; i; i/=2) v+=__shfl_xor_sync(0xffffffffu,v,i);
    return v;
}
"""

_REDUCE = r"""
__device__ __forceinline__ float block_rrms(float sum, int d, float eps, float* partial, float* rrms_out) {
    int t=threadIdx.x;
    sum=warp_sum(sum);
    if (!(t&31)) partial[t/32]=sum;
    __syncthreads();
    if (t<32) {
        float var=warp_sum(t<8 ? partial[t] : 0.f);
        if (!t) {
            float rrms=rsqrtf(var/d+eps);
            partial[0]=rrms;
            if (rrms_out) rrms_out[blockIdx.x]=rrms;
        }
    }
    __syncthreads();
    return partial[0];
}
"""

_ROTATE = r"""
__device__ __forceinline__ float2 angle(float phase,float mscale) {
    float s,c;
    sincosf(phase,&s,&c);
    c*=mscale;
    s*=mscale;
    return make_float2(c,s);
}
__device__ __forceinline__ void rotate_pair(B a0,B b0,float2 cs,B& ya,B& yb) {
    float a=float(a0), b=float(b0);
    ya=B(__fsub_rn(__fmul_rn(a,cs.x),__fmul_rn(b,cs.y)));
    yb=B(__fadd_rn(__fmul_rn(a,cs.y),__fmul_rn(b,cs.x)));
}
"""

_QKV = r"""
// Each lane holds one element from each 32-element stripe. All loads and
// normalization precede the in-place stores. R/2 is warp-aligned here.
template<int HD,int R,int LAYOUT,int H,int KV>
__device__ __forceinline__ void post_qkv(B* q,const B* k,const B* v,const B* qw,const B* kw,
                  B* keys,B* values,const int* pos_ids,const int* cache_slot,
                  const float* freq,int cap,float eps,float mscale) {
    static_assert(HD<=256 && HD%32==0 && R<=HD && R%64==0);
    constexpr int N=HD/32;
    int lane=threadIdx.x&31, h=blockIdx.x*4+threadIdx.x/32, row=blockIdx.y;
    if (h>=H+KV) return;
    bool key=h>=H;
    int src=(key ? row*KV+h-H : row*H+h)*HD;
    if (key && (cache_slot[row]<0 || cache_slot[row]>=cap)) return;
    long long dst=key ? ((long long)(h-H)*cap+cache_slot[row])*HD : src;
    const B* x=(key ? k : q)+src;
    const B* w=key ? kw : qw;
    B* y=(key ? keys : q)+dst;
    float a[N], partial=0.f;
    #pragma unroll
    for (int s=0;s<N;++s) {
        a[s]=float(x[lane+32*s]);
        float stripe=warp_sum(a[s]*a[s]);
        if (lane==s) partial=stripe;
    }
    float rrms=rsqrtf(warp_sum(partial)/HD+eps);
    B u[N];
    #pragma unroll
    for (int s=0;s<N;++s) u[s]=B(a[s]*rrms*float(w[lane+32*s]));
    float pos=float(pos_ids[row]);
    if constexpr (LAYOUT==0) {
        #pragma unroll
        for (int s=0;s<R/64;++s) {
            int j=lane+32*s;
            rotate_pair(u[s],u[s+R/64],angle(pos*freq[j],mscale),y[j],y[j+R/2]);
        }
    } else {
        #pragma unroll
        for (int s=0;s<R/32;++s) {
            int j=lane+32*s;
            float val=float(u[s]), mate=__shfl_xor_sync(0xffffffffu,val,1);
            float2 cs=angle(pos*freq[j>>1],mscale);
            float signed_mate=(j&1) ? mate : -mate;
            y[j]=B(__fadd_rn(__fmul_rn(val,cs.x),__fmul_rn(signed_mate,cs.y)));
        }
    }
    #pragma unroll
    for (int s=R/32;s<N;++s) y[lane+32*s]=u[s];
    if (key) {
        #pragma unroll
        for (int s=0;s<N;++s) values[dst+lane+32*s]=v[src+lane+32*s];
    }
}
"""

_ROPE = r"""
template<int HD,int R,int LAYOUT,int KV>
__device__ __forceinline__ void rope_spec_kernel(const B* x,B* y,const int* pos_ids,const float* freq,float mscale) {
    int base=blockIdx.x*HD, j=threadIdx.x;
    if (j>=HD/2) return;
    if (j>=R/2) {
        y[base+2*j]=x[base+2*j];
        y[base+2*j+1]=x[base+2*j+1];
        return;
    }
    int a=base+(LAYOUT ? 2*j : j), b=a+(LAYOUT ? 1 : R/2);
    float phase=float(pos_ids[blockIdx.x/KV])*freq[j];
    rotate_pair(x[a],x[b],angle(phase,mscale),y[a],y[b]);
}
"""

_UNPACK = r"""
// Four BF16s in one aligned 64-bit load/store.
__device__ __forceinline__ float unpack(uint2 v,int j) {
    unsigned word=(j<2 ? v.x : v.y);
    return float(__ushort_as_bfloat16((unsigned short)(word >> (16*(j&1)))));
}
"""

_PROJ = r"""
template<int D>
__device__ __forceinline__ void residual_rmsnorm_optB(const B* x_in,const B* proj,const B* bias,const B* weight,
                              B* x_new,B* y_norm,float* rrms_out,float eps) {
    constexpr int ITEMS4=D/(256*4);
    __shared__ float partial[8];
    uint2 r_buf[ITEMS4];
    int base=blockIdx.x*(D/4), t=threadIdx.x;
    float sum_sq=0.f;
    #pragma unroll
    for (int idx=0;idx<ITEMS4;++idx) {
        int j=t+idx*256, i=base+j;
        uint2 x=reinterpret_cast<const uint2*>(x_in)[i];
        uint2 p=reinterpret_cast<const uint2*>(proj)[i];
        uint2 b=bias ? reinterpret_cast<const uint2*>(bias)[j] : make_uint2(0,0);
        uint2 packed=make_uint2(0,0);
        #pragma unroll
        for (int z=0;z<4;++z) {
            B r=B(unpack(x,z)+(unpack(p,z)+unpack(b,z)));
            float rf=float(r);
            sum_sq=fmaf(rf,rf,sum_sq);
            unsigned bits=unsigned(__bfloat16_as_ushort(r)) << (16*(z&1));
            if (z<2) packed.x|=bits; else packed.y|=bits;
        }
        r_buf[idx]=packed;
        reinterpret_cast<uint2*>(x_new)[i]=packed;
    }
    float rrms=block_rrms(sum_sq,D,eps,partial,rrms_out);
    #pragma unroll
    for (int idx=0;idx<ITEMS4;++idx) {
        int j=t+idx*256, i=base+j;
        uint2 w=reinterpret_cast<const uint2*>(weight)[j];
        uint2 y=make_uint2(0,0);
        #pragma unroll
        for (int z=0;z<4;++z) {
            B value=B(unpack(r_buf[idx],z)*rrms*unpack(w,z));
            unsigned bits=unsigned(__bfloat16_as_ushort(value)) << (16*(z&1));
            if (z<2) y.x|=bits; else y.y|=bits;
        }
        reinterpret_cast<uint2*>(y_norm)[i]=y;
    }
}
"""

_RMS = r"""
template<int D>
__device__ __forceinline__ void vector_rmsnorm(const B* x_in,const B* weight,B* y_norm,float eps) {
    constexpr int ITEMS4=D/(256*4);
    __shared__ float partial[8];
    uint2 r_buf[ITEMS4];
    int base=blockIdx.x*(D/4), t=threadIdx.x;
    float sum_sq=0.f;
    #pragma unroll
    for (int idx=0;idx<ITEMS4;++idx) {
        int j=t+idx*256, i=base+j;
        r_buf[idx]=reinterpret_cast<const uint2*>(x_in)[i];
        #pragma unroll
        for (int z=0;z<4;++z) {
            float rf=unpack(r_buf[idx],z);
            sum_sq=fmaf(rf,rf,sum_sq);
        }
    }
    float rrms=block_rrms(sum_sq,D,eps,partial,nullptr);
    #pragma unroll
    for (int idx=0;idx<ITEMS4;++idx) {
        int j=t+idx*256, i=base+j;
        uint2 w=reinterpret_cast<const uint2*>(weight)[j];
        uint2 y=make_uint2(0,0);
        #pragma unroll
        for (int z=0;z<4;++z) {
            B value=B(unpack(r_buf[idx],z)*rrms*unpack(w,z));
            unsigned bits=unsigned(__bfloat16_as_ushort(value)) << (16*(z&1));
            if (z<2) y.x|=bits; else y.y|=bits;
        }
        reinterpret_cast<uint2*>(y_norm)[i]=y;
    }
}
"""

_UNFUSED = r"""
__device__ __forceinline__ int tid() { return blockIdx.x*blockDim.x + threadIdx.x; }
__device__ __forceinline__ void norm(const B* x, const B* w, B* y, int d, float eps) {
    __shared__ float partial[8];
    int t=threadIdx.x, base=blockIdx.x*d;
    float sum=0;
    for (int j=t;j<d;j+=256) {
        float a=float(x[base+j]);
        sum=fmaf(a,a,sum);
    }
    float rrms=block_rrms(sum,d,eps,partial,nullptr);
    for (int j=t;j<d;j+=256) y[base+j]=B(float(x[base+j])*rrms*float(w[j]));
}
extern "C" __global__ void qk_norm_unfused(const B* x,const B* w,B* y,int d,float eps) {
    norm(x,w,y,d,eps);
}
extern "C" __global__ void rmsnorm_unfused(const B* x,const B* w,B* y,int d,float eps) {
    norm(x,w,y,d,eps);
}
extern "C" __global__ void add_residual_unfused(B* x,const B* proj,const B* bias,int n,int d) {
    int i=tid();
    if (i<n) x[i]=B(float(x[i])+(float(proj[i])+(bias ? float(bias[i%d]) : 0.f)));
}
extern "C" __global__ void angles(const float* freq,const int* pos_ids,float2* table,int n) {
    int i=tid();
    if (i<n) table[i]=angle(float(pos_ids[i/64])*freq[i%64],1.f);
}
extern "C" __global__ void rope_kv_append_unfused(B* q,const B* k,const B* v,B* keys,B* values,
                                  const float2* table,const int* slot,int T,int cap) {
    constexpr int H=@H@, KV=@KV@;
    int i=tid(), row=i/((H+KV)*64), h=i/64%(H+KV), j=i%64;
    if (row>=T) return;
    bool key=h>=H;
    int src=(key ? row*KV+h-H : row*H+h)*128+j;
    if (key && (slot[1]<0 || slot[1]>=cap || row>=cap-slot[1])) return;
    long long dst=key ? ((long long)(h-H)*cap+slot[1]+row)*128+j : src;
    const B* x=key ? k : q;
    B* y=key ? keys : q;
    rotate_pair(x[src],x[src+64],table[row*64+j],y[dst],y[dst+64]);
    if (key) {
        values[dst]=v[src];
        values[dst+64]=v[src+64];
    }
}
"""


def _name(override, default):
    if override is None:
        return default
    if not isinstance(override, str) or not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", override):
        raise ValueError("kernel_name must be a CUDA identifier")
    return override


def _heads(h_q, h_kv):
    if _positive_int("h_q", h_q) % _positive_int("h_kv", h_kv):
        raise ValueError("h_q must be divisible by h_kv")


def _geometry(spec):
    if not isinstance(spec, RoPESpec):
        raise TypeError("expected a RoPESpec")
    if spec.schedule_kind == "mrope":
        raise ValueError("mrope needs section-specific positions")
    if spec.trig_mode != "inline_f32":
        raise ValueError("native CUDA glue computes inline angles from per-pair frequencies")
    return spec.head_dim, spec.rotary_dim, int(spec.layout == "interleaved")


def _width(d_model):
    if type(d_model) is not int or not 0 < d_model <= 16384 or d_model % 1024:
        raise ValueError("d_model must be a multiple of 1024 in [1024, 16384]")


class _Source:
    """Share templates across specializations. Schedules use runtime freq and mscale."""

    def __init__(self):
        self.parts = {}

    def add(self, key, code):
        if self.parts.setdefault(key, code) != code:
            raise ValueError(f"conflicting CUDA definitions for {key}")

    def render(self):
        return "".join(f"#ifndef SELKIE_GLUE_{k}_H\n#define SELKIE_GLUE_{k}_H\n{code}\n#endif\n"
                       for k, code in self.parts.items())

    def qkv(self, spec, h_q, h_kv, kernel_name=None):
        hd, r, layout = _geometry(spec)
        _heads(h_q, h_kv)
        if hd > 256 or hd % 32 or r > hd or r % 64:
            raise ValueError("post_qkv requires head_dim <= 256 divisible by 32 and rotary_dim divisible by 64")
        suffix = "" if (hd, r, layout) == (128, 128, 0) else f"_{spec.layout}_h{hd}_r{r}"
        name = _name(kernel_name, "qk_norm_rope_kv_append" + suffix)
        self.add("COMMON", _COMMON)
        self.add("ROTATE", _ROTATE)
        self.add("QKV", _QKV)
        self.add("KERNEL_" + name, f"""
extern "C" __global__ void {name}(B* q,const B* k,const B* v,const B* qw,const B* kw,B* keys,B* values,
    const int* pos,const int* slots,const float* freq,int cap,float eps,float scale) {{
    post_qkv<{hd},{r},{layout},{h_q},{h_kv}>(q,k,v,qw,kw,keys,values,pos,slots,freq,cap,eps,scale);
}}
""")
        return name

    def rope(self, spec, h_kv, kernel_name=None):
        hd, r, layout = _geometry(spec)
        _positive_int("h_kv", h_kv)
        name = _name(kernel_name, f"rope_spec_kernel_{spec.layout}_h{hd}_r{r}")
        self.add("COMMON", _COMMON)
        self.add("ROTATE", _ROTATE)
        self.add("ROPE", _ROPE)
        self.add("KERNEL_" + name, f"""
extern "C" __global__ void {name}(const B* x,B* y,const int* pos,const float* freq,float scale) {{
    rope_spec_kernel<{hd},{r},{layout},{h_kv}>(x,y,pos,freq,scale);
}}
""")
        return name

    def norm(self, d_model, residual, kernel_name=None):
        _width(d_model)
        self.add("COMMON", _COMMON)
        self.add("REDUCE", _REDUCE)
        self.add("UNPACK", _UNPACK)
        if residual:
            name = _name(kernel_name, f"residual_rmsnorm_optB_d{d_model}")
            self.add("PROJ", _PROJ)
            self.add("KERNEL_" + name, f"""
extern "C" __global__ void {name}(const B* x,const B* p,const B* b,const B* w,
    B* r,B* y,float* rrms,float eps) {{
    residual_rmsnorm_optB<{d_model}>(x,p,b,w,r,y,rrms,eps);
}}
""")
        else:
            name = _name(kernel_name, f"rmsnorm_d{d_model}")
            self.add("RMS", _RMS)
            self.add("KERNEL_" + name, f"""
extern "C" __global__ void {name}(const B* x,const B* w,B* y,float eps) {{
    vector_rmsnorm<{d_model}>(x,w,y,eps);
}}
""")
        return name

    def unfused(self, h_q, h_kv):
        # Reference ABI uses full NeoX-128 heads and a contiguous slot range at slot[1].
        _heads(h_q, h_kv)
        self.add("COMMON", _COMMON)
        self.add("REDUCE", _REDUCE)
        self.add("ROTATE", _ROTATE)
        self.add("UNFUSED", _UNFUSED.replace("@H@", str(h_q)).replace("@KV@", str(h_kv)))


def emit_post_qkv_glue_cuda(spec: RoPESpec, *, h_q: int = 32, h_kv: int = 8,
                            kernel_name: str | None = None, include_rope_spec: bool = False,
                            include_unfused: bool = False) -> tuple[str, str]:
    """Launch (ceil((h_q+h_kv)/4), rows) blocks of 128 threads. Q is updated in place."""
    unit = _Source()
    name = unit.qkv(spec, h_q, h_kv, kernel_name)
    if include_rope_spec:
        unit.rope(spec, h_kv)
    if include_unfused:
        unit.unfused(h_q, h_kv)
    return name, unit.render()


def emit_post_proj_glue_cuda(d_model: int, *, kernel_name: str | None = None) -> tuple[str, str]:
    """One 256-thread block per row. Bias and the FP32 reciprocal RMS output may be null."""
    unit = _Source()
    name = unit.norm(d_model, True, kernel_name)
    return name, unit.render()


def emit_rmsnorm_cuda(d_model: int, *, kernel_name: str | None = None) -> tuple[str, str]:
    """One 256-thread block per row with arguments (x, weight, y, eps)."""
    unit = _Source()
    name = unit.norm(d_model, False, kernel_name)
    return name, unit.render()


def emit_rope_spec_cuda(spec: RoPESpec, *, h_kv: int = 8,
                        kernel_name: str | None = None) -> tuple[str, str]:
    """Standalone parity kernel. Launch rows*h_kv blocks of head_dim/2 threads."""
    unit = _Source()
    name = unit.rope(spec, h_kv, kernel_name)
    return name, unit.render()


def build_glue_cuda_source(post_qkv_specs: Sequence[RoPESpec] = (),
                           post_proj_widths: Sequence[int] = (),
                           rmsnorm_widths: Sequence[int] = (),
                           rope_specs: Sequence[RoPESpec] = (), *, h_q: int = 32, h_kv: int = 8,
                           include_rope_spec: bool = False, include_unfused: bool = False) -> str:
    """Compose a translation unit, sharing entry points across equal geometries."""
    unit = _Source()
    for spec in post_qkv_specs:
        unit.qkv(spec, h_q, h_kv)
        if include_rope_spec:
            unit.rope(spec, h_kv)
    for width in post_proj_widths:
        unit.norm(width, True)
    for width in rmsnorm_widths:
        unit.norm(width, False)
    for spec in rope_specs:
        unit.rope(spec, h_kv)
    if include_unfused:
        unit.unfused(h_q, h_kv)
    return unit.render()


P, I, U, Z, U64 = ct.c_void_p, ct.c_int, ct.c_uint, ct.c_size_t, ct.c_uint64
ref = ct.byref
# All driver handles are pointer-sized. Device addresses use CUdeviceptr.
_DRIVER_ABI = {
    "cuInit": (U,), "cuDeviceGet": (P, I), "cuDeviceGetName": (P, I, I),
    "cuDeviceGetAttribute": (P, I, I), "cuDevicePrimaryCtxRetain": (P, I),
    "cuDevicePrimaryCtxRelease_v2": (I,), "cuCtxGetCurrent": (P,), "cuCtxSetCurrent": (P,),
    "cuMemGetInfo_v2": (P, P), "cuMemAlloc_v2": (P, Z), "cuMemFree_v2": (U64,),
    "cuMemcpyHtoD_v2": (U64, P, Z), "cuMemcpyDtoH_v2": (P, U64, Z),
    "cuMemsetD16_v2": (U64, ct.c_ushort, Z),
    "cuStreamCreate": (P, U), "cuStreamDestroy_v2": (P,), "cuStreamSynchronize": (P,),
    "cuModuleLoadData": (P, P), "cuModuleUnload": (P,), "cuModuleGetFunction": (P, P, ct.c_char_p),
    "cuFuncGetAttribute": (P, I, P), "cuLaunchKernel": (P, U, U, U, U, U, U, U, P, P, P),
    "cuStreamBeginCapture_v2": (P, I), "cuStreamEndCapture": (P, P),
    "cuGraphInstantiateWithFlags": (P, P, U64), "cuGraphDestroy": (P,),
    "cuGraphExecDestroy": (P,), "cuGraphLaunch": (P, P),
    "cuGetErrorString": (I, P),
}


def _nvrtc_candidates():
    roots = [Path(os.environ["CUDA_HOME"])] if os.getenv("CUDA_HOME") else []
    roots.append(Path("/usr/local/cuda"))
    paths = [p for root in roots for p in sorted(glob(str(root / "lib64/libnvrtc.so*")))]
    paths += sorted(glob("/usr/local/cuda-*/lib64/libnvrtc.so*"), reverse=True)
    paths += ["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"]
    paths += sorted(glob("/usr/local/lib/python*/dist-packages/nvidia/cu*/lib/libnvrtc.so*"))
    for directory in sys.path:
        if Path(directory).name in ("site-packages", "dist-packages"):
            packages = Path(directory) / "nvidia"
            paths.extend(sorted(glob(str(packages / "cu*/lib/libnvrtc.so*"))))
            roots.extend(packages.glob("cu*/"))
    roots += [Path(p).parent.parent for p in paths if "/" in p]
    seen = set()
    for path in paths:
        try:
            lib = ct.CDLL(path)
        except OSError:
            continue
        actual = Path(path)
        if "/" not in path and Path("/proc/self/maps").exists():
            for line in Path("/proc/self/maps").read_text().splitlines():
                mapped = line.split()[-1]
                if mapped.startswith("/") and Path(mapped).name.startswith(path):
                    actual = Path(mapped)
                    break
        if actual.resolve() in seen:
            continue
        seen.add(actual.resolve())
        first = [actual.parent.parent, actual.resolve().parent.parent] if actual.is_absolute() else []
        for root in dict.fromkeys(first + roots):
            inc = root / "include"
            if all((inc / h).is_file() for h in ("cuda_bf16.h", "cuda_fp16.h")):
                yield lib, str(actual), inc
                break


def _compile_image(lib, inc, target, source, name):
    def rtc(fn, *args):
        status = getattr(lib, "nvrtc" + fn)(*args)
        if status:
            lib.nvrtcGetErrorString.restype = ct.c_char_p
            raise RuntimeError(f"nvrtc{fn}: {lib.nvrtcGetErrorString(status).decode()}")

    options = ["--std=c++17", "--gpu-architecture=" + target, "-I" + str(inc)]
    if (inc / "cccl").is_dir():
        options.append("-I" + str(inc / "cccl"))
    argv = (ct.c_char_p * len(options))(*(s.encode() for s in options))
    program = P()
    rtc("CreateProgram", ref(program), source.encode(), name.encode(), 0, None, None)
    try:
        size = Z()
        if lib.nvrtcCompileProgram(program, len(options), argv):
            rtc("GetProgramLogSize", program, ref(size))
            log = ct.create_string_buffer(size.value)
            rtc("GetProgramLog", program, log)
            raise RuntimeError(log.value.decode(errors="replace")[:3000])
        kind = "CUBIN" if target.startswith("sm_") else "PTX"
        rtc("Get" + kind + "Size", program, ref(size))
        image = ct.create_string_buffer(size.value)
        rtc("Get" + kind, program, image)
        return image
    finally:
        rtc("DestroyProgram", ref(program))


def nvrtc_targets(cc: int) -> list[str]:
    return list(dict.fromkeys(t for t in (
        f"sm_{cc}a" if cc in (100, 103) else f"sm_{cc}", f"compute_{cc}",
        "sm_100" if cc // 10 == 10 else None, f"compute_{min(cc, 89)}") if t))


class CudaGlueRuntime:
    """Single-threaded runtime. Enter on the launch thread and close there.

    Plain integer launch arguments are device addresses (zero for null).
    Pass scalars as ctypes.c_int and ctypes.c_float. The blocking user stream
    orders launches with synchronous copies on the legacy default stream.
    """

    def __init__(self, device: int = 0):
        self.device = device
        self._owner = ExitStack()
        self.functions = {}
        self.stream = P()
        self._active = False
        self._closed = False

    def __enter__(self):
        self._ensure_open()
        return self

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("CUDA runtime is closed")
        if not self._active:
            with ExitStack() as owner:
                self._open(owner)
                self._owner = owner.pop_all()
            self._active = True

    def __exit__(self, *exc):
        self.close()

    def close(self):
        try:
            if self._active:
                self.sync()
        finally:
            self._active = False
            self._closed = True
            self.functions.clear()
            self._owner.close()

    def _open(self, owner):
        self.lib = ct.CDLL("libcuda.so.1")
        for name, types in _DRIVER_ABI.items():
            getattr(self.lib, name).argtypes = types
        self.call("cuInit", 0)
        device, previous, ctx = I(), P(), P()
        self.call("cuDeviceGet", ref(device), self.device)
        self.call("cuCtxGetCurrent", ref(previous))
        self.call("cuDevicePrimaryCtxRetain", ref(ctx), device)
        owner.callback(self.call, "cuDevicePrimaryCtxRelease_v2", device)
        self.call("cuCtxSetCurrent", ctx)
        owner.callback(self.call, "cuCtxSetCurrent", previous)
        name = ct.create_string_buffer(256)
        self.call("cuDeviceGetName", name, len(name), device)

        def attr(index):
            val = I()
            self.call("cuDeviceGetAttribute", ref(val), index, device)
            return val.value

        major, minor = attr(75), attr(76)
        self.cc = 10 * major + minor
        self._info = dict(name=name.value.decode(), compute_cap=f"{major}.{minor}",
                          cc=self.cc, sm_count=attr(16))
        self.call("cuStreamCreate", ref(self.stream), 0)
        owner.callback(self.call, "cuStreamDestroy_v2", self.stream)

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            msg = ct.c_char_p()
            self.lib.cuGetErrorString(status, ref(msg))
            raise RuntimeError(f"{name} returned {status}: {(msg.value or b'unknown').decode()}")

    def _memory_mb(self):
        self._ensure_open()
        free, total = Z(), Z()
        self.call("cuMemGetInfo_v2", ref(free), ref(total))
        return free.value / (1 << 20), total.value / (1 << 20)

    def free_mem_mb(self):
        return self._memory_mb()[0]

    def device_info(self):
        free, total = self._memory_mb()
        return dict(self._info, free_mem_mb=free, total_mem_mb=total)

    def compile_and_load(self, source: str, kernel_names: Sequence[str], *,
                         name: str = "selkie_glue.cu") -> dict[str, dict[str, int]]:
        """Compile from memory and publish handles only after every lookup succeeds."""
        self._ensure_open()
        module, errors = P(), []
        for lib, path, inc in _nvrtc_candidates():
            for target in nvrtc_targets(self.cc):
                try:
                    image = _compile_image(lib, inc, target, source, name)
                    self.call("cuModuleLoadData", ref(module), image)
                except RuntimeError as e:
                    errors.append(f"{path} {target}: {e}")
                    continue
                self._owner.callback(self.call, "cuModuleUnload", module)
                self._info.update(nvrtc_path=path, cuda_inc_dir=str(inc), nvrtc_target=target)
                return self._kernel_attrs(module, kernel_names)
        raise RuntimeError("NVRTC/module load failed. " + ("\n".join(errors) or
                           "No NVRTC library with cuda_bf16.h and cuda_fp16.h found."))

    def _kernel_attrs(self, module, kernel_names):
        functions, result = {}, {}
        for name in kernel_names:
            func = functions[name] = P()
            self.call("cuModuleGetFunction", ref(func), module, name.encode())
            result[name] = {}
            for key, index in (("max_threads_per_block", 0), ("static_smem_bytes", 1),
                               ("local_bytes", 3), ("num_regs", 4)):
                val = I()
                self.call("cuFuncGetAttribute", ref(val), index, func)
                result[name][key] = val.value
        self.functions.update(functions)
        return result

    def alloc(self, nbytes):
        self._ensure_open()
        ptr = U64()
        self.call("cuMemAlloc_v2", ref(ptr), _positive_int("nbytes", nbytes))
        self._owner.callback(self.call, "cuMemFree_v2", ptr)
        return ptr.value

    def put(self, ptr, data):
        self._ensure_open()
        data = np.ascontiguousarray(data)
        if data.dtype.hasobject:
            raise ValueError("cannot copy object arrays to a device")
        self.call("cuMemcpyHtoD_v2", ptr, data.ctypes.data, data.nbytes)

    def upload(self, data):
        if data is None:
            return 0
        data = np.ascontiguousarray(data)
        ptr = self.alloc(data.nbytes)
        self.put(ptr, data)
        return ptr

    def upload_rope(self, spec: RoPESpec):
        """Return (freq device address, mscale scalar) for QKV or standalone RoPE."""
        _geometry(spec)
        return self.upload(compute_inv_freq_f32(spec)), ct.c_float(compute_rope_mscale_f32(spec))

    def read(self, ptr, shape, dtype=np.uint16):
        self._ensure_open()
        if np.dtype(dtype).hasobject:
            raise ValueError("cannot copy device data into an object array")
        data = np.empty(shape, dtype=dtype)
        self.call("cuMemcpyDtoH_v2", data.ctypes.data, ptr, data.nbytes)
        return data

    def memset_u16(self, ptr, value, count):
        if type(count) is not int or count < 0:
            raise ValueError("count must be a nonnegative number of uint16 elements")
        self._ensure_open()
        self.call("cuMemsetD16_v2", ptr, value, count)

    def launch(self, name, blocks, threads, *args, rows=1):
        self._ensure_open()
        values = [U64(v) if isinstance(v, int) else v for v in args]
        params = (P * len(values))(*(ct.addressof(v) for v in values))
        self.call("cuLaunchKernel", self.functions[name], blocks, rows, 1, threads, 1, 1,
                  0, self.stream, params, None)

    def capture_graph(self, record):
        self._ensure_open()
        graph, executable = P(), P()
        self.call("cuStreamBeginCapture_v2", self.stream, 1)
        try:
            try:
                record()
            finally:
                self.call("cuStreamEndCapture", self.stream, ref(graph))
            self.call("cuGraphInstantiateWithFlags", ref(executable), graph, 0)
            self._owner.callback(self.call, "cuGraphExecDestroy", executable)
        finally:
            if graph:
                self.call("cuGraphDestroy", graph)
        return executable

    def replay_graph(self, graph):
        self._ensure_open()
        self.call("cuGraphLaunch", graph, self.stream)

    def sync(self):
        self._ensure_open()
        self.call("cuStreamSynchronize", self.stream)
