"""Standalone CUDA numerical checks. The host computes fixtures and oracles."""
from __future__ import annotations

import argparse
import ctypes as ct
from dataclasses import replace
from functools import partial
from hashlib import sha256
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np

from selkie.contracts import CanonicalTarget
from selkie.numeric import bf16_fence_np, swar_e4m3fn_pack, swar_e4m3fn_unpack
from selkie.numpy_ref import ref_gated_deltanet_commit_journal, ref_gated_deltanet_verify_journal
from selkie.numcheck import AtomicPolicy, CaseSpec, CheckRecord, ExitCode, NumcheckRegistry, Tier, default_registry
from selkie.numcheck.bank import lane_values
from selkie.numcheck.budget import BudgetGovernor, TIER_BUDGETS
from selkie.numcheck.command import _names, register_subparser
from selkie.numcheck.oracle import compare_tensors, kl_metrics
from selkie.numcheck.report import dumps, format_report, json_safe
from selkie.numcheck.runner import run_suite as _shared_suite
from selkie.numcheck.shrink import read_recipe

from . import cuda_libs, emit, graph_runner as graph, nvcc_probe, cuda_driver
from .cascade_attn import cascade_prefix_attn_reference, emit_cascade_prefix_attn_source
from .cert_parity import _MEMORY, _bind, _call
from .ops_cuh import pack_round_control_block


_WRAPPERS = r"""
// Replay the standard single-token update on the small numerical fixture.
template<int D>
__global__ void delta_chain(const float* initial, const float* q, const float* k,
        const float* v, const float* a, const float* b, const float* alog, const float* bias,
        float* history, float* y, int steps) {
    int row = blockIdx.x;
    for (int t=0; t<steps; ++t) {
        const float* state = t ? history + (t-1)*6*D : initial;
        gated_deltanet_step_device<D>(state, q+t*D, k+t*D, v+t*6, a+t*2, b+t*2,
            alog, bias, y+t*6, history+t*6*D, 1, 2, 3, row, threadIdx.x);
    }
}

__global__ void head_quantize(const float* x, int8_t* q, float* scale, int width) {
    int start = blockIdx.x * width;
    float peak = 1.e-8f;
    for (int j=threadIdx.x; j<width; j+=32)
        peak = fmaxf(peak, fabsf(x[start+j]));
    for (int i=16; i; i/=2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, i));
    float s = peak / 127.f;
    if (!threadIdx.x) scale[blockIdx.x] = s;
    for (int j=threadIdx.x; j<width; j+=32)
        q[start+j] = __float2int_rn(x[start+j] / s);
}

__global__ void head_dot(const int8_t* q, const float* sx, const int8_t* codes,
        const float* scales, const int* ids, const int* fifo, int* out_ids,
        float* scores, int* sums, int width) {
    int j = threadIdx.x, row = blockIdx.x, i = row*8+j;
    int id = j < 2 ? ids[j] : (j < 6 ? fifo[j-2]-1 : -1);
    if (id < 0 || id >= 8) id = -1;
    if (!row) out_ids[j] = id;
    int dot = 0;
    if (id >= 0) for (int k=0; k<width; ++k)
        dot += int(q[row*width+k]) * int(codes[id*width+k]);
    sums[i] = dot;
    scores[i] = id < 0 ? -INFINITY : float(__float2bfloat16_rn(float(dot)*sx[row]*scales[id]));
}

extern "C" int nc_sync() { return cudaStreamSynchronize(nullptr); }
extern "C" int nc_bf16(const Input* a,const Input* b,float* out,int m,int n,int k) {
    selkie_train_fwd<<<dim3((n+TN-1)/TN,(m+TM-1)/TM),THREADS>>>(a,b,out,m,n,k,1,1);
    return cudaGetLastError();
}
extern "C" int nc_fp8(const uint8_t* a,const uint8_t* b,float* out,int m,int n,int k) {
    selkie_dense_fp8<<<dim3((n+7)/8,(m+15)/16),32>>>(a,b,out,m,n,k);
    return cudaGetLastError();
}
extern "C" int nc_cascade(const unsigned short* q,const unsigned short* pk,
        const unsigned short* pv,const unsigned short* sk,const unsigned short* sv,
        const int* plen,const int* slen,float* scratch,float* out,int b,int m,int p,int s) {
    prefix::selkie_cascade_prefix_pass1<<<dim3(1,2,(b*m*2+63)/64),128>>>(
        q,pk,pv,sk,sv,plen,slen,nullptr,scratch,out,b,m,p,s,0);
    CHECK(cudaGetLastError());
    prefix::selkie_cascade_suffix_merge_pass2<<<dim3(1,b),128>>>(
        q,pk,pv,sk,sv,plen,slen,nullptr,scratch,out,b,m,p,s,0);
    return cudaGetLastError();
}
extern "C" int nc_sparse(const float* iq,const float* blocks,const float* q,
        const float* k,const float* v,float* scratch,int* ids,int* positions,
        float* out,int length,int budget) {
    selkie_sparse_indexer_attention_d256<<<1,256>>>(iq,blocks,q,k,v,nullptr,scratch,
        ids,positions,out,1,32,2,1,length,budget);
    return cudaGetLastError();
}
extern "C" int nc_chain(const float* state,const float* q,const float* k,
        const float* v,const float* a,const float* b,const float* alog,const float* bias,
        float* final_state,float* history,float* y,int t,int dk) {
    if (dk == 32) delta_chain<32><<<6,32>>>(state,q,k,v,a,b,alog,bias,history,y,t);
    else if (dk == 64) delta_chain<64><<<6,32>>>(state,q,k,v,a,b,alog,bias,history,y,t);
    else if (dk == 128) delta_chain<128><<<6,32>>>(state,q,k,v,a,b,alog,bias,history,y,t);
    else return cudaErrorInvalidValue;
    CHECK(cudaGetLastError());
    return cudaMemcpyAsync(final_state, history+(t-1)*6*dk, 6*dk*sizeof(float), cudaMemcpyDeviceToDevice);

}
extern "C" int nc_head(const float* x,const int* codes,const float* scales,const int* ids,
        const int* fifo,int8_t* q,float* sx,int* out_ids,float* scores,int* sums,int m,int k) {
    head_quantize<<<m,32>>>(x,q,sx,k);
    CHECK(cudaGetLastError());
    head_dot<<<m,8>>>(q,sx,reinterpret_cast<const int8_t*>(codes),scales,ids,fifo,
                      out_ids,scores,sums,k);
    return cudaGetLastError();
}

// Compare a restricted reduction with a full reduction after device-side masking.
extern "C" int nc_linear(Input* x,const Input* w,Input* u,const Input* vx,const Input* vw,
        float* y,float* dx,float* dw,float* masked_dw,float* jx,float* jw,int m,int n,int k) {
    dim3 rows((n+TN-1)/TN,(m+TM-1)/TM), weights((k+TN-1)/TN,(n+TM-1)/TM);
    CHECK(cudaMemsetAsync(dx,0,k*sizeof(float)));
    selkie_train_dx<<<dim3((k+TN-1)/TN,rows.y),THREADS>>>(u+n,w,dx+k,m,n,k,1,1,0);
    CHECK(cudaGetLastError());
    selkie_train_dw<<<weights,THREADS>>>(u+n,x+k,dw,m,n,k,1,1,0);
    CHECK(cudaGetLastError());
    CHECK(cudaMemsetAsync(x,0,k*sizeof(Input)));
    CHECK(cudaMemsetAsync(u,0,n*sizeof(Input)));
    selkie_train_dw<<<weights,THREADS>>>(u,x,masked_dw,m+1,n,k,1,1,0);
    CHECK(cudaGetLastError());
    selkie_train_fwd<<<rows,THREADS>>>(x+k,w,y,m,n,k,1,1);
    CHECK(cudaGetLastError());
    selkie_train_fwd<<<rows,THREADS>>>(vx+k,w,jx,m,n,k,1,1);
    CHECK(cudaGetLastError());
    selkie_train_fwd<<<rows,THREADS>>>(x+k,vw,jw,m,n,k,1,1);
    return cudaGetLastError();
}
__global__ void rms_primal(const float* x,const float* w,const float* vx,const float* vw,
        float* inv,float* y,float* j,int d) {
    int r=blockIdx.x, start=r*d;
    float ss=0, dot=0;
    for (int i=start;i<start+d;i++) {
        ss+=x[i]*x[i];
        dot+=x[i]*vx[i];
    }
    float a=inv[r]=rsqrtf(ss/d+1.e-6f);
    for (int i=start;i<start+d;i++) {
        y[i]=x[i]*a*w[i-start];
        j[i]=a*((vx[i]-x[i]*a*a*dot/d)*w[i-start]+x[i]*vw[i-start]);
    }
}
extern "C" int nc_rms(const float* x,const float* w,const float* u,const float* vx,
        const float* vw,float* inv,float* y,float* dx,float* dw,float* j,int d) {
    rms_primal<<<2,1>>>(x,w,vx,vw,inv,y,j,d);
    CHECK(cudaGetLastError());
    selkie_train_rmsnorm_bwd<<<2,THREADS>>>(x,u,w,inv,dx,dw,d,0);
    return cudaGetLastError();
}
__global__ void swiglu_primal(const float* x,const float* w,const float* vx,
        const float* vw,float* y,float* j,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float s=1.f/(1.f+expf(-x[i]));
    y[i]=x[i]*s*w[i];
    j[i]=s*(vx[i]*w[i]*(1+x[i]*(1-s))+x[i]*vw[i]);
}
extern "C" int nc_swiglu(const float* x,const float* w,const float* u,const float* vx,
        const float* vw,float* y,float* dx,float* dw,float* j,int n) {
    int grid=(n+THREADS-1)/THREADS;
    swiglu_primal<<<grid,THREADS>>>(x,w,vx,vw,y,j,n);
    CHECK(cudaGetLastError());
    selkie_train_swiglu_bwd<<<grid,THREADS>>>(x,w,u,dx,dw,n,0,0);
    return cudaGetLastError();
}
// Binary softcap CE with two valid rows keeps the atomic sums reproducible.
__global__ void ce_tangent(const float* x,const float* w,const float* b,const int* labels,
        const float* vx,const float* vw,const float* vb,float* j,int d) {
    int t=blockIdx.x;
    if(labels[t]<0 || labels[t]>=2) { j[t]=0; return; }
    float z[2], dz[2];
    for(int i=0;i<2;i++) {
        float a=b[i],da=vb[i];
        for(int k=0;k<d;k++) {
            a+=x[t*d+k]*w[i*d+k];
            da+=vx[t*d+k]*w[i*d+k]+x[t*d+k]*vw[i*d+k];
        }
        float h=tanhf(a/2);
        z[i]=2*h;
        dz[i]=(1-h*h)*da;
    }
    float p=1.f/(1.f+expf(z[1]-z[0]));
    j[t]=.5f*(p*dz[0]+(1-p)*dz[1]-dz[labels[t]]);
}
extern "C" int nc_ce(const float* x,const float* w,const float* b,const int* labels,
        const float* vx,const float* vw,const float* vb,float* dx,float* dw,float* db,
        float* loss,uint32_t* invalid,float* j,int d) {
    ce_tangent<<<3,1>>>(x,w,b,labels,vx,vw,vb,j,d);
    CHECK(cudaGetLastError());
    selkie_train_ce_bwd<<<3,THREADS>>>(x,w,b,labels,dx,dw,db,loss,d,2,-100,2,.5f,0,invalid);
    return cudaGetLastError();
}
extern "C" int nc_adam(float* master,const float* g1,const float* g2,
        __nv_bfloat16* live,float* m,float* v,float* first,int n) {
    int grid=(n+THREADS-1)/THREADS;
    selkie_train_adamw_step<<<grid,THREADS>>>(master,live,g1,m,v,n,0,.01f,.02f,.9f,.99f,1.e-6f);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpyAsync(first,master,n*sizeof(float),cudaMemcpyDeviceToDevice));
    selkie_train_adamw_step<<<grid,THREADS>>>(master,live,g2,m,v,n,1,.01f,.02f,.9f,.99f,1.e-6f);
    return cudaGetLastError();
}
__global__ void nc_scale(const float* x,float* y,const uint64_t* rcb) {
    int i=threadIdx.x;
    if(i<24) y[i]=2*x[i]+float(rcb[2]);
}
extern "C" const void* nc_address() { return reinterpret_cast<const void*>(nc_scale); }
extern "C" int nc_eager(const float* x,const uint64_t* rcb,float* y) {
    nc_scale<<<1,32>>>(x,y,rcb);
    return cudaGetLastError();
}
__global__ void nc_touch(const float* x,float* y,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) y[i]=x[i]*2.f;
}
extern "C" int nc_episode(const float* x,float* y,int n) {
    nc_touch<<<(n+255)/256,256>>>(x,y,n);
    return cudaGetLastError();
}
"""


def cuda_source(arch="sm89"):
    """One native translation unit with the same runtime registry for graph and eager."""
    from .train_emit import _BACKWARD, _GEMM, _OPTIMIZER

    desc = emit.emit_cute_dsl_descriptor("Linear", arch, (1,), "bf16")
    tm, tn, tk = desc.cta_tile
    train = (_GEMM.replace("@input", "__nv_bfloat16").replace("@tm", str(tm))
             .replace("@tn", str(tn)).replace("@tk", str(tk))
             .replace("@threads", str(desc.threads)).replace("@mma", emit._mma(arch, "bf16")))
    sparse = emit._qwen_variants(emit._QWEN_SPARSE, "D", (256,))
    dense = emit._dense(arch, "fp8", 1)
    prefix = emit_cascade_prefix_attn_source(arch, n_heads=2, kv_heads=1, head_dim=32,
                                             prefix_kv_splits=2, kv_tile=16)
    return "\n".join((
        emit.emit_certification_bundle(arch), _MEMORY,
        (dense + sparse).replace("@wait", "").replace("@trigger", ""),
        "__device__ inline void wait_dependency() {}\n__device__ inline void trigger_dependents() {}",
        train, _BACKWARD, _OPTIMIZER.split("__device__ __constant__")[0],
        "namespace prefix {", prefix, "}",
        "#define selkie_verify_zero_u64_kernel nc_graph_verify", graph.graph_cuda_source(),
        "#undef selkie_verify_zero_u64_kernel", _WRAPPERS,
    ))


_MATMUL = ("gemm_bf16", "gemm_fp8", "w8a8_mma_int32", "q4_g64_linear")
_VJP = ("linear_vjp", "rmsnorm_vjp", "swiglu_vjp", "ce_vjp")
_OPS = (*_MATMUL, "flash_decode_fp8", "cascade_attn", "deltanet", "sparse_attn",
        "shortlist_w8a8", *_VJP, "adamw_step", "graph_replay", "episode_wipe")
_OFFSETS = (0, 256, 512, 768, 0)
_EPOCHS = (1, 1, 1, 7, 1)


def _inputs(name, seed, shape, lanes):
    size = shape["size"]
    rng = np.random.default_rng([seed, size, _OPS.index(name)])

    def rand(*dims):
        return rng.normal(0, .25, dims).astype(np.float32)

    if name in _MATMUL:
        n, k = (13, 32, 65)[size-1], 64*size
        live = np.tile(lane_values(seed, (k,), lanes), (size, 1))
        x = np.pad(live, ((0, 3), (0, 0))).astype(np.float32)
        mask = {"x": (np.arange(len(x)) >= len(live))[:, None]}
        if name == "w8a8_mma_int32":
            return dict(x=np.rint(x*13).clip(-127, 127),
                        w=rng.integers(-128, 128, (n, k), dtype=np.int8)), mask
        if name == "q4_g64_linear":
            return dict(x=x/16, codes=rng.integers(0, 16, (n, k), dtype=np.uint32),
                        scale=rng.uniform(.01, .08, (n, size)).astype(np.float16),
                        bias=rng.uniform(-.4, .1, (n, size)).astype(np.float16)), mask
        return dict(x=x/16, w=rand(n, k)/4), mask
    if name == "flash_decode_fp8":
        length, d = 11*size, (128, 133, 64)[size-1]
        mask = (np.arange(length+3) >= length)[:, None, None]
        return dict(q=rand(1, 4, d), k=rand(length+3, 2, d), v=rand(length+3, 2, d)), dict(k=mask, v=mask)
    if name == "cascade_attn":
        p, s = 12*size, 7*size
        plen, slen = np.array([p//2, p//2-1], np.int32), np.array([s-2, 0], np.int32)
        pm = (np.arange(p) >= plen.max())[:, None, None]
        sm = (np.arange(s) >= slen[:, None])[:, :, None, None]
        return dict(q=rand(2, size, 2, 32), pk=rand(p, 1, 32), pv=rand(p, 1, 32),
                    sk=rand(2, s, 1, 32), sv=rand(2, s, 1, 32), plen=plen, slen=slen), dict(
                        pk=pm, pv=pm, sk=sm, sv=sm)
    if name == "deltanet":
        t, d = size+3, (64, 128, 32)[size-1]
        return dict(state=rand(1, 2, 3, d), q=rand(1, t, 1, d), k=rand(1, t, 1, d),
                    v=rand(1, t, 2, 3), a=rand(1, t, 2), b=rand(1, t, 2),
                    alog=rand(2), bias=rand(2)), {}
    if name == "sparse_attn":
        length = 16*size+3
        mask = (np.arange(length+1) == length)[:, None]
        return dict(q=rand(2, 256), k=rand(length+1, 256), v=rand(length+1, 256),
                    iq=rand(1, 32), blocks=np.zeros((length//4, 32), np.float32)), dict(k=mask, v=mask)
    if name == "shortlist_w8a8":
        k = 128*size
        x = rng.integers(-126, 127, (4, k)).astype(np.float32)
        x[:, 0] = 127
        return dict(x=x, codes=rng.integers(-127, 128, (8, k)).astype(np.float32),
                    scales=np.arange(1, 9, dtype=np.float32)/65536,
                    ids=np.array([3, 6], np.int32), fifo=np.array([0, 3, 9, -1], np.int32)), dict(
                        codes=(np.arange(8) == 0)[:, None], scales=np.arange(8) == 0)
    d = (31, 64, 137)[size-1]
    if name in _VJP:
        mask = {}
        x = rand(3 if name in ("linear_vjp", "ce_vjp") else 2, d)
        if name == "ce_vjp":
            return dict(x=x, w=rand(2, d), b=rand(2), labels=np.array([1, -100, 0], np.int32),
                        vx=rand(*x.shape), vw=rand(2, d), vb=rand(2)), {"x": [[False], [True], [False]]}
        if name == "linear_vjp":
            w, u = rand(17, d), rand(3, 17)
            x[0] = u[0] = 0
            mask = dict(x=[[True], [False], [False]], u=[[True], [False], [False]])
        else:
            w = rand(d) if name == "rmsnorm_vjp" else rand(*x.shape)
            u = rand(*x.shape)
        values = dict(x=x, w=w, u=u, vx=rand(*x.shape), vw=rand(*w.shape))
        if name == "linear_vjp":
            values = {key: bf16_fence_np(val) for key, val in values.items()}
        return values, mask
    if name == "adamw_step":
        return dict(master=rand(d), g1=rand(d), g2=rand(d)), {}
    if name == "graph_replay":
        return dict(x=rng.integers(-64, 65, 32).astype(np.float32)/8), dict(x=np.arange(32) >= 24)
    if name == "episode_wipe":
        return dict(x=rand(4096*size)), {}
    raise ValueError(name)


def _attention(q, k, v):
    scores = np.einsum("hd,lhd->hl", q, k) / np.sqrt(q.shape[-1])
    p = np.exp(scores - scores.max(-1, keepdims=True))
    return np.einsum("hl,lhd->hd", p/p.sum(-1, keepdims=True), v)


def _reference(name, inputs):
    a = {key: value.astype(np.float64) for key, value in inputs.items()}
    if name in _MATMUL:
        x = a["x"][:-3]
        if name == "q4_g64_linear":
            w = a["codes"]*a["scale"].repeat(64, 1) + a["bias"].repeat(64, 1)
        else:
            w = a["w"]
            if name == "gemm_bf16":
                x, w = (bf16_fence_np(z).astype(np.float64) for z in (x, w))
            if name == "gemm_fp8":
                x, w = (swar_e4m3fn_unpack(swar_e4m3fn_pack(z)).astype(np.float64) for z in (x, w))
        y = x @ w.T
        return dict(y=y.astype(np.int32) if name == "w8a8_mma_int32" else y)
    if name == "flash_decode_fp8":
        k, v = (swar_e4m3fn_unpack(swar_e4m3fn_pack(a[key][:-3]*s)).astype(np.float64).repeat(2, 1)/s
                for key, s in (("k", 16), ("v", 32)))
        return dict(y=_attention(a["q"][0], k, v)[None])
    if name == "cascade_attn":
        values = [bf16_fence_np(a[key]) for key in ("q", "pk", "pv", "sk", "sv")]
        return dict(y=np.array(cascade_prefix_attn_reference(
            *values, prefix_len=a["plen"], suffix_len=a["slen"], prefix_kv_splits=2)))
    if name == "deltanet":
        y, journal = ref_gated_deltanet_verify_journal(
            a["state"], a["q"], a["k"], a["v"], a["a"], a["b"], a["alog"], a["bias"])
        history = np.stack([ref_gated_deltanet_commit_journal(a["state"], journal, [range(i+1)])
                            for i in range(y.shape[1])], axis=1)
        return dict(y=y, final_state=history[:, -1], history=history, verified=y,
                    keys=journal["k_hat"], updates=journal["u"], gamma=journal["gamma"],
                    committed=history[:, -2])
    if name == "sparse_attn":
        result = {}
        length = len(a["k"])-1
        for label, keep in (("full", length//4), ("tie", 2)):
            ids = np.arange(keep, dtype=np.int32)
            pos = np.r_[0:4*keep, length//4*4:length].astype(np.int32)
            result[label+"_ids"], result[label+"_positions"] = ids, pos
            result[label] = _attention(a["q"], a["k"][pos, None], a["v"][pos, None])
        return result
    if name == "shortlist_w8a8":
        ids = np.array([3, 6, -1, 2, -1, -1, -1, -1], np.int32)
        live = ids >= 0
        sx = np.maximum(abs(a["x"]).max(1), 1e-8)/127
        q = np.rint(a["x"]/sx[:, None]).astype(np.int8)
        sums = np.zeros((len(q), len(ids)), np.int32)
        sums[:, live] = q @ a["codes"][ids[live]].T
        scores = sums[:, live]*sx[:, None]*a["scales"][ids[live]]
        return dict(ids=ids, q=q, sx=sx, sums=sums, logits=bf16_fence_np(scores).astype(np.float64),
                    invalid=np.ones((len(q), (~live).sum()), bool))
    if name in _VJP:
        return _vjp_reference(name, a)
    if name == "adamw_step":
        master = a["master"]
        m = v = 0.
        for t, g in enumerate((a["g1"], a["g2"]), 1):
            m, v = .9*m+.1*g, .99*v+.01*g*g
            master = master*(1-.01*.02) - .01*(m/(1-.9**t))/(np.sqrt(v/(1-.99**t))+1e-6)
            if t == 1:
                first = master
        return dict(first=first, master=master, live_bf16=bf16_fence_np(master).astype(np.float64), m=m, v=v)
    if name == "graph_replay":
        x = a["x"][:24]
        y = np.stack([2*(-x+1 if i == 1 else x)+epoch for i, epoch in enumerate(_EPOCHS)])
        return dict(graph=y, eager=y, identical=np.ones(5, bool))
    if name == "episode_wipe":
        return dict(clean=2*a["x"], recovered=2*a["x"], identical=np.array([True]), dirty=np.array([True]))
    raise ValueError(name)


def _vjp_reference(name, a):
    x, w, vx, vw = (a[k] for k in ("x", "w", "vx", "vw"))
    if name == "ce_vjp":
        labels = a["labels"].astype(int)
        live = labels != -100
        x = np.where(live[:, None], x, 0.)
        tanh = np.tanh((x @ w.T+a["b"])/2)
        p = np.exp(2*tanh)
        p /= p.sum(1, keepdims=True)
        loss = np.zeros(len(x))
        loss[live] = -np.log(p[live, labels[live]])/live.sum()
        ds = np.zeros_like(p)
        ds[live] = (p[live]-np.eye(len(w))[labels[live]])*(1-tanh[live]**2)/live.sum()
        j = (ds*(vx @ w.T+x @ vw.T+a["vb"])).sum(1)
        return dict(dx=ds @ w, dw=ds.T @ x, db=ds.sum(0), loss=loss, invalid=np.zeros(1, np.uint32), j=j)
    u = a["u"]
    if name == "linear_vjp":
        dx = np.zeros_like(x)
        dx[1:] = u[1:] @ w
        dw = u[1:].T @ x[1:]
        return dict(y=x[1:] @ w.T, dx=dx, dw=dw, masked_dw=dw,
                    j=vx[1:] @ w.T+x[1:] @ vw.T)
    if name == "rmsnorm_vjp":
        inv = 1/np.sqrt(np.mean(x*x, 1, keepdims=True)+1e-6)
        norm = inv*x

        def project(t):
            return inv*(t-norm*np.mean(norm*t, 1, keepdims=True))

        return dict(y=norm*w, dx=project(u*w), dw=(u*norm).sum(0), j=project(vx)*w+norm*vw)
    s = 1/(1+np.exp(-x))
    grad = w*s*(1+x*(1-s))
    return dict(y=x*s*w, dx=u*grad, dw=u*x*s, j=vx*grad+vw*x*s)



def _out(shape, dtype=np.float32):
    return np.full(shape, np.nan if dtype == np.float32 else -1, dtype)


def _bf(x):
    return (bf16_fence_np(x).view(np.uint32) >> 16).astype(np.uint16)


def _i8(x):
    # The poison bank uses floating storage. Map its nonfinites to the reserved code.
    return np.where(np.isfinite(x), x, -128).astype(np.int8)


def _native(name, a, launch):
    if name in _MATMUL:
        x = a["x"]
        m, k = len(x)-3, x.shape[1]
        n = len(a["codes" if name == "q4_g64_linear" else "w"])
        y = _out((m, n), np.int32 if name == "w8a8_mma_int32" else np.float32)
        if name == "q4_g64_linear":
            shifts = np.arange(8, dtype=np.uint32)*4
            words = np.bitwise_or.reduce(a["codes"].reshape(n, -1, 8) << shifts, -1)
            launch("selkie_cert_q4_g64_linear", [x, words, a["scale"], a["bias"], y], m, n, k)
        else:
            symbol, pack = {"gemm_fp8": ("nc_fp8", swar_e4m3fn_pack), "gemm_bf16": ("nc_bf16", _bf),
                            "w8a8_mma_int32": ("selkie_cert_w8a8_mma_int32", _i8)}[name]
            launch(symbol, [pack(x), pack(a["w"]), y], m, n, k)
        return dict(y=y)
    if name == "flash_decode_fp8":
        q = a["q"]
        d = q.shape[-1]
        y, scratch = _out(q.shape), _out((1, 4, 3, d+2))
        launch("selkie_cert_flash_decode", [q, swar_e4m3fn_pack(a["k"]*16),
                swar_e4m3fn_pack(a["v"]*32), scratch, y], 1, len(a["k"])-3, 4, 2, d, 3)
        return dict(y=y)
    if name == "cascade_attn":
        b, m = a["q"].shape[:2]
        scratch, y = _out((2, b*m*2, 34)), _out(a["q"].shape)
        packed = [_bf(a[key]) for key in ("q", "pk", "pv", "sk", "sv")]
        launch("nc_cascade", [*packed, a["plen"], a["slen"], scratch, y],
               b, m, len(a["pk"]), a["sk"].shape[1])
        return dict(y=y)
    if name == "deltanet":
        args = [a[key] for key in ("state", "q", "k", "v", "a", "b", "alog", "bias")]
        t, d = a["q"].shape[1::2]
        state = a["state"].shape
        y, final, history = _out(a["v"].shape), _out(state), _out((1, t, *state[1:]))
        launch("nc_chain", [*args, final, history, y], t, d)
        journal = dict(verified=_out(y.shape), keys=_out(a["k"].shape), updates=_out(y.shape),
                       gamma=_out(a["a"].shape), committed=_out(state))
        path = np.arange(t, dtype=np.int32)
        path[-1] = -1
        launch("selkie_cert_deltanet_verify_commit",
               [*args, np.arange(t, dtype=np.int32)-1, np.array([t], np.int32), path, *journal.values()],
               1, t, 1, 2, d, 3)
        return dict(y=y, final_state=final, history=history, **journal)
    if name == "sparse_attn":
        length = len(a["k"])-1
        result = {}
        for label, budget in (("full", length+1), ("tie", 8)):
            keep = min(length, budget)//4
            ids, pos = _out(keep, np.int32), _out(4*keep+length%4, np.int32)
            y = _out(a["q"].shape)
            launch("nc_sparse", [a["iq"], a["blocks"], a["q"], a["k"], a["v"],
                                 _out(length//4), ids, pos, y], length, budget)
            result[label+"_ids"], result[label+"_positions"], result[label] = ids, pos, y
        return result
    if name == "shortlist_w8a8":
        m, k = a["x"].shape
        ids, scores, sums = _out(8, np.int32), _out((m, 8)), _out((m, 8), np.int32)
        q, sx = _out((m, k), np.int8), _out(m)
        launch("nc_head", [a["x"], _i8(a["codes"]).view(np.int32), a["scales"], a["ids"], a["fifo"],
                           q, sx, ids, scores, sums], m, k)
        return dict(ids=ids, q=q, sx=sx, sums=sums, logits=scores[:, [0, 1, 3]],
                    invalid=np.isneginf(scores[:, [2, 4, 5, 6, 7]]))
    if name in _VJP:
        x, w = a["x"], a["w"]
        dx, dw = _out(x.shape), np.zeros_like(w)
        if name == "ce_vjp":
            db, loss, invalid, j = np.zeros_like(a["b"]), _out(3), np.zeros(1, np.uint32), _out(3)
            launch("nc_ce", [x, w, a["b"], a["labels"], a["vx"], a["vw"], a["vb"],
                             dx, dw, db, loss, invalid, j], x.shape[1])
            return dict(dx=dx, dw=dw, db=db, loss=loss, invalid=invalid, j=j)
        args = [x, w, a["u"], a["vx"], a["vw"]]
        if name == "linear_vjp":
            shape = a["u"][1:].shape
            y, masked, jx, jw = _out(shape), _out(w.shape), _out(shape), _out(shape)
            launch("nc_linear", [*map(_bf, args), y, dx, dw, masked, jx, jw], *shape, x.shape[1])
            return dict(y=y, dx=dx, dw=dw, masked_dw=masked, j=jx+jw)
        y, j = _out(x.shape), _out(x.shape)
        if name == "rmsnorm_vjp":
            launch("nc_rms", [*args, _out(2), y, dx, dw, j], x.shape[1])
        else:
            launch("nc_swiglu", [*args, y, dx, dw, j], x.size)
        return dict(y=y, dx=dx, dw=dw, j=j)
    if name == "adamw_step":
        master = a["master"].copy()
        live, first = np.zeros(master.shape, np.uint16), _out(master.shape)
        m, v = np.zeros_like(master), np.zeros_like(master)
        launch("nc_adam", [master, a["g1"], a["g2"], live, m, v, first], master.size)
        return dict(first=first, master=master, live_bf16=(live.astype(np.uint32) << 16).view(np.float32),
                    m=m, v=v)
    if name == "episode_wipe":
        x = a["x"]

        def episode(value):
            y = _out(value.shape)
            launch("nc_episode", [value, y], value.size)
            return y

        baseline = episode(x)
        poison = np.resize(np.array([0x7fc00000, 0x7f800000, 0xff800000], np.uint32), x.size).view(np.float32)
        dirty = episode(poison)
        clean = episode(x)
        ran = (np.isnan(dirty[::3]).all() and np.isposinf(dirty[1::3]).all()
               and np.isneginf(dirty[2::3]).all())
        return dict(clean=baseline, recovered=clean, identical=np.array([baseline.tobytes() == clean.tobytes()]),
                    dirty=np.array([ran]))
    raise ValueError(name)


def _graph_plan(arch):
    kind, node = graph.CudaGraphNodeKind, graph.CudaGraphNode
    nodes = [node(0, kind.MEMCPY, "upload", 1, dst_slot="rcb", nbytes=256),
             node(1, kind.KERNEL, "scale", kernel_name="nc_scale", threads=(32, 1, 1),
                  src_slot="input", dst_slot="output")]
    spans = (("input", 0, 128), ("output", 0, 96), ("rcb", 0, 256))
    return graph._graph_plan("scale", arch, 1, False, nodes,
                             [graph.CudaGraphEdge(0, 1, "BLIT_TO_DISPATCH")], spans, 0, 16, 4096)


def _elapsed(start):
    return 1000*(perf_counter()-start)


class _Operator:
    """All allocations belong to one call, except the single reusable graph."""
    def __init__(self, adapter, name, size):
        self.adapter, self.name, self.size = adapter, name, size
        self.lib = adapter.lib
        self.session = None
        self.graph_exec_updates = self.graph_recaptures = 0
        self.releases = self.rounds = 0
        self.exec_ms = 0.
        self.first = True
        self.closed = self.failed = False
        self.schema = None

    def launch(self, symbol, arrays, *dims):
        p = ct.c_void_p
        offsets, size = [], 0
        for a in arrays:
            if not a.flags.c_contiguous or a.dtype.hasobject or not a.nbytes:
                raise ValueError("expected a contiguous numeric buffer")
            offsets.append(size)
            size += (a.nbytes+255) & ~255
        image = np.zeros(size, np.uint8)
        base = p()
        start = perf_counter()
        try:
            _call(self.lib.cert_allocate, ct.byref(base), size)
            for off, a in zip(offsets, arrays):
                image[off:off+a.nbytes] = a.view(np.uint8).ravel()
            _call(self.lib.cert_copy, base, image.ctypes.data, size, 1)
            self.adapter.upload_ms += _elapsed(start)
            stream = [None] if symbol.startswith("selkie_cert_") else []
            fn = _bind(getattr(self.lib, symbol), *([p]*len(arrays)),
                       *([ct.c_int]*len(dims)), *([p]*len(stream)))
            start = perf_counter()
            _call(fn, *(base.value+off for off in offsets), *dims, *stream)
            _call(self.lib.nc_sync)
            self.exec_ms += _elapsed(start)
            start = perf_counter()
            _call(self.lib.cert_copy, base, image.ctypes.data, size, 0)
            for off, a in zip(offsets, arrays):
                if a.flags.writeable:
                    a.view(np.uint8).ravel()[:] = image[off:off+a.nbytes]
            self.adapter.download_ms += _elapsed(start)
        finally:
            image.fill(0)
            if base.value:
                start = perf_counter()
                try:
                    _call(self.lib.cert_release, base, size)
                    self.releases += 1
                except Exception:
                    self.failed = True
                    raise
                finally:
                    self.adapter.wipe_ms += _elapsed(start)

    def _open_graph(self):
        plan = _graph_plan(self.adapter.arch)
        self.lib.nc_address.argtypes = []
        self.lib.nc_address.restype = ct.c_void_p
        address = self.lib.nc_address()
        if not address:
            raise RuntimeError("missing scale kernel")

        def factory(node, pointer):
            return address, (pointer(node.src_slot), pointer(node.dst_slot), pointer(plan.rcb_slot))

        def verify(node, session):
            actual = session.read_slot(node.dst_slot).view(np.float32)
            return actual.tobytes() == self.expected_bytes

        binding = graph.CudaKernelBinding((1, 1, 1), (32, 1, 1), 0, factory, verify)
        driver = graph.LiveCudaGraphDriver(plan.arch, library=self.lib)
        start = perf_counter()
        self.session = graph.CudaGraphSession(plan, driver=driver, kernel_bindings={"scale": binding})
        self.session.open_episode()
        self.adapter.graph_capture_ms += _elapsed(start)

    def _replay(self, x):
        if self.session is None:
            self._open_graph()
        session = self.session
        rows, eager, identical = [], [], []
        for i, (offset, epoch) in enumerate(zip(_OFFSETS, _EPOCHS)):
            data = x.copy()
            if i == 1:
                data[:24] = 1-data[:24]
            rcb = pack_round_control_block(ltw_epoch=epoch, max_ctx=4096)
            expected = _out(24)
            self.launch("nc_eager", [data, np.frombuffer(rcb, np.uint8), expected])
            self.expected_bytes = expected.tobytes()
            start = perf_counter()
            session.write_slot("input", data)
            self.adapter.upload_ms += _elapsed(start)
            start = perf_counter()
            receipt = session.launch_round(rcb, staging_offset=offset)
            self.exec_ms += _elapsed(start)
            self.adapter.graph_recaptures += receipt.recaptures-self.graph_recaptures
            self.adapter.graph_exec_updates += receipt.exec_updates-self.graph_exec_updates
            self.graph_recaptures, self.graph_exec_updates = receipt.recaptures, receipt.exec_updates
            start = perf_counter()
            actual = session.read_slot("output").view(np.float32)
            self.adapter.download_ms += _elapsed(start)
            rows.append(actual)
            eager.append(expected)
            identical.append(actual.tobytes() == self.expected_bytes and not receipt.is_topology_only
                             and not receipt.recaptures and receipt.exec_updates == self.rounds//5*4+i)
            self.rounds += 1
        return dict(graph=np.stack(rows), eager=np.stack(eager), identical=np.array(identical))

    def __call__(self, inputs):
        if self.closed or self.failed:
            raise RuntimeError("closed or failed CUDA operator")
        # The C ABI takes raw pointers. Check the complete storage contract before dispatch.
        if self.schema is None:
            lanes = (len(inputs["x"])-3)//self.size if self.name in _MATMUL else 1
            if not 1 <= lanes <= 12:
                raise ValueError("invalid packed lane count")
            fixture, _ = _inputs(self.name, 0, {"size": self.size}, range(lanes))
            self.schema = {key: (a.shape, a.dtype) for key, a in fixture.items()}
        if {k: (a.shape, a.dtype) for k, a in inputs.items()} != self.schema:
            raise ValueError("CUDA fixture storage mismatch")
        self.exec_ms = 0.
        if self.name == "graph_replay":
            result = self._replay(inputs["x"])
        else:
            result = _native(self.name, inputs, self.launch)
        if self.first:
            self.adapter.first_exec_ms += self.exec_ms
            self.first = False
        else:
            self.adapter.warm_ms.append(self.exec_ms)
        if self.adapter.mutate:
            value = next(iter(result.values()))
            value.flat[0] += 1
        return result

    def wipe(self):
        self.closed = True
        summary = dict(episodes=self.releases, passed=not self.failed and self.releases > 0)
        case = self.adapter.evidence[self.case_name] = {}
        if self.session is not None:
            try:
                receipt = self.session.wipe_receipt or self.session.close_episode()
            except RuntimeError:
                receipt = self.session.wipe_receipt
                if receipt is None:
                    raise
            summary.update(verify_zero_status=receipt.verify_zero_status, leaked_bytes=receipt.leaked_bytes,
                           passed=not self.failed and receipt.passed and not receipt.verify_zero_status
                           and not receipt.leaked_bytes)
            case["graph_replay"] = dict(rounds=self.rounds, staging_offsets=_OFFSETS,
                                        recaptures=self.graph_recaptures, graph_exec_updates=self.graph_exec_updates,
                                        wipe_receipt=receipt)
        if summary["passed"]:
            summary.update(verify_zero_status=0, verify_zero_u64=0, leaked_bytes=0)
        case["wipe_summary"] = summary
        # A budget stop before the first launch owns no device storage.
        return summary["passed"] or (not self.releases and not self.failed and self.session is None)


def _comparison(label, actual, expected, tol):
    metrics = compare_tensors(actual, expected, atol=tol, rtol=tol)
    check = CheckRecord(label, metrics["ratio"], 1., metrics["passed"], metrics["max_abs"],
                        "exact" if not tol else "atol_rtol", (("atol", tol), ("rtol", tol)))
    return check, actual, expected


def _probes(name, op, inputs, got, ref, tier, checks):
    # The generic runner's fixed forward tolerance cannot express MMA precision.
    if checks.intersection(("parity", "adjoint", "invariants")):
        for key, expected in ref.items():
            tol = 2e-5
            if expected.dtype.kind in "iub" or name in ("episode_wipe", "graph_replay"):
                tol = 0.
            elif name == "gemm_fp8":
                tol = 2e-3
            elif key == "live_bf16":
                tol = 5e-3
            yield _comparison("forward."+key, got[key], expected, tol)
            if key == "logits":
                kl = kl_metrics(got[key], expected)
                limit = CanonicalTarget().max_kl_mbpb
                yield (CheckRecord("kl_mbpb", kl["kl_mbpb"], limit, kl["kl_mbpb"] <= limit,
                                   kl["max_abs"], "mBPB", tuple(kl.items())), got[key], expected)
    if "adjoint" in checks:
        u = inputs.get("u", np.ones_like(got["j"]))
        if name == "linear_vjp":
            u = u[1:]
        lhs = np.sum(got["j"].astype(np.float64)*u)
        rhs = sum(np.sum(got["d"+key].astype(np.float64)*inputs["v"+key])
                  for key in ("x", "w", "b") if "d"+key in got)
        yield _comparison("adjoint_dot", np.asarray(lhs), np.asarray(rhs), 5e-5)


def _requires_device():
    raise RuntimeError("CUDA cases require the CUDA adapter")


def cuda_cases(tier=Tier.QUICK):
    cases = []
    for size in range(1, list(Tier).index(Tier(tier))+2):
        for name in _OPS:
            if size > 1 and name == "graph_replay":
                continue
            label = name + ("", "_large", "_wide")[size-1]
            checks = ("parity", "poison")
            if name in _VJP:
                checks += ("adjoint",)
            if name in ("episode_wipe", "graph_replay", "adamw_step"):
                checks += ("invariants",)
            cases.append(CaseSpec(label, "cuda", AtomicPolicy.DETERMINISTIC, checks,
                                  (("size", size),), partial(_inputs, name), _requires_device,
                                  lambda op=name: partial(_reference, op),
                                  metadata=(("operation", name), ("minimum", (("size", size),))),
                                  probes=partial(_probes, name)))
    return tuple(cases)


def _device_name():
    driver = cuda_libs.load_cuda_driver()
    device, name = ct.c_int(), ct.create_string_buffer(256)
    _call(driver.cuInit, 0)
    _call(driver.cuDeviceGet, ct.byref(device), 0)
    _call(driver.cuDeviceGetName, name, len(name), device)
    return name.value.decode()


class CudaNumcheckAdapter:
    name = "cuda"

    def __init__(self, arch=None):
        self.arch = arch
        self.device_name = self.nvcc_version = self.lib = None
        self.compile_count = self.graph_recaptures = self.graph_exec_updates = 0
        self.compile_ms = self.graph_capture_ms = self.upload_ms = self.download_ms = self.wipe_ms = 0.
        self.first_exec_ms = 0.
        self.warm_ms = []
        self.evidence = {}
        self.mutate = False

    def available(self):
        if not cuda_driver.cuda_available():
            return False
        actual = nvcc_probe._device_arch()
        if self.arch and actual != self.arch:
            raise RuntimeError(f"requested {self.arch}, visible CUDA device is {actual}")
        self.arch = actual
        self.device_name = _device_name()
        self.compiler, _, version, self.nvcc_version = nvcc_probe._checked_toolchain(
            cuda_driver.nvcc_path(), actual)
        if not nvcc_probe.arch_capabilities(actual, version)["fp8_mma"]:
            raise RuntimeError("unavailable_on_host: the CUDA suite requires native FP8 MMA and CUDA 12.4+")
        return True

    def info(self):
        return dict(device_name=self.device_name, arch=self.arch, nvcc_version=self.nvcc_version,
                    needs_compile=True, compile_count=self.compile_count,
                    graph_recaptures=self.graph_recaptures, graph_exec_updates=self.graph_exec_updates,
                    synchronization="synchronous", timing_quality="exact", torch_ops=0)

    def _prepare(self, cold, allow_compile=True):
        if self.lib is not None:
            return
        source = cuda_libs.shared_source(cuda_source(self.arch)).encode()
        key = sha256(self.arch.encode()+b"\0"+self.nvcc_version.encode()+b"\0"+sha256(source).digest())
        root = nvcc_probe.ram_cache_root("numcheck")
        cache = root / (key.hexdigest() + cuda_libs.dll_suffix())
        if cold or not os.path.lexists(cache):
            if not allow_compile:
                return
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                src, so = Path(tmp, "check.cu"), Path(tmp, "check" + cuda_libs.dll_suffix())
                src.write_bytes(source)
                cmd = [self.compiler, "-std=c++17", "-O3", *cuda_libs.shared_flags(self.compiler),
                       *cuda_libs.nvcc_arch_flags(self.arch, shared=True), str(src), "-o", str(so)]
                start = perf_counter()
                self.compile_count += 1
                try:
                    proc = subprocess.run(cmd, cwd=tmp, env=nvcc_probe.ram_cuda_env(tmp),
                                          capture_output=True, text=True)
                    if proc.returncode:
                        raise RuntimeError("nvcc failed\n"+proc.stderr[-3000:])
                finally:
                    self.compile_ms += _elapsed(start)
                so.chmod(0o600)
                so.replace(cache)
        info = cache.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_size <= 0
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or (sys.platform != "win32" and info.st_uid != os.getuid())):
            raise PermissionError("unsafe CUDA library cache entry")
        lib = nvcc_probe.load_ram_cdll(cache.read_bytes())
        p, z = ct.c_void_p, ct.c_size_t
        _bind(lib.cert_allocate, ct.POINTER(p), z)
        _bind(lib.cert_release, p, z)
        _bind(lib.cert_copy, p, p, z, ct.c_int)
        _bind(lib.nc_sync)
        self.lib = lib

    def run_case(self, spec, *, shape, arch, cold):
        if spec.family != "cuda" or shape != dict(spec.default_shape):
            raise ValueError(f"no native CUDA implementation for {spec.name} {shape}")
        if self.lib is None:
            if not self.available():
                raise RuntimeError("unavailable_on_host")
            if arch and arch != self.arch:
                raise RuntimeError("device architecture mismatch")
            self._prepare(cold)
        if arch and arch != self.arch:
            raise RuntimeError("device architecture mismatch")
        operator = _Operator(self, dict(spec.metadata)["operation"], shape["size"])
        operator.case_name = spec.name
        return operator


def make_adapter(arch: str | None = None) -> CudaNumcheckAdapter:
    return CudaNumcheckAdapter(arch)


def register(registry: NumcheckRegistry) -> NumcheckRegistry:
    return registry.register_backend("cuda", make_adapter).register_backend("cuda_cute", make_adapter)


def default_cuda_registry() -> NumcheckRegistry:
    registry = register(default_registry())
    return replace(registry, cases=registry.cases+cuda_cases())


class _Ready:
    """Admit one compilation for the entire suite before per-case admission."""
    def __init__(self, adapter, cold, budget):
        self.adapter, self.cold, self.governor = adapter, cold, budget

    def available(self):
        if not self.adapter.available():
            raise RuntimeError("unavailable_on_host: CUDA driver, device or nvcc unavailable")
        if self.governor.can_start_check():
            self.adapter._prepare(self.cold, self.governor.can_start_check(needs_compile=True))
        return True

    def over_compile_budget(self):
        return (self.adapter.compile_count > self.governor.max_new_compiles
                or self.adapter.compile_ms / 1000.0 > self.governor.budget.compile_s)

    def info(self):
        # A denied cache miss must not fall through to run_case's lazy compile.
        missing = self.adapter.lib is None
        return dict(self.adapter.info(), needs_compile=missing,
                    compile_blocked=missing or self.over_compile_budget())

    def run_case(self, *args, **kwargs):
        return self.adapter.run_case(*args, **kwargs)


def run_suite(*, tier=Tier.QUICK, backend="cuda", arch=None, cold=False, seed=30017, ops=None,
              checks=None, budget_s=None, max_new_compiles=None, repro=None, self_check_mutation=False):
    if repro:
        tier, backend, arch = repro.tier, repro.backend, repro.arch
    tier = Tier(tier)
    options = dict(tier=tier, backend=backend, arch=arch, cold=cold, seed=seed, budget_s=budget_s,
                   max_new_compiles=max_new_compiles, repro=repro)
    if backend == "cpu" and not self_check_mutation:
        return _shared_suite(**options, ops=ops, checks=checks)
    if backend not in ("cuda", "cuda_cute"):
        raise ValueError("expected cuda, cuda_cute or cpu")
    if self_check_mutation and not ops and not repro:
        ops = ("gemm_bf16",)
    if checks:
        checks = tuple("parity" if k == "forward" else k for k in checks)
    adapter = make_adapter(arch)
    adapter.mutate = self_check_mutation
    budget = BudgetGovernor(TIER_BUDGETS[tier], wall_override_s=budget_s,
                            max_new_compiles_override=max_new_compiles)
    ready = _Ready(adapter, cold, budget)
    registry = NumcheckRegistry(cuda_cases(tier)).register_backend(backend, lambda: ready)
    report = _shared_suite(**options, ops=ops, checks=checks, registry=registry, shrink=False)
    # Include compilation during execution, preserving any recorded failures.
    if ready.over_compile_budget():
        reason = "compile budget exceeded"
        if reason not in report.skipped:
            report = replace(report, skipped=(*report.skipped, reason))
        if report.ok:
            report = replace(report, ok=False, status="skipped_due_to_budget",
                             exit_code=ExitCode.INCOMPLETE_BUDGET,
                             checks_summary=dict(report.checks_summary, verdict="⊘"))
    warm = adapter.warm_ms
    cost = replace(report.cost, compile_count=adapter.compile_count, compile_ms=adapter.compile_ms,
                   graph_capture_ms=adapter.graph_capture_ms, upload_ms=adapter.upload_ms,
                   first_exec_ms=adapter.first_exec_ms, warm_exec_total_ms=sum(warm),
                   warm_exec_ms=float(np.median(warm)) if warm else 0.,
                   warm_exec_p95_ms=float(np.percentile(warm, 95)) if warm else 0.,
                   download_ms=adapter.download_ms, wipe_ms=adapter.wipe_ms+report.cost.wipe_ms,
                   cold_vs_warm="cold" if cold or adapter.compile_count else "warm")
    provenance = adapter.info()
    cases = tuple(dict(case, cuda_provenance=provenance, **adapter.evidence.get(case["name"], {}))
                  for case in report.cases)
    wipes = [case.get("wipe_summary", {}) for case in cases]
    passed = bool(wipes) and all(w.get("passed") for w in wipes)
    wipe = dict(passed=passed, episodes=sum(w.get("episodes", 0) for w in wipes),
                verify_zero_u64=0 if passed else None, leaked_bytes=0 if passed else None)
    summary = dict(report.checks_summary, cuda_provenance=provenance, torch_ops=0,
                   graph_replay=adapter.evidence.get("graph_replay", {}).get("graph_replay"),
                   wipe_summary=wipe, cold_vs_warm=cost.cold_vs_warm, compile_count=cost.compile_count,
                   recaptures=cost.graph_recaptures, graph_exec_updates=cost.graph_exec_updates,
                   self_check_mutation=self_check_mutation)
    command = "selkie.backends.cuda_cute.numcheck" + (" --self-check-mutation" if self_check_mutation else "")
    recipes = tuple(replace(r, cli_command=r.cli_command.replace("selkie numcheck", command))
                    for r in report.repros)
    return replace(report, cost=cost, checks_summary=summary, cases=cases, repros=recipes)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -B -m selkie.backends.cuda_cute")
    sub = register_subparser(parser.add_subparsers())
    sub.set_defaults(backend="cuda")
    sub.add_argument("--self-check-mutation", action="store_true")
    args = parser.parse_args(["numcheck", *(sys.argv[1:] if argv is None else argv)])
    try:
        if args.json_path and args.json not in (None, "-"):
            raise ValueError("specify only one JSON destination")
        registry = default_cuda_registry()
        if args.list:
            result = dict(backends=registry.list_backends(), cases=registry.list_cases())
            human = "\n".join(f"{k}  {', '.join(v)}" for k, v in result.items())
            code = ExitCode.PASS
        else:
            recipe = None
            if args.repro:
                if args.ops or args.checks:
                    raise ValueError("replay selects its own cases and checks")
                data = sys.stdin.read() if args.repro == "-" else Path(args.repro).read_text()
                registry = replace(registry, cases=default_registry().cases+cuda_cases(Tier.EXHAUSTIVE))
                recipe = read_recipe(data, registry)
            report = run_suite(tier=args.tier, backend=args.backend, arch=args.arch, cold=args.cold,
                               ops=_names(args.ops), checks=_names(args.checks), seed=args.seed,
                               max_new_compiles=args.max_new_compiles, budget_s=args.budget_s, repro=recipe,
                               self_check_mutation=args.self_check_mutation)
            result, human, code = json_safe(report), format_report(report), report.exit_code
            if report.backend != "cpu":
                result["cuda_numcheck"] = result["checks_summary"]
        path = args.json_path or args.json
        if path and path != "-":
            Path(path).write_text(dumps(result)+"\n", encoding="utf-8")
        if args.json == "-" or path == "-":
            print(dumps(result))
        elif not path:
            print(human)
        return int(code)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        code = ExitCode.INFRA_ERROR if isinstance(exc, OSError) else ExitCode.INVALID_CLI
        if args.json or args.json_path:
            print(dumps(dict(error=str(exc), exit_code=code)))
        else:
            print(f"numcheck failed — {exc}", file=sys.stderr)
        return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
