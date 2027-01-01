"""Shared chunked prefill and lockstep CUDA execution for GQA and absorbed MLA."""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
import math

import numpy as np

from selkie.frontend.hf_configs import _experts, expected_weight_shapes, parse_hf_config
from selkie.frontend.hf_coreir import _frequencies, _recipe
from . import pure_serve_engine as native
from .pure_serve_engine import _ceil


@dataclass(frozen=True, kw_only=True)
class Decoder(native._Decoder):
    family: str
    params: dict
    frequencies: tuple
    amp: float
    cache_width: int
    value_width: int
    windows: tuple


def layout(config, quant, *, max_model_len=None):
    c = parse_hf_config(config)
    p = c.to_dict()
    mla = c.model_type == "deepseek_v3"
    dim = p["qk_rope_head_dim"] if mla else p["head_dim"]
    if not mla and (p.get("rope_dim", dim) != dim or p.get("partial_rotary_factor", 1) != 1):
        raise ValueError("CUDA requires full rotary dimensions")
    rope = p.get("rope_scaling") or {}
    long = (rope.get("rope_type", rope.get("type")) in ("longrope", "su")
            and (max_model_len or 0) > rope["original_max_position_embeddings"])
    inv, amp = _frequencies(p, dim, long=long)
    rank = p["kv_lora_rank"] if mla else dim
    kv = 1 if mla else p["num_key_value_heads"]
    layers = p["num_hidden_layers"]
    window = p.get("sliding_window") or 0
    windows = tuple(_recipe(c, i)[1] or 0 for i in range(layers))
    e = _experts(p)
    return Decoder(layers, p["num_attention_heads"], kv, dim, float(p["rms_norm_eps"]),
                   p["rope_theta"], 1., expected_weight_shapes(c), p["hidden_size"],
                   p["intermediate_size"], moe_experts=e, moe_top_k=p.get("num_experts_per_tok", 0),
                   moe_ffn=p.get("moe_intermediate_size", 0), quant_format=quant,
                   sliding_window=window, family=c.model_type, params=p, frequencies=inv,
                   amp=float(amp), cache_width=rank+dim if mla else dim, value_width=rank,
                   windows=windows)


def byte_counts(cfg, vocab, batch=1, positions=None):
    """Estimate unique matrix traffic under uniform independent expert selection."""
    if positions is None:
        positions = [0] * batch
    if batch <= 0 or len(positions) != batch or any(pos < 0 for pos in positions):
        raise ValueError("expected one nonnegative position per sequence")
    e, k = cfg.moe_experts, cfg.moe_top_k
    active = e * (1 - (1-k/e)**batch) if e else 0
    shared = expert = 0
    for key, shape in cfg.shapes.items():
        if key in ("model.embed_tokens.weight", "lm_head.weight"):
            continue
        size = math.prod(shape) * 2
        if key.endswith(("_blocks", "_scales")):
            size //= 2
        elif key.endswith(".sinks") or ".mlp.router." in key or key.endswith(".mlp.gate.weight"):
            size *= 2
        elif (cfg.quant_format == "q4_g64" and key.endswith("_proj.weight")
              and shape[0] % 4 == shape[1] % 64 == 0):
            size = math.prod(shape) * 36 // 64
        if ".experts." in key:
            expert += size
        else:
            shared += size
    width = cfg.kv_heads * cfg.cache_width * (2 if cfg.family == "deepseek_v3" else 4)
    kv = width * sum(min(int(pos)+1, win or int(pos)+1) for pos in positions for win in cfg.windows)
    head = 2 * vocab * cfg.width
    routed = round(expert * active / e) if e else 0
    return dict(total_weight_bytes=shared+expert+head*(1+int("lm_head.weight" in cfg.shapes)),
                active_bytes_per_step=shared+routed+head+kv, common_bytes=shared, kv_bytes=kv,
                expert_bytes=routed, lm_head_bytes=head, expected_active_experts=active,
                routing_mode="expected_unique" if e else "dense", router_readbacks=0)


_COMMON = r"""
extern "C" __global__ void batch_embed(const B* w,const int2* slots,B* x,int count,int d) {
    int i=tid();
    if(i<count) x[i]=w[size_t(slots[i/d].x)*d+i%d];
}
__device__ float row_dot(const B* x,const B* w,int K) {
    int lane=threadIdx.x%32;
    float sum=0;
    if(K%8==0) {
        for(int j=lane;j<K/8;j+=32) {
            uint4 a=((const uint4*)x)[j], b=((const uint4*)w)[j];
            #pragma unroll
            for(int i=0;i<8;i++) sum=fmaf(float(((B*)&a)[i]),float(((B*)&b)[i]),sum);
        }
    } else {
        for(int j=lane;j<K;j+=32) sum=fmaf(float(x[j]),float(w[j]),sum);
    }
    return warp_sum(sum);
}
template<int M> __device__ void project_tile(
    const B* x,const B* w,const B* bias,B* residual,B* y,float* logits,int rows,int N,int K) {
    int warp=tid()/32, lane=tid()%32;
    int n=warp%N, first=(warp/N)*M;
    if(first>=rows) return;
    int count=min(M,rows-first);
    const B* wrow=w+size_t(n)*K;
    float sums[M]={};
    if(K%8==0) {
        for(int j=lane;j<K/8;j+=32) {
            uint4 bw=((const uint4*)wrow)[j];
            float wv[8];
            #pragma unroll
            for(int i=0;i<8;i++) wv[i]=float(((B*)&bw)[i]);
            #pragma unroll
            for(int m=0;m<M;m++) if(m<count) {
                uint4 ax=((const uint4*)(x+size_t(first+m)*K))[j];
                #pragma unroll
                for(int i=0;i<8;i++) sums[m]=fmaf(float(((B*)&ax)[i]),wv[i],sums[m]);
            }
        }
    } else {
        for(int j=lane;j<K;j+=32) {
            float wv=float(wrow[j]);
            #pragma unroll
            for(int m=0;m<M;m++) if(m<count) sums[m]=fmaf(float(x[size_t(first+m)*K+j]),wv,sums[m]);
        }
    }
    float bval=bias?float(bias[n]):0.f;
    #pragma unroll
    for(int m=0;m<M;m++) if(m<count) {
        float v=warp_sum(sums[m]);
        if(!lane) {
            v+=bval;
            size_t out_i=size_t(first+m)*N+n;
            if(logits) logits[out_i]=v;
            else if(residual) residual[out_i]=B(float(residual[out_i])+v);
            else y[out_i]=B(v);
        }
    }
}
#define PROJECT_ARGS const B* x,const B* w,const B* bias,B* residual,B* y,float* logits,int rows,int N,int K
extern "C" __global__ void gpt_oss_gemv(PROJECT_ARGS) { project_tile<1>(x,w,bias,residual,y,logits,1,N,K); }
extern "C" __global__ void gpt_oss_gemv_batch(PROJECT_ARGS) { project_tile<8>(x,w,bias,residual,y,logits,rows,N,K); }
extern "C" __global__ void gpt_oss_gemm(PROJECT_ARGS) { project_tile<8>(x,w,bias,residual,y,logits,rows,N,K); }
extern "C" __global__ void gpt_oss_bias_residual(B* y,const B* bias,B* residual,int count,int N) {
    int i=tid();
    if(i<count) {
        float v=float(y[i])+(bias?float(bias[i%N]):0.f);
        if(residual) residual[i]=B(float(residual[i])+v);
        else y[i]=B(v);
    }
}
__device__ float2 rotate_pair(float a,float b,float phase,float amp) {
    float s,c;
    sincosf(phase,&s,&c);
    c*=amp; s*=amp;
    return make_float2(a*c-b*s,a*s+b*c);
}
extern "C" __global__ void batch_rope(B* q,const B* k,const B* v,B* keys,B* values,
    const float* freq,const int2* slots,int rows,int H,int KV,int cap,int batch,float amp) {
    int j=tid()%(D/2), h=tid()/(D/2)%(H+KV), r=tid()/((D/2)*(H+KV));
    if(r>=rows) return;
    int pos=slots[r].y;
    bool key=h>=H;
    int src=(key ? r*KV+h-H : r*H+h)*D+j;
    size_t dst=key ? (((batch?size_t(r)*cap:0)+pos)*KV+h-H)*D+j : src;
    const B* a=key?k:q;
    B* out=key?keys:q;
    float2 z=rotate_pair(float(a[src]),float(a[src+D/2]),pos*freq[j],amp);
    out[dst]=B(z.x); out[dst+D/2]=B(z.y);
    if(key) { values[dst]=v[src]; values[dst+D/2]=v[src+D/2]; }
}

// One warp per row/head/partition. MLA values alias the latent prefix of each key.
constexpr int QITEMS=(KD+31)/32, VITEMS=(VD+31)/32;
__device__ int attention_length(int pos,int window) {
    return window>0 ? min(pos+1,window) : pos+1;
}
extern "C" __global__ void batch_attention(const B* q,const B* keys,const B* values,
    const float* sinks,const int2* slots,B* out,float* parts,
    int rows,int H,int KV,int cap,int batch,int window,int splits,float scale) {
    int warp=tid()/32,lane=tid()%32, split=warp%splits, idx=warp/splits;
    int r=idx/H,h=idx%H;
    if(r>=rows) return;
    int pos=slots[r].y, len=attention_length(pos,window);
    int first=pos+1-len, active=min(len,splits);
    if(split>=active) return;
    int begin=first+int((long long)split*len/active), end=first+int((long long)(split+1)*len/active);
    float query[QITEMS]={}, num[VITEMS]={};
    #pragma unroll
    for(int j=0;j<QITEMS;j++) if(j*32+lane<KD) query[j]=float(q[idx*KD+j*32+lane]);
    bool sink=sinks && splits==1;
    float peak=sink?sinks[h]:-3.402823466e38f, mass=sink?1.f:0.f;
    size_t offset=((batch?size_t(r)*cap:0)*KV+h/(H/KV))*KD;
    for(int t=begin;t<end;t++) {
        size_t base=offset+size_t(t)*KV*KD;
        float sum=0;
        #pragma unroll
        for(int j=0;j<QITEMS;j++) if(j*32+lane<KD)
            sum=fmaf(query[j],float(keys[base+j*32+lane]),sum);
        float score=warp_sum(sum)*scale, next=fmaxf(peak,score);
        float a=expf(peak-next),b=expf(score-next);
        mass=fmaf(mass,a,b);
        #pragma unroll
        for(int j=0;j<VITEMS;j++) if(j*32+lane<VD)
            num[j]=fmaf(num[j],a,b*float(values[base+j*32+lane]));
        peak=next;
    }
    float* p=splits>1 ? parts+size_t(warp)*(VD+2) : nullptr;
    if(splits>1 && !lane) { p[VD]=peak; p[VD+1]=mass; }
    #pragma unroll
    for(int j=0;j<VITEMS;j++) if(j*32+lane<VD) {
        if(splits>1) p[j*32+lane]=num[j];
        else out[idx*VD+j*32+lane]=B(num[j]/mass);
    }
}
extern "C" __global__ void batch_merge(const float* parts,const float* sinks,const int2* slots,
    B* out,int rows,int H,int window,int splits) {
    int idx=tid()/32, lane=tid()%32, r=idx/H;
    if(r>=rows) return;
    int active=min(attention_length(slots[r].y,window),splits);
    float peak=sinks?sinks[idx%H]:-3.402823466e38f,mass=sinks?1.f:0.f,num[VITEMS]={};
    for(int s=0;s<active;s++) {
        const float* p=parts+(size_t(idx)*splits+s)*(VD+2);
        float next=fmaxf(peak,p[VD]),a=expf(peak-next),b=expf(p[VD]-next);
        mass=fmaf(mass,a,b*p[VD+1]);
        #pragma unroll
        for(int j=0;j<VITEMS;j++) if(j*32+lane<VD) num[j]=fmaf(num[j],a,b*p[j*32+lane]);
        peak=next;
    }
    #pragma unroll
    for(int j=0;j<VITEMS;j++) if(j*32+lane<VD) out[idx*VD+j*32+lane]=B(num[j]/mass);
}
extern "C" __global__ void router_logits(const B* x,const float* w,const float* bias,
    float* logits,int rows,int E,int K) {
    int i=tid()/32, e=i%E;
    if(i>=rows*E) return;
    float dot=0;
    for(int j=tid()%32;j<K;j+=32) dot=fmaf(float(x[i/E*K+j]),w[e*K+j],dot);
    dot=warp_sum(dot);
    if(!(tid()%32)) logits[i]=dot+(bias?bias[e]:0.f);
}
// Stable selection scans experts in index order. Softmax is over all experts
// for Lite and only the selected logits for GPT-OSS.
extern "C" __global__ void router_topk(float* logits,int* ids,float* probs,int E,int top,
    int lite,int groups,int take,int normalize,float factor) {
    int r=blockIdx.x;
    float* z=logits+r*E;
    float* p=probs+r*top;
    if(lite) {
        float peak=z[0],sum=0;
        for(int e=1;e<E;e++) peak=fmaxf(peak,z[e]);
        for(int e=0;e<E;e++) sum+=(z[e]=expf(z[e]-peak));
        for(int e=0;e<E;e++) z[e]/=sum;
        if(take<groups) {
            extern __shared__ float maxima[];
            int span=E/groups;
            for(int g=0;g<groups;g++) {
                float best=0;
                for(int j=0;j<span;j++) best=fmaxf(best,z[g*span+j]);
                maxima[g]=best;
            }
            for(int j=0;j<take;j++) {
                int best=0;
                for(int g=1;g<groups;g++) if(maxima[g]>maxima[best]) best=g;
                maxima[best]=-1;
            }
            for(int e=0;e<E;e++) if(maxima[e/span]>=0) z[e]=-1;
        }
    }
    for(int j=0;j<top;j++) {
        int best=0;
        for(int e=1;e<E;e++) if(z[e]>z[best]) best=e;
        ids[r*top+j]=best; p[j]=z[best]; z[best]=-3.402823466e38f;
    }
    float sum=0, peak=p[0];
    for(int j=0;j<top;j++) {
        if(!lite) p[j]=expf(p[j]-peak);
        sum+=p[j];
    }
    for(int j=0;j<top;j++) p[j]*=normalize?1.f/(sum+1.e-20f):factor;
}
extern "C" __global__ void combine_routes(B* x,const float* down,const float* prob,const B* shared,
    int count,int d,int top) {
    int i=tid();
    if(i>=count) return;
    float sum=0;
    for(int j=0;j<top;j++) {
        int route=i/d*top+j;
        sum=fmaf(prob[route],down[route*d+i%d],sum);
    }
    if(shared) sum+=float(shared[i]);
    x[i]=B(float(x[i])+sum);
}
"""

KERNELS = ("batch_embed", "rmsnorm", "swiglu", "argmax", "gpt_oss_gemv", "gpt_oss_gemv_batch",
           "gpt_oss_gemm", "gpt_oss_bias_residual", "batch_rope", "batch_attention", "batch_merge",
           "router_logits", "router_topk", "combine_routes", "panel_gemv_batch")


def source(cfg, bf16):
    from .pure_gguf import PANEL
    constants = f"constexpr int D={cfg.head_dim},KD={cfg.cache_width},VD={cfg.value_width};\n"
    return (constants + native._POINTWISE + native._Q4_UNPACK + PANEL + _COMMON).replace(
        "STORAGE", "__nv_bfloat16" if bf16 else "__half")


class Episode(native.Episode):
    """Slots contain (token, absolute position) for each chunk row or independent sequence."""
    def __init__(self, driver, cfg, weights, capacity, prompt_len, vocab, batch_size=1, *,
                 chunk=64, attn_splits_override=None, fast_path=True):
        if not 0 < prompt_len <= capacity or batch_size < 1 or chunk < 1:
            raise ValueError("invalid KV cache range or batch size")
        self.driver, self.cfg, self.weights = driver, cfg, weights
        self.capacity, self.prompt_len, self.vocab = capacity, prompt_len, vocab
        self.batch_size, self.vocab_pad = batch_size, vocab
        self.lengths = [0]*batch_size
        self.chunk = min(prompt_len, chunk)
        self.graph, self.blas_shapes, self.fast_path = None, {}, True
        self.closed = self._closing = self._device_wiped = self._device_quarantined = False
        self._host_wiped = self._host_busy = False
        c, t, d = cfg, max(self.chunk, batch_size), cfg.width
        overrides = attn_splits_override or {}
        self._splits_overridden = batch_size in overrides
        default = max(1, min(32, _ceil(capacity, 128), 256 // max(1, batch_size*c.kv_heads)))
        self.splits = overrides.get(batch_size, default)
        if type(self.splits) is not int or self.splits < 1:
            raise ValueError("invalid attention partition count")
        partials = max(self._splits(w) for w in c.windows)
        self.stride = 2 * capacity * c.kv_heads * c.cache_width
        mla = c.family == "deepseek_v3"
        sizes = dict(slot=t*8, token=batch_size*4, logits=batch_size*vocab*4,
                     x=t*d*2, norm=t*d*2, q=t*c.heads*c.cache_width*2,
                     context=t*c.heads*c.value_width*2,
                     cache=c.layers*batch_size*self.stride*(1 if mla else 2),
                     parts=batch_size*c.heads*partials*(c.value_width+2)*4 if partials > 1 else 0)
        if not mla:
            sizes.update(k=t*c.kv_heads*c.head_dim*2, v=t*c.kv_heads*c.head_dim*2)
        if c.moe_experts:
            routes = t*c.moe_top_k
            sizes.update(router=t*c.moe_experts*4, routes=routes*4, probs=routes*4,
                         act=routes*(c.moe_ffn or c.ffn)*2, down=routes*d*4)
        self.workspace(sizes, t)
        self.size = sum(_ceil(n, 256)*256 for n in sizes.values())
        self.host_size = max(sizes["slot"], sizes["logits"])
        self._allocate(sizes)

    def workspace(self, sizes, t):
        sizes.update(gate=t*self.cfg.ffn*2, up=t*self.cfg.ffn*2)

    def linear(self, name, x, y, rows, n, k, *, residual=False, logits=False):
        w, b, driver = self.weights, self.buf, self.driver
        key, bias = name+".weight", w.get(name+".bias")
        matrix, pairs = w[key], w.get(key+".pairs")
        dst = b["x"] if residual else None
        if pairs:
            driver.launch("panel_gemv_batch", _ceil(n, 16)*_ceil(rows, 8), 128,
                          (x, matrix, pairs, y), (rows, n, k))
        elif rows <= 16 or min(n, k) < 32 or not self._gemm(matrix, x, y, rows, n, k, logits):
            tiles = 1 if rows == 1 else _ceil(rows, 8)
            name = "gpt_oss_gemv" if rows == 1 else "gpt_oss_gemv_batch"
            driver.launch(name, _ceil(tiles*n, 4), 128,
                          (x, matrix, bias, dst, None if logits else y, y if logits else None), (rows, n, k))
            return
        if bias or residual:
            driver.launch("gpt_oss_bias_residual", _ceil(rows*n, 256), 256,
                          (y, bias, dst), (rows*n, n))

    def norm(self, name, x, y, rows, width):
        self.driver.launch("rmsnorm", rows, 256, (x, self.weights[name+".weight"], y),
                           (width, self.cfg.eps))

    def _splits(self, window):
        return 1 if 0 < window <= 256 and not self._splits_overridden else self.splits

    def attend(self, rows, batch, keys, values, window, scale, sinks=None):
        c, b, op = self.cfg, self.buf, self.driver.launch
        splits = self._splits(window) if batch or rows == 1 else 1
        op("batch_attention", _ceil(rows*c.heads*splits, 4), 128,
           (b["q"], keys, values, sinks, b["slot"], b["context"], b["parts"]),
           (rows, c.heads, c.kv_heads, self.capacity, int(batch), window, splits, float(scale)))
        if splits > 1:
            op("batch_merge", _ceil(rows*c.heads, 4), 128,
               (b["parts"], sinks, b["slot"], b["context"]), (rows, c.heads, window, splits))

    def attention(self, i, prefix, rows, batch, seq):
        c, w, b = self.cfg, self.weights, self.buf
        h, kv, dim = c.heads, c.kv_heads, c.head_dim
        for p, count in (("q", h), ("k", kv), ("v", kv)):
            self.linear(prefix+p+"_proj", b["norm"], b[p], rows, count*dim, c.width)
            if prefix+p+"_norm.weight" in w:
                self.norm(prefix+p+"_norm", b[p], b[p], rows*count, dim)
        keys = b["cache"] + (2*i*self.batch_size+seq)*self.stride
        values = keys + self.batch_size*self.stride
        self.driver.launch("batch_rope", _ceil(rows*(h+kv)*dim//2, 256), 256,
                           (b["q"], b["k"], b["v"], keys, values, w["freq"], b["slot"]),
                           (rows, h, kv, self.capacity, int(batch), c.amp))
        self.attend(rows, batch, keys, values, c.windows[i], dim**-.5, w.get(prefix+"sinks"))
        self.linear(prefix+"o_proj", b["context"], b["norm"], rows, c.width, h*dim, residual=True)

    def route(self, prefix, rows):
        c, b, w = self.cfg, self.buf, self.weights
        p, e, k = c.params, c.moe_experts, c.moe_top_k
        lite = c.family == "deepseek_v3"
        groups, take = (p["n_group"], p["topk_group"]) if p.get("topk_method") == "group_limited_greedy" else (1, 1)
        normalize = not lite or (k > 1 and p["norm_topk_prob"])
        self.driver.launch("router_logits", _ceil(rows*e, 4), 128,
                           (b["norm"], w[prefix+"gate.weight"], w.get(prefix+"gate.bias"), b["router"]),
                           (rows, e, c.width))
        self.driver.launch_grid("router_topk", (rows,), (1,), (b["router"], b["routes"], b["probs"]),
                                (e, k, int(lite), groups, take, int(normalize),
                                 float(p.get("routed_scaling_factor", 1.))), dynamic_smem=4*groups)

    def combine(self, rows, shared=None):
        c, b = self.cfg, self.buf
        self.driver.launch("combine_routes", _ceil(rows*c.width, 256), 256,
                           (b["x"], b["down"], b["probs"], shared), (rows*c.width, c.width, c.moe_top_k))

    def dense(self, prefix, rows, f, *, shared=False):
        b, d = self.buf, self.cfg.width
        for p in ("gate", "up"):
            self.linear(prefix+p+"_proj", b["norm"], b[p], rows, f, d)
        self.driver.launch("swiglu", _ceil(rows*f, 256), 256, (b["gate"], b["up"]), (rows*f,))
        self.linear(prefix+"down_proj", b["gate"], b["norm"], rows, d, f, residual=not shared)

    def feed_forward(self, prefix, rows):
        self.dense(prefix, rows, self.cfg.ffn)

    def run_rows(self, rows, *, batch=False, seq=0, cancel=None, last=True):
        c, b, op = self.cfg, self.buf, self.driver.launch
        op("batch_embed", _ceil(rows*c.width, 256), 256,
           (self.weights["model.embed_tokens.weight"], b["slot"], b["x"]), (rows*c.width, c.width))
        for i in range(c.layers):
            if cancel is not None and cancel.is_set():
                return False
            prefix = f"model.layers.{i}."
            self.norm(prefix+"input_layernorm", b["x"], b["norm"], rows, c.width)
            self.attention(i, prefix+"self_attn.", rows, batch, seq)
            self.norm(prefix+"post_attention_layernorm", b["x"], b["norm"], rows, c.width)
            self.feed_forward(prefix+"mlp.", rows)
        if last:
            count = rows if batch else 1
            self.norm("model.norm", b["x"]+(rows-count)*c.width*2, b["norm"], count, c.width)
            self.linear("lm_head", b["norm"], b["logits"], count, self.vocab, c.width, logits=True)
            op("argmax", count, 256, (b["logits"], b["token"]), (self.vocab,))
        return True

    def _record(self):
        self.run_rows(self.batch_size, batch=True)

    def _forward(self, ids, start, cancel, eager, greedy, seq):
        if not 0 <= start < start+len(ids) <= self.capacity or len(ids) > self.prompt_len:
            raise ValueError("invalid KV cache range")
        if any(not isinstance(i, (int, np.integer)) or not 0 <= i < self.vocab for i in ids):
            raise ValueError("token outside the checkpoint vocabulary")
        d, b = self.driver, self.buf
        with d.lock:
            if self.closed or self._closing:
                raise RuntimeError("episode is closed")
            if start > self.lengths[seq]:
                raise ValueError("invalid KV cache range")
            d.bind()
            # A cancelled rewrite invalidates the previous suffix.
            self.lengths[seq] = start
            for offset in range(0, len(ids), self.chunk):
                if cancel is not None and cancel.is_set():
                    return None
                chunk = ids[offset:offset+self.chunk]
                rows, start_pos = len(chunk), start+offset
                # Wait before reusing the pinned transfer buffer.
                if self._host_busy:
                    d.sync()
                slots = (ct.c_int32*(2*rows)).from_address(self.host)
                slots[::2], slots[1::2] = chunk, range(start_pos, start_pos+rows)
                self._host_busy = True
                d.write(b["slot"], self.host, rows*8)
                if len(ids) == 1 and not eager:
                    if self.graph is None:
                        self.graph = d.capture(lambda: self.run_rows(1), self.owner)
                    d.replay(self.graph)
                elif not self.run_rows(rows, seq=seq, cancel=cancel, last=offset+rows==len(ids)):
                    return None
            count = 1 if greedy else self.vocab
            d.read(self.host, b["token" if greedy else "logits"], count*4)
            self._host_busy = False
            self.lengths[seq] = start+len(ids)
            if greedy:
                return ct.c_int32.from_address(self.host).value
            return np.ctypeslib.as_array((ct.c_float*count).from_address(self.host)).copy()


class BatchEpisode(Episode, native.BatchEpisode):
    """Reuse the driver's validated step, graph warmup, replay and readback."""
