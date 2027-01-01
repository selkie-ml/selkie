"""DeepSeek-V2-Lite with a single normalized latent and paired rotary key per token."""
from __future__ import annotations

import math

import numpy as np

from . import pure_batch
from .pure_gpt_oss import layer_weights, norm, numpy_attention, numpy_rope, softmax
from .pure_serve_engine import _ceil


def validate(p):
    if p["scoring_func"] != "softmax" or p["topk_method"] not in ("greedy", "group_limited_greedy"):
        raise ValueError("DeepSeek-V2-Lite requires softmax routing and greedy or group_limited_greedy top-k")


def attention_scale(p):
    r = p.get("rope_scaling") or {}
    return (1+.1*r.get("mscale_all_dim", 0.)*math.log(r.get("factor", 1.)))**2 / math.sqrt(
        p["qk_nope_head_dim"]+p["qk_rope_head_dim"])


def numpy_router(x, weight, p):
    validate(p)
    k = p["num_experts_per_tok"]
    probs = softmax(x.astype(np.float32) @ weight.astype(np.float32).T)
    scores = probs.copy()
    if p["topk_method"] == "group_limited_greedy":
        grouped = scores.reshape(len(x), p["n_group"], -1)
        excluded = np.argsort(-grouped.max(-1), axis=1, kind="stable")[:, p["topk_group"]:]
        grouped[np.arange(len(x))[:, None], excluded] = -np.inf
    ids = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    selected = np.take_along_axis(probs, ids, axis=1)
    if k > 1 and p["norm_topk_prob"]:
        selected /= selected.sum(-1, keepdims=True)+1e-20
    else:
        selected *= p["routed_scaling_factor"]
    return ids, selected


def numpy_mla(x, w, p, cache=None):
    """Return projected contexts and the updated [time, rank + rope] cache."""
    h, rank, n, v = (p[key] for key in ("num_attention_heads", "kv_lora_rank", "qk_nope_head_dim", "v_head_dim"))
    start = 0 if cache is None else len(cache)

    def linear(a, name):
        return a @ w[name+".weight"].T + w.get(name+".bias", 0)

    if p["q_lora_rank"] is None:
        query = linear(x, "q_proj")
    else:
        qa = norm(linear(x, "q_a_proj"), w["q_a_layernorm.weight"], p["rms_norm_eps"])
        query = linear(qa, "q_b_proj")
    q, qr = np.split(query.reshape(len(x), h, -1), [n], -1)
    latent, kr = np.split(linear(x, "kv_a_proj_with_mqa"), [rank], -1)
    latent = norm(latent, w["kv_a_layernorm.weight"], p["rms_norm_eps"])
    chunk = np.concatenate((latent, numpy_rope(kr[:, None], p, start, paired=True)[:, 0]), -1)
    cache = chunk if cache is None else np.concatenate((cache, chunk))
    uk, uv = np.split(w["kv_b_proj.weight"].reshape(h, n+v, rank), [n], 1)
    absorbed = np.concatenate((np.einsum("thn,hnr->thr", q, uk), numpy_rope(qr, p, start, paired=True)), -1)
    context = numpy_attention(absorbed, cache[:, None], cache[:, None, :rank],
                              start_pos=start, scale=attention_scale(p))
    return linear(np.einsum("thr,hvr->thv", context, uv).reshape(len(x), -1), "o_proj"), cache


def numpy_deepseek_v2_layer(x, weights, params, layer=0):
    p = getattr(params, "params", params)
    w = layer_weights(weights, layer)
    eps = p["rms_norm_eps"]
    z = norm(x, w["input_layernorm.weight"], eps)
    attn = {k.removeprefix("self_attn."): a for k, a in w.items() if k.startswith("self_attn.")}
    x = x + numpy_mla(z, attn, p)[0]
    z = norm(x, w["post_attention_layernorm.weight"], eps)

    def dense(a, prefix, e=None):
        def linear(t, label):
            key = prefix+label+"_proj."
            matrix = w[key+"weight"]
            return t @ (matrix if e is None else matrix[e]).T + w.get(key+"bias", 0)
        g = linear(a, "gate")
        return linear(g/(1+np.exp(-g))*linear(a, "up"), "down")

    if "mlp.gate.weight" not in w:
        return x+dense(z, "mlp.")
    ids, probs = numpy_router(z, w["mlp.gate.weight"], p)
    out = dense(z, "mlp.shared_experts.") if p["n_shared_experts"] else np.zeros_like(x)
    for i, row in enumerate(ids):
        for e, weight in zip(row, probs[i]):
            out[i] += weight*dense(z[i], "mlp.experts.", e)
    return x+out


_MLA = r"""
__device__ float read_weight(const B* w,const unsigned* pairs,size_t row,int col,int K) {
    return pairs?panel_at((const unsigned*)w,pairs,row,col,K):float(w[row*K+col]);
}
// Consecutive threads own neighboring latent channels, so Uk reads are coalesced.
extern "C" __global__ void mla_absorb(const B* raw,const B* w,const unsigned* pairs,
    const float* freq,const int2* slots,B* q,int rows,int H,int nope,int V,float amp) {
    int idx=tid()/KD, j=tid()%KD;
    if(idx>=rows*H) return;
    raw+=idx*(nope+D);
    if(j<VD) {
        int base=idx%H*(nope+V);
        float sum=0;
        for(int i=0;i<nope;i++) sum=fmaf(float(raw[i]),read_weight(w,pairs,base+i,j,VD),sum);
        q[tid()]=B(sum);
    } else if(j-VD<D/2) {
        int c=j-VD;
        float2 z=rotate_pair(float(raw[nope+2*c]),float(raw[nope+2*c+1]),slots[idx/H].y*freq[c],amp);
        q[tid()]=B(z.x); q[tid()+D/2]=B(z.y);
    }
}
extern "C" __global__ void mla_append(const B* raw,const B* gain,const float* freq,const int2* slots,
    B* cache,int cap,int batch,float eps,float amp) {
    int r=blockIdx.x,t=threadIdx.x;
    int pos=slots[r].y;
    raw+=r*KD;
    B* dst=cache+((batch?size_t(r)*cap:0)+pos)*KD;
    __shared__ float sums[8];
    float sum=0;
    for(int i=t;i<VD;i+=256) sum=fmaf(float(raw[i]),float(raw[i]),sum);
    sum=warp_sum(sum);
    if(!(t%32)) sums[t/32]=sum;
    __syncthreads();
    if(t<32) {
        float total=warp_sum(t<8?sums[t]:0.f);
        if(!t) sums[0]=rsqrtf(total/VD+eps);
    }
    __syncthreads();
    for(int i=t;i<VD;i+=256) dst[i]=B(float(raw[i])*sums[0]*float(gain[i]));
    for(int i=t;i<D/2;i+=256) {
        float2 z=rotate_pair(float(raw[VD+2*i]),float(raw[VD+2*i+1]),pos*freq[i],amp);
        dst[VD+i]=B(z.x); dst[VD+D/2+i]=B(z.y);
    }
}
__device__ float matrix_dot(const B* x,const B* w,const unsigned* pairs,size_t row,int K) {
    if(!pairs) return row_dot(x,w+row*K,K);
    float sum=0;
    for(int j=tid()%32;j<K;j+=32) sum=fmaf(float(x[j]),read_weight(w,pairs,row,j,K),sum);
    return warp_sum(sum);
}
extern "C" __global__ void mla_expand(const B* ctx,const B* w,const unsigned* pairs,
    B* out,int count,int H,int nope,int V) {
    int i=tid()/32;
    if(i>=count) return;
    int row=i/V%H*(nope+V)+nope+i%V;
    float sum=matrix_dot(ctx+(i/V)*VD,w,pairs,row,VD);
    if(!(tid()%32)) out[i]=B(sum);
}
extern "C" __global__ void lite_experts(const B* x,const int* ids,const B* w,const unsigned* pairs,
    const B* up,const unsigned* up_pairs,void* out,int routes,int N,int K,int top) {
    int i=tid()/32, route=i/N;
    if(route>=routes) return;
    size_t row=size_t(ids[route])*N+i%N;
    x+=(up?route/top:route)*K;
    float val=matrix_dot(x,w,pairs,row,K);
    if(up) {
        float u=matrix_dot(x,up,up_pairs,row,K);
        if(!(tid()%32)) ((B*)out)[i]=B(val/(1.f+expf(-val))*u);
    } else if(!(tid()%32)) ((float*)out)[i]=val;
}
"""

KERNELS = pure_batch.KERNELS + ("mla_absorb", "mla_append", "mla_expand", "lite_experts")


def source(cfg, bf16=True):
    return pure_batch.source(cfg, bf16) + _MLA


class _DeepSeekV2Episode(pure_batch.Episode):
    def workspace(self, sizes, t):
        c, p = self.cfg, self.cfg.params
        f = max(c.ffn, c.moe_ffn*p["n_shared_experts"])
        sizes.update(qa=2*t*(p["q_lora_rank"] or 0), kv=2*t*c.cache_width,
                     raw=2*t*c.heads*(p["qk_nope_head_dim"]+c.head_dim),
                     values=2*t*c.heads*p["v_head_dim"], gate=2*t*f, up=2*t*f)

    def attention(self, i, prefix, rows, batch, seq):
        c, w, b, op = self.cfg, self.weights, self.buf, self.driver.launch
        p, h, d = c.params, c.heads, c.width
        n, v, rank = p["qk_nope_head_dim"], p["v_head_dim"], p["q_lora_rank"]
        if rank is None:
            self.linear(prefix+"q_proj", b["norm"], b["raw"], rows, h*(n+c.head_dim), d)
        else:
            self.linear(prefix+"q_a_proj", b["norm"], b["qa"], rows, rank, d)
            self.norm(prefix+"q_a_layernorm", b["qa"], b["qa"], rows, rank)
            self.linear(prefix+"q_b_proj", b["qa"], b["raw"], rows, h*(n+c.head_dim), rank)
        self.linear(prefix+"kv_a_proj_with_mqa", b["norm"], b["kv"], rows, c.cache_width, d)
        cache = b["cache"]+(i*self.batch_size+seq)*self.stride
        op("mla_append", rows, 256, (b["kv"], w[prefix+"kv_a_layernorm.weight"], w["freq"], b["slot"], cache),
           (self.capacity, int(batch), c.eps, c.amp))
        key = prefix+"kv_b_proj.weight"
        matrix = (w[key], w.get(key+".pairs"))
        op("mla_absorb", _ceil(rows*h*c.cache_width, 256), 256,
           (b["raw"], *matrix, w["freq"], b["slot"], b["q"]), (rows, h, n, v, c.amp))
        self.attend(rows, batch, cache, cache, c.windows[i], attention_scale(p))
        op("mla_expand", _ceil(rows*h*v, 4), 128, (b["context"], *matrix, b["values"]), (rows*h*v, h, n, v))
        self.linear(prefix+"o_proj", b["values"], b["norm"], rows, d, h*v, residual=True)

    def feed_forward(self, prefix, rows):
        c, b, w = self.cfg, self.buf, self.weights
        if prefix+"gate.weight" not in w:
            return self.dense(prefix, rows, c.ffn)
        self.route(prefix, rows)
        routes = rows*c.moe_top_k

        def matrix(label):
            key = prefix+"experts."+label+"_proj.weight"
            return w[key], w.get(key+".pairs")

        for label, src, dst, n, k in (("gate", "norm", "act", c.moe_ffn, c.width),
                                      ("down", "act", "down", c.width, c.moe_ffn)):
            up = matrix("up") if label == "gate" else (None, None)
            self.driver.launch("lite_experts", _ceil(routes*n, 4), 128,
                               (b[src], b["routes"], *matrix(label), *up, b[dst]), (routes, n, k, c.moe_top_k))
        shared = c.params["n_shared_experts"]*c.moe_ffn
        if shared:
            self.dense(prefix+"shared_experts.", rows, shared, shared=True)
        self.combine(rows, b["norm"] if shared else None)


class _DeepSeekV2BatchEpisode(_DeepSeekV2Episode, pure_batch.BatchEpisode):
    pass


Episode = _DeepSeekV2Episode
BatchEpisode = _DeepSeekV2BatchEpisode
