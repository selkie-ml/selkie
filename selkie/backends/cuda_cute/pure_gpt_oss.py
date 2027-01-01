"""Native GPT-OSS. Expert blocks stay in E2M1/UE8M0 storage through decode."""
from __future__ import annotations

import numpy as np

from selkie.frontend.hf_coreir import _frequencies
from . import pure_batch
from .pure_serve_engine import _ceil, _float32


def byte_counts(cfg, vocab, batch=1, positions=None):
    if not isinstance(cfg, pure_batch.Decoder):
        config = cfg.to_dict() if hasattr(cfg, "to_dict") else cfg
        cfg = pure_batch.layout(config, "mxfp4_g32" if config.get("mxfp4", True) else "bf16")
    return pure_batch.byte_counts(cfg, vocab, batch, positions)


def numpy_mxfp4_dequant(blocks, scales):
    codes, exps = np.asarray(blocks, np.uint8), np.asarray(scales, np.uint8)
    if codes.size != exps.size*16 or np.any(exps == 255):
        raise ValueError("invalid MXFP4 groups or E8M0 exponent")
    levels = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
    nibbles = np.stack((codes & 15, codes >> 4), -1).reshape(*exps.shape, 32)
    values = np.concatenate((levels, -levels))[nibbles]
    with np.errstate(over="ignore"):
        return np.ldexp(values, exps.astype(np.int32)[..., None]-127).reshape(*exps.shape[:-1], -1)


def numpy_clamped_swiglu(gate, up, alpha=1.702, limit=7.):
    g = np.minimum(gate, limit)
    with np.errstate(over="ignore"):
        return (g/(1+np.exp(-alpha*g))) * (np.clip(up, -limit, limit)+1)


def softmax(x):
    x = np.exp(x-x.max(-1, keepdims=True))
    return x/x.sum(-1, keepdims=True)


def numpy_router(x, weight, bias, top_k=4):
    logits = np.asarray(x, np.float32) @ _float32(weight).T
    if bias is not None:
        logits += _float32(bias)
    ids = np.argsort(-logits, axis=-1, kind="stable")[..., :top_k]
    return ids, softmax(np.take_along_axis(logits, ids, -1))


def numpy_rope(x, params, start_pos=0, paired=False):
    inv, amp = _frequencies(params, x.shape[-1])
    angle = np.arange(start_pos, start_pos+len(x))[:, None, None]*np.array(inv)
    c, s = (amp*np.cos(angle)).astype(x.dtype), (amp*np.sin(angle)).astype(x.dtype)
    a, b = (x[..., ::2], x[..., 1::2]) if paired else np.split(x, 2, -1)
    return np.concatenate((a*c-b*s, a*s+b*c), -1)


def numpy_attention(q, k, v, sinks=None, window=0, start_pos=0, scale=None):
    """[time, heads, channels] queries and complete cache including this chunk."""
    repeats = q.shape[1]//k.shape[1]
    keys, values = (np.repeat(a, repeats, axis=1) for a in (k, v))
    scores = np.einsum("thd,shd->hts", q, keys)
    scores *= q.shape[-1]**-.5 if scale is None else scale
    distance = start_pos+np.arange(len(q))[:, None]-np.arange(len(k))
    scores[:, (distance < 0) | ((distance >= window) & (window > 0))] = -np.inf
    if sinks is not None:
        sink = np.broadcast_to(sinks[:, None, None], (*scores.shape[:2], 1))
        scores = np.concatenate((scores, sink), -1)
    return np.einsum("hts,shd->thd", softmax(scores)[..., :len(k)], values)


def norm(x, w, eps):
    return x/np.sqrt((x*x).mean(-1, keepdims=True)+eps)*w


def layer_weights(weights, layer):
    prefix = f"layers.{layer}."
    return {k.removeprefix("model.").removeprefix(prefix): v for k, v in weights.items()
            if k.removeprefix("model.").startswith(prefix)} or weights


def numpy_gpt_oss_layer(x, weights, params, layer=0):
    """FP32 oracle accepting canonical CoreIR arrays or physical safetensor keys."""
    p = getattr(params, "params", params)
    w = layer_weights(weights, layer)
    eps, h, kv, d = (p[k] for k in ("rms_norm_eps", "num_attention_heads", "num_key_value_heads", "head_dim"))
    z = norm(x, _float32(w["input_layernorm.weight"]), eps)

    def linear(label, a):
        key = "self_attn."+label+"_proj."
        return a @ _float32(w[key+"weight"]).T + (_float32(w[key+"bias"]) if key+"bias" in w else 0)

    q, k, v = (linear(label, z).reshape(len(x), heads, d) for label, heads in zip("qkv", (h, kv, kv)))
    types = p.get("layer_types")
    local = types[layer] == "sliding_attention" if types else layer%2 == 0
    context = numpy_attention(numpy_rope(q, p), numpy_rope(k, p), v, _float32(w["self_attn.sinks"]),
                              p["sliding_window"] if local else 0)
    x = x + linear("o", context.reshape(len(x), -1))
    z = norm(x, _float32(w["post_attention_layernorm.weight"]), eps)
    key = "mlp.router." if "mlp.router.weight" in w else "mlp.gate."
    ids, prob = numpy_router(z, w[key+"weight"], w[key+"bias"], p["num_experts_per_tok"])

    def expert(label, a, e):
        base = "mlp.experts."+label+"_proj"
        if base+".weight" in w:
            return _float32(w[base+".weight"][e]) @ a + _float32(w[base+".bias"][e])
        if base+"_blocks" in w:
            matrix = numpy_mxfp4_dequant(w[base+"_blocks"][e], w[base+"_scales"][e])
        else:
            matrix = _float32(w[base][e]).T
        return matrix @ a + _float32(w[base+"_bias"][e])

    result = np.zeros_like(x)
    for i, row in enumerate(ids):
        for e, coef in zip(row, prob[i]):
            if "mlp.experts.gate_proj.weight" in w:
                g, u = expert("gate", z[i], e), expert("up", z[i], e)
            else:
                pair = expert("gate_up", z[i], e)
                g, u = pair[::2], pair[1::2]
            act = numpy_clamped_swiglu(g, u, p.get("swiglu_alpha", 1.702), p.get("swiglu_limit", 7.))
            result[i] += coef*expert("down", act, e)
    return x+result


_MX = r"""
constexpr int TILE_M=8, TILE_K=1024;
__device__ __constant__ float E2M1[16]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f,
                                       -0.f,-.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};
__device__ float ue8m0(unsigned e) {
    return e ? __uint_as_float(e<<23) : __uint_as_float(0x00400000u);
}
__device__ float activation(float gate,float up,float alpha,float limit) {
    float g=fminf(gate,limit),u=fminf(fmaxf(up,-limit),limit);
    return (g/(1.f+expf(-alpha*g)))*(u+1.f);
}
// Each expert owns its ordered route list. Only the tile reservation order
// varies across launches. Outputs are always indexed by original route ID.
extern "C" __global__ void gpt_oss_build_schedule(const int* ids,int* tiles,int pairs,int E) {
    if(!threadIdx.x) tiles[0]=0;
    __syncthreads();
    for(int e=threadIdx.x;e<E;e+=blockDim.x) {
        int used=0,base=0;
        for(int i=0;i<pairs;i++) if(ids[i]==e) {
            if(!used) base=1+atomicAdd(tiles,1)*(TILE_M+1);
            tiles[base+1+used++]=i;
            tiles[base]=used;
            if(used==TILE_M) used=0;
        }
    }
}
#define EXPERT_ARGS const B* x,const uint4* blocks,const unsigned char* scales,const B* bias, \
    const int* ids,const int* tiles,void* out,int N,int K,int top,float alpha,float limit
#define EXPERT_PASS x,blocks,scales,bias,ids,tiles,out,N,K,top,alpha,limit

template<bool gate> __device__ void dense_expert(EXPERT_ARGS) {
    int route=tid()/32/N, n=tid()/32%N, lane=tid()%32;
    size_t row=(size_t(ids[route])*N+n)*(gate?2:1);
    const B* w=(const B*)blocks+row*K;
    x+=(gate?route/top:route)*K;
    float a=row_dot(x,w,K)+float(bias[row]);
    if(gate) {
        float b=row_dot(x,w+K,K)+float(bias[row+1]);
        if(!lane) ((B*)out)[route*N+n]=B(activation(a,b,alpha,limit));
    } else if(!lane) ((float*)out)[route*N+n]=a;
}
extern "C" __global__ void gpt_oss_dense_gate(EXPERT_ARGS) { dense_expert<true>(EXPERT_PASS); }
extern "C" __global__ void gpt_oss_dense_down(EXPERT_ARGS) { dense_expert<false>(EXPERT_PASS); }

template<bool gate,int M> __device__ void mx(EXPERT_ARGS) {
    extern __shared__ uint4 storage[];
    __shared__ float lut[16];
    if(threadIdx.x<16) lut[threadIdx.x]=E2M1[threadIdx.x];
    unsigned* cache=(unsigned*)storage;
    int grid=(N+7)/8,tile=blockIdx.x/grid,n=(blockIdx.x%grid)*8+threadIdx.x/32,lane=threadIdx.x%32;
    if(M>1 && tile>=tiles[0]) return;
    const int* desc=M>1 ? tiles+1+tile*(TILE_M+1) : nullptr;
    int count=M>1 ? desc[0] : 1, first=M>1 ? desc[1] : tile;
    size_t row=(size_t(ids[first])*N+n)*(gate?2:1);
    float a[M]={},b[M]={};
    int stride=M==1 ? min(K,16384) : TILE_K;
    for(int start=0;start<K;start+=stride) {
        int width=min(stride,K-start);
        // Keep a warp within one row even on the last partial K tile.
        int pitch=((width+255)/256)*32;
        for(int j=threadIdx.x;j<count*pitch;j+=blockDim.x) {
            int m=j/pitch,col=j%pitch;
            if(col>=width/8) continue;
            int route=M>1?desc[1+m]:first;
            uint4 a8=((const uint4*)x)[((gate?route/top:route)*K+start)/8+col];
            // Each lane reads a different 32-element group. XOR the word
            // within the group so all 32 shared-memory banks participate.
            int group=col/4, swizzle=(group/2)&15;
            int base=m*(stride/2)+group*16;
            #pragma unroll
            for(int i=0;i<4;i++)
                cache[base+((col%4*4+i)^swizzle)]=((unsigned*)&a8)[i];
        }
        __syncthreads();
        if(n<N) for(int g=lane;g<width/32;g+=32) {
            size_t idx=row*(K/32)+start/32+g;
            uint4 w=blocks[idx],u={};
            float scale=ue8m0(scales[idx]),us=0;
            if(gate) { u=blocks[idx+K/32]; us=ue8m0(scales[idx+K/32]); }
            // Decode one word for the entire tile. Keep each 32-term dot
            // in order and apply UE8M0 only once per group.
            float dot[M]={},up[M]={};
            #pragma unroll
            for(int q=0;q<4;q++) {
                float wv[8],uv[8];
                #pragma unroll
                for(int j=0;j<8;j++) {
                    wv[j]=lut[(((unsigned*)&w)[q]>>(4*j))&15];
                    if(gate) uv[j]=lut[(((unsigned*)&u)[q]>>(4*j))&15];
                }
                #pragma unroll
                for(int m=0;m<M;m++) if(m<count) {
                    int base=m*(stride/2)+g*16;
                    #pragma unroll
                    for(int i=0;i<4;i++) {
                        unsigned pair=cache[base+((q*4+i)^((g/2)&15))];
                        #pragma unroll
                        for(int j=0;j<2;j++) {
                            float v=float(((B*)&pair)[j]);
                            dot[m]=fmaf(v,wv[2*i+j],dot[m]);
                            if(gate) up[m]=fmaf(v,uv[2*i+j],up[m]);
                        }
                    }
                }
            }
            #pragma unroll
            for(int m=0;m<M;m++) if(m<count) {
                a[m]=fmaf(dot[m],scale,a[m]);
                if(gate) b[m]=fmaf(up[m],us,b[m]);
            }
        }
        __syncthreads();
    }
    if(n>=N) return;
    #pragma unroll
    for(int m=0;m<M;m++) {
        if(m>=count) break;
        int route=M>1?desc[1+m]:first;
        float v=warp_sum(a[m])+float(bias[row]);
        if(gate) {
            float u=warp_sum(b[m])+float(bias[row+1]);
            if(!lane) ((B*)out)[route*N+n]=B(activation(v,u,alpha,limit));
        } else if(!lane) ((float*)out)[route*N+n]=v;
    }
}
extern "C" __global__ void gpt_oss_mxfp4_gate_up_swiglu(EXPERT_ARGS) { mx<true,1>(EXPERT_PASS); }
extern "C" __global__ void gpt_oss_mxfp4_down(EXPERT_ARGS) { mx<false,1>(EXPERT_PASS); }
extern "C" __global__ __launch_bounds__(256,3) void gpt_oss_mxfp4_gate_up_swiglu_grouped(EXPERT_ARGS) {
    mx<true,TILE_M>(EXPERT_PASS);
}
extern "C" __global__ void gpt_oss_mxfp4_down_grouped(EXPERT_ARGS) { mx<false,TILE_M>(EXPERT_PASS); }
"""

KERNELS = pure_batch.KERNELS + (
    "gpt_oss_build_schedule", "gpt_oss_dense_gate", "gpt_oss_dense_down",
    "gpt_oss_mxfp4_gate_up_swiglu", "gpt_oss_mxfp4_down",
    "gpt_oss_mxfp4_gate_up_swiglu_grouped", "gpt_oss_mxfp4_down_grouped")


def source(cfg, bf16=True):
    return pure_batch.source(cfg, bf16) + _MX


def max_tiles(pairs, experts):
    # Each nonempty expert can waste at most seven slots, even for E > 128.
    return (pairs+7*min(pairs, experts))//8


class Episode(pure_batch.Episode):
    def workspace(self, sizes, t):
        sizes["tiles"] = 4*(1+9*max_tiles(t*self.cfg.moe_top_k, self.cfg.moe_experts))

    def feed_forward(self, prefix, rows):
        c, b, w, driver = self.cfg, self.buf, self.weights, self.driver
        self.route(prefix, rows)
        top, e = c.moe_top_k, c.moe_experts
        pairs = rows*top
        grouped = rows > 1 and c.quant_format == "mxfp4_g32"
        if grouped:
            driver.launch("gpt_oss_build_schedule", 1, 128, (b["routes"], b["tiles"]), (pairs, e))
        for label, src, dst, n, k in (("gate_up", "norm", "act", c.ffn, c.width),
                                      ("down", "act", "down", c.width, c.ffn)):
            key = prefix+"experts."+label+"_proj."
            scale = w.get(key+"weight.scales")
            args = (b[src], w[key+"weight"], scale, w[key+"bias"], b["routes"], b["tiles"], b[dst])
            dims = (n, k, top, float(c.params["swiglu_alpha"]), float(c.params["swiglu_limit"]))
            if scale:
                name = "gpt_oss_mxfp4_"+("down" if label == "down" else "gate_up_swiglu")
                count = max_tiles(pairs, e) if grouped else top
                driver.launch_grid(name+("_grouped" if grouped else ""), (_ceil(n, 8)*count,), (256,),
                                   args, dims, dynamic_smem=16384 if grouped else 2*min(k, 16384))
            else:
                name = "gpt_oss_dense_"+("down" if label == "down" else "gate")
                driver.launch(name, pairs*n, 32, args, dims)
        self.combine(rows)


class BatchEpisode(Episode, pure_batch.BatchEpisode):
    pass
