"""Stream physical GGUF and HF planes into the native CUDA decoder layout."""
from __future__ import annotations

from contextlib import ExitStack
import ctypes as ct
import math

import numpy as np

from selkie.weight_bundle import _maps, _planes, decode_gguf_blocks as _bundle_decode
from . import pure_serve_engine as native


def rotary_halves(a, head_dim):
    """Undo GGML's adjacent rotary pairs on both projection rows and biases."""
    return a.reshape(-1, head_dim//2, 2, *a.shape[1:]).swapaxes(1, 2).reshape(a.shape)


_LOCAL_BLOCK_BYTES = {"gguf_q4_1": 20, "gguf_q5_0": 22, "gguf_q5_1": 24, "gguf_q5_k": 176}


def decode_gguf_blocks(codes, fmt):
    """Decode the additional CUDA layouts until the shared reader supports them."""
    size = _LOCAL_BLOCK_BYTES.get(fmt)
    if size is None:
        return _bundle_decode(codes, fmt)
    if codes.dtype != np.uint8 or not codes.ndim or codes.shape[-1] % size:
        raise ValueError("invalid GGUF block layout")
    b = np.ascontiguousarray(codes).reshape(-1, size)
    d = b[:, :2].view("<f2").astype(np.float32)
    if fmt == "gguf_q5_k":
        dmin = b[:, 2:4].view("<f2").astype(np.float32)
        lo, hi, tail = np.split(b[:, 4:16], 3, axis=1)
        sc = np.concatenate((lo & 63, (tail & 15) | ((lo >> 6) << 4)), 1)
        mn = np.concatenate((hi & 63, (tail >> 4) | ((hi >> 6) << 4)), 1)
        qs = b[:, 48:].reshape(-1, 4, 32)
        q = np.stack((qs & 15, qs >> 4), axis=2).reshape(-1, 8, 32)
        q |= ((b[:, None, 16:48] >> np.arange(8, dtype=np.uint8)[:, None]) & 1) << 4
        x = (d * sc)[..., None] * q - (dmin * mn)[..., None]
    else:
        qs = b[:, -16:]
        q = np.concatenate((qs & 15, qs >> 4), axis=1)
        if fmt != "gguf_q4_1":
            q |= np.unpackbits(b[:, -20:-16], axis=1, bitorder="little") << 4
        if fmt == "gguf_q5_0":
            x = d * (q.astype(np.int8) - 16)
        else:
            x = d * q + b[:, 2:4].view("<f2").astype(np.float32)
    return x.reshape(*codes.shape[:-1], -1)


def gguf_to_q4_g64_numpy(codes, fmt, head_dim=0):
    a = decode_gguf_blocks(codes, fmt) if fmt.startswith("gguf_") else native._float32(codes)
    return native._pack_panel(rotary_halves(a, head_dim) if head_dim else a)


PANEL = r"""
__device__ float panel_at(const unsigned* w,const unsigned* pairs,size_t n,int k,int K) {
    unsigned word=w[(n/4*(K/8)+k/8)*4+n%4];
    unsigned pair=pairs[(n/4*(K/64)+k/64)*4+n%4];
    float2 sb=__half22float2(*((__half2*)&pair));
    return fmaf(q4_digit(word>>(4*(k%8))),sb.x,sb.y);
}
// Reuse each four-row panel across up to eight independent sequences.
extern "C" __global__ void panel_gemv_batch(const B* x,const uint4* w,const uint4* pairs,
    B* y,int rows,int N,int K) {
    int grid=(N+15)/16, p=(blockIdx.x%grid)*4+threadIdx.x/32, lane=threadIdx.x%32;
    int first=blockIdx.x/grid*8;
    if(p>=N/4) return;
    float sums[8][4]={};
    for(int j=lane;j<K/8;j+=32) {
        uint4 words=w[p*(K/8)+j], meta=pairs[p*(K/64)+j/8];
        #pragma unroll
        for(int m=0;m<8;m++) {
            if(first+m>=rows) break;
            uint4 a=((const uint4*)x)[(first+m)*(K/8)+j];
            #pragma unroll
            for(int r=0;r<4;r++) {
                float2 sb=__half22float2(((__half2*)&meta)[r]);
                #pragma unroll
                for(int c=0;c<8;c++) {
                    float val=fmaf(q4_digit(((unsigned*)&words)[r]>>(4*c)),sb.x,sb.y);
                    sums[m][r]=fmaf(float(((B*)&a)[c]),val,sums[m][r]);
                }
            }
        }
    }
    #pragma unroll
    for(int m=0;m<8;m++) {
        if(first+m>=rows) break;
        #pragma unroll
        for(int r=0;r<4;r++) {
            float value=warp_sum(sums[m][r]);
            if(!lane) y[(first+m)*N+4*p+r]=B(value);
        }
    }
}
"""

_FORMATS = ("gguf_q4_k", "gguf_q6_k", "gguf_q8_0", "gguf_q4_0", "f32", "fp16", "bf16",
            "gguf_q4_1", "gguf_q5_0", "gguf_q5_1", "gguf_q5_k")
_REPACK = r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>
using B=STORAGE;
using U=unsigned char;
__device__ float half_at(const U* p) { return __half2float(*(const __half*)p); }
__device__ float decode(const U* raw,int fmt,size_t index) {
    int j=index%256,l=j%32;
    if(fmt==0 || fmt==10) { // Q4_K, Q5_K
        const U* p=raw+index/256*(fmt==10 ? 176 : 144);
        int g=j/32,a=g%4;
        int sc=g<4?p[4+a]&63:(p[12+a]&15)|((p[4+a]>>6)<<4);
        int mn=g<4?p[8+a]&63:(p[12+a]>>4)|((p[8+a]>>6)<<4);
        int q=(p[(fmt==10 ? 48 : 16)+j/64*32+l]>>(4*(g%2)))&15;
        if(fmt==10) q|=((p[16+l]>>g)&1)<<4;
        return __fsub_rn(__fmul_rn(half_at(p)*sc,float(q)),half_at(p+2)*mn);
    }
    if(fmt==1) {
        const U* p=raw+index/256*210;
        int g=j/32%4;
        int low=(p[j/128*64+(g%2)*32+l]>>(4*(g/2)))&15;
        int hi=(p[128+j/128*32+l]>>(2*g))&3;
        return half_at(p+208)*int(((const signed char*)p)[192+j/16])*((low|(hi<<4))-32);
    }
    if(fmt==2) {
        const U* p=raw+index/32*34;
        return half_at(p)*int(((const signed char*)p)[2+l]);
    }
    if(fmt==3) {
        const U* p=raw+index/32*18;
        return half_at(p)*(((p[2+l%16]>>(4*(l/16)))&15)-8);
    }
    if(fmt==4) return ((const float*)raw)[index];
    if(fmt==5) return half_at(raw+2*index);
    if(fmt==7) { // Q4_1
        const U* p=raw+index/32*20;
        int q=(p[4+l%16]>>(4*(l/16)))&15;
        return half_at(p)*q+half_at(p+2);
    }
    if(fmt==8 || fmt==9) { // Q5_0, Q5_1
        int o=fmt==8 ? 2 : 4;
        const U* p=raw+index/32*(o+20);
        int q=(p[o+4+l%16]>>(4*(l/16)))&15;
        q|=((p[o+(l>>3)]>>(l&7))&1)<<4;
        return fmt==8 ? half_at(p)*(q-16) : half_at(p)*q+half_at(p+2);
    }
    return float(((const __nv_bfloat16*)raw)[index]);
}
extern "C" __global__ void gguf_repack(const U* raw,unsigned* out,unsigned* pairs,int* status,
    int fmt,int N,int K,int dim) {
    size_t idx=size_t(blockIdx.x)*blockDim.x+threadIdx.x, n=idx/(K/2);
    if(n>=size_t(N)) return;
    int lane=idx%32,g=idx/32%(K/64);
    size_t row=dim ? n/dim*dim+(n%(dim/2))*2+(n%dim)/(dim/2) : n;
    size_t start=row*K+g*64+lane*2;
    float x=decode(raw,fmt,start), y=decode(raw,fmt,start+1);
    if(!isfinite(x)||!isfinite(y)) atomicOr(status,1);
    if(!pairs) {
        B* dense=(B*)out+2*idx;
        dense[0]=B(x); dense[1]=B(y);
        return;
    }
    float lo=fminf(x,y),hi=fmaxf(x,y);
    for(int i=16;i;i/=2) {
        lo=fminf(lo,__shfl_xor_sync(~0u,lo,i));
        hi=fmaxf(hi,__shfl_xor_sync(~0u,hi,i));
    }
    float s=half(__fdiv_rn(hi-lo,15.f)), b=half(lo);
    if(!isfinite(s)||!isfinite(b)) atomicOr(status,1);
    if(s==0 && hi>lo) s=0x1p-24f;
    // pack_q4_g64 recovers pre-existing narrow half grids. Delegate just
    // those exceptional chunks to the oracle, including endpoint ties.
    if(s>0 && s<=fabsf(b)*0x1p-10f && !lane) atomicOr(status,2);
    unsigned a=s?unsigned(fminf(15.f,fmaxf(0.f,rintf(__fdiv_rn(x-b,s))))):0;
    unsigned c=s?unsigned(fminf(15.f,fmaxf(0.f,rintf(__fdiv_rn(y-b,s))))):0;
    unsigned word=a|(c<<4);
    word|=__shfl_down_sync(~0u,word,1)<<8;
    word|=__shfl_down_sync(~0u,word,2)<<16;
    if(!(lane%4)) out[(n/4*(K/8)+g*8+lane/4)*4+n%4]=word;
    if(!lane) ((__half2*)pairs)[(n/4*(K/64)+g)*4+n%4]=__floats2half2_rn(s,b);
}
"""


class Repack:
    """Reusable pinned buffer. A chunk never straddles a rotary head or panel."""
    def __init__(self, driver, bf16, owner, size=32 << 20):
        self.driver, self.size = driver, size
        self.host = driver.pinned(size, owner)
        self.device = driver.alloc(size+4, owner)
        src = _REPACK.replace("STORAGE", "__nv_bfloat16" if bf16 else "__half")
        driver.functions.update(driver._module(src, ("gguf_repack",)))

    def upload(self, raw, fmt, dst, pairs, k, dim):
        d, flag = self.driver, self.device+self.size
        if raw.nbytes > self.size or not raw.flags.c_contiguous:
            raise ValueError("invalid GGUF staging range")
        ct.memmove(self.host, raw.ctypes.data, raw.nbytes)
        d.write(self.device, self.host, raw.nbytes)
        native._check(d.lib.cuMemsetD32Async, ct.c_uint64(flag), 0, ct.c_size_t(1), d.stream)
        d.launch("gguf_repack", native._ceil(len(raw)*k, 512), 256, (self.device, dst, pairs, flag),
                 (_FORMATS.index(fmt), len(raw), k, dim))
        d.read(self.host, flag, 4)
        status = ct.c_int.from_address(self.host).value
        if status & 1:
            raise ValueError("nonfinite GGUF scale or Q4 parameter overflow")
        if status & 2:
            codes, meta = gguf_to_q4_g64_numpy(raw, fmt, dim)
            _copy(d, dst, codes)
            _copy(d, pairs, meta)


def _copy(driver, dst, a):
    a = np.ascontiguousarray(a)
    native._check(driver.lib.cuMemcpyHtoD_v2, ct.c_uint64(dst), ct.c_void_p(a.ctypes.data), ct.c_size_t(a.nbytes))


def _matrix(driver, weights, key, raw, fmt, shape, count, index, bf16, pack, dim, staging):
    n, k = shape
    packed = pack and key.endswith("_proj.weight") and n%4 == k%64 == 0
    if key not in weights:
        weights[key] = driver.alloc(count*n*k//2 if packed else count*n*k*2, driver.stack)
        if packed:
            weights[key+".pairs"] = driver.alloc(count*n*k//16, driver.stack)
    stride = math.lcm(4, dim or 1)
    # Bound host conversions as well as the wire bytes. A compressed chunk
    # can expand several times over in the FP32 fallback.
    budget = staging.size if staging else 32 << 20
    step = max(1, budget//max(raw[0].nbytes, 4*k)//stride)*stride
    for start in range(0, n, step):
        chunk = raw[start:start+step]
        offset = (index*n+start)*k
        dst = weights[key]+(offset//2 if packed else offset*2)
        meta = weights[key+".pairs"]+offset//16 if packed else None
        if staging and k%64 == 0 and chunk.nbytes <= staging.size:
            staging.upload(chunk, fmt, dst, meta, k, dim)
        else:
            if fmt.startswith("gguf_"):
                chunk = decode_gguf_blocks(chunk, fmt)
            if dim:
                chunk = rotary_halves(chunk, dim)
            if packed:
                codes, pairs = native._pack_panel(chunk)
                _copy(driver, dst, codes)
                _copy(driver, meta, pairs)
            else:
                _copy(driver, dst, native._cast(chunk, bf16))


def load_weights(driver, loaded, cfg, bf16):
    """Consume verified source bindings without materializing an expert stack on host."""
    from selkie.serve.hf_loader import load_hf_model
    if not hasattr(loaded, "bundle"):
        with load_hf_model(loaded, "cuda_cute", strict_backend=False) as model:
            return load_weights(driver, model, cfg, bf16)
    if loaded._closed:
        raise RuntimeError("HF checkpoint closed")
    weights = {}
    with ExitStack() as owner, _maps() as files:
        repack = loaded.source_format == "gguf" or cfg.quant_format == "q4_g64"
        staging = Repack(driver, bf16, owner) if repack else None
        _load_parts(driver, loaded, cfg, bf16, weights, staging, files)
    weights.setdefault("lm_head.weight", weights["model.embed_tokens.weight"])
    weights["freq"] = driver.upload(np.asarray(cfg.frequencies, np.float32))
    return weights


def _load_parts(driver, loaded, cfg, bf16, weights, staging, files):
    # Release all borrowed NumPy views before _maps advises and closes the shards.
    entries = loaded.bundle.entries
    bindings = loaded.lowered.weights
    pack = cfg.quant_format == "q4_g64"
    permute = loaded.source_format == "gguf" and cfg.family in ("llama", "mistral")
    for logical, parts in bindings.parts.items():
        if logical in bindings.aliases:
            continue
        key = logical if logical == "lm_head.weight" else "model."+logical
        for part in parts:
            if part.role == "scales" or part.offset:
                continue
            src = loaded._sources[part.source]
            entry = entries[src.name]
            fmt = entry.scheme.format
            planes = _planes(files, entry.parts[0][3], slice(None))
            raw = planes.codes
            if cfg.family == "gpt_oss" and ".experts." in key:
                # Preserve physical interleaving and both byte planes.
                dest = key.replace(".gate_proj.", ".gate_up_proj.")
                if part.role == "blocks":
                    if np.any(planes.scales == 255):
                        raise ValueError("invalid E8M0 exponent")
                    weights[dest] = driver.upload(np.ascontiguousarray(raw))
                    weights[dest+".scales"] = driver.upload(np.ascontiguousarray(planes.scales))
                elif part.transpose:
                    ptr = weights[dest] = driver.alloc(raw.size*2, driver.stack)
                    for a in raw:
                        _copy(driver, ptr, native._cast(a.T, bf16))
                        ptr += a.size*2
                else:
                    weights[dest] = driver.upload(np.ascontiguousarray(native._cast(raw, bf16)))
                continue
            if src.expert is not None:
                raw = raw[src.expert, slice(*src.rows)]
            dim = (cfg.head_dim if permute and (".attn_q." in src.name or ".attn_k." in src.name) else 0)
            shape = part.source_shape
            if len(shape) == 1 or ".mlp.gate." in key:
                a = decode_gguf_blocks(raw, fmt) if fmt.startswith("gguf_") else raw
                a = a.reshape(shape)
                if part.rows:
                    a = a[slice(*part.rows)]
                if dim:
                    a = rotary_halves(a, dim)
                fp32 = ".mlp.gate." in key or key.endswith(".sinks")
                a = native._float32(a) if fp32 else native._cast(a, bf16)
                weights[key] = driver.upload(np.ascontiguousarray(a))
            else:
                if part.rows:
                    raw = raw[slice(*part.rows)]
                _matrix(driver, weights, key, raw, fmt, (len(raw), shape[-1]), len(parts),
                        part.expert or 0, bf16, pack, dim, staging)
