"""Cascade ABI 3. Q[B,M,H,D], shared KV[P,KV,D], private KV[B,S,KV,D].

The shared prefix uses canonical token indices. Each independent prefix band
uses its own plane of P tokens. Partial records hold a natural-log peak,
mass, poison flag, padding and the unnormalized FP32 numerator.
"""
from __future__ import annotations

from hashlib import sha256
import math
import struct

import numpy as np

from .cascade_mma import CASCADE_V3_MMA

CASCADE_V3_ABI = 3
V3_MAX_BUCKET_M = 32
V3_MAX_SPLITS = 64
V3_PARTIAL_PAD = 4
_INT_MAX = 2**31 - 1
_ARGS = ("q", "pk", "pv", "sk", "sv", "plen", "slen", "active_m", "tree",
         "positions", "partial", "out", "B", "M", "P", "S", "lo")
_PASSES = ("prefix_pass1", "suffix_merge_small", "suffix_merge_pass2", "single_pass",
           "suffix_merge_small_tc")
P2_VARIANTS = ("tc_keystripe", "simt_async", "simt_direct")


def _p2_async(variant, asynchronous):
    if variant not in ("auto", *P2_VARIANTS):
        raise ValueError("invalid p2_variant")
    if variant in ("simt_async", "simt_direct"):
        return variant == "simt_async"
    return asynchronous


def _integer(x, low=0, high=_INT_MAX):
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or not low <= int(x) <= high:
        raise ValueError(f"expected integer in [{low}, {high}], got {x!r}")
    return int(x)


def v3_control_layout(batch_size, bucket_m) -> dict:
    b, m = _integer(batch_size, 1, 65535), _integer(bucket_m, 1, V3_MAX_BUCKET_M)
    layout = {}
    offset = 0
    for name, width in (("plen", 4), ("slen", 4), ("active_m", 4),
                        ("positions", 4*m), ("tree_mask", 8*m)):
        layout[name] = offset
        offset = (offset + width*b + 15) & ~15
    layout["total_bytes"] = offset
    return layout


def _vector(values, n, low=0, high=_INT_MAX):
    a = np.asarray(values, dtype=object)
    if a.size != n or a.ndim != 1:
        raise ValueError(f"expected {n} elements")
    return tuple(_integer(v, low, high) for v in a)


def _matrix(values, b, m, low, high):
    a = np.asarray(values, dtype=object)
    if a.shape not in ((b*m,), (b, m)):
        raise ValueError("invalid [B,M] controls")
    return _vector(a.ravel(), b*m, low, high)


def pack_v3_controls(bucket_m, plen, slen_committed, active_m, positions, tree_mask) -> bytes:
    b, m = len(plen), bucket_m
    layout = v3_control_layout(b, m)
    live = _vector(active_m, b, 0, m)
    committed = _vector(slen_committed, b)
    slen = tuple(_integer(s+n) for s, n in zip(committed, live))
    fields = (_vector(plen, b), slen, live, _matrix(positions, b, m, -2**31, _INT_MAX),
              _matrix(tree_mask, b, m, 0, 2**64-1))
    buf = bytearray(layout["total_bytes"])
    for name, values in zip(layout, fields):
        code = "Q" if name == "tree_mask" else "i"
        struct.pack_into(f"<{len(values)}{code}", buf, layout[name], *values)
    return bytes(buf)


def _geometry(arch, h, kv, d, splits):
    if arch not in {f"sm{sep}{cc}" for sep in ("", "_")
                    for cc in ("80", "89", "90", "100", "103", "103a")}:
        raise ValueError("unsupported CUDA architecture")
    _integer(splits, 1, V3_MAX_SPLITS)
    if _integer(h, 1) % _integer(kv, 1) or h//kv > _INT_MAX//32:
        raise ValueError("invalid head grouping")
    if _integer(d) not in (64, 128):
        raise ValueError("v3 Tensor Cores require head_dim 64 or 128 (256 unsupported)")


def _smem(d, tile, stages, asynchronous, tile_k):
    tensor = 2*d*(64 + 2*tile*stages) + 4*tile*stages
    tile_k = (tile_k+3)//4*4
    small = max(32*tile_k*d if asynchronous else 0, 8*4*(d+4)*4)
    return tensor, small, tensor, tensor, 4*18*d*4


def _names(dtype):
    tag = "f16" if dtype == "fp16" else "bf16"
    return tuple(f"selkie_cascade_v3_{p}_active_m_{tag}" for p in _PASSES)


_SIGNATURE = """const unsigned short* q, const unsigned short* pk, const unsigned short* pv,
    const unsigned short* sk, const unsigned short* sv, const int* plen, const int* slen,
    const int* active_m, const unsigned long long* tree, const int* positions,
    float* partial, OutT* out, int B, int M, int P, int S, int lo"""


def _mapping(bands):
    # Tile each physical band independently, even when two stream groups
    # at the same level have unequal spans or share a query tile boundary.
    plane_cases, tile_cases = [], []
    for i, (first, stop, _, _, level) in enumerate(bands):
        plane_cases.append(f"if (l=={level} && b>={first} && b<{stop}) return {i};")
        tile_cases.append(f"""
    n=(Index({stop-first})*M*G+Q-1)/Q;
    if (z<n) {{
        level={level}; plane={i}; base=Index({first})*M*G+z*Q;
        end=Index({stop})*M*G;
        if (end>base+Q) end=base+Q;
        return;
    }}
    z-=n;""")
    default = "" if bands else """
    n=(Index(B)*M*G+Q-1)/Q;
    level=plane=int(z/n);
    base=(z%n)*Q; end=Index(B)*M*G;
    if (end>base+Q) end=base+Q;"""
    return f"""
DEV int plane_for(int l, int b) {{
    {" ".join(plane_cases)}
    return l;
}}
DEV void prefix_tile(Index z, int B, int M, Index& base, Index& end, int& level, int& plane) {{
    Index n;
    {"".join(tile_cases)}{default}
}}
"""


def emit_cascade_v3_source(arch, *, n_heads, kv_heads, head_dim, prefix_kv_splits,
                           input_dtype="bf16", output_dtype="fp32", exact_pv=True,
                           sanitize_poison=True, p1_kv_tile=16, p1_stages=3, p2_async=True,
                           p2_tile_k=4, q_macro=64, window=None, block_threads=128,
                           levels=1, p2_variant="auto", _bands=()) -> str:
    _geometry(arch, n_heads, kv_heads, head_dim, prefix_kv_splits)
    if input_dtype not in ("bf16", "fp16") or output_dtype not in ("fp32", "bf16", "fp16"):
        raise ValueError("invalid v3 dtype")
    if any(type(x) is not bool for x in (exact_pv, sanitize_poison, p2_async)):
        raise ValueError("expected boolean kernel options")
    p2_async = _p2_async(p2_variant, p2_async)
    if (_integer(p1_kv_tile) not in (16, 32) or _integer(p1_stages) not in (2, 3)
            or _integer(block_threads) != 128 or _integer(q_macro) not in (16, 32, 64)):
        raise ValueError("invalid v3 tile geometry")
    _integer(p2_tile_k, 1, 8)
    _integer(levels, 1, 3)
    if window is not None:
        _integer(window, 1)
    sizes = _smem(head_dim, p1_kv_tile, p1_stages, p2_async, p2_tile_k)
    constants = f"""
constexpr int H={n_heads}, KV={kv_heads}, G=H/KV, D={head_dim}, SK={prefix_kv_splits};
constexpr int Q={q_macro}, TILE={p1_kv_tile}, STAGES={p1_stages}, LEVELS={levels};
constexpr int WINDOW={window or 0}, TILE_K={p2_tile_k};
constexpr bool ASYNC={str(p2_async).lower()}, SANITIZE={str(sanitize_poison).lower()};
constexpr bool ExactPV={str(exact_pv).lower()};
constexpr DtypeTag DT={input_dtype.upper()};
constexpr int OUTPUT={("bf16", "fp16", "fp32").index(output_dtype)};
using OutT = {"float" if output_dtype == "fp32" else "unsigned short"};
"""
    # Band boundaries are static. A missing plane is the identity.
    if _bands:
        body = "".join(f"    if (level=={level} && b>={first} && b<{stop}) "
                       f"return make_int2({lo},{hi});\n"
                       for first, stop, lo, hi, level in _bands)
        body += "    return make_int2(0,0);"
    else:
        body = "    return make_int2(int(Index(P)*level/LEVELS),int(Index(P)*(level+1)/LEVELS));"
    constants += "DEV int2 bounds(int level, int b, int P) {\n" + body + "\n}\n"
    constants += _mapping(_bands)
    engines = ("tensor<0>", "small", "tensor<1>", "tensor<2>", "small_tc")
    entries = []
    for name, engine, size in zip(_names(input_dtype), engines, sizes):
        # Restrict the cap to the measured decode geometry. In particular,
        # signed window arithmetic extends the live range of both row bounds.
        capped = (engine == "tensor<0>" and window is None and not _bands and levels == 1
                  and (n_heads, kv_heads, head_dim, q_macro) == (32, 8, 128, 64)
                  and prefix_kv_splits in (2, 4, 8) and exact_pv == sanitize_poison)
        cap = "__maxnreg__(128) " if capped else ""
        area = ("extern __shared__ __align__(16) unsigned char area[]" if size > 49152 else
                f"__shared__ __align__(16) unsigned char area[{size}]")
        entries.append(f"""
extern "C" __global__ void {cap}{name}({_SIGNATURE}) {{
    {area};
    if (M<1 || M>32 || (WINDOW && !positions)) return;
    {engine}(area, {", ".join(_ARGS)});
}}
""")
    code = (_COMMON + _TENSOR + _SMALL_TC + _SMALL).replace("@ARGS@", _SIGNATURE)
    return CASCADE_V3_MMA + constants + code + "".join(entries)


_COMMON = r"""
constexpr int P_STRIDE = D + 4, L = D/8;
constexpr unsigned FULL_MASK = (L == 32) ? ~0u : ((1u << L) - 1u);
constexpr float LOG2E = 1.4426950408889634f;
#define empty __uint_as_float(0xff800000u)
#define invalid __uint_as_float(0x7fc00000u)

DEV float exp2_fast(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}
DEV Index offset(Index z, int kv) { return (z/G*H + Index(kv)*G + z%G)*D; }
DEV Index record(int level, int kv, int split, Index rows, Index z) {
    return (((Index(level)*KV+kv)*SK+split)*rows+z)*P_STRIDE;
}
DEV int live_count(const int* active_m, int b, int M) {
    return active_m ? max(0,min(M,active_m[b])) : M;
}
DEV long long window_left(const int* pos, int live, int candidate, int p, int history) {
    if (!WINDOW || candidate<0) return 0;
    long long origin = pos[0];
    for (int i=1;i<live;++i) if (pos[i]<origin) origin=pos[i];
    long long x_i = (long long)p + history + pos[candidate] - origin;
    return x_i + 1 - WINDOW;
}
DEV bool allowed(int col, int history, int live, int candidate, Mask bits,
                 int p, const int* pos, long long left) {
    if (candidate<0) return false;
    int u=col-history;
    if (u<0) return !WINDOW || (long long)p+col>=left;
    return u >= 0 && u < 64 && u < live && u <= candidate && ((bits >> u) & 1ull)
        && (!WINDOW || ((long long)pos[u] >= (long long)pos[candidate]+1-WINDOW
                        && pos[u]<=pos[candidate]));
}

DEV void output_pair(OutT* dst, float x, float y) {
    if constexpr (OUTPUT==2) *reinterpret_cast<float2*>(dst)=make_float2(x,y);
    else *reinterpret_cast<unsigned*>(dst)=pack_pair_t<OUTPUT==1 ? FP16 : BF16>(x,y);
}
DEV void output4(OutT* dst, float4 v, float mass, bool poison) {
    if (poison || mass<=0) {
        float x=poison ? invalid : 0.f;
        output_pair(dst,x,x);
        output_pair(dst+2,x,x);
        return;
    }
    float a=1.f/mass;
    output_pair(dst,v.x*a,v.y*a);
    output_pair(dst+2,v.z*a,v.w*a);
}
struct State {
    float peak=empty, mass=0.f;
    bool poison=false;
    DEV float2 update(float top, float weight, bool bad) {
        float next=fmaxf(peak,top);
        float a=mass>0 ? exp2_fast(peak-next) : 0.f;
        float b=weight>0 ? exp2_fast(top-next) : 0.f;
        mass=fmaf(a,mass,b*weight);
        peak=next;
        poison |= bad;
        return make_float2(a,b);
    }
    DEV void publish(float* p) {
        *reinterpret_cast<float4*>(p)=make_float4(mass>0 ? peak/LOG2E : empty,
                                                   mass,float(poison),0.f);
    }
};
DEV void combine(float4& v, float4 t, float2 ab) {
    v.x=fmaf(ab.y,t.x,ab.x*v.x);
    v.y=fmaf(ab.y,t.y,ab.x*v.y);
    v.z=fmaf(ab.y,t.z,ab.x*v.z);
    v.w=fmaf(ab.y,t.w,ab.x*v.w);
}
template<int N, int STEP>
DEV void merge(State& state, float4 (&v)[N], const float* p, int col) {
    float m_part = p[0], l_part = p[1];
    bool bad = p[2] != 0.f;
    if (l_part > 0.0f && m_part > empty) {
        if (!isfinite(m_part)) {
            state.poison = true;
            return;
        }
        float2 ab=state.update(m_part*LOG2E,l_part,bad);
        #pragma unroll
        for (int i=0;i<N;++i)
            combine(v[i],*reinterpret_cast<const float4*>(p + 4 + col + i*STEP),ab);
    } else if (bad && (isnan(m_part) || m_part == -empty)) {
        state.poison = true;
    }
}
template<int N, int STEP>
DEV void prefix_merge(State& state, float4 (&v)[N], int col, const float* partial,
                      int kv, Index rows, Index z, int b, int P, int lo, int stop, long long left) {
    if (stop<=lo || left>=stop) return;
    for (int level=0;level<LEVELS;++level) {
        int2 span=bounds(level,b,P);
        if (span.y<=lo || span.x>=stop || left>=span.y) continue;
        const float* base=partial+record(level,kv,0,rows,z);
        if constexpr (SK==1 || SK==2 || SK==4 || SK==8) {
            #pragma unroll
            for (int s=0;s<SK;++s) merge<N,STEP>(state,v,base+rows*s*P_STRIDE,col);
        } else {
            #pragma unroll 1
            for (int s=0;s<SK;++s) merge<N,STEP>(state,v,base+rows*s*P_STRIDE,col);
        }
    }
}
"""


_TENSOR = r"""
DEV int sector(int row, int col) { return row*D+8*(col^(row&7)); }

// The producer also cleans its own sector after wait_group. No other warp
// reads it until the tile barrier. Only write sectors with invalid operands.
DEV bool clean_sector(U16* dst) {
    uint4 v=*reinterpret_cast<uint4*>(dst);
    if (!(is_nonfinite_pair_16<DT>(v.x) | is_nonfinite_pair_16<DT>(v.y) |
          is_nonfinite_pair_16<DT>(v.z) | is_nonfinite_pair_16<DT>(v.w))) return false;
    clean_pair<DT>(v.x); clean_pair<DT>(v.y); clean_pair<DT>(v.z); clean_pair<DT>(v.w);
    *reinterpret_cast<uint4*>(dst)=v;
    return true;
}

// Two adjacent lanes exchange one pair each to transform two m16n8
// fragments into aligned four-channel records. The exchange stays in a quad.
DEV float4 regroup(float x, float y, float z, float w, int lane) {
    bool odd=lane&1;
    unsigned mask=0xfu << (lane&~3);
    float u=__shfl_xor_sync(mask,odd ? x : z,1);
    float v=__shfl_xor_sync(mask,odd ? y : w,1);
    return odd ? make_float4(u,v,z,w) : make_float4(x,y,u,v);
}

template<int Pass> DEV void tensor(unsigned char* area, @ARGS@) {
    auto queries=reinterpret_cast<U16*>(area);
    auto keys=reinterpret_cast<U16 (*)[TILE*D]>(queries+64*D);
    auto vals=keys+STAGES;
    auto bad_tok=reinterpret_cast<unsigned (*)[TILE]>(vals+STAGES);
    int tid=threadIdx.x, warp=tid/32, lane=tid%32, g=lane/4, j=lane%4;
    int kv=blockIdx.x, stream=Pass==0 ? 0 : blockIdx.y, split=blockIdx.y;
    Index rows=Index(B)*M*G;
    int level=0, plane=0;
    Index base=Index(stream)*M*G, end=base+Index(M)*G;
    if constexpr (Pass==0) {
        prefix_tile(blockIdx.z,B,M,base,end,level,plane);
        stream=int(base/(M*G));
    }
    lo=min(P,max(0,lo));
    float scale_log2e = rsqrtf(float(D)) * 1.4426950408889634f;
    for (Index first=base;first<end;first+=64) {
        for (int i=tid;i<64*L;i+=128) {
            int r=i/L;
            Index z=first+r;
            copy16(queries+sector(r,i%L),z<end ? q+offset(z,kv)+8*(i%L) : q,z<end);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        // The grid.z admission bound limits row IDs to 65535*64. Tensor
        // offsets still widen to Index before multiplication.
        unsigned z0=first+warp*16+g;
        int stop[2], candidate[2];
        long long lower[2]={};
        Mask bits[2]={};
        State state[2];
        float acc[L][4]={};
        #pragma unroll
        for (int r=0;r<2;++r) {
            unsigned z=z0+8*r;
            int b=int(z/(M*G)), m=int(z/G%M);
            int live=z<end ? live_count(active_m,b,M) : 0;
            candidate[r]=m<live ? m : -1;
            stop[r]=m<live ? min(P,plen[b]) : 0;
            if (Pass!=0 && tree && m<live) bits[r]=tree[z/G];
            if (WINDOW && m<live) {
                int hist=max(0,min(S,slen[b])-(tree ? live : 0));
                lower[r]=window_left(positions+Index(b)*M,live,m,stop[r],hist);
            }
        }
        int live=live_count(active_m,stream,M);
        const int* pos=WINDOW ? positions+Index(stream)*M : nullptr;
        #pragma unroll 1
        for (int phase=Pass==1 ? LEVELS : 0;phase<=(Pass==0 ? 0 : LEVELS);++phase) {
            bool suffix=phase==LEVELS;
            int lev=Pass==0 ? level : phase;
            int2 span=bounds(lev,stream,P);
            int left=suffix ? 0 : max(lo,span.x);
            int limit=suffix ? min(S,slen[stream]) : span.y;
            if constexpr (Pass==0) {
                int len=max(0,limit-left);
                limit=left+int(Index(len)*(split+1)/SK);
                left+=int(Index(len)*split/SK);
            } else if (!suffix) limit=min(limit,plen[stream]);
            if (limit<=left) continue;
            int history=tree ? max(0,limit-live) : limit;
            int stop_min=limit;
            if (SANITIZE && Pass==0 && !WINDOW && !tree) {
                int last=int((end-1)/(M*G));
                for (int b=stream;b<=last;++b) stop_min=min(stop_min,plen[b]);
            }
            Index origin=Index(suffix ? stream : (Pass==0 ? plane : plane_for(lev,stream)))
                         *(suffix ? S : P);
            const U16 *k=suffix ? sk : pk, *v=suffix ? sv : pv;
            auto stage=[&](unsigned t,int ping) {
                if (t<limit) {
                    #pragma unroll 1
                    for (int i=tid;i<TILE*L;i+=128) {
                        int r=i/L, off=sector(r,i%L);
                        bool valid=t+r<limit;
                        Index idx=((origin+t+r)*KV+kv)*D+8*(i%L);
                        copy16(keys[ping]+off,valid ? k+idx : k,valid);
                        copy16(vals[ping]+off,valid ? v+idx : v,valid);
                    }
                }
                // Empty groups at the tail keep wait depth constant.
                asm volatile("cp.async.commit_group;" ::: "memory");
            };
            #pragma unroll
            for (int i=0;i<STAGES-1;++i) stage(Index(left)+i*TILE,i);
            int ping=0;
            #pragma unroll 1
            for (unsigned start=left;start<limit;start+=TILE,ping=(ping+1)%STAGES) {
                if constexpr (STAGES==3) asm volatile("cp.async.wait_group 1;" ::: "memory");
                else asm volatile("cp.async.wait_group 0;" ::: "memory");
                bool interior=!tree && WINDOW==0 && start+TILE<=stop_min;
                bool bad_any=false;
                if constexpr (SANITIZE) {
                    #pragma unroll 1
                    for (int i=tid;i<TILE*L;i+=128) {
                        int off=sector(i/L,i%L);
                        bool bad=clean_sector(keys[ping]+off) | clean_sector(vals[ping]+off);
                        if (interior) bad_any |= bad;
                        else {
                            unsigned mask=__ballot_sync(~0u,bad);
                            if (i%L==0) bad_tok[ping][i/L]=(mask>>lane)&FULL_MASK;
                        }
                    }
                    bad_any=__syncthreads_or(bad_any);
                } else __syncthreads();
                // The same barrier releases the previous slot for its next producer.
                stage(start+(STAGES-1)*TILE,(ping+STAGES-1)%STAGES);
                if (first+16*warp>=end) continue;
                #pragma unroll 1
                for (int sub=0;sub<TILE;sub+=16) {
                    float score[8]={};
                    #pragma unroll 1
                    for (int d=0;d<D/16;++d) {
                        unsigned a[4], b[4];
                        load16(queries+sector(16*warp+(lane&15),2*d+lane/16),a);
                        load16(keys[ping]+sector(sub+(lane&7)+8*(lane/16),2*d+(lane/8&1)),b);
                        mma16<DT>(score,a,b);
                        mma16<DT>(score+4,a,b+2);
                    }
                    float alpha[2];
                    #pragma unroll
                    for (int r=0;r<2;++r) {
                        float top=state[r].peak;
                        bool bad=false;
                        #pragma unroll
                        for (int t=0;t<4;++t) {
                            int idx=2*r+4*(t/2)+t%2, token=sub+8*(t/2)+2*j+t%2;
                            unsigned col=start+token;
                            bool ok=col<limit && (suffix
                                ? allowed(int(col),history,live,candidate[r],bits[r],stop[r],pos,lower[r])
                                : col<stop[r] && (!WINDOW || (long long)col>=lower[r]));
                            bool finite=isfinite(score[idx]);
                            bad |= ok && (!finite || (SANITIZE && (interior ? bad_any : bad_tok[ping][token])));
                            score[idx]=ok ? (finite ? score[idx]*scale_log2e : 0.f) : empty;
                            top=fmaxf(top,score[idx]);
                        }
                        state[r].poison |= (__ballot_sync(~0u,bad)&(0xfu<<(4*g)))!=0;
                        top=quad_max(top);
                        alpha[r]=state[r].mass>0 ? exp2_fast(state[r].peak-top) : 0.f;
                        state[r].peak=top;
                        float sum=0.f;
                        #pragma unroll
                        for (int t=0;t<4;++t) {
                            int idx=2*r+4*(t/2)+t%2;
                            score[idx]=score[idx]==empty ? 0.f : exp2_fast(score[idx]-top);
                            sum+=score[idx];
                        }
                        state[r].mass=state[r].mass*alpha[r]+quad_sum(sum);
                    }
                    unsigned hi[4], low[4];
                    #pragma unroll
                    for (int i=0;i<4;++i) {
                        if constexpr (ExactPV) split16_t<DT>(score[2*i],score[2*i+1],hi[i],low[i]);
                        else hi[i]=pack_pair_t<DT>(score[2*i],score[2*i+1]);
                    }
                    #pragma unroll
                    for (int f=0;f<L;++f) {
                        unsigned b[2];
                        trans16(vals[ping]+sector(sub+(lane&15),f),b);
                        #pragma unroll
                        for (int i=0;i<4;++i) acc[f][i]*=alpha[i/2];
                        mma16<DT>(acc[f],hi,b);
                        if constexpr (ExactPV) mma16<DT>(acc[f],low,b);
                    }
                }
            }
            __syncthreads();
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        #pragma unroll
        for (int r=0;r<2;++r) {
            unsigned z=z0+8*r;
            if (z>=end) continue;
            int col=(j&1)*8+(j/2)*4;
            float4 vec[L/2];
            constexpr int step=16;
            float a=pv_unscale<DT,ExactPV>();
            #pragma unroll
            for (int i=0;i<L/2;++i)
                vec[i]=regroup(acc[2*i][2*r]*a,acc[2*i][2*r+1]*a,
                               acc[2*i+1][2*r]*a,acc[2*i+1][2*r+1]*a,lane);
            if constexpr (Pass==0) {
                float* p=partial+record(level,kv,split,rows,z);
                if (!j) state[r].publish(p);
                #pragma unroll
                for (int i=0;i<L/2;++i)
                    *reinterpret_cast<float4*>(p + 4 + col + step*i)=vec[i];
            } else {
                if constexpr (Pass==1)
                    prefix_merge<L/2,step>(state[r],vec,col,partial,kv,rows,z,stream,P,lo,stop[r],lower[r]);
                #pragma unroll
                for (int i=0;i<L/2;++i)
                    output4(out+offset(z,kv)+col+step*i,vec[i],state[r].mass,state[r].poison);
            }
        }
        // Pass 1 owns a single query tile. Avoid carrying loop state through MMA.
        if constexpr (Pass==0) return;
    }
}
"""


_SMALL_TC = r"""
// A single CTA barrier exchanges completed warp-private states. All producers
// have already stopped using their own staging area before publishing into it.
template<int STRIPES, int STRIDE>
DEV void finish_small(float* scratch, int count, int live, int history, int p,
                      const int* pos, float* partial, OutT* out, int B, int M, int P, int lo) {
    __syncthreads();
    int warp=threadIdx.x/32, col=(threadIdx.x%32)*4, b=blockIdx.y, kv=blockIdx.x;
    if (warp>=count || col>=D) return;
    Index z=Index(b)*M*G+warp;
    State total;
    float4 vec[1]={};
    #pragma unroll
    for (int s=0;s<STRIPES;++s)
        merge<1,4>(total,vec,scratch+s*STRIDE+warp*P_STRIDE,col);
    int m=warp/G;
    if (m<live)
        prefix_merge<1,4>(total,vec,col,partial,kv,Index(B)*M*G,z,b,P,lo,p,
                          window_left(pos,live,m,p,history));
    output4(out+offset(z,kv)+col,vec[0],total.mass,total.poison);
}

// Each warp consumes 16 disjoint keys at a time. Each warp stages its own
// four Q rows once, so it can advance without any cross-warp waits.
DEV void small_tc(unsigned char* area, @ARGS@) {
    int count=M*G;
    if (count>4) return;
    constexpr int STRIDE=18*D;  // floats per warp for U16 Q, K and V
    int warp=threadIdx.x/32, lane=threadIdx.x%32, g=lane/4, j=lane%4;
    int kv=blockIdx.x, b=blockIdx.y, live=live_count(active_m,b,M);
    int limit=min(S,slen[b]), p=min(P,plen[b]), history=tree ? max(0,limit-live) : limit;
    const int* pos=WINDOW ? positions+Index(b)*M : nullptr;
    int m=g<count && g/G<live ? g/G : -1;
    Mask bits=tree && m>=0 ? tree[Index(b)*M+m] : 0;
    long long left=window_left(pos,live,m,p,history);
    if constexpr (G==4 && !WINDOW) {
        if (!live) limit=0;
        else if (tree && !(tree[b]&1ull)) limit=history;
    }
    auto scratch=reinterpret_cast<float*>(area);
    auto keys=reinterpret_cast<U16*>(scratch+warp*STRIDE);
    auto vals=keys+16*D;
    // Only r=0 (row g) can be live. Row g+8 is zero in every A fragment.
    U16* query=vals+16*D;
    for (int i=lane;i<4*L;i+=32) {
        int r=i/L;
        bool valid=r<count;
        copy16(query+sector(r,i%L),valid ? q+offset(Index(b)*M*G+r,kv)+8*(i%L) : q,valid);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    State state;
    float acc[L][2]={};
    #pragma unroll 1
    for (unsigned start=16*warp;start<limit;start+=64) {
        __syncwarp();
        #pragma unroll 1
        for (int i=lane;i<16*L;i+=32) {
            int r=i/L, off=sector(r,i%L);
            bool valid=start+r<limit;
            Index idx=((Index(b)*S+start+r)*KV+kv)*D+8*(i%L);
            copy16(keys+off,valid ? sk+idx : sk,valid);
            copy16(vals+off,valid ? sv+idx : sv,valid);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        unsigned bad_tok=0;
        if constexpr (SANITIZE) {
            #pragma unroll 1
            for (int i=lane;i<16*L;i+=32) {
                int off=sector(i/L,i%L);
                bool bad=clean_sector(keys+off) | clean_sector(vals+off);
                bad_tok |= unsigned(bad)<<(i/L);
            }
            bad_tok=__reduce_or_sync(~0u,bad_tok);
        }
        __syncwarp();
        // Materialize the lane ID at the point of use to avoid carrying
        // precomputed matrix addresses through the entire tile loop.
        int l;
        asm volatile("mov.u32 %0, %%laneid;" : "=r"(l));
        float score[4]={};
        #pragma unroll 1
        for (int d=0;d<D/16;++d) {
            unsigned a[4]={}, k[4];
            const U16* qp=query+sector(g%4,2*d)+2*j;
            a[0]=g<4 ? *reinterpret_cast<const unsigned*>(qp) : 0;
            a[2]=g<4 ? *reinterpret_cast<const unsigned*>(query+sector(g%4,2*d+1)+2*j) : 0;
            load16(keys+sector((l&7)+8*(l/16),2*d+(l/8&1)),k);
            mma16_row<DT>(score,a,k);
            mma16_row<DT>(score+2,a,k+2);
        }
        float top=state.peak;
        bool bad=false, interior=!WINDOW && start+16<=history;
        #pragma unroll
        for (int t=0;t<4;++t) {
            int token=8*(t/2)+2*j+t%2;
            unsigned col=start+token;
            bool ok=(G==4 && !WINDOW) ? (g<4 && col<limit) : interior ? m>=0 : col<limit && allowed(col,history,live,m,bits,p,pos,left);
            bool finite=isfinite(score[t]);
            bad |= ok && (!finite || ((bad_tok>>token)&1u));
            score[t]=ok ? (finite ? score[t]*(rsqrtf(float(D))*LOG2E) : 0.f) : empty;
            top=fmaxf(top,score[t]);
        }
        state.poison |= (__ballot_sync(~0u,bad)&(0xfu<<(4*g)))!=0;
        top=quad_max(top);
        float alpha=state.mass>0 ? exp2_fast(state.peak-top) : 0.f;
        state.peak=top;
        float sum=0.f;
        #pragma unroll
        for (int t=0;t<4;++t) {
            score[t]=score[t]==empty ? 0.f : exp2_fast(score[t]-top);
            sum+=score[t];
        }
        state.mass=fmaf(alpha,state.mass,quad_sum(sum));
        asm volatile("mov.u32 %0, %%laneid;" : "=r"(l));
        unsigned hi[4]={}, low[4]={};
        #pragma unroll
        for (int i=0;i<4;i+=2) {
            if constexpr (ExactPV) split16_t<DT>(score[i],score[i+1],hi[i],low[i]);
            else hi[i]=pack_pair_t<DT>(score[i],score[i+1]);
        }
        #pragma unroll
        for (int f=0;f<L;++f) {
            unsigned v[2];
            trans16(vals+sector(l&15,f),v);
            acc[f][0]*=alpha;
            acc[f][1]*=alpha;
            mma16_row<DT>(acc[f],hi,v);
            if constexpr (ExactPV) mma16_row<DT>(acc[f],low,v);
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncwarp();
    if (g<count) {
        float* dst=scratch+warp*STRIDE+g*P_STRIDE;
        if (!j) state.publish(dst);
        float a=pv_unscale<DT,ExactPV>();
        int col=(j&1)*8+(j/2)*4;
        #pragma unroll
        for (int f=0;f<L;f+=2)
            *reinterpret_cast<float4*>(dst+4+col+8*f)=regroup(
                acc[f][0]*a,acc[f][1]*a,acc[f+1][0]*a,acc[f+1][1]*a,lane);
    }
    finish_small<4,STRIDE>(scratch,count,live,history,p,pos,partial,out,B,M,P,lo);
}
"""


_SMALL = r"""
// A warp has two independent 16-lane stripes. Together they consume four
// keys per batch, reusing each vector load across all live GQA rows.
DEV void small(unsigned char* area, @ARGS@) {
    constexpr int W=16, C=D/W, BK=2, T=ASYNC ? ((TILE_K+3)/4)*4 : 4;
    constexpr int RECORDS=4*P_STRIDE;
    constexpr int STRIDE=ASYNC && T*D>RECORDS ? T*D : RECORDS;
    int tid=threadIdx.x, warp=tid/32, lane=tid%W, stripe=tid/W;
    int kv=blockIdx.x, b=blockIdx.y, count=M*G;
    if (count>4) return;
    Index base=Index(b)*M*G;
    int live=live_count(active_m,b,M), limit=min(S,slen[b]), p=min(P,plen[b]);
    int history=tree ? max(0,limit-live) : limit;
    const int* pos=WINDOW ? positions+Index(b)*M : nullptr;
    auto scratch=reinterpret_cast<float*>(area);
    U16* panel=reinterpret_cast<U16*>(scratch+warp*2*STRIDE);
    unsigned query[4][C/2];
    State state[4];
    float acc[4][C]={};
    #pragma unroll
    for (int r=0;r<4;++r) {
        const U16* src=r<count ? q+offset(base+r,kv)+lane*C : q;
        #pragma unroll
        for (int i=0;i<C/2;++i)
            query[r][i]=r<count ? reinterpret_cast<const unsigned*>(src)[i] : 0;
    }
    auto prefetch=[&](Index t,int ping) {
        if constexpr (ASYNC) {
            for (int i=tid%32;i<T*L;i+=32) {
                Index col=t+i/L;
                Index idx=((Index(b)*S+col)*KV+kv)*D+8*(i%L);
                U16* dst=panel+ping*2*T*D+8*i;
                copy16(dst,col<limit ? sk+idx : sk,col<limit);
                copy16(dst+T*D,col<limit ? sv+idx : sv,col<limit);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
    };
    prefetch(warp*T,0);
    unsigned mask=0xffffu<<(tid&16);
    int ping=0;
    #pragma unroll 1
    for (unsigned t=warp*T;t<limit;t+=4*T,ping^=1) {
        if constexpr (ASYNC) {
            __syncwarp();
            prefetch(t+4*T,ping^1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncwarp();
        }
        #pragma unroll 1
        for (int batch=(stripe%2)*BK;batch<T;batch+=2*BK) {
            unsigned first=t+batch;
            if (first>=limit) continue;
            bool interior=!WINDOW && first+BK<=history;
            unsigned keys[BK][C/2], vals[BK][C/2];
            bool bad[BK]={};
            #pragma unroll
            for (int k=0;k<BK;++k) {
                Index idx=((Index(b)*S+first+k)*KV+kv)*D+lane*C;
                const U16* src=panel+(ping*2*T+batch+k)*D+lane*C;
                const U16* key=ASYNC ? src : (first+k<limit ? sk+idx : sk);
                const U16* val=ASYNC ? src+T*D : (first+k<limit ? sv+idx : sv);
                if constexpr (C==8) {
                    uint4 x=*reinterpret_cast<const uint4*>(key);
                    uint4 y=*reinterpret_cast<const uint4*>(val);
                    keys[k][0]=x.x; keys[k][1]=x.y; keys[k][2]=x.z; keys[k][3]=x.w;
                    vals[k][0]=y.x; vals[k][1]=y.y; vals[k][2]=y.z; vals[k][3]=y.w;
                } else {
                    uint2 x=*reinterpret_cast<const uint2*>(key);
                    uint2 y=*reinterpret_cast<const uint2*>(val);
                    keys[k][0]=x.x; keys[k][1]=x.y; vals[k][0]=y.x; vals[k][1]=y.y;
                }
                if constexpr (SANITIZE) {
                    bool dirty=false;
                    #pragma unroll
                    for (int i=0;i<C/2;++i)
                        dirty |= is_nonfinite_pair_16<DT>(keys[k][i]) | is_nonfinite_pair_16<DT>(vals[k][i]);
                    if (dirty) {
                        #pragma unroll
                        for (int i=0;i<C/2;++i) {
                            clean_pair<DT>(keys[k][i]);
                            clean_pair<DT>(vals[k][i]);
                        }
                    }
                    bad[k]=__any_sync(mask,dirty);
                }
            }
            #pragma unroll
            for (int r=0;r<4;++r) {
                int m=r/G;
                if (r>=count || m>=live) continue;
                float dot[BK]={};
                #pragma unroll
                for (int i=0;i<C/2;++i) {
                    float x=read_scalar_t<DT>(query[r][i]), y=read_scalar_t<DT>(query[r][i]>>16);
                    #pragma unroll
                    for (int k=0;k<BK;++k) {
                        dot[k]=fmaf(read_scalar_t<DT>(keys[k][i]),x,dot[k]);
                        dot[k]=fmaf(read_scalar_t<DT>(keys[k][i]>>16),y,dot[k]);
                    }
                }
                #pragma unroll
                for (int i=W/2;i;i>>=1) {
                    #pragma unroll
                    for (int k=0;k<BK;++k) dot[k]+=__shfl_xor_sync(mask,dot[k],i,W);
                }
                float top=state[r].peak;
                #pragma unroll
                for (int k=0;k<BK;++k) {
                    bool ok=interior || (first+k<limit && allowed(first+k,history,live,m,
                        tree ? tree[Index(b)*M+m] : 0,p,pos,window_left(pos,live,m,p,history)));
                    bool finite=isfinite(dot[k]);
                    state[r].poison |= ok && (!finite || bad[k]);
                    dot[k]=ok ? (finite ? dot[k]*(rsqrtf(float(D))*LOG2E) : 0.f) : empty;
                    top=fmaxf(top,dot[k]);
                }
                float alpha=state[r].mass>0 ? exp2_fast(state[r].peak-top) : 0.f;
                state[r].peak=top;
                state[r].mass*=alpha;
                #pragma unroll
                for (int k=0;k<BK;++k) {
                    dot[k]=dot[k]==empty ? 0.f : exp2_fast(dot[k]-top);
                    state[r].mass+=dot[k];
                }
                #pragma unroll
                for (int i=0;i<C;++i) {
                    float sum=alpha*acc[r][i];
                    #pragma unroll
                    for (int k=0;k<BK;++k)
                        sum=fmaf(dot[k],read_scalar_t<DT>(vals[k][i/2]>>(16*(i%2))),sum);
                    acc[r][i]=sum;
                }
            }
        }
    }
    if constexpr (ASYNC) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
    }
    #pragma unroll
    for (int r=0;r<4;++r) {
        float* dst=scratch+stripe*STRIDE+r*P_STRIDE;
        if (!lane) state[r].publish(dst);
        #pragma unroll
        for (int i=0;i<C;++i) dst[4+lane*C+i]=acc[r][i];
    }
    finish_small<8,STRIDE>(scratch,count,live,history,p,pos,partial,out,B,M,P,lo);
}
"""


def _band_layout(plan, b, p):
    bands = tuple((_integer(x.first_stream, 0, b-1), _integer(x.stop_stream, 1, b),
                   _integer(x.lo, 0, p), _integer(x.hi, 0, p), _integer(x.level, 0, 3))
                  for x in getattr(plan, "bands", ()))
    if not bands:
        return (), 1
    origin = min(level for *_, level in bands)
    bands = tuple((a, z, lo, hi, level-origin) for a, z, lo, hi, level in bands)
    for i, (a, z, lo, hi, level) in enumerate(bands):
        if a >= z or lo > hi or level >= 3:
            raise ValueError("invalid prefix band")
        for start, stop, *_ in bands[:i]:
            if start < a < stop < z or a < start < z < stop:
                raise ValueError("crossing prefix bands")
    for stream in range(b):
        cursor = 0
        previous = -1
        for level, lo, hi in sorted((l, x, y) for a, z, x, y, l in bands if a <= stream < z):
            if previous == level or cursor != lo:
                raise ValueError("invalid prefix partition")
            cursor, previous = hi, level
        if cursor != p:
            raise ValueError("incomplete prefix bands")
    return bands, max(x[-1] for x in bands)+1


def _plan_controls(plan, ctrl, b, m, p, s):
    """Translate topological parent IDs to local bits, including template batches."""
    ids = sorted(set(plan.streams))
    if (not ids or len(ids) > b or
            not len(plan.parents) == len(plan.positions) == len(plan.streams)):
        raise ValueError("invalid tree topology")
    mapping = {v: i for i, v in enumerate(ids)} if len(ids) in (1, b) else None
    rows = [[] for _ in range(b)]
    closure = []
    for i, (parent, stream, pos) in enumerate(zip(plan.parents, plan.streams, plan.positions)):
        _integer(stream)
        _integer(parent, -1, i-1)
        _integer(pos, -2**31)
        row = rows[mapping[stream] if mapping else _integer(stream, 0, b-1)]
        if len(row) >= m or (parent >= 0 and (plan.streams[parent] != stream or
                                             plan.positions[parent] >= pos)):
            raise ValueError("invalid tree edge or bucket")
        bits = (closure[parent] if parent >= 0 else 0) | (1 << len(row))
        closure.append(bits)
        row.append((pos, bits))
    if len(ids) == 1:
        rows = rows[:1] * b
    positions, masks = zip(*(r[i] if i < len(r) else (0, 0) for r in rows for i in range(m)))
    live = tuple(map(len, rows))
    plen, committed = (p,)*b, (s,)*b
    if ctrl is not None:
        if ctrl.bucket_m != m or len(ctrl.plen) != b:
            raise ValueError("control geometry mismatch")
        plen = _vector(ctrl.plen, b, 0, p)
        committed = _vector(ctrl.slen_committed, b, 0, s)
        counts = _vector(ctrl.active_m, b, 0, m)
        supplied = _matrix(ctrl.tree_mask, b, m, 0, 2**64-1)
        for j, n in enumerate(counts):
            if n > live[j] or any(supplied[j*m+i] & ~(masks[j*m+i] if i < n else 0)
                                  for i in range(m)):
                raise ValueError("inactive candidate or non-ancestor")
        live, masks = counts, supplied
    return dict(plen=plen, slen_committed=committed, active_m=live,
                positions=positions, tree_mask=masks)


def lower_prefix_tree_plan_v3(plan, *, arch, control_io=None, kv_tile=64, input_dtype="bf16",
                              q_dtype=None, output_dtype="fp32", exact_pv=True, fast_p2=True,
                              sanitize_poison=True, p1_kv_tile=16, p1_stages=3,
                              p2_async=True, p2_tile_k=4, p2_variant="auto") -> dict:
    if plan is None:
        if control_io is not None:
            raise ValueError("controls require a prefix tree plan")
        return {}
    if q_dtype is not None and q_dtype != input_dtype:
        raise ValueError("Q and KV dtype must match")
    if type(fast_p2) is not bool:
        raise ValueError("invalid fast_p2")
    _integer(kv_tile, 1)
    h, kv, d, splits = plan.n_heads, plan.kv_heads, plan.head_dim, plan.splits
    _geometry(arch, h, kv, d, splits)
    b = _integer(plan.batch_size, 1, 65535)
    m = _integer(plan.bucket_m, 1, V3_MAX_BUCKET_M)
    p, s = _integer(plan.prefix), _integer(plan.suffix_len, 0, _INT_MAX-m)
    lo = _integer(plan.canon_lo)
    route = plan.mode
    if route not in ("single_cta_tree", "two_stage_cascade", "flat_fallback"):
        raise ValueError("invalid route")
    macro = _integer(getattr(plan, "q_macro", 64), 1)
    g = h//kv
    rows = b*m*g
    bands, levels = _band_layout(plan, b, p)
    z = (sum(((stop-first)*m*g+macro-1)//macro for first, stop, *_ in bands)
         if bands else (rows+macro-1)//macro)
    _integer(z, 1, 65535)
    if max(max(1, len(bands))*p*kv*d*2, b*(s+m)*kv*d*2, b*m*h*d*4) >= 2**64:
        raise ValueError("tensor byte offsets exceed uint64")
    policy = getattr(plan, "policy", None)
    limit = getattr(policy, "workspace_limit_bytes", None)
    shape = (kv, splits, rows, d+V3_PARTIAL_PAD)
    if levels > 1:
        shape = (levels,) + shape
    if route != "two_stage_cascade":
        shape = None
    size = 4*math.prod(shape) if shape else 0
    if size >= 2**64 or (limit is not None and size > limit):
        raise ValueError("partial workspace exceeds limit")
    controls = _plan_controls(plan, control_io if control_io is not None else
                              getattr(plan, "control_io", None), b, m, p, s)
    source = emit_cascade_v3_source(
        arch, n_heads=h, kv_heads=kv, head_dim=d, prefix_kv_splits=splits, input_dtype=input_dtype,
        output_dtype=output_dtype, exact_pv=exact_pv, sanitize_poison=sanitize_poison,
        p1_kv_tile=p1_kv_tile, p1_stages=p1_stages, p2_async=p2_async, p2_tile_k=p2_tile_k,
        q_macro=macro, window=plan.window, levels=levels, p2_variant=p2_variant, _bands=bands)
    names = _names(input_dtype)
    p2_async = _p2_async(p2_variant, p2_async)
    sizes = _smem(d, p1_kv_tile, p1_stages, p2_async, p2_tile_k)
    if not fast_p2 or m*g > 4:
        p2_variant = "tc_unstriped"
    elif p2_variant == "auto":
        p2_variant = "tc_keystripe"
    suffix = {"tc_unstriped": 2, "tc_keystripe": 4}.get(p2_variant, 1)
    selected = (0, suffix) if shape else (
        (3,) if route == "single_cta_tree" else ())
    kernels = [dict(name=names[i], grid=(kv, splits, z) if i == 0 else (kv, b, 1),
                    block=(128, 1, 1), dynamic_smem_bytes=sizes[i] if sizes[i] > 49152 else 0,
                    args=_ARGS) for i in selected]
    static = (arch, route, selected, b, m, p, s, kv_tile)
    key = sha256((repr(static) + source).encode()).hexdigest()
    return dict(abi=CASCADE_V3_ABI, source=source, source_key="cascade-v3:"+key, route=route,
                kernels=kernels, partial_shape=shape, partial_stride=d+V3_PARTIAL_PAD,
                partial_bytes=size, control_layout=v3_control_layout(b, m), required_alignment=16,
                max_prefix_len=p, max_suffix_len=s+m, input_dtype=input_dtype,
                p2_variant=p2_variant if shape else None,
                output_dtype=output_dtype, exact_pv=exact_pv, sanitize_poison=sanitize_poison,
                positions=controls["positions"], control_io=controls, canon_lo=lo,
                slen=tuple(x+y for x, y in zip(controls["slen_committed"], controls["active_m"])),
                bands=bands, levels=levels, q_macro=macro, arch=arch)


def cascade_v3_reference(q, prefix_k, prefix_v, suffix_k, suffix_v, *,
                         prefix_len=None, suffix_len=None, canon_lo=0, ancestors=None,
                         prefix_kv_splits=1, kv_heads=None, active_m=None, window=None,
                         positions=None, tree_mask=None, poisoned_partials=None):
    """FP64 attention and natural-log LSE for already rounded operands.

    suffix_len includes live candidates when a mask is present. An optional
    external partial buffer replaces the prefix computation for merge tests.
    Accept physical records or (peak, mass, numerator) in [B,SK,M,H,...] order.
    """
    q = np.asarray(q, dtype=np.float64)
    b, m, h, d = q.shape
    _integer(m, 1, V3_MAX_BUCKET_M)
    splits = _integer(prefix_kv_splits, 1, V3_MAX_SPLITS)
    lo = _integer(canon_lo)
    pk, pv, sk, sv = (np.asarray(a, dtype=np.float64)
                      for a in (prefix_k, prefix_v, suffix_k, suffix_v))
    kv = kv_heads or (pk.shape[1] if pk.ndim == 3 else sk.shape[2] if sk.ndim == 4 else h)
    if h % _integer(kv, 1):
        raise ValueError("invalid head grouping")
    g = h//kv
    if pk.size == pv.size == 0:
        pk = pv = np.empty((0, kv, d))
    if sk.size == sv.size == 0:
        sk = sv = np.empty((b, 0, kv, d))
    if (pk.shape != pv.shape or pk.shape[1:] != (kv, d) or sk.shape != sv.shape
            or sk.shape[0] != b or sk.shape[2:] != (kv, d)):
        raise ValueError("invalid KV shape")
    if ancestors is not None and tree_mask is not None:
        raise ValueError("supply one tree mask")
    tree = tree_mask if tree_mask is not None else ancestors
    if tree is not None:
        tree = _matrix(tree, b, m, 0, 2**64-1)
    if window is not None:
        _integer(window, 1)
        pos = _matrix(positions, b, m, -2**31, _INT_MAX)

    def lengths(a, cap):
        if a is None:
            return (cap,)*b
        return (_integer(a, 0, cap),)*b if np.isscalar(a) else _vector(a, b, 0, cap)

    def chunk(query, keys, values):
        scores = np.einsum("kgd,tkd->kgt", query, keys)/math.sqrt(d)
        peak = scores.max(axis=-1)
        finite = np.isfinite(peak)
        shifted = np.full_like(scores, -np.inf)
        np.subtract(scores, peak[..., None], out=shifted, where=finite[..., None])
        weights = np.exp(shifted)
        bad_values = ~np.isfinite(values).all(axis=(0, 2))
        num = np.einsum("kgt,tkd->kgd", weights, np.where(np.isfinite(values), values, 0.))
        bad = np.isnan(peak) | np.isposinf(peak) | bad_values[:, None]
        return peak, weights.sum(axis=-1), num, bad

    def external(batch, row, split):
        if isinstance(poisoned_partials, tuple):
            peak, mass, num = (np.asarray(a[batch, split, row], np.float64)
                               for a in poisoned_partials)
            return peak.reshape(kv, g), mass.reshape(kv, g), num.reshape(kv, g, d), False
        a = np.asarray(poisoned_partials, np.float64).reshape(kv, splits, b, m, g, d+4)
        part = a[:, split, batch, row]
        return part[..., 0], part[..., 1], part[..., 4:], part[..., 2] != 0

    out = np.zeros_like(q)
    lse = np.full(q.shape[:-1], -np.inf)
    for j, (p, s, n) in enumerate(zip(lengths(prefix_len, len(pk)), lengths(suffix_len, sk.shape[1]),
                                       lengths(active_m, m))):
        history = s-n if tree is not None else s
        if history < 0:
            raise ValueError("suffix shorter than live tree")
        if window and n:
            local = pos[j*m:j*m+n]
            origin = min(local)
            logical = [p+history+x-origin for x in local]
        for i in range(n):
            query = q[j, i].reshape(kv, g, d)
            left = logical[i]+1-window if window else 0
            parts = []
            for split in range(splits):
                start = max(left, lo+max(0,len(pk)-lo)*split//splits)
                stop = min(p, lo+max(0,len(pk)-lo)*(split+1)//splits)
                if start < stop:
                    parts.append(chunk(query, pk[start:stop], pv[start:stop])
                                 if poisoned_partials is None else external(j, i, split))
            private = list(range(max(0, left-p), history))
            if tree is not None:
                bits = tree[j*m+i]
                private.extend(history+u for u in range(i+1) if bits >> u & 1 and
                               (not window or left <= logical[u] <= logical[i]))
            if private:
                parts.append(chunk(query, sk[j, private], sv[j, private]))
            if not parts:
                continue
            # Reduce in two passes, independently of the CUDA online recurrence.
            peaks, masses, nums, bad = zip(*parts)
            peaks, masses = np.stack(peaks), np.stack(masses)
            valid = (masses > 0) & np.isfinite(peaks)
            top = np.where(valid, peaks, -np.inf).max(axis=0)
            w = np.exp(np.where(valid, peaks, -np.inf) - np.where(top > -np.inf, top, 0.))
            mass = (w * np.where(valid, masses, 0.)).sum(axis=0)
            num = (w[..., None] * np.where(valid[..., None], np.stack(nums), 0.)).sum(axis=0)
            result = num / np.where(mass > 0, mass, 1.)[..., None]
            poison = ((masses > 0) & np.isposinf(peaks)).any(axis=0)
            for idx, flags in enumerate(bad):
                poison |= flags & (valid[idx] | np.isnan(peaks[idx]) | np.isposinf(peaks[idx]))
            result[poison] = np.nan
            out[j, i] = result.reshape(h, d)
            lse[j, i] = (top+np.log(np.where(mass > 0, mass, 1.))).ravel()
    return out, lse
