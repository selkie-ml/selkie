"""Self-contained Metal 4.1 source for the native Inkling stream tapes."""
from ..metal_common.headers import _FLASH_MATH, _HEADER, _NV, _PACKED, _ROTATE


def _arena(c):
    """One declaration drives both host allocation and device layout."""
    d, h, kv = c.d_model, c.n_heads, c.kv_width
    return (
        ("uint", "n_runs", 1), ("uint", "run_expert", 128), ("uint", "run_start", 128),
        ("uint", "run_len", 128), ("uint", "inv", 128), ("uint", "lhs", 128),
        ("uint", "padding", 15), ("uint", "bad", 16),
        ("float", "probs", 128), ("float", "logits", 16*c.n_experts),
        ("float", "x", 16*d), ("float", "pre", 16*d), ("float", "blocks", 16*d*c.n_blocks),
        ("float", "msg", 16*d*4*(c.loop_end-c.loop_start)), ("float", "raw", 48*d),
        ("bfloat", "pair", 96*d), ("bfloat", "low", 48*64), ("bfloat", "features", 48*d),
        ("char", "codes", 48*d), ("float", "sx", 48), ("bfloat", "proj", 16*(273*h+2*kv)),
        ("bfloat", "attn", 16*h*128), ("char", "ocodes", 16*h*128), ("float", "osx", 16),
        ("int", "partials", 6*16*d), ("float", "split", 16*h*16*130),
        ("bfloat", "hidden", 128*c.expert_dim), ("bfloat", "projected", 128*d),
        ("float", "scores", 16*((c.vocab_size+63)//64)),
        ("uint", "ids", 16*((c.vocab_size+63)//64)),
    )


def scratch_bytes(c):
    sizes = {"char": 1, "bfloat": 2, "uint": 4, "int": 4, "float": 4}
    return (sum(sizes[t]*n for t, _, n in _arena(c))+127) & ~127


def _validate_mix_up_row_batch(mix_up_row_batch: int) -> int:
    if type(mix_up_row_batch) is not int or mix_up_row_batch not in (1, 2, 4, 8, 16):
        raise ValueError("mix_up_row_batch must be one of (1, 2, 4, 8, 16)")
    return mix_up_row_batch


def _batched_mix_up_msl(row_batch: int, stride_sym: str) -> str:
    # Each lane loads its 4-element weight slice once and reuses it across row_batch rows
    # while keeping the exact per-row dot/simd_sum/tanh reduction order (literal 0-ULP).
    return f"""kernel void ms_mix_up(LAYER,BF(w,3),GRID,uint3 groups [[threadgroups_per_grid]]) {{
    LANES;
    uint p=groups.z==1 ? 3 : g.z, col=g.x*8+warp, row_base=g.y*{row_batch}u;
    if(row_base>=ctl.live || col>=D) return;
    uint k=(lane&15)*4;
    float4 w4=load4(w+((p*2+lane/16)*D+col)*64+k);
    for(uint i=0;i<{row_batch}u;i++) {{
        uint r=row_base+i;
        if(r>=ctl.live) break;
        uint row=g.z*{stride_sym}+r;
        float u=dot(load4(a.low+row*64+k),w4);
        float2 fg=tanh(simd_sum(lane<16 ? float2(u,0) : float2(0,u)));
        if(!lane) a.raw[row*D+col]=(1.f-fg.x)*a.raw[row*D+col]+fg.y*a.msg[((z.msg+p)*{stride_sym}+r)*D+col];
    }}
}}"""


def source(c, ctx, cap, slots, *, mix_up_row_batch: int = 4):
    _validate_mix_up_row_batch(mix_up_row_batch)
    stride = c.n_layers_per_attn_res_block
    constants = dict(D=c.d_model, H=c.n_heads, KV=c.kv_heads, W=c.sliding_window,
                     F=c.expert_dim, E=c.n_experts, VOC=c.vocab_size, CTX=ctx, CAP=max(cap, 1),
                     NS=max(c.n_slid_visits, 1), NG=max(len(c.visits)-c.n_slid_visits, 1),
                     VIS=len(c.visits), NB=c.n_blocks, PRE=(c.loop_start+stride-1)//stride,
                     END=(c.loop_end+stride-1)//stride, BIAS=int(c.has_conv_bias))
    floats = dict(EPS=c.rms_norm_eps, GC=c.gate_softcap, UC=c.up_softcap,
                  SOFT=c.final_logit_softcap, ROUTE=c.route_scale,
                  QCLIP=c.qk_l2_clip_threshold, RCLIP=c.rel_l2_clip_threshold,
                  FLOOR_N=c.log_scaling_n_floor, ALPHA=c.log_scaling_alpha)
    header = _HEADER + _PACKED + "\n#pragma clang fp contract(off)\n" + _NV + _FLASH_MATH + _ROTATE
    header += "".join(f"constant constexpr uint {name}={v}u;\n" for name, v in constants.items())
    header += "".join(f"constant constexpr float {name}={float(v)!r}f;\n" for name, v in floats.items())
    header += "struct Arena {\n" + "".join(
        f"  {t} {name}[{n}];\n" for t, name, n in _arena(c))
    header += f"}};\nstatic_assert(sizeof(Arena)<={scratch_bytes(c)});\n"
    read_src = _READ if mix_up_row_batch == 1 else _READ.replace(
        _STOCK_MIX_UP, _batched_mix_up_msl(mix_up_row_batch, "16"), 1)
    return (header + _COMMON + read_src + _DENSE + _POST + _ATTENTION +
            _ROUTER + _EXPERTS + _OUTPUT + (prefix_copy_msl(16, suffix_kv=False) if cap else "") + _wipe(slots, bool(cap)))


_COMMON = r"""
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
constant constexpr uint A=H*128, KVC=KV*128, G=H/KV, C=2*(KVC+D);
constant constexpr uint QR=273*H, P=QR+2*KVC, GATE=A+17*H;
constant constexpr uint TILES=(VOC+63)/64;
struct Record {
    uint pos; int token; uint seed_lo,seed_hi,step; int out_token; float score; uint nonfinite;
};
struct Control {
    uint abi,bucket,live,mask,flags,prefix,seq,ctx,reserved[8],slot[16];
    Record rows[16];
};
struct Visit {
    uint v,i,local,sliding,mix,dynamic,blocks,boundary,msg,extent,fast_gate,fast_down;
};
static_assert(sizeof(Control)==640);
#define BASE device Control &ctl [[buffer(0)]], device Arena &a [[buffer(1)]]
#define LAYER BASE, constant Visit &z [[buffer(2)]]
#define GRID uint3 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
#define LANES uint lane=tid&31u, warp=tid>>5
#define LIVE uint r=g.y; if(r>=ctl.live) return; [[maybe_unused]] uint s=ctl.slot[r]
#define BF(n,k) device const bfloat *n [[buffer(k)]]
#define FP(n,k) device const float *n [[buffer(k)]]
#define I8(n,k) device const char *n [[buffer(k)]]

inline float total256(float x,uint tid,threadgroup float *sm) {
    float sub=simd_sum(x);
    if(!(tid&31)) sm[tid>>5]=sub;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v=0;
    for(uint i=0;i<8;i++) v+=sm[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v;
}

template<uint N>
inline void quant(device const bfloat *x,device char *q,device float *scale,
                  threadgroup uint *sm,uint tid,bool active) {
    constexpr uint Packs=(N+1023)/1024;
    float4 v[Packs];
    uint peak=0;
    for(uint j=0;j<Packs;j++) {
        uint k=4*(tid+256*j);
        if(k>=N) break;
        v[j]=active ? rotate128(load4(x+k),tid&31) : float4(0);
        uint4 bits=as_type<uint4>(v[j])&0x7fffffffu;
        peak=max(peak,max(max(bits.x,bits.y),max(bits.z,bits.w)));
    }
    peak=simd_max(peak);
    if(!(tid&31)) sm[tid>>5]=peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak=simd_max((tid&31)<8 ? sm[tid&31] : 0u);
    bool bad=peak>=0x7f800000u;
    float top=max(as_type<float>(peak),1.e-8f);
    if(!tid) *scale=active ? (bad ? INFINITY : top/127.f) : 0.f;
    for(uint j=0;j<Packs;j++) {
        uint k=4*(tid+256*j);
        if(k>=N) break;
        *reinterpret_cast<device char4*>(q+k)=bad ? char4(0) :
            char4(rint(clamp(v[j]*(127.f/top),-127.f,127.f)));
    }
}
"""

_STOCK_MIX_UP = r"""kernel void ms_mix_up(LAYER,BF(w,3),GRID,uint3 groups [[threadgroups_per_grid]]) {
    LIVE;
    LANES;
    uint p=groups.z==1 ? 3 : g.z, row=g.z*16+r, col=g.x*8+warp;
    uint k=(lane&15)*4;
    float u=dot(load4(a.low+row*64+k),load4(w+((p*2+lane/16)*D+col)*64+k));
    float2 fg=tanh(simd_sum(lane<16 ? float2(u,0) : float2(0,u)));
    if(!lane) a.raw[row*D+col]=(1.f-fg.x)*a.raw[row*D+col]+fg.y*a.msg[((z.msg+p)*16+r)*D+col];
}"""

_READ = r"""
kernel void ms_embed(BASE,BF(emb,2),BF(gain,3),GRID) {
    uint r=g.x;
    // Zero the tail once for all attention output projections in this round.
    for(uint pad=ctl.bucket+r;pad<16;pad+=ctl.bucket) {
        for(uint j=tid;j<A;j+=256) a.ocodes[pad*A+j]=0;
        if(!tid) a.osx[pad]=0;
    }
    if(r>=ctl.live) return;
    auto x=emb+ulong(ctl.rows[ctl.slot[r]].token)*D;
    if(!tid) a.bad[r]=0;
    threadgroup float sm[8];
    float ss=0;
    for(uint j=tid;j<D;j+=256) ss+=float(x[j])*float(x[j]);
    float scale=rsqrt(total256(ss,tid,sm)/float(D)+EPS);
    for(uint j=tid;j<D;j+=256) a.x[r*D+j]=float(bfloat(float(x[j])*scale*float(gain[j])));
}
kernel void ms_save(BASE,GRID) {
    if(g.x<ctl.live) for(uint j=g.x*D+tid;j<(g.x+1)*D;j+=256) a.pre[j]=a.x[j];
}
kernel void ms_restore(BASE,GRID) {
    // The PRE earlier block rows are immutable, so only x needs a backup.
    if(g.x<ctl.live) for(uint j=g.x*D+tid;j<(g.x+1)*D;j+=256) a.x[j]=a.pre[j];
}

struct ReadTemp { float sm[8], dots[NB+1][8], prob[NB+1]; };

inline void block_read(device Arena &a,uint r,uint first,uint count,device const float *query,
                       device float *out,bool save,bool initial,uint tid,threadgroup ReadTemp &t) {
    LANES;
    auto x=a.x+r*D;
    float ss=0;
    for(uint j=tid;j<D;j+=256) ss+=x[j]*x[j];
    float inv=rsqrt(total256(ss,tid,t.sm)/float(D)+1.e-6f);
    for(uint b=0;b<=count;b++) {
        float score=0;
        for(uint j=tid;j<D;j+=256) {
            float u=b==count ? x[j]*inv : a.blocks[((first+b)*16+r)*D+j];
            if(save && b==count) a.blocks[(count*16+r)*D+j]=u;
            score+=u*query[j];
        }
        float dot_sum=simd_sum(score);
        if(!lane) t.dots[b][warp]=dot_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!warp) {
        float dot_sum=0;
        if(lane<=count) for(uint i=0;i<8;i++) dot_sum+=t.dots[lane][i];
        float logit=lane<=count ? dot_sum*rsqrt(float(D)) : -INFINITY;
        float mass=exp(logit-simd_max(logit));
        float prob=mass/simd_sum(mass);
        if(lane<=count) t.prob[lane]=prob;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=tid;j<D;j+=256) {
        float u=0;
        for(uint b=0;b<count;b++) u+=t.prob[b]*a.blocks[((first+b)*16+r)*D+j];
        out[j]=initial ? x[j] : count ? u+t.prob[count]*(x[j]*inv) : x[j]*inv;
    }
}

kernel void ms_messages(BASE,FP(query,2),GRID) {
    LIVE;
    threadgroup ReadTemp t;
    block_read(a,r,PRE+1,END>PRE ? END-PRE-1 : 0,query+g.x*D,
               a.msg+(g.x*16+r)*D,false,false,tid,t);
}

template<bool MLP>
inline void prepare(device Arena &a,constant Visit &z,device const float *query,
                    uint r,uint plane,uint tid,threadgroup ReadTemp &t) {
    uint row=plane*16+r;
    auto raw=a.raw+row*D;
    block_read(a,r,0,z.blocks+(MLP ? z.boundary : 0),query+(z.sliding ? 0 : plane)*D,
               raw,!MLP && z.boundary && !plane,!MLP && z.i==0,tid,t);
    if(z.mix) {
        auto msg=a.msg+((z.msg+(MLP ? 3 : plane))*16+r)*D;
        float sr=0,sm=0;
        for(uint j=tid;j<D;j+=256) {
            sr+=raw[j]*raw[j];
            sm+=msg[j]*msg[j];
        }
        float ir=rsqrt(total256(sr,tid,t.sm)/float(D)+EPS);
        float im=rsqrt(total256(sm,tid,t.sm)/float(D)+EPS);
        for(uint j=tid;j<D;j+=256) {
            a.pair[2*row*D+j]=bfloat(raw[j]*ir);
            a.pair[(2*row+1)*D+j]=bfloat(msg[j]*im);
        }
    }
}
kernel void ms_attn_read(LAYER,FP(query,3),GRID) {
    LIVE;
    threadgroup ReadTemp t;
    prepare<false>(a,z,query,r,g.x,tid,t);
}
kernel void ms_mlp_read(LAYER,FP(query,3),GRID) {
    LIVE;
    threadgroup ReadTemp t;
    prepare<true>(a,z,query,r,g.x,tid,t);
}
kernel void ms_mix_down(LAYER,BF(w,3),GRID,uint3 groups [[threadgroups_per_grid]]) {
    LIVE;
    LANES;
    uint p=groups.z==1 ? 3 : g.z, row=g.z*16+r, col=g.x*8+warp;
    float dot_sum=0;
    for(uint j=lane*4;j<2*D;j+=128)
        dot_sum+=dot(load4(a.pair+row*2*D+j),load4(w+(p*64+col)*2*D+j));
    float value=simd_sum(dot_sum);
    if(!lane) a.low[row*64+col]=bfloat(value);
}
kernel void ms_mix_up(LAYER,BF(w,3),GRID,uint3 groups [[threadgroups_per_grid]]) {
    LIVE;
    LANES;
    uint p=groups.z==1 ? 3 : g.z, row=g.z*16+r, col=g.x*8+warp;
    uint k=(lane&15)*4;
    float u=dot(load4(a.low+row*64+k),load4(w+((p*2+lane/16)*D+col)*64+k));
    float2 fg=tanh(simd_sum(lane<16 ? float2(u,0) : float2(0,u)));
    if(!lane) a.raw[row*D+col]=(1.f-fg.x)*a.raw[row*D+col]+fg.y*a.msg[((z.msg+p)*16+r)*D+col];
}

inline void norm(device const float *x,device const bfloat *gain,device bfloat *y,
                 threadgroup float *sm,uint tid,bool active,bool gain_first) {
    float ss=0;
    if(active) for(uint j=tid;j<D;j+=256) ss+=x[j]*x[j];
    float inv=rsqrt(total256(ss,tid,sm)/float(D)+EPS);
    for(uint j=tid;j<D;j+=256) {
        float w=float(gain[j]);
        y[j]=active ? bfloat(gain_first ? x[j]*(inv*w) : x[j]*inv*w) : bfloat(0);
    }
}
kernel void ms_attn_norm(LAYER,BF(gain,3),GRID) {
    uint row=g.x*16+g.y;
    threadgroup float sm[8];
    threadgroup uint peaks[8];
    norm(a.raw+row*D,gain+(z.sliding ? 0 : g.x)*D,a.features+row*D,sm,tid,g.y<ctl.live,
         z.i && !z.mix);
    threadgroup_barrier(mem_flags::mem_device);
    quant<D>(a.features+row*D,a.codes+row*D,a.sx+row,peaks,tid,g.y<ctl.live);
}
kernel void ms_mlp_norm(LAYER,BF(gain,3),GRID) {
    threadgroup float sm[8];
    norm(a.raw+g.y*D,gain,a.features+g.y*D,sm,tid,g.y<ctl.live,!z.mix);
}
kernel void ms_final_read(BASE,FP(query,2),BF(gain,3),GRID) {
    uint r=g.x;
    threadgroup ReadTemp t;
    threadgroup uint peaks[8];
    if(r<ctl.live) block_read(a,r,0,NB,query,a.raw+r*D,false,false,tid,t);
    norm(a.raw+r*D,gain,a.features+r*D,t.sm,tid,r<ctl.live,true);
    threadgroup_barrier(mem_flags::mem_device);
    quant<D>(a.features+r*D,a.codes+r*D,a.sx+r,peaks,tid,r<ctl.live);
}
"""

_DENSE = r"""
// All tensor inputs have 16 rows. The quantizer writes zero to every padding row.
// Split boundaries are multiples of 32. Single-call dynamic_length_v eliminates AGX
// loop-carried cooperative-tensor Stack L1 spills on proj6/o_proj (<=20 MiB) at 0-ULP;
// lm_head (460 MiB, 3,126 TGs) keeps the 32-step loop to avoid 2x Apple10 MMU/TLB thrash.
template<int SG,int Mode>
inline void panel(device Arena &a,device const char *w,device const float *sw,
                  uint base,uint width,uint plane,uint dst,uint part,uint parts,uint live) {
    constexpr int K=Mode==1 ? A : D;
    static_assert(K<=65536, "panel K exceeds dynamic_length_v range");
    auto xp=reinterpret_cast<device int8_t*>(Mode==1 ? a.ocodes : a.codes+plane*16*D);
    auto wp=const_cast<device int8_t*>(reinterpret_cast<device const int8_t*>(w))+ulong(base)*K;
    uint piece=K/parts;
    uint k0=part*piece;
    constexpr auto desc=matmul2d_descriptor(16,64,dynamic_length_v<int>,false,false,false);
    matmul2d<desc,execution_simdgroups<SG>> op;
    auto left=tensor(xp+k0,dextents<int,2>{int(piece),16},array<int,2>{1,K});
    auto right=tensor(wp+ulong(64)*k0,dextents<int,2>{64,int(piece)},array<int,2>{1,64});
    auto acc=op.template get_destination_cooperative_tensor<decltype(left),decltype(right),int32_t>();
    op.run(left,right,acc);
    uint cols=min(64u,width-base);
    #pragma unroll
    for(int j=0;j<acc.get_capacity();j++) if(acc.is_valid_element(j)) {
        auto idx=acc.get_multidimensional_index(j);
        uint r=idx[1], col=base+idx[0];
        if(r<live && uint(idx[0])<cols) {
            int sum=acc[j];
            if(Mode==1) a.partials[(part*16+r)*D+col]=sum;
            else a.proj[r*P+dst+col]=bfloat(float(sum)*(a.sx[plane*16+r]*sw[col]));
        }
    }
}
template<int SG>
inline void panel_head(device Arena &a,device const char *w,device const float *sw,
                       uint base,uint width,uint live,threadgroup float *tile) {
    // 16 KiB (64 x 256 int8) page-aligned chunks cut Stack L1 spills ~8x vs k+=32
    // without triggering the 2x Apple10 MMU/TLB thrash seen with monolithic K=D on 3,126 TGs.
    constexpr int KSTEP=(D%256==0) ? 256 : 128;
    auto xp=reinterpret_cast<device int8_t*>(a.codes);
    auto wp=const_cast<device int8_t*>(reinterpret_cast<device const int8_t*>(w))+ulong(base)*D;
    constexpr auto desc=matmul2d_descriptor(16,64,dynamic_length_v<int>,false,false,false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<SG>> op;
    using Left=decltype(tensor(xp,dextents<int,2>{KSTEP,16},array<int,2>{1,D}));
    using Right=decltype(tensor(wp,dextents<int,2>{64,KSTEP},array<int,2>{1,64}));
    auto acc=op.template get_destination_cooperative_tensor<Left,Right,int32_t>();
    #pragma unroll
    for(int j=0;j<acc.get_capacity();j++) if(acc.is_valid_element(j)) acc[j]=0;
    for(uint k=0;k<D;k+=KSTEP) {
        auto left=tensor(xp+k,dextents<int,2>{KSTEP,16},array<int,2>{1,D});
        auto right=tensor(wp+ulong(64)*k,dextents<int,2>{64,KSTEP},array<int,2>{1,64});
        op.run(left,right,acc);
    }
    uint cols=min(64u,width-base);
    #pragma unroll
    for(int j=0;j<acc.get_capacity();j++) if(acc.is_valid_element(j)) {
        auto idx=acc.get_multidimensional_index(j);
        uint r=idx[1], col=base+idx[0];
        if(r<live && uint(idx[0])<cols)
            tile[r*64+idx[0]]=float(acc[j])*(a.sx[r]*sw[col]);
    }
}
kernel void ms_rot128_quant_i8(BASE,GRID) {
    threadgroup uint peaks[8];
    quant<A>(a.attn+g.x*A,a.ocodes+g.x*A,a.osx+g.x,peaks,tid,g.x<ctl.live);
}
""" + "".join(r"""
kernel void ms_proj6_sgSGNUM(LAYER,I8(wq,3),FP(sq,4),I8(wk,5),FP(sk,6),I8(wv,7),FP(sv,8),GRID) {
    constexpr uint qt=(QR+63)/64;
    if(g.x<qt) panel<SGNUM,0>(a,wq,sq,64*g.x,QR,0,0,0,1,ctl.live);
    else {
        uint j=(g.x-qt)/(KVC/64), base=(g.x-qt)%(KVC/64)*64;
        panel<SGNUM,0>(a,j ? wv : wk,j ? sv : sk,base,KVC,z.sliding&&!z.mix ? 0 : j+1,
                       QR+j*KVC,0,1,ctl.live);
    }
}
kernel void ms_oproj_sgSGNUM(BASE,I8(w,2),GRID,uint3 groups [[threadgroups_per_grid]]) {
    panel<SGNUM,1>(a,w,a.osx,g.x*64,D,0,0,g.y,groups.y,ctl.live);
}
kernel void ms_head_sgSGNUM(BASE,I8(w,2),FP(sw,3),GRID) {
    LANES;
    threadgroup float tile[16*64];
    panel_head<SGNUM>(a,w,sw,g.x*64,VOC,ctl.live,tile);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint r=warp;r<ctl.live;r+=SGNUM) {
        uint id=VOC, bad=0;
        float best=-INFINITY;
        for(uint j=lane;j<64;j+=32) {
            uint col=g.x*64+j;
            if(col>=VOC) continue;
            float raw=tile[r*64+j];
            if(!finite_bits(raw)) {
                bad=1;
                continue;
            }
            float value=SOFT*tanh(clamp(raw/SOFT, -15.f, 15.f));
            if(value>best) {
                best=value;
                id=col;
            }
        }
        float high=simd_max(best);
        uint winner=simd_min(best==high ? id : VOC);
        bad=simd_max(bad);
        if(!lane) {
            a.scores[r*TILES+g.x]=high;
            a.ids[r*TILES+g.x]=bad ? VOC : winner;
        }
    }
}
""".replace("SGNUM", str(sg)) for sg in (4, 8))


_POST = r"""
inline float conv(device float *hist,device const float *taps,device const float *bias,
                  uint j,float raw,float4 dyn,bool dynamic) {
    float h0=hist[j], h1=hist[C+j], h2=hist[2*C+j];
    float4 past(raw,h2,h1,h0);
    float sum=0;
    #pragma unroll
    for(uint l=0;l<4;l++) sum+=past[l]*(taps[l*C+j]+dyn[l]);
    if(BIAS) sum+=bias[j];
    hist[j]=h1;
    hist[C+j]=h2;
    hist[2*C+j]=raw;
    return float(bfloat((sum+raw)*rsqrt(dynamic ? 9.f : 5.f)));
}
inline ulong kv_index(uint s,uint visit,uint plane,uint head,uint t,uint stride,uint visits) {
    return ((((ulong(s)*visits+visit)*2+plane)*KV+head)*stride+t)*32;
}
kernel void ms_post_qkv(LAYER,device float *history [[buffer(3)]],device uint *cache [[buffer(4)]],
                        FP(qgain,5),FP(rgain,6),FP(taps,7),FP(bias,8),BF(matrix,9),GRID) {
    LIVE;
    uint h=g.x, pos=ctl.rows[s].pos;
    auto y=a.proj+r*P;
    if(h<H) {
        // The learned q/relative gains multiply the BF16 projection directly.
        float factor=z.sliding ? 1.f : 1.f+ALPHA*log(max(float(pos+1)/FLOOR_N,1.f));
        float4 q;
        float ss=0;
        for(uint j=0;j<4;j++) {
            uint k=h*128+tid+j*32;
            q[j]=float(y[k])*qgain[k];
            ss+=q[j]*q[j];
        }
        float inv=clip_norm(simd_sum(ss),QCLIP);
        for(uint j=0;j<4;j++) y[h*128+tid+j*32]=bfloat(float(bfloat(q[j]*inv))*factor);
        uint k=h*16+tid;
        float rel=tid<16 ? float(y[A+k])*rgain[k] : 0.f;
        float rc=clip_norm(simd_sum(rel*rel),RCLIP);
        if(tid<16) y[A+k]=bfloat(float(bfloat(rel*rc))*factor);
        return;
    }
    uint v=(h-H)/KV, head=(h-H)%KV, offset=(h-H)*128;
    float4 dyn=0;
    if(z.dynamic) {
        uint plane=z.sliding && !z.mix ? 0 : v+1;
        auto input=a.features+(plane*16+r)*D;
        for(uint l=0;l<4;l++) {
            float dot_sum=0;
            auto w=matrix+((h-H)*4+l)*D;
            for(uint j=4*tid;j<D;j+=128) dot_sum+=dot(load4(input+j),load4(w+j));
            dyn[l]=simd_sum(dot_sum);
        }
    }
    auto hist=history+(s*VIS+z.v)*3*C;
    float4 vals;
    for(uint j=0;j<4;j++) {
        uint k=offset+4*tid+j;
        vals[j]=conv(hist,taps,bias,k,float(y[QR+k]),dyn,z.dynamic);
    }
    float ss=simd_sum(dot(vals,vals));
    float inv=v ? rsqrt(ss/128.f+EPS) : clip_norm(ss,QCLIP);
    uint t=pos-ctl.prefix;
    if(z.sliding) t&=W-1;
    ulong base=kv_index(s,z.local,v,head,t,z.sliding ? W : CTX,z.sliding ? NS : NG);
    cache[base+tid]=pack_rne(float4(bfloat4(vals*inv))*(v ? 32.f : 16.f));
}

kernel void ms_oproj_reduce_conv_res(LAYER,device float *history [[buffer(3)]],
                                     FP(scale,4),FP(taps,5),FP(bias,6),GRID) {
    LIVE;
    uint j=g.x*256+tid;
    if(j>=D) return;
    uint sk=ctl.bucket==1 ? 6 : ctl.bucket==16 ? 2 : 4;
    while((H*4)%sk) --sk;
    int sum=0;
    for(uint k=0;k<sk;k++) sum+=a.partials[(k*16+r)*D+j];
    float raw=float(bfloat(float(sum)*(a.osx[r]*scale[j])));
    float out=conv(history+(s*VIS+z.v)*3*C,taps,bias,2*KVC+j,raw,float4(0),false);
    a.x[r*D+j]=z.boundary ? out : out+a.x[r*D+j];
}
kernel void ms_moe_reduce_conv_res(LAYER,device float *history [[buffer(3)]],
                                   FP(taps,4),FP(bias,5),GRID) {
    LIVE;
    uint j=g.x*256+tid;
    if(j>=D) return;
    float raw=0;
    #pragma unroll
    for(uint k=0;k<8;k++) {
        uint route=r*8+k;
        raw+=float(a.projected[a.inv[route]*D+j])*a.probs[route];
    }
    float out=conv(history+(s*VIS+z.v)*3*C,taps,bias,2*KVC+D+j,float(bfloat(raw)),float4(0),false);
    a.x[r*D+j]=float(bfloat(a.x[r*D+j]+out));
}
"""

_ATTENTION = r"""
struct Partial { float4 num; float peak,mass; };
inline void merge(thread Partial &p,float4 num,float peak,float mass) {
    if(mass==0.f) return;
    float next=fmax_nan(p.peak,peak);
    float keep=exp(p.peak-next), add=exp(peak-next);
    p.num=p.num*keep+num*add;
    p.mass=p.mass*keep+mass*add;
    p.peak=next;
}

template<bool Sliding>
inline void attend(device Control &ctl,device Arena &a,constant Visit &z,
                   device const uint *priv,device const uint *prefix,device const bfloat *proj,
                   uint s,uint r,uint head,uint split,uint lane,thread Partial *parts) {
    uint last=ctl.rows[s].pos;
    uint start=Sliding && last+1>W ? last+1-W : 0;
    constexpr uint Q=(CTX+15)/16;
    uint tile=start/16;
    uint begin=Sliding ? (tile+((split+16-(tile&15))&15))*16 : split*Q;
    constexpr uint stride=Sliding ? 256 : CTX;
    float4 q[G];
    float rel[G];
    for(uint i=0;i<G;i++) {
        q[i]=load4(a.proj+r*P+(head*G+i)*128+lane*4);
        rel[i]=lane<16 ? float(a.proj[r*P+A+(head*G+i)*16+lane]) : 0;
        parts[i]={float4(0),-INFINITY,0};
    }
    for(uint base=begin;base<=last;base+=stride) {
        uint stop=min(last+1,base+(Sliding ? 16 : Q));
        for(uint t=max(start,base);t<stop;t++) {
            bool shared=t<ctl.prefix;
            uint off=shared ? t : t-ctl.prefix;
            uint len=Sliding ? W : (shared ? CAP : CTX);
            if(Sliding) off&=W-1;
            ulong idx=kv_index(shared ? 0 : s,z.local,0,head,off,len,Sliding ? NS : NG)+lane;
            auto data=shared ? prefix : priv;
            float4 key=e4m3(data[idx]), val=e4m3(data[idx+ulong(KV)*len*32]);
            uint lag=last-t;
            float p=lag<z.extent && lane<16 ? float(proj[ulong(lag)*16+lane]) : 0.f;
            #pragma unroll
            for(uint i=0;i<G;i++) {
                float bias=lag<z.extent ? float(bfloat(simd_sum(rel[i]*p))) : 0.f;
                float score=simd_sum(dot(q[i],key))*(rsqrt(128.f)/16.f)+bias;
                merge(parts[i],val,score,1.f);
            }
        }
    }
}
inline Partial sink(device Arena &a,uint r,uint h) {
    return {float4(0),float(a.proj[r*P+A+16*H+h]),1.f};
}
inline void finish_attention(device Arena &a,uint r,uint h,uint lane,Partial p) {
    uint k=h*128+lane*4;
    float4 gate=load4(a.proj+r*P+GATE+k);
    float4 y=p.num/p.mass/32.f*(1.f/(1.f+exp(-gate)));
    for(uint j=0;j<4;j++) a.attn[r*A+k+j]=bfloat(y[j]);
}
#define ATTN LAYER,device const uint *priv [[buffer(3)]],device const uint *prefix [[buffer(4)]],BF(proj,5)
kernel void ms_sliding(ATTN,GRID) {
    LIVE;
    LANES;
    Partial parts[G];
    attend<true>(ctl,a,z,priv,prefix,proj,s,r,g.x,warp,lane,parts);
    threadgroup float4 num[G*16*32];
    threadgroup float2 state[G*16];
    for(uint i=0;i<G;i++) {
        uint k=i*16+warp;
        num[k*32+lane]=parts[i].num;
        if(!lane) state[k]=float2(parts[i].peak,parts[i].mass);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(warp<G) {
        uint h=g.x*G+warp;
        Partial p=sink(a,r,h);
        for(uint j=warp*16;j<(warp+1)*16;j++) merge(p,num[j*32+lane],state[j].x,state[j].y);
        finish_attention(a,r,h,lane,p);
    }
}
kernel void ms_glob_splits(ATTN,GRID) {
    LIVE;
    Partial parts[G];
    attend<false>(ctl,a,z,priv,prefix,proj,s,r,g.x,g.z,tid,parts);
    for(uint i=0;i<G;i++) {
        auto dst=a.split+((r*H+g.x*G+i)*16+g.z)*130;
        for(uint j=0;j<4;j++) dst[tid*4+j]=parts[i].num[j];
        if(!tid) {
            dst[128]=parts[i].peak;
            dst[129]=parts[i].mass;
        }
    }
}
kernel void ms_glob_fold(BASE,GRID) {
    LIVE;
    Partial p=sink(a,r,g.x);
    for(uint j=0;j<16;j++) {
        auto src=a.split+((r*H+g.x)*16+j)*130;
        float4 num=float4(*reinterpret_cast<device packed_float4*>(src+tid*4));
        merge(p,num,src[128],src[129]);
    }
    finish_attention(a,r,g.x,tid,p);
}
"""

_ROUTER = r"""
kernel void ms_router_gemv(BASE,BF(w,2),GRID) {
    LIVE;
    LANES;
    uint e=g.x*4+warp;
    if(e>=E) return;
    float sum=0;
    for(uint j=lane*4;j<D;j+=128) sum+=dot(load4(a.features+r*D+j),load4(w+e*D+j));
    float logit=simd_sum(sum);
    if(!lane) a.logits[r*E+e]=logit;
}
kernel void ms_router_top8_sort(BASE,FP(bias,2),GRID) {
    LANES;
    threadgroup uint chosen[128], counts[128], starts[128];
    threadgroup float selected[128];
    uint live=ctl.live*8;
    if(warp<ctl.live) {
        float unbiased[4], scores[4];
        bool good=true;
        for(uint j=0;j<4;j++) {
            uint e=lane+j*32;
            float x=e<E ? a.logits[warp*E+e] : 0.f;
            float correction=e<E ? bias[e] : 0.f;
            good=good && finite_bits(x) && finite_bits(correction);
            unbiased[j]=1.f/(1.f+exp(-x));
            scores[j]=e<E ? unbiased[j]+correction : -INFINITY;
        }
        good=simd_all(good);
        if(!good && !lane) a.bad[warp]=1;
        for(uint k=0;k<8;k++) {
            float best=-INFINITY;
            uint id=128;
            for(uint j=0;j<4;j++) if(scores[j]>best) {
                best=scores[j];
                id=lane+32*j;
            }
            float high=simd_max(best);
            uint winner=simd_min(best==high ? id : 128u);
            if(!good) winner=k;
            if(lane==(winner&31)) {
                chosen[warp*8+k]=winner;
                selected[warp*8+k]=good ? unbiased[winner>>5] : NAN;
                scores[winner>>5]=-INFINITY;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(warp<ctl.live) {
        float prob=lane<8 ? selected[warp*8+lane] : 0.f;
        float denom=simd_sum(prob)+1.e-20f;
        if(lane<8) a.probs[warp*8+lane]=prob/denom*ROUTE;
    }
    // One bin per expert. Equal keys retain their original compact rank.
    if(tid<E) {
        uint n=0;
        for(uint j=0;j<live;j++) n+=chosen[j]==tid;
        counts[tid]=n;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<E) {
        uint start=0,run=0;
        for(uint e=0;e<tid;e++) {
            start+=counts[e];
            run+=(counts[e]+7)/8;
        }
        starts[tid]=start;
        for(uint j=0;j<counts[tid];j+=8) {
            a.run_expert[run]=tid;
            a.run_start[run]=start+j;
            a.run_len[run++]=min(8u,counts[tid]-j);
        }
        if(tid==E-1) a.n_runs[0]=run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<live) {
        uint e=chosen[tid], dst=starts[e];
        for(uint j=0;j<tid;j++) dst+=chosen[j]==e;
        a.inv[tid]=dst;
        a.lhs[dst]=tid/8;
    }
}
"""

_EXPERTS = r"""
inline bfloat activate(float g,float u,bool nv) {
    g=float(bfloat(g));
    u=float(bfloat(u));
    if(is_nan_b(g)||is_nan_b(u)) return bfloat(NAN);
    float gate=tanh(nv ? clamp(g/GC,-15.f,15.f) : g/GC)*GC;
    float up=tanh(nv ? clamp(u/UC,-15.f,15.f) : u/UC)*UC;
    return bfloat(gate*(1.f/(1.f+exp(-g)))*up);
}

template<bool Gate>
inline void nvfp4(device Arena &a,constant Visit &z,device const uint *w,
                  device const uchar *scales,device const float *outer,uint3 g,uint tid) {
    if(g.y>=a.n_runs[0]) return;
    LANES;
    constexpr uint N=Gate ? F : D, K=Gate ? D : F;
    uint expert=a.run_expert[g.y], start=a.run_start[g.y], len=a.run_len[g.y];
    uint sub=lane/8, klane=lane%8;
    uint col=Gate ? g.x*8+warp*2+(sub&1) : g.x*16+warp*4+sub;
    uint row=expert*(Gate ? 2*N : N)+col+(Gate && sub>=2 ? N : 0);
    bool fast=Gate ? z.fast_gate : z.fast_down;
    auto x=Gate ? a.features : a.hidden;
    float acc[8]={};
    for(uint base=0;base<K;base+=256) {
        bool tail=base+256>K;
        uint k=base+klane*(tail ? 16 : 32);
        ulong block=(ulong(row)*ulong(K)+ulong(k))/16;
        auto wp=w+block*2;
        uint4 bits=tail ? uint4(wp[0],wp[1],0,0) : uint4(*reinterpret_cast<device const packed_uint4*>(wp));
        uint code=uint(scales[block])|(tail ? 0 : uint(scales[block+1])<<8);
        float2 scale=fast ? float2(as_type<float>(((code&255)<<20)+0x43000000u),
                                   as_type<float>(((code>>8)<<20)+0x43000000u)) : e4m3(code).xy;
        float4 aa,bb,cc,dd,ee,ff,gg,hh;
        decode_e2m1(bits.x,aa,bb);
        decode_e2m1(bits.y,cc,dd);
        if(!tail) {
            decode_e2m1(bits.z,ee,ff);
            decode_e2m1(bits.w,gg,hh);
        }
        #pragma unroll
        for(uint j=0;j<8;j++) if(j<len) {
            uint src=Gate ? a.lhs[start+j] : start+j;
            auto input=x+src*K+k;
            float d0=dot16(input,aa,bb,cc,dd);
            float d1=tail ? 0.f : dot16(input+16,ee,ff,gg,hh);
            acc[j]+=d0*scale.x+d1*scale.y;
        }
    }
    float gain=(fast ? 1.f/2688.f : 16384.f/2688.f)*outer[expert];
    #pragma unroll
    for(uint j=0;j<8;j++) if(j<len) {
        float sum=acc[j];
        sum+=simd_shuffle_xor(sum,ushort(4));
        sum+=simd_shuffle_xor(sum,ushort(2));
        sum+=simd_shuffle_xor(sum,ushort(1));
        float other=Gate ? simd_shuffle_down(sum,ushort(16)) : 0.f;
        if(!klane && (!Gate || sub<2)) {
            uint dst=(start+j)*N+col;
            if(Gate) a.hidden[dst]=activate(sum*gain,other*gain,true);
            else a.projected[dst]=bfloat(sum*gain);
        }
    }
}
template<bool Gate>
inline void mxfp8(device Arena &a,device const uint *w,device const uchar *scales,uint3 g,uint tid) {
    if(g.y>=a.n_runs[0]) return;
    LANES;
    constexpr uint N=Gate ? F : D, K=Gate ? D : F;
    uint expert=a.run_expert[g.y], start=a.run_start[g.y], len=a.run_len[g.y];
    uint col=g.x*4+warp;
    auto x=Gate ? a.features : a.hidden;
    float acc[2][8]={};
    for(uint j=lane;j<K/8;j+=32) {
        for(uint u=0;u<(Gate ? 2u : 1u);u++) {
            uint row=expert*(Gate ? 2*N : N)+col+u*N;
            uint code=scales[ulong(row)*ulong(K/32)+ulong(j/4)];
            auto wp=w+ulong(row)*ulong(K/4)+ulong(2*j);
            // E8M0 code zero is 2^-127. Avoid flushing the scale to zero.
            float scale=code==255 ? NAN : as_type<float>((code ? code : 63u)<<23);
            float4 lo=e4m3(wp[0])*scale, hi=e4m3(wp[1])*scale;
            #pragma unroll
            for(uint k=0;k<8;k++) if(k<len) {
                uint src=Gate ? a.lhs[start+k] : start+k;
                auto input=x+src*K+8*j;
                float value=dot(lo,load4(input))+dot(hi,load4(input+4));
                acc[u][k]+=code ? value : value*as_type<float>(64u<<23);
            }
        }
    }
    #pragma unroll
    for(uint k=0;k<8;k++) if(k<len) {
        float g0=simd_sum(acc[0][k]), u=simd_sum(acc[1][k]);
        if(!lane) {
            uint dst=(start+k)*N+col;
            if(Gate) a.hidden[dst]=activate(g0,u,false);
            else a.projected[dst]=bfloat(g0);
        }
    }
}
#define EXPERT LAYER,device const uint *w [[buffer(3)]],device const uchar *scales [[buffer(4)]],FP(outer,5),GRID
kernel void ms_nvfp4_gate(EXPERT) { nvfp4<true>(a,z,w,scales,outer,g,tid); }
kernel void ms_nvfp4_down(EXPERT) { nvfp4<false>(a,z,w,scales,outer,g,tid); }
kernel void ms_mxfp8_gate(EXPERT) { mxfp8<true>(a,w,scales,g,tid); }
kernel void ms_mxfp8_down(EXPERT) { mxfp8<false>(a,w,scales,g,tid); }
"""

_OUTPUT = r"""
kernel void ms_pack(BASE,GRID) {
    uint r=g.x;
    if(r>=ctl.live) return;
    LANES;
    threadgroup float scores[8];
    threadgroup uint ids[8], flags[8];
    uint id=VOC,bad=a.bad[r];
    float best=-INFINITY;
    for(uint j=tid;j<TILES;j+=256) {
        float value=a.scores[r*TILES+j];
        uint col=a.ids[r*TILES+j];
        bad|=col==VOC;
        if(value>best || (value==best && col<id)) {
            best=value;
            id=col;
        }
    }
    float high=simd_max(best);
    uint winner=simd_min(best==high ? id : VOC);
    bad=simd_max(bad);
    if(!lane) {
        scores[warp]=high;
        ids[warp]=winner;
        flags[warp]=bad;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!warp) {
        best=lane<8 ? scores[lane] : -INFINITY;
        high=simd_max(best);
        winner=simd_min(lane<8 && best==high ? ids[lane] : VOC);
        bad=simd_max(lane<8 ? flags[lane] : 0u);
        if(!lane) {
            auto &out=ctl.rows[ctl.slot[r]];
            out.out_token=bad ? -1 : int(winner);
            out.score=bad ? NAN : high;
            out.nonfinite=bad;
        }
    }
}
"""


def prefix_copy_msl(max_batch: int = 16, suffix_kv: bool = False) -> str:
    """Emit ms_prefix_copy with shift-safe batched dst_mask fan-out on op_code=2."""
    if type(max_batch) is not int or not 1 <= max_batch <= 32:
        raise ValueError("max_batch must be an integer in 1..32")
    promote = "" if suffix_kv else r"""
    if(ctl.op!=1 || ctl.src>=MAX_BATCH || !ctl.length || ctl.length>CAP) return;
    constexpr ulong ring=ulong(NS)*2*KV*W*8;
    for(ulong i=tid;i<ring;i+=stride) shared_slid[i]=slid[ulong(ctl.src)*ring+i];
    for(ulong i=tid;i<history;i+=stride) shared_hist[i]=hist[ulong(ctl.src)*history+i];
    constexpr ulong planes=ulong(NG)*2*KV;
    ulong live=ulong(ctl.length)*8;
    for(ulong i=tid;i<planes*live;i+=stride) {
        ulong plane=i/live, col=i%live;
        shared_glob[plane*CAP*8+col]=glob[(ulong(ctl.src)*planes+plane)*CTX*8+col];
    }"""
    return f"""
struct PrefixControl {{
    uint wipe[6], op, src, dst, length, dst_mask;
}};
kernel void ms_prefix_copy(constant PrefixControl &ctl [[buffer(0)]],
                           device const uint4 *slid [[buffer(1)]],
                           device const uint4 *glob [[buffer(2)]],
                           device uint4 *hist [[buffer(3)]],
                           device uint4 *shared_slid [[buffer(4)]],
                           device uint4 *shared_glob [[buffer(5)]],
                           device uint4 *shared_hist [[buffer(6)]],
                           uint tid [[thread_position_in_grid]], uint stride [[threads_per_grid]]) {{
    // Copy opaque 16-byte vectors. Sliding rings retain absolute positions.
    constexpr uint MAX_BATCH={max_batch}u;
    static_assert(MAX_BATCH>=1u && MAX_BATCH<=32u);
    constexpr uint batch_mask=~0u>>(32u-MAX_BATCH);
    constexpr ulong history=ulong(VIS)*3*C/4;
    if(ctl.op==2) {{
        uint mask=ctl.dst_mask ? (ctl.dst_mask&batch_mask)
                               : (ctl.dst<MAX_BATCH ? (1u<<ctl.dst) : 0u);
        if(!mask) return;
        for(ulong i=tid;i<history;i+=stride) {{
            uint4 val=shared_hist[i];
            uint m=mask;
            while(m) {{
                uint s=ctz(m);
                m&=m-1u;
                hist[ulong(s)*history+i]=val;
            }}
        }}
        return;
    }}{promote}
}}
"""


# Legacy compatibility constant for callers not yet migrated to prefix_copy_msl(max_batch, suffix_kv).
_PREFIX_COPY = r"""
struct PrefixControl {
    uint wipe[6], op, src, dst, length, dst_mask;
};
kernel void ms_prefix_copy(constant PrefixControl &ctl [[buffer(0)]],
                           device const uint4 *slid [[buffer(1)]],
                           device const uint4 *glob [[buffer(2)]],
                           device uint4 *hist [[buffer(3)]],
                           device uint4 *shared_slid [[buffer(4)]],
                           device uint4 *shared_glob [[buffer(5)]],
                           device uint4 *shared_hist [[buffer(6)]],
                           uint tid [[thread_position_in_grid]], uint stride [[threads_per_grid]]) {
    // Copy opaque 16-byte vectors. Sliding rings retain absolute positions.
    constexpr ulong history=ulong(VIS)*3*C/4;
    if(ctl.op==2) {
        uint mask=ctl.dst_mask ? ctl.dst_mask
                               : (ctl.dst<16 ? (1u<<ctl.dst) : 0u);
        if(!mask) return;
        for(ulong i=tid;i<history;i+=stride) {
            uint4 val=shared_hist[i];
            uint m=mask;
            while(m) {
                uint s=ctz(m);
                m&=m-1u;
                hist[ulong(s)*history+i]=val;
            }
        }
        return;
    }
    if(ctl.op!=1 || ctl.src>=16 || !ctl.length || ctl.length>CAP) return;
    constexpr ulong ring=ulong(NS)*2*KV*W*8;
    for(ulong i=tid;i<ring;i+=stride) shared_slid[i]=slid[ulong(ctl.src)*ring+i];
    for(ulong i=tid;i<history;i+=stride) shared_hist[i]=hist[ulong(ctl.src)*history+i];
    constexpr ulong planes=ulong(NG)*2*KV;
    ulong live=ulong(ctl.length)*8;
    for(ulong i=tid;i<planes*live;i+=stride) {
        ulong plane=i/live, col=i%live;
        shared_glob[plane*CAP*8+col]=glob[(ulong(ctl.src)*planes+plane)*CTX*8+col];
    }
}
"""


def _wipe(slots, shared):
    # Two independent atomic words preserve the full 64-bit OR on Apple GPUs.
    buffers = [3, 4, 5, 6] + ([7, 8, 9] if shared else [])
    code = []
    for phase in ("zero", "verify"):
        args = [f"device ulong *buf{i} [[buffer({i-2})]]" for i in buffers]
        code.append(f"kernel void ms_wipe_slot_{phase}(device atomic_uint *ctrl [[buffer(0)]],"
                    + ",".join(args) + ",uint2 g [[thread_position_in_grid]],"
                    "uint2 size [[threads_per_grid]]) {")
        code.append("""
            uint s=g.y;
            uint mask=atomic_load_explicit(ctrl,memory_order_relaxed);
            [[maybe_unused]] ulong bits=0;
        """)
        if shared:
            code.append("uint prefix=atomic_load_explicit(ctrl+1,memory_order_relaxed);")
        for i in buffers:
            private = i < 6
            words = slots[i].nbytes // (128 if private else 8)
            condition = "s<16 && ((mask>>s)&1)" if private else f"s=={i+10}"
            if i > 6:
                condition += " && prefix"
            start = f"ulong(s)*{words}ul" if private else "0ul"
            op = "p[j]=0;" if phase == "zero" else "bits|=p[j];"
            code.append(f"""
            if({condition}) {{
                auto p=buf{i}+{start};
                for(ulong j=g.x;j<{words}ul;j+=size.x) {op}
            }}
            """)
        if phase == "verify":
            code.append("""
            if(bits) {
                atomic_fetch_or_explicit(ctrl+3,uint(bits),memory_order_relaxed);
                atomic_fetch_or_explicit(ctrl+4,uint(bits>>32),memory_order_relaxed);
            }
            if(!g.x && !g.y)
                atomic_store_explicit(ctrl+5,atomic_load_explicit(ctrl+2,memory_order_relaxed),
                                      memory_order_relaxed);
            """)
        code.append("}\n")
    return "\n".join(code)
