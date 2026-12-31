"""Optional NAX mix-up and small-tree dense kernels for speculative decoding."""

MIX_UP_NAX_K = 64
MIX_UP_NAX_M_TILE = 32
MIX_UP_NAX_TG_LIMIT = 32768
MIX_UP_NAX_KERNELS = ("ms_mix_up_nax_attn3", "ms_mix_up_nax_mlp1")

# Each entry gives the plane count and first weight/message plane.
_VARIANTS = ((3, 0), (1, 3))


def b1_dense_msl() -> str:
    """Append after the W32 dense helpers and glue in the small-row library.

    Mix-down uses eight SIMD groups per column. The root-only output GEMV
    uses two groups per column and four columns per threadgroup. The split-2
    combiner reads the panel workspace across a device barrier.
    """
    return r"""
kernel void ms_b1_mix_down(LAYER,BF(w,3),GRID,uint3 groups [[threadgroups_per_grid]]) {
    LIVE;
    LANES;
    uint p=groups.z==1 ? 3 : g.z, row=g.z*RMAX+r, col=g.x;
    constexpr uint chunks=2*D/128;
    threadgroup float dots[chunks][32];
    // Stripe the loads across eight groups, retaining the stock per-lane order.
    for(uint k=warp;k<chunks;k+=8) {
        uint j=k*128+lane*4;
        dots[k][lane]=dot(load4(a.pair+row*2*D+j),load4(w+(p*64+col)*2*D+j));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(warp) return;
    float dot_sum=0;
    #pragma unroll
    for(uint k=0;k<chunks;k++) dot_sum+=dots[k][lane];
    float value=simd_sum(dot_sum);
    if(!lane) a.low[row*64+col]=bfloat(value);
}

// Same newest-to-oldest tap order and BF16 output as conv_tree.
inline float b1_conv(float4 past,device const float *taps,device const float *bias,
                     uint j,float4 dyn,bool dynamic) {
    float sum=0;
    #pragma unroll
    for(uint l=0;l<4;l++) sum+=past[l]*(taps[l*C+j]+dyn[l]);
    if(BIAS) sum+=bias[j];
    return float(bfloat((sum+past.x)*rsqrt(dynamic ? 9.f : 5.f)));
}

kernel void ms_b1_oproj_gemv_conv(LAYER,I8(w,3),FP(os,4),FP(history,5),FP(taps,6),FP(bias,7),GRID) {
    LIVE;
    LANES;
    threadgroup int part[4][2];
    uint col=warp/2, split=warp%2, c=g.x*4+col, offset=split*(A/2);
    int partial=w32_dot<A/2,16>(a.ocodes+r*A+offset,w+c*A+offset,lane);
    if(!lane) part[col][split]=partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!lane && !split) {
        int sum=part[col][0]+part[col][1];
        uint k=2*KVC+c;
        bfloat raw=bfloat(float(sum)*(a.osx[r]*os[c]));
        stage_raw(a,ctl.flags,z.v,r,k,raw);
        // At the root all three predecessors come from committed history.
        auto hist=history+(s*VIS+z.v)*3*C;
        float4 past(float(raw),hist[2*C+k],hist[C+k],hist[k]);
        float out=b1_conv(past,taps,bias,k,float4(0),false);
        a.x[r*D+c]=z.boundary ? out : out+a.x[r*D+c];
    }
}

inline bfloat b1_proj_sk2(device const Arena &a,device const int *tmp,uint plane,
                          uint r,uint c,float sw) {
    int sum=w32_combine<P,2>(tmp,r,c);
    return bfloat(float(sum)*(a.sx[plane*RMAX+r]*sw));
}

kernel void ms_b1_combine_post_qkv_sk2(LAYER,FP(sq,3),FP(sk,4),FP(sv,5),
                                       device const int *tmp [[buffer(6)]],FP(history,7),
                                       FP(qgain,8),FP(rgain,9),FP(taps,10),FP(bias,11),BF(matrix,12),GRID) {
    LIVE;
    uint h=g.x, pos=ctl.rows[r].pos;
    auto y=a.proj+r*P;
    if(h<H) {
        float factor=z.sliding ? 1.f : 1.f+ALPHA*log(max(float(pos+1)/FLOOR_N,1.f));
        float4 q;
        float ss=0;
        for(uint j=0;j<4;j++) {
            uint k=h*128+tid+j*32;
            q[j]=float(b1_proj_sk2(a,tmp,0,r,k,sq[k]))*qgain[k];
            ss+=q[j]*q[j];
            uint gate=GATE+k;
            y[gate]=b1_proj_sk2(a,tmp,0,r,gate,sq[gate]);
        }
        float inv=clip_norm(simd_sum(ss),QCLIP);
        for(uint j=0;j<4;j++) y[h*128+tid+j*32]=bfloat(float(bfloat(q[j]*inv))*factor);
        uint k=h*16+tid;
        float rel=tid<16 ? float(b1_proj_sk2(a,tmp,0,r,A+k,sq[A+k]))*rgain[k] : 0.f;
        float rc=clip_norm(simd_sum(rel*rel),RCLIP);
        if(tid<16) y[A+k]=bfloat(float(bfloat(rel*rc))*factor);
        if(!tid) {
            uint sink=A+16*H+h;
            y[sink]=b1_proj_sk2(a,tmp,0,r,sink,sq[sink]);
        }
        return;
    }
    uint v=(h-H)/KV, head=(h-H)%KV, offset=(h-H)*128;
    uint plane=w32_plane(z,v+1);
    float4 dyn=0;
    if(z.dynamic) {
        auto input=a.features+(plane*RMAX+r)*D;
        for(uint l=0;l<4;l++) {
            float dot_sum=0;
            auto w=matrix+((h-H)*4+l)*D;
            for(uint j=4*tid;j<D;j+=128) dot_sum+=dot(load4(input+j),load4(w+j));
            dyn[l]=simd_sum(dot_sum);
        }
    }
    auto hist=history+(s*VIS+z.v)*3*C;
    int p1=ctl.rows[r].p1, p2=ctl.rows[r].p2, p3=ctl.rows[r].p3;
    float4 vals;
    for(uint j=0;j<4;j++) {
        uint k=offset+4*tid+j;
        float sw=(v ? sv : sk)[head*128+4*tid+j];
        bfloat raw=b1_proj_sk2(a,tmp,plane,r,QR+k,sw);
        y[QR+k]=raw;
        stage_raw(a,ctl.flags,z.v,r,k,raw);
        // Other groups may still be writing proj. Reconstruct each ancestor
        // from immutable partials using its own activation scale.
        float prev1=p1>=0 ? float(b1_proj_sk2(a,tmp,plane,uint(p1),QR+k,sw)) : hist[2*C+k];
        float prev2=p2>=0 ? float(b1_proj_sk2(a,tmp,plane,uint(p2),QR+k,sw)) : hist[(p1>=0 ? 2 : 1)*C+k];
        float prev3=p3>=0 ? float(b1_proj_sk2(a,tmp,plane,uint(p3),QR+k,sw)) :
                           hist[(p2>=0 ? 2 : p1>=0 ? 1 : 0)*C+k];
        vals[j]=b1_conv(float4(float(raw),prev1,prev2,prev3),taps,bias,k,dyn,z.dynamic);
    }
    float ss=simd_sum(dot(vals,vals));
    float inv=v ? rsqrt(ss/128.f+EPS) : clip_norm(ss,QCLIP);
    uint packed=pack_rne(float4(bfloat4(vals*inv))*(v ? 32.f : 16.f));
    uint idx=(r*KV+head)*32+tid;
    if(v) a.spec_v[idx]=packed;
    else a.spec_k[idx]=packed;
    stage_kv(a,ctl.flags,z.v,idx,v,packed);
}
"""


def mix_up_nax_tg_bytes(sources: int, *, two_src_msg: bool = True) -> dict[str, int]:
    """Count BF16 inputs and weights plus FP32 gates, messages and probabilities."""
    if type(sources) is not int or sources < 1:
        raise ValueError("expected a positive integer message source count")
    m, k = MIX_UP_NAX_M_TILE, MIX_UP_NAX_K
    if type(two_src_msg) is not bool:
        raise ValueError("two_src_msg must be boolean")
    shared = (m + k) * k * 2 + m * k * 4
    sizes = {name: shared + (m * (k + planes * sources) * 4 if two_src_msg else 0)
             for name, (planes, _) in zip(MIX_UP_NAX_KERNELS, _VARIANTS, strict=True)}
    if max(sizes.values()) > MIX_UP_NAX_TG_LIMIT:
        raise ValueError("mix-up threadgroup storage exceeds 32 KiB")
    return sizes


def mix_up_nax_grid(rows_cap: int, d_model: int = 2304) -> tuple[int, int, int]:
    if type(rows_cap) is not int or rows_cap < 1:
        raise ValueError("rows_cap must be a positive integer")
    if type(d_model) is not int or d_model < 1 or d_model % 64 or (2 * d_model) % 128:
        raise ValueError("d_model must be a positive multiple of 64")
    return d_model // 64, (rows_cap + MIX_UP_NAX_M_TILE - 1) // MIX_UP_NAX_M_TILE, 1


def use_mix_up_nax(rows_cap: int, cores: int, *, d_model: int = 2304, sources: int = 2,
                   two_src_msg: bool = True, min_core_fill: float = 0.75) -> bool:
    """Use the tiled path only when the dispatch can occupy enough cores."""
    if (type(cores) is not int or cores < 1
            or type(min_core_fill) not in (int, float) or not 0 < min_core_fill <= 1):
        return False
    try:
        gx, gy, _ = mix_up_nax_grid(rows_cap, d_model)
        mix_up_nax_tg_bytes(sources, two_src_msg=two_src_msg)
    except ValueError:
        return False
    return gx * gy >= cores * min_core_fill


def mix_up_nax_msl(sources: int, *, two_src_msg: bool = True) -> str:
    sizes = mix_up_nax_tg_bytes(sources, two_src_msg=two_src_msg)
    # Materialized messages are consumed once. Read directly at the output
    # coordinate, with no probability tile or intermediate message buffer.
    source = _MIX_UP.replace("MIX_RECONSTRUCT", str(int(two_src_msg)))
    source += f"static_assert(END-PRE=={sources}u);\n"
    for name, (planes, first) in zip(MIX_UP_NAX_KERNELS, _VARIANTS, strict=True):
        source += f"""
kernel void {name}(LAYER,BF(w,3),GRID) {{
    threadgroup MixUpTile<{planes}> t;
    static_assert(sizeof(t)=={sizes[name]} && {sizes[name]}<={MIX_UP_NAX_TG_LIMIT});
    mix_up_tile<{planes},{first}>(a,w,ctl.live,z.msg,g,tid,t);
}}
"""
    return source


_MIX_UP = r"""
static_assert((2*D)%128==0 && D%64==0);
inline bfloat4 mix_vec(device const bfloat *x) {
    return as_type<bfloat4>(ushort4(*reinterpret_cast<device const packed_ushort4*>(x)));
}

template<uint Planes>
struct MixUpTile {
    alignas(16) bfloat xs[32*64], ws[64*64];
    alignas(16) float f[32*64];
#if MIX_RECONSTRUCT
    alignas(16) float msg[32*64], prob[Planes*32*(END-PRE)];
#endif
};

template<uint Planes,uint First>
inline void mix_up_tile(device Arena &a,device const bfloat *w,uint live,uint msg0,
                        uint3 g,uint tid,threadgroup MixUpTile<Planes> &t) {
    uint r0=g.y*32, col0=g.x*64;
    if(r0>=live) return;
    uint len=min(32u,live-r0);
#if MIX_RECONSTRUCT
    constexpr uint NSrc=END-PRE;
    for(uint i=tid;i<Planes*32*NSrc;i+=256) {
        uint lr=i/NSrc%32, p=First+i/(32*NSrc);
        t.prob[i]=lr<len ? a.msg_prob[((msg0+p)*RMAX+r0+lr)*NSrc+i%NSrc] : 0.f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    constexpr auto desc=matmul2d_descriptor(16,64,dynamic_length_v<int>,false,true,false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<8>> op;
    threadgroup bfloat *xs=t.xs, *ws=t.ws;
    using MatX=decltype(tensor(xs,dextents<int,2>{64,16},array<int,2>{1,64}));
    using MatW=decltype(tensor(ws,dextents<int,2>{64,64},array<int,2>{1,64}));
    for(uint plane=0;plane<Planes;plane++) {
        uint p=First+plane, base=plane*RMAX+r0;
        for(uint i=tid;i<32*16;i+=256) {
            uint lr=i/16;
            reinterpret_cast<threadgroup bfloat4*>(xs)[i]=lr<len ?
                mix_vec(a.low+base*64+i*4) : bfloat4(0);
#if MIX_RECONSTRUCT
            if(lr<len) {
                float4 m=0.f;
                for(uint b=0;b<NSrc;b++) {
                    auto src=a.msg_src+(b*RMAX+r0+lr)*D+col0+(i%16)*4;
                    m+=t.prob[(plane*32+lr)*NSrc+b]*float4(*reinterpret_cast<device const packed_float4*>(src));
                }
                reinterpret_cast<threadgroup float4*>(t.msg)[i]=m;
            }
#endif
        }
        // Reuse the weight tile. Keep f in FP32 and consume g from the accumulator.
        #pragma unroll
        for(uint gate=0;gate<2;gate++) {
            for(uint i=tid;i<64*16;i+=256)
                reinterpret_cast<threadgroup bfloat4*>(ws)[i]=mix_vec(w+((2*p+gate)*D+col0)*64+i*4);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto rw=tensor(ws,dextents<int,2>{64,64},array<int,2>{1,64});
            for(uint offset=0;offset<len;offset+=16) {
                auto lx=tensor(xs+offset*64,dextents<int,2>{64,16},array<int,2>{1,64});
                auto acc=op.template get_destination_cooperative_tensor<MatX,MatW,float>();
                #pragma unroll
                for(int j=0;j<acc.get_capacity();j++) if(acc.is_valid_element(j)) acc[j]=0.f;
                op.run(lx,rw,acc);
                #pragma unroll
                for(int j=0;j<acc.get_capacity();j++) if(acc.is_valid_element(j)) {
                    auto idx=acc.get_multidimensional_index(j);
                    uint lr=offset+idx[1], i=lr*64+idx[0];
                    if(!gate) t.f[i]=acc[j];
                    else if(lr<len) {
                        uint dst=(base+lr)*D+col0+idx[0];
                        float2 fg=tanh(float2(t.f[i],acc[j]));
#if MIX_RECONSTRUCT
                        float message=t.msg[i];
#else
                        float message=load_msg(a,msg0+p,r0+lr,col0+idx[0]);
#endif
                        a.raw[dst]=(1.f-fg.x)*a.raw[dst]+fg.y*message;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
"""
