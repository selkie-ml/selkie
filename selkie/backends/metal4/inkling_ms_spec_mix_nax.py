"""Optional 256-thread NAX mix-up over the existing BF16 weights and residual sources."""

MIX_UP_NAX_K = 64
MIX_UP_NAX_M_TILE = 32
MIX_UP_NAX_TG_LIMIT = 32768
MIX_UP_NAX_KERNELS = ("ms_mix_up_nax_attn3", "ms_mix_up_nax_mlp1")

# Each entry gives the plane count and first weight/message plane.
_VARIANTS = ((3, 0), (1, 3))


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
