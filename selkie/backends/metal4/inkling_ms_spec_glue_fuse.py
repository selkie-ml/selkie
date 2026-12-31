"""Small speculative-tree dispatches. Generate only, without loading a Metal SDK.

Use the same Arena options as spec_source. The extra sq_part allocation is
3 * RMAX * (D/8) FP32 elements. Use the producer's actual split count for sk.
"""
from dataclasses import dataclass
from math import ceil

from . import inkling_ms_spec_kernels as stock
from .inkling_ms_kernels import _validate_mix_up_row_batch
from .inkling_ms_plan import _slots, _visit_table


@dataclass(frozen=True)
class BoundaryPrePolicy:
    save_into_read_visit: int
    direct_pre_visits: tuple[int, ...]
    barriers_removed: int
    dispatches_removed: int


def boundary_pre_policy(c):
    if c.loop_start % c.n_layers_per_attn_res_block:
        raise ValueError("direct pre requires a boundary that overwrites x")
    visits = tuple(v for v, i in enumerate(c.visits) if i == c.loop_start)
    return BoundaryPrePolicy(visits[0], visits[1:], len(visits), len(visits))


def sliding_cse_visits(c):
    return tuple(int(v) for v, _, _, sliding, mix, *_ in _visit_table(c) if sliding and mix)


def saved_block_reads_per_row(c):
    return 2 * len(sliding_cse_visits(c))


def saved_block_read_bytes(c, m):
    """FP32 x and prior block loads avoided versus three cached plane reads."""
    table = _visit_table(c)
    return 2 * m * c.d_model * 4 * sum(1 + int(table[v, 6]) for v in sliding_cse_visits(c))


MIX_MODES = ("read_pair_wide", "read_mix_down", "read_mix_down_cse", "row_owned")


def _validate_modes(mix_mode, one_tg_router, fused_read_router):
    if mix_mode not in MIX_MODES:
        raise ValueError(f"mix_mode must be one of {MIX_MODES}")
    if one_tg_router and fused_read_router:
        raise ValueError("choose only one router fusion")


def estimate_barrier_savings(c, *, mix_mode="read_pair_wide", one_tg_router=False,
                             fused_read_router=False):
    """Count adjacent dispatch boundaries once, excluding internal TG fences."""
    _validate_modes(mix_mode, one_tg_router, fused_read_router)
    visits = len(c.visits)
    mixed = int(_visit_table(c)[:, 4].sum())
    plain = visits - mixed
    savings = dict(read_norm=2 * plain, read_mix_down=0 if mix_mode == "read_pair_wide" else 2 * mixed,
                   mix_up_norm=2 * mixed if mix_mode == "row_owned" else 0,
                   raw_conv=2 * visits, router=visits if one_tg_router else plain if fused_read_router else 0,
                   boundary=boundary_pre_policy(c).barriers_removed)
    return dict(**savings, total=sum(savings.values()))


@dataclass(frozen=True)
class GlueKernelMeta:
    kernel_name: str
    threads: int
    tg_mem_bytes: int
    bindings: tuple[str, ...]


@dataclass(frozen=True)
class GlueLaunchSpec(GlueKernelMeta):
    visit: int
    grid: tuple[int, int, int]
    barrier_group: int
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    sk: int | None = None


def _read_bytes(c, nt):
    return 4 * (nt // 32 + (c.n_blocks + 1) * (nt // 32 + 1))


def kernel_metadata(c, *, read_threads=1024, r_tile=16, tile=8, row_batch=4):
    """Bindings are positional. Visit and layer weight names resolve per launch."""
    _validate_mix_up_row_batch(row_batch)
    if read_threads not in (256, 512, 1024) or r_tile not in (4, 8, 16) or tile not in (8, 16, 32):
        raise ValueError("unsupported thread, row or expert tile")
    if c.d_model % 128 or c.n_blocks >= 32 or c.n_experts > 128 or c.top_k != 8:
        raise ValueError("unsupported glue geometry")
    nt, d = read_threads, c.d_model
    temp, peaks = _read_bytes(c, nt), nt // 8
    suffix = f"_t{nt}"
    result = {}

    def add(name, threads, size, args):
        key = "ms_glue_" + name
        # Metal reports static storage rounded to a 16-byte allocation.
        size = (size + 15) & ~15
        if size >= 16384:
            raise ValueError(f"{key} uses {size} threadgroup bytes")
        result[key] = GlueKernelMeta(key, threads, size, ("ctl", "arena", *args.split()))

    add("block_read_cached"+suffix, nt, temp, "visit query")
    add("attn_read_norm"+suffix, nt, temp + 2*d + peaks, "visit query gain")
    add("mlp_read_norm"+suffix, nt, temp, "visit query gain")
    for name in ("read_mix_down", "attn_read_mix_down_slid_cse"):
        add(name+suffix, nt, temp + 4*d, "visit query down")
    for name in ("read_pair", "attn_read_pair_slid_cse"):
        add(name+suffix, nt, temp, "visit query")
    add("mix_up_sqpart", 256, 32*row_batch, "visit up sq_part")
    add("norm_from_sqpart"+suffix, nt, 2*d + 4 + peaks, "visit gain sq_part")
    row_nt = min(nt, 512)
    add(f"mix_up_norm_t{row_nt}", row_nt, 2*d + row_nt//4, "visit up gain")
    conv = "visit history taps conv_bias"
    add("oproj_raw_conv_res", 32*r_tile, 64*r_tile, conv+" scale sk")
    add("moe_raw_conv_res", 32*r_tile, 64*r_tile, conv)
    add("mlp_read_norm_router_split_e", 128, 2*d + _read_bytes(c, 128), "visit query gain router")
    add("router_split_e", 128, 0, "router")
    add(f"router_top8_t{tile}", 512, 1536, "visit bias")
    add("router_gemv_top8_1tg", 512, 1536 + 2*d, "visit router bias")
    add("messages_pre", 256, _read_bytes(c, 256), "message_query")
    return result


def tg_mem_bytes(kernel_name, c, *, r_tile=16, tile=8, row_batch=4):
    """Estimated static allocations including M5 Ultra alignment."""
    if kernel_name == "ms_mix_down":
        return 0
    suffix = kernel_name.rsplit("_t", 1)[-1]
    nt = int(suffix) if suffix in ("256", "512", "1024") else 1024
    if kernel_name.startswith("ms_glue_router_top8_t"):
        tile = int(suffix)
    return kernel_metadata(c, read_threads=nt, r_tile=r_tile, tile=tile,
                           row_batch=row_batch)[kernel_name].tg_mem_bytes


def build_glue_fusion_plan_specs(c, *, max_rows=16, active_m=4, read_threads=1024,
                                 r_tile=16, row_batch=4, tile=8, mix_mode: str = "read_pair_wide",
                                 sliding_cse=True, one_tg_router=False, fused_read_router=False, sk=4,
                                 two_src_msg=False, include_commit_buf=False, write_raw_vec=False,
                                 external_oproj=False):
    """Ordered replacements only. Keep intervening projection/attention/expert stages.

    active_m is the launch cap, not the Arena stride. Bind sk from the projection
    producer (the stock 16-row bucket produces four even with fewer live rows).
    read_pair_wide keeps stock ms_mix_down. Only read_mix_down_cse serializes
    the three attention projections. row_owned uses plain fused down and row up.
    """
    splits = (1, 8) if external_oproj else (1, 2, 3, 4)
    if not 1 <= active_m <= min(max_rows, r_tile) or max_rows not in stock.SPEC_BUCKETS or sk not in splits:
        raise ValueError("invalid active rows, Arena stride or split count")
    _validate_modes(mix_mode, one_tg_router, fused_read_router)
    policy = boundary_pre_policy(c)
    meta = kernel_metadata(c, read_threads=read_threads, r_tile=r_tile, tile=tile, row_batch=row_batch)
    meta["ms_mix_down"] = GlueKernelMeta("ms_mix_down", 256, 0, ("ctl", "arena", "visit", "down"))
    suffix = f"_t{read_threads}"
    rows, d = active_m, c.d_model
    result = []
    msg = "msg_src msg_prob" if two_src_msg else "msg"
    route = "bad probs run_expert run_start run_len n_runs inv lhs"
    extra = (" commit_raw" if include_commit_buf else "") + (" raw_vec" if write_raw_vec else "")

    def emit(name, grid, reads, writes, stage="", split=None):
        kernel = meta[name if name == "ms_mix_down" else "ms_glue_"+name]
        aliases = {"query": stage+"_query", "gain": stage+"_norm", "down": "mix_down",
                   "up": "mix_up", "scale": "o_scale"}
        weights = {"query", "gain", "down", "up", "scale", "router", "bias", "taps", "conv_bias"}
        bindings = tuple(f"{i}.{aliases.get(b, b)}" if b in weights else b for b in kernel.bindings)
        if external_oproj and split is not None:
            bindings += ("proj_partial",)
        result.append(GlueLaunchSpec(kernel.kernel_name, kernel.threads, kernel.tg_mem_bytes,
                                     bindings, int(v), (*grid, 1)[:3], len(result),
                                     tuple(reads.split()), tuple(writes.split()), split))

    for v, i, _, sliding, mix, _, _, boundary, *_ in _visit_table(c):
        if v in policy.direct_pre_visits:
            emit("messages_pre", (4*(c.loop_end-c.loop_start), rows), "x blocks", msg)
        for stage in ("attn", "mlp"):
            attn = stage == "attn"
            count = 3 if attn and (mix or not sliding) else 1
            grid = count, rows
            inputs = "pre blocks" if attn and v in policy.direct_pre_visits else "x blocks"
            saves = " blocks" if attn and boundary else ""
            if attn and v == policy.save_into_read_visit:
                saves += " pre"
            outputs = "features codes sx" if attn else "features"
            if mix:
                cse = attn and sliding and sliding_cse
                if mix_mode == "read_pair_wide":
                    name = "attn_read_pair_slid_cse" if cse else "read_pair"
                    emit(name+suffix, (1 if cse else count, rows), inputs+" "+msg, "raw pair"+saves, stage)
                    emit("ms_mix_down", (8, rows, count), "pair", "low", stage)
                else:
                    cse = cse and mix_mode == "read_mix_down_cse"
                    name = "attn_read_mix_down_slid_cse" if cse else "read_mix_down"
                    emit(name+suffix, (1 if cse else count, rows), inputs+" "+msg, "raw low"+saves, stage)
                if mix_mode == "row_owned":
                    emit(f"mix_up_norm_t{min(read_threads,512)}", grid, "low raw "+msg,
                         "raw "+outputs, stage)
                else:
                    emit("mix_up_sqpart", (d//8, ceil(rows/row_batch), count),
                         "low raw "+msg, "raw sq_part", stage)
                    emit("norm_from_sqpart"+suffix, grid, "raw sq_part", outputs, stage)
            elif attn or not fused_read_router:
                emit(stage+"_read_norm"+suffix, grid, inputs, outputs+saves, stage)
            else:
                emit("mlp_read_norm_router_split_e", (rows, ceil(c.n_experts/4)),
                     inputs, "features logits", stage)
            if attn:
                source = "partials osx"
                if external_oproj:
                    source = "raw_vec" if sk == 1 else "proj_partial osx"
                emit("oproj_raw_conv_res", (d//32, 1), source+" history"+("" if boundary else " x"),
                     "x"+extra, split=sk)
            else:
                if one_tg_router:
                    emit("router_gemv_top8_1tg", (1, 1), "features", "logits "+route)
                else:
                    if mix or not fused_read_router:
                        emit("router_split_e", (ceil(c.n_experts/4), rows), "features", "logits")
                    emit(f"router_top8_t{tile}", (1, 1), "logits", route)
                emit("moe_raw_conv_res", (d//32, 1), "projected inv probs x history", "x"+extra)
    return result


_READ = r"""
static_assert(D%128==0 && NB<32 && E<=128);
constant constexpr uint GLUE_LOOP_START=@START@u;

template<uint NT>
struct GlueReadTemp {
    float sm[NT/32], dots[NB+1][NT/32], prob[NB+1];
};

template<uint NT>
inline float glue_total(float x,uint tid,threadgroup float *sm) {
    float sub=simd_sum(x);
    if(!(tid&31)) sm[tid/32]=sub;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v=0;
    for(uint i=0;i<NT/32;i++) v+=sm[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v;
}

template<uint NT,bool READ_PRE,bool SAVE_PRE>
inline void block_read_cached(device Arena &a,uint r,uint count,device const float *query,
                              bool save,bool initial,uint tid,threadgroup GlueReadTemp<NT> &t,
                              thread float *raw_reg) {
    LANES;
    constexpr uint N_J=(D+NT-1)/NT;
    constexpr bool CACHE_ALL=NB*N_J<=48u;
    float x_reg[N_J], blk_reg[CACHE_ALL ? NB : 1][N_J];
    float ss=0;
    for(uint h=0;h<N_J;h++) {
        uint j=tid+h*NT;
        if(j>=D) break;
        float x=READ_PRE ? a.pre[r*D+j] : a.x[r*D+j];
        if(SAVE_PRE) a.pre[r*D+j]=x;
        x_reg[h]=x;
        ss+=x*x;
    }
    float inv=rsqrt(glue_total<NT>(ss,tid,t.sm)/float(D)+1.e-6f);
    for(uint b=0;b<=count;b++) {
        float score=0;
        for(uint h=0;h<N_J;h++) {
            uint j=tid+h*NT;
            if(j>=D) break;
            float u=b==count ? x_reg[h]*inv : a.blocks[(b*RMAX+r)*D+j];
            if constexpr (CACHE_ALL) {
                if(b<count) blk_reg[b][h]=u;
            }
            if(save && b==count) a.blocks[(count*RMAX+r)*D+j]=u;
            score+=u*query[j];
        }
        float sub=simd_sum(score);
        if(!lane) t.dots[b][warp]=sub;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!warp) {
        float score=0;
        if(lane<=count) for(uint w=0;w<NT/32;w++) score+=t.dots[lane][w];
        float logit=lane<=count ? score*rsqrt(float(D)) : -INFINITY;
        float mass=exp(logit-simd_max(logit));
        float prob=mass/simd_sum(mass);
        if(lane<=count) t.prob[lane]=prob;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint h=0;h<N_J;h++) {
        uint j=tid+h*NT;
        if(j>=D) break;
        float u=0;
        for(uint b=0;b<count;b++) {
            if constexpr (CACHE_ALL) u+=t.prob[b]*blk_reg[b][h];
            else u+=t.prob[b]*a.blocks[(b*RMAX+r)*D+j];
        }
        raw_reg[h]=initial ? x_reg[h] : count ? u+t.prob[count]*(x_reg[h]*inv) : x_reg[h]*inv;
    }
}

template<uint NT,bool MLP>
inline void glue_read(device Arena &a,constant Visit &z,device const float *query,
                      uint r,uint plane,uint tid,threadgroup GlueReadTemp<NT> &t,thread float *raw) {
    uint count=z.blocks+(MLP ? z.boundary : 0);
    bool save=!MLP && z.boundary && !plane;
    auto q=query+(z.sliding ? 0 : plane)*D;
    if(!MLP && z.boundary && z.i==GLUE_LOOP_START && z.mix)
        block_read_cached<NT,true,false>(a,r,count,q,save,false,tid,t,raw);
    else if(save && z.i==GLUE_LOOP_START)
        block_read_cached<NT,false,true>(a,r,count,q,true,false,tid,t,raw);
    else
        block_read_cached<NT,false,false>(a,r,count,q,save,!MLP && !z.i,tid,t,raw);
}

inline float4 glue_load4(threadgroup const bfloat *p) {
    ushort4 bits=ushort4(*reinterpret_cast<threadgroup const packed_ushort4*>(p));
    return float4(as_type<bfloat4>(bits));
}

template<uint NT>
inline void glue_quant(threadgroup const bfloat *feat,device char *q,device float *scale,
                       threadgroup uint *sm,uint tid,bool active) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint Packs=(D+4*NT-1)/(4*NT);
    float4 v[Packs];
    uint peak=0;
    for(uint j=0;j<Packs;j++) {
        uint k=4*(tid+NT*j);
        if(k>=D) break;
        v[j]=rotate128(glue_load4(feat+k),tid&31);
        uint4 bits=as_type<uint4>(v[j])&0x7fffffffu;
        peak=max(peak,max(max(bits.x,bits.y),max(bits.z,bits.w)));
    }
    peak=simd_max(peak);
    if(!(tid&31)) sm[tid>>5]=peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak=simd_max((tid&31)<NT/32 ? sm[tid&31] : 0u);
    bool bad=peak>=0x7f800000u;
    float top=max(as_type<float>(peak),1.e-8f);
    if(!tid) *scale=active ? (bad ? INFINITY : top/127.f) : 0.f;
    for(uint j=0;j<Packs;j++) {
        uint k=4*(tid+NT*j);
        if(k>=D) break;
        *reinterpret_cast<device char4*>(q+k)=bad ? char4(0) :
            char4(rint(clamp(v[j]*(127.f/top),-127.f,127.f)));
    }
}

kernel void ms_glue_block_read_cached_t@NT@(LAYER,FP(query,3),GRID) {
    LIVE;
    threadgroup GlueReadTemp<@NT@> t;
    float raw[(D+@NT@-1)/@NT@];
    glue_read<@NT@,false>(a,z,query,r,g.x,tid,t,raw);
    for(uint j=tid;j<D;j+=@NT@) a.raw[(g.x*RMAX+r)*D+j]=raw[j/@NT@];
}

template<uint NT,bool MLP>
inline void glue_feature(device Arena &a,constant Visit &z,device const float *query,
                         device const bfloat *gain,uint r,uint plane,uint tid,bool active,bool store,
                         threadgroup GlueReadTemp<NT> &t,threadgroup bfloat *feat) {
    float raw[(D+NT-1)/NT];
    if(active) glue_read<NT,MLP>(a,z,query,r,plane,tid,t,raw);
    float ss=0;
    if(active) for(uint j=tid;j<D;j+=NT) ss+=raw[j/NT]*raw[j/NT];
    float inv=rsqrt(glue_total<NT>(ss,tid,t.sm)/float(D)+EPS);
    bool gain_first=(MLP || z.i) && !z.mix;
    for(uint j=tid;j<D;j+=NT) {
        float w=float(gain[(z.sliding ? 0 : plane)*D+j]);
        float x=active ? raw[j/NT] : 0.f;
        bfloat y=active ? bfloat(gain_first ? x*(inv*w) : x*inv*w) : bfloat(0);
        if(store) a.features[(plane*RMAX+r)*D+j]=y;
        if(feat) feat[j]=y;
    }
}
kernel void ms_glue_attn_read_norm_t@NT@(LAYER,FP(query,3),BF(gain,4),GRID) {
    threadgroup GlueReadTemp<@NT@> t;
    threadgroup bfloat feat[D];
    threadgroup uint peaks[@NT@/32];
    uint row=g.x*RMAX+g.y;
    glue_feature<@NT@,false>(a,z,query,gain,g.y,g.x,tid,g.y<ctl.live,true,t,feat);
    glue_quant<@NT@>(feat,a.codes+row*D,a.sx+row,peaks,tid,g.y<ctl.live);
}
kernel void ms_glue_mlp_read_norm_t@NT@(LAYER,FP(query,3),BF(gain,4),GRID) {
    threadgroup GlueReadTemp<@NT@> t;
    glue_feature<@NT@,true>(a,z,query,gain,g.y,0,tid,g.y<ctl.live,true,t,nullptr);
}
"""

_MIX = r"""
template<uint NT,bool CSE,bool FUSE_DOWN>
inline void glue_down(device Arena &a,constant Visit &z,device const float *query,device const bfloat *w,
                      uint r,uint plane,bool mlp,uint tid,threadgroup GlueReadTemp<NT> &t,
                      threadgroup bfloat *pair_sm) {
    LANES;
    constexpr uint N_J=(D+NT-1)/NT;
    float raw_reg[N_J], msg_reg[N_J];
    if(mlp) glue_read<NT,true>(a,z,query,r,plane,tid,t,raw_reg);
    else glue_read<NT,false>(a,z,query,r,plane,tid,t,raw_reg);
    float sr=0;
    for(uint j=tid;j<D;j+=NT) sr+=raw_reg[j/NT]*raw_reg[j/NT];
    float ir=rsqrt(glue_total<NT>(sr,tid,t.sm)/float(D)+EPS);
    for(uint i=0;i<(CSE ? 3u : 1u);i++) {
        uint p=mlp ? 3 : plane+i, row=(plane+i)*RMAX+r;
        float sm=0;
        for(uint j=tid;j<D;j+=NT) {
            a.raw[row*D+j]=raw_reg[j/NT];
            float m=load_msg(a,z.msg+p,r,j);
            msg_reg[j/NT]=m;
            sm+=m*m;
        }
        // The first fence in glue_total also protects the previous pair's readers.
        float im=rsqrt(glue_total<NT>(sm,tid,t.sm)/float(D)+EPS);
        for(uint j=tid;j<D;j+=NT) {
            bfloat rv=bfloat(raw_reg[j/NT]*ir), mv=bfloat(msg_reg[j/NT]*im);
            if constexpr (FUSE_DOWN) {
                pair_sm[j]=rv;
                pair_sm[D+j]=mv;
            } else {
                a.pair[2*row*D+j]=rv;
                a.pair[(2*row+1)*D+j]=mv;
            }
        }
        if constexpr (FUSE_DOWN) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint col=warp;col<64;col+=NT/32) {
                float dot_sum=0;
                for(uint j=lane*4;j<2*D;j+=128)
                    dot_sum+=dot(glue_load4(pair_sm+j),load4(w+(p*64+col)*2*D+j));
                float value=simd_sum(dot_sum);
                if(!lane) a.low[row*64+col]=bfloat(value);
            }
        }
    }
}
kernel void ms_glue_read_pair_t@NT@(LAYER,FP(query,3),GRID,uint3 groups [[threadgroups_per_grid]]) {
    LIVE;
    threadgroup GlueReadTemp<@NT@> t;
    glue_down<@NT@,false,false>(a,z,query,nullptr,r,g.x,groups.x==1,tid,t,nullptr);
}
kernel void ms_glue_attn_read_pair_slid_cse_t@NT@(LAYER,FP(query,3),GRID) {
    LIVE;
    threadgroup GlueReadTemp<@NT@> t;
    glue_down<@NT@,true,false>(a,z,query,nullptr,r,0,false,tid,t,nullptr);
}
kernel void ms_glue_read_mix_down_t@NT@(LAYER,FP(query,3),BF(w,4),GRID,
                                       uint3 groups [[threadgroups_per_grid]]) {
    LIVE;
    threadgroup GlueReadTemp<@NT@> t;
    threadgroup bfloat pair_sm[2*D];
    glue_down<@NT@,false,true>(a,z,query,w,r,g.x,groups.x==1,tid,t,pair_sm);
}
kernel void ms_glue_attn_read_mix_down_slid_cse_t@NT@(LAYER,FP(query,3),BF(w,4),GRID) {
    LIVE;
    threadgroup GlueReadTemp<@NT@> t;
    threadgroup bfloat pair_sm[2*D];
    glue_down<@NT@,true,true>(a,z,query,w,r,0,false,tid,t,pair_sm);
}

kernel void ms_glue_mix_up_sqpart(LAYER,BF(w,3),device float *sq_part [[buffer(4)]],
                                 GRID,uint3 groups [[threadgroups_per_grid]]) {
    LANES;
    threadgroup float sq_sm[@BATCH@][8];
    uint p=groups.z==1 ? 3 : g.z, col=g.x*8+warp, row_base=g.y*@BATCH@u;
    if(row_base>=ctl.live) return;
    uint k=(lane&15)*4;
    float4 w4=load4(w+((p*2+lane/16)*D+col)*64+k);
    uint live_in_batch=min(@BATCH@u,ctl.live-row_base);
    for(uint i=0;i<live_in_batch;i++) {
        uint r=row_base+i;
        uint row=g.z*RMAX+r;
        float u=dot(load4(a.low+row*64+k),w4);
        float2 fg=tanh(simd_sum(lane<16 ? float2(u,0) : float2(0,u)));
        if(!lane) {
            float val=(1.f-fg.x)*a.raw[row*D+col]+fg.y*load_msg(a,z.msg+p,r,col);
            a.raw[row*D+col]=val;
            sq_sm[i][warp]=val*val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<live_in_batch) {
        float ss=0;
        for(uint j=0;j<8;j++) ss+=sq_sm[tid][j];
        uint row=g.z*RMAX+row_base+tid;
        sq_part[row*(D/8)+g.x]=ss;
    }
}
kernel void ms_glue_norm_from_sqpart_t@NT@(LAYER,BF(gain,3),FP(sq_part,4),GRID,
                                     uint3 groups [[threadgroups_per_grid]]) {
    LANES;
    threadgroup float inv;
    threadgroup bfloat feat[D];
    threadgroup uint peaks[@NT@/32];
    bool active=g.y<ctl.live, attn=groups.x==3;
    uint row=g.x*RMAX+g.y;
    if(!warp) {
        float ss=0;
        if(active) for(uint j=lane;j<D/8;j+=32) ss+=sq_part[row*(D/8)+j];
        float scale=rsqrt(simd_sum(ss)/float(D)+EPS);
        if(!lane) inv=scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=tid;j<D;j+=@NT@) {
        float w=float(gain[(z.sliding ? 0 : g.x)*D+j]);
        bfloat y=active ? bfloat(a.raw[row*D+j]*inv*w) : bfloat(0);
        a.features[row*D+j]=y;
        if(attn) feat[j]=y;
    }
    if(attn) glue_quant<@NT@>(feat,a.codes+row*D,a.sx+row,peaks,tid,active);
}
"""

_ROW = r"""
kernel void ms_glue_mix_up_norm_t@NT@(LAYER,BF(w,3),BF(gain,4),GRID,
                                     uint3 groups [[threadgroups_per_grid]]) {
    LANES;
    constexpr uint NT=@NT@, NW=NT/32;
    threadgroup float sm[NW];
    threadgroup bfloat feat[D];
    threadgroup uint peaks[NW];
    uint r=g.y, row=g.x*RMAX+r, p=groups.x==1 ? 3 : g.x;
    bool active=r<ctl.live;
    float val_reg[(D+NT-1)/NT], ss=0;
    uint k=(lane&15)*4;
    // All lanes reduce each column. One rotating owner retains its result.
    if(active) for(uint col=warp;col<D;col+=NW) {
        float u=dot(load4(a.low+row*64+k),load4(w+((p*2+lane/16)*D+col)*64+k));
        float2 fg=tanh(simd_sum(lane<16 ? float2(u,0) : float2(0,u)));
        if(lane==((col/NW)&31)) {
            float val=(1.f-fg.x)*a.raw[row*D+col]+fg.y*load_msg(a,z.msg+p,r,col);
            a.raw[row*D+col]=val;
            val_reg[col/NT]=val;
            ss+=val*val;
        }
    }
    float inv=rsqrt(glue_total<NT>(ss,tid,sm)/float(D)+EPS);
    for(uint col=warp+lane*NW;col<D;col+=NT) {
        float weight=float(gain[(z.sliding ? 0 : g.x)*D+col]);
        bfloat y=active ? bfloat(val_reg[col/NT]*inv*weight) : bfloat(0);
        a.features[row*D+col]=y;
        if(groups.x==3) feat[col]=y;
    }
    if(groups.x==3) glue_quant<NT>(feat,a.codes+row*D,a.sx+row,peaks,tid,active);
}
"""

_CONV = r"""
template<bool MoE,uint RT,bool WRITE_RAW_VEC>
inline void glue_conv(device SpecCtrl &ctl,device Arena &a,constant Visit &z,
                      device const float *history,device const float *taps,device const float *bias,
                      device const float *scale,device const int *partials,uint sk,uint r,uint j,
                      threadgroup bfloat *raw_sm) {
    uint lane=j&31, k=2*KVC+(MoE ? D : 0)+j;
    if(r<ctl.live) {
        float raw=0;
        if constexpr (MoE) {
            #pragma unroll
            for(uint h=0;h<8;h++) {
                uint route=r*8+h;
                raw+=float(a.projected[a.inv[route]*D+j])*a.probs[route];
            }
        } else if(@GEMV@ && sk==1) {
            // GEMV has already applied both scales and rounded to BF16.
            raw=float(a.raw_vec[r*D+j]);
        } else {
            long sum=0;
            for(uint h=0;h<sk;h++) sum+=partials[(ulong(h)*RMAX+r)*D+j];
            raw=float(sum)*(a.osx[r]*scale[j]);
        }
        bfloat rv=bfloat(raw);
        raw_sm[r*32+lane]=rv;
        stage_raw(a,ctl.flags,z.v,r,k,rv);
        if constexpr (WRITE_RAW_VEC) a.raw_vec[r*D+j]=rv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(r>=ctl.live) return;
    auto hist=history+(ctl.rows[r].stream*VIS+z.v)*3*C;
    float out=glue_conv_tree(ctl.rows[r],hist,taps,bias,raw_sm+lane,32,r,k,float4(0),false);
    if(MoE) a.x[r*D+j]=float(bfloat(a.x[r*D+j]+out));
    else a.x[r*D+j]=z.boundary ? out : out+a.x[r*D+j];
}
kernel void ms_glue_oproj_raw_conv_res(LAYER,FP(history,3),FP(taps,4),FP(bias,5),FP(scale,6),
                                      constant uint &sk [[buffer(7)]],@TMP_ARG@GRID) {
    threadgroup bfloat raw_sm[@RT@*32];
    glue_conv<false,@RT@,@WRITE@>(ctl,a,z,history,taps,bias,scale,@TMP@,sk,tid/32,g.x*32+(tid&31),raw_sm);
}
kernel void ms_glue_moe_raw_conv_res(LAYER,FP(history,3),FP(taps,4),FP(bias,5),GRID) {
    threadgroup bfloat raw_sm[@RT@*32];
    glue_conv<true,@RT@,@WRITE@>(ctl,a,z,history,taps,bias,nullptr,nullptr,0,tid/32,g.x*32+(tid&31),raw_sm);
}
"""

_ROUTER = r"""
kernel void ms_glue_mlp_read_norm_router_split_e(LAYER,FP(query,3),BF(gain,4),BF(w,5),GRID) {
    LANES;
    threadgroup GlueReadTemp<128> t;
    threadgroup bfloat4 feat_sm[D/4];
    uint r=g.x, e=g.y*4+warp;
    glue_feature<128,true>(a,z,query,gain,r,0,tid,r<ctl.live,!g.y,t,
                           reinterpret_cast<threadgroup bfloat*>(feat_sm));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(r>=ctl.live || e>=E) return;
    float sum=0;
    for(uint j=lane;j<D/4;j+=32) sum+=dot(float4(feat_sm[j]),load4(w+e*D+j*4));
    float logit=simd_sum(sum);
    if(!lane) a.logits[r*E+e]=logit;
}
kernel void ms_glue_router_split_e(BASE,BF(w,2),GRID) {
    LANES;
    uint r=g.y, e=g.x*4+warp;
    if(r>=ctl.live || e>=E) return;
    float sum=0;
    for(uint j=lane*4;j<D;j+=128) sum+=dot(load4(a.features+r*D+j),load4(w+e*D+j));
    float logit=simd_sum(sum);
    if(!lane) a.logits[r*E+e]=logit;
}

template<uint Tile>
inline void glue_top8(device SpecCtrl &ctl,device Arena &a,device const float *bias,uint tid,
                      threadgroup uint *chosen,threadgroup uint *starts,threadgroup atomic_uint *counts) {
    LANES;
    if(tid<128) atomic_store_explicit(&counts[tid],0u,memory_order_relaxed);
    uint r=warp;
    if(r<ctl.live) {
        float unbiased[4], scores[4], prob=0;
        bool good=true;
        for(uint j=0;j<4;j++) {
            uint e=lane+j*32;
            float x=e<E ? a.logits[r*E+e] : 0.f;
            float correction=e<E ? bias[e] : 0.f;
            good=good && finite_bits(x) && finite_bits(correction);
            unbiased[j]=1.f/(1.f+exp(-x));
            scores[j]=e<E ? unbiased[j]+correction : -INFINITY;
        }
        good=simd_all(good);
        if(!good && !lane) a.bad[r]=1;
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
            float selected=simd_shuffle(unbiased[winner>>5],ushort(winner&31));
            if(lane==k) {
                chosen[r*8+k]=winner;
                prob=good ? selected : NAN;
            }
            if(lane==(winner&31)) scores[winner>>5]=-INFINITY;
        }
        float denom=simd_sum(prob)+1.e-20f;
        if(lane<8) a.probs[r*8+lane]=prob/denom*ROUTE;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    @HISTOGRAM@
}
kernel void ms_glue_router_top8_t@TILE@(LAYER,FP(bias,3),GRID) {
    threadgroup uint chosen[128], starts[128];
    threadgroup atomic_uint counts[128];
    glue_top8<@TILE@>(ctl,a,bias,tid,chosen,starts,counts);
}
kernel void ms_glue_router_gemv_top8_1tg(LAYER,BF(w,3),FP(bias,4),GRID) {
    LANES;
    threadgroup bfloat4 feat_sm[D/4];
    threadgroup uint chosen[128], starts[128];
    threadgroup atomic_uint counts[128];
    for(uint r=0;r<ctl.live;r++) {
        for(uint j=tid;j<D/4;j+=512) feat_sm[j]=bfloat4(load4(a.features+r*D+j*4));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint e=warp;e<E;e+=16) {
            float sum=0;
            for(uint j=lane;j<D/4;j+=32) sum+=dot(float4(feat_sm[j]),load4(w+e*D+j*4));
            float logit=simd_sum(sum);
            if(!lane) a.logits[r*E+e]=logit;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_device);
    glue_top8<@TILE@>(ctl,a,bias,tid,chosen,starts,counts);
}
"""


def glue_fuse_source(c, *, read_threads=1024, r_tile=16, row_batch=4, tile=8,
                     max_rows=16, max_batch=1, two_src_msg=False, include_commit_buf=False,
                     write_raw_vec=False, standalone=True, external_oproj=False, **arena_options):
    """Compile a standalone library or append to matching stock MSL (standalone=False).

    Borrow stock's complete header (including all Metal common fragments), ABI,
    message encoding, convolution arithmetic and route histogram verbatim.
    """
    boundary_pre_policy(c)
    kernel_metadata(c, read_threads=read_threads, r_tile=r_tile, tile=tile, row_batch=row_batch)
    header = ""
    if standalone:
        src = stock.spec_source(c, 4096, 0, _slots(c, 4096, 0), max_batch=max_batch,
                                max_rows=max_rows, two_src_msg=two_src_msg,
                                include_commit_buf=include_commit_buf, **arena_options)
        header = ("#ifndef LAYER\n" + src[:src.index("kernel void ms_embed")]
                  + src[src.index("struct ReadTemp"):src.index("kernel void ms_messages")]
                  + (stock._STAGE if include_commit_buf else stock._NO_STAGE) + "\n#endif\n")
    # The outgoing message must still see the completed pass's x. The following
    # attention TG reads pre directly, and boundary convolution replaces stale x.
    msg = stock._message_source(two_src_msg)
    messages = msg[msg.index("kernel void ms_messages"):msg.index("template<bool MLP>")]
    messages = messages.replace("ms_messages", "ms_glue_messages_pre")
    conv = stock._POST[stock._POST.index("inline float conv_tree"):stock._POST.index("inline ulong kv_index")]
    conv = conv.replace("conv_tree", "glue_conv_tree").replace("device const bfloat *raw",
                                                              "threadgroup const bfloat *raw")
    histogram = stock._ROUTER[stock._ROUTER.index("uint routes=8*ctl.live"):stock._ROUTER.rindex("}")]
    row = _ROW.replace("@NT@", str(min(read_threads, 512)))
    body = _READ + _MIX + row + conv + _CONV + _ROUTER + messages
    for name, value in dict(NT=read_threads, START=c.loop_start, BATCH=row_batch, RT=r_tile,
                            GEMV=str(external_oproj).lower(), TMP="tmp" if external_oproj else "a.partials",
                            TMP_ARG="device const int *tmp [[buffer(8)]]," if external_oproj else "",
                            WRITE=str(write_raw_vec).lower(), TILE=tile, HISTOGRAM=histogram).items():
        body = body.replace(f"@{name}@", str(value))
    return header + "\n#pragma clang fp contract(off)\n" + body
