"""Resident top-8 routing and affine Q4 expert projections.

Route r = row * 8 + rank always owns its outputs. Compaction changes only
the order in which projections visit those outputs.
"""
from dataclasses import asdict

from .runner_common import IndirectGridRef


def allocate_routes(p, rows):
    routes = rows * 8
    blocks = (routes + 255) // 256
    sizes = dict(router_logits=rows*128*4, topk_ids=routes*4, topk_weights=routes*4,
                 expert_hidden=routes*p.c.moe_intermediate_size*2, expert_out=routes*p.c.hidden_size*2,
                 route_hist=blocks*128*4, route_local=routes*4, route_counts=128*4,
                 tile_base=128*4, tile_desc=(routes//4+128)*8, tile_routes=(routes+512)*4,
                 indirect_grids=24)
    for name, size in sizes.items():
        p.slot(name, 2, (size+127) & ~127)


_TOPK = """
    // Four experts per lane. All lanes observe the same eight winners.
    float4 v = logits[row*32+lane];
    bool bad = simd_any(!all(isfinite(v)));
    if (bad) v = float4(0);
    float peak = simd_max(max(max(v.x,v.y),max(v.z,v.w)));
    float4 prob = precise::exp(v-peak);
    prob /= simd_sum(dot(prob,float4(1)));
    float selected[8], mass=0;
    for (uint rank=0; rank<8; ++rank) {
        float best = simd_max(max(max(prob.x,prob.y),max(prob.z,prob.w)));
        uint j = prob.x==best ? 0u : prob.y==best ? 1u : prob.z==best ? 2u : 3u;
        uint winner = simd_min(prob[j]==best ? lane*4+j : 128u);
        if (lane==winner/4) prob[j]=-1.f;
        if (!lane) ids[row*8+rank]=winner;
        selected[rank]=best;
        mass+=best;
    }
    if (lane<8) weights[row*8+lane]=bad ? NAN : selected[lane]/mass;
"""

_HIST = """
    // Eight 32-bit masks per expert provide a stable local rank without
    // serially scanning 128 experts for every route.
    threadgroup atomic_uint masks[8*128];
    for (uint i=tid; i<1024; i+=256)
        atomic_store_explicit(masks+i,0u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r=tg.x*256+tid;
    bool live=r<rows*8 && active_row(c,r/8);
    uint e=live ? ids[r] : 0u;
    if (live) atomic_fetch_or_explicit(masks+sg*128+e,1u<<lane,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live) {
        uint rank=0;
        for (uint i=0; i<=sg; ++i) {
            uint bits=atomic_load_explicit(masks+i*128+e,memory_order_relaxed);
            rank+=popcount(i==sg ? bits & ((1u<<lane)-1u) : bits);
        }
        local_rank[r]=rank;
    }
    if (tid<128) {
        uint n=0;
        for (uint i=0; i<8; ++i)
            n+=popcount(atomic_load_explicit(masks+i*128+tid,memory_order_relaxed));
        hist[tg.x*128+tid]=n;
    }
"""
_SCAN = """
    // At most 1024 rows * 8 ranks / 256 = 32 blocks.
    uint i=lane*128+tg.x;
    uint n=lane*256<rows*8 ? hist[i] : 0;
    uint start=simd_prefix_exclusive_sum(n);
    if (lane*256<rows*8) hist[i]=start;
    if (lane==31) counts[tg.x]=start+n;
"""
_GRIDS = """
    uint4 n=(counts[lane]+3u)/4u;
    uint total=n.x+n.y+n.z+n.w;
    uint base=simd_prefix_exclusive_sum(total);
    bases[lane]=base+uint4(0,n.x,n.x+n.y,n.x+n.y+n.z);
    if (lane==31) {
        uint tiles=base+total;
        struct IndirectGrid { uint x,y,z; };
        static_assert(sizeof(IndirectGrid)==12);
        auto g=reinterpret_cast<device IndirectGrid *>(grids);
        g[0]=IndirectGrid{tiles ? @F/4u : 0u, tiles, uint(tiles!=0)};
        g[1]=IndirectGrid{tiles ? H/4u : 0u, tiles, uint(tiles!=0)};
    }
"""
_SCATTER = """
    uint r=tg.x*256+tid;
    if (r>=rows*8 || !active_row(c,r/8)) return;
    uint e=ids[r], offset=hist[tg.x*128+e]+local_rank[r];
    uint t=bases[e]+offset/4;
    routes[t*4+offset%4]=r;
    if (!(offset%4)) tiles[t]=uint2(e,min(4u,counts[e]-offset));
"""


def _compact(p):
    blocks = (p.rows*8+255)//256
    p.emit("hf_moe_histogram", (blocks, 1, 1), 256,
           [("ids", "uint", "topk_ids"), ("local_rank", "*uint", "route_local"),
            ("hist", "*uint", "route_hist")], _HIST, None)
    p.emit("hf_moe_prefix", (128, 1, 1), 32,
           [("hist", "*uint", "route_hist"), ("counts", "*uint", "route_counts")], _SCAN, None)
    producer = p.emit("hf_moe_grids", (1, 1, 1), 32,
                      [("counts", "uint4", "route_counts"), ("bases", "*uint4", "tile_base"),
                       ("grids", "*uint", "indirect_grids")],
                      _GRIDS.replace("@F", str(p.c.moe_intermediate_size)+"u"), None)
    p.emit("hf_moe_scatter", (blocks, 1, 1), 256,
           [("ids", "uint", "topk_ids"), ("local_rank", "uint", "route_local"),
            ("hist", "uint", "route_hist"), ("counts", "uint", "route_counts"),
            ("bases", "uint", "tile_base"), ("routes", "*uint", "tile_routes"),
            ("tiles", "*uint2", "tile_desc")], _SCATTER, None)
    return producer


_DOT = """
    uint col=tg.x*4+sg;
    ulong base=(ulong(expert)*N+col)*(K/8);
    float acc[TM]={};
    @UP_ACC
    for (uint i=lane; i<K/8; i+=32) {
        ulong index=base+i;
        uint q=words[index];
        float scale=bf16_to_f32(scales[index/8]), bias=bf16_to_f32(biases[index/8]);
        float4 lo=fma(nibbles(q),float4(scale),float4(bias));
        float4 hi=fma(nibbles(q>>16),float4(scale),float4(bias));
        @UP_LOAD
        #pragma unroll
        for (uint j=0; j<TM; ++j) {
            uint a=(@SRC)*(K/4)+2*i;
            float4 x0=unpack4(x[a]), x1=unpack4(x[a+1]);
            acc[j]+=dot(x0,lo)+dot(x1,hi);
            @UP_DOT
        }
    }
    #pragma unroll
    for (uint j=0; j<TM; ++j) {
        float v=simd_sum(acc[j]);
        @ACT
        if (!lane && j<live) y[route[j]*N+col]=@STORE;
    }
"""
_UP = """
        uint u=up_words[index];
        float us=bf16_to_f32(up_scales[index/8]), ub=bf16_to_f32(up_biases[index/8]);
        float4 ulo=fma(nibbles(u),float4(us),float4(ub));
        float4 uhi=fma(nibbles(u>>16),float4(us),float4(ub));
"""
_ACT = """
        float g=bf16_to_f32(f32_to_bf16(v));
        float u=bf16_to_f32(f32_to_bf16(simd_sum(up[j])));
        v=(g/(1.f+precise::exp(-g)))*u;
"""


def _projection(p, mlp, kind, producer=None):
    router, gate = kind == "router", kind == "gate_up"
    grouped = producer is not None
    h, f = p.c.hidden_size, p.c.moe_intermediate_size
    k, n = (h, 128) if router else (h, f) if gate else (f, h)
    key = mlp+"switch_mlp."
    args = [("x", "ushort4", "normalized" if gate or router else "expert_hidden")]
    args += p.matrix(mlp+"gate" if router else key+("gate_proj" if gate else "down_proj"), True, "uint")
    if gate:
        args += [("up_"+var, dtype, loc) for var, dtype, loc in p.matrix(key+"up_proj", True, "uint")]
    args += [("y", "*float" if router else "*ushort",
              "router_logits" if router else "expert_hidden" if gate else "expert_out")]
    body = f"    constexpr uint K={k}, N={n}, TM={4 if grouped else 1};\n"
    indirect = None
    if router:
        body += "    uint expert=0, live=1, route[1]={row};"
        height, row, variant = p.rows, "tg.y", "q4"
    elif grouped:
        args += [("tiles", "uint2", "tile_desc"), ("routes", "uint", "tile_routes")]
        body += """
    uint2 desc=tiles[tg.y];
    uint expert=desc.x, live=desc.y, route[4];
    #pragma unroll
    for (uint j=0; j<4; ++j) route[j]=routes[tg.y*4+min(j,live-1)];
"""
        height, row, variant = p.rows*2+128, None, "grouped_tm4"
        indirect = asdict(IndirectGridRef(p.ids["indirect_grids"], 0 if gate else 12, producer))
    else:
        args += [("ids", "uint", "topk_ids")]
        body += "    uint expert=ids[tg.y], live=1, route[1]={tg.y};"
        height, row, variant = p.rows*8, "tg.y/8", "gather_q4"
    body += (_DOT.replace("@SRC", "route[j]/8" if gate else "route[j]")
             .replace("@UP_ACC", "float up[TM]={};" if gate else "")
             .replace("@UP_LOAD", _UP if gate else "")
             .replace("@UP_DOT", "up[j]+=dot(x0,ulo)+dot(x1,uhi);" if gate else "")
             .replace("@ACT", _ACT if gate else "")
             .replace("@STORE", "v" if router else "f32_to_bf16(v)"))
    p.emit(f"hf_moe_{kind}_{variant}", (n//4, height, 1), 128, args, body, row, indirect=indirect)


_COMBINE = """
    for (uint i=tid; i<H/4; i+=256) {
        float4 sum=float4(0);
        #pragma unroll
        for (uint rank=0; rank<8; ++rank) {
            uint r=row*8+rank;
            sum+=unpack4(experts[r*(H/4)+i])*weights[r];
        }
        uint dst=row*(H/4)+i;
        hidden[dst]=pack4_bf16(unpack4(hidden[dst])+unpack4(pack4_bf16(sum)));
    }
"""


def emit_moe(p, mlp, dispatch):
    _projection(p, mlp, "router")
    p.emit("hf_moe_top8", (1, p.rows, 1), 32,
           [("logits", "float4", "router_logits"), ("ids", "*uint", "topk_ids"),
            ("weights", "*float", "topk_weights")], _TOPK)
    producer = _compact(p) if dispatch == "grouped_indirect" else None
    _projection(p, mlp, "gate_up", producer)
    _projection(p, mlp, "down", producer)
    p.emit("hf_moe_combine", (1, p.rows, 1), 256,
           [("experts", "ushort4", "expert_out"), ("weights", "float", "topk_weights"),
            ("hidden", "*ushort4", "hidden")], _COMBINE)
