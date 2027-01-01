"""Resident top-8 routing and affine Q4 expert projections.

Route r = row * 8 + rank always owns its outputs. Compaction changes only
the order in which projections visit those outputs.
"""
from dataclasses import asdict

from .runner_common import IndirectGridRef


def _tile_height(p, rows, prefill):
    if not p.use_nax or p.c.hidden_size % 64 or p.c.moe_intermediate_size % 64:
        return 4
    # Measured M5 Ultra policy: SIMT TM=4 wins sparse low-route decode (B=4);
    # NAX SG=8 Q4WeightTiles peaks at TM=16 for decode B>=16 and TM=32 for prefill.
    if not prefill and rows <= 4:
        return 4
    return 32 if prefill else 16


def allocate_routes(p, rows):
    routes = rows * 8
    blocks = (routes + 255) // 256
    # All plans share slots. Bound descriptors by the smallest tile and
    # padded route indices by one extra largest tile per expert.
    max_tm = _tile_height(p, rows, prefill=True)
    sizes = dict(router_logits=rows*128*4, topk_ids=routes*4, topk_weights=routes*4,
                 expert_hidden=routes*p.c.moe_intermediate_size*2, expert_out=routes*p.c.hidden_size*2,
                 route_hist=blocks*128*4, route_local=routes*4, route_counts=128*4,
                 tile_base=128*4, tile_desc=(routes//4+128)*8, tile_routes=(routes+128*max_tm)*4,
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
    uint4 n=(counts[lane]+(TM-1u))/TM;
    uint total=n.x+n.y+n.z+n.w;
    uint base=simd_prefix_exclusive_sum(total);
    bases[lane]=base+uint4(0,n.x,n.x+n.y,n.x+n.y+n.z);
    if (lane==31) {
        uint tiles=base+total;
        struct IndirectGrid { uint x,y,z; };
        static_assert(sizeof(IndirectGrid)==12);
        auto g=reinterpret_cast<device IndirectGrid *>(grids);
        g[0]=IndirectGrid{tiles ? @F/PANEL : 0u, tiles, uint(tiles!=0)};
        g[1]=IndirectGrid{tiles ? H/PANEL : 0u, tiles, uint(tiles!=0)};
    }
"""
_SCATTER = """
    uint r=tg.x*256+tid;
    if (r>=rows*8 || !active_row(c,r/8)) return;
    uint e=ids[r], offset=hist[tg.x*128+e]+local_rank[r];
    uint t=bases[e]+offset/TM;
    routes[t*TM+offset%TM]=r;
    if (!(offset%TM)) tiles[t]=uint2(e,min(TM,counts[e]-offset));
"""


_COMPACT_1BLK = """
    // Fused single-threadgroup histogram + exclusive prefix + grid emission + scatter
    // for routes <= 512 (B <= 64). Replaces 4 dispatches and 3 device barriers per layer.
    threadgroup atomic_uint masks[8*128];
    threadgroup uint n0[128], tot[128], base_tg[128];
    uint total_routes = rows * 8u;
    uint r0 = tid;
    bool live0 = r0 < total_routes && active_row(c, r0/8);
    uint e0 = live0 ? ids[r0] : 0u;
    for (uint i = tid; i < 1024u; i += 256u)
        atomic_store_explicit(masks+i, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live0) atomic_fetch_or_explicit(masks+sg*128u+e0, 1u<<lane, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rank0 = 0u;
    if (live0) {
        for (uint i = 0u; i <= sg; ++i) {
            uint bits = atomic_load_explicit(masks+i*128u+e0, memory_order_relaxed);
            rank0 += popcount(i == sg ? bits & ((1u<<lane)-1u) : bits);
        }
    }
    if (tid < 128u) {
        uint c0 = 0u;
        for (uint i = 0u; i < 8u; ++i)
            c0 += popcount(atomic_load_explicit(masks+i*128u+tid, memory_order_relaxed));
        n0[tid] = c0;
        tot[tid] = c0;
    }
    uint r1 = tid + 256u;
    bool live1 = total_routes > 256u && r1 < total_routes && active_row(c, r1/8);
    uint e1 = live1 ? ids[r1] : 0u;
    uint rank1 = 0u;
    if (total_routes > 256u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 1024u; i += 256u)
            atomic_store_explicit(masks+i, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live1) atomic_fetch_or_explicit(masks+sg*128u+e1, 1u<<lane, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live1) {
            for (uint i = 0u; i <= sg; ++i) {
                uint bits = atomic_load_explicit(masks+i*128u+e1, memory_order_relaxed);
                rank1 += popcount(i == sg ? bits & ((1u<<lane)-1u) : bits);
            }
        }
        if (tid < 128u) {
            uint c1 = 0u;
            for (uint i = 0u; i < 8u; ++i)
                c1 += popcount(atomic_load_explicit(masks+i*128u+tid, memory_order_relaxed));
            tot[tid] = n0[tid] + c1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) counts[tid] = tot[tid];
    if (sg == 0u) {
        uint4 v = uint4(tot[lane*4u], tot[lane*4u+1u], tot[lane*4u+2u], tot[lane*4u+3u]);
        uint4 n = (v + (TM-1u)) / TM;
        uint total = n.x + n.y + n.z + n.w;
        uint base = simd_prefix_exclusive_sum(total);
        uint4 b4 = base + uint4(0u, n.x, n.x+n.y, n.x+n.y+n.z);
        base_tg[lane*4u] = b4.x;
        base_tg[lane*4u+1u] = b4.y;
        base_tg[lane*4u+2u] = b4.z;
        base_tg[lane*4u+3u] = b4.w;
        reinterpret_cast<device uint4 *>(bases)[lane] = b4;
        if (lane == 31u) {
            uint nt = base + total;
            struct IndirectGrid { uint x, y, z; };
            static_assert(sizeof(IndirectGrid) == 12);
            auto g = reinterpret_cast<device IndirectGrid *>(grids);
            g[0] = IndirectGrid{nt ? @F/PANEL : 0u, nt, uint(nt != 0u)};
            g[1] = IndirectGrid{nt ? H/PANEL : 0u, nt, uint(nt != 0u)};
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live0) {
        uint offset = rank0;
        uint t = base_tg[e0] + offset/TM;
        routes[t*TM + offset%TM] = r0;
        if (!(offset%TM)) tiles[t] = uint2(e0, min(TM, tot[e0]-offset));
    }
    if (live1) {
        uint offset = n0[e1] + rank1;
        uint t = base_tg[e1] + offset/TM;
        routes[t*TM + offset%TM] = r1;
        if (!(offset%TM)) tiles[t] = uint2(e1, min(TM, tot[e1]-offset));
    }
"""


def _compact(p, tm):
    suffix = "" if tm == 4 else f"_tm{tm}"
    tile = f"    constexpr uint TM={tm};\n"
    panel = f"    constexpr uint PANEL={4 if tm == 4 else 64};\n"
    if p.rows * 8 <= 512:
        return p.emit("hf_moe_compact_1blk"+suffix, (1, 1, 1), 256,
                      [("ids", "uint", "topk_ids"), ("counts", "*uint", "route_counts"),
                       ("bases", "*uint", "tile_base"), ("grids", "*uint", "indirect_grids"),
                       ("routes", "*uint", "tile_routes"), ("tiles", "*uint2", "tile_desc")],
                      tile + panel + _COMPACT_1BLK.replace("@F", str(p.c.moe_intermediate_size)+"u"), None)
    blocks = (p.rows*8+255)//256
    p.emit("hf_moe_histogram", (blocks, 1, 1), 256,
           [("ids", "uint", "topk_ids"), ("local_rank", "*uint", "route_local"),
            ("hist", "*uint", "route_hist")], _HIST, None)
    p.emit("hf_moe_prefix", (128, 1, 1), 32,
           [("hist", "*uint", "route_hist"), ("counts", "*uint", "route_counts")], _SCAN, None)
    producer = p.emit("hf_moe_grids"+suffix, (1, 1, 1), 32,
                      [("counts", "uint4", "route_counts"), ("bases", "*uint4", "tile_base"),
                       ("grids", "*uint", "indirect_grids")],
                      tile + panel + _GRIDS.replace("@F", str(p.c.moe_intermediate_size)+"u"), None)
    p.emit("hf_moe_scatter"+suffix, (blocks, 1, 1), 256,
           [("ids", "uint", "topk_ids"), ("local_rank", "uint", "route_local"),
            ("hist", "uint", "route_hist"), ("counts", "uint", "route_counts"),
            ("bases", "uint", "tile_base"), ("routes", "*uint", "tile_routes"),
            ("tiles", "*uint2", "tile_desc")], tile + _SCATTER, None)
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
        float u=bf16_to_f32(f32_to_bf16(@UP_VALUE));
        v=(g/(1.f+precise::exp(-g)))*u;
"""


_PRIME = """
    auto @Pnext_packet = @Pwords[group*PACKETS+tid%PACKETS];
    ushort @Pscale = @Pscales[group], @Pbias = @Pbiases[group];
"""
_STAGE = """
        {
            auto packet = @Pnext_packet;
            float4 s = float4(bf16_to_f32(@Pscale));
            float4 b = float4(bf16_to_f32(@Pbias));
            if (k0+64 < K) {
                @Pnext_packet = @Pwords[(group+1)*PACKETS+tid%PACKETS];
                @Pscale = @Pscales[group+1];
                @Pbias = @Pbiases[group+1];
            }
            auto w4 = reinterpret_cast<threadgroup bfloat4 *>(ws + @OFFSET);
@UNPACK
        }
"""

_GROUPED_NAX = """
    constexpr uint PACKETS = SG/2, WORDS = 8/PACKETS;
    static_assert(sizeof(*words) == WORDS*sizeof(uint));
    static_assert(K%64 == 0 && N%64 == 0);
    struct Tiles {
        alignas(16) bfloat xs[TM*64];
        @WEIGHTS
    };
    threadgroup Tiles t;
    static_assert(sizeof(t) <= 24576);
    threadgroup bfloat *xs = t.xs, *ws = @WS;
    auto x4 = reinterpret_cast<threadgroup bfloat4 *>(xs);
    uint2 tile = tiles[tg.y];
    uint expert = tile.x, live = tile.y, col0 = tg.x*64;
    auto route = routes + tg.y*TM;
    ulong group = (ulong(expert)*N+col0+tid/PACKETS)*(K/64);
    @PRIME
    constexpr auto desc = matmul2d_descriptor(TM, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto lx = tensor(xs, dextents<int,2>{64,int(TM)}, array<int,2>{1,64});
    auto rw = tensor(ws, dextents<int,2>{64,64}, array<int,2>{1,64});
    auto acc = op.template get_destination_cooperative_tensor<decltype(lx),decltype(rw),float>();
    @UP_DECL
    #pragma unroll
    for (int j=0; j<acc.get_capacity(); ++j) if (acc.is_valid_element(j)) {
        acc[j] = 0.f;
        @UP_ZERO
    }
    for (uint k0=0; k0<K; k0+=64, ++group) {
        // Both projections consume the same gathered rows. Retire all
        // reads before reusing either the activation or weight storage.
        if (k0) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i=tid; i<TM*16; i+=SG*32) {
            uint r=i/16;
            bfloat4 v=bfloat4(0);
            if (r<live) {
                uint id=route[r];
                if (id/8<rows && active_row(c,id/8))
                    v=as_type<bfloat4>(x[(@SRC)*(K/4)+k0/4+i%16]);
            }
            x4[i]=v;
        }
        @STAGE
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(lx, rw, acc);
        @UP_RUN
    }
    #pragma unroll
    for (int j=0; j<acc.get_capacity(); ++j) if (acc.is_valid_element(j)) {
        auto idx=acc.get_multidimensional_index(j);
        uint col=col0+idx[0], r=idx[1];
        if (r<live && col<N) {
            uint id=route[r];
            if (id/8<rows && active_row(c,id/8)) {
                float v=acc[j];
                @ACT
                y[id*N+col]=f32_to_bf16(v);
            }
        }
    }
"""


def _grouped_nax(p, gate, k=None):
    # Gate and up occupy separate halves of Q4WeightTiles in each K step.
    # Down only needs one half. SG=8 halves accumulator regs and raises MLP.
    planes = ("", "up_") if gate else ("",)
    prime = "".join(_PRIME.replace("@P", prefix) for prefix in planes)
    stage = "".join(_STAGE.replace("@P", prefix).replace("@OFFSET", str(i*4096))
                    for i, prefix in enumerate(planes))
    return (_GROUPED_NAX.replace("@WEIGHTS", "Q4WeightTiles w;" if gate else "alignas(16) bfloat ws[4096];")
            .replace("@WS", "t.w.ws" if gate else "t.ws")
            .replace("@PRIME", prime).replace("@STAGE", stage).replace("@UNPACK", p.nax_unpack)
            .replace("@SRC", "id/8" if gate else "id")
            .replace("@UP_DECL", """
    auto uw = tensor(ws+4096, dextents<int,2>{64,64}, array<int,2>{1,64});
    decltype(acc) up;""" if gate else "")
            .replace("@UP_ZERO", "up[j] = 0.f;" if gate else "")
            .replace("@UP_RUN", "op.run(lx, uw, up);" if gate else "")
            .replace("@ACT", _ACT.replace("@UP_VALUE", "up[j]") if gate else ""))


_ROUTER_F32 = """
    uint col=tg.x*4+sg;
    ulong base=ulong(col)*K;
    float acc=0.f;
    for (uint i=lane; i<K/4; i+=32) {
        uint a=row*(K/4)+i;
        float4 xv=unpack4(x[a]);
        float4 wv=float4(words[base+4*i], words[base+4*i+1], words[base+4*i+2], words[base+4*i+3]);
        acc+=dot(xv,wv);
    }
    float v=simd_sum(acc);
    if (!lane) y[row*N+col]=v;
"""
_ROUTER_BF16_F32 = """
    uint col=tg.x*4+sg;
    ulong base=ulong(col)*(K/4);
    float acc=0.f;
    for (uint i=lane; i<K/4; i+=32) {
        uint a=row*(K/4)+i;
        acc+=dot(unpack4(x[a]),unpack4(words[base+i]));
    }
    float v=simd_sum(acc);
    if (!lane) y[row*N+col]=v;
"""


def _projection(p, mlp, kind, producer=None, tm=1):
    router, gate = kind == "router", kind == "gate_up"
    grouped = producer is not None
    h, f = p.c.hidden_size, p.c.moe_intermediate_size
    k, n = (h, 128) if router else (h, f) if gate else (f, h)
    if router:
        if p.c.router_dtype not in ("F32", "BF16"):
            raise ValueError(
                f"Q4/quantized MoE router forbidden on Metal 4: router_dtype={p.c.router_dtype!r}"
            )
        is_f32 = p.c.router_dtype == "F32"
        args = [("x", "ushort4", "normalized")]
        if is_f32:
            args += [("words", "float", mlp+"gate.weight")]
        else:
            args += p.matrix(mlp+"gate", False)
        # Keep parallel grid=(n//4, rows, 1) router dispatch: live M5 Ultra proved
        # fusing into grid=(1, rows, 1) serialized 50.3 MiB F32 router reads (+4.0 ms).
        args += [("y", "*float", "router_logits")]
        body = f"    constexpr uint K={k}, N={n};\n"
        if not is_f32 and p.prefill and p.use_nax and h % 64 == 0:
            name = "hf_moe_router_nax"
            if name not in p.kernels:
                body = p.nax_projection(kind, k, n, False, rows=64)
            p.emit(name, (n//64, (p.rows+63)//64, 1), 128, args, body, "tg.y*64", tiled=True)
            return False
        name = "hf_moe_router_f32" if is_f32 else "hf_moe_router_bf16"
        p.emit(name, (n//4, p.rows, 1), 128, args,
               body + (_ROUTER_F32 if is_f32 else _ROUTER_BF16_F32), "tg.y")
        return False
    nax = grouped and tm > 4
    sg = 8 if nax and grouped else 4
    packet = ("uint2" if sg == 8 else "uint4") if nax else "uint"
    key = mlp+"switch_mlp."
    args = [("x", "ushort4", "normalized" if gate else "expert_hidden")]
    args += p.matrix(key+("gate_proj" if gate else "down_proj"), True, packet)
    if gate:
        args += [("up_"+var, dtype, loc) for var, dtype, loc in p.matrix(key+"up_proj", True, packet)]
    args += [("y", "*ushort", "expert_hidden" if gate else "expert_out")]
    body = f"    constexpr uint K={k}, N={n}, TM={tm};\n"
    indirect = None
    if grouped:
        args += [("tiles", "uint2", "tile_desc"), ("routes", "uint", "tile_routes")]
        height, row, variant = p.rows*8//tm+128, None, f"grouped_tm{tm}"
        indirect = asdict(IndirectGridRef(p.ids["indirect_grids"], 0 if gate else 12, producer))
        if nax:
            name = f"hf_moe_{kind}_{variant}_nax"
            if name not in p.kernels:
                body += f"    constexpr uint SG={sg};\n" + _grouped_nax(p, gate, k)
            p.emit(name, (n//64, height, 1), sg*32, args, body, row, indirect=indirect)
            return
        body += """
    uint2 desc=tiles[tg.y];
    uint expert=desc.x, live=desc.y, route[TM];
    #pragma unroll
    for (uint j=0; j<TM; ++j) route[j]=routes[tg.y*TM+min(j,live-1)];
"""
    else:
        args += [("ids", "uint", "topk_ids")]
        body += "    uint expert=ids[tg.y], live=1, route[1]={tg.y};"
        height, row, variant = p.rows*8, "tg.y/8", "gather_q4"
    body += (_DOT.replace("@SRC", "route[j]/8" if gate else "route[j]")
             .replace("@UP_ACC", "float up[TM]={};" if gate else "")
             .replace("@UP_LOAD", _UP if gate else "")
             .replace("@UP_DOT", "up[j]+=dot(x0,ulo)+dot(x1,uhi);" if gate else "")
             .replace("@ACT", _ACT.replace("@UP_VALUE", "simd_sum(up[j])") if gate else "")
             .replace("@STORE", "f32_to_bf16(v)"))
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
    fused_top8 = _projection(p, mlp, "router")
    if not fused_top8:
        p.emit("hf_moe_top8", (1, p.rows, 1), 32,
               [("logits", "float4", "router_logits"), ("ids", "*uint", "topk_ids"),
                ("weights", "*float", "topk_weights")], _TOPK)
    tm = _tile_height(p, p.rows, p.prefill) if dispatch == "grouped_indirect" else 1
    producer = _compact(p, tm) if tm > 1 else None
    _projection(p, mlp, "gate_up", producer, tm)
    _projection(p, mlp, "down", producer, tm)
    p.emit("hf_moe_combine", (1, p.rows, 1), 256,
           [("experts", "ushort4", "expert_out"), ("weights", "float", "topk_weights"),
            ("hidden", "*ushort4", "hidden")], _COMBINE)
