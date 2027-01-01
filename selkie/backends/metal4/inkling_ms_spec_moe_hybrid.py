"""Hybrid small/large MoE bucketing and batched prefix-copy helpers for Metal 4.1.

This module exposes the frozen seam consumed by speculative Metal tapes:
- ``moe_hybrid_arena_fields(c, routes, moe_mode)``
- ``moe_hybrid_policy(rows_cap, shared, moe_mode, nv, nax_mxfp8)``
- ``b1_nvfp4_msl()``
- ``moe_s1_hybrid_source(c, moe_mode)``
- ``prefix_copy_msl(max_batch, suffix_kv)``

At caps 16 and 32, NVFP4 uses scalar t8 for shared and private tapes. In the
live M5U separating control (af9f49c8), scalar beat ``map162`` by +1.04..+2.57 ms
and ``bf16_nax`` by +0.67..+2.45 ms across 8/8 slices.

Hybrid invariants at caps 64 and 128:
- ``bf16_nax`` is locked to ``tile=16`` (``tile=32`` regresses
  +5.8%..+18.4% due to dual FP32 cooperative-accumulator register pressure).
- ``map162`` on ``shared=True, rows_cap=128`` pairs ``tile=32`` with the dedicated
  dual-tile large-bucket kernel ``ms_s1_map_bkt_m32_{gate,down}`` (``Dual=true``,
  6,144 B TG) so routes ``m=16..31`` are never dropped.
- Both mapped buckets use the same INT8 inputs, INT32 sums and per-row beta.
  Both small-run kernels unroll eight rows, so ``1 <= L_CUT <= 8``.
- ``ms_classify_runs_l{4,6,8}`` uses a grid-stride loop and ``static_assert(MRUNS<=256u)``.
- ``bf16_nax`` emitted MSL never mentions ``map162`` (symbol hygiene invariant).
"""
from __future__ import annotations

from functools import cache
from operator import index
import struct

from .inkling_ms_kernels import prefix_copy_msl

MRUNS = 240
SPEC_BUCKETS = (16, 32, 64, 128)
MOE_MODES = ("scalar", "bf16_nax", "map162")
HYBRID_L_CUT_CHOICES = (4, 6, 8)
HYBRID_L_CUT_MAX = 8

SPEC_WIPE_STRUCT = struct.Struct("<11I84x")
SPEC_WIPE_BYTES = SPEC_WIPE_STRUCT.size


def validate_l_cut(l_cut: int) -> int:
    """Validate that a hybrid small-bucket cutoff fits scalar nvfp4's 8-row unroll."""
    if type(l_cut) is not int or l_cut not in HYBRID_L_CUT_CHOICES:
        raise ValueError(f"l_cut must be one of {HYBRID_L_CUT_CHOICES}")
    if not 1 <= l_cut <= HYBRID_L_CUT_MAX:
        raise ValueError(f"l_cut must satisfy 1 <= l_cut <= {HYBRID_L_CUT_MAX}")
    return l_cut


def validate_prefix_copy_dst_mask(dst_mask: int, op_code: int, dst_slot: int,
                                  *, max_batch: int = 32) -> int:
    """Validate word-10 batched dst_mask for SpecWipeCtrl / ms_prefix_copy(op_code=2)."""
    if type(max_batch) is not int or not 1 <= max_batch <= 32:
        raise ValueError("max_batch must be an integer in 1..32")
    if type(dst_mask) is not int or not 0 <= dst_mask < (1 << max_batch):
        raise ValueError("dst_mask out of range for max_batch")
    if dst_mask and (op_code != 2 or dst_slot != 0):
        raise ValueError("dst_mask may only be set when op_code == 2 and dst_slot == 0")
    return dst_mask


def slots_to_dst_mask(slots, *, max_batch: int = 32) -> int:
    """Convert distinct physical stream slot indices into a validated dst_mask."""
    if type(max_batch) is not int or not 1 <= max_batch <= 32:
        raise ValueError("max_batch must be an integer in 1..32")
    mask = 0
    count = 0
    for raw in slots:
        if isinstance(raw, bool):
            raise ValueError("slot index must be an integer, not bool")
        s = index(raw)
        if not 0 <= s < max_batch:
            raise ValueError(f"slot index {s} out of range 0..{max_batch - 1}")
        bit = 1 << s
        if mask & bit:
            raise ValueError(f"duplicate slot index {s}")
        mask |= bit
        count += 1
    if count == 0:
        raise ValueError("expected at least one destination slot")
    return mask


def moe_hybrid_arena_fields(c, routes: int, moe_mode: str) -> tuple[tuple[str, str, int], ...]:
    """Return accelerated MoE Arena fields for scalar, bf16_nax, or map162.

    For both ``bf16_nax`` and ``map162``, includes ``gu`` plus the hybrid bucket
    metadata ``ns, nl, small, large, is_nax``. Quantized activation buffers
    (``moe_q``, ``moe_sx``) remain exclusive to ``map162``.
    """
    if moe_mode not in MOE_MODES:
        raise ValueError(f"unsupported moe_mode: {moe_mode!r}")
    if type(routes) is not int or routes <= 0:
        raise ValueError("routes must be a positive integer")
    if moe_mode == "scalar":
        return ()
    fields = (
        ("bfloat", "gu", routes * 2 * c.expert_dim),
        ("uint", "ns", 1),
        ("uint", "nl", 1),
        ("uint", "small", MRUNS),
        ("uint", "large", MRUNS),
        ("uint", "is_nax", routes),
    )
    if moe_mode == "map162":
        fields += (
            ("char", "moe_q", routes * max(c.d_model, c.expert_dim)),
            ("float", "moe_sx", routes),
        )
    return fields


def moe_hybrid_policy(rows_cap: int, shared: bool, moe_mode: str, nv: bool,
                      nax_mxfp8: bool) -> tuple[int, bool, int, str]:
    """Return ``(tile, hybrid, l_cut, variant)`` for one MoE visit.

    MXFP8 uses non-hybrid tile 16 with ``nax_mxfp8`` and t8 otherwise.
    NVFP4 uses t8 in scalar mode and for all shared and private caps of 16
    or 32. In the live M5U separating control (af9f49c8), scalar beat
    ``map162`` by +1.04..+2.57 ms and ``bf16_nax`` by +0.67..+2.45 ms in 8/8 slices.

    At caps 64 and 128, ``bf16_nax`` uses hybrid tile 16 with cutoff 4.
    ``map162`` matches it at 64 and uses cutoff 6 at 128, with tile 16
    for private tapes and dual tile 32 (``bkt_m32``) for shared tapes.
    """
    if rows_cap not in SPEC_BUCKETS:
        raise ValueError(f"unsupported speculative rows_cap: {rows_cap!r}")
    if moe_mode not in MOE_MODES:
        raise ValueError(f"unsupported moe_mode: {moe_mode!r}")
    if not nv:
        tile = 16 if nax_mxfp8 else 8
        return (tile, False, 0, "k128" if nax_mxfp8 else "t8")
    if moe_mode == "scalar" or rows_cap in (16, 32):
        return (8, False, 0, "t8")
    if moe_mode == "bf16_nax" or rows_cap == 64:
        tile, l_cut, variant = 16, 4, "bkt"
    elif shared:
        tile, l_cut, variant = 32, 6, "bkt_m32"
    else:
        tile, l_cut, variant = 16, 6, "bkt"
    validate_l_cut(l_cut)
    validate_moe_hybrid_launch(moe_mode, tile, hybrid=True, l_cut=l_cut, variant=variant)
    return (tile, True, l_cut, variant)


def validate_moe_hybrid_launch(moe_mode: str, tile: int, *, hybrid: bool, l_cut: int,
                               variant: str) -> None:
    """Check the scalar fallback or the router tile, kernel variant and cutoff."""
    if moe_mode not in MOE_MODES:
        raise ValueError(f"unsupported moe_mode: {moe_mode!r}")
    if (tile, hybrid, l_cut, variant) == (8, False, 0, "t8"):
        return
    if moe_mode == "bf16_nax":
        if tile != 16:
            raise ValueError(f"bf16_nax must lock tile=16, got tile={tile}")
        expected_variant = "bkt" if hybrid else ""
        if variant != expected_variant:
            raise ValueError(f"bf16_nax variant {variant!r} disagrees with hybrid={hybrid}")
    elif moe_mode == "map162":
        variant_tiles = {"m16": 16, "m32": 32, "bkt": 16, "bkt_m32": 32}
        if variant not in variant_tiles:
            raise ValueError(f"unsupported map162 variant: {variant!r}")
        if variant_tiles[variant] != tile:
            raise ValueError(
                f"router tile {tile} disagrees with kernel variant {variant!r} "
                f"(expects tile={variant_tiles[variant]})"
            )
        if hybrid != variant.startswith("bkt"):
            raise ValueError(f"hybrid={hybrid} disagrees with map162 variant {variant!r}")
    if hybrid:
        validate_l_cut(l_cut)
    elif l_cut != 0:
        raise ValueError(f"non-hybrid launch must set l_cut=0, got {l_cut}")


def moe_hybrid_kernel_name(moe_mode: str, variant: str, part: str) -> str:
    """Return the unprefixed launch name (without 'ms_') for an S1 MoE kernel."""
    if part not in ("gate", "down"):
        raise ValueError(f"unsupported stage part: {part!r}")
    if moe_mode == "bf16_nax":
        if variant == "bkt":
            return f"s1_bf16_bkt_{part}"
        if variant == "":
            return f"s1_bf16_{part}"
        raise ValueError(f"unsupported bf16_nax variant: {variant!r}")
    if moe_mode == "map162":
        if variant in ("m16", "m32", "bkt", "bkt_m32"):
            return f"s1_map_{variant}_{part}"
        raise ValueError(f"unsupported map162 variant: {variant!r}")
    raise ValueError(f"S1 kernel name requested for non-S1 moe_mode: {moe_mode!r}")


def b1_nvfp4_msl() -> str:
    """Append small-run Mini kernels after the EXPERT and glue definitions.

    Top-8 selects distinct experts per token, so the logical row cap also
    bounds each run. The wide m1 variants use 128 threads for gate/down
    and 512 for fused down. Only m1_tgx caches a BF16 activation row.
    """
    kernels = [_B1_NVFP4]
    for part, gate, k, threads in (("gate", "true", "D", 64), ("down", "false", "F", 128)):
        for rows in (1, 2, 4):
            kernels.append(f"""
kernel void w32_nvfp4_{part}_m{rows}_dev(EXPERT) {{
    b1_device<{gate},{rows}>(a,z,w,scales,outer,g,tid);
}}
""")
        kernels.append(f"""
kernel void w32_nvfp4_{part}_m1_tgx(EXPERT) {{
    if(g.y>=a.n_runs[0]) return;
    alignas(16) threadgroup bfloat cache[{k}];
    auto x=b1_input<{gate}>(a,a.run_start[g.y]);
    auto src=reinterpret_cast<device const packed_ushort4*>(x);
    auto dst=reinterpret_cast<threadgroup bfloat4*>(cache);
    for(uint j=tid;j<{k}/4;j+={threads}) dst[j]=as_type<bfloat4>(ushort4(src[j]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc=0.f;
    b1_project<{gate},1,false,true>(a,z,w,scales,outer,g,tid,cache,1,&acc,nullptr);
}}
""")
    for width in (16, 32):
        kernels.append(f"""
kernel void w32_nvfp4_gate_m1_w{width}(EXPERT) {{
    if(g.y>=a.n_runs[0]) return;
    constexpr uint Cols=64/{width};
    threadgroup float up[4];
    uint c=(tid%64)/{width}, col=g.x*Cols+c;
    float v=b1_wide<true,{width}>(a,z,w,scales,outer,g.y,col+(tid>=64 ? F : 0),tid);
    if(tid>=64 && tid%{width}==0) up[c]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<64 && tid%{width}==0) a.hidden[a.run_start[g.y]*F+col]=activate(v,up[c],true);
}}
kernel void w32_nvfp4_down_m1_w{width}(EXPERT) {{
    if(g.y>=a.n_runs[0]) return;
    uint col=g.x*(128/{width})+tid/{width};
    float v=b1_wide<false,{width}>(a,z,w,scales,outer,g.y,col,tid);
    if(tid%{width}==0) a.projected[a.run_start[g.y]*D+col]=bfloat(v);
}}
kernel void ms_b1_nvfp4_down_conv_m1_w{width}(EXPERT,FP(history,6),FP(taps,7),FP(bias,8)) {{
    if(ctl.live!=1 || a.n_runs[0]!=8) return;
    constexpr uint Cols=64/{width};
    threadgroup bfloat projected[8*Cols];
    uint run=tid/64, c=(tid%64)/{width};
    float v=b1_wide<false,{width}>(a,z,w,scales,outer,run,g.x*Cols+c,tid);
    if(tid%{width}==0) projected[a.run_start[run]*Cols+c]=bfloat(v);
    b1_root_conv<Cols>(a,ctl,z,history,taps,bias,projected,g.x,tid);
}}
""")
    return "".join(kernels)


_B1_NVFP4 = r"""
static_assert(D==2304 && F==1152 && E<=128);

// Match the device dot16 parenthesization and BF16 conversion.
template<bool Cached,typename Input>
inline float b1_dot16(Input p,float4 a,float4 b,float4 c,float4 d) {
    if constexpr (Cached) {
        auto v=reinterpret_cast<threadgroup const bfloat4*>(p);
        return (dot(a,float4(v[0]))+dot(b,float4(v[1]))) +
               (dot(c,float4(v[2]))+dot(d,float4(v[3])));
    } else {
        return dot16(p,a,b,c,d);
    }
}

template<bool Gate>
inline device const bfloat *b1_input(device Arena &a,uint start) {
    return Gate ? a.features+a.lhs[start]*D : a.hidden+start*F;
}

// Consume the low 16 weights before expanding the high 16, retaining only
// d0 per row. The wide gate tail splits each pair between adjacent lanes.
template<uint Rows,bool Tail,bool Cached,bool PairTail=false,typename Input>
inline void b1_stripe(device const uint *w,device const uchar *scales,bool fast,
                      uint block,Input x,thread const uint *offset,uint len,thread float *acc) {
    auto wp=w+block*2;
    uint4 bits=Tail ? uint4(wp[0],wp[1],0,0) : uint4(*reinterpret_cast<device const packed_uint4*>(wp));
    uint code=uint(scales[block])|(Tail ? 0 : uint(scales[block+1])<<8);
    float2 scale=fast ? float2(as_type<float>(((code&255)<<20)+0x43000000u),
                               as_type<float>(((code>>8)<<20)+0x43000000u)) : e4m3(code).xy;
    float4 aa,bb,cc,dd;
    float d0[Rows];
    decode_e2m1(bits.x,aa,bb);
    decode_e2m1(bits.y,cc,dd);
    #pragma unroll
    for(uint j=0;j<Rows;j++) if(j<len) d0[j]=b1_dot16<Cached>(x+offset[j],aa,bb,cc,dd);
    if(!Tail) {
        decode_e2m1(bits.z,aa,bb);
        decode_e2m1(bits.w,cc,dd);
    }
    #pragma unroll
    for(uint j=0;j<Rows;j++) if(j<len) {
        float d1=Tail ? 0.f : b1_dot16<Cached>(x+offset[j]+16,aa,bb,cc,dd);
        if constexpr (PairTail) {
            // Even lanes reconstruct the same two products as a full load.
            d1=simd_shuffle_xor(d0[j],ushort(1));
            scale.y=simd_shuffle_xor(scale.x,ushort(1));
        }
        acc[j]+=d0[j]*scale.x+d1*scale.y;
    }
}

template<bool Gate,uint Rows,bool Fused,bool Cached,typename Input>
inline void b1_project(device Arena &a,constant Visit &z,device const uint *w,
                       device const uchar *scales,device const float *outer,uint3 g,uint tid,
                       Input x,uint len,thread float *acc,threadgroup bfloat *projected) {
    LANES;
    constexpr uint N=Gate ? F : D, K=Gate ? D : F;
    uint expert=a.run_expert[g.y], start=a.run_start[g.y];
    uint sub=lane/8, klane=lane%8;
    uint col=Gate ? g.x*4+warp*2+(sub&1) : g.x*(Fused ? 8 : 16)+warp*4+sub;
    uint row=expert*(Gate ? 2*N : N)+col+(Gate && sub>=2 ? N : 0);
    bool fast=Gate ? z.fast_gate : z.fast_down;
    // Single-row inputs already point at the selected activation row.
    uint offset[Rows]={};
    #pragma unroll
    for(uint j=0;j<Rows;j++) if(Rows>1 && j<len)
        offset[j]=(Gate ? a.lhs[start+j] : start+j)*K;
    uint first=row*(K/16);
    for(uint base=0;base<K/256*256;base+=256) {
        uint k=base+klane*32;
        b1_stripe<Rows,false,Cached>(w,scales,fast,first+k/16,x+k,offset,len,acc);
    }
    if(!Gate) {
        uint k=K-128+klane*16;
        b1_stripe<Rows,true,Cached>(w,scales,fast,first+k/16,x+k,offset,len,acc);
    }
    float gain=(fast ? 1.f/2688.f : 16384.f/2688.f)*outer[expert];
    #pragma unroll
    for(uint j=0;j<Rows;j++) if(j<len) {
        float sum=acc[j];
        sum+=simd_shuffle_xor(sum,ushort(4));
        sum+=simd_shuffle_xor(sum,ushort(2));
        sum+=simd_shuffle_xor(sum,ushort(1));
        float other=Gate ? simd_shuffle_down(sum,ushort(16)) : 0.f;
        if(!klane && (!Gate || sub<2)) {
            uint dst=(start+j)*N+col;
            if(Gate) a.hidden[dst]=activate(sum*gain,other*gain,true);
            else if(Fused) projected[start*8+(col&7)]=bfloat(sum*gain);
            else a.projected[dst]=bfloat(sum*gain);
        }
    }
}

template<bool Gate,uint Rows>
inline void b1_device(device Arena &a,constant Visit &z,device const uint *w,
                      device const uchar *scales,device const float *outer,uint3 g,uint tid) {
    if(g.y>=a.n_runs[0]) return;
    uint len=Rows==1 ? 1u : a.run_len[g.y];
    if(len==1) {
        float acc=0.f;
        auto x=b1_input<Gate>(a,a.run_start[g.y]);
        b1_project<Gate,1,false,false>(a,z,w,scales,outer,g,tid,x,1,&acc,nullptr);
    } else {
        float acc[Rows]={};
        auto x=Gate ? a.features : a.hidden;
        b1_project<Gate,Rows,false,false>(a,z,w,scales,outer,g,tid,x,len,acc,nullptr);
    }
}

// Wide loads cover two or four consecutive eight-lane stripes. Restore the
// original per-lane K order before adding, then use the same reduction tree.
template<bool Gate,uint Width>
inline float b1_wide(device Arena &a,constant Visit &z,device const uint *w,
                     device const uchar *scales,device const float *outer,uint run,uint col,uint tid) {
    constexpr uint K=Gate ? D : F, Wave=Width*32, Full=K/Wave*Wave;
    static_assert((Width==16 || Width==32) && K-Full==(Gate ? 256 : 128));
    uint expert=a.run_expert[run], row=expert*(Gate ? 2*F : D)+col;
    uint first=row*(K/16), lane=tid%Width, origin=(tid&31u)-lane;
    auto x=b1_input<Gate>(a,a.run_start[run]);
    bool fast=Gate ? z.fast_gate : z.fast_down;
    uint offset=0;
    float sum=0.f;
    #pragma unroll
    for(uint base=0;base<Full;base+=Wave) {
        uint k=base+lane*32;
        float pair=0.f;
        b1_stripe<1,false,false>(w,scales,fast,first+k/16,x+k,&offset,1,&pair);
        #pragma unroll
        for(uint stripe=0;stripe<Width;stripe+=8)
            sum+=simd_shuffle(pair,ushort(origin+stripe+lane%8));
    }
    float tail=0.f;
    if(lane<(K-Full)/16) {
        uint k=Full+lane*16;
        b1_stripe<1,true,false,Gate>(w,scales,fast,first+k/16,x+k,&offset,1,&tail);
    }
    sum+=simd_shuffle(tail,ushort(origin+(lane%8)*(Gate ? 2 : 1)));
    sum+=simd_shuffle_xor(sum,ushort(4));
    sum+=simd_shuffle_xor(sum,ushort(2));
    sum+=simd_shuffle_xor(sum,ushort(1));
    float gain=(fast ? 1.f/2688.f : 16384.f/2688.f)*outer[expert];
    return sum*gain;
}

// One root row has eight distinct single-row runs. Each pair of SIMD groups
// writes Cols BF16 projections for one run before combining in route order.
template<uint Cols>
inline void b1_root_conv(device Arena &a,device SpecCtrl &ctl,constant Visit &z,
                         device const float *history,device const float *taps,device const float *bias,
                         threadgroup bfloat *projected,uint group,uint tid) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<Cols) {
        uint j=group*Cols+tid, k=2*KVC+D+j;
        float raw=0;
        #pragma unroll
        for(uint h=0;h<8;h++) raw+=float(projected[a.inv[h]*Cols+tid])*a.probs[h];
        // Each remaining lane owns its entire column, including the first
        // slot which now holds the current raw value for glue_conv_tree.
        bfloat rv=bfloat(raw);
        projected[tid]=rv;
        stage_raw(a,ctl.flags,z.v,0,k,rv);
        auto hist=history+(ctl.rows[0].stream*VIS+z.v)*3*C;
        float out=glue_conv_tree(ctl.rows[0],hist,taps,bias,projected+tid,Cols,0,k,float4(0),false);
        a.x[j]=float(bfloat(a.x[j]+out));
    }
}

kernel void ms_b1_nvfp4_down_conv_m1_dev(EXPERT,FP(history,6),FP(taps,7),FP(bias,8)) {
    if(ctl.live!=1 || a.n_runs[0]!=8) return;
    threadgroup bfloat projected[8*8];
    uint run=tid/64;
    auto x=b1_input<false>(a,a.run_start[run]);
    float acc=0.f;
    b1_project<false,1,true,false>(a,z,w,scales,outer,uint3(g.x,run,0),tid%64,x,1,&acc,projected);
    b1_root_conv<8>(a,ctl,z,history,taps,bias,projected,g.x,tid);
}
"""


@cache
def build_map162_tables():
    """Return the 162 rounded E2M1 magnitude maps and their (scale,max) IDs."""
    import numpy as np

    codes = np.arange(127)
    scales = (8*(codes >= 8) + (codes & 7)) << np.maximum(codes//8 - 1, 0)
    d, g = np.tril_indices(127)
    d, g = d[1:], g[1:]  # A zero maximum uses the all-zero row.
    den = 12 * scales[d, None]
    q, rem = divmod(127 * scales[g, None] * np.array([0, 1, 2, 3, 4, 6, 8, 12]), den)
    rounded = q + ((2*rem > den) | ((2*rem == den) & ((q & 1) != 0)))
    rows, inverse = np.unique(rounded, axis=0, return_inverse=True)
    assert rows.shape == (162, 8)
    ids = np.zeros((127, 127), np.uint8)
    ids[g, d] = inverse.ravel()
    rows = rows.astype(np.uint8)
    rows.flags.writeable = ids.flags.writeable = False
    return rows, ids


def moe_s1_hybrid_source(c, moe_mode: str) -> str:
    """Emit S1 NVFP4 MoE kernels (hybrid small/large bucketing) for bf16_nax or map162.

    For ``scalar``, returns an empty string. For ``bf16_nax``, emits zero
    occurrences of the identifier ``map162``.
    """
    del c  # Geometry constants (D, F, MRUNS) come from the MSL header.
    if moe_mode not in MOE_MODES:
        raise ValueError(f"unsupported moe_mode: {moe_mode!r}")
    if moe_mode == "scalar":
        return ""
    mapped = moe_mode == "map162"
    kernels = [_S1_ACTIVATE_AND_HYBRID_COMMON]
    if mapped:
        pairs = build_map162_tables()[0].view("<u4")
        values = ",".join(f"uint2({x}u,{y}u)" for x, y in pairs)
        kernels.append(f"constant uint2 MAP162[162]={{{values}}};\n")
        kernels.append(_MAP162_HELPERS)
        # Routing and classification each use one threadgroup. Fuse them
        # to pay for the now mandatory quantize-down -> small-down barrier.
        for tile, cutoff in ((16, 4), (16, 6), (32, 6)):
            kernels.append(f"""
kernel void ms_router_top8_t{tile}_classify_l{cutoff}(LAYER,FP(bias,3),GRID) {{
    threadgroup uint chosen[RMAX*8], starts[128], counts[128];
    threadgroup float selected[RMAX*8];
    router_top8<{tile}>(ctl,a,bias,tid,chosen,starts,selected,counts);
    threadgroup_barrier(mem_flags::mem_device);
    classify_runs<{cutoff}u>(a,tid);
}}
""")
        variants = (
            ("map_m16", 16, False),
            ("map_m32", 32, False),
            ("map_bkt", 16, True),
            ("map_bkt_m32", 32, True),
        )
        dtype, acc = "int8_t", "int32_t"
    else:
        kernels.append(_BF16_WEIGHTS)
        variants = (
            ("bf16", 16, False),
            ("bf16_bkt", 16, True),
        )
        dtype, acc = "bfloat", "float"

    projection = _S1_PROJECT.replace(
        "ACTIVATIONS", "a.moe_q" if mapped else "(Gate ? a.features : a.hidden)")
    scale = "outer[row+n]*a.moe_sx[src]" if mapped else "outer[e]/2688.f"
    kernels.append(projection.replace("GAIN", scale))

    for stage, gate, k, n in (("gate", "true", "D", "2*F"), ("down", "false", "F", "D")):
        if mapped:
            kernels.append(f"""
kernel void ms_pack_map162_{stage}(device const uchar *s [[buffer(0)]],FP(outer,1),
        device const uchar *pairs [[buffer(2)]],device uchar *idx [[buffer(3)]],
        device float *beta [[buffer(4)]],GRID) {{
    map_row<{k},{n}>(s,outer,pairs,idx,beta,g.x,tid);
}}
kernel void ms_q_map_a8_{stage}(BASE,GRID) {{
    if(g.y>=ctl.live*{1 if stage == 'gate' else 8}u) return;
    threadgroup float v[{k}],tmp[8];
    quantize_s1<{gate}>(a,g.y,tid,v,tmp);
}}
""")
        signature = ("LAYER,device const uint *w [[buffer(3)]],device const uchar *idx [[buffer(4)]],"
                     "FP(beta,5),GRID" if mapped else "EXPERT")
        project = f"map162_bucket<{gate}>(a,z,w,idx,beta,pos,tid)" if mapped else (
            f"nvfp4<{gate}>(a,z,w,scales,outer,pos,tid)")
        kernels.append(f"""
kernel void ms_nvfp4_bucket_{stage}({signature}) {{
    if(g.y>=a.ns[0]) return;
    uint3 pos=g;
    pos.y=a.small[g.y];
    {project};
}}
""")
        for variant, tile, bucketed in variants:
            select = """
    if(g.y>=a.nl[0]) return;
    pos.y=a.large[g.y];""" if bucketed else ""
            kernels.append(f"""
kernel void ms_s1_{variant}_{stage}(EXPERT) {{
    uint3 pos=g;{select}
    alignas(16) threadgroup {dtype} xs[{tile}*64],ws[64*64];
    s1_project<{gate},{str(tile == 32).lower()},{dtype},{acc}>(a,w,scales,outer,pos,tid,xs,ws);
}}
""")
    return "".join(kernels)


_S1_ACTIVATE_AND_HYBRID_COMMON = r"""
template<uint L_CUT>
inline void classify_runs(device Arena &a,uint tid) {
    static_assert(L_CUT>=1u && L_CUT<=8u);
    static_assert(MRUNS<=256u);
    uint n_runs=a.n_runs[0];
    if(!tid) {
        uint ns=0,nl=0;
        for(uint i=0;i<n_runs;i++) {
            if(a.run_len[i]<=L_CUT) a.small[ns++]=i;
            else a.large[nl++]=i;
        }
        a.ns[0]=ns;
        a.nl[0]=nl;
    }
    for(uint i=tid;i<n_runs;i+=256u) {
        uint start=a.run_start[i], len=a.run_len[i];
        uint large=uint(len>L_CUT);
        for(uint j=0;j<len;j++) a.is_nax[start+j]=large;
    }
}
kernel void ms_classify_runs_l4(BASE,GRID) { classify_runs<4u>(a,tid); }
kernel void ms_classify_runs_l6(BASE,GRID) { classify_runs<6u>(a,tid); }
kernel void ms_classify_runs_l8(BASE,GRID) { classify_runs<8u>(a,tid); }

kernel void ms_activate_gu_interleaved(BASE,GRID) {
    uint i=g.x*256+tid;
    if(g.y>=ctl.live*8 || i>=F) return;
    uint j=g.y*2*F+i;
    a.hidden[g.y*F+i]=activate(float(a.gu[j]),float(a.gu[j+F]),true);
}
kernel void ms_activate_gu_masked(BASE,GRID) {
    uint i=g.x*256+tid;
    if(g.y>=ctl.live*8 || i>=F || !a.is_nax[g.y]) return;
    uint j=g.y*2*F+i;
    a.hidden[g.y*F+i]=activate(float(a.gu[j]),float(a.gu[j+F]),true);
}
"""


_BF16_WEIGHTS = r"""
constant float E2M1_VAL[16]={0,.5f,1,1.5f,2,3,4,6,-0.f,-.5f,-1,-1.5f,-2,-3,-4,-6};
inline void stage_weights(device const uint *w,device const uchar *s,ulong wp,threadgroup bfloat *dst) {
    float factor=e4m3(uint(s[wp/16])).x;
    uint w0=w[wp/8], w1=w[wp/8+1];
    #pragma unroll
    for(uint j=0;j<8;j++) {
        dst[j]=bfloat(E2M1_VAL[(w0>>(4*j))&15]*factor);
        dst[8+j]=bfloat(E2M1_VAL[(w1>>(4*j))&15]*factor);
    }
}
"""


_MAP162_HELPERS = r"""
template<uint K,uint N>
inline void map_row(device const uchar *s,device const float *outer,device const uchar *pairs,
                    device uchar *idx,device float *beta,uint row,uint lane) {
    uint base=row*(K/16),d=0;
    for(uint g=lane;g<K/16;g+=32) d=max(d,uint(s[base+g]));
    d=simd_max(d);
    if(!lane) beta[row]=d>=127 ? NAN : (6.f*e4m3(d).x/127.f)*(outer[row/N]/2688.f);
    for(uint g=lane;g<K/16;g+=32) {
        idx[base+g]=(d && d<127 && uint(s[base+g])<127) ? pairs[uint(s[base+g])*127+d] : 0;
    }
}
inline uint map_four(uint w,uint2 pair) {
    uint v=0;
    #pragma unroll
    for(uint j=0;j<4;j++) {
        uint c=(w>>(4*j))&15u;
        uint wl=(c&4u) ? pair.y : pair.x;
        uint mag=(wl>>((c&3u)<<3))&255u,neg=c>>3;
        int q=(int(mag)^-int(neg))+int(neg);
        v|=(uint(q)&255u)<<(8*j);
    }
    return v;
}
inline void stage_weights(device const uint *w,device const uchar *s,ulong wp,threadgroup int8_t *out) {
    uint2 pair=MAP162[s[wp/16]];
    uint w0=w[wp/8], w1=w[wp/8+1];
    auto dst=reinterpret_cast<threadgroup uint*>(out);
    dst[0]=map_four(w0,pair);
    dst[1]=map_four(w0>>16,pair);
    dst[2]=map_four(w1,pair);
    dst[3]=map_four(w1>>16,pair);
}
inline float map_val(uint c,uint2 pair) {
    uint wl=(c&4u) ? pair.y : pair.x;
    float mag=float((wl>>((c&3u)<<3))&255u);
    return (c&8u) ? -mag : mag;
}
inline void decode_map162_f4(uint w,uint2 pair,thread float4 &a,thread float4 &b) {
    a=float4(map_val(w&15u,pair),map_val((w>>4)&15u,pair),
             map_val((w>>8)&15u,pair),map_val((w>>12)&15u,pair));
    b=float4(map_val((w>>16)&15u,pair),map_val((w>>20)&15u,pair),
             map_val((w>>24)&15u,pair),map_val((w>>28)&15u,pair));
}
// Every 32-element INT8xINT8 sum has |sum| <= 32*127*127 = 516,128 << 2^24,
// so FP32 dot4 is bit-exact with exact int32 accumulation.
inline float dot16_i8(device const char *p,float4 a,float4 b,float4 c,float4 d) {
    uint4 v=uint4(*reinterpret_cast<device const packed_uint4*>(p));
    return (dot(a,float4(as_type<char4>(v.x)))+dot(b,float4(as_type<char4>(v.y)))) +
           (dot(c,float4(as_type<char4>(v.z)))+dot(d,float4(as_type<char4>(v.w))));
}
// Run length changes the tiling only. Use the same signed bytes and
// per-output-row beta as s1_project, including for the up half of gate.
template<bool Gate>
inline void map162_bucket(device Arena &a,constant Visit &z,device const uint *w,
                          device const uchar *scales,device const float *outer,uint3 g,uint tid) {
    (void)z;
    if(g.y>=a.n_runs[0]) return;
    LANES;
    constexpr uint N=Gate ? F : D, K=Gate ? D : F;
    uint expert=a.run_expert[g.y], start=a.run_start[g.y], len=a.run_len[g.y];
    uint sub=lane/8, klane=lane%8;
    uint col=Gate ? g.x*8+warp*2+(sub&1) : g.x*16+warp*4+sub;
    uint row=expert*(Gate ? 2*N : N)+col+(Gate && sub>=2 ? N : 0);
    uint src_id[8]={};
    #pragma unroll
    for(uint j=0;j<8;j++) if(j<len) src_id[j]=Gate ? a.lhs[start+j] : start+j;
    int32_t acc[8]={};
    for(uint base=0;base<K;base+=256) {
        bool tail=base+256>K;
        uint k=base+klane*(tail ? 16 : 32);
        ulong block=(ulong(row)*ulong(K)+ulong(k))/16;
        auto wp=w+block*2;
        uint4 bits=tail ? uint4(wp[0],wp[1],0,0) : uint4(*reinterpret_cast<device const packed_uint4*>(wp));
        uint2 p0=MAP162[scales[block]];
        float4 aa,bb,cc,dd,ee,ff,gg,hh;
        decode_map162_f4(bits.x,p0,aa,bb);
        decode_map162_f4(bits.y,p0,cc,dd);
        if(!tail) {
            uint2 p1=MAP162[scales[block+1]];
            decode_map162_f4(bits.z,p1,ee,ff);
            decode_map162_f4(bits.w,p1,gg,hh);
        }
        #pragma unroll
        for(uint j=0;j<8;j++) if(j<len) {
            auto input=a.moe_q+src_id[j]*K+k;
            float d0=dot16_i8(input,aa,bb,cc,dd);
            float d1=tail ? 0.f : dot16_i8(input+16,ee,ff,gg,hh);
            acc[j]+=int32_t(d0+d1);
        }
    }
    #pragma unroll
    for(uint j=0;j<8;j++) if(j<len) {
        int32_t sum=acc[j];
        sum+=simd_shuffle_xor(sum,ushort(4));
        sum+=simd_shuffle_xor(sum,ushort(2));
        sum+=simd_shuffle_xor(sum,ushort(1));
        float v=float(sum)*(outer[row]*a.moe_sx[src_id[j]]);
        float other=Gate ? simd_shuffle_down(v,ushort(16)) : 0.f;
        if(!klane && (!Gate || sub<2)) {
            uint dst=(start+j)*N+col;
            if(Gate) a.hidden[dst]=activate(v,other,true);
            else a.projected[dst]=bfloat(v);
        }
    }
}
template<bool Gate>
inline void quantize_s1(device Arena &a,uint row,uint tid,threadgroup float *v,threadgroup float *tmp) {
    constexpr uint K=Gate ? D : F;
    auto x=Gate ? a.features : a.hidden;
    uint off=row*K;
    float peak=0;
    for(uint j=4*tid;j<K;j+=1024) {
        float4 t=load4(x+off+j);
        for(uint b=0;b<4;b++) {
            v[j+b]=t[b];
            peak=fmax_nan(peak,abs(t[b]));
        }
    }
    float high=simd_max(finite_bits(peak) ? peak : INFINITY);
    if(!(tid&31)) tmp[tid/32]=high;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale=simd_max(tmp[tid%8])/127.f;
    if(!tid) a.moe_sx[row]=scale;
    for(uint j=tid;j<K;j+=256)
        a.moe_q[off+j]=scale>0 && finite_bits(scale) ? int8_t(rint(v[j]/scale)) : int8_t(0);
}
"""


_S1_PROJECT = r"""
// Eight SIMD groups share a 64-column panel. Each thread decodes one
// group of 16 weights and stages four channels per 16 activation rows.
template<bool Gate,bool Dual,typename T,typename Acc>
inline void s1_project(device Arena &a,device const uint *w,device const uchar *s,
                       device const float *outer,uint3 g,uint tid,threadgroup T *xs,threadgroup T *ws) {
    if(g.y>=a.n_runs[0]) return;
    constexpr uint K=Gate ? D : F, N=Gate ? 2*F : D;
    uint start=a.run_start[g.y],len=a.run_len[g.y],e=a.run_expert[g.y],row=e*N+64*g.x;
    if(!len) return;
    constexpr auto mac=matmul2d_descriptor(16,64,32,false,true,false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mac,execution_simdgroups<8>> op_mac;
    using L=decltype(tensor(xs,dextents<int,2>{32,16},array<int,2>{1,64}));
    using R=decltype(tensor(ws,dextents<int,2>{32,64},array<int,2>{1,64}));
    auto acc0=op_mac.template get_destination_cooperative_tensor<L,R,Acc>();
    auto acc1=op_mac.template get_destination_cooperative_tensor<L,R,Acc>();
    #pragma unroll
    for(int j=0;j<acc0.get_capacity();j++) if(acc0.is_valid_element(j)) {
        acc0[j]=0;
        if constexpr(Dual) acc1[j]=0;
    }
    auto x=ACTIVATIONS;
    uint xm=tid/16, xh=(tid%16)*4;
    uint wn=tid/4, wb=(tid%4)*16;
    for(uint k=0;k<K;k+=64) {
        #pragma unroll
        for(uint tile=0;tile<(Dual ? 2u : 1u);tile++) {
            uint rm=tile*16+xm;
            uint src=Gate ? a.lhs[start+min(rm,len-1)] : start+min(rm,len-1);
            #pragma unroll
            for(uint j=0;j<4;j++)
                xs[rm*64+xh+j]=rm>=len ? T(0) : T(x[src*K+k+xh+j]);
        }
        stage_weights(w,s,ulong(row+wn)*K+k+wb,ws+wn*64+wb);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto x0=tensor(xs,dextents<int,2>{32,16},array<int,2>{1,64});
        auto x1=tensor(xs+32,dextents<int,2>{32,16},array<int,2>{1,64});
        auto wt0=tensor(ws,dextents<int,2>{32,64},array<int,2>{1,64});
        auto wt1=tensor(ws+32,dextents<int,2>{32,64},array<int,2>{1,64});
        op_mac.run(x0,wt0,acc0);
        op_mac.run(x1,wt1,acc0);
        if constexpr(Dual) {
            auto x2=tensor(xs+1024,dextents<int,2>{32,16},array<int,2>{1,64});
            auto x3=tensor(xs+1056,dextents<int,2>{32,16},array<int,2>{1,64});
            op_mac.run(x2,wt0,acc1);
            op_mac.run(x3,wt1,acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for(uint tile=0;tile<(Dual ? 2u : 1u);tile++) {
        #pragma unroll
        for(int j=0;j<acc0.get_capacity();j++) if(acc0.is_valid_element(j)) {
            auto ix=acc0.get_multidimensional_index(j);
            uint m=uint(ix[1])+16*tile, n=uint(ix[0]);
            if(m<len) {
                [[maybe_unused]] uint src=Gate ? a.lhs[start+m] : start+m;
                Acc raw=tile ? acc1[j] : acc0[j];
                float v=float(raw);
                v*=GAIN;
                uint dst=(start+m)*N+64*g.x+n;
                if(Gate) a.gu[dst]=bfloat(v);
                else a.projected[dst]=bfloat(v);
            }
        }
    }
}
"""


__all__ = [
    "HYBRID_L_CUT_CHOICES",
    "HYBRID_L_CUT_MAX",
    "MOE_MODES",
    "MRUNS",
    "SPEC_BUCKETS",
    "SPEC_WIPE_BYTES",
    "SPEC_WIPE_STRUCT",
    "build_map162_tables",
    "moe_hybrid_arena_fields",
    "moe_hybrid_kernel_name",
    "moe_hybrid_policy",
    "moe_s1_hybrid_source",
    "prefix_copy_msl",
    "slots_to_dst_mask",
    "validate_l_cut",
    "validate_moe_hybrid_launch",
    "validate_prefix_copy_dst_mask",
]
