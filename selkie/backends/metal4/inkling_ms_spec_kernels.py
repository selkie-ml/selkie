"""Metal 4.1 source for verification of independent, ragged Inkling trees.

The current visit uses one compact row per node. Only the optional commit
tape can update a stream, using a host-validated path through the saved rows.

Both MXFP8 paths preserve the stock E8M0 scale 2**-127 for code zero.
The opt-in NAX prototype accumulates BF16 products in a different order.
"""
from math import isfinite
from numbers import Real
from string import Template

import numpy as np

from ..metal_common.headers import _FLASH_MATH, _HEADER, _NV, _PACKED, _ROTATE
from .inkling_ms_kernels import (
    _EXPERTS, _batched_mix_up_msl, _validate_mix_up_row_batch, prefix_copy_msl,
)
from .inkling_ms_spec_cascade_attn import (
    CHUNK_STREAM_SPAN, cascade_arena_fields, cascade_attention_msl, chunk_stream_tile,
    spec_private_attn_row_tile as spec_private_attn_row_tile,
)
from .inkling_ms_spec_mix_nax import mix_up_nax_grid, mix_up_nax_msl
from .inkling_ms_spec_moe_hybrid import (
    MOE_MODES as MOE_MODES, MRUNS, SPEC_BUCKETS, build_map162_tables as build_map162_tables,
    moe_hybrid_arena_fields, moe_s1_hybrid_source,
)

R_MAX = 128
BMA_TILES = 64
PRIV_NAX_SPLIT_K = 8
# The first run for a nonempty expert costs one route and each extra run
# costs Tile. With at most 128 experts, runs <= 128 + (8*rows - 128)/Tile.
SPEC_RUN_CAPS = {16: 128, 32: 144, 64: 176, 128: 240}
SPEC_RUN_CAPS_T16 = {16: 128, 32: 136, 64: 152, 128: 184}
SPEC_RUN_CAPS_T32 = {16: 128, 32: 128, 64: 140, 128: 156}


def spec_private_attn_tiles(rows_cap: int, max_batch: int, r_tile: int) -> int:
    """Each nonempty stream costs one row for its first tile and r_tile per extra tile."""
    if rows_cap not in SPEC_BUCKETS or type(max_batch) is not int or max_batch not in (1, 16, 32) or r_tile < 1:
        raise ValueError("unsupported speculative row bucket, batch or attention tile")
    return min(rows_cap, (rows_cap + (r_tile - 1) * min(rows_cap, max_batch)) // r_tile)


def spec_run_cap(rows_cap: int, tile: int = 8) -> int:
    caps = {8: SPEC_RUN_CAPS, 16: SPEC_RUN_CAPS_T16, 32: SPEC_RUN_CAPS_T32}
    if tile not in caps or rows_cap not in SPEC_BUCKETS:
        raise ValueError("unsupported speculative row bucket or expert tile")
    return caps[tile][rows_cap]


def spec_sources_count(c) -> int:
    stride = c.n_layers_per_attn_res_block
    count = (c.loop_end - 1) // stride - (c.loop_start - 1) // stride
    if count < 1:
        raise ValueError("loop has no residual sources")
    return count


def resolve_unpadded_vocab_size(c, unpadded_vocab_size=None, *, require_explicit_padded=False):
    if unpadded_vocab_size is None:
        if require_explicit_padded and c.vocab_size > 200058:
            raise ValueError("padded vocab_size > 200058 requires explicit unpadded_vocab_size")
        return c.vocab_size
    if (not isinstance(unpadded_vocab_size, int) or isinstance(unpadded_vocab_size, bool)
            or not 1 <= unpadded_vocab_size <= c.vocab_size):
        raise ValueError("unpadded_vocab_size must be an integer in 1..vocab_size")
    return unpadded_vocab_size


def _validate_spec_logit_temperature(value, softcap: float) -> float:
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(value, Real):
        raise ValueError("logit_temperature must be a finite positive real number")
    temp = float(value)
    if not isfinite(temp) or temp <= 0.0:
        raise ValueError("logit_temperature must be a finite positive real number")
    tiny = float(np.finfo(np.float32).tiny)
    with np.errstate(over="ignore", under="ignore"):
        temp_f32 = float(np.float32(temp))
        inv_f32 = float(np.float32(1.0 / temp))
        soft_out = float(np.float32(softcap / temp))
        quad = float(np.float32(4.0 * soft_out))
    if not (isfinite(temp_f32) and temp_f32 >= tiny
            and isfinite(inv_f32) and inv_f32 >= tiny
            and isfinite(soft_out) and soft_out >= tiny and isfinite(quad)):
        raise ValueError("logit_temperature overflows or underflows float32 softcap")
    return temp


def resolve_logit_temperature(c, logit_temperature=None) -> float:
    cfg_temp = _validate_spec_logit_temperature(
        getattr(c, "logit_temperature", 1.0), c.final_logit_softcap)
    if logit_temperature is None:
        return cfg_temp
    arg_temp = _validate_spec_logit_temperature(logit_temperature, c.final_logit_softcap)
    if cfg_temp != 1.0 and arg_temp != cfg_temp:
        raise ValueError(
            "conflicting logit_temperature between InklingMSConfig and explicit override"
        )
    return arg_temp


def resolve_max_rows(max_batch: int, max_rows: int | None = None, *, chunk_prefill: bool = False) -> int:
    """Size the Arena for a complete dispatch bucket, independently of stream count."""
    if type(max_batch) is not int or max_batch not in (1, 16, 32):
        raise ValueError("max_batch must be 1, 16 or 32")
    if type(chunk_prefill) is not bool or (chunk_prefill and max_batch != 1):
        raise ValueError("chunk_prefill must be boolean and requires max_batch=1 when enabled")
    if max_rows is None:
        return R_MAX if chunk_prefill else max(min(SPEC_BUCKETS), min(R_MAX, 4 * max_batch))
    limit = R_MAX if chunk_prefill else min(R_MAX, 16 * max_batch)
    if (type(max_rows) is not int or max_rows not in SPEC_BUCKETS
            or not max_batch <= max_rows <= limit):
        raise ValueError("max_rows must be a supported row bucket at least as large as max_batch")
    return max_rows


_ALIGNED_FIELDS = ("bad", "features", "hidden", "projected", "cascade_partial")


def _spec_arena_layout(c, *, max_batch=32, include_commit_buf=False, two_src_msg=None,
                      moe_mode="scalar", export_lse=False, bma_head=False,
                      unpadded_vocab_size=None, nax_private_splitk: bool = False,
                      nax_cascade: bool = False, max_rows: int | None = None,
                      chunk_prefill: bool = False):
    r = resolve_max_rows(max_batch, max_rows, chunk_prefill=chunk_prefill)
    if two_src_msg is None:
        two_src_msg = max_batch == 32
    d, h, kv = c.d_model, c.n_heads, c.kv_width
    routes, visits = r * 8, len(c.visits)
    n, m = spec_sources_count(c), 4*(c.loop_end-c.loop_start)
    messages = (("float", "msg_src", n*r*d), ("float", "msg_prob", m*n*r)) if two_src_msg else (
        ("float", "msg", m*r*d),)
    accelerated = moe_hybrid_arena_fields(c, routes, moe_mode)
    tiles = (c.vocab_size + 63) // 64
    unpad = resolve_unpadded_vocab_size(
        c, unpadded_vocab_size, require_explicit_padded=bool(export_lse or bma_head))
    head = ()
    if export_lse or bma_head:
        head = (("float", "tile_lse_sum", r*((unpad + 63)//64)),)
    if bma_head:
        # Groups are independent of the maximum number of live spec rows.
        partials = R_MAX * BMA_TILES
        head += (
            ("float", "bma_logits", r*unpad),
            ("float", "bma_tile_max", partials), ("uint", "bma_tile_id", partials),
            ("float", "bma_tile_lse_max", partials), ("float", "bma_tile_lse_sum", partials),
        )
    # Packed K and V each use 32 uints per head. The raw convolution inputs
    # have already rounded through BF16, so that suffices for staging too.
    commit = (
        ("uint", "commit_k", visits * r * kv // 4),
        ("uint", "commit_v", visits * r * kv // 4),
        ("bfloat", "commit_raw", visits * r * c.conv_width),
    ) if include_commit_buf else ()
    # Only the 16-row bucket uses private split-K.
    split_slots = PRIV_NAX_SPLIT_K * 16 * h
    split = (
        ("float", "nax_pk_num", split_slots * 128),
        ("float", "nax_pk_peak", split_slots),
        ("float", "nax_pk_mass", split_slots),
    ) if nax_private_splitk else ()
    fields = (
        ("uint", "n_runs", 1), ("uint", "run_expert", MRUNS),
        ("uint", "run_start", MRUNS), ("uint", "run_len", MRUNS),
        ("uint", "inv", routes), ("uint", "lhs", routes),
        ("uint", "padding", 15),
        ("uint", "bad", r), ("float", "probs", routes), ("float", "logits", r*c.n_experts),
        ("float", "x", r*d), ("float", "pre", r*d), ("float", "blocks", r*d*c.n_blocks),
        *messages, ("float", "raw", 3*r*d),
        ("bfloat", "pair", 6*r*d), ("bfloat", "low", 3*r*64), ("bfloat", "features", 3*r*d),
        ("char", "codes", 3*r*d), ("float", "sx", 3*r), ("bfloat", "proj", r*(273*h+2*kv)),
        ("uint", "spec_k", r*kv//4), ("uint", "spec_v", r*kv//4),
        ("bfloat", "raw_vec", r*d), ("bfloat", "attn", r*h*128),
        ("char", "ocodes", r*h*128), ("float", "osx", r),
        ("int", "partials", 4*r*d),
        ("bfloat", "hidden", routes*c.expert_dim),
        # The optional split gate/up kernel borrows projected for up.
        ("bfloat", "projected", routes*max(d, c.expert_dim)),
        *accelerated,
        ("float", "scores", r*tiles), ("uint", "ids", r*tiles),
    ) + commit + head + split + cascade_arena_fields(c, max_rows=r, nax_cascade=nax_cascade)

    # The 16-row bucket and variable head widths can leave half a line.
    # Emit explicit padding so Python and Metal use the same scalar layout.
    sizes = {"char": 1, "bfloat": 2, "uint": 4, "int": 4, "float": 4}
    aligned, offsets, size = [], {}, 0
    for t, name, n in fields:
        width = sizes[t]
        size = (size + width - 1) & -width
        if name in _ALIGNED_FIELDS and size % 128:
            pad = -size % 128
            aligned.append(("char", name + "_pad", pad))
            offsets[name + "_pad"] = size
            size += pad
        aligned.append((t, name, n))
        offsets[name] = size
        size += n * width
        if name == "is_nax":
            # ns and nl consume two uints in the hybrid metadata line.
            aligned.append(("uint", "is_nax_pad", 30))
            offsets["is_nax_pad"] = size
            size += 30 * width
    return tuple(aligned), offsets, (size + 3) & -4


def spec_arena_fields(c, *, max_batch=32, include_commit_buf=False, two_src_msg=None,
                      moe_mode="scalar", export_lse=False, bma_head=False,
                      unpadded_vocab_size=None, nax_private_splitk: bool = False,
                      nax_cascade: bool = False, max_rows: int | None = None,
                      chunk_prefill: bool = False):
    return _spec_arena_layout(
        c, max_batch=max_batch, include_commit_buf=include_commit_buf, two_src_msg=two_src_msg,
        moe_mode=moe_mode, export_lse=export_lse, bma_head=bma_head,
        unpadded_vocab_size=unpadded_vocab_size, nax_private_splitk=nax_private_splitk,
        nax_cascade=nax_cascade, max_rows=max_rows, chunk_prefill=chunk_prefill)[0]


def spec_arena_offsets(c, *, max_batch=32, include_commit_buf=False, two_src_msg=None,
                       moe_mode="scalar", export_lse=False, bma_head=False,
                       unpadded_vocab_size=None, nax_private_splitk: bool = False,
                       nax_cascade: bool = False, max_rows: int | None = None,
                       chunk_prefill: bool = False) -> tuple[dict[str, int], int]:
    """Offsets in bytes and sizeof(Arena), using the natural MSL scalar alignments."""
    return _spec_arena_layout(
        c, max_batch=max_batch, include_commit_buf=include_commit_buf, two_src_msg=two_src_msg,
        moe_mode=moe_mode, export_lse=export_lse, bma_head=bma_head,
        unpadded_vocab_size=unpadded_vocab_size, nax_private_splitk=nax_private_splitk,
        nax_cascade=nax_cascade, max_rows=max_rows, chunk_prefill=chunk_prefill)[1:]


def spec_scratch_bytes(c, *, max_batch=32, include_commit_buf=False, two_src_msg=None,
                       moe_mode="scalar", export_lse=False, bma_head=False,
                       unpadded_vocab_size=None, nax_private_splitk: bool = False,
                       nax_cascade: bool = False, max_rows: int | None = None,
                       chunk_prefill: bool = False) -> int:
    _, size = spec_arena_offsets(c, max_batch=max_batch, include_commit_buf=include_commit_buf,
                                 two_src_msg=two_src_msg, moe_mode=moe_mode,
                                 export_lse=export_lse, bma_head=bma_head,
                                 unpadded_vocab_size=unpadded_vocab_size,
                                 nax_private_splitk=nax_private_splitk,
                                 nax_cascade=nax_cascade, max_rows=max_rows, chunk_prefill=chunk_prefill)
    return (size + 127) & ~127


def small_m_scratch(c, max_rows, arena_bytes, parts_bytes, panel_bytes):
    """Disjoint tail views of the wiped scratch slot. Panel indexing uses RMAX."""
    size = (arena_bytes + 127) & ~127
    views = {}
    if parts_bytes:
        for name, length in (("parts", parts_bytes),
                             ("proj_partial", panel_bytes),
                             ("sq_part", 3 * max_rows * (c.d_model // 8) * 4)):
            views[name] = (size, length)
            size = (size + length + 127) & ~127
    return views, size


def spec_source(c, ctx, cap, slots, *, max_batch=32, nax_mxfp8=False, include_commit_buf=False,
                suffix_kv=False, two_src_msg=None, nax_attn=False, moe_mode="scalar",
                mix_up_row_batch: int = 4, export_lse=False, bma_head=False,
                unpadded_vocab_size=None, nax_private_splitk: bool = False,
                logit_temperature=None, max_rows: int | None = None, mix_up_nax: bool = False,
                chunk_prefill: bool = False, small_m_source="") -> str:
    max_rows = resolve_max_rows(max_batch, max_rows, chunk_prefill=chunk_prefill)
    nax_cascade = bool(nax_attn and cap > 0)
    if nax_private_splitk and not nax_attn:
        raise ValueError("nax_private_splitk requires nax_attn")
    _validate_mix_up_row_batch(mix_up_row_batch)
    temp = resolve_logit_temperature(c, logit_temperature)
    if two_src_msg is None:
        two_src_msg = max_batch == 32
    mix_src = ""
    if mix_up_nax:
        mix_up_nax_grid(max_rows, c.d_model)
        mix_src = mix_up_nax_msl(spec_sources_count(c), two_src_msg=two_src_msg)
    want_lse = export_lse or bma_head
    unpad = resolve_unpadded_vocab_size(c, unpadded_vocab_size, require_explicit_padded=want_lse)
    options = dict(max_batch=max_batch, max_rows=max_rows, nax_cascade=nax_cascade,
                   include_commit_buf=include_commit_buf, chunk_prefill=chunk_prefill,
                   two_src_msg=two_src_msg, moe_mode=moe_mode, export_lse=export_lse,
                   bma_head=bma_head, unpadded_vocab_size=unpad, nax_private_splitk=nax_private_splitk)
    fields, offsets, size = _spec_arena_layout(c, **options)
    stride = c.n_layers_per_attn_res_block
    constants = dict(D=c.d_model, H=c.n_heads, KV=c.kv_heads, W=c.sliding_window,
                     F=c.expert_dim, E=c.n_experts, VOC=c.vocab_size, CTX=ctx, CAP=max(cap, 1),
                     NS=max(c.n_slid_visits, 1), NG=max(len(c.visits)-c.n_slid_visits, 1),
                     VIS=len(c.visits), NB=c.n_blocks, PRE=(c.loop_start+stride-1)//stride,
                     END=(c.loop_end+stride-1)//stride, BIAS=int(c.has_conv_bias),
                     RMAX=max_rows, MRUNS=MRUNS, PS=slots[3].shape[-2], PG=slots[4].shape[-2])
    if nax_cascade and not chunk_prefill:
        constants["SPEC_STREAM_CAP"] = max_batch
    if want_lse:
        constants.update(UNPAD=unpad, TILES_U=(unpad+63)//64, BMA_TILES=BMA_TILES)
    elif unpad < c.vocab_size:
        constants.update(UNPAD=unpad, TILES_U=(unpad+63)//64)
    if spec_sources_count(c) != constants["END"] - constants["PRE"]:
        raise ValueError("loop message storage disagrees with the Metal residual block range")
    floats = dict(EPS=c.rms_norm_eps, GC=c.gate_softcap, UC=c.up_softcap,
                  SOFT=c.final_logit_softcap, ROUTE=c.route_scale,
                  QCLIP=c.qk_l2_clip_threshold, RCLIP=c.rel_l2_clip_threshold,
                  FLOOR_N=c.log_scaling_n_floor, ALPHA=c.log_scaling_alpha)
    if temp != 1.0:
        floats["SOFT_OUT"] = c.final_logit_softcap / temp
    # Reserve FP for the float-buffer argument macro throughout this library.
    packed = _PACKED.replace("FP", "PackedE4M3")
    header = _HEADER + packed + "\n#pragma clang fp contract(off)\n" + _NV + _FLASH_MATH + _ROTATE
    header += "".join(f"constant constexpr uint {name}={v}u;\n" for name, v in constants.items())
    header += "".join(f"constant constexpr float {name}={float(v)!r}f;\n" for name, v in floats.items())
    header += "struct Arena {\n" + "".join(
        f"  {t} {name}[{n}];\n" for t, name, n in fields)
    header += f"}};\nstatic_assert(sizeof(Arena)=={size});\n"
    header += "".join(f"static_assert(__builtin_offsetof(Arena, {name}) == {offsets[name]});\n"
                      for name in _ALIGNED_FIELDS if name in offsets)
    # Both stock scalar implementations already evaluate all eight rows
    # independently. Keep their exact scale decoding and lane reductions.
    experts = _EXPERTS.replace("_gate(EXPERT)", "_gate_t8(EXPERT)").replace(
        "_down(EXPERT)", "_down_t8(EXPERT)")
    prefix_copy = prefix_copy_msl(max_batch, suffix_kv) if cap else ""
    msg_src = _message_source(two_src_msg)
    if mix_up_row_batch != 1:
        batched_mix_up = _batched_mix_up_msl(mix_up_row_batch, "RMAX").replace(
            "a.msg[((z.msg+p)*RMAX+r)*D+col]", "load_msg(a,z.msg+p,r,col)", 1)
        if _STOCK_MIX_UP not in msg_src or "load_msg(a,z.msg+p,r,col)" not in batched_mix_up:
            raise RuntimeError("failed to apply row-batched ms_mix_up rewrite")
        msg_src = msg_src.replace(_STOCK_MIX_UP, batched_mix_up, 1)
    head, output, extra = _HEAD, _OUTPUT, ()
    if want_lse:
        store = "a.bma_logits[ulong(r)*UNPAD+col]=value;" if bma_head else ""
        head = _LSE_HEAD.replace("STORE_LOGIT", store)
        output = _LSE_OUTPUT + (_BMA if bma_head else "")
        extra = tuple(i for i, slot in enumerate(slots)
                      if slot.name in ("lse_out", "bma_ctrl", "bma_out"))
    elif unpad < c.vocab_size:
        head = head.replace("VOC", "UNPAD")
        output = output.replace("j<TILES;", "j<TILES_U;").replace("VOC", "UNPAD")
    if temp != 1.0:
        stock_expr = "SOFT*tanh(clamp(raw/SOFT,-15.f,15.f))"
        if head.count(stock_expr) != 1:
            raise RuntimeError("failed to apply zero-FLOP SOFT_OUT temperature fold")
        head = head.replace(stock_expr, "SOFT_OUT*tanh(clamp(raw/SOFT,-15.f,15.f))", 1)
    return (header + _COMMON + msg_src + _DENSE + head
            + (_STAGE if include_commit_buf else _NO_STAGE) + _POST
            + _stock_attention(helpers_only=nax_attn and c.n_heads == 4 * c.kv_heads,
                               chunk_prefill=chunk_prefill)
            + (_nax_attention(nax_private_splitk, nax_cascade, chunk_prefill) if nax_attn else "")
            + _router_source(moe_mode, nax_mxfp8, chunk_prefill) + experts + (_NAX if nax_mxfp8 else "")
            + moe_s1_hybrid_source(c, moe_mode)
            + output + (_commit_source(chunk_prefill) if include_commit_buf else "")
            + prefix_copy + _wipe(slots, bool(cap), max_batch, extra, chunk_prefill=chunk_prefill)
            + mix_src + small_m_source)


def b1_completion_msl(glue: str) -> str:
    """Append after glue_fuse_source for grids of up to 8 rows, independent of RMAX."""
    # Reuse the tie break, nonfinite path, probabilities and run histogram.
    # Eight SIMD groups cover all rows. All <=64 routes fit in the
    # histogram's first iteration, and all 128 bins still have an owner.
    start = glue.index("template<uint Tile>\ninline void glue_top8(")
    top8 = glue[start:glue.index("kernel void ms_glue_router_top8_", start)]
    arg = "device const float *bias,uint tid"
    load = "a.logits[r*E+e]"
    if top8.count(load) != 1 or top8.count(arg) != 1 or top8.count("uint routes=8*ctl.live") != 1:
        raise RuntimeError("unexpected glue router layout")
    top8 = top8.replace("glue_top8", "b1_top8").replace(arg, "device atomic_uint *coh_logits," + arg)
    top8 = top8.replace(load, "as_type<float>(atomic_load_explicit(coh_logits+r*E+e,memory_order_relaxed))")
    return top8 + _B1_COMPLETION


_B1_COMPLETION = r"""
static_assert(D==2304 && E>=8 && E<=128);
static_assert(sizeof(atomic_uint)==4 && alignof(atomic_uint)==4);

// Each producer publishes its entire tile before a single relaxed RMW.
// The final RMW reads the release sequence of all predecessors. Broadcast
// its acquire to the whole group before reading tiles from device memory.
// The following dispatch barrier protects reuse of the zeroed counter.
inline bool b1_last_group(device atomic_uint *counter,uint total,uint tid,threadgroup uint &last) {
    threadgroup_barrier(mem_flags::mem_device);
    if(!tid) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_release, thread_scope_device);
        uint prior=atomic_fetch_add_explicit(counter,1u,memory_order_relaxed);
        last=prior+1u==total;
        if(last)
            atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    return last!=0;
}

inline void b1_reset_group(device atomic_uint *counter,uint tid) {
    threadgroup_barrier(mem_flags::mem_device);
    if(!tid) atomic_store_explicit(counter,0u,memory_order_relaxed);
}

kernel void ms_b1_router_gemv_top8_t8(LAYER,BF(w,3),FP(bias,4),device atomic_uint *parts [[buffer(5)]],
                                      device atomic_uint *tmp [[buffer(6)]],GRID) {
    LANES;
    threadgroup uint last, chosen[128], starts[128];
    threadgroup atomic_uint counts[128];
    // Stage individual dot4 terms to preserve the 18 additions per lane.
    threadgroup float terms[2][D/128][32];
    uint r=g.y, local_e=warp/4, e=g.x*2+local_e;
    auto coh_logits=parts;
    if(r>=ctl.live) {
        if(!r && !g.x && !tid) a.n_runs[0]=0;
        return;
    }
    if(e<E) for(uint t=warp%4;t<D/128;t+=4) {
        uint j=t*128+lane*4;
        terms[local_e][t][lane]=dot(load4(a.features+r*D+j),load4(w+e*D+j));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(e<E && warp%4==0) {
        float sum=0;
        #pragma unroll
        for(uint t=0;t<D/128;t++) sum+=terms[local_e][t][lane];
        float logit=simd_sum(sum);
        if(!lane) {
            a.logits[r*E+e]=logit;
            atomic_store_explicit(coh_logits+r*E+e,as_type<uint>(logit),memory_order_relaxed);
        }
    }
    if(!b1_last_group(tmp,64u*ctl.live,tid,last)) return;
    b1_top8<8>(ctl,a,coh_logits,bias,tid,chosen,starts,counts);
    b1_reset_group(tmp,tid);
}

kernel void ms_b1_mix_up_norm_t256(LAYER,BF(w,3),BF(gain,4),device atomic_uint *parts [[buffer(5)]],
                                    device atomic_uint *tmp [[buffer(6)]],GRID,
                                    uint3 groups [[threadgroups_per_grid]]) {
    LANES;
    threadgroup float sq_sm[8], inv;
    threadgroup uint last, peaks[8];
    threadgroup bfloat feat[D];
    uint r=g.y, row=g.z*RMAX+r;
    // Counter pitch is the dispatch height, not the arena stride.
    uint tile=g.z*groups.y+r;
    auto counter=tmp+tile;
    auto coh_raw=parts+tile*(D+D/8);
    auto coh_sq=coh_raw+D;
    bool active=r<ctl.live, attn=groups.z==3;
    if(active) {
        uint p=attn ? g.z : 3, col=g.x*8+warp, k=(lane&15)*4;
        float4 w4=load4(w+((p*2+lane/16)*D+col)*64+k);
        float u=dot(load4(a.low+row*64+k),w4);
        float2 fg=tanh(simd_sum(lane<16 ? float2(u,0) : float2(0,u)));
        if(!lane) {
            float val=(1.f-fg.x)*a.raw[row*D+col]+fg.y*load_msg(a,z.msg+p,r,col);
            a.raw[row*D+col]=val;
            atomic_store_explicit(coh_raw+col,as_type<uint>(val),memory_order_relaxed);
            sq_sm[warp]=val*val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!tid) {
            float ss=0;
            for(uint j=0;j<8;j++) ss+=sq_sm[j];
            atomic_store_explicit(coh_sq+g.x,as_type<uint>(ss),memory_order_relaxed);
        }
        if(!b1_last_group(counter,D/8,tid,last)) return;
    } else if(g.x) return;  // One group clears the inactive row, as in glue norm.
    if(!warp) {
        float ss=0;
        if(active) for(uint j=lane;j<D/8;j+=32)
            ss+=as_type<float>(atomic_load_explicit(coh_sq+j,memory_order_relaxed));
        float scale=rsqrt(simd_sum(ss)/float(D)+EPS);
        if(!lane) inv=scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=tid;j<D;j+=256) {
        float weight=float(gain[(z.sliding ? 0 : g.z)*D+j]);
        float raw=active ? as_type<float>(atomic_load_explicit(coh_raw+j,memory_order_relaxed)) : 0.f;
        bfloat y=active ? bfloat(raw*inv*weight) : bfloat(0);
        a.features[row*D+j]=y;
        if(attn) feat[j]=y;
    }
    if(attn) glue_quant<256>(feat,a.codes+row*D,a.sx+row,peaks,tid,active);
    if(active) b1_reset_group(counter,tid);
}
"""


def b1_proj_post_msl() -> str:
    """Append after dense_msl and b1_completion_msl for the single-row projection."""
    # Keep the stock early return for Q inside a helper so every winning
    # group, including Q, reaches the counter reset in the calling kernel.
    post = _POST[_POST.index("kernel void ms_post_qkv("):_POST.index("kernel void ms_oproj_raw(")]
    marker = "    LIVE;\n    uint h=g.x, pos=ctl.rows[r].pos;\n"
    if post.count(marker) != 1 or "cache" in post.split(marker)[1] or post.count("return;") != 1:
        raise RuntimeError("unexpected post-QKV implementation")
    body = post.split(marker)[1]
    # A single root has no speculative ancestors. Read its atomic sample
    # once for both staging and convolution, leaving only final Arena stores.
    kv = """stage_raw(a,ctl.flags,z.v,r,k,y[QR+k]);
        vals[j]=conv_tree(ctl.rows[r],hist,taps,bias,a.proj+QR+k,P,r,k,dyn,z.dynamic);"""
    root = """bfloat raw=b1_load_proj(coh_proj,QR+k);
        stage_raw(a,ctl.flags,z.v,r,k,raw);
        float4 past(float(raw),hist[2*C+k],hist[C+k],hist[k]);
        vals[j]=b1_conv(past,taps,bias,k,dyn,z.dynamic);"""
    for old, new in ((kv, root), ("float(y[k])", "float(b1_load_proj(coh_proj,k))"),
                     ("float(y[A+k])", "float(b1_load_proj(coh_proj,A+k))")):
        if body.count(old) != 1:
            raise RuntimeError("unexpected projection read in post-QKV")
        body = body.replace(old, new)
    return _B1_POST_HEAD + body + _B1_PROJECTION


_B1_POST_HEAD = r"""
inline bfloat b1_load_proj(device atomic_uint *coh_proj,uint c) {
    return as_type<bfloat>(ushort(atomic_load_explicit(coh_proj+c,memory_order_relaxed)));
}
inline void b1_post_qkv(device SpecCtrl &ctl,device Arena &a,constant Visit &z,
                        device const float *history,device const float *qgain,device const float *rgain,
                        device const float *taps,device const float *bias,device const bfloat *matrix,
                        device atomic_uint *coh_proj,uint r,uint s,uint h,uint tid) {
    uint pos=ctl.rows[r].pos;
"""


_B1_PROJECTION = r"""
static_assert(H==24 && KV==8 && P%8==0 && QR%8==0);
kernel void ms_b1_proj6_gemv_post_qkv(LAYER,I8(wq,3),FP(sq,4),I8(wk,5),FP(sk,6),I8(wv,7),FP(sv,8),
                                  FP(history,9),FP(qgain,10),FP(rgain,11),FP(taps,12),FP(bias,13),
                                  BF(matrix,14),device atomic_uint *parts [[buffer(15)]],
                                  device atomic_uint *tmp [[buffer(16)]],GRID) {
    LIVE;
    LANES;
    threadgroup uint last;
    uint base=g.x*8, c=base+warp;
    uint bank=w32_bank(c), plane=w32_plane(z,bank);
    auto w=bank==0 ? wq : (bank==1 ? wk : wv);
    int sum=w32_dot<D,4>(a.codes+(plane*RMAX+r)*D,w+(c-w32_origin(bank))*D,lane);
    auto coh_proj=parts;
    if(!lane) {
        float sw=(bank==0 ? sq : (bank==1 ? sk : sv))[c-w32_origin(bank)];
        bfloat val=bfloat(float(sum)*(a.sx[plane*RMAX+r]*sw));
        atomic_store_explicit(coh_proj+c,uint(as_type<ushort>(val)),memory_order_relaxed);
        // The winning group alone writes normalized Q and relative Q.
        // K/V, sink and gate are only consumed after the dispatch barrier.
        if(c>=A+16*H) a.proj[r*P+c]=val;
    }

    // Each tile lies wholly within one head or the unmodified gate/sink
    // region. A Q head also needs both tiles of its relative projection.
    uint h;
    if(base<A) h=base/128;
    else if(base<A+16*H) h=(base-A)/16;
    else if(base<QR) return;
    else h=H+(base-QR)/128;
    if(!b1_last_group(tmp+h,h<H ? 18u : 16u,tid,last)) return;
    if(!warp) b1_post_qkv(ctl,a,z,history,qgain,rgain,taps,bias,matrix,coh_proj,r,s,h,tid);
    b1_reset_group(tmp+h,tid);
}
"""


def _wipe(slots, shared, streams, extra_wipe_slots=(), *, chunk_prefill=False):
    # Two independent atomic words preserve the full 64-bit OR on Apple GPUs.
    buffers = [3, 4, 5, 6] + ([7, 8, 9] if shared else [])
    stock = len(buffers)
    for i in extra_wipe_slots:
        if slots[i].nbytes % 8:
            raise ValueError("extra wipe slot size must be a multiple of 8 bytes")
        buffers.append(i)
    # Only shared wipes consult the prefix bit. Preserve the existing decode library.
    prefix_attr = "[[maybe_unused]] " if chunk_prefill and not shared else ""
    code = []
    for phase in ("zero", "verify"):
        args = [f"device ulong *buf{i} [[buffer({j})]]" for j, i in enumerate(buffers, 1)]
        code.append(f"kernel void ms_wipe_slot_{phase}(device atomic_uint *ctrl [[buffer(0)]],"
                    + ",".join(args) + ",uint2 g [[thread_position_in_grid]],"
                    "uint2 size [[threads_per_grid]]) {")
        code.append(f"""
            uint s=g.y;
            uint mask=atomic_load_explicit(ctrl,memory_order_relaxed);
            {prefix_attr}uint prefix=atomic_load_explicit(ctrl+1,memory_order_relaxed);
            [[maybe_unused]] ulong bits=0;
        """)
        for j, i in enumerate(buffers):
            private = i < 6
            words = slots[i].nbytes // (8*streams if private else 8)
            condition = f"s<{streams} && ((mask>>s)&1)" if private else f"s=={streams+i-6}"
            if j >= stock:
                condition = f"s=={streams+(4 if shared else 1)+j-stock}"
            elif i > 6:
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


_COMMON = r"""
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
constant constexpr uint A=H*128, KVC=KV*128, G=H/KV, C=2*(KVC+D);
constant constexpr uint QR=273*H, P=QR+2*KVC, GATE=A+17*H;
constant constexpr uint TILES=(VOC+63)/64;
struct SpecRow {
    uint pos;
    int token;
    uint stream, depth;
    int p1, p2, p3, out_token;
    float score;
    uint nonfinite, anc_len, pad;
    uchar anc[16];
};
struct SpecCtrl {
    uint abi, bucket_rows, live, n_streams, flags, prefix, seq, ctx;
    uint reserved[8], stream_base_pos[32], stream_count[32];
    uchar stream_rows[32][16];
    SpecRow rows[128];
};
static_assert(sizeof(SpecRow)==64);
static_assert(sizeof(SpecCtrl)==832+128*64);
struct Visit {
    uint v,i,local,sliding,mix,dynamic,blocks,boundary,msg,extent,fast_gate,fast_down;
    uint pad[20];
};
#define BASE device SpecCtrl &ctl [[buffer(0)]], device Arena &a [[buffer(1)]]
#define LAYER BASE, constant Visit &z [[buffer(2)]]
#define GRID uint3 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
#define LANES uint lane=tid&31u, warp=tid>>5
#define LIVE uint r=g.y; if(r>=ctl.live) return; [[maybe_unused]] uint s=ctl.rows[r].stream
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
    uint p=groups.z==1 ? 3 : g.z, row=g.z*RMAX+r, col=g.x*8+warp;
    uint k=(lane&15)*4;
    float u=dot(load4(a.low+row*64+k),load4(w+((p*2+lane/16)*D+col)*64+k));
    float2 fg=tanh(simd_sum(lane<16 ? float2(u,0) : float2(0,u)));
    if(!lane) a.raw[row*D+col]=(1.f-fg.x)*a.raw[row*D+col]+fg.y*load_msg(a,z.msg+p,r,col);
}"""


def _message_source(two_src_msg):
    # Only query zero snapshots the shared residuals. All queries finish before
    # restore, and the following loop pass reconstructs each message on demand.
    if two_src_msg:
        snapshot = r"""
    if(message>=0) {
        if(tid<=count) a.msg_prob[(uint(message)*RMAX+r)*(END-PRE)+tid]=t.prob[tid];
        if(!message) for(uint j=tid;j<D;j+=256) {
            for(uint b=0;b<count;b++)
                a.msg_src[(b*RMAX+r)*D+j]=a.blocks[((first+b)*RMAX+r)*D+j];
            a.msg_src[(count*RMAX+r)*D+j]=x[j]*inv;
        }
        return;
    }
"""
        load = r"""
inline float load_msg(device const Arena &a,uint msg_idx,uint r,uint j) {
    constexpr uint count=END-PRE;
    auto prob=a.msg_prob+(msg_idx*RMAX+r)*count;
    float u=0.f;
    for(uint b=0;b<count-1;b++)
        u+=prob[b]*a.msg_src[(b*RMAX+r)*D+j];
    return u+prob[count-1]*a.msg_src[((count-1)*RMAX+r)*D+j];
}
"""
        output = "a.raw,false,false,tid,t,int(g.x)"
    else:
        snapshot = ""
        load = r"""
inline float load_msg(device const Arena &a,uint msg_idx,uint r,uint j) {
    return a.msg[(msg_idx*RMAX+r)*D+j];
}
"""
        output = "a.msg+(g.x*RMAX+r)*D,false,false,tid,t"
    return load + _READ.replace("SNAPSHOT", snapshot).replace("MESSAGE_OUT", output)

_READ = r"""
kernel void ms_embed(BASE,BF(emb,2),BF(gain,3),GRID) {
    uint r=g.x;
    if(r>=ctl.live) return;
    auto x=emb+ulong(ctl.rows[r].token)*D;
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
                       device float *out,bool save,bool initial,uint tid,threadgroup ReadTemp &t,int message=-1) {
    LANES;
    auto x=a.x+r*D;
    float ss=0;
    for(uint j=tid;j<D;j+=256) ss+=x[j]*x[j];
    float inv=rsqrt(total256(ss,tid,t.sm)/float(D)+1.e-6f);
    for(uint b=0;b<=count;b++) {
        float score=0;
        for(uint j=tid;j<D;j+=256) {
            float u=b==count ? x[j]*inv : a.blocks[((first+b)*RMAX+r)*D+j];
            if(save && b==count) a.blocks[(count*RMAX+r)*D+j]=u;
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
    SNAPSHOT
    for(uint j=tid;j<D;j+=256) {
        float u=0;
        for(uint b=0;b<count;b++) u+=t.prob[b]*a.blocks[((first+b)*RMAX+r)*D+j];
        out[j]=initial ? x[j] : count ? u+t.prob[count]*(x[j]*inv) : x[j]*inv;
    }
}

kernel void ms_messages(BASE,FP(query,2),GRID) {
    LIVE;
    threadgroup ReadTemp t;
    block_read(a,r,PRE+1,END>PRE ? END-PRE-1 : 0,query+g.x*D,
               MESSAGE_OUT);
}

template<bool MLP>
inline void prepare(device Arena &a,constant Visit &z,device const float *query,
                    uint r,uint plane,uint tid,threadgroup ReadTemp &t) {
    uint row=plane*RMAX+r;
    auto raw=a.raw+row*D;
    block_read(a,r,0,z.blocks+(MLP ? z.boundary : 0),query+(z.sliding ? 0 : plane)*D,
               raw,!MLP && z.boundary && !plane,!MLP && z.i==0,tid,t);
    if(z.mix) {
        uint idx=z.msg+(MLP ? 3 : plane);
        constexpr uint N_MSG=(D+255u)/256u;
        float msg_reg[N_MSG];
        float sr=0,sm=0;
        for(uint k=0;k<N_MSG;k++) {
            uint j=tid+k*256u;
            if(j<D) {
                float rv=raw[j];
                sr+=rv*rv;
                float m=load_msg(a,idx,r,j);
                msg_reg[k]=m;
                sm+=m*m;
            }
        }
        float ir=rsqrt(total256(sr,tid,t.sm)/float(D)+EPS);
        float im=rsqrt(total256(sm,tid,t.sm)/float(D)+EPS);
        for(uint k=0;k<N_MSG;k++) {
            uint j=tid+k*256u;
            if(j<D) {
                a.pair[2*row*D+j]=bfloat(raw[j]*ir);
                a.pair[(2*row+1)*D+j]=bfloat(msg_reg[k]*im);
            }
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
    uint p=groups.z==1 ? 3 : g.z, row=g.z*RMAX+r, col=g.x*8+warp;
    float dot_sum=0;
    for(uint j=lane*4;j<2*D;j+=128)
        dot_sum+=dot(load4(a.pair+row*2*D+j),load4(w+(p*64+col)*2*D+j));
    float value=simd_sum(dot_sum);
    if(!lane) a.low[row*64+col]=bfloat(value);
}
kernel void ms_mix_up(LAYER,BF(w,3),GRID,uint3 groups [[threadgroups_per_grid]]) {
    LIVE;
    LANES;
    uint p=groups.z==1 ? 3 : g.z, row=g.z*RMAX+r, col=g.x*8+warp;
    uint k=(lane&15)*4;
    float u=dot(load4(a.low+row*64+k),load4(w+((p*2+lane/16)*D+col)*64+k));
    float2 fg=tanh(simd_sum(lane<16 ? float2(u,0) : float2(0,u)));
    if(!lane) a.raw[row*D+col]=(1.f-fg.x)*a.raw[row*D+col]+fg.y*load_msg(a,z.msg+p,r,col);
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
    uint row=g.x*RMAX+g.y;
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
// Each SIMD-group team owns one 64-column panel and one or two 16-row
// tiles. Only the output projection splits K, always on a 32-element edge.
template<int Mode,int KT>
inline void panel(device Arena &a,device const char *w,device const float *sw,
                  uint base,uint width,uint plane,uint dst,uint part,uint parts,
                  uint live,uint row_base,threadgroup float *tile=nullptr) {
    constexpr uint K=Mode==1 ? A : D;
    auto xp=reinterpret_cast<device int8_t*>(Mode==1 ? a.ocodes : a.codes+plane*RMAX*D)+ulong(row_base)*K;
    auto wp=const_cast<device int8_t*>(reinterpret_cast<device const int8_t*>(w))+ulong(base)*K;
    #define STORE_PANEL(OFFSET,ACC) do { \
        _Pragma("unroll") \
        for(int j=0;j<(ACC).get_capacity();j++) if((ACC).is_valid_element(j)) { \
            auto idx=(ACC).get_multidimensional_index(j); \
            uint lr=OFFSET+idx[1], r=row_base+lr, col=base+idx[0]; \
            if(r<live && col<width) { \
                int sum=(ACC)[j]; \
                if(Mode==1) a.partials[(ulong(part)*RMAX+r)*D+col]=sum; \
                else { \
                    float val=float(sum)*(a.sx[plane*RMAX+r]*sw[col]); \
                    if(Mode==0) a.proj[r*P+dst+col]=bfloat(val); \
                    else tile[lr*64+idx[0]]=val; \
                } \
            } \
        } \
    } while(0)
    bool second=KT==2 && row_base+16<live;
    uint piece=K/parts;
    if constexpr (Mode==1 && KT==2) {
        uint k0=part*piece;
        constexpr auto desc=matmul2d_descriptor(16,64,dynamic_length_v<int>,false,false,false);
        matmul2d<desc,execution_simdgroups<8>> op;
        auto right=tensor(wp+ulong(64)*k0,dextents<int,2>{64,int(piece)},array<int,2>{1,64});
        auto left0=tensor(xp+k0,dextents<int,2>{int(piece),16},array<int,2>{1,K});
        auto acc0=op.template get_destination_cooperative_tensor<decltype(left0),decltype(right),int32_t>();
        op.run(left0,right,acc0);
        STORE_PANEL(0,acc0);
        if(second) {
            auto left1=tensor(xp+16ul*K+k0,dextents<int,2>{int(piece),16},array<int,2>{1,K});
            auto acc1=op.template get_destination_cooperative_tensor<decltype(left1),decltype(right),int32_t>();
            op.run(left1,right,acc1);
            STORE_PANEL(16,acc1);
        }
    } else {
        constexpr auto desc=matmul2d_descriptor(16,64,32,false,false,false,
                                                matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc,execution_simdgroups<8>> op;
        using Matrix=decltype(tensor(xp,dextents<int,2>{32,16},array<int,2>{1,K}));
        auto acc0=op.template get_destination_cooperative_tensor<Matrix,Matrix,int32_t>();
        auto acc1=op.template get_destination_cooperative_tensor<Matrix,Matrix,int32_t>();
        #pragma unroll
        for(int j=0;j<acc0.get_capacity();j++) if(acc0.is_valid_element(j)) acc0[j]=0;
        if(second) {
            #pragma unroll
            for(int j=0;j<acc1.get_capacity();j++) if(acc1.is_valid_element(j)) acc1[j]=0;
        }
        for(uint k=part*piece;k<(part+1)*piece;k+=32) {
            auto right=tensor(wp+64ul*k,dextents<int,2>{64,32},array<int,2>{1,64});
            auto left0=tensor(xp+k,dextents<int,2>{32,16},array<int,2>{1,K});
            op.run(left0,right,acc0);
            if(second) {
                auto left1=tensor(xp+16ul*K+k,dextents<int,2>{32,16},array<int,2>{1,K});
                op.run(left1,right,acc1);
            }
        }
        STORE_PANEL(0,acc0);
        if(second) STORE_PANEL(16,acc1);
    }
    #undef STORE_PANEL
}
kernel void ms_rot128_quant_i8(BASE,GRID) {
    threadgroup uint peaks[8];
    quant<A>(a.attn+g.x*A,a.ocodes+g.x*A,a.osx+g.x,peaks,tid,g.x<ctl.live);
}
""" + "".join(r"""
kernel void ms_proj6_ktNT(LAYER,I8(wq,3),FP(sq,4),I8(wk,5),FP(sk,6),I8(wv,7),FP(sv,8),GRID) {
    uint row_base=g.y*16*NT;
    if(row_base>=ctl.live) return;
    constexpr uint qt=(QR+63)/64;
    if(g.x<qt) panel<0,NT>(a,wq,sq,64*g.x,QR,0,0,0,1,ctl.live,row_base);
    else {
        uint j=(g.x-qt)/(KVC/64), base=(g.x-qt)%(KVC/64)*64;
        panel<0,NT>(a,j ? wv : wk,j ? sv : sk,base,KVC,z.sliding&&!z.mix ? 0 : j+1,
                    QR+j*KVC,0,1,ctl.live,row_base);
    }
}
kernel void ms_oproj_ktNT(BASE,I8(w,2),GRID,uint3 groups [[threadgroups_per_grid]]) {
    uint row_base=g.z*16*NT;
    if(row_base>=ctl.live) return;
    panel<1,NT>(a,w,a.osx,g.x*64,D,0,0,g.y,groups.y,ctl.live,row_base);
}
""".replace("NT", str(kt)) for kt in (1, 2))

_HEAD = r"""
kernel void ms_head_kt2(BASE,I8(w,2),FP(sw,3),GRID) {
    LANES;
    uint row_base=g.y*32;
    if(row_base>=ctl.live) return;
    threadgroup float tile[32*64];
    panel<2,2>(a,w,sw,g.x*64,VOC,0,0,0,1,ctl.live,row_base,tile);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint lr=warp;lr<32 && row_base+lr<ctl.live;lr+=8) {
        uint r=row_base+lr, id=VOC, bad=0;
        float best=-INFINITY;
        for(uint j=lane;j<64;j+=32) {
            uint col=g.x*64+j;
            if(col>=VOC) continue;
            float raw=tile[lr*64+j];
            if(!finite_bits(raw)) {
                bad=1;
                continue;
            }
            float value=SOFT*tanh(clamp(raw/SOFT,-15.f,15.f));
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
"""


_LSE_HEAD = r"""
kernel void ms_head_kt2(BASE,I8(w,2),FP(sw,3),GRID) {
    LANES;
    uint row_base=g.y*32;
    if(row_base>=ctl.live || g.x>=TILES_U) return;
    threadgroup float tile[32*64];
    // panel's weight address always uses full 64-column panels. Its width
    // argument bounds only the scale reads and output stores.
    panel<2,2>(a,w,sw,g.x*64,UNPAD,0,0,0,1,ctl.live,row_base,tile);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint lr=warp;lr<32 && row_base+lr<ctl.live;lr+=8) {
        uint r=row_base+lr, id=UNPAD, bad=0;
        float vals[2]={-INFINITY,-INFINITY}, best=-INFINITY;
        #pragma unroll
        for(uint i=0;i<2;i++) {
            uint j=lane+32*i, col=g.x*64+j;
            if(col>=UNPAD) continue;
            float raw=tile[lr*64+j];
            float value=0.f;
            if(!finite_bits(raw)) {
                bad=1;
            } else {
                value=SOFT*tanh(clamp(raw/SOFT,-15.f,15.f));
                vals[i]=value;
                if(value>best) {
                    best=value;
                    id=col;
                }
            }
            STORE_LOGIT
        }
        float high=simd_max(best);
        uint winner=simd_min(best==high ? id : UNPAD);
        bad=simd_max(bad);
        float mass=0.f;
        #pragma unroll
        for(uint i=0;i<2;i++)
            if(finite_bits(vals[i])) mass+=precise::exp(vals[i]-high);
        mass=simd_sum(mass);
        if(!lane) {
            a.scores[r*TILES+g.x]=high;
            a.ids[r*TILES+g.x]=bad ? UNPAD : winner;
            a.tile_lse_sum[r*TILES_U+g.x]=bad ? 0.f : mass;
        }
    }
}
"""


_NO_STAGE = r"""
inline void stage_raw(device Arena &,uint,uint,uint,uint,bfloat) {}
inline void stage_kv(device Arena &,uint,uint,uint,uint,uint) {}
"""

_STAGE = r"""
inline void stage_raw(device Arena &a,uint flags,uint visit,uint row,uint j,bfloat raw) {
    if(flags & 2u) a.commit_raw[(visit*RMAX+row)*C+j]=raw;
}
inline void stage_kv(device Arena &a,uint flags,uint visit,uint idx,uint v,uint packed) {
    if(flags & 2u) {
        uint dst=visit*RMAX*(KVC/4)+idx;
        if(v) a.commit_v[dst]=packed;
        else a.commit_k[dst]=packed;
    }
}
"""

_POST = r"""
// The parent IDs refer to raw inputs in this same visit. Once the chain
// crosses the root, continue backwards through the stream's three samples.
inline float conv_tree(device const SpecRow &row,device const float *hist,
                       device const float *taps,device const float *bias,
                       device const bfloat *raw,uint stride,uint r,uint j,float4 dyn,bool dynamic) {
    int p1=row.p1, p2=row.p2, p3=row.p3;
    float current=float(raw[r*stride]);
    float prev1=p1>=0 ? float(raw[uint(p1)*stride]) : hist[2*C+j];
    float prev2=p2>=0 ? float(raw[uint(p2)*stride]) : hist[(p1>=0 ? 2 : 1)*C+j];
    float prev3=p3>=0 ? float(raw[uint(p3)*stride]) : hist[(p2>=0 ? 2 : p1>=0 ? 1 : 0)*C+j];
    float4 past(current,prev1,prev2,prev3);
    float sum=0;
    #pragma unroll
    for(uint l=0;l<4;l++) sum+=past[l]*(taps[l*C+j]+dyn[l]);
    if(BIAS) sum+=bias[j];
    return float(bfloat((sum+current)*rsqrt(dynamic ? 9.f : 5.f)));
}
inline ulong kv_index(uint s,uint visit,uint plane,uint head,uint t,uint stride,uint visits) {
    return ((((ulong(s)*visits+visit)*2+plane)*KV+head)*stride+t)*32;
}
kernel void ms_post_qkv(LAYER,device const float *history [[buffer(3)]],device const uint *cache [[buffer(4)]],
                        FP(qgain,5),FP(rgain,6),FP(taps,7),FP(bias,8),BF(matrix,9),GRID) {
    LIVE;
    uint h=g.x, pos=ctl.rows[r].pos;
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
        auto input=a.features+(plane*RMAX+r)*D;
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
        stage_raw(a,ctl.flags,z.v,r,k,y[QR+k]);
        vals[j]=conv_tree(ctl.rows[r],hist,taps,bias,a.proj+QR+k,P,r,k,dyn,z.dynamic);
    }
    float ss=simd_sum(dot(vals,vals));
    float inv=v ? rsqrt(ss/128.f+EPS) : clip_norm(ss,QCLIP);
    uint packed=pack_rne(float4(bfloat4(vals*inv))*(v ? 32.f : 16.f));
    uint idx=(r*KV+head)*32+tid;
    if(v) a.spec_v[idx]=packed;
    else a.spec_k[idx]=packed;
    stage_kv(a,ctl.flags,z.v,idx,v,packed);
}

kernel void ms_oproj_raw(BASE,FP(scale,2),GRID) {
    LIVE;
    uint j=g.x*256+tid;
    if(j>=D) return;
    uint sk=ctl.bucket_rows==16 ? 4 : 2;
    long sum=0;
    for(uint k=0;k<sk;k++) sum+=a.partials[(ulong(k)*RMAX+r)*D+j];
    a.raw_vec[ulong(r)*D+j]=bfloat(float(sum)*(a.osx[r]*scale[j]));
}
kernel void ms_moe_raw(BASE,GRID) {
    LIVE;
    uint j=g.x*256+tid;
    if(j>=D) return;
    float raw=0;
    #pragma unroll
    for(uint k=0;k<8;k++) {
        uint route=r*8+k;
        raw+=float(a.projected[a.inv[route]*D+j])*a.probs[route];
    }
    a.raw_vec[r*D+j]=bfloat(raw);
}

template<bool MoE>
inline void conv_res(device SpecCtrl &ctl,device Arena &a,constant Visit &z,
                     device const float *history,device const float *taps,device const float *bias,
                     uint r,uint s,uint j) {
    if(j>=D) return;
    auto hist=history+(s*VIS+z.v)*3*C;
    uint k=2*KVC+(MoE ? D : 0)+j;
    stage_raw(a,ctl.flags,z.v,r,k,a.raw_vec[r*D+j]);
    float out=conv_tree(ctl.rows[r],hist,taps,bias,a.raw_vec+j,D,r,k,float4(0),false);
    if(MoE) a.x[r*D+j]=float(bfloat(a.x[r*D+j]+out));
    else a.x[r*D+j]=z.boundary ? out : out+a.x[r*D+j];
}
kernel void ms_oproj_conv_res(LAYER,device const float *history [[buffer(3)]],FP(taps,4),FP(bias,5),GRID) {
    LIVE;
    conv_res<false>(ctl,a,z,history,taps,bias,r,s,g.x*256+tid);
}
kernel void ms_moe_conv_res(LAYER,device const float *history [[buffer(3)]],FP(taps,4),FP(bias,5),GRID) {
    LIVE;
    conv_res<true>(ctl,a,z,history,taps,bias,r,s,g.x*256+tid);
}
"""

def _stock_attention(*, helpers_only=False, chunk_prefill=False):
    ancestor = "t-base_pos" if chunk_prefill else "ctl.rows[r].anc[t-base_pos]"
    common = r"""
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
inline void attend(device SpecCtrl &ctl,device Arena &a,constant Visit &z,
                   device const uint *priv,device const uint *prefix,device const bfloat *proj,
                   uint s,uint r,uint head,uint split,uint lane,thread Partial *parts) {
    uint last=ctl.rows[r].pos, base_pos=ctl.stream_base_pos[s];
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
            // Select the source inside the original split. A boundary never
            // flushes or folds the online softmax accumulator.
            float4 key, val;
            if(t<base_pos) {
                bool shared=t<ctl.prefix;
                uint off=shared ? t : t-ctl.prefix;
                uint len=shared ? (Sliding ? W : CAP) : (Sliding ? PS : PG);
                if(Sliding && len==W) off&=W-1;
                ulong idx=kv_index(shared ? 0 : s,z.local,0,head,off,len,Sliding ? NS : NG)+lane;
                auto data=shared ? prefix : priv;
                key=e4m3(data[idx]);
                val=e4m3(data[idx+ulong(KV)*len*32]);
            } else {
                uint ancestor=""" + ancestor + r""";
                uint idx=(ancestor*KV+head)*32+lane;
                key=e4m3(a.spec_k[idx]);
                val=e4m3(a.spec_v[idx]);
            }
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
"""
    # The stock kernels reserve 8,320 threadgroup bytes per query head,
    # exceeding 32 KiB at G=4. NAX only needs the helpers in that case.
    if helpers_only:
        return common
    return common + r"""kernel void ms_sliding_spec(ATTN,GRID) {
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
kernel void ms_glob_spec(ATTN,GRID) {
    LIVE;
    LANES;
    Partial parts[G];
    attend<false>(ctl,a,z,priv,prefix,proj,s,r,g.x,warp,lane,parts);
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
"""

def _router_source(moe_mode, nax_mxfp8, chunk_prefill=False):
    tiles = [8]
    if moe_mode != "scalar" or nax_mxfp8:
        tiles.append(16)
    if moe_mode == "map162":
        tiles.append(32)
    # Run length depends on future tokens. Emit the complete bucket while
    # assigning runs so the chunk always uses the same projection arithmetic.
    bucket_all = chunk_prefill and moe_mode != "scalar"
    router = _ROUTER.replace("/*BUCKET_RUN*/", "a.large[run]=run;\n                " if bucket_all else "")
    router = router.replace("/*BUCKET_COUNT*/", "a.nl[0]=" if bucket_all else "")
    return router + "".join(f"""
kernel void ms_router_top8_t{tile}(LAYER,FP(bias,3),GRID) {{
    threadgroup uint chosen[RMAX*8], starts[128];
    threadgroup float selected[RMAX*8];
    threadgroup atomic_uint counts[128];
    router_top8<{tile}>(ctl,a,bias,tid,chosen,starts,selected,counts);
}}
""" for tile in tiles)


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
template<uint Tile>
inline void router_top8(device SpecCtrl &ctl,device Arena &a,device const float *bias,uint tid,
                        threadgroup uint *chosen,threadgroup uint *starts,threadgroup float *selected,
                        threadgroup atomic_uint *counts) {
    LANES;
    if(tid<128) atomic_store_explicit(&counts[tid],0u,memory_order_relaxed);
    for(uint r=warp;r<ctl.live;r+=16) {
        float unbiased[4], scores[4];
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
            if(lane==(winner&31)) {
                chosen[r*8+k]=winner;
                selected[r*8+k]=good ? unbiased[winner>>5] : NAN;
                scores[winner>>5]=-INFINITY;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint r=warp;r<ctl.live;r+=16) {
        float prob=lane<8 ? selected[r*8+lane] : 0.f;
        float denom=simd_sum(prob)+1.e-20f;
        if(lane<8) a.probs[r*8+lane]=prob/denom*ROUTE;
    }
    // A 512-thread group bins up to 1024 routes before computing starts.
    uint routes=8*ctl.live,ex[2],off[2];
    for(uint k=0;k<2;k++) {
        uint q=tid+512*k;
        if(q<routes) {
            ex[k]=chosen[q];
            off[k]=atomic_fetch_add_explicit(&counts[ex[k]],1u,memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!warp) {
        uint total=0, runs=0;
        for(uint b=0;b<4;b++) {
            uint e=b*32+lane;
            uint count=atomic_load_explicit(&counts[e],memory_order_relaxed);
            uint tiles=(count+Tile-1)/Tile;
            uint start=total+simd_prefix_exclusive_sum(count);
            uint run=runs+simd_prefix_exclusive_sum(tiles);
            starts[e]=start;
            total+=simd_sum(count);
            runs+=simd_sum(tiles);
            for(uint j=0;j<count;j+=Tile) {
                /*BUCKET_RUN*/a.run_expert[run]=e;
                a.run_start[run]=start+j;
                a.run_len[run++]=min(Tile,count-j);
            }
        }
        if(!lane) /*BUCKET_COUNT*/a.n_runs[0]=runs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=0;k<2;k++) {
        uint q=tid+512*k;
        if(q<routes) {
            uint dst=starts[ex[k]]+off[k];
            a.inv[q]=dst;
            a.lhs[dst]=q/8;
        }
    }
}
"""


_NAX = r"""
// Split gate/up borrows projected until this activation has consumed it.
// Only MXFP8 visits use this path.
kernel void ms_activate_gu(LAYER,GRID) {
    uint row=g.y;
    if(row>=ctl.live*8) return;
    uint col=g.x*256+tid;
    if(col>=F) return;
    uint idx=row*F+col;
    a.hidden[idx]=activate(float(a.hidden[idx]),float(a.projected[idx]),false);
}

// Four lanes unpack one 128-byte K chunk per row, with transpose_right=true.
template<bool Gate>
inline void mxfp8_ntr_k128(device Arena &a,device const uint *w,device const uchar *scales,uint3 g,uint tid,
                           threadgroup bfloat *xs,threadgroup bfloat *ws) {
    if(g.y>=a.n_runs[0]) return;
    constexpr uint N=Gate ? F : D, K=Gate ? D : F;
    uint expert=a.run_expert[g.y], start=a.run_start[g.y], len=a.run_len[g.y];
    uint part_u=Gate ? (g.x/(N/64)) : 0;
    uint col_base=(Gate ? (g.x%(N/64)) : g.x)*64;
    auto x=Gate ? a.features : a.hidden;
    constexpr auto desc=matmul2d_descriptor(16,64,dynamic_length_v<int>,false,true,false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<8>> op;
    using MatX=decltype(tensor(xs,dextents<int,2>{128,16},array<int,2>{1,128}));
    using MatW=decltype(tensor(ws,dextents<int,2>{128,64},array<int,2>{1,128}));
    auto acc=op.template get_destination_cooperative_tensor<MatX,MatW,float>();
    #pragma unroll
    for(int j=0;j<acc.get_capacity();j++) if(acc.is_valid_element(j)) acc[j]=0.f;
    uint row0_base=expert*(Gate ? 2*N : N)+part_u*N+col_base;
    uint n=tid>>2, kh=tid&3u;
    for(uint k=0;k<K;k+=128) {
        for(uint idx4=tid;idx4<512;idx4+=256) {
            uint lr=idx4>>5, lk=(idx4&31u)*4;
            auto dptr=reinterpret_cast<threadgroup bfloat4*>(xs+lr*128+lk);
            if(lr<len) {
                uint src=Gate ? a.lhs[start+lr] : start+lr;
                auto sptr=reinterpret_cast<device const packed_ushort4*>(x+src*K+k+lk);
                *dptr=as_type<bfloat4>(ushort4(*sptr));
            } else {
                *dptr=bfloat4(0);
            }
        }
        uint row=row0_base+n;
        uint code=scales[ulong(row)*(K/32)+k/32+kh];
        // Match stock E8M0 semantics: code 0 is 2^-127 (never flush to zero).
        float sc=(code==255) ? NAN : as_type<float>((code ? code : 63u)<<23);
        float zfix=code ? 1.f : as_type<float>(64u<<23);
        auto wp=w+ulong(row)*(K/4)+k/4+kh*8;
        uint4 w0=uint4(*reinterpret_cast<device const packed_uint4*>(wp));
        uint4 w1=uint4(*reinterpret_cast<device const packed_uint4*>(wp+4));
        auto dst=ws+n*128+kh*32;
        *reinterpret_cast<threadgroup bfloat4*>(dst+0)=bfloat4((e4m3(w0.x)*sc)*zfix);
        *reinterpret_cast<threadgroup bfloat4*>(dst+4)=bfloat4((e4m3(w0.y)*sc)*zfix);
        *reinterpret_cast<threadgroup bfloat4*>(dst+8)=bfloat4((e4m3(w0.z)*sc)*zfix);
        *reinterpret_cast<threadgroup bfloat4*>(dst+12)=bfloat4((e4m3(w0.w)*sc)*zfix);
        *reinterpret_cast<threadgroup bfloat4*>(dst+16)=bfloat4((e4m3(w1.x)*sc)*zfix);
        *reinterpret_cast<threadgroup bfloat4*>(dst+20)=bfloat4((e4m3(w1.y)*sc)*zfix);
        *reinterpret_cast<threadgroup bfloat4*>(dst+24)=bfloat4((e4m3(w1.z)*sc)*zfix);
        *reinterpret_cast<threadgroup bfloat4*>(dst+28)=bfloat4((e4m3(w1.w)*sc)*zfix);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto lx=tensor(xs,dextents<int,2>{128,16},array<int,2>{1,128});
        auto rw=tensor(ws,dextents<int,2>{128,64},array<int,2>{1,128});
        op.run(lx,rw,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for(int j=0;j<acc.get_capacity();j++) if(acc.is_valid_element(j)) {
        auto idx=acc.get_multidimensional_index(j);
        uint lr=idx[1], col=col_base+idx[0];
        if(lr<len && col<N) {
            uint dst=(start+lr)*N+col;
            if(!Gate || part_u==1) a.projected[dst]=bfloat(acc[j]);
            else a.hidden[dst]=bfloat(acc[j]);
        }
    }
}

kernel void ms_mxfp8_gate_k128(EXPERT) {
    alignas(16) threadgroup bfloat xs[16*128];
    alignas(16) threadgroup bfloat ws[64*128];
    mxfp8_ntr_k128<true>(a,w,scales,g,tid,xs,ws);
}
kernel void ms_mxfp8_down_k128(EXPERT) {
    alignas(16) threadgroup bfloat xs[16*128];
    alignas(16) threadgroup bfloat ws[64*128];
    mxfp8_ntr_k128<false>(a,w,scales,g,tid,xs,ws);
}
"""


_OUTPUT = r"""
kernel void ms_pack(BASE,GRID) {
    uint r=g.x;
    if(r>=ctl.live) {
        if(!tid) {
            ctl.rows[r].out_token=-1;
            ctl.rows[r].score=0.f;
            ctl.rows[r].nonfinite=0;
        }
        return;
    }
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
            auto &out=ctl.rows[r];
            out.out_token=bad ? -1 : int(winner);
            out.score=bad ? NAN : high;
            out.nonfinite=bad;
        }
    }
}
"""


_LSE_OUTPUT = r"""
// Keep the rescaled mass as two floats through both levels of the reduction.
// The largest logit is also the LSE anchor, so its token travels with it.
struct DF { float hi, lo; };
inline DF two_sum(float x,float y) {
    float s=x+y, b=s-x;
    return DF{s,(x-(s-b))+(y-b)};
}
inline DF two_prod(float x,float y) {
    float p=x*y;
    return DF{p,metal::fma(x,y,-p)};
}
inline DF df_scale(DF x,float k) {
    if(k==0.f) return DF{0.f,0.f};
    DF p=two_prod(x.hi,k);
    return two_sum(p.hi,p.lo+x.lo*k);
}
inline DF df_add(DF x,DF y) {
    DF s=two_sum(x.hi,y.hi);
    return two_sum(s.hi,s.lo+(x.lo+y.lo));
}
struct LogState {
    float peak;
    DF mass;
    uint id, bad;
};
inline LogState empty_lse() {
    return LogState{-INFINITY,{0.f,0.f},UNPAD,0u};
}
inline void lse_merge(thread LogState &x,LogState y) {
    uint bad=x.bad|y.bad;
    x.bad=bad;
    if(y.mass.hi==0.f || is_neg_inf_b(y.peak)) return;
    if(x.mass.hi==0.f || is_neg_inf_b(x.peak)) {
        x=y;
        x.bad=bad;
        return;
    }
    if(y.peak==x.peak) {
        x.id=min(x.id,y.id);
    } else if(y.peak>x.peak) {
        x.mass=df_scale(x.mass,precise::exp(x.peak-y.peak));
        x.peak=y.peak;
        x.id=y.id;
    } else {
        y.mass=df_scale(y.mass,precise::exp(y.peak-x.peak));
    }
    x.mass=df_add(x.mass,y.mass);
}
template<ushort Width>
inline LogState lse_shuffle(LogState x,uint lane) {
    #pragma unroll
    for(ushort delta=Width/2;delta;delta>>=1) {
        LogState y;
        y.peak=simd_shuffle_down(x.peak,delta);
        y.mass.hi=simd_shuffle_down(x.mass.hi,delta);
        y.mass.lo=simd_shuffle_down(x.mass.lo,delta);
        y.id=simd_shuffle_down(x.id,delta);
        y.bad=simd_shuffle_down(x.bad,delta);
        if(lane<delta) lse_merge(x,y);
    }
    return x;
}
inline LogState lse_reduce(LogState x,uint tid,threadgroup LogState *warps) {
    LANES;
    x=lse_shuffle<32>(x,lane);
    if(!lane) warps[warp]=x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!warp) {
        if(lane<8) x=warps[lane];
        x=lse_shuffle<8>(x,lane);
    }
    return x;
}
inline float lse_value(LogState x) {
    return x.peak+precise::log(x.mass.hi+x.mass.lo);
}
kernel void ms_pack(BASE,device float *lse_out [[buffer(2)]],GRID) {
    uint r=g.x;
    if(r>=ctl.live) {
        if(!tid) {
            ctl.rows[r].out_token=-1;
            ctl.rows[r].score=0.f;
            ctl.rows[r].nonfinite=0;
            lse_out[r]=0.f;
        }
        return;
    }
    threadgroup LogState warps[8];
    LogState x=empty_lse();
    x.bad=a.bad[r];
    for(uint j=tid;j<TILES_U;j+=256) {
        float peak=a.scores[r*TILES+j], mass=a.tile_lse_sum[r*TILES_U+j];
        uint id=a.ids[r*TILES+j];
        if(id>=UNPAD || !finite_bits(peak) || !finite_bits(mass) || mass<=0.f) {
            x.bad=1;
            continue;
        }
        lse_merge(x,LogState{peak,{mass,0.f},id,0u});
    }
    x=lse_reduce(x,tid,warps);
    if(!tid) {
        float lse=x.bad ? NAN : lse_value(x);
        device SpecRow &out=ctl.rows[r];
        bool bad=x.bad || !finite_bits(lse);
        out.out_token=bad ? -1 : int(x.id);
        out.score=bad ? NAN : x.peak;
        out.nonfinite=uint(bad);
        lse_out[r]=bad ? NAN : lse;
    }
}
"""


_BMA = r"""
struct BMAGroup {
    uint n_members, reserved[3], row_ids[32];
    float log_weights[32];
};
struct BMACtrl {
    uint version, n_groups, flags, reserved[5];
    BMAGroup groups[128];
    uchar pad[96];
};
struct BMAResult {
    int token;
    float lp, mix_lse;
    uint nonfinite;
};
static_assert(sizeof(BMAGroup)==272);
static_assert(sizeof(BMACtrl)==34944);
static_assert(sizeof(BMAResult)==16);

constant constexpr uint BMA_CHUNK=(UNPAD+BMA_TILES-1)/BMA_TILES;
struct BMAMembers {
    uint rows[32], count, active_count, single_idx, bad;
    float shifts[32], weights[32];
};
// One SIMD group checks all members, even rows with zero mixture weight.
// Cache the negative normalizers separately to evaluate lw + (logit - LSE).
inline void bma_members(device const SpecCtrl &ctl,device const Arena &a,
                        device const BMACtrl &ctrl,device const float *lse_out,
                        uint group,uint tid,threadgroup BMAMembers &m) {
    if(tid<32) {
        device const BMAGroup &b=ctrl.groups[group];
        bool bad=false, active=false, dup=false;
        float my_lw=-INFINITY;
        if(tid<b.n_members) {
            uint r=b.row_ids[tid];
            float lw=b.log_weights[tid];
            bad=r>=ctl.live || r>=RMAX || (!finite_bits(lw) && !is_neg_inf_b(lw));
            for(uint k=0;k<b.n_members;k++)
                if(k!=tid && b.row_ids[k]==r) dup=true;
            if(!bad) {
                float lse=lse_out[r];
                bad=a.bad[r]!=0 || !finite_bits(lse);
                active=finite_bits(lw);
                if(active) my_lw=lw;
                m.rows[tid]=r;
                m.shifts[tid]=-lse;
                m.weights[tid]=lw;
            }
        }
        bool invalid=simd_any(bad || dup);
        uint active_count=simd_sum(uint(active));
        uint single_idx=simd_min(active ? tid : 32u);
        float lw_peak=simd_max(my_lw);
        float lw_mass=simd_sum(finite_bits(my_lw) && finite_bits(lw_peak) ? precise::exp(my_lw-lw_peak) : 0.f);
        float lw_lse=(finite_bits(lw_peak) && lw_mass>0.f) ? (lw_peak+precise::log(lw_mass)) : NAN;
        bool norm_bad=!finite_bits(lw_lse) || abs(lw_lse)>1.e-5f;
        if(!tid) {
            m.count=b.n_members;
            m.active_count=active_count;
            m.single_idx=single_idx;
            m.bad=uint(invalid || norm_bad || !active_count || !b.n_members || b.n_members>32 ||
                       ctrl.version!=1 || ctrl.n_groups>128 || ctrl.flags || ctl.live>RMAX ||
                       ctrl.reserved[0] || ctrl.reserved[1] || ctrl.reserved[2] ||
                       ctrl.reserved[3] || ctrl.reserved[4] ||
                       b.reserved[0] || b.reserved[1] || b.reserved[2]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void ms_bma_mix_stage1(BASE,device const BMACtrl &bma_ctrl [[buffer(2)]],
                              device const float *lse_out [[buffer(3)]],GRID) {
    uint group=g.y;
    if(group>=bma_ctrl.n_groups) return;
    threadgroup BMAMembers m;
    threadgroup LogState warps[8];
    bma_members(ctl,a,bma_ctrl,lse_out,group,tid,m);
    uint start=g.x*BMA_CHUNK, end=min(start+BMA_CHUNK,UNPAD);
    LogState x=empty_lse();
    x.bad=m.bad;
    if(!m.bad && start<end) {
        // At each member all lanes read consecutive logits from one row.
        // Use compensated double-float member accumulation to preserve exact ties.
        for(uint v=start+tid;v<end;v+=256) {
            LogState acc=empty_lse();
            for(uint i=0;i<m.count;i++) {
                float lw=m.weights[i];
                if(is_neg_inf_b(lw)) continue;
                float val=a.bma_logits[ulong(m.rows[i])*UNPAD+v];
                float term=lw+(val+m.shifts[i]);
                if(!finite_bits(val) || !finite_bits(term)) {
                    acc.bad=1;
                    continue;
                }
                lse_merge(acc,LogState{term,{1.f,0.f},0u,0u});
            }
            float lp=(!acc.bad && acc.mass.hi>0.f) ? lse_value(acc) : NAN;
            if(!finite_bits(lp)) x.bad=1;
            else lse_merge(x,LogState{lp,{1.f,0.f},v,0u});
        }
        x=lse_reduce(x,tid,warps);
    }
    if(!tid) {
        uint j=group*BMA_TILES+g.x;
        a.bma_tile_max[j]=x.peak;
        a.bma_tile_id[j]=x.bad ? UNPAD+1u : x.id;
        a.bma_tile_lse_max[j]=x.peak;
        a.bma_tile_lse_sum[j]=x.mass.hi+x.mass.lo;
    }
}

kernel void ms_bma_mix_reduce(BASE,device const BMACtrl &bma_ctrl [[buffer(2)]],
                              device const float *lse_out [[buffer(3)]],
                              device BMAResult *bma_out [[buffer(4)]],GRID) {
    uint group=g.x;
    if(group>=bma_ctrl.n_groups) {
        if(!tid) bma_out[group]=BMAResult{-1,0.f,0.f,0u};
        return;
    }
    threadgroup BMAMembers m;
    threadgroup LogState warps[8];
    bma_members(ctl,a,bma_ctrl,lse_out,group,tid,m);
    LogState x=empty_lse();
    x.bad=m.bad;
    if(tid<BMA_TILES && !m.bad) {
        uint j=group*BMA_TILES+tid, start=tid*BMA_CHUNK;
        uint id=a.bma_tile_id[j];
        float peak=a.bma_tile_max[j];
        float anchor=a.bma_tile_lse_max[j], mass=a.bma_tile_lse_sum[j];
        if(start>=UNPAD) {
            x.bad=uint(id!=UNPAD || !is_neg_inf_b(peak) || !is_neg_inf_b(anchor) || mass!=0.f);
        } else if(id<start || id>=min(start+BMA_CHUNK,UNPAD) || !finite_bits(peak) ||
                  !finite_bits(anchor) || anchor!=peak || !finite_bits(mass) || mass<=0.f) {
            x.bad=1;
        } else {
            x=LogState{anchor,{mass,0.f},id,0u};
        }
    }
    x=lse_reduce(x,tid,warps);
    if(!tid) {
        float mix_lse=x.bad ? NAN : lse_value(x);
        int win_id=int(x.id);
        float win_lp=x.peak;
        if(!x.bad && m.active_count==1u && m.single_idx<m.count) {
            // Preserve the exact raw head argmax winner when only one stream has finite weight.
            uint r0=m.rows[m.single_idx];
            int rt=ctl.rows[r0].out_token;
            float rs=ctl.rows[r0].score;
            float lp0=m.weights[m.single_idx]+(rs+m.shifts[m.single_idx]);
            if(ctl.rows[r0].nonfinite || rt<0 || uint(rt)>=UNPAD || !finite_bits(rs) || !finite_bits(lp0)) {
                x.bad=1;
            } else {
                win_id=rt;
                win_lp=lp0;
            }
        }
        if(x.bad || win_id<0 || uint(win_id)>=UNPAD || !finite_bits(mix_lse) ||
           !finite_bits(win_lp) || win_lp>1.e-4f || abs(mix_lse)>1.e-4f)
            bma_out[group]=BMAResult{-1,NAN,NAN,1u};
        else
            bma_out[group]=BMAResult{win_id,win_lp,mix_lse,0u};
    }
}
"""


def _commit_source(chunk_prefill):
    path = ("The entire linear chunk is accepted in row order." if chunk_prefill else
            "The host reuses stream_count and stream_rows for the accepted path.")
    check = ("!(ctl.flags & 4u) || !count || count!=ctl.live || count>RMAX"
             if chunk_prefill else "!count || count>16")
    row = "i" if chunk_prefill else "ctl.stream_rows[s][i]"
    history_row = "src-3" if chunk_prefill else "ctl.stream_rows[s][src-3]"
    return r"""
static_assert(sizeof(Visit)==128);
// """ + path + r"""
// Each group owns one stream and visit. Each thread owns the same channels
// for every accepted row, including when a short sliding ring wraps.
kernel void ms_commit_spec(device const SpecCtrl &ctl [[buffer(0)]],
                           device const Arena &a [[buffer(1)]],
                           constant Visit *visits [[buffer(2)]],
                           device uint *kv_slid [[buffer(3)]],
                           device uint *kv_glob [[buffer(4)]],
                           device float *history [[buffer(5)]],GRID) {
    uint s=g.x;
    if(s>=ctl.n_streams || !(ctl.flags & 2u)) return;
    uint count=ctl.stream_count[s];
    if(""" + check + r""") return;
    constant Visit &z=visits[g.y];
    uint len=z.sliding ? PS : PG;
    uint n=z.sliding ? NS : NG;
    auto kv=z.sliding ? kv_slid : kv_glob;
    for(uint i=0;i<count;i++) {
        uint r=""" + row + r""";
        if(r>=ctl.live) return;
        uint t=ctl.rows[r].pos-ctl.prefix;
        if(z.sliding && PS==W) t&=W-1;
        for(uint j=tid;j<KVC/4;j+=256) {
            ulong dst=kv_index(s,z.local,0,j/32,t,len,n)+(j&31);
            uint src=(z.v*RMAX+r)*(KVC/4)+j;
            kv[dst]=a.commit_k[src];
            kv[dst+ulong(KV)*len*32]=a.commit_v[src];
        }
    }
    auto hist=history+(s*VIS+z.v)*3*C;
    // Copy from oldest to newest, preserving the necessary old samples
    // when only one or two rows were accepted.
    for(uint j=tid;j<C;j+=256) {
        for(uint i=0;i<3;i++) {
            uint src=count+i;
            if(src<3) hist[i*C+j]=hist[src*C+j];
            else {
                uint r=""" + history_row + r""";
                hist[i*C+j]=float(a.commit_raw[(z.v*RMAX+r)*C+j]);
            }
        }
    }
}
"""


_NAX_STORAGE = r"""
    alignas(16) threadgroup half query[16*128],kv[64*128],prob[16*64];
    alignas(16) threadgroup float scores[16*64];
    alignas(16) threadgroup bfloat band[80*16];
    threadgroup float factor[16],peaks[16],masses[16];
    threadgroup uint bad_by_group[4];
"""


_STAGE_SPEC = r"""// A tile may straddle either cache boundary. The same unpack and
// nonfinite-value vote cover committed and speculative FP8 words.
template<uint Plane>
inline uint4 stage64_spec(device const Arena &a,uint head,uint row,uint lane) {
    device const uint *data=Plane ? a.spec_v : a.spec_k;
    uint idx=(row*KV+head)*32+lane;
    return *reinterpret_cast<device const uint4*>(data+idx);
}"""

_LOAD_CHUNK = r"""if(c<nc) {
            uint start=ctl.stream_base_pos[0];
            bits=t>=start ? stage64_spec<Plane>(a,head,t-start,word&31)
                          : *reinterpret_cast<device const uint4*>(data+idx);
        }"""

_TREE_FINISH = r"""
    uint pos=ctl.rows[row].pos;
    // The common span can be empty and start beyond this row's causal end.
    edge(PASS,proj,row,head,lane,first_key(pos,z.sliding),min(span.x,pos+1),p);
    edge(PASS,proj,row,head,lane,span.y,pos+1,p);"""

_TREE_ROW_SPAN = r"""uint s=ctl.rows[first].stream,lo=0,hi=CTX,min_last=CTX,max_last=0;
    for(uint j=0;j<n;j++) {
        uint pos=ctl.rows[first+j].pos,u=ctl.rows[first+j].stream;
        lo=max(lo,first_key(pos,z.sliding));
        hi=min(hi,ctl.stream_base_pos[u]);
        if(u!=s) hi=min(hi,ctl.prefix);
        min_last=min(min_last,pos);
        max_last=max(max_last,pos);
    }
    uint2 span=uint2(lo,max(lo,hi));"""

_CHUNK_ROW_SPAN = r"""uint s=0u,min_last=ctl.rows[first].pos,max_last=min_last+n-1u;
    uint2 span=uint2(first_key(min_last,z.sliding),max_last+1u);"""


def _nax_attention(private_attn: bool = False, nax_cascade: bool = False, chunk_prefill: bool = False):
    cascade = cascade_attention_msl(chunk_prefill=chunk_prefill) if nax_cascade else ""
    # The linear scan includes the causal tail in its own split-K partition.
    # Use a finite sentinel and explicit zero weights for fully masked tiles.
    if chunk_prefill:
        options = dict(
            ancestor="(t-base)", edges="", stager=_STAGE_SPEC, load=_LOAD_CHUNK,
            empty="-FLT_MAX", min_lag="min_last-min(min_last,base+nc-1)",
            validity="\n        bool valid_col[8];", score_guard=(
                "uint t=base+c;\n"
                "            valid_col[j]=live && c<nc && t<=last && t>=first_key(last,z.sliding);\n"
                "            if(valid_col[j])"),
            alpha="mass==0.f ? 0.f : exp2((peak-next)*1.4426950408889634f)",
            weight="valid_col[j] ? exp2((logits[j]-peak)*1.4426950408889634f) : 0.f",
            row_span=_CHUNK_ROW_SPAN)
    else:
        options = dict(
            ancestor="uint(ctl.rows[r].anc[t-base])", edges=_TREE_FINISH,
            stager="// The common span contains committed keys only. A tile can cross the prefix.",
            load="if(c<nc) bits=*reinterpret_cast<device const uint4*>(data+idx);",
            empty="-INFINITY", min_lag="min_last-(base+nc-1)", validity="",
            score_guard="if(live && c<nc)", alpha="is_neg_inf_b(next) ? 1.f : flash_weight_m(peak,next)",
            weight="flash_weight_m(logits[j],peak)", row_span=_TREE_ROW_SPAN)
    return Template(r"""
#define INPUTS device SpecCtrl &ctl,device Arena &a,constant Visit &z,device const uint *priv,device const uint *prefix
#define PASS ctl,a,z,priv,prefix
#define NAX_STORAGE threadgroup half *query,threadgroup half *kv,threadgroup float *scores, \
                    threadgroup half *prob,threadgroup bfloat *band,threadgroup float *factor, \
                    threadgroup float *peaks,threadgroup float *masses,threadgroup uint *bad_by_group
#define NAX_ARGS query,kv,scores,prob,band,factor,peaks,masses,bad_by_group
#define FENCE threadgroup_barrier(mem_flags::mem_threadgroup)
inline uint first_key(uint last,bool sliding) {
    return sliding && last+1>W ? last+1-W : 0;
}
// Tags uniquely identify a source within one absolute time and KV head.
inline uint tag_for(device SpecCtrl &ctl,uint r,uint t) {
    if(t<ctl.prefix) return 0;
    uint s=ctl.rows[r].stream,base=ctl.stream_base_pos[s];
    return t<base ? 1+s : 33+$ancestor;
}
inline uint2 pair_at(INPUTS,uint head,uint t,uint lane,uint tag) {
    if(tag>=33) {
        uint i=((tag-33)*KV+head)*32+lane;
        return uint2(a.spec_k[i],a.spec_v[i]);
    }
    uint len=z.sliding ? (tag ? PS : W) : (tag ? PG : CAP);
    uint off=tag ? t-ctl.prefix : t;
    if(z.sliding && len==W) off&=W-1;
    ulong i=kv_index(tag ? tag-1 : 0,z.local,0,head,off,len,z.sliding ? NS : NG)+lane;
    auto data=tag ? priv : prefix;
    return uint2(data[i],data[i+ulong(KV)*len*32]);
}
inline void scalar_step(thread Partial &part,float4 q,float rel,float4 key,float4 val,
                        device const bfloat *proj,uint lag,uint extent,uint lane) {
    float p=lag<extent && lane<16 ? float(proj[lag*16+lane]) : 0.f;
    float bias=lag<extent ? float(bfloat(simd_sum(rel*p))) : 0.f;
    float score=simd_sum(dot(q,key))*(rsqrt(128.f)/16.f)+bias;
    merge(part,val,score,1.f);
}
inline void edge(INPUTS,device const bfloat *proj,uint r,uint h,uint lane,
                 uint begin,uint end,thread Partial &p) {
    float4 q=load4(a.proj+r*P+h*128+4*lane);
    float rel=lane<16 ? float(a.proj[r*P+A+h*16+lane]) : 0.f;
    for(uint t=begin;t<end;t++) {
        uint2 bits=pair_at(PASS,h/G,t,lane,tag_for(ctl,r,t));
        scalar_step(p,q,rel,e4m3(bits.x),e4m3(bits.y),proj,ctl.rows[r].pos-t,z.extent,lane);
    }
}
inline void finish_edges(INPUTS,device const bfloat *proj,uint row,uint head,uint lane,
                         uint2 span,Partial p) {$edges
    finish_attention(a,row,head,lane,p);
}
inline half4 exact_half(uint word) {
    using Packed=packed_metal_fp8_e4m3<4>;
    auto v=unpack<half>(Packed(as_type<Packed::storage_type>(word)));
    return half4(v[0],v[1],v[2],v[3]);
}
inline float flash_weight_m(float logit,float peak) {
    if(is_neg_inf_b(logit) && !is_nan_b(peak)) return 0.f;
    float d=logit-peak;
    return exp2(d*1.4426950408889634f);
}
$stager
template<uint Plane>
inline bool stage64(INPUTS,threadgroup half *kv,uint stream,uint head,uint base,uint nc,uint tid) {
    bool bad=false;
    constexpr uint Words=4;
    #pragma unroll
    for(uint j=0;j<16/Words;j++) {
        uint word=(j*128+tid)*Words,c=word/32,t=base+c;
        bool shared=t<ctl.prefix;
        uint len=shared ? (z.sliding ? W : CAP) : (z.sliding ? PS : PG);
        uint off=shared ? t : t-ctl.prefix;
        if(z.sliding && len==W) off&=W-1;
        uint s=shared ? 0 : stream;
        ulong idx=kv_index(s,z.local,Plane,head,off,len,z.sliding ? NS : NG)+(word&31);
        auto data=shared ? prefix : priv;
        uint4 bits=0;
        $load
        #pragma unroll
        for(uint k=0;k<Words;k++) {
            half4 v=exact_half(bits[k]);
            if constexpr(Plane==1)
                bad|=any((as_type<ushort4>(v)&ushort4(0x7c00))==ushort4(0x7c00));
            *reinterpret_cast<threadgroup half4*>(kv+(word+k)*4)=v;
        }
    }
    return bad;
}
inline void accumulate64(INPUTS,device const bfloat *proj,uint3 g,uint tid,uint s,
                         uint2 span,uint min_last,uint max_last,uint active_q,uint r,
                         bool with_sink,NAX_STORAGE) {
    LANES;
    uint m=tid/8,part=tid%8;
    bool live=m<active_q;
    uint h=g.x*G+m%G,last=0;
    float rel[16]={};
    if(live) {
        last=ctl.rows[r].pos;
        for(uint d=0;d<16;d++) rel[d]=float(a.proj[r*P+A+h*16+d]);
    }
    for(uint j=part;j<128;j+=8)
        query[m*128+j]=live ? half(float(a.proj[r*P+h*128+j])) : half(0);
    float peak=live && with_sink ? float(a.proj[r*P+A+16*H+h]) : $empty;
    float mass=live && with_sink ? 1.f : 0.f;
    constexpr auto score_desc=matmul2d_descriptor(16,64,128,false,true,false);
    constexpr auto pv_desc=matmul2d_descriptor(16,128,64,false,false,false,
                                      matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<score_desc,execution_simdgroups<4>> dots;
    matmul2d<pv_desc,execution_simdgroups<4>> update;
    auto qt=tensor(query,dextents<int,2>{128,16},array<int,2>{1,128});
    auto kt=tensor(kv,dextents<int,2>{128,64},array<int,2>{1,128});
    auto st=tensor(scores,dextents<int,2>{64,16},array<int,2>{1,64});
    auto pt=tensor(prob,dextents<int,2>{64,16},array<int,2>{1,64});
    auto vt=tensor(kv,dextents<int,2>{128,64},array<int,2>{1,128});
    auto acc=update.template get_destination_cooperative_tensor<decltype(pt),decltype(vt),float>();
    #pragma clang loop unroll(full)
    for(ushort j=0;j<acc.get_capacity();j++) if(acc.is_valid_element(j)) acc[j]=0.f;
    for(uint base=span.x;base<span.y;base+=64) {
        uint nc=min(span.y-base,64u);

        uint min_lag=$min_lag;
        bool bias_active=min_lag<z.extent;
        bool staged=bias_active && max_last-min_last<=16;
        if(staged) {
            uint count=min(z.extent-min_lag,nc+max_last-min_last)*16;
            for(uint j=tid;j<count;j+=128) band[j]=proj[min_lag*16+j];
        }
        stage64<0>(PASS,kv,s,g.x,base,nc,tid);
        FENCE;
        dots.run(qt,kt,st);
        FENCE;
        bool bad=stage64<1>(PASS,kv,s,g.x,base,nc,tid);
        bool vote=simd_any(bad);
        if(!lane) bad_by_group[warp]=uint(vote);
        float logits[8],next=peak;$validity
        for(uint j=0;j<8;j++) {
            uint c=j*8+part;
            float score=$empty;
            $score_guard {
                uint lag=last-base-c;
                float bias=0.f;
                if(bias_active && lag<z.extent) {
                    if(staged) {
                        #pragma unroll
                        for(uint d=0;d<16;d++) bias+=rel[d]*float(band[(lag-min_lag)*16+d]);
                    } else {
                        #pragma unroll
                        for(uint d=0;d<16;d++) bias+=rel[d]*float(proj[lag*16+d]);
                    }
                    bias=float(bfloat(bias));
                }
                score=scores[m*64+c]*(rsqrt(128.f)/16.f)+bias;
            }
            logits[j]=score;
            next=fmax_nan(next,score);
        }
        next=fmax_nan(next,simd_shuffle_xor(next,ushort(1)));
        next=fmax_nan(next,simd_shuffle_xor(next,ushort(2)));
        next=fmax_nan(next,simd_shuffle_xor(next,ushort(4)));
        float alpha=$alpha;
        peak=next;
        float subtotal=0.f;
        for(uint j=0;j<8;j++) {
            float w=$weight;
            subtotal+=w;
            prob[m*64+j*8+part]=half(w);
        }
        subtotal+=simd_shuffle_xor(subtotal,ushort(1));
        subtotal+=simd_shuffle_xor(subtotal,ushort(2));
        subtotal+=simd_shuffle_xor(subtotal,ushort(4));
        mass=mass*alpha+subtotal;
        if(!part) factor[m]=alpha;
        FENCE;
        #pragma clang loop unroll(full)
        for(ushort j=0;j<acc.get_capacity();j++) if(acc.is_valid_element(j))
            acc[j]*=factor[acc.get_multidimensional_index(j)[1]];
        if(bad_by_group[0]|bad_by_group[1]|bad_by_group[2]|bad_by_group[3]) {
            #pragma clang loop unroll(full)
            for(ushort j=0;j<acc.get_capacity();j++) if(acc.is_valid_element(j)) {
                auto idx=acc.get_multidimensional_index(j);
                float u=0.f;
                for(uint c=0;c<nc;c++) {
                    float w=float(prob[idx[1]*64+c]);
                    if(w!=0.f) u+=w*float(kv[c*128+idx[0]]);
                }
                acc[j]+=u;
            }
        } else update.run(pt,vt,acc);
        FENCE;
    }
    auto accum=reinterpret_cast<threadgroup float*>(kv);
    if(!part) { peaks[m]=peak; masses[m]=mass; }
    #pragma clang loop unroll(full)
    for(ushort j=0;j<acc.get_capacity();j++) if(acc.is_valid_element(j)) {
        auto idx=acc.get_multidimensional_index(j);
        accum[idx[1]*128+idx[0]]=acc[j];
    }
    FENCE;
}
inline void run64(INPUTS,device const bfloat *proj,uint3 g,uint tid,NAX_STORAGE) {
    LANES;
    constexpr uint rows=4;
    uint first=g.y*rows;
    if(first>=ctl.live) return;
    uint n=min(rows,ctl.live-first),active_q=n*G;
    $row_span
    uint r=first+(tid/8)/G;
    accumulate64(PASS,proj,g,tid,s,span,min_last,max_last,active_q,r,true,NAX_ARGS);
    auto accum=reinterpret_cast<threadgroup float*>(kv);
    for(uint i=warp;i<active_q;i+=4) {
        uint row=first+i/G,head=g.x*G+i%G;
        Partial p={*reinterpret_cast<threadgroup float4*>(accum+i*128+lane*4),peaks[i],masses[i]};
        finish_edges(PASS,proj,row,head,lane,span,p);
    }
}
kernel void ms_nax_attn(ATTN,GRID) {""" + _NAX_STORAGE + r"""
    run64(PASS,proj,g,tid,NAX_ARGS);
}
""").substitute(**options) + (_nax_private(chunk_prefill) if private_attn else "") + cascade + r"""
#undef NAX_STORAGE
#undef NAX_ARGS
#undef PASS
#undef INPUTS
#undef FENCE
"""


def _nax_private(chunk_prefill):
    return f"""
constant constexpr uint R_TILE = (16u / G) < 16u ? (16u / G) : 16u, PK_SPLITS = {PRIV_NAX_SPLIT_K}u;
static_assert(R_TILE >= 4 && R_TILE * G <= 16);
""" + r"""
inline bool decode_private_tile(device SpecCtrl &ctl,uint tile_idx,uint tid,
                                threadgroup uint *tile_rows,threadgroup uint *tg_meta,
                                thread uint &s,thread uint &n) {""" + (
        chunk_stream_tile("R_TILE") if chunk_prefill else r"""
    LANES;
    if(warp==0) {
        uint c=lane<ctl.n_streams ? ctl.stream_count[lane] : 0u;
        uint nt=(c+R_TILE-1u)/R_TILE;
        uint off=simd_prefix_exclusive_sum(nt),total=simd_sum(nt);
        bool mine=tile_idx>=off && tile_idx<off+nt;
        uint owner=simd_max(mine ? lane : 0u);
        if(tile_idx<total) {
            uint count=simd_shuffle(c,ushort(owner));
            uint tiles=simd_shuffle(nt,ushort(owner));
            uint k=tile_idx-simd_shuffle(off,ushort(owner));
            // Balance each stream independently, gathering physical row IDs.
            uint q=count/tiles,rem=count%tiles,start=k*q+min(k,rem);
            n=q+uint(k<rem);
            if(lane<n) tile_rows[lane]=uint(ctl.stream_rows[owner][start+lane]);
            if(!lane) { tg_meta[0]=owner; tg_meta[1]=n; }
        } else if(!lane) { tg_meta[0]=0; tg_meta[1]=0; }
    }
    FENCE;
    n=tg_meta[1];
    if(!n) return false;
    s=tg_meta[0];
    return true;
""") + r"""}
struct PrivateSpan { uint2 keys; uint min_last,max_last; };
inline PrivateSpan private_span(device SpecCtrl &ctl,bool sliding,threadgroup uint *tile_rows,
                                uint s,uint n) {""" + (CHUNK_STREAM_SPAN if chunk_prefill else r"""
    uint lo=0,hi=ctl.stream_base_pos[s],min_last=CTX,max_last=0;
    for(uint j=0;j<n;j++) {
        uint pos=ctl.rows[tile_rows[j]].pos;
        lo=max(lo,first_key(pos,sliding));
        min_last=min(min_last,pos);
        max_last=max(max_last,pos);
    }
    return {uint2(lo,max(lo,hi)),min_last,max_last};
""") + r"""}
template<bool Split>
inline void run_private64(INPUTS,device const bfloat *proj,uint3 g,uint tid,
                          threadgroup uint *tile_rows,threadgroup uint *tg_meta,NAX_STORAGE) {
    LANES;
    uint s=0,n=0;
    if(!decode_private_tile(ctl,g.y,tid,tile_rows,tg_meta,s,n)) return;
    PrivateSpan range=private_span(ctl,z.sliding,tile_rows,s,n);
    uint2 span=range.keys;
    if constexpr(Split) {
        // Divide whole 64-key tiles, clipping both ends of empty partitions.
        uint n_kt=(span.y-span.x+63u)/64u;
        uint kt_begin=n_kt*g.z/PK_SPLITS,kt_end=n_kt*(g.z+1u)/PK_SPLITS;
        span=uint2(min(span.y,span.x+64u*kt_begin),min(span.y,span.x+64u*kt_end));
    }
    uint active_q=n*G,m=tid/8;
    uint r=m<active_q ? tile_rows[m/G] : 0u;
    accumulate64(PASS,proj,g,tid,s,span,range.min_last,range.max_last,active_q,r,!Split,NAX_ARGS);
    auto accum=reinterpret_cast<threadgroup float*>(kv);
    for(uint i=warp;i<active_q;i+=4) {
        uint row=tile_rows[i/G],head=g.x*G+i%G;
        if constexpr(Split) {
            // Every split writes its own state, including zero-mass partitions.
            uint slot=(g.z*16u+row)*H+head;
            for(uint j=0;j<4;j++)
                a.nax_pk_num[slot*128+lane*4+j]=accum[i*128+lane*4+j];
            if(!lane) {
                a.nax_pk_peak[slot]=peaks[i];
                a.nax_pk_mass[slot]=masses[i];
            }
        } else {
            Partial p={*reinterpret_cast<threadgroup float4*>(accum+i*128+lane*4),peaks[i],masses[i]};
            finish_edges(PASS,proj,row,head,lane,span,p);
        }
    }
}
kernel void ms_nax_attn_private(ATTN,GRID) {""" + _NAX_STORAGE + r"""
    threadgroup uint tile_rows[R_TILE],tg_meta[2];
    run_private64<false>(PASS,proj,g,tid,tile_rows,tg_meta,NAX_ARGS);
}
kernel void ms_nax_attn_priv_sk(ATTN,GRID) {""" + _NAX_STORAGE + r"""
    threadgroup uint tile_rows[R_TILE],tg_meta[2];
    run_private64<true>(PASS,proj,g,tid,tile_rows,tg_meta,NAX_ARGS);
}
kernel void ms_nax_attn_priv_merge(ATTN,GRID) {
    LANES;
    threadgroup uint tile_rows[R_TILE],tg_meta[2];
    uint s=0,n=0;
    if(!decode_private_tile(ctl,g.y,tid,tile_rows,tg_meta,s,n)) return;
    uint2 span=private_span(ctl,z.sliding,tile_rows,s,n).keys;
    for(uint i=warp;i<n*G;i+=4) {
        uint row=tile_rows[i/G],head=g.x*G+i%G;
        Partial p=sink(a,row,head);
        for(uint sp=0;sp<PK_SPLITS;sp++) {
            uint slot=(sp*16u+row)*H+head;
            float4 num;
            for(uint j=0;j<4;j++) num[j]=a.nax_pk_num[slot*128+lane*4+j];
            merge(p,num,a.nax_pk_peak[slot],a.nax_pk_mass[slot]);
        }
        finish_edges(PASS,proj,row,head,lane,span,p);
    }
}
"""
