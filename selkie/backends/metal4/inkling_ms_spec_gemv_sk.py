"""Small-row Inkling kernels and grid contracts, independent of plan construction.

Append the generated MSL to spec_source() for its Arena, Visit, SpecCtrl,
argument macros and activation/codec helpers. Bind external INT32 scratch
for split panels. It can be reused after each combine.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

import numpy as np

from .inkling_ms_kernels import _EXPERTS
from .inkling_ms_spec_kernels import SPEC_BUCKETS, spec_run_cap


LOGICAL_SUB16_BUCKETS = (1, 2, 4, 8, 16)


@dataclass(frozen=True)
class DenseKernelVariant:
    name: str
    cols: int
    threads: int
    sk: int = 1
    vec: int = 0
    uses_row_major: bool = False
    uses_dynamic_length_v: bool = False


@dataclass(frozen=True)
class Nvfp4KernelVariant:
    """cols counts weight rows, including both gate and up."""
    name: str
    cols: int
    threads: int
    sk: int = 1
    tight_grid: bool = True


PROJ6_GEMV_C8_T256 = DenseKernelVariant("gemv_char4_c8_t256", 8, 256, vec=4, uses_row_major=True)
OPROJ_GEMV_VEC16_C4_T128 = DenseKernelVariant("gemv_int4_vec16_c4_t128", 4, 128, vec=16, uses_row_major=True)
PROJ6_PANEL_SK2 = DenseKernelVariant("stock_panel_sk2", 64, 256, sk=2, uses_dynamic_length_v=True)
OPROJ_PANEL_SK8 = DenseKernelVariant("stock_panel_sk8", 64, 256, sk=8, uses_dynamic_length_v=True)
NVFP4_GATE_T64_COL8 = Nvfp4KernelVariant("threads64_col8_t8", 8, 64)
NVFP4_DOWN_TIGHT_T128 = Nvfp4KernelVariant("tight_grid_t8", 16, 128)
NVFP4_GATE_T256_COL32 = Nvfp4KernelVariant("threads256_col32_t8", 32, 256)
NVFP4_DOWN_T256_COL32 = Nvfp4KernelVariant("threads256_col32_t8", 32, 256)

_STOCK_PROJ6 = DenseKernelVariant("proj6_kt1", 64, 256)
_STOCK_OPROJ = DenseKernelVariant("oproj_kt1", 64, 256, sk=4)
_STOCK_GATE = Nvfp4KernelVariant("nvfp4_gate_t8", 16, 128, tight_grid=False)
_STOCK_DOWN = Nvfp4KernelVariant("nvfp4_down_t8", 16, 128, tight_grid=False)


@dataclass(frozen=True)
class DenseNvfp4Policy:
    live_rows: int
    rows_cap: int
    logical_bucket: int
    proj6: DenseKernelVariant
    oproj: DenseKernelVariant
    gate: Nvfp4KernelVariant
    down: Nvfp4KernelVariant
    nvfp4_y_cap: int
    workspace_i32_elements: int


def _positive(*values: int) -> None:
    if any(type(v) is not int or v < 1 for v in values):
        raise ValueError("expected positive integer dimensions")


def _ceil(n, tile):
    return (n + tile - 1) // tile


def repack_panel64_to_row_major(panel_w, n: int, k: int) -> np.ndarray:
    """Inverse of col_panel64, dropping only the final panel's padding."""
    _positive(n, k)
    shape = (_ceil(n, 64), k, 64)
    w = np.asarray(panel_w)
    if w.dtype != np.int8 or w.shape not in (shape, (shape[0] * k * 64,)):
        raise ValueError(f"expected int8 panel64 weights of shape {shape} or flat equivalent")
    return np.ascontiguousarray(w.reshape(shape).transpose(0, 2, 1).reshape(-1, k)[:n])


def _proj_width(c):
    return 273 * c.n_heads + 2 * c.kv_width


def row_major_repack_bytes(config) -> int:
    """Extra INT8 weights for physical layers, sharing scales between layouts."""
    return config.n_layers * config.d_model * (_proj_width(config) + config.n_heads * config.head_dim)


def partial_workspace_i32_elements(rows_cap: int, proj_width: int, d_model: int,
                                   proj6_sk: int = 2, oproj_sk: int = 8) -> int:
    """Peak of two sequential [split, RMAX, width] partial arrays."""
    _positive(rows_cap, proj_width, d_model, proj6_sk, oproj_sk)
    return rows_cap * max(proj_width * proj6_sk, d_model * oproj_sk)


def partial_workspace_bytes(rows_cap: int, proj_width: int, d_model: int,
                            proj6_sk: int = 2, oproj_sk: int = 8) -> int:
    return 4 * partial_workspace_i32_elements(rows_cap, proj_width, d_model, proj6_sk, oproj_sk)


def _validate_rows(live_rows, rows_cap):
    _positive(live_rows, rows_cap)
    if rows_cap not in SPEC_BUCKETS or live_rows > rows_cap:
        raise ValueError("invalid physical speculative row capacity or live row count")


def safe_nvfp4_y_cap(live_rows: int, rows_cap: int = 16, tile: int = 8) -> int:
    _validate_rows(live_rows, rows_cap)
    _positive(tile)
    return min(spec_run_cap(rows_cap, tile), tile * live_rows)


def logical_bucket_for_live_rows(live_rows: int) -> int:
    _validate_rows(live_rows, 16)
    return next(size for size in LOGICAL_SUB16_BUCKETS if live_rows <= size)


def sub16_panel_tiles(live_rows: int, kt: int = 1) -> int:
    _positive(live_rows, kt)
    return max(1, _ceil(live_rows, 16 * kt))


def validate_sub16_spec_ctrl(ctrl, *, physical_rows_cap: int = 16) -> tuple[int, int, tuple[int, ...]]:
    """Return live rows, declared bucket and the dense prefix of stream counts.

    This tape requires compact streams. The general spec ABI also permits holes.
    """
    try:
        live, bucket, n = ctrl.live_rows, ctrl.bucket_rows, ctrl.n_streams
        _validate_rows(live, physical_rows_cap)
        _positive(n, bucket)
        if n > 32 or bucket not in LOGICAL_SUB16_BUCKETS + SPEC_BUCKETS or live > bucket:
            raise ValueError("invalid speculative stream extent or row bucket")
        counts = tuple(ctrl.stream_count[:n])
    except (AttributeError, TypeError, IndexError) as exc:
        raise ValueError("expected speculative control fields and stream counts") from exc
    _positive(*counts)
    if len(counts) != n or sum(counts) != live:
        raise ValueError("stream counts must partition the live rows")
    return live, bucket, counts


def select_dense_and_nvfp4_policy(live_rows: int, *, rows_cap: int = 16, proj_width: int = 8600,
                                  d_model: int = 2304, allow_row_major_repack: bool = True,
                                  opt_in_col32: bool = False) -> DenseNvfp4Policy:
    y = safe_nvfp4_y_cap(live_rows, rows_cap)
    bucket = logical_bucket_for_live_rows(live_rows)
    _positive(proj_width, d_model)
    if type(allow_row_major_repack) is not bool or type(opt_in_col32) is not bool:
        raise ValueError("kernel selection flags must be boolean")
    if live_rows <= 8:
        # At two rows the split QKV panel wins while output GEMV still wins.
        proj = PROJ6_GEMV_C8_T256 if allow_row_major_repack and live_rows == 1 else PROJ6_PANEL_SK2
        out = OPROJ_GEMV_VEC16_C4_T128 if allow_row_major_repack and live_rows <= 2 else OPROJ_PANEL_SK8
    else:
        proj, out = _STOCK_PROJ6, _STOCK_OPROJ
    if live_rows > 8:
        gate, down = _STOCK_GATE, _STOCK_DOWN
    elif opt_in_col32:
        gate, down = NVFP4_GATE_T256_COL32, NVFP4_DOWN_T256_COL32
    else:
        gate, down = NVFP4_GATE_T64_COL8, NVFP4_DOWN_TIGHT_T128
    scratch = (partial_workspace_i32_elements(rows_cap, proj_width, d_model, proj.sk, out.sk)
               if proj.uses_dynamic_length_v else 0)
    return DenseNvfp4Policy(live_rows, rows_cap, bucket, proj, out, gate, down, y, scratch)


def assert_nonzero_grids(grids: Mapping[str, tuple[int, int, int]]) -> None:
    for name, grid in grids.items():
        if not isinstance(grid, tuple) or len(grid) != 3 or any(type(v) is not int or v < 1 for v in grid):
            raise ValueError(f"invalid {name} threadgroup grid {grid!r}")


def spec_sub16_launch_grids(ctrl, config, *, physical_rows_cap: int = 16,
                            policy: DenseNvfp4Policy | None = None) -> dict[str, tuple[int, int, int]]:
    """Grid menu for a validated tape. Only launch the selected path's epilogue.

    GEMV writes final results. Split panels use combine_* in place of oproj_raw
    or a fused scale. Stock oproj uses oproj_raw. The read/mix grids assume
    the default four-row mix_up and three attention planes. Use one plane
    for sliding non-mix reads and MLP mix.
    Keep norm, final_read and rotary quantization at RMAX for inactive zero fill.
    """
    live, bucket, _ = validate_sub16_spec_ctrl(ctrl, physical_rows_cap=physical_rows_cap)
    if live > 8 and bucket != 16:
        # ms_oproj_raw infers its four-way split from the declared bucket.
        raise ValueError("stock four-way output projection requires bucket_rows=16")
    p, d = _proj_width(config), config.d_model
    selected = select_dense_and_nvfp4_policy(
        live, rows_cap=physical_rows_cap, proj_width=p, d_model=d,
        allow_row_major_repack=policy is None or policy.oproj.uses_row_major,
        opt_in_col32=policy is not None and policy.gate == NVFP4_GATE_T256_COL32)
    if policy is not None:
        gemvs = (PROJ6_GEMV_C8_T256, OPROJ_GEMV_VEC16_C4_T128)
        if live <= 8 and policy.proj6 in gemvs and policy.oproj in gemvs:
            selected = replace(selected, proj6=policy.proj6, oproj=policy.oproj, workspace_i32_elements=0)
        if policy != selected:
            raise ValueError("policy does not match the control, geometry or workspace")
    proj, out = selected.proj6, selected.oproj
    tiles = sub16_panel_tiles(live)
    if proj.uses_row_major:
        q_grid = (_ceil(p, proj.cols), live, 1)
    else:
        panels = _ceil(273 * config.n_heads, 64) + 2 * _ceil(config.kv_width, 64)
        q_grid = (panels, proj.sk, tiles) if proj.uses_dynamic_length_v else (panels, tiles, 1)
    if out.uses_row_major:
        o_grid = (_ceil(d, out.cols), live, 1)
    else:
        o_grid = (_ceil(d, out.cols), out.sk, tiles)
    vec = (_ceil(d, 256), live, 1)
    grids = {
        "proj6": q_grid, "combine_proj6": (_ceil(p, 256), live, 1),
        "oproj": o_grid, "combine_oproj": vec,
        "head_kt2": (_ceil(config.vocab_size, 64), sub16_panel_tiles(live, 2), 1),
        "gate": (_ceil(2 * config.expert_dim, selected.gate.cols), selected.nvfp4_y_cap, 1),
        "down": (_ceil(d, selected.down.cols), selected.nvfp4_y_cap, 1),
        "post_qkv": (config.n_heads + 2 * config.kv_heads, live, 1),
        "router_gemv": (_ceil(config.n_experts, 4), live, 1),
        "oproj_raw": vec, "oproj_conv_res": vec, "moe_raw": vec, "moe_conv_res": vec,
        "attn_read": (3, live, 1), "mlp_read": (1, live, 1),
        "mix_down": (8, live, 3), "mix_up": (d // 8, _ceil(live, 4), 3),
        "embed": (live, 1, 1), "rot128_quant_i8": (physical_rows_cap, 1, 1),
    }
    assert_nonzero_grids(grids)
    return grids


_DENSE_MSL = r"""
static_assert(D==2304 && A==3072 && QR==6552 && KVC==1024 && P==8600);
static_assert(RMAX%16==0 && __builtin_offsetof(Arena,codes)%16==0 &&
              __builtin_offsetof(Arena,ocodes)%16==0);

// Q, K and V have independent weights even when all three share activation 0.
inline uint w32_bank(uint c) {
    return c<QR ? 0u : (c<QR+KVC ? 1u : 2u);
}
inline uint w32_origin(uint bank) {
    return bank==0 ? 0u : QR+(bank-1)*KVC;
}
inline uint w32_plane(constant Visit &z,uint bank) {
    return z.sliding && !z.mix ? 0u : bank;
}
inline void w32_store_proj6(device Arena &a,constant Visit &z,uint r,uint c,int sum,
                            device const float *sq,device const float *sk,device const float *sv) {
    uint bank=w32_bank(c);
    float sw=(bank==0 ? sq : (bank==1 ? sk : sv))[c-w32_origin(bank)];
    a.proj[r*P+c]=bfloat(float(sum)*(a.sx[w32_plane(z,bank)*RMAX+r]*sw));
}
inline void w32_store_oproj(device Arena &a,uint r,uint c,int sum,device const float *os) {
    a.raw_vec[r*D+c]=bfloat(float(sum)*(a.osx[r]*os[c]));
}

// One SIMD group per output. Even 3072 products of (-128)*(-128) fit in int.
template<uint K,uint Vec>
inline int w32_dot(device const char *x,device const char *w,uint lane) {
    int4 acc=int4(0);
    if constexpr (Vec==4) {
        auto xp=reinterpret_cast<device const char4 *>(x);
        auto wp=reinterpret_cast<device const char4 *>(w);
        for(uint k=lane;k<K/4;k+=32) acc+=int4(xp[k])*int4(wp[k]);
    } else {
        auto xp=reinterpret_cast<device const int4 *>(x);
        auto wp=reinterpret_cast<device const int4 *>(w);
        for(uint k=lane;k<K/16;k+=32) {
            int4 xv=xp[k], wv=wp[k];
            #pragma unroll
            for(uint i=0;i<4;i++)
                acc+=int4(as_type<char4>(xv[i]))*int4(as_type<char4>(wv[i]));
        }
    }
    return simd_sum(acc.x+acc.y+acc.z+acc.w);
}

// Panel weights are padded to 64 columns per bank. Keep output tightly packed
// across the Q/K boundary by discarding the last Q panel's padding on store.
template<uint K,uint Width,uint Parts,uint KT>
inline void w32_panel_dynlen(device char *x,device const char *w,device int *tmp,
                             uint base,uint n,uint dst,uint3 g,uint live) {
    constexpr uint piece=K/Parts;
    uint k0=g.y*piece;
    auto wp=const_cast<device int8_t *>(reinterpret_cast<device const int8_t *>(w));
    auto right=tensor(wp+ulong(base)*K+64ul*k0,dextents<int,2>{64,int(piece)},array<int,2>{1,64});
    constexpr auto desc=matmul2d_descriptor(16,64,dynamic_length_v<int>,false,false,false);
    matmul2d<desc,execution_simdgroups<8>> op;
    #pragma unroll
    for(uint t=0;t<KT;t++) {
        uint row_base=(g.z*KT+t)*16;
        if(row_base>=live) return;
        auto xp=reinterpret_cast<device int8_t *>(x)+ulong(row_base)*K+k0;
        auto left=tensor(xp,dextents<int,2>{int(piece),16},array<int,2>{1,K});
        auto acc=op.template get_destination_cooperative_tensor<decltype(left),decltype(right),int32_t>();
        op.run(left,right,acc);
        #pragma unroll
        for(int j=0;j<acc.get_capacity();j++) if(acc.is_valid_element(j)) {
            auto idx=acc.get_multidimensional_index(j);
            uint r=row_base+idx[1], col=base+idx[0];
            if(r<live && col<n) tmp[(ulong(g.y)*RMAX+r)*Width+dst+col]=acc[j];
        }
    }
}

template<uint Width,uint Parts>
inline int w32_combine(device const int *tmp,uint r,uint c) {
    int sum=0;
    #pragma unroll
    for(uint part=0;part<Parts;part++) sum+=tmp[(ulong(part)*RMAX+r)*Width+c];
    return sum;
}
"""


def dense_msl(*, proj6_sk: int = 2, oproj_sk: int = 8, kt: int = 1, audit: bool = False) -> str:
    """Append to spec_source. All bindings start with control and arena.

    GEMVs take 16-byte aligned row-major [N,K] int8 weights, with buffers (Visit,wq,sq,wk,sk,wv,sv)
    or (w,os). Audit builds append tmp for the raw int32 dots [RMAX,width].
    Panels use col_panel64 weights and take (Visit,wq,wk,wv,tmp) or (w,tmp).
    Combiners take (Visit,sq,sk,sv,tmp) or (os,tmp). The panel and combiner
    share int32 tmp [parts,RMAX,width] across a device buffer barrier.

    GEMVs dispatch (ceil(width/cols), live, 1) groups of cols*32 threads.
    Panels use (135 or 36, parts, ceil(live/(16*kt))) groups of 256 threads.
    Combiners use (ceil(width/256), live, 1) groups of 256 threads.
    """
    for name, parts, k in (("proj6_sk", proj6_sk, 2304), ("oproj_sk", oproj_sk, 3072)):
        if type(parts) is not int or parts < 1 or k % (32 * parts):
            raise ValueError(f"{name} must divide {k} into equal multiples of 32")
    if type(kt) is not int or kt not in (1, 2):
        raise ValueError("kt must be 1 or 2")
    if type(audit) is not bool:
        raise ValueError("audit must be boolean")

    code = [_DENSE_MSL]
    proj_arg = ",device int *tmp [[buffer(9)]]" if audit else ""
    out_arg = ",device int *tmp [[buffer(4)]]" if audit else ""
    for tag, vec, cols in (("char4_c8_t256", 4, 8), ("int4_vec16_c4_t128", 16, 4)):
        code.append(f"""
kernel void w32_proj6_gemv_{tag}(LAYER,I8(wq,3),FP(sq,4),I8(wk,5),FP(sk,6),
                                 I8(wv,7),FP(sv,8){proj_arg},GRID) {{
    LIVE;
    LANES;
    uint c=g.x*{cols}+warp;
    if(c>=P) return;
    uint bank=w32_bank(c), plane=w32_plane(z,bank);
    auto w=bank==0 ? wq : (bank==1 ? wk : wv);
    int sum=w32_dot<D,{vec}>(a.codes+(plane*RMAX+r)*D,w+(c-w32_origin(bank))*D,lane);
    if(!lane) {{
        {"tmp[r*P+c]=sum;" if audit else ""}
        w32_store_proj6(a,z,r,c,sum,sq,sk,sv);
    }}
}}
kernel void w32_oproj_gemv_{tag}(BASE,I8(w,2),FP(os,3){out_arg},GRID) {{
    LIVE;
    LANES;
    uint c=g.x*{cols}+warp;
    if(c>=D) return;
    int sum=w32_dot<A,{vec}>(a.ocodes+r*A,w+c*A,lane);
    if(!lane) {{
        {"tmp[r*D+c]=sum;" if audit else ""}
        w32_store_oproj(a,r,c,sum,os);
    }}
}}
""")
    code.append(f"""
kernel void w32_proj6_panel_sk{proj6_sk}(LAYER,I8(wq,3),I8(wk,4),I8(wv,5),
                                        device int *tmp [[buffer(6)]],GRID) {{
    constexpr uint qt=(QR+63)/64;
    uint bank=g.x<qt ? 0u : 1u+(g.x-qt)/(KVC/64);
    uint base=(bank==0 ? g.x : (g.x-qt)%(KVC/64))*64;
    auto x=a.codes+w32_plane(z,bank)*RMAX*D;
    auto w=bank==0 ? wq : (bank==1 ? wk : wv);
    w32_panel_dynlen<D,P,{proj6_sk},{kt}>(x,w,tmp,base,bank==0 ? QR : KVC,w32_origin(bank),g,ctl.live);
}}
kernel void w32_oproj_panel_sk{oproj_sk}(BASE,I8(w,2),device int *tmp [[buffer(3)]],GRID) {{
    w32_panel_dynlen<A,D,{oproj_sk},{kt}>(a.ocodes,w,tmp,g.x*64,D,0,g,ctl.live);
}}
kernel void w32_combine_proj6_sk{proj6_sk}(LAYER,FP(sq,3),FP(sk,4),FP(sv,5),
                                          device const int *tmp [[buffer(6)]],GRID) {{
    LIVE;
    uint c=g.x*256+tid;
    if(c<P) w32_store_proj6(a,z,r,c,w32_combine<P,{proj6_sk}>(tmp,r,c),sq,sk,sv);
}}
kernel void w32_combine_oproj_sk{oproj_sk}(BASE,FP(os,2),device const int *tmp [[buffer(3)]],GRID) {{
    LIVE;
    uint c=g.x*256+tid;
    if(c<D) w32_store_oproj(a,r,c,w32_combine<D,{oproj_sk}>(tmp,r,c),os);
}}
""")
    return "".join(code)


def nvfp4_msl(threads: int | None = None, *, opt_in_col32: bool = False) -> str:
    """Specialize the stock tile-8 loop. A thread override emits both roles."""
    if type(opt_in_col32) is not bool:
        raise ValueError("opt_in_col32 must be boolean")
    if threads is not None and (type(threads) is not int or threads not in (64, 128, 256)):
        raise ValueError("expected 64, 128 or 256 expert threads")

    begin = "template<bool Gate>\ninline void nvfp4("
    end = "template<bool Gate>\ninline void mxfp8("
    col = "    uint col=Gate ? g.x*8+warp*2+(sub&1) : g.x*16+warp*4+sub;\n"
    if _EXPERTS.count(begin) != 1 or _EXPERTS.count(end) != 1:
        raise RuntimeError("stock NVFP4 loop boundaries changed")
    body = _EXPERTS.split(begin, 1)[1].partition(end)[0]
    if body.count(col) != 1 or not body.rstrip().endswith("}"):
        raise RuntimeError("stock NVFP4 column calculation changed")
    # Rewrite the whole expression once. A second numeric substitution can
    # silently change the gate stride when it equals the old down stride.
    body = body.replace(col, """    constexpr uint Warps = Threads / 32;
    uint col = Gate ? g.x*(2*Warps) + warp*2 + (sub&1) : g.x*(4*Warps) + warp*4 + sub;
""", 1)
    if "g.x*32+" in body:
        raise RuntimeError("unexpected literal NVFP4 column stride")
    code = ["\ntemplate<bool Gate, uint Threads>\ninline void w32_nvfp4(", body]
    variants = [(True, 64), (False, 128)]
    if threads is not None:
        variants = [(True, threads), (False, threads)]
    elif opt_in_col32:
        variants.extend(((True, 256), (False, 256)))
    for gate, size in variants:
        role = "gate" if gate else "down"
        tag = "tight_t128" if not gate and size == 128 else f"t{size}_col{size // 8}"
        code.append(f"""
kernel void w32_nvfp4_{role}_{tag}(EXPERT) {{
    w32_nvfp4<{str(gate).lower()},{size}>(a,z,w,scales,outer,g,tid);
}}
""")
    return "".join(code)


def generate_gemv_sk_nvfp4_msl(*, proj6_sk: int = 2, oproj_sk: int = 8, kt: int = 1,
                               audit: bool = False, opt_in_col32: bool = False) -> str:
    """Return a collision-free extension block for the stock speculative MSL."""
    return (dense_msl(proj6_sk=proj6_sk, oproj_sk=oproj_sk, kt=kt, audit=audit)
            + nvfp4_msl(opt_in_col32=opt_in_col32))
