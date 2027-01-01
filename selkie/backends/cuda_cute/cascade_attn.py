"""Split shared-prefix attention. Layout Q[B,M,H,D], prefix[P,KV,D],
suffix[B,S,KV,D], partial[KV,split,B*M*G,D+2], output[B,M,H,D].

The last active_m[b] suffix entries are candidates when a tree is supplied.
Bit j selects candidate j (including self), intersected with j <= query.
Without a tree all suffix entries are committed history. Lengths are int32.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from hashlib import sha256
import json
import math
from string import Template
from typing import TYPE_CHECKING

from selkie.dsl import SharedPrefixAttnTile
from .kernel_utils import BF16_MMA

if TYPE_CHECKING:
    from selkie.lower.prefix_tree import PrefixTreeControlIO, PrefixTreePlan


def _positive(*values):
    if any(type(v) is not int or v <= 0 for v in values):
        raise ValueError("expected positive integer dimensions")


def validate_cascade_tile(tile: SharedPrefixAttnTile, *, arch: str, head_dim: int,
                          batch: int, verify_m: int) -> None:
    if arch not in ("sm80", "sm89", "sm90", "sm100", "sm103", "sm_80", "sm_89", "sm_90", "sm_100", "sm_103"):
        raise ValueError("unsupported architecture")
    _positive(head_dim, batch, verify_m, tile.prefix_kv_splits, tile.kv_tile)
    if (not isinstance(tile, SharedPrefixAttnTile) or tile.prefix_kv_splits > 32
            or tile.partial_accum_dtype != "f32" or head_dim % 32 or head_dim > 256
            or verify_m > 16 or batch > 65535):
        raise ValueError("invalid cascade geometry or partial dtype")
    if tile.suffix_mode == "fallback":
        return
    if (tile.suffix_mode != "stream_grouped_cascade" or tile.shared_only
            or not tile.require_positive_prefix_span):
        raise ValueError("cascade requires a shared prefix and private suffix")


_NAMES = ("selkie_cascade_prefix_pass1", "selkie_cascade_suffix_merge_pass2",
          "selkie_cascade_single_pass_baseline")


def lower_shared_prefix_attn_tile(tile: SharedPrefixAttnTile, *, arch: str, n_heads: int,
                                 kv_heads: int, head_dim: int, max_prefix_len: int,
                                 max_suffix_len: int, max_batch: int, max_verify_m: int) -> dict:
    validate_cascade_tile(tile, arch=arch, head_dim=head_dim, batch=max_batch, verify_m=max_verify_m)
    _positive(n_heads, kv_heads)
    if n_heads % kv_heads or any(type(x) is not int or not 0 <= x < 2**30
                                for x in (max_prefix_len, max_suffix_len)):
        raise ValueError("invalid GQA or context bounds")
    rows = max_batch * max_verify_m * (n_heads // kv_heads)
    sk = tile.prefix_kv_splits
    macro = 64 if head_dim <= 128 else 32
    if rows > macro * 65535:
        raise ValueError("query grid exceeds CUDA z limit")
    fallback = tile.suffix_mode == "fallback"
    grids = [(kv_heads, sk, (rows + macro - 1) // macro), (kv_heads, max_batch, 1),
             (kv_heads, max_batch, 1)]
    shape = (kv_heads, sk, rows, head_dim + 2)
    return dict(descriptor=asdict(tile), arch=arch, fallback=fallback,
                route=tile.fallback_kernel_family if fallback else tile.suffix_mode,
                max_prefix_len=max_prefix_len, max_suffix_len=max_suffix_len,
                partial_shape=None if fallback else shape,
                partial_bytes=0 if fallback else 4 * math.prod(shape),
                q_macro=macro, kv_tile=min(tile.kv_tile, 6144 // head_dim),
                kernels=[] if fallback else [
                    dict(name=name, grid=grid, block=(128, 1, 1), inputs="bf16",
                         fp32_entry=name + "_f32", output="f32")
                    for name, grid in zip(_NAMES, grids)])


def select_prefix_bound_splits(prefix_len: int, kv_heads: int, batch: int, *,
                                target_ctas: int = 128, min_long_sk: int = 16,
                                max_sk: int = 32, long_prefix_threshold: int = 16384) -> int:
    """Size the split grid for the committed prefix."""
    _positive(kv_heads, batch, target_ctas, min_long_sk, max_sk, long_prefix_threshold)
    if type(prefix_len) is not int or prefix_len < 0 or not min_long_sk <= max_sk <= 32:
        raise ValueError("invalid prefix length or split range")
    floor = min_long_sk if prefix_len >= long_prefix_threshold else 1
    return min(max_sk, max(floor, math.ceil(target_ctas / (kv_heads * batch))))


def lower_prefix_bound_cascade(*, arch: str, n_heads: int, kv_heads: int, head_dim: int,
                               committed_prefix_len: int, tail_and_cand_len: int,
                               max_batch: int, max_verify_m: int,
                               prefix_kv_splits: int | None = None, kv_tile: int = 64,
                               strict_active_m: bool = True) -> dict:
    """Bind shared committed KV to pass 0 and private tail plus candidates to pass 1."""
    sk = prefix_kv_splits
    if sk is None:
        sk = select_prefix_bound_splits(committed_prefix_len, kv_heads, max_batch)
    tile = SharedPrefixAttnTile("cascade", shared_only=False, kv_tile=kv_tile,
                                prefix_kv_splits=sk, suffix_mode="stream_grouped_cascade")
    dims = dict(n_heads=n_heads, kv_heads=kv_heads, head_dim=head_dim)
    desc = lower_shared_prefix_attn_tile(
        tile, arch=arch, **dims, max_prefix_len=committed_prefix_len,
        max_suffix_len=tail_and_cand_len, max_batch=max_batch, max_verify_m=max_verify_m)
    desc["kernels"] = desc["kernels"][:2]
    for kernel in desc["kernels"]:
        kernel["name"] += "_active_m"
        kernel["fp32_entry"] = kernel["name"] + "_f32"
    source = emit_cascade_prefix_attn_source(
        arch, **dims, prefix_kv_splits=sk, q_macro=desc["q_macro"], kv_tile=kv_tile,
        strict_active_m=strict_active_m)
    desc.update(prefix_kv_splits=sk, source=source,
                source_key="cascade-bound:" + sha256((arch + source).encode()).hexdigest())
    return desc


def lower_prefix_tree_plan(plan: PrefixTreePlan | None, *, arch: str,
                           control_io: PrefixTreeControlIO | None = None, kv_tile: int = 64,
                           abi: int | None = None, input_dtype: str | None = None,
                           q_dtype: str | None = None, output_dtype: str = "fp32",
                           exact_pv: bool | None = None, fast_p2: bool = True,
                           sanitize_poison: bool | None = None, strict_active_m: bool = False) -> dict:
    """Bind a verified visit. The kernel slen includes candidates, S is the physical stride.

    Windowed kernels also take the int32 positions[B,M] after tree.
    The returned kernels use the active_m ABI. A disabled visit contributes no
    keys to a caller's descriptor. The legacy tile lowering remains independent.
    """
    if abi is not None and abi not in (2, 3):
        raise ValueError("unsupported cascade ABI")
    if (abi == 3 or getattr(plan, "abi_version", 2) >= 3 or input_dtype is not None
            or q_dtype is not None or output_dtype != "fp32" or exact_pv is not None
            or sanitize_poison is not None or not fast_p2):
        if strict_active_m:
            raise ValueError("strict_active_m is only supported on cascade v2 or prefix-bound lowering")
        from .cascade_v3 import lower_prefix_tree_plan_v3
        return lower_prefix_tree_plan_v3(
            plan, arch=arch, control_io=control_io, kv_tile=kv_tile,
            input_dtype="bf16" if input_dtype is None else input_dtype, q_dtype=q_dtype,
            output_dtype=output_dtype, exact_pv=True if exact_pv is None else exact_pv,
            fast_p2=fast_p2, sanitize_poison=True if sanitize_poison is None else sanitize_poison)
    if plan is None:
        if control_io is not None:
            raise ValueError("controls require a prefix tree plan")
        return {}
    from selkie.lower.prefix_tree import (
        FLAT_FALLBACK, SINGLE_CTA_TREE, _layout, attach_control_io, verify,
    )

    if control_io is not None:
        plan = replace(plan, control_io=control_io)
    verify(plan)
    fallback = plan.mode == FLAT_FALLBACK
    tile = SharedPrefixAttnTile("cascade", shared_only=False, kv_tile=kv_tile,
                                prefix_kv_splits=plan.splits,
                                suffix_mode="fallback" if fallback else "stream_grouped_cascade")
    dims = dict(n_heads=plan.n_heads, kv_heads=plan.kv_heads, head_dim=plan.head_dim)
    desc = lower_shared_prefix_attn_tile(
        tile, arch=arch, **dims, max_prefix_len=plan.prefix,
        max_suffix_len=plan.suffix_len + plan.bucket_m, max_batch=plan.batch_size,
        max_verify_m=plan.bucket_m)
    if plan.elem_bytes not in (2, 4) or plan.canon_lo >= 2**30:
        raise ValueError("unsupported element size or canonical offset")
    ctrl = plan.control_io
    desc = attach_control_io(desc, ctrl)
    if ctrl is not None:
        desc["slen"] = tuple(s + m for s, m in zip(ctrl.slen_committed, ctrl.active_m))
    topology = asdict(plan)
    del topology["control_io"]
    desc["tree_plan"] = topology
    desc["route"] = plan.mode
    if fallback:
        return desc
    if plan.mode == SINGLE_CTA_TREE:
        desc.update(kernels=desc["kernels"][2:], partial_shape=None, partial_bytes=0)
    else:
        desc["kernels"] = desc["kernels"][:2]
    for kernel in desc["kernels"]:
        kernel["name"] += "_active_m"
        kernel["fp32_entry"] = kernel["name"] + "_f32"
    if plan.window is not None:
        rows = _layout(plan.parents, plan.streams, plan.positions, plan.batch_size, plan.bucket_m,
                       plan.prefix, plan.suffix_len, ctrl)
        desc["positions"] = tuple(row[m][0] if m < len(row) else 0
                                  for row in rows for m in range(plan.bucket_m))
    source = emit_cascade_prefix_attn_source(
        arch, **dims, prefix_kv_splits=plan.splits, q_macro=plan.q_macro, kv_tile=kv_tile,
        window=plan.window, positions=desc.get("positions", ()), strict_active_m=strict_active_m)
    # Dynamic control values may change between launches of the same binary.
    static = {k: v for k, v in topology.items() if k != "positions"}
    binding = json.dumps([arch, static, desc["descriptor"]], sort_keys=True)
    desc["source_key"] = "cascade-v2:" + sha256((binding + source).encode()).hexdigest()
    desc["source"] = source
    return desc


def cascade_prefix_attn_reference(q, prefix_k, prefix_v, suffix_k, suffix_v, *,
                                  prefix_len=None, suffix_len=None, canon_lo=0,
                                  ancestors=None, prefix_kv_splits=1, kv_heads=None, active_m=None):
    """Independent double-precision oracle. Accept nested sequences, including empty KV."""
    _positive(prefix_kv_splits)
    if prefix_kv_splits > 32 or canon_lo < 0:
        raise ValueError("invalid split count or canonical lower bound")
    h, d = len(q[0][0]), len(q[0][0][0])
    kv = kv_heads or next((len(seq[0]) for seq in (prefix_k, *suffix_k) if len(seq)), h)
    _positive(h, d, kv)
    if h % kv:
        raise ValueError("invalid head grouping")

    def length(value, b, cap):
        n = cap if value is None else int(value[b] if hasattr(value, '__len__') else value)
        if not 0 <= n <= cap:
            raise ValueError("invalid live length")
        return n

    def stream(b, rows):
        p = length(prefix_len, b, len(prefix_k))
        s = length(suffix_len, b, len(suffix_k[b]))
        live = length(active_m, b, len(rows))
        tree = max(0, s - live) if ancestors is not None else s
        span = max(0, p - canon_lo)
        cuts = [canon_lo + span*i//prefix_kv_splits for i in range(prefix_kv_splits + 1)]

        def attend(m, head, query):
            if m >= live:
                return [0.] * d
            group = head // (h // kv)
            peak, mass, acc = -math.inf, 0., [0.] * d
            vector = [float(x)/math.sqrt(d) for x in query]
            bits = int(ancestors[b][m]) if ancestors is not None else 0
            for i, start in enumerate(cuts):
                private = i == prefix_kv_splits
                keys, vals = (suffix_k[b], suffix_v[b]) if private else (prefix_k, prefix_v)
                indices = range(s) if private else range(start, cuts[i+1])
                pairs = [(sum(x*float(y) for x,y in zip(vector,keys[j][group])), vals[j][group])
                         for j in indices if not private or j < tree or
                         (j-tree <= m and bits & (1 << (j-tree)))]
                if not pairs:
                    continue
                top = max(peak, max(x for x, _ in pairs))
                if top == -math.inf:
                    continue
                scale = math.exp(peak - top) if mass else 0.
                mass *= scale
                acc = [x * scale for x in acc]
                for score, value in pairs:
                    w = math.exp(score - top)
                    mass += w
                    for j in range(d):
                        acc[j] += w * float(value[j])
                peak = top
            return [x / mass for x in acc] if mass else acc
        return [[attend(m, head, x) for head, x in enumerate(row)] for m, row in enumerate(rows)]
    return [stream(b, rows) for b, rows in enumerate(q)]


def emit_cascade_prefix_attn_source(arch: str, *, n_heads: int, kv_heads: int, head_dim: int,
                                    prefix_kv_splits: int, q_macro: int = 64, kv_tile: int = 64,
                                    block_threads: int = 128, window: int | None = None,
                                    positions: tuple[int, ...] = (), strict_active_m: bool = False) -> str:
    """Insert active_m after slen and, only for sliding windows, positions after tree.

    The legacy positions keyword is validated but never specializes the source.
    """
    _positive(q_macro, kv_tile, block_threads)
    tile = SharedPrefixAttnTile("cascade", shared_only=False, kv_tile=kv_tile,
                                prefix_kv_splits=prefix_kv_splits, suffix_mode="stream_grouped_cascade")
    info = lower_shared_prefix_attn_tile(tile, arch=arch, n_heads=n_heads, kv_heads=kv_heads,
                                        head_dim=head_dim, max_prefix_len=0, max_suffix_len=0,
                                        max_batch=1, max_verify_m=1)
    if block_threads % 32 or block_threads > 1024 or q_macro % (block_threads//32):
        raise ValueError("each warp needs an integral number of query rows")
    if window is None and positions:
        raise ValueError("positions require a sliding window")
    if window is not None:
        _positive(window)
        if window >= 2**30 or any(type(p) is not int or not 0 <= p < 2**30 for p in positions):
            raise ValueError("invalid sliding window or positions")
    defines = f"""
constexpr int H={n_heads}, KV={kv_heads}, D={head_dim}, SK={prefix_kv_splits};
constexpr int Q={q_macro}, T={info['kv_tile']}, W={block_threads//32};
constexpr int WINDOW={window or 0};
"""
    pos_arg = "const int* positions, " if window else ""
    pos = "positions" if window else "nullptr"
    entries = []
    for i, name in enumerate(_NAMES):
        for dtype, suffix in (("unsigned short", ""), ("float", "_f32")):
            engine = ("tensor_cascade" if not suffix and head_dim in (64,128)
                      and q_macro == block_threads//2 and block_threads <= 128 and kv_tile >= 16
                      else "cascade")
            for tag, arg, live in (("", "", "nullptr"),
                                   ("_active_m", "const int* active_m, ", "active_m")):
                entries.append(f"""
extern "C" __global__ void {name}{tag}{suffix}(
    const {dtype}* q, const {dtype}* pk, const {dtype}* pv,
    const {dtype}* sk, const {dtype}* sv, const int* plen, const int* slen,
    {arg}const unsigned* tree, {pos_arg}float* partial, float* out, int B, int M, int P, int S, int lo) {{
    {engine}<{i}>(q,pk,pv,sk,sv,plen,slen,{live},tree,partial,out,B,M,P,S,lo,{pos});
}}
""")
    source = _SOURCE.substitute(
        tree_guard="" if strict_active_m else "tree && ",
        scalar_live="bool r_live = z/G%M < live_count(tree,active_m,z/(M*G),M);\n            " if strict_active_m else "",
        scalar_header=("p[0]=!r_live ? 0.f : (mass[r]>0 ? peak[r] : __uint_as_float(0xff800000u));p[1]=r_live ? mass[r] : 0.f;"
                       if strict_active_m else "p[0]=mass[r]>0 ? peak[r] : __uint_as_float(0xff800000u);p[1]=mass[r];"),
        scalar_guard="r_live && " if strict_active_m else "")
    tensor = _TENSOR.substitute(
        load=_LIVE_QUERY if strict_active_m else
        "copy16(queries+sector(r,i%L),z<end ? q+offset : q,z<end);",
        header=_LIVE_HEADER if strict_active_m else
        "dst[0]=mass[r]>0 ? peak[r] : empty; dst[1]=mass[r];",
        guard="candidate[r]>=0 && " if strict_active_m else "")
    return defines + source + BF16_MMA + tensor + ''.join(entries)


_SOURCE = Template(r"""
// Header-free for NVRTC. BF16 is represented by its high 16 IEEE bits.
using Index = unsigned long long;
constexpr int G=H/KV, C=D/32;
__device__ inline float read_scalar(unsigned short x) { return __uint_as_float(unsigned(x)<<16); }
__device__ inline float read_scalar(float x) { return x; }

__device__ inline int live_count(const unsigned* tree,const int* active_m,int stream,int M) {
    return ${tree_guard}active_m ? min(M,max(0,active_m[stream])) : M;
}

// First visible key relative to the start of committed suffix history.
// Candidate positions can coincide on different branches.
__device__ inline int window_left(const int* positions,int m,int b,int M,int live,int history,unsigned& bits) {
    if constexpr(WINDOW==0) return -0x40000000;
    int base=b*M, origin=positions[base];
    for(int j=1;j<live;j++) origin=min(origin,positions[base+j]);
    int first=positions[base+m]+1-WINDOW;
    for(int j=0;j<live;j++) if(positions[base+j]<first) bits&=~(1u<<j);
    return history+first-origin;
}

template<int Pass, class X>
__device__ void cascade(const X* q,const X* pk,const X* pv,const X* sk,const X* sv,
        const int* plen,const int* slen,const int* active_m,const unsigned* tree,float* partial,float* out,
        int B,int M,int P,int S,int lo,const int* positions) {
    // Consecutive lanes access consecutive 32-bit shared banks.
    __shared__ __align__(8) float keys[T*D], vals[T*D];
    constexpr int R = Pass==0 ? Q/W : (4*G+W-1)/W;
    int lane=threadIdx.x%32, warp=threadIdx.x/32, kv=blockIdx.x;
    int split=Pass==0 ? blockIdx.y : 0, stream=Pass==0 ? 0 : blockIdx.y;
    int rows=B*M*G, count=Pass==0 ? Q : M*G;
    if (stream>=B || kv>=KV || M<1 || M>16) return;
    if (WINDOW && (!positions || B*M<=0)) return;
    lo=min(P,max(0,lo));
    int left=Pass==0 ? lo+Index(P-lo)*split/SK : lo;
    int right=Pass==0 ? lo+Index(P-lo)*(split+1)/SK : min(P,max(0,plen[stream]));
    for(int first=0; first<count; first+=W*R) {
        float query[R][C], acc[R][C]={}, peak[R], mass[R]={};
        int end[R], row[R], lower[R]={};
        unsigned bits[R]={};
        #pragma unroll
        for(int r=0;r<R;r++) {
            int j=first+warp+r*W;
            int z=(Pass==0 ? blockIdx.z*Q : stream*M*G)+j;
            row[r]=(j<count && z<rows) ? z : -1;
            int b=z/(M*G);
            bool live_row=row[r]>=0 && z/G%M<live_count(tree,active_m,b,M);
            end[r]=live_row ? min(P,plen[b]) : 0;
            if(Pass!=0 && tree && live_row) bits[r]=tree[z/G];
            if(WINDOW && live_row) {
                int live=live_count(tree,active_m,b,M);
                int hist=max(0,min(S,slen[b])-(tree ? live : 0));
                lower[r]=window_left(positions,z/G%M,b,M,live,hist,bits[r]);
                if(lower[r]>=0) end[r]=0;
                // The prefix-only pass can compare absolute bounds in the hot loop.
                // The single-pass kernel still needs a suffix-relative offset.
                if constexpr(Pass==0) lower[r]+=end[r];
            }
            Index base=(Index(z/G)*H+kv*G+z%G)*D+lane;
            peak[r]=__uint_as_float(0xff800000u);
            #pragma unroll
            for(int c=0;c<C;c++) query[r][c]=live_row ? read_scalar(q[base+c*32]) : 0.f;
            if(Pass==1 && live_row && end[r]>lo) {
                for(int s=0;s<SK;s++) {
                    const float* p=partial+((Index(kv)*SK+s)*rows+z)*(D+2);
                    float l_part=p[1];
                    if (l_part > 0.0f) {
                        float next=fmaxf(peak[r],p[0]);
                        float a=__expf(peak[r]-next), w=__expf(p[0]-next);
                        mass[r]=mass[r]*a+w*l_part;
                        peak[r]=next;
                        #pragma unroll
                        for(int c=0;c<C;c++) acc[r][c]=fmaf(w,p[2+lane+c*32],a*acc[r][c]);
                    }
                }
            }
        }
        for(int phase=Pass==1;phase<=(Pass!=0);phase++) {
            int limit=phase ? max(0,min(S,slen[stream])) : right;
            int live=live_count(tree,active_m,stream,M);
            int history=tree ? max(0,limit-live) : limit;
            const X* k=phase ? sk : pk;
            const X* v=phase ? sv : pv;
            for(int start=phase?0:left;start<limit;start+=T) {
                int n=min(T,limit-start);
                __syncthreads();
                // Load adjacent BF16 pairs with one 32-bit transaction per lane.
                constexpr int V=sizeof(X)==2 ? 2 : 1;
                for(int i=threadIdx.x*V;i<n*D;i+=blockDim.x*V) {
                    Index base=((Index(phase?stream:0)*S+start+i/D)*KV+kv)*D+i%D;
                    if constexpr(V==2) {
                        unsigned a=*reinterpret_cast<const unsigned*>(k+base);
                        unsigned b=*reinterpret_cast<const unsigned*>(v+base);
                        *reinterpret_cast<float2*>(keys+i)=make_float2(
                            __uint_as_float(a<<16),__uint_as_float(a&0xffff0000u));
                        *reinterpret_cast<float2*>(vals+i)=make_float2(
                            __uint_as_float(b<<16),__uint_as_float(b&0xffff0000u));
                    } else { keys[i]=k[base]; vals[i]=v[base]; }
                }
                __syncthreads();
                for(int i=0;i<n;i++) {
                    int j=start+i;
                    #pragma unroll
                    for(int r=0;r<R;r++) {
                        int z=row[r];
                        if(z<0 || (!phase && j>=end[r])) continue;
                        if(phase && z/G%M>=live) continue;
                        int u=j-history;
                        if(phase && u>=0 && !(u<live && u<=z/G%M && (bits[r]&(1u<<u)))) continue;
                        if(WINDOW && (phase ? u<0 && j<lower[r]
                                           : (Pass==0 ? j : j-end[r])<lower[r])) continue;
                        float x=0.f;
                        #pragma unroll
                        for(int c=0;c<C;c++) x=fmaf(query[r][c],keys[i*D+c*32+lane],x);
                        #pragma unroll
                        for(int d=16;d;d/=2) x+=__shfl_xor_sync(0xffffffff,x,d);
                        x*=rsqrtf(float(D));
                        float next=fmaxf(peak[r],x);
                        const float empty=__uint_as_float(0xff800000u);
                        float a=mass[r]>0.f ? __expf(peak[r]-next) : 0.f;
                        float w=(x==empty || next==empty) ? 0.f : __expf(x-next);
                        mass[r]=mass[r]*a+w;
                        peak[r]=next;
                        #pragma unroll
                        for(int c=0;c<C;c++) acc[r][c]=fmaf(w,vals[i*D+c*32+lane],a*acc[r][c]);
                    }
                }
            }
        }
        #pragma unroll
        for(int r=0;r<R;r++) {
            int z=row[r];
            if(z<0) continue;
            ${scalar_live}if(Pass==0) {
                float* p=partial+((Index(kv)*SK+split)*rows+z)*(D+2);
                if(!lane){${scalar_header}}
                #pragma unroll
                for(int c=0;c<C;c++) p[2+lane+c*32]=${scalar_guard}mass[r]>0 ? acc[r][c] : 0.f;
            } else {
                Index base=(Index(z/G)*H+kv*G+z%G)*D+lane;
                #pragma unroll
                for(int c=0;c<C;c++) out[base+c*32]=${scalar_guard}mass[r]>0 ? acc[r][c]/mass[r] : 0.f;
            }
        }
    }
}
""")


_LIVE_QUERY = """bool q_live = z<end && (z/G%M) < live_count(tree,active_m,z/(M*G),M);
            copy16(queries+sector(r,i%L), q_live ? q+offset : q, q_live);"""
_LIVE_HEADER = """dst[0]=candidate[r]<0 ? 0.f : (mass[r]>0 ? peak[r] : empty);
                    dst[1]=candidate[r]<0 ? 0.f : mass[r];"""


_TENSOR = Template(r"""
// [16,D] BF16 panels. Swizzle 16-byte sectors within 128-byte lines.
// Lane groups of four own two output rows (g,g+8), two columns per octet.
using BF = unsigned short;
constexpr int L=D/8;
__device__ __forceinline__ int sector(int row,int col) {
    return row*D+8*(col^(row&7));
}
__device__ __forceinline__ float quad_max(float x) {
    x=fmaxf(x,__shfl_xor_sync(~0u,x,1));
    return fmaxf(x,__shfl_xor_sync(~0u,x,2));
}
__device__ __forceinline__ float quad_sum(float x) {
    x+=__shfl_xor_sync(~0u,x,1);
    return x+__shfl_xor_sync(~0u,x,2);
}

template<int Pass>
__device__ __forceinline__ void tensor_cascade(const BF* q,const BF* pk,const BF* pv,
        const BF* sk,const BF* sv,const int* plen,const int* slen,const int* active_m,const unsigned* tree,
        float* partial,float* out,int B,int M,int P,int S,int lo,const int* positions) {
    // Private CTAs share a single query tile. Stripe the output
    // dimension across warps so the suffix needs only 16 accumulators.
    constexpr int stripes=Pass!=0 && D==128 && W==4 ? 4 : 1;
    constexpr int R=16*W/stripes, F=L/stripes;
    __shared__ __align__(16) BF queries[R*D], keys[2][16*D], vals[2][16*D];
    __shared__ unsigned bad_kv[16];
    int tid=threadIdx.x, warp=tid/32/stripes, lane=tid%32, g=lane/4, j=lane%4;
    int kv=blockIdx.x, split=Pass==0 ? blockIdx.y : 0, stream=Pass==0 ? 0 : blockIdx.y;
    if(stream>=B || kv>=KV || M<1 || M>16) return;
    if(WINDOW && (!positions || B*M<=0)) return;
    int rows=B*M*G, base=Pass==0 ? blockIdx.z*Q : stream*M*G;
    int end=Pass==0 ? min(base+Q,rows) : base+M*G;
    lo=min(P,max(0,lo));
    int left=Pass==0 ? lo+Index(P-lo)*split/SK : lo;
    int right=Pass==0 ? lo+Index(P-lo)*(split+1)/SK : min(P,max(0,plen[stream]));
    const float empty=__uint_as_float(0xff800000u);
    int f0=(tid/32%stripes)*F;
    constexpr int stride=R;
    for(int first=base;first<end;first+=stride) {
        for(int i=tid;i<stride*L;i+=blockDim.x) {
            int r=i/L, z=first+r;
            Index offset=(Index(z/G)*H+kv*G+z%G)*D+(i%L)*8;
            $load
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        int z0=first+warp*16+g;
        int stop[2], candidate[2], lower[2]={};
        unsigned bits[2];
        bool poison[2]={};
        float peak[2]={empty,empty},mass[2]={},acc[F][4]={};
        #pragma unroll
        for(int r=0;r<2;r++) {
            int z=z0+8*r;
            int b=z/(M*G);
            bool live_row=z<end && z/G%M<live_count(tree,active_m,b,M);
            stop[r]=live_row ? min(P,plen[b]) : 0;
            candidate[r]=live_row ? z/G%M : -1;
            bits[r]=Pass!=0 && tree && live_row ? tree[z/G] : 0u;
            if(WINDOW && live_row) {
                int live=live_count(tree,active_m,b,M);
                int hist=max(0,min(S,slen[b])-(tree ? live : 0));
                lower[r]=window_left(positions,candidate[r],b,M,live,hist,bits[r]);
                if(lower[r]>=0) stop[r]=0;
            }
            if constexpr(Pass==1) {
                if(live_row && stop[r]>lo) {
                    #pragma unroll 1
                    for(int s=0;s<SK;s++) {
                        const float* p=partial+((Index(kv)*SK+s)*rows+z)*(D+2);
                        float l_part=p[1];
                        if (l_part > 0.0f) {
                            float top=fmaxf(peak[r],p[0]);
                            float a=__expf(peak[r]-top), b=__expf(p[0]-top);
                            peak[r]=top;
                            mass[r]=mass[r]*a+l_part*b;
                            #pragma unroll
                            for(int f=0;f<F;f++) {
                                float2 v=*reinterpret_cast<const float2*>(p+2+8*(f0+f)+2*j);
                                acc[f][2*r]=fmaf(b,v.x,a*acc[f][2*r]);
                                acc[f][2*r+1]=fmaf(b,v.y,a*acc[f][2*r+1]);
                            }
                        }
                    }
                }
            }
        }
        for(int phase=Pass==1;phase<=(Pass!=0);phase++) {
            int limit=phase ? max(0,min(S,slen[stream])) : right;
            int live=live_count(tree,active_m,stream,M);
            int history=tree ? max(0,limit-live) : limit;
            int start=phase ? 0 : left;
            if(start>=limit) continue;
            const BF *k=phase ? sk : pk, *v=phase ? sv : pv;
            auto stage=[&](int t,int ping) {
                for(int i=tid;i<16*L;i+=blockDim.x) {
                    int r=i/L, off=sector(r,i%L);
                    bool valid=t+r<limit;
                    Index idx=((Index(phase?stream:0)*S+t+r)*KV+kv)*D+8*(i%L);
                    copy16(keys[ping]+off,valid ? k+idx : k,valid);
                    copy16(vals[ping]+off,valid ? v+idx : v,valid);
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
            };
            stage(start,0);
            #pragma unroll 1
            for(int ping=0;start<limit;start+=16,ping^=1) {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();
                if(start+16<limit) stage(start+16,ping^1);
                // A zero probability cannot mask NaN/Inf in an MMA. Clean both
                // panels and remember the bad tokens for the per-row mask below.
                // L is 8 or 16 sectors, so each token lies within one ballot.
                for(int i=tid;i<16*L;i+=blockDim.x) {
                    bool bad=false;
                    #pragma unroll
                    for(int c=0;c<8;c++) {
                        BF& key=keys[ping][8*i+c];
                        BF& val=vals[ping][8*i+c];
                        if((key & 0x7fffu)>=0x7f80u) { key=0; bad=true; }
                        if((val & 0x7fffu)>=0x7f80u) { val=0; bad=true; }
                    }
                    unsigned mask=__ballot_sync(~0u,bad);
                    if(i%L==0) bad_kv[i/L]=(mask>>lane)&((1u<<L)-1);
                }
                __syncthreads();
                float score[8]={};
                #pragma unroll
                for(int d=0;d<D/16;d++) {
                    unsigned a[4], b[4];
                    unsigned qa=__cvta_generic_to_shared(queries+sector(16*warp+(lane&15),2*d+lane/16));
                    unsigned ka=__cvta_generic_to_shared(keys[ping]+sector((lane&7)+8*(lane/16),2*d+(lane/8&1)));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]) : "r"(qa));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(b[0]),"=r"(b[1]),"=r"(b[2]),"=r"(b[3]) : "r"(ka));
                    mma16(score,a,b);
                    mma16(score+4,a,b+2);
                }
                float alpha[2];
                #pragma unroll
                for(int r=0;r<2;r++) {
                    float top=peak[r];
                    bool bad=false;
                    #pragma unroll
                    for(int t=0;t<4;t++) {
                        int idx=2*r+4*(t/2)+t%2;
                        int col=start+8*(t/2)+2*j+t%2, u=col-history;
                        bool ok=phase ? (candidate[r]>=0 && col<limit && (u<0
                            ? !WINDOW || col>=lower[r]
                            : u<live && u<=candidate[r] && (bits[r]&(1u<<(u&31)))))
                            : col<min(limit,stop[r]) && (!WINDOW || col-stop[r]>=lower[r]);
                        bool finite=(__float_as_uint(score[idx])&0x7fffffffu)<0x7f800000u;
                        bad |= ok && (!finite || bad_kv[col-start]);
                        score[idx]=ok ? (finite ? score[idx]*rsqrtf(float(D)) : 0.f) : empty;
                        top=fmaxf(top,score[idx]);
                    }
                    poison[r] |= (__ballot_sync(~0u,bad)&(0xfu<<(4*g)))!=0;
                    top=quad_max(top);
                    alpha[r]=mass[r]>0 ? __expf(peak[r]-top) : 0.f;
                    peak[r]=top;
                    float sum=0.f;
                    #pragma unroll
                    for(int t=0;t<4;t++) {
                        int idx=2*r+4*(t/2)+t%2;
                        score[idx]=score[idx]==empty ? 0.f : __expf(score[idx]-top);
                        sum+=score[idx];
                    }
                    mass[r]=mass[r]*alpha[r]+quad_sum(sum);
                }
                unsigned hi[4],low[4];
                #pragma unroll
                for(int i=0;i<4;i++) split16(score[2*i],score[2*i+1],hi[i],low[i]);
                #pragma unroll
                for(int f=0;f<F;f++) {
                    unsigned b[2];
                    trans16(vals[ping]+sector(lane&15,f0+f),b);
                    #pragma unroll
                    for(int i=0;i<4;i++) acc[f][i]*=alpha[i/2];
                    mma16(acc[f],hi,b);
                    mma16(acc[f],low,b);
                }
            }
            __syncthreads();
        }
        // Empty contexts still have outstanding query copies.
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        #pragma unroll
        for(int r=0;r<2;r++) {
            int z=z0+r*8;
            if(z>=end) continue;
            float* dst;
            float factor=1.f;
            if constexpr(Pass==0) {
                dst=partial+((Index(kv)*SK+split)*rows+z)*(D+2);
                if(!j && f0==0) { $header }
                dst+=2;
            } else {
                dst=out+(Index(z/G)*H+kv*G+z%G)*D;
                factor=mass[r]>0 ? 1.f/mass[r] : 0.f;
            }
            #pragma unroll
            for(int f=0;f<F;f++) {
                if(poison[r]) acc[f][2*r]=acc[f][2*r+1]=__uint_as_float(0x7fc00000u);
                *reinterpret_cast<float2*>(dst+8*(f0+f)+2*j)=${guard}mass[r]>0 ? make_float2(
                    factor*acc[f][2*r],factor*acc[f][2*r+1]) : make_float2(0.f,0.f);
            }
        }
    }
}
""")
