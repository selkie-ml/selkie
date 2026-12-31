"""Head and row local Metal kernels. Builders without a context emit offline tapes."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, prod
from types import SimpleNamespace

import numpy as np

from ...lower.glue import (
    DirectAppendBinding, KVDestinationMode, PendingKVBinding, PostProjGlue, PostProjVariant, PostQKVGlue,
)
from ...rope import RoPESpec, compute_inv_freq_f32, compute_rope_mscale_f32, rope_spec_from_op
from ..metal_common import headers
from .projection import EmitContext, _g_float, _g_helpers, _weight_read
from .qwen4_kernels import Tape


@dataclass(frozen=True, slots=True)
class GlueKernelSpec:
    name: str
    source: str
    grid: tuple[int, int, int]
    threads: int
    tg_mem_bytes: int  # static threadgroup storage, no dynamic allocation
    wg_barriers: int
    destination: KVDestinationMode | None = None
    rope_spec: RoPESpec | None = None


def _emit(ctx, name, grid, threads, args, body, helpers, *, smem=0, site=None):
    if ctx is None:
        keys = [a[2] for a in args] + ["qwen4_ctrl"]
        layout = SimpleNamespace(c=None, ids={k: i for i, k in enumerate(keys)}, nd=0, nq=0,
                                 draft=False, max_len=0, shortlist_size=0, fifo_cap=0)
        tape = Tape(layout, grid[0], "verify")
    else:
        tape = ctx.tape
    tape.emit(name, grid, (threads, 1, 1), args, body, helpers=helpers)
    source = tape.artifacts[tape.ops[-1][1]].msl_source
    return GlueKernelSpec(name, source, grid, threads, smem, body.count("threadgroup_barrier("),
                          site.destination if site else None, site.rope_spec if site else None)


def rope_helpers(spec):
    """One scalar position per row in the Metal decoder control block."""
    if spec.mrope_sections or spec.trig_mode != "inline_f32":
        raise ValueError("Metal decoder requires inline RoPE with one position per row")
    bits = ", ".join(f"0x{b:08x}u" for b in compute_inv_freq_f32(spec).view(np.uint32))
    scale = np.float32(compute_rope_mscale_f32(spec)).view(np.uint32)
    return f"""
// RoPESpec {spec.digest()}
constant uint inv_freq_bits[] = {{ {bits} }};
inline float2 rotate_pair(float2 ab, uint position, uint pair_idx) {{
    float phase=float(position)*as_type<float>(inv_freq_bits[pair_idx]);
    float co;
    float si=metal::precise::sincos(phase, co);
    float mscale=as_type<float>(0x{scale:08x}u);
    co*=mscale;
    si*=mscale;
    return float2(ab.x*co-ab.y*si, ab.x*si+ab.y*co);
}}
"""


def _gamma(ctx, args, name, var, index, offset):
    if name is None:
        return "1.f"
    if ctx is None:
        args.append((var, "bfloat", name))
        value = f"float({var}[{index}])"
    else:
        desc = ctx.weights[name]
        planes, value = _weight_read(ctx, name, var, f"({index})%{prod(desc.shape)}u")
        args.extend(planes)
        offset -= float(desc.plus1_folded)
    return f"({value}+({_g_float(offset)}))"


def build_post_qkv_glue(site: PostQKVGlue, *, ctx: EmitContext | None = None,
                        inputs=("q_in", "k_in", "v_in"), q_out="q_out",
                        weights=("q_gamma", "k_gamma"), scale_offset=0., bf16_before_scale=False,
                        kind="target_ar"):
    """Bind separate SSA journals or an explicitly owned dense [2,C,KV,D] cache."""
    if site.m > 8 or ctx is not None and site.m != ctx.bucket:
        raise ValueError("head grid must match the bucket and fit row_pos[8]")
    spec, binding = site.rope_spec, site.binding
    hd, r = spec.head_dim, spec.rotary_dim
    fp8 = site.kv_codec == "fp8"
    dtype = "uchar" if fp8 else "bfloat"
    args = [(label + "_in", "bfloat", key) for label, key in zip("qkv", inputs, strict=True)]
    args.append(("q_out", "bfloat", q_out, True))
    for key in dict.fromkeys(site.bias):
        args.append((key + "_bias", "bfloat", key + "_bias"))

    helpers = rope_helpers(spec)
    if site.destination is KVDestinationMode.DIRECT_APPEND:
        if (kind != "target_ar" or not isinstance(binding, DirectAppendBinding)
                or ctx is not None and (ctx.kind != "target_ar" or ctx.graph.commit_bindings)):
            raise ValueError("DIRECT_APPEND requires unjournaled AR")
        # PostQKVGlue checks the dense strides, ownership, capacity and unique live slots.
        # Bind positions at specialization time so no runtime row can redirect a write.
        if binding.capacity > 2**32 or binding.cache_base in (*inputs, q_out):
            raise ValueError("invalid direct cache capacity or alias")
        slots = ", ".join(f"{slot}l" for slot in binding.slots)
        helpers += f"constant long slots[] = {{ {slots} }};\n"
        args.append(("cache", dtype, binding.cache_base, True))
        kv_row = """
        long slot=slots[row];
        if (slot<0 || uint(slot)!=rcb.row_pos[row]) return;
        ulong dst=ulong(slot)*KV*HD+head*HD;"""
        k_buf = v_buf = "cache"
        v_offset = f"{binding.strides[0]}ul+"
    else:
        if ctx is not None and (binding.k not in ctx.tensors or binding.v not in ctx.tensors):
            raise ValueError("expected SSA pending KV destinations")
        args.extend([("pending_k", dtype, binding.k, True), ("pending_v", dtype, binding.v, True)])
        k_buf, v_buf, v_offset = "pending_k", "pending_v", ""
        kv_row = "uint dst=base;"

    def load(label, index):
        value = f"float({label}_in[base+{index}])"
        if label in site.bias:
            return f"bf16_fence({value}+float({label}_bias[head*HD+{index}]))"
        return value

    def store(label, index, value):
        if label == "q":
            return f"q_out[base+{index}]=bfloat(bf16_fence({value}));"
        buf, start = (k_buf, "") if label == "k" else (v_buf, v_offset)
        # Preserve the bf16 K rotary output consumed by standalone KVQuantCommit.
        result = f"bfloat(bf16_fence({value}))"
        if fp8:
            result = (f"pack_e4m3fn(bf16_fence({value})*16.f)" if label == "k"
                      else f"pack_e4m3fn({value}*32.f)")
        return f"{buf}[{start}dst+{index}]={result};"

    def rotary(label, weight, scale):
        # Pair the tail consecutively. Only the first R/2 pairs enter rotate_pair.
        indices = ("uint i=p<R/2 ? p : 2*p, j=p<R/2 ? p+R/2 : 2*p+1;"
                   if spec.layout == "neox" else "uint i=2*p, j=i+1;")
        norm = normalize = ""
        if site.qk_norm:
            index = "base+col" if ctx else "col"
            gamma = _gamma(ctx, args, weight, label + "_gamma", index, scale_offset)
            fence = "bf16_fence" if bf16_before_scale else "float"
            norm = f"""
            float ss=0.f;
            for (uint i=lane; i<HD; i+=32u) {{
                float x={load(label, 'i')};
                ss+=x*x;
            }}
            float denom=sqrt(simd_sum(ss)/float(HD)+{_g_float(site.eps)});
            """
            normalize = f"""
                for (uint n=0; n<2; ++n) {{
                    {"uint col=n ? j : i;" if weight is not None else ""}
                    ab[n]=bf16_fence({fence}(ab[n]/denom)*{gamma});
                }}"""
        return f"""
            {norm}
            for (uint p=lane; p<HD/2; p+=32u) {{
                {indices}
                float2 ab=float2({load(label, 'i')}, {load(label, 'j')});
                {normalize}
                if (p<R/2) ab=rotate_pair(ab, rcb.row_pos[row], p);
                ab*={_g_float(scale)};
                {store(label, "i", "ab.x")}
                {store(label, "j", "ab.y")}
            }}"""

    body = f"""
        constexpr uint H={site.h_q}, KV={site.h_kv}, HD={hd}, R={r};
        uint row=tg.x, head=tg.y*4u+sg;
        if (row>=M || head>=H+2*KV) return;
        if (head<H) {{
            uint base=(row*H+head)*HD;
            {rotary("q", weights[0], site.q_scale)}
            return;
        }}
        head-=H;
        bool is_k=head<KV;
        head%=KV;
        uint base=(row*KV+head)*HD;
        {kv_row}
        if (is_k) {{
            {rotary("k", weights[1], site.k_scale)}
        }} else {{
            for (uint i=lane; i<HD; i+=32u) {{
                {store("v", "i", load("v", "i"))}
            }}
        }}
    """
    # Include gamma planes added by rotary() when checking for write aliases.
    reads = {arg[2] for arg in args if len(arg) == 3}
    writes = [arg[2] for arg in args if len(arg) == 4]
    if len(set(writes)) != len(writes) or reads.intersection(writes):
        raise ValueError("Q and KV destinations must be distinct and out of place")
    return _emit(ctx, "post_qkv_glue", site.grid, site.threads, args, body,
                 _g_helpers(args) + helpers, site=site)


def _residual_args(inputs, out, bias):
    if len(inputs) not in (2, 3) or out in inputs:
        raise ValueError("residual output must be out of place")
    args = [("x_in", "bfloat", inputs[0]), ("proj", "bfloat", inputs[1]),
            ("x_new", "bfloat", out, True)]
    expr = "float(x_in[base+i])+float(proj[base+i])"
    if bias or len(inputs) == 3:
        args.append(("bias", "bfloat", inputs[2] if len(inputs) == 3 else "bias"))
        expr += "+float(bias[i])"
    return args, expr


def build_proj_residual(site: PostProjGlue, *, ctx=None, inputs=("x_in", "proj"), out="x_new"):
    """Explicit Option A add for an already materialized projection."""
    args, expr = _residual_args(inputs, out, site.bias)
    body = f"""
        uint row=tg.x, i=tg.y*256u+li;
        if (row>=M || i>={site.d}u) return;
        uint base=row*{site.d}u;
        x_new[base+i]=bfloat(bf16_fence({expr}));
    """
    return _emit(ctx, "proj_residual", (site.m, (site.d+255)//256, 1), 256, args, body, headers._HEADER)


def build_residual_rmsnorm(site: PostProjGlue, *, ctx=None, inputs=("x_in", "proj"),
                           outputs=None, weight="gamma", scale_offset=0., bf16_before_scale=False,
                           quant_codec="int8", fixed_scale=None):
    """Option B outputs are x_new, y_norm, optional rrms, then optional codes and scale."""
    if site.variant is not PostProjVariant.OPTION_B or site.inplace or not 1 <= site.d <= 16384:
        raise ValueError("expected out-of-place register row with 1 <= D <= 16384")
    d, threads = site.d, site.threads
    leaders = threads // 32
    rrms = site.emit_rrms or site.requires_grad
    names = ["x_new", "y_norm"] + (["rrms_out"] if rrms else [])
    if site.quant:
        names.extend(["y_quant", "y_scale"])
    keys = dict(zip(names, names if outputs is None else outputs, strict=True))
    if len(set(keys.values())) != len(names) or set(keys.values()).intersection(inputs):
        raise ValueError("residual and norm outputs must be distinct and out of place")
    args, expr = _residual_args(inputs, keys["x_new"], site.bias)
    args.append(("y_norm", "bfloat", keys["y_norm"], True))
    if rrms:
        args.append(("rrms_out", "float", keys["rrms_out"], True))
    gamma = _gamma(ctx, args, weight, "gamma", "base+i" if ctx else "i", scale_offset)
    fence = "bf16_fence" if bf16_before_scale else "float"

    # A full vector iteration assigns four neighboring elements to each thread.
    # General widths keep the same two passes but guard the last scalar stripe.
    vec = d % (4*threads) == 0
    count = d//(4*threads) if vec else (d+threads-1)//threads
    saved = "saved[t][c]" if vec else "saved[t]"

    def loop(code):
        inner = (f"for (uint c=0; c<4u; ++c) {{ uint i=4u*(li+t*{threads}u)+c; {code} }}"
                 if vec else f"uint i=li+t*{threads}u; if (i<D) {{ {code} }}")
        return f"""
        #pragma unroll
        for (uint t=0; t<{count}u; ++t) {{ {inner} }}
        """

    def reduce(op, value, result):
        return f"""
        {value}=simd_{op}({value});
        if (!lane) partial[sg]={value};
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float {result}=simd_{op}(lane<{leaders}u ? partial[lane] : 0.f);
        """

    add = loop(f"""
            bfloat r=bfloat(bf16_fence({expr}));
            {saved}=as_type<ushort>(r);
            x_new[base+i]=r;
            ss+=float(r)*float(r);
    """)
    peak = quantize = ""
    if site.quant:
        if quant_codec not in ("int8", "e4m3fn") or (fixed_scale is not None and
                (not isfinite(fixed_scale) or fixed_scale <= 0)):
            raise ValueError("invalid activation quantization")
        fp8 = quant_codec == "e4m3fn"
        args.extend([("y_quant", "uchar" if fp8 else "char", keys["y_quant"], True),
                     ("y_scale", "float", keys["y_scale"], True)])
        limit = "448.f" if fp8 else "127.f"
        scale = _g_float(fixed_scale) if fixed_scale is not None else f"max(amax,1.e-8f)/{limit}"
        pack = "pack_e4m3fn(z)" if fp8 else "char(clamp(rint(z),-127.f,127.f))"
        peak = f"{saved}=as_type<ushort>(y); peak=max(peak,abs(float(y)));"
        quantize = f"""
        // All SIMD groups must finish reading sum-of-squares before reuse.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {reduce("max", "peak", "amax")}
        float scale={scale};
        if (!li) y_scale[row]=scale;
        """ + loop(f"""
            float value=float(as_type<bfloat>({saved}));
            float z=amax==0.f ? value : value/scale;
            y_quant[base+i]={pack};
        """)
    normalize = loop(f"""
            float v={fence}(float(as_type<bfloat>({saved}))*rrms);
            bfloat y=bfloat(bf16_fence(v*{gamma}));
            y_norm[base+i]=y;
            {peak}
    """)
    body = f"""
        constexpr uint D={d};
        uint row=tg.x, base=row*D;
        if (row>=M) return;
        threadgroup float partial[{leaders}];
        {"ushort4" if vec else "ushort"} saved[{count}];
        float ss=0.f;
        {add}
        {reduce("sum", "ss", "total")}
        float rrms=rsqrt(total/float(D)+{_g_float(site.eps)});
        {"if (!li) rrms_out[row]=rrms;" if rrms else ""}
        {"float peak=0.f;" if site.quant else ""}
        {normalize}
        {quantize}
    """
    name = "residual_rmsnorm_quant" if site.quant else "residual_rmsnorm"
    return _emit(ctx, name, site.grid, threads, args, body, _g_helpers(args), smem=site.smem_bytes)


def emit_glue(region, ctx):
    """Registry adapter. The compiler only constructs pending KV regions."""
    outputs = tuple(t.name for t in region.outputs)
    if region.pattern == "post_qkv_glue":
        *norms, q, k, commit = region.ops
        cfg = ctx.attrs(norms[0]) if norms else {}
        p = ctx.attrs(commit)
        spec = rope_spec_from_op(q, default_layout="neox")
        site = PostQKVGlue(ctx.bucket, q.outputs[0].shape[-1]//spec.head_dim,
                           k.outputs[0].shape[-1]//spec.head_dim, spec,
                           rope_spec_from_op(k, default_layout="neox"),
                           binding=PendingKVBinding(*outputs[1:]), tree_verify=p["tree_path"],
                           commit_bindings=ctx.graph.commit_bindings, qk_norm=bool(norms),
                           eps=cfg.get("eps", 1e-6), q_scale=ctx.attrs(q)["q_scale"],
                           k_scale=ctx.attrs(k)["q_scale"], kv_codec=p["codec"])
        return build_post_qkv_glue(site, ctx=ctx, inputs=region.inputs[:3], q_out=outputs[0],
                                   weights=tuple(n.weights[0] if n.weights else None for n in norms)
                                   or (None, None), scale_offset=cfg.get("scale_offset", 0.),
                                   bf16_before_scale=cfg.get("bf16_before_scale", False))
    d = region.outputs[0].shape[-1]
    if region.pattern == "proj_residual":
        site = PostProjGlue(ctx.bucket, d, PostProjVariant.OPTION_A)
        return build_proj_residual(site, ctx=ctx, inputs=region.inputs, out=outputs[0])
    norm = region.ops[-1]
    p = ctx.attrs(norm)
    quant = region.pattern == "residual_rmsnorm_quant"
    site = PostProjGlue(ctx.bucket, d, eps=p["eps"], emit_rrms=len(outputs) == (5 if quant else 3),
                        quant=quant)
    return build_residual_rmsnorm(site, ctx=ctx, inputs=region.inputs, outputs=outputs,
                                  weight=norm.weights[0] if norm.weights else None,
                                  scale_offset=p["scale_offset"], bf16_before_scale=p["bf16_before_scale"],
                                  **dict(region.attrs))
