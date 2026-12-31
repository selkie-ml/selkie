"""Production Linear emission shared by compiler dispatch and tape verification."""
from __future__ import annotations

from dataclasses import dataclass
from math import prod
from types import SimpleNamespace

from ...contracts import require
from ...ir import TensorSpec
from ...lower.fusion import FusedGraph, fuse_model
from ...ops import normalize_op_attrs
from ...weight_residency import direct_packed
from ..metal_common import headers
from . import qwen4_kernels as kernels


@dataclass(frozen=True, slots=True)
class PhysicalWeightDesc:
    logical_name: str
    physical_codec: str
    scale_dtype: str
    layout: str
    slot_names: tuple[str, ...]
    plus1_folded: bool = False
    shape: tuple[int, ...] = ()


@dataclass(slots=True)
class EmitContext:
    graph: FusedGraph
    layout: object
    tape: kernels.Tape
    kind: str
    certified: bool
    tensors: dict
    states: dict
    debug_logits: bool = True
    profile_or_hw: object = None
    custom_registry: object = None

    @property
    def weights(self):
        return self.layout.descs

    @property
    def bucket(self):
        return self.tape.bucket

    @property
    def max_len(self):
        return self.layout.max_len

    def attrs(self, node):
        return normalize_op_attrs(node.op, node.attrs, self.graph.model.schema_version)

    def state_arg(self, name):
        slot, offset, _ = self.layout.logical[name]
        return self.layout.slots[slot].name, offset

    def weight_args(self, name):
        desc = self.weights[name]
        return getattr(self.layout, "views", {}).get(name, desc.slot_names)


# Generic scalar loads use logical indices and the storage planes bound by
# the compiler, including views into shared projection weights.
# Metal 4.0 lacks the packed numeric types introduced in 4.1. Match the
# E4M3FN bit conversions in numeric.py, including signed zero and NaN.
_G_FP8 = """
inline float unpack_e4m3fn(uchar code) {
    uint mag=uint(code)&127u, sign=(uint(code)&128u)<<24;
    uint value=mag<8u ? as_type<uint>(float(mag)/512.f) : (mag+960u)<<20;
    return as_type<float>(sign | (mag==127u ? 0x7fc00000u : value));
}
inline uchar pack_e4m3fn(float value) {
    uint bits=as_type<uint>(value), mag=bits&0x7fffffffu, sign=(bits>>24)&128u;
    if (mag>0x7f800000u) return uchar(sign | 127u);
    if (mag>=0x43e00000u) return uchar(sign | 126u);
    if (mag<0x3c800000u) return uchar(sign | uint(rint(as_type<float>(mag)*512.f)));
    uint rounded=(mag+0x7ffffu+((mag>>20)&1u))>>20;
    return uchar(sign | (rounded-960u));
}
"""
_G_PACK = _G_FP8 + """
inline float selkie_e2m1(uint bits) {
    uint mag = bits & 7u;
    float value = mag < 2u ? 0.5f * float(mag) : as_type<float>((mag+252u)<<22);
    return (bits & 8u) ? -value : value;
}
inline float selkie_ue8m0(uint e) {
    return e == 255u ? NAN : as_type<float>(e ? e << 23 : 0x00400000u);
}
"""
_G_MATH = headers._HEADER + """
inline float selkie_sigmoid(float x) {
    float t = exp(-abs(x));
    return (x < 0.f ? t : 1.f) / (1.f + t);
}
inline float selkie_cap(float x, float cap) {
    return cap > 0.f && finite_bits(x) ? cap * tanh(x / cap) : x;
}
inline float selkie_glu(float g, float u, float gc, float uc) {
    if (!finite_bits(g) || !finite_bits(u)) return NAN;
    return selkie_cap(g,gc) * selkie_sigmoid(g) * selkie_cap(u,uc);
}
"""


def _g_type(dtype):
    return {"bf16": "bfloat", "bfloat16": "bfloat", "fp16": "half", "float16": "half",
            "f32": "float", "float32": "float", "i32": "int", "u32": "uint",
            "i64": "long", "u64": "ulong", "i8": "char", "u8": "uchar", "i16": "short",
            "int8": "char", "int16": "short", "int32": "int", "int64": "long",
            "uint8": "uchar", "uint16": "ushort", "uint32": "uint", "uint64": "ulong",
            "fp8_e4m3fn": "uchar", "fp8": "uchar", "bool": "bool"}[dtype]


def _g_float(value):
    return repr(float(value)) + "f"


def _g_in(ctx, key, var):
    return (var, _g_type(ctx.tensors[key].dtype), key)


def _g_out(tensor, var="out"):
    return (var, _g_type(tensor.dtype), tensor.name, True)


def _g_helpers(args):
    return _G_MATH + (_G_PACK if any(a[1] == "uchar" for a in args) else "")


def projection_residency(desc):
    """Describe direct reads of the compiler-bound planes, including optional bias."""
    codec = desc.physical_codec
    if codec not in ("q4_g64", "nvfp4", "w4a8", "mxfp8", "w8a8") or len(desc.slot_names) < 2:
        return None
    size = prod(desc.shape)
    if codec == "q4_g64":
        width = 2 if _g_type(desc.scale_dtype) == "half" else 4
        group, codes, meta = 64, size//2, size//64*width*(len(desc.slot_names)-1)
    elif codec in ("nvfp4", "w4a8"):
        gains = 4 * desc.shape[0] if codec == "nvfp4" and len(desc.slot_names) == 3 else 0
        group, codes, meta = 16, size//2, size//16 + gains
    elif codec == "mxfp8":
        group, codes, meta = 32, size, size//32
    else:
        n, k = prod(desc.shape[:-1]), desc.shape[-1]
        group, codes, meta = 1, (n+63)//64*64*k if desc.layout == "col_panel64" else size, 4*n
    return direct_packed(codec, codec=codec, layout=desc.layout, align_k=group,
                         packed_bytes=codes, metadata_bytes=meta)


def _weight_read(ctx, name, var, index):
    """Bind stored planes and return a float load at a logical flat index."""
    desc = ctx.weights[name]
    packed = projection_residency(desc)
    codec, k = packed.kernel_key if packed else desc.physical_codec, desc.shape[-1]
    keys = ctx.weight_args(name)
    i = f"ulong({index})"
    args = []

    def bind(suffix, dtype):
        label = var + suffix
        args.append((label, dtype, keys[len(args)]))
        return label

    if codec == "w8a8" and len(keys) > 1:
        row, col = f"({i}/{k}u)", f"({i}%{k}u)"
        off = f"(({row}/64u*{k}u+{col})*64u+{row}%64u)" if desc.layout == "col_panel64" else i
        codes, scale = bind("", "char"), bind("S", "float")
        value = f"(float({codes}[{off}])*{scale}[{row}])"
    elif codec == "q4_g64":
        dtype = _g_type(desc.scale_dtype)
        words, scales = bind("", "uint"), bind("S", dtype)
        code = f"(({words}[{i}/8u] >> (uint({i}%8u)*4u)) & 15u)"
        value = f"float({code})*float({scales}[{i}/64u])"
        if len(keys) == 3:
            value += f"+float({bind('B', dtype)}[{i}/64u])"
        value = f"({value})"
    elif codec in ("nvfp4", "w4a8"):
        words, scales = bind("", "uchar"), bind("S", "uchar")
        nibble = f"((uint({words}[{i}/2u]) >> (uint({i}%2u)*4u)) & 15u)"
        scale = f"unpack_e4m3fn({scales}[{i}/16u])"
        if codec == "nvfp4":
            stride = prod(desc.shape[1:])
            gain = f"{bind('G', 'float')}[{i}/{stride}ul]" if len(keys) == 3 else "1.f"
            value = f"(selkie_e2m1({nibble})*({scale}*({gain}/2688.f)))"
        else:
            value = f"(float(int({nibble} ^ 8u)-8)*{scale})"
    elif codec in ("mxfp8", "fp8_e4m3fn"):
        value = f"unpack_e4m3fn({bind('', 'uchar')}[{i}])"
        if codec == "mxfp8":
            value = f"({value}*selkie_ue8m0(uint({bind('S', 'uchar')}[{i}/32u])))"
    else:
        dtype = "float" if codec == "w8a8" else _g_type(codec)
        value = f"float({bind('', dtype)}[{i}])"
    require(len(args) == len(keys), f"invalid physical planes for {name}")
    return args, value


def _g_columns(ctx, label, width, args, body, *, planes=1, heads=1):
    # Dispatch all head rows of a candidate together. The inner operation
    # addresses one final-axis vector at a time, including segmented outputs.
    row = f"r=r*{heads}u+j/{width}u; j%={width}u;" if heads > 1 else ""
    ctx.tape.emit(label, ((heads*width+63)//64, ctx.bucket, planes), (64, 1, 1), args, f"""
        uint r=tg.y, j=tg.x*64u+li;
        if (r>=M || j>={heads*width}u) return;
        {row}
        {body}
    """, helpers=_g_helpers(args))


def _g_rotate(ctx, src, dst, width):
    require(width % 128 == 0, "rotation requires complete 128-channel blocks")
    ctx.tape.emit("selkie_rotate", (width//128, ctx.bucket, 1), (32, 1, 1), [src, dst], f"""
        if (tg.y>=M) return;
        uint base=tg.y*{width}u+tg.x*128u+4u*lane;
        float4 v;
        for (uint i=0; i<4; ++i) v[i]=bf16_fence(float(src[base+i]));
        v=rotate128(v,lane);
        for (uint i=0; i<4; ++i) out[base+i]={dst[1]}(v[i]);
    """, helpers=headers._HEADER+headers._ROTATE)


def _g_dot(ctx, name, var, row, src, result, *, fence=False, weight_only=False):
    """Emit one output dot. Float tiles follow blocked_matmul's K order."""
    desc = ctx.weights[name]
    k = desc.shape[-1]
    args, value = _weight_read(ctx, name, var, "wi")
    read = f"float({src})"
    if fence:
        read = f"bf16_fence({read})"
    if not weight_only and desc.physical_codec in ("w8a8", "w4a8") and len(args) > 1:
        if desc.physical_codec == "w8a8":
            require(k * 128**2 < 2**31, "possible int32 accumulator overflow")
            off = f"((wr/64u*{k}u+i)*64u+wr%64u)" if desc.layout == "col_panel64" else f"wr*{k}u+i"
            start = "int sum=0;"
            step = f"sum+=q*int({var}[{off}]);"
            finish = f"float(sum)*(bound/127.f*{var}S[wr])"
        else:
            start = "float sum=0.f;"
            step = f"ulong wi=wr*{k}u+i; sum+=float(q)*{value};"
            finish = "sum*(bound/127.f)"
        dot = f"""
            uint peak=0;
            for (uint i=0; i<{k}u; ++i) peak=max(peak,as_type<uint>({read})&0x7fffffffu);
            float bound=max(as_type<float>(peak),1.e-8f);
            {start}
            for (uint i=0; i<{k}u; ++i) {{
                int q=peak>=0x7f800000u ? 0 : int(clamp(rint({read}*(127.f/bound)),-127.f,127.f));
                {step}
            }}
            {result}=peak>=0x7f800000u ? NAN : {finish};
        """
    else:
        dot = f"""
            for (uint first=0; first<{k}u; first+=256u) {{
                float acc=0.f;
                for (uint i=first; i<min(first+256u,{k}u); ++i) {{
                    ulong wi=wr*{k}u+i;
                    acc=fma({read},{value},acc);
                }}
                {result}+=acc;
            }}
        """
    return args, f"float {result}=0.f; {{ ulong wr=ulong({row}); {dot} }}"


def _g_project_input(ctx, node):
    key = node.inputs[0]
    src = _g_in(ctx, key, "src")
    width = ctx.tensors[key].shape[-1]
    if ctx.attrs(node)["rot128"]:
        temp = node.op_id + ".rotated"
        stride = prod(ctx.tensors[key].shape[2:])
        require(width % 128 == 0, "rotation requires complete 128-channel blocks per head")
        ctx.tape.temp(temp, ctx.bucket*stride*4)
        _g_rotate(ctx, src, ("out", "float", temp, True), stride)
        src = ("src", "float", temp)
    return src, width


def _g_linear(ctx, nodes):
    """Share the input, rotation and dispatch across compatible projections."""
    src, width = _g_project_input(ctx, nodes[0])
    args, blocks, start = [src], [], 0
    for n, node in enumerate(nodes):
        p = ctx.attrs(node)
        matrices = node.weights[:-1] if p["bias"] else node.weights
        k = ctx.weights[matrices[0]].shape[-1]
        cols = sum(ctx.weights[name].shape[-2] for name in matrices)
        total = sum(t.shape[-1] for t in node.outputs)
        require(width % k == 0 and total == (width//k)*cols,
                f"projection shape mismatch for {node.op_id}")
        pieces, offset = [], 0
        for m, name in enumerate(matrices):
            planes, dot = _g_dot(ctx, name, f"w{n}_{m}", f"col-{offset}u",
                                 f"src[r*{width}u+stream*{k}u+i]", "v")
            args.extend(planes)
            offset += ctx.weights[name].shape[-2]
            pieces.append(f"if (col<{offset}u) {{ {dot} y=v; }}")
        bias = ""
        if p["bias"]:
            planes, val = _weight_read(ctx, node.weights[-1], f"bias{n}", "col")
            args.extend(planes)
            bias = f"y+={val};"
        writes, offset = [], 0
        for m, out in enumerate(node.outputs):
            label = f"out{n}_{m}"
            args.append(_g_out(out, label))
            d = out.shape[-1]
            writes.append(f"if (local_col<{offset+d}u) {label}[r*{d}u+local_col-{offset}u]="
                          f"{_g_type(out.dtype)}(y);")
            offset += d
        blocks.append(f"""
            if (j<{start+total}u) {{
                uint local_col=j-{start}u, col=local_col%{cols}u, stream=local_col/{cols}u;
                float y=0.f;
                {' else '.join(pieces)}
                {bias}
                y=selkie_cap(y,{_g_float(p['softcap'])});
                {' else '.join(writes)}
                return;
            }}
        """)
        start += total
    if len(args) > 29 and len(nodes) > 1:
        # Leave a binding for the control buffer on unusually wide fan-outs.
        for node in nodes:
            _g_linear(ctx, (node,))
        return
    label = "selkie_fanout_linear" if len(nodes) > 1 else "selkie_linear"
    heads = prod(ctx.tensors[nodes[0].inputs[0]].shape[2:-1])
    _g_columns(ctx, label, start, args, "".join(blocks), heads=heads)


def expected_projection_kernel(model):
    """Regenerate the supported FP32 artifact without a caller-provided registry.

    This path sees only the source model. A replaced shader and an updated
    source key therefore cannot authorize one another at native encoding.
    """
    op, = model.ops
    out, = op.outputs
    weight, = op.weights
    n, k = out.shape[-1], model.d_model
    m = model.max_verify_m
    attrs = normalize_op_attrs(op.op, op.attrs, model.schema_version)
    require(not model.state_slots and not attrs["rot128"] and not attrs["bias"]
            and not attrs["softcap"] and attrs["segments"] == (n,)
            and n % 16 == 0 and m * max(k, n) < 2**32, "unsupported Metal projection recipe")
    desc = PhysicalWeightDesc(weight, "f32", "float32", "dense", (weight,), shape=(n, k))
    layout = SimpleNamespace(c=model, nd=0, nq=0, ple=None, draft=False, max_len=model.max_len,
                             shortlist_size=0, fifo_cap=0, descs={weight: desc},
                             ids={name: i for i, name in enumerate(("x", weight, out.name, "qwen4_ctrl"))})
    tape = kernels.Tape(layout, m, "verify")
    tensors = {"x": TensorSpec("x", "f32", (1, m, k)), out.name: out}
    ctx = EmitContext(fuse_model(model), layout, tape, "target_verify", False, tensors, {})
    _g_linear(ctx, (op,))
    artifact, = tape.artifacts.values()
    return artifact
