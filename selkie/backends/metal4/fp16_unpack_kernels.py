"""NVFP4 lazy decode for Metal 4.1. Only the unpacked weights may live in half.

M5 Ultra (Apple10), Stage 1: actual FP16 ALU multiply/dot was a verified
Type-A KILL for this kernel (+2.4% to +96% slower, F32L rose, B4 ULP=28892).
Stage 1B cold-DRAM gate/down microbenchmarks measured max_ulp=(0,0) for
lazy .zw decode. Time deltas vs eager float4 were -2.66% at r=2 (lazy_f4),
-4.70% at r=4 (lazy_h4), and -12.24% (lazy_f4, occupancy 23.4% to 31.5%)
or -12.04% (lazy_h4) at r=8. These are isolated results. The native stream
specializations and end-to-end throughput need their own measurements.

Preserve the balanced dot16 tree and add *both* scaled dots to acc together.
At acc=2**24, x=1, y=-1, FP32 (acc+x)+y loses one while acc+(x+y) does not.
"""
from textwrap import indent

from ...contracts import OrderPolicy
from ...lower.hw_solver import select_unpack_mode


VALID_UNPACK_MODES = ("stock_f32", "lazy_f4", "lazy_h4", "rb2_h4", "rb2_f4")


def select_nvfp4_unpack_mode(run_rows: int, *, profile_or_hw=None,
                             order: OrderPolicy = OrderPolicy.EXACT) -> str:
    """Use a supplied hardware profile, retaining the measured defaults for unprofiled calls."""
    if profile_or_hw is None:
        if type(run_rows) is not int or run_rows < 1 or not isinstance(order, OrderPolicy):
            raise ValueError("expected a positive row count and an OrderPolicy")
        return "lazy_h4" if run_rows in (3, 4) else "lazy_f4"
    return select_unpack_mode(profile_or_hw, codec="nvfp4", rows=run_rows, order=order,
                              supported_modes=VALID_UNPACK_MODES).mode


_E2M1_FIELDS = ((0x00080008, 12), (0x00070007, 9))
_E2M1_EXPR = " | ".join(f"((v & 0x{mask:08x}u) << {shift})" for mask, shift in _E2M1_FIELDS)


def verify_e2m1_bitexact_fp32_table() -> bool:
    """Check all 16 widened half patterns against the scaled E2M1 table, including -0."""
    import numpy as np

    if f"return as_type<half2>({_E2M1_EXPR});" not in _UNPACK:
        return False
    codes = np.arange(16, dtype=np.uint32)
    v = codes | (codes[::-1] << 16)
    bits = np.bitwise_or.reduce([(v & mask) << shift for mask, shift in _E2M1_FIELDS])
    actual = bits.view(np.float16).astype(np.float32)
    magnitudes = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
    expected = np.concatenate((magnitudes, -magnitudes)) * np.float32(2**-14)
    pairs = np.column_stack((expected, expected[::-1])).ravel()
    return bool(np.array_equal(actual.view(np.uint32), pairs.view(np.uint32)))


_UNPACK = r"""
#pragma clang fp contract(off)
inline half2 k2_e2m1_h2(uint w) {
    uint v = w & 0x000f000fu;
    return as_type<half2>(""" + _E2M1_EXPR + r""");
}
inline void k2_word_h_lazy(uint w, thread half4 &lo, thread half4 &hi) {
    half2 a = k2_e2m1_h2(w), b = k2_e2m1_h2(w >> 4);
    half2 c = k2_e2m1_h2(w >> 8), d = k2_e2m1_h2(w >> 12);
    lo = half4(a.x, b.x, c.x, d.x);
    hi = half4(a.y, b.y, c.y, d.y);
}
// Unsigned Q4 codes, with scale and bias left for FP32 arithmetic.
inline void q4_word_h_lazy(uint w, thread half4 &lo, thread half4 &hi) {
    constexpr ushort4 shifts = ushort4(0, 4, 8, 12);
    lo = half4((ushort4(ushort(w)) >> shifts) & ushort4(15));
    hi = half4((ushort4(ushort(w >> 16)) >> shifts) & ushort4(15));
}
"""

_DOTS = r"""
inline float k2_dot16_f_lazy(device const bfloat *p, float4 a, float4 b, float4 c, float4 d) {
    return (dot(a, load4(p)) + dot(b, load4(p + 4)))
         + (dot(c, load4(p + 8)) + dot(d, load4(p + 12)));
}
inline float k2_dot16_h_f32acc(device const bfloat *p, half4 a, half4 b, half4 c, half4 d) {
    return (dot(float4(a), load4(p)) + dot(float4(b), load4(p + 4)))
         + (dot(float4(c), load4(p + 8)) + dot(float4(d), load4(p + 12)));
}
"""


def emit_lazy_unpack_helpers(*, include_base_e2m1: bool = True) -> str:
    """Helper header for rewritten blocks. Set include_base_e2m1=False when appending after _NVFP4_NOSTAGE_HEADER."""
    unpack = _UNPACK if include_base_e2m1 else (
        "#pragma clang fp contract(off)\n"
        + _UNPACK[_UNPACK.index("inline void k2_word_h_lazy"):]
    )
    return unpack + r"""
inline void k2_word_f_lazy(uint w, thread float4 &lo, thread float4 &hi) {
    float2 a = float2(k2_e2m1_h2(w)), b = float2(k2_e2m1_h2(w >> 4));
    float2 c = float2(k2_e2m1_h2(w >> 8)), d = float2(k2_e2m1_h2(w >> 12));
    lo = float4(a.x, b.x, c.x, d.x);
    hi = float4(a.y, b.y, c.y, d.y);
}
inline float4 k2_load4_lazy(device const bfloat *p) {
    auto bits = *reinterpret_cast<device const packed_ushort4*>(p);
    return float4(as_type<bfloat4>(ushort4(bits)));
}
""" + _DOTS.replace("load4(", "k2_load4_lazy(")


def _lazy_accum(mode, rows, *, input_row, native):
    """Share the two-pass decode and its tail guard across both kernel families."""
    half = mode.endswith("_h4")
    vec = "half4" if half else "float4"
    word = "k2_word_h_lazy" if half else ("decode_e2m1" if native else "k2_word_f_lazy")
    dot = "k2_dot16_h_f32acc" if half else "k2_dot16_f_lazy"
    r, width, scale = ("j", "K", "scale") if native else ("r", "InputWidth", "s")
    xp = f"x + ({input_row}) * {width} + k"
    blocked = mode.startswith("rb2_")
    count = "2" if blocked else rows
    i = "i" if blocked else r
    loop = f"#pragma unroll\nfor (uint {i} = 0; {i} < {count}; ++{i}) {{"
    if blocked:
        loop += f"\n    uint {r} = first_row + i;"
    if native or rows == "4":
        loop += f"\n    if ({r} >= len) continue;"
    elif blocked and rows == "1":
        loop += "\n    if (r >= 1) continue;"
    body = f"""\
{vec} aa, bb, cc, dd;
{word}(bits.x, aa, bb);
{word}(bits.y, cc, dd);
float d0_arr[{count}];
{loop}
    d0_arr[{i}] = {dot}({xp}, aa, bb, cc, dd);
}}
if (!tail) {{
    {word}(bits.z, aa, bb);
    {word}(bits.w, cc, dd);
}}
{loop}
    float d0 = d0_arr[{i}];
    float d1 = tail ? 0.f : {dot}({xp} + 16, aa, bb, cc, dd);
    acc[{r}] += (d0 * {scale}.x + d1 * {scale}.y);
}}
"""
    if blocked:
        return (f"for (uint first_row = 0; first_row < {rows}; first_row += 2) {{\n"
                + indent(body, "    ") + "}\n")
    return body


_SCALE = r"""
        float2 s = FastScale
            ? float2(as_type<float>(((s2 & 255u) << 20) + 0x43000000u),
                     as_type<float>(((s2 >> 8) << 20) + 0x43000000u))
            : fp4(s2).xy;
"""


def rewrite_nvfp4_accum_block(src: str, orig_accum_template: str, *,
                              input_row_expr: str, mode: str = "lazy_h4",
                              profile_or_hw=None, order: OrderPolicy = OrderPolicy.EXACT) -> str:
    """Replace the exact 1/2/4-row verification blocks. Stock validates all three."""
    if mode not in VALID_UNPACK_MODES and mode != "auto":
        raise ValueError(f"unknown NVFP4 unpack mode {mode!r}")
    if not orig_accum_template or not input_row_expr.strip():
        raise ValueError("expected a nonempty accumulation template and row expression")
    template = orig_accum_template.replace("INPUT_ROW", input_row_expr)
    for rows in (1, 2, 4):
        guard = "if (r < len)" if rows == 4 else ""
        pattern = template.replace("RUN_ROWS", str(rows)).replace("RUN_GUARD", guard)
        if pattern not in src:
            raise ValueError(f"missing NVFP4 accumulation pattern for RUN_ROWS={rows}")
        selected = (select_nvfp4_unpack_mode(rows, profile_or_hw=profile_or_hw, order=order)
                    if mode == "auto" else mode)
        if selected == "stock_f32":
            continue
        body = _lazy_accum(selected, str(rows), input_row=input_row_expr, native=False)
        src = src.replace(pattern, _SCALE + indent(body, "        "))
    return src


_MS_START = r"""
template<bool Gate, uint Rows>
inline void nvfp4_MODE(device Arena &a, constant Visit &z, device const uint *w,
                       device const uchar *scales, device const float *outer, uint3 g, uint tid) {
    LANES;
    constexpr uint N=Gate ? F : D, K=Gate ? D : F;
    uint expert=a.run_expert[g.y], start=a.run_start[g.y], len=a.run_len[g.y];
    uint sub=lane/8, klane=lane%8;
    uint col=Gate ? g.x*8+warp*2+(sub&1) : g.x*16+warp*4+sub;
    uint row=expert*(Gate ? 2*N : N)+col+(Gate && sub>=2 ? N : 0);
    bool fast=Gate ? z.fast_gate : z.fast_down;
    auto x=Gate ? a.features : a.hidden;
    float acc[Rows]={};
    for(uint base=0;base<K;base+=256) {
        bool tail=base+256>K;
        uint k=base+klane*(tail ? 16 : 32);
        ulong block=(ulong(row)*K+k)/16;
        auto wp=w+block*2;
        uint4 bits=tail ? uint4(wp[0],wp[1],0,0) : uint4(*reinterpret_cast<device const packed_uint4*>(wp));
        uint code=uint(scales[block])|(tail ? 0 : uint(scales[block+1])<<8);
        float2 scale=fast ? float2(as_type<float>(((code&255)<<20)+0x43000000u),
                                   as_type<float>(((code>>8)<<20)+0x43000000u)) : e4m3(code).xy;
"""

_MS_END = r"""    }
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
            else a.projected[dst]=bfloat(sum*gain);
        }
    }
}
"""


def ms_nvfp4_lazy_kernel_src(mode: str = "auto", *, profile_or_hw=None,
                            order: OrderPolicy = OrderPolicy.EXACT) -> str:
    """Append to an existing Metal translation unit."""
    if mode == "stock_f32":
        return """
#pragma clang fp contract(off)
kernel void ms_nvfp4_gate_lazy(EXPERT) { nvfp4<true>(a,z,w,scales,outer,g,tid); }
kernel void ms_nvfp4_down_lazy(EXPERT) { nvfp4<false>(a,z,w,scales,outer,g,tid); }
"""
    if mode != "auto" and mode not in VALID_UNPACK_MODES:
        raise ValueError(f"unknown NVFP4 unpack mode {mode!r}")
    choices = {r: select_nvfp4_unpack_mode(r, profile_or_hw=profile_or_hw, order=order)
               if mode == "auto" else mode for r in (1, 2, 4, 8)}
    parts = [_UNPACK, _DOTS]
    for selected in dict.fromkeys(choices.values()):
        if selected == "stock_f32":
            continue
        body = _lazy_accum(selected, "Rows", input_row="Gate ? a.lhs[start+j] : start+j", native=True)
        parts.extend((_MS_START.replace("MODE", selected), indent(body, "        "), _MS_END))
    for part, gate in (("gate", "true"), ("down", "false")):
        parts.append(f"""
kernel void ms_nvfp4_{part}_lazy(EXPERT) {{
    if (g.y >= a.n_runs[0]) return;
    uint len = a.run_len[g.y];
""")
        for rows, selected in choices.items():
            call = (f"nvfp4<{gate}>" if selected == "stock_f32"
                    else f"nvfp4_{selected}<{gate}, {rows}>")
            parts.append(f"    if (len <= {rows}u) return {call}(a,z,w,scales,outer,g,tid);\n")
        parts.append("}\n")
    return "".join(parts)


def emit_ms_nvfp4_lazy_kernels(*, profile_or_hw=None, order: OrderPolicy = OrderPolicy.EXACT) -> str:
    """Native gate and down entry points with automatic row specialization."""
    return ms_nvfp4_lazy_kernel_src(profile_or_hw=profile_or_hw, order=order)
