"""Standalone register-vector contractions. No device runtime is needed to emit.

GPU operands are contiguous, with K innermost (including the final short
packed word per row). Metadata is [N, ceil(K/group_size)]. Use group_size=K
for per-row scales. Pass unit scales for unscaled FP8, or a null scales
pointer on CUDA/HIP. NVFP4 gains are one-element buffers. Inputs must meet
the same range and finiteness preconditions as decode_weights.
"""
from __future__ import annotations

from dataclasses import dataclass
from textwrap import indent

from selkie.lower.contraction_ir import (
    CodecKind, CodecPackLayout, ContractionFamily, ContractionSchedule,
    ContractionSpec, EpilogueKind, FP8Format,
)
from selkie.lower.contraction_schedule import ScheduleCandidate, native_rejection


@dataclass(frozen=True, slots=True)
class KernelLaunch:
    symbol: str
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    shared_bytes: int
    bindings: tuple[str, ...]
    stage: str = "main"


@dataclass(frozen=True, slots=True)
class ContractionProgram:
    """The HIP VGPR hint of 60 is advisory. Measure allocation on each device.

    epilogue_stage preserves the IR label. Only the last launch writes the
    epilogue, including for split argmax marked 'stage1'.
    """
    target: str
    source: str
    compile_flags: tuple[str, ...]
    launches: tuple[KernelLaunch, ...]
    workspace_bytes: int
    schedule_id: str
    numerics_id: str
    arch: str
    strict_ulp: bool = True
    vgpr_hint: int | None = None
    epilogue_stage: str = "final"


@dataclass(frozen=True, slots=True)
class DispatchResult:
    """Source or a lazy entry point with static arguments for its native ABI."""
    mode: str
    backend: str
    target_symbol: str
    program: ContractionProgram | None
    delegate_ref: str | None
    delegate_kwargs: tuple[tuple[str, str | int], ...] = ()


def use_reg_vec(spec: ContractionSpec, schedule: ContractionSchedule, arch: str) -> bool:
    spec.validate_schedule(schedule)
    if schedule.dispatch_family == ContractionFamily.REG_VEC:
        return True
    reason = native_rejection(spec, schedule, arch)
    if reason:
        raise ValueError(reason)
    return False


def _ceil(n, d):
    return (n + d - 1) // d


def _validate(spec, schedule):
    spec.validate_schedule(schedule)
    if schedule.dispatch_family != ContractionFamily.REG_VEC:
        raise ValueError("REG_VEC requires bm <= 8. Use backend contraction_dispatch for matrix cores")


def _weights(layout: CodecPackLayout, suffix):
    if layout.codec in (CodecKind.BF16, CodecKind.FP16):
        weight = "uint16_t"
    elif layout.codec == CodecKind.FP8 or layout.pack_bits == 8:
        weight = "uint8_t"
    else:
        weight = "uint32_t"
    yield "w" + suffix, weight
    if layout.scale_dtype:
        dtype = layout.scale_dtype
        yield "scales" + suffix, _storage(dtype) if dtype in ("f32", "f16", "bf16") else "uint8_t"
    if layout.zero_mode in ("offset", "zero_point"):
        yield "zeros" + suffix, _storage(layout.scale_dtype) if layout.zero_mode == "offset" else "uint8_t"
    if layout.tensor_scale_dtype:
        yield "tensor_scale" + suffix, "float"


def _storage(dtype):
    return "float" if dtype == "f32" else "uint16_t"


def _buffers(spec, schedule, stage):
    """Ordered input and output maps shared by the ABI and source generators."""
    inputs, outputs = {}, {}
    split = schedule.split_k > 1
    partials = {"partial": "float"}
    if spec.rhs_up_layout:
        partials["partial_up"] = "float"
    if stage in ("main", "stage1"):
        inputs["x"] = _storage(spec.lhs_dtype)
        inputs.update(_weights(spec.rhs_layout, ""))
        if spec.rhs_up_layout:
            inputs.update(_weights(spec.rhs_up_layout, "_up"))
        if split:
            return inputs, partials
    elif stage in ("merge", "stage2", "final") and split:
        inputs.update(partials)
    else:
        raise ValueError(f"invalid launch stage {stage!r} for split_k={schedule.split_k}")
    kind = spec.epilogue.kind
    if kind in (EpilogueKind.BIAS, EpilogueKind.RESIDUAL):
        inputs[kind.value] = "float"
    if kind == EpilogueKind.ARGMAX_PARTIAL:
        outputs.update(out="float", indices="int32_t")
    else:
        outputs["out"] = _storage(spec.epilogue.out_dtype)
    return inputs, outputs


def make_bindings(spec: ContractionSpec, schedule: ContractionSchedule, *,
                  stage: str = "main") -> tuple[str, ...]:
    """GPU pointer order. Append M, N, K as int32 scalars (constant buffers in MSL)."""
    _validate(spec, schedule)
    inputs, outputs = _buffers(spec, schedule, stage)
    return (*inputs, *outputs)


def _program(spec, schedule, target, arch, source, launches, flags=()):
    return ContractionProgram(
        target, source, flags, tuple(launches), spec.workspace_bytes(schedule),
        ScheduleCandidate(schedule).schedule_id, spec.digest(), arch,
        strict_ulp=target != "pallas", vgpr_hint=60 if target == "hip" else None,
        epilogue_stage=spec.epilogue.stage,
    )


def _flags(target, arch):
    if target == "cuda":
        return ("-std=c++17", "-O3", f"-arch={arch}", "--fmad=false", "--ftz=false",
                "--prec-div=true", "--prec-sqrt=true", "-Xptxas=-v,-warn-spills")
    if target == "hip":
        return ("-x", "hip", "-std=c++17", "-O3", f"--offload-arch={arch}",
                "-fno-fast-math", "-ffp-contract=off", "-Xclang",
                "-fdenormal-fp-math=ieee", "--genco")
    return ("-std=metal4." + arch[-1], "-fno-fast-math", "MTLMathModeSafe")


_CUDA = r"""#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
DEV float mul32(float a, float b) { return __fmul_rn(a, b); }
DEV float add32(float a, float b) { return __fadd_rn(a, b); }
DEV unsigned nibble(unsigned word, unsigned shift) {
    unsigned q;
    asm("lop3.b32 %0, %1, 15, 0, 0xc0;" : "=r"(q) : "r"(word >> shift));
    return q;
}
DEV float shfl_xor8(float v, int d) { return __shfl_xor_sync(0xffffffffu, v, d, 8); }
#define XOR32(v,d) __shfl_xor_sync(0xffffffffu, v, d, 32)
"""

_HIP = """#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#pragma STDC FP_CONTRACT OFF
#define DEV __device__ __forceinline__
DEV float mul32(float a, float b) { return a * b; }
DEV float add32(float a, float b) { return a + b; }
DEV unsigned nibble(unsigned word, unsigned shift) {
#if defined(__HIP__) && !__has_builtin(__builtin_amdgcn_ubfe)
    return (word >> shift) & 15u;
#else
    return __builtin_amdgcn_ubfe(word, shift, 4);
#endif
}
DEV float shfl_xor8(float v, int d) { return __shfl_xor(v, d, 8); }
#define XOR32(v,d) __shfl_xor(v, d, 32)
"""

_DEVICE_BITS = """DEV unsigned bits(float v) { return __float_as_uint(v); }
DEV float fp32(unsigned v) { return __uint_as_float(v); }
DEV float widen_half(unsigned short q) { return __half2float(__ushort_as_half(q)); }
DEV unsigned short pack_half(float v) { return __half_as_ushort(__float2half_rn(v)); }
DEV float exp_neg_abs(float v) { return expf(-fabsf(v)); }
"""

_METAL = """#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
#define DEV inline
DEV float mul32(float a, float b) { return a * b; }
DEV float add32(float a, float b) { return a + b; }
DEV uint bits(float v) { return as_type<uint>(v); }
DEV float fp32(uint v) { return as_type<float>(v); }
DEV float widen_half(ushort q) { return float(as_type<half>(q)); }
DEV ushort pack_half(float v) { return as_type<ushort>(half(v)); }
DEV float exp_neg_abs(float v) { return precise::exp(-fabs(v)); }
DEV ushort4 unpack4(uint word) {
    return ushort4(uint4(word) >> uint4(0, 4, 8, 12)) & ushort4(15);
}
DEV uint nibble(uint word, uint shift) {
    return unpack4(word >> (shift & 16u))[(shift >> 2) & 3u];
}
DEV float shfl_xor8(float v, int d) { return simd_shuffle_xor(v, ushort(d)); }
#define XOR32(v,d) simd_shuffle_xor(v, ushort(d))
"""

_COMMON = """DEV unsigned short pack_bf16(float v) {
    unsigned u = bits(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
DEV float e2m1(unsigned q) {
    unsigned m = q & 7u;
    unsigned mag = m == 0 ? 0 : m == 1 ? 0x3f000000u : ((m + 252u) << 22);
    return fp32(((q & 8u) << 28) | mag);
}
DEV float leaf(float p0, float p1, float p2, float p3) {
    float v = add32(add32(p0, p1), add32(p2, p3));
    v = add32(v, shfl_xor8(v, 4));
    v = add32(v, shfl_xor8(v, 2));
    return add32(v, shfl_xor8(v, 1));
}
"""


def _fp8(fmt):
    uz = fmt == FP8Format.E4M3FNUZ
    nan = "q == 128u" if uz else "m == 127u"
    return f"""DEV float {fmt.value}(unsigned q) {{
    unsigned m = q & 127u;
    unsigned normal = (m + {(119 if uz else 120) * 8}u) << 20;
    unsigned mag = m < 8u ? bits(mul32(float(m), 0x1p-{10 if uz else 9}f)) : normal;
    return fp32(((q & 128u) << 24) | ({nan} ? 0x7fc00000u : mag));
}}
"""


def _widen(dtype, value):
    if dtype == "bf16":
        return f"fp32(unsigned({value}) << 16)"
    if dtype == "f32":
        return value
    return f"widen_half({value})"


def _row_bases(layout, suffix):
    packed = layout.codec in (CodecKind.Q4_G64, CodecKind.AWQ_U4, CodecKind.NVFP4)
    width = layout.pack_bits // 4
    stride = f"((K + {width - 1}) / {width})" if packed else "K"
    yield f"const size_t row_w{suffix} = size_t(n)*{stride};"
    if layout.scale_dtype:
        group = layout.group_size
        yield f"const size_t row_g{suffix} = size_t(n)*((K + {group - 1}) / {group});"


def _metadata(layout, suffix, metal):
    scales = "scales" + suffix
    gain = f"{scales}[g]"
    if layout.codec == CodecKind.NVFP4:
        gain = f"mul32({layout.fp8_format.value}({gain}), tensor_scale{suffix}[0])"
    elif layout.codec == CodecKind.FP8:
        mx = layout.scale_dtype == "e8m0"
        if not metal:
            gain = f"{scales} ? {gain} : {'127u' if mx else '1.0f'}"
        if mx:
            yield f"unsigned exponent = {gain};"
            gain = "fp32(exponent == 0 ? 0x00400000u : exponent << 23)"
    else:
        gain = _widen(layout.scale_dtype, gain)
    yield f"scale = {gain};"
    if layout.zero_mode == "offset":
        yield "zero = " + _widen(layout.scale_dtype, f"zeros{suffix}[g]") + ";"
    elif layout.zero_mode == "zero_point":
        yield f"zero = zeros{suffix}[g];"


def _decode(layout, suffix, metal, tail):
    """Decode a four-aligned K slice once for all BM rows. k0 is in bounds."""
    codec = layout.codec
    w, base = "w" + suffix, "row_w" + suffix
    lines, body = [], ["unsigned k = k0 + j;"]
    if tail:
        body.append("if (k >= K) continue;")
    if layout.scale_dtype:
        group = layout.group_size
        loads = list(_metadata(layout, suffix, metal))
        lines += [f"size_t g = row_g{suffix} + k0 / {group};", "float scale;"]
        if layout.zero_mode in ("offset", "zero_point"):
            lines.append("float zero;" if codec == CodecKind.Q4_G64 else "int zero;")
        lines.extend(loads)
        # Non-aligned groups can end inside the lane, even when larger than four.
        if group % 4:
            body += [f"if (j && k % {group} == 0) {{", "    ++g;",
                     *("    " + load for load in loads), "}"]
    if codec in (CodecKind.BF16, CodecKind.FP16):
        expr = _widen(codec.value, f"{w}[{base} + k]")
    elif codec == CodecKind.FP8:
        expr = f"mul32({layout.fp8_format.value}({w}[{base} + k]), scale)"
    else:
        if layout.pack_bits == 8:
            lines += [f"size_t pos = {base} + k0/2;", f"unsigned word = {w}[pos];",
                      ("if (k0 + 2 < K) " if tail else "") + f"word |= unsigned({w}[pos + 1]) << 8;"]
            shift = "4*(k & 3)"
        else:
            lines.append(f"unsigned word = {w}[{base} + k0/8];")
            shift = ("4*((k & 1)*4 + ((k & 7) >> 1))" if layout.order == "awq_interleaved"
                     else "4*(k & 7)")
        body.append(f"unsigned q = nibble(word, {shift});")
        if codec == CodecKind.Q4_G64:
            expr = "mul32(float(q), scale)"
            if layout.zero_mode == "offset":
                expr = f"add32({expr}, zero)"
        elif codec == CodecKind.AWQ_U4:
            expr = "mul32(float(int(q) - zero), scale)"
        else:
            expr = "mul32(e2m1(q), scale)"
    body.append(f"wt{suffix}[j] = {expr};")
    lines += ["#pragma unroll", "for (int j = 0; j < 4; ++j) {",
              indent("\n".join(body), "    "), "}"]
    return "{\n" + indent("\n".join(lines), "    ") + "\n}"


def _activation(dtype, metal, tail):
    """Called only for a live row and lane. Odd row strides can misalign x."""
    value = _widen(dtype, "x[size_t(m)*K + k0 + j]")
    if tail:
        value = f"k0 + j < K ? {value} : 0.0f"
    scalar = f"#pragma unroll\nfor (int j = 0; j < 4; ++j) a[j] = {value};"
    if dtype != "f32":
        return scalar
    space = "device " if metal else ""
    aligned = "__builtin_is_aligned(p, 16)" if metal else "(reinterpret_cast<uintptr_t>(p) & 15u) == 0"
    return f"""{space}const float *p = x + size_t(m)*K + k0;
if (k0 + 3 < K && {aligned}) {{
    float4 v = *reinterpret_cast<{space}const float4 *>(p);
    a[0] = v.x; a[1] = v.y; a[2] = v.z; a[3] = v.w;
}} else {{
{indent(scalar, "    ")}
}}"""


def _fold(name, count, metal):
    # Specialize the trailing-ones loop so every stack subscript is constant.
    # For i == count - 1 all bits are set and the root bypasses the stack.
    space = "thread " if metal else ""
    lines = [f"DEV float {name}({space}float *st, int i, float acc) {{"]
    for bit in range(count.bit_length() - 1):
        lines += [f"    if (!(i & {1 << bit})) {{ st[{bit}] = acc; return acc; }}",
                  f"    acc = add32(st[{bit}], acc);"]
    return "\n".join([*lines, "    return acc;", "}\n"])


def _signature(launch, spec, schedule, metal):
    inputs, outputs = _buffers(spec, schedule, launch.stage)
    params = []
    for i, (name, dtype) in enumerate((inputs | outputs).items()):
        const = "const " if name in inputs else ""
        if metal:
            typ = {"uint16_t": "ushort", "uint8_t": "uchar", "uint32_t": "uint",
                   "int32_t": "int", "float": "float"}[dtype]
            params.append(f"device {const}{typ} *{name} [[buffer({i})]]")
        else:
            params.append(f"{const}{dtype} *{name}")
    if metal:
        head = "kernel"
        base = len(params)
        params.extend(f"constant int &{var} [[buffer({base + j})]]" for j, var in enumerate("MNK"))
        params.extend(("uint3 bid [[threadgroup_position_in_grid]]",
                       "uint tid [[thread_index_in_threadgroup]]"))
    else:
        head = 'extern "C" __global__'
        params.append("int M, int N, int K")
    return head + " void " + launch.symbol + "(\n    " + ",\n    ".join(params) + ") {\n"


def _reduce(spec, schedule, merge, metal):
    active, chunk = spec.split_partition(schedule)
    suffixes = ("", "_up") if spec.rhs_up_layout else ("",)
    count = active if merge else chunk
    depth = max(1, count.bit_length() - 1)
    lines = [f"float st{s}[BM][{depth}], root{s}[BM];" for s in suffixes]
    if not merge:
        for s in suffixes:
            lines.extend(_row_bases(spec.rhs_up_layout if s else spec.rhs_layout, s))
    lines.append(f"for (int i = 0; i < {count}; ++i) {{")
    if merge:
        lines.extend(["    #pragma unroll", "    for (int r = 0; r < BM; ++r) {",
                      "        int m = m0 + r;",
                      "        size_t offset = (size_t(i)*M + m)*N + n;"])
        for s in suffixes:
            lines.append(f"        float a{s} = valid && m < M ? partial{s}[offset] : 0.0f;")
            lines.append(f"        root{s}[r] = fold_splits(st{s}[r], i, a{s});")
        return "\n".join([*lines, "    }", "}"])

    tail = spec.k % 4 != 0
    lines.append(f"    unsigned k0 = (split*{chunk} + i)*32 + sub*4;")
    lines.append("    bool live = valid && " + ("k0 < K;" if tail else "k0 + 3 < K;"))
    for s in suffixes:
        lines.append(f"    float wt{s}[4] = {{0.0f}};")
    lines.append("    if (live) {")
    for s in suffixes:
        layout = spec.rhs_up_layout if s else spec.rhs_layout
        lines.append(indent(_decode(layout, s, metal, tail), "        "))
    lines.extend(["    }", "    #pragma unroll",
                  "    for (int r = 0; r < BM; ++r) {",
                  "        int m = m0 + r;", "        float a[4] = {0.0f};",
                  "        if (live && m < M) {",
                  indent(_activation(spec.lhs_dtype, metal, tail), "            "),
                  "        }"])
    for s in suffixes:
        products = ", ".join(f"mul32(a[{j}], wt{s}[{j}])" for j in range(4))
        lines.append(f"        float v{s} = leaf({products});")
    lines.append("        if (sub == 0) {")
    for s in suffixes:
        lines.append(f"            root{s}[r] = fold_leaves(st{s}[r], i, v{s});")
    return "\n".join([*lines, "        }", "    }", "}"])


def _write(spec, partial):
    if partial:
        lines = ["size_t offset = (size_t(split)*M + m)*N + n;", "partial[offset] = root[r];"]
        if spec.rhs_up_layout:
            lines.append("partial_up[offset] = root_up[r];")
        return "\n".join(lines)
    kind = spec.epilogue.kind
    lines = ["float y = root[r];"]
    if kind == EpilogueKind.BIAS:
        lines.append("y = add32(y, bias[n]);")
    elif kind == EpilogueKind.RESIDUAL:
        lines.append("y = add32(y, residual[size_t(m)*N + n]);")
    elif kind == EpilogueKind.DUAL_SWIGLU:
        lines += ["float e = exp_neg_abs(y);",
                  "float p = (y >= 0.0f ? 1.0f : e) / add32(1.0f, e);",
                  "y = mul32(mul32(y, p), root_up[r]);"]
    dtype = spec.epilogue.out_dtype
    result = "y" if dtype == "f32" else "pack_bf16(y)" if dtype == "bf16" else "pack_half(y)"
    return "\n".join([*lines, f"out[size_t(m)*N + n] = {result};"])


_ARGMAX = """DEV bool wins(float a, int ai, float b, int bi) {
    // As in argmax, the first NaN wins over all numeric values.
    if (a != a) return b == b || ai < bi;
    return a > b || (a == b && ai < bi);
}
"""

_WINNER = """#pragma unroll
for (int r = 0; r < BM; ++r) {
    float val = best[r];
    int idx = best_idx[r];
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        float v = XOR32(val, d);
        int j = XOR32(idx, d);
        if (wins(v, j, val, idx)) {
            val = v;
            idx = j;
        }
    }
    if (lane == 0 && tile*32 < N && m0 + r < M) {
        size_t pos = size_t(m0 + r)*((N + 31)/32) + tile;
        out[pos] = val;
        indices[pos] = idx;
    }
}"""


def _kernel(launch, spec, schedule, metal):
    merge = launch.stage == "merge"
    partial = schedule.split_k > 1 and not merge
    argmax = not partial and spec.epilogue.kind == EpilogueKind.ARGMAX_PARTIAL
    bid = "bid" if metal else "blockIdx"
    lines = [] if metal else ["int tid = threadIdx.x;"]
    lines.extend([f"constexpr int BM = {schedule.bm};", f"int m0 = {bid}.y * BM;",
                  f"int split = {bid}.z;", "int sub = 0;" if merge else "int sub = tid & 7;"])
    reduce = _reduce(spec, schedule, merge, metal)
    if argmax:
        # Four column leads keep eight candidates each. Even the inactive
        # lanes carry a sentinel pair through every width-32 shuffle.
        lines.extend(["int lane = tid & 31;",
                      f"int tile = {bid}.x * {launch.block[0] // 32} + (tid >> 5);",
                      "float best[BM];", "int best_idx[BM];", "#pragma unroll",
                      "for (int r = 0; r < BM; ++r) {",
                      "    best[r] = fp32(0xff800000u);", "    best_idx[r] = 0x7fffffff;", "}",
                      f"for (int c = 0; c < {1 if merge else 8}; ++c) {{",
                      "    int n = tile*32 + " + ("lane;" if merge else "c*4 + (lane >> 3);"),
                      "    bool valid = n < N;", indent(reduce, "    "),
                      "    #pragma unroll", "    for (int r = 0; r < BM; ++r) {",
                      "        if (sub == 0 && valid && m0 + r < M &&",
                      "                wins(root[r], n, best[r], best_idx[r])) {",
                      "            best[r] = root[r];", "            best_idx[r] = n;",
                      "        }", "    }", "}", _WINNER])
    else:
        step = launch.block[0] if merge else launch.block[0] // 8
        lines.extend([f"constexpr int BN = {schedule.bn};",
                      "int col_local = " + ("tid;" if merge else "tid >> 3;"),
                      f"for (int base = 0; base < BN; base += {step}) {{",
                      f"    int n = {bid}.x * BN + base + col_local;",
                      "    bool valid = base + col_local < BN && n < N;",
                      indent(reduce, "    "), "    if (sub == 0 && valid) {",
                      "        #pragma unroll", "        for (int r = 0; r < BM; ++r) {",
                      "            int m = m0 + r;", "            if (m < M) {",
                      indent(_write(spec, partial), "                "),
                      "            }", "        }", "    }", "}"])
    return _signature(launch, spec, schedule, metal) + indent("\n".join(lines), "    ") + "\n}\n"


def _gpu_launch(spec, schedule, wave, stage):
    merge = stage == "merge"
    active, _ = spec.split_partition(schedule)
    argmax = spec.epilogue.kind == EpilogueKind.ARGMAX_PARTIAL
    if argmax and (merge or schedule.split_k == 1):
        threads = width = wave if merge else schedule.waves_tg * wave
    else:
        width = schedule.bn
        threads = min(256, _ceil(width, wave) * wave) if merge else schedule.waves_tg * wave
    if threads > 1024:
        raise ValueError("waves_tg exceeds the threadgroup limit")
    grid = (_ceil(spec.n, width), _ceil(spec.m, schedule.bm), 1 if merge else active)
    return KernelLaunch("contraction_" + stage, grid, (threads, 1, 1), 0,
                        make_bindings(spec, schedule, stage=stage), stage)


def emit_contraction(spec: ContractionSpec, schedule: ContractionSchedule, target: str = "cuda",
                     *, arch: str | None = None) -> ContractionProgram:
    """Emit a standalone translation unit specialized to this shape and schedule."""
    _validate(spec, schedule)
    if target == "pallas":
        return emit_pallas_contraction(spec, schedule, arch=arch or "v6e")
    metal = target == "metal"
    if target == "cuda":
        arch = arch or "sm_89"
        if arch.startswith("sm") and arch[2:].isdigit():
            arch = "sm_" + arch[2:]
        header = _CUDA + _DEVICE_BITS
    elif target == "hip":
        arch = arch or "gfx942"
        header = _HIP + _DEVICE_BITS
    elif metal:
        arch = arch or "metal40"
        if arch in ("apple9", "apple10"):
            arch = "metal40"
        if arch not in ("metal40", "metal41"):
            raise ValueError("expected metal40 or metal41")
        version = 410 if arch == "metal41" else 400
        header = f"#if __METAL_VERSION__ < {version}\n#error Requires Metal {version}\n#endif\n" + _METAL
    else:
        raise ValueError(f"unsupported contraction target {target!r}")
    wave = 64 if target == "hip" and arch.startswith("gfx9") else 32
    active, chunk = spec.split_partition(schedule)
    pieces = [header, _COMMON, _fold("fold_leaves", chunk, metal)]
    formats = {layout.fp8_format for layout in (spec.rhs_layout, spec.rhs_up_layout) if layout}
    for fmt in FP8Format:
        if fmt in formats:
            pieces.append(_fp8(fmt))
    if spec.epilogue.kind == EpilogueKind.ARGMAX_PARTIAL:
        pieces.append(_ARGMAX)
    stages = ["main"]
    if schedule.split_k > 1:
        pieces.append(_fold("fold_splits", active, metal))
        stages.append("merge")
    launches = [_gpu_launch(spec, schedule, wave, stage) for stage in stages]
    pieces.extend(_kernel(launch, spec, schedule, metal) for launch in launches)
    return _program(spec, schedule, target, arch, "\n".join(pieces), launches, _flags(target, arch))


# The generated module accepts the same packed inputs as the GPU ABI. JAX
# handles layout conversion and the output fence outside the VMEM kernel.
_PALLAS = '''
def _widen(x, dtype):
    if dtype == "bf16":
        return (x.astype(jnp.uint32) << 16).view(jnp.float32)
    if dtype in ("fp16", "f16"):
        return x.view(jnp.float16).astype(jnp.float32)
    return x.astype(jnp.float32)


def _fp8(q, bias):
    q = q.astype(jnp.uint32)
    m = q & 127
    normal = (m + ((127 - bias) << 3)) << 20
    tiny = (m.astype(jnp.float32) * jnp.float32(2**(-bias - 2))).view(jnp.uint32)
    nan = (q == 128) if bias == 8 else (m == 127)
    mag = jnp.where(nan, jnp.uint32(0x7fc00000), jnp.where(m < 8, tiny, normal))
    return (mag | ((q & 128) << 24)).view(jnp.float32)


def _decode(layout, w, scales=None, zeros=None, tensor_scale=None):
    codec, group, width, interleaved, bias, scale_dtype = layout
    if codec in ("bf16", "fp16"):
        return _widen(w, codec)
    def groups(a):
        return jnp.broadcast_to(a, (N, (K + group - 1)//group)).repeat(group, axis=1)[:, :K]
    if codec == "fp8":
        f = _fp8(w, bias)
        if scales is None:
            return f
        if scale_dtype == "e8m0":
            s = scales.astype(jnp.uint32)
            scales = jnp.where(s == 0, jnp.uint32(0x00400000), s << 23).view(jnp.float32)
        return f * groups(scales)
    order = (0, 4, 1, 5, 2, 6, 3, 7) if interleaved else tuple(range(width//4))
    shifts = jnp.asarray(order, jnp.uint32) * 4
    q = ((w.astype(jnp.uint32)[..., None] >> shifts) & 15).reshape(N, -1)[:, :K]
    if codec == "nvfp4":
        table = jnp.asarray([0, .5, 1, 1.5, 2, 3, 4, 6], jnp.float32)
        mag = table[q & 7]
        return jnp.where((q & 8) != 0, -mag, mag) * groups(_fp8(scales, bias) * tensor_scale)
    q = q.astype(jnp.float32)
    scales = _widen(scales, scale_dtype)
    if codec == "awq_u4":
        return (q - groups(zeros).astype(jnp.float32)) * groups(scales)
    values = q * groups(scales)
    return values if zeros is None else values + groups(_widen(zeros, scale_dtype))


def _ctz(values):
    stack = []
    for i in range(values.shape[0]):
        acc = values[i]
        bit = 0
        while (i >> bit) & 1:
            acc = stack.pop() + acc
            bit += 1
        stack.append(acc)
    return stack[0]


def _leaves(a, w):
    p = a[..., :, None] * w[..., None, :]
    p = p.reshape(BATCH, 8, 4, TM, TN)
    v = (p[:, :, 0] + p[:, :, 1]) + (p[:, :, 2] + p[:, :, 3])
    for d in (4, 2, 1):
        v = v[:, :d] + v[:, d:]
    return _ctz(v[:, 0])


def _panel(a, size, tile):
    padded = jnp.pad(a, ((0, size - a.shape[0]), (0, ACTIVE*CHUNK*32 - K)))
    return padded.reshape(size//tile, tile, ACTIVE, STEPS, BATCH, 32).transpose(0, 2, 3, 4, 5, 1)


def _main(x, weights, interpret):
    # Stream BK panels in order. Scratch holds only the live left children.
    depth = STEPS.bit_length() - 1
    def kernel(a, *refs):
        count = len(weights)
        step = pl.program_id(3)
        lhs = a[...]
        for t in range(count):
            acc = _leaves(lhs, refs[t][...])
            for bit in range(depth):
                st = refs[2*count + t*depth + bit]
                mask = (1 << bit) - 1
                @pl.when(step == 0)
                def init():
                    st[...] = jnp.zeros((TM, TN), jnp.float32)
                @pl.when((step & (2*mask + 1)) == mask)
                def push():
                    st[...] = acc
                acc = jnp.where((step & (1 << bit)) != 0, st[...] + acc, acc)
            @pl.when(step == STEPS - 1)
            def publish():
                refs[count + t][...] = acc

    def panel(tile, index):
        return pl.BlockSpec((None, None, None, BATCH, 32, tile), index)
    xs = panel(TM, lambda i, j, s, p: (i, s, p, 0, 0, 0))
    ws = panel(TN, lambda i, j, s, p: (j, s, p, 0, 0, 0))
    output = pl.BlockSpec((None, TM, TN), lambda i, j, s, p: (s, i, j))
    shape = jax.ShapeDtypeStruct((ACTIVE, MP, NP), jnp.float32)
    count = len(weights)
    call = pl.pallas_call(
        kernel, grid=(MP//TM, NP//TN, ACTIVE, STEPS),
        in_specs=(xs,) + (ws,)*count, out_specs=(output,)*count, out_shape=(shape,)*count,
        scratch_shapes=(pltpu.VMEM((TM, TN), jnp.float32),)*(depth*count),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel", "arbitrary")),
        interpret=interpret)
    result = call(_panel(x, MP, TM), *(_panel(w, NP, TN) for w in weights))
    return tuple(a[:, :M, :N] for a in result)


def _merge(partials, interpret):
    def kernel(*refs):
        for t in range(len(partials)):
            refs[len(partials) + t][...] = _ctz(refs[t][...])
    ins = pl.BlockSpec((ACTIVE, TM, TN), lambda i, j: (0, i, j))
    outs = pl.BlockSpec((TM, TN), lambda i, j: (i, j))
    shape = jax.ShapeDtypeStruct((MP, NP), jnp.float32)
    count = len(partials)
    call = pl.pallas_call(kernel, grid=(MP//TM, NP//TN), in_specs=(ins,)*count,
                          out_specs=(outs,)*count, out_shape=(shape,)*count, interpret=interpret)
    result = call(*(jnp.pad(p, ((0, 0), (0, MP-M), (0, NP-N))) for p in partials))
    return tuple(a[:M, :N] for a in result)


def _finish(y, up=None, bias=None, residual=None):
    if KIND == "bias":
        y = y + bias
    elif KIND == "residual":
        y = y + residual
    elif KIND == "dual_swiglu":
        e = jnp.exp(-jnp.abs(y))
        y = (y * (jnp.where(y >= 0, jnp.float32(1), e) / (jnp.float32(1) + e))) * up
    elif KIND == "argmax_partial":
        tiles = jnp.pad(y, ((0, 0), (0, -N % 32)), constant_values=-jnp.inf).reshape(M, -1, 32)
        idx = jnp.argmax(tiles, axis=-1).astype(jnp.int32)
        vals = jnp.take_along_axis(tiles, idx[..., None], axis=-1)[..., 0]
        return vals, idx + jnp.arange(tiles.shape[1], dtype=jnp.int32)*32
    if OUT == "bf16":
        u = y.view(jnp.uint32)
        r = u + 0x7fff + ((u >> 16) & 1)
        return jnp.where(jnp.isnan(y), 0x7fc0, r >> 16).astype(jnp.uint16)
    if OUT == "f32":
        return y
    return y.astype(jnp.float16).view(jnp.uint16)
'''


def _pallas_weight(layout, suffix):
    settings = (layout.codec.value, layout.group_size, layout.pack_bits,
                layout.order == "awq_interleaved",
                8 if layout.fp8_format == FP8Format.E4M3FNUZ else 7, layout.scale_dtype)
    names = [name for name, _ in _weights(layout, suffix)]
    if layout.tensor_scale_dtype:
        names.insert(-1, "None")
    return f"_decode({settings!r}, {', '.join(names)})"


def emit_pallas_contraction(spec: ContractionSpec, schedule: ContractionSchedule, *,
                            arch: str = "v6e") -> ContractionProgram:
    """Emit callable Python stages. Pass input bindings, receive output buffers by return."""
    _validate(spec, schedule)
    arch = arch.removeprefix("tpu_")
    active, chunk = spec.split_partition(schedule)
    # Bound live products to 8 * 32 native tiles, even for unusually large BK.
    batch = 1 << (min(chunk, schedule.bk // 32, 8).bit_length() - 1)
    rows, cols = _ceil(spec.m, 8), _ceil(spec.n, 128)
    source = f"""import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

BM, BK = {schedule.bm}, {schedule.bk}
TM, TN, TK = (max(8, BM), 128, BK)
M, N, K = {spec.m}, {spec.n}, {spec.k}
MP, NP = {rows}*TM, {cols}*TN
ACTIVE, CHUNK, BATCH, STEPS = {active}, {chunk}, {batch}, {chunk // batch}
KIND, OUT = {spec.epilogue.kind.value!r}, {spec.epilogue.out_dtype!r}
"""
    code = [source, _PALLAS]
    launches = []
    for stage in (("main", "merge") if schedule.split_k > 1 else ("main",)):
        ins, outs = _buffers(spec, schedule, stage)
        symbol = "contraction_" + stage
        grid = (rows, cols, active if stage == "main" else 1)
        launches.append(KernelLaunch(symbol, grid, (8, 128, schedule.bk), 0, (*ins, *outs), stage))
        code.append(f"def {symbol}({', '.join(ins)}, *, interpret=False):")
        if stage == "main":
            weights = [_pallas_weight(spec.rhs_layout, "")]
            if spec.rhs_up_layout:
                weights.append(_pallas_weight(spec.rhs_up_layout, "_up"))
            code.append(f"    weights = ({', '.join(weights)},)")
            code.append(f"    parts = _main(_widen(x, {spec.lhs_dtype!r}), weights, interpret)")
            if schedule.split_k > 1:
                code.append("    return parts" if spec.rhs_up_layout else "    return parts[0]")
                continue
            code.append("    values = tuple(p[0] for p in parts)")
        else:
            partials = "partial, partial_up" if spec.rhs_up_layout else "partial"
            code.append(f"    values = _merge(({partials},), interpret)")
        extra = "".join(f", {name}={name}" for name in ("bias", "residual") if name in ins)
        code.append(f"    return _finish(*values{extra})")
    return _program(spec, schedule, "pallas", arch, "\n".join(code) + "\n", launches)
