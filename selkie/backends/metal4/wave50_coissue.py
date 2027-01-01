"""Opt-in Apple10 SAME_TG_SIMT_EPILOGUE dense BF16 probes and CPU references."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import re
import struct
import subprocess
import tempfile
from typing import TYPE_CHECKING

import numpy as np

from ...contracts import OrderPolicy
from ...numeric import bf16_fence_np, swar_e4m3fn_pack


APPLE10_MAX_TG_BYTES = 16384
APPLE10_MAX_REGS = 128
APPLE10_OVERLAP_FP32 = 0.870
APPLE10_OVERLAP_FP16 = 0.697
APPLE10_SERIAL_DRAIN_US = 7.0
SUPPORTED_QUANT_GROUPS = (8, 16, 32, 64, 128)
QUANT_FORMATS = ("int8", "fp8_e4m3fn")
EPILOGUE_LINEAR_COMB = 0
EPILOGUE_DUAL_SWIGLU = 1
EPILOGUE_SWIGLU_RESIDUAL = 2
EPILOGUE_WARP_QUANT_INT8 = 3
EPILOGUE_WARP_QUANT_FP8 = 4
EPILOGUE_SWIGLU_RESIDUAL_RMSNORM = 5
_QUANT_OPS = (EPILOGUE_WARP_QUANT_INT8, EPILOGUE_WARP_QUANT_FP8)
_SCOPE_ERROR = "G4c_MPP_EXECUTION_SCOPE"


if TYPE_CHECKING:
    from ...lower.contraction_functor import FunctorNode


@dataclass(frozen=True, slots=True)
class Wave50CoissueSpec:
    m: int = 64
    n: int = 128
    k: int = 64
    epilogue_op: int = EPILOGUE_DUAL_SWIGLU
    group_size: int = 32
    pre_quant_fence: bool = True
    scatter_mode: str = "none"
    top_k: int = 1
    execution_scope: str = "uniform"
    terminal_fusion: bool = True
    has_bias: bool = False
    has_residual: bool = False
    residual_pre_fence: bool = False
    strict_math: bool = True
    out_dtype: str = "bf16"
    split_tiles: int = 1
    alpha: float = 1.0
    eps: float = 1e-6
    prologue: tuple[FunctorNode, ...] = ()
    epilogue: tuple[FunctorNode, ...] = ()
    prologue_digest: str = ""
    epilogue_digest: str = ""

    @property
    def quant_format(self) -> str | None:
        if self.epilogue_op in _QUANT_OPS:
            return QUANT_FORMATS[_QUANT_OPS.index(self.epilogue_op)]
        return None


@dataclass(frozen=True, slots=True)
class Wave50TileConfig:
    bm: int = 64
    bn: int = 128
    bk: int = 64
    bn_per_simdgroup: int = 128
    threads: int = 128
    execution_scope: str = "execution_simdgroup"
    tg_mem_bytes: int = 0
    static_tg_bytes: int = 0
    dynamic_tg_bytes: int = 0


@dataclass(frozen=True, slots=True)
class Metal4ResourceReport:
    max_regs: int = APPLE10_MAX_REGS
    spills: int = 0
    static_tg_bytes: int = 0
    dynamic_tg_bytes: int = 0
    max_total_threads_per_tg: int = 128
    thread_execution_width: int = 32


@dataclass(frozen=True, slots=True)
class Wave50CostEstimate:
    overlap: float
    drain_credit_us: float
    exposed_simt_us: float
    unfused_bw_us: float
    barrier_stall_us: float

    @property
    def net_savings_us(self) -> float:
        return self.drain_credit_us + self.unfused_bw_us - self.exposed_simt_us - self.barrier_stall_us


def load_contraction_functor():
    """Return the optional Package A module. Propagate errors inside it."""
    name = "selkie.lower.contraction_functor"
    try:
        return import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        return None


def _tag(value):
    return str(getattr(value, "value", value)).lower()


def _scatter_error(pkg, mode, top_k, m, n):
    reason = pkg.check_scatter_legality(mode, target_arch="apple10", t=m, n=n, top_k=top_k,
                                        b_atomic=2 if mode == "atomic_bf162" else 4, l2_bytes=0)
    # Even fixed-rank gather requires dispatch buffers absent from this dense kernel.
    return "atomic_scatter_forbidden" if reason and "atomic" in mode else "scatter"


def _functor_fields(pkg, pro_dag, epi_dag, m, n):
    """Match the dense kernel's operand order, including bias before SwiGLU."""
    pro = pro_dag.nodes if pro_dag else ()
    epi = epi_dag.nodes if epi_dag else ()
    if any(node.op == "FULL_K_REDUCE" for node in pro):
        raise ValueError("full_k")
    if pro and (len(pro) != 1 or pro[0].op != "INPUT" or pro[0].coord != "MK"
                or pro[0].role not in ("x", "lhs") or pro[0].dtype != "bf16"):
        raise ValueError("unsupported_prologue")
    if epi and epi[-1].op == "SCATTER_ADD":
        raise ValueError(_scatter_error(pkg, epi[-1].scatter_mode, epi[-1].top_k, m, n))
    values = []
    op = EPILOGUE_LINEAR_COMB
    bias = residual = False
    quant = None
    for node in epi:
        args = tuple(values[-1 - d] for d in node.args)
        if node.op == "INPUT":
            role = "acc" if node.role == "gate" else node.role
            if role == "residual":
                valid = node.coord == "MN" and node.dtype == "bf16"
            else:
                valid = (role in ("acc", "up", "bias") and node.dtype in ("f32", "fp32")
                         and node.coord == ("N" if role == "bias" else "MN"))
            if not valid:
                raise ValueError("unsupported_operand")
            values.append(role)
        elif node.op == "DUAL_SWIGLU" and args in (("acc", "up"), ("biased", "up")):
            if node.fence not in ("", "expf", "strict_expf", "fp32_expf"):
                raise ValueError("numeric_fence")
            op = EPILOGUE_DUAL_SWIGLU
            values.append("dual")
        elif node.op == "LINEAR_COMB":
            if node.fence:
                raise ValueError("numeric_fence")
            if args == ("dual", "residual") and node.act in ("", "rmsnorm"):
                residual = True
                op = EPILOGUE_SWIGLU_RESIDUAL_RMSNORM if node.act else EPILOGUE_SWIGLU_RESIDUAL
                values.append("result")
            elif not node.act and args in (("acc",), ("acc", "bias"), ("acc", "residual"),
                                           ("acc", "bias", "residual")):
                bias, residual = "bias" in args, "residual" in args
                values.append("biased" if bias and not residual else "result")
            else:
                raise ValueError("unsupported_composed_epilogue")
        elif node.op == "QUANT_INT8_TILE" and args == ("acc",):
            if node.dtype == "e4m3fnuz":
                raise ValueError("unsupported_quant_format")
            if node.fence not in ("", "rne", "fdiv.rn.f32", "pre_quant_rne_fdiv_rn", "fdiv_rn"):
                raise ValueError("numeric_fence")
            quant = node
            op = EPILOGUE_WARP_QUANT_FP8 if node.dtype in ("fp8", "e4m3fn") else EPILOGUE_WARP_QUANT_INT8
            values.append("result")
        else:
            raise ValueError("unsupported_composed_epilogue")
    if values and values[-1] in ("bias", "residual", "up"):
        raise ValueError("unsupported_operand")
    return dict(prologue=pro, epilogue=epi, epilogue_op=op, has_bias=bias, has_residual=residual,
                residual_pre_fence=False,
                prologue_digest=pkg.functor_digest(pro_dag), epilogue_digest=pkg.functor_digest(epi_dag),
                group_size=quant.group_size if quant else 32, scatter_mode="none", top_k=1,
                pre_quant_fence=quant.pre_quant_fence if quant else True,
                out_dtype="f32" if epi and not quant else "bf16")


def spec_from_functor(pro_dag, epi_dag, **overrides) -> Wave50CoissueSpec:
    """Bind immutable Package A nodes so legality can recheck the complete DAG."""
    pkg = load_contraction_functor()
    if (pkg is None or (pro_dag is not None and not isinstance(pro_dag, pkg.PrologueDAG))
            or (epi_dag is not None and not isinstance(epi_dag, pkg.EpilogueDAG))):
        raise ValueError("invalid_functor_dag")
    spec = Wave50CoissueSpec(**overrides)
    bound = _functor_fields(pkg, pro_dag, epi_dag, spec.m, spec.n)
    if any(key in overrides and overrides[key] != value for key, value in bound.items()):
        raise ValueError("functor DAG digest mismatch")
    return replace(spec, **bound)


def check_pso_reflection(pso_info: dict, *, launched_threads: int, dynamic_tg_bytes: int = 0,
                         require_regs: bool = False) -> str | None:
    regs = pso_info.get("max_regs")
    if regs is None and require_regs:
        return "missing_resource_evidence"
    if regs is not None and regs > APPLE10_MAX_REGS:
        return "regs_exceeded"
    if pso_info.get("spills", 0) != 0:
        return "spills_nonzero"
    if "static_tg_bytes" not in pso_info:
        return "missing_resource_evidence"
    static = pso_info["static_tg_bytes"]
    if min(static, dynamic_tg_bytes) < 0 or static + dynamic_tg_bytes > APPLE10_MAX_TG_BYTES:
        return "threadgroup_cap_exceeded"
    if pso_info.get("max_total_threads_per_tg", 0) < launched_threads:
        return "threads_exceeded"
    if pso_info.get("thread_execution_width") != 32:
        return "bad_simd_width"
    return None


def check_wave50_metal4_legality(spec: Wave50CoissueSpec, tile: Wave50TileConfig, *,
                                 report: Metal4ResourceReport | None = None,
                                 order: OrderPolicy | None = None, approx_firewall: bool = True,
                                 split_k: int = 1, require_resource_evidence: bool = False) -> str | None:
    pkg = load_contraction_functor()
    if pkg is None:
        return "missing_contraction_functor"
    loose = not approx_firewall and order == OrderPolicy.BOUNDED
    if not spec.strict_math and not loose:
        return "numeric_fence"
    if spec.prologue or spec.epilogue or spec.prologue_digest or spec.epilogue_digest:
        try:
            pro = pkg.PrologueDAG(spec.prologue) if spec.prologue else None
            epi = pkg.EpilogueDAG(spec.epilogue) if spec.epilogue else None
            bound = _functor_fields(pkg, pro, epi, spec.m, spec.n)
        except ValueError as exc:
            return str(exc)
        if any(getattr(spec, key) != value for key, value in bound.items()):
            return "digest_mismatch"
    if spec.epilogue_op in _QUANT_OPS and (spec.has_bias or spec.has_residual):
        return "unsupported_composed_epilogue"
    if _tag(spec.scatter_mode) != "none":
        return _scatter_error(pkg, _tag(spec.scatter_mode), spec.top_k, spec.m, spec.n)
    for scope, m, n in ((spec.execution_scope, spec.m, spec.n), (tile.execution_scope, tile.bm, tile.bn)):
        if pkg.check_mpp_execution_scope("apple10", scope, m, n):
            return _SCOPE_ERROR
    if (min(tile.static_tg_bytes, tile.dynamic_tg_bytes, tile.tg_mem_bytes) < 0 or
            max(tile.tg_mem_bytes, tile.static_tg_bytes + tile.dynamic_tg_bytes) > APPLE10_MAX_TG_BYTES):
        return "threadgroup_cap_exceeded"
    if split_k > 1 and spec.terminal_fusion:
        return "split_k_terminal_fusion"
    if spec.epilogue_op in _QUANT_OPS:
        g = spec.group_size
        reason = pkg.check_quant_legality(g, bn=tile.bn, n=spec.n, pre_quant_fence=spec.pre_quant_fence,
                                          loose=loose)
        if reason:
            return reason
        if tile.bn_per_simdgroup <= 0 or tile.bn_per_simdgroup % g:
            return "quant_group"
    if report is None:
        return "missing_resource_evidence" if require_resource_evidence else None
    return check_pso_reflection(asdict(report), launched_threads=tile.threads,
                                dynamic_tg_bytes=report.dynamic_tg_bytes, require_regs=True)


def validate_msl_legality(source: str) -> None:
    """Check the restricted Wave 50 source conventions before handing MSL to Metal."""
    source = re.sub(r"/\*.*?\*/", " ", source, flags=re.S)
    code = re.sub(r"//[^\n]*", "", source)
    if re.search(r"\bexecution_simdgroups\s*<", code):
        raise ValueError(_SCOPE_ERROR)
    def _scan_stmt(pos):
        depth = 0
        for match in re.finditer(r"[{};]|\bmatmul2d\s*<|\bgemm_tile\s*\(", code[pos:]):
            token = match.group()
            if token.startswith(("matmul2d", "gemm_tile")):
                raise ValueError(_SCOPE_ERROR)
            depth += (token == "{") - (token == "}")
            if depth <= 0:
                return pos + match.end()
        return len(code)

    # Retain the predicate through nested blocks, unbraced statements, and else branches.
    for branch in re.finditer(r"\bif\s*\(", code):
        depth = 1
        for end in range(branch.end(), len(code)):
            depth += (code[end] == "(") - (code[end] == ")")
            if not depth:
                break
        else:
            raise ValueError(_SCOPE_ERROR)
        if not re.search(r"\b(?:sg|simdgroup)\w*\b", code[branch.end():end]):
            continue
        pos = _scan_stmt(end + 1)
        while True:
            else_match = re.match(r"\s*else\b", code[pos:])
            if not else_match:
                break
            pos = _scan_stmt(pos + else_match.end())
    parts = re.split(r"//\s*(BEGIN|END)_SIMD_XOR_QUANT\b", source)
    inside = False
    for marker, block in zip(parts[1::2], parts[2::2]):
        if inside == (marker == "BEGIN"):
            raise ValueError("unpaired SIMD_XOR_QUANT marker")
        inside = marker == "BEGIN"
        if inside and "threadgroup_barrier" in re.sub(r"//[^\n]*", "", block):
            raise ValueError("threadgroup_barrier in SIMD_XOR_QUANT")
    if inside:
        raise ValueError("unpaired SIMD_XOR_QUANT marker")
    assertions = re.findall(r"static_assert\s*\(\s*sizeof\s*\([^)]*\)\s*<=\s*([^,)]+)", code)
    if not assertions or any(not re.fullmatch(r"\d+[uU]?", s.strip()) or
                             int(s.strip().rstrip("uU")) > APPLE10_MAX_TG_BYTES for s in assertions):
        raise ValueError("threadgroup_cap_exceeded")
    if "atomic_fetch" in code:
        raise ValueError("atomic_scatter_forbidden")


def estimate_coissue_cost(spec, tile, *, hw_overlap_fp32=APPLE10_OVERLAP_FP32,
                          hw_overlap_fp16=APPLE10_OVERLAP_FP16, serial_drain_us=APPLE10_SERIAL_DRAIN_US,
                          is_fp16=False, eliminated_drains=1, simt_alu_us=0.0, unfused_bw_us=0.0,
                          barrier_stall_us=0.0) -> Wave50CostEstimate:
    """Incremental savings for the supplied spec/tile timings, excluding shared GEMM work."""
    phi = hw_overlap_fp16 if is_fp16 else hw_overlap_fp32
    return Wave50CostEstimate(phi, eliminated_drains * serial_drain_us, (1 - phi) * simt_alu_us,
                              unfused_bw_us, barrier_stall_us)


def reference_quant_group(x, *, group_size, fmt="int8", pre_quant_fence=True,
                          input_dtype="bf16") -> tuple[np.ndarray, np.ndarray]:
    """Quantize the last axis. Floats are retired FP32 values, uint16 holds raw BF16 bits."""
    if fmt not in QUANT_FORMATS or type(group_size) is not int or group_size not in SUPPORTED_QUANT_GROUPS:
        raise ValueError("unsupported quant format or group size")
    x = np.asarray(x)
    if not x.ndim or not x.shape[-1] or x.shape[-1] % group_size:
        raise ValueError("quant_group")
    if input_dtype == "bf16" and x.dtype == np.uint16:
        x = (x.astype(np.uint32) << np.uint32(16)).view(np.float32)
    elif input_dtype in ("fp16", "f16"):
        x = x.astype(np.float16)
    elif input_dtype not in ("bf16", "f32", "fp32"):
        raise ValueError("unsupported input dtype")
    values = np.asarray(x, np.float32)
    if pre_quant_fence:
        values = bf16_fence_np(values)
    groups = values.reshape(*x.shape[:-1], x.shape[-1] // group_size, group_size)
    amax = np.fmax.reduce(np.abs(groups), axis=-1, initial=np.float32(0))
    scales = amax / np.float32(127 if fmt == "int8" else 448)
    with np.errstate(invalid="ignore"):
        scaled = np.divide(groups, scales[..., None], out=np.zeros_like(groups),
                           where=scales[..., None] > 0).reshape(x.shape)
    if fmt == "int8":
        codes = np.clip(np.rint(np.nan_to_num(scaled, nan=0)), -127, 127).astype(np.int8)
    else:
        codes = swar_e4m3fn_pack(scaled)
    return codes, scales


def reference_same_tg_epilogue(gate, up=None, *, epilogue_op=1, bias=None, residual=None, gamma=None,
                               eps=1e-6, strict_math=True, residual_pre_fence=False,
                               out_dtype="bf16") -> np.ndarray:
    """FP32 epilogue. For quant ops return the pre-encoder values for reference_quant_group."""
    if epilogue_op not in range(6) or out_dtype not in ("bf16", "f32", "fp32"):
        raise ValueError("unsupported epilogue or output dtype")
    h = np.asarray(gate, np.float32)
    if bias is not None:
        h = h + np.asarray(bias, np.float32)
    if epilogue_op in (EPILOGUE_DUAL_SWIGLU, EPILOGUE_SWIGLU_RESIDUAL,
                       EPILOGUE_SWIGLU_RESIDUAL_RMSNORM):
        if up is None:
            raise ValueError("SwiGLU requires up")
        if strict_math:
            e = np.exp(-np.abs(h))
            sigmoid = np.where(h >= 0, np.float32(1), e) / (np.float32(1) + e)
        else:
            with np.errstate(over="ignore"):
                sigmoid = np.float32(1) / (np.float32(1) + np.exp(-h))
        h = (h * sigmoid) * np.asarray(up, np.float32)
    if residual is not None:
        if residual_pre_fence:
            h = bf16_fence_np(h)
        h = h + np.asarray(residual, np.float32)
    if epilogue_op == EPILOGUE_SWIGLU_RESIDUAL_RMSNORM:
        inv = np.float32(1) / np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + np.float32(eps))
        if out_dtype == "bf16":
            h = bf16_fence_np(h)  # Pass one stores h in y after computing its squares.
        h = h * inv
        if gamma is not None:
            h = h * np.asarray(gamma, np.float32)
    return bf16_fence_np(h) if out_dtype == "bf16" else h


WAVE50_COISSUE_MSL = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant uint FC_EPILOGUE_OP [[function_constant(0)]];
constant bool FC_HAS_BIAS [[function_constant(1)]];
constant bool FC_HAS_RESIDUAL [[function_constant(2)]];
constant uint FC_QUANT_G [[function_constant(3)]];
constant bool FC_PRE_QUANT_FENCE [[function_constant(4)]];
constant bool FC_STRICT_MATH [[function_constant(5)]];
constant bool FC_OUT_F32 [[function_constant(6)]];
constant bool FC_RESIDUAL_PRE_FENCE [[function_constant(7)]];
constant uint FC_SPLIT_TILES [[function_constant(8)]];
constant uint FC_QUANT_FMT [[function_constant(9)]];

constant uint epi = is_function_constant_defined(FC_EPILOGUE_OP) ? FC_EPILOGUE_OP : 1u;
constant bool has_bias = is_function_constant_defined(FC_HAS_BIAS) ? FC_HAS_BIAS : false;
constant bool has_residual = is_function_constant_defined(FC_HAS_RESIDUAL) ? FC_HAS_RESIDUAL : false;
constant uint G = is_function_constant_defined(FC_QUANT_G) ? FC_QUANT_G : 32u;
constant bool pre_quant_fence = is_function_constant_defined(FC_PRE_QUANT_FENCE) ? FC_PRE_QUANT_FENCE : true;
constant bool strict_math = is_function_constant_defined(FC_STRICT_MATH) ? FC_STRICT_MATH : true;
constant bool out_f32 = is_function_constant_defined(FC_OUT_F32) ? FC_OUT_F32 : false;
constant bool residual_pre_fence = is_function_constant_defined(FC_RESIDUAL_PRE_FENCE) ? FC_RESIDUAL_PRE_FENCE : false;
constant uint fixed_tiles = is_function_constant_defined(FC_SPLIT_TILES) ? FC_SPLIT_TILES : 0u;
constant uint quant_fmt = is_function_constant_defined(FC_QUANT_FMT) ? FC_QUANT_FMT : uint(epi == 4u);

#ifdef W50_RUNNER
constant bool gemm_f32 = true;  // FP32 intermediates even if the final y is BF16.
#else
constant bool gemm_f32 = out_f32;
#endif

struct W50Params { uint M, N, K, split_tiles; float alpha, eps; };
struct W50NormTile { float sg_sq[4][16]; };

inline float bf16_to_f32(ushort b) { return as_type<float>(uint(b) << 16); }
inline ushort f32_to_bf16(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
inline float fp16_rne(float x) { return float(half(x)); }
inline float strict_sigmoid(float g) {
    if (!strict_math) return 1.0f / (1.0f + fast::exp(-g));
    float e = metal::exp(-metal::fabs(g));
    return g >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
}
inline uchar f32_to_e4m3fn(float x) {
    uint bits = as_type<uint>(x);
    uint sign = (bits >> 24) & 128u;
    if (isnan(x)) return uchar(sign | 127u);
    float mag = min(fabs(x), 448.0f);
    if (mag < 0x1p-6f) return uchar(sign | uint(rint(mag * 512.0f)));
    uint b = as_type<uint>(mag);
    uint rounded = (b + 0x7ffffu + ((b >> 20) & 1u)) >> 20;
    return uchar(sign | (rounded - 960u));
}

// Divide by a positive scale. Round the scaled significand using an exact
// residual, so a reciprocal approximation cannot change a halfway quant code.
inline float div_rn(float x, float y) {
    uint bits = as_type<uint>(x), a = bits & 0x7fffffffu, b = as_type<uint>(y);
    if (!a) return x;
    if (a >= 0x7f800000u || b >= 0x7f800000u || !b) return x / y;
    int ea = int(a >> 23), eb = int(b >> 23);
    if (!ea) { int s = int(clz(a)) - 8; a <<= s; ea = 1 - s; }
    if (!eb) { int s = int(clz(b)) - 8; b <<= s; eb = 1 - s; }
    a = (a & 0x7fffffu) | 0x800000u;
    b = (b & 0x7fffffu) | 0x800000u;
    int exponent = ea - eb + 127;
    if (a < b) { a <<= 1; --exponent; }
    uint sign = bits & 0x80000000u;
    if (exponent < -23) return as_type<float>(sign);
    if (exponent >= 255) return as_type<float>(sign | 0x7f800000u);
    float num = ldexp(float(a), min(23, 22 + exponent));
    float den = float(b);
    float q = rint(num / den);
    q += rint(fma(-q, den, num) / den);
    float rem = fma(-q, den, num);
    if (fabs(rem) * 2.0f > den || (fabs(rem) * 2.0f == den && (uint(q) & 1u)))
        q += copysign(1.0f, rem);
    return as_type<float>(sign | ((uint(max(exponent - 1, 0)) << 23) + uint(q)));
}

inline void write_value(device ushort *y, ulong i, float h, bool fp32) {
    if (fp32) reinterpret_cast<device float *>(y)[i] = h;
    else y[i] = f32_to_bf16(h);
}
inline float read_value(device const ushort *y, ulong i) {
    return out_f32 ? reinterpret_cast<device const float *>(y)[i] : bf16_to_f32(y[i]);
}

// Clamping the origin supplies a valid dummy operand to inactive edge SGs.
// Only the original, unclamped coordinates are eligible for stores.
inline auto gemm_tile(device const bfloat *x, device const bfloat *w,
                      constant W50Params &p, uint row, uint col) {
    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    uint r = min(row, p.M - 1), c = min(col, p.N - 1);
    auto xs = const_cast<device bfloat *>(x) + ulong(r) * p.K;
    auto ws = const_cast<device bfloat *>(w) + ulong(c) * p.K;
    int rows = int(min(16u, p.M - r)), cols = int(min(32u, p.N - c));
    array<int,2> stride{1, int(p.K)};
    using MatX = decltype(tensor(xs, dextents<int,2>{64, rows}, stride));
    using MatW = decltype(tensor(ws, dextents<int,2>{64, cols}, stride));
    auto acc = op.get_destination_cooperative_tensor<MatX,MatW,float>();
    #pragma unroll
    for (int j = 0; j < acc.get_capacity(); ++j)
        if (acc.is_valid_element(j)) acc[j] = 0.0f;
    for (uint k = 0; k < p.K; k += 64) {
        int width = int(min(64u, p.K - k));
        auto a = tensor(xs + k, dextents<int,2>{width, rows}, stride);
        auto b = tensor(ws + k, dextents<int,2>{width, cols}, stride);
        op.run(a, b, acc);
    }
    return acc;
}

inline float combine(float g, float u, device const float *bias, device const ushort *residual,
                     ulong i, uint col) {
    if (has_bias) g += bias[col];
    float h = epi == 0u ? g : (g * strict_sigmoid(g)) * u;
    if (has_residual) {
        if (residual_pre_fence) h = bf16_to_f32(f32_to_bf16(h));
        h += bf16_to_f32(residual[i]);
    }
    return h;
}

// A normalization TG owns all columns of 16 rows. The first pass retires
// h to y at output precision and accumulates its FP32 squares before rounding.
inline void finish_norm(threadgroup W50NormTile &t, thread float *squares,
                        device ushort *y, device const ushort *gamma, constant W50Params &p,
                        uint row, uint sg, uint lane) {
    for (uint r = 0; r < 16; ++r) {
        float sum = simd_sum(squares[r]);
        if (lane == 0) t.sg_sq[sg][r] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint r = 0; r < 16 && row + r < p.M; ++r) {
        float sum = (t.sg_sq[0][r] + t.sg_sq[1][r]) + (t.sg_sq[2][r] + t.sg_sq[3][r]);
        float inv = 1.0f / sqrt(sum / float(p.N) + p.eps);
        for (uint col = sg * 32 + lane; col < p.N; col += 128) {
            ulong i = ulong(row + r) * p.N + col;
            write_value(y, i, read_value(y, i) * inv * bf16_to_f32(gamma[col]), out_f32);
        }
    }
}

kernel void w50_same_tg_simt_epilogue(
    device const bfloat *x [[buffer(0)]], device const bfloat *w_gate [[buffer(1)]],
    device const bfloat *w_up [[buffer(2)]], device const float *bias [[buffer(3)]],
    device const ushort *residual [[buffer(4)]], device const ushort *gamma [[buffer(5)]],
    device ushort *y [[buffer(6)]], constant W50Params &p [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup W50NormTile t;
    static_assert(sizeof(t) <= 16384);
    uint row = tg.y * 16;
    uint chunks = (p.N + 127) / 128;
    uint tiles = epi == 5u ? chunks : (fixed_tiles ? fixed_tiles : max(1u, p.split_tiles));
    uint first = tg.x * tiles;
    uint end = min(chunks, first + tiles);
    float squares[16] = {};
    auto gate = gemm_tile(x, w_gate, p, row, first * 128 + sg * 32);
    for (uint s = first; s < end; ++s) {
        uint c0 = s * 128 + sg * 32;
        decltype(gate) up;
        if (epi != 0u) up = gemm_tile(x, w_up, p, row, c0);
        // Issue the next independent NAX tile ahead of the current SIMT work.
        decltype(gate) next_gate;
        if (s + 1 < end) next_gate = gemm_tile(x, w_gate, p, row, c0 + 128);
        #pragma unroll
        for (int j = 0; j < gate.get_capacity(); ++j) if (gate.is_valid_element(j)) {
            auto idx = gate.get_multidimensional_index(j);
            uint r = row + idx[1], col = c0 + idx[0];
            if (r < p.M && col < p.N) {
                ulong i = ulong(r) * p.N + col;
                float h = combine(gate[j] * p.alpha, epi == 0u ? 0.0f : up[j] * p.alpha,
                                  bias, residual, i, col);
                write_value(y, i, h, out_f32);
                if (epi == 5u) squares[idx[1]] += h * h;
            }
        }
        if (s + 1 < end) gate = next_gate;
    }
    if (epi == 5u) finish_norm(t, squares, y, gamma, p, row, sg, lane);
}

kernel void w50_unfused_gemm(
    device const bfloat *x [[buffer(0)]], device const bfloat *w [[buffer(1)]],
    device ushort *out [[buffer(2)]], constant W50Params &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {
    uint row = tg.y * 16, c0 = tg.x * 128 + sg * 32;
    auto acc = gemm_tile(x, w, p, row, c0);
    #pragma unroll
    for (int j = 0; j < acc.get_capacity(); ++j) if (acc.is_valid_element(j)) {
        auto idx = acc.get_multidimensional_index(j);
        uint r = row + idx[1], col = c0 + idx[0];
        if (r < p.M && col < p.N) write_value(out, ulong(r) * p.N + col, acc[j] * p.alpha, gemm_f32);
    }
}

kernel void w50_unfused_swiglu_res_norm(
    device const float *gate [[buffer(0)]], device const float *up [[buffer(1)]],
    device const float *bias [[buffer(2)]], device const ushort *residual [[buffer(3)]],
    device const ushort *gamma [[buffer(4)]], device ushort *y [[buffer(5)]],
    constant W50Params &p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup W50NormTile t;
    static_assert(sizeof(t) <= 16384);
    uint row = tg.y * 16;
    float squares[16] = {};
    for (uint r = 0; r < 16 && row + r < p.M; ++r) {
        for (uint col = sg * 32 + lane; col < p.N; col += 128) {
            ulong i = ulong(row + r) * p.N + col;
            float h = combine(gate[i], epi == 0u ? 0.0f : up[i], bias, residual, i, col);
            write_value(y, i, h, out_f32);
            if (epi == 5u) squares[r] += h * h;
        }
    }
    if (epi == 5u) finish_norm(t, squares, y, gamma, p, row, sg, lane);
}

// BEGIN_SIMD_XOR_QUANT
inline float simd_xor(float v, ushort mask) { return simd_shuffle_xor(v, mask); }
inline float simd_xor_amax(float local_amax, uint group_size) {
    uint span = group_size < 32u ? group_size : 32u;
    float amax = local_amax;
    for (uint mask = span >> 1; mask >= 1u; mask >>= 1)
        amax = max(amax, simd_xor(amax, ushort(mask)));
    return amax;
}

// The input pointer starts at c0 in either a retired SG row or a device row.
// All lanes shuffle, including zero-filled lanes beyond the last full group.
template <typename Row>
inline void quant_row(Row src, device uchar *q_out, device float *scales,
                      uint row, uint c0, uint N, uint lane, uint width = 128u) {
    uint span = min(G, 32u);
    uint vals_per_lane = G > 32u ? G / 32u : 1u;
    uint num_groups = N / G;
    float qmax = quant_fmt == 0u ? 127.0f : 448.0f;
    for (uint start = 0; start < width; start += 32 * vals_per_lane) {
        uint offset = start + lane * vals_per_lane;
        uint col = c0 + offset;
        float vals[4];
        float local_amax = 0.0f;
        #pragma unroll
        for (uint j = 0; j < vals_per_lane; ++j) {
            float v = col + j < N ? src[offset + j] : 0.0f;
            if (pre_quant_fence) v = bf16_to_f32(f32_to_bf16(v));
            vals[j] = v;
            local_amax = fmax(local_amax, fabs(v));
        }
        float amax = simd_xor_amax(local_amax, G);
        float scale = amax > 0.0f ? div_rn(amax, qmax) : 0.0f;
        if ((lane & (span - 1u)) == 0u && col < N)
            scales[ulong(row) * num_groups + col / G] = scale;
        #pragma unroll
        for (uint j = 0; j < vals_per_lane; ++j) if (col + j < N) {
            float z = as_type<uint>(scale) > 0u ? div_rn(vals[j], scale) : 0.0f;
            ulong i = ulong(row) * N + col + j;
            if (quant_fmt == 0u)
                reinterpret_cast<device char *>(q_out)[i] = isnan(z) ? 0 : char(clamp(rint(z), -127.0f, 127.0f));
            else q_out[i] = f32_to_e4m3fn(z);
        }
    }
}
// END_SIMD_XOR_QUANT

kernel void w50_nax_simd_xor_quant(
    device const bfloat *x [[buffer(0)]], device const bfloat *w [[buffer(1)]],
    device uchar *q_out [[buffer(2)]], device float *scales [[buffer(3)]],
    constant W50Params &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float qtile[16][128];
    static_assert(sizeof(qtile) <= 16384);
    uint row = tg.y * 16, c0 = tg.x * 128;
    // One live cooperative tensor per SIMD group, scattered once into 8 KiB TG tile.
    auto acc = gemm_tile(x, w, p, row, c0 + sg * 32);
    #pragma unroll
    for (int j = 0; j < acc.get_capacity(); ++j) if (acc.is_valid_element(j)) {
        auto idx = acc.get_multidimensional_index(j);
        qtile[idx[1]][sg * 32 + idx[0]] = acc[j] * p.alpha;
    }
    if (G <= 32u) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < 16 && row + r < p.M; ++r)
            quant_row(qtile[r] + sg * 32, q_out, scales, row + r, c0 + sg * 32, p.N, lane, 32u);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = sg; r < 16 && row + r < p.M; r += 4)
            quant_row(qtile[r], q_out, scales, row + r, c0, p.N, lane, 128u);
    }
}

kernel void w50_unfused_quant(
    device const float *values [[buffer(0)]], device uchar *q_out [[buffer(1)]],
    device float *scales [[buffer(2)]], constant W50Params &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint row = tg.y * 4 + sg, c0 = tg.x * 128;
    if (row < p.M)
        quant_row(values + ulong(row) * p.N + c0, q_out, scales, row, c0, p.N, lane);
}
"""


def compile_wave50_metallib(out_dir=None, *, sdk="macosx", metal_std=None) -> dict:
    """Build in a fresh private directory under out_dir and retain both artifacts for inspection."""
    validate_msl_legality(WAVE50_COISSUE_MSL)
    if out_dir is not None:
        Path(out_dir).mkdir(mode=0o700, parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="wave50-", dir=out_dir))
    source = root / "wave50.metal"
    air, lib = source.with_suffix(".air"), source.with_suffix(".metallib")
    source.write_text(WAVE50_COISSUE_MSL, encoding="utf-8")
    std = str(metal_std or "metal4.0").removeprefix("-std=").removeprefix("metal")
    commands = [
        ["xcrun", "-sdk", sdk, "metal", f"-std=metal{std}", "-fno-fast-math", "-c", str(source),
         "-o", str(air)],
        ["xcrun", "-sdk", sdk, "metallib", str(air), "-o", str(lib)],
    ]
    diagnostics = []
    for cmd in commands:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        except OSError as exc:
            diagnostics.append(str(exc))
            rc = 127
            break
        diagnostics.extend((proc.stdout, proc.stderr))
        rc = proc.returncode
        if rc:
            break
    return dict(out_dir=str(root), air=str(air), metallib=str(lib), returncode=rc,
                diagnostics="".join(diagnostics), air_bytes=air.stat().st_size if air.exists() else 0,
                metallib_bytes=lib.stat().st_size if lib.exists() else 0,
                sha256=sha256(lib.read_bytes()).hexdigest() if lib.exists() else None,
                source_sha256=sha256(source.read_bytes()).hexdigest())


def _runner_source(spec):
    # runner.cpp takes source + entry point, with no MTLFunctionConstantValues.
    # Fold the optional constants into the same MSL before runtime compilation.
    values = (spec.epilogue_op, spec.has_bias, spec.has_residual, spec.group_size if spec.quant_format else 32,
              spec.pre_quant_fence, spec.strict_math, spec.out_dtype != "bf16", spec.residual_pre_fence,
              spec.split_tiles, int(spec.epilogue_op == EPILOGUE_WARP_QUANT_FP8))
    source = re.sub(r"is_function_constant_defined\(FC_\w+\)", "true", WAVE50_COISSUE_MSL)

    def literal(match):
        kind, name, index = match.groups()
        value = values[int(index)]
        token = str(bool(value)).lower() if kind == "bool" else f"{int(value)}u"
        return f"constant {kind} {name} = {token};"

    source = re.sub(r"constant (\w+) (FC_\w+) \[\[function_constant\((\d+)\)\]\];", literal, source)
    return "#define W50_RUNNER\n" + source


def build_wave50_program_spec(config_or_params, tile: Wave50TileConfig | None = None, *,
                              unfused=False, **legality):
    """Return (kernels, plans, slot_ids) for direct_m4. Bind plan['params_bytes'] to params.

    Supply BF16 row-major x[M,K] and weights[N,K]. The unfused comparison always
    materializes FP32 projections. Bind unit BF16 gamma for unweighted RMSNorm.
    """
    spec = config_or_params
    if not isinstance(spec, Wave50CoissueSpec):
        if isinstance(spec, dict):
            spec = Wave50CoissueSpec(**{key.lower(): value for key, value in spec.items()})
        else:
            args = {}
            for field in fields(Wave50CoissueSpec):
                key = field.name if hasattr(spec, field.name) else field.name.upper()
                if hasattr(spec, key):
                    args[field.name] = getattr(spec, key)
            if not args:
                raise TypeError("expected a Wave 50 configuration or W50Params")
            spec = Wave50CoissueSpec(**args)
    tile = tile or Wave50TileConfig()
    error = check_wave50_metal4_legality(spec, tile, **legality)
    if error:
        raise ValueError(error)
    m, n, k = spec.m, spec.n, spec.k
    if any(type(d) is not int or not 0 < d < 2**31 for d in (m, n, k, spec.split_tiles)):
        raise ValueError("invalid Wave 50 dimensions")
    if tile.threads != 128 or legality.get("split_k", 1) != 1:
        raise ValueError("Wave 50 kernels require four SIMD groups and unsplit K")
    if spec.epilogue_op not in range(6) or spec.out_dtype not in ("bf16", "f32", "fp32"):
        raise ValueError("unsupported epilogue or output dtype")
    quant = spec.epilogue_op in _QUANT_OPS
    dual = not quant and spec.epilogue_op != EPILOGUE_LINEAR_COMB
    norm = spec.epilogue_op == EPILOGUE_SWIGLU_RESIDUAL_RMSNORM
    out_f32 = spec.out_dtype != "bf16"
    chunks = (n + 127) // 128
    tiles = chunks if norm else min(spec.split_tiles, chunks)
    spec = replace(spec, split_tiles=tiles)
    params = struct.pack("<4I2f", m, n, k, tiles, spec.alpha, spec.eps)
    sizes = dict(rcb=256, params=len(params), x=2*m*k, w_gate=2*n*k)
    if quant:
        sizes.update(q_out=m*n, scales=4*m*(n // spec.group_size))
    else:
        sizes.update(w_up=2*n*k if dual else 2, bias=4*n if spec.has_bias else 4,
                     residual=2*m*n if spec.has_residual else 2, gamma=2*n if norm else 2,
                     y=(4 if out_f32 else 2)*m*n)
    if unfused:
        sizes["gate"] = 4*m*n
        if dual:
            sizes["up"] = 4*m*n
    ids = {name: i for i, name in enumerate(sizes)}
    slots = [dict(slot_id=ids[name], storage=4, nbytes=size, align=128, wipe_on_exit=True)
             for name, size in sizes.items()]
    kernels, epochs = {}, []
    threads = (128, 1, 1)
    source = _runner_source(spec)
    validate_msl_legality(source)

    def launch(name, width, rows, inputs, outputs):
        if name not in kernels:
            kernels[name] = dict(name=name, threads=threads, source=source, support_icb=False)
        args = (*inputs, *outputs, "params")
        bindings = [dict(arg_index=i, slot_id=ids[key], byte_offset=0,
                         access="write" if key in outputs else "read") for i, key in enumerate(args)]
        op = dict(kind="launch", op_id=f"{name}_{len(epochs)}", kernel_id=name, threads=threads,
                  grid=(width, (m + rows - 1) // rows, 1), grid_policy="fixed", uses_rcb=False,
                  bindings=bindings)
        epochs.append(dict(pre_barrier=2 if epochs else 0, ops=[op]))

    extras = ("bias", "residual", "gamma")
    if unfused:
        launch("w50_unfused_gemm", chunks, 16, ("x", "w_gate"), ("gate",))
        if dual:
            launch("w50_unfused_gemm", chunks, 16, ("x", "w_up"), ("up",))
        if quant:
            launch("w50_unfused_quant", chunks, 4, ("gate",), ("q_out", "scales"))
        else:
            launch("w50_unfused_swiglu_res_norm", 1, 16, ("gate", "up" if dual else "gate", *extras),
                   ("y",))
    elif quant:
        launch("w50_nax_simd_xor_quant", chunks, 16, ("x", "w_gate"), ("q_out", "scales"))
    else:
        launch("w50_same_tg_simt_epilogue", (chunks + tiles - 1) // tiles, 16,
               ("x", "w_gate", "w_up", *extras), ("y",))
    plan = dict(bucket_m=1, slots=slots, rcb_slot=ids["rcb"], out_slot=ids["q_out" if quant else "y"],
                wipe_slots=list(ids.values()), epochs=epochs, params_bytes=params,
                segments=[dict(kind="direct", start_epoch=0, end_epoch=len(epochs))])
    return kernels, {("wave50", 1): plan}, ids
