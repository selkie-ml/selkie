"""Wave 50 CUDA fusion candidates and standalone, in-memory certification.

Dense matrices are row-major A[M,K], B[N,K], with K a positive multiple
of 32. The native TMEM path also requires whole output tiles. All 2D
contraction grids use x for N and y for M (expert blocks for grouped MoE).
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import ctypes as ct
from dataclasses import asdict, dataclass
import importlib
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np


L4_L2_BYTES = 48 << 20
L4_SMEM_POOL_BYTES = 102400
L4_SMEM_RESERVE_BYTES = 1024
L4_OPTIN_SMEM_CAP_BYTES = 101376
L4_HALF_POOL_CAP_BYTES = 50688
B300_TMEM_COLS = 512
B300_TMEM_LD_CHUNK_COLS = 16
B300_MAX_INC_VGPRS = 16
B300_SMEM_CAP_BYTES = 232448
QUANT_GROUP_SIZES = (8, 16, 32, 64, 128)
SCATTER_L2_FRACTION = 0.65
CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1
CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES = 2
CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3
CU_FUNC_ATTRIBUTE_NUM_REGS = 4
CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8


class FunctorParamsC(ct.Structure):
    _fields_ = [("ptr_aux0", ct.c_uint64), ("ptr_aux1", ct.c_uint64),
                ("ptr_idx", ct.c_uint64), ("alpha", ct.c_float), ("eps", ct.c_float)]


@dataclass(frozen=True, slots=True)
class FunctorParams:
    ptr_aux0: int = 0
    ptr_aux1: int = 0
    ptr_idx: int = 0
    alpha: float = 1.0
    eps: float = 1e-6

    def to_ctypes(self):
        return FunctorParamsC(**asdict(self))

    def pack(self):
        return bytes(self.to_ctypes())


@dataclass(frozen=True)
class Wave50ResourceReport:
    symbol: str
    threads: int
    dynamic_shared_bytes: int
    shared_size_bytes: int
    const_size_bytes: int
    local_size_bytes: int
    num_regs: int
    active_blocks_per_sm: int
    active_warps_per_sm: int
    occupancy_pct: float
    spill_store_bytes: int | None
    spill_load_bytes: int | None
    spill_bytes: int | None
    tmem_cols: int
    zero_local_gate: bool
    spill_gate_pass: bool
    max_dynamic_shared_bytes: int = 0


@dataclass(frozen=True, slots=True)
class KernelMeta:
    threads: int
    dynamic_smem_bytes: int
    tmem_cols: int
    category: str


def align32(n: int) -> int:
    return (n + 31) & ~31


def check_pair_tile_admissible(bm, bn, *, arch, dyn_smem_bytes, num_regs=0,
                               tmem_cols=0, active_blocks_per_sm=None):
    if arch == "sm_89":
        if (bm, bn) == (64, 128):
            return False, "wide_64x128_cliff"
        if dyn_smem_bytes > L4_HALF_POOL_CAP_BYTES:
            return False, "exceeds_half_pool_smem"
        if num_regs > 128:
            return False, "regs_exceed_128"
        if active_blocks_per_sm is not None and active_blocks_per_sm < 2:
            return False, "below_2_ctas_per_sm"
    if arch in ("sm_103", "sm_103a"):
        if max(align32(2 * bn), tmem_cols) > B300_TMEM_COLS:
            return False, "exceeds_tmem_cols"
        if dyn_smem_bytes > B300_SMEM_CAP_BYTES:
            return False, "exceeds_smem_cap"
    return True, ""


def check_warp_quant_admissible(bn, n, group_size):
    if type(group_size) is not int or group_size not in QUANT_GROUP_SIZES:
        return False, "unsupported_group_size"
    if bn != 128:
        return False, "requires_bn128"
    pkg = try_load_contraction_functor()
    if pkg is None:
        return False, "missing_contraction_functor"
    if pkg.check_quant_legality(group_size, bn=bn, n=n, warps_m=4, warps_n=1):
        return False, "partial_group"
    return True, ""


def check_full_k_reduce_admissible(n, bn, split_k, bm, k, elem_bytes, free_sram_bytes):
    if (n + bn - 1) // bn * split_k > 1:
        return False, "multiple_ctas"
    if bm * k * elem_bytes > free_sram_bytes:
        return False, "insufficient_sram"
    return True, ""


def select_scale_affine_mode(m, *, fanout=1, approx_firewall=True, n_ctas_n=1,
                             predicted_gain_us=0.0):
    # Both paths materialize the storage rounding fence before MMA.
    if m <= 64 and fanout == 1 and predicted_gain_us > 0:
        return "rf_pass"
    return "hoisted_rms_apply"


_BF162_ARCHES = ("sm_90", "sm_90a", "sm_103", "sm_103a")


def select_moe_scatter_mode(t, n, k_top, *, arch="sm_89", l2_bytes=0, order="EXACT",
                            approx_firewall=True, out_dtype="bf16"):
    pkg = try_load_contraction_functor()
    if pkg and n % 2 == 0 and arch.startswith("sm") and out_dtype in ("bf16", "fp16", "f16"):
        bf = out_dtype == "bf16"
        mode = pkg.ScatterMode.ATOMIC_BF162 if bf else pkg.ScatterMode.ATOMIC_F32_TWOPASS
        loose = getattr(order, "name", order) == "BOUNDED" and not approx_firewall
        if pkg.check_scatter_legality(mode, target_arch=arch, loose=loose, t=t, n=n,
                                      b_atomic=2 if bf else 4, l2_bytes=l2_bytes, top_k=k_top) is None:
            return mode.value
    return "exclusive_gather"


def try_load_contraction_functor():
    try:
        return importlib.import_module("selkie.lower.contraction_functor")
    except ModuleNotFoundError as exc:
        if exc.name != "selkie.lower.contraction_functor":
            raise
        return None


def _eligible(report, arch, bm, bn):
    if not (report.zero_local_gate and report.local_size_bytes == 0
            and report.spill_gate_pass and report.spill_bytes == 0
            and report.spill_load_bytes == report.spill_store_bytes == 0
            and report.active_blocks_per_sm > 0):
        return False
    return "_pair_" not in report.symbol or check_pair_tile_admissible(
        bm, bn, arch=arch, dyn_smem_bytes=report.dynamic_shared_bytes,
        num_regs=report.num_regs, tmem_cols=report.tmem_cols,
        active_blocks_per_sm=report.active_blocks_per_sm)[0]


def build_wave50_registrations(spec, *, arch, resources, target_name=None,
                               dag=None, dag_digest=None, pro_dag=None):
    """Bind measured dense implementations only to compatible IR contracts.

    Bind a single phase via dag, or supply pro_dag alongside an epilogue.
    Quantization and scatter are never registered as plain contractions.
    """
    from selkie.lower.contraction_ir import ContractionSchedule
    from selkie.lower.contraction_schedule import (
        CompilerResourceReport, RegisteredImplementation, ScheduleCandidate,
    )
    pkg = try_load_contraction_functor()
    pro_ops = epi_ops = ()
    epi = None
    affine = bias = False
    kind = spec.epilogue.kind.value
    if (dag is not None or dag_digest is not None or pro_dag is not None
            or spec.prologue_digest or spec.epilogue_digest):
        if pkg is None or dag is None or not dag_digest:
            raise ValueError("missing functor DAG or digest")
        if isinstance(dag, pkg.PrologueDAG) and pro_dag is None:
            pro_dag, epi = dag, None
        else:
            epi = dag
        if ((pro_dag is not None and not isinstance(pro_dag, pkg.PrologueDAG))
                or (epi is not None and not isinstance(epi, pkg.EpilogueDAG))
                or pkg.functor_digest(pro_dag) != spec.prologue_digest
                or pkg.functor_digest(epi) != spec.epilogue_digest
                or dag_digest != (spec.epilogue_digest if epi else spec.prologue_digest)):
            raise ValueError("functor DAG digest mismatch")
        skeleton, _ = pkg.resolve_slot_skeleton(pkg.MainloopSkeleton.SingleAcc_Unsplit,
                                                dual=kind == "dual_swiglu")
        op = pkg.FunctorOpKind
        fp32 = ("f32", "fp32")
        storage = ("fp16", "f16") if spec.lhs_dtype in ("fp16", "f16") else ("bf16",)
        if pro_dag:
            terminal = pro_dag.nodes[-1]
            affine = terminal.op == op.SCALE_AFFINE
            x = pro_dag.nodes[0]
            if (x.coord != "MK" or x.role not in ("x", "lhs") or x.dtype not in storage
                    or terminal.op not in (op.INPUT, op.SCALE_AFFINE)):
                return []
            if affine:
                if (kind != "none" or terminal.fence != "fp16_rne" or terminal.args != (2, 1, 0)
                        or len(pro_dag.nodes) != 4 or "fp16" not in storage):
                    return []
                _, rstd, gamma, _ = pro_dag.nodes
                if (rstd.role != "rstd" or rstd.dtype not in fp32
                        or gamma.role != "gamma" or gamma.dtype not in storage):
                    return []
            slot = pkg.PrologueSlot.ScaleAffineReg if affine else pkg.PrologueSlot.Identity
            pro_ops = (pkg.encode_fused_slot(skeleton, slot, len(pro_dag.nodes) - 1, spec.prologue_digest),)
        if epi:
            terminal = epi.nodes[-1]
            inputs = epi.nodes[:-1]
            if (not inputs or any(node.op != op.INPUT for node in inputs)
                    or terminal.args != tuple(reversed(range(len(inputs))))
                    or inputs[0].dtype not in fp32
                    or terminal.op != {"dual_swiglu": op.DUAL_SWIGLU, "residual": op.LINEAR_COMB}.get(kind)
                    or terminal.act):
                return []
            if kind == "dual_swiglu":
                if (inputs[0].role not in ("gate", "acc") or inputs[1].role != "up"
                        or inputs[1].dtype not in fp32 or terminal.fence not in ("", "expf", "strict_expf", "fp32_expf")):
                    return []
            else:
                bias = len(inputs) == 3
                if (terminal.fence or inputs[0].role != "acc" or inputs[-1].role != "residual"
                        or inputs[-1].coord != "MN" or inputs[-1].dtype not in storage
                        or bias and (inputs[1].role != "bias" or inputs[1].dtype not in fp32)):
                    return []
            epi_ops = (pkg.encode_fused_slot(skeleton, pkg.EpilogueSlot.LinearComb,
                                              len(epi.nodes) - 1, spec.epilogue_digest),)
    expected = {"none": "rf_affine" if affine else "plain", "dual_swiglu": "pair",
                "residual": "res_acc_bias" if bias else "res_acc"}.get(kind)
    if not expected:
        return []
    target = target_name or {"sm_89": "l4_sm89", "sm_103": "b300_full_sm103",
                             "sm_103a": "b300_full_sm103"}.get(arch, arch)
    result = []
    for entry in resources.values() if hasattr(resources, "values") else resources:
        r = Wave50ResourceReport(**entry) if isinstance(entry, dict) else entry
        match = re.fullmatch(rf"(tc103|tc)_{expected}_(\d+)x(\d+)", r.symbol)
        if not match:
            continue
        native = match[1] == "tc103"
        bm, bn = int(match[2]), int(match[3])
        dtype = "bf16" if native else "fp16"
        supported = ("bf16",) if native else ("fp16", "f16")
        if (not _eligible(r, arch, bm, bn) or spec.k % 32
                or spec.rhs_layout.codec.value != dtype
                or spec.lhs_dtype not in supported or spec.epilogue.out_dtype not in supported
                or spec.rhs_up_layout and spec.rhs_up_layout != spec.rhs_layout
                or native and (expected not in ("plain", "pair") or arch not in ("sm_103", "sm_103a")
                               or spec.m % bm or spec.n % bn)):
            continue
        atom = (128, bn, 16) if native else (16, 8, 16)
        schedule = ContractionSchedule("NAX_TCGEN05" if native else "MMA_MFMA",
                                       bm, bn, 32, 1, r.threads // 32,
                                       prologue_ops=pro_ops, epilogue_ops=epi_ops)
        spec.validate_schedule(schedule, arch=arch, atom_mnk=atom, functor_verified=True)
        report = CompilerResourceReport(r.num_regs, r.spill_bytes,
                                        r.shared_size_bytes + r.dynamic_shared_bytes, tmem_cols=r.tmem_cols)
        # Hardware MMA does not implement the IR's strict CTZ reduction tree.
        candidate = ScheduleCandidate(schedule, implementation_id=r.symbol, is_approximate=True,
                                      variant_tag="wave50", compiler_report=report,
                                      atom_digest=dag_digest or "")
        result.append(RegisteredImplementation(target, spec.digest(), candidate,
                                               "tcgen05" if native else "m16n8k16", atom,
                                               pro=pro_dag, epi=epi))
    return result


@dataclass(frozen=True, slots=True)
class Wave50Config:
    arch: str
    batch_size: int
    width: int
    ffn: int


@dataclass(frozen=True, slots=True)
class Wave50Dispatch:
    config: Wave50Config
    symbols: tuple[str, ...] = ()

    def try_project(self, driver, weights, kind, prefix, names, src, dst, batch, n, k):
        # Stage 4 can supply an explicitly verified, already loaded dense kernel.
        # Never compile, allocate, or change graph ownership during capture.
        symbol = "tc_pair_128x64"
        if (symbol not in self.symbols or kind != "gate_up_swiglu" or names != ("gate", "up")
                or (batch, n, k) != (self.config.batch_size, self.config.ffn, self.config.width)
                or any(prefix + name + "_proj.bias" in weights
                       or prefix + name + "_proj.weight" not in weights for name in names)):
            return False
        gate, up = (weights[prefix + name + "_proj.weight"] for name in names)
        driver.launch_grid(symbol, ((n + 63) // 64, (batch + 127) // 128), (256,),
                           (src, gate, up, dst), (batch, n, k), 40960)
        return True


def build_episode_plan(driver, cfg, batch_size):
    cc = (getattr(driver, "compute_major", 0), getattr(driver, "compute_minor", 0))
    arch = "sm_103a" if cc == (10, 3) else "sm_%d%d" % cc
    config = Wave50Config(arch, batch_size, cfg.width, cfg.ffn)
    symbols = ()
    name = "tc_pair_128x64"
    verified = getattr(driver, "wave50_verified", {}).get(config, {})
    if (arch in ("sm_89", "sm_103a") and not cfg.group_size and not cfg.moe_experts
            and not getattr(driver, "bf16", False) and not cfg.width % 32
            and name in verified and name in driver.functions
            and verified[name].symbol == name and verified[name].threads == 256
            and verified[name].dynamic_shared_bytes == 40960
            and _eligible(verified[name], arch, 128, 64)):
        symbols = (name,)
    return Wave50Dispatch(config, symbols)


# Independent NumPy oracles. E4M3FN preserves signed zero, canonicalizes
# NaNs, and saturates infinities. E8M0 code zero represents 2**-127.
def e4m3fn_to_f32(code):
    b = np.asarray(code, np.uint8)
    mag = b & 127
    exponent = (mag >> 3).astype(np.int32)
    mantissa = (mag & 7).astype(np.float32)
    x = np.ldexp(np.where(exponent == 0, mantissa, mantissa + 8),
                 np.maximum(exponent, 1) - 10)
    return np.where(mag == 127, np.float32(np.nan), np.where(b >= 128, -x, x)).astype(np.float32)


def f32_to_e4m3fn_rne(x):
    v = np.asarray(x, np.float32)
    levels = e4m3fn_to_f32(np.arange(127))
    a = np.minimum(np.abs(v), np.float32(448))
    i = np.searchsorted(levels, a).clip(1, 126)
    mid = (levels[i] + levels[i - 1]) * np.float32(.5)
    q = np.where((a > mid) | ((a == mid) & (i % 2 == 0)), i, i - 1)
    return np.where(np.isnan(v), 127, q + np.signbit(v) * 128).astype(np.uint8)


def f32_to_e8m0_ceil(mx):
    x = np.asarray(mx, np.float32)
    frac, exp = np.frexp(x)
    code = (exp + 127 - (frac == .5)).clip(0, 254)
    return np.where(x <= 0, 0, np.where(np.isnan(x), 255,
                                        np.where(np.isinf(x), 254, code))).astype(np.uint8)


def e8m0_to_f32(code):
    b = np.asarray(code, np.uint8)
    return np.where(b == 255, np.float32(np.nan),
                    np.ldexp(np.float32(1), np.minimum(b.astype(np.int32), 254) - 127))


def int8_quant_rne(v, scale):
    x, s = np.broadcast_arrays(np.asarray(v, np.float32), np.asarray(scale, np.float32))
    valid = (s != 0) & ~np.isnan(x) & ~np.isnan(s) & ~(np.isinf(x) & np.isinf(s))
    q = np.divide(x, s, out=np.zeros_like(x), where=valid)
    return np.rint(np.clip(q, -127, 127)).astype(np.int8)


def strict_silu_mul(g, u):
    g, u = np.asarray(g, np.float32), np.asarray(u, np.float32)
    e = np.exp(-np.abs(g))
    return (g * (np.where(g >= 0, np.float32(1), e) / (np.float32(1) + e))) * u


_HELPERS = r"""
#define DEV __device__ __forceinline__
using H = unsigned short;
using U8 = unsigned char;
DEV float f16_to_f32(H x) {
    float y; asm("cvt.f32.f16 %0,%1;" : "=f"(y) : "h"(x)); return y;
}
DEV H f32_to_f16_rne(float x) {
    H y; asm("cvt.rn.f16.f32 %0,%1;" : "=h"(y) : "f"(x)); return y;
}
DEV float bf16_to_f32(H x) {
    float y; asm("cvt.f32.bf16 %0,%1;" : "=f"(y) : "h"(x)); return y;
}
DEV H f32_to_bf16_rne(float x) {
    H y; asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(y) : "f"(x)); return y;
}
template<bool BF=false> DEV float fp(H x) { return BF ? bf16_to_f32(x) : f16_to_f32(x); }
template<bool BF=false> DEV H hp(float x) { return BF ? f32_to_bf16_rne(x) : f32_to_f16_rne(x); }
DEV float fdiv_rn(float a, float b) {
    float r; asm("div.rn.f32 %0,%1,%2;" : "=f"(r) : "f"(a),"f"(b)); return r;
}
DEV float strict_silu_mul(float g, float u) {
    float e = expf(-fabsf(g));
    float p = g >= 0.f ? 1.f : e;
    return (g * fdiv_rn(p, 1.f + e)) * u;
}
DEV U8 f32_to_e4m3fn_rne(float x) {
    if (isnan(x)) return 0x7f;
    unsigned sign = (__float_as_uint(x) >> 24) & 128u;
    float a = fminf(fabsf(x), 448.f);
    if (a < 0x1p-6f) return sign | __float2uint_rn(a * 512.f);
    unsigned bits = __float_as_uint(a) - (120u << 23);
    return sign | ((bits + 0x7ffffu + ((bits >> 20) & 1u)) >> 20);
}
DEV float e4m3fn_to_f32(U8 b) {
    unsigned m = b & 127;
    if (m == 127) return __uint_as_float(0x7fc00000u);
    float f = m < 8 ? m * 0x1p-9f : __uint_as_float((m << 20) + (120u << 23));
    return b & 128 ? -f : f;
}
DEV U8 f32_to_e8m0_ceil(float x) {
    if (x <= 0.f) return 0;
    if (isnan(x)) return 255;
    unsigned b = __float_as_uint(x);
    if (b < (1u<<23)) return b > (1u<<22);
    return min(254u, (b >> 23) + unsigned((b & 0x7fffffu) != 0));
}
DEV float e8m0_to_f32(U8 b) {
    return __uint_as_float(b == 255 ? 0x7fc00000u : b ? (unsigned(b)<<23) : (1u<<22));
}
DEV int int8_quant_rne(float v, float scale) {
    if (scale == 0.f) return 0;
    float q = fdiv_rn(v, scale);
    if (isnan(q)) return 0;
    return __float2int_rn(fminf(127.f, fmaxf(-127.f, q)));
}
DEV unsigned quant(float v, float scale, int fp8) {
    if (!scale) return 0;
    return fp8 ? f32_to_e4m3fn_rne(fdiv_rn(v, scale)) : U8(int8_quant_rne(v, scale));
}
DEV float quant_scale(float mx, int fp8, int e8, void *scales, int idx, bool write) {
    float scale = fdiv_rn(mx, fp8 ? 448.f : 127.f);
    if (e8) {
        U8 code = f32_to_e8m0_ceil(scale);
        if (write) ((U8*)scales)[idx] = code;
        return e8m0_to_f32(code);
    }
    if (write) ((float*)scales)[idx] = scale;
    return scale;
}
DEV int tid() { return blockIdx.x * blockDim.x + threadIdx.x; }
DEV float warp_sum(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffffu, x, d);
    return x;
}
template<bool APPLY> DEV void rms(const H *x, const H *gamma, float *rstd, H *y, int K, float eps) {
    __shared__ float sums[8];
    int t = threadIdx.x, row = blockIdx.x;
    float s = 0.f;
    for (int k = t; k < K; k += 256) {
        float v = fp(x[(size_t)row*K+k]);
        s += v*v;
    }
    s = warp_sum(s);
    if (!(t & 31)) sums[t/32] = s;
    __syncthreads();
    float total = warp_sum((t & 31) < 8 ? sums[t & 31] : 0.f);
    float rs = rsqrtf(fdiv_rn(total, float(K)) + eps);
    if (!APPLY && !t) rstd[row] = rs;
    if (APPLY)
        for (int k = t; k < K; k += 256)
            y[(size_t)row*K+k] = hp(fp(x[(size_t)row*K+k]) * rs * fp(gamma[k]));
}
"""

_MMA = r"""
DEV void copy16(void *dst, const void *src, bool valid) {
    unsigned sm = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(sm), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
template<int ROWS, int T, bool RF=false>
DEV void stage(H *sm, const H *p, int base, int end, int K, int k,
               const H *gamma=nullptr, const float *rs=nullptr) {
    #pragma unroll
    for (int i = threadIdx.x; i < ROWS*4; i += T) {
        int r = i/4, row = base+r, v = i%4*8;
        H *dst = sm+r*40+v;
        const H *src = p + (row < end ? (size_t)row*K : 0) + k+v;
        if constexpr (RF) {
            uint4 raw = *reinterpret_cast<const uint4*>(src);
            uint4 gain = *reinterpret_cast<const uint4*>(gamma+k+v);
            float scale = row < end ? rs[row] : 0.f;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                ((H*)&raw)[j] = hp(fp(((H*)&raw)[j]) * scale * fp(((H*)&gain)[j]));
            *reinterpret_cast<uint4*>(dst) = raw;
        } else copy16(dst, src, row < end);
    }
}
DEV uint4 frag_a(const H *p, int lane) {
    uint4 a;
    unsigned addr = __cvta_generic_to_shared(p + (lane%16)*40 + (lane/16)*8);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w) : "r"(addr));
    return a;
}
DEV uint2 frag_b(const H *p, int lane) {
    uint2 b;
    unsigned addr = __cvta_generic_to_shared(p + (lane%8)*40 + ((lane/8)%2)*8);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(b.x),"=r"(b.y) : "r"(addr));
    return b;
}
template<bool BF> DEV void mma(float *d, uint4 a, uint2 b) {
#define MMA_ARGS " {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]) \
    : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y)
    if constexpr (BF)
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" MMA_ARGS);
    else
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" MMA_ARGS);
#undef MMA_ARGS
}

// The epilogues consume the register array directly. P independent RHSs
// share A. Every warp owns R x J atoms, each lane two adjacent pairs.
template<int BM, int BN, int T, int WN, int P=1, bool RF=false, bool BF=false>
struct Tile {
    static constexpr int R = BM/(16*(T/32/WN)), J = BN/(8*WN), STRIDE = (BM+P*BN)*40;
    float acc[P][R][J][4];
    int lane, m, n;

    DEV void load(H *s, const H *x, const H *w, const H *up, int start, int M, int N,
                  int K, int k, const H *gamma, const float *rs) {
        stage<BM,T,RF>(s, x, start, M, K, k, gamma, rs);
        stage<BN,T>(s+BM*40, w, blockIdx.x*BN, N, K, k);
        if constexpr (P==2) stage<BN,T>(s+(BM+BN)*40, up, blockIdx.x*BN, N, K, k);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    DEV void run(H *sm, const H *x, const H *w, int start, int M, int N, int K,
                 const H *up=nullptr, const H *gamma=nullptr, const float *rs=nullptr) {
        lane = threadIdx.x & 31;
        int warp = threadIdx.x/32;
        int wm = warp/WN * R*16, wn = warp%WN * J*8;
        m = start + wm + lane/4;
        n = blockIdx.x*BN + wn + (lane%4)*2;
        load(sm, x, w, up, start, M, N, K, 0, gamma, rs);
        #pragma unroll 1
        for (int k = 0; k < K; k += 32) {
            H *s = sm + ((k/32)&1)*STRIDE;
            if (k+32 < K) load(sm + STRIDE - (s-sm), x,w,up,start,M,N,K,k+32,gamma,rs);
            else asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                uint4 a[R];
                #pragma unroll
                for (int r=0; r<R; ++r) a[r] = frag_a(s+(wm+r*16)*40+kk, lane);
                #pragma unroll
                for (int h=0; h<P; ++h) {
                    #pragma unroll
                    for (int j=0; j<J; ++j) {
                        uint2 b = frag_b(s+(BM+h*BN+wn+j*8)*40+kk, lane);
                        #pragma unroll
                        for (int r=0; r<R; ++r) mma<BF>(acc[h][r][j], a[r], b);
                    }
                }
            }
            // No thread may reuse the preceding stage while another warp reads it.
            if (k+32 < K) __syncthreads();
        }
    }

    template<bool RES, bool FENCE_ACC_BEFORE_RES>
    DEV void store(H *out, const H *res, int M, int N, const float *bias=nullptr) {
        #pragma unroll
        for (int r=0; r<R; ++r) {
            #pragma unroll
            for (int j=0; j<J; ++j) {
                #pragma unroll
                for (int i=0; i<4; ++i) {
                    int row=m+16*r+8*(i/2), col=n+8*j+i%2;
                    if (row < M && col < N) {
                        size_t idx = (size_t)row*N+col;
                        float v = acc[0][r][j][i];
                        if constexpr (P==2) v = strict_silu_mul(v, acc[1][r][j][i]);
                        if constexpr (RES) {
                            if (FENCE_ACC_BEFORE_RES) v = fp<BF>(hp<BF>(v));
                            if (bias) v += bias[col];
                            v += fp<BF>(res[idx]);
                        }
                        out[idx] = hp<BF>(v);
                    }
                }
            }
        }
    }
};
"""


_QUANT = r"""
DEV float quad_max(float mx) {
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    return mx;
}
DEV void packed_quant(U8 *out, int row, int col, int M, int N, int lane,
                      float a, float b, float scale, int fp8) {
    unsigned pair16 = quant(a, scale, fp8) | (quant(b, scale, fp8) << 8);
    unsigned mate16 = __shfl_xor_sync(0xffffffffu, pair16, 1);
    if (!(lane & 1) && row < M && col+3 < N)
        *reinterpret_cast<unsigned*>(out + (size_t)row*N + col) = pair16 | (mate16 << 16);
}

template<int G, int FP8_MODE, int E8M0_MODE, int PRE_QUANT_FENCE>
DEV void warp_quant(Tile<64,128,128,1> &tile, U8 *out, void *scales, int M, int N) {
    constexpr int ATOMS_PER_G = G / 8, GROUPS_PER_TILE = 128 / G;
    int n = blockIdx.x*128, lane = tile.lane;
    #pragma unroll
    for (int t=0; t<2; ++t) {
        int row = tile.m + 8*t;
        #pragma unroll
        for (int g=0; g<GROUPS_PER_TILE; ++g) {
            float mx = 0.f;
            #pragma unroll
            for (int l=0; l<ATOMS_PER_G; ++l) {
                int j = g*ATOMS_PER_G + l;
                #pragma unroll
                for (int p=0; p<2; ++p) {
                    float &v = tile.acc[0][0][j][2*t+p];
                    if (PRE_QUANT_FENCE) v = fp(hp(v));
                    if (tile.n+8*j+p >= N) v = 0.f;
                    mx = fmaxf(mx, fabsf(v));
                }
            }
            mx = quad_max(mx);
            float scale = quant_scale(mx, FP8_MODE, E8M0_MODE, scales, row*(N/G)+n/G+g,
                                      !(lane&3) && row < M && n+g*G < N);
            #pragma unroll
            for (int l=0; l<ATOMS_PER_G; ++l) {
                int j = g*ATOMS_PER_G + l;
                float *v = &tile.acc[0][0][j][2*t];
                packed_quant(out,row,tile.n+8*j,M,N,lane,v[0],v[1],scale,FP8_MODE);
            }
        }
    }
}

// Stage 1 control. Each row spans two warps, requiring shared exchange.
DEV void smem_quant(Tile<64,128,128,2> &tile, U8 *out, float *scales, int M, int N) {
    __shared__ float partial[64][2];
    int side = threadIdx.x/32%2;
    #pragma unroll
    for (int r=0; r<2; ++r) {
        #pragma unroll
        for (int t=0; t<2; ++t) {
            int row = tile.m + r*16 + t*8;
            float mx = 0;
            #pragma unroll
            for (int j=0; j<8; ++j) {
                #pragma unroll
                for (int p=0; p<2; ++p) {
                    float &v = tile.acc[0][r][j][2*t+p];
                    v = fp(hp(v));
                    mx = fmaxf(mx, fabsf(v));
                }
            }
            mx = quad_max(mx);
            if (!(tile.lane&3)) partial[row%64][side] = mx;
        }
    }
    __syncthreads();
    if (threadIdx.x < 64) {
        int i = threadIdx.x, row = blockIdx.y*64+i;
        partial[i][0] = quant_scale(fmaxf(partial[i][0],partial[i][1]),0,0,scales,
                                    row*(N/128)+blockIdx.x,row<M);
    }
    __syncthreads();
    #pragma unroll
    for (int r=0; r<2; ++r) {
        #pragma unroll
        for (int t=0; t<2; ++t) {
            int row = tile.m + r*16 + t*8;
            #pragma unroll
            for (int j=0; j<8; ++j) {
                float *v = &tile.acc[0][r][j][2*t];
                packed_quant(out,row,tile.n+8*j,M,N,tile.lane,v[0],v[1],partial[row%64][0],0);
            }
        }
    }
}
"""

_MOE = r"""
// Blocks are homogeneous in expert, even when the last tile is short.
// MODE 0 writes weighted dispatch, 1 scatters FP32, 2 scatters BF16,
// 3 writes fenced, unweighted dispatch for the unfused incumbent.
template<int MODE, bool BF>
DEV void down(const H *x, const H *w, const int *block_expert, const int *block_m_start,
              const int *block_m_end, const int *row_tok, const float *router_w, void *out,
              int M, int N, int K, int T) {
    __shared__ H sm[2*192*40];
    int block = blockIdx.y, start = block_m_start[block], end = min(M, block_m_end[block]);
    int expert = block_expert ? block_expert[block] : 0;
    Tile<64,128,128,2,1,false,BF> tile{};
    tile.run(sm,x,w+(size_t)expert*N*K,start,end,N,K);
    #pragma unroll
    for (int r=0; r<2; ++r) {
        #pragma unroll
        for (int t=0; t<2; ++t) {
            int row = tile.m + r*16 + 8*t;
            if (row >= end) continue;
            int tok = row_tok[row];
            if (tok < 0 || tok >= T) continue;
            float rw = router_w[row];
            #pragma unroll
            for (int j=0; j<8; ++j) {
                int col = tile.n + j*8;
                if (col >= N) continue;
                float *v = &tile.acc[0][r][j][2*t];
                H a = hp<BF>(v[0]), b = hp<BF>(v[1]);
                float u0 = fp<BF>(a)*rw, u1 = fp<BF>(b)*rw;
                size_t idx = (size_t)(MODE==0 || MODE==3 ? row : tok)*N + col;
                if constexpr (MODE==3) {
                    ((H*)out)[idx] = a;
                    if (col+1 < N) ((H*)out)[idx+1] = b;
                } else if constexpr (MODE==0) {
                    ((float*)out)[idx] = u0;
                    if (col+1 < N) ((float*)out)[idx+1] = u1;
                } else if constexpr (MODE==1) {
                    atomicAdd((float*)out+idx, u0);
                    if (col+1 < N) atomicAdd((float*)out+idx+1, u1);
                } else if (col+1 < N) {
                    // BF162_ATOMIC
                }
            }
        }
    }
}
template<bool BF, bool WEIGHTED>
DEV void gather(const void *disp, const int *slots, const int *row_tok, const float *router_w,
                H *out, int M, int T, int N, int top) {
    int i = tid();
    if (i >= T*N) return;
    int tok = i/N;
    float sum = 0.f;
    #pragma unroll 1
    for (int j=0; j<top; ++j) {
        int m = slots[tok*top+j];
        if (m < 0 || m >= M || row_tok[m] != tok) continue;
        size_t idx = (size_t)m*N+i%N;
        float v = WEIGHTED ? ((const float*)disp)[idx]
                           : __fmul_rn(fp<BF>(((const H*)disp)[idx]),router_w[m]);
        sum = __fadd_rn(sum,v);
    }
    out[i] = hp<BF>(sum);
}
"""

_BF162 = r"""
                    unsigned packed;
                    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(packed) : "f"(u1),"f"(u0));
                    asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;"
                                 :: "l"((H*)out+idx),"r"(packed) : "memory");
"""


_NATIVE = r"""
template<int WIDTH, int P> struct Stage {
    uint4 a[4][128];
    uint4 b[P][4][WIDTH];
};
template<int ROWS> DEV void panel(uint4 (&dst)[4][ROWS], const uint4 *src,
                                  int base, int steps, int i) {
    int t = threadIdx.x, vec = (t>>3)&3;
    #pragma unroll
    for (int j=0; j<ROWS/32; ++j) {
        int r = j*32 + (t>>5)*8 + (t&7);
        copy16(&dst[vec][r],src+((size_t)(base+r)*steps+i)*4+vec,true);
    }
}
template<int WIDTH, int P>
DEV void fetch(Stage<WIDTH,P> &s, int i, int steps, const uint4 *a, const uint4 *b,
               const uint4 *up, int m, int col) {
    if (i < steps) {
        panel(s.a,a,m,steps,i);
        panel(s.b[0],b,col,steps,i);
        if constexpr (P==2) panel(s.b[1],up,col,steps,i);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
DEV void retire(unsigned mba, int slot, unsigned &phases) {
    unsigned done;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; "
                     "selp.u32 %0, 1, 0, p; }" : "=r"(done)
                     : "r"(mba+slot*8),"r"((phases>>slot)&1u) : "memory");
    } while (!done);
    phases ^= 1u << slot;
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
DEV unsigned pack_bf(float a, float b) {
    unsigned y;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(y) : "f"(b),"f"(a));
    return y;
}
template<int WIDTH, int P>
DEV void native_tile(const uint4 *a, const uint4 *b, const uint4 *up, H *out, int N, int K) {
    constexpr int columns = P*WIDTH;
    static_assert(columns <= 512);
    extern __shared__ uint4 storage[];
    auto stage = reinterpret_cast<Stage<WIDTH,P>*>(storage);
    __shared__ unsigned addr;
    __shared__ unsigned long long mma_done[3];
    int t = threadIdx.x;
    unsigned mba = __cvta_generic_to_shared(mma_done);
    if (t < 3)
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mba+t*8) : "memory");
    if (t < 32)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                     :: "r"(unsigned(__cvta_generic_to_shared(&addr))),"n"(columns) : "memory");
    __syncthreads();
    unsigned dest = addr, warp = (t >> 5) << 21, phases = 0;
    if (t < 32)
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    constexpr unsigned long long layout = (1ull<<46) | (8ull<<32);
    constexpr unsigned long long layout_a = layout | (128ull<<16);
    constexpr unsigned long long layout_b = layout | (1ull*WIDTH<<16);
    constexpr unsigned types = (1u<<7)|(1u<<10)|(1u<<4);
    constexpr unsigned id = types | ((WIDTH/8u)<<17) | (8u<<24);
    int m = blockIdx.y*128, col = blockIdx.x*WIDTH, steps = K/32;
    fetch(stage[0],0,steps,a,b,up,m,col);
    fetch(stage[1],1,steps,a,b,up,m,col);
    #pragma unroll 1
    for (int i=0; i<steps; ++i) {
        int slot = i%3;
        auto &s = stage[slot];
        asm volatile("cp.async.wait_group 1; fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        if (!t) {
            #pragma unroll
            for (int k=0; k<2; ++k) {
                auto ad = layout_a | (__cvta_generic_to_shared(s.a[2*k]) >> 4);
                #pragma unroll
                for (int h=0; h<P; ++h) {
                    auto bd = layout_b | (__cvta_generic_to_shared(s.b[h][2*k]) >> 4);
                    asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0; "
                        "tcgen05.mma.cta_group::1.kind::f16 "
                        "[%0], %1, %2, %3, {%5,%5,%5,%5}, p; }"
                        :: "r"(dest+h*WIDTH),"l"(ad),"l"(bd),"r"(id),"r"(i|k),"r"(0u) : "memory");
                }
            }
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                         :: "r"(mba+slot*8) : "memory");
        }
        int next = i+2, refill = next%3;
        if (next < steps && next >= 3) retire(mba,refill,phases);
        if (i+1 < steps) fetch(stage[refill],next,steps,a,b,up,m,col);
    }
    for (int i=max(0,steps-3); i<steps; ++i) retire(mba,i%3,phases);
    #pragma unroll 1
    for (int c=0; c<WIDTH; c+=16) {
        float v[16];
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                     "tcgen05.wait::ld.sync.aligned;"
                     : "=f"(v[0]),"=f"(v[1]),"=f"(v[2]),"=f"(v[3]),
                       "=f"(v[4]),"=f"(v[5]),"=f"(v[6]),"=f"(v[7]),
                       "=f"(v[8]),"=f"(v[9]),"=f"(v[10]),"=f"(v[11]),
                       "=f"(v[12]),"=f"(v[13]),"=f"(v[14]),"=f"(v[15])
                     : "r"(dest+warp+c) : "memory");
        #pragma unroll
        for (int j=0; j<16; j+=8) {
            float *g = v+j;
            if constexpr (P==2) {
                float u[8];
                asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 "
                             "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8]; tcgen05.wait::ld.sync.aligned;"
                             : "=f"(u[0]),"=f"(u[1]),"=f"(u[2]),"=f"(u[3]),
                               "=f"(u[4]),"=f"(u[5]),"=f"(u[6]),"=f"(u[7])
                             : "r"(dest+warp+WIDTH+c+j) : "memory");
                #pragma unroll
                for (int h=0; h<8; ++h) g[h] = strict_silu_mul(g[h],u[h]);
            }
            *reinterpret_cast<uint4*>(out+(size_t)(m+t)*N+col+c+j) = make_uint4(
                pack_bf(g[0],g[1]),pack_bf(g[2],g[3]),pack_bf(g[4],g[5]),pack_bf(g[6],g[7]));
        }
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (t < 32)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                     :: "r"(dest),"n"(columns) : "memory");
}
"""


def build_cuda_source(*, arch="sm_89", include_sm103_tcgen05=False, include_bf162_atomic=None):
    """Emit all entry points and their exact launch metadata together."""
    if include_bf162_atomic is None:
        include_bf162_atomic = arch in _BF162_ARCHES
    parts = [_HELPERS, _MMA, _QUANT, _MOE.replace(
        "// BF162_ATOMIC", _BF162 if include_bf162_atomic else "")]
    meta = {}

    def emit(name, params, body, category, threads=256, dynamic=0, columns=0, blocks=None):
        meta[name] = KernelMeta(threads, dynamic, columns, category)
        bounds = str(threads) if blocks is None else f"{threads},{blocks}"
        parts.append(f'extern "C" __global__ __launch_bounds__({bounds}) void {name}({params})'
                     f' {{\n    {body}\n}}\n')

    emit("codec_probe", "const float *x, U8 *q, U8 *s, float *y, float *z, int count", """
    int i=tid();
    if (i<count) {
        q[i]=f32_to_e4m3fn_rne(x[i]); s[i]=f32_to_e8m0_ceil(x[i]);
        y[i]=e4m3fn_to_f32(i&255); z[i]=e8m0_to_f32(i&255);
    }""", "probe")
    for dtype, bf in (("fp16", 0), ("bf16", 1)):
        for op, expr in (("swiglu_elem", "strict_silu_mul(a,b)"), ("residual_add", "a+b")):
            emit(f"{op}_{dtype}", "const H *x, const H *y, H *out, int count", f"""
    int i=tid();
    if (i<count) {{
        float a=fp<{bf}>(x[i]), b=fp<{bf}>(y[i]);
        out[i]=hp<{bf}>({expr});
    }}""", "elementwise")
        emit(f"cast_f32_to_{dtype}", "const float *x, H *y, int count",
             f"int i=tid(); if (i<count) y[i]=hp<{bf}>(x[i]);", "cast")
    emit("rmsnorm_rstd_only", "const H *x, float *rs, int K, float eps",
         "rms<false>(x,nullptr,rs,nullptr,K,eps);", "rms")
    emit("rmsnorm_full_fp16", "const H *x, const H *gamma, H *out, int K, float eps",
         "rms<true>(x,gamma,nullptr,out,K,eps);", "rms")
    emit("rms_apply_fp16", "const H *x, const H *gamma, const float *rs, H *out, int M, int K",
         "int i=tid(); if (i<M*K) out[i]=hp(fp(x[i])*rs[i/K]*fp(gamma[i%K]));", "rms")

    ab, dims = "const H *x, const H *w, ", "int M, int N, int K"
    for bm, bn, threads, ops in (
            (16, 128, 64, ("plain", "rf_affine")),
            (64, 128, 128, ("plain", "res", "res_acc", "res_acc_bias", "rf_affine", "plain_4x1")),
            (128, 64, 256, ("plain", "res", "res_acc", "res_acc_bias", "pair"))):
        for op in ops:
            pair, rf = op == "pair", op == "rf_affine"
            res = op.startswith("res")
            aux = ("const H *up, " if pair else "const H *res, " if res else
                   "const H *gamma, const float *rs, " if rf else "")
            bias_arg = ",bias" if op == "res_acc_bias" else ""
            if bias_arg:
                aux += "const float *bias, "
            args = ",up" if pair else ",nullptr,gamma,rs" if rf else ""
            sm = ("extern __shared__ H sm[];" if pair else
                  f"__shared__ H sm[{2*(bm+bn)*40}];")
            wn = 1 if op == "plain_4x1" else 2
            emit(f"tc_{op}_{bm}x{bn}", ab + aux + "H *out, " + dims, f"""
    {sm}
    Tile<{bm},{bn},{threads},{wn},{1+pair},{int(rf)}> tile{{}};
    tile.run(sm,x,w,blockIdx.y*{bm},M,N,K{args});
    tile.store<{int(res)},{int(op == 'res')}>(out,{'res' if res else 'nullptr'},M,N{bias_arg});""",
                 op, threads, 40960 if pair else 0, blocks=2 if pair else None)

    quant_args = ab + "U8 *out, void *scales, " + dims
    for group in QUANT_GROUP_SIZES:
        for fp8, codec in enumerate(("int8", "fp8")):
            for e8 in range(1 + (group == 128)):
                name = f"tc_wq_{codec}_{'e8m0_' if e8 else ''}g{group}_64x128"
                emit(name, quant_args, f"""
    __shared__ H sm[2*192*40];
    Tile<64,128,128,1> tile{{}};
    tile.run(sm,x,w,blockIdx.y*64,M,N,K);
    warp_quant<{group},{fp8},{e8},1>(tile,out,scales,M,N);""", "warp_quant", 128, blocks=4)
    emit("tc_int8_smem2x2_g128_64x128", quant_args, """
    __shared__ H sm[2*192*40];
    Tile<64,128,128,2> tile{};
    tile.run(sm,x,w,blockIdx.y*64,M,N,K);
    smem_quant(tile,out,(float*)scales,M,N);""", "control", 128)
    emit("quant_tile_standalone", "const H *x, U8 *q, void *scales, int M, int N, "
         "int G, int fp8_mode, int e8m0_mode", """
    int i = tid()*4;
    float v[4], mx = 0.f;
    #pragma unroll
    for (int j=0; j<4; ++j) {
        v[j] = i < M*N ? fp(x[i+j]) : 0.f;
        mx = fmaxf(mx,fabsf(v[j]));
    }
    for (int d=G/8; d; d>>=1) mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,d));
    float scale=quant_scale(mx,fp8_mode,e8m0_mode,scales,i/G,i<M*N && i%G==0);
    if (i<M*N) {
        unsigned packed=0;
        #pragma unroll
        for (int j=0; j<4; ++j) packed |= quant(v[j],scale,fp8_mode) << (8*j);
        *reinterpret_cast<unsigned*>(q+i)=packed;
    }""", "quant")

    if include_sm103_tcgen05:
        parts.append(_NATIVE)
        for width in (64, 128):
            for p, op in enumerate(("plain", "pair"), 1):
                aux = "const uint4 *up, " if p == 2 else ""
                emit(f"tc103_{op}_128x{width}", "const uint4 *a, const uint4 *b, " + aux
                     + "H *out, " + dims,
                     f"native_tile<{width},{p}>(a,b,{'up' if aux else 'nullptr'},out,N,K);",
                     "tcgen05_" + op, 128, 3*(128+p*width)*64, p*width)

    down_args = (ab + "const int *block_expert, const int *block_m_start, const int *block_m_end, "
                 "const int *row_tok, const float *router_w, void *out, " + dims + ", int T")
    for bf in range(1 + bool(include_bf162_atomic)):
        suffix = "_bf16" if bf else ""
        atomic = "atomic_bf162" if bf else "atomic_f32"
        for op, mode in ((atomic, 2 if bf else 1), ("write_disp"+suffix, 0),
                         ("unfused_incumbent"+suffix, 3)):
            emit(f"moe_down_{op}_64x128", down_args,
                 f"down<{mode},{bf}>(x,w,block_expert,block_m_start,block_m_end,"
                 "row_tok,router_w,out,M,N,K,T);", "scatter", 128)
        for op, weighted in (("moe_token_gather_combine", 1), ("moe_token_gather_unfused", 0)):
            emit(op+suffix, "const void *disp, const int *slots, const int *row_tok, "
                 "const float *router_w, H *out, int M, int T, int N, int top",
                 f"gather<{bf},{weighted}>(disp,slots,row_tok,router_w,out,M,T,N,top);", "gather")
    emit("moe_down_token_combine_t2", ab + "const int *slots, const int *row_expert, "
         "const int *row_tok, const float *router_w, H *out, " + dims + ", int T, int top", """
    int i=tid();
    if (i>=T*N) return;
    int tok=i/N;
    float total=0.f;
    for (int j=0; j<top; ++j) {
        int m=slots[tok*top+j];
        if (m<0 || m>=M || row_tok[m]!=tok) continue;
        int e=row_expert ? row_expert[m] : 0;
        float acc=0.f;
        for (int k=0; k<K; ++k)
            acc=__fmaf_rn(fp(x[m*K+k]),fp(w[((size_t)e*N+i%N)*K+k]),acc);
        total=__fadd_rn(total,__fmul_rn(router_w[m],fp(hp(acc))));
    }
    out[i]=hp(total);""", "gather")
    return "\n".join(parts), meta


def _check(fn, *args):
    rc = fn(*args)
    if rc:
        raise RuntimeError(f"{fn.__name__} failed with CUDA status {rc}")


def _nvrtc():
    for name in ("libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"):
        for path in (name, str(Path(os.getenv("CUDA_HOME", "/usr/local/cuda"))/"lib64"/name)):
            try:
                return ct.CDLL(path)
            except OSError:
                pass
    raise OSError("CUDA 12/13 NVRTC unavailable")


def _compile(source, arch):
    rtc = _nvrtc()
    prog = ct.c_void_p()
    _check(rtc.nvrtcCreateProgram, ct.byref(prog), source.encode(), b"wave50.cu", 0, None, None)

    def read(kind):
        size = ct.c_size_t()
        _check(getattr(rtc, "nvrtcGet"+kind+"Size"), prog, ct.byref(size))
        buf = ct.create_string_buffer(size.value)
        _check(getattr(rtc, "nvrtcGet"+kind), prog, buf)
        return buf.raw

    try:
        # NVRTC 13 rejects the combined -Xptxas=-v,-warn-spills spelling.
        opts = (ct.c_char_p * 4)(b"--std=c++17", f"--gpu-architecture={arch}".encode(),
                                 b"-Xptxas=-v", b"-Xptxas=-warn-spills")
        rc = rtc.nvrtcCompileProgram(prog, len(opts), opts)
        log = read("ProgramLog").rstrip(b"\0").decode(errors="replace")
        if rc:
            raise RuntimeError(f"NVRTC {rc} for {arch}\n{log}")
        return read("CUBIN"), read("PTX"), log
    finally:
        _check(rtc.nvrtcDestroyProgram, ct.byref(prog))


def parse_spills(log):
    """Keep missing evidence distinct from an explicit pair of zeroes."""
    sections = re.split(r"Function properties for\s+['\"]?(\w+)", log)
    spills = {}
    for name, body in zip(sections[1::2], sections[2::2]):
        m = re.search(r"(\d+) bytes spill stores,\s*(\d+) bytes spill loads", body)
        if m:
            spills[name] = tuple(map(int, m.groups()))
    return spills


def _smi():
    fields = "name,clocks.sm,clocks.mem,power.draw,power.limit,clocks_event_reasons.active"
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu="+fields, "--format=csv"],
                                capture_output=True, text=True, timeout=5)
        return (result.stdout or result.stderr).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return str(exc)


_P = ct.c_void_p
_ref = ct.byref
CU_JIT_INFO_LOG_BUFFER = 3
CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES = 4
CU_JIT_ERROR_LOG_BUFFER = 5
CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6
CU_JIT_OPTIMIZATION_LEVEL = 7
CU_JIT_LOG_VERBOSE = 12


def _jit(lib, ptx, receipt):
    info, errors = (ct.create_string_buffer(1 << 20) for _ in range(2))
    keys = (ct.c_int * 6)(CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
                          CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
                          CU_JIT_OPTIMIZATION_LEVEL, CU_JIT_LOG_VERBOSE)
    vals = (_P * 6)(ct.addressof(info), len(info), ct.addressof(errors), len(errors), 3, 1)
    mod = _P()
    try:
        _check(lib.cuModuleLoadDataEx, _ref(mod), ptx, len(keys), keys, vals)
    finally:
        receipt["jit_info"] = info.value.decode(errors="replace")
        receipt["jit_errors"] = errors.value.decode(errors="replace")
    _check(lib.cuModuleUnload, mod)
    return parse_spills(receipt["jit_info"])


def _attribute(fn, *args):
    v = ct.c_int()
    _check(fn, _ref(v), *args)
    return v.value


class _Cuda:
    """Single-device certification context. Timed calls have prepacked arguments."""

    def __init__(self, owner, receipt):
        self.lib = lib = ct.CDLL("libcuda.so.1")
        _check(lib.cuInit, 0)
        device = _attribute(lib.cuDeviceGet, 0)
        ctx = _P()
        _check(lib.cuDevicePrimaryCtxRetain, _ref(ctx), device)
        owner.callback(_check, lib.cuDevicePrimaryCtxRelease_v2, device)
        _check(lib.cuCtxPushCurrent_v2, ctx)
        owner.callback(_check, lib.cuCtxPopCurrent_v2, _ref(ctx))
        self.stream = _P()
        _check(lib.cuStreamCreate, _ref(self.stream), 1)
        owner.callback(_check, lib.cuStreamDestroy_v2, self.stream)
        attrs = dict(compute_major=75, compute_minor=76, sm_count=16, clock_khz=13,
                     mem_clock_khz=36, l2_cache_bytes=38, max_threads_per_sm=39,
                     max_shared_bytes_per_sm=81, max_optin_shared_bytes=97, bus_width_bits=37)
        receipt["device"] = self.dev = {
            key: _attribute(lib.cuDeviceGetAttribute, i, device) for key, i in attrs.items()}
        self.arch = "sm_{compute_major}{compute_minor}".format(**self.dev)
        if self.arch == "sm_103":
            self.arch += "a"
        receipt["arch"] = self.arch
        receipt["nvidia_smi"] = _smi()
        self.native = self.arch == "sm_103a"
        self.bf162_atomic = self.arch in _BF162_ARCHES
        src, self.meta = build_cuda_source(arch=self.arch, include_sm103_tcgen05=self.native)
        cubin, ptx, receipt["ptxas_log"] = _compile(src, self.arch)
        spills = parse_spills(receipt["ptxas_log"])
        module = _P()
        _check(lib.cuModuleLoadData, _ref(module), cubin)
        owner.callback(_check, lib.cuModuleUnload, module)
        jit = receipt["jit_spills"] = _jit(lib, ptx, receipt)
        self.functions = {}
        reports = receipt["resources"] = {}
        for name, meta in self.meta.items():
            fn = self.functions[name] = _P()
            _check(lib.cuModuleGetFunction, _ref(fn), module, name.encode())
            dyn = meta.dynamic_smem_bytes
            if dyn:
                _check(lib.cuFuncSetAttribute, fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dyn)
            shared, const, local, regs, max_dyn = (
                _attribute(lib.cuFuncGetAttribute, key, fn) for key in (
                    CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES,
                    CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, CU_FUNC_ATTRIBUTE_NUM_REGS,
                    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES))
            blocks = _attribute(lib.cuOccupancyMaxActiveBlocksPerMultiprocessor,
                                fn, meta.threads, ct.c_size_t(dyn))
            warps = blocks * meta.threads // 32
            stores, loads = spills.get(name, (None, None))
            total = None if stores is None else stores + loads
            reports[name] = asdict(Wave50ResourceReport(
                name, meta.threads, dyn, shared, const, local, regs, blocks, warps,
                warps * 3200 / self.dev["max_threads_per_sm"], stores, loads, total,
                meta.tmem_cols, local == 0, total == 0 and not any(jit.get(name, ())), max_dyn))
        self.start, self.stop = _P(), _P()
        for event in (self.start, self.stop):
            _check(lib.cuEventCreate, _ref(event), 0)
            owner.callback(_check, lib.cuEventDestroy_v2, event)

    def alloc(self, stack, size):
        p = _P()
        _check(self.lib.cuMemAlloc_v2, _ref(p), ct.c_size_t(size))
        stack.callback(_check, self.lib.cuMemFree_v2, p)
        return p

    def upload(self, stack, a):
        a = np.ascontiguousarray(a)
        p = self.alloc(stack, a.nbytes)
        _check(self.lib.cuMemcpyHtoD_v2, p, _P(a.ctypes.data), ct.c_size_t(a.nbytes))
        # A pageable upload can return after staging. Order the nonblocking stream.
        _check(self.lib.cuStreamSynchronize, None)
        return p

    def read(self, p, shape, dtype=np.float16):
        a = np.empty(shape, dtype)
        _check(self.lib.cuStreamSynchronize, self.stream)
        _check(self.lib.cuMemcpyDtoH_v2, _P(a.ctypes.data), p, ct.c_size_t(a.nbytes))
        return a

    def zero(self, p, size):
        if size % 4 == 0:
            return lambda: _check(self.lib.cuMemsetD32Async, p, 0, ct.c_size_t(size//4), self.stream)
        return lambda: _check(self.lib.cuMemsetD8Async, p, 0, ct.c_size_t(size), self.stream)

    def poison(self, p, size):
        # Reused parity buffers must not retain correct bytes from a control.
        _check(self.lib.cuMemsetD8Async, p, 0xa5, ct.c_size_t(size), self.stream)

    def call(self, name, grid, *args):
        meta = self.meta[name]
        x, y = grid if isinstance(grid, tuple) else (grid, 1)
        values = [a if isinstance(a, _P) else ct.c_float(a) if isinstance(a, float)
                  else ct.c_int(int(a)) for a in args]
        params = (_P * len(values))(*(ct.addressof(v) for v in values))

        def launch(keepalive=values):
            _check(self.lib.cuLaunchKernel, self.functions[name], x, y, 1, meta.threads, 1, 1,
                   meta.dynamic_smem_bytes, self.stream, params, None)
        return launch

    def elapsed_us(self, ops, flush):
        lib = self.lib
        if flush:
            flush()
        _check(lib.cuEventRecord, self.start, self.stream)
        for op in ops:
            op()
        _check(lib.cuEventRecord, self.stop, self.stream)
        _check(lib.cuEventSynchronize, self.stop)
        ms = ct.c_float()
        _check(lib.cuEventElapsedTime, _ref(ms), self.start, self.stop)
        return ms.value * 1000


def abba_orders(pairs):
    """Each four-sample block yields two adjacent, oppositely ordered pairs."""
    return tuple(("ABBA", "BAAB")[i % 2] for i in range((pairs + 1)//2))


def paired_stats(baseline_us, fused_us, *, seed=50, bootstrap=4096):
    a, b = np.asarray(baseline_us, float), np.asarray(fused_us, float)
    if (a.shape != b.shape or a.ndim != 1 or not a.size or not np.isfinite([a, b]).all()
            or min(a.min(), b.min()) <= 0):
        raise ValueError("expected positive paired timings")
    ratios = a/b
    medians = np.median(np.random.default_rng(seed).choice(ratios, (bootstrap, a.size)), axis=1)

    def raw(x):
        return dict(median_us=float(np.median(x)), min_us=float(x.min()),
                    p95_us=float(np.percentile(x, 95)), samples_us=x.tolist())

    return dict(baseline=raw(a), fused=raw(b), paired_median_speedup=float(np.median(ratios)),
                bootstrap_80_ci=np.percentile(medians, [10, 90]).tolist(),
                empirical_p10_p90=np.percentile(ratios, [10, 90]).tolist())


def _ceil(n, d):
    return (n + d - 1)//d


def _bf16(a):
    b = np.asarray(a, np.float32).view(np.uint32)
    return ((b + np.uint32(32767) + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def _float(b):
    return (b.astype(np.uint32) << 16).view(np.float32) if b.dtype == np.uint16 else b.astype(np.float32)


def _quant_ref(y, g, fp8, e8):
    v = y.astype(np.float32).reshape(-1, g)
    s = np.max(np.abs(v), axis=1, keepdims=True) / np.float32(448 if fp8 else 127)
    scales = f32_to_e8m0_ceil(s) if e8 else s
    if e8:
        s = e8m0_to_f32(scales)
    if fp8:
        q = f32_to_e4m3fn_rne(np.divide(v, s, out=np.zeros_like(v), where=s != 0))
    else:
        q = int8_quant_rne(v, s).view(np.uint8)
    return q.reshape(y.shape), scales.ravel()


def _moe_layout(t, top, experts, padded=False):
    """Rank rotates with token to distinguish slot order from expert order."""
    tokens = np.repeat(np.arange(t, dtype=np.int32), top)
    ranks = np.tile(np.arange(top, dtype=np.int32), t)
    expert = (tokens + ranks) % experts
    order = np.argsort(expert, kind="stable")
    expert, tokens = expert[order], tokens[order]
    slots = np.argsort(order).astype(np.int32).reshape(t, top)
    if padded:
        dropped = int(slots[-1, -1])
        tokens[0] = -1  # Leave the slot pointing to a padded row as well.
        tokens[dropped] = -1  # Keep scatter and gather validity identical.
        slots[-1, -1] = -1
    blocks = []
    for e in range(experts):
        start, end = np.searchsorted(expert, [e, e+1])
        blocks.extend((e, i, min(i+64, end)) for i in range(start, end, 64))
    return tokens, slots, expert, np.array(blocks, np.int32).T


def _moe_ops(gpu, stack, t, top, n, k, layout, x, w, rw, bf=False):
    """Build equal-input sequences. Atomic sequences always pay for zeroing."""
    tokens, slots, expert, blocks = layout
    m = len(tokens)
    suffix = "_bf16" if bf else ""
    tok, idx, *block = (gpu.upload(stack, a) for a in (tokens, slots, *blocks))
    out = gpu.alloc(stack, t*n*2)
    disp = gpu.alloc(stack, m*n*4)

    def down(op, dst):
        return gpu.call(f"moe_down_{op}_64x128", (_ceil(n, 128), blocks.shape[1]),
                        x, w, *block, tok, rw, dst, m, n, k, t)

    def gather(op):
        return gpu.call("moe_token_gather_"+op+suffix, _ceil(t*n, 256), disp, idx,
                        tok, rw, out, m, t, n, top)

    paths = dict(unfused=[down("unfused_incumbent"+suffix, disp), gather("unfused")],
                 exclusive_gather=[down("write_disp"+suffix, disp), gather("combine")])
    if bf and n % 2 == 0:
        paths["atomic_bf162"] = [gpu.zero(out, 2*t*n), down("atomic_bf162", out)]
    elif not bf:
        paths["atomic_f32_twopass"] = [
            gpu.zero(disp, 4*t*n), down("atomic_f32", disp),
            gpu.call("cast_f32_to_fp16", _ceil(t*n, 256), disp, out, t*n)]
        if t <= 2:
            paths["direct_t2"] = [gpu.call("moe_down_token_combine_t2", _ceil(t*n, 256),
                                          x, w, idx, gpu.upload(stack, expert), tok, rw,
                                          out, m, n, k, t, top)]
    return paths, out


def _codec_inputs():
    levels = e4m3fn_to_f32(np.arange(127))
    mid = (levels[:-1]+levels[1:]) / np.float32(2)
    edges = np.concatenate((levels, mid, np.nextafter(mid, np.float32(0)),
                            np.nextafter(mid, np.float32(np.inf)),
                            e8m0_to_f32(np.arange(255)),
                            np.array([0., 448., 1000., np.inf, np.nan], np.float32)))
    return np.concatenate((edges, -edges, np.random.default_rng(50).uniform(
        -500, 500, 4096).astype(np.float32)))


def _parity(gpu, rows):
    rng = np.random.default_rng(50)

    def check(name, got, ref, order="EXACT", atol=0., **extra):
        diff = float(np.max(np.abs(_float(got) - _float(ref))))
        rows.append(dict(symbol=name, order=order, max_abs_diff=diff if np.isfinite(diff) else None,
                         passed=bool(diff <= atol), atol=atol, **extra))

    with ExitStack() as stack:
        x = _codec_inputs()
        codes = np.arange(x.size).astype(np.uint8)
        outputs = [gpu.alloc(stack, x.nbytes) for _ in range(4)]
        gpu.call("codec_probe", _ceil(x.size, 256), gpu.upload(stack, x), *outputs, x.size)()
        for label, p, ref in zip(("fp8", "e8m0", "decode_fp8", "decode_e8m0"), outputs, (
                f32_to_e4m3fn_rne(x), f32_to_e8m0_ceil(x), e4m3fn_to_f32(codes), e8m0_to_f32(codes))):
            got = gpu.read(p, ref.shape, ref.dtype)
            rows.append(dict(symbol=label, order="EXACT",
                             passed=bool(np.array_equal(got.view(np.uint8), ref.view(np.uint8)))))

    # Dyadic inputs make all partial sums exact under both MMA and CPU
    # accumulation, while the final FP16 fence still rounds large sums.
    def data(*shape):
        return rng.integers(-15, 16, shape).astype(np.float32) / 32

    for native in ([False, True] if gpu.native else [False]):
        with ExitStack() as stack:
            m, n, k = (128, 128, 160) if native else (16, 160, 160)
            cast = _bf16 if native else np.float16
            a, b, u, res = data(m, k), data(n, k), data(n, k), data(m, n)
            a[0] = 0
            b[0] = a[1]
            x, w, up, residual = (gpu.upload(stack, cast(v)) for v in (a, b, u, res))
            out, tmp, other = (gpu.alloc(stack, m*n*2) for _ in range(3))
            acc = (a.astype(np.float64) @ b.T).astype(np.float32)
            acc_up = (a.astype(np.float64) @ u.T).astype(np.float32)
            dtype = "bf16" if native else "fp16"
            shape = (m, n)
            dims = m, n, k

            def read(p=out):
                return gpu.read(p, shape, np.uint16 if native else np.float16)

            name = "cast_f32_to_" + dtype
            gpu.call(name, _ceil(m*n, 256), gpu.upload(stack, acc), out, m*n)()
            check(name, read(), cast(acc))
            for tile in (("128x64", "128x128") if native else ("128x64", "64x128", "16x128")):
                bm, bn = map(int, tile.split("x"))
                grid = _ceil(n, bn), _ceil(m, bm)
                prefix = "tc103_" if native else "tc_"
                plain = prefix+"plain_"+tile
                gpu.poison(tmp, m*n*2)
                gpu.call(plain, grid, x, w, tmp, *dims)()
                check(plain, read(tmp), cast(acc))
                if bm == 128:
                    pair = prefix+"pair_"+tile
                    gpu.call(pair, grid, x, w, up, out, *dims)()
                    check(pair, read(), cast(strict_silu_mul(acc, acc_up)))
                    gpu.call(plain, grid, x, up, other, *dims)()
                    gpu.call("swiglu_elem_"+dtype, _ceil(m*n, 256), tmp, other, out, m*n)()
                    check("swiglu_elem_"+dtype, read(),
                          cast(strict_silu_mul(_float(cast(acc)), _float(cast(acc_up)))))
                gpu.call("residual_add_"+dtype, _ceil(m*n, 256), tmp, residual, out, m*n)()
                check("residual_add_"+dtype, read(), cast(_float(cast(acc))+res))
                if not native and bm != 16:
                    for mode, projection in (("res", _float(cast(acc))), ("res_acc", acc)):
                        name = f"tc_{mode}_{tile}"
                        gpu.poison(out, m*n*2)
                        gpu.call(name, grid, x, w, residual, out, *dims)()
                        check(name, read(), cast(projection+res))
                    name = f"tc_res_acc_bias_{tile}"
                    bias = data(n)
                    gpu.poison(out, m*n*2)
                    gpu.call(name, grid, x, w, residual, gpu.upload(stack, bias), out, *dims)()
                    check(name, read(), cast(acc+bias+res))
            if native:
                continue
            grid = _ceil(n, 128), 1
            gpu.poison(tmp, m*n*2)
            gpu.call("tc_plain_4x1_64x128", grid, x, w, tmp, *dims)()
            check("tc_plain_4x1_64x128", read(tmp), cast(acc))
            scales = gpu.alloc(stack, m*n*4)
            for g in QUANT_GROUP_SIZES:
                width = n//g*g
                for fp8, codec in enumerate(("int8", "fp8")):
                    for e8 in range(1 + (g == 128)):
                        y = cast(acc[:, :width])
                        # Repack the standalone matrix when the last tile is shortened.
                        y_ptr = gpu.upload(stack, y)
                        ref, s = _quant_ref(y, g, fp8, e8)
                        names = ["quant_tile_standalone",
                                 f"tc_wq_{codec}_{'e8m0_' if e8 else ''}g{g}_64x128"]
                        if g == 128 and not (fp8 or e8):
                            names.append("tc_int8_smem2x2_g128_64x128")
                        for name in names:
                            gpu.poison(out, ref.nbytes)
                            gpu.poison(scales, s.nbytes)
                            if name == "quant_tile_standalone":
                                gpu.call(name, _ceil(m*width, 1024), y_ptr, out, scales,
                                         m, width, g, fp8, e8)()
                            else:
                                gpu.call(name, (_ceil(width, 128), 1), x, w, out, scales,
                                         m, width, k)()
                            got = gpu.read(out, ref.shape, np.uint8)
                            actual = gpu.read(scales, s.shape, s.dtype)
                            exact = bool(np.array_equal(actual.view(np.uint8), s.view(np.uint8)))
                            diff = int(np.max(np.abs(got.astype(np.int16) - ref)))
                            rows.append(dict(symbol=name, group_size=g, fp8=bool(fp8), e8m0=bool(e8),
                                             order="EXACT", pre_quant_fence=True, max_abs_diff_q=diff,
                                             scales_exact=exact, passed=exact and diff == 0))

            gamma = data(k)
            gain = gpu.upload(stack, cast(gamma))
            rs = gpu.alloc(stack, m*4)
            norm = gpu.alloc(stack, m*k*2)
            gpu.call("rmsnorm_rstd_only", m, x, rs, k, 1e-6)()
            std = gpu.read(rs, (m,), np.float32)
            expected = (1/np.sqrt(np.mean(a.astype(np.float64)**2, axis=1)+1e-6)).astype(np.float32)
            check("rmsnorm_rstd_only", std, expected, "ORDERED", 2e-4)
            gpu.call("rms_apply_fp16", _ceil(m*k, 256), x, gain, rs, norm, m, k)()
            fenced = cast(a*std[:, None]*gamma)
            check("rms_apply_fp16", gpu.read(norm, (m, k)), fenced)
            gpu.poison(norm, m*k*2)
            gpu.call("rmsnorm_full_fp16", m, x, gain, norm, k, 1e-6)()
            check("rmsnorm_full_fp16", gpu.read(norm, (m, k)), fenced)
            for bm in (16, 64):
                name = f"tc_rf_affine_{bm}x128"
                gpu.poison(out, m*n*2)
                gpu.call(f"tc_plain_{bm}x128", grid, norm, w, tmp, *dims)()
                gpu.call(name, grid, x, w, gain, rs, out, *dims)()
                check(name, read(), read(tmp))

    for t in (2, 67):
        for bf in range(1 + gpu.bf162_atomic):
            with ExitStack() as stack:
                n, k, top, experts = 128 if t == 2 else 129, 96, 4, 4
                layout = _moe_layout(t, top, experts, padded=True)
                tokens, slots, expert, _ = layout
                a, w = data(t*top, k), data(experts, n, k)
                rw = data(t*top)
                rw[0] = np.nan
                cast = _bf16 if bf else np.float16
                paths, out = _moe_ops(gpu, stack, t, top, n, k, layout, gpu.upload(stack, cast(a)),
                                      gpu.upload(stack, cast(w)), gpu.upload(stack, rw), bf)
                ref = np.zeros((t, n), np.float32)
                bound = np.zeros_like(ref)
                for tok in range(t):
                    for row in slots[tok]:
                        if row >= 0 and tokens[row] == tok:
                            term = _float(cast(w[expert[row]] @ a[row])) * rw[row]
                            ref[tok] += term
                            bound[tok] += abs(term)
                for name, ops in paths.items():
                    gpu.poison(out, t*n*2)
                    for op in ops:
                        op()
                    got = gpu.read(out, ref.shape, np.uint16 if bf else np.float16)
                    loose = name.startswith("atomic")
                    tol = float(bound.max()) * (0.03 if bf else 0.001) if loose else 0.
                    check(name, got, cast(ref), "BOUNDED" if loose else "ORDERED", tol,
                          padded=True, tokens=t, dtype="bf16" if bf else "fp16")


def _benchmarks(gpu, receipt, warmups, pairs, quick):
    l2 = gpu.dev["l2_cache_bytes"]
    flush_size = max(96 << 20, 2*l2)
    receipt["eviction_bytes"] = flush_size
    rng = np.random.default_rng(5050)
    results = receipt["benchmarks"]

    def compare(name, shape, incumbent, baseline, fused, **details):
        for cache, evict in (("warm", None), ("flushed", flush)):
            for _ in range(warmups):
                for op in baseline + fused:
                    op()
            samples = {"A": [], "B": []}
            for order in abba_orders(pairs):
                for tag in order:
                    ops = baseline if tag == "A" else fused
                    samples[tag].append(gpu.elapsed_us(ops, evict))
            results.append(dict(case=name, shape=shape, incumbent=incumbent, cache=cache,
                                **details, **paired_stats(samples["A"], samples["B"])))

    def matrix(count, bf=False):
        # Bounded nonzero data, generated outside timed regions.
        a = rng.integers(-16, 17, count, dtype=np.int16).astype(np.float16)
        a *= np.float16(1/256)
        return gpu.upload(stack, _bf16(a) if bf else a)

    def launch(name, *pointers):
        bm, bn = map(int, name.split("_")[-1].split("x"))
        return gpu.call(name, (_ceil(n, bn), _ceil(m, bm)), *pointers, m, n, k)

    with ExitStack() as owner:
        flush = gpu.zero(gpu.alloc(owner, flush_size), flush_size)
        flush()
        for m in ((128,) if quick else (512, 1024)):
            k, n = (256, 384) if quick else (4096, 12288)
            for native in range(1 + gpu.native):
                with ExitStack() as stack:
                    x, w, u = matrix(m*k, native), matrix(n*k, native), matrix(n*k, native)
                    a, b, out = (gpu.alloc(stack, m*n*2) for _ in range(3))
                    prefix, dtype = ("tc103_", "bf16") if native else ("tc_", "fp16")
                    elem = gpu.call("swiglu_elem_"+dtype, _ceil(m*n, 256), a, b, out, m*n)
                    for tile in (("128x64", "128x128") if native else ("128x64",)):
                        pair = prefix+"pair_"+tile
                        fused = [launch(pair, x, w, u, out)]
                        for control in ((tile,) if native else (tile, "64x128")):
                            plain = prefix+"plain_"+control
                            base = [launch(plain, x, w, a), launch(plain, x, u, b), elem]
                            regs = receipt["resources"]
                            compare(("tc103_" if native else "")+f"pair_{tile}_dual_swiglu",
                                    [m, n, k], plain, base, fused, dtype=dtype,
                                    incremental_vgprs=regs[pair]["num_regs"]-regs[plain]["num_regs"],
                                    baseline_projection_fence=dtype, fused_projection="f32")
            k, n = n, k
            with ExitStack() as stack:
                x, w, res = matrix(m*k), matrix(n*k), matrix(m*n)
                tmp, out = (gpu.alloc(stack, m*n*2) for _ in range(2))
                for tile in ("64x128", "128x64"):
                    plain = "tc_plain_"+tile
                    compare("down_proj_residual_add", [m, n, k], plain,
                            [launch(plain, x, w, tmp),
                             gpu.call("residual_add_fp16", _ceil(m*n, 256), tmp, res, out, m*n)],
                            [launch("tc_res_"+tile, x, w, res, out)])

        k = n = 256 if quick else 4096
        for m in ((64,) if quick else (512, 1024, 8192)):
            with ExitStack() as stack:
                x, w = matrix(m*k), matrix(n*k)
                tmp, q, scales = (gpu.alloc(stack, size) for size in (m*n*2, m*n, m*n//8))
                plain = launch("tc_plain_64x128", x, w, tmp)
                for g in (128, 32):
                    for fp8, codec in enumerate(("int8", "fp8")):
                        fused = [launch(f"tc_wq_{codec}_g{g}_64x128", x, w, q, scales)]
                        quant = gpu.call("quant_tile_standalone", _ceil(m*n, 1024), tmp,
                                         q, scales, m, n, g, fp8, 0)
                        compare("warp_quant_"+codec, [m, n, k], "plain+quant", [plain, quant],
                                fused, group_size=g)
                        if g == 128 and not fp8 and m <= 1024:
                            control = "tc_int8_smem2x2_g128_64x128"
                            compare("warp_quant_int8_g128", [m, n, k], control,
                                    [launch(control, x, w, q, scales)], fused, group_size=g)

        for m in ((1, 64) if quick else (1, 16, 64, 128, 512, 1024)):
            with ExitStack() as stack:
                x, w, gamma = matrix(m*k), matrix(n*k), matrix(k)
                rs, norm, out = (gpu.alloc(stack, size) for size in (m*4, m*k*2, m*n*2))
                tile = "16x128" if m <= 16 else "64x128"
                rstd = gpu.call("rmsnorm_rstd_only", m, x, rs, k, 1e-6)
                apply = gpu.call("rms_apply_fp16", _ceil(m*k, 256), x, gamma, rs, norm, m, k)
                full = gpu.call("rmsnorm_full_fp16", m, x, gamma, norm, k, 1e-6)
                plain = launch("tc_plain_"+tile, norm, w, out)
                fused = [rstd, launch("tc_rf_affine_"+tile, x, w, gamma, rs, out)]
                for label, ops in (("rmsnorm_full+plain", [full, plain]),
                                   ("rstd+apply+plain", [rstd, apply, plain])):
                    compare("scale_affine", [m, n, k], label, ops, fused, tile=tile)

        n, k = (256, 96) if quick else (2048, 768)
        experts = top = 8
        for t in ((16,) if quick else (16, 1024, 8192)):
            layout = _moe_layout(t, top, experts)
            for bf in range(1 + gpu.bf162_atomic):
                with ExitStack() as stack:
                    x, w = matrix(t*top*k, bf), matrix(experts*n*k, bf)
                    rw = gpu.upload(stack, rng.random(t*top, dtype=np.float32))
                    paths, _ = _moe_ops(gpu, stack, t, top, n, k, layout, x, w, rw, bf)
                    baseline = paths.pop("unfused")
                    for name, ops in paths.items():
                        volume = t*n*(4 if name == "atomic_f32_twopass" else 2)
                        atomic = name.startswith("atomic")
                        budget = SCATTER_L2_FRACTION*l2
                        compare("moe_scatter", [t, n, k], "disp+gather", baseline, ops,
                                mode=name, dtype="bf16" if bf else "fp16", experts=experts,
                                k_top=top, v_out_bytes=volume, l2_budget_bytes=budget,
                                admissible=not atomic or volume <= budget,
                                zero_bytes=volume if atomic else 0,
                                order="BOUNDED" if atomic else "ORDERED")


def _resource_gates(receipt):
    resources, arch = receipt["resources"], receipt["arch"]
    reports = list(resources.values())
    receipt["all_spill_zero"] = bool(reports) and all(r["spill_gate_pass"] for r in reports)
    receipt["all_local_zero"] = bool(reports) and all(r["zero_local_gate"] for r in reports)
    regs = {name: r["num_regs"] for name, r in resources.items()}
    deltas = {name: count - regs[name.replace("_pair_", "_plain_")]
              for name, count in regs.items() if name.startswith("tc103_pair_")}
    receipt["incremental_vgprs"] = deltas
    res_deltas = {
        name: count - regs["tc_plain_" + name.split("_")[-1]]
        for name, count in regs.items() if name.startswith("tc_res_")
    }
    receipt["residual_register_deltas"] = res_deltas
    receipt["residual_register_delta"] = max(res_deltas.values()) if res_deltas else 0
    receipt["gate_summary"].update(
        zero_local=receipt["all_local_zero"], zero_spills=receipt["all_spill_zero"],
        resident=all(r["active_blocks_per_sm"] > 0 and
                     r["dynamic_shared_bytes"] <= r["max_dynamic_shared_bytes"] for r in reports),
        pair=all(_eligible(Wave50ResourceReport(**r), arch, 128, int(name.split("x")[-1]))
                 for name, r in resources.items() if "_pair_" in name),
        tmem_registers=all(v <= B300_MAX_INC_VGPRS for v in deltas.values()),
        warp_quant_registers=arch != "sm_89" or all(
            count <= 128 for name, count in regs.items() if name.startswith("tc_wq_")),
        residual_register_neutral=all(v <= 0 for v in res_deltas.values()))


def run_live_cert(out="wave50_cuda.json", *, warmups=10, pairs=20, quick=False):
    """Quick reduces the shape sweep only. Keep the same sampling thresholds."""
    warmups, pairs = max(10, warmups), max(20, pairs)
    pairs += pairs % 2
    receipt = dict(warmups=warmups, pairs=pairs, quick=quick, all_spill_zero=False,
                   all_local_zero=False, all_parity_pass=False, gate_summary={},
                   parity=[], benchmarks=[])
    try:
        with ExitStack() as owner:
            gpu = _Cuda(owner, receipt)
            _resource_gates(receipt)
            _parity(gpu, receipt["parity"])
            receipt["all_parity_pass"] = bool(receipt["parity"]) and all(
                r["passed"] for r in receipt["parity"])
            receipt["gate_summary"]["parity"] = receipt["all_parity_pass"]
            _benchmarks(gpu, receipt, warmups, pairs, quick)
            receipt["nvidia_smi_after"] = _smi()
    except BaseException as exc:
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        receipt["gate_summary"]["completed"] = False
        raise
    finally:
        Path(out).write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    failed = [key for key, ok in receipt["gate_summary"].items() if not ok]
    if failed:
        raise AssertionError(f"Wave 50 gates failed {failed}, receipt saved to {out}")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-cert", action="store_true", required=True)
    parser.add_argument("--out", default="wave50_cuda.json")
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    result = run_live_cert(args.out, warmups=args.warmups, pairs=args.pairs, quick=args.quick)
    print(json.dumps(result["gate_summary"]))


if __name__ == "__main__":
    main()
