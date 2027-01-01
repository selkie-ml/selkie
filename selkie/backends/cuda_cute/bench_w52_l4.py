"""Wave 52 L4 certificate. Run with the repository root on PYTHONPATH.

The FP16 experiment shares the production asynchronous tile, but has no
scalar fallback. All dimensions must be multiples of eight (16-byte copies).
Only the live path loads the CUDA driver. Compilation needs NVRTC alone.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import ctypes as ct
from ctypes import byref
from dataclasses import dataclass
import glob
import json
from math import prod
from pathlib import Path
import re
from statistics import median
import sys
from types import SimpleNamespace

import numpy as np

from selkie import autodiff as ad
from selkie.backends.cuda_cute import train_emit as train
from selkie.backends.cuda_cute.counter_driver import _CUDA, _NVRTC, _call, _library
from selkie.backends.cuda_cute.emit import _mma
from selkie.contracts import VerificationError
from selkie.models import llama3_8b

assert "torch" not in sys.modules and "mlx" not in sys.modules

DEFAULT = (2048, 4096, 11008)
SMALL = (64, 256, 512)
STORE, COARSE = "store_all", "coarse_remat"
SEPARATE, CAND = "rb_recompute_once_unaliased", "rb_recompute_once_inplace"
MODES = STORE, COARSE, SEPARATE, CAND
OUTPUTS = "out", "dx", "dgamma", "dwd", "dwg", "dwu"
MIB = 1 << 20
LIMIT = 0.00058


def _production_source():
    spec = llama3_8b(layers=1, d_model=256, n_heads=4, kv_heads=2,
                     head_dim=64, ffn_dim=512, vocab=512)
    graph = ad.build_training_graph(spec, seq_len=8)
    try:
        train.emit_cuda_training_plan(graph, arch="sm89", codec="fp16", pdl=False)
    except VerificationError as exc:
        assert "bf16 or fp8 training" in str(exc)
    else:
        raise AssertionError("FP16 escaped the isolated experiment")
    remat = SimpleNamespace(op_actions=dict.fromkeys(
        ("l0.mlp_norm", "l0.swiglu"), "remat_once_transient"))
    plan = train.emit_cuda_training_plan(graph, remat, arch="sm89", codec="bf16", pdl=False)
    assert plan.alias_proofs[0].in_place and plan.alias_proofs[0].h_tmp_reused_for_rms
    return train.emit_cuda_training_source(plan)


_HALF = r"""
using uint32_t = unsigned int;
using Half = unsigned short;
__device__ inline Half half_rn(float v) {
    Half r;
    asm("cvt.rn.f16.f32 %0,%1;" : "=h"(r) : "f"(v));
    return r;
}
__device__ inline float fp32(Half v) {
    float r;
    asm("cvt.f32.f16 %0,%1;" : "=f"(r) : "h"(v));
    return r;
}
__device__ inline void wait_dependency() {}
__device__ inline void trigger_dependents() {}
"""

_MATMUL = r"""
template<bool TransA, bool TransB, bool Add, class Out>
__device__ __forceinline__ void mm(const Half* A, const Half* B, Out* out, int M, int N, int K) {
@state
    constexpr int A_TILE_C16 = TM / 8, B_TILE_C16 = TN / 8, ELEMS_PER_C16 = 8;
@async
@epilogue
"""

_PROJECTIONS = r"""
extern "C" __global__ void project(const Half* a, const Half* b, Half* c, int m, int n, int k) {
    mm<false, false, false>(a,b,c,m,n,k);
}
extern "C" __global__ void output_proj(const Half* a, const Half* b, float* c, int m, int n, int k) {
    mm<false, false, false>(a,b,c,m,n,k);
}
extern "C" __global__ void input_grad(const Half* a, const Half* b, Half* c, int m, int n, int k) {
    mm<false, true, false>(a,b,c,m,n,k);
}
extern "C" __global__ void input_first(const Half* a, const Half* b, float* c, int m, int n, int k) {
    mm<false, true, false>(a,b,c,m,n,k);
}
extern "C" __global__ void input_add(const Half* a, const Half* b, float* c, int m, int n, int k) {
    mm<false, true, true>(a,b,c,m,n,k);
}
extern "C" __global__ void weight_grad(const Half* a, const Half* b, float* c, int m, int n, int k) {
    mm<true, true, false>(a,b,c,m,n,k);
}
"""

_POINTWISE = r"""
extern "C" __global__ void swiglu_store(const Half* g, const Half* u, Half* s, Half* h, size_t n) {
    size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < n) {
        float v = fp32(g[i]);
        Half a = half_rn(v * (1.f / (1.f + expf(-v))));
        s[i] = a;
        h[i] = half_rn(fp32(a) * fp32(u[i]));
    }
}
extern "C" __global__ void swiglu_saved_bwd(const Half* gate, const Half* up, const Half* dh,
                                            const Half* s, Half* dg, Half* du, size_t n) {
    size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < n) {
        float g = fp32(gate[i]), uv = fp32(up[i]), d = fp32(dh[i]);
        float sig = 1.f / (1.f + expf(-g));
        dg[i] = half_rn(d * uv * sig * (1.f + g * (1.f - sig)));
        du[i] = half_rn(d * fp32(s[i]));
    }
}
__device__ inline float row_sum(float x) {
    __shared__ float sums[8];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int d=16; d; d/=2) x += __shfl_down_sync(0xffffffff, x, d);
    if (!lane) sums[warp] = x;
    __syncthreads();
    x = lane < 8 ? sums[lane] : 0.f;
    for (int d=4; d; d/=2) x += __shfl_down_sync(0xffffffff, x, d);
    return __shfl_sync(0xffffffff, x, 0);
}
extern "C" __global__ void rms(const Half* x, const Half* gamma, float* r, Half* y, int D) {
    size_t base = size_t(blockIdx.x)*D;
    float sum = 0;
    for (int j=threadIdx.x; j<D; j+=blockDim.x) {
        float t = fp32(x[base+j]);
        sum += t*t;
    }
    float inv = rsqrtf(row_sum(sum)/D + 1.e-5f);
    if (!threadIdx.x) r[blockIdx.x] = inv;
    for (int j=threadIdx.x; j<D; j+=blockDim.x)
        y[base+j] = half_rn(fp32(x[base+j])*inv*fp32(gamma[j]));
}
extern "C" __global__ void rms_bwd(const Half* x, const Half* gamma, const float* r,
                                   const float* dy, float* dx, int D) {
    size_t base = size_t(blockIdx.x)*D;
    float inv = r[blockIdx.x], sum = 0;
    for (int j=threadIdx.x; j<D; j+=blockDim.x)
        sum += fp32(x[base+j])*dy[base+j]*fp32(gamma[j]);
    float corr = row_sum(sum)*inv*inv/D;
    for (int j=threadIdx.x; j<D; j+=blockDim.x)
        dx[base+j] = inv*(dy[base+j]*fp32(gamma[j])-fp32(x[base+j])*corr);
}
extern "C" __global__ void gamma_grad(const Half* x, const float* r, const float* dy,
                                      float* dg, int M, int D) {
    int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j >= D) return;
    float sum = 0;
    for (int i=0; i<M; ++i) sum += dy[i*D+j]*fp32(x[i*D+j])*r[i];
    dg[j] = sum;
}
// Read the whole slot after delaying each CTA, including the portion RMS overwrites.
extern "C" __global__ void delayed_reader(const volatile Half* h, Half* copy, size_t n) {
    size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    unsigned long long start = clock64();
    while (clock64()-start < 30000ull) {}
    if (i < n) copy[i] = h[i];
}
extern "C" __global__ void max_diff(const float* a, const float* b, unsigned* result, size_t n) {
    size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < n) {
        float delta = fabsf(a[i]-b[i]);
        if (delta != 0.f) atomicMax(result, isfinite(delta) ? __float_as_uint(delta) : 0x7f800000u);
    }
}
"""


def _fp16_source():
    # Reuse the same tile addressing, ldmatrix and MMA pipeline as production.
    store = """if constexpr (sizeof(Out) == 2) out[j] = half_rn(acc[f][i]);
                    else if constexpr (Add) out[j] += acc[f][i];
                    else out[j] = acc[f][i];"""
    mm = (_MATMUL.replace("@state", train._TILE_STATE).replace("@async", train._ASYNC_MMA)
          .replace("@epilogue", train._STORE_TILE.replace("@store", store)))
    gemm = ((train._TILE + mm).replace("@input", "Half").replace("@tm", "64")
            .replace("@tn", "128").replace("@tk", "16").replace("@threads", "128")
            .replace("@mma", _mma("sm89", "fp16")))
    # Use the exact production register load order and beta semantics.
    pointwise = (train._REMAT_KERNELS.replace("selkie_train_", "").replace("__nv_bfloat16", "Half")
                 .replace("__float2bfloat16", "half_rn").replace("__bfloat162float", "fp32")
                 .replace("swiglu_bwd_emit_h(", "swiglu_bwd_emit_h_inplace("))
    return _HALF + gemm + _PROJECTIONS + pointwise + _POINTWISE


def check_zero_spills(log: str, expected=()) -> dict:
    """Missing assembler evidence for even one entry invalidates the certificate."""
    entries = re.split(r"Compiling entry function\s+['\"]([^'\"]+)['\"]", log)
    spills = {}
    for name, body in zip(entries[1::2], entries[2::2]):
        matches = re.findall(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", body)
        if len(matches) != 1 or name in spills:
            raise ValueError(f"missing or ambiguous spill evidence for {name}")
        stores, loads = map(int, matches[0])
        spills[name] = dict(spill_stores=stores, spill_loads=loads)
    missing = set(expected) - spills.keys()
    if not spills or missing:
        raise ValueError(f"incomplete ptxas entry log, missing {sorted(missing)}")
    return dict(kernels=spills, all_zero=all(not any(v.values()) for v in spills.values()))


def _nvrtc():
    for path in ("libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12",
                 *glob.glob("/usr/local/cuda*/lib64/libnvrtc.so*")):
        try:
            return _library(path, _NVRTC)
        except OSError:
            continue
    raise RuntimeError("CUDA 12 or 13 libnvrtc.so required")


def _compile(rtc, source, name):
    prog = ct.c_void_p()
    _call(rtc.nvrtcCreateProgram, byref(prog), source.encode(), name.encode(), 0, None, None)
    try:
        options = (b"--gpu-architecture=sm_89", b"--std=c++17", b"-Xptxas=-v", b"--fmad=false")
        rc = rtc.nvrtcCompileProgram(prog, len(options), (ct.c_char_p * len(options))(*options))
        size = ct.c_size_t()
        _call(rtc.nvrtcGetProgramLogSize, prog, byref(size))
        buf = ct.create_string_buffer(size.value)
        _call(rtc.nvrtcGetProgramLog, prog, buf)
        log = buf.value.decode(errors="replace")
        if rc:
            raise RuntimeError(f"NVRTC {name} failed ({rc})\n{log}")
        _call(rtc.nvrtcGetCUBINSize, prog, byref(size))
        if not size.value:
            raise RuntimeError(f"NVRTC returned an empty CUBIN for {name}")
        image = ct.create_string_buffer(size.value)
        _call(rtc.nvrtcGetCUBIN, prog, image)
        expected = re.findall(r'extern "C" __global__ void (\w+)\(', source)
        return image.raw, check_zero_spills(log, expected)
    finally:
        _call(rtc.nvrtcDestroyProgram, byref(prog))


_ADAPTER = r"""
using uint32_t = unsigned int;
using B = unsigned short;
__device__ inline float b2f(B x) { return __uint_as_float(uint32_t(x) << 16); }
__device__ inline B f2b(float x) {
    B bits;
    asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(bits) : "f"(x));
    return bits;
}
extern "C" __global__ void f32_to_bf16(const float* src, B* dst, size_t n) {
    size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f2b(src[i]);
}
extern "C" __global__ void bf16_to_f32(const B* src, float* dst, size_t n) {
    size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < n) dst[i] = b2f(src[i]);
}
__device__ inline float row_sum_b(float x) {
    __shared__ float sums[8];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int d=16; d; d/=2) x += __shfl_down_sync(0xffffffff, x, d);
    if (!lane) sums[warp] = x;
    __syncthreads();
    x = lane < 8 ? sums[lane] : 0.f;
    for (int d=4; d; d/=2) x += __shfl_down_sync(0xffffffff, x, d);
    return __shfl_sync(0xffffffff, x, 0);
}
extern "C" __global__ void rms_fwd_bf16(const B* x, const B* gamma, float* r, B* y, int D) {
    size_t base = size_t(blockIdx.x)*D;
    float sum = 0.f;
    for (int j=threadIdx.x; j<D; j+=blockDim.x) {
        float t = b2f(x[base+j]);
        sum += t*t;
    }
    float inv = rsqrtf(row_sum_b(sum)/D + 1.e-5f);
    if (!threadIdx.x) r[blockIdx.x] = inv;
    for (int j=threadIdx.x; j<D; j+=blockDim.x)
        y[base+j] = f2b(b2f(x[base+j])*inv*b2f(gamma[j]));
}
"""


def _compile_all():
    rtc = _nvrtc()
    major, minor = ct.c_int(), ct.c_int()
    _call(rtc.nvrtcVersion, byref(major), byref(minor))
    images, spills = {}, {}
    for name, src in (("fp16", _fp16_source()), ("bf16", _production_source()), ("adapter", _ADAPTER)):
        images[name], spills[name] = _compile(rtc, src, name + ".cu")
    spills["all_zero"] = all(v["all_zero"] for v in spills.values())
    return images, dict(nvrtc=f"{major.value}.{minor.value}", arch="sm_89", register_spills=spills)


@dataclass(frozen=True)
class _Launch:
    name: str
    grid: tuple[int, int]
    threads: int
    args: tuple


def _vector(name, n, *buffers, extra=()):
    return _Launch(name, ((n + 255)//256, 1), 256, (*buffers, ct.c_size_t(n), *extra))


def _schedule(shape, mode):
    m, d, i = shape
    if mode not in MODES or any(n <= 0 or n % 8 for n in shape):
        raise ValueError("expected a known mode and positive multiples of eight")
    ops = []

    def mm(name, a, b, c, rows, cols, k):
        ops.append(_Launch(name, ((cols+127)//128, (rows+63)//64), 128,
                           (a, b, c, rows, cols, k)))

    def rms(name, y, r="r"):
        ops.append(_Launch(name, (m, 1), 256, ("x", "gamma", r, y, d)))

    def front(prefix):
        rms("rms", prefix+"y", prefix+"r")
        for v in ("g", "u"):
            mm("project", prefix+"y", "w"+v, prefix+v, m, i, d)

    front("")
    if mode == STORE:
        ops.append(_vector("swiglu_store", m*i, "g", "u", "s", "h"))
    else:
        ops.append(_vector("swiglu_no_s", m*i, "g", "u", "h"))
    mm("output_proj", "h", "wd", "out", m, d, i)
    if mode == COARSE:
        front("re_")
        ops.append(_vector("swiglu_store", m*i, "re_g", "re_u", "s", "re_h"))
    mm("input_grad", "dout", "wd", "dh", m, i, d)
    if mode in (STORE, COARSE):
        prefix = "re_" if mode == COARSE else ""
        mm("weight_grad", "dout", prefix+"h", "dwd", d, i, m)
        ops.append(_vector("swiglu_saved_bwd", m*i, prefix+"g", prefix+"u", "dh", "s", "dg", "du"))
        y = prefix+"y"
    else:
        ops.append(_vector("swiglu_bwd_emit_h_inplace", m*i, "g", "u", "dh",
                           "dg", "du", "h_tmp", extra=(0, 0, 0)))
        mm("weight_grad", "dout", "h_tmp", "dwd", d, i, m)
        rms("rms_apply", "y_tmp")
        y = "y_tmp"
    mm("weight_grad", "dg", y, "dwg", i, d, m)
    mm("weight_grad", "du", y, "dwu", i, d, m)
    mm("input_first", "dg", "wg", "dy", m, d, i)
    mm("input_add", "du", "wu", "dy", m, d, i)
    r = "re_r" if mode == COARSE else "r"
    ops.append(_Launch("rms_bwd", (m, 1), 256, ("x", "gamma", r, "dy", "dx", d)))
    ops.append(_Launch("gamma_grad", ((d+255)//256, 1), 256, ("x", r, "dy", "dgamma", m, d)))
    return ops


def _output_shapes(shape):
    m, d, i = shape
    return dict(out=(m,d), dx=(m,d), dgamma=(d,), dwd=(d,i), dwg=(i,d), dwu=(i,d))


def _layout(shape, mode):
    """Lifetimes and physical bindings for one arm, excluding fixed caller I/O."""
    m, d, i = shape
    ops = _schedule(shape, mode)
    sizes = dict.fromkeys(("g", "u", "h", "s", "dg", "du", "dh", "h_tmp"), 2*m*i)
    sizes.update(x=2*m*d, y=2*m*d, y_tmp=2*m*d, dy=4*m*d, r=4*m)
    sizes.update({"re_"+v: sizes[v] for v in ("g", "u", "h", "y", "r")})
    life = {}
    for j, op in enumerate(ops):
        for v in op.args:
            if isinstance(v, str) and v in sizes:
                life.setdefault(v, [j, j])[1] = j
    binding = {v: v.removeprefix("re_") for v in life}
    if mode == CAND:
        binding.update(dg="g", du="u", y="dh", h="dh", h_tmp="dh", y_tmp="dh", dy="dh")
    elif mode == SEPARATE:
        # Independent VJP outputs. Forward-only buffers die before dH and
        # the old dH allocation is free again by the time y is regenerated.
        binding.update(y="dh", h="dh", y_tmp="dh")
    capacity = {}
    for v, slot in binding.items():
        capacity[slot] = max(capacity.get(slot, 0), sizes[v])
    trace = []
    for j, op in enumerate(ops):
        active = {v: binding[v] for v, (first, last) in life.items() if first <= j <= last}
        occupied = {}
        for v, slot in active.items():
            if slot in occupied:
                assert mode == CAND and op.name == "swiglu_bwd_emit_h_inplace"
                assert (slot, v) in (("g", "dg"), ("u", "du"), ("dh", "h_tmp"))
            occupied[slot] = sizes[v]
        trace.append(dict(kernel=op.name, live=active, live_bytes=sum(occupied.values())))
    boundary = next(j for j, op in enumerate(ops) if op.name == "output_proj")
    saved = sorted(v for v, (first, last) in life.items() if first <= boundary < last)
    saved_bytes = sum(sizes[v] for v in saved)
    peak = max(t["live_bytes"] for t in trace)
    allocated = sum(capacity.values())
    outputs = _output_shapes(shape)
    fixed = 2*m*d + 4*sum(prod(outputs[k]) for k in ("out", "dx"))
    gradients = 4*sum(prod(outputs[k]) for k in ("dgamma", "dwd", "dwg", "dwu"))
    return dict(saved=saved, saved_bytes=saved_bytes, saved_act_mib=saved_bytes/MIB,
                peak_act_plus_transient_mib=peak/MIB, activation_allocation_mib=allocated/MIB,
                caller_dout_out_dx_mib=fixed/MIB, weight_gradients_mib=gradients/MIB,
                non_weight_total_mib=(allocated+fixed)/MIB,
                slot_bytes=capacity, binding=binding, trace=trace)


def _inputs(shape):
    m, d, i = shape
    rng = np.random.default_rng(52)

    def random(size, scale=1):
        return (rng.standard_normal(size, dtype=np.float32)*scale).astype(np.float16)

    return dict(x=random((m,d)), gamma=random(d, .1)+np.float16(1),
                wg=random((i,d), d**-.5), wu=random((i,d), d**-.5),
                wd=random((d,i), i**-.5), dout=random((m,d)))


def _reference(inputs, *, emulate_half=False):
    """Ideal FP64 forward and VJP, or CPU simulation of the FP16 storage boundaries."""
    dtype = np.float32 if emulate_half else np.float64
    x, gamma, wg, wu, wd, dout = (inputs[k].astype(dtype) for k in ("x","gamma","wg","wu","wd","dout"))

    def store(x):
        return x.astype(np.float16).astype(dtype) if emulate_half else x

    r = 1/np.sqrt(np.mean(x*x, axis=1, keepdims=True)+1e-5)
    y = store(x*r*gamma)
    g, u = store(y @ wg.T), store(y @ wu.T)
    sig = 1/(1+np.exp(-g))
    a = store(g*sig)
    h = store(a*u)
    dh = store(dout @ wd)
    dg, du = store(dh*u*sig*(1+g*(1-sig))), store(dh*a)
    dy = dg @ wg + du @ wu
    dx = r*(dy*gamma-x*(x*dy*gamma).mean(axis=1, keepdims=True)*r*r)
    return dict(out=h @ wd.T, dx=dx, dgamma=(dy*x*r).sum(0),
                dwd=dout.T @ h, dwg=dg.T @ y, dwu=du.T @ y)


def _errors(actual, expected):
    return {k: float(np.linalg.norm(actual[k]-expected[k])/np.linalg.norm(expected[k])) for k in OUTPUTS}


def _tile_bijection():
    # Each 16B shared-memory vector has exactly one writer in either orientation.
    for rows in (64, 128):
        for height, width in ((rows, 8), (64, rows//8)):
            addresses = [r*width+(c ^ (r & 7)) for r in range(height) for c in range(width)]
            assert sorted(addresses) == list(range(rows*8))
    # Each MMA accumulator lane writes exactly one copy of its four elements.
    coords = [((warp//2*2+mi)*16+lane//4+8*(v//2),
               (warp%2*8+ni)*8+lane%4*2+v%2)
              for warp in range(4) for lane in range(32)
              for mi in range(2) for ni in range(8) for v in range(4)]
    assert sorted(coords) == [(r,c) for r in range(64) for c in range(128)]
    return True


def _guard_checks():
    reasons = {}
    for fence in ("dw_fork", "comm_stream", "pdl"):
        missing = {fence+"_pending": True}
        proof = train.check_bijective_inplace_legality(**missing)
        ok, reason = train.can_reuse_h_tmp_for_rms(
            h_tmp_bytes=512, y_tmp_bytes=256, reader_completed=True, **missing)
        assert not proof.in_place and not ok and proof.fallback_reason == reason == "unsynchronized_"+fence
        reasons[fence] = reason
    beta = train.check_bijective_inplace_legality(beta_gate=1)
    assert not beta.in_place and beta.fallback_reason == "accumulating_beta"
    return dict(beta=beta.fallback_reason, **reasons)


def _memory(shape):
    layouts = {mode: _layout(shape, mode) for mode in MODES}
    candidate = layouts[CAND]
    reduction = 100*(1-candidate["saved_bytes"]/layouts[STORE]["saved_bytes"])
    return dict(shape=shape, memory=layouts, saved_act_reduction_pct=reduction,
                peak_act_plus_transient_mib=candidate["peak_act_plus_transient_mib"])


def _verdicts(gates):
    return {name: "✓" if ok else "✗" for name, ok in gates.items()}


def self_test(shape=DEFAULT):
    assert "torch" not in sys.modules and "mlx" not in sys.modules
    assert "selkie_train_swiglu_bwd_emit_h" in _production_source()
    src = _fp16_source()
    assert "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in src
    assert src.count("cp.async.cg.shared.global") == 4 and "mma_stage_scalar" not in src
    report = _memory(shape)
    candidate = report["memory"][CAND]
    gates = dict(cpu_fp64=True, tile_address_bijection=True, alias_guards=True)
    if shape == DEFAULT:
        assert round(report["memory"][STORE]["saved_act_mib"], 2) == 204.01
        assert round(candidate["saved_act_mib"], 2) == 102.01
        assert round(candidate["peak_act_plus_transient_mib"], 2) == 145.01
        assert candidate["activation_allocation_mib"] <= 165
        gates.update(saved_act_reduction_pct=abs(report["saved_act_reduction_pct"]-50) < .01,
                     peak_act_plus_transient_mib=report["peak_act_plus_transient_mib"] <= 165)
    inputs = _inputs(SMALL)
    errors = _errors(_reference(inputs, emulate_half=True), _reference(inputs))
    assert max(errors.values()) <= LIMIT
    return dict(mode="cpu_self_test", **report, small_fp64_rel_l2=errors,
                small_fp64_max_rel_l2=max(errors.values()), tile_address_bijection=_tile_bijection(),
                rejected_aliases=_guard_checks(), zero_torch_mlx_ok=True,
                verdicts=_verdicts(gates))


class _Device:
    """Keep ctypes scalar storage alive and resolve all functions before timing."""

    def __init__(self, stack, images):
        self.stack = stack
        cu = self.cu = _library("libcuda.so.1", {
            **_CUDA,
            "cuCtxCreate_v2": (ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_int),
            "cuCtxDestroy_v2": (ct.c_void_p,),
            "cuStreamWaitEvent": (ct.c_void_p, ct.c_void_p, ct.c_uint),
        })
        _call(cu.cuInit, 0)
        dev, ctx = ct.c_int(), ct.c_void_p()
        _call(cu.cuDeviceGet, byref(dev), 0)
        name = ct.create_string_buffer(256)
        _call(cu.cuDeviceGetName, name, len(name), dev)
        self.name = name.value.decode()
        cc = []
        for code in (75, 76):
            value = ct.c_int()
            _call(cu.cuDeviceGetAttribute, byref(value), code, dev)
            cc.append(value.value)
        if cc != [8, 9] or "L4" not in self.name.split():
            raise RuntimeError(f"expected NVIDIA L4 SM89, got {self.name} {cc}")
        _call(cu.cuCtxCreate_v2, byref(ctx), 0, dev)
        stack.callback(_call, cu.cuCtxDestroy_v2, ctx)
        self.modules = {}
        for label, image in images.items():
            module = ct.c_void_p()
            _call(cu.cuModuleLoadData, byref(module), image)
            stack.callback(_call, cu.cuModuleUnload, module)
            self.modules[label] = module
        self.compute, self.fork, self.comm = (self._stream() for _ in range(3))
        self.start, self.end = self.event(), self.event()
        self.elapsed = getattr(cu, "cuEventElapsedTime_v2", None) or cu.cuEventElapsedTime
        self.functions = {}
        self.allocations = {}
        self.act_current = 0
        self.act_hwm = 0

    def _stream(self):
        stream = ct.c_void_p()
        _call(self.cu.cuStreamCreate, byref(stream), 1)
        self.stack.callback(_call, self.cu.cuStreamDestroy_v2, stream)
        self.stack.callback(_call, self.cu.cuStreamSynchronize, stream)
        return stream

    def event(self):
        event = ct.c_void_p()
        _call(self.cu.cuEventCreate, byref(event), 0)
        self.stack.callback(_call, self.cu.cuEventDestroy_v2, event)
        return event

    def sync(self):
        _call(self.cu.cuStreamSynchronize, self.compute)

    def alloc(self, nbytes, *, activation=False):
        ptr = ct.c_uint64()
        _call(self.cu.cuMemAlloc_v2, byref(ptr), nbytes)
        self.stack.callback(_call, self.cu.cuMemFree_v2, ptr)
        self.allocations[ptr.value] = nbytes
        if activation:
            self.act_current += nbytes
            self.act_hwm = max(self.act_hwm, self.act_current)
        return ptr

    def upload(self, data, dst=None):
        data = np.ascontiguousarray(data)
        ptr = self.alloc(data.nbytes) if dst is None else dst
        _call(self.cu.cuMemcpyHtoD_v2, ptr, data.ctypes.data, data.nbytes)
        # Pageable HtoD may return after staging. Nonblocking streams do
        # not implicitly wait for the default stream's DMA to complete.
        _call(self.cu.cuStreamSynchronize, None)
        return ptr

    def read(self, ptr, shape, dtype=np.float32):
        self.sync()
        result = np.empty(shape, dtype=dtype)
        _call(self.cu.cuMemcpyDtoH_v2, result.ctypes.data, ptr, result.nbytes)
        return result

    def bind(self, op, buffers, stream=None, module="fp16"):
        key = module, op.name
        if key not in self.functions:
            fn = ct.c_void_p()
            _call(self.cu.cuModuleGetFunction, byref(fn), self.modules[module], op.name.encode())
            self.functions[key] = fn
        fn = self.functions[key]
        values = [buffers[a] if isinstance(a, str) else ct.c_int(a) if isinstance(a, int) else a
                  for a in op.args]
        params = (ct.c_void_p * len(values))(*(ct.addressof(v) for v in values))
        args = (fn, *op.grid, 1, op.threads, 1, 1, 0, stream or self.compute, params, None)

        def launch(keepalive=values):
            _call(self.cu.cuLaunchKernel, *args)
        return launch

    def time(self, run):
        _call(self.cu.cuEventRecord, self.start, self.compute)
        run()
        _call(self.cu.cuEventRecord, self.end, self.compute)
        _call(self.cu.cuEventSynchronize, self.end)
        ms = ct.c_float()
        _call(self.elapsed, byref(ms), self.start, self.end)
        if not 0 < ms.value < float("inf"):
            raise RuntimeError("invalid CUDA event time")
        return ms.value


def _passes_abba_gate(pair: dict, min_ratio: float, *, require_above_noise: bool = False) -> bool:
    center = pair["median_ratio"]
    three_mad = pair["three_mad"]
    if center < min_ratio:
        return False
    if require_above_noise:
        return (center - three_mad) > 1.0
    return (center + three_mad) >= 1.0


def _arm(device, shape, mode, shared, layout):
    start_hwm = device.act_hwm
    device.act_current = 0
    device.act_hwm = 0
    slots = {k: device.alloc(n, activation=True) for k, n in layout["slot_bytes"].items() if k != "x"}
    # Account for caller-supplied saved input x inside activation HWM.
    device.act_current += layout["slot_bytes"]["x"]
    device.act_hwm = max(device.act_hwm, device.act_current)
    slots["x"] = shared["x"]
    buffers = {**shared, **{v: slots[k] for v, k in layout["binding"].items()}}
    buffers.update({k: device.alloc(4*prod(s)) for k, s in _output_shapes(shape).items()})
    # Count distinct cuMemAlloc requests for this arm, including shared x.
    # Caller-owned dout, out and dx remain live in every arm.
    ptrs = {p.value for p in slots.values()}
    layout["device_activation_bytes"] = sum(device.allocations[p] for p in ptrs)
    layout["device_activation_hwm_bytes"] = device.act_hwm
    device.act_hwm = max(start_hwm, device.act_hwm)
    assert layout["device_activation_bytes"] == sum(layout["slot_bytes"].values())
    assert layout["device_activation_hwm_bytes"] == layout["device_activation_bytes"]
    ptrs.update(buffers[k].value for k in ("dout", "out", "dx"))
    layout["device_non_weight_total_bytes"] = sum(device.allocations[p] for p in ptrs)
    if mode == CAND:
        m, d, i = shape
        names = ("g", "u", "dh")
        spans = tuple((buffers[k].value, 2*m*i) for k in names)
        live = [(buffers[k].value, n) for k, n in (("x",2*m*d), ("r",4*m), ("gamma",2*d))]
        proof = train.check_bijective_inplace_legality(
            src_spans=spans, dst_spans=tuple((buffers[k].value, 2*m*i) for k in ("dg","du","h_tmp")),
            src_shapes=((m,i),)*3, src_dtypes=("fp16",)*3, live_spans=live)
        assert proof.in_place and buffers["h_tmp"] is buffers["y_tmp"] is buffers["dy"]
        assert train.can_reuse_h_tmp_for_rms(
            h_tmp_bytes=2*m*i, y_tmp_bytes=2*m*d, reader_completed=True,
            h_offset=buffers["h_tmp"].value, live_spans=live)[0]
    launches = [device.bind(op, buffers) for op in _schedule(shape, mode)]

    def run():
        for launch in launches:
            launch()
    return run, buffers


def _gpu_diffs(device, shape, a, b):
    """Compare every FP32 output element. Treat non-finite results as failures."""
    result = device.upload(np.zeros(len(OUTPUTS), np.float32))
    shapes = _output_shapes(shape)
    for j, name in enumerate(OUTPUTS):
        ptrs = dict(a=a[name], b=b[name], diff=ct.c_uint64(result.value+4*j))
        device.bind(_vector("max_diff", prod(shapes[name]), "a", "b", "diff"), ptrs)()
    values = device.read(result, len(OUTPUTS))
    if not np.isfinite(values).all():
        raise ArithmeticError("non-finite CUDA output")
    return dict(zip(OUTPUTS, map(float, values)))


def _abba(device, a, b, blocks, warmups):
    for _ in range(warmups):
        a()
        b()
    device.sync()
    samples, ratios = [], []
    for _ in range(blocks):
        times = [device.time(run) for run in (a, b, b, a)]
        samples.append(times)
        ratios.append((times[0]+times[3])/(times[1]+times[2]))
    center = median(ratios)
    mad = median(abs(v-center) for v in ratios)
    return dict(abba_ms=samples, a_median_ms=median(v for t in samples for v in (t[0],t[3])),
                b_median_ms=median(v for t in samples for v in (t[1],t[2])),
                paired_ratios=ratios, median_ratio=center, mad=mad, three_mad=3*mad,
                lower_bound_3mad=center-3*mad, upper_bound_3mad=center+3*mad,
                delta_within_3mad=abs(center-1) <= 3*mad)


def _bf16(x):
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((bits+0x7fff+((bits >> 16) & 1)) >> 16).astype(np.uint16)


def _pointwise_stress(device, module):
    """Test overwrite, accumulation, replay and slot reuse against independent NumPy expressions."""
    bf = module == "bf16"
    prefix = "selkie_train_" if bf else ""
    encode = _bf16 if bf else lambda a: a.astype(np.float16)
    dtype = np.uint16 if bf else np.float16

    def decode(a):
        return (a.astype(np.uint32) << 16).view(np.float32) if bf else a.astype(np.float32)

    def rounded(a):
        return decode(encode(a))

    m, d, i = SMALL
    n = m*i
    rng = np.random.default_rng(5252)

    def samples(size):
        return rng.integers(-16, 17, size=size).astype(np.float32)/8

    g, u, dh = (samples(n) for _ in range(3))
    x, gamma = samples((m,d)), samples(d)
    inv = (1/np.sqrt((x*x).mean(axis=1)+1.e-5)).astype(np.float32)
    inputs = dict(g=g, u=u, dh=dh, x=x, gamma=gamma)
    p = {k: device.upload(encode(v)) for k, v in inputs.items()}
    p["r"] = device.upload(inv)
    p["h"] = device.alloc(2*n)
    sig = 1/(1+np.exp(-g))
    af = rounded(g*sig)
    raw = (dh*u*sig*(1+g*(1-sig)), dh*af, af*u)
    diffs = {}

    def check(label, ptr, expected):
        actual = decode(device.read(ptr, expected.shape, dtype))
        diffs[label] = float(np.max(np.abs(actual-rounded(expected))))

    device.bind(_vector(prefix+"swiglu_no_s", n, "g","u","h"), p, module=module)()
    check("forward", p["h"], raw[2])
    names = ("dg","du","h_tmp")
    kernel = prefix+"swiglu_bwd_emit_h" + ("" if bf else "_inplace")
    initial = [np.full(n, v, np.float32) for v in (.375,-.5,.75)]
    out_bufs = {k: device.upload(encode(v)) for k, v in zip(names, initial)}
    # Route beta choices through the production legality guard to choose
    # out-of-place vs in-place destinations automatically.
    src_spans = tuple((p[k].value, 2*n) for k in ("g","u","dh"))
    for betas in ((1,1,1), (1,0,0), (0,0,0)):
        bg, bu, bh = betas
        proof = train.check_bijective_inplace_legality(
            src_spans=src_spans, dst_spans=src_spans, src_shapes=((m,i),)*3,
            src_dtypes=("bf16" if bf else "fp16",)*3,
            beta_gate=bg, beta_up=bu, beta_h=bh)
        if not proof.in_place:
            assert proof.fallback_reason == "accumulating_beta"
            for k, v in zip(names, initial):
                device.upload(encode(v), dst=out_bufs[k])
            dests = out_bufs
            label = f"beta_{bg}{bu}{bh}"
        else:
            assert not any(betas)
            dests = {d: p[s] for d, s in zip(names, ("g","u","dh"))}
            label = "inplace_beta0"
        bindings = {**p, **dests}
        device.bind(_vector(kernel, n, "g","u","dh", *names, extra=betas),
                    bindings, module=module)()
        for k, value, prev, beta in zip(names, raw, initial, betas):
            check(f"{label}_{k}", dests[k], value+beta*prev)
    # Verify rms_apply reuses the h_tmp (== dh) slot after reader completion.
    ok, reason = train.can_reuse_h_tmp_for_rms(
        h_tmp_bytes=2*n, y_tmp_bytes=2*m*d, reader_completed=True,
        h_offset=p["dh"].value, live_spans=((p["x"].value, 2*m*d), (p["gamma"].value, 2*d), (p["r"].value, 4*m)))
    assert ok and reason is None
    device.bind(_Launch(prefix+"rms_apply", (m,1), 256, ("x","gamma","r","dh",d)),
                p, module=module)()
    check("rms_apply", p["dh"], x*inv[:,None]*gamma)
    return dict(max_diff=max(diffs.values()), diffs=diffs)


def _run_production_bf16_e2e(device):
    """Run all six outputs through the unmodified production BF16 train_emit.py kernels."""
    m, d, i = SMALL
    rng = np.random.default_rng(152)

    def decode(a):
        return (a.astype(np.uint32) << 16).view(np.float32)

    def rnd(a):
        return decode(_bf16(a))

    def rand(shape, scale=1.0):
        return (rng.standard_normal(shape, dtype=np.float32) * scale)

    host = dict(
        x=rand((m, d)), gamma=rand((d,), 0.1) + 1.0,
        wg=rand((i, d), d**-0.5), wu=rand((i, d), d**-0.5),
        wd=rand((d, i), i**-0.5), dout=rand((m, d)),
    )
    bf = {k: device.upload(_bf16(v)) for k, v in host.items()}
    r_buf = device.alloc(4 * m)
    y_buf = device.alloc(2 * m * d)
    g_buf = device.alloc(2 * m * i)
    u_buf = device.alloc(2 * m * i)
    dh_buf = device.alloc(2 * m * i)
    gf = device.alloc(4 * m * i)
    uf = device.alloc(4 * m * i)
    out_f = device.alloc(4 * m * d)
    dhf = device.alloc(4 * m * i)
    dwd_f = device.alloc(4 * d * i)
    dwg_f = device.alloc(4 * i * d)
    dwu_f = device.alloc(4 * i * d)
    dy_f = device.alloc(4 * m * d)
    x_f = device.alloc(4 * m * d)
    gamma_f = device.alloc(4 * d)
    dx_f = device.alloc(4 * m * d)
    dgamma_f = device.alloc(4 * d)
    _call(device.cu.cuMemsetD8Async, dgamma_f, 0, 4 * d, device.compute)
    _call(device.cu.cuStreamSynchronize, None)

    from selkie.backends.cuda_cute.emit import emit_cute_dsl_descriptor
    native = emit_cute_dsl_descriptor("Linear", "sm89", (1,), "bf16", pdl_overlap=False)
    bf_tm, bf_tn, _ = native.cta_tile
    bf_threads = native.threads

    def gemm(kname, a, b, c, gm, gn, gk, *extra):
        if kname == "selkie_train_fwd":
            rows, cols = gm, gn
        elif kname == "selkie_train_dx":
            rows, cols = gm, gk
        else:
            rows, cols = gn, gk
        device.bind(_Launch(kname, ((cols+bf_tn-1)//bf_tn, (rows+bf_tm-1)//bf_tm), bf_threads,
                            (a, b, c, gm, gn, gk, ct.c_float(1.0), ct.c_float(1.0), *extra)),
                    {}, module="bf16")()

    # Forward: rms_fwd_bf16 -> gate/up -> swiglu_no_s -> out
    device.bind(_Launch("rms_fwd_bf16", (m, 1), 256, (bf["x"], bf["gamma"], r_buf, y_buf, d)),
                {}, module="adapter")()
    gemm("selkie_train_fwd", y_buf, bf["wg"], gf, m, i, d)
    gemm("selkie_train_fwd", y_buf, bf["wu"], uf, m, i, d)
    device.bind(_vector("f32_to_bf16", m*i, gf, g_buf), {}, module="adapter")()
    device.bind(_vector("f32_to_bf16", m*i, uf, u_buf), {}, module="adapter")()
    # Use dh_buf as transient h slot for forward output_proj (then dead before input_grad).
    device.bind(_vector("selkie_train_swiglu_no_s", m*i, g_buf, u_buf, dh_buf), {}, module="bf16")()
    gemm("selkie_train_fwd", dh_buf, bf["wd"], out_f, m, d, i)
    # Backward: dh -> bijective in-place swiglu_bwd_emit_h -> dwd -> rms_apply(into dh_buf) -> dwg/dwu -> dy -> rmsnorm_bwd
    gemm("selkie_train_dx", bf["dout"], bf["wd"], dhf, m, d, i, 0)
    device.bind(_vector("f32_to_bf16", m*i, dhf, dh_buf), {}, module="adapter")()
    proof = train.check_bijective_inplace_legality(
        src_spans=((g_buf.value, 2*m*i), (u_buf.value, 2*m*i), (dh_buf.value, 2*m*i)),
        dst_spans=((g_buf.value, 2*m*i), (u_buf.value, 2*m*i), (dh_buf.value, 2*m*i)),
        src_shapes=((m, i),)*3, src_dtypes=("bf16",)*3,
        live_spans=((bf["x"].value, 2*m*d), (bf["gamma"].value, 2*d), (r_buf.value, 4*m)))
    assert proof.in_place
    device.bind(_vector("selkie_train_swiglu_bwd_emit_h", m*i, g_buf, u_buf, dh_buf,
                        g_buf, u_buf, dh_buf, extra=(0, 0, 0)), {}, module="bf16")()
    gemm("selkie_train_dw", bf["dout"], dh_buf, dwd_f, m, d, i, 0)
    ok, _ = train.can_reuse_h_tmp_for_rms(
        h_tmp_bytes=2*m*i, y_tmp_bytes=2*m*d, reader_completed=True,
        h_offset=dh_buf.value,
        live_spans=((bf["x"].value, 2*m*d), (bf["gamma"].value, 2*d), (r_buf.value, 4*m)))
    assert ok
    device.bind(_Launch("selkie_train_rms_apply", (m, 1), bf_threads,
                        (bf["x"], bf["gamma"], r_buf, dh_buf, d)), {}, module="bf16")()
    gemm("selkie_train_dw", g_buf, dh_buf, dwg_f, m, i, d, 0)
    gemm("selkie_train_dw", u_buf, dh_buf, dwu_f, m, i, d, 0)
    gemm("selkie_train_dx", g_buf, bf["wg"], dy_f, m, i, d, 0)
    gemm("selkie_train_dx", u_buf, bf["wu"], dy_f, m, i, d, 1)
    device.bind(_vector("bf16_to_f32", m*d, bf["x"], x_f), {}, module="adapter")()
    device.bind(_vector("bf16_to_f32", d, bf["gamma"], gamma_f), {}, module="adapter")()
    device.bind(_Launch("selkie_train_rmsnorm_bwd", (m, 1), bf_threads,
                        (x_f, dy_f, gamma_f, r_buf, dx_f, dgamma_f, d, 0)), {}, module="bf16")()

    # Independent NumPy BF16-rounded reference
    xr, gr, wgr, wur, wdr, dor = (rnd(host[k]) for k in ("x","gamma","wg","wu","wd","dout"))
    inv = (1/np.sqrt(np.mean(xr*xr, axis=1, keepdims=True)+1e-5)).astype(np.float32)
    yr = rnd(xr * inv * gr)
    gr_o, ur_o = rnd(yr @ wgr.T), rnd(yr @ wur.T)
    sig = 1/(1+np.exp(-gr_o))
    af = rnd(gr_o * sig)
    hr = rnd(af * ur_o)
    dhr = rnd(dor @ wdr)
    dgr, dur = rnd(dhr * ur_o * sig * (1 + gr_o * (1 - sig))), rnd(dhr * af)
    dy = dgr @ wgr + dur @ wur
    dx_ref = inv * (dy * gr - xr * (xr * dy * gr).mean(axis=1, keepdims=True) * inv * inv)
    refs = dict(out=hr @ wdr.T, dwd=dor.T @ hr, dwg=dgr.T @ yr, dwu=dur.T @ yr,
                dx=dx_ref, dgamma=(dy * xr * inv).sum(0))
    actuals = dict(out=device.read(out_f, (m, d)), dwd=device.read(dwd_f, (d, i)),
                   dwg=device.read(dwg_f, (i, d)), dwu=device.read(dwu_f, (i, d)),
                   dx=device.read(dx_f, (m, d)), dgamma=device.read(dgamma_f, (d,)))
    rel_l2 = {k: float(np.linalg.norm(actuals[k]-refs[k])/np.linalg.norm(refs[k])) for k in OUTPUTS}
    return dict(shape=SMALL, rel_l2=rel_l2, max_rel_l2=max(rel_l2.values()),
                all_finite=all(np.isfinite(v).all() for v in actuals.values()))


def _race_stress(device, shape, buffers, serialized, saved_h):
    """Fork dW and two independent delayed reads. Both joins must precede rms_apply."""
    cu = device.cu
    m, _, i = shape
    ready, joined_dw, joined_comm = (device.event() for _ in range(3))
    copies = [device.alloc(2*m*i) for _ in range(2)]
    streams = device.fork, device.comm
    readers = [device.bind(_vector("delayed_reader", m*i, "h_tmp", "copy"),
                           dict(buffers, copy=ptr), stream) for ptr, stream in zip(copies, streams)]
    ops = _schedule(shape, CAND)
    split = next(j for j, op in enumerate(ops) if "dwd" in op.args)
    assert ops[split+1].name == "rms_apply"
    launches = [device.bind(op, buffers, device.fork if j == split else device.compute)
                for j, op in enumerate(ops)]
    peak, races = 0., 0
    for _ in range(20):
        for run in launches[:split]:
            run()
        _call(cu.cuEventRecord, ready, device.compute)
        for stream, read, done in zip(streams, readers, (joined_dw, joined_comm)):
            _call(cu.cuStreamWaitEvent, stream, ready, 0)
            if stream is device.fork:
                launches[split]()
            read()
            _call(cu.cuEventRecord, done, stream)
        for done in (joined_dw, joined_comm):
            _call(cu.cuStreamWaitEvent, device.compute, done, 0)
        for run in launches[split+1:]:
            run()
        diff = max(_gpu_diffs(device, shape, buffers, serialized).values())
        # Compare both complete reader snapshots as raw half bits (including -0.0 sign bit).
        baseline = device.read(saved_h, m*i, np.uint16)
        bad = []
        for ptr in copies:
            snap = device.read(ptr, m*i, np.uint16)
            if not np.array_equal(snap, baseline):
                idx = np.flatnonzero(snap != baseline)
                bad.append((int(idx[0]), int(snap[idx[0]]), int(baseline[idx[0]]), int(len(idx))))
        races += int(bool(bad) or diff != 0)
        peak = max(diff, peak)
    result = dict(iterations=20, races=races, max_diff=peak, shape=shape)
    if races and bad:
        i0, got, exp, cnt = bad[0]
        result["first_mismatch"] = dict(index=i0, got_hex=f"0x{got:04x}", expected_hex=f"0x{exp:04x}", count=cnt)
    return result


def _run_shape(device, shape, report, blocks, warmups, *, stress):
    host = _inputs(shape)
    shared = {k: device.upload(v) for k, v in host.items()}
    arms = {mode: _arm(device, shape, mode, shared, report["memory"][mode]) for mode in MODES}
    for run, _ in arms.values():
        run()
    device.sync()
    baseline = arms[STORE][1]
    diffs = {k: _gpu_diffs(device, shape, baseline, arms[k][1]) for k in MODES[1:]}
    report.update(full_output_diffs=diffs, max_diff_vs_store_all=max(max(v.values()) for v in diffs.values()))
    if shape == SMALL:
        actual = {k: device.read(arms[CAND][1][k], s) for k, s in _output_shapes(shape).items()}
        errors = _errors(actual, _reference(host))
        report.update(small_fp64_rel_l2=errors, small_fp64_max_rel_l2=max(errors.values()))
    pairs = {mode: _abba(device, arms[mode][0], arms[CAND][0], blocks, warmups)
             for mode in (STORE, COARSE)}
    report.update(timing=pairs, store_all_over_cand_ratio=pairs[STORE]["median_ratio"],
                  coarse_remat_over_cand_ratio=pairs[COARSE]["median_ratio"])
    if stress:
        # Preserve a serialized candidate for all six output comparisons.
        _, concurrent = _arm(device, shape, CAND, shared, report["memory"][CAND])
        report["race_stress"] = _race_stress(device, shape, concurrent, arms[CAND][1], baseline["h"])


def certify(shape, blocks, warmups, compile_only=False):
    images, report = _compile_all()
    gates = dict(register_spills=report["register_spills"]["all_zero"], production_fp16_rejected=True)
    if compile_only:
        report["mode"] = "compile_only"
    else:
        report.update(mode="live", **_memory(shape), rejected_aliases=_guard_checks(),
                      tile_address_bijection=_tile_bijection(), blocks=blocks, warmups=warmups)
        with ExitStack() as stack:
            device = _Device(stack, images)
            report["device"] = device.name
            report["pointwise_stress"] = {name: _pointwise_stress(device, name) for name in ("fp16", "bf16")}
            report["production_bf16_e2e"] = _run_production_bf16_e2e(device)
            small = report["small"] = _memory(SMALL)
            _run_shape(device, SMALL, small, blocks, warmups, stress=False)
            _run_shape(device, shape, report, blocks, warmups, stress=True)
            report["small_fp64_max_rel_l2"] = small["small_fp64_max_rel_l2"]
        race = report["race_stress"]
        bf_e2e = report["production_bf16_e2e"]
        gates.update(saved_act_reduction_pct=abs(report["saved_act_reduction_pct"]-50) <= .01,
                     peak_act_plus_transient_mib=report["peak_act_plus_transient_mib"] <= 165,
                     device_activation_mib=report["memory"][CAND]["device_activation_bytes"]/MIB <= 165,
                     device_activation_hwm_mib=report["memory"][CAND]["device_activation_hwm_bytes"]/MIB <= 165,
                     store_all_over_cand_ratio=_passes_abba_gate(
                         report["timing"][STORE], 1., require_above_noise=False),
                     coarse_remat_over_cand_ratio=_passes_abba_gate(
                         report["timing"][COARSE], 1.25, require_above_noise=True),
                     max_diff_vs_store_all=report["max_diff_vs_store_all"] == small["max_diff_vs_store_all"] == 0.,
                     small_fp64_max_rel_l2=report["small_fp64_max_rel_l2"] <= LIMIT,
                     race_stress=race["races"] == 0 and race["max_diff"] == 0.,
                     fp16_beta=report["pointwise_stress"]["fp16"]["max_diff"] == 0.,
                     production_bf16=(report["pointwise_stress"]["bf16"]["max_diff"] == 0.
                                      and bf_e2e["all_finite"] and bf_e2e["max_rel_l2"] <= 0.02))
    assert "torch" not in sys.modules and "mlx" not in sys.modules
    return dict(**report, zero_torch_mlx_ok=True, verdicts=_verdicts(gates))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg, default in zip(("M","D","I"), DEFAULT):
        parser.add_argument("--"+arg, type=int, default=default)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=3)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--self-test", action="store_true")
    group.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    shape = args.M, args.D, args.I
    if args.blocks < 1 or args.warmups < 0 or any(n <= 0 or n % 8 for n in shape):
        parser.error("use positive multiples of eight, positive blocks and nonnegative warmups")
    report = self_test(shape) if args.self_test else certify(shape, args.blocks, args.warmups, args.compile_only)
    assert "torch" not in sys.modules and "mlx" not in sys.modules
    body = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.out:
        args.out.write_text(body+"\n", encoding="utf-8")
        print(json.dumps(report["verdicts"], ensure_ascii=False))
    else:
        print(body)
    return int("✗" in report["verdicts"].values())


if __name__ == "__main__":
    raise SystemExit(main())
