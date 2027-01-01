"""Standalone Wave 51 CUDA race and numerical checks. No device access on import."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import ctypes as ct
import json
import math
import os
from pathlib import Path
import statistics
import sys
from hashlib import sha256

import numpy as np

from . import cascade_v3 as v3

H_Q, H_KV, D, G = 32, 8, 128, 4
WARMUPS, REPEATS, RACES, SEED = 3, 7, 3, 20270101
TARGETS = ("sm_103a", "sm_103", "sm_100", "sm_89", "compute_89")


def targets(cc):
    if cc == "10.3":
        return TARGETS[:3] + ("compute_89",)
    if cc == "10.0":
        return ("sm_100", "compute_89")
    if cc == "8.9":
        return ("sm_89", "compute_89")
    return ("compute_89",)


I = ct.c_int
U = ct.c_uint
Z = ct.c_size_t
P = ct.c_void_p
Ptr = ct.c_uint64
F = ct.c_float


def _load(names):
    errs = []
    for n in names:
        try:
            return ct.CDLL(n)
        except OSError as e:
            errs.append(str(e))
    raise OSError(" / ".join(errs))


def _check(name, status):
    if status != 0:
        raise RuntimeError(f"{name} failed with code {status}")


def _bind(lib, name, *argtypes, versioned=False, restype=I):
    cands = (f"{name}_v2", name) if versioned else (name,)
    for cand in cands:
        fn = getattr(lib, cand, None)
        if fn is not None:
            fn.argtypes = list(argtypes)
            fn.restype = restype
            return fn
    raise AttributeError(f"missing {name} in {lib._name}")


def compile_nvrtc(source: str, label: str, cc="10.3"):
    root = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    rtc = _load(("libnvrtc.so.13", f"{root}/lib64/libnvrtc.so.13", "libnvrtc.so.12"))
    rtc_create = _bind(rtc, "nvrtcCreateProgram", ct.POINTER(P), ct.c_char_p, ct.c_char_p, I, P, P)
    rtc_compile = _bind(rtc, "nvrtcCompileProgram", P, I, ct.POINTER(ct.c_char_p))
    rtc_log_sz = _bind(rtc, "nvrtcGetProgramLogSize", P, ct.POINTER(Z))
    rtc_log = _bind(rtc, "nvrtcGetProgramLog", P, ct.c_char_p)
    rtc_cubin_sz = _bind(rtc, "nvrtcGetCUBINSize", P, ct.POINTER(Z))
    rtc_cubin = _bind(rtc, "nvrtcGetCUBIN", P, ct.c_char_p)
    rtc_ptx_sz = _bind(rtc, "nvrtcGetPTXSize", P, ct.POINTER(Z))
    rtc_ptx = _bind(rtc, "nvrtcGetPTX", P, ct.c_char_p)
    rtc_destroy = _bind(rtc, "nvrtcDestroyProgram", ct.POINTER(P))
    errs = []
    for target in targets(cc):
        prog = P()
        _check("nvrtcCreateProgram", rtc_create(ct.byref(prog), source.encode(), f"{label}.cu".encode(), 0, None, None))
        try:
            opts = (ct.c_char_p * 3)(b"--std=c++17", f"--gpu-architecture={target}".encode(), b"--ptxas-options=-v")
            rc = rtc_compile(prog, len(opts), opts)
            lsz = Z()
            _check("nvrtcGetProgramLogSize", rtc_log_sz(prog, ct.byref(lsz)))
            lbuf = ct.create_string_buffer(lsz.value)
            _check("nvrtcGetProgramLog", rtc_log(prog, lbuf))
            log = lbuf.value.decode(errors="replace")
            if rc == 0:
                if target.startswith("sm_"):
                    sz = Z()
                    _check("nvrtcGetCUBINSize", rtc_cubin_sz(prog, ct.byref(sz)))
                    buf = ct.create_string_buffer(sz.value)
                    _check("nvrtcGetCUBIN", rtc_cubin(prog, buf))
                    return target, buf.raw, log
                sz = Z()
                _check("nvrtcGetPTXSize", rtc_ptx_sz(prog, ct.byref(sz)))
                buf = ct.create_string_buffer(sz.value)
                _check("nvrtcGetPTX", rtc_ptx(prog, buf))
                return target, buf.raw, log
            errs.append(f"{target}: {log}")
        finally:
            rtc_destroy(ct.byref(prog))
    raise RuntimeError(f"NVRTC failed for {label}: " + "\n".join(errs))


class CudaDriver:
    def __init__(self, stack: ExitStack):
        self.lib = lib = _load(("libcuda.so.1", "/usr/lib/x86_64-linux-gnu/libcuda.so.1"))
        _check("cuInit", _bind(lib, "cuInit", U)(0))
        self.dev = I()
        _check("cuDeviceGet", _bind(lib, "cuDeviceGet", ct.POINTER(I), I)(ct.byref(self.dev), 0))
        maj, mn = I(), I()
        cc = _bind(lib, "cuDeviceComputeCapability", ct.POINTER(I), ct.POINTER(I), I)
        _check("cuDeviceComputeCapability", cc(ct.byref(maj), ct.byref(mn), self.dev))
        self.cc = f"{maj.value}.{mn.value}"
        name_buf = ct.create_string_buffer(256)
        _check("cuDeviceGetName", _bind(lib, "cuDeviceGetName", ct.c_char_p, I, I)(name_buf, 256, self.dev))
        self.name = name_buf.value.decode(errors="replace")
        sms = I()
        _check("cuDeviceGetAttribute", _bind(lib, "cuDeviceGetAttribute", ct.POINTER(I), I, I)(ct.byref(sms), 16, self.dev))
        self.sms = sms.value
        self.ctx = P()
        if getattr(lib, "cuCtxCreate_v2", None) is not None:
            _check("cuCtxCreate_v2", _bind(lib, "cuCtxCreate_v2", ct.POINTER(P), U, I)(ct.byref(self.ctx), 0, self.dev))
        elif getattr(lib, "cuCtxCreate_v4", None) is not None:
            _check("cuCtxCreate_v4", _bind(lib, "cuCtxCreate_v4", ct.POINTER(P), P, U, I)(ct.byref(self.ctx), None, 0, self.dev))
        else:
            _check("cuCtxCreate", _bind(lib, "cuCtxCreate", ct.POINTER(P), U, I)(ct.byref(self.ctx), 0, self.dev))
        self.cuCtxDestroy = _bind(lib, "cuCtxDestroy", P, versioned=True)
        stack.callback(lambda: self.cuCtxDestroy(self.ctx))
        self.cuMemAlloc = _bind(lib, "cuMemAlloc", ct.POINTER(Ptr), Z, versioned=True)
        self.cuMemFree = _bind(lib, "cuMemFree", Ptr, versioned=True)
        self.cuMemcpyHtoD = _bind(lib, "cuMemcpyHtoD", Ptr, P, Z, versioned=True)
        self.cuMemcpyDtoH = _bind(lib, "cuMemcpyDtoH", P, Ptr, Z, versioned=True)
        self.cuModuleLoadData = _bind(lib, "cuModuleLoadData", ct.POINTER(P), P)
        self.cuModuleUnload = _bind(lib, "cuModuleUnload", P)
        self.cuModuleGetFunction = _bind(lib, "cuModuleGetFunction", ct.POINTER(P), P, ct.c_char_p)
        self.cuFuncGetAttribute = _bind(lib, "cuFuncGetAttribute", ct.POINTER(I), I, P)
        self.cuFuncSetAttribute = _bind(lib, "cuFuncSetAttribute", P, I, I)
        self.occupancy = _bind(lib, "cuOccupancyMaxActiveBlocksPerMultiprocessor",
                               ct.POINTER(I), P, I, Z)
        limit = I()
        _check("SMEM opt-in", _bind(lib, "cuDeviceGetAttribute", ct.POINTER(I), I, I)(
            ct.byref(limit), 97, self.dev))
        self.smem_limit = limit.value
        self.cuLaunchKernel = _bind(
            lib, "cuLaunchKernel", P, U, U, U, U, U, U, U, P, ct.POINTER(P), P
        )
        self.cuCtxSynchronize = _bind(lib, "cuCtxSynchronize")
        self.cuEventCreate = _bind(lib, "cuEventCreate", ct.POINTER(P), U)
        self.cuEventRecord = _bind(lib, "cuEventRecord", P, P)
        self.cuEventSynchronize = _bind(lib, "cuEventSynchronize", P)
        self.cuEventElapsedTime = _bind(lib, "cuEventElapsedTime", ct.POINTER(F), P, P)
        self.cuEventDestroy = _bind(lib, "cuEventDestroy", P, versioned=True)

    def load_module(self, stack: ExitStack, image: bytes, kernels):
        mod = P()
        _check("cuModuleLoadData", self.cuModuleLoadData(ct.byref(mod), image))
        stack.callback(lambda: self.cuModuleUnload(mod))
        funcs, attrs = {}, {}
        for name, (threads, dynamic) in kernels.items():
            fn = P()
            _check("cuModuleGetFunction", self.cuModuleGetFunction(ct.byref(fn), mod, name.encode()))
            regs, smem, loc = I(), I(), I()
            for code, value in ((4, regs), (1, smem), (3, loc)):
                _check("cuFuncGetAttribute", self.cuFuncGetAttribute(ct.byref(value), code, fn))
            if smem.value + dynamic > self.smem_limit:
                raise ValueError(f"{name} exceeds SMEM opt-in limit")
            if dynamic:
                _check("cuFuncSetAttribute", self.cuFuncSetAttribute(fn, 8, dynamic))
            blocks = I()
            _check("cuOccupancyMaxActiveBlocksPerMultiprocessor",
                   self.occupancy(ct.byref(blocks), fn, threads, dynamic))
            funcs[name] = fn, dynamic
            attrs[name] = dict(num_regs=regs.value, shared_size_bytes=smem.value,
                               dynamic_smem_bytes=dynamic, local_size_bytes=loc.value,
                               max_active_blocks_per_sm=blocks.value)
        return funcs, attrs

    def launch(self, kernel, grid, block, *args):
        fn, dynamic = kernel
        cargs = []
        for a in args:
            if isinstance(a, Ptr):
                cargs.append(Ptr(a.value))
            elif isinstance(a, int):
                cargs.append(I(a))
            elif isinstance(a, float):
                cargs.append(F(a))
            elif a is None:
                cargs.append(Ptr(0))
            else:
                raise TypeError(f"unsupported arg type {type(a)}")
        ptrs = (P * len(cargs))(*(ct.cast(ct.byref(x), P) for x in cargs))
        gx, gy, gz = (grid + (1, 1, 1))[:3] if isinstance(grid, tuple) else (grid, 1, 1)
        bx, by, bz = (block + (1, 1, 1))[:3] if isinstance(block, tuple) else (block, 1, 1)
        def run(_keep=(cargs, ptrs)):
            _check("cuLaunchKernel", self.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, dynamic, None, ptrs, None))
        return run

    def timed_ms(self, fn):
        a, b = P(), P()
        _check("cuEventCreate", self.cuEventCreate(ct.byref(a), 0))
        _check("cuEventCreate", self.cuEventCreate(ct.byref(b), 0))
        try:
            _check("cuEventRecord", self.cuEventRecord(a, None))
            fn()
            _check("cuEventRecord", self.cuEventRecord(b, None))
            _check("cuEventSynchronize", self.cuEventSynchronize(b))
            ms = F()
            _check("cuEventElapsedTime", self.cuEventElapsedTime(ct.byref(ms), a, b))
            return float(ms.value)
        finally:
            self.cuEventDestroy(a)
            self.cuEventDestroy(b)

    def abba(self, fn_a, fn_b, warmups=WARMUPS, repeats=REPEATS):
        for _ in range(warmups):
            fn_a()
            fn_b()
        _check("cuCtxSynchronize", self.cuCtxSynchronize())
        sa, sb = [], []
        for _ in range(repeats):
            sa.append(self.timed_ms(fn_a))
            sb.append(self.timed_ms(fn_b))
            sb.append(self.timed_ms(fn_b))
            sa.append(self.timed_ms(fn_a))
        return float(statistics.median(sa)), float(statistics.median(sb)), sa, sb


class Pool:
    def __init__(self, gpu: CudaDriver):
        self.gpu = gpu
        self.ptrs = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for p in self.ptrs:
            self.gpu.cuMemFree(p)
        self.ptrs.clear()

    def alloc(self, nbytes: int) -> Ptr:
        p = Ptr()
        _check("cuMemAlloc", self.gpu.cuMemAlloc(ct.byref(p), max(16, nbytes)))
        self.ptrs.append(p)
        return p

    def put(self, arr: np.ndarray) -> Ptr:
        c = np.ascontiguousarray(arr)
        p = self.alloc(c.nbytes)
        if c.nbytes:
            _check("cuMemcpyHtoD", self.gpu.cuMemcpyHtoD(p, c.ctypes.data, c.nbytes))
        return p

    def get(self, p: Ptr, shape, dtype) -> np.ndarray:
        arr = np.empty(shape, dtype=dtype)
        _check("cuMemcpyDtoH", self.gpu.cuMemcpyDtoH(arr.ctypes.data, p, arr.nbytes))
        return arr


def encode_bf16(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def decode_bf16(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def tree_mask(parents):
    masks = []
    for i, p in enumerate(parents):
        masks.append((0 if p < 0 else masks[p]) | (1 << i))
    return masks


def seq(a, b):
    def run():
        a()
        b()
    return run



# Pass-5 grouped BHSD baseline from the Stage-1B probe. Both formats use
# identical partitioning, reductions and output rounding instructions.
_PASS5 = r"""
#define GROUPED_THREADS 128
DEV float2 pair_float(const uint4& a, int i) {
    unsigned w = (&a.x)[i];
    return make_float2(read_scalar_t<DT>(w), read_scalar_t<DT>(w>>16));
}

__device__ __forceinline__ float sum16(float v) {
    const unsigned mask = 0xffffu << (threadIdx.x & 16);
    #pragma unroll
    for (int i = 8; i; i >>= 1) v += __shfl_xor_sync(mask, v, i, 16);
    return v;
}

struct SoftmaxPart { float num[128], peak, mass, pad[2]; };

__device__ __forceinline__ void combine(const SoftmaxPart* in, int count, int lane,
                                        SoftmaxPart* part, uint4* out) {
    float peak = -3.402823466e38f, mass = 0.f, num[8] = {};
    for (int s = lane; s < count; s += 16) peak = fmaxf(peak, in[s].peak);
    #pragma unroll
    for (int i = 8; i; i >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffff, peak, i, 16));
    for (int base = 0; base < count; base += 16) {
        int idx = base + lane;
        float weight = 0.f;
        if (idx < count) {
            weight = expf(in[idx].peak - peak);
            mass = fmaf(weight, in[idx].mass, mass);
        }
        for (int s = 0; s < min(16, count - base); ++s) {
            float w = __shfl_sync(0xffff, weight, s, 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) num[j] = fmaf(in[base + s].num[lane * 8 + j], w, num[j]);
        }
    }
    mass = sum16(mass);
    if (part) {
        if (!lane) { part->peak = peak; part->mass = mass; }
        #pragma unroll
        for (int j = 0; j < 8; ++j) part->num[lane * 8 + j] = num[j];
    } else {
        uint4 y;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            (&y.x)[j] = pack_pair_t<DT>(num[j*2] / mass, num[j*2+1] / mass);
        out[lane] = y;
    }
}

extern "C" __global__ void attention_decode_grouped(const uint4* q, const uint4* keys,
        const uint4* values, const int* slot, uint4* out, SoftmaxPart* parts,
        int H, int KV, int cap, int splits) {
    constexpr int SUBWARPS = GROUPED_THREADS / 16;
    __shared__ SoftmaxPart tmp[SUBWARPS];
    int G_ = H / KV, tiles = (G_ + 3) / 4, tile = blockIdx.x / splits, s = blockIdx.x % splits;
    int kv = tile / tiles, b = kv / KV, g0 = 4 * (tile % tiles), count = min(4, G_ - g0);
    Index head = Index(kv) * G_ + g0;
    int len = slot[Index(2) * b + 1] + 1, active = min(len, splits);
    if (s >= active) return;
    int start = int((long long)s * len / active), end = int((long long)(s + 1) * len / active);
    int row = threadIdx.x / 16, lane = threadIdx.x % 16;
    uint4 query[4];
    float peak[4], mass[4] = {}, num[4][8] = {};
    #pragma unroll
    for (int gi = 0; gi < 4; ++gi) {
        if (gi < count) query[gi] = q[(Index(head) + gi) * 16 + lane];
        peak[gi] = -3.402823466e38f;
    }
    for (int t = start + row; t < end; t += SUBWARPS) {
        Index i = (Index(kv) * cap + t) * 16 + lane;
        uint4 k = keys[i], v = values[i];
        #pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            if (gi >= count) continue;
            float dot = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 a = pair_float(query[gi], j), x = pair_float(k, j);
                dot = fmaf(a.y, x.y, fmaf(a.x, x.x, dot));
            }
            float score = sum16(dot) * rsqrtf(128.f);
            float next = fmaxf(peak[gi], score);
            float a = expf(peak[gi] - next), w = expf(score - next);
            mass[gi] = fmaf(mass[gi], a, w);
            #pragma unroll
            for (int j = 0; j < 8; ++j) num[gi][j] = fmaf(num[gi][j], a, read_scalar_t<DT>(U16((&v.x)[j/2]>>(16*(j%2)))) * w);
            peak[gi] = next;
        }
    }
    #pragma unroll
    for (int gi = 0; gi < 4; ++gi) {
        if (gi >= count) continue;
        if (gi) __syncthreads();
        if (!lane) { tmp[row].peak = peak[gi]; tmp[row].mass = mass[gi]; }
        #pragma unroll
        for (int j = 0; j < 8; ++j) tmp[row].num[lane * 8 + j] = num[gi][j];
        __syncthreads();
        Index h = head + gi;
        if (!row) combine(tmp, min(SUBWARPS, end - start), lane,
                          splits > 1 ? parts + Index(h) * splits + s : nullptr, out + Index(h) * 16);
    }
}

extern "C" __global__ void merge_fast(const SoftmaxPart* parts, const int* slot, uint4* out,
                                      int H, int splits) {
    int h = blockIdx.x;
    combine(parts + Index(h) * splits, min(slot[Index(2) * (h / H) + 1] + 1, splits), threadIdx.x, nullptr, out + Index(h) * 16);
}

// Fair unfactored tree verify (same style as Stage-1 baseline: 1 CTA per (kv, k_node))
extern "C" __global__ void tree_verify_unfactored_@TAG@(
        const unsigned short* q, const unsigned short* pk, const unsigned short* pv,
        const unsigned short* tk, const unsigned short* tv, const Mask* mask,
        float* out, int L, int K) {
    __shared__ float sk[16 * 128], sv[16 * 128];
    int kv = blockIdx.x, m = blockIdx.y;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    Index h = Index(kv) * 4 + warp;
    float qv[4], acc[4] = {};
    Index qb = (Index(m) * 32 + h) * 128 + lane;
    #pragma unroll
    for (int c = 0; c < 4; ++c) qv[c] = read_scalar_t<DT>(q[qb + c * 32]);
    float peak = -3.402823466e38f, mass = 0.f;
    for (int start = 0; start < L; start += 16) {
        int n = min(16, L - start);
        for (int i = threadIdx.x * 2; i < n * 128; i += blockDim.x * 2) {
            Index off = ((Index(start + i / 128)) * 8 + kv) * 128 + (i % 128);
            unsigned a = *(const unsigned*)(pk + off);
            unsigned b = *(const unsigned*)(pv + off);
            *(float2*)(sk + i) = make_float2(read_scalar_t<DT>(a), read_scalar_t<DT>(a >> 16));
            *(float2*)(sv + i) = make_float2(read_scalar_t<DT>(b), read_scalar_t<DT>(b >> 16));
        }
        __syncthreads();
        for (int i = 0; i < n; ++i) {
            float dot = 0.f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) dot = fmaf(qv[c], sk[i * 128 + lane + c * 32], dot);
            #pragma unroll
            for (int d = 16; d; d >>= 1) dot += __shfl_xor_sync(~0u, dot, d);
            float sc = dot * rsqrtf(128.f);
            float nxt = fmaxf(peak, sc);
            float a = mass > 0.f ? __expf(peak - nxt) : 0.f;
            float w = __expf(sc - nxt);
            mass = fmaf(mass, a, w);
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[c] = fmaf(w, sv[i * 128 + lane + c * 32], a * acc[c]);
            peak = nxt;
        }
        __syncthreads();
    }
    Mask bits = mask[m];
    for (int j = 0; j < K; ++j) {
        if (j >= 64 || j > m || !((bits >> j) & 1ull)) continue;
        Index off = (Index(j) * 8 + kv) * 128 + lane;
        float dot = 0.f;
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            dot = fmaf(qv[c], read_scalar_t<DT>(tk[off + c * 32]), dot);
        #pragma unroll
        for (int d = 16; d; d >>= 1) dot += __shfl_xor_sync(~0u, dot, d);
        float sc = dot * rsqrtf(128.f);
        float nxt = fmaxf(peak, sc);
        float a = mass > 0.f ? __expf(peak - nxt) : 0.f;
        float w = __expf(sc - nxt);
        mass = fmaf(mass, a, w);
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            acc[c] = fmaf(w, read_scalar_t<DT>(tv[off + c * 32]), a * acc[c]);
        peak = nxt;
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) out[qb + c * 32] = acc[c] / mass;
}
"""


_CHECKS = r"""
extern "C" __global__ void index_only(Index* out, int b, int S, int t) {
    out[0]=((Index(b)*S+t)*8+7)*128+127;
    out[1]=(((Index(2)*8+7)*64+63)*Index(b)*32*4+t)*132+131;
}
extern "C" __global__ void fp16_boundary(const float* x, unsigned* y) {
    int i=threadIdx.x;
    float v=x[i];
    y[i]=range_guard_f16(v) ? pair16_f16(v,unpack_f16(pair16_f16(v,0.f))) : ~0u;
}
"""


def baseline_source(dtype):
    return (v3.CASCADE_V3_MMA + f"\nconstexpr DtypeTag DT={dtype.upper()};\n"
            + _PASS5.replace("@TAG@", "bf16" if dtype == "bf16" else "f16") + _CHECKS)


def encode(x, dtype):
    if dtype == "bf16":
        return encode_bf16(x)
    a = np.asarray(x)
    if np.any(np.isfinite(a) & (np.abs(a) > 65504.)):
        raise ValueError("FP16 ingress overflow")
    return a.astype(np.float16).view(np.uint16)


def decode(a, dtype):
    return decode_bf16(a) if dtype == "bf16" else a.view(np.float16).astype(np.float32)


def inputs(rng, dtype, b, m, p, s):
    shapes = [(b, m, H_Q, D)] + [(p, H_KV, D)]*2 + [(b, s, H_KV, D)]*2
    return tuple(encode(rng.standard_normal(shape, dtype=np.float32)*0.5, dtype) for shape in shapes)


def reference(data, dtype, **controls):
    return v3.cascade_v3_reference(*(decode(x, dtype) for x in data), **controls)[0]


def topology(k):
    parents = {
        4: [-1, 0, 0, 0],
        8: [-1, 0, 0, 0, 1, 1, 2, 3],
        16: [-1, 0, 0, 0, 0] + [1]*3 + [2]*3 + [3]*3 + [4]*2,
        32: [-1, 0, 0, 0] + [1]*3 + [2]*3 + [3]*3 + list(range(4, 13))*2 + [4],
    }[k]
    return np.array(tree_mask(parents), np.uint64).reshape(1, k)


class Probe:
    """Keep compiled modules alive across races, but free each case's allocations."""

    def __init__(self, stack, gpu, receipt):
        self.stack, self.gpu, self.receipt = stack, gpu, receipt
        self.cache = {}
        self.resources = {}
        self.rng = np.random.default_rng(SEED)
        self.arch = targets(gpu.cc)[0]
        if self.arch == "compute_89":
            self.arch = "sm_89"

    def module(self, src, specs, label):
        key = sha256(src.encode()).hexdigest()
        if key not in self.cache:
            target, image, log = compile_nvrtc(src, label, self.gpu.cc)
            functions, attrs = self.gpu.load_module(self.stack, image, specs)
            for name, kernel in functions.items():
                self.resources[id(kernel)] = attrs[name]
            self.receipt["compilation"][key] = dict(label=label, target=target, kernels=attrs, log=log)
            self.cache[key] = functions
        return self.cache[key]

    def baseline(self, dtype):
        tag = "bf16" if dtype == "bf16" else "f16"
        specs = {"attention_decode_grouped": (128, 0), "merge_fast": (16, 0),
                 f"tree_verify_unfactored_{tag}": (128, 0), "index_only": (1, 0),
                 "fp16_boundary": (7, 0)}
        return self.module(baseline_source(dtype), specs, "pass5_"+tag)

    def cascade(self, dtype, exact=True, splits=4, tile=16, stages=3, p2_variant="tc_keystripe",
                window=None, output_dtype="fp32", heads=H_Q):
        asynchronous = v3._p2_async(p2_variant, True)
        src = v3.emit_cascade_v3_source(
            self.arch, n_heads=heads, kv_heads=H_KV, head_dim=D, prefix_kv_splits=splits,
            input_dtype=dtype, output_dtype=output_dtype, exact_pv=exact, sanitize_poison=exact,
            p1_kv_tile=tile, p1_stages=stages, p2_async=asynchronous, window=window)
        sizes = v3._smem(D, tile, stages, asynchronous, 4)
        specs = {n: (128, size if size > 49152 else 0)
                 for n, size in zip(v3._names(dtype), sizes)}
        label = f"{dtype}_{exact}_h{heads}_sk{splits}_t{tile}_s{stages}_a{asynchronous}_w{window}_{output_dtype}"
        return tuple(self.module(src, specs, label).values())

    def races(self, baseline, candidate):
        pairs = [self.gpu.abba(baseline, candidate)[:2] for _ in range(RACES)]
        a, b = map(statistics.median, zip(*pairs))
        return a, b, [x/y for x, y in pairs]

    @staticmethod
    def error(actual, expected, limit):
        finite = np.isfinite(actual)
        n = int(actual.size - finite.sum())
        err = float(np.max(np.abs(actual-expected))) if not n else None
        return dict(max_abs_err_all_rows=err, nonfinite_count=n, passed=not n and err <= limit)


class Case:
    def __init__(self, probe, pool, data, dtype, *, tree_mask=None, prefix_len=None,
                 suffix_len=None, active_m=None, positions=None, canon_lo=0, max_splits=8):
        self.probe, self.pool, self.dtype = probe, pool, dtype
        self.shape = data[0].shape
        b, m = self.shape[:2]
        p, s = len(data[1]), data[3].shape[1]
        self.b, self.m, self.p, self.s = b, m, p, s

        def control(x, default):
            return pool.put(np.asarray(x if x is not None else [default]*b, np.int32))

        self.tensors = tuple(pool.put(a) for a in data)
        self.mask = pool.put(np.asarray(tree_mask, np.uint64)) if tree_mask is not None else None
        self.partial = pool.alloc(H_Q*b*m*max_splits*(D+4)*4)
        self.output = pool.put(np.full(self.shape, np.nan, np.float32))
        self.args = (*self.tensors, control(prefix_len, p), control(suffix_len, s),
                     control(active_m, m), self.mask,
                     pool.put(np.asarray(positions, np.int32)) if positions is not None else None,
                     self.partial, self.output, b, m, p, s, canon_lo)

    def kernels(self, *, single=False, splits=4, p2_variant="tc_keystripe", **config):
        heads = self.shape[2]
        groups = heads//H_KV
        p1, small, tc, direct, stripe = self.probe.cascade(
            self.dtype, splits=splits, heads=heads, p2_variant=p2_variant, **config)
        launch = self.probe.gpu.launch
        suffix_grid = (H_KV, self.b, 1)
        if single:
            return (launch(direct, suffix_grid, 128, *self.args),)
        grid = (H_KV, splits, (self.b*self.m*groups+63)//64)
        suffix = stripe if p2_variant in ("auto", "tc_keystripe") else small
        if self.m*groups > 4:
            suffix = tc
        self.prefix_spill_free = self.probe.resources[id(p1)]["local_size_bytes"] == 0
        self.spill_free = self.prefix_spill_free and self.probe.resources[id(suffix)]["local_size_bytes"] == 0
        return launch(p1, grid, 128, *self.args), launch(suffix, suffix_grid, 128, *self.args)

    def get(self, dtype="fp32"):
        if dtype == "fp32":
            return self.pool.get(self.output, self.shape, np.float32)
        return decode(self.pool.get(self.output, self.shape, np.uint16), dtype)

    def checked_run(self, fn):
        # A skipped write must not inherit a correct answer from a preceding race.
        poison = np.full(self.shape, np.nan, np.float32)
        _check("reset output", self.probe.gpu.cuMemcpyHtoD(
            self.output, poison.ctypes.data, poison.nbytes))
        fn()
        return self.get()

    def pass5(self, data):
        gpu, pool = self.probe.gpu, self.pool
        baseline = self.probe.baseline(self.dtype)
        b, length = self.b, self.p+self.s

        def disjoint(prefix, suffix):
            a = np.empty((b, H_KV, length, D), np.uint16)
            a[:, :, :self.p] = prefix.transpose(1, 0, 2)
            a[:, :, self.p:] = suffix.transpose(0, 2, 1, 3)
            return pool.put(a)

        key, val = (disjoint(data[i], data[i+2]) for i in (1, 2))
        slots = pool.put(np.tile(np.array([0, length-1], np.int32), (b, 1)))
        out = pool.alloc(b*H_Q*D*2)
        parts = pool.alloc(b*H_Q*4*(D+4)*4)

        def grouped(n):
            first = gpu.launch(baseline["attention_decode_grouped"], b*H_KV*n, 128,
                               self.tensors[0], key, val, slots, out, parts, H_Q, H_KV, length, n)
            if n == 1:
                return first
            return seq(first, gpu.launch(baseline["merge_fast"], b*H_Q, 16, parts, slots, out, H_Q, n))

        one, four = grouped(1), grouped(4)
        a, b_ms, *_ = gpu.abba(one, four)
        return (one, 1, out) if a <= b_ms else (four, 4, out)


def error_limit(dtype, exact):
    return 1e-5 if exact else {"bf16": 2.5e-4, "fp16": 2.5e-5}[dtype]


def _decode_check(actual, expected, pass5, dtype, exact):
    check = Probe.error(actual, expected, error_limit(dtype, exact))
    check["max_abs_err_vs_pass5"] = float(np.max(np.abs(actual-pass5)))
    return check


def _best(records, metric):
    valid = [r for r in records if r["passed"] and r["spill_free"]]
    if not valid:
        raise RuntimeError("no accurate spill-free candidate in tuning sweep")
    return min(valid, key=lambda r: r[metric])["config"]


def tune(probe):
    """Sweep prefix geometry first, then race suffixes with identical partials."""
    records = probe.receipt["tuning"]
    choices = {}
    for dtype in ("bf16", "fp16"):
        data = inputs(probe.rng, dtype, 64, 1, 4096, 128)
        expected = reference(data, dtype)
        with Pool(probe.gpu) as pool:
            case = Case(probe, pool, data, dtype)
            baseline, _, out = case.pass5(data)
            baseline()
            pd = decode(pool.get(out, expected.shape, np.uint16), dtype)
            for exact in (True, False):
                def measure(config, phase, anchor):
                    first, second = case.kernels(exact=exact, **config)
                    total = seq(first, second)
                    actual = case.checked_run(total)
                    check = _decode_check(actual, expected, pd, dtype, exact)
                    p1_ms, p2_ms, *_ = probe.gpu.abba(first, second)
                    if phase == "suffix":
                        # Use an ABBA comparison against the same key-striped
                        # kernel for each candidate. None of them writes partials.
                        _, p2_ms, _ = probe.races(anchor, second)
                    _, total_ms, *_ = probe.gpu.abba(baseline, total)
                    record = dict(dtype=dtype, exact=exact, phase=phase, config=config,
                                  p2_variant=config["p2_variant"], spill_free=case.spill_free,
                                  prefix_spill_free=case.prefix_spill_free,
                                  p1_ms=p1_ms, p2_ms=p2_ms, total_ms=total_ms, **check)
                    records.append(record)
                    return record

                prefix = []
                for tile in (16, 32):
                    for stages in (2, 3):
                        for splits in (2, 4, 8):
                            cfg = dict(tile=tile, stages=stages, splits=splits, p2_variant="tc_keystripe")
                            prefix.append(measure(cfg, "prefix", baseline))
                # A spill in the initial TC suffix must not disqualify every
                # prefix geometry before the two SIMT candidates are tested.
                admitted = [r for r in prefix if r["prefix_spill_free"]]
                if not admitted:
                    raise RuntimeError("no spill-free prefix geometry")
                if any(r["passed"] and r["spill_free"] for r in admitted):
                    geometry = _best(admitted, "total_ms")
                else:
                    geometry = min(admitted, key=lambda r: r["p1_ms"])["config"]
                first, anchor = case.kernels(exact=exact, **geometry)
                first()
                suffix = [measure(dict(geometry, p2_variant=v), "suffix", anchor)
                          for v in v3.P2_VARIANTS]
                choices[dtype, exact] = _best(suffix, "p2_ms")
    return choices


def decode_sweep(probe, choices):
    records = probe.receipt["decode"]
    times = {}
    cases = [(b, p) for b in (4, 16, 64) for p in (1024, 4096)]
    for dtype in ("bf16", "fp16"):
        extra = [(64, 256), (1, 1024), (1, 4096)] if dtype == "bf16" else []
        for b, p in cases+extra:
            data = inputs(probe.rng, dtype, b, 1, p, 128)
            expected = reference(data, dtype)
            with Pool(probe.gpu) as pool:
                case = Case(probe, pool, data, dtype)
                baseline, best, out = case.pass5(data)
                for exact in (True, False):
                    config = choices[dtype, exact]
                    p1, p2 = case.kernels(exact=exact, **config)
                    total = seq(p1, p2)
                    ref_ms, ms, ratios = probe.races(baseline, total)
                    pd = decode(pool.get(out, expected.shape, np.uint16), dtype)
                    first, second, *_ = probe.gpu.abba(p1, p2)
                    check = _decode_check(case.checked_run(total), expected, pd, dtype, exact)
                    record = dict(dtype=dtype, exact=exact, B=b, P=p, U=128, p1_ms=first,
                                  p2_variant=config["p2_variant"], config=config,
                                  p2_ms=second, total_ms=ms, pass5_ms=ref_ms, pass5_best_sp=best,
                                  pass5_error=probe.error(pd, expected, 0.00390625),
                                  speedup_vs_pass5_x=ref_ms/ms, race_speedups=ratios, **check)
                    if dtype == "fp16":
                        record["fp16_vs_bf16_speed_ratio"] = times[b, p, exact]/ms
                    else:
                        times[b, p, exact] = ms
                    records.append(record)


def tree_sweep(probe):
    for dtype in ("bf16", "fp16"):
        for k in (4, 8, 16, 32):
            data = inputs(probe.rng, dtype, 1, k, 1024, k)
            masks = topology(k)
            expected = reference(data, dtype, tree_mask=masks)
            with Pool(probe.gpu) as pool:
                case = Case(probe, pool, data, dtype, tree_mask=masks)
                tag = "bf16" if dtype == "bf16" else "f16"
                fn = probe.baseline(dtype)["tree_verify_unfactored_"+tag]
                unfactored = probe.gpu.launch(fn, (H_KV, k), 128, *case.tensors, case.mask,
                                              case.output, 1024, k)
                unfactored()
                baseline = case.get()
                base_error = probe.error(baseline, expected, 1e-5)
                variants = [("tc_1cta", True, 4), ("tc_sk4", False, 4)]
                if k == 32:
                    variants.append(("tc_sk8", False, 8))
                for exact in (True, False):
                    for name, single, splits in variants:
                        fns = case.kernels(single=single, splits=splits, exact=exact)
                        total = fns[0] if single else seq(*fns)
                        base_ms, ms, ratios = probe.races(unfactored, total)
                        actual = case.checked_run(total)
                        check = probe.error(actual, expected, error_limit(dtype, exact))
                        probe.receipt["tree"].append(dict(
                            dtype=dtype, K=k, L=1024, exact=exact, variant=name,
                            max_abs_err_vs_unfactored=float(np.max(np.abs(actual-baseline))),
                            unfactored_ms=base_ms, unfactored_error=base_error, total_ms=ms,
                            speedup_vs_unfactored_x=base_ms/ms, race_speedups=ratios, **check))


def adversarial(probe):
    gpu = probe.gpu
    checks = probe.receipt["checks"]

    def run(data, dtype, *, single=False, window=None, p2_variant="tc_keystripe", partial=None,
            output_dtype="fp32", **controls):
        with Pool(gpu) as pool:
            case = Case(probe, pool, data, dtype, **controls)
            kernels = case.kernels(single=single, window=window, p2_variant=p2_variant,
                                   output_dtype=output_dtype)
            if partial is not None:
                _check("partial upload", gpu.cuMemcpyHtoD(case.partial, partial.ctypes.data, partial.nbytes))
                kernels[-1]()
            else:
                for kernel in kernels:
                    kernel()
            return case.get(output_dtype)

    for dtype in ("bf16", "fp16"):
        for k in (8, 16, 32):
            masks = topology(k)
            data = inputs(probe.rng, dtype, 1, k, 17, k)
            # A positive query guarantees that the +1000 key dominates every
            # visible row. Descendants must also report a visible nonfinite.
            data[0].fill(encode([0.5], dtype)[0])
            clean = run(data, dtype, tree_mask=masks)
            hidden = masks & np.uint64(1 << 2) == 0
            leaks = []
            visible_bad = True
            for poison in (1000., np.nan, np.inf):
                perturbed = tuple(x.copy() for x in data)
                for x in perturbed[-2:]:
                    x[0, 2].fill(encode([poison], dtype)[0])
                got = run(perturbed, dtype, tree_mask=masks)
                leaks.append(float(np.max(np.abs(clean[hidden]-got[hidden]))))
                if poison == 1000.:
                    positive = float(np.max(np.abs(clean[~hidden]-got[~hidden])))
                else:
                    visible_bad &= bool(np.isnan(got[~hidden]).all())
            checks.append(dict(name="sibling", dtype=dtype, K=k, sibling_leak_max_abs=max(leaks),
                               positive_control=positive, visible_poison=visible_bad,
                               passed=all(v == 0 for v in leaks) and positive >= 100 and visible_bad))
        high = masks.copy()
        high[0, -1] = np.uint64(1 << 40)
        data[-1][0, 8].fill(encode([1000.], dtype)[0])
        no_high = high.copy()
        no_high[0, -1] = 0
        diff = run(data, dtype, tree_mask=high)-run(data, dtype, tree_mask=no_high)
        checks.append(dict(name="high_bit_40", dtype=dtype, passed=bool(np.all(diff == 0))))

        for m in (1, 8):
            data = inputs(probe.rng, dtype, 1, m, 16, 0)
            partial = np.full((H_KV, 4, m*G, D+4), np.nan, np.float32)
            partial[..., :4] = [-np.inf, 1., 1., 0.]
            got = run(data, dtype, partial=partial)
            checks.append(dict(name="poisoned_partial", dtype=dtype, M=m,
                               p2_variant="tc_keystripe" if m == 1 else "tc_unstriped",
                               nonfinite_count=int((~np.isfinite(got)).sum()),
                               passed=bool((got == 0.).all())))
            data = inputs(probe.rng, dtype, 4, m, 43, m+2)
            positions = np.tile(np.arange(m, dtype=np.int32)-2**30, (4, 1))
            if m > 1:
                positions[:, -1] = 2**31-1
                positions[:, 0] = -(2**31)
            active = [0, 1, m-1, m]
            ctrl = dict(prefix_len=[0, 11, 35, 43], active_m=active, canon_lo=3,
                        suffix_len=[n+2 for n in active], positions=positions, window=7,
                        tree_mask=np.tile(np.array([(1 << (i+1))-1 for i in range(m)], np.uint64), (4, 1)))
            expected = reference(data, dtype, **ctrl)
            for single in (True, False):
                got = run(data, dtype, single=single, **ctrl)
                checks.append(dict(name="ragged_window", dtype=dtype, M=m, single=single,
                                   p2_variant=None if single else ("tc_keystripe" if m == 1 else "tc_unstriped"),
                                   **probe.error(got, expected, 1e-5)))
        # Four nodes fit the small kernel with one query head per KV head.
        tiny = inputs(probe.rng, dtype, 1, 4, 17, 4)
        tiny = (tiny[0][:, :, :H_KV].copy(), *tiny[1:])
        masks = topology(4)
        poisoned = tuple(a.copy() for a in tiny)
        poisoned[3][0, 2].fill(encode([np.nan], dtype)[0])
        poisoned[4][0, 2].fill(encode([np.inf], dtype)[0])
        hidden = [0, 1, 3]
        for variant in v3.P2_VARIANTS:
            clean = run(tiny, dtype, tree_mask=masks, p2_variant=variant)
            got = run(poisoned, dtype, tree_mask=masks, p2_variant=variant)
            leak = float(np.max(np.abs(got[:, hidden]-clean[:, hidden])))
            checks.append(dict(name="small_sibling", dtype=dtype, p2_variant=variant,
                               sibling_leak_max_abs=leak,
                               passed=leak == 0. and bool(np.isnan(got[:, 2]).all())))
        data = inputs(probe.rng, dtype, 2, 1, 35, 131)
        expected = reference(data, dtype)
        for variant in v3.P2_VARIANTS:
            got = run(data, dtype, p2_variant=variant)
            checks.append(dict(name="small_tail", dtype=dtype, p2_variant=variant,
                               **probe.error(got, expected, 1e-5)))
        rounded = run(data, dtype, output_dtype=dtype)
        checks.append(dict(name="output_conversion", dtype=dtype,
                           **probe.error(rounded, decode(encode(expected, dtype), dtype),
                                         0.00390625 if dtype == "bf16" else 0.00048828125)))

    with Pool(gpu) as pool:
        functions = probe.baseline("fp16")
        x = np.array([65504., -65504., 2.**-14, 2.**-24, -0., 65536., np.inf], np.float32)
        y = pool.alloc(x.size*4)
        gpu.launch(functions["fp16_boundary"], 1, x.size, pool.put(x), y)()
        bits = pool.get(y, x.shape, np.uint32)
        expected = x[:5].astype(np.float16).view(np.uint16).astype(np.uint32)*0x10001
        checks.append(dict(name="fp16_boundary", bits=bits.tolist(),
                           passed=bool(np.array_equal(bits[:5], expected) and (bits[5:] == 0xffffffff).all())))
        # A single visible key makes PV an identity, including the low
        # exponent values that a Tensor Core could flush during the MMA.
        data = inputs(probe.rng, "fp16", 1, 1, 1, 0)
        data[2][...] = encode(np.resize(x[:5], D), "fp16")
        got = run(data, "fp16")
        checks.append(dict(name="fp16_boundary_mma",
                           **probe.error(got, np.broadcast_to(np.resize(x[:5], D), got.shape), 0.)))
        data = inputs(probe.rng, "fp16", 1, 1, 0, 1)
        data[4][...] = encode(np.resize(x[:5], D), "fp16")
        got = run(data, "fp16")
        checks.append(dict(name="fp16_boundary_mma_suffix", p2_variant="tc_keystripe",
                           **probe.error(got, np.broadcast_to(np.resize(x[:5], D), got.shape), 0.)))
        out = pool.alloc(16)
        for batch in (1024, 2048, 4096):
            s, t = 2048, 7
            gpu.launch(functions["index_only"], 1, 1, out, batch, s, t)()
            offsets = pool.get(out, (2,), np.uint64).tolist()
            expected = [((batch*s+t)*8+7)*128+127, (((2*8+7)*64+63)*batch*32*4+t)*132+131]
            checks.append(dict(name="index_only", offsets=offsets, passed=offsets == expected))


def _json_safe(x):
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if isinstance(x, list):
        return [_json_safe(v) for v in x]
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    return x


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("bench", "tuning", "full"), default="full")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    result = dict(mode=args.mode, seed=SEED, warmups=WARMUPS, repeats=REPEATS, races=RACES,
                  geometry=dict(H_q=H_Q, H_kv=H_KV, D=D, G=G), compilation={},
                  decode=[], tree=[], tuning=[], checks=[], passed=False)
    try:
        with ExitStack() as stack:
            gpu = CudaDriver(stack)
            result["device"] = dict(name=gpu.name, cc=gpu.cc, sm_count=gpu.sms,
                                    optin_smem_limit=gpu.smem_limit)
            probe = Probe(stack, gpu, result)
            adversarial(probe)
            choices = tune(probe) if args.mode != "bench" else {
                (dtype, exact): dict(splits=4, tile=16, stages=3, p2_variant="tc_keystripe")
                for dtype in ("bf16", "fp16") for exact in (True, False)}
            result["selection"] = dict(choices["bf16", True], by_mode={
                f"{dtype}_{'exact' if exact else 'fast'}": cfg
                for (dtype, exact), cfg in choices.items()})
            if args.mode != "tuning":
                decode_sweep(probe, choices)
                tree_sweep(probe)
            attrs = [a for mod in result["compilation"].values() for a in mod["kernels"].values()]
            result["checks"].append(dict(name="resources", passed=all(
                a["local_size_bytes"] == 0 and a["max_active_blocks_per_sm"] > 0 for a in attrs)))
            result["checks"].append(dict(name="frameworks",
                                         passed="torch" not in sys.modules and "mlx" not in sys.modules))
            result["passed"] = all(r["passed"] and r.get("pass5_error", {}).get("passed", True)
                                   and r.get("unfactored_error", {}).get("passed", True)
                                   for section in ("decode", "tree", "tuning", "checks")
                                   for r in result[section])
    except Exception as exc:
        result["error"] = repr(exc)
        raise
    finally:
        args.out.write_text(json.dumps(_json_safe(result), indent=2, allow_nan=False)+"\n")
    if not result["passed"]:
        raise SystemExit(f"Cascade validation failed, see {args.out}")


if __name__ == "__main__":
    main()
