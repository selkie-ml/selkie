"""Self-contained Metal 4 numerical checks, sharing one user library per device."""
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from threading import RLock
from time import perf_counter

import numpy as np

from selkie.lower.algebraic_exposure import bf16_round_np
from selkie.lower.execution_plan import RoundControlBlock
from selkie.numcheck.bank import subnormal_fp32_values
from selkie.numcheck.invariants import check_causality, execution_counts
from selkie.numcheck.oracle import compare_tensors, condition_bound, kl_metrics, separate_codec_error
from selkie.numcheck.types import AtomicPolicy, CaseSpec, CheckRecord
from selkie.numpy_ref import quantize_int8
from .shortlist_w8a8 import (ShortlistW8A8Descriptor, emit_shortlist_w8a8_msl,
                             pack_shortlist_ids, reference_shortlist_w8a8)


_SHORT = ShortlistW8A8Descriptor(7, 64, 4, 16)
_STATIC = np.array([2, 6, 2], np.int32)
_FIFO = np.array([0, 7, 10, 0], np.int32)
_GEMMS = ("nc_gemm_fp32", "nc_q4_g64_gemm", "nc_w8a8_gemm")
_NAX = ("nc_nax_bf16_gemm", "nc_nax_w8a8_gemm", "nc_nax_causal_attn")
# Number of input slots, threads per group, group grid.
_LAYOUT = {
    "nc_gemm_fp32": (2, 32, (32, 17, 1)),
    "nc_q4_g64_gemm": (4, 64, (9, 1, 1)),
    "nc_w8a8_gemm": (2, 64, (9, 1, 1)),
    "nc_norm_swiglu_rope": (2, 32, (5, 1, 1)),
    "nc_causal_attn": (3, 128, (1, 1, 1)),
    "nc_shortlist_w8a8": (7, 64, (1, 4, 1)),
    "nc_replay": (1, 64, (1, 1, 1)),
    _NAX[0]: (2, 256, (1, 1, 1)),
    _NAX[1]: (2, 256, (1, 1, 1)),
    _NAX[2]: (3, 256, (1, 1, 1)),
}
_MSL = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void nc_gemm_fp32(device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]], device float *y [[buffer(2)]],
    constant uint *ctrl [[buffer(30)]], uint2 p [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    bool aligned = ctrl[2] != 0;
    if (p.x >= (aligned ? 32u : 19u) || p.y >= (aligned ? 16u : 17u)) return;
    float sum = 0;
    for (uint k = lane; k < (aligned ? 64u : 67u); k += 32)
        sum += x[p.y*128+k] * w[p.x*128+k];
    sum = simd_sum(sum);
    if (lane == 0) y[p.y*32+p.x] = sum;
}

kernel void nc_q4_g64_gemm(device const float *x [[buffer(0)]],
    device const uint *w [[buffer(1)]], device const float *scale [[buffer(2)]],
    device const float *bias [[buffer(3)]], device float *y [[buffer(4)]],
    constant uint *ctrl [[buffer(30)]], uint i [[thread_position_in_grid]]) {
    uint row = i/32, col = i%32;
    bool aligned = ctrl[2] != 0;
    if (col >= (aligned ? 32u : 19u) || row >= (aligned ? 16u : 17u)) return;
    float sum = 0;
    for (uint k = 0; k < (aligned ? 64u : 67u); ++k) {
        uint g = col*2+k/64;
        uint code = (w[col*16+k/8] >> ((k%8)*4)) & 15u;
        sum += x[row*128+k] * (float(code)*scale[g]+bias[g]);
    }
    y[i] = sum;
}

kernel void nc_w8a8_gemm(device const char *x [[buffer(0)]],
    device const char *w [[buffer(1)]], device int *y [[buffer(2)]],
    constant uint *ctrl [[buffer(30)]], uint i [[thread_position_in_grid]]) {
    uint row = i/32, col = i%32;
    bool aligned = ctrl[2] != 0;
    if (col >= (aligned ? 32u : 19u) || row >= (aligned ? 16u : 17u)) return;
    int sum = 0;
    for (uint k = 0; k < (aligned ? 64u : 67u); ++k)
        sum += int(x[row*128+k]) * int(w[col*128+k]);
    y[i] = sum;
}

kernel void nc_norm_swiglu_rope(device const float *x [[buffer(0)]],
    device const float *up [[buffer(1)]], device float *y [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    uint j = i%32;
    float a = x[i];
    y[i] = a * rsqrt(simd_sum(a*a)/32.0f+1.e-6f);
    y[160+i] = a * up[i] / (1.0f + exp(-a));
    float phase = float((2*(i/32)+1)*(j%8+1))/64.0f;
    if (j < 16) y[320+i] = a*cos(phase) + (j < 8 ? -x[i+8] : x[i-8])*sin(phase);
    else y[320+i] = a;
}

kernel void nc_replay(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
    constant uint *ctrl [[buffer(30)]], uint i [[thread_position_in_grid]]) {
    y[i] = x[i] * 2.0f + float(ctrl[2]);
}

inline void attend(threadgroup const float *scores, device const float *v,
                   device float *y, uint i) {
    uint row = i/8;
    if (row >= 13) return;
    for (uint pass = 0; pass < 2; ++pass) {
        uint lo = pass && row >= 4 ? row-3 : 0;
        float peak = scores[row*64+row];
        for (uint t = lo; t < row; ++t) peak = max(peak, scores[row*64+t]);
        float mass = 0, sum = 0;
        for (uint t = lo; t <= row; ++t) {
            float p = exp((scores[row*64+t]-peak)*0.125f);
            sum += p*v[t*8+i%8];
            mass += p;
        }
        y[pass*104+i] = sum/mass;
    }
}

kernel void nc_causal_attn(device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]], device const float *v [[buffer(2)]],
    device float *y [[buffer(3)]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup float scores[1024];
    for (uint j = i; j < 13*13; j += 128) {
        uint r = j/13, c = j%13;
        float dotval = 0;
        for (uint t = 0; t < 64; ++t) dotval += q[r*64+t]*k[t*64+c];
        scores[r*64+c] = dotval;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    attend(scores,v,y,i);
}
"""


def _cooperative(name, dtype, accumulator, attention=False):
    extra = ("device const float *v [[buffer(2)]], " if attention else "")
    scratch = "threadgroup float scores[1024];" if attention else ""
    dest = "scores" if attention else "out"
    finish = ("threadgroup_barrier(mem_flags::mem_threadgroup);\n    attend(scores,v,out,i);"
              if attention else "")
    index = ", uint i [[thread_index_in_threadgroup]]" if attention else ""
    return f"""
kernel void {name}(device {dtype} *x [[buffer(0)]], device {dtype} *w [[buffer(1)]],
    {extra}device {accumulator} *out [[buffer({3 if attention else 2})]]{index}) {{
    {scratch}
    constexpr auto desc = matmul2d_descriptor(16,64,dynamic_length_v<int>,false,false,false);
    mpp::tensor_ops::matmul2d<desc,execution_simdgroups<8>> op;
    auto left = tensor(x,dextents<int,2>{{64,16}},array<int,2>{{1,64}});
    auto right = tensor(w,dextents<int,2>{{64,64}},array<int,2>{{1,64}});
    auto acc = op.get_destination_cooperative_tensor<decltype(left),decltype(right),{accumulator}>();
    op.run(left,right,acc);
    for (int j=0; j<acc.get_capacity(); ++j) if (acc.is_valid_element(j)) {{
        auto idx = acc.get_multidimensional_index(j);
        {dest}[idx[1]*64+idx[0]] = acc[j];
    }}
    {finish}
}}
"""


def build_single_tu_msl():
    head = emit_shortlist_w8a8_msl(_SHORT).replace("void shortlist_w8a8", "void nc_shortlist_w8a8")
    return (_MSL + _cooperative(_NAX[0], "bfloat", "float")
            + _cooperative(_NAX[1], "int8_t", "int32_t")
            + _cooperative(_NAX[2], "bfloat", "float", True) + head)


def _specs(source, mode):
    kernels, buckets = {}, {}
    slots = [dict(slot_id=i, nbytes=256 if i == 9 else 16384, storage=1) for i in range(10)]
    for name, (n, width, grid) in _LAYOUT.items():
        kernels[name] = dict(name=name, source=source, threads=(width, 1, 1))
        bindings = [dict(arg_index=i, slot_id=i, access="read") for i in range(n)]
        bindings.append(dict(arg_index=n, slot_id=8, access="write"))
        launch = dict(kind="launch", kernel_id=name, op_id=name, bindings=bindings, grid=grid,
                      grid_policy="fixed", uses_rcb=name in _GEMMS or name == "nc_replay")
        segment = dict(start_epoch=0, end_epoch=1, kind="icb" if mode == "hybrid_icb4" else "direct")
        buckets[name, 1] = dict(slots=slots, wipe_slots=tuple(range(10)), rcb_slot=9, out_slot=8,
                                epochs=[dict(ops=[launch])], segments=[segment])
    return kernels, buckets


def single_tu_cache_key(source, mode, device_info, os_version=None, msl_version="4.1"):
    identity = [source, mode, platform.mac_ver()[0] if os_version is None else os_version,
                device_info["name"], device_info["registry_id"], msl_version]
    return sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Bundle:
    program: object
    key: str
    compile_ms: float
    compile_count: int
    library_compile_count: int


class MetalBundleCache:
    """Only metadata persists. A program capsule belongs to its creating process."""
    _lock = RLock()
    _programs = {}

    def __init__(self, ext, cache_dir=None):
        self.ext = ext
        self.metadata_hit = False
        default = Path.home() / "Library" / "Caches" / "selkie" / "metal-bundles"
        self.path = Path(cache_dir or os.environ.get("SELKIE_METAL_BUNDLE_CACHE_DIR") or default)

    def _identity(self, mode):
        if mode not in ("direct_m4", "hybrid_icb4"):
            raise ValueError("invalid Metal mode")
        source = build_single_tu_msl()
        key = single_tu_cache_key(source, mode, self.ext.device_info())
        token = (os.getpid(), id(self.ext), self.path.absolute(), key)
        return source, key, token

    def has(self, mode):
        _, _, token = self._identity(mode)
        with self._lock:
            return token in self._programs

    def get(self, *, mode="direct_m4", cold=False):
        source, key, token = self._identity(mode)
        with self._lock:
            if not cold and token in self._programs:
                return Bundle(self._programs[token][1], key, 0., 0, 0)
            self.path.mkdir(parents=True, mode=0o700, exist_ok=True)
            if self.path.is_symlink() or self.path.stat().st_uid != os.getuid():
                raise PermissionError("untrusted Metal cache")
            self.path.chmod(0o700)
            kernels, buckets = _specs(source, mode)
            metadata = self.path / (key + ".json")
            self.metadata_hit = False
            if not cold and metadata.is_file() and not metadata.is_symlink():
                try:
                    previous = json.loads(metadata.read_text())
                    self.metadata_hit = (isinstance(previous, dict) and previous.get("key") == key
                                         and previous.get("kernels") == sorted(kernels))
                except (OSError, ValueError):
                    pass  # A damaged receipt can never substitute for a native compile.
            start = perf_counter()
            program = self.ext.compile_program(kernels, buckets, mode=mode)
            elapsed = (perf_counter() - start) * 1000
            meta = dict(key=key, mode=mode, msl_version="4.1", kernels=sorted(kernels),
                        compile_ms=elapsed, library_compile_count=1)
            with tempfile.NamedTemporaryFile("w", dir=self.path, delete=False) as f:
                json.dump(meta, f, sort_keys=True)
            os.replace(f.name, metadata)
            self._programs[token] = self.ext, program
            return Bundle(program, key, elapsed, 1, 1)


def _inputs(name, seed, shape, lanes):
    rng = np.random.default_rng(seed)

    def floats(rows, cols):
        return rng.integers(-16, 17, (rows, cols)).astype(np.float32) / 32

    def codes(rows, cols):
        return rng.integers(-127, 128, (rows, cols), dtype=np.int64)

    if name == "metal4_gemm":
        w4 = rng.integers(0, 16, (32, 128), dtype=np.uint32)
        words = np.bitwise_or.reduce(w4.reshape(32, 16, 8) << np.arange(0, 32, 4, dtype=np.uint32), -1)
        tail = np.arange(128) >= 67
        return dict(x=floats(17, 128), w=floats(32, 128), words=words,
                    scale=(floats(32, 2)+1)/32, bias=floats(32, 2),
                    ix=codes(17, 128), iw=codes(32, 128)), dict(x=tail, w=tail, ix=tail, iw=tail)
    if name.endswith("causal_attn"):
        return (dict(x=floats(16, 64), w=floats(64, 64), v=floats(64, 8)),
                dict(x=np.arange(16)[:, None] >= 13, w=np.arange(64) >= 13,
                     v=np.arange(64)[:, None] >= 13))
    if name.startswith("metal4_nax"):
        if "w8a8" in name:
            x, w = codes(16, 64), codes(64, 64)
        else:
            x, w = floats(16, 64)/3, floats(64, 64)
        return dict(x=x, w=w), dict(
            x=np.arange(16)[:, None] >= 13, w=np.arange(64) >= 61)
    if name.endswith("rope"):
        x = floats(6, 32)
        x[0, 16:] = subnormal_fp32_values()
        return dict(x=x, up=floats(6, 32)), dict(x=np.arange(6)[:, None] == 5)
    if name.endswith("shortlist_w8a8"):
        return (dict(x=floats(4, 64), w=codes(16, 64), scale=(floats(1, 16)[0]+1)/128),
                dict(w=np.arange(16)[:, None] == 0, scale=np.arange(16) == 0))
    return dict(x=floats(1, 80), control=np.array(0)), dict(x=np.arange(80) >= 64)


def _attention(x, w, v):
    scores = x[:13].astype(np.float64) @ w[:, :13] / 8
    dist = np.arange(13)[:, None] - np.arange(13)
    out = {}
    for key, width in (("causal", 13), ("window", 4)):
        z = np.where((dist >= 0) & (dist < width), scores, -np.inf)
        p = np.exp(z - z.max(-1, keepdims=True))
        out[key] = (p / p.sum(-1, keepdims=True)) @ v[:13]
    return out


def _shortlist(values):
    # Preserve sentinel bits as integers. The common runner rejects nonfinite floats.
    valid = pack_shortlist_ids(_SHORT, _STATIC, _FIFO) >= 0
    return dict(live=values[:, valid], sentinel=values[:, ~valid].view(np.uint32))


def _reference(name, d):
    x = d["x"]
    if name == "metal4_gemm":
        q4 = ((d["words"][..., None] >> np.arange(0, 32, 4)) & 15).reshape(32, 128)
        q4 = q4*d["scale"].repeat(64, -1) + d["bias"].repeat(64, -1)
        out = {}
        for tag, m, n, k in (("prime", 17, 19, 67), ("aligned", 16, 32, 64)):
            a = x[:m, :k].astype(np.float64)
            out[tag+"_fp32"] = a @ d["w"][:n, :k].T
            out[tag+"_q4"] = a @ q4[:n, :k].T
            out[tag+"_w8a8"] = d["ix"][:m, :k].astype(np.int32) @ d["iw"][:n, :k].astype(np.int32).T
        return out
    if name.endswith("causal_attn"):
        return _attention(x, d["w"], d["v"])
    if name.startswith("metal4_nax"):
        if "w8a8" in name:
            return dict(y=x[:13].astype(np.int32) @ d["w"][:, :61].astype(np.int32))
        return dict(y=bf16_round_np(x[:13]).astype(np.float64) @ bf16_round_np(d["w"][:, :61]))
    if name.endswith("rope"):
        x = x[:5].astype(np.float64)
        phase = np.arange(1, 10, 2)[:, None] * np.arange(1, 9) / 64
        c, s = np.cos(phase), np.sin(phase)
        a, b = x[:, :8], x[:, 8:16]
        return dict(rms=x / np.sqrt(np.mean(x*x, 1, keepdims=True)+1e-6),
                    swiglu=x*d["up"][:5] / (1+np.exp(-x)),
                    rope=np.concatenate((a*c-b*s, a*s+b*c, x[:, 16:]), 1))
    if name.endswith("shortlist_w8a8"):
        y, _ = reference_shortlist_w8a8(_SHORT, x, d["w"].astype(np.int8), d["scale"], _STATIC, _FIFO)
        return _shortlist(np.pad(y, ((0, 0), (0, _SHORT.padding)), constant_values=-np.inf))
    return dict(y=x[:, :64]*2 + int(d["control"]))


def _bf16(x):
    return (bf16_round_np(x).view(np.uint32) >> 16).astype(np.uint16)


class _Operator:
    def __init__(self, adapter, name, program):
        self.adapter, self.name, self.program = adapter, name, program
        self.ext = adapter.ext
        self.ep = None
        self._open()

    def _open(self):
        self.ep = self.ext.open_episode(self.program, {i: ("owned", "shared", None) for i in range(10)})

    def _launch(self, kernel, args, shape, dtype=np.float32, seed=0):
        for i, a in enumerate(args):
            self.ext.write_slot_range(self.ep, i, 0, a.tobytes())
        ctrl = RoundControlBlock(seed=seed).pack()
        if self.adapter.mode == "hybrid_icb4":
            self.ext.prepare_round(self.ep, 0, 1, plan_kind=kernel)
            self.ext.commit_prepared(self.ep, 0, ctrl, sync=True)
        else:
            self.ext.submit(self.ep, 1, ctrl, sync=True, plan_kind=kernel)
        raw = self.ext.read_output(self.ep)
        return np.frombuffer(raw, dtype, count=int(np.prod(shape))).reshape(shape).copy()

    def __call__(self, d):
        if self.ep is None:
            raise RuntimeError("closed Metal episode")
        name, x = self.name, d["x"]
        if name == "metal4_gemm":
            out = {}
            for aligned, (tag, m, n) in enumerate((("prime", 17, 19), ("aligned", 16, 32))):
                for kernel, key, args, dtype in (
                    (_GEMMS[0], "fp32", (x, d["w"]), np.float32),
                    (_GEMMS[1], "q4", (x, d["words"], d["scale"], d["bias"]), np.float32),
                    (_GEMMS[2], "w8a8", (d["ix"].astype(np.int8), d["iw"].astype(np.int8)), np.int32)
                ):
                    y = self._launch(kernel, args, (17, 32), dtype, aligned)
                    out[tag+"_"+key] = y[:m, :n]
            return out
        if name.endswith("causal_attn"):
            nax = name.startswith("metal4_nax")
            q, k = (_bf16(x), _bf16(d["w"])) if nax else (x, d["w"])
            y = self._launch(_NAX[2] if nax else "nc_causal_attn", (q, k, d["v"]), (2, 13, 8))
            return dict(causal=y[0], window=y[1])
        if name.startswith("metal4_nax"):
            if "w8a8" in name:
                y = self._launch(_NAX[1], (x.astype(np.int8), d["w"].astype(np.int8)), (16, 64), np.int32)
            else:
                y = self._launch(_NAX[0], (_bf16(x), _bf16(d["w"])), (16, 64))
            return dict(y=y[:13, :61])
        if name.endswith("rope"):
            y = self._launch("nc_norm_swiglu_rope", (x, d["up"]), (3, 5, 32))
            return dict(rms=y[0], swiglu=y[1], rope=y[2])
        if name.endswith("shortlist_w8a8"):
            q, sx = quantize_int8(x)
            ids = pack_shortlist_ids(_SHORT, _STATIC, _FIFO)
            args = (q, sx, d["w"].astype(np.int8), d["scale"], ids, np.uint32(7), np.float32(0))
            return _shortlist(self._launch("nc_shortlist_w8a8", args, (4, 64)))
        return dict(y=self._launch("nc_replay", (x,), (1, 64), seed=int(d["control"])))

    def restart(self):
        if not self.wipe():
            raise RuntimeError("Metal wipe failed")
        self._open()

    def wipe(self):
        if self.ep is None:
            return not self.adapter.quarantined
        ep, self.ep = self.ep, None
        ok = False
        try:
            r = dict(self.ext.close_episode(ep))
            r.setdefault("verified_zero", r.get("wipe_verified"))
            self.adapter.receipts.append(r)
            ok = (r["verified_zero"] is True and r.get("wipe_verified", True) is True
                  and r["verify_zero_status"] == 0
                  and r.get("verify_zero_u64", 0) == r["allocation_count"] == 0
                  and r["residency_detached"] and not r["quarantine_triggered"])
            return ok
        finally:
            self.adapter.quarantined |= not ok


def _exact(label, a, b, **details):
    ok = a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    return CheckRecord(label, int(not ok), 0, ok, details=tuple(details.items())), a, b


def _probes(op, d, got, ref, tier, checks):
    before = execution_counts(op)
    if "causal" in got:
        def run(v):
            return op(dict(d, v=v))["causal"]
        yield check_causality(run, d["v"], 6), got["causal"], ref["causal"]
        v = d["v"].copy()
        v[0] += 1
        other = op(dict(d, v=v))
        yield _exact("window_isolation", other["window"][4:], got["window"][4:])
        kl = kl_metrics(got["causal"], ref["causal"])["kl_mbpb"]
        yield CheckRecord("kl_mbpb", kl, 1e-5, kl <= 1e-5), got["causal"], ref["causal"]
    if "rope" in got:
        yield _exact("fp32_subnormals", got["rope"][0, 16:], d["x"][0, 16:])
        a, b = got["rms"][0, 16:], ref["rms"][0, 16:]
        # On safe-math Metal 4, pure moves preserve subnormals while rsqrt/mul may
        # flush subnormal lanes to sign-preserving zero. Reject any other drift.
        tol = 2**-149 + 1e-5 * np.abs(b)
        is_ieee = np.isfinite(a) & (np.abs(a.astype(np.float64) - b) <= tol)
        is_ftz = np.isfinite(a) & (a == 0.) & (np.signbit(a) == np.signbit(b))
        bad = ~(is_ieee | is_ftz)
        m = compare_tensors(a, b, atol=2**-149, rtol=1e-5)
        details = (
            ("mode", "ftz" if is_ftz.any() and not bad.any() else "ieee"),
            ("ftz_count", int(is_ftz.sum())),
            ("ieee_count", int(is_ieee.sum())),
            ("unexpected_count", int(bad.sum())),
        )
        yield (CheckRecord("subnormal_rms", float(bad.sum()), 0., not bad.any(),
                           m["max_abs"], "ieee_or_signed_ftz", details), a, b)
    if "live" in got:
        yield _exact("duplicates", got["live"][:, [0, 1]], got["live"][:, [2, 3]])
    if op.name == "metal4_nax_bf16_gemm":
        x, w = d["x"][:13], d["w"][:, :61]
        bound = condition_bound(bf16_round_np(x), bf16_round_np(w.T), c_arch=2)
        m = compare_tensors(got["y"], ref["y"], atol=bound)
        errors = separate_codec_error(got["y"], ref["y"], x.astype(np.float64) @ w)
        yield (CheckRecord("bf16_dot", m["ratio"], 1., m["passed"], m["max_abs"],
                           "condition_bound", (("ulp", m["ulp"]), ("codec_max",
                           errors["representation_error"]["max_abs"]))), got["y"], ref["y"])
    if "replay" in checks:
        if op.name == "metal4_replay":
            op.restart()
            yield _exact("fresh_a", op(d)["y"], got["y"])
            for label, x, seed in (("same_b", d["x"]+1, 0), ("restore_a", d["x"], 0),
                                   ("control_c", d["x"], 3), ("storage_d", -d["x"], 3)):
                if label == "storage_d":
                    op.restart()
                data = dict(x=x, control=np.array(seed))
                yield _exact(label, op(data)["y"], _reference(op.name, data)["y"])
            op.restart()
        for key, a in op(d).items():
            yield _exact("replay." + key, a, got[key])
    dc, dr = np.subtract(execution_counts(op), before).tolist()
    yield (CheckRecord("replay_counters", dc+dr, 0, dc == dr == 0, details=(
        ("delta_compiles", dc), ("delta_recaptures", dr))), np.array([dc, dr]), np.zeros(2))


def _case(name):
    family = "metal4_nax" if name.startswith("metal4_nax") else "metal4"
    factory = make_nax_adapter if family == "metal4_nax" else make_adapter
    return CaseSpec(name, family, AtomicPolicy.DETERMINISTIC, ("forward", "poison", "replay"),
                    (), partial(_inputs, name),
                    lambda: factory().run_case(_case(name)),
                    lambda: lambda d: _reference(name, d), probes=_probes)


def metal4_cases():
    return tuple(_case("metal4_"+key) for key in
                 ("gemm", "causal_attn", "norm_swiglu_rope", "shortlist_w8a8", "replay"))


def metal4_nax_cases():
    return tuple(_case("metal4_nax_"+key) for key in ("bf16_gemm", "w8a8_gemm", "causal_attn"))


def cases():
    return metal4_cases() + metal4_nax_cases()


class _Adapter:
    compile_count = library_compile_count = 0
    compile_ms = 0.
    quarantined = False

    def __init__(self, name, *, ext=None, runner=None, cache_dir=None, mode="direct_m4"):
        self.name, self.ext, self.mode = name, ext, mode
        self.runner, self.cache_dir = runner, cache_dir
        self.receipts = []
        self.cache = None
        self.cold_cases = set()

    def available(self):
        if self.quarantined:
            return False
        try:
            if self.ext is None:
                if self.runner is not None:
                    self.ext = self.runner.ext
                elif sys.platform == "darwin":
                    from .build_ext import load_metal4_ext

                    self.ext = load_metal4_ext()
                else:
                    return False
            d = self.ext.device_info()
            return bool(d.get("supports_metal4") and not d.get("quarantined")
                        and (self.name == "metal4" or d.get("supports_apple10")))
        except Exception:
            return False

    def info(self):
        if not self.available():
            return dict(available=False, reason="unavailable_on_host", quarantined=self.quarantined)
        d = self.ext.device_info()
        if self.cache is None:
            self.cache = MetalBundleCache(self.ext, self.cache_dir)
        return dict(d, available=True, gpu_name=d["name"], mode=self.mode, has_compile_cache=True,
                    needs_compile=not self.cache.has(self.mode), metadata_hit=self.cache.metadata_hit,
                    compile_count=self.compile_count, library_compile_count=self.library_compile_count,
                    compile_ms=self.compile_ms, graph_recaptures=0)

    def run_case(self, spec, *, shape=None, arch=None, cold=False):
        if not self.available():
            raise RuntimeError(f"{self.name} unavailable_on_host: native Metal required")
        if spec.name not in {s.name for s in cases() if s.family == self.name}:
            raise ValueError("unknown Metal case")
        if self.cache is None:
            self.cache = MetalBundleCache(self.ext, self.cache_dir)
        # cold applies to a whole suite. Repeating a case starts a new suite.
        if not cold or spec.name in self.cold_cases:
            self.cold_cases.clear()
        bundle = self.cache.get(mode=self.mode, cold=cold and not self.cold_cases)
        if cold:
            self.cold_cases.add(spec.name)
        self.compile_count += bundle.compile_count
        self.library_compile_count += bundle.library_compile_count
        self.compile_ms += bundle.compile_ms
        return _Operator(self, spec.name, bundle.program)


def make_adapter(**kwargs):
    return _Adapter("metal4", **kwargs)


def make_nax_adapter(**kwargs):
    return _Adapter("metal4_nax", **kwargs)


def register_backends(registry):
    for name, factory in (("metal4", make_adapter), ("metal4_nax", make_nax_adapter)):
        if name not in registry.list_backends():
            registry = registry.register_backend(name, factory)
    for spec in cases():
        if spec.name not in registry.list_cases():
            registry = registry.register_case(spec)
    return registry


register_backend = register_backends
