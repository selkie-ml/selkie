"""Run with python3 -B -m selkie.backends.cuda_cute.w31_b300_cert --out result.json."""

import argparse
import ctypes as ct
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
import traceback

from . import blackwell_ultra as ultra

CUDA = Path("/usr/local/cuda-13.2")
BW, TF = 816.91, 248.29
GRID_CTAS = 18
FLUSH_BYTES = 128 << 20
P, U, Q = ct.c_void_p, ct.c_uint32, ct.c_uint64
LEVELS = (0., .5, 1., 1.5, 2., 3., 4., 6.)


class Attribute(ct.Structure):
    _fields_ = [("id", U), ("pad", U), ("dimensions", U * 3), ("rest", U * 13)]


class Config(ct.Structure):
    _fields_ = [("grid", U * 3), ("block", U * 3), ("shared", U), ("stream", P),
                ("attrs", ct.POINTER(Attribute)), ("count", U)]


def check(rc):
    if rc:
        raise RuntimeError(f"CUDA return code {rc}")


def nvrtc(src):
    try:
        lib = ct.CDLL(str(CUDA / "lib64/libnvrtc.so.13"))
    except OSError:
        lib = ct.CDLL("libnvrtc.so.13")
    major, minor = U(), U()
    check(lib.nvrtcVersion(ct.byref(major), ct.byref(minor)))
    if (major.value, minor.value) != (13, 2):
        raise RuntimeError("expected NVRTC 13.2")
    prog = P()
    check(lib.nvrtcCreateProgram(ct.byref(prog), src.encode(), b"kernel.cu", 0, None, None))

    def fetch(field):
        size = ct.c_size_t()
        check(getattr(lib, "nvrtcGet"+field+"Size")(prog, ct.byref(size)))
        buf = ct.create_string_buffer(size.value)
        check(getattr(lib, "nvrtcGet"+field)(prog, buf))
        return buf.raw

    try:
        options = (ct.c_char_p * 3)(b"-arch=sm_103a", b"--std=c++17", b"--ptxas-options=-v")
        rc = lib.nvrtcCompileProgram(prog, len(options), options)
        log = fetch("ProgramLog").rstrip(b"\0").decode()
        if rc:
            raise RuntimeError(f"NVRTC {rc}\n{log}")
        return fetch("CUBIN"), log
    finally:
        lib.nvrtcDestroyProgram(ct.byref(prog))


def assemble(src, scratch):
    source, binary = scratch/"probe.ptx", scratch/"probe.cubin"
    source.write_text(src)
    try:
        p = subprocess.run([CUDA/"bin/ptxas", "-arch=sm_103a", "-v", source, "-o", binary],
                           capture_output=True, text=True, timeout=8)
        return p.returncode, b"" if p.returncode else binary.read_bytes(), p.stderr+p.stdout
    finally:
        source.unlink(missing_ok=True)
        binary.unlink(missing_ok=True)


def resources(log):
    def number(pattern, default=None):
        hit = re.search(pattern, log)
        return int(hit[1]) if hit else default

    return dict(regs=number(r"Used (\d+) registers"), static_smem=number(r"(\d+) bytes smem", 0),
                spill_stores=number(r"(\d+) bytes spill stores"),
                spill_loads=number(r"(\d+) bytes spill loads"))


class Driver:
    def __init__(self, scratch):
        self.scratch = scratch
        self.cu = ct.CDLL("libcuda.so.1")
        self.cache = {}
        self.modules = []
        check(self.cu.cuInit(0))
        version = U()
        check(self.cu.cuDriverGetVersion(ct.byref(version)))
        self.version = version.value

    def close(self):
        while self.modules:
            check(self.cu.cuModuleUnload(self.modules.pop()))

    def tensor_map(self, x, rows, *, swizzle=True):
        pitch = x.size(1)*x.element_size()
        if x.ndim != 2 or not x.is_contiguous() or pitch % 128 or x.size(0) % rows:
            raise ValueError("invalid 128-byte TMA box")
        storage = ct.create_string_buffer(255)
        desc = (Q * 16).from_buffer(storage, -ct.addressof(storage) % 128)
        check(self.cu.cuTensorMapEncodeTiled(
            ct.byref(desc), 0, 2, P(x.data_ptr()), (Q*2)(pitch, x.size(0)), (Q*1)(pitch),
            (U*2)(128, rows), (U*2)(1, 1), 0, 3 if swizzle else 0, 0, 0))
        return desc

    def compile(self, src, name, shared):
        if src in self.cache:
            return self.cache[src]
        ultra.validate_sm103_source(src)
        start = time.monotonic()
        if src.startswith(".version"):
            rc, binary, log = assemble(src, self.scratch)
            if rc:
                raise RuntimeError(log)
        else:
            binary, log = nvrtc(src)
        info = dict(resources(log), cubin_bytes=len(binary), elapsed_s=time.monotonic()-start)
        info["smem"] = info["static_smem"] + shared
        mod, func = P(), P()
        check(self.cu.cuModuleLoadData(ct.byref(mod), ct.c_char_p(binary)))
        self.modules.append(mod)
        check(self.cu.cuModuleGetFunction(ct.byref(func), mod, name.encode()))
        if shared:
            check(self.cu.cuFuncSetAttribute(func, 8, shared))
        self.cache[src] = func, info
        return func, info

    def bind(self, src, name, grid, threads, args, shared=0, cluster=1):
        import torch

        func, info = self.compile(src, name, shared)
        values = [P(x.data_ptr()) if torch.is_tensor(x) else ct.c_int(x) if type(x) is int
                  else x for x in args]
        params = (P*len(values))(*(ct.addressof(x) for x in values))
        stream = P(torch.cuda.current_stream().cuda_stream)
        attr = Attribute(4, 0, (U*3)(cluster, 1, 1))
        config = Config((U*3)(grid, 1, 1), (U*3)(threads, 1, 1), shared, stream,
                        ct.pointer(attr), 1)

        def launch(keepalive=(args, values)):
            if cluster == 2:
                check(self.cu.cuLaunchKernelEx(ct.byref(config), func, params, None))
            else:
                check(self.cu.cuLaunchKernel(func, grid, 1, 1, threads, 1, 1, shared,
                                             stream, params, None))

        return launch, info


def timing(fn, repeats=1):
    """Time whole call sequences on one CUDA stream, with three warmups."""
    import torch

    for _ in range(3):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(repeats):
            fn()
    graph.replay()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(12)]
    for event in events:
        event.record()
    for i, event in enumerate(events):
        event.record()
        if i < 11:
            graph.replay()
    events[-1].synchronize()
    us = sorted(a.elapsed_time(b)*1000/repeats for a, b in zip(events, events[1:]))
    return dict(latency_us=us[5], p10_us=us[1], p90_us=us[9], calls_per_graph=repeats)


def scale_planes(s, layout):
    """Pack one MMA's UE4M3 bytes in tcgen05.cp order."""
    import torch

    s = torch.nn.functional.pad(s, (0, -s.size(1) % 4))
    order = {"per_128": (0, 3, 2, 1, 4), "per_k": (3, 0, 2, 1, 4)}[layout]
    return s.view(-1, 4, 32, s.size(1)//4, 4).permute(order).contiguous().flatten()


def swizzle(x):
    import torch

    rows = torch.nn.functional.pad(x, (0, 128-x.size(1)))
    atoms = torch.arange(rows.numel()//16, device=x.device)
    return rows.view(-1, 16)[atoms ^ ((atoms >> 3) & 7)].flatten()


def decode(p, s):
    import torch

    lut = torch.tensor(LEVELS + tuple(-v for v in LEVELS), device=p.device)
    indices = torch.stack((p & 15, p >> 4), -1).long().flatten(1)
    return lut[indices] * s.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1)


def fp4_inputs(rows, k, *, probe=False):
    import torch

    p = torch.randint(256, (rows, k//2), device="cuda", dtype=torch.uint8)
    scales = torch.randint(1, 5, (rows, k//16), device="cuda").float()
    s = (scales * (.25 if probe else .0625)).to(torch.float8_e4m3fn).view(torch.uint8)
    return p, s, decode(p, s)


def errors(out, ref):
    import torch

    err = (out.double()-ref).abs()
    bad = int((~torch.isfinite(err)).sum())
    return dict(max_abs_err=None if bad else err.max().item(), nan_inf_count=bad)


def projection_errors(out, ref):
    """Allow BF16 output rounding and FP32 accumulation error on random data."""
    err = errors(out, ref)
    if err["nan_inf_count"]:
        return dict(err, rel_err=None, passed=False)
    rel = ((out.double()-ref).norm()/ref.norm().clamp_min(1e-30)).item()
    return dict(err, rel_err=rel, passed=rel <= .01)


def probe_case(driver, shape, mod):
    import torch

    m, n, k = shape
    g = m//128
    desc, layout = ultra.nvfp4_idesc(m, n, k, g)
    a, sa, x = fp4_inputs(m, k, probe=True)
    b, sb, y = fp4_inputs(n, k, probe=True)
    parts = []
    for rank in range(g):
        rows = slice(128*rank, 128*(rank+1))
        parts.extend((swizzle(a[rows]), swizzle(b.chunk(g)[rank]),
                      scale_planes(sa[rows], "per_128"), scale_planes(sb, layout)))
    data = torch.cat(parts)
    size = ultra.probe_smem(n, k, g)
    assert data.numel() == g*size
    out = torch.full((m, n), math.nan, device="cuda")
    launch, info = driver.bind(ultra.k96_probe_ptx(m, n, k, mod), "probe", g, 128,
                               (data, out), size, cluster=g)
    launch()
    err = errors(out, x.double() @ y.double().T)
    return dict(info, **err, idesc=hex(desc), scale_layout=layout, cta_group=g,
                max_abs_fp64=err["max_abs_err"], passed=err["max_abs_err"] == 0)


def pack_boxes(p, s, mma_k, slots, tile_rows):
    """Separate the K96 payload padding from its two 512-byte scale planes."""
    import torch

    rows, half_k = p.shape
    boxes = (2*half_k + mma_k*slots-1)//(mma_k*slots)
    count = boxes*slots
    planes = 2 if mma_k == 96 else 1
    pad = torch.nn.functional.pad
    if mma_k == 96:
        data = pad(p, (0, count*48-half_k)).view(rows, count, 48)
        p = pad(data, (0, 128//slots-48)).view(rows, boxes*128)
    elif mma_k != 64 or half_k != boxes*128:
        raise ValueError("K64 needs complete 128-byte boxes")
    # [tile, group of 128, quartet member, lane, step, plane, byte]
    s = pad(s, (0, count*(mma_k//16)-s.size(1))).view(rows, count, mma_k//16)
    s = pad(s, (0, planes*4-s.size(2)))
    scales = s.view(-1, tile_rows//128, 4, 32, count, planes, 4)
    return p, scales.permute(0, 4, 5, 1, 3, 2, 6).contiguous().flatten()


def scale_maps(driver, sa, sb, slots, mma_k):
    """One unswizzled 128-byte-wide TMA box per local A or full B scale tile."""
    rows = slots * (2 if mma_k == 96 else 1) * (512//128)
    return [driver.tensor_map(sa.view(-1, 128), rows, swizzle=False),
            driver.tensor_map(sb.view(-1, 128), 2*rows, swizzle=False)]


def custom(driver, codec, a, b, sa=None, sb=None, *, group, mma_k=64, padded=False,
           paired=True, direct=True, stages=None):
    import torch

    m, n = a.size(0), b.size(0)
    k = a.size(1)*(2 if codec == "nvfp4" else 1)
    if stages is None:
        stages = 3 if mma_k == 96 else 4
    if mma_k == 96:
        if not padded and ultra.plan_k96_steps(k).needs_padding:
            raise ValueError("K tail requires padding")
        src = ultra.k96_persistent_tma_source(group=group, padded=padded, paired=paired,
                                              direct_bf16=direct, stages=stages)
        slots = 2 if paired else 1
    else:
        src = ultra.bf16_fp8_tma_source(codec, group=group, direct_bf16=direct, stages=stages)
        slots = 4
    if m % (128*group) or n % 256:
        raise ValueError("incomplete output tile")
    scales = []
    if codec == "nvfp4":
        a, sa = pack_boxes(a, sa, mma_k, slots, 128)
        b, sb = pack_boxes(b, sb, mma_k, slots, 256)
        scales = scale_maps(driver, sa, sb, slots, mma_k) if group == 2 else [sa, sb]
    out = torch.full((m, n), math.nan, dtype=torch.bfloat16 if direct else torch.float,
                     device="cuda")
    args = [driver.tensor_map(a, 128), driver.tensor_map(b, 256//group), *scales, out, m, n, k]
    shared = int(re.search(r"#define SHARED_BYTES (\d+)", src)[1])
    launch, info = driver.bind(src, "persistent", GRID_CTAS, 320, args, shared, group)

    def run(operands=(a, b, sa, sb)):
        launch()
        return out

    return run, dict(info, stages=stages, grid_ctas=GRID_CTAS, clusters=GRID_CTAS//group,
                     stage_bytes=shared//stages, expected_tx_bytes=group*(shared//stages))


def scaled(a, b, sa, sb):
    import torch

    if a.dtype == torch.uint8:
        a, b = a.view(torch.float4_e2m1fn_x2), b.view(torch.float4_e2m1fn_x2)
        sa, sb = sa.view(torch.float8_e4m3fn), sb.view(torch.float8_e4m3fn)
    return lambda: torch._scaled_mm(a, b.T, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)


def attempt(rows, **params):
    """Append before executing so each failure retains the exact case."""
    def record(fn):
        row = dict(params)
        rows.append(row)
        try:
            row.update(fn())
            row.setdefault("passed", True)
            if row.get("spill_stores", 0) != 0 or row.get("spill_loads", 0) != 0:
                row["passed"] = False
        except Exception:
            row.update(passed=False, traceback=traceback.format_exc())
        return row

    return record


def probes(driver, rows):
    for shape in ultra.PROBES:
        for mod in ultra.MODIFIERS:
            attempt(rows, shape=shape, spelling=mod)(lambda: probe_case(driver, shape, mod))
    for a, b in (ultra.MODIFIERS, ultra.MODIFIERS[::-1]):
        def negative():
            src = ultra.k96_probe_ptx(128, 128, 96, a).replace(a, a+b)
            rc, _, log = assemble(src, driver.scratch)
            return dict(rc=rc, log=log, passed=rc != 0 and "block16" in log)

        attempt(rows, spelling=a+b, negative=True)(negative)


def gemm_shape(driver, rows, codec, shape):
    import torch

    m, n, k = shape
    scales = ()
    if codec == "nvfp4":
        a, sa, x = fp4_inputs(m, k)
        b, sb, y = fp4_inputs(n, k)
        scales = sa, sb
        baseline = scaled(a, b, scale_planes(sa, "per_128"), scale_planes(sb, "per_128"))
    else:
        dtype = torch.bfloat16 if codec == "bf16" else torch.float8_e4m3fn
        a, b = (torch.randint(-3, 4, (r, k), device="cuda").to(dtype) for r in (m, n))
        x, y = a, b
        one = torch.ones(1, device="cuda")
        baseline = (lambda: torch.mm(a, b.T)) if codec == "bf16" else scaled(a, b, one, one)
    ref = x.double() @ y.double().T

    def measure(fn, info):
        result = fn()
        err = errors(result, ref)
        rounded = errors(result, ref.to(result.dtype).double())
        stats = timing(fn)
        rate = 2*m*n*k/stats["latency_us"]/1e6
        if codec == "bf16":
            stats.update(tflops=rate, pct_bf16_roof=100*rate/TF)
        else:
            stats.update(tops=rate)
        return dict(info, **stats, **err, max_abs_fp64=err["max_abs_err"],
                    max_abs_vs_rounded=rounded["max_abs_err"], passed=rounded["max_abs_err"] == 0)

    base = "torch.mm" if codec == "bf16" else "torch._scaled_mm"
    attempt(rows, codec=codec, shape=shape, method=base)(lambda: measure(baseline, {}))
    single_us = {}
    for g in (1, 2):
        def run(mma_k=64, padded=False, direct=True, stages=4):
            meta = dict(codec=codec, shape=shape, method="persistent", cta_group=g,
                        output="bf16" if direct else "fp32", stages=stages)
            if codec == "nvfp4":
                meta.update(mma_k=mma_k, padded=padded, physical_k=math.ceil(k/mma_k)*mma_k
                            if padded else k, slots=2 if mma_k == 96 else 4)
                if mma_k == 96:
                    steps, tail = ultra.plan_k96_steps(meta["physical_k"])
                    meta.update(k96_steps=steps, tail_k=tail, scale_layout="per_k",
                                tail_scale_layout="per_128" if tail else None)
            row = attempt(rows, **meta)(lambda: measure(*custom(
                driver, codec, a, b, *scales, group=g, mma_k=mma_k,
                padded=padded, direct=direct, stages=stages)))
            key = (mma_k, padded, direct)
            if row["passed"]:
                if g == 1:
                    single_us[key] = row["latency_us"]
                elif key in single_us:
                    row["speedup_vs_cg1"] = single_us[key]/row["latency_us"]

        run()
        sweep = g == 2 and shape == (4096, 4096, 4096)
        if codec == "nvfp4":
            for padded in ([True] if ultra.plan_k96_steps(k).needs_padding else [False, True]):
                for stages in ((3, 4) if sweep else (3,)):
                    run(96, padded, direct=False, stages=stages)
                    run(96, padded, stages=stages)
        elif sweep:
            run(stages=6)


def gemms(driver, rows):
    for codec in ("bf16", "fp8", "nvfp4"):
        shapes = [(4096, 4096, 4096), (4096, 4096, 14336)]
        if codec == "bf16":
            shapes = [(1024, 4096, 4096), (2048, 4096, 4096)] + shapes
        for shape in shapes:
            try:
                gemm_shape(driver, rows, codec, shape)
            except Exception:
                rows.append(dict(codec=codec, shape=shape, passed=False, traceback=traceback.format_exc()))


@dataclass
class Quantized:
    data: object
    scales: object
    launch: object
    info: dict

    def unpack(self):
        m = self.data.size(0)
        raw = self.scales.view(-1, self.data.size(1)//32, 32, 4, 4)
        return raw.permute(0, 3, 2, 1, 4).reshape(-1, self.data.size(1)//8)[:m]

    def decoded(self):
        return decode(self.data, self.unpack())


def quantize(driver, x):
    import torch

    m, k = x.shape
    if k % 64 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("quant16 requires contiguous BF16 and K aligned to 64")
    data = torch.empty((m, k//2), dtype=torch.uint8, device=x.device)
    scales = torch.zeros(((m+127)//128*128*(k//16),), dtype=torch.uint8, device=x.device)
    launch, info = driver.bind(ultra.quant16_source(), "quant16", (m*k//16+127)//128, 128,
                               (x, data, scales, m, k))
    launch()
    return Quantized(data, scales, launch, info)


def check_quant(driver):
    import torch

    x = torch.randn((131, 4096), device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    x[1, :8] = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5., 6.], device="cuda")
    x[1, 8:16] = -x[1, :8]
    q = quantize(driver, x)
    v = x.float().view(*q.unpack().shape, 16)
    s = (v.abs().amax(-1)/6).to(torch.float8_e4m3fn)
    a = (v/s.float().unsqueeze(-1)).nan_to_num().abs()
    codes = torch.zeros_like(a, dtype=torch.uint8)
    for i, (lo, hi) in enumerate(zip(LEVELS, LEVELS[1:])):
        mid = (lo+hi)/2
        codes += a >= mid if i % 2 else a > mid
    codes |= v.signbit().byte()*8
    codes = codes.flatten(1)
    mismatches = int((q.data != (codes[:, ::2] | (codes[:, 1::2] << 4))).sum())
    scale_diff = int((q.unpack() != s.view(torch.uint8)).sum())
    return dict(q.info, mismatched_bytes=mismatches, mismatched_scales=scale_diff,
                passed=mismatches == scale_diff == 0)


def synthetic(rows, k, weight=False):
    import torch

    x = torch.randn((rows, k), device="cuda")
    if weight:
        x.mul_(1/math.sqrt(k))
    return x.bfloat16()


def bandwidth(fn, weight_bytes):
    stats = timing(fn, repeats=4)
    gb_s = weight_bytes/stats["latency_us"]/1000
    return dict(stats, effective_gb_s=gb_s, pct_bw_roof=100*gb_s/BW, weight_bytes=weight_bytes)


def layer_timing(fn, weight_bytes, flush):
    """Compare graph replay with eager launches after an untimed L2 eviction."""
    import torch

    stats = bandwidth(fn, weight_bytes)
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in range(11)]
    for start, end in pairs:
        flush.add_(1)
        start.record()
        fn()
        end.record()
    pairs[-1][1].synchronize()
    cold = sorted(start.elapsed_time(end)*1000 for start, end in pairs)
    rate = weight_bytes/cold[5]/1000
    return dict(stats, layer_us=stats["latency_us"], layer_cold_us=cold[5],
                cold_p10_us=cold[1], cold_p90_us=cold[9], cold_effective_gb_s=rate,
                cold_pct_bw_roof=100*rate/BW, cold_flush_bytes=flush.numel(),
                cold_timing="eager CUDA events after L2 flush")


def projection(driver, rows, batch, n, k, w, qw, decoded):
    import torch

    x = synthetic(batch, k)
    q = quantize(driver, x)
    quant_ref = q.decoded().double() @ decoded.T
    native = scaled(q.data, qw.data, q.scales, qw.scales)

    def integrated():
        q.launch()
        return native()

    def measure(fn, reference, size, info=None):
        err = projection_errors(fn()[:batch], reference)
        return dict(info or {}, **bandwidth(fn, size), **err)

    params = dict(batch=batch, shape=(n, k))
    size = n*k*9//16
    attempt(rows, **params, method="torch.mm")(lambda: measure(
        lambda: torch.mm(x, w.T), x.double() @ w.double().T, 2*n*k))
    attempt(rows, **params, method="torch._scaled_mm")(lambda: measure(native, quant_ref, size))
    attempt(rows, **params, method="quant16 + torch._scaled_mm")(
        lambda: measure(integrated, quant_ref, size, q.info))
    if batch == 64:
        for step in (64, 96):
            def custom_projection():
                qa = torch.nn.functional.pad(q.data, (0, 0, 0, 128-batch))
                sa = torch.nn.functional.pad(q.unpack(), (0, 0, 0, 128-batch))
                fn, info = custom(driver, "nvfp4", qa, qw.data, sa, qw.unpack(), group=1,
                                  mma_k=step, padded=step == 96 and ultra.plan_k96_steps(k).needs_padding)
                return measure(fn, quant_ref, size, info)

            attempt(rows, **params, method="persistent_prepacked", mma_k=step,
                    padded_m=128)(custom_projection)


PROJECTIONS = {"q_proj": (4096, 4096), "k_proj": (1024, 4096), "v_proj": (1024, 4096),
               "o_proj": (4096, 4096), "gate_proj": (14336, 4096),
               "up_proj": (14336, 4096), "down_proj": (4096, 14336)}


def layer(driver, batch, weights, packed):
    """Synthetic projection chain with a deterministic substitute for attention."""
    import torch

    x = synthetic(batch, 4096)
    buffers = {name: torch.empty((batch, k), dtype=x.dtype, device=x.device)
               for name, (_, k) in PROJECTIONS.items()}
    inputs = {name: quantize(driver, buf.zero_()) for name, buf in buffers.items()}
    calls = {name: scaled(q.data, packed[name].data, q.scales, packed[name].scales)
             for name, q in inputs.items()}
    outputs = {}

    def chain(quantized, record=False):
        def project(name, a):
            if not quantized:
                return torch.mm(a, weights[name].T)
            buffers[name].copy_(a)
            inputs[name].launch()
            result = calls[name]()
            if record:
                outputs[name] = result
            return result

        q, k, v = (project(name, x) for name in ("q_proj", "k_proj", "v_proj"))
        mix = (q + (k+v).repeat_interleave(4, 1)) * (1/math.sqrt(3))
        o = project("o_proj", mix)
        hidden = torch.nn.functional.silu(project("gate_proj", o))*project("up_proj", o)
        return project("down_proj", hidden)

    reference = chain(False).double()
    result = chain(True, True).double()
    local = {name: projection_errors(out, inputs[name].decoded().double() @ packed[name].decoded().double().T)
             for name, out in outputs.items()}
    flush = torch.zeros(FLUSH_BYTES, dtype=torch.uint8, device="cuda")
    elements = sum(n*k for n, k in PROJECTIONS.values())
    stats = layer_timing(lambda: chain(True), elements*9//16, flush)
    bf16 = layer_timing(lambda: chain(False), elements*2, flush)
    us = stats["layer_us"]
    p, r = reference.log_softmax(-1), result.log_softmax(-1)
    kl = (p.exp()*(p-r)).sum(-1).mean()*1000/math.log(2)
    diff = result-reference
    bad = sum(e["nan_inf_count"] for e in local.values())
    return dict(stats, bf16_layer=bf16, speedup_vs_bf16=bf16["layer_us"]/us,
                cold_speedup_vs_bf16=bf16["layer_cold_us"]/stats["layer_cold_us"],
                projection_only_upper_bound_tok_s=batch*1e6/(32*us),
                projections=local, nan_inf_count=bad, passed=all(e["passed"] for e in local.values()),
                max_abs_err=None if bad else max(e["max_abs_err"] for e in local.values()),
                reference="FP64 per projection on decoded quantized operands",
                vs_bf16=dict(max_abs_err=None if bad else diff.abs().max().item(),
                             rel_err=None if bad else (diff.norm()/reference.norm()).item(),
                             kl_mbpb=None if bad else kl.item(),
                             proxy="1000 * mean KL(BF16 || NVFP4) in bits over 4096 synthetic logits"))


def decode_suite(driver, rows):
    attempt(rows, method="quant16_even_ties")(lambda: check_quant(driver))
    batches = (1, 4, 16, 64)
    for n, k in dict.fromkeys([*PROJECTIONS.values(), (12288, 4096)]):
        try:
            w = synthetic(n, k, True)
            qw = quantize(driver, w)
            decoded = qw.decoded().double()
            for batch in batches:
                try:
                    projection(driver, rows, batch, n, k, w, qw, decoded)
                except Exception:
                    rows.append(dict(batch=batch, shape=(n, k), passed=False,
                                     traceback=traceback.format_exc()))
        except Exception:
            rows.append(dict(shape=(n, k), passed=False, traceback=traceback.format_exc()))
    weights = {name: synthetic(n, k, True) for name, (n, k) in PROJECTIONS.items()}
    packed = {name: quantize(driver, w) for name, w in weights.items()}
    for batch in batches:
        attempt(rows, method="layer", batch=batch)(lambda: layer(driver, batch, weights, packed))


def rounding_case(driver, kind):
    import torch

    count = 1 << 20
    lanes, bits, mant, _, _ = ultra._FORMATS[kind]
    # Every fraction is a multiple of 1/256 ULP. Positive inputs expose
    # systematic bias that a symmetric input distribution can hide.
    x = 1 + torch.randint(1 << (mant+8), (count,), device="cuda").float() / (1 << (mant+8))

    def run(source):
        packed = torch.empty(count*bits//8, dtype=torch.uint8, device="cuda")
        launch, info = driver.bind(source(kind), "rounding", count//(lanes*4*256), 256,
                                   (x, packed, count))
        stats = timing(launch, repeats=16)
        if kind == "e2m1":
            lut = torch.tensor(LEVELS + tuple(-v for v in LEVELS), device="cuda")
            y = lut[torch.stack((packed & 15, packed >> 4), 1).long().flatten()]
        else:
            dtype = {"e4m3": torch.float8_e4m3fn, "bf16": torch.bfloat16, "f16": torch.float16}[kind]
            y = packed.view(dtype).float()
        err = (y-x).double()
        bad = int((~torch.isfinite(err)).sum())
        sigma = err.std().item()
        z = None if bad or not sigma else err.mean().item()*math.sqrt(count)/sigma
        valid = ((y == (x*(1 << mant)).floor()/(1 << mant)) |
                 (y == (x*(1 << mant)).ceil()/(1 << mant)))
        return y, dict(info, **stats, z_score=z, pass_5se=z is not None and abs(z) <= 5,
                       invalid_neighbors=int((~valid).sum()), nan_inf_count=bad,
                       ge_per_s=count/stats["latency_us"]/1000)

    hw, result = run(ultra.cvt_rs_source)
    sw, software = run(ultra.cvt_rs_sw_source)
    return dict(result, software=software, elements=count, seed=3101,
                mismatched_elements=int((hw != sw).sum()),
                speedup=software["latency_us"]/result["latency_us"],
                passed=all(r["pass_5se"] and not r["invalid_neighbors"]
                           and r["spill_stores"] == r["spill_loads"] == 0 for r in (result, software)))


def rounding(driver, rows):
    for kind in ultra._FORMATS:
        attempt(rows, kind=kind)(lambda: rounding_case(driver, kind))


SECTIONS = dict(k96_probes=probes, gemm_cta_group2=gemms,
                nvfp4_quant16_decode=decode_suite, cvt_rs=rounding)


def save(path, report):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def worker(scratch):
    start = time.monotonic()
    report = dict(passed=False, target="sm_103a", bf16_roof_tf=TF, mem_bw_roof_gb_s=BW,
                  timing="3 warmups, CUDA graph replay, median of 11 CUDA event intervals",
                  inputs="synthetic", seed=3101, projection_relative_l2_limit=.01,
                  target_l2_mib=15.1)
    path = scratch/"report.json"
    try:
        import torch

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
            raise RuntimeError("requires CUDA device capability 10.3")
        torch.manual_seed(3101)
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        driver = Driver(scratch)
        try:
            report.update(torch=str(torch.__version__), cuda=torch.version.cuda, driver=driver.version,
                          gpu=props.name, sms=props.multi_processor_count, hbm_bytes=props.total_memory)
            with torch.cuda.stream(torch.cuda.Stream()):
                for name, fn in SECTIONS.items():
                    rows = report[name] = []
                    save(path, report)
                    try:
                        fn(driver, rows)
                        torch.cuda.synchronize()
                    except Exception:
                        rows.append(dict(passed=False, traceback=traceback.format_exc()))
                    report["elapsed_s"] = time.monotonic()-start
                    save(path, report)
        finally:
            driver.close()
        report["passed"] = all(report[name] and all(r["passed"] for r in report[name])
                               for name in SECTIONS)
    except Exception:
        report.update(passed=False, traceback=traceback.format_exc())
    report["elapsed_s"] = time.monotonic()-start
    save(path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Only the installed interpreter and toolkit binaries are executed.
    # The parent owns cleanup even if the driver stops responding.
    with tempfile.TemporaryDirectory(prefix="b300-", dir="/dev/shm") as directory:
        scratch = Path(directory)
        scratch.chmod(0o700)
        command = [sys.executable, "-B", "-c",
                   "from selkie.backends.cuda_cute.w31_b300_cert import worker, Path, sys; "
                   "worker(Path(sys.argv[1]))", directory]
        proc = subprocess.Popen(command, start_new_session=True,
                                env=dict(os.environ, TMPDIR=directory, CUDA_CACHE_DISABLE="1"))
        failure = None
        try:
            if proc.wait(timeout=116):
                failure = f"worker exited with {proc.returncode}"
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            failure = "watchdog timeout"
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
        path = scratch/"report.json"
        report = json.loads(path.read_text()) if path.exists() else {}
        if failure or not report:
            report.update(passed=False, error=failure or "missing receipt")
        report["total_elapsed_s"] = time.monotonic()-start
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
