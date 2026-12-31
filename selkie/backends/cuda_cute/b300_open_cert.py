"""Fixed-input SM103 measurements. Only the local stager writes receipts."""

import ctypes as ct
import json
import statistics
import subprocess
import sys
import traceback
from pathlib import Path

ARCH = "sm103"
MODULE = "selkie.backends.cuda_cute.b300_open_cert"
PASS, FAIL = "✓", "✗"


def command(args):
    try:
        p = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=150,
            errors="replace",
            check=False,
        )
        return {
            "rc": p.returncode,
            "stdout": p.stdout[-3500:],
            "stderr": p.stderr[-1800:],
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"rc": None, "stderr": str(exc), "stdout": ""}


def profiler_kernel(cupti):
    import torch

    from .real_cuda import compile_kernels

    launch = compile_kernels(
        'extern "C" __global__ void selkie_tick(int *p){p[threadIdx.x]=threadIdx.x;}',
        ("selkie_tick",),
    )
    x = torch.zeros(128, device="cuda", dtype=torch.int32)

    def tick():
        launch("selkie_tick", 1, 128, x)
        torch.cuda.synchronize()

    result = {}
    if cupti:
        lib = ct.CDLL("libcupti.so.13")
        version = ct.c_uint()
        result["version_rc"] = lib.cuptiGetVersion(ct.byref(version))
        result["version"] = version.value
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            tick()
        result["kernel_us"] = [
            e.device_time_total
            for e in prof.events()
            if e.device_type == torch.autograd.DeviceType.CUDA
            and "selkie_tick" in e.name
        ]
    else:
        tick()
    if x[-1].item() != 127:
        raise RuntimeError("wrong kernel result")
    x.zero_()
    torch.cuda.synchronize()
    print(json.dumps(result))


def profilers():
    base = [sys.executable, "-B", "-m", MODULE]
    metrics = [
        "gpu__time_duration.sum",
        "dram__bytes_read.sum",
        "dram__bytes_write.sum",
        "lts__t_sectors.sum",
        "sm__cycles_elapsed.avg",
    ]
    ncu = command(
        [
            "ncu",
            "--config-file",
            "off",
            "--target-processes",
            "application-only",
            "--kernel-name",
            "regex:selkie_tick",
            "--launch-count",
            "1",
            "--metrics",
            ",".join(metrics),
            "--csv",
            "--page",
            "raw",
            *base,
            "tick",
        ]
    )
    import csv

    rows = list(csv.reader(ncu["stdout"].splitlines()))
    ncu["values"] = {}
    for i, header in enumerate(rows):
        if metrics[0] in header:
            for values in rows[i + 1 :]:
                if "selkie_tick" in str(values):
                    data = dict(zip(header, values))
                    ncu["values"] = {
                        k: data[k]
                        for k in metrics
                        if data.get(k) not in (None, "", "n/a")
                    }
    cupti = command([*base, "cupti"])
    if cupti["rc"] == 0:
        cupti["activity"] = json.loads(cupti["stdout"].splitlines()[-1])
    ncu["requested"] = metrics
    nsys = command(
        [
            "nsys",
            "profile",
            "--trace=cuda",
            "--sample=none",
            "--cpuctxsw=none",
            "--output=trace",
            *base,
            "tick",
        ]
    )
    if Path("trace.nsys-rep").exists():
        nsys["stats"] = command(
            [
                "nsys",
                "stats",
                "--report",
                "cuda_gpu_kern_sum",
                "--format",
                "csv",
                "trace.nsys-rep",
            ]
        )
    nsys["kernel_observed"] = "selkie_tick" in nsys.get("stats", {}).get("stdout", "")
    ncu["permission_denied"] = "ERR_NVGPUCTRPERM" in ncu["stdout"] + ncu["stderr"]
    return {"ncu": ncu, "cupti": cupti, "nsys": nsys}


def hardware():
    import torch

    from . import nvcc_probe, probe_driver

    torch.zeros(1, device="cuda")
    device = probe_driver.metadata(probe_driver.driver(), 0)
    if (
        nvcc_probe._device_arch() != ARCH
        or device["sm"] != [10, 3]
        or device["sm_count"] != 18
        or "B300" not in device["name"]
        or device["partition"] != "1g.34gb"
    ):
        raise RuntimeError(f"wrong GPU {device['name']}")
    device["nvcc"] = nvcc_probe.nvcc_version()
    nvcc_probe._check_toolkit(ARCH, device["nvcc"])
    major, minor = ct.c_int(), ct.c_int()
    if ct.CDLL("libnvrtc.so.13").nvrtcVersion(ct.byref(major), ct.byref(minor)):
        raise RuntimeError("missing NVRTC")
    device["nvrtc"] = [major.value, minor.value]
    device["profiling"] = [
        s
        for s in Path("/proc/driver/nvidia/params").read_text().splitlines()
        if "ProfilingAdminOnly" in s
    ]
    device["torch_scaled_mm"] = str(torch.ops.aten._scaled_mm.default._schema)
    device["free_bytes"] = torch.cuda.mem_get_info()[0]
    return device


def section(report, name, fn, *args):
    print(name, file=sys.stderr, flush=True)
    try:
        data = fn(*args)
        json.dumps(data, allow_nan=False)
        report[name] = {"verdict": PASS, **data}
    except Exception:  # noqa: BLE001 - retain the failed section and its traceback in the receipt
        report[name] = {"verdict": FAIL, "error": traceback.format_exc()}
        print(report[name]["error"][-1500:], file=sys.stderr, flush=True)


class Cascade:
    """One independent prefix per attention layer, reused across four verification rows."""

    def __init__(self, m, prefix, layers, splits=8):
        import torch

        from selkie.dsl import SharedPrefixAttnTile

        from .cascade_attn import (
            emit_cascade_prefix_attn_source,
            lower_shared_prefix_attn_tile,
        )
        from .real_cuda import compile_kernels

        self.m, self.prefix = m, prefix
        tile = SharedPrefixAttnTile(
            "verification",
            shared_only=False,
            prefix_kv_splits=splits,
            suffix_mode="stream_grouped_cascade",
            kv_tile=64,
        )
        dims = {"n_heads": 32, "kv_heads": 8, "head_dim": 128}
        desc = lower_shared_prefix_attn_tile(
            tile,
            arch=ARCH,
            **dims,
            max_prefix_len=prefix,
            max_suffix_len=m,
            max_batch=1,
            max_verify_m=m,
        )
        src = emit_cascade_prefix_attn_source(
            ARCH,
            **dims,
            prefix_kv_splits=splits,
            q_macro=desc["q_macro"],
            kv_tile=desc["kv_tile"],
        )
        self.ops = desc["kernels"]
        self.launch = compile_kernels(src, tuple(k["name"] for k in self.ops))
        self.partial = torch.empty(desc["partial_shape"], device="cuda")
        self.cache = {
            layer: torch.randn(2, prefix, 8, 128, device="cuda", dtype=torch.bfloat16)
            for layer in layers
        }
        self.args = [
            torch.tensor(t, device="cuda", dtype=torch.int32)
            for t in ([prefix], [m], [(2 << i) - 1 for i in range(m)])
        ]

    def __call__(self, layer, q, k, v, baseline=False):
        import torch

        q = q.contiguous().bfloat16()
        out = torch.empty_like(q, dtype=torch.float32)
        for op in self.ops[2:] if baseline else self.ops[:2]:
            self.launch(
                op["name"],
                op["grid"],
                op["block"][0],
                q,
                *self.cache[layer],
                k.contiguous(),
                v.contiguous(),
                *self.args,
                self.partial,
                out,
                1,
                self.m,
                self.prefix,
                self.m,
                0,
            )
        return out


def cascade_parity(row, pool):
    import torch

    from .real_cuda import paired

    c = Cascade(4, 4096, [0])
    q, k, v = [
        torch.randn(4, h, 128, device="cuda", dtype=torch.bfloat16) for h in (32, 8, 8)
    ]
    keys, values = [
        torch.cat((a, b)).double().repeat_interleave(4, dim=1)
        for a, b in zip(c.cache[0], (k, v))
    ]
    scores = torch.einsum("mhd,thd->mht", q.double(), keys) / 128**0.5
    future = (
        torch.arange(4100, device="cuda")[None, :]
        > 4096 + torch.arange(4, device="cuda")[:, None]
    )
    scores.masked_fill_(future[:, None, :], -torch.inf)
    ref = torch.einsum("mht,thd->mhd", scores.softmax(-1), values)

    def run():
        return c(0, q, k, v)

    out = run()
    _, single, split = paired(lambda: c(0, q, k, v, True), run)
    row.update(
        prefix=4096,
        m=4,
        single_ms=single,
        cascade_ms=split,
        nonfinite_count=int((~torch.isfinite(out)).sum()),
        max_abs=float((out - ref).abs().max()),
    )
    torch.testing.assert_close(out.double(), ref, atol=1e-4, rtol=1e-4)


def make_weight(w):
    """IID codes and constant scales are permutation invariant in the physical layout."""
    import torch

    *rows, k = w.shape
    if w.codec == "bf16":
        x = torch.empty(w.shape, device="cuda", dtype=torch.bfloat16)
        return (x.fill_(1.0) if "norm" in w.name else x.normal_(0, 0.25 / k**0.5),)
    if (
        w.codec != "q4_g64"
        or k % 64
        or (len(rows) == 2 and (rows[-1] % 128 or k % 256))
    ):
        raise ValueError("unexpected physical weight layout")
    codes = torch.randint(256, (*rows, k // 2), dtype=torch.uint8, device="cuda")
    scale = torch.full(
        (*rows, k // 64), 0.08 / k**0.5, dtype=torch.float16, device="cuda"
    )
    return codes, scale, -7.5 * scale


def serving(report):
    import torch

    from selkie.models import llama3_8b, qwen3_30b_a3b, qwen4_35b_a3b, qwen4_mtp

    from . import open_decode as decode
    from .real_cuda import episode

    cases = [
        (llama3_8b(codec="q4_g64"), [(1, 0), (4, 0)]),
        (llama3_8b(codec="q4_g64", max_len=4100), [(4, 4096)]),
        (qwen4_mtp(), [(1, 0), (4, 0)]),
        (qwen4_35b_a3b(), [(1, 0), (4, 0)]),
        (qwen3_30b_a3b(), [(1, 0), (4, 0)]),
    ]
    for spec, variants in cases:
        for m, prefix in variants:
            key = f"{spec.name} m={m} P={prefix}"
            print(key, file=sys.stderr, flush=True)
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info()
            row = report[key] = dict(
                decode.inventory(spec),
                m=m,
                prefix=prefix,
                free_bytes=free,
                total_bytes=total,
                weights="synthetic",
                verdict=FAIL,
            )
            estimate = row["weight_bytes_full_native"] + prefix * 32 * 8 * 128 * 4
            row.update(
                estimate_bytes=estimate,
                reserve_bytes=3 << 30,
                fits_vram=estimate + (3 << 30) <= min(free, total, 32749125632),
            )
            if not row["fits_vram"]:
                row["error"] = "skipped_vram"
                continue
            try:
                torch.manual_seed(42)
                with torch.cuda.stream(torch.cuda.Stream()):
                    episode(row, decode.benchmark, spec, 100, capture=True)
                if prefix:
                    row.update(
                        scope="fixed chain to logits with two-pass prefix at every layer"
                    )
                if (
                    row["graph_leaked_bytes"]
                    or row["graph_verify_zero_u64"]
                    or row["recaptures"]
                ):
                    raise RuntimeError("graph lifecycle failure")
                row["verdict"] = PASS
            except Exception:  # noqa: BLE001 - only continue once the episode passed its wipe
                row["failure"] = traceback.format_exc()
                print(row["failure"][-1000:], file=sys.stderr, flush=True)
                if (
                    not row.get("safety_checked")
                    or row.get("leaked_bytes")
                    or row.get("verify_zero_u64")
                ):
                    return


def nvrtc(src, target="sm_103"):
    lib = ct.CDLL("libnvrtc.so.13")
    p = ct.c_void_p()
    if lib.nvrtcCreateProgram(ct.byref(p), src.encode(), b"test.cu", 0, None, None):
        raise RuntimeError("nvrtcCreateProgram")
    try:
        args = (ct.c_char_p * 2)(b"--std=c++17", f"-arch={target}".encode())
        rc = lib.nvrtcCompileProgram(p, len(args), args)
        field = (
            "ProgramLog" if rc else "PTX" if target.startswith("compute") else "CUBIN"
        )
        size = ct.c_size_t()
        if (
            getattr(lib, "nvrtcGet" + field + "Size")(p, ct.byref(size))
            or not size.value
        ):
            raise RuntimeError("NVRTC size failure")
        buf = ct.create_string_buffer(size.value)
        if getattr(lib, "nvrtcGet" + field)(p, buf):
            raise RuntimeError("NVRTC fetch failure")
        if rc:
            raise RuntimeError(f"NVRTC {rc} " + buf.value.decode()[-1000:])
        return buf.raw
    finally:
        lib.nvrtcDestroyProgram(ct.byref(p))


class TensorMap(ct.Structure):
    """Aligned by-value driver descriptor for a contiguous, K-major byte tile."""

    _fields_ = [("opaque", ct.c_uint64 * 16)]

    @classmethod
    def tiled(cls, cu, operand, box_bytes, box_rows):
        if operand.ndim != 2:
            raise ValueError("expected a two-dimensional TMA operand")
        pitch = operand.size(1) * operand.element_size()
        if (
            not operand.is_contiguous()
            or operand.data_ptr() % 16
            or box_bytes not in (64, 128)
            or box_rows not in (128, 256)
            or pitch % box_bytes
            or operand.size(0) % box_rows
        ):
            raise ValueError("invalid TMA tile or operand")
        # from_buffer pins the over-allocation for the lifetime of the map.
        data = ct.create_string_buffer(ct.sizeof(cls) + 127)
        desc = cls.from_buffer(data, -ct.addressof(data) % 128)
        encode = cu.cuTensorMapEncodeTiled
        p, i, u, q = ct.c_void_p, ct.c_int, ct.c_uint32, ct.c_uint64
        encode.argtypes = [p, i, u, p, p, p, p, p, i, i, i, i]
        encode.errcheck = cu.cuFuncGetAttribute.errcheck
        # UINT8 preserves packed NVFP4 and BF16 alike. No interleave, no OOB.
        encode(
            ct.byref(desc),
            0,
            2,
            operand.data_ptr(),
            (q * 2)(pitch, operand.size(0)),
            (q * 1)(pitch),
            (u * 2)(box_bytes, box_rows),
            (u * 2)(1, 1),
            0,
            3 if box_bytes == 128 else 2,
            0,
            0,
        )
        return desc


class Module:
    def __init__(self, data):
        from .probe_driver import driver

        self.cu = driver()
        self.handle = ct.c_void_p()
        self.cu.cuModuleLoadData(ct.byref(self.handle), ct.c_char_p(data))

    def kernel(self, name, grid, threads, *args, shared=0, map_tile=None):
        import torch

        f = ct.c_void_p()
        self.cu.cuModuleGetFunction(ct.byref(f), self.handle, name.encode())
        if shared:
            # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
            set_attribute = self.cu.cuFuncSetAttribute
            set_attribute.argtypes = [ct.c_void_p, ct.c_int, ct.c_int]
            set_attribute.errcheck = self.cu.cuFuncGetAttribute.errcheck
            set_attribute(f, 8, shared)
        values = []
        if map_tile is not None:
            box_bytes, width = map_tile
            values = [
                TensorMap.tiled(self.cu, args[0], box_bytes, 128),
                TensorMap.tiled(self.cu, args[1], box_bytes, width),
            ]
        values.extend(
            ct.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else ct.c_int(a)
            for a in args[len(values) :]
        )
        params = (ct.c_void_p * len(args))(*(ct.addressof(x) for x in values))
        stream = torch.cuda.current_stream().cuda_stream

        # Maps and raw pointers do not own their backing device allocations.
        # In particular, the packed scale buffers live across multiple calls.
        def launch(keep=(values, args)):
            self.cu.cuLaunchKernel(
                f, *grid, threads, 1, 1, shared, stream, params, None
            )

        return launch

    def close(self):
        import torch

        torch.cuda.synchronize()
        self.cu.cuModuleUnload(self.handle)


def measure(fn, repeats=10):
    import torch

    fn()
    # Queue a runway so that event intervals measure GPU work, even for short calls.
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    samples = []
    for _ in range(7):
        torch.cuda._sleep(1500000)
        start.record()
        for i in range(repeats):
            fn()
        end.record()
        end.synchronize()
        samples.append(1000 * start.elapsed_time(end) / repeats)
    return statistics.median(samples)


STREAM = r"""
extern "C" __global__ void stream4(const float4* a, const float4* b, float4* c, int n, int mode){
    float sum=0;
    for(int i=threadIdx.x+blockIdx.x*blockDim.x; i<n; i+=blockDim.x*gridDim.x){
        if(mode==0) {
            float4 v=a[i];
            sum+=(v.x+v.y)+(v.z+v.w);
        } else if(mode==1) c[i]=make_float4(i,i+1,i+2,i+3);
        else if(mode==2) c[i]=a[i];
        else {
            float4 x=a[i], y=b[i];
            c[i]=make_float4(x.x+2*y.x,x.y+2*y.y,x.z+2*y.z,x.w+2*y.w);
        }
    }
    if(mode==0) ((float*)c)[threadIdx.x+blockIdx.x*blockDim.x]=sum;
}
extern "C" __global__ void noop(){}
extern "C" __global__ void fma4(float4 *out, int loops) {
    unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    float4 v = out[i];
    #pragma unroll 16
    for(int j=0; j<loops; ++j) {
        v.x=fmaf(v.x,.999f,1.f);
        v.y=fmaf(v.y,.999f,2.f);
        v.z=fmaf(v.z,.999f,3.f);
        v.w=fmaf(v.w,.999f,4.f);
    }
    out[i]=v;
}
"""


def bandwidth(row, pool):
    import torch

    module = Module(nvrtc(STREAM))
    try:
        n = 128 << 20
        a, b = [torch.randn(n // 4, device="cuda") for _ in range(2)]
        c = torch.empty_like(a)

        def rate(size, mode, grid=18 * 16):
            fn = module.kernel("stream4", (grid, 1, 1), 256, a, b, c, size // 16, mode)
            return size * (1, 1, 2, 3)[mode] / (1000 * measure(fn, 16))

        row.update(
            bytes_per_vector=n,
            hbm_gbs={
                k: rate(n, i) for i, k in enumerate(("read", "write", "copy", "triad"))
            },
        )
        torch.testing.assert_close(c, a + 2 * b)
        row["l2_read_gbs_by_mib"] = {
            i: rate(i << 20, 0) for i in (2, 4, 8, 12, 14, 16, 24, 32, 64)
        }
        row["one_cta_gbs"] = rate(1 << 20, 0, 1)
        alu = module.kernel("fma4", (288, 1, 1), 256, c, 2048)
        row["alu_f32_tops"] = 288 * 256 * 2048 * 8 / measure(alu) / 1e6
        row["nonfinite_count"] = int((~c.isfinite()).sum())
        fn = module.kernel("noop", (1, 1, 1), 32)

        def graph(n):
            g = torch.cuda.CUDAGraph()
            # This capture has no tensor allocations. Keep it separate from the active pool.
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                for _ in range(n):
                    fn()
            us = measure(g.replay, 128)
            g.reset()
            return us

        one, many = graph(1), graph(129)
        row.update(
            graph_us=one,
            serial_drain_us=(many - one) / 128,
            graph_129_us=many,
            issue_us=measure(fn, 64),
        )
        event = torch.cuda.Event()
        row["event_us"] = measure(event.record, 64)
    finally:
        module.close()


PDL = r"""
#include <cuda_runtime.h>
#include <cuda.h>
__global__ void first(int* state){
    cudaTriggerProgrammaticLaunchCompletion();
    unsigned long long t=clock64();
    while(clock64()-t < 60000) {}
    state[0]=42;
}
__global__ void second(int* state){
    unsigned long long t=clock64();
    while(clock64()-t < 60000) {}
    cudaGridDependencySynchronize();
    state[1]=state[0]+1;
}
extern "C" int pair_run(cudaStream_t stream,int* state,int pdl){
    cudaLaunchConfig_t cfg{};
    cfg.gridDim=cfg.blockDim=dim3(1);
    cfg.stream=stream;
    cudaLaunchAttribute attr{};
    attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed=pdl;
    cfg.attrs=&attr;
    cfg.numAttrs=pdl;
    first<<<1,1,0,stream>>>(state);
    return cudaLaunchKernelEx(&cfg,second,state);
}
__global__ void tma(const __grid_constant__ CUtensorMap map, int *dst){
    __shared__ __align__(128) int x[32];
    __shared__ unsigned long long m;
    unsigned bar=__cvta_generic_to_shared(&m), buf=__cvta_generic_to_shared(x);
    asm volatile("mbarrier.init.shared.b64 [%0],1;"::"r"(bar):"memory");
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    asm volatile("cp.async.bulk.tensor.1d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {0}], [%2];"
                 ::"r"(buf),"l"(&map),"r"(bar):"memory");
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0],128;"::"r"(bar):"memory");
    asm volatile("{ .reg .pred p; L: mbarrier.try_wait.parity.shared.b64 p,[%0],0; @!p bra L; }"::"r"(bar):"memory");
    for(int i=0;i<32;i++) dst[i]=x[i];
}
extern "C" int tma_run(cudaStream_t stream,int* src,int* dst,void* encode){
    CUtensorMap map{};
    cuuint64_t dim=32, stride=128;
    cuuint32_t box=32, step=1;
    int rc=reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(encode)(&map,CU_TENSOR_MAP_DATA_TYPE_INT32,
        1,src,&dim,&stride,&box,&step,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if(rc) return rc;
    tma<<<1,1,0,stream>>>(map,dst);
    return cudaGetLastError();
}
"""


def dependencies(row, pool):
    import torch

    from .graph_runner import compile_cuda_library

    lib = compile_cuda_library(PDL, ARCH)
    stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
    src = torch.arange(32, device="cuda", dtype=torch.int32)
    out = torch.zeros_like(src)
    ptr = ct.c_void_p(out.data_ptr())
    rc = lib.tma_run(
        stream,
        ct.c_void_p(src.data_ptr()),
        ptr,
        ct.CDLL("libcuda.so.1").cuTensorMapEncodeTiled,
    )
    if rc or not torch.equal(out, src):
        raise RuntimeError(f"TMA mismatch status {rc}")
    row["tma_equal"] = True
    for pdl in (0, 1):

        def call(pdl=pdl):
            if lib.pair_run(stream, ptr, pdl):
                raise RuntimeError("PDL launch failure")

        out.zero_()
        row["pdl_us" if pdl else "serial_us"] = measure(call, 32)
        if out[1].item() != 43:
            raise RuntimeError("producer result missing")
    row.update(overlap_us=row["serial_us"] - row["pdl_us"], nonfinite_count=0)


TC = r"""
extern "C" __global__ void tc_probe(){
    __shared__ unsigned address;
    unsigned shared=__cvta_generic_to_shared(&address);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;"::"r"(shared):"memory");
    __syncwarp();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 32;"::"r"(address):"memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
}
"""


def compilers():
    import torch

    from .emit import emit_dense_bf16_kernel

    results = {}
    dense = (
        emit_dense_bf16_kernel(ARCH, 16, 8, 16, pdl_overlap=True)
        + r"""
extern "C" __global__ void copy_probe(const float* src, float* dst) {
    __shared__ __align__(16) float buf[32];
    if (threadIdx.x < 8) {
        int offset = 4*threadIdx.x;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
            "r"(unsigned(__cvta_generic_to_shared(buf+offset))), "l"(src+offset) : "memory");
        asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    }
    __syncthreads();
    dst[threadIdx.x] = buf[threadIdx.x];
}
"""
    )
    for name, src in [("tc_probe", TC), ("selkie_dense_bf16", dense)]:
        Path("test.cu").write_text(src)
        for target in ("sm_103", "sm_103a", "compute_103", "sm_100a"):
            for tool in ("nvrtc", "nvcc"):
                row = results[f"{name} {tool} {target}"] = {}
                try:
                    if tool == "nvrtc":
                        data = nvrtc(src, target)
                    else:
                        opt = "--ptx" if target.startswith("compute") else "--cubin"
                        row.update(
                            command(
                                [
                                    "nvcc",
                                    "-std=c++17",
                                    opt,
                                    "-arch=" + target,
                                    "test.cu",
                                    "-o",
                                    "test.bin",
                                ]
                            )
                        )
                        if row["rc"]:
                            continue
                        data = Path("test.bin").read_bytes() + b"\0"
                    row["compiled_bytes"] = len(data)
                    mod = Module(data)
                    try:
                        if name == "tc_probe":
                            mod.kernel(name, (1, 1, 1), 32)()
                        else:
                            a = torch.ones(
                                (16, 16), device="cuda", dtype=torch.bfloat16
                            )
                            y = torch.zeros((16, 8), device="cuda")
                            mod.kernel(name, (1, 1, 1), 32, a, a, y)()
                            torch.testing.assert_close(y, torch.full_like(y, 16))
                            z = torch.zeros(32, device="cuda")
                            mod.kernel("copy_probe", (1, 1, 1), 32, y, z)()
                            torch.testing.assert_close(z, y.flatten()[:32])
                            row["instructions"] = [
                                "mma.sync",
                                "cp.async",
                                "griddepcontrol",
                            ]
                            z.zero_()
                            a.zero_()
                            y.zero_()
                        torch.cuda.synchronize()
                        row["ran"] = True
                    finally:
                        mod.close()
                except (RuntimeError, OSError, AssertionError) as exc:
                    row["error"] = str(exc)[-900:]
    required = [
        f"{name} {tool} {target}"
        for tool in ("nvcc", "nvrtc")
        for name, target in (
            ("tc_probe", "sm_103a"),
            ("selkie_dense_bf16", "sm_103"),
            ("selkie_dense_bf16", "compute_103"),
        )
    ]
    if not all(results[k].get("ran") for k in required):
        results["verdict"] = FAIL
    return results


FP4 = r"""
extern "C" __global__ void selkie_dense_nvfp4(const unsigned char *a, const unsigned char *b,
        const unsigned char *sa, const unsigned char *sb, float *out, int n){
    int i=blockIdx.y*16+threadIdx.x/16, j=blockIdx.x*16+threadIdx.x%16;
    float acc=0;
    for(int t=0;t<n/16;t++){
        int u=i*(n/16)+t, v=j*(n/16)+t;
        float x[16];
        #pragma unroll
        for(int k=0;k<16;k++)
            x[k]=lop3_prmt_e2m1_decode(a[8*u+k/2]>>(4*(k%2)));
        acc+=nvfp4_dot16_f32(x,(const unsigned*)(b+8*v),sb[v],2688.f)*unpack_e4m3fn_to_f32(sa[u]);
    }
    out[i*n+j]=acc;
}
"""


def operands(codec, n):
    import torch

    if codec == "nvfp4":
        levels = torch.tensor(
            [
                0.0,
                0.5,
                1.0,
                1.5,
                2.0,
                3.0,
                4.0,
                6.0,
                -0.0,
                -0.5,
                -1.0,
                -1.5,
                -2.0,
                -3.0,
                -4.0,
                -6.0,
            ],
            device="cuda",
        )

        def make():
            codes = torch.randint(16, (n, n), device="cuda", dtype=torch.uint8)
            packed = codes[:, ::2] | (codes[:, 1::2] << 4)
            scales = (
                torch.randint(1, 5, (n, n // 16), device="cuda")
                .float()
                .mul_(0.25)
                .to(torch.float8_e4m3fn)
            )
            decoded = levels[codes.long()] * scales.float().repeat_interleave(16, dim=1)
            return packed, scales, decoded

        a, sa, x = make()
        b, sb, y = make()
        return (a, b, sa, sb), x, y
    dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp8": torch.float8_e4m3fn,
        "w8a8": torch.int8,
    }[codec]
    x, y = [torch.randint(-8, 9, (n, n), device="cuda").to(dtype) for _ in range(2)]
    return (x, y), x.float(), y.float()


def reference(codec, tensors):
    import torch

    a, b = tensors[:2]
    if codec == "w8a8":
        return lambda: torch._int_mm(a, b.T)
    if codec in ("bf16", "fp16"):
        return lambda: torch.mm(a, b.T)
    if codec == "fp8":
        sa = sb = torch.ones(1, device="cuda")
    else:
        a, b = [t.view(torch.float4_e2m1fn_x2) for t in tensors[:2]]
        sa, sb = [
            t.view(t.size(0) // 128, 4, 32, -1, 4)
            .permute(0, 3, 2, 1, 4)
            .contiguous()
            .flatten()
            for t in tensors[2:]
        ]
    return lambda: torch._scaled_mm(
        a, b.T, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16
    )


def gemm(row, pool, codec):
    import torch

    from . import emit

    n = 512
    torch.manual_seed(53)
    args, x, y = operands(codec, n)
    ref = x.double() @ y.double().T
    if codec == "nvfp4":
        source, grid, block = emit._source(ARCH, False, FP4), (n // 16, n // 16, 1), 256
    else:
        source = getattr(emit, "emit_dense_" + codec + "_kernel")(ARCH, n, n, n)
        grid, block = (n // 8, n // 16, 1), 32
    mod = Module(nvrtc(source))
    try:
        out = torch.empty(
            (n, n),
            dtype=torch.int32 if codec == "w8a8" else torch.float32,
            device="cuda",
        )
        fn = mod.kernel(
            "selkie_dense_" + codec,
            grid,
            block,
            *args,
            out,
            *([n] if codec == "nvfp4" else []),
        )
        us = measure(fn, 4)
        row.update(
            native_n=n,
            native_us=us,
            native_tops=2 * n**3 / us / 1e6,
            implementation="E2M1 unpack and FMA" if codec == "nvfp4" else "mma.sync",
            max_abs_fp64=float((out - ref).abs().max()),
            nonfinite_count=int((~out.isfinite()).sum()),
        )
        torch.testing.assert_close(out.double(), ref, atol=1e-4, rtol=1e-5)
    finally:
        mod.close()
    try:
        run = reference(codec, args)
        alt = run()
    except (RuntimeError, AttributeError, NotImplementedError) as exc:
        row["reference_error"] = str(exc)
        row["verdict"] = FAIL
        return
    row["reference_max_abs_fp64"] = float((alt - ref).abs().max())
    row["max_abs_vs_reference_at_output_dtype"] = float(
        (out.to(alt.dtype).double() - alt.double()).abs().max()
    )
    row["matched_reference_tops"] = 2 * n**3 / measure(run, 32) / 1e6
    torch.testing.assert_close(
        alt.double(), ref.to(alt.dtype).double(), atol=0.02, rtol=0.01
    )
    size = 4096
    large, _, _ = operands(codec, size)
    run = reference(codec, large)
    us = measure(run, 16)
    row.update(reference_n=size, reference_us=us, reference_tops=2 * size**3 / us / 1e6)
    if codec == "w8a8":
        a, b = large
        contiguous = b.T.contiguous()
        torch.testing.assert_close(torch._int_mm(a, contiguous), run())
        row["contiguous_rhs_tops"] = (
            2 * size**3 / measure(lambda: torch._int_mm(a, contiguous), 8) / 1e6
        )


def soak():
    import numpy as np

    from selkie.dsl import WorkWindow

    from . import open_causal as causal
    from .graph_runner import (
        CudaGraphSession,
        LiveCudaGraphDriver,
        build_causal_zero_fill_plan,
        compile_cuda_library,
    )

    lib = compile_cuda_library(causal.emit_causal_zero_fill_kernels(ARCH), ARCH)
    lib.selkie_causal_kernel_address.argtypes = [ct.c_int]
    lib.selkie_causal_kernel_address.restype = ct.c_void_p
    plan = build_causal_zero_fill_plan(
        WorkWindow("rows", 1, 7, 0x52), arch=ARCH, bucket_m=8, row_bytes=64
    )
    node = plan.nodes[1]
    src = np.arange(512, dtype=np.uint8).reshape(8, 64)
    dst = np.full_like(src, 0xA5)
    bind = causal._causal_binding(lib, node, node.causal_guard.zero_fill_reference(src))
    times = []
    with CudaGraphSession(
        plan,
        driver=LiveCudaGraphDriver(ARCH),
        kernel_bindings={node.op_id: bind},
        episode_buffers={node.src_slot: src, node.dst_slot: dst},
    ) as session:
        for i in range(200):
            r = session.launch_round(
                causal._controls(plan, i + 1), staging_offset=256 * (i // 50)
            )
            if (
                r.is_topology_only
                or r.recaptures
                or r.exec_updates != i // 50
                or not bind.reference_check(node, session)
            ):
                raise RuntimeError("invalid live replay")
            times.append(r.gpu_us)
    wipe = session.wipe_receipt
    if not wipe.passed or wipe.leaked_bytes or wipe.verify_zero_status:
        raise RuntimeError("incomplete graph wipe")
    return {
        "rounds": len(times),
        "recaptures": session.recaptures,
        "exec_updates": session.exec_updates,
        "median_us": statistics.median(times),
        "verify_zero_u64": wipe.verify_zero_status,
        "leaked_bytes": wipe.leaked_bytes,
        "wiped_bytes": wipe.wiped_bytes,
    }


def isolated(fn, *args):
    import torch

    from .real_cuda import episode

    row = {}
    with torch.cuda.stream(torch.cuda.Stream()):
        episode(row, fn, *args)
    return row


def kernels(report):
    from . import cert_parity, open_causal

    section(report, "compilers", compilers)
    section(report, "bandwidth", isolated, bandwidth)
    section(report, "dependencies", isolated, dependencies)
    for codec in ("bf16", "fp16", "fp8", "w8a8", "nvfp4"):
        section(report, codec, isolated, gemm, codec)
    section(report, "parity", cert_parity.bundle_parity, ARCH)
    section(report, "causal_slice_lower", open_causal._causal, ARCH, True)
    section(report, "graph_soak", soak)
    section(report, "cascade", isolated, cascade_parity)


def main(mode):
    if Path.cwd().parent != Path("/dev/shm") or not Path.cwd().name.startswith(
        "selkie_b300_"
    ):
        raise RuntimeError("use the RAM stager")
    if mode in ("tick", "cupti"):
        return profiler_kernel(mode == "cupti")
    report = {}
    section(report, "hardware", hardware)
    if report["hardware"]["verdict"] == PASS:
        if mode in ("all", "probe"):
            section(report, "profilers", profilers)
        if mode in ("all", "kernels"):
            kernels(report)
        if mode in ("all", "serving"):
            serving(report)
    report["verdict"] = (
        PASS if all(r["verdict"] == PASS for r in report.values()) else FAIL
    )
    print(json.dumps(report, allow_nan=False, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
