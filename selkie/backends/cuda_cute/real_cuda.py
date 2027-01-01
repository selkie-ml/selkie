"""Local-only CUDA utilities. Each experiment owns a private allocator pool."""
import ctypes as ct
from functools import lru_cache
import gc
from contextlib import ExitStack, nullcontext
import statistics
import traceback

from .graph_runner import compile_cuda_library

DEFAULT_ARCH = "sm89"


@lru_cache(maxsize=48)
def compile_kernels(source, names, *, arch=DEFAULT_ARCH):
    """Bind the emitted globals directly. No temporary compiler files outside tmpfs."""
    cases = ''.join(f'case {i}: f=(const void*){name}; break;\n' for i, name in enumerate(names))
    host = """
#include <cuda_runtime.h>
extern "C" int launch_real(int index, int x, int y, int z, int threads,
                           cudaStream_t stream, void** args) {
    const void* f=nullptr;
    switch(index) {
""" + cases + """
    default: return cudaErrorInvalidValue;
    }
    return cudaLaunchKernel(f,dim3(x,y,z),dim3(threads),args,0,stream);
}
"""
    lib = compile_cuda_library(source + host, arch)
    lib.launch_real.argtypes = [ct.c_int]*5 + [ct.c_void_p, ct.POINTER(ct.c_void_p)]

    def bind(name, grid, threads, *args):
        import torch
        def pack(a):
            if isinstance(a, torch.Tensor):
                if not a.is_cuda or not a.is_contiguous():
                    raise ValueError(f"{name} expects contiguous CUDA storage")
                return ct.c_void_p(a.data_ptr())
            if a is None:
                return ct.c_void_p()
            if isinstance(a, float):
                return ct.c_float(a)
            if isinstance(a, int):
                return ct.c_int(a)
            return a
        values = [pack(x) for x in args]
        params = (ct.c_void_p * len(args))(*(ct.addressof(x) for x in values))
        dims = (grid,) if isinstance(grid, int) else grid
        call = (names.index(name), *dims, *([1]*(3-len(dims))), threads,
                torch.cuda.current_stream().cuda_stream, params)
        def submit(keepalive=(args,values)):
            code = lib.launch_real(*call)
            if code:
                raise RuntimeError(f"{name} CUDA launch error {code}")
        return submit

    def launch(*args):
        bind(*args)()
    launch.bind = bind
    return launch


_WIPE = """
#include <cuda_runtime.h>
extern "C" __global__ void verify_zero_u64(const unsigned long long* x,
                                           size_t count, unsigned* bad) {
    unsigned long long bits=0;
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=gridDim.x*blockDim.x)
        bits |= x[i];
    if(bits) atomicOr(bad,1u);
}
"""


def _scrub(pool, launch):
    """Include freed scratch and graph intermediates, not just returned tensors."""
    import torch
    from .probe_driver import driver
    torch.cuda.synchronize()
    gc.collect()
    segments = pool.snapshot()
    if not segments:
        raise RuntimeError("empty episode allocator snapshot")
    cu = driver(wipe_only=True)
    status = torch.zeros(1, device='cuda', dtype=torch.int32)
    stream = torch.cuda.current_stream().cuda_stream
    for s in segments:
        if (s["device"] != torch.cuda.current_device() or s["total_size"] % 8
                or tuple(s["segment_pool_id"]) != pool.id):
            raise RuntimeError("invalid pool segment")
    for s in segments:
        cu.cuMemsetD8Async(s["address"], 0, s["total_size"], stream)
    for s in segments:
        launch("verify_zero_u64", 512, 256, ct.c_void_p(s["address"]),
               ct.c_size_t(s["total_size"]//8), status)
    active = [b for s in segments for b in s['blocks'] if b['state'] != 'inactive']
    return dict(verify_zero_u64=int(status.item()), wiped_bytes=sum(s["total_size"] for s in segments),
                allocation_count=len(active), leaked_bytes=sum(b["size"] for b in active),
                residency_detached=not active)


def episode(row, fn, *args, capture=False):
    """No tensors escape fn. Measure live allocations before releasing the scrubbed pool."""
    import torch
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    launch = compile_kernels(_WIPE, ('verify_zero_u64',))
    pool = torch.cuda.MemPool()
    row["safety_checked"] = False
    try:
        with (nullcontext() if capture else torch.cuda.use_mem_pool(pool)), torch.autograd.set_multithreading_enabled(False):
            fn(row, pool, *args)
    except Exception as exc:
        row["error"] = traceback.format_exc()
        # Exceptions retained by the autograd engine can root the whole tape.
        while exc is not None and exc.__traceback__ is not None:
            traceback.clear_frames(exc.__traceback__)
            exc.__traceback__ = None
            exc = exc.__cause__ or exc.__context__
    finally:
        row["nonfinite_checked"] = "nonfinite_count" in row
        row.setdefault("nonfinite_count", 0)
        row["peak_vram_mib"] = torch.cuda.max_memory_allocated() / 2**20
        torch.cuda.synchronize()
        if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
            torch._C._cuda_clearCublasWorkspaces()
        gc.collect()
        row.update(_scrub(pool, launch))
        pool_id = pool.id
        del pool
        gc.collect()
        torch.cuda.empty_cache()
        remaining = [s for s in torch.cuda.memory_snapshot() if tuple(s["segment_pool_id"]) == pool_id]
        row["residency_detached"] &= not remaining
        row["leaked_bytes"] = max(row["leaked_bytes"],sum(s["total_size"] for s in remaining))
        row["safety_checked"] = True
    if row.get("error"):
        raise RuntimeError(row["error"])
    if (row["verify_zero_u64"] or row["allocation_count"] or row["leaked_bytes"]
            or not row["residency_detached"] or not row["nonfinite_checked"] or row["nonfinite_count"]):
        raise RuntimeError("episode finite or wipe gate failed")


def reject_tensor_dispatch(row):
    """Guard driver replay after cold capture, outside the event interval."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class ReplayGuard(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            row["torch_ops_in_timed_step"] += 1
            raise RuntimeError(f"unexpected tensor operation during CUDA replay: {func}")

    row.setdefault("torch_ops_in_timed_step",0)
    row["replay_guard"] = "reject tensor dispatch"
    return ReplayGuard()


def timed(fn):
    import torch
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)


def paired(a, b, repeats=3):
    a()
    b()
    trials = [[timed(fn) for fn in (a, b, b, a)] for _ in range(repeats)]
    return trials, *(statistics.median(t[i] for t in trials for i in indices)
                     for indices in ((0, 3), (1, 2)))


def errors(actual, reference):
    import torch
    delta = (actual.float() - reference.float()).abs()
    nf = int((~torch.isfinite(delta)).sum().item())
    if nf:
        return dict(nonfinite_count=nf, max_abs_err=None, max_rel_err=None)
    return dict(nonfinite_count=0, max_abs_err=delta.max().item(),
                max_rel_err=(delta/reference.float().abs().clamp_min(1e-8)).max().item())


def profile_call(row, fn, *, native_timing=False):
    """Collect CUPTI activities on a separate, untimed iteration."""
    import torch
    if not row.get("cupti_requested"):
        return
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            elapsed = fn()[0] if native_timing else timed(fn)
        kernels = {}
        for e in prof.events():
            if e.device_type == torch.autograd.DeviceType.CUDA:
                kernels[e.name] = kernels.get(e.name, 0.) + e.device_time_total
        row["cupti_gpu_us"] = dict(sorted(kernels.items(), key=lambda p: -p[1])[:15])
        row["cupti_total_gpu_us"] = sum(kernels.values())
        gemm = sum(us for name,us in kernels.items() if any(
            prefix+op in name for prefix in ('selkie_train_','expert_') for op in ('fwd','dx','dw')))
        if gemm:
            row["cupti_native_gemm_us"] = gemm
        row["profile_elapsed_ms"] = elapsed
        if kernels:
            row["profile_gap_pct_of_gpu"] = 100*(1000*elapsed/sum(kernels.values())-1)
    except Exception:
        row["cupti_error"] = traceback.format_exc()


def split16_residual_bound(x: float) -> float:
    """Bound |x - hi - lo| for a finite FP32 lane with gradual underflow.

    The first subtraction is exact by Sterbenz's lemma or trivially when
    hi is zero. Two normal BF16 roundings cost at most (2^-8)^2 |x|. Below
    normal range the final rounding costs at most half a BF16 quantum.
    """
    magnitude = abs(float(x))
    if not magnitude < float.fromhex("0x1.ffp127"):
        raise ValueError("split16 requires a finite BF16 high part")
    return max(magnitude * 2.0**-16, 2.0**-134)


# Shared by the standalone BF16 contractions. A and C fragments are
# ordered by K/N half, then by M half. Pairs pack low column first.
BF16_MMA = r"""
__device__ __forceinline__ void copy16(void *dst,const void *src,bool live) {
    unsigned addr=__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(addr),"l"(src),"r"(live ? 16 : 0) : "memory");
}
__device__ __forceinline__ unsigned pair16(float x,float y) {
    unsigned p;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(p) : "f"(y),"f"(x));
    return p;
}
// Two-term approximation per lane. See split16_residual_bound for the
// discarded residual before the two separate MMA accumulations.
__device__ __forceinline__ void split16(float x,float y,unsigned& hi,unsigned& lo) {
    hi=pair16(x,y);
    lo=pair16(x-__uint_as_float(hi<<16),y-__uint_as_float(hi&0xffff0000u));
}
__device__ __forceinline__ void trans16(const void *src,unsigned *b) {
    unsigned addr=__cvta_generic_to_shared(src);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b[0]),"=r"(b[1]) : "r"(addr));
}
__device__ __forceinline__ void mma16(float *c,const unsigned *a,const unsigned *b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
                 : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
"""
