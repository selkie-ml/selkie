"""CUDA shared-memory exchanges and a cooperative resident-grid adapter."""
from __future__ import annotations

from dataclasses import dataclass
from math import prod

SM89_MAX_SMEM_BYTES = 49_152
SM103_MAX_SMEM_BYTES = 231_424
SM103_TMEM_COLS = 512
SM103_MIG_MAX_SMS = 18
MIN_OCCUPANCY_BLOCKS_PER_SM = 2
SM89_L2_BYTES = 50_331_648
SM89_L2_FRAC = 0.5
SM89_PERSISTENT_B_STAR_MAX = 3

Dims = int | tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class CudaIslandDescriptor:
    tier: int = 1
    arch: str = "sm89"
    name: str = "local_union"
    grid: Dims = (88, 1, 1)
    threads: Dims = (128, 1, 1)
    static_smem_bytes: int = 512
    dynamic_smem_bytes: int = 0
    regs_per_thread: int = 0
    tmem_cols: int = 0
    spill_store_bytes: int = 0
    spill_load_bytes: int = 0
    active_blocks_per_sm: int = 2
    local_barriers: int = 3
    device_barriers: int = 0
    cooperative_launch: bool = False
    batch: int = 1
    weight_bytes: int = 0
    other_live_l2_bytes: int = 0
    l2_bytes: int = SM89_L2_BYTES
    n_sms: int = 58
    has_pdl: bool = False
    certified_binary: bool = False


@dataclass(frozen=True, slots=True)
class CooperativeLaunchSpec:
    kernel_name: str
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    smem_bytes: int
    occupancy_api: str
    launch_api: str
    generation_counter_bytes: int
    active_blocks_per_sm: int
    max_resident_ctas: int


def _dims(shape: Dims) -> tuple[int, int, int]:
    return (shape, 1, 1) if isinstance(shape, int) else shape


def validate_cuda_island(desc: CudaIslandDescriptor, *,
                         allow_measured_b2_b3_probe: bool = False) -> tuple[bool, str]:
    if desc.tier not in (1, 3) or desc.arch not in ("sm89", "sm90", "sm100", "sm103"):
        return False, "UNSUPPORTED_ISLAND"
    if not desc.name.isascii() or not desc.name.isidentifier():
        return False, "INVALID_KERNEL_NAME"
    if desc.spill_store_bytes or desc.spill_load_bytes:
        return False, "SPILL"
    if desc.active_blocks_per_sm < MIN_OCCUPANCY_BLOCKS_PER_SM:
        return False, "OCCUPANCY"
    if min(desc.static_smem_bytes, desc.dynamic_smem_bytes, desc.tmem_cols, desc.weight_bytes,
           desc.other_live_l2_bytes, desc.regs_per_thread, desc.local_barriers, desc.device_barriers) < 0:
        return False, "INVALID_RESOURCE"
    grid, block = _dims(desc.grid), _dims(desc.threads)
    if len(block) != 3 or min(block) < 1 or prod(block) > 1024 or desc.batch < 1:
        return False, "INVALID_GEOMETRY"
    large = desc.arch in ("sm100", "sm103")
    if desc.static_smem_bytes + desc.dynamic_smem_bytes > (SM103_MAX_SMEM_BYTES if large else SM89_MAX_SMEM_BYTES):
        return False, "SMEM_CAP_EXCEEDED"
    if desc.tmem_cols > (SM103_TMEM_COLS if large else 0):
        return False, "TMEM_CAP_EXCEEDED"
    if desc.tier == 3:
        if desc.arch == "sm103" and desc.n_sms <= SM103_MIG_MAX_SMS:
            return False, "SM103_SMALL_MIG"
        if desc.cooperative_launch is not True:
            return False, "NO_COOPERATIVE_LAUNCH"
        if desc.certified_binary is not True:
            return False, "UNCERTIFIED_BINARY"
        if desc.l2_bytes <= 0 or desc.weight_bytes > desc.l2_bytes // 2:
            return False, "WEIGHTS_EXCEED_L2"
        if desc.weight_bytes + desc.other_live_l2_bytes > desc.l2_bytes:
            return False, "LIVE_SET_EXCEEDS_L2"
        if desc.arch == "sm89":
            if desc.batch > SM89_PERSISTENT_B_STAR_MAX:
                return False, "SM89_BATCH_CROSSOVER"
            if desc.batch > 1 and not allow_measured_b2_b3_probe:
                return False, "SM89_BATCH_NOT_CERTIFIED"
        if len(grid) != 3 or min(grid) < 1 or prod(grid) > desc.n_sms * desc.active_blocks_per_sm:
            return False, "GRID_EXCEEDS_RESIDENCY"
    elif len(grid) != 3 or min(grid) < 1 or desc.device_barriers:
        return False, "INVALID_LOCAL_ISLAND"
    return True, "OK"


def emit_cuda_tier1_cu(desc: CudaIslandDescriptor, *, warp_skew_debug: bool = False) -> str:
    ok, reason = validate_cuda_island(desc)
    if not ok or desc.tier != 1:
        raise ValueError(reason if not ok else "expected Tier 1")
    width = prod(_dims(desc.threads))
    if desc.static_smem_bytes >= width * 4:
        scratch = f"__shared__ unsigned tile[{desc.static_smem_bytes // 4}];"
    elif desc.dynamic_smem_bytes >= width * 4:
        scratch = "extern __shared__ unsigned tile[];"
    else:
        raise ValueError("insufficient shared memory")
    delay = "if (lane < 32) __nanosleep(512);" if warp_skew_debug else ""
    return f"""#include <cuda_runtime.h>
extern "C" __global__ void {desc.name}(const unsigned *input, unsigned *output, unsigned count) {{
    {scratch}
    unsigned lane = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    unsigned block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    unsigned i = block * {width}u + lane, peer = (lane + 1) % {width}u;
    tile[lane] = i < count ? input[i] : 0u;
    __syncthreads(); // RAW
    {delay}
    unsigned value = tile[peer];
    __syncthreads(); // WAR
    tile[lane] = value;
    __syncthreads(); // RAW
    if (i < count) output[i] = tile[peer];
}}
"""


def emit_cuda_sm89_coop_barrier_cu(desc: CudaIslandDescriptor) -> tuple[str, CooperativeLaunchSpec]:
    """Use two zero-initialized 64-bit words per grid, arrivals and generation."""
    ok, reason = validate_cuda_island(desc)
    if not ok or desc.tier != 3 or desc.arch != "sm89":
        raise ValueError(reason if not ok else "expected cooperative sm89 Tier 3")
    if desc.device_barriers < 1:
        raise ValueError("cooperative grid barrier requires at least one device barrier")
    grid, block = _dims(desc.grid), _dims(desc.threads)
    spec = CooperativeLaunchSpec(desc.name, grid, block, desc.dynamic_smem_bytes,
                                 "cuOccupancyMaxActiveBlocksPerMultiprocessor",
                                 "cuLaunchCooperativeKernel", 8, desc.active_blocks_per_sm,
                                 desc.n_sms * desc.active_blocks_per_sm)
    return f"""#include <cuda_runtime.h>
#include <cuda/atomic>
using Counter = unsigned long long;
__device__ inline Counter acquire_generation(Counter *generation) {{
    Counter g;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(g) : "l"(generation) : "memory");
    return g;
}}
__device__ inline void grid_barrier(Counter *arrivals, Counter *generation, unsigned lane) {{
    __syncthreads();
    if (lane == 0) {{
        Counter next = acquire_generation(generation) + 1;
        // Release and acquire fences surround the relaxed atomic RMW.
        cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_device);
        Counter ticket = atomicAdd(arrivals, 1ULL) + 1;
        cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_device);
        if (ticket % {prod(grid)}ULL == 0)
            asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(generation), "l"(next) : "memory");
        else
            while (acquire_generation(generation) < next) __nanosleep(64);
    }}
    __syncthreads();
}}
extern "C" __global__ void {desc.name}(const unsigned *input, unsigned *payload, unsigned *output,
                                      Counter *arrivals, Counter *generation) {{
    unsigned lane = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    unsigned block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    unsigned i = block * {prod(block)}u + lane;
    payload[i] = input[i];
    grid_barrier(arrivals, generation, lane);
    output[i] = payload[(i + {prod(block)}u) % {prod(grid) * prod(block)}u];
}}
""", spec


def probe_cuda_available() -> bool:
    import ctypes as ct

    try:
        driver = ct.CDLL("libcuda.so.1")
        driver.cuInit.argtypes = [ct.c_uint]
        if driver.cuInit(0) != 0:
            return False
        count = ct.c_int()
        driver.cuDeviceGetCount.argtypes = [ct.POINTER(ct.c_int)]
        return driver.cuDeviceGetCount(ct.byref(count)) == 0 and count.value > 0
    except (OSError, RuntimeError, AttributeError, ct.ArgumentError):
        return False
