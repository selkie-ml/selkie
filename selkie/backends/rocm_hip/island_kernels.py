"""gfx942 local exchanges, persistent admission and a diagnostic coherency probe."""
from __future__ import annotations

from dataclasses import dataclass
from math import prod

GFX942_MAX_LDS_BYTES = 32_768  # Safe min_occ=2 LDS cap (Gate R 1.53x cliff at 48-64 KiB)
GFX942_XCD_COUNT = 8
GFX942_CUS_PER_XCD = 38
GFX942_TOTAL_CUS = 304
MIN_OCCUPANCY_BLOCKS_PER_CU = 2
Dims = int | tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class HipIslandDescriptor:
    tier: int = 1
    name: str = "local_union"
    grid: Dims = (32, 1, 1)
    threads: Dims = (128, 1, 1)
    static_lds_bytes: int = 512
    dynamic_lds_bytes: int = 0
    vgprs_per_thread: int = 0
    spill_bytes: int = 0
    active_blocks_per_cu: int = 2
    local_barriers: int = 3
    crosses_xcd: bool = False
    has_coherent_plain_device_io: bool = False
    has_device_acq_rel: bool = False
    cross_xcd_certified: bool = False
    progress_certified: bool = False
    cooperative_launch: bool = False
    emit_waitcnt: bool = True
    certified: bool = False


@dataclass(frozen=True, slots=True)
class HipGateRProbeSpec:
    generations: int
    payload_words: int
    ctas_per_xcd: int
    grid: tuple[int, int, int]
    threads: tuple[int, int, int] = (128, 1, 1)
    watchdog_ms: int = 25
    certified: bool = False
    cross_xcd_certified: bool = False


def _size(shape: Dims) -> int:
    dims = (shape, 1, 1) if isinstance(shape, int) else shape
    return prod(dims) if len(dims) == 3 and min(dims) > 0 else 0


def validate_hip_island(desc: HipIslandDescriptor, *, n_cus: int = GFX942_TOTAL_CUS) -> tuple[bool, str]:
    if desc.tier not in (1, 3) or not 1 <= _size(desc.threads) <= 1024:
        return False, "INVALID_GEOMETRY"
    if not desc.name.isascii() or not desc.name.isidentifier():
        return False, "INVALID_KERNEL_NAME"
    if min(desc.static_lds_bytes, desc.dynamic_lds_bytes, desc.vgprs_per_thread, desc.local_barriers) < 0:
        return False, "INVALID_RESOURCE"
    if desc.static_lds_bytes + desc.dynamic_lds_bytes > GFX942_MAX_LDS_BYTES:
        return False, "GFX942_LDS_CAP_EXCEEDED"
    if desc.spill_bytes:
        return False, "HIP_SPILL_DISALLOWED"
    if desc.active_blocks_per_cu < MIN_OCCUPANCY_BLOCKS_PER_CU:
        return False, "HIP_OCCUPANCY"
    if desc.tier == 3:
        for ok, reason in (
            (desc.certified, "HIP_UNCERTIFIED"),
            (desc.has_coherent_plain_device_io, "HIP_PLAIN_IO_UNCERTIFIED"),
            (desc.has_device_acq_rel, "HIP_MISSING_ACQ_REL"),
            (desc.progress_certified, "HIP_PROGRESS_UNCERTIFIED"),
            (desc.cooperative_launch, "NO_COOPERATIVE_LAUNCH"),
            (not desc.crosses_xcd or desc.cross_xcd_certified, "HIP_CROSS_XCD_UNCERTIFIED"),
        ):
            if ok is not True:
                return False, reason
        capacity = GFX942_TOTAL_CUS if desc.crosses_xcd else GFX942_CUS_PER_XCD
        if not 1 <= _size(desc.grid) <= min(capacity, n_cus) * desc.active_blocks_per_cu:
            return False, "GRID_EXCEEDS_RESIDENCY"
    elif not _size(desc.grid):
        return False, "INVALID_GEOMETRY"
    return True, "OK"


def emit_hip_tier1_cpp(desc: HipIslandDescriptor, *, warp_skew_debug: bool = False) -> str:
    ok, reason = validate_hip_island(desc)
    if not ok or desc.tier != 1:
        raise ValueError(reason if not ok else "expected Tier 1")
    width = _size(desc.threads)
    if desc.static_lds_bytes >= 4 * width:
        scratch = f"__shared__ unsigned tile[{desc.static_lds_bytes // 4}];"
    elif desc.dynamic_lds_bytes >= 4 * width:
        scratch = "extern __shared__ unsigned tile[];"
    else:
        raise ValueError("insufficient LDS")
    drain = '__asm__ __volatile__("s_waitcnt vmcnt(0)" ::: "memory");' if desc.emit_waitcnt else ""
    delay = 'if (lane < 64) __asm__ __volatile__("s_sleep 8");' if warp_skew_debug else ""
    return f"""#include <hip/hip_runtime.h>
extern "C" __global__ void {desc.name}(const unsigned *input, unsigned *output, unsigned count) {{
    {scratch}
    unsigned lane = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    unsigned group = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    unsigned i = group * {width}u + lane, peer = (lane + 1) % {width}u;
    tile[lane] = i < count ? input[i] : 0u;
    {drain}
    __syncthreads(); // RAW
    {delay}
    unsigned value = tile[peer];
    __syncthreads(); // WAR
    tile[lane] = value;
    __syncthreads(); // RAW
    if (i < count) output[i] = tile[peer];
}}
"""


def build_gate_r_coherency_probe(generations: int = 256, payload_words: int = 1024,
                                 ctas_per_xcd: int = 2) -> tuple[HipGateRProbeSpec, str]:
    """Probe every directed CTA pair. Require independent placement evidence.

    Launch cooperatively with zeroed counters, timeouts and mismatch matrix.
    Convert the watchdog duration to shader ticks using the measured clock.
    """
    blocks = GFX942_XCD_COUNT * ctas_per_xcd
    if (min(generations, payload_words, ctas_per_xcd) < 1 or generations >= 2**32 - 1
            or blocks * payload_words >= 2**32 or blocks * blocks >= 2**32):
        raise ValueError("invalid probe size")
    spec = HipGateRProbeSpec(generations, payload_words, ctas_per_xcd, (blocks, 1, 1))
    return spec, f"""#include <hip/hip_runtime.h>
// Inspect gfx942 ISA for glc/sc1 cache policy. Ordinary payload IO is under test.
// Agent scope spans the logical device. Block indices do not establish XCD placement.
__device__ inline unsigned pattern(unsigned src, unsigned word, unsigned generation) {{
    unsigned x = (src * 0x9e3779b9u) ^ word ^ (generation * 0x85ebca6bu);
    unsigned shift = generation % 31 + 1;
    return (x << shift) | (x >> (32 - shift));
}}
__device__ inline bool rendezvous(unsigned *counter, unsigned generation,
                                  unsigned long long watchdog_ticks, unsigned *timeout) {{
    __shared__ unsigned failed;
    __asm__ __volatile__("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {{
        failed = 0;
        __hip_atomic_store(counter + blockIdx.x, generation, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        unsigned long long start = clock64();
        for (unsigned peer = 0; peer < gridDim.x && !failed; ++peer) {{
            while (__hip_atomic_load(counter + peer, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)
                   < generation) {{
                if (clock64() - start >= watchdog_ticks) {{
                    timeout[blockIdx.x] = generation;
                    failed = 1;
                    break;
                }}
            }}
        }}
    }}
    __syncthreads();
    return failed == 0;
}}
extern "C" __global__ void gate_r(unsigned *payload, unsigned *ready, unsigned *consumed,
                                 unsigned *mismatch, unsigned *timeout,
                                 unsigned long long watchdog_ticks) {{
    unsigned me = blockIdx.x;
    for (unsigned generation = 1; generation <= {generations}u; ++generation) {{
        for (unsigned j = threadIdx.x; j < {payload_words}u; j += blockDim.x)
            payload[me * {payload_words}u + j] = pattern(me, j, generation);
        if (!rendezvous(ready, generation, watchdog_ticks, timeout)) return;
        for (unsigned src = 0; src < gridDim.x; ++src) {{
            for (unsigned j = threadIdx.x; j < {payload_words}u; j += blockDim.x) {{
                if (payload[src * {payload_words}u + j] != pattern(src, j, generation))
                    atomicAdd(mismatch + src * gridDim.x + me, 1u);
            }}
        }}
        // All readers must finish before any producer reuses its payload.
        if (!rendezvous(consumed, generation, watchdog_ticks, timeout)) return;
    }}
}}
"""


def probe_hip_available() -> bool:
    import ctypes as ct

    try:
        driver = ct.CDLL("libamdhip64.so")
        count = ct.c_int()
        driver.hipGetDeviceCount.argtypes = [ct.POINTER(ct.c_int)]
        return driver.hipGetDeviceCount(ct.byref(count)) == 0 and count.value > 0
    except (OSError, RuntimeError, AttributeError, ct.ArgumentError):
        return False
