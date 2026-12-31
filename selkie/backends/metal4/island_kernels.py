"""Metal workgroup recipes and resource gates for Apple10."""
from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Any

from ...lower.barrier_coalesce import metal4_order_blit, metal4_visibility_for_barrier
from ...lower.execution_ir import BarrierKind

APPLE10_MAX_TG_BYTES = 16_384
APPLE10_MAX_GRID_TGS = 480
APPLE10_CLIFF_TG_BYTES = 28_672
APPLE10_CLIFF_GRID_TGS = 320

Dims = int | tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class MetalIslandDescriptor:
    name: str = "local_union"
    op_ids: tuple[str, ...] = ("load", "exchange", "store")
    grid: Dims = (80, 1, 1)
    threads: Dims = (128, 1, 1)
    static_tg_bytes: int = 512
    dynamic_tg_bytes: int = 0
    regs_per_thread: int = 0
    spill_bytes: int = 0
    local_barriers: int = 3
    stages: int = 3
    msl_version: str = "4.0"
    has_device_spin: bool = False
    uses_atomic_activation: bool = False
    has_coherent_device: bool = False
    certified: bool = False


@dataclass(frozen=True, slots=True)
class MetalVisibilityMask:
    after_stages: int
    before_stages: int
    device_visibility: bool
    api_mask: str


def map_visibility_mask(barrier_kind: str) -> MetalVisibilityMask:
    spec = (metal4_order_blit() if barrier_kind == "ORDER_BLIT" else
            metal4_visibility_for_barrier(BarrierKind[barrier_kind]))
    return MetalVisibilityMask(spec.after_stages, spec.before_stages, spec.device_visibility, spec.api_mask)


def _size(dims: Dims) -> int:
    shape = (dims, 1, 1) if isinstance(dims, int) else dims
    return prod(shape) if len(shape) == 3 and min(shape) > 0 else 0


def validate_metal_island(desc: MetalIslandDescriptor) -> tuple[bool, str]:
    grid = _size(desc.grid)
    if not grid or not 1 <= _size(desc.threads) <= 1024:
        return False, "INVALID_GEOMETRY"
    if min(desc.static_tg_bytes, desc.dynamic_tg_bytes, desc.regs_per_thread, desc.spill_bytes) < 0:
        return False, "INVALID_RESOURCE"
    if desc.static_tg_bytes + desc.dynamic_tg_bytes > APPLE10_MAX_TG_BYTES:
        return False, "APPLE10_PREEMPTION_CLIFF" if grid > 240 else "APPLE10_TG_CAP_EXCEEDED"
    if grid > APPLE10_MAX_GRID_TGS:
        return False, "APPLE10_GRID_CAP_EXCEEDED"
    if desc.spill_bytes:
        return False, "METAL_SPILL_DISALLOWED"
    if desc.has_device_spin:
        return False, "APPLE10_PERSISTENT_SPIN_FORBIDDEN"
    if desc.uses_atomic_activation:
        return False, "APPLE10_ATOMIC_ACTIVATION_FORBIDDEN"
    if desc.has_coherent_device:
        return False, "APPLE10_COHERENT_DEVICE_UNSUPPORTED"
    if desc.msl_version not in ("4.0", "4.1"):
        return False, "UNSUPPORTED_MSL_VERSION"
    if not desc.name.isascii() or not desc.name.isidentifier():
        return False, "INVALID_KERNEL_NAME"
    return True, "OK"


def make_two_stage_local_island(name: str = "local_exchange", **options: Any) -> MetalIslandDescriptor:
    return MetalIslandDescriptor(name=name, stages=2, local_barriers=1,
                                 **{"op_ids": ("load", "store"), **options})


def make_three_stage_union_island(name: str = "local_union", **options: Any) -> MetalIslandDescriptor:
    return MetalIslandDescriptor(name=name, **options)


def emit_metal_tier1_msl(desc: MetalIslandDescriptor, *, warp_skew_debug: bool = False) -> str:
    """Rotate a tile twice through the same scratch allocation for the three-stage recipe."""
    ok, reason = validate_metal_island(desc)
    if not ok:
        raise ValueError(reason)
    if desc.stages not in (2, 3) or desc.local_barriers != 2 * desc.stages - 3:
        raise ValueError("inconsistent local barrier count")
    width = _size(desc.threads)
    argument = declaration = ""
    if desc.static_tg_bytes >= 4 * width:
        declaration = f"threadgroup uint scratch[{desc.static_tg_bytes // 4}];"
    elif desc.dynamic_tg_bytes >= 4 * width:
        argument = "threadgroup uint *scratch [[threadgroup(0)]],"
    else:
        raise ValueError("insufficient threadgroup scratch")
    delay = """if (simd_group_id == 0) {
        volatile uint delay = lane;
        for (uint k = 0; k < 256; ++k) delay = delay * 33u + k;
    }""" if warp_skew_debug else ""
    reuse = """
    threadgroup_barrier(mem_flags::mem_threadgroup); // WAR
    scratch[lane] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup); // RAW
    value = scratch[peer];""" if desc.stages == 3 else ""
    return f"""#include <metal_stdlib>
using namespace metal;
kernel void {desc.name}(device const uint *input [[buffer(0)]],
    device uint *output [[buffer(1)]], constant uint &count [[buffer(2)]],
    {argument}
    uint3 group [[threadgroup_position_in_grid]], uint3 groups [[threadgroups_per_grid]],
    uint lane [[thread_index_in_threadgroup]], uint simd_group_id [[simdgroup_index_in_threadgroup]]) {{
    {declaration}
    uint tile = group.x + groups.x * (group.y + groups.y * group.z);
    uint i = tile * {width}u + lane;
    uint peer = (lane + 1u) % {width}u;
    scratch[lane] = i < count ? input[i] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup); // RAW
    {delay}
    uint value = scratch[peer];{reuse}
    if (i < count) output[i] = value;
}}
"""
