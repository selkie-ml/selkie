"""Byte-exact staged contraction allocations and asynchronous copy proofs."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json

from ..algebra.layout import (
    Layout, LayoutView, Shape, Stride, check_b300_tmem_bounds, check_memory_bounds, prove_vector,
)
from .atom_repack import AtomRepackSpec, atom_digest
from .contraction_ir import CodecKind, ContractionSpec, EpilogueKind
from .tpu_schedule import resolve_vmem_limit


@dataclass(frozen=True, slots=True)
class AsyncPipelinePlan:
    cta_mnk: tuple[int, int, int]
    stages: int
    stage_a: bool
    rhs_multiplier: int
    copy_kind: str
    stage_bytes: int
    fixed_bytes: int
    reservation_bytes: int
    total_sram_bytes: int
    tmem_columns: int
    min_occ: int
    numerics_id: str
    valid: bool
    rejection_reason: str
    target: str = ""
    partition: str = "na"
    atom_digest: str = ""
    spec_digest: str = ""
    allocation_quantum: int = 256
    configured_bytes: int = 0
    architecture_bytes: int = 0
    sram_pool_bytes: int = 0
    stage_b: bool = True
    latency_cycles: int = 0
    interval_cycles: int = 1
    epilogue_bytes: int = 0
    barrier_bytes: int = 0
    dequant_site: str = "reg"
    meta_dtype: str | None = None
    allow_experimental_stages: bool = False
    version: int = 1


def pipeline_digest(plan: AsyncPipelinePlan) -> str:
    raw = json.dumps(asdict(plan), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode()).hexdigest()


# Per-block limits. On TPU the configured limit is exclusive.
_CAP = {"apple9": 16384, "apple10": 16384, "gfx942": 32768, "sm89": 101376,
        "sm103": 232448, "tpu_v5e": 16 << 20, "tpu_v6e": 48 << 20}
_COPY_BYTES = {"cp_async": 16, "tma": 16, "tma_128": 128}


def _target(target, partition):
    name = getattr(target, "arch", target)
    if not isinstance(name, str):
        raise ValueError("expected a target descriptor or architecture name")
    partition = getattr(target, "full_vs_mig", partition)
    if name in ("b300_mig_sm103", "b300_full_sm103"):
        partition = name.split("_")[1]
    if name.startswith("tpu_"):
        name = "_".join(name.split("_")[:2])
    elif name in ("v5e", "v6e"):
        name = "tpu_" + name
    else:
        name = name.split("_")[-1]
    if name not in _CAP:
        raise ValueError(f"unknown pipeline architecture {name}")
    if partition == "1g.34gb":
        partition = "mig"
    return name, partition


def _stage_limit(arch, partition, configured, dual, experimental):
    if arch.startswith("apple"):
        return 1
    if arch == "gfx942" or (arch == "sm103" and partition != "full"):
        return 2
    if arch == "sm89" and configured <= 49152:
        return 2 if dual else 3
    if arch.startswith("tpu_"):
        return 3 if experimental else 2
    return None  # Limited by the allocation itself.


def check_async_copy_alignment(view: LayoutView, *, copy_kind: str, axis: int = -1,
                               lanes: int | None = None,
                               start_multiple: int | None = None) -> tuple[bool, str]:
    if copy_kind not in _COPY_BYTES:
        return False, "unknown asynchronous copy kind"
    quantum = 8 * _COPY_BYTES[copy_kind]
    unit = view.base_layout.unit_bits
    if lanes is None:
        lanes = max(1, quantum // unit)
    if type(lanes) is not int or lanes * unit < quantum:
        return False, "alignment below transfer quantum"
    if axis < 0:
        axis += view.logical.rank
    proof = prove_vector(view, axis=axis, lanes=lanes,
                         start_multiple=lanes if start_multiple is None else start_multiple)
    return proof.legal, proof.reason


def _ceil(n, d):
    return (n + d - 1) // d


def _rhs_bytes(layout, bn, bk, meta_dtype, dequant_site, atom=None):
    codec = layout.codec
    if dequant_site == "sram" or codec in (CodecKind.BF16, CodecKind.FP16):
        return 2 * bn * bk
    dtype = meta_dtype or layout.scale_dtype
    scale = {"f32": 4, "e8m0": 1}.get(dtype, 2)
    if codec == CodecKind.NVFP4:
        meta = 1
    elif codec == CodecKind.AWQ_U4:
        meta = scale + 1
    elif codec == CodecKind.Q4_G64:
        meta = scale * (1 if layout.zero_mode == "scale_only" else 2)
        if atom is not None and atom.atom != "apple_simdgroup_u4":
            # Half2 records retain the high half even for scale-only weights.
            meta = 4
            if atom.atom == "tpu_8x128_panel":
                record = atom.records[0]
                panel_n = record.padded_nk[0] * record.halves // record.grid[1]
                panel_k = record.padded_nk[1] // record.grid[2]
                panels, tail = divmod(bk, panel_k)
                return bn * (panels * (record.record_stride_bytes // panel_n)
                             + _ceil(tail, 2) + _ceil(tail, 64) * meta)
    else:
        meta = scale
    codes = bk if codec == CodecKind.FP8 else _ceil(bk, 2)
    return bn * (codes + _ceil(bk, layout.group_size) * meta)


def _allocation(plan):
    live = max(plan.stages * plan.stage_bytes, plan.epilogue_bytes)
    q = plan.allocation_quantum
    return _ceil(live + plan.fixed_bytes + plan.reservation_bytes, q) * q


def validate_pipeline(plan: AsyncPipelinePlan, *, copy_view: LayoutView | None = None,
                      base_align_bytes: int | None = None) -> None:
    """Recheck the recorded allocation, including when consuming a cached plan."""
    if not plan.valid:
        raise ValueError(plan.rejection_reason or "invalid pipeline")
    arch, partition = _target(plan.target, plan.partition)
    cap = plan.configured_bytes
    if not 0 < cap <= plan.architecture_bytes <= _CAP[arch]:
        raise ValueError("configured limit exceeds architecture capacity")
    if plan.stages < 1 or plan.min_occ < 1 or plan.allocation_quantum < 1 or min(
            plan.fixed_bytes, plan.reservation_bytes, plan.stage_bytes, plan.epilogue_bytes,
            plan.tmem_columns) < 0:
        raise ValueError("invalid pipeline dimensions or resource counts")
    if arch == "sm103" and plan.tmem_columns:
        # The layout checker takes a geometry and an allocation. Use its
        # smallest legal geometry and round the requested allocation to 32 columns.
        check_b300_tmem_bounds(1, 16, 1, 1, allocated=_ceil(plan.tmem_columns, 32) * 32)
    total = plan.total_sram_bytes
    if total != _allocation(plan):
        raise ValueError("inconsistent pipeline allocation")
    if arch.startswith("tpu_"):
        check_memory_bounds(total, configured=cap, architecture=plan.architecture_bytes)
        if plan.min_occ > 1:
            raise ValueError("TPU VMEM supports one resident program")
    elif total > cap or total * plan.min_occ > (plan.sram_pool_bytes or cap):
        raise ValueError(f"SRAM allocation {total} exceeds capacity at min_occ={plan.min_occ}")
    limit = _stage_limit(arch, partition, cap, plan.rhs_multiplier == 2,
                         plan.allow_experimental_stages)
    if limit is not None and plan.stages > limit:
        raise ValueError(f"{arch} stage limit is {limit}")
    if plan.copy_kind in _COPY_BYTES:
        if base_align_bytes is not None:
            size = _COPY_BYTES[plan.copy_kind]
            shape = Shape((size,))
            base = LayoutView(shape, Layout(shape, Stride((1,))), 8 * size, base_align_bytes)
            if not check_async_copy_alignment(base, copy_kind=plan.copy_kind)[0]:
                raise ValueError("insufficient base pointer alignment")
        if copy_view is not None:
            ok, reason = check_async_copy_alignment(copy_view, copy_kind=plan.copy_kind)
            if not ok:
                raise ValueError(f"copy alignment: {reason}")


def plan_pipeline(spec: ContractionSpec, cta_mnk: tuple[int, int, int], target=None, *,
                  arch: str | None = None, partition: str = "na", stages: int | None = None,
                  stage_a: bool = True, stage_b: bool = True, concurrent_rhs: bool = True,
                  copy_kind: str = "sync", dequant_site: str = "reg", meta_dtype: str | None = None,
                  fixed_bytes: int = 0, reservation_bytes: int | None = None,
                  barrier_bytes: int = 0, epilogue_bytes: int = 0, allocation_quantum: int | None = None,
                  tmem_columns: int = 0, min_occ: int = 1, copy_view: LayoutView | None = None,
                  base_align_bytes: int | None = None, sram_cap_bytes: int | None = None,
                  opt_in: bool = False, configured_vmem_bytes: int | None = None,
                  allow_experimental_stages: bool = False, latency_cycles: int = 1,
                  interval_cycles: int = 1, atom: AtomRepackSpec | None = None,
                  numerics_id: str | None = None) -> AsyncPipelinePlan:
    """Plan a (BM, BN, BK) tile. Automatic depth is bounded by K, latency and residency."""
    arch, partition = _target(target if target is not None else arch, partition)
    bm, bn, bk = cta_mnk
    hardware = _CAP[arch]
    default = 49152 if arch == "sm89" else hardware
    if arch.startswith("tpu_"):
        default = resolve_vmem_limit(arch)
    cap = getattr(target, "sram_cap_bytes", default)
    if arch == "sm89" and opt_in:
        cap = hardware
    if sram_cap_bytes is not None:
        cap = sram_cap_bytes
    if arch.startswith("tpu_") and configured_vmem_bytes is not None:
        cap = configured_vmem_bytes
    pool = getattr(target, "sram_pool_bytes", None) or (233472 if arch == "sm103" else cap)
    if reservation_bytes is None:
        reservation_bytes = getattr(target, "reserved_sram_bytes", 1024 if arch == "sm103" else 0)
    if allocation_quantum is None:
        allocation_quantum = getattr(target, "sram_quantum", 256)
    for value in (bm, bn, bk, interval_cycles, allocation_quantum, min_occ, cap, pool):
        if type(value) is not int or value <= 0:
            raise ValueError("expected positive integer geometry, interval, occupancy and capacity")
    for value in (fixed_bytes, reservation_bytes, barrier_bytes, epilogue_bytes,
                  latency_cycles, tmem_columns):
        if type(value) is not int or value < 0:
            raise ValueError("expected nonnegative integer resource counts")
    if any(type(flag) is not bool for flag in (stage_a, stage_b, concurrent_rhs, opt_in,
                                               allow_experimental_stages)):
        raise ValueError("expected boolean pipeline options")
    if meta_dtype not in (None, "f16", "bf16", "f32", "e8m0"):
        raise ValueError("unknown pipeline metadata dtype")
    dual = stage_b and concurrent_rhs and spec.epilogue.kind == EpilogueKind.DUAL_SWIGLU
    stage = barrier_bytes
    if stage_a:
        stage += bm * bk * (4 if spec.lhs_dtype == "f32" else 2)
    if stage_b:
        rhs = _rhs_bytes(spec.rhs_layout, bn, bk, meta_dtype, dequant_site, atom)
        if spec.rhs_up_layout is not None:
            up = (rhs if spec.rhs_up_layout == spec.rhs_layout else
                  _rhs_bytes(spec.rhs_up_layout, bn, bk, meta_dtype, dequant_site))
            rhs = rhs + up if dual else max(rhs, up)
        stage += rhs
    if stages is None:
        limit = _stage_limit(arch, partition, cap, dual, allow_experimental_stages)
        need = 1 + _ceil(latency_cycles, interval_cycles)
        stages = min(need, _ceil(spec.k, bk), limit or need)
        if stage:
            # TPU VMEM is exclusive. Round the per-block occupancy budget down
            # before subtracting the non-staged allocations.
            budget = min(cap - int(arch.startswith("tpu_")), pool // min_occ)
            budget -= budget % allocation_quantum
            stages = min(stages, max(1, (budget - fixed_bytes - reservation_bytes) // stage))
    elif type(stages) is not int:
        raise ValueError("expected integer stages")
    spec_id = spec.digest()
    plan = AsyncPipelinePlan(
        cta_mnk=cta_mnk, stages=stages, stage_a=stage_a, stage_b=stage_b,
        rhs_multiplier=2 if dual else 1, copy_kind=copy_kind, stage_bytes=stage,
        fixed_bytes=fixed_bytes, reservation_bytes=reservation_bytes, total_sram_bytes=0,
        tmem_columns=tmem_columns, min_occ=min_occ, numerics_id=numerics_id or spec_id,
        spec_digest=spec_id, sram_pool_bytes=pool,
        valid=True, rejection_reason="", target=arch, partition=partition,
        atom_digest=atom_digest(atom) if atom is not None else "", allocation_quantum=allocation_quantum,
        configured_bytes=cap, architecture_bytes=hardware, latency_cycles=latency_cycles,
        interval_cycles=interval_cycles, epilogue_bytes=epilogue_bytes, barrier_bytes=barrier_bytes,
        dequant_site=dequant_site, meta_dtype=meta_dtype,
        allow_experimental_stages=allow_experimental_stages)
    plan = replace(plan, total_sram_bytes=_allocation(plan))
    try:
        if atom is not None:
            halves = atom.records[0].halves
            layout = spec.rhs_layout
            if (atom.logical_enk[1:] != (spec.n * halves, spec.k)
                    or halves == 2 and spec.rhs_up_layout != layout
                    or (layout.codec, layout.scale_dtype, layout.zero_mode) !=
                       (atom.codec.codec, atom.codec.scale_dtype, atom.codec.zero_mode)
                    or meta_dtype is not None and meta_dtype != atom.records[0].dst_meta.scale.dtype):
                raise ValueError("pipeline atom incompatible with contraction")
        validate_pipeline(plan, copy_view=copy_view, base_align_bytes=base_align_bytes)
        if min_occ > getattr(target, "max_tgs_core", min_occ):
            raise ValueError("min_occ exceeds resident threadgroup limit")
    except ValueError as exc:
        return replace(plan, valid=False, rejection_reason=str(exc))
    return plan
