"""Resource estimates, family-stratified search and local contraction timing."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import KW_ONLY, asdict, dataclass, field, replace
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import time

from .contraction_ir import (
    CodecKind, ContractionFamily, ContractionSchedule, ContractionSpec, EpilogueKind,
)


_VEC = ContractionFamily.REG_VEC
_MMA = ContractionFamily.MMA_MFMA
_NAX = ContractionFamily.NAX_TCGEN05
_STRICT_ID = "leaf32_rne_v1"
_HEX = re.compile(r"[0-9a-fA-F]{64}")


def _ceil(x: int, unit: int) -> int:
    return (x + unit - 1) // unit


def _align(x: int, unit: int) -> int:
    return _ceil(x, unit) * unit


def _digest(data: dict) -> str:
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


def is_strict_ulp(spec: ContractionSpec, *, strict_ulp: bool | None = None) -> bool:
    if strict_ulp is None:
        return spec.approx_firewall or spec.numeric.ulp_limit == 0
    if type(strict_ulp) is not bool or (spec.approx_firewall and not strict_ulp):
        raise ValueError("strict_ulp must be boolean and respect approx_firewall")
    return strict_ulp


@dataclass(frozen=True, slots=True)
class CodecDequantCost:
    elem_cycles: float
    group_cycles: float
    code_bits: int
    scale_bytes: int
    zero_bytes: int
    group_size: int


@dataclass(frozen=True, slots=True)
class ResidencyOverride:
    target: str
    arch: str
    variant_tag: str
    min_vgpr: int
    max_vgpr: int
    waves_per_simd: int


def _dequant_costs() -> dict[CodecKind, CodecDequantCost]:
    return {
        CodecKind.BF16: CodecDequantCost(0, 0, 16, 0, 0, 1),
        CodecKind.FP16: CodecDequantCost(0, 0, 16, 0, 0, 1),
        CodecKind.FP8: CodecDequantCost(2, 1, 8, 4, 0, 32),
        CodecKind.Q4_G64: CodecDequantCost(4, 2, 4, 4, 4, 64),
        CodecKind.AWQ_U4: CodecDequantCost(5, 2, 4, 4, 1, 64),
        CodecKind.NVFP4: CodecDequantCost(6, 3, 4, 1, 0, 16),
    }


@dataclass(frozen=True, slots=True, kw_only=True)
class TargetResourceDescriptor:
    name: str
    arch: str
    active_cores: int
    full_vs_mig: str = "na"
    is_tpu: bool = False
    wave_size: int = 32
    simds_core: int = 4
    rf_words_simd: int = 16384
    acc_rf_words_simd: int | None = None
    reg_quantum: int = 8
    min_regs: int = 8
    max_regs: int = 255
    sram_cap_bytes: int
    sram_quantum: int = 256
    max_tgs_core: int = 16
    max_waves_core: int
    max_waves_simd: int
    max_threads_tg: int = 1024
    clock_ghz: float
    dram_gbs: float
    l2_gbs: float
    lds_gbs: float
    valu_tops_core: float
    matrix_tops_core: float
    bar_us: float
    issue_us: float
    overlap_mem: float = .8
    overlap_pipe: float = .75
    spill_penalty_us: float = 10.
    wave_bw_table: dict[int, float]
    dequant_costs: dict[CodecKind, CodecDequantCost] = field(default_factory=_dequant_costs)
    residency_overrides: tuple[ResidencyOverride, ...] = ()
    eligible_families: tuple[ContractionFamily, ...] = (_VEC, _MMA)
    default_toolchain_id: str


def _efficiency(limit: int) -> dict[int, float]:
    # Diminishing bandwidth gains as more waves hide memory latency.
    return {w: (w / limit) ** .5 for w in range(1, limit + 1)}


# Offline model inputs. The discrete GPU tables and the integrated and TPU
# reference profiles supply aggregate GB/s and TOP/s (converted to per-core
# rates here). Scale the SM103 partition to 40/160 cores. Missing clock,
# overlap, bandwidth and instruction costs are model assumptions.
# The logical TPU wave represents a vector of lanes sharing one VMEM pool.
_MI_TAG = "mi300x_pass4_q4_tg8"
_TARGETS = (
    TargetResourceDescriptor(
        name="mi300x_gfx942", arch="gfx942", active_cores=304, wave_size=64,
        rf_words_simd=16384, acc_rf_words_simd=16384, reg_quantum=4, min_regs=4,
        max_regs=256, sram_cap_bytes=32768, max_waves_core=32, max_waves_simd=8,
        clock_ghz=2.1, dram_gbs=4525., l2_gbs=13878., lds_gbs=40000.,
        valu_tops_core=122.7/304, matrix_tops_core=652.6/304, bar_us=.04, issue_us=1.5,
        wave_bw_table=_efficiency(8), default_toolchain_id="hip-gfx942-v1",
        # Both 60 and 64 physically fit four waves in 16384 words. Only
        # the measured 64-register variant limits this to two.
        residency_overrides=(ResidencyOverride("mi300x_gfx942", "gfx942", _MI_TAG, 64, 64, 2),)),
    TargetResourceDescriptor(
        name="l4_sm89", arch="sm89", active_cores=58, sram_cap_bytes=49152,
        max_waves_core=48, max_waves_simd=12, clock_ghz=2.04, dram_gbs=270.,
        l2_gbs=1900., lds_gbs=7500., valu_tops_core=27/58, matrix_tops_core=108/58,
        bar_us=.03, issue_us=.4, wave_bw_table=_efficiency(12),
        default_toolchain_id="cuda-sm89-v1"),
    *(TargetResourceDescriptor(
        name=f"b300_{partition}_sm103", arch="sm103", full_vs_mig=partition,
        active_cores=cores, sram_cap_bytes=cap, max_waves_core=64, max_waves_simd=16,
        max_tgs_core=32, clock_ghz=2.1, dram_gbs=6800*cores/160, l2_gbs=17000*cores/160,
        lds_gbs=32000*cores/160, valu_tops_core=.5, matrix_tops_core=1575/160,
        bar_us=.03, issue_us=.61 if partition == "mig" else .2,
        wave_bw_table=_efficiency(16), eligible_families=(_VEC, _MMA, _NAX),
        default_toolchain_id="cuda-sm103-v1")
      for partition, cores, cap in (("mig", 40, 102400), ("full", 160, 232448))),
    TargetResourceDescriptor(
        name="m5_ultra_apple10", arch="apple10", active_cores=80, max_regs=128,
        sram_cap_bytes=16384, max_waves_core=32, max_waves_simd=8,
        clock_ghz=1.6, dram_gbs=1017.82, l2_gbs=2200., lds_gbs=4500.,
        valu_tops_core=32.95/80, matrix_tops_core=132.3/80, bar_us=.05, issue_us=.43,
        wave_bw_table=_efficiency(8), eligible_families=(_VEC, _MMA, _NAX),
        default_toolchain_id="metal-apple10-v1"),
    TargetResourceDescriptor(
        name="m4_max_apple9", arch="apple9", active_cores=40, max_regs=128,
        sram_cap_bytes=16384, max_waves_core=32, max_waves_simd=8,
        clock_ghz=1.5, dram_gbs=380., l2_gbs=980., lds_gbs=980.,
        valu_tops_core=11/40, matrix_tops_core=5/40, bar_us=.05, issue_us=.45,
        wave_bw_table=_efficiency(8), default_toolchain_id="metal-apple9-v1"),
    *(TargetResourceDescriptor(
        name=f"tpu_{version}_1", arch=f"tpu_{version}", is_tpu=True, active_cores=1,
        sram_cap_bytes=1 << 24, reg_quantum=1, min_regs=1, max_regs=256,
        max_waves_core=4, max_waves_simd=1, max_tgs_core=1, clock_ghz=1.,
        dram_gbs=bw, l2_gbs=bw, lds_gbs=vmem, valu_tops_core=valu,
        matrix_tops_core=matrix, bar_us=.08, issue_us=7., wave_bw_table={1: 1.},
        default_toolchain_id=f"xla-{version}-v1")
      for version, bw, vmem, valu, matrix in (("v6e", 1380., 17400., 4.35, 610.),
                                               ("v5e", 682.46, 3025.51, 2.1, 117.52))),
)
TARGET_DESCRIPTORS: dict[str, TargetResourceDescriptor] = {t.name: t for t in _TARGETS}


def get_target_descriptor(name: str) -> TargetResourceDescriptor:
    return TARGET_DESCRIPTORS[name]


def _count(value: int, name: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True, slots=True)
class CompilerResourceReport:
    """active_waves, when present, is a per-SIMD upper bound."""
    regs: int
    spill_bytes: int
    lds_bytes: int
    active_waves: int | None = None
    acc_regs: int | None = None

    def __post_init__(self):
        for name in ("regs", "spill_bytes", "lds_bytes"):
            _count(getattr(self, name), name)
        for name in ("active_waves", "acc_regs"):
            if (value := getattr(self, name)) is not None:
                _count(value, name)


def check_compiler_report(report: CompilerResourceReport,
                          target: TargetResourceDescriptor) -> tuple[bool, str]:
    if report.spill_bytes:
        return False, "spill_bytes_nonzero"
    if report.lds_bytes > target.sram_cap_bytes:
        return False, "lds_exceeds_sram_cap"
    if report.regs < 0:
        return False, "negative_regs"
    if report.active_waves == 0:
        return False, "zero_active_waves"
    return True, ""


@dataclass(frozen=True, slots=True)
class ScheduleCandidate:
    schedule: ContractionSchedule
    _: KW_ONLY
    is_approximate: bool = False
    variant_tag: str = "default"
    implementation_id: str = ""
    compiler_report: CompilerResourceReport | None = None
    numerics_id: str = _STRICT_ID
    schedule_id: str = field(init=False)

    def __post_init__(self):
        data = dict(asdict(self.schedule), variant_tag=self.variant_tag,
                    implementation_id=self.implementation_id, is_approximate=self.is_approximate,
                    numerics_id=self.numerics_id)
        object.__setattr__(self, "schedule_id", _digest(data))

    @property
    def strict_ulp_safe(self) -> bool:
        return self.is_approximate is False and self.numerics_id == _STRICT_ID


@dataclass(frozen=True, slots=True)
class Residency:
    reg_quantum_rounded: int
    resident_tgs_core: int
    waves_per_simd: int
    residency_source: str


def compute_residency(schedule: ContractionSchedule, target: TargetResourceDescriptor,
                      *, regs_per_thread: int, lds_bytes: int = 0,
                      variant_tag: str = "default",
                      compiler_report: CompilerResourceReport | None = None) -> Residency:
    """Pack whole threadgroups, rounding the register and SRAM allocations independently."""
    if compiler_report is not None:
        regs_per_thread, lds_bytes = compiler_report.regs, compiler_report.lds_bytes
    else:
        _count(regs_per_thread, "regs_per_thread")
        _count(lds_bytes, "lds_bytes")
    rounded = _align(max(target.min_regs, regs_per_thread), target.reg_quantum)
    waves = min(target.max_waves_simd, target.rf_words_simd // (target.wave_size * rounded))
    source = "physical"
    for rule in target.residency_overrides:
        if ((rule.target, rule.arch, rule.variant_tag) == (target.name, target.arch, variant_tag)
                and rule.min_vgpr <= regs_per_thread <= rule.max_vgpr):
            waves = min(waves, rule.waves_per_simd)
            source = "override"
            break
    if compiler_report is not None:
        source = "compiler_report"
        if compiler_report.active_waves is not None:
            waves = min(waves, compiler_report.active_waves)
        if target.acc_rf_words_simd and compiler_report.acc_regs:
            acc = _align(compiler_report.acc_regs, target.reg_quantum)
            waves = min(waves, target.acc_rf_words_simd // (target.wave_size * acc))
    per_simd = _ceil(schedule.waves_tg, target.simds_core)
    groups = min(waves // per_simd, target.max_tgs_core, target.max_waves_core // schedule.waves_tg)
    if lds_bytes:
        groups = min(groups, target.sram_cap_bytes // _align(lds_bytes, target.sram_quantum))
    if schedule.waves_tg * target.wave_size > target.max_threads_tg or regs_per_thread > target.max_regs:
        groups = 0
    return Residency(rounded, groups, groups * per_simd, source)


def estimate_registers(schedule: ContractionSchedule, spec: ContractionSpec,
                       target: TargetResourceDescriptor) -> int:
    threads = schedule.waves_tg * target.wave_size
    dual = 2 if spec.epilogue.kind == EpilogueKind.DUAL_SWIGLU else 1
    # On Apple10 the ordinary matrix lowering keeps four accumulator lanes
    # and two A fragments live. B fragments share scratch with unpacking.
    matrix = (target.arch, schedule.family) == ("apple10", _MMA)
    base, acc_lanes, buffers = (48, 4, 2) if matrix else (20, 1, 1)
    acc = _ceil(acc_lanes * dual * schedule.bm * schedule.bn, threads)
    a_frag = _ceil(buffers * schedule.bm * schedule.bk, threads)
    b_frag = _ceil(schedule.bn * schedule.bk, threads)
    unpack = 8 if target.dequant_costs[spec.rhs_layout.codec].elem_cycles else 0
    return base + acc + a_frag + max(b_frag, unpack)


@dataclass(frozen=True, slots=True)
class ScheduleCostEstimate:
    schedule_id: str
    schedule: ContractionSchedule
    feasible: bool
    reject_reason: str
    regs_per_thread: int
    reg_quantum_rounded: int
    lds_bytes: int
    spill_bytes: int
    reg_overflow: bool
    reg_overflow_amount: int
    waves_per_simd: int
    resident_tgs_core: int
    grid_tgs: int
    waves_per_core_batch: int
    full_waves: int
    tail_tgs: int
    wave_tail_factor: float
    split_k_traffic_bytes: int
    t_mem_us: float
    t_math_us: float
    t_deq_us: float
    t_lds_us: float
    t_merge_us: float
    total_us: float
    residency_source: str
    candidate: ScheduleCandidate


def _rhs_work(spec: ContractionSpec, target: TargetResourceDescriptor,
              columns: int, depth: int) -> tuple[int, float]:
    """Packed bytes and lane cycles per threadgroup, including short groups."""
    size, cycles = 0, 0.
    for layout in (spec.rhs_layout, spec.rhs_up_layout):
        if layout is None:
            continue
        cost = target.dequant_costs[layout.codec]
        groups = _ceil(depth, layout.group_size or cost.group_size)
        scale = 1 if layout.scale_dtype == "e8m0" else cost.scale_bytes
        size += columns * (_ceil(depth * cost.code_bits, 8) + groups * (scale + cost.zero_bytes))
        cycles += columns * (depth * cost.elem_cycles + groups * cost.group_cycles)
    return size, cycles


def _estimate(spec: ContractionSpec, candidate: ScheduleCandidate,
              target: TargetResourceDescriptor, strict: bool) -> ScheduleCostEstimate:
    s, report = candidate.schedule, candidate.compiler_report
    vector = s.family == _VEC and s.stage_b == "reg"
    dual = 2 if spec.epilogue.kind == EpilogueKind.DUAL_SWIGLU else 1
    leaves = _ceil(spec.k, spec.leaf_k)
    traffic = 8 * leaves * dual * spec.m * spec.n if s.split_k > 1 else 0
    grid = _ceil(spec.m, s.bm) * _ceil(spec.n, s.bn) * s.split_k
    q = _ceil(grid, target.active_cores)
    staged = 0 if vector else 2 * (s.bm + dual * s.bn) * s.bk
    regs = report.regs if report else estimate_registers(s, spec, target)
    lds = report.lds_bytes if report else _align(staged, target.sram_quantum)
    overflow = max(0, regs - target.max_regs)
    reason = check_compiler_report(report, target)[1] if report else ""
    if not reason:
        if strict and not candidate.strict_ulp_safe:
            reason = "strict_ulp_required"
        elif s.family not in target.eligible_families:
            reason = "ineligible_family"
        elif overflow:
            reason = "register_overflow"
        elif lds > target.sram_cap_bytes:
            reason = "lds_exceeds_sram_cap"
    occupancy = compute_residency(s, target, regs_per_thread=regs, lds_bytes=lds,
                                  variant_tag=candidate.variant_tag, compiler_report=report)
    resident = occupancy.resident_tgs_core
    if not resident and not reason:
        reason = "zero_residency"
    common = dict(
        schedule_id=candidate.schedule_id, schedule=s, candidate=candidate,
        feasible=not reason, reject_reason=reason, regs_per_thread=regs,
        reg_quantum_rounded=occupancy.reg_quantum_rounded, lds_bytes=lds,
        spill_bytes=report.spill_bytes if report else 0,
        reg_overflow=bool(overflow), reg_overflow_amount=overflow,
        waves_per_simd=occupancy.waves_per_simd, resident_tgs_core=resident,
        grid_tgs=grid, waves_per_core_batch=resident * s.waves_tg,
        split_k_traffic_bytes=traffic, residency_source=occupancy.residency_source)
    if reason:
        return ScheduleCostEstimate(**common, full_waves=0, tail_tgs=0, wave_tail_factor=0.,
                                    t_mem_us=0., t_math_us=0., t_deq_us=0., t_lds_us=0.,
                                    t_merge_us=0., total_us=float("inf"))

    # The padding ratio is for the whole grid. For service time the busiest
    # core sees q groups, including a possibly underfilled final round.
    full, rem = divmod(q, resident)
    batch = target.active_cores * resident
    padding = _align(grid, batch) / grid
    waves_tg_simd = _ceil(s.waves_tg, target.simds_core)

    def service(groups: int) -> float:
        return groups / target.wave_bw_table[groups * waves_tg_simd] if groups else 0.

    depth = min(spec.k, _ceil(leaves, s.split_k) * spec.leaf_k)
    rhs, cycles = _rhs_work(spec, target, s.bn, depth)
    lhs = s.bm * depth * (4 if spec.lhs_dtype == "f32" else 2)
    output = s.bm * s.bn * (4 if spec.epilogue.out_dtype == "f32" else 2) / s.split_k
    # Convert aggregate GB/s to bytes/us per core. Repeated input reads
    # still consume cache bandwidth even when DRAM traffic is amortized.
    bandwidth = target.dram_gbs * 1000 / target.active_cores
    cache_bw = target.l2_gbs * 1000 / target.active_cores
    unique = rhs / _ceil(spec.m, s.bm) + lhs / _ceil(spec.n, s.bn) + output
    per_group = max(unique / bandwidth, (rhs + lhs + output) / cache_bw)
    mem = per_group * (full * service(resident) + service(rem))
    tops = target.valu_tops_core if s.family == _VEC else target.matrix_tops_core
    math = q * 2 * dual * s.bm * s.bn * depth / (tops * 1e6)
    deq = q * cycles / (target.simds_core * target.wave_size * target.clock_ghz * 1000)
    shared = 0.
    if vector:
        tile = math + deq
    else:
        steps = q * _ceil(depth, s.bk)
        shared = steps * (2 * lds * target.active_cores / (1000 * target.lds_gbs) + target.bar_us)
        tile = max(math, deq) + (1 - target.overlap_pipe) * min(math, deq) + shared
    merge = traffic / (1000 * target.dram_gbs) + (target.issue_us if traffic else 0.)
    total = target.issue_us + max(mem, tile) + (1 - target.overlap_mem) * min(mem, tile) + merge
    return ScheduleCostEstimate(**common, full_waves=full, tail_tgs=rem, wave_tail_factor=padding,
                                t_mem_us=mem, t_math_us=math, t_deq_us=deq,
                                t_lds_us=shared, t_merge_us=merge, total_us=total)


def estimate_schedule_cost(spec: ContractionSpec, schedule: ContractionSchedule,
                           target: TargetResourceDescriptor, *,
                           compiler_report: CompilerResourceReport | None = None,
                           variant_tag: str = "default", is_approximate: bool = False,
                           strict_ulp_safe: bool = True, strict_ulp: bool | None = None
                           ) -> ScheduleCostEstimate:
    spec.validate_schedule(schedule)
    candidate = ScheduleCandidate(schedule, compiler_report=compiler_report, variant_tag=variant_tag,
                                  is_approximate=is_approximate or not strict_ulp_safe)
    return _estimate(spec, candidate, target, is_strict_ulp(spec, strict_ulp=strict_ulp))


def enumerate_default_candidates(spec: ContractionSpec, target: TargetResourceDescriptor,
                                 *, include_approximate: bool = False) -> list[ScheduleCandidate]:
    result = []
    for family in target.eligible_families:
        vector = family == _VEC
        rows = (1, 2, 4, 8) if vector else (4, 8, 16)
        cols = (32, 64) if vector else (64, 128)
        for bm, bn, bk, split in product(rows, cols, (32, 64), (1, 2, 4, 8)):
            schedule = ContractionSchedule(family, bm, bn, bk, split, 4,
                                           stage_b="reg" if vector else "sram")
            try:
                spec.validate_schedule(schedule)
            except ValueError:
                continue
            result.append(ScheduleCandidate(schedule))
            if include_approximate and not vector:
                result.append(ScheduleCandidate(schedule, is_approximate=True))
    return result


def _shape(estimate: ScheduleCostEstimate) -> tuple[int, int, int]:
    s = estimate.schedule
    return s.bm, s.bk, s.split_k


def build_stratified_shortlist(spec: ContractionSpec, target: TargetResourceDescriptor,
                               candidates: Iterable[ScheduleCandidate] | None = None, *,
                               max_candidates: int = 8, strict_ulp: bool | None = None,
                               compiler_reports: dict[str, CompilerResourceReport] | None = None
                               ) -> list[ScheduleCostEstimate]:
    """Reserve family slots, diversify within 2% of the fastest, then anchor and refill."""
    _count(max_candidates, "max_candidates", 1)
    if max_candidates > 8:
        raise ValueError("max_candidates must be <= 8")
    strict = is_strict_ulp(spec, strict_ulp=strict_ulp)
    if candidates is None:
        candidates = enumerate_default_candidates(spec, target, include_approximate=not strict)
    pools = {family: [] for family in target.eligible_families}
    seen = set()
    for candidate in candidates:
        key = candidate.schedule_id
        if key in seen or (strict and not candidate.strict_ulp_safe):
            continue
        try:
            spec.validate_schedule(candidate.schedule)
        except ValueError:
            continue
        if compiler_reports and key in compiler_reports:
            candidate = replace(candidate, compiler_report=compiler_reports[key])
        estimate = _estimate(spec, candidate, target, strict)
        if estimate.feasible:
            seen.add(key)
            pools[estimate.schedule.family].append(estimate)

    quotas = {_VEC: 3, _MMA: 2, _NAX: 2}
    picked = []
    used = {family: set() for family in pools}

    def take(item):
        family = item.schedule.family
        pools[family].remove(item)
        used[family].add(_shape(item))
        quotas[family] -= 1
        picked.append(item)

    # Reserve a first turn for each family even at very small M.
    for pool in pools.values():
        pool.sort(key=lambda item: (item.total_us, item.schedule_id))
        if pool and len(picked) < max_candidates:
            take(pool[0])
    while len(picked) < max_candidates:
        options = [item for family, pool in pools.items() if quotas[family] > 0 for item in pool]
        if not options:
            break
        limit = min(item.total_us for item in options) * 1.02
        take(min((item for item in options if item.total_us <= limit),
                 key=lambda item: (_shape(item) in used[item.schedule.family],
                                   item.total_us, item.schedule_id)))

    def anchor(item):
        return item.schedule.family == _VEC and item.schedule.bm == spec.m

    if spec.m <= 8 and len(picked) < max_candidates and not any(map(anchor, picked)):
        exact = next(filter(anchor, pools.get(_VEC, ())), None)
        if exact:
            take(exact)
    # Quotas govern the reserved slots. Recycle unused slots in family order.
    while len(picked) < max_candidates and any(pools.values()):
        for pool in pools.values():
            if pool and len(picked) < max_candidates:
                take(pool[0])
    return picked


def m_bucket(m: int) -> int:
    _count(m, "m", 1)
    return m


def build_cache_key(spec: ContractionSpec, target: TargetResourceDescriptor, *,
                    split_policy: str = "default_1248", toolchain_id: str | None = None,
                    strict_ulp: bool | None = None) -> tuple[str, dict[str, object]]:
    fmt = spec.rhs_layout.fp8_format
    payload = dict(arch=target.arch, active_cores=target.active_cores,
                   full_vs_mig=target.full_vs_mig, codec=spec.rhs_layout.codec.value,
                   fp8_format=fmt.value if fmt else None, m_bucket=m_bucket(spec.m),
                   n=spec.n, k=spec.k, epilogue=spec.epilogue.kind.value,
                   strict_ulp=is_strict_ulp(spec, strict_ulp=strict_ulp),
                   split_policy=split_policy,
                   toolchain_id=target.default_toolchain_id if toolchain_id is None else toolchain_id)
    return _digest(payload), payload


def _valid_id(value: object) -> bool:
    return isinstance(value, str) and _HEX.fullmatch(value) is not None


@dataclass(frozen=True, slots=True)
class TimingReceipt:
    schedule_id: str = ""
    request_id: str = ""
    family: ContractionFamily = _VEC
    warmups: int = 0
    replays: int = 0
    samples_ns: tuple[int, ...] = ()
    median_ns: int = 0
    mad_ns: int = 0
    workspace_bytes: int = 0
    launches: int = 1
    status: str = "ok"
    reason: str = ""
    compiler_report: CompilerResourceReport | None = None

    def __post_init__(self):
        if not _valid_id(self.schedule_id):
            raise ValueError("schedule_id must be a 64-hex digest")
        if self.status not in ("ok", "rejected_spill", "rejected_lds", "rejected_approx",
                               "budget_exceeded", "error"):
            raise ValueError("invalid timing status")
        for name in ("warmups", "replays", "median_ns", "mad_ns", "workspace_bytes", "launches"):
            _count(getattr(self, name), name)
        for sample in self.samples_ns:
            _count(sample, "sample")


@dataclass(frozen=True, slots=True)
class AutotuneResult:
    request_id: str
    cache_hit: bool
    hit_source: str
    coverage: str
    elapsed_ms: float
    budget_ms: float
    winner: ScheduleCostEstimate | None
    winner_receipt: TimingReceipt | None
    receipts: tuple[TimingReceipt, ...]


def _valid_record(key: str, record: dict, strict: bool) -> bool:
    return (isinstance(record, dict) and _valid_id(key) and record.get("request_id") == key
            and _valid_id(record.get("schedule_id")) and type(record.get("schema")) is int
            and record["schema"] == 1 and record.get("coverage") in ("complete", "partial")
            and (not strict or (record.get("is_approximate") is False
                                and record.get("numerics_id") == _STRICT_ID)))


class MicroAutotuneCache:
    """Keep JSON records private so callers cannot mutate a validated winner."""

    def __init__(self, cache_dir: Path | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._ram: dict[str, dict] = {}

    def _read(self, key: str, strict: bool) -> dict | None:
        if self.cache_dir is None or not _valid_id(key):
            return None
        try:
            record = json.loads((self.cache_dir / f"{key}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            return None
        return record if _valid_record(key, record, strict) else None

    def _lookup(self, key: str, strict: bool) -> tuple[dict | None, str]:
        record = self._ram.get(key)
        if record is not None and _valid_record(key, record, strict):
            return record, "ram"
        record = self._read(key, strict)
        if record is not None:
            self._ram[key] = record
        return record, "disk"

    def lookup(self, request_id: str, *, strict_ulp: bool = True) -> dict | None:
        return deepcopy(self._lookup(request_id, strict_ulp)[0])

    def store(self, request_id: str, record: dict, *, strict_ulp: bool = True) -> bool:
        if not _valid_record(request_id, record, strict_ulp):
            return False
        if record["coverage"] == "partial":
            for previous in (self._ram.get(request_id), self._read(request_id, False)):
                if previous and previous["coverage"] == "complete":
                    return False
        self._ram[request_id] = deepcopy(record)
        if self.cache_dir is None:
            return True
        tmp = None
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile("w", encoding="utf-8", dir=self.cache_dir,
                                    delete=False) as stream:
                tmp = Path(stream.name)
                json.dump(record, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, self.cache_dir / f"{request_id}.json")
        except OSError:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
        return True


def select_winner_deterministic(receipts: list[TimingReceipt],
                                estimates: dict[str, ScheduleCostEstimate]) -> TimingReceipt | None:
    valid = [r for r in receipts if r.status == "ok" and _valid_id(r.schedule_id)
             and r.schedule_id in estimates and estimates[r.schedule_id].feasible]
    if not valid:
        return None
    best = min(valid, key=lambda r: (r.median_ns, r.mad_ns, r.schedule_id))
    # Scale by 50 to compare with 2% exactly, even for large integer clocks.
    margin = max(best.median_ns, 100 * best.mad_ns)
    return min((r for r in valid if 50 * (r.median_ns - best.median_ns) <= margin),
               key=lambda r: (r.workspace_bytes, r.launches,
                              estimates[r.schedule_id].schedule.split_k, r.schedule_id))


def _median(samples: list[int]) -> int:
    if not samples:
        return 0
    values = sorted(samples)
    n = len(values)
    return (values[(n - 1) // 2] + values[n // 2]) // 2


_Timer = Callable[[ScheduleCostEstimate], int | tuple[int, CompilerResourceReport]]


def _time_candidate(request_id: str, spec: ContractionSpec, target: TargetResourceDescriptor,
                    estimate: ScheduleCostEstimate, strict: bool, timer: _Timer,
                    warmups: int, replays: int, deadline: int) -> tuple[TimingReceipt, ScheduleCostEstimate]:
    samples = []
    warmed = 0
    status, reason = "ok", ""
    for i in range(warmups + replays):
        if time.monotonic_ns() >= deadline:
            status, reason = "budget_exceeded", "deadline"
            break
        try:
            result = timer(estimate)
            if isinstance(result, tuple):
                elapsed, report = result
                if not isinstance(report, CompilerResourceReport):
                    raise ValueError("invalid compiler report")
                if report != estimate.candidate.compiler_report:
                    candidate = replace(estimate.candidate, compiler_report=report)
                    estimate = _estimate(spec, candidate, target, strict)
                if not estimate.feasible:
                    reason = estimate.reject_reason
                    status = {"spill_bytes_nonzero": "rejected_spill",
                              "lds_exceeds_sram_cap": "rejected_lds"}.get(reason, "error")
                    break
            else:
                elapsed = result
            _count(elapsed, "elapsed_ns")
            if i < warmups:
                warmed += 1
            else:
                samples.append(elapsed)
        except Exception as exc:
            status, reason = "error", str(exc)
            break
    median = _median(samples)
    receipt = TimingReceipt(
        schedule_id=estimate.schedule_id, request_id=request_id, family=estimate.schedule.family,
        warmups=warmed, replays=len(samples), samples_ns=tuple(samples), median_ns=median,
        mad_ns=_median([abs(value - median) for value in samples]),
        workspace_bytes=estimate.split_k_traffic_bytes // 2,
        launches=2 if estimate.schedule.split_k > 1 else 1, status=status, reason=reason,
        compiler_report=estimate.candidate.compiler_report)
    return receipt, estimate


def _winner_record(winner: ScheduleCostEstimate, receipt: TimingReceipt, coverage: str) -> dict:
    candidate = winner.candidate
    return dict(schema=1, request_id=receipt.request_id, coverage=coverage,
                schedule_id=winner.schedule_id, schedule=asdict(winner.schedule),
                variant_tag=candidate.variant_tag, implementation_id=candidate.implementation_id,
                is_approximate=candidate.is_approximate, numerics_id=candidate.numerics_id,
                receipt=asdict(receipt))


def _restore(record: dict, spec: ContractionSpec, target: TargetResourceDescriptor, strict: bool,
             candidates: Iterable[ScheduleCandidate] | None,
             reports: dict[str, CompilerResourceReport] | None
             ) -> tuple[ScheduleCostEstimate, TimingReceipt] | None:
    """Rebuild from the bound identity and recheck legality against this request."""
    try:
        data = record["receipt"].copy()
        data["samples_ns"] = tuple(data["samples_ns"])
        data["family"] = ContractionFamily(data["family"])
        if data["compiler_report"] is not None:
            data["compiler_report"] = CompilerResourceReport(**data["compiler_report"])
        receipt = TimingReceipt(**data)
        schedule = ContractionSchedule(**record["schedule"])
        spec.validate_schedule(schedule)
        candidate = ScheduleCandidate(
            schedule, is_approximate=record["is_approximate"], numerics_id=record["numerics_id"],
            variant_tag=record["variant_tag"], implementation_id=record["implementation_id"],
            compiler_report=receipt.compiler_report)
        key = candidate.schedule_id
        if (key != record["schedule_id"] or key != receipt.schedule_id
                or receipt.request_id != record["request_id"] or receipt.status != "ok"
                or receipt.family != schedule.family or not receipt.samples_ns
                or receipt.replays != len(receipt.samples_ns)):
            return None
        if candidates is not None:
            current = next((c for c in candidates if c.schedule_id == key), None)
            if current is None:
                return None
            if current.compiler_report is not None:
                candidate = current
        if reports and key in reports:
            candidate = replace(candidate, compiler_report=reports[key])
        # A different compiled kernel needs a fresh measurement, even if
        # the updated register count would still allow it to run.
        if candidate.compiler_report != receipt.compiler_report:
            return None
        winner = _estimate(spec, candidate, target, strict)
        if winner.feasible:
            return winner, receipt
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return None


def autotune_contraction(spec: ContractionSpec, target: TargetResourceDescriptor, *,
                         cache: MicroAutotuneCache, timer_fn: _Timer,
                         candidates: Iterable[ScheduleCandidate] | None = None,
                         budget_ms: float = 180., warmups: int = 2, replays: int = 5,
                         split_policy: str = "default_1248", toolchain_id: str | None = None,
                         strict_ulp: bool | None = None,
                         compiler_reports: dict[str, CompilerResourceReport] | None = None
                         ) -> AutotuneResult:
    """Time individual launches cooperatively. An in-flight call must return to stop."""
    if type(budget_ms) not in (float, int) or not 0 < budget_ms <= 200:
        raise ValueError("budget_ms must be in (0, 200]")
    _count(warmups, "warmups")
    _count(replays, "replays", 1)
    start = time.monotonic_ns()
    deadline = start + int(budget_ms * 1_000_000)
    strict = is_strict_ulp(spec, strict_ulp=strict_ulp)
    key, _ = build_cache_key(spec, target, split_policy=split_policy, toolchain_id=toolchain_id,
                             strict_ulp=strict)
    record, source = cache._lookup(key, strict)
    if record is not None:
        if candidates is not None:
            candidates = tuple(candidates)
        hit = _restore(record, spec, target, strict, candidates, compiler_reports)
        if hit:
            winner, receipt = hit
            return AutotuneResult(key, True, source, record["coverage"],
                                  (time.monotonic_ns() - start) / 1e6, budget_ms,
                                  winner, receipt, (receipt,))

    shortlist = build_stratified_shortlist(spec, target, candidates, strict_ulp=strict,
                                            compiler_reports=compiler_reports)
    coverage = "complete"
    receipts, estimates = [], {}
    for estimate in shortlist:
        if time.monotonic_ns() >= deadline:
            coverage = "partial"
            break
        receipt, updated = _time_candidate(key, spec, target, estimate, strict, timer_fn,
                                           warmups, replays, deadline)
        receipts.append(receipt)
        estimates[receipt.schedule_id] = updated
        if receipt.status == "budget_exceeded" or time.monotonic_ns() >= deadline:
            coverage = "partial"
            break
    best = select_winner_deterministic(receipts, estimates)
    winner = estimates[best.schedule_id] if best else None
    if winner:
        cache.store(key, _winner_record(winner, best, coverage), strict_ulp=strict)
    return AutotuneResult(key, False, "tuned" if winner else "fallback", coverage,
                          (time.monotonic_ns() - start) / 1e6, budget_ms, winner, best, tuple(receipts))
