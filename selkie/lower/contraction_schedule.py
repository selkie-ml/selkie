"""Resource estimates, family-stratified search and local contraction timing."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import KW_ONLY, asdict, dataclass, field, replace
from hashlib import sha256
from itertools import product
import json
from math import isfinite
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import time
from types import SimpleNamespace

from ..contracts import OrderPolicy
from . import physical_pricing
from .async_pipeline import AsyncPipelinePlan, pipeline_digest, validate_pipeline
from .contraction_functor import (
    EpilogueDAG, EpilogueSlot, FunctorOpKind, MainloopSkeleton, PrologueDAG, PrologueSlot,
    ScatterMode, check_mpp_execution_scope, check_quant_legality, check_scatter_legality,
    classify_prologue_strategy, decode_fused_slot, functor_digest, scatter_traffic_bytes,
)
from .contraction_ir import (
    CodecKind, CoissueMode, ContractionFamily, ContractionSchedule, ContractionSpec, EpilogueKind, FP8Format,
)
from .hw_solver import evaluate_split_k_cost
from .kink_detector import (KinkReport, ParetoPoint, RooflineParams, StructuralKnobs,
                            Wave49KinkRecord, detect_pareto_kinks)
from .physical_pricing import SplitCostOverlay
from ..schedule import NVIDIA_ARCHES
from .plan import CUDA_BLOCK_ARCHES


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
        CodecKind.Q4_G64: CodecDequantCost(4, 2, 4, 2, 2, 64),
        CodecKind.AWQ_U4: CodecDequantCost(5, 2, 4, 2, 1, 64),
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
    sram_pool_bytes: int | None = None
    reserved_sram_bytes: int = 0
    l2_bytes: int = 0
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
    registered_implementations: tuple[RegisteredImplementation, ...] = ()


def _efficiency(limit: int) -> dict[int, float]:
    # Diminishing bandwidth gains as more waves hide memory latency.
    return {w: (w / limit) ** .5 for w in range(1, limit + 1)}


# Offline model inputs. The discrete GPU tables and the integrated and TPU
# reference profiles supply aggregate GB/s and TOP/s (converted to per-core
# rates here). Scale the SM103 partition to 18/148 cores. Missing clock,
# overlap, bandwidth and instruction costs are model assumptions.
# The logical TPU wave represents a vector of lanes sharing one VMEM pool.
_GFX_TAG = "gfx942_pass4_q4_tg8"
_TARGETS = (
    TargetResourceDescriptor(
        name="gfx942", arch="gfx942", active_cores=304, wave_size=64,
        rf_words_simd=16384, acc_rf_words_simd=16384, reg_quantum=4, min_regs=4,
        max_regs=256, sram_cap_bytes=32768, max_waves_core=32, max_waves_simd=8,
        clock_ghz=2.1, dram_gbs=4525., l2_gbs=13878., lds_gbs=40000.,
        valu_tops_core=122.7/304, matrix_tops_core=652.6/304, bar_us=.04, issue_us=1.5,
        wave_bw_table=_efficiency(8), default_toolchain_id="hip-gfx942-v1",
        # Both 60 and 64 physically fit four waves in 16384 words. Only
        # the measured 64-register variant limits this to two.
        residency_overrides=(ResidencyOverride("gfx942", "gfx942", _GFX_TAG, 64, 64, 2),)),
    TargetResourceDescriptor(
        name="l4_sm89", arch="sm89", active_cores=58, sram_cap_bytes=49152,
        max_waves_core=48, max_waves_simd=12, clock_ghz=2.04, dram_gbs=270.,
        l2_gbs=1900., lds_gbs=7500., valu_tops_core=27/58, matrix_tops_core=108/58,
        bar_us=.03, issue_us=.4, wave_bw_table=_efficiency(12),
        default_toolchain_id="cuda-sm89-v1"),
    *(TargetResourceDescriptor(
        name=f"b300_{partition}_sm103", arch="sm103", full_vs_mig=partition,
        active_cores=cores, sram_cap_bytes=232448, max_waves_core=64, max_waves_simd=16,
        sram_pool_bytes=233472, reserved_sram_bytes=1024,
        l2_bytes=15_859_712 if partition == "mig" else 128 << 20,
        max_tgs_core=32, clock_ghz=2.1, dram_gbs=6800*cores/148, l2_gbs=17000*cores/148,
        lds_gbs=32000*cores/148, valu_tops_core=.5, matrix_tops_core=1575/148,
        bar_us=.03, issue_us=.61 if partition == "mig" else .2,
        wave_bw_table=_efficiency(16), eligible_families=(_VEC, _MMA, _NAX),
        default_toolchain_id="cuda-sm103-v1")
      for partition, cores in (("mig", 18), ("full", 148))),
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


def native_rejection(spec: ContractionSpec, schedule: ContractionSchedule, arch: str) -> str:
    """Shared eligibility for lazy backend delegates and timing candidates."""
    if spec.prologue_digest or spec.epilogue_digest:
        return "unregistered_functor"
    if schedule.requires_matrix_features or schedule.cache_policy != "default":
        return "unsupported_native_transformation"
    try:
        spec.validate_schedule(schedule, arch=arch)
    except ValueError as exc:
        return str(exc)
    layout = spec.rhs_layout
    codec = layout.codec
    cuda = arch.startswith("sm")
    hip = arch.startswith("gfx")
    tpu = arch.removeprefix("tpu_") in ("v5e", "v6e")
    if cuda:
        arch = arch.replace("sm_", "sm").removesuffix("a")
        if arch not in NVIDIA_ARCHES:
            return "unsupported_native_arch"
    elif not hip and not tpu and arch not in ("apple9", "apple10", "metal40", "metal41"):
        return "unsupported_native_arch"
    if schedule.dispatch_family == _NAX and arch not in ("sm103", "apple10", "metal40", "metal41"):
        return "ineligible_family"
    if codec == CodecKind.AWQ_U4:
        return "awq_u4_zero_points_require_REG_VEC"
    if spec.epilogue.kind != EpilogueKind.NONE:
        return "native_epilogue_requires_REG_VEC"
    if codec == CodecKind.Q4_G64 and spec.k % 64:
        return "native_q4_requires_whole_groups"
    if codec == CodecKind.Q4_G64 and (layout.zero_mode == "scale_only" or layout.scale_dtype == "bf16"):
        return "native_q4_requires_affine_fp16_or_fp32"
    mx = layout.scale_dtype == "e8m0"
    if schedule.split_k > 1 and (not cuda or mx or codec in (CodecKind.Q4_G64, CodecKind.NVFP4)
                                 or schedule.split_k > spec.split_partition(schedule)[0]):
        return "unsupported_native_split_k"
    if hip and codec not in (CodecKind.BF16, CodecKind.Q4_G64, CodecKind.FP8):
        return "unsupported_native_codec"
    if tpu and codec not in (CodecKind.BF16, CodecKind.Q4_G64, CodecKind.NVFP4):
        return "unsupported_native_codec"
    if layout.fp8_format:
        expected = FP8Format.E4M3FNUZ if hip else FP8Format.E4M3FN
        if layout.fp8_format != expected or (hip and mx):
            return "unsupported_native_fp8_format"
    if mx or codec == CodecKind.NVFP4:
        if (cuda and arch not in CUDA_BLOCK_ARCHES) or (mx and layout.group_size != 32):
            return "unsupported_native_block_scaling"
        if spec.k % layout.group_size:
            return "native_block_scaling_requires_whole_groups"
    if cuda and ((codec == CodecKind.BF16 and arch == "sm75") or
                 (codec == CodecKind.FP8 and arch in ("sm75", "sm80"))):
        return "unsupported_native_codec"
    return ""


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
    tmem_cols: int = 0

    def __post_init__(self):
        _count(self.tmem_cols, "tmem_cols")
        for name in ("regs", "spill_bytes", "lds_bytes"):
            _count(getattr(self, name), name)
        for name in ("active_waves", "acc_regs"):
            if (value := getattr(self, name)) is not None:
                _count(value, name)

    def __getstate__(self):
        return [self.regs, self.spill_bytes, self.lds_bytes, self.active_waves, self.acc_regs, self.tmem_cols]

    def __setstate__(self, state):
        self.__init__(*state)  # Legacy five-field reports default to zero TMEM columns.


def check_compiler_report(report: CompilerResourceReport,
                          target: TargetResourceDescriptor, *,
                          family: ContractionFamily | None = None) -> tuple[bool, str]:
    if (family in (None, _NAX) and target.arch.replace("_", "") in ("sm103", "sm103a")
            and report.tmem_cols > 512):
        return False, "tmem_cols_exceeds_512"
    if report.spill_bytes:
        return False, "spill_bytes_nonzero"
    if report.lds_bytes > target.sram_cap_bytes - int(target.is_tpu):
        return False, "lds_exceeds_sram_cap"
    if report.regs > target.max_regs:
        return False, "register_overflow"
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
    atom_digest: str = ""
    pipeline_plan: AsyncPipelinePlan | None = None
    schedule_id: str = field(init=False)

    def __post_init__(self):
        data = dict(asdict(self.schedule), variant_tag=self.variant_tag,
                    implementation_id=self.implementation_id, is_approximate=self.is_approximate,
                    numerics_id=self.numerics_id)
        if self.atom_digest:
            data["atom_digest"] = self.atom_digest
        if self.pipeline_plan is not None:
            data["pipeline_digest"] = pipeline_digest(self.pipeline_plan)
        object.__setattr__(self, "schedule_id", _digest(data))

    @property
    def strict_ulp_safe(self) -> bool:
        return self.is_approximate is False and self.numerics_id == _STRICT_ID


@dataclass(frozen=True, slots=True)
class RegisteredImplementation:
    """Opt in one exact kernel, including its transformations, for one target and spec."""
    target_name: str
    spec_digest: str
    candidate: ScheduleCandidate
    atom_tag: str
    atom_mnk: tuple[int, int, int] | None = None
    coissue_overlap_frac: float = 0.
    pro: PrologueDAG | None = None
    epi: EpilogueDAG | None = None

    def __post_init__(self):
        if (not isinstance(self.candidate, ScheduleCandidate) or not _valid_id(self.spec_digest)
                or not all(isinstance(s, str) and s.strip() for s in (
                    self.target_name, self.atom_tag, self.candidate.implementation_id))):
            raise ValueError("registration requires target, atom, implementation and spec identity")
        if self.atom_mnk is not None:
            if type(self.atom_mnk) is not tuple or len(self.atom_mnk) != 3:
                raise ValueError("invalid atom shape")
            for dim in self.atom_mnk:
                _count(dim, "atom extent", 1)
        if (type(self.coissue_overlap_frac) not in (float, int)
                or not 0 <= self.coissue_overlap_frac <= 1
                or (self.coissue_overlap_frac and self.candidate.schedule.coissue_mode == CoissueMode.NONE)):
            raise ValueError("invalid co-issue evidence")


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
        pool = target.sram_pool_bytes or target.sram_cap_bytes
        groups = min(groups, pool // _align(lds_bytes, target.sram_quantum))
        if lds_bytes > target.sram_cap_bytes:
            groups = 0
    if schedule.waves_tg * target.wave_size > target.max_threads_tg or regs_per_thread > target.max_regs:
        groups = 0
    return Residency(rounded, groups, groups * per_simd, source)


def estimate_registers(schedule: ContractionSchedule, spec: ContractionSpec,
                       target: TargetResourceDescriptor) -> int:
    threads = schedule.waves_tg * target.wave_size
    dual = 2 if spec.epilogue.kind == EpilogueKind.DUAL_SWIGLU else 1
    # On Apple10 the ordinary matrix lowering keeps four accumulator lanes
    # and two A fragments live. B fragments share scratch with unpacking.
    matrix = (target.arch, schedule.dispatch_family) == ("apple10", _MMA)
    base, acc_lanes, buffers = (48, 4, 2) if matrix else (20, 1, 1)
    acc = _ceil(acc_lanes * dual * schedule.bm * schedule.bn, threads)
    a_frag = _ceil(buffers * schedule.bm * schedule.bk, threads)
    b_frag = _ceil(schedule.bn * schedule.bk, threads)
    unpack = 8 if target.dequant_costs[spec.rhs_layout.codec].elem_cycles else 0
    return base + acc + a_frag + max(b_frag, unpack)


def functor_target_overlay(target: TargetResourceDescriptor) -> TargetResourceDescriptor:
    """Opt-in capacities for the fused kernels, independent of legacy tuning tables."""
    if target.name == "l4_sm89":
        return replace(target, l2_bytes=48 << 20, sram_pool_bytes=102400,
                       reserved_sram_bytes=1024, sram_cap_bytes=101376)
    if target.name == "gfx942":
        return replace(target, l2_bytes=256 << 20)
    return target


def _read_tier_bandwidth_gbs(live_bytes: float, target: TargetResourceDescriptor, *,
                             alpha_pin: float = .65, rw: bool = True) -> tuple[float, float]:
    """Mix endpoint service times at the exact modeled hit fraction."""
    full = target.l2_bytes
    h = 0. if full <= 0 or live_bytes <= 0 else min(1., max(0., alpha_pin * full / live_bytes))
    profile = SimpleNamespace(l2_bytes=full, l2_gbs=target.l2_gbs, dram_read_gbs=target.dram_gbs,
                              dram_rw_gbs=target.dram_gbs, l2_tail_bytes=0, l2_tail_gbs=0)
    if full <= 0:
        return physical_pricing.read_bandwidth_gbs(0, profile, pressure_bytes=0, rw=rw), 0.
    fast = physical_pricing.read_bandwidth_gbs(full, profile, pressure_bytes=0, rw=rw)
    dram = physical_pricing.read_bandwidth_gbs(2 * full, profile, pressure_bytes=0, rw=rw)
    if h == 1.:
        return fast, h
    if h == 0.:
        return dram, h
    return 1. / (h / fast + (1. - h) / dram), h


def tier_bandwidth_bytes_per_us(live_bytes: float, target: TargetResourceDescriptor, *,
                                alpha_pin: float = .65, rw: bool = True) -> tuple[float, float]:
    gbs, h = _read_tier_bandwidth_gbs(live_bytes, target, alpha_pin=alpha_pin, rw=rw)
    return gbs * 1000., h


def compute_functor_residency(
    schedule: ContractionSchedule, target: TargetResourceDescriptor, *, regs_per_thread: int,
    lds_bytes: int = 0, variant_tag: str = "default", compiler_report: CompilerResourceReport | None = None,
    dual_acc: int = 1, tmem_chunk_regs: int = 16, acc_regs: int | None = None,
) -> tuple[Residency, str | None]:
    """Pack the usable pool once per core. Compiler totals include fragment loads."""
    target = functor_target_overlay(target)
    arch = target.arch.replace("_", "")
    _count(dual_acc, "dual_acc", 1)
    if compiler_report is not None:
        regs_per_thread, lds_bytes = compiler_report.regs, compiler_report.lds_bytes
        if compiler_report.acc_regs is not None:
            acc_regs = compiler_report.acc_regs
    if target.sram_pool_bytes:
        target = replace(target, sram_pool_bytes=target.sram_pool_bytes - target.reserved_sram_bytes)
    unified = arch == "gfx942"
    if unified:
        if acc_regs is None:
            acc_regs = 0
        _count(acc_regs, "acc_regs")
        # Replace the legacy separate banks for this path only.
        target = replace(target, rf_words_simd=32768, acc_rf_words_simd=None)
    tmem = arch in ("sm103", "sm103a") and schedule.dispatch_family == _NAX
    if tmem and dual_acc > 1 and compiler_report is None:
        _count(tmem_chunk_regs, "tmem_chunk_regs")
        regs_per_thread += tmem_chunk_regs
    res = compute_residency(schedule, target, regs_per_thread=regs_per_thread, lds_bytes=lds_bytes,
                            variant_tag=variant_tag, compiler_report=compiler_report)
    groups = res.resident_tgs_core
    per_simd = _ceil(schedule.waves_tg, target.simds_core)
    if tmem:
        min_cols = _align(dual_acc * schedule.bn, 32)
        cols = max(min_cols, compiler_report.tmem_cols if compiler_report else 0)
        groups = min(groups, 512 // cols)
        if cols > 512:
            return replace(res, resident_tgs_core=0, waves_per_simd=0), "tmem"
    if unified:
        words = _align(max(1, regs_per_thread + acc_regs), 8)
        groups = min(groups, 32768 // (64 * words) // per_simd)
        if max(regs_per_thread, acc_regs) > 256:
            groups = 0
    if arch == "apple10" and (lds_bytes > 16384 or regs_per_thread > 128):
        groups = 0
    if compiler_report and not check_compiler_report(compiler_report, target, family=schedule.dispatch_family)[0]:
        groups = 0
    return (replace(res, resident_tgs_core=groups, waves_per_simd=groups * per_simd),
            None if groups else "resources")


def eta_math(waves_per_simd: int, target: TargetResourceDescriptor, family: ContractionFamily) -> float:
    if target.is_tpu or (family == _NAX and target.arch.replace("_", "") in ("sm103", "sm103a", "apple10")):
        return 1.
    return min(1., .52 + .48 * (max(1, waves_per_simd) - 1) / 2)


def default_serial_drain_us(target: TargetResourceDescriptor, hw=None) -> float:
    sync = getattr(hw, "sync", None)
    if hasattr(sync, "serial_drain_us"):
        return float(sync.serial_drain_us)
    return 7. if target.arch == "apple10" else 0.


def coissue_overlap_phi(target: TargetResourceDescriptor, out_dtype: str) -> float:
    if target.arch == "apple10":
        if out_dtype in ("f32", "fp32"):
            return .870
        if out_dtype in ("f16", "fp16", "bf16"):
            return .697
    return 0.


_SLOT_OPS = {
    PrologueSlot.Identity: (FunctorOpKind.INPUT,),
    PrologueSlot.ScaleAffineReg: (FunctorOpKind.SCALE_AFFINE,),
    EpilogueSlot.LinearComb: (FunctorOpKind.LINEAR_COMB, FunctorOpKind.DUAL_SWIGLU),
    EpilogueSlot.WarpQuant: (FunctorOpKind.QUANT_INT8_TILE,),
    EpilogueSlot.WeightedScatter: (FunctorOpKind.SCATTER_ADD,),
}


def _check_slots(spec, s, pro, epi, *, registered=False):
    """Check slot indices and operations against the actual hashed phase."""
    if ((pro is not None and not isinstance(pro, PrologueDAG))
            or (epi is not None and not isinstance(epi, EpilogueDAG))):
        return "digest_mismatch"
    split = s.split_k > 1
    if split and (epi is not None or spec.epilogue_digest) and not s.epilogue_ops:
        return "split_k_epilogue"
    for expected, entries, dag, slots in (
        (spec.prologue_digest, s.prologue_ops, pro, PrologueSlot),
        (spec.epilogue_digest, s.epilogue_ops, epi, EpilogueSlot),
    ):
        digest = functor_digest(dag)
        if expected and not entries:
            return "digest_mismatch"
        if (registered or expected) and digest != expected:
            return "digest_mismatch"
        seen_terminal = False
        for entry in entries:
            if not digest and not entry.lstrip().startswith("["):
                continue  # Legacy registered operation name.
            try:
                skeleton, slot, index, actual = decode_fused_slot(entry)
                slot = slots(slot)
            except ValueError:
                return "digest_mismatch"
            if actual != digest or (dag is not None and index >= len(dag.nodes)):
                return "digest_mismatch"
            if dag is not None and index == len(dag.nodes) - 1:
                seen_terminal = True
            if split and slots is EpilogueSlot and slot != EpilogueSlot.PartialF32Store:
                return "split_k_epilogue"
            if (skeleton == MainloopSkeleton.SplitK_Stage1) != split:
                return "digest_mismatch"
            if slot == EpilogueSlot.PartialF32Store:
                if not split or index != len(dag.nodes) - 1:
                    return "digest_mismatch"
                continue  # The referenced terminal operation runs in the reducer.
            if dag is not None:
                op = dag.nodes[index].op
                if op not in _SLOT_OPS[slot]:
                    return "digest_mismatch"
                if op == FunctorOpKind.DUAL_SWIGLU and skeleton not in (
                        MainloopSkeleton.DualAcc_PairedRHS, MainloopSkeleton.AsyncCoissue):
                    return "digest_mismatch"
        if (registered or expected) and expected and dag is not None and not seen_terminal:
            return "digest_mismatch"
    return None


def verify_registered_functor_digests(spec: ContractionSpec, reg: RegisteredImplementation,
                                      pro=None, epi=None) -> str | None:
    if (reg.spec_digest != spec.digest()
            or pro is not None and reg.pro is not None and pro != reg.pro
            or epi is not None and reg.epi is not None and epi != reg.epi):
        return "digest_mismatch"
    return _check_slots(spec, reg.candidate.schedule, reg.pro if pro is None else pro,
                        reg.epi if epi is None else epi, registered=True)


def _dual_count(spec, epi):
    paired = epi and any(node.op == FunctorOpKind.DUAL_SWIGLU for node in epi.nodes)
    return 2 if spec.rhs_up_layout or paired else 1


def _functor_allocations(spec, s, target, dual):
    """Analytic VGPR, shared memory and accumulator counts before TMEM load chunks."""
    threads = s.waves_tg * target.wave_size
    lanes = 4 if (target.arch, s.family) == ("apple10", _MMA) else 1
    elements = lanes * s.bm * s.bn
    acc = _ceil(dual * elements, threads)
    acc_regs = 0
    regs = estimate_registers(s, spec, target)
    regs -= _ceil((2 if spec.rhs_up_layout else 1) * elements, threads)
    if target.arch.replace("_", "") in ("sm103", "sm103a") and s.family == _NAX:
        # Only one fragment of a TMEM accumulator is live at a time.
        regs += 16
    elif target.arch == "gfx942" and s.family == _MMA:
        acc_regs = acc
    else:
        regs += acc
    lds = 0 if s.family == _VEC else 2 * (s.bm + dual * s.bn) * s.bk
    if target.name == "l4_sm89" and dual == 2 and s.family == _MMA and s.bk == 32:
        # Stage-2 paired L4 kernels use two stages with eight padding elements.
        lds = 2 * 2 * (s.bm + dual * s.bn) * (s.bk + 8)
        regs = {(64, 128, 4): 244, (128, 64, 8): 125}.get((s.bm, s.bn, s.waves_tg), regs)
    return regs, _align(lds, target.sram_quantum), acc_regs


def _functor_resources(spec, s, target, dual, report):
    if report:
        regs, lds, acc_regs = report.regs, report.lds_bytes, report.acc_regs
    else:
        regs, lds, acc_regs = _functor_allocations(spec, s, target, dual)
    return compute_functor_residency(s, target, regs_per_thread=regs, lds_bytes=lds,
                                      dual_acc=dual, compiler_report=report, acc_regs=acc_regs)


def _numeric_fence_ok(pro, epi, hoist, loose):
    for node in pro.nodes if pro else ():
        if (node.op == FunctorOpKind.SCALE_AFFINE and (hoist or not loose)
                and node.fence not in ("bf16_fence_np", "bf16_fence", "fp16_rne")):
            return False
    if loose:
        return True
    for node in epi.nodes if epi else ():
        if node.op == FunctorOpKind.QUANT_INT8_TILE:
            if not node.pre_quant_fence or node.fence not in (
                    "", "rne", "fdiv.rn.f32", "pre_quant_rne_fdiv_rn", "fdiv_rn"):
                return False
        if node.op == FunctorOpKind.DUAL_SWIGLU and node.fence not in ("", "expf", "strict_expf", "fp32_expf"):
            return False
    return True


def _valid_warp_count(s, warps_m, warps_n):
    return (type(warps_m) is int and type(warps_n) is int and warps_m > 0 and warps_n > 0
            and warps_m * warps_n == s.waves_tg)


def check_functor_admissibility(
    spec: ContractionSpec, s: ContractionSchedule, target: TargetResourceDescriptor, *,
    pro: PrologueDAG | None = None, epi: EpilogueDAG | None = None, order=OrderPolicy.EXACT,
    hw=None, report=None, cost=None, execution_scope="uniform", warps_m=None, warps_n=None,
    fanout=1, store_materialized=False, uses_async_dma=None, rf_pass=True, specialized_sts=False,
    has_fence_proxy_async=False, m_in=1, stages=2, sram_free_bytes=None, async_loss_us=0.,
    r_valu_ops_us=None, is_matrix=True, fixed_rank=True, gamma_folded=False,
    standalone_fence_removed=False, t_tokens=None,
) -> str | None:
    target = functor_target_overlay(target)
    if reason := _check_slots(spec, s, pro, epi):
        return reason
    loose = order == OrderPolicy.BOUNDED and not spec.approx_firewall
    if (not loose and (gamma_folded or standalone_fence_removed)
            or not _numeric_fence_ok(pro, epi, s.hoist_zero_point, loose)):
        return "numeric_fence"
    if s.hoist_zero_point:
        try:
            spec._validate_hoist(s, order, spec.rhs_layout)
        except ValueError:
            return "numeric_fence"
    if reason := check_mpp_execution_scope(target.arch, execution_scope, *s.physical_mn, is_matrix=is_matrix):
        return reason
    if s.dispatch_family not in target.eligible_families:
        return "ineligible_family"
    try:
        spec.validate_schedule(s, order=order, arch=target.arch, functor_verified=True)
    except ValueError as exc:
        return str(exc)
    warps_m = s.waves_tg if warps_m is None else warps_m
    warps_n = 1 if warps_n is None else warps_n
    if not _valid_warp_count(s, warps_m, warps_n):
        return "warp_split"
    dual = _dual_count(spec, epi)
    if dual == 2 and epi and any(node.op == FunctorOpKind.QUANT_INT8_TILE for node in epi.nodes):
        return "unsupported_composed_epilogue"
    res, reason = _functor_resources(spec, s, target, dual, report)
    if reason:
        return reason
    if target.name == "l4_sm89" and spec.m >= 128 and res.waves_per_simd < 3:
        return "occupancy"
    if pro:
        b_x = 4 if spec.lhs_dtype == "f32" else 2
        staged = stages * (m_in * s.bm * b_x + dual * s.bn * 2) * s.bk
        if sram_free_bytes is None:
            used = report.lds_bytes if report else _functor_allocations(spec, s, target, dual)[1]
            sram_free_bytes = target.sram_cap_bytes - used
        b_tier, _ = tier_bandwidth_bytes_per_us(spec.m * spec.k * b_x, target)
        baseline = _functor_resources(spec, s, target, dual, None)[0] if report else res
        _, reason = classify_prologue_strategy(
            pro, m=spec.m, n=spec.n, k=spec.k, bm=s.bm, bn=s.bn, split_k=s.split_k, b_x=b_x,
            sram_free_bytes=sram_free_bytes,
            fanout=fanout, store_materialized=store_materialized,
            uses_async_dma=s.family != _VEC if uses_async_dma is None else uses_async_dma,
            rf_pass=rf_pass, specialized_sts=specialized_sts, has_fence_proxy_async=has_fence_proxy_async,
            stages_fit_cap=staged <= target.sram_cap_bytes,
            has_residency_cliff=res.waves_per_simd < baseline.waves_per_simd,
            issue_us=target.issue_us, drain_us=default_serial_drain_us(target, hw),
            b_tier_bytes_us=b_tier, async_loss_us=async_loss_us,
            r_valu_ops_us=(target.valu_tops_core * target.active_cores * 1e6
                           if r_valu_ops_us is None else r_valu_ops_us))
        if reason:
            return reason
    for node in epi.nodes if epi else ():
        if node.op == FunctorOpKind.QUANT_INT8_TILE:
            # Dense layouts use group_size=1 to denote no grouping.
            group = spec.rhs_layout.group_size
            if group == 1 and spec.rhs_layout.codec in (CodecKind.BF16, CodecKind.FP16):
                group = None
            reason = check_quant_legality(
                node.group_size, bn=s.bn, n=spec.n, codec_group_size=group,
                warps_m=warps_m, warps_n=warps_n,
                pre_quant_fence=node.pre_quant_fence, loose=loose)
        elif node.op == FunctorOpKind.SCATTER_ADD:
            reason = check_scatter_legality(
                node.scatter_mode, target_arch=target.arch, is_tpu=target.is_tpu, loose=loose,
                t=spec.m if t_tokens is None else t_tokens, n=spec.n, top_k=node.top_k,
                b_atomic=2 if node.scatter_mode == ScatterMode.ATOMIC_BF162 else 4,
                l2_bytes=target.l2_bytes, fixed_rank=fixed_rank)
        if reason:
            return reason
    if cost is not None and getattr(cost, "gain_us", cost) <= 0:
        return "no_gain"
    return None


@dataclass(frozen=True, slots=True)
class ScheduleCostEstimate:
    schedule_id: str
    numerics_id: str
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
        scale = {"f32": 4, "f16": 2, "bf16": 2, "e8m0": 1}.get(layout.scale_dtype, cost.scale_bytes)
        zero = cost.zero_bytes
        if layout.codec == CodecKind.Q4_G64:
            zero = 0 if layout.zero_mode == "scale_only" else scale
        size += columns * (_ceil(depth * cost.code_bits, 8) + groups * (scale + zero))
        cycles += columns * (depth * cost.elem_cycles + groups * cost.group_cycles)
    return size, cycles


@dataclass(frozen=True, slots=True)
class FunctorGainBreakdown:
    candidate_schedule: ContractionSchedule
    waves_per_simd: int
    eta_math: float
    h_l2: float
    b_tier_bytes_us: float
    body0_us: float
    bodyf_us: float
    saved_us: float
    stall_us: float
    gain_us: float
    reject_reason: str | None
    n_bar: int = 0
    epi_bytes: int = 0
    saved_bytes: int = 0
    fused_io_bytes: int = 0
    saved_launches: int = 0
    atomic_rmw_bytes: int = 0
    extra_bytes: int = 0


def _functor_body_us(spec, s, target, waves, dual, io_bytes):
    """Price compulsory traffic and issued math with independent occupancy knees."""
    active, chunk = spec.split_partition(s)
    grid = _ceil(spec.m, s.bm) * _ceil(spec.n, s.bn) * active
    q_tail = _align(grid, target.active_cores) / grid
    depth = min(spec.k, chunk * spec.leaf_k)
    tops = target.valu_tops_core if s.family == _VEC else target.matrix_tops_core
    math = 2 * dual * grid * s.bm * s.bn * depth / (tops * target.active_cores * 1e6)
    rhs, _ = _rhs_work(spec, target, spec.n, spec.k)
    if dual == 2 and not spec.rhs_up_layout:
        rhs *= 2
    lhs = spec.m * spec.k * (4 if spec.lhs_dtype == "f32" else 2)
    mem = (lhs + rhs + io_bytes) / (1000 * target.dram_gbs)
    eta_mem = target.wave_bw_table[min(max(1, waves), max(target.wave_bw_table))]
    return q_tail * max(math / eta_math(waves, target, s.family), mem / eta_mem)


def score_functor_gain(
    spec: ContractionSpec, s: ContractionSchedule, target: TargetResourceDescriptor, *,
    base_schedule: ContractionSchedule | None = None, pro: PrologueDAG | None = None,
    epi: EpilogueDAG | None = None, report: CompilerResourceReport | None = None,
    base_report: CompilerResourceReport | None = None, order=OrderPolicy.EXACT, hw=None,
    warps_m=None, warps_n=None, t_tokens=None, standalone_alu_us=None, fused_alu_us=None,
    pipe_drain_us=None, serial_drain_us=None, **guards,
) -> FunctorGainBreakdown:
    """Compare a fused tile against the same unfused contraction and standalone work.

    Time overrides are in microseconds. The baseline report describes the single
    projection kernel, including when two such projections feed a paired kernel.
    """
    target = functor_target_overlay(target)
    base = base_schedule or s
    dual = _dual_count(spec, epi)
    baseline, _ = _functor_resources(spec, base, target, 1, base_report)
    res, _ = _functor_resources(spec, s, target, dual, report)
    waves = res.waves_per_simd
    eta = eta_math(waves, target, s.family)
    m, n, k = spec.m, spec.n, spec.k
    out_b = 4 if spec.epilogue.out_dtype == "f32" else 2
    size = m * n * out_b
    # Both paths produce exactly one terminal result. Charge eliminated
    # intermediate writes/reads separately, so they never enter the body twice.
    output = size
    live = saved_bytes = launches = reads = alu_ops = duplicated_ops = 0
    n_bar = epi_bytes = atomic = extra = 0
    if pro and any(node.op == FunctorOpKind.SCALE_AFFINE for node in pro.nodes):
        dma = guards.get("uses_async_dma")
        if dma is None:
            dma = s.family != _VEC
        if (m <= 64 and not guards.get("store_materialized")
                and not (dma and guards.get("fanout", 1) > 1)):
            live += m * k * (4 if spec.lhs_dtype == "f32" else 2)
            saved_bytes += 2 * live
            launches += 1
            alu_ops += 2 * m * k
            duplicated_ops += 2 * m * k * (_ceil(n, s.bn) * s.split_k - 1)
    # Stage one only writes FP32 partials. Terminal work remains in the reducer.
    terminal = epi.nodes if epi and s.split_k == 1 else ()
    for i, node in enumerate(terminal):
        if node.op == FunctorOpKind.INPUT:
            continue
        launches += 1
        if node.op == FunctorOpKind.LINEAR_COMB:
            aux = sum(size if terminal[i - 1 - d].coord == "MN" else n * out_b for d in node.args[1:])
            reads += aux
            live += size
            saved_bytes += 2 * size + aux
            alu_ops += m * n * max(1, len(node.args) - 1)
        elif node.op == FunctorOpKind.DUAL_SWIGLU:
            live += 3 * size
            saved_bytes += 4 * size
            alu_ops += 6 * m * n
        elif node.op == FunctorOpKind.QUANT_INT8_TILE:
            live += size
            saved_bytes += 2 * size
            output = m * n + m * (n // node.group_size) * 4
            alu_ops += 5 * m * n
            # Counterfactual SMEM reduction for a split group. This remains
            # ineligible for WarpQuant even when its estimated gain is positive.
            if (_valid_warp_count(s, warps_m, warps_n) and warps_n > 1
                    and (s.bn // warps_n) % node.group_size):
                n_bar += 2
                epi_bytes += 2 * s.bm * warps_n * 4
        elif node.op == FunctorOpKind.SCATTER_ADD:
            t = m if t_tokens is None else t_tokens
            mode = node.scatter_mode
            traffic, passes = scatter_traffic_bytes(mode, t=t, n=n, top_k=node.top_k, out_elem_bytes=out_b)
            extra += traffic
            launches -= passes
            live += size
            saved_bytes += 2 * size
            output = t * n * out_b
            if mode != ScatterMode.EXCLUSIVE_GATHER:
                # The atomic RMW or the cast produces the terminal output.
                atomic += 2 * node.top_k * t * n * (2 if mode == ScatterMode.ATOMIC_BF162 else 4)
                saved_bytes += output
                output = 0
            alu_ops += m * n

    bw, h = tier_bandwidth_bytes_per_us(live, target)
    drain = default_serial_drain_us(target, hw) if serial_drain_us is None else serial_drain_us
    rate = guards.get("r_valu_ops_us") or target.valu_tops_core * target.active_cores * 1e6
    if s.split_k > 1 and not launches:
        standalone_alu_us = fused_alu_us = 0.
    if standalone_alu_us is None:
        standalone_alu_us = alu_ops / rate
    if fused_alu_us is None:
        fused_alu_us = (alu_ops + duplicated_ops) / rate + guards.get("async_loss_us", 0.)
    saved = launches * (target.issue_us + drain) + max(saved_bytes / bw, standalone_alu_us)
    body0 = _functor_body_us(spec, base, target, baseline.waves_per_simd, dual, output)
    bodyf = _functor_body_us(spec, s, target, waves, dual, output + reads)
    if s.split_k > 1:
        bodyf += 2 * spec.workspace_bytes(s) / (1000 * target.dram_gbs) + target.issue_us + drain
    # Auxiliary passes and atomic service cannot hide under matrix issue.
    bodyf += extra / bw + atomic / (1000 * target.l2_gbs)
    ctas = _ceil(m, s.bm) * _ceil(n, s.bn) * spec.split_partition(s)[0]
    b_lds = target.lds_gbs * 1000 / target.active_cores
    if pipe_drain_us is None:
        # Stage-2 L4 split row-max exposed ~24 us across five rounds of two barriers.
        pipe_drain_us = 2.4 if target.name == "l4_sm89" else target.bar_us
    phi = (coissue_overlap_phi(target, spec.epilogue.out_dtype)
           if s.coissue_mode == CoissueMode.SAME_TG_SIMT_EPILOGUE else 0.)
    stall = _ceil(ctas, target.active_cores) * (n_bar * pipe_drain_us + epi_bytes / b_lds)
    stall += (1 - phi) * fused_alu_us
    gain = body0 + saved - bodyf - stall
    reason = check_functor_admissibility(
        spec, s, target, pro=pro, epi=epi, order=order, hw=hw, report=report, cost=gain,
        warps_m=warps_m, warps_n=warps_n, t_tokens=t_tokens, **guards)
    if reason == "warp_split" and n_bar and gain <= 0:
        reason = "no_gain"
    return FunctorGainBreakdown(s, waves, eta, h, bw, body0, bodyf, saved, stall, gain, reason,
                                n_bar, epi_bytes, saved_bytes, output + reads, launches, atomic, extra)


def select_rebalanced_schedule(
    spec: ContractionSpec, base_schedule: ContractionSchedule, target: TargetResourceDescriptor, *,
    pro: PrologueDAG | None = None, epi: EpilogueDAG | None = None,
    reports: dict[tuple[int, int, int], CompilerResourceReport] | None = None,
    report: CompilerResourceReport | None = None, **options,
) -> tuple[FunctorGainBreakdown | None, tuple[FunctorGainBreakdown, ...]]:
    """Compare both aspects independently. A single report covers only the original
    tile. Per-tile reports are keyed by (BM, BN, waves_tg) and take precedence.
    """
    s = base_schedule
    tiles = [(s.bm, s.bn, s.waves_tg), (2 * s.bm, s.bn // 2, 2 * s.waves_tg)]
    scored = []
    for bm, bn, waves in tiles:
        if (bn < 8 or any(x & (x - 1) for x in (bm, bn, waves))
                or waves * target.wave_size > target.max_threads_tg):
            continue
        candidate = replace(s, bm=bm, bn=bn, waves_tg=waves)
        evidence = (reports or {}).get((bm, bn, waves), report if candidate == s else None)
        scored.append(score_functor_gain(spec, candidate, target, base_schedule=s, pro=pro, epi=epi,
                                         report=evidence, **options))
    winner = max((b for b in scored if b.reject_reason is None), key=lambda b: b.gain_us, default=None)
    return winner, tuple(scored)


def _estimate(spec: ContractionSpec, candidate: ScheduleCandidate,
              target: TargetResourceDescriptor, strict: bool, numerics_id: str | None = None, *,
              registered: RegisteredImplementation | None = None,
              split_overlay: SplitCostOverlay | None = None, working_set_bytes: float = 0.
              ) -> ScheduleCostEstimate:
    s, report = candidate.schedule, candidate.compiler_report
    fused = bool(spec.prologue_digest or spec.epilogue_digest)
    if fused:
        target = functor_target_overlay(target)
    family = s.dispatch_family
    vector = family == _VEC and s.stage_b == "reg"
    dual = 2 if spec.epilogue.kind == EpilogueKind.DUAL_SWIGLU else 1
    active, chunk = spec.split_partition(s)
    traffic = 2 * spec.workspace_bytes(s)
    width = s.bn
    if not target.is_tpu and spec.epilogue.kind == EpilogueKind.ARGMAX_PARTIAL and s.split_k == 1:
        width = target.wave_size * s.waves_tg
    grid = _ceil(spec.m, s.bm) * _ceil(spec.n, width) * active
    q = _ceil(grid, target.active_cores)
    staged = 0 if vector else 2 * (s.bm + dual * s.bn) * s.bk
    regs = report.regs if report else estimate_registers(s, spec, target)
    lds = report.lds_bytes if report else _align(staged, target.sram_quantum)
    acc_regs = None
    if fused and report is None:
        regs, lds, acc_regs = _functor_allocations(spec, s, target, dual)
    overflow = max(0, regs - target.max_regs)
    reason = s.dispatch_rejection
    if fused and registered is None:
        reason = "unregistered_functor"
    elif registered is not None:
        if registered.target_name != target.name or registered.candidate.schedule_id != candidate.schedule_id:
            reason = "digest_mismatch"
        else:
            reason = verify_registered_functor_digests(spec, registered) or reason
            if fused and not reason:
                reason = check_functor_admissibility(
                    spec, s, target, pro=registered.pro, epi=registered.epi,
                    order=OrderPolicy.EXACT if strict else OrderPolicy.BOUNDED,
                    report=report) or reason
    plan = candidate.pipeline_plan
    if plan is not None:
        numerics_id = numerics_id or spec.digest()
        try:
            validate_pipeline(plan)
            if plan.spec_digest != numerics_id:
                raise ValueError("pipeline contraction mismatch")
            if (plan.target != target.arch or plan.partition not in ("na", target.full_vs_mig)
                    or plan.cta_mnk != (s.bm, s.bn, s.bk) or plan.dequant_site != s.dequant_site):
                raise ValueError("pipeline target or tile mismatch")
            if candidate.atom_digest and plan.atom_digest != candidate.atom_digest:
                raise ValueError("pipeline atom mismatch")
            cap = plan.configured_bytes
            if not target.is_tpu and target.arch != "sm89":
                cap = min(cap, target.sram_cap_bytes)
            target = replace(target, sram_cap_bytes=cap)
            if report:
                # The compiler reports kernel storage, excluding the device reservation.
                lds = _align(report.lds_bytes + plan.reservation_bytes, plan.allocation_quantum)
        except ValueError as exc:
            reason = str(exc)
        # Compiler feedback can raise the allocation, never erase staged storage.
        lds = max(plan.total_sram_bytes, lds if report else 0)
        if report:
            report = replace(report, lds_bytes=lds)
    if report and not reason:
        reason = check_compiler_report(report, target, family=family)[1]
    if not reason:
        if strict and (not candidate.strict_ulp_safe or s.hoist_zero_point):
            reason = "strict_ulp_required"
        elif family not in target.eligible_families:
            reason = "ineligible_family"
        elif overflow:
            reason = "register_overflow"
        elif lds > target.sram_cap_bytes - int(target.is_tpu):
            reason = "lds_exceeds_sram_cap"
        elif registered is None and (family != _VEC or s.cache_policy != "default"):
            reason = native_rejection(spec, s, target.arch)
    if fused:
        # Remove any device reservation already included in the pipeline total
        # before packing kernel allocations into the remaining per-core pool.
        kernel_lds = lds - min(plan.reservation_bytes, target.reserved_sram_bytes) if plan else lds
        kernel_report = replace(report, lds_bytes=kernel_lds) if report and plan else report
        occupancy, failure = compute_functor_residency(
            s, target, regs_per_thread=regs, lds_bytes=kernel_lds, dual_acc=dual, acc_regs=acc_regs,
            variant_tag=candidate.variant_tag, compiler_report=kernel_report)
        if failure and not reason:
            reason = failure
        if not reason and target.name == "l4_sm89" and spec.m >= 128 and occupancy.waves_per_simd < 3:
            reason = "occupancy"
    else:
        occupancy = compute_residency(s, target, regs_per_thread=regs, lds_bytes=lds,
                                      variant_tag=candidate.variant_tag, compiler_report=report)
    resident = occupancy.resident_tgs_core
    if not resident and not reason:
        reason = "zero_residency"
    if plan is not None and resident < plan.min_occ and not reason:
        reason = "below_min_occ"
    common = dict(
        schedule_id=candidate.schedule_id, numerics_id=numerics_id or spec.digest(), schedule=s, candidate=candidate,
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

    depth = min(spec.k, chunk * spec.leaf_k)
    rhs, cycles = _rhs_work(spec, target, width, depth)
    lhs = s.bm * depth * (4 if spec.lhs_dtype == "f32" else 2)
    output = s.bm * width * (4 if spec.epilogue.out_dtype == "f32" else 2) / active
    if spec.epilogue.kind == EpilogueKind.ARGMAX_PARTIAL:
        output = s.bm * (width // 32) * 8 / active
    # Convert aggregate GB/s to bytes/us per core. Repeated input reads
    # still consume cache bandwidth even when DRAM traffic is amortized.
    bandwidth = target.dram_gbs * 1000 / target.active_cores
    cache_bw = target.l2_gbs * 1000 / target.active_cores
    unique = rhs / _ceil(spec.m, s.bm) + lhs / _ceil(spec.n, width) + output
    per_group = max(unique / bandwidth, (rhs + lhs + output) / cache_bw)
    mem = per_group * (full * service(resident) + service(rem))
    tops = target.valu_tops_core if family == _VEC else target.matrix_tops_core
    math = q * 2 * dual * s.bm * width * depth / (tops * 1e6)
    deq = q * cycles / (target.simds_core * target.wave_size * target.clock_ghz * 1000)
    shared = 0.
    if vector:
        tile = math + deq
    else:
        steps = q * _ceil(depth, s.bk)
        shared = steps * (2 * lds * target.active_cores / (1000 * target.lds_gbs) + target.bar_us)
        tile = max(math, deq) + (1 - target.overlap_pipe) * min(math, deq) + shared
    workspace_us = traffic / (1000 * target.dram_gbs)
    merge = workspace_us + (target.issue_us if traffic else 0.)
    if split_overlay:
        # Service is measured per resident wave. The final grid tail and
        # device-wide join are priced separately from in-group barriers.
        service_factor = (full * service(resident) + service(rem)) / q
        # The serial floor divides K by active. Price the longest padded-tree partition.
        cost = evaluate_split_k_cost(
            grid=grid // active, cores=target.active_cores, split_k=active, m=spec.m, n=spec.n, k=depth * active,
            acc_bytes=4 * dual, weight_bytes=rhs * _ceil(spec.n, width) * active,
            replicated_input_bytes=lhs * _ceil(spec.m, s.bm), output_bytes=output * grid,
            t_tile_us=tile / q, dram_read_gbs=target.dram_gbs / service_factor,
            l2_gbs=target.l2_gbs, l2_bytes=target.l2_bytes, working_set_bytes=working_set_bytes,
            issue_us=target.issue_us, alu_tops=target.valu_tops_core * target.active_cores / dual,
            rho=target.overlap_mem, split_overlay=split_overlay)
        mem = max(cost.memory_us, (rhs + lhs + output) * grid / (1000 * target.l2_gbs))
        tile, merge = cost.compute_us, cost.join_us
        if active == 1 and traffic:
            # A requested split still emits a reducer for the single partial.
            issue = target.issue_us if split_overlay.issue_us is None else split_overlay.issue_us
            merge = workspace_us + split_overlay.barrier_drain_us + issue
    total = target.issue_us + max(mem, tile) + (1 - target.overlap_mem) * min(mem, tile) + merge
    if split_overlay and cost.serial_k_us:
        # Preserve the per-threadgroup floor after accounting for repeated L2 reads.
        total = max(total, target.issue_us + cost.serial_k_us + merge)
    return ScheduleCostEstimate(**common, full_waves=full, tail_tgs=rem, wave_tail_factor=padding,
                                t_mem_us=mem, t_math_us=math, t_deq_us=deq,
                                t_lds_us=shared, t_merge_us=merge, total_us=total)


def estimate_schedule_cost(spec: ContractionSpec, schedule: ContractionSchedule,
                           target: TargetResourceDescriptor, *,
                           compiler_report: CompilerResourceReport | None = None,
                           pipeline_plan: AsyncPipelinePlan | None = None, atom_digest: str = "",
                           variant_tag: str = "default", is_approximate: bool = False,
                           strict_ulp_safe: bool = True, strict_ulp: bool | None = None,
                           split_overlay: SplitCostOverlay | None = None, working_set_bytes: int = 0
                           ) -> ScheduleCostEstimate:
    spec._validate_arithmetic(schedule, arch=target.arch)
    if split_overlay:
        split_overlay.validate_sku(target.name)
    candidate = ScheduleCandidate(schedule, compiler_report=compiler_report, variant_tag=variant_tag,
                                  pipeline_plan=pipeline_plan, atom_digest=atom_digest,
                                  is_approximate=is_approximate or not strict_ulp_safe)
    return _estimate(spec, candidate, target, is_strict_ulp(spec, strict_ulp=strict_ulp),
                     split_overlay=split_overlay, working_set_bytes=working_set_bytes)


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
            if not vector and native_rejection(spec, schedule, target.arch):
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
                               compiler_reports: dict[str, CompilerResourceReport] | None = None,
                               split_overlay: SplitCostOverlay | None = None
                               ) -> list[ScheduleCostEstimate]:
    """Reserve family slots, diversify within 2% of the fastest, then anchor and refill."""
    _count(max_candidates, "max_candidates", 1)
    if max_candidates > 8:
        raise ValueError("max_candidates must be <= 8")
    if split_overlay:
        split_overlay.validate_sku(target.name)
    strict = is_strict_ulp(spec, strict_ulp=strict_ulp)
    if candidates is None:
        candidates = enumerate_default_candidates(spec, target, include_approximate=not strict)
    pools = {family: [] for family in target.eligible_families}
    # Compiler feedback belongs to the identity, even if another copy lacks it.
    unique = {}
    conflicting = set()
    for candidate in candidates:
        key = candidate.schedule_id
        if compiler_reports and key in compiler_reports:
            candidate = replace(candidate, compiler_report=compiler_reports[key])
        previous = unique.get(key)
        if previous is None or previous.compiler_report is None:
            unique[key] = candidate
        elif candidate.compiler_report and candidate.compiler_report != previous.compiler_report:
            conflicting.add(key)
    numerics_id = spec.digest()
    for key, candidate in unique.items():
        if key in conflicting or (strict and not candidate.strict_ulp_safe):
            continue
        try:
            spec.validate_schedule(candidate.schedule)
        except ValueError:
            continue
        estimate = _estimate(spec, candidate, target, strict, numerics_id, split_overlay=split_overlay)
        if estimate.feasible:
            pools[estimate.schedule.dispatch_family].append(estimate)

    quotas = {_VEC: 3, _MMA: 2, _NAX: 2}
    picked = []
    used = {family: set() for family in pools}

    def take(item):
        family = item.schedule.dispatch_family
        pools[family].remove(item)
        used[family].add(_shape(item))
        quotas[family] -= 1
        picked.append(item)

    # Reserve a first turn for each family even at very small M.
    for family, pool in pools.items():
        pool.sort(key=lambda item: (item.total_us, item.schedule_id))
        if pool and len(picked) < max_candidates:
            first = pool[0]
            if family != _VEC and (spec.m >= 16 or spec.rhs_layout.codec == CodecKind.Q4_G64):
                # Small matrix tiles can otherwise consume every reserved slot.
                first = next((e for e in pool if e.schedule.bm >= 16), first)
                if spec.rhs_layout.codec == CodecKind.Q4_G64:
                    first = next((e for e in pool if e.candidate.implementation_id), first)
            take(first)
    while len(picked) < max_candidates:
        options = [item for family, pool in pools.items() if quotas[family] > 0 for item in pool]
        if not options:
            break
        limit = min(item.total_us for item in options) * 1.02
        take(min((item for item in options if item.total_us <= limit),
                 key=lambda item: (_shape(item) in used[item.schedule.dispatch_family],
                                   item.total_us, item.schedule_id)))

    def anchor(item):
        return item.schedule.dispatch_family == _VEC and item.schedule.bm == spec.m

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


def _cache_payload(obj):
    """Preserve legacy report identities, including reports nested in registrations."""
    def fields(items):
        data = dict(items)
        if data.get("tmem_cols") == 0:
            del data["tmem_cols"]
        for phase in ("pro", "epi"):
            if data.get(phase) is None:
                data.pop(phase, None)
        return data

    return asdict(obj, dict_factory=fields)


def build_cache_key(spec: ContractionSpec, target: TargetResourceDescriptor, *,
                    split_policy: str = "default_1248", toolchain_id: str | None = None,
                    atom_digest: str = "", pipeline_digest: str = "",
                    split_overlay: SplitCostOverlay | None = None,
                    strict_ulp: bool | None = None) -> tuple[str, dict[str, object]]:
    fmt = spec.rhs_layout.fp8_format
    payload = dict(numerics_id=spec.digest(), arch=target.arch, active_cores=target.active_cores,
                   lhs_dtype=spec.lhs_dtype, out_dtype=spec.epilogue.out_dtype,
                   rhs_up_codec=spec.rhs_up_layout.codec.value if spec.rhs_up_layout else None,
                   atom_digest=atom_digest, pipeline_digest=pipeline_digest,
                   full_vs_mig=target.full_vs_mig, codec=spec.rhs_layout.codec.value,
                   fp8_format=fmt.value if fmt else None, m_bucket=m_bucket(spec.m),
                   n=spec.n, k=spec.k, epilogue=spec.epilogue.kind.value,
                   strict_ulp=is_strict_ulp(spec, strict_ulp=strict_ulp),
                   split_policy=split_policy,
                   toolchain_id=target.default_toolchain_id if toolchain_id is None else toolchain_id)
    if split_overlay:
        payload["split_overlay"] = asdict(split_overlay)
    if target.registered_implementations:
        payload["implementations"] = sorted(_digest(_cache_payload(r)) for r in target.registered_implementations)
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
                                estimates: dict[str, ScheduleCostEstimate], *,
                                codec: CodecKind | None = None) -> TimingReceipt | None:
    valid = [r for r in receipts if r.status == "ok" and _valid_id(r.schedule_id)
             and r.schedule_id in estimates and estimates[r.schedule_id].feasible]
    if not valid:
        return None
    if codec == CodecKind.Q4_G64:
        # A workspace tie-break must never reverse a measured native/vector win.
        vectors = [r for r in valid if estimates[r.schedule_id].schedule.dispatch_family == _VEC]
        native = [r for r in valid if estimates[r.schedule_id].schedule.dispatch_family != _VEC]
        if vectors and native:
            v, n = min(r.median_ns for r in vectors), min(r.median_ns for r in native)
            valid = ([r for r in native if r.median_ns < v] if n < v else
                     [r for r in vectors if r.median_ns <= n])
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
                    warmups: int, replays: int, deadline: int,
                    split_overlay: SplitCostOverlay | None = None) -> tuple[TimingReceipt, ScheduleCostEstimate]:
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
                    estimate = _estimate(spec, candidate, target, strict, split_overlay=split_overlay)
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
        schedule_id=estimate.schedule_id, request_id=request_id, family=estimate.schedule.dispatch_family,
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
             reports: dict[str, CompilerResourceReport] | None,
             split_overlay: SplitCostOverlay | None = None
             ) -> tuple[ScheduleCostEstimate, TimingReceipt] | None:
    """Rebuild from the bound identity and recheck legality against this request."""
    try:
        data = record["receipt"].copy()
        data["samples_ns"] = tuple(data["samples_ns"])
        data["family"] = ContractionFamily(data["family"])
        if data["compiler_report"] is not None:
            data["compiler_report"] = CompilerResourceReport(**data["compiler_report"])
        receipt = TimingReceipt(**data)
        schedule = ContractionSchedule.from_dict(record["schedule"])
        spec.validate_schedule(schedule)
        current = None
        if candidates is not None:
            current = next((c for c in candidates if c.schedule_id == receipt.schedule_id), None)
            if current is None:
                return None
        candidate = ScheduleCandidate(
            schedule, is_approximate=record["is_approximate"], numerics_id=record["numerics_id"],
            atom_digest=current.atom_digest if current else "",
            pipeline_plan=current.pipeline_plan if current else None,
            variant_tag=record["variant_tag"], implementation_id=record["implementation_id"],
            compiler_report=receipt.compiler_report)
        key = candidate.schedule_id
        if (key != record["schedule_id"] or key != receipt.schedule_id
                or receipt.request_id != record["request_id"] or receipt.status != "ok"
                or receipt.family != schedule.dispatch_family or not receipt.samples_ns
                or receipt.workspace_bytes != spec.workspace_bytes(schedule)
                or receipt.launches != 1 + (schedule.split_k > 1)
                or receipt.replays != len(receipt.samples_ns)):
            return None
        if current is not None and current.compiler_report is not None:
            candidate = current
        if reports and key in reports:
            candidate = replace(candidate, compiler_report=reports[key])
        # A different compiled kernel needs a fresh measurement, even if
        # the updated register count would still allow it to run.
        if candidate.compiler_report != receipt.compiler_report:
            return None
        winner = _estimate(spec, candidate, target, strict, split_overlay=split_overlay)
        if winner.feasible:
            return winner, receipt
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return None


def _search_digest(values: Iterable[str]) -> str:
    """Keep single-identity requests addressable through build_cache_key."""
    unique = sorted(set(values))
    if not unique:
        return ""
    return unique[0] if len(unique) == 1 else _digest(dict(identities=unique))


def autotune_contraction(spec: ContractionSpec, target: TargetResourceDescriptor, *,
                         cache: MicroAutotuneCache, timer_fn: _Timer,
                         candidates: Iterable[ScheduleCandidate] | None = None,
                         budget_ms: float = 180., warmups: int = 2, replays: int = 5,
                         split_policy: str = "default_1248", toolchain_id: str | None = None,
                         strict_ulp: bool | None = None,
                         compiler_reports: dict[str, CompilerResourceReport] | None = None,
                         split_overlay: SplitCostOverlay | None = None
                         ) -> AutotuneResult:
    """Time individual launches cooperatively. An in-flight call must return to stop."""
    if type(budget_ms) not in (float, int) or not 0 < budget_ms <= 200:
        raise ValueError("budget_ms must be in (0, 200]")
    _count(warmups, "warmups")
    _count(replays, "replays", 1)
    if split_overlay:
        split_overlay.validate_sku(target.name)
    start = time.monotonic_ns()
    deadline = start + int(budget_ms * 1_000_000)
    strict = is_strict_ulp(spec, strict_ulp=strict_ulp)
    # A previous winner may still be legal while a new challenger is faster.
    # Bind coverage to the unordered search space, including resource feedback.
    if candidates is not None:
        candidates = tuple(candidates)
    key, _ = build_cache_key(
        spec, target, split_policy=split_policy, toolchain_id=toolchain_id, strict_ulp=strict,
        split_overlay=split_overlay,
        atom_digest=_search_digest(c.atom_digest for c in candidates or ()),
        pipeline_digest=_search_digest(pipeline_digest(c.pipeline_plan) if c.pipeline_plan else ""
                                       for c in candidates or ()))
    search_id = _digest(dict(
        target=_cache_payload(target),
        candidates=None if candidates is None else sorted({
            _digest(dict(id=c.schedule_id, report=_cache_payload(c.compiler_report) if c.compiler_report else None))
            for c in candidates}),
        reports={k: _cache_payload(v) for k, v in (compiler_reports or {}).items()}))
    record, source = cache._lookup(key, strict)
    if record and record.get("search_id") == search_id and record["coverage"] == "complete":
        hit = _restore(record, spec, target, strict, candidates, compiler_reports, split_overlay=split_overlay)
        if hit:
            winner, receipt = hit
            return AutotuneResult(key, True, source, record["coverage"],
                                  (time.monotonic_ns() - start) / 1e6, budget_ms,
                                  winner, receipt, (receipt,))

    shortlist = build_stratified_shortlist(spec, target, candidates, strict_ulp=strict,
                                            compiler_reports=compiler_reports, split_overlay=split_overlay)
    coverage = "complete"
    receipts, estimates = [], {}
    for estimate in shortlist:
        if time.monotonic_ns() >= deadline:
            coverage = "partial"
            break
        receipt, updated = _time_candidate(key, spec, target, estimate, strict, timer_fn,
                                           warmups, replays, deadline, split_overlay=split_overlay)
        receipts.append(receipt)
        estimates[receipt.schedule_id] = updated
        if receipt.status == "budget_exceeded" or time.monotonic_ns() >= deadline:
            coverage = "partial"
            break
    best = select_winner_deterministic(receipts, estimates, codec=spec.rhs_layout.codec)
    winner = estimates[best.schedule_id] if best else None
    if winner:
        record = _winner_record(winner, best, coverage)
        record["search_id"] = search_id
        cache.store(key, record, strict_ulp=strict)
    return AutotuneResult(key, False, "tuned" if winner else "fallback", coverage,
                          (time.monotonic_ns() - start) / 1e6, budget_ms, winner, best, tuple(receipts))


@dataclass(frozen=True, slots=True)
class BatchEnvelopePoint:
    batch: int
    winner: ScheduleCostEstimate
    fallbacks: tuple[ScheduleCostEstimate, ...]
    rejected: tuple[tuple[str, str], ...]
    receipt: TimingReceipt | None
    traffic_bytes: float
    roof_latency_ms: float
    workspace_bytes: int
    knobs: StructuralKnobs

    @property
    def predicted_us(self) -> float:
        return self.winner.total_us

    @property
    def measured_us(self) -> float | None:
        return self.receipt.median_ns / 1000 if self.receipt else None

    @property
    def latency_ms(self) -> float:
        return (self.measured_us if self.receipt else self.predicted_us) / 1000

    @property
    def eff_bw_gbs(self) -> float:
        return self.traffic_bytes / (1e6 * self.latency_ms)


@dataclass(frozen=True, slots=True)
class ParetoEnvelopeReport:
    points: tuple[BatchEnvelopePoint, ...]
    kink_report: KinkReport
    continuity_ok: bool
    wave49_record: Wave49KinkRecord
    retried_batches: tuple[int, ...]


def _expanded_candidates(target, registrations):
    # Only registered implementations may add transposition, nondefault
    # cache policy, hoisting, co-issue or fused prologue/epilogue operations.
    for registration in registrations.values():
        yield registration.candidate
    for family in target.eligible_families:
        vector = family == _VEC
        rows = (1, 2, 4, 8) if vector else (4, 8, 16, 32, 64)
        for bm, bn, bk, split in product(rows, (8, 16, 32, 64, 128), (32, 64), (1, 2, 4, 8)):
            yield ScheduleCandidate(ContractionSchedule(
                family, bm, bn, bk, split, 4, stage_b="reg" if vector else "sram"))


def _envelope_point(spec, target, roofline, candidates, receipts, split_overlay, strict_ulp, expand):
    strict = is_strict_ulp(spec, strict_ulp=strict_ulp)
    digest = spec.digest()
    traffic = roofline.traffic_bytes(spec.m)
    roof = roofline.latency_ms(spec.m)
    if not all(isfinite(v) and v > 0 for v in (traffic, roof)):
        raise ValueError("the envelope requires positive finite traffic and roof latency")
    registrations = {}
    for r in target.registered_implementations:
        if r.target_name == target.name and r.spec_digest == digest:
            key = r.candidate.schedule_id
            if key in registrations and registrations[key] != r:
                raise ValueError("conflicting implementation registrations")
            registrations[key] = r

    pool = {}
    rejected = {}
    for c in candidates:
        key = c.schedule_id
        previous = pool.get(key)
        if previous and previous.compiler_report:
            if c.compiler_report and c.compiler_report != previous.compiler_report:
                rejected[key] = "conflicting compiler reports"
            continue
        pool[key] = c
    if expand:
        for c in _expanded_candidates(target, registrations):
            pool.setdefault(c.schedule_id, c)

    request_id, _ = build_cache_key(
        spec, target, strict_ulp=strict, split_overlay=split_overlay,
        atom_digest=_search_digest(c.atom_digest for c in candidates),
        pipeline_digest=_search_digest(pipeline_digest(c.pipeline_plan) if c.pipeline_plan else ""
                                       for c in candidates))
    measured = {}
    for receipt in receipts:
        key = receipt.schedule_id
        if key not in pool:
            continue
        if receipt.request_id and receipt.request_id != request_id:
            raise ValueError("timing receipt request mismatch")
        if receipt.status != "ok":
            rejected[key] = receipt.reason or receipt.status
            continue
        if not receipt.median_ns:
            rejected[key] = "zero latency"
            continue
        if receipt.family != pool[key].schedule.family:
            rejected[key] = "timing receipt family mismatch"
            continue
        if key in measured and measured[key] != receipt:
            raise ValueError("ambiguous timing receipts")
        measured[key] = receipt

    estimates = {}
    for key, c in pool.items():
        if key in rejected:
            continue
        registration = registrations.get(key)
        if registration is None and (spec.prologue_digest or spec.epilogue_digest):
            rejected[key] = "unregistered_functor"
            continue
        receipt = measured.get(key)
        reports = {report for report in (
            c.compiler_report, registration.candidate.compiler_report if registration else None,
            receipt.compiler_report if receipt else None) if report is not None}
        if len(reports) > 1:
            rejected[key] = "conflicting compiler reports"
            continue
        if reports:
            c = replace(c, compiler_report=reports.pop())
        try:
            # _estimate checks registration and slot identity before accepting a candidate.
            spec.validate_schedule(c.schedule, arch=target.arch, functor_verified=registration is not None,
                                   atom_mnk=registration.atom_mnk if registration else None)
        except ValueError as exc:
            rejected[key] = str(exc)
            continue
        estimate = _estimate(spec, c, target, strict, digest, registered=registration,
                             split_overlay=split_overlay, working_set_bytes=traffic)
        if estimate.feasible:
            estimates[key] = estimate
        else:
            rejected[key] = estimate.reject_reason
    if not estimates:
        raise ValueError(f"no feasible schedule at batch {spec.m}: {sorted(set(rejected.values()))}")

    def rank(e):
        receipt = measured.get(e.schedule_id)
        return (receipt is None, receipt.median_ns / 1000 if receipt else e.total_us,
                spec.workspace_bytes(e.schedule), e.schedule_id)

    winner, *fallbacks = sorted(estimates.values(), key=rank)
    s = winner.schedule
    registration = registrations.get(winner.schedule_id)
    sync = "none"
    if s.split_k > 1:
        sync = "ltw_slab" if split_overlay and not split_overlay.two_stage else "two_stage"
    knobs = StructuralKnobs(
        registration.atom_tag if registration else winner.candidate.atom_digest or s.family.value,
        s.family.value, s.bm, s.bn, s.bk, s.split_k, s.waves_tg, s.transpose_mn,
        s.hoist_zero_point, s.cache_policy, sync, s.coissue_mode.value,
        registration.coissue_overlap_frac if registration else 0.)
    return BatchEnvelopePoint(spec.m, winner, tuple(fallbacks), tuple(sorted(rejected.items())),
                              measured.get(winner.schedule_id), traffic, roof, spec.workspace_bytes(s), knobs)


def evaluate_pareto_envelope(
    specs: Iterable[ContractionSpec] | dict[int, ContractionSpec],
    target: TargetResourceDescriptor, *, roofline: RooflineParams,
    candidates_by_batch: dict[int, Iterable[ScheduleCandidate]] | None = None,
    receipts_by_batch: dict[int, Iterable[TimingReceipt]] | None = None,
    split_overlay: SplitCostOverlay | None = None, strict_ulp: bool | None = None,
    sku_id: str = "",
) -> ParetoEnvelopeReport:
    """Choose each batch independently, then expand each anomalous endpoint once."""
    sku_id = sku_id or target.name
    if split_overlay:
        split_overlay.validate_sku(sku_id)
    pairs = specs.items() if isinstance(specs, dict) else ((s.m, s) for s in specs)
    sweep = {}
    for batch, spec in pairs:
        if type(batch) is not int or batch != spec.m or batch in sweep:
            raise ValueError("expected unique batch sizes matching spec.m")
        sweep[batch] = spec
    if len(sweep) < 2:
        raise ValueError("at least two batches required")
    candidates = {b: tuple(cs) for b, cs in (candidates_by_batch or {}).items()}
    receipts = {b: tuple(rs) for b, rs in (receipts_by_batch or {}).items()}

    def choose(b, expand):
        if b not in candidates:
            candidates[b] = tuple(enumerate_default_candidates(sweep[b], target))
        return _envelope_point(sweep[b], target, roofline, candidates[b], receipts.get(b, ()),
                               split_overlay, strict_ulp, expand)

    points = {b: choose(b, False) for b in sorted(sweep)}
    retried = set()
    while True:
        report = detect_pareto_kinks(
            (ParetoPoint(p.batch, p.latency_ms, p.eff_bw_gbs, roof_latency_ms=p.roof_latency_ms,
                         label=sku_id) for p in points.values()), roofline=roofline, policy="envelope")
        pending = set(report.flagged_batches) - retried
        if not pending:
            break
        for b in sorted(pending):
            retry = choose(b, True)
            if retry.latency_ms <= points[b].latency_ms:
                points[b] = retry
        retried.update(pending)

    workload = _digest(dict(specs=[sweep[b].digest() for b in points], roofline=asdict(roofline)))
    record = Wave49KinkRecord(sku_id, workload, report, tuple((b, p.knobs) for b, p in points.items()),
                              tuple((f.batch, 1000 * max(0., f.delta_ms or 0.)) for f in report.findings))
    return ParetoEnvelopeReport(tuple(points.values()), report, not report.flagged_batches,
                                record, tuple(sorted(retried)))
