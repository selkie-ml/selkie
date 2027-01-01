"""Rank counter-guided schedule changes and verify them against full graph captures."""
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum
import hashlib
import json
from math import fsum, isfinite

from ..counters import (CounterAttributionReport, KernelCounterRecord, _capture_coverage,
                        _platform_metric, _platform_thresholds, _platform_triggers,
                        _smem_bank_conflict_components, detect_hot_cache_mirage, extract_hw_knowledge,
                        dispatch_cost_us, is_occ_collapse, pathology_flags, resolve_counter_metric,
                        traffic_diagnostics)
from .hw_solver import occupancy_penalty, spill_risk
from ..hw_knowledge import HardwareKnowledge
from ..target import (PhysicalCalibrationOverlay, SkuFingerprint, SkuFingerprintMismatch,
                      TargetProfile, apply_tier_b_overlay)


class RewriteRuleId(Enum):
    MATCHED_GRAPH_TIMING = "MATCHED_GRAPH_TIMING"
    STACK_SPILL_UNROLL_OR_SPLIT_ACC = "STACK_SPILL_UNROLL_OR_SPLIT_ACC"
    LAUNCH_FRAG_FUSE_OR_SIBLING_CB = "LAUNCH_FRAG_FUSE_OR_SIBLING_CB"
    REG_PRESSURE_REDUCE_SG_OR_TILE = "REG_PRESSURE_REDUCE_SG_OR_TILE"
    MMU_COALESCE_OR_REPACK = "MMU_COALESCE_OR_REPACK"
    SLC_EVICTION_SHRINK_PARTIALS = "SLC_EVICTION_SHRINK_PARTIALS"
    PIPE_MISMATCH_FP16_OR_TENSOR = "PIPE_MISMATCH_FP16_OR_TENSOR"
    TPU_LAYOUT_COPY_PREPACK = "TPU_LAYOUT_COPY_PREPACK"
    TPU_VMEM_SPILL_REDUCE_TILE = "TPU_VMEM_SPILL_REDUCE_TILE"
    TPU_DMA_DOUBLE_BUFFER = "TPU_DMA_DOUBLE_BUFFER"
    CUDA_SMEM_SWIZZLE_BANK_CONFLICTS = "CUDA_SMEM_SWIZZLE_BANK_CONFLICTS"
    CUDA_REG_SPILL_REDUCE_TILE = "CUDA_REG_SPILL_REDUCE_TILE"
    CUDA_STALL_PIPELINE_CP_ASYNC = "CUDA_STALL_PIPELINE_CP_ASYNC"
    CPU_SME_STREAMING_HOIST = "CPU_SME_STREAMING_HOIST"
    CPU_L1D_PREFETCH_TILE = "CPU_L1D_PREFETCH_TILE"
    CPU_SUPER_CORE_PIN = "CPU_SUPER_CORE_PIN"
    ANE_BATCH_DISPATCH_AMORTIZE = "ANE_BATCH_DISPATCH_AMORTIZE"
    ANE_SRAM_TILE_SPLIT = "ANE_SRAM_TILE_SPLIT"


_PLATFORM_RULES = {
    "copy_overhead": (RewriteRuleId.TPU_LAYOUT_COPY_PREPACK,
                      "Prepack inputs in the HLO consumer layout to avoid repeated copies",
                      "prepack_hlo_layout", dict(outside_loop=True)),
    "vmem_spill": (RewriteRuleId.TPU_VMEM_SPILL_REDUCE_TILE,
                   "Reduce live tile storage to fit TPU vector memory",
                   "reduce_vmem_tile_or_rematerialize", dict(tile_scale=.5)),
    "dma_stall": (RewriteRuleId.TPU_DMA_DOUBLE_BUFFER,
                  "Overlap DMA transfers with computation on the preceding tile",
                  "double_buffer_dma", {}),
    "smem_bank_conflict": (RewriteRuleId.CUDA_SMEM_SWIZZLE_BANK_CONFLICTS,
                           "Distribute warp accesses across shared memory banks",
                           "swizzle_shared_memory", dict(swizzle="xor")),
    "cuda_reg_pressure": (RewriteRuleId.CUDA_REG_SPILL_REDUCE_TILE,
                          "Reduce per-thread accumulator state to improve warp occupancy",
                          "reduce_cuda_register_tile", dict(tile_scale=.5)),
    "cuda_stall": (RewriteRuleId.CUDA_STALL_PIPELINE_CP_ASYNC,
                   "Pipeline shared memory loads to reduce warp stalls",
                   "pipeline_cp_async", dict(stages=2)),
    "cpu_sme_streaming": (RewriteRuleId.CPU_SME_STREAMING_HOIST,
                          "Keep SME streaming mode active across adjacent tiles",
                          "hoist_streaming_region", dict(scope="outer_loop")),
    "cpu_l1d_miss": (RewriteRuleId.CPU_L1D_PREFETCH_TILE,
                     "Prefetch the next tile to reduce L1 data cache misses",
                     "prefetch_l1d_tile", dict(distance_tiles=1)),
    "cpu_perf_core_spill": (RewriteRuleId.CPU_SUPER_CORE_PIN,
                            "Keep compute workers on high performance cores",
                            "pin_super_cores", dict(core_class="super")),
    "ane_dispatch_bound": (RewriteRuleId.ANE_BATCH_DISPATCH_AMORTIZE,
                           "Batch ANE work to amortize host enqueue time",
                           "batch_ane_dispatch", dict(batch_factor=2)),
    "ane_sram_spill": (RewriteRuleId.ANE_SRAM_TILE_SPLIT,
                       "Split the activation tile to fit ANE SRAM",
                       "split_ane_sram_tile", dict(splits=2)),
}
_RULE_FLAGS = {rule.value: flag for flag, (rule, *_) in _PLATFORM_RULES.items()}


@dataclass(frozen=True, slots=True)
class RewriteProposal:
    rule_id: RewriteRuleId
    priority: float
    op_name: str
    kernel_family: str
    rationale: str
    normalized_metrics: Mapping[str, float]
    recommended_params: Mapping[str, object]
    expected_counter_target: str
    guardrail_checks: tuple[str, ...]
    resources: object | None = None


@dataclass(frozen=True, slots=True)
class VerificationOutcome:
    parity_ok: bool
    max_ulp: int
    teardown_ok: bool
    perturbation_pct: float
    before_gpu_ms: float
    after_gpu_ms: float
    speedup_pct: float
    counter_improvement_pct: float | None
    new_pathologies: tuple[str, ...]
    accepted: bool
    rejection_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GuidedRewriteStep:
    iteration: int
    proposal: RewriteProposal
    verification: VerificationOutcome
    applied: bool


@dataclass(frozen=True, slots=True)
class GuidedRewriteResult:
    initial_report: CounterAttributionReport
    final_report: CounterAttributionReport
    steps: tuple[GuidedRewriteStep, ...]
    accepted_proposals: tuple[RewriteProposal, ...]
    rejected_proposals: tuple[RewriteProposal, ...]
    net_speedup_pct: float
    total_before_ms: float
    total_after_ms: float


def _drop_pct(before, after):
    return 100 * (before - after) / before


def _at_least(value, floor):
    return value is not None and value >= floor


def _metric(r, target):
    if target == "occupancy_deficit_pct":
        if r.occupancy_pct is None or not r.target_occupancy_pct:
            return None
        return max(0., _drop_pct(r.target_occupancy_pct, r.occupancy_pct))
    value = _platform_metric(r, target)
    if target == "ane_sram_spill":
        return float(value) if type(value) is bool else None
    return value if type(value) in (int, float) else None


def _bound_resource(record, resource):
    if resource is None:
        return None
    from ..runtime.learn_contracts import KernelAttrsV1, KernelResourceFacts
    if isinstance(resource, KernelAttrsV1):
        if resource.symbol != record.op_name or (record.capture_backend and record.capture_backend != resource.backend):
            raise ValueError("kernel identity mismatch")
        digest = resource.image_digest
    elif isinstance(resource, KernelResourceFacts):
        digest = resource.executable_digest
    else:
        raise ValueError("expected verified kernel resources")
    if record.executable_digest and record.executable_digest != digest:
        raise ValueError("kernel executable mismatch")
    return resource


def _rules(r: KernelCounterRecord, hw: HardwareKnowledge, share: float, resources=None, *,
           dma_slots=2, double_buffer=True):
    """Bind each diagnosis to the specific metric that must improve on replay."""
    peak = hw.memory.main_level().rw_gbs
    floor = max(10., .05 * peak)
    combined = _at_least(r.combined_spill_gbs, floor)
    resources = _bound_resource(r, resources)
    diagnostics = traffic_diagnostics(r)

    def proposal(rule, target, severity, rationale, action, metrics, **params):
        measured = _metric(r, target)
        if measured is not None:
            metrics[target] = measured
        static = rule == RewriteRuleId.MATCHED_GRAPH_TIMING
        weight = 1. if static else diagnostics.get("tier1_duty_weight", 1.)
        return RewriteProposal(
            rule, share * weight * (1 + severity), r.op_name, r.kernel_family, rationale,
            {"time_share": share, **diagnostics, **metrics},
            dict(action=action, **params), target,
            ("numerical_parity", "teardown", "clean_capture", "whole_graph_timing",
             "no_new_pathologies" if static else "counter_drop_without_new_pathologies"),
            resources if static else None)

    local = max(resolve_counter_metric(r, "local_bytes") or 0, resolve_counter_metric(r, "scratch_bytes") or 0,
                getattr(resources, "local_bytes", None) or 0, getattr(resources, "local_bytes_per_thread", None) or 0,
                getattr(resources, "scratch_bytes_per_thread", None) or 0)
    occ = getattr(resources, "theoretical_occupancy", None)
    if getattr(resources, "occupancy_blocks_per_sm", None) is not None and resources.max_threads_per_sm:
        occ = resources.block_threads * resources.occupancy_blocks_per_sm / resources.max_threads_per_sm
    regs = getattr(resources, "registers_per_thread", None) or getattr(resources, "regs", None)
    risk = spill_risk(local)
    deficit = occupancy_penalty((r.target_occupancy_pct or 50.) / 100., occ)
    if risk or deficit or regs and regs >= 128:
        yield proposal(RewriteRuleId.MATCHED_GRAPH_TIMING, "gpu_us", max(risk, deficit),
                       "Reduce live tile storage and compare matched graph times",
                       "reduce_register_tile", dict(static_spill_risk=risk, occupancy_deficit=deficit),
                       tile_scale=.5)

    emitted = set()
    for flag, target, trigger, _ in _platform_triggers(r, hw):
        if flag in emitted:
            continue
        emitted.add(flag)
        rule, rationale, action, params = _PLATFORM_RULES[flag]
        if flag == "dma_stall":
            if r.vendor.casefold() not in ("google", "generic", "tpu"):
                continue
            params = dict(buffers=2 if double_buffer else 1, dma_slots=dma_slots, double_buffer=double_buffer)
            if not double_buffer:
                action = "adjust_dma_slots"
        value = _metric(r, target)
        scale = 100 if target.endswith("_pct") or target == "ane_enqueue_ratio" else trigger
        severity = min(1., value / scale) if value is not None else 1.
        yield proposal(rule, target, severity, rationale, action, dict(pressure=severity), **params)

    dram = r.dram_rw_gbs
    stack = r.stack_spill_gbs is not None and (
        r.stack_spill_gbs >= floor or (r.stack_spill_gbs >= 5. and dram is not None and r.stack_spill_gbs > .10 * dram)
    )
    if stack or (combined and r.has_loop_carried_accum):
        target = "stack_spill_gbs" if stack else "combined_spill_gbs"
        ratio = getattr(r, target) / peak
        accum = r.has_loop_carried_accum or (r.tensor_unit_pct is not None and r.tensor_unit_pct > 0)
        yield proposal(
            RewriteRuleId.STACK_SPILL_UNROLL_OR_SPLIT_ACC, target, ratio,
            "Loop-carried accumulator spill" if accum else "Private array spill",
            "replace_k_loop_with_dynamic_single_call_matmul" if accum
            else "split_acc_or_promote_to_scratchpad", dict(spill_to_peak=ratio))

    limited = _at_least(r.launch_limiter_pct, 30.)
    empty = _at_least(r.empty_tg_fraction, .25)
    dispatch_us = r.gpu_us / r.dispatch_count
    launch = dispatch_cost_us(r, hw)
    if limited or empty or (r.dispatch_count >= 16 and dispatch_us < 3 * launch):
        if limited:
            target, severity = "launch_limiter_pct", r.launch_limiter_pct / 100
        elif empty:
            target, severity = "empty_tg_fraction", r.empty_tg_fraction
        else:
            target, severity = "dispatch_count", min(1., launch / dispatch_us)
        yield proposal(
            RewriteRuleId.LAUNCH_FRAG_FUSE_OR_SIBLING_CB, target, severity,
            "Launch overhead or empty threadgroups",
            "persistent_grid_stride_loop" if empty or r.grid[1] > 16 else "fuse_or_sibling_cb",
            dict(dispatch_us=dispatch_us, dispatch_overhead_us=launch),
            run_y=min(16, r.grid[1]))

    reg = _at_least(r.reg_spill_gbs, floor)
    combined_reg = combined and not r.has_loop_carried_accum
    collapsed = is_occ_collapse(r, hw)
    if reg or combined_reg or collapsed:
        if reg or combined_reg:
            target = "reg_spill_gbs" if reg else "combined_spill_gbs"
            severity = getattr(r, target) / peak
        else:
            target = "occupancy_deficit_pct"
            severity = _metric(r, target) / 100
        yield proposal(
            RewriteRuleId.REG_PRESSURE_REDUCE_SG_OR_TILE, target, severity,
            "Reduce live registers while preserving the FP32 reduction tree",
            "sequential_half_decode_and_register_reuse", dict(pressure=severity),
            alternatives=("reduce_sg_or_tile", "length_one_scalar_fast_path"),
            preserve_fp32_tree=True, fp_contract="off")

    if _at_least(r.mmu_limiter_pct, 25.):
        yield proposal(
            RewriteRuleId.MMU_COALESCE_OR_REPACK, "mmu_limiter_pct", r.mmu_limiter_pct / 100,
            "Reduce active TLB page fan-out", "coalesce_or_repack_contiguous_tiles",
            dict(mmu_fraction=r.mmu_limiter_pct / 100), alignment_bytes=hw.memory.cache_line_bytes)

    cache = hw.memory.outer_cache()
    if cache is not None and cache.full_hit_bytes > 0:
        capacity = cache.full_hit_bytes
        large = r.partials_bytes is not None and r.partials_bytes > .5 * capacity
        if large or (_at_least(r.cache_limiter_pct, 40.) and r.cache_hit_pct is not None
                     and r.cache_hit_pct < 25. and 0 < r.working_set_bytes <= 2 * capacity):
            target = "partials_bytes" if large else "cache_limiter_pct"
            fraction = r.partials_bytes / capacity if r.partials_bytes is not None else 0.
            yield proposal(
                RewriteRuleId.SLC_EVICTION_SHRINK_PARTIALS, target,
                fraction if large else r.cache_limiter_pct / 100,
                "Limit partials and tile footprint to avoid eviction",
                "shrink_split_k_partials" if large else "reduce_tile_footprint",
                dict(partials_cache_fraction=fraction), fuse_epilogue_reduction=True)

    if (r.expected_ops > 0 and r.compulsory_read_bytes > 0 and _at_least(r.alu_f32_pct, 40.)
            and r.tensor_unit_pct is not None and r.tensor_unit_pct < 10.):
        matrix = max((a.sustained_tops for a in hw.atoms if not a.is_emulated
                      and (a.atom_m, a.atom_n, a.atom_k) != (1, 1, 1)), default=0.)
        fp32 = max((a.sustained_tops for a in hw.atoms if a.a_dtype == "fp32"
                    and (a.atom_m, a.atom_n, a.atom_k) == (1, 1, 1)), default=0.)
        ai = r.expected_ops / r.compulsory_read_bytes
        ridge = matrix * 1000 / peak
        if fp32 > 0 and matrix > 2 * fp32 and ai >= .5 * ridge:
            yield proposal(
                RewriteRuleId.PIPE_MISMATCH_FP16_OR_TENSOR, "alu_f32_pct", r.alu_f32_pct / 100,
                "High arithmetic intensity with idle matrix units", "use_mma_or_fp16_bf16_vector_alu",
                dict(arithmetic_intensity=ai, ridge_ai=ridge, tensor_unit_pct=r.tensor_unit_pct))


def _ranked(source, hw_or_profile, resources=None, *, dma_slots=2, double_buffer=True):
    hw = extract_hw_knowledge(hw_or_profile)
    if type(dma_slots) is not int or dma_slots not in (1, 2, 4) or type(double_buffer) is not bool:
        raise ValueError("invalid DMA geometry")
    if isinstance(source, CounterAttributionReport):
        rows = ((r, residual.time_share)
                for r, residual in zip(source.records, source.residuals, strict=True)
                if not residual.is_mirage)
    else:
        records = tuple(source)
        total = fsum(r.gpu_us for r in records)
        rows = ((r, r.gpu_us / total) for r in records)
    proposals = (p for r, share in rows if not detect_hot_cache_mirage(r, hw_or_profile).is_mirage
                 for p in _rules(r, hw, share, resources.get(r.op_name) if isinstance(resources, Mapping)
                                 else resources, dma_slots=dma_slots, double_buffer=double_buffer))
    return sorted(proposals, key=lambda p: (-p.priority, p.op_name, p.kernel_family, p.rule_id.value))


def diagnose_rewrites(report_or_records: CounterAttributionReport | Iterable[KernelCounterRecord],
                      hw_or_profile: HardwareKnowledge | TargetProfile, *,
                      max_proposals: int = 8, resources=None, dma_slots=2,
                      double_buffer=True) -> tuple[RewriteProposal, ...]:
    """Rank rewrites by measured time share and relative pressure."""
    if max_proposals < 0:
        raise ValueError("max_proposals must be nonnegative")
    return tuple(_ranked(report_or_records, hw_or_profile, resources,
                         dma_slots=dma_slots, double_buffer=double_buffer)[:max_proposals])


def _graph_pathologies(report, hw):
    """Keep each dispatch's evidence, including repeats without unique IDs."""
    rows, flags = defaultdict(list), defaultdict(list)
    for r in report.records:
        key = r.op_name, r.kernel_family, tuple(sorted(r.op_ids))
        rows[key].append(r)
        for flag in (*pathology_flags(r, hw), *(p.rule_id.value for p in _rules(r, hw, 1.))):
            flags[key, flag].append(r)
    return rows, flags


def _thresholds(hw):
    peak = hw.memory.main_level().rw_gbs
    bw_floor = max(10.0, 0.05 * peak)
    bw_deadband = max(2.0, 0.01 * peak)
    pct_deadband = 5.0
    thresholds = {
        "mmu_thrash": ("mmu_limiter_pct", 25.0, pct_deadband),
        RewriteRuleId.MMU_COALESCE_OR_REPACK.value: ("mmu_limiter_pct", 25.0, pct_deadband),
        "launch_frag": ("launch_limiter_pct", 30.0, pct_deadband),
        RewriteRuleId.LAUNCH_FRAG_FUSE_OR_SIBLING_CB.value: ("launch_limiter_pct", 30.0, pct_deadband),
        "slc_eviction": ("cache_limiter_pct", 40.0, pct_deadband),
        RewriteRuleId.SLC_EVICTION_SHRINK_PARTIALS.value: ("cache_limiter_pct", 40.0, pct_deadband),
        "pipe_mismatch": ("alu_f32_pct", 40.0, pct_deadband),
        RewriteRuleId.PIPE_MISMATCH_FP16_OR_TENSOR.value: ("alu_f32_pct", 40.0, pct_deadband),
        "occ_collapse": ("occupancy_deficit_pct", 55.0, pct_deadband),
        "stack_spill": ("stack_spill_gbs", bw_floor, bw_deadband),
        RewriteRuleId.STACK_SPILL_UNROLL_OR_SPLIT_ACC.value: ("stack_spill_gbs", bw_floor, bw_deadband),
        "reg_spill": ("reg_spill_gbs", bw_floor, bw_deadband),
        RewriteRuleId.REG_PRESSURE_REDUCE_SG_OR_TILE.value: ("reg_spill_gbs", bw_floor, bw_deadband),
        "combined_spill": ("combined_spill_gbs", bw_floor, bw_deadband),
    }
    for flag, alternatives in _platform_thresholds(hw).items():
        thresholds[flag] = thresholds[_PLATFORM_RULES[flag][0].value] = alternatives[0]
    return thresholds


def _is_threshold_boundary_jitter(flag, before_rows, after_rows, hw, spec) -> bool:
    """Allow small, isolated threshold crossings on the same dispatch."""
    if spec is None or not before_rows or not after_rows:
        return False
    metric_name, trigger_floor, deadband = spec
    if trigger_floor is None or metric_name == "ane_sram_spill":
        return False
    b_val = _pooled_metric(before_rows, metric_name)
    a_val = _pooled_metric(after_rows, metric_name)
    if b_val is None or a_val is None:
        return False
    strict = flag == "occ_collapse" or metric_name == "sme_streaming_deficit_pct"
    crossed = (b_val <= trigger_floor < a_val if strict
               else b_val < trigger_floor <= a_val)
    if (not crossed or b_val < trigger_floor - deadband or a_val - b_val >= deadband
            or any(_metric(r, metric_name) >= trigger_floor + deadband for r in after_rows)):
        return False

    # Only the primary threshold may explain the new diagnosis. Check alternate
    # triggers on the candidate and secondary eligibility on the baseline.
    if metric_name == "vmem_spill_gbs":
        return not any(r.dram_rw_gbs is not None and _metric(r, metric_name) >= 5
                       and _metric(r, metric_name) > .10 * r.dram_rw_gbs for r in after_rows)
    if metric_name == "registers_per_thread":
        return all("cuda_reg_pressure" in pathology_flags(replace(r, registers_per_thread=128), hw)
                   for r in before_rows)
    if metric_name == "cache_limiter_pct":
        capacity = hw.memory.outer_cache().full_hit_bytes
        return (not any(r.partials_bytes is not None and r.partials_bytes > .5 * capacity
                        for r in after_rows)
                and all(r.cache_hit_pct is not None and r.cache_hit_pct < 25.
                        and 0 < r.working_set_bytes <= 2 * capacity for r in before_rows))
    if metric_name == "launch_limiter_pct":
        return not any(_at_least(r.empty_tg_fraction, .25)
                       or (r.dispatch_count >= 16 and r.gpu_us / r.dispatch_count < 3 * dispatch_cost_us(r, hw))
                       for r in after_rows)
    if metric_name == "stack_spill_gbs":
        if any(r.stack_spill_gbs >= 5. and r.dram_rw_gbs is not None
               and r.stack_spill_gbs > .10 * r.dram_rw_gbs for r in after_rows):
            return False
        if flag == RewriteRuleId.STACK_SPILL_UNROLL_OR_SPLIT_ACC.value:
            return not any(r.has_loop_carried_accum and _at_least(r.combined_spill_gbs, trigger_floor)
                           for r in after_rows)
    if flag == RewriteRuleId.REG_PRESSURE_REDUCE_SG_OR_TILE.value:
        return not any(is_occ_collapse(r, hw)
                       or (not r.has_loop_carried_accum and _at_least(r.combined_spill_gbs, trigger_floor))
                       for r in after_rows)
    # Force just the primary metric across the boundary to reuse the hardware,
    # workload and vendor eligibility checks in the original predicates.
    if metric_name == "alu_f32_pct":
        return all("pipe_mismatch" in pathology_flags(replace(r, alu_f32_pct=trigger_floor), hw)
                   for r in before_rows)
    if flag == "occ_collapse":
        return all(is_occ_collapse(replace(r, occupancy_pct=0.), hw) for r in before_rows)
    return True


def _trigger_rows(rows, platform, hw):
    by_target = defaultdict(list)
    for row in rows:
        for name, target, floor, band in _platform_triggers(row, hw):
            if name == platform:
                by_target[target, floor, band].append(row)
    return by_target


def _introduced_pathologies(before, after, hw):
    prior, old_flags = _graph_pathologies(before, hw)
    current, new_flags = _graph_pathologies(after, hw)
    thresholds = _thresholds(hw)
    introduced = set()
    for (key, flag), affected in new_flags.items():
        platform = _RULE_FLAGS.get(flag, flag)
        if platform in _PLATFORM_RULES:
            old_by_target = _trigger_rows(prior[key], platform, hw)
            new_by_target = _trigger_rows(current[key], platform, hw)
        else:
            spec = thresholds.get(flag)
            old_by_target = {spec: old_flags[key, flag]}
            new_by_target = {spec: affected}
        for spec, new_rows in new_by_target.items():
            old_rows = old_by_target.get(spec)
            if not old_rows:
                if _is_threshold_boundary_jitter(flag, prior[key], current[key], hw, spec):
                    continue
            elif len(new_rows) <= len(old_rows):
                if spec is None or spec[1] is None or max(len(prior[key]), len(current[key])) == 1:
                    continue
                # Anonymous repeats have no stable ordering. Compare worst to worst.
                metric, _, band = spec
                old = sorted((_metric(r, metric) or 0. for r in old_rows), reverse=True)
                new = sorted((_metric(r, metric) or 0. for r in new_rows), reverse=True)
                if not any(a - b >= band for a, b in zip(new, old)):
                    continue
            introduced.add(f"{key[0]}:{flag}")
            break
    return tuple(sorted(introduced))


def _target_evidence(report, proposal, hw):
    """Pool repeated dispatch rates by duration. Missing samples invalidate a drop."""
    rows = [r for r in report.records if r.op_name == proposal.op_name]
    rules = [p for r in rows for p in _rules(r, hw, 1.)]
    targets = {p.expected_counter_target for p in rules if p.rule_id != RewriteRuleId.MATCHED_GRAPH_TIMING
               and p.rule_id == proposal.rule_id
               and p.kernel_family == proposal.kernel_family}
    family = [r for r in rows if r.kernel_family == proposal.kernel_family]
    # A matched schedule comparison measures one entire graph per slot.
    # It supplies no dispatch-level diagnosis or inferred hardware counters.
    if (proposal.rule_id == RewriteRuleId.MATCHED_GRAPH_TIMING and len(family) == len(report.records) == 1
            and family[0].granularity == "whole_graph"
            and family[0].gpu_us == report.total_obs_us and report.total_obs_is_measured):
        targets.add("gpu_us")
    return targets, family


def _pooled_metric(rows, target):
    values = [_metric(r, target) for r in rows]
    if not values or None in values:
        return None
    if target == "dispatch_count":
        return sum(values)
    return fsum(r.gpu_us * v for r, v in zip(rows, values)) / fsum(r.gpu_us for r in rows)


def _coverage_counts(records):
    """Track both dispatch totals and the multiplicity of each recorded ID."""
    counts = Counter()
    for r in records:
        counts[(r.op_name, r.kernel_family)] += r.dispatch_count
        counts.update((r.op_name, r.kernel_family, oid) for oid in r.op_ids)
    return counts


def _fits_capture_window(report, max_perturbation_pct):
    if not report.records:
        return False
    limit = report.total_obs_us * (1.05 + max_perturbation_pct / 100.)
    try:
        covered, overlap = _capture_coverage(report.records)
    except ValueError:  # A caller-built report can mix timed and untimed records.
        return False
    if report.records[0].start_us is None:
        return covered <= limit  # Sum of positive durations also bounds each row.
    if covered > limit or (not overlap and fsum(r.gpu_us for r in report.records) > limit):
        return False
    seen = set()
    for r in report.records:
        if r.gpu_us > limit or r.end_us > limit:
            return False
        if overlap:
            # Overlap requires distinct dispatch identities even if timestamps shift.
            if not r.op_ids:
                return False
            for oid in r.op_ids:
                key = (r.op_name, r.kernel_family, oid)
                if key in seen:
                    return False
                seen.add(key)
    return True


_SPILL_TARGETS = ("stack_spill_gbs", "reg_spill_gbs", "combined_spill_gbs", "vmem_spill_gbs")


def verify_and_accept_rewrite(
    before_report: CounterAttributionReport, after_report: CounterAttributionReport,
    proposal: RewriteProposal, hw_or_profile: HardwareKnowledge | TargetProfile, *,
    parity_ok: bool, max_ulp: int = 0, teardown_ok: bool = True,
    max_perturbation_pct: float = 2.0, require_zero_ulp: bool = True,
    min_speedup_pct: float = 0.5, min_counter_drop_pct: float = 50.0,
    allow_neutral_timing_for_spill_cleanup: bool = False,
    allowed_removed_ops: Iterable[str] = (),
    physical_overlay: PhysicalCalibrationOverlay | None = None,
    before_overlay: PhysicalCalibrationOverlay | None = None,
    after_overlay: PhysicalCalibrationOverlay | None = None,
    expected_sku: SkuFingerprint | None = None,
) -> VerificationOutcome:
    """Check both captures. Speedup is the percent reduction in whole graph time."""
    if not isfinite(max_perturbation_pct) or max_perturbation_pct < 0:
        raise ValueError("max_perturbation_pct must be nonnegative and finite")
    profile = hw_or_profile if isinstance(hw_or_profile, TargetProfile) else None
    if expected_sku is not None and profile is not None:
        expected_sku.verify_profile(profile)
    digest = None
    for overlay in (physical_overlay, before_overlay, after_overlay):
        if overlay is None:
            continue
        if profile is None:
            raise SkuFingerprintMismatch("physical calibration requires a TargetProfile")
        hw_or_profile = apply_tier_b_overlay(profile, overlay, expected_sku=expected_sku)
        if digest is not None and digest != overlay.payload_sha256:
            raise ValueError("rewrite captures use different physical overlays")
        digest = overlay.payload_sha256
        # Pin the driver as well as the geometry across both captures.
        expected_sku = overlay.sku
    hw = extract_hw_knowledge(hw_or_profile)
    # Hard 2.0% ceiling cannot be relaxed by callers.
    effective_max_pert = min(2.0, max_perturbation_pct)
    reasons = []
    if parity_ok is not True or (require_zero_ulp and max_ulp != 0):
        reasons.append("numerical_parity")
    if teardown_ok is not True:
        reasons.append("teardown")

    reports = (before_report, after_report)
    if digest and any(r.perturbation_pct is None for report in reports for r in report.records):
        reasons.append("perturbation_missing")
    perturbation = max((report.perturbation_pct for report in reports), key=abs)
    if not all(abs(report.perturbation_pct) <= effective_max_pert for report in reports):
        reasons.append("perturbation")
    if any(report.mirage_rejected_count or any(
            detect_hot_cache_mirage(r, hw_or_profile, max_perturbation_pct=effective_max_pert).is_mirage
            for r in report.records) for report in reports):
        reasons.append("mirage")
    if any(r.capture_mode != "in_situ_whole_graph" for report in reports for r in report.records):
        reasons.append("whole_graph_capture_required")
    requested_sku = profile.key.sku if profile is not None else before_report.target_sku
    if any(report.target_sku != requested_sku for report in reports):
        reasons.append("target_mismatch")

    before_counts = _coverage_counts(before_report.records)
    after_counts = _coverage_counts(after_report.records)
    allowed_removed = set(allowed_removed_ops)
    both_measured = before_report.total_obs_is_measured and after_report.total_obs_is_measured
    target_pair = (proposal.op_name, proposal.kernel_family)
    reduction = before_counts[target_pair] - after_counts[target_pair]
    missing = before_counts - after_counts
    lost_ids = sum(count for key, count in missing.items()
                   if len(key) == 3 and key[:2] == target_pair)
    fused_target = (proposal.rule_id == RewriteRuleId.LAUNCH_FRAG_FUSE_OR_SIBLING_CB
                    and after_counts[target_pair] >= 1 and reduction > 0
                    and lost_ids <= reduction
                    and not any(key[:2] == target_pair for key in after_counts - before_counts))
    disallowed_drop = any(
        key[0] not in allowed_removed and not (fused_target and key[:2] == target_pair)
        for key in missing
    )
    if (not both_measured or disallowed_drop
            or not all(_fits_capture_window(rep, effective_max_pert) for rep in reports)):
        reasons.append("incomplete_graph_coverage")

    introduced = _introduced_pathologies(before_report, after_report, hw)

    targets, before_rows = _target_evidence(before_report, proposal, hw)
    after_targets, after_rows = _target_evidence(after_report, proposal, hw)
    target = proposal.expected_counter_target
    improvement = None
    # Re-derive the allowed metric from the baseline, even for caller-built proposals.
    comparable = target in targets
    matched = proposal.rule_id == RewriteRuleId.MATCHED_GRAPH_TIMING
    if matched:
        comparable = target == "gpu_us" and both_measured and bool(after_rows) and (
            comparable and target in after_targets or any(
                p.rule_id == proposal.rule_id for r in before_rows
                for p in _rules(r, hw, 1., proposal.resources)))
    if comparable and target == "smem_bank_conflicts":
        required = frozenset().union(*map(_smem_bank_conflict_components, before_rows))
        comparable = all(required <= _smem_bank_conflict_components(r)
                         for r in (*before_rows, *after_rows))
    if comparable and matched:
        improvement = _drop_pct(before_report.total_obs_us, after_report.total_obs_us)
    elif comparable:
        old = _pooled_metric(before_rows, target)
        new = _pooled_metric(after_rows, target)
        if old is not None and old > 0 and new is not None:
            improvement = _drop_pct(old, new)
    static = matched and (proposal.resources is not None or "static_spill_risk" in proposal.normalized_metrics)
    improved = _at_least(improvement, min_speedup_pct if static else min_counter_drop_pct)

    before, after = before_report.total_obs_us, after_report.total_obs_us
    valid_time = all(isfinite(t) and t > 0 for t in (before, after))
    speedup = _drop_pct(before, after) if valid_time else 0.
    neutral = (allow_neutral_timing_for_spill_cleanup and target in _SPILL_TARGETS
               and improved and improvement > 0 and speedup >= -.25)
    if not valid_time or not (speedup >= min_speedup_pct or neutral):
        reasons.append("whole_graph_speedup")
    if not improved:
        reasons.append("missing_counter" if improvement is None else "insufficient_counter_drop")
    if introduced:
        reasons.append("new_pathologies")
    return VerificationOutcome(
        parity_ok, max_ulp, teardown_ok, perturbation, before / 1000, after / 1000,
        speedup, improvement, introduced, not reasons, tuple(reasons))


_TIMING_KEYS = frozenset(("gpu_us", "hw_exec_us", "host_enqueue_us", "elapsed_ms", "obs_us"))


def _state_hash(state, state_key=None):
    """Hash structural values. Omit timing keys in mappings only for the default key."""
    def canonical(value):
        cls = type(value)
        if isinstance(value, Enum):
            return ("enum", cls.__module__, cls.__qualname__, value.name)
        if value is None or cls in (str, bool, int, float):
            return value
        if cls is bytes:
            return ("bytes", value.hex())
        if is_dataclass(value) and not isinstance(value, type):
            return ("dataclass", cls.__module__, cls.__qualname__,
                    [(f.name, canonical(getattr(value, f.name))) for f in fields(value)])
        if isinstance(value, Mapping):
            pairs = [(canonical(k), canonical(v)) for k, v in value.items()
                     if state_key is not None or k not in _TIMING_KEYS]
            return ("mapping", sorted(pairs, key=json.dumps))
        if isinstance(value, (tuple, list)):
            return (cls.__name__, [canonical(v) for v in value])
        if isinstance(value, (set, frozenset)):
            return (cls.__name__, sorted(map(canonical, value), key=json.dumps))
        raise TypeError(f"unsupported schedule value {cls.__name__}, supply a structural state_key")

    key = state if state_key is None else state_key(state)
    encoded = json.dumps(canonical(key), separators=(",", ":")).encode()
    return hashlib.blake2b(encoded, digest_size=16).hexdigest()


class CounterGuidedRewriteLoop:
    """Commit only verified candidates. The last committed schedule is in `state`.

    capture_fn(state) returns a CounterAttributionReport with full graph timing.
    apply_fn(candidate, proposal) edits a private copy or returns a replacement.
    verify_fn(before, candidate, proposal) returns (parity_ok, max_ulp, teardown_ok)
    or a mapping with parity_ok and optional max_ulp and teardown_ok. A single
    bool attests to all three checks.
    Callbacks must keep device state out of the schedule and perform their own
    teardown, including on exceptions.
    """

    def __init__(self, hw_or_profile: HardwareKnowledge | TargetProfile, *, resources=None,
                 dma_slots=2, double_buffer=True, **verification_options):
        self.hw_or_profile = hw_or_profile
        self.hw = extract_hw_knowledge(hw_or_profile)
        self.verification_options = verification_options
        self.resources = resources
        self.dma_slots, self.double_buffer = dma_slots, double_buffer
        self.state = None

    def run(self, initial_state, capture_fn, apply_fn, verify_fn, *, max_iters=4,
            state_key=None, noise_pct=0.0, on_commit=None, resources=None) -> GuidedRewriteResult:
        """Skip previously evaluated schedules, including failed candidates.

        By default mapping keys gpu_us, hw_exec_us, host_enqueue_us, elapsed_ms
        and obs_us are ignored. A custom state_key is hashed in full.
        """
        if not isfinite(noise_pct) or noise_pct < 0:
            raise ValueError("noise_pct must be nonnegative and finite")
        hysteresis_pct = max(.5, 2. * noise_pct)
        options = self.verification_options.copy()
        options["min_speedup_pct"] = max(options.get("min_speedup_pct", .5), hysteresis_pct)
        self.state = deepcopy(initial_state)
        visited_states = {_state_hash(self.state, state_key)}
        initial = current = capture_fn(self.state)
        resources = self.resources if resources is None else resources
        best_obs_us = initial.total_obs_us
        blocked = set()
        accepted_pairs = set()
        last_accepted_iter = {}
        steps = []
        for iteration in range(1, max_iters + 1):
            facts = resources(self.state) if callable(resources) else resources
            eligible = [p for p in _ranked(current, self.hw_or_profile, facts,
                                           dma_slots=self.dma_slots, double_buffer=self.double_buffer)
                        if (p.op_name, p.rule_id) not in blocked
                        and (p.op_name, p.rule_id) not in accepted_pairs]
            if not eligible:
                break
            proposal = next((p for p in eligible
                             if last_accepted_iter.get(p.op_name) != iteration - 1), None)
            if proposal is None:
                continue  # All remaining operations are cooling down for this iteration.
            pair = (proposal.op_name, proposal.rule_id)
            candidate = deepcopy(self.state)
            replacement = apply_fn(candidate, proposal)
            if replacement is not None:
                candidate = replacement
            cand_hash = _state_hash(candidate, state_key)
            if cand_hash in visited_states:
                blocked.add(pair)
                kept_ms = current.total_obs_us / 1000
                outcome = VerificationOutcome(
                    parity_ok=False, max_ulp=0, teardown_ok=False, perturbation_pct=0.,
                    before_gpu_ms=kept_ms, after_gpu_ms=kept_ms, speedup_pct=0.,
                    counter_improvement_pct=None, new_pathologies=(), accepted=False,
                    rejection_reasons=("cycle_detected",))
                steps.append(GuidedRewriteStep(iteration, proposal, outcome, False))
                continue
            visited_states.add(cand_hash)
            after = capture_fn(candidate)
            evidence = verify_fn(deepcopy(self.state), deepcopy(candidate), proposal)
            if isinstance(evidence, Mapping):
                parity = evidence["parity_ok"]
                ulp = evidence.get("max_ulp", 0)
                teardown = evidence.get("teardown_ok", True)
            elif isinstance(evidence, bool):
                parity, ulp, teardown = evidence, 0, evidence
            else:
                parity, ulp, teardown = evidence
            outcome = verify_and_accept_rewrite(
                current, after, proposal, self.hw_or_profile, parity_ok=parity, max_ulp=ulp,
                teardown_ok=teardown, **options)
            if outcome.accepted:
                cleanup = (options.get("allow_neutral_timing_for_spill_cleanup")
                           and proposal.expected_counter_target in _SPILL_TARGETS
                           and outcome.counter_improvement_pct > 0)
                limit = best_obs_us * (1.0025 if cleanup else 1. - hysteresis_pct / 100.)
                if after.total_obs_us > limit:
                    outcome = replace(outcome, accepted=False, rejection_reasons=("whole_graph_speedup",))
            if outcome.accepted:
                self.state, current = candidate, after
                best_obs_us = min(best_obs_us, current.total_obs_us)
                accepted_pairs.add(pair)
                last_accepted_iter[proposal.op_name] = iteration
                if on_commit is not None:
                    on_commit(deepcopy(self.state), current, proposal, outcome)
            else:
                blocked.add(pair)
            steps.append(GuidedRewriteStep(iteration, proposal, outcome, outcome.accepted))

        return GuidedRewriteResult(
            initial, current, tuple(steps),
            tuple(s.proposal for s in steps if s.applied),
            tuple(s.proposal for s in steps if not s.applied),
            0. if current is initial else _drop_pct(initial.total_obs_us, current.total_obs_us),
            initial.total_obs_us / 1000, current.total_obs_us / 1000)
