"""Offline fusion and placement estimates in microseconds, with decimal GB/s and TOP/s."""
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from math import ceil, fsum, inf, isfinite
from pathlib import Path

from ..hw_catalog import HardwareCatalog
from ..hw_knowledge import HardwareKnowledge, HardwareProfile, hw_from_nvidia_table
from ..model_sim import EXTENDED_HARDWARE_PROFILES
from ..schedule import load_metal4_overlay
from ..target import (HARDWARE_PROFILES, NVIDIA_SKU_ALIASES, SYNTHETIC_M5U_PROFILE,
                      TPU_HARDWARE_PROFILES, PhysicalCalibrationOverlay, SkuFingerprint,
                      SkuFingerprintMismatch, TargetProfile, apply_tier_b_overlay)


@dataclass(frozen=True, slots=True)
class FusionCostProfile:
    sku: str
    n_cores: int
    wave_size: int
    max_threads_per_core: int
    max_threads_per_group: int
    regs_per_core: int
    max_regs_per_thread: int
    tg_mem_bytes: int
    cache_line_bytes: int
    dram_read_gbs: float
    dram_write_gbs: float
    dram_rw_gbs: float
    l2_bytes: int
    l2_gbs: float
    l2_tail_bytes: int
    l2_tail_gbs: float
    matrix_tops: float
    vector_tflops: float
    issue_us: float
    raw_barrier_us: float
    war_barrier_us: float
    blit_us: float
    pdl_overlap_us: float
    handoff_us: float
    graph_us: float
    has_pdl: bool
    has_atomic_ltw: bool
    has_intra_encoder_concurrency: bool
    tmem_cols: int = 0
    serial_lane_penalty_factor: float = 1.
    overlay_v1: tuple[tuple[str, float | int | bool | None], ...] = ()
    matrix_tops_by_dtype: tuple[tuple[str, float], ...] = ()
    matrix_source: str = "hardware"
    physical_overlay_sha256: str = ""
    physical_sku_fingerprint: str = ""
    bw_gather_read_gbs: float | None = None
    regime_params: tuple[tuple[str, tuple[tuple[str, float], ...]], ...] = ()
    bw_stream_read_gbs: float | None = None

    def regime_param_map(self, kernel_class: str) -> dict[str, float]:
        return dict(dict(self.regime_params).get(kernel_class, ()))

    def for_kernel_class(self, kernel_class: str) -> "FusionCostProfile":
        """Opt into gather pricing for a single kernel. Keep the base profile for weights."""
        read = self.bw_stream_read_gbs or self.dram_read_gbs
        if kernel_class in ("gqa_paged_decode", "moe_gather"):
            read = self.regime_param_map(kernel_class).get("bw_gather_read_gbs", read)
        return self if read == self.dram_read_gbs else replace(self, dram_read_gbs=read)


def matrix_tops_for(p: FusionCostProfile, math_dtype: str = "bf16") -> float:
    """Use the arithmetic operand type, independent of packed weight storage."""
    dtype = {"bfloat16": "bf16", "float16": "fp16", "f32": "fp32", "float32": "fp32",
             "fp8_e4m3fn": "fp8", "fp8_e4m3fnuz": "fp8", "nvfp4": "fp4"}.get(
                 math_dtype, math_dtype)
    if dtype == "fp32":
        return p.vector_tflops
    if dtype == "bf16":
        return p.matrix_tops
    return dict(p.matrix_tops_by_dtype).get(dtype, p.matrix_tops)


def strip_fusion_cost_overlay(raw_table: dict) -> dict:
    """Preserve strict hardware schemas and leave the caller's nested records intact."""
    return {k: v for k, v in raw_table.items() if k != "fusion_cost_v1"}


def _from_hardware(hw: HardwareKnowledge, sku: str, arch: str | None, *,
                   projection_fixture=False) -> FusionCostProfile:
    ex, sync = hw.execution, hw.sync
    main, cache = hw.memory.main_level(), hw.memory.outer_cache()
    scratch = hw.memory.scratchpad()
    vector = max((a.sustained_tops for a in hw.atoms if a.tag == "fp32"), default=0.)
    rates = {}
    for a in hw.atoms:
        if a.tag == "fp32":
            continue
        # SM89 publishes the short projection BF16 rate as burst (121 on L4).
        rate = a.burst_tops if arch == "sm89" and a.a_dtype == "bf16" else a.sustained_tops
        if isfinite(rate) and rate > 0:
            # Synthetic projection fixtures retain their measured tile keys.
            dtype = a.tag if projection_fixture else a.a_dtype
            rates[dtype] = max(rate, rates.get(dtype, 0.))
    matrix = rates.get("bf16") or rates.get("fp16") or max(rates.values(), default=vector)
    # Older standalone records omit the architecture but retain the tensor-memory atom.
    tensor_memory = arch == "sm103" or any(
        a.tag == "fp4" and (a.atom_m, a.atom_n, a.atom_k) == (128, 128, 64) for a in hw.atoms)
    return FusionCostProfile(
        sku=sku, n_cores=ex.cores, wave_size=ex.warp_size,
        max_threads_per_core=ex.max_threads_per_core, max_threads_per_group=ex.max_threads_per_group,
        regs_per_core=ex.regs_per_core, max_regs_per_thread=ex.max_regs_per_thread,
        tg_mem_bytes=(scratch.alloc_cap_bytes or scratch.full_hit_bytes) if scratch else 0,
        cache_line_bytes=hw.memory.cache_line_bytes, dram_read_gbs=main.read_gbs,
        dram_write_gbs=main.write_gbs, dram_rw_gbs=main.rw_gbs,
        l2_bytes=cache.full_hit_bytes if cache else 0,
        l2_gbs=cache.read_gbs if cache else main.rw_gbs,
        l2_tail_bytes=cache.partial_hit_tail_bytes if cache else 0,
        l2_tail_gbs=(cache.tail_gbs or cache.read_gbs) if cache else main.rw_gbs,
        matrix_tops=matrix, vector_tflops=vector, issue_us=sync.issue_us,
        raw_barrier_us=sync.serial_drain_us, war_barrier_us=sync.effective_exec_war_drain_us,
        blit_us=sync.enc_switch_us, pdl_overlap_us=sync.pdl_saved_us, handoff_us=sync.event_us,
        graph_us=sync.graph_launch_us, has_pdl=sync.has_pdl, has_atomic_ltw=sync.has_atomic_ltw,
        has_intra_encoder_concurrency=sync.effective_has_intra_encoder_concurrency,
        tmem_cols=512 if tensor_memory else 0, matrix_tops_by_dtype=tuple(sorted(rates.items())))


def _check_scoped_overlay(overlay):
    if "fusion_cost_v1" in overlay:
        raise ValueError("ambiguous legacy overlay: top-level fusion_cost_v1 cannot be combined with by_sku")
    if not isinstance(overlay["by_sku"], dict):
        raise ValueError("expected by_sku mapping")


def load_fusion_cost_profile(profile_or_hw: FusionCostProfile | TargetProfile | HardwareKnowledge,
                             *, overlay: dict | PhysicalCalibrationOverlay | None = None,
                             physical: dict | PhysicalCalibrationOverlay | None = None,
                             expected_sku: SkuFingerprint | None = None,
                             regime: str | None = None) -> FusionCostProfile:
    """Lift execution limits, then apply a cost block or an explicit table containing it."""
    p = profile_or_hw
    if overlay is not None and (physical is not None or
                                isinstance(p, FusionCostProfile) and p.physical_overlay_sha256):
        raise ValueError("cannot combine physical and legacy overlays")
    if isinstance(overlay, PhysicalCalibrationOverlay) or (
            isinstance(overlay, dict) and overlay.get("schema") == "selkie.physical_calibration.v1"):
        physical, overlay = overlay, None
    if physical is not None:
        if not isinstance(p, TargetProfile):
            raise SkuFingerprintMismatch("physical calibration requires a TargetProfile")
        if isinstance(physical, dict):
            physical = PhysicalCalibrationOverlay.from_dict(physical, expected_sku=expected_sku)
        if not isinstance(physical, PhysicalCalibrationOverlay):
            raise TypeError("expected a PhysicalCalibrationOverlay or its serialized mapping")
        p = apply_tier_b_overlay(p, physical, expected_sku=expected_sku)
    if isinstance(p, TargetProfile):
        p = _from_hardware(p.knowledge, p.key.sku, p.schedule_arch or p.key.arch,
                           projection_fixture=bool(p.projection_fixture))
    elif isinstance(p, HardwareKnowledge):
        p = _from_hardware(p, p.schedule_arch or "anonymous", p.schedule_arch)
    elif not isinstance(p, FusionCostProfile):
        raise TypeError("expected a cost profile, target profile or hardware knowledge")
    if physical is not None:
        active = {r.kernel_class: r.params for r in physical.regimes
                  if r.decision in ("enabled", "prediction_only")}
        gather = active.get("gqa_paged_decode", active.get("moe_gather", ()))
        p = replace(p, physical_overlay_sha256=physical.payload_sha256,
                    physical_sku_fingerprint=physical.sku.device_key_sha256,
                    bw_stream_read_gbs=p.dram_read_gbs,
                    bw_gather_read_gbs=dict(gather).get("bw_gather_read_gbs"),
                    regime_params=tuple(sorted(active.items())))
    elif isinstance(overlay, dict):
        p = _apply_legacy_overlay(p, overlay)
    return p.for_kernel_class(regime) if regime is not None else p


def _apply_legacy_overlay(p, overlay):
    scoped = "by_sku" in overlay
    if scoped:
        _check_scoped_overlay(overlay)
        if p.sku not in overlay["by_sku"]:
            raise SkuFingerprintMismatch(f"SKU {p.sku!r} missing from by_sku overlay")
        overlay = overlay["by_sku"][p.sku]
        if not isinstance(overlay, dict):
            raise ValueError("expected a SKU cost mapping")
    overlay = overlay.get("fusion_cost_v1", overlay)
    if not isinstance(overlay, dict):
        return p

    edits = {}
    for field in fields(p):
        # Only rates and timing parameters are floats. Limits and capabilities
        # belong to the selected hardware row in a multi-device table.
        if scoped and field.type is not float:
            continue
        key = field.name
        value = overlay.get(key)
        if key == "matrix_tops" and value is not None and (
                type(value) not in (float, int) or not isfinite(value) or value <= 0):
            raise ValueError("matrix_tops must be finite and positive")
        if field.type is bool:
            if isinstance(value, bool):
                edits[key] = value
        elif field.type in (float, int) and type(value) in (float, int) and isfinite(value):
            if value < 0 or field.type is int and int(value) != value:
                continue
            if key in ("n_cores", "wave_size", "max_threads_per_core", "max_threads_per_group",
                       "dram_read_gbs", "dram_write_gbs", "dram_rw_gbs", "l2_gbs") and value <= 0:
                continue
            edits[key] = field.type(value)
    if not edits:
        return p
    recorded = dict(p.overlay_v1) | edits
    if "matrix_tops" in edits:
        rates = dict(p.matrix_tops_by_dtype, bf16=edits["matrix_tops"])
        edits.update(matrix_source="overlay", matrix_tops_by_dtype=tuple(sorted(rates.items())))
    return replace(p, **edits, overlay_v1=tuple(sorted(recorded.items())))


def _pool_profile(raw: dict) -> FusionCostProfile:
    """The composite table's host pool is the dispatching engine. A worker is one lane."""
    platform = HardwareProfile.from_dict(raw)
    engine = next(e for e in platform.knowledge.engines if e.pool)
    pool = engine.pool[0]
    rates = {entry.key: entry.tops for entry in engine.gemm_tops}
    return FusionCostProfile(
        sku=platform.platform_id, n_cores=engine.cores_each, wave_size=1, max_threads_per_core=1,
        max_threads_per_group=1, regs_per_core=0, max_regs_per_thread=0, tg_mem_bytes=0,
        cache_line_bytes=pool.svl_bytes, dram_read_gbs=pool.dram_read_gbs,
        dram_write_gbs=pool.dram_write_gbs, dram_rw_gbs=pool.dram_rw_gbs,
        l2_bytes=pool.slc_bytes, l2_gbs=pool.slc_gbs, l2_tail_bytes=pool.slc_bytes,
        l2_tail_gbs=pool.slc_gbs, matrix_tops=max(rates.values()), vector_tflops=rates["fp32"],
        issue_us=pool.barrier_fast_us, raw_barrier_us=pool.barrier_wide_us,
        war_barrier_us=pool.barrier_fast_us, blit_us=0., pdl_overlap_us=0.,
        handoff_us=platform.knowledge.fabric.iosurf_lock_us, graph_us=0.,
        has_pdl=False, has_atomic_ltw=False, has_intra_encoder_concurrency=False)


@lru_cache
def _catalog_rates(sku: str) -> tuple[tuple[str, float], ...]:
    row = next((r for r in HardwareCatalog.load_default().priors if r.id == sku), None)
    if row is None or not row.calibrated or row.metadata.get("has_nax") is not True:
        raise ValueError(f"missing calibrated NAX hardware for {sku!r}")
    rates = tuple((dtype, param.mean) for dtype in ("bf16", "fp8", "fp4")
                  if (param := row.params.get(dtype + "_tops")) is not None
                  and isfinite(param.mean) and param.mean > 0)
    if "bf16" not in dict(rates):
        raise ValueError(f"missing BF16 rate for {sku!r}")
    return rates


def _direct_runtime(raw: dict) -> FusionCostProfile:
    row = raw["runtimes"]["m4_direct"]
    rates = _catalog_rates(raw["sku"])
    # The sweep is an alternative RAW measurement. Keep the direct runtime's
    # measured WAR fallback separate, as in the simulator's epoch drain.
    return replace(load_fusion_cost_profile(SYNTHETIC_M5U_PROFILE),
                   sku=raw["sku"], matrix_tops=dict(rates)["bf16"],
                   matrix_tops_by_dtype=rates, matrix_source="catalog_bf16",
                   issue_us=row["issue_us"], raw_barrier_us=row["drain_us"],
                   war_barrier_us=row.get("exec_war_drain_us", 2.08),
                   graph_us=row["graph_us"], blit_us=0.,
                   overlay_v1=(("barrier_sweep_drain_us", row["barrier_sweep_drain_us"]),))


def load_fusion_cost_profile_from_table(table_path_or_dict: str | Path | dict,
                                        *, sku: str | None = None,
                                        physical: dict | PhysicalCalibrationOverlay | None = None,
                                        expected_sku: SkuFingerprint | None = None,
                                        regime: str | None = None) -> FusionCostProfile:
    """Load a table offline. Only unscoped stock tables default to their first SKU."""
    table = table_path_or_dict
    if not isinstance(table, dict):
        table = json.loads(Path(table).read_text(encoding="utf-8"))
    if "by_sku" in table:
        _check_scoped_overlay(table)
        if "profiles" not in table or sku is None:
            raise ValueError("by_sku requires profiles and an explicit SKU")
    raw = strip_fusion_cost_overlay(table)
    row = {}
    target = None
    if "profiles" in raw:
        profiles = raw["profiles"]
        sku = NVIDIA_SKU_ALIASES.get(sku, sku) if sku else next(iter(profiles))
        if sku not in profiles:
            raise ValueError(f"unknown SKU {sku!r}")
        row = profiles[sku]
        if physical is not None:
            target = EXTENDED_HARDWARE_PROFILES.get(sku)
            if (target is None or target.key.cores != row["cores"]
                    or raw.get("arch", target.key.arch) != target.key.arch):
                raise SkuFingerprintMismatch(f"no matching target profile for {sku!r}")
        if "mma_shapes" in raw:
            # Both discrete GPU families use the same table schema.
            hw = hw_from_nvidia_table(raw, strip_fusion_cost_overlay(row))
            if target is not None:
                if hw.memory.outer_cache().full_hit_bytes != target.cache_bytes:
                    raise SkuFingerprintMismatch("table L2 geometry mismatch")
                target = replace(target, hw=hw)
            p = _from_hardware(hw, sku, raw["arch"])
            p = replace(p, pdl_overlap_us=row.get("pdl_overlap_us", p.pdl_overlap_us))
        else:
            # Schedule-only rows share the generation's projection.
            target = target or HARDWARE_PROFILES.get(sku, HARDWARE_PROFILES["m4_max_40c"])
            p = replace(load_fusion_cost_profile(target), sku=sku, n_cores=row["cores"],
                        max_regs_per_thread=row.get("max_vgprs", target.max_vgprs))
    elif "runtimes" in raw:
        p = _direct_runtime(raw)
        row = raw["runtimes"]["m4_direct"]
    elif "platform_id" in raw:
        p = _pool_profile(raw)
    elif "mxu_dim" in raw:
        target = TPU_HARDWARE_PROFILES[sku or f"tpu_{raw['arch']}_1"]
        if physical is not None and (target.key.arch != raw["arch"] or target.tpu.mxu_dim != raw["mxu_dim"]):
            raise SkuFingerprintMismatch("TPU table architecture mismatch")
        p = load_fusion_cost_profile(target)
        p = replace(p, tg_mem_bytes=raw["max_vmem_limit_bytes"])
    elif "key" in raw:
        target = TargetProfile.from_dict(raw)
        if physical is not None and sku is not None and sku != target.key.sku:
            raise SkuFingerprintMismatch("target table SKU mismatch")
        p = load_fusion_cost_profile(target)
    else:
        p = load_fusion_cost_profile(HardwareKnowledge.from_dict(raw))
    if physical is not None:
        if "by_sku" in table or "fusion_cost_v1" in table or "fusion_cost_v1" in row:
            raise ValueError("cannot combine physical and legacy overlays")
        if target is None:
            raise SkuFingerprintMismatch("physical calibration requires a TargetProfile")
        calibrated = load_fusion_cost_profile(target, physical=physical, expected_sku=expected_sku,
                                              regime=regime)
        return replace(calibrated, tg_mem_bytes=p.tg_mem_bytes, pdl_overlap_us=p.pdl_overlap_us,
                       max_regs_per_thread=p.max_regs_per_thread)
    if "by_sku" in table:
        return load_fusion_cost_profile(p, overlay=table, regime=regime)
    p = load_fusion_cost_profile(p, overlay=table.get("fusion_cost_v1"))
    return load_fusion_cost_profile(p, overlay=row.get("fusion_cost_v1"), regime=regime)


M5_ULTRA_CARBON_REFERENCE = load_fusion_cost_profile_from_table(load_metal4_overlay())


@dataclass(frozen=True, slots=True)
class KernelFootprint:
    grid_tgs: int
    threads_per_tg: int
    tg_mem_bytes: int
    regs_per_thread: int
    dram_read_bytes: int
    dram_write_bytes: int
    l2_bytes: int
    flops: float
    use_matrix: bool
    serial_lanes: int = 0
    replicated_input_bytes: int = 0
    tmem_cols: int = 0
    name: str = ""
    math_dtype: str | None = None


@dataclass(frozen=True, slots=True)
class OccupancyResult:
    waves_per_tg: int
    active_tgs_per_core: int
    occupancy_fraction: float
    limited_by: str
    feasible: bool


def _fill_fraction(grid: int, cores: int, waves: int, hide: float, groups: int) -> float:
    rounds = ceil(grid / cores)
    return grid / (cores * rounds) * min(1., min(groups, rounds) * waves / hide)


def compute_occupancy(fp: KernelFootprint, profile: FusionCostProfile) -> OccupancyResult:
    p = profile
    maximum = max(1, p.max_threads_per_core // p.wave_size)
    waves = ceil(fp.threads_per_tg / p.wave_size)
    if fp.grid_tgs <= 0 or waves <= 0 or fp.threads_per_tg > p.max_threads_per_group:
        return OccupancyResult(waves, 0, 0., "waves", False)
    limits = {"waves": maximum // waves}
    if fp.tg_mem_bytes:
        limits["tg_mem"] = p.tg_mem_bytes // fp.tg_mem_bytes
    if fp.regs_per_thread:
        limits["regs"] = (p.regs_per_core // (fp.regs_per_thread * waves * p.wave_size)
                          if fp.regs_per_thread <= p.max_regs_per_thread else 0)
    if p.tmem_cols > 0 and fp.tmem_cols > p.tmem_cols:
        limits["tmem"] = 0
    reason = min(limits, key=limits.get)
    groups = max(0, limits[reason])
    phi = _fill_fraction(fp.grid_tgs, p.n_cores, waves, max(1., maximum / 4), groups)
    return OccupancyResult(waves, groups, phi, reason, groups > 0)


@dataclass(frozen=True, slots=True)
class ResidencyCliffCheck:
    crossed_cliff: bool
    reason: str
    rollback_recommended: bool
    base_occ: OccupancyResult
    fused_occ: OccupancyResult


def check_residency_cliff(base_fp: KernelFootprint, fused_fp: KernelFootprint,
                          profile: FusionCostProfile) -> ResidencyCliffCheck:
    base = compute_occupancy(base_fp, profile)
    fused = compute_occupancy(fused_fp, profile)
    reason = ""
    if not fused.feasible:
        reason = f"infeasible {fused.limited_by}"
    elif (profile.tmem_cols > 0 or profile.sku.split("_")[-1] == "sm103") and (
            fused_fp.tg_mem_bytes > 232448 or fused_fp.tmem_cols > 512):
        reason = "shared memory or tensor memory exceeds the hardware limit"
    elif profile.sku.lower().startswith(("m5", "apple10")) and (
            base_fp.tg_mem_bytes <= 16384 < fused_fp.tg_mem_bytes):
        reason = "threadgroup memory exceeds 16384 bytes"
    elif (fused.active_tgs_per_core < base.active_tgs_per_core
          and fused.occupancy_fraction < base.occupancy_fraction):
        reason = f"{fused.limited_by} reduced effective occupancy"
    return ResidencyCliffCheck(bool(reason), reason, bool(reason), base, fused)


def estimate_kernel_body_us(fp: KernelFootprint, profile: FusionCostProfile) -> float:
    """Price one body, excluding dispatch and inter-kernel synchronization."""
    p = profile
    occ = compute_occupancy(fp, p)
    if not occ.feasible:
        return inf
    phi = occ.occupancy_fraction
    memory = (fp.dram_read_bytes / p.dram_read_gbs + fp.dram_write_bytes / p.dram_write_gbs
              + fp.l2_bytes / p.l2_gbs) / (1000 * phi)
    rate = matrix_tops_for(p, fp.math_dtype or "bf16") if fp.use_matrix else p.vector_tflops
    body = max(memory, fp.flops / (1e6 * max(rate, 1e-9) * phi))
    if fp.serial_lanes > 0:
        lane_rate = p.vector_tflops * fp.serial_lanes / (p.n_cores * p.wave_size)
        body += p.serial_lane_penalty_factor * fp.flops / (1e6 * max(lane_rate, 1e-9))
    return body + (fp.grid_tgs - 1) * fp.replicated_input_bytes / (
        1000 * max(p.l2_gbs, p.dram_read_gbs) * max(phi, 1e-9))


@dataclass(frozen=True, slots=True)
class FusionCostDelta:
    baseline_us: float
    fused_us: float
    delta_us: float
    saving_us: float
    threshold_us: float
    accepted: bool


def _roundtrip_us(size: int, p: FusionCostProfile) -> float:
    rate = p.dram_rw_gbs if size > p.l2_bytes > 0 else p.l2_gbs
    return 2 * size / (1000 * rate)


def delta_fuse_us(body_u_us: float, body_v_us: float, body_fused_us: float,
                  mid_bytes: int, profile: FusionCostProfile, *, sole_fence: bool = True,
                  fence_kind: str = "raw", noise_us: float = 0., use_gate: bool = True) -> FusionCostDelta:
    """Cancel the common dispatch. A surviving fence cannot contribute to savings."""
    p = profile
    fences = {"raw": p.raw_barrier_us, "war": p.war_barrier_us, "blit": p.blit_us}
    drain = fences.get(fence_kind, 0.) if sole_fence else 0.
    baseline = body_u_us + body_v_us + p.issue_us + drain + _roundtrip_us(mid_bytes, p)
    delta = body_fused_us - baseline
    # The unchanged projection can dominate both alternatives. Apply
    # the noise floor to the net saving after cancelling that common work.
    threshold = max(.5, noise_us) if use_gate else 0.
    return FusionCostDelta(baseline, body_fused_us, delta, -delta, threshold, -delta > threshold)


@dataclass(frozen=True, slots=True)
class AttnFlipDecision:
    choice: str
    baseline_us: float
    candidate_us: float
    saving_us: float
    reason: str


def _attention_rate(p, math_dtype, noise_us, *geometry):
    rate = matrix_tops_for(p, math_dtype)
    if (any(type(n) is not int or n <= 0 for n in geometry)
            or not all(isfinite(v) and v > 0 for v in
                       (rate, p.dram_read_gbs, p.dram_write_gbs, p.dram_rw_gbs, p.l2_gbs))
            or not all(isfinite(v) and v >= 0 for v in (noise_us, p.issue_us, p.raw_barrier_us))):
        raise ValueError("invalid attention geometry or rates")
    return rate * 1e6


def _flip(incumbent, alternative, baseline, candidate, noise, residency):
    if not isfinite(baseline) or not isfinite(candidate):
        raise ValueError("nonfinite attention cost")
    saving = baseline - candidate
    if residency is not None and (residency.crossed_cliff or not residency.fused_occ.feasible):
        return AttnFlipDecision(incumbent, baseline, candidate, saving, residency.reason)
    switch = saving > max(.5, .03 * baseline, noise)
    return AttnFlipDecision(alternative if switch else incumbent, baseline, candidate, saving,
                            "profitable" if switch else "below saving threshold")


def select_qkv(p: FusionCostProfile, M: int, D: int, Nq: int, Nkv: int,
               weight_bytes: tuple[int, int, int], *, act_bytes: int = 2,
               math_dtype: str = "bf16", noise_us: float = 0.,
               residency: ResidencyCliffCheck | None = None) -> AttnFlipDecision:
    """Price independent projections. Supply residency when the launch tile changes."""
    if len(weight_bytes) != 3:
        raise ValueError("expected Q, K and V weight sizes")
    rate = _attention_rate(p, math_dtype, noise_us, M, D, Nq, Nkv, act_bytes, *weight_bytes)
    x = M * D * act_bytes
    read_x = x / (p.l2_gbs if x <= p.l2_bytes else p.dram_read_gbs)

    def body(n, size):
        memory = size / p.dram_read_gbs + M * n * act_bytes / p.dram_write_gbs + read_x
        return max(memory / 1000, 2 * M * D * n / rate)

    split = sum(body(n, w) for n, w in zip((Nq, Nkv, Nkv), weight_bytes)) + 2 * p.issue_us
    return _flip("split", "fused", split, body(Nq + 2 * Nkv, sum(weight_bytes)), noise_us, residency)


def select_mla(p: FusionCostProfile, B: int, S: int, q: int, H: int, dc: int, dn: int,
               dr: int, dv: int, *, cache: str, bpe: int = 2, math_dtype: str = "bf16",
               noise_us: float = 0., residency: ResidencyCliffCheck | None = None) -> AttnFlipDecision:
    """Compare streaming MLA paths for latent, expanded, or both cache layouts.

    Latent-only starts absorbed. An available expanded cache is the incumbent.
    Rotary channels remain separate and split latent outputs accumulate in FP32.
    """
    rate = _attention_rate(p, math_dtype, noise_us, B, S, q, H, dc, dn, dr, dv, bpe)
    if cache not in ("latent", "expanded", "both"):
        raise ValueError("unknown MLA cache layout")
    width = dn + dv
    weights = H * dc * width * bpe
    latent = B * S * (dc + dr) * bpe
    expanded = B * S * (H * width + dr) * bpe
    score = 2 * B * q * S * H * (width + dr)
    cached = max(expanded / (1000 * p.dram_read_gbs), score / rate)
    if cache == "expanded":
        return AttnFlipDecision("expanded", cached, cached, 0., "only expanded cache available")
    read = (weights + latent) / (1000 * p.dram_read_gbs)
    mid_bw = p.l2_gbs if expanded <= p.l2_bytes else p.dram_rw_gbs
    expand = max(read + 2 * expanded / (1000 * mid_bw),
                 (2 * B * S * H * dc * width + score) / rate) + p.issue_us + p.raw_barrier_us
    absorb = max(read, 2 * B * q * H * (dc * width + S * (2 * dc + dr)) / rate)
    if cache == "latent":
        return _flip("absorb", "expand_latent", absorb, expand, noise_us, residency)
    return _flip("expanded", "absorb" if absorb <= expand else "expand_latent",
                 cached, min(absorb, expand), noise_us, residency)


def split_cost_us(base_body_us: float, split_k: int, partial_bytes_per_split: int,
                  reduce_body_us: float, profile: FusionCostProfile, *, cores: int | None = None,
                  waves_per_tg: int = 4, wave_hide_fraction: float | None = None) -> float:
    """Price a grid of K partitions. Without partials or reduction this is a single pass."""
    cores = profile.n_cores if cores is None else cores
    fraction = .25 if wave_hide_fraction is None else wave_hide_fraction
    if min(split_k, cores, waves_per_tg, fraction) <= 0:
        raise ValueError("expected positive launch geometry and wave hiding fraction")
    maximum = max(1, profile.max_threads_per_core // profile.wave_size)
    phi = _fill_fraction(split_k, cores, waves_per_tg, max(1., maximum * fraction), split_k)
    cost = base_body_us / phi
    if split_k > 1 and (partial_bytes_per_split or reduce_body_us):
        cost += (profile.issue_us + profile.raw_barrier_us + reduce_body_us
                 + _roundtrip_us(split_k * partial_bytes_per_split, profile))
    return cost


def select_kv_attention_strategy(base_work_us: float, cascade_us: float, *, split_k: int,
                                 profile: FusionCostProfile, partial_bytes_per_split: int = 0,
                                 reduce_body_us: float = 0., waves_per_tg: int = 4) -> tuple[str, float, float]:
    unified = split_cost_us(base_work_us, split_k, partial_bytes_per_split, reduce_body_us,
                            profile, waves_per_tg=waves_per_tg)
    return ("unified" if unified < cascade_us else "cascade", unified, cascade_us)


def delta_coschedule_us(footprints: Sequence[KernelFootprint], profile: FusionCostProfile,
                        *, base_hot_bytes: int = 0) -> float:
    """Concurrent minus sequential body time, bounded by shared resources."""
    p = profile
    if len(footprints) < 2 or not p.has_intra_encoder_concurrency:
        return 0.
    # Legacy direct-runtime overlap samples encode work in synthetic atom
    # units. Compiler projections always supply an explicit arithmetic dtype.
    if p.matrix_source == "catalog_bf16" and all(fp.math_dtype is None for fp in footprints):
        p = replace(p, matrix_tops=load_fusion_cost_profile(SYNTHETIC_M5U_PROFILE).matrix_tops)
    bodies = [estimate_kernel_body_us(fp, p) for fp in footprints]
    if not all(map(isfinite, bodies)):
        return inf
    memory = fsum(fp.dram_read_bytes / p.dram_read_gbs + fp.dram_write_bytes / p.dram_write_gbs
                  + fp.l2_bytes / p.l2_gbs for fp in footprints) / 1000
    matrix = fsum(fp.flops / (1e6 * max(matrix_tops_for(p, fp.math_dtype or "bf16"), 1e-9))
                  for fp in footprints if fp.use_matrix)
    vector = fsum(fp.flops for fp in footprints if not fp.use_matrix) / (1e6 * max(p.vector_tflops, 1e-9))
    # Charge newly displaced bytes only. Each body already includes L2 time.
    free = max(0, p.l2_bytes - base_hot_bytes)
    spill = max(0, sum(min(free, fp.l2_bytes) for fp in footprints) - free)
    tail = min(spill, max(0, p.l2_tail_bytes - max(base_hot_bytes, p.l2_bytes)))
    extra = (spill - tail) * max(0., 1 / p.dram_rw_gbs - 1 / p.l2_gbs)
    if tail:
        extra += tail * max(0., 1 / p.l2_tail_gbs - 1 / p.l2_gbs)
    return max(max(bodies), memory, matrix, vector) + extra / 1000 - fsum(bodies)


def placement_cost_us(body_us: float, profile: FusionCostProfile, *, link_gbs: float | None = None,
                      handoff_bytes: int = 0, handoff_count: int = 1) -> float:
    """Include a fixed handoff and payload per crossing, defaulting to shared memory."""
    rate = profile.dram_rw_gbs if link_gbs is None else link_gbs
    if rate <= 0 or handoff_count < 0 or handoff_bytes < 0:
        raise ValueError("expected positive bandwidth and nonnegative handoffs")
    return body_us + handoff_count * (profile.handoff_us + handoff_bytes / (1000 * rate))


@dataclass(frozen=True, slots=True)
class ProducerSwitchSolution:
    cost: float
    switches: tuple[bool, ...]

    @property
    def total_cost(self) -> float:
        return self.cost

    @property
    def active(self) -> bool:
        return any(self.switches)


@dataclass(frozen=True, slots=True)
class SharedProducerProblem:
    """k consumers can each pay m, or read for r after a one-time write w."""
    k: int
    w: float
    r: float
    m: float

    def solution(self, share: bool) -> ProducerSwitchSolution:
        if self.k < 0 or any(x < 0 or not isfinite(x) for x in (self.w, self.r, self.m)):
            raise ValueError("expected nonnegative fanout and finite nonnegative costs")
        cost = self.w + self.k * self.r if share and self.k else self.k * self.m
        return ProducerSwitchSolution(cost, (share,) * self.k)


def solve_shared_producer_family(k: int, w: float, r: float, m: float) -> ProducerSwitchSolution:
    """Once active, sharing has constant marginal cost. An endpoint is always optimal."""
    return SharedProducerProblem(k, w, r, m).solution(w + k * r < k * m)


def solve_shared_producer_tree_baseline(k: int, w: float, r: float, m: float) -> ProducerSwitchSolution:
    """Each tree independently considers the entire write charge."""
    return SharedProducerProblem(k, w, r, m).solution(w + r < m)


def solve_shared_producer_single_flip_baseline(k: int, w: float, r: float,
                                               m: float) -> ProducerSwitchSolution:
    """From no sharing, the first strict improvement pays w. Subsequent flips pay r."""
    return SharedProducerProblem(k, w, r, m).solution(k > 0 and w + r < m)


@dataclass(frozen=True, slots=True)
class ConsumerOption:
    """An alternative with local cost, excluding the fixed cost of its producers."""
    consumer: str
    option: str
    cost_us: float
    producers: frozenset[str] = frozenset()


def select_coordinated_producers(
    producer_costs: dict[str, float], consumers: Sequence[ConsumerOption],
    *, max_passes: int | None = None,
) -> tuple[frozenset[str], dict[str, str], float]:
    """Greedy seed followed by strict all-consumer activation and retirement moves.

    Recompute costs from actual dependencies after each proposal. This is exact
    for one homogeneous family and a local search for general menus.
    """
    if max_passes is not None and (type(max_passes) is not int or max_passes <= 0):
        raise ValueError("expected a positive pass limit")
    if any(cost < 0 or not isfinite(cost) for cost in producer_costs.values()):
        raise ValueError("expected finite nonnegative producer costs")
    menus = defaultdict(dict)
    for option in consumers:
        if (option.option in menus[option.consumer] or not isfinite(option.cost_us)
                or option.cost_us < 0 or not option.producers <= producer_costs.keys()):
            raise ValueError("invalid consumer cost, duplicate alternative or unknown producer")
        menus[option.consumer][option.option] = option
    order = sorted(menus)

    def charge(names):
        return fsum(producer_costs[name] for name in sorted(names))

    def evaluate(choices):
        selected = [menus[c][choices[c]] for c in order]
        used = frozenset(p for o in selected for p in o.producers)
        return used, choices, charge(used) + fsum(o.cost_us for o in selected)

    def propose(active, retire=None):
        prepaid = set(active)
        choices = {}
        for consumer in order:
            options = (o for o in menus[consumer].values() if retire not in o.producers)
            best = min(options, key=lambda o: (o.cost_us + charge(o.producers - prepaid),
                                               len(o.producers), o.option), default=None)
            if best is None:
                return None
            choices[consumer] = best.option
            prepaid.update(best.producers)
        return evaluate(choices)

    tree = {c: min(menus[c].values(), key=lambda o: (o.cost_us + charge(o.producers), o.option)).option
            for c in order}
    current = min(propose(frozenset()), evaluate(tree), key=lambda x: x[2])
    producers = sorted(producer_costs)
    passes = 0
    while max_passes is None or passes < max_passes:
        passes += 1
        active = current[0]
        # Revisit early choices after the greedy pass paid for later dependencies.
        refreshed = propose(active)
        best = refreshed if refreshed[2] < current[2] else current
        for name in producers:
            trial = (propose(active - {name}, retire=name) if name in active
                     else propose(active | {name}))
            if trial is not None and trial[2] < best[2]:
                best = trial
        # A single menu change may retire multiple producers together.
        # Only the last user earns the retirement credit.
        counts = Counter(p for c in order for p in menus[c][current[1][c]].producers)
        for c in order:
            old = menus[c][current[1][c]]
            last = {p for p in old.producers if counts[p] == 1}
            for choice in sorted(menus[c]):
                new = menus[c][choice]
                if (new.cost_us + charge(new.producers - active)
                        < old.cost_us + charge(last - new.producers)):
                    trial = evaluate(current[1] | {c: choice})
                    if trial[2] < best[2]:
                        best = trial
        if best is current:
            return current
        current = best
    return current
