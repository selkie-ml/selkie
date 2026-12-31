"""Offline fusion and placement estimates in microseconds, with decimal GB/s and TOP/s."""
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from math import ceil, fsum, inf, isfinite
from pathlib import Path

from ..hw_knowledge import HardwareKnowledge, HardwareProfile, hw_from_nvidia_table
from ..schedule import load_metal4_overlay
from ..target import (HARDWARE_PROFILES, NVIDIA_SKU_ALIASES, SYNTHETIC_M5U_PROFILE,
                      TPU_HARDWARE_PROFILES, TargetProfile)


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


def strip_fusion_cost_overlay(raw_table: dict) -> dict:
    """Preserve strict hardware schemas and leave the caller's nested records intact."""
    return {k: v for k, v in raw_table.items() if k != "fusion_cost_v1"}


def _from_hardware(hw: HardwareKnowledge, sku: str, arch: str | None) -> FusionCostProfile:
    ex, sync = hw.execution, hw.sync
    main, cache = hw.memory.main_level(), hw.memory.outer_cache()
    scratch = hw.memory.scratchpad()
    vector = max((a.sustained_tops for a in hw.atoms if a.tag == "fp32"), default=0.)
    matrix = max((a.sustained_tops for a in hw.atoms if a.tag != "fp32"), default=vector)
    # Older standalone records omit the architecture but retain the tensor-memory atom.
    tensor_memory = (arch == "sm103" or "b300" in sku.lower() or
                     (arch is None and any(a.tag == "fp4" and (a.atom_m, a.atom_n, a.atom_k)
                                           == (128, 128, 64) for a in hw.atoms)))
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
        tmem_cols=512 if tensor_memory else 0)


def load_fusion_cost_profile(profile_or_hw: FusionCostProfile | TargetProfile | HardwareKnowledge,
                             *, overlay: dict | None = None) -> FusionCostProfile:
    """Lift execution limits, then apply a cost block or an explicit table containing it."""
    p = profile_or_hw
    if isinstance(p, TargetProfile):
        p = _from_hardware(p.knowledge, p.key.sku, p.schedule_arch or p.key.arch)
    elif isinstance(p, HardwareKnowledge):
        p = _from_hardware(p, p.schedule_arch or "anonymous", p.schedule_arch)
    elif not isinstance(p, FusionCostProfile):
        raise TypeError("expected a cost profile, target profile or hardware knowledge")
    if isinstance(overlay, dict):
        overlay = overlay.get("fusion_cost_v1", overlay)
    if not isinstance(overlay, dict):
        return p

    edits = {}
    for field in fields(p):
        key = field.name
        value = overlay.get(key)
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


def _direct_runtime(raw: dict) -> FusionCostProfile:
    row = raw["runtimes"]["m4_direct"]
    # The sweep is an alternative RAW measurement. Keep the direct runtime's
    # measured WAR fallback separate, as in the simulator's epoch drain.
    return replace(load_fusion_cost_profile(SYNTHETIC_M5U_PROFILE),
                   issue_us=row["issue_us"], raw_barrier_us=row["drain_us"],
                   war_barrier_us=row.get("exec_war_drain_us", 2.08),
                   graph_us=row["graph_us"], blit_us=0.,
                   overlay_v1=(("barrier_sweep_drain_us", row["barrier_sweep_drain_us"]),))


def load_fusion_cost_profile_from_table(table_path_or_dict: str | Path | dict,
                                        *, sku: str | None = None) -> FusionCostProfile:
    """Load a table offline. The first declared SKU is the default for multi-SKU tables."""
    table = table_path_or_dict
    if not isinstance(table, dict):
        table = json.loads(Path(table).read_text(encoding="utf-8"))
    raw = strip_fusion_cost_overlay(table)
    row = {}
    if "profiles" in raw:
        profiles = raw["profiles"]
        sku = NVIDIA_SKU_ALIASES.get(sku, sku) if sku else next(iter(profiles))
        if sku not in profiles:
            raise ValueError(f"unknown SKU {sku!r}")
        row = profiles[sku]
        if "mma_shapes" in raw:
            # Both discrete GPU families use the same table schema.
            hw = hw_from_nvidia_table(raw, strip_fusion_cost_overlay(row))
            p = _from_hardware(hw, sku, raw["arch"])
            p = replace(p, pdl_overlap_us=row.get("pdl_overlap_us", p.pdl_overlap_us))
        else:
            # Schedule-only rows share the generation's projection.
            target = HARDWARE_PROFILES.get(sku, HARDWARE_PROFILES["m4_max_40c"])
            p = replace(load_fusion_cost_profile(target), sku=sku, n_cores=row["cores"],
                        max_regs_per_thread=row.get("max_vgprs", target.max_vgprs))
    elif "runtimes" in raw:
        p = _direct_runtime(raw)
        row = raw["runtimes"]["m4_direct"]
    elif "platform_id" in raw:
        p = _pool_profile(raw)
    elif "mxu_dim" in raw:
        p = load_fusion_cost_profile(TPU_HARDWARE_PROFILES[sku or f"tpu_{raw['arch']}_1"])
        p = replace(p, tg_mem_bytes=raw["max_vmem_limit_bytes"])
    elif "key" in raw:
        p = load_fusion_cost_profile(TargetProfile.from_dict(raw))
    else:
        p = load_fusion_cost_profile(HardwareKnowledge.from_dict(raw))
    p = load_fusion_cost_profile(p, overlay=table.get("fusion_cost_v1"))
    return load_fusion_cost_profile(p, overlay=row.get("fusion_cost_v1"))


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
    elif ("b300" in profile.sku.lower() or "sm103" in profile.sku.lower()) and (
            fused_fp.tg_mem_bytes > 232448 or fused_fp.tmem_cols > 512):
        reason = "shared memory or tensor memory exceeds the hardware limit"
    elif profile.sku.lower().startswith(("m5", "apple10")) and (
            base_fp.tg_mem_bytes <= 16384 < fused_fp.tg_mem_bytes):
        reason = "threadgroup memory exceeds 16384 bytes"
    elif fused.active_tgs_per_core < base.active_tgs_per_core:
        reason = f"{fused.limited_by} reduced resident groups per core"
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
    rate = p.matrix_tops if fp.use_matrix else p.vector_tflops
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
    threshold = max(.5, .03 * baseline, noise_us) if use_gate else 0.
    return FusionCostDelta(baseline, body_fused_us, delta, -delta, threshold, -delta > threshold)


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
    bodies = [estimate_kernel_body_us(fp, p) for fp in footprints]
    if not all(map(isfinite, bodies)):
        return inf
    memory = fsum(fp.dram_read_bytes / p.dram_read_gbs + fp.dram_write_bytes / p.dram_write_gbs
                  + fp.l2_bytes / p.l2_gbs for fp in footprints) / 1000
    matrix = fsum(fp.flops for fp in footprints if fp.use_matrix) / (1e6 * max(p.matrix_tops, 1e-9))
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
