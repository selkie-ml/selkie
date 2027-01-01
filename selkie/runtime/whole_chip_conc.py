"""Whole-chip service rates and scheduling from measured solo workloads.

Rates are fractions of solo throughput while contenders overlap. Durations
include the solo tail after a contender finishes. Bandwidth is decimal GB/s.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from math import ceil, floor, inf, isfinite
from typing import TYPE_CHECKING, Iterable, Literal, Sequence

from ..representation_contracts import TranslationHierarchy
from .w69b_translation_model import TranslationDemand, price_translation, unique_pages

if TYPE_CHECKING:
    from ..hw_knowledge import HardwareKnowledge


class EngineClass(str, Enum):
    SIMT_GPU = "simt_gpu"
    OOO_CPU = "ooo_cpu"
    DMA_ACCEL = "dma_accel"
    MXU_SINGLE = "mxu_single"


@dataclass(frozen=True, slots=True)
class EngineProfile:
    engine_id: str
    engine_class: EngineClass
    unit_cap: int
    port_bw_gbs: float
    lat_sens_sigma: float
    req_weight_theta: float
    has_core_partitioning: bool = False
    slip_units: float = 10.0
    staging_cap_bytes: int = 0
    translation: TranslationHierarchy | None = None
    cache_bytes: int = 0
    cache_bw_gbs: float = 0.

    def __post_init__(self):
        if (not self.engine_id or self.unit_cap < 1 or not 0 < self.port_bw_gbs < inf
                or any(v < 0 or not isfinite(v) for v in (self.lat_sens_sigma, self.req_weight_theta,
                                                          self.slip_units, self.staging_cap_bytes,
                                                          self.cache_bytes, self.cache_bw_gbs))):
            raise ValueError("invalid engine profile")


@dataclass(frozen=True, slots=True)
class WorkloadDemand:
    name: str
    engine_id: str
    solo_ms: float
    dram_gbs: float
    threads_or_tgs: int = 1
    chunk_ms: float = 0.0
    staging_bytes: int = 0
    reserved_units: int = 0
    shares_cold_weights: bool = False
    cohort_key: str = ""
    is_primary_sla: bool = False
    max_stretch: float = 1.15
    memory_demand: TranslationDemand | None = None

    def __post_init__(self):
        if (self.solo_ms <= 0 or self.threads_or_tgs < 1 or not self.max_stretch >= 1
                or any(v < 0 or not isfinite(v) for v in (self.solo_ms, self.dram_gbs, self.chunk_ms,
                                                          self.staging_bytes, self.reserved_units))):
            raise ValueError("invalid workload demand")


@dataclass(frozen=True, slots=True)
class JointServiceRate:
    x: float
    y: float
    x_core: float
    y_core: float
    s_dram_a: float
    s_dram_b: float
    union_ms: float
    overlap_ms: float
    spatial_wins: bool
    reason: str
    n_chunks_a: int
    n_chunks_b: int
    s_cache_a: float = 1.
    s_cache_b: float = 1.
    s_walker_a: float = 1.
    s_walker_b: float = 1.
    cliff_guarded: bool = False


@dataclass(frozen=True, slots=True)
class WholeChipDecision:
    mode: Literal["merge", "spatial", "time_slice", "reject"]
    rates: JointServiceRate | tuple[float, ...] | None
    bg_admitted: tuple[str, ...]
    reason: str
    predicted_union_ms: float
    predicted_serial_ms: float
    predicted_speedup: float


@dataclass(frozen=True, slots=True)
class WholeChipFabric:
    chip_bw_gbs: float
    engines: tuple[EngineProfile, ...]
    handoff_spatial_us: float = 0.0
    handoff_timeslice_us: float = 25.0
    requires_explicit_staging: bool = False
    translation_enabled: bool = False
    walker_headroom_gamma: float = .9

    def __post_init__(self):
        if (not self.engines or len({e.engine_id for e in self.engines}) != len(self.engines)
                or not 0 < self.chip_bw_gbs < inf or not 0 < self.walker_headroom_gamma <= 1
                or any(not 0 <= t < inf for t in (self.handoff_spatial_us, self.handoff_timeslice_us))):
            raise ValueError("invalid fabric or duplicate engine ID")


def fabric_from_hardware_knowledge(
    hw: HardwareKnowledge, *, extra_engines: Iterable[EngineProfile] = (),
    gpu_port_bw_gbs: float | None = None, gpu_units: int | None = None,
    has_core_partitioning: bool = False, handoff_spatial_us: float = 0.0,
    handoff_timeslice_us: float = 25.0,
    translation: TranslationHierarchy | None = None, translation_enabled: bool = False,
) -> WholeChipFabric:
    """The primary engine keeps the ID 'gpu' even on a single matrix unit."""
    bw = hw.memory.main_level().read_gbs
    units = hw.execution.cores if gpu_units is None else gpu_units
    staged = hw.execution.requires_explicit_staging
    scratch = hw.memory.scratchpad()
    cap = (scratch.alloc_cap_bytes or scratch.full_hit_bytes) if scratch else 0
    kind = EngineClass.MXU_SINGLE if staged and units == 1 else EngineClass.SIMT_GPU
    cache = hw.memory.outer_cache()
    primary = EngineProfile("gpu", kind, units, bw if gpu_port_bw_gbs is None else gpu_port_bw_gbs,
                            1., 1., has_core_partitioning, staging_cap_bytes=cap, translation=translation,
                            cache_bytes=cache.full_hit_bytes if cache else 0,
                            cache_bw_gbs=cache.read_gbs if cache else 0.)
    return WholeChipFabric(bw, (primary, *extra_engines), handoff_spatial_us, handoff_timeslice_us,
                           staged, translation_enabled)


def attach_aux_engines(fabric: WholeChipFabric, cpu_bw_gbs: float = 0., cpu_units: int = 0,
                       accel_bw_gbs: float = 0., accel_units: int = 0,
                       accel_is_dma: bool = True) -> WholeChipFabric:
    """Provide both bandwidth and unit count for each measured auxiliary port."""
    engines = list(fabric.engines)
    if cpu_bw_gbs or cpu_units:
        engines.append(EngineProfile("cpu", EngineClass.OOO_CPU, cpu_units, cpu_bw_gbs, 2., .6))
    if accel_bw_gbs or accel_units:
        kind = EngineClass.DMA_ACCEL if accel_is_dma else EngineClass.SIMT_GPU
        engines.append(EngineProfile("accel", kind, accel_units, accel_bw_gbs, 0. if accel_is_dma else 1., 1.))
    return replace(fabric, engines=tuple(engines))


def _core_rates(engine: EngineProfile, jobs: Sequence[WorkloadDemand]) -> list[float]:
    cap = engine.unit_cap
    groups = [d.threads_or_tgs for d in jobs]
    total = sum(groups)
    if len(jobs) == 1:
        return [1.]
    if cap == 1:
        return [1. / len(jobs)] * len(jobs)
    if engine.has_core_partitioning:
        units = [d.reserved_units for d in jobs]
        free = cap - sum(units)
        waiting = sorted((i for i, n in enumerate(units) if not n), key=groups.__getitem__)
        if free < len(waiting):
            return [0.] * len(jobs)
        for k, i in enumerate(waiting):
            units[i] = min(groups[i], free // (len(waiting) - k))
            free -= units[i]
    elif total <= cap:
        return [1.] * len(jobs)
    else:
        slip_cap = min(engine.slip_units, cap / len(jobs))
        units = [max(min(g, slip_cap), cap * g / total) for g in groups]
    return [min(1., u / g) if g <= cap else min(1., ceil(g / cap) / ceil(g / u))
            for g, u in zip(groups, units)]


def _dram_stretch(engines: Sequence[EngineProfile], injected: list[float], bw: float) -> list[float]:
    """Under load, reserve latency-insensitive traffic before sharing the remainder."""
    sigma = [e.lat_sens_sigma for e in engines]
    if sum(injected) <= bw:
        weighted = [e.req_weight_theta * b / bw for e, b in zip(engines, injected)]
        total = sum(weighted)
        return [1. + .18 * s * b * (total - w) / (bw - .95 * b)
                for s, b, w in zip(sigma, injected, weighted)]

    fixed = sum(b for b, s in zip(injected, sigma) if not s)
    budget = bw / 1.045
    if fixed >= budget:
        return [1. if not b else inf if s else fixed / budget for b, s in zip(injected, sigma)]
    # At the upper bound even the least sensitive contender fits.
    lo = 0.
    hi = (sum(injected) - fixed) / (budget - fixed) / min(s for s in sigma if s)
    for _ in range(56):
        mid = (lo + hi) / 2
        if sum(b / (1. + s * mid) for b, s in zip(injected, sigma)) > budget:
            lo = mid
        else:
            hi = mid
    return [1. + s * hi if b else 1. for b, s in zip(injected, sigma)]


def max_bg_units_for_walker_headroom(capacity, primary, admitted, bg_per_unit, *, gamma=.9):
    """All four arguments are simultaneous service demands (walks/ns × ns)."""
    if min(capacity, primary, admitted) < 0 or bg_per_unit <= 0 or not 0 < gamma <= 1:
        raise ValueError("invalid walker headroom")
    return floor(max(0., gamma*capacity-primary-admitted)/bg_per_unit)


def _memory_costs(fabric, jobs, engines):
    """Price known participants by original job index, including solo guards."""
    hier = [e.translation for e in engines]
    demands = [j.memory_demand for j in jobs]
    known = [i for i, (h, d) in enumerate(zip(hier, demands)) if h is not None and d is not None]
    solo, joint, walkers, caches = {}, {}, {}, {}
    for i in known:
        e, h, d = engines[i], hier[i], demands[i]

        def group(attr):
            name = getattr(h, attr)
            return [j for j in known if i == j or (name is not None and name == getattr(hier[j], attr))]

        caches[i] = group("cache_domain")
        walkers[i] = group("walker_domain")
        params = dict(cache_bytes=e.cache_bytes or h.l2_bytes or 0, cache_gbs=e.cache_bw_gbs,
                      dram_read_gbs=fabric.chip_bw_gbs, dram_write_gbs=fabric.chip_bw_gbs)
        solo[i] = price_translation(h, (d,), **params)
        peers = [(hier[j], demands[j]) for j in caches[i] if j != i]
        walker_peers = [(hier[j], demands[j]) for j in walkers[i] if j not in caches[i]]
        pages = unique_pages([demands[j] for j in group("tlb_domain")])
        joint[i] = price_translation(h, (d,), cache_peers=peers, walker_peers=walker_peers,
                                     shared_tlb_pages=pages, **params)
    return solo, joint, walkers, caches


def _service(fabric: WholeChipFabric, jobs: Sequence[WorkloadDemand], *, admission=False):
    profiles = {e.engine_id: e for e in fabric.engines}
    engines = [profiles[d.engine_id] for d in jobs]
    cores = [0.] * len(jobs)
    dram = [1.] * len(jobs)
    memory, walker = dram.copy(), dram.copy()

    def result(reason="", rates=None):
        return (rates if rates is not None else [0.] * len(jobs), cores, dram, memory, walker, reason)

    if fabric.requires_explicit_staging and sum(d.staging_bytes for d in jobs) > fabric.engines[0].staging_cap_bytes:
        return result("staging capacity exceeded")
    for engine in set(engines):
        ids = [i for i, e in enumerate(engines) if e == engine]
        for i, rate in zip(ids, _core_rates(engine, [jobs[i] for i in ids])):
            cores[i] = rate
    if not all(cores):
        return result("infeasible unit reservations")
    injected = [r * d.dram_gbs for r, d in zip(cores, jobs)]
    if fabric.translation_enabled:
        solo, joint, walkers, caches = _memory_costs(fabric, jobs, engines)
        duration = [d.solo_ms*1e6 for d in jobs]
        for i, cost in joint.items():
            s = solo[i]
            limit = cost.safe_max_concurrency
            if limit is not None:
                level = sum(jobs[j].memory_demand.concurrency for j in walkers[i]
                            if jobs[j].memory_demand.axis == jobs[i].memory_demand.axis)
                if level > limit:
                    return result(f"walker cliff exceeds safe concurrency {limit}")
            injected[i] += cores[i]*max(0., cost.dram_bytes-s.dram_bytes)/duration[i]
            if s.unqueued_ns:
                memory[i] = max(1., cost.unqueued_ns/s.unqueued_ns)
    dram = _dram_stretch(engines, injected, fabric.chip_bw_gbs)
    for engine in set(engines):
        ids = [i for i, e in enumerate(engines) if e == engine]
        port = _dram_stretch([engines[i] for i in ids], [injected[i] for i in ids], engine.port_bw_gbs)
        for i, s in zip(ids, port):
            dram[i] = max(dram[i], s)
    rates = [c/max(s, m) for c, s, m in zip(cores, dram, memory)]
    if not fabric.translation_enabled:
        return result(rates=rates)

    offered = {i: c.walks*c.walk_service_ns/duration[i] for i, c in joint.items()}
    port = {i: c.cache_port_bytes/duration[i] for i, c in joint.items()}
    final = rates.copy()
    for i in joint:
        wg, cg = walkers[i], caches[i]
        capacity = min((joint[j].walker_capacity for j in wg if joint[j].walker_capacity),
                       default=None)
        bw = min((engines[j].cache_bw_gbs for j in cg if engines[j].cache_bw_gbs), default=None)
        if capacity and offered[i]:
            if admission and i == len(jobs)-1 and len(wg) > 1:
                units = jobs[i].memory_demand.concurrency
                allowed = max_bg_units_for_walker_headroom(
                    capacity, offered[0] if 0 in wg else 0.,
                    sum(offered[j] for j in wg if j not in (0, i)), offered[i]/units,
                    gamma=fabric.walker_headroom_gamma)
                if units > allowed:
                    return result(f"walker headroom permits {allowed} background units")
            walker[i] = max(1., sum(rates[j]*offered[j] for j in wg)/capacity)
        port_scale = 1.
        if bw and port[i] and max(solo[j].cache_port_bytes/duration[j] for j in cg) <= bw:
            port_scale = max(1., sum(rates[j]*port[j] for j in cg)/bw)
        memory[i] *= port_scale
        final[i] /= max(port_scale, walker[i])
    return result(rates=final)


def predict_n_engine_rates(fabric: WholeChipFabric, demands: Sequence[WorkloadDemand]) -> tuple[float, ...]:
    """Instantaneous service fractions in input order."""
    if not demands:
        return ()
    return tuple(_service(fabric, demands)[0])


def _chunks(d: WorkloadDemand, work: float) -> tuple[int, float]:
    if not d.chunk_ms:
        return 0, work
    count = floor(work / d.chunk_ms + 1e-12)
    return count, count * d.chunk_ms


def _solo_scale(fabric: WholeChipFabric, job: WorkloadDemand) -> float:
    """Wall time per nominal work unit under the chip and engine port limits."""
    rate, = predict_n_engine_rates(fabric, (job,))
    return 1. / rate if rate else inf


def predict_joint_rates(fabric: WholeChipFabric, a: WorkloadDemand, b: WorkloadDemand) -> JointServiceRate:
    return _joint_rates(fabric, a, b, _solo_scale(fabric, a), _solo_scale(fabric, b))


def _joint_rates(fabric, a, b, scale_a, scale_b, *, admission=False):
    (x, y), (cx, cy), (sa, sb), cache, walker, reason = _service(fabric, (a, b), admission=admission)
    hs, ht = fabric.handoff_spatial_us / 1000, fabric.handoff_timeslice_us / 1000
    solo_a, solo_b = a.solo_ms * scale_a, b.solo_ms * scale_b
    if reason:
        return JointServiceRate(0., 0., cx, cy, sa, sb, solo_a + solo_b + ht, 0., False, reason,
                                0, 0, *cache, *walker, reason.startswith("walker cliff"))
    overlap = min(a.solo_ms / x if x else inf, b.solo_ms / y if y else inf)
    tail_a = max(0., a.solo_ms - x * overlap) * scale_a
    tail_b = max(0., b.solo_ms - y * overlap) * scale_b
    union = hs + overlap + max(tail_a, tail_b)
    na, wa = _chunks(a, x * overlap)
    nb, wb = _chunks(b, y * overlap)
    if not min(x, y):
        reason = "no simultaneous progress"
    elif a.engine_id == b.engine_id and next(e for e in fabric.engines if e.engine_id == a.engine_id).unit_cap == 1:
        reason = "single execution unit"
    elif union >= solo_a + solo_b + ht:
        reason = "overlap does not repay handoff"
    elif (a.chunk_ms or b.chunk_ms) and (wa * scale_a + wb * scale_b - overlap <= hs - ht or not min(wa, wb)):
        reason = "insufficient complete chunks"
    elif any(d.is_primary_sla and hs + overlap + tail > d.solo_ms * d.max_stretch
             for d, tail in ((a, tail_a), (b, tail_b))):
        reason = "primary stretch limit exceeded"
    return JointServiceRate(x, y, cx, cy, sa, sb, union, overlap, not reason,
                            reason or "profitable overlap", na, nb, *cache, *walker)


def decide_whole_chip_schedule(fabric: WholeChipFabric, a: WorkloadDemand, b: WorkloadDemand, *,
                               mergeable: bool = False, merged_solo_ms: float | None = None) -> WholeChipDecision:
    scale_a, scale_b = _solo_scale(fabric, a), _solo_scale(fabric, b)
    rates = _joint_rates(fabric, a, b, scale_a, scale_b, admission=True)
    solo_a, solo_b = a.solo_ms * scale_a, b.solo_ms * scale_b
    serial = solo_a + solo_b + fabric.handoff_timeslice_us / 1000
    if rates.cliff_guarded and not isfinite(serial):
        return WholeChipDecision("reject", rates, (), rates.reason, inf, serial, 1.)
    if fabric.translation_enabled and merged_solo_ms is None and (
            a.memory_demand != b.memory_demand or rates.cliff_guarded):
        mergeable = False
    if mergeable and (a.shares_cold_weights or b.shares_cold_weights):
        merged = max(solo_a, solo_b) if merged_solo_ms is None else merged_solo_ms
        if merged_solo_ms is not None and not 0 < merged < inf:
            raise ValueError("invalid merged cost")
        best_alt = min(serial, rates.union_ms) if rates.spatial_wins else serial
        if merged < inf and merged <= best_alt and all(merged <= d.solo_ms * d.max_stretch for d in (a, b) if d.is_primary_sla):
            return WholeChipDecision("merge", rates, (), "reuse cold weights", merged, serial, serial / merged)
    if rates.spatial_wins:
        return WholeChipDecision("spatial", rates, (b.engine_id,), rates.reason, rates.union_ms,
                                 serial, serial / rates.union_ms)
    return WholeChipDecision("time_slice", rates, (), rates.reason, serial, serial, 1.)


def _completion_with_overlap(
    fabric: WholeChipFabric, jobs: Sequence[WorkloadDemand],
) -> tuple[float, float, list[float], list[float], list[float]]:
    """Re-solve at each completion, tracking solo work and shared time with the primary."""
    remaining = [d.solo_ms for d in jobs]
    active = list(range(len(jobs)))
    elapsed = fabric.handoff_spatial_us / 1000
    primary = inf
    primary_overlap_work = [0.] * len(jobs)
    primary_work_with_bg = [0.] * len(jobs)
    primary_dt_with_bg = [0.] * len(jobs)
    while active:
        rates = predict_n_engine_rates(fabric, [jobs[i] for i in active])
        finish = [remaining[i] / r if r else inf for i, r in zip(active, rates)]
        dt = min(finish)
        if dt == inf:
            return inf, inf, primary_overlap_work, primary_work_with_bg, primary_dt_with_bg
        elapsed += dt
        if remaining[0] > 0 and len(active) > 1:
            # Active indices stay sorted, so the live primary always has the first rate.
            for i, rate in zip(active, rates):
                primary_overlap_work[i] += rate * dt
                if i:
                    primary_work_with_bg[i] += rates[0] * dt
                    primary_dt_with_bg[i] += dt
        for i, rate, end in zip(active, rates, finish):
            remaining[i] = 0. if end == dt else remaining[i] - rate * dt
        if not remaining[0] and primary == inf:
            primary = elapsed
        active = [i for i in active if remaining[i] > 0]
    return primary, elapsed, primary_overlap_work, primary_work_with_bg, primary_dt_with_bg


def _completion(fabric: WholeChipFabric, jobs: Sequence[WorkloadDemand]) -> tuple[float, float]:
    """Return primary finish and makespan."""
    return _completion_with_overlap(fabric, jobs)[:2]


def admit_bg_engines(fabric: WholeChipFabric, primary: WorkloadDemand, bg_candidates: Iterable[WorkloadDemand],
                     *, max_primary_stretch: float = 1.08) -> WholeChipDecision:
    """Greedy input-order admission. Price only admitted work in the serial baseline."""
    jobs = [primary]
    limit = min(max_primary_stretch, primary.max_stretch) if primary.is_primary_sla else max_primary_stretch
    scales = [_solo_scale(fabric, primary)]
    union = serial = primary.solo_ms * scales[0]
    hs, ht = fabric.handoff_spatial_us / 1000, fabric.handoff_timeslice_us / 1000
    exclusive = {e.engine_id for e in fabric.engines if e.unit_cap == 1}
    rejection = "no safe overlap"
    for bg in bg_candidates:
        if bg.engine_id in exclusive and any(d.engine_id == bg.engine_id for d in jobs):
            continue
        trial = [*jobs, bg]
        trial_rates, *_, reason = _service(fabric, trial, admission=True)
        if not all(trial_rates):
            if reason.startswith("walker"):
                rejection = reason
            continue
        finish, cost, work, primary_work, overlap = _completion_with_overlap(fabric, trial)
        scale = _solo_scale(fabric, bg)
        solo = bg.solo_ms * scale
        sequential = serial + solo + ht
        if finish > primary.solo_ms * limit or cost >= union + solo + ht:
            continue
        if len(jobs) == 1 and not _joint_rates(fabric, primary, bg, scales[0], scale).spatial_wins:
            continue
        # Contention can erase earlier handoff savings even if one full
        # chunk still fits. Reprice each pair over its actual shared time.
        trial_scales = [*scales, scale]
        for i, d in enumerate(trial[1:], 1):
            if not (primary.chunk_ms or d.chunk_ms):
                continue
            _, wa = _chunks(primary, primary_work[i])
            _, wb = _chunks(d, work[i])
            if min(wa, wb) <= 0 or wa * scales[0] + wb * trial_scales[i] - overlap[i] <= hs - ht:
                break
        else:
            jobs, union, serial, scales = trial, cost, sequential, trial_scales
    if len(jobs) == 1:
        return WholeChipDecision("reject", None, (), rejection, union, serial, 1.)
    return WholeChipDecision("spatial", predict_n_engine_rates(fabric, jobs), tuple(d.engine_id for d in jobs[1:]),
                             "within primary stretch limit", union, serial, serial / union)


def evaluate_joint_f_mape(fabric: WholeChipFabric, observations: Iterable[tuple]) -> dict:
    """Score foreground completion stretch for (a, b, observed) or ((a, b, ...), observed)."""
    rows = []
    for observation in observations:
        jobs, obs = observation if len(observation) == 2 else (observation[:-1], observation[-1])
        if not 0 < obs < inf or len(jobs) < 2:
            raise ValueError("expected concurrent workloads and positive observed stretch")
        pred = _completion(fabric, jobs)[0] / jobs[0].solo_ms
        error = abs(pred - obs)
        rows.append(dict(name=jobs[0].name, pred_stretch=pred, obs_stretch=obs,
                         abs_error=error, ape_pct=100 * error / obs))
    errors = [row["ape_pct"] for row in rows]
    mape = sum(errors) / len(errors) if errors else 0.
    return dict(rows=rows, mape=mape / 100, mape_pct=mape, max_ape_pct=max(errors, default=0.),
                max_abs_error=max((row["abs_error"] for row in rows), default=0.))
