"""Shape-only scheduler inputs, live resource accounting and step records."""

from dataclasses import dataclass, field
from itertools import accumulate
from math import floor, inf, isfinite
from typing import Literal, get_args

from ..contracts import require
from ..hw_knowledge import HardwareKnowledge
from ..lower.stagger import StaggerMode


SLATier = Literal["interactive", "standard", "batch"]
EngineKind = Literal["gpu", "cpu_matrix", "neural_engine", "tpu", "other"]

BATCH_SIZES = (1, 2, 4, 8, 16)
VERIFY_WIDTHS = (1, 4, 8)  # Physical replay ABI. Logical widths can be masked.
CTX_BUCKETS = (1024, 4096, 16384, 32768)
PREFILL_CHUNKS = (0, 8, 16, 32, 64)


def _name(value):
    return type(value) is str and value.isprintable() and bool(value.strip())


def _uint(value):
    return type(value) is int and value >= 0


def _amount(value):
    return type(value) in (float, int) and 0 <= value < inf


def _positive(value):
    return type(value) in (float, int) and 0 < value < inf


@dataclass(frozen=True, slots=True)
class StaticBucketKey:
    model_id: str
    batch_size: int
    verify_m: int
    ctx_bucket: int
    prefill_chunk: int = 0
    stagger_mode: StaggerMode = StaggerMode.LOCKSTEP

    def __post_init__(self):
        require(_name(self.model_id) and isinstance(self.stagger_mode, StaggerMode),
                "invalid model or stagger mode")
        for value, choices in ((self.batch_size, BATCH_SIZES), (self.verify_m, range(1, 9)),
                               (self.ctx_bucket, CTX_BUCKETS), (self.prefill_chunk, PREFILL_CHUNKS)):
            require(type(value) is int and value in choices, "invalid static bucket shape")

    @property
    def replay_bucket_m(self) -> int:
        return 1 if self.verify_m == 1 else 4 if self.verify_m <= 4 else 8


@dataclass(frozen=True, slots=True)
class SLAConfig:
    tier: SLATier = "standard"
    target_tok_s: float = 0.
    p99_itl_cap_ms: float = 200.
    max_stall_ms: float = 400.
    wfq_weight: float = 1.
    ttft_cap_ms: float = 200.
    max_credit_tokens: float = 8.

    def __post_init__(self):
        require(self.tier in ("interactive", "standard", "batch"), "invalid service tier")
        require(_amount(self.target_tok_s) and _amount(self.max_credit_tokens)
                and all(map(_positive, (self.p99_itl_cap_ms, self.max_stall_ms,
                                        self.wfq_weight, self.ttft_cap_ms))), "invalid SLA bounds")

    @property
    def pace_ms(self) -> float:
        return 1000. / self.target_tok_s if self.target_tok_s else inf


@dataclass(frozen=True, slots=True)
class SpecCurve:
    """Conditional acceptance by draft depth, falling back to alpha beyond the table."""

    alpha: float = 0.
    accept_rates: tuple[float, ...] = ()
    draft_ms_per_token: float = 0.
    max_m: int = 8
    _expected_by_m: tuple[float, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        require(type(self.max_m) is int and 1 <= self.max_m <= 16
                and _amount(self.draft_ms_per_token), "invalid verifier width or draft time")
        require(type(self.accept_rates) is tuple
                and all(_amount(x) and x <= 1 for x in (self.alpha, *self.accept_rates)),
                "expected conditional probabilities in [0, 1]")
        survival = 1.
        expected = [0., 1.]  # m counts the guaranteed root.
        for depth in range(15):
            survival *= self.accept_rates[depth] if depth < len(self.accept_rates) else self.alpha
            expected.append(expected[-1] + survival)
        object.__setattr__(self, "_expected_by_m", tuple(expected))

    def expected_accept(self, m: int) -> float:
        if type(m) is not int or not 1 <= m <= 16:
            raise ValueError("verify width must be in [1, 16]")
        return self._expected_by_m[m]


@dataclass(slots=True)
class Job:
    job_id: str
    model_id: str
    sla: SLAConfig
    spec_curve: SpecCurve
    arrival_ms: float
    prompt_tokens: int
    prefill_rem: int
    ctx_len: int
    gen_target: int
    shared_prefix_len: int = 0
    generated: int = 0
    first_token_ms: float | None = None
    done_ms: float | None = None
    last_step_ms: float = 0.
    client_drain_ms: float = 0.
    virtual_start: float = 0.
    virtual_finish: float = 0.
    deficit_ms: float = 0.
    steps_run: int = 0
    active: bool = True

    def __post_init__(self):
        require(_name(self.job_id) and _name(self.model_id) and isinstance(self.sla, SLAConfig)
                and isinstance(self.spec_curve, SpecCurve) and type(self.active) is bool,
                "invalid job identity, SLA, speculation curve or state")
        require(all(map(_uint, (self.prompt_tokens, self.prefill_rem, self.ctx_len, self.gen_target,
                                self.shared_prefix_len, self.generated, self.steps_run)))
                and self.prefill_rem <= self.prompt_tokens and self.generated <= self.gen_target
                and self.shared_prefix_len <= max(self.prompt_tokens, self.ctx_len),
                "invalid job token or step counts")
        require(all(map(_amount, (self.arrival_ms, self.last_step_ms, self.client_drain_ms,
                                  self.virtual_start, self.virtual_finish)))
                and all(t is None or _amount(t) and t >= self.arrival_ms
                        for t in (self.first_token_ms, self.done_ms))
                and type(self.deficit_ms) in (float, int) and isfinite(self.deficit_ms),
                "invalid job clocks")

    def update_spec_curve(self, new_curve: SpecCurve) -> None:
        require(isinstance(new_curve, SpecCurve), "expected SpecCurve")
        self.spec_curve = new_curve

    @property
    def next_ready_ms(self) -> float:
        """Earliest time a paced client has room for the next decode token.

        client_drain_ms is the last scheduled delivery. A zero-slot client
        accepts a token only when it can be delivered immediately.
        """
        if (self.sla.tier != "interactive" or not self.sla.target_tok_s
                or self.first_token_ms is None or self.prefill_rem):
            return self.arrival_ms
        slots = int(self.sla.max_credit_tokens)
        return max(self.arrival_ms, self.client_drain_ms + (1 - slots) * self.sla.pace_ms)

    def available_tokens(self, now_ms: float) -> int:
        """Guaranteed output capacity at selection, including immediate delivery."""
        if self.sla.tier != "interactive" or not self.sla.target_tok_s or self.prefill_rem:
            return 8
        slots = int(self.sla.max_credit_tokens)
        if self.first_token_ms is None or now_ms >= self.client_drain_ms + self.sla.pace_ms:
            return min(8, slots + 1)
        if now_ms < self.next_ready_ms:
            return 0
        return min(8, max(1, slots + floor((now_ms - self.client_drain_ms) / self.sla.pace_ms)))


@dataclass(slots=True)
class EngineBudget:
    """Live usage, or a pending request if is_background is true."""

    engine_id: str
    kind: EngineKind
    peak_gbs: float
    retention: float = .85
    active_gbs: float = 0.
    active_slc_bytes: int = 0
    is_background: bool = False
    handoff_event_us: float = 0.
    min_dispatch_floor_us: float = 0.

    def __post_init__(self):
        require(_name(self.engine_id)
                and self.kind in get_args(EngineKind),
                "invalid engine identity or kind")
        require(_positive(self.peak_gbs) and _positive(self.retention) and self.retention <= 1
                and _amount(self.active_gbs) and self.active_gbs <= self.peak_gbs
                and _uint(self.active_slc_bytes) and type(self.is_background) is bool
                and _amount(self.handoff_event_us) and _amount(self.min_dispatch_floor_us),
                "invalid engine budget")


@dataclass(frozen=True, slots=True)
class CostPoint:
    bucket: StaticBucketKey
    gpu_ms: float
    wall_ms: float
    dram_bytes: float
    realized_gbs: float
    dram_bw_util: float
    compute_util: float
    slc_pressure: float
    fits_ram: bool
    best_stagger_mode: StaggerMode
    stagger_wall_ms: float
    stagger_gpu_ms: float

    def __post_init__(self):
        require(isinstance(self.bucket, StaticBucketKey) and type(self.fits_ram) is bool
                and isinstance(self.best_stagger_mode, StaggerMode), "invalid cost point")
        require(all(map(_amount, (self.gpu_ms, self.wall_ms, self.dram_bytes, self.realized_gbs,
                                  self.dram_bw_util, self.compute_util, self.slc_pressure,
                                  self.stagger_wall_ms, self.stagger_gpu_ms))), "invalid costs")


@dataclass(frozen=True, slots=True)
class StepDecision:
    model_id: str
    cohort_key: tuple[str, int]
    bucket: StaticBucketKey
    decode_job_ids: tuple[str, ...]
    stream_verify_m: tuple[int, ...]
    prefill_alloc: tuple[tuple[str, int], ...]
    predicted_step_ms: float
    predicted_gpu_ms: float
    predicted_dram_gbs: float
    predicted_bw_util: float
    stagger_mode: StaggerMode
    tier_reason: str
    model_switch_ms: float
    bg_engines_admitted: tuple[str, ...]
    decision_us: float
    dispatch_id: int
    fg_slc_bytes: int = 0
    ram_downshifted: bool = False

    def __post_init__(self):
        b = self.bucket
        ids = self.decode_job_ids
        if (not _uint(self.dispatch_id) or not self.dispatch_id
                or not _uint(self.fg_slc_bytes) or type(self.ram_downshifted) is not bool
                or not isinstance(b, StaticBucketKey) or b.model_id != self.model_id
                or type(self.cohort_key) is not tuple or len(self.cohort_key) != 2
                or self.cohort_key[0] != self.model_id or not _uint(self.cohort_key[1])
                or self.stagger_mode is not b.stagger_mode or not _name(self.tier_reason)):
            raise ValueError("inconsistent decision identity or bucket")
        if (type(ids) is not tuple or type(self.stream_verify_m) is not tuple
                or len(ids) != len(self.stream_verify_m) or len(ids) > b.batch_size
                or len(set(ids)) != len(ids) or not all(map(_name, ids))):
            raise ValueError("invalid decode jobs")
        for m in self.stream_verify_m:
            if type(m) is not int or not 1 <= m <= b.verify_m:
                raise ValueError("invalid stream width")
        if type(self.prefill_alloc) is not tuple or not (ids or self.prefill_alloc):
            raise ValueError("invalid or empty work allocation")
        total = 0
        for pair in self.prefill_alloc:
            if (type(pair) is not tuple or len(pair) != 2 or not _name(pair[0])
                    or pair[0] in ids or type(pair[1]) is not int or pair[1] <= 0):
                raise ValueError("invalid prefill allocation")
            total += pair[1]
        if (len(self.prefill_alloc) > 1
                and len({jid for jid, _ in self.prefill_alloc}) != len(self.prefill_alloc)):
            raise ValueError("duplicate prefill allocation")
        if len(ids) + len(self.prefill_alloc) > b.batch_size:
            raise ValueError("combined decode and prompt streams exceed bucket batch size")
        if total > b.prefill_chunk or bool(total) != bool(b.prefill_chunk):
            raise ValueError("useful prefill must fit the static bucket")
        if (type(self.bg_engines_admitted) is not tuple
                or not all(map(_name, self.bg_engines_admitted))
                or not all(map(_amount, (self.predicted_step_ms, self.predicted_gpu_ms,
                                         self.predicted_dram_gbs, self.predicted_bw_util,
                                         self.model_switch_ms, self.decision_us)))):
            raise ValueError("invalid step estimates or background engines")


@dataclass(frozen=True, slots=True)
class StepReceipt:
    actual_ms: float
    accepted_tokens: dict[str, int]
    prefilled_tokens: dict[str, int]
    observed_bw_gbs: float | None = None
    dispatch_id: int = field(kw_only=True)

    def __post_init__(self):
        require(_uint(self.dispatch_id) and self.dispatch_id > 0,
                "invalid dispatch generation")
        require(_amount(self.actual_ms) and (self.observed_bw_gbs is None
                                             or _amount(self.observed_bw_gbs)), "invalid observations")
        for counts in self.accepted_tokens, self.prefilled_tokens:
            require(type(counts) is dict and all(_name(k) and _uint(v) for k, v in counts.items()),
                    "invalid token counts")


@dataclass(slots=True)
class SharedMemoryBus:
    """One bandwidth pool with optional shared outer-cache occupancy.

    Each running non-GPU engine contributes its active usage. Engines marked
    is_background are queued and enter only through the proposed extra load.
    GPU demand is supplied by the candidate step. The concurrency fraction
    derates aggregate bandwidth only while multiple engines access the bus.
    """

    unified_memory: bool
    cap_gbs: float
    gpu_peak_gbs: float
    bw_concurrency_cap: float = .90
    marginal_conc_kappa: float = .5711
    outer_cache_bytes: int = 0
    shared_outer_cache: bool = False
    engines: tuple[EngineBudget, ...] = ()

    def __post_init__(self):
        require(type(self.unified_memory) is bool and type(self.shared_outer_cache) is bool
                and _uint(self.outer_cache_bytes) and _positive(self.cap_gbs)
                and _positive(self.gpu_peak_gbs) and _positive(self.bw_concurrency_cap)
                and self.bw_concurrency_cap <= 1 and _amount(self.marginal_conc_kappa)
                and self.marginal_conc_kappa <= 1, "invalid memory bus parameters")
        require(type(self.engines) is tuple and all(isinstance(e, EngineBudget) for e in self.engines)
                and len({e.engine_id for e in self.engines}) == len(self.engines),
                "expected distinct engines")

    @classmethod
    def from_hardware(cls, hw: HardwareKnowledge, *, engines: tuple[EngineBudget, ...] = (),
                      cap_gbs: float | None = None, marginal_conc_kappa: float = .5711
                      ) -> "SharedMemoryBus":
        memory = hw.memory
        peak = memory.main_level().read_gbs
        cache = memory.outer_cache()
        unified = memory.unified_host_memory
        return cls(unified, peak if cap_gbs is None else cap_gbs, peak,
                   hw.sync.bw_concurrency_cap, marginal_conc_kappa,
                   cache.full_hit_bytes if cache else 0,
                   unified and cache is not None and cache.scope == "chip_shared", engines)

    @property
    def effective_cap_gbs(self) -> float:
        return self.cap_gbs * self.bw_concurrency_cap

    def water_fill_rates(self, demands_gbs: tuple[float, ...],
                         retentions: tuple[float, ...] | None = None
                         ) -> tuple[float, tuple[float, ...]]:
        """Return aggregate efficiency and demand-capped weighted rates.

        Solve rate[i] = min(d[i], level * d[i] * retention[i]). Highest
        retentions saturate first. Redistribute their excess to the rest.
        """
        require(type(demands_gbs) is tuple and all(map(_amount, demands_gbs)), "invalid demands")
        if retentions is not None:
            require(type(retentions) is tuple and len(retentions) == len(demands_gbs)
                    and all(_positive(x) and x <= 1 for x in retentions), "invalid retentions")
        if not self.unified_memory or not any(demands_gbs):
            return 1., demands_gbs
        total = sum(demands_gbs)
        dominant = max(demands_gbs)
        cap = self.effective_cap_gbs if total > dominant else self.cap_gbs
        combined = min(cap, dominant + self.marginal_conc_kappa * (total - dominant))
        if combined >= total:
            return 1., demands_gbs
        efficiency = combined / total
        if retentions is None:
            return efficiency, tuple(d * efficiency for d in demands_gbs)

        # Start with all positive demands sharing one level. Remove each
        # engine that reaches its cap and solve for the remaining pool.
        indices = sorted((i for i, d in enumerate(demands_gbs) if d), key=retentions.__getitem__)
        weights = tuple(accumulate(demands_gbs[i] * retentions[i] for i in indices))
        remaining = combined
        for i, weight in zip(reversed(indices), reversed(weights)):
            level = remaining / weight
            if level * retentions[i] <= 1:
                break
            remaining -= demands_gbs[i]
        return efficiency, tuple(d * min(1., level * r) for d, r in zip(demands_gbs, retentions))

    def gpu_effective_bw_gbs(self, gpu_demand_gbs: float, extra_bg_gbs: float = 0.) -> float:
        """GPU share with unit retention and one proposed background load."""
        _, stretch = self.can_admit_background(gpu_demand_gbs, extra_bg_gbs)
        return min(self.gpu_peak_gbs, gpu_demand_gbs) / stretch

    def effective_outer_cache_bytes(self, extra_bg_slc_bytes: int = 0) -> int:
        require(_uint(extra_bg_slc_bytes), "invalid cache demand")
        if not self.unified_memory or not self.shared_outer_cache:
            return self.outer_cache_bytes
        occupied = sum(e.active_slc_bytes for e in self.engines
                       if e.kind != "gpu" and not e.is_background)
        return max(0, self.outer_cache_bytes - occupied - extra_bg_slc_bytes)

    def _load(self, gpu, fg_slc_bytes, admitted=()):
        """Accumulate loads once. Queued engines reserve peak if usage is unspecified."""
        total = weighted = dominant = gpu
        occupied = fg_slc_bytes
        for engine in self.engines:
            if not engine.is_background and engine.kind != "gpu":
                demand = engine.active_gbs
                total += demand
                weighted += demand * engine.retention
                dominant = max(dominant, demand)
                occupied += engine.active_slc_bytes
        for engine in admitted:
            demand = engine.active_gbs or engine.peak_gbs
            total += demand
            weighted += demand * engine.retention
            dominant = max(dominant, demand)
            occupied += engine.active_slc_bytes
        return total, weighted, dominant, occupied

    def can_admit_background(self, gpu_demand_gbs: float, bg_demand_gbs: float,
                             bg_slc_bytes: int = 0, *, fg_slc_bytes: int = 0,
                             max_gpu_stretch: float = 1.05,
                             admitted: tuple[EngineBudget, ...] = (), retention: float = .85
                             ) -> tuple[bool, float]:
        """Price one request alongside live usage and previously admitted requests."""
        require(_amount(gpu_demand_gbs) and _amount(bg_demand_gbs)
                and _positive(retention) and retention <= 1, "invalid bandwidth demand or retention")
        require(_uint(fg_slc_bytes) and _uint(bg_slc_bytes)
                and _positive(max_gpu_stretch) and max_gpu_stretch >= 1,
                "invalid cache or stretch budget")
        if not self.unified_memory:
            return True, 1.
        gpu = min(self.gpu_peak_gbs, gpu_demand_gbs)
        total, weighted, dominant, occupied = self._load(gpu, fg_slc_bytes, admitted)
        total += bg_demand_gbs
        weighted += retention * bg_demand_gbs
        dominant = max(dominant, bg_demand_gbs)
        # GPU retention is maximal so its share is known at the first water level.
        cap = self.effective_cap_gbs if total > dominant else self.cap_gbs
        combined = min(cap, dominant + self.marginal_conc_kappa * (total - dominant))
        stretch = max(1., weighted / combined) if gpu else 1.
        fits = not self.shared_outer_cache or occupied + bg_slc_bytes <= self.outer_cache_bytes
        return fits and stretch <= max_gpu_stretch, stretch

    def live_gpu_stretch(self, gpu_demand_gbs: float) -> float:
        """GPU bandwidth stretch from always-on live non-GPU engines alone."""
        if not self.unified_memory or not gpu_demand_gbs:
            return 1.
        gpu = min(self.gpu_peak_gbs, gpu_demand_gbs)
        total, weighted, dominant, _ = self._load(gpu, 0)
        cap = self.effective_cap_gbs if total > dominant else self.cap_gbs
        combined = min(cap, dominant + self.marginal_conc_kappa * (total - dominant))
        return max(1., weighted / combined)

    def admitted_engines(self, gpu_demand_gbs: float, fg_slc_bytes: int = 0, *,
                         gpu_ms: float = 0., max_extra_ms: float = inf) -> tuple[str, ...]:
        """Try queued requests in order, enforcing bandwidth, cache and deadline headroom."""
        require(_amount(gpu_demand_gbs) and _uint(fg_slc_bytes)
                and _amount(gpu_ms) and (max_extra_ms == inf or _amount(max_extra_ms)),
                "invalid foreground demand or headroom")
        if not self.engines:
            return ()
        gpu = min(self.gpu_peak_gbs, gpu_demand_gbs)
        if not self.unified_memory:
            admitted = []
            handoffs_us = floor_us = 0.
            for engine in self.engines:
                if not engine.is_background:
                    continue
                new_handoffs = handoffs_us + engine.handoff_event_us
                new_floor = max(floor_us, engine.min_dispatch_floor_us)
                extra = new_handoffs * .001 + max(0., new_floor * .001 - gpu_ms)
                if extra > max_extra_ms + 1e-12:
                    continue
                admitted.append(engine.engine_id)
                handoffs_us, floor_us = new_handoffs, new_floor
            return tuple(admitted)
        total, weighted, dominant, occupied = self._load(gpu, fg_slc_bytes)
        cap = self.effective_cap_gbs
        kappa = self.marginal_conc_kappa
        admitted = []
        handoffs_us = floor_us = 0.
        for engine in self.engines:
            if not engine.is_background:
                continue
            footprint = occupied + engine.active_slc_bytes
            if self.shared_outer_cache and footprint > self.outer_cache_bytes:
                continue
            demand = engine.active_gbs or engine.peak_gbs
            new_total = total + demand
            new_weight = weighted + demand * engine.retention
            peak = dominant if dominant >= demand else demand
            new_stretch = 1.
            if gpu:
                combined = min(cap, peak + kappa * (new_total - peak))
                new_stretch = max(1., new_weight / combined)
                if new_weight > 1.05 * combined:
                    continue
            new_handoffs = handoffs_us + engine.handoff_event_us
            new_floor = max(floor_us, engine.min_dispatch_floor_us)
            if max_extra_ms < inf:
                extra = (gpu_ms * (new_stretch - 1.) + new_handoffs * .001
                         + max(0., new_floor * .001 - gpu_ms * new_stretch))
                if extra > max_extra_ms + 1e-12:
                    continue
            admitted.append(engine.engine_id)
            total, weighted, dominant, occupied = new_total, new_weight, peak, footprint
            handoffs_us, floor_us = new_handoffs, new_floor
        return tuple(admitted)

    def headroom_gbs(self, gpu_demand_gbs: float) -> float:
        """Largest contiguous safe range of extra load, capped at physical capacity.

        A large extra load can become dominant, *increasing* combined bandwidth
        faster than weighted demand. Check the turning point before bisecting.
        """
        require(_amount(gpu_demand_gbs), "invalid GPU demand")
        if not self.unified_memory:
            return inf
        if not self.can_admit_background(gpu_demand_gbs, 0.)[0]:
            return 0.
        live = [e.active_gbs for e in self.engines if e.kind != "gpu" and not e.is_background]
        dominant = max([min(gpu_demand_gbs, self.gpu_peak_gbs), *live])
        low = 0.
        for high in (min(dominant, self.effective_cap_gbs), self.effective_cap_gbs):
            if self.can_admit_background(gpu_demand_gbs, high)[0]:
                low = high
                continue
            for _ in range(48):
                mid = (low + high) / 2
                if self.can_admit_background(gpu_demand_gbs, mid)[0]:
                    low = mid
                else:
                    high = mid
            break
        return low
