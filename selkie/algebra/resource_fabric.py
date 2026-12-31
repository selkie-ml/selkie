"""Resource, coherence and bandwidth contracts in bytes, GB/s and microseconds."""

from dataclasses import dataclass, replace
from enum import IntEnum
from fractions import Fraction
from heapq import heappop, heappush, heappushpop
from itertools import accumulate
from math import fsum, inf, isfinite, nextafter
from sys import float_info
from typing import Literal, get_args

from selkie.contracts import require
from selkie.hw_knowledge import HardwareKnowledge, PlatformKnowledge, harmonic_cache_hit_rate

__all__ = (
    "Scope", "MemoryTier", "EngineNode", "SharedBus", "HandoffLink",
    "ResourceFabricGraph", "from_hardware", "ProtocolCost", "ArbitrationProfile",
    "FabricCalibration", "m5u_wave47_calibration", "ane_fp16_memory_expansion",
    "iosurface_us",
)


class Scope(IntEnum):
    """Ordered visibility, isolation and progress domains."""

    NONE = 0
    THREAD = 1
    TG = 2
    ENCODER = 3
    CB = 4
    QUEUE = 5
    ENGINE = 6
    DEVICE = 7


def _number(x):
    return type(x) in (int, float) and isfinite(x)


def _amount(x):
    return _number(x) and x >= 0


def _positive(x):
    return _number(x) and x > 0


def _uint(x):
    return type(x) is int and x >= 0


def _name(x):
    return type(x) is str and bool(x.strip())


_MemoryKind = Literal["main", "hw_cache", "scratchpad", "host"]
_MemoryScope = Literal["core_private", "group_shared", "chip_shared", "device_main", "host"]
_EngineKind = Literal["gpu", "pool", "chain", "other"]


@dataclass(frozen=True, slots=True)
class MemoryTier:
    """One view of a physical pool with distinct full-hit and partial-hit limits."""

    tier_id: str
    pool_id: int
    kind: _MemoryKind
    scope: _MemoryScope
    full_hit_bytes: int
    partial_hit_tail_bytes: int
    read_gbs: float
    write_gbs: float
    rw_gbs: float
    tail_gbs: float | None = None
    alloc_cap_bytes: int = 0
    cache_line_bytes: int = 128
    tlb_page_bytes: int = 16384
    supports_streaming_bypass: bool = False
    persisting_cap_bytes: int = 0
    l1_write_visibility_scope: Scope = Scope.TG
    l1_read_invalidate_scope: Scope = Scope.TG
    bank_conflict_slowdown: float = 1.0
    async_copy: bool = False
    dma_overlap_eff: float = 0.0
    latency_us: float = 0.0

    def __post_init__(self):
        require(_name(self.tier_id) and _uint(self.pool_id) and self.kind in get_args(_MemoryKind)
                and self.scope in get_args(_MemoryScope), "invalid memory tier")
        require(all(_uint(n) and n > 0 for n in (self.full_hit_bytes, self.partial_hit_tail_bytes,
                                                  self.cache_line_bytes, self.tlb_page_bytes))
                and self.full_hit_bytes <= self.partial_hit_tail_bytes, "invalid memory sizes")
        require(all(_uint(n) and n <= self.full_hit_bytes
                    for n in (self.alloc_cap_bytes, self.persisting_cap_bytes)),
                "invalid allocation or persisting capacity")
        require(all(map(_positive, (self.read_gbs, self.write_gbs, self.rw_gbs)))
                and (self.tail_gbs is None or _positive(self.tail_gbs)), "invalid tier bandwidth")
        require(type(self.l1_write_visibility_scope) is Scope and type(self.l1_read_invalidate_scope) is Scope
                and isinstance(self.supports_streaming_bypass, bool) and isinstance(self.async_copy, bool),
                "invalid memory capabilities")
        require(_number(self.bank_conflict_slowdown) and self.bank_conflict_slowdown >= 1
                and _amount(self.dma_overlap_eff) and self.dma_overlap_eff <= 1
                and _amount(self.latency_us), "invalid memory cost")

    def hit_rate(self, working_bytes: float) -> float:
        """Return the measured hierarchy's harmonic mixing weight."""
        return harmonic_cache_hit_rate(working_bytes, self.full_hit_bytes, self.partial_hit_tail_bytes)


@dataclass(frozen=True, slots=True)
class EngineNode:
    """The isolation scope bounds the reach of a barrier. DEVICE is conservative."""

    engine_id: str
    kind: _EngineKind
    instances: int
    cores_each: int
    explicit_staging: bool
    barrier_isolation_scope: Scope
    forward_progress_scope: Scope
    cross_cb_handoff_us: float = 0.0
    cross_queue_event_us: float = 0.0
    issue_us: float = 0.0
    serial_drain_us: float = 0.0
    has_pdl: bool = False
    pdl_saved_us: float = 0.0
    has_atomic_ltw: bool = False
    ltw_max_coherent_bytes: int = 0
    supports_indirect_cb: bool = False
    peak_read_gbs: float = 0.0
    retention: float = 1.0
    max_homogeneous_cores: int | None = None

    def __post_init__(self):
        require(_name(self.engine_id) and self.kind in get_args(_EngineKind)
                and _uint(self.instances) and self.instances > 0 and _uint(self.cores_each)
                and (self.cores_each > 0 or self.kind == "pool"),
                "invalid engine")
        require(self.max_homogeneous_cores is None or
                (_uint(self.max_homogeneous_cores) and self.max_homogeneous_cores > 0),
                "invalid homogeneous core cap")
        require(type(self.barrier_isolation_scope) is Scope and type(self.forward_progress_scope) is Scope
                and self.forward_progress_scope in (Scope.NONE, Scope.TG, Scope.DEVICE),
                "invalid engine scope")
        require(all(isinstance(flag, bool) for flag in (self.explicit_staging, self.has_pdl,
                                                    self.has_atomic_ltw, self.supports_indirect_cb))
                and _uint(self.ltw_max_coherent_bytes), "invalid engine capabilities")
        # Drain is measured relative to issue and can be negative.
        require(_number(self.serial_drain_us) and all(map(_amount, (
            self.cross_cb_handoff_us, self.cross_queue_event_us, self.issue_us,
            self.pdl_saved_us, self.peak_read_gbs))), "invalid engine cost")
        require(_positive(self.retention) and self.retention <= 1, "invalid retention")


def _polymatroid_water_fill(
    demands: list[float], rates: list[float], cap: float, kappa: float, *,
    contended: list[float] | None = None, uncontended: list[float] | None = None,
) -> list[float]:
    """Exact weighted water-filling over the submodular polymatroid base polytope.

    For f(S) = min(cap, (1 - kappa) * max_{i in S} c_i + kappa * sum_{i in S} c_i
    + sum_{i in S} u_i) with c_i + u_i = d_i, every active coordinate rises at
    velocity v_i = d_i * r_i until either the global cap or a subset cap becomes
    tight; coordinates in tight sets freeze.
    """
    m = len(demands)
    raw_c = demands if contended is None else contended
    raw_u = [0.0] * m if uncontended is None else uncontended
    order = sorted(range(m), key=raw_c.__getitem__)
    cs = [raw_c[i] for i in order]
    vs = [demands[i] * rates[i] for i in order]
    # A finite allocation can require an unrepresentable x/v level, or a
    # velocity too small to retain its weight. Rebuild from the original
    # factors in those cases and use the same heap algorithm throughout.
    exact = min(vs, default=1) < float_info.min or min(rates, default=1) < float_info.min
    if exact:
        cap, kappa = Fraction(cap), Fraction(kappa)
        cs = list(map(Fraction, cs))
        raw_u = list(map(Fraction, raw_u))
        vs = [Fraction(demands[i]) * Fraction(rates[i]) for i in order]
    ts = [raw_u[i] + kappa * c for i, c in zip(order, cs)]

    # In sorted order the subset inequalities are equivalent to bounding
    # sum(max(x_i - t_i, 0), i <= k) by (1-kappa)*c_k for every prefix.
    # Thus each increase in the prefix bound can be spent on its suffix.
    # Spend the most restricted increments first, raising the lowest x/v
    # in that suffix from the guaranteed floors t/v. Each heap entry holds
    # a common level and its total velocity. Each merge removes one entry
    # permanently, so all increments together cost O(m log m).
    groups = []
    levels = [0.0] * m
    for i in reversed(range(m)):
        budget = (1 - kappa) * (cs[i] - (cs[i - 1] if i else 0))
        level, slope = heappushpop(groups, (ts[i] / vs[i], vs[i]))
        while groups and (groups[0][0] - level) * slope <= budget:
            next_level, velocity = heappop(groups)
            budget -= (next_level - level) * slope
            level = next_level
            slope += velocity
        levels[i] = level + budget / slope
        heappush(groups, (levels[i], slope))

    # Increment i raises every level in its suffix to at least levels[i].
    # Replay those raises with a prefix maximum to recover each freeze time.
    freeze = [max(level, t / v) for level, t, v in zip(accumulate(levels, max), ts, vs)]
    cutoff = inf
    if cap < (sum(ts) if exact else fsum(ts)) + (1 - kappa) * max(cs, default=0):
        # Stop all still-active engines together when the global cap binds.
        # Sum velocities backwards to avoid subtracting nearly equal rates.
        latest_first = sorted(range(m), key=freeze.__getitem__, reverse=True)
        slopes = list(accumulate(vs[i] for i in latest_first))
        remaining = cap
        for i in reversed(latest_first):
            cutoff = remaining / slopes.pop()
            if cutoff <= freeze[i]:
                break
            remaining -= vs[i] * freeze[i]

    alloc = [0.0] * m
    for pos, orig in enumerate(order):
        rate = min(demands[orig], vs[pos] * min(cutoff, freeze[pos]))
        alloc[orig] = float(rate)
        if exact and alloc[orig] > rate:
            # Rounding subnormal shares up can overspend an entire subset.
            alloc[orig] = nextafter(alloc[orig], 0.0)
    if exact and not all(alloc):
        # Spend rounding slack on the smallest positive shares only when
        # the global cap and every prefix bound above still hold exactly.
        positive = [x or nextafter(0.0, inf) for x in alloc]
        if sum(map(Fraction, positive)) <= cap:
            excess = 0
            for i, orig in enumerate(order):
                excess += max(0, Fraction(positive[orig]) - ts[i])
                if excess > (1 - kappa) * cs[i]:
                    break
            else:
                return positive
    return alloc


@dataclass(frozen=True, slots=True)
class SharedBus:
    """Aggregate bus limits and demand-capped weighted bandwidth sharing."""

    bus_id: str
    cap_gbs: float
    joint_eff: float = 1.0
    marginal_conc_kappa: float = 1.0
    bw_concurrency_cap: float = 1.0

    def __post_init__(self):
        require(_name(self.bus_id) and _positive(self.cap_gbs)
                and _positive(self.joint_eff) and self.joint_eff <= 1
                and _amount(self.marginal_conc_kappa) and self.marginal_conc_kappa <= 1
                and _positive(self.bw_concurrency_cap) and self.bw_concurrency_cap <= 1,
                "invalid shared bus")

    @property
    def effective_cap_gbs(self) -> float:
        """Maximum bandwidth with concurrent engines."""
        return self.cap_gbs * self.bw_concurrency_cap

    def subset_cap(self, subset_demands: tuple[float, ...], *, use_active_cap: bool = True) -> float:
        """Apply the marginal concurrency law only to multiple active engines."""
        require(type(subset_demands) is tuple and all(map(_amount, subset_demands)),
                "invalid bandwidth demands")
        require(isinstance(use_active_cap, bool), "invalid active cap flag")
        dominant = max(subset_demands, default=0.0)
        if sum(d > 0 for d in subset_demands) <= 1:
            return min(self.cap_gbs, dominant)
        cap = self.effective_cap_gbs if use_active_cap else self.cap_gbs
        return min(cap, dominant + self.marginal_conc_kappa * (fsum(subset_demands) - dominant))

    def water_fill(
        self, demands_gbs: tuple[float, ...], *, retentions: tuple[float, ...] | None = None,
        engine_caps_gbs: tuple[float, ...] | None = None, use_active_cap: bool = True,
    ) -> tuple[float, tuple[float, ...]]:
        """Return aggregate efficiency and per-engine rates in the input order.

        If the caps leave insufficient room for a positive float per engine,
        some rates can be zero. Reallocate when the active set changes.
        """
        combined = self.subset_cap(demands_gbs, use_active_cap=use_active_cap)
        if retentions is not None:
            require(type(retentions) is tuple and len(retentions) == len(demands_gbs)
                    and all(_positive(r) and r <= 1 for r in retentions), "invalid retentions")
        if engine_caps_gbs is not None:
            require(type(engine_caps_gbs) is tuple and len(engine_caps_gbs) == len(demands_gbs)
                    and all(map(_positive, engine_caps_gbs)), "invalid engine caps")
        total = fsum(demands_gbs)
        if not total:
            return 1.0, demands_gbs
        active = [i for i, d in enumerate(demands_gbs) if d > 0]
        if len(active) == 1:
            return combined / total, tuple(min(d, self.cap_gbs) for d in demands_gbs)
        cap = self.effective_cap_gbs if use_active_cap else self.cap_gbs
        if engine_caps_gbs is not None:
            cs = [demands_gbs[i] * (min(1.0, demands_gbs[i] / engine_caps_gbs[i]) ** 2) for i in active]
            us = [demands_gbs[i] - c for i, c in zip(active, cs, strict=True)]
            combined = min(cap, (1.0 - self.marginal_conc_kappa) * max(cs)
                           + self.marginal_conc_kappa * fsum(cs) + fsum(us))
        else:
            cs = [demands_gbs[i] for i in active]
            us = [0.0] * len(active)
        # A dominant demand can hide contention in a much smaller subset
        # when the aggregate rounds back to the full demand.
        # If the sum rounded to the cap, include the cap in the same
        # reduction so even a subnormal excess is visible.
        if self.marginal_conc_kappa == 1 and (
            total < cap or (total == cap and fsum((*demands_gbs, -cap)) <= 0)
        ):
            return 1.0, demands_gbs
        efficiency = min(1.0, combined / total)
        unit_rates = [1.0 if retentions is None else retentions[i] for i in active]
        alloc = _polymatroid_water_fill(
            [demands_gbs[i] for i in active], unit_rates, cap, self.marginal_conc_kappa,
            contended=cs, uncontended=us,
        )
        out = [0.0] * len(demands_gbs)
        for idx, value in zip(active, alloc, strict=True):
            out[idx] = value
        return efficiency, tuple(out)


@dataclass(frozen=True, slots=True)
class HandoffLink:
    """Directed transfer costs excluding the destination's dispatch cost."""

    src: str
    dst: str
    sync_us: float
    async_us: float
    zero_copy: bool = True

    def __post_init__(self):
        require(_name(self.src) and _name(self.dst) and self.src != self.dst
                and _amount(self.sync_us) and _amount(self.async_us)
                and isinstance(self.zero_copy, bool), "invalid handoff link")


@dataclass(frozen=True, slots=True)
class ProtocolCost:
    """Measured boundary in microseconds. Endpoints are roles or local engine IDs."""

    protocol: str
    src: str
    dst: str
    median_us: float
    p95_us: float
    max_us: float
    includes_payload: bool
    includes_return: bool
    provenance: str

    def __post_init__(self):
        require(all(map(_name, (self.protocol, self.src, self.dst, self.provenance)))
                and all(map(_amount, (self.median_us, self.p95_us, self.max_us)))
                and self.median_us <= self.p95_us <= self.max_us
                and type(self.includes_payload) is type(self.includes_return) is bool,
                "invalid protocol cost")


@dataclass(frozen=True, slots=True)
class ArbitrationProfile:
    """Override one factor at an exact victim shape and contender worker count."""

    victim_class: str
    contender_class: str
    shape_bucket: int
    workers: int
    beta_arb: float
    provenance: str

    def __post_init__(self):
        require(all(map(_name, (self.victim_class, self.contender_class, self.provenance)))
                and _uint(self.shape_bucket) and _uint(self.workers)
                and _positive(self.beta_arb) and self.beta_arb >= 1, "invalid arbitration profile")


# Measured on salted 4096x2048 twins at S=256 with vectorized Surface::scrub().
M5U_DUAL_ANE_SPEEDUP = 1.847


@dataclass(frozen=True, slots=True)
class FabricCalibration:
    """Immutable runtime overlay. Rates are decimal GB/s per physical port."""

    identity: str
    cap_gbs: float
    gpu_gbs: float
    cpu_gbs: float
    ane_gbs: float
    max_homogeneous_cores: int
    protocol_costs: tuple[ProtocolCost, ...] = ()
    arbitration_profiles: tuple[ArbitrationProfile, ...] = ()
    alpha_cpu: tuple[tuple[str, float], ...] = ()
    alpha_ane: float = 0.0
    spin_curve: tuple[tuple[int, float], ...] = ()
    dual_ane_speedup: float = M5U_DUAL_ANE_SPEEDUP

    def __post_init__(self):
        require(_name(self.identity) and _uint(self.max_homogeneous_cores)
                and self.max_homogeneous_cores > 0 and _amount(self.alpha_ane)
                and _positive(self.dual_ane_speedup) and self.dual_ane_speedup <= 2
                and all(map(_positive, (self.cap_gbs, self.gpu_gbs, self.cpu_gbs, self.ane_gbs))),
                "invalid fabric calibration")
        for items, kind in ((self.protocol_costs, ProtocolCost),
                            (self.arbitration_profiles, ArbitrationProfile),
                            (self.alpha_cpu, tuple), (self.spin_curve, tuple)):
            require(type(items) is tuple and all(type(x) is kind for x in items),
                    "expected immutable calibration records")
        require(all(_name(k) and _amount(v) for k, v in self.alpha_cpu)
                and len(dict(self.alpha_cpu)) == len(self.alpha_cpu)
                and all(_uint(n) and _positive(v) for n, v in self.spin_curve)
                and list(dict(self.spin_curve)) == sorted(n for n, _ in self.spin_curve),
                "invalid calibration curve")
        require(len({(p.protocol, p.src, p.dst) for p in self.protocol_costs}) == len(self.protocol_costs)
                and len({(p.victim_class, p.contender_class, p.shape_bucket, p.workers)
                         for p in self.arbitration_profiles}) == len(self.arbitration_profiles),
                "duplicate calibration key")

    def beta_arb(self, victim_class: str, u_cpu: int = 0, u_ane: int = 0, *,
                 shape_bucket: int = 0, cpu_class: str = "cpu_super",
                 ane_class: str = "fp16_ane") -> float:
        """Multiply independent non-DRAM factors, replacing exact matches only."""
        require(_uint(u_cpu) and _uint(u_ane), "invalid contender counts")
        cpu = 1 + dict(self.alpha_cpu).get(victim_class, 0.0) * min(1., u_cpu / 12.)
        chain = 1 + self.alpha_ane if u_ane else 1.
        for p in self.arbitration_profiles:
            if (p.victim_class, p.shape_bucket) != (victim_class, shape_bucket):
                continue
            if u_cpu and p.contender_class == cpu_class and p.workers == u_cpu:
                cpu = p.beta_arb
            if u_ane and p.contender_class == ane_class and p.workers == u_ane:
                chain = p.beta_arb
        return cpu * chain

    def spin_gbs(self, workers: int) -> float:
        """Linearly interpolate the stream-read sweep, clamping at its endpoints."""
        if not self.spin_curve:
            return 0.25 * self.cpu_gbs
        n, rate = self.spin_curve[0]
        for end, peak in self.spin_curve[1:]:
            if workers < end:
                return rate + (peak - rate) * max(0, workers - n) / (end - n)
            n, rate = end, peak
        return rate


def m5u_wave47_calibration() -> FabricCalibration:
    """Gate-0 ABBA device calibration with the measured Stage-1 handoff costs."""
    source = "wave47/icb_probe"
    return FabricCalibration(
        "m5u/wave47", 836.9, 800., 427.7, 305., 12,
        protocol_costs=(
            ProtocolCost("direct_m4_barrier", "gpu", "gpu", 1.23, 1.23, 1.23, False, False, source),
            ProtocolCost("host_cb_sync", "gpu", "cpu_sme2", 162.5, 175., 175., False, False, source),
            ProtocolCost("shared_event_1way", "cpu_sme2", "gpu", 147.4, 185.125, 5200., True, False, source),
            ProtocolCost("shared_event_rt", "gpu", "cpu_sme2", 342.4, 777.583, 6050., True, True, source),
            ProtocolCost("listener_rt", "gpu", "cpu_sme2", 388., 799.834, 6157.958, True, True, source),
        ),
        # Stage-1's non-interleaved 1.54x clock ramp did not reproduce in eight
        # randomized ABBA blocks. Streaming BF16 (N=12288) stretched 1.03x on
        # device (wall alpha 0.065). Q4_g64 stayed near unity.
        alpha_cpu=(("bf16_dense", 0.03), ("q4_affine", 0.005)), alpha_ane=0.02,
        spin_curve=((12, 427.67), (24, 384.12), (36, 155.03)),
    )


def iosurface_us(payload_bytes: int) -> float:
    """One IOSurface copy in µs. 180 decimal GB/s moves 180,000 bytes/µs."""
    require(_uint(payload_bytes), "invalid IOSurface byte count")
    return min(28.6, 2.1 + payload_bytes / 180_000.)


def ane_fp16_memory_expansion(salted_duplicates: int = 1) -> float:
    """FP16/Q4_g64 byte ratio, counting copies of the same resident model."""
    require(_uint(salted_duplicates) and salted_duplicates > 0, "invalid copy count")
    return salted_duplicates * 16 / 4.5


@dataclass(frozen=True, slots=True)
class ResourceFabricGraph:
    """Memory views, execution capabilities and directed handoffs on one bus."""

    label: str
    tiers: tuple[MemoryTier, ...]
    engines: tuple[EngineNode, ...]
    bus: SharedBus
    links: tuple[HandoffLink, ...] = ()
    unified_memory: bool = False
    calibration: FabricCalibration | None = None

    def with_calibration(self, calibration: FabricCalibration) -> "ResourceFabricGraph":
        """Project the measured aggregate cap directly, without legacy derating."""
        rates = {"gpu": calibration.gpu_gbs, "pool": calibration.cpu_gbs, "chain": calibration.ane_gbs}
        engines = []
        for engine in self.engines:
            if engine.kind == "pool":
                cap = calibration.max_homogeneous_cores
                engine = replace(engine, max_homogeneous_cores=cap,
                                 cores_each=min(engine.cores_each, max(1, cap // engine.instances)))
            engines.append(replace(engine, peak_read_gbs=rates.get(engine.kind, engine.peak_read_gbs)))
        return replace(self, engines=tuple(engines), bus=SharedBus(self.bus.bus_id, calibration.cap_gbs),
                       calibration=calibration)

    def __post_init__(self):
        require(type(self.bus) is SharedBus and isinstance(self.unified_memory, bool), "invalid fabric")
        require(self.calibration is None or type(self.calibration) is FabricCalibration,
                "invalid fabric calibration")
        require(type(self.tiers) is tuple and all(type(t) is MemoryTier for t in self.tiers)
                and sum(t.kind == "main" for t in self.tiers) == 1
                and len({t.tier_id for t in self.tiers}) == len(self.tiers),
                "expected distinct tiers and one main tier")
        require(type(self.engines) is tuple and self.engines
                and all(type(e) is EngineNode for e in self.engines), "invalid engines")
        ids = {e.engine_id for e in self.engines}
        require(len(ids) == len(self.engines), "duplicate engine")
        require(type(self.links) is tuple and all(type(e) is HandoffLink and e.src in ids
                and e.dst in ids for e in self.links)
                and len({(e.src, e.dst) for e in self.links}) == len(self.links),
                "invalid or duplicate directed link")

    def main_tier(self) -> MemoryTier:
        """Return the sole main memory tier."""
        return next(t for t in self.tiers if t.kind == "main")

    def outer_cache_tier(self) -> MemoryTier | None:
        """Prefer a chip-wide cache, breaking ties by full-hit capacity."""
        return max((t for t in self.tiers if t.kind == "hw_cache"
                    and t.scope in ("chip_shared", "group_shared")),
                   key=lambda t: (t.scope == "chip_shared", t.full_hit_bytes), default=None)

    def l1_coherence_tiers(self) -> tuple[MemoryTier, ...]:
        """Use explicit private caches, or the tier carrying implicit L1 properties."""
        private = tuple(t for t in self.tiers if t.kind == "hw_cache" and t.scope == "core_private")
        return private or (self.outer_cache_tier() or self.main_tier(),)

    def scratchpad_tier(self) -> MemoryTier | None:
        """Return the first scratchpad if present."""
        return next((t for t in self.tiers if t.kind == "scratchpad"), None)

    def host_tier(self) -> MemoryTier | None:
        """Return the host transfer tier if measured."""
        return next((t for t in self.tiers if t.kind == "host"), None)

    def shared_pool_capacity(self, pool_id: int) -> int:
        """Aliased views and partial hits do not add physical capacity."""
        return max((t.full_hit_bytes for t in self.tiers if t.pool_id == pool_id), default=0)

    def engine(self, engine_id: str) -> EngineNode:
        """Look up an engine by its local identifier."""
        for node in self.engines:
            if node.engine_id == engine_id:
                return node
        raise KeyError(engine_id)

    def link(self, src: str, dst: str) -> HandoffLink | None:
        """Look up a directed link without assuming a reverse path."""
        return next((e for e in self.links if e.src == src and e.dst == dst), None)

    def controllable_pin_capacity(self, pool_id: int | None = None) -> int:
        """Count explicit scratchpad or persistence budgets once per pool."""
        budgets = {}
        for tier in self.tiers:
            if pool_id is None or pool_id == tier.pool_id:
                budget = tier.alloc_cap_bytes if tier.kind == "scratchpad" else tier.persisting_cap_bytes
                budgets[tier.pool_id] = max(budgets.get(tier.pool_id, 0), budget)
        return sum(budgets.values())

    @classmethod
    def from_hardware(
        cls, hw: HardwareKnowledge, plat: PlatformKnowledge | None = None, *, label: str = "device",
        l1_write_visibility_scope: Scope = Scope.TG, l1_read_invalidate_scope: Scope = Scope.TG,
        supports_streaming_bypass: bool = False, persisting_cap_bytes: int = 0,
        tlb_page_bytes: int = 16384, cross_cb_handoff_us: float = 0.0,
        marginal_conc_kappa: float | None = None, joint_eff: float | None = None,
        bus_cap_gbs: float | None = None,
    ) -> "ResourceFabricGraph":
        """Project declared capabilities only. Platform indices identify additional engines."""
        memory, sync = hw.memory, hw.sync
        outer = memory.outer_cache()
        require(_uint(persisting_cap_bytes) and (outer is not None or not persisting_cap_bytes),
                "persistence requires a cache")
        require(isinstance(supports_streaming_bypass, bool), "invalid streaming capability")
        tiers = tuple(MemoryTier(
            m.name, m.pool_id, m.kind, m.scope, m.full_hit_bytes, m.partial_hit_tail_bytes,
            m.read_gbs, m.write_gbs, m.rw_gbs, m.tail_gbs, m.alloc_cap_bytes,
            memory.cache_line_bytes, tlb_page_bytes, supports_streaming_bypass and m.kind == "hw_cache",
            persisting_cap_bytes if m is outer else 0, l1_write_visibility_scope,
            l1_read_invalidate_scope, m.bank_conflict_slowdown, m.async_copy,
            m.dma_overlap_eff, m.latency_us,
        ) for m in memory.levels)

        peak = memory.main_level().read_gbs
        barrier_scope = (
            Scope.CB if sync.has_multi_cb_barrier_isolation
            else Scope.QUEUE if sync.has_concurrent_epochs
            else Scope.DEVICE
        )
        engines = [EngineNode(
            "gpu", "gpu", 1, hw.execution.cores, hw.execution.requires_explicit_staging,
            barrier_scope,
            Scope.DEVICE if sync.supports_device_forward_progress else Scope.NONE,
            cross_cb_handoff_us, sync.cross_stream_event_us, sync.issue_us, sync.serial_drain_us,
            sync.has_pdl, sync.pdl_saved_us, sync.has_atomic_ltw, sync.ltw_max_coherent_bytes,
            sync.supports_indirect_cb, peak,
        )]
        links = ()
        if plat is not None:
            for i, spec in enumerate(plat.engines):
                if spec.pool:
                    kind, read = "pool", spec.pool[0].dram_read_gbs
                else:
                    law = spec.chain[0]
                    kind = "chain"
                    read = min(law.async_dual_dram_gbs, spec.instances * law.single_dram_gbs)
                engines.append(EngineNode(
                    f"{kind}{i}", kind, spec.instances, spec.cores_each, False, Scope.DEVICE,
                    Scope.NONE, peak_read_gbs=read, retention=plat.fabric.retention[i],
                ))
            links = tuple(HandoffLink(
                engines[e.src + 1].engine_id, engines[e.dst + 1].engine_id,
                e.sync_us, e.async_us, e.zero_copy,
            ) for e in plat.links)
        if bus_cap_gbs is None:
            bus_cap_gbs = plat.fabric.cap_gbs if plat else peak
        if joint_eff is None:
            joint_eff = plat.fabric.joint_eff if plat else 1.0
        if marginal_conc_kappa is None:
            marginal_conc_kappa = plat.fabric.marginal_conc_kappa if plat else 1.0
        bus = SharedBus("main", bus_cap_gbs, joint_eff, marginal_conc_kappa, sync.bw_concurrency_cap)
        return cls(label, tiers, tuple(engines), bus, links, memory.unified_host_memory)


from_hardware = ResourceFabricGraph.from_hardware
