"""Quantized projection planning. Backends supply kernel legality and rates."""
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from math import isfinite
from typing import Literal, get_args

from .contracts import WorkDomain


@dataclass(frozen=True, slots=True)
class WeightUse:
    weight_id: str
    backend: str
    arch: str
    codec: str
    layout: str
    m: int
    n: int
    k: int
    phase: str
    reuse_count: int
    order: str
    first_use: int
    last_use: int
    workspace_limit: int

    def __post_init__(self):
        if (not self.weight_id or not self.codec or not self.layout
                or any(type(v) is not int or v < 1 for v in (self.m, self.n, self.k, self.reuse_count))
                or any(type(v) is not int or v < 0 for v in
                       (self.first_use, self.last_use, self.workspace_limit))
                or self.last_use < self.first_use):
            raise ValueError("invalid weight geometry, lifetime or workspace limit")


Mode = Literal["direct_packed", "tile_local", "bounded_panel",
               "transient_expanded", "persistent_expanded"]
_PACKED = ("direct_packed", "tile_local")


@dataclass(frozen=True, slots=True)
class WeightResidencyCandidate:
    """Packed bytes exclude metadata. Unspecified provenance is backend-verified."""
    mode: Mode
    kernel_key: str
    tile_m: int = 1
    panel_rows: int = 0
    elem_bytes: int = 2
    packed_bytes: int = 0
    metadata_bytes: int = 0
    exact_order: bool = False
    eligible: bool = True
    ineligible_reason: str = ""
    codec: str | None = None
    layout: str | None = None
    align_m: int = 1
    align_n: int = 1
    align_k: int = 1

    def legal(self, use: WeightUse) -> bool:
        if (not self.eligible or self.mode not in get_args(Mode) or not self.kernel_key
                or self.codec not in (None, use.codec) or self.layout not in (None, use.layout)
                or (use.order.lower() in ("exact", "exact_0ulp") and not self.exact_order)
                or any(type(v) is not int or v <= 0 for v in
                       (self.tile_m, self.elem_bytes, self.align_m, self.align_n, self.align_k))
                or any(type(v) is not int or v < 0 for v in
                       (self.packed_bytes, self.metadata_bytes, self.panel_rows))):
            return False
        if use.m % self.align_m or use.n % self.align_n or use.k % self.align_k:
            return False
        if self.mode == "bounded_panel":
            return (0 < self.panel_rows <= use.n and self.panel_rows % self.align_n == 0
                    and self.panel_rows * use.k * self.elem_bytes <= use.workspace_limit)
        if self.mode == "transient_expanded" and use.n * use.k * self.elem_bytes > use.workspace_limit:
            return False
        return self.panel_rows in (0, use.n)


def direct_packed(kernel_key: str, *, exact_order: bool = True, **kwargs) -> WeightResidencyCandidate:
    """Register an existing packed kernel with its physical storage contract."""
    return WeightResidencyCandidate("direct_packed", kernel_key, exact_order=exact_order, **kwargs)


@dataclass(frozen=True, slots=True)
class WeightResidencyRates:
    """Decimal GB/s and TFLOP/s. Defaults are uncalibrated ranking inputs."""
    read_gbs: float = 1000.
    write_gbs: float = 1000.
    direct_tflops: float = 100.
    dense_tflops: float = 100.
    launch_us: float = 1.
    raw_barrier_us: float = 0.
    unpack_gbs: float | None = None
    calibrated: bool = False

    def __post_init__(self):
        rates = (self.read_gbs, self.write_gbs, self.direct_tflops, self.dense_tflops)
        if self.unpack_gbs is not None:
            rates += (self.unpack_gbs,)
        if (any(not isfinite(x) or x <= 0 for x in rates)
                or any(not isfinite(x) or x < 0 for x in (self.launch_us, self.raw_barrier_us))):
            raise ValueError("invalid residency rate or latency")


@dataclass(frozen=True, slots=True)
class WeightRealization:
    mode: Mode
    kernel_key: str
    workspace_bytes: int
    persistent_bytes: int
    panel_rows: int
    read_bytes: int
    write_bytes: int
    estimated_us: float
    exact_order: bool
    reason: str
    tile_m: int = 1

    @property
    def total_io_bytes(self) -> int:
        return self.read_bytes + self.write_bytes

    @property
    def expansion_roundtrip_bytes(self) -> int:
        """Each expanded byte is stored once and read back by the projection."""
        return 2 * self.write_bytes

    @property
    def io_bloat_ratio(self) -> float | None:
        """Compare against direct consumption of the same packed representation."""
        packed_io = self.total_io_bytes - self.expansion_roundtrip_bytes
        return self.total_io_bytes / packed_io if packed_io else None

    def work_domain(self, use: WeightUse) -> WorkDomain:
        """Count output elements and the extra weight traffic of one expansion."""
        issued = (use.m + self.tile_m - 1) // self.tile_m * self.tile_m * use.n
        return WorkDomain(use.m * use.n, issued, issued, self.write_bytes,
                          self.persistent_bytes * (use.reuse_count - 1), use.k, self.exact_order)


@dataclass(frozen=True, slots=True)
class WeightResidencyPlan:
    realizations: tuple[tuple[str, WeightRealization], ...]
    workspace_bytes: int
    persistent_bytes: int
    dequant_count: int
    work_domains: tuple[tuple[str, WorkDomain], ...]

    def for_weight(self, weight_id: str) -> WeightRealization:
        for key, choice in self.realizations:
            if key == weight_id:
                return choice
        raise KeyError(weight_id)


def _price(use, candidate, rates, *, issued_rows=None):
    """Charge weight traffic and activation I/O once per contraction."""
    c = candidate
    m, n, k = use.m, use.n, use.k
    rows = issued_rows if issued_rows is not None else (m + c.tile_m - 1) // c.tile_m * c.tile_m
    packed = c.packed_bytes + c.metadata_bytes
    io = m * (n + k) * c.elem_bytes
    read = rates.read_gbs * 1000
    unpack = c.packed_bytes / (rates.unpack_gbs * 1000) if rates.unpack_gbs else 0.
    flops = 2 * rows * n * k / 1e6
    workspace = persistent = panel = writes = 0
    reads = packed + io
    if c.mode in _PACKED:
        cost = rates.launch_us + max(reads / read, flops / rates.direct_tflops, unpack)
    else:
        panel = c.panel_rows if c.mode == "bounded_panel" else n
        panels = (n + panel - 1) // panel
        span = panel * k * c.elem_bytes
        writes = n * k * c.elem_bytes
        reads += writes
        # Reserve one panel, charging even a short tail a full round trip.
        setup = panels * (rates.launch_us + rates.raw_barrier_us + span / (rates.write_gbs * 1000))
        setup += max(packed / read, unpack)
        if c.mode == "persistent_expanded":
            persistent = writes
            setup /= use.reuse_count
        else:
            workspace = span
        cost = setup + panels * span / read + rates.launch_us + max(io / read, flops / rates.dense_tflops)
    return WeightRealization(c.mode, c.kernel_key, workspace, persistent, panel, reads, writes,
                             cost, c.exact_order, "lowest legal cost", c.tile_m)


def _sustained(use, candidate, rates):
    """Prove a strict win from the preceding row through every future tile.

    Compare an upper bound on dense cost (at most T-1 extra rows) with
    the unrounded packed compute floor. Both dense slopes must be no
    steeper than that floor, so subsequent rounding cannot reverse a win.
    """
    if candidate.align_m != 1 or use.m == 1:
        return False
    slope = 2 * use.n * use.k / (rates.direct_tflops * 1e6)
    if (use.n + use.k) * candidate.elem_bytes / (rates.read_gbs * 1000) > slope:
        return False
    previous = replace(use, m=use.m - 1)
    upper = _price(previous, candidate, rates, issued_rows=previous.m + candidate.tile_m - 1)
    return upper.estimated_us < rates.launch_us + previous.m * slope


def _peak(uses, choices):
    # Release at last_use + 1. Intervals meeting on the same use overlap.
    events = {}
    for use, choice in zip(uses, choices, strict=True):
        size = choice.workspace_bytes
        if size:
            events[use.first_use] = events.get(use.first_use, 0) + size
            end = use.last_use + 1
            events[end] = events.get(end, 0) - size
    peak = live = when = 0
    for time in sorted(events):
        live += events[time]
        if live > peak:
            peak, when = live, time
    return peak, when


class QuantizedResidencyPlanner:
    @staticmethod
    def select(use: WeightUse, candidates: Iterable[WeightResidencyCandidate],
               rates: WeightResidencyRates = WeightResidencyRates()) -> WeightRealization:
        options = [(c, _price(use, c, rates)) for c in candidates if c.legal(use)]
        if not options:
            raise ValueError(f"no legal residency within workspace limit for {use.weight_id}")

        def key(r):
            return r.estimated_us, r.mode != "direct_packed", r.workspace_bytes, r.kernel_key

        packed = [r for _, r in options if r.mode in _PACKED]
        if not packed:
            return replace(min((r for _, r in options), key=key), reason="expansion required")
        if not rates.calibrated or rates.direct_tflops >= rates.dense_tflops:
            direct = [r for r in packed if r.mode == "direct_packed"]
            return replace(min(direct or packed, key=key), reason="no calibrated dense advantage")
        fallback = min(packed, key=key)
        if not any(c.align_m == 1 and c.mode in _PACKED for c, _ in options):
            return replace(fallback, reason="no packed fallback for row tails")
        winners = [r for c, r in options if r.mode not in _PACKED
                   and r.estimated_us < fallback.estimated_us and _sustained(use, c, rates)]
        if winners:
            return replace(min(winners, key=key), reason="sustained calibrated crossover")
        return fallback

    @classmethod
    def inventory(cls, uses: Iterable[WeightUse], *, budget_bytes: int | None = None,
                  candidate_fn: Callable[[WeightUse], Iterable[WeightResidencyCandidate]],
                  rates: WeightResidencyRates = WeightResidencyRates()) -> WeightResidencyPlan:
        uses = tuple(uses)
        if len({u.weight_id for u in uses}) != len(uses):
            raise ValueError("weight dispatch identifiers must be unique")
        if budget_bytes is not None and (type(budget_bytes) is not int or budget_bytes < 0):
            raise ValueError("invalid transient workspace budget")
        candidates = [tuple(candidate_fn(u)) for u in uses]
        choices = [cls.select(u, cs, rates) for u, cs in zip(uses, candidates, strict=True)]
        peak, time = _peak(uses, choices)
        while budget_bytes is not None and peak > budget_bytes:
            alternatives = []
            for i, (use, current) in enumerate(zip(uses, choices, strict=True)):
                if not current.workspace_bytes or not use.first_use <= time <= use.last_use:
                    continue
                limit = max(0, current.workspace_bytes - (peak - budget_bytes))
                for cap in (limit, current.workspace_bytes - 1):
                    try:
                        cheaper = cls.select(replace(use, workspace_limit=cap), candidates[i], rates)
                    except ValueError:
                        continue
                    alternatives.append((cheaper.estimated_us - current.estimated_us, i, cheaper))
                    break
            if not alternatives:
                raise ValueError(f"no legal residency fits workspace budget at use {time}")
            _, i, choice = min(alternatives)
            choices[i] = replace(choice, reason="transient workspace budget")
            peak, time = _peak(uses, choices)

        realizations = []
        domains = []
        dequants = 0
        for use, choice in zip(uses, choices, strict=True):
            realizations.append((use.weight_id, choice))
            domains.append((use.weight_id, choice.work_domain(use)))
            if choice.persistent_bytes:
                dequants += 1
            elif choice.workspace_bytes:
                dequants += use.reuse_count * ((use.n + choice.panel_rows - 1) // choice.panel_rows)
        return WeightResidencyPlan(tuple(realizations), peak, sum(c.persistent_bytes for c in choices),
                                   dequants, tuple(domains))
