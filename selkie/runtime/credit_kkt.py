"""Shape-only speculative decoding plans, realized credit and offline replay."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from heapq import heapify, heappop, heappush, heappushpop
from itertools import groupby
from math import ceil, inf, isfinite, nextafter, ulp
from random import Random
from types import MappingProxyType

from ..model_sim import ModelSpec, _deployment_shape, resolve_profile, simulate_model
from ..sim import SelkieSim
from . import fairness
from .types import Job, SpecCurve


@dataclass(frozen=True, slots=True)
class TreeNodeSpec:
    """Local index, parent (-1 for the root), conditional mass and edge time."""
    node_id: int
    parent_id: int
    depth: int
    prob: float
    draft_ms: float


@dataclass(frozen=True, slots=True)
class RaggedTreePlan:
    stream_widths: tuple[int, ...]
    nodes_by_stream: tuple[tuple[TreeNodeSpec, ...], ...]
    expected_tokens: float
    max_depth: int
    draft_ms: float
    m_eff: int
    bucket_rows: int


@dataclass(frozen=True, slots=True)
class RaggedPricePoint:
    model_id: str
    batch_size: int
    row_budget: int
    ctx_bucket: int
    shared_prefix: bool
    gpu_ms: float
    wall_ms: float
    dram_bytes: float
    fits_ram: bool


@dataclass(frozen=True, slots=True)
class CreditSlack:
    job_id: str
    credit_tokens: float
    rate_tok_s: float
    slack_ms: float
    available_nodes: int
    max_path_len: int


@dataclass(frozen=True, slots=True)
class RealizedCreditEntry:
    """A stream's committed receipts and proposed costs, in nanoseconds.

    Idle streams reserve a recovery step and a switch. The wire format uses
    ten unsigned 64-bit words in field order, including a 0 or 1 idle flag.
    """
    committed_tokens: int
    rate_tok_per_s: int
    elapsed_ns: int
    fixed_ns: int
    width: int
    row_cost_ns: int
    jitter_ns: int
    idle: bool
    self_ns: int = 0
    switch_ns: int = 0

    def fits_wire(self) -> bool:
        """Reject malformed values before a native conversion could wrap them."""
        return type(self.idle) is bool and all(type(v) is int and 0 <= v < 1 << 64 for v in (
            self.committed_tokens, self.rate_tok_per_s, self.elapsed_ns, self.fixed_ns,
            self.width, self.row_cost_ns, self.jitter_ns, self.self_ns, self.switch_ns))


def _covers_cost(committed_tokens, rate_tok_per_s, cost_ns):
    return committed_tokens * 1_000_000_000 >= rate_tok_per_s * cost_ns


def is_credit_funded_exact(entry: RealizedCreditEntry) -> bool:
    """Compare the full products using unbounded integers. Equality is funded."""
    if (type(entry) is not RealizedCreditEntry or not entry.fits_wire()
            or not entry.rate_tok_per_s or entry.width > 32 or entry.idle != (entry.width == 0)):
        return False
    cost = entry.elapsed_ns + entry.fixed_ns + entry.width * entry.row_cost_ns + entry.jitter_ns
    if entry.idle:
        cost += entry.self_ns + entry.switch_ns
    return _covers_cost(entry.committed_tokens, entry.rate_tok_per_s, cost)


@dataclass(frozen=True, slots=True)
class ReplayMetrics:
    policy: str
    saturated_tok_s: float
    paced_delivered_tok_s: float
    total_produced: int
    total_delivered: int
    buffered_tokens_end: int
    total_rounds: int
    mean_cohort_b: float
    mean_m_eff: float
    mean_el_per_stream: float
    deadline_misses: int
    itl_p50_ms: float
    itl_p99_ms: float
    max_itl_ms: float


_ROOT = TreeNodeSpec(0, -1, 0, 1., 0.)


@lru_cache(maxsize=4096)
def _frontier(alpha, rates, delay, depth_cap, factor, share):
    """One stream's exact sequence of feasible marginal gains, largest first."""
    nodes = [_ROOT]
    gains = []
    heap = []
    mass = 1.
    while len(nodes) < 16:
        parent = nodes[-1]
        depth = parent.depth + 1
        if depth <= depth_cap:
            primary = rates[depth - 1] if depth <= len(rates) else alpha
            # Allocate at most 'share' of the residual to equal alternatives.
            # The primary remains the most likely child, even for alpha near 0.
            other = min(primary, (1. - primary) * share / (factor - 1)) if factor > 1 else 0.
            for rank in range(min(factor, 15) if other else 1):
                prob = other if rank else primary
                if mass * prob:
                    heappush(heap, (-mass * prob, depth, rank, parent.node_id, prob))
        if not heap:
            break
        negative, depth, _, parent_id, prob = heappop(heap)
        mass = -negative
        gains.append((negative, depth))
        nodes.append(TreeNodeSpec(len(nodes), parent_id, depth, prob, delay))
    return tuple(nodes), tuple(gains)


@lru_cache(maxsize=8)
def _geometric_lut(bins, factor, share):
    # Exact grid hits only. Off-grid curves keep their full precision.
    return {a: _frontier(a, (), 0., 7, factor, share)
            for a in (k / (bins - 1) for k in range(bins))}


@lru_cache(maxsize=1024, typed=True)
def _allocate(curves, budget, nodes_cap, path_cap, factor, share, bins, node_limits, path_limits):
    b = len(curves)
    # Each stream's heap already incorporates child-rank tie breaking. Its
    # sequence is monotone since a child cannot outweigh its parent. Merging
    # just the heads therefore gives the same order as a single global heap.
    streams = []
    heap = []
    for i, curve in enumerate(curves):
        count = min(nodes_cap, node_limits[i]) if node_limits else nodes_cap
        path = min(path_cap, curve.max_m, path_limits[i] if path_limits else 8)
        depth = path - 1 if count > 1 and budget > b else 0
        entry = None
        if depth == 7 and not curve.accept_rates and not curve.draft_ms_per_token:
            entry = _geometric_lut(bins, factor, share).get(curve.alpha)
        if entry is None:
            entry = _frontier(curve.alpha, curve.accept_rates, curve.draft_ms_per_token,
                              depth, factor, share)
        nodes, gains = entry
        streams.append((nodes, gains, min(count, len(nodes))))
        if gains:
            heap.append((*gains[0], i))
    heapify(heap)
    widths = [1] * b
    expected = float(b)
    max_depth = 0
    delay = 0.
    for _ in range(budget - b):
        if not heap:
            break
        negative, depth, i = heappop(heap)
        expected -= negative
        max_depth = max(max_depth, depth)
        delay = max(delay, depth * curves[i].draft_ms_per_token)
        widths[i] += 1
        _, gains, count = streams[i]
        if widths[i] < count:
            heappush(heap, (*gains[widths[i] - 1], i))
    selected = tuple(s[0][:w] for s, w in zip(streams, widths))
    return RaggedTreePlan(tuple(widths), selected, expected, max_depth, delay, sum(widths), budget)


def allocate_ragged_trees(
    curves: Sequence[SpecCurve], row_budget: int, *, max_nodes_per_stream=16,
    max_path_len=8, max_depth_cap=None, allow_branching=True, branching_factor=2,
    sibling_share=.25, lut_bins=101, max_nodes_by_stream=None, max_path_by_stream=None,
) -> RaggedTreePlan:
    """Maximize expected output under a pooled row budget, including all roots."""
    # Validate before the cache lookup: even a typed cache compares nested
    # tuples such as (True,), (1.0,) and (1,) as equal.
    curves = tuple(curves)
    if not curves or type(row_budget) is not int or row_budget < len(curves):
        raise ValueError("row budget must cover at least one stream and all roots")
    nodes = None if max_nodes_by_stream is None else tuple(max_nodes_by_stream)
    paths = None if max_path_by_stream is None else tuple(max_path_by_stream)
    for limits in (nodes, paths):
        if limits is not None and (len(limits) != len(curves) or any(type(n) is not int or n < 1 for n in limits)):
            raise ValueError("each stream needs a positive limit including its root")
    if any(type(n) is not int or n < 1 for n in
           (max_nodes_per_stream, max_path_len, branching_factor, lut_bins)) or lut_bins < 2:
        raise ValueError("expected positive caps, positive branching factor and at least two bins")
    if not 0. <= sibling_share <= 1.:
        raise ValueError("sibling share must be in [0, 1]")
    if max_depth_cap is not None:
        if type(max_depth_cap) is not int or max_depth_cap < 0:
            raise ValueError("depth cap must be a nonnegative integer")
        max_path_len = min(max_path_len, max_depth_cap + 1)
    return _allocate(curves, row_budget, min(16, max_nodes_per_stream),
                     min(8, max_path_len), branching_factor if allow_branching else 1,
                     sibling_share, lut_bins, nodes, paths)


@dataclass(frozen=True, slots=True)
class RaggedPriceTable:
    """Read-only physical prices, sorted by increasing batch, rows and context."""
    _groups: Mapping[tuple[str, bool], tuple[RaggedPricePoint, ...]]

    @classmethod
    def from_points(cls, points: Iterable[RaggedPricePoint]) -> RaggedPriceTable:
        groups = {}
        for p in points:
            if (not p.model_id or type(p.shared_prefix) is not bool or type(p.fits_ram) is not bool
                    or any(type(n) is not int or n < 1 for n in (p.batch_size, p.row_budget, p.ctx_bucket))
                    or p.batch_size > p.row_budget or not 0 < p.wall_ms < inf
                    or not 0 <= p.gpu_ms < inf or not 0 <= p.dram_bytes < inf):
                raise ValueError("invalid ragged price")
            key = p.batch_size, p.row_budget, p.ctx_bucket
            groups.setdefault((p.model_id, p.shared_prefix), {})[key] = p
        return cls(MappingProxyType({k: tuple(g[i] for i in sorted(g)) for k, g in groups.items()}))

    def lookup(self, model_id: str, batch_size: int, row_budget: int, ctx_len: int, *,
               shared_prefix: bool = False) -> RaggedPricePoint:
        """Round up to a covering point. Never clamp an out-of-grid request."""
        if (type(batch_size) is not int or type(row_budget) is not int or type(ctx_len) is not int
                or batch_size < 1 or row_budget < batch_size or ctx_len < 0):
            raise ValueError("invalid ragged shape")
        for p in self._groups.get((model_id, shared_prefix), ()):
            if p.batch_size >= batch_size and p.row_budget >= row_budget and p.ctx_bucket >= ctx_len:
                return p
        raise ValueError("no covering ragged price")


def build_ragged_price_table(
    target, model_spec: ModelSpec, *, runtime="auto", batch_sizes=(1, 2, 4, 8, 16, 32),
    row_budgets=(16, 32, 64, 128, 256), ctx_buckets=(1024, 4096, 16384, 32768),
) -> RaggedPriceTable:
    """Offline rectangular upper envelope for pooled rows, including root-only tapes.

    Bind the physical shape before whole-model simulation. No static bucket
    registry or speculative draft work enters the verifier price. Without an
    explicit prefix length use private KV costs for both modes. Overlays may
    supply distinct measured shared-prefix prices.
    """
    profile = resolve_profile(target)
    sim = SelkieSim(profile, runtime=runtime)
    bandwidth = sim.profile.dram_read_gbs * 1e6
    points = []
    for b in batch_sizes:
        for rows in sorted({b, *(r for r in row_budgets if r >= b)}):
            width = ceil(rows / b)
            spec = _deployment_shape(model_spec, b, width)
            for ctx in sorted({min(c, spec.max_len) for c in ctx_buckets}):
                report = simulate_model(spec, profile, m=width, ctx=ctx, runtime=runtime,
                                        use_calibrated_draft=False)
                # Estimate a single sweep plus history, bounded by physically
                # readable traffic (e.g. sparse experts and sliding windows).
                dram = min(report.weight_bytes + report.state_bytes,
                           report.gpu_ms_per_round * bandwidth)
                for shared in (False, True):
                    points.append(RaggedPricePoint(
                        spec.name, b, rows, ctx, shared, report.gpu_ms_per_round,
                        report.wall_ms_per_round, float(dram), report.fits_ram))
    return RaggedPriceTable.from_points(points)


def _ready(job, now):
    return (job.active and not job.prefill_rem and job.arrival_ms <= now
            and job.generated < job.gen_target and job.available_tokens(now) > 0)


def _prices(jobs, table):
    model = jobs[0].model_id
    if any(j.model_id != model for j in jobs):
        raise ValueError("a verification batch must share a model")
    private = table._groups.get((model, False), ())
    prefix = jobs[0].shared_prefix_len
    if prefix and all(j.shared_prefix_len == prefix for j in jobs):
        return table._groups.get((model, True), ()) + private
    return private


def _path_caps(jobs, ctx, now, depth):
    return tuple(min(8, depth + 1, j.spec_curve.max_m, j.available_tokens(now),
                     j.gen_target - j.generated, ctx - j.ctx_len) for j in jobs)


@lru_cache(maxsize=1024, typed=True)
def _options(curves, caps, budget, branching, uniform, base_ms=1.):
    b = len(curves)
    paths = [(1,) * b]
    if uniform:
        paths.extend((m,) * b for m in range(2, min(min(caps), budget // b) + 1))
    elif budget == b + 1:
        # Exactly one first edge can win. Compare scalar rates at the
        # actual verifier + commit cost before building any width vector.
        best_score = None
        winner = None
        for i, (curve, cap) in enumerate(zip(curves, caps)):
            if min(cap, curve.max_m) < 2:
                continue
            gain = curve.accept_rates[0] if curve.accept_rates else curve.alpha
            if gain:
                delay = curve.draft_ms_per_token
                score = ((b + gain) / (base_ms + delay), -delay)
                if best_score is None or score > best_score:
                    best_score, winner = score, i
        if winner is not None:
            limits = [1] * b
            limits[winner] = 2
            paths.append(tuple(limits))
    elif budget > b:
        extra = budget - b
        events = []
        for i, (curve, cap) in enumerate(zip(curves, caps)):
            mass = 1.
            for d in range(1, min(cap, curve.max_m, extra + 1, 8)):
                mass *= curve.accept_rates[d - 1] if d <= len(curve.accept_rates) else curve.alpha
                if not mass:
                    break
                events.append((d * curve.draft_ms_per_token, i, d, mass))
        # Each primary path bounds every sibling at the same depth. Once
        # enough primary edges fit, their kth largest gain is a lower bound
        # on the last selected gain, even when branching is enabled.
        best_edges = []
        limits = [1] * b
        for _, group in groupby(sorted(events), key=lambda event: event[0]):
            improves = False
            for _, i, d, mass in group:
                limits[i] = d + 1
                if len(best_edges) < extra:
                    heappush(best_edges, mass)
                    improves = True
                elif mass > best_edges[0]:
                    heappushpop(best_edges, mass)
                    improves = True
            if improves:
                paths.append(tuple(limits))
    return tuple(allocate_ragged_trees(curves, budget, allow_branching=branching,
                                       max_path_by_stream=path) for path in paths)


def _choose_plan(jobs, table, budgets, now, commit_ms, branching, depth, *, uniform=False):
    b = len(jobs)
    curves = tuple(j.spec_curve for j in jobs)
    best = None
    best_time = inf
    # Every change in context price or parallel draft latency defines a
    # separate constrained problem. Keep shallower siblings eligible in each.
    candidates = {}
    limits = {}
    for p in _prices(jobs, table):
        if p.batch_size < b or not p.fits_ram:
            continue
        if p.ctx_bucket not in limits:
            limits[p.ctx_bucket] = _path_caps(jobs, p.ctx_bucket, now, depth)
        caps = limits[p.ctx_bucket]
        if min(caps) < 1:
            continue
        # At fixed latency an extra available row cannot reduce gain.
        budget = max((r for r in budgets if b < r <= p.row_budget), default=b)
        key = caps, budget
        if key not in candidates or p.wall_ms < candidates[key].wall_ms:
            candidates[key] = p
    for (caps, budget), p in candidates.items():
        for plan in _options(curves, caps, budget, branching, uniform, p.wall_ms + commit_ms):
            elapsed = p.wall_ms + plan.draft_ms + commit_ms
            gain = plan.expected_tokens * best_time
            incumbent = best[0].expected_tokens * elapsed if best else 0.
            if gain > incumbent or (gain == incumbent and plan.m_eff < best[0].m_eff):
                best = replace(plan, bucket_rows=p.row_budget), p
                best_time = elapsed
    if best is None:
        return (), None, None
    return jobs, *best


def select_ragged_spec_plan(
    jobs: Sequence[Job], price_table: RaggedPriceTable, *, row_budgets=(16, 32, 64),
    now_ms=0., commit_ms=0., jitter_ms=2., allow_branching=True, max_depth_cap=None,
    allow_extrapolation=False,
) -> tuple[tuple[Job, ...], RaggedTreePlan | None, RaggedPricePoint | None]:
    """Optimize gain per wall time for one ready cohort.

    Jitter belongs to EDF admission. Even diagnostic extrapolation permission
    cannot make a missing, undersized or nonresident point dispatchable.
    """
    ready = tuple(j for j in jobs if _ready(j, now_ms)
                  and any(p.ctx_bucket > j.ctx_len and p.fits_ram for p in _prices((j,), price_table)))
    if not ready:
        return (), None, None
    depth = 7 if max_depth_cap is None else max_depth_cap
    if type(depth) is not int or depth < 0 or not 0 <= commit_ms < inf or not 0 <= jitter_ms < inf:
        raise ValueError("invalid depth or dispatch time")
    return _choose_plan(ready, price_table, tuple(row_budgets), now_ms, commit_ms, allow_branching, depth)


@dataclass(frozen=True, slots=True)
class _Time:
    """Bounds in ns. An exact timestamp or duration has equal endpoints."""
    early: Fraction
    late: Fraction

    def __add__(self, other):
        return _Time(self.early + other.early, self.late + other.late)

    def display_ms(self):
        # Job also accepts integer ms. Preserve an exact whole-ms clock even
        # without a separate ledger when a float would lose ns resolution.
        ms = (self.early + self.late) / 2_000_000
        if self.early == self.late and ms.denominator == 1 and ulp(float(ms)) >= 1e-6:
            return int(ms)
        return float(ms)


def _bounds(ms):
    # Convert every input before arithmetic. For a float too coarse to keep
    # adjacent ns distinct, cover both the initial integer-to-float rounding
    # and conversion to ms. Costs use the upper end, deadlines the lower.
    if isinstance(ms, float) and ulp(ms) >= 1e-6:
        center = Fraction.from_float(ms) * 1_000_000
        early = center - Fraction(ms - nextafter(ms, -inf)) * 500_000
        late = center + Fraction(ulp(ms)) * 500_000
        # An integer ns count divided by a floating scale can round once
        # before the division. At and above 2**53 ns include that half-ulp.
        if late >= 1 << 53:
            radius = 1 << (int(late).bit_length() - 54)
            early -= radius
            late += radius
        return _Time(early, late)
    value = (ms if isinstance(ms, Fraction) else Fraction(str(ms))) * 1_000_000
    return _Time(value, value)


def _timestamp(now_ms, now_ns):
    if (now_ms is None) == (now_ns is None):
        raise ValueError("supply exactly one timestamp")
    if now_ns is not None:
        if type(now_ns) is not int or not 0 <= now_ns < 1 << 64:
            raise ValueError("expected a uint64 timestamp")
        return _Time(Fraction(now_ns), Fraction(now_ns))
    if isinstance(now_ms, _Time):
        return now_ms  # replay keeps both endpoints across consecutive steps
    if not 0 <= now_ms < inf:
        raise ValueError("invalid clock")
    return _bounds(now_ms)


@dataclass(frozen=True, slots=True)
class RealizedCreditClock:
    """Immutable receipt times in a caller-owned per-episode mapping."""
    generated: int
    first: _Time | None
    last: _Time
    drain: _Time


def _read_clock(job, credit_clocks):
    clock = credit_clocks.get(job.job_id) if credit_clocks else None
    if (clock is not None and clock.generated == job.generated
            and clock.first is not None and clock.first.display_ms() == job.first_token_ms
            and clock.last.display_ms() == job.last_step_ms
            and clock.drain.display_ms() == job.client_drain_ms):
        return clock
    return RealizedCreditClock(job.generated,
                               None if job.first_token_ms is None else _bounds(job.first_token_ms),
                               _bounds(job.last_step_ms), _bounds(job.client_drain_ms))


def _record_credit(job, stamp, count, credit_clocks):
    """Project the same monotone drain update at both time bounds."""
    old = _read_clock(job, credit_clocks)
    rate = job.sla.target_tok_s
    pace = 1_000_000_000 / Fraction(str(rate)) if rate else 0
    slots = int(job.sla.max_credit_tokens)

    def drain(now, previous):
        if not rate:
            return now
        due = previous + pace if previous or job.generated else now
        return min(now + slots * pace, max(now, due) + (count - 1) * pace)

    # The fairness clock must see the old generated count.
    reported = stamp.display_ms()
    fairness.update_token_credit(job, reported, count)
    if count:
        delivery = _Time(drain(stamp.early, old.drain.early), drain(stamp.late, old.drain.late))
        job.generated += count
        if job.first_token_ms is None:
            job.first_token_ms = reported
        job.last_step_ms = reported
        job.client_drain_ms = delivery.display_ms()
        if credit_clocks is not None:
            credit_clocks[job.job_id] = RealizedCreditClock(
                job.generated, old.first or stamp, stamp, delivery)


def update_realized_credit(
    job: Job, now_ms: float | Fraction | None = None, accepted_emitted: int | None = None, *,
    now_ns: int | None = None, credit_clocks: MutableMapping[str, RealizedCreditClock] | None = None,
) -> None:
    """Record a receipt. Pass the same per-episode credit_clocks dictionary to
    admission and subsequent updates to preserve exact sub-ms timestamps.
    """
    if type(accepted_emitted) is not int or accepted_emitted < 0:
        raise ValueError("expected a nonnegative emitted count")
    count = 0 if job.prefill_rem else accepted_emitted
    if count > job.gen_target - job.generated:
        raise ValueError("receipt exceeds remaining generation")
    _record_credit(job, _timestamp(now_ms, now_ns), count, credit_clocks)


def realized_credit_slack_ms(job: Job, now_ms: float, *, itl_margin_frac=.40, jitter_ms=2.) -> float:
    """Approximate time to the tighter delivery or stall deadline, for ranking only."""
    delivery = fairness.interactive_slack_ms(job, now_ms, itl_margin_frac=itl_margin_frac)
    # next_ready_ms includes the arrival time and any wait for client credit.
    stall = max(job.next_ready_ms, job.last_step_ms) + job.sla.max_stall_ms - now_ms
    return min(delivery, stall) - jitter_ms


@dataclass(frozen=True, slots=True)
class _Window:
    ready_ns: Fraction
    deadline_ns: Fraction
    first_ns: Fraction | None
    committed: int
    rate: Fraction | int

    def funds(self, end_ns):
        if end_ns > self.deadline_ns:
            return False
        if self.first_ns is None or not self.rate:
            return True
        return _covers_cost(self.committed, self.rate, end_ns - self.first_ns)


def _window(job, margin, credit_clocks):
    """Use latest readiness for dispatch and earliest deadlines for funding."""
    sla = job.sla
    clock = _read_clock(job, credit_clocks)
    ready = _bounds(job.arrival_ms)
    first = clock.first.early if clock.first is not None else None
    rate = Fraction(str(sla.target_tok_s)) if sla.tier == "interactive" else 0
    delivery = inf
    if sla.tier == "interactive":
        if first is None:
            delivery = ready.early + _bounds(sla.ttft_cap_ms).early
        else:
            drain = clock.drain
            delivery = max(first, drain.early) + _bounds(sla.p99_itl_cap_ms).early * margin
            if rate and not job.prefill_rem:
                offset = (1 - int(sla.max_credit_tokens)) * 1_000_000_000 / rate
                ready = _Time(max(ready.early, drain.early + offset),
                              max(ready.late, drain.late + offset))
    stall = max(ready.early, clock.last.early) + _bounds(sla.max_stall_ms).early
    # A resumed stream cannot run before its last recorded receipt.
    release = max(ready.late, clock.last.late, clock.first.late if clock.first else 0)
    return _Window(release, min(delivery, stall), first, job.generated, rate)


def admit_microburst_cohort(
    candidates: Sequence[Job], step_ms_fn: Callable[[tuple[Job, ...]], float], *,
    now_ms: float | Fraction | None = None, now_ns: int | None = None, jitter_ms=2., switch_ms=0.,
    max_batch=16, itl_margin_frac=.40, allow_zero_emit=False, previous_model=None,
    commit_ms=0., draft_ms=0., credit_clocks: Mapping[str, RealizedCreditClock] | None = None,
) -> tuple[Job, ...]:
    """Try EDF prefixes and reserve a full recovery pass for everyone.

    Supply exactly one clock. Use now_ns for exact long-running timestamps.
    Pass the same credit_clocks used to record receipts. Where adjacent ns
    alias in float clocks, bound both readiness and completion conservatively.
    Float slack only orders candidates. Draft work is charged once, commit
    on each pass, and switches on each change of model.
    """
    if (type(max_batch) is not int or max_batch < 1 or not 0 <= jitter_ms < inf
            or not 0 <= switch_ms < inf or not 0 <= itl_margin_frac < inf
            or not 0 <= commit_ms < inf or not 0 <= draft_ms < inf):
        raise ValueError("invalid batch or reserve")
    now = _timestamp(now_ms, now_ns)
    overhead = _bounds(jitter_ms) + _bounds(commit_ms)
    switch = _bounds(switch_ms)
    margin = Fraction(str(itl_margin_frac))

    def deadline(j):
        return realized_credit_slack_ms(j, 0., itl_margin_frac=itl_margin_frac, jitter_ms=0.)

    def duration(batch):
        try:
            value = step_ms_fn(batch)
        except TypeError:
            value = step_ms_fn(len(batch))
        return _bounds(value) + overhead if 0 < value < inf else None

    active = sorted((j for j in candidates if j.active and _bounds(j.arrival_ms).early <= now.late
                     and j.generated < j.gen_target), key=deadline)
    windows = {j.job_id: _window(j, margin, credit_clocks) for j in active}
    if len(windows) != len(active):
        raise ValueError("duplicate active stream")
    ready = [j for j in active if not j.prefill_rem
             and windows[j.job_id].ready_ns <= now.early]
    if not ready:
        return ()
    model = ready[0].model_id
    start = now + _bounds(draft_ms)
    if previous_model is not None and model != previous_model:
        start += switch
    same = tuple(j for j in ready if j.model_id == model)[:max_batch]
    for size in range(len(same), 0, -1):
        batch = same[:size]
        step = duration(batch)
        if step is None:
            continue
        receipt = start + step
        end = receipt.late
        if not all(windows[j.job_id].funds(end) for j in batch):
            continue
        members = {j.job_id for j in batch}
        recovery = []
        for j in active:
            window = windows[j.job_id]
            if j.job_id in members and not allow_zero_emit:
                # Only the root is guaranteed. Never mutate the live client.
                if j.generated + 1 >= j.gen_target:
                    continue
                j = replace(j, ctx_len=j.ctx_len + 1)
                projected = {j.job_id: _read_clock(j, credit_clocks)}
                _record_credit(j, receipt, 1, projected)
                window = _window(j, margin, projected)
            recovery.append((j, window))
        recovery.sort(key=lambda pair: deadline(pair[0]))
        previous = model
        i = 0
        while i < len(recovery):
            first = recovery[i][0]
            stop = i + 1
            while (stop < min(i + max_batch, len(recovery))
                   and recovery[stop][0].model_id == first.model_id):
                stop += 1
            group, reserves = zip(*recovery[i:stop])
            end = max(end, max(w.ready_ns for w in reserves))
            step = duration(group)
            if step is None:
                break
            end += step.late + (switch.late if first.model_id != previous else 0)
            if not all(w.funds(end) for w in reserves):
                break
            previous = first.model_id
            i = stop
        else:
            return batch
    return ()


_REACTIVE = "reactive_m1"
_NO_CREDIT = "uniform_bucket_no_credit"
_UNIFORM = "realized_credit_uniform"
_KKT = "realized_credit_kkt"


def _sample_path(nodes, rng):
    """At each parent draw once across disjoint outcomes and the rejection tail."""
    current = nodes[0]
    while True:
        draw = rng.random()
        for child in nodes:
            if child.parent_id == current.node_id:
                draw -= child.prob
                if draw < 0:
                    current = child
                    break
        else:
            return current.depth + 1


def _root_ms(group, table):
    ctx = max(j.ctx_len for j in group) + 1
    return min((p.wall_ms for p in _prices(group, table)
                if p.fits_ram and p.batch_size >= len(group) and p.ctx_bucket >= ctx), default=inf)


def is_ragged_plan_funded(
    candidates: Sequence[Job], cohort: Sequence[Job], plan: RaggedTreePlan,
    price: RaggedPricePoint, price_table: RaggedPriceTable, *,
    now_ms=None, now_ns=None, commit_ms=0., switch_ms=0., previous_model=None,
    jitter_ms=2., itl_margin_frac=.40, credit_clocks=None,
) -> bool:
    """Recheck the selected verifier price, draft and overheads against all clients.

    Recovery uses the cheapest resident root pass at each projected context.
    A smaller EDF prefix cannot authorize the proposed cohort.
    """
    cohort = tuple(cohort)
    if (not cohort or len(plan.stream_widths) != len(cohort) or not price.fits_ram
            or price.batch_size < len(cohort) or price.row_budget < max(plan.m_eff, plan.bucket_rows)
            or any(j.ctx_len >= price.ctx_bucket for j in cohort)
            or price not in _prices(cohort, price_table)):
        return False

    def wall(group):
        return price.wall_ms if group == cohort else _root_ms(group, price_table)

    return admit_microburst_cohort(
        candidates, wall, now_ms=now_ms, now_ns=now_ns, max_batch=len(cohort),
        draft_ms=plan.draft_ms, commit_ms=commit_ms, switch_ms=switch_ms,
        previous_model=previous_model, jitter_ms=jitter_ms, itl_margin_frac=itl_margin_frac,
        credit_clocks=credit_clocks) == cohort


def replay_credit_serving(
    streams: Sequence[Job], price_table: RaggedPriceTable, *, policy: str,
    duration_ms=10000., row_budgets=(16, 32, 64), jitter_ms=2., max_credit_tokens=8,
    seed=0, commit_ms=0., switch_ms=0., credit_clocks=None,
) -> ReplayMetrics:
    """Replay decode-ready streams on copies, counting completions by the horizon.

    The no-credit control may build an unbounded backlog. A separate FIFO
    delivery clock keeps that excess out of client throughput. Credit-aware
    policies reserve recovery time and use one urgent root if overloaded.
    """
    if policy not in (_REACTIVE, _NO_CREDIT, _UNIFORM, _KKT):
        raise ValueError("unknown credit replay policy")
    if (not 0 < duration_ms < inf or not 0 <= jitter_ms < inf or max_credit_tokens < 0
            or not 0 <= commit_ms < inf or not 0 <= switch_ms < inf):
        raise ValueError("invalid replay duration, jitter or credit")
    rng = Random(seed)
    budgets = tuple(row_budgets)
    jobs = []
    all_jobs = []
    clocks = {}
    receipts = dict(credit_clocks or {})
    for stream in streams:
        if stream.job_id in clocks:
            raise ValueError("duplicate replay stream")
        sla = stream.sla
        slots = min(max_credit_tokens, sla.max_credit_tokens)
        if policy == _REACTIVE:
            slots = 0
        init_prev = stream.client_drain_ms if stream.generated else None
        clocks[stream.job_id] = (sla.pace_ms, init_prev, init_prev, 0)
        if policy == _NO_CREDIT:
            sla = replace(sla, target_tok_s=0.)
        copy = replace(stream, sla=replace(sla, max_credit_tokens=slots))
        jobs.append(copy)
        all_jobs.append(copy)

    # Keep a rational sum for admission and the horizon. Job and ranking APIs
    # continue to receive their ordinary millisecond clocks.
    horizon = _bounds(duration_ms).early
    clock = _bounds(0)
    previous_model = None
    now = 0.
    produced = delivered = misses = rounds = cohort_count = row_count = 0
    intervals = []
    expected = 0.
    while clock.late < horizon:
        # Unpriceable streams stay in all_jobs for the single horizon check.
        jobs = [j for j in jobs if j.active and j.generated < j.gen_target
                and not j.prefill_rem and isfinite(_root_ms((j,), price_table))]
        if not jobs:
            break
        ready = [j for j in jobs if _ready(j, now)
                 and _window(j, 0, receipts).ready_ns <= clock.early]
        if not ready:
            # Honour both the bounded client clock and the planner's float
            # readiness check when waking a sleeping client.
            wake = min((max(_window(j, 0, receipts).ready_ns, _bounds(j.next_ready_ms).late)
                        for j in jobs if isfinite(j.next_ready_ms)), default=inf)
            if wake >= horizon:
                break
            wake = max(wake, clock.late)
            clock = _Time(wake, wake)
            now = clock.display_ms()
            continue
        ready.sort(key=lambda j: realized_credit_slack_ms(j, now, jitter_ms=jitter_ms))
        model = ready[0].model_id
        cohort = tuple(j for j in ready if j.model_id == model)
        while not isfinite(_root_ms(cohort, price_table)):
            cohort = cohort[:-1]
        reactive = policy == _REACTIVE
        timing = dict(now_ms=clock, jitter_ms=jitter_ms, commit_ms=commit_ms,
                      switch_ms=switch_ms, previous_model=previous_model, credit_clocks=receipts)
        if policy in (_UNIFORM, _KKT):
            admitted = admit_microburst_cohort(
                jobs, lambda group: _root_ms(group, price_table), max_batch=len(cohort), **timing)
            if admitted and all(j in ready for j in admitted):
                cohort = admitted
            else:
                cohort, reactive = cohort[:1], True
        model = cohort[0].model_id
        switch = switch_ms if previous_model is not None and model != previous_model else 0
        _, plan, price = _choose_plan(cohort, price_table, () if reactive else budgets,
                                      now, commit_ms + switch, policy == _KKT, 7,
                                      uniform=policy != _KKT)
        if (not reactive and policy != _NO_CREDIT
                and not is_ragged_plan_funded(jobs, cohort, plan, price, price_table, **timing)):
            # The initial admission already reserved this root-only pass.
            _, plan, price = _choose_plan(cohort, price_table, (), now, commit_ms + switch, False, 0)
        clock += _bounds(price.wall_ms) + _bounds(plan.draft_ms) + _bounds(commit_ms) + _bounds(switch)
        if clock.late > horizon:
            break
        previous_model = model
        now = float(clock.late / 1_000_000)
        rounds += 1
        cohort_count += len(cohort)
        row_count += plan.m_eff
        expected += plan.expected_tokens
        for j, nodes in zip(cohort, plan.nodes_by_stream):
            count = _sample_path(nodes, rng)
            produced += count
            _record_credit(j, clock, count, receipts)
            j.ctx_len += count
            pace, previous, last_deliv, buffered = clocks[j.job_id]
            for _ in range(count):
                stamp = now if previous is None or pace == inf else max(now, previous + pace)
                if stamp <= duration_ms:
                    delivered += 1
                    if last_deliv is not None:
                        intervals.append(stamp - last_deliv)
                    if j.sla.tier == "interactive":
                        due = (j.arrival_ms + j.sla.ttft_cap_ms if last_deliv is None
                               else last_deliv + j.sla.p99_itl_cap_ms)
                        misses += stamp > due
                    last_deliv = stamp
                else:
                    buffered += 1
                previous = stamp
            clocks[j.job_id] = pace, previous, last_deliv, buffered

    intervals.sort()
    # Count expired interactive deadlines for streams awaiting delivery or with buffered tokens at horizon.
    for j in all_jobs:
        if j.active and j.sla.tier == "interactive" and (j.generated < j.gen_target or clocks[j.job_id][3] > 0):
            _, _, last_deliv, _ = clocks[j.job_id]
            due = (j.arrival_ms + j.sla.ttft_cap_ms if last_deliv is None
                   else last_deliv + j.sla.p99_itl_cap_ms)
            if duration_ms > due:
                misses += 1
    seconds = duration_ms / 1000.
    return ReplayMetrics(
        policy, produced / seconds, delivered / seconds, produced, delivered, produced - delivered,
        rounds, cohort_count / max(1, rounds), row_count / max(1, rounds),
        expected / max(1, cohort_count), misses,
        intervals[ceil(.50 * len(intervals)) - 1] if intervals else 0.,
        intervals[ceil(.99 * len(intervals)) - 1] if intervals else 0.,
        intervals[-1] if intervals else 0.,
    )
