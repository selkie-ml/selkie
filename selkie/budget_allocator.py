"""Deadline-aware multiple-choice allocation, offline hulls and episode-local slack."""
from __future__ import annotations

import heapq
import math
import time
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import groupby
from typing import Literal

import numpy as np

from .quality_budget import (
    AllocationCertificate, KVSupernodeQ, PairwiseQ, QualityBudget, RelaxationOption,
    SensitivityProfile, compute_proof_replay_digest, evaluate_factored_budget,
    sqrt_upper_fraction, verify_allocation_certificate,
)


_ZERO = Fraction(0)


def _positive_int(x, minimum=1):
    if type(x) is not int or x < minimum:
        raise ValueError(f"expected integer >= {minimum}")


def _nonnegative(x):
    if type(x) not in (float, int) or not math.isfinite(x) or x < 0:
        raise ValueError("expected a finite nonnegative number")


@dataclass(frozen=True, slots=True)
class AllocatorConfig:
    deadline_ms: float = 5.0
    reserve_replay_ms: float = 0.5
    eta_min: float = 0.0
    num_hull_budgets: int = 16
    max_bb_nodes: int = 2048
    dual_grid_points: int = 17

    def __post_init__(self):
        for value in (self.deadline_ms, self.reserve_replay_ms, self.eta_min):
            _nonnegative(value)
        _positive_int(self.num_hull_budgets, 2)
        _positive_int(self.max_bb_nodes, 0)
        _positive_int(self.dual_grid_points)


def _freeze_options(site_options):
    """Snapshot flat options or nested menus, including one-shot generators."""
    if isinstance(site_options, Mapping):
        flat = []
        for site, menu in site_options.items():
            _positive_int(site, 0)
            start = len(flat)
            for o in menu:
                if type(o) is not RelaxationOption or o.stat.site != site:
                    raise ValueError("invalid site menu")
                flat.append(o)
            if len(flat) == start:
                raise ValueError("empty site menu")
        return tuple(flat)
    items = tuple(site_options)
    if all(type(item) is RelaxationOption for item in items):
        return items
    return tuple(o for item in items for o in ((item,) if type(item) is RelaxationOption else item))


def _groups(profile, site_options, budget, stop_ns):
    """Validate once and retain the cheapest exact bypass even on timeout."""
    # A complete menu in profile order already has unique, ordered variants.
    ordered = len(site_options) == len(profile.stats) and all(
        type(o) is RelaxationOption and o.stat is s for o, s in zip(site_options, profile.stats))
    if not ordered:
        stats = {(s.site, s.variant): s for s in profile.stats}
        if any(type(o) is not RelaxationOption for o in site_options):
            raise ValueError("invalid option")
        if {o.stat.site for o in site_options} != {s.site for s in profile.stats}:
            raise ValueError("expected one menu per profiled site")
        site_options = sorted(site_options, key=lambda o: (o.stat.site, o.stat.variant))
    options, groups, anchors, cheapest = [], [], [], []
    timed_out = budget.mode == "exact"
    for site, menu in groupby(site_options, key=lambda o: o.stat.site):
        timed_out = timed_out or time.perf_counter_ns() >= stop_ns
        start = len(options)
        previous = -1
        anchor = fastest = None
        for o in menu:
            if not ordered:
                if o.stat.variant == previous or stats.get((site, o.stat.variant)) != o.stat:
                    raise ValueError("duplicate variant or option differs from profile")
                previous = o.stat.variant
            if not o.is_exact and (budget.mode == "exact" or o.stat.soundness_tier > budget.max_tier):
                continue
            i = len(options)
            if anchor is None or (o.is_exact and not options[anchor].is_exact) or (
                    o.is_exact == options[anchor].is_exact and o.latency_ms < options[anchor].latency_ms):
                anchor = i
            if not timed_out and (fastest is None or o.latency_ms < options[fastest].latency_ms):
                fastest = i
            options.append(o)
        if anchor is None:
            raise ValueError("no eligible option")
        anchors.append(anchor)
        if not timed_out:
            groups.append(range(start, len(options)))
            cheapest.append(fastest)
    return options, groups, tuple(anchors), None if timed_out else cheapest


def _hull(group, damage, cost, expired):
    """Lower convex cost envelope, equivalently upper concave savings."""
    vertices = []
    for i in sorted(group, key=lambda i: (damage[i], cost[i])):
        if expired():
            raise _SearchExpired
        if vertices and cost[i] >= cost[vertices[-1]]:
            continue
        while len(vertices) >= 2:
            a, b = vertices[-2:]
            if (cost[a] - cost[b]) * (damage[i] - damage[b]) > (
                    cost[b] - cost[i]) * (damage[b] - damage[a]):
                break
            vertices.pop()
        vertices.append(i)
    return vertices


def _merge_hulls(groups, damage, cost, capacity, threshold, expired):
    """Solve a scalar relaxation. Only full edges enter the proposed plan.

    At the fractional edge slope lambda the adjacent vertices tie for the
    minimum of cost + lambda * damage in that block. All other blocks are
    at minimizers too, so the interpolated cost equals the Lagrangian dual.
    """
    plan, heap = [], []
    for site, group in enumerate(groups):
        if expired():
            return None
        vertices = _hull(group, damage, cost, expired)
        plan.append(vertices[0])
        if len(vertices) > 1:
            i, j = vertices[:2]
            slope = (cost[i] - cost[j]) / (damage[j] - damage[i])
            heap.append((-slope, site, 1, vertices))
    heapq.heapify(heap)
    capacity -= sum(damage[i] for i in plan)
    if capacity < 0:
        return None
    bound = sum(cost[i] for i in plan)
    while heap:
        if expired():
            return None
        neg, site, pos, vertices = heapq.heappop(heap)
        i, j = vertices[pos - 1:pos + 1]
        width = damage[j] - damage[i]
        if capacity < width:
            return bound + neg * capacity, plan, cost[i] - cost[j]
        # Keep the complete envelope for the dual, even for pruned moves.
        if -neg >= threshold:
            plan[site] = j
        capacity -= width
        bound -= cost[i] - cost[j]
        if pos + 1 < len(vertices):
            k = vertices[pos + 1]
            slope = (cost[j] - cost[k]) / (damage[k] - damage[j])
            heapq.heappush(heap, (-slope, site, pos + 1, vertices))
    return bound, plan, _ZERO


class _SearchExpired(Exception):
    """Stop before an indivisible replay would consume the remaining time."""


class _Search:
    def __init__(self, profile, menus, budget, replay, config, stop_ns):
        self.profile = profile
        self.budget = budget
        self.replay = replay
        self.config = config
        self.options, self.groups, anchors, self.cheapest = _groups(profile, menus, budget, stop_ns)
        # The configured reserve is a minimum. Even an all-exact replay has
        # linear work for checking picks, summing costs and hashing the proof.
        reserve = 2100 * len(anchors) + 300 * (len(replay["kv_supernode_q"]) + len(replay["pairwise_q"]))
        self.stop_ns = stop_ns - max(0, reserve - int(config.reserve_replay_ms * 1e6))
        self.cost = [o.latency_ms for o in self.options]
        self.exact = anchors if all(self.options[i].is_exact for i in anchors) else None
        self.exact_cost = sum(self.cost[i] for i in anchors) if self.exact else None
        self.lower = _ZERO
        self.upper = self.best = self.block_bound = None
        self.pending = 1
        self.consider(anchors, initial=True)
        if budget.mode == "exact":
            self.raise_lower(self.exact_cost)
        elif self.cheapest is not None and not self.expired():
            self.raise_lower(sum(self.cost[i] for i in self.cheapest))

    def raise_lower(self, bound):
        # The feasible set is the union of the relaxed problem and bypass.
        if self.exact_cost is not None:
            bound = min(bound, self.exact_cost)
        self.lower = max(self.lower, bound)

    def expired(self):
        return time.perf_counter_ns() >= self.stop_ns

    def consider(self, plan, initial=False):
        cost = self.exact_cost if plan is self.exact else sum(self.cost[i] for i in plan)
        if self.upper is not None and cost >= self.upper:
            return False
        picks = tuple(self.options[i] for i in plan)
        if not initial:
            # Avoid starting a long non-preemptible sum.
            work = sum(not o.is_exact for o in picks) * len(self.profile.slices) * 4_000
            work += 1000 * (len(self.replay["kv_supernode_q"]) + len(self.replay["pairwise_q"]))
            if time.perf_counter_ns() + work >= self.stop_ns:
                raise _SearchExpired
        result = evaluate_factored_budget(picks, self.budget, **self.replay)
        if result.feasible:
            self.best, self.upper = tuple(plan), cost
            self.picks, self.result = picks, result
            return True
        return False

    def columns(self):
        # Each column is an option. The four coordinates are exact variance,
        # coherent bias, structural margin, and non-structural deviation.
        rows = {name: [] for name in self.profile.slices}
        self.kv_members = {}
        self.safe_sites = set()
        self.safe_kv_sites = {}
        for i, o in enumerate(self.options):
            if self.expired():
                return None
            s = o.stat
            if not o.is_exact:
                if not o.canary_trippable:
                    self.safe_sites.add(s.site)
                if s.kv_supernode is not None:
                    members = self.kv_members.setdefault(s.kv_supernode, {})
                    members.setdefault(s.site, []).append(i)
                    if not o.canary_trippable:
                        self.safe_kv_sites.setdefault(s.kv_supernode, set()).add(s.site)
            metrics = dict(s.slice_metrics)
            scale, root = s.variance_scale, s.bias_scale
            for name, row in rows.items():
                m = metrics[name]
                row.append((m.variance if scale == 1 else scale * m.variance,
                            root * m.bias if s.skip_free_prenorm else m.bias,
                            m.l_inf_p95 if s.structural else _ZERO,
                            _ZERO if s.structural else m.l_inf_sd))
        return rows

    def project(self, name, row, step, separable):
        """One dual ray. Inactive slices have zero multipliers.

        With scalar price lambda from the hull, mu = lambda * wall_price.
        A uniform unit-ball support vector minorizes the non-structural norm.
        A KV charge dominates a charge on any one pair in that supernode.
        """
        budget = self.budget
        capacity = budget.kl_mbpb - self.replay["extra_remainder_mbpb"]
        u = wall_price = _ZERO
        if step:
            t = Fraction(step, self.config.dual_grid_points)
            if any(b for _, b, _, _ in row):
                u = sqrt_upper_fraction(budget.kl_mbpb) * t
            if any(h or sd for _, _, h, sd in row):
                wall_price = t / (1 - t)
        capacity += u * u + wall_price * budget.effective_e_max_linf
        incident, signed = {}, {}
        for p in self.replay["pairwise_q"]:
            if self.expired():
                return
            if p.slice_name != name:
                continue
            q = p.q_plus
            if q < 0:
                # For eligible endpoint indicators a,b and q<0,
                # q*a*b >= q*(a+b)/2. Trippable variants have indicator 0.
                if p.site_i in self.safe_sites and p.site_j in self.safe_sites:
                    for site in (p.site_i, p.site_j):
                        signed[site] = signed.get(site, _ZERO) + q / 2
            elif step:
                eta = q * t
                capacity += eta
                for site in (p.site_i, p.site_j):
                    incident[site] = incident.get(site, _ZERO) + eta
        damage = []
        support = 1 / sqrt_upper_fraction(Fraction(len(self.groups)))
        for o, (v, b, h, sd) in zip(self.options, row):
            if self.expired():
                return
            d = v + 2 * u * b + wall_price * (h + support * sd) if step else v
            if not o.is_exact:
                if incident:
                    d += incident.get(o.stat.site, _ZERO)
                if signed and not o.canary_trippable:
                    d += signed.get(o.stat.site, _ZERO)
            damage.append(d)
        for q in self.replay["kv_supernode_q"]:
            if self.expired():
                return
            members = self.kv_members.get(q.supernode, {})
            if q.slice_name != name or len(members) < 2:
                continue
            charge = q.q_plus
            if charge < 0 and len(self.safe_kv_sites.get(q.supernode, ())) >= 2:
                # A signed charge requires >=2 non-trippable members. Their
                # count divided by two majorizes that activation indicator.
                for variants in members.values():
                    for i in variants:
                        if self.expired():
                            return
                        if not self.options[i].canary_trippable:
                            damage[i] += charge / 2
            elif charge > 0 and step:
                eta = charge * t
                capacity += eta
                sites = iter(members.values())
                for variants in (next(sites), next(sites)):
                    for i in variants:
                        if self.expired():
                            return
                        damage[i] += eta
        merged = _merge_hulls(self.groups, damage, self.cost, capacity,
                              Fraction(self.config.eta_min), self.expired)
        if merged is None:
            return
        bound, plan, block = merged
        self.raise_lower(bound)
        if not self.expired():
            self.consider(plan)
        if separable and self.upper is not None and self.upper - bound <= block:
            self.block_bound = block

    def branch(self):
        """Finish small instances by integer search with suffix cost bounds."""
        groups = []
        for group in self.groups:
            if self.expired():
                return
            groups.append(sorted(group, key=self.cost.__getitem__))
        suffix = [_ZERO] * (len(groups) + 1)
        for i in reversed(range(len(groups))):
            if self.expired():
                return
            suffix[i] = suffix[i + 1] + self.cost[groups[i][0]]
        stack = [(_ZERO, ())]
        nodes = 0
        while stack and nodes < self.config.max_bb_nodes and not self.expired():
            cost, plan = stack.pop()
            nodes += 1
            n = len(plan)
            if self.upper is not None and cost + suffix[n] >= self.upper:
                continue
            if n == len(groups):
                self.consider(plan)
                if self.lower == self.upper:
                    break
            else:
                for i in reversed(groups[n]):
                    if self.expired():
                        return
                    stack.append((cost + self.cost[i], plan + (i,)))
        self.pending = len(stack)
        if not stack and self.upper is not None:
            self.raise_lower(self.upper)

    def solve(self):
        if self.cheapest is None or self.expired() or self.lower == self.upper:
            return
        if (not self.config.eta_min
                and len(self.groups) * len(self.profile.slices) * 8_000 < self.stop_ns - time.perf_counter_ns()
                and self.consider(self.cheapest)):
            return
        # Avoid allocating a full set of columns when even the first hull
        # pass is unlikely to fit. The per-loop clock checks still apply.
        setup_ns = (900 * len(self.profile.slices) * len(self.options)
                    + 1000 * (len(self.replay["kv_supernode_q"]) + len(self.replay["pairwise_q"])))
        if time.perf_counter_ns() + setup_ns >= self.stop_ns:
            return
        rows = self.columns()
        if not rows:
            return
        first = next(iter(rows.values()))
        separable = (not self.replay["kv_supernode_q"] and not self.replay["pairwise_q"]
                     and all(row == first for row in rows.values())
                     and not any(b or h or sd for _, b, h, sd in first))
        for name, row in rows.items():
            if self.expired() or self.lower == self.upper:
                return
            self.project(name, row, 0, separable)
            if separable:
                break
        # Only hull moves have a certified marginal slope. With positive
        # pruning threshold, do not reintroduce discarded options via raw
        # substitutions or unrestricted enumeration.
        if not self.config.eta_min and not self.expired() and self.lower != self.upper:
            self.substitute(rows)
        trials = 0 if separable else self.config.dual_grid_points - 1
        for trial in range(trials + 1):
            if self.expired() or self.lower == self.upper:
                return
            if trial == min(trials, len(rows)) and self.config.max_bb_nodes and not self.config.eta_min:
                self.branch()
                if self.pending == 0:
                    return
            if trial < trials:
                # Start near the midpoint so early rays exercise all prices.
                step = 1 + (trials // 2 + trial) % trials
                name = self.profile.slices[trial % len(rows)]
                self.project(name, rows[name], step, False)

    def substitute(self, rows):
        """Score all single-site substitutions together, then replay winners.

        The floating point scores only guide search. Limit dense work space
        independently of the offline profile size.
        """
        size = len(self.options)
        if (size > 256 or self.best is None or
                time.perf_counter_ns() + 40 * size * size >= self.stop_ns):
            return
        try:
            with np.errstate(over="raise", invalid="raise"):
                self._substitute(rows, size)
        except (OverflowError, FloatingPointError):
            # Arbitrary precision profiles can exceed float64 range.
            return

    def _substitute(self, rows, size):
        data = np.asarray(list(rows.values()), dtype=float)
        v, b, h, sd = data.transpose(2, 0, 1)
        linear = v + b * b
        noise = sd * sd
        matrix = 2 * b[:, :, None] * b[:, None, :]
        indices = np.arange(size)
        matrix[:, indices, indices] = 0
        active = np.array([o.stat.site if not o.is_exact else -1 for o in self.options])
        trip = np.array([o.canary_trippable for o in self.options])
        names = list(rows)
        for p in self.replay["pairwise_q"]:
            if self.expired():
                return
            if p.slice_name in rows:
                left, right = active == p.site_i, active == p.site_j
                if p.q_plus < 0:
                    left &= ~trip
                    right &= ~trip
                edges = np.outer(left, right)
                matrix[names.index(p.slice_name)] += float(p.q_plus) * (edges | edges.T)
        # Index 0 represents no membership. A substitution changes at most
        # two group counts, regardless of the number of supernodes.
        group = np.zeros(size, dtype=int)
        ids = {g: i for i, g in enumerate(self.kv_members, 1)}
        for g, members in self.kv_members.items():
            for variants in members.values():
                group[variants] = ids[g]
        positive = np.zeros((len(rows), len(ids) + 1))
        negative = np.zeros_like(positive)
        for q in self.replay["kv_supernode_q"]:
            if self.expired():
                return
            if q.slice_name in rows and q.supernode in ids:
                charges = negative if q.q_plus < 0 else positive
                charges[names.index(q.slice_name), ids[q.supernode]] += float(q.q_plus)
        owner = np.repeat(np.arange(len(self.groups)), [len(g) for g in self.groups])
        costs = np.asarray(self.cost, dtype=float)
        limit = float(self.budget.kl_mbpb - self.replay["extra_remainder_mbpb"])
        wall = float(self.budget.effective_e_max_linf)
        while not self.expired():
            chosen = np.asarray(self.best)
            old = chosen[owner]
            # For delta = e_new - e_old, the half-quadratic term is -Q[new,old].
            qx = matrix[:, :, chosen].sum(axis=2)
            base = (linear[:, chosen] + .5 * qx[:, chosen]).sum(axis=1, keepdims=True)
            kl = (base + linear - linear[:, old] + qx - qx[:, old]
                  - matrix[:, indices, old])
            if ids:
                count = np.bincount(group[chosen], minlength=len(ids) + 1)
                trips = np.bincount(group[chosen[trip[chosen]]], minlength=len(ids) + 1)

                def charge(g, n, blocked):
                    return (positive[:, g] + negative[:, g] * (blocked == 0)) * (n >= 2)

                base_q = charge(slice(None), count, trips)
                prev = group[old]
                same = (group == prev).astype(int)
                kl += base_q.sum(axis=1, keepdims=True)
                kl += charge(prev, count[prev] - 1, trips[prev] - trip[old]) - base_q[:, prev]
                n = count[group] - same
                blocked = trips[group] - same * trip[old]
                kl += charge(group, n + 1, blocked + trip) - charge(group, n, blocked)
            structure = h[:, chosen].sum(axis=1, keepdims=True) + h - h[:, old]
            variance = noise[:, chosen].sum(axis=1, keepdims=True) + noise - noise[:, old]
            margin = structure + np.sqrt(np.maximum(0, variance))
            ok = np.all((kl <= limit) & (margin <= wall), axis=0)
            saving = costs[old] - costs
            order = np.argsort(-np.where(ok, saving, 0), kind="stable")
            for i in order:
                if self.expired() or not ok[i] or saving[i] <= 0:
                    return
                plan = list(self.best)
                plan[owner[i]] = int(i)
                if self.consider(plan):
                    break
            else:
                return

    def certificate(self, key):
        if self.best is None:
            raise ValueError("no feasible allocation found and no exact fallback")
        # The incumbent already holds the exact replay for these immutable picks.
        picks, result = self.picks, self.result
        total = max(_ZERO, result.max_kl_mbpb)
        gap = self.upper - self.lower
        digest = self.profile.digest()
        tier = max((o.stat.soundness_tier for o in picks if not o.is_exact), default=1)
        claims = dict(kv_supernode_q=result.kv_supernode_q, pairwise_q=result.pairwise_q,
                      extra_remainder_mbpb=result.extra_remainder_mbpb, sink_kl_mbpb=_ZERO,
                      sinha_zoltners_bound_ms=self.block_bound, unresolved_nodes=self.pending if gap else 0,
                      used_fallback_exact=self.best == self.exact and self.budget.mode != "exact",
                      sku_id=key.sku_id, b_bucket=key.b_bucket, l_bucket=key.l_bucket)
        proof = compute_proof_replay_digest(
            digest, self.budget, picks, total, self.lower, self.upper, gap,
            slices=self.profile.slices, **claims)
        return AllocationCertificate(
            digest, self.budget, picks, result, total_kl_mbpb=total, lower_bound_ms=self.lower,
            upper_bound_ms=self.upper, duality_gap_ms=gap, soundness_tier=tier,
            proof_replay_digest=proof, **claims)


def solve_budget_allocation(
    profile: SensitivityProfile, site_options, budget: QualityBudget, *,
    kv_supernode_q: Sequence[KVSupernodeQ] = (), pairwise_q: Sequence[PairwiseQ] = (),
    extra_remainder_mbpb: Fraction = _ZERO, config: AllocatorConfig | None = None,
    sku_id: str = "default", b_bucket: int = 1, l_bucket: int = 128,
) -> AllocationCertificate:
    """Minimize latency. Deadline expiry always retains the verified incumbent."""
    start = time.perf_counter_ns()
    site_options = _freeze_options(site_options)
    kv_supernode_q, pairwise_q = tuple(kv_supernode_q), tuple(pairwise_q)
    config = config or AllocatorConfig()
    key = HullCacheKey(sku_id, profile.digest(), b_bucket, l_bucket)
    stop = start + int(1e6 * max(0., config.deadline_ms - config.reserve_replay_ms))
    replay = dict(kv_supernode_q=kv_supernode_q, pairwise_q=pairwise_q,
                  extra_remainder_mbpb=extra_remainder_mbpb, slices=profile.slices)
    search = _Search(profile, site_options, budget, replay, config, stop)
    if budget.mode != "exact":
        try:
            search.solve()
        except _SearchExpired:
            pass
    return search.certificate(key)


@dataclass(frozen=True, slots=True)
class HullCacheKey:
    sku_id: str
    model_digest: bytes
    b_bucket: int
    l_bucket: int

    def __post_init__(self):
        if type(self.sku_id) is not str or not self.sku_id:
            raise ValueError("empty SKU")
        if type(self.model_digest) is not bytes or len(self.model_digest) != 32 or not any(self.model_digest):
            raise ValueError("invalid model digest")
        _positive_int(self.b_bucket)
        _positive_int(self.l_bucket)


@dataclass(frozen=True, slots=True)
class HullCacheEntry:
    budget_kl_mbpb: Fraction
    certificate: AllocationCertificate
    latency_ms: Fraction
    lower_bound_ms: Fraction

    def __post_init__(self):
        if any(type(x) is not Fraction for x in
               (self.budget_kl_mbpb, self.latency_ms, self.lower_bound_ms)):
            raise ValueError("expected rational cache values")
        c = self.certificate
        if (type(c) is not AllocationCertificate or self.budget_kl_mbpb != c.budget.kl_mbpb
                or self.latency_ms != c.upper_bound_ms or self.lower_bound_ms != c.lower_bound_ms):
            raise ValueError("cache entry disagrees with certificate")


@dataclass(frozen=True, slots=True)
class HullLookupResult:
    key: HullCacheKey
    target_kl_mbpb: Fraction
    entry: HullCacheEntry
    exact_hit: bool
    elapsed_us: float


def _floor_float(x):
    try:
        f = float(x)
    except OverflowError:
        return math.inf
    return math.nextafter(f, -math.inf) if f > x else f


class HullCache:
    def __init__(self):
        self._tables = {}

    def put(self, key: HullCacheKey, entries: Sequence[HullCacheEntry]) -> None:
        entries = tuple(entries)
        if type(key) is not HullCacheKey or not entries or any(type(e) is not HullCacheEntry for e in entries):
            raise ValueError("expected cache key and entries")
        budgets = tuple(e.budget_kl_mbpb for e in entries)
        if any(a >= b for a, b in zip(budgets, budgets[1:])):
            raise ValueError("budgets must increase strictly")
        for entry in entries:
            entry.__post_init__()
            c = entry.certificate
            if (c.profile_digest != key.model_digest or c.sku_id != key.sku_id
                    or c.b_bucket != key.b_bucket or c.l_bucket != key.l_bucket
                    or not verify_allocation_certificate(c)):
                raise ValueError("certificate does not match hull key or replay")
        self._tables[key] = (tuple(map(_floor_float, budgets)), budgets, entries)

    def lookup(self, key: HullCacheKey, target_kl_mbpb: Fraction) -> HullLookupResult | None:
        start = time.perf_counter_ns()
        table = self._tables.get(key)
        if table is None:
            return None
        if type(target_kl_mbpb) is not Fraction:
            _nonnegative(target_kl_mbpb)
            target_kl_mbpb = Fraction(target_kl_mbpb)
        floors, budgets, entries = table
        try:
            target = float(target_kl_mbpb)
        except OverflowError:
            target = math.inf
        pos = bisect_right(floors, target) - 1
        if pos >= 0 and budgets[pos] > target_kl_mbpb:
            # Different rational keys can map to the same binary64 value.
            pos = bisect_right(budgets, target_kl_mbpb, 0, pos) - 1
        if pos < 0:
            return None
        return HullLookupResult(key, target_kl_mbpb, entries[pos], budgets[pos] == target_kl_mbpb,
                                (time.perf_counter_ns() - start) / 1000)


def build_hull_cache(
    profile, site_options, *, sku_id, b_bucket, l_bucket, max_kl_mbpb=Fraction(2),
    num_budgets=16, kv_supernode_q=(), pairwise_q=(), config=None,
) -> HullCache:
    site_options = _freeze_options(site_options)
    kv_supernode_q, pairwise_q = tuple(kv_supernode_q), tuple(pairwise_q)
    if config is not None and num_budgets == 16:
        num_budgets = config.num_hull_budgets
    _positive_int(num_budgets, 2)
    if type(max_kl_mbpb) is not Fraction or max_kl_mbpb <= 0:
        raise ValueError("expected positive rational maximum")
    key = HullCacheKey(sku_id, profile.digest(), b_bucket, l_bucket)
    cache = HullCache()
    entries = []
    for i in range(num_budgets):
        limit = max_kl_mbpb * i / (num_budgets - 1)
        cert = solve_budget_allocation(
            profile, site_options, QualityBudget.bounded_kl(limit), config=config,
            kv_supernode_q=kv_supernode_q, pairwise_q=pairwise_q,
            sku_id=sku_id, b_bucket=b_bucket, l_bucket=l_bucket)
        entries.append(HullCacheEntry(limit, cert, cert.upper_bound_ms, cert.lower_bound_ms))
    cache.put(key, entries)
    return cache


@dataclass(frozen=True, slots=True)
class ExpertSlot:
    expert_id: int
    m_e: int
    omitted_topk: tuple[tuple[int, float, float], ...]
    pack_align: int = 8
    episode_id: bytes = b""
    tenant_id: bytes = b""
    _ranked: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        _positive_int(self.expert_id, 0)
        _positive_int(self.m_e, 0)
        _check_owner(self.episode_id, self.tenant_id)
        if type(self.pack_align) is not int or self.pack_align != 8:
            raise ValueError("physical expert alignment must be 8")
        if type(self.omitted_topk) is not tuple:
            raise ValueError("expected tuple of omitted routes")
        seen = set()
        for row in self.omitted_topk:
            if type(row) is not tuple or len(row) != 3:
                raise ValueError("invalid omitted route")
            token, gain, weight = row
            _positive_int(token, 0)
            _nonnegative(gain)
            _nonnegative(weight)
            if token in seen:
                raise ValueError("duplicate omitted token")
            seen.add(token)
        object.__setattr__(self, "_ranked", tuple(sorted(
            self.omitted_topk, key=lambda row: (-row[1], row[0]))))


@dataclass(frozen=True, slots=True)
class TailFillResult:
    """Restored pairs are (expert_id, token_idx). Weights sum to one per token."""
    episode_id: bytes
    restored: tuple[tuple[int, int], ...]
    slack_used: int
    extra_weight_opens: Literal[0]
    recovered_sensitivity: float
    renormalized_weights: tuple[tuple[int, int, float], ...]
    cross_tenant_shared: Literal[False]
    elapsed_us: float


def _check_owner(episode_id, tenant_id):
    if type(episode_id) is not bytes or not episode_id or type(tenant_id) is not bytes or not tenant_id:
        raise ValueError("expected nonempty episode and tenant ids")


def tail_run_fill(
    experts: Sequence[ExpertSlot], *, episode_id: bytes | None = None,
    active_tenant_ids: tuple[bytes, ...] | None = None, align: int = 8,
    episode_state: EpisodeSlackState | None = None,
) -> TailFillResult:
    start = time.perf_counter_ns()
    if type(align) is not int or align != 8:
        raise ValueError("physical expert alignment must be 8")
    if episode_state is not None:
        if type(episode_state) is not EpisodeSlackState or episode_state._wiped:
            raise ValueError("invalid or wiped episode state")
        if episode_id is None:
            episode_id = episode_state.episode_id
        if active_tenant_ids is None:
            active_tenant_ids = (episode_state.tenant_id,)
    if (type(active_tenant_ids) is not tuple or not active_tenant_ids or
            any(type(t) is not bytes or t != active_tenant_ids[0] for t in active_tenant_ids)):
        raise ValueError("tail fill requires a single tenant")
    tenant_id = active_tenant_ids[0]
    _check_owner(episode_id, tenant_id)
    if episode_state is not None and (
            episode_id != episode_state.episode_id or tenant_id != episode_state.tenant_id):
        raise ValueError("episode ownership mismatch")
    restored, weights = [], []
    totals, counts, seen = {}, {}, set()
    gain = 0.
    for expert in experts:
        if (type(expert) is not ExpertSlot or expert.episode_id != episode_id
                or expert.tenant_id != tenant_id):
            raise ValueError("foreign expert slot")
        eid = expert.expert_id
        if eid in seen or episode_state is not None and eid in episode_state.consumed_slots:
            raise ValueError("duplicate or consumed expert")
        seen.add(eid)
        if not expert.m_e:
            continue
        slack = (-expert.m_e) % 8
        for token, sensitivity, weight in expert._ranked[:slack]:
            restored.append((eid, token))
            weights.append(weight)
            totals[token] = totals.get(token, 0.) + weight
            counts[token] = counts.get(token, 0) + 1
            gain += sensitivity
    normalized = tuple((eid, token, w / totals[token] if totals[token] else 1. / counts[token])
                       for (eid, token), w in zip(restored, weights))
    result = TailFillResult(episode_id, tuple(restored), len(restored), 0, gain, normalized,
                            False, (time.perf_counter_ns() - start) / 1000)
    if episode_state is not None:
        episode_state.consumed_slots.update(eid for eid, _ in restored)
        episode_state.filled_history.append(result)
    return result


@dataclass(slots=True)
class EpisodeSlackState:
    episode_id: bytes
    tenant_id: bytes
    filled_history: list[TailFillResult] = field(default_factory=list, init=False)
    consumed_slots: set[int] = field(default_factory=set, init=False)
    _wiped: bool = field(default=False, init=False)

    def __post_init__(self):
        _check_owner(self.episode_id, self.tenant_id)

    def wipe(self) -> None:
        self.filled_history.clear()
        self.consumed_slots.clear()
        self.episode_id = self.tenant_id = b""
        self._wiped = True
