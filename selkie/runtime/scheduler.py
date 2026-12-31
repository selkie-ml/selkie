"""Schedule prepriced same-model steps, with a single outstanding dispatch."""
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass, replace
from itertools import groupby, pairwise
from math import ceil, inf, isfinite
from time import perf_counter_ns

from .cohorts import MicroBurstState, form_cohorts
from .cost_surface import CostSurface
from .fairness import (FairnessPolicy, charge_sfq_step, init_job_virtual_time,
                       interactive_slack_ms, pack_prefill_chunks, stall_slack_ms,
                       update_token_credit)
from .types import Job, SharedMemoryBus, SpecCurve, StaticBucketKey, StepDecision, StepReceipt

_JITTER_MS = 2.


@dataclass(slots=True)
class _Plan:
    bucket: StaticBucketKey
    decode: tuple[str, ...]
    widths: tuple[int, ...]
    prefill: tuple[tuple[str, int], ...]
    members: frozenset[str]
    wall: float
    gpu: float
    bandwidth: float
    utilization: float
    cache_bytes: int
    fill_bonus: float
    cold: float
    base_extra: float = 0.
    switch: float = 0.
    switch_penalty: float = 0.

    @property
    def cost(self) -> float:
        return self.wall + self.switch + self.base_extra


@dataclass(slots=True)
class _Candidate:
    key: tuple[str, int]
    model: str
    full: _Plan
    fast: _Plan
    jobs: list[Job]
    deadlines: list[float]
    hard: float
    stall: float
    pending: bool
    downshifted: bool
    # Latest completion of this candidate compatible with all skipped jobs.
    reserve: float = inf
    hard_reserve: float = inf
    stall_reserve: float = inf
    debt: float = 0.
    blocked_by: tuple[str, int] | None = None
    hard_blocked_by: tuple[str, int] | None = None
    # In an ordered run only the head competes for dispatch.
    copies: int = 1
    tail_deadline: float | None = None


@dataclass(slots=True)
class _WakeSnapshot:
    at_ms: float
    valid_until_ms: float
    candidates: dict[tuple[str, int], _Candidate]
    wake: dict[str, float]
    next_ready_ms: float
    blocked_by: _Candidate | None
    hard_blocked_by: _Candidate | None
    rescue_lead_ms: float
    stall_total_recovery: float
    min_batch_cap: float


def _edf_reserves(candidates, queue, deadline_fn):
    """Compute exclusion-aware EDF completion reserves in O(Q log Q) during refresh."""
    ordered = sorted(queue, key=deadline_fn)
    prefix = []
    elapsed = 0.
    previous = None
    min_bound = inf
    global_blocker = None
    for c in ordered:
        inbound = c.fast.cold if previous and previous != c.model else 0.
        recovery = c.fast.wall + c.fast.base_extra + _JITTER_MS
        elapsed += inbound + recovery
        bound = deadline_fn(c) - elapsed
        elapsed += (c.copies - 1) * recovery
        tail = inf
        if c.copies > 1:
            tail = (c.tail_deadline if c.tail_deadline is not None else deadline_fn(c)) - elapsed
            bound = min(bound, tail)
        prefix.append((min_bound, bound, inbound, global_blocker, tail))
        if bound < min_bound:
            min_bound, global_blocker = bound, c
        previous = c.model
    first = ordered[0] if ordered else None
    reserves = {}
    blockers = {}
    for c in candidates:
        initial = first.fast.cold if first and first.model != c.model else 0.
        reserves[c.key] = min_bound - initial
        blockers[c.key] = global_blocker.key if global_blocker else None
    suffix = inf
    next_blocker = None
    for i in reversed(range(len(ordered))):
        c = ordered[i]
        prior, bound, inbound, prev_blocker, tail = prefix[i]
        saved = c.fast.wall + c.fast.base_extra + _JITTER_MS + inbound
        # Omitting the head saves one recovery. For a run with varying
        # deadlines the head's own bound must also leave the suffix.
        if tail < suffix:
            suffix, next_blocker = tail, c
        if i and i + 1 < len(ordered):
            following = ordered[i + 1].model
            saved += prefix[i + 1][2]
            if ordered[i - 1].model != following:
                saved -= ordered[i + 1].fast.cold
        # When omitting index 0, bound[1..] still retains sw(0 -> 1), so no
        # extra initial switch is subtracted. For i > 0, recovery starts at 0.
        initial = (first.fast.cold if i and first.model != c.model else 0.)
        reserves[c.key] = min(prior, suffix + saved) - initial
        blocker = prev_blocker if prior < suffix + saved else next_blocker
        blockers[c.key] = blocker.key if blocker else None
        if bound < suffix:
            suffix, next_blocker = bound, c
    return reserves, blockers, global_blocker, elapsed


class DynamicHeterogeneousScheduler:
    """Weighted service is measured in solo-cost-proportional shares of airtime.

    Equal-weight streams may share a pass. Competing weights get separate
    passes so an over-served stream cannot hitch a ride on every dispatch.
    Deadline protection takes priority over these steady-state shares.
    """

    def __init__(self, surface: CostSurface, bus: SharedMemoryBus | None = None, *,
                 fairness_policy: FairnessPolicy = FairnessPolicy.WFQ_SFQ,
                 allow_stagger: bool = True, max_burst_k: int = 5,
                 rescue_safety_ms: float = 4., switch_ovh_target: float = .02):
        if max_burst_k < 1 or rescue_safety_ms < 0 or not 0 < switch_ovh_target <= 1:
            raise ValueError("invalid burst, safety margin or switch target")
        self.surface = surface
        self.bus = surface.shared_bus if bus is None else bus
        self.fairness_policy = FairnessPolicy(fairness_policy)
        self.allow_stagger = allow_stagger
        self.burst = MicroBurstState(max_burst_k=max_burst_k)
        self.rescue_safety_ms = rescue_safety_ms
        self.switch_ovh_target = switch_ovh_target
        self.system_vt = 0.
        self.jobs: dict[str, Job] = {}
        self._by_model: dict[str, dict[str, Job]] = {}
        self._candidate_map: dict[tuple[str, int], _Candidate] = {}
        self._runs: list[deque] = []
        self._heads: dict[tuple[str, int], _Candidate] = {}
        self._bus_state = self._bus_prices()
        self._dirty_models: set[str] = set()
        self._wake: dict[str, float] = {}
        self._wake_snapshots: list[_WakeSnapshot] = []
        self.next_ready_ms = inf
        self._now = self._issued_ms = 0.
        self._last_commit_ms = 0.
        self._generation = 0
        self._outstanding = None
        self._owed_rescue = False
        self._blocked_by: _Candidate | None = None
        self._hard_blocked_by: _Candidate | None = None
        self.rescue_lead_ms = 0.
        self._stall_total_recovery = 0.
        self._min_batch_cap = inf

    @property
    def _pending_dispatch_id(self):
        return self._outstanding.dispatch_id if self._outstanding else None

    def _bus_prices(self):
        bus = self.bus
        if not bus.unified_memory:
            return ()
        return (bus.cap_gbs, bus.gpu_peak_gbs, bus.bw_concurrency_cap, bus.marginal_conc_kappa,
                tuple((e.active_gbs, e.retention) for e in bus.engines
                      if not e.is_background and e.kind != "gpu"))

    @property
    def _candidates(self):
        """Provide a current snapshot even when inspected between dispatches."""
        if self._heads or self._dirty_models or self._bus_state != self._bus_prices():
            self._refresh(None, self._now)
        return self._candidate_map

    def on_job_arrival(self, job: Job, now_ms: float) -> None:
        if (job.job_id in self.jobs or not job.active or job.arrival_ms > now_ms
                or not isfinite(now_ms) or now_ms < self._now or job.last_step_ms > now_ms
                or job.generated >= job.gen_target):
            raise ValueError("expected a new, ready job")
        if job.model_id not in self.surface.min_step_ms:
            raise KeyError(job.model_id)
        # Reject an impossible request before changing ownership or clocks.
        final_ctx = job.ctx_len + job.prefill_rem + job.gen_target - job.generated
        self.surface.admit(job.model_id, 1, 1, final_ctx)
        if job.prefill_rem:
            self.surface.admit(job.model_id, 1, 1, job.ctx_len + min(8, job.prefill_rem), 8)
        job.last_step_ms = max(job.last_step_ms, job.arrival_ms)
        init_job_virtual_time(job, self.system_vt)
        self.jobs[job.job_id] = job
        self._by_model.setdefault(job.model_id, {})[job.job_id] = job
        # Admission is constant work per arrival. Price a burst together at
        # the next dispatch boundary, including arrivals during an active step.
        self._now = now_ms
        self._dirty_models.add(job.model_id)

    def update_spec_curve(self, job_id: str, new_curve: SpecCurve) -> None:
        job = self.jobs[job_id]
        job.update_spec_curve(new_curve)
        if self._dirty_models:
            self._dirty_models.add(job.model_id)
        else:
            self._refresh(job.model_id, self._now)

    def _build_state(self, prev_cands, prev_wake, changed, at_ms):
        # Future wake snapshots must own independent mutable reserves.
        # A completion-only refresh can reindex the live plans in place.
        cands = prev_cands
        if changed:
            cands = {k: replace(c, full=replace(c.full), fast=replace(c.fast))
                     for k, c in prev_cands.items() if k[0] not in changed}
        wake = dict(prev_wake)
        for name in sorted(changed):
            wake.pop(name, None)
            model_jobs = self._by_model.get(name)
            if not model_jobs:
                self._by_model.pop(name, None)
                continue
            ready = []
            for j in model_jobs.values():
                if j.available_tokens(at_ms):
                    ready.append(j)
                else:
                    wake[name] = min(j.next_ready_ms, wake.get(name, inf))
            for cohort in form_cohorts(ready, self.surface, at_ms, allow_stagger=self.allow_stagger):
                self._partition(name, cohort.ctx_bucket_id, cohort.jobs, at_ms, cands)
        indexed = self._index_candidates(cands)
        return cands, wake, min(wake.values(), default=inf), *indexed

    def _refresh(self, model, now):
        self._now = now
        self._bus_state = self._bus_prices()
        for head in self._heads.values():
            head.copies = 1
        self._heads.clear()
        self._runs.clear()
        changed = {name for name, wake in self._wake.items() if wake <= now}
        changed.update(self._dirty_models)
        if model is not None:
            changed.add(model)
        (self._candidate_map, self._wake, self.next_ready_ms,
         self._blocked_by, self._hard_blocked_by, self.rescue_lead_ms,
         self._stall_total_recovery, self._min_batch_cap) = self._build_state(
            self._candidate_map, self._wake, changed, now)
        self._dirty_models.clear()
        # Fresh decodes have stable credit until their first token, and
        # ready final tokens cannot use additional credit. Equal tags
        # cannot advance while peers wait.
        # Partial batches keep their own prices and dispatch order.
        if (len(self._candidate_map) > 1 and len(self._by_model) == 1 and not self._wake
                and self.fairness_policy == FairnessPolicy.WFQ_SFQ):
            first = next(iter(self.jobs.values()))
            if all((j.first_token_ms is None or j.gen_target - j.generated == 1)
                   and not j.prefill_rem and j.sla.tier == first.sla.tier
                   and j.virtual_finish == self.system_vt for j in self.jobs.values()):
                candidates = self._candidate_map.values()
                # With ordered first-token deadlines the head has at least
                # as many late/urgent jobs and skipping it cannot improve EDF
                # feasibility. Equal-cost, equal-size peers cannot win.
                ordered = (first.sla.tier == "interactive"
                           and all(j.first_token_ms is None for j in self.jobs.values())
                           and all(a.deadlines[-1] <= b.deadlines[0] for a, b in pairwise(candidates)))

                def priority(c):
                    deadlines = len(c.deadlines) if ordered else (c.deadlines, c.hard)
                    return (c.pending, deadlines, c.stall, c.fast.wall, c.fast.gpu, c.fast.bandwidth,
                            c.fast.fill_bonus, c.full.wall, c.full.gpu, c.full.bandwidth, c.full.fill_bonus)

                self._runs = [deque(group) for _, group in groupby(candidates, priority)]
                for run in self._runs:
                    # Express each remaining EDF constraint relative to
                    # the end of this run, excluding the selected head.
                    tail = inf
                    for i, c in enumerate(reversed(run)):
                        c.tail_deadline = tail if ordered else None
                        if ordered:
                            recovery = c.fast.wall + c.fast.base_extra + _JITTER_MS
                            tail = min(tail, c.hard + i * recovery)
        # Precompute upcoming paced client wake-up snapshots outside timed selection.
        self._wake_snapshots = []
        if self._wake:
            cur_cands, cur_wake, t_wake = self._candidate_map, self._wake, self.next_ready_ms
            for _ in range(min(4, len(self._wake))):
                waking = {name for name, w in cur_wake.items() if w <= t_wake}
                if not waking:
                    break
                next_cands, next_wake, after_wake, b_soft, b_hard, lead, stall_tot, min_cap = (
                    self._build_state(cur_cands, cur_wake, waking, t_wake))
                pace_bound = min(
                    (t_wake + j.sla.pace_ms for name in waking
                     for j in self._by_model.get(name, {}).values()
                     if j.sla.tier == "interactive" and j.sla.target_tok_s),
                    default=inf,
                )
                valid_until = min(after_wake, pace_bound)
                self._wake_snapshots.append(_WakeSnapshot(
                    t_wake, valid_until, next_cands, next_wake, after_wake,
                    b_soft, b_hard, lead, stall_tot, min_cap))
                if not next_wake or after_wake == inf:
                    break
                cur_cands, cur_wake, t_wake = next_cands, next_wake, after_wake

    def _reprice_heads(self):
        if self._bus_state != self._bus_prices():
            # A new recovery cost invalidates the cached suffix minima.
            self._refresh(None, self._now)
            return
        (self._blocked_by, self._hard_blocked_by, self.rescue_lead_ms,
         self._stall_total_recovery, self._min_batch_cap) = self._index_candidates(self._heads)

    def _partition(self, model, index, jobs, now, out):
        # Every stream belongs to exactly one full/fast pair. Oversubscription
        # and RAM limits split combined decode + prompt counts into executable batches.
        groups = {}
        for j in jobs:
            groups.setdefault(j.sla.wfq_weight, []).append(j)
        max_streams = min(16, self.surface.max_t)
        for group in groups.values():
            group.sort(key=lambda j: (min(interactive_slack_ms(j, now), stall_slack_ms(j, now)),
                                      j.virtual_finish, j.last_step_ms))
            decode = [j for j in group if not j.prefill_rem]
            prompts = [j for j in group if j.prefill_rem]
            start = offset = 0
            while start < len(decode) or offset < len(prompts):
                pf = prompts[offset:offset + min(8, max_streams)]
                batch = decode[start:start + max(0, max_streams - len(pf))]

                def max_ctx_for(dec_list, pf_list):
                    return max(
                        [j.ctx_len + min(j.available_tokens(now), j.gen_target - j.generated,
                                         j.spec_curve.max_m) for j in dec_list]
                        + [j.ctx_len + min(j.prefill_rem, 64) for j in pf_list]
                    )

                limited = False
                while True:
                    ctx = max_ctx_for(batch, pf)
                    requested = len(batch) + len(pf)
                    pf_chunk = 8 << (len(pf) - 1).bit_length() if pf else 0
                    try:
                        count, _ = self.surface.admit(model, requested, 1, ctx, pf_chunk)
                        break
                    except ValueError:
                        if len(pf) > 1:
                            pf = pf[:max(1, len(pf) // 2)]
                            batch = decode[start:start + max(0, max_streams - len(pf))]
                            limited = True
                        elif pf and batch:
                            batch = []
                            limited = True
                        else:
                            raise
                limited |= count < requested
                if len(pf) > count:
                    pf = pf[:count]
                    batch = []
                else:
                    batch = batch[:count - len(pf)]
                ctx = max_ctx_for(batch, pf)
                start += len(batch)
                offset += len(pf)
                key = (model, index)
                out[key] = self._prepare(key, batch, pf, ctx, now, limited)
                index += 2

    def _prepare(self, key, decode, pf, ctx, now, limited):
        model = key[0]
        jobs = decode + pf
        total_streams = len(jobs)
        pf_full_cap = 64 if pf else 0
        pf_fast_cap = 8 << (len(pf) - 1).bit_length() if pf else 0
        if pf:
            # Ensure the chosen full prefill cap fits alongside the combined streams.
            for cap_try in (64, 32, 16, 8):
                if cap_try < pf_fast_cap:
                    continue
                try:
                    if self.surface.admit(model, total_streams, 1, ctx, cap_try)[0] >= total_streams:
                        pf_full_cap = cap_try
                        break
                except ValueError:
                    continue
            else:
                pf_full_cap = pf_fast_cap
        widths = ()
        if decode:
            _, optimal = self.surface.optimize_stream_m(
                model, decode, ctx, allow_stagger=self.allow_stagger,
                prefill_tokens=pf_full_cap, now_ms=now, total_streams=total_streams)
            _, cap = self.surface.admit(model, total_streams, max(optimal), ctx, pf_full_cap)
            limited |= cap < max(optimal)
            widths = tuple(min(m, cap, j.available_tokens(now), j.gen_target - j.generated)
                           for j, m in zip(decode, optimal))

        def price(ms, chunk):
            alloc = pack_prefill_chunks(pf, chunk, now) if pf else ()
            tokens = sum(n for _, n in alloc)
            streams = len(decode) + len(alloc)
            context = max([j.ctx_len + m for j, m in zip(decode, ms)]
                          + [self.jobs[k].ctx_len + n for k, n in alloc])
            wall, gpu, bw, util, bucket = self.surface.estimate_step(
                model, streams, max(ms, default=1), context, tokens,
                allow_stagger=self.allow_stagger,
                shared_prefix_len=min(j.shared_prefix_len for j in jobs),
                stream_contexts=tuple(j.ctx_len for j in decode))
            if bucket not in self.surface.compiled_buckets:
                raise ValueError("no resident execution plan for this step")
            draft = max(((m - 1) * j.spec_curve.draft_ms_per_token
                         for j, m in zip(decode, ms)), default=0.)
            ids = tuple(j.job_id for j in decode)
            members = frozenset((*ids, *(k for k, _ in alloc)))
            fill = min(1., (sum(ms) + tokens) / self.surface.t_knee[model])
            return _Plan(bucket, ids, ms, alloc, members, wall + draft, gpu, bw, util,
                         self.surface.cache_footprint_bytes(bucket), fill * self.surface.min_step_ms[model],
                         self.surface.switch_cost_ms(model, bucket=bucket))

        full = price(widths, pf_full_cap)
        fast = price((1,) * len(decode), pf_fast_cap)
        if full.members != fast.members or len(fast.members) != len(jobs):
            raise ValueError("incomplete recovery plan")
        deadlines = []
        pending = False
        hard = stall = inf
        prompts = {jid: self.jobs[jid].prefill_rem - n for jid, n in fast.prefill}
        # A recovery may make partial progress. Reserve estimated time for
        # round-robin prompt quanta sharing subsequent passes and the first root.
        if prompts:
            end = min(32768, max(j.ctx_len + j.prefill_rem for j in jobs) + 1)
            roots = min(16, self.surface.max_t, total_streams)
            roots = self.surface.admit(model, roots, 1, end)[0]
            estimate = self.surface.estimate_step
            root_ms = estimate(model, roots, 1, end, allow_stagger=self.allow_stagger)[0]
            chunk_cap = pf_full_cap or 64
            chunk_ms = estimate(model, roots, 1, end, chunk_cap, allow_stagger=self.allow_stagger)[0]
        for j in jobs:
            gap = stall_slack_ms(j, 0.)
            if j.sla.tier != "interactive":
                stall = min(stall, gap)
                continue
            pending |= j.first_token_ms is None
            remaining = 0.
            if j.prefill_rem:
                rounds = (prompts[j.job_id] + 7) // 8
                queued = sum(min(tokens, rounds * 8) for tokens in prompts.values())
                n, tail = divmod(queued, chunk_cap)
                remaining = n * chunk_ms + root_ms
                if tail:
                    remaining += estimate(model, roots, 1, end, tail, allow_stagger=self.allow_stagger)[0]
            soft = interactive_slack_ms(j, 0., est_remaining_prefill_ms=remaining)
            absolute = interactive_slack_ms(j, 0., itl_margin_frac=1.,
                                             est_remaining_prefill_ms=remaining)
            deadlines.append(min(soft, gap))
            hard = min(hard, absolute, gap)
        return _Candidate(key, model, full, fast, jobs, sorted(deadlines), hard, stall, pending, limited)

    def _index_candidates(self, candidates_map):
        candidates = list(candidates_map.values())
        current = self.burst.active_model
        interactive = []
        batches = []
        intervening = topup = 0.
        min_batch_cap = inf
        for c in candidates:
            for plan in (c.fast, c.full):
                plan.base_extra = plan.gpu * (self.bus.live_gpu_stretch(plan.bandwidth) - 1.)
                plan.switch = plan.cold if current and current != c.model else 0.
                plan.switch_penalty = plan.switch / (self.burst.max_burst_k * self.switch_ovh_target)
            if self.fairness_policy == FairnessPolicy.DRR:
                c.debt = -max(j.deficit_ms for j in c.jobs)
            else:
                c.debt = max(self.system_vt, min(j.virtual_finish for j in c.jobs))
            intervening = max(intervening, c.full.wall + c.full.base_extra)
            if c.deadlines:
                interactive.append(c)
                topup = max(topup, c.fast.wall + c.fast.base_extra)
            if isfinite(c.stall):
                batches.append(c)
                for j in c.jobs:
                    if j.sla.tier != "interactive":
                        min_batch_cap = min(min_batch_cap, j.sla.max_stall_ms)
        rescue_lead = intervening + topup + 2 * self.surface.model_switch_ms + self.rescue_safety_ms
        soft_res, soft_blk, blocked_by, _ = _edf_reserves(
            candidates, interactive, lambda c: c.deadlines[0])
        hard_res, hard_blk, hard_blocked_by, _ = _edf_reserves(
            candidates, interactive, lambda c: c.hard)
        stall_res, _, _, stall_total = _edf_reserves(
            candidates, batches, lambda c: c.stall)
        for c in candidates:
            c.reserve = soft_res[c.key]
            c.blocked_by = soft_blk[c.key]
            c.hard_reserve = hard_res[c.key]
            c.hard_blocked_by = hard_blk[c.key]
            c.stall_reserve = stall_res[c.key]
        return blocked_by, hard_blocked_by, rescue_lead, stall_total, min_batch_cap

    @staticmethod
    def _can_top_up(c, now):
        """A root must extend a limiting client's reserve by more than its cost."""
        cost = c.fast.cost
        for j in c.jobs:
            if (j.sla.tier != "interactive" or not j.sla.target_tok_s
                    or j.prefill_rem or interactive_slack_ms(j, 0.) != c.deadlines[0]):
                continue
            pace = j.sla.pace_ms
            slots = int(j.sla.max_credit_tokens)
            drain = min(now + cost + slots * pace, max(now + cost, j.client_drain_ms + pace))
            if slots and pace > cost and drain - j.client_drain_ms > cost:
                return True
        return False

    def _choose(self, now):
        candidates = self._heads or self._candidate_map
        urgent = rescue = pending = None
        best = (inf, inf, inf, inf)
        best_pending = (inf, inf)
        earliest = inf
        for c in candidates.values():
            if c.stall < earliest and (self._owed_rescue or c.stall <= now + self.rescue_lead_ms + c.fast.wall + c.fast.base_extra):
                earliest, rescue = c.stall, c
            if not c.deadlines:
                continue
            deadline = c.deadlines[0]
            fast_end = now + c.fast.cost
            hard_ok = fast_end <= c.hard_reserve
            if c.pending:
                pscore = (not hard_ok, deadline)
                if pscore < best_pending:
                    best_pending, pending = pscore, c
            lead = fast_end + self.rescue_safety_ms
            if deadline <= lead:
                late = bisect_left(c.deadlines, now)
                count = late or bisect_left(c.deadlines, lead) or 1
                score = (not hard_ok, not late, c.fast.cost / count, deadline)
                if score < best:
                    best, urgent = score, c

        # Permit a pending interactive prompt whenever its full quantum and all
        # subsequent deadline-ordered interactive and batch recoveries fit.
        if pending:
            # EDF reserves exclude the selected jobs themselves.
            limit = min(pending.deadlines[0], pending.reserve, pending.hard_reserve,
                        pending.stall_reserve)
            if now + pending.full.cost <= limit:
                return pending, pending.full, "tier1a_ttft"
            if (now + pending.fast.cost <= limit
                    and pending.full.wall + pending.full.base_extra + self._stall_total_recovery
                    > self._min_batch_cap):
                return pending, pending.fast, "tier1a_ttft"

        if rescue:
            end = now + rescue.fast.cost
            if end <= rescue.reserve and end <= rescue.hard_reserve:
                return rescue, rescue.fast, "tier1b_rescue"
            blocker_key = rescue.blocked_by or rescue.hard_blocked_by
            blocked = candidates[blocker_key]
            back = rescue.fast.cold if blocked.model != rescue.model else 0.
            after_return = now + blocked.fast.cost + back + rescue.fast.wall + rescue.fast.base_extra
            if (not self._owed_rescue and not blocked.pending and after_return <= earliest
                    and now + blocked.fast.cost <= blocked.hard_reserve
                    and self._can_top_up(blocked, now)):
                return blocked, blocked.fast, "tier1b_topup"
            if end <= rescue.hard_reserve:
                return rescue, rescue.fast, "tier1b_rescue"
            if self._owed_rescue:
                return rescue, rescue.fast, "tier1b_infeasible"
            rec_key = rescue.hard_blocked_by or rescue.blocked_by
            rec = candidates[rec_key]
            return rec, rec.fast, "tier1a_recovery"

        if urgent or pending:
            c = urgent or pending
            if now + c.fast.cost > c.hard_reserve and c.hard_blocked_by:
                alt = candidates[c.hard_blocked_by]
                if now + alt.fast.cost <= alt.hard_reserve:
                    c = alt
            plan = c.full
            end = now + plan.cost
            if (end > c.reserve or end > c.hard_reserve or end > c.stall_reserve
                    or end > c.deadlines[0]):
                plan = c.fast
            return c, plan, "tier1a_ttft" if c.pending else "tier1a_interactive"

        burst = self.burst
        current = candidates.get(burst.active_cohort_key)
        if (current and burst.burst_remaining and burst.dwell_ms < burst.dwell_budget_ms
                and now + current.full.cost <= min(current.reserve, current.hard_reserve,
                                                   current.stall_reserve, current.hard)):
            return current, current.full, "tier2_burst"

        choice = None
        score = inf
        for c in candidates.values():
            cap = min(c.reserve, c.hard_reserve)
            plan = c.full
            if now + plan.cost > min(cap, c.hard):
                plan = c.fast
                if now + plan.cost > cap:
                    continue
            cost = c.debt + plan.switch_penalty - plan.fill_bonus
            if cost < score:
                choice, score = (c, plan, "tier2_fair"), cost
        if choice is None:
            c = self._hard_blocked_by or self._blocked_by
            return c, c.fast, "tier1a_interactive"
        return choice

    def select_next_step(self, now_ms: float) -> StepDecision | None:
        start = perf_counter_ns()
        if not isfinite(now_ms) or now_ms < self._now or now_ms < self._issued_ms:
            raise ValueError("invalid dispatch clock")
        if self._dirty_models:
            self._refresh(None, now_ms)
        elif self._bus_state != self._bus_prices():
            # Live contention supersedes all cached wake snapshots.
            if self._heads:
                self._reprice_heads()
            else:
                self._refresh(None, now_ms)
        elif self.next_ready_ms <= now_ms:
            matched = None
            for i, snap in enumerate(self._wake_snapshots):
                if snap.at_ms <= now_ms < snap.valid_until_ms:
                    matched = (i, snap)
            if matched is not None:
                i, snap = matched
                self._now = now_ms
                self._candidate_map = snap.candidates
                self._wake = snap.wake
                self.next_ready_ms = snap.next_ready_ms
                self._blocked_by = snap.blocked_by
                self._hard_blocked_by = snap.hard_blocked_by
                self.rescue_lead_ms = snap.rescue_lead_ms
                self._stall_total_recovery = snap.stall_total_recovery
                self._min_batch_cap = snap.min_batch_cap
                self._wake_snapshots = self._wake_snapshots[i + 1:]
            else:
                self._refresh(None, now_ms)
        if not self._candidate_map:
            return None
        c, plan, reason = self._choose(now_ms)
        # Include admitted engine handoffs, minimum dispatch floor and bandwidth
        # stretch in the deadline check; reject optional engines breaking any reserve.
        max_end = min(c.reserve, c.hard_reserve, c.stall_reserve,
                      c.deadlines[0] if c.deadlines else inf, c.stall)
        max_extra = inf if max_end == inf else max(0., max_end - (now_ms + plan.wall + plan.switch))
        admitted = self.bus.admitted_engines(
            plan.bandwidth, fg_slc_bytes=plan.cache_bytes, gpu_ms=plan.gpu, max_extra_ms=max_extra)
        self._generation += 1
        decision = StepDecision(c.model, c.key, plan.bucket, plan.decode, plan.widths,
                                plan.prefill, plan.wall + plan.switch, plan.gpu, plan.bandwidth,
                                plan.utilization, plan.bucket.stagger_mode, reason, plan.switch,
                                admitted, 0., self._generation, plan.cache_bytes, c.downshifted)
        self._issued_ms, self._outstanding = now_ms, decision
        object.__setattr__(decision, "decision_us", (perf_counter_ns() - start) / 1000.)
        return decision

    def admit_background_engine(self, engine_id: str, demand_gbs: float, slc_bytes: int,
                                active_decision: StepDecision) -> tuple[bool, float]:
        admitted = []
        retention = .85
        ids = set(active_decision.bg_engines_admitted)
        for engine in self.bus.engines:
            if engine.engine_id == engine_id:
                retention = engine.retention
            elif engine.engine_id in ids:
                admitted.append(engine)
        return self.bus.can_admit_background(active_decision.predicted_dram_gbs,
                                             demand_gbs, slc_bytes, admitted=tuple(admitted),
                                             retention=retention, fg_slc_bytes=active_decision.fg_slc_bytes)

    def commit_step(self, decision: StepDecision, receipt: StepReceipt, now_ms: float) -> None:
        """Validate ownership, clocks and all useful work before charging anything."""
        if (decision is not self._outstanding or decision is None
                or receipt.dispatch_id != decision.dispatch_id):
            raise ValueError("stale or foreign dispatch")
        if (not isfinite(now_ms) or now_ms < max(self._last_commit_ms, self._now, self._issued_ms)
                or now_ms + 1e-9 < self._issued_ms + receipt.actual_ms):
            raise ValueError("invalid completion clock")
        model = decision.model_id
        widths = dict(zip(decision.decode_job_ids, decision.stream_verify_m, strict=True))
        chunks = dict(decision.prefill_alloc)
        for counts, limits in ((receipt.accepted_tokens, widths), (receipt.prefilled_tokens, chunks)):
            for jid, count in counts.items():
                if jid not in limits or type(count) is not int or not 0 <= count <= limits[jid]:
                    raise ValueError("receipt exceeds dispatched work")
        served = []
        for jid in (*widths, *chunks):
            j = self.jobs.get(jid)
            if (j is None or not j.active or j.model_id != model or j.last_step_ms > self._issued_ms
                    or bool(j.prefill_rem) != (jid in chunks)
                    or receipt.prefilled_tokens.get(jid, 0) > j.prefill_rem
                    or receipt.accepted_tokens.get(jid, 0) > j.gen_target - j.generated):
                raise ValueError("decision does not match the active jobs")
            served.append(j)
        solo = []
        for j in served:
            chunk = chunks.get(j.job_id, 0)
            ctx = max(1, j.ctx_len)
            price = self.surface.estimate_step(model, 1, widths.get(j.job_id, 1), ctx, chunk,
                                               allow_stagger=False)
            cost = price[0]
            if chunk and chunk < price[-1].prefill_chunk:
                # Distribute padding as shared elapsed time. Only useful
                # prompt tokens affect this job's marginal solo charge.
                base = self.surface.estimate_step(model, 1, 1, ctx, allow_stagger=False)[0]
                cost = base + (cost - base) * chunk / price[-1].prefill_chunk
            solo.append(cost)
        self._outstanding = None
        self._last_commit_ms = now_ms
        # Rejoin the active queue at its current tag after a pacing gap.
        for j in served:
            if j.virtual_finish < self.system_vt:
                init_job_virtual_time(j, self.system_vt)
        charge_sfq_step(served, receipt.actual_ms, solo)
        if self.fairness_policy == FairnessPolicy.DRR:
            quantum = receipt.actual_ms / sum(j.sla.wfq_weight for j in self.jobs.values())
            for j in self.jobs.values():
                j.deficit_ms += quantum * j.sla.wfq_weight
            total = sum(solo)
            for j, cost in zip(served, solo):
                j.deficit_ms -= receipt.actual_ms * cost / total

        for j in served:
            jid = j.job_id
            if jid in chunks:
                n = receipt.prefilled_tokens.get(jid, 0)
                j.prefill_rem -= n
            else:
                n = receipt.accepted_tokens.get(jid, 0)
                if n and j.sla.tier == "interactive":
                    update_token_credit(j, now_ms, n)
                j.generated += n
                if n and j.first_token_ms is None:
                    j.first_token_ms = now_ms
            j.ctx_len += n
            j.steps_run += 1
            if n:
                j.last_step_ms = now_ms
            if j.generated >= j.gen_target and not j.prefill_rem:
                j.done_ms, j.active = now_ms, False
                del self.jobs[jid]
                del self._by_model[model][jid]
        candidate = self._candidate_map.get(decision.cohort_key)
        drained = None
        if (self._runs and not self._dirty_models and self.jobs and all(not j.active for j in served)
                and candidate and candidate.full.members == widths.keys()):
            drained = next((run for run in self._runs if run[0].key == decision.cohort_key), None)
        if self.jobs and not drained:
            ready_tags = (j.virtual_finish for j in self.jobs.values() if j.next_ready_ms <= now_ms)
            self.system_vt = max(self.system_vt, min(ready_tags, default=self.system_vt))
        elif not self.jobs:
            self.system_vt = 0.
        self._owed_rescue = decision.tier_reason in ("tier1b_topup", "tier1a_recovery")

        burst = self.burst
        if not self.jobs:
            self.burst = MicroBurstState(max_burst_k=burst.max_burst_k)
            self._owed_rescue = False
        else:
            if burst.active_cohort_key != decision.cohort_key or not burst.burst_remaining:
                desired = self.surface.switch_cost_ms(model, bucket=decision.bucket) / self.switch_ovh_target
                steps = ceil(desired / max(.001, decision.predicted_step_ms - decision.model_switch_ms))
                repeat = desired > 0 and len(self._by_model) > 1 and decision.tier_reason == "tier2_fair"
                burst.burst_remaining = min(burst.max_burst_k, max(2 if repeat else 1, steps))
                burst.dwell_ms = 0.
            burst.active_model = model
            burst.active_cohort_key = decision.cohort_key
            burst.dwell_ms += receipt.actual_ms
            burst.burst_remaining -= 1
        if drained and len(self.jobs) > min(16, self.surface.max_t):
            # Advance just the selected run. Every head still represents
            # all its waiting peers in the EDF recovery budget.
            del self._candidate_map[decision.cohort_key]
            drained.popleft()
            self._runs = [run for run in self._runs if run]
            self._heads = {run[0].key: run[0] for run in self._runs}
            for run in self._runs:
                run[0].copies = len(run)
            self._now = now_ms
            self._reprice_heads()
            return

        # Reuse prepared plans only while pacing cannot change their widths.
        remaining = self._by_model[model]
        if (len(remaining) > min(16, self.surface.max_t)
                and candidate and candidate.full.members == widths.keys()
                and all(not j.active for j in served)
                and model not in self._dirty_models
                and not any(j.sla.tier == "interactive" and j.sla.target_tok_s
                            for j in remaining.values())):
            del self._candidate_map[decision.cohort_key]
            self._refresh(None, now_ms)
        else:
            self._refresh(model, now_ms)
