"""Discrete-event serving simulations. All clocks in ms except decision timing."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, inf
from random import Random
from time import perf_counter_ns
from typing import Iterable

from selkie.lower.stagger import StaggerMode

from .cost_surface import CostSurface
from .fairness import jains_fairness_index, pack_prefill_chunks, update_token_credit
from .scheduler import DynamicHeterogeneousScheduler
from .types import Job, SharedMemoryBus, SLAConfig, SpecCurve, StepDecision, StepReceipt


POLICIES = ("continuous_lockstep", "continuous_adaptive_m",
            "continuous_adaptive_m_stagger",
            "time_granular_cohort_wfq", "time_granular_cohort_wfq_stagger")
BUS_MODES = ("none", "uncoordinated", "headroom_gated")


@dataclass(frozen=True, slots=True)
class ServeSimReport:
    policy: str
    target: str
    makespan_ms: float
    agg_decode_tok_s: float
    agg_total_tok_s: float
    avg_dram_bw_util: float
    user_p50_itl_ms: float
    user_p99_itl_ms: float
    step_p99_gap_ms: float
    user_sla_viol_rate: float
    int_ttft_mean_ms: float
    jains_fairness: float
    max_stall_ms: float
    stall_violations: int
    switch_count: int
    switch_ovh_pct: float
    stagger_step_frac: float
    zero_recompiles: bool
    bg_bus_collision_steps: int
    bg_bus_safe_pct: float
    decision_p50_us: float
    decision_p95_us: float
    decision_p99_us: float
    total_steps: int
    ram_downshifts: int
    ram_violations: int
    client_makespan_ms: float
    client_delivered_tok_s: float
    max_buffered_tokens: int
    ttft_violations: int
    max_stall_by_tier: dict[str, float]
    bg_dispatch_overhead_ms: float


def default_workloads(*, dense="llama3_8b", moe="qwen3_30b_a3b",
                      recurrent="qwen4_35b_a3b") -> dict[str, list[Job]]:
    """Fresh traces with a cached context and an optional new prompt suffix."""
    chat = SLAConfig(tier="interactive", target_tok_s=20)
    normal = SLAConfig()
    code = SpecCurve(alpha=.91, draft_ms_per_token=.08)
    text = SpecCurve(alpha=.55, draft_ms_per_token=.11)

    def stream(i, model, ctx, curve, sla=normal, prompt=0, arrival=0., length=128):
        return Job(str(i), model, sla, curve, arrival, prompt, prompt, ctx, length)

    contrast = [stream(i, dense, 1024 if i < 4 else 24576,
                       code if i < 4 else text) for i in range(8)]
    delta = [stream(i, recurrent, 2048 if i < 4 else 16384,
                    code if i % 2 else text) for i in range(8)]
    resident = [stream(i, model, 2048, code if i % 2 == 0 else text,
                       chat if i == 0 else normal, prompt=32, arrival=15. * (i // 3))
                for i, model in enumerate((dense, moe, recurrent) * 3)]
    # A chat competes with a convoy of prefills on two other models.
    batch = SLAConfig(tier="batch", max_stall_ms=200.)
    stress = [stream(0, dense, 2048, code, chat, length=256)]
    stress.extend(stream(i, model, 1024, code, batch, prompt=128)
                  for i, model in enumerate((moe, recurrent) * 4, 1))
    tight = [stream(0, dense, 2048, code,
                    SLAConfig("interactive", 35., 55.), prompt=16),
             stream(1, moe, 4096, text,
                    SLAConfig("interactive", 30., 75.), prompt=32, arrival=37.)]
    tight.extend(stream(i, recurrent, 2048, code, batch, prompt=128) for i in range(2, 6))
    return {"heavy_kv_contrast": contrast, "deltanet_single_model": delta,
            "multi_model_resident": resident, "starvation_stress": stress,
            "multi_interactive_stress": tight}


def _percentile(ordered, p):
    return ordered[ceil(len(ordered) * p) - 1] if ordered else 0.


def _accept(job, width, rng):
    curve = job.spec_curve
    rates = curve.accept_rates
    count = 1
    while count < min(width, job.gen_target - job.generated):
        rate = rates[count - 1] if count <= len(rates) else curve.alpha
        if rng.random() >= rate:
            break
        count += 1
    return count


class _Continuous:
    """Model round robin with one mixed-context batch per turn."""

    def __init__(self, surface, adaptive, allow_stagger):
        self.surface = surface
        self.adaptive = adaptive
        self.allow_stagger = allow_stagger
        self.models = tuple(surface.min_step_ms)
        self.last = None
        self.dispatch_id = 0

    def select(self, jobs, now):
        start = perf_counter_ns()
        index = self.models.index(self.last) + 1 if self.last else 0
        for model in self.models[index:] + self.models[:index]:
            group = [j for j in jobs if j.model_id == model and j.available_tokens(now)]
            if group:
                break
        else:
            return None
        limit = min(16, self.surface.max_t)
        decode = sorted((j for j in group if not j.prefill_rem),
                        key=lambda j: j.last_step_ms)[:limit]
        pf_candidates = [j for j in group if j.prefill_rem]
        alloc = pack_prefill_chunks(pf_candidates, 64, now)
        if len(alloc) > limit:
            # Keep the allocator's deadline ordering and redistribute the
            # prompt budget among just the streams that can be dispatched.
            chosen = dict(alloc[:limit])
            pf_candidates = [j for j in pf_candidates if j.job_id in chosen]
            alloc = pack_prefill_chunks(pf_candidates, 64, now)
        selected = dict(alloc)
        prompts = [j for j in pf_candidates if j.job_id in selected]
        decode = decode[:max(0, limit - len(prompts))]

        def combined_ctx(dec_list, pf_list, sel):
            p_ctx = max((j.ctx_len + sel[j.job_id] for j in pf_list), default=0)
            d_ctx = max((j.ctx_len + min(
                j.available_tokens(now), j.gen_target - j.generated,
                j.spec_curve.max_m if self.adaptive else 1) for j in dec_list), default=0)
            return p_ctx, max(p_ctx, d_ctx)

        downshift = False
        while True:
            prompt_ctx, ctx = combined_ctx(decode, prompts, selected)
            requested = len(decode) + len(prompts)
            pf_tokens = sum(selected.values())
            try:
                batch, _ = self.surface.admit(model, requested, 1, ctx, pf_tokens)
                break
            except ValueError:
                if len(prompts) > 1:
                    prompts = prompts[:max(1, len(prompts) // 2)]
                    alloc = pack_prefill_chunks(prompts, 64, now)
                    selected = dict(alloc)
                    downshift = True
                elif prompts and decode:
                    decode = []
                    downshift = True
                else:
                    raise
        downshift |= batch < requested
        if len(prompts) > batch:
            prompts = prompts[:batch]
            alloc = pack_prefill_chunks(prompts, 64, now)
            selected = dict(alloc)
            decode = []
        else:
            decode = decode[:batch - len(prompts)]
        prompt_ctx, ctx = combined_ctx(decode, prompts, selected)
        pf_tokens = sum(selected.values())
        streams = len(decode) + len(prompts)
        if self.adaptive and decode:
            _, widths = self.surface.optimize_stream_m(
                model, decode, prompt_ctx, t_budget=self.surface.max_t,
                allow_stagger=self.allow_stagger, prefill_tokens=pf_tokens,
                now_ms=now, total_streams=streams)
            widths = tuple(min(w, j.available_tokens(now), j.gen_target - j.generated)
                           for j, w in zip(decode, widths, strict=True))
        else:
            widths = (1,) * len(decode)
        ctx = max(prompt_ctx, max((j.ctx_len + w for j, w in zip(decode, widths)), default=0))
        width = max(widths, default=1)
        b, m = self.surface.admit(model, streams, width, ctx, pf_tokens)
        downshift |= b < streams or m < width
        if len(prompts) > b:
            prompts = prompts[:b]
            alloc = pack_prefill_chunks(prompts, 64, now)
            selected = dict(alloc)
            pf_tokens = sum(selected.values())
            decode = []
            widths = ()
        else:
            keep = b - len(prompts)
            decode = decode[:keep]
            widths = tuple(min(w, m) for w in widths[:keep])
        streams = len(decode) + len(prompts)
        ctx = max(max((j.ctx_len + selected[j.job_id] for j in prompts), default=0),
                  max((j.ctx_len + w for j, w in zip(decode, widths)), default=0))
        wall, gpu, bw, util, key = self.surface.estimate_step(
            model, streams, max(widths, default=1), ctx, pf_tokens,
            allow_stagger=self.allow_stagger, stream_contexts=tuple(j.ctx_len for j in decode),
            shared_prefix_len=min(j.shared_prefix_len for j in decode + prompts))
        draft = max(((w - 1) * j.spec_curve.draft_ms_per_token
                     for j, w in zip(decode, widths)), default=0.)
        switch = (self.surface.switch_cost_ms(model, bucket=key)
                  if self.last and model != self.last else 0.)
        self.last = model
        self.dispatch_id += 1
        step = StepDecision(model, (model, key.ctx_bucket), key, tuple(j.job_id for j in decode),
                            widths, alloc, wall + draft + switch, gpu, bw, util, key.stagger_mode,
                            "continuous", switch, (), 0., self.dispatch_id,
                            self.surface.cache_footprint_bytes(key), downshift)
        object.__setattr__(step, "decision_us", (perf_counter_ns() - start) / 1000.)
        return step


def _commit_continuous(jobs, accepted, chunks, now):
    for k in (*accepted, *chunks):
        j = jobs[k]
        j.last_step_ms = now
        j.prefill_rem -= chunks.get(k, 0)
        j.ctx_len += chunks.get(k, 0) + accepted.get(k, 0)
        if k in accepted and j.sla.tier == "interactive":
            update_token_credit(j, now, accepted[k])
        j.generated += accepted.get(k, 0)
        if k in accepted and j.first_token_ms is None:
            j.first_token_ms = now
        if j.generated >= j.gen_target:
            j.active = False
            j.done_ms = now


def _static(step, jobs, surface):
    key = step.bucket
    return (key in surface.compiled_buckets
            and len(step.decode_job_ids) + len(step.prefill_alloc) <= key.batch_size
            and all(jobs[k].ctx_len + m <= key.ctx_bucket
                    for k, m in zip(step.decode_job_ids, step.stream_verify_m, strict=True))
            and all(jobs[k].ctx_len + n <= key.ctx_bucket for k, n in step.prefill_alloc))


class SelkieServeSim:
    """Replay independent copies of a trace with per-stream random sequences.

    ITL measures paced interactive token delivery. Stall gaps include the wait
    from arrival to first service. Jain's index uses per-job decode rates over
    request residence time, divided by the requested fair share. Makespan ends
    at the final device completion. Client makespan includes the last paced
    delivery. Each stream has floor(max_credit_tokens) queued slots and may
    also emit one immediately due token. Full queues exert backpressure
    before selection. Decision timings exclude receipt handling.
    """

    def __init__(self, surface: CostSurface, bus: SharedMemoryBus | None = None, *,
                 policy: str = POLICIES[-1], bus_mode: str = "none", seed: int = 0):
        self.surface = surface
        self.bus = bus or surface.shared_bus
        self.policy = policy
        self.bus_mode = bus_mode
        self.seed = seed

    def _contention(self, step, mode):
        if mode == "none" or self.bus is None:
            return 1., 0.
        # Execute the scheduler's actual admission decisions. Round robin has
        # no resource controller, so apply the same gate here when requested.
        gpu = min(step.predicted_dram_gbs, self.bus.gpu_peak_gbs)
        ids = step.bg_engines_admitted
        if mode == "headroom_gated" and step.tier_reason == "continuous":
            ids = self.bus.admitted_engines(gpu, step.fg_slc_bytes)
        selected = set(ids)
        demands, retentions = [gpu], [1.]
        handoffs = floor_us = 0.
        for engine in self.bus.engines:
            if engine.is_background:
                if mode != "uncoordinated" and engine.engine_id not in selected:
                    continue
                demands.append(engine.active_gbs or engine.peak_gbs)
                handoffs += engine.handoff_event_us
                floor_us = max(floor_us, engine.min_dispatch_floor_us)
            elif engine.kind != "gpu":
                demands.append(engine.active_gbs)
            else:
                continue
            retentions.append(engine.retention)
        # Independently redistribute the full pool instead of trusting the
        # admission shortcut. Both calculations use the same analytical priors.
        _, rates = self.bus.water_fill_rates(tuple(demands), tuple(retentions))
        stretch = gpu / rates[0] if gpu else 1.
        # Hand-offs serialize. Background payloads overlap the GPU window,
        # and any minimum dispatch time past that window delays completion.
        extra = handoffs * .001 + max(0., floor_us * .001 - step.predicted_gpu_ms * stretch)
        return stretch, extra

    def run(self, jobs: Iterable[Job], policy: str | None = None, *,
            bus_mode: str | None = None) -> ServeSimReport:
        policy = self.policy if policy is None else policy
        mode = self.bus_mode if bus_mode is None else bus_mode
        if policy not in POLICIES or mode not in BUS_MODES:
            raise ValueError("unknown serving policy or memory bus mode")
        trace = sorted((replace(j) for j in jobs), key=lambda j: j.arrival_ms)
        initial = {j.job_id: j.generated for j in trace}
        by_id = {j.job_id: j for j in trace}
        if len(by_id) != len(trace) or any(not j.active or j.generated >= j.gen_target
                                          or j.model_id not in self.surface.min_step_ms for j in trace):
            raise ValueError("expected unique, unfinished requests for resident models")
        for job in trace:
            final_ctx = job.ctx_len + job.prefill_rem + job.gen_target - job.generated
            self.surface.admit(job.model_id, 1, 1, final_ctx)
        scheduler = None
        if policy in POLICIES[3:]:
            bus = self.bus if mode == "headroom_gated" else replace(self.bus, engines=())
            scheduler = DynamicHeterogeneousScheduler(self.surface, bus, allow_stagger=policy == POLICIES[-1])
        else:
            rr = _Continuous(self.surface, policy != POLICIES[0], policy == POLICIES[2])
        draws = {k: Random(f"{self.seed}/{k}") for k in by_id}
        active = {}
        deliveries = {j.job_id: j.client_drain_ms for j in trace
                      if j.sla.tier == "interactive" and j.first_token_ms is not None}
        decisions, itls, gaps, ttft = [], [], [], []
        decoded = prefilled = switches = stagger = collisions = stalls = violations = 0
        max_buffered = ttft_violations = ram_violations = downshifts = 0
        max_by_tier = dict.fromkeys(("interactive", "standard", "batch"), 0.)
        switch_time = busy = bg_overhead = 0.
        static = True
        pos = 0
        now = start = trace[0].arrival_ms if trace else 0.
        previous = None

        def admit_arrivals(through_ms):
            nonlocal pos
            while pos < len(trace) and trace[pos].arrival_ms <= through_ms:
                j = trace[pos]
                j.last_step_ms = max(j.arrival_ms, j.last_step_ms)
                active[j.job_id] = j
                if scheduler:
                    scheduler.on_job_arrival(j, through_ms)
                pos += 1

        while pos < len(trace) or active:
            if not active and now < trace[pos].arrival_ms:
                now = trace[pos].arrival_ms
                previous = None
                if not scheduler:
                    rr.last = None
            admit_arrivals(now)
            tick = perf_counter_ns()
            step = scheduler.select_next_step(now) if scheduler else rr.select(active.values(), now)
            if step is None:
                wake = (scheduler.next_ready_ms if scheduler else
                        min(j.next_ready_ms for j in active.values()))
                wake = min(wake, trace[pos].arrival_ms if pos < len(trace) else inf)
                if not now < wake < inf:
                    raise RuntimeError("scheduler made no progress with ready jobs")
                now = wake
                continue
            decisions.append((perf_counter_ns() - tick) / 1000.)
            key = step.bucket
            point = self.surface.lookup_point(key.model_id, key.batch_size,
                                              key.replay_bucket_m, key.ctx_bucket)
            ram_violations += not point.fits_ram
            downshifts += step.ram_downshifted
            static &= _static(step, by_id, self.surface) and point.fits_ram
            switches += previous is not None and previous != step.model_id
            previous = step.model_id
            switch_time += step.model_switch_ms
            stagger += step.stagger_mode != StaggerMode.LOCKSTEP
            stretch, overhead = self._contention(step, mode)
            collisions += stretch > 1.05 + 1e-12
            bg_overhead += overhead
            elapsed = step.predicted_step_ms + step.predicted_gpu_ms * (stretch - 1.) + overhead
            now += elapsed
            busy += step.predicted_bw_util * step.predicted_gpu_ms
            accepted = {k: _accept(by_id[k], w, draws[k]) for k, w in
                        zip(step.decode_job_ids, step.stream_verify_m, strict=True)}
            chunks = dict(step.prefill_alloc)
            decoded += sum(accepted.values())
            prefilled += sum(chunks.values())
            for k in (*accepted, *chunks):
                j = by_id[k]
                gap = now - j.last_step_ms
                gaps.append(gap)
                max_by_tier[j.sla.tier] = max(max_by_tier[j.sla.tier], gap)
                stalls += gap > j.sla.max_stall_ms
                if k in accepted and j.sla.tier == "interactive":
                    if j.first_token_ms is None:
                        ttft.append(now - j.arrival_ms)
                        ttft_violations += ttft[-1] > j.sla.ttft_cap_ms
                    pace = j.sla.pace_ms if j.sla.target_tok_s else 0.
                    for _ in range(accepted[k]):
                        delivery = now
                        if k in deliveries:
                            delivery = max(now, deliveries[k] + pace)
                            itl = delivery - deliveries[k]
                            itls.append(itl)
                            violations += itl > j.sla.p99_itl_cap_ms + 1e-9
                        deliveries[k] = delivery
                    if pace:
                        buffered = ceil((deliveries[k] - now) / pace - 1e-9)
                        if buffered > int(j.sla.max_credit_tokens):
                            raise RuntimeError("dispatch exceeded client queue capacity")
                        max_buffered = max(max_buffered, buffered)
            # A request arriving by completion keeps the device resident.
            # Only the already-issued work in the receipt receives service.
            admit_arrivals(now)
            if scheduler:
                receipt = StepReceipt(elapsed, accepted, chunks, dispatch_id=step.dispatch_id)
                scheduler.commit_step(step, receipt, now)
            else:
                _commit_continuous(by_id, accepted, chunks, now)
            for k in accepted:
                if not by_id[k].active:
                    del active[k]
        duration = now - start
        client_duration = max(now, max(deliveries.values(), default=now)) - start
        per_ms = 1. / duration if duration else 0.
        n = max(1, len(decisions))
        fairness = jains_fairness_index(
            (j.generated - initial[j.job_id]) / (j.done_ms - j.arrival_ms) / j.sla.wfq_weight
            for j in trace)
        decisions.sort()
        itls.sort()
        gaps.sort()
        return ServeSimReport(
            policy=policy, target=self.surface.target, makespan_ms=duration,
            agg_decode_tok_s=1000 * decoded * per_ms,
            agg_total_tok_s=1000 * (decoded + prefilled) * per_ms,
            avg_dram_bw_util=busy * per_ms, user_p50_itl_ms=_percentile(itls, .50),
            user_p99_itl_ms=_percentile(itls, .99), step_p99_gap_ms=_percentile(gaps, .99),
            user_sla_viol_rate=violations / max(1, len(itls)),
            int_ttft_mean_ms=sum(ttft) / max(1, len(ttft)), jains_fairness=fairness,
            max_stall_ms=max(gaps, default=0.), stall_violations=stalls,
            switch_count=switches, switch_ovh_pct=100 * switch_time * per_ms,
            stagger_step_frac=stagger / n, zero_recompiles=static,
            bg_bus_collision_steps=collisions, bg_bus_safe_pct=100 * (1. - collisions / n),
            decision_p50_us=_percentile(decisions, .50), decision_p95_us=_percentile(decisions, .95),
            decision_p99_us=_percentile(decisions, .99), total_steps=len(decisions),
            ram_downshifts=downshifts, ram_violations=ram_violations,
            client_makespan_ms=client_duration,
            client_delivered_tok_s=1000 * decoded / client_duration if client_duration else 0.,
            max_buffered_tokens=max_buffered, ttft_violations=ttft_violations,
            max_stall_by_tier=max_by_tier, bg_dispatch_overhead_ms=bg_overhead)
