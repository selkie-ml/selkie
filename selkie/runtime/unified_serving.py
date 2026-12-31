"""Coordinate a foreground cohort and complete background chunks on one fabric."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from math import ceil, floor, inf, isfinite
from typing import Literal

from .credit_kkt import (
    RaggedPricePoint, RaggedPriceTable, RaggedTreePlan, _root_ms,
    admit_microburst_cohort, is_ragged_plan_funded, select_ragged_spec_plan, update_realized_credit,
)
from .scheduler import DynamicHeterogeneousScheduler
from .types import Job, StepDecision, StepReceipt
from .whole_chip_conc import (
    WholeChipDecision, WholeChipFabric, WorkloadDemand, admit_bg_engines,
    decide_whole_chip_schedule, evaluate_joint_f_mape, predict_n_engine_rates,
)


def simulate_n_engine_completion(
    fabric: WholeChipFabric, demands: Sequence[WorkloadDemand],
) -> tuple[tuple[float, ...], float, tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Reprice at every finish. Work is in solo ms, indexed like the demands.

    Work[0] counts the primary's work while any peer is active. The other
    two overlap vectors have a zero at index 0 and one entry per peer.
    """
    n = len(demands)
    remaining = [d.solo_ms for d in demands]
    active = list(range(n))
    finish = [inf] * n
    work = [0.] * n
    primary_work = [0.] * n
    overlap = [0.] * n
    elapsed = fabric.handoff_spatial_us / 1000 if n > 1 else 0.
    while active:
        rates = predict_n_engine_rates(fabric, [demands[i] for i in active])
        times = [remaining[i] / r if r else inf for i, r in zip(active, rates)]
        dt = min(times)
        if dt == inf:
            break
        elapsed += dt
        pending = []
        for i, rate, end in zip(active, rates, times):
            if active[0] == 0 and len(active) > 1:
                work[i] += rate * dt
                if i:
                    primary_work[i] += rates[0] * dt
                    overlap[i] += dt
            remaining[i] -= rate * dt
            if end == dt or remaining[i] <= 0:
                finish[i] = elapsed
            else:
                pending.append(i)
        active = pending
    return tuple(finish), max(finish, default=0.), tuple(work), tuple(primary_work), tuple(overlap)


@dataclass(frozen=True, slots=True)
class PrimaryCohortPlan:
    mode: Literal["single", "ragged_spec", "sibling_pair", "merge", "time_slice", "idle"]
    model_id: str
    secondary_model_id: str | None = None
    job_ids: tuple[str, ...] = ()
    secondary_job_ids: tuple[str, ...] = ()
    stream_widths: tuple[int, ...] = ()
    row_budget: int = 0
    step_decision: StepDecision | None = None
    ragged_plan: RaggedTreePlan | None = None
    ragged_price: RaggedPricePoint | None = None
    schedule_decision: WholeChipDecision | None = None
    demand: WorkloadDemand | None = None
    secondary_demand: WorkloadDemand | None = None
    predicted_gpu_ms: float = 0.
    predicted_ram_bytes: int = 0

    def overlap_window(self) -> tuple[WorkloadDemand, ...]:
        """Only include work that actually overlaps background execution."""
        if self.demand is None:
            return ()
        if self.mode == "merge":
            return (replace(self.demand, solo_ms=self.predicted_gpu_ms),)
        if self.mode == "sibling_pair" and self.secondary_demand is not None:
            return self.demand, self.secondary_demand
        return (self.demand,)


@dataclass(frozen=True, slots=True)
class BackgroundChunkPlan:
    slot_kind: Literal["accel_bg", "host_bg"]
    engine_id: str
    chunk_id: str
    demand: WorkloadDemand
    complete_chunk_units: int
    ram_bytes: int = 0
    max_unsatisfied_waits: int = 1
    payload_meta: tuple[tuple[str, object], ...] = ()

    def __post_init__(self) -> None:
        if self.slot_kind not in ("accel_bg", "host_bg"):
            raise ValueError("invalid background slot")
        if not self.complete_chunk_units >= 0 or not self.ram_bytes >= 0:
            raise ValueError("negative chunk size or memory")
        waits = self.max_unsatisfied_waits
        if type(waits) is not int or waits not in (0, 1) or (self.slot_kind == "accel_bg" and waits != 1):
            raise ValueError("invalid max_unsatisfied_waits")


@dataclass(frozen=True, slots=True)
class ServingTickPlan:
    tick_id: int
    now_ms: float
    primary: PrimaryCohortPlan
    bg_plans: tuple[BackgroundChunkPlan, ...]
    rejected_bg: tuple[tuple[str, str], ...]
    admission_decision: WholeChipDecision | None
    predicted_primary_ms: float
    predicted_union_ms: float
    predicted_serial_ms: float
    predicted_speedup: float
    predicted_primary_stretch: float
    ram_used_bytes: int
    ram_budget_bytes: int
    max_unsatisfied_gpu_waits: int


@dataclass(frozen=True, slots=True)
class EngineWipeStatus:
    engine_role: str
    engine_id: str
    verified_zero: bool
    verify_zero_status: int
    residency_detached: bool
    allocation_count: int
    wiped_allocation_count: int
    live_resources: dict[str, int]
    wiped_bytes: int
    quarantined: bool
    detail: str = ""

    @property
    def verify_zero_u64(self) -> int:
        return self.verify_zero_status

    @property
    def clean(self) -> bool:
        return (self.verified_zero and self.verify_zero_status == 0 and self.residency_detached
                and self.allocation_count == 0 and not self.quarantined
                and all(v == 0 for v in self.live_resources.values()))

    @staticmethod
    def failed(role: str, engine_id: str, error: BaseException) -> EngineWipeStatus:
        try:
            detail = str(error)
        except BaseException:
            detail = type(error).__name__
        return EngineWipeStatus(role, engine_id, False, 1, False, 1, 0, {"teardown_error": 1}, 0, True, detail)


def verify_all_engines_clean(statuses: Sequence[EngineWipeStatus]) -> bool:
    return bool(statuses) and all(s.clean for s in statuses)


@dataclass(frozen=True, slots=True)
class TickExecutionResult:
    tick_id: int
    primary_ms: float
    union_ms: float
    serial_ms: float
    realized_stretch: float
    combined_speedup: float
    accepted_tokens: dict[str, int]
    prefilled_tokens: dict[str, int]
    bg_completed: tuple[str, ...]
    bg_outputs_verified: bool
    itl_violations: int = 0
    ttft_violations: int = 0
    error: str | None = None
    wipe_statuses: tuple[EngineWipeStatus, ...] = ()


class UnifiedTeardownError(RuntimeError):
    def __init__(self, message: str, *, original_error: BaseException | None,
                 wipe_statuses: tuple[EngineWipeStatus, ...]):
        super().__init__(message)
        self.original_error = original_error
        self.wipe_statuses = wipe_statuses


@dataclass(slots=True)
class ServerMetrics:
    arrival_ms: dict[str, float] = field(default_factory=dict)
    first_token_ms: dict[str, float] = field(default_factory=dict)
    last_delivery_ms: dict[str, float] = field(default_factory=dict)
    itl_samples_ms: list[float] = field(default_factory=list)
    ttft_samples_ms: list[float] = field(default_factory=list)
    itl_violations: int = 0
    ttft_violations: int = 0
    total_ticks: int = 0
    total_accepted_tokens: int = 0
    total_prefilled_tokens: int = 0
    serial_ms_sum: float = 0.
    union_ms_sum: float = 0.
    stretch_observations: list[tuple[tuple[WorkloadDemand, ...], float]] = field(default_factory=list)

    def register(self, job: Job) -> None:
        self.arrival_ms[job.job_id] = job.arrival_ms
        if job.first_token_ms is not None:
            self.first_token_ms[job.job_id] = job.first_token_ms
            self.last_delivery_ms[job.job_id] = max(job.first_token_ms, job.last_step_ms)

    def delivery(self, job: Job, now_ms: float) -> None:
        """A receipt with several accepted tokens is one delivery event."""
        jid = job.job_id
        if jid not in self.first_token_ms:
            self.first_token_ms[jid] = now_ms
            latency = now_ms - self.arrival_ms[jid]
            self.ttft_samples_ms.append(latency)
            self.ttft_violations += latency > job.sla.ttft_cap_ms
        else:
            gap = now_ms - self.last_delivery_ms[jid]
            self.itl_samples_ms.append(gap)
            self.itl_violations += gap > job.sla.p99_itl_cap_ms
        self.last_delivery_ms[jid] = now_ms

    def snapshot(self, fabric: WholeChipFabric | None = None) -> dict:
        gaps = sorted(self.itl_samples_ms)
        ni, nt = len(gaps), len(self.ttft_samples_ms)
        mape = None
        if fabric is not None and self.stretch_observations:
            mape = evaluate_joint_f_mape(fabric, self.stretch_observations)["mape_pct"]
        return dict(
            total_ticks=self.total_ticks, total_accepted_tokens=self.total_accepted_tokens,
            total_prefilled_tokens=self.total_prefilled_tokens, itl_samples=ni, ttft_samples=nt,
            itl_violations=self.itl_violations, ttft_violations=self.ttft_violations,
            itl_violation_rate_pct=100 * self.itl_violations / ni if ni else 0.,
            ttft_violation_rate_pct=100 * self.ttft_violations / nt if nt else 0.,
            p50_itl_ms=gaps[ceil(.50 * ni) - 1] if ni else 0.,
            p99_itl_ms=gaps[ceil(.99 * ni) - 1] if ni else 0.,
            max_itl_ms=gaps[-1] if ni else 0.,
            mean_ttft_ms=sum(self.ttft_samples_ms) / nt if nt else 0.,
            serial_ms_sum=self.serial_ms_sum, union_ms_sum=self.union_ms_sum,
            combined_speedup=self.serial_ms_sum / self.union_ms_sum if self.union_ms_sum else 0.,
            stretch_mape_pct=mape,
        )


def _complete_work(demand: WorkloadDemand, work: float) -> float:
    size = demand.chunk_ms
    return size * floor(work / size + 1e-12) if size else work


class UnifiedWholeChipServer:
    """Plan at tick boundaries and charge service only from execution receipts."""

    def __init__(
        self, fabric: WholeChipFabric, *, primary_engine_id: str | None = None,
        scheduler: DynamicHeterogeneousScheduler | None = None,
        ragged_table: RaggedPriceTable | None = None, ram_budget_bytes: int = 0,
        max_primary_stretch: float = 1.08, max_unsatisfied_gpu_waits: int = 1,
        row_budgets: tuple[int, ...] = (16, 32, 64), accel_min_chunk_units: int = 256,
    ):
        if type(max_unsatisfied_gpu_waits) is not int or max_unsatisfied_gpu_waits != 1:
            raise ValueError("max_unsatisfied_gpu_waits must be 1")
        if not max_primary_stretch >= 1 or not ram_budget_bytes >= 0 or not accel_min_chunk_units >= 0:
            raise ValueError("invalid stretch, memory or chunk limit")
        self.fabric = fabric
        self._engine_ids = {e.engine_id for e in fabric.engines}
        self.primary_engine_id = fabric.engines[0].engine_id if primary_engine_id is None else primary_engine_id
        if self.primary_engine_id not in self._engine_ids:
            raise ValueError("unknown primary engine")
        self.scheduler = scheduler
        self.ragged_table = ragged_table
        self.ram_budget_bytes = ram_budget_bytes
        self.max_primary_stretch = max_primary_stretch
        self.max_unsatisfied_gpu_waits = max_unsatisfied_gpu_waits
        self.row_budgets = row_budgets
        self.accel_min_chunk_units = accel_min_chunk_units
        self.jobs: dict[str, Job] = {}
        self.metrics = ServerMetrics()
        self.quarantined = False
        self._tick_id = 0
        self._issued_plan: ServingTickPlan | None = None
        self._last_recorded_tick_id: int = 0

    def register_job(self, job: Job, now_ms: float) -> None:
        if job.job_id in self.jobs:
            raise ValueError("duplicate job_id")
        if self.scheduler is not None:
            self.scheduler.on_job_arrival(job, now_ms)
        self.jobs[job.job_id] = job
        self.metrics.register(job)

    def _primary(
        self, now: float, demand: WorkloadDemand | None, sibling: WorkloadDemand | None,
        sibling_jobs: Sequence[Job], mergeable: bool, merged_ms: float | None,
        use_ragged: bool, ram: int, branching: bool,
    ) -> PrimaryCohortPlan:
        if demand is not None and sibling is not None:
            schedule = decide_whole_chip_schedule(self.fabric, demand, sibling,
                                                   mergeable=mergeable, merged_solo_ms=merged_ms)
            mode = "sibling_pair" if schedule.mode == "spatial" else schedule.mode
            return PrimaryCohortPlan(
                mode, demand.name, sibling_jobs[0].model_id if sibling_jobs else sibling.name,
                secondary_job_ids=tuple(j.job_id for j in sibling_jobs),
                schedule_decision=schedule, demand=demand, secondary_demand=sibling,
                predicted_gpu_ms=schedule.predicted_union_ms, predicted_ram_bytes=ram)

        table = self.ragged_table
        if use_ragged and table is not None:
            ready = [j for j in self.jobs.values() if j.active and j.arrival_ms <= now
                     and not j.prefill_rem and j.generated < j.gen_target and j.available_tokens(now)]
            cohort = admit_microburst_cohort(ready, lambda group: _root_ms(group, table), now_ms=now)
            jobs, tree, price = select_ragged_spec_plan(
                cohort, table, row_budgets=self.row_budgets, now_ms=now, allow_branching=branching)
            funded = (tree is not None and price is not None
                      and is_ragged_plan_funded(ready, jobs, tree, price, table, now_ms=now))
            if tree is not None and price is not None and not funded:
                jobs, tree, price = select_ragged_spec_plan(
                    cohort, table, row_budgets=(), now_ms=now, allow_branching=False, max_depth_cap=0)
                funded = (tree is not None and price is not None
                          and is_ragged_plan_funded(ready, jobs, tree, price, table, now_ms=now))
            if funded:
                demand = demand or WorkloadDemand(price.model_id, self.primary_engine_id,
                                                  price.wall_ms, price.dram_bytes / (price.wall_ms * 1e6))
                return PrimaryCohortPlan(
                    "ragged_spec", price.model_id, job_ids=tuple(j.job_id for j in jobs),
                    stream_widths=tree.stream_widths, row_budget=tree.bucket_rows,
                    ragged_plan=tree, ragged_price=price, demand=demand,
                    predicted_gpu_ms=price.gpu_ms, predicted_ram_bytes=ram)

        if self.scheduler is not None and self.scheduler.jobs:
            step = self.scheduler.select_next_step(now)
            if step is not None:
                demand = demand or WorkloadDemand(step.model_id, self.primary_engine_id,
                                                  step.predicted_step_ms, step.predicted_dram_gbs)
                return PrimaryCohortPlan(
                    "single", step.model_id, job_ids=step.decode_job_ids + tuple(j for j, _ in step.prefill_alloc),
                    stream_widths=step.stream_verify_m, row_budget=sum(step.stream_verify_m),
                    step_decision=step, demand=demand, predicted_gpu_ms=step.predicted_gpu_ms,
                    predicted_ram_bytes=ram)

        if demand is None:
            return PrimaryCohortPlan("idle", "", predicted_ram_bytes=ram)
        return PrimaryCohortPlan("single", demand.name, demand=demand,
                                 predicted_gpu_ms=demand.solo_ms, predicted_ram_bytes=ram)

    def _sibling_trial(
        self, jobs: tuple[WorkloadDemand, ...], prev_union: float, serial: float,
    ) -> WholeChipDecision | None:
        rates = predict_n_engine_rates(self.fabric, jobs)
        if not all(r > 0 for r in rates):
            return None
        finish, union, work, primary_work, overlap = simulate_n_engine_completion(self.fabric, jobs)
        hs = self.fabric.handoff_spatial_us / 1000
        ht = self.fabric.handoff_timeslice_us / 1000
        if union >= prev_union + jobs[-1].solo_ms + ht:
            return None
        for i, d in enumerate(jobs[:2]):
            limit = min(self.max_primary_stretch, d.max_stretch) if d.is_primary_sla else self.max_primary_stretch
            if finish[i] > d.solo_ms * limit:
                return None
        if any(d.chunk_ms and not _complete_work(d, w) for d, w in zip(jobs, work)):
            return None
        if jobs[0].chunk_ms or jobs[-1].chunk_ms:
            wa = _complete_work(jobs[0], primary_work[-1])
            wb = _complete_work(jobs[-1], work[-1])
            if min(wa, wb) <= 0 or wa + wb - overlap[-1] <= hs - ht:
                return None
        return WholeChipDecision("spatial", rates, tuple(d.engine_id for d in jobs[2:]),
                                 "within both stretch limits", union, serial, serial / union)

    def plan_tick(
        self, now_ms: float, *, primary_demand: WorkloadDemand | None = None,
        manual_job_ids: Sequence[str] = (),
        sibling_demand: WorkloadDemand | None = None, sibling_jobs: Sequence[Job] = (),
        sibling_mergeable: bool = False, merged_solo_ms: float | None = None,
        bg_candidates: Sequence[BackgroundChunkPlan] = (), use_ragged_kkt: bool = False,
        active_ram_bytes: int = 0, primary_ram_bytes: int = 0, allow_branching: bool = True,
    ) -> ServingTickPlan:
        if self.quarantined:
            raise RuntimeError("server is quarantined")
        if active_ram_bytes < 0 or primary_ram_bytes < 0:
            raise ValueError("negative resident memory")
        # Coarse prefill/decode and verify/draft callbacks own their request IDs.
        # Bind them at admission so receipt validation never trusts returned IDs.
        if manual_job_ids:
            if (self.scheduler is not None or use_ragged_kkt or primary_demand is None
                    or sibling_demand is not None or isinstance(manual_job_ids, str)
                    or any(not isinstance(j, str) or not j for j in manual_job_ids)
                    or len(set(manual_job_ids)) != len(manual_job_ids)):
                raise ValueError("expected distinct manual job IDs for a single explicit demand")
        primary = self._primary(now_ms, primary_demand, sibling_demand, sibling_jobs, sibling_mergeable,
                                merged_solo_ms, use_ragged_kkt, primary_ram_bytes, allow_branching)
        if manual_job_ids:
            primary = replace(primary, job_ids=tuple(manual_job_ids))
        base = primary.overlap_window()
        schedule = primary.schedule_decision
        ht = self.fabric.handoff_timeslice_us / 1000
        solo = base[0].solo_ms if base else 0.
        union = schedule.predicted_union_ms if schedule else solo
        serial = schedule.predicted_serial_ms if schedule else solo
        ram = active_ram_bytes + primary_ram_bytes
        busy = {d.engine_id for d in base}
        admitted: list[BackgroundChunkPlan] = []
        rejected: list[tuple[str, str]] = []
        admission = None
        for cand in bg_candidates:
            if cand.engine_id not in self._engine_ids or cand.demand.engine_id not in self._engine_ids:
                reason = "unknown_engine"
            elif cand.engine_id in busy:
                reason = "engine_busy"
            elif cand.engine_id != cand.demand.engine_id:
                reason = "engine_mismatch"
            elif cand.slot_kind == "accel_bg" and cand.complete_chunk_units < self.accel_min_chunk_units:
                reason = "below_min_chunk_units"
            elif self.ram_budget_bytes and ram + cand.ram_bytes > self.ram_budget_bytes:
                reason = "ram_budget_exceeded"
            else:
                reason = ""
            if reason:
                rejected.append((cand.chunk_id, reason))
                continue

            # Each eligible engine gets one proposal. Only winners consume RAM.
            busy.add(cand.engine_id)
            extra = cand.demand.solo_ms + (ht if base or admitted else 0.)
            if not base:
                union = max(union, cand.demand.solo_ms)
            else:
                peers = (*(c.demand for c in admitted), cand.demand)
                if len(base) == 2:
                    trial = self._sibling_trial(base + peers, union, serial + extra)
                else:
                    trial = admit_bg_engines(self.fabric, base[0], peers,
                                             max_primary_stretch=self.max_primary_stretch)
                if trial is None or cand.engine_id not in trial.bg_admitted:
                    rejected.append((cand.chunk_id, "no_safe_overlap"))
                    continue
                admission = trial
                union = trial.predicted_union_ms
                if primary.mode == "time_slice" and primary.secondary_demand is not None:
                    union += primary.secondary_demand.solo_ms + ht
            serial += extra
            ram += cand.ram_bytes
            admitted.append(cand)

        primary_ms = 0.
        if base:
            jobs = base + tuple(c.demand for c in admitted)
            primary_ms = simulate_n_engine_completion(self.fabric, jobs)[0][0]
        self._tick_id += 1
        plan = ServingTickPlan(
            self._tick_id, now_ms, primary, tuple(admitted), tuple(rejected), admission,
            primary_ms, union, serial, serial / union if union else 1., primary_ms / solo if solo else 1.,
            ram, self.ram_budget_bytes, int(any(c.slot_kind == "accel_bg" for c in admitted)))
        self._issued_plan = plan
        return plan

    def _stage_ragged(self, primary: PrimaryCohortPlan, accepted: dict[str, int],
                      prefilled: dict[str, int], now_ms: float) -> list[tuple[Job, Job]]:
        widths = dict(zip(primary.job_ids, primary.stream_widths, strict=True))
        if len(widths) != len(primary.job_ids) or accepted.keys() - widths.keys() or prefilled:
            raise ValueError("invalid ragged cohort or token keys")
        staged = []
        tree = primary.ragged_plan
        for i, (jid, width) in enumerate(widths.items()):
            job = self.jobs.get(jid)
            if job is None or not job.active or job.prefill_rem or job.model_id != primary.model_id:
                raise ValueError("ragged stream does not match an active decode job")
            limit = min(width, job.gen_target - job.generated)
            if tree is not None:
                # Only one root-to-leaf path can be emitted, even with siblings.
                limit = min(limit, 1 + max(node.depth for node in tree.nodes_by_stream[i]))
            count = accepted.get(jid, 0)
            if count > limit:
                raise ValueError("receipt exceeds ragged stream capacity")
            clone = replace(job)
            update_realized_credit(clone, now_ms, count)
            clone.ctx_len += count
            staged.append((job, clone))
        return staged

    def record_tick(self, plan: ServingTickPlan, receipt: TickExecutionResult, now_ms: float) -> None:
        """Validate the whole receipt before committing service and consuming the plan."""
        if self.quarantined:
            raise RuntimeError("server is quarantined")
        if (self._issued_plan is None or plan is not self._issued_plan
                or type(receipt.tick_id) is not int or receipt.tick_id != plan.tick_id
                or plan.tick_id <= self._last_recorded_tick_id):
            raise ValueError("stale, foreign or mismatched tick")

        accepted = dict(receipt.accepted_tokens)
        prefilled = dict(receipt.prefilled_tokens)
        times = (now_ms, receipt.primary_ms, receipt.union_ms, receipt.serial_ms, receipt.realized_stretch)
        if (any(type(t) not in (int, float) or not isfinite(t) or t < 0 for t in times)
                or not now_ms >= plan.now_ms):
            raise ValueError("invalid completion time, duration or stretch")
        if any(type(n) is not int or n < 0 for counts in (accepted, prefilled) for n in counts.values()):
            raise ValueError("invalid token count")

        primary = plan.primary
        step = primary.step_decision
        staged = []
        if receipt.error is not None:
            if accepted or prefilled:
                raise ValueError("failed ticks cannot report tokens")
        elif step is not None and self.scheduler is not None:
            widths = dict(zip(step.decode_job_ids, step.stream_verify_m, strict=True))
            chunks = dict(step.prefill_alloc)
            for counts, limits in ((accepted, widths), (prefilled, chunks)):
                if any(jid not in limits or n > limits[jid] for jid, n in counts.items()):
                    raise ValueError("receipt exceeds dispatched work")
            self.scheduler.commit_step(step, StepReceipt(
                actual_ms=receipt.primary_ms, accepted_tokens=accepted,
                prefilled_tokens=prefilled, dispatch_id=step.dispatch_id), now_ms)
        elif primary.mode == "ragged_spec":
            staged = self._stage_ragged(primary, accepted, prefilled, now_ms)
        else:
            allowed = set(primary.job_ids) | set(primary.secondary_job_ids)
            if accepted.keys() - allowed or prefilled.keys() - allowed:
                raise ValueError("receipt includes unscheduled jobs")

        # Preserve references held by callers and the scheduler.
        for job, clone in staged:
            job.generated = clone.generated
            job.first_token_ms = clone.first_token_ms
            job.last_step_ms = clone.last_step_ms
            job.client_drain_ms = clone.client_drain_ms
            job.ctx_len = clone.ctx_len
        metrics = self.metrics
        if receipt.error is None:
            # Metrics own a separate delivery clock, so a scheduler write to
            # the job's first-token time cannot hide the first receipt.
            for jid, count in accepted.items():
                if count > 0 and jid in self.jobs:
                    metrics.delivery(self.jobs[jid], now_ms)
            metrics.total_accepted_tokens += sum(accepted.values())
            metrics.total_prefilled_tokens += sum(prefilled.values())
            if primary.demand is not None and (plan.bg_plans or primary.mode == "sibling_pair"):
                jobs = primary.overlap_window() + tuple(c.demand for c in plan.bg_plans)
                metrics.stretch_observations.append((jobs, receipt.realized_stretch))
        metrics.total_ticks += 1
        metrics.serial_ms_sum += receipt.serial_ms
        metrics.union_ms_sum += receipt.union_ms
        self._last_recorded_tick_id = plan.tick_id
        self._issued_plan = None

    def execute_with_fail_closed_teardown(
        self, plan: ServingTickPlan, run_fn: Callable[[ServingTickPlan], TickExecutionResult],
        teardown_fns: Sequence[tuple[str, str, Callable[[], EngineWipeStatus]]], *,
        teardown_always: bool = False,
    ) -> TickExecutionResult:
        error = None
        try:
            if self.quarantined:
                raise RuntimeError("server is quarantined")
            result = run_fn(plan)
            if not teardown_always:
                return result
        except BaseException as exc:
            error = exc

        statuses = []
        for role, engine_id, close in teardown_fns:
            try:
                status = close()
                if not isinstance(status, EngineWipeStatus):
                    raise TypeError("missing wipe status")
            except BaseException as exc:
                status = EngineWipeStatus.failed(role, engine_id, exc)
            statuses.append(status)
        if not verify_all_engines_clean(statuses):
            self.quarantined = True
        if error is not None or self.quarantined:
            raise UnifiedTeardownError("execution or teardown failed", original_error=error,
                                       wipe_statuses=tuple(statuses)) from error
        return replace(result, wipe_statuses=tuple(statuses))
