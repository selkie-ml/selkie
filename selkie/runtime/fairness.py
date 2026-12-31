"""Time-based fairness, deadline accounting and offline capacity checks."""

from dataclasses import dataclass
from enum import Enum
from math import inf
from typing import Iterable, Mapping, Sequence

from .types import Job, PREFILL_CHUNKS, _amount, _uint


class FairnessPolicy(str, Enum):
    WFQ_SFQ = "wfq_sfq"
    DRR = "drr"


@dataclass(frozen=True, slots=True)
class SchedulabilityReport:
    feasible: bool
    interactive_util: float
    slack_window_ms: float
    max_rescue_ms: float
    joint_util: float
    warn_window_ms: float
    reasons: tuple[str, ...]


def interactive_slack_ms(job: Job, now_ms: float, *, itl_margin_frac: float = .40,
                         est_remaining_prefill_ms: float = 0.) -> float:
    if job.sla.tier != "interactive":
        return inf
    if job.first_token_ms is None:
        return job.arrival_ms + job.sla.ttft_cap_ms - now_ms - est_remaining_prefill_ms
    return max(job.first_token_ms, job.client_drain_ms) + job.sla.p99_itl_cap_ms * itl_margin_frac - now_ms


def stall_slack_ms(job: Job, now_ms: float) -> float:
    return job.last_step_ms + job.sla.max_stall_ms - now_ms


def slack_safe(step_ms: float, step_model: str, step_job_ids: set[str] | frozenset[str],
               interactive_jobs: list[Job], now_ms: float, switch_ms: float,
               recovery_by_job: Mapping[str, tuple[frozenset[str], float]], *,
               jitter_ms: float = 2.) -> bool:
    """Reference EDF check. Each recovery batch is charged once, in deadline order.

    Each job maps to its fast plan's actual members and wall price. The
    scheduler caches equivalent prefix and suffix bounds during refresh.
    """
    queue = {}
    for job in interactive_jobs:
        if (not job.active or job.job_id in step_job_ids
                or job.sla.tier != "interactive" or job.arrival_ms > now_ms):
            continue
        recovery = recovery_by_job.get(job.job_id)
        if not recovery:
            return False
        members, wall = recovery
        if job.job_id not in members or not _amount(wall) or not wall:
            return False
        deadline = min(interactive_slack_ms(job, now_ms), stall_slack_ms(job, now_ms))
        key = (job.model_id, frozenset(members))
        old_deadline, old_wall = queue.get(key, (inf, wall))
        if wall != old_wall:
            return False
        queue[key] = min(deadline, old_deadline), wall
    for (model, _), (deadline, wall) in sorted(queue.items(), key=lambda item: item[1][0]):
        step_ms += wall + jitter_ms + (switch_ms if model != step_model else 0.)
        if step_ms > deadline:
            return False
        step_model = model
    return True


def update_token_credit(job: Job, now_ms: float, accepted: int) -> None:
    """Keep produced tokens on the client clock, discarding old debt and excess credit."""
    if not _uint(accepted):
        raise ValueError("invalid acceptance count")
    pace = job.sla.pace_ms
    if not accepted:
        return
    if pace == inf:
        job.client_drain_ms = now_ms
        return
    previous = job.client_drain_ms + pace if job.client_drain_ms or job.generated else now_ms
    job.client_drain_ms = min(now_ms + int(job.sla.max_credit_tokens) * pace,
                              max(previous, now_ms) + (accepted - 1) * pace)


def init_job_virtual_time(job: Job, system_vt: float) -> None:
    job.virtual_start = job.virtual_finish = max(system_vt, job.virtual_finish)


def charge_sfq_step(jobs: Sequence[Job], step_total_ms: float,
                    solo_costs_ms: Sequence[float] | dict[str, float]) -> None:
    """Charge shared elapsed time in proportion to each stream's solo price."""
    if isinstance(solo_costs_ms, dict):
        solo_costs_ms = [solo_costs_ms[j.job_id] for j in jobs]
    if (len(jobs) != len(solo_costs_ms) or not _amount(step_total_ms)
            or not all(map(_amount, solo_costs_ms))):
        raise ValueError("invalid service costs")
    if not jobs:
        return
    total = sum(solo_costs_ms)
    for j, solo in zip(jobs, solo_costs_ms):
        share = solo / total if total else 1. / len(jobs)
        j.virtual_start = j.virtual_finish = j.virtual_start + step_total_ms * share / j.sla.wfq_weight


def pack_prefill_chunks(pf_jobs: Iterable[Job], total_cap: int, now_ms: float, *,
                        quantum: int = 8) -> tuple[tuple[str, int], ...]:
    """Rotate by quantum. The static bucket owns padding, never a job."""
    if not _uint(total_cap) or not _uint(quantum) or not quantum:
        raise ValueError("invalid prefill cap or quantum")
    cap = max(n for n in PREFILL_CHUNKS if n <= total_cap)
    if not cap:
        return ()
    waiting = [j for j in pf_jobs if j.active and j.prefill_rem and j.arrival_ms <= now_ms]
    if not waiting:
        return ()
    if len({j.job_id for j in waiting}) != len(waiting):
        raise ValueError("duplicate prefill job")
    waiting.sort(key=lambda j: (not (j.sla.tier == "interactive" and j.first_token_ms is None),
                                stall_slack_ms(j, now_ms), j.virtual_start))
    target = min(cap, sum(j.prefill_rem for j in waiting))
    packed = {}
    remaining = target
    while remaining:
        for job in waiting:
            used = packed.get(job.job_id, 0)
            take = min(job.prefill_rem - used, quantum, remaining)
            if take:
                packed[job.job_id] = used + take
                remaining -= take
                if not remaining:
                    break
    return tuple(packed.items())


def jains_fairness_index(values: Iterable[float]) -> float:
    """Measure nonnegative service shares, treating an idle system as balanced."""
    samples = tuple(values)
    if not all(map(_amount, samples)):
        raise ValueError("invalid service shares")
    squared = sum(x * x for x in samples)
    return sum(samples) ** 2 / (len(samples) * squared) if squared else 1.


def check_schedulability(jobs: Iterable[Job], surface) -> SchedulabilityReport:
    """Conservative solo-service screen with no speculative acceptance assumptions.

    Reserve one root per target interval (at least one per interactive ITL
    cap) and one rescue per stall interval. A full client buffer must allow
    a rescue and return to the interactive stream, including switch costs.
    This is a steady-state screen, not a guarantee for an arrival burst.
    """
    active = [j for j in jobs if j.active]
    switch = surface.model_switch_ms if len({j.model_id for j in active}) > 1 else 0.
    interactive = rescue_util = max_rescue = 0.
    window = inf
    reasons = []
    for j in active:
        sla = j.sla
        ctx = max(1, j.ctx_len)
        prefill = 8 if j.prefill_rem else 0
        cost = surface.estimate_step(j.model_id, 1, 1, ctx, prefill)[0] + switch
        if sla.tier == "interactive":
            if sla.target_tok_s and sla.pace_ms > sla.p99_itl_cap_ms:
                reasons.append("interactive pacing interval exceeds the ITL cap")
            elif (sla.target_tok_s and int(sla.max_credit_tokens) == 0
                  and sla.pace_ms + cost > sla.p99_itl_cap_ms):
                reasons.append("zero-credit interactive pacing plus step cost exceeds the ITL cap")
            if sla.target_tok_s and sla.pace_ms > sla.max_stall_ms:
                reasons.append("interactive pacing interval exceeds the stall cap")
            elif (sla.target_tok_s and int(sla.max_credit_tokens) == 0
                    and sla.pace_ms + cost > sla.max_stall_ms):
                reasons.append("zero-credit interactive pacing plus step cost exceeds the stall cap")
            interactive += cost / min(sla.pace_ms, sla.p99_itl_cap_ms)
            credit = sla.max_credit_tokens * sla.pace_ms if sla.target_tok_s else 0.
            available = credit + .40 * sla.p99_itl_cap_ms - cost - 2.
            window = min(window, max(0., available))
        else:
            max_rescue = max(max_rescue, cost)
            rescue_util += cost / min(sla.pace_ms, sla.max_stall_ms)

    joint = interactive + rescue_util
    if interactive >= 1:
        reasons.append("interactive demand reaches or exceeds capacity")
    if window < max_rescue:
        reasons.append("the longest rescue exceeds the interactive slack window")
    if joint > 1:
        reasons.append("combined service demand exceeds capacity")
    # Warn early enough to repay interactive service incurred during a rescue.
    warning = max_rescue / (1. - interactive) if interactive < 1 else inf
    return SchedulabilityReport(not reasons, interactive, window, max_rescue,
                                joint, warning, tuple(reasons))
