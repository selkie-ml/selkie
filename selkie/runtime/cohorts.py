"""Form same-model batches, splitting decodes only when justified by cost."""
from dataclasses import dataclass
from math import inf
from typing import Iterable

from ..lower.stagger import compute_cache_eviction_pressure
from .fairness import stall_slack_ms
from .types import Job

def cohort_cache_delta(hw, *, contexts, shared_prefix, streams, bytes_per_token,
                       history_bytes, reuse_dist_bytes, layers, partials_per_layer,
                       external_bytes):
    """Incremental DRAM bytes and milliseconds relative to the unmodified graph.

    Compare the mixed/prefix-fused graph against the matched no-prefix,
    no-mixing graph with identical partials and reuse distance, then subtract
    fused prefix read savings.
    """
    common = min(shared_prefix, min(contexts, default=shared_prefix))
    saved = round(common * (streams - 1) * bytes_per_token)
    short = sum(c for c in contexts if c <= 4096) if contexts and max(contexts) > 4096 else 0
    victim = round(max(short, common) * bytes_per_token)
    live = 2 * layers * partials_per_layer
    base_kv = max(0, round(history_bytes))
    baseline = compute_cache_eviction_pressure(
        hw, live_buffer_bytes=live, reuse_dist_bytes=reuse_dist_bytes,
        victim_hot_bytes=0, total_kv_bytes=base_kv,
        layers=layers, partials_per_layer_bytes=partials_per_layer,
        external_cache_pressure_bytes=external_bytes)
    pressure = compute_cache_eviction_pressure(
        hw, live_buffer_bytes=live, reuse_dist_bytes=reuse_dist_bytes,
        victim_hot_bytes=victim, total_kv_bytes=max(0, base_kv - saved),
        layers=layers, partials_per_layer_bytes=partials_per_layer,
        external_cache_pressure_bytes=external_bytes)
    delta_spill = live * (baseline.direct_hit_rate - pressure.direct_hit_rate)
    evicted = victim * (pressure.baseline_victim_hit_rate - pressure.post_victim_hit_rate)
    saved_ms = saved / (hw.memory.main_level().read_gbs * 1e6)
    delta_tax_ms = pressure.total_eviction_tax_ms - baseline.total_eviction_tax_ms
    return delta_spill + evicted - saved, delta_tax_ms - saved_ms


@dataclass(slots=True)
class MicroBurstState:
    active_model: str | None = None
    active_cohort_key: tuple[str, int] | None = None
    burst_remaining: int = 0
    dwell_ms: float = 0.
    max_burst_k: int = 5
    dwell_budget_ms: float = 60.


@dataclass(slots=True)
class Cohort:
    key: tuple[str, int]
    model_id: str
    ctx_bucket_id: int
    jobs: list[Job]
    max_ctx: int
    has_interactive: bool
    min_vt: float
    min_stall_slack: float


def form_cohorts(ready_jobs: Iterable[Job], surface, now_ms: float, *,
                 allow_stagger: bool = True) -> list[Cohort]:
    """Bucket IDs 0/1 denote short (or merged) and long contexts.

    Price the prompt suffixes alongside their corresponding decode groups
    so the deadline comparison includes both service orders and padding.
    """
    by_model = {}
    for job in ready_jobs:
        if job.active and job.arrival_ms <= now_ms:
            by_model.setdefault(job.model_id, []).append(job)

    cohorts = []
    for model, jobs in by_model.items():
        short, long, prompts = [], [], []
        for job in jobs:
            if job.prefill_rem:
                prompts.append(job)
            else:
                (short if job.ctx_len <= 4096 else long).append(job)
        if short and long and surface.should_split_cohort(
                model, short, long, allow_stagger=allow_stagger,
                now_ms=now_ms, prefill_jobs=prompts):
            groups = ((0, [j for j in jobs if j.ctx_len <= 4096]),
                      (1, [j for j in jobs if j.ctx_len > 4096]))
        else:
            groups = ((int(bool(long) and not short), jobs),)
        for index, group in groups:
            slack = min((stall_slack_ms(j, now_ms) for j in group
                         if j.sla.tier != "interactive"), default=inf)
            cohorts.append(Cohort(
                (model, index), model, index, group, max(j.ctx_len for j in group),
                any(j.sla.tier == "interactive" for j in group),
                min(j.virtual_finish for j in group), slack,
            ))
    return cohorts
