"""CPU-only serving, concurrent dispatch and teardown contracts."""

import ast
from concurrent.futures import wait
from dataclasses import asdict, replace
from math import inf
from pathlib import Path
import sys
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from selkie.backends.apple_ane.gpu_bridge import AneGpuWipeReceipt
from selkie.backends.base import WipeReceipt
from selkie.backends.metal4.multi_cb_runner import MultiCbWipeReceipt
from selkie.backends.metal4.whole_m5u_serving import (
    WholeM5UServingRuntime, default_m5u_whole_chip_fabric, wipe_status_from_ane_bridge,
    wipe_status_from_cpu_sme, wipe_status_from_metal4, wipe_status_from_multi_cb,
)
from selkie.cli import _imports
from selkie.hw_knowledge import reference_hw_knowledge
from selkie.models import llama3_8b
from selkie.runtime import (
    BackgroundChunkPlan, CostSurface, DynamicHeterogeneousScheduler, EngineWipeStatus,
    Job, RaggedPricePoint, RaggedPriceTable, SLAConfig, ServerMetrics, SpecCurve,
    TickExecutionResult, UnifiedTeardownError, UnifiedWholeChipServer, allocate_ragged_trees,
    simulate_n_engine_completion, verify_all_engines_clean,
)
from selkie.runtime.whole_chip_conc import (
    WorkloadDemand, admit_bg_engines, decide_whole_chip_schedule, fabric_from_hardware_knowledge,
)
from selkie.speculate.tier0 import ByteTable, Tier0Speculator


M1 = WorkloadDemand("decode", "gpu", 9.02, 435., 40, is_primary_sla=True, max_stretch=1.08)
M8 = replace(M1, solo_ms=3.54, dram_gbs=1108., threads_or_tgs=160)
CPU = BackgroundChunkPlan("host_bg", "cpu", "cpu12", WorkloadDemand("host", "cpu", 3.5, 450., 12), 12, 40)
ANE = BackgroundChunkPlan("accel_bg", "accel", "sp512", WorkloadDemand("wide", "accel", 7.75, 64., 2), 512, 40)
SP32 = replace(ANE, chunk_id="sp32", demand=WorkloadDemand("narrow", "accel", 2.59, 276.5, 2),
               complete_chunk_units=32)


def _receipt(plan, accepted=None, prefilled=None):
    return TickExecutionResult(
        plan.tick_id, plan.predicted_primary_ms, plan.predicted_union_ms, plan.predicted_serial_ms,
        plan.predicted_primary_stretch, plan.predicted_speedup, accepted or {}, prefilled or {},
        tuple(c.chunk_id for c in plan.bg_plans), bg_outputs_verified=True,
    )


def test_completion_handoff_tail_zero_rates_and_empty():
    fabric = replace(default_m5u_whole_chip_fabric(), handoff_spatial_us=250.)
    assert simulate_n_engine_completion(fabric, ()) == ((), 0., (), (), ())
    # With no bandwidth contention, the smaller two finish at 2 and 5 ms.
    jobs = tuple(replace(d, solo_ms=t, dram_gbs=0.)
                 for d, t in zip((M1, CPU.demand, ANE.demand), (5., 2., 9.)))
    finish, wall, work, primary, duration = simulate_n_engine_completion(fabric, jobs)
    assert finish == (5.25, 2.25, 9.25) and wall == 9.25
    assert work[1:] == primary[1:] == duration[1:] == (2., 5.)
    staged = replace(fabric, requires_explicit_staging=True)
    blocked = replace(M1, staging_bytes=1 << 40)
    assert simulate_n_engine_completion(staged, (blocked, M1))[:2] == ((inf, inf), inf)


def test_one_two_three_engines_and_stretch_accounting():
    fabric = default_m5u_whole_chip_fabric()
    assert fabric.chip_bw_gbs == 1228.8
    assert {e.engine_id: e.unit_cap for e in fabric.engines} == {"gpu": 80, "cpu": 12, "accel": 2}
    one = UnifiedWholeChipServer(replace(fabric, engines=fabric.engines[:1]))
    idle = one.plan_tick(0.)
    assert idle.primary.mode == "idle" and idle.predicted_union_ms == 0.
    solo = one.plan_tick(0., primary_demand=M1, bg_candidates=(CPU,))
    assert solo.primary.mode == "single" and solo.predicted_union_ms == M1.solo_ms
    assert solo.rejected_bg == (("cpu12", "unknown_engine"),)
    two = UnifiedWholeChipServer(replace(fabric, engines=fabric.engines[:2]))
    assert two.plan_tick(0., primary_demand=M1, bg_candidates=(CPU,)).bg_plans == (CPU,)
    server = UnifiedWholeChipServer(fabric)
    background = server.plan_tick(0., bg_candidates=(CPU, ANE))
    assert background.primary.mode == "idle" and background.bg_plans == (CPU, ANE)
    assert background.predicted_union_ms == ANE.demand.solo_ms
    for demand, expected in ((M1, (CPU, ANE)), (M8, (ANE,))):
        plan = server.plan_tick(0., primary_demand=demand, bg_candidates=(CPU, SP32, ANE))
        assert plan.bg_plans == expected and plan.max_unsatisfied_gpu_waits == 1
        assert dict(plan.rejected_bg)["sp32"] == "below_min_chunk_units"
        assert ("cpu12" in dict(plan.rejected_bg)) == (demand == M8)
        oracle = admit_bg_engines(fabric, demand, [CPU.demand, ANE.demand])
        assert plan.predicted_union_ms == pytest.approx(oracle.predicted_union_ms)
        assert plan.predicted_serial_ms == pytest.approx(oracle.predicted_serial_ms)
        assert plan.predicted_speedup == pytest.approx(oracle.predicted_speedup)
        assert plan.predicted_primary_stretch == pytest.approx(plan.predicted_primary_ms / demand.solo_ms)
        assert plan.predicted_primary_stretch <= 1.08
        server.record_tick(plan, _receipt(plan), 20.)
    metrics = server.metrics
    assert metrics.snapshot(fabric)["stretch_mape_pct"] == pytest.approx(0.)
    assert metrics.snapshot()["combined_speedup"] == pytest.approx(metrics.serial_ms_sum / metrics.union_ms_sum)
    # The bandwidth gate rejects the narrow payload even without the unit floor.
    server = UnifiedWholeChipServer(fabric, accel_min_chunk_units=0)
    assert not server.plan_tick(0., primary_demand=M8, bg_candidates=(SP32,)).bg_plans


def test_ram_only_charged_on_admission_and_engine_exclusion():
    server = UnifiedWholeChipServer(default_m5u_whole_chip_fabric(), ram_budget_bytes=100)
    for demand, expected in ((M8, ANE), (M1, CPU)):
        plan = server.plan_tick(0., primary_demand=demand, primary_ram_bytes=35,
                                active_ram_bytes=25, bg_candidates=(CPU, ANE))
        assert plan.bg_plans == (expected,) and plan.ram_used_bytes == plan.ram_budget_bytes == 100
        if demand == M1:
            assert plan.rejected_bg == (("sp512", "ram_budget_exceeded"),)
            assert plan.max_unsatisfied_gpu_waits == 0
    # A rejected contender reserves the engine's turn, but none of its memory.
    retry = replace(CPU, chunk_id="retry", demand=replace(CPU.demand, dram_gbs=0.))
    plan = server.plan_tick(0., primary_demand=M8, active_ram_bytes=60,
                            bg_candidates=(CPU, retry, ANE))
    assert plan.bg_plans == (ANE,) and plan.ram_used_bytes == 100
    assert dict(plan.rejected_bg)["retry"] == "engine_busy"
    for chunk in (CPU, ANE):
        first = replace(chunk, complete_chunk_units=256)
        plan = server.plan_tick(0., bg_candidates=(first, replace(chunk, chunk_id="again")))
        assert plan.bg_plans == (first,) and plan.rejected_bg == (("again", "engine_busy"),)


@pytest.mark.parametrize("kwargs", [
    dict(primary_engine_id="missing"), dict(max_primary_stretch=.99), dict(ram_budget_bytes=-1),
    dict(accel_min_chunk_units=-1), dict(max_unsatisfied_gpu_waits=0), dict(max_unsatisfied_gpu_waits=2),
])
def test_server_configuration(kwargs):
    with pytest.raises(ValueError):
        UnifiedWholeChipServer(default_m5u_whole_chip_fabric(), **kwargs)


@pytest.mark.parametrize("chunk,kwargs", [
    (ANE, dict(max_unsatisfied_waits=x)) for x in (0, 2, True, 1.)
] + [(CPU, dict(max_unsatisfied_waits=-1)), (CPU, dict(slot_kind="other")),
     (ANE, dict(ram_bytes=-1)), (ANE, dict(complete_chunk_units=-1))])
def test_invalid_chunk(chunk, kwargs):
    with pytest.raises(ValueError):
        replace(chunk, **kwargs)


def _ragged_server(alpha=1.):
    point = RaggedPricePoint("model", 2, 16, 1024, False, 3., 4., 400_000_000., True)
    server = UnifiedWholeChipServer(default_m5u_whole_chip_fabric(),
                                    ragged_table=RaggedPriceTable.from_points([point]))
    sla = SLAConfig("interactive", target_tok_s=50)
    jobs = [Job(str(i), "model", sla, SpecCurve(alpha), 0., 8, 0, 8, 64) for i in range(2)]
    for job in jobs:
        server.register_job(job, 0.)
    return server, jobs, point


def _reject_tick(server, plan, receipt, now=4., error=ValueError):
    issued, last = server._issued_plan, server._last_recorded_tick_id
    jobs = server.jobs.copy()
    before = {jid: asdict(job) for jid, job in jobs.items()}
    metrics = asdict(server.metrics)
    with pytest.raises(error):
        server.record_tick(plan, receipt, now)
    assert server._issued_plan is issued and server._last_recorded_tick_id == last
    assert asdict(server.metrics) == metrics
    assert {jid: asdict(job) for jid, job in server.jobs.items()} == before
    assert all(server.jobs[jid] is job for jid, job in jobs.items())


def test_ragged_cohort_and_credit_follow_emitted_tokens_only():
    server, jobs, point = _ragged_server()
    plan = server.plan_tick(0., use_ragged_kkt=True, allow_branching=False)
    p = plan.primary
    assert p.mode == "ragged_spec" and p.ragged_price == point
    assert p.stream_widths == p.ragged_plan.stream_widths == (8, 8)
    assert (p.demand.solo_ms, p.demand.dram_gbs) == (4., 100.)
    _reject_tick(server, plan, _receipt(plan, {"0": 3, "1": 65}))
    receipt = _receipt(plan, {"0": 3, "1": 1})
    server.record_tick(plan, receipt, 4.)
    _reject_tick(server, plan, receipt)
    assert server._issued_plan is None and server._last_recorded_tick_id == plan.tick_id
    assert all(server.jobs[j.job_id] is j for j in jobs)
    assert [(j.generated, j.ctx_len, j.client_drain_ms) for j in jobs] == [(3, 11, 44.), (1, 9, 4.)]
    assert server.metrics.ttft_samples_ms == [4., 4.]
    assert (server.metrics.total_accepted_tokens, server.metrics.total_ticks) == (4, 1)


def test_tick_requires_latest_issued_object_and_matching_integer_id():
    fabric = default_m5u_whole_chip_fabric()
    server = UnifiedWholeChipServer(fabric)
    first = server.plan_tick(0.)
    foreign = UnifiedWholeChipServer(fabric).plan_tick(0.)
    assert first == foreign
    _reject_tick(server, foreign, _receipt(foreign))
    _reject_tick(server, replace(first), _receipt(first))
    for tick_id in (True, 1., 2):
        _reject_tick(server, first, replace(_receipt(first), tick_id=tick_id))
    latest = server.plan_tick(0.)
    _reject_tick(server, first, _receipt(first))
    server.record_tick(latest, _receipt(latest), 4.)
    _reject_tick(server, first, _receipt(first))


@pytest.mark.parametrize("field", ["now_ms", "primary_ms", "union_ms", "serial_ms", "realized_stretch"])
@pytest.mark.parametrize("bad", [-1, inf, -inf, float("nan"), True, "1"])
def test_invalid_tick_timing(field, bad):
    server = UnifiedWholeChipServer(default_m5u_whole_chip_fabric())
    plan = server.plan_tick(0., primary_demand=M1, bg_candidates=(CPU,))
    receipt = _receipt(plan)
    if field == "now_ms":
        _reject_tick(server, plan, receipt, bad)
    else:
        _reject_tick(server, plan, replace(receipt, **{field: bad}), 15.)


@pytest.mark.parametrize("field", ["accepted_tokens", "prefilled_tokens"])
def test_token_types_and_failed_tick_accounting(field):
    server, jobs, _ = _ragged_server()
    plan = server.plan_tick(1., primary_demand=M1, sibling_demand=replace(M1, name="other"),
                            sibling_jobs=jobs)
    assert plan.primary.mode == "sibling_pair"
    receipt = _receipt(plan)
    _reject_tick(server, plan, receipt, 0.)
    for count in (True, 1., -1):
        _reject_tick(server, plan, replace(receipt, **{field: {"0": count}}))
    failed = replace(receipt, error="dispatch failed", serial_ms=12., union_ms=10.)
    for count in (0, 1):
        _reject_tick(server, plan, replace(failed, **{field: {"0": count}}), 11.)
    _reject_tick(server, plan, replace(failed, primary_ms=inf), 11.)
    server.record_tick(plan, failed, 11.)
    assert server.metrics == ServerMetrics(arrival_ms={"0": 0., "1": 0.}, total_ticks=1,
                                           serial_ms_sum=12., union_ms_sum=10.)
    assert server._issued_plan is None and server._last_recorded_tick_id == plan.tick_id
    _reject_tick(server, plan, failed, 11.)


def test_ragged_keys_width_remaining_generation_and_tree_path():
    server, jobs, _ = _ragged_server()
    plan = server.plan_tick(0., use_ragged_kkt=True)
    for accepted in ({"0": 9, "1": 1, "unused": 7}, {"unused": 0}, {"unused": 7}, {"0": 9}):
        _reject_tick(server, plan, _receipt(plan, accepted))
    _reject_tick(server, plan, _receipt(plan, {"0": 2}, {"1": 0}))
    jobs[1].gen_target = 1
    _reject_tick(server, plan, _receipt(plan, {"0": 2, "1": 2}))
    server.record_tick(plan, _receipt(plan, {"0": 8, "1": 0}), 4.)
    assert server.metrics.first_token_ms == {"0": 4.}

    server, jobs, _ = _ragged_server(.5)
    plan = server.plan_tick(0., use_ragged_kkt=True)
    tree = plan.primary.ragged_plan
    limit = 1 + max(node.depth for node in tree.nodes_by_stream[0])
    assert limit < tree.stream_widths[0]
    _reject_tick(server, plan, _receipt(plan, {"0": limit + 1}))
    server.record_tick(plan, _receipt(plan, {"0": limit}), 4.)
    assert jobs[0].generated == limit


@pytest.mark.parametrize("change", [dict(active=False), dict(prefill_rem=1), dict(model_id="other")])
def test_ragged_rechecks_even_unreported_streams(change):
    server, jobs, _ = _ragged_server()
    plan = server.plan_tick(0., use_ragged_kkt=True)
    server.jobs["1"] = replace(jobs[1], **change)
    _reject_tick(server, plan, _receipt(plan, {"0": 3}))
    del server.jobs["1"]
    _reject_tick(server, plan, _receipt(plan, {"0": 3}))


def test_ragged_credit_exception_discards_all_staged_updates(monkeypatch):
    from selkie.runtime import unified_serving

    server, jobs, _ = _ragged_server()
    plan = server.plan_tick(0., use_ragged_kkt=True)
    receipt = _receipt(plan, {"0": 3, "1": 1})
    update = unified_serving.update_realized_credit

    def fail_after_credit(job, now, count):
        assert job.ctx_len == 8
        update(job, now, count)
        if job.job_id == "1":
            raise RuntimeError("credit failure")

    with monkeypatch.context() as patch:
        patch.setattr(unified_serving, "update_realized_credit", fail_after_credit)
        _reject_tick(server, plan, receipt, error=RuntimeError)
    server.record_tick(plan, receipt, 4.)
    assert [j.generated for j in jobs] == [3, 1]


def test_only_scheduled_jobs_can_report_tokens_without_scheduler():
    server, jobs, _ = _ragged_server()
    for options in ({}, dict(primary_demand=M1),
                    dict(primary_demand=M1, sibling_demand=replace(M1, name="other"),
                         sibling_jobs=jobs[:1])):
        plan = server.plan_tick(0., **options)
        _reject_tick(server, plan, _receipt(plan, {"1": 1}))
        _reject_tick(server, plan, _receipt(plan, prefilled={"1": 0}))
    server.record_tick(plan, _receipt(plan, {"0": 2}), 10.)
    assert server.metrics.first_token_ms == {"0": 10.}
    assert server.metrics.total_accepted_tokens == 2


def test_manual_receipt_is_bound_at_admission():
    server = UnifiedWholeChipServer(default_m5u_whole_chip_fabric())
    for invalid in (("a", "a"), ("",), "ab"):
        with pytest.raises(ValueError, match="manual job IDs"):
            server.plan_tick(0., primary_demand=M1, manual_job_ids=invalid)
    ids = ["a", "b"]
    plan = server.plan_tick(0., primary_demand=M1, manual_job_ids=ids, bg_candidates=(CPU,))
    ids.append("c")
    _reject_tick(server, plan, _receipt(plan, {"c": 1}))
    server.record_tick(plan, _receipt(plan, {"b": 1}, {"a": 4}), 10.)
    assert server.metrics.total_accepted_tokens == 1 and server.metrics.total_prefilled_tokens == 4


def test_mixed_receipt_limits_checked_before_scheduler_commit(monkeypatch):
    surface = CostSurface.from_models("m5_ultra_80c", {"model": llama3_8b(codec="q4_g64")},
                                      runtime="m4_direct")
    scheduler = DynamicHeterogeneousScheduler(surface)
    server = UnifiedWholeChipServer(default_m5u_whole_chip_fabric(), scheduler=scheduler)
    sla = SLAConfig("interactive", ttft_cap_ms=16., p99_itl_cap_ms=16.)
    server.register_job(Job("d", "model", sla, SpecCurve(.9), 0., 0, 0, 1024, 64), 0.)
    server.register_job(Job("p", "model", SLAConfig(), SpecCurve(.9), 0., 64, 64, 1024, 64), 0.)
    plan = server.plan_tick(0.)
    step = plan.primary.step_decision
    assert step.decode_job_ids == ("d",) and step.prefill_alloc == (("p", 8),)
    commit = Mock(wraps=scheduler.commit_step)
    monkeypatch.setattr(scheduler, "commit_step", commit)
    for accepted, prefilled in (({"p": 0}, {}), ({}, {"d": 0}),
                                ({"d": step.stream_verify_m[0] + 1}, {"p": 8}),
                                ({"d": 1}, {"p": 9})):
        _reject_tick(server, plan, _receipt(plan, accepted, prefilled), 16.)
    commit.assert_not_called()
    receipt = _receipt(plan, {"d": 1}, {"p": 8})
    _reject_tick(server, plan, receipt, 0.)  # The scheduler enforces elapsed dispatch time.
    commit.assert_called_once()
    server.record_tick(plan, receipt, 16.)
    assert server.jobs["d"].generated == 1 and server.jobs["p"].prefill_rem == 56
    assert server.metrics.first_token_ms == {"d": 16.}
    assert (server.metrics.total_accepted_tokens, server.metrics.total_prefilled_tokens) == (1, 8)


def test_scheduler_prefill_and_delivery_metrics():
    surface = CostSurface.from_models("m5_ultra_80c", {"model": llama3_8b(codec="q4_g64")},
                                      runtime="m4_direct")
    for cap, violations in ((200., 0), (15., 1)):
        scheduler = DynamicHeterogeneousScheduler(surface)
        server = UnifiedWholeChipServer(default_m5u_whole_chip_fabric(), scheduler=scheduler)
        sla = SLAConfig("interactive", ttft_cap_ms=cap, p99_itl_cap_ms=cap)
        job = Job("request", "model", sla, SpecCurve(0.), 5., 8, 8, 0, 2)
        server.register_job(job, 5.)
        assert scheduler.jobs[job.job_id] is server.jobs[job.job_id] is job
        with pytest.raises(ValueError):
            server.register_job(job, 5.)
        for start, end in ((5., 15.), (15., 25.), (25., 55.)):
            plan = server.plan_tick(start)
            assert plan.primary.mode == "single" and plan.primary.step_decision is not None
            prefill = dict(plan.primary.step_decision.prefill_alloc)
            receipt = _receipt(plan, {} if prefill else {"request": 1}, prefill)
            server.record_tick(plan, replace(receipt, primary_ms=end-start), end)
        assert (job.ctx_len, job.generated, job.first_token_ms) == (10, 2, 25.)
        assert not scheduler.jobs
        m = server.metrics.snapshot()
        assert (m["total_ticks"], m["total_prefilled_tokens"], m["total_accepted_tokens"]) == (3, 8, 2)
        assert m["mean_ttft_ms"] == 20.
        assert m["p50_itl_ms"] == m["p99_itl_ms"] == m["max_itl_ms"] == 30.
        assert m["ttft_violations"] == m["itl_violations"] == violations
        assert m["ttft_violation_rate_pct"] == m["itl_violation_rate_pct"] == 100 * violations
    empty = ServerMetrics().snapshot()
    assert empty["stretch_mape_pct"] is None and empty["total_ticks"] == 0


def test_sibling_pair_full_overlap_both_deadlines_and_chunk_profit():
    fabric = default_m5u_whole_chip_fabric()
    server = UnifiedWholeChipServer(fabric)
    sibling = replace(M1, name="sibling", solo_ms=8.8)
    light = replace(CPU, demand=replace(CPU.demand, dram_gbs=200.))
    plan = server.plan_tick(0., primary_demand=M1, sibling_demand=sibling, bg_candidates=(ANE, light))
    assert plan.primary.mode == "sibling_pair" and plan.bg_plans == (ANE, light)
    assert plan.primary.schedule_decision == decide_whole_chip_schedule(fabric, M1, sibling)
    assert plan.admission_decision.bg_admitted == ("accel", "cpu")
    group = (M1, sibling, ANE.demand, light.demand)
    finishes, union, *_ = simulate_n_engine_completion(fabric, group)
    assert all(finishes[i] / group[i].solo_ms <= 1.08 for i in (0, 1))
    assert plan.predicted_primary_ms == pytest.approx(finishes[0])
    assert plan.predicted_union_ms == pytest.approx(union)
    assert plan.predicted_serial_ms == pytest.approx(sum(d.solo_ms for d in group) + 3 * .025)
    # The shorter sibling alone would miss its bound.
    short = replace(sibling, solo_ms=2.)
    ends = simulate_n_engine_completion(fabric, (M1, short, CPU.demand))[0]
    assert ends[0] / M1.solo_ms < 1.08 < ends[1] / short.solo_ms
    plan = server.plan_tick(0., primary_demand=M1, sibling_demand=short, bg_candidates=(CPU,))
    assert plan.primary.mode == "sibling_pair" and not plan.bg_plans
    # Either no complete chunk, or one per side with less useful work than elapsed time.
    for chunk_ms in (8., 3.9):
        chunk = replace(ANE, demand=replace(ANE.demand, chunk_ms=chunk_ms))
        plan = server.plan_tick(0., primary_demand=replace(M1, chunk_ms=3.75),
                                sibling_demand=sibling, bg_candidates=(chunk,))
        assert plan.primary.mode == "sibling_pair" and not plan.bg_plans


@pytest.mark.parametrize("mergeable", [True, False])
def test_merged_and_serial_sibling_price_background_on_one_slice(mergeable):
    fabric = default_m5u_whole_chip_fabric()
    first = replace(M8, shares_cold_weights=True)
    other = replace(first, name="second")
    plan = UnifiedWholeChipServer(fabric).plan_tick(
        0., primary_demand=first, sibling_demand=other, sibling_mergeable=mergeable,
        merged_solo_ms=3.7, bg_candidates=(ANE,))
    assert plan.primary.mode == ("merge" if mergeable else "time_slice")
    assert plan.bg_plans == (ANE,)
    base = replace(first, solo_ms=3.7) if mergeable else first
    union = admit_bg_engines(fabric, base, (ANE.demand,)).predicted_union_ms
    assert plan.predicted_union_ms == pytest.approx(union + (0. if mergeable else other.solo_ms + .025))
    assert plan.predicted_serial_ms == pytest.approx(first.solo_ms + other.solo_ms + ANE.demand.solo_ms + .05)


def test_opaque_engine_names_partitioned_and_staged_hardware():
    fabric = default_m5u_whole_chip_fabric()
    names = {e.engine_id: str(i) for i, e in enumerate(fabric.engines)}
    opaque = replace(fabric, engines=tuple(replace(e, engine_id=names[e.engine_id]) for e in fabric.engines))
    server = UnifiedWholeChipServer(opaque)
    assert server.primary_engine_id == names["gpu"]
    chunks = tuple(replace(c, engine_id=names[c.engine_id], demand=replace(c.demand, engine_id=names[c.engine_id]))
                   for c in (CPU, ANE))
    plan = server.plan_tick(0., primary_demand=replace(M1, engine_id=names["gpu"]), bg_candidates=chunks)
    ref = UnifiedWholeChipServer(fabric).plan_tick(0., primary_demand=M1, bg_candidates=(CPU, ANE))
    assert plan.bg_plans == chunks and plan.predicted_union_ms == ref.predicted_union_ms
    sm = fabric_from_hardware_knowledge(reference_hw_knowledge("h100_sm90"), has_core_partitioning=True)
    decode = WorkloadDemand("decode", "gpu", 9., 0., 40, reserved_units=40)
    prompt = WorkloadDemand("prompt", "gpu", 8.5, 0., 576, reserved_units=92)
    partition = UnifiedWholeChipServer(sm).plan_tick(0., primary_demand=decode, sibling_demand=prompt)
    assert partition.primary.mode == "sibling_pair"
    mxu = fabric_from_hardware_knowledge(reference_hw_knowledge("tpu_v6e_1"))
    staged = UnifiedWholeChipServer(mxu)
    for size in (8 << 20, 1 << 40):
        a = WorkloadDemand("decode", "gpu", 5., 100., staging_bytes=size)
        assert staged.plan_tick(0., primary_demand=a, sibling_demand=a).primary.mode == "time_slice"


METAL_RECEIPT = WipeReceipt((0, 1), True, True, 128)
MULTI_RECEIPT = MultiCbWipeReceipt(True, 0, 128, 2, True, False, 0)
ANE_RECEIPT = AneGpuWipeReceipt((0, 1), True, True, 128, allocation_count=2)
CPU_RECEIPT = replace(METAL_RECEIPT, allocation_count=2)


@pytest.mark.parametrize("convert,receipt", [
    (wipe_status_from_metal4, METAL_RECEIPT), (wipe_status_from_multi_cb, MULTI_RECEIPT),
    (wipe_status_from_ane_bridge, ANE_RECEIPT), (wipe_status_from_cpu_sme, CPU_RECEIPT),
])
def test_remaining_allocations_are_distinct_from_wiped_buffers(convert, receipt):
    status = convert(receipt)
    assert status.clean and status == convert(asdict(receipt))
    assert status.verify_zero_u64 == status.allocation_count == 0
    assert status.residency_detached and not status.quarantined
    assert not any(status.live_resources.values()) and status.wiped_bytes == 128
    if receipt.allocation_count:
        assert status.wiped_allocation_count == 2
    for bad in (dict(verify_zero_status=7), dict(verified_zero=False),
                dict(residency_detached=False), dict(quarantine_triggered=True)):
        dirty = convert(replace(receipt, **bad))
        assert not dirty.clean and dirty.allocation_count == receipt.allocation_count
    assert not verify_all_engines_clean([status, dirty])
    assert not verify_all_engines_clean([])


def test_live_resource_and_quarantine_evidence_cannot_be_masked():
    assert not wipe_status_from_metal4(replace(METAL_RECEIPT, allocation_count=1)).clean
    assert not wipe_status_from_metal4(METAL_RECEIPT, live_episodes=1).clean
    assert not wipe_status_from_cpu_sme(CPU_RECEIPT, quarantined=True).clean
    assert wipe_status_from_cpu_sme(CPU_RECEIPT, live_episodes=1).allocation_count == 2
    assert not wipe_status_from_multi_cb(MULTI_RECEIPT, device_info={"is_quarantined": True}).clean
    live = replace(MULTI_RECEIPT, live_episodes=1, allocation_count=0)
    assert wipe_status_from_multi_cb(live, device_info={"live_episodes": 0}).allocation_count == 1
    for key in ("live_iosurfaces", "live_models", "live_events"):
        assert not wipe_status_from_ane_bridge(replace(ANE_RECEIPT, **{key: 1})).clean
        dirty = wipe_status_from_ane_bridge(ANE_RECEIPT, device_info={key: 1})
        assert not dirty.clean and dirty.allocation_count == 2
    assert not wipe_status_from_ane_bridge(ANE_RECEIPT, device_info={"quarantined": True}).clean


class _Fault(BaseException):
    """Exercises cleanup beyond ordinary Exception."""


def test_generic_teardown_runs_every_hook_and_blocks_quarantined_server():
    server = UnifiedWholeChipServer(default_m5u_whole_chip_fabric())
    plan = server.plan_tick(0., primary_demand=M1)
    healthy = wipe_status_from_metal4(METAL_RECEIPT)
    calls = []

    def fail():
        calls.append("broken")
        raise _Fault("close")

    def clean():
        calls.append("healthy")
        return healthy

    hooks = [("primary", "gpu", clean)]
    result = server.execute_with_fail_closed_teardown(plan, _receipt, hooks)
    assert not calls and result.bg_outputs_verified
    result = server.execute_with_fail_closed_teardown(plan, _receipt, hooks, teardown_always=True)
    assert result.wipe_statuses == (healthy,)
    original = _Fault("dispatch")

    def crash(plan):
        raise original

    with pytest.raises(UnifiedTeardownError) as caught:
        server.execute_with_fail_closed_teardown(plan, crash, [("host_bg", "cpu", fail), *hooks])
    assert caught.value.original_error is caught.value.__cause__ is original
    assert calls == ["healthy", "broken", "healthy"]
    assert caught.value.wipe_statuses == (
        EngineWipeStatus("host_bg", "cpu", False, 1, False, 1, 0, {"teardown_error": 1}, 0, True, "close"),
        healthy,
    )
    assert server.quarantined
    _reject_tick(server, plan, result, 10., RuntimeError)
    with pytest.raises(RuntimeError):
        server.plan_tick(0.)


class _Rig:
    """Each worker must enter the barrier before any can return or fail."""

    def __init__(self, run_fault=None, close_fault=None):
        self.run_fault = run_fault
        self.close_fault = close_fault
        self.barrier = Barrier(3, timeout=3.)
        self.release = Event()
        self.release.set()
        self.drained = set()
        self.closed = []
        self.original = _Fault("worker")
        self.spec = Tier0Speculator(ByteTable((b"a", b"b", b" ", b"c")))
        self.spec.extend([0, 1, 2, 3] * 8)
        self.bridge = SimpleNamespace(
            lanes=2, mode=SimpleNamespace(value="burst_d4_autonomous"), max_unsatisfied_gpu_waits=1,
            run_autonomous_burst=self.burst, close=lambda: self.close("ane", ANE_RECEIPT),
        )
        self.runtime = WholeM5UServingRuntime(
            gpu_session=SimpleNamespace(close=lambda: self.close("gpu", MULTI_RECEIPT)),
            ane_bridge=self.bridge, cpu_session=SimpleNamespace(close=lambda: self.close("cpu", CPU_RECEIPT)),
            speculator=self.spec,
        )
        self.plan = self.runtime.server.plan_tick(0., primary_demand=M1, bg_candidates=(CPU, ANE))
        self.curves = (SpecCurve(.9), SpecCurve(.5))

    def close(self, engine, receipt):
        self.closed.append((engine, self.drained.copy()))
        if self.close_fault == engine:
            raise _Fault("close")
        return receipt

    def run(self, engine):
        self.barrier.wait()
        try:
            if self.run_fault == engine:
                raise self.original
            assert self.release.wait(timeout=3.)
            return engine
        finally:
            self.drained.add(engine)

    def burst(self, inputs, *, depth):
        assert inputs == [b"a", b"b"] and depth == 4
        return self.run("ane")

    def tick(self, **kwargs):
        return self.runtime.run_tick(
            self.plan, gpu_fn=lambda: self.run("gpu"), cpu_fn=lambda: self.run("cpu"),
            ane_inputs=(b"a", b"b"), tier0_root=0, kkt_curves=self.curves, kkt_row_budget=8, **kwargs,
        )

    def check_closed(self):
        report = self.runtime.last_teardown
        assert report is not None and report is self.runtime.close_all()
        assert sorted(engine for engine, _ in self.closed) == ["ane", "cpu", "gpu"]
        assert all(drained == {"ane", "cpu", "gpu"} for _, drained in self.closed)
        assert report.speculator_wiped and report.speculator_verified_zero and report.speculator_wiped_bytes > 0
        assert not self.spec.last_candidates and not self.spec.candidates(0)
        for name, status in (("gpu", report.gpu), ("ane", report.accel), ("cpu", report.cpu)):
            if name == self.close_fault:
                assert status.quarantined and not status.clean
            else:
                assert status.clean and status.verify_zero_u64 == status.allocation_count == 0
        assert report.all_clean == verify_all_engines_clean(report.statuses) == (self.close_fault is None)
        assert report.as_dict()["all_clean"] == report.all_clean
        assert self.runtime.quarantined == (self.close_fault is not None)


def test_three_engine_tick_intersection_and_real_speculation():
    rig = _Rig()
    with rig.runtime as runtime:
        assert runtime is rig.runtime
        result = rig.tick()
        assert result["tick_id"] == rig.plan.tick_id
        assert result["tier0_candidates"] and result["tier0_candidates"] == rig.spec.last_candidates
        assert result["kkt_plan"] == allocate_ragged_trees(rig.curves, 8)
        timings = result["timings"]
        assert set(timings) == {"gpu", "ane", "cpu"}
        for name, t in timings.items():
            assert result[name] == name
            assert t["ms"] == pytest.approx((t["end_ns"] - t["start_ns"]) / 1e6)
        overlap_ns = min(t["end_ns"] for t in timings.values()) - max(t["start_ns"] for t in timings.values())
        assert result["overlap_ms"] == pytest.approx(overlap_ns / 1e6)
        assert 0 < result["overlap_ms"] <= result["union_ms"]
    rig.check_closed()
    with pytest.raises(RuntimeError):
        rig.tick()


@pytest.mark.parametrize("run_fault", ["gpu", "ane", "cpu"])
@pytest.mark.parametrize("close_fault", [None, "gpu", "ane", "cpu"])
def test_failure_drains_peers_before_independent_teardown(run_fault, close_fault):
    rig = _Rig(run_fault, close_fault)
    with pytest.raises(UnifiedTeardownError) as caught:
        rig.tick()
    assert caught.value.original_error is caught.value.__cause__ is rig.original
    assert caught.value.wipe_statuses == rig.runtime.last_teardown.statuses
    rig.check_closed()


@pytest.mark.parametrize("close_fault", ["gpu", "ane", "cpu"])
def test_unclean_context_exit_is_an_error_even_after_successful_dispatch(close_fault):
    rig = _Rig(close_fault=close_fault)
    with pytest.raises(UnifiedTeardownError) as caught:
        with rig.runtime:
            rig.tick()
    assert caught.value.original_error is None
    rig.check_closed()


def test_timeout_waits_for_native_work(monkeypatch):
    rig = _Rig()
    rig.release.clear()

    def release_after_wait(*args, **kwargs):
        try:
            return wait(*args, **kwargs)
        finally:
            rig.release.set()

    monkeypatch.setattr("selkie.backends.metal4.whole_m5u_serving.wait", release_after_wait)
    with pytest.raises(UnifiedTeardownError) as caught:
        rig.tick(timeout_s=.00001)
    assert isinstance(caught.value.original_error, TimeoutError)
    rig.check_closed()


@pytest.mark.parametrize("invalid", [
    dict(lanes=1), dict(mode=SimpleNamespace(value="single_shot_prearmed")), dict(max_unsatisfied_gpu_waits=2),
])
def test_bridge_validation_precedes_dispatch(invalid):
    rig = _Rig()
    vars(rig.bridge).update(invalid)
    with pytest.raises(UnifiedTeardownError):
        rig.tick()
    assert not rig.drained and rig.runtime.last_teardown.all_clean


def test_runner_only_and_speculator_failure_quarantine():
    runner = SimpleNamespace(quarantined=False, _episode=object())
    report = WholeM5UServingRuntime(cpu_runner=runner).close_all()
    assert not report.cpu.clean and not report.all_clean

    def fail_wipe():
        raise _Fault("speculator")

    runtime = WholeM5UServingRuntime(cpu_session=SimpleNamespace(close=lambda: CPU_RECEIPT),
                                    speculator=SimpleNamespace(wipe=fail_wipe))
    report = runtime.close_all()
    assert report.cpu.clean and not report.speculator_verified_zero
    assert not report.all_clean and runtime.quarantined


def test_runtime_source_and_backend_boundaries():
    root = Path(__file__).resolve().parents[1]
    source = (root / "runtime/unified_serving.py").read_text()
    import re

    forbidden = ("m5 apple ane metal nvidia h100 b200 cuda tpu v6e sme h17g ultra darwin "
                 "mps mlx coreml iosurface sparse_moe").split()
    hits = [word for word in forbidden
            if re.search(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", source.casefold())
            or (len(word) >= 4 and word in source.casefold())]
    assert not hits
    tree = ast.parse(source)
    for _, target in _imports(tree, "selkie.runtime"):
        assert target.partition(".")[0] in sys.stdlib_module_names or target.startswith("selkie.runtime.")
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 1 or (node.level == 0 and node.module.partition(".")[0] in sys.stdlib_module_names)
        elif isinstance(node, ast.Import):
            assert all(a.name.partition(".")[0] in sys.stdlib_module_names for a in node.names)
    backend = (root / "backends/metal4/whole_m5u_serving.py").read_text()
    for _, target in _imports(ast.parse(backend), "selkie.backends.metal4"):
        if target.startswith("selkie.backends."):
            assert target.startswith(("selkie.backends.base.", "selkie.backends.metal4."))
