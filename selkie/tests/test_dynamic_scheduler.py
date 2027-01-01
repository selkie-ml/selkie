"""Offline serving, fairness, static deployment and selection cost regressions."""
import ast
from copy import copy
from dataclasses import replace
from functools import cache
from itertools import product
from math import inf
from pathlib import Path
import re
import sys
from time import perf_counter_ns

import pytest

from selkie.cli import _imports
from selkie.lower.stagger import StaggerMode
from selkie.model_sim import resolve_profile
from selkie.models import llama3_8b, qwen3_30b_a3b, qwen4_35b_a3b
from selkie.runtime import (
    BUCKETS_B, BUCKETS_CTX, BUCKETS_M, BUCKETS_PREFILL, POLICIES, CostSurface,
    DynamicHeterogeneousScheduler, EngineBudget, FairnessPolicy, Job, SelkieServeSim,
    SharedMemoryBus, SLAConfig, SpecCurve, StaticBucketKey, StepReceipt, charge_sfq_step,
    check_schedulability, default_workloads, form_cohorts, init_job_virtual_time,
    interactive_slack_ms, jains_fairness_index, pack_prefill_chunks, slack_safe,
    stall_slack_ms, update_token_credit,
)

UNIFIED, HOPPER, BLACKWELL, STAGED = TARGETS = (
    "m5_ultra_80c", "h100_sm90", "b200_sm100", "tpu_v6e_1",
)
DENSE, MOE, DELTA = "llama3_8b", "qwen3_30b_a3b", "qwen4_35b_a3b"
SCENARIOS = tuple(product(TARGETS, default_workloads()))


@cache
def _models():
    return {DENSE: llama3_8b(codec="q4_g64"), MOE: qwen3_30b_a3b(), DELTA: qwen4_35b_a3b()}


def _surface(target=UNIFIED):
    # Normalize the default before caching so both spellings share one build.
    return _target_surface(target)


@cache
def _target_surface(target):
    specs = _models().copy()
    if target == UNIFIED:
        specs["replica"] = specs[DENSE]
    return CostSurface.from_models(target, specs, runtime="m4_direct" if target == UNIFIED else "auto")


def _job(i=0, model=DENSE, ctx=1024, *, prompt=0, alpha=.9, sla=None, **kw):
    return Job(str(i), model, sla or SLAConfig(), SpecCurve(alpha), 0., prompt, prompt,
               ctx, 4096, **kw)


def test_records_and_conditional_acceptance():
    curve = SpecCurve(.5, (.8, .25))
    assert [curve.expected_accept(i) for i in range(1, 5)] == pytest.approx([1, 1.8, 2, 2.1])
    assert SpecCurve(1.).expected_accept(16) == 16
    assert SpecCurve().expected_accept(8) == 1
    assert SLAConfig().pace_ms == inf
    for factory in (lambda: StaticBucketKey(DENSE, 3, 2, 4096),
                    lambda: StaticBucketKey(DENSE, 1, 9, 4096),
                    lambda: StaticBucketKey(DENSE, 1, 2, 8192),
                    lambda: StaticBucketKey(DENSE, 1, 2, 4096, 7),
                    lambda: SLAConfig(wfq_weight=0), lambda: SpecCurve(alpha=1.1),
                    lambda: SpecCurve(accept_rates=(float("nan"),)),
                    lambda: _job(prompt=-8),
                    lambda: StepReceipt(-1., {}, {}, dispatch_id=1),
                    lambda: StepReceipt(1., {}, {}, dispatch_id=None),
                    lambda: StepReceipt(1., {}, {}, dispatch_id=0)):
        with pytest.raises(ValueError):
            factory()
    with pytest.raises(TypeError):
        StepReceipt(1., {}, {})


@pytest.mark.parametrize("target", TARGETS)
def test_static_surface(target):
    surface = _surface(target)
    assert isinstance(surface.compiled_buckets, frozenset)
    for key in surface.compiled_buckets:
        assert surface.lookup_point(key.model_id, key.batch_size, key.verify_m,
                                    key.ctx_bucket).fits_ram
    for model in surface.min_step_ms:
        assert surface.min_step_ms[model] > 0 and surface.weight_bytes[model] > 0
        for b, m, ctx in product(BUCKETS_B, BUCKETS_M, BUCKETS_CTX):
            point = surface.lookup_point(model, b, m, ctx)
            if not point.fits_ram:
                assert point.bucket not in surface.compiled_buckets
                admitted = surface.estimate_step(model, b, m, ctx)[-1]
                assert admitted in surface.compiled_buckets
                assert admitted.batch_size < b or admitted.verify_m < m
                continue
            assert 0 < point.stagger_wall_ms <= point.wall_ms
            assert point.wall_ms >= surface.lookup_point(model, max(1, b // 2), m, ctx).wall_ms
            assert point.wall_ms >= surface.lookup_point(model, b, m, max(1, ctx // 4)).wall_ms
            for p in BUCKETS_PREFILL:
                key = surface.snap_bucket(model, b, m, ctx, p)
                assert key in surface.compiled_buckets
                assert key == StaticBucketKey(model, b, m, ctx, p, point.best_stagger_mode)
        assert surface.snap_bucket(model, 3, 3, 6000, 20, allow_stagger=False) == (
            StaticBucketKey(model, 4, 3, 16384, 32))
    price = surface.estimate_step
    a, b = price(DENSE, 4, 1, 4096), price(DENSE, 4, 1, 16384)
    mid = price(DENSE, 4, 1, 10240)
    assert mid[0] == pytest.approx((a[0] + b[0]) / 2)
    assert mid[-1] == b[-1]
    assert price(DENSE, 4, 1, 10240, interpolate_ctx=False) == b
    assert price(DENSE, 4, 1, 10240, shared_prefix_len=4096)[0] < mid[0]
    assert price(DENSE, 1, 1, 10240, shared_prefix_len=4096) == price(DENSE, 1, 1, 10240)


def test_executable_shapes_and_logical_verification():
    surface = _surface()
    for args in ((17, 1, 1024), (1, 9, 1024), (1, 1, 32769)):
        for call in (surface.snap_bucket, surface.lookup_point, surface.estimate_step):
            with pytest.raises(ValueError):
                call(DENSE, *args)
            call(DENSE, *args, allow_extrapolation=True)
    for m, replay in enumerate((1, 4, 4, 4, 8, 8, 8, 8), start=1):
        key = surface.snap_bucket(DENSE, 1, m, 1024)
        assert key in surface.compiled_buckets
        assert (key.verify_m, key.replay_bucket_m) == (m, replay)
        assert surface.estimate_step(DENSE, 1, m, 1024)[:4] == pytest.approx(
            surface.estimate_step(DENSE, 1, replay, 1024)[:4])
    limited = _surface(STAGED)
    assert limited.admit(DENSE, 8, 1, 24000) == (4, 1)
    assert limited.estimate_step(DENSE, 8, 1, 24000)[-1].batch_size == 4
    # Allocated KV capacity (max_len=32768) must be enforced even at ctx=1024.
    wide = CostSurface.from_models(STAGED, {DENSE: llama3_8b(codec="q4_g64", max_len=32768)})
    assert not wide.lookup_point(DENSE, 16, 1, 1024).fits_ram
    assert not wide.lookup_point(DENSE, 8, 1, 1024).fits_ram
    assert wide.admit(DENSE, 16, 1, 1024) == (4, 1)
    # Eight independent prompts at ctx=24000 must split to the admitted 4-stream shape.
    sched = DynamicHeterogeneousScheduler(limited)
    for i in range(8):
        sched.on_job_arrival(_job(i, DENSE, 24000, prompt=16), 0.)
    d = sched.select_next_step(0.)
    assert len(d.prefill_alloc) == 4 and d.bucket.batch_size == 4
    assert len(d.decode_job_ids) + len(d.prefill_alloc) <= d.bucket.batch_size
    assert len(sched._candidates) == 2


def test_symmetric_cohort_goodput():
    short = [_job(i, DELTA, 1024, alpha=.55) for i in range(4)]
    long = [_job(4, DELTA, 4097, alpha=.55)]
    surface = _surface()
    assert not surface.should_split_cohort(DELTA, short, long)
    assert not surface.should_split_cohort(DELTA, long, short)
    # One token remaining caps candidate width to 1; splitting loses goodput.
    short_end = [replace(j, gen_target=1) for j in short]
    long_end = [replace(j, gen_target=1) for j in long]
    assert not surface.should_split_cohort(DELTA, short_end, long_end)


def test_unavailable_singleton_is_never_dispatched():
    surface = copy(_surface(STAGED))
    surface._points = {idx: replace(p, fits_ram=False) for idx, p in surface._points.items()}
    surface.compiled_buckets = frozenset()
    with pytest.raises(ValueError, match="RAM"):
        surface.estimate_step(DENSE, 8, 8, 16384)
    scheduler = DynamicHeterogeneousScheduler(surface)
    with pytest.raises(ValueError, match="RAM"):
        scheduler.on_job_arrival(_job(), 0.)
    assert not scheduler.jobs
    for policy in POLICIES:
        with pytest.raises(ValueError, match="RAM"):
            SelkieServeSim(surface).run([_job()], policy)


def test_eviction_and_traffic_accounting():
    surface = _surface()
    assert surface.switch_cost_ms(DENSE) > 0
    assert 4 * surface.switch_cost_ms(DENSE, 4) == pytest.approx(surface.switch_cost_ms(DENSE))
    price = surface.estimate_step
    base = price(DENSE, 2, 1, 32768, allow_stagger=False)
    mixed = price(DENSE, 2, 1, 32768, stream_contexts=(2048, 32768), allow_stagger=False)
    prefix = price(DENSE, 2, 1, 32768, shared_prefix_len=2048, allow_stagger=False)
    prefix1 = price(DENSE, 2, 1, 32768, shared_prefix_len=1, allow_stagger=False)
    prompt = price(DENSE, 2, 1, 32768, 64, allow_stagger=False)
    assert mixed[0] > base[0] > prefix1[0] > prefix[0]
    assert prompt[0] > base[0]
    peak = resolve_profile(UNIFIED).knowledge.memory.main_level().read_gbs
    traffic = []
    for _, gpu, rate, util, _ in (base, mixed, prefix, prompt, prefix1):
        assert util == pytest.approx(rate / peak)
        traffic.append(rate * gpu * 1e6)
    assert traffic[0] == pytest.approx(surface.lookup_point(DENSE, 2, 1, 32768).dram_bytes)
    assert traffic[1] > traffic[0] > traffic[4] > traffic[2] and traffic[3] > traffic[0]
    assert all(p[2] != base[2] for p in (mixed, prefix, prompt))


def test_optimal_stream_width_and_live_change():
    surface = _surface()
    jobs = [_job(0, alpha=.98), _job(1, alpha=.05)]
    m, widths = surface.optimize_stream_m(DENSE, jobs, 1024, t_budget=8)
    assert sum(widths) <= 8 and m in BUCKETS_M
    assert m >= widths[0] > widths[1] and widths[1] <= 2
    def goodput(pair):
        draft = max(j.spec_curve.draft_ms_per_token * (w - 1) for j, w in zip(jobs, pair))
        wall = surface.estimate_step(DENSE, 2, max(pair), 1024)[0]
        return sum(j.spec_curve.expected_accept(w) for j, w in zip(jobs, pair)) / (draft + wall)

    jobs[1].spec_curve = SpecCurve(.6, (.95, .6, .5), draft_ms_per_token=.32)
    _, mixed = surface.optimize_stream_m(DENSE, jobs, 1024, t_budget=9)
    assert goodput(mixed) == pytest.approx(max(
        goodput(pair) for pair in product(range(1, 9), repeat=2) if sum(pair) <= 9))
    sched = DynamicHeterogeneousScheduler(surface)
    sched.on_job_arrival(jobs[0], 0.)
    before = sched.select_next_step(0.)
    sched.commit_step(before, StepReceipt(before.predicted_step_ms, {"0": 1}, {},
                                          dispatch_id=before.dispatch_id),
                      before.predicted_step_ms)
    sched.update_spec_curve("0", SpecCurve(0., max_m=1))
    assert before.stream_verify_m[0] > sched.select_next_step(20.).stream_verify_m[0] == 1


@pytest.mark.parametrize("model,split", [(DENSE, True), (MOE, True), (DELTA, False)])
def test_cost_driven_split(model, split):
    surface = _surface()
    curve = SpecCurve(.8, draft_ms_per_token=.1)
    short = [replace(_job(i, model), spec_curve=curve) for i in range(4)]
    long = [replace(_job(i, model, 24576), spec_curve=curve) for i in range(4, 8)]
    assert surface.should_split_cohort(model, short, long) is split
    if not split:
        def duration(jobs):
            ctx = max(j.ctx_len for j in jobs)
            m, widths = surface.optimize_stream_m(model, jobs, ctx)
            wall = surface.estimate_step(model, len(jobs), m, ctx)[0]
            return wall + (max(widths) - 1) * curve.draft_ms_per_token

        cap = (duration(short) + duration(short + long)) / 2
        assert surface.should_split_cohort(model, short, long, int_cap_ms=cap)
    # Seven decode streams + one prompt fit the B=8 static bucket; a ninth stream
    # would cross the B=8 -> B=16 bucket cliff where splitting wins on goodput.
    groups = form_cohorts(short[:3] + long + [_job(8, model, prompt=16)], surface, 0.)
    assert len(groups) == 1 + split
    assert sorted(j.job_id for group in groups for j in group.jobs) == list("01245678")


def test_slack_credit_and_recovery_boundary():
    j = _job(sla=SLAConfig(tier="interactive", target_tok_s=20., max_credit_tokens=3))
    assert interactive_slack_ms(j, 225.) == -25.
    assert interactive_slack_ms(j, 100., est_remaining_prefill_ms=120.) == -20.
    assert stall_slack_ms(j, 10.) == 390.
    j.first_token_ms = 10.
    update_token_credit(j, 10., 2)
    assert j.client_drain_ms == 60.
    update_token_credit(j, 30., 3)
    assert j.client_drain_ms == 180.
    update_token_credit(j, 300., 1)
    assert j.client_drain_ms == 300.
    assert interactive_slack_ms(j, 360.) == 20.
    recovery = {"0": (frozenset({"0"}), 7.)}
    args = (MOE, set(), [j], 360., 1., recovery)
    assert slack_safe(10., *args) and not slack_safe(10.001, *args)
    assert slack_safe(100., DENSE, {"0"}, [j], 360., 1., recovery)
    assert not slack_safe(1., MOE, set(), [j], 360., 1., {"0": (frozenset({"1"}), 7.)})


def test_long_interactive_cohort_reserves_its_actual_return():
    surface = _surface()
    scheduler = DynamicHeterogeneousScheduler(surface)
    sla = SLAConfig(tier="interactive", p99_itl_cap_ms=55.)
    chat = [_job(i, ctx=24000, sla=sla, first_token_ms=0., alpha=0.) for i in range(8)]
    for j in chat:
        scheduler.on_job_arrival(j, 0.)
    scheduler.on_job_arrival(_job(8, MOE, sla=SLAConfig(tier="batch", max_stall_ms=70.)), 0.)
    rescue = surface.estimate_step(MOE, 1, 1, 1024)[0]
    actual = surface.estimate_step(DENSE, 8, 1, 24000)[0]
    switch = surface.switch_cost_ms(DENSE)
    members = frozenset(j.job_id for j in chat)
    recovery = {k: (members, actual) for k in members}
    assert (rescue, switch, actual) == pytest.approx((4.728210, .066432, 50.869930), abs=1e-6)
    assert rescue + switch + actual > sla.p99_itl_cap_ms
    assert not slack_safe(rescue, MOE, {"8"}, chat, 0., switch, recovery)
    assert set(scheduler.select_next_step(0.).decode_job_ids) == members
    # A substituted 1K single-stream recovery would incorrectly allow it.
    solo = {k: (members, surface.min_step_ms[DENSE]) for k in members}
    assert slack_safe(rescue, MOE, {"8"}, chat, 0., switch, solo)


def test_sfq_airtime_idle_reset_and_capacity():
    a, b = _job(), _job(1, sla=SLAConfig(wfq_weight=2.))
    charge_sfq_step([a, b], 12., [1., 3.])
    assert (a.virtual_start, b.virtual_start) == (3., 4.5)
    init_job_virtual_time(a, 2.)
    init_job_virtual_time(b, 12.)
    assert (a.virtual_finish, b.virtual_finish) == (3., 12.)
    assert jains_fairness_index([1., 1., 1.]) == 1.
    surface = _surface()
    scheduler = DynamicHeterogeneousScheduler(surface)
    first = replace(_job(), gen_target=2)
    scheduler.on_job_arrival(first, 0.)
    d0 = scheduler.select_next_step(0.)
    scheduler.commit_step(d0, StepReceipt(10., {"0": 1}, {}, dispatch_id=d0.dispatch_id), 10.)
    assert scheduler.system_vt > 0
    scheduler.on_job_arrival(b, 10.)
    assert b.virtual_start >= scheduler.system_vt
    single = DynamicHeterogeneousScheduler(surface)
    single.on_job_arrival(replace(_job(), gen_target=1), 0.)
    ds = single.select_next_step(0.)
    single.commit_step(ds, StepReceipt(10., {"0": 1}, {}, dispatch_id=ds.dispatch_id), 10.)
    assert single.select_next_step(11.) is None
    assert single.burst.active_model is single.burst.active_cohort_key is None
    assert single.burst.burst_remaining == single.burst.dwell_ms == 0
    single.on_job_arrival(_job(2), 100.)
    assert single.system_vt == 0.
    chat = _job(sla=SLAConfig(tier="interactive", target_tok_s=10.))
    assert check_schedulability([chat, _job(1, MOE)], surface).feasible
    chat.sla = replace(chat.sla, p99_itl_cap_ms=80.)
    assert not check_schedulability([chat], surface).feasible
    # Zero queued slots with pace == ITL cap always breaches ITL by step cost.
    zero_credit = _job(sla=SLAConfig(tier="interactive", target_tok_s=20.,
                                     p99_itl_cap_ms=50., max_credit_tokens=0.))
    assert not check_schedulability([zero_credit], surface).feasible
    chat.sla = replace(chat.sla, target_tok_s=10000.)
    overloaded = check_schedulability([chat], surface)
    assert not overloaded.feasible and overloaded.interactive_util >= 1 and overloaded.reasons


@pytest.mark.parametrize("policy", list(FairnessPolicy))
def test_chunk_rotation_and_padded_tail(policy):
    jobs = [_job(i, prompt=32) for i in range(4)]
    assert pack_prefill_chunks(jobs, 31, 0.) == (("0", 8), ("1", 8))
    assert pack_prefill_chunks(jobs, 7, 0.) == ()
    sched = DynamicHeterogeneousScheduler(_surface(), fairness_policy=policy)
    for j in jobs:
        sched.on_job_arrival(j, 0.)
    d = sched.select_next_step(0.)
    assert len(d.prefill_alloc) == 4
    assert sum(n for _, n in d.prefill_alloc) == d.bucket.prefill_chunk == 64
    sched.commit_step(d, StepReceipt(30., {}, dict(d.prefill_alloc), dispatch_id=d.dispatch_id), 30.)
    assert all(j.last_step_ms == 30. and j.prefill_rem == 16 and j.ctx_len == 1040 for j in jobs)
    tail = _job(9, MOE, prompt=3, sla=SLAConfig(tier="interactive"))
    sched.on_job_arrival(tail, 30.)
    d = sched.select_next_step(30.)
    assert d.prefill_alloc == (("9", 3),) and d.bucket.prefill_chunk == 8
    sched.commit_step(d, StepReceipt(10., {}, {"9": 3}, dispatch_id=d.dispatch_id), 40.)
    assert tail.ctx_len == 1027 and tail.prefill_rem == 0 and tail.generated == 0


def test_top_up_then_rescue():
    sched = DynamicHeterogeneousScheduler(_surface())
    chat = _job(sla=SLAConfig(tier="interactive", target_tok_s=10.),
                first_token_ms=1., client_drain_ms=32.)
    batch = _job(1, MOE, 16384, sla=SLAConfig(tier="batch", max_stall_ms=130.))
    sched.on_job_arrival(chat, 0.)
    sched.on_job_arrival(batch, 0.)
    d = sched.select_next_step(100.)
    assert d.tier_reason == "tier1b_topup" and d.decode_job_ids == ("0",)
    now = 100. + d.predicted_step_ms
    sched.commit_step(d, StepReceipt(d.predicted_step_ms, {"0": 1}, {}, dispatch_id=d.dispatch_id), now)
    d = sched.select_next_step(now)
    assert d.tier_reason == "tier1b_rescue" and d.decode_job_ids == ("1",)
    wall = sched.surface.estimate_step(DENSE, 1, 1, chat.ctx_len)[0]
    assert slack_safe(d.predicted_step_ms, MOE, {"1"}, [chat], now,
                      sched.surface.switch_cost_ms(DENSE), {"0": (frozenset({"0"}), wall)})


def test_top_up_requires_net_credit_and_cannot_repeat():
    for rate in (10., 200.):
        scheduler = DynamicHeterogeneousScheduler(_surface())
        chat = _job(sla=SLAConfig(tier="interactive", target_tok_s=rate),
                    first_token_ms=1., client_drain_ms=32.)
        batch = _job(1, MOE, 16384, sla=SLAConfig(tier="batch", max_stall_ms=130.))
        scheduler.on_job_arrival(chat, 0.)
        scheduler.on_job_arrival(batch, 0.)
        d = scheduler.select_next_step(100.)
        if rate == 200.:
            assert d.tier_reason != "tier1b_topup"
            continue
        assert d.tier_reason == "tier1b_topup"
        # Even a failed dispatch that generated no credit cannot loop.
        now = 100. + d.predicted_step_ms
        scheduler.commit_step(d, StepReceipt(d.predicted_step_ms, {}, {}, dispatch_id=d.dispatch_id), now)
        assert scheduler.select_next_step(now).decode_job_ids == ("1",)


def test_ttft_slack_allows_background_rescue():
    chat = replace(_job(prompt=256, sla=SLAConfig(tier="interactive", ttft_cap_ms=200.)),
                   gen_target=16)
    batch = replace(_job(1, MOE, sla=SLAConfig(tier="batch", max_stall_ms=60.)), gen_target=64)
    report = SelkieServeSim(_surface()).run([chat, batch])
    assert report.stall_violations == report.ttft_violations == 0
    assert report.max_stall_by_tier["batch"] <= 60. and 0 < report.int_ttft_mean_ms <= 200.


def test_rescue_convoy_cannot_starve_feasible_prompt():
    # 128-token interactive prompt competing with three batch streams under 50 ms stalls.
    chat = replace(_job(0, DENSE, 1024, prompt=128,
                        sla=SLAConfig(tier="interactive", ttft_cap_ms=200.)), gen_target=8)
    batches = [replace(_job(i + 1, model, 1024,
                            sla=SLAConfig(tier="batch", max_stall_ms=50.)), gen_target=16)
               for i, model in enumerate((MOE, DELTA, "replica"))]
    sim = SelkieServeSim(_surface())
    adaptive = sim.run([chat, *batches], "continuous_adaptive_m_stagger")
    sched = sim.run([chat, *batches], "time_granular_cohort_wfq_stagger")
    assert sched.stall_violations == 0 and sched.ttft_violations == 0
    assert sched.int_ttft_mean_ms <= adaptive.int_ttft_mean_ms + 30.


def test_hard_feasible_deadline_order_beats_cheaper_urgent_stream():
    surface = _surface()
    # Exact feasible 11 ms (DENSE, 6.95 ms) + 20 ms (MOE, 5.09 ms) pair:
    # picking cheaper MOE first violates DENSE's 11 ms cap (~12.05 ms).
    dense_tight = replace(_job(0, DENSE, 1024, alpha=0.,
                               sla=SLAConfig(tier="interactive", p99_itl_cap_ms=11.,
                                             max_stall_ms=11.),
                               first_token_ms=0., client_drain_ms=0.), gen_target=1)
    moe_looser = replace(_job(1, MOE, 1024, alpha=0.,
                              sla=SLAConfig(tier="interactive", p99_itl_cap_ms=20.,
                                            max_stall_ms=20.),
                              first_token_ms=0., client_drain_ms=0.), gen_target=1)
    assert check_schedulability([dense_tight, moe_looser], surface).feasible
    sched = SelkieServeSim(surface).run([dense_tight, moe_looser],
                                        "time_granular_cohort_wfq_stagger")
    assert sched.user_sla_viol_rate == 0. and sched.stall_violations == 0
    # Sustained multi-step feasible pair: MOE (5.09 ms, 13 ms cap) + DELTA (4.78 ms, 20 ms cap).
    s0 = replace(_job(0, MOE, 1024, alpha=0.,
                      sla=SLAConfig(tier="interactive", p99_itl_cap_ms=13.,
                                    max_stall_ms=13., ttft_cap_ms=20.)), gen_target=8)
    s1 = replace(_job(1, DELTA, 1024, alpha=0.,
                      sla=SLAConfig(tier="interactive", p99_itl_cap_ms=20.,
                                    max_stall_ms=20., ttft_cap_ms=20.)), gen_target=8)
    assert check_schedulability([s0, s1], surface).feasible
    sustained = SelkieServeSim(surface).run([s0, s1], "time_granular_cohort_wfq_stagger")
    assert sustained.user_sla_viol_rate == 0. and sustained.stall_violations == 0


def test_gated_bus_rejects_optional_engine_that_breaks_deadline():
    surface = _surface()
    heavy_opt = EngineBudget("slow_opt", "other", 1., is_background=True,
                             handoff_event_us=200., min_dispatch_floor_us=20000.)
    bus = replace(surface.shared_bus, engines=(heavy_opt,))
    chat = replace(_job(0, DENSE, 1024, alpha=0.,
                        sla=SLAConfig(tier="interactive", p99_itl_cap_ms=35.,
                                      max_stall_ms=35., ttft_cap_ms=35.)), gen_target=6)
    batch = replace(_job(1, MOE, 1024, alpha=0.,
                         sla=SLAConfig(tier="batch", max_stall_ms=35.)), gen_target=6)
    report = SelkieServeSim(surface, bus).run([chat, batch], "time_granular_cohort_wfq_stagger",
                                              bus_mode="headroom_gated")
    assert report.stall_violations == 0 and report.user_sla_viol_rate == 0.
    assert report.max_stall_ms <= 35.


def test_unpaced_interactive_cannot_top_up():
    scheduler = DynamicHeterogeneousScheduler(_surface())
    chat = _job(sla=SLAConfig(tier="interactive", target_tok_s=0.),
                first_token_ms=1., client_drain_ms=32.)
    batch = _job(1, MOE, 16384, sla=SLAConfig(tier="batch", max_stall_ms=130.))
    scheduler.on_job_arrival(chat, 0.)
    scheduler.on_job_arrival(batch, 0.)
    now = 100.
    for _ in range(64):
        d = scheduler.select_next_step(now)
        assert "topup" not in d.tier_reason
        now += d.predicted_step_ms
        assert now - batch.last_step_ms <= 130.
        scheduler.commit_step(d, StepReceipt(d.predicted_step_ms, dict.fromkeys(d.decode_job_ids, 1),
                                             {}, dispatch_id=d.dispatch_id), now)
    assert chat.steps_run and batch.steps_run


@pytest.mark.parametrize("policy", list(FairnessPolicy))
def test_weighted_service_under_contention(policy):
    scheduler = DynamicHeterogeneousScheduler(_surface(), fairness_policy=policy)
    light, heavy = [_job(i, alpha=0., sla=SLAConfig(wfq_weight=w)) for i, w in enumerate((1., 4.))]
    scheduler.on_job_arrival(light, 0.)
    scheduler.on_job_arrival(heavy, 0.)
    now = 0.
    for _ in range(100):
        d = scheduler.select_next_step(now)
        now += d.predicted_step_ms
        scheduler.commit_step(d, StepReceipt(d.predicted_step_ms, dict.fromkeys(d.decode_job_ids, 1),
                                             {}, dispatch_id=d.dispatch_id), now)
    assert 0 < light.generated < heavy.generated


def _engines():
    return (EngineBudget("primary", "gpu", 840.),
            EngineBudget("matrix", "cpu_matrix", 493.7, is_background=True),
            EngineBudget("dual", "neural_engine", 252.3, is_background=True,
                         handoff_event_us=12.7, min_dispatch_floor_us=130.))


def test_water_filling_and_cache():
    bus = SharedMemoryBus.from_hardware(resolve_profile(UNIFIED).knowledge, engines=_engines())
    assert bus.unified_memory and bus.shared_outer_cache
    eff, rates = bus.water_fill_rates((493.7, 252.3), (1., .85))
    assert sum(rates) == pytest.approx(493.7 + .5711 * 252.3)
    assert sum(rates) == pytest.approx(637.85, rel=.01)
    assert sum(rates) == pytest.approx(eff * 746)
    _, rates = bus.water_fill_rates((500., 250., 100.), (1., .4, .2))
    assert rates[0] == 500. and sum(rates) == pytest.approx(500 + .5711 * 350)
    assert rates[1] / rates[2] == pytest.approx(5.)
    assert bus.effective_outer_cache_bytes(1000) == bus.outer_cache_bytes - 1000
    assert not bus.can_admit_background(500., 1., bus.outer_cache_bytes + 1)[0]
    safe = bus.headroom_gbs(650.)
    assert 0 < safe < 252.3 and bus.can_admit_background(650., safe)[0]
    assert not bus.can_admit_background(650., safe + .01)[0]
    scheduler = DynamicHeterogeneousScheduler(_surface(), bus)
    scheduler.on_job_arrival(_job(), 0.)
    d = scheduler.select_next_step(0.)
    assert scheduler.admit_background_engine("tiny", 1., 100, d)[0]
    assert not scheduler.admit_background_engine("matrix", 493.7, 0, d)[0]
    light = EngineBudget("light", "other", 10., retention=.4, is_background=True)
    bus.engines += (light,)
    d = scheduler.select_next_step(0.)
    assert d.bg_engines_admitted == ("light",)
    _, actual = scheduler.admit_background_engine("matrix", 493.7, 0, d)
    _, rates = bus.water_fill_rates((d.predicted_dram_gbs, 10., 493.7), (1., .4, .85))
    assert actual == pytest.approx(d.predicted_dram_gbs / rates[0])


@pytest.mark.parametrize("target", TARGETS)
def test_background_collisions(target):
    bus = SharedMemoryBus.from_hardware(resolve_profile(target).knowledge, engines=_engines())
    trace = default_workloads()["heavy_kv_contrast"]
    sim = SelkieServeSim(_surface(target), bus)
    unguarded = sim.run(trace, bus_mode="uncoordinated")
    gated = sim.run(trace, bus_mode="headroom_gated")
    print(target, "uncoordinated and gated collisions", unguarded.bg_bus_collision_steps,
          gated.bg_bus_collision_steps)
    assert gated.bg_bus_collision_steps == 0 and gated.bg_bus_safe_pct == 100.
    if target == UNIFIED:
        assert unguarded.bg_bus_collision_steps > 0 and unguarded.makespan_ms > gated.makespan_ms
    else:
        assert bus.headroom_gbs(500.) == inf
        assert bus.gpu_effective_bw_gbs(500., 500.) == 500.
        assert bus.water_fill_rates((500., 500.)) == (1., (500., 500.))
        assert unguarded.bg_bus_collision_steps == 0
        assert unguarded.makespan_ms == gated.makespan_ms > sim.run(trace).makespan_ms


def test_foreground_cache_bandwidth_and_dispatch_cost():
    bus = SharedMemoryBus(True, 100., 75., bw_concurrency_cap=.8, marginal_conc_kappa=1.,
                          outer_cache_bytes=100, shared_outer_cache=True)
    assert bus.gpu_effective_bw_gbs(120.) == 75.
    assert bus.can_admit_background(75., 5., 10, fg_slc_bytes=90)[0]
    assert not bus.can_admit_background(75., 5., 11, fg_slc_bytes=90)[0]
    assert not bus.can_admit_background(75., 30.)[0]
    bus.engines = (EngineBudget("aux", "other", 1., is_background=True,
                                handoff_event_us=100., min_dispatch_floor_us=20000.),)
    sim = SelkieServeSim(_surface(), replace(bus, shared_outer_cache=False))
    trace = [replace(_job(), gen_target=1)]
    assert sim.run(trace, bus_mode="headroom_gated").makespan_ms >= 20.1


@pytest.mark.parametrize("target,scenario", SCENARIOS)
def test_matched_serving(target, scenario):
    jobs = default_workloads()[scenario]
    sim = SelkieServeSim(_surface(target))
    assert POLICIES == ("continuous_lockstep", "continuous_adaptive_m",
                        "continuous_adaptive_m_stagger", "time_granular_cohort_wfq",
                        "time_granular_cohort_wfq_stagger")
    reports = [sim.run(jobs, p) for p in POLICIES]
    print("\n", target, scenario, "device/client tok/s, over RAM/steps, TTFT/ITL rate/stalls")
    for r in reports:
        print(f"{r.policy:36} {r.agg_decode_tok_s:8.2f}/{r.client_delivered_tok_s:8.2f} "
              f"{r.ram_violations}/{r.total_steps} "
              f"{r.ttft_violations}/{r.user_sla_viol_rate:.2%}/{r.stall_violations}")
        assert r.zero_recompiles and 0 < r.avg_dram_bw_util <= 1
        assert r.ram_violations == 0 < r.total_steps
        assert 0 < r.client_delivered_tok_s <= r.agg_decode_tok_s + 1e-8
        assert r.client_delivered_tok_s * r.client_makespan_ms / 1000 == pytest.approx(
            sum(j.gen_target for j in jobs))
        assert 0 <= r.max_buffered_tokens <= max(j.sla.max_credit_tokens for j in jobs)
        assert max(r.max_stall_by_tier.values()) == r.max_stall_ms
        if not r.policy.endswith("_stagger"):
            assert r.stagger_step_frac == 0
        assert r.agg_decode_tok_s * r.makespan_ms / 1000 == pytest.approx(
            sum(j.gen_target for j in jobs))
        assert r.agg_total_tok_s * r.makespan_ms / 1000 == pytest.approx(
            sum(j.gen_target + j.prefill_rem for j in jobs))
        assert 0 <= r.decision_p50_us <= r.decision_p95_us <= r.decision_p99_us
    assert all(j.active and not j.steps_run for j in jobs)
    if scenario == "multi_interactive_stress":
        assert sum(j.sla.tier == "interactive" and 30 <= j.sla.target_tok_s <= 35
                   and 55 <= j.sla.p99_itl_cap_ms <= 75 for j in jobs) >= 2
    if target == STAGED and scenario == "heavy_kv_contrast":
        assert all(r.ram_downshifts > 0 for r in reports[:3])
    if target == UNIFIED and scenario in ("multi_model_resident", "starvation_stress"):
        assert reports[-1].user_sla_viol_rate == reports[-1].stall_violations == 0
        assert reports[-1].switch_ovh_pct < 2.


def test_bounded_client_delivery_and_ttft_accounting():
    chat = SLAConfig(tier="interactive", max_credit_tokens=2, target_tok_s=20., ttft_cap_ms=1.)
    trace = [replace(_job(sla=chat, alpha=1.), gen_target=24)]
    for policy in POLICIES:
        report = SelkieServeSim(_surface()).run(trace, policy)
        assert report.ttft_violations == 1
        assert 0 < report.max_buffered_tokens <= 2
        assert report.client_makespan_ms >= report.int_ttft_mean_ms + 23 * chat.pace_ms - 1e-8
        assert report.client_makespan_ms - report.makespan_ms <= 2 * chat.pace_ms + 1e-8


def test_matched_budget_allows_speculation_at_the_knee():
    surface = _surface()
    # At eight roots the old budget left no speculative rows. Four accepted
    # positions per stream fit exactly in one 32-token verifier dispatch.
    jobs = [replace(_job(i, DELTA, alpha=1.), gen_target=4) for i in range(8)]
    assert surface.max_t == 32
    sim = SelkieServeSim(surface)
    assert sim.run(jobs, POLICIES[0]).total_steps == 4
    for policy in POLICIES[1:]:
        assert sim.run(jobs, policy).total_steps == 1


def test_cpu_selection_budget():
    """Time the full public call. Refresh prices via real commits between selections."""
    scheduler = DynamicHeterogeneousScheduler(_surface())
    now = 0.
    for i in range(16):
        model = (DENSE, MOE, DELTA, "replica")[i % 4]
        sla = (SLAConfig(tier="interactive", target_tok_s=20.) if i < 2 else
               SLAConfig(tier="batch") if i >= 8 else SLAConfig())
        scheduler.on_job_arrival(_job(i, model, 16384 if i in (5, 7) else 2048, sla=sla,
                                      prompt=24576 if i >= 8 else 0, alpha=.4 + .03 * i), now)
    durations = []
    for tick in range(2400):
        if tick % 100 == 0:
            scheduler.update_spec_curve("0", SpecCurve(.4 if tick % 200 else .95))
        start = perf_counter_ns()
        d = scheduler.select_next_step(now)
        durations.append((perf_counter_ns() - start) / 1000.)
        assert d.decision_us <= durations[-1]
        now += d.predicted_step_ms
        scheduler.commit_step(d, StepReceipt(d.predicted_step_ms, dict.fromkeys(d.decode_job_ids, 1),
                                             dict(d.prefill_alloc), dispatch_id=d.dispatch_id), now)
    assert len(scheduler.jobs) == 16 and any(j.prefill_rem for j in scheduler.jobs.values())
    assert all(j.steps_run > 0 for j in scheduler.jobs.values())
    durations.sort()
    p50, p95, p99 = (durations[int(len(durations) * p) - 1] for p in (.5, .95, .99))
    print("CPU selection (us) p50, p95, p99", p50, p95, p99)
    assert p95 < 20. and p99 < 50.


def test_cpu_selection_paced_wakeup_budget():
    """Paced client wake-up must swap precomputed state without sorting in select_next_step."""
    scheduler = DynamicHeterogeneousScheduler(_surface())
    chat_sla = SLAConfig(tier="interactive", target_tok_s=20., max_credit_tokens=1.)
    for i in range(4):
        model = (DENSE, MOE, DELTA, "replica")[i]
        scheduler.on_job_arrival(_job(i, model, 2048, sla=chat_sla, alpha=0.), 0.)
    now = 0.
    wake_durations = []
    for _ in range(1200):
        d = scheduler.select_next_step(now)
        if d is None:
            now = scheduler.next_ready_ms
            start = perf_counter_ns()
            d = scheduler.select_next_step(now)
            wake_durations.append((perf_counter_ns() - start) / 1000.)
            assert d is not None and d.decision_us <= wake_durations[-1]
        now += d.predicted_step_ms
        scheduler.commit_step(d, StepReceipt(d.predicted_step_ms, dict.fromkeys(d.decode_job_ids, 1),
                                             {}, dispatch_id=d.dispatch_id), now)
    assert len(wake_durations) >= 50
    wake_durations.sort()
    p50, p95, p99 = (wake_durations[int(len(wake_durations) * p) - 1] for p in (.5, .95, .99))
    print("CPU paced wake-up (us) p50, p95, p99", p50, p95, p99)
    assert p95 < 50.


def test_cpu_selection_stress():
    # Keep every cohort eligible for the fair pass, so no urgent short cut
    # can bypass the exclusion check. Each model splits 3 short + 1 long.
    model = _models()[DENSE]
    specs = {f"replica{i}": model for i in range(16)}
    surface = CostSurface.from_models(UNIFIED, specs, runtime="m4_direct")
    engines = tuple(EngineBudget(f"aux{i}", "other", 1., is_background=True) for i in range(24))
    scheduler = DynamicHeterogeneousScheduler(surface, replace(surface.shared_bus, engines=engines))
    sla = SLAConfig(tier="interactive", p99_itl_cap_ms=100000., max_stall_ms=100000.)
    for i, name in enumerate(specs):
        for k in range(4):
            scheduler.on_job_arrival(_job(4*i+k, name, 2048 if k < 3 else 24576, sla=sla,
                                          first_token_ms=0., alpha=0.), 0.)
    assert len(scheduler.jobs) == 64 and len(scheduler._candidates) == 32
    durations = []
    for tick in range(2400):
        now = tick * .01
        start = perf_counter_ns()
        d = scheduler.select_next_step(now)
        durations.append((perf_counter_ns() - start) / 1000.)
        assert d.decision_us <= durations[-1]
    durations.sort()
    p50, p95, p99 = (durations[int(len(durations) * p) - 1] for p in (.5, .95, .99))
    print("CPU selection stress (us) p50, p95, p99", p50, p95, p99)
    assert p95 < 50.


def test_runtime_purity():
    import selkie

    assert selkie.DynamicHeterogeneousScheduler is DynamicHeterogeneousScheduler
    root = Path(__file__).resolve().parents[1] / "runtime"
    allowed = ("_platform", "runtime", "lower.stagger", "lower.learn_verify", "lower.counter_guided",
               "lower.hw_solver",
               "learn_math", "calibrate", "counters", "optimize", "verifier",
               "model_sim", "sim", "hw_knowledge", "dsl", "models", "contracts", "target",
               "speculative_contracts", "representation_contracts")
    names = re.compile(r"apple|nvidia|h100|b200|m[1-9]|tpu|v6e|sm90|sm100", re.I)
    for path in root.glob("*.py"):
        tree = ast.parse(path.read_text())
        for line, target in _imports(tree, "selkie.runtime"):
            assert (target.split(".")[0] in sys.stdlib_module_names | {"numpy"}
                    or any(target == "selkie." + part or target.startswith("selkie." + part + ".")
                           for part in allowed)), (path, line, target)
        if path.name.startswith("learn_"):
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.Compare, ast.If, ast.IfExp, ast.Match, ast.While)):
                expr = getattr(node, "test", node)
                for literal in ast.walk(expr):
                    if isinstance(literal, ast.Constant) and isinstance(literal.value, str):
                        assert not names.search(literal.value), (path, node.lineno, literal.value)


def test_overload_serves_most_urgent_streams_per_ms():
    sched = DynamicHeterogeneousScheduler(_surface())
    chat = SLAConfig(tier="interactive", target_tok_s=20)
    # The oldest miss is expensive. Two slightly later misses share one pass.
    sched.on_job_arrival(_job(0, MOE, 24576, sla=chat, first_token_ms=1.), 0.)
    for i in (1, 2):
        sched.on_job_arrival(_job(i, sla=chat, first_token_ms=10., client_drain_ms=10.), 0.)
    d = sched.select_next_step(100.)
    assert d.tier_reason == "tier1a_interactive" and d.decode_job_ids == ("1", "2")


def test_single_use_generation_and_completion_order():
    sched = DynamicHeterogeneousScheduler(_surface())
    job = _job(alpha=0.)
    sched.on_job_arrival(job, 0.)
    stale = sched.select_next_step(0.)
    decision = sched.select_next_step(0.)
    assert stale.dispatch_id < decision.dispatch_id
    receipt = StepReceipt(10., {"0": 1}, {}, dispatch_id=decision.dispatch_id)
    with pytest.raises(ValueError):
        sched.commit_step(stale, replace(receipt, dispatch_id=stale.dispatch_id), 10.)
    with pytest.raises(ValueError):
        sched.commit_step(decision, replace(receipt, dispatch_id=stale.dispatch_id), 10.)
    assert job.generated == job.virtual_finish == 0
    sched.commit_step(decision, receipt, 10.)
    before = replace(job)
    with pytest.raises(ValueError):
        sched.commit_step(decision, receipt, 10.)
    current = sched.select_next_step(10.)
    with pytest.raises(ValueError):
        sched.commit_step(current, replace(receipt, dispatch_id=current.dispatch_id), 9.)
    assert job == before and job.generated == 1 and job.virtual_finish == 10.
    sched.commit_step(current, replace(receipt, dispatch_id=current.dispatch_id), 20.)
    assert job.generated == 2


def test_padded_prefill_receipt_rejected_before_charge():
    sched = DynamicHeterogeneousScheduler(_surface())
    job = _job(prompt=3)
    sched.on_job_arrival(job, 0.)
    decision = sched.select_next_step(0.)
    assert decision.bucket.prefill_chunk == 8
    before = replace(job)
    with pytest.raises(ValueError):
        sched.commit_step(decision, StepReceipt(10., {}, {"0": 8}, dispatch_id=decision.dispatch_id), 10.)
    assert job == before and sched.system_vt == 0.
    sched.commit_step(decision, StepReceipt(10., {}, {"0": 3}, dispatch_id=decision.dispatch_id), 10.)
    assert job.ctx_len == 1027 and job.prefill_rem == 0


def test_receipt_validation_is_atomic():
    sched = DynamicHeterogeneousScheduler(_surface())
    j = _job(alpha=0.)
    sched.on_job_arrival(j, 0.)
    decision = sched.select_next_step(0.)
    for counts in ({"0": 2}, {"unknown": 1}):
        with pytest.raises(ValueError):
            sched.commit_step(decision, StepReceipt(8., counts, {}, dispatch_id=decision.dispatch_id), 8.)
        assert j.generated == j.steps_run == j.last_step_ms == j.virtual_finish == 0
    sched.commit_step(decision, StepReceipt(8., {}, {}, dispatch_id=decision.dispatch_id), 8.)
    assert j.last_step_ms == 0. and j.virtual_finish == 8.


@pytest.mark.parametrize("policy", list(FairnessPolicy))
def test_oversubscribed_rotation_and_burst_preemption(policy):
    sched = DynamicHeterogeneousScheduler(_surface(), fairness_policy=policy)
    jobs = [_job(i, alpha=0.) for i in range(20)] + [_job(20, MOE, alpha=0.)]
    for j in jobs:
        sched.on_job_arrival(j, 0.)
    now = 0.
    seen = set()
    deadline = min(j.sla.max_stall_ms for j in jobs)
    while now < deadline and not all(j.generated for j in jobs):
        d = sched.select_next_step(now)
        assert 1 <= len(d.decode_job_ids) <= d.bucket.batch_size <= 16
        assert d.predicted_step_ms > 0.
        seen.add(d.tier_reason)
        now += d.predicted_step_ms
        sched.commit_step(d, StepReceipt(d.predicted_step_ms, dict.fromkeys(d.decode_job_ids, 1), {},
                                         dispatch_id=d.dispatch_id), now)
        if sum(j.steps_run for j in jobs[:20]) == 32:
            assert all(j.generated for j in jobs[:20])
    assert all(j.first_token_ms is not None and j.first_token_ms <= j.sla.max_stall_ms for j in jobs)
    assert "tier2_burst" in seen
    sched.on_job_arrival(_job(21, DELTA, sla=SLAConfig(tier="interactive")), now)
    assert sched.select_next_step(now).tier_reason == "tier1a_ttft"


def test_simulation_handles_idle_periods_and_empty_traces():
    sim = SelkieServeSim(_surface())
    assert sim.run([]).agg_decode_tok_s == 0.
    trace = [replace(_job(0), gen_target=1), replace(_job(1, MOE), arrival_ms=1000., gen_target=1)]
    for policy in POLICIES:
        result = sim.run(trace, policy)
        assert result.switch_count == result.switch_ovh_pct == 0
        assert 1000. < result.makespan_ms < 1100. and result.max_stall_ms < 100.
        assert result.agg_decode_tok_s == pytest.approx(2000. / result.makespan_ms)
        # Queued work arrived before the first dispatch finished. No idle gap.
        queued = sim.run([trace[0], replace(trace[1], arrival_ms=1.)], policy)
        assert queued.switch_count == 1 and queued.switch_ovh_pct > 0


def test_pending_root_respects_own_first_token_deadline():
    sched = DynamicHeterogeneousScheduler(_surface())
    # The single-row root takes 6.04 ms and the full step takes 7.499 ms.
    chat = _job(sla=SLAConfig(tier="interactive", ttft_cap_ms=7.))
    sched.on_job_arrival(chat, 0.)
    step = sched.select_next_step(0.)
    candidate = sched._candidates[step.cohort_key]
    assert candidate.fast.cost <= chat.sla.ttft_cap_ms < candidate.full.cost
    assert step.stream_verify_m == (1,)
    assert step.predicted_step_ms <= chat.sla.ttft_cap_ms


@pytest.mark.parametrize("first_token", [None, 0.])
def test_mixed_prefill_respects_interactive_decode_deadline(first_token):
    sched = DynamicHeterogeneousScheduler(_surface())
    chat = _job(sla=SLAConfig(tier="interactive", ttft_cap_ms=16., p99_itl_cap_ms=16.),
                first_token_ms=first_token)
    sched.on_job_arrival(chat, 0.)
    sched.on_job_arrival(_job(1, prompt=64), 0.)
    step = sched.select_next_step(0.)
    candidate = sched._candidates[step.cohort_key]
    assert candidate.fast.cost <= 16. < candidate.full.cost
    assert step.decode_job_ids == ("0",) and step.prefill_alloc == (("1", 8),)
    assert step.predicted_step_ms <= 16.


def test_arrival_burst_partitions_once_per_model_at_selection(monkeypatch):
    sched = DynamicHeterogeneousScheduler(_surface())
    calls = []
    partition = sched._partition

    def count(model, index, jobs, now, out):
        calls.append((model, len(jobs)))
        return partition(model, index, jobs, now, out)

    monkeypatch.setattr(sched, "_partition", count)
    for i in range(64):
        sched.on_job_arrival(_job(i, (DENSE, MOE)[i % 2]), 1.)
    assert calls == []
    with pytest.raises(ValueError):
        sched.select_next_step(0.)
    assert sched.select_next_step(1.) is not None
    assert sorted(calls) == sorted([(DENSE, 32), (MOE, 32)])
    assert {j.job_id for c in sched._candidates.values() for j in c.jobs} == set(sched.jobs)
