"""CPU contracts for ragged speculative serving and multistream verification."""
import ast
from contextlib import contextmanager
from dataclasses import replace
from itertools import product
import math
from pathlib import Path
import platform
from random import Random
import re
from statistics import median
import struct
import sys
from time import perf_counter_ns
from types import SimpleNamespace
import warnings

import pytest
from selkie.models import sparse_decoder

from selkie.cli import _imports
from selkie.lower.execution_plan import AccessMode, verify_execution_plan
from selkie.model_sim import resolve_profile, simulate_model
from selkie.runtime import credit_kkt as kkt, fairness
from selkie.runtime.types import Job, SLAConfig, SpecCurve


def _subtrees(rates, share):
    """Enumerate all rooted subtrees by independently omitting or keeping each child."""
    if not rates:
        return [(1, 1.)]
    p = rates[0]
    q = min(p, (1 - p) * share)
    options = [(0, 0.)] + _subtrees(rates[1:], share)
    return [(1 + a + b, 1 + p * x + q * y)
            for (a, x), (b, y) in product(options, repeat=2)]


def _check_forest(plan):
    assert tuple(map(len, plan.nodes_by_stream)) == plan.stream_widths
    assert sum(plan.stream_widths) == plan.m_eff <= plan.bucket_rows
    expected = 0.
    for nodes in plan.nodes_by_stream:
        assert 1 <= len(nodes) <= 16
        assert nodes[0] == kkt.TreeNodeSpec(0, -1, 0, 1., 0.)
        mass = [1.]
        for i, node in enumerate(nodes[1:], 1):
            assert node.node_id == i and 0 <= node.parent_id < i
            assert node.depth == nodes[node.parent_id].depth + 1 <= 7
            assert 0 < node.prob <= 1
            mass.append(mass[node.parent_id] * node.prob)
        for parent in nodes:
            assert sum(n.prob for n in nodes if n.parent_id == parent.node_id) <= 1 + 1e-12
        expected += sum(mass)
    assert plan.expected_tokens == pytest.approx(expected, abs=1e-12)
    assert plan.max_depth == max(n.depth for tree in plan.nodes_by_stream for n in tree)


@pytest.mark.parametrize("share", [0., .25, 1.])
@pytest.mark.parametrize("curves", [
    (SpecCurve(.43), SpecCurve(.817)),
    (SpecCurve(.92, (.31,)), SpecCurve(.05, (.79, .23))),
])
def test_kkt_matches_exhaustive_forests(curves, share):
    rates = [(c.accept_rates + (c.alpha,) * 2)[:2] for c in curves]
    feasible = [(a + b, x + y) for (a, x), (b, y) in
                product(*(_subtrees(r, share) for r in rates))]
    for budget in range(2, 16):
        plan = kkt.allocate_ragged_trees(curves, budget, max_depth_cap=2, sibling_share=share)
        _check_forest(plan)
        assert plan.max_depth <= 2 and plan.m_eff <= budget
        optimum = max(gain for cost, gain in feasible if cost <= budget)
        assert plan.expected_tokens == pytest.approx(optimum, abs=1e-12)


def test_kkt_exhaustion_ties_and_zero_depth():
    curves = (SpecCurve(1.), SpecCurve(0.), SpecCurve(1.))
    with pytest.raises(ValueError):
        kkt.allocate_ragged_trees(curves, 2)
    roots = kkt.allocate_ragged_trees(curves, 64, max_depth_cap=0)
    assert roots.stream_widths == (1, 1, 1) and roots.expected_tokens == 3
    for budget in range(3, 19):
        plan = kkt.allocate_ragged_trees(curves, budget)
        _check_forest(plan)
        assert plan.stream_widths == (min(8, budget // 2), 1, min(8, (budget - 1) // 2))
        assert plan.expected_tokens == min(budget, 17)
    tied = kkt.allocate_ragged_trees([SpecCurve(1., (.5,))], 4, sibling_share=1.)
    _check_forest(tied)
    assert [n.depth for n in tied.nodes_by_stream[0]] == [0, 1, 1, 2]


def test_nodes_and_path_limits_are_independent_and_drafts_run_in_parallel():
    curves = (SpecCurve(.95, draft_ms_per_token=1., max_m=16),
              SpecCurve(.6, draft_ms_per_token=5., max_m=3))
    plan = kkt.allocate_ragged_trees(curves, 64, max_nodes_per_stream=32, max_path_len=16)
    _check_forest(plan)
    assert plan.stream_widths == (16, 7)
    assert plan.max_depth == 7 and plan.draft_ms == max(7 * 1., 2 * 5.)
    chain = kkt.allocate_ragged_trees(curves, 64, branching_factor=1)
    assert chain == kkt.allocate_ragged_trees(curves, 64, sibling_share=0.)
    assert chain == kkt.allocate_ragged_trees(curves, 64, allow_branching=False)
    assert chain.stream_widths == (8, 3) and chain.draft_ms == 10.


def test_geometric_lut_warm_median_under_30_us():
    # Distinct inputs exercise allocation even with the whole-plan cache enabled.
    rng = Random(91)
    grid = [SpecCurve(i / 100) for i in range(40, 96)]
    batches = [tuple(rng.sample(grid, 16)) for _ in range(321)]
    times = []
    for curves in batches:
        start = perf_counter_ns()
        plan = kkt.allocate_ragged_trees(curves, 64)
        times.append(perf_counter_ns() - start)
        assert plan.m_eff == 64
    assert median(times[20:]) / 1000 < 30


def _job(name="client", *, slots=8, **changes):
    sla = SLAConfig("interactive", target_tok_s=50, max_credit_tokens=slots)
    return replace(Job(name, "model", sla, SpecCurve(1.), 0., 8, 0, 8, 1000), **changes)


def _point(batch=1, rows=16, ctx=1024, wall=4., **changes):
    return replace(kkt.RaggedPricePoint("model", batch, rows, ctx, False, wall, wall,
                                        1000., True), **changes)


def test_selection_excludes_full_clients_and_caps_each_path_before_allocation():
    full = _job("full", generated=9, first_token_ms=0., client_drain_ms=160.)
    assert full.available_tokens(0.) == 0
    ready = (_job("credit", slots=1), _job("remaining", gen_target=5, generated=2),
             _job("context", ctx_len=60), _job("path", spec_curve=SpecCurve(1., max_m=16)))
    point = _point(batch=4, rows=32, ctx=64)
    table = kkt.RaggedPriceTable.from_points([point])
    selected, plan, price = kkt.select_ragged_spec_plan((full, *ready), table)
    assert selected == ready and price == point
    assert plan.stream_widths == (2, 3, 4, 8)
    assert kkt.select_ragged_spec_plan([full], table) == ((), None, None)


def test_selection_limits_expansion_and_compares_root_only_even_when_not_requested():
    root = _point(rows=1, wall=1.)
    wide = _point(wall=3.)
    table = kkt.RaggedPriceTable.from_points([wide, root])
    jobs = [_job(spec_curve=SpecCurve(.5))]
    _, plan, price = kkt.select_ragged_spec_plan(jobs, table, row_budgets=(16,))
    assert price == root and plan.m_eff == 1
    # At a one-edge limit both siblings still fit.
    table = kkt.RaggedPriceTable.from_points([_point(wall=1.)])
    _, plan, _ = kkt.select_ragged_spec_plan(jobs, table, max_depth_cap=1)
    assert plan.max_depth == 1 and plan.stream_widths == (3,)
    _, plan, _ = kkt.select_ragged_spec_plan(jobs, table, max_depth_cap=0)
    assert plan.max_depth == 0 and plan.stream_widths == (1,)


def test_depth_limit_redirects_rows_during_expansion():
    # Without the limit both extra rows go to the perfect stream. Clipping
    # afterward would leave the other stream with only its root.
    jobs = [_job("perfect"), _job("other", spec_curve=SpecCurve(.6))]
    table = kkt.RaggedPriceTable.from_points([_point(batch=2, rows=4)])
    _, plan, _ = kkt.select_ragged_spec_plan(jobs, table, row_budgets=(4,), max_depth_cap=1)
    assert plan.stream_widths == (2, 2)
    assert plan.expected_tokens == pytest.approx(3.6)


@pytest.mark.parametrize("points", [[], [_point(fits_ram=False)], [_point(ctx=8)],
                                   [_point(ctx=7)], [_point(model_id="other")]])
def test_selection_refuses_unpriced_dispatch(points):
    table = kkt.RaggedPriceTable.from_points(points)
    assert kkt.select_ragged_spec_plan([_job()], table, allow_extrapolation=True) == ((), None, None)


def test_table_never_clamps_to_an_undersized_point():
    point = _point(batch=2)
    table = kkt.RaggedPriceTable.from_points([point])
    assert table.lookup("model", 1, 9, 900) == point
    for shape in ((3, 16, 900), (2, 17, 900), (2, 16, 1025)):
        with pytest.raises(ValueError):
            table.lookup("model", *shape)
    jobs = [_job(str(i)) for i in range(3)]
    assert kkt.select_ragged_spec_plan(jobs, table, allow_extrapolation=True) == ((), None, None)


def test_credit_uses_only_realized_tokens_and_the_old_generated_count(monkeypatch):
    calls = []
    update = fairness.update_token_credit

    def record(job, now, count):
        calls.append((job.generated, now, count))
        update(job, now, count)

    monkeypatch.setattr(fairness, "update_token_credit", record)
    job = _job(prefill_rem=3)
    kkt.update_realized_credit(job, 2., 5)
    assert job.generated == job.client_drain_ms == 0 and job.first_token_ms is None
    job.prefill_rem = 0
    assert kkt.realized_credit_slack_ms(job, 4.) == 194.
    kkt.update_realized_credit(job, 5., 1)
    assert job.generated == 1 and job.first_token_ms == job.client_drain_ms == 5.
    kkt.update_realized_credit(job, 7., 3)
    assert job.generated == 4 and job.last_step_ms == 7. and job.client_drain_ms == 65.
    before = replace(job)
    kkt.update_realized_credit(job, 9., 0)
    assert job == before
    assert calls == [(0, 2., 0), (0, 5., 1), (1, 7., 3), (4, 9., 0)]
    assert kkt.realized_credit_slack_ms(job, 9.) == 65 + 80 - 9 - 2
    job.sla = replace(job.sla, max_stall_ms=15.)
    assert kkt.realized_credit_slack_ms(job, 9.) == 7 + 15 - 9 - 2


def test_admission_reserves_one_or_zero_emitted_tokens():
    # Two passes each cost 4 + 2 ms. The first token is due by 10 ms.
    job = _job(sla=SLAConfig("interactive", target_tok_s=50, ttft_cap_ms=10, p99_itl_cap_ms=15))
    before = replace(job)
    assert kkt.admit_microburst_cohort([job], lambda batch: 4., now_ms=0.) == (job,)
    assert kkt.admit_microburst_cohort([job], lambda batch: 4., now_ms=0., allow_zero_emit=True) == ()
    assert job == before
    # Even perfect forecasts cannot promise more than one token. The next
    # delivery deadline at 6 + .4 * 14 is too early for recovery at 12.
    tighter = replace(job, sla=replace(job.sla, p99_itl_cap_ms=14))
    assert kkt.admit_microburst_cohort([tighter], lambda batch: 4., now_ms=0.) == ()


def test_edf_reserves_excluded_recovery_batches_jitter_and_switches():
    def client(name, model, deadline):
        return _job(name, model_id=model, gen_target=1,
                    sla=SLAConfig("interactive", ttft_cap_ms=deadline))

    urgent = client("first", "a", 6)
    jobs = [client("last", "c", 30), client("second", "b", 15), urgent,
            client("third", "b", 15), client("fourth", "b", 21)]
    before = list(map(replace, jobs))
    # A finishes at 6, two B batches at 15 and 21, and C at 30.
    opts = dict(now_ms=0., max_batch=2, switch_ms=3., jitter_ms=2.)
    assert kkt.admit_microburst_cohort(jobs, lambda batch: 4., **opts) == (urgent,)
    assert jobs == before
    jobs[0] = client("last", "c", 29)
    assert kkt.admit_microburst_cohort(jobs, lambda batch: 4., **opts) == ()


@pytest.mark.parametrize("target", ["m5_ultra_80c", "b200_180gb_sm100", "tpu_v6e_1"])
def test_prices_are_physical_and_invariant_to_opaque_profile_names(target):
    profile = resolve_profile(target)
    key = replace(profile.key, backend="unknown", sku="opaque", arch="anonymous", device_uuid="new")
    model = sparse_decoder(tiny=True, max_len=256)
    grid = dict(batch_sizes=(32,), row_budgets=(64,), ctx_buckets=(256,))
    table = kkt.build_ragged_price_table(profile, model, **grid)
    assert kkt.build_ragged_price_table(replace(profile, key=key), model, **grid) == table
    for width in (1, 2):
        point = table.lookup(model.name, 32, 32 * width, 256)
        assert (point.batch_size, point.row_budget, point.ctx_bucket) == (32, 32 * width, 256)
        bound = sparse_decoder(tiny=True, max_len=256, max_batch=32, max_verify_m=width)
        report = simulate_model(bound, profile, m=width, ctx=256, use_calibrated_draft=False)
        assert point.gpu_ms == pytest.approx(report.gpu_ms_per_round)
        assert point.wall_ms == pytest.approx(report.wall_ms_per_round)
        assert point.fits_ram == report.fits_ram and point.dram_bytes > 0


@pytest.mark.parametrize("policy", ["reactive_m1", "uniform_bucket_no_credit",
                                    "realized_credit_uniform", "realized_credit_kkt"])
def test_replay_conserves_tokens_and_counts_only_paced_deliveries(policy):
    streams = [_job("one"), _job("two")]
    before = list(map(replace, streams))
    table = kkt.RaggedPriceTable.from_points([_point(batch=2)])
    result = kkt.replay_credit_serving(streams, table, policy=policy, duration_ms=200.,
                                       max_credit_tokens=3, seed=5)
    assert streams == before
    assert result.total_produced == result.total_delivered + result.buffered_tokens_end
    assert result.saturated_tok_s == pytest.approx(result.total_produced / .2)
    assert result.paced_delivered_tok_s == pytest.approx(result.total_delivered / .2)
    # First delivery at 4 ms, then at most one per 20 ms per client.
    assert 0 < result.total_delivered <= 2 * 10
    assert result.itl_p50_ms >= 20
    if policy == "uniform_bucket_no_credit":
        assert result.total_delivered == 20 and result.buffered_tokens_end > 2 * 3
        assert result.paced_delivered_tok_s < result.saturated_tok_s
    else:
        assert result.deadline_misses == 0
        assert 0 <= result.buffered_tokens_end <= 2 * 3
        assert result.total_produced <= 2 * (10 + 3)
        if policy == "reactive_m1":
            assert result.mean_m_eff == result.mean_cohort_b and result.buffered_tokens_end == 0
        else:
            assert result.mean_m_eff > result.mean_cohort_b


def test_replay_counts_expired_interactive_deadline_at_horizon():
    sla = SLAConfig(tier="interactive", target_tok_s=50., ttft_cap_ms=2., p99_itl_cap_ms=20.,
                    max_stall_ms=50., max_credit_tokens=1.)
    job = _job("late", sla=sla)
    table = kkt.RaggedPriceTable.from_points([_point(batch=1, wall=10., gpu_ms=10.)])
    result = kkt.replay_credit_serving([job], table, policy="reactive_m1", duration_ms=5.)
    assert result.total_delivered == 0 and result.deadline_misses == 1
    # Fully generated stream with an undelivered overdue buffered token must also record a miss.
    buf_sla = SLAConfig(tier="interactive", target_tok_s=50., p99_itl_cap_ms=10., max_credit_tokens=1.)
    buf_job = _job("buf", sla=buf_sla, gen_target=2)
    buf_res = kkt.replay_credit_serving([buf_job], kkt.RaggedPriceTable.from_points(
        [_point(wall=1., gpu_ms=1.)]), policy="realized_credit_kkt", duration_ms=15., jitter_ms=0.)
    assert buf_res.total_produced == 2 and buf_res.total_delivered == 1 and buf_res.deadline_misses == 1


def test_shared_prefix_pricing_requires_common_prefix():
    p_priv = _point(batch=2, rows=16, wall=10., shared_prefix=False)
    p_sh = _point(batch=2, rows=16, wall=5., shared_prefix=True)
    table = kkt.RaggedPriceTable.from_points([p_priv, p_sh])
    j1 = replace(_job("a"), shared_prefix_len=1)
    j2 = replace(_job("b"), shared_prefix_len=7)
    j3 = replace(_job("c"), shared_prefix_len=7)
    _, _, mixed = kkt.select_ragged_spec_plan([j1, j2], table, row_budgets=(16,))
    _, _, common = kkt.select_ragged_spec_plan([j2, j3], table, row_budgets=(16,))
    assert mixed is not None and mixed.shared_prefix is False
    assert common is not None and common.shared_prefix is True


def test_admit_credit_blocked_client_not_falsely_stalled():
    sla = SLAConfig(tier="interactive", target_tok_s=50., ttft_cap_ms=50., p99_itl_cap_ms=200.,
                    max_stall_ms=10., max_credit_tokens=1.)
    job = _job("paced", sla=sla)
    job.first_token_ms = 0.
    job.last_step_ms = 4.
    job.client_drain_ms = 24.  # Credit-blocked until t=24 ms after receiving a 2-token burst.
    job.generated = 2
    assert job.next_ready_ms == 24.
    admitted = kkt.admit_microburst_cohort([job], lambda batch: 4., now_ms=24., jitter_ms=0.)
    assert admitted == (job,)


def test_allocator_is_sdk_free_and_has_no_chip_name_branches():
    tree = ast.parse(Path(kkt.__file__).read_text())
    forbidden = {"mlx", "torch", "cuda", "cupy", "triton", "jax", "jaxlib",
                 "Metal", "experiments", "ops"}
    for line, target in _imports(tree, kkt.__package__):
        assert target.partition(".")[0] not in forbidden, (line, target)
        assert not target.startswith("selkie.backends."), (line, target)
    for branch in ast.walk(tree):
        if isinstance(branch, (ast.If, ast.IfExp)):
            for node in ast.walk(branch.test):
                if isinstance(node, ast.Attribute):
                    assert node.attr not in {"sku", "arch", "device_uuid", "chip"}
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    assert not node.value.lower().startswith(
                        ("apple", "nvidia", "m5", "b200", "sm100", "tpu", "v6e"))


# Interleaved streams with a branch. The long path visits physical rows 2, 0, 3, 5.
def _check_metal_source(source):
    source = re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.S)
    assert "#define FP(" in source
    assert not re.search(r"\busing\s+FP\b|\bFP\s*::", source)
    # Track the enclosing top-level function even across multi-line
    # signatures and nested blocks. Helpers may take threadgroup pointers.
    tokens = r"\bkernel\s+void\b|[{}]|\bthreadgroup\s+\w+\s+\w+\s*\["
    kernel = False
    depth = arrays = 0
    for match in re.finditer(tokens, source):
        token = match.group()
        if token.startswith("kernel"):
            kernel = True
        elif token == "{":
            depth += 1
        elif token == "}":
            depth -= 1
            if not depth:
                kernel = False
        else:
            assert kernel and depth, token
            arrays += 1
    assert arrays and depth == 0
