from itertools import product
from statistics import median
from time import perf_counter_ns

import pytest

from selkie import autodiff as ad, train_sim as sim
from selkie.lower import checkpointing as cp
from selkie.models import llama3_8b


def test_materialization_delta():
    mib = 1 << 20
    h, y = 43*mib, 16*mib
    assert cp.compute_h_keep_bytes(h, 0) == 2*h
    assert cp.compute_h_keep_bytes(h, 1) == h
    sigmoid = cp.price_remat_delta_bytes(h, 0)
    hidden = cp.price_remat_delta_bytes(h, 1, transient_writes=h, transient_reads=h)
    norm = cp.price_remat_delta_bytes(y, 1, closure_reads=y + 2*8192, transient_writes=y, transient_reads=y)
    assert [round(v / mib, 2) for v in (sigmoid, hidden, norm)] == [-86, 43, 32.02]
    delta = round((sigmoid + hidden + norm) / mib, 2)
    assert delta == -10.98 and round(2206.07 - 2217.05 - delta, 2) == 0


def _measure(rows, indices):
    choices = [row[i] for row, i in zip(rows, indices)]
    return (sum(p for p, _, _ in choices) + max(w for _, w, _ in choices),
            sum(t for _, _, t in choices))


@pytest.mark.parametrize("length", range(1, 7))
@pytest.mark.parametrize("uniform", (False, True))
def test_exhaustive_small_chains(length, uniform):
    # KEEP, transient replay and a pre-priced rebuilt turn. Offload is illegal.
    menus = (((9, 1, 0), (4, 4, 2), (0, 8, 7)), ((8, 2, 0), (2, 7, 1), (0, 10, 4)))
    rows = tuple(menus[0 if uniform else i % 2] for i in range(length))
    exhaustive = [_measure(rows, path) for path in product(range(3), repeat=length)]
    for budget in range(10 * length + 2):
        expected = min((time for peak, time in exhaustive if peak <= budget), default=None)
        path = cp.solve_hierarchical_rb_dp(rows, budget)
        if expected is None:
            assert path is None
        else:
            peak, time = _measure(rows, path)
            assert peak <= budget and time == expected


def test_ceiling_buckets_and_exact_witnesses():
    budget = 40 << 30
    d = cp._bucket_width(budget)
    assert cp.K_MAX == 4096 and budget // d == 4096
    assert cp._bucket_width(budget + 1) == d + 1
    rows = (((budget // 64, 8192, 0), (8192, 8196, 1), (4, 8192, 2)),) * 80
    path = cp.solve_hierarchical_rb_dp(rows, budget)
    assert sum((row[i][0] + d - 1) // d for row, i in zip(rows, path)) * d + 8196 <= budget
    # Each witness occupies less than one extra bucket, but the rounded
    # sum exceeds capacity. Neither exact schedule may be lost.
    rows = (((8196, 0, 0), (8192, 0, 1)),) * 80
    assert cp.solve_hierarchical_rb_dp(rows, 80*8196) == (0,) * 80
    assert cp.solve_hierarchical_rb_dp(rows, 80*8192) == (1,) * 80
    assert cp.solve_hierarchical_rb_dp(rows, 80*8192 - 1) is None


@pytest.mark.parametrize("slots", (1, 2, 3, 4))
def test_active_revolve_boundary(slots):
    entry = cp.align_bytes(257)
    actions = cp.build_revolve_schedule(8, slots)
    report = cp.verify_revolve_trace(actions, 8, slots, boundary_bytes=entry, turn_workspace_bytes=entry)
    capacity = (slots + 1) * entry
    assert report.modeled_reservation_bytes == capacity
    rows = (((slots * entry, entry, report.advances),),)
    assert cp.solve_hierarchical_rb_dp(rows, capacity) == (0,)
    assert cp.solve_hierarchical_rb_dp(rows, capacity - 1) is None


def _median_ms(fn, repetitions=9):
    fn()
    times = []
    for _ in range(repetitions):
        start = perf_counter_ns()
        fn()
        times.append(perf_counter_ns() - start)
    return median(times) / 1e6


def test_llama3_70b_solver_latency():
    spec = llama3_8b(max_len=8192, layers=80, d_model=8192, n_heads=64, kv_heads=8,
                     head_dim=128, ffn_dim=28672, vocab=128256)
    graph = ad.build_training_graph(spec, seq_len=2048)
    ref = sim._Ref(graph)
    target = sim.resolve_profile("tpu_v6e_1")
    digest = _median_ms(lambda: sim._graph_fingerprint.__wrapped__(ref))
    build = _median_ms(lambda: cp._Tape(graph, 1, 1))
    costs = _median_ms(lambda: sim._costs.__wrapped__(ref, target, 1, 1, 1, 1, .15, False))
    tape = cp._tape(ref)
    prices = sim._forward_costs(graph, target, ad.ShardingPlan())
    times = tuple(0. if o.op_id in tape.kv_proofs else prices[o.op_id][1] for o in tape.ops)
    menus, _ = cp._visit_menus(tape, times, 1)
    peak = tape.report.peak_act_bytes
    budget = peak * 35 // 100
    assert len(graph.spec.visits) == 80
    keep = cp.solve_remat(graph, target, act_budget_bytes=2 * peak)
    assert set(keep.op_actions.values()) == {ad.RematAction.KEEP} and keep.extra_ms == 0
    plan = cp.solve_remat(graph, target, act_budget_bytes=budget)
    assert plan.recompute_op_ids and plan.arena_peak_bytes <= budget
    # Time the uncached Level-2 search, then the full warmed planner.
    variants = [tuple(tuple((p + n, w, t) for p, w, t in row) for row in menus) for n in (8192, 8196)]
    latency = [_median_ms(lambda: cp.solve_hierarchical_rb_dp(rows, budget), 21)
               for rows in (menus, *variants)]
    warm = _median_ms(lambda: cp.solve_remat(graph, target, act_budget_bytes=budget), 21)
    print(f"80L S=2048 median ms digest={digest} tape={build} costs={costs} "
          f"level2={latency} warmed_solve_remat={warm}")
    assert max(*latency, warm) < 5.
