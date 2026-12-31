"""CPU selector and launch diagnostics. Run pytest with -s to see costs in µs.

The single-pass comparator is unsplit ms_nax_cascade_single. With one stream
of four rows it launches just eight groups on 80 cores. Splitting can win
even on tiny grids. S1C measured against multi-warp split stock_scalar, so
these choices do not imply a speedup against that baseline.
"""
import ast
from dataclasses import FrozenInstanceError, replace
import inspect
from math import ceil

import pytest

from types import SimpleNamespace
from selkie.backends.metal4.cascade_schedule import (
    CascadeLaunchSpec, cascade_partial_spans, cascade_split_launch_specs,
    choose_attention_strategy, effective_prefix_span,
)


def test_selector_has_no_workload_thresholds():
    source = inspect.getsource(choose_attention_strategy)
    assert "prefill" not in source.lower()
    tree = ast.parse(source)
    shape = {"P_eff", "S_min", "S_max", "Q_tiles", "q_rows", "rows", "stream_grid"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            if names & shape:
                assert all(n.value in (0, None) for n in ast.walk(node) if isinstance(n, ast.Constant)), (
                    ast.unparse(node)
                )
        if isinstance(node, ast.Constant):
            assert node.value not in (256, 512, 1024, 2048, 4096)


@pytest.mark.parametrize("suffix,visible", [(256, 767), (1022, 1), (1023, 0), (1024, 0), (1025, 0)])
def test_effective_prefix_sliding_boundary_and_mixed_roots(suffix, visible):
    lo, hi = 4096 + suffix, 4096 + 1030
    assert effective_prefix_span(4096, lo, hi, sliding=True, window=1024) == visible
    assert effective_prefix_span(4096, lo, hi, sliding=False, window=1024) == 4096
    assert effective_prefix_span(0, lo, hi, sliding=True, window=1024) == 0
    assert effective_prefix_span(9, 2, 5, sliding=False, window=1024) == 6


@pytest.fixture(scope="module", autouse=True)
def _diagnostic_header():
    print("\n  B  ×    M    P    S mode          q p s   single       s1       s2       s4  (µs)")


def _check_launches(plan, rows, batch):
    c = SimpleNamespace(n_heads=24, kv_heads=8)
    max_rows = 16 * ceil(rows / 16)
    specs = cascade_split_launch_specs(c, rows, batch, plan, max_rows=max_rows, cascade_partial_offset=128)
    # The dispatch bound covers all admissible ragged partitions. The selector
    # prices the smaller number of tiles actually occupied by this workload.
    grid = (8, (rows + 4 * min(rows, batch)) // 5, 1)
    p, s, q = plan.sk_p1, plan.sk_priv, plan.q_macro
    if plan.mode == "single_pass":
        assert (q, p, s, plan.skip_p1, plan.r_part) == (0, 0, 1, True, 0.0)
        assert specs == (CascadeLaunchSpec("single", "nax_cascade_single", grid, 128, 0, ()),)
        return
    if plan.mode == "cascade_fused":
        assert p > 0 and s == 0 and not plan.skip_p1 and plan.r_part == 0.0
        spans = cascade_partial_spans(max_rows, 24, p, 0, cascade_partial_offset=128)
        assert specs == (
            CascadeLaunchSpec("p1", f"nax_cascade_p1_q{q}_sk{p}", (8, ceil(rows * 3 / q), p), 128, 0, spans.p1),
            CascadeLaunchSpec("p2", f"nax_cascade_p2_sk{p}", grid, 128, 1, spans.merge),
        )
        return
    spans = cascade_partial_spans(max_rows, 24, p, s, cascade_partial_offset=128)
    expected = []
    if p:
        expected.append(CascadeLaunchSpec("p1", f"nax_cascade_p1_q{q}_sk{p}",
                                          (8, ceil(rows * 3 / q), p), 128, 0, spans.p1))
    expected.extend((
        CascadeLaunchSpec("priv", f"nax_cascade_priv_sk{s}", (8, grid[1], s), 128, 0, spans.priv),
        CascadeLaunchSpec("merge", f"nax_cascade_p2_merge_p{p}_s{s}", grid, 128, 1, spans.merge),
    ))
    assert specs == tuple(expected)


def _check_case(prefix, suffix, batch, width, mode, private):
    tiles = batch * ceil(width / 5)
    rows = batch * width
    plan = choose_attention_strategy(prefix, suffix, suffix, tiles, 8, 80, q_rows=rows)
    costs = dict(plan.candidate_costs_us)
    by_split = [min(us for name, us in costs.items() if name.endswith(f"_s{s}")) for s in (1, 2, 4)]
    assert (plan.mode, plan.sk_priv) == (mode, private), plan.candidate_costs_us
    assert plan.skip_p1 == (plan.sk_p1 == 0) == (not prefix or mode == "single_pass")
    assert list(costs.values()) == sorted(costs.values())
    assert plan.estimated_us == min(costs.values())
    if mode == "cascade_conc":
        assert plan.r_part == 130 * private / suffix
        assert plan.estimated_us == by_split[(1, 2, 4).index(private)] == min(by_split) < costs["single_pass"]
    else:
        assert plan.estimated_us < min(by_split)
    _check_launches(plan, rows, batch)
    print(f"\n✓ {batch:2} × {width:4} {prefix:4} {suffix:4} {plan.mode:12} "
          f"{plan.q_macro:2} {plan.sk_p1} {plan.sk_priv} {costs['single_pass']:8.2f}"
          + "".join(f" {cost:8.2f}" for cost in by_split))
    return plan


@pytest.mark.parametrize("rows", [2048, 4096])
def test_full_prefill(rows):
    _check_case(0, rows, 1, rows, "single_pass", 1)


def test_chunked_prefill():
    plan = _check_case(4096, 512, 1, 512, "cascade_conc", 1)
    assert plan.q_macro == 32 and plan.sk_p1 >= 1


@pytest.mark.parametrize("batch", [16, 32])
@pytest.mark.parametrize("sliding", [True, False])
@pytest.mark.parametrize("suffix,private", [(256, 1), (1024, 4)])
def test_four_rows_per_stream(batch, sliding, suffix, private):
    pos = 4096 + suffix
    prefix = effective_prefix_span(4096, pos, pos + 3, sliding=sliding, window=1024)
    _check_case(prefix, suffix, batch, 4, "cascade_conc", private)
    # When exact rows are unavailable a full stream tile is the conservative bound.
    default = choose_attention_strategy(prefix, suffix, suffix, batch, 8, 80)
    assert (default.mode, default.sk_priv) == ("cascade_conc", private)


@pytest.mark.parametrize("suffix,prefix,expected", [
    # Expected (prefix, private) splits for 1×4, 1×8, 5×1 and 5×4 respectively.
    (256,     0, [(0, 1), (0, 1), (0, 1), (0, 1)]),
    (256,   767, [(8, 0), (4, 2), (8, 0), (4, 1)]),
    (256,  4096, [(8, 0), (4, 1), (8, 0), (8, 0)]),
    (512,     0, [(0, 4), (0, 4), (0, 2), (0, 2)]),
    (512,   511, [(4, 2), (4, 2), (4, 2), (2, 1)]),
    (512,  4096, [(8, 0), (4, 1), (8, 0), (8, 0)]),
    (768,     0, [(0, 4), (0, 4), (0, 2), (0, 2)]),
    (768,   255, [(4, 4), (4, 4), (4, 2), (2, 2)]),
    (768,  4096, [(8, 0), (4, 1), (8, 0), (8, 0)]),
    (1024,    0, [(0, 4), (0, 4), (0, 2), (0, 2)]),
    (1024, 4096, [(8, 0), (4, 1), (8, 0), (4, 1)]),
])
def test_small_stream_grids(suffix, prefix, expected):
    grids = [(1, 4), (1, 8), (5, 1), (5, 4)]
    for (batch, width), (p, s) in zip(grids, expected, strict=True):
        mode = "single_pass" if (p, s) == (0, 1) else ("cascade_fused" if s == 0 else "cascade_conc")
        plan = _check_case(prefix, suffix, batch, width, mode, s)
        assert plan.sk_p1 == p
        if mode == "single_pass":
            continue
        args = (prefix, suffix, suffix, batch * ceil(width / 5), 8, 80)
        rows = batch * width
        # Every split candidate pays exactly one barrier. Cross the predicted
        # break-even point by one nanosecond in each direction.
        single = dict(plan.candidate_costs_us)["single_pass"]
        crossover = 2.1 + single - plan.estimated_us
        for delta, winner in [(-0.001, mode), (0.001, "single_pass")]:
            pick = choose_attention_strategy(*args, q_rows=rows, barrier_us=crossover + delta)
            assert pick.mode == winner
            assert pick.estimated_us == pytest.approx(single + min(delta, 0))
        # Decreasing bandwidth raises every split cost until single wins.
        times = [choose_attention_strategy(*args, q_rows=rows, partial_bw_gbs=bw).estimated_us
                 for bw in (4000, 400, 40, 4, 0.1)]
        assert times == sorted(times) and times[0] < times[-1] == single


def test_zero_suffix_charges_only_prefix_tiles_and_empty_private_plane():
    args = (4096, 0, 0, 1, 8, 80)
    plan = choose_attention_strategy(*args, q_rows=4)
    costs = dict(plan.candidate_costs_us)
    assert costs["single_pass"] == pytest.approx(2.0 + 2.1 + 64 * 4.05)
    assert (plan.mode, plan.sk_p1, plan.sk_priv, plan.r_part) == ("cascade_fused", 8, 0, 0.0)
    assert all(name.endswith("_s1") for name in costs if name.startswith("cascade_conc_"))
    plane = 4 * 24 * 130 * 4 / (1000 * 4000)
    conc_overhead = 3 * 2.0 + 2.1 + 1.8 + 5 * (2 * plane + 1.6)
    fused_overhead = 2 * 2.0 + 2.1 + 1.8 + 8 * (2 * plane + 1.6)
    assert plan.estimated_us == pytest.approx(64 / 8 * 4.05 * (80 / 64) + fused_overhead)
    assert costs["cascade_conc_q32_p4_s1"] == pytest.approx(
        64 / 4 * 3.6 * (2 * 80 / 32) * 2.0 + conc_overhead)
    # Make KV reads dominant to expose even a single fictitious private key.
    slow = choose_attention_strategy(*args, q_rows=4, kv_bw_gbs=1)
    assert dict(slow.candidate_costs_us)["cascade_conc_q32_p4_s1"] == pytest.approx(
        8 * 4096 * 2 * 128 / 1000 + conc_overhead)


def test_sibling_epoch_shares_cores_and_bandwidth_and_charges_each_plane_twice():
    # 40 prefix groups and 80 private groups. Aggregate work exceeds
    # either isolated grid time. A slower memory link exposes the DRAM bound.
    args = (64, 64, 64, 10, 8, 80)
    name = "cascade_conc_q32_p1_s1"
    plane = 50 * 24 * 130 * 4 / (1000 * 4000)
    overhead = 3 * 2.0 + 2.1 + 1.8 + 2 * (2 * plane + 1.6)
    plan = choose_attention_strategy(*args, q_rows=50)
    assert dict(plan.candidate_costs_us)[name] == pytest.approx(
        3.6 * (2 * 80 / 40) * (2.0 / (150 / 80)) + overhead)
    slow = choose_attention_strategy(*args, q_rows=50, kv_bw_gbs=100, bw_conc_cap=0.5)
    dram = (80 + 40 / 0.5) * 64 * 2 * 128 / (1000 * 100)
    assert dict(slow.candidate_costs_us)[name] == pytest.approx(dram + overhead)

    args = (4096, 256, 256, 10, 8, 80)
    base = dict(choose_attention_strategy(*args, q_rows=50).candidate_costs_us)
    half_bw = dict(choose_attention_strategy(*args, q_rows=50, partial_bw_gbs=2000).candidate_costs_us)
    for p in (1, 2, 4):
        for s in (1, 2, 4):
            name = f"cascade_conc_q32_p{p}_s{s}"
            assert half_bw[name] - base[name] == pytest.approx(2 * plane * (p + s))


def test_transitions_follow_costs_and_tile_bounds():
    for prefix in (0, 4096):
        for tiles in (16, 32):
            splits = [choose_attention_strategy(prefix, s, s, tiles, 8, 80, q_rows=tiles * 4).sk_priv
                      for s in range(64, 1153)]
            assert splits == sorted(splits) and splits[0] in (0, 1) and splits[-1] == 4
    cascade = [choose_attention_strategy(p, 256, 256, 32, 8, 80, q_rows=128).mode == "cascade_conc"
               for p in range(0, 4097, 16)]
    assert cascade == sorted(cascade) and not cascade[0] and cascade[-1]
    assert all(choose_attention_strategy(4096, 256, 256, t, 8, 80, q_rows=4*t).mode in ("cascade_conc", "cascade_fused")
               for t in range(1, 49))
    for span in (0, 1, 63, 64, 65, 128, 129):
        plan = choose_attention_strategy(span, 0, span, 32, 8, 80)
        for name, _ in plan.candidate_costs_us:
            if name.startswith("cascade_conc_"):
                p, s = (int(part[1:]) for part in name.split("_")[-2:])
                assert (p == 0) == (span == 0)
                assert p <= ceil(span / 64) and s <= max(1, ceil(span / 64))
            elif name.startswith("cascade_fused_"):
                p = int(name.split("_")[-1][1:])
                assert span > 0 and 1 <= p <= min(8, ceil(span / 64))


def test_cost_sensitivity_and_invalid_strategies():
    args = (4096, 256, 1024, 32, 8, 80)
    plan = choose_attention_strategy(*args, q_rows=128)
    assert plan.mode == "cascade_conc"
    assert choose_attention_strategy(*args, q_rows=128, barrier_us=1e5).mode == "single_pass"
    assert choose_attention_strategy(*args, q_rows=128, partial_bw_gbs=0.1).mode == "single_pass"
    assert choose_attention_strategy(*args, q_rows=128, bw_conc_cap=0.25).estimated_us > plan.estimated_us
    with pytest.raises(FrozenInstanceError):
        plan.sk_priv = 8
    with pytest.raises(ValueError):
        cascade_split_launch_specs(SimpleNamespace(n_heads=24, kv_heads=8), 128, 32, replace(plan, skip_p1=True), max_rows=128)
    with pytest.raises(ValueError):
        choose_attention_strategy(4096, 257, 256, 32, 8, 80)
    with pytest.raises(ValueError):
        choose_attention_strategy(*args, priv_sk_candidates=(8,))
