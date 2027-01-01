"""Wave 63B offline contracts, exact oracles and paired warm-solve benchmark."""
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from math import ceil
import pickle
from random import Random
from statistics import median
import sys
from time import perf_counter_ns

import pytest

from selkie.quality_budget import sqrt_upper_fraction
from selkie.quality_uplift_budget import (
    BPB_PER_NAT, KL_QUADRATIC_COEFF, MBPB_PER_NAT, MINIMAX_SLICES,
    InfeasibleBudgetError, MicroPanelSlice, PostTier0Profile, SearchLimitError, Supernode,
    SupernodeTable, SupernodeVariant, Tier0TransformState,
    build_coherent_supernode_variants, check_primal_duality,
    compute_minimax_distortion, kl_from_error_mbpb, profile_post_tier0_minimax,
    solve_min_cost, solve_min_distortion, verify_allocation_plan,
)

STATE = Tier0TransformState(sha256(b"offline").digest(), True, "fp32", True,
                            "kv_int4", "paired_dyadic_smooth", True)
PANEL = tuple(MicroPanelSlice(name, (i, 7)) for i, name in enumerate(MINIMAX_SLICES))


def variant(name, cost, kl, ms=0, **stats):
    values = kl if isinstance(kl, tuple) else (kl,) * 4
    return SupernodeVariant(name, name, cost, F(ms), tuple(map(F, values)), **stats)


def matrix(name, *variants, **kw):
    return Supernode(name, "matrix", "down_proj", 0, variants, **kw)


def table(*nodes, **kw):
    return SupernodeTable("offline", STATE, nodes, **kw)


def checked(t, plan):
    assert verify_allocation_plan(t, plan)
    assert plan.proven_optimal and plan.duality_gap == F(0)
    assert plan.L_user == t.L_user == 0
    return plan


def test_constants_and_layer():
    assert BPB_PER_NAT == F(37270415, 100000000)
    assert MBPB_PER_NAT == F(37270415, 100000)
    assert KL_QUADRATIC_COEFF == F(37270415, 200000) == F("186.352075")
    assert kl_from_error_mbpb(F(2, 3)) == KL_QUADRATIC_COEFF * F(4, 9)
    assert "torch" not in sys.modules and "mlx" not in sys.modules


@pytest.mark.parametrize("bad", [
    dict(transform_digest=bytes(32)), dict(transform_digest=b"x"),
    dict(smoothquant_clipped=False), dict(gamma_dtype="bf16"),
    dict(lsq_sym_scale_applied=False), dict(kv_scales_paired_dyadic=False),
    dict(kv_cache_mode="kv_int2"), dict(kv_transform="other"),
    dict(kv_scales_log2=(-5,)), dict(kv_scales_log2=(5,)), dict(kv_scales_log2=(1.5,)),
    dict(kv_scales_log2=(True,)), dict(max_abs_kv_scale_log2=5),
    dict(kv_transform="kv_fwht_b64", fwht_block_size=32), dict(L_user=1), dict(L_user=False),
])
def test_transform(bad):
    with pytest.raises(ValueError):
        replace(STATE, **bad)


def test_public_panel():
    state = replace(STATE, kv_scales_log2=(-4, 0, 4))
    fwht = replace(state, kv_transform="kv_fwht_b64", kv_scales_paired_dyadic=False)
    v = SupernodeVariant.from_errors("Q4", "Q4_G64", 0, F(), (F(1, 2), 0, 1, 0))
    assert v.slice_kl_mbpb == (KL_QUADRATIC_COEFF / 4, 0, KL_QUADRATIC_COEFF, 0)
    assert v.d_mean_mbpb == 5 * KL_QUADRATIC_COEFF / 16
    assert v.d_max4slice_mbpb == KL_QUADRATIC_COEFF
    nodes = (matrix("site", v),)
    profile = profile_post_tier0_minimax(state, PANEL, nodes)
    assert profile.L_user == 0
    assert replace(profile, panel=(replace(PANEL[0], token_ids=(9,)), *PANEL[1:])
                   ).profile_digest != profile.profile_digest
    assert replace(profile.table, tier0_state=fwht).table_digest != profile.table.table_digest
    for panel in (PANEL[:-1], PANEL[::-1], list(PANEL), (*PANEL[:3], {"user_prompt": "x"})):
        with pytest.raises(ValueError):
            profile_post_tier0_minimax(state, panel, nodes)
    with pytest.raises(ValueError):
        replace(PANEL[0], contains_user_prompt=True)
    with pytest.raises(ValueError):
        replace(PANEL[0], L_user=1)
    with pytest.raises(TypeError):
        MicroPanelSlice("prose", (1,), user_prompt="leak")
    with pytest.raises(ValueError):
        profile_post_tier0_minimax(state, PANEL, nodes, L_user=1)
    with pytest.raises(ValueError):
        replace(profile.table, L_user=1)
    with pytest.raises(FrozenInstanceError):
        profile.table.eta = F(1)
    assert hash(pickle.loads(pickle.dumps(profile))) == hash(profile)


@pytest.mark.parametrize("metadata", [
    dict(supernode_id="18.o"), dict(name="18.o"), dict(site_role="o_proj"), dict(is_o_proj=True),
    dict(supernode_id="l0.o_proj", site_role="attention"),
    dict(supernode_id="attn.o_proj", site_role="attention"),
    dict(supernode_id="layers.0.self_attn.o_proj", site_role="attention"),
    dict(name="l0.o_proj.weight", site_role="attention"),
    dict(supernode_id="18.o.weight", site_role="attention"),
])
def test_bf16_projection(metadata):
    valid = tuple(variant(f"Q{4 + 2*i}_G64", i, 3-i) for i in range(3))
    node = replace(matrix("projection", *valid, variant("BF16", 4, 0)), **metadata)
    with pytest.raises(ValueError, match="BF16"):
        table(node)
    p = profile_post_tier0_minimax(STATE, PANEL, (node,))
    assert p.table.supernodes[0].variants == valid
    assert p.table.excluded_variants == ((node.supernode_id, "BF16", "non-Pareto BF16 o_proj"),)
    assert replace(p.table, excluded_variants=()).table_digest != p.table.table_digest


def kv(name, heads, pins):
    return Supernode(name, "kv_group", "kv_head_group", 18, (
        variant("KV_INT4", 0, 20), variant("KV_INT8", 1, 0, kv_pin_heads=pins)), heads)


def test_kv_cap_and_admission():
    for mode in ("kv_int4", "kv_int8"):
        state = replace(STATE, kv_cache_mode=mode)
        bad = replace(kv("kv", 100, 1), variants=(variant("BF16", 1, 0),))
        with pytest.raises(ValueError, match="BF16"):
            profile_post_tier0_minimax(state, PANEL, (bad,))
    int8 = replace(bad, variants=(variant("KV_INT8", 0, 0),))
    assert SupernodeTable("kv", state, (int8,)).max_kv_pin_heads == 0
    with pytest.raises(ValueError):
        SupernodeTable("kv", state, (int8,), max_kv_pin_heads=1)
    for heads, pins in ((640, 20), (640, 0), (33, 1)):
        with pytest.raises(ValueError):
            table(kv("kv", heads, pins))
    with pytest.raises(ValueError):
        table(kv("kv", 1, 2), total_kv_heads=100)
    t = table(kv("a", 320, 19), kv("b", 320, 1))
    assert t.total_kv_heads == 640 and t.max_kv_pin_heads == 19
    assert checked(t, solve_min_distortion(t, 2)).d_minimax_mbpb == 20
    with pytest.raises(ValueError):
        replace(t, max_kv_pin_heads=20)
    with pytest.raises(InfeasibleBudgetError):
        solve_min_cost(t, 19)


def test_coherent_minimax():
    a = F(13, 101)
    vs = build_coherent_supernode_variants(9, a, ms_per_step=F(1, 100))
    t = table(matrix("group", *vs))
    for k, v in enumerate(vs):
        assert v.q_pos_mbpb == (a * (9 - k) * (8 - k),) * 4
        p = checked(t, solve_min_distortion(t, k))
        assert p.d_minimax_mbpb == a * 81 - a * (18 * k - k*k)
    assert compute_minimax_distortion(tuple(map(F, (7, 9, 2, 11))), F(1, 4)) == 8
    for eta in (F(-1), F(2), 0.5):
        with pytest.raises(ValueError):
            replace(t, eta=eta)


def test_prose_misses_needle_and_math():
    head = replace(kv("18.head.14", 100, 1), variants=(
        variant("KV_INT4", 0, (1, 0, 0, 35)), variant("KV_INT8", 1, 0, kv_pin_heads=1)))
    math = matrix("ood_math", variant("Q4_G64", 0, (1, 30, 0, 0)), variant("Q8_G64", 1, 0))
    prose = matrix("prose", variant("Q4_G64", 0, (10, 0, 1, 0)), variant("Q8_G64", 2, 0))
    t = profile_post_tier0_minimax(STATE, PANEL, (head, math, prose)).table
    plain = replace(t, eta=F())
    assert checked(plain, solve_min_distortion(plain, 2)).chosen_variant_indices == (0, 0, 1)
    assert checked(t, solve_min_distortion(t, 2)).chosen_variant_indices == (1, 1, 0)
    assert checked(t, solve_min_distortion(t, 0)).d_minimax_mbpb == F(47, 2)


def transformer():
    """80 layers, 4/8/12 MiB matrix increments and 1 MiB per pinned head."""
    rng = Random(63080)
    mib = 1 << 20
    nodes = []
    for layer in range(80):
        for role, blocks in (("q_proj", 4), ("down_proj", 12), ("up_proj", 8)):
            strength = rng.randrange(100, 900) * blocks
            base = [strength * rng.randrange(78, high) for high in (111, 124, 121, 128)]
            variants = []
            for j, frac in enumerate((100, 25, 7)):
                kl = tuple(F(v * (frac + rng.randrange(-3, 4)), 10**10) for v in base)
                variants.append(variant(f"Q{4 + 2*j}_G64", j * blocks * mib, kl,
                                        F(j * blocks * rng.randrange(8, 14), 10**4)))
            nodes.append(Supernode(f"{layer}.{role}", "matrix", role, layer, tuple(variants)))
        if layer % 4:
            base = tuple(F(rng.randrange(4, high), 10**5) for high in (90, 120, 115, 150))
            nodes.append(Supernode(f"{layer}.kv", "kv_group", "kv_head_group", layer, (
                variant("KV_INT4", 0, base),
                variant("KV_INT8", mib, tuple(x/6 for x in base), F(1, 5000), kv_pin_heads=1),
            ), 10 if layer % 4 == 1 else 11))
    return table(*nodes)


def oracle(t, ms_cap=None, wall=None):
    """Independent exhaustive product, deliberately without dominance or hulls."""
    points = []
    for vs in product(*(n.variants for n in t.supernodes)):
        if sum(v.kv_pin_heads for v in vs) > t.max_kv_pin_heads:
            continue
        ms = sum(v.delta_ms for v in vs)
        if ms_cap is not None and ms > ms_cap:
            continue
        if wall is not None:
            margin = sum(v.l_inf_struct for v in vs) + sqrt_upper_fraction(
                sum(v.l_inf_non_struct_sq for v in vs))
            if margin > wall:
                continue
        sums = [sum(v.slice_kl_mbpb[i] + v.q_pos_mbpb[i] for v in vs) for i in range(4)]
        d = (1 - t.eta) * sums[0] + t.eta * max(sums[1:])
        points.append((sum(v.delta_bytes for v in vs), d, ms))
    return points


def random_instance(seed):
    rng = Random(seed)
    nodes = []
    for i in range(3 + seed % 3):
        is_kv = i < 2
        names = ("KV_INT4", "KV_INT8") if is_kv else ("Q4_G64", "Q6_G64", "Q8_G64")
        vs = []
        for j, name in enumerate(names):
            vs.append(variant(
                name, rng.randrange(8) if j else 0,
                tuple(F(rng.randrange(1, 30 - 6*j), rng.choice((3, 5, 7))) for _ in PANEL),
                F(rng.randrange(10), 11), kv_pin_heads=j if is_kv else 0,
                q_pos_mbpb=tuple(F(rng.randrange(4), 13) for _ in PANEL),
                l_inf_struct=F(rng.randrange(5), 20),
                l_inf_non_struct_sq=F(rng.randrange(4), 50)))
        nodes.append(Supernode(f"layer.{i}", "kv_group" if is_kv else "matrix",
                               "kv_head_group" if is_kv else "q_proj", i,
                               tuple(vs), 30 if is_kv else 0))
    return (table(*nodes, eta=F(seed % 5, 4)), rng.randrange(1, 18),
            F(len(nodes)*4, 11) if seed % 2 else None,
            F(4, 5) if seed % 3 else None)


def test_seeded_duality_and_oracle():
    feasible = 0
    for seed in range(180):
        t, c, ms, wall = random_instance(seed)
        points = oracle(t, ms, wall)
        expected = min((d for b, d, _ in points if b <= c), default=None)
        for d in ((expected, expected - F(1, 10**30)) if expected is not None else (F(25),)):
            ok, p, q = check_primal_duality(t, c, d, max_extra_ms=ms, max_linf_margin=wall)
            assert ok, seed
            assert (checked(t, p).d_minimax_mbpb if p else None) == expected, seed
            cost = min((b for b, value, _ in points if value <= d), default=None)
            assert (checked(t, q).total_delta_bytes if q else None) == cost, seed
            latency = min((time for _, value, time in points if value <= d), default=None)
            if latency is None:
                with pytest.raises(InfeasibleBudgetError):
                    solve_min_cost(t, d, cost_metric="ms", max_extra_ms=ms, max_linf_margin=wall)
            else:
                actual = solve_min_cost(t, d, cost_metric="ms", max_extra_ms=ms,
                                        max_linf_margin=wall)
                assert checked(t, actual).total_delta_ms == latency, seed
            if q is not None and d == expected:
                feasible += 1
                for limit in (cost, cost - 1):
                    if limit >= 0:
                        ok, a, b = check_primal_duality(t, limit, d, max_extra_ms=ms,
                                                       max_linf_margin=wall)
                        assert ok and checked(t, b).total_delta_bytes == cost
                        assert (a is not None and checked(t, a).d_minimax_mbpb <= d) == (limit == cost)
    assert feasible >= 90
    print(f"180 seeded duality instances passed ({feasible} feasible at sampled caps)")


def test_nonconvex_unsupported_interior():
    for i in range(40):
        # Middle point lies strictly above the chord at x = width.
        width, high = i + 2, 100 + 3*i
        t = table(matrix("jump", variant("base", 0, high), variant("mid", width, high-1),
                         variant("end", 2*width, 0)), eta=F(i % 5, 4))
        points = oracle(t)
        for b, d in ((width, F(high-1)), (width-1, F(high-1)), (width, high-1-F(1, 10**25))):
            ok, p, q = check_primal_duality(t, b, d)
            assert ok
            assert checked(t, p).d_minimax_mbpb == min(y for x, y, _ in points if x <= b)
            assert checked(t, q).total_delta_bytes == min(x for x, y, _ in points if y <= d)
        p = checked(t, solve_min_distortion(t, width, compute_diagnostics=True))
        q = checked(t, solve_min_cost(t, high-1, compute_diagnostics=True))
        assert p.pure_lagrangian_gap == 1 and q.pure_lagrangian_gap == width
        assert p.chosen_variant_ids == q.chosen_variant_ids == ("mid",)
    print("40 unsupported Pareto interiors passed in both directions")


def test_infeasible_and_limit():
    t = table(matrix("jump", variant("base", 1, 100), variant("mid", 50, 99),
                     variant("end", 100, 1)))
    assert check_primal_duality(t, 0, 0) == (True, None, None)
    p = solve_min_distortion(t, 50, max_nodes=0)
    assert verify_allocation_plan(t, p) and not p.proven_optimal
    assert p.lower_bound <= 99 <= p.upper_bound and p.duality_gap == p.upper_bound - p.lower_bound
    t = table(*(matrix(str(i), variant("base", 0, 1, 2), variant("fast", 1, 2, 0))
                for i in range(4)))
    with pytest.raises(SearchLimitError):
        solve_min_cost(t, 8, max_extra_ms=0, max_nodes=0)
    assert checked(t, solve_min_cost(t, 8, max_extra_ms=0)).total_delta_bytes == 4
    with pytest.raises(InfeasibleBudgetError):
        solve_min_distortion(t, 3, max_extra_ms=0)


def test_exact_boundaries_and_large_denominators():
    tiny = F(1, 2**100 + 11)
    margin = sqrt_upper_fraction(F(2, 3)) + tiny
    t = table(matrix("large", variant("base", 0, 1 + tiny),
                     variant("delta", 2**72, 1, tiny, l_inf_struct=tiny,
                             l_inf_non_struct_sq=F(2, 3))))
    best = checked(t, solve_min_distortion(t, 2**72, tiny, max_linf_margin=margin))
    assert best.d_minimax_mbpb == 1 and best.l_inf_margin == margin
    for ms, wall in ((tiny/2, margin), (tiny, margin - tiny)):
        with pytest.raises(InfeasibleBudgetError):
            solve_min_cost(t, 1, max_extra_ms=ms, max_linf_margin=wall)
    t = table(matrix("binary", variant("v", 0, 1, F(1, 10))))
    assert checked(t, solve_min_distortion(t, 0, 0.1)).total_delta_ms == F(1, 10)


def test_rational_square_wall_preserves_discrete_choices():
    # The outward-rounded irrational root exceeds the nearby exact square root.
    below = F(1, 9) - F(1, 10**40)
    assert sqrt_upper_fraction(below) > F(1, 3)
    t = table(matrix("wall", variant("lower", 0, 0, l_inf_non_struct_sq=below),
                     variant("square", 1, 1, l_inf_non_struct_sq=F(1, 9))))
    ok, p, q = check_primal_duality(t, 1, 1, max_linf_margin=F(1, 3))
    assert ok and checked(t, p).chosen_variant_ids == checked(t, q).chosen_variant_ids == ("square",)


def test_binding_pins_and_matrix_increments():
    groups = tuple(replace(kv(f"kv.{i}", 20, 1), variants=(
        variant("KV_INT4", 0, 25 + i), variant("KV_INT8", 1, 0, kv_pin_heads=1)))
        for i in range(5))
    t = table(*groups, matrix("m", variant("base", 0, 60), variant("middle", 4, 33),
                              variant("end", 8, 0)))
    assert t.max_kv_pin_heads == 3
    points = oracle(t)
    for cap in range(12):
        d = min(y for x, y, _ in points if x <= cap)
        ok, p, q = check_primal_duality(t, cap, d)
        assert ok and checked(t, p).d_minimax_mbpb == d
        assert checked(t, q).total_delta_bytes == min(x for x, y, _ in points if y <= d)


def test_determinism_and_replay():
    t = table(matrix("tie", variant("b", 0, 1), variant("a", 0, 1), variant("c", 1, 0)))
    for solve, cap in ((solve_min_distortion, 0), (solve_min_cost, 1)):
        p = checked(t, solve(t, cap))
        assert p.chosen_variant_ids == ("a",)
        for _ in range(4):
            q = checked(t, solve(t, cap))
            assert p == q and p.plan_digest == q.plan_digest
        for name, bad in (("total_delta_bytes", 1), ("d_minimax_mbpb", F(2)),
                          ("chosen_variant_indices", (-1,)), ("chosen_variant_ids", ("b",)),
                          ("duality_gap", F(1)), ("lower_bound", F(7)),
                          ("max_kv_pin_heads", 1), ("l_inf_margin", F(1))):
            assert not verify_allocation_plan(t, replace(p, **{name: bad}))
        for name, bad in (("L_user", 1), ("plan_digest", bytes(32)), ("table_digest", bytes(32))):
            forged = replace(p)
            object.__setattr__(forged, name, bad)
            assert not verify_allocation_plan(t, forged)
        altered = pickle.loads(pickle.dumps(t))
        object.__setattr__(altered.supernodes[0].variants[-1], "delta_bytes", 7)
        assert not verify_allocation_plan(altered, p)


def test_review_regressions():
    # P1: stale/substituted _compiled cache must be rejected.
    t1 = table(matrix("m", variant("a", 0, 10), variant("b", 1, 0)))
    t2 = table(matrix("m", variant("a", 0, 10), variant("b", 2, 0)))
    object.__setattr__(t1, "_compiled", t2._compiled)
    with pytest.raises(ValueError, match="compiled"):
        solve_min_distortion(t1, 1)

    # P1: mutated L_user must be rejected at solver and profile entry points.
    t_leak = table(matrix("m", variant("a", 0, 10), variant("b", 1, 0)))
    object.__setattr__(t_leak, "L_user", 1)
    with pytest.raises(ValueError, match="L_user"):
        solve_min_distortion(t_leak, 1)
    with pytest.raises(ValueError, match="L_user"):
        solve_min_cost(t_leak, 5)
    with pytest.raises(ValueError, match="L_user"):
        check_primal_duality(t_leak, 1, 5)
    with pytest.raises(ValueError, match="L_user"):
        PostTier0Profile(t_leak, PANEL)

    # P2: 300 nodes with huge aggregate denominator (>4300 decimal digits).
    big_nodes = tuple(
        matrix(f"m{i}", variant("v", 0, F(1, 10**18 + i))) for i in range(300)
    )
    t_big = table(*big_nodes)
    p_big = checked(t_big, solve_min_distortion(t_big, 0))
    assert p_big.total_delta_bytes == 0

    # P2: telemetry validation + expected_plan_digest pinning.
    t_ok = table(matrix("m", variant("a", 0, 10), variant("b", 1, 0)))
    p_ok = checked(t_ok, solve_min_distortion(t_ok, 0))
    assert verify_allocation_plan(t_ok, p_ok, expected_plan_digest=p_ok.plan_digest)
    assert not verify_allocation_plan(t_ok, p_ok, expected_plan_digest=bytes(32))
    assert not verify_allocation_plan(t_ok, replace(p_ok, solve_ms=float("nan")))
    assert not verify_allocation_plan(t_ok, replace(p_ok, solve_ms=-1.0))
    assert not verify_allocation_plan(t_ok, replace(p_ok, solve_ms=float("inf")))

    # P2: end-to-end kv_int8 solve, zero-resource cases, and max_nodes=1 truncation.
    state_int8 = replace(STATE, kv_cache_mode="kv_int8")
    kv_int8_node = Supernode("0.kv", "kv_group", "kv_head_group", 0, (variant("KV_INT8", 0, 0),), 8)
    t_int8 = SupernodeTable("int8", state_int8, (kv_int8_node, matrix("m", variant("Q4", 0, 0))))
    assert t_int8.max_kv_pin_heads == 0
    assert checked(t_int8, solve_min_distortion(t_int8, 0, max_linf_margin=0)).d_minimax_mbpb == 0
    assert checked(t_int8, solve_min_cost(t_int8, 0, max_linf_margin=0)).total_delta_bytes == 0

    # Positive max_nodes truncation on multi-node non-convex instance.
    t_mc = table(*(matrix(f"n{i}", variant("base", 0, 100), variant("mid", 5, 60),
                          variant("end", 10, 0)) for i in range(6)))
    p_lim = solve_min_distortion(t_mc, 27, max_nodes=1)
    assert verify_allocation_plan(t_mc, p_lim)
    assert p_lim.lower_bound <= p_lim.upper_bound
    ok_mc, p_mc, q_mc = check_primal_duality(t_mc, 27, 360)
    assert ok_mc and checked(t_mc, p_mc).d_minimax_mbpb == 360
    assert checked(t_mc, q_mc).total_delta_bytes == 25


def test_transformer_warm_solve():
    t = transformer()
    assert len(t.supernodes) == 300 and t.total_kv_heads == 640 and t.max_kv_pin_heads == 19
    # 3840 MiB at Q4, vary budget about +5% over 32 distinct integer MiB.
    forward, reverse = [], []
    for i in range(-3, 32):
        c = (176 + i) << 20
        start = perf_counter_ns()
        p = solve_min_distortion(t, c)
        middle = perf_counter_ns()
        q = solve_min_cost(t, p.d_minimax_mbpb)
        end = perf_counter_ns()
        if i >= 0:
            forward.append((middle - start) / 1e6)
            reverse.append((end - middle) / 1e6)
        assert checked(t, p).d_minimax_mbpb == checked(t, q).d_minimax_mbpb
        assert q.total_delta_bytes <= c
    for label, samples in (("min_distortion", forward), ("min_cost", reverse)):
        p95 = sorted(samples)[ceil(len(samples) * .95) - 1]
        print(f"{label} 300 nodes n={len(samples)} p50={median(samples):.6f} "
              f"p95={p95:.6f} max={max(samples):.6f} ms")
        assert p95 < 5.0
