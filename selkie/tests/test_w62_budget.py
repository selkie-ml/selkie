"""Wave 62A exact arithmetic, integer allocation, and hot-path regressions."""
from dataclasses import replace
from enum import IntFlag
from fractions import Fraction as F
from itertools import product
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

import pytest

from selkie.budget_allocator import (
    AllocatorConfig, EpisodeSlackState, ExpertSlot, HullCache, HullCacheEntry, HullCacheKey,
    build_hull_cache, solve_budget_allocation, tail_run_fill,
)
from selkie.quality_budget import (
    ABI_VERSION, BPB_PER_NAT, CANONICAL_SAFETY_NAMES, DEFAULT_KV_GROUP_COUNT,
    KL_QUADRATIC_COEFF, MANDATORY_SLICES, MBPB_PER_NAT, REQUIRED_SAFETY_MASK,
    W53_ABI_PIN, W60_ABI_PIN, KVSupernodeQ, PairwiseQ, QualityBudget, RelaxationOption,
    SensitivityProfile, SiteStats, SliceMetrics, assert_safety_mask_pair_compatible,
    bridge_safety_mask, clamp_interaction_q, compute_proof_replay_digest,
    default_e_max_linf, evaluate_factored_budget, kappa_upper, kl_upper_mbpb,
    kl_upper_mbpb_exact, sqrt_lower_fraction, sqrt_upper_fraction, strict_outward_margin_pass,
    verify_allocation_certificate,
)


ZERO = F(0)
DIGESTS = tuple(bytes([i]) * 32 for i in range(1, 6))
OFFLINE = AllocatorConfig(deadline_ms=500)


def option(site, variant=1, cost=1, *, variance=ZERO, bias=ZERO, margin=ZERO,
           sd=ZERO, structural=True, kind="B", **kwargs):
    metrics = SliceMetrics(variance, bias, margin, sd)
    stat = SiteStats(site, variant, kind, False, False, False, structural,
                     tuple((name, metrics) for name in sorted(MANDATORY_SLICES)), **kwargs)
    return RelaxationOption(stat, F(cost), is_exact=variant == 0)


def problem(*relaxed):
    menus = {}
    for o in relaxed:
        site = o.stat.site
        if site not in menus:
            menus[site] = [option(site, 0, cost=10)]
        menus[site].append(o)
    stats = sorted((o.stat for menu in menus.values() for o in menu), key=lambda s: (s.site, s.variant))
    return SensitivityProfile(*DIGESTS, tuple(stats)), menus


def test_probe_counts_and_validation():
    assert kappa_upper(0) == 1
    assert kappa_upper(56) == F(2364591, 10**6)
    assert kappa_upper(64, 4096, .05) == F(2213479, 10**6) < 2.22
    assert kappa_upper(128) == F(1849034, 10**6)
    option(0, probe_count=56, probe_j=128, probe_alpha=F(1, 10),
           inflation_kappa=kappa_upper(56, 128, F(1, 10)))
    for m in (0, 56, 64, 128):
        s = option(0, probe_count=m, inflation_kappa=kappa_upper(m)).stat
        with pytest.raises(ValueError):
            replace(s, inflation_kappa=s.inflation_kappa - F(1, 10**9))
    with pytest.raises(ValueError):
        option(0, inflation_kappa=F(2))
    for m, j, a in ((1, 4096, .05), (False, 1, .1), (-1, 1, .2), (64, True, .1),
                    (64, 0, .1), (64, 1, 0.), (64, 1, 1.), (64, 1, math.nan),
                    (0, 1, True), (64, 1, math.inf), (1.5, 1, .1)):
        with pytest.raises(ValueError):
            kappa_upper(m, j, a)


def test_outward_bounds():
    assert (ABI_VERSION, W53_ABI_PIN, W60_ABI_PIN) == ("w62.a0.v1", "w53.a0.v1", "w60.a0.v1")
    assert KL_QUADRATIC_COEFF == F(37270415, 200000) == F(7454083, 40000)
    assert float(KL_QUADRATIC_COEFF) == 186.352075
    assert 2 * KL_QUADRATIC_COEFF == MBPB_PER_NAT == 1000 * BPB_PER_NAT
    assert sqrt_upper_fraction(F(25, 49)) == F(5, 7)
    for x in (F(2), F(1, 3), F(1, 10**350 + 1), F(10**100 + 3)):
        assert sqrt_upper_fraction(x) ** 2 > x
    rounded = False
    for e in (F(1), F(1, 3), .01, .7, F(1, 10**200), ZERO):
        exact = kl_upper_mbpb_exact(F(e))
        out = kl_upper_mbpb(e)
        assert F(out) >= exact
        if F(float(exact)) < exact:
            rounded = True
            assert out == math.nextafter(float(exact), math.inf)
    assert rounded
    for x in (-1., F(-1), True, math.nan, math.inf):
        with pytest.raises(ValueError):
            kl_upper_mbpb(x)
    for x in (False, .1, F(-1)):
        with pytest.raises(ValueError):
            kl_upper_mbpb_exact(x)
        with pytest.raises(ValueError):
            sqrt_upper_fraction(x)
    assert strict_outward_margin_pass(math.nextafter(.1, math.inf), .1)
    assert not strict_outward_margin_pass(.1, .1)
    assert not strict_outward_margin_pass(math.inf, .1)
    assert not strict_outward_margin_pass(.1, math.nan)
    assert default_e_max_linf(F(1)) == F(65, 100)
    assert QualityBudget.exact().effective_e_max_linf == 0
    assert QualityBudget.zero_flip_budget(F(4)).effective_e_max_linf == F(13, 10)


def test_strict_contracts_and_profile_digest():
    o = option(1, variance=F(1), kv_group=287)
    p, _ = problem(o)
    assert DEFAULT_KV_GROUP_COUNT == p.kv_group_count == 288
    assert len(p.digest()) == 32 and p.digest() == replace(p).digest()
    assert replace(p, corpus_digest=b"c" * 32).digest() != p.digest()
    assert replace(p, stats=(replace(o.stat, rho_var=F(2)),)).digest() != p.digest()
    for changes in (dict(L_user=False), dict(L_user=1), dict(stats=[]), dict(stats=()),
                    dict(stats=p.stats[::-1]), dict(stats=(o.stat, o.stat)),
                    dict(kv_group_count=287), dict(checkpoint_digest=bytes(32)),
                    dict(profiler_digest=b"x"), dict(slices=("needle",))):
        with pytest.raises(ValueError):
            replace(p, **changes)
    sm = o.stat.slice_metrics
    for changes in (dict(site=True), dict(variant=False), dict(soundness_tier=True),
                    dict(kv_group=288), dict(kv_group=-1), dict(rho_var=F(0)),
                    dict(slice_metrics=sm[:-1]), dict(slice_metrics=sm[::-1]),
                    dict(slice_metrics=sm + sm[-1:]), dict(slice_metrics=list(sm))):
        with pytest.raises(ValueError):
            replace(o.stat, **changes)
    with pytest.raises(ValueError):
        option(0, kind="U", bias=F(1, 10))
    for changes in (dict(is_exact=True), dict(latency_ms=F(-1)), dict(witness=bytes(32)),
                    dict(stat=replace(o.stat, retrieval_lock=True)), dict(safety_mask=255)):
        with pytest.raises(ValueError):
            replace(o, **changes)
    for changes in (dict(mode="exact"), dict(mode="zero_flip"), dict(max_tier=True),
                    dict(kl_mbpb=1.), dict(canary_alpha=F(1)), dict(e_max_linf=F(-1))):
        with pytest.raises(ValueError):
            replace(QualityBudget.bounded_kl(), **changes)


def test_mask_bridge():
    names = dict(NO_OVERFLOW=1, NO_UNMODELED_FTZ=2, SIGNED_ZERO_POLICY=4,
                 NAN_PAYLOAD_POLICY=8, ZERO_MUL_NAN_GUARDED=16,
                 NO_INDETERMINATE_ARITH=32, NO_CLAMP_SATURATION=64,
                 SINGLE_ROUNDING_FIDELITY=128, PADDING_IDENTITY_EXACT=256)
    assert tuple(names.items()) == CANONICAL_SAFETY_NAMES
    a, b = IntFlag("SafetyMask", names), IntFlag("SafetyMask9", names)
    assert_safety_mask_pair_compatible(a, b)
    assert bridge_safety_mask(a(511)) == bridge_safety_mask(b(511)) == REQUIRED_SAFETY_MASK == 511
    bad = IntFlag("Bad", dict(names, SIGNED_ZERO_POLICY=8, NAN_PAYLOAD_POLICY=4))
    with pytest.raises(ValueError):
        assert_safety_mask_pair_compatible(a, bad)
    for mask in (bad(511), a(510), True, 511., 1023):
        with pytest.raises(ValueError):
            bridge_safety_mask(mask)


def test_radial_nullspace_and_tiers():
    o = option(0, variance=F(1), rho_var=F(2))
    assert o.stat.gamma == replace(o.stat, residual_write=True).gamma == 1
    skip = replace(o.stat, skip_free_prenorm=True)
    assert skip.gamma == F(1, 100000)
    with pytest.raises(ValueError):
        replace(skip, residual_write=True)
    b = QualityBudget.bounded_kl()
    assert evaluate_factored_budget([replace(o, stat=skip)], b).max_kl_mbpb == F(2, 100000)
    assert not evaluate_factored_budget([o], b).feasible
    assert not evaluate_factored_budget([option(0, soundness_tier=3)], b).tier_ok
    assert evaluate_factored_budget([option(0, 0, soundness_tier=3)], b).feasible
    assert not evaluate_factored_budget([option(0)], QualityBudget.exact()).feasible


def test_linear_wall_and_worst_slice():
    budget = QualityBudget.bounded_kl()
    picks = [option(i, margin=F(122, 100), kind="KV") for i in (26, 29, 32, 34)]
    result = evaluate_factored_budget(picks, budget)
    assert not result.feasible
    assert all(r.kl_ok and not r.margin_ok and r.l_inf_margin == F(488, 100)
               for r in result.per_slice)
    safe = [option(0, margin=F(15, 100)), option(1, sd=F(3, 10), structural=False),
            option(2, sd=F(4, 10), structural=False)]
    assert evaluate_factored_budget(safe, budget).feasible
    stat = safe[0].stat
    metrics = tuple((n, replace(m, variance=F(2)) if n == "needle" else m)
                    for n, m in stat.slice_metrics)
    safe[0] = replace(safe[0], stat=replace(stat, slice_metrics=metrics))
    result = evaluate_factored_budget(safe, budget)
    assert not result.feasible and [r.kl_ok for r in result.per_slice] == [True, True, False]
    for bad in (safe[::-1], safe + [safe[-1]]):
        with pytest.raises(ValueError):
            evaluate_factored_budget(bad, budget)
    with pytest.raises(ValueError):
        evaluate_factored_budget(safe, budget, extra_remainder_mbpb=F(-1))


def test_coherence_and_conditional_interactions():
    picks = [option(i, variance=F(1, 10), bias=F(1, 5), kv_supernode=4) for i in (0, 1)]
    kv = (KVSupernodeQ(4, "prose", F(3, 10), F(1, 10)),
          KVSupernodeQ(4, "needle", ZERO, F(1), False))
    pairs = (PairwiseQ(0, 1, "prose", F(1, 10)), PairwiseQ(0, 1, "needle", F(-3)))
    assert kv[1].q_plus == -1
    assert pairs[1].q_plus == clamp_interaction_q(-.5) == 0
    assert clamp_interaction_q(-.5, canary_trippable=False) == F(-1, 2)
    for value in (True, math.nan, math.inf):
        with pytest.raises(ValueError):
            clamp_interaction_q(value)
    with pytest.raises(ValueError):
        PairwiseQ(1, 1, "needle", ZERO)
    def run(options):
        return evaluate_factored_budget(options, QualityBudget.bounded_kl(), kv_supernode_q=kv,
                                        pairwise_q=pairs, extra_remainder_mbpb=F(1, 100))
    a, b, c = run(picks).per_slice
    assert a.var_term == F(1, 5) and a.bias_term_sq == F(4, 25)
    assert a.q_plus_term == F(3, 10) and a.factored_kl_mbpb == F(67, 100)
    assert b.factored_kl_mbpb == c.factored_kl_mbpb == F(37, 100)
    for subset in ([], picks[:1], [picks[0], option(1, 0, kv_supernode=4)]):
        assert run(subset).per_slice[0].q_plus_term == 0


@pytest.mark.parametrize("nodes", [0, 2048])
def test_coupled_bounds_against_enumeration(nodes):
    p, menus = problem(
        option(0, variance=F(1, 5), bias=F(1, 5), kv_supernode=7),
        option(0, 2, 4, variance=F(1, 10), kv_supernode=7),
        option(1, cost=2, variance=F(1, 5), bias=F(1, 5), kv_supernode=7),
        option(2, cost=3, variance=F(1, 4), sd=F(1, 3), structural=False),
        option(3, cost=2, variance=F(1, 6), margin=F(2, 5)))
    interactions = dict(
        pairwise_q=(PairwiseQ(0, 2, "prose", F(1, 2)),
                    PairwiseQ(1, 2, "needle", F(-1, 10), False)),
        kv_supernode_q=(KVSupernodeQ(7, "code_math", F(7, 10), F(1, 10)),),
        extra_remainder_mbpb=F(1, 50))
    budget = QualityBudget.bounded_kl(F(4, 5))
    feasible = [picks for picks in product(*menus.values())
                if evaluate_factored_budget(picks, budget, **interactions).feasible]
    optimum = min(sum(o.latency_ms for o in picks) for picks in feasible)
    cert = solve_budget_allocation(p, menus, budget, **interactions,
                                   config=replace(OFFLINE, max_bb_nodes=nodes))
    assert verify_allocation_certificate(cert) and cert.picks in feasible
    assert 0 < cert.lower_bound_ms <= optimum <= cert.upper_bound_ms < 40
    assert cert.sinha_zoltners_bound_ms is None
    assert cert.total_kl_mbpb == cert.eval_result.max_kl_mbpb
    if nodes:
        assert cert.lower_bound_ms == optimum == cert.upper_bound_ms
        assert cert.unresolved_nodes == 0


def test_fractional_hull_downward_rounding_and_pruning():
    p, menus = problem(option(0, cost=2, variance=F(2, 5)),
                       option(1, cost=4, variance=F(2, 5)))
    budget = QualityBudget.bounded_kl(F(3, 5))
    config = replace(OFFLINE, max_bb_nodes=0)
    cert = solve_budget_allocation(p, menus, budget, config=config)
    assert cert.picks == (menus[0][1], menus[1][0])
    assert cert.lower_bound_ms == 9 and cert.upper_bound_ms == 12
    assert cert.duality_gap_ms == 3 <= cert.sinha_zoltners_bound_ms == 6
    assert cert.total_kl_mbpb == F(2, 5)
    pruned = solve_budget_allocation(p, menus, budget, config=replace(config, eta_min=100.))
    assert pruned.lower_bound_ms <= 12 <= pruned.upper_bound_ms
    assert all(o.is_exact for o in pruned.picks)
    assert verify_allocation_certificate(pruned)
    exact = solve_budget_allocation(p, menus, QualityBudget.exact())
    assert exact.duality_gap_ms == 0 and exact.upper_bound_ms == 20
    assert all(o.is_exact for o in exact.picks) and verify_allocation_certificate(exact)


def test_deadline_retains_verified_integer_incumbent():
    p, menus = problem(*(option(i, variance=F(1, 100)) for i in range(300)))
    for deadline in (.0001, 5.):
        cert = solve_budget_allocation(p, menus, QualityBudget.bounded_kl(),
                                       config=AllocatorConfig(deadline_ms=deadline))
        assert cert.eval_result.feasible and verify_allocation_certificate(cert)
        assert cert.duality_gap_ms >= 0 and len(cert.picks) == 300
        assert all(o in menus[i] for i, o in enumerate(cert.picks))
        if deadline < 1:
            assert cert.used_fallback_exact and all(o.is_exact for o in cert.picks)
            assert cert.total_kl_mbpb == 0


def test_deadline_during_setup_skips_pricing_and_reuses_exact_replay(monkeypatch):
    import selkie.budget_allocator as allocator

    p, menus = problem(*(option(i, variance=F(1, 5), kv_supernode=i // 2) for i in range(100)))
    kv = tuple(KVSupernodeQ(i, "needle", F(1), ZERO) for i in range(50))
    ticks = iter(range(0, 6_000_000, 100_000))
    evaluations = []

    def replay(picks, *args, **kwargs):
        evaluations.append(picks)
        return evaluate_factored_budget(picks, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(allocator.time, "perf_counter_ns", lambda: next(ticks, 6_000_000))
        patch.setattr(allocator, "evaluate_factored_budget", replay)
        patch.setattr(allocator._Search, "columns", lambda self: pytest.fail("late pricing"))
        cert = solve_budget_allocation(p, menus, QualityBudget.bounded_kl(), kv_supernode_q=kv)
    assert cert.used_fallback_exact and evaluations == [cert.picks]
    assert verify_allocation_certificate(cert, profile=p)


def test_remainder_rejects_relaxation_and_preserves_bypass_inputs():
    p, menus = problem(option(0, variance=F(1, 5)))
    cert = solve_budget_allocation(p, menus, QualityBudget.bounded_kl(),
                                   extra_remainder_mbpb=F(2), config=OFFLINE)
    assert cert.used_fallback_exact and all(o.is_exact for o in cert.picks)
    assert cert.eval_result.feasible and cert.total_kl_mbpb == 0
    assert cert.extra_remainder_mbpb == cert.eval_result.extra_remainder_mbpb == 2
    assert verify_allocation_certificate(cert)
    with pytest.raises(ValueError):
        replace(cert, used_fallback_exact=False)


def test_solver_checks_profile_binding_and_extra_slices():
    p, menus = problem(option(0, variance=F(1, 5)))
    with pytest.raises(ValueError):
        solve_budget_allocation(p, [option(0, variance=F(1, 10))], QualityBudget.bounded_kl())
    with pytest.raises(ValueError):
        solve_budget_allocation(p, [menus[0][1]], QualityBudget.exact())
    opts = []
    for o in menus[0]:
        m = SliceMetrics(ZERO if o.is_exact else F(2), ZERO, ZERO, ZERO)
        sm = o.stat.slice_metrics + (("rare", m),)
        opts.append(replace(o, stat=replace(o.stat, slice_metrics=sm)))
    profile = replace(p, stats=tuple(o.stat for o in opts), slices=MANDATORY_SLICES + ("rare",))
    cert = solve_budget_allocation(profile, opts, QualityBudget.bounded_kl(), config=OFFLINE)
    assert cert.picks == (opts[0],) and verify_allocation_certificate(cert)
    assert cert.eval_result.per_slice[-1].slice_name == "rare"


def test_certificate_replay_and_tampering():
    p, menus = problem(option(1, variance=F(1, 10)))
    c = solve_budget_allocation(p, menus, QualityBudget.bounded_kl(), config=OFFLINE)
    assert c.proof_replay_digest == compute_proof_replay_digest(
        p.digest(), c.budget, c.picks, c.total_kl_mbpb, c.lower_bound_ms,
        c.upper_bound_ms, c.duality_gap_ms)
    assert verify_allocation_certificate(c, eps_replay_fn=lambda cert: cert is c)
    for verdict in (False, None):
        assert not verify_allocation_certificate(c, eps_replay_fn=lambda cert: verdict)
    for changes in (dict(L_user=False), dict(proof_replay_digest=b"x" * 32),
                    dict(profile_digest=b"p" * 32), dict(duality_gap_ms=F(2)),
                    dict(total_kl_mbpb=F(1, 5)), dict(picks=list(c.picks))):
        with pytest.raises(ValueError):
            replace(c, **changes)
    forged = replace(c)
    object.__setattr__(forged, "eval_result", replace(c.eval_result, extra_remainder_mbpb=F(1)))
    assert not verify_allocation_certificate(forged)
    object.__setattr__(forged, "proof_replay_digest", bytes(32))
    assert not verify_allocation_certificate(forged)


def median_us(call):
    for _ in range(20):
        call()
    times = []
    for _ in range(1000):
        start = time.perf_counter_ns()
        call()
        times.append(time.perf_counter_ns() - start)
    return statistics.median(times) / 1000


def test_offline_hulls_and_warm_lookup():
    p, menus = problem(option(0, variance=F(1, 4)), option(1, variance=F(1, 2)))
    key = HullCacheKey("A", p.digest(), 2, 256)
    cache = build_hull_cache(p, menus, sku_id="A", b_bucket=2, l_bucket=256, config=OFFLINE)
    hits = [cache.lookup(key, F(2 * i, 15)) for i in range(16)]
    assert all(hit.exact_hit and verify_allocation_certificate(hit.entry.certificate) for hit in hits)
    target = F(1)
    hit = cache.lookup(key, target)
    assert not hit.exact_hit and hit.entry.budget_kl_mbpb == F(14, 15)
    assert median_us(lambda: cache.lookup(key, target)) < 50
    for change in (dict(sku_id="B"), dict(model_digest=b"m" * 32), dict(b_bucket=1),
                   dict(l_bucket=128)):
        assert cache.lookup(replace(key, **change), target) is None
    with pytest.raises(ValueError):
        cache.put(key, [hit.entry, hit.entry])
    with pytest.raises(ValueError):
        cache.put(key, [hits[1].entry, hits[0].entry])


def test_cache_fraction_collision():
    p, menus = problem(option(0, variance=F(1)))
    key = HullCacheKey("A", p.digest(), 1, 1)
    cache = HullCache()
    entries = []
    for budget in (F(1), F(1) + F(1, 2**60)):
        c = solve_budget_allocation(p, menus, QualityBudget.bounded_kl(budget), config=OFFLINE,
                                    sku_id="A", l_bucket=1)
        entries.append(HullCacheEntry(budget, c, c.upper_bound_ms, c.lower_bound_ms))
    cache.put(key, entries)
    assert cache.lookup(key, F(1) - F(1, 2**60)) is None
    assert cache.lookup(key, F(1) + F(1, 2**61)).entry == entries[0]


def test_episode_slack_fill_and_wipe():
    owner = dict(episode_id=b"episode", tenant_id=b"a")
    slots = (ExpertSlot(1, 6, ((9, .1, .3), (5, .8, .4), (2, .8, .25)), **owner),
             ExpertSlot(2, 0, ((0, 100., 1.),), **owner), ExpertSlot(3, 8, ((1, 99., 1.),), **owner),
             ExpertSlot(4, 7, ((2, .4, .75),), **owner))
    def fill():
        return tail_run_fill(slots, episode_id=b"episode", active_tenant_ids=(b"a", b"a"))
    result = fill()
    assert result.restored == ((1, 2), (1, 5), (4, 2))
    assert result.renormalized_weights == ((1, 2, .25), (1, 5, 1.), (4, 2, .75))
    assert result.slack_used == 3 and result.extra_weight_opens == 0
    assert not result.cross_tenant_shared and result.recovered_sensitivity == 2.
    assert median_us(fill) < 20
    for ids in ((b"a", b"b"), ()):
        with pytest.raises(ValueError):
            tail_run_fill(slots, episode_id=b"episode", active_tenant_ids=ids)
    with pytest.raises(ValueError):
        tail_run_fill(slots, episode_id=b"")
    for change in (dict(m_e=-1), dict(pack_align=0), dict(omitted_topk=((1, math.nan, 0.),)),
                   dict(omitted_topk=((1, 0., -1.),))):
        with pytest.raises(ValueError):
            replace(slots[0], **change)
    state = EpisodeSlackState(b"episode", b"a")
    live = tail_run_fill(slots, episode_state=state)
    assert state.filled_history == [live] and state.consumed_slots == {1, 4}
    with pytest.raises(ValueError):
        tail_run_fill(slots, episode_state=state)
    state.wipe()
    assert state.episode_id == state.tenant_id == b"" and state.filled_history == []
    assert state._wiped and not state.consumed_slots
    with pytest.raises(ValueError):
        tail_run_fill(slots, episode_id=b"episode", active_tenant_ids=(b"a",), episode_state=state)


def test_proof_commits_options_interactions_and_solver_claims():
    p, menus = problem(option(0), option(1))
    c = solve_budget_allocation(
        p, menus, QualityBudget.bounded_kl(), config=OFFLINE,
        kv_supernode_q=(KVSupernodeQ(3, "needle", F(1), ZERO),),
        pairwise_q=(PairwiseQ(0, 1, "needle", F(1, 10)),), extra_remainder_mbpb=F(1, 10))
    assert verify_allocation_certificate(c, profile=p)
    assert not verify_allocation_certificate(c, profile=replace(p, isa_digest=b"z" * 32))
    a, b = c.picks
    changes = [
        ("picks", (replace(a, witness=b"x" * 32), b)),
        ("picks", (replace(a, stat=replace(a.stat, probe_j=2)), b)),
        ("picks", (replace(a, canary_trippable=False), b)),
        ("picks", (replace(a, latency_ms=F(0)), replace(b, latency_ms=F(2)))),
        ("kv_supernode_q", ()), ("pairwise_q", ()), ("extra_remainder_mbpb", F(1, 5)),
        ("used_fallback_exact", True), ("unresolved_nodes", 7),
        ("sinha_zoltners_bound_ms", F(1)), ("sku_id", "other"), ("l_bucket", 1),
    ]
    for name, value in changes:
        forged = replace(c)
        object.__setattr__(forged, name, value)
        assert not verify_allocation_certificate(forged)
    # Mutating a frozen leaf in place cannot exploit a cached commitment.
    leaf = replace(a)
    forged = replace(c, picks=(leaf, b))
    object.__setattr__(leaf, "witness", b"y" * 32)
    assert not verify_allocation_certificate(forged)
    # Even a new, internally consistent proof needs membership in the profile.
    rogue = (replace(a, stat=replace(a.stat, probe_j=2)), b)
    digest = compute_proof_replay_digest(
        p.digest(), c.budget, rogue, c.total_kl_mbpb, c.lower_bound_ms, c.upper_bound_ms,
        c.duality_gap_ms, kv_supernode_q=c.kv_supernode_q, pairwise_q=c.pairwise_q,
        extra_remainder_mbpb=c.extra_remainder_mbpb)
    forged = replace(c, picks=rogue, proof_replay_digest=digest)
    assert verify_allocation_certificate(forged)
    assert not verify_allocation_certificate(forged, profile=p)


@pytest.mark.parametrize("kind", ["pair", "kv"])
@pytest.mark.parametrize("trippable", [0, 1, None])
def test_signed_credit_requires_all_endpoints_nontrippable(kind, trippable):
    opts = [replace(option(i, variance=F(3, 5), kv_supernode=4),
                    canary_trippable=i == trippable) for i in range(2)]
    if kind == "pair":
        q = dict(pairwise_q=tuple(PairwiseQ(0, 1, d, F(-1, 2), False) for d in MANDATORY_SLICES))
    else:
        q = dict(kv_supernode_q=tuple(KVSupernodeQ(4, d, ZERO, F(1, 2), False)
                                     for d in MANDATORY_SLICES))
    p, menus = problem(*opts)
    budget = QualityBudget.bounded_kl()
    ev = evaluate_factored_budget(iter(opts), budget, **q)
    assert ev.feasible == (trippable is None)
    assert ev.max_kl_mbpb == (F(7, 10) if trippable is None else F(6, 5))
    for nodes in (0, 2048):
        c = solve_budget_allocation(p, menus, budget, config=replace(OFFLINE, max_bb_nodes=nodes), **q)
        assert c.upper_bound_ms == (2 if trippable is None else 11)
        assert c.lower_bound_ms <= c.upper_bound_ms and verify_allocation_certificate(c, profile=p)
    if kind == "kv" and trippable is None:
        third = option(2, kv_supernode=4)
        assert not evaluate_factored_budget([*opts, third], budget, **q).feasible


@pytest.mark.parametrize("deadline", [.0001, 500.])
@pytest.mark.parametrize("cost", [20, 3])
def test_exact_bypass_bounds_with_signed_remainder(deadline, cost):
    opts = [replace(option(i, cost=cost), canary_trippable=False) for i in range(2)]
    p, menus = problem(*opts)
    pairs = tuple(PairwiseQ(0, 1, d, F(-1), False) for d in MANDATORY_SLICES)
    c = solve_budget_allocation(
        p, (iter(m) for m in menus.values()), QualityBudget.bounded_kl(),
        pairwise_q=iter(pairs), extra_remainder_mbpb=F(2), config=AllocatorConfig(deadline_ms=deadline))
    optimum = min(20, cost * 2)
    assert c.lower_bound_ms <= optimum <= c.upper_bound_ms <= 20
    assert c.pairwise_q == pairs and verify_allocation_certificate(c, profile=p)
    if deadline > 1:
        assert c.lower_bound_ms == optimum == c.upper_bound_ms
    if deadline < 1 or cost == 20:
        assert c.used_fallback_exact and c.total_kl_mbpb == 0


def test_downward_wall_and_one_shot_picks():
    for x in (ZERO, F(2), F(1, 3), F(4, 9), F(1, 10**320)):
        assert sqrt_lower_fraction(x) ** 2 <= x <= sqrt_upper_fraction(x) ** 2
    wall = default_e_max_linf(F(2))
    threshold_sq = F(65, 100) ** 2 * 2
    above = F(65, 100) * sqrt_upper_fraction(F(2))
    assert wall ** 2 < threshold_sq < above ** 2
    ev = evaluate_factored_budget(iter([option(0, margin=above)]), QualityBudget.bounded_kl(F(2)))
    assert not ev.feasible and all(r.l_inf_margin == above for r in ev.per_slice)


def test_probe_variance_in_allocation_and_substitution():
    k = kappa_upper(64)
    opt = option(0, variance=F(1, 4), probe_count=64, inflation_kappa=k)
    budget = QualityBudget.bounded_kl()
    ev = evaluate_factored_budget([opt], budget)
    assert ev.max_kl_mbpb == k ** 2 / 4 > 1 and not ev.feasible
    p, menus = problem(opt)
    c = solve_budget_allocation(p, menus, budget, config=replace(OFFLINE, max_bb_nodes=0))
    assert c.used_fallback_exact and c.upper_bound_ms == 10
    assert c.lower_bound_ms == 10 - 9 / ev.max_kl_mbpb
    assert verify_allocation_certificate(c, profile=p)


def test_cache_materializes_inputs_once_and_binds_key():
    p, menus = problem(option(0, kv_supernode=0), option(1, kv_supernode=0))
    pairs = (PairwiseQ(0, 1, "needle", F(2)),)
    kv = (KVSupernodeQ(0, "needle", F(1), ZERO),)
    cache = build_hull_cache(p, {s: iter(m) for s, m in menus.items()}, sku_id="S",
                             b_bucket=2, l_bucket=32, kv_supernode_q=iter(kv),
                             pairwise_q=iter(pairs), config=OFFLINE)
    key = HullCacheKey("S", p.digest(), 2, 32)
    for i in range(16):
        entry = cache.lookup(key, F(2 * i, 15)).entry
        c = entry.certificate
        assert c.kv_supernode_q == kv and c.pairwise_q == pairs and c.upper_bound_ms == 11
    for changes in (dict(model_digest=p.checkpoint_digest), dict(sku_id="Z"),
                    dict(b_bucket=1), dict(l_bucket=64)):
        with pytest.raises(ValueError):
            cache.put(replace(key, **changes), [entry])
    forged = replace(entry)
    object.__setattr__(forged, "budget_kl_mbpb", F(3))
    with pytest.raises(ValueError):
        cache.put(key, [forged])


def test_lookup_extreme_and_adjacent_budgets():
    p, menus = problem(option(0))
    tiny, large = F(math.ulp(0.)), F(sys.float_info.max)
    keys = [ZERO, tiny / 3, tiny / 2, tiny, *(1 + F(i, 2**100) for i in range(8)),
            large - 1, large, large + 1, large * 2]
    entries = []
    for limit in keys:
        c = solve_budget_allocation(p, menus, QualityBudget.bounded_kl(limit), config=OFFLINE)
        entries.append(HullCacheEntry(limit, c, c.upper_bound_ms, c.lower_bound_ms))
    cache, key = HullCache(), HullCacheKey("default", p.digest(), 1, 128)
    cache.put(key, entries)
    for lo, hi in zip(keys, keys[1:]):
        assert cache.lookup(key, lo).exact_hit
        assert cache.lookup(key, (lo + hi) / 2).entry.budget_kl_mbpb == lo
    for target in (math.ulp(0.), sys.float_info.max, large * 2):
        assert cache.lookup(key, target).entry.budget_kl_mbpb == target


def test_physical_slack_and_ownership_checks_are_atomic():
    owner = dict(episode_id=b"e", tenant_id=b"t")
    slot = ExpertSlot(0, 7, ((0, 1., .5), (1, .5, .5)), **owner)
    state = EpisodeSlackState(**owner)
    for bad in (4, 16, True, 8.):
        with pytest.raises(ValueError):
            replace(slot, pack_align=bad)
        with pytest.raises(ValueError):
            tail_run_fill([slot], episode_state=state, align=bad)
    for missing in ({}, dict(tenant_id=b"t"), dict(episode_id=b"e")):
        with pytest.raises(ValueError):
            ExpertSlot(0, 7, (), **missing)
    for change in (dict(episode_id=b"x"), dict(tenant_id=b"x")):
        with pytest.raises(ValueError):
            tail_run_fill([slot, replace(slot, expert_id=1, **change)], episode_state=state)
    for ids in (None, (), (b"",), (b"other",), (b"t", b"x")):
        with pytest.raises(ValueError):
            tail_run_fill([slot], episode_id=b"e", active_tenant_ids=ids)
    assert not state.consumed_slots and not state.filled_history
    assert tail_run_fill([slot], episode_state=state).slack_used == 1
    other = replace(state, tenant_id=b"b")
    assert other.filled_history is not state.filled_history
    assert other.consumed_slots is not state.consumed_slots
    assert not other.filled_history and not other.consumed_slots
    other.wipe()
    assert len(state.filled_history) == 1 and state.consumed_slots == {0}
    with pytest.raises(TypeError):
        EpisodeSlackState(b"e", b"t", filled_history=state.filled_history)
    with pytest.raises(ValueError):
        tail_run_fill([replace(slot)], episode_state=state)


def test_fresh_import_blocker():
    script = """
import sys
blocked = {'torch', 'mlx', 'jax', 'jaxlib', 'cuda', 'triton', 'cupy'}
class Block:
    def find_spec(self, fullname, path, target=None):
        if fullname.partition('.')[0] in blocked:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
import selkie.quality_budget
import selkie.budget_allocator
assert blocked.isdisjoint(sys.modules)
print('ZERO_TORCH_MLX_OK')
"""
    proc = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[2],
                          check=True, capture_output=True, text=True)
    assert proc.stdout.strip() == "ZERO_TORCH_MLX_OK"
