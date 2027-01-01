"""Independent CPU oracles for bounded equality saturation and shared extraction."""
import ast
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction
import gc
from itertools import product
import json
from pathlib import Path
from random import Random
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.contracts import VerificationError
from selkie.lower import algebraic_elim as old
from selkie.lower import rewrite_search as rs
from selkie.lower import w53_elim as w


def term(op, *children, typ="bf16", **attrs):
    return rs.Term(op, children, tuple(attrs.items()), typ)


X = term("input")
STATIC = dict(bounded=True, static=True, error_contract="abs_2^-16")
MASK = w.SafetyMask


def test_api_and_all_obligations(monkeypatch):
    names = ("NO_OVERFLOW", "NO_UNMODELED_FTZ", "SIGNED_ZERO_POLICY", "NAN_PAYLOAD_POLICY",
             "ZERO_MUL_NAN_GUARDED", "NO_INDETERMINATE_ARITH", "NO_CLAMP_SATURATION",
             "SINGLE_ROUNDING_FIDELITY", "PADDING_IDENTITY_EXACT")
    assert [getattr(MASK, n).value for n in names] == [1 << i for i in range(9)]
    assert MASK.ALL == 511
    api = w.load_w53_api()
    assert api.ProofStep is api.Step
    obj = object()
    assert w.load_w53_api(obj) is obj
    monkeypatch.setitem(sys.modules, "selkie.w53_api", obj)
    assert w.load_w53_api() is obj
    monkeypatch.delitem(sys.modules, "selkie.w53_api")
    root = term("cast", X)
    good = w.optimize_region(root)
    assert good.admitted and good.extracted == X
    assert w.admits_plan(good.proof, MASK.ALL)
    for flag in MASK:
        missing = MASK.ALL ^ flag
        assert not w.admits_plan(good.proof, missing)
        result = w.optimize_region(root, safety_mask=missing)
        assert result.extracted is root and not result.admitted
        assert result.dag_hash == root.key and not result.applied_rules


@pytest.mark.parametrize("verdict", [None, w.CheckStatus.UNKNOWN, w.CheckStatus.REFUTED,
                                      w.CheckStatus.PROVED])
def test_injected_verifiers(verdict):
    class Kernel:
        def replay(self, goal, proof):
            assert proof.roots == tuple(zip(goal.src, goal.dst))
            assert goal.dag[goal.src[0]].tag == "cast"
            if verdict is not None:
                api = w.load_w53_api()
                return api.Bound("BIT", Fraction(0), Fraction(0), 0, api.ALL_SAFETY_MASK)

    class Checker:
        def check(self, goal, proof, seed, trials):
            assert verdict is not None and seed == 17 and trials > 0
            return w.Result(verdict, b"checked")

    root = term("cast", X)
    result = w.optimize_region(root, seed=17, checker=Checker(), kernel=Kernel())
    assert result.admitted == (verdict == w.CheckStatus.PROVED)
    if not result.admitted:
        assert result.extracted is root and result.rejection_reason
        assert result.cost_ps == rs.extract_dag_cse_cost(root, w.SelkieDagCostModel()).cost_ps


@pytest.mark.parametrize("op", ["cast", "inv", "transpose"])
def test_cycles_are_extraction_local(op):
    for batch in (True, False):
        dag = rs.TemplateChoiceDAG(allow_cycles=True, batch_rebuild=batch, max_rounds=16,
                                   max_nodes=2048, max_proposals=1024)
        x = dag.add(rs.ENode("x", ()))
        a = dag.add(rs.ENode(op, (x,)))
        b = dag.add(rs.ENode(op, (a,)))
        dag.union(x, b)
        dag.next_round()
        assert dag.find(x) == dag.find(b)
        with pytest.raises(VerificationError):
            dag.union(x, b, domain="partial")
        with pytest.raises(VerificationError):
            dag.union(dag.project(x, 0), dag.project(x, 1))
    dag = rs.TemplateChoiceDAG()
    x = dag.add(rs.ENode("x", ()))
    a = dag.add(rs.ENode(op, (x,)))
    with pytest.raises(VerificationError):
        dag.union(x, dag.add(rs.ENode(op, (a,))))
    g = rs.BoundedEGraph()
    x = g.add(X)
    root = g.add(term(op, term(op, X)))
    g.union(root, x, rule_id="E.inverse_pair")
    out = g.extract_dag_cse(root, lambda t: int(t == X))
    assert out.extracted == X and out.exact_search and out.cost_ps == 1


def test_batch_closure_and_limits():
    for kwargs in (dict(max_rounds=5), dict(max_nodes=257), dict(max_proposals=513),
                   dict(batch_rebuild=True, max_nodes=2049), dict(allow_cycles=True, max_rounds=17)):
        with pytest.raises(VerificationError):
            rs.TemplateChoiceDAG(**kwargs)
    dag = rs.TemplateChoiceDAG(batch_rebuild=True)
    x, y = [dag.add(rs.ENode(k, ())) for k in ("x", "y")]
    a, b = [dag.add(rs.ENode("f", (k,))) for k in (x, y)]
    dag.union(x, y)
    dag.rebuild()
    assert dag.find(a) == dag.find(b)
    g = rs.BoundedEGraph()
    root = term("tuple", *(term("cast", term("input", i=i)) for i in range(10)))
    g.add(root)
    assert g.saturate(w.build_w53_rules()) == "saturated"
    assert g.rounds == g.rebuild_count == 2 and g.proposals == 10


def test_structural_keys_and_separate_forests():
    assert len({term("c", value=v) for v in (0., -0., 0, False)}) == 4
    assert term("c", a=1, b=0) == term("c", b=0, a=1)
    g = rs.BoundedEGraph()
    a, b, c = (g.add(term(k)) for k in "abc")
    fa, fb, fc = [g.add(term("f", g.terms[i])) for i in (a, b, c)]
    g.union(a, b, rule_id="ideal", relation="alg")
    g.rebuild()
    assert g.equiv_alg(fa, fb) and not g.equiv_bit(fa, fb)
    g.union(b, c, rule_id="bit")
    g.rebuild()
    assert not g.equiv_alg(fb, fc) and g.equiv_bit(fb, fc)
    assert not g.equiv_bit(a, c)
    with pytest.raises(FrozenInstanceError):
        g.terms[a].op = "c"


def test_approx_is_directed_and_never_congruent():
    g = rs.BoundedEGraph()
    a, b, c = (g.add(term(k)) for k in "abc")
    fa, fb = [g.add(term("f", g.terms[i])) for i in (a, b)]
    g.add_approx(a, b, rule_id="towards b", eps_bound=Fraction(1, 10))
    g.add_approx(b, c, rule_id="towards c", eps_bound=Fraction(1, 5))
    g.add_restrict(c, a, rule_id="only here", domain="set:1")
    g.rebuild()
    assert not g.equiv_bit(a, b) and not g.equiv_alg(a, b)
    assert not g.equiv_bit(fa, fb) and not g.equiv_alg(fa, fb)
    assert [s.kind for s in g.proof_steps] == ["APPROX", "APPROX", "RESTRICT"]
    prices = dict(a=10, b=4, c=1, f=1)
    model = lambda t: prices[t.op]
    assert g.extract_dag_cse(a, model).cost_ps == 10
    opts = dict(allow_approx=True, eps_budget=Fraction(1, 10))
    assert g.extract_dag_cse(a, model, **opts).cost_ps == 4
    result = g.extract_dag_cse(fa, model, **opts)
    assert result.extracted == g.terms[fb] and result.cost_ps == 5
    assert all(s.kind != "CONG" for s in result.proof_steps)
    opts["eps_budget"] = Fraction(3, 10)
    assert g.extract_dag_cse(a, model, **opts).eps_bound == Fraction(3, 10)
    assert g.extract_dag_cse(c, lambda t: 10 - model(t), **opts).extracted == g.terms[c]


@pytest.mark.parametrize("relation", ["bit", "alg"])
def test_match_through_child_class_only_in_the_selected_relation(relation):
    g = rs.BoundedEGraph()
    x, y = term("x"), term("y")
    root = g.add(term("f", x))
    g.union(g.add(x), g.add(y), relation=relation, rule_id="link")
    fy = term("f", y)
    rule = rs.RewriteRule("reduce", lambda t: X if t == fy else None, relation)
    assert g.saturate([rule]) == "saturated"
    assert g.equiv_alg(root, g.add(X)) == (relation == "alg")
    assert g.equiv_bit(root, g.add(X)) == (relation == "bit")
    assert any(s.kind == "CONG" and s.relation == relation for s in g.proof_steps)


def snapshot(g):
    return repr(({k: v for k, v in vars(g).items() if k not in ("bit", "alg")},
                 vars(g.bit), vars(g.alg)))


def test_atomic_journal_and_compatibility():
    g = rs.BoundedEGraph(max_proposals=1, max_approx_edges=0)
    a = g.add(X)
    b = g.add(term("b"))
    incompatible = [g.add(replace(X, **kw)) for kw in
                    (dict(type_key="i32"), dict(effect_key="write"), dict(projection=0),
                     dict(domain="set:1"))]
    for other, kw in [(b, dict(contextual=True)), (b, dict(domain="set:1")),
                      (b, dict(relation="approx")), (-1, {}), (99, {}),
                      *((v, {}) for v in incompatible)]:
        before = snapshot(g)
        with pytest.raises(VerificationError):
            g.union(a, other, rule_id="bad", **kw)
        assert snapshot(g) == before
    with pytest.raises(VerificationError, match="approx_edge_cap"):
        g.add_approx(a, b, rule_id="fail", eps_bound=1)
    assert snapshot(g) == before
    with pytest.raises(VerificationError, match="approx_edge_cap"):
        g.add_approx(a, term("fresh", X), rule_id="fail", eps_bound=1)
    assert snapshot(g) == before
    g.union(a, b, rule_id="ok")
    before = snapshot(g)
    with pytest.raises(VerificationError, match="proposal_cap"):
        g.union(a, b, rule_id="fail")
    assert snapshot(g) == before
    for cap in ("max_eclasses", "max_enodes"):
        g = rs.BoundedEGraph(**{cap: 2})
        before = snapshot(g)
        with pytest.raises(VerificationError):
            g.add(term("f", X, term("b")))
        assert snapshot(g) == before


@pytest.mark.parametrize("opts,reason", [
    ({"max_rounds": 1}, "round_cap"), ({"max_proposals": 1}, "proposal_cap"),
    ({"max_enodes": 1}, "enode_cap"), ({"max_eclasses": 1}, "eclass_cap"),
    ({"max_approx_edges": 0}, "approx_edge_cap")])
def test_sorted_cap_stops_and_no_orphan_terms(opts, reason):
    observed = set()
    for seed in range(5):
        g = rs.BoundedEGraph(**opts)
        g.add(X)
        rules = [rs.RewriteRule(k, lambda t, k=k: term(k) if t == X else None, "approx")
                 for k in "abc"]
        Random(seed).shuffle(rules)
        assert g.saturate(rules) == reason
        assert len(g.terms) == 1 + len(g.approx_edges)
        observed.add(tuple(t.key for t in g.terms.values()))
    assert len(observed) == 1


def test_ordered_original_congruence_proof():
    g = rs.BoundedEGraph()
    a, b, c = [g.add(term(k)) for k in "abc"]
    parents = [term("pair", g.terms[i], g.terms[j], X) for i, j in ((a, c), (c, a))]
    p, q = map(g.add, parents)
    original = g.terms.copy()
    g.union(b, a, rule_id="ba")
    g.union(b, c, rule_id="bc")
    assert not g.equiv_bit(p, q)
    g.rebuild()
    assert g.equiv_bit(p, q) and g.terms == original
    step, = [s for s in g.proof_steps if s.kind == "CONG"]
    assert {step.src_term_id, step.dst_term_id} == {p, q}
    lhs, rhs = g.terms[step.src_term_id], g.terms[step.dst_term_id]
    proofs = [g.proof_steps[i] for i in step.premises]
    assert [s.kind for s in proofs] == ["TRANS", "TRANS", "REFL"]
    for s, x, y in zip(proofs, lhs.children, rhs.children, strict=True):
        assert (g.terms[s.src_term_id], g.terms[s.dst_term_id]) == (x, y)
        if s.kind == "TRANS":
            assert [g.proof_steps[i].kind for i in s.premises] == ["SYM", "RULE"]


@pytest.mark.parametrize("dims", [(24, 8, 64, 4), (5, 9, 3, 4, 7), (6, 4, 5, 7, 3, 9)])
def test_chain_dp_oracle(dims):
    def brute(i, j):
        if i + 1 == j:
            return [0]
        return [a + b + dims[i] * dims[k] * dims[j] for k in range(i + 1, j)
                for a, b in product(brute(i, k), brute(k, j))]

    assert w.plan_matrix_chain_dp(dims).cost == min(brute(0, len(dims) - 1))
    assert all(r.rule_id != "A.chain" for r in w.build_w53_rules())
    if len(dims) == 4:
        arrays = tuple(np.ones(s, np.float32) for s in zip(dims, dims[1:]))
        assert w.plan_matrix_chain_dp(dims, arrays=arrays).certificate.sound


def test_integer_ties_and_latency_conversion():
    for seed in range(8):
        terms = [term(k) for k in "abcd"]
        Random(seed).shuffle(terms)
        g = rs.BoundedEGraph()
        ids = list(map(g.add, terms))
        for i in ids[1:]:
            g.union(ids[0], i, rule_id="same")
        prices = dict(a=(2, 0), b=(1, 2), c=(1, 1), d=(1, 1))
        best = g.extract_dag_cse(ids[0], lambda t: rs.PriceResult(2**62, *prices[t.op]))
        assert best.dag_hash == min(term("c").key, term("d").key)
        assert best.cost_ps == 2**62
        latency = lambda t: SimpleNamespace(latency_us=.001, bytes=2, flops=0)
        assert rs.extract_dag_cse_cost(X, latency).cost_ps == 1000


def choices(groups, count):
    g = rs.BoundedEGraph()
    children = []
    for j in range(groups):
        shared = term("shared", group=j)
        for i in range(count):
            a = term("direct", i=i, group=j)
            b = term("reuse", shared, i=i, group=j)
            g.union(g.add(a), g.add(b), rule_id="share")
            children.extend((a, a))
    return g, g.add(term("root", *children))


def test_coupled_fallback_and_split_exact():
    prices = dict(direct=4, reuse=1, shared=8, root=0)
    model = lambda t: prices[t.op]
    g, root = choices(1, 13)
    out = g.extract_dag_cse(root, model)
    assert not out.exact_search and max(out.component_sizes) == 13
    assert out.states <= rs.W53_MAX_EXTRACT_STATES
    g, root = choices(4, 4)
    out = g.extract_dag_cse(root, model)
    assert out.exact_search and out.component_sizes.count(4) == 4
    assert out.cost_ps == 4 * (8 + 4) and out.duplicates == 0
    assert g.extract_naive_tree(root, model).cost_ps == 32 * 4


def test_independent_components_share_one_fraction_budget():
    g = rs.BoundedEGraph()
    a, b, c, d = [term(k) for k in "abcd"]
    root = g.add(term("pair", a, b, a))
    for x, y in [(a, c), (b, d)]:
        g.add_approx(g.add(x), g.add(y), rule_id="cheap", eps_bound=Fraction(1, 3))
    model = lambda t: {"pair": 0, "a": 10, "b": 20, "c": 1, "d": 1}[t.op]
    for budget, price in [(0, 30), (1, 11), (2, 2)]:
        r = g.extract_dag_cse(root, model, allow_approx=True, eps_budget=Fraction(budget, 3))
        assert r.cost_ps == price and r.eps_bound == Fraction(budget, 3)


def test_fallback_state_budget_on_equal_costs():
    g, root = choices(1, 13)
    out = g.extract_dag_cse(root, lambda t: int(t.op in ("direct", "reuse")))
    assert not out.exact_search and out.states == 4096


def test_wrapper_exports():
    for name in ("plan_mla_absorption", "certify_mla_absorption", "certify_rmsnorm_gamma_fold",
                 "certify_matrix_chain", "certify_arithmetic_site", "verify_elimination",
                 "lower_elimination", "plan_algebraic_elimination", "plan_prefix_factoring",
                 "MLARegion", "SharedPrefixRegion"):
        assert getattr(w, name) is getattr(old, name)
    assert w.plan_mla_absorption(w.MLARegion()).choice == "absorb"


def assert_replay(result):
    """Independently replay the selected subproof, including direction and child order."""
    proof = result.proof
    rules = {r.rule_id: r for r in w.build_w53_rules()}
    terms, charges = [], []
    for t in proof.terms:
        terms.append(rs.Term(t.op, tuple(terms[i] for i in t.args), t.attrs, t.typ, t.effect,
                             int(t.projection) if t.projection else None))
    for i, s in enumerate(proof.steps):
        assert all(0 <= j < i for j in s.deps)
        deps = [proof.steps[j] for j in s.deps]
        lhs, rhs = terms[s.lhs], terms[s.rhs]
        witness = json.loads(s.witness)
        costs = {k: v for j in s.deps for k, v in charges[j].items()}
        if s.rule == "REFL":
            assert s.lhs == s.rhs and not deps
        elif s.rule == "SYM":
            assert not costs and (deps[0].lhs, deps[0].rhs) == (s.rhs, s.lhs)
        elif s.rule == "TRANS":
            p, q = deps
            assert (s.lhs, p.rhs, s.rhs) == (p.lhs, q.lhs, q.rhs)
        elif s.rule == "CONG" or s.rule == "APPROX" and deps:
            assert bool(costs) == (s.rule == "APPROX")
            assert sum(costs.values()) == Fraction(witness.get("bound", 0))
            assert lhs.children == tuple(terms[d.lhs] for d in deps)
            assert replace(lhs, children=tuple(terms[d.rhs] for d in deps)) == rhs
        else:
            assert s.rule in ("RULE", "APPROX")
            rule = rules[witness["name"]]
            assert rule.match(lhs) == rhs
            if s.rule == "APPROX":
                assert rule.relation == "approx"
                costs[i] = Fraction(witness["bound"])
                assert costs[i] == rule.eps_bound
            else:
                assert rule.relation == "bit"
        charges.append(costs)
    last = proof.steps[-1]
    assert proof.roots == ((last.lhs, last.rhs),)
    assert terms[last.lhs] == result.original and terms[last.rhs] == result.extracted
    assert sum(charges[-1].values()) == Fraction(*dict(proof.facts)["eps"])


def test_all_bit_rules_and_replay():
    q = term("quant", X, idempotent=True)
    cases = [
        term("slice", term("linear", X, n=256, k=128), n=64),
        term("cast", X),
        term("cast", term("cast", X, typ="fp32")),
        term("transpose", term("transpose", X)),
        term("quant", q, idempotent=True),
        term("scale", X, value=1),
        term("mul", term("constant", typ="i32", value=3),
             term("constant", typ="i32", value=7), typ="i32"),
        term("rope", X, position=0, signed_zero_safe=True),
        term("rope", X, n=192, rotary_dim=64, position=3),
        term("q4_affine", X, bits=4, group_size=64, factored=True, acc_dtype="fp32", k=1024, n=128),
        term("reshape", X, same_shape=True),
        term("broadcast", X, viewable=True),
    ]
    for i, root in enumerate(cases, 1):
        if i == 10:
            # A10_Q4_ZERO_HOIST_FP32 is approximate under FP32 serial accumulation (P0 #6).
            r_bit = w.optimize_region(root, allow_approx=False)
            assert r_bit.admitted and not any(k.startswith("A10_") for k in r_bit.applied_rules)
            r = w.optimize_region(replace(root, attrs=root.attrs + (("error_contract", "abs_2^-16"),)),
                                  allow_approx=True)
            assert r.admitted and any(k.startswith("A10_") for k in r.applied_rules)
            continue
        r = w.optimize_region(root, allow_approx=False)
        assert r.admitted and r.stop_reason == "saturated"
        assert any(k.startswith(f"A{i}_") for k in r.applied_rules), r
        assert_replay(r)


def test_case_a_and_unsafe_variants():
    gamma = dict(gamma="g", group_constant=True, positive=True, power_of_two=True)
    norm = term("rmsnorm", X, n=4096, **gamma)
    attrs = dict(n=2048, k=4096, bits=4, group_size=64, acc_dtype="fp32", factored=True, **STATIC)
    affine = term("q4_affine", norm, **attrs)
    scale = term("scale", affine, n=2048, value=2, error_contract="abs_2^-16")
    root = term("cast", scale)
    result = w.optimize_region(root)
    assert {k.split("_")[0] for k in result.applied_rules} == {"A2", "A10", "B1", "B4", "B5"}
    assert result.extracted.op == "q4_factored"
    assert_replay(result)
    assert not w.admits_plan(result.proof, MASK.ALL, max_eps=Fraction(0))
    for opts in ({"allow_approx": False}, {"eps_budget": 0}):
        r = w.optimize_region(root, **opts)
        assert not any(k.startswith("B") for k in r.applied_rules)
    bad = term("q4_affine", X, **(attrs | {"acc_dtype": "fp16"}))
    assert w.optimize_region(bad).extracted == bad
    for x in [term("layernorm", X, beta="b", **gamma),
              term("rmsnorm", X, subtract_mean=True, **gamma),
              *(term("rmsnorm", X, **(gamma | {key: False})) for key in gamma)]:
        bad = term("q4_affine", x, **attrs)
        r_bad = w.optimize_region(bad)
        assert not any(k.startswith("B") for k in r_bad.applied_rules)
    for kw in (dict(static=False), dict(bounded=False), dict(error_contract=None)):
        bad = term("linear", norm, **(STATIC | kw))
        assert w.optimize_region(bad).approx_edges == 0


def test_case_b_mla_dead_slice_partial_rope():
    q = term("rope", X, n=192, rotary_dim=64, position=16)
    latent = term("input", n=512)
    attrs = dict(context=4096, n=128, k=512, heads=128, **STATIC)
    qk = term("mla_qk", q, latent, **attrs)
    pv = term("mla_pv", term("softmax", qk), latent, **attrs)
    root = term("dead_output", term("cast", pv), term("linear", X, n=1024, k=512), live=0)
    r = w.optimize_region(root)
    assert {k.split("_")[0] for k in r.applied_rules} == {"A1", "A2", "A9", "B2", "B3"}
    assert_replay(r)
    effect = replace(X, op="store", effect_key="write")
    unsafe = term("dead_output", X, term("wrap", effect), live=0)
    assert w.optimize_region(unsafe).extracted == unsafe


def test_case_c_chain_outside_saturation():
    a = term("cast", term("cast", X, typ="fp32"))
    b, c = term("input", label="b"), term("input", label="c")
    root = term("matrix_chain", term("scale", a, value=1), b, c,
                dims=(24, 8, 64, 4), private=True, rounding_free=True, error_contract="abs_2^-16")
    r = w.optimize_region(root)
    assert r.chain_plan.order == (0, (1, 2))
    assert set(r.applied_rules) == {"A.chain", "A3_CAST_CANCEL_LOSSLESS", "A6_CONST_FOLD_IDENTITY"}
    assert r.extracted.op == "matmul" and r.extracted.children[0] == X


@pytest.mark.parametrize("name,target", list(zip(w.STAGE1_MODELS, (70, 159, None, 60, 114))))
def test_stage1_comparison(name, target):
    comparison = w.compare_tree_vs_dag(name)
    tree, dag = comparison["tree"], comparison["dag"]
    pct = comparison["latency_extra_pct"]
    print(f"{name} tree={tree.cost_ps} ps DAG={dag.cost_ps} ps extra={pct:.6f}% "
          f"exact={dag.exact_search} duplicates={tree.duplicates}/{dag.duplicates}")
    assert tree.cost_ps > dag.cost_ps and tree.bytes > dag.bytes and tree.flops > dag.flops
    assert tree.duplicates > dag.duplicates == 0
    assert comparison["exact_search"] and dag.admitted
    assert target is None or abs(pct - target) < 5
    assert dag.cost_ps == rs.extract_dag_cse_cost(dag.extracted, w.SelkieDagCostModel()).cost_ps
    assert_replay(dag)


def test_cold_shuffled_builds():
    # Collect cycles from the rest of the suite before timing individual builds.
    gc.collect()
    report = w.benchmark_stage1_blocks(50)
    for name, row in report.items():
        print(f"{name} p50={row['p50_ms']:.6f} p95={row['p95_ms']:.6f} "
              f"max={row['max_ms']:.6f} ms hashes={row['unique_hashes']} "
              f"exact={row['exact_search_all']} stop={row['stop_reason']} "
              f"classes={row['peak_eclasses']} nodes={row['peak_enodes']} edges={row['approx_edges']}")
        assert row["unique_hashes"] == 1 and row["exact_search_all"]
        assert row["stop_reason"] == "saturated"
        assert row["max_ms"] < 45.0


def test_source_hygiene():
    for module in (rs, w):
        tree = ast.parse(Path(module.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [n.name for n in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            assert not {n.split(".")[0] for n in names} & {"torch", "mlx", "cuda", "jax", "triton"}


def test_restricted_parent_is_opaque():
    g = rs.BoundedEGraph()
    a, b = term("a"), term("b")
    parent = replace(term("f", a), domain="set:1")
    root = g.add(parent)
    other = g.add(replace(parent, children=(b,)))
    g.union(g.add(a), g.add(b), rule_id="ab")
    g.rebuild()
    assert not g.equiv_bit(root, other)
    for extract in (g.extract_dag_cse, g.extract_naive_tree):
        r = extract(root, lambda t: int(t == a))
        assert r.extracted == parent and r.cost_ps == 1
        assert [(s.kind, s.domain) for s in r.proof_steps] == [("REFL", "set:1")]
    assert g.proof_steps[g.explain(root, root)].domain == parent.domain
    assert not w.optimize_region(parent).admitted


@pytest.mark.parametrize("relation", ["bit", "alg"])
def test_no_inexact_equality_even_after_tampering(relation):
    for kwargs in (dict(eps_bound=Fraction(1)), dict(domain="partial")):
        with pytest.raises(VerificationError):
            rs.RewriteRule("fake", lambda t: X, relation, **kwargs)
    g = rs.BoundedEGraph()
    g.add(term("source"))
    forged = rs.RewriteRule("fake", lambda t: X, relation)
    object.__setattr__(forged, "eps_bound", Fraction(1))
    before = snapshot(g)
    with pytest.raises(VerificationError):
        g.saturate([forged])
    assert snapshot(g) == before
    for bound in (float("nan"), float("inf"), -1, True):
        with pytest.raises(VerificationError):
            rs.RewriteRule("fake", lambda t: X, "approx", bound)


def test_no_narrow_cast_or_bias_commute():
    rules = {r.rule_id.split("_")[0]: r for r in w.build_w53_rules()}
    x = term("input", typ="fp32")
    cast = term("cast", term("cast", x, typ="fp16", lossless=True), typ="fp32")
    assert rules["A3"].match(cast) is None
    assert w.optimize_region(cast).extracted == cast
    for kwargs in (dict(bias=True), dict(has_bias=True), dict(bias_term=0)):
        linear = term("linear", X, n=256, k=16, **STATIC, **kwargs)
        scale = term("scale", linear, value=2, **STATIC)
        assert rules["B4"].match(scale) is None
        assert w.optimize_region(scale).extracted == scale


@pytest.mark.parametrize("op", ["q4_affine", "q4_factored"])
def test_q4_missing_metadata_guards_and_invalid_geometry(op):
    rules = {r.rule_id.split("_")[0]: r for r in w.build_w53_rules()}
    a = dict(m=1, k=32, n=64, group_size=32, bits=4, acc_dtype="fp32", factored=True, **STATIC)
    gamma = dict(gamma="g", group_constant=True, positive=True, power_of_two=True)
    norm = term("rmsnorm", X, **gamma)
    model = w.SelkieDagCostModel()
    assert model.price(term(op, norm, **a)).cost_ps
    for kw in ({k: v for k, v in a.items() if k != missing} for missing in ("bits", "group_size")):
        bad = term(op, norm, **kw)
        assert rules["B1"].match(bad) is None and rules["A10"].match(bad) is None
        with pytest.raises(VerificationError):
            model.price(bad)
    for key, value in (("bits", 4.), ("bits", 16), ("group_size", 0), ("group_size", True),
                       ("k", -1), ("m", 0), ("n", None)):
        with pytest.raises(VerificationError):
            model.price(term(op, norm, **(a | {key: value})))
    for missing in ("positive", "group_constant", "power_of_two"):
        x = term("rmsnorm", X, **{k: v for k, v in gamma.items() if k != missing})
        assert rules["B1"].match(term(op, x, **a)) is None


def test_proof_rejects_forged_steps_and_missing_mask():
    root = term("f", term("cast", X))
    for mask in (None, 511, MASK.NO_OVERFLOW):
        r = w.optimize_region(root, safety_mask=mask)
        assert not r.admitted and r.rejection_reason and r.extracted is root
    p = w.optimize_region(root).proof
    last = p.steps[-1]
    assert last.rule == "CONG" and w.admits_plan(p, MASK.ALL)
    for kw in (dict(lhs=-1), dict(rhs=len(p.terms)), dict(deps=(len(p.steps),)),
               dict(deps=()), dict(rule="UNSUPPORTED"), dict(witness=b'{"domain":"partial"}')):
        forged = replace(p, steps=p.steps[:-1] + (replace(last, **kw),))
        assert not w.admits_plan(forged, MASK.ALL)
    assert not w.admits_plan(replace(p, roots=((0, -1),)), MASK.ALL)
    approx = w.optimize_region(w.build_stage1_block("Qwen3-8B")).proof
    for i, step in enumerate(approx.steps):
        if step.rule != "APPROX":
            continue
        if step.deps:
            forged = replace(step, rule="CONG", witness=b"{}")
        else:
            witness = json.loads(step.witness)
            witness["bound"] = "-1"
            forged = replace(step, witness=w._wire(witness))
        steps = approx.steps[:i] + (forged,) + approx.steps[i + 1:]
        assert not w.admits_plan(replace(approx, steps=steps), MASK.ALL, max_eps=1)


def test_unverified_rules_need_kernel_and_known_names_must_match():
    root = term("expensive", X)
    bad = rs.RewriteRule("A2_CAST_IDENTITY", lambda t: X)
    custom = rs.RewriteRule("my_rule", lambda t: X)
    for rule in (bad, custom):
        r = w.optimize_region(root, rules=[rule])
        assert not r.admitted and r.extracted is root
    api = w.load_w53_api()
    kernel = SimpleNamespace(replay=lambda goal, proof: api.Bound("BIT", Fraction(0), Fraction(0),
                                                                  0, api.ALL_SAFETY_MASK))
    assert w.optimize_region(root, rules=[custom], kernel=kernel).admitted
    assert not w.optimize_region(root, rules=[custom], kernel=SimpleNamespace(
        replay=lambda *args: None)).admitted


def test_lossless_wire_and_descriptor_validation():
    for kw in (dict(type_key=3), dict(effect_key=None), dict(domain=1), dict(projection=True),
               dict(projection=-1)):
        with pytest.raises(VerificationError):
            replace(X, **kw)
    attrs = (("data", (b"\xff", -0., 0, False)), ("__w53_domain", "user_attr"))
    a = replace(X, attrs=attrs, projection=0)
    b = replace(a, projection=1, domain="local")
    g = rs.BoundedEGraph()
    root = g.add(term("pair", a, b))
    r = g.extract_dag_cse(root, lambda t: 0)
    goal, proof = w._proof(r, MASK.ALL, Fraction(0))
    for t in (a, b):
        i = g.add(t)
        obj = json.loads(goal.dag[i].attrs)
        assert obj["__w53_projection"] == t.projection and proof.terms[i].projection == str(t.projection)
        assert obj.get("__w53_domain", "TOP") == t.domain
        assert dict(proof.terms[i].attrs).get("__w53_domain", "TOP") == t.domain
        assert obj["__w53___w53_domain"] == "user_attr"
        assert json.dumps(obj["data"]) == '[{"bytes": "/w=="}, -0.0, 0, false]'
    assert w.optimize_region(a).admitted


def test_zero_cost_three_way_cycle_has_finite_seed():
    g = rs.BoundedEGraph(max_exact_shared_vars_per_cc=0)
    a, b, c = [term(op, i=16) for op in "abc"]
    for x, y in ((a, c), (b, a), (c, b)):
        g.union(g.add(x), g.add(term("f", y, y)), rule_id="cycle")
    for t in (a, b, c):
        for extract in (g.extract_naive_tree, g.extract_dag_cse):
            result = extract(g.add(t), lambda t: 0)
            assert result.cost_ps == 0
            assert all(child in result.terms[:i] for i, node in enumerate(result.terms)
                       for child in node.children)


def test_substitution_induced_sharing_beats_fifteen():
    g = rs.BoundedEGraph()
    a, b = term("a"), term("b")
    fa, fb = term("f", a), term("f", b)
    root = g.add(term("tuple", fa, fb))
    g.union(root, g.add(term("alt")), rule_id="alternative")
    g.add_approx(g.add(a), g.add(b), rule_id="cheap", eps_bound=1)
    model = lambda t: dict(a=1, b=0, f=10, tuple=0, alt=15)[t.op]
    result = g.extract_dag_cse(root, model, allow_approx=True, eps_budget=1)
    assert result.extracted == term("tuple", fb, fb)
    assert result.cost_ps == 10 and result.exact_search
    assert result.cost_ps == rs.extract_dag_cse_cost(result.extracted, model).cost_ps
    assert g.extract_dag_cse(root, model).cost_ps == 15


def test_ties_are_broken_by_complete_root_digest():
    a = term("a")
    b = next(x for x in (term("b", i=i) for i in range(100))
             if (x.key < a.key) != (term("f", x).key < term("f", a).key))
    g = rs.BoundedEGraph()
    root = g.add(term("f", a))
    g.union(g.add(a), g.add(b), rule_id="choice")
    r = g.extract_dag_cse(root, lambda t: 1)
    assert r.exact_search and r.dag_hash == min(term("f", x).key for x in (a, b))


def test_duplicate_approx_ids_preserve_distinct_witnesses():
    a, b = term("a"), term("b")
    rules = [rs.RewriteRule("same", lambda t: b if t == a else None, "approx", eps, contract)
             for eps, contract in ((2, "A"), (1, "A"), (1, "B"))]
    observed = set()
    for order in (rules, reversed(rules)):
        g = rs.BoundedEGraph()
        root = g.add(a)
        g.saturate(order)
        result = g.extract_dag_cse(root, lambda t: int(t == a), allow_approx=True, eps_budget=1)
        assert len(g.approx_edges) == 3 and result.extracted == b
        observed.add((result.dag_hash, tuple(g.approx_edges), result.proof_steps))
    assert len(observed) == 1


@pytest.mark.parametrize("n,optional,exact", [(12, True, False), (12, False, False),
                                              (4, True, True), (4, False, True)])
def test_global_state_limit_including_optional_bundle_and_convolution(n, optional, exact):
    g = rs.BoundedEGraph()
    xs = [term("leaf", i=i) for i in range(n)]
    for i, x in enumerate(xs):
        g.union(g.add(x), g.add(term("other", i=i)), rule_id="choice")
    root = g.add(term("bundle", *xs))
    if optional:
        g.union(root, g.add(term("alt")), rule_id="avoid")
    result = g.extract_dag_cse(root, lambda t: 0)
    assert result.exact_search is exact
    assert result.states <= rs.W53_MAX_EXTRACT_STATES
    if optional:
        assert max(result.component_sizes) >= n


def test_batch_lookup_and_full_transaction_rollback():
    dag = rs.TemplateChoiceDAG(batch_rebuild=True, max_nodes=3)
    x, y = [dag.add(rs.ENode(k, ())) for k in ("x", "y")]
    p = dag.project(y, 0)
    dag.union(x, y)
    assert dag.project(x, 0) == p
    dag.rebuild()
    before = repr(vars(dag))
    for action in (lambda: dag.project(x, 1), lambda: dag.union(x, y, contextual=True),
                   lambda: dag.add_realization(None)):
        with pytest.raises(VerificationError):
            action()
        assert repr(vars(dag)) == before
    dag.union(p, x)
    dag.add_realization(rs.Realization(("out",), rs.SemanticPrecondition()))
    with pytest.raises(VerificationError, match="cyclic"):
        dag.next_round()
    assert repr(vars(dag)) == before


@pytest.mark.parametrize("flags", [{}, {"private": True}, {"rounding_free": True},
                                    {"private": True, "rounding_free": True, "tile": 3},
                                    {"private": True, "rounding_free": True, "tile": False}])
def test_chain_assumptions_fail_closed(flags):
    root = term("matrix_chain", X, term("b"), term("c"), dims=(24, 8, 64, 4),
                error_contract="abs_2^-16", **flags)
    result = w.optimize_region(root)
    assert result.extracted == root and result.chain_plan is None and result.approx_edges == 0
