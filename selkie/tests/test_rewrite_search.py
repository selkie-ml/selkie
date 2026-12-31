"""Deterministic finite-template search and independent extraction oracles."""
import ast
from dataclasses import replace
from itertools import product
from pathlib import Path
from random import Random
import re
from statistics import median
from time import perf_counter_ns

import pytest

import selkie as sk
from selkie.algebra.fidelity import FidelityTier
from selkie.cli import _imports
from selkie.contracts import VerificationError
from selkie.dsl import ObservableContract
from selkie.ir import OpNode, TensorSpec, WeightSpec
from selkie.lower import algebraic_exposure as exposure, fusion_cost as cost, rewrite_search as rs
from selkie.lower.causal_slice import specialize_causal_slice
from selkie.lower.prefusion import PrefusionRewrite, SemanticPrecondition
from selkie.ops import OpKind as K

FACTS = SemanticPrecondition()
D = rs.DemandState


def test_congruence_closure_rollback_and_projections():
    dag = rs.TemplateChoiceDAG()
    x, y = (dag.add(rs.ENode(name, ())) for name in ("x", "y"))
    a, b = (dag.add(rs.ENode("pair", (v, v))) for v in (x, y))
    ax, bx = (dag.project(v, 0) for v in (a, b))
    ay, by = (dag.project(v, 1) for v in (a, b))
    assert ax != ay and dag.project(a, 0) == ax
    dag.union(y, x)
    assert dag.find(b) == a == dag.add(rs.ENode("pair", (y, x)))
    assert dag.find(bx) == ax and dag.find(by) == ay
    assert dag.classes[a].users == {ax, ay}
    assert dag.classes[x].users == {a}
    before = dag.classes
    for left, right in ((a, x), (by, y), (ax, ay)):
        with pytest.raises(VerificationError):
            dag.union(left, right)
        assert dag.classes == before
    with pytest.raises(VerificationError):
        dag.add(rs.ENode("future", (len(before),)))
    with pytest.raises(VerificationError, match="contextual"):
        dag.union(x, y, contextual=True)
    token = dag.add(rs.ENode("commit", (), effect_key="write"))
    with pytest.raises(VerificationError, match="effect"):
        dag.union(token, x)
    assert len({dag.add(rs.ENode("constant", (), (("v", v),))) for v in (0., -0., 0, False)}) == 4


def test_hard_limits_and_incumbent():
    with pytest.raises(VerificationError):
        rs.TemplateChoiceDAG(max_rounds=5)
    dag = rs.TemplateChoiceDAG()
    for _ in range(4):
        dag.next_round()
    with pytest.raises(VerificationError):
        dag.next_round()
    for i in range(256):
        dag.add(rs.ENode(str(i), ()))
    with pytest.raises(VerificationError, match="node"):
        dag.add(rs.ENode("extra", ()))
    incumbent = rs.Realization(("a", "b"), FACTS)
    dag = rs.TemplateChoiceDAG()
    dag.add_realization(incumbent)
    with pytest.raises(VerificationError):
        dag.add_realization(replace(incumbent, outputs=("b", "a")))
    for i in range(63):
        dag.add_realization(replace(incumbent, label=str(i)))
    with pytest.raises(VerificationError, match="realization"):
        dag.add_realization(incumbent)
    assert dag.incumbent is incumbent and len(dag.realizations) == 64
    dag = rs.TemplateChoiceDAG()
    for _ in range(512):
        dag.add(rs.ENode("same", ()))
    with pytest.raises(VerificationError, match="proposal"):
        dag.add(rs.ENode("same", ()))


@pytest.mark.parametrize("rule,guards", [
    ("dot", dict(fidelity=FidelityTier.REAL_EXACT_BOUNDED_FP)),
    ("dot", dict(fidelity=FidelityTier.ARGMAX_EXACT)), ("add", dict(envelope=1e-20)),
    ("norm", dict(acc_dtype="bf16")), ("blend", {}), ("mix", dict(sticky_round=1)),
    *(("gamma_fold", {**dict(gain_group_constant=True, gain_power_of_two=True), **kw})
      for kw in (dict(group_size=2), dict(group_size=0), dict(codec="mxfp8"),
                 dict(scale_dtype="e8m0"), dict(gain_power_of_two=False), dict(gain_group_constant=False))),
    *(("reassoc", dict(crosses=b)) for b in ("tanh", "softmax", "inverse_rms")),
])
def test_precision_rejection(rule, guards):
    dag = rs.TemplateChoiceDAG()
    with pytest.raises(VerificationError):
        dag.add_realization(rs.Realization(("x",), FACTS, label=rule), **guards)
    assert dag.incumbent is None


def test_exact_guards_and_context():
    facts = SemanticPrecondition(rounding_guards=frozenset(("round",)), divisibility=(("k", 16),))
    with pytest.raises(VerificationError):
        rs.Realization(("x",), None)
    with pytest.raises(VerificationError):
        rs.TemplateChoiceDAG().add_realization(rs.Realization(("x",), facts))
    rs.check_exact_witness("gamma_fold", established=facts, required=FACTS,
                           gain_group_constant=True, gain_power_of_two=True, group_size=1)
    dag = rs.TemplateChoiceDAG(established=facts)
    w = PrefusionRewrite("w", "mix", ("op",), ("x",), sticky_round=True, precondition=facts)
    for invalid in (replace(w, acc_dtype="bf16"), replace(w, sticky_round=False),
                    replace(w, fidelity=FidelityTier.REAL_EXACT_BOUNDED_FP)):
        with pytest.raises(VerificationError):
            dag.add_realization(rs.Realization(("x",), FACTS, invalid))
    dag.add_realization(rs.Realization(("x",), facts, w, cost_us=3, label="source"))
    dag.add_realization(rs.Realization(("x",), facts, w, cost_us=1, label="view"))
    dag.add_realization(rs.Realization(("x",), facts, w, cost_us=1, label="tie"))
    calls = []

    def graph(choice):
        calls.append(choice.label)
        return {"x": (choice.label,)}

    best, live = dag.select(graph, {"x": 1})
    assert calls == ["source", "view", "tie"] and best.label == "view"
    assert live == {"x": D(1), "view": D(1)}


def test_monotone_components():
    closed = {d: rs.component_closure(d) for d in product(range(4), repeat=3)}
    assert closed[(1, 0, 2)] == (1, 1, 2)
    assert rs.component_closure((1, 0, 2), locked_vocab=128) == (3, 3, 3)
    pairs = [(a, b) for a, b in product(range(4), repeat=2) if a & b == a]
    failures = count = 0
    for row in product(pairs, repeat=3):
        a, b = zip(*row)
        failures += any(x & ~y for x, y in zip(closed[a], closed[b]))
        count += 1
    assert (failures, count) == (0, 729)
    print(f"Demand closure failures {failures}/{count}")


def test_abstract_lattice_fixed_point():
    top = D(15, 7, 3, 31)
    graph = {"root": ("a", "b"), "b": ("x",), "a": ("x",), "x": ("unknown",)}
    kwargs = dict(checks={"root": D(1, 1, 0, 1)}, scores={"a": D(2, 4, 0, 2)},
                  diagnostics={"b": D(4, 0, 1, 4)}, aliases={"b": D(1, 2, 0, 8)},
                  commits={"x": D(0, 0, 0, 16)}, full=top,
                  support={("x", "unknown"): None, ("a", "x"): D(15, 3, 3, 31)})
    result = rs.propagate_demand_lattice(graph, **kwargs)
    assert result["x"] == D(7, 3, 1, 31) and result["unknown"] == top
    assert rs.propagate_demand_lattice(graph, result, **kwargs) == result
    assert rs.propagate_demand_lattice(graph, max_rounds=1, **kwargs) == result
    with pytest.raises(VerificationError):
        D(-1)
    with pytest.raises(VerificationError):
        rs.propagate_demand_lattice({"x": ("y",), "y": ("x",)})
    with pytest.raises(VerificationError):
        rs.propagate_demand_lattice(graph, max_rounds=5)


def test_ssa_closure_before_transfer():
    c = ObservableContract("prefill_chunk", 3, channel_align=64, finite_scope="declared",
                           safety=(("a", 1),), diagnostics=(("c", 4),))
    outputs = tuple(TensorSpec(x, "bf16", (1, 3, w)) for x, w in zip("abc", (32, 32, 64)))
    op = OpNode("proj", K.Linear, ("x",), outputs, ("w",),
                attrs=(("segments", (32, 32, 64)), ("codec", "bf16")))
    previous = OpNode("prev", K.RMSNorm, ("input",), (replace(outputs[0], name="x"),))
    live = rs.propagate_demand_lattice((previous, op), contract=c,
                                        weights={"w": WeightSpec("w", (128, 64), "bf16")})
    assert [live[x].row_mask for x in "abc"] == [1, 1, 4]
    assert live["input"] == live["x"] == D(5)
    assert rs.propagate_demand_lattice((op,), contract=c)["x"] == D(c.all)
    with pytest.raises(VerificationError):
        rs.propagate_demand_lattice((op, previous), contract=c)


def test_commit_ports_and_full_decoder_demand():
    commit = OpNode("commit", K.TreeVerifyCommit, ("score", "x", "a", "b", "pos", "journal"),
                    (TensorSpec("output", "i32", (1, 3)),))
    c = ObservableContract("prefill_chunk", 3, finite_scope="declared")
    live = rs.propagate_demand_lattice((commit,), commits={"journal": 4}, contract=c)
    assert live["journal"] == live["pos"] == D(4)
    model = sk.llama3_8b(layers=1)
    c = ObservableContract("prefill_for_decode", 8, finite_scope="declared")
    cert = specialize_causal_slice(model, c).certificate
    weights = {w.name: w for pack in model.weight_packs for w in pack.weights}
    live = rs.propagate_demand_lattice(model.ops, contract=c, weights=weights)
    assert all(live[name].row_mask == mask for name, mask in cert.rows)


def test_exhaustive_shared_producer():
    misses = tree_misses = count = 0
    for k, w, r, m in product(range(2, 7), range(1, 13), range(1, 7), range(1, 10)):
        options = [o for i in range(k) for o in (cost.ConsumerOption(str(i), "own", m),
                   cost.ConsumerOption(str(i), "read", r, frozenset({"p"})))]
        active, chosen, total, method = rs.extract_shared_producers({"p": w}, options)
        expected = min(k * m, w + k * r)
        assert method == "exact" and bool(active) == ("read" in chosen.values())
        misses += total != expected
        tree_misses += cost.solve_shared_producer_tree_baseline(k, w, r, m).cost != expected
        count += 1
    assert (misses, tree_misses, count) == (0, 1028, 3240)
    print(f"Shared-producer misses {misses}/{count:,}, tree misses {tree_misses:,}")


def test_exact_heterogeneous_and_bounded_fallback(monkeypatch):
    rng = Random(41)
    for n in range(1, 9):
        prices = {str(i): rng.randrange(8) for i in range(n)}
        for _ in range(5):
            menus = [[cost.ConsumerOption(str(i), str(j), rng.randrange(10),
                      frozenset(p for p in prices if rng.randrange(3) == 0))
                      for j in range(3)] for i in range(4)]

            def charge(row):
                used = frozenset().union(*(o.producers for o in row))
                return sum(o.cost_us for o in row) + sum(prices[p] for p in used)

            options = [o for menu in menus for o in menu]
            active, chosen, total, method = rs.extract_shared_producers(prices, reversed(options))
            selected = [o for o in options if chosen[o.consumer] == o.option]
            assert active == frozenset().union(*(o.producers for o in selected))
            assert method == "exact" and total == charge(selected) == min(map(charge, product(*menus)))
    calls = []
    original = cost.select_coordinated_producers

    def spy(*args, max_passes):
        calls.append(max_passes)
        return original(*args, max_passes=max_passes)

    monkeypatch.setattr(cost, "select_coordinated_producers", spy)
    prices["8"] = 7
    assert rs.extract_shared_producers(prices, options)[3] == "coordinated"
    assert calls == [4]
    for kw in (dict(max_passes=5), dict(max_exact_vars=9)):
        with pytest.raises(VerificationError):
            rs.extract_shared_producers(prices, options, **kw)


def test_certification_and_bounded_proposals(monkeypatch):
    model = sk.llama3_8b(layers=1)
    contract = ObservableContract("prefill_for_decode", 8, finite_scope="declared")
    sliced = specialize_causal_slice(model, contract)
    base = exposure.expose_algebraic_dead_work(model, sliced)
    assert base.verified and len(base.rewrites) == 2
    a, b = base.rewrites
    unsafe = replace(a, fidelity=FidelityTier.REAL_EXACT_BOUNDED_FP, envelope=1e-3)
    monkeypatch.setattr(exposure, "propose", lambda *args, **kwargs: (unsafe, a, b, a))
    certify = exposure.certify_algebraic_exposure
    calls = []

    def checked(*args, **kwargs):
        calls.append(args[2])
        return certify(*args, **kwargs)

    monkeypatch.setattr(exposure, "certify_algebraic_exposure", checked)
    assert exposure.expose_algebraic_dead_work(model, sliced) == base
    assert len(calls) == 1 and not calls[0].verified and calls[0].rewrites == (a, b)
    assert rs.select_owner_witnesses((a, replace(b, slot=a.slot))) == (a,)
    with pytest.raises(VerificationError):
        rs.select_owner_witnesses((unsafe,))
    monkeypatch.setattr(exposure, "propose", lambda *args, **kwargs: (unsafe,) * 513)
    with pytest.raises(VerificationError, match="proposal"):
        exposure.expose_algebraic_dead_work(model, sliced)


def test_interleaved_visit_proposal_limits(monkeypatch):
    model = sk.llama3_8b(layers=2)
    contract = ObservableContract("prefill_for_decode", 8, finite_scope="declared")
    sliced = specialize_causal_slice(model, contract)
    a, b, c, d = exposure.expose_algebraic_dead_work(model, sliced).rewrites
    monkeypatch.setattr(rs, "MAX_PROPOSALS_PER_KEY", 2)
    proposals = [a, c, b, d]
    monkeypatch.setattr(exposure, "propose", lambda *args, **kwargs: iter(proposals))
    assert exposure.expose_algebraic_dead_work(model, sliced).rewrites == tuple(proposals)
    proposals.append(a)
    with pytest.raises(VerificationError, match="proposal"):
        exposure.expose_algebraic_dead_work(model, sliced)
    assert rs.select_owner_witnesses((a, replace(c, slot=a.slot)), key=lambda w: w.before_ops) == (a,)
    with pytest.raises(VerificationError, match="proposal"):
        rs.select_owner_witnesses((a, c, b, a), key=lambda w: w.before_ops)


def test_template_search_time():
    def search():
        dag = rs.TemplateChoiceDAG()
        nodes = [dag.add(rs.ENode(str(i), ())) for i in range(4)]
        for i in range(12):
            nodes.append(dag.add(rs.ENode("pair", (nodes[i], nodes[i + 1]))))
        dag.union(0, 1)
        for i in range(6):
            dag.add_realization(rs.Realization(("out",), FACTS, cost_us=6 - i))
        dag.select(lambda _: {"out": (1, 2), 1: (3,), 2: (3,)}, {"out": D(3, 1)})

    times = []
    for _ in range(31):
        start = perf_counter_ns()
        search()
        times.append((perf_counter_ns() - start) / 1e6)
    print(f"Template rewrite median {median(times):.6f} ms/key")
    assert median(times) < 5


def check_source(module, forbidden):
    source = Path(module.__file__).read_text()
    imports = tuple(name for _, name in _imports(ast.parse(source), module.__package__))
    assert not any(name == root or name.startswith(root + ".") for name in imports for root in forbidden)
    assert not re.search(r"geo[m]eter|true[-_]memory|lod_(core|eval|kernels)", source, re.I)


def test_source_hygiene():
    check_source(rs, ("selkie.algebra.timeline", "selkie.lower.algebraic_exposure"))
