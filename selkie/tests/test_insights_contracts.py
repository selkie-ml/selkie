"""Contract and selection tests for reusable compiler insights."""
import ast
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from selkie.insights_contracts import (
    CandidateOrderPrior, FieldRef, MinimaxRegretCertificate, PredicateAnd,
    PredicateCompare, PredicateNot, PredicateOr, PredicatedDominancePruner,
    RobustInsightBank, ScaledFieldRef, predicate_from_dict,
)


ROOT = Path(__file__).resolve().parents[2]
DIGEST = hashlib.sha256(b"illustrative calibration").hexdigest()
MLA = CandidateOrderPrior("absorb", "mla", ("weight_absorption", "explicit_kv"),
                          DIGEST, expected_gain_ratio=1.2)
DEQUANT = CandidateOrderPrior("branchless", "proven_finite_dequant",
                              ("branchless", "checked"), "sha256:" + DIGEST)
STREAM = PredicatedDominancePruner(
    "cdna3_cache", "stream_nt", "cached",
    PredicateAnd((
        PredicateCompare(">=", FieldRef("r_intra"), 2),
        PredicateCompare("<=", FieldRef("working_set_bytes"), ScaledFieldRef("mall_bytes", 0.8)),
    )), 0.05, DIGEST,
)
FP8 = MinimaxRegretCertificate(
    "fp8_bounds", "fp8_minmax", "activation_shift", ("outliers", "long_context"),
    0.03, 0.2, "distribution_bounded", True, "K=0", DIGEST,
)
BANK = RobustInsightBank(priors=(MLA, DEQUANT), pruners=(STREAM,), certificates=(FP8,))
HOT = {"batch_size": 64, "r_intra": 2, "working_set_bytes": 80, "mall_bytes": 100}


def test_stdlib_imports():
    tree = ast.parse((ROOT / "selkie/insights_contracts.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in sys.stdlib_module_names
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module.split(".")[0] in sys.stdlib_module_names


def test_isolated_module_import_without_site_packages():
    # Use a package path without executing the NumPy-dependent initializer.
    subprocess.run([sys.executable, "-BS", "-c", """
import sys, types
package = types.ModuleType("selkie")
package.__path__ = ["selkie"]
sys.modules["selkie"] = package
import selkie.insights_contracts
assert not {"numpy", "torch", "mlx", "jax"}.intersection(sys.modules)
"""], cwd=ROOT, check=True)


def test_package_import_adds_no_backend_modules():
    subprocess.run([sys.executable, "-B", "-c", """
import sys, selkie
before = set(sys.modules)
import selkie.insights_contracts
added = set(sys.modules) - before
assert not {"numpy", "torch", "mlx", "jax"}.intersection(k.split(".")[0] for k in added)
"""], cwd=ROOT, check=True)


def test_seed_round_trip():
    raw = BANK.to_json()
    assert json.loads(raw)["schema"] == "selkie.insights.v1"
    assert RobustInsightBank.from_json(raw) == BANK
    assert RobustInsightBank.from_dict(BANK.to_dict()) == BANK
    assert RobustInsightBank.from_json(RobustInsightBank().to_json()) == RobustInsightBank()
    with pytest.raises(FrozenInstanceError):
        BANK.priors = ()


def test_canonical_order_and_digest():
    bank = replace(BANK, pruners=(STREAM, replace(STREAM, pruner_id="a")),
                   certificates=(FP8, replace(FP8, cert_id="α")))
    other = RobustInsightBank(priors=bank.priors[::-1], pruners=bank.pruners[::-1],
                              certificates=bank.certificates[::-1])
    data = bank.to_dict()
    assert [p["pruner_id"] for p in data["pruners"]] == ["a", "cdna3_cache"]
    assert data["priors"][0]["ranked_candidates"] == list(MLA.ranked_candidates)
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    assert raw == bank.to_json() == other.to_json()
    assert bank.canonical_digest() == other.canonical_digest() == hashlib.sha256(raw.encode()).hexdigest()


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity", "1e999", "true", "null"])
def test_invalid_json_number(bad):
    with pytest.raises(ValueError):
        RobustInsightBank.from_json(BANK.to_json().replace("0.05", bad))


@pytest.mark.parametrize("raw", [
    "[]", "null", "1", "{}", BANK.to_json().replace('"op":"and"', '"op":"or","op":"and"'),
    BANK.to_json().replace('"schema":', '"schema":"other","schema":'),
])
def test_invalid_json(raw):
    with pytest.raises(ValueError):
        RobustInsightBank.from_json(raw)


@pytest.mark.parametrize("group", ["priors", "pruners", "certificates"])
def test_strict_groups(group):
    data = BANK.to_dict()
    entries = data[group]
    for invalid in (None, {}, tuple(entries), [*entries, entries[0]], [None],
                    [dict(entries[0], extra=True)], [{}]):
        with pytest.raises(ValueError):
            RobustInsightBank.from_dict({**data, group: invalid})
    with pytest.raises(ValueError):
        replace(BANK, **{group: entries})


@pytest.mark.parametrize("change", [
    {"schema": "selkie.insights.v2"}, {"extra": 1},
    {"priors": [dict(BANK.to_dict()["priors"][0], non_binding=1)]},
    {"certificates": [dict(BANK.to_dict()["certificates"][0], requires_lcb_rollback=1)]},
])
def test_strict_bank(change):
    with pytest.raises(ValueError):
        RobustInsightBank.from_dict({**BANK.to_dict(), **change})


@pytest.mark.parametrize("op,right", [
    ("<=", 3), ("<", 4), (">=", 3.0), (">", 2), ("==", 3), ("in", (2, 3)),
])
def test_operators(op, right):
    expr = PredicateCompare(op, FieldRef("x"), right)
    assert expr.evaluate({"x": 3})
    assert predicate_from_dict(json.loads(json.dumps(expr.to_dict()))) == expr


@pytest.mark.parametrize("context", [
    {}, {"x": None}, {"x": float("nan")}, {"x": float("inf")}, {"x": True},
    {"x": "3"}, {"x": []}, {"x": {}},
])
def test_unknown_under_negation(context):
    expr = PredicateCompare("<", FieldRef("x"), 3)
    for term in (expr, PredicateNot(expr)):
        assert term.evaluate_three_valued(context) is None
        assert term.evaluate(context) is False


def test_incompatible_operands():
    for expr in (PredicateCompare("==", 1, True), PredicateCompare("<", "a", "b"),
                 PredicateCompare("in", False, (0, 1)), PredicateCompare("in", "a", "abc"),
                 PredicateCompare(">", ScaledFieldRef("n", 2.0), 0)):
        assert expr.evaluate_three_valued({"n": 1e308}) is None
    assert PredicateCompare("==", True, True).evaluate({})


@pytest.mark.parametrize("x", [True, False, None])
@pytest.mark.parametrize("y", [True, False, None])
def test_kleene_logic(x, y):
    context = {"x": x, "y": y}
    terms = tuple(PredicateCompare("==", FieldRef(k), True) for k in context)
    both, either = PredicateAnd(terms), PredicateOr(terms)
    expected_and = False if False in (x, y) else None if None in (x, y) else True
    expected_or = True if True in (x, y) else None if None in (x, y) else False
    assert both.evaluate_three_valued(context) is expected_and
    assert either.evaluate_three_valued(context) is expected_or
    expr = PredicateNot(PredicateOr((both, either)))
    assert predicate_from_dict(expr.to_dict()) == expr
    assert expr.evaluate(context) is (x is False and y is False)


@pytest.mark.parametrize("data", [
    {"op": "and", "terms": []}, {"op": "or", "terms": [True]}, {"op": "not"},
    {"op": "!=", "left": 1, "right": 2}, {"op": "<", "left": 1, "right": 2, "extra": 3},
    *({"op": "==", "left": value, "right": 1} for value in (
        {"field": ""}, {"field": "x", "scale": True}, {"field": "x", "extra": 0},
        {"field": "x", "scale": float("inf")}, [float("nan")], None, [[1]],
    )),
])
def test_invalid_predicates(data):
    with pytest.raises(ValueError):
        predicate_from_dict(data)


@pytest.mark.parametrize("entry,changes", [
    (MLA, {"prior_id": " x"}), (MLA, {"motif_key": ""}),
    (MLA, {"ranked_candidates": ()}), (MLA, {"ranked_candidates": ("a", "a")}),
    (MLA, {"ranked_candidates": ["a"]}), (MLA, {"non_binding": False}),
    (MLA, {"always_retain_canonical_rho0": 1}), (MLA, {"expected_gain_ratio": 0}),
    (MLA, {"expected_gain_ratio": True}), (MLA, {"expected_gain_ratio": float("nan")}),
    (STREAM, {"margin_delta": 0}), (STREAM, {"margin_delta": -1}),
    (STREAM, {"fail_open_on_unknown": 1}), (STREAM, {"fail_open_on_unknown": False}),
    (STREAM, {"predicate": True}), (STREAM, {"dominating_candidate": "stream_nt"}),
    (FP8, {"requires_lcb_rollback": False}), (FP8, {"requires_lcb_rollback": 1}),
    (FP8, {"stress_slices": ()}), (FP8, {"stress_slices": ("x", "x")}),
    (FP8, {"stress_slices": ("",)}), (FP8, {"downside_class": "unknown"}),
    (FP8, {"online_escape_mode": " "}), (FP8, {"max_latency_regret": -0.1}),
    (FP8, {"max_kl_mbpb": float("inf")}), (FP8, {"max_latency_regret": False}),
])
def test_invalid_entries(entry, changes):
    with pytest.raises(ValueError):
        replace(entry, **changes)


@pytest.mark.parametrize("digest", ["", "abc", DIGEST.upper(), DIGEST + "\n", "md5:" + DIGEST])
def test_digest_validation(digest):
    for entry in (MLA, STREAM, FP8):
        with pytest.raises(ValueError):
            replace(entry, provenance_digest=digest)


def test_prior_order_and_retention():
    first = replace(MLA, prior_id="a", ranked_candidates=("absent", "a"))
    best = replace(MLA, prior_id="z", ranked_candidates=("z",), expected_gain_ratio=2)
    bank = replace(BANK, priors=(*BANK.priors, first, best))
    pool = ("other", "a", "explicit_kv", "a", "branchless", "z")
    assert bank.evaluate_priors("mla", pool, "base") == (
        "z", "a", "explicit_kv", "other", "branchless", "base")
    assert bank.evaluate_priors("unknown", ("base", "x"), "base") == ("base", "x")
    assert bank.evaluate_priors("mla", (), "base") == ("base",)


@pytest.mark.parametrize("context,pruned", [
    (HOT, True), (dict(HOT, batch_size=1, r_intra=1), False),
    (dict(HOT, working_set_bytes=81), False), (dict(HOT, mall_bytes=None), False),
    ({k: v for k, v in HOT.items() if k != "mall_bytes"}, False),
])
def test_cdna3_cache(context, pruned):
    pool = ("stream_nt", "cached")
    expected = ("cached", "base") if pruned else (*pool, "base")
    assert BANK.evaluate_pruners(context, pool, "base") == expected


def test_absent_witness_and_protected_baseline():
    assert BANK.evaluate_pruners(HOT, ("stream_nt",), "base") == ("stream_nt", "base")
    assert BANK.evaluate_pruners(HOT, ("stream_nt",), "cached") == ("stream_nt", "cached")
    assert BANK.evaluate_pruners(HOT, ("stream_nt", "cached"), "stream_nt") == ("stream_nt", "cached")


def test_cycle_and_external_witness():
    def edge(a, b):
        return replace(STREAM, pruner_id=a + b, dominated_candidate=a, dominating_candidate=b)

    cycle = (edge("a", "b"), edge("b", "c"), edge("c", "a"), edge("d", "a"))
    pool = ("a", "b", "c", "d", "e")
    bank = RobustInsightBank(pruners=cycle)
    assert bank.evaluate_pruners(HOT, pool, "base") == ("a", "b", "c", "e", "base")
    bank = replace(bank, pruners=(*cycle, edge("b", "e")))
    assert bank.evaluate_pruners(HOT, pool, "base") == ("e", "base")


def test_budget_and_rollback():
    hard = replace(FP8, cert_id="hard", downside_class="structural_hard",
                   requires_lcb_rollback=False, online_escape_mode=None, max_latency_regret=0.04)
    pool = ("fp8_minmax", "uncertified")
    budget = BANK.filter_by_robustness_budget
    assert budget(pool, 0.03, 0.2, "base") == (*pool, "base")
    assert budget(pool, 0.02, 0.2, "base") == ("uncertified", "base")
    assert budget(pool, 0.03, 0.1, "base") == ("uncertified", "base")
    assert budget(pool, 0, 0, "fp8_minmax") == pool
    assert budget((), 0, 0, "fp8_minmax") == ("fp8_minmax",)
    bank = replace(BANK, certificates=(hard, FP8))
    assert bank.filter_by_robustness_budget(pool, 0.03, 0.2, "base") == ("uncertified", "base")


@pytest.mark.parametrize("bad", [-1, True, float("nan"), float("inf"), "0"])
def test_invalid_budgets(bad):
    for limits in ((bad, 0), (0, bad)):
        with pytest.raises(ValueError):
            BANK.filter_by_robustness_budget((), *limits, "base")
