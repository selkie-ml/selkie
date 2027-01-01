"""Portable Wave 53 ABI, proof replay, epsilon calculus and accounting gates."""
import ast
from dataclasses import FrozenInstanceError, replace
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from functools import cache
from hashlib import sha256
import json
from math import ceil, comb, nextafter, inf
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import pytest

from selkie import epsilon as eps, models, proof_kernel as kernel, w53_api as api
from selkie.algebra.fidelity import Fidelity, compose_real_exact_bounds, compose_sequential, join_parallel
from selkie.algebra.layout import Layout, LayoutView, PlaneLayout, Shape, Stride, _disjoint_fields, disjoint_bit_ranges
from selkie.algebraic_proof import (
    EliminationPolicy, RewriteCertificate, check_codec_gamma_legality, check_qk_norm_rope_commutation,
    compute_numcheck_digest, digest_payload, verify_certificate_integrity, verify_proof_binding,
)
from selkie.contracts import VerificationError
from selkie.dsl import ObservableContract
from selkie.lower.algebraic_elim import plan_algebraic_elimination
from selkie.lower.causal_slice import specialize_causal_slice
from selkie.lower.io_floor import remat_knapsack_io_floor, revolve_min_fwd_steps, revolve_min_repetitions
from selkie.w53_api import ALL_SAFETY_MASK as ALL, Cert, ErrorMode as Mode, Proof, SafetyMask, Step, Term

ZERO = Q(0)
SMALL = Q(1, 100)
BASE = Cert("x", "y", SMALL, ZERO, Mode.ABS, False, ALL)
DIGESTS = tuple(sha256(s).digest() for s in (b"source", b"replacement", b"contract", b"f32"))
SAFE = (("safety", int(ALL)),)
CONDITIONED = SAFE + (("cond", Q(1)),)


def test_portable_abi():
    assert len(SafetyMask) == 9 and int(ALL) == 511 and ALL == api.REQUIRED_SAFETY_MASK
    with pytest.raises(ValueError):
        replace(BASE, safety=ALL | SafetyMask(512))
    assert api.ABI_VERSION == "w53.a0.v1" and api.ProofStep is Step
    assert api.abi_digest().hex() == "2ca4813f85ecff273ea89cf4fb1f2fc97a14b69de868ef5ee919efcfdc282f0f"
    assert api.OpAlgebraicSignature("dot", "semiring").lipschitz_tag == "unknown"
    point = api.ShapeSpecializationPoint("tile", (api.ExtentBound("n", 1, 16),))
    with pytest.raises(FrozenInstanceError):
        point.name = "other"
    for lo, hi in ((-1, 2), (3, 2), (True, None)):
        with pytest.raises(ValueError):
            api.ExtentBound("s", lo, hi)
    for kwargs in (dict(b=1), dict(b=-SMALL), dict(delta=0), dict(delta=Q(2)), dict(delta=-SMALL),
                   dict(mode="ABS"), dict(exact=1), dict(exact=True), dict(safety=511),
                   dict(cost_ps=True), dict(cost_ps=-1), dict(b=ZERO, delta=SMALL, exact=True)):
        with pytest.raises(ValueError):
            replace(BASE, **kwargs)
    assert len(Path(kernel.__file__).read_text().splitlines()) <= 465
    for module in (api, kernel, eps):
        tree = ast.parse(Path(module.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(n.name.split(".")[0] in sys.stdlib_module_names for n in node.names)
            if isinstance(node, ast.ImportFrom):
                assert (not node.level and node.module.split(".")[0] in sys.stdlib_module_names
                        or module is not api and node.level == 1 and node.module == "w53_api"
                        or module is eps and node.level == 1 and node.module == "proof_kernel")


def term(op, args=(), *, projection="", **attrs):
    return Term(op, tuple(attrs.items()), args, "f32", "pure", projection, "f32")


def step(tag, l, r, deps=(), **payload):
    return Step(tag, l, r, deps, json.dumps(payload).encode())


def proof(terms, steps, facts=SAFE, roots=None):
    last = steps[-1]
    return Proof(1, tuple(terms), tuple(steps), roots or ((last.lhs, last.rhs),), *DIGESTS, facts)


def inverse():
    terms = (term("x"), term("permute", (0,), perm=(1, 2, 0), frame="A"),
             term("permute", (1,), perm=(2, 0, 1), frame="A"), term("sin", (2,)), term("sin", (0,)))
    return proof(terms, [step("RULE", 2, 0, name="E.inverse_pair")])


def extend(p, *steps):
    return proof(p.terms, p.steps + steps, p.facts)


def test_bit_rules_roots_and_goal():
    p = extend(inverse(), step("SYM", 0, 2, (0,)), step("TRANS", 2, 2, (0, 1)),
               step("REFL", 0, 0), step("CONG", 3, 4, (0,)))
    assert kernel.replay_proof(p, require_safety=ALL) == api.Bound("BIT", ZERO, ZERO, 0, ALL)
    assert kernel.make_proof_digest(p) != kernel.make_proof_digest(inverse())
    assert kernel.compute_live_env_digest(b"f32") == DIGESTS[-1]
    assert kernel.compute_live_env_digest({"a": 1, "b": 2}) == kernel.compute_live_env_digest({"b": 2, "a": 1})
    ops = tuple(api.Op(t.op, t.args, json.dumps(dict(t.attrs)).encode(), b"f32", b"pure") for t in p.terms)
    goal = api.Goal(ops, (3,), (4,), b"contract", b"f32", b'{"safety":511}')
    replay = kernel.ProofKernel().replay
    assert replay(goal, p.steps).mode == "BIT"
    assert replay(replace(goal, dst=(3,)), p.steps) is None
    assert replay(replace(goal, env=b"unsupported"), p.steps) is None
    assert replay(replace(goal, facts=b'{"safety":511,"safety":1}'), p.steps) is None
    assert replay(goal, p) is None
    src, dst = (sha256(repr((p.terms, ids, p.facts)).encode()).digest() for ids in (goal.src, goal.dst))
    assert replay(goal, replace(p, source_digest=src, replacement_digest=dst)).mode == "BIT"


@pytest.mark.parametrize("outer,inner,escape", [
    ("interval:-2:3", "interval:-1:1", "interval:0:2"),
    ("mask:0xf", "mask:3", "mask:5"), ("set:a,b", "a", "b"),
])
def test_restriction_never_escapes(outer, inner, escape):
    p = extend(inverse(), step("RESTRICT", 2, 0, (0,), domain=outer),
               step("RESTRICT", 2, 0, (1,), domain=inner))
    assert kernel.replay_proof(p).domain == inner
    for domain in (escape, "TOP", "???"):
        assert kernel.replay_proof(extend(p, step("RESTRICT", 2, 0, (2,), domain=domain))) is None
    assert kernel.replay_proof(extend(p, step("CONG", 3, 4, (2,)))) is None
    assert kernel.replay_proof(extend(p, step("SYM", 0, 2, (2,)), step("CONG", 4, 3, (3,)))) is None


def test_masked_dot_and_directed_relation():
    terms = (term("x"), term("vjp"), term("dot", (0, 1), length=8),
             term("masked_dot", (0, 1), length=8, mask=15), term("id", (2,)), term("id", (3,)))
    rule = step("RULE", 2, 3, name="F.masked_dot", mask=15, bound="1/10000")
    p = proof(terms, [rule], CONDITIONED + (("support", 7), ("finite_vjp", True)))
    assert kernel.replay_proof(p).rel == Q(1, 10000)
    assert kernel.replay_proof(replace(p, facts=p.facts[2:])) is None
    for facts in ((), (("support", 16), ("finite_vjp", True)), (("support", 7), ("finite_vjp", False))):
        assert kernel.replay_proof(replace(p, facts=CONDITIONED + facts)) is None
    assert kernel.replay_proof(replace(p, facts=(("cond", 1000), *p.facts[2:]))) is None
    for s in (step("SYM", 3, 2, (0,)), step("CONG", 4, 5, (0,)),
              step("RULE", 2, 3, name="F.masked_dot", mask=15, bound="1/9999999999")):
        assert kernel.replay_proof(extend(p, s)) is None
    tail = (32768, 16384, 2)
    large = terms[:2] + (term("dot", (0, 1), length=65536),
                         term("masked_dot", (0, 1), length=65536, mask=tail))
    repeated = proof(large, [step("RULE", 2, 3, name="F.masked_dot", mask=tail, bound="1/50")],
                     CONDITIONED + (("support", tail), ("finite_vjp", True)))
    assert kernel.replay_proof(repeated).rel == Q(1, 50)
    assert kernel.replay_proof(replace(repeated, facts=p.facts)) is None


@pytest.mark.parametrize("name", ["A.chain", "A.mla"])
def test_reassociation(name):
    mla = name == "A.mla"
    op = "contract" if mla else "matmul"
    kw = dict(head=1, projection="QK") if mla else {}
    terms = (term("a", shape=(2, 3), **kw), term("b", shape=(3, 4), **kw),
             term("c", shape=(4, 5), **kw), term(op, (0, 1), shape=(2, 4), **kw),
             term(op, (1, 2), shape=(3, 5), **kw), term(op, (3, 2), shape=(2, 5), **kw),
             term(op, (0, 4), shape=(2, 5), **kw))
    p = proof(terms, [step("RULE", 5, 6, name=name, bound="1/1000", **kw)], CONDITIONED)
    assert kernel.replay_proof(p).mode == "BOUND"
    assert kernel.replay_proof(replace(p, facts=SAFE)) is None
    assert kernel.replay_proof(replace(p, facts=SAFE + (("cond", 10**6),))) is None
    for bad in (term("b", shape=(2, 4), **kw), term("b", shape=(3, 5), **kw)):
        assert kernel.replay_proof(replace(p, terms=(terms[0], bad, *terms[2:]))) is None
    assert kernel.replay_proof(replace(p, terms=terms[:-1] + (replace(terms[-1], args=(1, 4)),))) is None
    if mla:
        assert kernel.replay_proof(replace(p, steps=(step("RULE", 5, 6, name=name, bound=1,
                                                        head=2, projection="QK"),))) is None
    assert kernel.replay_proof(extend(p, step("RULE", 5, 6, name=name, bound=0, **kw))) is None


def test_diagonal_and_range():
    terms = (term("x"), term("scale", (0,), gain=Q(1, 2)), term("scale", (1,), gain=2))
    p = proof(terms, [step("RULE", 2, 0, name="E.diagonal")],
              SAFE + (("finite", True), ("exponents", (-125, 127))))
    assert kernel.replay_proof(p).mode == "BIT"
    assert kernel.replay_proof(replace(p, facts=p.facts[:-1] + (("exponents", (-126, 0)),))) is None
    for gain in (0, 3, Q(2, 3)):
        altered = terms[:1] + (term("scale", (0,), gain=gain), terms[2])
        assert kernel.replay_proof(replace(p, terms=altered)) is None


def test_wire_precision_is_explicit():
    def replay(typ, env=b""):
        ops = (api.Op("x", (), b"{}", typ, b"pure"),
               api.Op("scale", (0,), b'{"gain":2}', typ, b"pure"),
               api.Op("scale", (1,), b'{"gain":"1/2"}', typ, b"pure"))
        goal = api.Goal(ops, (2,), (0,), b"", env, b'{"finite":true,"exponents":[15,15]}')
        return kernel.ProofKernel().replay(goal, (step("RULE", 2, 0, name="E.diagonal"),))
    for typ in (b"fp16", b"f16", b"unknown", b""):
        assert replay(typ) is None
    for typ in (b"f32", b"fp32", b"fp64", b"f64", b"bf16"):
        assert replay(typ).mode == "BIT"
    assert replay(b"f32", b"other") is None
    assert replay(b"tensor", b"fp16") is None


def arithmetic():
    terms = (term("x"), term("y"), term("sum", (0, 1)), term("round", (2,), rounds=1),
             term("reduce", (0, 1), size=2, padding="-0.0", assoc="tree"))
    return proof(terms, [step("ROUND", 2, 3, bits=24, rounds=1, bound="1/16777216"),
                         step("REDUCE", 2, 4, assoc="tree", padding="-0.0", rounds=1, bound="1/16777215"),
                         step("BOUND", 3, 4, (0, 1), bound="1/8000000", ulp=5)],
                 CONDITIONED + (("normal", True),))


def test_round_reduce_and_common_ideal():
    p = arithmetic()
    assert kernel.replay_proof(p, require_safety=ALL).rel == Q(1, 8000000)
    assert kernel.replay_proof(replace(p, facts=p.facts[1:]), require_safety=ALL) is None
    for s in p.steps[:2]:
        for cond in (None, True, Q(1, 2), 2):
            facts = (("normal", True),) + (() if cond is None else (("cond", cond),))
            assert kernel.replay_proof(proof(p.terms, [s], facts)) is None
    for i, change in ((0, dict(rounds=2)), (0, dict(bits=53)), (0, dict(bound="1/16777217")),
                      (1, dict(padding="0.0")), (1, dict(rounds=2)), (1, dict(assoc="left")),
                      (2, dict(bound="1/8388608")), (2, dict(ulp=1))):
        steps = list(p.steps)
        steps[i] = replace(steps[i], witness=json.dumps(json.loads(steps[i].witness) | change).encode())
        assert kernel.replay_proof(replace(p, steps=tuple(steps))) is None
    assert kernel.replay_proof(replace(p, steps=p.steps[:2]+(step("BOUND", 3, 4, (1, 0), bound=1),))) is None


def test_cancellation_requires_condition_and_ulp_budget():
    n = 2**25
    # A=(1,1), B=((n,1),(2-n,2)), C=(1,1)^T. Absolute products sum to 2n+1.
    chain = (term("a", shape=(1, 2), data=(1, 1)), term("b", shape=(2, 2), data=(n, 1, 2-n, 2)),
             term("c", shape=(2, 1), data=(1, 1)), term("matmul", (0, 1), shape=(1, 2)),
             term("matmul", (1, 2), shape=(2, 1)), term("matmul", (3, 2), shape=(1, 1)),
             term("matmul", (0, 4), shape=(1, 1)))
    reduction = tuple(term("scalar", value=v) for v in (n, 1, 2-n)) + (
        term("sum", (0, 1, 2)), term("reduce", (0, 1, 2), size=3, padding="-0.0", assoc="left"))
    for terms, tag, params, cond in (
            (chain, "RULE", dict(name="A.chain"), Q(2*n+1, 5)),
            (reduction, "REDUCE", dict(rounds=2, assoc="left", padding="-0.0"), Q(2*n-1, 3))):
        def check(factor, **kwargs):
            s = step(tag, len(terms)-2, len(terms)-1, **params, **kwargs)
            return kernel.replay_proof(proof(terms, [s], (("normal", True),) + factor))
        assert check((), bound="1/1000000", ulp=1) is None
        assert check((("cond", cond),), bound="1/1000000") is None
        assert check((("cond", 1),), bound="1/1000000", ulp=1) is None
        assert check((("cond", 1),), bound="1/1000000").ulp == 34
        # Without a certified positive lower bound on |fl(lhs)|, cancellation defeats rel bounds.
        assert check((("cond", cond),), bound=20) is None
        assert check((("cond", cond), ("min_abs", Q(1, 2))), bound=20).ulp == 255 << 24


def test_directed_ideal_bound():
    p = arithmetic()
    def with_bound(s, b):
        payload = json.loads(s.witness)
        payload.pop("ulp", None)
        return replace(s, witness=json.dumps(payload | {"bound": b}).encode())
    def replay(first, total):
        return kernel.replay_proof(replace(p, steps=(with_bound(p.steps[0], first),
                                                     with_bound(p.steps[1], "1/10"),
                                                     with_bound(p.steps[2], total))))
    assert replay("1/10", "1/5") is None
    assert replay("1/10", "2/9").rel == Q(2, 9)
    assert replay("1/5", "3/8").rel == Q(3, 8)
    assert replay(1, 20) is None
    assert replay(2, 20) is None


def test_input_limits_precede_wire_decode_or_hash(monkeypatch):
    size = kernel.MAX_WITNESS_BYTES
    refs = (0,) * (kernel.MAX_REFS + 1)
    identity = step("REFL", 0, 0)
    p = proof([term("x")], [identity])
    op = api.Op("x", (), b"{}", b"f32", b"pure")
    goal = api.Goal((op,), (0,), (0,), b"", b"f32", b"{}")
    assert kernel.ProofKernel().replay(goal, (identity,)).mode == "BIT"
    def forbidden(*args):
        pytest.fail("processed over-budget input")
    for name in ("repr", "sha256", "_wire_term"):
        monkeypatch.setattr(kernel, name, forbidden, raising=False)
    for bad in (replace(goal, contract=b"x"*size), replace(goal, env=b"x"*size),
                replace(goal, facts=b"{}" + b" "*size), replace(goal, dag=(op, replace(op, args=refs))),
                replace(goal, dag=(replace(op, attrs=b"{}" + b" "*(size//2)),
                                   replace(op, effect=b"x"*(size//2))))):
        assert kernel.ProofKernel().replay(bad, (identity,)) is None
    for bad in (replace(p, terms=(term("x"), term("y", refs))),
                replace(p, facts=(("x", b"a"*size),)),
                replace(p, terms=(term("x", name="a"*(size//2)),), facts=(("y", "b"*(size//2)),))):
        assert kernel.replay_proof(bad) is None
        assert kernel.ProofKernel().replay(goal, bad) is None
        with pytest.raises(ValueError):
            kernel.make_proof_digest(bad)


def test_kernel_malformed_and_caps():
    p = inverse()
    for field in ("source_digest", "replacement_digest", "contract_digest", "env_digest"):
        for value in (b"", bytes(32), b"x"):
            assert kernel.replay_proof(replace(p, **{field: value})) is None
        assert kernel.replay_proof(p, **{"expected_" + field: b"z"*32}) is None
    for s in (step("BAD", 0, 0), step("RULE", 2, 0, name="invalid"), step("SYM", 0, 2, (1,)),
              step("REFL", -1, -1), step("CONG", 4, 3, (0,)), step("TRANS", 2, 0, (0, 0)),
              step("REFL", 0, 0, extra=1), Step("REFL", 0, 0, (), b" " * 65537),
              step("SYM", 0, 2, (0,) * (kernel.MAX_REFS + 1))):
        assert kernel.replay_proof(extend(p, s)) is None
    for bad in (replace(p, roots=((0, 2),)), replace(p, version=2),
                replace(p, terms=(p.terms[0],) * (kernel.MAX_TERMS + 1)),
                replace(p, steps=p.steps * (kernel.MAX_STEPS + 1)),
                replace(p, facts=(("q", Q(1, 1 << 4096)),))):
        assert kernel.replay_proof(bad) is None
    for bad in (replace(p.terms[1], args=(2,)), replace(p.terms[1], args=(-1,)),
                replace(p.terms[1], env="ftz"), replace(p.terms[1], projection="wrong"),
                term("permute", (0,), perm=(1, 1, 0), frame="A")):
        assert kernel.replay_proof(replace(p, terms=(p.terms[0], bad, *p.terms[2:]))) is None


def test_resource_boundaries_on_valid_derivations():
    t = term("x")
    identity = Step("REFL", 0, 0, (), b"")
    for extra in (0, 1):
        refs = (0,) * (kernel.MAX_REFS + extra)
        cases = (
            proof((t,) * (kernel.MAX_TERMS + extra), [identity]),
            proof([t], (identity,) * (kernel.MAX_STEPS + extra)),
            proof([t, term("collect", refs)], [identity, Step("CONG", 1, 1, refs, b"")]),
            proof([t], [replace(identity, witness=b"{}".ljust(kernel.MAX_WITNESS_BYTES + extra))]),
            proof([t], [identity], (("x", Q(1 << (kernel.MAX_RATIONAL_BITS - 1 + extra))),)),
        )
        for p in cases:
            assert (kernel.replay_proof(p) is None) == bool(extra)


def test_error_composition():
    a, b = BASE, replace(BASE, src="y", dst="z", delta=Q(1, 4), cost_ps=20)
    assert eps.compose_seq(a, b).b == Q(2, 100)
    assert eps.compose_seq(a, b, f1_range=(0, 1), domain_b=(-1, 2)).delta == Q(1, 4)
    assert eps.compose_seq(a, b, f1_range=(0, 1), d2_interval=(0, 1)) is None
    assert eps.compose_seq(a, b, domain_b=(-1, 2)) is None
    assert eps.compose_seq(a, replace(b, contract=b"other")) is None
    assert eps.compose_seq(a, a) is None
    ar, br = replace(a, mode=Mode.REL), replace(b, mode=Mode.REL)
    assert eps.compose_seq(ar, br).b == Q(201, 10000)
    assert eps.compose_seq(ar, br, f1_range=(-2, -1), domain_b=(-2, 0)) is None
    assert eps.compose_seq(ar, br, f1_range=(-2, -1), domain_b=(-3, 0)).cost_ps == 20
    assert eps.compose_par(ar, br).b == Q(201, 10000)
    a, b = replace(a, b=Q(3)), replace(b, b=Q(4))
    for norm, expected in (("INF", 4), ("L2", 5), ("L1", 7)):
        assert eps.compose_par(replace(a, norm=norm), replace(b, norm=norm), norm=norm).b == expected
        if norm != "INF":
            assert eps.compose_par(a, b, norm=norm) is None
            assert eps.compose_par(a, replace(b, norm=norm), norm=norm) is None
    assert eps.compose_par(a, b, norm="bad") is None
    assert eps.lift_context(a, 2, fanout=3, cross_term=SMALL).b == 18 + SMALL
    lifted = eps.lift_context(ar, 2, rel_to_abs_scale=Q(7))
    assert lifted.mode is Mode.ABS and lifted.b == 14 * SMALL
    assert eps.lift_context(ar, 1, fanout=2).b == Q(201, 10000)


def test_restricted_pullback_cannot_widen_domain():
    b = replace(BASE, src="y", dst="z", domain="interval:-1:1")
    assert eps.compose_seq(BASE, b) is None
    assert eps.compose_seq(BASE, b, f1_range=(-1, 1)) is None
    for name in ("domain_b", "d2_interval"):
        assert eps.compose_seq(BASE, b, f1_range=(0, 0), **{name: (-2, 2)}) is None
        assert eps.compose_seq(BASE, b, f1_range=(0, 0), **{name: (-1, 1)}).domain == b.domain
    assert eps.compose_seq(BASE, b, f1_range=(0, Q(99, 100))).domain == b.domain
    assert eps.compose_seq(BASE, replace(b, domain="interval:1:0"), f1_range=(0, 0)) is None
    assert eps.compose_seq(BASE, replace(b, domain="private"), f1_range=(0, 0), domain_b=(-1, 1)) is None


def test_scan_recurrence_and_fanout():
    c = replace(BASE, b=Q(1))
    for scale, expected in ((0, 1), (Q(1, 2), Q(7, 4)), (1, 3), (2, 7)):
        assert eps.lift_context(c, scale, scan_steps=3).b == expected
        assert eps.lift_context(c, scale, scan_steps=3, fanout=2, cross_term=SMALL).b == 2*expected + SMALL
        rel = eps.lift_context(replace(c, mode=Mode.REL), scale, scan_steps=3, fanout=2)
        e = Q(0)
        for _ in range(3):
            e = (1 + Q(1)) * (1 + scale * e) - 1
        assert rel.b == (1 + e)**2 - 1


def test_independence_and_sink():
    k = replace(BASE, mode=Mode.K, lineage="A")
    other = replace(k, src="y", dst="z", lineage="B")
    both = eps.compose_par(k, other)
    assert both.b == 2 * SMALL and eps.compose_par(both, k) is None
    assert eps.compose_par(k, other, independent=False) is None
    assert eps.compose_par(k, k) is None
    assert eps.compose_par(k, replace(other, lineage="")) is None
    assert eps.compose_seq(k, other, same_channel=True) is None
    assert eps.compose_seq(k, other).b == 2 * SMALL
    assert eps.lift_context(k, 1) is None
    for kw in (dict(L=2), dict(L=1, fanout=2), dict(L=1, context_reads_input=True), dict(L=1, scan_steps=2)):
        assert eps.lift_context(k, **kw, certified_postproc=True) is None
    assert eps.lift_context(k, 1, certified_postproc=True) == k
    assert eps.lift_context(k, 1, certified_postproc=True, scan_steps=3, independent_steps=True).b == 3*SMALL
    sink = eps.sink_kl_cert(BASE)
    assert eps.compose_seq(sink, replace(sink, src=sink.dst)) is None
    assert eps.sink_kl_cert(replace(BASE, mode=Mode.REL), max_logit_mag=Q(1)) == sink
    for c in (k, sink, replace(BASE, mode=Mode.REL)):
        with pytest.raises(ValueError):
            eps.sink_kl_cert(c)


@pytest.mark.parametrize("value", ["0", "1e-14", ".000001", ".01", ".125", "1", "5", "100", "500"])
def test_outward_enclosures(value):
    with localcontext() as ctx:
        ctx.prec = 110
        def dec(x):
            return Decimal(x.numerator) / x.denominator
        x = Q(value)
        for t in (x, -x):
            assert dec(eps.exp_upper(t)) >= dec(t).exp()
            assert dec(eps.expm1_upper(t)) >= dec(t).exp() - 1
            if t > -1:
                assert dec(eps.log1p_upper(t)) >= (1 + dec(t)).ln()
        assert dec(eps.sqrt_upper(x)) >= dec(x).sqrt()
        d = 2 * dec(x)
        g = (d.exp() - 1) / d if x else Decimal(1)
        sharp = g.ln() - 1 + 1/g
        upper = dec(eps.logit_err_to_kl_mbpb(x) / eps.MBPB_PER_NAT)
        assert sharp <= upper <= d*d / 8
        assert upper - sharp < Decimal("1e-40")


def test_centered_kl():
    large = eps.kl_metrics_stable([1e18, 1e18], [0, 1])
    assert large["kl_nats"] == pytest.approx(.11094407167172735, rel=1e-14)
    assert large["max_abs"] == 1e18
    assert large["kl_nats"] == eps.kl_metrics_stable([0, 0], [0, 1])["kl_nats"]
    tiny = 2.**-33
    shifted = eps.kl_metrics_stable([1., 1.+tiny], [0, 0])
    assert shifted["kl_nats"] == pytest.approx(tiny**2/8, abs=0., rel=1e-14)
    result = eps.kl_metrics_stable([0, 1e-10], [0, 0])
    assert result["kl_nats"] == pytest.approx(1.25e-21, rel=1e-14, abs=0)
    assert eps.kl_metrics_stable([0, 1], [1, 2])["kl_nats"] == 0
    assert eps.kl_metrics_stable([1000, 0], [0, 1000])["kl_nats"] == 1000
    assert eps.kl_metrics_stable([0, 1e-10, -1000], [0, 0, -1000])["kl_nats"] == result["kl_nats"]


def test_budget_dominance_and_safety():
    slow = replace(BASE, cost_ps=100, provenance="slow")
    fast = replace(BASE, b=2*SMALL, delta=SMALL, cost_ps=10, provenance="fast")
    assert eps.pareto_join([slow], [fast, replace(fast, cost_ps=11)]) == (slow, fast)
    meet, = eps.pareto_meet([slow], [fast])
    assert (meet.b, meet.delta, meet.cost_ps) == (2*SMALL, SMALL, 100)
    points = [replace(slow, b=Q(i, 1000), cost_ps=101-i, provenance=str(i)) for i in range(1, 18)]
    frontier = eps.pareto_join(points, [fast])
    assert len(frontier) <= 8 and fast in frontier
    assert len(eps.pareto_meet(frontier, points)) <= 8
    dense = [replace(BASE, b=Q(i, 10**9), cost_ps=20-i, provenance=str(i)) for i in range(1, 12)]
    merged, = eps.pareto_prune(dense)
    assert merged.b >= dense[-1].b and merged.cost_ps == 9 and merged.provenance == "11"
    assert eps.admits_plan(fast, max_b=2*SMALL, max_delta=SMALL, max_cost_ps=10)
    assert not eps.admits_plan(fast, max_b=2*SMALL, max_delta=SMALL, max_cost_ps=9)
    exact = eps.lift_exact("x", "y")
    for bit in SafetyMask:
        unsafe = replace(exact, safety=ALL ^ bit)
        assert not eps.admits_plan(unsafe, max_b=ZERO)
        assert not EliminationPolicy().admits_plan(unsafe)
    assert EliminationPolicy().admits_plan(exact)
    assert EliminationPolicy(True).admits_plan(BASE, eps.sink_kl_cert(BASE))
    assert not EliminationPolicy(True).admits_plan(BASE, eps.sink_kl_cert(BASE), max_kl_mbpb=.001)


def signed(cert):
    unsigned = replace(cert, receipt_digest=b"")
    return replace(unsigned, receipt_digest=digest_payload(unsigned))


def test_plan_requires_well_formed_bound_and_matching_sink():
    policy = EliminationPolicy(True)
    item = replace(BASE, contract=b"scope")
    sink = eps.sink_kl_cert(item)
    assert policy.admits_plan(item, sink) and policy.admits_plan(sink)
    assert not policy.admits_plan(item)
    assert not policy.admits_plan(replace(sink, norm="INF"))
    for mismatch in (dict(mode=Mode.ABS), dict(norm="INF"), dict(domain="subset"),
                     dict(contract=b"other"), dict(src="other"), dict(dst="other")):
        assert not policy.admits_plan(item, replace(sink, **mismatch))
    bounded = api.Bound("BOUND", SMALL, ZERO, 1, ALL)
    assert not policy.admits_plan(bounded, sink)
    for invalid in (dict(rel=0.), dict(rel=-SMALL), dict(kl_mbpb=0), dict(kl_mbpb=-SMALL),
                    dict(ulp=True), dict(ulp=-1), dict(safety=511), dict(safety=SafetyMask(1023))):
        assert not policy.admits_plan(replace(bounded, **invalid), sink)
    # Live proof with valid digest bindings and matched sink passes; unrelated tiny sink fails.
    p = inverse()
    p = replace(p, source_digest=kernel.live_ir_digest(p.terms, (2,), p.facts),
                replacement_digest=kernel.live_ir_digest(p.terms, (0,), p.facts),
                env_digest=kernel.compute_live_env_digest(b"f32"))
    assert policy.admits_plan(p, replace(sink, contract=p.contract_digest))
    assert not policy.admits_plan(replace(p, source_digest=b"z" * 32), replace(sink, contract=p.contract_digest))


def test_recomputed_commitment_cannot_replace_live_ports():
    p = proof([term("x")], [step("REFL", 0, 0)])
    c = signed(RewriteCertificate("exact", "E.inverse_pair", 1, 0, 0., 0, ("permutation",), True,
                                  source_digest=p.source_digest, replacement_digest=p.replacement_digest,
                                  contract_digest=p.contract_digest,
                                  witnesses=(("proof_digest", kernel.make_proof_digest(p)),)))
    verify_certificate_integrity(c, strict=True)
    with pytest.raises(VerificationError, match="port mismatch"):
        verify_proof_binding(c, p, source_digest=p.source_digest, replacement_digest=p.replacement_digest,
                             contract_digest=p.contract_digest, env_digest=p.env_digest)


def test_static_dot_is_mandatory_and_cannot_claim_zero_error():
    spec = models.training_decoder(tiny=True, max_batch=2, max_len=129)
    contract = ObservableContract("train_fwd_bwd", 128, streams=2, finite_scope="declared",
                                  labels=(1 << 128) - (1 << 64),
                                  safety=((spec.ops[0].outputs[0].name, (1 << 128) - 1),))
    policy = EliminationPolicy(True)
    plan = specialize_causal_slice(spec, contract)
    cert = plan_algebraic_elimination(spec, plan, policy=policy)[0]
    assert policy.admits(cert) and dict(cert.witnesses)["static_dot"]
    assert not EliminationPolicy(True, max_ulp=0, max_kl_mbpb=0).admits(cert)
    envelope = (("fp32_envelope", dict(cert.witnesses)["fp32_envelope"]),)
    for changes in (dict(witnesses=envelope), dict(witnesses=envelope, max_ulp=1),
                    dict(source_digest=digest_payload("unrelated")),
                    dict(witnesses=envelope + (("static_dot", ("fake", contract)),))):
        forged = replace(cert, **changes)
        forged = signed(replace(forged, numcheck_digest=compute_numcheck_digest(forged)))
        for strict in (False, True):
            with pytest.raises(VerificationError):
                verify_certificate_integrity(forged, strict=strict)
        assert not policy.admits(forged)
    bare = replace(cert, witnesses=envelope, source_digest=b"", replacement_digest=b"",
                   contract_digest=b"", receipt_digest=b"", numcheck_digest=digest_payload((0, 0.), envelope))
    assert not policy.admits(bare)


def test_integrity_and_live_binding():
    p = inverse()
    src, dst = (kernel.live_ir_digest(p.terms, ports, p.facts) for ports in ((2,), (0,)))
    p = replace(p, source_digest=src, replacement_digest=dst)
    base = RewriteCertificate("exact", "E.inverse_pair", 1, 0, 0., 0, ("permutation",), True)
    verify_certificate_integrity(base)
    with pytest.raises(VerificationError):
        verify_certificate_integrity(base, strict=True)
    with pytest.raises(VerificationError):
        verify_certificate_integrity(signed(replace(base, source_digest=DIGESTS[0])))
    c = replace(base, source_digest=p.source_digest, replacement_digest=p.replacement_digest,
                contract_digest=p.contract_digest, witnesses=(("proof_digest", kernel.make_proof_digest(p)),))
    c = signed(replace(c, numcheck_digest=compute_numcheck_digest(c, fp_env_digest=p.env_digest)))
    live = dict(source_digest=p.source_digest, replacement_digest=p.replacement_digest,
                contract_digest=p.contract_digest, env_digest=p.env_digest)
    assert verify_proof_binding(c, p, **live).mode == "BIT"
    native = signed(replace(base, source_digest=src, replacement_digest=dst, contract_digest=p.contract_digest))
    assert verify_proof_binding(native, p, **live).mode == "BIT"
    with pytest.raises(VerificationError, match="proof digest mismatch"):
        verify_proof_binding(signed(replace(native, witnesses=(("proof_digest", b"x"*32),))), p, **live)
    with pytest.raises(VerificationError):
        verify_proof_binding(native, p, **(live | dict(env_digest=None)))
    with pytest.raises(VerificationError):
        verify_proof_binding(native, replace(p, terms=(term("other"), *p.terms[1:])), **live)
    for field in live:
        with pytest.raises(VerificationError):
            verify_proof_binding(c, p, **(live | {field: b"z"*32}))
        if field != "env_digest":
            forged = signed(replace(c, **{field: b"z"*32}))
            for strict in (True, False):
                with pytest.raises(VerificationError):
                    verify_certificate_integrity(forged, strict=strict, fp_env_digest=p.env_digest)
    with pytest.raises(VerificationError):
        verify_proof_binding(c, extend(p, step("REFL", 0, 0)), **live)
    legacy = bytes(digest_payload((0, 0.), c.witnesses))
    with pytest.raises(VerificationError):
        verify_certificate_integrity(signed(replace(c, numcheck_digest=legacy)))
    bypass = replace(base, tier="epsilon_bounded", rule="F.masked_dot", witnesses=(("fp32_envelope", .001),))
    assert not EliminationPolicy(True).admits(bypass)


def test_integer_gain_and_rope():
    assert not check_codec_gamma_legality("f32", np.array([2**53 + 1], np.uint64)).legal
    assert check_codec_gamma_legality("f32", np.array([2**63], np.uint64)).legal
    assert not check_codec_gamma_legality("nvfp4", np.full(16, 512)).legal
    check = check_qk_norm_rope_commutation
    gains = np.array([2**53, 2**53+1], dtype=np.uint64)
    assert not check(gains, head_dim=2, allow_bounded=True, atol=.5)[0]
    assert not check(gains, head_dim=2, allow_bounded=True, atol=np.float32(.5))[0]
    assert not check(gains, head_dim=2, allow_bounded=True, rtol=2.**-54)[0]
    assert check(gains, head_dim=2, allow_bounded=True, atol=1)[0]
    assert check([1., 2., 1., 2.], head_dim=4)[0]
    assert not check([1., 1., 2., 2.], head_dim=4)[0]
    assert check([1., 1., 2., 2.], head_dim=4, pairing="interleaved")[0]
    assert not check([1., 2., 1., 2.], head_dim=4, pairing="interleaved")[0]
    assert not check([-0., 0.], head_dim=2)[0]
    for tol in (dict(rtol=1e-5), dict(atol=1e-5)):
        assert not check([1., 1.], head_dim=2, **tol)[0]
        assert check([1., 1.000001], head_dim=2, **tol, allow_bounded=True)[0]


def test_fidelity_guards():
    expected = nextafter(float((1 + Q(.01))**2 - 1), inf)
    assert compose_real_exact_bounds([.01, .01], max_allowed_bound=.05) == expected >= .0201
    assert compose_real_exact_bounds([.01, .01], mode="parallel_linf") == .01
    assert compose_real_exact_bounds([.01]) == .01
    with pytest.raises(VerificationError):
        compose_real_exact_bounds([.01, .01], max_allowed_bound=.02)
    with pytest.raises(VerificationError):
        compose_real_exact_bounds([.01], mode="unknown")
    a = Fidelity.approx(.1)
    assert join_parallel(a, a, independent=False).reason == "dependent_parallel_kl"
    for other in (Fidelity.exact(), Fidelity.distribution()):
        for left, right in ((other, Fidelity.approx(0)), (Fidelity.approx(0), other)):
            assert join_parallel(left, right, independent=False).reason == "dependent_parallel_kl"
    assert compose_sequential(a, a, same_channel=True, sensitivity_l=1).reason == "same_channel_kl_nonadditive"
    assert compose_sequential(a, a, sensitivity_l=1, downstream_is_markov=False).kind == "BOTTOM"
    assert compose_sequential(a, Fidelity.exact(), downstream_is_markov=False).kind == "BOTTOM"
    b = replace(a, abs_err=.125, d_inf_mbpb=.25)
    assert compose_sequential(b, b, sensitivity_l=2).kind == "BOTTOM"
    assert compose_sequential(b, Fidelity.exact(), sensitivity_l=2).kind == "BOTTOM"
    both = compose_sequential(b, b, sensitivity_l=1, abs_sensitivity_l=2)
    assert both.abs_err == .375 and both.d_inf_mbpb == .5
    for kw in (dict(abs_err=-1), dict(d_inf_mbpb=inf), dict(kind="P", abs_err=.5)):
        with pytest.raises(ValueError):
            replace(a, **kw)


def test_carry_cancellation():
    outer = Layout(Shape((1500, 2, 2, 2)), Stride((9, 5, 1, 2)))
    inner = Layout(Shape((1500, 3)), Stride((8, 3)))
    result = outer.composition(inner)
    for i in range(1500):
        for j in range(3):
            assert result.crd2idx((i, j)) == outer._index(inner.crd2idx((i, j))) == 9*i + 3*j
    with pytest.raises(ValueError):
        replace(outer, stride=Stride((9, 6, 1, 2))).composition(inner)


@pytest.mark.parametrize("t", [1, 4097])
def test_bit_residues(t):
    a = Layout(Shape((t, 2)), Stride((6, 3)), 0, 16)
    b = Layout(a.shape, Stride((6, 4)), 1, 16)
    def plane(x):
        return PlaneLayout("same", "f16", LayoutView(x.shape, x, 16*(x.max_index+1)))
    assert disjoint_bit_ranges(a, b) and _disjoint_fields(plane(a), plane(b))
    assert not disjoint_bit_ranges(a, replace(b, offset=3))
    assert not disjoint_bit_ranges(a, replace(b, unit_bits=8))
    assert not _disjoint_fields(plane(a), plane(replace(b, offset=0)))
    if t > 1:
        assert not disjoint_bit_ranges(a, replace(b, shape=Shape((t, 3))))


def test_revolve_oracle():
    @cache
    def dp(n, c):
        if n <= 1:
            return 0
        if c == 1:
            return n*(n-1)//2
        return min(m + dp(n-m, c-1) + dp(m, c) for m in range(1, n))
    assert revolve_min_fwd_steps(8, 2) == 14
    assert revolve_min_fwd_steps(32, 2) == 140
    for n in range(1, 33):
        for c in range(1, 19):
            r = revolve_min_repetitions(n, c)
            assert comb(c+r, c) >= n and (not r or comb(c+r-1, c) < n)
            assert revolve_min_fwd_steps(n, c) == dp(n, c)


def test_remat_heterogeneous_accounting():
    def floor(w, s, budget, **kw):
        return remat_knapsack_io_floor(w, s, activation_budget_bytes=budget, **kw)
    assert floor([], [], 0).io_floor_bytes == 0
    assert floor([10], [7], 0).io_floor_bytes == 30
    terminal = floor([10]*3, [8, 8, 1], 1)
    assert not terminal.fits_memory and terminal.revolve_slots == 0 and terminal.revolve_fwd_steps == 3
    assert floor([10]*3, [8, 8, 1], 9).revolve_slots == 1
    w, s = [31, 80, 40, 100], [5, 8, 10, 10]
    mid = floor(w, s, 10)
    assert mid.extra_weight_read_bytes == ceil(Q(31*3, 5) + 40)
    assert mid.revolve_slots == 1 and mid.revolve_extra_fwds == 2
    assert mid.revolve_fwd_steps == 6 and mid.revolve_excess_read_bytes == 4*31
    assert mid.io_floor_bytes == 3*sum(w) + 20 + 59
    small = floor(w, s, 4)
    assert small.revolve_slots == 0 and small.revolve_fwd_steps == 6
    assert small.revolve_excess_read_bytes == 0
    full = floor(w, s, 23)
    assert full.revolve_fwd_steps == full.revolve_excess_read_bytes == 0
    assert full.revolve_extra_fwds == 1
    assert floor(w, s, 10, layer_grad_bytes=[2*v for v in w]).grad_write_bytes == 2*sum(w)
    assert floor(w, s, 10, layer_grad_bytes=[2*v for v in w], grad_accum_extra=True).grad_write_bytes == 4*sum(w)
    for invalid in ([], [1, 2, 3, -1], [True]*4):
        with pytest.raises(ValueError):
            floor(w, s, 10, layer_grad_bytes=invalid)
    assert floor(w, [0]*4, 0).extra_weight_read_bytes == sum(w[:-1])
    tie = floor([7, 10, 4, 11], [0, 5, 3, 5], 8)
    assert tie.extra_weight_read_bytes == 21 and tie.activation_io_bytes == 0


def test_eps_dag():
    node = eps.EpsNode
    params = (("src", "z"), ("dst", "w"))
    assert eps.replay_eps_dag((node("exact", (), params),), (0,)) is None
    p_inv = inverse()
    p_inv = replace(p_inv, source_digest=kernel.live_ir_digest(p_inv.terms, (2,), p_inv.facts),
                    replacement_digest=kernel.live_ir_digest(p_inv.terms, (0,), p_inv.facts),
                    env_digest=kernel.compute_live_env_digest(b"f32"))
    bit = kernel.replay_proof(p_inv)
    params = (("src", "permute"), ("dst", "x"))
    for bad in (True, replace(bit, mode="BOUND"), replace(bit, domain="subset"), replace(bit, ulp=1), bit):
        assert eps.replay_eps_dag((node("exact", (), params + (("proof_bound", bad),)),), (0,)) is None
    assert eps.replay_eps_dag((node("exact", (), (("src", "foo"), ("dst", "bar"), ("proof", p_inv))),), (0,)) is None
    weak_facts = (("safety", int(SafetyMask.NO_OVERFLOW)),)
    weak_p = replace(p_inv, facts=weak_facts,
                     source_digest=kernel.live_ir_digest(p_inv.terms, (2,), weak_facts),
                     replacement_digest=kernel.live_ir_digest(p_inv.terms, (0,), weak_facts))
    assert eps.replay_eps_dag((node("exact", (), params + (("proof", weak_p),)),), (0,))[0].safety == SafetyMask.NO_OVERFLOW
    nodes = (node("leaf", (), (("cert", BASE),)), node("lift", (0,), (("L", 2),)),
             node("join", (0, 1)), node("meet", (2, 1)), node("par", (0, 1)),
             node("sink", (0,)), node("exact", (), params + (("proof", p_inv),)))
    values, digest = eps.replay_eps_dag(nodes, (3, 4, 5, 6), compute_digest=True)
    assert values[0][0].b == values[1].b == 2*SMALL
    assert values[2] == eps.sink_kl_cert(BASE) and values[3].exact
    assert len(digest) == 32 and eps.replay_eps_dag(nodes, (3,), compute_digest=True)[1] != digest
    assert eps.replay_eps_dag((node("seq", (0, 0)),), (0,)) is None
    lifted, = eps.replay_eps_dag((*nodes, node("lift", (2,), (("L", 3),))), (7,))
    assert lifted[0].b == 3 * SMALL
    assert eps.replay_eps_dag((nodes[0], node("lift", (0,))), (1,)) is None


def test_replay_timings():
    cold = []
    for _ in range(50):
        p = arithmetic()
        start = perf_counter_ns()
        result = kernel.replay_proof(p)
        cold.append(perf_counter_ns() - start)
        assert result is not None
    p = inverse()
    start = perf_counter_ns()
    results = [kernel.replay_proof(p) for _ in range(32)]
    visits = perf_counter_ns() - start
    print(f"proof cold max (50) {max(cold)/1e6:.6f} ms, 32 visits {visits/1e6:.6f} ms")
    assert all(results) and max(cold) < 5_000_000 and visits < 5_000_000

    leaf = eps.EpsNode("leaf", (), (("cert", replace(BASE, dst="x")),))
    nodes = (leaf, *(eps.EpsNode("seq", (i-1, 0)) for i in range(1, 130)))
    for digest in (False, True):
        times = []
        for _ in range(100):
            start = perf_counter_ns()
            out = eps.replay_eps_dag(nodes, (129,), compute_digest=digest)
            times.append(perf_counter_ns() - start)
            values = out[0] if digest else out
            assert values[0].b == 130 * SMALL
        p95 = sorted(times)[94]
        print(f"epsilon 130 nodes digest={digest} p95 {p95/1e6:.6f} ms")
        assert p95 < 1_000_000
