"""CPU integration from shared extraction through live replay and numcheck."""
import argparse
import ast
from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

from selkie import epsilon, numeric, proof_kernel, w53_api as api
from selkie.lower import rewrite_search as search, w53_elim as elim
from selkie.numcheck import AtomicPolicy, CaseSpec, ExitCode, NumcheckRegistry, cegar
from selkie.numcheck.command import register_subparser, run_numcheck
from selkie.numcheck.registry import CPUAdapter
from selkie.numcheck.runner import bind_tier_a_case, case_digest, run_suite


ALL = api.ALL_SAFETY_MASK
SAFE = (("safety", int(ALL)),)
OPEN = replace(numeric.IEEE_F32, machine=numeric.MachineSpec(Theta=numeric.Theta_open))


def term(op, args=(), **attrs):
    return api.Term(op, tuple(attrs.items()), args, "fp32", "pure", env="fp32")


def step(rule, lhs, rhs, deps=(), **witness):
    return api.Step(rule, lhs, rhs, deps, json.dumps(witness).encode())


def inverse_pair():
    terms = (term("x"), term("permute", (0,), frame="A", perm=(1, 2, 0)),
             term("permute", (1,), frame="A", perm=(2, 0, 1)),
             term("sin", (2,)), term("sin", (0,)))
    steps = (step("RULE", 2, 0, name="E.inverse_pair"), step("SYM", 0, 2, (0,)),
             step("TRANS", 2, 2, (0, 1)), step("TRANS", 2, 0, (2, 0)),
             step("REFL", 0, 0), step("TRANS", 2, 0, (3, 4)), step("CONG", 3, 4, (5,)))
    return elim.build_tier0_proof(terms, steps, ((3, 4),), contract=b"BIT", facts=SAFE)


def test_shuffled_extraction_and_kernel_admission():
    assert elim.load_w53_api() is api
    kernel = proof_kernel.ProofKernel()
    root = elim.build_stage1_block("Qwen3-8B")
    runs = [elim.optimize_region(root, shuffle=True, seed=i) for i in range(6)]
    assert all(r.admitted and r.exact_search and r.stop_reason == "saturated" for r in runs)
    assert len({r.dag_hash for r in runs}) == 1
    assert "B1_RMSNORM_GAMMA_FOLD" in runs[0].applied_rules
    rejected = elim.optimize_region(root, kernel=kernel)
    assert not rejected.admitted and rejected.rejection_reason == "kernel replay failed"
    assert rejected.extracted is root and rejected.proof is None

    # The proposal is untrusted. Only a genuine inverse can survive extraction.
    x = search.Term("input", type_key="fp32")
    inner = search.Term("permute", (x,), (("frame", "A"), ("perm", (1, 2, 0))), "fp32")
    rule = search.RewriteRule("E.inverse_pair", lambda t: x if t.children == (inner,) else None)
    outer = replace(inner, children=(inner,), attrs=(("frame", "A"), ("perm", (2, 0, 1))))
    result = elim.optimize_region(outer, rules=(rule,), kernel=kernel)
    assert result.admitted and result.extracted == x and result.applied_rules == ("E.inverse_pair",)
    assert type(result.proof) is api.Proof
    assert proof_kernel.replay_proof(result.proof, require_safety=ALL).mode == "BIT"
    assert not elim.optimize_region(replace(outer, attrs=inner.attrs), rules=(rule,), kernel=kernel).admitted


def test_live_proof_boundary_and_negative_replay():
    source = Path(proof_kernel.__file__).read_text()
    assert len(source.splitlines()) <= 465
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            assert all(m.name.split(".")[0] in sys.stdlib_module_names for m in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert (node.level == 1 and node.module == "w53_api" or
                    node.level == 0 and node.module.split(".")[0] in sys.stdlib_module_names)

    kernel = proof_kernel.ProofKernel()
    goal, proof = inverse_pair()
    start = perf_counter_ns()
    bound = kernel.replay(goal, proof)
    assert perf_counter_ns() - start < 5_000_000
    assert bound == api.Bound("BIT", Fraction(0), Fraction(0), 0, ALL)
    assert cegar.verify_tier_a_bypass(goal, proof)
    assert cegar.check_goal_two_tier(goal, proof).status == api.CheckStatus.PROVED
    assert not cegar.verify_tier_a_bypass(goal, proof, env=numeric.MTL4_F32_FTZ)
    unresolved = cegar.check_goal_two_tier(goal, proof, env=OPEN)
    assert unresolved.status == api.CheckStatus.UNKNOWN and unresolved.receipt == b"UNRESOLVED_ENV"

    first, *rest = proof.steps
    for changed in (replace(first, witness=b'{"name":"E.diagonal"}'), replace(first, lhs=-1),
                    replace(first, rhs=False), replace(first, deps=(0,)), replace(first, rule="FORGED")):
        bad = replace(proof, steps=(changed, *rest))
        assert kernel.replay(goal, bad) is None
        assert not cegar.verify_tier_a_bypass(goal, bad)
        assert cegar.check_goal_two_tier(goal, bad).status == api.CheckStatus.UNKNOWN
    for field in ("source_digest", "replacement_digest", "contract_digest", "env_digest"):
        bad = replace(proof, **{field: b"x" * 32})
        assert kernel.replay(goal, bad) is None
        assert not cegar.verify_tier_a_bypass(goal, bad)
    restricted = step("RESTRICT", 2, 0, (0,), domain="set:active")
    assert not cegar.verify_tier_a_bypass(replace(goal, src=(2,), dst=(0,)), (first, restricted))
    congruence = step("CONG", 3, 4, (1,))
    assert kernel.replay(goal, (first, restricted, congruence)) is None
    # Even a vacuous restriction is outside the Tier-A bypass policy.
    top = step("RESTRICT", 2, 0, (0,), domain="TOP")
    assert kernel.replay(goal, (first, top, congruence)).mode == "BIT"
    assert not cegar.verify_tier_a_bypass(goal, (first, top, congruence))


def test_chain_bound_and_diagonal_safety():
    kernel = proof_kernel.ProofKernel()
    terms = (term("a", shape=(2, 3)), term("b", shape=(3, 4)), term("c", shape=(4, 5)),
             term("matmul", (0, 1), shape=(2, 4)), term("matmul", (1, 2), shape=(3, 5)),
             term("matmul", (3, 2), shape=(2, 5)), term("matmul", (0, 4), shape=(2, 5)))
    chain = step("RULE", 5, 6, name="A.chain", bound="1/1000")
    facts = SAFE + (("cond", 1),)
    goal, proof = elim.build_tier0_proof(terms, (chain,), ((5, 6),), facts=facts, contract=b"REL")
    bound = kernel.replay(goal, proof)
    assert epsilon.valid_bound(bound) and bound.mode == "BOUND" and bound.rel == Fraction(1, 1000)
    assert not cegar.verify_tier_a_bypass(goal, proof)
    assert cegar.check_goal_two_tier(goal, proof).status == api.CheckStatus.UNKNOWN
    forged = step("RULE", 5, 6, name="A.chain", bound="1/1000000000")
    assert kernel.replay(goal, replace(proof, steps=(forged,))) is None
    assert elim.build_tier0_proof(terms, (forged,), proof.roots, facts=facts, contract=b"REL") is None
    weak = (("safety", int(ALL ^ api.SafetyMask.NO_OVERFLOW)), ("cond", 1))
    assert kernel.replay(replace(goal, facts=json.dumps(dict(weak)).encode()), (chain,)) is None
    assert elim.build_tier0_proof(terms, (chain,), proof.roots, facts=weak, contract=b"REL") is None

    # Compare two rounded results against their common exact source.
    steps = (step("ROUND", 0, 1, rounds=1, bits=24, bound="1/1000"),
             step("ROUND", 0, 2, rounds=1, bits=24, bound="1/2000"),
             step("BOUND", 1, 2, (0, 1), bound="1/500"))
    rounded = term("round", (0,), rounds=1)
    goal, proof = elim.build_tier0_proof((term("x"), rounded, rounded), steps, ((1, 2),),
                                        facts=facts + (("normal", True),), contract=b"REL")
    assert kernel.replay(goal, proof).rel == Fraction(1, 500)

    def lower(goal, bound):
        return (numeric.Stage("cast"), numeric.Stage("cast")), dict(points=[1., 2.]), numeric.IEEE_F32

    assert cegar.check_goal_two_tier(goal, proof, lower=lower).status == api.CheckStatus.PROVED

    terms = (term("x"), term("scale", (0,), gain=2), term("scale", (1,), gain="1/2"))
    steps = (step("RULE", 2, 0, name="E.diagonal"),)
    facts = SAFE + (("finite", True), ("exponents", (-100, 100)))
    goal, proof = elim.build_tier0_proof(terms, steps, ((2, 0),), facts=facts, contract=b"BIT")
    assert kernel.replay(goal, proof).mode == "BIT"
    assert cegar.verify_tier_a_bypass(goal, proof)
    weak = replace(goal, facts=json.dumps(dict(facts, safety=1)).encode())
    assert not cegar.verify_tier_a_bypass(weak, proof.steps)


def test_compositional_budget():
    goal, proof = inverse_pair()
    exact = epsilon.EpsNode("exact", (), (("src", "sin"), ("dst", "sin"), ("proof", proof), ("goal", goal)))
    cert = api.Cert("sin", "sin", Fraction(1, 10000), Fraction(0), api.ErrorMode.ABS, False, ALL)
    leaf = epsilon.EpsNode("leaf", (), (("cert", cert),))
    nodes = (exact, leaf, epsilon.EpsNode("seq", (0, 1)),
             *(epsilon.EpsNode("seq", (i-1, 1)) for i in range(3, 130)))
    times = []
    for _ in range(20):
        start = perf_counter_ns()
        result, = epsilon.replay_eps_dag(nodes, (129,))
        times.append(perf_counter_ns() - start)
        assert result.src == "sin" and result.b == 128 * cert.b
    assert median(times) < 1_000_000
    assert epsilon.replay_eps_dag((epsilon.EpsNode("exact", (), (("src", "foo"), ("dst", "bar"), ("proof", proof), ("goal", goal))),), (0,)) is None
    seq = epsilon.compose_seq(result, cert)
    assert seq.b == 129 * cert.b and epsilon.compose_par(result, seq).b == seq.b
    assert epsilon.admits_plan(seq, max_b=seq.b) and not epsilon.admits_plan(seq, max_b=result.b)
    kl = epsilon.sink_kl_cert(seq)
    assert kl.mode == api.ErrorMode.K and kl.b == epsilon.logit_err_to_kl_mbpb(seq.b) > 0


def test_numcheck_case_binding_and_exit_status(capsys):
    def forbidden(*args):
        raise AssertionError("unexpected numerical call")

    spec = CaseSpec("shared", "identity", AtomicPolicy.DETERMINISTIC, ("forward",), (),
                    forbidden, forbidden, forbidden)

    def lower(case, *, backend, arch):
        if case != spec or backend != "cpu" or arch is not None:
            return None
        op = api.Op("shared", (), b"{}", b"fp32", b"pure")
        return api.Goal((op,), (0,), (0,), case_digest(case, backend=backend, arch=arch),
                        b"fp32", b'{"safety":511}')

    def run(case):
        registry = NumcheckRegistry((case,)).register_backend("cpu", CPUAdapter)
        parser = argparse.ArgumentParser()
        register_subparser(parser.add_subparsers())
        code = run_numcheck(parser.parse_args(["numcheck", "--json"]), registry=registry)
        report = json.loads(capsys.readouterr().out)
        assert report["exit_code"] == code
        return report

    goal, proof = elim.build_tier0_proof((term("shared"),), (step("REFL", 0, 0),), ((0, 0),),
                                        contract=case_digest(spec), facts=SAFE)
    kernel = proof_kernel.ProofKernel()
    bound = bind_tier_a_case(spec, goal, proof, kernel=kernel, goal_for_case=lower)
    report = run(bound)
    assert report["ok"] and report["checks_summary"]["tier_a_bypasses"] == 1
    assert report["checks_summary"]["numerical_calls"] == report["cost"]["launches"] == 0
    bad = replace(proof, contract_digest=b"x" * 32)
    for invalid in (bind_tier_a_case(spec, goal, bad, kernel=kernel, goal_for_case=lower),
                    replace(bound, name="transplanted")):
        report = run(invalid)
        assert not report["ok"] and report["checks_summary"]["tier_a_bypasses"] == 0
        assert "unexpected numerical call" in report["checks_summary"]["errors"][0]

    unresolved = replace(spec, metadata=(("env", OPEN),))
    assert ExitCode.UNRESOLVED_ENV == numeric.UNRESOLVED_ENV_EXIT_CODE == 5
    report = run(unresolved)
    assert report["exit_code"] == ExitCode.UNRESOLVED_ENV and report["status"] == "UNRESOLVED_ENV"
    registry = NumcheckRegistry((unresolved,)).register_backend("cpu", CPUAdapter)
    assert run_suite(registry=registry).exit_code is ExitCode.UNRESOLVED_ENV


def test_cegar_outcomes():
    pair = numeric.Stage("cast"), numeric.Stage("identity", rounded=False)
    domain = dict(box=[(-1., 1.)], atol=2.**-23)
    assert cegar.run_cegar(pair, domain, numeric.IEEE_F32).status == api.CheckStatus.PROVED
    refuted = cegar.run_cegar((abs, lambda x: x), dict(points=[-1.]), numeric.IEEE_F32)
    assert refuted.status == api.CheckStatus.REFUTED and refuted.witness[0] == -1.
    limited = cegar.run_cegar(pair, domain, numeric.IEEE_F32, max_cells=0)
    assert limited.status == api.CheckStatus.UNKNOWN and limited.reason == "max_cells"
    unresolved = cegar.run_cegar(pair, domain, OPEN)
    assert unresolved.status == api.CheckStatus.UNKNOWN and unresolved.reason == "UNRESOLVED_ENV"


def test_wave53_review_regressions():
    from selkie.numcheck.bank import check_top1_margin

    # P0 #1: REFL / E.inverse_pair cannot fabricate ALL_SAFETY_MASK when facts safety=0.
    kernel = proof_kernel.ProofKernel()
    x_term = (term("x"),)
    refl_goal = api.Goal((api.Op("x", (), b"{}", b"fp32", b"pure"),), (0,), (0,),
                         b"BIT", b"fp32", b'{"safety":0}')
    assert kernel.replay(refl_goal, (step("REFL", 0, 0),)).safety == api.SafetyMask(0)
    assert not cegar.verify_tier_a_bypass(refl_goal, (step("REFL", 0, 0),))
    inv_goal, inv_proof = inverse_pair()
    zero_inv = replace(inv_goal, facts=b'{"safety":0}')
    assert kernel.replay(zero_inv, inv_proof.steps).safety == api.SafetyMask(0)
    assert not cegar.verify_tier_a_bypass(zero_inv, inv_proof.steps)

    # P0 #5: large relative error (>= 1/2) demands full finite FP32 ULP span.
    terms = (term("a", shape=(2, 2)), term("b", shape=(2, 2)), term("c", shape=(2, 1)),
             term("matmul", (0, 1), shape=(2, 2)), term("matmul", (1, 2), shape=(2, 1)),
             term("matmul", (3, 2), shape=(2, 1)), term("matmul", (0, 4), shape=(2, 1)))
    facts = SAFE + (("cond", 33554433),)
    bad_ulp = step("RULE", 5, 6, name="A.chain", bound=41, ulp=343932928)
    ok_ulp = step("RULE", 5, 6, name="A.chain", bound=41)
    assert elim.build_tier0_proof(terms, (bad_ulp,), ((5, 6),), facts=facts, contract=b"REL") is None
    # Without certified min_abs, large cancellation defeats directed relative bound.
    assert elim.build_tier0_proof(terms, (ok_ulp,), ((5, 6),), facts=facts, contract=b"REL") is None
    g_ok, p_ok = elim.build_tier0_proof(terms, (ok_ulp,), ((5, 6),),
                                        facts=facts + (("min_abs", "1/2"),), contract=b"REL")
    assert kernel.replay(g_ok, p_ok).ulp >= 503316480

    # P0 #6: RoPE zero-pos rejects q_scale != 1, attention_factor != 1, and unguarded signed zero; Q4 hoist is approximate.
    rope_in = search.Term("input", type_key="fp32")
    for attrs in ((("position", 0), ("q_scale", 2)),
                  (("position", 0), ("attention_factor", 2), ("signed_zero_safe", True)),
                  (("position", 0),)):
        rope_t = search.Term("rope", (rope_in,), attrs, "fp32")
        assert elim.optimize_region(rope_t).extracted == rope_t
    rope_safe = search.Term("rope", (rope_in,), (("position", 0), ("signed_zero_safe", True)), "fp32")
    assert elim.optimize_region(rope_safe).extracted == rope_in
    assert all(r.relation == "approx" for r in elim.build_w53_rules()
               if r.rule_id == "A10_Q4_ZERO_HOIST_FP32")

    # P0 #7 + P1 #13: canonical api.ALL_SAFETY_MASK works; duck-typed Bound and BOUND-for-exact rejected.
    r_ok = elim.optimize_region(elim.build_stage1_block("Qwen3-8B"), safety_mask=api.ALL_SAFETY_MASK)
    assert r_ok.admitted
    from types import SimpleNamespace
    duck = SimpleNamespace(replay=lambda g, p: SimpleNamespace(
        mode="BOUND", rel=Fraction(0), kl_mbpb=Fraction(-1), ulp=-1, safety=511, domain="TOP"))
    assert not elim.optimize_region(rope_safe, kernel=duck).admitted
    bound_for_exact = SimpleNamespace(replay=lambda g, p: api.Bound(
        "BOUND", Fraction(1, 1000), Fraction(0), 50000, ALL))
    assert not elim.optimize_region(rope_safe, allow_approx=False, kernel=bound_for_exact).admitted

    # P0 #9: accumulator + storage rounding compose separately for fixed AND interval precision.
    for theta in ((0, 0), (0, 1)):
        env_p = replace(numeric.IEEE_F32, machine=numeric.MachineSpec(A=numeric.Accumulator(p=25 if theta == (0, 0) else 24), Theta=theta))
        v = 1.0 + 5 * 2.0**-26
        env_res = numeric.propagate(numeric.Stage("identity"), [(v, v)], env=env_p)
        assert env_res.status == "PROVED" and float(env_res.error) >= 7.4505806e-8

    # P0 #10: REL scan recurrence compounds multiplicatively.
    c = api.Cert("x", "x", Fraction(1, 100), Fraction(0), api.ErrorMode.REL, False, ALL)
    assert epsilon.lift_context(c, 1, scan_steps=2).b == Fraction(201, 10000)

    # P0 #11: exact integer top-1 margin rejects touching intervals above 2^53 and 2^63.
    assert check_top1_margin([2**53 + 1, 2**53 + 2], 0.5) == "UNKNOWN"
    assert check_top1_margin([2**63 - 1, 2**63 + 1025], 513) == "UNKNOWN"

    # P0 #3: EliminationPolicy rejects forged contract_digest, mismatched ABS/REL sink, and missing max_logit_mag.
    from selkie.algebraic_proof import EliminationPolicy
    pol = EliminationPolicy(True)
    abs_big = api.Cert("x", "y", Fraction(1000), Fraction(0), api.ErrorMode.ABS, False, ALL, contract=b"c")
    zero_sink = api.Cert("x", "y", Fraction(0), Fraction(0), api.ErrorMode.K, True, ALL, norm="KL_MBPB", contract=b"c")
    assert not pol.admits_plan(abs_big, zero_sink)
    assert not pol.admits_plan(inv_proof, expected_contract_digest=b"z" * 32)
    rel_c = api.Cert("x", "y", Fraction(1, 100), Fraction(0), api.ErrorMode.REL, False, ALL, contract=b"c")
    assert not pol.admits_plan(rel_c, zero_sink)

    # P0 #8: Tier-A forward proof does NOT skip custom probes.
    ran = []
    def custom_probe(*args):
        ran.append(True)
        return [("custom", np.array([1.0]), np.array([2.0]))]
    import numpy as np
    spec = CaseSpec("probed", "identity", AtomicPolicy.DETERMINISTIC, ("forward",), (),
                    lambda s, sh, l: ({"x": np.array([1.0], np.float32)}, {}),
                    lambda: (lambda d: d), lambda: (lambda d: d), probes=custom_probe)
    def lower_p(case, *, backend, arch):
        op = api.Op("probed", (), b"{}", b"fp32", b"pure")
        return api.Goal((op,), (0,), (0,), case_digest(case, backend=backend, arch=arch),
                        b"fp32", b'{"safety":511}')
    g_p, p_p = elim.build_tier0_proof((term("probed"),), (step("REFL", 0, 0),), ((0, 0),),
                                      contract=case_digest(spec), facts=SAFE)
    bound_p = bind_tier_a_case(spec, g_p, p_p, kernel=kernel, goal_for_case=lower_p)
    rep = run_suite(registry=NumcheckRegistry((bound_p,)).register_backend("cpu", CPUAdapter))
    assert not rep.ok and ran and rep.checks_summary["tier_a_bypasses"] == 0
    # Stateful forward-only case must not bypass teardown verification.
    stateful_spec = replace(spec, probes=None, metadata=(("stateful", True),))
    g_s, p_s = elim.build_tier0_proof((term("probed"),), (step("REFL", 0, 0),), ((0, 0),),
                                      contract=case_digest(stateful_spec), facts=SAFE)
    bound_s = bind_tier_a_case(stateful_spec, g_s, p_s, kernel=kernel, goal_for_case=lower_p)
    rep_s = run_suite(registry=NumcheckRegistry((bound_s,)).register_backend("cpu", CPUAdapter))
    assert rep_s.checks_summary["tier_a_bypasses"] == 0

    # P1 #15: proposal cap keeps deterministic smallest keys independent of rule order.
    r_root = search.Term("op", (), (), "fp32")
    dst_a = search.Term("a", (), (), "fp32")
    dst_b = search.Term("b", (), (), "fp32")
    rule_a = search.RewriteRule("same", lambda t: dst_a if t == r_root else None, "approx", Fraction(1), "abs_2^-16", ("op",))
    rule_b = search.RewriteRule("same", lambda t: dst_b if t == r_root else None, "approx", Fraction(1), "abs_2^-16", ("op",))
    g1, g2 = search.BoundedEGraph(max_proposals=1), search.BoundedEGraph(max_proposals=1)
    id1, id2 = g1.add(r_root), g2.add(r_root)
    g1.saturate([rule_a, rule_b])
    g2.saturate([rule_b, rule_a])
    assert g1.extract_dag_cse(id1, lambda t: 0 if t == dst_a else 2, allow_approx=True, eps_budget=1).extracted == \
           g2.extract_dag_cse(id2, lambda t: 0 if t == dst_a else 2, allow_approx=True, eps_budget=1).extracted
