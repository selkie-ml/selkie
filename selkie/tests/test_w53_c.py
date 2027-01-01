"""Wave 53 CPU regressions for arithmetic, proof replay and bounded refinement."""
from dataclasses import replace
from fractions import Fraction
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from selkie.algebraic_proof import digest_payload
from selkie.lower.deterministic_reduce import is_zero_ulp_equal_f32, max_ulp_diff_f32
from selkie.numeric import (
    ANE_F16, BF16, E4M3FN, E4M3FNUZ, IEEE_F16, IEEE_F32, MTL4_F32_FTZ,
    Accumulator, EnvResolution, Format, MachineSpec, Stage, Theta_interval,
    Theta_open, aligned_chunk, precision_env_key, project_env, propagate, validate_env,
)
from selkie.numcheck import cegar
from selkie.numcheck.adjoint import check_directional_adjoint_certified
from selkie.numcheck.bank import CliffTrap, check_top1_margin, synthesize_witnesses
from selkie.numcheck.invariants import check_multistep_drift, check_split_k
from selkie.numcheck.oracle import check_atomic_policy, compare_tensors, condition_bound, kl_metrics
from selkie.numcheck.registry import CPUAdapter, NumcheckRegistry
from selkie.numcheck.runner import bind_tier_a_case, case_digest, probe_bound, run_suite
from selkie.numcheck.shrink import shrink_fp_witness
from selkie.numcheck.translation import _trap_inputs, refine_cegar, validate_translation
from selkie.numcheck.types import AtomicPolicy, CaseSpec, FailureKey
from selkie.numpy_ref import _fma_accumulate, _weight, quantize_int8
from selkie.pack import _q4_float, unpack_q4_g64


def machine(theta):
    return replace(IEEE_F32, machine=MachineSpec(
        iota="test", F=(Format.from_env(IEEE_F32),), A=Accumulator(p=20), Theta=theta))


def test_static_machine_and_precision_interval():
    interval = machine(Theta_interval(2, 6))
    assert interval.resolution == EnvResolution.INTERVAL
    assert interval.accumulator_bits == 22
    assert aligned_chunk([1., 2.**-22, 2.**-21], interval) == 1.+2.**-21
    assert precision_env_key(interval) != precision_env_key(machine((2, 2)))
    box, errors = [(1., 2.), (3., 4.)], [.125, .25]
    stage = Stage("mul", local_error=.5)
    result = propagate(stage, box, errors, interval)
    assert result.status == "PROVED" and result.interval == (3., 8.)
    assert result.error >= propagate(stage, box, errors, machine((2, 2))).error
    assert result.error > propagate(stage, box, errors, machine((6, 6))).error
    assert propagate(replace(stage, rounded=False), box, errors).error == 4.25*.125+2.125*.25+.5
    assert propagate(Stage("div"), [(1., 1.), (1., 2.)], [0., 1.]).status == "UNKNOWN"
    assert propagate(Stage("route"), box).status == "UNKNOWN"
    assert propagate(Stage("mul"), [(500., 700.)]*2, env=IEEE_F16).status == "UNKNOWN"
    env = replace(IEEE_F32, machine=MachineSpec(A=Accumulator(p=20, chunk=2)))
    values = np.array([1., 2.**-20], "f")
    bound = propagate(Stage("aligned_chunk"), list(zip(values, values)), env=env)
    assert bound.status == "PROVED" and bound.error >= abs(aligned_chunk(values, env)-values.sum())
    with pytest.raises(ValueError):
        validate_env(replace(IEEE_F16, machine=interval.machine))
    with pytest.raises(ValueError):
        Theta_interval(4, 2)


def test_single_round_dyadic_grids_and_exceptions():
    for env in (IEEE_F16, BF16, IEEE_F32, E4M3FN, E4M3FNUZ):
        u = 2.**(-env.mbits-1)
        got = project_env([1+u, np.nextafter(1+u, 2.), 1+3*u, -1-u], env)
        np.testing.assert_array_equal(got, [1., 1+2*u, 1+4*u, -1.])
    assert project_env(1+2.**-11+2.**-30, IEEE_F16) == 1+2.**-10
    q = ANE_F16.subnormal_quantum
    x = [-.75*q, 1.5*q, 2.5*q, 3.5*q]
    assert np.signbit(project_env(x, ANE_F16)[0])
    np.testing.assert_array_equal(project_env(x, ANE_F16), [0., 2*q, 2*q, 4*q])
    np.testing.assert_array_equal(project_env(x, ANE_F16, flush_mode="round"), [-q, 2*q, 2*q, 4*q])
    assert project_env(65519., IEEE_F16) == 65504.
    assert np.isinf(project_env(65520., IEEE_F16))
    assert np.isnan(project_env(np.inf, E4M3FNUZ))
    assert project_env(1.e60, E4M3FNUZ) == 240.
    assert project_env(-np.inf, E4M3FN) == -448.
    assert np.signbit(project_env(-2.**-127, MTL4_F32_FTZ))
    assert not np.signbit(project_env(-0., E4M3FNUZ))
    assert project_env(2.**-14-2.**-26, replace(IEEE_F16, input_ftz=True)) == 0
    assert project_env(2.**-14-2.**-26, replace(IEEE_F16, output_ftz=True)) == 2.**-14


def test_fma_round_to_odd_and_floor():
    product = np.array([1.5+3*2.**-24, 1.5+3*2.**-24, -0., 2.**-150, np.inf, 2.**160])
    acc = np.array([-2.**-60, 0., -0., 0., -np.inf, 0.], np.float32)
    assert (product[:1]+acc[:1]).astype("f").view("u4")[0] == 1069547522
    _fma_accumulate(product, acc)
    assert acc.view("u4")[:4].tolist() == [1069547521, 1069547522, 0x80000000, 0]
    assert np.isnan(acc[4]) and np.isposinf(acc[5])
    codes, scales = quantize_int8([[2.**-29], [2.**-28]])
    assert codes.tolist() == [[24], [47]]
    assert np.all(scales == np.float32(1.e-8)/np.float32(127))


@pytest.mark.parametrize("dtype", ["<u2", ">u2"])
def test_shared_q4_metadata(dtype):
    words = np.zeros((1, 8), np.uint32)
    words[0, 0] = 0x210
    scales = np.array([[0x3f80]], dtype)
    for bias, offset in ((0, 0), (0xbf80, -1)):
        data = words, scales, np.array([[bias]], dtype)
        values = unpack_q4_g64(*data)
        np.testing.assert_array_equal(_weight(data, "q4_g64"), values)
        np.testing.assert_array_equal(values[0, :3], np.arange(3)+offset)
    assert _q4_float(np.array([0x8000, 0x7fc1], dtype)).view("u4").tolist() == [0x80000000, 0x7fc10000]


def test_signed_zero_and_higham():
    assert max_ulp_diff_f32(+0., -0.) == 0
    assert not is_zero_ulp_equal_f32(+0., -0.)
    assert max_ulp_diff_f32(-2.**-149, 2.**-149) == 2
    a = np.r_[1., np.full(255, 2.**-24)]
    actual = np.add.accumulate(a.astype("f"))[-1]
    assert abs(actual-a.sum()) == pytest.approx(1.51991844e-5)
    assert condition_bound(a, np.ones_like(a)) >= abs(actual-a.sum())
    assert condition_bound([2.], [3.], e_a=.5, e_b=.25) >= 2*.25+3*.5+.5*.25
    with pytest.raises(ValueError):
        condition_bound(np.ones(8), np.ones(8), bits=3)


def test_reachable_atomic_orders_and_tiny_kl():
    for run, valid in ((0., True), (1., True), (2., False), (-1., False)):
        record = check_atomic_policy([[run]]*3, AtomicPolicy.BOUNDED_ATOMIC_SUM,
                                     terms=[[2.**24, 1., -2.**24]], expected=[1.])
        assert record.passed == valid
    m = kl_metrics([0., 1.e-10], [0., 0.])
    assert m["kl_nats"] == pytest.approx(1.25e-21, abs=0., rel=1.e-14)
    assert m["kl_bpb"] == .37270415*m["kl_nats"]


def test_split_and_multistep_magnitude():
    x = np.array([2.**24, 1., 1., -2.**24], "f")
    seen = []

    def split(a, split_k):
        partials = [np.add.accumulate(p)[-1] for p in np.array_split(a, split_k)]
        seen.append(np.add.accumulate(partials)[-1])
        return seen[-1]

    record = check_split_k(split, x, env=IEEE_F32)
    assert seen == [0., 1., 0.] and record.passed and record.max_error == 2
    assert not check_split_k(lambda x, split_k: 42., x, env=IEEE_F32).passed
    assert check_multistep_drift(np.add, np.add, x, x, env=IEEE_F32).passed


def case(name, metadata=(), offset=0.):
    def inputs(*_):
        return {"a": np.r_[1., np.full(255, 2.**-24)], "b": np.ones(256)}, {}

    def make(delta):
        return lambda: lambda x: {"y": x["a"] @ x["b"] + delta}

    return CaseSpec(name, "dot", AtomicPolicy.DETERMINISTIC, ("forward",), (),
                    inputs, make(offset), make(0.), metadata=metadata)


def suite(*cases):
    return run_suite(registry=NumcheckRegistry(cases).register_backend("cpu", CPUAdapter), shrink=False)


def test_runner_probe_bound():
    assert suite(case("legal", offset=255*2.**-24)).ok
    assert not suite(case("violation", offset=512*2.**-24)).ok
    assert suite(case("lower_precision", (("env", IEEE_F16),), offset=.01)).ok


def test_open_environment_blocks_all_tiers():
    env = machine(Theta_open)
    assert env.resolution == EnvResolution.UNRESOLVED_ENV
    assert propagate(Stage("cast"), [(1., 2.)], env=env).reason == "UNRESOLVED_ENV"
    r = suite(case("open", (("env", env),)))
    assert not r.ok and r.exit_code == 5 and r.status == "UNRESOLVED_ENV"
    result = validate_translation(None, None, contract=None, env=env)
    assert result.status != "pass" and "UNRESOLVED_ENV" in result.reasons
    result = cegar.run_cegar(None, None, env)
    assert result.status == cegar.CheckStatus.UNKNOWN and result.reason == "UNRESOLVED_ENV"


def exact(i):
    node = cegar.Op("input", (), str(i).encode(), b"f32", b"pure")
    goal = cegar.Goal((node,), (0,), (0,), b"exact", precision_env_key(IEEE_F32), b"top")
    return goal, (cegar.Step("REFL", 0, 0, (), digest_payload(goal)),)


class Kernel:
    def goal_for_case(self, spec, *, backend, arch):
        # This test kernel can reconstruct only a shared, pure factory.
        if spec.make_candidate is not spec.make_reference:
            return None
        node = cegar.Op("factory", (), spec.name.encode(), b"f32", b"pure")
        return cegar.Goal((node,), (0,), (0,), b"exact", precision_env_key(IEEE_F32),
                          case_digest(spec, backend=backend, arch=arch))

    def replay(self, goal, proof):
        if (goal.src == goal.dst == (0,) and proof == (
                cegar.Step("REFL", 0, 0, (), digest_payload(goal)),)):
            return cegar.Bound("BIT", Fraction(0), Fraction(0), 0, cegar.SafetyMask(511))


def test_exact_replay_bypass_and_negatives(monkeypatch):
    assert len(cegar.SafetyMask) == 9
    kernel = Kernel()
    cases, receipts = [], set()

    def forbidden(*args):
        pytest.fail("exact replay launched a numerical case")

    for i in range(37):
        descriptor = replace(case(str(i)), make_inputs=forbidden,
                             make_reference=forbidden, make_candidate=forbidden)
        goal = kernel.goal_for_case(descriptor, backend="cpu", arch=None)
        proof = (cegar.Step("REFL", 0, 0, (), digest_payload(goal)),)
        checked = cegar.Checker(kernel).check(goal, proof, 7, 8)
        assert checked.status == cegar.CheckStatus.PROVED
        receipts.add(checked.receipt)
        cases.append(bind_tier_a_case(descriptor, goal, proof, kernel=kernel))
    assert len(receipts) == 37
    report = suite(*cases)
    assert report.ok and report.checks_summary["tier_a_bypasses"] == 37
    assert report.checks_summary["numerical_calls"] == report.cost.launches == 0
    transplanted = replace(case("0", offset=1.), metadata=cases[0].metadata)
    assert not suite(transplanted).ok
    goal, proof = exact(1)
    for bad in ((), b"", (replace(proof[0], witness=b""),), exact(2)[1],
                (replace(proof[0], rule="RESTRICT"),), (replace(proof[0], deps=(0,)),)):
        assert not cegar.verify_tier_a_bypass(goal, bad, kernel=kernel)
    flag = SimpleNamespace(replay=lambda *_: True)
    assert not cegar.verify_tier_a_bypass(goal, proof, kernel=flag)
    wrapped = SimpleNamespace(replay=lambda g, p: kernel.replay(g, p.steps))
    envelope = SimpleNamespace(steps=proof, digest=digest_payload(goal, proof))
    assert cegar.verify_tier_a_bypass(goal, envelope, kernel=wrapped)
    envelope.digest = b"forged"
    assert not cegar.verify_tier_a_bypass(goal, envelope, kernel=wrapped)
    assert not suite(case("flag", (("verified", True),), 1.)).ok
    monkeypatch.setitem(sys.modules, "selkie.w53_api", None)
    assert not cegar.verify_tier_a_bypass(goal, proof)
    from selkie import w53_api as real_api
    api = ModuleType("selkie.w53_api")
    api.__dict__.update(vars(real_api))
    api.Kernel = Kernel
    monkeypatch.setitem(sys.modules, api.__name__, api)
    assert cegar.verify_tier_a_bypass(goal, proof)
    zero_safety = SimpleNamespace(replay=lambda *_: cegar.Bound("BIT", Fraction(0), Fraction(0), 0))
    assert not cegar.verify_tier_a_bypass(goal, proof, kernel=zero_safety)


def test_bounded_checker_requires_replay_and_domain_coverage():
    class Bounded:
        def replay(self, goal, proof):
            if Kernel().replay(goal, proof):
                return cegar.Bound("BOUND", Fraction(0), Fraction(0), 0, cegar.SafetyMask(511))

    def lower(goal, bound):
        return (lambda x: x, lambda x: x.copy()), {"points": [[1.], [2.]]}, IEEE_F32

    goal, proof = exact(0)
    assert not cegar.verify_tier_a_bypass(goal, proof, kernel=Bounded())
    checker = cegar.Checker(Bounded(), lower)
    assert checker.check(goal, proof, 1, 8).status == cegar.CheckStatus.PROVED
    assert checker.check(goal, exact(1)[1], 1, 8).status == cegar.CheckStatus.UNKNOWN
    assert checker.check(goal, proof, 1, 0).status == cegar.CheckStatus.UNKNOWN


def test_witness_lattice_scale_sweep_and_ties():
    box = [(-65504., 65504.)]*3
    graph = {"coefficients": [1., -2., 1.]}
    probes = synthesize_witnesses(graph, box, IEEE_F16, 42)
    assert abs(probes[0]).sum() > 0 and probes[0] @ graph["coefficients"] == 0.
    assert any(x[0] == 2.**-24 for x in probes)
    assert any(x[0] == 1039 and x[1] == 1038 for x in probes)
    assert any(x[0] == x[1] == 1. for x in probes)
    assert set(range(256)) <= {x[0] for x in probes}
    assert check_top1_margin([1., .5], .25) == "UNKNOWN"
    assert check_top1_margin([1., .5], .2) == "PROVED"
    increments = synthesize_witnesses(None, [(-1., 1.)]*256, IEEE_F32, 7)
    assert any(x[0] == 1. and np.all(x[1:] == 2.**-24) for x in increments)
    pair = synthesize_witnesses(lambda x: x[0]*x[1]-1, [(.5, 2.)]*2, BF16, 0)
    assert pair[0].prod() == 1.


def test_translation_joint_inputs_and_scalar_scale():
    def inputs(*_):
        return dict(a=np.zeros(2), b=np.zeros(1), s=np.zeros(1, "u1")), dict(a=[True, False])

    spec = replace(case("joint", (("scale_input", "s"),)), make_inputs=inputs)
    trap = CliffTrap("joint_cancel", (1., -1.), ("joint",))
    joint, _ = _trap_inputs(spec, trap, IEEE_F32, 0, {}, ())
    assert joint["a"].tolist() == [0., 1.] and joint["b"].tolist() == [-1.]
    for code in range(256):
        trap = CliffTrap(f"fast_scale_{code}", (code,), ("joint",))
        trial, _ = _trap_inputs(spec, trap, IEEE_F32, 0, {}, ())
        assert trial["s"][0] == code


def test_certified_adjoint():
    args = (lambda x: x**3, np.array([1.]), np.ones(1), np.ones(1))
    check = check_directional_adjoint_certified
    opts = dict(E=1.e-14, M3=6.)
    valid = check(*args, 3., **opts)
    assert valid.passed and dict(valid.details)["steps"] == 5
    assert not check(*args, 4., **opts).passed
    assert dict(check(*args, 3.).details)["status"] == "UNKNOWN"
    assert dict(check(*args, 3., cell=lambda x: x, **opts).details)["status"] == "UNKNOWN"


def test_shrink_preserves_key_and_honest_minimality():
    key = FailureKey("op", "parity", "ulp", "tile64", "cpu")

    def replay(x):
        return key if np.any(x >= 2.) else replace(key, boundary_class="other")

    noisy = np.random.default_rng(21).uniform(3., 10., 8).astype("f")
    a = shrink_fp_witness(noisy, key, replay)
    b = shrink_fp_witness(noisy, key, replay)
    assert a.value.tolist() == b.value.tolist() == [2.] and a.trials == b.trials
    assert a.minimal == "local" and replay(a.value) == a.failure_key == key
    capped = shrink_fp_witness(noisy, key, replay, budget_trials=1)
    assert capped.exhausted and capped.minimal == "unshrunk"
    assert shrink_fp_witness(noisy, key, lambda _: key).minimal == "global"


def test_cegar_coverage_replay_and_limits():
    status = cegar.CheckStatus
    pair = Stage("cast"), Stage("identity", rounded=False)
    domain = dict(box=[(-1., 1.)], atol=2.**-23, contract=b"abs")
    proved = refine_cegar(pair, domain, IEEE_F32)
    assert proved.status == status.PROVED and proved.scope and proved.receipt
    assert refine_cegar(pair, domain, IEEE_F32).receipt == proved.receipt
    assert refine_cegar(pair, domain, IEEE_F32, seed=1).receipt != proved.receipt
    identity = lambda x: x
    equal = (identity, lambda x: x+0.)
    assert refine_cegar(equal, {"points": [[0.], [1.]]}).status == status.PROVED
    split = refine_cegar(equal, [(1., np.nextafter(1., 2.))])
    assert split.status == status.PROVED and split.cells == 3
    zero = refine_cegar((abs, identity), dict(box=[(-0., 0.)], policy="BIT"))
    assert zero.status == status.REFUTED and np.signbit(zero.witness[0])
    for limits in (dict(max_rounds=1), dict(max_cells=1), dict(budget_s=0.)):
        r = refine_cegar(equal, [(-1., 1.)], **limits)
        assert r.status == status.UNKNOWN and r.reason in limits
    bad = lambda x: x + (x[0] >= 2.)
    r = refine_cegar(bad, [(-4., 4.)], oracle_fn=identity, seed=13)
    assert r.status == status.REFUTED and r.minimal == "local"
    assert r.witness.tolist() == [2.] and r.seed == 13
    again = refine_cegar(bad, [(-4., 4.)], oracle_fn=identity, seed=r.seed)
    assert again.receipt == r.receipt and again.failure_key == r.failure_key


def test_cpu_only_imports_and_optional_api():
    code = """
import sys
from selkie import w53_api as api
api.Cert = type('InjectedCert', (), {})
from selkie import numeric, pack, numpy_ref
from selkie.lower import deterministic_reduce
from selkie.numcheck import adjoint, bank, cegar, invariants, oracle, runner, shrink, translation
assert cegar.Cert is api.Cert
assert not {'torch', 'mlx'}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


def test_unrelated_proof_cannot_hide_faulty_dot():
    spec = case("wrong_dot", offset=1.)
    kernel = Kernel()
    goal, proof = exact(0)
    for item in (goal, replace(goal, facts=case_digest(spec))):
        # Even a fresh proof of reflexivity with a copied case digest has
        # the wrong roots for this candidate and reference.
        proof = (replace(proof[0], witness=digest_payload(item)),)
        assert cegar.verify_tier_a_bypass(item, proof, kernel=kernel)
        report = suite(bind_tier_a_case(spec, item, proof, kernel=kernel))
        assert not report.ok and report.failures
        assert report.checks_summary["numerical_calls"] == 1
        assert report.checks_summary["tier_a_bypasses"] == 0


def test_machine_replay_daz_and_every_precision():
    domain = dict(points=[[2.**-127, 4.]], policy="BIT")
    pair = Stage("mul"), lambda x: np.float32(2.**-125)
    assert refine_cegar(pair, domain, MTL4_F32_FTZ).status == "REFUTED"
    assert refine_cegar(pair, domain, IEEE_F32).status == "PROVED"
    env = replace(IEEE_F32, machine=MachineSpec(A=Accumulator(p=2), Theta=(0, 22)))
    pair = Stage("add", (0, 1)), Stage("identity", (2,), rounded=True)
    domain = dict(points=[[1., .125, 1.125]], policy="BIT")
    result = refine_cegar(pair, domain, env)
    assert result.status == "REFUTED" and result.failure_key.compile_key.endswith("/p2")
    # p=2 matches this different target but a later precision does not.
    result = refine_cegar(pair, dict(domain, points=[[1., .125, 1.]]), env)
    assert result.status == "REFUTED" and result.failure_key.compile_key.endswith("/p4")
    assert refine_cegar((abs, abs), domain, env).status == "UNKNOWN"


def test_exact_predicates_across_float_boundaries_and_integer_ids():
    for got, ref, cap in ((1., -2.**-54, 1.), (2**53+1, 2.**53, 0.)):
        metrics = compare_tensors(got, ref, atol=cap)
        assert not metrics["passed"] and metrics["ratio"] > 1
        pair = lambda x: got, lambda x: ref
        assert refine_cegar(pair, dict(points=[1.], atol=cap)).status == "REFUTED"
    assert compare_tensors(1., -2.**-54, atol=1., rtol=1.)["passed"]
    assert not compare_tensors(1., -2.**-54, atol=1., rtol=.5)["passed"]
    assert refine_cegar((lambda x: 1., lambda x: 0.),
                        dict(points=[1.], atol=Fraction(1)-Fraction(1, 2**54))).status == "REFUTED"
    assert refine_cegar((abs, abs), dict(points=[2**53+1])).status == "UNKNOWN"


def test_open_env_blocks_replay_and_explicit_invariant_limits():
    env = machine(Theta_open)
    original, steps = exact(0)
    for encoded, supplied in ((precision_env_key(env), None), (b"UNRESOLVED_ENV", None),
                              (original.env, env)):
        goal = replace(original, env=encoded)
        proof = (replace(steps[0], witness=digest_payload(goal)),)
        opts = dict(kernel=Kernel(), env=supplied)
        assert cegar.verify_tier_a(goal, proof, **opts).reason == "UNRESOLVED_ENV"
        assert cegar.check_goal_two_tier(goal, proof, **opts).status == "UNKNOWN"
    for r in (check_split_k(lambda x, split_k: x, [1.], env=env, atol=0.),
              check_multistep_drift(np.add, np.add, [1.], [0.], env=env, atol=0.)):
        assert not r.passed and dict(r.details)["reason"] == "UNRESOLVED_ENV"


def test_wide_alignment_preserves_exact_dyadic():
    env = replace(IEEE_F32, machine=MachineSpec(A=Accumulator(p=64, chunk=2)))
    values = [1., 2.**-53]
    exact_sum = Fraction(1) + Fraction(1, 2**53)
    result = aligned_chunk(values, env)
    assert result == aligned_chunk(values, env, rounded=False) == exact_sum
    bound = propagate(Stage("aligned_chunk", rounded=False), list(zip(values, values)), env=env)
    assert bound.status == "PROVED" and abs(result-exact_sum) <= bound.error


def test_componentwise_allowances_and_storage_fence():
    def inputs(*_):
        return {"x": np.array([0., 1.e30])}, {"x": [False, True]}

    spec = replace(case("padding"), make_inputs=inputs, check_kinds=("forward", "poison"),
                   make_candidate=lambda: lambda d: {"y": d["x"][:1]+1.e10},
                   make_reference=lambda: lambda d: {"y": d["x"][:1]})
    report = suite(spec)
    assert not report.ok and report.failures[0].check_name == "forward.y"
    values = np.array([0., 1.e10])
    bad = check_multistep_drift(lambda x, g: x+g+[1., 0.], np.add, values, np.zeros(2))
    assert not bad.passed and dict(bad.details)["first_failure"] == 1
    assert not check_split_k(lambda x, split_k: x+[split_k-1., 0.], values).passed
    env = replace(IEEE_F16, machine=MachineSpec(A=Accumulator(p=24)))
    spec = case("fp16", (("env", env),))
    bound = probe_bound(spec, {"a": [1.], "b": [1.]}, 1.)
    assert 2.**-11 <= bound < 2.**-10


def test_split_schedule_depth_no_double_count():
    x = np.ones(4)
    expected = 4*(Fraction(4, 2**24-4) + Fraction(3, 2**24-3))
    limit = condition_bound(x, x, split_k=2)
    assert limit == pytest.approx(float(expected), rel=1.e-14, abs=0.)
    assert not compare_tensors(4.+2.**-18, 4., atol=limit)["passed"]
    assert not check_split_k(lambda x, split_k: 4.+(2.**-18 if split_k == 2 else 0.), x).passed


def test_atomic_padded_and_narrow_accumulators():
    policy = AtomicPolicy.BOUNDED_ATOMIC_SUM
    assert not check_atomic_policy([[2.]]*3, policy, terms=[[2**24, 1, -2**24, 0, 0, 0, 0]]).passed
    for bits in (8, 11, 24):
        terms = [[2**bits, 1., -(2**bits)]]
        assert check_atomic_policy([[0.]]*3, policy, terms=terms, bits=bits).passed
        assert not check_atomic_policy([[2.]]*3, policy, terms=terms, bits=bits).passed


def test_kl_common_offset_and_underflow():
    m = kl_metrics([1.e20, 1.e20], [0., 1.])
    p = np.exp([0., 1.]) / (1+np.e)
    assert m["kl_nats"] == pytest.approx(p @ np.log(2*p))
    assert m["tv"] == pytest.approx(.2310585786300049)
    assert kl_metrics([0., 1.e-10], [0., 0.])["kl_nats"] == pytest.approx(
        1.25e-21, rel=1.e-14, abs=0.)
    assert kl_metrics([0., -710.], [0., -800.])["kl_nats"] == pytest.approx(
        np.exp(-710.), rel=1.e-12, abs=0.)


def test_certified_adjoint_large_offset():
    from decimal import Decimal

    args = np.array([0.]), np.ones(1), np.ones(1)
    opts = dict(E=1.e-12, M3=3.e-12/64)
    for dtype in (Fraction, Decimal, int, np.longdouble):
        def exact_linear(x):
            return np.array([dtype(2**60)+dtype(int(x[0]))])
        r = check_directional_adjoint_certified(exact_linear, *args, 0., **opts)
        assert not r.passed and dict(r.details)["status"] == "REFUTED"
    lost = check_directional_adjoint_certified(lambda x: 2.**60+x, *args, 0., **opts)
    assert not lost.passed and dict(lost.details)["status"] == "UNKNOWN"


def test_fnuz_output_ftz_canonicalizes_zero():
    env = replace(E4M3FNUZ, output_ftz=True)
    for dtype in (np.float32, np.float64):
        projected = project_env(np.array([-2.**-10, -0.], dtype), env)
        assert projected.view("u4").tolist() == [0, 0]
