"""Independent differential anchors, perturbation controls and error diagnostics."""
import numpy as np
import pytest

from selkie.algebra.fidelity import gamma_rational
from selkie.numcheck.adjoint import (
    check_anchored_adjoint, check_surrogate_fd, recommended_fd_step,
)
from selkie.numcheck.bank import project_interior
from selkie.numcheck.cases import priority_cases
from selkie.numcheck.invariants import (
    check_backward_support, check_delta_stability, check_multistep_drift, check_replay,
)
from selkie.numcheck.oracle import (
    check_atomic_policy, compare_tensors, condition_bound, kl_metrics, ulp_distance,
)
from selkie.numcheck.types import AtomicPolicy, Tier


def test_shared_wrong_scale_needs_independent_anchor():
    a = np.array([[1., 2., -3.], [-.5, 1., .5]])
    x, v, u = np.arange(3.), np.array([1., -1., 1.]), np.array([1., -1.])

    def jvp(z, tangent):
        return a @ tangent

    def vjp(z, cotangent):
        return a.T @ cotangent

    clean = check_anchored_adjoint(jvp, vjp, x, v, u, ref_vjp=vjp, surrogate=lambda z: a @ z)
    assert clean.passed
    for anchor in (dict(ref_vjp=vjp), dict(surrogate=lambda z: a @ z)):
        bad = check_anchored_adjoint(lambda z, d: 2 * jvp(z, d),
                                     lambda z, c: 2 * vjp(z, c), x, v, u, **anchor)
        assert dict(bad.details)["adjoint_error"] == pytest.approx(0., abs=1e-12)
        assert not bad.passed and bad.max_error > 1.
    with pytest.raises(ValueError):
        check_anchored_adjoint(jvp, vjp, x, v, u)
    biased = check_anchored_adjoint(jvp, vjp, x, v, u, surrogate=lambda z: a @ z,
                                    candidate_primal=lambda z: a @ z + 1.)
    assert not biased.passed and dict(biased.details)["primal_error"] > 1


def test_full_fd_anchor_detects_error_orthogonal_to_cotangent():
    def doubled(z, direction):
        return 2 * direction

    v, u = np.ones(2), np.array([1., -1.])
    record = check_anchored_adjoint(doubled, doubled, np.zeros(2), v, u,
                                    surrogate=lambda z: z)
    details = dict(record.details)
    assert details["adjoint_error"] == details["fd"] == details["pullback"] == 0.
    assert details["adjoint_scale"] == pytest.approx(np.sqrt(8))
    assert not record.passed and details["jvp_error"] == pytest.approx(np.sqrt(2))
    unconverged = check_surrogate_fd(lambda z: z**3, lambda z, c: .25*c, np.zeros(2), v, u, h=1.)
    assert not unconverged.passed and dict(unconverged.details)["convergence_error"] > 1.


def test_surrogate_uses_continuous_primal_at_quantized_commit():
    spec = next(c for c in priority_cases() if c.name == "kv_quant_commit")
    inputs, _ = spec.make_inputs(7, dict(spec.default_shape), (0, 7))
    op = spec.make_candidate()
    records = [record for record, _, _ in spec.probes(
        op, inputs, op(inputs), spec.make_reference()(inputs), Tier.QUICK, ("adjoint",))]
    assert {r.name for r in records} == {"surrogate_fd", "anchored_adjoint"}
    assert all(r.passed for r in records)
    x = project_interior(np.array([.5, 1.5, -1.5]), scale=1.)
    v = np.ones_like(x)
    assert check_surrogate_fd(spec.surrogate_primal, lambda z, c: c, x, v, v, cell=np.rint).passed
    with pytest.raises(TypeError):
        check_surrogate_fd(lambda z: np.rint(z).astype(np.int64), lambda z, c: c, x, v, v)


def test_cell_quartering_and_convergence():
    def probe(value):
        return check_surrogate_fd(lambda z: z*z, lambda z, c: 2*z*c,
                                  [value], [1.], [1.], cell=np.rint)

    near = probe(.5 - 1.e-7)
    assert near.passed and dict(near.details)["quarterings"] == 3
    assert dict(near.details)["convergence_error"] < 1e-8
    kink = probe(.5)
    assert not kink.passed and dict(kink.details)["quarterings"] == 10
    # The h/2 difference alone agrees with this deliberately incorrect pullback.
    bad = check_surrogate_fd(lambda z: z**3, lambda z, c: c * .25, [0.], [1.], [1.], h=1.)
    assert not bad.passed and dict(bad.details)["convergence_error"] > .5
    assert [recommended_fd_step(name) for name in ("fp64", "fp32", "fp16", "tf32", "bf16")] == [
        2.e-6, 5.e-3, 2.**-4, 2.**-4, 2.**-2]


def test_support_and_state_schedules_detect_transient_error():
    x = np.arange(5.)
    u = np.ones_like(x)
    assert check_backward_support(lambda z, c: c, x, u, 3).passed
    assert not check_backward_support(lambda z, c: np.roll(c, 1), x, u, 3).passed

    def step(state, g):
        return state + g

    for steps in (2, 4, 16):
        assert check_multistep_drift(step, step, x, u, steps=steps).passed
        bad = check_multistep_drift(lambda state, g: state + 2*g, step, x, u, steps=steps)
        assert not bad.passed and dict(bad.details)["worst_step"] % 4 == 1


def test_delta_negative_eigenvalue_and_instability():
    state, key = np.eye(3), np.ones(3)

    def step(s, k, beta):
        return s - beta * np.outer(s @ k, k)

    assert check_delta_stability(step, state, key, .5).passed
    assert not check_delta_stability(step, state, key, .8).passed
    assert not check_delta_stability(lambda s, k, beta: s, state, key, .5).passed


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_ordered_bits_and_signed_zero(dtype):
    a = np.array([-1., 1.], dtype)
    assert ulp_distance(a, np.nextafter(a, dtype(0))) == 1
    tiny = np.nextafter(dtype(0), dtype(1))
    assert ulp_distance(-tiny, tiny) == 2
    assert ulp_distance(dtype(-0.), dtype(0.)) == 0
    assert not compare_tensors(dtype(-0.), dtype(0.), bit_exact=True)["passed"]


def test_bfloat_bits_and_condition_bound():
    a = np.array([0x8000, 0xbf80, 0x8001], np.uint16)
    b = np.array([0x0000, 0xbf81, 0x0001], np.uint16)
    assert ulp_distance(a, b, bf16=True) == 2
    assert ulp_distance([1.], [1. + 2.**-7], bf16=True) == 1
    bound = condition_bound([[1., -1.]], [[2., 2.], [0., 1.]], c_arch=2., bits=24,
                            eta_subnormal=1.e-9, e_fence=2.e-9)
    np.testing.assert_allclose(bound, 2. * np.sqrt(2) * 2.**-24 * np.array([[4., 1.]]) + 3.e-9)


def test_split_dot_bound_includes_longest_partition_and_reduction():
    a = np.arange(-3., 4.)[None]
    b = np.stack([np.ones(7), np.arange(7.)])
    ordinary = condition_bound(a, b, bits=53, e_fence=1.e-16)
    split = condition_bound(a, b, bits=53, e_fence=1.e-16, split_k=4)
    factor = gamma_rational((7 + 4 - 1) // 4 + 4 - 1, 53)
    assert split[0, 0] == 1.60872115546023e-14
    np.testing.assert_allclose(split, ordinary + float(factor) * (abs(a) @ abs(b).T), rtol=1.e-14, atol=0.)
    with pytest.raises(ValueError):
        condition_bound(a, b, split_k=0)


def test_tensor_nonfinite_handling_and_coordinates():
    x = np.array([np.inf, -np.inf, np.nan])
    assert not compare_tensors(x, x)["passed"]
    assert compare_tensors(x, x, allow_nonfinite=True)["passed"]
    assert not compare_tensors(-x, x, allow_nonfinite=True)["passed"]
    assert np.isinf(kl_metrics(x, x)["kl_mbpb"])
    assert kl_metrics([-1000., 1000.], [1000., -1000.])["kl_nats"] == pytest.approx(2000.)
    report = compare_tensors([[2., .5]], [[1., 0.]], atol=.25, rtol=1.)
    assert report["ratio"] == 2. and report["worst_coord"] == (0, 1)


def test_wide_id_difference_survives_float_diagnostics():
    ids = np.array([2**63 - 1, 2**53 + 1], np.int64)
    report = compare_tensors(ids, ids - 1)
    assert not report["passed"] and report["max_abs"] == 1. and report["rel_l2"] > 0.
    assert not compare_tensors(ids.astype(float), ids, atol=1e6)["passed"]
    assert not compare_tensors([5.], [5])["passed"]


def test_atomic_sums_use_independent_mass_and_singletons():
    policy = AtomicPolicy.BOUNDED_ATOMIC_SUM
    assert not check_atomic_policy([[42.]] * 3, policy, terms=[[1.]]).passed
    big = 2.**24
    terms = np.array([[big, -big, 1.], [-big, big, -1.], [.1, 0., 0.], [0., 0., 0.]])
    ref = terms.sum(-1)
    result = ref.astype(np.float32)

    def check(runs, **options):
        return check_atomic_policy(runs, policy, terms=terms, fan_in=[3, 3, 1, 0], **options)

    # A deterministic, locally plausible error still violates global mass.
    drift = result.copy()
    drift[0] += 1.
    assert not check([drift] * 3).passed
    assert not check([drift] * 3, expected=ref).passed
    # Reordering can cancel the first two contributions in the opposite order.
    reordered = terms.astype(np.float32)[:, [0, 2, 1]].sum(-1)
    assert check([reordered, result, result]).passed
    assert check([result] * 3, expected=ref).passed
    for index in (2, 3):
        altered = result.copy()
        altered[index] = np.nextafter(altered[index], np.float32(-1.))
        assert not check([altered] * 3).passed
    for count in (1, 2):
        with pytest.raises(ValueError):
            check([result] * count)
        assert check([result] * count, partial=True).passed
        assert not check([drift] * count, partial=True).passed


def test_replay_rejects_stale_control_after_rebinding():
    a, b, c, d = np.arange(8.).reshape(4, 2)
    outputs = iter((a, b, a, c, c, a))
    assert not check_replay(lambda x: next(outputs), a, b, c, d).passed


def test_backward_support_checks_nonfinite_live_gradient():
    x = np.ones(2)
    result = check_backward_support(lambda z, u: np.array([np.nan, 0.]), x, x, 1)
    assert not result.passed and np.isinf(result.max_error)
