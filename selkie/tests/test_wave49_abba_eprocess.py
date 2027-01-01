"""Matched-block identities, lifetime control and the rewrite boundary."""
from dataclasses import replace
import math
import random
import sys

import numpy as np
import pytest

from selkie.counters import KernelCounterRecord, ResidualCalibrator
from selkie.lower.counter_guided import diagnose_rewrites
from selkie.lower.learn_verify import (
    MIXTURE_FRACTIONS, TAU_DEFAULT, EmpiricalKellyAbbaGate, SequentialAbbaGate,
    block_log_contrast, check_dvfs_asymmetry, compute_pilot_envelope, draw_block_order,
    evaluate_safety_proof, lifetime_alpha, lifetime_log_threshold, log_mixture_wealth,
    verify_learning_rewrite,
)
from selkie.runtime.learn_contracts import CandidateRef, ComparisonRequest, MatchedBlock, SafetyProof
from selkie.target import SYNTHETIC_M5U_PROFILE as PROFILE


D = "a" * 64
PROOF = SafetyProof(True, True, 0, None, True, 0, True, True, True, True, D)
A = CandidateRef(D, "b"*64, "c"*64, True)
B = CandidateRef(D, "d"*64, "e"*64, True)
REQUEST = ComparisonRequest(A, B, D, TAU_DEFAULT, .25, 1)


def block(speed=1.2, order="ABBA"):
    return MatchedBlock(order, tuple(round(1e9 / (speed if x == "B" else 1)) for x in order),
                        (0, 1, 2, 3), D, True, True, (PROOF,))


def run(gate, speed=1.2, count=64):
    s = gate.begin(REQUEST)
    for i in range(count):
        s = gate.observe(s, block(speed, "ABBA" if i % 2 == 0 else "BAAB"))
        if s.status != "pending":
            break
    return s


def test_affine_and_quadratic_drift_and_coin():
    for rng in (np.random.default_rng(49), random.Random(49)):
        orders = [draw_block_order(rng) for _ in range(2000)]
        assert 900 < orders.count("ABBA") < 1100
    for q in (0., .09):
        t = tuple(math.exp(12 + .32*j + q*j*j) for j in range(4))
        a, b = [block_log_contrast(replace(block(order=o), slot_ns=t)) for o in ("ABBA", "BAAB")]
        assert abs(a + b) < 1e-12 and abs(a + 2*q) < 1e-12
    for slots in ((1, 2, 3), (0, 1, 1, 1), (1, 1, math.inf, 1)):
        with pytest.raises(ValueError):
            block_log_contrast(replace(block(), slot_ns=slots))
    for starts in ((1, 0, 2, 3), (0, 1, 2, 6), (0, 1, math.nan, 3)):
        with pytest.raises(ValueError):
            block_log_contrast(replace(block(), start_ns=starts))


@pytest.mark.parametrize("rho", [-.5, 0., .5, .9])
def test_ar_variance(rho):
    z = np.random.default_rng(49).standard_normal((4, 100_000))
    for i in range(1, 4):
        z[i] = rho*z[i-1] + math.sqrt(1-rho*rho)*z[i]
    x = .5 * (z[1] + z[2] - z[0] - z[3])
    assert x.var() == pytest.approx(1 - rho/2 - rho**2 + rho**3/2, rel=.02)


def test_lifetime_and_fail_closed():
    assert lifetime_alpha(2) == lifetime_alpha(1)/4
    assert lifetime_log_threshold(1) == pytest.approx(-math.log(lifetime_alpha(1)))
    assert log_mixture_wealth((1000., 1000.)) == pytest.approx(1000.)
    for k, alpha in ((0, .1), (1, 1.), (2, 0.)):
        with pytest.raises(ValueError):
            lifetime_log_threshold(k, alpha)
    gate = SequentialAbbaGate()
    for m in (math.inf, math.nan, TAU_DEFAULT, 0.):
        s = gate.begin(replace(REQUEST, envelope=m))
        assert s.status == "unbounded_latency" and not any(s.log_wealth)
    for change in (dict(order="AAAA"), dict(proofs=()), dict(telemetry_ok=False),
                   dict(state_matched=False), dict(context_digest="c"*64),
                   dict(proofs=(PROOF, replace(PROOF, context_digest="b"*64))),
                   dict(proofs=(replace(PROOF, finite=False),))):
        s = gate.begin(REQUEST)
        assert gate.observe(s, replace(block(), **change)) == replace(s, status="aborted")
    s = gate.begin(REQUEST)
    for speed in (.001, 10):
        assert gate.observe(s, block(speed)) == replace(s, status="aborted")
    s = run(gate)
    assert s.status == "crossed" and gate.dvfs_ok(s) and gate.unclipped_max_ok(s)
    assert gate.observe(s, block()).status == "aborted"
    assert not check_dvfs_asymmetry([0., 0.], [-.1, -.1])[0]


def test_bounded_campaigns_and_power():
    # Vectorized Ville paths. Check against the actual sequential service below.
    rng = np.random.default_rng(4901)
    shape = (2500, 40)
    abba = rng.integers(2, size=shape).astype(bool)
    noise = rng.uniform(-.025, .025, (*shape, 4))
    time = np.linspace(0, 1, 4*shape[1]).reshape(-1, 4)
    def contrast(t):
        return (.5 * (t[..., 1] + t[..., 2] - t[..., 0] - t[..., 3])) * np.where(abba, 1, -1)

    def crossings(x):
        assert np.max(abs(x)) < REQUEST.envelope
        wealth = np.zeros(shape)
        for r in MIXTURE_FRACTIONS:
            inc = np.log1p(-r/(REQUEST.envelope + TAU_DEFAULT) * (x + TAU_DEFAULT))
            wealth += np.exp(inc.cumsum(axis=1))/len(MIXTURE_FRACTIONS)
        return np.log(wealth) >= lifetime_log_threshold(1) + 1e-12

    ar = noise.copy().reshape(len(noise), -1)
    for j in range(1, ar.shape[1]):
        ar[:, j] += .5*ar[:, j-1]
    regimes = [noise + math.log1p(s)*time for s in (0., .05, .10, .20, -.10)]
    regimes += [noise + math.log(1.15)*(time > .47), ar.reshape(noise.shape)]
    for t in regimes:
        assert crossings(contrast(t)).any(axis=1).mean() <= .005
    # A jump after the first B biases BAAB by -J/2, leaving ABBA flat.
    gear = np.where(abba[..., None], [0, 0, .24, .24], [0, .24, .24, .24])
    x = contrast(gear)
    assert crossings(x).any()
    assert not check_dvfs_asymmetry(x[abba], x[~abba])[0]
    for row, orders in zip(x[:50], abba[:50]):
        gate = SequentialAbbaGate()
        s = gate.begin(REQUEST)
        for value, order in zip(row, orders):
            s = gate.observe(s, block(math.exp(-value), "ABBA" if order else "BAAB"))
            if s.status != "pending":
                break
        assert not (s.status == "crossed" and gate.dvfs_ok(s))
    power = crossings(contrast(noise) - math.log(1.2))
    assert power.any(axis=1).mean() >= .95 and np.median(power.argmax(axis=1) + 1) <= 30
    assert crossings(np.full(shape, block_log_contrast(block())))[0].argmax() + 1 == run(SequentialAbbaGate()).n_blocks


def test_spike_trap_and_predictable_kelly():
    control = np.array([-.0455]*99 + [7.56])
    assert control.mean() == pytest.approx(.030555)
    assert np.clip(control, -.05, .05).mean() == pytest.approx(-.044545)
    for gate in (SequentialAbbaGate(), EmpiricalKellyAbbaGate()):
        s = gate.observe(gate.begin(REQUEST), block(1.05))
        bomb = replace(block(), slot_ns=(1, math.exp(8), math.exp(8), 1))
        bad = gate.observe(s, bomb)
        assert bad.status == "aborted" and bad.log_wealth == s.log_wealth
    assert compute_pilot_envelope([0., 0., 1.]) == (.01, .12)
    s = run(EmpiricalKellyAbbaGate())
    assert s.status == "crossed" and s.n_blocks == 20 and s.to_estate().log_wealth == s.log_wealth
    assert run(EmpiricalKellyAbbaGate(), 1.05).status == "expired"
    slow = run(EmpiricalKellyAbbaGate(max_blocks=100), 1.05, count=100)
    assert slow.status == "crossed" and slow.n_blocks == 91
    assert run(EmpiricalKellyAbbaGate(), 1.).log_wealth == run(EmpiricalKellyAbbaGate(), 1., 1).log_wealth


def test_verified_learning_only_adds_rejections():
    cal = ResidualCalibrator(PROFILE)
    def report(us, spill):
        r = KernelCounterRecord("proj6", "proj6", "in_situ_whole_graph", us, stack_spill_gbs=spill)
        return cal.attribute([r], total_obs_us=us)
    before = report(100, 100)
    proposal, = diagnose_rewrites(before, PROFILE)
    evidence = run(SequentialAbbaGate())
    opts = dict(proof=PROOF, evidence=evidence, checkpoint_digest=D, dvfs_ok=True,
                expected_comparison_digest=evidence.comparison_digest, expected_context_digest=D)
    def verify(us=90, spill=0, **kwargs):
        return verify_learning_rewrite(before, report(us, spill), proposal, PROFILE, **(opts | kwargs))
    assert verify().accepted
    for name in ("expected_comparison_digest", "expected_context_digest", "dvfs_ok"):
        with pytest.raises(TypeError, match=name):
            verify_learning_rewrite(before, report(90, 0), proposal, PROFILE,
                                    **{k: v for k, v in opts.items() if k != name})
    for value in (None, "invalid", "f" * 64):
        assert not verify(expected_comparison_digest=value).accepted
        assert not verify(expected_context_digest=value).accepted
    for value in (False, None, 1):
        assert not verify(dvfs_ok=value).accepted
    assert not verify(spill=80).accepted
    assert "whole_graph_speedup" in verify(100, allow_neutral_timing_for_spill_cleanup=True).rejection_reasons
    assert not verify(100, min_speedup_pct=0).accepted
    assert "checkpoint_missing" in verify(checkpoint_digest="bad").rejection_reasons
    assert "evidence_pending" in verify(evidence=None).rejection_reasons
    for change in (dict(log_wealth=(0.,)*4), dict(status="aborted"), dict(envelope=math.inf),
                   dict(log_wealth=(math.nan,)*4), dict(tau=0)):
        assert "evidence_invalid" in verify(evidence=replace(evidence, **change)).rejection_reasons
    for change in (dict(finite=False), dict(parity_ok=False), dict(max_ulp=1), dict(leaked_bytes=1),
                   dict(coverage_ok=False), dict(real_bindings=False), dict(isolation_ok=False),
                   dict(resources_ok=False), dict(wipe_ok=False), dict(context_digest=None)):
        assert "hard_gate_failed" in verify(proof=replace(PROOF, **change)).rejection_reasons
    for kl in (math.inf, math.nan, None, .2):
        assert not evaluate_safety_proof(replace(PROOF, kl_mbpb=kl), max_kl_mbpb=.1)[0]
    assert not evaluate_safety_proof(None)[0]
    assert not evaluate_safety_proof(replace(PROOF, kl_mbpb=math.nan))[0]
    assert not {"torch", "mlx"} & sys.modules.keys()
