"""Strict crossing, confirmation and quarantine hysteresis."""
from dataclasses import replace
import math

import numpy as np
import pytest

from selkie.runtime.learn_contracts import MatchedBlock, MonitorRecord, SafetyProof
from selkie.runtime.learn_monitor import (
    PromotionRollbackSentinel, exact_rademacher_arl, observe_monitor, start_monitor,
)
from selkie.target import CusumDriftState


D = "1"*64
PROOF = SafetyProof(True, True, 0, None, True, 0, True, True, True, True, D)


def monitor(**options):
    defaults = dict(context_digest=D, checkpoint_digest="2"*64, selected_digest="3"*64, mu0=0., sigma=.02)
    return start_monitor(**(defaults | options))


def confirm(b, proof=PROOF):
    return MatchedBlock("ABBA", (1200, b, b, 1200), (1, 2, 3, 4), D, True, True, (proof,))


def test_exact_threshold_and_arl():
    m = monitor()
    assert abs(m.h - .18420680743952367) < 1e-14
    assert abs(exact_rademacher_arl(m.h) - 344710) < 1
    assert MonitorRecord.from_dict(m.to_dict()) == m
    assert observe_monitor(replace(m, h=.01), .02).status == "active"
    for z in (math.nan, math.inf, -math.inf):
        rollback = observe_monitor(m, z)
        assert rollback.status == "rollback" and rollback.n == 1
        assert observe_monitor(rollback, 0.) is rollback
    for change in (dict(context_digest="bad"), dict(sigma=0), dict(nu=0), dict(arl0=1),
                   dict(variance_factor=.9), dict(mu0=math.nan)):
        with pytest.raises(ValueError):
            monitor(**change)


def test_regression_delay():
    rng = np.random.default_rng(4902)
    delays = []
    m = monitor()
    for trace in rng.choice([.03, .07], size=(3000, 12)):
        s = m
        for z in trace:
            s = observe_monitor(s, float(z))
            if s.status == "rollback":
                break
        delays.append(s.n)
    assert np.mean(delays) <= 8 and np.percentile(delays, 95) <= 9


def test_contention_and_quarantine():
    drift = CusumDriftState(s_pos=.1)
    snapshot = drift.to_dict()
    s = PromotionRollbackSentinel(monitor())
    assert s.observe_timing(.20).action == "confirm_needed"
    keep = s.disambiguate_with_abba(confirm(1080))
    assert keep.action == "keep_contention" and keep.route_to_cusum and keep.drift_residual > 0
    assert keep.monitor.status == "active" and keep.monitor.u == 0
    assert drift.to_dict() == snapshot
    for b, reason in ((1220, "regression"), (1182, "ambiguous_confirm")):
        s = PromotionRollbackSentinel(monitor())
        assert s.observe_timing(.20).monitor.status == "rollback"
        decision = s.disambiguate_with_abba(confirm(b))
        assert decision.action == "rollback" and decision.quarantined and not decision.route_to_cusum
        assert decision.reasons == (reason,) and (D, "3"*64) in s.quarantined_candidates
        assert s.disambiguate_with_abba(confirm(1080)).quarantined
        for _ in range(32):
            assert not s.can_reconsider(fresh_comparison_index=2, prior_comparison_index=1)
            s.record_clean_baseline_block()
        for index in (None, 0, 1):
            assert not s.can_reconsider(fresh_comparison_index=index, prior_comparison_index=1)
        assert s.can_reconsider(fresh_comparison_index=2, prior_comparison_index=1)


@pytest.mark.parametrize("failure", ["wipe_ok", "parity_ok"])
def test_immediate_rollback(failure):
    s = PromotionRollbackSentinel(monitor(), clean_baseline_blocks=50)
    bad = replace(PROOF, **{failure: False})
    action = s.observe_safety(bad)
    assert action.quarantined and action.action == "rollback" and action.monitor.u == 0.
    assert s.clean_baseline_blocks == 0 and not action.route_to_cusum
    assert PromotionRollbackSentinel(monitor()).disambiguate_with_abba(confirm(1000, bad)).quarantined
