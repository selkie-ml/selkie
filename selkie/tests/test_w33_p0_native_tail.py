"""CPU checks for exact stochastic rejection auditing in selkie.speculate."""

import numpy as np
import pytest

from selkie.speculate import (
    DEFAULT_ROUND_COSTS,
    audit_stochastic_rejection_kl,
    target_nucleus,
)


def test_default_round_costs_export_and_legacy_alias():
    import selkie.speculate as sp
    from selkie.speculate.types import _legacy_alias

    assert sp.DEFAULT_ROUND_COSTS is DEFAULT_ROUND_COSTS
    _legacy_alias.cache_clear()
    with pytest.warns(DeprecationWarning, match="DEFAULT_ROUND_COSTS"):
        assert sp.M5U_DRAFT_COSTS is DEFAULT_ROUND_COSTS


def test_stochastic_rejection_enumerates_adaptive_prefixes():
    report = audit_stochastic_rejection_kl()
    assert report["passed"] and report["cases"] > 2
    assert report["max_mass_error"] < 1e-12
    assert 0 <= report["max_kl_mbpb"] <= 1e-12
    assert report["off_shortlist_max_q"] == 0.
    assert report["negative_control_caught"]
    assert report["negative_control_kl_mbpb"] > 1e-12
    biased = audit_stochastic_rejection_kl(residual_bias=.01)
    assert not biased["passed"] and biased["max_mass_error"] > 1e-12
    assert biased["max_kl_mbpb"] == pytest.approx(report["negative_control_kl_mbpb"])


def test_stochastic_rejection_crossing_tie_off_list_residual_and_eos():
    # The third token crosses the cutoff. Its tied successor is excluded.
    logits = .8 * np.log([4., 3., 2., 2.])
    np.testing.assert_allclose(target_nucleus(logits, .8, .8), np.array([4., 3., 2., 0.]) / 9,
                               rtol=0, atol=1e-12)
    visited = []

    def target(prefix):
        assert 2 not in prefix
        return logits

    def proposal(prefix):
        visited.append(prefix)
        ids = [0, 3] if not prefix else [1 - prefix[-1], 2]
        q = np.zeros(4)
        q[ids] = [.6, .4]
        return ids, q

    result = audit_stochastic_rejection_kl(target, proposal, depth=2, terminal_ids=(2,),
                                           temperature=.8, top_p=.8)
    assert visited == [(), (0,), (1,)]  # Includes residual-only branch (1,).
    assert result["cases"] == 6 and result["passed"]
    assert result["negative_control_caught"]


def test_stochastic_rejection_fails_on_shortlist_leak_even_if_law_is_exact():
    result = audit_stochastic_rejection_kl(
        lambda prefix: np.zeros(4), lambda prefix: ([1, 2], [.1, .4, .5, 0.]), depth=2)
    assert result["max_mass_error"] < 1e-12 and result["off_shortlist_max_q"] == .1
    assert not result["passed"]
