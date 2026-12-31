"""Persistent pipeline admission, including broken transition traces."""
from dataclasses import replace
from time import perf_counter
from types import SimpleNamespace

import pytest

from selkie.algebra.resource_fabric import Scope
from selkie.algebra.ring import RingProtocol, RingRole, verify_ring_credits, verify_ring_suite
from selkie.algebra.timeline import synthesize_ring_strategy


def test_credit_suite():
    start = perf_counter()
    verify_ring_suite()
    elapsed = 1000 * (perf_counter() - start)
    print(f"Three persistent tiles, stages 2..5 in {elapsed:.6f} ms")
    assert elapsed < 5


@pytest.mark.parametrize("stages", range(2, 6))
def test_persistent_roles_and_transfers(stages):
    roles = (RingRole("load"), RingRole("store", ("compute",)), RingRole("compute"))
    for k in (0, 1, stages - 1, stages, stages + 1, 2*stages + 1):
        p = RingProtocol(stages, k, persistent_tiles=3, roles=roles, arrivals_per_iter=2,
                         tx_bytes=192, arrival_bytes=(128, 64))
        assert verify_ring_credits(p) is None


@pytest.mark.parametrize("change,k,diagnostic", [
    (dict(flip_on_wrap=False), 4, "missing parity flip on wrap"),
    (dict(reset_parity_on_tile=True), 4, "stale empty parity at acquisition"),
    (dict(skip_short_k=True), 2, "tile drain left pending full slots"),
    (dict(warp_skew=1), 7, "reader warp generation mismatch"),
    (dict(release_on_exit=False), 3, "exit leaked reader credit"),
    (dict(dup_arrive=True), 1, "excess producer arrival"),
])
def test_broken_transitions(change, k, diagnostic):
    with pytest.raises(ValueError, match=f"^{diagnostic}$"):
        verify_ring_credits(RingProtocol(3, k, tx_bytes=512, **change))
    # With zero iterations there are no transitions to corrupt.
    verify_ring_credits(RingProtocol(3, 0, **change))


def test_generation_and_reachability():
    # An even number of wraps leaves parity zero at every tile boundary.
    verify_ring_credits(RingProtocol(3, 6, reset_parity_on_tile=True))
    verify_ring_credits(RingProtocol(4, 1, persistent_tiles=3, flip_on_wrap=False))
    with pytest.raises(ValueError, match="generation"):
        verify_ring_credits(RingProtocol(3, 7, warp_skew=6))
    with pytest.raises(ValueError, match="byte mismatch"):
        verify_ring_credits(RingProtocol(3, 7, tx_bytes=128, arrival_bytes=(127,)))
    with pytest.raises(ValueError, match="incomplete arrivals"):
        verify_ring_credits(RingProtocol(3, 7, arrivals_per_iter=2, arrival_bytes=(0,)))
    with pytest.raises(ValueError, match="wait dependency cycle"):
        verify_ring_credits(RingProtocol(3, 1, readers=1,
                            roles=(RingRole("load", ("compute",)), RingRole("compute"))))
    with pytest.raises(ValueError, match="exploration bound exhausted"):
        verify_ring_credits(RingProtocol(5, 11, max_steps=10))


def test_ring_strategy_proof_progress_and_cost():
    def choose(scope, cost, **kw):
        engine = SimpleNamespace(engine_id="gpu", forward_progress_scope=scope)
        return synthesize_ring_strategy(SimpleNamespace(engines=(engine,)),
                                        barrier_step_us=5., ring_step_us=cost, **kw)

    valid = RingProtocol(3, 7)
    assert choose(Scope.DEVICE, 1.) == choose(Scope.DEVICE, 1., protocol=None) == ("persistent_ring", 1.)
    assert choose(Scope.DEVICE, 1., protocol=valid) == ("persistent_ring", 1.)
    assert choose(Scope.TG, 1., protocol=valid) == choose(Scope.DEVICE, 5., protocol=valid) == ("barrier", 5.)
    with pytest.raises(ValueError, match="arrival"):
        choose(Scope.DEVICE, 1., protocol=replace(valid, dup_arrive=True))
    with pytest.raises(ValueError, match="exhausted"):
        choose(Scope.DEVICE, 1., protocol=replace(valid, max_steps=1))
