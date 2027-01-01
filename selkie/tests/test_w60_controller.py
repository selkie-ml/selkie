"""Deterministic controller lifecycle, evidence, isolation and cleanup."""
import math
import os

import pytest

from selkie.runtime import w60_controller as runtime
from selkie.runtime.w60_controller import (
    ALPHA_DEFAULT, FAULT_EMPTY, MIN_CLEAN_BLOCKS, S_MAX, TAU_DEFAULT, ControllerState,
    DeterministicCostModel, EpisodeArena, LinearExcessMonitor, ReprobeEvidence, VilleEProcess,
    W60Controller, beta_binomial_cap_r, cooldown_blocks, lifetime_alpha, log_lifetime_threshold,
    saf_upper_bound, should_early_abort, sse_cadence_mode,
)


ON = ControllerState.SPEC_ON
LOCKED = ControllerState.EXACT_LOCKED
PROBING = ControllerState.REPROBE
TERMINAL = ControllerState.EXACT_TERMINAL
COST = DeterministicCostModel(7, 1, 10, 3)


def controller(**kwargs):
    arena = EpisodeArena("episode-private", "tenant-private", 3, 64)
    kwargs.setdefault("dvfs_bias_j_over_4", 0.01)
    return W60Controller(arena, COST, site_id=7, **kwargs)


def poison(arena):
    arena.write_retry_id(0, 0x12345678)
    arena.write_retry_id(arena.cap_r, 0xFFFFFFFF)
    arena.stage_bytes(2, b"secret")
    arena.staged_journal[-1] = 255


def assert_clean(arena):
    assert arena.retry_ids == bytes((arena.cap_r + 1)*4)
    assert arena.staged_journal == bytes(arena.journal_bytes)
    assert arena.retry_count == arena.retry_hwm == arena.staged_hwm == 0
    assert not arena.retry_overflow
    assert arena.fault_slot == [0]*4


def dual_pass(evidence):
    for _ in range(200):
        evidence.commit_bets(1.0, 1.0)
        evidence.observe(0.2, 0.0)
    assert evidence.can_promote()


def test_promotion_lifecycle_and_comparison_identity():
    c = controller(w0=1, w_max=2)
    assert c.state is ON and c.arena.get_site_mode(7) == "spec"
    assert c.begin_reprobe() is None
    assert c.record_exact_block(100) is ON and c.clean_blocks == 0
    assert c.observe_step(1) is LOCKED
    assert c.arena.get_site_mode(7) == "exact"
    assert c.record_exact_block(31) is LOCKED and c.begin_reprobe() is None
    assert c.record_exact_block() is LOCKED and c.clean_blocks == MIN_CLEAN_BLOCKS == 32
    e = c.begin_reprobe()
    assert c.state is PROBING and e.comparison_k == 1
    assert c.begin_reprobe() is None and c.arena.get_site_mode(7) == "exact"
    with pytest.raises(ValueError):
        c.finish_reprobe(ReprobeEvidence(1, dvfs_bias_j_over_4=0))
    dual_pass(e)
    assert c.finish_reprobe(e) is ON and c.arena.get_site_mode(7) == "spec"
    assert c.excess_monitor.value == c.trip_monitor.value == c.clean_blocks == 0
    assert c.observe_step(1) is LOCKED
    c.record_exact_block(32)
    second = c.begin_reprobe()
    assert second.comparison_k == 2 and second.e_x.wealth == second.e_i.wealth == 1
    with pytest.raises(ValueError):
        c.finish_reprobe(e)
    dual_pass(second)
    poison(c.arena)
    assert c.finish_reprobe(second, contention_detected=True) is LOCKED
    assert c.failed_reprobes == 1 and c.clean_blocks == 0
    assert_clean(c.arena)
    assert c.arena.get_site_mode(7) == "exact"


def test_bounded_adversarial_reprobes_and_backoff():
    c = controller()
    assert c.observe_step(1) is LOCKED
    attempts = []
    for step in range(1, 10001):
        c.record_exact_block()
        e = c.begin_reprobe()
        if e is not None:
            attempts.append(step)
            poison(c.arena)
            assert c.finish_reprobe(e) is (TERMINAL if len(attempts) == 3 else LOCKED)
            assert_clean(c.arena)
            assert c.clean_blocks == 0
        assert c.observe_step(1) in (LOCKED, TERMINAL)
        assert c.arena.get_site_mode(7) == "exact"
    assert attempts == [32, 96, 224]
    assert c.comparison_k == c.failed_reprobes == S_MAX == 3
    assert c.state is TERMINAL and c.arena.wiped
    assert c.begin_reprobe() is None
    assert c.finish_reprobe(ReprobeEvidence()) is TERMINAL


def test_success_does_not_replenish_lifetime_cap():
    # Repeated successful promotions still consume the lifetime reprobe budget (P0 #2).
    c = controller(s_max=2)
    c.observe_step(1)
    c.record_exact_block(32)
    ev1 = c.begin_reprobe()
    dual_pass(ev1)
    assert c.finish_reprobe(ev1) is ON
    assert c.reprobes_used == 1 and c.failed_reprobes == 0
    c.observe_step(1)
    # Backoff grows with reprobes_used (now 1 -> 64 blocks, not 32).
    c.record_exact_block(63)
    assert c.begin_reprobe() is None
    c.record_exact_block()
    ev2 = c.begin_reprobe()
    dual_pass(ev2)
    assert c.finish_reprobe(ev2) is ON
    assert c.reprobes_used == 2 and c.failed_reprobes == 0
    # Next trip locks straight into EXACT_TERMINAL (zero further reprobes).
    assert c.observe_step(1) is TERMINAL
    assert c.begin_reprobe() is None
    assert c.reprobes_used == 2 and c.comparison_k == 2


def test_adversarial_promote_then_trip_loop_bounded():
    c = controller(s_max=3)
    promotions = 0
    for _ in range(1000):
        if c.state is ON:
            c.observe_step(1)
        elif c.state is LOCKED:
            c.record_exact_block(1)
            ev = c.begin_reprobe()
            if ev is not None:
                dual_pass(ev)
                if c.finish_reprobe(ev) is ON:
                    promotions += 1
        else:
            break
    assert promotions == S_MAX == 3
    assert c.state is TERMINAL and c.reprobes_used == S_MAX and c.begin_reprobe() is None


def test_lifetime_and_capacity_bounds():
    assert ALPHA_DEFAULT == 0.0025 and TAU_DEFAULT == math.log(1.02)
    assert lifetime_alpha(1) == pytest.approx(6 * ALPHA_DEFAULT / math.pi**2)
    assert lifetime_alpha(10) == pytest.approx(lifetime_alpha(1) / 100)
    assert sum(lifetime_alpha(k) for k in range(1, 10001)) < ALPHA_DEFAULT
    assert [cooldown_blocks(s) for s in (0, 1, 2, 7, 10000)] == [32, 64, 128, 4096, 4096]
    assert cooldown_blocks(3, 7, 50) == 50
    assert cooldown_blocks(61, 1, 2**62) == 2**61
    assert cooldown_blocks(63, 1, 2**62) == 2**62
    assert saf_upper_bound(0.1, 0.25, 0.01) == pytest.approx(1.26)
    assert not should_early_abort(1, 10, 1, 4, 0.2)
    assert should_early_abort(2, 10, 1, 4, 0.2)
    assert not should_early_abort(4, 10, 0, 4, 0.2)
    assert should_early_abort(0, 10, 5, 4, 0.2)
    assert beta_binomial_cap_r(0, 1, 1) == 0
    assert beta_binomial_cap_r(10, 0, 1) == 1
    assert beta_binomial_cap_r(100, 0.11, 1.5) == 17
    assert beta_binomial_cap_r(100, 0.11, 1.5, 30) == 30
    assert beta_binomial_cap_r(10, 0.9, 2) == 10
    assert sse_cadence_mode(True) == "EXACT_LOCKED"
    assert sse_cadence_mode(False) == "QUANTIZED_CADENCE"
    for fn, args in ((lifetime_alpha, (0,)), (lifetime_alpha, (1, math.nan)),
                     (cooldown_blocks, (-1,)), (cooldown_blocks, (0, 0)),
                     (cooldown_blocks, (0, 2, 1)), (saf_upper_bound, (-1,)),
                     (should_early_abort, (1, 0, 2, 4, 0.2)), (beta_binomial_cap_r, (4, 2, 1))):
        with pytest.raises(ValueError):
            fn(*args)


def test_ville_bets_and_simultaneous_evidence():
    process = VilleEProcess()
    assert process.update(1, 0.5, 2) == pytest.approx(1.5)
    for d, lam, bound in ((0, 1, 0), (0, 0, 1), (0, -1, 1), (0, 1, 2), (-2, 1, 1),
                          (math.nan, 1, 1), (0, math.inf, 1), (0, 1, math.inf)):
        with pytest.raises(ValueError):
            process.update(d, lam, bound)
        assert process.wealth == pytest.approx(1.5)
    assert process.update(-2, 0.5, 2) == 0
    # Log-space wealth handles huge valid compounding and tiny alpha without overflow/div0.
    huge = VilleEProcess()
    for _ in range(1000):
        huge.update(1.0, 1.0, 1.0)
    assert huge.log_wealth > 600.0
    tiny_alpha = ReprobeEvidence(2, alpha=5e-324, dvfs_bias_j_over_4=0.0)
    assert math.isfinite(log_lifetime_threshold(2, 5e-324))
    assert not tiny_alpha.can_promote()
    # Reject invalid sub-contract bound_i (0.25 at p_limit=0.05 allows increment -0.95).
    strict_ev = ReprobeEvidence(1, p_limit=0.05, dvfs_bias_j_over_4=0.0)
    with pytest.raises(ValueError):
        strict_ev.commit_bets(1.0, 4.0, bound_i=0.25)
    with pytest.raises(ValueError):
        strict_ev.observe(0.2, 0.0, 1.0, 1.0, 4.0, 0.25)
    # Require predictable commit_bets before observing without inline stakes.
    with pytest.raises(ValueError):
        strict_ev.observe(0.2, 0.0)
    e = ReprobeEvidence(2, tau=0.02, p_limit=0.2, dvfs_bias_j_over_4=0.03)
    e.commit_bets(0.5, 1.0, bound_x=2.0, bound_i=1.0)
    e.observe(0.25, 1)
    assert e.e_x.wealth == pytest.approx(1.1)
    assert e.e_i.wealth == pytest.approx(0.2)
    with pytest.raises(ValueError):
        e.observe(0.3, 1, 1, 1, 2, 1)
    assert e.e_x.wealth == pytest.approx(1.1)
    threshold = 2 / lifetime_alpha(2)
    log_thresh = log_lifetime_threshold(2)
    for high, low in ((e.e_x, e.e_i), (e.e_i, e.e_x)):
        high.wealth, low.wealth = 10 * threshold**2, 1
        assert e.e_x.wealth * e.e_i.wealth > threshold**2
        assert not e.can_promote()
        low.log_wealth = log_thresh
        assert not e.can_promote()
        low.log_wealth = math.nextafter(log_thresh, math.inf)
        assert e.can_promote()
    for bias in (None, -0.1, math.nan, math.inf):
        c = controller(dvfs_bias_j_over_4=bias)
        c.observe_step(1)
        c.record_exact_block(32)
        missing = c.begin_reprobe()
        missing.e_x.wealth = missing.e_i.wealth = 1e10
        assert not missing.can_promote()
        assert c.finish_reprobe(missing) is LOCKED


def test_cost_and_linear_monitors():
    assert COST.linear_excess(0) == pytest.approx(-0.2)
    assert COST.linear_excess(1) == pytest.approx(1.1)
    for costs in ((-1, 0, 1, 0), (0, math.inf, 1, 0), (1, 1, 0, 0), (1, 1, 1, math.nan)):
        with pytest.raises(ValueError):
            DeterministicCostModel(*costs)
    monitor = LinearExcessMonitor(threshold=4, nu=0.25)
    assert not monitor.update(-2).tripped and monitor.value == 0
    assert monitor.update(100).tripped and monitor.value == 99.75
    assert monitor.update(-10).tripped and monitor.value == 89.5
    c = controller(excess_threshold=1000, trip_threshold=1.5)
    assert c.observe_step(1, linear_excess_override=-1) is ON
    assert c.observe_step(1, linear_excess_override=-1) is LOCKED
    assert c.excess_monitor.value == 0 and c.trip_monitor.value == pytest.approx(1.9)
    # Reject booleans consistently instead of treating False as nonfinite.
    for flag in (False, True):
        with pytest.raises(ValueError):
            controller().observe_step(flag)
        with pytest.raises(ValueError):
            controller().observe_step(0, linear_excess_override=flag)


def test_bimodal_linear_slowdown():
    assert 0.95 * 0.92 + 0.05 * 2.80 == pytest.approx(1.014)
    assert 0.95 * math.log(0.92) + 0.05 * math.log(2.80) < -0.027
    c = controller(excess_threshold=3)
    for _ in range(10):
        for ratio in [0.92]*19 + [2.80]:
            c.observe_step(0, linear_excess_override=ratio-1)
    assert c.state is LOCKED and c.excess_monitor.value >= 3 and c.trip_monitor.value == 0


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nonfinite_demotes(value):
    result = LinearExcessMonitor().update(value)
    assert result.nonfinite and result.tripped
    assert controller().observe_step(value, linear_excess_override=0) is LOCKED
    assert controller().observe_step(0, linear_excess_override=value) is LOCKED
    assert controller().observe_step(value) is LOCKED


def test_isolation_full_wipe_and_telemetry():
    c = controller()
    a = c.arena
    b = EpisodeArena("other", "neighbor", 3, 64)
    other = W60Controller(b, COST, site_id=7)
    with pytest.raises(ValueError):
        a.set_site_mode(7, "spec", guard_flag="SPEC_GUARD_OFF")
    with pytest.raises(ValueError):
        a.set_site_mode(7, "SPEC_GUARD_OFF")
    with pytest.raises(ValueError):
        a.stage_bytes(64, b"x")
    with pytest.raises(ValueError):
        a.write_retry_id(-1, 2)
    with pytest.raises(ValueError):
        a.write_retry_id(1, 2**32)
    poison(a)
    assert a.retry_ids[:4] == b"\x78\x56\x34\x12"
    assert a.retry_ids[-4:] == b"\xff"*4
    assert a.retry_count == 4 and a.retry_overflow and a.retry_hwm == 16
    assert a.staged_hwm == 8
    assert_clean(b)
    poison(b)
    c.observe_step(1)
    assert b.get_site_mode(7) == "spec" and a.get_site_mode(7) == "exact"
    a.fault_slot[:] = [1, 2, 3, 4]
    assert c.wipe() and c.state is TERMINAL
    assert_clean(a)
    assert not a.mode_dispatch and a.wiped
    assert c.trip_monitor.value == c.excess_monitor.value == 0
    assert other.state is ON and b.staged_journal[2:8] == b"secret" and any(b.retry_ids)
    telemetry = other.export_telemetry()
    assert set(telemetry) == {"state", "reprobes_used", "comparison_k", "failed_reprobes",
                              "clean_blocks", "fork_stale", "wiped"}
    assert all(type(v) in (int, float, str, bool) for v in telemetry.values())
    assert b.episode_id not in str(telemetry) and b.tenant_id not in str(telemetry)
    assert other.wipe() and other.wipe()
    assert_clean(b)


def test_fault_terminates_including_during_reprobe():
    c = controller()
    poison(c.arena)
    assert c.observe_step(0, safety_fault=True) is TERMINAL
    assert_clean(c.arena)
    c = controller()
    c.arena.fault_slot[0] = FAULT_EMPTY
    assert c.observe_step(1) is LOCKED
    c.record_exact_block(32)
    e = c.begin_reprobe()
    dual_pass(e)
    poison(c.arena)
    c.arena.fault_slot[0] = 3
    assert c.finish_reprobe(e) is TERMINAL
    assert_clean(c.arena)
    assert c.arena.wiped and c.arena.get_site_mode(7) == "exact"


def test_fork_epoch_unit(monkeypatch):
    c = controller()
    poison(c.arena)
    monkeypatch.setattr(runtime, "_FORK_EPOCH", runtime._FORK_EPOCH + 1)
    assert not c._check_fork_fresh() and c.fork_stale and c.state is TERMINAL
    assert_clean(c.arena)
    assert c.arena.wiped and c.begin_reprobe() is None
    assert controller()._check_fork_fresh()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
def test_real_fork_stale():
    c = controller()
    poison(c.arena)
    pid = os.fork()
    if pid == 0:
        try:
            # Check arena dispatch BEFORE calling any controller method (P1 #4).
            assert c.arena.get_site_mode(7) == "exact"
            assert c.arena.fork_stale and c.arena.wiped
            assert c.arena.read_retry_ids() == b""
            assert c.arena.read_staged_journal() == b""
            assert_clean(c.arena)
            assert c.observe_step(0) is TERMINAL and c.fork_stale
            assert controller()._check_fork_fresh()
        except BaseException:
            os._exit(1)
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert not c.fork_stale and c.state is ON
    assert c.arena.staged_journal[2:8] == b"secret"
