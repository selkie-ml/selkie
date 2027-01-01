"""One-sided post-promotion monitoring. Only confirmed contention is routed on."""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
import math
from typing import Literal

import numpy as np

from ..lower.learn_verify import TAU_DEFAULT, block_log_contrast, evaluate_safety_proof
from .learn_contracts import MatchedBlock, Monitor, MonitorRecord, SafetyProof


def start_monitor(*, context_digest: str, checkpoint_digest: str, selected_digest: str,
                  mu0: float, sigma: float, nu: float = 0.01, arl0: int = 10_000,
                  variance_factor: float = 1.0) -> Monitor:
    if (not all(map(math.isfinite, (mu0, sigma, nu, arl0, variance_factor)))
            or sigma <= 0 or nu <= 0 or arl0 < 2 or variance_factor < 1):
        raise ValueError("invalid monitor parameters")
    h = variance_factor * (sigma ** 2 * math.log(arl0)) / (2.0 * nu)
    return MonitorRecord(context_digest, checkpoint_digest, selected_digest,
                         mu0, nu, sigma, h, 0., 0, "active")


def observe_monitor(state: Monitor, z: float) -> Monitor:
    if state.status != "active":
        return state
    if not math.isfinite(z):
        return replace(state, u=max(state.u, state.h + 1.), n=state.n + 1, status="rollback")
    u = max(0., state.u + z - state.mu0 - state.nu)
    return replace(state, u=u, n=state.n + 1, status="rollback" if u > state.h else "active")


def exact_rademacher_arl(h: float, nu: float = .01, step: float = .02) -> float:
    """Expected time to strict crossing on the reflected decimal lattice."""
    if not all(map(math.isfinite, (h, nu, step))) or min(h, nu) < 0 or step <= 0:
        raise ValueError("invalid lattice")
    if step <= nu:
        return math.inf
    up, down = Fraction(str(step)) - Fraction(str(nu)), Fraction(str(step)) + Fraction(str(nu))
    denominator = math.lcm(up.denominator, down.denominator)
    unit = Fraction(math.gcd(int(up * denominator), int(down * denominator)), denominator)
    n = Fraction(str(h)) // unit + 1
    if n > 4096:
        raise ValueError("lattice too large for dense solve")
    system = np.eye(n)
    states = np.arange(n)
    for delta in (int(up / unit), -int(down / unit)):
        dest = np.maximum(0, states + delta)
        transient = dest < n
        system[states[transient], dest[transient]] -= .5
    return float(np.linalg.solve(system, np.ones(n))[0])


@dataclass(frozen=True, slots=True)
class SentinelDecision:
    action: Literal["continue", "confirm_needed", "rollback", "keep_contention"]
    monitor: Monitor
    route_to_cusum: bool
    drift_residual: float | None
    quarantined: bool
    reasons: tuple[str, ...]


@dataclass(slots=True)
class PromotionRollbackSentinel:
    monitor: Monitor
    clean_baseline_blocks: int = 0
    quarantine_required_clean_blocks: int = 32
    quarantined_candidates: frozenset[tuple[str, str]] = frozenset()
    tau: float = TAU_DEFAULT

    def __post_init__(self):
        if not math.isfinite(self.tau) or self.tau <= 0:
            raise ValueError("invalid deadband")

    def _decision(self, reasons=()) -> SentinelDecision:
        status = self.monitor.status
        action = {"active": "continue", "rollback": "confirm_needed", "quarantined": "rollback"}[status]
        return SentinelDecision(action, self.monitor, False, None, status == "quarantined", reasons)

    def force_fallback(self, reasons: tuple[str, ...] = ("forced_fallback",)) -> SentinelDecision:
        self.monitor = replace(self.monitor, status="quarantined")
        self.quarantined_candidates |= {(self.monitor.context_digest, self.monitor.selected_digest)}
        self.clean_baseline_blocks = 0
        return self._decision(reasons)

    def observe_timing(self, z: float) -> SentinelDecision:
        self.monitor = observe_monitor(self.monitor, z)
        return self._decision()

    def observe_safety(self, proof: SafetyProof) -> SentinelDecision:
        ok, reasons = evaluate_safety_proof(proof)
        if not ok or proof.context_digest != self.monitor.context_digest:
            return self.force_fallback(reasons or ("context_mismatch",))
        return self._decision()

    def disambiguate_with_abba(self, block: MatchedBlock) -> SentinelDecision:
        if not block.proofs:
            return self.force_fallback(("missing_proofs",))
        for proof in block.proofs:
            decision = self.observe_safety(proof)
            if decision.quarantined:
                return decision
        if (block.state_matched is not True or block.telemetry_ok is not True
                or block.context_digest != self.monitor.context_digest):
            return self.force_fallback(("invalid_confirm",))
        try:
            x = block_log_contrast(block)
        except (ValueError, TypeError, ArithmeticError):
            return self.force_fallback(("invalid_confirm",))
        if x <= -self.tau:
            residual = float(max(0., self.monitor.u))
            self.monitor = replace(self.monitor, u=0., status="active")
            return SentinelDecision("keep_contention", self.monitor, True, residual, False, ("contention",))
        return self.force_fallback(("regression" if x > -self.tau / 2 else "ambiguous_confirm",))

    def record_clean_baseline_block(self) -> PromotionRollbackSentinel:
        self.clean_baseline_blocks += 1
        return self

    def can_reconsider(self, *, fresh_comparison_index: int | None,
                       prior_comparison_index: int | None) -> bool:
        return (self.clean_baseline_blocks >= max(32, self.quarantine_required_clean_blocks)
                and type(fresh_comparison_index) is int and fresh_comparison_index >= 1
                and (prior_comparison_index is None or fresh_comparison_index > prior_comparison_index))
