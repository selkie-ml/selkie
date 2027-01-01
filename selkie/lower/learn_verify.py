"""Matched log-latency contrasts and anytime-valid learning promotion gates."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import math
from statistics import median
from typing import Literal, Sequence

from ..target import cuda_conditional_graph_supported
from ..representation_contracts import ControlCarrier
from ..learn_math import check_digest, digest_json
from ..runtime.learn_contracts import ComparisonRequest, EState, MatchedBlock, SafetyProof
from . import counter_guided
from .counter_guided import VerificationOutcome

TAU_DEFAULT = math.log(1.02)
ALPHA_LIFETIME_DEFAULT = 0.0025
MIXTURE_FRACTIONS = (0.25, 0.50, 0.75, 0.9375)
KELLY_FRACTIONS = (0.08, 0.20, 0.40, 0.65, 0.85)
PROMOTION_TIMER_ENVELOPE = math.log(100.)
PAIR_FRACTIONS = (.5, .8, .95, .995)


def timer_bounded_envelope(min_timer_us, deadline_us):
    """Declare before measuring B. A breach invalidates the entire campaign."""
    if not all(math.isfinite(x) and x > 0 for x in (min_timer_us, deadline_us)) or deadline_us <= min_timer_us:
        raise ValueError("invalid timer domain")
    return math.log(deadline_us) - math.log(min_timer_us)


def freeze_aa_tau(aa_log_ratios, timer_floor_log=0., min_tau=.01):
    values = sorted(abs(x) for x in aa_log_ratios)
    if (not all(map(math.isfinite, (*values, timer_floor_log, min_tau)))
            or timer_floor_log < 0 or min_tau <= 0):
        raise ValueError("invalid A/A pilot")
    return max(min_tau, timer_floor_log, values[math.ceil(.95 * len(values)) - 1] if values else 0.)


def lifetime_alpha(comparison_index: int, alpha_lifetime: float = ALPHA_LIFETIME_DEFAULT) -> float:
    if type(comparison_index) is not int or comparison_index < 1 or not 0 < alpha_lifetime < 1:
        raise ValueError("invalid lifetime allocation")
    return 6.0 * alpha_lifetime / (math.pi ** 2 * comparison_index ** 2)


def lifetime_log_threshold(comparison_index: int, alpha_lifetime: float = ALPHA_LIFETIME_DEFAULT) -> float:
    lifetime_alpha(comparison_index, alpha_lifetime)
    return math.log((math.pi ** 2 * comparison_index ** 2) / (6.0 * alpha_lifetime))


def log_mixture_wealth(log_wealth: tuple[float, ...]) -> float:
    if not log_wealth or not all(map(math.isfinite, log_wealth)):
        raise ValueError("expected finite log wealth")
    peak = max(log_wealth)
    return peak + math.log(math.fsum(math.exp(x - peak) for x in log_wealth)) - math.log(len(log_wealth))


def evaluate_safety_proof(proof: SafetyProof, *, require_zero_ulp: bool = True,
                          max_kl_mbpb: float | None = None) -> tuple[bool, tuple[str, ...]]:
    reasons = []

    def require(flag):
        if getattr(proof, flag, None) is not True:
            reasons.append(flag)

    require("finite")
    require("parity_ok")
    ulp = getattr(proof, "max_ulp", None)
    if type(ulp) is not int or ulp < 0 or (require_zero_ulp and ulp != 0):
        reasons.append("max_ulp")
    kl = getattr(proof, "kl_mbpb", math.nan)
    if kl is not None and (type(kl) not in (float, int) or not math.isfinite(kl)):
        reasons.append("kl_mbpb")
    elif max_kl_mbpb is not None and (kl is None or not math.isfinite(max_kl_mbpb) or kl > max_kl_mbpb):
        reasons.append("kl_mbpb")
    require("wipe_ok")
    leaked = getattr(proof, "leaked_bytes", None)
    if type(leaked) is not int or leaked != 0:
        reasons.append("leaked_bytes")
    for flag in ("resources_ok", "isolation_ok", "coverage_ok", "real_bindings"):
        require(flag)
    try:
        check_digest(getattr(proof, "context_digest", None))
    except ValueError:
        reasons.append("context_digest")
    return not reasons, tuple(reasons)


def block_log_contrast(block: MatchedBlock, *, max_timestamp_asymmetry: float = 0.05,
                       timer_domain_us: tuple[float, float] | None = None) -> float:
    t, u = block.slot_ns, block.start_ns
    if (block.order not in ("ABBA", "BAAB") or len(t) != 4 or len(u) != 4
            or not all(math.isfinite(x) and x > 0 for x in t)
            or not all(map(math.isfinite, u)) or any(b < a for a, b in zip(u, u[1:]))
            or not math.isfinite(max_timestamp_asymmetry) or max_timestamp_asymmetry < 0):
        raise ValueError("invalid matched block")
    def symmetric(points):
        error = (points[3] - points[2]) - (points[1] - points[0])
        return abs(error) <= max_timestamp_asymmetry * max(1., points[3] - points[0])

    # Subtract the time origin before adding half-durations to preserve precision.
    midpoints = tuple((start - u[0]) + duration / 2 for start, duration in zip(u, t))
    if not (symmetric(u) or symmetric(midpoints)):
        raise ValueError("asymmetric timestamps")
    if timer_domain_us is not None:
        # Use the same units as log(deadline_us) - log(min_timer_us) so
        # rounding at either inclusive endpoint cannot exceed the envelope.
        lo, hi = timer_domain_us
        t = tuple(duration / 1000 for duration in t)
        if any(not lo <= duration <= hi for duration in t):
            raise ValueError("slot outside declared timer domain")
    a, b, c, d = map(math.log, t)
    return (0.5 if block.order == "ABBA" else -0.5) * ((b - a) + (c - d))


def draw_block_order(rng) -> Literal["ABBA", "BAAB"]:
    if hasattr(rng, "integers"):
        bit = rng.integers(0, 2)
    elif hasattr(rng, "getrandbits"):
        bit = rng.getrandbits(1)
    else:
        bit = rng.random() >= 0.5
    return "BAAB" if bit else "ABBA"


def check_dvfs_asymmetry(abba_contrasts: Sequence[float], baab_contrasts: Sequence[float], *,
                         tau: float = TAU_DEFAULT, sigma_hat: float | None = None,
                         promotion: bool = True) -> tuple[bool, tuple[str, ...]]:
    a, b = abba_contrasts, baab_contrasts
    n = min(len(a), len(b))
    if n < 2:
        return False, ("insufficient_orders",)
    if not all(map(math.isfinite, a)) or not all(map(math.isfinite, b)):
        return False, ("invalid_contrast",)
    ma, mb = math.fsum(a) / len(a), math.fsum(b) / len(b)
    if sigma_hat is None:
        ss = math.fsum((x - ma)**2 for x in a) + math.fsum((x - mb)**2 for x in b)
        sigma_hat = math.sqrt(ss / (len(a) + len(b) - 2))
    if not math.isfinite(sigma_hat) or sigma_hat < 0 or not math.isfinite(tau) or tau <= 0:
        return False, ("invalid_scale",)
    reasons = []
    if promotion and ma > -tau / 2:
        reasons.append("abba_deadband")
    if abs(ma - mb) > max(0.02, 2.5 * sigma_hat / math.sqrt(n)):
        reasons.append("dvfs_order_asymmetry")
    return not reasons, tuple(reasons)


def dvfs_order_consistent(abba_contrasts, baab_contrasts, **options) -> bool:
    return check_dvfs_asymmetry(abba_contrasts, baab_contrasts, **options)[0]


def compare_digest_for(request: ComparisonRequest) -> str:
    data = asdict(request)
    if not math.isfinite(request.envelope):
        data["envelope"] = str(request.envelope)
    return digest_json(data)


def _validated_contrast(block: MatchedBlock, context: str, *, timer_domain_us=None) -> float:
    if (block.order not in ("ABBA", "BAAB") or block.context_digest != context or block.state_matched is not True
            or block.telemetry_ok is not True or not block.proofs
            or any(not evaluate_safety_proof(p)[0] or p.context_digest != context for p in block.proofs)):
        raise ValueError("invalid block evidence")
    return block_log_contrast(block, timer_domain_us=timer_domain_us)


def _initial(request: ComparisonRequest, envelope: float, bets: int) -> EState:
    lifetime_alpha(request.comparison_index)
    if not math.isfinite(request.tau) or request.tau <= 0:
        raise ValueError("invalid deadband")
    if request.baseline.context_digest != request.candidate.context_digest:
        raise ValueError("comparison context mismatch")
    bounded = math.isfinite(envelope) and envelope > request.tau
    return EState(request.comparison_index, compare_digest_for(request), request.tau, envelope,
                  0, (0.,) * bets, "pending" if bounded else "unbounded_latency")


def _update(state: EState, x: float, bets: Sequence[float]) -> EState:
    wealth = tuple(w + math.log1p(-bet * (x + state.tau))
                   for w, bet in zip(state.log_wealth, bets, strict=True))
    if not all(map(math.isfinite, wealth)):
        raise ValueError("invalid bet")
    return replace(state, log_wealth=wealth, n_blocks=state.n_blocks + 1)


def _crossed(state: EState, alpha: float) -> bool:
    return log_mixture_wealth(state.log_wealth) >= lifetime_log_threshold(state.comparison_index, alpha) + 1e-12


@dataclass(slots=True)
class DvfsCampaignTracker:
    context_digest: str
    abba_contrasts: list[float] = field(default_factory=list)
    baab_contrasts: list[float] = field(default_factory=list)
    max_x: float = -math.inf


class SequentialAbbaGate:
    """The statistical crossing and the order guard are separately inspectable."""

    def __init__(self, alpha_lifetime: float = ALPHA_LIFETIME_DEFAULT):
        lifetime_alpha(1, alpha_lifetime)
        self.alpha_lifetime = alpha_lifetime
        self.campaigns: dict[str, DvfsCampaignTracker] = {}

    def begin(self, request: ComparisonRequest) -> EState:
        state = _initial(request, request.envelope, len(MIXTURE_FRACTIONS))
        self.campaigns[state.comparison_digest] = DvfsCampaignTracker(request.candidate.context_digest)
        return state

    def observe(self, state: EState, block: MatchedBlock) -> EState:
        tracker = self.campaigns.get(state.comparison_digest)
        if (state.status != "pending" or tracker is None
                or not math.isfinite(state.envelope) or not state.envelope > state.tau > 0):
            return replace(state, status="aborted")
        try:
            x = _validated_contrast(block, tracker.context_digest)
            tracker.max_x = max(tracker.max_x, x)
            if abs(x) > state.envelope:
                return replace(state, status="aborted")
            new = _update(state, x, tuple(r / (state.envelope + state.tau) for r in MIXTURE_FRACTIONS))
        except (TypeError, ValueError, ArithmeticError, AttributeError):
            return replace(state, status="aborted")
        (tracker.abba_contrasts if block.order == "ABBA" else tracker.baab_contrasts).append(x)
        return replace(new, status="crossed") if _crossed(new, self.alpha_lifetime) else new

    def dvfs_ok(self, state: EState) -> bool:
        t = self.campaigns.get(state.comparison_digest)
        return (t is not None and len(t.abba_contrasts) + len(t.baab_contrasts) == state.n_blocks
                and dvfs_order_consistent(t.abba_contrasts, t.baab_contrasts, tau=state.tau))

    def resume_orders(self, state: EState, context: str, abba, baab):
        self.campaigns[state.comparison_digest] = DvfsCampaignTracker(
            context, list(abba), list(baab), max((*abba, *baab), default=-math.inf))

    def unclipped_max_ok(self, state: EState) -> bool:
        t = self.campaigns.get(state.comparison_digest)
        return t is not None and t.max_x <= state.envelope and state.status in ("pending", "crossed")


class PairedPromotionService(SequentialAbbaGate):
    """Update wealth once per randomized complementary pair. n_blocks counts raw blocks."""
    def __init__(self, aa_log_ratios=(), *, timer_floor_log=0., min_timer_us=1.,
                 deadline_us=100., min_pairs=8, max_blocks=512,
                 alpha_lifetime=ALPHA_LIFETIME_DEFAULT):
        super().__init__(alpha_lifetime)
        self.tau = freeze_aa_tau(aa_log_ratios, timer_floor_log)
        self.envelope = timer_bounded_envelope(min_timer_us, deadline_us)
        self.timer_domain_us = (min_timer_us, deadline_us)
        if (type(min_pairs) is not int or type(max_blocks) is not int or min_pairs < 8
                or max_blocks < 2 * min_pairs or max_blocks % 2 or self.envelope <= self.tau):
            raise ValueError("invalid paired campaign")
        self.min_pairs, self.max_blocks = min_pairs, max_blocks
        self.measurement_policy = ("paired.v2", min_timer_us, deadline_us, self.envelope, self.tau,
                                   min_pairs, max_blocks, alpha_lifetime, PAIR_FRACTIONS)

    @property
    def min_timer_us(self):
        return self.timer_domain_us[0]

    @property
    def deadline_us(self):
        return self.timer_domain_us[1]

    def begin(self, request):
        if (request.envelope, request.tau) != (self.envelope, self.tau):
            raise ValueError("paired measurement contract mismatch")
        return super().begin(request)

    def observe(self, state, block):
        tracker = self.campaigns.get(state.comparison_digest)
        if (tracker is None or state.status != "pending" or state.envelope != self.envelope
                or state.tau != self.tau):
            return replace(state, status="aborted")
        a, b = tracker.abba_contrasts, tracker.baab_contrasts
        try:
            x = _validated_contrast(block, tracker.context_digest, timer_domain_us=self.timer_domain_us)
            own, other = (a, b) if block.order == "ABBA" else (b, a)
            if (abs(x) > state.envelope or len(block.proofs) != 4 or len(own) > len(other)
                    or len(a) + len(b) != state.n_blocks or abs(len(a) - len(b)) > 1):
                return replace(state, status="aborted")
            own.append(x)
            tracker.max_x = max(tracker.max_x, x)
            if len(a) != len(b):
                return replace(state, n_blocks=state.n_blocks + 1)
            z = (a[-1] + b[-1]) / 2
            updated = _update(state, z, tuple(f / (state.envelope + state.tau) for f in PAIR_FRACTIONS))
        except (TypeError, ValueError, ArithmeticError, AttributeError):
            return replace(state, status="aborted")
        if self.dvfs_ok(updated) and _crossed(updated, self.alpha_lifetime):
            return replace(updated, status="crossed")
        return replace(updated, status="expired") if updated.n_blocks >= self.max_blocks else updated

    def dvfs_ok(self, state):
        if state.n_blocks < 2 * self.min_pairs or state.n_blocks % 2 or not super().dvfs_ok(state):
            return False
        t = self.campaigns[state.comparison_digest]
        a, b = t.abba_contrasts, t.baab_contrasts
        return len(a) == len(b) and max(math.fsum(a), math.fsum(b)) < -len(a) * state.tau


def compute_pilot_envelope(pilot_contrasts: Sequence[float]) -> tuple[float, float]:
    if not all(map(math.isfinite, pilot_contrasts)):
        raise ValueError("invalid pilot")
    center = median(pilot_contrasts) if len(pilot_contrasts) else 0.
    mad = median(abs(x - center) for x in pilot_contrasts) if len(pilot_contrasts) else 0.
    sigma = max(0.01, 1.4826 * mad)
    return sigma, min(0.50, max(0.12, 6.0 * sigma))


@dataclass(frozen=True, slots=True)
class EmpiricalKellyState(EState):
    context_digest: str
    sigma_0: float
    abba_contrasts: tuple[float, ...] = ()
    baab_contrasts: tuple[float, ...] = ()
    max_x: float = -math.inf
    u_mean: float = 0.
    u_m2: float = 0.

    def to_estate(self) -> EState:
        return EState(self.comparison_index, self.comparison_digest, self.tau, self.envelope,
                      self.n_blocks, self.log_wealth, self.status)


class EmpiricalKellyAbbaGate:
    def __init__(self, pilot_contrasts: Sequence[float] = (), *, t_min: int = 4, max_blocks: int = 24,
                 alpha_lifetime: float = ALPHA_LIFETIME_DEFAULT):
        if not 1 <= t_min <= max_blocks:
            raise ValueError("invalid campaign budget")
        lifetime_alpha(1, alpha_lifetime)
        self.pilot_contrasts = tuple(pilot_contrasts)
        self.t_min, self.max_blocks, self.alpha_lifetime = t_min, max_blocks, alpha_lifetime

    def begin(self, request: ComparisonRequest, *, pilot_contrasts=None) -> EmpiricalKellyState:
        pilot = self.pilot_contrasts if pilot_contrasts is None else pilot_contrasts
        sigma, _ = compute_pilot_envelope(pilot)
        # Preserve the caller's certified envelope; a pilot cap cannot repair Ville validity.
        base = _initial(request, request.envelope, len(KELLY_FRACTIONS))
        return EmpiricalKellyState(**asdict(base), context_digest=request.candidate.context_digest, sigma_0=sigma)

    def observe(self, state: EmpiricalKellyState, block: MatchedBlock) -> EmpiricalKellyState:
        s = state
        if s.status != "pending":
            return replace(s, status="aborted")
        try:
            x = _validated_contrast(block, s.context_digest)
            if x > s.envelope:
                return replace(s, max_x=x, status="aborted")
            u = max(-s.envelope, x)
            # Predict using only the previous Welford moments.
            scale = 1 / (s.envelope + s.tau)
            if s.n_blocks:
                diff = s.u_mean + s.tau
                variance = s.u_m2 / s.n_blocks
                scale = min(scale, -diff / (variance + diff**2)) if diff < 0 else 0.
            new = _update(s, u, tuple(c * scale for c in KELLY_FRACTIONS))
        except (TypeError, ValueError, ArithmeticError, AttributeError):
            return replace(s, status="aborted")
        mean = s.u_mean + (u - s.u_mean) / new.n_blocks
        a = s.abba_contrasts + ((x,) if block.order == "ABBA" else ())
        b = s.baab_contrasts + ((x,) if block.order == "BAAB" else ())
        status = "expired" if new.n_blocks >= self.max_blocks else "pending"
        if (new.n_blocks >= self.t_min and _crossed(new, self.alpha_lifetime)
                and math.fsum(a + b) / new.n_blocks <= -s.tau
                and dvfs_order_consistent(a, b, tau=s.tau)):
            status = "crossed"
        return replace(new, abba_contrasts=a, baab_contrasts=b, max_x=max(x, s.max_x),
                       u_mean=mean, u_m2=s.u_m2 + (u - s.u_mean) * (u - mean), status=status)


def verify_learning_rewrite(before_report, after_report, proposal, hw_or_profile, *,
                            proof: SafetyProof, evidence: EState | None = None,
                            checkpoint_digest: str | None = None,
                            expected_comparison_digest: str,
                            expected_context_digest: str,
                            dvfs_ok: bool,
                            alpha_lifetime: float = ALPHA_LIFETIME_DEFAULT,
                            require_zero_ulp: bool = True, max_kl_mbpb: float | None = None,
                            allow_neutral_timing_for_spill_cleanup: bool = False,
                            control_carrier=None, driver_cuda_version=None,
                            **verification_options) -> VerificationOutcome:
    base = counter_guided.verify_and_accept_rewrite(
        before_report, after_report, proposal, hw_or_profile,
        parity_ok=getattr(proof, "parity_ok", False), max_ulp=getattr(proof, "max_ulp", -1),
        teardown_ok=getattr(proof, "wipe_ok", False), require_zero_ulp=require_zero_ulp,
        allow_neutral_timing_for_spill_cleanup=False, **verification_options)
    reasons = list(base.rejection_reasons)
    if control_carrier == ControlCarrier.COND_GRAPH and not cuda_conditional_graph_supported(
            hw_or_profile, driver_cuda_version=driver_cuda_version):
        reasons.append("conditional_graph_unavailable")
    if base.accepted and not base.speedup_pct > 0:
        reasons.append("whole_graph_speedup")
    if not evaluate_safety_proof(proof, require_zero_ulp=require_zero_ulp, max_kl_mbpb=max_kl_mbpb)[0]:
        reasons.append("hard_gate_failed")
    try:
        check_digest(expected_context_digest)
        if getattr(proof, "context_digest", None) != expected_context_digest:
            reasons.append("proof_context_mismatch")
    except ValueError:
        reasons.append("proof_context_mismatch")
    if dvfs_ok is not True:
        reasons.append("dvfs_order_asymmetry")
    try:
        check_digest(checkpoint_digest)
    except ValueError:
        reasons.append("checkpoint_missing")
    if not isinstance(evidence, EState) or evidence.status == "pending":
        reasons.append("evidence_pending")
    else:
        try:
            check_digest(expected_comparison_digest)
            valid = (check_digest(evidence.comparison_digest) == expected_comparison_digest
                     and evidence.status == "crossed" and type(evidence.n_blocks) is int and evidence.n_blocks > 0
                     and type(evidence.envelope) in (float, int) and type(evidence.tau) in (float, int)
                     and math.isfinite(evidence.envelope) and evidence.envelope > evidence.tau > 0
                     and type(evidence.log_wealth) is tuple
                     and len(evidence.log_wealth) in (len(MIXTURE_FRACTIONS), len(KELLY_FRACTIONS))
                     and all(type(w) in (float, int) for w in evidence.log_wealth)
                     and _crossed(evidence, alpha_lifetime))
        except (TypeError, ValueError, ArithmeticError):
            valid = False
        if not valid:
            reasons.append("evidence_invalid")
    return replace(base, accepted=False, rejection_reasons=tuple(reasons)) if reasons else base
