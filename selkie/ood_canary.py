"""Post-RoPE key scouting, calibrated alarms and episode-local escalation."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Literal

import numpy as np


ALL_SAFETY_MASK9 = 511
BANNED_CANARY_KINDS = frozenset({"sentinel_gap", "neg_min_entropy", "attn_spike_entropy"})
BANNED_GUARD_FLAGS = frozenset({"SPEC_GUARD_OFF"})


def assert_safety_guards(safety_mask: int, guard_flags: Iterable[str] = (),
                         canary_kinds: Iterable[str] = ()) -> None:
    if type(safety_mask) is not int or safety_mask != ALL_SAFETY_MASK9:
        raise ValueError("all nine safety guards are required")
    if BANNED_GUARD_FLAGS.intersection([guard_flags] if isinstance(guard_flags, str) else guard_flags):
        raise ValueError("disabling the guard is forbidden")
    if BANNED_CANARY_KINDS.intersection([canary_kinds] if isinstance(canary_kinds, str) else canary_kinds):
        raise ValueError("forbidden canary kind")


def _up(x: float) -> float:
    return math.nextafter(x, math.inf)


def _down(x: float) -> float:
    return math.nextafter(x, -math.inf)


def _sigmoid_upper(x: float) -> float:
    if x >= 0:
        return min(1., _up(1 / _down(1 + max(0., _down(math.exp(-x))))))
    y = _up(math.exp(x))
    return _up(y / _down(1 + y))


def _attention_bound(p_star: float, osc_delta_s_r: float, v_max_sq: float,
                     e_v: float, e_arith: float) -> tuple[float, float]:
    osc = min(1., _up(math.tanh(_up(float(osc_delta_s_r) / 4)))) if osc_delta_s_r > 0 else 0.
    delta = _up(2 * _up(math.sqrt(v_max_sq)) * _up(p_star + osc)) if v_max_sq and (p_star or osc) else 0.
    bound = math.fsum((delta, e_v, e_arith))
    return osc, _up(bound) if bound else 0.


@dataclass(frozen=True, slots=True)
class LegacyBound:
    slack: float
    p_star: float
    osc_term: float
    bound: float


def legacy_norm_cauchy_bound(q_norm: float, k_max_sq: float, n_dropped: int, head_dim: int = 128,
                             bias_max: float = 0., l_retained: float = 9., osc_delta_s_r: float = 0.,
                             v_max_sq: float = 1.) -> LegacyBound:
    """Norm-only comparison. The oscillation is in retained logits, independent of head_dim."""
    if (type(n_dropped) is not int or n_dropped < 0 or type(head_dim) is not int or head_dim <= 0
            or min(q_norm, k_max_sq, v_max_sq, osc_delta_s_r) < 0 or not all(map(math.isfinite, (
                q_norm, k_max_sq, v_max_sq, bias_max, l_retained, osc_delta_s_r)))):
        raise ValueError("invalid Cauchy inputs")
    # Promote before arithmetic. A NumPy scalar would otherwise round the
    # product to FP32 before nextafter takes a single binary64 step.
    slack = _up(float(q_norm) * _up(math.sqrt(_up(float(k_max_sq) / head_dim))))
    p = _sigmoid_upper(_up(math.fsum((_up(math.log(n_dropped)), slack, bias_max,
                                      -float(l_retained))))) if n_dropped else 0.
    osc, bound = _attention_bound(p, osc_delta_s_r, v_max_sq, 0., 0.)
    return LegacyBound(slack, p, osc, bound)


@dataclass(frozen=True, slots=True)
class ScoutVerdict:
    lse_dropped: float
    p_star: float
    osc_term: float
    bound: float
    restore_exact: bool
    reason: str


def _norm_upper(a: np.ndarray) -> np.ndarray:
    """Handle underflow by rounding squares up before the nonnegative reduction."""
    d = a.shape[-1]
    squares = np.nextafter(a * a, np.inf)
    total = np.sum(squares, axis=-1) * (1 + (d + 2) * np.finfo(float).eps)
    return np.nextafter(np.sqrt(total), np.inf)


def _readonly(a: np.ndarray) -> np.ndarray:
    # A read-only buffer also prevents re-enabling writes via setflags.
    return np.asarray(memoryview(a).toreadonly())


class KScoutIndex:
    """Symmetric INT4 post-RoPE keys indexed by [KV group, token].

    Each token stores d/2 packed bytes, one uint8 residual and one FP32
    scale. Residual units are a fixed power-of-two multiple of that scale.
    At d=128 these are 64+1+4 bytes vs 512 BF16 KV bytes. The key payload
    alone is 8x smaller. Scouting never reads V. Raw pages remain caller-owned.
    """

    def __init__(self, keys: np.ndarray, *, paged_kv_refs: Iterable[object] = (),
                 raw_kv_retained: bool = True) -> None:
        a = np.asarray(keys)
        if a.ndim == 2:
            a = a[None]
        if a.ndim != 3 or not a.shape[0] or not a.shape[2] or a.shape[2] % 2:
            raise ValueError("expected [groups, tokens, even head_dim] or [tokens, even head_dim]")
        self.num_kv_groups, _, self.head_dim = a.shape
        self.raw_kv_retained = raw_kv_retained
        self.paged_kv_refs = list(paged_kv_refs)
        # Nearest rounding gives ||error|| <= sqrt(d)*step/2. Leave five
        # codes of headroom for outward rounding, never saturate the bound.
        self._unit = 2. ** math.ceil(math.log2(math.sqrt(self.head_dim) / 500))
        self.seq_len = 0
        self._decoded: np.ndarray | None = None
        self._allocate(a.shape[1])
        self.append(a)

    def _allocate(self, capacity: int) -> None:
        shape = (self.num_kv_groups, capacity)
        self._packed = np.zeros((*shape, self.head_dim // 2), dtype=np.uint8)
        self._scales = np.zeros(shape, dtype=np.float32)
        self._codes = np.zeros(shape, dtype=np.uint8)

    @property
    def packed_keys(self) -> np.ndarray:
        return _readonly(self._packed[:, :self.seq_len])

    @property
    def scales(self) -> np.ndarray:
        return _readonly(self._scales[:, :self.seq_len])

    @property
    def residual_codes(self) -> np.ndarray:
        return _readonly(self._codes[:, :self.seq_len])

    @property
    def residual_norms(self) -> np.ndarray:
        """Read-only diagnostic expansion, invalidated and zeroed on append or wipe."""
        if self._decoded is None:
            self._decoded = self.scales.astype(float) * self._unit * self.residual_codes
        return _readonly(self._decoded)

    def _clear_decoded(self) -> None:
        if self._decoded is not None:
            self._decoded.fill(0)
            self._decoded = None

    def bytes_per_token(self, *, packed_only: bool = False) -> int:
        """Bytes per KV group including residual and scale unless packed_only."""
        return self.head_dim // 2 + (0 if packed_only else 5)

    def bandwidth_ratio_vs_bf16_kv(self, *, packed_only: bool = False) -> float:
        return 4 * self.head_dim / self.bytes_per_token(packed_only=packed_only)

    def append(self, keys: np.ndarray, *, paged_kv_ref: object | None = None) -> None:
        """Append [groups, tokens, d] or [tokens, d] for a single group."""
        a = np.asarray(keys, dtype=np.float64)
        if self.num_kv_groups == 1 and a.ndim < 3:
            a = np.atleast_2d(a)[None]
        if a.ndim != 3 or a.shape[::2] != (self.num_kv_groups, self.head_dim):
            raise ValueError("key shape mismatch")
        stop = self.seq_len + a.shape[1]
        self._clear_decoded()
        if stop > self._codes.shape[1]:
            old = self._packed, self._scales, self._codes
            self._allocate(max(stop, 2 * self.seq_len))
            for dest, retired in zip((self._packed, self._scales, self._codes), old, strict=True):
                dest[:, :self.seq_len] = retired[:, :self.seq_len]
                retired.fill(0)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            # Use the stored scale itself for encoding and for the residual proof.
            step = np.nextafter((np.max(np.abs(a), axis=-1) / 7).astype(np.float32), np.float32(np.inf))
            scale = step.astype(float)[..., None]
            quant = np.clip(np.rint(a / scale), -7, 7)
            residual = _norm_upper(np.nextafter(np.abs(a - quant * scale), np.inf))
            ratio = (residual / (scale[..., 0] * self._unit)).astype(np.float32)
            code = np.ceil(np.nextafter(ratio, np.float32(np.inf)))
            valid = (np.isfinite(step) & np.isfinite(code) & (code <= 255)
                     & (np.max(np.abs(a), axis=-1) <= float(np.finfo(np.float32).max)))
            nibbles = np.where(valid[..., None], quant, 0).astype(np.int8).view(np.uint8) & 15
        sl = slice(self.seq_len, stop)
        self._packed[:, sl] = nibbles[..., ::2] | (nibbles[..., 1::2] << 4)
        self._scales[:, sl] = np.where(valid, step, np.nan)
        self._codes[:, sl] = np.where(valid, code, 0).astype(np.uint8)
        self.seq_len = stop
        if paged_kv_ref is not None:
            self.paged_kv_refs.append(paged_kv_ref)

    def update_token(self, key: np.ndarray, *, paged_kv_ref: object | None = None) -> None:
        a = np.atleast_2d(key)
        if a.shape != (self.num_kv_groups, self.head_dim):
            raise ValueError("expected one key per KV group")
        self.append(a[:, None, :], paged_kv_ref=paged_kv_ref)

    def _indices(self, group: int, dropped: Sequence[int] | np.ndarray | None) -> slice | np.ndarray:
        if type(group) is not int or not 0 <= group < self.num_kv_groups:
            raise ValueError("invalid KV group")
        if dropped is None:
            return slice(None)
        ids = np.asarray(dropped)
        if ids.ndim != 1 or (ids.size and (ids.dtype.kind not in "iu" or np.any(ids < 0)
                                          or np.any(ids >= self.seq_len))):
            raise ValueError("invalid dropped positions")
        return ids.astype(np.intp)

    def reconstruct(self, group: int = 0, dropped: Sequence[int] | np.ndarray | None = None) -> np.ndarray:
        ids = self._indices(group, dropped)
        packed = self.packed_keys[group, ids]
        values = np.empty((len(packed), self.head_dim), dtype=np.int8)
        values[:, ::2] = packed & 15
        values[:, 1::2] = packed >> 4
        values[values >= 8] -= 16
        return values * self.scales[group, ids, None].astype(float)

    def score_upper(self, q_tilde: np.ndarray, dropped: Sequence[int] | np.ndarray | None = None,
                    *, group: int = 0) -> np.ndarray:
        """Upper logits including FP32 rounding and flush-to-zero. Uncertifiable rows give +inf."""
        q = np.asarray(q_tilde, dtype=float)
        if q.shape != (self.head_dim,):
            raise ValueError("invalid query")
        ids = self._indices(group, dropped)
        keys = self.reconstruct(group, dropped)
        residuals = self.scales[group, ids].astype(float) * self._unit * self.residual_codes[group, ids]
        fp = np.finfo(np.float32)
        limit = float(fp.max)
        d = self.head_dim
        root = math.sqrt(d)
        margin = (d + 6) * float(fp.eps)
        if not np.isfinite(q).all() or np.max(np.abs(q)) > limit or margin >= .5:
            if not len(keys):
                # An empty score vector cannot carry the +inf failure marker.
                raise ValueError("uncertifiable query")
            return np.full(len(keys), math.inf)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            # Bound every product and partial sum in any reduction order by
            # the absolute product sum, including rounding before cancellation.
            qnorm = _norm_upper(q)
            knorm = _norm_upper(keys) + residuals
            absolute = qnorm * knorm
            # A flushed input loses at most tiny per coordinate. Also allow
            # one tiny per product, addition and final division (in dot units).
            ftz = 2 * float(fp.tiny) * (root * (qnorm + knorm + 1) + 2 * d)
            rounding = margin * absolute + ftz
            allowance = qnorm * residuals + rounding
            numerator = np.nextafter(np.sum(keys * q, axis=-1) + allowance, np.inf)
            scores = np.nextafter(numerator / np.where(numerator < 0, _up(root), _down(root)), np.inf)
            safe = ((absolute + rounding < limit) & np.isfinite(scores)
                    & (np.max(np.abs(keys), axis=-1) <= limit))
        return np.where(safe, scores, math.inf)

    def evaluate_group(
        self, q_tilde: np.ndarray, dropped: Sequence[int] | np.ndarray | None = None, *,
        group: int = 0, l_h: float, tau_h: float, v_max_sq: float = 1., bias_max: float = 0.,
        osc_delta_s_r: float = 0., e_v: float = 0., e_arith: float = 0.,
        raw_kv_retained: bool | None = None,
    ) -> ScoutVerdict:
        """Restore on missing pages, invalid evidence (including negative oscillation), or excess error."""
        if self.raw_kv_retained is not True or (raw_kv_retained is not None and raw_kv_retained is not True):
            return ScoutVerdict(math.inf, 1., 1., math.inf, True, "raw_kv_unavailable")
        try:
            evidence = tuple(map(float, (l_h, tau_h, v_max_sq, bias_max, osc_delta_s_r, e_v, e_arith)))
            l_h, tau_h, v_max_sq, bias_max, osc_delta_s_r, e_v, e_arith = evidence
            if not all(map(math.isfinite, evidence)) or min(tau_h, v_max_sq, osc_delta_s_r, e_v, e_arith) < 0:
                raise ValueError("invalid bound inputs")
            scores = self.score_upper(q_tilde, dropped, group=group)
            if not np.isfinite(scores).all():
                raise ValueError("uncertifiable arithmetic")
            lse, p = -math.inf, 0.
            if scores.size:
                peak = float(scores.max())
                total = _up(math.fsum(_up(math.exp(_up(float(s) - peak))) for s in scores))
                lse = _up(peak + _up(math.log(total)))
                p = _sigmoid_upper(_up(math.fsum((lse, bias_max, -float(l_h)))))
            osc, bound = _attention_bound(p, osc_delta_s_r, v_max_sq, e_v, e_arith)
            if not math.isfinite(bound) or (scores.size and not math.isfinite(lse)):
                raise ValueError("nonfinite bound")
        except (TypeError, ValueError, OverflowError, FloatingPointError):
            return ScoutVerdict(math.inf, 1., 1., math.inf, True, "invalid_evidence")
        restore = bool(bound > tau_h)
        return ScoutVerdict(lse, p, osc, bound, restore, "EXACT_BF16" if restore else "within_budget")

    def wipe(self) -> None:
        self._clear_decoded()
        self._packed.fill(0)
        self._codes.fill(0)
        self._scales.fill(0)
        self.seq_len = 0
        self.paged_kv_refs.clear()


def margin_is_safe(margin_lower: float, e_upper: float) -> bool:
    """A strict gap is required. Negative zero is invalid evidence."""
    return (all(not isinstance(x, (bool, np.bool_)) and math.isfinite(x) and math.copysign(1., x) > 0
                for x in (margin_lower, e_upper))
            and float(margin_lower) > 2 * float(e_upper))


@dataclass(frozen=True, slots=True)
class CanaryVerdict:
    tripped: bool
    reasons: tuple[str, ...]
    outlier_crest_score: float
    outlier_crest_threshold: float
    k_scout_triggered: bool
    margin_triggered: bool
    proxy_x: float
    budget_split: tuple[float, float]


class OodCanarySuite:
    """Allocate 80% to crest alone and 20% to the joint scout/margin signal.

    prose_cal consists of crest scores. Optional joint calibration uses one
    scalar risk per prose observation. A failed hard certificate always trips,
    even if the empirical proxy would pass its quantile.
    """

    def __init__(self, prose_cal: Sequence[float], *, total_fp_budget: float = .01,
                 joint_cal: Sequence[float] | None = None, safety_mask: int = ALL_SAFETY_MASK9,
                 guard_flags: Iterable[str] = (), canary_kinds: Iterable[str] = ()) -> None:
        assert_safety_guards(safety_mask, guard_flags, canary_kinds)
        if not 0 < total_fp_budget < 1:
            raise ValueError("invalid false positive budget")
        self.budget_split = (.8 * total_fp_budget, .2 * total_fp_budget)
        self.outlier_crest_threshold = self._threshold(prose_cal, self.budget_split[0])
        self.joint_threshold = None if joint_cal is None else self._threshold(joint_cal, self.budget_split[1])

    @staticmethod
    def _threshold(scores: Sequence[float], budget: float) -> float:
        a = np.asarray(scores, dtype=float)
        if a.ndim != 1 or not a.size or not np.isfinite(a).all():
            raise ValueError("expected finite calibration scores")
        # One-based finite-sample rank. An unavailable rank cannot be
        # replaced by the sample maximum without overspending the budget.
        rank = math.ceil((len(a) + 1) * (1 - Fraction(str(budget))))
        if rank > len(a):
            raise ValueError("insufficient calibration samples for allocated budget")
        return float(np.partition(a, rank - 1)[rank - 1])

    def evaluate(self, outlier_crest_score: float, *, margin_lower: float, e_upper: float,
                 k_scout: ScoutVerdict | bool, joint_score: float | None = None) -> CanaryVerdict:
        if type(k_scout) not in (ScoutVerdict, bool):
            raise ValueError("expected a scout verdict or boolean alarm")
        triggered = k_scout if type(k_scout) is bool else k_scout.restore_exact
        margin = not margin_is_safe(margin_lower, e_upper)
        reasons = []
        if not math.isfinite(outlier_crest_score) or outlier_crest_score > self.outlier_crest_threshold:
            reasons.append("outlier_crest")
        if triggered:
            reasons.append("k_scout")
        if margin:
            reasons.append("margin")
        if self.joint_threshold is not None and (joint_score is None or not math.isfinite(joint_score)
                                                 or joint_score > self.joint_threshold):
            reasons.append("k_scout_or_margin")
        return CanaryVerdict(bool(reasons), tuple(reasons), outlier_crest_score, self.outlier_crest_threshold,
                             triggered, margin, float(bool(reasons)), self.budget_split)


def _rational(x: float | Fraction) -> Fraction:
    """Interpret public decimal settings exactly at escalation boundaries."""
    if type(x) not in (int, float, Fraction) or (type(x) is float and not math.isfinite(x)):
        raise ValueError("expected a finite number")
    return Fraction(str(x)) if type(x) is float else Fraction(x)


@dataclass(frozen=True, slots=True)
class VilleCertificate:
    ville_level: int
    mode: str
    effective_kl_mbpb: Fraction
    zero_flip_required: bool
    force_exact: bool
    E_t: Fraction
    max_E: Fraction
    step_count: int
    spec_terminated: bool
    scope: Literal["observable_proxy_alarms_only"] = "observable_proxy_alarms_only"


class VilleEpisodeGuard:
    """Episode-local test supermartingale, scope="observable_proxy_alarms_only".

    Under E[X_t | F_{t-1}] <= mu_0, with a bet fixed before observing X_t,
    Ville's inequality controls observable proxy alarms only. It gives no
    guarantee about unobservable needle KL. The retry cost process can force
    exact execution independently of the statistical level.
    """

    S_max = 3
    scope = "observable_proxy_alarms_only"
    _MODES = ("base", "half_budget", "half_budget_zero_flip", "exact")

    def __init__(self, *, mu_0: float | Fraction = .01, alpha: float | Fraction = .01,
                 base_kl_mbpb: float | Fraction = 1, cap_r: int = 32,
                 safety_mask: int = ALL_SAFETY_MASK9, guard_flags: Iterable[str] = ()) -> None:
        assert_safety_guards(safety_mask, guard_flags)
        self.mu_0, self.alpha = _rational(mu_0), _rational(alpha)
        self.base_kl_mbpb = _rational(base_kl_mbpb)
        if not 0 < self.mu_0 < 1 or not 0 < self.alpha < 1 or self.base_kl_mbpb < 0:
            raise ValueError("invalid guard parameters")
        if type(cap_r) is not int or cap_r < 0:
            raise ValueError("invalid retry capacity")
        self.cap_r = cap_r
        self.fault_slots: list[int] = []
        self.retry_ids = [0] * (cap_r + 1)
        self.journal: list[object] = []
        self.paged_kv_refs: list[object] = []
        self.wipe()

    def wipe(self) -> None:
        """Clear the full retry allocation and journal, including stale tails."""
        self.E_t = self.max_E = Fraction(1)
        self.ville_level = self.step_count = self.failed_reprobes = 0
        self.spec_terminated = False
        self.cusum_u = 0.
        self.retry_ids[:] = [0] * (self.cap_r + 1)
        self.journal.clear()
        self.high_water_mark = 0
        self.fault_slots.clear()
        self.paged_kv_refs.clear()
        self.tail_run_fill_slack = 0
        self._bet: Fraction | None = None

    def certificate(self) -> VilleCertificate:
        level = 3 if self.spec_terminated else self.ville_level
        budget = Fraction(0) if level == 3 else self.base_kl_mbpb / (2 if level else 1)
        return VilleCertificate(self.ville_level, self._MODES[level], budget, level >= 2, level == 3,
                                self.E_t, self.max_E, self.step_count, self.spec_terminated)

    def commit_bet(self, lambda_t: float | Fraction) -> None:
        """Fix the next bet before observing the proxy."""
        bet = _rational(lambda_t)
        if self._bet is not None or not 0 <= bet <= 1 / self.mu_0:
            raise ValueError("bet already committed or outside [0, 1/mu_0]")
        self._bet = bet

    def step(self, X_t: float | Fraction) -> VilleCertificate:
        """Consume one prior commitment, even if the observation is invalid."""
        bet, self._bet = self._bet, None
        if bet is None:
            raise ValueError("missing predictable bet")
        x = _rational(X_t)
        if not 0 <= x <= 1:
            raise ValueError("proxy must be in [0,1]")
        self.E_t *= 1 + bet * (x - self.mu_0)
        self.max_E = max(self.max_E, self.E_t)
        self.ville_level = sum(self.max_E * self.alpha >= t for t in (1, 2, 4))
        self.step_count += 1
        self.tail_run_fill_slack = (-self.step_count) % 8
        return self.certificate()

    def record_cost(self, *, c_fast: float, I_trip: bool, c_retry: float, c_exact: float) -> float:
        """Accumulate positive linear excess. Positive CUSUM requests a reprobe."""
        if type(I_trip) is not bool or any(not math.isfinite(x) or x < 0 for x in (c_fast, c_retry, c_exact)):
            raise ValueError("invalid cost sample")
        excess = math.fsum((c_fast, I_trip * c_retry, -c_exact))
        self.cusum_u = max(0., self.cusum_u + excess)
        return excess

    @property
    def reprobe_required(self) -> bool:
        return self.cusum_u > 0 and not self.certificate().force_exact

    def reprobe(self, success: bool) -> VilleCertificate:
        if type(success) is not bool:
            raise ValueError("expected boolean reprobe outcome")
        if not self.spec_terminated:
            if success:
                self.cusum_u = 0.
            else:
                self.failed_reprobes += 1
                self.spec_terminated = self.failed_reprobes >= self.S_max
        return self.certificate()

    def record_retry(self, retry_id: int, fault_slot: int, journal_entry: object) -> None:
        """Slot zero holds the retry count. Overflow terminates speculation."""
        if any(type(x) is not int or x < 0 for x in (retry_id, fault_slot)):
            raise ValueError("invalid retry or slot")
        if self.retry_ids[0] >= self.cap_r:
            self.spec_terminated = True
            return
        self.retry_ids[0] += 1
        self.retry_ids[self.retry_ids[0]] = retry_id
        self.fault_slots.append(fault_slot)
        self.journal.append(journal_entry)
        self.high_water_mark = max(self.high_water_mark, len(self.journal))


def filter_sentinel_timing_sample(wall_ms: float, fallback: bool, ville_level: int,
                                  expected_ville_level: int, cert_digest: bytes) -> float | None:
    if (fallback is not False or type(ville_level) is not int or type(expected_ville_level) is not int
            or not 0 <= ville_level <= 3 or ville_level != expected_ville_level
            or type(cert_digest) is not bytes or len(cert_digest) != 32
            or type(wall_ms) not in (float, int) or not math.isfinite(wall_ms) or wall_ms <= 0):
        return None
    return wall_ms


def assert_abba_matched_cert(cert_a: bytes, cert_b: bytes, fallback_a: bool | Sequence[bool],
                             fallback_b: bool | Sequence[bool]) -> None:
    """Require identical allocation digests and pointwise fallback masks."""
    if type(cert_a) is not bytes or type(cert_b) is not bytes or len(cert_a) != 32 or cert_a != cert_b:
        raise ValueError("allocation certificates differ or are invalid")

    def mask(value: bool | Sequence[bool]) -> tuple[bool, ...]:
        if type(value) is bool:
            return (value,)
        if not isinstance(value, Sequence) or not value or any(type(x) is not bool for x in value):
            raise ValueError("invalid fallback mask")
        return tuple(value)

    if mask(fallback_a) != mask(fallback_b):
        raise ValueError("fallback masks differ")
