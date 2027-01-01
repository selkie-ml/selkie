"""Episode-local speculative dispatch with bounded failed reprobes."""
from dataclasses import dataclass, field
from enum import Enum
import math
import os
from typing import NamedTuple

from selkie.speculative_contracts import FAULT_EMPTY, ZERO, fault_slot_is_clear, validate_guard_flag


class ControllerState(str, Enum):
    SPEC_ON = "SPEC_ON"
    EXACT_LOCKED = "EXACT_LOCKED"
    REPROBE = "REPROBE"
    EXACT_TERMINAL = "EXACT_TERMINAL"


S_MAX = 3
MIN_CLEAN_BLOCKS = 32
ALPHA_DEFAULT = 0.0025
TAU_DEFAULT = math.log(1.02)
_FORK_EPOCH: int = 0


def _on_fork_child():
    global _FORK_EPOCH
    _FORK_EPOCH += 1


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_on_fork_child)


def _count(n, minimum=0):
    if type(n) is not int or n < minimum:
        raise ValueError(f"expected integer >= {minimum}")


def _finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def _nonnegative(*values):
    if any(not _finite(x) or x < 0 for x in values):
        raise ValueError("expected finite nonnegative parameters")


def _probability(p):
    if not _finite(p) or not 0 <= p <= 1:
        raise ValueError("expected probability in [0, 1]")


def lifetime_alpha(k: int, alpha: float = ALPHA_DEFAULT) -> float:
    _count(k, 1)
    _probability(alpha)
    if not alpha:
        raise ValueError("alpha must be positive")
    return 6.0 * alpha / (math.pi ** 2 * k * k)


def log_lifetime_threshold(k: int, alpha: float = ALPHA_DEFAULT) -> float:
    """Exact log(2 / lifetime_alpha(k)) without underflowing tiny alpha."""
    _count(k, 1)
    _probability(alpha)
    if not alpha:
        raise ValueError("alpha must be positive")
    alpha_k = 6.0 * alpha / (math.pi ** 2 * k * k)
    if alpha_k >= 1e-300:
        ratio = 2.0 / alpha_k
        if math.isfinite(ratio) and ratio > 0.0:
            return math.log(ratio)
    log_alpha_k = math.log(6.0) + math.log(alpha) - 2.0 * math.log(math.pi) - 2.0 * math.log(k)
    return math.nextafter(math.log(2.0) - log_alpha_k, math.inf)


def cooldown_blocks(s: int, w0: int = 32, w_max: int = 4096) -> int:
    _count(s)
    _count(w0, 1)
    _count(w_max, w0)
    max_shift = max(0, w_max.bit_length() - w0.bit_length() + 1)
    return min(w_max, w0 << min(s, max_shift))


def saf_upper_bound(theta_abort: float, r_over_e: float = 0.0, h0_over_en: float = 0.0) -> float:
    _probability(theta_abort)
    _nonnegative(r_over_e, h0_over_en)
    return 1.0 + 2.0 * theta_abort * (1.0 + r_over_e) + h0_over_en


def should_early_abort(wave_idx: int, total_waves: int, retry_count: int,
                       cap_r: int, theta_abort: float) -> bool:
    """At a completed-wave boundary, abort on overflow or pending retries at budget."""
    _count(wave_idx)
    _count(total_waves, 1)
    _count(retry_count)
    _count(cap_r)
    _probability(theta_abort)
    if wave_idx > total_waves:
        raise ValueError("wave index past end")
    return retry_count > cap_r or (retry_count > 0 and wave_idx / total_waves >= theta_abort)


def beta_binomial_cap_r(n: int, p_star: float, kappa_burst: float,
                        q_beta_binomial: int | None = None) -> int:
    _count(n)
    _probability(p_star)
    _nonnegative(kappa_burst)
    if q_beta_binomial is not None:
        _count(q_beta_binomial)
    return min(n, max(1, math.ceil(p_star * n * kappa_burst), q_beta_binomial or 0))


def sse_cadence_mode(private_span: bool) -> str:
    if type(private_span) is not bool:
        raise ValueError("expected a boolean privacy flag")
    return "EXACT_LOCKED" if private_span else "QUANTIZED_CADENCE"


@dataclass(slots=True)
class VilleEProcess:
    """Log-space Ville e-process accumulator; wealth never overflows float64."""
    log_wealth: float = 0.0

    def __post_init__(self):
        if type(self.log_wealth) not in (int, float) or math.isnan(self.log_wealth):
            raise ValueError("log_wealth must be a non-NaN real number")
        if self.log_wealth == math.inf:
            raise ValueError("initial log_wealth cannot be +inf")
        self.log_wealth = float(self.log_wealth)

    @property
    def wealth(self) -> float:
        if self.log_wealth == -math.inf:
            return 0.0
        try:
            return math.exp(self.log_wealth)
        except OverflowError:
            return math.inf

    @wealth.setter
    def wealth(self, value: float):
        _nonnegative(value)
        self.log_wealth = -math.inf if value == 0.0 else math.log(value)

    def _next_log(self, d: float, lam: float, bound_b: float) -> float:
        if (not _finite(bound_b) or bound_b <= 0 or not _finite(lam) or lam <= 0
                or lam * bound_b > 1 or not _finite(d) or d < -bound_b):
            raise ValueError("invalid bet or observation outside the lower bound")
        factor_minus_one = lam * d
        if factor_minus_one <= -1.0:
            if factor_minus_one < -1.0 - 1e-12:
                raise ValueError("invalid bet or observation outside the lower bound")
            return -math.inf
        step = math.log1p(factor_minus_one)
        if not math.isfinite(step):
            raise ValueError("nonfinite log-wealth increment")
        if self.log_wealth == -math.inf:
            return -math.inf
        return self.log_wealth + step

    def update(self, d: float, lam: float, bound_b: float) -> float:
        self.log_wealth = self._next_log(d, lam, bound_b)
        return self.wealth


@dataclass(slots=True)
class ReprobeEvidence:
    comparison_k: int = 1
    alpha: float = ALPHA_DEFAULT
    tau: float = TAU_DEFAULT
    p_limit: float = 0.05
    dvfs_bias_j_over_4: float | None = None
    x_lower_bound: float = 1.0
    e_x: VilleEProcess = field(default_factory=VilleEProcess)
    e_i: VilleEProcess = field(default_factory=VilleEProcess)
    _committed_bets: tuple[float, float, float, float] | None = field(init=False, default=None, repr=False)

    def __post_init__(self):
        log_lifetime_threshold(self.comparison_k, self.alpha)
        _nonnegative(self.tau)
        _probability(self.p_limit)
        if not _finite(self.x_lower_bound) or self.x_lower_bound <= 0:
            raise ValueError("positive finite x_lower_bound required")
        if self.e_x is self.e_i:
            raise ValueError("independent accumulators required")

    @property
    def i_lower_bound(self) -> float:
        return max(0.0, 1.0 - self.p_limit)

    def _valid_bias(self):
        return _finite(self.dvfs_bias_j_over_4) and self.dvfs_bias_j_over_4 >= 0

    def _validate_stakes(self, lam_x, bound_x, lam_i, bound_i):
        if not _finite(bound_x) or bound_x < self.x_lower_bound:
            raise ValueError("bound_x below contract lower bound")
        min_i = self.i_lower_bound
        if not _finite(bound_i) or bound_i <= 0 or bound_i < min_i:
            raise ValueError("bound_i must be positive and >= 1 - p_limit")
        if not _finite(lam_x) or lam_x <= 0 or lam_x * bound_x > 1.0:
            raise ValueError("invalid lam_x for bound_x")
        if not _finite(lam_i) or lam_i <= 0 or lam_i * bound_i > 1.0:
            raise ValueError("invalid lam_i for bound_i")

    def commit_bets(self, lam_x: float, lam_i: float, *,
                    bound_x: float | None = None, bound_i: float | None = None) -> None:
        """Commit predictable Ville stakes strictly BEFORE observing outcomes."""
        bx = self.x_lower_bound if bound_x is None else bound_x
        bi = (self.i_lower_bound if self.i_lower_bound > 0 else 1.0) if bound_i is None else bound_i
        self._validate_stakes(lam_x, bx, lam_i, bi)
        self._committed_bets = (float(lam_x), float(bx), float(lam_i), float(bi))

    def observe(self, x_contrast, i_trip, lam_x=None, bound_x=None, lam_i=None, bound_i=None):
        """Observe one matched block using previously committed predictable stakes."""
        if not self._valid_bias():
            return
        if type(i_trip) is bool:
            raise ValueError("i_trip must be float/int, not bool")
        _probability(i_trip)
        if not _finite(x_contrast):
            raise ValueError("x_contrast must be finite")
        if self._committed_bets is not None:
            if any(v is not None for v in (lam_x, bound_x, lam_i, bound_i)):
                raise ValueError("cannot override already committed predictable stakes")
            lx, bx, li, bi = self._committed_bets
            self._committed_bets = None
        else:
            if any(v is None for v in (lam_x, bound_x, lam_i, bound_i)):
                raise ValueError("must commit predictable stakes via commit_bets() before observing")
            self._validate_stakes(lam_x, bound_x, lam_i, bound_i)
            lx, bx, li, bi = lam_x, bound_x, lam_i, bound_i
        dx = x_contrast - self.tau - self.dvfs_bias_j_over_4
        di = self.p_limit - i_trip
        # Validate both before advancing either channel on this observation.
        lwx = self.e_x._next_log(dx, lx, bx)
        lwi = self.e_i._next_log(di, li, bi)
        self.e_x.log_wealth, self.e_i.log_wealth = lwx, lwi

    def can_promote(self) -> bool:
        if not self._valid_bias():
            return False
        log_thresh = log_lifetime_threshold(self.comparison_k, self.alpha)
        return self.e_x.log_wealth > log_thresh and self.e_i.log_wealth > log_thresh


class MonitorResult(NamedTuple):
    tripped: bool
    nonfinite: bool


@dataclass(slots=True)
class LinearExcessMonitor:
    threshold: float = 1.0
    nu: float = 0.0
    value: float = field(init=False, default=0.0)

    def __post_init__(self):
        _nonnegative(self.threshold, self.nu)
        if not self.threshold:
            raise ValueError("positive threshold required")

    def update(self, excess: float) -> MonitorResult:
        if not _finite(excess):
            return MonitorResult(True, True)
        new = self.value + excess - self.nu
        if not math.isfinite(new):
            return MonitorResult(True, True)
        self.value = max(0.0, new)
        return MonitorResult(self.value >= self.threshold, False)

    def reset(self):
        self.value = 0.0


@dataclass(frozen=True, slots=True)
class DeterministicCostModel:
    t_fast_us: float
    t_guard_us: float
    t_exact_us: float
    t_retry_us: float

    def __post_init__(self):
        _nonnegative(self.t_fast_us, self.t_guard_us, self.t_exact_us, self.t_retry_us)
        if not self.t_exact_us:
            raise ValueError("positive exact cost required")

    def linear_excess(self, i_trip: float) -> float:
        return (i_trip * (self.t_exact_us + self.t_retry_us)
                - (self.t_exact_us - self.t_fast_us - self.t_guard_us)) / self.t_exact_us


@dataclass(slots=True)
class EpisodeArena:
    episode_id: str
    tenant_id: str
    cap_r: int
    journal_bytes: int
    mode_dispatch: dict[int, str] = field(init=False, default_factory=dict)
    retry_ids: bytearray = field(init=False, repr=False)
    staged_journal: bytearray = field(init=False, repr=False)
    fault_slot: list[int] = field(init=False, default_factory=lambda: list(ZERO))
    retry_count: int = field(init=False, default=0)
    retry_overflow: bool = field(init=False, default=False)
    retry_hwm: int = field(init=False, default=0)
    staged_hwm: int = field(init=False, default=0)
    wiped: bool = field(init=False, default=False)
    _fork_epoch: int = field(init=False, default=0, repr=False)
    fork_stale: bool = field(init=False, default=False)

    def __post_init__(self):
        _count(self.cap_r)
        _count(self.journal_bytes)
        self._fork_epoch = _FORK_EPOCH
        self.retry_ids = bytearray((self.cap_r + 1) * 4)
        self.staged_journal = bytearray(self.journal_bytes)

    def check_fork_fresh(self) -> bool:
        if self._fork_epoch != _FORK_EPOCH:
            if not self.fork_stale:
                self.fork_stale = True
                self.wipe()
            return False
        return True

    def set_site_mode(self, site_id, mode, *, guard_flag="SPEC_ON"):
        if not self.check_fork_fresh():
            raise RuntimeError("stale arena after fork")
        validate_guard_flag(guard_flag)
        _count(site_id)
        if mode not in ("spec", "exact"):
            raise ValueError("invalid dispatch mode")
        self.mode_dispatch[site_id] = mode
        self.wiped = False

    def get_site_mode(self, site_id):
        _count(site_id)
        if not self.check_fork_fresh():
            return "exact"
        return self.mode_dispatch.get(site_id, "exact")

    def write_retry_id(self, idx, val):
        """The extra slot is an overflow sentinel. High-water marks count bytes."""
        if not self.check_fork_fresh():
            raise RuntimeError("stale arena after fork")
        _count(idx)
        _count(val)
        if val > 0xFFFFFFFF:
            raise ValueError("retry ID exceeds uint32")
        self.wiped = False
        self.retry_count = max(self.retry_count, idx + 1)
        if idx >= self.cap_r:
            self.retry_overflow = True
        if idx <= self.cap_r:
            end = (idx + 1) * 4
            self.retry_ids[end-4:end] = val.to_bytes(4, "little")
            self.retry_hwm = max(self.retry_hwm, end)

    def stage_bytes(self, offset, data):
        if not self.check_fork_fresh():
            raise RuntimeError("stale arena after fork")
        _count(offset)
        data = memoryview(data).cast("B")
        end = offset + len(data)
        if end > self.journal_bytes:
            raise ValueError("journal overflow")
        self.staged_journal[offset:end] = data
        self.staged_hwm = max(self.staged_hwm, end)
        self.wiped = False

    def read_retry_ids(self) -> bytes:
        if not self.check_fork_fresh():
            return b""
        return bytes(self.retry_ids)

    def read_staged_journal(self) -> bytes:
        if not self.check_fork_fresh():
            return b""
        return bytes(self.staged_journal)

    def wipe(self) -> bool:
        for buf in (self.retry_ids, self.staged_journal):
            buf[:] = bytes(len(buf))
        self.mode_dispatch.clear()
        self.fault_slot[:] = ZERO
        self.retry_count = self.retry_hwm = self.staged_hwm = 0
        self.retry_overflow = False
        self.wiped = not (any(self.retry_ids) or any(self.staged_journal) or any(self.fault_slot))
        return self.wiped


class W60Controller:
    """Own one episode arena. Only the active comparison can authorize promotion."""

    def __init__(self, arena: EpisodeArena, cost_model: DeterministicCostModel, *,
                 site_id: int = 0, w0: int = 32, w_max: int = 4096, s_max: int = S_MAX,
                 alpha: float = ALPHA_DEFAULT, tau: float = TAU_DEFAULT, p_limit: float = 0.05,
                 dvfs_bias_j_over_4: float | None = None, excess_threshold: float = 1.0,
                 trip_threshold: float = 1.0, nu: float = 0.0, x_lower_bound: float = 1.0):
        _count(site_id)
        _count(s_max, 1)
        if s_max > S_MAX:
            raise ValueError("reprobe cap exceeds lifetime limit")
        cooldown_blocks(0, w0, w_max)
        log_lifetime_threshold(1, alpha)
        _nonnegative(tau)
        _probability(p_limit)
        if not _finite(x_lower_bound) or x_lower_bound <= 0:
            raise ValueError("positive finite x_lower_bound required")
        self.arena, self.cost_model, self.site_id = arena, cost_model, site_id
        self.w0, self.w_max, self.s_max = w0, w_max, s_max
        self.alpha, self.tau, self.p_limit = alpha, tau, p_limit
        self.dvfs_bias_j_over_4 = dvfs_bias_j_over_4
        self.x_lower_bound = x_lower_bound
        self.excess_monitor = LinearExcessMonitor(excess_threshold, nu)
        self.trip_monitor = LinearExcessMonitor(trip_threshold, p_limit)
        self._fork_epoch = _FORK_EPOCH
        self.fork_stale = False
        self.reprobes_used = self.failed_reprobes = self.clean_blocks = self.comparison_k = 0
        self._active: ReprobeEvidence | None = None
        self.state = ControllerState.SPEC_ON
        if not self._check_fork_fresh():
            return
        if fault_slot_is_clear(tuple(arena.fault_slot)):
            arena.set_site_mode(site_id, "spec")
        else:
            self.wipe()

    def _check_fork_fresh(self) -> bool:
        arena_fresh = self.arena.check_fork_fresh()
        if self._fork_epoch != _FORK_EPOCH or not arena_fresh:
            if not self.fork_stale:
                self.fork_stale = True
                self.wipe()
            return False
        return True

    def _live(self):
        if not self._check_fork_fresh() or self.state == ControllerState.EXACT_TERMINAL:
            return False
        if not fault_slot_is_clear(tuple(self.arena.fault_slot)):
            self.wipe()
            return False
        return True

    def _lock(self):
        if self.reprobes_used >= self.s_max:
            self.wipe()
            return
        self.clean_blocks = 0
        self.state = ControllerState.EXACT_LOCKED
        self.arena.set_site_mode(self.site_id, "exact")

    def observe_step(self, i_trip: float, *, linear_excess_override: float | None = None,
                     safety_fault: bool = False) -> ControllerState:
        if not self._live():
            return self.state
        if safety_fault:
            self.wipe()
        elif self.state == ControllerState.SPEC_ON:
            if type(i_trip) is bool:
                raise ValueError("i_trip must be float/int, not bool")
            if linear_excess_override is not None and type(linear_excess_override) is bool:
                raise ValueError("linear_excess_override must be float/int, not bool")
            if _finite(i_trip):
                _probability(i_trip)
            excess = (self.cost_model.linear_excess(i_trip) if linear_excess_override is None
                      else linear_excess_override)
            cost = self.excess_monitor.update(excess)
            trips = self.trip_monitor.update(i_trip)
            if cost.tripped or trips.tripped:
                self._lock()
        return self.state

    def record_exact_block(self, count: int = 1) -> ControllerState:
        if self._live() and self.state == ControllerState.EXACT_LOCKED:
            _count(count, 1)
            self.clean_blocks += count
        return self.state

    def begin_reprobe(self) -> ReprobeEvidence | None:
        if not self._live() or self.state != ControllerState.EXACT_LOCKED:
            return None
        if self.reprobes_used >= self.s_max:
            self.wipe()
            return None
        cooldown = cooldown_blocks(self.reprobes_used, self.w0, self.w_max)
        if self.clean_blocks < max(MIN_CLEAN_BLOCKS, cooldown):
            return None
        self.reprobes_used += 1
        self.comparison_k += 1
        self._active = ReprobeEvidence(self.comparison_k, self.alpha, self.tau, self.p_limit,
                                       self.dvfs_bias_j_over_4, self.x_lower_bound)
        self.state = ControllerState.REPROBE
        return self._active

    def _reset_monitors(self):
        self.excess_monitor.reset()
        self.trip_monitor.reset()

    def finish_reprobe(self, evidence: ReprobeEvidence, *,
                       contention_detected: bool = False) -> ControllerState:
        if not self._live() or self.state != ControllerState.REPROBE:
            return self.state
        if evidence is not self._active:
            raise ValueError("evidence belongs to another comparison")
        # Evaluate promotion decision BEFORE clearing _active so errors never strand REPROBE.
        promote = (not contention_detected) and evidence.can_promote()
        self._active = None
        if promote:
            self._reset_monitors()
            self.clean_blocks = 0
            self.state = ControllerState.SPEC_ON
            self.arena.set_site_mode(self.site_id, "spec")
        else:
            self.failed_reprobes += 1
            if self.reprobes_used >= self.s_max:
                self.wipe()
            elif self.arena.wipe():
                self._lock()
            else:
                self.wipe()
        return self.state

    def wipe(self) -> bool:
        self.state = ControllerState.EXACT_TERMINAL
        self._active = None
        self.clean_blocks = 0
        self._reset_monitors()
        return self.arena.wipe()

    def export_telemetry(self) -> dict[str, int | float | str | bool]:
        self._check_fork_fresh()
        return {
            "state": self.state.value,
            "reprobes_used": self.reprobes_used,
            "failed_reprobes": self.failed_reprobes,
            "comparison_k": self.comparison_k,
            "clean_blocks": self.clean_blocks,
            "fork_stale": self.fork_stale,
            "wiped": self.arena.wiped,
        }
