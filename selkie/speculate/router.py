"""Episode-local renewal reward routing. All times are in milliseconds."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Mapping

import numpy as np

from .types import (
    CandidateTree, DecodeMode, DEFAULT_ROUND_COSTS, RoundCostModel, SamplingConfig,
    WipeReceipt,
)


@dataclass(frozen=True, slots=True)
class Action:
    route: str
    width: int
    cost: float
    length: float


_WIDTHS = {"R1": (4, 8, 12, 16), "R2": (4, 8, 12), "R3": (4, 8)}
_GREEDY = {4: 1.98, 8: 2.55, 12: 2.65}
_SAMPLING = {4: 3.15, 8: 4.75, 12: 5.0}


def _geom_q(width: int, forecast: float) -> float:
    """Solve sum_{k=1..width-1} q^k == forecast - 1 for smooth hazard priors."""
    target = min(width - 1., max(0., forecast - 1.))
    if target <= 0.:
        q = 0.
    elif target >= width - 1.:
        q = 1.
    else:
        lo, hi = 0., 1.
        for _ in range(28):
            mid = .5 * (lo + hi)
            s = sum(mid ** k for k in range(1, width))
            if s < target:
                lo = mid
            else:
                hi = mid
        q = .5 * (lo + hi)
    return q


class AdaptiveRouter:
    """Choose before drafting, then reprice verification with draft cost sunk.

    Each depth tracks the Bernoulli event that a round passes that depth.
    Copy observations mature against subsequent commits even when another
    route won. A truncated suffix supplies no evidence about deeper edges.
    """

    def __init__(self, costs: RoundCostModel = DEFAULT_ROUND_COSTS,
                 sampling: SamplingConfig = SamplingConfig(), *,
                 verify_widths=(1, 4, 8, 12, 16), ewma_gamma: float | None = None,
                 online_stop: bool = False, stop_a: float = 1., stop_b: float = 0.,
                 r4_escape_margin: float | None = None, bonus_margin_ema_gamma: float = .88,
                 draft_step_ms: float | None = None, r4_probe_interval: int = 16):
        if ((ewma_gamma is not None and not 0 < ewma_gamma <= 1)
                or not 0 < bonus_margin_ema_gamma <= 1
                or not math.isfinite(stop_a) or stop_a <= 0 or not math.isfinite(stop_b)
                or (r4_escape_margin is not None and not math.isfinite(r4_escape_margin))
                or (draft_step_ms is not None and (draft_step_ms < 0 or not math.isfinite(draft_step_ms)))
                or type(r4_probe_interval) is not int or r4_probe_interval < 1):
            raise ValueError("invalid stopping calibration, decay or draft step cost")
        self.ewma_gamma = ewma_gamma
        self.online_stop = online_stop
        self.stop_a, self.stop_b = stop_a, stop_b
        self.r4_escape_margin = r4_escape_margin
        self.bonus_margin_ema_gamma = bonus_margin_ema_gamma
        self.draft_step_ms = draft_step_ms
        self.r4_probe_interval = r4_probe_interval
        self._r4_streak = 0
        self._bonus_margin = self._bonus_margin_ema = None
        self.costs = costs
        self.verify_widths = frozenset(verify_widths)
        if 1 not in self.verify_widths:
            raise ValueError("the target must support single-token verification")
        self.sampled = sampling.mode != DecodeMode.GREEDY
        native = None if self.sampled else costs.native_r3_ms
        self._prior_time = (native[8] if native and 8 in native else
                            costs.verify_ms.get(8, DEFAULT_ROUND_COSTS.verify_ms[8])
                            + costs.draft_ms.get(8, DEFAULT_ROUND_COSTS.draft_ms[8]))
        self.reward = 2.55
        self.spent = self._prior_time
        self.has_evidence = True
        # Forecasts can depend on episode observations. Cache exact inputs locally.
        self._geom_q = lru_cache(maxsize=256)(_geom_q)
        self._counts = {}
        self._pending = []

    @property
    def rho(self):
        return self.reward / self.spent

    def widths(self, route):
        if self.online_stop and route in ("R2", "R3"):
            return tuple(sorted(m for m in self.verify_widths if m > 1 and m in self.costs.verify_ms))
        return tuple(m for m in _WIDTHS[route] if m in self.verify_widths
                     and m in self.costs.verify_ms
                     and (route == "R1" or m in self.costs.draft_ms))

    def predict_step_prob(self, margin, *, pre_draw_top1=None) -> float:
        """Only inputs available before sampling the current offer are admissible."""
        if margin is None:
            if pre_draw_top1 is None or not 0 <= pre_draw_top1 <= 1:
                raise ValueError("expected pre-draw probability or margin")
            return float(pre_draw_top1)
        z = self.stop_a * float(margin) + self.stop_b
        if math.isnan(z):
            raise ValueError("invalid margin")
        e = math.exp(-abs(z))
        return (1. if z >= 0 else e) / (1. + e)

    def step_cost(self, j, draft_step_ms=None):
        """Use a measured per-step time or the enclosing bucket's cost per edge."""
        td = self.draft_step_ms if draft_step_ms is None else draft_step_ms
        if td is None:
            costs = self.costs.draft_ms
            if not costs:
                raise ValueError("missing draft step cost")
            width = min((m for m in costs if m > j), default=max(costs))
            td = costs[width] / max(1, width - 1)
        if not math.isfinite(td) or td < 0:
            raise ValueError("invalid draft step cost")
        return td

    def step_breakeven_prob(self, j, prefix_probs, *, draft_step_ms=None,
                            verify_cost_fn=None) -> float:
        """Marginal renewal-reward threshold, deliberately not clipped at one."""
        if j < 1 or len(prefix_probs) != j - 1:
            raise ValueError("expected one probability per preceding depth")
        survival = length = 1.
        for p in prefix_probs:
            if not 0 <= p <= 1:
                raise ValueError("invalid prefix probability")
            survival *= p
            length += survival
        td = self.step_cost(j, draft_step_ms)
        if verify_cost_fn is None:
            tv = self.costs.verify_ms
            widths = sorted(w for w in self.verify_widths if w in tv) or sorted(tv)

            def verify_cost_fn(m):
                # Charge the smallest physical verify bucket that holds m rows.
                bucket = min((w for w in widths if w >= m), default=widths[-1])
                return float(tv[bucket])

        current = verify_cost_fn(j)
        delta = td + (verify_cost_fn(j + 1) - current)
        return length / max(survival, 1e-12) * delta / ((j - 1) * td + current)

    def should_continue_draft(self, j, p_hat_j, prefix_probs, *, draft_step_ms=None) -> bool:
        return bool(p_hat_j > self.step_breakeven_prob(
            j, prefix_probs, draft_step_ms=draft_step_ms))

    def observe_bonus_margin(self, margin: float):
        if not math.isfinite(margin):
            raise ValueError("invalid bonus margin")
        gamma = self.bonus_margin_ema_gamma
        self._bonus_margin = float(margin)
        self._bonus_margin_ema = (float(margin) if self._bonus_margin_ema is None
                                  else gamma * self._bonus_margin_ema + (1. - gamma) * margin)

    def should_escape_r4(self, prev_bonus_margin=None, *, route="R3") -> bool:
        if prev_bonus_margin is None:
            prev_bonus_margin = self._bonus_margin
        if (self.r4_escape_margin is not None and prev_bonus_margin is not None
                and prev_bonus_margin < self.r4_escape_margin):
            return True
        active_route = route if route in ("R2", "R3") else "R3"
        widths = self.widths(active_route)
        if not widths or (self.draft_step_ms is None and not self.costs.draft_ms):
            return True
        # Periodic re-probe prevents permanent R4 lockout after transient hard spans.
        if self._r4_streak >= self.r4_probe_interval:
            return False
        obs_route = None
        for candidate in (active_route, "R3" if active_route == "R2" else "R2"):
            key = self._key(candidate, 0, 0)
            if key in self._counts:
                obs_route = candidate
                counts = self._counts[key]
                break
        # Let the first chain supply evidence, and allow re-probe once EWMA risk decays out.
        if obs_route is None or float(counts[1, 0]) < .25:
            return False
        tv = self.costs.verify_ms
        priors = _SAMPLING if self.sampled else _GREEDY
        for m in widths:
            el = self.estimate(obs_route, m, priors.get(m, min(m, priors[8])))
            cost = tv[m] + (m - 1) * self.step_cost(m - 1)
            if el / cost > 1. / tv[1]:
                return False
        return True

    @staticmethod
    def _key(route, width, forecast):
        # Share neural depth-survival across widths so R3(4) never starves R3(8),
        # while separating incidental hits from long copy runs on R1.
        if route in ("R2", "R3"):
            return route, 0, 0
        return route, width, int(forecast >= 5.) if route == "R1" else 0

    def estimate(self, route, width, forecast):
        forecast = min(width, max(1., float(forecast)))
        counts = self._counts.get(self._key(route, width, forecast))
        if counts is None:
            return forecast
        if route in ("R2", "R3"):
            # Kaplan-Meier conditional hazard P(pass d | pass d-1) with
            # geometric prior weight 2.0 and sibling-breadth transfer for w < 8.
            q = self._geom_q(width, forecast)
            if width < 8:
                ref_f = _SAMPLING[8] if self.sampled else _GREEDY[8]
                q_ref = self._geom_q(8, ref_f)
                scale = min(1., q / q_ref) if q_ref > 0. else 1.
            else:
                scale = 1.
            hits = counts[0]
            risk = counts[1]
            surv = 1.
            total = 1.
            for d in range(width - 1):
                h = (2. * q + scale * float(hits[d])) / (2. + float(risk[d]))
                surv *= h
                total += surv
            return total
        # A single prior round. Distribute its expected extra tokens over
        # depths in prefix order so deeper observations remain censored.
        prior = np.clip(forecast - np.arange(1, width), 0., 1.)
        hits = counts[0, :width - 1]
        trials = counts[1, :width - 1]
        return 1. + float(np.sum((prior + hits) / (1 + trials)))

    def choose(self, copies: Mapping[int, CandidateTree | float], *, has_draft=True):
        tv, td = self.costs.verify_ms, self.costs.draft_ms
        if self.online_stop and has_draft:
            # The chain buys one edge at a time. Its width here is only a cap.
            route = "R2" if copies else "R3"
            if self.should_escape_r4(route=route):
                return Action("R4", 1, tv[1], 1.)
            return Action(route, max(self.widths(route)), tv[1], 1.)
        actions = [Action("R4", 1, tv[1], 1.)]
        priors = _SAMPLING if self.sampled else _GREEDY
        native = None if self.sampled else self.costs.native_r3_ms
        if has_draft:
            for m in self.widths("R3"):
                el = self.estimate("R3", m, priors[m])
                cost = native[m] if native and m in native else tv[m] + td[m]
                actions.append(Action("R3", m, cost, el))
        copy_el = {}
        for m in self.widths("R1"):
            if m not in copies:
                continue
            tree = copies[m]
            prior = tree.forecast_el if isinstance(tree, CandidateTree) else tree
            copy_el[m] = self.estimate("R1", m, prior)
        if has_draft and copy_el:
            for m in self.widths("R2"):
                copy = max((el for w, el in copy_el.items() if w <= m), default=1.)
                if copy <= 1.:
                    continue
                base = priors[m] if self.sampled else 1.
                el = self.estimate("R2", m, priors[m] + .25 * (copy - base))
                actions.append(Action("R2", m, tv[m] + td[m], el))
        # Sampling often sustains 4.5–5 tokens. The cheaper copy pass
        # may skip neural evaluation only on strictly better survival.
        # Under pipelined native R3 (which already applies suffix boost over
        # live history inside its 8-node tree), switching to unpipelined R1
        # incurs host sync, pipeline drain, and draft tap catch-up (~7 ms).
        # Without mounted external evidence unseen by the draft, live-history
        # R1 can only beat native R3(8) on long wide copies (m > 8, el >= 9).
        incumbent = max(a.length for a in actions)
        r1_switch = 7.0 if (has_draft and native) else 0.
        for m, el in copy_el.items():
            if has_draft and native and not self.has_evidence and (m <= 8 or el < 9.):
                continue
            if not self.sampled or el > incumbent:
                cost = tv[m] + r1_switch
                actions.append(Action("R1", m, cost, el))
        # Minimize expected ms/tok (maximize E[L] / E[T]) in the current
        # contextual state so an earlier R1 copy burst cannot push non-copy
        # rounds down to R4 and a low-rho streak cannot over-spend on wider M.
        return max(actions, key=lambda a: (a.length / a.cost, -a.cost))

    def post(self, action: Action, estimates: Mapping[int, float]):
        """Consume only pre-draw forecasts. Charge the draft actually bought."""
        if action.route not in ("R2", "R3"):
            return action
        tv = self.costs.verify_ms
        sunk = self.costs.draft_ms[action.width]
        widths = self.widths(action.route)
        if 4 in widths and estimates[4] < tv[4] / tv[1]:
            return Action("R4", 1, tv[1] + sunk, 1.)
        width = max((m for m in widths if m in estimates),
                    key=lambda m: (estimates[m] / tv[m], -tv[m]))
        return Action(action.route, width, tv[width] + sunk, estimates[width])

    def _record(self, key, hits, exposed):
        if key not in self._counts:
            max_w = max(_WIDTHS[key[0]]) if key[1] == 0 else key[1]
            if self.online_stop and key[0] in ("R2", "R3"):
                max_w = max(max_w, max(self.verify_widths))
            dtype = np.int64 if self.ewma_gamma is None else np.float64
            self._counts[key] = np.zeros((2, max_w - 1), dtype=dtype)
        counts = self._counts[key]
        if self.ewma_gamma is not None:
            counts *= self.ewma_gamma
        counts[0, :hits] += 1
        counts[1, :exposed] += 1

    def observe(self, action: Action, committed, copies=None, *, censored=False, shadows=()):
        """Score copy and deterministic shadow trees on the same committed stream.

        Sampled rejection trees admit no such counterfactual. Their acceptances
        come solely from the actual target transaction.
        """
        tokens = tuple(committed)
        self.reward += len(tokens)
        self.spent += action.cost
        if action.route == "R4":
            self._r4_streak += 1
            if self.online_stop and self.ewma_gamma is not None:
                # A serial round is censored at depth zero. Age the evidence back
                # toward the prior so a temporary hard span cannot lock out R2/R3.
                for route_name in ("R2", "R3"):
                    key = self._key(route_name, 0, 0)
                    if key in self._counts:
                        self._record(key, 0, 0)
        else:
            self._r4_streak = 0
        if action.route in ("R2", "R3") and not shadows:
            hits = len(tokens) - 1
            exposed = hits if (censored or hits == action.width - 1) else hits + 1
            self._record(self._key(action.route, action.width, action.length), hits, exposed)
        for width, tree in (copies or {}).items():
            if width in _WIDTHS["R1"]:
                key = self._key("R1", width, tree.forecast_el)
                self._pending.append((key, width, frozenset(tree.paths), ()))
        for tree in shadows:
            key = self._key(tree.route, tree.width, tree.forecast_el)
            self._pending.append((key, tree.width, frozenset(tree.paths), ()))
        pending = []
        for key, width, paths, prefix in self._pending:
            for token in tokens:
                child = prefix + (token,)
                if child not in paths:
                    exposed = len(prefix) + 1 if key[0] in ("R2", "R3") else width - 1
                    self._record(key, len(prefix), min(exposed, width - 1))
                    break
                prefix = child
                if len(prefix) == width - 1:
                    self._record(key, len(prefix), len(prefix))
                    break
            else:
                pending.append((key, width, paths, prefix))
        self._pending = pending

    def wipe(self):
        size = sum(array.nbytes for array in self._counts.values())
        zero = True
        for array in self._counts.values():
            array.fill(0)
            zero &= not array.any()
        self._counts.clear()
        self._pending.clear()
        self._geom_q.cache_clear()
        self._bonus_margin = self._bonus_margin_ema = None
        self._r4_streak = 0
        self.reward = 2.55
        self.spent = self._prior_time
        return WipeReceipt(size, zero, 0)
