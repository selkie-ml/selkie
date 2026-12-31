"""Offline calibration against independent, positive GPU timings."""
from collections import defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median

import numpy as np

from selkie.sim import SelkieSim
from selkie.target import CalibrationCoeffs, PhysicsGapAlert


@dataclass(frozen=True, slots=True)
class Observation:
    receipt: str
    phase: str
    M: int
    ctx: int
    domain: str
    E_L: float
    actual_ms: float
    wall_ms: float | None = None
    family: str = ""
    buckets: tuple[tuple[int, int], ...] = ()
    label: str = ""

    def __post_init__(self):
        if not self.family:
            object.__setattr__(self, "family", self.phase)
        if not all(isinstance(s, str) and s for s in (self.receipt, self.phase, self.domain, self.family)):
            raise ValueError("missing observation metadata")
        if any(type(v) is not int or v <= 0 for v in (self.M, self.ctx)):
            raise ValueError("expected positive width and context")
        for x in (self.E_L, self.actual_ms, self.wall_ms if self.wall_ms is not None else 1):
            if type(x) not in (int, float) or not isfinite(x) or x <= 0:
                raise ValueError("expected positive finite acceptance and timings")
        if type(self.buckets) is not tuple or any(
                type(b) is not tuple or len(b) != 2 or any(type(i) is not int for i in b)
                or b[0] <= 0 or b[1] < 0 for b in self.buckets):
            raise ValueError("invalid width histogram")
        if self.buckets and not sum(n for _, n in self.buckets):
            raise ValueError("empty width histogram")


@dataclass(frozen=True, slots=True)
class ResidualRecord:
    M: int
    ctx: int
    E_L: float
    actual_ms: float
    pred_ms: float
    rel_err: float
    abs_err_us: float

    def __post_init__(self):
        if (not all(type(x) in (int, float) and isfinite(x) for x in asdict(self).values())
                or min(self.M, self.ctx, self.E_L, self.actual_ms, self.pred_ms) <= 0
                or self.abs_err_us < 0):
            raise ValueError("invalid numeric residual")

    @classmethod
    def from_observation(cls, obs, pred_ms):
        pred = float(pred_ms)
        return cls(obs.M, obs.ctx, obs.E_L, obs.actual_ms, pred, pred/obs.actual_ms-1,
                   abs(pred-obs.actual_ms)*1000)


def log_residual(path, record: ResidualRecord):
    """Append only fixed numeric fields. Never serialize caller-supplied labels."""
    if type(record) is not ResidualRecord:
        raise TypeError("expected a numeric ResidualRecord")
    with Path(path).open("a", encoding="ascii") as log:
        log.write(json.dumps(asdict(record), allow_nan=False, separators=(",", ":")) + "\n")


def check_physics_gap(obs, pred_ms, breakdown) -> PhysicsGapAlert | None:
    r = ResidualRecord.from_observation(obs, pred_ms)
    # Compare the prediction directly against the bounds to avoid rounding
    # 0.85 / 1 - 1 to a magnitude slightly above the strict threshold.
    if (.85*r.actual_ms <= r.pred_ms <= 1.15*r.actual_ms or
            r.actual_ms-.015 <= r.pred_ms <= r.actual_ms+.015):
        return None
    terms = tuple(sorted((key, float(value)) for key, value in dict(breakdown).items()))
    term = max(terms, key=lambda t: abs(t[1]), default=(obs.family, 0.))[0]
    hint = {"serial_drain": "dependency count or chain slope",
            "overhead": "dispatch or encoder boundaries",
            "joins": "winner occupancy or coherent traffic",
            "moe": "expert union or packed weight traffic",
            "dense": "matrix tile fill or split grid",
            "attn": "cache reuse distance or attention partition",
            "lm_head": "head tiling or output materialization",
            "draft": "draft depth or recurrent work"}.get(term, "unmodeled resource demand")
    return PhysicsGapAlert(obs.label or obs.phase, r.actual_ms, r.pred_ms, r.rel_err,
                           r.abs_err_us, term, terms, hint)


def _predict(sim, observations):
    """Weight adaptive verification by actual bucket counts, never by token count."""
    cache = {}
    for o in observations:
        buckets = o.buckets or ((o.M, 1),)
        total = sum(n for _, n in buckets)
        terms = defaultdict(float)
        pred = 0.
        for m, n in buckets:
            if not n:
                continue
            args = (o.phase, m, o.ctx, o.domain, o.E_L)
            if args not in cache:
                cache[args] = sim.predict(*args), sim.breakdown(*args)
            value, parts = cache[args]
            pred += value * n/total
            for k, v in parts.items():
                terms[k] += v * n/total
        yield pred, dict(terms)


def fit_calibration(profile, observations, *, reg_lambda=.05) -> CalibrationCoeffs:
    """Projected Gauss-Newton on relative errors with a unit-centered ridge prior.

    Only resource families are scaled. Independent GPU timings cannot identify
    sibling overlap, so those coefficients remain at their measured/default values.
    """
    if not isfinite(reg_lambda) or reg_lambda < 0:
        raise ValueError("invalid ridge penalty")
    obs = tuple(observations)
    if not obs:
        return CalibrationCoeffs(profile.key)
    payload = json.dumps([asdict(o) for o in obs], sort_keys=True, allow_nan=False)
    digest = sha256(payload.encode()).hexdigest()
    host = defaultdict(list)
    for o in obs:
        if o.wall_ms is not None:
            host[o.phase].append(1000*(o.wall_ms-o.actual_ms))
    host_us = tuple(sorted((tag, max(0., median(times))) for tag, times in host.items()))
    families = ("moe", "dense", "attn", "lm_head", "draft")
    center = np.array([1.]*len(families) + [.5])
    lower = np.array([.5]*len(families) + [.25])
    upper = np.array([1.35]*len(families) + [.85])
    actual = np.array([o.actual_ms for o in obs])

    def coefficients(x):
        return CalibrationCoeffs(profile.key, digest, tuple(zip(families, map(float, x[:-1]))),
                                 (), host_us, float(x[-1]))

    def residual(x):
        sim = SelkieSim(profile, coefficients(x))
        return np.array([t for t, _ in _predict(sim, obs)]) / actual - 1.

    x = center.copy()
    error = residual(x)
    ridge = np.sqrt(reg_lambda) * np.eye(len(x))
    for _ in range(8):
        jac = np.empty((len(obs), len(x)))
        for k in range(len(x)):
            step = 1e-4 if x[k] < upper[k] - 1e-4 else -1e-4
            moved = x.copy()
            moved[k] += step
            jac[:, k] = (residual(moved) - error) / step
        # Solve on free coordinates after fixing any variables that hit a bound.
        design = np.vstack((jac, ridge))
        rhs = np.concatenate((-error, ridge @ (center-x)))
        delta = np.zeros_like(x)
        free = np.ones(len(x), dtype=bool)
        while free.any():
            delta[free] = np.linalg.lstsq(design[:, free], rhs-design[:, ~free] @ delta[~free],
                                           rcond=None)[0]
            clipped = np.clip(x+delta, lower, upper)
            active = free & (clipped != x+delta)
            if not active.any():
                break
            delta[active] = clipped[active]-x[active]
            free[active] = False
        if np.max(np.abs(delta)) < 1e-6:
            break
        loss = error @ error + reg_lambda * np.sum((x-center)**2)
        for factor in (1., .5, .25, .125):
            candidate = np.clip(x+factor*delta, lower, upper)
            e = residual(candidate)
            if e @ e + reg_lambda*np.sum((candidate-center)**2) < loss:
                x, error = candidate, e
                break
        else:
            break
    return coefficients(x)


def _metrics(observations, predictions):
    rows, alerts = [], []
    grouped = defaultdict(list)
    for o, (pred, terms) in zip(observations, predictions, strict=True):
        alert = check_physics_gap(o, pred, terms)
        if alert:
            alerts.append(alert)
        rel = pred/o.actual_ms - 1
        grouped[o.family].append(100*abs(rel))
        rows.append(dict(receipt=o.receipt, phase=o.phase, family=o.family,
                         observation=o.label or o.phase, actual_ms=o.actual_ms, pred_ms=pred,
                         rel_err=rel, err_pct=100*abs(rel)))
    if not rows:
        raise ValueError("no timing observations")
    ape = [r["err_pct"] for r in rows]
    return dict(n=len(rows), mape_pct=sum(ape)/len(ape), median_ape_pct=median(ape),
                worst=max(rows, key=lambda r: r["err_pct"]),
                per_family_mape={k: sum(v)/len(v) for k, v in grouped.items()},
                alerts=alerts, rows=rows)


def evaluate_observations(sim, observations):
    obs = tuple(observations)
    return _metrics(obs, _predict(sim, obs))


def cross_validate(profile, observations, group_key="receipt"):
    """Leave one entire receipt or family out, preserving observation order."""
    obs = tuple(observations)
    group = group_key if callable(group_key) else lambda o: getattr(o, group_key)
    groups = defaultdict(list)
    for i, o in enumerate(obs):
        groups[group(o)].append(i)
    predictions = [None] * len(obs)
    folds = {}
    for name, indices in groups.items():
        train = [o for o in obs if group(o) != name]
        held = [obs[i] for i in indices]
        coeffs = fit_calibration(profile, train)
        estimates = list(_predict(SelkieSim(profile, coeffs), held))
        for i, value in zip(indices, estimates, strict=True):
            predictions[i] = value
        report = _metrics(held, estimates)
        folds[name] = dict(n=len(held), mape_pct=report["mape_pct"], coeffs=coeffs.to_dict())
    return dict(**_metrics(obs, predictions), folds=folds)
