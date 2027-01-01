"""Offline calibration against independent, positive GPU timings."""
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from selkie.counters import validate_counter_batch
from selkie.learn_math import canonical_row_sort_key, continuous_shrinkage_lambda
from selkie.sim import SelkieSim
from selkie.target import (CalibrationCoeffs, CusumDriftState, PhysicalCalibrationOverlay,
                           PhysicsGapAlert, RegimeCalibration, SkuFingerprint,
                           SkuFingerprintMismatch, TargetProfile)
from selkie.train_sim import (TrainingConfig, _resolve_training_betas, canonical_training_family,
                              simulate_training)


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


@dataclass(frozen=True, slots=True)
class TrainingObservation:
    """One measured training step and its baseline, both including handoff."""
    receipt: str
    family: str
    actual_ms: float
    pred_ms: float | None = None
    hardware: str = ""
    revision: str = ""
    codec: str = "bf16"
    batch_size: int = 1
    handoff_offset_ms: float = 0.
    spec: Any = None
    cfg: TrainingConfig | None = None
    remat: Any = None
    sharding: Any = None
    interconnect: Any = None

    def __post_init__(self):
        if (not all(isinstance(s, str) for s in (self.receipt, self.hardware, self.revision, self.codec))
                or not self.receipt.strip() or not self.codec.strip()):
            raise ValueError("invalid training observation metadata")
        canonical_training_family(self.family)
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("expected a positive batch_size")
        if (not isfinite(self.handoff_offset_ms) or self.handoff_offset_ms < 0
                or not isfinite(self.actual_ms) or self.actual_ms <= self.handoff_offset_ms):
            raise ValueError("expected positive finite actual time after handoff")
        if self.pred_ms is None and self.spec is None:
            raise ValueError("expected pred_ms or a training spec")


@dataclass(frozen=True, slots=True)
class TrainingHierarchyFit:
    """Advisory fit. Effects are centered log multipliers at the mean log2 batch."""
    coeffs: CalibrationCoeffs
    revision: str
    intercept: float
    hardware_effects: tuple[tuple[str, float], ...]
    family_effects: tuple[tuple[str, float], ...]
    revision_effects: tuple[tuple[str, float], ...]
    codec_effects: tuple[tuple[str, float], ...]
    batch_slope: float
    family_betas: tuple[tuple[str, float], ...]
    handoff_offset_ms: float
    train_mape_pct: float
    loo_mape_pct: float
    baseline_loo_mape_pct: float
    committed: bool
    reason: str


def _training_baseline(obs, profile):
    pred = obs.pred_ms
    if pred is None:
        pred = simulate_training(obs.spec, profile, obs.cfg or TrainingConfig(), remat=obs.remat,
                                 sharding=obs.sharding, interconnect=obs.interconnect).step_ms
    if not isfinite(pred) or pred <= obs.handoff_offset_ms:
        raise ValueError("expected positive finite predicted time after handoff")
    return pred


def _fit_log_effects(features, residual, train, blocks, ridge):
    """Fit centered effects on this fold only. Unseen levels use the parent mean."""
    center = features[train].mean(axis=0)
    design = features - center
    design[:, 0] = 1.
    for block in blocks:
        unseen = features[:, block] @ center[block] == 0
        design[unseen, block] = 0.

    x, y = design[train], residual[train]
    penalty = np.sqrt(ridge) * np.eye(x.shape[1])[1:]
    weights = np.ones(len(y))
    for _ in range(10):
        root = np.sqrt(weights)
        lhs = np.vstack((x * root[:, None], penalty))
        rhs = np.concatenate((y * root, np.zeros(len(penalty))))
        beta = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        error = np.abs(y - x @ beta)
        updated = .15 / np.maximum(.15, error)
        if np.max(np.abs(updated - weights)) < 1e-9:
            break
        weights = updated
    fitted = design @ beta
    # Export the contribution of each level, including its centering adjustment.
    for block in blocks:
        beta[block] -= center[block] @ beta[block]
    return beta, fitted


def fit_training_hierarchy(profile, observations, *, revision="", ridge=.05) -> TrainingHierarchyFit:
    """Fit offline log residuals, holding out entire receipts where possible.

    Each row retains its own fixed handoff. The reported offset is their median.
    Without a holdout, report baseline error in both LOO fields and decline commit.
    """
    if not isfinite(ridge) or ridge < 0:
        raise ValueError("invalid ridge penalty")
    obs = tuple(observations)
    if any(not isinstance(o, TrainingObservation) for o in obs):
        raise TypeError("expected TrainingObservation instances")
    if not obs:
        return TrainingHierarchyFit(CalibrationCoeffs(profile.key), revision, 0., (), (), (), (),
                                    0., (), 0., 0., 0., 0., False, "insufficient_observations")

    pred = np.array([_training_baseline(o, profile) for o in obs], dtype=float)
    actual = np.array([o.actual_ms for o in obs], dtype=float)
    offsets = np.array([o.handoff_offset_ms for o in obs], dtype=float)
    adjusted = pred - offsets
    residual = np.log(actual - offsets) - np.log(adjusted)
    groups = [(o.hardware or profile.key.sku, canonical_training_family(o.family),
               o.revision or revision, o.codec) for o in obs]
    columns = [np.ones(len(obs))]
    blocks, levels = [], []
    for labels in zip(*groups):
        names = sorted(set(labels))
        levels.append(names)
        blocks.append(slice(len(columns), len(columns) + len(names)))
        labels = np.asarray(labels)
        columns.extend(labels == name for name in names)
    columns.append(np.log2([o.batch_size for o in obs]))
    features = np.column_stack(columns)

    def mape(estimate):
        return float(100 * np.mean(np.abs(estimate / actual - 1.)))

    def fit(train):
        beta, multiplier = _fit_log_effects(features, residual, train, blocks, ridge)
        return beta, offsets + adjusted * np.exp(multiplier)

    beta, fitted = fit(slice(None))
    effects = [tuple(zip(names, map(float, beta[block]))) for names, block in zip(levels, blocks)]
    family_betas = tuple((name, float(np.clip(np.exp(beta[0] + effect), .50, 1.35)))
                         for name, effect in effects[1])
    payload = (revision, ridge, groups, [o.receipt for o in obs], [o.batch_size for o in obs],
               actual.tolist(), pred.tolist(), offsets.tolist())
    digest = sha256(json.dumps(payload, allow_nan=False).encode()).hexdigest()
    coeffs = CalibrationCoeffs(profile.key, digest, family_betas)
    _resolve_training_betas(coeffs, profile)

    baseline = mape(pred)
    loo = baseline
    committed = False
    reason = "insufficient_observations"
    if len(obs) >= 2:
        receipts = np.array([o.receipt for o in obs])
        folds = receipts if len(set(receipts)) >= 2 else np.arange(len(obs))
        held_out = np.empty_like(pred)
        for group in np.unique(folds):
            held = folds == group
            _, estimates = fit(~held)
            held_out[held] = estimates[held]
        loo = mape(held_out)
        committed = baseline - loo >= 1.
        reason = "loo_improved" if committed else "insufficient_loo_improvement"
    return TrainingHierarchyFit(coeffs, revision, float(beta[0]), *effects, float(beta[-1]),
                                family_betas, float(np.median(offsets)), mape(fitted), loo,
                                baseline, committed, reason)


_HUBER_DELTA = .12
_STREAM = ("dense_stream", "stream")
_GATHER = ("gqa_paged_decode", "moe_gather")
_FUSED = "fused_epilogue_elemwise"
_QUANT = "quant_gemm_w8a8"


def _weights(rows):
    # Variance of the mean log timing, with timer resolution and structural noise.
    def variance(row):
        n = len(row.raw_us)
        return np.var(np.log(row.raw_us), ddof=1) / n if n > 1 else 0.

    return np.array([1. / (max(variance(row), (.2 / row.duration_us)**2) + .015**2)
                     for row in rows])


def _column(attrs, *names, default=None):
    def value(row):
        # Compiler analyses remain nested in TPU envelopes. Explicit workload
        # counts take precedence over inferred compiler work.
        for source in (row, row.get("cost_analysis"), row.get("memory_analysis")):
            if isinstance(source, Mapping):
                for key in names:
                    if key in source:
                        return source[key]
        return default

    values = [value(row) for row in attrs]
    if any(type(v) not in (int, float) or not isfinite(v) or v < 0 for v in values):
        raise ValueError(f"missing or invalid physical attribute {names[0]}")
    return np.asarray(values, dtype=float)


class _PhysicalModel:
    """A maximum of competing pipes followed by additive terms, all in µs.

    Each column is work multiplied by a unit cost, or divided by a rate.
    The first 'pipes' terms overlap each other and the fixed memory floor.
    """

    def __init__(self, specs, fixed, *, pipes=0, floor=0., baseline=None):
        names, columns, powers, prior, sigma, lower, upper = zip(*specs)
        self.names = names
        self.work = np.stack(columns, axis=-1)
        self.powers = np.array(powers)
        self.prior = np.array(prior, dtype=float)
        self.precision = 1. / np.square(sigma)
        self.lo = np.log(lower / self.prior)
        self.hi = np.log(upper / self.prior)
        self.fixed, self.pipes, self.floor = fixed, pipes, floor
        self.baseline = self.predict(self.prior) if baseline is None else baseline

    def predict(self, theta, *, jacobian=False):
        terms = self.work * np.power(theta, self.powers)[..., None, :]
        pred = self.fixed + terms[..., self.pipes:].sum(axis=-1)
        if self.pipes:
            overlap = terms[..., :self.pipes]
            peak = np.maximum(self.floor, overlap.max(axis=-1))
            pred = pred + peak
            if jacobian:
                # Choose a single subgradient at exact ties.
                winner = np.argmax(overlap, axis=-1)
                overlap *= (winner[..., None] == np.arange(self.pipes)) & (overlap >= peak[..., None])
        if not np.all(np.isfinite(pred) & (pred > 0)):
            raise ValueError("invalid predicted physical duration")
        if jacobian:
            return pred, terms * self.powers / pred[..., None]
        return pred


def _tier_b_priors(profile):
    return dict(bw_stream_read_gbs=profile.dram_read_gbs, bw_write_gbs=profile.dram_write_gbs,
                tau_launch_us=profile.issue_us, raw_barrier_us=profile.serial_drain_us)


def _traffic(attrs):
    # XLA's "bytes accessed" is a total. Never add output traffic twice.
    rows = []
    for row in attrs:
        cost = row.get("cost_analysis")
        if isinstance(cost, Mapping) and not row.keys() & {"read_bytes", "shape_bytes", "bytes", "stream_bytes"}:
            total = cost.get("bytes accessed", cost.get("bytes_accessed"))
            if total is not None and not cost.keys() & {"read_bytes", "shape_bytes", "bytes", "stream_bytes"}:
                write = row.get("write_bytes", cost.get("write_bytes", 0))
                if type(total) not in (int, float) or type(write) not in (int, float):
                    raise ValueError("invalid compiler byte counts")
                row = dict(row, read_bytes=total - write)
        rows.append(row)
    read = _column(rows, "read_bytes", "shape_bytes", "bytes", "stream_bytes", default=0.)
    write = _column(attrs, "write_bytes", default=0.)
    return read, write


def _stream_model(attrs, profile):
    read, write = _traffic(attrs)
    launches = _column(attrs, "launches", default=0.)
    barriers = _column(attrs, "barriers", default=0.)
    priors = _tier_b_priors(profile)
    specs = []
    for (key, prior), work, power in zip(priors.items(), (read/1000, write/1000, launches, barriers),
                                         (-1, -1, 1, 1)):
        sigma, lo, hi = (.15, .55, 1.05) if power < 0 else (.45, .25, 4.)
        specs.append((key, work, power, prior, sigma, lo * prior, hi * prior))
    return _PhysicalModel(specs, 0.)


def _regime_model(kind, attrs, tier_b, profile):
    if kind in _STREAM:
        return _stream_model(attrs, profile)
    bw = tier_b["bw_stream_read_gbs"]
    waves = _column(attrs, "waves", default=1.)
    launches = _column(attrs, "launches", default=1.)
    # Tier B stores the two profile fields separately. A dependent launch
    # pays both issue and RAW drain, as in the live decode measurements.
    fixed = launches * (tier_b["tau_launch_us"] + tier_b["raw_barrier_us"])
    direct = np.array([row.get("dispatch_mode") == "direct" for row in attrs])
    if profile.direct_launch_us is not None:
        fixed = np.where(direct, launches * profile.direct_launch_us, fixed)
    if kind in _GATHER:
        size = _column(attrs, "kv_bytes", "gather_bytes", "read_bytes", "bytes") / 1000
        blocks = waves * _column(attrs, "ctx_per_split", default=0.) / 1000
        merge = _column(attrs, "partial_rw_bytes", default=0.) / (1000 * (profile.cache_gbs or bw))
        issue = np.where(direct, profile.direct_launch_us or profile.issue_us, profile.issue_us)
        stock = size / profile.dram_read_gbs + merge + launches * issue
        # The live decode envelope permits multi-wave tails beyond 4 x 1.5 µs.
        return _PhysicalModel([
            ("bw_gather_read_gbs", size, -1, .55*bw, .60, .15*bw, 1.05*bw),
            ("tau_kv_block_ns", blocks, 1, 100., .45, 5., 1000.),
            ("tau_cta_wave_us", waves, 1, 1.5, .45, .05, 25.),
        ], fixed + merge, pipes=2, baseline=stock)

    read, write = _traffic(attrs)
    memory = (read / bw + write / tier_b["bw_write_gbs"]) / 1000
    wave = ("tau_cta_wave_us", waves, 1, 1.5, .45, .375, 6.)
    if kind == _FUSED:
        return _PhysicalModel([("eta_stream_bw", memory, -1, 1., .15, .55, 1.05), wave], fixed)
    if kind not in (_QUANT, "dense_gemm"):
        raise ValueError(f"unsupported physical regime {kind!r}")
    prefix = "s8" if kind == _QUANT else "bf16"
    peak = max((rate for key, rate in profile.matrix_tops if key.startswith(prefix)),
               default=profile.alu_f32_tops)
    ops = _column(attrs, "ops", "flops", "matrix_ops", "expected_ops", default=0.) / 1e6
    matrix = ("eta_matrix_tops", ops, -1, peak, .15, .55*peak, 1.05*peak)
    if kind == _QUANT:
        unpack = _column(attrs, "elems", "elements", "unpack_elems") / 1000
        dma = _column(attrs, "dma_count", "dma_transfers", "tiles", default=0.) / 1000
        return _PhysicalModel([
            matrix, ("vpu_unpack_ns_per_elem", unpack, 1, .01, .45, .0025, .04),
            ("tau_dma_ns", dma, 1, 100., .45, 25., 400.),
        ], fixed, pipes=2, floor=memory)
    return _PhysicalModel([matrix, wave], fixed, pipes=1, floor=memory)


def predict_regime_us(regime: RegimeCalibration, static_attrs, tier_b_params,
                      base_profile: TargetProfile) -> float:
    """Predict one candidate using the same byte, work and launch units as fitting.

    Gather uses kv_bytes, waves, ctx_per_split, launches and partial_rw_bytes.
    Streams use shape_bytes or read_bytes and optional write_bytes. GEMMs use
    ops, and W8A8 additionally uses elems and dma_count. Decode launch latency
    includes both the issue (tau_launch_us) and drain (raw_barrier_us) fields.
    """
    tier_b = _tier_b_priors(base_profile) | dict(tier_b_params)
    model = _regime_model(regime.kernel_class, [static_attrs], tier_b, base_profile)
    params = tier_b if regime.kernel_class in _STREAM else regime.params_map()
    theta = np.array([params.get(k, v) for k, v in zip(model.names, model.prior)])
    return float(model.predict(theta)[0])


def learning_stream_design(attrs, profile):
    """Return log-time sensitivities, lower and upper log-ratio bounds."""
    model = _stream_model(attrs, profile)
    return model.predict(model.prior, jacobian=True)[1], model.lo, model.hi


def learning_stream_prior_precision():
    return 1. / np.square([.15, .15, .45, .45])


def learning_regime_design(kind, attrs, profile):
    """Return family-local log-time sensitivities and prior durations in us."""
    model = _regime_model(kind, attrs, _tier_b_priors(profile), profile)
    baseline, jac = model.predict(model.prior, jacobian=True)
    return jac, baseline


def _map_search(model, log_y, weights, active, *, continuous=False):
    """Multi-start projected Huber MAP in log coordinates."""
    dim = len(model.names)
    if not active or np.array_equal(np.log(model.predict(model.prior)), log_y):
        return np.zeros(dim)
    lo, hi = model.lo[list(active)], model.hi[list(active)]
    precision = model.precision[list(active)]
    if continuous:
        precision = continuous_shrinkage_lambda(precision, len(log_y))
    basis = np.eye(dim)[list(active)]

    def theta(u):
        return model.prior * np.exp(u @ basis)

    def objective(u):
        r = np.abs(np.log(model.predict(theta(u))) - log_y)
        clipped = np.minimum(r, _HUBER_DELTA)
        return ((clipped * (r - .5 * clipped)) @ weights
                + .5 * np.sum(precision * u**2, axis=-1))

    # Keep a start per rate slice so each side of a roofline can compete.
    grid_ns = (7, 14, 10) if len(active) <= 3 else (5,) * len(active)
    axes = []
    for a, b, n in zip(lo, hi, grid_ns):
        axis = np.linspace(a, b, n)
        if len(active) > 3:
            axis[1 + np.argmin(abs(axis[1:-1]))] = 0.
        axes.append(np.unique(np.r_[axis, 0.]))
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(len(axes[0]), -1, len(active))
    starts = np.arange(len(grid))
    u = grid[starts, objective(grid).argmin(axis=1)]

    def choose(points):
        candidates = np.clip(points, lo, hi)
        return candidates[starts, objective(candidates).argmin(axis=1)]

    # Diagonals include constant log(bandwidth) + log(block time) at a kink.
    directions = np.array(list(product((0, -1, 1), repeat=len(active))))
    for level in range(10):
        steps = directions * (.32 * .5**level)
        for _ in range(3):
            updated = choose(u[:, None, :] + steps)
            if np.array_equal(updated, u):
                break
            u = updated

    scales = np.array([1., .5, .25, .125, .03125, 0.])[None, :, None]
    for _ in range(20 if continuous else 12):
        pred, jac = model.predict(theta(u), jacobian=True)
        jac = jac[..., list(active)]
        residual = np.log(pred) - log_y
        effective = weights * _HUBER_DELTA / np.maximum(np.abs(residual), _HUBER_DELTA)
        jt = (jac * effective[..., None]).swapaxes(-1, -2)
        hessian = jt @ jac + np.diag(precision + 1e-6)
        gradient = (jt @ residual[..., None])[..., 0] + precision * u
        step = np.linalg.solve(hessian, gradient[..., None])[..., 0]
        updated = choose(u[:, None, :] - scales * step[:, None, :])
        change = np.max(np.abs(updated - u))
        u = updated
        if change < (1e-10 if continuous else 1e-8):
            break
    scores = objective(u)
    best = min(range(len(u)), key=lambda i: (round(float(scores[i]), 13), tuple(u[i].tolist()), i))
    return u[best] @ basis


def _fit_physical(model, rows, pinned=(), *, continuous=False):
    log_y = np.log([row.duration_us for row in rows])
    weights = _weights(rows)
    n = len(rows)
    cap = 0 if n < 3 else 1 if n < 8 else min(3, n // 3)

    def information(theta):
        pred, jac = model.predict(theta, jacobian=True)
        r = np.log(pred) - log_y
        effective = weights * _HUBER_DELTA / np.maximum(np.abs(r), _HUBER_DELTA)
        return effective @ (jac**2)

    active = [i for i, name in enumerate(model.names) if name not in pinned]
    if continuous:
        active = [i for i in active if np.any(model.work[:, i])]
    elif len(active) > cap:
        fisher = information(model.prior)
        active = sorted(sorted(active, key=lambda i: -fisher[i])[:cap])
    clamped = set()
    while True:
        u = _map_search(model, log_y, weights, active, continuous=continuous)
        theta = model.prior * np.exp(u)
        if continuous:
            break
        weak = np.flatnonzero(information(theta) < .25 * model.precision)
        clamped.update(weak)
        remaining = [i for i in active if i not in clamped]
        if remaining == active:
            break
        active = remaining
    return (dict(zip(model.names, theta.tolist())),
            tuple(k for i, k in enumerate(model.names) if i not in active),
            tuple(k for i, k in enumerate(model.names) if i in clamped))


def _fit_stream(rows, profile, *, continuous=False):
    if not rows:
        return _tier_b_priors(profile), None
    model = _stream_model([r.static_attrs for r in rows], profile)
    read, write, launches, barriers = model.work.T
    pinned = set()
    ratios = np.divide(write, read, out=np.full_like(read, np.inf), where=read > 0)
    if not continuous and (not np.any(write) or not np.any(read) or ratios.max() <= ratios.min()
                           or ratios.max() < 3*ratios.min()):
        pinned.add("bw_write_gbs")
    if not np.ptp(launches):
        pinned.add("tau_launch_us")
    if not np.ptp(barriers):
        pinned.add("raw_barrier_us")
    params, _, _ = _fit_physical(model, rows, pinned, continuous=continuous)
    pred = model.predict(np.array(list(params.values())))
    return params, float(np.mean(np.abs(pred / [r.duration_us for r in rows] - 1)))


def _logo_metrics(obs, stock, cv, groups):
    def metrics(pred):
        smape = float(np.mean(2 * np.abs(pred - obs) / (pred + obs)))
        regrets = []
        for ids in groups:
            chosen = ids[np.argmin(pred[ids])]
            regrets.append(obs[chosen] / obs[ids].min() - 1.)
        return smape, float(np.mean(regrets)), float(max(regrets))

    baseline, before, worst_before = metrics(stock)
    smape, regret, worst = metrics(cv)
    delta = regret - before
    safe = delta <= .002 and worst <= max(worst_before, .05)
    gain = delta <= -.005 or (baseline > 0 and (smape - baseline) / baseline <= -.02)
    if safe and gain:
        decision = "enabled"
    elif smape < baseline:
        decision = "prediction_only"
    else:
        decision = "diagnostic"
    return dict(decision=decision, logo_mape=float(np.mean(np.abs(cv / obs - 1.))),
                logo_regret=regret, logo_smape=smape, max_group_regret=worst,
                baseline_logo_regret=before, baseline_logo_smape=baseline,
                rejection_reasons=("LOGO_CV_REJECTED",) if decision == "diagnostic" else ())


def learning_logo_decision(observed_us, stock_us, heldout_us, groups):
    """Score a complete partition of independent held-out workloads."""
    arrays = [np.asarray(x, float) for x in (observed_us, stock_us, heldout_us)]
    n = len(arrays[0])
    if (any(x.shape != (n,) or not np.all(np.isfinite(x) & (x > 0)) for x in arrays)
            or any(not len(g) for g in groups) or sorted(i for g in groups for i in g) != list(range(n))):
        raise ValueError("invalid held-out groups or timings")
    if len(groups) < 4:
        return dict(decision="diagnostic", rejection_reasons=("INSUFFICIENT_GROUPS",))
    return _logo_metrics(*arrays, [list(g) for g in groups])


def _uncertainty(model, rows, params, pinned, continuous):
    theta = np.array([params[k] for k in model.names])
    pred, jac = model.predict(theta, jacobian=True)
    jac[:, [k in pinned for k in model.names]] = 0.
    r = np.log(pred) - np.log([row.duration_us for row in rows])
    effective = _weights(rows) * _HUBER_DELTA / np.maximum(np.abs(r), _HUBER_DELTA)
    precision = continuous_shrinkage_lambda(model.precision, len(rows)) if continuous else model.precision
    information = (jac.T * effective) @ jac
    cov = np.linalg.inv(information + np.diag(precision))
    dof = min(len(params), max(0, int(round(np.trace(information @ cov)))))
    widths = np.exp(1.6448536269514722 * np.sqrt(np.diag(cov)))
    ci = tuple(sorted((k, (float(v/w), float(v*w))) for k, v, w in zip(model.names, theta, widths)))
    return dof, ci


def _fit_regime(kind, rows, tier_b, stream_rows, profile, *, continuous=False,
                include_ci90=False, decouple_regimes=False):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row.group_id].append(index)

    def build(subset, rates):
        return _regime_model(kind, [row.static_attrs for row in subset], rates, profile)

    model = build(rows, tier_b)
    params, pinned, clamped = _fit_physical(model, rows, continuous=continuous)
    dof, ci = len(params) - len(pinned), ()
    if continuous or include_ci90:
        effective, ci = _uncertainty(model, rows, params, pinned, continuous)
        if continuous:
            dof = effective
    result = dict(decision="diagnostic", rejection_reasons=("INSUFFICIENT_GROUPS",))
    if len(groups) >= 4:
        cv = np.empty(len(rows))
        stock = np.empty_like(cv)
        for group, indices in groups.items():
            # Remove held evidence before priors, grid construction, Fisher
            # selection, search and polish. Never tune a fold on its answers.
            train = [row for row in rows if row.group_id != group]
            streams = [row for row in stream_rows if row.group_id != group]
            rates = tier_b
            if len(streams) != len(stream_rows):
                rates, error = _fit_stream(streams, profile, continuous=continuous)
                if decouple_regimes and error is not None and error > .03:
                    rates = _tier_b_priors(profile)
            fitted, _, _ = _fit_physical(build(train, rates), train, continuous=continuous)
            held = build([rows[i] for i in indices], rates)
            cv[indices] = held.predict(np.array([fitted[k] for k in held.names]))
            stock[indices] = held.baseline
        obs = np.array([row.duration_us for row in rows])
        result = _logo_metrics(obs, stock, cv, list(groups.values()))
    return RegimeCalibration(kernel_class=kind, params=params, n_groups=len(groups),
                             n_samples=len(rows), n_fitted_dof=dof, ci90=ci,
                             pinned_params=pinned, fisher_clamped=clamped, **result)


class PhysicalCalibrator:
    """Fit one SKU from training evidence only. Keep unseen holdouts outside fit."""

    def fit_learning(self, samples, sku, base_profile, *, cusum_state=None,
                     require_measured_perturbation=True):
        return self.fit(samples, sku, base_profile, cusum_state=cusum_state,
                        require_measured_perturbation=require_measured_perturbation,
                        continuous=True, decouple_regimes=True, include_ci90=True)

    def fit(self, samples, sku: SkuFingerprint, base_profile: TargetProfile, *, cusum_state=None,
            require_measured_perturbation=True, continuous=False, decouple_regimes=False,
            include_ci90=False) -> PhysicalCalibrationOverlay:
        samples = tuple(sorted(samples, key=canonical_row_sort_key)) if continuous else tuple(samples)
        if any(not sku.matches(row.sku) for row in samples):
            raise SkuFingerprintMismatch("counter sample SKU mismatch")
        validation = validate_counter_batch(samples, expected_sku=sku,
                                            require_measured_perturbation=require_measured_perturbation)
        state = cusum_state.to_dict() if isinstance(cusum_state, CusumDriftState) else dict(cusum_state or ())
        reasons = validation.rejection_reasons
        drift = CusumDriftState.from_dict(state)
        if drift.status != "OK":
            reasons += (drift.status,)
        if reasons:
            return PhysicalCalibrationOverlay(sku, (), (), False, reasons, state)

        sku.verify_profile(base_profile)
        by_class = defaultdict(list)
        streams = []
        for row in samples:
            if row.kernel_class in _STREAM:
                streams.append(row)
            else:
                by_class[row.kernel_class].append(row)
        # Fused timings include independent wave costs and cannot set global rates.
        tier_b, stream_mape = _fit_stream(streams, base_profile, continuous=continuous)
        reasons = []
        if stream_mape is not None and stream_mape > .03:
            if decouple_regimes:
                tier_b = _tier_b_priors(base_profile)
            else:
                reasons.append("DENSE_STREAM_MAPE")
        regimes = tuple(_fit_regime(kind, rows, tier_b, streams, base_profile,
                                    continuous=continuous, include_ci90=include_ci90,
                                    decouple_regimes=decouple_regimes)
                        for kind, rows in sorted(by_class.items()))
        if not decouple_regimes and any(r.decision == "diagnostic" for r in regimes):
            reasons.append("LOGO_CV_REJECTED")
        return PhysicalCalibrationOverlay(sku, tier_b, regimes, not reasons, tuple(reasons), state)
