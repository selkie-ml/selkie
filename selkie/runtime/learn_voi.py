"""Cost-aware experiment selection with shared compilation and Gaussian fantasies."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, product
import math
from typing import Literal, Mapping, Sequence

import numpy as np

from ..learn_math import check_digest
from .learn_contracts import (AcquisitionRequest, Bundle, CompileGroup, Experiment,
                              KinkRecordLike, Posterior)


@dataclass(frozen=True, slots=True)
class KinkPriority:
    batch: int
    excess_us: float
    predicted_us: float

    @property
    def weight(self) -> float:
        return min(1., max(0., self.excess_us / (self.predicted_us + self.excess_us)))


def extract_kink_priorities(kink_record: KinkRecordLike | None, *, expected_sku_id=None,
                            expected_workload_digest=None, predicted_us_by_batch=None
                            ) -> tuple[dict[int, float], tuple[str, ...]]:
    if kink_record is None:
        return {}, ()
    try:
        if expected_sku_id is not None and kink_record.sku_id != expected_sku_id:
            return {}, ("sku_mismatch",)
        if expected_workload_digest is not None and kink_record.workload_digest != expected_workload_digest:
            return {}, ("workload_mismatch",)
        check_digest(kink_record.workload_digest)
        report = kink_record.kink_report
        if not kink_record.sku_id or report is None:
            raise ValueError
        if getattr(kink_record, "stale", False):
            return {}, ("stale_kink_record",)
        flagged = getattr(report, "flagged_batches", None)
        weights, seen = {}, set()
        for batch, excess in kink_record.excess_us_by_batch:
            if type(batch) is not int or batch <= 0 or batch in seen or not math.isfinite(excess):
                raise ValueError
            seen.add(batch)
            if excess <= 0 or not getattr(report, "flagged", True) or (flagged is not None and batch not in flagged):
                continue
            pred = (predicted_us_by_batch or {}).get(batch, 0.)
            if not math.isfinite(pred) or pred < 0:
                raise ValueError
            weights[batch] = KinkPriority(batch, excess, pred).weight
        return weights, ()
    except (AttributeError, ValueError, TypeError, OverflowError):
        return {}, ("malformed_kink_record",)


def _exec_cost(a: Experiment) -> float:
    return a.invocation_cost_s + a.verification_cost_s


def marginal_bundle_cost(selected_exps: Sequence[Experiment], groups_by_id: Mapping[str, CompileGroup],
                         opened_executables) -> tuple[tuple[str, ...], float]:
    ids = tuple(sorted({i for a in selected_exps for i in a.executable_ids} - set(opened_executables)))
    groups = (groups_by_id[i] for i in ids)
    return ids, math.fsum([_exec_cost(a) for a in selected_exps] +
                          [g.load_cost_s if g.cached else g.compile_cost_s for g in groups])


def _features(exps) -> np.ndarray:
    return np.asarray([a.features for a in exps], float) / np.sqrt([[a.noise_variance] for a in exps])


def phase1_info_gain(selected_exps: Sequence[Experiment], precision_matrix) -> float:
    if not selected_exps:
        return 0.
    v = _features(selected_exps)
    sign, prior = np.linalg.slogdet(precision_matrix)
    new_sign, updated = np.linalg.slogdet(precision_matrix + v.T @ v)
    if min(sign, new_sign) <= 0:
        raise ValueError("expected positive definite precision")
    return float(updated - prior)


def _feature_blocks(exps, posterior):
    """Project local marginal posteriors, with unit priors for unseen coordinates."""
    blocks = defaultdict(list)
    fits = {f.family: f.marginal_covariance for f in posterior.families} if posterior else {}
    for i, a in enumerate(exps):
        blocks[a.family, len(a.features)].append(i)
    for (family, d), idx in blocks.items():
        cov = fits.get(family)
        if family == "physical" and posterior is not None:
            cov = posterior.physical.covariance
        yield idx, np.asarray(cov, float) if cov is not None and len(cov) == d else np.eye(d)


def _covariance(exps, posterior):
    kernel = np.zeros((len(exps), len(exps)))
    for idx, cov in _feature_blocks(exps, posterior):
        v = np.array([exps[i].features for i in idx], float)
        kernel[np.ix_(idx, idx)] = v @ cov @ v.T
    return kernel


class _KnowledgeGradient:
    """Share simulated observation residuals across every subset in a round."""

    def __init__(self, exps, posterior, weights, fantasies, rng, delta_floor):
        self.index = {a.experiment_id: i for i, a in enumerate(exps)}
        self.mean = np.array([a.predicted_us for a in exps], float)
        self.kernel = _covariance(exps, posterior)
        self.obs = self.kernel + np.diag([a.noise_variance for a in exps])
        if isinstance(fantasies, int):
            if fantasies <= 0:
                raise ValueError("expected positive fantasy count")
            z = rng.standard_normal(((fantasies + 1)//2, len(exps)))
            z = np.concatenate((z, -z))[:fantasies]
        else:
            z = np.asarray(fantasies, float)
        self.draws = z @ np.linalg.cholesky(self.obs).T
        contexts = defaultdict(list)
        for i, a in enumerate(exps):
            contexts[a.context_digest, a.batch].append(i)
        self.contexts = []
        for (_, batch), idx in contexts.items():
            stock = self.mean[idx].min()
            h = delta_floor / (max(stock, 1e-9) + delta_floor)
            # The frozen request has no traffic frequencies. Use uniform context mass.
            self.contexts.append((idx, stock, (1 + h + weights.get(batch, 0.)) / len(contexts)))

    def gain(self, selected):
        if not selected:
            return 0.
        idx = [self.index[a.experiment_id] for a in selected]
        update = np.linalg.solve(self.obs[np.ix_(idx, idx)], self.kernel[idx])
        future = self.mean + self.draws[:, idx] @ update
        # The current stock decision remains available after observing the bundle.
        return math.fsum(w * np.maximum(0., stock - future[:, ids].min(axis=1)).mean()
                         for ids, stock, w in self.contexts)


def phase2_kg_gain(selected_exps, all_exps, posterior: Posterior, *, kink_weights,
                   fantasies=128, rng=None, delta_floor_us=1.) -> float:
    return _KnowledgeGradient(all_exps, posterior, kink_weights, fantasies,
                              rng if rng is not None else np.random.default_rng(4904),
                              delta_floor_us).gain(selected_exps)


def _info_prefixes(group, posterior):
    """Update one d-by-d covariance and the remaining marginal variances per pivot."""
    variances = np.zeros(len(group))
    costs = np.maximum(1e-15, [_exec_cost(a) for a in group])
    blocks = {}
    for ids, cov in _feature_blocks(group, posterior):
        v = _features([group[i] for i in ids])
        variances[ids] = np.einsum("ij,ij->i", v @ cov, v)
        for j, i in enumerate(ids):
            blocks[i] = ids, cov, v, j
    chosen, total = [], 0.
    available = np.ones(len(group), bool)
    for _ in group:
        inc = np.log1p(np.maximum(0., variances))
        i = int(np.argmax(np.where(available, inc / costs, -np.inf)))
        available[i] = False
        chosen.append(group[i])
        total += float(inc[i])
        yield tuple(chosen), total
        ids, cov, v, j = blocks[i]
        direction = cov @ v[j]
        denom = 1 + variances[i]
        cov -= np.outer(direction, direction) / denom
        variances[ids] -= (v @ direction)**2 / denom


def _kg_prefixes(group, gain):
    remaining = list(group)
    chosen = []
    prior = 0.
    while remaining:
        gains = [gain(chosen + [a]) for a in remaining]
        j = max(range(len(remaining)), key=lambda i: (gains[i] - prior) / max(_exec_cost(remaining[i]), 1e-15))
        chosen.append(remaining.pop(j))
        prior = gains[j]
        yield tuple(chosen), prior


def select_bundle(experiments: Sequence[Experiment], groups: Sequence[CompileGroup],
                  posterior: Posterior | None, *, remaining_s: float, completed,
                  kink_record=None, seed=4904, round_index=0, policy="guided", backend_qualified=True,
                  phase="auto", expected_sku_id=None, expected_workload_digest=None,
                  delta_floor_us=1., exact_subset_limit=12, n_fantasies=128) -> Bundle | None:
    if phase not in ("auto", "phase1", "phase2") or policy not in ("guided", "random_fallback", "unqualified"):
        raise ValueError("invalid acquisition policy")
    if not remaining_s >= 0 or policy == "unqualified":
        return None
    by_id = {g.digest: g for g in groups if all(math.isfinite(x) and x >= 0
                                               for x in (g.load_cost_s, g.compile_cost_s))}
    done = [a for a in experiments if a.experiment_id in completed]
    opened = {i for a in done for i in a.executable_ids}

    def cost(items):
        return marginal_bundle_cost(items, by_id, opened)

    legal = sorted((a for a in experiments if a.legal and all(i in by_id for i in a.executable_ids)
                    and a.features and all(map(math.isfinite, a.features))
                    and math.isfinite(a.noise_variance) and a.noise_variance > 0
                    and all(math.isfinite(x) and x >= 0 for x in
                            (a.invocation_cost_s, a.verification_cost_s, a.predicted_us))),
                   key=lambda a: a.experiment_id)
    available = [a for a in legal if a.experiment_id not in completed and cost([a])[1] <= remaining_s]
    if not available:
        return None
    rng = np.random.Generator(np.random.PCG64(seed + round_index))

    def bundle(items, value):
        ids, total = cost(items)
        density = value / total if total else (math.inf if value > 0 else 0.)
        return Bundle(tuple(sorted(a.experiment_id for a in items)), ids, total, value, density)

    if not backend_qualified or policy == "random_fallback":
        return bundle([available[rng.integers(len(available))]], 0.)

    phase2 = phase == "phase2" or (phase == "auto" and posterior is not None and posterior.physical_accepted)
    index = {a.experiment_id: i for i, a in enumerate(available)}
    if phase2:
        predicted = {}
        for a in legal:
            predicted[a.batch] = min(a.predicted_us, predicted.get(a.batch, math.inf))
        weights, _ = extract_kink_priorities(kink_record, expected_sku_id=expected_sku_id,
                                             expected_workload_digest=expected_workload_digest,
                                             predicted_us_by_batch=predicted)
        gain = _KnowledgeGradient(legal, posterior, weights, n_fantasies, rng, delta_floor_us).gain
    else:
        noise = np.sqrt([a.noise_variance for a in available])
        gram = _covariance(available, posterior) / noise[:, None] / noise[None, :]

        def gain(items):
            ids = [index[a.experiment_id] for a in items]
            # Matrix determinant lemma, avoiding a feature-space factorization per subset.
            return float(np.linalg.slogdet(np.eye(len(ids)) + gram[np.ix_(ids, ids)])[1])

    if phase in ("auto", "phase2"):
        measured = {a.family for a in done}
        anchors = []
        for a in sorted(available, key=lambda e: (_exec_cost(e), cost([e])[1], e.experiment_id)):
            if a.family not in measured and cost(anchors + [a])[1] <= remaining_s:
                anchors.append(a)
                measured.add(a.family)
        if anchors:
            return bundle(anchors, gain(anchors))

    best = None
    seen = set()

    def consider(items, value=None):
        nonlocal best
        key = tuple(sorted(a.experiment_id for a in items))
        if key in seen:
            return
        seen.add(key)
        if cost(items)[1] > remaining_s:
            return
        b = bundle(items, gain(items) if value is None else value)
        if best is None or (-b.density, -b.expected_gain, b.predicted_cost_s, b.experiments) < (
                -best.density, -best.expected_gain, best.predicted_cost_s, best.experiments):
            best = b

    grouped = defaultdict(list)
    for a in available:
        grouped[cost([a])[0]].append(a)
        consider((a,))
    prefixes = []
    for group in grouped.values():
        feasible = []
        ordered = _kg_prefixes(group, gain) if phase2 else _info_prefixes(group, posterior)
        for prefix, value in ordered:
            if cost(prefix)[1] > remaining_s:
                break
            feasible.append(prefix)
            consider(prefix, value)
        prefixes.append(feasible)
        if len(group) <= min(exact_subset_limit, 12):
            for size in range(2, len(group) + 1):
                for subset in combinations(group, size):
                    consider(subset)
    for first, second in combinations(prefixes, 2):
        for a, b in product(first, second):
            consider(a + b)
    return best


@dataclass(frozen=True, slots=True)
class AcquisitionDecision:
    bundle: Bundle | None
    policy_used: Literal["guided", "random_fallback", "unqualified"]


def select_with_policy(request: AcquisitionRequest, *, backend_qualified: bool,
                       policy="guided", **options) -> AcquisitionDecision:
    used = "random_fallback" if not backend_qualified and policy != "unqualified" else policy
    bundle = select_bundle(request.experiments, request.groups, request.posterior,
                           remaining_s=request.remaining_s, completed=request.completed,
                           kink_record=request.kink_record, seed=request.seed,
                           policy=used, backend_qualified=backend_qualified, **options)
    return AcquisitionDecision(bundle, used)
