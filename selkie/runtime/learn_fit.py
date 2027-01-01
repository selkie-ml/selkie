"""Pure roof admission and frozen-center, family-local affine Huber inference."""
from collections import defaultdict
from functools import lru_cache
import math
from typing import Mapping

import numpy as np

from ..calibrate import learning_logo_decision, learning_stream_prior_precision
from ..counters import timing_quality, validate_counter_batch
from ..learn_math import (Design, Evidence, Observation, PHYSICAL_LOG_BOUNDS, PHYSICAL_PARAM_NAMES,
                          PHYSICAL_PRIOR_SIGMA, W_SCALE, Y_SCALE, canonical_row_sort_key, check_digest,
                          digest_json, evidence_to_dict, fit_affine)
from ..target import LearnKey, SkuFingerprint, TargetProfile, replace_profile_consistent
from .learn_contracts import (Admission, DispatchMode, FamilyFit, GaussianBlock, PhysicalFit, Posterior, RoofPacket,
                              SafetyProof, StaticDesignRow)


INFLUENCE_BUDGET = .12
RANK_RTOL = 1e-10
GAMMA_MIN_INFO = 1.
_DELTA = .12
_FIELDS = ("dram_read_gbs", "dram_write_gbs", "issue_us", "serial_drain_us")


def physical_priors(profile):
    return tuple(getattr(profile, name) for name in _FIELDS)


def _factor(matrix, n):
    matrix = np.asarray(matrix, float)
    if matrix.ndim == 1:
        matrix = np.diag(matrix)
    if (matrix.shape != (n, n) or not np.isfinite(matrix).all()
            or not np.allclose(matrix, matrix.T, atol=1e-12, rtol=0)):
        raise ValueError("invalid covariance or precision")
    return np.linalg.cholesky(matrix)


def nuisance_adjusted_fisher(H, N, R, prior_precision):
    """Whiten raw latency derivatives by noise covariance and prior precision."""
    H, N = np.asarray(H, float), np.asarray(N, float)
    n, d = H.shape
    if not N.size:
        N = np.empty((n, 0))
    elif N.ndim == 1:
        N = N[:, None]
    if N.shape[0] != n or not np.isfinite(H).all() or not np.isfinite(N).all():
        raise ValueError("invalid Fisher design")
    noise = _factor(R, n)
    X = np.linalg.solve(noise, np.linalg.solve(_factor(prior_precision, d), H.T).T)
    nuisance = np.linalg.solve(noise, N)
    U, s, _ = np.linalg.svd(nuisance, full_matrices=False)
    if s.size:
        basis = U[:, s > RANK_RTOL*s[0]]
        X = X-basis@(basis.T@X)
    info = X.T@X
    return info, float(np.linalg.eigvalsh(info)[0])


def _roof_matrix(rows, priors):
    """Linear design for reciprocal bandwidths, launch and RAW relative to stock."""
    values = []
    for sample in rows:
        attrs = sample.static_attrs
        if (sample.kernel_class not in ("stream", "dense_stream") or sample.parity_ok is not True
                or any(x is None for x in (sample.anchor_drift_pct, sample.iqr_over_median,
                                            sample.p95_over_median))
                or attrs.get("pure", True) is not True or attrs.get("synthetic", True) is not True
                or attrs.get("flush_ok", True) is not True
                or any(attrs.get(k, 0) for k in ("ops", "flops", "matrix_ops", "gather_bytes", "kv_bytes"))):
            raise ValueError("not pure roof evidence")
        if sample.raw_us:
            stats = timing_quality(sample.raw_us)
            if stats["iqr_over_median"] > .03 or stats["p95_over_median"] > 1.06:
                raise ValueError("unstable raw measurements")
            med = float(np.median(sample.raw_us))
            if not math.isclose(sample.duration_us, med, rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError("duration_us inconsistent with raw_us median")
        work = tuple(attrs[k] for k in ("read_bytes", "write_bytes", "launches", "barriers"))
        if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in work):
            raise ValueError("invalid static counts")
        read, write, launches, barriers = work
        flush = attrs.get("flush_bytes", 0)
        if read+write and (read+write < 2*sample.sku.l2_bytes or type(flush) not in (int, float)
                           or not math.isfinite(flush) or flush < 2*sample.sku.l2_bytes):
            raise ValueError("insufficient independent flush evidence")
        values.append((read/(1000*priors[0]), write/(1000*priors[1]),
                       launches*priors[2], barriers*priors[3]))
    return np.asarray(values)


def _safe(proof):
    return (type(proof) is SafetyProof and type(proof.max_ulp) is int and proof.max_ulp == 0
            and type(proof.leaked_bytes) is int and proof.leaked_bytes == 0
            and all(v is True for v in (proof.finite, proof.parity_ok, proof.wipe_ok, proof.resources_ok,
                                        proof.isolation_ok, proof.coverage_ok, proof.real_bindings)))


def roof_environment(packet):
    """Classify transient conditions before either estimator emits durable evidence."""
    return sample_environment(packet.training + packet.validation,
                              packet.throttled or bool((packet.regime_payload or {}).get("contention")))


def sample_environment(samples, contention=False):
    def active(value):
        if isinstance(value, str):
            try:
                return int(value, 0) != 0
            except ValueError:
                return True
        return bool(value)

    drift = False
    for sample in samples:
        drift |= abs(sample.anchor_drift_pct or 0.) > 2
        attrs = sample.static_attrs
        for source in (attrs, attrs.get("nvml"), attrs.get("rocm"), attrs.get("rocm_smi"),
                       attrs.get("amdsmi"), attrs.get("amd_smi")):
            if source is None:
                continue
            if not isinstance(source, Mapping) or any(active(source.get(key)) for key in (
                    "contention", "throttled", "throttle_reasons", "throttle_status", "throttle_flags",
                    "rocm_throttled", "rocm_throttle_status", "rocm_throttle_flags", "rocm_throttle_reasons",
                    "thermal_throttle", "indep_throttle_status", "throttle_status_bits")):
                contention = True
    return drift, contention


def _roof_id(design, j):
    return digest_json(("physical", design.design_digest, PHYSICAL_PARAM_NAMES[j]))


def admit_roof_packet(packet: RoofPacket, *, design: Design,
                      allowlisted_probe_digests: frozenset[str] | None = None,
                      expected_sku: SkuFingerprint | None = None,
                      expected_context_digest: str,
                      require_measured_perturbation: bool = True) -> Admission:
    """Validate a complete packet before emitting its four direct log contrasts."""
    info = bound = None

    def reject(*reasons):
        return Admission(False, "diagnostic", reasons, info, bound)

    if type(packet) is not RoofPacket or type(packet.safety) is not SafetyProof:
        return reject("SAFETY_FAILED")
    if (not isinstance(expected_context_digest, str) or packet.safety.context_digest != expected_context_digest
            or packet.key_digest != expected_context_digest):
        return reject("IDENTITY_MISMATCH")
    if not _safe(packet.safety):
        return reject("SAFETY_FAILED")
    if any(roof_environment(packet)):
        return reject("UNSTABLE_ENVIRONMENT")
    if packet.schema != "selkie.learn.roof.v1":
        return reject("UNSUPPORTED_ROOF_SCHEMA")
    if (not design.key_digest or packet.key_digest != design.key_digest
            or packet.design_digest != design.design_digest or not design.physical_priors):
        return reject("IDENTITY_MISMATCH")
    if allowlisted_probe_digests is not None and packet.implementation_digest not in allowlisted_probe_digests:
        return reject("UNKNOWN_PROBE")
    if (len(packet.training) < 5 or not packet.validation or
            {r.group_id for r in packet.training} & {r.group_id for r in packet.validation}):
        return reject("INCOMPLETE_ROOF")
    if any(r.static_attrs.get("diagnostic_only") or
           r.static_attrs.get("provenance") == "diagnostic_only_synthetic_sync"
           for r in packet.training + packet.validation):
        return reject("DIAGNOSTIC_ONLY")
    validation = validate_counter_batch(packet.training + packet.validation, expected_sku=expected_sku,
                                        require_measured_perturbation=require_measured_perturbation)
    if not validation.accepted:
        return reject(*validation.rejection_reasons)
    try:
        check_digest(packet.implementation_digest)
        check_digest(packet.safety.context_digest)
        rows = sorted(packet.training, key=canonical_row_sort_key)
        H = _roof_matrix(rows, design.physical_priors)
        held = _roof_matrix(packet.validation, design.physical_priors)
        traffic = H[H[:, :2].sum(axis=1) > 0]
        ratios = np.divide(traffic[:, 1], traffic[:, 0], out=np.full(len(traffic), np.inf),
                           where=traffic[:, 0] > 0)
        if (len(ratios) < 2 or not ratios.min() < ratios.max() or ratios.max() < 3*ratios.min()
                or not np.ptp(H[:, 2]) or not np.ptp(H[:, 3])):
            return reject("INSUFFICIENT_CONTRAST")
        noise = np.hypot(.2, .015*H.sum(axis=1))
        nuisance = np.ones((len(rows), 1))
        precision = learning_stream_prior_precision()
        _, info = nuisance_adjusted_fisher(H*[-1, -1, 1, 1], nuisance, noise**2, precision)
        if not math.isfinite(info) or info < GAMMA_MIN_INFO:
            return reject("INSUFFICIENT_INFORMATION")
        y = np.array([r.duration_us for r in rows])
        coefficients, _, rank, _ = np.linalg.lstsq(np.column_stack((H, nuisance))/noise[:, None],
                                                    y/noise, rcond=RANK_RTOL)
        if rank != 5 or not np.isfinite(coefficients).all() or min(coefficients[:4]) <= 0:
            return reject("UNIDENTIFIABLE_ROOF")
        log_ratio = np.log(coefficients[:4])*[-1, -1, 1, 1]
        lo, hi = np.asarray(PHYSICAL_LOG_BOUNDS).T
        if np.any(log_ratio < lo-1e-12) or np.any(log_ratio > hi+1e-12):
            return reject("INCONSISTENT_ROOF")
        # Two complete releases can move in opposite directions.
        bound = _influence_bound(precision)
        if not math.isfinite(bound) or bound > INFLUENCE_BUDGET:
            return reject("INFLUENCE_EXCEEDED")
        fit = fit_affine(np.eye(4), log_ratio, precision/2, precision, lo, hi)
        predicted = held @ np.exp(fit.u*[-1, -1, 1, 1]) + coefficients[-1]
        mape = np.mean(abs(predicted/[r.duration_us for r in packet.validation]-1))
        if not fit.certified or not math.isfinite(mape) or mape > .03:
            return reject("ROOF_VALIDATION_FAILED")
        observations = tuple(Observation("physical", _roof_id(design, j), _roof_id(design, j),
                                         tuple(np.eye(4)[j].tolist()), float(value))
                             for j, value in enumerate(log_ratio))
        return Admission(True, "physical", (), info, bound, observations)
    except (KeyError, ValueError, TypeError, OverflowError, np.linalg.LinAlgError):
        return reject("INVALID_ROOF")


def _matrix(array):
    return tuple(map(tuple, array.tolist()))


def _influence_bound(precision):
    mass = precision/2
    return float(max(2*_DELTA*mass/precision))


def _block(names, fit):
    return GaussianBlock(names, tuple(fit.u.tolist()), _matrix(fit.covariance))


def _physical(buckets, design, accepted):
    precision = learning_stream_prior_precision()
    lo, hi = np.asarray(PHYSICAL_LOG_BOUNDS).T
    totals = [0]*4
    direct = []
    for b in buckets:
        j = b.design_q.index(Y_SCALE)
        if accepted is None and (b.group_id != _roof_id(design, j) or b.schedule_id != b.group_id):
            accepted = False
        for cell in b.cells:
            totals[j] += cell.moments.W
            direct.append((j, cell.moments))
    use = bool(all(totals) and accepted is not False and _influence_bound(precision) <= INFLUENCE_BUDGET)
    if not use:
        direct.clear()
    A = np.eye(4)[[j for j, _ in direct]]
    weights = [precision[j]/2 * (m.W/totals[j]) for j, m in direct]
    fit = fit_affine(A, [m.response for _, m in direct], weights, precision, lo, hi)
    return fit, use and fit.certified


def _family_fit(family, buckets, design, physical, groups):
    spec = design.spec(family)
    d = len(spec.names)
    lo, hi = np.asarray(spec.bounds or ((-4., 4.),)*d).T
    # Canonical bucket index is also the unit of held-out scoring. A split
    # response contributes several cells to a fit, one timing to LOGO.
    rows, scores = [], []
    by_group = defaultdict(list)
    complete = True
    for i, b in enumerate(buckets):
        v = np.asarray(b.design_q, float)/Y_SCALE
        a, local = (v[:4], v[4:]) if len(v) == d+4 else (np.zeros(4), v)
        by_group[b.group_id].append(i)
        W = M = 0
        for cell in b.cells:
            m = cell.moments
            rows.append((i, a, local, m.response, m.W/W_SCALE))
            M += m.M
            W += m.W
        scores.append((b.base_q/Y_SCALE, M/(Y_SCALE*W), a, local))
    for g, ids in by_group.items():
        roster = design.group(family, g)
        if roster and set(dict(roster)) != {buckets[i].schedule_id for i in ids}:
            complete = False
        if not roster and len(ids) > 1 and groups is None:
            complete = False
    if groups is None:
        groups = tuple(tuple(ids) for ids in by_group.values())
    elif sorted(tuple(sorted(g)) for g in groups) != sorted(tuple(ids) for ids in by_group.values()):
        raise ValueError("LOGO groups must hold out complete workloads")
    idx, A, B, y, w = map(np.asarray, zip(*rows))
    response = y-A@physical.u

    def solve(mask):
        return fit_affine(B[mask], response[mask], w[mask], spec.precision, lo, hi)

    fit = solve(slice(None))
    effective = w*_DELTA/np.maximum(_DELTA, abs(B@fit.u-response))
    J = -fit.covariance @ (B.T*effective) @ A if fit.certified else np.zeros((d, 4))
    cov = fit.covariance + J@physical.covariance@J.T
    cov = .5*(cov+cov.T)
    metrics = dict(decision="diagnostic")
    reasons = fit.reasons
    if fit.certified and complete and len(groups) >= 4:
        observed, stock, cv = np.empty((3, len(buckets)))
        for group in groups:
            fold = solve(~np.isin(idx, group))
            if not fold.certified:
                reasons = fold.reasons
                break
            for i in group:
                base, target, a, b = scores[i]
                observed[i] = math.exp(base+target)
                stock[i] = math.exp(base)
                cv[i] = math.exp(base+a@physical.u+b@fold.u)
        else:
            metrics = learning_logo_decision(observed, stock, cv, groups)
    return FamilyFit(family, _block(spec.names, fit), metrics["decision"], len(groups),
                     metrics.get("logo_smape"), metrics.get("logo_regret"), metrics.get("max_group_regret"),
                     _matrix(cov), _matrix(J)), reasons


def fit_posterior(evidence: Evidence, *, profile: TargetProfile, key: LearnKey, design: Design,
                  physical_accepted: bool | None = None,
                  family_groups: Mapping[str, tuple[tuple[int, ...], ...]] | None = None) -> Posterior:
    """Fit a trusted summary. Explicit physical_accepted attests external validation."""
    if physical_accepted is not None and type(physical_accepted) is not bool:
        raise ValueError("invalid physical attestation")
    if design.physical_priors and physical_priors(profile) != design.physical_priors:
        raise ValueError("inconsistent physical center")
    if not evidence.design_digest and not evidence.buckets and not evidence.total_weight:
        evidence = Evidence(evidence.key_digest, design.design_digest, (), ())
    digest = evidence_to_dict(evidence, key, design=design)["payload_sha256"]
    partitions = defaultdict(list)
    for b in evidence.buckets:
        partitions[b.family].append(b)
    physical, accepted = _physical(partitions.pop("physical", []), design, physical_accepted)
    reasons = set(physical.reasons)
    families = []
    for name, buckets in sorted(partitions.items()):
        family, failures = _family_fit(name, buckets, design, physical, (family_groups or {}).get(name))
        families.append(family)
        reasons.update(failures)
    return Posterior(key, digest, _block(PHYSICAL_PARAM_NAMES, physical), tuple(families),
                     accepted, tuple(sorted(reasons)))


@lru_cache(64)
def stock_digest(profile):
    return digest_json(profile.to_dict())


def apply_physical(profile: TargetProfile, posterior: Posterior | PhysicalFit, *,
                   mode: DispatchMode | None = None, stock_profile: TargetProfile | None = None) -> TargetProfile:
    if not isinstance(posterior, (Posterior, PhysicalFit)):
        raise TypeError("expected physical calibration or posterior")
    if isinstance(posterior, PhysicalFit):
        changes = {}
        if posterior.bw_accepted:
            changes.update(dram_read_gbs=posterior.dram_read_gbs, dram_write_gbs=posterior.dram_write_gbs,
                           rw_turnaround_us_per_gb=posterior.rw_turnaround_us_per_gb)
            if posterior.rw_turnaround_us_per_gb is not None:
                changes["dram_rw_gbs"] = 2.0 / (
                    1.0 / posterior.dram_read_gbs + 1.0 / posterior.dram_write_gbs
                    + posterior.rw_turnaround_us_per_gb / 1e6
                )
        if (posterior.graphed_issue_accepted and
                posterior.graphed_issue_us + profile.knowledge.sync.serial_drain_us > 0):
            changes["issue_us"] = posterior.graphed_issue_us
        if posterior.direct_launch_accepted:
            changes["direct_launch_us"] = posterior.direct_launch_us
        if (posterior.drain_accepted and mode in (None, posterior.drain_mode) and
                profile.knowledge.sync.serial_drain_us > 0):
            stock_drain = profile.knowledge.sync.serial_drain_us
            effective_drain = posterior.serial_drain_us
            if posterior.drain_kind == "total_step":
                issue_ref = (changes.get("direct_launch_us", profile.knowledge.sync.eager_dispatch_us)
                             if posterior.drain_mode == "direct"
                             else changes.get("issue_us", profile.issue_us))
                effective_drain = effective_drain - issue_ref if effective_drain > issue_ref else None
            if effective_drain is not None:
                changes["serial_drain_us"] = posterior.serial_drain_us
                if posterior.drain_mode == "graphed":
                    changes["graphed_serial_drain_us"] = effective_drain
                    changes["direct_serial_drain_us"] = (profile.direct_serial_drain_us
                                                         if profile.direct_serial_drain_us is not None
                                                         else stock_drain)
                elif posterior.drain_mode == "direct":
                    changes["direct_serial_drain_us"] = effective_drain
                    changes["graphed_serial_drain_us"] = (profile.graphed_serial_drain_us
                                                          if profile.graphed_serial_drain_us is not None
                                                          else stock_drain)
        if not changes:
            return profile
        updated = replace_profile_consistent(profile, **changes, drain_kind=posterior.drain_kind,
                                             drain_mode=posterior.drain_mode, update_eager_dispatch=False)
        if updated == profile:
            return profile
        stock = stock_profile or profile
        if profile.key != stock.key or stock_digest(stock) != posterior.stock_profile_digest:
            raise ValueError("physical stock profile mismatch")
        return updated
    if not posterior.physical_accepted:
        return profile
    changes = {field: getattr(profile, field)*math.exp(u)
               for field, u in zip(_FIELDS, posterior.physical.mean, strict=True)}
    return replace_profile_consistent(profile, **changes)


def predict_local_us(stock_us: float, row: StaticDesignRow, posterior: Posterior, *,
                     scheduling: bool = True, physical_applied: bool = False) -> float:
    if not math.isfinite(stock_us) or stock_us <= 0:
        raise ValueError("invalid stock timing")
    shift = 0.
    if posterior.physical_accepted and not physical_applied:
        shift = math.fsum(a*b for a, b in zip(row.physical, posterior.physical.mean, strict=True))
    for f in posterior.families:
        if f.family == row.family and (f.decision == "enabled" or
                                       not scheduling and f.decision == "prediction_only"):
            shift += math.fsum(a*b for a, b in zip(row.local, f.posterior.mean, strict=True))
    return stock_us*math.exp(shift)
