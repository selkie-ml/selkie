"""CPU-side route accounting and independent-reference quality receipts."""
from dataclasses import asdict, dataclass, is_dataclass, replace
import json
import math

import numpy as np

ZERO_MBPB_CLAIM_MAX_KL = 0.005


@dataclass(frozen=True, slots=True)
class MoeRouteTraceReport:
    layers: int
    steps: int
    total_routes_per_layer_step: int
    unique_mean: float
    unique_p50: float
    unique_p95: float
    unique_max: int
    per_layer_unique_mean: tuple[float, ...]
    tiles_bm16: int
    tiles_bm8: int
    compulsory_moe_bytes_per_step: float

    def to_dict(self) -> dict:
        return asdict(self)


def summarize_moe_route_trace(route_ids, *, experts, layers, d_model, f_dim, q4=True,
                              batch=None, top=None) -> MoeRouteTraceReport:
    """Count each expert once per layer and position, including repeated routes."""
    ids = np.asarray(route_ids)
    if (ids.ndim != 3 or not ids.size or ids.shape[0] != layers or ids.dtype.kind not in "iu"
            or min(experts, d_model, f_dim) < 1):
        raise ValueError("expected integer route ids shaped (layers, steps, batch * top)")
    _, steps, width = ids.shape
    if (batch is not None and (batch < 1 or width % batch)
            or top is not None and (not 1 <= top <= experts or width % top)
            or batch is not None and top is not None and width != batch * top):
        raise ValueError("invalid route width")
    if ids.min() < 0 or ids.max() >= experts:
        raise ValueError("expert id outside routing range")
    offsets = np.arange(layers * steps, dtype=np.int64)[:, None] * experts
    indices = ids.reshape(-1, width).astype(np.int64) + offsets
    counts = np.bincount(indices.ravel(), minlength=layers * steps * experts).reshape(layers, steps, experts)
    unique = np.count_nonzero(counts, axis=2)
    expert_bytes = 3 * d_model * f_dim * (9 / 16 if q4 else 2)
    return MoeRouteTraceReport(
        layers, steps, width, float(unique.mean()), float(np.percentile(unique, 50)),
        float(np.percentile(unique, 95)), int(unique.max()), tuple(map(float, unique.mean(axis=1))),
        int(((counts + 15) // 16).sum()), int(((counts + 7) // 8).sum()),
        int(unique.sum()) * expert_bytes / steps)


@dataclass(frozen=True, slots=True)
class IndependentReferenceParityReport:
    reference_present: bool
    reference_digest: str | None
    passed: bool
    per_token_kl_mbpb: tuple[float, ...]
    raw_max_kl_mbpb: float
    raw_mean_kl_mbpb: float
    max_abs_logit_diff: float
    exact_greedy_match: bool
    first_mismatch_pos: int | None
    exact_zero_kl: bool
    can_claim_zero_zero_mbpb: bool
    display_kl_mbpb: str

    def to_dict(self) -> dict:
        return asdict(self)


def _validate_threshold(max_kl_mbpb: float) -> float:
    if (isinstance(max_kl_mbpb, bool) or not isinstance(max_kl_mbpb, (int, float))
            or not math.isfinite(max_kl_mbpb) or max_kl_mbpb <= 0):
        raise ValueError("max_kl_mbpb must be finite and positive")
    return float(max_kl_mbpb)


def verify_independent_reference_parity(candidate_logits, reference_logits, candidate_ids, reference_ids,
                                        *, max_kl_mbpb=ZERO_MBPB_CLAIM_MAX_KL,
                                        require_exact_greedy=True, reference_digest=None
                                        ) -> IndependentReferenceParityReport:
    from selkie.numcheck.oracle import kl_metrics

    threshold = _validate_threshold(max_kl_mbpb)
    if reference_logits is None or reference_ids is None:
        raise ValueError("independent reference logits and IDs required")
    a, b = np.asarray(candidate_logits), np.asarray(reference_logits)
    ids, expected = np.asarray(candidate_ids), np.asarray(reference_ids)
    if (a.shape != b.shape or not a.ndim or not a.size or ids.shape != expected.shape
            or ids.size != a.size // a.shape[-1] or ids.dtype.kind not in "iu"
            or expected.dtype.kind not in "iu"):
        raise ValueError("inconsistent logits or greedy ID trace")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("non-finite logits")
    shape = (-1, a.shape[-1])
    rows = [kl_metrics(x, y) for x, y in zip(a.reshape(shape), b.reshape(shape), strict=True)]
    values = tuple(row["kl_mbpb"] for row in rows)
    if not all(map(math.isfinite, values)):
        raise ValueError("non-finite KL divergence")
    peak = max(values)
    mismatches = np.flatnonzero(ids != expected)
    first = int(mismatches[0]) if mismatches.size else None
    exact_greedy = first is None
    passed = peak < threshold and (exact_greedy or not require_exact_greedy)
    # Public "0.00 mBPB" claim is immutable regardless of caller pass thresholds.
    can_claim = exact_greedy and peak < ZERO_MBPB_CLAIM_MAX_KL
    return IndependentReferenceParityReport(
        True, reference_digest, passed, values, peak, math.fsum(values) / len(values),
        max(row["max_abs"] for row in rows), exact_greedy, first, peak == 0.,
        can_claim, f"{peak:.2f} mBPB")


def _validate_reference_traces(reference: dict) -> dict:
    if not isinstance(reference, dict):
        raise ValueError("reference must be a mapping")
    batches = reference.get("batches", reference)
    if not isinstance(batches, dict) or not batches:
        raise ValueError("reference missing non-empty batches")
    vocab = None
    for size, prompts in batches.items():
        if not isinstance(prompts, dict) or not prompts:
            raise ValueError(f"reference batch {size!r} is empty")
        for name, item in prompts.items():
            if not isinstance(item, dict) or "token_ids" not in item or "logits" not in item:
                raise ValueError(f"incomplete reference item for {size}/{name}")
            ids = item["token_ids"]
            logits = item["logits"]
            if logits is None or not ids:
                raise ValueError(f"missing reference logits or token_ids for {size}/{name}")
            arr = np.asarray(logits)
            if arr.ndim != 2 or arr.shape[0] != len(ids) or arr.shape[1] < 1 or not np.isfinite(arr).all():
                raise ValueError(f"truncated or invalid reference logits for {size}/{name}")
            if vocab is None:
                vocab = arr.shape[1]
            elif arr.shape[1] != vocab:
                raise ValueError(f"mismatched reference vocab width for {size}/{name}")
    return batches


def _staged_quality_certification(target, reference, *, max_kl_mbpb: float) -> dict:
    """Self-contained independent-reference gate for stripped stage_open archives."""
    batches = _validate_reference_traces(reference)
    candidate_batches = (target.get("batches", target) if isinstance(target, dict)
                         else getattr(target, "batches", None))
    if not isinstance(candidate_batches, dict):
        raise ValueError("stripped archive requires dict trace target or installed selkie.serve")
    peaks, matches, total = [], 0, 0
    for size, prompts in batches.items():
        cand_group = candidate_batches.get(size, candidate_batches.get(str(size)))
        if not isinstance(cand_group, dict):
            raise ValueError(f"missing candidate traces for batch {size!r}")
        for name, ref_item in prompts.items():
            if name not in cand_group:
                raise ValueError(f"missing candidate trace for {size}/{name}")
            cand_item = cand_group[name]
            report = verify_independent_reference_parity(
                cand_item["logits"], ref_item["logits"],
                cand_item["token_ids"], ref_item["token_ids"],
                max_kl_mbpb=max_kl_mbpb, require_exact_greedy=True)
            peaks.append(report.raw_max_kl_mbpb)
            matches += sum(a == b for a, b in zip(cand_item["token_ids"], ref_item["token_ids"]))
            total += max(len(cand_item["token_ids"]), len(ref_item["token_ids"]), 1)
    peak = max(peaks)
    agreement = matches / total
    passed = peak < max_kl_mbpb and agreement == 1.0
    admitted = passed and peak < ZERO_MBPB_CLAIM_MAX_KL
    parity = dict(passed=passed, reference_present=True, kl_available=True,
                  kl_mbpb=peak, raw_kl_mbpb=peak, top1_agreement=agreement,
                  nonfinite_count=0, reference_nonfinite_count=0,
                  zero_zero_mbpb_claim_admitted=admitted)
    failed = [] if passed else ["parity", "independent_reference"]
    return dict(release_gate_passed=passed, failed_checks=failed,
                raw_kl_mbpb=peak, zero_zero_mbpb_claim_admitted=admitted,
                checks=dict(parity=parity),
                summary=dict(parity_kl_mbpb=peak, greedy_match_rate=agreement,
                             nonfinite_count=0, batch_leak_count=0))


def certify_quality_sanity_with_reference(target_or_engine, reference, *,
                                          max_kl_mbpb=ZERO_MBPB_CLAIM_MAX_KL, config=None) -> dict:
    threshold = _validate_threshold(max_kl_mbpb)
    if reference is None:
        raise ValueError("an independent reference is required")
    _validate_reference_traces(reference)
    if isinstance(target_or_engine, dict):
        return _staged_quality_certification(target_or_engine, reference, max_kl_mbpb=threshold)
    try:
        from selkie.serve.quality_sanity import QualitySanityConfig, run_quality_sanity
    except ModuleNotFoundError as exc:
        if exc.name not in ("selkie.serve", "selkie.serve.quality_sanity"):
            raise
        return _staged_quality_certification(target_or_engine, reference, max_kl_mbpb=threshold)

    cfg = replace(config or QualitySanityConfig(), parity_per_token=True,
                  parity_strict_trace=True, parity_min_top1_agreement=1.,
                  parity_max_kl_mbpb=threshold)
    receipt = run_quality_sanity(target_or_engine, reference=reference, config=cfg)
    parity = receipt["checks"]["parity"]
    summary = receipt["summary"]
    raw = parity.get("kl_mbpb")
    gate_ok = (receipt["release_gate_passed"] and parity.get("passed") is True
               and parity.get("reference_present") is True and parity.get("kl_available") is True
               and parity.get("top1_agreement") == 1.0
               and raw is not None and 0 <= raw < threshold
               and parity.get("nonfinite_count", 0) == 0
               and summary.get("nonfinite_count") == 0 and summary.get("batch_leak_count") == 0)
    admitted = gate_ok and raw < ZERO_MBPB_CLAIM_MAX_KL
    parity.update(raw_kl_mbpb=raw, zero_zero_mbpb_claim_admitted=admitted)
    receipt.update(zero_zero_mbpb_claim_admitted=admitted, raw_kl_mbpb=raw)
    if not gate_ok:
        receipt["release_gate_passed"] = False
        receipt.setdefault("failed_checks", []).append("independent_reference")
    return receipt


def _json_value(value):
    if is_dataclass(value):
        return _json_value(asdict(value))
    if isinstance(value, dict):
        return {k: _json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def build_w71c_cert_receipt(*, model_name, batch, prefix, geometry_receipt, route_trace=None,
                            parity_report=None, finite_cert=None) -> dict:
    result = _json_value(dict(model_name=model_name, batch=batch, prefix=prefix,
                              geometry_receipt=geometry_receipt, route_trace=route_trace,
                              parity_report=parity_report, finite_cert=finite_cert))
    json.dumps(result, allow_nan=False)
    return result
