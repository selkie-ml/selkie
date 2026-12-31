"""Pin observations before minimization. No fault injection state is consulted."""
from math import inf
import numpy as np

from .oracle import _abs_error, compare_tensors, ulp_distance
from .types import FailureAutopsy, FailureKey, WorstCoord


# Prefer the most specific failed measurement over a downstream forward error.
# The third column describes the boundary a minimal example must preserve.
_SIGNATURES = (
    ("episode_reset", "cross_episode_stale_state", "episode"),
    ("repeated_sum", "nondeterministic_atomic_drift", "atomic"),
    ("padding_isolation", "oob_pad_poison_read", "pad"),
    ("logical_tail", "tail_mask_off_by_1", "tail"),
    ("partition_identity", "empty_partition_nan", "empty"),
    ("outlier_amplitude", "outlier_channel_quant_clip", "outlier"),
    ("midpoint_rounding", "rounding_bias_rtz_vs_rne", "midpoint"),
    ("future_isolation", "causal_future_leak_t_plus_1", "causal"),
    ("key_pullback", "vjp_missing_transpose", "transpose"),
    ("query_pullback", "vjp_wrong_scale_factor", "scale"),
    ("masked_score_pullback", "vjp_dropped_mask_term", "mask"),
    ("last_block_contribution", "split_k_drop_last_slice", "split"),
    ("stable_rank", "topk_tie_break_flip", "tie"),
    ("log_partition", "catastrophic_cancellation_lse", "logits"),
    ("tiny_identity", "subnormal_ftz_cliff", "subnormal"),
    ("batch_isolation", "batch_cross_contamination", "batch"),
    ("wide_index", "int32_narrowing_shortlist", "wide"),
    ("odd_rotation", "rope_sign_flip_odd_pos", "odd"),
)


def _signature(failed_checks):
    measurements = {c.name: (c.metric, c.threshold) for c in failed_checks}
    for name, predicted, boundary in _SIGNATURES:
        if name in measurements:
            return name, predicted, boundary
    return next(iter(measurements), "unknown"), "unclassified", "general"


def classify_failure(failed_checks):
    return _signature(failed_checks)[1]


def _outputs(x):
    if isinstance(x, dict):
        return tuple(x.values())
    if isinstance(x, (tuple, list)) and x and isinstance(x[0], np.ndarray):
        return tuple(x)
    return (np.asarray(x),)


def find_worst_coord(got, ref, *, kl_mbpb=None):
    worst = None
    priority = (-1, -1.)
    for i, (a, b) in enumerate(zip(_outputs(got), _outputs(ref), strict=True)):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            raise ValueError("mismatched output shapes")
        if not a.size:
            continue
        bad = ~np.isfinite(a) | ~np.isfinite(b)
        with np.errstate(invalid="ignore", over="ignore"):
            err = _abs_error(a, b)
        flat = bad.argmax() if bad.any() else err.argmax()
        index = tuple(map(int, np.unravel_index(flat, a.shape)))
        x, y = a[index], b[index]
        error = inf if bad[index] else float(err[index])
        if (int(bad[index]), error) > priority:
            priority = int(bad[index]), error
            ulp = ulp_distance(x, y) if np.result_type(a, b).kind == "f" else abs(int(x) - int(y))
            rel = error / abs(float(y)) if y and np.isfinite(y) else (inf if error else 0.)
            worst = WorstCoord(i, index, x.item(), y.item(), error, rel, ulp, kl_mbpb)
    if worst is None:
        raise ValueError("no coordinates to diagnose")
    return worst


def build_autopsy(op_name, failed_checks, got, ref, *, compile_key="cpu", kl_mbpb=None):
    evidence = tuple(failed_checks)
    name, predicted, boundary = _signature(evidence)
    key = FailureKey(op_name, name, predicted, boundary, compile_key)
    w = find_worst_coord(got, ref, kl_mbpb=kl_mbpb)
    rel = compare_tensors(_outputs(got)[w.output_index],
                          _outputs(ref)[w.output_index])["rel_l2"]
    return FailureAutopsy(key, w, w.candidate, w.reference, w.abs_err, rel, w.ulp,
                          None if kl_mbpb is None else kl_mbpb / 1000., kl_mbpb,
                          predicted, evidence)
