"""Independent array comparisons and repeatability contracts."""
from __future__ import annotations

from math import inf, sqrt

import numpy as np

from selkie.algebra.fidelity import chain_error_bound, dot_error_bound, gamma_rational
from selkie.numeric import bf16_fence_np
from selkie.numcheck.types import AtomicPolicy, CheckRecord

BPB_PER_NAT = 0.37270415


def _pair(got, expected):
    a, b = np.asarray(got), np.asarray(expected)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    return a, b


def kl_metrics(cand_logits, ref_logits, *, axis=-1) -> dict:
    """Mean KL(reference || candidate) and TV, plus peak logit error."""
    a, b = _pair(cand_logits, ref_logits)
    if not a.size or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return dict(kl_nats=inf, kl_bpb=inf, kl_mbpb=inf, tv=inf, max_abs=inf)

    def log_probs(x):
        z = x - x.max(axis=axis, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=axis, keepdims=True))

    a, b = a.astype(np.float64), b.astype(np.float64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        log_q, log_p = log_probs(a), log_probs(b)
        p = np.exp(log_p)
        terms = np.where(p == 0, 0, p * (log_p - log_q))
        kl = float(np.maximum(terms.sum(axis=axis), 0).mean())
        tv = float(0.5 * np.abs(p - np.exp(log_q)).sum(axis=axis).mean())
        peak = float(np.max(np.abs(a - b)))
    bpb = BPB_PER_NAT * kl
    return dict(kl_nats=kl, kl_bpb=bpb, kl_mbpb=1000.0 * bpb, tv=tv, max_abs=peak)


def ulp_distance(got, ref, *, bf16=False) -> int:
    """Largest ordered-bit distance, with a common origin for both zeros."""
    a, b = _pair(got, ref)
    dtype = np.result_type(a, b)

    def ordered(x):
        if bf16:
            raw = x if x.dtype == np.uint16 else bf16_fence_np(x).view(np.uint32) >> np.uint32(16)
            raw = raw.astype(np.uint16)
        else:
            if dtype.kind != "f" or dtype.itemsize not in (2, 4, 8):
                raise TypeError("expected float16, float32 or float64")
            raw = x.astype(dtype.newbyteorder("="), copy=False).view(f"u{dtype.itemsize}")
        sign = raw.dtype.type(1 << (raw.itemsize * 8 - 1))
        magnitude = raw & ~sign
        return np.where(raw & sign, sign - magnitude, sign + magnitude)

    x, y = ordered(a), ordered(b)
    return int(np.max(np.maximum(x, y) - np.minimum(x, y), initial=0))


def _nonnegative(value):
    x = np.asarray(value, np.float64)
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("error allowances must be finite and nonnegative")
    return x


def condition_bound(a_deq, b_deq, *, c_arch=1.0, bits=24, eta_subnormal=0.0,
                    e_fence=0.0, split_k=None):
    """RMS allowance plus optional bounds for comparing full and split dots."""
    a, b = np.abs(np.asarray(a_deq, np.float64)), np.abs(np.asarray(b_deq, np.float64))
    if type(bits) is not int or bits <= 0 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("expected finite dot operands and positive accumulator precision")
    k = a.shape[-1]
    # Invert gamma(1) = u / (1 - u) before converting to host precision.
    gamma_one = gamma_rational(1, bits)
    unit = float(gamma_one / (1 + gamma_one))
    scale = _nonnegative(c_arch) * sqrt(k) * unit
    if split_k is not None:
        if type(split_k) is not int or split_k <= 0:
            raise ValueError("expected a positive partition count")
        longest = (k + split_k - 1) // split_k
        scale += dot_error_bound(k, 0, bits) + chain_error_bound(longest, split_k, bits)
    products = a @ (b.swapaxes(-1, -2) if b.ndim > 1 else b)
    return scale * products + _nonnegative(eta_subnormal) + _nonnegative(e_fence)


def _abs_error(a, b):
    # Subtract wide integer IDs before rounding to FP64, including mixed signs.
    if a.dtype.kind in "iu" and b.dtype.kind in "iu" and max(a.itemsize, b.itemsize) == 8:
        return np.asarray(abs(a.astype(object) - b.astype(object)), np.float64)
    with np.errstate(over="ignore"):
        return abs(a.astype(np.float64) - b.astype(np.float64))


def _norm_metrics(a, b, diff=None):
    a, b = _pair(a, b)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return dict(max_abs=inf, rel_l2=inf, cosine=0.0, norm_ratio=inf)
    diff = _abs_error(a, b) if diff is None else diff
    x, y = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    # Normalize before taking norms so that squaring does not overflow.
    scale = max(np.max(abs(x), initial=0.), np.max(abs(y), initial=0.)) or 1.0
    with np.errstate(over="ignore", under="ignore"):
        peak = float(np.max(diff, initial=0.))
        x, y = x / scale, y / scale
        nx, ny = np.linalg.norm(x), np.linalg.norm(y)
        if not ny:
            return dict(max_abs=peak, rel_l2=inf if nx else 0., cosine=0. if nx else 1.,
                        norm_ratio=inf if nx else 1.)
        cos = np.clip((x / nx) @ (y / ny), -1., 1.) if nx else 0.
        delta = x - y if not np.isfinite(peak) else diff.ravel() / scale
        return dict(max_abs=peak, rel_l2=float(np.linalg.norm(delta) / ny),
                    cosine=float(cos), norm_ratio=float(nx / ny))


def separate_codec_error(cand, rep_ref, math_ref) -> dict:
    """Isolate kernel error from error inherent to the representation."""
    return dict(implementation_error=_norm_metrics(cand, rep_ref),
                representation_error=_norm_metrics(rep_ref, math_ref))


def _ratios(error, allowance):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return np.where(error == 0, 0., np.where(allowance > 0, error / allowance, inf))


def compare_tensors(got, expected, *, atol=0.0, rtol=0.0, bit_exact=False,
                    allow_nonfinite=False) -> dict:
    """Check every coordinate. Opt-in nonfinites must match in kind and sign of infinity."""
    a, b = _pair(got, expected)
    finite = np.isfinite(a) & np.isfinite(b)
    invalid = ~finite
    if allow_nonfinite:
        invalid &= ~((a == b) | (np.isnan(a) & np.isnan(b)))
    x, y = np.where(finite, a, 0), np.where(finite, b, 0)
    diff = _abs_error(x, y)
    metrics = _norm_metrics(x, y, diff)
    ulp = ulp_distance(x, y) if np.result_type(x, y).kind == "f" else 0
    with np.errstate(over="ignore"):
        limit = _nonnegative(atol) + _nonnegative(rtol) * abs(y.astype(np.float64))
    ratio = _ratios(diff, np.broadcast_to(limit, a.shape))
    # Casting IDs to floating point can silently merge distinct integers.
    wrong_dtype = ((bit_exact and a.dtype != b.dtype)
                   or (b.dtype.kind in "iu" and a.dtype.kind not in "iu")
                   or (b.dtype.kind == "b" and a.dtype.kind != "b"))
    if wrong_dtype:
        invalid = np.ones_like(finite)
    elif bit_exact:
        raw = np.dtype(f"V{a.itemsize}")
        invalid = invalid | (a.view(raw) != b.view(raw))
    ratio = np.where(invalid, inf, ratio)
    if np.any(invalid & ~finite):
        metrics.update(max_abs=inf, rel_l2=inf)
    peak = float(np.max(ratio, initial=0.))
    worst = ()
    if a.size:
        severity = np.where(invalid, inf, diff)
        index = np.where(ratio == peak, severity, -1.).argmax()
        worst = tuple(map(int, np.unravel_index(index, ratio.shape)))
    passed = peak <= 1 and not wrong_dtype
    return dict(**metrics, ulp=ulp, ratio=peak, passed=passed, worst_coord=worst)


def _permutation_ok(rows, expected, scores):
    """An assignment uses each token/rank and token/expert pair at most once."""
    if rows.ndim != 2 or rows.shape[1] != 3 or rows.dtype.kind not in "iu":
        return False
    if (rows < 0).any() or any(len(np.unique(rows[:, cols], axis=0)) != len(rows)
                               for cols in ([1, 2], [1, 0])):
        return False
    if scores is not None:
        scores = np.asarray(scores)
        expert, token, rank = rows.T
        if (not np.isfinite(scores).all() or (token >= len(scores)).any()
                or (rank >= scores.shape[1]).any()):
            return False
        order = np.argsort(-scores.astype(np.float64), axis=1, kind="stable")
        if not np.array_equal(order[token, rank], expert):
            return False
    return np.array_equal(rows[np.lexsort(rows.T[::-1])], expected[np.lexsort(expected.T[::-1])])


def check_atomic_policy(repeats, policy, *, terms=None, fan_in=None, bits=24,
                        expected=None, scores=None, partial=False) -> CheckRecord:
    """Check repeatability and, for sums, an independent numerical baseline.

    For sums, supply one zero-padded row of terms per output coordinate.
    Unless expected is given, sum each row in FP64. Partial checks admit
    one or two observations during forward execution and replay.
    Dispatch rows are (expert, token, rank), with optional token-by-expert scores.
    """
    policy = AtomicPolicy(policy)
    runs = tuple(np.asarray(r) for r in repeats)
    if not runs:
        raise ValueError("no repeats")
    base = runs[0] if expected is None else np.asarray(expected)

    def result(ok, error=0.):
        return CheckRecord(policy.value, float(not ok), 0., bool(ok), float(error), policy.value)

    if policy is not AtomicPolicy.BOUNDED_ATOMIC_SUM and base.dtype != runs[0].dtype:
        return result(False, inf)
    if any(y.shape != base.shape or y.dtype != runs[0].dtype or not np.isfinite(y).all()
           for y in runs) or not np.isfinite(base).all():
        return result(False, inf)
    if policy is AtomicPolicy.DETERMINISTIC:
        return result(all(y.tobytes() == base.tobytes() for y in runs))
    if policy is AtomicPolicy.PERMUTATION_EQUIVALENT:
        return result(all(_permutation_ok(y, base, scores) for y in runs))
    if len(runs) not in (3, 8, 32) and not (partial and len(runs) in (1, 2)):
        raise ValueError("bounded sums require 3, 8 or 32 repeats")
    values = np.asarray(terms, np.float64)
    if values.shape[:-1] != base.shape or values.ndim != base.ndim + 1:
        raise ValueError("terms must have shape (*output_shape, max_fan_in)")
    k = np.broadcast_to(values.shape[-1] if fan_in is None else fan_in, base.shape)
    if k.dtype.kind not in "iu" or (k < 0).any() or (k > values.shape[-1]).any():
        raise ValueError("invalid fan-in")
    if not np.isfinite(values).all() or (np.count_nonzero(values, axis=-1) > k).any():
        return result(False, inf)
    counts, indices = np.unique(k, return_inverse=True)
    gamma = np.array([float(gamma_rational(int(i), bits)) for i in counts])
    allowance = gamma[indices].reshape(k.shape) * abs(values).sum(axis=-1)
    baseline = values.sum(axis=-1) if expected is None else base.astype(np.float64)
    mass = float(gamma_rational(base.size, bits)) * abs(baseline).sum()
    baseline_mass = baseline.sum()
    if not np.isfinite(allowance).all() or not np.isfinite([mass, baseline_mass]).all():
        return result(False, inf)
    exact = k <= 1
    exact_bytes = baseline[exact].astype(runs[0].dtype).tobytes()
    peak = 0.
    for y in runs:
        delta = abs(y.astype(np.float64) - baseline)
        peak = max(peak, float(delta.max(initial=0.)))
        if (y[exact].tobytes() != exact_bytes or (delta[~exact] > allowance[~exact]).any()
                or abs(y.sum(dtype=np.float64) - baseline_mass) > mass):
            return result(False, peak)
    return result(True, peak)
