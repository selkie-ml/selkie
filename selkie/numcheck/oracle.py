"""Independent array comparisons and repeatability contracts."""
from __future__ import annotations

from itertools import permutations
from math import fsum, inf, sqrt

import numpy as np

from selkie.algebra.fidelity import gamma_rational
from selkie.numeric import BF16, IEEE_F16, IEEE_F32, bf16_fence_np, exact_fraction, project_env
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

    def log_probs(z):
        # Remove one unit term before summing, preserving tiny tail mass.
        tails = np.exp(z)
        np.put_along_axis(tails, z.argmax(axis=axis, keepdims=True), 0., axis=axis)
        return z - np.log1p(tails.sum(axis=axis, keepdims=True))

    a, b = a.astype(np.float64), b.astype(np.float64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        da = a - a.max(axis=axis, keepdims=True)
        db = b - b.max(axis=axis, keepdims=True)
        log_q, log_p = log_probs(da), log_probs(db)
        p = np.exp(log_p)
        # KL = log E_p exp(z) for centered logit shifts z. Remove the
        # zero-mean linear term analytically, including inside expm1.
        delta = da - db
        z = delta - (p * delta).sum(axis=axis, keepdims=True)
        small = z*z * (.5 + z*(1/6 + z*(1/24 + z*(1/120 + z/720))))
        residual = np.where(abs(z) < .001, small, np.expm1(z) - z)
        centered = np.log1p((p * residual).sum(axis=axis))
        # For separated peaks p may underflow before exp(z) can compensate.
        with np.errstate(divide="ignore"):
            gap = log_p - log_q
            scaled = np.copysign(np.exp(log_p + np.log(abs(gap))), gap)
        terms = np.where(p < np.finfo(float).tiny, scaled, p * gap)
        terms = np.where(np.isneginf(log_p), 0., terms)
        safe = ((abs(z) < 1) & (p >= np.finfo(float).tiny)).all(axis=axis) & np.isfinite(centered)
        kl = float(np.maximum(np.where(safe, centered, terms.sum(axis=axis)), 0).mean())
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


def _up(x):
    return np.nextafter(x, inf)


def storage_error(reference, env):
    """Componentwise final fence in addition to the accumulator's own bound."""
    error = 0.
    if env.storage != "f32" or env.accumulator_bits > env.mbits+1:
        magnitude = abs(np.asarray(reference, np.float64))
        error = _up(magnitude*2.**(-env.mbits-1) + env.subnormal_quantum/2)
    if env.input_ftz or env.output_ftz:
        error = _up(error + 2.**env.emin)
    return error


def condition_bound(a_deq, b_deq, *, c_arch=1.0, bits=24, eta_subnormal=0.0,
                    e_fence=0.0, split_k=None, e_a=0., e_b=0.):
    """Componentwise B + (A+B)G + H, for finite dots without overflow.

    Operands are output-major. e_a and e_b bound input errors. H includes
    propagated absolute underflow and final fence allowances. For split
    comparisons cover both the unsplit path and a serial merge of partials.
    """
    a, b = np.abs(np.asarray(a_deq, np.float64)), np.abs(np.asarray(b_deq, np.float64))
    if (type(bits) is not int or bits <= 0 or not a.ndim or not b.ndim
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("expected finite dot operands and positive accumulator precision")
    k = a.shape[-1]
    if k >= 1 << bits:
        raise ValueError("unbounded roundoff")
    gamma = gamma_rational(k, bits)
    if split_k is not None:
        if type(split_k) is not int or split_k <= 0:
            raise ValueError("expected a positive partition count")
        longest = (k + split_k - 1) // split_k
        gamma += gamma_rational(longest + split_k - 1, bits)
    scale = _up(float(gamma))
    # Explicit calibration can widen the single-schedule allowance.
    if np.any(_nonnegative(c_arch) > 1) and split_k is None:
        scale = np.maximum(scale, c_arch * sqrt(k) * 2.**-bits)

    def dot(x, y):
        # Account for evaluation of the nonnegative majorant itself in
        # binary64, including gradual underflow in products and additions.
        total = x @ (y.swapaxes(-1, -2) if y.ndim > 1 else y)
        correction = float(gamma_rational(k, 53))
        return _up(_up(total + 2*k*np.nextafter(0., 1.)) / np.nextafter(1-correction, 0.))

    magnitude = dot(a, b)
    ea, eb = np.broadcast_to(_nonnegative(e_a), a.shape), np.broadcast_to(_nonnegative(e_b), b.shape)
    perturbation = 0.
    if ea.any() or eb.any():
        perturbation = _up(_up(dot(a, eb) + dot(ea, b)) + dot(ea, eb))
    rounded = _up(_up(magnitude + perturbation) * scale)
    return _up(_up(perturbation + rounded) + _up(_nonnegative(eta_subnormal) + _nonnegative(e_fence)))


def _abs_error(a, b):
    # Subtract wide integer IDs before rounding to FP64, including mixed signs.
    if a.dtype.kind in "iu" and b.dtype.kind in "iu" and max(a.itemsize, b.itemsize) == 8:
        return np.asarray(abs(a.astype(object) - b.astype(object)), np.float64)
    if (a.dtype.kind in "iu") != (b.dtype.kind in "iu"):
        return np.fromiter((abs(exact_fraction(u) - exact_fraction(v))
                            for u, v in zip(a.flat, b.flat)), float, count=a.size).reshape(a.shape)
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
    # Only coordinates near the boundary need rational replay. In particular
    # a rounded quotient of 1 is insufficient evidence for an inclusive cap.
    with np.errstate(invalid="ignore", over="ignore"):
        width = 8*np.finfo(float).eps*np.maximum(diff, limit) + 4*np.nextafter(0., 1.)
        ambiguous = ((abs(diff-limit) <= width) | ~np.isfinite(limit) | ~np.isfinite(diff))
    ambiguous &= (diff != 0) | (x != y)
    if ambiguous.any():
        at, rt = (np.broadcast_to(t, a.shape) for t in (atol, rtol))
        for i in np.flatnonzero(ambiguous):
            target = exact_fraction(y.flat[i])
            distance = abs(exact_fraction(x.flat[i]) - target)
            cap = exact_fraction(at.flat[i]) + exact_fraction(rt.flat[i])*abs(target)
            if distance > cap:
                ratio.flat[i] = max(_up(1.), ratio.flat[i]) if cap else inf
            else:
                ratio.flat[i] = float(distance/cap) if cap else 0.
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
    k = np.count_nonzero(values, axis=-1)
    counts, indices = np.unique(k, return_inverse=True)
    if type(bits) is not int or bits <= 0 or np.any(k >= 1 << bits):
        return result(False, inf)
    gamma = np.array([_up(float(gamma_rational(int(i), bits))) for i in counts])
    rows = values.reshape(base.size, values.shape[-1])
    try:
        baseline = np.array([fsum(row) for row in rows]).reshape(base.shape)
        mass = np.array([fsum(abs(row)) for row in rows]).reshape(base.shape)
    except OverflowError:
        return result(False, inf)
    allowance = _up(gamma[indices].reshape(k.shape) * _up(mass))
    if not np.isfinite(allowance).all():
        return result(False, inf)
    if expected is not None and (abs(base.astype(float) - baseline) > allowance).any():
        return result(False, inf)
    exact = k <= 1
    exact_bytes = baseline[exact].astype(runs[0].dtype).tobytes()
    # A global gamma on the *cancelled outputs* is unsound. For small
    # representable rows enumerate sequential RNE orders, otherwise use the
    # independent per-coordinate forward error (also bounds aggregate drift).
    reachable = {}
    env = {8: BF16, 11: IEEE_F16, 24: IEEE_F32}.get(bits)
    if env is not None or bits == 53:
        with np.errstate(over="ignore", invalid="ignore"):
            for i in np.flatnonzero((k > 1) & (k <= 6)):
                row = rows[i][rows[i] != 0]
                if env is not None and not np.array_equal(row, project_env(row, env)):
                    continue
                reachable[i] = set()
                for order in permutations(row):
                    acc = order[0]
                    for term in order[1:]:
                        acc = acc + term
                        if env is not None:
                            acc = float(project_env(acc, env))
                    reachable[i].add(acc)
    peak = 0.
    for y in runs:
        delta = abs(y.astype(np.float64) - baseline)
        peak = max(peak, float(delta.max(initial=0.)))
        if (y[exact].tobytes() != exact_bytes or (delta[~exact] > allowance[~exact]).any()
                or any(y.flat[i] not in choices for i, choices in reachable.items())):
            return result(False, peak)
    return result(True, peak)
