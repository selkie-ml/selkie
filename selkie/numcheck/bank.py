"""Reproducible regimes and inactive-storage perturbations."""
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import fsum, isfinite

import numpy as np

from selkie.numeric import FPEnv, exact_fraction, project_env, validate_env


LANES = (
    "normal", "student_t3", "student_t5", "outlier_40sigma",
    "subnormal_fp32", "subnormal_fp16", "extreme_logits", "exact_ties",
    "prime_shape", "high_pos_rope", "empty_partition", "stale_state_sentinel",
)
ALL_LANES = tuple(range(len(LANES)))


@dataclass(frozen=True, slots=True)
class CliffTrap:
    id: str
    values: tuple[float, ...]
    classes: tuple[str, ...]


def select_traps(candidates, k=12):
    """Greedy weighted coverage at unit cost, stable by id then input order.

    Candidates are records or mappings. `classes` is a class-to-weight map
    or an iterable of names with optional `weights` and default `weight`.
    """
    if type(k) is not int or k < 0:
        raise ValueError("invalid trap count")
    remaining = []
    for index, candidate in enumerate(candidates):
        get = candidate.get if isinstance(candidate, Mapping) else (
            lambda key, default=None: getattr(candidate, key, default))
        key = get("id", index)
        classes = get("classes", get("failure_classes"))
        if isinstance(classes, Mapping):
            weights = dict(classes)
        else:
            weights = {c: get("weights", {}).get(c, get("weight", 1)) for c in classes}
        if not all(isfinite(w) and w >= 0 for w in weights.values()):
            raise ValueError("invalid failure class weight")
        remaining.append((key, index, weights, candidate))
    remaining.sort(key=lambda row: (type(row[0]).__name__, row[0], row[1]))
    selected, covered = [], set()
    while remaining and len(selected) < k:
        gains = [fsum(w for c, w in weights.items() if c not in covered)
                 for _, _, weights, _ in remaining]
        gain = max(gains)
        if not gain:
            break
        _, _, weights, candidate = remaining.pop(gains.index(gain))
        selected.append(candidate)
        covered.update(weights)
    return tuple(selected)


def numeric_env_cliff_basis(env: FPEnv):
    """Unrounded inputs. Keep the low bit of the absorption pair until the tested cast."""
    validate_env(env)
    tiny = 2. ** env.emin
    unit = 2. ** -env.mbits
    q = env.subnormal_quantum or tiny * unit
    large = 2. ** (env.mbits + 1)
    traps = [
        CliffTrap("zero", (0., -0.), ("signed_zero",)),
        CliffTrap("maximum", (env.max_finite, -env.max_finite), ("saturation",)),
        CliffTrap("normal", (tiny, -tiny, tiny - q, q - tiny), ("normal_boundary",)),
        CliffTrap("subnormal", (tiny / 2, -tiny / 2, q, -q), ("ftz", "rsqrt")),
        CliffTrap("quantum", (.75 * q, -.75 * q, 1.5 * q, -1.5 * q), ("lattice",)),
        CliffTrap("absorption", (large, large + 1.), ("absorption",)),
        CliffTrap("midpoint", (1 + unit / 2, 1 + 1.5 * unit), ("ties_even",)),
        CliffTrap("cancellation", (1., -1. + unit), ("cancellation",)),
        CliffTrap("ranking", (1., 1. + unit, 1., 1.), ("near_tie", "routing")),
        # A NaN is only legal in inactive storage. Replay poisons that
        # storage independently of the finite values of the clean pass.
        CliffTrap("tail", (np.nan,), ("poison",)),
    ]
    if env.storage in ("e4m3fn", "e4m3fnuz"):
        traps.append(CliffTrap("fp8", (0x7f, 0x80, 0xff, 0x38, 0x01), ("sentinel", "bias")))
    return tuple(traps)


def _subnormals(size, uint, dtype, max_bits):
    # Construct in integer space so generation does not depend on flush mode.
    i = np.arange(np.prod(size), dtype=np.uint64)
    bits = 1 + (i * 137) % max_bits
    if dtype is np.float32:
        # Include both signs of values exactly representable in BF16 too.
        bits = np.where(i % 4 >= 2, (1 + (i // 4) % 127) << 16, bits)
    bits |= (i % 2) << (np.iinfo(uint).bits - 1)
    return bits.astype(uint).view(dtype).reshape(size)


def subnormal_fp32_values(size=16):
    return _subnormals(size, np.uint32, np.float32, 0x7fffff)


def subnormal_fp16_values(size=16):
    return _subnormals(size, np.uint16, np.float16, 1023)


def lane_values(seed, shape, lanes=ALL_LANES):
    """Keep each lane's random stream invariant under removal of other lanes."""
    values = np.empty((len(lanes), *shape), dtype=np.float64)
    for slot, lane in enumerate(lanes):
        if lane not in ALL_LANES:
            raise ValueError("unknown lane")
        row = values[slot:slot + 1].reshape(shape)
        if lane == 4:
            row[...] = subnormal_fp32_values(shape)
        elif lane == 5:
            row[...] = subnormal_fp16_values(shape)
        elif lane == 6:
            row.flat[:] = (80., -80.)
        elif lane == 7:
            row.flat[:] = (.5, .5, -.5, -.5, 1.5, 1.5)
        else:
            rng = np.random.default_rng([seed, lane])
            if lane in (1, 2):
                row[...] = np.clip(rng.standard_t(2 * lane + 1, size=shape), -12, 12)
            else:
                # Lanes 8..11 use normal data with structural case parameters.
                row[...] = rng.standard_normal(shape)
                if lane == 3:
                    row.flat[0] = 40.
    return values


def make_two_pass_inputs(inputs, inactive):
    """Clone both passes. Masks broadcast to storage shape, True means inactive."""
    clean = {name: np.array(x, copy=True) for name, x in inputs.items()}
    if any(not np.isfinite(x).all() for x in clean.values()):
        raise ValueError("nonfinite first pass input")
    poisoned = {name: x.copy() for name, x in clean.items()}
    for name, mask in inactive.items():
        x = poisoned[name]
        mask = np.broadcast_to(np.asarray(mask, dtype=bool), x.shape)
        if np.issubdtype(x.dtype, np.floating):
            x[mask] = np.resize([np.nan, np.inf, -np.inf], mask.sum())
        elif x.dtype == np.int64:
            x[mask] = np.iinfo(np.int64).max
        else:
            raise TypeError("poison storage must be floating or int64")
    return clean, poisoned


def project_interior(x, *, scale=None, margin=1e-2, levels=None):
    """Project in cell units. With no codec, separate tied router scores.

    The small guard absorbs rounding when rescaling or subtracting an endpoint.
    """
    scale_arr = np.asarray(1. if scale is None else scale, dtype=float)
    if not 0 < margin < .25 or not np.all(np.isfinite(scale_arr) & (scale_arr > 0)):
        raise ValueError("invalid cell margin or scale")
    y = np.asarray(x, dtype=np.float64) / scale_arr
    if not np.isfinite(y).all():
        raise ValueError("nonfinite projection")
    gap = margin + 1e-12
    if levels is not None:
        codebook = np.unique(np.asarray(levels, dtype=float))
        if len(codebook) < 2 or not np.isfinite(codebook).all():
            raise ValueError("invalid levels")
        edges = (codebook[:-1] + codebook[1:]) / 2
        cell = np.searchsorted(edges, y)
        bounds = np.r_[-np.inf, edges, np.inf]
        # Nonuniform codecs have tiny cells near zero. Use the local unit.
        steps = np.diff(codebook)
        low = bounds[cell] + gap * steps[np.maximum(cell - 1, 0)]
        high = bounds[cell + 1] - gap * steps[np.minimum(cell, len(steps) - 1)]
        return np.clip(y, low, high) * scale_arr
    if scale is None:
        if y.ndim and y.shape[-1] > 1:
            # Stable ordering also gives the lower ID the higher score on ties.
            order = np.argsort(-y, axis=-1, kind="stable")
            scores = np.take_along_axis(y, order, -1)
            offsets = np.arange(y.shape[-1]) * (2 * gap)
            scores = np.minimum.accumulate(scores + offsets, axis=-1) - offsets
            np.put_along_axis(y, order, scores, axis=-1)
        for kink in (-1., 0., 1.):
            y = np.where(abs(y - kink) < gap, kink + np.where(y < kink, -gap, gap), y)
    center = np.rint(y)
    return np.clip(y, center - .5 + gap, center + .5 - gap) * scale_arr


def check_top1_margin(scores, uniform_error):
    """A tie or overlapping score intervals require a separate order proof."""
    if not isfinite(uniform_error) or uniform_error < 0:
        return "UNKNOWN"
    err = exact_fraction(uniform_error)
    # Preserve exact Python integers and Fractions before NumPy infers float64.
    if isinstance(scores, (list, tuple)):
        if not scores or (isinstance(scores[0], (list, tuple))):
            raw = np.asarray(scores, dtype=object) if scores else np.asarray([], dtype=object)
        else:
            if len(scores) < 2:
                return "UNKNOWN"
            try:
                vals = [Fraction(v) if type(v) in (int, Fraction) else exact_fraction(v)
                        for v in scores]
            except (TypeError, ValueError, OverflowError):
                return "UNKNOWN"
            top0, top1 = sorted(vals)[-2:]
            return "PROVED" if top1 - top0 > 2 * err else "UNKNOWN"
    else:
        raw = np.asarray(scores)
    if not raw.ndim or raw.shape[-1] < 2 or not raw.size:
        return "UNKNOWN"
    if raw.dtype.kind == "O":
        rows = raw.reshape(-1, raw.shape[-1])
        try:
            for row in rows:
                vals = [Fraction(v) if type(v) in (int, Fraction) else exact_fraction(v) for v in row]
                top0, top1 = sorted(vals)[-2:]
                if top1 - top0 <= 2 * err:
                    return "UNKNOWN"
        except (TypeError, ValueError, OverflowError):
            return "UNKNOWN"
        return "PROVED"
    if raw.dtype.kind in "iu":
        rows = raw.reshape(-1, raw.shape[-1])
        for row in rows:
            top0, top1 = sorted(int(v) for v in row)[-2:]
            if Fraction(top1 - top0) <= 2 * err:
                return "UNKNOWN"
        return "PROVED"
    if raw.dtype.kind != "f" or raw.dtype.itemsize > 8:
        return "UNKNOWN"
    x = np.asarray(raw, np.float64)
    if not np.isfinite(x).all():
        return "UNKNOWN"
    top = np.partition(x, -2, axis=-1)[..., -2:]
    return "PROVED" if np.all(top[..., 1] - top[..., 0] > 2*uniform_error) else "UNKNOWN"


def _box(box):
    bounds = np.asarray(box, np.float64)
    if bounds.shape == (2,):
        bounds = bounds[None]
    if (bounds.ndim != 2 or bounds.shape[1] != 2 or not len(bounds)
            or not np.isfinite(bounds).all() or (bounds[:, 0] > bounds[:, 1]).any()):
        raise ValueError("expected finite (lower, upper) pairs")
    return bounds.T


def _neighbors(x, env):
    """Adjacent storage values, including the asymmetric spacing at a binade."""
    y = float(project_env(x, env, flush_mode="round"))
    if not isfinite(y):
        return ()
    step = max(env.subnormal_quantum, 2.**(np.frexp(abs(y))[1]-1-env.mbits) if y else 0.)
    return (y, *(float(project_env(y + d*step, env, flush_mode="round"))
                 for d in (-.5, .5, -1, 1)), np.nextafter(x, -np.inf), np.nextafter(x, np.inf))


def _sign_corner(a, b, lo, hi, signs):
    """Maximize cancelling mass in one orthant for an affine residual.

    Both positive and negative masses start at their maxima. To enforce
    sum(a*x) = -b, reduce only the excess side until a pivot hits equality.
    """
    x = np.where(signs > 0, hi, lo)
    nearest = np.clip(0., lo, hi)
    residual = fsum([b, *(a*x)])
    for j in np.flatnonzero(a*x*np.sign(residual) > 0):
        if not residual:
            break
        change = a[j]*(x[j]-nearest[j])
        if abs(change) >= abs(residual):
            x[j] -= residual/a[j]
            break
        x[j] = nearest[j]
        residual -= change
    return x


def _cancellations(graph, lo, hi, env, rng):
    """Freeze all but one multilinear factor. Rank legal repairs by residual
    fraction, breaking ties in favor of larger cancelling mass.
    """
    n = len(lo)
    linear = isinstance(graph, Mapping)
    if linear:
        a = np.broadcast_to(np.asarray(graph.get("coefficients", 1.), float), lo.shape)
        b = float(graph.get("bias", 0.))
    elif not callable(graph):
        a, b = np.ones(n), 0.
        linear = True
    sign = np.where(np.arange(n) % 2, -1., 1.)
    candidates = []
    # Enumerate small sign partitions. Large reductions use alternating and
    # seeded partitions with a bounded rotation of the repaired coordinates.
    signs = [sign, -sign, rng.choice([-1., 1.], n)]
    if n <= 5:
        signs.extend(np.where((i >> np.arange(n)) & 1, 1., -1.) for i in range(1 << n))
    for signs_i in signs:
        x = _sign_corner(a, b, lo, hi, signs_i) if linear else np.where(signs_i > 0, hi, lo)
        x = np.clip(project_env(x, env).astype(float), lo, hi)
        for _ in range(1 if linear else 2):
            if linear:
                residual = fsum([b, *(a*x)])
            else:
                residual = float(graph(x.copy()))
                a = np.zeros(n)
                for j in range(min(n, 16)):
                    alt = x.copy()
                    alt[j] = lo[j] if x[j] != lo[j] else hi[j]
                    if alt[j] != x[j]:
                        a[j] = (float(graph(alt)) - residual)/(alt[j]-x[j])
            repairs = []
            for j in np.flatnonzero(a)[:16]:
                pivot = np.clip(x[j] - residual/a[j], lo[j], hi[j])
                for value in _neighbors(pivot, env):
                    if not lo[j] <= value <= hi[j]:
                        continue
                    trial = x.copy()
                    trial[j] = value
                    mass = fsum(abs(a*trial))
                    if mass and isfinite(mass):
                        r = fsum([b, *(a*trial)]) if linear else float(graph(trial.copy()))
                        repairs.append((abs(r)/mass, -mass, trial))
                # Search two adjacent storage bins jointly, repairing the
                # second coordinate after snapping the first.
                if linear and 1 < n <= 5:
                    k = (j+1) % n
                    if not a[k]:
                        continue
                    for value in _neighbors(pivot, env)[:5]:
                        if not lo[j] <= value <= hi[j]:
                            continue
                        trial = x.copy()
                        trial[j] = value
                        other = x[k] - fsum([b, *(a*trial)])/a[k]
                        for neighbor in _neighbors(np.clip(other, lo[k], hi[k]), env)[:5]:
                            if lo[k] <= neighbor <= hi[k]:
                                trial[k] = neighbor
                                mass = fsum(abs(a*trial))
                                if mass:
                                    repairs.append((abs(fsum([b, *(a*trial)]))/mass, -mass, trial.copy()))
            if repairs:
                x = min(repairs, key=lambda item: item[:2])[2]
                candidates.extend(repairs)
    for _, _, trial in sorted(candidates, key=lambda item: item[:2]):
        yield trial


def synthesize_witnesses(graph_or_fn, box, env, seed, *, max_witnesses=384):
    """Return deterministic vectors in a box of (lo, hi) pairs.

    A scalar multilinear callback accepts a vector. An affine descriptor
    supplies coefficients and bias. With neither, target a plain sum.
    """
    validate_env(env)
    lo, hi = _box(box)
    if max_witnesses < 0:
        raise ValueError("negative witness budget")
    rng = np.random.default_rng(seed)
    n = len(lo)
    q, tiny = env.subnormal_quantum, 2.**env.emin
    half = 2.**(-env.mbits-1)
    seen = {}

    def add(values):
        x = np.clip(np.resize(np.asarray(values, float), n), lo, hi)
        if len(seen) < max_witnesses and np.isfinite(x).all():
            seen.setdefault(x.tobytes(), x)

    if not max_witnesses:
        return ()
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        for x in _cancellations(graph_or_fn, lo, hi, env, rng):
            add(x)
            if len(seen) >= min(8, max_witnesses):
                break
    add(np.r_[1., np.full(n-1, half)])
    add([2.**24, 1., 1., -2.**24])
    add([1., -1.])
    add([1., 1.])
    add([1., 1. + 2*half])
    add([1., np.nextafter(1., 2.)])
    add([1024.+15, 1024.+14, 137*2.**-24])
    add([4096., 4096., -4096., -4096.])
    add([500., 2.**-4, -500., 0.])
    add([7, 8, 126, 127])
    add(lo)
    add(hi)
    add(lo/2 + hi/2)
    for value in (0., -0., q, tiny, tiny-q, .75*q, 2.**(env.emin-env.mbits),
                  1.+half, 1.e-8, 1.e-8/127, 448., 65504., 65520., env.max_finite,
                  np.nextafter(env.max_finite, np.inf), 2.**23, 1.5*2.**23):
        add([value, -value])
        add([-value, value])
    for base in (q, tiny, 2.**-7, 2.**-10, 1.):
        for i in (1, 2, 3):
            for j in (-2, -1, 1):
                add([i*base, j*base])
    for code in range(16):
        add([1024.+code, 1024.+(code ^ 1)])
    for code in (8, 126, 7, 127, *range(256)):
        add([code, 255-code])
    alpha = rng.uniform(size=n)
    add(alpha*hi + (1-alpha)*lo)
    return tuple(seen.values())
