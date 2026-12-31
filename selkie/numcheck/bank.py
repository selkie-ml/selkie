"""Reproducible regimes and inactive-storage perturbations."""
from collections.abc import Mapping
from dataclasses import dataclass
from math import fsum, isfinite

import numpy as np

from selkie.numeric import FPEnv, validate_env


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
