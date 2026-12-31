"""Reproducible regimes and inactive-storage perturbations."""
import numpy as np


LANES = (
    "normal", "student_t3", "student_t5", "outlier_40sigma",
    "subnormal_fp32", "subnormal_fp16", "extreme_logits", "exact_ties",
    "prime_shape", "high_pos_rope", "empty_partition", "stale_state_sentinel",
)
ALL_LANES = tuple(range(len(LANES)))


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
