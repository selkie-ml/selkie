"""Offline selection of contiguous buckets for one ordered shape dimension."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True, slots=True)
class BucketPlan:
    """Each bucket serves through the corresponding inclusive, zero-based cut.

    The RCB flag checks the eight-lane bound only. A recommendation does not
    establish that a particular replay shape has been compiled.
    """

    buckets: tuple[int, ...]
    cuts: tuple[int, ...]
    cost: float
    rcb_safe: bool

    def __post_init__(self):
        if (type(self.buckets) is not tuple or type(self.cuts) is not tuple
                or not self.buckets or len(self.buckets) != len(self.cuts)):
            raise ValueError("expected one cut per bucket")
        prev_bucket, prev_cut = 0, -1
        for bucket, cut in zip(self.buckets, self.cuts):
            if (type(bucket) is not int or type(cut) is not int or cut <= prev_cut
                    or bucket - prev_bucket < cut - prev_cut):
                raise ValueError("cuts must index strictly increasing positive integer shapes")
            prev_bucket, prev_cut = bucket, cut
        if type(self.cost) not in (int, float) or not isfinite(self.cost) or self.cost < 0:
            raise ValueError("invalid bucket cost")
        if self.rcb_safe is not (self.buckets[-1] <= 8):
            raise ValueError("inconsistent RCB lane bound")


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _cost_array(value, name, shape, *, scalar=False):
    data = np.asarray(value)
    if data.dtype.kind not in "iuf" or (data.shape != shape and not (scalar and data.ndim == 0)):
        raise ValueError(f"invalid {name} shape or type")
    data = data.astype(np.float64, copy=False)
    if not np.isfinite(data).all() or (data < 0).any():
        raise ValueError(f"{name} must be finite and nonnegative")
    return data


def _left_exits(moves):
    """Two-dimensional prefixes of directed exits to the left of [i, b]."""
    # First sum destinations < i for each source. Mask sources < i before
    # summing down to b, so large internal transfers never need subtracting.
    left = np.zeros_like(moves)
    left[:, 1:] = moves[:, :-1].cumsum(axis=1)
    return np.tril(left).cumsum(axis=0)


def select_buckets(domain, p, latency, fixed, transitions, switch_cost, k, *,
                   exact_k=False, max_bucket=None, rcb_lane_cap=None) -> BucketPlan:
    """Minimize fixed, weighted service and directed switch costs in O(k n²).

    The sorted positive integer domain gives candidate shapes. Supply p as a
    1D vector of weights, one per shape, with no normalization required.
    latency[b, l] prices serving index l <= b at bucket b. fixed is a scalar
    or one charge per candidate. transitions[l, r] is the mass moving from
    index l to r, charged once if they end up in different buckets.

    At most k buckets are used unless exact_k is set. Ties favor fewer buckets,
    then the earliest start of the last interval, recursively.
    """
    try:
        shapes = tuple(_positive_int(v, "domain entry") for v in domain)
    except TypeError as exc:
        raise ValueError("expected a sequence of shapes") from exc
    n = len(shapes)
    if not n or any(a >= b for a, b in zip(shapes, shapes[1:])):
        raise ValueError("domain must be nonempty and strictly increasing")
    for name, cap in (("max_bucket", max_bucket), ("rcb_lane_cap", rcb_lane_cap)):
        if cap is not None and shapes[-1] > _positive_int(cap, name):
            raise ValueError(f"domain exceeds {name}")
    k = _positive_int(k, "k")
    if type(exact_k) is not bool or (exact_k and k > n):
        raise ValueError("invalid exact_k or infeasible bucket count")
    weights = _cost_array(p, "p", (n,))
    prices = _cost_array(latency, "latency", (n, n))
    setup = _cost_array(fixed, "fixed", (n,), scalar=True)
    moves = _cost_array(transitions, "transitions", (n, n))
    switch = _cost_array(switch_cost, "switch_cost", ())

    # Row b, column i represents the interval [i, b]. Reverse prefixes
    # starting at b include only the serviceable triangle of the price table.
    service = np.tril(prices * weights)[:, ::-1].cumsum(axis=1)[:, ::-1]
    # Reversing the domain swaps the two interval endpoints and turns
    # rightward exits into leftward ones without reversing any transition.
    outgoing = _left_exits(moves) + _left_exits(moves[::-1, ::-1])[::-1, ::-1].T
    costs = service + setup.reshape(-1, 1) + switch * outgoing
    indices = np.arange(n)
    costs[indices[:, None] < indices] = np.inf

    # previous[i] is the optimum for the first i shapes with one fewer bucket.
    previous = np.full(n + 1, np.inf)
    previous[0] = 0.
    starts, totals = [], []
    for _ in range(min(k, n)):
        candidates = costs + previous[:-1]
        start = candidates.argmin(axis=1)
        starts.append(start)
        previous[1:] = candidates[indices, start]
        previous[0] = np.inf
        totals.append(previous[n])

    count = k if exact_k else int(np.argmin(totals)) + 1
    end = n
    cuts = []
    for start in reversed(starts[:count]):
        cuts.append(end - 1)
        end = int(start[end - 1])
    cuts = tuple(reversed(cuts))
    buckets = tuple(shapes[index] for index in cuts)
    return BucketPlan(buckets, cuts, float(totals[count - 1]), buckets[-1] <= 8)
