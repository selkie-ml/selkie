"""Portable integer verification of ordered offers on a 48-bit probability grid."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from fractions import Fraction

import numpy as np


Q048_BITS = 48
Q048_SCALE = 1 << Q048_BITS
Q048_DITHER = 1 << 32
Q048_HAMILTON_THRESHOLD = 1 << 40
BPB_PER_NAT = 372.70415

_MASK32 = (1 << 32) - 1
_MASK64 = (1 << 64) - 1


def _uint(value, maximum=_MASK64):
    if (not isinstance(value, (int, np.integer))
            or isinstance(value, (bool, np.bool_, np.timedelta64, np.datetime64))
            or not 0 <= int(value) <= maximum):
        raise ValueError("Expected an unsigned integer in range")
    return int(value)


def _vector(values, maximum, *, allow_empty=False):
    """Convert before arithmetic so neither signed promotion nor wrapping is possible."""
    if isinstance(values, np.ndarray):
        if values.ndim != 1 or values.dtype.kind not in "iu":
            raise ValueError("Expected an integer vector")
        values = values.tolist()
    try:
        result = [_uint(v, maximum) for v in values]
    except TypeError as exc:
        raise ValueError("Expected an integer vector") from exc
    if not result and not allow_empty:
        raise ValueError("Empty vector")
    return result


def _law(counts):
    counts = _vector(counts, Q048_SCALE)
    if sum(counts) != Q048_SCALE:
        raise ValueError("Expected one unit of probability mass")
    return counts


def _product(a, b):
    """Return (high, low) using only 32-by-32 products and 64-bit additions."""
    ah, al = a >> 32, a & _MASK32
    bh, bl = b >> 32, b & _MASK32
    low = al * bl
    mid = ah * bl + (low >> 32)
    carry = al * bh + (mid & _MASK32)
    high = ah * bh + (mid >> 32) + (carry >> 32)
    return high, ((carry & _MASK32) << 32) | (low & _MASK32)


def q048_mul_high(a: int, b: int) -> int:
    """Upper half of an unsigned 64-by-64 product."""
    return _product(_uint(a), _uint(b))[0]


def q048_mod_threshold(n: int) -> int:
    """Size of the incomplete residue block for a bounded draw."""
    n = _uint(n, 16 * Q048_SCALE)
    if not n:
        raise ValueError("Expected a positive bound")
    return (1 << 64) % n


def q048_ordinal_below(raw_words: Iterable[int], total: int) -> tuple[int, int]:
    """Draw an unbiased ordinal from supplied words, reporting words consumed."""
    threshold = q048_mod_threshold(total)
    for used, word in enumerate(raw_words, 1):
        high, low = _product(_uint(word), int(total))
        if low >= threshold:
            return high, used
    raise ValueError("Exhausted raw words")


def quantize_q048(probs: Sequence[float] | np.ndarray) -> np.ndarray:
    """Publish a unit law, preserving every positive atom with at least one ticket.

    Saturated exchangeable tails (`max(x) > 1 - 2^-8` with equal positive tails)
    round tails toward zero so no tail atom exceeds its source mass, bounding
    total variation by `len(live) / (2 * 2^48)`.
    """
    x = np.asarray(probs, dtype=np.float64)
    if (x.ndim != 1 or not x.size or not np.isfinite(x).all()
            or x.min() < 0 or not x.max() > 0):
        raise ValueError("Expected finite nonnegative weights with positive sum")
    live = x > 0
    pivot = int(x.argmax())
    tails = live.copy()
    tails[pivot] = False
    equal_tails = not tails.any() or np.ptp(x[tails]) == 0
    with np.errstate(under="ignore", over="ignore"):
        if not np.isfinite(x.sum()):
            x = x / x.max()
        x = x / x.sum()
    tickets = x * Q048_SCALE
    floors = np.floor(tickets).astype(np.int64)
    counts = np.maximum(floors, live)
    left = Q048_SCALE - int(counts.sum())
    if left <= 0 or (x[pivot] > 1 - 2**-8 and equal_tails):
        counts[pivot] += left
    else:
        # Atoms already rounded up for support cannot win a second ticket.
        order = np.argsort(counts - tickets, kind="stable")
        counts[order[:left]] += 1
    if counts[pivot] <= 0:
        raise ValueError("Insufficient tickets to preserve support")
    return counts.astype(np.uint64)


def q048_encode_cdf(counts: Sequence[int] | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack internal exclusive endpoints, flagging a full unit before trailing zeros."""
    ends = np.cumsum(_law(counts), dtype=np.uint64)[:-1]
    return (ends >> 16).astype(np.uint32), ends.astype(np.uint16), ends == Q048_SCALE


def q048_decode_cdf(hi32: np.ndarray, lo16: np.ndarray, first_full: np.ndarray) -> np.ndarray:
    """Decode internal endpoints, restoring the otherwise unrepresentable 49th bit."""
    hi = _vector(hi32, _MASK32, allow_empty=True)
    lo = _vector(lo16, (1 << 16) - 1, allow_empty=True)
    full = np.asarray(first_full)
    if (full.shape != (len(hi),) or len(lo) != len(hi)
            or (full.size and full.dtype.kind != "b")):
        raise ValueError("Expected matching endpoint fields and boolean flags")
    ends = (np.asarray(hi, dtype=np.uint64) << 16) | np.asarray(lo, dtype=np.uint64)
    full = full.astype(bool, copy=False)
    if np.any(ends[full]):
        raise ValueError("Invalid full endpoint payload")
    ends[full] = Q048_SCALE
    if np.any(ends[:-1] > ends[1:]):
        raise ValueError("Decreasing endpoints")
    return ends


def q048_select(counts: Sequence[int] | np.ndarray, ordinal: int) -> int:
    """Index of the first exclusive endpoint strictly above the ordinal."""
    counts = _vector(counts, _MASK64)
    total = sum(counts)
    ordinal = _uint(ordinal)
    if total > _MASK64 or ordinal >= total:
        raise ValueError("Count overflow or ordinal out of range")
    ends = np.asarray(counts, dtype=np.uint64).cumsum()
    return int(ends.searchsorted(np.uint64(ordinal), side="right"))


def _apportion(weights, total, budget):
    """Hamilton allocation using wide integer products and stable remainder ties."""
    if budget == 0:
        return np.zeros(len(weights), dtype=np.uint64)
    if budget == total:
        return np.array(weights, dtype=np.uint64)
    parts = [divmod(w * budget, total) for w in weights]
    counts = [q for q, _ in parts]
    if budget > total:
        assert all(count or not weight for count, weight in zip(counts, weights))
    left = budget - sum(counts)
    if left:
        order = sorted(range(len(parts)), key=lambda i: (-parts[i][1], i))
        for i in order[:left]:
            counts[i] += 1
    return np.array(counts, dtype=np.uint64)


def _apportion_fractions(weights: Sequence[Fraction], budget: int) -> np.ndarray:
    """Exact Hamilton allocation of unit-sum rational weights onto an integer budget.

    Zero-weight entries always have zero floor and zero remainder, so zero-mass
    atoms can never receive a positive ticket.
    """
    if budget == 0:
        return np.zeros(len(weights), dtype=np.uint64)
    scaled = [w * budget for w in weights]
    counts = [int(x) for x in scaled]
    remainders = [x - c for x, c in zip(scaled, counts)]
    left = budget - sum(counts)
    if left:
        order = sorted(
            (i for i, r in enumerate(remainders) if r > 0),
            key=lambda i: (-remainders[i], i),
        )
        for i in order[:left]:
            counts[i] += 1
    return np.array(counts, dtype=np.uint64)


def q048_hamilton_renorm(excess: Sequence[int] | np.ndarray, total: int | None = None) -> np.ndarray:
    """Expand a positive sub-unit mass to one unit without losing support."""
    weights = _vector(excess, Q048_SCALE)
    s = sum(weights)
    if not 0 < s <= Q048_SCALE or (total is not None and _uint(total) != s):
        raise ValueError("Expected a positive sub-unit mass and matching total")
    return _apportion(weights, s, Q048_SCALE)


def q048_residual_split(r_counts: Sequence[int] | np.ndarray,
                        q_counts: Sequence[int] | np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
    """Return the positive difference, its mass and its normalized law."""
    r, q = _law(r_counts), _law(q_counts)
    excess = [max(a - b, 0) for a, b in zip(r, q, strict=True)]
    total = sum(excess)
    residual = _apportion(excess, total, Q048_SCALE) if total else np.zeros(len(r), np.uint64)
    return np.array(excess, dtype=np.uint64), total, residual


def q048_score_limits(probs: Sequence[float] | np.ndarray, q_counts: Sequence[int] | np.ndarray,
                      dither_word: int) -> np.ndarray:
    """Publish per-atom score classes, closing the entire row on insufficient slack.

    Matches the integer reference: non-pivot positive strict tails require
    `Q >= U + 8`, with classes 1/2 requiring `32(Q-8) >= 87U` and `2(Q-8) >= 15U`;
    zero-mass labels stay locked at 0 and the pivot receives class 2 iff all
    strict tails clear the slack check.
    """
    x = np.asarray(probs, dtype=np.float64)
    q = _vector(q_counts, Q048_SCALE)
    if (x.shape != (len(q),) or not np.isfinite(x).all()
            or x.min() < 0 or not x.max() > 0):
        raise ValueError("Expected matching finite nonnegative weights with positive sum")
    if _uint(dither_word) >= Q048_DITHER:
        return np.full(len(q), 2, dtype=np.uint8)
    with np.errstate(under="ignore", over="ignore"):
        if not np.isfinite(x.sum()):
            x = x / x.max()
        x = x / x.sum()
    pivot = int(x.argmax())
    peak = x[pivot]
    limits = np.zeros(len(q), dtype=np.uint8)
    labels = np.flatnonzero((x > 0) & (x < peak))
    for i in labels:
        upper = int(x[i] * Q048_SCALE) + 1
        room = q[i] - 8
        if room < upper:
            return np.zeros(len(q), dtype=np.uint8)
        limits[i] = int(32 * room >= 87 * upper) + int(2 * room >= 15 * upper)
    limits[pivot] = 2
    return limits


def _q048_exact_offer_state(
    tokens: Sequence[int], target_q048: Sequence[int] | np.ndarray,
    offer_laws_q048: Sequence[tuple[Sequence[int], Sequence[int]]],
) -> tuple[list[int], list[Fraction], Fraction, list[Fraction]]:
    """Exact integer-rational recursion over Q0.48 inputs (zero FP64, zero support leaks)."""
    target = _law(target_q048)
    vocab = len(target)
    r = [Fraction(c, Q048_SCALE) for c in target]
    miss = Fraction(1)
    seen = set()
    canon_tokens: list[int] = []
    masses: list[Fraction] = []
    for token, (ids, q_counts) in zip(tokens, offer_laws_q048, strict=True):
        token = _uint(token, vocab - 1)
        ids = _vector(ids, vocab - 1)
        q_counts = _law(q_counts)
        if len(ids) != len(q_counts) or len(set(ids)) != len(ids):
            raise ValueError("Expected distinct proposal IDs with matching counts")
        support = {i for i, count in zip(ids, q_counts) if count}
        if token not in support or seen.intersection(support):
            raise ValueError("Draw outside support or repeated sibling")
        seen.add(token)
        canon_tokens.append(token)
        if not miss:
            masses.append(Fraction(0))
            continue
        q_map = {i: Fraction(count, Q048_SCALE) for i, count in zip(ids, q_counts) if count}
        q_tok = q_map[token]
        rate = min(Fraction(1), r[token] / q_tok)
        masses.append(miss * rate)
        miss *= Fraction(1) - rate
        rest = [max(r[i] - q_map.get(i, Fraction(0)), Fraction(0)) for i in range(vocab)]
        d = sum(rest)
        if d:
            r = [x / d for x in rest]
        else:
            r = [Fraction(0)] * vocab
    final_residual = r if miss else [Fraction(0)] * vocab
    return canon_tokens, masses, miss, final_residual


def q048_offer_masses(
    tokens: Sequence[int], target_q048: Sequence[int] | np.ndarray,
    offer_laws_q048: Sequence[tuple[Sequence[int], Sequence[int]]],
) -> tuple[np.ndarray, int, np.ndarray]:
    """Compute realized Q0.48 acceptance masses, miss mass, and conditional residual.

    Uses exact integer-rational intermediate steps so support-destroying
    truncation can never accept a zero-target-mass token or produce a zero
    denominator on a positive-miss residual.
    """
    _, masses_exact, miss_exact, residual_exact = _q048_exact_offer_state(
        tokens, target_q048, offer_laws_q048)
    packed = _apportion_fractions([*masses_exact, miss_exact], Q048_SCALE)
    masses_q048 = packed[:-1]
    miss_q048 = int(packed[-1])
    residual_q048 = (_apportion_fractions(residual_exact, Q048_SCALE)
                     if miss_q048 else np.zeros(len(residual_exact), dtype=np.uint64))
    return masses_q048, miss_q048, residual_q048


def q048_sample_verify(
    tokens: Sequence[int], target_q048: Sequence[int] | np.ndarray,
    offer_laws_q048: Sequence[tuple[Sequence[int], Sequence[int]]], raw_words: Iterable[int],
) -> tuple[int, int]:
    """Draw exact acceptance and positive-excess masses in vocabulary order.

    Each conditional Bernoulli compares a uniform binary fraction to a rational
    endpoint. Refine it only when a boundary falls inside the current word
    interval. This preserves the single-word mapping for grid-aligned laws.
    """
    canon_tokens, masses_exact, miss_exact, residual_exact = _q048_exact_offer_state(
        tokens, target_q048, offer_laws_q048)
    accepts = dict(zip(canon_tokens, masses_exact))
    words = iter(raw_words)
    prefix = used = 0
    endpoint = Fraction(0)
    for token, excess in enumerate(residual_exact):
        # On a miss every rejected token has zero positive excess.
        mass = accepts.get(token, miss_exact * excess)
        if not mass:
            continue
        endpoint += mass
        while True:
            # The draw lies in [prefix, prefix+1) / 2**(64*used).
            if used:
                boundary = endpoint.numerator << (64 * used)
                if (prefix + 1) * endpoint.denominator <= boundary:
                    return token, used
                if prefix * endpoint.denominator >= boundary:
                    break
            try:
                prefix = (prefix << 64) | _uint(next(words))
            except StopIteration:
                raise ValueError("Exhausted raw words") from None
            used += 1
    raise AssertionError("incomplete offer law")
