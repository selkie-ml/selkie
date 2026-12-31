"""Exact sibling couplings and verification with deferred subtrees."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np

from .types import (CandidateTree, DecodeMode, Decision, OfferLaw, SamplingConfig,
                    WipeReceipt, validate_tree)
from .verifier import gumbel_field, target_nucleus


@dataclass(frozen=True)
class PendingSubtreeContinuation:
    subtree_root: int
    subtree_tree: CandidateTree
    pending_token: int
    remaining_tokens: int | None


def _fraction_law(values):
    try:
        law = tuple(Fraction(int(x) if isinstance(x, np.integer) else x) for x in values)
    except (TypeError, OverflowError) as exc:
        raise ValueError("Invalid rational distribution") from exc
    if not law or min(law) < 0 or sum(law) != 1:
        raise ValueError("Expected a nonnegative unit distribution")
    return law


def _exact_from_fp64(arr: np.ndarray) -> tuple[Fraction, ...]:
    """Convert a validated FP64 unit vector to an exact rational unit distribution."""
    raw = [Fraction(float(x)) for x in arr.tolist()]
    total = sum(raw)
    if total <= 0:
        raise ValueError("Expected a nonnegative unit distribution")
    return tuple(x / total for x in raw)


def residual_sibling_step_exact(
    r: Sequence[Fraction], q: Sequence[Fraction],
) -> tuple[tuple[Fraction, ...], Fraction, tuple[Fraction, ...]]:
    """Integrate one proposal. The rejection mass averages over *all* draws."""
    r, q = _fraction_law(r), _fraction_law(q)
    if len(r) != len(q):
        raise ValueError("Target and proposal must have the same vocabulary")
    rates = tuple(min(x, y) / y if y else Fraction() for x, y in zip(r, q))
    rest = tuple(max(x - y, Fraction()) for x, y in zip(r, q))
    d = sum(rest)
    return rates, d, tuple(x / d for x in rest) if d else rest


def _fp64_law(values):
    q = np.asarray(values, dtype=np.float64)
    if (q.ndim != 1 or not q.size or not np.isfinite(q).all() or q.min() < 0
            or abs(math.fsum(q.tolist()) - 1.) >= 1e-12):
        raise ValueError("Expected a nonnegative unit distribution")
    return q


def _index(value):
    if (isinstance(value, (bool, np.bool_, np.timedelta64, np.datetime64))
            or not isinstance(value, (int, np.integer))):
        raise ValueError("Expected an integer index")
    return int(value)


def _ordered_offers(tokens, laws, size, convert):
    """Validate even unreachable offers. A zero entry may remain in a masked law."""
    seen = set()
    for token, law in zip(tokens, laws, strict=True):
        token = _index(token)
        if isinstance(law, OfferLaw):
            ids, probs = law.ids, law.probs
            if law.kind not in ("categorical", "dirac") or (law.kind == "dirac" and len(ids) != 1):
                raise ValueError("Invalid offer kind")
        else:
            ids, probs = law
        ids = tuple(map(_index, ids))
        probs = convert(probs)
        if (len(ids) != len(probs) or len(set(ids)) != len(ids)
                or min(ids) < 0 or max(ids) >= size):
            raise ValueError("Invalid offer support")
        support = {i for i, q in zip(ids, probs) if q > 0}
        if token not in support or seen.intersection(support):
            raise ValueError("Draw outside support or previously drawn sibling still available")
        seen.add(token)
        yield token, ids, probs


def residual_sibling_coupling_exact(
    tokens: Sequence[int], p: Sequence[Fraction],
    laws: Sequence[tuple[Sequence[int], Sequence[Fraction]]],
) -> tuple[tuple[Fraction, ...], Fraction, tuple[Fraction, ...]]:
    """Return acceptance masses and the miss distribution given the observed draws."""
    r = _fraction_law(p)
    masses, miss = [], Fraction(1)
    for token, ids, probs in _ordered_offers(tokens, laws, len(r), _fraction_law):
        if not miss:
            masses.append(Fraction())
            continue
        q = [Fraction()] * len(r)
        for i, prob in zip(ids, probs):
            q[i] = prob
        rates, d, r = residual_sibling_step_exact(r, q)
        rate = rates[token]
        masses.append(miss * rate)
        miss *= 1 - rate
    return tuple(masses), miss, r if miss else (Fraction(),) * len(r)


def _sample_compensated_cdf(ids: np.ndarray, probs: np.ndarray, u: float) -> int:
    """Two-level Shewchuk-compensated CDF selection (TVD <= ~1e-16 even for V=248,320)."""
    n = len(ids)
    if n == 1:
        return int(ids[0])
    block = 256
    block_sums = [math.fsum(probs[i:i + block].tolist()) for i in range(0, n, block)]
    total = math.fsum(block_sums)
    target = u * total
    acc = 0.0
    comp = 0.0
    chosen_block = len(block_sums) - 1
    for b_idx, bs in enumerate(block_sums):
        # Neumaier compensated prefix sum across blocks.
        t = acc + bs
        if abs(acc) >= abs(bs):
            comp += (acc - t) + bs
        else:
            comp += (bs - t) + acc
        acc = t
        if acc + comp > target:
            chosen_block = b_idx
            # Rewind to exact start of chosen_block using fsum for zero drift.
            acc = math.fsum(block_sums[:b_idx])
            comp = 0.0
            break
    else:
        return int(ids[-1])
    start = chosen_block * block
    end = min(start + block, n)
    for idx in range(start, end):
        val = float(probs[idx])
        t = acc + val
        if abs(acc) >= abs(val):
            comp += (acc - t) + val
        else:
            comp += (val - t) + acc
        acc = t
        if acc + comp > target:
            return int(ids[idx])
    return int(ids[end - 1])


def residual_sibling_coupling_fp64(
    tokens: Sequence[int], p: Sequence[float] | np.ndarray,
    laws: Sequence[OfferLaw | tuple[Sequence[int], Sequence[float]]],
) -> tuple[np.ndarray, float, np.ndarray, float, float]:
    """Audit each integrated step separately from its realized conditional mass.

    When intermediate residual subtraction becomes ill-conditioned (`d < 1e-4`
    or zero-mass denominator collapse), replays from the exact rational
    representation of the FP64 inputs so conditional TVD stays <= 1e-15.
    """
    p_arr = _fp64_law(p)
    r = p_arr.copy()
    parsed = list(_ordered_offers(tokens, laws, len(r), _fp64_law))
    masses, miss = [], 1.0
    error, kl = abs(math.fsum(r.tolist()) - 1.0), 0.0
    ill_conditioned = False
    for token, ids, probs in parsed:
        if not miss:
            masses.append(0.0)
            continue
        q = np.zeros_like(r)
        q[list(ids)] = probs
        rates = np.divide(np.minimum(r, q), q, out=np.zeros_like(q), where=q > 0)
        rest = np.maximum(r - q, 0.0)
        d = math.fsum(rest.tolist())
        # Detect catastrophic cancellation or numerically collapsed residuals.
        if d < 1e-4:
            ill_conditioned = True
            break
        rest /= d
        integrated = q * rates + d * rest
        error = max(
            error,
            float(np.abs(integrated - r).max()),
            abs(math.fsum(integrated.tolist()) - 1.0),
        )
        live = r > 0
        if (integrated[live] <= 0).any():
            ill_conditioned = True
            break
        divergence = float(r[live] @ np.log(r[live] / integrated[live])) * 372.70415
        if not math.isfinite(divergence) or divergence > 1e-12 or error >= 1e-12:
            ill_conditioned = True
            break
        if divergence > 8 * np.finfo(np.float64).eps * 372.70415:
            kl = max(kl, divergence)
        rate = float(rates[token])
        masses.append(miss * rate)
        miss *= 1.0 - rate
        r = rest

    if ill_conditioned:
        exact_p = _exact_from_fp64(p_arr)
        exact_laws = [(ids, _exact_from_fp64(probs)) for _, ids, probs in parsed]
        exact_tokens = [tok for tok, _, _ in parsed]
        exact_masses, exact_miss, exact_res = residual_sibling_coupling_exact(
            exact_tokens, exact_p, exact_laws)
        masses_arr = np.array([float(m) for m in exact_masses], dtype=np.float64)
        miss_f = float(exact_miss)
        res_arr = np.array([float(x) for x in exact_res], dtype=np.float64) if exact_miss else np.zeros_like(p_arr)
        # Re-normalize residual gently only if float rounding drifted sum(res_arr) from 1.
        if miss_f > 0.0:
            res_sum = math.fsum(res_arr.tolist())
            if res_sum > 0.0:
                res_arr /= res_sum
        err = abs(math.fsum(masses_arr.tolist()) + miss_f - 1.0)
        if err >= 1e-12:
            raise ArithmeticError("Exact replay conditional masses do not sum to one")
        return masses_arr, miss_f, res_arr, err, 0.0

    error = max(error, abs(math.fsum(masses) + miss - 1.0))
    if error >= 1e-12:
        raise ArithmeticError("Conditional sibling masses do not sum to one")
    return np.asarray(masses, dtype=np.float64), miss, r if miss else np.zeros_like(r), error, kl


def enumerate_exact_coupling_marginal(
    p: Sequence[Fraction], q0: Sequence[Fraction], depth: int, prune_mask: Sequence[bool] | int,
) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...]]:
    """Enumerate ordered draws without replacement. Bit i prunes offer i (LSB first).

    A miss always stops. Exhausting proposal support ends the offer sequence.
    """
    p, q0 = _fraction_law(p), _fraction_law(q0)
    depth = _index(depth)
    if depth < 0 or len(p) != len(q0):
        raise ValueError("Invalid depth or mismatched vocabulary")
    if isinstance(prune_mask, (int, np.integer)):
        if isinstance(prune_mask, (bool, np.bool_)):
            raise ValueError("Expected an integer bitmask or sequence of prune bits")
        mask = int(prune_mask)
        if mask < 0 or mask >> depth:
            raise ValueError("Prune mask outside offer depth")
        prune_mask = tuple((mask >> i) & 1 for i in range(depth))
    else:
        prune_mask = tuple(prune_mask)
        if len(prune_mask) != depth or any(bit not in (0, 1) for bit in prune_mask):
            raise ValueError("Expected one prune bit per offer")
    stopped, continued = [Fraction()] * len(p), [Fraction()] * len(p)

    def visit(r, available, i, reach):
        total = sum(available)
        if i == depth or not total:
            for y, prob in enumerate(r):
                stopped[y] += reach * prob
            return
        q = tuple(x / total for x in available)
        rates, d, rest = residual_sibling_step_exact(r, q)
        bucket = stopped if prune_mask[i] else continued
        for y, prob in enumerate(q):
            if not prob:
                continue
            weight = reach * prob
            bucket[y] += weight * rates[y]
            if d and rates[y] < 1:
                masked = available[:y] + (Fraction(),) + available[y + 1:]
                visit(rest, masked, i + 1, weight * (1 - rates[y]))

    visit(p, q0, 0, Fraction(1))
    return tuple(stopped), tuple(continued)


def extract_pending_subtree(tree: CandidateTree, new_root: int) -> CandidateTree:
    """Rebase paths and parents without drawing again or reordering siblings."""
    new_root = _index(new_root)
    if not 0 <= new_root < len(tree.tokens):
        raise ValueError("Missing subtree root")
    paths = tree.paths
    prefix = paths[new_root]
    nodes = [i for i, path in enumerate(paths) if path[:len(prefix)] == prefix]
    indices = {old: new for new, old in enumerate(nodes)}
    laws = {paths[i][len(prefix):]: list(tree.laws[paths[i]])
            for i in nodes if paths[i] in tree.laws}
    return CandidateTree(
        tokens=tuple(tree.tokens[i] for i in nodes),
        parents=(-1, *(indices[tree.parents[i]] for i in nodes[1:])),
        laws=laws, width=len(nodes), route=tree.route, forecast_el=1.0,
        source_tags=tuple(tree.source_tags[i] for i in nodes) if tree.source_tags else (),
    )


def verify_pruned_tree_exact(
    tree: CandidateTree, target_logits_by_node: Mapping[int, np.ndarray | int] | np.ndarray,
    retained_nodes: Iterable[int], sampling: SamplingConfig, abs_pos: int,
    rng: np.random.Generator | None, *, max_tokens: int | None = None, vocab_size: int | None = None,
) -> tuple[Decision, PendingSubtreeContinuation | None]:
    """Verify retained rows, deferring a pruned match with its original descendants."""
    if max_tokens is not None and _index(max_tokens) < 1:
        raise ValueError("Expected a positive output budget")
    if any(isinstance(t, (bool, np.bool_)) for t in tree.tokens) or any(
            isinstance(p, (bool, np.bool_)) for p in tree.parents):
        raise ValueError("Boolean token or parent IDs are invalid")
    if tree.tokens and tree.tokens[0] in sampling.terminal_ids:
        raise ValueError("Cannot verify a tree whose root is already terminal")
    nodes = tuple(map(_index, retained_nodes))
    retained = set(nodes)
    n = len(tree.tokens)
    if (len(retained) != len(nodes) or 0 not in retained or min(retained) < 0
            or max(retained) >= n or len(tree.parents) != n
            or any(tree.parents[i] not in retained for i in retained if i)):
        raise ValueError("Expected distinct ancestor-closed nodes including the root")
    if isinstance(target_logits_by_node, Mapping):
        if not retained.issubset(target_logits_by_node):
            raise ValueError("Missing retained target rows")
    elif len(target_logits_by_node) != n:
        raise ValueError("Expected a full target array or mapping by original node")
    rows = np.asarray([target_logits_by_node[i] for i in nodes])
    if rows.ndim == 1 and sampling.mode == DecodeMode.GREEDY and rows.dtype.kind in "iu":
        if rows.min() < 0 or (vocab_size is not None and rows.max() >= vocab_size):
            raise ValueError("Argmax IDs outside target vocabulary")
        if vocab_size is None:
            vocab_size = 1 + max(tree.tokens)
    elif rows.ndim == 2:
        if vocab_size is None:
            vocab_size = rows.shape[1]
        if not vocab_size or rows.shape[1] != vocab_size or not np.isfinite(rows).all():
            raise ValueError("Expected finite target logits over the full vocabulary")
    else:
        raise ValueError("Expected target logits or greedy argmax IDs")
    validate_tree(tree, vocab_size, sampling.terminal_ids)
    row_for = dict(zip(nodes, rows))
    # Every realized edge participates in the law, even with no target row.
    children = [{} for _ in tree.tokens]
    for i in range(1, n):
        children[tree.parents[i]][tree.tokens[i]] = i
    path, emitted = [0], []
    error = kl = 0.0
    while True:
        row, edges = row_for[path[-1]], children[path[-1]]
        if sampling.mode == DecodeMode.GREEDY:
            token = int(row if rows.ndim == 1 else np.argmax(row))
        else:
            p = target_nucleus(row, sampling.temperature, sampling.top_p)
            if sampling.mode == DecodeMode.COUPLED:
                ids = np.flatnonzero(p)
                noise = gumbel_field(sampling.seed, abs_pos + len(emitted), ids)
                token = int(ids[np.argmax(np.log(p[ids]) + noise)])
            else:
                if rng is None:
                    raise ValueError("Rejection verification requires a target RNG")
                masses, miss, rest, err, div = residual_sibling_coupling_fp64(
                    tuple(edges), p, tree.laws.get(tuple(emitted), ()))
                error, kl = max(error, err), max(kl, div)
                distribution = miss * rest
                distribution[list(edges)] += masses
                ids = np.flatnonzero(distribution)
                token = _sample_compensated_cdf(ids, distribution[ids], rng.random())
        emitted.append(token)
        terminal = token in sampling.terminal_ids
        child = edges.get(token)
        remaining = None if max_tokens is None else max_tokens - len(emitted)
        pending = None
        if not terminal and remaining != 0 and child is not None:
            if child in retained:
                path.append(child)
                continue
            pending = PendingSubtreeContinuation(
                child, extract_pending_subtree(tree, child), token, remaining)
        return Decision(tuple(path), tuple(emitted), token, terminal, len(path) - 1,
                        error, kl), pending


def _bounded_index(value, size):
    value = _index(value)
    if not 0 <= value < size:
        raise ValueError("Journal index out of range")
    return value


def _validate_split_journal_layout(layout: SplitJournalLayout) -> None:
    """Independently re-derive and check every invariant on a SplitJournalLayout."""
    if type(layout) is not SplitJournalLayout:
        raise ValueError("Expected a SplitJournalLayout")
    for field_name in ("num_visits", "cut_visit", "early_cap", "late_cap"):
        val = getattr(layout, field_name)
        if type(val) is not int:
            raise ValueError(f"Expected integer {field_name}")
    for seq_name in ("orig_rows", "new_rows", "compact_parents", "compact_streams",
                     "compact_depths", "ancestry", "conv_lag3"):
        if type(getattr(layout, seq_name)) is not tuple:
            raise ValueError(f"Expected tuple for {seq_name}")
    m = len(layout.orig_rows)
    orig_n = len(layout.new_rows)
    if (layout.num_visits <= 0 or not 0 <= layout.cut_visit <= layout.num_visits
            or m <= 0 or orig_n < m or layout.early_cap < orig_n or layout.late_cap < m):
        raise ValueError("Invalid split-journal dimensions or capacities")
    if (len(layout.compact_parents) != m or len(layout.compact_streams) != m
            or len(layout.compact_depths) != m or len(layout.ancestry) != m
            or len(layout.conv_lag3) != m):
        raise ValueError("Mismatched compact layout lengths")
    # Bijection between compact rows j in [0, m) and orig_rows[j] in [0, orig_n).
    seen_orig = set()
    for j, orig_row in enumerate(layout.orig_rows):
        if type(orig_row) is not int or not 0 <= orig_row < orig_n or orig_row in seen_orig:
            raise ValueError("Invalid or duplicate orig_rows entry")
        seen_orig.add(orig_row)
        if layout.new_rows[orig_row] != j:
            raise ValueError("orig_rows and new_rows inverse mismatch")
    for phys_row, mapped in enumerate(layout.new_rows):
        if type(mapped) is not int:
            raise ValueError("Invalid new_rows type")
        if phys_row in seen_orig:
            if not 0 <= mapped < m or layout.orig_rows[mapped] != phys_row:
                raise ValueError("new_rows inverse mismatch")
        elif mapped != -1:
            raise ValueError("Pruned physical row must map to -1")
    # Verify topological parents, same-stream ancestry, depths, and conv_lag3.
    rebuilt_ancestry = []
    for j in range(m):
        p = layout.compact_parents[j]
        s = layout.compact_streams[j]
        if type(p) is not int or type(s) is not int or s < 0:
            raise ValueError("Invalid compact parent or stream ID")
        if p == -1:
            anc = (j,)
        else:
            if not 0 <= p < j or layout.compact_streams[p] != s:
                raise ValueError("Invalid parent order or cross-stream parent")
            anc = rebuilt_ancestry[p] + (j,)
        rebuilt_ancestry.append(anc)
        if layout.ancestry[j] != anc or layout.compact_depths[j] != len(anc) - 1:
            raise ValueError("Inconsistent ancestry or compact depth")
        expected_lag3 = ((-1,) * 3 + anc[:-1])[-3:]
        if layout.conv_lag3[j] != expected_lag3:
            raise ValueError("Inconsistent conv_lag3")


@dataclass(frozen=True)
class SplitJournalLayout:
    """A compact forest with addressing for both phases of verification."""
    num_visits: int
    cut_visit: int
    early_cap: int
    late_cap: int
    orig_rows: tuple[int, ...]
    new_rows: tuple[int, ...]
    compact_parents: tuple[int, ...]
    compact_streams: tuple[int, ...]
    compact_depths: tuple[int, ...]
    ancestry: tuple[tuple[int, ...], ...]
    conv_lag3: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        _validate_split_journal_layout(self)

    @property
    def early_records(self) -> int:
        return self.cut_visit * self.early_cap

    @property
    def late_records(self) -> int:
        return (self.num_visits - self.cut_visit) * self.late_cap

    @property
    def total_records(self) -> int:
        return self.early_records + self.late_records

    def index(self, visit: int, compact_row: int) -> int:
        v = _bounded_index(visit, self.num_visits)
        j = _bounded_index(compact_row, len(self.orig_rows))
        if v < self.cut_visit:
            return v * self.early_cap + self.orig_rows[j]
        return self.early_records + (v - self.cut_visit) * self.late_cap + j

    def ring_slot(self, base_pos: int, compact_row: int, prefix_len: int, window_size: int) -> int:
        j = _bounded_index(compact_row, len(self.orig_rows))
        base, prefix, window = map(_index, (base_pos, prefix_len, window_size))
        offset = base + self.compact_depths[j] - prefix
        if window <= 0 or min(base, prefix, offset) < 0:
            raise ValueError("Invalid position, prefix or ring size")
        return offset % window


def build_split_journal_layout(
    parents: Sequence[int], streams: Sequence[int], original_order: Sequence[int],
    live_mask: Sequence[bool] | int, *, num_visits: int = 48, cut_visit: int = 18,
    early_cap: int | None = None, late_cap: int | None = None,
) -> SplitJournalLayout:
    """Keep rows in logical order while retaining the original physical addresses."""
    parents, streams, order = (tuple(map(_index, seq)) for seq in (parents, streams, original_order))
    n = len(parents)
    if not n or len(streams) != n or min(streams) < 0 or sorted(order) != list(range(n)):
        raise ValueError("Expected a nonempty forest and a physical-to-logical permutation")
    if isinstance(live_mask, (int, np.integer, np.bool_)):
        bits = _bounded_index(live_mask, 1 << n)
        live = tuple(bool(bits & (1 << i)) for i in range(n))
    else:
        live = tuple(live_mask)
        if len(live) != n or not all(isinstance(x, (bool, np.bool_)) for x in live):
            raise ValueError("Expected one boolean per logical row")
    visits, cut = _index(num_visits), _index(cut_visit)
    early = n if early_cap is None else _index(early_cap)
    late = int(sum(live)) if late_cap is None else _index(late_cap)
    if visits <= 0 or not 0 <= cut <= visits or early < n or late < sum(live):
        raise ValueError("Invalid visit split or insufficient row capacity")

    dense = {}
    compact_parents, compact_streams, ancestry = [], [], []
    for i, p in enumerate(parents):
        if p == -1:
            if not live[i]:
                raise ValueError("A root cannot be pruned")
        elif not 0 <= p < i or streams[p] != streams[i]:
            raise ValueError("Expected a preceding parent in the same stream")
        elif live[i] and not live[p]:
            raise ValueError("Live rows must retain all ancestors")
        if live[i]:
            j = dense[i] = len(dense)
            parent = dense.get(p, -1)
            compact_parents.append(parent)
            compact_streams.append(streams[i])
            ancestry.append((ancestry[parent] if parent >= 0 else ()) + (j,))

    physical = {logical: row for row, logical in enumerate(order)}
    return SplitJournalLayout(
        visits, cut, early, late, tuple(physical[i] for i in dense),
        tuple(dense.get(i, -1) for i in order), tuple(compact_parents), tuple(compact_streams),
        tuple(len(path) - 1 for path in ancestry), tuple(ancestry),
        tuple(((-1,) * 3 + path[:-1])[-3:] for path in ancestry),
    )


class SplitJournalTransaction:
    """Stage visits and commit one fully validated ancestor path per stream."""

    def __init__(self, layout: SplitJournalLayout, kv_dim: int, raw_dim: int, window_size: int,
                 *, num_streams: int | None = None):
        _validate_split_journal_layout(layout)
        kv_dim, raw_dim, window_size = map(_index, (kv_dim, raw_dim, window_size))
        required = max(layout.compact_streams) + 1
        streams = required if num_streams is None else _index(num_streams)
        if min(kv_dim, raw_dim, window_size) <= 0 or streams < required:
            raise ValueError("Invalid record sizes or insufficient stream capacity")
        self.layout = layout
        self._kv_dim = kv_dim
        self._raw_dim = raw_dim
        self._window_size = window_size
        self._num_streams = streams
        # Private writable staging buffers; public properties expose read-only views
        # so callers can audit wiping through aliases without breaking cleanup.
        self._kv_stage = np.zeros((layout.total_records, kv_dim), dtype=np.float64)
        self._raw_stage = np.zeros((layout.total_records, raw_dim), dtype=np.float64)
        self._written_early = np.zeros(layout.early_records, dtype=bool)
        self._written_late = np.zeros(layout.late_records, dtype=bool)
        self.committed_kv = np.zeros((streams, layout.num_visits, window_size, kv_dim), dtype=np.float64)
        self.committed_hist3 = np.zeros((streams, layout.num_visits, 3, raw_dim), dtype=np.float64)
        self.committed_pos = np.zeros(streams, dtype=np.int64)
        self._committed = set()
        self._closed = False
        self._quarantined = False
        self._in_op = False

    @property
    def kv_stage(self) -> np.ndarray:
        view = self._kv_stage.view()
        view.flags.writeable = False
        return view

    @property
    def raw_stage(self) -> np.ndarray:
        view = self._raw_stage.view()
        view.flags.writeable = False
        return view

    @property
    def written_early(self) -> np.ndarray:
        view = self._written_early.view()
        view.flags.writeable = False
        return view

    @property
    def written_late(self) -> np.ndarray:
        view = self._written_late.view()
        view.flags.writeable = False
        return view

    def _check_open(self):
        if self._quarantined:
            raise RuntimeError("Journal transaction is quarantined")
        if self._closed:
            raise RuntimeError("Journal transaction is closed")

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *exc):
        self.wipe()

    def _write(self, index, compact_row, kv, raw):
        if self._in_op:
            raise RuntimeError("Reentrant journal operation is forbidden")
        self._check_open()
        self._in_op = True
        try:
            # Snapshot user inputs first so re-entrant __array__ hooks cannot
            # mutate lifecycle state after the open check.
            kv_arr = np.array(kv, dtype=np.float64, copy=True)
            raw_arr = np.array(raw, dtype=np.float64, copy=True)
            self._check_open()
            if compact_row >= 0 and self.layout.compact_streams[compact_row] in self._committed:
                raise ValueError("Stream already committed")
            if (kv_arr.shape != self._kv_stage.shape[1:] or raw_arr.shape != self._raw_stage.shape[1:]
                    or not np.isfinite(kv_arr).all() or not np.isfinite(raw_arr).all()):
                raise ValueError("Expected finite vectors matching the journal dimensions")
            if not (self._kv_stage.flags.writeable and self._raw_stage.flags.writeable
                    and self._written_early.flags.writeable and self._written_late.flags.writeable):
                self._quarantined = True
                raise RuntimeError("Internal staging buffer became read-only")
            self._kv_stage[index] = kv_arr
            self._raw_stage[index] = raw_arr
            if index < self.layout.early_records:
                self._written_early[index] = True
            else:
                self._written_late[index - self.layout.early_records] = True
        finally:
            self._in_op = False

    def write_early(self, visit: int, orig_row: int,
                    kv: Sequence[float], raw: Sequence[float]) -> None:
        v = _bounded_index(visit, self.layout.cut_visit)
        row = _bounded_index(orig_row, len(self.layout.new_rows))
        self._write(v * self.layout.early_cap + row, self.layout.new_rows[row], kv, raw)

    def write_late(self, visit: int, compact_row: int,
                   kv: Sequence[float], raw: Sequence[float]) -> None:
        if _index(visit) < self.layout.cut_visit:
            raise ValueError("Expected a late visit")
        self._write(self.layout.index(visit, compact_row), compact_row, kv, raw)

    def _validate_committed_buffers(self):
        expected_kv = (self._num_streams, self.layout.num_visits, self._window_size, self._kv_dim)
        expected_h3 = (self._num_streams, self.layout.num_visits, 3, self._raw_dim)
        expected_pos = (self._num_streams,)
        buffers = (self.committed_kv, self.committed_hist3, self.committed_pos)
        specs = ((expected_kv, np.float64), (expected_h3, np.float64), (expected_pos, np.int64))
        for buf, (shape, dtype) in zip(buffers, specs):
            if (not isinstance(buf, np.ndarray) or buf.shape != shape
                    or buf.dtype != dtype or not buf.flags.writeable):
                raise ValueError("Committed buffers must be writable arrays with canonical shape and dtype")
        all_bufs = (*buffers, self._kv_stage, self._raw_stage, self._written_early, self._written_late)
        for i in range(len(buffers)):
            for j in range(i + 1, len(all_bufs)):
                if np.shares_memory(all_bufs[i], all_bufs[j]):
                    raise ValueError("Committed buffers must be memory-disjoint")

    def commit_path(self, stream_id: int, compact_path: Sequence[int], *,
                    window_size: int, prefix_len: int = 0) -> None:
        if self._in_op:
            raise RuntimeError("Reentrant journal operation is forbidden")
        self._check_open()
        self._in_op = True
        try:
            layout = self.layout
            stream = _bounded_index(stream_id, self._num_streams)
            path = tuple(_bounded_index(i, len(layout.orig_rows)) for i in compact_path)
            if (not path or path != layout.ancestry[path[-1]] or stream in self._committed
                    or any(layout.compact_streams[i] != stream for i in path)
                    or _index(window_size) != self._window_size):
                raise ValueError("Invalid commit path, stream or window size")
            self._validate_committed_buffers()
            base = int(self.committed_pos[stream])
            if base < 0 or base + len(path) > np.iinfo(np.int64).max:
                raise ValueError("Position out of range or overflow")
            slots = [layout.ring_slot(base, i, prefix_len, window_size) for i in path]
            visits = range(layout.num_visits)
            indices = [[layout.index(v, i) for i in path] for v in visits]
            for v, rows in enumerate(indices):
                written = (self._written_early[rows] if v < layout.cut_visit else
                           self._written_late[np.asarray(rows) - layout.early_records])
                if (not written.all() or not np.isfinite(self._kv_stage[rows]).all()
                        or not np.isfinite(self._raw_stage[rows]).all()):
                    raise ValueError("Missing or nonfinite accepted journal record")
            # Prepare all updates completely before mutating any committed state.
            history = self.committed_hist3[stream]
            next_history = np.concatenate((history, self._raw_stage[indices]), axis=1)[:, -3:].copy()
            accepted = self._kv_stage[indices].copy()
            self._check_open()
            for depth, slot in enumerate(slots):
                self.committed_kv[stream, :, slot] = accepted[:, depth]
            history[:] = next_history
            self.committed_pos[stream] = base + len(path)
            self._committed.add(stream)
        finally:
            self._in_op = False

    def wipe(self) -> WipeReceipt:
        """Erase all speculative data in place, attempting every buffer even on failure."""
        self._closed = True
        arrays = (self._kv_stage, self._raw_stage, self._written_early, self._written_late)
        wiped_bytes = 0
        all_zero = True
        for array in arrays:
            try:
                array.fill(0)
                if array.view(np.uint8).any():
                    all_zero = False
                else:
                    wiped_bytes += array.nbytes
            except Exception:
                all_zero = False
        if not all_zero:
            self._quarantined = True
        return WipeReceipt(wiped_bytes, all_zero, 0)

    def abort(self) -> WipeReceipt:
        return self.wipe()
