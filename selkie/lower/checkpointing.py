"""Activation lifetimes, protected replay regions and trunk checkpoint scheduling."""
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate, product
from math import prod

from ..autodiff import (RematAction, RematPlan, ShardingPlan, TrainingGraph, _advance_ids,
                        _internal_residual_map, _revolve_visits, default_protected_remat_ops,
                        moe_recompute_pair_default, validate_remat_plan_legality)
from ..contracts import require
from ..dsl import _tensor_bytes
from ..hw_knowledge import HardwareKnowledge
from ..model_sim import resolve_profile
from ..ops import OpKind
from ..target import TargetProfile
from ..train_sim import (_Ref, _default_activation_budget, _forward_costs, _graph_fingerprint,
                         _layout, _saved_bytes, compute_h_keep_bytes, price_remat_delta_bytes)
from .revolve import (_kv_witness, build_revolve_schedule, select_revolve_slots,
                      verify_revolve_trace)
from .sharding import valid


def align_bytes(b):
    if b < 0:
        raise ValueError("negative allocation")
    return (b + 255) & ~255


def pack_static_arena(intervals):
    """First-fit inclusive (birth, last, bytes) triples. Return offsets in input order and high water."""
    rows = tuple(intervals)
    offsets = [0] * len(rows)
    # Largest first avoids interleaving small cotangents with long-lived
    # checkpoints. Preserve birth and input order on ties.
    placed = []
    peak = 0
    for i in sorted(range(len(rows)), key=lambda i: (-rows[i][2], rows[i][0])):
        start, end, count = rows[i]
        if not 0 <= start <= end:
            raise ValueError("invalid lifetime")
        size = align_bytes(count)
        if not size:
            continue
        offset = 0
        for lo, hi, birth, last in placed:
            if offset + size <= lo:
                break
            if birth <= end and start <= last:
                offset = max(offset, hi)
        item = (offset, offset + size, start, end)
        placed.insert(bisect_left(placed, item), item)
        offsets[i] = offset
        peak = max(peak, offset + size)
    return tuple(offsets), peak


def _arena_intervals(tape, path, parts, keys=None, *, names=None, storage_keys=None):
    """Expand replay immediately before the first VJP of each disjoint region."""
    n = len(tape.ops)
    # Leave room for the tape boundary and n replay events before a VJP.
    stride = n + 2
    dropped = set()
    rows = []

    def add(x, start, end):
        rows.append((start, end, (tape.size[x] + parts - 1) // parts))
        if names is not None:
            names.append(tape.labels[x])
        if storage_keys is not None:
            storage_keys.append(x)

    for start, edge in path:
        rev = min(k for k in tape.reverse[start:edge.stop] if k is not None)
        dropped.update(edge.dropped)
        origin = rev * stride - n
        uses = {}
        for i in edge.replay:
            for x in tape.ops[i].inputs:
                uses[x] = origin + i
        for x in edge.dropped:
            if x in tape.forward_end:
                add(x, tape.born[x] * stride, tape.forward_end[x] * stride)
            add(x, origin + tape.born[x], tape.last[x] * stride)
        for i in edge.replay:
            for t in tape.ops[i].outputs:
                if t.name not in dropped:
                    add(t.name, origin + i, uses.get(t.name, origin + i))
    for x in (tape.born if keys is None else keys):
        if x not in dropped:
            add(x, tape.born[x] * stride, tape.last[x] * stride)
    return tuple(rows)


@lru_cache(64)
def _arena_peak(tape, path, parts):
    return pack_static_arena(_arena_intervals(tape, path, parts))[1]


@dataclass(frozen=True, slots=True)
class LivenessReport:
    """Inclusive intervals on the concatenated forward/VJP tape, indexed from zero."""
    intervals: tuple[tuple[str, int, int], ...]
    live_bytes: tuple[int, ...]
    peak_step: int
    peak_act_bytes: int


class _Tape:
    def __init__(self, graph, cp, data, split_protected=False):
        ops = self.ops = graph.forward_ops
        protected = set(default_protected_remat_ops(graph, preserve_routing_exact=True))
        self.protected_idx = frozenset(i for i, op in enumerate(ops) if op.op_id in protected)
        # A stateless K/V alias may be reconstructed from its projections.
        tensors, self.kv_proofs = {}, {}
        no_replay = set(self.protected_idx)
        n = len(ops)
        steps = n + len(graph.backward_ops)
        ids = {op.op_id: i for i, op in enumerate(ops)}
        size = self.size = {}
        born = self.born = {}
        last = self.last = {}
        for i, op in enumerate(ops):
            if op.op is OpKind.KVQuantCommit:
                proof = _kv_witness(op, tensors)
                if proof is None:
                    no_replay.add(i)
                self.kv_proofs[op.op_id] = proof
            for x in op.inputs:
                if x in born:
                    last[x] = i
            for j, t in enumerate(op.outputs):
                tensors[t.name] = t
                # Sizes are in global units until the final division. The
                # vocabulary tower and scalar losses are local to every replica.
                replicated = not t.shape or (op.op is OpKind.EmbeddingLookup and j > 0)
                size[t.name] = _tensor_bytes(t) * (data if replicated else 1)
                born[t.name] = last[t.name] = i
        if split_protected:
            # JAX ends the remat region at the router. The grouped VJP in
            # the next region saves its live-in even when it rebuilds the pair.
            for i, op in enumerate(ops):
                if op.op is OpKind.GroupedMoE:
                    producer = born[op.inputs[0]]
                    if not no_replay.isdisjoint(range(producer + 1, i)):
                        no_replay.add(producer)
        self.no_replay = frozenset(no_replay)
        # Private buffers have tagged identities even if a primal already
        # uses the conventional display name. Preserve public string labels.
        self.labels = {name: name for name in born}
        labels = set(born)

        def private(kind, name):
            key = (kind, name)
            if key not in self.labels:
                label = kind + "." + name
                while label in labels:
                    label = "_" + label
                labels.add(label)
                self.labels[key] = label
            return key

        self.forward_end = last.copy()
        self.reverse = [None] * n
        self.internal = [[] for _ in ops]
        grad_birth = [0] * steps
        for k, op in enumerate(graph.backward_ops, n):
            self.reverse[ids[op.fwd_op_id]] = k
            for x in op.saved:
                last[x] = k
            # A fan-out has one cotangent buffer, accumulated from its first write.
            for grad in (*op.grad_inputs, *op.grad_outputs):
                primal = grad.removeprefix("d.")
                x = private("d", primal)
                if x not in born:
                    born[x] = k
                    size[x] = size[primal]
                    if primal != "loss":
                        grad_birth[k] += size[x]
                last[x] = k
        # A logical packed binding can be supplied locally by the VJP.
        # Keep its name for backward bindings without reserving any bytes.
        pools = _saved_bytes(graph, cp)
        self.pair_ops = frozenset(op.op_id for op in ops if op.op is OpKind.GroupedMoE
                                  and moe_recompute_pair_default(dict(op.attrs)["K"]))
        self.moe_inputs = {op.inputs[0] for op in ops if op.op_id in self.pair_ops}
        for op_id, label in _internal_residual_map(graph).items():
            i = ids[op_id]
            x = ops[i].outputs[0].name
            count = pools.get(x, 0)
            key = ("internal", x)
            self.labels[key] = label
            size[key], born[key], last[key] = count, i, self.reverse[i]
            if count:
                self.internal[i].append(key)
        self.saved = tuple(x for x in born if born[x] < n <= last[x])
        delta = [0] * (steps + 1)
        for x, i in born.items():
            delta[i] += size[x]
            delta[last[x] + 1] -= size[x]
        live = tuple(accumulate(delta[:-1]))
        peak = max(live)
        self.report = LivenessReport(tuple((self.labels[x], i, last[x]) for x, i in born.items()),
                                     live, live.index(peak), peak)
        self.grad_birth = grad_birth
        self.trunk = []
        self.loop = set()
        self.carriers = set()
        visits = [v for v in graph.spec.visits if v.ops]
        packs = Counter(v.shared_pack_id for v in visits)
        for v in visits:
            start = ids[v.ops[0].op_id]
            self.trunk.append(start)
            if packs[v.shared_pack_id] > 1:
                self.loop.add(start)
        if visits:
            self.trunk.append(ids[visits[-1].ops[-1].op_id] + 1)
        self.cuts = sorted({0, n, *self.trunk})


@lru_cache(12)
def _tape(ref, cp=1, data=1, split_protected=False):
    return _Tape(ref.graph, cp, data, split_protected)


def analyze_liveness(graph: TrainingGraph) -> LivenessReport:
    """Count SSA values, internal saves and activation gradients in the primal dtype.

    Inputs supplied by the caller and persistent weight/gradient storage are external.
    """
    return _tape(_Ref(graph)).report


_ATTN = {OpKind.GQAAttention, OpKind.SparseIndexerAttention}
_MOE = {OpKind.GroupedMoE}
_SELECT = {"selective_attn": _ATTN, "selective_moe": _MOE, "selective": _ATTN | _MOE}


@dataclass(frozen=True, slots=True)
class _Edge:
    stop: int
    peak: int
    freed: int = 0
    replay: tuple[int, ...] = ()
    dropped: tuple[str | tuple[str, str], ...] = ()


def _region(tape, start, stop, select, keep=()):
    """Replay a closed slice just before its first VJP. Keep all escaping values."""
    ops, size = tape.ops, tape.size
    rev = next((k for k in reversed(tape.reverse[start:stop]) if k is not None), None)
    if rev is None:
        return None
    drop = set()
    for i in range(start, stop):
        op = ops[i]
        if select and OpKind.GroupedMoE in select and i not in tape.no_replay:
            # For a VJP-local pair, the normalized expert input is the
            # remaining discretionary save. Router outputs stay pinned.
            drop.update(t.name for t in op.outputs if t.name in tape.moe_inputs
                        and tape.forward_end[t.name] < stop and tape.last[t.name] >= rev)
        if i not in tape.no_replay and (select is None or op.op in select):
            drop.update(t.name for t in op.outputs
                        if tape.forward_end[t.name] < stop and tape.last[t.name] >= rev)
            drop.update(tape.internal[i])
    drop.difference_update(keep)
    if not drop:
        return None
    # Unsaved temporaries (e.g. pre-commit K/V) force their producers into the
    # closure. An input outside the region must still be resident at replay.
    replay = {tape.born[x] for x in drop}
    end = {}
    for i in range(stop - 1, start - 1, -1):
        if i in replay:
            for x in ops[i].inputs:
                if x in tape.born and (x in drop or tape.last[x] < rev):
                    p = tape.born[x]
                    if p < start or p in tape.no_replay:
                        return None
                    replay.add(p)
                    end.setdefault(x, i)
    # Replay happens before the first VJP creates its output gradients.
    live = tape.report.live_bytes
    freed = sum(size[x] for x in drop)
    base = live[rev] - tape.grad_birth[rev] - freed
    delta = [0] * (stop - start + 1)
    for i in replay:
        for t in ops[i].outputs:
            x = t.name
            delta[i - start] += size[x]
            if x not in drop:
                delta[end.get(x, i) + 1 - start] -= size[x]
        for x in tape.internal[i]:
            if x in drop:
                delta[i - start] += size[x]
    peak = base + max(accumulate(delta))
    # Forward frees dropped values at their last forward read. Following replay,
    # original VJP live sets are restored for the entire region.
    release = [0] * (stop - start + 1)
    for x in drop:
        when = tape.forward_end[x] + 1 if x in tape.forward_end else tape.born[x]
        release[when - start] += size[x]
    peak = max(peak, max(live[i] - saving for i, saving in
                         zip(range(start, stop), accumulate(release))))
    peak = max(peak, max(live[k] for k in tape.reverse[start:stop] if k is not None))
    return _Edge(stop, peak, freed, tuple(sorted(replay)), tuple(sorted(drop, key=tape.labels.__getitem__)))


def _keep(tape, i):
    live, k = tape.report.live_bytes, tape.reverse[i]
    return _Edge(i + 1, max(live[i], live[k]) if k is not None else live[i])


def _auto_edges(tape, edges):
    """Summarize all cuts with one forward scan per start and one reverse scan per stop.

    A forward save becomes removable immediately after its last forward use,
    regardless of how far the cut will extend. Private saves disappear at birth.
    Only visit boundaries may cross visits.
    """
    ops, size, live = tape.ops, tape.size, tape.report.live_bytes
    n = len(ops)
    trunk = set(tape.trunk)
    peaks = [{} for _ in range(n + 1)]
    internal = [0 if i in tape.no_replay else sum(size[x] for x in row)
                for i, row in enumerate(tape.internal)]
    for left, right in zip(tape.cuts, tape.cuts[1:]):
        for start in range(left, right):
            end = tape.trunk[-1] if start in trunk and start < tape.trunk[-1] else right
            release = Counter()
            peak = freed = 0
            for i in range(start, end):
                freed += release[i] + internal[i]
                peak = max(peak, live[i] - freed)
                for t in ops[i].outputs:
                    if i not in tape.no_replay and tape.last[t.name] >= n:
                        release[tape.forward_end[t.name] + 1] += size[t.name]
                if i < right or i + 1 in trunk:
                    peaks[i + 1][start] = peak

    # Walk each replay backwards. Pending temporaries must be regenerated
    # inside the cut. At each step subtract the bytes of all dropped saves
    # produced *later*, since they have not yet been rebuilt at that step.
    for stop, starts in enumerate(peaks):
        if not starts:
            continue
        rev = None
        pending, added = set(), []
        freed = temporary = replay_peak = backward_peak = 0
        for i in range(stop - 1, min(starts) - 1, -1):
            k = tape.reverse[i]
            if k is not None:
                if rev is None:
                    rev = k
                backward_peak = max(backward_peak, live[k])
            if rev is None:
                continue
            op = ops[i]
            drop = internal[i]
            unused = needed = 0
            for t in op.outputs:
                x = t.name
                if i not in tape.no_replay and tape.forward_end[x] < stop and tape.last[x] >= rev:
                    drop += size[x]
                elif x in pending:
                    pending.remove(x)
                    needed += size[x]
                else:
                    unused += size[x]
            if drop or needed:
                if i in tape.no_replay:
                    # Every earlier start would need this same forbidden producer.
                    break
                added.append(i)
                replay_peak = max(replay_peak, temporary + unused - freed)
                temporary -= needed
                freed += drop
                for x in op.inputs:
                    if x in tape.born and tape.last[x] < rev and x not in pending:
                        pending.add(x)
                        temporary += size[x]
            if i in starts and freed and not pending:
                peak = max(starts[i], backward_peak, live[rev] - tape.grad_birth[rev] + replay_peak)
                # For fixed stop, earlier starts only add producers. Store
                # the delta, then reconstruct the winning regions in full.
                edges[i].append(_Edge(stop, peak, freed, tuple(added)))
                added.clear()


@lru_cache(3)
def _edges(tape, policy):
    """Within a visit consider all operation cuts. Between visits, all trunk cuts."""
    edges = [[_keep(tape, i)] for i in range(len(tape.ops))]
    if policy == "auto":
        _auto_edges(tape, edges)
        return edges
    select = _SELECT.get(policy)
    for left, right in zip(tape.cuts, tape.cuts[1:]):
        for i in range(left, right):
            for j in range(i + 1, right + 1):
                edge = _region(tape, i, j, select)
                if edge:
                    edges[i].append(edge)
    return edges


def _lower_bound(priced, target):
    """Dual lower bound for pruning. Charge a common price per saved byte.

    Ignoring intermediate peak constraints yields a shortest path for each
    price. Intersect successive supporting lines to tighten the bound.
    """
    high = low = None
    rate = 0.
    costs = [0.] * (len(priced) + 1)
    sizes = [0] * (len(priced) + 1)
    # This bound only prunes provably dominated states. Limiting its work
    # cannot change the optimum, even for nearly collinear floating costs.
    for iteration in range(12):
        for i in reversed(range(len(priced))):
            best = float("inf")
            for e, _, ms in priced[i]:
                cost, size = ms + costs[e.stop], e.freed + sizes[e.stop]
                reduced = cost - rate * size
                if reduced < best:
                    best = reduced
                    costs[i], sizes[i] = cost, size
        point = costs[0], sizes[0]
        if sizes[0] == target or point == high or point == low or iteration == 11:
            break
        if sizes[0] < target:
            low = point
        else:
            high = point
        new = (sum(max(x[2] for x in opts) for opts in priced) + 1. if high is None else
               (high[0] - low[0]) / (high[1] - low[1]))
        if abs(new - rate) <= 1e-10 * rate:
            break
        rate = new
    return rate, [ms + rate * (target - size) for ms, size in zip(costs, sizes)]


@lru_cache(12)
def _bounds(tape, policy):
    """A region reduces every step in the nested suffix by exactly freed bytes."""
    edges = _edges(tape, policy)
    n = len(edges)
    floor = [0] * (n + 1)
    baseline = [0] * (n + 1)
    for i in reversed(range(n)):
        floor[i] = min(max(e.peak, floor[e.stop] - e.freed) for e in edges[i])
        baseline[i] = max(edges[i][0].peak, baseline[i + 1])
    return floor, baseline


K_MAX = 4096


def _bucket_width(capacity):
    return max(1, (capacity + K_MAX - 1) // K_MAX)


def _repeat_dp(row, count, capacity, bound):
    """Exact bounded DP for identical menus at one workspace ceiling.

    The supporting line through adjacent lower hull points A,B bounds
    the best possible suffix. Given any other choices, the optimal mix
    of A and B is just integer division. Only those other choices need
    DP states, since visits with identical menus are interchangeable.
    """
    hull = []
    for x, y, i in sorted(row):
        if hull and (x == hull[-1][0] or y >= hull[-1][1]):
            continue
        while len(hull) >= 2:
            a, b, _ = hull[-2]
            u, v, _ = hull[-1]
            if (b - v) * (x - u) > (v - y) * (u - a):
                break
            hull.pop()
        hull.append((x, y, i))
    if not hull or hull[0][0] * count > capacity:
        return None
    if hull[-1][0] * count <= capacity:
        return hull[-1][1] * count, (hull[-1][2],) * count
    k = next(i for i, (x, _, _) in enumerate(hull) if x * count > capacity)
    x, y, a = hull[k - 1]
    u, v, b = hull[k]
    rate = (y - v) / (u - x)
    lower = count * y - (capacity - count * x) * rate
    if lower > bound + 1e-10:
        return None
    others = sorted((t - y + rate * (p - x), p, t, i) for p, t, i in row if i != a and i != b)
    best = None
    states = {0: (0., ())}
    for left in range(count, -1, -1):
        nxt = {}
        for j, (cost, path) in states.items():
            slack = capacity - j - left * x
            if slack >= 0:
                nb = min(left, slack // (u - x))
                total = cost + (left - nb) * y + nb * v
                if total < bound:
                    bound = total
                    best = total, path + (a,) * (left - nb) + (b,) * nb
            if not left:
                continue
            gap = bound - (cost + left * y - slack * rate) + 1e-10
            for penalty, p, t, i in others:
                if penalty > gap:
                    break
                dst = j + p
                if dst + (left - 1) * hull[0][0] <= capacity and (
                        dst not in nxt or cost + t < nxt[dst][0]):
                    nxt[dst] = cost + t, path + (i,)
        states = nxt
        if not states:
            break
    return best


def _repeated_visits(rows, repeated, width, capacity):
    """Slice the workspace Pareto frontier at every attainable high water."""
    other = [row for row in rows if row != repeated]
    count = len(rows) - len(other)
    best, solution = float("inf"), None
    for indices in product(*(range(len(row)) for row in other)):
        fixed = [row[i] for row, i in zip(other, indices)]
        units = sum((p + width - 1) // width for p, _, _ in fixed)
        base = max((w for _, w, _ in fixed), default=0)
        cost = sum(t for _, _, t in fixed)
        for limit in sorted({max(base, w) for _, w, _ in repeated}):
            room = (capacity - limit) // width - units
            row = [((p + width - 1) // width, t, i)
                   for i, (p, w, t) in enumerate(repeated) if w <= limit]
            result = _repeat_dp(row, count, room, best - cost)
            if result and cost + result[0] < best:
                best = cost + result[0]
                choices, rest = iter(result[1]), iter(indices)
                solution = tuple(next(choices if r == repeated else rest) for r in rows)
    return solution


def solve_hierarchical_rb_dp(menus, capacity):
    """Choose one (persistent bytes, serial workspace bytes, delta ms) per visit.

    Return menu indices or None. Only persistence is rounded up. For a
    fixed workspace ceiling, minimum memory is separable across visits.
    Trying each distinct ceiling gives an exact witness even when the
    rounded search cannot fit a single path.
    """
    if capacity < 0:
        return None
    rows = tuple(tuple(row) for row in menus)
    if any(not row for row in rows):
        return None
    unique = Counter(rows)
    if any(min(p, w) < 0 for row in unique for p, w, _ in row):
        raise ValueError("negative storage")

    def measure(indices):
        selected = [row[i] for row, i in zip(rows, indices)]
        return (sum(p for p, _, _ in selected) + max((w for _, w, _ in selected), default=0),
                sum(t for _, _, t in selected))

    cheap = {row: min(range(len(row)), key=lambda i: row[i][2]) for row in unique}
    fastest = tuple(cheap[row] for row in rows)
    if measure(fastest)[0] <= capacity:
        return fastest
    width = _bucket_width(capacity)
    repeated, count = unique.most_common(1)[0]
    if count >= 4 and prod(len(row) for row in rows if row != repeated) <= 16:
        result = _repeated_visits(rows, repeated, width, capacity)
    else:
        result = _sparse_dp(rows, width, capacity)
    best = measure(result)[1] if result is not None else float("inf")
    keep = (0,) * len(rows)
    peak, time = measure(keep)
    if peak <= capacity and time <= best:
        best, result = time, keep
    for peak, time, choices in _workspace_witnesses(unique):
        if peak <= capacity and time < best:
            best, result = time, tuple(choices[row] for row in rows)
    return result


def _workspace_witnesses(unique):
    """Minimum persistent storage at each distinct workspace ceiling."""
    for limit in sorted({w for row in unique for _, w, _ in row}):
        choices = {row: min((i for i, (_, w, _) in enumerate(row) if w <= limit),
                            key=lambda i: (row[i][0], row[i][2]), default=None)
                   for row in unique}
        if None in choices.values():
            continue
        peak = sum(n * row[choices[row]][0] for row, n in unique.items()) + limit
        time = sum(n * row[choices[row]][2] for row, n in unique.items())
        yield peak, time, choices


def _sparse_dp(rows, width, capacity):
    # Each bucket stores the lower envelope of (workspace, time).
    # Backpointers share prefixes and tie-breaking follows menu order.
    frontier = {0: [(0, 0., None)]}
    for row in rows:
        options = [((p + width - 1) // width, w, t) for p, w, t in row]
        pending = {}
        for j, labels in frontier.items():
            for i, (units, w, t) in enumerate(options):
                dst = j + units
                slack = capacity - dst * width
                if w > slack:
                    continue
                bucket = pending.setdefault(dst, {})
                for prior, cost, prev in labels:
                    if prior > slack:
                        break
                    workspace = max(w, prior)
                    if workspace not in bucket or cost + t < bucket[workspace][0]:
                        bucket[workspace] = cost + t, (i, prev)
        frontier = {}
        for j, bucket in pending.items():
            labels = []
            for w, (cost, link) in sorted(bucket.items()):
                if not labels or cost < labels[-1][1]:
                    labels.append((w, cost, link))
            if labels:
                frontier[j] = labels
        if not frontier:
            break
    if frontier:
        _, _, link = min((label for labels in frontier.values() for label in labels),
                         key=lambda label: label[1])
        path = []
        while link is not None:
            i, link = link
            path.append(i)
        return tuple(reversed(path))
    return None


@lru_cache(12)
def _visit_menus(tape, times, parts):
    """Level 1. Close replay cones within each visit and prune at identical cuts."""
    edges = _edges(tape, "per_layer")
    saves = [0] * len(edges)
    for x in tape.saved:
        saves[tape.born[x]] += tape.size[x]
    menus, paths = [], []
    prefix = 0
    n = len(tape.ops)
    pivot = (n - 1) * (n + 2) + 1
    for left, right in zip(tape.cuts, tape.cuts[1:]):
        total = sum(saves[left:right])
        reverse = [k for k in tape.reverse[left:right] if k is not None]
        first, last = min(reverse, default=n), max(reverse, default=-1)
        # Persistent carrier inputs belong to the previous visit. Include
        # crossing forward temporaries and incoming cotangents in this one.
        keys = [x for x, birth in tape.born.items() if left <= birth < right
                or birth < left <= tape.last[x] < n
                or n <= birth <= last and tape.last[x] >= first]
        # A label records released saves, local high water, time and path.
        states = [[] for _ in range(right - left + 1)]
        states[0].append((0, 0, 0., ()))
        for start in range(left, right):
            for edge in edges[start]:
                dst = states[edge.stop - left]
                cost = sum(times[i] for i in edge.replay)
                for freed, peak, ms, path in states[start - left]:
                    f = freed + edge.freed
                    h = max(peak, edge.peak - prefix - freed)
                    t = ms + cost
                    if any(a >= f and b <= h and c <= t for a, b, c, _ in dst):
                        continue
                    dst[:] = [v for v in dst if not (v[0] <= f and v[1] >= h and v[2] >= t)]
                    dst.append((f, h, t, path + ((start, edge),) if edge.freed else path))
        menu, choices = [], []
        for _, _, ms, path in sorted(states[-1], key=lambda label: label[0]):
            intervals = _arena_intervals(tape, path, parts, keys)
            # Only the unbroken lifetimes crossing the forward/reverse
            # cut persist. All other allocations are local to this choice.
            persistent = sum(align_bytes(s) for a, b, s in intervals if a <= pivot <= b)
            _, high_water = pack_static_arena(intervals)
            menu.append((persistent, high_water - persistent, ms))
            choices.append(path)
        menus.append(tuple(menu))
        paths.append(tuple(choices))
        prefix += total
    return tuple(menus), tuple(paths)


@lru_cache(64)
def _optimize(tape, policy, budget, times):
    """Exact DP retaining nondominated (prefix savings, replay time) pairs."""
    edges = _edges(tape, policy)
    n = len(edges)
    floor, baseline = _bounds(tape, policy)
    priced = [[] for _ in edges]
    elapsed = [0.] * (n + 1)
    for i in reversed(range(n)):
        for e in edges[i]:
            extra = sum(times[p] for p in e.replay)
            if policy == "auto" and e.freed:
                elapsed[e.stop] += extra
                extra = elapsed[e.stop]
            priced[i].append((e, max(e.peak, floor[e.stop] - e.freed), extra))
    target = max(tape.report.live_bytes[n:]) - budget
    rate, bound = _lower_bound(priced, target) if target > 0 else (0., [0.] * (n + 1))
    # Seed an upper bound using the cheapest relaxed continuation that can
    # still meet the peak constraint at each cut.
    best, result, saved, i = 0., (), 0, 0
    while baseline[i] > budget + saved:
        e, _, extra = min((x for x in priced[i] if x[1] <= budget + saved),
                          key=lambda x: x[2] + max(0., bound[x[0].stop] - rate * (saved + x[0].freed)))
        best += extra
        if e.freed:
            result += ((i, e),)
        saved += e.freed
        i = e.stop
    states = [{} for _ in range(n + 1)]
    states[0][0] = (0., ())
    for i, options in enumerate(priced):
        if not states[i]:
            continue
        prior = best
        for saved, (ms, path) in sorted(states[i].items(), reverse=True):
            if ms >= prior:
                continue
            prior = ms
            if baseline[i] <= budget + saved:
                best, result = ms, path
                continue
            for e, need, extra in options:
                if need > budget + saved or ms + extra >= best:
                    continue
                dst = states[e.stop]
                total = saved + e.freed
                if ms + extra + bound[e.stop] - rate * total > best + 1e-10 * (1 + best):
                    continue
                if total not in dst or ms + extra < dst[total][0]:
                    dst[total] = (ms + extra, path + ((i, e),) if e.freed else path)
        states[i].clear()
    path = min((*states[n].values(), (best, result)), key=lambda x: x[0])[1]
    if policy == "auto":
        return tuple((i, _region(tape, i, e.stop, None)) for i, e in path)
    return path


@lru_cache(32)
def _fixed(tape, policy):
    regions = []
    cuts = tape.trunk
    if policy == "loop_boundary" and tape.carriers:
        # Rebuild shared pages once for the entire loop. Only the pass-entry
        # carriers need to survive the original forward.
        cuts = [i for k, i in enumerate(cuts)
                if not k or i not in tape.loop or cuts[k - 1] not in tape.loop]
    for i, j in zip(cuts, cuts[1:]):
        if policy == "loop_boundary" and i not in tape.loop:
            continue
        edge = _region(tape, i, j, _SELECT.get(policy),
                       tape.carriers if policy == "loop_boundary" else ())
        if edge:
            regions.append((i, edge))
    return tuple(regions)


def _visit_storage(tape, parts):
    """Project inclusive SSA lifetimes onto each local forward and reverse turn.

    The head runs inside the last turn. Protected producers run once on the
    original forward, with their outputs and private saves pinned across turns.
    """
    n = len(tape.ops)
    first, end = tape.trunk[0], tape.trunk[-1]
    pinned = {x for x in tape.size if first <= tape.born[x] < end
              and tape.born[x] in tape.protected_idx}
    boundaries = [{x for x, last in tape.forward_end.items()
                   if tape.born[x] < start <= last and x not in pinned}
                  for start in tape.trunk[:-1]]
    keep = pinned | boundaries[0] | {x for x in tape.saved if not first <= tape.born[x] < end}
    pinned.update(x for x in keep - boundaries[0] if tape.born[x] < first)
    size = {x: align_bytes((s + parts - 1) // parts) for x, s in tape.size.items()}
    boundary = max(sum(size[x] for x in row) for row in boundaries)
    permanent = sum(size[x] for x in pinned)
    live = tape.report.live_bytes
    prefix_reverse = [k for k in tape.reverse[:first] if k is not None]
    prefix_peak = max((*live[:first], *(live[k] for k in prefix_reverse)), default=0)
    workspace = align_bytes((prefix_peak + parts - 1) // parts)
    turns = {}
    for visit, (start, stop) in enumerate(zip(tape.trunk, tape.trunk[1:])):
        if stop == end:
            stop = n
        reverse = [k for k in tape.reverse[start:stop] if k is not None]
        first_vjp = min(reverse, default=len(live))
        last = max(reverse, default=stop - 1)
        row = []
        for x, birth in tape.born.items():
            if x in pinned or x in boundaries[visit]:
                continue
            if start <= birth < stop:
                row.append((birth, min(last, tape.last[x]), size[x]))
            elif n <= birth <= last and tape.last[x] >= first_vjp:
                row.append((max(birth, first_vjp), min(last, tape.last[x]), size[x]))
        # Model a current input boundary even when it aliases a restart.
        inputs = [(start, min(last, tape.last[x]), size[x]) for x in sorted(boundaries[visit])]
        delta = Counter()
        for birth, death, count in row + inputs:
            delta[birth] += count
            delta[death + 1] -= count
        steps = sorted(delta)
        usage = list(accumulate(delta[k] for k in steps))
        workspace = max(workspace, permanent + max(usage, default=0))
        forward = max((s for k, s in zip(steps, usage) if k < stop), default=0)
        turns[visit] = row, inputs, forward
    return keep, boundary, workspace, permanent, turns


def _saved_by_op(tape, keep, parts):
    """Per-producer retained payloads exclude padding and reusable restart slots."""
    saved = dict.fromkeys((op.op_id for op in tape.ops), 0)
    for x in keep:
        saved[tape.ops[tape.born[x]].op_id] += (tape.size[x] + parts - 1) // parts
    return saved


def _accounting(tape, keep, parts, peak, replay=(), turns=()):
    actions = dict.fromkeys((op.op_id for op in tape.ops), RematAction.KEEP)
    for key in replay:
        actions[key] = RematAction.REMAT_ONCE_TRANSIENT
    for turn in turns:
        for key in turn.turn_recompute_ops:
            actions[key] = RematAction.REVOLVE_DROP
    return dict(op_actions=actions, saved_bytes_by_op=_saved_by_op(tape, keep, parts),
                recompute_pair_ops=tape.pair_ops, arena_peak_bytes=peak)


def _revolve_trace(actions, slots, boundary, workspace, permanent, turns, protected, proofs):
    intervals = {}
    for step, action in enumerate(actions):
        if action.kind == "turn":
            row, inputs, _ = turns[action.visit_start]
            # Only a save or restore supplies the current boundary without a copy.
            shared = actions[step - 1].kind in ("save_slot", "restore_slot")
            intervals[action.visit_start] = row if shared else row + inputs
    report = verify_revolve_trace(
        actions, len(turns), slots, boundary_bytes=boundary, turn_workspace_bytes=workspace,
        visit_intervals=intervals, pinned_bytes=permanent, advance_workspace=[v[2] for v in turns.values()],
        protected_op_ids=protected, kv_commit_op_ids=tuple(p.op_id for p in proofs),
        kv_identity_proofs=proofs)
    # The trace packs aligned restart slots, including any unaliased active boundary.
    return report, max(report.modeled_reservation_bytes, permanent + report.logical_peak_size_desc_bytes)


def _restart_bytes(actions, boundary):
    # Outstanding microbatches also retain the forward restart stack beyond the saved root.
    first_turn = next(i for i, a in enumerate(actions) if a.kind == "turn")
    return boundary * sum(a.kind == "save_slot" and a.slot_idx != 0 for a in actions[:first_turn])


def _revolve_plan(ref, tape, costs, budget, parts, sharding):
    graph = ref.graph
    visits = list(zip(tape.trunk, tape.trunk[1:]))
    if not visits:
        return None
    keep, boundary, workspace, permanent, turns = _visit_storage(tape, parts)
    slots = select_revolve_slots(budget, boundary, workspace, len(visits))
    if not slots:
        return None
    proofs = []
    for start, stop in visits:
        for op in tape.ops[start:stop]:
            if op.op is OpKind.KVQuantCommit:
                proof = tape.kv_proofs[op.op_id]
                if proof is None:
                    return None
                proofs.append(proof)
    protected = set(default_protected_remat_ops(graph))
    replay = _revolve_visits(graph, protected)
    while slots:
        actions = build_revolve_schedule(len(visits), slots, turn_recompute_ops_by_visit=replay)
        report, peak = _revolve_trace(actions, slots, boundary, workspace, permanent, turns, protected, proofs)
        if peak <= budget:
            break
        slots -= 1
    else:
        return None
    extra_flops = extra_ms = 0
    for key in _advance_ids(replay, actions):
        flops, ms = costs[key]
        extra_flops += flops
        extra_ms += ms
    segments = (("fits", peak <= budget), ("tier", "revolve"), ("revolve_slots", slots),
                ("revolve_advances", report.advances), ("modeled_reservation_bytes", peak),
                ("logical_peak_size_desc_bytes", permanent + report.logical_peak_size_desc_bytes),
                ("logical_peak_birth_order_bytes", permanent + report.logical_peak_birth_order_bytes),
                ("kv_identity_proofs", tuple(proofs)), ("ranges", ()))
    checkpoints = tuple(tape.labels[x] for x in tape.born if x in keep)
    accounting = _accounting(tape, keep, parts, peak, turns=report.actions)
    saved = sum(accounting["saved_bytes_by_op"].values()) + _restart_bytes(actions, boundary)
    return RematPlan("auto", checkpoints, (), peak, saved, extra_flops, extra_ms, segments,
                     _graph_fingerprint(ref), graph.batch_size, graph.seq_len, sharding, budget, report.actions,
                     **accounting)


def _budgeted_path(tape, policy, budget, times, parts):
    """Use visit menus first. The native cut DAG also admits cross-visit
    closures and supplies an independent exact witness near the floor.
    """
    candidate = None
    if policy == "auto":
        menus, paths = _visit_menus(tape, times, parts)
        choices = solve_hierarchical_rb_dp(menus, budget)
        if choices is not None:
            path = tuple(edge for row, choice in zip(paths, choices) for edge in row[choice])
            # A uniform selective schedule can sit exactly on the byte
            # boundary even when its rounded labels would be infeasible.
            if tape.moe_inputs:
                selective = _fixed(tape, "selective_moe")
                if (sum(times[i] for _, e in selective for i in e.replay)
                        < sum(times[i] for _, e in path for i in e.replay)
                        and _arena_peak(tape, selective, parts) <= budget):
                    return selective
            if _arena_peak(tape, path, parts) <= budget:
                return path
            candidate = path
    floor = _bounds(tape, policy)[0][0]
    if policy == "auto" and budget * parts < floor:
        return None
    target = max(budget * parts, floor)
    for attempt in range(3):
        path = _optimize(tape, policy, target, times)
        peak = _arena_peak(tape, path, parts)
        if peak <= budget:
            return path
        if candidate is None or peak < _arena_peak(tape, candidate, parts):
            candidate = path
        if target == floor:
            break
        target = floor if attempt else max(floor, target - parts * (peak - budget))
    if policy == "auto":
        # The additive menu bound can overstate the global static arena because
        # replay workspaces reuse holes across visits. Probe a few relaxed
        # additive ceilings plus workspace witnesses before declaring failure.
        unique = Counter(menus)
        max_ws = max((w for row in unique for _, w, _ in row), default=0)
        for limit in (budget + max_ws // 2, budget + max_ws):
            if limit <= budget:
                continue
            choices = solve_hierarchical_rb_dp(menus, limit)
            if choices is None:
                continue
            path = tuple(edge for row, choice in zip(paths, choices) for edge in row[choice])
            peak = _arena_peak(tape, path, parts)
            if peak <= budget:
                return path
            if candidate is None or peak < _arena_peak(tape, candidate, parts):
                candidate = path
        for _, _, choices in _workspace_witnesses(unique):
            path = tuple(edge for row, options in zip(menus, paths) for edge in options[choices[row]])
            peak = _arena_peak(tape, path, parts)
            if peak <= budget:
                return path
            if candidate is None or peak < _arena_peak(tape, candidate, parts):
                candidate = path
    return candidate


def _partitioned_tape(ref, s, *, split_protected=False):
    graph = ref.graph
    # The vocabulary tower is replicated across all partitions except TP.
    replicas = s.dp * s.fsdp * s.ep * s.cp * s.pp
    # Only a context split crossing a chunk adds a boundary state.
    partial = s.cp > 1 and any(op.op is OpKind.GatedDeltaNet and
                               graph.seq_len % (s.cp * dict(op.attrs)["chunk_c"])
                               for op in graph.forward_ops)
    return _tape(ref, s.cp if partial else 1, replicas, split_protected), replicas * s.tp


def _native_path(tape, plan):
    # Auto may choose a selective region. Its retained labels distinguish
    # the actual drops from other eligible saves inside the same range.
    checkpoints = set(plan.checkpoint_tensors)
    pinned = {x for x in tape.saved if tape.labels[x] in checkpoints}
    path = tuple((i, _region(tape, i, j, None, pinned)) for i, j in dict(plan.segments)["ranges"])
    require(all(edge is not None for _, edge in path), "invalid remat accounting region")
    require(tuple(tape.ops[k].op_id for _, edge in path for k in edge.replay) == plan.recompute_op_ids,
            "replay ranges disagree with remat accounting")
    return path


def _verify_remat_accounting(graph, plan):
    """Repack the verified schedule without repeating the target-dependent search."""
    require(type(plan.sharding) is ShardingPlan and valid(graph, plan.sharding), "invalid remat partition")
    tape, parts = _partitioned_tape(_Ref(graph), plan.sharding)
    metadata = dict(plan.segments)
    require(len(metadata) == len(plan.segments), "duplicate remat metadata")
    require("ranges" in metadata, "missing replay ranges")
    budget = plan.act_budget_bytes
    require(budget is None or type(budget) is int, "invalid act_budget_bytes")
    checkpoints = set(plan.checkpoint_tensors)
    restart = 0
    if plan.revolve_actions:
        keep, boundary, workspace, permanent, turns = _visit_storage(tape, parts)
        _, peak = _revolve_trace(plan.revolve_actions, metadata.get("revolve_slots", len(turns)),
                                 boundary, workspace, permanent, turns, default_protected_remat_ops(graph),
                                 metadata.get("kv_identity_proofs", ()))
        restart = _restart_bytes(plan.revolve_actions, boundary)
    else:
        path = _native_path(tape, plan)
        keep = set(tape.saved) - {x for _, edge in path for x in edge.dropped}
        peak = _arena_peak(tape, path, parts)
    require(checkpoints == {tape.labels[x] for x in keep}, "incorrect remat checkpoint set")
    saved = _saved_by_op(tape, keep, parts)
    require(plan.saved_bytes_by_op == saved, "incorrect saved_bytes_by_op")
    require(type(plan.saved_act_bytes) is int and plan.saved_act_bytes == sum(saved.values()) + restart,
            "incorrect saved_act_bytes")
    require(plan.arena_peak_bytes == peak, "incorrect arena_peak_bytes")
    if plan.policy == "none":
        require(not plan.revolve_actions and not metadata["ranges"], "unexpected replay for none policy")
    logical = (tape.report.peak_act_bytes + parts - 1) // parts
    expected = logical if plan.policy == "none" and budget is None else peak
    require(type(plan.peak_act_bytes) is int and plan.peak_act_bytes == expected, "incorrect peak_act_bytes")
    fits = budget is None or peak <= budget
    require(metadata.get("fits") is fits and plan.fits is fits, "incorrect remat fits flag")


def solve_remat(graph: TrainingGraph, profile: TargetProfile | HardwareKnowledge | str, *,
                policy: str = "auto", act_budget_bytes: int | None = None,
                sharding: ShardingPlan | None = None, moe_imbalance: float = .15,
                full_causal_attn: bool = False, registry=None) -> RematPlan:
    """Plan one global microbatch. The budget and returned sizes are per chip."""
    if policy not in {"none", "auto", "loop_boundary", "per_layer", *_SELECT}:
        raise ValueError(f"unknown checkpoint policy {policy!r}")
    require(act_budget_bytes is None or type(act_budget_bytes) is int, "invalid act_budget_bytes")
    s = _layout(graph, sharding or ShardingPlan())
    if not valid(graph, s):
        raise ValueError("illegal training partition for this microbatch, sequence or model")
    if policy == "auto" and act_budget_bytes is None:
        act_budget_bytes = _default_activation_budget(graph, profile, s)
    ref = _Ref(graph)
    target = resolve_profile(profile)
    tape, parts = _partitioned_tape(ref, s, split_protected=bool(target.tpu))
    path = ()
    costs = {}
    budget = act_budget_bytes
    optimize = budget is not None and policy not in ("none", "loop_boundary")
    if (policy != "none" and (budget is None or budget > 0)
            and (not optimize or tape.report.peak_act_bytes > budget * parts
                 or _arena_peak(tape, (), parts) > budget)):
        costs = _forward_costs(graph, target, s, moe_imbalance=moe_imbalance,
                               full_causal_attn=full_causal_attn, registry=registry)
        for key, proof in tape.kv_proofs.items():
            if proof is not None:
                costs[key] = (0, 0.)
        if optimize:
            times = tuple(costs[op.op_id][1] for op in tape.ops)
            path = _budgeted_path(tape, policy, budget, times, parts)
            if policy == "auto" and (path is None or _arena_peak(tape, path, parts) > budget):
                plan = _revolve_plan(ref, tape, costs, budget, parts, s)
                if plan is not None:
                    return plan
                if path is None:
                    path = _optimize(tape, policy, _bounds(tape, policy)[0][0], times)
        else:
            path = _fixed(tape, policy)
    dropped = {x for _, e in path for x in e.dropped}
    ids = tuple(tape.ops[p].op_id for _, e in path for p in e.replay)
    keep = tuple(x for x in tape.saved if x not in dropped)
    peak = _arena_peak(tape, path, parts)
    accounting = _accounting(tape, keep, parts, peak, ids)
    segments = (("fits", budget is None or peak <= budget),
                ("ranges", tuple((i, e.stop) for i, e in path)))
    proofs = tuple(tape.kv_proofs[key] for key in ids if key in tape.kv_proofs)
    if proofs:
        segments += (("kv_identity_proofs", proofs),)
    # Preserve the simulator's unbudgeted SSA liveness metric for plain
    # sharding comparisons. All capacity decisions use the packed arena.
    logical = (tape.report.peak_act_bytes + parts - 1) // parts
    return RematPlan(policy, tuple(tape.labels[x] for x in keep), ids,
                     logical if policy == "none" and budget is None else peak,
                     sum(accounting["saved_bytes_by_op"].values()), sum(costs[x][0] for x in ids),
                     sum(costs[x][1] for x in ids), segments, _graph_fingerprint(ref),
                     graph.batch_size, graph.seq_len, s, act_budget_bytes,
                     **accounting)


def prune_dead_checkpoint_saves(remat_plan: RematPlan, sliced_plan) -> RematPlan:
    """Intersect a fixed checkpoint schedule with the admitted joint cone.

    A retained replay pulls its inputs back to the original checkpoints, even
    if the consuming VJP would not itself have saved those inputs. Keep the
    original resource estimates as upper bounds until the next pricing pass.
    A pruned schedule cannot masquerade as an unsliced training receipt.
    """
    from dataclasses import replace
    from ..verifier import verify_causal_slice_soundness

    cert = sliced_plan.certificate
    c = sliced_plan.contract
    graph = sliced_plan.training_graph
    require(type(graph) is TrainingGraph and remat_plan.batch_size == c.streams and
            remat_plan.seq_len == c.n, "checkpoint tape dimensions disagree")
    require(cert.training_fingerprint and remat_plan.graph_fingerprint == cert.training_fingerprint,
            "checkpoint schedule belongs to a different tape")
    # A matching fingerprint alone cannot certify a caller-edited save list.
    # Rebuild reachability and residuals against the actual dense training graph.
    verify_causal_slice_soundness(graph.spec, sliced_plan, c, cert)
    tape = _tape(_Ref(graph))
    replay = set(remat_plan.recompute_op_ids)
    live = set(cert.live_vjp)
    checkpoints = set(remat_plan.checkpoint_tensors)
    needed = {x for b in graph.backward_ops if b.fwd_op_id in live for x in b.saved
              if c.active or b.fwd_op_id != graph.forward_ops[-1].op_id
              or x not in (graph.forward_ops[-1].inputs[0], "byte_features")}
    if remat_plan.revolve_actions:
        # The unit of replay is the entire chain. A surviving trunk VJP
        # needs its restart inputs and all pinned producers on that chain.
        from ..autodiff import build_protected_remat_plan
        build_protected_remat_plan(graph, remat_plan)
        if any(op.op_id in live or any(t.name in needed for t in op.outputs)
               for visit in graph.spec.visits for op in visit.ops):
            return replace(remat_plan, graph_fingerprint="")
    require(tuple(op.op_id for op in graph.forward_ops if op.op_id in replay)
            == remat_plan.recompute_op_ids, "unknown or unordered replay")
    keep = set()
    retained = set()
    for i in reversed(range(len(graph.forward_ops))):
        op = graph.forward_ops[i]
        key = op.op_id
        requested = needed.intersection(t.name for t in op.outputs)
        if key in live:
            requested.update(tape.labels[x] for x in tape.internal[i])
        keep.update(requested & checkpoints)
        if requested - checkpoints:
            require(key in replay, "missing checkpoint or replay")
            retained.add(key)
            needed.update(op.inputs)
    ids = tuple(key for key in remat_plan.recompute_op_ids if key in retained)
    saves = tuple(x for x in remat_plan.checkpoint_tensors if x in keep)
    proofs = tuple(p for p in dict(remat_plan.segments).get("kv_identity_proofs", ()) if p.op_id in retained)
    return replace(remat_plan, checkpoint_tensors=saves, recompute_op_ids=ids,
                   graph_fingerprint="", segments=(("kv_identity_proofs", proofs),) if proofs else (),
                   revolve_actions=(), op_actions={}, recompute_pair_ops=frozenset(), saved_bytes_by_op={},
                   saved_act_bytes=remat_plan.saved_act_bytes if saves else 0,
                   extra_flops=remat_plan.extra_flops if ids else 0,
                   extra_ms=remat_plan.extra_ms if ids else 0.)
