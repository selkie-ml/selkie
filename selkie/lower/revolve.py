"""Exact offline checkpoint schedules for a chain of equally priced visits."""
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from math import comb

# Keep the immutable proof and shared induction with RematPlan so that
# graph verification stays independent of lowering.
from ..autodiff import (KVIdentityProof, RevolveAction, _kv_identity, _simulate_revolve,
                        _verify_kv_proofs)
from ..contracts import require
from ..ops import OpKind


def _dimensions(n, c):
    require(type(n) is type(c) is int and n > 0 and c > 0, "expected positive visits and slots")


@lru_cache(32, typed=True)
def _optimum(n, c):
    """Tabulate P and the first minimizing split. One slot always holds the root."""
    _dimensions(n, c)
    if c >= n - 1:
        return n - 1, {}
    previous = [i * (i - 1) // 2 for i in range(n + 1)]
    splits = {}
    for slots in range(2, min(n, c) + 1):
        current = [0] * (n + 1)
        for length in range(2, n + 1):
            if length <= slots + 1:
                current[length] = length - 1
                continue
            current[length], splits[length, slots] = min(
                (k + previous[length - k] + current[k], k) for k in range(1, length))
        previous = current
    return previous[n], splits


def revolve_min_advances(n: int, c: int) -> int:
    return _optimum(n, c)[0]


def revolve_binomial_advances(n: int, c: int) -> int:
    _dimensions(n, c)
    r = 0
    while comb(c + r, r) < n:
        r += 1
    return r * n - comb(c + r, r - 1) if r else 0


def _kv_witness(op, tensors):
    inputs = tuple(tensors[x] for x in op.inputs[:2] if x in tensors)
    return KVIdentityProof(op.op_id, op, inputs) if _kv_identity(op, inputs) else None


def prove_kv_identity_op(op, graph=None) -> KVIdentityProof | None:
    """Prove the two training outputs alias unchanged K/V, with no cache access.

    Distinct SSA names need the concrete training producers to establish types.
    Without a graph only a literal pass-through can establish both input types.
    """
    if op.op is not OpKind.KVQuantCommit:
        return None
    if graph is None:
        return _kv_witness(op, {t.name: t for t in op.outputs})
    tensors = {}
    for node in graph.forward_ops:
        if node.op_id == op.op_id:
            return _kv_witness(op, tensors) if node == op else None
        tensors.update((t.name, t) for t in node.outputs)
    return None


def require_kv_identity_proof(ops, proofs) -> None:
    _verify_kv_proofs((op for op in ops if op.op is OpKind.KVQuantCommit), proofs)


@dataclass(frozen=True, slots=True)
class RevolveTraceReport:
    actions: tuple[RevolveAction, ...]
    advances: int
    slots: int
    visits: int
    live_at_exit: tuple[int, ...]
    modeled_reservation_bytes: int
    logical_peak_size_desc_bytes: int
    logical_peak_birth_order_bytes: int


def build_revolve_schedule(n: int, c: int, *, turn_recompute_ops_by_visit=None) -> tuple[RevolveAction, ...]:
    _, splits = _optimum(n, c)
    actions = [RevolveAction("save_slot", 0, 0, 0)]
    rows = {} if turn_recompute_ops_by_visit is None else turn_recompute_ops_by_visit

    def turn(i):
        names = rows.get(i, ()) if isinstance(rows, Mapping) else rows[i]
        actions.append(RevolveAction("turn", i, i + 1, turn_recompute_ops=tuple(names)))

    def visit(start, length, slot):
        slots = c - slot
        if length == 1:
            turn(start)
        elif slots == 1:
            for i in reversed(range(start, start + length)):
                if i > start:
                    actions.append(RevolveAction("advance", start, i))
                turn(i)
                if i > start:
                    actions.append(RevolveAction("restore_slot", start, start, slot))
        else:
            k = splits.get((length, slots), 1)
            mid = start + k
            actions.append(RevolveAction("advance", start, mid))
            actions.append(RevolveAction("save_slot", mid, mid, slot + 1))
            visit(mid, length - k, slot + 1)
            actions.append(RevolveAction("drop_slot", mid, mid, slot + 1))
            actions.append(RevolveAction("restore_slot", start, start, slot))
            visit(start, k, slot)

    visit(0, n, 0)
    actions.append(RevolveAction("drop_slot", 0, 0, 0))
    return tuple(actions)


def _first_fit(intervals, *, by_size):
    """First free address among allocations with intersecting inclusive lifetimes."""
    order = (lambda x: (-x[2], x[0])) if by_size else (lambda x: x[0])
    placed = []
    peak = 0
    for start, end, size in sorted(intervals, key=order):
        require(0 <= start <= end and size >= 0, "invalid logical lifetime")
        if not size:
            continue
        offset = 0
        for lo, hi in sorted((lo, hi) for a, b, lo, hi in placed if a <= end and start <= b):
            if offset + size <= lo:
                break
            offset = max(offset, hi)
        placed.append((start, end, offset, offset + size))
        peak = max(peak, offset + size)
    return peak


def verify_revolve_trace(actions, n, c, *, boundary_bytes=0, turn_workspace_bytes=0,
                         visit_intervals=None, protected_op_ids=(), kv_commit_op_ids=(),
                         kv_identity_proofs=(), check_optimal=True, pinned_bytes=0,
                         advance_workspace=None) -> RevolveTraceReport:
    """Verify execution and pack logical lifetimes independently of the reservation.

    Supply inclusive (birth, last, bytes) triples on the action timeline, or
    a mapping from visit index to local triples within its turn. The latter
    excludes restart storage. By default the turn pool includes its current
    input, which aliases a slot only when entering via save or restore.
    """
    require(min(boundary_bytes, turn_workspace_bytes, pinned_bytes) >= 0, "negative checkpoint size")
    actions = tuple(actions)
    advances, slots = _simulate_revolve(actions, n, c, set(protected_op_ids))
    _verify_kv_proofs(kv_commit_op_ids, kv_identity_proofs)
    if check_optimal:
        require(advances == revolve_min_advances(n, c), "non-optimal advance count")
    intervals = []
    stride = 1
    if visit_intervals is None:
        for step, a in enumerate(actions):
            if a.kind == "turn":
                shared = boundary_bytes if actions[step - 1].kind in ("save_slot", "restore_slot") else 0
                intervals.append((step, step, max(0, turn_workspace_bytes - shared)))
    elif isinstance(visit_intervals, Mapping):
        stride += max((end for row in visit_intervals.values() for _, end, _ in row), default=0)
        for step, a in enumerate(actions):
            if a.kind == "turn":
                intervals.extend((step * stride + i, step * stride + j, size)
                                 for i, j, size in visit_intervals[a.visit_start])
    else:
        intervals.extend(visit_intervals)
    intervals.extend((i * stride, (j + 1) * stride - 1, boundary_bytes)
                     for i, j, _ in slots)
    if advance_workspace is not None:
        for step, a in enumerate(actions):
            if a.kind == "advance":
                size = max(advance_workspace[a.visit_start:a.visit_stop])
                intervals.append((step * stride, step * stride, size))
    # A transient turn input can coexist with every restart, including slot zero.
    changes = Counter()
    for start, end, size in intervals:
        changes[start] += size
        changes[end + 1] -= size
    live = pinned_bytes
    peak = max(live, turn_workspace_bytes)
    for step in sorted(changes):
        live += changes[step]
        peak = max(peak, live)
    return RevolveTraceReport(actions, advances, c, n, (),
                              peak,
                              _first_fit(intervals, by_size=True), _first_fit(intervals, by_size=False))


def select_revolve_slots(budget_bytes: int, boundary_bytes: int, turn_workspace_bytes: int,
                         max_slots: int) -> int:
    """Optimistic candidate assuming one alias. Verify the concrete trace before use."""
    require(min(boundary_bytes, turn_workspace_bytes, max_slots) >= 0, "invalid checkpoint capacity")
    remaining = budget_bytes - turn_workspace_bytes
    if remaining < 0:
        return 0
    return min(max_slots, 1 + remaining // boundary_bytes) if boundary_bytes else max_slots
