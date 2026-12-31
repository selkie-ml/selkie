"""Byte-accurate list scheduling and independent execution-tape audits."""
from __future__ import annotations

from bisect import bisect_left, insort
from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from enum import Enum
from functools import lru_cache
from hashlib import blake2b
from heapq import merge
import marshal
from math import prod
from threading import local
from time import perf_counter

from ..hw_knowledge import HardwareKnowledge
from ..ir import AccessMode
from ..sim import OpSpec, SelkieSim
from ..target import TargetProfile
from .bytespan_annotator import Arena, annotate_epochs_bytespans
from .execution_ir import (
    BarrierKind, BufferSlot, CopyNode, EpochStep,
    FillNode, KernelArtifactRef, LaunchNode, PartitionProof, RuntimeOwners, RuntimePair, StorageClass,
    _backing_proofs, _disjoint_by_proof, _span_partition_certified, expand_binding_effects,
    verify_partition_proof,
)
from .hw_solver import SyncEdgeQuery, SyncStrategy, select_sync_strategy

Op = LaunchNode | FillNode | CopyNode
Slots = Sequence[BufferSlot]
AliasGroups = tuple[tuple[int, ...], ...]
Tag = tuple[str, int] | None
Effect = tuple[int, int, int, AccessMode, Tag]
Proofs = dict[tuple[str, int], PartitionProof]
Pairs = frozenset[RuntimePair] | tuple[RuntimePair, ...]
Target = TargetProfile | HardwareKnowledge
Specs = Sequence[OpSpec] | Mapping[str | int, OpSpec]
_READ = AccessMode.READ
_WRITE = AccessMode.WRITE
_NONE = BarrierKind.NONE
_PDL = BarrierKind.PDL_OVERLAP
_RAW = BarrierKind.DEVICE_RAW
_WAR = BarrierKind.EXEC_WAR
_BLIT = BarrierKind.BLIT_TO_DISPATCH
_ANCHORS = ("ms_classify_runs", "ms_s1_")


@dataclass(frozen=True, slots=True)
class WarRelocation:
    slot_id: int
    old_offset: int
    new_offset: int
    nbytes: int
    producer: str
    consumers: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DagScheduleStats:
    op_count: int
    epoch_count: int
    barrier_counts: dict[str, int]
    concurrent_epochs: int
    critical_path_depth: int
    quotient_splits: int
    war_relocations: int
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class ScheduleDagResult:
    """Indices in scheduled_order and predecessor lists refer to orig_ops."""
    epochs: tuple[EpochStep, ...]
    orig_ops: tuple[Op, ...]
    scheduled_order: tuple[int, ...]
    dependencies: tuple[tuple[int, ...], ...]
    stats: DagScheduleStats


def _effects(op: Op, slots: Slots, rcb_slot: int = -1) -> Iterable[Effect]:
    if isinstance(op, LaunchNode):
        for b in op.bindings:
            for lo, hi, mode, tag in expand_binding_effects(slots[b.slot_id], b):
                yield b.slot_id, lo, hi, mode, tag
        if op.uses_rcb and rcb_slot >= 0:
            yield rcb_slot, 0, slots[rcb_slot].nbytes, _READ, None
    elif isinstance(op, FillNode):
        yield op.slot_id, op.offset, op.offset + op.nbytes, _WRITE, None
    else:
        yield op.src_slot, op.src_off, op.src_off + op.nbytes, _READ, None
        yield op.dst_slot, op.dst_off, op.dst_off + op.nbytes, _WRITE, None


def _proofs(epoch: EpochStep, slots: Slots, line: int, prior: set[str] | None,
            pairs: Pairs = ()) -> Proofs:
    proofs: Proofs = {}
    for proof in epoch.partition_proofs:
        key = proof.domain, proof.slot_id
        if key in proofs or not epoch.concurrent:
            raise ValueError("duplicate or nonconcurrent partition proof")
        if proof.run_length_owners and not pairs:
            raise ValueError("missing runtime classifier and writer authorization")
        # Standalone splitting lacks the producer context. Full tapes check it.
        visible = prior if prior is not None else {proof.source_op_id}
        verify_partition_proof(proof, slots[proof.slot_id], line_bytes=line, prior_op_ids=visible)
        proofs[key] = proof
    for pair in pairs:
        pair.check_scope(epoch.epoch_id, proofs)
    return proofs


def _runtime_owners(slots, kernels, line, rcb, backing):
    if kernels is None:
        return None
    artifacts = {}
    for kernel in kernels.values() if isinstance(kernels, Mapping) else kernels:
        if type(kernel) is not KernelArtifactRef or kernel.kernel_id in artifacts:
            raise ValueError("invalid or duplicate kernel artifact")
        artifacts[kernel.kernel_id] = kernel
    if isinstance(kernels, Mapping) and artifacts != kernels:
        raise ValueError("inconsistent kernel artifact mapping")
    return RuntimeOwners(slots, artifacts, line, rcb_slot=rcb if rcb >= 0 else None, backing=backing)


def _certify_span(op_id, s, lo, hi, mode, tag, proofs, pairs):
    for pair in pairs:
        if pair.matches(op_id, s, lo, hi, mode, tag):
            return pair
    if not _span_partition_certified(s, lo, hi, tag, proofs):
        raise ValueError("uncertified partition")
    return None


def _conflict(left: Sequence[Effect], right: Sequence[Effect], line: int, proofs: Proofs,
              pairs: Pairs = (), *, backing, epoch_id=None, left_id=None, right_id=None) -> bool:
    for pair in pairs:
        pair.check_scope(epoch_id, proofs)
    for s, lo, hi, m, t in left:
        for v, a, b, n, u in right:
            if backing.get(s, s) != backing.get(v, v) or m is n is _READ:
                continue
            if (lo < b and a < hi or
                    m is not _READ and n is not _READ and lo // line < (b + line - 1) // line
                    and a // line < (hi + line - 1) // line):
                if s != v:
                    return True  # Proofs authorize only their declared logical slot.
                if left_id != right_id and any(
                        p.matches(left_id, s, lo, hi, m, t) and p.matches(right_id, v, a, b, n, u)
                        for p in pairs):
                    continue
                if not _disjoint_by_proof(s, lo, hi, t, a, b, u, proofs):
                    return True
    return False


def split_aliased_quotient_epoch(
    epoch: EpochStep, slots: Slots, *, cache_line_bytes: int = 128, pairs: Pairs = (),
    backing: Mapping[int, int] | None = None,
) -> tuple[tuple[EpochStep, ...], int]:
    """Split conflicts, contracting certified co-writers into indivisible groups."""
    if cache_line_bytes < 1:
        raise ValueError("invalid cache line size")
    if not epoch.concurrent:
        if epoch.partition_proofs or pairs:
            raise ValueError("nonconcurrent partition proof")
        return (epoch,), 0
    if not epoch.ops:
        raise ValueError("empty epoch")
    backing = backing or {}
    proofs = _proofs(epoch, slots, cache_line_bytes, None, pairs)
    physical_proofs = _backing_proofs(proofs, backing)
    rows = [tuple(_effects(op, slots)) for op in epoch.ops]
    owners: dict[tuple[str, int], set[int]] = defaultdict(set)
    for i, row in enumerate(rows):
        for s, lo, hi, mode, tag in row:
            if tag is not None:
                _certify_span(epoch.ops[i].op_id, s, lo, hi, mode, tag, proofs, pairs)
                owners[tag[0], backing.get(s, s)].add(i)
    if owners.keys() != physical_proofs.keys():
        raise ValueError("missing partition owner")
    groups = [{i} for i in range(len(rows))]
    for members in owners.values():
        merged = set().union(*(groups[i] for i in members))
        for i in merged:
            groups[i] = merged
    roots = [min(g) for g in groups]
    edges: dict[int, set[int]] = {k: set() for k in roots}
    for i, row in enumerate(rows):
        for j in range(i):
            if _conflict(row, rows[j], cache_line_bytes, proofs, pairs, backing=backing,
                         epoch_id=epoch.epoch_id, left_id=epoch.ops[i].op_id, right_id=epoch.ops[j].op_id):
                edges[roots[i]].add(roots[j])
    if not any(edges.values()) and len(rows) > 1:
        return (epoch,), 0
    result = []
    while edges:
        ready = {k for k, preds in edges.items() if not preds}
        if not ready:
            raise ValueError("conflicting partition group")
        ops = tuple(op for op, k in zip(epoch.ops, roots) if k in ready)
        certificates = tuple(p for key, p in physical_proofs.items() if roots[min(owners[key])] in ready)
        result.append(EpochStep(epoch.epoch_id + len(result), len(ops) > 1,
                                _NONE if result else epoch.pre_barrier,
                                () if result else epoch.barrier_slots, ops, certificates))
        edges = {k: v - ready for k, v in edges.items() if k not in ready}
    return tuple(result), len(result) - 1


def guard_concurrent_quotient_splits(
    epochs: Iterable[EpochStep], slots: Slots, *, cache_line_bytes: int = 128, pairs: Pairs = (),
    alias_groups: AliasGroups = (), backing: Mapping[int, int] | None = None,
) -> tuple[tuple[EpochStep, ...], int]:
    """Recheck physical aliases after allocation, before rebuilding barriers."""
    if cache_line_bytes < 1:
        raise ValueError("invalid cache line size")
    if backing is None:
        backing = _backing_slots(alias_groups)
    out: list[EpochStep] = []
    count = 0
    by_epoch = defaultdict(list)
    for pair in pairs:
        by_epoch[pair.epoch_id].append(pair)
    for epoch in epochs:
        pieces, extra = split_aliased_quotient_epoch(
            epoch, slots, cache_line_bytes=cache_line_bytes, backing=backing,
            pairs=tuple(by_epoch.pop(epoch.epoch_id, ())))
        count += extra
        for piece in pieces:
            out.append(piece if piece.epoch_id == len(out) else replace(piece, epoch_id=len(out)))
    if by_epoch:
        raise ValueError("stale runtime authorization")
    return tuple(out), count


@dataclass(frozen=True, slots=True)
class _Coordinates:
    rows: tuple[tuple[Effect, ...], ...]
    cells: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    slot_at: tuple[int, ...]
    masks: tuple[tuple[int, int], ...]
    slot_masks: dict[int, int]
    boundary_lines: tuple[int, ...]


def _plan_alias_groups(plan) -> AliasGroups:
    """Resolve physical ties before projecting onto the slots present in this tape."""
    if plan.physical is None:
        return ()
    model = plan.physical.model
    parent: dict[str, str] = {}

    def root(name):
        parent.setdefault(name, name)
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    def link(name, peer):
        if peer:
            parent[root(name)] = root(peer)

    for state in model.state_slots:
        link(state.name, state.alias_group)
    for pack in model.weight_packs:
        for weight in pack.weights:
            link(weight.name, weight.alias_group)
            link(weight.name, weight.tied_to)
    groups = defaultdict(list)
    for slot in plan.slots:
        if slot.name in parent:
            groups[root(slot.name)].append(slot.slot_id)
    return tuple(tuple(sorted(ids)) for ids in groups.values() if len(ids) > 1)


def _backing_slots(groups: AliasGroups) -> dict[int, int]:
    """Use the minimum slot of each connected component, independent of input order."""
    parent = {}

    def root(slot):
        parent.setdefault(slot, slot)
        while parent[slot] != slot:
            parent[slot] = parent[parent[slot]]
            slot = parent[slot]
        return slot

    for group in groups:
        if not group:
            continue
        leader = root(group[0])
        for slot in group[1:]:
            peer = root(slot)
            parent[max(leader, peer)] = min(leader, peer)
            leader = min(leader, peer)
    return {slot: root(slot) for slot in parent}


def _coordinates(ops: tuple[Op, ...], slots: tuple[BufferSlot, ...], rcb: int,
                 line: int, backing: dict[int, int]) -> _Coordinates:
    """Resolve half-open ranges to elementary intervals in mutable slots."""
    rows = tuple(tuple(_effects(op, slots, rcb)) for op in ops)
    if backing:
        rows = tuple(tuple((backing.get(s, s), lo, hi, mode, tag)
                           for s, lo, hi, mode, tag in row) for row in rows)
    mutable = {s for row in rows for s, _, _, m, _ in row if m is not _READ}
    points: dict[int, set[int]] = defaultdict(set)
    for row in rows:
        for s, a, b, _, _ in row:
            if s in mutable:
                points[s].add(a)
                points[s].add(b)
    slot_at: list[int] = []
    index = {}
    for s, ends in points.items():
        index[s] = {p: i for i, p in enumerate(sorted(ends), len(slot_at))}
        slot_at.extend([s] * (len(ends) - 1))
    cells = []
    boundaries: dict[tuple[int, int], int] = {}
    line_masks = []
    for row in rows:
        reads: set[int] = set()
        writes: set[int] = set()
        mask = 0
        for s, a, b, m, _ in row:
            if s in mutable:
                (reads if m is _READ else writes).update(range(index[s][a], index[s][b]))
            # Only partially covered lines can be shared by byte-disjoint writers.
            if m is not _READ:
                if a % line:
                    mask |= 1 << boundaries.setdefault((s, a // line), len(boundaries))
                if b % line:
                    mask |= 1 << boundaries.setdefault((s, b // line), len(boundaries))
        line_masks.append(mask)
        cells.append((tuple(reads - writes), tuple(writes)))
    # Repeated planes in strided layouts often have identical access histories.
    # Coalesce such cells within each slot without losing any dependency.
    if len(slot_at) > 1 and sum(len(r) + len(w) for r, w in cells) > 10 * len(ops):
        history: list[list[int]] = [[] for _ in slot_at]
        for i, (rx, wx) in enumerate(cells, 1):
            for c in rx:
                history[c].append(i)
            for c in wx:
                history[c].append(-i)
        classes: dict[tuple[int, tuple[int, ...]], int] = {}
        remap = []
        for s, trace in zip(slot_at, history):
            remap.append(classes.setdefault((s, tuple(trace)), len(classes)))
        slot_at = [s for s, _ in classes]
        cells = [(tuple({remap[c] for c in rx}), tuple({remap[c] for c in wx})) for rx, wx in cells]
    slot_masks: dict[int, int] = defaultdict(int)
    for c, s in enumerate(slot_at):
        slot_masks[s] |= 1 << c
    masks = tuple((sum(1 << c for c in rx), sum(1 << c for c in wx)) for rx, wx in cells)
    return _Coordinates(rows, tuple(cells), tuple(slot_at), masks, dict(slot_masks), tuple(line_masks))


class _Uncacheable(Exception):
    pass


@lru_cache(maxsize=128)
def _record_fields(cls):
    params = getattr(cls, "__dataclass_params__", None)
    if not (params and params.frozen and cls.__module__.startswith("selkie.")):
        raise _Uncacheable
    return tuple(f.name for f in fields(cls))


def _immutable(value):
    """Encode every field, including witnesses excluded from executable digests."""
    cls = type(value)
    if value is None or cls in (str, int, bool, float, bytes):
        return value
    if cls is tuple:
        return ("tuple", tuple(map(_immutable, value)))
    if isinstance(value, Enum):
        return ("enum", cls.__module__, cls.__qualname__, value.name)
    return ("record", cls.__module__, cls.__qualname__,
            tuple(_immutable(getattr(value, name)) for name in _record_fields(cls)))


def _digest(data):
    # Format 2 encodes values without object-sharing references. Never deserialize.
    return blake2b(marshal.dumps(data, 2), digest_size=32).digest()


class _ReplaySession(local):
    """Bounded per-thread compiler state. Only deep-frozen inputs get memoized hashes."""

    def __init__(self):
        self.entries = OrderedDict()
        self.fingerprints = deque(maxlen=128)

    def fingerprint(self, value):
        # A strong reference guards the shortcut. Equal rebuilt inputs still
        # address the same content entry, even after this small memo evicts.
        for original, digest in self.fingerprints:
            if original is value:
                return digest
        digest = _digest(_immutable(value))
        self.fingerprints.appendleft((value, digest))
        return digest

    def key(self, stage, descriptors, **options):
        # A simulator owns mutable calibration and timing state. Custom
        # providers can consult state outside their declared fields, too.
        if options.get("sim") is not None:
            return None
        for name in ("profile_or_hw", "dag_profile_or_hw", "profile"):
            target = options.get(name)
            if target is not None and type(target) not in (TargetProfile, HardwareKnowledge):
                return None
        for name in ("arena", "dag_arena", "layout_map", "dag_layout_map"):
            provider = options.get(name)
            if provider is not None and type(provider) is not dict:
                return None
        try:
            parts = tuple(map(self.fingerprint, descriptors))
            settings = []
            for name, value in sorted(options.items()):
                if value is None or type(value) in (str, int, bool, float, bytes):
                    item = value
                elif type(value) is dict:
                    # Layout, arena options and per-op prices can change in place.
                    pairs = [(_immutable(k), _immutable(v)) for k, v in value.items()]
                    item = ("map", sorted(pairs, key=lambda pair: marshal.dumps(pair[0], 2)))
                else:
                    item = ("digest", self.fingerprint(value))
                settings.append((name, item))
            return _digest((stage, parts, settings))
        except _Uncacheable:
            return None

    def get(self, key):
        if key in self.entries:
            self.entries.move_to_end(key)
            return self.entries[key][1]

    def put(self, key, descriptors, result):
        if key is not None:
            self.entries[key] = descriptors, result
            self.entries.move_to_end(key)
            if len(self.entries) > 64:
                self.entries.popitem(last=False)


_session = _ReplaySession()


def clear_scheduler_cache() -> None:
    """Release this thread's immutable descriptors at the end of a compile session."""
    _session.entries.clear()
    _session.fingerprints.clear()


def _prepare(source: tuple[EpochStep, ...], slots: tuple[BufferSlot, ...], rcb: int, line: int,
             kernels, backing: dict[int, int]) -> tuple[
    tuple[EpochStep, ...], int, tuple[Op, ...], _Coordinates,
]:
    """Share allocation facts with callers of the standalone list scheduler."""
    key = _session.key("coordinates", (source, slots), rcb=rcb, line=line, kernels=kernels,
                       backing=backing)
    cached = _session.get(key)
    if cached is not None:
        return cached
    # Authorize against original IDs and barriers before splitting renumbers epochs.
    runtime = _runtime_owners(slots, kernels, line, rcb, backing)
    pairs = tuple(pair for epoch in source for pair in runtime.step(epoch)) if runtime else ()
    epochs, splits = guard_concurrent_quotient_splits(source, slots, cache_line_bytes=line,
                                                      pairs=pairs, backing=backing)
    ops = tuple(op for epoch in epochs for op in epoch.ops)
    result = epochs, splits, ops, _coordinates(ops, slots, rcb, line, backing)
    _session.put(key, (source, slots), result)
    return result


def _dependencies(layout: _Coordinates, bundles: dict[int, tuple[int, ...]],
                  fences: set[int]) -> list[set[int]]:
    """Keep the last writer and all intervening readers per elementary interval."""
    writers = [-1] * len(layout.slot_at)
    readers: list[list[int]] = [[] for _ in writers]
    deps: list[set[int]] = []
    previous: tuple[int, ...] = ()
    start = 0
    for i, (rx, wx) in enumerate(layout.cells):
        pred = {writers[c] for c in rx + wx}
        pred.discard(-1)
        for c in wx:
            pred.update(readers[c])
            readers[c].clear()
            writers[c] = i
        for c in rx:
            readers[c].append(i)
        if i in fences:
            group = bundles.get(i, (i,))
            pred.difference_update(group)
            pred.update(range(start, group[0]))
            pred.update(previous)
            if i == group[-1]:
                previous = group
                start = i + 1
        else:
            pred.update(previous)
        deps.append(pred)
    return deps


def _spec(op: LaunchNode, row: Sequence[Effect], slots: Slots) -> OpSpec:
    reads = writes = reusable = 0
    for s, lo, hi, mode, _ in row:
        if mode is _READ:
            reads += hi - lo
            if slots[s].storage is StorageClass.SCRATCH_TEMP:
                reusable += hi - lo
        else:
            writes += hi - lo
    return OpSpec(op.kernel_id, prod(op.grid), reads, writes, reusable_bytes=reusable)


class _Costs:
    def __init__(self, target: Target | None, sim: SelkieSim | None, specs: Specs | None,
                 ops: tuple[Op, ...], rows: Sequence[Sequence[Effect]], slots: Slots):
        if sim is None and isinstance(target, TargetProfile):
            sim = SelkieSim(target)
        if target is None:
            if sim is None:
                raise ValueError("missing timing profile")
            target = sim.profile
        self.sim = sim
        self.target = target
        self.specs: dict[int, OpSpec] = {}
        self.bw: dict[int, float] = {}
        self.weights = [1.] * len(ops)
        for i, op in enumerate(ops):
            if not isinstance(op, LaunchNode):
                continue
            if isinstance(specs, Mapping):
                spec = specs.get(i) or specs.get(op.op_id) or specs.get(op.kernel_id)
            else:
                spec = specs[i] if specs is not None else None
            self.specs[i] = spec = spec or _spec(op, rows[i], slots)
            if sim is not None:
                cost = sim.op_cost(spec)
                self.weights[i] = cost.us
                self.bw[i] = cost.dram_bytes / max(1e-9, 1000 * cost.us)
            elif isinstance(target, HardwareKnowledge):
                # Without a timing model charge traffic over one drain interval.
                drain = target.sync.effective_exec_war_drain_us
                self.bw[i] = (spec.read_bytes + spec.write_bytes) / max(1e-9, 1000 * drain)

    def accepts(self, group: list[int]) -> bool:
        query = SyncEdgeQuery(has_raw_or_waw=False, combined_bw_gbs=sum(self.bw[i] for i in group))
        if select_sync_strategy(self.target, query).strategy is not SyncStrategy.NONE_CONCURRENT:
            return False
        return self.sim is None or self.sim.epoch_net_delta_us(
            [self.specs[i] for i in group], 1., barrier="none") < 0


def _list_schedule(deps: list[set[int]], layout: _Coordinates, fences: set[int],
                   bundles: dict[int, tuple[int, ...]], costs: _Costs | None,
                   width: int, reorder: bool) -> tuple[list[list[int]], int]:
    out: list[list[int]] = [[] for _ in deps]
    degree = []
    for i, pred in enumerate(deps):
        degree.append(len(pred))
        for j in pred:
            out[j].append(i)
    depth = [1] * len(deps)
    rank = costs.weights.copy() if costs else depth
    for i in reversed(range(len(out))):
        if out[i]:
            depth[i] += max(map(depth.__getitem__, out[i]))
            if costs:
                rank[i] += max(map(rank.__getitem__, out[i]))
    ready = [i for i, n in enumerate(degree) if not n]
    result = []
    count = 0
    while ready:
        if len(ready) > 1:
            if reorder:
                ready.sort(key=lambda j: (-rank[j], j))
            else:
                ready.sort()
        first = ready[0]
        if first in fences:
            group = list(bundles.get(first, (first,)))
            pending = [j for j in ready if j not in group]
        else:
            group = [first]
            occupied = layout.boundary_lines[first]
            pending = []
            for j in ready[1:]:
                if (len(group) >= width or j in fences or (not reorder and j != count + len(group))
                        or occupied & layout.boundary_lines[j]
                        or costs and not costs.accepts(group + [j])):
                    pending.append(j)
                else:
                    group.append(j)
                    occupied |= layout.boundary_lines[j]
        result.append(group)
        count += len(group)
        for i in group:
            for j in out[i]:
                degree[j] -= 1
                if not degree[j]:
                    pending.append(j)
        ready = pending
    if count != len(deps):
        raise ValueError("cyclic dependencies")
    return result, max(depth, default=0)


def _emit(groups: list[list[int]], ops: tuple[Op, ...], layout: _Coordinates,
          required: dict[int, BarrierKind], certificates: dict[int, tuple[PartitionProof, ...]],
          global_fences: set[int], witness_slots: dict[int, set[int]],
          ) -> tuple[tuple[EpochStep, ...], tuple[int, ...]]:
    """Track compute and blit visibility independently with compressed bitsets."""
    cr = cw = br = bw = 0  # Outstanding dispatch and blit effects facing dispatches
    tr = tw = 0           # All outstanding effects facing transfers
    sources = {p.source_op_id for proofs in certificates.values() for p in proofs if p.source_op_id}
    pending_compute: set[str] = set()
    pending_blits: set[str] = set()
    epochs = []
    order = []

    def grid_key(i: int) -> tuple[int, str]:
        op = ops[i]
        if not isinstance(op, LaunchNode):
            raise ValueError("concurrent blit")
        return prod(op.grid), op.op_id

    for number, group in enumerate(groups):
        first = group[0]
        reads, writes = layout.masks[first]
        if len(group) > 1:
            for i in group[1:]:
                r, w = layout.masks[i]
                reads |= r
                writes |= w
            group.sort(key=grid_key)
        order.extend(group)
        touched = reads | writes
        if isinstance(ops[first], LaunchNode):
            cross = (touched & bw) | (writes & br)
            strong = touched & cw
            weak = writes & cr
            explicit = required.get(first)
            # A witness is an additional visibility obligation, even when its
            # source and consumers have no directly overlapping bindings.
            for proof in certificates.get(first, ()):
                if proof.source_op_id in pending_blits:
                    explicit = _BLIT
                elif proof.source_op_id in pending_compute and explicit is not _BLIT:
                    explicit = _RAW
            if explicit is _PDL:
                if cross:
                    raise ValueError("PDL cannot fence a blit")
                barrier = _PDL
            elif cross or explicit is _BLIT:
                barrier = _BLIT
                cr = cw = br = bw = 0
                pending_compute.clear()
                pending_blits.clear()
            elif strong or explicit is _RAW:
                barrier = _RAW
                cr = cw = 0
                pending_compute.clear()
            elif weak or explicit is _WAR:
                barrier = _WAR
                cr = 0
            else:
                barrier = _NONE
            cr |= reads
            cw |= writes
            if sources:
                pending_compute.update(ops[i].op_id for i in group if ops[i].op_id in sources)
        else:
            cross = 0
            strong = touched & tw
            weak = writes & tr
            if strong:
                barrier = _RAW
                tr = tw = 0
            elif weak:
                barrier = _WAR
                tr = 0
            else:
                barrier = _NONE
            br |= reads
            bw |= writes
            if ops[first].op_id in sources:
                pending_blits.add(ops[first].op_id)
        tr |= reads
        tw |= writes
        hazards = 0 if first in global_fences else strong | weak | cross
        affected = set(witness_slots.get(first, ()))
        while hazards:
            s = layout.slot_at[hazards.bit_length() - 1]
            affected.add(s)
            hazards &= ~layout.slot_masks[s]
        launches = (ops[first],) if len(group) == 1 else tuple(ops[i] for i in group)
        epochs.append(EpochStep(number, len(group) > 1, barrier, tuple(sorted(affected)),
                                launches, certificates.get(first, ())))
    return tuple(epochs), tuple(order)


def _check_slab(ops: Iterable[Op], slots: Slots, slab: int) -> None:
    """A visibility fence does not clear a counter. Only a zero fill can."""
    cleared = False
    used: list[tuple[int, int]] = []
    for op in ops:
        if isinstance(op, FillNode) and op.slot_id == slab:
            if op.value:
                cleared = False
            elif op.offset == 0 and op.nbytes == slots[slab].nbytes:
                cleared = True
                used.clear()
            else:
                used = [(l, h) for a, b in used for l, h in
                        ((a, min(b, op.offset)), (max(a, op.offset + op.nbytes), b)) if l < h]
        elif isinstance(op, CopyNode) and op.dst_slot == slab:
            cleared = False
        elif isinstance(op, LaunchNode):
            for binding in op.bindings:
                if binding.slot_id != slab:
                    continue
                if not cleared:
                    raise ValueError("missing slab clear")
                for lo, hi, mode, _ in expand_binding_effects(slots[slab], binding):
                    if mode is not _READ:
                        if any(lo < b and a < hi for a, b in used):
                            raise ValueError("counter reuse without clear")
                        used.append((lo, hi))


def schedule_dag(
    epochs: Iterable[EpochStep], slots: Slots, *,
    alias_groups: AliasGroups = (),
    kernels: Iterable[KernelArtifactRef] | Mapping[str, KernelArtifactRef] | None = None,
    profile_or_hw: Target | None = None, sim: SelkieSim | None = None,
    op_specs: Specs | None = None, rcb_slot: int = -1, ltw_slab_slot: int = -1,
    cache_line_bytes: int = 128, preserve_pdl: bool = True, allow_reorder: bool = True,
    cost_guided: bool = True, max_concurrent_per_epoch: int | None = None,
    fixed_fence_prefixes: Sequence[str] | None = None,
) -> ScheduleDagResult:
    """Pack ready work by decreasing remaining path length, then source index.

    Disabling reordering still permits adjacent independent work to co-dispatch.
    Existing witnessed partitions are mandatory bundles, outside the optional
    packing policy. Blits, classifiers and preserved PDL launches are fences.
    """
    start = perf_counter()
    if max_concurrent_per_epoch is not None and max_concurrent_per_epoch < 1:
        raise ValueError("expected positive concurrency limit")
    source = tuple(epochs)
    if kernels is not None and not isinstance(kernels, Mapping):
        kernels = tuple(kernels)
    backing = _backing_slots(alias_groups)
    epochs, splits, ops, layout = _prepare(source, tuple(slots), rcb_slot, cache_line_bytes,
                                           kernels, backing)
    entries = kernels.values() if isinstance(kernels, Mapping) else kernels or ()
    classifiers = {k.kernel_id for k in entries if k.classify_cutoff is not None}
    prefixes = _ANCHORS if fixed_fence_prefixes is None else tuple(fixed_fence_prefixes)
    ids = {op.op_id: i for i, op in enumerate(ops)}
    if len(ids) != len(ops):
        raise ValueError("duplicate operation")
    if ltw_slab_slot >= 0:
        _check_slab(ops, slots, ltw_slab_slot)
    bundles: dict[int, tuple[int, ...]] = {}
    certificates: dict[int, tuple[PartitionProof, ...]] = {}
    fences: set[int] = set()
    global_fences: set[int] = set()
    witness_slots: dict[int, set[int]] = defaultdict(set)
    required: dict[int, BarrierKind] = {}
    # A PDL consumer cannot emit a second barrier. Prefer a witness naming
    # the dependency's slot. A compatible encoder-wide cut can also cover it.
    if preserve_pdl and any(e.pre_barrier is _PDL for e in epochs):
        parents = _dependencies(layout, {}, set())
        cuts: dict[tuple[BarrierKind, int], tuple[int, BarrierKind]] = {}
        global_cut: dict[BarrierKind, int] = {}
        for epoch in epochs:
            if not epoch.ops:
                raise ValueError("empty epoch")
            if epoch.pre_barrier is _NONE:
                continue
            launches = [ids[op.op_id] for op in epoch.ops if isinstance(op, LaunchNode)]
            if epoch.pre_barrier is not _PDL:
                # One pre-barrier precedes all launches, even if the group later splits.
                if not launches:
                    continue
                for kind in (_WAR, _RAW, _BLIT):
                    if kind.value > epoch.pre_barrier.value:
                        continue
                    if not epoch.barrier_slots:
                        global_cut[kind] = launches[0]
                    for slot in epoch.barrier_slots:
                        cuts[kind, backing.get(slot, slot)] = launches[0], epoch.pre_barrier
                continue
            for dst in launches:
                for src in parents[dst]:
                    if src == dst - 1 and isinstance(ops[src], LaunchNode) and ops[src].pdl_overlap:
                        continue
                    reads, writes = layout.masks[dst]
                    strong = layout.masks[src][1] & (reads | writes)
                    conflict = strong | (layout.masks[src][0] & writes)
                    seen_slots: set[tuple[BarrierKind, int]] = set()
                    bits = conflict
                    while bits:
                        lsb = bits & -bits
                        bits ^= lsb
                        slot = layout.slot_at[lsb.bit_length() - 1]
                        kind = (_BLIT if not isinstance(ops[src], LaunchNode) else
                                _RAW if strong & lsb else _WAR)
                        if (kind, slot) in seen_slots:
                            continue
                        seen_slots.add((kind, slot))
                        if global_cut.get(kind, -1) > src:
                            continue
                        cut, barrier = cuts.get((kind, slot), (-1, _NONE))
                        if cut > src:
                            witness_slots[cut].add(slot)
                            if barrier.value > required.get(cut, _NONE).value:
                                required[cut] = barrier
    i = 0
    for epoch in epochs:
        if not epoch.ops:
            raise ValueError("empty epoch")
        if epoch.partition_proofs:
            group = tuple(range(i, i + len(epoch.ops)))
            for proof in epoch.partition_proofs:
                if proof.source_op_id:
                    src = ids.get(proof.source_op_id, i)
                    if src >= i:
                        raise ValueError("partition producer must precede use")
                    fences.add(src)
            for j in group:
                certificates[j] = epoch.partition_proofs
                bundles[j] = group
        if not epoch.barrier_slots and epoch.pre_barrier in (_RAW, _WAR, _BLIT):
            global_fences.add(i)
            required[i] = epoch.pre_barrier
        if preserve_pdl and epoch.pre_barrier is _PDL:
            required[i] = _PDL
            fences.update(range(i, i + len(epoch.ops)))
        for op in epoch.ops:
            if i in bundles and (not isinstance(op, LaunchNode) or op.kernel_id in classifiers
                                 or preserve_pdl and (required.get(i) is _PDL or op.pdl_overlap)):
                raise ValueError("partition witness contains a serial operation")
            if (not isinstance(op, LaunchNode) or i in bundles or i in required
                    or not op.bindings or op.conditional is not None or op.pdl_overlap
                    or op.kernel_id in classifiers
                    or op.kernel_id.startswith(prefixes)):
                fences.add(i)
            i += 1
    deps = _dependencies(layout, bundles, fences)
    costs = None
    if cost_guided and (profile_or_hw is not None or sim is not None):
        costs = _Costs(profile_or_hw, sim, op_specs, ops, layout.rows, slots)
    groups, depth = _list_schedule(deps, layout, fences, bundles, costs,
                                   max_concurrent_per_epoch or len(ops), allow_reorder)
    result, order = _emit(groups, ops, layout, required, certificates, global_fences, witness_slots)
    counts = Counter(e.pre_barrier.name for e in result)
    if splits:
        # Guarding a quotient may move independent siblings around a witness.
        # Report edges and indices in the caller's original numbering.
        ops = tuple(op for e in source for op in e.ops)
        indices = [ids[op.op_id] for op in ops]
        original = {new: old for old, new in enumerate(indices)}
        order = tuple(original[i] for i in order)
        deps = [{original[j] for j in deps[i]} for i in indices]
    dependencies = tuple(tuple(sorted(p)) for p in deps)
    stats = DagScheduleStats(len(ops), len(result), counts, sum(e.concurrent for e in result),
                             depth, splits, 0, (perf_counter() - start) * 1000)
    return ScheduleDagResult(result, ops, order, dependencies, stats)


def _fixed_edges(fixed: Sequence[Iterable[int] | int] | Mapping[int, Iterable[int]] | None,
                 count: int) -> Iterable[tuple[int, int]]:
    """Accept predecessor lists or masks, or an explicit sequence of edges."""
    if fixed is None:
        return
    if isinstance(fixed, Mapping):
        rows = fixed.items()
    elif len(fixed) != count:
        for edge in fixed:
            if isinstance(edge, int):
                raise ValueError("wrong number of dependency masks")
            a, b = edge
            yield a, b
        return
    else:
        rows = enumerate(fixed)
    for dst, pred in rows:
        if isinstance(pred, int):
            if pred < 0:
                raise ValueError("negative dependency mask")
            while pred:
                yield pred.bit_length() - 1, dst
                pred ^= 1 << (pred.bit_length() - 1)
        else:
            for src in pred:
                yield src, dst


def verify_dag_schedule(
    orig_ops: Iterable[Op], scheduled_epochs: Iterable[EpochStep], slots: Slots, *,
    alias_groups: AliasGroups = (),
    rcb_slot: int = -1, ltw_slab_slot: int = -1, cache_line_bytes: int = 128,
    fixed_deps: Sequence[Iterable[int] | int] | Mapping[int, Iterable[int]] | None = None,
    check_cache_lines: bool = True,
    kernels: Iterable[KernelArtifactRef] | Mapping[str, KernelArtifactRef] | None = None,
) -> dict[str, object]:
    """Audit every overlapping pair by an independent address-ordered sweep.

    Fixed predecessors can be supplied as result.dependencies, bit masks or
    a mapping from destination to source indices. No compressed cells, ready
    lists or scheduler hazard summaries participate in the audit.
    """
    if cache_line_bytes <= 0:
        raise ValueError("invalid cache line size")
    ops = tuple(orig_ops)
    backing = _backing_slots(alias_groups)
    ids = {op.op_id: i for i, op in enumerate(ops)}
    if len(ids) != len(ops):
        raise ValueError("duplicate input op")
    positions = [-1] * len(ops)
    runtime = _runtime_owners(slots, kernels, cache_line_bytes, rcb_slot, backing)
    # For each destination stage record the last fence before each epoch.
    # Dispatch-facing barriers do not retire hazards facing later blits.
    raw = [-1, -1]
    war = [-1, -1]
    blit = -1
    fences = []
    certs: list[Proofs] = []
    # Keep the exact authorization with each span through both sweeps.
    intervals: dict[int, list[tuple[int, int, int, AccessMode, Tag, RuntimePair | None]]] = defaultdict(list)
    mutable = set()
    scheduled = []
    previous_pdl = False
    for k, epoch in enumerate(scheduled_epochs):
        if not epoch.ops:
            raise ValueError("empty epoch")
        compute = isinstance(epoch.ops[0], LaunchNode)
        if (epoch.concurrent != (compute and len(epoch.ops) > 1)
                or any(isinstance(op, LaunchNode) != compute for op in epoch.ops)):
            raise ValueError("invalid concurrent epoch")
        if (epoch.pre_barrier is _PDL or any(isinstance(op, LaunchNode) and op.pdl_overlap
                                             for op in epoch.ops)) and (epoch.concurrent or not compute):
            raise ValueError("PDL requires a serial dispatch")
        if epoch.pre_barrier is _BLIT and not compute:
            raise ValueError("BLIT_TO_DISPATCH requires a dispatch")
        if epoch.pre_barrier is _PDL and not epoch.ops[0].pdl_overlap:
            raise ValueError("PDL requires an opted-in dispatch")
        if epoch.pre_barrier is _PDL and not previous_pdl:
            raise ValueError("missing device visibility or execution barrier: "
                             "PDL requires an immediately preceding opted-in dispatch")
        previous_pdl = compute and not epoch.concurrent and epoch.ops[0].pdl_overlap
        if epoch.pre_barrier in (_RAW, _BLIT):
            raw[compute] = war[compute] = k
            if compute and epoch.pre_barrier is _BLIT:
                blit = k
        elif epoch.pre_barrier is _WAR:
            war[compute] = k
        fences.append((raw[compute], war[compute], blit, epoch.pre_barrier is _PDL))
        if epoch.partition_proofs and not epoch.concurrent:
            raise ValueError("nonconcurrent partition proof")
        if runtime is not None:
            pairs = runtime.step(epoch)
            proofs = runtime.proofs
            physical_proofs = runtime.backing_proofs
            for pair in pairs:
                pair.check_scope(epoch.epoch_id, proofs)
        else:
            pairs = ()
            visible = set()
            for p in epoch.partition_proofs:
                src = ids.get(p.source_op_id)
                if src is not None and 0 <= positions[src] < (
                        raw[compute] if isinstance(ops[src], LaunchNode) else blit):
                    visible.add(p.source_op_id)
            proofs = _proofs(epoch, slots, cache_line_bytes, visible)
            physical_proofs = _backing_proofs(proofs, backing)
        certs.append(physical_proofs)
        owners: dict[tuple[str, int], set[int]] = defaultdict(set)
        lines: dict[int, list[tuple[int, int, int, int, Tag, RuntimePair | None]]] = defaultdict(list)
        for op in epoch.ops:
            i = ids.get(op.op_id)
            if i is None or op != ops[i] or positions[i] >= 0:
                raise ValueError("duplicate, modified or unexpected operation")
            positions[i] = k
            scheduled.append(op)
            for s, lo, hi, m, tag in _effects(op, slots, rcb_slot):
                if not 0 <= lo < hi <= slots[s].nbytes:
                    raise ValueError("invalid byte interval")
                pair = None
                if tag is not None:
                    # Certify the original slot first. Each backing/domain key
                    # below then identifies exactly one authorized logical slot.
                    pair = _certify_span(op.op_id, s, lo, hi, m, tag, proofs, pairs)
                    owners[tag[0], backing.get(s, s)].add(tag[1])
                s = backing.get(s, s)
                intervals[s].append((lo, hi, i, m, tag, pair))
                if m is _READ:
                    continue
                mutable.add(s)
                if check_cache_lines and epoch.concurrent:
                    first = lo // cache_line_bytes
                    stop = (hi + cache_line_bytes - 1) // cache_line_bytes
                    for j, a, b, end, part, prior_pair in lines[s]:
                        if (i != j and first < end and a // cache_line_bytes < stop
                                and not (pair is not None and pair == prior_pair)
                                and not _disjoint_by_proof(s, lo, hi, tag, a, b, part, physical_proofs)):
                            raise ValueError("concurrent writes share a cache line")
                    lines[s].append((i, lo, hi, stop, tag, pair))
        for key, p in physical_proofs.items():
            if owners[key] != set(p.partition_ids):
                raise ValueError("incomplete partition")
    if -1 in positions:
        raise ValueError("missing operation")
    if ltw_slab_slot >= 0:
        _check_slab(scheduled, slots, ltw_slab_slot)
    for a, b in _fixed_edges(fixed_deps, len(ops)):
        if not (0 <= a < len(ops) and 0 <= b < len(ops) and positions[a] < positions[b]):
            raise ValueError("fixed order violation")

    counts = {"RAW": 0, "WAR": 0, "WAW": 0}
    for s in mutable:
        active = []
        for lo, hi, i, m, tag, pair in sorted(intervals[s], key=lambda x: x[0]):
            active = [entry for entry in active if entry[1] > lo]
            for a, b, j, n, part, prior_pair in active:
                if i == j or m is n is _READ:
                    continue
                if positions[i] == positions[j]:
                    if (pair is not None and pair == prior_pair
                            or _disjoint_by_proof(s, lo, hi, tag, a, b, part, certs[positions[i]])):
                        continue
                    raise ValueError("conflicting concurrent bindings")
                if (i < j) != (positions[i] < positions[j]):
                    raise ValueError("inverted byte dependency")
                before, after = (m, n) if i < j else (n, m)
                src, dst = (i, j) if i < j else (j, i)
                strong, weak, transfer, pdl = fences[positions[dst]]
                barrier = weak if before is _READ else strong
                if isinstance(ops[dst], LaunchNode) and not isinstance(ops[src], LaunchNode):
                    barrier = transfer
                if positions[src] >= barrier and not (
                        pdl and before is not _READ and after is _READ
                        and positions[src] == positions[dst] - 1
                        and isinstance(ops[src], LaunchNode) and ops[src].pdl_overlap
                        and isinstance(ops[dst], LaunchNode) and ops[dst].pdl_overlap):
                    raise ValueError("missing device visibility or execution barrier")
                counts["WAR" if before is _READ else "RAW" if after is _READ else "WAW"] += 1
            active.append((lo, hi, i, m, tag, pair))
    return dict(multiset_equal=True, hazard_violations=0, concurrent_conflicts=0,
                proof_exceptions=sum(map(len, certs)), fixed_edge_violations=0,
                edges_checked=counts)


@dataclass(frozen=True, slots=True)
class _Use:
    epoch: int
    op: int
    arg: int
    lo: int
    hi: int
    mode: AccessMode
    movable: bool
    pinned: bool = False


def _scratch_uses(epochs: Sequence[EpochStep], slots: Slots):
    """Index scratch effects once, keeping proof producers and witnesses fixed."""
    scratch = {s.slot_id: s for s in slots if s.storage is StorageClass.SCRATCH_TEMP}
    by_slot = {s: defaultdict(list) for s in scratch}
    sources = {p.source_op_id for e in epochs for p in e.partition_proofs if p.source_op_id}
    starts = []
    start = 0
    for k, epoch in enumerate(epochs):
        if epoch.pre_barrier in (_RAW, _BLIT, _PDL):
            start = k
        starts.append(start)
        if epoch.pre_barrier is _WAR:
            start = k
        for j, op in enumerate(epoch.ops):
            if not isinstance(op, LaunchNode):
                for s, lo, hi, m, _ in _effects(op, ()):
                    if s in scratch:
                        by_slot[s][k].append(_Use(k, j, -1, lo, hi, m, False))
                continue
            pinned = op.op_id in sources or op.kernel_id.startswith(_ANCHORS)
            fixed = (pinned or epoch.partition_proofs or op.pdl_overlap
                     or op.conditional is not None or op.work_window is not None)
            for a, b in enumerate(op.bindings):
                slot = scratch.get(b.slot_id)
                if slot is None:
                    continue
                effects = expand_binding_effects(slot, b)
                for lo, hi, m, tag in effects:
                    movable = (not fixed and b.nbytes > 0 and len(effects) == 1 and m is b.access
                               and lo == b.byte_offset and hi == lo + b.nbytes and tag is None)
                    by_slot[b.slot_id][k].append(_Use(k, j, a, lo, hi, m, movable, pinned))
    return by_slot, starts


class _ScratchIndex:
    """A segment tree over populated epochs, with one bit per elementary byte range."""

    def __init__(self, rows: dict[int, list[_Use]]):
        self.epochs = tuple(rows)
        self.rows = tuple(rows.values())
        self.points = sorted({p for row in self.rows for u in row for p in (u.lo, u.hi)})
        index = {p: i for i, p in enumerate(self.points)}
        self.bits = {(u.lo, u.hi): (1 << index[u.hi]) - (1 << index[u.lo])
                     for row in self.rows for u in row}
        n = len(self.rows)
        self.base = 1 << (n - 1).bit_length()
        self.tree = [0] * (2 * self.base)
        self.live_out = [0] * n
        self.pinned = live = 0
        for i in reversed(range(n)):
            self.live_out[i] = live
            reads = kills = touched = 0
            for u in self.rows[i]:
                bits = self.bits[u.lo, u.hi]
                touched |= bits
                if u.pinned:
                    self.pinned |= bits
                if u.mode is not _WRITE:  # atomics also consume their previous value
                    reads |= bits
                elif u.movable:
                    kills |= bits
            live = (live & ~kills) | reads
            self.tree[self.base + i] = touched
        for i in reversed(range(1, self.base)):
            self.tree[i] = self.tree[2 * i] | self.tree[2 * i + 1]

    def _overlaps(self, start: int, bits: int, node: int, lo: int, hi: int):
        if hi <= start or not self.tree[node] & bits:
            return
        if hi - lo == 1:
            yield self.rows[lo]
            return
        mid = (lo + hi) // 2
        yield from self._overlaps(start, bits, node * 2, lo, mid)
        yield from self._overlaps(start, bits, node * 2 + 1, mid, hi)

    def consumers(self, i: int, producer: _Use, bits: int) -> list[_Use]:
        """Follow exact reads to the next full kill, skipping unrelated subtrees."""
        found = []
        for row in self._overlaps(i, bits, 1, 0, self.base):
            killed = False
            for u in row:
                if u is producer or u.hi <= producer.lo or u.lo >= producer.hi:
                    continue
                if u.epoch == producer.epoch or not u.movable:
                    return []
                if u.mode is _WRITE and u.lo <= producer.lo and u.hi >= producer.hi:
                    killed = True
                elif u.mode is _READ and u.lo == producer.lo and u.hi == producer.hi:
                    found.append(u)
                else:
                    return []
            if killed:
                if found and found[-1].epoch == row[0].epoch:
                    return []
                break
        return found

    def occupied(self, start: int, end: int) -> int:
        """Union all effects in the inclusive window with values live at its exit."""
        bits = self.pinned | self.live_out[end]
        left, right = self.base + start, self.base + end + 1
        while left < right:
            if left & 1:
                bits |= self.tree[left]
                left += 1
            if right & 1:
                right -= 1
                bits |= self.tree[right]
            left //= 2
            right //= 2
        return bits

    def ranges(self, bits: int):
        """Sweep contiguous occupied runs in byte order without expanding slot bytes."""
        while bits:
            first = bits & -bits
            bits += first
            stop = bits & -bits
            yield self.points[first.bit_length() - 1], self.points[stop.bit_length() - 1]
            bits -= stop


def _possible_war(rows: dict[int, list[_Use]], starts: list[int], capacity: int) -> bool:
    """A read envelope suffices to rule out most tapes before building the index."""
    lo, hi = capacity, 0
    for k, row in rows.items():
        if starts[k] < k and lo < hi:
            for u in row:
                if u.movable and u.mode is _WRITE and u.lo < hi and lo < u.hi:
                    return True
        if k + 1 == len(starts) or starts[k + 1] > k:
            lo, hi = capacity, 0
            continue
        if starts[k + 1] == k:
            lo, hi = capacity, 0
        for u in row:
            if u.mode is _READ:
                lo, hi = min(lo, u.lo), max(hi, u.hi)
    return False


def _scratch_colors(rows: dict[int, list[_Use]], starts: list[int], capacity: int, line: int):
    if not _possible_war(rows, starts, capacity):
        return
    index = _ScratchIndex(rows)
    active = []
    reads = writes = 0
    for i, (k, row) in enumerate(rows.items()):
        if not i or index.epochs[i - 1] < starts[k]:
            reads = writes = 0
        for u in row:
            if u.mode is not _WRITE or not u.movable:
                continue
            bits = index.bits[u.lo, u.hi]
            if not bits & reads or bits & (writes | index.pinned):
                continue
            uses = index.consumers(i, u, bits)
            if not uses:
                continue
            start = bisect_left(index.epochs, starts[k])
            end = bisect_left(index.epochs, uses[-1].epoch)
            # Keep original accesses reserved. Only new locations need dynamic
            # bookkeeping, and window starts advance monotonically across fences.
            active = [item for item in active if item[2] >= start]
            occupied = index.ranges(index.occupied(start, end))
            size = u.hi - u.lo
            offset = 0
            for lo, hi in merge(occupied, ((a, b) for a, b, _ in active)):
                if offset + size <= lo // line * line:
                    break
                offset = max(offset, (hi + line - 1) // line * line)
            if offset + size <= capacity:
                insort(active, (offset, offset + size, end))
                yield u, uses, offset
        if k + 1 < len(starts) and starts[k + 1] == k:
            reads = writes = 0
        for u in row:
            if u.mode is _READ:
                reads |= index.bits[u.lo, u.hi]
            else:
                writes |= index.bits[u.lo, u.hi]


def eliminate_scratch_war_aliases(
    epochs: Iterable[EpochStep], slots: Slots, *, cache_line_bytes: int = 128,
    max_extra_bytes: int = 0, alias_groups: AliasGroups = (),
) -> tuple[tuple[EpochStep, ...], tuple[WarRelocation, ...]]:
    """Rename bounded scratch values causing execution waits, within existing capacity.

    The returned tape keeps the original grouping. Rebuild barriers after this
    pass. A positive budget never authorizes growth of the immutable slots.
    """
    if max_extra_bytes < 0 or cache_line_bytes < 1:
        raise ValueError("invalid relocation budget or alignment")
    original = tuple(epochs)
    slots = tuple(slots)
    # A logical slot's local liveness index cannot prove free space in an
    # aliased allocation. Pin every member, including the representative.
    pinned = {member for slot, root in _backing_slots(alias_groups).items() if slot != root
              for member in (slot, root)}
    key = _session.key("war", (original, slots), line=cache_line_bytes, budget=max_extra_bytes,
                       pinned=tuple(sorted(pinned)))
    cached = _session.get(key)
    if cached is not None:
        return cached if cached[1] else (original, ())
    result = list(original)
    by_slot, starts = _scratch_uses(original, slots)
    moves = []
    for slot in slots:
        rows = by_slot.get(slot.slot_id)
        if not rows or slot.slot_id in pinned:
            continue
        for producer, uses, offset in _scratch_colors(rows, starts, slot.nbytes, cache_line_bytes):
            names = []
            for u in (producer, *uses):
                current = result[u.epoch]
                ops = list(current.ops)
                op = ops[u.op]
                if not isinstance(op, LaunchNode):
                    raise ValueError("unaddressable scratch use")
                names.append(op.op_id)
                bindings = list(op.bindings)
                bindings[u.arg] = replace(bindings[u.arg], byte_offset=offset)
                ops[u.op] = replace(op, bindings=tuple(bindings))
                result[u.epoch] = replace(current, ops=tuple(ops))
            moves.append(WarRelocation(slot.slot_id, producer.lo, offset, producer.hi - producer.lo,
                                       names[0], tuple(names[1:])))
    renamed = (tuple(result) if moves else original), tuple(moves)
    _session.put(key, (original, slots), renamed)
    return renamed


def _copy_stats(stats):
    return replace(stats, barrier_counts=stats.barrier_counts.copy())


def schedule_annotated_epochs(
    epochs: Iterable[EpochStep], slots: Slots, *, kernels=None, bucket_m=1,
    alias_groups: AliasGroups = (),
    rcb_slot=-1, ltw_slab_slot=-1, cache_line_bytes: int = 128,
    annotate_spans: bool = True, eliminate_war: bool = True,
    layout_map: Mapping[str, tuple[int, int, int]] | None = None,
    arena: Arena | Mapping[str, object] | None = None, **schedule_options,
) -> tuple[ScheduleDagResult, tuple[WarRelocation, ...]]:
    """Audit against the renamed source operands, before any reordering."""
    epochs, slots = tuple(epochs), tuple(slots)
    if kernels is not None and not isinstance(kernels, Mapping):
        kernels = tuple(kernels)
    bounds = dict(rcb_slot=rcb_slot, ltw_slab_slot=ltw_slab_slot, cache_line_bytes=cache_line_bytes,
                  alias_groups=alias_groups)
    inputs = epochs, slots
    key = _session.key("verified", inputs, kernels=kernels, bucket_m=bucket_m,
                       annotate_spans=annotate_spans, eliminate_war=eliminate_war,
                       layout_map=layout_map, arena=arena, **bounds, **schedule_options)
    cached = _session.get(key)
    if cached is not None:
        result, moves = cached
        return replace(result, stats=_copy_stats(result.stats)), moves
    moves = ()
    if annotate_spans or layout_map is not None or arena is not None:
        epochs = annotate_epochs_bytespans(epochs, slots, kernels=kernels, bucket_m=bucket_m,
                                           layout_map=layout_map, arena=arena)
    if eliminate_war:
        epochs, moves = eliminate_scratch_war_aliases(epochs, slots, cache_line_bytes=cache_line_bytes,
                                                     alias_groups=alias_groups)
    result = schedule_dag(epochs, slots, kernels=kernels, **bounds, **schedule_options)
    verify_dag_schedule(result.orig_ops, result.epochs, slots, kernels=kernels,
                        fixed_deps=result.dependencies, **bounds)
    result = replace(result, stats=replace(result.stats, war_relocations=len(moves)))
    _session.put(key, inputs, (result, moves))
    return replace(result, stats=_copy_stats(result.stats)), moves


def reschedule_execution_plan_with_stats(
    plan, profile_or_hw: Target | None = None, *, preserve_pdl: bool = True,
    allow_reorder: bool = True, cost_guided: bool = True, force_direct: bool = True,
    cache_line_bytes: int = 128, eliminate_war: bool = False, annotate_spans: bool = False,
    layout_map=None, arena=None, sim: SelkieSim | None = None, op_specs: Specs | None = None,
    fixed_fence_prefixes: Sequence[str] | None = None, max_concurrent_per_epoch: int | None = None,
    **verification,
):
    """Return a verified tape, schedule statistics and scratch relocations."""
    options = dict(cache_line_bytes=cache_line_bytes, annotate_spans=annotate_spans,
                   eliminate_war=eliminate_war, layout_map=layout_map, arena=arena,
                   profile_or_hw=profile_or_hw, preserve_pdl=preserve_pdl,
                   allow_reorder=allow_reorder, cost_guided=cost_guided, sim=sim,
                   op_specs=op_specs, fixed_fence_prefixes=fixed_fence_prefixes,
                   max_concurrent_per_epoch=max_concurrent_per_epoch)
    key = _session.key("plan", (plan,), **options, force_direct=force_direct, **verification)
    cached = _session.get(key)
    if cached is not None:
        rebuilt, stats, moves = cached
        return rebuilt, _copy_stats(stats), moves
    alias_groups = _plan_alias_groups(plan)
    result, moves = schedule_annotated_epochs(
        plan.epochs, plan.slots, kernels=plan.kernels, bucket_m=plan.bucket_m,
        rcb_slot=plan.rcb_slot, ltw_slab_slot=plan.ltw_slab_slot, alias_groups=alias_groups, **options)
    rebuilt = plan.with_epochs(result.epochs, cache_line_bytes=cache_line_bytes,
                               force_direct=force_direct, **verification)
    stats = replace(result.stats, barrier_counts=dict(Counter(e.pre_barrier.name for e in rebuilt.epochs)))
    _session.put(key, (plan,), (rebuilt, stats, moves))
    return rebuilt, _copy_stats(stats), moves


def reschedule_execution_plan(
    plan, profile_or_hw: Target | None = None, *, preserve_pdl: bool = True,
    allow_reorder: bool = True, cost_guided: bool = True, force_direct: bool = True,
    cache_line_bytes: int = 128, eliminate_war: bool = False, annotate_spans: bool = False,
    layout_map=None, arena=None, sim: SelkieSim | None = None, op_specs: Specs | None = None,
    fixed_fence_prefixes: Sequence[str] | None = None, max_concurrent_per_epoch: int | None = None,
    **verification,
):
    """Refine an existing allocation, schedule it, then rebuild and audit the tape."""
    rebuilt, _, _ = reschedule_execution_plan_with_stats(
        plan, profile_or_hw, preserve_pdl=preserve_pdl, allow_reorder=allow_reorder,
        cost_guided=cost_guided, force_direct=force_direct, cache_line_bytes=cache_line_bytes,
        eliminate_war=eliminate_war, annotate_spans=annotate_spans, layout_map=layout_map,
        arena=arena, sim=sim, op_specs=op_specs, fixed_fence_prefixes=fixed_fence_prefixes,
        max_concurrent_per_epoch=max_concurrent_per_epoch, **verification)
    return rebuilt

