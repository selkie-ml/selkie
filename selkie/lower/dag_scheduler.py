"""Byte-accurate list scheduling and independent execution-tape audits."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from math import prod
from time import perf_counter

from ..hw_knowledge import HardwareKnowledge
from ..ir import AccessMode
from ..sim import OpSpec, SelkieSim
from ..target import TargetProfile
from .bytespan_annotator import Arena, annotate_epochs_bytespans
from .execution_ir import (
    BarrierKind, BufferSlot, CopyNode, EpochStep,
    FillNode, KernelArtifactRef, LaunchNode, PartitionProof, StorageClass,
    _disjoint_by_proof, _span_partition_certified, expand_binding_effects, verify_partition_proof,
)
from .hw_solver import SyncEdgeQuery, SyncStrategy, select_sync_strategy

Op = LaunchNode | FillNode | CopyNode
Slots = Sequence[BufferSlot]
Tag = tuple[str, int] | None
Effect = tuple[int, int, int, AccessMode, Tag]
Proofs = dict[tuple[str, int], PartitionProof]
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


def _proofs(epoch: EpochStep, slots: Slots, line: int, prior: set[str] | None) -> Proofs:
    proofs: Proofs = {}
    for proof in epoch.partition_proofs:
        key = proof.domain, proof.slot_id
        if key in proofs or not epoch.concurrent:
            raise ValueError("duplicate or nonconcurrent partition proof")
        # Standalone splitting lacks the producer context. Full tapes check it.
        visible = prior if prior is not None else {proof.source_op_id}
        verify_partition_proof(proof, slots[proof.slot_id], line_bytes=line, prior_op_ids=visible)
        proofs[key] = proof
    return proofs


def _conflict(left: Sequence[Effect], right: Sequence[Effect], line: int, proofs: Proofs) -> bool:
    for s, lo, hi, m, t in left:
        for v, a, b, n, u in right:
            if s != v or m is n is _READ:
                continue
            if (lo < b and a < hi or
                    m is not _READ and n is not _READ and lo // line < (b + line - 1) // line
                    and a // line < (hi + line - 1) // line):
                if not _disjoint_by_proof(s, lo, hi, t, a, b, u, proofs):
                    return True
    return False


def split_aliased_quotient_epoch(
    epoch: EpochStep, slots: Slots, *, cache_line_bytes: int = 128,
) -> tuple[tuple[EpochStep, ...], int]:
    """Split conflicts, contracting certified co-writers into indivisible groups."""
    if cache_line_bytes < 1:
        raise ValueError("invalid cache line size")
    if not epoch.concurrent:
        return (epoch,), 0
    if not epoch.ops:
        raise ValueError("empty epoch")
    proofs = _proofs(epoch, slots, cache_line_bytes, None)
    rows = [tuple(_effects(op, slots)) for op in epoch.ops]
    owners: dict[tuple[str, int], set[int]] = defaultdict(set)
    for i, row in enumerate(rows):
        for s, lo, hi, _, tag in row:
            if tag is not None:
                if not _span_partition_certified(s, lo, hi, tag, proofs):
                    raise ValueError("uncertified partition")
                owners[tag[0], s].add(i)
    if owners.keys() != proofs.keys():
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
            if _conflict(row, rows[j], cache_line_bytes, proofs):
                edges[roots[i]].add(roots[j])
    if not any(edges.values()) and len(rows) > 1:
        return (epoch,), 0
    result = []
    while edges:
        ready = {k for k, preds in edges.items() if not preds}
        if not ready:
            raise ValueError("conflicting partition group")
        ops = tuple(op for op, k in zip(epoch.ops, roots) if k in ready)
        certificates = tuple(p for key, p in proofs.items() if roots[min(owners[key])] in ready)
        result.append(EpochStep(epoch.epoch_id + len(result), len(ops) > 1,
                                _NONE if result else epoch.pre_barrier,
                                () if result else epoch.barrier_slots, ops, certificates))
        edges = {k: v - ready for k, v in edges.items() if k not in ready}
    return tuple(result), len(result) - 1


def guard_concurrent_quotient_splits(
    epochs: Iterable[EpochStep], slots: Slots, *, cache_line_bytes: int = 128,
) -> tuple[tuple[EpochStep, ...], int]:
    """Recheck physical aliases after allocation, before rebuilding barriers."""
    if cache_line_bytes < 1:
        raise ValueError("invalid cache line size")
    out: list[EpochStep] = []
    count = 0
    for epoch in epochs:
        if epoch.concurrent:
            pieces, extra = split_aliased_quotient_epoch(epoch, slots, cache_line_bytes=cache_line_bytes)
            count += extra
        else:
            pieces = (epoch,)
        for piece in pieces:
            out.append(piece if piece.epoch_id == len(out) else replace(piece, epoch_id=len(out)))
    return tuple(out), count


@dataclass(frozen=True, slots=True)
class _Coordinates:
    rows: tuple[tuple[Effect, ...], ...]
    cells: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    slot_at: tuple[int, ...]
    masks: tuple[tuple[int, int], ...]
    slot_masks: dict[int, int]
    boundary_lines: tuple[int, ...]


def _coordinates(ops: tuple[Op, ...], slots: tuple[BufferSlot, ...], rcb: int,
                 line: int) -> _Coordinates:
    """Resolve half-open ranges to elementary intervals in mutable slots."""
    rows = tuple(tuple(_effects(op, slots, rcb)) for op in ops)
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


@dataclass(frozen=True, slots=True, eq=False)
class _Tape:
    """Identity key for immutable descriptors, avoiding deep hashes of large witnesses."""
    epochs: tuple[EpochStep, ...]
    slots: tuple[BufferSlot, ...]

    def __hash__(self) -> int:
        return hash((id(self.epochs), id(self.slots)))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Tape) and self.epochs is other.epochs and self.slots is other.slots


@lru_cache(maxsize=4)
def _prepare(tape: _Tape, rcb: int, line: int) -> tuple[
    tuple[EpochStep, ...], int, tuple[Op, ...], _Coordinates,
]:
    """Cache only allocation facts. Rebuild the DAG and list schedule on every call."""
    epochs, splits = guard_concurrent_quotient_splits(tape.epochs, tape.slots, cache_line_bytes=line)
    ops = tuple(op for epoch in epochs for op in epoch.ops)
    return epochs, splits, ops, _coordinates(ops, tape.slots, rcb, line)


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
          global_fences: set[int],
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
            if ops[first].op_id in sources:
                pending_compute.add(ops[first].op_id)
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
        affected = []
        while hazards:
            s = layout.slot_at[hazards.bit_length() - 1]
            affected.append(s)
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
    tape = _Tape(tuple(epochs), tuple(slots))
    epochs, splits, ops, layout = _prepare(tape, rcb_slot, cache_line_bytes)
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
    required: dict[int, BarrierKind] = {}
    last_pdl = max((n for n, e in enumerate(epochs) if e.pre_barrier is _PDL),
                   default=-1) if preserve_pdl else -1
    i = 0
    for n, epoch in enumerate(epochs):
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
        # An earlier explicit fence may be the only visibility edge from an
        # ordinary launch to a later PDL consumer. Preserve that boundary.
        if not epoch.barrier_slots and epoch.pre_barrier in (_RAW, _WAR, _BLIT):
            global_fences.add(i)
            required[i] = epoch.pre_barrier
        if n <= last_pdl and epoch.pre_barrier is not _NONE:
            required[i] = epoch.pre_barrier
            if epoch.pre_barrier is _PDL:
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
    result, order = _emit(groups, ops, layout, required, certificates, global_fences)
    counts = Counter(e.pre_barrier.name for e in result)
    if splits:
        # Guarding a quotient may move independent siblings around a witness.
        # Report edges and indices in the caller's original numbering.
        ops = tuple(op for e in tape.epochs for op in e.ops)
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
    rcb_slot: int = -1, ltw_slab_slot: int = -1, cache_line_bytes: int = 128,
    fixed_deps: Sequence[Iterable[int] | int] | Mapping[int, Iterable[int]] | None = None,
    check_cache_lines: bool = True,
) -> dict[str, object]:
    """Audit every overlapping pair by an independent address-ordered sweep.

    Fixed predecessors can be supplied as result.dependencies, bit masks or
    a mapping from destination to source indices. No compressed cells, ready
    lists or scheduler hazard summaries participate in the audit.
    """
    if cache_line_bytes <= 0:
        raise ValueError("invalid cache line size")
    ops = tuple(orig_ops)
    ids = {op.op_id: i for i, op in enumerate(ops)}
    if len(ids) != len(ops):
        raise ValueError("duplicate input op")
    positions = [-1] * len(ops)
    serial: set[str] = set()
    certs: list[Proofs] = []
    # (start, end, original op, access mode, partition)
    intervals: dict[int, list[tuple[int, int, int, AccessMode, Tag]]] = defaultdict(list)
    mutable = set()
    scheduled = []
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
        proofs = _proofs(epoch, slots, cache_line_bytes, serial)
        certs.append(proofs)
        owners: dict[tuple[str, int], set[int]] = defaultdict(set)
        lines: dict[int, list[tuple[int, int, int, int, Tag]]] = defaultdict(list)
        for op in epoch.ops:
            i = ids.get(op.op_id)
            if i is None or op != ops[i] or positions[i] >= 0:
                raise ValueError("duplicate, modified or unexpected operation")
            positions[i] = k
            scheduled.append(op)
            for s, lo, hi, m, tag in _effects(op, slots, rcb_slot):
                if not 0 <= lo < hi <= slots[s].nbytes:
                    raise ValueError("invalid byte interval")
                if tag is not None:
                    if not _span_partition_certified(s, lo, hi, tag, proofs):
                        raise ValueError("uncertified partition")
                    owners[tag[0], s].add(tag[1])
                intervals[s].append((lo, hi, i, m, tag))
                if m is _READ:
                    continue
                mutable.add(s)
                if check_cache_lines and epoch.concurrent:
                    first = lo // cache_line_bytes
                    stop = (hi + cache_line_bytes - 1) // cache_line_bytes
                    for j, a, b, end, part in lines[s]:
                        if (i != j and first < end and a // cache_line_bytes < stop
                                and not _disjoint_by_proof(s, lo, hi, tag, a, b, part, proofs)):
                            raise ValueError("concurrent writes share a cache line")
                    lines[s].append((i, lo, hi, stop, tag))
        for key, p in proofs.items():
            if owners[key] != set(p.partition_ids):
                raise ValueError("incomplete partition")
        if not epoch.concurrent:
            serial.update(op.op_id for op in epoch.ops)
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
        for lo, hi, i, m, tag in sorted(intervals[s], key=lambda x: x[0]):
            active = [entry for entry in active if entry[1] > lo]
            for a, b, j, n, part in active:
                if i == j or m is n is _READ:
                    continue
                if positions[i] == positions[j]:
                    if _disjoint_by_proof(s, lo, hi, tag, a, b, part, certs[positions[i]]):
                        continue
                    raise ValueError("conflicting concurrent bindings")
                if (i < j) != (positions[i] < positions[j]):
                    raise ValueError("inverted byte dependency")
                before, after = (m, n) if i < j else (n, m)
                counts["WAR" if before is _READ else "RAW" if after is _READ else "WAW"] += 1
            active.append((lo, hi, i, m, tag))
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


def _scratch_uses(epochs: Sequence[EpochStep], slot: BufferSlot) -> list[list[_Use]]:
    rows: list[list[_Use]] = [[] for _ in epochs]
    for k, epoch in enumerate(epochs):
        for j, op in enumerate(epoch.ops):
            if not isinstance(op, LaunchNode):
                for s, lo, hi, m, _ in _effects(op, ()):
                    if s == slot.slot_id:
                        rows[k].append(_Use(k, j, -1, lo, hi, m, False))
                continue
            for a, b in enumerate(op.bindings):
                if b.slot_id != slot.slot_id:
                    continue
                effects = expand_binding_effects(slot, b)
                for lo, hi, m, tag in effects:
                    movable = (b.nbytes > 0 and len(effects) == 1 and m is b.access
                               and lo == b.byte_offset and hi == lo + b.nbytes and tag is None)
                    rows[k].append(_Use(k, j, a, lo, hi, m, movable))
    return rows


def _consumers(rows: list[list[_Use]], producer: _Use) -> list[_Use]:
    """Stop at a full overwrite. Reject mixed, partial or unaddressable uses."""
    found = []
    for row in rows[producer.epoch:]:
        killed = False
        for u in row:
            if u is producer or u.hi <= producer.lo or u.lo >= producer.hi:
                continue
            if u.epoch == producer.epoch:
                return []
            if u.mode is _WRITE and u.movable and u.lo <= producer.lo and u.hi >= producer.hi:
                killed = True
            elif (u.mode is _READ and u.movable
                  and (u.lo, u.hi) == (producer.lo, producer.hi)):
                found.append(u)
            else:
                return []
        if killed:
            break
    return found


def _first_fit(rows: list[list[_Use]], start: int, end: int, capacity: int,
               size: int, line: int) -> int | None:
    """Exclude every access in the window and values live through its exit.

    Walking backwards kills only bytes definitely overwritten before the
    next read. A partitioned or implicit write cannot prove a full kill.
    """
    live: set[tuple[int, int]] = set()
    for row in reversed(rows[end + 1:]):
        for u in row:
            if u.mode is _WRITE and u.movable:
                live = {(a, b) for a, b in live if not (u.lo <= a and b <= u.hi)}
        live.update((u.lo, u.hi) for u in row if u.mode is not _WRITE)
    live.update((u.lo, u.hi) for row in rows[start:end + 1] for u in row)
    offset = 0
    for lo, hi in sorted(live):
        if offset + size <= lo // line * line:
            return offset
        offset = max(offset, (hi + line - 1) // line * line)
    return offset if offset + size <= capacity else None


def eliminate_scratch_war_aliases(
    epochs: Iterable[EpochStep], slots: Slots, *, cache_line_bytes: int = 128,
    max_extra_bytes: int = 0,
) -> tuple[tuple[EpochStep, ...], tuple[WarRelocation, ...]]:
    """Rename bounded scratch values causing execution waits, within existing capacity.

    The returned tape keeps the original grouping. Rebuild barriers after this
    pass. A positive budget never authorizes growth of the immutable slots.
    """
    if max_extra_bytes < 0 or cache_line_bytes < 1:
        raise ValueError("invalid relocation budget or alignment")
    result = list(epochs)
    moves = []
    for slot in slots:
        if slot.storage is not StorageClass.SCRATCH_TEMP:
            continue
        rows = _scratch_uses(result, slot)
        start = 0
        for k, epoch in enumerate(result):
            if epoch.pre_barrier in (_RAW, _BLIT, _PDL):
                start = k
                continue
            for producer in tuple(rows[k]):
                if producer.mode is not _WRITE or not producer.movable:
                    continue
                prior = [u for row in rows[start:k] for u in row
                         if u.lo < producer.hi and producer.lo < u.hi]
                if not prior or any(u.mode is not _READ for u in prior):
                    continue
                uses = _consumers(rows, producer)
                if not uses:
                    continue
                nbytes = producer.hi - producer.lo
                offset = _first_fit(rows, start, uses[-1].epoch, slot.nbytes, nbytes, cache_line_bytes)
                if offset is None:
                    continue
                # Keep the interval graph current for subsequent candidate moves.
                names = []
                for u in [producer, *uses]:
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
                    row = rows[u.epoch]
                    row[row.index(u)] = replace(u, lo=offset, hi=offset + nbytes)
                moves.append(WarRelocation(slot.slot_id, producer.lo, offset, nbytes,
                                           names[0], tuple(names[1:])))
            if epoch.pre_barrier is _WAR:
                start = k
    return tuple(result), tuple(moves)


def schedule_annotated_epochs(
    epochs: Iterable[EpochStep], slots: Slots, *, kernels=(), bucket_m=1,
    rcb_slot=-1, ltw_slab_slot=-1, cache_line_bytes: int = 128,
    annotate_spans: bool = True, eliminate_war: bool = True,
    layout_map: Mapping[str, tuple[int, int, int]] | None = None,
    arena: Arena | Mapping[str, object] | None = None, **schedule_options,
) -> tuple[ScheduleDagResult, tuple[WarRelocation, ...]]:
    """Audit against the renamed source operands, before any reordering."""
    moves = ()
    if not isinstance(kernels, Mapping):
        kernels = tuple(kernels)
    if annotate_spans or layout_map is not None or arena is not None:
        epochs = annotate_epochs_bytespans(epochs, slots, kernels=kernels, bucket_m=bucket_m,
                                           layout_map=layout_map, arena=arena)
    if eliminate_war:
        epochs, moves = eliminate_scratch_war_aliases(epochs, slots, cache_line_bytes=cache_line_bytes)
    bounds = dict(rcb_slot=rcb_slot, ltw_slab_slot=ltw_slab_slot, cache_line_bytes=cache_line_bytes)
    result = schedule_dag(epochs, slots, kernels=kernels, **bounds, **schedule_options)
    verify_dag_schedule(result.orig_ops, result.epochs, slots, fixed_deps=result.dependencies, **bounds)
    return replace(result, stats=replace(result.stats, war_relocations=len(moves))), moves


def reschedule_execution_plan_with_stats(
    plan, profile_or_hw: Target | None = None, *, preserve_pdl: bool = True,
    allow_reorder: bool = True, cost_guided: bool = False, force_direct: bool | None = None,
    cache_line_bytes: int = 128, eliminate_war: bool = True, annotate_spans: bool = True,
    layout_map=None, arena=None, **verification,
):
    """Return a verified tape, schedule statistics and scratch relocations."""
    result, moves = schedule_annotated_epochs(
        plan.epochs, plan.slots, kernels=plan.kernels, bucket_m=plan.bucket_m,
        rcb_slot=plan.rcb_slot, ltw_slab_slot=plan.ltw_slab_slot, cache_line_bytes=cache_line_bytes,
        annotate_spans=annotate_spans, eliminate_war=eliminate_war, layout_map=layout_map, arena=arena,
        profile_or_hw=profile_or_hw, preserve_pdl=preserve_pdl, allow_reorder=allow_reorder,
        cost_guided=cost_guided)
    if force_direct is not None:
        verification["force_direct"] = force_direct
    rebuilt = plan.with_epochs(result.epochs, cache_line_bytes=cache_line_bytes, **verification)
    stats = replace(result.stats, barrier_counts=dict(Counter(e.pre_barrier.name for e in rebuilt.epochs)))
    return rebuilt, stats, moves


def reschedule_execution_plan(
    plan, profile_or_hw: Target | None = None, *, preserve_pdl: bool = True,
    allow_reorder: bool = True, cost_guided: bool = True, force_direct: bool = True,
    cache_line_bytes: int = 128, eliminate_war: bool = False, annotate_spans: bool = False,
    layout_map=None, arena=None, **verification,
):
    """Refine an existing allocation, schedule it, then rebuild and audit the tape."""
    rebuilt, _, _ = reschedule_execution_plan_with_stats(
        plan, profile_or_hw, preserve_pdl=preserve_pdl, allow_reorder=allow_reorder,
        cost_guided=cost_guided, force_direct=force_direct, cache_line_bytes=cache_line_bytes,
        eliminate_war=eliminate_war, annotate_spans=annotate_spans, layout_map=layout_map,
        arena=arena, **verification)
    return rebuilt

