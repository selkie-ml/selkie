"""Static checks for stochastic transitions and their scheduled memory effects."""
from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from operator import itemgetter
from typing import TYPE_CHECKING

from selkie.contracts import VerificationError

from .fidelity import (
    Fidelity, RealizedCreditBudget, SlotSlice, StochasticNode, StochasticTransitionDAG,
    _typing_codes,
)
from .resource_fabric import ResourceFabricGraph, Scope
from .timeline import SyncEdge, TimelineGraph, TimelineNode

if TYPE_CHECKING:
    from selkie.lower.execution_plan import ExecutionPlan

__all__ = (
    "Violation", "AlgebraVerificationReport", "check_stochastic_dag",
    "check_timeline_coherence", "check_forward_progress", "check_pin_capacities",
    "check_static_isolation_timeline", "check_execution_plan_line_aliasing",
    "verify_formal_ir", "assert_formal_ir_valid",
)


@dataclass(frozen=True, slots=True)
class Violation:
    """One failed proof obligation and the operation or scope responsible."""

    code: str
    node_or_scope: str
    detail: str


@dataclass(frozen=True, slots=True)
class AlgebraVerificationReport:
    """Combined diagnostics and the aggregate fidelity of the supplied DAG."""

    ok: bool
    violations: tuple[Violation, ...]
    effective_fidelity: Fidelity | None = None

    @property
    def codes(self) -> tuple[str, ...]:
        """Return violation codes in diagnostic order."""
        return tuple(v.code for v in self.violations)


def _uncovered(
    slot: SlotSlice, span: tuple[int, int], slices: tuple[SlotSlice, ...],
) -> list[tuple[int, int]]:
    """Subtract matching slices from the half-open byte range."""
    cursor, stop = span
    gaps = []
    for start, end in sorted((s.offset, s.offset + s.nbytes) for s in slices
                             if s.slot_id == slot.slot_id and s.storage_kind == slot.storage_kind
                             and s.offset < stop and s.offset + s.nbytes > span[0]):
        if start > cursor:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
        if cursor >= stop:
            return gaps
    gaps.append((cursor, stop))
    return gaps


def _restored_before_exit(
    writer: StochasticNode, slot: SlotSlice, children: dict[str, list[StochasticNode]],
) -> bool:
    """Every route to an exit must refine or overwrite the approximate bytes."""
    full_span = (slot.offset, slot.offset + slot.nbytes)
    pending = [(writer, full_span)]
    seen: set[tuple[str, tuple[int, int]]] = set()
    while pending:
        node, span = pending.pop()
        # A join may receive different gaps from each branch.
        key = (node.node_id, span)
        if key in seen:
            continue
        seen.add(key)
        witness = node.bit_plane_witness
        committed = node.fidelity.kind in ("Z", "P") and not node.is_draft_only
        if witness and witness.coarse_slice_id == slot.slot_id:
            # A partial or invalid refinement cannot count as an exact overwrite.
            if (committed and witness.exact_0ulp_reconstruction
                    and witness.dominates_episode_exit and node.kv_reconstructed
                    and not _uncovered(slot, full_span, node.state_reads)
                    and any(s.slot_id == witness.delta_slice_id for s in node.state_reads)
                    and not _uncovered(slot, full_span, node.state_writes)):
                continue
            committed = False
        gaps = _uncovered(slot, span, node.state_writes) if committed and node.state_writes else (span,)
        successors = children[node.node_id]
        if gaps and not successors:
            return False
        for gap in gaps:
            for child in successors:
                pending.append((child, gap))
    return True


def _record_slots(
    name: str, slices: tuple[SlotSlice, ...], kinds: dict[int, str],
) -> list[Violation]:
    """A physical slot keeps its storage class across all views and both IR layers."""
    errors = []
    for slot in slices:
        prior = kinds.setdefault(slot.slot_id, slot.storage_kind)
        if prior != slot.storage_kind:
            errors.append(Violation("slot_storage_kind_conflict", name,
                                    f"slot {slot.slot_id} is both {prior} and {slot.storage_kind}"))
    return errors


def _credit_violations(credits: tuple[RealizedCreditBudget, ...]) -> tuple[Violation, ...]:
    return tuple(Violation(code, credit.stream_id, "invalid realized stream budget")
                 for credit in credits for code in credit.violations())


def _dag_violations(
    dag: StochasticTransitionDAG, fidelity: Fidelity, kinds: dict[int, str],
) -> tuple[Violation, ...]:
    errors: list[Violation] = []
    if fidelity.kind == "BOTTOM":
        errors.append(Violation("invalid_or_exceeded_fidelity", "dag", fidelity.reason))
    nodes = {node.node_id: node for node in dag.nodes}
    children: dict[str, list[StochasticNode]] = defaultdict(list)
    # A state commit has the same upstream prefix obligation as a verifier,
    # even when its parents are plain transitions.
    prefix_required = {n.node_id for n in dag.nodes if n.verify_mode != "none"}
    rejection = {n.node_id for n in dag.nodes if n.verify_mode == "rejection"}
    for node in reversed(dag.topological_order()):
        rolled_back = node.is_draft_only and node.has_rollback
        if any(s.slot_id in dag.committed_slots or (s.storage_kind == "episode_rw" and not rolled_back)
               for s in node.state_writes):
            prefix_required.add(node.node_id)
        if node.node_id in prefix_required:
            prefix_required.update(node.parents)
        if node.node_id in rejection:
            rejection.update(node.parents)
        for parent in node.parents:
            children[parent].append(node)
    for node in dag.nodes:
        name = node.node_id
        errors.extend(_record_slots(name, node.state_reads + node.state_writes, kinds))
        writes = [s for s in node.state_writes if s.storage_kind == "episode_rw"]
        rolled_back = node.is_draft_only and node.has_rollback
        declared = any(s.slot_id in dag.committed_slots for s in node.state_writes)
        needs_prefix = node.ancestor_mask or name in prefix_required
        if declared and not node.ancestor_mask:
            errors.append(Violation("prefix_invariant_violation", name, "committed write lacks ancestry"))
        elif needs_prefix and not node.prefix_invariant:
            errors.append(Violation("prefix_invariant_violation", name, "coupled non-ancestor rows"))
        if name in rejection and not node.prefix_invariant:
            errors.append(Violation("cross_row_coupling_under_uncoupled_rejection", name,
                                    "rejection depends on a non-ancestor row"))
        if node.fidelity.kind == "A" and not rolled_back:
            for slot in writes:
                if not _restored_before_exit(node, slot, children):
                    errors.append(Violation("unverified_approx_kv_commit", name,
                                            f"slot {slot.slot_id} can reach exit unrefined"))
        if node.is_loop_skip and not node.kv_reconstructed and not rolled_back:
            errors.append(Violation("loop_skip_without_kv_reconstruction", name,
                                    "skipped state must be reconstructed"))
        if (node.is_draft_only and writes and node.is_non_idempotent_state
                and (not node.has_rollback or node.rollback_kind != "shadow_copy")):
            errors.append(Violation("non_idempotent_cursor_rollback", name,
                                    "non-idempotent draft needs a shadow copy"))
        if node.verify_mode in ("rejection", "coupled"):
            errors.extend(Violation(code, name, f"invalid {node.verify_mode} verification")
                          for code in _typing_codes(node, nodes))
        if any(s.storage_kind == "weight_ro" for s in node.state_writes):
            errors.append(Violation("immutable_weight_write", name, "cannot write to read-only weights"))
        mutable = any(s.storage_kind != "weight_ro" for s in node.state_writes)
        if node.has_persistent_write or (mutable and not (node.is_ephemeral_only and node.wipes_on_exit)):
            errors.append(Violation("static_isolation_violation", name, "state may persist past exit"))
    return tuple(errors)


def check_stochastic_dag(
    dag: StochasticTransitionDAG, credits: tuple[RealizedCreditBudget, ...] = (),
) -> tuple[Violation, ...]:
    """Check the error budget, verification contracts and episode state lifetime."""
    return _dag_violations(dag, dag.aggregate_fidelity(), {}) + _credit_violations(credits)


def _timeline_writes(node: TimelineNode) -> tuple[SlotSlice, ...]:
    """Conservatively infer destinations for transfers with unspecified writes."""
    if node.write_slices or not (node.is_blit or node.cross_tg_write):
        return node.write_slices
    return tuple(s for s in node.slot_slices if s.storage_kind != "weight_ro")


def _line_overlaps(ranges: Iterable[tuple[int, int, int, str]], sizes: tuple[int, ...]):
    """Skip peers within reads, atomic writes or one proven write chain per slot.

    With ranges ordered by byte start, they share some line exactly when
    the later start rounds down below the earlier end for at least one size.
    Expand only starts to the earliest such boundary, keeping ends exclusive.
    """
    events = []
    for i, (slot, start, end, kind) in enumerate(ranges):
        lo = min(start - start % size for size in sizes)
        events.append((slot, lo, True, i, kind))
        events.append((slot, end, False, i, kind))
    # Atomic writes still conflict with ordinary reads and writes. Keep
    # them separate so a large reduction never enumerates its own peers.
    groups = {kind: OrderedDict() for kind in ("write", "ordered", "atomic", "read")}
    for _, _, entering, i, kind in sorted(events):
        active = groups[kind]
        if not entering:
            del active[i]
            continue
        for other, peers in groups.items():
            if other == kind and kind != "write":
                continue
            for j in peers:
                yield (i, j) if i > j else (j, i)
        active[i] = None


def _sync_violation(
    edge: SyncEdge, src: TimelineNode, dst: TimelineNode, fabric: ResourceFabricGraph,
    pdl_engines: set[str],
) -> Violation | None:
    """A boundary needs both a sufficient scope and a mechanism that can cross it."""
    if src.engine_id != dst.engine_id:
        minimum = Scope.DEVICE
    elif src.queue_id != dst.queue_id:
        minimum = Scope.ENGINE
    elif src.cb_id != dst.cb_id:
        minimum = Scope.QUEUE
    elif src.lane_id != dst.lane_id and not src.is_fence:
        minimum = Scope.TG
    else:
        minimum = Scope.NONE
    if edge.scope < minimum:
        return Violation("insufficient_sync_scope", dst.op_id,
                         f"dependency from {src.op_id} requires {minimum.name} scope")
    if minimum >= Scope.QUEUE and edge.kind not in ("event", "handoff"):
        return Violation("invalid_sync_mechanism", dst.op_id,
                         f"{edge.kind} cannot synchronize across {minimum.name} boundaries")
    if src.engine_id != dst.engine_id:
        link = fabric.link(src.engine_id, dst.engine_id)
        if not fabric.unified_memory or (link is not None and not link.zero_copy):
            if edge.kind != "handoff" or link is None:
                return Violation("cross_engine_transfer_required", dst.op_id,
                                 f"transfer from {src.engine_id} needs a directed handoff")
    if edge.kind == "pdl" and src.engine_id not in pdl_engines:
        return Violation("unsupported_pdl", dst.op_id, f"engine {src.engine_id} lacks PDL")
    if edge.kind == "blit_to_dispatch" and (not src.is_blit or dst.is_blit):
        return Violation("invalid_sync_mechanism", dst.op_id, "expected a blit followed by a dispatch")
    return None


def _same_exclusive_lane(a: TimelineNode, b: TimelineNode) -> bool:
    return (a.engine_id == b.engine_id and a.queue_id == b.queue_id and a.lane_id == b.lane_id
            and not (a.is_concurrent_epoch or b.is_concurrent_epoch))


def _timeline_slot_violations(timeline: TimelineGraph, kinds: dict[int, str]) -> list[Violation]:
    errors: list[Violation] = []
    for node in timeline.nodes:
        window = node.work_window
        if window is not None and (window.hi <= window.lo or not window.mask):
            errors.append(Violation("empty_work_window", node.op_id,
                                    "prune empty actions before building the timeline"))
        slices = node.slot_slices + node.weight_slices + node.write_slices
        errors.extend(_record_slots(node.op_id, slices, kinds))
    return errors


def check_timeline_coherence(
    timeline: TimelineGraph, fabric: ResourceFabricGraph,
) -> tuple[Violation, ...]:
    """Check physical slot identity, synchronization, visibility and races."""
    return tuple(_timeline_slot_violations(timeline, {})) + _coherence_violations(timeline, fabric)


def _concurrent_siblings(a, b):
    return (a.is_concurrent_epoch and b.is_concurrent_epoch
            and a.cb_id == b.cb_id and a.epoch_id == b.epoch_id)


def _timeline_partition_proofs(timeline, nodes, order, bits, device_visible, line_bytes, errors):
    """Only a device-visible incoming dependency can establish a proof's producer."""
    from selkie.lower.execution_plan import (
        BufferSlot, PartitionProof, StorageClass, _span_partition_certified, verify_partition_proof,
    )

    capacities = dict(timeline.slot_capacities)
    if not capacities:
        # Standalone graphs without explicit slot_capacities infer from witnessed extents.
        for node in order:
            for s in node.slot_slices + node.write_slices + node.weight_slices:
                capacities[s.slot_id] = max(capacities.get(s.slot_id, 0), s.offset + s.nbytes)
    by_node, by_epoch = {}, {}
    for node in order:
        proofs = by_node[node.op_id] = {}
        for proof in node.partition_proofs:
            try:
                if (type(proof) is not PartitionProof or type(proof.slot_id) is not int
                        or proof.slot_id not in capacities):
                    raise VerificationError("invalid partition proof or unknown slot")
                slot = BufferSlot(proof.slot_id, "timeline", StorageClass.SCRATCH_TEMP,
                                  capacities[proof.slot_id])
                source = proof.source_op_id
                prior = set()
                if (type(source) is str and device_visible[node.op_id] & bits.get(source, 0)
                        and not nodes[source].is_fence and not _concurrent_siblings(node, nodes[source])):
                    prior.add(source)
                verify_partition_proof(proof, slot, line_bytes=line_bytes, prior_op_ids=prior)
                key = proof.domain, proof.slot_id
                if key in proofs:
                    raise VerificationError("duplicate partition proof")
                epoch_key = node.cb_id, node.epoch_id, key
                if node.is_concurrent_epoch and by_epoch.setdefault(epoch_key, proof) != proof:
                    raise VerificationError("inconsistent concurrent partition proofs")
                proofs[key] = proof
            except VerificationError as exc:
                errors.append(Violation("invalid_partition_proof", node.op_id, str(exc)))
                # Never grant an exemption from a malformed certificate set.
                proofs.clear()
                break
        if node.is_concurrent_epoch:
            for slices, tags in ((node.slot_slices, node.slot_partitions),
                                 (node.write_slices, node.write_partitions)):
                for s, part in zip(slices, tags):
                    if part is not None and not _span_partition_certified(
                            s.slot_id, s.offset, s.offset + s.nbytes, part, proofs):
                        errors.append(Violation("invalid_partition_proof", node.op_id,
                                                f"uncertified partition on slot {s.slot_id}"))
    return by_node


def _timeline_reads(node):
    """Subtract writes by both slice and tag, retaining aliased explicit reads."""
    parts = node.slot_partitions or (None,) * len(node.slot_slices)
    write_parts = node.write_partitions or (None,) * len(node.write_slices)
    reads = (Counter(zip(node.slot_slices, parts))
             - Counter(zip(node.write_slices, write_parts)))
    yield from reads
    # Weight slices can also be provided independently of slot_slices.
    present = {s for s, _ in reads}
    for weight in dict.fromkeys(node.weight_slices):
        if weight not in present:
            yield weight, None


def _coherence_violations(
    timeline: TimelineGraph, fabric: ResourceFabricGraph,
) -> tuple[Violation, ...]:
    """Check visibility and races over the full partial order, independent of tie order."""
    from selkie.lower.execution_plan import _disjoint_by_proof

    try:
        order = timeline.topological_order()
    except ValueError as exc:
        return (Violation("timeline_cycle", timeline.label, str(exc)),)
    # A launch has no private-cache selector. Require every possible L1 to
    # invalidate and rely only on visibility guaranteed by all of them.
    tiers = fabric.l1_coherence_tiers()
    invalidate_scope = max(t.l1_read_invalidate_scope for t in tiers)
    write_visibility = min(t.l1_write_visibility_scope for t in tiers)
    widths = {t.cache_line_bytes for t in fabric.tiers if t.kind == "hw_cache"}
    if fabric.outer_cache_tier() is None:
        widths.add(fabric.main_tier().cache_line_bytes)
    sizes = tuple(sorted(widths, reverse=True))
    errors: list[Violation] = []
    nodes = timeline.node_map()
    pdl_engines = {e.engine_id for e in fabric.engines if e.has_pdl}
    outgoing: dict[str, list[SyncEdge]] = defaultdict(list)
    for edge in timeline.edges:
        problem = _sync_violation(edge, nodes[edge.src_op], nodes[edge.dst_op], fabric, pdl_engines)
        if problem:
            errors.append(problem)
        else:
            outgoing[edge.src_op].append(edge)

    # Each bit denotes one predecessor. A fence covers every earlier ancestor,
    # and its coverage propagates through weaker edges and joins by union.
    bits = {node.op_id: 1 << i for i, node in enumerate(order)}
    ancestors = dict.fromkeys(bits, 0)
    invalidated = dict.fromkeys(bits, 0)
    group_visible = dict.fromkeys(bits, 0)
    device_visible = dict.fromkeys(bits, 0)
    for node in order:
        op = node.op_id
        if node.uses_pdl and node.engine_id not in pdl_engines:
            errors.append(Violation("unsupported_pdl", op, f"engine {node.engine_id} lacks PDL"))
        preceding = ancestors[op] | bits[op]
        for edge in outgoing[op]:
            dst = edge.dst_op
            ancestors[dst] |= preceding
            invalidated[dst] |= (preceding if edge.scope >= invalidate_scope
                                 else invalidated[op])
            group_visible[dst] |= preceding if edge.scope >= Scope.TG else group_visible[op]
            device_visible[dst] |= preceding if edge.scope >= Scope.DEVICE else device_visible[op]

    proofs = {}
    if any(n.partition_proofs or n.slot_partitions or n.write_partitions for n in order):
        proofs = _timeline_partition_proofs(timeline, nodes, order, bits, device_visible, max(sizes), errors)
    accesses = []
    kinds = []
    last_ordered = {}
    for node in order:
        for i, write in enumerate(_timeline_writes(node)):
            atomic = node.write_atomicity[i] if node.write_atomicity else node.is_atomic
            part = node.write_partitions[i] if node.write_partitions else None
            accesses.append((node, write, atomic, part))
            # Ancestor reachability is transitive. Only extend the chain
            # across validated edges and never include concurrent siblings.
            prev = last_ordered.get(write.slot_id)
            if (not atomic and not node.is_concurrent_epoch
                    and (prev is None or prev == node.op_id or ancestors[node.op_id] & bits[prev])):
                last_ordered[write.slot_id] = node.op_id
                kinds.append("ordered")
            else:
                kinds.append("atomic" if atomic else "write")
    n_writes = len(accesses)
    for node in order:
        # Preserve an explicit read that aliases an identical write. A lifted
        # atomic binding describes only its write, never other reads in the launch.
        atomic_read = node.is_atomic and not node.write_atomicity
        accesses.extend((node, read, atomic_read, part) for read, part in _timeline_reads(node))

    # Keep only diagnostics, not all overlapping pairs. A stable sort restores
    # launch and binding order, including visibility before race for one pair.
    issues = []
    ranges = ((s.slot_id, s.offset, s.offset + s.nbytes, "read" if i >= n_writes else kinds[i])
              for i, (_, s, _, _) in enumerate(accesses))
    for i, j in _line_overlaps(ranges, sizes):
        node, slot, atomic, part = accesses[i]
        writer, write, writer_atomic, writer_part = accesses[j]
        if writer is node:
            continue
        op = node.op_id
        bit = bits[writer.op_id]
        end = slot.offset + slot.nbytes
        overlap = slot.offset < write.offset + write.nbytes and write.offset < end
        siblings = _concurrent_siblings(node, writer)
        if siblings and part is not None and writer_part is not None and all(
            _disjoint_by_proof(slot.slot_id, slot.offset, end, part, write.offset,
                               write.offset + write.nbytes, writer_part, proofs[name])
            for name in (op, writer.op_id)
        ):
            continue
        if i < n_writes:
            if not siblings and ancestors[op] & bit:
                continue
            if overlap and not _same_exclusive_lane(node, writer):
                issues.append((i, j, Violation(
                    "concurrent_write_race", op,
                    f"slot {slot.slot_id} bytes [{slot.offset},{end}) races with {writer.op_id}",
                )))
            elif siblings:
                start = max(slot.offset, write.offset)
                last = min(end, write.offset + write.nbytes) - 1
                line = next(start // size for size in sizes if start // size <= last // size)
                issues.append((i, j, Violation(
                    "cache_line_false_sharing", op,
                    f"slot {slot.slot_id} shares line {line} with {writer.op_id}",
                )))
            continue
        if not siblings and ancestors[writer.op_id] & bits[op]:
            continue
        detail = f"slot {slot.slot_id} written by {writer.op_id}"
        if (slot.coherence == "noncoherent_l1" and invalidate_scope > Scope.NONE
                and not invalidated[op] & bit):
            issues.append((i, j, Violation("noncoh_read_without_l1_invalidate", op, detail)))
        if (slot.coherence == "coherent_device" and write.coherence == "noncoherent_l1"
                and write_visibility < Scope.DEVICE and not group_visible[op] & bit):
            issues.append((i, j, Violation("noncoh_write_without_visibility", op, detail)))
        if (overlap and (siblings or not ancestors[op] & bit) and not _same_exclusive_lane(node, writer)
                and not (atomic and writer_atomic)):
            issues.append((i, j, Violation(
                "concurrent_read_write_race", op,
                f"slot {slot.slot_id} bytes [{slot.offset},{end}) races with write by {writer.op_id}",
            )))
    # Exact byte overlap still races between distinct concurrent atomic writers.
    atomic_writes = [(i, item) for i, item in enumerate(accesses[:n_writes]) if item[2]]
    if len(atomic_writes) >= 2:
        atomic_events = []
        for idx, (_, s, _, _) in atomic_writes:
            atomic_events.append((s.slot_id, s.offset, True, idx))
            atomic_events.append((s.slot_id, s.offset + s.nbytes, False, idx))
        active_atomics = OrderedDict()
        for _, _, entering, idx in sorted(atomic_events):
            if not entering:
                del active_atomics[idx]
                continue
            node, slot, _, part = accesses[idx]
            end = slot.offset + slot.nbytes
            for other_idx in active_atomics:
                writer, write, _, writer_part = accesses[other_idx]
                if writer is node:
                    continue
                siblings = _concurrent_siblings(node, writer)
                if not siblings:
                    continue
                if part is not None and writer_part is not None and all(
                    _disjoint_by_proof(slot.slot_id, slot.offset, end, part, write.offset,
                                       write.offset + write.nbytes, writer_part, proofs[name])
                    for name in (node.op_id, writer.op_id)
                ):
                    continue
                if not _same_exclusive_lane(node, writer):
                    i, j = (idx, other_idx) if idx > other_idx else (other_idx, idx)
                    left, lslot, _, _ = accesses[i]
                    right, _, _, _ = accesses[j]
                    issues.append((i, j, Violation(
                        "concurrent_write_race", left.op_id,
                        f"slot {lslot.slot_id} bytes [{lslot.offset},{lslot.offset + lslot.nbytes}) races with {right.op_id}",
                    )))
            active_atomics[idx] = None
    issues.sort(key=itemgetter(0, 1))
    errors.extend(issue for _, _, issue in issues)
    return tuple(errors)


def check_forward_progress(
    timeline: TimelineGraph, fabric: ResourceFabricGraph,
) -> tuple[Violation, ...]:
    """Every launch needs a known engine and spin pools require device-wide progress."""
    engines = {e.engine_id: e for e in fabric.engines}
    errors = []
    for node in timeline.nodes:
        engine = engines.get(node.engine_id)
        if engine is None:
            errors.append(Violation("unknown_engine", node.op_id, f"unknown engine {node.engine_id}"))
        elif node.is_spin_pool and engine.forward_progress_scope != Scope.DEVICE:
            errors.append(Violation("spin_pool_without_forward_progress", node.op_id,
                                    f"engine {node.engine_id} lacks device-wide progress"))
    return tuple(errors)


def _valid_pin_value(value: float) -> bool:
    return (type(value) is int or (type(value) is float and isfinite(value))) and value >= 0


def check_pin_capacities(
    timeline: TimelineGraph, fabric: ResourceFabricGraph, *,
    eviction_tax_by_pool: dict[int, float] | None = None,
    saved_benefit_by_pool: dict[int, float] | None = None,
) -> tuple[Violation, ...]:
    """Charge pins and scratch once against each physical pool's controllable capacity."""
    errors: list[Violation] = []
    explicit = any(engine.explicit_staging for engine in fabric.engines)
    costs = eviction_tax_by_pool or {}
    benefits = saved_benefit_by_pool or {}
    pins: Counter[int] = Counter()
    scratch: Counter[int] = Counter()
    for pool, count in timeline.pinned_bytes_by_pool:
        pins[pool] += count
    for pool, count in timeline.scratch_bytes_by_pool:
        scratch[pool] += count
    for pool, count in (pins + scratch).items():
        tiers = [t for t in fabric.tiers if t.pool_id == pool]
        scratch_cap = max((t.alloc_cap_bytes for t in tiers), default=0)
        if not pins[pool]:
            cap = scratch_cap
        elif explicit:
            cap = max((t.alloc_cap_bytes for t in tiers if t.kind == "scratchpad"), default=0)
        else:
            cap = max((t.persisting_cap_bytes for t in tiers if t.kind == "hw_cache"), default=0)
        if scratch[pool] > scratch_cap:
            errors.append(Violation("pin_exceeds_controllable_capacity", str(pool),
                                    f"{scratch[pool]} scratch bytes requested, {scratch_cap} allocatable"))
        elif count > cap:
            errors.append(Violation("pin_exceeds_controllable_capacity", str(pool),
                                    f"{count} bytes requested, {cap} controllable"))
        if not pins[pool]:
            continue
        if any(not _valid_pin_value(table[pool]) for table in (costs, benefits) if pool in table):
            errors.append(Violation("pin_self_thrash_eviction", str(pool),
                                    "eviction cost and saved work must be finite and nonnegative"))
        elif pool in costs and pool in benefits and benefits[pool] < costs[pool]:
            errors.append(Violation("pin_self_thrash_eviction", str(pool),
                                    "eviction costs exceed the saved work"))
    return tuple(errors)


def _timeline_storage(timeline: TimelineGraph, kinds: dict[int, str]) -> tuple[Violation, ...]:
    errors = _timeline_slot_violations(timeline, kinds)
    for node in timeline.nodes:
        if any(s.storage_kind == "weight_ro" for s in node.write_slices):
            errors.append(Violation("immutable_weight_write", node.op_id,
                                    "cannot write to read-only weights"))
        if node.is_persistent_write or (
            not node.wipes_on_exit
            and any(s.storage_kind != "weight_ro" for s in _timeline_writes(node))
        ):
            errors.append(Violation("static_isolation_violation", node.op_id,
                                    "state may persist past exit"))
    return tuple(errors)


def check_static_isolation_timeline(timeline: TimelineGraph) -> tuple[Violation, ...]:
    """Reject inconsistent slots, persistent writes, immutable writes and unwiped state."""
    return _timeline_storage(timeline, {})


def check_execution_plan_line_aliasing(
    plan: ExecutionPlan, *, cache_line_bytes: int = 128,
) -> tuple[Violation, ...]:
    """Check concurrent launch bindings using the plan's native byte-range rules."""
    from selkie.lower.execution_plan import (
        AccessMode, LaunchNode, RuntimeOwners, _disjoint_by_proof,
        _slot, _span_partition_certified, expand_binding_effects,
    )

    if type(cache_line_bytes) is not int or cache_line_bytes <= 0:
        raise ValueError("cache_line_bytes must be a positive integer")
    errors: list[Violation] = []
    owners = RuntimeOwners(plan.slots, plan.kernels, cache_line_bytes, rcb_slot=plan.rcb_slot)
    for epoch in plan.epochs:
        try:
            pairs = owners.step(epoch)
            proofs = owners.proofs
        except VerificationError as exc:
            errors.append(Violation("invalid_partition_proof", str(epoch.epoch_id), str(exc)))
            proofs, pairs = {}, ()
        if not epoch.concurrent:
            continue
        writes = []
        for op in epoch.ops:
            if not isinstance(op, LaunchNode):
                continue
            for binding in op.bindings:
                try:
                    slot = binding.slot_id
                    expanded = expand_binding_effects(_slot(plan, slot), binding)
                except VerificationError as exc:
                    errors.append(Violation("invalid_binding", op.op_id, str(exc)))
                    continue
                for start, end, mode, part in expanded:
                    pair = next((p for p in pairs if p.matches(op.op_id, slot, start, end, mode, part)), None)
                    if (part is not None and pair is None
                            and not _span_partition_certified(slot, start, end, part, proofs)):
                        errors.append(Violation("invalid_partition_proof", op.op_id,
                                                f"uncertified partition on slot {slot}"))
                    if mode is not AccessMode.READ:
                        writes.append((op.op_id, slot, start, end, mode is AccessMode.ATOMIC_ADD, part, pair))
        ranges = ((slot, start, end, "atomic" if atomic else "write")
                  for _, slot, start, end, atomic, _, _ in writes)
        issues = []
        for i, j in _line_overlaps(ranges, (cache_line_bytes,)):
            name, slot, start, end, _, part, pair = writes[i]
            other, _, prior_start, prior_end, _, prior_part, prior_pair = writes[j]
            if pair is not None and pair == prior_pair:
                continue
            if name != other and not _disjoint_by_proof(
                    slot, start, end, part, prior_start, prior_end, prior_part, proofs):
                line = max(start, prior_start) // cache_line_bytes
                issues.append((i, j, Violation("cache_line_false_sharing", name,
                                               f"slot {slot} shares line {line} with {other}")))
        issues.sort(key=itemgetter(0, 1))
        errors.extend(issue for _, _, issue in issues)
    return tuple(errors)


def verify_formal_ir(
    dag: StochasticTransitionDAG | None, fabric: ResourceFabricGraph, timeline: TimelineGraph | None, *,
    credits: tuple[RealizedCreditBudget, ...] = (),
    eviction_tax_by_pool: dict[int, float] | None = None,
    saved_benefit_by_pool: dict[int, float] | None = None,
) -> AlgebraVerificationReport:
    """Collect independent violations even if one layer fails."""
    errors: tuple[Violation, ...] = ()
    fidelity = None
    kinds: dict[int, str] = {}
    if dag is not None:
        fidelity = dag.aggregate_fidelity()
        errors = _dag_violations(dag, fidelity, kinds)
    errors += _credit_violations(credits)
    if timeline is not None:
        errors += _coherence_violations(timeline, fabric)
        errors += check_forward_progress(timeline, fabric)
        errors += check_pin_capacities(timeline, fabric, eviction_tax_by_pool=eviction_tax_by_pool,
                                       saved_benefit_by_pool=saved_benefit_by_pool)
        errors += _timeline_storage(timeline, kinds)
    return AlgebraVerificationReport(not errors, errors, fidelity)


def assert_formal_ir_valid(
    dag: StochasticTransitionDAG | None, fabric: ResourceFabricGraph, timeline: TimelineGraph | None, *,
    credits: tuple[RealizedCreditBudget, ...] = (),
    eviction_tax_by_pool: dict[int, float] | None = None,
    saved_benefit_by_pool: dict[int, float] | None = None,
) -> AlgebraVerificationReport:
    """Return the valid report or raise VerificationError with every failed obligation."""
    report = verify_formal_ir(dag, fabric, timeline, credits=credits,
                              eviction_tax_by_pool=eviction_tax_by_pool,
                              saved_benefit_by_pool=saved_benefit_by_pool)
    if not report.ok:
        raise VerificationError("\n".join(f"{v.code} ({v.node_or_scope}) {v.detail}"
                                          for v in report.violations))
    return report
