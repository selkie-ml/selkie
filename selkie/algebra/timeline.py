"""Partial-order execution timelines with exclusive lanes and shared bandwidth."""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from graphlib import TopologicalSorter
from heapq import heappop, heappush
from itertools import count
from operator import itemgetter
from typing import TYPE_CHECKING, Literal, get_args

from selkie.algebra.fidelity import SlotSlice
from selkie.algebra.resource_fabric import (
    M5U_DUAL_ANE_SPEEDUP, MemoryTier, ResourceFabricGraph, Scope, iosurface_us,
)
from selkie.algebra.ring import RingProtocol, verify_ring_credits

if TYPE_CHECKING:
    from selkie.dsl import WorkWindow
    from selkie.lower.execution_plan import BufferSlot, ExecutionPlan, PartitionProof
    from selkie.lower.fusion import FusedGraph
    from selkie.lower.stagger import StaggerLoweringReport


__all__ = (
    "SyncEdgeKind", "TimelineNode", "SyncEdge", "TimelineGraph", "TimelineEvalReport",
    "evaluate_timeline", "PhasePairReport", "synthesize_two_phase_pair",
    "synthesize_ring_strategy", "spatial_vs_temporal_crossover", "PinItem", "PinPlan",
    "solve_pin_packing", "price_partial_slot_inversion", "lift_execution_plan",
    "lift_fused_graph", "lift_stagger_plan", "compare_split_vs_merged_cohorts",
    "verify_disjoint_owner_commit", "commit_owner_groups",
)


SyncEdgeKind = Literal["data", "barrier", "event", "pdl", "blit_to_dispatch", "handoff"]


def _check_duration(name: str, duration: float) -> None:
    if type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class TimelineNode:
    """One visit's work, placement, memory accesses and synchronization requirements."""

    op_id: str
    visit_id: int
    engine_id: str
    lane_id: str
    queue_id: str
    cb_id: str
    epoch_id: int
    solo_compute_us: float = 0.0
    dram_bytes: int = 0
    sram_bytes: int = 0
    slot_slices: tuple[SlotSlice, ...] = ()
    weight_slices: tuple[SlotSlice, ...] = ()
    write_slices: tuple[SlotSlice, ...] = ()
    barriers_count: int = 0
    is_spin_pool: bool = False
    uses_pdl: bool = False
    is_blit: bool = False
    is_atomic: bool = False
    round_id: int = 0
    cross_tg_write: bool = False
    is_persistent_write: bool = False
    wipes_on_exit: bool = True
    is_concurrent_epoch: bool = False
    write_atomicity: tuple[bool, ...] = ()
    pre_barrier_id: int | None = None
    work_window: WorkWindow | None = None
    is_fence: bool = False
    slot_partitions: tuple[tuple[str, int] | None, ...] = ()
    write_partitions: tuple[tuple[str, int] | None, ...] = ()
    partition_proofs: tuple[object, ...] = ()
    exec_regime: str = "other"
    shape_bucket: int = 0
    workers: int = 0
    program_id: str = ""
    spatial_width: int = 0
    weight_dtype: str = ""
    workload_class: str = ""
    payload_bytes: int | None = None

    def __post_init__(self) -> None:
        for name in ("op_id", "engine_id", "lane_id", "queue_id", "cb_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        for name in ("visit_id", "epoch_id", "dram_bytes", "sram_bytes", "barriers_count", "round_id",
                     "shape_bucket", "workers", "spatial_width"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.payload_bytes is not None and (type(self.payload_bytes) is not int or self.payload_bytes < 0):
            raise ValueError("invalid payload_bytes")
        if not all(isinstance(s, str) for s in (self.exec_regime, self.program_id, self.weight_dtype,
                                                self.workload_class)):
            raise ValueError("invalid workload metadata")
        for name in ("is_spin_pool", "uses_pdl", "is_blit", "is_atomic", "cross_tg_write",
                     "is_persistent_write", "wipes_on_exit", "is_concurrent_epoch", "is_fence"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean")
        if (not isinstance(self.write_atomicity, tuple)
                or self.write_atomicity and len(self.write_atomicity) != len(self.write_slices)
                or not all(isinstance(flag, bool) for flag in self.write_atomicity)):
            raise ValueError("write_atomicity must supply one boolean per write when present")
        if type(self.partition_proofs) is not tuple:
            raise ValueError("partition_proofs must be a tuple")
        for parts, slices in ((self.slot_partitions, self.slot_slices),
                              (self.write_partitions, self.write_slices)):
            if type(parts) is not tuple or parts and len(parts) != len(slices):
                raise ValueError("expected one partition per slice when present")
            if parts:
                from selkie.lower.execution_plan import _valid_partition

                if not all(map(_valid_partition, parts)):
                    raise ValueError("invalid slice partition")
        if self.pre_barrier_id is not None and (
            type(self.pre_barrier_id) is not int or self.pre_barrier_id < 0
        ):
            raise ValueError("pre_barrier_id must be a nonnegative integer")
        _check_duration("solo_compute_us", self.solo_compute_us)
        if self.is_fence and (self.solo_compute_us or self.dram_bytes or self.sram_bytes
                              or self.slot_slices or self.write_slices or self.weight_slices
                              or self.barriers_count or self.pre_barrier_id is not None):
            raise ValueError("a shared fence cannot issue work")


def _verified_owner_proof(
    proof: object, *, slot_capacities: Mapping[int, int | BufferSlot],
    line_bytes: int = 128, prior_op_ids: set[str] | frozenset[str] = frozenset(),
    seen_names: set[str] | None = None,
) -> PartitionProof:
    """Require a static, exclusive owner for each grain of a known slot."""
    from selkie.contracts import require
    from selkie.lower.execution_plan import (
        BufferSlot, PartitionProof, StorageClass, verify_partition_proof,
    )

    require(type(proof) is PartitionProof and type(proof.slot_id) is int
            and isinstance(slot_capacities, Mapping), "invalid partition proof or slot capacities")
    require(all(type(k) is int and k >= 0 for k in slot_capacities), "invalid slot capacity key")
    require(proof.slot_id in slot_capacities, "unknown slot")
    slot = slot_capacities[proof.slot_id]
    if type(slot) is int:
        slot = BufferSlot(proof.slot_id, f"timeline_{proof.slot_id}", StorageClass.SCRATCH_TEMP, slot)
    else:
        require(type(slot) is BufferSlot and type(slot.slot_id) is int and slot.slot_id == proof.slot_id
                and type(slot.name) is str and bool(slot.name.strip())
                and slot.storage is not StorageClass.WEIGHT_RO
                and type(slot.align) is int and slot.align > 0 and slot.align % line_bytes == 0,
                "invalid commit buffer slot")
    if seen_names is not None:
        require(slot.name not in seen_names, "duplicate commit buffer name")
        seen_names.add(slot.name)
    verify_partition_proof(proof, slot, line_bytes=line_bytes, prior_op_ids=prior_op_ids)
    owners = set(proof.element_owners)
    require(proof.cutoff is None and len(owners) == len(proof.element_owners)
            and owners.issubset(proof.partition_ids), "commit requires exclusive static owners")
    return proof


def _verify_disjoint_owner_commit_count(
    node: TimelineNode, *, slot_capacities: Mapping[int, int | BufferSlot] | tuple[tuple[int, int], ...],
    line_bytes: int = 128, prior_op_ids: set[str] | frozenset[str] = frozenset(),
) -> tuple[bool, str, int]:
    """Verify independent ownership across all writes and overlapping reads."""
    from collections import Counter
    from selkie.contracts import VerificationError
    from selkie.lower.execution_plan import _disjoint_by_proof, _span_partition_certified

    if not node.partition_proofs:
        return False, "missing partition proofs", 0
    if not node.write_slices:
        return False, "missing write slices", 0
    if len(node.write_partitions) != len(node.write_slices):
        return False, "expected one partition per write slice", 0
    if isinstance(slot_capacities, tuple):
        # TimelineGraph stores capacities as immutable (slot, size) pairs.
        try:
            items = tuple(slot_capacities)
            if not all(type(pair) is tuple and len(pair) == 2 and type(pair[0]) is int and pair[0] >= 0
                       for pair in items):
                return False, "invalid slot capacity key", 0
            capacities = dict(items)
        except (TypeError, ValueError):
            return False, "invalid slot capacities", 0
        if len(capacities) != len(items):
            return False, "duplicate slot capacity", 0
        slot_capacities = capacities
    elif not isinstance(slot_capacities, Mapping) or not all(
        type(k) is int and k >= 0 for k in slot_capacities
    ):
        return False, "invalid slot capacity key", 0

    proofs = {}
    seen_names: set[str] = set()
    for candidate in node.partition_proofs:
        try:
            proof = _verified_owner_proof(candidate, slot_capacities=slot_capacities,
                                          line_bytes=line_bytes, prior_op_ids=prior_op_ids,
                                          seen_names=seen_names)
        except VerificationError as exc:
            return False, str(exc), 0
        key = proof.domain, proof.slot_id
        if key in proofs:
            return False, "duplicate partition proof", 0
        proofs[key] = proof

    writes: dict[int, list[tuple[int, int, tuple[str, int]]]] = {}
    certified_owners: set[tuple[int, str, int]] = set()
    for view, part in zip(node.write_slices, node.write_partitions):
        if not isinstance(view, SlotSlice):
            return False, "invalid write slice", 0
        slot = view.slot_id
        lo, hi = view.offset, view.offset + view.nbytes
        if not _span_partition_certified(slot, lo, hi, part, proofs):
            return False, f"uncertified write partition on slot {slot}", 0
        prior = writes.setdefault(slot, [])
        for start, end, tag in prior:
            if lo < end and start < hi and not _disjoint_by_proof(
                    slot, lo, hi, part, start, end, tag, proofs):
                return False, f"overlapping writes on slot {slot}", 0
        prior.append((lo, hi, part))
        certified_owners.add((slot, part[0], part[1]))

    # Subtract declared writes from slot_slices by (slice, partition) multiplicity
    # so any remaining read overlapping a write must also prove disjoint ownership.
    if node.slot_slices:
        if node.slot_partitions and len(node.slot_partitions) != len(node.slot_slices):
            return False, "expected one partition per slot slice", 0
        read_parts = node.slot_partitions or (None,) * len(node.slot_slices)
        remaining_reads = (Counter(zip(node.slot_slices, read_parts))
                           - Counter(zip(node.write_slices, node.write_partitions)))
        for view, part in remaining_reads:
            if not isinstance(view, SlotSlice):
                return False, "invalid read slice", 0
            slot = view.slot_id
            lo, hi = view.offset, view.offset + view.nbytes
            if part is not None and not _span_partition_certified(slot, lo, hi, part, proofs):
                return False, f"uncertified read partition on slot {slot}", 0
            for start, end, tag in writes.get(slot, ()):
                if lo < end and start < hi and not _disjoint_by_proof(
                        slot, lo, hi, part, start, end, tag, proofs):
                    return False, f"overlapping read and write on slot {slot}", 0

    return True, "verified", len(certified_owners)


def verify_disjoint_owner_commit(
    node: TimelineNode, *, slot_capacities: Mapping[int, int | BufferSlot] | tuple[tuple[int, int], ...],
    line_bytes: int = 128, prior_op_ids: set[str] | frozenset[str] = frozenset(),
) -> tuple[bool, str]:
    """Check whether every write can commit independently under the supplied proofs."""
    verified, reason, _ = _verify_disjoint_owner_commit_count(
        node, slot_capacities=slot_capacities, line_bytes=line_bytes, prior_op_ids=prior_op_ids,
    )
    return verified, reason


def commit_owner_groups(
    node: TimelineNode, *, requested_owners: int,
    slot_capacities: Mapping[int, int | BufferSlot] | tuple[tuple[int, int], ...],
    line_bytes: int = 128, prior_op_ids: set[str] | frozenset[str] = frozenset(),
) -> int:
    """Fall back to serial commit unless independent ownership covers all requested owners."""
    if type(requested_owners) is not int or requested_owners < 1:
        raise ValueError("requested_owners must be a positive integer")
    if requested_owners == 1:
        return 1
    verified, _, proven_owners = _verify_disjoint_owner_commit_count(
        node, slot_capacities=slot_capacities, line_bytes=line_bytes, prior_op_ids=prior_op_ids,
    )
    return requested_owners if verified and requested_owners <= proven_owners else 1


@dataclass(frozen=True, slots=True)
class SyncEdge:
    """A predecessor's completion plus handoff time releases this dependency."""

    src_op: str
    dst_op: str
    scope: Scope
    kind: SyncEdgeKind = "barrier"
    handoff_us: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.scope, Scope) or self.kind not in get_args(SyncEdgeKind):
            raise ValueError("invalid synchronization scope or kind")
        _check_duration("handoff_us", self.handoff_us)


@dataclass(frozen=True, slots=True)
class TimelineGraph:
    """A dependency DAG and explicit reservations on physical memory pools."""

    nodes: tuple[TimelineNode, ...]
    edges: tuple[SyncEdge, ...] = ()
    pinned_bytes_by_pool: tuple[tuple[int, int], ...] = ()
    scratch_bytes_by_pool: tuple[tuple[int, int], ...] = ()
    label: str = "timeline"
    # A proof can cover more than the slices a particular wave touches.
    slot_capacities: tuple[tuple[int, int], ...] = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        for reservations in (self.pinned_bytes_by_pool, self.scratch_bytes_by_pool):
            if not isinstance(reservations, tuple) or any(
                not isinstance(entry, tuple) or len(entry) != 2
                or any(type(n) is not int or n < 0 for n in entry)
                for entry in reservations
            ):
                raise ValueError("pool identifiers and reservations must be nonnegative integers")
        self.topological_order()

    def node_map(self) -> dict[str, TimelineNode]:
        """Index the visits by their unique operation identifiers."""
        return {node.op_id: node for node in self.nodes}

    def topological_order(self) -> tuple[TimelineNode, ...]:
        """Reject invalid dependencies and return a stable predecessor-first order."""
        nodes = self.node_map()
        if len(nodes) != len(self.nodes):
            raise ValueError("duplicate op_id")
        parents: dict[str, list[str]] = {op: [] for op in nodes}
        for edge in self.edges:
            if edge.src_op not in nodes or edge.dst_op not in nodes:
                raise ValueError("unknown synchronization edge endpoint")
            parents[edge.dst_op].append(edge.src_op)
        return tuple(nodes[op] for op in TopologicalSorter(parents).static_order())


@dataclass(frozen=True, slots=True)
class TimelineEvalReport:
    """Predicted completion times, service stretch, physical traffic and overhead."""

    makespan_us: float
    lane_finish_us: tuple[tuple[str, float], ...]
    max_stretch: float
    dram_bytes_total: int
    reused_weight_bytes: int
    missed_reuse_bytes: int
    barrier_overhead_us: float
    handoff_overhead_us: float
    mode: str


# Disjoint intervals tagged with last reader, total and weight-only byte positions, and unique weight footprint.
_WeightHistory = dict[tuple[str | None, int, str], list[tuple[int, int, str, int, int, int, int, int]]]


def _weight_intervals(slices: tuple[SlotSlice, ...]):
    """Yield each distinct weight range once, sorted within its slot."""
    grouped: dict[tuple[int, str], list[tuple[int, int]]] = {}
    for slot in slices:
        grouped.setdefault((slot.slot_id, slot.storage_kind), []).append(
            (slot.offset, slot.offset + slot.nbytes)
        )
    for key, intervals in grouped.items():
        intervals.sort()
        cur_lo, cur_hi = intervals[0]
        for lo, hi in intervals[1:]:
            if lo <= cur_hi:
                cur_hi = max(cur_hi, hi)
            else:
                yield key, cur_lo, cur_hi
                cur_lo, cur_hi = lo, hi
        yield key, cur_lo, cur_hi


def _weight_reuse(
    node: TimelineNode, outer: MemoryTier | None, history: _WeightHistory,
    position: int, weight_position: int, completed: set[str],
) -> tuple[int, int, int]:
    """Overwrite just the visited intervals, counting each repeated byte once."""
    repeated = 0
    misses = 0.0
    intervals = list(_weight_intervals(node.weight_slices))
    node_weight_bytes = sum(hi - lo for _, lo, hi in intervals)
    end_pos = position + node.dram_bytes
    w_end_pos = weight_position + node_weight_bytes
    owner = node.engine_id if outer and outer.scope == "core_private" else None
    for key, start, stop in intervals:
        prior = history.setdefault((owner, *key), [])
        # The disjoint intervals are sorted by both endpoints. Replace only
        # the intersecting run, preserving the two possible boundary pieces.
        left = bisect_right(prior, start, key=itemgetter(1))
        right = bisect_left(prior, stop, lo=left, key=itemgetter(0))
        updated = [(start, stop, node.op_id, position, end_pos,
                    weight_position, w_end_pos, node_weight_bytes)]
        for lo, hi, reader, reader_start, end, w_start, w_end, reader_weight in prior[left:right]:
            overlap = min(hi, stop) - max(lo, start)
            if lo < start:
                updated.insert(0, (lo, start, reader, reader_start, end, w_start, w_end, reader_weight))
            if hi > stop:
                updated.append((stop, hi, reader, reader_start, end, w_start, w_end, reader_weight))
            if reader == node.op_id:
                continue
            repeated += overlap
            if reader not in completed or outer is None:
                misses += overlap
            else:
                footprint = max(overlap, reader_weight)
                working = (
                    max(weight_position - w_start, (weight_position - w_end) + footprint)
                    if outer.supports_streaming_bypass
                    else max(position - reader_start, (position - end) + footprint)
                )
                hit = outer.hit_rate(working)
                misses += overlap * (1.0 - hit)
        prior[left:right] = updated
    missed = round(misses)
    return min(node.dram_bytes, repeated - missed), missed, node_weight_bytes


@dataclass(frozen=True, slots=True)
class _Service:
    """A visit holds its lane until both compute and transfer have finished."""

    node: TimelineNode
    start: float
    solo: float
    barrier: float


@dataclass(slots=True)
class _Transfers:
    """Each lane receives the same fraction of its demand on a physical engine.

    The clock measures microseconds of service at full demand. A change in
    bandwidth changes its speed but leaves every queued deadline intact.
    """

    cap: float
    retention: float
    clock: float = 0.0
    partials: list[float] = field(default_factory=list)
    deadlines: list[tuple[float, int, float, _Service]] = field(default_factory=list)

    def change_demand(self, delta: float) -> None:
        # Retain the rounding residue of each addition, as in math.fsum.
        # Removing a large transfer must not erase a much smaller one.
        # Nonoverlapping partials are bounded by the float exponent range.
        kept = 0
        for part in self.partials:
            if abs(part) > abs(delta):
                part, delta = delta, part
            total = delta + part
            residue = part - (total - delta)
            if residue:
                self.partials[kept] = residue
                kept += 1
            delta = total
        self.partials[kept:] = [delta]


_ClockKey = tuple[str, str, int, bool]  # port, victim class, calibrated shape, compute-only


@dataclass(slots=True)
class _Contenders:
    cpu: int = 0
    chain_lanes: int = 0
    programs: dict[str, dict[str, str]] = field(default_factory=dict)
    dual: set[str] = field(default_factory=set)
    cpu_classes: dict[str, int] = field(default_factory=dict)
    chain_classes: dict[str, int] = field(default_factory=dict)

    def change(self, node: TimelineNode, kind: str, workers: int, sign: int) -> None:
        if kind == "pool":
            self.cpu += sign * workers
            classes, default = self.cpu_classes, "cpu_super"
        elif kind == "chain":
            self.chain_lanes += sign
            classes, default = self.chain_classes, "fp16_ane"
        else:
            return
        regime = node.workload_class or node.exec_regime
        if regime == "other":
            regime = default
        classes[regime] = classes.get(regime, 0) + sign
        if not classes[regime]:
            del classes[regime]


def _progress_rates(fabric, engines, contenders, use_active_cap, use_engine_caps):
    """One virtual clock per rate class, one water-fill coordinate per port.

    A visit's normalized progress is elapsed solo-equivalent time / solo.
    The heap stores deadlines in solo µs, so rate changes never re-key visits.
    The number of clocks is bounded by hardware and calibration, independent
    of the number of queued visits.
    """
    ports = {}
    demands = {}
    factors = {}
    for key, group in engines.items():
        port, regime, shape, compute = key
        beta = 1.
        if regime and fabric.calibration:
            # Mixed classes have no exact single-contender calibration.
            cpu, chain = contenders.cpu_classes, contenders.chain_classes
            beta = fabric.calibration.beta_arb(
                regime, contenders.cpu, contenders.chain_lanes, shape_bucket=shape,
                cpu_class=next(iter(cpu)) if len(cpu) == 1 else "",
                ane_class=next(iter(chain)) if len(chain) == 1 else "",
            )
        if len(contenders.programs.get(port, ())) == 2:
            speedup = fabric.calibration.dual_ane_speedup if fabric.calibration else M5U_DUAL_ANE_SPEEDUP
            beta = 2. / speedup
        factors[key] = beta
        if not compute:
            ports[port] = group
            demands.setdefault(port, []).append(math.fsum(group.partials) / beta)
    totals = {p: math.fsum(ds) for p, ds in demands.items()}
    _, rates = fabric.bus.water_fill(
        tuple(min(totals[p], s.cap) for p, s in ports.items()),
        retentions=tuple(s.retention for s in ports.values()),
        engine_caps_gbs=tuple(s.cap for s in ports.values()) if use_engine_caps else None,
        use_active_cap=use_active_cap,
    )
    # Share each port in proportion to effective demand d/beta. Dividing
    # that allocation by the original d gives the solo clock speed.
    shares = {p: rate / totals[p] for p, rate in zip(ports, rates, strict=True)}
    for key, beta in factors.items():
        yield key, (1. if key[3] else shares[key[0]]) / beta


def _advance_transfers(
    fabric: ResourceFabricGraph, engines: dict[_ClockKey, _Transfers], contenders: _Contenders,
    now: float, next_time: float, finishes: list[tuple[float, int, _Service]],
    use_active_cap: bool, use_engine_caps: bool,
) -> float:
    """Advance all engine clocks and return the first event's absolute time."""
    external_delay = next_time - now
    earliest = external_delay
    steps = []
    for key, speed in _progress_rates(fabric, engines, contenders, use_active_cap, use_engine_caps):
        engine = engines[key]
        if not speed:
            # A positive share below float range must wait for the next
            # allocation. Its clock and outstanding demand stay unchanged.
            continue
        delay = (engine.deadlines[0][0] - engine.clock) / speed
        steps.append((key, engine, speed, delay))
        earliest = min(earliest, delay)
    if not math.isfinite(earliest):
        raise ValueError("no transfer can finish in representable time")
    # Dividing a rounded duration by a rounded speed can split a tie.
    # Compare delays against one fixed minimum, never the accumulated time.
    tolerance = 4 * math.ulp(earliest) if earliest > 0 else 0.0
    if external_delay - earliest <= tolerance:
        dt = external_delay
    else:
        dt = earliest
        next_time = now + dt
    for key, engine, speed, delay in steps:
        deadlines = engine.deadlines
        start = engine.clock
        engine.clock = start + dt * speed
        # Subtracting now from a rounded release can shorten its delay.
        # Check the original absolute time too, without widening tolerance
        # in proportion to elapsed time.
        while deadlines and (delay - earliest <= tolerance or now + delay == next_time
                             or deadlines[0][0] <= engine.clock):
            deadline, ticket, demand, service = heappop(deadlines)
            engine.clock = deadline
            engine.change_demand(-demand)
            # The deadline covers both compute and bytes. Retain the original
            # absolute lower bound when a release rounds onto a completion.
            floor = service.start + service.node.solo_compute_us
            heappush(finishes, (max(next_time, floor), ticket, service))
            if deadlines:
                delay = (deadlines[0][0] - start) / speed
        if not deadlines:
            del engines[key]
    return next_time


def _solo_finish(service: _Service, traffic: int, rate: float) -> float:
    """Drain uninterrupted work directly, accounting for bytes at compute end."""
    end = service.start + service.node.solo_compute_us
    elapsed = end - service.start
    if traffic / (1000 * rate) <= elapsed:
        return end
    remaining = max(0.0, traffic - elapsed * 1000 * rate)
    return end + remaining / (1000 * rate)


_Lane = tuple[str, str, str]


def _lane(node: TimelineNode) -> _Lane:
    return node.engine_id, node.queue_id, node.lane_id


def evaluate_timeline(
    timeline: TimelineGraph, fabric: ResourceFabricGraph, *,
    use_active_cap: bool = True, use_engine_caps: bool = True, mode: str = "custom",
) -> TimelineEvalReport:
    """Advance to each release, compute completion or transfer completion.

    DRAM counts include cold weight reads. Reuse distance counts intervening
    declared bytes in dispatch order. A concurrent reader cannot take credit
    for a fetch still in flight. A lifted epoch barrier delays release once
    for the whole wave. Lane-local barriers drain after service.
    """
    if not isinstance(use_active_cap, bool) or not isinstance(use_engine_caps, bool):
        raise ValueError("bandwidth cap choices must be boolean")
    order = timeline.topological_order()
    rank = {node.op_id: i for i, node in enumerate(order)}
    successors: dict[str, list[SyncEdge]] = {op: [] for op in rank}
    pending = dict.fromkeys(rank, 0)
    release = dict.fromkeys(rank, 0.0)
    for edge in timeline.edges:
        successors[edge.src_op].append(edge)
        pending[edge.dst_op] += 1
    # Preserve insertion order among simultaneously ready lanes, including
    # when an earlier release supersedes a pending wakeup for the same lane.
    tickets = count()
    waiting: dict[_Lane, tuple[int, list[tuple[float, int]]]] = {}
    wakeups: list[tuple[float, int, _Lane]] = []
    scheduled: dict[_Lane, tuple[float, int, _Lane]] = {}
    running: set[_Lane] = set()
    finish: dict[_Lane, float] = {}

    def schedule(lane):
        ticket, queue = waiting[lane]
        event = (max(finish.get(lane, 0.0), queue[0][0]), ticket, lane)
        if scheduled.get(lane) != event:
            scheduled[lane] = event
            heappush(wakeups, event)

    def enqueue(i, when):
        lane = _lane(order[i])
        if lane not in waiting:
            waiting[lane] = next(tickets), []
        heappush(waiting[lane][1], (when, i))
        if lane not in running:
            schedule(lane)

    pre_costs = {}
    charged = {}
    for i, node in enumerate(order):
        if node.pre_barrier_id is not None:
            engine = fabric.engine(node.engine_id)
            key = (node.engine_id, node.queue_id, node.cb_id, node.round_id, node.pre_barrier_id)
            cost = max(0.0, engine.issue_us + engine.serial_drain_us)
            charged[key] = pre_costs[node.op_id] = cost
        if not pending[node.op_id]:
            enqueue(i, pre_costs.get(node.op_id, 0.0))

    outer = fabric.outer_cache_tier()
    if outer is None:
        outer = max((tier for tier in fabric.tiers
                     if tier.kind == "hw_cache" and tier.scope == "core_private"),
                    key=lambda tier: tier.full_hit_bytes, default=None)
    private = outer is not None and outer.scope == "core_private"
    positions: dict[str | None, tuple[int, int]] = {}
    main_cap = fabric.main_tier().read_gbs
    history: _WeightHistory = {}
    completed: set[str] = set()
    transfers: dict[_ClockKey, _Transfers] = {}
    contenders = _Contenders()
    calibration = fabric.calibration
    if calibration and not (calibration.alpha_ane or any(v for _, v in calibration.alpha_cpu)
                            or any(p.beta_arb != 1. for p in calibration.arbitration_profiles)):
        calibration = None
    shapes = set()
    regimes = set()
    if calibration:
        regimes.update(dict(calibration.alpha_cpu))
        for profile in calibration.arbitration_profiles:
            regimes.add(profile.victim_class)
            shapes.add((profile.victim_class, profile.shape_bucket))
    # Preserve queue/lane exclusivity in addition to firmware program locks.
    blocked: dict[tuple[str, str], list[tuple[float, int, _Lane]]] = {}

    def wake_blocked(port, lock):
        waiters = blocked.get((port, lock))
        while waiters:
            event = heappop(waiters)
            if scheduled.get(event[2]) == event:
                heappush(wakeups, event)
                break

    finishes: list[tuple[float, int, _Service]] = []
    total = reused = missed = 0
    now = 0.0
    barrier_total = math.fsum(charged.values())
    stretch = 1.0
    while waiting or running:
        while wakeups:
            when, _, lane = wakeups[0]
            if scheduled.get(lane) != wakeups[0]:
                heappop(wakeups)
                continue
            if when > now:
                break
            event = heappop(wakeups)
            queue = waiting[lane][1]
            node = order[queue[0][1]]
            engine = fabric.engine(node.engine_id)
            salted = engine.kind == "chain" and node.program_id.strip()
            if salted:
                programs = contenders.programs.setdefault(node.engine_id, {})
                if node.program_id in programs or len(programs) == 2:
                    lock = node.program_id if node.program_id in programs else ""
                    heappush(blocked.setdefault((node.engine_id, lock), []), event)
                    if len(programs) < 2:
                        # Another program may be eligible for the spare lane.
                        wake_blocked(node.engine_id, "")
                    continue
                programs[node.program_id] = node.op_id
            del scheduled[lane]
            heappop(queue)
            if not queue:
                del waiting[lane]
            owner = node.engine_id if private else None
            position, weight_position = positions.get(owner, (0, 0))
            hits, misses, weight_bytes = _weight_reuse(
                node, outer, history, position, weight_position, completed,
            )
            positions[owner] = position + node.dram_bytes, weight_position + weight_bytes
            total += node.dram_bytes
            reused += hits
            missed += misses
            traffic = node.dram_bytes - hits
            cap = engine.peak_read_gbs or main_cap
            workers = node.workers or engine.instances * engine.cores_each
            peak = cap
            if calibration:
                contenders.change(node, engine.kind, workers, 1)
            if engine.kind == "pool":
                limit = engine.max_homogeneous_cores
                if node.is_spin_pool and limit and workers >= limit:
                    if fabric.calibration and fabric.calibration.spin_curve:
                        peak = min(cap, fabric.calibration.spin_gbs(workers))
                    elif workers > limit:
                        peak *= .25
            regime = ""
            shape = -1  # Unprofiled shapes must never match an explicit bucket zero.
            if calibration and engine.kind == "gpu":
                regime = node.workload_class or node.exec_regime
                if regime not in regimes:
                    regime = "other"
                if (regime, node.shape_bucket) in shapes:
                    shape = node.shape_bucket
            transfer_us = traffic / (1000 * peak)
            solo = max(node.solo_compute_us, transfer_us)
            barrier = node.barriers_count * max(0.0, engine.issue_us + engine.serial_drain_us)
            barrier_total += barrier
            service = _Service(node, now, solo, barrier)
            ticket = next(tickets)
            if traffic or (solo and (regime or salted)):
                duration = max(1e-9, solo) if traffic else solo
                # Inverting a rounded transfer time can exceed the peak and
                # move a completion past a simultaneous reader release.
                demand = peak if duration == transfer_us else traffic / duration / 1000
                if traffic and not running and not scheduled:
                    # No other lane can start until this visit releases it.
                    rate = min(demand, cap, fabric.bus.cap_gbs)
                    heappush(finishes, (_solo_finish(service, traffic, rate), ticket, service))
                else:
                    key = node.engine_id, regime, shape, not traffic
                    if key not in transfers:
                        transfers[key] = _Transfers(cap, engine.retention)
                    active = transfers[key]
                    active.change_demand(demand)
                    heappush(active.deadlines, (active.clock + duration, ticket, demand, service))
            else:
                heappush(finishes, (now + node.solo_compute_us, ticket, service))
            running.add(lane)

        next_time = wakeups[0][0] if wakeups else math.inf
        if finishes:
            next_time = min(next_time, finishes[0][0])
        if transfers:
            next_time = _advance_transfers(fabric, transfers, contenders, now, next_time, finishes,
                                           use_active_cap, use_engine_caps)
        if next_time > now:
            for programs in contenders.programs.values():
                if len(programs) == 2:
                    contenders.dual.update(programs.values())
        now = next_time
        while finishes and finishes[0][0] <= now:
            _, _, service = heappop(finishes)
            node = service.node
            lane = _lane(node)
            running.remove(lane)
            op = node.op_id
            engine = fabric.engine(node.engine_id)
            if calibration:
                contenders.change(node, engine.kind, node.workers or engine.instances * engine.cores_each, -1)
            if engine.kind == "chain" and node.program_id.strip():
                del contenders.programs[node.engine_id][node.program_id]
                wake_blocked(node.engine_id, node.program_id)
                wake_blocked(node.engine_id, "")
            completed.add(op)
            finish[lane] = now + service.barrier
            if op in contenders.dual:
                # One copy on the lane's drain path. Explicit zero denotes
                # resident surfaces. Otherwise DRAM bytes are the default payload.
                payload = node.dram_bytes if node.payload_bytes is None else node.payload_bytes
                if node.payload_bytes != 0:
                    finish[lane] += iosurface_us(payload)
            if lane in waiting:
                schedule(lane)
            if service.solo:
                stretch = max(stretch, (now - service.start) / service.solo)
            for edge in successors[op]:
                dst = edge.dst_op
                release[dst] = max(release[dst], finish[lane] + edge.handoff_us)
                pending[dst] -= 1
                if not pending[dst]:
                    enqueue(rank[dst], release[dst] + pre_costs.get(dst, 0.0))

    # Reports retain one finish time per label across independent queues and engines.
    by_label: dict[str, float] = {}
    for lane in {_lane(node) for node in order if not node.is_fence}:
        label = lane[2]
        by_label[label] = max(by_label.get(label, 0.0), finish[lane])
    return TimelineEvalReport(
        max(finish.values(), default=0.0), tuple(sorted(by_label.items())), stretch,
        total - reused, reused, missed, barrier_total,
        math.fsum(edge.handoff_us for edge in timeline.edges), mode,
    )


@dataclass(frozen=True, slots=True)
class PhasePairReport:
    """Two-stream predictions in milliseconds and per-visit weight footprints."""

    selected_mode: str
    serial_ms: float
    batch_seq_ms: float
    ping_pong_ms: float
    sibling_cb_ms: float
    selected_ms: float
    speedup_vs_serial: float
    shared_weight_bytes: int
    reuse_distance_bytes: int


def _schedule_engine(fabric: ResourceFabricGraph):
    """Prefer the primary compute engine where one is named."""
    return next((e for e in fabric.engines if e.engine_id == "gpu"), fabric.engines[0])


def synthesize_two_phase_pair(
    fabric: ResourceFabricGraph, *, visits: int, phase_a_us: float, phase_b_us: float,
    bytes_a_shared: int, bytes_b_shared: int, bytes_a_private: int = 0, bytes_b_private: int = 0,
    like_phases_overlap: bool = True, same_queue: bool = True, barriers_per_phase: int = 1,
    cross_phase_reuse_bytes: int | None = None,
) -> PhasePairReport:
    """Replay two alternating streams with an explicit join between waves.

    The first stream fetches each visit's weights. A paired read shares that
    fetch, a staggered read pays for cache misses, and separate command
    buffers each fetch their own copy. Private traffic is always per stream.
    """
    if type(visits) is not int or visits < 1:
        raise ValueError("visits must be a positive integer")
    if not isinstance(like_phases_overlap, bool) or not isinstance(same_queue, bool):
        raise ValueError("overlap and queue choices must be boolean")
    times = (phase_a_us, phase_b_us)
    shared = (bytes_a_shared, bytes_b_shared)
    private = (bytes_a_private, bytes_b_private)
    distance = cross_phase_reuse_bytes
    if distance is None:
        distance = sum(shared) + sum(private)
    if any(type(n) is not int or n < 0 for n in (*shared, *private, distance, barriers_per_phase)):
        raise ValueError("byte and barrier counts must be nonnegative integers")
    engine = _schedule_engine(fabric)
    cache = fabric.outer_cache_tier()
    hit = cache.hit_rate(distance) if cache else float(distance == 0)
    handoff = engine.cross_cb_handoff_us if same_queue else engine.cross_queue_event_us

    # Each entry is (stream, stage). Even stages are A, odd stages are B.
    left = [(0, i) for i in range(2 * visits)]
    right = [(1, i) for i in range(2 * visits)]
    serial = [(op,) for i in range(0, len(left), 2) for op in left[i:i+2] + right[i:i+2]]
    paired = list(zip(left, right))
    batch = paired if like_phases_overlap else [(op,) for pair in paired for op in pair]
    staggered = [(left[0],), *zip(left[1:], right[:-1]), (right[-1],)]

    def replay(mode: str, waves: list[tuple[tuple[int, int], ...]]) -> float:
        sibling = mode == "sibling_cb"
        nodes: list[TimelineNode] = []
        edges: list[SyncEdge] = []
        prior: list[TimelineNode] = []
        for epoch, wave in enumerate(waves):
            current = []
            for lane, stage in wave:
                phase = stage % 2
                weight = shared[phase]
                if lane and mode == "ping_pong":
                    weight = round((1.0 - hit) * weight)
                elif lane and mode == "batch_seq":
                    if like_phases_overlap:
                        weight = 0
                    elif cache:
                        weight = round((1.0 - cache.hit_rate(weight + private[phase])) * weight)
                node = TimelineNode(
                    f"{lane}.{stage}", stage // 2, engine.engine_id, str(lane),
                    str(lane if sibling and not same_queue else 0), str(lane if sibling else 0),
                    epoch, times[phase], weight + private[phase],
                    barriers_count=barriers_per_phase, is_concurrent_epoch=len(wave) > 1,
                )
                for src in prior:
                    if src.cb_id == node.cb_id:
                        edges.append(SyncEdge(src.op_id, node.op_id, Scope.CB))
                    else:
                        scope = Scope.QUEUE if same_queue else Scope.ENGINE
                        edges.append(SyncEdge(src.op_id, node.op_id, scope, "handoff", handoff))
                current.append(node)
            nodes.extend(current)
            prior = current
        return evaluate_timeline(TimelineGraph(tuple(nodes), tuple(edges)), fabric).makespan_us / 1000

    costs = {
        "serial": replay("serial", serial),
        "batch_seq": replay("batch_seq", batch),
        "ping_pong": replay("ping_pong", staggered),
        "sibling_cb": math.inf,
    }
    if engine.barrier_isolation_scope >= Scope.CB:
        costs["sibling_cb"] = replay("sibling_cb", paired if like_phases_overlap else staggered)
    best = min(costs, key=costs.__getitem__)
    speedup = costs["serial"] / costs[best] if costs[best] else 1.0
    return PhasePairReport(
        best, costs["serial"], costs["batch_seq"], costs["ping_pong"], costs["sibling_cb"],
        costs[best], speedup, sum(shared), distance,
    )


def synthesize_ring_strategy(
    fabric: ResourceFabricGraph, *, barrier_step_us: float, ring_step_us: float,
    protocol: RingProtocol | None = None,
) -> tuple[str, float]:
    """A persistent ring needs device-wide progress and a strict cost win."""
    _check_duration("barrier_step_us", barrier_step_us)
    _check_duration("ring_step_us", ring_step_us)
    if protocol is not None:
        verify_ring_credits(protocol)
    engine = _schedule_engine(fabric)
    if engine.forward_progress_scope == Scope.DEVICE and ring_step_us < barrier_step_us:
        return "persistent_ring", ring_step_us
    return "barrier", barrier_step_us


def spatial_vs_temporal_crossover(
    x: float, y: float, tau_us: float, h_spatial_us: float, h_temporal_us: float, *,
    chunk_work_us: float = 0.0, slack_us: float = float("inf"),
) -> dict[str, object]:
    """Credit only complete secondary chunks and check the primary deadline."""
    if not (0 <= x <= 1 and 0 <= y <= 1 and slack_us >= 0):
        raise ValueError("expected retention fractions and nonnegative slack")
    for t in (tau_us, h_spatial_us, h_temporal_us, chunk_work_us):
        _check_duration("work and overhead", t)
    margin_us = (x + y - 1.0) * tau_us - (h_spatial_us - h_temporal_us)
    delay_us = (1.0 - x) * tau_us + h_spatial_us
    feasible = delay_us <= slack_us
    chunks = math.floor(y * tau_us / chunk_work_us) if chunk_work_us else None
    realized_us = margin_us if chunks is None else chunks * chunk_work_us - delay_us + h_temporal_us
    return {
        "margin_us": margin_us,
        "realized_margin_us": realized_us,
        "delay_us": delay_us,
        "feasible": feasible,
        "chunks": chunks,
        "spatial_wins": feasible and margin_us > 0 and realized_us > 0 and chunks != 0,
    }


def lift_execution_plan(plan: ExecutionPlan, *, engine_id: str = "gpu",
                        round_id: int = 0, cache_line_bytes: int | None = None) -> TimelineGraph:
    """Lift the verified tape with independent dispatch-facing and blit-facing fences."""
    from selkie.lower.execution_plan import (
        AccessMode, BarrierKind, BufferEffects, LaunchNode, StorageClass,
        _blit_effects, _launch_bindings, verify_execution_plan,
    )

    verify_execution_plan(plan, cache_line_bytes=cache_line_bytes)
    kernels = {k.kernel_id: k for k in plan.kernels}

    def views(ranges):
        for index, intervals in ranges.items():
            storage = plan.slots[index].storage
            coherence = "read_only" if storage is StorageClass.WEIGHT_RO else "coherent_device"
            for lo, hi in intervals:
                if hi > lo:
                    yield SlotSlice(index, storage.name.lower(), lo, hi - lo, coherence)

    nodes, edges = [], []
    # A fence for one destination stage leaves the other stage's history live.
    pending = {(dst, src): [] for dst in (False, True) for src in (False, True)}
    fences = {False: (None, None), True: (None, None)}
    pdl_reads, pdl_writes = {}, {}
    op_ids = {op.op_id for epoch in plan.epochs for op in epoch.ops}
    fence_ids = count()

    def flush_pdl():
        # Sweep byte ranges between dispatch visibility fences. Only slots
        # with writes need events, and only overlapping pairs need edges.
        from collections import OrderedDict

        seen = set()
        for slot, writes in pdl_writes.items():
            events = []
            for writing, ranges in ((True, writes), (False, pdl_reads.get(slot, ()))):
                for i, (lo, hi, index) in enumerate(ranges):
                    events.append((lo, True, writing, i, index))
                    events.append((hi, False, writing, i, index))
            active = (OrderedDict(), OrderedDict())
            # End before start keeps adjacent half-open ranges independent.
            for _, entering, writing, i, index in sorted(events):
                if not entering:
                    del active[writing][i]
                    continue
                for group in (active if writing else (active[True],)):
                    for other in group.values():
                        src, dst = (other, index) if other < index else (index, other)
                        if src == dst or (src, dst) in seen:
                            continue
                        if plan.epochs[nodes[dst].visit_id].pre_barrier is BarrierKind.PDL_OVERLAP:
                            edges.append(SyncEdge(nodes[src].op_id, nodes[dst].op_id, Scope.DEVICE, "pdl"))
                            seen.add((src, dst))
                active[writing][i] = index
        pdl_reads.clear()
        pdl_writes.clear()

    def join(sources, visit, epoch, blit):
        # Zero-service join. Keep the actual scope on each incoming edge,
        # then fan out the resulting visibility with no extra synchronization.
        if len(sources) < 2:
            return sources[0] if sources else None
        name = f"fence_{next(fence_ids)}"
        while name in op_ids:
            name = f"fence_{next(fence_ids)}"
        nodes.append(TimelineNode(name, visit, engine_id, "fences", "queue_0", "cb_0",
                                  epoch.epoch_id, round_id=round_id, is_blit=blit, is_fence=True))
        edges.extend(SyncEdge(src, name, scope, kind) for src, scope, kind in sources)
        return name, Scope.NONE, "barrier"

    for visit, epoch in enumerate(plan.epochs):
        barrier = epoch.pre_barrier
        blit = not isinstance(epoch.ops[0], LaunchNode)
        fence_id, inherited = fences[blit]
        wave = []
        for i, op in enumerate(epoch.ops):
            if blit:
                effects = BufferEffects()
                _blit_effects(plan, op, effects)
                atomicity = ()
                read_parts = (None,) * sum(map(len, effects.reads.values()))
                write_parts = (None,) * sum(map(len, effects.writes.values()))
            else:
                # _launch_bindings expands each argument once, including the implicit RCB.
                # Mirror the per-slot grouping used by BufferEffects and views.
                expanded = []
                effects = _launch_bindings(plan, op, kernels, expanded=expanded)
                read_tags, write_tags = {}, {}
                for slot, _, _, mode, part in expanded:
                    if mode is AccessMode.READ:
                        read_tags.setdefault(slot, []).append(part)
                    else:
                        write_tags.setdefault(slot, []).append((part, mode is AccessMode.ATOMIC_ADD))
                read_parts = tuple(p for slot in effects.reads for p in read_tags[slot])
                flags = tuple(pair for slot in effects.writes for pair in write_tags[slot])
                write_parts = tuple(p for p, _ in flags)
                atomicity = tuple(atomic for _, atomic in flags)
            reads, writes = tuple(views(effects.reads)), tuple(views(effects.writes))
            parts = read_parts + write_parts
            tagged = epoch.partition_proofs or any(p is not None for p in parts)
            node = TimelineNode(
                op.op_id, visit, engine_id, f"lane_{i if epoch.concurrent else 0}",
                "queue_0", "cb_0", epoch.epoch_id,
                dram_bytes=sum(s.nbytes for s in reads + writes),
                sram_bytes=0 if blit else op.tg_mem_bytes,
                slot_slices=reads + writes,
                weight_slices=tuple(s for s in reads if s.storage_kind == "weight_ro"),
                write_slices=writes, round_id=round_id, cross_tg_write=bool(writes),
                pre_barrier_id=fence_id if barrier is BarrierKind.NONE else visit,
                is_blit=blit, uses_pdl=not blit and op.pdl_overlap,
                is_atomic=bool(atomicity) and all(atomicity), write_atomicity=atomicity,
                is_concurrent_epoch=epoch.concurrent,
                work_window=op.work_window,
                slot_partitions=parts if tagged else (),
                write_partitions=write_parts if tagged else (),
                partition_proofs=epoch.partition_proofs,
            )
            wave.append((node, effects))

        if barrier not in (BarrierKind.NONE, BarrierKind.PDL_OVERLAP):
            sources = []
            scope = Scope.ENCODER if barrier is BarrierKind.EXEC_WAR else Scope.DEVICE
            for src_blit in (False, True):
                if src_blit and not blit and barrier is not BarrierKind.BLIT_TO_DISPATCH:
                    continue
                history = pending[blit, src_blit]
                kind = "blit_to_dispatch" if src_blit and not blit else "barrier"
                sources.extend((src, scope, kind) for src in history)
                # Even a WAR fence orders its predecessors. A subsequent
                # stronger fence will make the same ancestors visible.
                history.clear()
            inherited = join(sources, visit, epoch, blit)
            fences[blit] = visit, inherited
            if not blit and barrier is not BarrierKind.EXEC_WAR:
                flush_pdl()
        if inherited:
            src, scope, kind = inherited
            edges.extend(SyncEdge(src, dst.op_id, scope, kind) for dst, _ in wave)
        for node, effects in wave:
            nodes.append(node)
            pending[False, blit].append(node.op_id)
            pending[True, blit].append(node.op_id)
            if node.uses_pdl:
                for history, ranges in ((pdl_reads, effects.reads), (pdl_writes, effects.writes)):
                    for slot, intervals in ranges.items():
                        history.setdefault(slot, []).extend((lo, hi, len(nodes) - 1) for lo, hi in intervals)
    flush_pdl()
    capacities = tuple((s.slot_id, s.nbytes) for s in plan.slots) if any(
        e.partition_proofs for e in plan.epochs) else ()
    return TimelineGraph(tuple(nodes), tuple(edges), label="execution_plan",
                         slot_capacities=capacities)


def lift_fused_graph(fused: FusedGraph, *, engine_id: str = "gpu") -> TimelineGraph:
    """Lift each region once. Static transforms replace their source weight reads."""
    from selkie.lower.fusion import _weight_nbytes, verify_fused_graph
    from selkie.lower.stagger import _tensor_bytes

    verify_fused_graph(fused)
    slots = {}

    def view(name, kind, size):
        index = slots.setdefault((kind, name), len(slots))
        return SlotSlice(index, kind, 0, size, "read_only" if kind == "weight_ro" else "coherent_device")

    weights = {w.name: w for pack in fused.model.weight_packs for w in pack.weights}
    allocated = {}
    for name, weight in weights.items():
        source = weights[weight.tied_to or name]
        size = _weight_nbytes(source)
        if size:
            allocated[name] = view(source.alias_group or source.name, "weight_ro", size)
    for transform in fused.weight_transforms:
        size = sum(allocated[k].nbytes for k in transform.sources if k in allocated)
        if size:
            allocated[transform.target_name] = view(transform.target_name, "weight_ro", size)

    state = {s.name: view(s.alias_group or s.name,
                           "episode_rw" if s.lifetime == "episode" else "scratch_temp", s.nbytes)
             for s in fused.model.state_slots}
    values, producers = {}, {}
    nodes, edges = [], []
    for i, op in enumerate(fused.ops):
        packed = {name for t in op.weight_transforms for name in t.sources}
        names = [k for k in op.weights if k not in packed]
        names.extend(t.target_name for t in op.weight_transforms)
        packs = tuple(dict.fromkeys(allocated[k] for k in names if k in allocated))
        inputs = dict.fromkeys(op.inputs + tuple(v for b in op.commit_bindings for v in b.values))
        reads = tuple(values[k] for k in inputs if k in values) + tuple(state[k] for k in op.state_reads)
        writes = tuple(view(t.name, "scratch_temp", _tensor_bytes(t)) for t in op.outputs)
        committed = dict.fromkeys(op.state_writes + tuple(b.slot for b in op.commit_bindings))
        writes += tuple(state[k] for k in committed)
        parents = dict.fromkeys(producers[k] for k in inputs if k in producers)
        if nodes:
            parents[nodes[-1].op_id] = None
        edges.extend(SyncEdge(src, op.fused_id, Scope.DEVICE, "data") for src in parents)
        touched = reads + writes + packs
        nodes.append(TimelineNode(
            op.fused_id, op.visit_id if op.visit_id is not None else i, engine_id,
            "lane_0", "queue_0", "cb_0", i, dram_bytes=sum(s.nbytes for s in touched),
            slot_slices=touched, weight_slices=packs, write_slices=writes,
            cross_tg_write=bool(writes),
        ))
        for tensor, interval in zip(op.outputs, writes):
            values[tensor.name], producers[tensor.name] = interval, op.fused_id
    return TimelineGraph(tuple(nodes), tuple(edges), label="fused_graph")


def lift_stagger_plan(report: StaggerLoweringReport, profile_or_hw=None, *,
                      engine_id: str = "gpu") -> TimelineGraph:
    """Project activation views and command buffers directly from the planned waves."""
    from selkie.lower.stagger import StaggerMode, verify_stagger_plan

    if profile_or_hw is not None:
        verify_stagger_plan(report, profile_or_hw)
    plan = report.plan
    views = tuple(SlotSlice(0, "scratch_temp", part.view.offset, part.view.length)
                  for part in plan.slices)
    groups = {op: i for i, group in enumerate(plan.command_buffer_groups) for op in group}
    pdl = plan.mode is not StaggerMode.LOCKSTEP and plan.mechanism.sync_kind == "pdl_overlap"
    nodes, edges = [], []
    last = {}
    previous = ()
    epoch = 0
    for stage in plan.stages:
        concurrent = stage.contract.kind == "concurrent_region"
        wave = (stage.left,) if stage.right is None else (stage.left, stage.right)
        for index, name in enumerate(wave):
            arm, _, visit = name.split(".")
            lane = 0 if arm == "all" else int(arm[2:])
            touched = views if arm == "all" else (views[lane],)
            # A device entry fence joins the previous wave within this buffer.
            # A dependent launch sees only participating producers. Solo stages
            # declare their own fan-in, including the pipeline drain.
            if stage.right is None:
                sources = stage.contract.producers
            elif pdl:
                sources = tuple(last[s] for s in touched if s in last)
            else:
                sources = previous
            parents = tuple(src for src in sources if src != "input" and groups[src] == groups[name])
            for src in parents:
                edges.append(SyncEdge(src, name, Scope.DEVICE, "pdl" if pdl else "barrier"))
            if index and not concurrent:
                scope = Scope.ENCODER if stage.contract.kind == "barrier_war" else Scope.DEVICE
                edges.append(SyncEdge(stage.left, name, scope, "pdl" if pdl else "barrier"))
                epoch += 1
            nodes.append(TimelineNode(
                name, int(visit), engine_id, f"lane_{lane}", "queue_0", f"cb_{groups[name]}",
                epoch, dram_bytes=2 * sum(s.nbytes for s in touched), slot_slices=touched,
                write_slices=touched, cross_tg_write=True, uses_pdl=pdl,
                barriers_count=int(bool(parents or index) and not (index and concurrent)),
                is_concurrent_epoch=concurrent,
            ))
            for interval in touched:
                last[interval] = name
        previous = wave
        epoch += 1
    return TimelineGraph(tuple(nodes), tuple(edges), label="stagger_plan")


def compare_split_vs_merged_cohorts(
    cost_surface_or_fn, model_id: str, split_b: int, verify_m: int, ctx_len: int, *,
    fabric: ResourceFabricGraph | None = None,
) -> dict[str, object]:
    """Compare equal admitted work. Contention stretches only the device portion of a step."""
    estimate = getattr(cost_surface_or_fn, "estimate_step", cost_surface_or_fn)

    def price(batch):
        wall, device, demand, _, key = estimate(model_id, batch, verify_m, ctx_len)
        if getattr(key, "batch_size", batch) < batch or getattr(key, "verify_m", verify_m) != verify_m:
            raise ValueError("admitted bucket reduced the requested cohort or verification width")
        for value in (wall, device, demand):
            _check_duration("step estimate", value)
        return wall, device, demand, key

    solo, device, demand, split_key = price(split_b)
    merged, _, _, merged_key = price(2 * split_b)
    efficiency = 1.0
    if fabric is not None:
        efficiency, _ = fabric.bus.water_fill((demand, demand))
    split = solo + device * (1.0 / efficiency - 1.0)
    return {
        "split_bucket": split_key, "merged_bucket": merged_key,
        "split_solo_ms": solo, "split_ms": split, "merged_ms": merged,
        "bus_efficiency": efficiency,
        "winner": "split" if split < merged else "merged" if merged < split else "tie",
    }


@dataclass(frozen=True, slots=True)
class PinItem:
    """One indivisible reservation and its gross benefit."""

    item_id: str
    size_bytes: int
    value_bytes_or_us: float
    pool_id: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.item_id, str) or not self.item_id.strip():
            raise ValueError("invalid pin item identifier")
        if type(self.size_bytes) is not int or self.size_bytes <= 0:
            raise ValueError("size_bytes must be a positive integer")
        if type(self.pool_id) is not int or self.pool_id < 0:
            raise ValueError("invalid pool_id")
        if type(self.value_bytes_or_us) is not int and (
            type(self.value_bytes_or_us) is not float or not math.isfinite(self.value_bytes_or_us)
        ):
            raise ValueError("expected a finite pin benefit")


@dataclass(frozen=True, slots=True)
class PinPlan:
    """Optimal reservations in a pool and their eviction-adjusted benefit."""

    pool_id: int
    capacity_bytes: int
    pinned_ids: tuple[str, ...]
    pinned_bytes: int
    avoided_miss_bytes: int
    eviction_tax_bytes: float
    net_benefit: float
    two_cut_ceiling_bytes: int


def solve_pin_packing(
    items: tuple[PinItem, ...], capacity_bytes: int, *, pool_id: int = 0, visits: int = 2,
    kv_and_scratch_bytes: int = 0, unit_bytes: int = 0, victim_eviction_fn=None,
) -> PinPlan:
    """Solve 0/1 packing exactly for a cost depending on the remaining space.

    Keep at most 8192 distinct byte totals, including the zero state. Branch
    over items that would overflow the table. This trades worst-case time
    for bounded DP storage without rounding away non-aligned solutions.
    """
    if any(type(n) is not int or n < 0 for n in (
        capacity_bytes, pool_id, kv_and_scratch_bytes, unit_bytes, visits,
    )) or not visits:
        raise ValueError("expected nonnegative sizes and pool, and positive visits")
    eligible = tuple(item for item in items if item.pool_id == pool_id)
    cap = max(0, capacity_bytes - kv_and_scratch_bytes)
    sizes = [item.size_bytes for item in eligible]
    if not unit_bytes:
        unit_bytes = math.gcd(cap, *sizes) or 1
        if cap // unit_bytes + 1 > 8192:
            unit_bytes = (cap + 4095) // 4096

    def transitions(keys, size):
        for key in keys:
            used = key[0] * unit_bytes + key[1] + size
            if used <= cap:
                yield key, divmod(used, unit_bytes)

    # Exact (bucket, remainder) keys preserve every feasible occupancy. Try
    # small items first so the branch search can prune large items by weight.
    # Keep integer benefits exact through the table, branches and final tax.
    states = {(0, 0): (0, 0)}
    branches = []
    for i in sorted(range(len(eligible)), key=sizes.__getitem__):
        if sizes[i] > cap:
            continue
        if branches and sizes[i] == sizes[branches[-1]]:
            # The previous copy did not change the DP table.
            branches.append(i)
            continue
        # Additions are injective. Count the new keys before mutating a row
        # whenever doubling the current state count could exceed the bound.
        keys = sorted(states, reverse=True)
        if len(states) > 4096:
            additions = sum(dst not in states for _, dst in transitions(keys, sizes[i]))
            if len(states) + additions > 8192:
                branches.append(i)
                continue
        for src, dst in transitions(keys, sizes[i]):
            value, mask = states[src]
            score = value + eligible[i].value_bytes_or_us
            if dst not in states or score > states[dst][0]:
                states[dst] = score, mask | (1 << i)

    # Without eviction costs only record-breaking values can win. Otherwise
    # every feasible total can matter, even for a nonmonotone eviction law.
    choices = []
    for key in sorted(states):
        if victim_eviction_fn is not None or not choices or states[key][0] > states[choices[-1]][0]:
            choices.append(key)
    best, pinned, selected, cost = -math.inf, 0, 0, 0
    # For k pins of a given size, the k most valuable dominate every other
    # choice at the same occupancy. Visit them in descending value order and
    # skip the rest of that size on exclusion, even if the memo table fills.
    branches.sort(key=lambda i: (sizes[i], eligible[i].value_bytes_or_us))
    first_of_size = {}
    for pos, i in enumerate(branches):
        first_of_size.setdefault(sizes[i], pos)
    # At equal occupancy and with the same items left, only a higher gross
    # score can improve any continuation, even with nonmonotone eviction.
    # Bound this cache independently of the exact packing table.
    seen = {}
    stack = [(len(branches), 0, 0, 0)]
    while stack:
        count, base, gross, bits = stack.pop()
        state = count, base
        if gross <= seen.get(state, -math.inf):
            continue
        if state in seen or len(seen) < 8192:
            seen[state] = gross
        if count:
            i = branches[count - 1]
            stack.append((first_of_size[sizes[i]], base, gross, bits))
            if base + sizes[i] <= cap:
                stack.append((count - 1, base + sizes[i],
                              gross + eligible[i].value_bytes_or_us, bits | (1 << i)))
            continue
        stop = bisect_right(choices, divmod(cap - base, unit_bytes))
        for j in range(stop - 1 if victim_eviction_fn is None else 0, stop):
            bucket, rem = choices[j]
            value, mask = states[choices[j]]
            used = base + bucket * unit_bytes + rem
            tax = 0 if victim_eviction_fn is None else victim_eviction_fn(cap - used)
            if type(tax) is not int and not math.isfinite(tax):
                raise ValueError("nonfinite eviction tax")
            if isinstance(tax, float) and tax.is_integer():
                tax = int(tax)
            # Keep integer scores exact even when the tax is fractional.
            # Round to the public float result only after selecting the winner.
            total = gross + value
            net = total - (Fraction(tax) if type(total) is int and isinstance(tax, float) else tax)
            if net > best or (net == best and used < pinned):
                best, pinned, selected, cost = net, used, bits | mask, tax
    ids = tuple(item.item_id for i, item in enumerate(eligible) if selected & (1 << i))
    if isinstance(best, Fraction):
        best = float(best)
    ceiling = min(sum(sizes), 2 * capacity_bytes) if visits >= 2 else 0
    return PinPlan(pool_id, capacity_bytes, ids, pinned, (visits - 1) * pinned, cost, best, ceiling)


def price_partial_slot_inversion(
    fabric: ResourceFabricGraph, *, partials_per_layer_bytes: int, layers: int, kv_bytes: int,
    external_pressure_bytes: int, isolated_kv_saving_us_per_layer: float,
) -> dict[str, float]:
    """Price cumulative partial writes and reads, including displaced resident lines."""
    sizes = (partials_per_layer_bytes, kv_bytes, external_pressure_bytes)
    if any(type(n) is not int or n < 0 for n in sizes) or type(layers) is not int or layers < 1:
        raise ValueError("expected nonnegative byte counts and positive layer count")
    _check_duration("isolated_kv_saving_us_per_layer", isolated_kv_saving_us_per_layer)
    partials = 2 * layers * partials_per_layer_bytes
    base = kv_bytes + external_pressure_bytes
    total = base + partials
    outer, main = fabric.outer_cache_tier(), fabric.main_tier()
    if outer is None:
        ratio = hit_fraction = hit_rate = eviction_us = 0.0
        effective = main.rw_gbs
        partial_us = partials / (1000.0 * effective)
    else:
        cap = outer.full_hit_bytes
        ratio = total / cap
        hit_rate = outer.hit_rate(total)
        headroom = max(0, cap - base)
        hits = min(partials, headroom)
        hit_fraction = hits / partials if partials else float(headroom > 0)
        tail_cap = max(0, outer.partial_hit_tail_bytes - max(cap, base))
        tail = min(partials - hits, tail_cap) if outer.tail_gbs else 0
        dram = partials - hits - tail
        partial_us = (hits / outer.rw_gbs + (tail / outer.tail_gbs if outer.tail_gbs else 0.0)
                      + dram / main.rw_gbs) / 1000.0
        effective = outer.rw_gbs if headroom else main.rw_gbs
        if partial_us:
            effective = partials / (1000.0 * partial_us)
        refill = max(0.0, 1.0 / main.read_gbs - 1.0 / outer.read_gbs)
        writeback = max(0.0, 1.0 / main.write_gbs - 1.0 / outer.write_gbs)
        eviction_us = min(dram, base) * (refill + 0.5 * writeback) / 1000.0
    saving = layers * isolated_kv_saving_us_per_layer
    return {
        "cumulative_partial_traffic_bytes": float(partials),
        "total_cache_demand_bytes": float(total),
        "cache_pressure_ratio": ratio,
        "cache_hit_fraction": hit_fraction,
        "hit_rate": hit_rate,
        "effective_rw_gbs": effective,
        "partial_traffic_us": partial_us,
        "eviction_us": eviction_us,
        "isolated_kv_saving_us": saving,
        "net_delta_us": partial_us + eviction_us - saving,
    }
