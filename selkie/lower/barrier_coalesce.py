"""External island cuts and a byte-range audit of their visibility guarantees."""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from ..ir import AccessMode
from .dag_scheduler import Op, _effects
from .execution_ir import BarrierKind, FillNode, LaunchNode, RuntimeOwners, StorageClass
from .execution_plan import ExecutionPlan, _check_concurrent_ranges, _physical_alias_sets

STAGE_DISPATCH = 1
STAGE_BLIT = 2
_BOTH = STAGE_DISPATCH | STAGE_BLIT

# Stage 1 reference calibrations in microseconds, local to these estimates.
METAL4_INTRA_ENCODER_US_PER_BAR = 3.341
METAL4_SEPARATE_ENCODER_US_PER_BAR = 7.406
METAL4_PERSISTENT_ATOMIC_US_PER_BAR = 4.683
CUDA_L4_GRAPH_US_PER_BAR = 1.024
CUDA_L4_SYNCTHREADS_US = 0.213
PDL_ELIGIBLE_ARCHS = frozenset({"sm90", "sm100", "sm103"})

_NONE, _WAR, _RAW, _BLIT, _PDL = BarrierKind
_CUDA = ("cuda", "cuda_cute")
_HIP = ("hip", "rocm_hip")
Span = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class Boundary:
    before_epoch: int
    kind: BarrierKind
    slots: tuple[int, ...]
    src_stages: int
    dst_stages: int
    device_visibility: bool
    predecessors: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MetalVisibilitySpec:
    after_stages: int
    before_stages: int
    device_visibility: bool
    api_mask: str


@dataclass(frozen=True, slots=True)
class LtwClearHoist:
    epoch_index: int
    op_id: str
    slot_id: int
    hoisted_to: int
    reason: str


@dataclass(frozen=True, slots=True)
class CoalesceDiagnostic:
    code: str
    epoch_index: int
    detail: str


@dataclass(frozen=True, slots=True)
class PdlDecision:
    src_op_id: str
    dst_op_id: str
    dst_epoch: int
    eligible: bool
    reason: str


@dataclass(frozen=True, slots=True)
class HipStreamPlan:
    epoch_count: int
    worker_streams: int
    fork_events: int
    join_events: int
    pruned_waits: int
    cross_xcd_persistent_enabled: bool
    pdl_serialized: int


@dataclass(frozen=True, slots=True)
class IslandSchedule:
    source_digest: str
    contracts: tuple[Any, ...]
    boundaries: tuple[Boundary, ...]
    estimated_saving_us: float
    rejected: tuple[tuple[str, str], ...]
    diagnostics: tuple[CoalesceDiagnostic, ...] = ()
    original_external_barriers: int = 0
    coalesced_external_barriers: int = 0
    encoder_splits: int = 0
    redundant_barriers: int = 0
    hoisted_ltw_clears: tuple[LtwClearHoist, ...] = ()
    pdl_decisions: tuple[PdlDecision, ...] = ()
    hip_stream_plan: HipStreamPlan | None = None
    backend: str = "generic"
    arch: str = ""


def metal4_visibility_for_barrier(kind: BarrierKind) -> MetalVisibilitySpec:
    if kind is _NONE:
        return MetalVisibilitySpec(0, 0, False, "")
    if kind is _WAR:
        return MetalVisibilitySpec(STAGE_DISPATCH, STAGE_DISPATCH, False, "MTL4VisibilityOptionNone")
    # Metal serializes programmatic dependencies.
    stages = _BOTH if kind is _BLIT else STAGE_DISPATCH
    return MetalVisibilitySpec(stages, stages, True, "MTL4VisibilityOptionDevice")


def metal4_order_blit() -> MetalVisibilitySpec:
    return MetalVisibilitySpec(_BOTH, STAGE_BLIT, True, "MTL4VisibilityOptionDevice")


def can_use_pdl_edge(
    *, arch: str, has_pdl: bool, explicit_dag: bool, pure_raw: bool,
    exact_byte_coverage: bool, singleton_endpoints: bool,
    producer_unconditional_trigger: bool, consumer_dep_sync: bool, exact_binding_provenance: bool,
    src_epoch: int | None = None, dst_epoch: int | None = None, adjacent: bool | None = None,
    transfer: bool = False, conditional: bool = False,
) -> tuple[bool, str]:
    """Return the first missing requirement. Epoch numbers override a claimed adjacency."""
    if src_epoch is not None or dst_epoch is not None:
        adjacent = (src_epoch is not None and dst_epoch is not None and
                    0 <= src_epoch == dst_epoch - 1 and adjacent is not False)
    for ok, reason in (
        (arch in PDL_ELIGIBLE_ARCHS, "UNSUPPORTED_ARCH"), (has_pdl, "NO_PDL"),
        (explicit_dag, "NOT_EXPLICIT_DAG"), (not transfer, "TRANSFER"),
        (not conditional, "CONDITIONAL"), (pure_raw, "NOT_PURE_RAW"),
        (singleton_endpoints, "NON_SINGLETON"), (adjacent, "NON_ADJACENT"),
        (exact_byte_coverage, "INEXACT_BYTE_COVERAGE"),
        (producer_unconditional_trigger, "MISSING_UNCONDITIONAL_TRIGGER"),
        (consumer_dep_sync, "MISSING_DEP_SYNC"),
        (exact_binding_provenance, "INEXACT_BINDING_PROVENANCE"),
    ):
        if ok is not True:
            return False, reason
    return True, "OK"


def _stage(op: Op) -> int:
    return STAGE_DISPATCH if isinstance(op, LaunchNode) else STAGE_BLIT


def _mask(kind: BarrierKind, stage: int) -> MetalVisibilitySpec:
    if stage == STAGE_BLIT:
        return metal4_order_blit()
    if kind is _PDL:
        return MetalVisibilitySpec(STAGE_DISPATCH, STAGE_DISPATCH, False, "")
    return metal4_visibility_for_barrier(kind)


def _stronger(a: BarrierKind, b: BarrierKind) -> BarrierKind:
    # PDL is considered separately after joining all completion requirements.
    return max(a, b, key=lambda k: k.value)


@dataclass(frozen=True, slots=True)
class _Tape:
    backing: dict[int, int]
    ops: dict[str, Op]
    index: dict[str, int]
    spans: dict[str, tuple[tuple[Span, bool], ...]]
    pinned: dict[int, BarrierKind]
    entry: list[int]


def _tape(plan: ExecutionPlan, contracts: tuple[Any, ...], line: int) -> _Tape:
    """Normalize physical addresses and validate the structural part of trusted contracts."""
    if line < 1:
        raise ValueError("invalid cache line size")
    groups, _ = _physical_alias_sets(plan)
    backing = {s.slot_id: s.slot_id for s in plan.slots}
    for group in groups:
        backing.update(dict.fromkeys(group, group[0]))
    kernels = {k.kernel_id: k for k in plan.kernels}
    ops, index, spans = {}, {}, {}
    pinned: dict[int, BarrierKind] = {}
    epochs = plan.epochs
    entry = list(range(len(epochs)))
    protected = set()

    def pin(i: int, kind: BarrierKind) -> None:
        if i < len(epochs) and kind is not _NONE:
            kind = _RAW if kind is _PDL else kind
            pinned[i] = _stronger(pinned.get(i, _NONE), kind)

    for i, epoch in enumerate(epochs):
        if not epoch.barrier_slots and epoch.pre_barrier in (_RAW, _WAR, _BLIT):
            pin(i, epoch.pre_barrier)
        special = bool(epoch.partition_proofs)
        for op in epoch.ops:
            if op.op_id in ops:
                raise ValueError("duplicate operation")
            ops[op.op_id], index[op.op_id] = op, i
            if isinstance(op, LaunchNode):
                kernel = kernels[op.kernel_id]
                special |= (op.conditional is not None or kernel.classify_cutoff is not None
                            or kernel.run_owner is not None)
                if 0 in op.grid:
                    spans[op.op_id] = ()
                    continue
            row = []
            for s, lo, hi, mode, _ in _effects(op, plan.slots, plan.rcb_slot):
                if not 0 <= lo < hi <= plan.slots[s].nbytes:
                    raise ValueError("invalid byte range")
                row.append(((backing[s], lo, hi), mode is not AccessMode.READ))
            spans[op.op_id] = tuple(row)
        if special:
            protected.add(i)
            for cut in (i, i + 1):
                if cut < len(epochs):
                    pin(cut, _BLIT if epochs[cut].pre_barrier is _BLIT else _RAW)
        for proof in epoch.partition_proofs:
            if proof.source_op_id:
                src = proof.source_op_id
                if index.get(src, i) >= i:
                    raise ValueError("missing partition producer")
                protected.add(index[src])
                if _stage(ops[src]) == STAGE_BLIT:
                    pin(i, _BLIT)

    occupied: set[int] = set()
    for contract in contracts:
        a, b = contract.first_epoch, contract.stop_epoch
        if (not 0 <= a < b <= len(epochs) or occupied.intersection(range(a, b))
                or getattr(contract, "source_digest", plan.plan_digest) != plan.plan_digest
                or tuple(contract.op_ids) != tuple(o.op_id for e in epochs[a:b] for o in e.ops)
                or protected.intersection(range(a, b)) or any(i in pinned for i in range(a + 1, b))
                or any(not isinstance(o, LaunchNode) or 0 in o.grid for e in epochs[a:b] for o in e.ops)):
            raise ValueError("invalid or pinned island contract")
        occupied.update(range(a, b))
        entry[a:b] = [a] * (b - a)
        pin(a, getattr(contract, "entry_fence", _NONE))
        exit_kind = getattr(contract, "exit_fence", _NONE)
        exit_epoch = getattr(contract, "exit_epoch", None)
        if exit_epoch is not None and (type(exit_epoch) is not int or exit_epoch != b):
            raise ValueError("island exit must belong to successor")
        pin(b, exit_kind)
    return _Tape(backing, ops, index, spans, pinned, entry)


@dataclass(frozen=True, slots=True)
class _Edge:
    src: str
    dst: str
    kind: str
    span: Span


def _dependencies(plan: ExecutionPlan, tape: _Tape) -> dict[int, list[_Edge]]:
    """Split at every endpoint. Publish concurrent co-writers as a set."""
    ends: dict[int, set[int]] = defaultdict(set)
    for row in tape.spans.values():
        for (s, lo, hi), _ in row:
            ends[s].update((lo, hi))
    points = {s: sorted(values) for s, values in ends.items()}
    writers: dict[Span, set[str]] = {}
    readers: dict[Span, set[str]] = defaultdict(set)
    result: dict[int, list[_Edge]] = defaultdict(list)
    for i, epoch in enumerate(plan.epochs):
        new_writers: dict[Span, set[str]] = defaultdict(set)
        new_readers: dict[Span, set[str]] = defaultdict(set)
        for op in epoch.ops:
            for (s, lo, hi), write in tape.spans[op.op_id]:
                p = points[s]
                for j in range(bisect_left(p, lo), bisect_left(p, hi)):
                    cell = s, p[j], p[j + 1]
                    (new_writers if write else new_readers)[cell].add(op.op_id)
        for table, write in ((new_readers, False), (new_writers, True)):
            for cell, names in table.items():
                for dst in sorted(names):
                    for src in sorted(writers.get(cell, ())):
                        if tape.entry[tape.index[src]] != tape.entry[i]:
                            result[tape.entry[i]].append(_Edge(src, dst, "WAW" if write else "RAW", cell))
                    if write:
                        for src in sorted(readers.get(cell, ())):
                            if tape.entry[tape.index[src]] != tape.entry[i]:
                                result[tape.entry[i]].append(_Edge(src, dst, "WAR", cell))
        for cell in new_writers:
            readers.pop(cell, None)
        writers.update(new_writers)
        for cell, names in new_readers.items():
            readers[cell].update(names - new_writers.get(cell, set()))
    return result


def _merge(spans: Sequence[Span]) -> tuple[Span, ...]:
    result: list[Span] = []
    for s, lo, hi in sorted(spans):
        if result and result[-1][0] == s and result[-1][2] == lo:
            result[-1] = s, result[-1][1], hi
        else:
            result.append((s, lo, hi))
    return tuple(result)


def _get(proof: Any, key: str, default: Any = None) -> Any:
    return proof.get(key, default) if isinstance(proof, Mapping) else getattr(proof, key, default)


def _pdl_decision(plan: ExecutionPlan, tape: _Tape, edges: list[_Edge], proof: Any,
                  arch: str, has_pdl: bool, explicit: bool) -> PdlDecision:
    src, dst = edges[0].src, edges[0].dst
    a, b = tape.index[src], tape.index[dst]
    u, v = tape.ops[src], tape.ops[dst]
    resources = _get(proof, "resources", ())
    coverage = _merge([e.span for e in edges if e.kind == "RAW"])
    exact = (bool(coverage) and _get(proof, "exact_byte_coverage", True) is True
             and all(type(x) is int for span in resources for x in span)
             and all(s in tape.backing and 0 <= lo < hi <= plan.slots[s].nbytes
                     for s, lo, hi in resources)
             and _merge([(tape.backing[s], lo, hi) for s, lo, hi in resources]) == coverage)
    ok, reason = can_use_pdl_edge(
        arch=arch, has_pdl=has_pdl, explicit_dag=explicit, src_epoch=a, dst_epoch=b,
        transfer=not isinstance(u, LaunchNode) or not isinstance(v, LaunchNode),
        conditional=any(isinstance(op, LaunchNode) and op.conditional is not None for op in (u, v)),
        pure_raw=all(e.kind == "RAW" for e in edges), exact_byte_coverage=exact,
        singleton_endpoints=all(len(plan.epochs[i].ops) == 1 and not plan.epochs[i].concurrent
                                for i in (a, b)),
        producer_unconditional_trigger=_get(proof, "producer_unconditional_trigger", False),
        consumer_dep_sync=_get(proof, "consumer_dep_sync", False),
        exact_binding_provenance=(_get(proof, "exact_binding_provenance", False) is True
                                  and _get(proof, "resource_plan_digest", plan.plan_digest)
                                  == plan.plan_digest))
    if ok and not (isinstance(u, LaunchNode) and u.pdl_overlap and
                   isinstance(v, LaunchNode) and v.pdl_overlap):
        ok, reason = False, "ENDPOINT_NOT_OPTED_IN"
    return PdlDecision(src, dst, b, ok, reason)


def _metal_plans(plan: ExecutionPlan, tape: _Tape, encoder_ids: Sequence[int] | None,
                 single: bool, hoist: bool, diagnostics: list[CoalesceDiagnostic],
                 ) -> tuple[int, tuple[LtwClearHoist, ...]]:
    if encoder_ids is not None and len(encoder_ids) != len(plan.epochs):
        raise ValueError("expected one encoder id per epoch")
    previous = None
    splits = start = 0
    clears = []
    touched: set[int] = set()
    blocked = False
    for i, e in enumerate(plan.epochs):
        if encoder_ids is not None and i and encoder_ids[i] != encoder_ids[i - 1]:
            start = i
            touched.clear()
            blocked = False
        blocked |= i in tape.pinned
        if isinstance(e.ops[0], LaunchNode):
            if previous is not None and (not single or encoder_ids is not None
                                         and encoder_ids[i] != encoder_ids[previous]):
                splits += 1
                diagnostics.append(CoalesceDiagnostic("encoder_split", i, "compute encoder changed"))
            previous = i
        for op in e.ops:
            if (hoist and not blocked and i > start and isinstance(op, FillNode) and op.value == 0
                    and plan.slots[op.slot_id].storage is StorageClass.LTW_SLAB
                    and tape.backing[op.slot_id] not in touched):
                clears.append(LtwClearHoist(i, op.op_id, op.slot_id, start, "first use of slab"))
            touched.update(s for (s, _, _), _ in tape.spans[op.op_id])
    return splits, tuple(clears)


def _hip_plan(plan: ExecutionPlan, boundaries: list[Boundary], limit: int,
              enabled: bool) -> HipStreamPlan:
    if limit < 1:
        raise ValueError("invalid HIP stream count")
    forks = joins = workers = pruned = serialized = 0
    main: set[str] = set()
    events: list[set[str]] = []
    cuts = {b.before_epoch: b for b in boundaries}
    for i, epoch in enumerate(plan.epochs):
        serialized += epoch.pre_barrier is _PDL
        cut = cuts.get(i)
        preds = set(cut.predecessors) if cut and cut.slots else set()
        # All recorded worker events have joined the main stream. A single
        # event must cover the whole wait, including every fan-in branch.
        if preds and any(preds <= event for event in events):
            pruned += 1
        if epoch.concurrent:
            width = min(len(epoch.ops), limit)
            workers = max(workers, width)
            forks += 1
            joins += width
            events = [main | {op.op_id for op in epoch.ops[j::width]} for j in range(width)]
        main.update(op.op_id for op in epoch.ops)
    return HipStreamPlan(len(plan.epochs), workers, forks, joins, pruned, enabled, serialized)


def coalesce_boundaries(
    plan: ExecutionPlan, contracts: tuple[Any, ...] = (), engine: Any = None, *,
    backend: str = "generic", arch: str = "", has_pdl: bool = False, explicit_dag: bool = True,
    preserve_pdl: bool = True, pdl_proofs: Sequence[Any] = (),
    encoder_ids: Sequence[int] | None = None, single_encoder_active: bool = True,
    hoist_ltw_clears: bool = True, allow_hip_cross_xcd_persistent: bool = False,
    hip_cross_xcd_certified: bool = False, hip_max_streams: int = 4, cache_line_bytes: int = 128,
) -> IslandSchedule:
    """Plan external barriers without modifying the source tape or launching kernels.

    CUDA proofs supply src, dst, resources (slot, lo, hi), producer_unconditional_trigger,
    consumer_dep_sync and exact_binding_provenance. A byte proof alone cannot certify
    kernel code. Any supplied resource_plan_digest must match the tape.
    """
    tape = _tape(plan, contracts, cache_line_bytes)
    deps = _dependencies(plan, tape)
    if engine is not None:
        engine_arch = getattr(engine, "arch", "")
        has_pdl = has_pdl and getattr(engine, "has_pdl", False) is True
        if not arch or engine_arch not in PDL_ELIGIBLE_ARCHS:
            arch = engine_arch
        hip_cross_xcd_certified = (hip_cross_xcd_certified
                                   and getattr(engine, "cross_xcd_certified", False) is True)
    proofs = {}
    for proof in pdl_proofs:
        key = _get(proof, "src"), _get(proof, "dst")
        if key in proofs or any(k not in tape.ops for k in key):
            raise ValueError("duplicate or unknown PDL endpoint")
        proofs[key] = proof
    boundaries: list[Boundary] = []
    decisions: list[PdlDecision] = []
    diagnostics = [CoalesceDiagnostic("ZERO_GRID_SKIP", tape.index[name], name)
                   for name, op in tape.ops.items() if isinstance(op, LaunchNode) and 0 in op.grid]
    # Empty slot lists cover every backing allocation.
    last_cut: dict[tuple[int | None, int, BarrierKind], int] = {}
    members = {name for c in contracts for name in c.op_ids}
    for i, epoch in enumerate(plan.epochs):
        if tape.entry[i] != i:
            continue
        stage = _stage(epoch.ops[0])
        kind = tape.pinned.get(i, _NONE)
        pending = []
        pairs: dict[tuple[str, str], list[_Edge]] = defaultdict(list)
        for edge in deps[i]:
            pairs[edge.src, edge.dst].append(edge)
            if stage == STAGE_BLIT or _stage(tape.ops[edge.src]) == STAGE_BLIT:
                need = _BLIT
            else:
                need = _WAR if edge.kind == "WAR" else _RAW
            last = max(last_cut.get((None, stage, need), -1),
                       last_cut.get((edge.span[0], stage, need), -1))
            if tape.index[edge.src] >= last:
                pending.append(edge)
                kind = _stronger(kind, need)
        if backend in _CUDA:
            for key, edges in pairs.items():
                decision = _pdl_decision(plan, tape, edges, proofs.get(key), arch, has_pdl, explicit_dag)
                if decision.eligible and (not preserve_pdl or i in tape.pinned or members.intersection(key)
                                          or any((e.src, e.dst) != key for e in pending)):
                    decision = replace(decision, eligible=False, reason="COMPLETION_REQUIRED")
                if decision.eligible:
                    kind = _PDL
                decisions.append(decision)
            if epoch.pre_barrier is _PDL and not pairs:
                src = plan.epochs[i - 1].ops[0].op_id if i else ""
                decisions.append(PdlDecision(src, epoch.ops[0].op_id, i, False, "NO_RAW_EDGE"))
        if epoch.pre_barrier is _PDL and kind is not _PDL:
            kind = _stronger(kind, _RAW)
        if kind is _NONE:
            continue
        if stage == STAGE_BLIT:
            kind = _BLIT
        spec = _mask(kind, stage)
        preds = {e.src for e in pending}
        preds.update(p.source_op_id for p in epoch.partition_proofs if p.source_op_id)
        slots = tuple(sorted({e.span[0] for e in pending}))
        if i in tape.pinned:
            slots = ()
            if i:
                preds.update(o.op_id for o in plan.epochs[i - 1].ops)
        if kind is not _PDL:
            for slot in slots or (None,):
                for need in (_WAR, _RAW, _BLIT):
                    if need.value <= kind.value:
                        last_cut[slot, stage, need] = i
        boundaries.append(Boundary(i, kind, slots, spec.after_stages, spec.before_stages,
                                   spec.device_visibility, tuple(sorted(preds))))

    original = sum(e.pre_barrier is not _NONE for e in plan.epochs)
    retained = {b.before_epoch for b in boundaries}
    redundant = sum(e.pre_barrier is not _NONE and i not in retained
                    for i, e in enumerate(plan.epochs))
    savings = 0.
    splits = 0
    clears: tuple[LtwClearHoist, ...] = ()
    hip = None
    if backend == "metal4":
        splits, clears = _metal_plans(plan, tape, encoder_ids, single_encoder_active,
                                      hoist_ltw_clears, diagnostics)
        savings = (splits * (METAL4_SEPARATE_ENCODER_US_PER_BAR - METAL4_INTRA_ENCODER_US_PER_BAR)
                   + redundant * METAL4_INTRA_ENCODER_US_PER_BAR)
    elif backend in _CUDA:
        savings = redundant * CUDA_L4_GRAPH_US_PER_BAR
    elif backend in _HIP:
        if allow_hip_cross_xcd_persistent and not hip_cross_xcd_certified:
            diagnostics.append(CoalesceDiagnostic("HIP_CROSS_XCD_UNCERTIFIED", -1,
                                                  "cross-XCD persistence disabled"))
        hip = _hip_plan(plan, boundaries, hip_max_streams,
                        bool(allow_hip_cross_xcd_persistent and hip_cross_xcd_certified))
    rejected = tuple((d.dst_op_id, d.reason) for d in decisions if not d.eligible)
    return IslandSchedule(plan.plan_digest, contracts, tuple(boundaries), savings, rejected,
                          tuple(diagnostics), original, len(boundaries), splits, redundant,
                          clears, tuple(decisions), hip, backend, arch)


def verify_coalesced_boundaries(
    plan: ExecutionPlan, schedule: IslandSchedule, *, cache_line_bytes: int = 128,
) -> dict[str, object]:
    """Check all overlapping pairs independently of the planner's byte-cell basis."""
    if schedule.source_digest != plan.plan_digest:
        raise ValueError("stale source_digest")
    tape = _tape(plan, schedule.contracts, cache_line_bytes)
    cuts: dict[int, Boundary] = {}
    programmatic: dict[int, str] = {}
    members = {name for c in schedule.contracts for name in c.op_ids}
    for boundary in schedule.boundaries:
        i, kind = boundary.before_epoch, boundary.kind
        if (not 0 <= i < len(plan.epochs) or i in cuts or tape.entry[i] != i
                or not isinstance(kind, BarrierKind) or kind is _NONE):
            raise ValueError("invalid boundary cut")
        epoch = plan.epochs[i]
        stage = _stage(epoch.ops[0])
        spec = _mask(kind, stage)
        if (boundary.src_stages != spec.after_stages or boundary.dst_stages != spec.before_stages
                or boundary.device_visibility is not spec.device_visibility
                or stage == STAGE_BLIT and kind is not _BLIT):
            raise ValueError("stage mask or device visibility mismatch")
        if any(tape.index.get(name, i) >= i for name in boundary.predecessors):
            raise ValueError("invalid predecessor")
        if kind is _PDL:
            if (not i or schedule.backend not in _CUDA
                    or schedule.arch and schedule.arch not in PDL_ELIGIBLE_ARCHS):
                raise ValueError("unsupported PDL boundary")
            prev = plan.epochs[i - 1]
            u, v = prev.ops[0], epoch.ops[0]
            if (any(e.concurrent or len(e.ops) != 1 for e in (prev, epoch))
                    or any(not isinstance(op, LaunchNode) or not op.pdl_overlap
                           or op.conditional is not None or op.op_id in members for op in (u, v))
                    or boundary.predecessors != (u.op_id,)
                    or not any(d.eligible and (d.src_op_id, d.dst_op_id, d.dst_epoch)
                               == (u.op_id, v.op_id, i) for d in schedule.pdl_decisions)):
                raise ValueError("uncertified or non-adjacent PDL")
            programmatic[i] = u.op_id
        cuts[i] = boundary
    for i, required in tape.pinned.items():
        b = cuts.get(i)
        if (b is None or b.slots or b.kind is _PDL or b.kind.value < required.value
                or any(p.source_op_id and p.source_op_id not in b.predecessors
                       for p in plan.epochs[i].partition_proofs)):
            raise ValueError("missing global, contract or partition visibility")
    # Replay owner proofs on the retained barriers, including producer lifetime.
    owners = RuntimeOwners(plan.slots, plan.kernels, cache_line_bytes, rcb_slot=plan.rcb_slot)
    history: dict[tuple[int, int, bool, int | None], list[int]] = defaultdict(list)
    ranges: dict[int, list[tuple[int, int, str, bool]]] = defaultdict(list)
    mutable = set()
    for i, epoch in enumerate(plan.epochs):
        b = cuts.get(i)
        kind = b.kind if b else _NONE
        stage = _stage(epoch.ops[0])
        if b and kind is not _PDL:
            for source in (STAGE_DISPATCH, STAGE_BLIT):
                if b.src_stages & source:
                    for slot in b.slots or (None,):
                        history[source, stage, False, slot].append(i)
                        if b.device_visibility:
                            history[source, stage, True, slot].append(i)
        pairs = owners.step(replace(epoch, pre_barrier=kind))
        if epoch.concurrent:
            launches = [(op.op_id, [(tape.backing[s], lo, hi, mode, tag)
                                    for s, lo, hi, mode, tag in _effects(op, plan.slots, plan.rcb_slot)])
                        for op in epoch.ops if tape.spans[op.op_id]]
            for line in (None, cache_line_bytes):
                _check_concurrent_ranges(plan, launches, owners.proofs, line, pairs=pairs,
                                         epoch_id=epoch.epoch_id)
        for op in epoch.ops:
            for (s, lo, hi), write in tape.spans[op.op_id]:
                ranges[s].append((lo, hi, op.op_id, write))
                if write:
                    mutable.add(s)

    checked = enclosed = 0
    used = set()
    for s in mutable:
        active: list[tuple[int, str, bool]] = []
        for lo, hi, name, write in sorted(ranges[s]):
            active = [item for item in active if item[0] > lo]
            for _, peer, other_write in active:
                if not (write or other_write):
                    continue
                if tape.index[name] == tape.index[peer]:
                    if name != peer and _stage(tape.ops[name]) == STAGE_BLIT:
                        raise ValueError("conflicting physical blit ranges in one epoch")
                    continue  # Dispatch peers were checked with the scoped owner proofs.
                src, dst, sw, dw = (peer, name, other_write, write)
                if tape.index[src] > tape.index[dst]:
                    src, dst, sw, dw = dst, src, dw, sw
                a, b = tape.index[src], tape.index[dst]
                checked += 1
                if tape.entry[a] == tape.entry[b]:
                    enclosed += 1
                    continue
                x, y = _stage(tape.ops[src]), _stage(tape.ops[dst])
                device = sw or STAGE_BLIT in (x, y)
                if tape.entry[b] == a + 1 and (witness := cuts.get(a + 1)):
                    if src not in witness.predecessors or witness.slots and s not in witness.slots:
                        raise ValueError("missing immediate predecessor or backing slot")
                # A compatible global or slot cut must fall in (source, entry].
                if any(bisect_left(times, a + 1) < bisect_left(times, tape.entry[b] + 1)
                       for times in (history[x, y, device, None], history[x, y, device, s])):
                    continue
                if programmatic.get(b) == src and a == b - 1 and sw and not dw:
                    used.add(b)
                    continue
                raise ValueError(f"missing visibility or execution barrier for {src} -> {dst}")
            active.append((hi, name, write))
    if used != programmatic.keys():
        raise ValueError("PDL without an adjacent RAW dependency")
    return dict(ok=True, hazard_violations=0, checked_edges=checked,
                retained_boundaries=len(cuts), enclosed_edges=enclosed)
