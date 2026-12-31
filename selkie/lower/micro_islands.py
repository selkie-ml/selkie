"""Companion IR, interval selection and launch proofs for micro-islands."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from enum import IntEnum
from graphlib import CycleError, TopologicalSorter
from math import floor, prod
from sys import float_info

from ..algebra.resource_fabric import EngineNode, ResourceFabricGraph, Scope
from ..algebra.ring import RingProtocol, verify_ring_credits
from ..ops import OpKind
from .execution_ir import BarrierKind
from .fusion_cost import FusionCostProfile, KernelFootprint, compute_occupancy


class IslandVerificationError(ValueError):
    """A failed proof obligation with a stable machine-readable reason."""

    code: str

    def __init__(self, code: str, detail: str = ""):
        self.code = code
        super().__init__(f"{code}: {detail}" if detail else code)


def _require(condition, code="INVALID_INPUT"):
    if not condition:
        raise IslandVerificationError(code)


def _uint(x):
    return type(x) is int and 0 <= x <= float_info.max


def _positive(x):
    return _uint(x) and x > 0


def _amount(x):
    return type(x) in (int, float) and 0 <= x <= float_info.max


def _name(x):
    return isinstance(x, str) and bool(x.strip())


class MicroIslandTier(IntEnum):
    TIER1_INTRA_WG = 1
    TIER2_COALESCED = 2
    TIER3_PERSISTENT = 3


class SyncScope(IntEnum):
    WORKGROUP = 1
    CLUSTER = 2
    DEVICE = 3


@dataclass(frozen=True, slots=True)
class HardwareCoherencyProfile:
    arch: str
    sku: str
    n_cores: int
    l2_bytes: int
    tier1_tg_cap: int
    min_occ: int = 2
    l2_frac: float = 0.0
    has_coherent_plain_device_io: bool = False
    has_device_acq_rel: bool = False
    cooperative_launch: bool = False
    progress_certified: bool = False
    cross_xcd_certified: bool = False
    has_pdl: bool = False
    pdl_overlap_us: float = 0.0
    raw_barrier_us: float = 0.0
    grid_tgs_cap: int | None = None
    smem_cliff_bytes: int | None = None
    smem_cliff_grid: int | None = None
    tmem_cols_cap: int = 0
    certificate_key: str = ""
    forward_progress_scope: Scope = Scope.NONE


def apple10_profile(*, n_cores=80, l2_bytes=64 << 20, sku="apple10"):
    return HardwareCoherencyProfile(
        "apple10", sku, n_cores, l2_bytes, 16_384, l2_frac=0.5, has_device_acq_rel=True,
        grid_tgs_cap=480, smem_cliff_bytes=16_384, smem_cliff_grid=240)


def l4_sm89_profile():
    return HardwareCoherencyProfile(
        "sm89", "l4_sm89", 58, 50_331_648, 49_152, l2_frac=0.5,
        has_coherent_plain_device_io=True, has_device_acq_rel=True, cooperative_launch=True,
        progress_certified=True, cross_xcd_certified=True, forward_progress_scope=Scope.DEVICE)


def mi300x_gfx942_profile(*, l2_bytes=32 << 20):
    return HardwareCoherencyProfile(
        "gfx942", "mi300x_gfx942", 304, l2_bytes, 32_768, l2_frac=0.8,
        has_device_acq_rel=True, cooperative_launch=True)


def b300_sm103_profile(*, n_cores=148, l2_bytes=128 << 20):
    return HardwareCoherencyProfile(
        "sm103", "b300_288gb_sm103", n_cores, l2_bytes, 231_424, l2_frac=0.8,
        has_coherent_plain_device_io=True, has_device_acq_rel=True, cooperative_launch=True,
        tmem_cols_cap=512, has_pdl=True)


def b300_mig18_sm103_profile():
    return replace(b300_sm103_profile(n_cores=18, l2_bytes=15_859_712),
                   sku="b300_mig1g_sm103", pdl_overlap_us=29.697, raw_barrier_us=0.3679)


@dataclass(frozen=True, slots=True)
class CoherentReductionHandoff:
    """Opt-in atomic_uint reduction, independent of bulk device IO."""

    slot_id: int
    nbytes: int
    participants: int
    uses_atomic_uint: bool = True
    is_bulk_activation: bool = False
    after_stage: int = 0


def validate_coherent_reduction_handoff(handoff: CoherentReductionHandoff) -> None:
    _require(isinstance(handoff, CoherentReductionHandoff)
             and _uint(handoff.slot_id) and _uint(handoff.after_stage)
             and _positive(handoff.nbytes) and handoff.nbytes <= 65_536
             and _positive(handoff.participants) and handoff.uses_atomic_uint is True
             and handoff.is_bulk_activation is False, "INVALID_REDUCTION_HANDOFF")


@dataclass(frozen=True, slots=True)
class SmemUnionAllocation:
    """Half-open stage lifetime [start_stage, end_stage) and byte range."""

    slot_id: int
    offset: int
    nbytes: int
    start_stage: int
    end_stage: int
    requires_war_barrier: bool = False
    reused_with_slot: int | None = None
    war_barrier_after_stage: int | None = None


@dataclass(frozen=True, slots=True)
class TileAccess:
    op_id: str
    slot_id: int
    offset: int
    width: int
    stride: int
    tile_count: int
    is_write: bool
    owner_wg_map: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class TileAtomicBarrier:
    after_stage: int
    scope: SyncScope
    participants: int
    counter_offset: int
    generation_offset: int
    generation: int
    waits_for_generation: int | None = None
    holds_prior_credit: bool = False
    waits_on_other_team: bool = False


@dataclass(frozen=True, slots=True)
class IslandOccupancy:
    regs_per_thread: int
    static_smem_bytes: int
    dynamic_smem_bytes: int
    tmem_cols: int
    lmem_spill_store_bytes: int
    lmem_spill_load_bytes: int
    active_blk_per_core: int
    binary_digest: str
    certified: bool


@dataclass(frozen=True, slots=True)
class IslandWorkload:
    batch: int
    weight_bytes: int
    other_live_l2_bytes: int
    grid_tgs: int
    b_star_max: int
    predicted_b_star: float
    baseline_us: float
    persistent_us: float
    noise_us: float
    crosses_xcd: bool = False
    cooperative_dispatch: bool = False
    delta_t_sync_us: float | None = None
    m_io_us_per_batch: float = 0.0
    delta_t_grid_us: float = 0.0
    num_boundaries: int = 0
    tau_noise_us: float = 0.25


@dataclass(frozen=True, slots=True)
class MicroIslandSpec:
    source_digest: str
    engine_id: str
    tier: MicroIslandTier
    sync_scope: SyncScope
    first_epoch: int
    stop_epoch: int
    op_ids: tuple[str, ...]
    grid: tuple[int, int, int]
    threads: tuple[int, int, int]
    tg_mem_bytes: int
    max_live_regs: int
    tile_accesses: tuple[TileAccess, ...]
    smem_allocations: tuple[SmemUnionAllocation, ...]
    local_barriers: tuple[int, ...]
    device_barriers: tuple[TileAtomicBarrier, ...]
    entry_fence: BarrierKind
    exit_fence: BarrierKind
    exit_owner: int  # Grid-local workgroup index.
    footprint: KernelFootprint | None
    occupancy: IslandOccupancy
    workload: IslandWorkload | None
    rings: tuple[RingProtocol, ...] = ()
    exit_owner_count: int = 1
    reduction_handoff: CoherentReductionHandoff | None = None
    artifact_key: str = ""
    proof_digest: str = ""
    nested_wait: bool = False
    exit_epoch: int | None = None


@dataclass(frozen=True, slots=True)
class IslandPartitionPlan:
    """Selected rows contain (start, stop, variant_id, saving_ns)."""

    source_digest: str
    islands: tuple[MicroIslandSpec, ...]
    tier2_ops: tuple[str, ...]
    selected_intervals: tuple[tuple[int, int, str, int], ...]
    total_saving_ns: int
    total_saving_us: float
    rejected: tuple[tuple[str, str], ...]
    quotient_acyclic: bool


def _valid_profile(p):
    return (isinstance(p, HardwareCoherencyProfile) and _name(p.arch) and _name(p.sku)
            and all(map(_positive, (p.n_cores, p.tier1_tg_cap, p.min_occ)))
            and _uint(p.l2_bytes) and _uint(p.tmem_cols_cap)
            and all(map(_amount, (p.l2_frac, p.pdl_overlap_us, p.raw_barrier_us)))
            and all(x is None or _positive(x) for x in
                    (p.grid_tgs_cap, p.smem_cliff_bytes, p.smem_cliff_grid))
            and all(type(flag) is bool for flag in (
                p.has_coherent_plain_device_io, p.has_device_acq_rel, p.cooperative_launch,
                p.progress_certified, p.cross_xcd_certified, p.has_pdl))
            and type(p.forward_progress_scope) is Scope)


def _valid_workload(w):
    return (isinstance(w, IslandWorkload)
            and all(map(_uint, (w.batch, w.weight_bytes, w.other_live_l2_bytes, w.grid_tgs,
                                w.b_star_max, w.num_boundaries)))
            and all(map(_amount, (w.predicted_b_star, w.baseline_us, w.persistent_us, w.noise_us,
                                  w.m_io_us_per_batch, w.delta_t_grid_us, w.tau_noise_us)))
            and (w.delta_t_sync_us is None or _amount(w.delta_t_sync_us))
            and type(w.crosses_xcd) is bool and type(w.cooperative_dispatch) is bool)


def _valid_occupancy(occ):
    return (isinstance(occ, IslandOccupancy) and type(occ.certified) is bool
            and (not occ.certified or _name(occ.binary_digest))
            and all(map(_uint, (occ.regs_per_thread, occ.static_smem_bytes, occ.dynamic_smem_bytes,
                                occ.tmem_cols, occ.lmem_spill_store_bytes, occ.lmem_spill_load_bytes,
                                occ.active_blk_per_core))))


def can_emit_tier3_persistent(profile: HardwareCoherencyProfile, workload: IslandWorkload,
                              occ: IslandOccupancy, *, engine_node: EngineNode | None = None,
                              allow_measured_override=False) -> tuple[bool, str]:
    """Admit a resident grid. Apple10 bulk atomics incur a 2.665-107.36x IO tax."""
    p, w = profile, workload
    if not (_valid_profile(p) and _valid_workload(w) and _valid_occupancy(occ)
            and (engine_node is None or isinstance(engine_node, EngineNode))
            and type(allow_measured_override) is bool):
        return False, "INVALID_INPUT"
    if p.arch == "apple10":
        return False, "APPLE10_PLAIN_IO_NONCOHERENT"
    if p.arch == "sm103" and p.n_cores <= 18:
        return False, "SM103_SMALL_MIG"
    if p.has_pdl and p.pdl_overlap_us > p.raw_barrier_us and w.predicted_b_star <= 1:
        return False, "PDL_DOMINATES"
    if not p.has_coherent_plain_device_io:
        return False, "UNCERTIFIED_PLAIN_IO"
    if not p.has_device_acq_rel:
        return False, "NO_DEVICE_ACQ_REL"
    if w.crosses_xcd and not p.cross_xcd_certified:
        return False, "UNCERTIFIED_CROSS_XCD"
    if not (0 < p.l2_frac <= 1 and p.l2_bytes > 0):
        return False, "UNKNOWN_L2_BUDGET"
    if w.weight_bytes > floor(p.l2_bytes * p.l2_frac):
        return False, "WEIGHTS_EXCEED_L2"
    if w.weight_bytes + w.other_live_l2_bytes > p.l2_bytes:
        return False, "LIVE_SET_EXCEEDS_L2"
    if not 1 <= w.batch <= w.b_star_max:
        return False, "BATCH_CROSSOVER"
    if p.arch == "sm89" and w.batch >= 4:
        return False, "SM89_BATCH_CROSSOVER"
    if p.arch == "sm89" and w.batch > 1 and not allow_measured_override:
        return False, "SM89_BATCH_NOT_CERTIFIED"
    if not occ.certified:
        return False, "UNCERTIFIED_BINARY"
    if occ.lmem_spill_store_bytes or occ.lmem_spill_load_bytes:
        return False, "SPILL"
    if occ.active_blk_per_core < p.min_occ:
        return False, "OCCUPANCY"
    scope = (engine_node if engine_node is not None else p).forward_progress_scope
    if not (p.cooperative_launch and w.cooperative_dispatch and p.progress_certified
            and scope == Scope.DEVICE):
        return False, "NO_RESIDENT_PROGRESS"
    if not 1 <= w.grid_tgs <= p.n_cores * occ.active_blk_per_core:
        return False, "GRID_EXCEEDS_RESIDENCY"
    if w.delta_t_sync_us is not None and not allow_measured_override:
        gain = w.delta_t_sync_us - w.batch * w.m_io_us_per_batch - w.delta_t_grid_us
        if gain <= w.num_boundaries * w.tau_noise_us:
            return False, "UNIFIED_INEQUALITY_NEGATIVE"
    if w.baseline_us - w.persistent_us <= max(0.5, 0.03 * w.baseline_us, w.noise_us):
        return False, "INSUFFICIENT_SAVING"
    return True, "CERTIFIED"


DEFAULT_TIER1_LENGTHS = tuple(range(2, 13))


def sink_commutative_frontier(ops, *, hard_cuts=()):
    """Stable adjacent swaps only. A decoder may emit rotary before the next projection."""
    order = list(ops)
    cuts = set(hard_cuts)

    def local(op):
        p = dict(op.attrs)
        return ((op.op is OpKind.ElementwiseAct and p.get("op") in ("cast", "bias_add"))
                or (op.op is OpKind.RMSNorm and p.get("per_head") and 0 < p["dim"] <= 256)
                or (op.op is OpKind.PositionalEncode and p.get("mode") == "rope"))

    def independent(a, b):
        if a.state_reads or a.state_writes or b.state_reads or b.state_writes:
            return False
        left = {t.name for t in a.outputs}
        right = {t.name for t in b.outputs}
        return (left.isdisjoint(b.inputs + b.weights) and right.isdisjoint(a.inputs + a.weights)
                and left.isdisjoint(right))

    for i, op in enumerate(order):
        if op.op not in (OpKind.Linear, OpKind.GroupedMoE):
            continue
        while i and i not in cuts and local(order[i - 1]) and independent(order[i - 1], op):
            order[i - 1], order[i] = op, order[i - 1]
            i -= 1
    return tuple(order)


@dataclass(frozen=True, slots=True)
class IntervalCandidate:
    start: int
    stop: int
    tier: MicroIslandTier
    saving_ns: int
    variant_id: str
    smem_bytes: int = 0
    is_convex: bool = True
    island: MicroIslandSpec | None = None

    def __post_init__(self):
        _require(_uint(self.start) and _positive(self.stop) and self.start < self.stop
                 and type(self.tier) is MicroIslandTier and type(self.saving_ns) is int
                 and _name(self.variant_id) and _uint(self.smem_bytes)
                 and type(self.is_convex) is bool)


def _adjacency(edges, n_ops=None):
    adj = {}
    ordered = True
    for u, v in edges:
        _require(_uint(u) and _uint(v) and u != v
                 and (n_ops is None or max(u, v) < n_ops), "INVALID_DAG")
        adj.setdefault(u, []).append(v)
        if u > v:
            ordered = False
    if not ordered:
        # A contraction can hide a cycle entirely within one block.
        try:
            TopologicalSorter(adj).prepare()
        except CycleError as exc:
            raise IslandVerificationError("INVALID_DAG") from exc
    return adj


def _convex(members, adj):
    # Start only at outgoing edges. Re-entry through any external path is a cycle
    # after contraction, even when the external path spans several operations.
    pending = [v for u in members for v in adj.get(u, ()) if v not in members]
    seen = set()
    while pending:
        u = pending.pop()
        if u in seen:
            continue
        seen.add(u)
        for v in adj.get(u, ()):
            if v in members:
                return False
            pending.append(v)
    return True


def is_quotient_convex(start, stop, edges_or_adj) -> bool:
    """Accept edge pairs or an outgoing adjacency mapping indexed by operation."""
    _require(_uint(start) and _positive(stop) and start < stop)
    adj = edges_or_adj if isinstance(edges_or_adj, Mapping) else _adjacency(edges_or_adj)
    return _convex(range(start, stop), adj)


def verify_quotient_acyclic(n_ops, intervals, edges) -> bool:
    """Contract disjoint half-open intervals and check the complete quotient."""
    _require(_uint(n_ops))
    owner = list(range(n_ops))
    used = set()
    for start, stop, *_ in intervals:
        _require(_uint(start) and _positive(stop) and start < stop <= n_ops
                 and used.isdisjoint(range(start, stop)), "INVALID_INTERVAL")
        used.update(range(start, stop))
        owner[start:stop] = [start] * (stop - start)
    graph = TopologicalSorter()
    for block in set(owner):
        graph.add(block)
    for u, successors in _adjacency(edges, n_ops).items():
        for v in successors:
            if owner[u] != owner[v]:
                graph.add(owner[v], owner[u])
    try:
        graph.prepare()
    except CycleError:
        return False
    return True


def _cut_floors(n_ops, hard_cuts):
    cuts = set(hard_cuts)
    _require(all(_uint(c) and c <= n_ops for c in cuts), "INVALID_CUT")
    floors = [0] * (n_ops + 1)
    if cuts:
        last = 0
        for stop in range(1, n_ops + 1):
            if stop - 1 in cuts:
                last = stop - 1
            floors[stop] = last
    return floors


def select_island_intervals(n_ops, candidates_by_end, *, allowed_lengths=DEFAULT_TIER1_LENGTHS,
                            hard_cuts=()):
    """Maximize integer savings in O(N + candidates) on prepared bounded rows.

    Rows are indexed by exclusive stop (slot zero unused). A compact sequence
    of N rows starts at stop 1. A sparse mapping may omit empty rows.
    """
    _require(_uint(n_ops))
    lengths = frozenset(allowed_lengths)
    _require(all(map(_positive, lengths)))
    floors = _cut_floors(n_ops, hard_cuts)
    rows = candidates_by_end
    if isinstance(rows, Mapping):
        rows = [rows.get(j, ()) for j in range(n_ops + 1)]
    shift = len(rows) - n_ops - 1
    _require(shift in (-1, 0))
    gain = [0] * (n_ops + 1)
    back = [None] * (n_ops + 1)
    tier2 = MicroIslandTier.TIER2_COALESCED
    best = 0
    for j in range(1, n_ops + 1):
        pick = None
        lower = floors[j]
        for c in rows[j + shift]:
            i = c.start
            try:
                value = gain[i] + c.saving_ns
            except IndexError:
                # A misplaced interval can start beyond the end of this tape.
                continue
            # gain is nondecreasing. Only positive savings can beat the
            # inherited singleton, so check eligibility only for contenders.
            if value < best or (value == best and pick is None):
                continue
            if (c.stop != j or i < lower or not c.is_convex or j - i not in lengths
                    or c.tier == tier2 or c.saving_ns <= 0):
                continue
            if value > best or (c.tier, -i, c.variant_id) < (pick.tier, -pick.start, pick.variant_id):
                best = value
                pick = c
        gain[j] = best
        back[j] = pick

    chosen = []
    j = n_ops
    while j:
        c = back[j]
        if c is None:
            j -= 1
        else:
            chosen.append((c.start, j, c.tier, c.saving_ns, c.variant_id))
            j = c.start
    return best, tuple(reversed(chosen))


def partition_micro_islands(op_ids, candidates, *, dag_edges=(), hard_cuts=(), source_digest="",
                            allowed_lengths=DEFAULT_TIER1_LENGTHS, reject_non_convex=True,
                            island_specs=None):
    """Select prepriced intervals, retaining any supplied launch contracts."""
    n = len(op_ids)
    _require(all(map(_name, op_ids)) and len(set(op_ids)) == n)
    edges = tuple(dag_edges)
    # Every contiguous slice of a topological order is convex.
    adj = _adjacency(edges, n) if reject_non_convex and any(u >= v for u, v in edges) else None
    floors = _cut_floors(n, hard_cuts)
    lengths = frozenset(allowed_lengths)
    rows = [[] for _ in range(n + 1)]
    rejected = []
    for c in candidates:
        if c.stop > n or c.stop - c.start not in lengths or c.tier == MicroIslandTier.TIER2_COALESCED:
            reason = "INVALID_INTERVAL"
        elif c.saving_ns <= 0:
            reason = "NON_POSITIVE_SAVING"
        elif c.start < floors[c.stop]:
            reason = "HARD_CUT"
        elif not c.is_convex or (adj is not None and not _convex(range(c.start, c.stop), adj)):
            reason = "NON_CONVEX_ISLAND"
        else:
            rows[c.stop].append(c)
            continue
        rejected.append((c.variant_id, reason))

    gain, selected = select_island_intervals(n, rows, allowed_lengths=lengths)
    _require(verify_quotient_acyclic(n, selected, edges), "CYCLIC_QUOTIENT")
    covered = {i for start, stop, *_ in selected for i in range(start, stop)}
    tier2 = tuple(op for i, op in enumerate(op_ids) if i not in covered)
    summary = tuple((a, b, variant, saving) for a, b, _, saving, variant in selected)
    islands = []
    for a, b, tier, saving, variant in selected:
        chosen = next(c for c in rows[b] if (c.start, c.tier, c.saving_ns, c.variant_id)
                      == (a, tier, saving, variant))
        spec = chosen.island or (island_specs or {}).get(variant)
        if spec is not None:
            _require(isinstance(spec, MicroIslandSpec) and spec.op_ids == tuple(op_ids[a:b])
                     and spec.tier == tier and (not source_digest or spec.source_digest == source_digest),
                     "ISLAND_MISMATCH")
            islands.append(spec)
    return IslandPartitionPlan(source_digest, tuple(islands), tier2, summary, gain, gain / 1000,
                               tuple(rejected), True)


plan_micro_islands = partition_micro_islands


def compute_smem_union_bytes(stage_sizes: Sequence[int], stage_barriers: Sequence[int] = ()) -> int:
    """Sizes describe disjoint stages. An explicit barrier trace must prove reuse."""
    _require(isinstance(stage_sizes, Sequence) and isinstance(stage_barriers, Sequence)
             and all(map(_uint, stage_sizes)) and all(map(_uint, stage_barriers)))
    if stage_barriers:
        previous = None
        barriers = set(stage_barriers)
        for stage, size in enumerate(stage_sizes):
            if size:
                if previous is not None:
                    _require(not barriers.isdisjoint(range(previous, stage)), "MISSING_WAR_BARRIER")
                previous = stage
    return max(stage_sizes, default=0)


def build_smem_union_allocations(stage_slots):
    """Pack each stage from offset zero. Rows hold (slot_id, nbytes) pairs.

    Slots in a row are simultaneously live for that stage. A row may also
    be a slot-to-size mapping or a single pair. Record the latest prior user
    of any bytes in each allocation so one barrier covers all older uses.
    """
    allocations = []
    peak = 0
    for stage, row in enumerate(stage_slots):
        if isinstance(row, Mapping):
            row = row.items()
        else:
            _require(isinstance(row, Sequence))
            if len(row) == 2 and _uint(row[0]):
                row = (row,)
        offset = 0
        earlier = len(allocations)
        for pair in row:
            _require(isinstance(pair, Sequence) and len(pair) == 2)
            slot, size = pair
            _require(_uint(slot) and _positive(size))
            prior = None
            if offset < peak:
                for i in range(earlier - 1, -1, -1):
                    a = allocations[i]
                    if a.offset < offset + size and offset < a.offset + a.nbytes:
                        prior = a
                        break
            allocations.append(SmemUnionAllocation(
                slot, offset, size, stage, stage + 1, prior is not None,
                prior.slot_id if prior else None, prior.end_stage - 1 if prior else None))
            offset += size
        peak = max(peak, offset)
    return tuple(allocations), peak


def _verify_smem(allocations, barriers, smem):
    _require(all(map(_uint, barriers)))
    for a in allocations:
        _require(isinstance(a, SmemUnionAllocation)
                 and all(map(_uint, (a.slot_id, a.offset, a.start_stage, a.end_stage)))
                 and _positive(a.nbytes) and a.start_stage < a.end_stage
                 and type(a.requires_war_barrier) is bool
                 and (a.reused_with_slot is None or _uint(a.reused_with_slot)))
        _require(a.offset + a.nbytes <= smem, "SMEM_OVERFLOW")
        if a.requires_war_barrier or a.war_barrier_after_stage is not None:
            b = a.war_barrier_after_stage
            _require(_uint(b) and b < a.start_stage and b in barriers, "MISSING_WAR_BARRIER")

    # Derive the reuse edges independently of the producer's annotations.
    ordered = sorted(allocations, key=lambda a: a.start_stage)
    for i, later in enumerate(ordered):
        for earlier in ordered[:i]:
            if (earlier.offset < later.offset + later.nbytes
                    and later.offset < earlier.offset + earlier.nbytes):
                _require(earlier.end_stage <= later.start_stage, "LIVE_SMEM_ALIAS")
                _require(any(earlier.end_stage - 1 <= b < later.start_stage for b in barriers),
                         "MISSING_WAR_BARRIER")


def _verify_tiles(spec, grid_tgs):
    spans = {}
    for a in spec.tile_accesses:
        _require(isinstance(a, TileAccess) and a.op_id in spec.op_ids
                 and all(map(_uint, (a.slot_id, a.offset, a.stride)))
                 and _positive(a.width) and _positive(a.tile_count) and type(a.is_write) is bool)
        owners = a.owner_wg_map
        if owners is None:
            _require(a.tile_count <= grid_tgs, "INVALID_TILE_OWNER")
            owners = range(a.tile_count)
        else:
            _require(isinstance(owners, tuple) and len(owners) == a.tile_count
                     and all(_uint(o) and o < grid_tgs for o in owners), "INVALID_TILE_OWNER")
        if spec.tier != MicroIslandTier.TIER1_INTRA_WG:
            continue
        slot = spans.setdefault(a.slot_id, [])
        for t, owner in enumerate(owners):
            start = a.offset + t * a.stride
            slot.append((start, start + a.width, owner, a.is_write))

    # Sweep by physical address so shifted or differently strided tiles are compared.
    for slot in spans.values():
        live = []
        for start, stop, owner, write in sorted(slot):
            live = [span for span in live if span[0] > start]
            for _, other, prior_write in live:
                _require(owner == other or not (write or prior_write), "CROSS_WG_HAZARD")
            live.append((stop, owner, write))


def _verify_cost(spec, cost_profile: FusionCostProfile | None, min_occ):
    fp = spec.footprint
    for record, cls in ((fp, KernelFootprint), (cost_profile, FusionCostProfile)):
        if record is not None:
            _require(isinstance(record, cls))
            for field in fields(record):
                if field.type is int:
                    _require(_uint(getattr(record, field.name)))
                elif field.type is float:
                    _require(_amount(getattr(record, field.name)))
    if fp is not None:
        _require(fp.grid_tgs and fp.threads_per_tg, "OCCUPANCY")
    if cost_profile is not None:
        _require(spec.max_live_regs <= cost_profile.max_regs_per_thread, "REG_OVERFLOW")
        if fp is not None:
            _require(cost_profile.wave_size and cost_profile.n_cores)
            res = compute_occupancy(fp, cost_profile)
            _require(res.feasible and min(res.active_tgs_per_core,
                                         spec.occupancy.active_blk_per_core) >= min_occ,
                     "OCCUPANCY")


def _verify_persistent(spec, profile, grid_tgs, fabric):
    w, occ = spec.workload, spec.occupancy
    _require(w is not None, "MISSING_WORKLOAD")
    ok, code = can_emit_tier3_persistent(profile, w, occ)
    _require(ok, code)
    _require(grid_tgs <= profile.n_cores * occ.active_blk_per_core, "GRID_EXCEEDS_RESIDENCY")
    _require(grid_tgs == w.grid_tgs, "GRID_MISMATCH")

    # A single spin pool needs device-wide progress on its verified engine.
    # Importing the timeline adapter here would depend on the downstream planner.
    engine = profile if fabric is None else fabric.engine(spec.engine_id)
    _require(engine.forward_progress_scope == Scope.DEVICE, "FORWARD_PROGRESS_FAILED")

    for ring in spec.rings:
        _require(isinstance(ring, RingProtocol), "RING_CREDIT_VIOLATION")
        try:
            verify_ring_credits(ring)
        except ValueError as exc:
            raise IslandVerificationError("RING_CREDIT_VIOLATION", str(exc)) from exc
    _require(_uint(spec.exit_owner_count) and spec.exit_owner_count == 1
             and _uint(spec.exit_owner) and spec.exit_owner < grid_tgs, "INVALID_EXIT_OWNER")


def _verify_device_barriers(spec, grid_tgs):
    stage = generation = -1
    for b in spec.device_barriers:
        _require(isinstance(b, TileAtomicBarrier) and type(b.scope) is SyncScope
                 and _positive(b.participants) and b.participants <= grid_tgs
                 and _uint(b.counter_offset) and _uint(b.generation_offset)
                 and type(b.holds_prior_credit) is bool and type(b.waits_on_other_team) is bool)
        wait = b.waits_for_generation
        _require(_uint(b.after_stage) and b.after_stage >= stage
                 and _uint(b.generation) and b.generation > generation
                 and (wait is None or (_uint(wait) and wait < b.generation)),
                 "CYCLIC_BARRIER_GENERATION")
        stage, generation = b.after_stage, b.generation

    _require(not spec.nested_wait and not any(b.holds_prior_credit and b.waits_on_other_team
                                              for b in spec.device_barriers), "NESTED_WAIT")


def verify_island_contract(spec: MicroIslandSpec, profile: HardwareCoherencyProfile, *,
                           cost_profile: FusionCostProfile | None = None, dag_edges=(),
                           all_op_ids=None, fabric: ResourceFabricGraph | None = None) -> None:
    """Check launch resources, locality, contraction and persistent progress proofs."""
    _require(isinstance(spec, MicroIslandSpec) and _valid_profile(profile)
             and _valid_occupancy(spec.occupancy)
             and (spec.workload is None or _valid_workload(spec.workload))
             and _name(spec.engine_id) and type(spec.tier) is MicroIslandTier
             and type(spec.sync_scope) is SyncScope and type(spec.nested_wait) is bool
             and _uint(spec.first_epoch) and _positive(spec.stop_epoch)
             and spec.first_epoch < spec.stop_epoch and _uint(spec.tg_mem_bytes)
             and _uint(spec.max_live_regs)
             and all(isinstance(row, tuple) for row in (
                 spec.op_ids, spec.grid, spec.threads, spec.local_barriers, spec.device_barriers,
                 spec.smem_allocations, spec.tile_accesses, spec.rings))
             and spec.op_ids and all(map(_name, spec.op_ids))
             and len(set(spec.op_ids)) == len(spec.op_ids)
             and len(spec.grid) == len(spec.threads) == 3
             and all(map(_positive, spec.grid + spec.threads)))
    _require(spec.exit_epoch is None or (_uint(spec.exit_epoch) and spec.exit_epoch == spec.stop_epoch),
             "INVALID_EXIT_EPOCH")
    if fabric is not None:
        _require(isinstance(fabric, ResourceFabricGraph))
        try:
            engine = fabric.engine(spec.engine_id)
        except KeyError as exc:
            raise IslandVerificationError("FORWARD_PROGRESS_FAILED", "unknown engine") from exc
        _require(engine.kind == "gpu", "INCOMPATIBLE_ENGINE")
    grid_tgs = prod(spec.grid)
    occ = spec.occupancy
    smem = occ.static_smem_bytes + occ.dynamic_smem_bytes
    _require(smem == spec.tg_mem_bytes, "SMEM_MISMATCH")
    _require(not (occ.lmem_spill_store_bytes or occ.lmem_spill_load_bytes), "SPILL")
    _require(occ.regs_per_thread <= spec.max_live_regs, "REG_OVERFLOW")
    if profile.arch == "apple10":
        # At 28 KiB the 240 -> 320 group transition measured 0.437 -> 10.866 ms.
        _require(smem <= 16_384 or grid_tgs <= 240, "APPLE10_PREEMPTION_CLIFF")
        _require(smem <= 16_384, "APPLE10_TG_CAP")
        _require(grid_tgs <= 480, "APPLE10_GRID_CAP")
        _require(not spec.device_barriers, "APPLE10_DEVICE_BARRIER")
    _require(smem <= profile.tier1_tg_cap, "TG_MEM_CAP")
    if profile.grid_tgs_cap is not None:
        _require(grid_tgs <= profile.grid_tgs_cap, "GRID_CAP")
    if profile.tmem_cols_cap:
        _require(occ.tmem_cols <= profile.tmem_cols_cap, "TMEM_CAP")
    _require(occ.certified, "UNCERTIFIED_BINARY")
    _require(occ.active_blk_per_core >= profile.min_occ, "OCCUPANCY")
    _verify_cost(spec, cost_profile, profile.min_occ)
    _verify_smem(spec.smem_allocations, spec.local_barriers, smem)
    if spec.tier == MicroIslandTier.TIER1_INTRA_WG:
        _require(not spec.device_barriers, "TIER1_DEVICE_BARRIER")
    _verify_tiles(spec, grid_tgs)
    if spec.reduction_handoff is not None:
        validate_coherent_reduction_handoff(spec.reduction_handoff)
    if dag_edges:
        if all_op_ids is None:
            raise IslandVerificationError("INVALID_DAG", "all_op_ids required when dag_edges provided")
        index = {op: i for i, op in enumerate(all_op_ids)}
        _require(len(index) == len(all_op_ids) and index.keys() >= set(spec.op_ids),
                 "INVALID_DAG")
        members = {index[op] for op in spec.op_ids}
        _require(_convex(members, _adjacency(dag_edges, len(index))), "NON_CONVEX_ISLAND")
    if spec.tier == MicroIslandTier.TIER3_PERSISTENT:
        _verify_persistent(spec, profile, grid_tgs, fabric)
    if spec.tier != MicroIslandTier.TIER1_INTRA_WG:
        _verify_device_barriers(spec, grid_tgs)
