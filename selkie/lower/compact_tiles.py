"""Static scratch, offline admission and a CPU oracle for compact expert dispatch.

Rows are bucketed tokens. Route s = row * K + rank has one compact destination.
The classifier publishes two bounded lists. Fixed grids guard against the list
counts before loading entries, including on devices without conditional launch.
"""
from dataclasses import astuple, dataclass, replace
from functools import lru_cache
from hashlib import sha256
import json
from typing import NamedTuple

import numpy as np

from ..contracts import VerificationError, require
from ..hw_catalog import load_legacy_calibrated_tables
from ..hw_knowledge import HardwareKnowledge, hw_from_nvidia_table
from ..ir import AccessMode
from ..target import HARDWARE_PROFILES, NVIDIA_SKU_ALIASES, TargetProfile
from .execution_ir import (
    BarrierKind, BoundedConditional, BufferBinding, BufferSlot, ByteSpan, EpochStep,
    GridPolicy, KernelArtifactRef, LaunchNode, PartitionProof, StorageClass,
    verify_partition_proof,
)
from .execution_plan import (
    ExecutionPlan, WipeContract, build_execution_plan, order_concurrent_ops, verify_execution_plan,
    verify_full_slot_wipe_coverage,
)
from .fusion_cost import (
    FusionCostProfile, KernelFootprint, check_residency_cliff, load_fusion_cost_profile,
)
from .hw_solver import select_moe_dispatch


__all__ = [
    "CompactedTilePlan", "CompactedTileTable", "RoutePartition", "ReferenceState",
    "build_tile_tape", "compact_and_partition_routes", "execute_compacted_moe_ref",
    "max_large_tiles", "max_small_runs", "plan_tiles", "select_compacted_tile_plan",
    "source_key", "tile_us", "uniform_dead_expert_fraction", "verify",
]

_U32 = (1 << 32) - 1
_LINE = 128


def _uint(n, name, minimum=1):
    require(type(n) is int and minimum <= n <= _U32, f"invalid {name}")


def _geometry(bm, cut):
    require(type(bm) is int and bm in (16, 32), "unsupported tile height")
    require(type(cut) is int and cut in (4, 6, 8), "unsupported run cutoff")


def max_small_runs(num_experts: int, route_capacity: int) -> int:
    """Each nonempty run consumes at least one route and a distinct expert."""
    _uint(num_experts, "expert count")
    _uint(route_capacity, "route capacity", 0)
    return min(num_experts, route_capacity)


def max_large_tiles(route_capacity: int, num_experts: int, bm=16, cut=8) -> int:
    """Bound the sum of ceilings by charging at most bm-1 slack per large run.

    There are at most min(E, R // (cut+1)) such runs. Taking the floor after
    summing is safe because the tile count is integral. The bound is attained
    e.g. by 120 runs of 17 and eight of 257 at bm=16, cut=8.
    """
    _geometry(bm, cut)
    max_small_runs(num_experts, route_capacity)
    large = min(num_experts, route_capacity // (cut + 1))
    return (route_capacity + (bm - 1) * large) // bm


@dataclass(frozen=True, slots=True)
class CompactedTilePlan:
    rows: int
    E: int
    K: int
    bm: int
    cut: int
    runs: int

    def __post_init__(self):
        _uint(self.rows, "row capacity")
        _uint(self.K, "top-k")
        _uint(self.runs, "run capacity")
        _geometry(self.bm, self.cut)
        require(self.runs == max_small_runs(self.E, self.route_capacity) and self.K <= self.E,
                "inconsistent expert or run capacity")

    @property
    def route_capacity(self):
        return self.rows * self.K

    @property
    def small_runs_max(self):
        return self.runs

    @property
    def small_cap(self):
        return self.runs

    @property
    def n_large_max(self):
        return max_large_tiles(self.route_capacity, self.E, self.bm, self.cut)


def plan_tiles(rows, E, K, bm=16, cut=8, *, profile=None) -> CompactedTilePlan:
    """Admit a fixed bucket. A wider tile requires a target residency proof."""
    _uint(rows, "row capacity")
    _uint(K, "top-k")
    plan = CompactedTilePlan(rows, E, K, bm, cut, max_small_runs(E, rows * K))
    if bm == 32 or profile is not None:
        require(_resident(plan, _cost_profile(profile)), "tile crosses a residency cliff")
    return plan


def source_key(plan: CompactedTilePlan, source: str | bytes = b"") -> str:
    """Bind enabled code to its ABI and source. A bypass emits no key or tape."""
    require(type(plan) is CompactedTilePlan and type(source) in (str, bytes), "invalid source key")
    data = source.encode() if isinstance(source, str) else source
    return "compact-v1:" + ":".join(map(str, astuple(plan))) + ":" + sha256(data).hexdigest()


def _align(n):
    return (n + _LINE - 1) // _LINE * _LINE


class _Region(NamedTuple):
    offset: int
    nbytes: int


@dataclass(frozen=True, slots=True)
class CompactedTileTable:
    """Byte ranges include tail padding. All metadata entries are uint32.

    The six header words are run, small, tile and live route counts followed
    by small and large nonempty flags. Each projected FP32 row owns whole
    lines. The forward permutation lets either writer find its input row.
    """
    plan: CompactedTilePlan
    hidden_dim: int
    slot: BufferSlot
    header: _Region
    counts: _Region
    offsets: _Region
    inverse_perm: _Region
    sorted_routes: _Region
    run_experts: _Region
    small_runs: _Region
    large_tiles: _Region
    projected: _Region

    @classmethod
    def from_plan(cls, plan, hidden_dim=32, slot_id=2):
        require(type(plan) is CompactedTilePlan, "expected compact plan")
        _uint(hidden_dim, "hidden dimension")
        _uint(slot_id, "slot", 0)
        r = plan.route_capacity
        words = (6, plan.E, plan.E + 1, r, r, plan.runs, plan.runs, 3 * plan.n_large_max)
        sizes = [_align(n * 4) for n in words]
        sizes.append(r * _align(hidden_dim * 4))
        regions = []
        end = 0
        for size in sizes:
            regions.append(_Region(end, size))
            end += size
        require(end < 1 << 64, "scratch byte capacity overflow")
        slot = BufferSlot(slot_id, "compact_tiles", StorageClass.SCRATCH_TEMP, end,
                          align=_LINE, wipe_on_exit=True)
        return cls(plan, hidden_dim, slot, *regions)

    @property
    def nbytes(self):
        return self.slot.nbytes

    @property
    def row_bytes(self):
        return _align(4 * self.hidden_dim)

    def wipe_contract(self):
        """Full allocation, including unused lists, projected tails and padding."""
        return WipeContract(((self.slot.slot_id, 0, self.nbytes),), True, True)

    def partition_proof(self):
        """One ownership decision per whole run, including its final partial tile."""
        return PartitionProof(
            "projected", self.slot.slot_id, self.projected.offset, self.projected.nbytes,
            self.row_bytes, (0, 1), (), source_op_id="classify", cutoff=self.plan.cut,
            run_length_owners=tuple(int(n > self.plan.cut)
                                    for n in range(1, self.plan.route_capacity + 1)))


def _check_table(plan, table):
    require(type(table) is CompactedTileTable and type(table.slot) is BufferSlot,
            "invalid compact table")
    expected = CompactedTileTable.from_plan(plan, table.hidden_dim, table.slot.slot_id)
    require(table.slot.wipe_on_exit is True
            and type(table.slot.align) is type(table.nbytes) is int
            and all(type(region) is _Region and all(type(n) is int for n in region)
                    for region in (table.header, table.counts, table.offsets, table.inverse_perm,
                                   table.sorted_routes, table.run_experts, table.small_runs,
                                   table.large_tiles, table.projected))
            and table == expected,
            "incorrect compact scratch layout or storage")


def _staging_bytes(bm):
    # Two FP16 stages of A[bm,32] and B[32,32] with a fixed 128-thread group.
    return 2 * 2 * 32 * (bm + 32)


def _tile_effects(table, device_conditionals):
    """Standalone square FP32 projection ABI for checking fixed launch effects."""
    p, slot = table.plan, table.slot.slot_id
    rows = _align(4 * p.rows * table.hidden_dim)
    routes = _align(4 * p.route_capacity)
    slots = (
        BufferSlot(0, "rcb", StorageClass.CTRL_IO, 256),
        BufferSlot(1, "token_out", StorageClass.CTRL_IO, rows,
                   dtype="float32", shape=(p.rows, table.hidden_dim)),
        table.slot,
        BufferSlot(3, "route_experts", StorageClass.CTRL_IO, routes),
        BufferSlot(4, "route_weights", StorageClass.CTRL_IO, routes),
        BufferSlot(5, "tokens", StorageClass.CTRL_IO, rows),
        BufferSlot(6, "weights", StorageClass.WEIGHT_RO, 4 * p.E * table.hidden_dim ** 2,
                   wipe_on_exit=False),
    )
    read, write = AccessMode.READ, AccessMode.WRITE
    stop = table.projected.offset
    kernels = []

    def launch(name, grid, bindings, *, owner=None, cutoff=None):
        key = source_key(p, f"{name}:{table.hidden_dim}:{device_conditionals}")
        kernels.append(KernelArtifactRef(name, name, key, classify_cutoff=cutoff, run_owner=owner))
        shared = _staging_bytes(p.bm) if owner == 1 else 0
        return LaunchNode(name, name, (1, grid, 1), (128, 1, 1), shared, bindings,
                          grid_policy=GridPolicy.FIXED)

    # Serial IF bodies require initialized zero-trip outputs. Their private
    # counters are reserved for the latch, separate from the two header flags.
    init_end = table.nbytes if device_conditionals else stop
    classify = launch("classify", 1, (BufferBinding(0, 3, 0, read),
                                      BufferBinding(1, slot, 0, write, init_end)), cutoff=p.cut)
    writers = []
    for owner, (name, cap) in enumerate((("small", p.runs), ("large", p.n_large_max))):
        # Empty lists still have a guarded physical launch, never a zero grid.
        tag = None if device_conditionals else ("projected", owner)
        spans = (ByteSpan(0, stop, read), ByteSpan(stop, table.nbytes, write, tag))
        writers.append(launch(name, max(1, cap), (BufferBinding(0, slot, 0, write, spans=spans),
                                                 BufferBinding(1, 5, 0, read),
                                                 BufferBinding(2, 6, 0, read)), owner=owner))
    gather = launch("gather", p.rows, (BufferBinding(0, slot, 0, read),
                                       BufferBinding(1, 4, 0, read), BufferBinding(2, 1, 0, write)))
    epochs = [EpochStep(0, False, BarrierKind.NONE, (), (classify,))]
    if device_conditionals:
        for op in writers:
            guard = BoundedConditional("IF", 0, 1, len(slots), predicate="device_counter")
            slots += (BufferSlot(len(slots), op.op_id + "_counter", StorageClass.SCRATCH_TEMP,
                                 _LINE, dtype="uint32"),)
            epochs.append(EpochStep(len(epochs), False, BarrierKind.DEVICE_RAW, (),
                                    (replace(op, conditional=guard),)))
    else:
        epochs.append(EpochStep(1, True, BarrierKind.DEVICE_RAW, (), order_concurrent_ops(writers),
                                (table.partition_proof(),)))
    epochs.append(EpochStep(len(epochs), False, BarrierKind.DEVICE_RAW, (), (gather,)))
    return slots, tuple(epochs), tuple(kernels)


def build_tile_tape(
    plan, hidden_dim=32, *, profile=None, device_conditionals=False,
) -> tuple[ExecutionPlan, WipeContract]:
    """Build a static proof tape. Device IFs require separate backend latch support."""
    require(type(device_conditionals) is bool, "invalid conditional mode")
    table = CompactedTileTable.from_plan(plan, hidden_dim)
    verify(plan, table, profile=profile)
    slots, epochs, kernels = _tile_effects(table, device_conditionals)
    wipe = WipeContract(tuple((s.slot_id, 0, s.nbytes) for s in slots if s.wipe_on_exit), True, True)
    tape = build_execution_plan(1, slots, epochs, kernels, rcb_slot=0, out_slot=1,
                                profile=profile, cache_line_bytes=_LINE,
                                strict_wipes=True, wipe_contract=wipe)
    return tape, wipe


def verify(plan, tape=None, *, profile=None, wipe_contract=None) -> None:
    """Recompute capacities and certify a table or the complete standalone proof tape.

    A supplied ExecutionPlan requires independent wipe evidence. Native IFs
    can guard serial launches only. Concurrent projections use device guards.
    """
    require(type(plan) is CompactedTilePlan and plan == plan_tiles(
        plan.rows, plan.E, plan.K, plan.bm, plan.cut, profile=profile), "invalid compact plan")
    if type(tape) is ExecutionPlan:
        verify_execution_plan(tape, profile=profile, strict_wipes=True,
                              wipe_contract=wipe_contract, cache_line_bytes=_LINE)
        serial = len(tape.epochs) == 4
        # Output capacity can be padded, so bind the logical width explicitly.
        require(len(tape.slots) >= 2 and len(tape.slots[1].shape) == 2,
                "missing projection dimensions")
        table = CompactedTileTable.from_plan(plan, tape.slots[1].shape[1])
        slots, epochs, kernels = _tile_effects(table, serial)
        require(tape.physical is None and tape.slots == slots and tape.kernels == kernels
                and tape.rcb_slot == 0 and tape.out_slot == 1 and tape.epochs == epochs,
                "incorrect compact effects, grid, ownership or bindings")
        if serial:
            verify_partition_proof(table.partition_proof(), table.slot, prior_op_ids={"classify"})
        return
    table = CompactedTileTable.from_plan(plan) if tape is None else tape
    _check_table(plan, table)
    contract = table.wipe_contract() if wipe_contract is None else wipe_contract
    require(type(contract) is WipeContract and type(contract.wipe_spans) is tuple,
            "expected wipe contract")
    verify_full_slot_wipe_coverage({table.slot.slot_id: table.nbytes}, contract.wipe_spans,
                                   mil_tmp_wiped=contract.mil_tmp_wiped,
                                   mil_unload_wiped=contract.mil_unload_wiped)
    verify_partition_proof(table.partition_proof(), table.slot, prior_op_ids={"classify"})


def _cost_profile(profile):
    require(isinstance(profile, (TargetProfile, HardwareKnowledge, FusionCostProfile)),
            "expected hardware or fusion cost profile")
    cost = load_fusion_cost_profile(profile)
    require(type(cost.sku) is str, "invalid hardware identifier")
    for value in (cost.n_cores, cost.wave_size, cost.max_threads_per_core,
                  cost.max_threads_per_group, cost.regs_per_core, cost.max_regs_per_thread):
        _uint(value, "hardware limit")
    _uint(cost.tg_mem_bytes, "shared memory", 0)
    return cost


def _resident(plan, cost):
    def footprint(bm):
        return KernelFootprint(max(1, plan.n_large_max), 128, _staging_bytes(bm),
                               64, 0, 0, 0, 0., True)

    cliff = check_residency_cliff(footprint(16), footprint(plan.bm), cost)
    return not cliff.crossed_cliff and cliff.fused_occ.active_tgs_per_core >= cliff.base_occ.active_tgs_per_core


def uniform_dead_expert_fraction(E, K, rows) -> float:
    """Minimum expected dead fraction for independent, identically routed rows.

    The inclusion probabilities sum to K. Convexity of (1-p)**rows gives
    the lower bound at equal inclusion probability K/E.
    """
    _uint(E, "expert count")
    _uint(K, "top-k")
    _uint(rows, "rows", 0)
    return 0. if K >= E else (1. - K / E) ** rows


@lru_cache(maxsize=16)
def _hardware_for_sku(sku):
    """Recover dispatch metadata omitted by a flattened fusion cost profile."""
    sku = NVIDIA_SKU_ALIASES.get(sku, sku)
    for table in load_legacy_calibrated_tables().values():
        if "mma_shapes" in table and sku in table.get("profiles", {}):
            return hw_from_nvidia_table(table, table["profiles"][sku])
    return HARDWARE_PROFILES.get(sku)


def _number(value, name, *, positive=False):
    require(type(value) in (float, int) and 0 <= value < float("inf")
            and (not positive or value > 0), f"invalid {name}")


class _Rates(NamedTuple):
    weight: float
    cached_weight: float
    vector_row: float
    matrix_row: float


def _rates(plan, profile, cost, weight_codec, params_per_expert):
    # Packed payload including per-group scales, in bits per parameter.
    formats = {"q4_g64": (4.25, "bf16"), "nvfp4": (4.5, "fp4"), "bf16": (16, "bf16"),
               "fp16": (16, "fp16"), "fp8": (8, "fp8"), "s8": (8, "s8")}
    require(type(weight_codec) is str and weight_codec in formats, "unsupported weight codec")
    _uint(params_per_expert, "parameters per expert")
    bits, atom = formats[weight_codec]
    hw = _hardware_for_sku(cost.sku) if isinstance(profile, FusionCostProfile) else profile
    require(isinstance(hw, (TargetProfile, HardwareKnowledge)), "missing dispatch hardware")
    dispatch = select_moe_dispatch(hw, weight_codec=weight_codec, m_per_expert=plan.bm)
    if dispatch.precision_mode in ("w4a16", "w4a8"):
        atom = "bf16" if dispatch.precision_mode == "w4a16" else "s8"
    atoms = (hw.knowledge if isinstance(hw, TargetProfile) else hw).atoms
    rates = {a.tag: a.sustained_tops for a in atoms}
    native = rates.get(atom, rates.get("bf16", cost.matrix_tops))
    for value in (native, cost.matrix_tops, cost.vector_tflops, cost.dram_read_gbs, cost.l2_gbs):
        _number(value, "throughput", positive=True)
    matrix = min(cost.matrix_tops, native)
    size = params_per_expert * bits / 8
    work = 2 * params_per_expert / 1e6
    return _Rates(size / (1000 * cost.dram_read_gbs), size / (1000 * cost.l2_gbs),
                  work / cost.vector_tflops, work / matrix)


class _Work(NamedTuple):
    small: float
    small_rows: float
    large: float
    tiles: float


def _array(value):
    try:
        return np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise VerificationError("invalid array") from exc


def _work(plan, counts):
    if counts is not None:
        c = _array(counts)
        require(c.shape == (plan.E,) and c.dtype.kind in "iu"
                and np.all((c >= 0) & (c <= plan.route_capacity))
                and sum(map(int, c)) <= plan.route_capacity, "invalid expert counts")
        small = c[(c > 0) & (c <= plan.cut)]
        large = c[c > plan.cut].astype(np.int64)
        return _Work(len(small), int(small.sum()), len(large),
                     int(((large + plan.bm - 1) // plan.bm).sum()))

    # Expected work under independent uniform top-k. Each expert count C is
    # binomial. Compute the thin probabilities directly and the tile padding
    # via the distribution of C modulo bm, using cyclic convolution.
    prob = plan.K / plan.E
    dead = uniform_dead_expert_fraction(plan.E, plan.K, plan.rows)
    small = small_rows = 0.
    mass = dead
    if prob == 1.:
        if plan.rows <= plan.cut:
            small, small_rows = 1., plan.rows
    else:
        for n in range(1, min(plan.rows, plan.cut) + 1):
            mass *= (plan.rows - n + 1) * prob / (n * (1. - prob))
            small += mass
            small_rows += n * mass
    dist = np.zeros(plan.bm)
    dist[0] = 1.
    step = np.zeros_like(dist)
    step[:2] = 1. - prob, prob

    def cyclic(a, b):
        product = np.convolve(a, b)
        product[:plan.bm - 1] += product[plan.bm:]
        return product[:plan.bm]

    rows = plan.rows
    while rows:
        if rows & 1:
            dist = cyclic(dist, step)
        step = cyclic(step, step)
        rows >>= 1
    padding = dist[1:] @ np.arange(plan.bm - 1, 0, -1)
    tiles = (plan.rows * prob + padding) / plan.bm
    return _Work(plan.E * small, plan.E * small_rows, plan.E * max(0., 1. - dead - small),
                 plan.E * max(0., tiles - small))


def _body(work, rates, bm):
    vector = max(work.small * rates.weight, work.small_rows * rates.vector_row)
    # The first tile streams an expert from DRAM. Subsequent tiles reuse it in L2.
    matrix = max(work.large * rates.weight + max(0., work.tiles - work.large) * rates.cached_weight,
                 work.tiles * bm * rates.matrix_row)
    return vector + matrix


def tile_us(plan, counts, profile, compact_us, *, weight_codec="q4_g64",
            params_per_expert=3 * 2048 * 768) -> float:
    """Sum vector and matrix rooflines plus all-in compaction, issues and fences.

    The default expert has three 2048 by 768 projections. Pass counts=None
    for the uniform expected workload. All rates use decimal GB/s and TOP/s.
    """
    require(type(plan) is CompactedTilePlan, "expected compact plan")
    _number(compact_us, "compaction overhead")
    cost = _cost_profile(profile)
    require(_resident(plan, cost), "tile crosses a residency cliff")
    rates = _rates(plan, profile, cost, weight_codec, params_per_expert)
    return compact_us + _body(_work(plan, counts), rates, plan.bm)


def select_compacted_tile_plan(B, M, E, K, *, profile, weight_codec="q4_g64",
                               params_per_expert=3 * 2048 * 768, compact_us=2.,
                               baseline_us=None, counts=None, bm=16, cut=8) -> CompactedTilePlan | None:
    """Bypass on ties with stock or a supplied faster legal baseline.

    An explicit histogram replaces the uniform estimate, allowing admission
    under high skew. Requesting bm=32 also trials 16 and keeps the smaller
    height on ties. None leaves the caller's tape and digest untouched.
    """
    _uint(B, "batch")
    _uint(M, "sequence length")
    _geometry(bm, cut)
    _number(compact_us, "compaction overhead")
    cost = _cost_profile(profile)
    base = plan_tiles(B * M, E, K, 16, cut)
    if not _resident(base, cost):
        return None
    rates = _rates(base, profile, cost, weight_codec, params_per_expert)
    work = _work(base, counts)
    repeats = max(0., work.tiles - work.large)
    weights = E * rates.weight
    stock = max(weights + repeats * rates.cached_weight, (E + repeats) * 16 * rates.matrix_row)
    if baseline_us is not None:
        _number(baseline_us, "baseline time")
        stock = min(stock, baseline_us)
    dead = uniform_dead_expert_fraction(E, K, base.rows)
    if counts is not None:
        dead = 1. - (work.small + work.large) / E
    # Even perfect elimination of exposed padding cannot pay the overhead.
    if dead * weights + (stock - weights) <= compact_us:
        return None
    price = compact_us + _body(work, rates, base.bm)
    if bm == 32:
        wide = replace(base, bm=32)
        if _resident(wide, cost):
            wide_rates = _rates(wide, profile, cost, weight_codec, params_per_expert)
            wide_price = compact_us + _body(_work(wide, counts), wide_rates, wide.bm)
            if wide_price < min(price, stock):
                return wide
    return base if price < stock else None


class RoutePartition(NamedTuple):
    """Active lists and capacity-sized route maps. Tail entries are unused."""
    counts: np.ndarray
    offsets: np.ndarray
    inverse_perm: np.ndarray
    sorted_routes: np.ndarray
    run_experts: np.ndarray
    run_starts: np.ndarray
    run_lengths: np.ndarray
    small_runs: np.ndarray
    large_tiles: np.ndarray

    @property
    def header(self):
        small, large = len(self.small_runs), len(self.large_tiles)
        return (len(self.run_experts), small, large, int(self.offsets[-1]),
                int(small > 0), int(large > 0))


def compact_and_partition_routes(route_experts, active_routes, E, K, bm=16, cut=8) -> RoutePartition:
    """Stable (expert, route) scan. Only the active prefix participates."""
    _geometry(bm, cut)
    _uint(E, "expert count")
    _uint(K, "top-k")
    _uint(active_routes, "active routes", 0)
    ids = _array(route_experts)
    require(K <= E and (ids.ndim == 1 or ids.ndim == 2 and ids.shape[1] == K)
            and ids.size % K == 0 and active_routes <= ids.size
            and (ids.dtype.kind in "iu" or not ids.size), "invalid route array")
    capacity = ids.size
    limit = max_large_tiles(capacity, E, bm, cut)
    live = ids.reshape(-1)[:active_routes]
    require(np.all((live >= 0) & (live < E)), "expert index outside domain")
    live = live.astype(np.int64, copy=False)
    counts = np.bincount(live, minlength=E).astype(np.uint32)
    offsets = np.zeros(E + 1, dtype=np.uint32)
    np.cumsum(counts, out=offsets[1:])
    experts = np.flatnonzero(counts).astype(np.uint32)
    starts, lengths = offsets[experts], counts[experts]
    order = np.zeros(capacity, dtype=np.uint32)
    inverse = np.zeros_like(order)
    order[:active_routes] = np.argsort(live, kind="stable")
    inverse[order[:active_routes]] = np.arange(active_routes, dtype=np.uint32)
    small = np.flatnonzero(lengths <= cut).astype(np.uint32)
    tiles = []
    for run in np.flatnonzero(lengths > cut):
        length = int(lengths[run])
        for offset in range(0, length, bm):
            tiles.append((run, offset, min(bm, length - offset)))
    large = np.asarray(tiles, dtype=np.uint32).reshape(-1, 3)
    require(len(experts) <= max_small_runs(E, capacity) and len(large) <= limit
            and int(lengths[small].sum()) + int(large[:, 2].sum()) == active_routes,
            "incomplete or oversized tile partition")
    return RoutePartition(counts, offsets, inverse, order, experts, starts, lengths, small, large)


@dataclass(frozen=True, slots=True)
class ReferenceState:
    """Diagnostic copies taken before cleanup and the actual erased byte buffer."""
    partition: RoutePartition
    projected: np.ndarray
    scratch: np.ndarray

    @property
    def wiped(self):
        return not self.scratch.any()


def _routes_for_rows(value, rows, k):
    a = _array(value)
    require(a.shape in ((rows * k,), (rows, k)), "invalid bucketed route shape")
    return a.reshape(rows, k)


def execute_compacted_moe_ref(x, weights_per_expert, route_experts, route_weights, *,
                              active_rows, E, K, bm=16, cut=8, tile_schedule=None, scratch=None):
    """Project x[rows,I] with weights[E,I,D] and combine FP32 in rank order.

    A schedule permutes the concatenation of small runs and large tiles.
    Optional scratch is a reusable contiguous uint8 arena. The returned
    snapshots are for CPU diagnostics only. The arena is erased even on a
    failed projection or invalid schedule.
    """
    x, weights = _array(x), _array(weights_per_expert)
    require(x.ndim == 2 and weights.ndim == 3 and x.shape[1] > 0
            and x.dtype.kind in "iuf" and weights.dtype.kind in "iuf", "invalid projections")
    rows, width = x.shape
    dim = weights.shape[2]
    _uint(active_rows, "active rows", 0)
    _uint(K, "top-k")
    plan = CompactedTilePlan(rows, E, K, bm, cut, max_small_runs(E, rows * K))
    require(active_rows <= rows and weights.shape[:2] == (E, width), "invalid projection shape")
    table = CompactedTileTable.from_plan(plan, dim)
    if scratch is None:
        scratch = np.empty(table.nbytes, dtype=np.uint8)
    require(type(scratch) is np.ndarray and scratch.ndim == 1 and scratch.dtype == np.uint8
            and scratch.flags.c_contiguous and scratch.flags.writeable
            and scratch.size >= table.nbytes, "invalid scratch arena")
    ids = _routes_for_rows(route_experts, rows, K)
    scales = _routes_for_rows(route_weights, rows, K)
    require(scales.dtype.kind in "iuf" and all(not np.shares_memory(scratch, a)
            for a in (x, weights, ids, scales)), "invalid route weights or scratch alias")
    active = active_rows * K
    try:
        routes = compact_and_partition_routes(ids, active, E, K, bm, cut)
        for name in ("header", "counts", "offsets", "inverse_perm", "sorted_routes",
                     "run_experts", "small_runs", "large_tiles"):
            data = np.asarray(getattr(routes, name), dtype=np.uint32)
            region = getattr(table, name)
            require(data.nbytes <= region.nbytes, "metadata overflow")
            np.ndarray(data.shape, np.uint32, scratch, region.offset)[...] = data
        projected = np.ndarray((plan.route_capacity, dim), np.float32, scratch,
                               table.projected.offset, (table.row_bytes, 4))
        projected.fill(np.nan)
        jobs = [(run, 0, routes.run_lengths[run]) for run in routes.small_runs]
        jobs.extend(routes.large_tiles)
        schedule = np.arange(len(jobs)) if tile_schedule is None else _array(tile_schedule)
        require(schedule.shape == (len(jobs),) and (not jobs or schedule.dtype.kind in "iu")
                and np.array_equal(np.sort(schedule), np.arange(len(jobs))),
                "expected tile permutation")
        written = np.zeros(active, dtype=bool)
        for index in schedule:
            run, offset, length = map(int, jobs[index])
            start = int(routes.run_starts[run]) + offset
            end = start + length
            require(end <= active and not written[start:end].any(), "overlapping tile writers")
            inputs = routes.sorted_routes[start:end] // K
            expert = routes.run_experts[run]
            projected[start:end] = np.matmul(x[inputs], weights[expert], dtype=np.float32)
            written[start:end] = True
        require(written.all(), "unwritten projection")
        output = np.zeros((rows, dim), np.float32)
        for rank in range(K):
            slots = routes.inverse_perm[rank:active:K]
            scale = scales[:active_rows, rank:rank + 1].astype(np.float32, copy=False)
            output[:active_rows] += projected[slots] * scale
        snapshot = np.zeros_like(projected)
        snapshot[:active] = projected[:active]
    finally:
        scratch.fill(0)
    return output, ReferenceState(routes, snapshot, scratch)
