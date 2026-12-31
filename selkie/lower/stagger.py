"""Two-stream-group phase scheduling, cold-weight accounting and static proofs.

The cost model is a bandwidth and dispatch estimate. Its unit of work is a
layer visit, so revisiting a pack incurs traffic even though it occupies only
one allocation. The optional tape describes activation dependencies between
phases. It has no executable code or device handles.
"""
from dataclasses import astuple, dataclass, replace
from enum import Enum
from math import comb, inf, isclose, isfinite
from operator import attrgetter

from ..contracts import VerificationError, require
from ..dsl import (BatchIsolationProof, BatchTopology, SyncContract, _tensor_bytes,
                   estimate_unique_experts)
from ..hw_knowledge import HardwareKnowledge
from ..ir import AccessMode, ModelSpec, WipeSpan
from ..model_sim import _deployment_shape, _slot_bytes, resolve_profile, weight_nbytes
from ..ops import OpKind
from ..regions import View
from ..verifier import _slots, _weights
from ..verifier_core import _verification_scope
from .dsl import lower_sync_edge, verify_batch_isolation
from .execution_plan import (
    BarrierKind, BufferBinding, BufferSlot, EpochStep, ExecutionPlan, GridPolicy,
    KernelArtifactRef, LaunchNode, RCB_SIZE, StorageClass, build_execution_plan,
    order_concurrent_ops, verify_execution_plan,
)

__all__ = (
    "StaggerMode", "StaggerSyncMechanism", "select_stagger_sync_mechanism",
    "WeightSplit", "extract_weight_split", "StaggerCostBreakdown",
    "CacheEvictionPressure", "compute_cache_eviction_pressure",
    "price_stagger_conservation", "MicroBatchSplit", "MicrobatchSlice",
    "StaggerStagePair", "StaggerPlan", "StaggerLoweringReport",
    "select_stagger_mode", "lower_stagger_plan", "verify_stagger_plan",
)


class StaggerMode(str, Enum):
    LOCKSTEP = "lockstep"
    BATCH_SEQ = "batch_seq"
    STAGGER_COALESCED = "stagger_coalesced"
    STAGGER_FULL = "stagger_full"
    MULTI_CB_ISOLATED = "multi_cb_isolated"


@dataclass(frozen=True, slots=True)
class StaggerSyncMechanism:
    tag: str
    sync_kind: str
    intra_epoch_barrier: BarrierKind
    inter_epoch_barrier: BarrierKind
    overlap_rho: float
    barrier_saved_us: float
    uses_multi_cb: bool
    uses_forward_progress: bool


def _resources(target):
    hw = target if isinstance(target, HardwareKnowledge) else resolve_profile(target).knowledge
    return hw, hw.execution.requires_explicit_staging


def select_stagger_sync_mechanism(profile_or_hw, *, shares_cold_weights: bool = True,
                                  barriers_isolated: int = 0) -> StaggerSyncMechanism:
    require(type(shares_cold_weights) is bool and type(barriers_isolated) is int
            and barriers_isolated >= 0, "invalid sharing or barrier count")
    hw, staged = _resources(profile_or_hw)
    sync = hw.sync
    drain = max(0., sync.serial_drain_us)
    raw, war, pdl = BarrierKind.DEVICE_RAW, BarrierKind.EXEC_WAR, BarrierKind.PDL_OVERLAP
    isolated = barriers_isolated * drain - sync.cross_stream_event_us
    if (not shares_cold_weights and sync.effective_has_intra_encoder_concurrency
            and sync.has_multi_cb_barrier_isolation and isolated > 0):
        return StaggerSyncMechanism("multi_cb_barrier_isolation", "concurrent_region",
                                    BarrierKind.NONE, raw, .88, isolated, True, False)
    if sync.effective_has_intra_encoder_concurrency:
        return StaggerSyncMechanism("concurrent_epoch_none_barrier", "concurrent_region",
                                    BarrierKind.NONE, raw, .72, max(0., drain-sync.scope_us), False, False)
    if sync.has_pdl:
        return StaggerSyncMechanism("pdl_dual_wave_overlap", "pdl_overlap", pdl, pdl,
                                    .65, sync.pdl_saved_us, False, sync.supports_device_forward_progress)
    if staged:
        scratch = hw.memory.scratchpad()
        return StaggerSyncMechanism("async_mxu_vpu_dma_pipeline", "barrier_war", war, war,
                                    .80 * (scratch.dma_overlap_eff if scratch else 0.), .5*drain,
                                    False, False)
    return StaggerSyncMechanism("serial_barrier_fallback", "barrier_device", raw, raw,
                                0., 0., False, False)


@dataclass(frozen=True, slots=True)
class WeightSplit:
    """Resident device bytes, counted once per untied allocation."""
    moe_bytes: int
    dense_layer_bytes: int
    head_embed_bytes: int
    experts: int
    top_k: int
    n_visits: int


def _weight_inventory(model):
    require(type(model) is ModelSpec and model.visits, "expected a model with layer visits")
    scopes, owners, _, table = _weights(model.weight_packs)
    routed = set()
    geometry = set()
    for visit in model.visits:
        for op in visit.ops:
            if op.op is OpKind.GroupedMoE:
                attrs = dict(op.attrs)
                geometry.add((attrs["E"], attrs["K"]))
                routed.update(op.weights)
    require(len(geometry) <= 1, "expert geometry must be uniform across visits")
    experts, top_k = next(iter(geometry), (1, 1))
    moe = dense = head = 0
    sizes = {}
    for key, weight in table.items():
        if weight.placement == "host_ram":
            continue
        size = weight_nbytes(weight)
        sizes[key] = weight_nbytes(table[weight.tied_to]) if weight.tied_to else size
        if key in routed:
            moe += size
        elif scopes[owners[key]] == "head_embed":
            head += size
        else:
            dense += size
    return WeightSplit(moe, dense, head, experts, top_k, len(model.visits)), sizes


def extract_weight_split(model: ModelSpec) -> WeightSplit:
    return _weight_inventory(model)[0]


@dataclass(frozen=True, slots=True)
class CacheEvictionPressure:
    cache_capacity_bytes: int
    working_set_bytes: int
    reuse_dist_bytes: int
    direct_hit_rate: float
    baseline_victim_hit_rate: float
    post_victim_hit_rate: float
    direct_spill_ms: float
    collateral_eviction_ms: float
    total_eviction_tax_ms: float


def _cache_resources(hw):
    """Return usable bytes and the time in ms for one resident byte."""
    cache = hw.memory.outer_cache()
    if cache:
        return cache.full_hit_bytes, 1e-6 / cache.read_gbs
    scratch = hw.memory.scratchpad()
    if hw.execution.requires_explicit_staging and scratch and scratch.alloc_cap_bytes:
        return scratch.alloc_cap_bytes, 1e-6 / scratch.read_gbs
    # Without local storage, the entire read is charged as a miss.
    return 0, 0.


def compute_cache_eviction_pressure(
    profile_or_hw, *, live_buffer_bytes: int, reuse_dist_bytes: int = 0,
    victim_hot_bytes: int = 0, total_kv_bytes: int = 0, layers: int = 1,
    partials_per_layer_bytes: int = 0, external_cache_pressure_bytes: int = 0,
) -> CacheEvictionPressure:
    """Price extra read time relative to a resident buffer and undisturbed victims.

    Uncovered live allocations enter cache occupancy directly so a standalone
    buffer larger than the cache always spills. Hot victims overlap KV up to
    the KV allocation size.
    """
    require(type(layers) is int and layers > 0 and all(type(n) is int and n >= 0 for n in (
        live_buffer_bytes, reuse_dist_bytes, victim_hot_bytes, total_kv_bytes,
        partials_per_layer_bytes, external_cache_pressure_bytes)), "invalid cache pressure inputs")
    hw, _ = _resources(profile_or_hw)
    capacity, cached_ms = _cache_resources(hw)
    extra_ms = max(0., 1e-6 / hw.memory.main_level().read_gbs - cached_ms)
    partials = 2 * layers * partials_per_layer_bytes
    live_occupancy = (live_buffer_bytes + layers - 1) // layers
    uncovered = max(0, live_occupancy - (total_kv_bytes + partials + reuse_dist_bytes))
    competing = partials + external_cache_pressure_bytes + uncovered
    working_set = total_kv_bytes + competing

    def hit(size):
        return min(1., capacity / max(1, size))

    direct = hit(working_set + reuse_dist_bytes)
    baseline = hit(victim_hot_bytes)
    post = hit(max(total_kv_bytes, victim_hot_bytes) + competing + reuse_dist_bytes)
    spill = live_buffer_bytes * (1 - direct) * extra_ms
    collateral = victim_hot_bytes * max(0., baseline - post) * extra_ms
    return CacheEvictionPressure(capacity, working_set, reuse_dist_bytes, direct, baseline, post,
                                 spill, collateral, spill + collateral)


@dataclass(frozen=True, slots=True)
class StaggerCostBreakdown:
    selected_mode: StaggerMode
    mechanism: StaggerSyncMechanism
    lockstep_ms: float
    batch_seq_ms: float
    coalesced_ms: float
    full_stagger_ms: float
    multi_cb_ms: float
    best_ms: float
    speedup_vs_lockstep: float
    h_slc: float
    dram_weight_ratio: float
    lockstep_dram_bytes: float
    full_stagger_dram_bytes: float
    barrier_saved_ms: float
    vmem_ok: bool
    shares_cold_weights: bool
    cache_pressure: CacheEvictionPressure
    batch_seq_cache_pressure: CacheEvictionPressure


@dataclass(frozen=True, slots=True)
class MicroBatchSplit:
    B: int
    M: int = 1

    @property
    def verify_m(self) -> int:
        return self.M

    @property
    def replay_bucket_m(self) -> int:
        return _bucket(self.M)

    @property
    def B0(self):
        return self.B // 2

    @property
    def B1(self):
        return self.B - self.B0


def _occupancy(weights, split, counts):
    """For an observed full histogram, average over exchangeable row splits."""
    def unique(rows, histogram=()):
        return estimate_unique_experts(weights.experts, weights.top_k, rows,
                                       expert_counts=histogram).unique_experts

    total = split.B * split.M
    full = unique(total, counts)

    def part(rows):
        if not counts:
            return unique(rows)
        # Probability that every occupied row of an expert missed this slice.
        return sum(1 - comb(total - n, rows) / comb(total, rows) for n in counts if n)

    return full, part(split.B0 * split.M), part(split.B1 * split.M)


@dataclass(frozen=True, slots=True)
class _VisitWork:
    attn: int
    ffn: int
    per_expert: float
    kv: float
    a_ops: int
    g_ops: int
    light: int
    light_bytes: int


def _kv_history(model, batch, ctx):
    """Count resident slots once, even for models with repeated visits."""
    slots, _ = _slots(model.state_slots, set())
    return {key: _slot_bytes(slot, model.max_len, ctx, None) * batch // model.max_batch
            for key, slot in slots.items() if slot.kind.startswith("kv_")}


def _visit_work(model, sizes, experts, history):
    """Charge each visit for its own weights and the KV slots it actually reads."""
    for visit in model.visits:
        attn = ffn = routed = light = light_bytes = 0
        kv = sum(history.get(key, 0.) for op in visit.ops for key in op.state_reads)
        # Standard dense SwiGLU has two projections feeding the activation.
        boundary = next((i for i, op in enumerate(visit.ops) if op.op is OpKind.GroupedMoE), None)
        if boundary is None:
            boundary = next((max(1, i-2) for i, op in enumerate(visit.ops)
                             if op.op is OpKind.ElementwiseAct and dict(op.attrs)["op"] == "swiglu"),
                            len(visit.ops) // 2)
        for i, op in enumerate(visit.ops):
            size = sum(sizes.get(key, 0) for key in op.weights)
            if op.op is OpKind.GroupedMoE:
                routed += size
            elif i < boundary:
                attn += size
                if op.op in (OpKind.RMSNorm, OpKind.TopKRouter, OpKind.GQAAttention,
                             OpKind.SparseIndexerAttention, OpKind.GatedDeltaNet):
                    light += 1
                    light_bytes += size
            else:
                ffn += size
        yield _VisitWork(attn, ffn, routed / experts, kv, boundary, len(visit.ops) - boundary,
                         light, light_bytes)


_tensor_name = attrgetter("name")


def _per_row_live_phases(visit, boundary, model):
    """Peak live SSA bytes on either side of the attention/FFN boundary."""
    rows = model.max_batch * model.max_verify_m
    ops = visit.ops
    last_use = {}
    for i, op in enumerate(ops):
        for ref in op.inputs:
            last_use[ref] = i
    release = [0] * len(ops)
    attn = ffn = live = 0
    for i, op in enumerate(ops):
        for t in op.outputs:
            size = (_tensor_bytes(t) + rows - 1) // rows
            live += size
            release[last_use.get(_tensor_name(t), i)] += size
        # Include last-use inputs and new outputs at the same instant.
        if i < boundary:
            attn = max(attn, live)
        else:
            ffn = max(ffn, live)
        live -= release[i]
    # Reserve BF16 residual, BF16 staging tile, and FP32 accumulator per row.
    reserve = (2 + 2 + 4) * model.d_model
    return attn + reserve, ffn + reserve


def _per_row_live(visit, start, stop, model):
    """Peak simultaneously live SSA tensors in [start, stop) plus residual/tile/accum."""
    rows = model.max_batch * model.max_verify_m
    ops = visit.ops
    last_use = {}
    for i, op in enumerate(ops):
        for ref in op.inputs:
            last_use[ref] = i
    release = [0] * len(ops)
    peak = live = 0
    for i, op in enumerate(ops):
        if i >= stop:
            break
        for t in op.outputs:
            size = (_tensor_bytes(t) + rows - 1) // rows
            live += size
            release[last_use.get(_tensor_name(t), i)] += size
        # Include last-use inputs and new outputs at the same instant.
        if i >= start:
            peak = max(peak, live)
        live -= release[i]
    # Reserve BF16 residual, BF16 staging tile, and FP32 accumulator per row.
    return peak + (2 + 2 + 4) * model.d_model


def _activation_stride(width, d_model, line):
    size = width * d_model * 2
    return (size + line - 1) // line * line


def _staging_fits(model, split, hw, layers):
    """Check the overlapping phases in coalesced, batch and full schedules."""
    if not hw.execution.requires_explicit_staging or split.B < 2:
        return True, True, True
    scratch = hw.memory.scratchpad()
    cap = scratch.alloc_cap_bytes if scratch else 0
    width = split.replay_bucket_m if split.M <= 8 else split.M
    rows0, rows1 = split.B0 * width, split.B1 * width
    padding = _activation_stride(width, model.d_model, hw.memory.cache_line_bytes) - width * model.d_model * 2
    cap -= split.B * padding

    coalesced = batch = full = previous_ffn = 0
    for visit, layer in zip(model.visits, layers, strict=True):
        attn, ffn = _per_row_live_phases(visit, layer.a_ops, model)
        coalesced = max(coalesced, (rows0 + rows1) * attn)
        batch = max(batch, (rows0 + rows1) * max(attn, ffn))
        # F0(i) overlaps A1(i), then F1(i) overlaps A0(i+1).
        full = max(full, rows0 * ffn + rows1 * attn, rows1 * previous_ffn + rows0 * attn)
        previous_ffn = ffn
    full = max(full, rows1 * previous_ffn)
    return coalesced <= cap, batch <= cap, full <= cap


def _choose(times):
    mode = min(times, key=times.get)
    return mode if times[mode] <= .995 * times[StaggerMode.LOCKSTEP] else StaggerMode.LOCKSTEP


def price_stagger_conservation(model, profile_or_hw, *, B: int, M: int = 1, ctx: int = 4096,
                               runtime: str = "mlx", shares_cold_weights: bool = True,
                               expert_counts: tuple[int, ...] = (), partials_per_layer_bytes: int = 0,
                               external_cache_pressure_bytes: int = 0) -> StaggerCostBreakdown:
    """Estimate milliseconds per round. DRAM counters cover cold weights only.

    The head and embedding are outside the pipeline. Disjoint workloads pay
    for both independent sets of weights even in the reference schedule.
    A full histogram gives counts across all B*M rows before partitioning.
    """
    require(all(type(n) is int and n > 0 for n in (B, M, ctx)), "invalid batch, width or context")
    require(type(shares_cold_weights) is bool, "expected boolean weight sharing")
    hw, _ = _resources(profile_or_hw)
    sync, main = hw.sync, hw.memory.main_level()
    split = MicroBatchSplit(B, M)
    weights, sizes = _weight_inventory(model)
    visits = weights.n_visits
    history = _kv_history(model, B, ctx)
    layers = tuple(_visit_work(model, sizes, weights.experts, history))
    n_ops = sum(layer.a_ops + layer.g_ops for layer in layers)
    coal_ok, batch_ok, vmem_ok = _staging_fits(model, split, hw, layers)
    full, first, second = _occupancy(weights, split, expert_counts)
    per_expert = sum(layer.per_expert for layer in layers)
    share = shares_cold_weights and B >= 2
    new = max(0., full - first) if share else second
    shared = max(0., first + second - full) if share else 0.
    dense = sum(layer.attn + layer.ffn for layer in layers)
    w0 = (dense if split.B0 else 0) + first * per_expert
    w1_new = (0 if share else dense) + new * per_expert
    reused = (dense if share else 0) + shared * per_expert
    kv = sum(layer.kv for layer in layers)
    resident_kv = sum(history.values())

    def pressure(distance):
        return compute_cache_eviction_pressure(
            hw, live_buffer_bytes=round(reused), reuse_dist_bytes=distance,
            victim_hot_bytes=resident_kv if B >= 2 else 0, total_kv_bytes=resident_kv,
            layers=visits, partials_per_layer_bytes=partials_per_layer_bytes,
            external_cache_pressure_bytes=external_cache_pressure_bytes)

    # Same-epoch siblings reuse immediately. In the full pipeline a layer's
    # cold weights and KV traffic pass before the next use; partials and
    # external pressure are already counted once in cache working_set.
    batch_pressure = pressure(0)
    distance = round((w0 + w1_new + kv) / visits)
    full_pressure = pressure(distance if B >= 2 else 0)
    hit = full_pressure.direct_hit_rate
    copies = 2 if B >= 2 and not share else 1
    head = copies * weights.head_embed_bytes
    cold = w0 + w1_new + head
    stagger_cold = cold + (1 - hit) * reused

    # Use mixed traffic for serialized kernels, and cap aggregate read BW
    # in an overlapped epoch. GB/s * 1e6 is bytes/ms.
    bw = main.rw_gbs * 1e6
    cap = main.read_gbs * sync.bw_concurrency_cap * 1e6
    _, cached_ms = _cache_resources(hw)
    encode = (sync.direct_encode_us_per_op if "direct" in runtime.split("_")
              else sync.indirect_encode_us_per_op if runtime == "hybrid_icb4"
              else sync.graph_node_us if sync.has_graph else sync.eager_dispatch_us)
    launch = max(sync.issue_us, encode) / 1000
    drain = max(0., sync.serial_drain_us) / 1000
    setup = launch + drain
    outer = (head / bw + copies * (len(model.pre_ops) + len(model.post_ops)) * setup
             + (sync.graph_launch_us / 1000 if sync.has_graph else 0.))
    lock = outer + (w0 + w1_new + kv) / bw + copies * n_ops * setup
    regular = select_stagger_sync_mechanism(profile_or_hw)
    isolated = select_stagger_sync_mechanism(profile_or_hw, shares_cold_weights=shares_cold_weights,
                                             barriers_isolated=2 * visits - 1)

    def overlap(ta, tb, dram_a, dram_b, rho):
        return (1-rho) * (ta + tb) + rho * max(ta, tb, (dram_a + dram_b) / cap)

    # Coalescing leaves saturated projections intact. Only the row work
    # surrounding them can fill idle lanes. Keep barrier credit separate.
    frac = split.B0 / B

    def paired(ops, payload):
        # Both dispatches issue in full. Only payload and drain can overlap.
        rho = regular.overlap_rho
        wait = (2 - rho) * ops * drain
        saved = min(wait, regular.barrier_saved_us / 1000)
        left, right = payload * frac, payload * (1-frac)
        work = overlap(left / bw, right / bw, left, right, rho)
        return 2 * ops * launch + wait - saved + work, saved

    batch = multi = inf
    coalesced = lock if B < 2 or (share and coal_ok) else inf
    batch_save = coal_save = 0.
    if share:
        sequence = batch_ok and (sync.effective_has_intra_encoder_concurrency or sync.has_pdl)
        batch = outer + reused * cached_ms + batch_pressure.total_eviction_tax_ms if sequence else inf
        for layer in layers:
            payload = layer.light_bytes + layer.kv
            light_work, saved = paired(layer.light, payload)
            coalesced += light_work - (layer.light * setup + payload / bw)
            coal_save += saved
            if sequence:
                a_time, a_save = paired(layer.a_ops, layer.attn + layer.kv)
                g_time, g_save = paired(layer.g_ops, layer.ffn + layer.per_expert * full)
                batch += a_time + g_time
                batch_save += a_save + g_save

    def pipeline(mechanism):
        if B < 2:
            return lock, 0.
        if not vmem_ok:
            return inf, 0.
        pairs = 2 * visits - 1
        credit = mechanism.barrier_saved_us * (1 if mechanism.uses_multi_cb else pairs) / 1000
        credit = min(credit, 2 * n_ops * drain)
        per_op = drain - credit / (2 * n_ops)
        rho = mechanism.overlap_rho
        # Start with all shared reads resident, then add their incremental
        # miss cost and the cost of evicted KV exactly once for the round.
        total = outer + 2 * n_ops * launch + full_pressure.total_eviction_tax_ms
        tg1 = g1 = 0.
        for i, layer in enumerate(layers):
            # Ramp A0(0) alone. Thereafter A0(i) competes with G1(i-1).
            a0 = layer.attn + frac * layer.kv
            ta0 = a0 / bw + layer.a_ops * per_op
            total += overlap(ta0, tg1, a0, g1, rho) if i else ta0

            cached_a = layer.attn if share else 0.
            a1 = layer.attn - cached_a + (1-frac) * layer.kv
            g0 = layer.ffn + first * layer.per_expert
            ta1 = a1 / bw + layer.a_ops * per_op + cached_a * cached_ms
            tg0 = g0 / bw + layer.g_ops * per_op
            total += overlap(tg0, ta1, g0, a1, rho)

            cached_g = layer.ffn + shared * layer.per_expert if share else 0.
            g1 = (0 if share else layer.ffn) + new * layer.per_expert
            tg1 = g1 / bw + layer.g_ops * per_op + cached_g * cached_ms
        return total + tg1, credit

    stagger, full_save = pipeline(regular)
    multi, multi_save = (
        pipeline(isolated)
        if B >= 2 and vmem_ok and not shares_cold_weights and isolated.uses_multi_cb
        else (inf, 0.)
    )
    candidates = {
        StaggerMode.LOCKSTEP: (lock, 0.),
        StaggerMode.BATCH_SEQ: (batch, batch_save),
        StaggerMode.STAGGER_COALESCED: (coalesced, coal_save),
        StaggerMode.STAGGER_FULL: (stagger, full_save),
        StaggerMode.MULTI_CB_ISOLATED: (multi, multi_save),
    }
    mode = _choose({key: value[0] for key, value in candidates.items()})
    best, saved = candidates[mode]
    mechanism = isolated if mode is StaggerMode.MULTI_CB_ISOLATED else regular
    return StaggerCostBreakdown(mode, mechanism, lock, batch, coalesced, stagger, multi, best,
                                lock / best, hit, stagger_cold / cold if cold else 1.,
                                cold, stagger_cold, saved, vmem_ok, shares_cold_weights,
                                full_pressure, batch_pressure)


def select_stagger_mode(model, profile_or_hw, *, B: int, M: int = 1, ctx: int = 4096,
                        runtime: str = "mlx", shares_cold_weights: bool = True,
                        expert_counts: tuple[int, ...] = (), partials_per_layer_bytes: int = 0,
                        external_cache_pressure_bytes: int = 0) -> StaggerCostBreakdown:
    return price_stagger_conservation(model, profile_or_hw, B=B, M=M, ctx=ctx, runtime=runtime,
                                      shares_cold_weights=shares_cold_weights, expert_counts=expert_counts,
                                      partials_per_layer_bytes=partials_per_layer_bytes,
                                      external_cache_pressure_bytes=external_cache_pressure_bytes)


@dataclass(frozen=True, slots=True)
class MicrobatchSlice:
    index: int
    stream_indices: tuple[int, ...]
    wipe_spans: tuple[WipeSpan, ...]
    view: View


@dataclass(frozen=True, slots=True)
class StaggerStagePair:
    """A sibling edge, or the incoming edge of a single unpaired launch."""
    left: str
    right: str | None
    contract: SyncContract


@dataclass(frozen=True, slots=True)
class StaggerPlan:
    mode: StaggerMode
    topology: BatchTopology
    split: MicroBatchSplit
    slices: tuple[MicrobatchSlice, ...]
    stages: tuple[StaggerStagePair, ...]
    mechanism: StaggerSyncMechanism
    n_visits: int
    bw_gbs: float
    command_buffer_groups: tuple[tuple[str, ...], ...]

    @property
    def sync_contracts(self):
        return tuple(stage.contract for stage in self.stages)


@dataclass(frozen=True, slots=True)
class StaggerLoweringReport:
    """A forced plan retains the automatic cost comparison as a reference."""
    plan: StaggerPlan
    cost: StaggerCostBreakdown
    isolation: BatchIsolationProof
    tape: ExecutionPlan | None
    model: ModelSpec
    verify_m: int
    replay_bucket_m: int
    ctx: int
    runtime: str
    shares_cold_weights: bool
    expert_counts: tuple[int, ...]
    partials_per_layer_bytes: int
    external_cache_pressure_bytes: int

    @property
    def execution_plan(self):
        return self.tape


def _slices(split, proof, d_model, line_bytes):
    stride = _activation_stride(split.replay_bucket_m, d_model, line_bytes)
    bounds = (0, split.B0, split.B) if split.B >= 2 else (0, split.B)
    result = []
    for i, (start, stop) in enumerate(zip(bounds, bounds[1:])):
        indices = tuple(range(start, stop))
        wipes = tuple(span for stream in indices for span in proof.stream_wipes[stream])
        result.append(MicrobatchSlice(i, indices, wipes,
                                      View("activation", start * stride, (stop - start) * stride)))
    return tuple(result)


def _waves(mode, visits):
    if mode in (StaggerMode.STAGGER_FULL, StaggerMode.MULTI_CB_ISOLATED):
        yield "ub0.attn.0", None
        for i in range(visits):
            yield f"ub0.ffn.{i}", f"ub1.attn.{i}"
            if i + 1 < visits:
                yield f"ub0.attn.{i+1}", f"ub1.ffn.{i}"
        yield f"ub1.ffn.{visits-1}", None
    else:
        for i in range(visits):
            if mode is StaggerMode.LOCKSTEP:
                yield f"all.attn.{i}", None
            else:
                yield f"ub0.attn.{i}", f"ub1.attn.{i}"
            if mode is StaggerMode.BATCH_SEQ:
                yield f"ub0.ffn.{i}", f"ub1.ffn.{i}"
            else:
                yield f"all.ffn.{i}", None


def _stages(mode, mechanism, slices, visits, bw):
    views = tuple(s.view for s in slices)
    prior = ("input",)
    result = []
    for i, (left, right) in enumerate(_waves(mode, visits)):
        if right is not None:
            kind = mechanism.sync_kind
            sources, targets = (left,), (right,)
            prior = (left, right)
        else:
            # Solo phases consume previous results and need visibility.
            pdl = i and mode is not StaggerMode.LOCKSTEP and mechanism.sync_kind == "pdl_overlap"
            kind = "pdl_overlap" if pdl else "barrier_device"
            sources, targets = prior, (left,)
            prior = targets
        edge = SyncContract(f"phase.{i}", kind, sources, targets,
                            est_bw_gbs=bw if kind == "concurrent_region" else 0.,
                            views=views if right is not None else ())
        result.append(StaggerStagePair(left, right, edge))
    return tuple(result)


def _bucket(width):
    require(type(width) is int and 1 <= width <= 8,
            "model verification and the round control block support widths up to eight")
    return 1 if width == 1 else 4 if width <= 4 else 8


def _command_buffer_groups(mode, stages):
    ops = tuple(op for stage in stages for op in (stage.left, stage.right) if op is not None)
    if mode is StaggerMode.MULTI_CB_ISOLATED:
        return tuple(tuple(op for op in ops if op.startswith(arm)) for arm in ("ub0.", "ub1."))
    return (ops,)


def _tape_recipe(plan):
    """Use exact activation subranges, including both ends of the pipeline."""
    size = plan.slices[-1].view.end
    # Each independent command buffer owns a compact scratch allocation.
    # Input and output still use global stream offsets at the two endpoints.
    isolated = len(plan.command_buffer_groups) > 1
    groups = {op: i for i, group in enumerate(plan.command_buffer_groups) for op in group}
    if isolated:
        scratch = tuple(BufferSlot(2 + i, f"activation.{i}", StorageClass.SCRATCH_TEMP,
                                   part.view.length) for i, part in enumerate(plan.slices))
    else:
        scratch = (BufferSlot(2, "activation", StorageClass.SCRATCH_TEMP, size),)
    out_slot = 2 + len(scratch)
    slots = (BufferSlot(0, "control", StorageClass.CTRL_IO, RCB_SIZE),
             BufferSlot(1, "input", StorageClass.CTRL_IO, size),
             *scratch, BufferSlot(out_slot, "output", StorageClass.CTRL_IO, size))
    kernels = tuple(KernelArtifactRef(phase, phase, phase) for phase in ("attn", "ffn"))
    pdl = plan.mode is not StaggerMode.LOCKSTEP and plan.mechanism.sync_kind == "pdl_overlap"
    epochs = []

    def launch(op_id):
        arm, phase, index = op_id.split(".")
        offset, length, rows = 0, size, plan.split.B * plan.split.replay_bucket_m
        if arm != "all":
            part = plan.slices[int(arm[-1])]
            offset, length = part.view.offset, part.view.length
            rows = len(part.stream_indices) * plan.split.replay_bucket_m
        activation = (2 + groups[op_id], 0 if isolated else offset)
        src = (1, offset) if phase == "attn" and index == "0" else activation
        dst = (out_slot, offset) if phase == "ffn" and int(index) == plan.n_visits - 1 else activation
        bindings = (BufferBinding(0, *src, AccessMode.READ, length),
                    BufferBinding(1, *dst, AccessMode.WRITE, length))
        return LaunchNode(op_id, phase, (rows, 1, 1), (1, 1, 1), 0, bindings,
                          pdl_overlap=pdl, grid_policy=GridPolicy.FIXED)

    for stage in plan.stages:
        # A PDL consumer retires only the participating byte intervals.
        # The opted-in producer still needs an explicit entry fence.
        entry = BarrierKind.PDL_OVERLAP if pdl and epochs else BarrierKind.DEVICE_RAW
        left = launch(stage.left)
        if stage.contract.kind == "concurrent_region":
            pair = order_concurrent_ops((left, launch(stage.right)))
            epochs.append(EpochStep(len(epochs), True, entry, (), pair))
        else:
            epochs.append(EpochStep(len(epochs), False, entry, (), (left,)))
            if stage.right is not None:
                epochs.append(EpochStep(len(epochs), False, plan.mechanism.intra_epoch_barrier,
                                        (), (launch(stage.right),)))
    return slots, tuple(epochs), kernels


def _times(cost):
    return {StaggerMode.LOCKSTEP: cost.lockstep_ms, StaggerMode.BATCH_SEQ: cost.batch_seq_ms,
            StaggerMode.STAGGER_COALESCED: cost.coalesced_ms,
            StaggerMode.STAGGER_FULL: cost.full_stagger_ms,
            StaggerMode.MULTI_CB_ISOLATED: cost.multi_cb_ms}


def _legal(mode, cost, split):
    require(type(mode) is StaggerMode, "invalid stagger mode")
    require(isfinite(_times(cost)[mode]), "stagger mode unavailable or exceeds staging capacity")
    if mode is StaggerMode.LOCKSTEP:
        return
    require(split.B >= 2, "staggering needs at least two streams")
    if mode in (StaggerMode.BATCH_SEQ, StaggerMode.STAGGER_COALESCED):
        require(cost.shares_cold_weights, "batch sequencing and coalescing require shared weights")
    if mode in (StaggerMode.STAGGER_FULL, StaggerMode.MULTI_CB_ISOLATED):
        require(cost.vmem_ok, "pipeline exceeds staging capacity")
    if mode is StaggerMode.MULTI_CB_ISOLATED:
        require(not cost.shares_cold_weights, "independent command buffers require disjoint weights")


def _plan_mechanism(target, mode, visits):
    return select_stagger_sync_mechanism(
        target, shares_cold_weights=mode is not StaggerMode.MULTI_CB_ISOLATED,
        barriers_isolated=2 * visits - 1)


def _expand_context(model, ctx):
    """Grow full histories and their sparse indices. Ring capacities stay fixed."""
    blocks = {key: dict(op.attrs)["block_size"] for op in model.ops
              if op.op is OpKind.SparseIndexerAttention for key in op.state_reads}
    slots, _ = _slots(model.state_slots, set())
    expanded = []
    for key, slot in slots.items():
        shape = slot.shape
        if slot.kind == "kv_linear":
            slot = replace(slot, shape=(*shape[:2], ctx, *shape[3:]))
        elif slot.kind == "index_blocks":
            size = blocks.get(key)
            require(type(size) is int and size > 0, "missing sparse index block size")
            slot = replace(slot, shape=(shape[0], (ctx + size - 1) // size, *shape[2:]))
        expanded.append(slot)
    return replace(model, max_len=ctx, state_slots=tuple(expanded))


@_verification_scope
def lower_stagger_contexts(model, profile_or_hw, contexts, **options):
    """Lower one replay shape for several histories, with a separate tape per context."""
    shaped = model
    reports = []
    for ctx in contexts:
        extrapolate = ctx > model.max_len
        report = lower_stagger_plan(shaped, profile_or_hw, ctx=ctx,
                                    allow_extrapolation=extrapolate, **options)
        reports.append(report)
        if not extrapolate:
            shaped = report.model
    return tuple(reports)


@_verification_scope
def lower_stagger_plan(model, profile_or_hw, *, B: int, M: int = 1, ctx: int = 4096,
                       runtime: str = "mlx", shares_cold_weights: bool = True,
                       expert_counts: tuple[int, ...] = (), partials_per_layer_bytes: int = 0,
                       external_cache_pressure_bytes: int = 0, allow_extrapolation: bool = False,
                       force_mode: StaggerMode | None = None,
                       build_tape: bool = False) -> StaggerLoweringReport:
    topology = BatchTopology(max_streams=B, verify_width_per_stream=M)
    split = MicroBatchSplit(B, M)
    require(type(model) is ModelSpec and type(ctx) is int and ctx > 0
            and type(allow_extrapolation) is bool, "invalid model, context or extrapolation flag")
    require(type(runtime) is str and type(expert_counts) is tuple,
            "expected a runtime string and immutable expert counts")
    if ctx > model.max_len:
        require(allow_extrapolation, "context exceeds model.max_len (pass allow_extrapolation=True)")
        model = _expand_context(model, ctx)
    model = _deployment_shape(model, B, split.replay_bucket_m)
    isolation = verify_batch_isolation(model, topology)
    cost = select_stagger_mode(model, profile_or_hw, B=B, M=M, ctx=ctx, runtime=runtime,
                               shares_cold_weights=shares_cold_weights, expert_counts=expert_counts,
                               partials_per_layer_bytes=partials_per_layer_bytes,
                               external_cache_pressure_bytes=external_cache_pressure_bytes)
    require(force_mode is None or type(force_mode) is StaggerMode, "invalid forced stagger mode")
    mode = cost.selected_mode if force_mode is None or B < 2 else force_mode
    _legal(mode, cost, split)
    hw, _ = _resources(profile_or_hw)
    slices = _slices(split, isolation, model.d_model, hw.memory.cache_line_bytes)
    visits = len(model.visits)
    mechanism = _plan_mechanism(profile_or_hw, mode, visits)
    bw = hw.sync.bw_concurrency_cap * hw.memory.main_level().read_gbs
    stages = _stages(mode, mechanism, slices, visits, bw)
    groups = _command_buffer_groups(mode, stages)
    plan = StaggerPlan(mode, topology, split, slices, stages, mechanism, visits, bw, groups)
    tape = None
    if build_tape:
        slots, epochs, kernels = _tape_recipe(plan)
        tape = build_execution_plan(split.replay_bucket_m, slots, epochs, kernels,
                                    rcb_slot=0, out_slot=slots[-1].slot_id, auto_barriers=False,
                                    cache_line_bytes=hw.memory.cache_line_bytes)
    report = StaggerLoweringReport(plan, cost, isolation, tape, model, M, split.replay_bucket_m,
                                   ctx, runtime, shares_cold_weights, expert_counts,
                                   partials_per_layer_bytes, external_cache_pressure_bytes)
    verify_stagger_plan(report, profile_or_hw)
    return report


def _cost_matches(actual, expected):
    """Compare every field, including nested mechanism values and unavailable modes."""
    if type(expected) is tuple:
        return (type(actual) is tuple and len(actual) == len(expected)
                and all(_cost_matches(a, b) for a, b in zip(actual, expected)))
    if type(expected) is float:
        return type(actual) in (int, float) and isclose(actual, expected, rel_tol=0., abs_tol=1e-6)
    return type(actual) is type(expected) and actual == expected


def verify_stagger_plan(report: StaggerLoweringReport, profile_or_hw) -> None:
    """Reconstruct stream ownership, physical pricing, phase order and launch fences."""
    try:
        require(profile_or_hw is not None, "verification requires target hardware or profile")
        require(type(report) is StaggerLoweringReport and type(report.plan) is StaggerPlan
                and type(report.cost) is StaggerCostBreakdown, "invalid stagger report")
        plan, cost, model = report.plan, report.cost, report.model
        split = plan.split
        require(type(model) is ModelSpec and type(split) is MicroBatchSplit
                and plan.topology == BatchTopology(split.B, split.M)
                and plan.n_visits == len(model.visits) > 0, "invalid stagger split or layer count")
        require(type(report.verify_m) is int and report.verify_m == split.verify_m
                and type(report.replay_bucket_m) is int
                and report.replay_bucket_m == split.replay_bucket_m == model.max_verify_m
                and model.max_batch == split.B, "invalid logical width or physical replay shape")
        require(type(report.ctx) is int and 0 < report.ctx <= model.max_len
                and type(report.runtime) is str and type(report.expert_counts) is tuple
                and all(type(n) is int and 0 <= n <= split.B * split.M for n in report.expert_counts)
                and type(report.shares_cold_weights) is bool
                and report.shares_cold_weights is cost.shares_cold_weights
                and all(type(n) is int and n >= 0 for n in
                        (report.partials_per_layer_bytes, report.external_cache_pressure_bytes)),
                "invalid stagger pricing inputs")
        proof = verify_batch_isolation(model, plan.topology)
        require(proof == report.isolation, "batch isolation proof mismatch")
        hw, _ = _resources(profile_or_hw)
        require(plan.slices == _slices(split, proof, model.d_model, hw.memory.cache_line_bytes),
                "stream partition, wipe spans or activation views disagree")
        if len(plan.slices) == 2:
            require(not plan.slices[0].view.overlaps(plan.slices[1].view),
                    "overlapping microbatch views")
        require(type(cost.shares_cold_weights) is bool and type(cost.vmem_ok) is bool
                and type(cost.mechanism) is StaggerSyncMechanism
                and type(cost.cache_pressure) is CacheEvictionPressure
                and type(cost.batch_seq_cache_pressure) is CacheEvictionPressure
                and type(plan.mechanism) is StaggerSyncMechanism
                and plan.mechanism.uses_multi_cb == (plan.mode is StaggerMode.MULTI_CB_ISOLATED),
                "invalid stagger capability")
        _legal(plan.mode, cost, split)
        _legal(cost.selected_mode, cost, split)
        expected_cost = select_stagger_mode(
            model, profile_or_hw, B=split.B, M=report.verify_m, ctx=report.ctx,
            runtime=report.runtime, shares_cold_weights=report.shares_cold_weights,
            expert_counts=report.expert_counts,
            partials_per_layer_bytes=report.partials_per_layer_bytes,
            external_cache_pressure_bytes=report.external_cache_pressure_bytes)
        _legal(plan.mode, expected_cost, split)
        require(_cost_matches(astuple(cost), astuple(expected_cost)),
                "stagger cost disagrees with model inventory and hardware")
        require(plan.mechanism == _plan_mechanism(profile_or_hw, plan.mode, plan.n_visits),
                "unsupported synchronization mechanism")
        require(plan.bw_gbs == hw.sync.bw_concurrency_cap * hw.memory.main_level().read_gbs,
                "incorrect concurrency bandwidth")
        views = tuple(part.view for part in plan.slices)
        for stage in plan.stages:
            edge = stage.contract
            if edge.kind == "concurrent_region":
                require(len(views) == 2 and edge.views == views and not any(v.dynamic for v in views)
                        and not views[0].overlaps(views[1]), "concurrent views lack stream isolation")
            decision = lower_sync_edge(edge, profile_or_hw)
            if stage.right is not None:
                require(decision.barrier is plan.mechanism.intra_epoch_barrier,
                        "incorrect sibling barrier")
        require(plan.stages == _stages(plan.mode, plan.mechanism, plan.slices,
                                       plan.n_visits, plan.bw_gbs), "invalid phase order or sync contract")
        require(plan.command_buffer_groups == _command_buffer_groups(plan.mode, plan.stages),
                "invalid command buffer grouping or order")
        cold, full = cost.lockstep_dram_bytes, cost.full_stagger_dram_bytes
        require(0 <= cold <= full and isfinite(full) and 0 <= cost.h_slc <= 1
                and (cost.shares_cold_weights or cold == full)
                and _cost_matches(cost.dram_weight_ratio, full / cold if cold else 1.),
                "stagger weight traffic violates conservation")
        times = _times(cost)
        require(0 < cost.best_ms <= cost.lockstep_ms + 1e-6 and isfinite(cost.lockstep_ms)
                and cost.selected_mode is _choose(times)
                and _cost_matches(cost.best_ms, times[cost.selected_mode])
                and _cost_matches(cost.speedup_vs_lockstep, cost.lockstep_ms / cost.best_ms),
                "invalid selected schedule time")
        if report.tape is not None:
            tape = report.tape
            verify_execution_plan(tape, cache_line_bytes=hw.memory.cache_line_bytes)
            require(all(binding.nbytes > 0 for epoch in tape.epochs for op in epoch.ops
                        for binding in op.bindings), "stagger bindings require explicit byte lengths")
            slots, epochs, kernels = _tape_recipe(plan)
            require(tape.bucket_m == report.replay_bucket_m
                    and (tape.slots, tape.epochs, tape.kernels) == (slots, epochs, kernels)
                    and tape.rcb_slot == 0 and tape.out_slot == slots[-1].slot_id,
                    "stagger tape differs from the required schedule, bindings or fences")
    except VerificationError:
        raise
    except (AttributeError, KeyError, IndexError, TypeError, ValueError, ArithmeticError) as exc:
        raise VerificationError(f"invalid stagger report: {exc}") from exc
