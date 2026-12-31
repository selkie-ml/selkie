"""Check deployment contracts and lower them without importing device runtimes."""
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import combinations
from math import ceil, isfinite, prod
from struct import Struct
from types import MappingProxyType

from ..contracts import require
from ..dsl import (
    CODEC_REGISTRY, BatchIsolationProof, BatchTopology, DeploymentOverlay,
    ExpertLoadStats, SpeculationTopology, SyncContract, _slice_outputs, _tensor_bytes,
    _check_views, _projection_views, _route_pair, estimate_unique_experts, verify_overlay_structure,
)
from ..hw_knowledge import HardwareKnowledge
from ..ir import AccessMode, WipeSpan
from ..model_sim import (
    _deployment_shape, _prune_survival, _sync_latency_delta, resolve_profile, simulate_model, weight_nbytes,
)
from ..ops import OpKind
from ..regions import View
from ..verifier_core import _verification_scope
from ..schedule import schedule_arch, schedule_backend
from ..verifier import (
    derive_commit_bindings, verify_static_isolation, verify_codec_provenance_overlay, verify_speculative_pair,
)
from .execution_plan import (
    BarrierKind, BufferBinding, BufferSlot, EpochStep, ExecutionPlan, FillNode,
    GridPolicy, KernelArtifactRef, LaunchNode, RoundControlBlock, StorageClass,
    _check_width, build_execution_plan,
)
from .hw_solver import select_attention_splits, select_moe_dispatch
from .physical_ir import LaunchPolicy, PhysicalPlan, launch_policies, verify_sibling_state_order
from .plan import CudaLaunch, cuda_launches, cuda_storage, lower, verify_plan
from .region_lowering import hip_deployment
from .scratch_arena import ScratchArenaPlanner, logical_storage_witness
from .tpu_ir import TpuExecutionPlan
from .tpu_plan import lower_tpu_execution_plan, verify_tpu_execution_plan

__all__ = (
    "StreamControlBlock", "TopologyControlBlock", "verify_batch_isolation",
    "verify_deployment_overlay", "lower_sync_edge", "SyncLoweringDecision",
    "solve_attention_tile", "AttentionTilePlan", "select_moe_dispatch_for_load",
    "MoeDispatchDecision", "lower_projection_split", "ProjectionSplitLowering",
    "lower_overlay_to_target", "TargetLoweringReport", "simulate_speculative_round",
    "SpeculativeRoundReport",
)

# The 64-byte header is shared with the legacy ABI. There is one reserved
# word and no implicit native padding. Every stream begins on a 128-byte line.
_STREAM = Struct("<3Q10I16i16i16I16Q")
assert _STREAM.size == 384


def _positive(*values):
    return all(type(x) is int and x > 0 for x in values)


def _finite(x):
    return type(x) in (int, float) and isfinite(x)


@dataclass(frozen=True, slots=True)
class StreamControlBlock:
    """Portable 16-row descriptor. The model and legacy ABI support at most eight."""
    pos: int = 0
    seed: int = 0
    ltw_epoch: int = 0
    active_M: int = 1
    bucket_M: int = 1
    tree_depth: int = 0
    conv_cursor: int = 0
    ring_cursor: int = 0
    kv_span: int = 0
    flash_splits: int = 1
    flags: int = 0
    max_ctx: int = 4096
    tokens: tuple[int, ...] = (0,)
    anc: tuple[int, ...] = (-1,)
    row_pos: tuple[int, ...] = (0,)
    tree_mask: tuple[int, ...] = (1,)

    def __post_init__(self):
        _check_width("stream coordinates", (self.pos, self.seed, self.ltw_epoch), 64)
        _check_width("stream controls", self._header()[3:], 32)
        n = self.active_M
        require(1 <= n <= self.bucket_M <= 16 and self.tree_depth < self.bucket_M
                and self.ring_cursor == (self.pos & 1023) and self.flash_splits > 0
                and self.pos < self.max_ctx and self.kv_span <= self.max_ctx,
                "invalid stream controls")
        for name, fill, bits in (("tokens", -1, 32), ("anc", -2, 32),
                                 ("row_pos", 0, 32), ("tree_mask", 0, 64)):
            rows = getattr(self, name)
            require(type(rows) is tuple and n <= len(rows) <= 16, "invalid stream row count")
            _check_width(name, rows, bits, fill < 0)
            require(all(x == fill for x in rows[n:]), f"invalid inactive {name} sentinel")
            object.__setattr__(self, name, rows + (fill,) * (16 - len(rows)))
        for i in range(n):
            parent = self.anc[i]
            require(self.tokens[i] >= 0 and self.row_pos[i] < self.max_ctx
                    and (parent == -1 if i == 0 else 0 <= parent < i),
                    "invalid active row or ancestor")
            require(self.row_pos[i] == (self.row_pos[parent] + 1 if i else self.pos)
                    and self.row_pos[i] - self.pos <= self.tree_depth,
                    "stream position or depth disagrees with parent tree")
            path = (self.tree_mask[parent] if i else 0) | (1 << i)
            require(self.tree_mask[i] == path, "tree mask must select self and ancestors")

    def _header(self):
        return (self.pos, self.seed, self.ltw_epoch, self.active_M, self.bucket_M,
                self.tree_depth, self.conv_cursor, self.ring_cursor, self.kv_span,
                self.flash_splits, self.flags, self.max_ctx)

    def pack(self) -> bytes:
        return _STREAM.pack(*self._header(), 0, *self.tokens, *self.anc,
                            *self.row_pos, *self.tree_mask)

    @classmethod
    def unpack(cls, data):
        require(isinstance(data, (bytes, bytearray, memoryview))
                and memoryview(data).nbytes == _STREAM.size, "expected a 384-byte stream")
        v = _STREAM.unpack(bytes(data))
        require(v[12] == 0, "nonzero stream padding")
        return cls(*v[:12], v[13:29], v[29:45], v[45:61], v[61:])


@dataclass(frozen=True, slots=True)
class TopologyControlBlock:
    streams: tuple[StreamControlBlock, ...]

    def __post_init__(self):
        require(type(self.streams) is tuple and 1 <= len(self.streams) <= 16
                and all(type(s) is StreamControlBlock for s in self.streams)
                and len({s.bucket_M for s in self.streams}) == 1, "invalid stream topology")

    def pack(self, batch=None) -> bytes:
        if batch is not None:
            require(type(batch) is BatchTopology and len(self.streams) == batch.max_streams
                    and self.streams[0].bucket_M == batch.verify_width_per_stream,
                    "control shape disagrees with batch topology")
            require(batch.heterogeneous_pos or len({s.pos for s in self.streams}) == 1,
                    "heterogeneous positions require explicit opt-in")
            for s, tree in zip(self.streams, batch.parents_per_stream):
                require(s.anc[:s.active_M] == tree[:s.active_M], "unexpected parent tree")
        return b"".join(s.pack() for s in self.streams)

    @classmethod
    def unpack(cls, data):
        require(isinstance(data, (bytes, bytearray, memoryview))
                and 0 < memoryview(data).nbytes <= 16 * _STREAM.size
                and memoryview(data).nbytes % _STREAM.size == 0, "invalid topology size")
        raw = bytes(data)
        return cls(tuple(StreamControlBlock.unpack(raw[i:i + _STREAM.size])
                         for i in range(0, len(raw), _STREAM.size)))

    def to_legacy_rcb(self) -> RoundControlBlock:
        s = self.streams[0]
        require(len(self.streams) == 1 and s.bucket_M in (1, 4, 8)
                and 1 <= s.flash_splits <= 1024 and not s.flags & ~0x0f
                and s.ring_cursor == (s.pos & 1023) and 0 < s.max_ctx <= (1 << 29),
                "unsupported legacy topology or controls")
        return RoundControlBlock(*s._header(), 0, s.tokens[:8], s.anc[:8],
                                 s.row_pos[:8], s.tree_mask[:8])


def verify_batch_isolation(model, batch, *, stream_state_bytes=None,
                           shared_prefix_bytes=0, registry=None) -> BatchIsolationProof:
    """The immutable prefix is a separate allocation outside both wipe domains."""
    verify_static_isolation(model, registry=registry)
    require(type(batch) is BatchTopology and batch.max_streams <= model.max_batch
            and batch.verify_width_per_stream <= model.max_verify_m,
            "batch exceeds model bounds")
    require(type(shared_prefix_bytes) is int and shared_prefix_bytes >= 0
            and (not shared_prefix_bytes or batch.prefix_mode == "shared_prefix_ro"),
            "shared prefix must be read-only")
    if batch.prefix_mode == "shared_prefix_ro":
        prefix = next((w for p in model.weight_packs for w in p.weights
                       if w.name == "SHARED_PREFIX_RO"), None)
        if prefix:
            require(not prefix.tied_to and shared_prefix_bytes in (0, weight_nbytes(prefix)),
                    "shared prefix size disagrees with allocation")
            shared_prefix_bytes = weight_nbytes(prefix)
    require(all("SHARED_PREFIX_RO" not in (s.name, s.alias_group) for s in model.state_slots)
            and all(t.name != "SHARED_PREFIX_RO" for op in model.ops for t in op.outputs),
            "shared prefix aliases writable storage")
    slots = tuple(s for s in model.state_slots if s.lifetime == "episode")
    require(all(s.shape[0] == model.max_batch and not s.nbytes % model.max_batch for s in slots),
            "episode state lacks a stream dimension")
    strides = tuple((s.name, s.nbytes // model.max_batch) for s in slots)
    required = sum(size for _, size in strides)
    require(stream_state_bytes is None or type(stream_state_bytes) is int
            and stream_state_bytes >= required, "stream storage smaller than required episode state")
    # The proof covers the entire allocation, including any inactive capacity.
    spans = tuple(tuple(WipeSpan(name, b * size, (b + 1) * size) for name, size in strides)
                  for b in range(model.max_batch))
    whole = tuple(WipeSpan(s.name, 0, s.nbytes) for s in slots)
    return BatchIsolationProof(spans, whole, shared_prefix_bytes)


def _hardware(target):
    return target if type(target) is HardwareKnowledge else resolve_profile(target).knowledge


def _sram_limit(hw):
    level = hw.memory.scratchpad()
    return (level.alloc_cap_bytes or level.full_hit_bytes) if level else 0


@dataclass(frozen=True, slots=True)
class SyncLoweringDecision:
    edge_id: str
    barrier: BarrierKind
    latency_delta_us: float

    def __post_init__(self):
        require(type(self.edge_id) is str and self.edge_id and type(self.barrier) is BarrierKind
                and _finite(self.latency_delta_us), "invalid synchronization decision")


def lower_sync_edge(contract, profile_or_hw) -> SyncLoweringDecision:
    """Price each edge relative to a serial device visibility barrier."""
    require(type(contract) is SyncContract, "expected a sync contract")
    _check_views(contract)
    barrier = {"barrier_device": BarrierKind.DEVICE_RAW, "barrier_war": BarrierKind.EXEC_WAR,
               "pdl_overlap": BarrierKind.PDL_OVERLAP}.get(contract.kind, BarrierKind.NONE)
    return SyncLoweringDecision(contract.edge_id, barrier, _sync_latency_delta(contract, _hardware(profile_or_hw)))


@dataclass(frozen=True, slots=True)
class AttentionTilePlan:
    tile_m: int
    kv_splits: int
    sram_bytes: int
    sram_alias_kv: bool

    def __post_init__(self):
        require(_positive(self.tile_m, self.kv_splits) and self.kv_splits <= 32
                and type(self.sram_bytes) is int and self.sram_bytes >= 0 and self.sram_bytes % 16 == 0
                and type(self.sram_alias_kv) is bool and (not self.sram_alias_kv or self.sram_bytes),
                "invalid attention plan")


def solve_attention_tile(profile_or_hw, *, kv_heads, m, tile_m, seq_len,
                         kv_bytes_per_token=256, has_sram_fold=True, sram_alias_kv=False,
                         raw_kv_sram_bytes=0) -> AttentionTilePlan:
    hw = _hardware(profile_or_hw)
    require(_positive(tile_m) and type(sram_alias_kv) is bool
            and type(raw_kv_sram_bytes) is int and raw_kv_sram_bytes >= 0 and raw_kv_sram_bytes % 16 == 0
            and (not sram_alias_kv or has_sram_fold and raw_kv_sram_bytes > 0),
            "invalid attention alias or SRAM reservation")
    parts = select_attention_splits(hw, kv_heads=kv_heads, m=m, tile_m=tile_m,
                                    seq_len=seq_len, kv_bytes_per_token=kv_bytes_per_token,
                                    has_sram_fold=has_sram_fold)
    fold = min(tile_m, m) * parts * kv_bytes_per_token if has_sram_fold and parts > 1 else 0
    size = max(raw_kv_sram_bytes, fold) if sram_alias_kv else raw_kv_sram_bytes + fold
    require(size <= _sram_limit(hw), "attention tile exceeds SRAM")
    return AttentionTilePlan(tile_m, parts, size, sram_alias_kv)


@dataclass(frozen=True, slots=True)
class MoeDispatchDecision:
    dispatch: str
    precision_mode: str
    weight_traffic_bytes: int

    def __post_init__(self):
        require(self.dispatch in ("ballot_grouped_mv", "grouped_gemm", "ragged_dot", "pipelined_fused")
                and type(self.precision_mode) is str and self.precision_mode
                and type(self.weight_traffic_bytes) is int and self.weight_traffic_bytes >= 0,
                "invalid expert dispatch")


def select_moe_dispatch_for_load(profile_or_hw, *, weight_codec, group_size=0, load,
                                 fused_epilogue=False, prepacked=False) -> MoeDispatchDecision:
    hw = _hardware(profile_or_hw)
    require(type(load) is ExpertLoadStats and load.unique_experts > 0
            and weight_codec in (*CODEC_REGISTRY, "s8", "fp8")
            and type(group_size) is int and group_size >= 0
            and type(fused_epilogue) is bool and type(prepacked) is bool, "invalid dispatch query")
    codec = {"fp8_e4m3fn": "fp8", "w8a8": "s8"}.get(weight_codec, weight_codec)
    choice = select_moe_dispatch(hw, weight_codec=codec, group_size=group_size,
                                 m_per_expert=ceil(load.mean_run_len),
                                 fused_epilogue=fused_epilogue, prepacked=prepacked)
    dispatch = choice.dispatch
    # A single ballot can cover each short run without allocating a matrix tile.
    warp = hw.execution.warp_size
    if (dispatch == "grouped_gemm" and warp > 1 and load.max_run_len <= warp
            and load.mean_run_len <= 4 and load.rounded_run_tiles == ceil(load.unique_experts)):
        dispatch = "ballot_grouped_mv"
    return MoeDispatchDecision(dispatch, choice.precision_mode, load.expert_weight_bytes)


@dataclass(frozen=True, slots=True)
class ProjectionSplitLowering:
    views: tuple[View, ...]
    sync_contract: SyncContract | None

    def __post_init__(self):
        require(type(self.views) is tuple and len(self.views) >= 2
                and all(type(v) is View and not v.dynamic for v in self.views)
                and not any(a.overlaps(b) for a, b in combinations(self.views, 2)),
                "invalid projection views")
        require(self.sync_contract is None or (type(self.sync_contract) is SyncContract
                and self.sync_contract.kind == "concurrent_region"
                and self.sync_contract.views == self.views), "mismatched projection edge")


def lower_projection_split(model, split, *, concurrent_consumer=None,
                           est_bw_gbs=0.0) -> ProjectionSplitLowering:
    views = _projection_views(model, split)
    nodes = {op.op_id: op for op in model.ops}
    op = nodes[split.source_op]
    edge = None
    if concurrent_consumer is not None:
        consumer = nodes.get(concurrent_consumer)
        require(consumer is not None and any(t.name in consumer.inputs for t in op.outputs),
                "concurrent consumer must use the projection")
        edge = SyncContract(op.op_id + ".split", "concurrent_region",
                            (split.slices[-1][0],), (concurrent_consumer,),
                            views=views, est_bw_gbs=est_bw_gbs)
    else:
        require(_finite(est_bw_gbs) and est_bw_gbs == 0, "bandwidth needs a concurrent consumer")
    return ProjectionSplitLowering(views, edge)


def _check_codec_support(codecs, precision, hw):
    # Block codecs without a matching matrix atom require an explicit
    # software unpack path and an available compute precision.
    tags = {"w8a8": "s8", "w4a8": "s4", "fp8_e4m3fn": "fp8", "f32": "fp32"}
    decoders = {"q4_g64": ("fp16", "bf16", "fp32"), "nvfp4": ("fp16", "bf16"),
                "mxfp8": ("fp16", "bf16"), "w4a8": ("s8",)}
    for codec in sorted(set(codecs)):
        tag = tags.get(codec, codec)
        matches = [a for a in hw.atoms if a.b_dtype == tag
                   or (codec == "nvfp4" and a.b_dtype == "fp4")]
        decoded = any(a.b_dtype in decoders.get(codec, ()) and not a.is_emulated for a in hw.atoms)
        require(matches or decoded, f"unsupported precision {codec}")
        require(any(not a.is_emulated for a in matches) or precision.allow_emulated,
                f"emulated precision requires opt-in: {codec}")


def verify_deployment_overlay(model, overlay, profile_or_hw=None, *, registry=None):
    """Prove structural safety. Quality budgets still need empirical certification."""
    proof = verify_static_isolation(model, registry=registry)
    verify_overlay_structure(model, overlay)
    if overlay.codec_lowerings or overlay.visit_bindings or overlay.shared_prefix_attn_tiles:
        verify_codec_provenance_overlay(overlay, model=model)
    if overlay.batch:
        verify_batch_isolation(model, overlay.batch, registry=registry)
    if profile_or_hw is not None:
        hw = _hardware(profile_or_hw)
        codecs = (span[2] for part in overlay.partitions for span in part.spans)
        _check_codec_support(codecs, overlay.precision, hw)
        for edge in overlay.sync_contracts:
            lower_sync_edge(edge, hw)
        for tile in overlay.attention_tiles:
            require(tile.sram_bytes <= _sram_limit(hw), "attention tile exceeds SRAM")
        # A lower bound for standalone verification. Specialized backends
        # must still admit their final scratch, state and control allocations.
        parts = {p.weight_name: p for p in overlay.partitions}
        weights = sum(parts[w.name].partition_weight_nbytes(w.shape) if w.name in parts
                      else weight_nbytes(w) for pack in model.weight_packs for w in pack.weights
                      if w.placement == "device" or hw.memory.unified_host_memory)
        streams = overlay.batch.max_streams if overlay.batch else model.max_batch
        require(weights + proof.episode_slot_bytes * streams // model.max_batch
                <= hw.memory.main_level().full_hit_bytes, "deployment exceeds device memory")
    return proof


@dataclass(frozen=True, slots=True)
class TargetLoweringReport:
    backend: str
    physical_plan: PhysicalPlan
    sync_decisions: tuple[SyncLoweringDecision, ...]
    batch_isolation: BatchIsolationProof
    projection_splits: tuple[ProjectionSplitLowering, ...]
    attention_tiles: tuple[AttentionTilePlan, ...]
    moe_dispatches: tuple[MoeDispatchDecision, ...]
    execution_plan: ExecutionPlan | None = None
    cuda_launches: Mapping[str, tuple[CudaLaunch, ...]] | None = None
    cuda_storage: tuple | None = None
    tpu_plan: TpuExecutionPlan | None = None
    ctx: int | None = None
    logical_storage_witness: tuple[tuple[int, int, int, int], ...] = ()

    def __post_init__(self):
        require(type(self.physical_plan) is PhysicalPlan and type(self.batch_isolation) is BatchIsolationProof,
                "invalid physical or batch plan")
        model = self.physical_plan.model
        resolved_ctx = model.max_len if self.ctx is None else self.ctx
        require(_positive(resolved_ctx) and resolved_ctx <= model.max_len, "context exceeds model bounds")
        object.__setattr__(self, "ctx", resolved_ctx)
        expected = tuple(WipeSpan(s.name, 0, s.nbytes) for s in model.state_slots if s.lifetime == "episode")
        require(self.batch_isolation.episode_wipe == expected
                and len(self.batch_isolation.stream_wipes) == model.max_batch,
                "batch isolation proof disagrees with specialized model")
        for values, cls in ((self.sync_decisions, SyncLoweringDecision),
                            (self.projection_splits, ProjectionSplitLowering),
                            (self.attention_tiles, AttentionTilePlan),
                            (self.moe_dispatches, MoeDispatchDecision)):
            require(type(values) is tuple and all(type(x) is cls for x in values),
                    "invalid lowering decisions")
        cuda = self.backend == "cuda_cute"
        tpu = self.backend == "tpu_pallas"
        metal = self.backend in ("metal4_nax", "metal3_simdgroup")
        hip = self.backend == "rocm_hip"
        require((cuda or metal or tpu or hip) and (self.execution_plan is not None) == (metal or hip)
                and (self.cuda_launches is not None) == (self.cuda_storage is not None) == cuda
                and (self.tpu_plan is not None) == tpu, "wrong execution plan for backend")
        if hip:
            require(not (self.sync_decisions or self.projection_splits or self.attention_tiles
                         or self.moe_dispatches) and self.execution_plan == hip_deployment(self.physical_plan)[0],
                    "noncanonical HIP deployment")
        if metal or hip:
            require(type(self.execution_plan) is ExecutionPlan
                    and self.execution_plan.physical == self.physical_plan, "wrong deployment tape")
            spans = tuple(WipeSpan(s.name, 0, s.nbytes) for s in self.execution_plan.slots
                          if s.storage is StorageClass.EPISODE_RW)
            require(spans == expected, "episode allocations disagree with the batch isolation proof")
        witness = self.logical_storage_witness
        require(type(witness) is tuple and (not witness or metal), "invalid scratch witness")
        if metal:
            slots = self.execution_plan.slots
            arena = next((s for s in slots if s.name == "$scratch_arena"), None)
            require(bool(witness) == (arena is not None), "missing or unrelated scratch witness")
            seen = set()
            for row in witness:
                require(type(row) is tuple and len(row) == 4 and all(type(v) is int for v in row),
                        "invalid scratch witness entry")
                old, new, offset, size = row
                require(0 <= old < len(slots) - 1 + len(witness) and old not in seen
                        and new == arena.slot_id and 0 <= offset < offset + size <= arena.nbytes,
                        "invalid scratch relocation")
                seen.add(old)
        if cuda:
            require(isinstance(self.cuda_launches, MappingProxyType)
                    and tuple(self.cuda_launches) == tuple(o.op_id for o in self.physical_plan.model.ops)
                    and all(type(stages) is tuple and stages and all(type(k) is CudaLaunch
                            and type(k.policy) is LaunchPolicy for k in stages)
                            for stages in self.cuda_launches.values())
                    and self.cuda_storage == _cuda_deployment_storage(self.physical_plan), "wrong CUDA graph")
            launches = dict(self.cuda_launches)
            arch = next(iter(launches.values()))[0].arch
            policies = {name: stages[0].policy for name, stages in launches.items()}
            require(launches == cuda_launches(self.physical_plan, arch, self.physical_plan.model.max_verify_m,
                                              self.flash_splits, policies=policies),
                    "noncanonical CUDA launch")
            object.__setattr__(self, "cuda_launches", MappingProxyType(launches))
        if tpu:
            require(type(self.tpu_plan) is TpuExecutionPlan
                    and self.tpu_plan.portable == self.physical_plan, "wrong TPU plan")

    @property
    def hip_launches(self):
        return hip_deployment(self.physical_plan)[1] if self.backend == "rocm_hip" else None

    @property
    def flash_splits(self):
        return max((tile.kv_splits for tile in self.attention_tiles), default=16)


def _specialize_weights(model, overlay, backend):
    """Bind full-span conversions in both the weight pack and its readers."""
    require(not overlay.projection_splits, f"{backend} does not support projection splits")
    require(all(not r.prune_taus and r.renormalize for r in overlay.moe_routing),
            f"{backend} does not support pruning or unnormalized routing")
    allowed = {"barrier_device", "barrier_war"}
    if backend == "cuda_cute":
        allowed.add("pdl_overlap")
        batch = overlay.batch
        require(model.max_batch == 1, "cuda_cute replay supports single-stream homogeneous positions")
        if batch is not None:
            require(not batch.heterogeneous_pos,
                    "cuda_cute replay supports single-stream homogeneous positions")
            for parents in batch.parents_per_stream:
                require(parents == tuple(range(-1, len(parents) - 1)),
                        "cuda_cute replay supports causal chain parent trees only")
    require(all(edge.kind in allowed for edge in overlay.sync_contracts),
            f"unsupported {backend} synchronization contract")
    if not overlay.partitions:
        return model
    changed = {}
    weights = {w.name: w for pack in model.weight_packs for w in pack.weights}
    for part in overlay.partitions:
        require(len(part.spans) == 1, f"{backend} requires a uniform single-span partition")
        _, _, codec, dtype = part.spans[0]
        w = weights[part.weight_name]
        group = CODEC_REGISTRY[codec].group_size
        changed[w.name] = replace(w, codec=codec, group_size=group,
                                  scale_dtype="float16" if dtype == "fp16" else dtype)
    weights.update(changed)

    def specialize(op):
        if not any(name in changed for name in op.weights):
            return op
        codecs = {weights[name].codec for name in op.weights}
        require("codec" in dict(op.attrs) and len(codecs) == 1,
                f"{backend} requires a uniform codec on all weights of {op.op_id}")
        codec = codecs.pop()
        return replace(op, attrs=tuple((k, codec if k == "codec" else v) for k, v in op.attrs))

    return replace(model, weight_packs=tuple(replace(p, weights=tuple(weights[w.name] for w in p.weights))
                                             for p in model.weight_packs),
                   pre_ops=tuple(map(specialize, model.pre_ops)),
                   visits=tuple(replace(v, ops=tuple(map(specialize, v.ops))) for v in model.visits),
                   post_ops=tuple(map(specialize, model.post_ops)))


def _cuda_deployment_storage(physical):
    """Account for materialized results in addition to the portable graph's state.

    Built-in CUDA kernels write float pointers even for logical BF16 outputs.
    Dense splits also materialize a partial plane per split. Recurrent journals
    are already in the mutable storage manifest.
    """
    spans, clears, rcb = cuda_storage(physical)
    activations = []
    for op, choice in zip(physical.model.ops, physical.choices, strict=True):
        fp32 = (op.op in (OpKind.Linear, OpKind.GQAAttention, OpKind.SparseIndexerAttention,
                          OpKind.GroupedMoE, OpKind.CausalConv, OpKind.GatedDeltaNet)
                or op.op is OpKind.HyperConnection and dict(op.attrs)["mode"] != "init")
        for t in op.outputs:
            if op.op is OpKind.GatedDeltaNet and t is op.outputs[1]:
                continue
            size = 4 * prod(t.shape) if fp32 else _tensor_bytes(t)
            if op.op is OpKind.Linear and choice.split_k > 1:
                size *= 1 + choice.split_k
            activations.append((t.name, 0, size))
    return (*spans, *activations), clears, rcb


@_verification_scope
def lower_overlay_to_target(model, overlay, profile_or_hw, *, ctx=2048, registry=None) -> TargetLoweringReport:
    profile = resolve_profile(profile_or_hw)
    verify_deployment_overlay(model, overlay, profile, registry=registry)
    require(_positive(ctx) and ctx <= model.max_len, "context exceeds model bounds")
    backend = schedule_backend(profile)
    require(backend in ("tpu_pallas", "cuda_cute", "metal4_nax", "metal3_simdgroup", "rocm_hip"),
            "unsupported deployment backend")
    require(overlay.speculation is None, "speculation requires a target and draft pair")
    require(overlay.precision.weight_transform == "none", "unmaterialized weight transform")
    batch = overlay.batch
    width = batch.verify_width_per_stream if batch else model.max_verify_m
    if batch:
        model = _deployment_shape(model, batch.max_streams, width)
    if backend in ("tpu_pallas", "cuda_cute", "rocm_hip"):
        model = _specialize_weights(model, overlay, backend)
    rows = width * (batch.max_streams if batch else model.max_batch)
    nodes = {o.op_id: o for o in model.ops}
    weights = {w.name: w for p in model.weight_packs for w in p.weights}
    sync = tuple(lower_sync_edge(e, profile) for e in overlay.sync_contracts)
    projections = []
    for split in overlay.projection_splits:
        edge = next((e for e in overlay.sync_contracts if split.slices[-1][0] in e.producers), None)
        projections.append(lower_projection_split(
            model, split, concurrent_consumer=edge.consumers[0] if edge else None,
            est_bw_gbs=edge.est_bw_gbs if edge else 0.))
    tiles = tuple(AttentionTilePlan(t.tile_m if t.shared_kv_across_m else 1, t.kv_splits,
                                    t.sram_bytes, t.sram_alias_kv) for t in overlay.attention_tiles)
    dispatches = []
    parts = {p.weight_name: p.partition_weight_nbytes(weights[p.weight_name].shape)
             for p in overlay.partitions}
    for r in overlay.moe_routing:
        _, op = _route_pair(nodes, r)
        w = weights[op.weights[0]]
        total = sum(parts.get(k, weight_nbytes(weights[k])) for k in op.weights)
        load = estimate_unique_experts(r.experts, r.top_k, rows, expert_weight_bytes=ceil(total / r.experts),
                                       prune_survival=_prune_survival(r, width))
        dispatches.append(select_moe_dispatch_for_load(
            profile, weight_codec=w.codec, group_size=w.group_size, load=load))
    flash = max((t.kv_splits for t in tiles), default=16)
    physical = lower(model, profile, flash_splits=flash, registry=registry)
    choices = list(physical.choices)
    by_name = {op: i for i, op in enumerate(nodes)}
    for contract, tile in zip(overlay.attention_tiles, tiles):
        index = by_name[contract.op_id]
        m = ceil(tile.tile_m / 8) * 8 if profile.tpu else tile.tile_m
        choices[index] = replace(choices[index], tile_m=m, sram_stage=bool(tile.sram_bytes))
    for r, decision in zip(overlay.moe_routing, dispatches):
        index = by_name[_route_pair(nodes, r)[1].op_id]
        choices[index] = replace(choices[index], route_mode=decision.dispatch)
    if tuple(choices) != physical.choices:
        physical = lower(model, profile, tuple(choices), flash_splits=flash, registry=registry)
    proof = verify_plan(physical, profile, registry=registry)
    kwargs = {}
    memory = profile.knowledge.memory
    device = sum(weight_nbytes(w) for w in weights.values() if w.placement == "device")
    host = sum(weight_nbytes(w) for w in weights.values() if w.placement == "host_ram")
    if backend == "tpu_pallas":
        plan = lower_tpu_execution_plan(model, profile, physical.choices, registry=registry,
                                        policies=launch_policies(model, overlay))
        verify_tpu_execution_plan(plan, profile, registry=registry)
        require(host <= 9 * profile.tpu.host_ram_bytes // 10, "TPU host memory exceeded")
        device += proof.episode_slot_bytes + plan.scratch_bytes
        kwargs["tpu_plan"] = plan
    elif backend == "rocm_hip":
        require(schedule_arch(profile) == "gfx942" and profile.warp_size == 64
                and profile.max_threads >= 64, "HIP requires gfx942 Wave64")
        require(not (tiles or dispatches or sync or projections)
                and (not batch or batch.prefix_mode == "none" and not batch.heterogeneous_pos),
                "unsupported HIP deployment policy")
        tape, _ = hip_deployment(physical, profile)
        require(all(len(op.bindings) <= profile.max_bindings for e in tape.epochs for op in e.ops),
                "HIP argument limit exceeded")
        device = sum(s.nbytes for s in tape.slots)
        kwargs["execution_plan"] = tape
    elif backend == "cuda_cute":
        arch = schedule_arch(profile)
        launches = cuda_launches(physical, arch, width, flash, profile,
                                 policies=launch_policies(model, overlay))
        storage = _cuda_deployment_storage(physical)
        attn_scratch = max(
            (4 * rows * dict(op.attrs)["H"] * (dict(op.attrs)["HD"] + 2) * flash
             for op in model.ops if op.op in (OpKind.GQAAttention, OpKind.SparseIndexerAttention)),
            default=0,
        )
        device += sum(size for _, _, size in storage[0]) + attn_scratch
        require(not host or not memory.host_level() or host <= memory.host_level().full_hit_bytes,
                "CUDA host memory exceeded")
        kwargs.update(cuda_launches=MappingProxyType(launches), cuda_storage=storage)
    elif backend in ("metal4_nax", "metal3_simdgroup"):
        require(len({t.kv_splits for t in tiles}) <= 1, "Metal requires one shared flash split count")
        tape = _metal_tape(physical, overlay, width, rows, flash=flash, registry=registry,
                           cache_line_bytes=memory.cache_line_bytes)
        if not (overlay.sync_contracts or overlay.projection_splits) and registry is None:
            tape = tape.with_epochs(tape.epochs, schedule_dag_opt=True,
                                    cache_line_bytes=memory.cache_line_bytes)
        # The split-projection materializer identifies arguments by logical
        # slot name and requires offset zero throughout the bucket.
        if not overlay.projection_splits:
            compact = ScratchArenaPlanner.plan(tape, cache_line_bytes=memory.cache_line_bytes,
                                               verification={"registry": registry})
            # A stronger barrier can still violate a specifically requested WAR.
            if not sync or all(a.pre_barrier == b.pre_barrier
                               for a, b in zip(tape.epochs, compact.plan.epochs, strict=True)):
                tape = compact.plan
                kwargs["logical_storage_witness"] = logical_storage_witness(compact)
        scheduled = {op.op_id: epoch.pre_barrier for epoch in tape.epochs for op in epoch.ops}
        for edge, decision in zip(overlay.sync_contracts, sync, strict=True):
            if decision.barrier is not BarrierKind.NONE:
                require(all(scheduled.get(name) is decision.barrier for name in edge.consumers),
                        "requested synchronization disagrees with scheduled visibility")
        device = sum(s.nbytes for s in tape.slots)
        kwargs["execution_plan"] = tape
    require(device <= memory.main_level().full_hit_bytes, "deployment exceeds device memory")
    isolation = verify_batch_isolation(model, batch or BatchTopology(model.max_batch, width), registry=registry)
    return TargetLoweringReport(backend, physical, sync, isolation, tuple(projections),
                                tiles, tuple(dispatches), ctx=ctx, **kwargs)


@dataclass(frozen=True, slots=True)
class SpeculativeRoundReport:
    expected_accept_len: float
    target_ms: float
    draft_ms: float
    proposer_ms: float
    streams: int = 1

    def __post_init__(self):
        require(all(_finite(x) for x in (self.expected_accept_len, self.target_ms,
                                         self.draft_ms, self.proposer_ms))
                and self.target_ms > 0 and min(self.draft_ms, self.proposer_ms) >= 0
                and 1 <= self.expected_accept_len <= 16 and _positive(self.streams)
                and self.streams <= 16, "invalid speculative round")

    @property
    def wall_ms(self):
        return self.target_ms + self.draft_ms + self.proposer_ms

    @property
    def tok_per_s(self):
        return 1000 * self.streams * self.expected_accept_len / self.wall_ms


def simulate_speculative_round(pair, topology, profile_or_hw, *, ctx=2048,
                               overlay=None) -> SpeculativeRoundReport:
    """Price verification and serial proposal stages, including host tier costs."""
    verify_speculative_pair(pair)
    profile = resolve_profile(profile_or_hw)
    overlay = DeploymentOverlay() if overlay is None else overlay
    require(type(overlay) is DeploymentOverlay and type(topology) is SpeculationTopology
            and overlay.speculation in (None, topology), "conflicting speculation topology")
    overlay = replace(overlay, speculation=topology)
    verify_deployment_overlay(pair.target, overlay, profile)
    shared = {name for name, _ in pair.shared_weights}
    weights = {w.name: w for p in pair.target.weight_packs for w in p.weights}
    for part in overlay.partitions:
        if part.weight_name in shared:
            weight = weights[part.weight_name]
            require(len(part.spans) == 1 and part.spans[0][2:] == (weight.codec, weight.scale_dtype),
                    "partition changes a shared target and draft weight")
    require(topology.depth <= pair.max_draft_tokens, "draft depth exceeds pair bounds")
    pair.draft.contract.validate()
    streams = overlay.batch.max_streams if overlay.batch else pair.target.max_batch
    active = topology.expected_active_m or topology.max_verify_m

    def verify_cost(width):
        batch = overlay.batch
        if batch:
            parents = tuple(tree[:width] for tree in batch.parents_per_stream)
            batch = replace(batch, verify_width_per_stream=width, parents_per_stream=parents)
        tiles = tuple(replace(t, tile_m=min(t.tile_m, width)) for t in overlay.attention_tiles)
        active_overlay = replace(overlay, batch=batch, speculation=None, attention_tiles=tiles)
        return simulate_model(pair.target, profile, m=width, ctx=ctx,
                              overlay=active_overlay).wall_ms_per_round

    # Interpolate adjacent integer shapes instead of silently rounding E[M].
    lo, hi = int(active), ceil(active)
    # A prefix can be accepted only in rounds whose priced tree reaches it.
    # Check each survival probability, including depths present only in the
    # wider fraction of rounds. Missing parent tables imply a causal chain.
    trees = overlay.batch.parents_per_stream if overlay.batch else ()
    for tree in trees or (tuple(range(-1, hi - 1)),):
        depths = [0]
        for parent in tree[1:hi]:
            depths.append(depths[parent] + 1)
        shallow, deep = max(depths[:lo]), max(depths)
        survival = 1.
        for depth, rate in enumerate(topology.accept_rates_by_depth, 1):
            survival *= rate
            available = 1. if depth <= shallow else active - lo if depth <= deep else 0.
            require(survival <= available + 1e-12, "acceptance exceeds active tree depth")
    target = verify_cost(lo)
    if lo != hi:
        target += (active - lo) * (verify_cost(hi) - target)
    draft = 0.
    for tier in topology.tiers:
        if tier.kind == "neural":
            require(not tier.model_name or tier.model_name == pair.draft.name,
                    "neural tier does not match draft model")
            width = min(tier.max_width, max(1, ceil((active - 1) / topology.depth)))
            require(width <= pair.draft.max_verify_m, "draft width exceeds model bounds")
            proposal = DeploymentOverlay(batch=BatchTopology(streams, width))
            draft += topology.depth * simulate_model(pair.draft, profile, ctx=ctx, m=width,
                                                      overlay=proposal).wall_ms_per_round
    overhead = sum(t.latency_us for t in topology.tiers) / 1000
    return SpeculativeRoundReport(topology.expected_accept_len, target, draft, overhead, streams)


def _metal_tape(physical, overlay, width, rows, *, flash=16, cache_line_bytes=None, registry=None):
    """Build a symbolic Metal tape. Only a backend can supply executable sources."""
    model = physical.model
    batch = overlay.batch.max_streams if overlay.batch else model.max_batch
    require(rows == batch * width and 1 <= width <= model.max_verify_m, "invalid tape geometry")
    row_x_policy = GridPolicy.FIXED if batch > 1 else GridPolicy.BOUNDED_ACTIVE_M_X
    row_y_policy = GridPolicy.FIXED if batch > 1 else GridPolicy.BOUNDED_ACTIVE_M_Y
    nodes = {op.op_id: op for op in model.ops}
    order = {name: index for index, name in enumerate(nodes)}
    schedules = dict(zip(nodes, physical.choices, strict=True))
    parts = {p.weight_name: p for p in overlay.partitions}
    splits = {p.source_op: p for p in overlay.projection_splits}
    tiles = {t.op_id: t for t in overlay.attention_tiles}
    routes = {r.op_id: r for r in overlay.moe_routing}
    readouts = {op.inputs[0] for op in model.ops if op.op is OpKind.StochasticSelect}
    slots, ids, kernels, epochs = [], {}, [], []
    ro, temp, ctrl = StorageClass.WEIGHT_RO, StorageClass.SCRATCH_TEMP, StorageClass.CTRL_IO

    def allocate(name, storage, size):
        require(name not in ids, "duplicate Metal allocation")
        ids[name] = len(slots)
        slots.append(BufferSlot(len(slots), name, storage, size, wipe_on_exit=storage is not ro))
        return ids[name]

    rcb = allocate("$rcb", ctrl, 256)
    topology = allocate("$topology", ctrl, batch * _STREAM.size)
    for key in ("tokens", "ancestors", "position", "active_M"):
        ids[key] = topology
    weights = {w.name: w for pack in model.weight_packs for w in pack.weights}
    for w in weights.values():
        if not w.tied_to:
            size = parts[w.name].partition_weight_nbytes(w.shape) if w.name in parts else weight_nbytes(w)
            allocate(w.name, ro, size)
    for w in weights.values():
        if w.tied_to:
            ids[w.name] = ids[w.tied_to]
    for state in model.state_slots:
        allocate(state.name, StorageClass.EPISODE_RW if state.lifetime == "episode" else temp, state.nbytes)
    output = model.ops[-1].outputs[0]
    out = allocate(output.name, ctrl, _tensor_bytes(output))
    tensors = {t.name: t for op in model.ops for t in op.outputs}
    # Draft features carry every stream of the hidden bus. The normalization
    # consumer preserves its shape and dtype, including specialized B and M.
    feature_bytes = max((_tensor_bytes(op.outputs[0]) for op in model.ops
                         if op.op is OpKind.RMSNorm and "features" in op.inputs), default=0)
    for op in model.ops:
        for key in op.inputs:
            if key not in tensors and key not in ids:
                size = feature_bytes if key == "features" and feature_bytes else rows * model.d_model * 4
                allocate(key, ctrl, size)

    groups, fused, barriers, counters = {}, {}, {}, {}
    slab_bytes = 0
    for edge in overlay.sync_contracts:
        names = edge.producers + edge.consumers
        if edge.kind in ("sram_chain", "ltw_continuation"):
            require(not set(names).intersection(fused.keys() | splits.keys() | tiles.keys())
                    and all(n in nodes and nodes[n].op is not OpKind.TreeVerifyCommit for n in names)
                    and all(order[b] == order[a] + 1 for a, b in zip(names, names[1:])),
                    "incompatible fused stages")
            fused.update(dict.fromkeys(names, edge))
            if edge.kind == "ltw_continuation":
                length = rows * edge.n_winners * 128
                counters[edge.edge_id] = slab_bytes, length
                slab_bytes += length
        elif edge.kind == "concurrent_region":
            require(not set(names).intersection(groups), "overlapping concurrent regions")
            groups.update(dict.fromkeys(names, names))
        else:
            kind = {"barrier_device": BarrierKind.DEVICE_RAW, "barrier_war": BarrierKind.EXEC_WAR,
                    "pdl_overlap": BarrierKind.PDL_OVERLAP}[edge.kind]
            barriers.update(dict.fromkeys(edge.consumers, kind))
    require(not fused.keys() & (groups.keys() | barriers.keys()), "conflicting fused stage")
    if groups:
        sources = {label: source for source, split in splits.items() for label, _, _ in split.slices}
        siblings = tuple(tuple(sources.get(name, name) for name in group)
                         for group in dict.fromkeys(groups.values()))
        verify_sibling_state_order(model, siblings, delayed=True)
    slab = -1
    if counters:
        slab = allocate("$ltw", StorageClass.LTW_SLAB, slab_bytes)
        clear = FillNode("$clear", slab, 0, slab_bytes)
        epochs.append(EpochStep(0, False, BarrierKind.NONE, (), (clear,)))

    ready = set(ids.values()) - {out}
    pending = {}

    def launch(name, stages, reads, writes, *, grid=(rows, 1, 1), policy=row_x_policy,
               sram=0, detail=None):
        # Delay a sibling until every launch in its region is ready. Check
        # actual slot reads before making any sibling's outputs available.
        for key in writes:
            if key not in ids:
                allocate(key, temp, _tensor_bytes(tensors[key]))
        bindings = []
        for keys, mode in ((("$topology", *reads), AccessMode.READ), (writes, AccessMode.WRITE)):
            for slot in dict.fromkeys(ids[key] for key in keys):
                bindings.append(BufferBinding(len(bindings), slot, 0, mode))
        if name in counters:
            offset, length = counters[name]
            bindings.append(BufferBinding(len(bindings), slab, offset, AccessMode.ATOMIC_ADD, length))
        signature = tuple((op.op.value, op.attrs, schedules[op.op_id], routes.get(op.op_id),
                           tuple((t.shape, t.dtype) for t in op.outputs),
                           tuple((weights[w].shape, parts.get(w) or weights[w].codec)
                                 for w in op.weights)) for op in stages)
        source = repr((signature, overlay.precision, width, batch, overlay.batch, detail))
        kernels.append(KernelArtifactRef(name, f"stage_{len(kernels)}", source))
        threads = (32 * schedules[stages[0].op_id].simdgroups, 1, 1)
        barrier = barriers.get(name, BarrierKind.NONE)
        if rows > 8 and policy in (GridPolicy.BOUNDED_ACTIVE_M_X, GridPolicy.BOUNDED_ACTIVE_M_Y):
            # The legacy scalar cannot certify coverage for more than eight rows.
            policy = GridPolicy.FIXED
        pending[name] = LaunchNode(name, name, grid, threads, sram, tuple(bindings),
                                   pdl_overlap=barrier is BarrierKind.PDL_OVERLAP, grid_policy=policy)
        group = groups.get(name, (name,))
        if not all(key in pending for key in group):
            return
        launches = tuple(pending.pop(key) for key in group)
        require(all(b.slot_id in ready for op in launches for b in op.bindings
                    if b.access is AccessMode.READ), "Metal read before producer or concurrent dependency")
        ready.update(b.slot_id for op in launches for b in op.bindings if b.access is AccessMode.WRITE)
        epochs.append(EpochStep(len(epochs), len(group) > 1, barrier, (), launches))

    for op in model.ops:
        name = op.op_id
        reads = op.inputs + op.weights + op.state_reads
        writes = tuple(t.name for t in op.outputs) + op.state_writes
        if op.op is OpKind.TreeVerifyCommit:
            launch(name, (op,), op.inputs[:5], (output.name,), grid=(batch, 1, 1), policy=GridPolicy.FIXED)
            for binding in derive_commit_bindings(model, registry=registry):
                launch(name + "." + binding.slot, (op,), (output.name, *binding.values, binding.slot),
                       (binding.slot,), grid=(batch, 1, 1), policy=GridPolicy.FIXED, detail=binding)
        elif name in fused:
            edge = fused[name]
            chain = edge.producers + edge.consumers
            if name != chain[0]:
                continue
            stages = tuple(nodes[key] for key in chain)
            internal = {t.name for stage in stages for t in stage.outputs}
            external = {key for node in model.ops if node.op_id not in chain for key in node.inputs}
            reads = tuple(key for stage in stages for key in stage.inputs + stage.weights + stage.state_reads
                          if key not in internal)
            writes = tuple(t.name for stage in stages for t in stage.outputs
                           if t.name in external or stage is stages[-1])
            writes += tuple(key for stage in stages for key in stage.state_writes)
            if edge.kind == "sram_chain":
                launch(edge.edge_id, stages, reads, writes, grid=(1, 1, 1),
                       policy=GridPolicy.FIXED, sram=edge.state_bytes, detail=edge)
            else:
                workspace = "$coherent." + edge.edge_id
                allocate(workspace, temp, edge.state_bytes)
                launch(edge.edge_id, stages, reads, (*writes, workspace), policy=GridPolicy.FIXED,
                       grid=(edge.fan_in, rows, edge.n_winners), detail=edge)
        elif name in splits:
            for (label, start, size), (_, targets) in zip(splits[name].slices, _slice_outputs(op, splits[name])):
                launch(label, (op,), reads, targets, grid=(ceil(size / schedules[name].tile_n), rows, 1),
                       policy=row_y_policy, detail=(start, size))
        elif name in tiles or (name in groups and op.op is OpKind.GQAAttention):
            tile = tiles.get(name)
            n = tile.kv_splits if tile else flash
            tile_m = tile.tile_m if tile and tile.shared_kv_across_m else 1
            gate = op.inputs[-1:] if dict(op.attrs).get("o_gate") and op.op is OpKind.GQAAttention else ()
            partial = "$partials." + name
            attrs = dict(op.attrs)
            allocate(partial, temp, rows * n * attrs["H"] * (attrs["HD"] + 2) * 4)
            launch(name, (op,), tuple(k for k in reads if k not in gate), (partial,),
                   grid=(n, batch * ceil(width / tile_m), attrs["KV"]), policy=GridPolicy.FLASH_SPLITS_X,
                   sram=tile.sram_bytes if tile else 0, detail=("attention_core", tile))
            launch(name + ".merge", (op,), (partial, *gate), writes,
                   policy=row_x_policy, detail=("attention_merge", tile))
        else:
            policy = row_x_policy
            grid = (rows, 1, 1)
            if op.op is OpKind.Linear:
                grid = (ceil(sum(dict(op.attrs)["segments"]) / schedules[name].tile_n), rows, 1)
                policy = row_y_policy
            if op.op is OpKind.StochasticSelect or readouts.intersection(writes):
                policy = GridPolicy.FIXED
            launch(name, (op,), reads, writes, grid=grid, policy=policy)
    require(not pending and out in ready, "incomplete Metal tape")
    bucket = 1 if rows == 1 else 4 if rows <= 4 else 8
    return build_execution_plan(bucket, slots, epochs, kernels, rcb_slot=rcb, out_slot=out,
                                ltw_slab_slot=slab, physical=physical, cache_line_bytes=cache_line_bytes,
                                registry=registry)
