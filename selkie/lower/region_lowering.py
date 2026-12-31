"""Offline backend negotiation and checked linking of physical region dispatches."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, field, replace
from hashlib import sha256
from math import isfinite, prod
from types import MappingProxyType
from typing import Literal, Protocol

from ..contracts import OrderPolicy, WorkDomain, require
from ..dsl import DeploymentOverlay, ExecutionMode, _tensor_bytes
from ..ir import AccessMode
from ..model_sim import resolve_profile, weight_nbytes
from ..ops import OpKind
from ..schedule import schedule_arch, schedule_backend
from ..target import cuda_resource_arch
from .decode_work import AttentionWork, decoder_operand_bytes, region_io_floor
from .execution_ir import (
    BarrierKind, BufferBinding, BufferSlot, CudaResources, EpochStep, GridPolicy,
    KernelArtifactRef, LaunchNode, MAX_DATA_BINDINGS, StorageClass, expand_binding_effects,
)
from .execution_plan import ExecutionPlan, build_execution_plan, verify_execution_plan
from .fusion import FusedOp, verify_fused_graph
from .fusion_cost import KernelFootprint, estimate_kernel_body_us, load_fusion_cost_profile
from .io_floor import IOAccounting, account_io, dram_cut_fast_memory_bytes
from .prefusion import _hash


@dataclass(frozen=True, slots=True)
class BackendCapability:
    backend: str
    arch: str
    pattern: str
    emitter_key: str
    abi_version: int
    dtypes: tuple[str, ...]
    layouts: tuple[str, ...]
    codecs: tuple[str, ...]
    orders: tuple[OrderPolicy, ...]
    sync_kinds: tuple[BarrierKind, ...]
    max_bindings: int
    local_memory_limit: int
    shape_guard_key: str
    supports_dynamic_m: bool


@dataclass(frozen=True, slots=True)
class WorkProvenance:
    source_op_ids: tuple[str, ...]
    logical_shape: tuple[int, ...]
    issued_shape: tuple[int, ...]
    logical_flops: int
    issued_flops: int
    materialized_edges: tuple[str, ...]
    certificate_id: str | None = None
    io_accounting: IOAccounting | None = None
    work_domain: WorkDomain | None = None


@dataclass(frozen=True, slots=True)
class RegionLowering:
    region_id: str
    member_ids: tuple[str, ...]
    backend: str
    arch: str
    kind: Literal["native", "generated", "decomposed"]
    emitter_keys: tuple[str, ...]
    artifacts: tuple[KernelArtifactRef, ...]
    epochs: tuple[EpochStep, ...]
    scratch: tuple[BufferSlot, ...]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    layout_contract: tuple[tuple[str, str], ...]
    order: OrderPolicy
    footprints: tuple[KernelFootprint, ...]
    estimated_us: float
    fallback_reason: str | None
    work: WorkProvenance | None = None

    @property
    def dispatches(self):
        return sum(isinstance(op, LaunchNode) for e in self.epochs for op in e.ops)

    @property
    def delta_fuse(self):
        """Dispatch reduction relative to one issue per member, with no fallback credit."""
        if self.kind == "decomposed":
            return 0.0
        return float(max(0, len(self.member_ids) - self.dispatches))


@dataclass(frozen=True, slots=True)
class Dispatch:
    """One concrete entry and its ordered pointer ABI. Writes follow reads."""
    entry_name: str
    source: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    grid: tuple[int, int, int]
    threads: tuple[int, int, int]
    local_bytes: int = 0
    native: object = None
    workspace: tuple[tuple[str, int], ...] = ()
    tile: tuple[int, int, int] | None = None
    reduction_flops: int = 0
    attention: AttentionWork = field(default=AttentionWork(), kw_only=True)
    uses_matrix: bool = field(default=True, kw_only=True)

    @property
    def source_key(self):
        if isinstance(self.native, KernelArtifactRef):
            return self.native.source_key
        return sha256(repr((self.entry_name, self.source, self.grid, self.threads, self.local_bytes,
                            self.reads, self.writes, self.native, self.tile, self.reduction_flops,
                            self.attention, self.uses_matrix)).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class HipLaunch(Dispatch):
    arch: str = "gfx942"

    @property
    def wave_size(self):
        return self.threads[0]


@dataclass(frozen=True, slots=True)
class CoverageReport:
    source_op_ids: tuple[str, ...]
    covered_op_ids: tuple[str, ...]
    unresolved_artifacts: tuple[str, ...]

    @property
    def percent(self):
        return 100 * len(self.covered_op_ids) / len(self.source_op_ids) if self.source_op_ids else 0.


@dataclass(frozen=True, slots=True)
class ExecutableResult:
    execution_plan: ExecutionPlan
    regions: tuple[RegionLowering, ...]
    artifacts: Mapping[str, Dispatch]
    coverage: CoverageReport
    source_digest: bytes
    native_payload: object = None

    @property
    def plan(self):
        return self.execution_plan


class BackendAdapter(Protocol):
    backend: str

    def realize(self, graph, profile, overlay) -> ExecutableResult: ...


def source_digest(graph, overlay):
    return _hash("executable-v1", graph.model, graph.ops, graph.ar_inplace, graph.pack_state_slabs,
                 graph.state_groups, graph.commit_bindings, graph.prefusion_digest, graph.observations, overlay)


def realize_graph(graph, adapter: BackendAdapter, *, profile, overlay=None,
                  contract=None, workload=None) -> ExecutableResult:
    verify_fused_graph(graph, proof_carrying=True)
    profile = resolve_profile(profile)
    require(schedule_backend(profile) == adapter.backend, "backend/profile mismatch")
    overlay = overlay or graph.overlay or DeploymentOverlay()
    require(graph.overlay is None or overlay == graph.overlay, "changed deployment overlay")
    model = graph.model
    for scope in (contract, overlay.observable_contract):
        if scope is not None:
            require(scope.n <= model.max_verify_m and scope.streams <= model.max_batch
                    and scope.prefix + scope.n <= model.max_len
                    and scope.mode in (ExecutionMode.DECODE_STEP, ExecutionMode.SPECULATIVE_VERIFY_TREE),
                    "unsupported executable observation domain")
    if workload is not None:
        require(workload.active_m <= model.max_verify_m and workload.batch <= model.max_batch
                and workload.streams <= model.max_batch and workload.context <= model.max_len
                and workload.phase in ("decode", "decode_step", "speculative_verify_tree"),
                "unsupported executable workload")
    digest = source_digest(graph, overlay)
    result = adapter.realize(graph, profile, overlay)
    tape = result.execution_plan
    require(result.source_digest == digest and (tape.physical is None or tape.physical.model == model),
            "stale executable source or partition")
    verify_execution_plan(tape, profile=profile, cache_line_bytes=profile.knowledge.memory.cache_line_bytes)
    expected = tuple(o.op_id for o in graph.model.ops)
    actual = tuple(i for r in result.regions for i in r.member_ids)
    require(expected and Counter(actual) == Counter(expected) and len(set(expected)) == len(actual),
            "incomplete or duplicate source coverage")
    require(len(result.regions) == len(graph.ops), "missing region")
    for logical, physical in zip(graph.ops, result.regions):
        require(physical.region_id == logical.fused_id
                and physical.member_ids == tuple(o.op_id for o in logical.ops)
                and physical.inputs == logical.inputs
                and physical.outputs == tuple(t.name for t in logical.outputs)
                and physical.order == logical.order, "changed region boundary or effect order")
    launches = {op.op_id: op for e in tape.epochs for op in e.ops if isinstance(op, LaunchNode)}
    issued = [op for r in result.regions for e in r.epochs for op in e.ops if isinstance(op, LaunchNode)]
    require(Counter(op.op_id for op in issued) == Counter(launches.keys())
            and all(launches[op.op_id] == op for op in issued), "unowned physical dispatch")
    refs = {k.kernel_id: k for k in tape.kernels}
    slots = {s.name: s.slot_id for s in tape.slots}
    if tape.physical:
        for pack in tape.physical.model.weight_packs:
            for w in pack.weights:
                if w.tied_to and w.tied_to in slots:
                    slots[w.name] = slots[w.tied_to]
    for region in result.regions:
        require(region.artifacts == tuple(refs[op.kernel_id] for e in region.epochs for op in e.ops
                                          if isinstance(op, LaunchNode)), "changed region artifacts")
    for op in issued:
        k = refs[op.kernel_id]
        artifact = result.artifacts.get(k.source_key)
        require(artifact and artifact.source_key == k.source_key and artifact.entry_name == k.entry_name
                and k.entry_name + "(" in artifact.source and artifact.threads == op.threads
                and len(op.bindings) == len(artifact.reads) + len(artifact.writes)
                and op.bindings, f"unresolved artifact or ABI: {k.kernel_id}")
        if k.msl_source:
            require(k.msl_source == artifact.source and artifact.native == k, "unlinked Metal source")
        else:
            names = artifact.reads + artifact.writes
            require(artifact.grid == op.grid and all(
                b.arg_index == i and slots.get(names[i]) == b.slot_id and b.byte_offset == 0
                and b.access is (AccessMode.READ if i < len(artifact.reads) else AccessMode.WRITE)
                for i, b in enumerate(op.bindings)), "changed dispatch ABI")
    require(all(r.dispatches and r.backend == adapter.backend and r.arch == schedule_arch(profile)
                for r in result.regions), "empty or mistargeted region")
    return replace(result, coverage=CoverageReport(expected, actual, ()))


def _footprint(op, slots, flops, dispatch, *, lookup_bytes=0, commit_rows=None,
               binding_extents: Mapping[tuple[str, int], int] | None = None):
    read = write = 0
    for b in op.bindings:
        slot = slots[b.slot_id]
        extent = None
        if binding_extents and not (b.nbytes or b.spans):
            extent = binding_extents.get((op.op_id, b.arg_index))
        if extent is None:
            effects = expand_binding_effects(slot, b)
        else:
            require(0 <= b.byte_offset < slot.nbytes and extent >= 0, "invalid pricing extent")
            effects = ((b.byte_offset, min(slot.nbytes, b.byte_offset + extent), b.access, None),)
        for lo, hi, mode, _ in effects:
            size = hi - lo
            if lookup_bytes and slot.storage is StorageClass.WEIGHT_RO:
                size = min(size, lookup_bytes)
            if commit_rows and slot.storage is StorageClass.EPISODE_RW and mode is AccessMode.WRITE:
                rows, capacity = commit_rows
                size = min(size, (size if extent is not None else slot.nbytes) * rows // capacity)
            if mode is not AccessMode.WRITE:
                read += size
            if mode is not AccessMode.READ:
                write += size
    matrix = bool(flops) and dispatch.uses_matrix
    return KernelFootprint(prod(op.grid), prod(op.threads), dispatch.local_bytes, 0,
                           read, write, 0, flops + dispatch.reduction_flops, matrix, name=op.kernel_id)


def _work(region, weights, dispatch, max_len):
    """Static launch bounds. Use full history when no runtime position is known."""
    shape = region.outputs[0].shape if region.outputs else ()
    issued_shape = shape
    logical = issued = 0
    for o in region.ops:
        if o.op is OpKind.Linear and o.weights:
            k = weights[o.weights[0]].shape[-1]
            for t in o.outputs:
                m, n = prod(t.shape[:-1]), t.shape[-1]
                logical += 2*m*n*k
                if dispatch.tile:
                    m, n, padded_k = (x + -x % tile for x, tile in zip((m, n, k), dispatch.tile))
                    if t == region.outputs[0]:
                        issued_shape = (1, m, n)
                else:
                    padded_k = k
                issued += 2*m*n*padded_k
        elif o.op is OpKind.GQAAttention:
            attrs = dict(o.attrs)
            span = min(max_len, attrs["window"] or max_len)
            terms = prod(o.outputs[0].shape) * span
            logical += 4 * terms
            issued += dispatch.attention.issued_flops(terms, attrs["HD"])
    return shape, issued_shape, logical, issued


def region_record(region, profile, slots, epochs, refs, keys, kind, reason=None, *,
                  weights, artifacts, max_len, materialized=(), layout="row_major", children=(),
                  operand_bytes: Mapping[str, int] | None = None,
                  binding_extents: Mapping[tuple[str, int], int] | None = None):
    launches = tuple(op for e in epochs for op in e.ops if isinstance(op, LaunchNode))
    require(launches, f"empty realization: {region.fused_id}")
    outputs = tuple(t.name for t in region.outputs)
    members = tuple(o.op_id for o in region.ops)
    dispatches = tuple(artifacts[refs[op.kernel_id].source_key] for op in launches)
    shape, issued_shape, logical, issued = _work(region, weights, dispatches[0], max_len)
    if children:
        # Preserve physical operand traffic, local memory and issue counts of
        # every leaf, including edges that the proposed fusion would remove.
        fps = tuple(fp for child in children for fp in child.footprints)
        cost = sum(child.estimated_us for child in children)
        issued_shape = next((c.work.issued_shape for c in children if c.outputs and
                             c.outputs[0] == outputs[0]), shape) if outputs else ()
    else:
        lookup = _tensor_bytes(region.outputs[0]) if region.ops[0].op is OpKind.EmbeddingLookup else 0
        commit = region.ops[0].op is OpKind.TreeVerifyCommit
        fps = tuple(_footprint(op, slots, issued if i == 0 else 0, dispatches[i],
                               binding_extents=binding_extents,
                               lookup_bytes=lookup, commit_rows=(shape[-1], max_len) if commit else None)
                    for i, op in enumerate(launches))
        prices = load_fusion_cost_profile(profile)
        cost = sum(prices.issue_us + estimate_kernel_body_us(fp, prices) for fp in fps)
        require(isfinite(cost), "infeasible kernel resource footprint")
    used = {b.slot_id for op in launches for b in op.bindings}
    scratch = tuple(slots[i] for i in sorted(used) if slots[i].storage is StorageClass.SCRATCH_TEMP)
    fast = dram_cut_fast_memory_bytes(profile)
    if operand_bytes is None:
        operand_bytes = {s.name: s.nbytes for s in slots}
    floor = region_io_floor(region, weights, operand_bytes, max_len, fast)
    # Region-local estimates cannot prove DRAM residency across launches.
    io = account_io(floor, fast_memory_bytes=fast, comparable=False,
                    materialized_read_bytes=sum(fp.dram_read_bytes for fp in fps),
                    materialized_write_bytes=sum(fp.dram_write_bytes for fp in fps))
    domain = None
    first = region.ops[0]
    if len(region.ops) == 1 and first.op is OpKind.Linear and len(outputs) == 1 and first.weights:
        domain = WorkDomain(prod(shape), prod(issued_shape), prod(issued_shape), 0, 0,
                            weights[first.weights[0]].shape[-1], region.order is OrderPolicy.EXACT)
    work = WorkProvenance(members, shape, issued_shape, logical, sum(fp.flops for fp in fps),
                          tuple(materialized), io_accounting=io, work_domain=domain)
    return RegionLowering(region.fused_id, members, schedule_backend(profile), schedule_arch(profile),
                          kind, keys, tuple(refs[op.kernel_id] for op in launches), epochs, scratch,
                          region.inputs, outputs, tuple((n, layout) for n in region.inputs + outputs),
                          region.order, fps, cost, reason, work)


def _leaf(op, index):
    return FusedOp(op.op_id, "op:" + op.op.value, (index,), (op,), op.inputs, op.outputs,
                   op.weights, op.state_reads, op.state_writes, order=op.order)


class TapeBuilder:
    """Build only materialized SSA edges, preserving duplicate operand positions."""
    def __init__(self, physical, profile):
        self.physical, self.profile = physical, profile
        model = physical.model
        self.slots, self.ids, self.epochs, self.refs, self.artifacts = [], {}, [], {}, {}
        self.tensors = {t.name: t for o in model.ops for t in o.outputs}
        self.weights = {w.name: w for p in model.weight_packs for w in p.weights}
        self.output = model.ops[-1].outputs[0].name
        self.add("$rcb", StorageClass.CTRL_IO, 256)
        for name in ("tokens", "ancestors", "position", "active_M"):
            self.add(name, StorageClass.CTRL_IO, 4 * model.max_batch * model.max_verify_m)
        for name, w in self.weights.items():
            if not w.tied_to:
                self.add(name, StorageClass.WEIGHT_RO, weight_nbytes(w))
        for name, w in self.weights.items():
            if w.tied_to:
                self.ids[name] = self.ids[w.tied_to]
        for s in model.state_slots:
            self.add(s.name, StorageClass.EPISODE_RW if s.lifetime == "episode"
                     else StorageClass.SCRATCH_TEMP, s.nbytes)

    def add(self, name, storage, size):
        require(name not in self.ids, f"duplicate allocation {name}")
        self.ids[name] = i = len(self.slots)
        self.slots.append(BufferSlot(i, name, storage, size, wipe_on_exit=storage is not StorageClass.WEIGHT_RO))

    def issue(self, name, d):
        for key, size in d.workspace:
            self.add(key, StorageClass.SCRATCH_TEMP, size)
        require(all(key in self.ids for key in d.reads), f"unbound input for {name}")
        for key in d.writes:
            if key not in self.ids:
                self.add(key, StorageClass.CTRL_IO if key == self.output else StorageClass.SCRATCH_TEMP,
                         _tensor_bytes(self.tensors[key]))
        args = tuple(BufferBinding(i, self.ids[key], 0, AccessMode.READ if i < len(d.reads)
                                   else AccessMode.WRITE) for i, key in enumerate(d.reads + d.writes))
        arch = cuda_resource_arch(self.profile)
        cuda = CudaResources(arch, d.local_bytes, 0) if arch else None
        ref = KernelArtifactRef(name, d.entry_name, d.source_key, support_icb=False,
                                required_threads=d.threads, max_buffers=len(args), cuda=cuda)
        self.refs[name] = ref
        self.artifacts[ref.source_key] = d
        launch = LaunchNode(name, name, d.grid, d.threads, 0, args, uses_rcb=False, grid_policy=GridPolicy.FIXED)
        self.epochs.append(EpochStep(len(self.epochs), False, BarrierKind.NONE, (), (launch,)))

    def finish(self):
        m = self.physical.model.max_verify_m
        return build_execution_plan(1 if m == 1 else 4 if m <= 4 else 8, self.slots, self.epochs,
                                    self.refs.values(), rcb_slot=0, out_slot=self.ids[self.output],
                                    physical=self.physical, profile=self.profile, force_direct=True)


_LEAVES = ("EmbeddingLookup", "RMSNorm", "Linear", "PositionalEncode", "KVQuantCommit",
           "GQAAttention", "ElementwiseAct", "StochasticSelect", "TreeVerifyCommit")


def capabilities_for(profile, composites, native=()):
    """The generated decoder ABI is bounded, single-stream, contiguous BF16."""
    return tuple(BackendCapability(
        schedule_backend(profile), schedule_arch(profile), pattern,
        ("native:" if pattern in native else "generated:") + pattern, 1,
        ("bf16", "i32"), ("row_major",), ("bf16",), (OrderPolicy.ORDERED,),
        (BarrierKind.NONE, BarrierKind.DEVICE_RAW), 30 if profile.tpu else min(30, profile.max_bindings),
        min(profile.shared_bytes, profile.tpu.mosaic_limit_bytes) if profile.tpu else profile.shared_bytes,
        "decoder", True) for pattern in (*("op:" + name for name in _LEAVES), *composites))


class RegionContext(TapeBuilder):
    def __init__(self, report, profile, emit):
        super().__init__(report.physical_plan, profile)
        self.report, self.emit = report, emit
        self.operand_bytes = decoder_operand_bytes(self.physical.model)

    def fork(self):
        trial = copy(self)
        trial.slots, trial.ids = self.slots.copy(), self.ids.copy()
        trial.epochs, trial.refs = self.epochs.copy(), self.refs.copy()
        trial.artifacts = self.artifacts.copy()
        return trial

    def adopt(self, trial):
        self.slots, self.ids = trial.slots, trial.ids
        self.epochs, self.refs, self.artifacts = trial.epochs, trial.refs, trial.artifacts

    def matches(self, region, cap):
        model = self.physical.model
        return (cap.backend == self.report.backend and cap.arch == schedule_arch(self.profile)
                and cap.abi_version == 1 and cap.pattern == region.pattern
                and cap.emitter_key in ("native:" + region.pattern, "generated:" + region.pattern)
                and cap.shape_guard_key == "decoder" and model.max_batch == 1
                and model.max_verify_m in (1, 4, 8) and (model.max_verify_m == 1 or cap.supports_dynamic_m)
                and "row_major" in cap.layouts and region.order in cap.orders
                and all(self.tensors[n].dtype in cap.dtypes for n in region.inputs if n in self.tensors)
                and all(o.order in cap.orders and all(t.dtype in cap.dtypes for t in o.outputs)
                        and all(self.weights[w].codec in cap.codecs and self.weights[w].placement == "device"
                                for w in o.weights) for o in region.ops)
                and {BarrierKind.NONE, BarrierKind.DEVICE_RAW} <= set(cap.sync_kinds))


def resolve_region(region, context, capabilities) -> RegionLowering:
    if len(region.ops) > 1 and any(context.matches(region, c) for c in capabilities):
        # Compare complete linked launches on isolated tapes, including casts,
        # split reductions and intermediate traffic on the fallback path.
        trial = context.fork()
        fused = _resolve(region, trial, capabilities)
        if fused.kind != "decomposed":
            leaves = tuple(c for c in capabilities if c.pattern.startswith("op:"))
            baseline = context.fork()
            separate = _resolve(region, baseline, leaves)
            if separate.estimated_us <= fused.estimated_us:
                context.adopt(baseline)
                return replace(separate, fallback_reason="separate dispatches cost less or tie")
        context.adopt(trial)
        return fused
    return _resolve(region, context, capabilities)


def _resolve(region, context, capabilities):
    start = len(context.epochs)
    keys, children, reason = (), (), None
    candidates = sorted((c for c in capabilities if context.matches(region, c)),
                        key=lambda c: not c.emitter_key.startswith("native:"))
    for c in candidates:
        stages = context.emit(region, context, c)
        if not stages or any(len(d.reads + d.writes) > c.max_bindings or d.local_bytes > c.local_memory_limit
                             or prod(d.threads) > context.profile.max_threads for d in stages):
            continue
        produced = {k for d in stages for k in d.writes}
        consumed = {k for d in stages for k in d.reads}
        require(set(region.inputs + region.weights + region.state_reads) <= consumed,
                f"missing live input for {region.fused_id}")
        require({t.name for t in region.outputs}.union(region.state_writes) <= produced,
                f"missing live output for {region.fused_id}")
        for i, d in enumerate(stages):
            context.issue(region.fused_id if not i else f"{region.fused_id}.{i}", d)
        kind = "native" if c.emitter_key.startswith("native:") else "generated"
        keys = tuple(d.entry_name for d in stages)
        break
    else:
        if len(region.ops) == 1:
            op, = region.ops
            if region.pattern == "op:" + op.op.value:
                raise ValueError(f"unsupported leaf {op.op_id}: {region.pattern}")
        children = tuple(resolve_region(_leaf(o, i), context, capabilities)
                         for o, i in zip(region.ops, region.member_indices, strict=True))
        keys = tuple(k for r in children for k in r.emitter_keys)
        kind, reason = "decomposed", "no compatible composite emitter"
    edges = tuple(t.name for o in region.ops for t in o.outputs if t.name in context.ids)
    return region_record(region, context.profile, context.slots, tuple(context.epochs[start:]),
                         context.refs, keys, kind, reason, weights=context.weights, materialized=edges,
                         artifacts=context.artifacts, max_len=context.physical.model.max_len, children=children,
                         operand_bytes=context.operand_bytes)


def emit_graph(graph, report, profile, emit, capabilities, native_payload, overlay):
    require(graph.model == report.physical_plan.model, "realization requires a specialized graph")
    context = RegionContext(report, profile, emit)
    regions = tuple(resolve_region(region, context, capabilities) for region in graph.ops)
    plan = context.finish()
    require(sum(s.nbytes for s in plan.slots) <= profile.knowledge.memory.main_level().full_hit_bytes,
            "realized deployment exceeds device memory")
    regions = tuple(replace(r, epochs=tuple(plan.epochs[e.epoch_id] for e in r.epochs)) for r in regions)
    return ExecutableResult(plan, regions, MappingProxyType(context.artifacts),
                            CoverageReport((), (), ()), source_digest(graph, overlay),
                            native_payload)


def decoder_guard(model, op):
    """Only admit semantics implemented by the bounded BF16 decoder kernels."""
    a = dict(op.attrs)
    kind = op.op
    if any(t.layout != "row_major" or t.strides != tuple(prod(t.shape[i+1:]) for i in range(len(t.shape)))
           or t.dtype != ("i32" if kind in (OpKind.StochasticSelect, OpKind.TreeVerifyCommit) else "bf16")
           for t in op.outputs):
        return False
    if kind is OpKind.RMSNorm:
        return (len(op.weights) == 1 and not a["per_head"] and not a["rot128"] and not a["group_size"]
                and a["gate"] == "none" and not a["scale_offset"] and not a["defer_peak"]
                and a["dim"] == op.outputs[0].shape[-1])
    if kind is OpKind.Linear:
        return (len(op.outputs) == len(op.weights) == 1 and a["codec"] == "bf16"
                and not (a["rot128"] or a["softcap"] or a["bias"])
                and a["segments"] == (op.outputs[0].shape[-1],))
    if kind is OpKind.PositionalEncode:
        return (a["mode"] == "rope" and a["q_scale"] == 1 and isinstance(a["scaling"], tuple)
                and a["head_dim"] == a["rotary_dim"] and a["head_dim"] % 2 == 0)
    if kind is OpKind.GQAAttention:
        return (a["kv_codec"] == "bf16" and a["tree"] and not any(a[k] for k in
                ("window", "rel", "sinks", "o_gate")) and len(op.state_reads) == 1)
    if kind is OpKind.KVQuantCommit:
        return a["codec"] == "bf16" and not a["ring_cap"] and a["tree_path"]
    if kind is OpKind.ElementwiseAct:
        return (len(op.inputs) == 2 and a["op"] in ("add", "swiglu")
                and not (a["gate_cap"] or a["up_cap"]))
    if kind is OpKind.StochasticSelect:
        return a["mode"] == "greedy" and len(op.inputs) == 1
    if kind is OpKind.TreeVerifyCommit:
        return (not a["coupled"] and len(model.state_slots) == len(op.state_writes)
                and tuple(b.slot for b in model.commit_bindings) == op.state_writes
                and all(s.kind == "kv_linear" and s.dtype == "bf16" and s.shape[2] == model.max_len
                        for s in model.state_slots)
                and tuple(k for b in model.commit_bindings for k in b.values) == op.inputs[5:])
    return kind is OpKind.EmbeddingLookup and a["codec"] == "bf16"


def _projection_body(region, weights):
    parts = []
    for j, op in enumerate(region.ops):
        n, k = weights[op.weights[0]].shape
        parts.append(f"""
    for (int i=lane; i<{n}; i+=blockDim.x) {{
        float sum=0;
        for (int z=0; z<{k}; ++z)
            sum=fmaf(float(a0[row*{k}+z]),float(a{j+1}[i*{k}+z]),sum);
        a{len(region.ops)+1+j}[row*{n}+i]=bf(sum);
    }}""")
    return "".join(parts)


def _attention_body(a, length, *, warp_size=32, hip=False):
    h, kv, d = a["H"], a["KV"], a["HD"]
    require(warp_size in (32, 64) and d > 0 and d % warp_size == 0,
            "attention head dimension must be a multiple of the warp size")
    reduce = "__shfl_xor(dot, off)" if hip else "__shfl_xor_sync(0xffffffffu, dot, off)"
    broadcast = "__shfl(" if hip else "__shfl_sync(0xffffffffu, "
    return f"""
    if (row>=a5[0] || a3[0]<0 || a3[0]>{length}) return;
    const int head=blockIdx.y, base=(row*{h}+head)*{d}, kvhead=head/{h//kv};
    constexpr int warp={warp_size}, channels={d//warp_size};
    float peak=-INFINITY, mass=0, acc[channels]={{}}, query[channels];
    #pragma unroll
    for (int j=0; j<channels; ++j) query[j]=float(a0[base+lane+j*warp]);
    for (int t=0; t<=a3[0]+row; ++t) {{
        int p=t-a3[0];
        if (p>=0) {{
            int u=row;
            while (u>p && a4[u]<u) u=a4[u];
            if (u!=p) continue;
        }}
        const int idx=((p<0?t:p)*{kv}+kvhead)*{d};
        const bf *key=(p<0?a6:a1)+idx, *value=(p<0?a6+{length*kv*d}:a2)+idx;
        float dot=0;
        #pragma unroll
        for (int j=0; j<channels; ++j) dot=fmaf(query[j],float(key[lane+j*warp]),dot);
        #pragma unroll
        for (int off=warp/2; off; off>>=1) dot+={reduce};
        // The XOR butterfly leaves the same score in every lane.
        const float score=dot*rsqrtf({d}.0f);
        if (score==-INFINITY) continue;
        float x=0, y=0;
        if (!lane) {{
            float next=fmaxf(peak,score);
            x=peak==next ? 1.f : expf(peak-next);
            y=score==next ? 1.f : expf(score-next);
            peak=next;
        }}
        x={broadcast}x, 0);
        y={broadcast}y, 0);
        mass=mass*x+y;
        #pragma unroll
        for (int j=0; j<channels; ++j) acc[j]=acc[j]*x+y*float(value[lane+j*warp]);
    }}
    #pragma unroll
    for (int j=0; j<channels; ++j) a7[base+lane+j*warp]=bf(mass==0.f ? 0.f : acc[j]/mass);"""


def commit_groups(model, *, read_state=False):
    # Five controls and one output. Each independent KV pair needs two
    # pending planes and a destination, plus the old cache on functional TPU.
    width = (MAX_DATA_BINDINGS - 6) // (4 if read_state else 3)
    bindings = model.commit_bindings
    return tuple(bindings[i:i+width] for i in range(0, len(bindings), width)) or ((),)


def _commit_body(model, bindings):
    count, length = model.max_verify_m, model.max_len
    updates = []
    states = {s.name: s for s in model.state_slots}
    for j, b in enumerate(bindings):
        width = prod(states[b.slot].shape[3:])
        for plane in range(2):
            updates.append(f"""
        for (int z=lane; z<{width}; z+=blockDim.x)
            a{6+2*len(bindings)+j}[({plane*length}+pos+depth)*{width}+z]=a{5+2*j+plane}[i*{width}+z];""")
    return f"""
    if (row) return;
    int pos=a4[0], parent=-1, depth=0;
    if (pos<0 || a3[0]>{count} || pos>{length}-a3[0]) return;
    for (int i=0; i<a3[0]; ++i) {{
        if (a2[i]!=parent || (i && (parent<0 || a1[i]!=a0[parent]))) continue;
        {''.join(updates)}
        if (!lane) a{5+2*len(bindings)}[depth]=a0[i];
        parent=i; ++depth;
    }}
    if (!lane) for (;depth<{count};++depth) a{5+2*len(bindings)}[depth]=-1;"""


def gpu_dispatch(region, context, *, hip, bindings=None):
    """Generate a fixed-pointer, single-wave kernel for either GPU C++ dialect."""
    model = context.physical.model
    op = region.ops[0]
    a, kind = dict(op.attrs), op.op
    if not all(decoder_guard(model, o) for o in region.ops):
        raise ValueError(f"unsupported leaf semantics: {region.fused_id}")
    reads = region.inputs + region.weights + region.state_reads
    writes = tuple(t.name for t in region.outputs) + region.state_writes
    n = op.outputs[0].shape[-1]
    grid = (model.max_verify_m, 1, 1)
    warp_size = 64 if hip else 32
    if kind is OpKind.Linear:
        require(all(o.inputs == op.inputs for o in region.ops) and
                tuple(t for o in region.ops for t in o.outputs) == region.outputs
                and len(region.weights) == len(region.ops), "unsupported projection layout")
        body = _projection_body(region, context.weights)
    elif kind is OpKind.EmbeddingLookup:
        body = f"""if (a0[row]<0 || a0[row]>={model.vocab}) return;
    for (int i=lane;i<{n};i+=blockDim.x) a2[row*{n}+i]=a1[a0[row]*{n}+i];"""
    elif kind is OpKind.RMSNorm:
        value = f"float(a0[row*{n}+i])*inv"
        if a["bf16_before_scale"]:
            value = f"float(bf({value}))"
        body = f"""float s=0;
    for (int i=0;i<{n};++i) {{float v=float(a0[row*{n}+i]); s=fmaf(v,v,s);}}
    float inv=rsqrtf(s/{n}+{a['eps']}f);
    for (int i=lane;i<{n};i+=blockDim.x)
        a2[row*{n}+i]=bf({value}*float(a1[i]));"""
    elif kind is OpKind.ElementwiseAct:
        reads = op.inputs
        require(all(key in context.tensors and context.tensors[key].shape == op.outputs[0].shape
                    for key in reads) and op.outputs[0].shape == (1, model.max_verify_m, n),
                "unsupported GPU activation broadcast or shape")
        expr = "x+y" if a["op"] == "add" else "x/(1.f+expf(-x))*y"
        body = f"""for (int i=lane;i<{n};i+=blockDim.x) {{
        int j=row*{n}+i; float x=float(a0[j]), y=float(a1[j]); a2[j]=bf({expr});
    }}"""
    elif kind is OpKind.PositionalEncode:
        factor, low, high, length = map(float, a["scaling"])
        d = a["head_dim"]
        body = f"""if (row>=a3[0]) return;
    int pos=a1[0]; for(int u=row; u>0 && a2[u]<u; u=a2[u]) ++pos;
    for(int i=lane;i<{n//2};i+=blockDim.x) {{
        int j=i%{d//2}, z=row*{n}+i/{d//2}*{d}+j;
        float f=powf({float(a['theta'])}f,-2.f*j/{d});
        float s=fminf(1.f,fmaxf(0.f,({length}f*f/6.283185307f-{low}f)/{high-low}f));
        float phase=pos*f*(s+(1-s)/{factor}f), x=float(a0[z]), y=float(a0[z+{d//2}]);
        a4[z]=bf(x*cosf(phase)-y*sinf(phase)); a4[z+{d//2}]=bf(y*cosf(phase)+x*sinf(phase));
    }}"""
    elif kind is OpKind.KVQuantCommit:
        body = f"""if (row>=a4[0]) return;
    for (int i=lane;i<{n};i+=blockDim.x) {{
        int j=row*{n}+i; a5[j]=a0[j]; a6[j]=a1[j];
    }}"""
    elif kind is OpKind.GQAAttention:
        grid = (model.max_verify_m, a["H"], 1)
        body = _attention_body(a, model.max_len, warp_size=warp_size, hip=hip)
    elif kind is OpKind.StochasticSelect:
        body = f"""if (lane) return;
    int best=0;
    for(int i=1;i<{model.vocab};++i)
        if(float(a0[row*{model.vocab}+i])>float(a0[row*{model.vocab}+best])) best=i;
    a1[row]=best;"""
    else:
        bindings = model.commit_bindings if bindings is None else bindings
        reads = op.inputs[:5] + tuple(key for b in bindings for key in b.values)
        writes = (op.outputs[0].name,) + tuple(b.slot for b in bindings)
        body = _commit_body(model, bindings)
    entry = "selkie_" + ("hip_" if hip else "cuda_") + (
        "fanout_linear" if len(region.ops) > 1 else kind.value)
    header = ("#include <hip/hip_runtime.h>\n#include <hip/hip_bfloat16.h>\nusing bf=hip_bfloat16;"
              if hip else "#include <cuda_bf16.h>\nusing bf=__nv_bfloat16;")
    args = []
    for i, key in enumerate(reads + writes):
        scalar = "int" if (key in ("tokens", "ancestors", "active_M", "position")
                           or key in context.tensors and context.tensors[key].dtype == "i32") else "bf"
        args.append(("const " if i < len(reads) else "") + f"{scalar} *a{i}")
    source = f"""{header}
#include <math.h>
extern "C" __global__ void {entry}({', '.join(args)}) {{
    const int row=blockIdx.x, lane=threadIdx.x;
    {body}
}}
"""
    cls = HipLaunch if hip else Dispatch
    return cls(entry, source, reads, writes, grid, (warp_size, 1, 1),
               attention=AttentionWork(shared_scores=True), uses_matrix=False)


def hip_deployment(physical, profile=None):
    """Canonical gfx942 leaf descriptors for admission and offline replay."""
    model = physical.model
    require(model.max_batch == 1 and model.max_verify_m in (1, 4, 8)
            and all(w.codec == "bf16" and w.placement == "device"
                    for p in model.weight_packs for w in p.weights), "unsupported HIP layout")
    builder = TapeBuilder(physical, profile)
    launches = {}
    for i, op in enumerate(model.ops):
        groups = commit_groups(model) if op.op is OpKind.TreeVerifyCommit else (None,)
        launches[op.op_id] = tuple(gpu_dispatch(_leaf(op, i), builder, hip=True, bindings=g)
                                   for g in groups)
        for j, d in enumerate(launches[op.op_id]):
            builder.issue(op.op_id if not j else f"{op.op_id}.{j}", d)
    return builder.finish(), MappingProxyType(launches)
