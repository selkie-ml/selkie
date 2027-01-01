"""Immutable, backend-independent whole-round tape and control block ABI."""
from bisect import bisect_left
from collections.abc import Iterable, Mapping
from dataclasses import InitVar, dataclass, field, fields, replace
from enum import Enum
import hashlib
import json
from math import prod
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, NamedTuple

from ..contracts import VerificationError, require
from ..dsl import AlgebraicExposureCertificate, AlgebraicRuleId, CausalSlicePlan, WorkWindow
from ..ir import AccessMode, Tcgen05Tile, WipeSpan
from ..ops import OpKind
from ..verifier import (
    verify_algebraic_exposure_soundness, verify_static_isolation, verify_causal_slice_soundness,
    verify_codec_provenance_receipts, verify_execution_plan_static_isolation,
)
from ..verifier_core import _coverage, numeric_storage
from .execution_ir import (
    MAX_DATA_BINDINGS, RCB_ALIGN, RCB_BUFFER_INDEX, RCB_FLAG_COUPLED,
    RCB_FLAG_LOGITS, RCB_INACTIVE_ANC, RCB_INACTIVE_TOKEN, RCB_SIZE, RCB_STRUCT_FORMAT,
    BarrierKind, BoundedConditional, BufferBinding, BufferSlot, ByteSpan, CopyNode, CudaResources,
    EpochStep, FillNode, GridPolicy, KernelArtifactRef, LaunchNode, PartitionProof, RoundControlBlock,
    BufferEffects, RuntimeOwners, StorageClass, _ADDRESS_SPACE, _BUCKETS, _Ranges, _byte_ranges,
    _check_width, _disjoint_by_proof, _name, _positive, epoch_partition_proofs,
    _span_partition_certified, _valid_partition, expand_binding_effects, make_rcb, verify_partition_proof,
)
from .physical_ir import PhysicalPlan, encoder_windows

if TYPE_CHECKING:
    from ..representation_contracts import Q4LaunchV1
    from .launch_geometry import LaunchGeometryV1


RCB_FLAG_DRAFT_ENABLED = 4


@dataclass(frozen=True, slots=True)
class SegmentSpan:
    kind: Literal["icb", "direct", "blit"]
    start_epoch: int
    end_epoch: int


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    bucket_m: int
    plan_digest: str
    physical: PhysicalPlan | None
    slots: tuple[BufferSlot, ...]
    rcb_slot: int
    out_slot: int
    ltw_slab_slot: int
    epochs: tuple[EpochStep, ...]
    segments: tuple[SegmentSpan, ...]
    wipe_slots: tuple[int, ...]
    kernels: tuple[KernelArtifactRef, ...]
    cache_policy: str = "default"
    # The storage verifier requires exactly the original slots, even for
    # empty bindings. Only bound tapes need an additional descriptor slot.
    launch_geometries: InitVar["tuple[tuple[str, LaunchGeometryV1], ...]"] = field(default=(), kw_only=True)

    def __new__(cls, *args, launch_geometries=(), **kwargs):
        if cls is ExecutionPlan and launch_geometries != ():
            cls = _BoundExecutionPlan
        return object.__new__(cls)

    def kernel_cache_key(self, kernel_id):
        kernel = next(k for k in self.kernels if k.kernel_id == kernel_id)
        if self.launch_geometries:
            ids = {op.op_id for epoch in self.epochs for op in epoch.ops
                   if isinstance(op, LaunchNode) and op.kernel_id == kernel_id}
            bound = sorted((name, g.canonical_digest()) for name, g in self.launch_geometries
                           if name in ids or (not self.epochs and name == kernel_id))
            if bound:
                payload = kernel.source_key, self.cache_policy, bound
                return hashlib.sha256(json.dumps(payload).encode()).hexdigest()
        if self.cache_policy == "default":
            return kernel.source_key
        return hashlib.sha256(json.dumps((kernel.source_key, self.cache_policy)).encode()).hexdigest()

    @property
    def q4_launches(self) -> "Mapping[str, Q4LaunchV1]":
        return MappingProxyType(dict(getattr(self, "_q4_launches", ())))

    def with_epochs(self, epochs, **options) -> "ExecutionPlan":
        """Rebuild and verify a transformed tape against the same allocation."""
        epochs = tuple(epochs)
        survivors = {op.op_id for epoch in epochs for op in epoch.ops if isinstance(op, LaunchNode)}
        options.setdefault("cache_policy", self.cache_policy)
        options.setdefault("launch_geometries", tuple(pair for pair in self.launch_geometries
                                                      if pair[0] in survivors))
        options["launch_geometries"] = tuple(options["launch_geometries"])
        linked = {name for name, geom in options["launch_geometries"] if geom.q4_launch_key}
        options.setdefault("q4_launches", {k: q for k, q in self.q4_launches.items() if k in linked})
        options.setdefault("force_direct", all(s.kind != "icb" for s in self.segments))
        return build_execution_plan(
            self.bucket_m, self.slots, epochs, self.kernels, rcb_slot=self.rcb_slot,
            out_slot=self.out_slot, ltw_slab_slot=self.ltw_slab_slot, physical=self.physical,
            **options)


@dataclass(frozen=True, slots=True)
class _BoundExecutionPlan(ExecutionPlan):
    launch_geometries: "tuple[tuple[str, LaunchGeometryV1], ...]" = field(default=(), kw_only=True)
    _q4_launches: "tuple[tuple[str, Q4LaunchV1], ...]" = field(default=(), kw_only=True)

    def storage_plan(self) -> ExecutionPlan:
        return ExecutionPlan(**{f.name: getattr(self, f.name) for f in fields(ExecutionPlan)})


def order_concurrent_ops(ops: tuple[LaunchNode, ...]) -> tuple[LaunchNode, ...]:
    return tuple(sorted(ops, key=lambda op: (prod(op.grid), op.op_id)))


def compute_plan_digest(plan: ExecutionPlan) -> str:
    """Hash the executable descriptors, excluding the separate physical proof."""
    def encode(value):
        if isinstance(value, Enum):
            return value.name
        if type(value) is WorkWindow:
            window = {f.name: getattr(value, f.name) for f in fields(value)}
            for name in ("mask", "expert_mask"):
                if window[name] is not None:
                    window[name] = hex(window[name])
            return window
        return {f.name: getattr(value, f.name) for f in fields(value)
                if (f.name not in ("work_window", "classify_cutoff", "run_owner", "cuda", "conditional")
                    or getattr(value, f.name) is not None)
                and (f.name not in ("spans", "partition_proofs", "run_length_owners")
                     or getattr(value, f.name) != ())}

    tape = {f.name: getattr(plan, f.name) for f in fields(plan)
            if f.name not in ("physical", "plan_digest", "launch_geometries", "_q4_launches")}
    if plan.launch_geometries:
        tape["launch_geometries"] = [(name, g.to_dict()) for name, g in
                                     sorted(plan.launch_geometries, key=lambda pair: pair[0])]
    if plan.cache_policy == "default":
        del tape["cache_policy"]  # Preserve the pre-Wave 69 executable identity.
    data = json.dumps(tape, default=encode, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def _segment_kind(epoch, kernels, force_direct):
    if all(type(op) in (FillNode, CopyNode) for op in epoch.ops):
        return "blit"
    require(all(type(op) is LaunchNode for op in epoch.ops), "mixed blit and launch epoch")
    # Indirect commands bake their grid at episode open. Resizable grids need
    # direct dispatch even when the pipeline itself supports indirect commands.
    if force_direct or any(op.conditional is not None or op.dispatch_threads
                           or not kernels[op.kernel_id].support_icb
                           or op.grid_policy in (GridPolicy.FLASH_SPLITS_X,
                                                 GridPolicy.BOUNDED_ACTIVE_M_X,
                                                 GridPolicy.BOUNDED_ACTIVE_M_Y,
                                                 GridPolicy.BOUNDED_BMA_GROUPS_Y)
                           for op in epoch.ops):
        return "direct"
    return "icb"


def partition_segments(epochs: Iterable[EpochStep], kernels_by_id: Mapping[str, KernelArtifactRef],
                       *, force_direct=False) -> tuple[SegmentSpan, ...]:
    """Form contiguous, half-open spans. Device blit fences stay outside ICBs."""
    spans = []
    for i, epoch in enumerate(epochs):
        kind = _segment_kind(epoch, kernels_by_id, force_direct)
        split = kind != "blit" and epoch.pre_barrier is BarrierKind.BLIT_TO_DISPATCH
        if spans and spans[-1].kind == kind and not split:
            spans[-1] = replace(spans[-1], end_epoch=i + 1)
        else:
            spans.append(SegmentSpan(kind, i, i + 1))
    return tuple(spans)


def _dimensions(dims):
    return type(dims) is tuple and len(dims) == 3 and all(map(_positive, dims))


def _slot(plan, index):
    require(type(index) is int and 0 <= index < len(plan.slots), "invalid slot index")
    return plan.slots[index]


def _epoch_partition_proofs(
    plan, epoch, *, line_bytes=128, prior_op_ids=None,
) -> dict[tuple[str, int], PartitionProof]:
    return epoch_partition_proofs(plan.slots, epoch, line_bytes=line_bytes, prior_op_ids=prior_op_ids)


def _cuda_arch(profile):
    if profile is not None:
        from ..target import cuda_resource_arch
        return cuda_resource_arch(profile)


def _check_resources(plan, *, profile=None):
    require(plan.cache_policy in ("default", "stream_cs", "stream_cs_nc", "stream_nt", "superpage_arena"),
            "unresolved cache policy")
    if profile is not None and plan.cache_policy != "default":
        require(_resolved_policy(plan.cache_policy, profile, None) == plan.cache_policy, "wrong cache policy")
    require(type(plan.bucket_m) is int and plan.bucket_m in _BUCKETS, "invalid bucket_m")
    require(plan.physical is None or type(plan.physical) is PhysicalPlan, "invalid physical plan")
    require(type(plan.slots) is tuple and type(plan.kernels) is tuple, "expected resource tuples")
    names = set()
    for i, slot in enumerate(plan.slots):
        require(type(slot) is BufferSlot and type(slot.slot_id) is int and slot.slot_id == i,
                "expected contiguous slot IDs")
        require(_name(slot.name) and slot.name not in names and type(slot.storage) is StorageClass
                and _positive(slot.nbytes) and slot.nbytes < _ADDRESS_SPACE
                and _name(slot.dtype) and type(slot.shape) is tuple
                and all(map(_positive, slot.shape)), "invalid or duplicate buffer slot")
        names.add(slot.name)
        alignment = RCB_ALIGN if slot.storage is StorageClass.LTW_SLAB or i == plan.rcb_slot else 4
        require(type(slot.align) is int and slot.align >= alignment
                and slot.align & (slot.align - 1) == 0, "invalid slot alignment")
    rcb = _slot(plan, plan.rcb_slot)
    require(rcb.storage is StorageClass.CTRL_IO and rcb.nbytes >= RCB_SIZE, "invalid RCB slot")
    require(_slot(plan, plan.out_slot).storage is StorageClass.CTRL_IO, "invalid output slot")
    ltw_slots = [s.slot_id for s in plan.slots if s.storage is StorageClass.LTW_SLAB]
    require(len(ltw_slots) <= 1, "expected at most one LTW slab slot")
    require(type(plan.ltw_slab_slot) is int and (
        (plan.ltw_slab_slot == -1 and not ltw_slots)
        or (ltw_slots and plan.ltw_slab_slot == ltw_slots[0])), "invalid LTW slab")

    kernels = {}
    for k in plan.kernels:
        require(type(k) is KernelArtifactRef and _name(k.kernel_id) and k.kernel_id not in kernels
                and _name(k.entry_name) and _name(k.source_key) and type(k.msl_source) is str
                and type(k.support_icb) is bool and _positive(k.max_buffers),
                "invalid or duplicate kernel artifact")
        require((k.classify_cutoff is None or type(k.classify_cutoff) is int
                 and 1 <= k.classify_cutoff <= 16 and k.run_owner is None)
                and (k.run_owner is None or type(k.run_owner) is int and k.run_owner in (0, 1)),
                "invalid run classification contract")
        cuda = k.cuda
        if cuda is not None:
            require(type(cuda) is CudaResources and type(cuda.arch) is str
                    and cuda.arch == _cuda_arch(profile),
                    "CUDA resources require matching trusted CUDA profile")
            require(type(cuda.static_smem) is int and cuda.static_smem >= 0
                    and type(cuda.dynamic_smem) is int and cuda.dynamic_smem >= 0
                    and cuda.static_smem + cuda.dynamic_smem <= min(profile.shared_bytes, 232448),
                    "invalid CUDA shared memory")
            if cuda.tile is not None:
                require(type(cuda.tile) is Tcgen05Tile, "invalid CUDA tile")
                cuda.tile.validate(cuda.arch)
        dims = k.required_threads
        require(type(dims) is tuple and all(type(x) is int for x in dims)
                and (dims == (0, 0, 0) or _dimensions(dims) and prod(dims) <= 1024),
                "invalid required_threads")
        kernels[k.kernel_id] = k
    return kernels


def _launch_bindings(plan, op, kernels, *, expanded=None, profile=None):
    require(_name(op.kernel_id) and op.kernel_id in kernels, "unknown launch kernel")
    require(type(op.grid_policy) is GridPolicy, "invalid grid policy")
    kernel = kernels[op.kernel_id]
    require(_dimensions(op.grid) and _dimensions(op.threads) and prod(op.threads) <= 1024
            and kernel.required_threads in ((0, 0, 0), op.threads), "invalid launch grid or threads")
    limit = min(profile.shared_bytes, 232448) if _cuda_arch(profile) else 32768
    require(type(op.tg_mem_bytes) is int and 0 <= op.tg_mem_bytes <= limit
            and (kernel.cuda is None or kernel.cuda.dynamic_smem == op.tg_mem_bytes)
            and type(op.tg_mem_index) is int and op.tg_mem_index >= 0,
            "invalid threadgroup memory")
    require(all(type(flag) is bool for flag in (op.uses_rcb, op.pdl_overlap,
            op.contention_relief, op.dispatch_threads)), "invalid launch flag")
    require(type(op.bindings) is tuple, "expected binding tuple")
    args = set()
    effects = BufferEffects()
    limit = min(MAX_DATA_BINDINGS, kernel.max_buffers)
    for b in op.bindings:
        require(type(b) is BufferBinding and type(b.access) is AccessMode
                and type(b.arg_index) is int and 0 <= b.arg_index < limit
                and b.arg_index not in args, "invalid or duplicate data binding index")
        args.add(b.arg_index)
        slot = _slot(plan, b.slot_id)
        effects.add_binding(slot, b, expanded=expanded)
        require(slot.storage is not StorageClass.WEIGHT_RO or b.access is AccessMode.READ,
                "write to read-only weight")
    if op.grid_policy is GridPolicy.BOUNDED_BMA_GROUPS_Y:
        # The encoder reads the version and n_groups from the same host
        # control block bound to the kernel at buffer(2).
        ctrl = next((b for b in op.bindings if b.arg_index == 2), None)
        require(ctrl is not None and ctrl.access is AccessMode.READ and not ctrl.byte_offset
                and not ctrl.spans and (not ctrl.nbytes or ctrl.nbytes >= 8)
                and ctrl.slot_id not in (plan.rcb_slot, plan.out_slot)
                and plan.slots[ctrl.slot_id].name == "bma_ctrl"
                and plan.slots[ctrl.slot_id].storage is StorageClass.CTRL_IO
                and plan.slots[ctrl.slot_id].nbytes >= 8 and not op.dispatch_threads,
                "bounded BMA grid requires a readable bma_ctrl at argument 2")
    if op.uses_rcb:
        rcb = BufferBinding(RCB_BUFFER_INDEX, plan.rcb_slot, 0, AccessMode.READ)
        effects.add_binding(plan.slots[plan.rcb_slot], rcb, expanded=expanded)
    return effects


def _blit_effects(plan, op, effects, *, backing=None):
    require(_positive(op.nbytes), "invalid blit length")
    if type(op) is FillNode:
        dst, offset = op.slot_id, op.offset
        require(type(op.value) is int and 0 <= op.value <= 255, "invalid fill value")
    else:
        dst, offset = op.dst_slot, op.dst_off
        src = _slot(plan, op.src_slot)
        require(type(op.src_off) is int and 0 <= op.src_off <= src.nbytes - op.nbytes,
                "invalid copy source range")
        effects.reads[op.src_slot] = [(op.src_off, op.src_off + op.nbytes)]
    slot = _slot(plan, dst)
    require(slot.storage is not StorageClass.WEIGHT_RO and type(offset) is int
            and 0 <= offset <= slot.nbytes - op.nbytes, "invalid blit destination")
    if type(op) is CopyNode:
        if backing is None:
            backing = _plan_backing(plan)
        if backing.get(op.src_slot, op.src_slot) == backing.get(dst, dst):
            require(abs(op.src_off - offset) >= op.nbytes, "overlapping copy")
    effects.writes[dst] = [(offset, offset + op.nbytes)]
    return dst


def _check_concurrent_ranges(plan, launches, proofs, line_bytes=None, *, pairs=(), epoch_id=None,
                             backing=None):
    """Sweep bytes (read/read exempt) or writer lines (atomic/atomic exempt)."""
    for pair in pairs:
        pair.check_scope(epoch_id, proofs)
    if backing is None:
        backing = _plan_backing(plan)
    events = {}
    for name, spans in launches:
        for slot_id, lo, hi, mode, part in spans:
            pair = None
            if part is not None:
                pair = next((p for p in pairs if p.matches(name, slot_id, lo, hi, mode, part)), None)
                require(pair is not None or _span_partition_certified(slot_id, lo, hi, part, proofs),
                        "uncertified span partition")
            if line_bytes is None:
                first, stop = lo, hi
                shared = mode is AccessMode.READ
            else:
                if mode is AccessMode.READ:
                    continue
                first, stop = lo // line_bytes, (hi + line_bytes - 1) // line_bytes
                shared = mode is AccessMode.ATOMIC_ADD
            group = events.setdefault(backing.get(slot_id, slot_id), [])
            # A unique index keeps repeated spans independent and avoids sorting tags.
            entry = (len(group), name, shared, (slot_id, lo, hi, part), pair)
            group.append((first, True, entry))
            group.append((stop, False, entry))

    for slot_id, group in events.items():
        active, exclusive = {}, {}
        for _, entering, (index, name, shared, span, pair) in sorted(group):
            if entering:
                peers = exclusive if shared else active
                for other, prior in peers.items():
                    if other == name:
                        continue
                    for previous, prior_pair in prior.values():
                        require(span[0] == previous[0] and (pair is not None and pair == prior_pair
                                or _disjoint_by_proof(*span, *previous[1:], proofs)),
                                "conflicting concurrent bindings" if line_bytes is None else
                                f"concurrent writes share a cache line on {plan.slots[slot_id].name}")
            for table in ((active,) if shared else (active, exclusive)):
                if entering:
                    table.setdefault(name, {})[index] = span, pair
                else:
                    del table[name][index]
                    if not table[name]:
                        del table[name]


def _check_cache_lines(plan, epoch, line_bytes, proofs=None, *, pairs=(), backing=None):
    """Disallow false sharing between distinct, non-disjoint writers."""
    if proofs is None:
        proofs = _epoch_partition_proofs(plan, epoch, line_bytes=line_bytes)

    def writers(op):
        for b in op.bindings:
            for span in expand_binding_effects(plan.slots[b.slot_id], b):
                yield b.slot_id, *span

    _check_concurrent_ranges(plan, ((op.op_id, writers(op)) for op in epoch.ops), proofs,
                             line_bytes, pairs=pairs, epoch_id=epoch.epoch_id, backing=backing)


def _check_epoch(plan, epoch, op_ids):
    require(type(epoch) is EpochStep and type(epoch.epoch_id) is int
            and type(epoch.concurrent) is bool and type(epoch.pre_barrier) is BarrierKind
            and type(epoch.barrier_slots) is tuple and type(epoch.ops) is tuple and epoch.ops,
            "invalid or empty epoch")
    for index in epoch.barrier_slots:
        _slot(plan, index)
    for op in epoch.ops:
        require(type(op) in (LaunchNode, FillNode, CopyNode) and _name(op.op_id)
                and op.op_id not in op_ids, "invalid or duplicate operation")
        w = op.work_window
        require(w is None or type(w) is WorkWindow and 0 <= w.lo < w.hi and w.mask > 0
                and w.mask.bit_length() <= w.hi and (w.mask >> w.lo) << w.lo == w.mask,
                "empty or invalid work window on executable tape")
        op_ids.add(op.op_id)
    compute = type(epoch.ops[0]) is LaunchNode
    require(all((type(op) is LaunchNode) == compute for op in epoch.ops),
            "mixed blit and launch epoch")
    require(not epoch.concurrent or compute and len(epoch.ops) >= 2,
            "concurrent epoch requires at least two launches")
    require(not compute or epoch.concurrent or len(epoch.ops) == 1,
            "nonconcurrent compute epoch must contain one launch")
    return compute


def _conditional_target(profile, predicate):
    # Conditional execution grants no extended register or shared-memory limits.
    from ..target import TargetProfile
    if type(profile) is not TargetProfile or getattr(profile, "supports_conditional_graph", None) is False:
        return False
    # Existing compact device-counter tapes require a classifier receipt on
    # newly eligible architectures. A WHILE capability alone cannot certify it.
    if predicate == "device_counter" and getattr(profile, "supports_conditional_graph", None) is not True:
        return bool(_cuda_arch(profile))
    return bool(_cuda_arch(profile) or (
        profile.key.backend in ("cuda_cute", "synthetic") and profile.warp_size == 32
        and profile.key.arch == profile.schedule_arch and profile.key.arch in ("sm89", "sm90")))


def _conditional_counters(plan, profile, backing):
    counters = set()
    for epoch in plan.epochs:
        for op in epoch.ops:
            if type(op) is not LaunchNode or op.conditional is None:
                continue
            c = op.conditional
            require(type(c) is BoundedConditional and _conditional_target(profile, c.predicate)
                    and type(c.kind) is str and c.kind in ("IF", "WHILE")
                    and type(c.first_row) is int and c.first_row >= 0
                    and _positive(c.max_iters) and c.first_row + c.max_iters <= plan.bucket_m <= 8
                    and (c.kind != "IF" or c.max_iters == 1), "invalid bounded CUDA conditional")
            require(not epoch.concurrent and len(epoch.ops) == 1 and not epoch.partition_proofs
                    and not op.pdl_overlap and op.uses_rcb and op.work_window is None
                    and op.grid_policy in (GridPolicy.DEFAULT, GridPolicy.FIXED)
                    and op.bindings and not op.contention_relief,
                    "conditional requires a single fixed RCB launch")
            slot = _slot(plan, c.counter_slot)
            require(slot.storage in (StorageClass.SCRATCH_TEMP, StorageClass.CTRL_IO)
                    and slot.dtype in ("u32", "uint32") and slot.nbytes >= 4
                    and slot.align >= 128 and slot.wipe_on_exit is True
                    and slot.slot_id not in (plan.rcb_slot, plan.out_slot)
                    and slot.slot_id not in counters, "expected dedicated wiped conditional counter")
            counters.add(slot.slot_id)
    if counters:
        require(plan.rcb_slot != plan.out_slot and (counters | {plan.rcb_slot}).isdisjoint(backing),
            "aliased conditional counter or RCB")
    return counters


def _conditional_effects(plan, epoch, effects, counters, uninitialized, backing):
    require(counters.isdisjoint(effects.reads) and counters.isdisjoint(effects.writes)
            and plan.rcb_slot not in effects.writes, "conditional counter alias or RCB write")
    for op in epoch.ops:
        require(type(op) is not LaunchNode or not op.pdl_overlap,
                "conditional tape cannot contain PDL")
        if op.work_window is not None:
            continue
        if type(op) is LaunchNode:
            # The counter is private to the latch. Body pointers never advance,
            # so checked spans are the union over every legal iteration.
            for b in op.bindings:
                slot = backing.get(b.slot_id, b.slot_id)
                for lo, hi, mode, part in expand_binding_effects(plan.slots[b.slot_id], b):
                    missing = uninitialized.get(slot, True)
                    if op.conditional is not None:
                        require(b.slot_id != plan.ltw_slab_slot and mode is not AccessMode.ATOMIC_ADD
                                and part is None, "conditional cannot use LTW or partitioned effects")
                        require(mode is AccessMode.READ or not _byte_ranges(missing, lo, hi),
                                "uninitialized conditional zero-trip output")
                    elif mode is AccessMode.WRITE and part is None:
                        uninitialized[slot] = _byte_ranges(missing, lo, hi, False)
        else:
            if type(op) is FillNode:
                dst, offset, missing = op.slot_id, op.offset, False
            else:
                dst, offset = op.dst_slot, op.dst_off
                src = backing.get(op.src_slot, op.src_slot)
                missing = _byte_ranges(uninitialized.get(src, True),
                                       op.src_off, op.src_off + op.nbytes)
            dst = backing.get(dst, dst)
            uninitialized[dst] = _byte_ranges(uninitialized.get(dst, True), offset,
                                              offset + op.nbytes, missing)


def _schedule(plan, kernels, *, building=False, auto_barriers=False, cache_line_bytes=None,
              profile=None):
    """Track outstanding accesses by encoder stage. Retire only stages fenced by each barrier."""
    require(type(plan.epochs) is tuple and plan.epochs, "expected nonempty epoch tuple")
    require(cache_line_bytes is None or _positive(cache_line_bytes), "invalid cache line size")
    seen_op_ids = set()
    backing = _plan_backing(plan)
    owners = RuntimeOwners(plan.slots, kernels, cache_line_bytes or 128, rcb_slot=plan.rcb_slot,
                           backing=backing)
    dispatches_for_compute, dispatches_for_blit = BufferEffects(), BufferEffects()
    # Only the immediately preceding serial dispatch can publish via PDL.
    previous_pdl: BufferEffects | None = None
    blits_for_compute, blits_for_blit = BufferEffects(), BufferEffects()
    slab = plan.ltw_slab_slot
    slab_cleared = False
    used_counters = []
    counters = _conditional_counters(plan, profile, backing)
    uninitialized = {}
    after_conditional = False
    for epoch in plan.epochs:
        epoch_ids = set()
        compute = _check_epoch(plan, epoch, epoch_ids)
        eligible = compute and not epoch.concurrent and epoch.ops[0].pdl_overlap
        conditional = compute and epoch.ops[0].conditional is not None
        require(seen_op_ids.isdisjoint(epoch_ids), "invalid or duplicate operation")
        effects = BufferEffects()
        if compute:
            ranges = []
            for op in epoch.ops:
                expanded = [] if epoch.concurrent else None
                current = _launch_bindings(plan, op, kernels, expanded=expanded, profile=profile)
                if epoch.concurrent:
                    ranges.append((op.op_id, expanded))
                effects.extend(current)
            effects = effects.remap(backing)
            if slab >= 0 and (slab in effects.reads or slab in effects.writes):
                # The blit hazard below independently proves visibility of this fill.
                require(slab_cleared, "LTW slab requires a preceding full zero fill")
                # A visibility barrier orders increments, but cannot reset them.
                for start, end in effects.writes.get(slab, ()):
                    i = bisect_left(used_counters, (start,))
                    require((not i or used_counters[i - 1][1] <= start)
                            and (i == len(used_counters) or end <= used_counters[i][0]),
                            "LTW counter reuse requires a zero fill")
                    used_counters.insert(i, (start, end))
        else:
            for op in epoch.ops:
                current = BufferEffects()
                dst = _blit_effects(plan, op, current, backing=backing)
                current = current.remap(backing)
                require(not any(current.hazards(effects)), "conflicting blit operations in one epoch")
                effects.extend(current)
                if dst == slab:
                    if type(op) is CopyNode or op.value != 0:
                        slab_cleared = False
                    elif op.offset == 0 and op.nbytes == plan.slots[slab].nbytes:
                        slab_cleared = True
                        used_counters.clear()
                    else:
                        # A partial clear releases only the bytes it covered.
                        lo, hi = op.offset, op.offset + op.nbytes
                        used_counters = [(a, b) for start, end in used_counters
                                         for a, b in ((start, min(end, lo)), (max(start, hi), end))
                                         if a < b]

        if counters:
            _conditional_effects(plan, epoch, effects, counters, uninitialized, backing)
        blit_w, blit_r = effects.hazards(blits_for_compute if compute else blits_for_blit)
        comp_w, comp_r = effects.hazards(dispatches_for_compute if compute else dispatches_for_blit)
        barrier = epoch.pre_barrier
        if conditional or after_conditional:
            required = (BarrierKind.BLIT_TO_DISPATCH if compute and owners.pending_blit
                        else BarrierKind.DEVICE_RAW)
            if auto_barriers and barrier is not BarrierKind.PDL_OVERLAP:
                barrier = required
                epoch = replace(epoch, pre_barrier=barrier, barrier_slots=())
            require(not epoch.barrier_slots and (barrier is required
                    or barrier is BarrierKind.BLIT_TO_DISPATCH and compute),
                    "conditional requires global completion barriers")
        after_conditional = conditional
        if barrier is BarrierKind.PDL_OVERLAP:
            if compute:
                require(not (blit_w or blit_r),
                        "PDL overlap cannot fence blit hazard; requires BLIT_TO_DISPATCH")
            writes_only = BufferEffects()
            writes_only.writes = effects.writes
            require(eligible and previous_pdl is not None and not (comp_w or comp_r)
                    and not any(writes_only.hazards(previous_pdl)),
                    "PDL overlap requires opted-in nonconcurrent producer and consumer for device visibility")
        if previous_pdl is not None:
            if compute:
                pdl_w, pdl_r = effects.hazards(previous_pdl)
                comp_w |= pdl_w
                comp_r |= pdl_r
            # Lose PDL eligibility even across a blit. Ordinary dispatch
            # barriers below retire this history along with older accesses.
            dispatches_for_compute.extend(previous_pdl)
            previous_pdl = None
        if auto_barriers and barrier in (BarrierKind.NONE, BarrierKind.EXEC_WAR):
            if compute and (blit_w or blit_r):
                barrier = BarrierKind.BLIT_TO_DISPATCH
            elif comp_w or blit_w:
                barrier = BarrierKind.DEVICE_RAW
            elif comp_r or blit_r:
                barrier = BarrierKind.EXEC_WAR
            if barrier is not epoch.pre_barrier:
                witnesses = {backing.get(s, s) for s in epoch.barrier_slots}
                slots = tuple(sorted(witnesses | blit_w | blit_r | comp_w | comp_r))
                epoch = replace(epoch, pre_barrier=barrier, barrier_slots=slots)

        pairs = owners.step(epoch)
        if compute and epoch.concurrent:
            _check_concurrent_ranges(plan, ranges, owners.proofs, pairs=pairs, epoch_id=epoch.epoch_id,
                                     backing=backing)
            if cache_line_bytes is not None:
                _check_cache_lines(plan, epoch, cache_line_bytes, owners.proofs, pairs=pairs,
                                   backing=backing)
            ordered = order_concurrent_ops(epoch.ops)
            require(building or ordered == epoch.ops, "concurrent launches must be small-grid-first")
            epoch = replace(epoch, ops=ordered)

        # PDL_OVERLAP grants visibility strictly to the single opted-in dispatch.
        # Keep outstanding accesses live for later non-PDL dispatches and blits
        # until their own fences.
        visible = barrier in (BarrierKind.DEVICE_RAW, BarrierKind.BLIT_TO_DISPATCH,
                              BarrierKind.PDL_OVERLAP)
        if compute:
            require(not (blit_w or blit_r) or barrier is BarrierKind.BLIT_TO_DISPATCH,
                    "blit hazard requires BLIT_TO_DISPATCH")
            require(not comp_w or visible, "RAW/WAW hazard requires device visibility")
            require(not comp_r or barrier is not BarrierKind.NONE, "WAR hazard requires execution barrier")
            # A dispatch-facing barrier fences future dispatches only; keep *_for_blit
            # live until a blit-facing barrier orders subsequent blits.
            if barrier is BarrierKind.BLIT_TO_DISPATCH:
                blits_for_compute = BufferEffects()
            if barrier in (BarrierKind.DEVICE_RAW, BarrierKind.BLIT_TO_DISPATCH):
                dispatches_for_compute = BufferEffects()
            elif barrier is BarrierKind.EXEC_WAR:
                dispatches_for_compute.reads.clear()
            if eligible:
                previous_pdl = effects
            else:
                dispatches_for_compute.extend(effects)
            dispatches_for_blit.extend(effects)
        else:
            require(not (blit_w or comp_w) or visible, "RAW/WAW hazard requires device visibility")
            require(not (blit_r or comp_r) or barrier is not BarrierKind.NONE,
                    "WAR hazard requires execution barrier")
            # A blit-facing barrier fences future blits only; keep *_for_compute
            # live until a dispatch-facing barrier orders subsequent dispatches.
            if visible:
                blits_for_blit, dispatches_for_blit = BufferEffects(), BufferEffects()
            elif barrier is BarrierKind.EXEC_WAR:
                blits_for_blit.reads.clear()
                dispatches_for_blit.reads.clear()
            blits_for_blit.extend(effects)
            blits_for_compute.extend(effects)
        seen_op_ids.update(epoch_ids)
        yield epoch


def _check_segments(plan, kernels):
    require(type(plan.segments) is tuple, "expected segment tuple")
    cursor = 0
    for span in plan.segments:
        require(type(span) is SegmentSpan and type(span.kind) is str
                and span.kind in ("icb", "direct", "blit") and type(span.start_epoch) is int
                and type(span.end_epoch) is int
                and cursor == span.start_epoch < span.end_epoch <= len(plan.epochs),
                "invalid or noncontiguous segment")
        for i in range(cursor, span.end_epoch):
            epoch = plan.epochs[i]
            require(_segment_kind(epoch, kernels, span.kind == "direct") == span.kind,
                    "incompatible operations in segment")
            if span.kind == "icb" and i > cursor:
                require(epoch.pre_barrier is not BarrierKind.BLIT_TO_DISPATCH,
                        "blit barrier inside ICB")
        cursor = span.end_epoch
    require(cursor == len(plan.epochs), "incomplete segment coverage")


_SHARED_PREFIX_NAMES = frozenset(("SHARED_PREFIX_RO", "shared_prefix_ro"))


def _plan_backing(plan):
    if getattr(plan, "physical", None) is None:
        return {}
    groups, _ = _physical_alias_sets(plan)
    for group in groups:
        require(plan.ltw_slab_slot not in group, "aliased LTW slab")
        require(len({plan.slots[s].storage is StorageClass.WEIGHT_RO for s in group}) == 1,
                "read-only weight aliases writable storage")
    return {slot: group[0] for group in groups for slot in group}


def _physical_alias_sets(plan):
    """Resolve physical ties and alias groups to connected sets of tape slots."""
    slots = {s.name: s.slot_id for s in plan.slots}
    # The deployment ABI reserves this allocation for an immutable prefix.
    prefix = {slots[name] for name in _SHARED_PREFIX_NAMES if name in slots}
    if plan.physical is None:
        return (), prefix
    model = plan.physical.model
    links = {}

    def link(name, peer):
        if peer:
            links.setdefault(name, set()).add(peer)
            links.setdefault(peer, set()).add(name)

    for state in model.state_slots:
        link(state.name, state.alias_group)
    for pack in model.weight_packs:
        for weight in pack.weights:
            link(weight.name, weight.alias_group)
            link(weight.name, weight.tied_to)
    groups = []
    while links:
        root, pending = links.popitem()
        names = {root}
        while pending:
            name = pending.pop()
            if name not in names:
                names.add(name)
                pending.update(links.pop(name))
        ids = tuple(sorted(slots[name] for name in names if name in slots))
        if not _SHARED_PREFIX_NAMES.isdisjoint(names):
            prefix.update(ids)
        if len(ids) > 1:
            groups.append(ids)
    return tuple(groups), prefix


def verify_shared_prefix_ro(plan: ExecutionPlan, shared_prefix_slots=(), *,
                            codec_receipts=(), expected_codec_receipts=None) -> None:
    """Check every binding and blit destination, including aliases of a shared prefix."""
    require(type(plan) in (ExecutionPlan, _BoundExecutionPlan) and type(shared_prefix_slots) in (tuple, list, set, frozenset)
            and type(codec_receipts) is tuple, "invalid shared prefix declarations")
    aliases, prefix = _physical_alias_sets(plan)
    prefix.update(_slot(plan, i).slot_id for i in shared_prefix_slots)
    if codec_receipts or expected_codec_receipts is not None:
        protected = verify_codec_provenance_receipts(
            codec_receipts, expected=expected_codec_receipts, alias_sets=aliases)
        for receipt in codec_receipts:
            slot = _slot(plan, receipt.slot_id)
            require({numeric_storage(slot.dtype), numeric_storage(receipt.codec_name)}
                    != {"e4m3fn", "e4m3fnuz"}, "FP8 receipt changes physical format")
        prefix.update(protected)
    if not prefix:
        return
    for group in aliases:
        if not prefix.isdisjoint(group):
            prefix.update(group)
    require(all(r.shared_prefix_ro or r.slot_id not in prefix for r in codec_receipts),
            "codec receipt conflicts with shared_prefix_ro allocation")
    require(prefix.isdisjoint(plan.wipe_slots), "shared_prefix_ro cannot appear in wipe_slots")
    for epoch in plan.epochs:
        for op in epoch.ops:
            if type(op) is LaunchNode:
                for binding in op.bindings:
                    if binding.slot_id in prefix:
                        # Protection covers the entire backing slot, including
                        # overlapping argument offsets and partitioned subspans.
                        require(binding.access is AccessMode.READ
                                and all(s.access is AccessMode.READ for s in binding.spans),
                                "write to shared_prefix_ro binding")
            else:
                require(type(op) in (FillNode, CopyNode), "unknown shared prefix operation")
                dst = op.slot_id if type(op) is FillNode else op.dst_slot
                require(dst not in prefix, "blit write to shared_prefix_ro")
    require(all(s.storage is StorageClass.WEIGHT_RO and s.wipe_on_exit is False
                for s in plan.slots if s.slot_id in prefix), "shared_prefix_ro requires immutable storage")


@dataclass(frozen=True, slots=True)
class WipeContract:
    """Static cleanup evidence. Each span is (slot ID, byte offset, byte count)."""
    wipe_spans: tuple[tuple[int, int, int], ...]
    mil_tmp_wiped: bool = False
    mil_unload_wiped: bool = False


def verify_full_slot_wipe_coverage(slot_nbytes, wipe_spans, *, mil_tmp_wiped=False,
                                   mil_unload_wiped=False, shared_prefix_slots=()) -> None:
    """Prove complete 128-byte line coverage of each supplied writable allocation.

    Supply padded capacities for all slots, including scratch, controls, buses,
    private tails and any declared read-only prefixes. A triple is (slot, offset,
    byte count). WipeSpan uses half-open endpoints. Spans for each allocation
    must be contiguous and disjoint in any input order. This performs no erasure.
    """
    def valid_key(key):
        return type(key) is int and key >= 0 or _name(key)

    require(mil_tmp_wiped is True and mil_unload_wiped is True,
            "missing mil_tmp_wiped or mil_unload_wiped evidence")
    require(isinstance(slot_nbytes, Mapping) and slot_nbytes
            and all(valid_key(key) and _positive(size) and size < _ADDRESS_SPACE
                    for key, size in slot_nbytes.items()), "invalid slot_nbytes")
    require(type(shared_prefix_slots) in (tuple, list, set, frozenset)
            and all(valid_key(key) and key in slot_nbytes for key in shared_prefix_slots),
            "unknown shared_prefix_ro slot")
    prefix = set(shared_prefix_slots) | _SHARED_PREFIX_NAMES
    ranges = {key: [] for key in slot_nbytes if key not in prefix}
    require(all(slot_nbytes[key] % 128 == 0 for key in ranges),
            "writable slot capacity must be 128-byte aligned")
    require(type(wipe_spans) in (tuple, list), "invalid wipe_spans")
    for span in wipe_spans:
        if type(span) is WipeSpan:
            key, start, stop = span.allocation, span.start, span.stop
        else:
            require(type(span) is tuple and len(span) == 3 and type(span[1]) is int
                    and _positive(span[2]), "invalid wipe span")
            key, start, size = span
            stop = start + size
        require(valid_key(key) and key in slot_nbytes, "unknown wipe slot")
        require(key not in prefix, "wipe of shared_prefix_ro slot")
        require(type(start) is int and type(stop) is int and start % 128 == stop % 128 == 0
                and 0 <= start < stop <= slot_nbytes[key],
                "wipe spans must cover whole 128-byte lines")
        ranges[key].append((start, stop))
    for key, intervals in ranges.items():
        end = 0
        for start, stop in sorted(intervals):
            require(start == end, f"wipe gap or overlap for {key}")
            end = stop
        require(end == slot_nbytes[key], f"incomplete wipe for {key}")


def _verify_wipe_contract(plan, contract):
    # The base proof has already checked that wipe_slots lists exactly the
    # writable slots. Never accept a caller-supplied inventory or smaller size.
    require(type(contract) is WipeContract and type(contract.wipe_spans) is tuple,
            "strict wipes require a WipeContract with cleanup evidence")
    require(all(plan.slots[i].align >= 128 for i in plan.wipe_slots),
            "writable slots require 128-byte alignment")
    verify_full_slot_wipe_coverage(
        {slot.slot_id: slot.nbytes for slot in plan.slots}, contract.wipe_spans,
        shared_prefix_slots=tuple(s.slot_id for s in plan.slots if s.storage is StorageClass.WEIGHT_RO),
        mil_tmp_wiped=contract.mil_tmp_wiped, mil_unload_wiped=contract.mil_unload_wiped)


def _check_launch_geometries(plan, q4_launches=None):
    require(type(plan.launch_geometries) is tuple, "expected immutable launch geometries")
    require(q4_launches is None or isinstance(q4_launches, Mapping), "expected Q4 launch mapping")
    if not plan.launch_geometries:
        require(not q4_launches, "unmatched Q4 launch entries on unbound plan")
        return
    from ..representation_contracts import Q4LaunchV1, moe_group_workspace_bytes
    from .launch_geometry import LaunchGeometryV1, validate_launch_geometry
    ids = {op.op_id for epoch in plan.epochs for op in epoch.ops if isinstance(op, LaunchNode)}
    seen = set()
    q4_bound = set()
    for pair in plan.launch_geometries:
        require(type(pair) is tuple and len(pair) == 2, "invalid geometry pair")
        name, geom = pair
        require(type(name) is str and name.strip() and name not in seen, "invalid or duplicate op_id")
        require(not plan.epochs or name in ids, "unknown geometry op_id")
        seen.add(name)
        require(type(geom) is LaunchGeometryV1, "expected LaunchGeometryV1")
        validate_launch_geometry(geom)
        if geom.q4_launch_key is not None:
            require(q4_launches is not None and name in q4_launches,
                    "Q4-bound geometry requires matching Q4LaunchV1")
            q4 = q4_launches[name]
            require(type(q4) is Q4LaunchV1, "expected Q4LaunchV1")
            geom.validate_q4_launch_match(q4)
            if q4.grouped:
                require(q4.split_k == 1 and 1 <= q4.expert_count <= 128, "invalid grouped workspace")
                workspace = moe_group_workspace_bytes(q4.m, q4.expert_count)
            else:
                workspace = 4 * q4.m * q4.n * q4.split_k if q4.split_k > 1 else 0
            require(q4.workspace_bytes == workspace, "noncanonical Q4 workspace")
            if geom.op_kind == "dense_gemm":
                require(geom.batch == q4.m, "dense Q4 geometry batch disagrees with Q4LaunchV1.m")
            else:
                require(q4.m % geom.batch == 0 and 1 <= q4.m // geom.batch <= q4.expert_count,
                        "MoE Q4 geometry batch disagrees with Q4LaunchV1")
            q4_bound.add(name)
        elif q4_launches is not None:
            require(name not in q4_launches, "non-Q4 geometry cannot pair with Q4LaunchV1")
    if q4_launches is not None:
        require(set(q4_launches.keys()) == q4_bound, "unmatched Q4 launch entries")
        require(plan.q4_launches == q4_launches, "inconsistent attached Q4 launches")


def _attach_q4(plan, q4_launches):
    if isinstance(plan, _BoundExecutionPlan) and q4_launches is not None:
        require(isinstance(q4_launches, Mapping), "expected Q4 launch mapping")
        return replace(plan, _q4_launches=tuple(sorted(q4_launches.items())))
    return plan


def with_launch_geometries(plan, launch_geometries, *, q4_launches=None) -> ExecutionPlan:
    if type(plan) is _BoundExecutionPlan:
        plan = plan.storage_plan()
    updated = _attach_q4(replace(plan, launch_geometries=tuple(launch_geometries)), q4_launches)
    _check_launch_geometries(updated, q4_launches)
    return replace(updated, plan_digest=compute_plan_digest(updated))


def verify_execution_plan(plan: ExecutionPlan, *, cache_line_bytes=None, q4_launches=None,
                          shared_prefix_slots=(), codec_receipts=(), expected_codec_receipts=None,
                          wipe_contract: WipeContract | None = None, strict_wipes=False,
                          registry=None, policy=None, profile=None) -> None:
    """Check a supplied tape independently, without repairing order or barriers."""
    try:
        require(type(plan) in (ExecutionPlan, _BoundExecutionPlan), "expected ExecutionPlan")
        _check_launch_geometries(plan, q4_launches)
        storage = plan.storage_plan() if type(plan) is _BoundExecutionPlan else plan
        verify_execution_plan_static_isolation(storage, registry=registry, policy=policy)
        kernels = _check_resources(plan, profile=profile)
        verify_shared_prefix_ro(plan, shared_prefix_slots, codec_receipts=codec_receipts,
                                expected_codec_receipts=expected_codec_receipts)
        require(type(strict_wipes) is bool, "invalid strict_wipes flag")
        if strict_wipes or wipe_contract is not None or codec_receipts or expected_codec_receipts:
            _verify_wipe_contract(plan, wipe_contract)
        tuple(_schedule(plan, kernels, cache_line_bytes=cache_line_bytes, profile=profile))
        _check_segments(plan, kernels)
        require(type(plan.plan_digest) is str and plan.plan_digest == compute_plan_digest(plan),
                "execution plan digest mismatch")
    except VerificationError:
        raise
    except (AttributeError, TypeError, ValueError, KeyError, IndexError, OverflowError) as exc:
        raise VerificationError(f"invalid execution plan: {exc}") from exc


def _resolved_policy(policy, profile, backend):
    if policy == "default":
        return "default"
    from ..representation_contracts import resolve_cache_policy
    if profile is not None:
        target = "cuda_cute" if (profile.schedule_arch or "").startswith("sm") else profile.key.backend
        if backend is not None:
            policy = resolve_cache_policy(policy, backend)
        backend = target
    if backend is None and policy in ("stream_cs", "stream_cs_nc", "stream_nt"):
        return policy
    return resolve_cache_policy(policy, backend)


def with_cache_policy(plan, policy, *, backend=None, profile=None):
    resolved = _resolved_policy(policy, profile, backend)
    if plan.cache_policy == resolved:
        return plan
    updated = replace(plan, cache_policy=resolved)
    return replace(updated, plan_digest=compute_plan_digest(updated))


def build_execution_plan(bucket_m, slots, epochs, kernels, *, rcb_slot, out_slot,
                         ltw_slab_slot=-1, physical=None, force_direct=False,
                         auto_barriers=True, cache_line_bytes=None,
                         shared_prefix_slots=(), codec_receipts=(), expected_codec_receipts=None,
                         wipe_contract: WipeContract | None = None, strict_wipes=False,
                         registry=None, policy=None, profile=None,
                         schedule_dag_opt: bool = False, eliminate_war_aliases: bool = True,
                         dag_layout_map=None, dag_allow_reorder: bool = True,
                         dag_cost_guided: bool = False, dag_preserve_pdl: bool = True,
                         dag_profile_or_hw=None, dag_arena=None, cache_policy="default", backend=None,
                         launch_geometries=(), q4_launches=None) -> ExecutionPlan:
    """Build a deterministic verified tape from immutable resource and epoch descriptors."""
    try:
        plan = ExecutionPlan(bucket_m, "", physical, tuple(slots), rcb_slot, out_slot,
                             ltw_slab_slot, tuple(epochs), (), (), tuple(kernels),
                             _resolved_policy(cache_policy, profile, backend),
                             launch_geometries=tuple(launch_geometries))
        plan = _attach_q4(plan, q4_launches)
        by_id = _check_resources(plan, profile=profile)
        wipe = tuple(s.slot_id for s in plan.slots if s.storage is not StorageClass.WEIGHT_RO)
        epochs = tuple(_schedule(plan, by_id, building=True, auto_barriers=auto_barriers,
                                 cache_line_bytes=cache_line_bytes, profile=profile))
        segments = partition_segments(epochs, by_id, force_direct=force_direct)
        plan = replace(plan, epochs=epochs, segments=segments, wipe_slots=wipe)
        plan = replace(plan, plan_digest=compute_plan_digest(plan))
        verify_execution_plan(plan, cache_line_bytes=cache_line_bytes, q4_launches=q4_launches,
                              profile=profile, shared_prefix_slots=shared_prefix_slots,
                              codec_receipts=codec_receipts,
                              expected_codec_receipts=expected_codec_receipts,
                              wipe_contract=wipe_contract, strict_wipes=strict_wipes,
                              registry=registry, policy=policy)
        if schedule_dag_opt:
            from .dag_scheduler import reschedule_execution_plan

            return reschedule_execution_plan(
                plan, dag_profile_or_hw or profile, annotate_spans=True, layout_map=dag_layout_map,
                arena=dag_arena, eliminate_war=eliminate_war_aliases, allow_reorder=dag_allow_reorder,
                cost_guided=dag_cost_guided, preserve_pdl=dag_preserve_pdl, force_direct=force_direct,
                cache_line_bytes=cache_line_bytes or 128, profile=profile,
                shared_prefix_slots=shared_prefix_slots, codec_receipts=codec_receipts,
                expected_codec_receipts=expected_codec_receipts, wipe_contract=wipe_contract,
                strict_wipes=strict_wipes)
        return plan
    except VerificationError:
        raise
    except (AttributeError, TypeError, ValueError, KeyError, IndexError, OverflowError) as exc:
        raise VerificationError(f"invalid execution plan: {exc}") from exc


def _check_deleted_writes(actions, backing=None):
    """Check the last writer of every surviving read, including partial overwrites.

    Collect accesses in tape order per slot, without sorting, scanning prior
    writes or enumerating bytes. The general case is bounded by address width.
    """
    events = {}
    for deleted, access in actions:
        access = access.remap(backing)
        if not deleted:
            for slot, ranges in access.reads.items():
                if slot in events:
                    events[slot].extend((lo, hi, None) for lo, hi in ranges)
        for slot, ranges in access.writes.items():
            if deleted or slot in events:
                events.setdefault(slot, []).extend((lo, hi, deleted) for lo, hi in ranges)

    for accesses in events.values():
        require(all(0 <= start < end <= _ADDRESS_SPACE for start, end, _ in accesses),
                "byte range exceeds address space")
        # Equal-sized aligned tiles can only be identical or disjoint.
        size = accesses[0][1] - accesses[0][0]
        if all(end - start == size and start % size == 0 for start, end, _ in accesses):
            deleted_at = set()
            for start, _, value in accesses:
                if value is None:
                    require(start not in deleted_at, "live read after deleted write")
                elif value:
                    deleted_at.add(start)
                else:
                    deleted_at.discard(start)
            continue

        tree = False
        for lo, hi, value in accesses:
            if value is None:
                require(not _byte_ranges(tree, lo, hi), "live read after deleted write")
            else:
                tree = _byte_ranges(tree, lo, hi, value)


def _projection_writes(plan, sliced, launches):
    """Independently check the compact, contiguous FP32 projection ABI.

    This is the only checked executable recipe. No unimplemented side effect
    (including a finite check or state publication) can silently disappear.
    """
    spec = plan.physical.model
    c, cert = sliced.contract, sliced.certificate
    require(not any(mask for _, mask in cert.commits) and not sliced.state_reads
            and not any(mask for _, mask in cert.checks) and not cert.training_fingerprint,
            "unsupported state, safety or training action on specialized tape")
    require(len(sliced.windows) == 1 and c.streams == 1 and not c.parents,
            "unsupported executable work windows")
    window, = sliced.windows
    source = next(op for op in spec.ops if op.op_id == window.op_id)
    require(source.outputs and all(name == source.outputs[0].name or not mask for name, mask in c.roots),
            "unsupported output observation")
    return verify_projection_abi(plan, source, window, c.n, launches.get(source.op_id))


def verify_projection_abi(plan, source, window, n, op) -> LaunchNode:
    """Check the launch domain, storage extent and all executable arguments."""
    spec = plan.physical.model
    require(source.op is OpKind.Linear and len(source.outputs) == len(source.weights) == 1
            and source.inputs == ("x",) and not source.state_writes and not source.state_reads,
            "unsupported executable operation")
    y, = source.outputs
    weight = next(w for pack in spec.weight_packs for w in pack.weights if w.name == source.weights[0])
    width, k = weight.shape
    count = window.hi - window.lo
    attrs = dict(source.attrs)
    require(0 <= window.lo < window.hi <= n == spec.max_verify_m == plan.bucket_m
            and window == WorkWindow(source.op_id, window.lo, window.hi, (1 << window.hi) - (1 << window.lo))
            and y.dtype == weight.codec == "f32" and k == spec.d_model and spec.max_batch == 1
            and not weight.tied_to and not weight.alias_group and not attrs["bias"]
            and not attrs["rot128"] and not attrs["softcap"] and attrs["segments"] == (width,)
            and width % 16 == 0 and n * max(k, width) < 2**32
            and y.shape == (1, n, width) and y.strides == (n * width, width, 1),
            "unsupported output layout or fragmented work window")
    require(type(op) is LaunchNode and op.op_id == source.op_id and op.work_window == window
            and op.grid_policy is GridPolicy.FIXED and op.uses_rcb
            and op.grid == ((width + 63) // 64, count, 1) and op.threads == (64, 1, 1)
            and not (op.dispatch_threads or op.pdl_overlap or op.contention_relief or op.tg_mem_bytes),
            "missing or unmaterialized output launch")
    bindings = {b.arg_index: b for b in op.bindings}
    slots = {s.name: s.slot_id for s in plan.slots}
    require(slots.get(y.name) == plan.out_slot and len(bindings) == 4
            and plan.slots[plan.out_slot].nbytes == 4 * width * count
            and bindings.get(0) == BufferBinding(0, slots.get(source.inputs[0]), 4 * k * window.lo,
                                                 AccessMode.READ, 4 * k * count)
            and bindings.get(1) == BufferBinding(1, slots.get(weight.name), 0,
                                                 AccessMode.READ, 4 * k * width)
            and bindings.get(2) == BufferBinding(2, plan.out_slot, 0, AccessMode.WRITE, 4 * width * count)
            and bindings.get(3) == BufferBinding(3, slots.get("qwen4_ctrl"), 0, AccessMode.READ, 256),
            "missing or incomplete physical output or operand coverage")
    for arg, shape, storage in ((0, (n, k), StorageClass.EPISODE_RW),
                                (1, (width, k), StorageClass.WEIGHT_RO),
                                (2, (count, width), StorageClass.CTRL_IO)):
        slot = plan.slots[bindings[arg].slot_id]
        require(slot.storage is storage and slot.dtype == "f32" and slot.shape == shape
                and slot.nbytes == 4 * prod(shape), "incorrect projection storage")
    return op


def _expected_pruned_physical(physical, effects):
    """Build the exact surviving PhysicalPlan when dead ops are removed."""
    dead = {op_id for op_id, mask in effects if not mask}
    model = physical.model
    if not any(op.op_id in dead for op in model.ops):
        return physical
    visits = tuple(
        replace(v, ops=ops, sibling_epochs=tuple(
            kept for group in v.sibling_epochs
            if len(kept := tuple(name for name in group if name not in dead)) > 1))
        for v in model.visits
        if (ops := tuple(op for op in v.ops if op.op_id not in dead))
    )
    post_ops = tuple(op for op in model.post_ops if op.op_id not in dead)
    pruned_model = replace(model, visits=visits, post_ops=post_ops)
    choices = tuple(c for op, c in zip(model.ops, physical.choices, strict=True)
                    if op.op_id not in dead)
    proof = verify_static_isolation(pruned_model)
    require(not physical.counters, "cannot prune physical plan with counter reservations")
    return PhysicalPlan(pruned_model, choices, tuple(encoder_windows(pruned_model)),
                        (), proof.wipe_manifest, physical.persistent_handles)


def apply_causal_slice_to_plan(plan: ExecutionPlan, sliced_plan: CausalSlicePlan, *,
                               _reconstruct=None, profile=None) -> ExecutionPlan:
    """Lower a verified logical slice using a trusted backend emitter.

    Code implementing the backend is trusted. Neither a supplied tape, its
    digest, nor its work_window labels are a proof of logical ownership.
    Re-emit the dense reference from the model alone, match *every* action and
    artifact, and use only the corresponding concrete specialized launches.
    Layer 3 cannot import Layer 4 emitters. Without one we fail closed.
    """
    verify_execution_plan(plan, profile=profile, q4_launches=plan.q4_launches)
    require(plan.physical is not None, "missing physical ownership proof")
    verify_causal_slice_soundness(plan.physical.model, sliced_plan, sliced_plan.contract,
                                  sliced_plan.certificate)
    require(callable(_reconstruct), "unsupported executable ownership recipe")
    dense, emitted = _reconstruct(plan.physical.model, sliced_plan)
    require(plan == dense, "physical ownership mismatch with reconstructed dense tape")
    verify_execution_plan(emitted, profile=profile, q4_launches=emitted.q4_launches)
    cert = sliced_plan.certificate
    require(not any(mask for _, mask in cert.commits) and not sliced_plan.state_reads
            and not any(mask for _, mask in cert.checks) and not cert.training_fingerprint,
            "unsupported state, safety or training action on specialized tape")
    expected_physical = _expected_pruned_physical(plan.physical, cert.effects)
    require(emitted.physical == expected_physical and plan.bucket_m == emitted.bucket_m
            and plan.out_slot == emitted.out_slot
            and plan.rcb_slot == emitted.rcb_slot and plan.ltw_slab_slot == emitted.ltw_slab_slot
            and plan.wipe_slots == emitted.wipe_slots and len(plan.slots) == len(emitted.slots)
            and all(a == b or i == plan.out_slot and b.nbytes <= a.nbytes
                    and replace(a, nbytes=b.nbytes, shape=b.shape) == b
                    for i, (a, b) in enumerate(zip(plan.slots, emitted.slots))),
            "specialization changed resources outside the output allocation")
    emitted_ops = {op.op_id: op for e in emitted.epochs for op in e.ops}
    output = _projection_writes(emitted, sliced_plan, emitted_ops)
    source_op = next(op for op in plan.physical.model.ops if op.op_id == output.op_id)
    dense_window = WorkWindow(output.op_id, 0, sliced_plan.contract.n, sliced_plan.contract.all)
    kernels = {k.kernel_id: k for k in plan.kernels}
    effects = dict(sliced_plan.certificate.effects)
    retained, pending = set(), set()
    backing = _plan_backing(plan)
    actions, epochs = [], []
    removed = False
    for epoch in plan.epochs:
        keep = []
        for op in epoch.ops:
            source = op.work_window.op_id if op.work_window else op.op_id
            dead = source in effects and not effects[source]
            if op.op_id == output.op_id:
                require(source == op.op_id and type(op) is LaunchNode and op.kernel_id == output.kernel_id,
                        "incorrect output ownership")
                verify_projection_abi(plan, source_op, dense_window, sliced_plan.contract.n, op)
                op = output
            elif not dead:
                require(source not in effects or effects[source] == sliced_plan.contract.all,
                        "unsupported partial specialization of a launch or blit")
            if type(op) is LaunchNode:
                expanded = []
                access = _launch_bindings(plan, op, kernels, expanded=expanded, profile=profile)
                for slot_id, lo, hi, mode, _ in expanded:
                    if mode is AccessMode.ATOMIC_ADD:
                        require(not dead, "cannot remove an unproved counter participant")
                        access.reads.setdefault(slot_id, []).append((lo, hi))
            else:
                access = BufferEffects()
                _blit_effects(plan, op, access, backing=backing)
            require(op is output or plan.out_slot not in access.writes and plan.out_slot not in access.reads,
                    "incorrect physical output writer")
            actions.append((dead, access))
            if dead:
                require(plan.ltw_slab_slot not in access.reads and
                        all(plan.slots[i].storage is StorageClass.SCRATCH_TEMP for i in access.writes),
                        "cannot remove externally visible or counter participant")
                removed = True
                continue
            if type(op) is LaunchNode:
                retained.add(op.kernel_id)
            keep.append(op)
        if not keep:
            if epochs and epoch.pre_barrier is not BarrierKind.NONE:
                pending.add(type(epoch.ops[0]) is LaunchNode)
            continue
        compute = type(keep[0]) is LaunchNode
        barrier = epoch.pre_barrier
        if compute in pending or barrier is BarrierKind.PDL_OVERLAP and removed:
            barrier = BarrierKind.BLIT_TO_DISPATCH if compute else BarrierKind.DEVICE_RAW
            pending.discard(compute)
        epochs.append(replace(epoch, ops=tuple(keep), pre_barrier=barrier,
                              concurrent=epoch.concurrent and len(keep) > 1))
    survivors = {op.op_id: op for epoch in epochs for op in epoch.ops}
    require(survivors.get(output.op_id) is output, "missing physical output writer")
    require(survivors == emitted_ops and
            {k.kernel_id: k for k in emitted.kernels} == {key: kernels[key] for key in retained},
            "specialization changed surviving actions or kernel artifacts")
    _check_deleted_writes(actions, backing)
    return build_execution_plan(
        plan.bucket_m, emitted.slots, epochs, tuple(k for k in plan.kernels if k.kernel_id in retained),
        rcb_slot=plan.rcb_slot, out_slot=plan.out_slot, ltw_slab_slot=plan.ltw_slab_slot,
        physical=expected_physical, profile=profile, force_direct=all(s.kind != "icb" for s in plan.segments),
        launch_geometries=tuple(pair for pair in plan.launch_geometries if pair[0] in survivors),
        q4_launches={k: q for k, q in plan.q4_launches.items() if k in survivors},
    )


class IndexBudgetWindow(NamedTuple):
    active_start: int
    active_rows: int
    zero_dispatch: bool


def resolve_index_budget_window(budget: int, prefix: int, t: int) -> IndexBudgetWindow:
    """Resolve a ranking dispatch in original row coordinates at runtime."""
    _check_width("index budget, prefix and row count", (budget, prefix, t), 32)
    _check_width("index end position", (prefix + t,), 32)
    start = max(0, budget - prefix)
    return IndexBudgetWindow(start, max(0, t - start), prefix + t <= budget)


def select_shortlist_bucket(count: int) -> int:
    """Use static powers of two with at least one 64-lane tile."""
    _check_width("shortlist count", (count,), 32)
    bucket = max(64, 1 << (count - 1).bit_length())
    _check_width("shortlist bucket", (bucket,), 32)
    return bucket


@dataclass(frozen=True, slots=True)
class AlgebraicBinding:
    """Physical staging name and certified logical capacity in bytes."""
    rule_id: str
    operand: str
    slot: str
    capacity: int

    def to_dict(self):
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True, slots=True)
class FinalStateBinding(AlgebraicBinding):
    chain_only: bool
    dropped_intermediate_bytes: int


@dataclass(frozen=True, slots=True)
class IndexBudgetBinding(AlgebraicBinding):
    """Static threshold and its dispatch window for the certified contract."""
    budget: int
    active_start: int
    active_rows: int
    zero_dispatch: bool
    demand_mask: int


@dataclass(frozen=True, slots=True)
class ShortlistBinding(AlgebraicBinding):
    """Concatenate static IDs and FIFO IDs minus one, in order.

    Invalid and padding lanes use the sentinel pair and never index a weight.
    The score sentinel is spelled as a string for strict JSON serialization.
    """
    count: int
    bucket_n: int
    static_n: int
    ring_n: int
    vocab: int
    preserve_duplicates: bool = True
    invalid_id: int = -1
    invalid_score: str = "-inf"


def _algebraic_slot_claims(dense, emitted, exposure, sliced_plan):
    """Bind one physical name per logical owner, even when the emitter strips prefixes."""
    old = {s.name: s for s in dense.slots}
    new = {s.name: s for s in emitted.slots}
    require(new.keys() <= old.keys(), "uncertified new buffer")
    protected = set()
    for field in ("rcb_slot", "out_slot", "ltw_slab_slot"):
        i, j = getattr(dense, field), getattr(emitted, field)
        require((i == j == -1) or (i >= 0 and j >= 0 and dense.slots[i].name == emitted.slots[j].name),
                "changed control or output slot")
        if i >= 0:
            protected.add(dense.slots[i].name)

    def resolve(slot):
        return slot if slot in old else slot.partition(":")[2]

    sizes = dict(sliced_plan.allocations)
    claims, views, bindings, owners = {}, {}, [], set()
    for w in exposure.rewrites:
        if w.rule_id is AlgebraicRuleId.MASKED_DW:
            require(not w.slot and not w.capacity, "masked dW cannot claim storage")
            continue
        name = resolve(w.slot)
        require(name not in owners, "ambiguous physical ownership")
        owners.add(name)
        if w.rule_id in (AlgebraicRuleId.FINAL_STATE, AlgebraicRuleId.INDEX_BUDGET,
                         AlgebraicRuleId.SHORTLIST_DOT):
            require(name in old and not (w.slot in old and w.operand in old)
                    and name not in protected and old[name].storage is StorageClass.SCRATCH_TEMP
                    and old[name].nbytes == sizes[w.slot],
                    "invalid or ambiguous physical staging slot")
            target = new.get(name)
            base = (w.rule_id.value, w.operand, name, w.capacity)
            if w.rule_id is AlgebraicRuleId.FINAL_STATE:
                require(exposure.policy.chain_only is True and target is not None
                        and target.nbytes >= w.capacity > 0, "missing final state publication")
                bindings.append(FinalStateBinding(
                    *base, chain_only=True, dropped_intermediate_bytes=old[name].nbytes - target.nbytes))
            elif w.rule_id is AlgebraicRuleId.INDEX_BUDGET:
                demand, budget = w.dimensions
                c = sliced_plan.contract
                window = resolve_index_budget_window(budget, c.prefix, c.n)
                # The certificate intersects the budget suffix with observable rows.
                # A single dispatch cannot represent holes in that intersection.
                if demand:
                    start = (demand & -demand).bit_length() - 1
                    rows = demand.bit_count()
                    require(start >= window.active_start and demand.bit_length() <= c.n
                            and start + rows == demand.bit_length(), "unsupported index demand")
                else:
                    start, rows = window.active_start, 0
                bindings.append(IndexBudgetBinding(*base, budget, start, rows, not demand, demand))
            else:
                static_n, ring_n, vocab = w.dimensions
                count = static_n + ring_n
                bindings.append(ShortlistBinding(
                    *base, count=count, bucket_n=select_shortlist_bucket(count),
                    static_n=static_n, ring_n=ring_n, vocab=vocab))
            # Dispatch metadata alone never authorizes deleting writes
            # from a retained allocation. Only a zero-capacity claim can drop it.
            if target and replace(old[name], slot_id=target.slot_id) == target:
                continue
            require(w.rule_id is AlgebraicRuleId.FINAL_STATE or
                    (not w.capacity and target is None), "invalid dispatch storage claim")
        claims[name] = w
        if w.rule_id in (AlgebraicRuleId.PENDING_VIEW, AlgebraicRuleId.BROADCAST_VIEW,
                         AlgebraicRuleId.INDEX_VIEW):
            src = w.dimensions[0 if w.rule_id is AlgebraicRuleId.BROADCAST_VIEW else 1]
            views[name] = resolve("ssa:" + src)
    for name, slot in old.items():
        target = new.get(name)
        if target and replace(slot, slot_id=target.slot_id) == target:
            continue
        require(name in claims and name not in protected and slot.storage is not StorageClass.WEIGHT_RO,
                "uncertified physical slot change")
        size = claims[name].capacity
        if target is None:
            require(size == 0, "removed live allocation")
        else:
            require(0 < size <= target.nbytes < slot.nbytes and target.nbytes % 64 == 0
                    and target.align >= 64 and target.wipe_on_exit is True
                    and replace(slot, slot_id=target.slot_id, nbytes=target.nbytes,
                                shape=target.shape) == target, "invalid algebraic shrink")
    return old, claims, views, tuple(bindings)


def _algebraic_accesses(plan, old):
    """Normalize launch and blit intervals to dense slot IDs after compaction."""
    ids = {s.slot_id: old[s.name].slot_id for s in plan.slots}
    backing = _plan_backing(plan)
    for epoch in plan.epochs:
        for op in epoch.ops:
            access = BufferEffects()
            # Keep argument identity as well as aggregate effects. Swapping
            # two inputs must not disappear into a set of accessed slots.
            inputs = {}
            if type(op) is LaunchNode:
                bindings = op.bindings
                if op.uses_rcb:
                    bindings += (BufferBinding(RCB_BUFFER_INDEX, plan.rcb_slot, 0, AccessMode.READ),)
                for b in bindings:
                    reads = []
                    for lo, hi, mode, part in expand_binding_effects(plan.slots[b.slot_id], b):
                        interval = (lo, hi)
                        if mode is not AccessMode.READ:
                            access.writes.setdefault(b.slot_id, []).append(interval)
                        if mode is not AccessMode.WRITE:
                            access.reads.setdefault(b.slot_id, []).append(interval)
                            reads.append((ids[b.slot_id], interval, mode, part))
                    if reads:
                        inputs[b.arg_index] = tuple(reads) if b.spans else reads[0][:3]
            else:
                _blit_effects(plan, op, access, backing=backing)
                if type(op) is CopyNode:
                    inputs[0] = (ids[op.src_slot], access.reads[op.src_slot][0], AccessMode.READ)
            access.reads = {ids[i]: spans for i, spans in access.reads.items()}
            access.writes = {ids[i]: spans for i, spans in access.writes.items()}
            yield op, access, inputs


class _FinalPublication:
    """Track matching last writers in compact coordinates, including tiled journals."""

    def __init__(self, size, capacity):
        self.capacity = capacity
        self.tail = size - capacity
        self.missing = self.prefix_missing = True

    def write(self, prior, current):
        # A dense write invalidates its old publication even if the op was
        # removed. Only the same operation at the corresponding offset can
        # restore it. A compact overwrite also invalidates the other mapping.
        def update(tree, base):
            expected = [(max(0, lo - base), min(self.capacity, hi - base))
                        for lo, hi in prior if hi > base and lo < base + self.capacity]
            for lo, hi in expected:
                tree = _byte_ranges(tree, lo, hi, True)
            for lo, hi in current:
                tree = _byte_ranges(tree, lo, hi, current != expected)
            return tree

        require(all(hi <= self.capacity for _, hi in current), "out-of-range final state write")
        self.missing = update(self.missing, self.tail)
        self.prefix_missing = update(self.prefix_missing, 0)

    def read(self, span):
        require(self.complete(), "incomplete final state publication before read")
        lo, hi = span
        if (lo, hi) == (0, self.tail + self.capacity):
            return (0, self.capacity)
        if lo >= self.tail:
            return (lo - self.tail, hi - self.tail)
        # A full-journal producer can already expose the compact prefix.
        # An intervening tail-only write breaks that correspondence.
        require(hi <= self.capacity and not _byte_ranges(self.prefix_missing, lo, hi),
                "stale or out-of-range final state read")
        return span

    def complete(self):
        return not _byte_ranges(self.missing, 0, self.capacity)


def _check_algebraic_accesses(dense, emitted, old, claims, views):
    def span_writes(launch, plan):
        # Aggregate writes cannot distinguish a changed partition or argument.
        return {b.arg_index: (plan.slots[b.slot_id].name, b.byte_offset, b.spans)
                for b in launch.bindings if b.spans and any(s.access is not AccessMode.READ
                                                            for s in b.spans)}

    def proofs_by_op(plan):
        table = {}
        for epoch in plan.epochs:
            by_key = {(p.domain, old[plan.slots[p.slot_id].name].slot_id):
                      replace(p, slot_id=old[plan.slots[p.slot_id].name].slot_id)
                      for p in epoch.partition_proofs}
            for op in epoch.ops:
                table[op.op_id] = by_key
        return table

    def referenced_proofs(launch, plan, table):
        keys = {(s.partition[0], old[plan.slots[b.slot_id].name].slot_id)
                for b in launch.bindings for s in b.spans if s.partition is not None}
        return {k: table[launch.op_id].get(k) for k in keys}

    dense_proofs, emitted_proofs = proofs_by_op(dense), proofs_by_op(emitted)
    view_ids = {old[name].slot_id for name in views if name in old}
    claimed_ids = {old[name].slot_id for name in claims if name in old}
    finals = {old[name].slot_id: w.capacity for name, w in claims.items()
              if w.rule_id is AlgebraicRuleId.FINAL_STATE}
    redirects = {old[name].slot_id: old[src].slot_id for name, src in views.items()
                 if name in old and src in old}
    removed = {old[name].slot_id: w.before_ops[-1] for name, w in claims.items()
               if w.rule_id in (AlgebraicRuleId.INDEX_BUDGET, AlgebraicRuleId.SHORTLIST_DOT)}
    sources = {old[name].slot_id for name in views.values() if name in old and name not in views}
    dense_list = list(_algebraic_accesses(dense, old))
    dense_order = {op.op_id: idx for idx, (op, _, _) in enumerate(dense_list)}
    initialized, read = {}, set()
    survivors, emitted_ops, consumed = {}, {}, set()
    prev_idx = -1
    for op, access, inputs in _algebraic_accesses(emitted, old):
        key = op.op_id
        require(key in dense_order, "uncertified emitted operation")
        idx = dense_order[key]
        require(idx > prev_idx, "reordered execution operations")
        prev_idx = idx
        original = dense_list[idx][0]
        require(type(op) is type(original), "changed physical operation type")
        if type(op) is LaunchNode:
            require(span_writes(op, emitted) == span_writes(original, dense),
                    "changed physical write span")
        if type(op) is FillNode:
            require(op.value == original.value, "changed physical fill value")
        survivors[key] = access, inputs
        emitted_ops[key] = op
        require(view_ids.isdisjoint(access.writes), "write to immutable view")
        consumed.update(view_ids.intersection(access.reads))
        read.update(sources.intersection(access.reads))
        for i in sources.intersection(access.writes):
            spans = initialized.setdefault(i, _Ranges())
            for lo, hi in access.writes[i]:
                require(i not in read and not spans.overlaps(lo, hi), "overwritten view owner")
                spans.append((lo, hi))

    # A retained operation may have lost some of its writes. Mark the old
    # ranges deleted, then restore exactly the bytes written by the emitter.
    actions = []
    publications = {}
    for op, prior, inputs in dense_list:
        # Even a renamed consumer must use the source rather than stale
        # contents of a retained, formerly materialized view buffer.
        require(consumed.isdisjoint(prior.writes), "live read after deleted view write")
        current, actual = survivors.get(op.op_id, (None, None))
        if current is None:
            require(prior.writes.keys() <= (view_ids | claimed_ids),
                    "dropped unrelated physical write")
        else:
            require(current.writes.keys() <= prior.writes.keys(), "new physical write")
            for slot_id, spans in prior.writes.items():
                if slot_id not in (view_ids | claimed_ids):
                    require(current.writes.get(slot_id) == spans,
                            "dropped unrelated physical write")
            expected = {}
            for arg, value in inputs.items():
                multi = type(value[0]) is tuple
                entries = value if multi else (value,)
                if removed.get(entries[0][0]) == op.op_id:
                    continue
                mapped = []
                for i, span, mode, *partition in entries:
                    if i in finals:
                        require(i in publications, "uninitialized final state read")
                        span = publications[i].read(span)
                    mapped.append((redirects.get(i, i), span, mode, *partition))
                expected[arg] = tuple(mapped) if multi else mapped[0]
            require(actual == expected, "changed physical read dependency or span")
            if type(op) is LaunchNode:
                require(referenced_proofs(emitted_ops[op.op_id], emitted, emitted_proofs)
                        == referenced_proofs(op, dense, dense_proofs),
                        "changed physical partition proof")
            reads = BufferEffects()
            reads.reads = current.reads
            actions.append((False, reads))
        # Final-state writes have two coordinate systems. Check them here
        # and keep them out of the identity-mapped deleted-write check.
        for i in finals.keys() & prior.writes.keys():
            if i not in publications:
                publications[i] = _FinalPublication(dense.slots[i].nbytes, finals[i])
            spans = current.writes.pop(i, []) if current is not None else []
            publications[i].write(prior.writes.pop(i), spans)
        actions.append((True, prior))
        if current is not None:
            writes = BufferEffects()
            writes.writes = current.writes
            actions.append((False, writes))
    require(all(p.complete() for p in publications.values()),
            "incomplete final state publication")
    _check_deleted_writes(actions, _plan_backing(dense))


def _check_algebraic_source(plan, sliced_plan, exposure, allow_real_exact_bounded_fp, *, profile=None):
    require(type(allow_real_exact_bounded_fp) is bool, "invalid real-exact opt-in flag")
    verify_execution_plan(plan, profile=profile, q4_launches=plan.q4_launches)
    require(plan.physical is not None, "missing physical ownership proof")
    model = plan.physical.model
    require(type(exposure) is AlgebraicExposureCertificate and exposure.verified is True,
            "expected certified algebraic exposure")
    verify_algebraic_exposure_soundness(
        model, sliced_plan, sliced_plan.contract, exposure,
        allow_real_exact_bounded_fp=allow_real_exact_bounded_fp,
    )


def _check_algebraic_emission(plan, sliced_plan, exposure, emitted, *, profile=None):
    verify_execution_plan(emitted, profile=profile, q4_launches=emitted.q4_launches)
    require(emitted.physical is not None and emitted.physical.model == plan.physical.model
            and emitted.bucket_m == plan.bucket_m, "changed physical model or bucket")
    # The execution ABI wipes by slot ID. Expand those IDs using the emitted
    # capacities, including slack when an emitter retains a larger allocation.
    required = {}
    for slot in emitted.slots:
        if slot.storage is not StorageClass.WEIGHT_RO:
            require(slot.wipe_on_exit is True, "missing full-slot wipe")
            required[f"slot{slot.slot_id}"] = slot.nbytes
    _coverage(tuple(WipeSpan(f"slot{i}", 0, emitted.slots[i].nbytes)
                    for i in emitted.wipe_slots), required)
    old, claims, views, bindings = _algebraic_slot_claims(plan, emitted, exposure, sliced_plan)
    _check_algebraic_accesses(plan, emitted, old, claims, views)
    return bindings


def algebraic_plan_bindings(
    dense: ExecutionPlan, sliced_plan: CausalSlicePlan, exposure: AlgebraicExposureCertificate,
    emitted: ExecutionPlan, *, allow_real_exact_bounded_fp: bool = False, profile=None,
) -> tuple[AlgebraicBinding, ...]:
    """Describe checked staging and dispatch changes without extending the tape ABI.

    This inspects descriptors only. Execution admission additionally requires
    trusted backend reconstruction via apply_algebraic_exposure_to_plan.
    """
    _check_algebraic_source(dense, sliced_plan, exposure, allow_real_exact_bounded_fp, profile=profile)
    return _check_algebraic_emission(dense, sliced_plan, exposure, emitted, profile=profile)


def apply_algebraic_exposure_to_plan(
    plan: ExecutionPlan, sliced_plan: CausalSlicePlan, exposure: AlgebraicExposureCertificate,
    *, _reconstruct=None, allow_real_exact_bounded_fp: bool = False, profile=None,
) -> ExecutionPlan:
    """Admit only a backend reconstruction bound to the original dense tape."""
    _check_algebraic_source(plan, sliced_plan, exposure, allow_real_exact_bounded_fp, profile=profile)
    require(callable(_reconstruct), "unsupported executable ownership recipe")
    dense, emitted = _reconstruct(plan.physical.model, sliced_plan, exposure)
    require(plan == dense, "physical ownership mismatch with reconstructed dense tape")
    _check_algebraic_emission(plan, sliced_plan, exposure, emitted, profile=profile)
    return emitted
