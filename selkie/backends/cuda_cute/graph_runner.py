"""Immutable CUDA graph descriptions and single-episode graph owners."""
from __future__ import annotations

import ctypes as ct
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import wraps
from hashlib import sha256
from itertools import chain
from math import prod
import os
from pathlib import Path
import subprocess
import tempfile
from threading import Lock, RLock
from time import perf_counter_ns
import weakref

import numpy as np

from selkie.dsl import WorkWindow
from selkie.ir import AccessMode
from selkie.lower.execution_plan import (
    BufferBinding, BufferEffects, ExecutionPlan, LaunchNode, RCB_SIZE as _RCB_BYTES, RoundControlBlock,
    BoundedConditional, CudaResources, _physical_alias_sets, verify_execution_plan,
)
from selkie.lower.physical_ir import PhysicalPlan
from selkie.lower.plan import (
    CudaLaunch, cuda_launches, cuda_storage, cuda_tile_geometry, verify_cuda_geometry,
    verify_cuda_launch, verify_plan,
)
from selkie.ops import OpKind
from .causal_slice_lower import CudaCausalGuard, lower_cuda_causal_guard
from .emit import SUPPORTED_CUDA_ARCHES as _ARCHES, arch_sm_number, kernel_launch_geometry

CUDA_CONDITIONAL_MINIMUM = {"sm89": (12, 4), "sm90": (12, 4), "sm100": (12, 8), "sm103": (12, 9)}


def _conditional_arch(arch):
    return arch.replace("sm_", "sm").removesuffix("a") if isinstance(arch, str) else ""


_CUDA_ERROR_ILLEGAL_STATE = 401
CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 6
_PDL_ARCHES = ("sm90", "sm100", "sm103")
_COPY_MIN_SM = {"checked_zero_fill": 0, "cp_async_zero_fill": 80, "tma_zero_fill": 90}
_RCB = "__rcb__"
Slot = str | int


def supports_cuda_conditional_graph(arch, profile=None, cuda_version=None):
    from selkie.target import cuda_conditional_graph_supported
    return cuda_conditional_graph_supported(profile, arch=arch, driver_cuda_version=cuda_version)


def graph_cuda_source() -> str:
    return Path(__file__).with_name("graph.cu").read_text(encoding="utf-8")


class CudaGraphNodeKind(Enum):
    KERNEL = "kernel"
    MEMSET = "memset"
    MEMCPY = "memcpy"


@dataclass(frozen=True, slots=True)
class _Conv4:
    """Logical options which the launch grid alone cannot distinguish."""
    width: int
    dilation: int
    silu: bool
    bias: bool
    residual: bool
    heads: int
    tap_major: bool
    reverse: bool

    def check_args(self, args):
        if len(args) != 16:
            raise ValueError("expected the full CUDA convolution argument list")
        width, dilation, silu, bias, residual, dynamic, heads, major, reverse = args[7:]
        if (width.value != self.width or dilation.value != self.dilation or silu.value != self.silu
                or bool(bias.value) != self.bias or residual.value != self.residual
                or bool(dynamic.value) != bool(self.heads) or self.heads and heads.value != self.heads
                or major.value != self.tap_major or reverse.value != self.reverse):
            raise ValueError("CUDA convolution binding disagrees with model")


def _conv_options(model):
    weights = {w.name: w.shape for pack in model.weight_packs for w in pack.weights}
    shapes = {t.name: t.shape for op in model.ops for t in op.outputs}
    options = {}
    for op in model.ops:
        if op.op is not OpKind.CausalConv:
            continue
        attrs = dict(op.attrs)
        shape = op.outputs[0].shape
        d, bias = shape[-1], attrs["bias"]
        if (shapes.get(op.inputs[0]) != shape or len(op.weights) != 1 + bias
                or bias and weights[op.weights[1]] != (d,)):
            raise ValueError("invalid CUDA convolution input or bias")
        taps = weights[op.weights[0]]
        if taps not in ((4, d), (d, 4), (d, 1, 4)):
            raise ValueError("invalid CUDA convolution tap layout")
        heads = 0
        if attrs["dynamic_taps"]:
            extra = shapes.get(op.inputs[1], ())
            if not extra or extra[:-1] != shape[:-1] or extra[-1] % 4 or d % (extra[-1] // 4):
                raise ValueError("invalid CUDA convolution dynamic taps")
            heads = extra[-1] // 4
        options[op.op_id] = _Conv4(d, attrs.get("dilation", 1), attrs.get("act") == "silu",
                                   bias, attrs["res"], heads, taps == (4, d),
                                   attrs.get("tap_order", "reverse") == "reverse")
    return options


@dataclass(frozen=True, slots=True)
class CudaGraphNode:
    node_id: int
    kind: CudaGraphNodeKind
    op_id: str
    stream_id: int = 0
    kernel_name: str = ""
    grid: tuple[int, int, int] = (1, 1, 1)
    threads: tuple[int, int, int] = (128, 1, 1)
    shared_bytes: int = 0
    pdl_overlap: bool = False
    dst_slot: Slot | None = None
    src_slot: Slot | None = None
    offset: int = 0
    nbytes: int = 0
    value: int = 0
    src_offset: int = 0
    kernel_shape: tuple[int, ...] = ()
    split_k: int = 1
    deployment: CudaLaunch | None = None
    conv: _Conv4 | None = None
    causal_guard: CudaCausalGuard | None = field(default=None, repr=False)
    cuda: CudaResources | None = field(default=None, repr=False)
    conditional: BoundedConditional | None = field(default=None, repr=False)
    # Pointer factories need the renamed scratch offsets on optimized tapes.
    bindings: tuple[BufferBinding, ...] = field(default=(), repr=False)
    device_flag: tuple[int, int] | None = field(default=None, repr=False)
    route: str = field(default="", repr=False)
    workspace_bytes: int = field(default=0, repr=False)
    cache_policy: str = field(default="default", repr=False)
    kernel_cache_key: str | None = field(default=None, repr=False)

    @property
    def direct_write(self):
        return self.route == "direct"


@dataclass(frozen=True, slots=True)
class PdlProof:
    """Exact producer-to-consumer RAW spans on canonical backing slots."""
    src: str
    dst: str
    resources: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True, slots=True)
class CudaKernelBinding:
    """A trusted kernel factory and a post-replay reference comparison.

    The factory receives (node, slot_pointer) and returns a native address
    and ctypes arguments. The check receives (node, session) and must return
    True after comparing the device result to an independent reference.
    """
    grid: tuple[int, int, int]
    threads: tuple[int, int, int]
    shared_bytes: int
    factory: Callable
    reference_check: Callable
    deployment: CudaLaunch | None = None
    # These declarations certify the emitted code for the exact resource plan.
    # Sync must precede the first dependent access on every consumer CTA.
    supports_pdl_sync: bool = False
    copy_kind: str | None = None
    # A factory must opt in for this exact plan, including the scratch and
    # aliasing contract. Geometry alone cannot prove matching pointer effects.
    resource_plan_digest: str | None = None
    supports_pdl_trigger: bool = False  # Unconditional trigger on every producer CTA.
    step_outcome_arg: int | None = None
    cache_policy: str = "default"
    kernel_cache_key: str | None = None

    def __call__(self, node, slot_pointer):
        return self.factory(node, slot_pointer)


def validate_kernel_binding_geometry(node, binding):
    """Require an explicit match, including the shared-memory footprint."""
    if node.kind is not CudaGraphNodeKind.KERNEL:
        raise ValueError("binding requires a kernel node")
    from selkie.representation_contracts import resolve_cache_policy
    node_policy = getattr(node, "cache_policy", "default")
    node_key = getattr(node, "kernel_cache_key", None)
    if (resolve_cache_policy(getattr(binding, "cache_policy", "default"), "cuda") != node_policy or
            node_key is not None and getattr(binding, "kernel_cache_key", None) != node_key):
        raise ValueError("kernel cache policy or identity mismatch")
    if node.deployment is not None and node.deployment != getattr(binding, "deployment", None):
        raise ValueError(f"{node.op_id} binding must implement the verified deployment launch")
    if node.causal_guard is not None:
        copy_kind = getattr(binding, "copy_kind", None)
        if copy_kind != node.causal_guard.copy_kind:
            raise ValueError(f"{node.op_id} binding copy_kind disagrees with causal guard")
    for field in ("grid", "threads", "shared_bytes"):
        actual = getattr(binding, field, None)
        expected = getattr(node, field)
        if (type(actual) is not type(expected) or actual != expected
                or isinstance(actual, tuple) and any(type(d) is not int for d in actual)):
            raise ValueError(f"{node.op_id} binding geometry mismatch for {field}, expected {expected}")


def _validate_bindings(graph, bindings, *, require_reference=False):
    kernels = [node for node in graph.nodes if node.kind is CudaGraphNodeKind.KERNEL]
    if not kernels or bindings.keys() != {node.op_id for node in kernels}:
        raise ValueError("expected exactly one binding per kernel")
    pdl_consumers = {edge.dst_id for edge in graph.edges if edge.kind == "PDL_OVERLAP"}
    producers = {edge.src_id for edge in graph.edges if edge.kind == "PDL_OVERLAP"}
    for node in kernels:
        binding = bindings[node.op_id]
        validate_kernel_binding_geometry(node, binding)
        if node.node_id in pdl_consumers and getattr(binding, "supports_pdl_sync", False) is not True:
            raise ValueError(f"{node.op_id} PDL binding requires supports_pdl_sync")
        if (graph.certified_pdl and node.node_id in producers
                and getattr(binding, "supports_pdl_trigger", False) is not True):
            raise ValueError(f"{node.op_id} PDL binding requires supports_pdl_trigger on every CTA")
        if not callable(binding):
            raise TypeError("expected callable CUDA kernel binding")
        if require_reference and not callable(getattr(binding, "reference_check", None)):
            raise ValueError("live bindings require an independent reference check")


@dataclass(frozen=True, slots=True)
class CudaGraphEdge:
    src_id: int
    dst_id: int
    kind: str
    raw_pdl: bool = field(default=False, repr=False)


def _verify_decode_route(route, splits):
    if route not in ("direct", "split"):
        raise ValueError("invalid CUDA decode route")
    if route == "direct" and splits != 1:
        raise ValueError("direct decode requires flash_splits=1")


@dataclass(frozen=True, slots=True)
class CudaLoop:
    control_slot: int
    journal_slot: int
    result_slot: int
    max_iters: int
    requested: int
    context_left: int
    output_left: int
    resources: tuple[tuple[str, str], ...]
    step_outcome: tuple[str, int]


@dataclass(frozen=True, slots=True)
class CudaGraphPlan:
    arch: str
    bucket_m: int
    plan_digest: str
    nodes: tuple[CudaGraphNode, ...]
    edges: tuple[CudaGraphEdge, ...]
    wipe_spans: tuple[tuple[Slot, int, int], ...]
    has_pdl: bool
    concurrent_epochs: int
    stream_count: int = 2
    persistent_handles: tuple = ()
    is_topology_only: bool = True
    flash_splits: int = 16
    decode_route: str = field(default="split", kw_only=True)
    max_ctx: int = 4096
    removed_join_edges: int = 0
    profile_fingerprint: str | None = None
    certified_pdl: bool = False
    _required_edges: tuple[tuple[int, int, str], ...] = field(default=(), repr=False)
    _compiled_geometry: tuple = field(kw_only=True, repr=False)
    loop: CudaLoop | None = field(default=None, kw_only=True, repr=False)

    def __post_init__(self):
        if self.persistent_handles != () or self.stream_count != 2:
            raise ValueError("expected two streams and zero persistent handles")
        verify_cuda_launch(self.arch, self.bucket_m, self.flash_splits)
        _verify_decode_route(self.decode_route, self.flash_splits)
        if type(self.max_ctx) is not int or not 0 < self.max_ctx < 2**31:
            raise ValueError("invalid compiled CUDA context")
        if self.has_pdl and self.arch not in _PDL_ARCHES:
            raise ValueError("PDL requires SM90 or SM100 or SM103")
        if any(type(t) is not tuple for t in (self.nodes, self.edges, self.wipe_spans)):
            raise ValueError("expected immutable graph metadata")
        sizes = {}
        for slot, offset, size in self.wipe_spans:
            if (type(slot) not in (int, str) or slot in sizes or offset != 0
                    or type(size) is not int or not 0 < size < 2**63):
                raise ValueError("expected a single whole-slot wipe per mutable slot")
            sizes[slot] = size
        copies = 0
        for i, node in enumerate(self.nodes):
            if node.node_id != i or node.stream_id not in (0, 1):
                raise ValueError("invalid graph index or stream")
            if node.pdl_overlap and (not self.has_pdl or node.kind is not CudaGraphNodeKind.KERNEL):
                raise ValueError("PDL node without PDL support")
            if node.conditional is not None or node.cuda is not None:
                if (node.kind is not CudaGraphNodeKind.KERNEL or not self.profile_fingerprint
                        or self.arch not in CUDA_CONDITIONAL_MINIMUM
                        or node.cuda is not None and self.arch not in ("sm100", "sm103")):
                    raise ValueError("CUDA descriptor without matching compiled target")
                if node.cuda is not None and (node.cuda.arch != self.arch
                                              or node.cuda.dynamic_smem != node.shared_bytes):
                    raise ValueError("CUDA resource metadata disagrees with launch")
                if node.conditional is not None and (
                        self.has_pdl or node.causal_guard or sizes.get(node.conditional.counter_slot, 0) < 4):
                    raise ValueError("invalid conditional graph node")
            guard = node.causal_guard
            if guard is not None:
                if node.kind is CudaGraphNodeKind.MEMSET:
                    raise ValueError("causal_guard on MEMSET/FillNode is not supported")
                if (node.kind is not CudaGraphNodeKind.KERNEL
                        or guard.arch != self.arch or guard.bucket_m != self.bucket_m):
                    raise ValueError("causal guard requires a kernel with matching arch and bucket_m")
                if (guard.copy_kind not in _COPY_MIN_SM
                        or arch_sm_number(self.arch) < _COPY_MIN_SM[guard.copy_kind]):
                    raise ValueError("unsupported causal copy_kind for CUDA architecture")
                if node.src_slot is not None and node.dst_slot is not None:
                    size = guard.bucket_m * guard.row_bytes
                    if sizes.get(node.src_slot) != size or sizes.get(node.dst_slot) != size:
                        raise ValueError("causal copy requires whole source and destination buckets")
            if node.kind == CudaGraphNodeKind.KERNEL:
                verify_cuda_geometry(node.grid, node.threads, node.shared_bytes)
                if type(node.kernel_shape) is not tuple:
                    raise ValueError("invalid kernel dimensions")
                if node.route and node.route != self.decode_route:
                    raise ValueError("CUDA decode route disagrees with deployment")
                if self.decode_route == "direct" and (
                        node.kernel_name.startswith("selkie_flash_merge")
                        or node.direct_write and (node.workspace_bytes or node.kernel_shape[2:] != (1,))):
                    raise ValueError("direct decode cannot use a merge or split workspace")
                if node.kernel_shape:
                    if node.deployment and node.kernel_name.endswith("_tiled"):
                        required = cuda_tile_geometry(node.kernel_shape, node.deployment.policy.attention,
                                                      self.bucket_m)
                    else:
                        required = kernel_launch_geometry(node.kernel_name, node.kernel_shape,
                                                          split_k=node.split_k)
                    if (node.grid, node.threads, node.shared_bytes) != required:
                        raise ValueError(f"{node.op_id} disagrees with emitted kernel geometry")
                continue
            if (type(node.nbytes) is not int or node.nbytes <= 0 or type(node.value) is not int
                    or not 0 <= node.value <= 255):
                raise ValueError("invalid blit size or fill value")
            ranges = [(node.dst_slot, node.offset)]
            if node.kind == CudaGraphNodeKind.MEMCPY:
                if node.src_slot is None:
                    if node.nbytes != _RCB_BYTES or node.src_offset != 0 or node.offset != 0:
                        raise ValueError("invalid RCB copy")
                    copies += 1
                else:
                    if (node.src_slot == node.dst_slot
                            and abs(node.src_offset - node.offset) < node.nbytes):
                        raise ValueError("CUDA copies require disjoint ranges")
                    ranges.append((node.src_slot, node.src_offset))
            for slot, start in ranges:
                if (type(slot) not in (str, int) or type(start) is not int
                        or start < 0 or start + node.nbytes > sizes.get(slot, 0)):
                    raise ValueError("blit outside mutable slot")
        if copies != 1:
            raise ValueError("expected one staged round control block")
        for edge in self.edges:
            if not 0 <= edge.src_id < edge.dst_id < len(self.nodes):
                raise ValueError("invalid dependency")
            if edge.kind not in ("DEVICE_RAW", "EXEC_WAR", "PDL_OVERLAP", "BLIT_TO_DISPATCH"):
                raise ValueError("invalid edge kind")
            if (type(edge.raw_pdl) is not bool or edge.raw_pdl and edge.kind != "PDL_OVERLAP"
                    or self.certified_pdl and edge.kind == "PDL_OVERLAP" and not edge.raw_pdl):
                raise ValueError("invalid RAW PDL dependency")
            if edge.kind == "PDL_OVERLAP" and (
                    not self.has_pdl or not self.nodes[edge.dst_id].pdl_overlap
                    or self.nodes[edge.src_id].kind != CudaGraphNodeKind.KERNEL):
                raise ValueError("PDL dependency without kernel support")
        # A valid edge in isolation says nothing about a missing join input.
        # Preserve the lowering's complete ordering contract across plan edits.
        if (tuple((e.src_id, e.dst_id, e.kind) for e in self.edges) != self._required_edges
                or {e.dst_id for e in self.edges} != set(range(1, len(self.nodes)))):
            raise ValueError("CUDA graph dependencies disagree with compiled ordering")
        # The RCB and individual launches can be internally consistent yet
        # exceed the storage or row count chosen at lowering.
        if (self.arch, self.bucket_m, self.flash_splits, self.max_ctx, self.nodes, self.wipe_spans,
                self.profile_fingerprint, self.certified_pdl, self.plan_digest,
                self.decode_route, self.loop) != self._compiled_geometry:
            raise ValueError("CUDA graph allocations or launches disagree with compiled geometry")

    @property
    def rcb_slot(self):
        return next(n.dst_slot for n in self.nodes
                    if n.kind == CudaGraphNodeKind.MEMCPY and n.src_slot is None)


@dataclass(frozen=True, slots=True)
class CudaRoundReceipt:
    round_index: int
    gpu_us: float
    wall_us: float
    recaptures: int
    exec_updates: int
    rcb_epoch: int
    is_topology_only: bool = True


@dataclass(frozen=True, slots=True)
class CudaWipeReceipt:
    wiped_slots: int
    wiped_bytes: int
    verify_zero_status: int
    graph_destroyed: bool
    stream_destroyed: bool
    leaked_bytes: int
    passed: bool
    is_topology_only: bool = True


def _name(value):
    return str(getattr(value, "name", value))


def _storage(plan, deployment_storage=None):
    if isinstance(plan, PhysicalPlan):
        verify_plan(plan)
        # Deployment manifests also own materialized activations and split partials.
        if deployment_storage is None:
            return cuda_storage(plan)
        sizes = {name: size for name, _, size in deployment_storage[0]}
        # Flash merge writes one float per element even for logical BF16 outputs.
        if any(sizes.get(t.name, 0) < 4 * prod(t.shape) for op in plan.model.ops
               if op.op is OpKind.GQAAttention for t in op.outputs):
            raise ValueError("undersized CUDA flash merge output allocation")
        return deployment_storage

    physical = getattr(plan, "physical", None)
    if physical is not None:
        verify_plan(physical)
    sizes, slabs, ids = {}, [], set()
    for slot in plan.slots:
        key = slot.slot_id
        if type(key) not in (str, int) or key in ids:
            raise ValueError("duplicate or invalid slot")
        ids.add(key)
        storage = _name(slot.storage)
        if storage == "WEIGHT_RO":
            continue
        if not getattr(slot, "wipe_on_exit", True):
            raise ValueError("mutable storage must be wiped")
        sizes[key] = slot.nbytes
        if storage == "LTW_SLAB":
            slabs.append(key)
    wipe = tuple(plan.wipe_slots)
    if set(wipe) != sizes.keys() or len(wipe) != len(sizes):
        raise ValueError("wipe_slots must cover exactly the mutable slots")
    rcb = getattr(plan, "rcb_slot", _RCB)
    if rcb == _RCB and rcb not in ids:
        sizes[rcb] = _RCB_BYTES
    if type(rcb) not in (str, int) or sizes.get(rcb, 0) < _RCB_BYTES:
        raise ValueError("missing or undersized RCB")
    slab = getattr(plan, "ltw_slab_slot", None)
    if slab in sizes and slab not in slabs:
        slabs.append(slab)
    if (getattr(plan, "counters", ()) or getattr(physical, "counters", ())) and not slabs:
        raise ValueError("missing LTW slab")
    return (tuple((key, 0, size) for key, size in sizes.items()),
            [(key, 0, sizes[key]) for key in slabs], rcb)


def _lower_guard(op, window, slots, arch, bucket_m):
    # A projection may bind only the dispatched rows of a full input bucket.
    slot = slots.get(getattr(op, "src_slot", None))
    if slot is None and getattr(op, "bindings", None):
        reads = [b for b in op.bindings if b.access is AccessMode.READ and b.slot_id in slots
                 and _name(slots[b.slot_id].storage) not in ("CTRL_IO", "LTW_SLAB")]
        if len(reads) == 1:
            binding = reads[0]
            source = slots[binding.slot_id]
            stride, remainder = divmod(source.nbytes, bucket_m)
            start = binding.byte_offset
            end = start + binding.nbytes if binding.nbytes else source.nbytes
            if not remainder and (start, end) in ((0, source.nbytes), (stride * window.lo, stride * window.hi)):
                slot = source
    if slot is None:
        slot = slots.get(getattr(op, "dst_slot", None))
    # An unknown or uneven layout cannot establish vector-copy alignment.
    row_bytes = slot.nbytes // bucket_m if slot is not None and slot.nbytes % bucket_m == 0 else 1
    return lower_cuda_causal_guard(
        window, arch=arch, bucket_m=bucket_m, row_bytes=getattr(op, "row_bytes", row_bytes),
        base_ptr=getattr(op, "base_ptr", getattr(slot, "align", 4096)),
    )


def _validated_windows(epochs, physical, overrides):
    if overrides is not None and not isinstance(overrides, Mapping):
        raise ValueError("expected a mapping of causal windows")
    windows = {} if overrides is None else dict(overrides)
    for key, window in windows.items():
        if type(window) is not WorkWindow or window.op_id != key:
            raise ValueError("causal override requires a matching WorkWindow")
    pending = set(windows)
    for epoch in epochs:
        for op in epoch.op_ids if physical else epoch.ops:
            key = str(getattr(op, "op_id", op))
            existing = getattr(op, "work_window", None)
            if key in windows:
                pending.discard(key)
                window = windows[key]
                if existing is not None and (window.lo < existing.lo or window.hi > existing.hi
                                             or window.mask & ~existing.mask):
                    raise ValueError("causal override expands existing work window")
            if hasattr(op, "slot_id") and (existing is not None or key in windows):
                raise ValueError("causal_guard on MEMSET/FillNode is not supported")
    if pending:
        raise ValueError("unknown causal override op_id")
    return windows


def graph_topology(graph: CudaGraphPlan) -> dict[str, int]:
    """ASAP dependency levels describe available work, never measured overlap."""
    levels = [0] * len(graph.nodes)
    for edge in sorted(graph.edges, key=lambda e: e.dst_id):
        levels[edge.dst_id] = max(levels[edge.dst_id], 1 + levels[edge.src_id])
    widths = Counter(levels).values()
    return dict(node_count=len(levels), edge_count=len(graph.edges),
                concurrent_windows=sum(w > 1 for w in widths), max_width=max(widths),
                removed_join_edges=graph.removed_join_edges,
                unnecessary_join_edges_removed=graph.removed_join_edges)


def _bound_graph(graph, bindings):
    """Restore a full order before instantiation for opaque pointer factories."""
    if graph.loop is not None:
        if not bindings or any(getattr(bindings.get(name), "resource_plan_digest", None) != digest
                               for name, digest in graph.loop.resources):
            raise ValueError("loop requires exact phase binding provenance")
        name, arg = graph.loop.step_outcome
        if getattr(bindings.get(name), "step_outcome_arg", None) != arg:
            raise ValueError("missing StepOutcome kernel binding")
        _validate_bindings(graph, bindings, require_reference=True)
        return graph
    if bindings is None and not graph.has_pdl:
        return graph
    bindings = bindings or {}
    exact = (bindings.keys() == {n.op_id for n in graph.nodes if n.kind is CudaGraphNodeKind.KERNEL}
             and all(getattr(b, "resource_plan_digest", None) == graph.plan_digest
                     for b in bindings.values()))
    if any(n.conditional for n in graph.nodes) and not exact:
        raise ValueError("conditional graphs require exact binding provenance")
    if exact and (not graph.has_pdl or graph.certified_pdl):
        return graph
    if not graph.has_pdl and not graph.removed_join_edges and not graph.concurrent_epochs:
        return graph
    if bindings and graph.has_pdl and not graph.certified_pdl:
        # Legacy topology previews have no physical byte-range proof.
        _validate_bindings(graph, bindings)
    nodes = tuple(replace(n, pdl_overlap=False) for n in graph.nodes)
    edges = [CudaGraphEdge(e.src_id, e.dst_id, "DEVICE_RAW") if e.kind == "PDL_OVERLAP" else e
             for e in graph.edges]
    existing = {(e.src_id, e.dst_id) for e in edges}
    for a, b in zip(graph.nodes, graph.nodes[1:]):
        if (a.node_id, b.node_id) not in existing:
            kernels = a.kind is b.kind is CudaGraphNodeKind.KERNEL
            edges.append(CudaGraphEdge(a.node_id, b.node_id,
                                       "DEVICE_RAW" if kernels else "BLIT_TO_DISPATCH"))
    return _graph_plan(graph.plan_digest, graph.arch, graph.bucket_m, False, nodes, edges,
                       graph.wipe_spans, 0, graph.flash_splits, graph.max_ctx,
                       fingerprint=graph.profile_fingerprint, decode_route=graph.decode_route)


@dataclass(frozen=True, slots=True)
class _ChildLaunch:
    """Internal contract for child graphs with explicit scratch ownership."""
    op_id: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]


def _execution_resources(plan):
    """Split each slot at binding boundaries so partial overwrites retire only
    the matching readers. Reuse the verifier's counter and tail conventions.
    """
    accesses, cuts = {}, defaultdict(set)
    groups, _ = _physical_alias_sets(plan)
    backing = {slot: group[0] for group in groups for slot in group}
    for epoch in plan.epochs:
        for op in epoch.ops:
            effects = BufferEffects()
            if isinstance(op, LaunchNode):
                if not op.bindings or op.conditional is not None or epoch.partition_proofs:
                    continue
                for binding in op.bindings:
                    effects.add_binding(plan.slots[binding.slot_id], binding)
                if op.uses_rcb:
                    effects.reads.setdefault(plan.rcb_slot, []).append((0, _RCB_BYTES))
            elif hasattr(op, "src_slot"):
                effects.reads[op.src_slot] = [(op.src_off, op.src_off + op.nbytes)]
                effects.writes[op.dst_slot] = [(op.dst_off, op.dst_off + op.nbytes)]
            else:
                effects.writes[op.slot_id] = [(op.offset, op.offset + op.nbytes)]
            accesses[op.op_id] = effects
            for slots in (effects.reads, effects.writes):
                for slot, intervals in slots.items():
                    for lo, hi in intervals:
                        cuts[backing.get(slot, slot)].update((lo, hi))
    boundaries = {slot: sorted(values) for slot, values in cuts.items()}

    def pieces(ranges):
        result = set()
        for slot, intervals in ranges.items():
            base = backing.get(slot, slot)
            points = boundaries[base]
            for lo, hi in intervals:
                for i in range(bisect_left(points, lo), bisect_left(points, hi)):
                    result.add((base, points[i], points[i + 1]))
        return result

    return {name: (pieces(e.reads), pieces(e.writes)) for name, e in accesses.items()}


def _resources(plan):
    if isinstance(plan, ExecutionPlan):
        return _execution_resources(plan)
    if isinstance(plan, PhysicalPlan):
        # Model outputs are SSA values. Multiple state names may share a mutable
        # allocation. Split partials are private to the op and ordered by stage.
        state = {s.name: ("state", s.alias_group or s.name) for s in plan.model.state_slots}
        return {op.op_id: (set(op.inputs) | {state[s] for s in op.state_reads},
                           {t.name for t in op.outputs} | {state[s] for s in op.state_writes})
                for op in plan.model.ops}
    # Generic geometry (or objects that merely resemble bindings) cannot
    # certify disjointness. Only the private child graph ABI can opt in.
    return {op.op_id: (set(op.reads), set(op.writes)) for e in plan.epochs for op in e.ops
            if type(op) is _ChildLaunch and op.writes}


class _GraphDependencies:
    def __init__(self, upload):
        self.fence = (upload,)
        self.last_writer = {}
        self.outstanding_readers = defaultdict(set)

    def parents(self, reads, writes):
        raw = defaultdict(set)
        for x in reads:
            if x in self.last_writer:
                raw[self.last_writer[x]].add(x)
        waw = {self.last_writer[x] for x in writes if x in self.last_writer}
        war = {node for x in writes for node in self.outstanding_readers.get(x, ())}
        producers = waw | raw.keys()
        completion = war | waw
        pure = {src: spans for src, spans in raw.items() if src not in completion}
        return tuple(sorted(producers | war)) or self.fence, war - producers, pure

    def publish(self, terminal, reads, writes):
        for x in writes:
            self.last_writer[x] = terminal
            self.outstanding_readers.pop(x, None)
        for x in reads - writes:
            self.outstanding_readers[x].add(terminal)

    def full_fence(self, terminals):
        self.fence = terminals
        self.last_writer.clear()
        self.outstanding_readers.clear()


def _coalesce(intervals):
    result = []
    for slot, lo, hi in sorted(intervals):
        if result and result[-1][0] == slot and result[-1][2] == lo:
            result[-1] = slot, result[-1][1], hi
        else:
            result.append((slot, lo, hi))
    return tuple(result)


def _proofs(plan, claims):
    if type(claims) is not tuple or claims and type(plan) is not ExecutionPlan:
        raise ValueError("expected immutable PDL proofs for a verified execution plan")
    proofs = {}
    if not claims:
        return proofs
    groups, _ = _physical_alias_sets(plan)
    backing = {slot: group[0] for group in groups for slot in group}
    for p in claims:
        if (type(p) is not PdlProof or type(p.src) is not str or type(p.dst) is not str
                or (p.src, p.dst) in proofs or type(p.resources) is not tuple or not p.resources):
            raise ValueError("invalid or duplicate PDL proof")
        for span in p.resources:
            if (type(span) is not tuple or len(span) != 3 or any(type(x) is not int for x in span)
                    or not 0 <= span[0] < len(plan.slots)
                    or not 0 <= span[1] < span[2] <= plan.slots[span[0]].nbytes):
                raise ValueError("invalid PDL proof range")
        proofs[p.src, p.dst] = _coalesce((backing.get(slot, slot), lo, hi)
                                         for slot, lo, hi in p.resources)
    return proofs


def emit_cuda_subgraph(program, target=None):
    """Emit CUDA source without initializing a driver."""
    from selkie.codegen import emit_cuda

    return emit_cuda(program, "cuda" if target is None else target)


def _device_flags(plan):
    """Bind a compact IF to the classifier's flag, never to the private latch."""
    published, flags = {}, {}
    kernels = {k.kernel_id: k for k in plan.kernels}
    for epoch in plan.epochs:
        for op in epoch.ops:
            if not isinstance(op, LaunchNode):
                slot = op.slot_id if hasattr(op, "slot_id") else op.dst_slot
                published.pop(slot, None)
                continue
            kernel = kernels[op.kernel_id]
            effects = BufferEffects()
            for binding in op.bindings:
                effects.add_binding(plan.slots[binding.slot_id], binding)
            c = op.conditional
            if c and c.predicate == "device_counter":
                owner = kernel.run_owner
                layout = kernel.source_key.rsplit(":", 1)[0]
                candidates = [slot for slot in published if published[slot] == layout
                              and any(lo == 0 and hi >= 24 for lo, hi in effects.reads.get(slot, ()))]
                if (c.kind != "IF" or c.first_row != 0 or owner not in (0, 1)
                        or len(candidates) != 1):
                    raise ValueError("device_counter requires a classified compact table and run owner")
                flags[op.op_id] = (candidates[0], 16 + 4 * owner)
            for slot, spans in effects.writes.items():
                if any(lo < 24 for lo, hi in spans):
                    published.pop(slot, None)
                    if (kernel.classify_cutoff is not None and kernel.source_key.startswith("compact-v1:")
                            and plan.slots[slot].name == "compact_tiles"
                            and any(lo == 0 and hi >= 24 for lo, hi in spans)):
                        published[slot] = kernel.source_key.rsplit(":", 1)[0]
    return flags


def build_cuda_graph_plan(plan, *, arch="sm89", bucket_m=None, pdl_overlap=False, pdl_raw: bool = False,
                          flash_splits: int | None = None, decode_route: str = "split",
                          causal_windows: Mapping[str, WorkWindow] | None = None,
                          explicit_dag: bool = True, profile=None, pdl_proofs=(), cuda_version=None,
                          schedule_dag_opt: bool = False, eliminate_war_aliases: bool = True,
                          dag_layout_map=None) -> CudaGraphPlan:
    from selkie.lower.dsl import TargetLoweringReport

    if type(pdl_overlap) is not bool or type(pdl_raw) is not bool:
        raise ValueError("expected boolean PDL flags")
    arch = arch.replace("sm_", "sm") if isinstance(arch, str) else arch
    deployment = deployment_storage = None
    if isinstance(plan, TargetLoweringReport):
        deployment = plan.cuda_launches
        deployment_storage = plan.cuda_storage
        if (not deployment or flash_splits not in (None, plan.flash_splits)
                or next(iter(deployment.values()))[0].arch != arch):
            raise ValueError("CUDA graph disagrees with deployment target or geometry")
        flash_splits = plan.flash_splits
        pdl_overlap = any(stages[-1].policy.pdl_trigger for stages in deployment.values())
        plan = plan.physical_plan
    if (pdl_overlap or pdl_raw) and arch not in _PDL_ARCHES:
        raise ValueError("PDL requires SM90 or SM100 or SM103")
    fingerprint = None
    if profile is not None:
        from selkie.schedule import schedule_arch, schedule_backend
        from selkie.target import TargetProfile
        if (type(profile) is not TargetProfile or schedule_backend(profile) != "cuda_cute"
                or schedule_arch(profile) != arch
                or pdl_overlap and not profile.has_pdl):
            raise ValueError("CUDA graph target mismatch")
        fingerprint = profile.key.fingerprint_sha256()
    tape = isinstance(plan, ExecutionPlan)
    artifacts = {}
    device_flags = {}
    if tape:
        verify_execution_plan(plan, profile=profile)
        if plan.cache_policy == "stream_nt":
            raise ValueError("CPU streaming policy on CUDA graph")
        if schedule_dag_opt:
            from selkie.lower.dag_scheduler import reschedule_execution_plan

            plan = reschedule_execution_plan(
                plan, annotate_spans=True, layout_map=dag_layout_map, profile=profile,
                eliminate_war=eliminate_war_aliases, cost_guided=False)
        artifacts = {k.kernel_id: k.cuda for k in plan.kernels}
        if any(getattr(op, "conditional", None) for e in plan.epochs for op in e.ops):
            if profile is None or not supports_cuda_conditional_graph(arch, profile, cuda_version):
                raise ValueError("unsupported CUDA conditional target")
            if pdl_overlap or pdl_raw or pdl_proofs or causal_windows:
                raise ValueError("conditional graph cannot use PDL or external work windows")
            device_flags = _device_flags(plan)
    proofs = _proofs(plan, pdl_proofs)
    if proofs and (not explicit_dag or not pdl_overlap):
        raise ValueError("PDL proofs require explicit DAG and overlap")
    physical = isinstance(plan, PhysicalPlan)
    width = plan.model.max_verify_m if physical else getattr(plan, "bucket_m", None)
    if bucket_m is None:
        bucket_m = 4 if width is None else width
    elif width is not None and bucket_m != width:
        raise ValueError("CUDA bucket_m disagrees with verified plan width")
    splits = getattr(plan, "flash_splits", 16) if flash_splits is None else flash_splits
    verify_cuda_launch(arch, bucket_m, splits)
    _verify_decode_route(decode_route, splits)
    if getattr(plan, "persistent_handles", ()) != ():
        raise ValueError("persistent handles forbidden")
    spans, clears, rcb = _storage(plan, deployment_storage)
    epochs = plan.windows if physical else plan.epochs
    windows = _validated_windows(epochs, physical, causal_windows)
    slots = None
    nodes, edges = [], []
    frontier = ()
    concurrent = 0
    kind = CudaGraphNodeKind

    # Synthetic topology previews retain the old opt-in labels. They cannot
    # authorize native bindings, even with a matching digest.
    preview = not tape and not deployment and not any(
        isinstance(op, (_ChildLaunch, LaunchNode)) or hasattr(op, "bindings")
        for e in epochs for op in getattr(e, "ops", ()))

    def append(node, parents, barrier, *, requested=False, war=(), waits=None, promoted=()):
        # Decide per edge so blits always stay fenced, including the RCB upload.
        overlap = False
        for parent in parents:
            dependency = (waits or {}).get(parent, "EXEC_WAR" if parent in war else barrier)
            raw_pdl = False
            if nodes[parent].kind != kind.KERNEL or node.kind != kind.KERNEL:
                dependency = "BLIT_TO_DISPATCH"
            elif parent in promoted:
                dependency = "PDL_OVERLAP"
                raw_pdl = overlap = True
            elif preview and pdl_overlap and (
                    barrier == "EXEC_WAR"
                    or (barrier == "PDL_OVERLAP" and requested)
                    or (barrier == "DEVICE_RAW" and (pdl_raw or requested))):
                dependency = "PDL_OVERLAP"
                raw_pdl = barrier != "EXEC_WAR" and (pdl_raw or requested)
                overlap = True
            elif barrier == "PDL_OVERLAP":
                # An explicit PDL fence can carry visibility. Preserve it when disabled.
                dependency = "DEVICE_RAW"
            edges.append(CudaGraphEdge(parent, node.node_id, dependency, raw_pdl))
        nodes.append(replace(node, pdl_overlap=True) if overlap else node)
        return node.node_id

    for key, offset, size in clears:
        clear = CudaGraphNode(len(nodes), kind.MEMSET, "ltw_clear",
                              dst_slot=key, offset=offset, nbytes=size)
        frontier = (append(clear, frontier, "BLIT_TO_DISPATCH"),)
    copy = CudaGraphNode(len(nodes), kind.MEMCPY, "rcb_upload", 1, dst_slot=rcb, nbytes=_RCB_BYTES)
    frontier = (append(copy, frontier, "BLIT_TO_DISPATCH"),)

    schedules = {}
    if physical:
        conv = _conv_options(plan.model)
        launches = deployment or cuda_launches(plan, arch, bucket_m, splits, profile,
                                                decode_route=decode_route)
        for op_id, stages in launches.items():
            schedules[op_id] = tuple(
                CudaGraphNode(-1, kind.KERNEL, k.op_id, kernel_name=k.kernel_name, grid=k.grid,
                              threads=k.threads, shared_bytes=k.shared_bytes,
                              kernel_shape=k.kernel_shape, split_k=k.split_k,
                              route=k.route, workspace_bytes=k.workspace_bytes,
                              deployment=k if deployment else None, conv=conv.get(op_id))
                for k in stages)

    def grid(op):
        if physical:
            return schedules[op][0].grid
        dims = tuple(getattr(op, "grid", (1, 1, 1)))
        if getattr(op, "dispatch_threads", False):
            # CUDA always launches full blocks. Bound kernels guard tail lanes.
            return tuple((size + block - 1) // block
                         for size, block in zip(dims, op.threads, strict=True))
        return dims

    completed = {}
    resources = _resources(plan) if explicit_dag else {}
    opted_in = {op.op_id for e in epochs for op in getattr(e, "ops", ())
                if type(op) is LaunchNode and op.pdl_overlap}
    validated = []
    deps = _GraphDependencies(frontier[0])
    legacy_frontier = frontier
    removed = 0
    for epoch in epochs:
        ops = tuple(epoch.op_ids if physical else epoch.ops)
        if not ops:
            continue
        fork = epoch.concurrent and len(ops) >= 2
        if fork:
            concurrent += 1
            ops = sorted(ops, key=lambda op: prod(grid(op)))
        barrier = _name(getattr(epoch, "pre_barrier", "NONE"))
        if barrier not in ("NONE", "EXEC_WAR", "DEVICE_RAW", "PDL_OVERLAP", "BLIT_TO_DISPATCH"):
            raise ValueError("unknown graph dependency")
        # A verified slot-scoped RAW/WAR fence is realized by the actual
        # conflicting byte ranges. Other explicit fences cover the frontier.
        scoped = (isinstance(plan, ExecutionPlan) and epoch.barrier_slots
                  and barrier in ("EXEC_WAR", "DEVICE_RAW"))
        precise = ((barrier in ("NONE", "PDL_OVERLAP") or scoped)
                   and all(getattr(op, "op_id", op) in resources for op in ops))
        if precise and scoped:
            touched = {slot for op in ops for spans_for_op in resources[op.op_id]
                       for slot, _, _ in spans_for_op}
            # A manually added fence may name resources not represented by the
            # dispatches. Do not infer a narrower scope for such a fence.
            precise = set(epoch.barrier_slots) <= touched
        siblings = []
        consumed = set()
        for index, op in enumerate(ops):
            stream = index % 2 if fork else 0
            label = str(getattr(op, "op_id", op))
            dependency = (barrier if not precise and barrier != "NONE" and (fork or index == 0)
                          else "DEVICE_RAW")
            requested = bool(getattr(op, "pdl_overlap", False))
            if (requested or dependency == "PDL_OVERLAP") and arch not in _PDL_ARCHES:
                raise ValueError("PDL requires SM90 or SM100 or SM103")
            if dependency == "PDL_OVERLAP" and not requested:
                raise ValueError("PDL_OVERLAP epoch requires opted-in pdl_overlap consumer")
            window = windows.get(label, getattr(op, "work_window", None))
            guard = None
            if window is not None:
                if slots is None:
                    slots = {} if physical else {
                        s.slot_id: s for s in plan.slots
                        if s.slot_id != rcb and _name(s.storage) != "WEIGHT_RO"
                    }
                guard = _lower_guard(op, window, slots, arch, bucket_m)
            if (guard is not None and not hasattr(op, "kernel_id")
                    and getattr(op, "src_slot", None) is not None
                    and getattr(op, "dst_slot", None) is not None):
                size = bucket_m * guard.row_bytes
                if (getattr(op, "src_off", 0) or getattr(op, "dst_off", 0)
                        or getattr(op, "nbytes", size) != size):
                    raise ValueError("causal copy requires whole buckets")
                node = _zero_fill_node(len(nodes), label, stream, guard, op.src_slot, op.dst_slot)
            elif guard is None and hasattr(op, "src_slot"):
                if op.src_slot is None:
                    raise ValueError("missing copy source")
                node = CudaGraphNode(len(nodes), kind.MEMCPY, label, stream,
                                     dst_slot=op.dst_slot, src_slot=op.src_slot,
                                     offset=op.dst_off, src_offset=op.src_off, nbytes=op.nbytes)
            elif hasattr(op, "slot_id"):
                node = CudaGraphNode(len(nodes), kind.MEMSET, label, stream, dst_slot=op.slot_id,
                                     offset=op.offset, nbytes=op.nbytes, value=getattr(op, "value", 0))
            elif physical:
                node = replace(schedules[op][0], node_id=len(nodes), stream_id=stream, causal_guard=guard)
            else:
                kernel = str(getattr(op, "kernel_id", label))
                threads = tuple(getattr(op, "threads", (128, 1, 1)))
                node = CudaGraphNode(len(nodes), kind.KERNEL, label, stream, kernel,
                                     grid(op), threads, getattr(op, "tg_mem_bytes", 0),
                                     dst_slot=getattr(op, "dst_slot", None) if guard else None,
                                     src_slot=getattr(op, "src_slot", None), causal_guard=guard,
                                     cuda=artifacts.get(kernel),
                                     conditional=op.conditional if tape else None,
                                     device_flag=device_flags.get(label),
                                     cache_policy=plan.cache_policy if tape else "default",
                                     kernel_cache_key=(plan.kernel_cache_key(kernel)
                                                       if tape and plan.cache_policy != "default" else None),
                                     bindings=op.bindings if tape and schedule_dag_opt else ())
            if profile is not None and node.kind == kind.KERNEL:
                verify_cuda_geometry(node.grid, node.threads, node.shared_bytes, profile)
            parents, war, raw = deps.parents(*resources[label]) if precise else (frontier, (), {})
            waits, candidates = {}, set()
            if deployment:
                policy = deployment[op][0].policy
                for edge in policy.waits:
                    for name in edge.producers:
                        if name not in completed:
                            raise ValueError("unordered CUDA deployment dependency")
                        src = completed[name]
                        if edge.kind == "pdl_overlap":
                            if not nodes[src].deployment.policy.pdl_trigger:
                                raise ValueError("PDL producer lacks the trigger protocol")
                            candidates.add(src)
                        waits[src] = "EXEC_WAR" if edge.kind == "barrier_war" else "DEVICE_RAW"
                parents = tuple(dict.fromkeys((*parents, *waits)))
            elif tape and requested:
                for src, ranges in raw.items():
                    pair = nodes[src].op_id, label
                    if pair in proofs and pair[0] in opted_in:
                        coverage = _coalesce(ranges)
                        if proofs[pair] == coverage:
                            candidates.add(src)
                        elif all(any(slot == base and a <= lo < hi <= b for base, a, b in coverage)
                                 for slot, lo, hi in proofs[pair]):
                            # A valid subset cannot synchronize the other bytes.
                            # Keep the entire dependency as a completion edge.
                            del proofs[pair]
            promoted = set()
            for src in sorted(candidates):
                if src not in raw:
                    continue
                if (epoch.concurrent or len(ops) != 1 or node.kind is not kind.KERNEL
                        or nodes[src].kind is not kind.KERNEL or nodes[src].causal_guard or guard
                        or nodes[src].conditional or node.conditional):
                    raise ValueError("PDL requires a certified singleton kernel consumer")
                promoted.add(src)
                pair = nodes[src].op_id, label
                validated.append((pair, proofs.pop(pair) if tape else tuple(sorted(map(repr, raw[src])))))
            first_edge = len(edges)
            child = append(node, parents, dependency, requested=requested, war=war,
                           waits=waits, promoted=promoted)
            # A trigger has no completion semantics. In particular, an opaque
            # join after the consumer must still wait on the producer itself.
            consumed.update(e.src_id for e in edges[first_edge:] if e.kind != "PDL_OVERLAP")
            removed += len(set(legacy_frontier).difference(parents))
            if physical:
                for stage in schedules[op][1:]:
                    child = append(replace(stage, node_id=len(nodes), stream_id=stream),
                                   (child,), "DEVICE_RAW")
                completed[op] = child
            if precise:
                deps.publish(child, *resources[label])
            if fork:
                siblings.append(child)
            else:
                legacy_frontier = (child,)
                frontier = (*(p for p in frontier if p not in consumed), child)
                if not precise:
                    deps.full_fence(frontier)
                    # The fence completed earlier work. The current writer is
                    # still live and may itself feed a certified successor.
                    if tape and label in resources and node.kind is kind.KERNEL:
                        deps.publish(child, *resources[label])
        if fork:
            legacy_frontier = tuple(siblings)
            frontier = (*(p for p in frontier if p not in consumed), *siblings)
            if not precise:
                deps.full_fence(frontier)
    if proofs:
        raise ValueError("PDL proof lacks exact RAW coverage or eligible endpoints")
    identity = repr(plan) if physical else str(getattr(plan, "plan_digest", ""))
    if tape and plan.physical is not None:
        aliases, _ = _physical_alias_sets(plan)
        if aliases:
            identity += repr(tuple(sorted(aliases)))
    if validated:
        identity += repr(validated)
    if not preview:
        pdl_overlap = bool(validated)
    if not physical and not isinstance(plan, ExecutionPlan) and resources:
        identity += repr(tuple(op for epoch in epochs for op in epoch.ops
                               if type(op) is _ChildLaunch))
    model = getattr(plan if physical else getattr(plan, "physical", None), "model", None)
    max_ctx = getattr(model, "max_len", 4096)
    return _graph_plan(identity, arch, bucket_m, pdl_overlap, nodes, edges, spans, concurrent,
                       splits, max_ctx, removed, fingerprint=fingerprint, certified=bool(validated),
                       decode_route=decode_route)


def _graph_plan(identity, arch, bucket_m, pdl_overlap, nodes, edges, spans, concurrent, splits, max_ctx,
                removed=0, *, fingerprint=None, certified=False, decode_route="split", loop=None):
    payload = (identity, arch, bucket_m, pdl_overlap, splits, max_ctx, nodes, edges, spans)
    if loop is not None:
        payload += (loop,)
    if decode_route != "split":
        payload += (decode_route,)
    # Preserve the legacy edge repr and digest when there are no RAW PDL edges.
    raw_edges = tuple(i for i, edge in enumerate(edges) if edge.raw_pdl)
    if raw_edges:
        payload += (raw_edges,)
    guards = tuple((n.node_id, n.causal_guard) for n in nodes if n.causal_guard is not None)
    if guards:
        payload += (guards,)
    if fingerprint is not None:
        payload += (fingerprint,)
    descriptors = tuple((n.node_id, n.cuda, n.conditional) for n in nodes if n.cuda or n.conditional)
    if descriptors:
        payload += (descriptors,)
    digest = sha256(repr(payload).encode()).hexdigest()
    launches = tuple(nodes)
    return CudaGraphPlan(arch, bucket_m, digest, launches, tuple(edges), spans,
                         pdl_overlap, concurrent, flash_splits=splits, max_ctx=max_ctx,
                         removed_join_edges=removed, decode_route=decode_route,
                         profile_fingerprint=fingerprint, certified_pdl=certified,
                         _compiled_geometry=(arch, bucket_m, splits, max_ctx, launches, spans,
                                             fingerprint, certified, digest, decode_route, loop), loop=loop,
                         _required_edges=tuple((e.src_id, e.dst_id, e.kind) for e in edges))


def build_cuda_loop_plan(loop, *, arch, profile, kernel_bindings, cuda_version=None,
                         requested=None, context_left=0xffffffff, output_left=0xffffffff):
    """Lower serial phase launches to one graph-owned WHILE with a full latch join."""
    from selkie.lower.w69c_tape import lower_schedule_tape
    from selkie.representation_contracts import ControlCarrier, TapeOpcode as Op, digest_json, unpack_flat_tape

    arch = _conditional_arch(arch)
    if profile is None or not supports_cuda_conditional_graph(arch, profile, cuda_version):
        raise ValueError("conditional graph unavailable")
    device = lower_schedule_tape(loop, profile=profile, representation=ControlCarrier.COND_GRAPH)
    ops = unpack_flat_tape(loop.tape, n_ops=loop.n_ops)
    producer = device.step_outcome
    bound = ops[-2].limit
    requested = bound if requested is None else requested
    if any(type(v) is not int or not 0 <= v < 2**32 for v in (requested, context_left, output_left)):
        raise ValueError("invalid loop budgets")
    if min(loop.phases[0].slots[i].nbytes for i in (loop.control_slot, loop.result_slot)) < 40:
        raise ValueError("undersized LoopState")
    phases = [build_cuda_graph_plan(p, arch=arch, profile=profile) for p in loop.phases]
    base = phases[0]
    identity = (base.plan_digest if len(phases) == 1
                else digest_json(tuple(p.plan_digest for p in phases)))
    exec_identity = (loop.phases[0].plan_digest if len(loop.phases) == 1
                     else digest_json(tuple(p.plan_digest for p in loop.phases)))
    if loop.binding_digest not in (identity, exec_identity):
        raise ValueError("loop binding digest disagrees with compiled phases")
    nodes, edges, resources = [base.nodes[0]], [], {}
    for op in ops[:-2]:
        if op.code in (Op.NOOP, Op.BARRIER):
            continue
        phase = phases[op.phase]
        for node in phase.nodes[1:]:
            if node.kind != CudaGraphNodeKind.KERNEL or node.causal_guard:
                raise ValueError("expected a fixed kernel body")
            if resources.setdefault(node.op_id, phase.plan_digest) != phase.plan_digest:
                raise ValueError("ambiguous loop binding")
            i = len(nodes)
            nodes.append(replace(node, node_id=i))
            edges.append(CudaGraphEdge(i-1, i, "DEVICE_RAW" if i > 1 else "BLIT_TO_DISPATCH"))
    if not resources:
        raise ValueError("empty WHILE body")
    desc = CudaLoop(loop.control_slot, loop.journal_slot, loop.result_slot, bound,
                    min(requested, bound), context_left, output_left, tuple(resources.items()), producer)
    graph = _graph_plan(device.plan_digest, arch, base.bucket_m, False, nodes, edges,
                        base.wipe_spans, 0, base.flash_splits, base.max_ctx,
                        fingerprint=base.profile_fingerprint, loop=desc)
    return _bound_graph(graph, kernel_bindings)


def _zero_fill_node(index, label, stream, guard, src, dst):
    return CudaGraphNode(index, CudaGraphNodeKind.KERNEL, label, stream, guard.kernel_name,
                         guard.grid, guard.threads, guard.shared_bytes,
                         src_slot=src, dst_slot=dst, causal_guard=guard)


def build_causal_zero_fill_plan(window: WorkWindow, *, arch: str, bucket_m: int, row_bytes: int,
                                base_ptr: int = 4096, expert_mask: int | None = None,
                                pdl_overlap: bool = False) -> CudaGraphPlan:
    """Capture a single guarded whole-bucket copy after the control block upload."""
    if type(pdl_overlap) is not bool:
        raise ValueError("expected a boolean PDL flag")
    guard = lower_cuda_causal_guard(window, arch=arch, bucket_m=bucket_m, row_bytes=row_bytes,
                                    base_ptr=base_ptr, expert_mask=expert_mask)
    size = bucket_m * row_bytes
    spans = (("causal_src", 0, size), ("causal_dst", 0, size), (_RCB, 0, _RCB_BYTES))
    nodes = [
        CudaGraphNode(0, CudaGraphNodeKind.MEMCPY, "rcb_upload", 1, dst_slot=_RCB, nbytes=_RCB_BYTES),
        _zero_fill_node(1, window.op_id, 0, guard, "causal_src", "causal_dst"),
    ]
    edges = [CudaGraphEdge(0, 1, "BLIT_TO_DISPATCH")]
    return _graph_plan("causal_zero_fill", arch, bucket_m, pdl_overlap, nodes, edges, spans, 0, 16, 4096)


def verify_zero_u64(buffer) -> int:
    """OR both halves of each word and the unaligned tail into a uint32."""
    data = np.frombuffer(buffer, np.uint8)
    end = len(data) // 8 * 8
    bits = int(np.bitwise_or.reduce(data[:end].view(np.uint64), initial=0))
    return (bits & 0xffffffff) | (bits >> 32) | int(np.bitwise_or.reduce(data[end:], initial=0))


def _wipe_host(buffers, fault=False, *, readbacks=()):
    status = 0
    failure = None
    for data in chain(buffers.values(), readbacks):
        try:
            data.fill(0)
            if fault:
                data[-1] = 1
                fault = False
            status |= verify_zero_u64(data)
        except BaseException as exc:
            if failure is None:
                failure = exc
            else:
                failure.add_note(f"Additional CUDA host wipe failure: {exc!r}")
    if failure is not None:
        raise failure
    return status


def _host_views(plan, supplied):
    sizes = {slot: size for slot, _, size in plan.wipe_spans}
    views = {}
    for key, buffer in supplied.items():
        if (key not in sizes or not isinstance(buffer, np.ndarray) or buffer.dtype.hasobject
                or not buffer.flags.c_contiguous or not buffer.flags.writeable
                or buffer.nbytes != sizes[key]):
            raise ValueError("expected writable contiguous arrays matching whole wipe slots")
        views[key] = np.frombuffer(buffer, dtype=np.uint8)
    intervals = sorted((v.ctypes.data, v.ctypes.data + v.nbytes) for v in views.values())
    if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
        raise ValueError("overlapping episode buffers")
    return views


class MockCudaGraphDriver:
    """One explicit graph. Timings are synthetic and queued work drains at wait."""

    def __init__(self, *, inject_wipe_fault=False):
        self.inject_wipe_fault = inject_wipe_fault
        self.lease = Lock()
        self.active = self.quarantined = False
        self.buffers = {}
        self.executed_causal_guards: list[tuple[str, str, str]] = []
        self.instantiations = self.recaptures = self.exec_updates = 0

    def create(self, plan, buffers):
        if self.active or self.quarantined:
            raise RuntimeError("driver busy or quarantined")
        self.active = True
        self.ready = False
        self.nodes, self.edges = [], []
        self._pending = []
        self.executed_causal_guards.clear()
        self.recaptures = self.exec_updates = self.offset = 0
        for slot, _, size in plan.wipe_spans:
            if slot not in buffers:
                buffers[slot] = np.zeros(size, dtype=np.uint8)
        self.buffers = {key: data.view() for key, data in buffers.items()}

    def upload(self, slot, data):
        self.buffers[slot][:data.nbytes] = data

    def _add(self, node):
        if self.ready or node.node_id != len(self.nodes):
            raise RuntimeError("invalid graph construction order")
        self.nodes.append(node)

    add_memset_node = add_memcpy_node = add_kernel_node = _add

    def add_dep(self, edge):
        if self.ready or edge.dst_id >= len(self.nodes):
            raise RuntimeError("invalid graph dependency")
        self.edges.append(edge)

    def instantiate(self):
        if not self.active or self.ready:
            raise RuntimeError("expected an uninstantiated graph")
        self.ready = True
        self.instantiations += 1

    def exec_update(self, offset):
        if self.offset != offset:
            self.offset = offset
            self.exec_updates += 1

    def enqueue(self, rcb):
        if not self.ready or len(self._pending) >= 4:
            raise RuntimeError("no free staging row")
        self._pending.append(bytearray(rcb))

    def wait(self):
        if not self._pending:
            raise RuntimeError("no queued rounds")
        for rcb in self._pending:
            self._replay(bytes(rcb))
            rcb[:] = bytes(_RCB_BYTES)
        self._pending.clear()

    def launch(self, rcb):
        return self._replay(rcb)

    def _replay(self, rcb):
        if not self.ready:
            raise RuntimeError("no executable graph")
        for node in self.nodes:
            if node.kind == CudaGraphNodeKind.KERNEL:
                if node.conditional is not None:
                    c = node.conditional
                    if node.device_flag is None:
                        trip = c.trip_count(RoundControlBlock.unpack(rcb))
                    else:
                        slot, offset = node.device_flag
                        trip = int(self.buffers[slot][offset:offset+4].any())
                    self.buffers[c.counter_slot][:4] = np.frombuffer(trip.to_bytes(4, "little"), np.uint8)
                guard = node.causal_guard
                if guard is not None:
                    self.executed_causal_guards.append((node.op_id, guard.copy_kind, guard.kernel_name))
                    if node.src_slot in self.buffers and node.dst_slot in self.buffers:
                        result = guard.zero_fill_reference(self.buffers[node.src_slot])
                        dst = np.frombuffer(self.buffers[node.dst_slot], dtype=np.uint8)
                        dst[:] = result.reshape(-1)
                continue
            dst = self.buffers[node.dst_slot][node.offset:node.offset + node.nbytes]
            if node.kind == CudaGraphNodeKind.MEMSET:
                dst.fill(node.value)
            elif node.src_slot is None:
                dst[:] = np.frombuffer(rcb, dtype=np.uint8)
            else:
                src = self.buffers[node.src_slot]
                dst[:] = src[node.src_offset:node.src_offset + node.nbytes]
        return 1.0 + len(self.nodes) * 0.125, self.recaptures, self.exec_updates

    def canary(self, value):
        for data in self.buffers.values():
            data.fill(value)
            if data[-1] != value:
                raise RuntimeError("canary write failed")

    def wipe_and_verify(self):
        for rcb in self._pending:
            rcb[:] = bytes(_RCB_BYTES)
        self._pending.clear()
        status = _wipe_host(self.buffers, self.inject_wipe_fault)
        if status:
            self.quarantined = True
        return status, 0

    def destroy(self):
        self.buffers = {}
        self.nodes.clear()
        self.edges.clear()
        self.executed_causal_guards.clear()
        self.active = self.ready = False


def compile_cuda_library(source: str, arch: str) -> ct.CDLL:
    """Keep the library and compiler intermediates inside the private cache."""
    from .nvcc_probe import ram_cache_root, ram_cuda_env
    from . import cuda_libs
    from .cuda_driver import _check_toolkit, load_ram_cdll, nvcc_path, nvcc_version

    nvcc = nvcc_path()
    if not nvcc or arch not in _ARCHES:
        raise RuntimeError("CUDA build requires nvcc and a supported SM target")
    if arch in ("sm100", "sm103"):
        _check_toolkit(arch, nvcc_version(nvcc))
    # Tensor memory instructions require the matching architecture-specific target.
    target = cuda_libs.nvcc_arch_flags(arch, accelerated=arch == "sm100" and "tcgen05." in source)
    with tempfile.TemporaryDirectory(dir=ram_cache_root("graph_runner"), prefix="selkie_cuda_") as tmp:
        os.chmod(tmp, 0o700)
        src, so = Path(tmp, "graph.cu"), Path(tmp, "graph" + cuda_libs.dll_suffix())
        src.write_text(cuda_libs.shared_source(source), encoding="utf-8")
        # A bound kernel can be registered by a different shared object from
        # the graph driver. Both must use the same CUDA runtime registry.
        flags = ["-DSELKIE_ENABLE_CONDITIONS", "-lcuda"] if "selkie_graph_load_conditions" in source else []
        subprocess.run([nvcc, "-std=c++17", "-O3", *cuda_libs.shared_flags(nvcc),
                        *target, str(src), *flags, "-o", str(so)],
                       env=ram_cuda_env(tmp), cwd=tmp, check=True)
        return load_ram_cdll(so.read_bytes())


def _condition_image(arch):
    """Build the two control sites from the same trusted device entry point."""
    from . import cuda_libs
    from .nvcc_probe import ram_cache_root, ram_cuda_env
    from .cuda_driver import nvcc_path, nvcc_version

    nvcc = nvcc_path()
    if not nvcc or not supports_cuda_conditional_graph(arch, cuda_version=nvcc_version(nvcc)):
        raise RuntimeError("conditional CUDA graphs require a supported target and toolkit")
    with tempfile.TemporaryDirectory(dir=ram_cache_root("graph_runner"), prefix="control_") as tmp:
        src, image = Path(tmp, "control.cu"), Path(tmp, "control.cubin")
        src.write_text(graph_cuda_source(), encoding="utf-8")
        subprocess.run([nvcc, "-std=c++17", "-O3", "-cubin", "-DSELKIE_CONDITIONS_ONLY",
                        *cuda_libs.nvcc_arch_flags(arch, shared=False), str(src), "-o", str(image)],
                       env=ram_cuda_env(tmp), cwd=tmp, check=True)
        return image.read_bytes()


class _LoopDesc(ct.Structure):
    _fields_ = [(name, ct.c_uint32) for name in (
        "control_slot", "journal_slot", "result_slot", "max_iters", "requested",
        "context_left", "output_left")]


class _BoundKernel(ct.Structure):
    _fields_ = [("fn", ct.c_void_p), ("args", ct.POINTER(ct.c_void_p))] + [
        (name, ct.c_uint32) for name in ("gx", "gy", "gz", "tx", "ty", "tz", "shared")]


def _native_api(library):
    ptr, u, i, size = ct.c_void_p, ct.c_uint, ct.c_int, ct.c_size_t
    pointer = ct.POINTER
    dims = [u] * 7 + [i]
    signatures = {
        "session_create": [pointer(ptr), i, i, u, pointer(size)],
        "transfer": [ptr, u, ptr, size, i],
        "slot_pointer": [ptr, u, size, pointer(ptr)],
        "add_memset": [ptr, u, size, size, u],
        "add_memcpy": [ptr, u, size, i, size, size],
        "add_kernel": [ptr, u, u, *dims],
        "add_bound_kernel": [ptr, ptr, pointer(ptr), *dims],
        "check_resources": [ptr, ptr, u, u],
        "load_conditions": [ptr, ptr],
        "add_loop": [ptr, ptr, ptr, u],
        "add_conditional": [ptr, ptr, pointer(ptr), *dims, u, u, u, u],
        "add_device_if": [ptr, ptr, pointer(ptr), *dims, u, u, size],
        "add_dep": [ptr, u, u, i],
        "instantiate": [ptr],
        "exec_update": [ptr, size],
        "launch": [ptr, ptr, pointer(ct.c_float)],
        "enqueue": [ptr, ptr],
        "wait": [ptr, pointer(ct.c_float)],
        "check_eager": [ptr, pointer(i)],
        "stats": [ptr, pointer(u), pointer(u)],
        "wipe_and_destroy": [ptr, pointer(u), pointer(size)],
    }
    if hasattr(library, "selkie_graph_device"):
        signatures.update(device=[pointer(i)], function=[pointer(ptr), ptr])
    for name, signature in signatures.items():
        fn = getattr(library, "selkie_graph_" + name)
        fn.argtypes, fn.restype = signature, i
    return library


class _TeardownError(RuntimeError):
    def __init__(self, code, status, leaked):
        super().__init__(f"CUDA teardown failed ({code}), status={status}, leaked={leaked}")
        self.status, self.leaked = status, leaked


class LiveCudaGraphDriver:
    """Native API adapter. The loaded code survives close, the graph does not."""

    def __init__(self, arch="sm89", *, library: ct.CDLL | None = None):
        arch = arch.replace("sm_", "sm")
        if library is None:
            from .cuda_driver import cuda_available

            if not cuda_available():
                raise RuntimeError("live CUDA graph execution requires nvcc and a CUDA device")
            library = compile_cuda_library(graph_cuda_source(), arch)
        self.arch = arch
        self.lease = Lock()
        self.lib = _native_api(library)
        self.active = self.quarantined = False
        self._handle = ct.c_void_p()

    def _call(self, name, *args):
        code = getattr(self.lib, "selkie_graph_" + name)(*args)
        if code == _CUDA_ERROR_ILLEGAL_STATE:
            # Native creation can fail after allocating and then failing
            # to scrub spans. No live handle remains to retry that wipe.
            self.quarantined = True
        if code:
            raise RuntimeError(f"CUDA graph {name} failed with error {code}")

    def create(self, plan, buffers):
        if self.active or self.quarantined or plan.arch != self.arch:
            raise RuntimeError("driver busy, quarantined or mismatched architecture")
        self.indices = {slot: i for i, (slot, _, _) in enumerate(plan.wipe_spans)}
        self._private_counters = {n.conditional.counter_slot for n in plan.nodes if n.conditional}
        self.rcb = self.indices[plan.rcb_slot]
        count = len(self.indices)
        sizes = (ct.c_size_t * count)(*(n for _, _, n in plan.wipe_spans))
        try:
            self._call("session_create", ct.byref(self._handle), int(self.arch[2:]),
                       plan.has_pdl, count, sizes)
        finally:
            self.active = bool(self._handle)
        if not self.active:
            raise RuntimeError("CUDA creation returned a null handle")
        if self._private_counters or plan.loop is not None:
            self._call("load_conditions", self._handle, ct.c_char_p(_condition_image(self.arch)))
        for key, data in buffers.items():
            self.upload(key, data)

    def add_memset_node(self, node):
        self._call("add_memset", self._handle, self.indices[node.dst_slot],
                   node.offset, node.nbytes, node.value)

    def add_memcpy_node(self, node):
        src = -1 if node.src_slot is None else self.indices[node.src_slot]
        self._call("add_memcpy", self._handle, self.indices[node.dst_slot], node.offset,
                   src, node.src_offset, node.nbytes)

    def _slot_pointer(self, slot, offset=0):
        if slot in self._private_counters:
            raise ValueError("conditional counter is private to graph control")
        address = ct.c_void_p()
        self._call("slot_pointer", self._handle, self.indices[slot], offset, ct.byref(address))
        return address

    def upload(self, slot, data):
        self._call("transfer", self._handle, self.indices[slot], data.ctypes.data, data.nbytes, 1)

    def download(self, slot, data):
        self._call("transfer", self._handle, self.indices[slot], data.ctypes.data, data.nbytes, 0)

    @staticmethod
    def _dynamic_smem(node):
        # Emitter footprints include static arrays. Only dynamic storage
        # is passed to CUDA, or the explicit size for external kernels.
        uses_dynamic = (not node.kernel_shape or node.kernel_name.endswith("_tiled")
                        or node.kernel_name == "selkie_hyper_connection_read")
        return node.shared_bytes if uses_dynamic and node.causal_guard is None else 0

    def query_bound_kernel_attrs(self, node, binding, *, image_digest, collector=None):
        """Resolve a runtime host symbol to a CUfunction without creating a graph node."""
        from .counter_driver import CudaTier0Collector, _call
        validate_kernel_binding_geometry(node, binding)
        if collector is None:
            device = ct.c_int()
            get_device = getattr(self.lib, "selkie_graph_device", None) or self.lib.cudaGetDevice
            get_device.argtypes, get_device.restype = [ct.POINTER(ct.c_int)], ct.c_int
            _call(get_device, ct.byref(device))
            with CudaTier0Collector(device.value) as active:
                return self.query_bound_kernel_attrs(node, binding, image_digest=image_digest, collector=active)
        symbol, _ = binding(node, self._slot_pointer)
        fn = ct.c_void_p()
        resolve = getattr(self.lib, "selkie_graph_function", None) or self.lib.cudaGetFuncBySymbol
        resolve.restype = ct.c_int
        resolve.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p]
        _call(resolve, ct.byref(fn), symbol)
        resources = collector.function_resources(fn, node.kernel_name, prod(node.threads), self._dynamic_smem(node))
        return collector.kernel_attrs_v1(resources, image_digest=image_digest)

    def kernel_resource_facts(self, node, binding, *, key_digest, schedule_digest, **options):
        attrs = self.query_bound_kernel_attrs(node, binding, **options)
        return attrs.to_resource_facts(key_digest=key_digest, schedule_digest=schedule_digest)

    def add_loop(self, plan, bindings):
        _bound_graph(plan, bindings)
        loop = plan.loop
        self.add_memcpy_node(plan.nodes[0])
        body = (_BoundKernel * (len(plan.nodes)-1))()
        keepalive = []
        for i, node in enumerate(plan.nodes[1:]):
            binding = bindings[node.op_id]
            validate_kernel_binding_geometry(node, binding)
            fn, args = binding(node, self._slot_pointer)
            args = tuple(args)
            name, index = loop.step_outcome
            if node.op_id == name:
                if (index >= len(args) or not isinstance(args[index], ct.c_void_p)
                        or not args[index].value or args[index].value != self._slot_pointer(loop.journal_slot).value):
                    raise ValueError("StepOutcome argument does not bind the journal header")
            params = (ct.c_void_p * len(args))(*(ct.addressof(arg) for arg in args))
            keepalive.append((args, params))
            dynamic = self._dynamic_smem(node)
            if node.cuda is not None or dynamic > 32768:
                self._call("check_resources", self._handle, fn,
                           node.cuda.static_smem if node.cuda else 0, dynamic)
            body[i] = _BoundKernel(fn, params, *node.grid, *node.threads, dynamic)
        desc = _LoopDesc(self.indices[loop.control_slot], self.indices[loop.journal_slot],
                         self.indices[loop.result_slot], loop.max_iters, loop.requested,
                         loop.context_left, loop.output_left)
        self._call("add_loop", self._handle, ct.byref(desc), body, len(body))
        if not plan.edges or (plan.edges[0].src_id, plan.edges[0].dst_id) != (0, 1):
            raise ValueError("loop plan missing staging-to-loop edge")
        self.add_dep(plan.edges[0])  # Native node 1 redirects its incoming edge to reset.

    def add_kernel_node(self, node, binding=None):
        dynamic = self._dynamic_smem(node)
        dims = (*node.grid, *node.threads, dynamic, node.pdl_overlap)
        if binding is None:
            if node.conditional or node.cuda:
                raise ValueError("certified CUDA launch requires a real kernel binding")
            self._call("add_kernel", self._handle, 0, self.rcb, *dims)
        else:
            validate_kernel_binding_geometry(node, binding)
            fn, args = binding(node, self._slot_pointer)
            if node.cuda is not None or dynamic > 32768:
                static = node.cuda.static_smem if node.cuda is not None else 0
                self._call("check_resources", self._handle, fn, static, dynamic)
            args = tuple(args)
            if node.conv is not None:
                node.conv.check_args(args)
            params = (ct.c_void_p * len(args))(*(ct.addressof(arg) for arg in args))
            c = node.conditional
            if c is not None and c.predicate == "device_counter":
                if self.arch not in CUDA_CONDITIONAL_MINIMUM or node.device_flag is None:
                    raise ValueError("missing device predicate or unsupported architecture")
                slot, offset = node.device_flag
                self._call("add_device_if", self._handle, fn, params, *dims,
                           self.indices[c.counter_slot], self.indices[slot], offset)
            elif c is not None:
                self._call("add_conditional", self._handle, fn, params, *dims, c.kind == "WHILE",
                           c.first_row, c.max_iters, self.indices[c.counter_slot])
            else:
                self._call("add_bound_kernel", self._handle, fn, params, *dims)

    def add_dep(self, edge):
        self._call("add_dep", self._handle, edge.src_id, edge.dst_id, edge.kind == "PDL_OVERLAP")

    def instantiate(self):
        self._call("instantiate", self._handle)

    def exec_update(self, offset):
        self._call("exec_update", self._handle, offset)

    def launch(self, rcb):
        gpu, captures, updates = ct.c_float(), ct.c_uint(), ct.c_uint()
        self._call("launch", self._handle, rcb, ct.byref(gpu))
        self._call("stats", self._handle, ct.byref(captures), ct.byref(updates))
        return gpu.value, captures.value, updates.value

    def enqueue(self, rcb):
        self._call("enqueue", self._handle, rcb)

    def wait(self):
        self._call("wait", self._handle, None)

    def check_eager(self):
        mismatches = ct.c_int()
        self._call("check_eager", self._handle, ct.byref(mismatches))
        return mismatches.value

    def canary(self, value):
        byte = ct.c_ubyte()
        for index in self.indices.values():
            byte.value = value
            self._call("transfer", self._handle, index, ct.byref(byte), 1, 1)
            byte.value = 0
            self._call("transfer", self._handle, index, ct.byref(byte), 1, 0)
            if byte.value != value:
                raise RuntimeError("device canary readback failed")
        byte.value = 0

    def wipe_and_verify(self):
        status, leaked = ct.c_uint(-1), ct.c_size_t()
        handle, self._handle = self._handle, ct.c_void_p()
        code = self.lib.selkie_graph_wipe_and_destroy(handle, ct.byref(status), ct.byref(leaked))
        if code or status.value or leaked.value:
            self.quarantined = True
        if code:
            raise _TeardownError(code, status.value, leaked.value)
        return status.value, leaked.value

    def destroy(self):
        self.indices.clear()
        self.active = False


def _serialized(fn):
    """ctypes releases the GIL. Never destroy an in-flight executable."""
    @wraps(fn)
    def invoke(self, *args, **kwargs):
        with self._lock:
            return fn(self, *args, **kwargs)
    return invoke


class _EpisodeLease:
    """Shared cleanup state. Never retain the session or its kernel factories."""

    def __init__(self, driver, buffers, plan):
        self.driver, self.buffers, self.plan = driver, buffers, plan
        self.readbacks = []
        self.error = None
        self.quarantined = False

    def release(self):
        driver = self.driver
        status = leaked = 0
        destroyed = verified = False
        active = driver.active
        try:
            try:
                if active:
                    status, leaked = driver.wipe_and_verify()
                    verified = True
                elif driver.quarantined:
                    # Native partial-create cleanup failed without a handle.
                    status = _CUDA_ERROR_ILLEGAL_STATE
            except _TeardownError as exc:
                status, leaked = exc.status, exc.leaked
                raise
            finally:
                try:
                    if active:
                        driver.destroy()
                        destroyed = True
                finally:
                    # Driver and public mappings can both lose entries. Verify the
                    # private views independently, preserving any driver failure.
                    status |= _wipe_host(self.buffers, readbacks=self.readbacks)
        except BaseException as exc:
            # Explicit close rethrows after publishing the receipt. GC has
            # no caller, so quarantine the driver in either case.
            self.error = exc
            driver.quarantined = True
        finally:
            self.buffers.clear()
            self.readbacks.clear()
            if status or leaked or active and not (verified and destroyed):
                driver.quarantined = True
            self.quarantined = driver.quarantined
            driver.lease.release()
        spans = self.plan.wipe_spans if verified else ()
        return CudaWipeReceipt(
            len(spans), sum(n for _, _, n in spans), status, destroyed, destroyed,
            leaked, destroyed and verified and not self.quarantined, self.plan.is_topology_only)


class CudaGraphSession:
    """Single-use owner. Bindings map op IDs to (node, slot_pointer) factories.

    A binding declares its geometry and returns a kernel address and ctypes arguments.
    Omit the entire mapping for the built-in graph topology soak. Supplied
    NumPy buffers transfer to the episode and are scrubbed on every exit.
    """

    def __init__(self, graph_plan, *, driver=None, episode_buffers=None, kernel_bindings=None):
        if type(graph_plan) is not CudaGraphPlan:
            raise TypeError("expected a CUDA graph plan")
        self._lock = RLock()
        self.driver = LiveCudaGraphDriver(graph_plan.arch) if driver is None else driver
        self._slot_sizes = {slot: size for slot, _, size in graph_plan.wipe_spans}
        self._buffers = _host_views(graph_plan, {} if episode_buffers is None else episode_buffers)
        self.episode_buffers = {key: data.view() for key, data in self._buffers.items()}
        self._bindings = None if kernel_bindings is None else dict(kernel_bindings)
        graph_plan = _bound_graph(graph_plan, self._bindings)
        topology = not self._bindings or isinstance(self.driver, MockCudaGraphDriver)
        self.plan = (graph_plan if topology == graph_plan.is_topology_only
                     else replace(graph_plan, is_topology_only=topology))
        self.quarantined = self._open = False
        self.wipe_receipt = None
        self.round_index = self._offset = self.recaptures = self.exec_updates = 0
        self._pending = 0

    @_serialized
    def open_episode(self):
        if self._open or self.wipe_receipt is not None or not self.driver.lease.acquire(blocking=False):
            raise RuntimeError("episode already used or driver unavailable")
        if self.driver.active or self.driver.quarantined:
            self.driver.lease.release()
            raise RuntimeError("driver busy or quarantined")
        self._lease = _EpisodeLease(self.driver, self._buffers, self.plan)
        try:
            self._finalize = weakref.finalize(self, self._lease.release)
        except BaseException:
            self.wipe_receipt = self._lease.release()
            self.episode_buffers.clear()
            self.quarantined = self._lease.quarantined
            self._bindings = None
            raise
        self._open = True
        try:
            if self._bindings is not None:
                _validate_bindings(self.plan, self._bindings)
                if isinstance(self.driver, MockCudaGraphDriver):
                    raise ValueError("mock CUDA cannot execute native kernel bindings")
            # The driver may retain the create arguments or add mock slots.
            # Keep the lease's original views private even on partial creation.
            bindings = {key: data.view() for key, data in self._buffers.items()}
            try:
                self.driver.create(self.plan, bindings)
            finally:
                for key, data in bindings.items():
                    self._buffers.setdefault(key, data.view())
            self.episode_buffers.update((key, data.view()) for key, data in self._buffers.items())
            if self.plan.loop is not None:
                self.driver.add_loop(self.plan, self._bindings)
            else:
                for node in self.plan.nodes:
                    if node.kind == CudaGraphNodeKind.KERNEL and self._bindings is not None:
                        self.driver.add_kernel_node(node, self._bindings[node.op_id])
                    else:
                        getattr(self.driver, f"add_{node.kind.value}_node")(node)
                for edge in self.plan.edges:
                    self.driver.add_dep(edge)
            self.driver.instantiate()
        except BaseException:
            self._finish()
            raise
        return self

    def __enter__(self):
        return self if self._open else self.open_episode()

    def __exit__(self, *exc):
        self.close_episode()

    def _host_mirror(self, slot):
        if slot not in self._buffers:
            self._buffers[slot] = np.zeros(self._slot_sizes[slot], dtype=np.uint8)
            self.episode_buffers[slot] = self._buffers[slot].view()
        return self._buffers[slot]

    def _require_drained(self):
        if self._pending:
            raise RuntimeError("wait for queued rounds first")

    @_serialized
    def write_slot(self, slot: Slot, data: np.ndarray | bytes | bytearray | memoryview) -> None:
        """Upload a borrowed byte prefix without changing the captured graph."""
        self._require_drained()
        if not self._open or self.quarantined or self.driver.quarantined:
            raise RuntimeError("no active episode")
        if type(slot) not in (str, int) or slot not in self._slot_sizes:
            raise ValueError("unknown CUDA graph slot")
        loop = self.plan.loop
        if loop is not None and slot in (loop.control_slot, loop.journal_slot, loop.result_slot):
            raise ValueError("device-owned loop slot")
        if not isinstance(data, (np.ndarray, bytes, bytearray, memoryview)):
            raise TypeError("expected a NumPy array or bytes-like buffer")
        if isinstance(data, memoryview):
            if not data.contiguous:
                raise ValueError("expected contiguous slot data")
            if isinstance(data.obj, np.ndarray) and data.obj.dtype.hasobject:
                raise ValueError("object slot data is not supported")
            data = np.asarray(data)
        if isinstance(data, np.ndarray):
            if data.dtype.hasobject or not (data.flags.c_contiguous or data.flags.f_contiguous):
                raise ValueError("expected contiguous non-object slot data")
            data = data.ravel(order="K")
        raw = np.frombuffer(data, dtype=np.uint8)
        if not 1 <= raw.nbytes <= self._slot_sizes[slot]:
            raise ValueError("slot data length outside wipe span")
        prefix = self._host_mirror(slot)[:raw.nbytes]
        prefix[:] = raw
        self.driver.upload(slot, prefix)

    @_serialized
    def read_slot(self, slot):
        """Return a detached snapshot for a reference check. Close scrubs it."""
        self._require_drained()
        if not self._open or self.quarantined or not self.round_index:
            raise RuntimeError("expected a completed round")
        if isinstance(self.driver, LiveCudaGraphDriver):
            self.driver.download(slot, self._host_mirror(slot))
        snapshot = self._buffers[slot].copy()
        # Keep a private writable view even if the caller marks its copy read-only.
        self._lease.readbacks.append(snapshot.view())
        return snapshot

    @_serialized
    def write_canary(self, value=0xA5):
        self._require_drained()
        if not self._open or self.quarantined:
            raise RuntimeError("no active episode")
        if type(value) is not int or not 1 <= value <= 255:
            raise ValueError("expected a nonzero canary byte")
        self.driver.canary(value)

    def _controls(self, rcb_bytes, staging_offset):
        if not self._open or self.quarantined or self.driver.quarantined:
            raise RuntimeError("no active episode")
        if not isinstance(rcb_bytes, bytes) or len(rcb_bytes) != _RCB_BYTES:
            raise ValueError("expected a 256-byte round control block")
        controls = RoundControlBlock.unpack(rcb_bytes)
        if controls.bucket_M != self.plan.bucket_m:
            raise ValueError("RCB bucket_m disagrees with compiled CUDA graph")
        verify_cuda_launch(self.plan.arch, controls.bucket_M, controls.flash_splits)
        if controls.flash_splits != self.plan.flash_splits:
            raise ValueError("RCB flash_splits disagrees with compiled CUDA graph")
        if (controls.max_ctx > self.plan.max_ctx or controls.kv_span > controls.max_ctx
                or controls.active_M > controls.max_ctx
                or any(pos >= controls.max_ctx for pos in controls.row_pos[:controls.active_M])):
            raise ValueError("RCB row or context exceeds CUDA allocation")
        if type(staging_offset) is not int or staging_offset not in (0, 256, 512, 768):
            raise ValueError("expected one of four aligned RCB staging offsets")
        return controls

    def _stage(self, staging_offset):
        if staging_offset != self._offset:
            self.driver.exec_update(staging_offset)
            self._offset = staging_offset
            self.exec_updates += 1

    @_serialized
    def enqueue(self, rcb_bytes, *, staging_offset=0) -> None:
        """Queue up to four pinned RCB snapshots. Reusing a device row is stream ordered."""
        self._controls(rcb_bytes, staging_offset)
        if self._pending and staging_offset != self._offset:
            raise RuntimeError("wait for queued rounds before changing staging_offset")
        if self._pending >= 4:
            raise RuntimeError("wait before reusing pinned staging rows")
        self._stage(staging_offset)
        try:
            self.driver.enqueue(rcb_bytes)
        except BaseException:
            # A failed submission may already own the pinned row. Only close can drain it.
            self.quarantined = True
            raise
        self._pending += 1

    @_serialized
    def wait(self) -> None:
        """Drain the last completion event before host access or staging reuse."""
        if not self._open or self.quarantined:
            raise RuntimeError("no active episode")
        if self._pending:
            try:
                self.driver.wait()
            except BaseException:
                self.quarantined = True
                raise
            self.round_index += self._pending
            self._pending = 0

    @_serialized
    def launch_round(self, rcb_bytes, *, staging_offset=0) -> CudaRoundReceipt:
        self._require_drained()
        controls = self._controls(rcb_bytes, staging_offset)
        start = perf_counter_ns()
        self._stage(staging_offset)
        gpu, self.recaptures, self.exec_updates = self.driver.launch(rcb_bytes)
        wall = (perf_counter_ns() - start) / 1000
        receipt = CudaRoundReceipt(self.round_index, gpu, wall, self.recaptures, self.exec_updates,
                                   controls.ltw_epoch, self.plan.is_topology_only)
        self.round_index += 1
        return receipt

    def _finish(self):
        self._open = False
        self.wipe_receipt = self._finalize()
        self.episode_buffers.clear()
        self._bindings = None
        self.quarantined = self._lease.quarantined

    @_serialized
    def close_episode(self) -> CudaWipeReceipt:
        if not self._open:
            if self.wipe_receipt and self.wipe_receipt.passed:
                return self.wipe_receipt
            raise RuntimeError("episode unopened or quarantined")
        self._finish()
        if self._lease.error is not None:
            raise self._lease.error
        if not self.wipe_receipt.passed:
            raise RuntimeError(f"CUDA episode quarantined after wipe failure "
                               f"(status={self.wipe_receipt.verify_zero_status}, "
                               f"leaked={self.wipe_receipt.leaked_bytes})")
        return self.wipe_receipt
