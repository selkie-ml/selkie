"""Compile logical decoders into verified, episode-independent Metal 4 tapes."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from math import prod
from operator import index
from threading import Lock
from time import perf_counter
from typing import Any

import numpy as np

from ...algebra.resource_fabric import from_hardware
from ...algebra.timeline import lift_execution_plan
from ...algebra.verify import assert_formal_ir_valid
from ...contracts import DraftKLNeutral, VerificationError, require
from ...ir import AccessMode, _operation_parents
from ...dsl import DeploymentOverlay
from ...hw_knowledge import reference_hw_knowledge
from ...lower.dsl import _check_codec_support, _hardware, lower_overlay_to_target
from ...lower.execution_plan import (
    BarrierKind, BufferSlot, EpochStep, FillNode, StorageClass,
    build_execution_plan, verify_execution_plan,
)
from ...lower.fusion import FusedGraph, FusedOp, fuse_model, verify_fused_graph
from ...model_sim import _deployment_shape
from ...numeric import swar_e4m3fn_pack
from ...numpy_ref import unpack_nvfp4_down_aligned, unpack_nvfp4_interleaved_gu
from ...ops import OpKind, normalize_op_attrs
from ...pack import col_panel64, pack_q4_g64, unpack_q4_g64
from ...rope import rope_spec_from_op
from . import qwen4_kernels as kernels
from . import qwen4_plan as native
from . import registry as emitters
from .buckets import ScratchArenaPlanner
from .registry import EmitContext, PhysicalWeightDesc
from .runner import Metal4Runner
from .runner_common import _validate_wipe


ModelCtrl = native.Qwen4Ctrl
_STORAGE = {"bf16": "uint16", "bfloat16": "uint16", "fp16": "float16",
            "fp8": "uint8", "fp8_e4m3fn": "uint8", "f32": "float32",
            "i32": "int32", "u32": "uint32", "u8": "uint8", "i8": "int8",
            "i16": "int16", "i64": "int64", "u64": "uint64"}


def _dtype(name):
    return np.dtype(_STORAGE.get(name, name))


def _dense_storage(value, dtype):
    if dtype in ("bf16", "bfloat16"):
        return native._bf16_bits(value)
    if dtype in ("fp8_e4m3fn", "fp8"):
        if value.dtype == np.uint8:
            return value
        require(value.dtype.kind == "f", "expected floating point or encoded FP8 bytes")
        return swar_e4m3fn_pack(value)
    return value.astype(_dtype(dtype), copy=False)


def _encode(w, value):
    """Return physical codec, layout and components. None allocates no arrays."""
    codec, shape = w.codec, w.shape
    arrays = () if value is None else tuple(map(np.asarray, value if isinstance(value, tuple) else (value,)))
    require(value is None or arrays, f"empty weight {w.name}")
    a = arrays[0] if arrays else None
    k = shape[-1]

    def parts(*specs):
        require(not arrays or len(arrays) == len(specs), f"invalid components for {w.name}")
        result = []
        for i, (suffix, dims, dtype) in enumerate(specs):
            data = arrays[i] if arrays else None
            if data is not None:
                require(data.shape == dims and data.dtype == _dtype(dtype),
                        f"expected {dims} {dtype} for {w.name}{suffix}, got {data.shape} {data.dtype}")
            result.append((suffix, dims, dtype, data))
        return tuple(result)

    if codec == "q4_g64":
        scale = "float16" if w.scale_dtype in ("float16", "fp16") else "float32"
        if len(arrays) == 1:
            require(a.shape == shape, f"invalid dense Q4 input {w.name}")
            arrays = pack_q4_g64(a, scale_dtype=np.dtype(scale))
        if len(arrays) == 2:
            arrays += (np.zeros_like(arrays[1]),)
        groups = (*shape[:-1], k//64)
        return codec, "affine", parts((".words", (*shape[:-1], k//8), "uint32"),
                                      (".scales", groups, scale), (".biases", groups, scale))
    if codec == "w8a8" and len(arrays) != 1:
        n = prod(shape[:-1])
        if arrays:
            require(len(arrays) == 2 and a.dtype == np.int8, f"invalid W8A8 input {w.name}")
            codes = col_panel64(a.reshape(n, k)) if a.shape == shape else a
            arrays = (codes, arrays[1].astype(np.float32, copy=False).reshape(-1))
        return codec, "col_panel64", parts((".codes", ((n+63)//64, k, 64), "int8"),
                                           (".scales", (n,), "float32"))
    if codec in ("nvfp4", "mxfp8", "w4a8") and not (
            len(arrays) == 1 and a.dtype.kind == "f" and a.shape == shape):
        if codec == "nvfp4" and arrays and a.dtype == np.uint8 and (
                len(arrays) == 1 or (len(arrays) == 2 and arrays[1].dtype.kind == "f")):
            unpack = unpack_nvfp4_interleaved_gu if w.repack_role.endswith("_gu") else unpack_nvfp4_down_aligned
            arrays = (*unpack(a), *arrays[1:])
        div, group = (1, 32) if codec == "mxfp8" else (2, 16)
        specs = [(".codes", (*shape[:-1], k//div), "uint8"),
                 (".scales", (*shape[:-1], k//group), "uint8")]
        if arrays:
            arrays = (np.ascontiguousarray(arrays[0]).view(np.uint8), *arrays[1:])
        if codec == "nvfp4":
            specs.append((".global_scale", (shape[0],), "float32"))
            if arrays:
                require(len(arrays) in (2, 3), "expected codes, scales and optional expert gains")
                # Cancel the projection's /2688 for raw dense block scales.
                default_gain = 2688. if len(shape) == 2 else 1.
                source = np.asarray(arrays[2] if len(arrays) == 3 else default_gain, np.float32)
                arrays = (*arrays[:2], np.broadcast_to(source, (shape[0],)))
        return codec, "signed_int4" if codec == "w4a8" else "row_major", parts(*specs)
    if codec in ("w8a8", "nvfp4", "mxfp8", "w4a8"):
        codec = "f32"
    require(len(arrays) <= 1, f"unexpected components for {w.name}")
    if a is not None:
        arrays = (_dense_storage(a, codec),)
    return codec, "dense", parts(("", shape, codec))


def _add(layout, name, shape, dtype, storage, data=None):
    require(name not in layout.ids, f"duplicate allocation {name}")
    i = layout.ids[name] = len(layout.slots)
    size = prod(shape) * _dtype(dtype).itemsize
    layout.slots.append(BufferSlot(i, name, storage, size, 128, dtype, shape,
                                   storage is not StorageClass.WEIGHT_RO))
    if data is not None:
        require(data.nbytes == size, f"wrong initializer size for {name}")
        layout.bindings[i] = ("owned", "shared", data.tobytes())
    return i


class _Layout:
    """A logical name can point into a concatenated projection or a state slab."""
    nd = nq = shortlist_size = fifo_cap = 0
    ple = None
    draft = False

    def __init__(self, graph, weights, max_len, tensors, debug_logits):
        self.c, self.max_len = graph.model, max_len
        self.ids, self.slots, self.bindings = {}, [], {}
        self.descs, self.views, self.logical = {}, {}, {}
        for name in ("rcb", "qwen4_ctrl"):
            _add(self, name, (256,), "uint8", StorageClass.CTRL_IO)
        if debug_logits:
            _add(self, "debug_logits", (8, self.c.vocab), "bf16", StorageClass.EPISODE_RW)
        # Narrow norms read a prefix of each candidate's shared feature row.
        feature = max((op.outputs[0] for op in self.c.ops
                       if op.op is OpKind.RMSNorm and "features" in op.inputs),
                      key=lambda t: prod(t.shape[2:]), default=None)
        if feature is not None:
            tensors["features"] = replace(feature, name="features")
            _add(self, "features", (8, *feature.shape[2:]), feature.dtype, StorageClass.EPISODE_RW)
        for group in graph.state_groups:
            count = len(group.members)
            dims = (group.max_batch, count, *group.per_stream_shape)
            if not graph.pack_state_slabs:
                dims = (group.max_batch, *group.per_stream_shape)
            storage = StorageClass.SCRATCH_TEMP if group.lifetime == "round_temp" else StorageClass.EPISODE_RW
            slot = _add(self, group.group_id, dims, group.dtype, storage)
            stride = self.slots[slot].nbytes // (group.max_batch * count)
            for member, name in enumerate(group.members):
                self.logical[name] = (slot, member * stride, stride)
        # A later commit tape consumes these values after scratch has expired.
        for name in dict.fromkeys(x for b in graph.commit_bindings for x in b.values if x in tensors):
            t = tensors[name]
            _add(self, name, (8, *t.shape[2:]), t.dtype, StorageClass.EPISODE_RW)
        self._bind(graph, weights)

    def _bind(self, graph, weights):
        require(weights is None or isinstance(weights, Mapping), "incompatible native weights or graph")
        specs = {w.name: w for p in self.c.weight_packs for w in p.weights}
        quantized = set()
        for op in self.c.ops:
            if op.op in (OpKind.EmbeddingLookup, OpKind.GroupedMoE):
                quantized.update(op.weights)
            elif op.op is OpKind.Linear:
                attrs = normalize_op_attrs(op.op, op.attrs, self.c.schema_version)
                quantized.update(op.weights[:-1] if attrs["bias"] else op.weights)

        def root(name):
            seen = set()
            while specs[name].tied_to is not None:
                require(name not in seen, "cyclic weight alias")
                seen.add(name)
                name = specs[name].tied_to
            return name

        def encode(name):
            key = root(name)
            w = specs[key]
            if weights is None:
                return _encode(w, None)
            data = weights[key]
            # eval_op preserves raw float gain, tap and bias precision.
            if w.codec == "bf16" and key not in quantized and np.asarray(data).dtype.kind == "f":
                w = replace(w, codec="f32")
            return _encode(w, data)

        def install(name, shape, codec, layout, parts, scale_dtype):
            names = tuple(name + suffix for suffix, *_ in parts)
            for key, (_, dims, dtype, data) in zip(names, parts, strict=True):
                _add(self, key, dims, dtype, StorageClass.WEIGHT_RO, data)
            self.descs[name] = PhysicalWeightDesc(name, codec, scale_dtype, layout, names, False, shape)

        for transform in graph.weight_transforms:
            # Each source's panel padding stays local so narrow W8A8 projections
            # always start at a panel boundary.
            sources = tuple(encode(name) for name in transform.sources)
            codec, layout, _ = sources[0]
            require(all((c, fmt) == (codec, layout) for c, fmt, _ in sources),
                    "incompatible physical codecs in weight transform")
            parts = []
            offsets = [[] for _ in sources]
            for column in zip(*(s[2] for s in sources), strict=True):
                suffix, dims, dtype, _ = column[0]
                size = 0
                for row, (part, shape, dt, _) in enumerate(column):
                    require((part, shape[1:], dt) == (suffix, dims[1:], dtype), "incompatible transform")
                    offset = size * prod(dims[1:]) * _dtype(dt).itemsize
                    offsets[row].append((transform.target_name + suffix, offset))
                    size += shape[0]
                data = None if weights is None else np.concatenate([v[3] for v in column])
                parts.append((suffix, (size, *dims[1:]), dtype, data))
            install(transform.target_name, transform.shape, codec, layout, parts, transform.scale_dtype)
            for name, view in zip(transform.sources, offsets, strict=True):
                key = root(name)
                if key not in self.descs:
                    self.descs[key] = replace(self.descs[transform.target_name], logical_name=key, shape=specs[key].shape)
                    self.views[key] = tuple(view)
        for name in specs:
            key = root(name)
            if key not in self.descs:
                install(key, specs[key].shape, *encode(key), specs[key].scale_dtype)
            if name != key:
                self.descs[name] = replace(self.descs[key], logical_name=name)
                self.views[name] = self.views.get(key, self.descs[key].slot_names)


def _bind_certified(layout, graph, weights):
    """Assemble the certified planes from logical inputs in physical row order."""
    sources = {}
    for pack in graph.model.weight_packs:
        for w in pack.weights:
            desc = layout.descs[w.name]
            offset = layout.views[w.name][0][1] if w.name in layout.views else 0
            sources.setdefault(desc.slot_names, []).append((offset, w))
    for slots, rows in sources.items():
        planes = [[] for _ in slots]
        for _, w in sorted(rows, key=lambda pair: pair[0]):
            desc = layout.descs[w.name]
            data = weights[w.name]
            if isinstance(data, tuple) and desc.physical_codec != "q4_g64":
                data = unpack_q4_g64(*data)
            if isinstance(data, np.ndarray) and data.dtype == np.uint16 and desc.physical_codec != "bf16":
                data = (data.astype(np.uint32) << 16).view(np.float32)
            if desc.plus1_folded:
                data = np.asarray(data, np.float32) + 1.
            physical = replace(w, codec=desc.physical_codec, scale_dtype=desc.scale_dtype)
            _, _, parts = _encode(physical, data)
            for plane, part in zip(planes, parts, strict=True):
                plane.append(part[-1])
        for key, plane in zip(slots, planes, strict=True):
            i = layout.ids[key]
            data = plane[0] if len(plane) == 1 else np.concatenate(plane)
            require(data.nbytes == layout.slots[i].nbytes, f"invalid physical size for {key}")
            layout.bindings[i] = ("owned", "shared", data.tobytes())


def _unstack_native(layout, states, contexts):
    """Rebind single-layer launches to standalone allocations. Batched commits
    run once per member with a matching journal slice and a unit layer axis.
    """
    by_slot = {}
    for key, (i, offset, size) in layout.logical.items():
        by_slot.setdefault(i, {})[offset] = key
    old_slots, old_bindings = layout.slots, layout.bindings
    layout.slots, layout.ids, layout.bindings = [], {}, {}
    views = {}
    for slot in old_slots:
        i = slot.slot_id
        if i not in by_slot:
            j = layout.ids[slot.name] = len(layout.slots)
            layout.slots.append(replace(slot, slot_id=j))
            if i in old_bindings:
                layout.bindings[j] = old_bindings[i]
            continue
        views[slot.name] = by_slot[i]
        for key in by_slot[i].values():
            state = states[key]
            j = _add(layout, key, state.shape, state.dtype, StorageClass.EPISODE_RW)
            layout.logical[key] = (j, 0, state.nbytes)

    sizes = {s.name: s.nbytes for s in old_slots}
    for _, ctx in contexts:
        tape = ctx.tape
        tape.ids = layout.ids
        start = getattr(tape, "commit_start", len(tape.ops))
        tape.concurrent.pop(start, None)
        ops = []
        for step, (name, kid, grid, threads, args) in enumerate(tape.ops):
            slabs = [key for key, _, _ in args if key in views]
            count = len(views[slabs[0]]) if step >= start and slabs else 1
            if count > 1:
                axis = 2 if states[views[slabs[0]][0]].kind == "delta_state" else 1
                require(grid[axis] == count, "commit layer axis disagrees with state")
                grid = tuple(1 if j == axis else n for j, n in enumerate(grid))
            for member in range(count):
                bound = []
                for key, offset, access in args:
                    if count > 1 and key != "qwen4_ctrl":
                        require(sizes[key] % count == 0, "uneven journal rows")
                        offset += member * (sizes[key] // count)
                    if key in views:
                        key, offset = views[key][offset], 0
                    bound.append((key, offset, access))
                ops.append((name, kid, grid, threads, bound))
        tape.ops = ops


def _verify_views(graph, layout, certified):
    """Prove per-stream state coverage independently of the slot wipe proof."""
    seen = {}
    for state in graph.model.state_slots:
        i, offset, size = layout.logical[state.name]
        slot = layout.slots[i]
        expected = state.nbytes // state.shape[0]
        if certified and state.kind == "kv_linear":
            expected = expected // state.shape[2] * layout.max_len
        if certified and state.kind == "index_blocks":
            expected = expected // state.shape[1] * ((layout.max_len + 3)//4)
        require(slot.storage in (StorageClass.EPISODE_RW, StorageClass.SCRATCH_TEMP)
                and size == expected and size > 0 and slot.nbytes % state.shape[0] == 0
                and 0 <= offset <= slot.nbytes // state.shape[0] - size,
                f"invalid state view for {state.name}")
        seen.setdefault(i, []).append((offset, offset + size))
    for ranges in seen.values():
        ranges.sort()
        require(all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])), "overlapping logical states")


def _verify_precision(graph, layout, profile, weights):
    policy = (graph.overlay or DeploymentOverlay()).precision
    if not policy.inherit_model_codecs:
        codecs = (d.physical_codec for d in layout.descs.values())
        _check_codec_support(codecs, policy, _hardware(profile))
    # FP32 gains, taps and biases retain the values supplied by the caller.
    # Other substitutions change the declared computation and need a quality budget.
    for pack in graph.model.weight_packs:
        for w in pack.weights:
            desc = layout.descs[w.name]
            physical = desc.physical_codec
            if physical == w.codec == "q4_g64":
                require(_dtype(w.scale_dtype) == _dtype(desc.scale_dtype),
                        f"compiled Q4 scale precision disagrees with {w.name}")
            if physical == w.codec or (w.codec, physical) == ("bf16", "f32"):
                continue
            # Native embeddings and PLE are already dense in the packed ABI.
            # A packed projection rebound to a dense buffer is still a change.
            if (policy.inherit_model_codecs and isinstance(weights, native.Qwen4NativeWeights)
                    and (w.codec, physical) == ("q4_g64", "bf16")):
                role, = desc.slot_names
                if role == "embed_tokens" or role.endswith((".ple.key.weight", ".ple.value.weight")):
                    continue
            require(not isinstance(graph.model.contract, DraftKLNeutral), "draft proposal law must be preserved")
            if policy.inherit_model_codecs:
                # NumPy reference targets can supply unencoded float matrices.
                # This exception never permits unpacking a packed checkpoint.
                data = weights.get(w.tied_to or w.name) if isinstance(weights, Mapping) else None
                if (physical in ("f32", "bf16") and isinstance(data, np.ndarray)
                        and data.dtype.kind == "f" and data.shape == w.shape):
                    continue
                if weights is None and (w.codec, physical) == ("q4_g64", "bf16"):
                    # The unbound native ABI reserves dense embeddings and PLE.
                    continue
            require(policy.mode == "opt_in_quality_gated" and
                    (policy.max_kl_mbpb > 0 or policy.max_delta_mbpb > 0),
                    f"compiled codec change requires explicit quality budgets: {w.codec} to {physical}")


def _color(tape):
    """Inclusive epoch intervals keep concurrent siblings alive together."""
    spans = {}
    start = 0
    while start < len(tape.ops):
        stop = tape.concurrent.get(start, start + 1)
        for *_, bindings in tape.ops[start:stop]:
            for name, offset, _ in bindings:
                if name in tape.sizes:
                    require(0 <= offset < tape.sizes[name], f"invalid scratch offset for {name}")
                    spans.setdefault(name, [start, start])[1] = start
        start = stop
    planners = {}
    for name, (first, last) in spans.items():
        arena = tape.scratch_slot(name)
        planners.setdefault(arena, ScratchArenaPlanner()).add(name, tape.sizes[name], first, last, 128)
    tape.offsets = {k: v for planner in planners.values() for k, v in planner.offsets.items()}
    return {k: v.total_bytes for k, v in planners.items()}


@dataclass(frozen=True, slots=True)
class CompiledMetal4Model:
    # Standalone tapes never couple acceptance to a speculative draft FIFO.
    draft_fifo_cap = 0
    graph: FusedGraph
    named_plans: dict
    slots: tuple
    slot_ids: dict
    logical_slot_map: dict
    bindings: dict
    weight_descs: dict[str, PhysicalWeightDesc]
    max_len: int
    mode: str
    registry: emitters.EmitterRegistry
    lowering: Any
    shape_only: bool
    debug_logits: bool
    ext: Any
    pipelined: bool
    cache_line_bytes: int = 128
    _sealed: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _upload_lock: Any = field(default_factory=Lock, init=False, repr=False, compare=False)
    _default_runner: Metal4Runner = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        # Only the unbound program cache is shared by convenience opens.
        object.__setattr__(self, "_default_runner", Metal4Runner(mode=self.mode, ext=self.ext))

    def _episode_bindings(self, ext):
        # Alternate runners can implement the original owned-binding ABI only.
        if not hasattr(ext, "alloc_weight_buffer") or not hasattr(ext, "device_info"):
            return self.bindings
        registry_id = ext.device_info().get("registry_id")
        if registry_id is None:
            return self.bindings
        key = (registry_id, id(ext))
        bindings = self.bindings.copy()
        with self._upload_lock:
            # Pin the extension as well as the sealed owners to prevent id reuse.
            _, cache = self._sealed.setdefault(key, (ext, {}))
            for slot in self.slots:
                if slot.storage is not StorageClass.WEIGHT_RO:
                    continue
                i = slot.slot_id
                binding = bindings[i]
                if not (isinstance(binding, tuple) and binding[0] == "owned"
                        and isinstance(binding[2], bytes)):
                    continue
                data = binding[2]
                if i not in cache or cache[i][0] is not data:
                    require(len(data) == slot.nbytes, "invalid physical weight size")
                    buf = ext.alloc_weight_buffer(slot.nbytes)
                    with memoryview(buf) as dst:
                        dst[:] = data
                    buf.seal()
                    cache[i] = (data, buf)
                bindings[i] = ("weight_buf", cache[i][1], None)
        return bindings

    @property
    def spec(self):
        return self.graph.model

    @property
    def requires_features(self):
        return "features" in self.slot_ids and "features" not in self.logical_slot_map

    @property
    def batch(self):
        return self.graph.overlay.batch if self.graph.overlay else None

    @property
    def verify_width(self):
        batch = self.batch
        return batch.verify_width_per_stream if batch else self.spec.max_verify_m

    @property
    def plans(self):
        return tuple(p for group in self.named_plans.values() for p in group)

    @property
    def execution_plan(self):
        return self.plans[0]

    def runner(self, **kwargs):
        return Metal4ModelRunner(self, **kwargs)

    def open_episode(self):
        return self.runner(runner=self._default_runner).open_episode()


def _widths(spec, buckets, batch):
    width = batch.verify_width_per_stream if batch else spec.max_verify_m
    available = (1,) + ((4,) if width > 1 else ()) + ((8,) if width > 4 else ())
    if buckets is None:
        buckets = available
    widths = tuple(sorted(set(buckets)))
    require(widths and all(type(m) is int and m in (1, 4, 8) for m in widths), "invalid Metal bucket widths")
    require(batch is None or set(widths) <= set(available), "Metal bucket exceeds deployment width")
    if 1 in widths:
        yield "target_ar", 1
    for m in widths:
        if m != 1:
            for kind in ("target_verify", "target_commit", "target_vacr"):
                yield kind, m


def _group_launches(ctx, spans):
    """Hoist ready singleton regions only across independent physical accesses."""
    tape, model = ctx.tape, ctx.graph.model
    nodes = model.ops
    rank = {op.op_id: i for i, op in enumerate(nodes)}
    parents = tuple(_operation_parents(nodes, model.state_slots))
    # Compare scratch by allocation before coloring, and persistent views by slot.
    def effects(launch):
        reads, writes = set(), set()
        for key, _, access in launch[-1]:
            slot = tape.ids.get(key, key)
            (reads if access is AccessMode.READ else writes).add(slot)
        return reads, writes

    proposed = set()
    order = list(range(len(tape.ops)))
    for visit in model.visits:
        for group in visit.sibling_epochs:
            if not all(spans.get(name) for name in group):
                continue
            first = min(rank[name] for name in group)
            if any(max(parents[rank[name]], default=-1) >= first for name in group):
                continue
            members = {i for name in group for i in spans[name]}
            positions = [i for i, original in enumerate(order) if original in members]
            start, stop = positions[0], positions[-1] + 1
            if any(lo < stop and hi > start for lo, hi in tape.concurrent.items()):
                continue
            reads, writes = set(), set()
            for i in range(start, stop):
                r, w = effects(tape.ops[i])
                if order[i] in members and (writes & r or (reads | writes) & w):
                    break
                reads.update(r)
                writes.update(w)
            else:
                # Stable partition keeps the relative order of all crossed launches.
                indices = sorted(range(start, stop), key=lambda i: order[i] not in members)
                tape.ops[start:stop] = [tape.ops[i] for i in indices]
                order[start:stop] = [order[i] for i in indices]
                tape.concurrent[start] = start + len(members)
                proposed.add(start)
    return proposed


def _plain_glue_norm(ctx, node, dim, per_head):
    if (node is None or node.op is not OpKind.RMSNorm or len(node.inputs) != 1
            or len(node.outputs) != 1 or len(node.weights) > 1):
        return False
    p = ctx.attrs(node)
    return (p["per_head"] == per_head and p["dim"] == dim and not p["rot128"]
            and not p["defer_peak"] and p["gate"] == "none" and p["group_size"] == 0)


def _glue_regions(ctx, registry):
    """Contract only standalone operations, retaining the original graph and state journal."""
    regions = ctx.graph.ops
    producer = {t.name: i for i, region in enumerate(regions) for t in region.outputs}
    uses = {}
    for i, region in enumerate(regions):
        for name in region.inputs:
            uses.setdefault(name, set()).add(i)
    journal = {name for binding in ctx.graph.commit_bindings for name in binding.values}
    replaced, skipped = {}, set()

    def single(i):
        if i is not None and i < len(regions) and len(regions[i].ops) == 1:
            return regions[i].ops[0]

    def tensor_matches(name, shape, dtype="bf16"):
        t = ctx.tensors.get(name)
        return (t is not None and t.dtype == dtype and t.shape == shape and t.layout == "row_major"
                and t.strides[-2:] == (shape[-1], 1))

    def contract(pattern, indices, inputs, outputs):
        # Emit at the last member. This also handles separate, interleaved
        # Q, K and V projections without moving a read above its producer.
        members = set(indices)
        at = max(members)
        if (len(members) != len(indices) or members & skipped or members.intersection(replaced)
                or any(producer.get(key, -1) >= at for key in inputs)):
            return
        parts = [regions[i] for i in indices]
        published = {t.name for t in outputs}
        for part in parts:
            if part.state_reads or part.state_writes:
                return
            for t in part.outputs:
                external = uses.get(t.name, set()) - members
                if t.name in published:
                    if any(i <= at for i in external):
                        return
                elif external or t.name in journal:
                    return
        nodes = tuple(part.ops[0] for part in parts)
        region = FusedOp(pattern + "." + nodes[0].op_id, pattern,
                         tuple(part.member_indices[0] for part in parts), nodes, inputs, outputs,
                         tuple(w for node in nodes for w in node.weights), (), (),
                         visit_id=parts[0].visit_id, order=nodes[0].order)
        if registry is not emitters.DEFAULT_REGISTRY:
            # A custom per-op emitter must still see its own SSA operations.
            try:
                registry.resolve(region, ctx)
                if any(registry.resolve(part, ctx).emitter not in (emitters.emit_state, emitters.emit_generic)
                       for part in parts):
                    return
            except emitters.MissingEmitter:
                return
        replaced[at] = region
        skipped.update(members - {at})

    def head(attn):
        a = ctx.attrs(attn)
        h, kv, hd = a["H"], a["KV"], a["HD"]
        if not (0 < hd <= 256 and h > 0 and kv > 0 and h % kv == 0):
            return
        q, k, v = attn.inputs[:3]
        commit = single(producer.get(k))
        if (not commit or commit.op is not OpKind.KVQuantCommit
                or tuple(t.name for t in commit.outputs) != (k, v)):
            return
        p = ctx.attrs(commit)
        positions = commit.inputs[2:]
        if (p["codec"] not in ("bf16", "fp8") or p["codec"] != a["kv_codec"]
                or p["tree_path"] != a["tree"] or not positions
                or attn.inputs[3:3+len(positions)] != positions):
            return
        batch = (ctx.graph.model.max_batch, ctx.graph.model.max_verify_m)
        kv_shape = (*batch, kv*hd)
        if not all(tensor_matches(key, kv_shape, p["codec"]) for key in (k, v)):
            return
        ropes, norms, sources = [], [], []
        for value, heads in ((q, h), (commit.inputs[0], kv)):
            rope = single(producer.get(value))
            shape = (*batch, heads*hd)
            if (not rope or rope.op is not OpKind.PositionalEncode or rope.inputs[1:] != positions
                    or len(rope.outputs) != 1 or not tensor_matches(value, shape)):
                return
            # Older position ops can infer dimensions in the standalone path.
            attrs = ctx.attrs(rope)
            if attrs["mode"] != "rope" or not attrs["head_dim"] or not attrs["rotary_dim"]:
                return
            ropes.append(rope)
            key = rope.inputs[0]
            norm = single(producer.get(key))
            if norm and norm.op is OpKind.RMSNorm:
                if not _plain_glue_norm(ctx, norm, hd, True) or not tensor_matches(key, shape):
                    return
                norms.append(norm)
                key = norm.inputs[0]
            if not tensor_matches(key, shape):
                return
            sources.append(key)
        specs = [rope_spec_from_op(op, default_layout="neox") for op in ropes]
        if (specs[0] != specs[1] or specs[0].head_dim != hd or len(norms) == 1
                or norms and ctx.attrs(norms[0]) != ctx.attrs(norms[1])):
            return
        sources.append(commit.inputs[1])
        if not tensor_matches(sources[2], kv_shape):
            return
        for key in sources:
            if key not in producer or not any(op.op is OpKind.Linear and any(t.name == key for t in op.outputs)
                                              for op in regions[producer[key]].ops):
                return
        indices = [producer[n.outputs[0].name] for n in (*norms, *ropes, commit)]
        contract("post_qkv_glue", indices, (*sources, *positions), (ropes[0].outputs[0], *commit.outputs))

    for i in range(len(regions)):
        op = single(i)
        if op is None:
            continue
        if op.op is OpKind.GQAAttention:
            head(op)
        if (op.op is not OpKind.ElementwiseAct or ctx.attrs(op)["op"] != "add"
                or len(op.inputs) != 2 or len(op.outputs) != 1):
            continue
        out, norm = op.outputs[0], single(i+1)
        if (len(out.shape) != 3 or not 1 <= out.shape[-1] <= 16384
                or not _plain_glue_norm(ctx, norm, out.shape[-1], False) or norm.inputs != (out.name,)
                or not all(tensor_matches(key, out.shape) for key in
                           (*op.inputs, out.name, norm.outputs[0].name))):
            continue
        contract("residual_rmsnorm", (i, i+1), op.inputs, (out, norm.outputs[0]))

    return tuple(replaced.get(i, r) for i, r in enumerate(regions) if i not in skipped)


def _emit(ctx, registry, record_region=None, *, enable_glue=True, fixed_partition=False):
    t = ctx.tape
    if not ctx.certified:
        t.legacy_rope = not enable_glue
        stacked = {op.inputs[0]: emitters.stacked_join_stride(ctx, op)
                   for op in ctx.graph.model.ops if op.op is OpKind.JoinReduce and len(op.inputs) == 1}
        for name, tensor in ctx.tensors.items():
            if name not in t.ids:
                elements = (tensor.shape[0] * stacked[name] if name in stacked
                            else t.bucket * prod(tensor.shape[2:]))
                t.temp(name, elements * _dtype(tensor.dtype).itemsize)
    spans = {}
    regions = ctx.graph.ops
    if enable_glue and not fixed_partition and not ctx.certified and ctx.kind != "target_commit":
        regions = _glue_regions(ctx, registry)
    for region in regions:
        if ctx.kind == "target_commit" and region.ops[-1].op is not OpKind.TreeVerifyCommit:
            continue
        start = len(t.ops)
        resolved = registry.resolve_region(region, ctx)
        for op, entry in resolved:
            first = len(t.ops)
            entry.emitter(op, ctx)
            if entry.supports_icb:
                for _, kid, *_ in t.ops[first:]:
                    t.artifacts[kid] = replace(t.artifacts[kid], support_icb=True)
        if record_region is not None:
            record_region(ctx, region, resolved, start, len(t.ops))
        if len(region.ops) == 1:
            spans[region.ops[0].op_id] = range(start, len(t.ops))
    model = ctx.graph.model
    proposed = set()
    if (any(v.sibling_epochs for v in model.visits)
            and _hardware(ctx.profile_or_hw).sync.effective_has_intra_encoder_concurrency):
        proposed = _group_launches(ctx, spans)
    last = model.ops[-1]
    if last.op is not OpKind.TreeVerifyCommit:
        require(not model.state_slots and last.outputs and last.outputs[0].dtype in ("i32", "int32")
                and last.outputs[0].shape == (model.max_batch, model.max_verify_m),
                "decoder without a commit requires state-free per-row token predictions")
        emitters.emit_prediction_control(ctx, last.outputs[0].name)
    return proposed


def _build(ctx, registry, physical, mode, fills, proposed):
    layout, tape = ctx.layout, ctx.tape
    hw = _hardware(ctx.profile_or_hw)
    line_bytes = hw.memory.cache_line_bytes
    epochs = []
    for epoch in tape.epochs():
        if epoch.epoch_id in proposed:
            # Tape defaults to the entire slot tail. Bound scratch arguments to
            # their colored allocations so the range and cache-line proofs apply.
            launches = []
            for i, launch in enumerate(epoch.ops, epoch.epoch_id):
                raw = tape.ops[i]
                bindings = tuple(replace(b, nbytes=tape.sizes[key] - offset)
                                 if key in tape.offsets else b
                                 for b, (key, offset, _) in zip(launch.bindings, raw[-1], strict=True))
                launches.append(replace(launch, bindings=bindings))
            epoch = replace(epoch, ops=tuple(launches))
        epochs.append(epoch)
    epochs = tuple(epochs)
    for _, apply in registry.epoch_passes:
        epochs = tuple(apply(epochs, ctx))
    if fills:
        epochs = (EpochStep(0, False, BarrierKind.NONE, (), fills),
                  *(replace(e, epoch_id=i) for i, e in enumerate(epochs, 1)))
    try:
        plan = build_execution_plan(tape.bucket, layout.slots, epochs, tape.artifacts.values(),
                                    rcb_slot=layout.ids["rcb"], out_slot=layout.ids["qwen4_ctrl"],
                                    ltw_slab_slot=layout.ids.get("$ltw", -1), physical=physical,
                                    force_direct=mode == "direct_m4", auto_barriers=True,
                                    cache_line_bytes=line_bytes, registry=ctx.custom_registry)
        verify_execution_plan(plan, cache_line_bytes=line_bytes, registry=ctx.custom_registry)
    except VerificationError as exc:
        if proposed and (str(exc) == "conflicting concurrent bindings"
                         or str(exc).startswith("concurrent writes share a cache line on ")):
            return None
        raise
    assert_formal_ir_valid(None, from_hardware(hw), lift_execution_plan(plan))
    return plan


def emit_metal4_subgraph(program, target=None):
    """Emit Metal source without loading a device runtime."""
    from ...codegen import emit_msl

    return emit_msl(program, "msl" if target is None else target)


def compile_model_metal4(spec, overlay=None, *, weights=None, mode="direct_m4", buckets=None,
                         max_len=None, ar_inplace=True, pack_state_slabs=True, enabled_rules=None,
                         disabled_rules=(), registry=None, debug_logits=True, profile_or_hw=None,
                         ext=None, pipelined=True, custom_registry=None, prefusion=None,
                         cost_guided=False, allow_sibling_fusion=None, cost_profile=None,
                         proof_carrying_verify=False, schedule_dag_opt: bool = False,
                         eliminate_war_aliases: bool = True, enable_glue: bool = True,
                         fused_graph=None, record_region=None) -> CompiledMetal4Model:
    """Materialize all bucket descriptors without loading Metal or allocating device memory.

    Disable glue for unfused replay, including the original full-width NeoX source.
    """
    require(mode in ("direct_m4", "hybrid_icb4"), "invalid Metal mode")
    if overlay is not None:
        require(type(overlay) is DeploymentOverlay, "expected a deployment overlay")
        for field in ("partitions", "projection_splits", "moe_routing", "attention_tiles", "sync_contracts"):
            require(not getattr(overlay, field), f"unsupported Metal overlay: {field}")
        require(overlay.batch is None or overlay.batch.max_streams == 1,
                "unsupported Metal overlay: multiple streams")
    native._flags(debug_logits=debug_logits, pipelined=pipelined)
    length = spec.max_len if max_len is None else index(max_len)
    require(1 <= length <= spec.max_len, "context exceeds model bounds")
    registry = emitters.DEFAULT_REGISTRY if registry is None else registry
    profile = profile_or_hw or reference_hw_knowledge("m5_ultra_80c")
    report = lower_overlay_to_target(spec, overlay or DeploymentOverlay(), profile, ctx=length, registry=custom_registry)
    require(report.backend in ("metal4_nax", "metal3_simdgroup"), "a Metal target is required")
    if overlay and overlay.batch:
        spec = _deployment_shape(spec, overlay.batch.max_streams, overlay.batch.verify_width_per_stream)
    if fused_graph is not None:
        verify_fused_graph(fused_graph, proof_carrying=True, registry=custom_registry)
        require(fused_graph.model == spec and fused_graph.overlay == overlay
                and fused_graph.ar_inplace == ar_inplace and fused_graph.pack_state_slabs == pack_state_slabs,
                "incompatible Metal region partition")
    graph = fused_graph or fuse_model(spec, overlay, enabled_rules=enabled_rules, disabled_rules=disabled_rules,
                       ar_inplace=ar_inplace, pack_state_slabs=pack_state_slabs,
                       profile_or_hw=profile, registry=custom_registry, prefusion=prefusion,
                       cost_guided=cost_guided, allow_sibling_fusion=allow_sibling_fusion,
                       cost_profile=cost_profile, proof_carrying_verify=proof_carrying_verify)
    tensors = {t.name: t for op in spec.ops for t in op.outputs}
    states = {s.name: s for s in spec.state_slots}
    # Standalone KV slots retain their declared stride even for a short lease.
    layout = emitters.certified_layout(graph, weights, length if pack_state_slabs else spec.max_len)
    if (layout is not None and isinstance(spec.contract, DraftKLNeutral)
            and not isinstance(weights, native.Qwen4NativeWeights)
            and any(w.codec == "q4_g64" and layout.descs[w.name].physical_codec != w.codec
                    for pack in spec.weight_packs for w in pack.weights)):
        # The native embedding may be dense. Preserve the declared draft
        # computation using standalone emitters when the ABI cannot express it.
        layout = None
    certified = layout is not None
    if not certified:
        layout = _Layout(graph, weights, length, tensors, debug_logits)
    elif isinstance(weights, Mapping):
        _bind_certified(layout, graph, weights)
    _verify_precision(graph, layout, profile, weights)
    if weights is not None:
        require(all(slot.slot_id in layout.bindings for slot in layout.slots
                    if slot.storage is StorageClass.WEIGHT_RO), "missing physical weight")
    contexts, peak, proposed = [], {}, {}
    for kind, width in _widths(spec, buckets, overlay.batch if overlay else None):
        # A live decoder must finish selection before publishing any state.
        journal_ar = weights is not None or not ar_inplace or getattr(layout, "mtp", False)
        effective = "target_vacr" if kind == "target_ar" and journal_ar else kind
        tape_cls = emitters.TapeView if certified else kernels.Tape
        tape = tape_cls(layout, width, "ar" if effective == "target_ar" else "verify")
        ctx = EmitContext(graph, layout, tape, effective, certified, tensors, states, debug_logits, profile, custom_registry)
        # A supplied partition must retain one trace entry per verified region.
        proposed[id(ctx)] = _emit(ctx, registry, record_region, enable_glue=enable_glue,
                                  fixed_partition=fused_graph is not None)
        contexts.append((kind, ctx))
    if certified and not pack_state_slabs:
        _unstack_native(layout, states, contexts)
    _verify_views(graph, layout, certified and pack_state_slabs)
    clear = {layout.logical[s.name][0] for s in spec.state_slots if s.lifetime == "round_temp"}
    symbolic = report.execution_plan
    if symbolic.ltw_slab_slot >= 0:
        size = symbolic.slots[symbolic.ltw_slab_slot].nbytes
        clear.add(_add(layout, "$ltw", (size,), "uint8", StorageClass.LTW_SLAB))
    fills = tuple(FillNode(f"clear_{i}", i, 0, layout.slots[i].nbytes) for i in sorted(clear))
    for _, ctx in contexts:
        for arena, size in _color(ctx.tape).items():
            peak[arena] = max(peak.get(arena, 0), size)
    for name, size in peak.items():
        _add(layout, name, (size,), "uint8", StorageClass.SCRATCH_TEMP)
    memory = _hardware(profile).memory
    allocated = sum((s.nbytes + s.align - 1) // s.align * s.align for s in layout.slots)
    require(allocated <= memory.main_level().full_hit_bytes, "native layout exceeds device memory")
    groups = {}
    for kind, ctx in contexts:
        physical = None if pack_state_slabs else report.physical_plan
        starts = proposed[id(ctx)]
        plan = _build(ctx, registry, physical, mode, fills, starts)
        if plan is None:
            # Verify the baseline first, then restore each safe proposal.
            # The original scratch coloring covers every subset.
            windows = {i: ctx.tape.concurrent.pop(i) for i in sorted(starts)}
            accepted = set()
            plan = _build(ctx, registry, physical, mode, fills, accepted)
            for start, stop in windows.items():
                ctx.tape.concurrent[start] = stop
                trial = _build(ctx, registry, physical, mode, fills, accepted | {start})
                if trial is None:
                    del ctx.tape.concurrent[start]
                else:
                    accepted.add(start)
                    plan = trial
        if schedule_dag_opt:
            from ...lower.dag_scheduler import reschedule_execution_plan

            plan = reschedule_execution_plan(
                plan, profile, layout_map=layout.logical, eliminate_war=eliminate_war_aliases,
                force_direct=mode == "direct_m4", cache_line_bytes=memory.cache_line_bytes,
                cost_guided=False)
            assert_formal_ir_valid(None, from_hardware(_hardware(profile)), lift_execution_plan(plan))
        groups.setdefault(kind, []).append(plan)
    return CompiledMetal4Model(graph, {k: tuple(v) for k, v in groups.items()}, tuple(layout.slots),
                               layout.ids, layout.logical, layout.bindings, layout.descs, length, mode,
                               registry, report, weights is None, debug_logits, ext, pipelined,
                               memory.cache_line_bytes)


class Metal4ModelEpisode(native.Qwen4NativeEpisode):
    """An exclusive lease. The inherited dispatch validates controls, commits
    asynchronously, then prepares the next ring slot before waiting for the GPU.
    """

    def __init__(self, engine, bundle, lease):
        super().__init__(engine, bundle, lease)
        self._captured_logit_rows = 0

    def dispatch(self, kind, rcb, ctrl, profile, anticipate=None):
        # Includes commit-only dispatches, which bypass the runner's _target.
        self._captured_logit_rows = 0
        receipt = super().dispatch(kind, rcb, ctrl, profile, anticipate)
        self.feature_rows = 0
        return receipt

    def _validate_controls(self, kind, rcb, ctrl):
        super()._validate_controls(kind, rcb, ctrl)
        require(rcb.active_M <= self.bundle.verify_width, "verification exceeds deployment width")
        if self.bundle.requires_features and kind != "target_commit":
            m = rcb.active_M
            require(getattr(self, "feature_rows", 0) == m and ctrl.accept_path[:m] == tuple(range(m)),
                    "supply one ordered draft feature row per candidate")
            require(ctrl.emitted_tokens[:m] == rcb.tokens[:m], "draft tokens disagree with round control")

    def _view(self, name, stream=0):
        self.engine._check(self)
        slot, offset, size = self.bundle.logical_slot_map[name]
        streams = self.bundle.spec.max_batch
        require(0 <= stream < streams, "invalid stream")
        if self.ring == 0:
            self.prepared = None  # maintenance copies reuse this command buffer
        return slot, offset + stream * (self.bundle.slots[slot].nbytes // streams), size

    def read_state(self, logical_name, *, stream=0):
        return self.session.read_slot_range(*self._view(logical_name, stream))

    def write_state(self, logical_name, data, *, stream=0):
        slot, offset, size = self._view(logical_name, stream)
        dtype = self.bundle.slots[slot].dtype
        if isinstance(data, np.ndarray):
            data = (native._bf16_bits(data) if dtype in ("bf16", "bfloat16")
                    else data.astype(_dtype(dtype), copy=False)).tobytes()
        data = bytes(data)
        require(len(data) == size, f"expected {size} bytes for {logical_name}")
        with self._submitted():
            self._captured_logit_rows = 0
            self.session.write_slot_range(slot, offset, data)
            self.pending = None

    def read_logits(self, active_m=1):
        self.engine._check(self)
        require(self.bundle.debug_logits and type(active_m) is int and 1 <= active_m <= self._captured_logit_rows,
                "invalid or uncaptured logits read")
        if self.ring == 0:
            self.prepared = None
        vocab = self.bundle.spec.vocab
        raw = self.session.read_slot_range(self.bundle.slot_ids["debug_logits"], 0, active_m*vocab*2)
        bits = np.frombuffer(raw, "<u2").astype(np.uint32) << 16
        return bits.view(np.float32).reshape(1, active_m, vocab)

    def write_features(self, data):
        """Supply one wide feature row per candidate for a standalone draft."""
        self.engine._check(self)
        require(self.bundle.requires_features, "no external features input")
        slot = self.bundle.slot_ids["features"]
        rows = _dense_storage(np.asarray(data), self.bundle.slots[slot].dtype)
        stride = self.bundle.slots[slot].nbytes // 8
        require(0 < rows.nbytes <= 8*stride and rows.nbytes % stride == 0, "invalid feature rows")
        self.prepared = None
        with self._submitted():
            self._captured_logit_rows = 0
            self.session.write_slot_range(slot, 0, rows.tobytes())
            self.pending = None
            self.feature_rows = rows.nbytes // stride

    def step_ar(self, token_id, **options):
        return self.engine.step_ar(self, token_id, **options)

    def prefill(self, tokens, **options):
        return self.engine.prefill(self, tokens, **options)

    def verify_candidates(self, tokens, **options):
        return self.engine.verify_candidates(self, tokens, **options)

    def commit_candidates(self, accepted_path):
        return self.engine.commit_candidates(self, accepted_path)

    def step_vacr(self, tokens, **options):
        return self.engine.step_vacr(self, tokens, **options)

    def close(self):
        was_closed = self.closed
        receipt = super().close()
        require(was_closed or receipt is not None, "missing Metal cleanup receipt")
        if receipt is not None:
            _validate_wipe(receipt, sum(s.nbytes for s in self.bundle.slots
                                        if s.storage is not StorageClass.WEIGHT_RO))
            require(receipt.wiped_slots == self.bundle.execution_plan.wipe_slots
                    and not self.session.external_queue_crossings, "Metal episode failed cleanup")
            self.engine.wipe_receipt = receipt
        return receipt


class Metal4ModelRunner:
    """Compile pipelines once and bind fresh mutable storage for each episode."""

    def __init__(self, compiled, *, runner=None, ext=None, pipelined=True):
        native._flags(pipelined=pipelined)
        self.compiled = compiled
        self.config = compiled.spec
        self.pipelined = compiled.pipelined and pipelined
        self.runner = runner or Metal4Runner(mode=compiled.mode, ext=ext if ext is not None else compiled.ext)
        self.program = None
        self.wipe_receipt = None

    def open_episode(self, max_len=None):
        c = self.compiled
        require(not c.shape_only, "shape-only model has no live weight bindings")
        require(c.spec.max_batch == 1, "the round control ABI requires a single active stream")
        length = c.max_len if max_len is None else index(max_len)
        require(1 <= length <= c.max_len, "invalid episode capacity")
        if self.program is None:
            self.program = self.runner.compile_buckets((), mode=c.mode, named_plans=c.named_plans,
                                                       cache_line_bytes=c.cache_line_bytes)
        self.wipe_receipt = None
        bindings = c._episode_bindings(getattr(self.runner, "ext", None))
        ep = Metal4ModelEpisode(self, c, self.runner.open_episode(self.program, bindings))
        ep.max_len = length
        return ep

    def _check(self, ep):
        if ep.engine is not self or ep.closed:
            raise RuntimeError("foreign or closed Metal episode")

    def _target(self, ep, kind, tokens, *, parents=None, capture_logits=False, profile=False,
                prompt=False, anticipate=None):
        self._check(ep)
        native._flags(capture_logits=capture_logits)
        tokens = native._ids(tokens, self.config.vocab)
        require(len(tokens) <= self.compiled.verify_width, "verification exceeds deployment width")
        require(not capture_logits or self.compiled.debug_logits, "debug logits disabled")
        ar = kind == "target_ar"
        widths = [p.bucket_m for p in self.compiled.named_plans.get(kind, ()) if p.bucket_m >= len(tokens)]
        require(widths, f"no {kind} bucket for {len(tokens)} rows")
        rcb = native._control(ep, tokens, parents, ar=ar, capture=capture_logits, prefill=prompt)
        rcb = replace(rcb, bucket_M=max(widths) if prompt else min(widths))
        flags = (native._LOGITS if capture_logits else 0) | (native._PREFILL if prompt else 0)
        ctrl = ModelCtrl(ctrl_flags=flags, bonus_token=-1, emitted_tokens=(-1,)*8)
        if self.compiled.requires_features:
            ctrl = replace(ctrl, emitted_tokens=rcb.tokens, accept_path=tuple(range(8)))
        if anticipate == ("target_ar", 1):
            anticipate = self._ar_bucket()
        receipt = ep.dispatch(kind, rcb, ctrl, profile, anticipate)
        with ep._submitted():
            ep._captured_logit_rows = len(tokens) if capture_logits else 0
            logits = ep.read_logits(len(tokens)) if capture_logits else None
            ep.pending = rcb if kind == "target_verify" else None
            if ep.pending is None:
                ep.pos += ep.ctrl.accepted_len
            return native.RoundResult(ep.ctrl, receipt, logits)

    def _ar_bucket(self):
        plans = self.compiled.named_plans
        if "target_ar" in plans:
            return "target_ar", 1
        return "target_vacr", min(p.bucket_m for p in plans["target_vacr"])

    def step_ar(self, ep, token_id, *, profile=False, capture_logits=False, anticipate=("target_ar", 1)):
        kind, _ = self._ar_bucket()
        return self._target(ep, kind, (token_id,), profile=profile, capture_logits=capture_logits,
                            anticipate=anticipate)

    def verify_candidates(self, ep, tokens, *, parents=None, capture_logits=False):
        return self._target(ep, "target_verify", tokens, parents=parents, capture_logits=capture_logits)

    def commit_candidates(self, ep, accepted_path):
        return native.Qwen4NativeMetal4Engine.commit_candidates(self, ep, accepted_path)

    def step_vacr(self, ep, tokens, *, parents=None, capture_logits=False, profile=False):
        return self._target(ep, "target_vacr", tokens, parents=parents,
                            capture_logits=capture_logits, profile=profile)

    def prefill(self, ep, prompt_ids, *, capture_logits=False, anticipate=None, profile=False):
        self._check(ep)
        tokens = native._ids(prompt_ids, self.config.vocab)
        require(ep.pos + len(tokens) <= ep.max_len, "prompt exceeds episode capacity")
        buckets = tuple(p.bucket_m for p in self.compiled.named_plans.get("target_vacr", ()))
        bucket = max(buckets, default=1)
        # A new round resets transient state and publishes FIFO updates for the next token.
        if any(s.lifetime == "round_temp" or s.kind == "ring_fifo" for s in self.config.state_slots):
            bucket = 1
        width = min(bucket, self.compiled.verify_width)
        if width == 1 and "target_ar" in self.compiled.named_plans:
            kind, target_bucket = "target_ar", 1
        else:
            kind = "target_vacr"
            target_bucket = min((p.bucket_m for p in self.compiled.named_plans.get(kind, ())
                                 if p.bucket_m >= width), default=bucket)
        chunks = []
        with ep._submitted():
            for i in range(0, len(tokens), width):
                upcoming = (kind, target_bucket) if i + width < len(tokens) else anticipate
                if kind == "target_ar":
                    result = self.step_ar(ep, tokens[i], capture_logits=capture_logits,
                                          anticipate=upcoming, profile=profile)
                else:
                    result = self._target(ep, kind, tokens[i:i+width], prompt=True,
                                          capture_logits=capture_logits, anticipate=upcoming, profile=profile)
                if capture_logits:
                    chunks.append(result.logits)
            return replace(result, logits=np.concatenate(chunks, axis=1)) if chunks else result

    def generate_ar(self, prompt_ids, max_new_tokens, *, eos_ids=(), max_len=None,
                    profile=False, pipelined=None):
        native._profile(profile)
        if pipelined is not None:
            native._flags(pipelined=pipelined)
        count = index(max_new_tokens)
        require(count >= 0, "negative generation length")
        stop, tokens = set(eos_ids or ()), []
        ar = self._ar_bucket()
        with self.open_episode(max_len) as ep:
            if pipelined is not None:
                ep.pipelined = pipelined
            # Prepared command buffers are keyed by profiling mode as well as geometry.
            first = self.prefill(ep, prompt_ids, anticipate=ar if count > 1 else None, profile=profile)
            if count:
                tokens.append(first.next_token)
            ep.receipts.clear()
            ep.prepare_us = ep.exposed_prepare_us = ep.commit_us = 0.
            start = perf_counter()
            while len(tokens) < count and tokens[-1] not in stop and ep.pos < ep.max_len:
                remaining = min(count - len(tokens), ep.max_len - ep.pos)
                result = self.step_ar(ep, tokens[-1], profile=profile,
                                      anticipate=ar if remaining > 1 else None)
                tokens.append(result.next_token)
            wall = (perf_counter() - start) * 1000
            crossings = ep.session.external_queue_crossings
        emitted = max(0, len(tokens) - 1)
        rounds = len(ep.receipts)
        n = max(1, rounds)
        gpu = (sum(r.gpu_ms for r in ep.receipts) if ep.receipts and
               all(r.gpu_ms is not None for r in ep.receipts) else None)
        timing = dict(rounds=rounds, emitted=emitted, E_L=emitted/n,
                      wall_ms_per_round=wall/n, gpu_ms_per_round=None if gpu is None else gpu/n,
                      wall_tok_s=1000*emitted/max(wall, 1e-9),
                      gpu_tok_s=1000*emitted/gpu if gpu else None,
                      mean_prepare_encode_us=ep.prepare_us/n,
                      mean_exposed_prepare_us=ep.exposed_prepare_us/n,
                      mean_commit_cpu_us=ep.commit_us/n,
                      mean_cpu_encode_us=(ep.prepare_us+ep.commit_us)/n,
                      mean_host_gap_us=None if gpu is None else 1000*(wall-gpu)/n,
                      external_queue_crossings=crossings, wipe_receipt=ep.wipe_receipt)
        return native.GenerationResult(tokens, timing)

    def read_state(self, ep, logical_name, **options):
        self._check(ep)
        return ep.read_state(logical_name, **options)

    def write_state(self, ep, logical_name, data, **options):
        self._check(ep)
        return ep.write_state(logical_name, data, **options)

    def read_logits(self, ep, active_m=1):
        self._check(ep)
        return ep.read_logits(active_m)
