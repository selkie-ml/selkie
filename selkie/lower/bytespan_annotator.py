"""Refine known tape effects without changing argument offsets or dispatches.

All spans are relative to the argument. An absent proof leaves the original
binding in force, including its full tail when the length is unspecified.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
import re
import sys
from typing import Protocol

from ..contracts import require
from .execution_ir import (
    AccessMode, BarrierKind, BufferBinding, BufferSlot, ByteSpan, CopyNode, EpochStep,
    FillNode, KernelArtifactRef, LaunchNode, StorageClass, expand_binding_effects,
)

_R, _W = AccessMode.READ, AccessMode.WRITE
_Op = LaunchNode | CopyNode | FillNode
_Layout = Mapping[str, tuple[int, int, int]]
_Views = Mapping[tuple[int, int], int]
_Kernels = Mapping[str, KernelArtifactRef]


class Arena(Protocol):
    """An optional layout supplied by the compiler owning the scratch buffer."""

    def annotate(self, op: LaunchNode, binding: BufferBinding, slot: BufferSlot) -> BufferBinding:
        ...


_ArenaOptions = Arena | Mapping[str, object] | None


def _state_views(layout: _Layout | None) -> _Views:
    views = {}
    for slot, offset, size in (layout or {}).values():
        # Multiple names can alias a common base. Keep the outermost view.
        key = slot, offset
        views[key] = max(views.get(key, 0), size)
    return views


def _state_spans(op: LaunchNode, b: BufferBinding, views: _Views,
                 kernels: _Kernels) -> tuple[ByteSpan, ...]:
    offsets = [b.byte_offset]
    if b.access is _W:
        kernel = kernels.get(op.kernel_id)
        if kernel is None or not op.op_id.startswith("commit_kv_linear"):
            return ()
        # The generated switch dispatches one explicitly addressed view per
        # grid row. Never infer a partial write set from an incomplete switch.
        offsets = [int(x) for x in re.findall(r"\bslab\s*\+\s*(\d+)ul\b", kernel.msl_source)]
        if len(offsets) != op.grid[1] or len(set(offsets)) != len(offsets):
            return ()
    spans = []
    for offset in offsets:
        length = views.get((b.slot_id, offset))
        start = offset - b.byte_offset
        if not length or start < 0:
            return ()
        spans.append(ByteSpan(start, start + length, b.access))
    return tuple(spans)


def annotate_binding_bytespan(
    op: LaunchNode, binding: BufferBinding, slot: BufferSlot, *,
    state_views: _Views | None = None, kernels_by_id: _Kernels | None = None,
    bucket_m: int = 1, arena: _ArenaOptions = None,
) -> BufferBinding:
    """Bound a single effect using a (slot, offset) view index or arena layout."""
    b = binding
    require(slot.slot_id == b.slot_id, "binding and slot disagree")
    if b.spans:
        return b
    if arena is not None:
        provider = _InklingArena(**arena) if isinstance(arena, Mapping) else arena
        result = provider.annotate(op, b, slot)
    elif slot.storage in (StorageClass.WEIGHT_RO, StorageClass.CTRL_IO):
        return b
    elif slot.name.startswith("$state.") and state_views:
        spans = _state_spans(op, b, state_views, kernels_by_id or {})
        result = replace(b, spans=spans)
    else:
        size = b.nbytes
        if not size and slot.name.startswith(("delta_", "qsa_")) and slot.shape:
            # Native commits index every layer by grid coordinates, unlike
            # per-layer scans, which receive a rebased pointer.
            if "commit" in op.op_id or "publish" in op.op_id:
                return b
            size, remainder = divmod(slot.nbytes, slot.shape[0])
            if remainder or not size or b.byte_offset % size:
                return b
        elif not size and (".pending_" in slot.name
                           or slot.name in ("debug_logits", "target_pending_hidden")):
            if slot.shape[:1] == (8,) and slot.nbytes % 8 == 0 and not b.byte_offset:
                size = bucket_m * (slot.nbytes // 8)
        elif not size and slot.name == "target_wide_hidden":
            size = slot.nbytes - b.byte_offset
        if not size:
            return b
        result = replace(b, spans=(ByteSpan(0, size, b.access),))
    if result.spans:
        expand_binding_effects(slot, result)
    return result


def _annotate_ops(
    ops: Iterable[_Op], slots: Sequence[BufferSlot], views: _Views, kernels: _Kernels,
    bucket_m: int, arena: Arena | None,
) -> tuple[_Op, ...]:
    def annotate(op: _Op) -> _Op:
        if not isinstance(op, LaunchNode):
            return op
        bindings = tuple(annotate_binding_bytespan(
            op, b, slots[b.slot_id], state_views=views, kernels_by_id=kernels,
            bucket_m=bucket_m, arena=arena) for b in op.bindings)
        return replace(op, bindings=bindings)

    return tuple(map(annotate, ops))


def annotate_state_view_spans(plan, ops: Iterable[_Op],
                              layout_map: _Layout) -> tuple[_Op, ...]:
    """Use a compiled model's logical_slot_map and immutable kernel sources."""
    return _annotate_ops(ops, plan.slots, _state_views(layout_map),
                         {k.kernel_id: k for k in plan.kernels}, plan.bucket_m, None)


def annotate_epochs_bytespans(
    epochs: Iterable[EpochStep], slots: Sequence[BufferSlot], *,
    layout_map: _Layout | None = None, kernels: Iterable[KernelArtifactRef] | _Kernels | None = None,
    bucket_m: int = 1, arena: _ArenaOptions = None,
) -> tuple[EpochStep, ...]:
    """Annotate before plan assembly, retaining epoch order and explicit fences."""
    views = _state_views(layout_map)
    by_id = kernels if isinstance(kernels, Mapping) else {k.kernel_id: k for k in kernels or ()}
    provider = _InklingArena(**arena) if isinstance(arena, Mapping) else arena
    return tuple(replace(e, ops=_annotate_ops(e.ops, slots, views, by_id, bucket_m, provider))
                 for e in epochs)


def annotate_plan_bytespans(plan, layout_map: _Layout | None = None, *, arena: _ArenaOptions = None):
    """Recompute ordinary barriers and verify the tape without regrouping ops.

    Pass an arena provider or a dictionary of annotate_inkling_arena_spans
    options. A live_rows limit specializes the plan to that upper bound.
    """
    epochs = annotate_epochs_bytespans(plan.epochs, plan.slots, layout_map=layout_map,
                                       kernels=plan.kernels, bucket_m=plan.bucket_m, arena=arena)
    # Unscoped barriers can carry a classifier witness even when its source
    # and owners touch disjoint bytes. Only infer slot-scoped waits again.
    reset = (replace(e, pre_barrier=BarrierKind.NONE, barrier_slots=())
             if e.barrier_slots and e.pre_barrier in (BarrierKind.DEVICE_RAW, BarrierKind.EXEC_WAR) else e
             for e in epochs)
    return plan.with_epochs(reset, cache_line_bytes=128)


def annotate_inkling_arena_spans(
    ops: Iterable[_Op], slots: Sequence[BufferSlot], *, config: object | None = None,
    max_batch: int = 1, max_rows: int = 16, live_rows: int | None = None,
    shared: bool = False, chunk: bool = False, moe_mode: str = "scalar",
) -> tuple[_Op, ...]:
    """Bound visits, per-stream history and scratch for a speculative tape.

    max_rows is the allocation capacity. Only supply live_rows when the caller
    guarantees a tighter runtime bound for every dispatch of the resulting tape.
    """
    arena = _InklingArena(config=config, max_batch=max_batch, max_rows=max_rows,
                          live_rows=live_rows, shared=shared, chunk=chunk, moe_mode=moe_mode)
    return _annotate_ops(ops, slots, {}, {}, 1, arena)


class _InklingArena:
    def __init__(self, *, config=None, max_batch=1, max_rows=16, live_rows=None,
                 shared=False, chunk=False, moe_mode="scalar"):
        # A speculative tape's producer already loaded both layout providers.
        # Resolve them only here so importing lowering never loads a backend.
        package = __package__.rpartition(".")[0] + ".backends.metal4."
        plan = sys.modules.get(package + "inkling_ms_plan")
        kernels = sys.modules.get(package + "inkling_ms_spec_kernels")
        require(plan is not None and kernels is not None, "missing Inkling layout provider")
        c = plan.InklingMSConfig() if config is None else config
        self.config, self.rows, self.batch = c, max_rows, max_batch
        self.live = max_rows if live_rows is None else live_rows
        require(type(self.live) is int and 0 < self.live <= max_rows, "invalid live row bound")
        options = dict(max_batch=max_batch, max_rows=max_rows, nax_cascade=shared,
                       chunk_prefill=chunk, include_commit_buf=chunk, moe_mode=moe_mode)
        offsets, size = kernels.spec_arena_offsets(c, **options)
        self.size = (size + 127) & -128
        widths = dict(char=1, uint=4, bfloat=2, float=4, int=4)
        self.fields = {key: (offsets[key], count * widths[dtype])
                       for dtype, key, count in kernels.spec_arena_fields(c, **options)}
        self.table = plan._visit_table(c).tolist()
        self.sources = kernels.spec_sources_count(c)
        self.run_cap = kernels.spec_run_cap

    def annotate(self, op: LaunchNode, binding: BufferBinding, slot: BufferSlot) -> BufferBinding:
        match = re.match(r"v(\d+)_", op.op_id)
        if not match or not op.kernel_id.startswith("ms_") or binding.nbytes:
            return binding
        visit = int(match[1])
        require(visit < len(self.table), "invalid visit")
        name = op.kernel_id.removeprefix("ms_")
        if name.startswith(("wipe_slot", "prefix_copy")):
            return binding
        if slot.name == "visits":
            length = slot.nbytes if name == "commit_spec" else 128
            return replace(binding, spans=(ByteSpan(0, length, _R),))
        if binding.byte_offset:
            return binding
        if slot.name.startswith(("kv_", "shared_kv_", "conv_hist")) and binding.access is _R:
            # Runtime positions can address the entire context for this visit.
            shared = slot.name.startswith("shared_")
            streams = 1 if shared else self.batch
            history = slot.name == "conv_hist"
            require(len(slot.shape) == (4 if history else 5 if shared else 6)
                    and (shared or slot.shape[0] == streams), "invalid stream allocation")
            visits = len(self.table) if history else slot.shape[-5]
            index = visit if history else self.table[visit][2]
            stride, rem = divmod(slot.nbytes, streams * visits)
            require(not rem and index < visits, "invalid visit allocation")
            starts = ((s * visits + index) * stride for s in range(streams))
            return replace(binding, spans=tuple(ByteSpan(x, x + stride, _R) for x in starts))
        if slot.slot_id != 6 or slot.name != "scratch":
            return binding
        require(self.size == slot.nbytes, "Inkling scratch layout mismatch")
        return replace(binding, spans=self._scratch(op, name, visit))

    def _scratch(self, op: LaunchNode, name: str, visit: int) -> tuple[ByteSpan, ...]:
        _, _, _, sliding, mix, dynamic, blocks, boundary, msg, *_ = self.table[visit]
        c, rows, sources = self.config, self.rows, self.sources
        d, kv, f = c.d_model, c.kv_width, c.expert_dim
        spans = []

        def interval(key, mode, start, size):
            base, length = self.fields[key]
            require(0 <= start < start + size <= length, f"invalid {key} span for {name}")
            lo = base + start
            spans.append(ByteSpan(lo & -128, (lo + size + 127) & -128, mode))

        # Only row-guarded effects can shrink. Norm and quant write padding,
        # and panel loads access full 16-row tiles even for a short last tile.
        tiles = (c.vocab_size + 63) // 64
        per_row = dict(x=d*4, pre=d*4, blocks=d*4, raw=d*4, pair=d*4, low=128,
                       msg=d*4, msg_prob=sources*4, msg_src=d*4, bad=4, raw_vec=d*2,
                       partials=d*4, spec_k=kv, spec_v=kv, proj=(273*c.n_heads+2*kv)*2,
                       attn=c.n_heads*256, logits=c.n_experts*4, probs=32, lhs=32, inv=32,
                       hidden=8*f*2, scores=tiles*4, ids=tiles*4)
        if f <= d:
            per_row["projected"] = 8*d*2
        if name in ("post_qkv", "nvfp4_gate_t8", "mxfp8_gate_t8"):
            per_row["features"] = d*2

        def add(key, mode=_R, start=0, size=None):
            if size is None:
                size = self.fields[key][1] - start
            if size and self.live < rows and key in per_row:
                stride = per_row[key] * rows
                require(start % stride == size % stride == 0, f"misaligned {key} plane")
                for pos in range(start, start + size, stride):
                    interval(key, mode, pos, per_row[key] * self.live)
            elif size:
                interval(key, mode, start, size)

        def fields(read="", write=""):
            for key in read.split():
                add(key)
            for key in write.split():
                add(key, _W)

        def stage(start, width):
            if "commit_raw" in self.fields:
                for row in range(rows):
                    offset = (visit * rows + row) * c.conv_width + start
                    add("commit_raw", _W, 2 * offset, 2 * width)

        mlp = "_mlp_" in op.op_id
        planes = 1 if mlp or (sliding and not mix) else 3
        volume = planes * rows * d

        def message():
            first = msg + (3 if mlp else 0)
            if "msg" in self.fields:
                add("msg", _R, first*rows*d*4, volume*4)
            else:
                add("msg_src")
                add("msg_prob", _R, first*rows*sources*4, planes*rows*sources*4)

        if name == "embed":
            fields(write="x bad")
        elif name == "save":
            fields("x", "pre")
        elif name == "restore":
            fields("pre", "x")
        elif name == "messages":
            add("x")
            end = (c.loop_end - 1) // c.n_layers_per_attn_res_block + 1
            add("blocks", _R, (end-sources+1)*rows*d*4, (sources-1)*rows*d*4)
            fields(write="msg" if "msg" in self.fields else "msg_src msg_prob")
        elif name in ("attn_read", "mlp_read"):
            add("x")
            count = blocks + (boundary if mlp else 0)
            add("blocks", _R, 0, count*rows*d*4)
            if boundary and not mlp:
                add("blocks", _W, blocks*rows*d*4, rows*d*4)
            add("raw", _W, 0, volume*4)
            if mix:
                message()
                add("pair", _W, 0, volume*4)
        elif name == "mix_down":
            add("pair", _R, 0, volume*4)
            add("low", _W, 0, planes*rows*128)
        elif name in ("mix_up", "mix_up_nax_attn3", "mix_up_nax_mlp1"):
            add("low", _R, 0, planes*rows*128)
            message()
            for mode in (_R, _W):
                add("raw", mode, 0, volume*4)
        elif name in ("attn_norm", "mlp_norm", "final_read"):
            if name == "final_read":
                fields("x blocks")
                planes, volume = 1, rows*d
            add("raw", _W if name == "final_read" else _R, 0, volume*4)
            add("features", _W, 0, volume*2)
            if not mlp:
                add("codes", _W, 0, volume)
                add("sx", _W, 0, planes*rows*4)
        elif name in ("proj6_kt1", "proj6_kt2"):
            add("codes", _R, 0, volume)
            add("sx", _R, 0, planes*rows*4)
            add("proj", _W)
        elif name == "post_qkv":
            fields("proj", "spec_k spec_v")
            stride = self.fields["proj"][1] // rows
            for row in range(self.live):
                interval("proj", _W, row*stride, 2*144*c.n_heads)
            if dynamic:
                first = int(planes == 3)
                add("features", _R, first*rows*d*2, (planes-first)*rows*d*2)
            if "commit_k" in self.fields:
                for key in ("commit_k", "commit_v"):
                    add(key, _W, visit*rows*kv, rows*kv)
                stage(0, 2*kv)
        elif name in ("sliding_spec", "glob_spec"):
            fields("proj spec_k spec_v", "attn")
        elif name == "rot128_quant_i8":
            fields("attn", "ocodes osx")
        elif name in ("oproj_kt1", "oproj_kt2", "oproj_raw"):
            raw = name == "oproj_raw"
            fields("osx" if raw else "ocodes", "raw_vec" if raw else "")
            # The dispatch bucket can be smaller than the underlying arena.
            splits = (4 if op.grid[1] == 16 else 2) if raw else op.grid[1]
            add("partials", _R if raw else _W, 0, splits*rows*d*4)
        elif name in ("oproj_conv_res", "moe_conv_res"):
            moe = name == "moe_conv_res"
            fields("raw_vec", "x")
            if moe or not boundary:
                add("x")
            stage(2*kv + moe*d, d)
        elif name in ("router_top8_t8", "router_top8_t16", "router_top8_t32"):
            fields("logits", "bad probs lhs inv n_runs")
            runs = self.run_cap(rows, int(name.rsplit("_t", 1)[1]))
            for key in ("run_start", "run_len", "run_expert"):
                add(key, _W, 0, runs*4)
        elif name in ("nvfp4_gate_t8", "nvfp4_down_t8", "mxfp8_gate_t8",
                      "mxfp8_down_t8", "s1_map_bkt_m32_down"):
            mapped = name.startswith("s1_")
            runs = self.run_cap(rows, 32 if mapped else 8)
            add("n_runs")
            for key in ("run_start", "run_len", "run_expert"):
                add(key, _R, 0, runs*4)
            if mapped:
                fields("nl moe_q moe_sx", "projected")
                add("large", _R, 0, runs*4)
            elif "_gate_" in name:
                fields("lhs", "hidden")
                add("features", _R, 0, rows*d*2)
            else:
                fields("hidden", "projected")
        elif name == "moe_raw":
            fields("projected inv probs", "raw_vec")
        elif name == "head_kt2":
            add("codes", _R, 0, rows*d)
            add("sx", _R, 0, rows*4)
            fields(write="scores ids")
        elif name == "pack":
            fields("scores ids bad")
        elif name == "commit_spec":
            fields("commit_raw commit_k commit_v")
        return tuple(spans)
