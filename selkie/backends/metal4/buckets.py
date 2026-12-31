"""Lower captured Metal launches and build a whole-round scheduling fixture."""
from dataclasses import dataclass, replace
from functools import cached_property
from hashlib import sha256
from math import isfinite

import numpy as np

from ...contracts import require
from ...hw_knowledge import HardwareKnowledge
from ...ir import AccessMode
from ...lower.execution_plan import (
    BarrierKind, BufferBinding, BufferEffects, BufferSlot, CopyNode, EpochStep, ExecutionPlan,
    FillNode, GridPolicy, KernelArtifactRef, LaunchNode, RCB_BUFFER_INDEX, RoundControlBlock, StorageClass,
    build_execution_plan,
)


@dataclass(frozen=True, slots=True)
class SiblingConfig:
    lm_head_parallel_child_logits: bool = True
    tapmix_parallel_draft: bool = True
    kv_scatter_parallel_draft: bool = True
    split_proj6_ogate_parallel_attn: bool = False
    postconv_parallel_router: bool = False


class ScratchArenaPlanner:
    """First-fit allocation in start order, with inclusive step lifetimes."""

    def __init__(self, terms=()):
        self._terms = {}
        for term in terms:
            self.add(*term)

    def add(self, temp_id, nbytes, first_write_step, last_read_step, align=128):
        require(temp_id not in self._terms, f"duplicate temporary {temp_id}")
        require(all(type(n) is int for n in (nbytes, first_write_step, last_read_step, align))
                and nbytes > 0 and 0 <= first_write_step <= last_read_step
                and align > 0 and align & (align - 1) == 0, "invalid lifetime or size/alignment")
        self._terms[temp_id] = first_write_step, last_read_step, nbytes, align
        self.__dict__.pop("_layout", None)

    @cached_property
    def _layout(self):
        offsets, live = {}, []
        peak = 0
        for name, (start, end, size, align) in sorted(self._terms.items(), key=lambda t: t[1][0]):
            live = sorted(block for block in live if block[2] >= start)
            offset = 0
            for lo, hi, _ in live:
                if offset + size <= lo:
                    break
                offset = (hi + align - 1) & -align
            offsets[name] = offset
            live.append((offset, offset + size, end))
            peak = max(peak, offset + size)
        return offsets, peak

    @property
    def total_bytes(self):
        return self._layout[1]

    @property
    def offsets(self):
        return self._layout[0].copy()

    @staticmethod
    def unified_nbytes(planners):
        """One episode executes a single bucket at a time."""
        return max((p.total_bytes for p in planners), default=0)


_Args = tuple[tuple[str, int, int] | tuple[str, int, int, int], ...]


@dataclass(frozen=True, slots=True)
class CapturedOp:
    """Arguments are (slot or temporary name, byte offset, argument index[, nbytes])."""
    op_id: str
    kernel_id: str
    entry_name: str
    msl_source: str
    grid: tuple[int, int, int]
    threads: tuple[int, int, int]
    inputs: _Args
    outputs: _Args
    tg_mem_bytes: int = 0
    tg_mem_index: int = 0
    uses_rcb: bool = True
    support_icb: bool = True
    dispatch_threads: bool = False
    sibling_group: str = ""
    atomic_slots: _Args = ()
    est_bw_gbs: float = 0.0
    grid_policy: GridPolicy = GridPolicy.DEFAULT


def _arguments(op):
    for args, access in ((op.inputs, AccessMode.READ), (op.outputs, AccessMode.WRITE),
                         (op.atomic_slots, AccessMode.ATOMIC_ADD)):
        for arg in args:
            require(type(arg) is tuple and len(arg) in (3, 4), "invalid captured argument")
            name, offset, index = arg[:3]
            yield name, offset, index, arg[3] if len(arg) == 4 else 0, access


@dataclass(slots=True)
class _SiblingGroup:
    ops: list[CapturedOp]
    effects: BufferEffects
    bandwidth: float


def _bw_cap(peak_bw_gbs=None, hw=None):
    require(peak_bw_gbs is None or type(peak_bw_gbs) in (int, float)
            and isfinite(peak_bw_gbs) and peak_bw_gbs > 0, "invalid peak bandwidth")
    cap = float("inf") if peak_bw_gbs is None else 0.85 * peak_bw_gbs
    if hw is not None:
        require(isinstance(hw, HardwareKnowledge), "expected hardware knowledge")
        cap = min(cap, hw.sync.bw_concurrency_cap * hw.memory.main_level().read_gbs)
    return cap


def _over_budget(cap, bandwidth):
    return bandwidth > cap


def _group_ops(ops, slots, temporaries, rcb_slot, peak_bw_gbs=None, hw=None):
    """Check sibling hints in logical buffers before assigning any arena offsets."""
    logical = {s.name: s for s in slots}
    require(not logical.keys() & temporaries.keys(), "duplicate temporary and slot name")
    for index, (name, size) in enumerate(temporaries.items(), len(slots)):
        require(type(size) is int and size > 0, "invalid temporary size")
        logical[name] = BufferSlot(index, name, StorageClass.SCRATCH_TEMP, size)
    require(type(rcb_slot) is int and 0 <= rcb_slot < len(slots), "invalid RCB slot")
    bw_cap = _bw_cap(peak_bw_gbs, hw)
    groups = []
    for op in ops:
        require(type(op.est_bw_gbs) in (int, float) and isfinite(op.est_bw_gbs)
                and op.est_bw_gbs >= 0, "invalid estimated bandwidth")
        current = BufferEffects()
        for name, offset, index, length, access in _arguments(op):
            require(name in logical, f"unknown slot: {name}")
            slot = logical[name]
            current.add_binding(slot, BufferBinding(index, slot.slot_id, offset, access, length))
        if op.uses_rcb:
            current.add_binding(slots[rcb_slot], BufferBinding(
                RCB_BUFFER_INDEX, rcb_slot, 0, AccessMode.READ))
        if (groups and (hw is None or hw.sync.has_concurrent_epochs)
                and op.sibling_group and op.sibling_group == groups[-1].ops[0].sibling_group
                and not _over_budget(bw_cap, groups[-1].bandwidth + op.est_bw_gbs)
                and not any(current.hazards(groups[-1].effects))):
            groups[-1].ops.append(op)
            groups[-1].effects.extend(current)
            groups[-1].bandwidth += op.est_bw_gbs
        else:
            groups.append(_SiblingGroup([op], current, op.est_bw_gbs))
    return groups


def _wave_ends(groups, bw_cap):
    """Map each logical compute epoch to the last epoch that could overlap it."""
    ends, effects, bandwidth = [], BufferEffects(), 0.0
    for i, group in enumerate(groups):
        if (any(group.effects.hazards(effects))
                or _over_budget(bw_cap, bandwidth + group.bandwidth)):
            ends.extend([i - 1] * (i - len(ends)))
            effects, bandwidth = BufferEffects(), 0.0
        effects.extend(group.effects)
        bandwidth += group.bandwidth
    ends.extend([len(groups) - 1] * (len(groups) - len(ends)))
    return ends


def _merge_interval(spans, lo, hi):
    spans.append((lo, hi))
    spans.sort()
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    spans[:] = merged


def _interval_covered(spans, lo, hi):
    return any(a <= lo and hi <= b for a, b in spans)


def _counter_generations(groups, slot):
    """Separate independent elections without splitting command buffers.

    A device barrier retires counter writes but cannot reset the next election.
    Consecutive users of the same line get disjoint zeroed storage. Keep the
    caller's addresses for counters with ordinary reads or writes and clear
    those in place between users.
    """
    used = []
    generation = 0
    generations, resets = {}, {}
    slab = slot.slot_id
    first_write = next((i for i, group in enumerate(groups) if slab in group.effects.writes), len(groups))
    fixed = any(slab in group.effects.reads or
                any(arg[0] == slot.name for op in group.ops for arg in op.outputs)
                for group in groups[first_write:])
    for i, group in enumerate(groups):
        spans = group.effects.writes.get(slab, ())
        if any(lo < b and a < hi for lo, hi in spans for a, b in used):
            if fixed:
                resets[i] = spans
            else:
                generation += 1
                used.clear()
        if spans and generation:
            generations[i] = generation
        for lo, hi in spans:
            _merge_interval(used, lo, hi)
    return generations, resets


def _plan_scratch(groups, temporaries, copybacks, wave_ends=None, *, clears=None):
    starts, ends, written = {}, {}, {}
    for epoch, group in enumerate(groups):
        epoch_writes = []
        for op in group.ops:
            for name, offset, _, length, access in _arguments(op):
                if name in temporaries:
                    hi = offset + length if length else temporaries[name]
                    if access is AccessMode.READ:
                        require(name in starts and _interval_covered(written.get(name, ()), offset, hi),
                                f"temporary read before write: {name}")
                    else:
                        # Atomic addition reads the destination. Initialize only
                        # gaps, preserving partial producers and earlier sums.
                        if access is AccessMode.ATOMIC_ADD and clears is not None:
                            pos = offset
                            for lo, end in written.get(name, ()):
                                if pos >= hi:
                                    break
                                if pos < lo:
                                    clears.setdefault(epoch, []).append((name, pos, min(lo, hi)))
                                pos = max(pos, end)
                            if pos < hi:
                                clears.setdefault(epoch, []).append((name, pos, hi))
                            # A second argument may alias part of the same sum.
                            _merge_interval(written.setdefault(name, []), offset, hi)
                        starts.setdefault(name, epoch)
                        epoch_writes.append((name, offset, hi))
                    ends[name] = wave_ends[epoch] if wave_ends is not None else epoch
        for name, lo, hi in epoch_writes:
            _merge_interval(written.setdefault(name, []), lo, hi)
    for src, _, _ in copybacks:
        require(src in starts and _interval_covered(written.get(src, ()), 0, temporaries[src]),
                f"unwritten copyback temporary: {src}")
        ends[src] = len(groups)
    return ScratchArenaPlanner((name, temporaries[name], start, ends[name])
                               for name, start in starts.items())


def _copyback_launch(chunk, index, slots):
    """Copy one 16 KiB tile per threadgroup, including a short final tile per destination."""
    base = min(c.src_off for c in chunk)
    end = max(c.src_off + c.nbytes for c in chunk)
    require((end - base) // 16 <= 2**32, "copyback span exceeds uint4 index range")
    bindings = [BufferBinding(0, chunk[0].src_slot, base, AccessMode.READ, end - base)]
    params = ["device const uint4 *arena [[buffer(0)]]"]
    # Imported state can have only 4-byte base alignment even at a 16-byte offset.
    vector = "packed_uint4" if any(slots[c.dst_slot].align < 16 for c in chunk) else "uint4"
    cases, tiles = [], []
    for arg, copy in enumerate(chunk, 1):
        bindings.append(BufferBinding(arg, copy.dst_slot, copy.dst_off, AccessMode.WRITE, copy.nbytes))
        params.append(f"device {vector} *dst{arg} [[buffer({arg})]]")
        cases.append(f"case {arg}u: dst = dst{arg}; break;")
        start, count = (copy.src_off - base) // 16, copy.nbytes // 16
        for i in range(0, count, 1024):
            tiles.append(f"uint4({arg}u, {start + i}u, {i}u, {min(1024, count - i)}u)")

    table = ",\n    ".join(tiles)
    # All widths and named plans share the runner's kernel dictionary.
    name = f"selkie_copyback_{index}_{sha256((vector + table).encode()).hexdigest()[:16]}"
    source = f"""#include <metal_stdlib>
using namespace metal;
constant uint4 TILES[{len(tiles)}] = {{
    {table}
}};
kernel void {name}({', '.join(params)},
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tg3 [[threadgroup_position_in_grid]]) {{
    uint4 tile = TILES[tg3.x];
    device {vector} *dst = nullptr;
    switch (tile.x) {{
        {' '.join(cases)}
        default: return;
    }}
    for (uint i = tid3.x; i < tile.w; i += 256u)
        dst[tile.z + i] = {vector}(arena[tile.y + i]);
}}
"""
    threads = (256, 1, 1)
    kernel = KernelArtifactRef(name, name, sha256(source.encode()).hexdigest(), source, True, threads)
    op = LaunchNode(name, name, (len(tiles), 1, 1), threads, 0, tuple(bindings),
                    uses_rcb=False, grid_policy=GridPolicy.FIXED)
    return kernel, op


def _compute_effects(group, slots, rcb_slot):
    effects = BufferEffects()
    for op in group:
        for binding in op.bindings:
            effects.add_binding(slots[binding.slot_id], binding)
        if op.uses_rcb:
            effects.add_binding(slots[rcb_slot], BufferBinding(
                RCB_BUFFER_INDEX, rcb_slot, 0, AccessMode.READ))
    return effects


def capture_graph_to_execution_plan(bucket_m, ops, slots, temporaries, *, rcb_slot, out_slot,
                                    ltw_slab_slot=-1, scratch_arena_nbytes=None,
                                    mode="hybrid_icb4", copybacks=(), clear_ltw_after=False,
                                    peak_bw_gbs: float | None = None,
                                    hw: HardwareKnowledge | None = None,
                                    relax_barriers: bool = False,
                                    lower_copybacks_compute: bool = False) -> ExecutionPlan:
    """Resolve names, pack temporaries and let L3 prove barriers and sibling safety.

    Slots describe persistent buffers. The arena is appended when needed. Each
    (temporary, destination slot name, byte offset) copyback keeps its full source
    alive through the last launch. Adjacent equal nonempty sibling hints permit
    concurrency only if accesses are disjoint or mutually readable and their
    combined estimated bandwidth fits the hardware cap and 85% of any explicit peak.
    Relaxed barriers allow independent epochs to overlap and reserve their scratch
    until the wave ends. Compute copybacks batch at least four aligned transfers
    into tiled launches.
    """
    require(mode in ("hybrid_icb4", "direct_m4"), "unknown Metal execution mode")
    slots, ops, copybacks = tuple(slots), tuple(ops), tuple(copybacks)
    persistent = {s.name: s for s in slots}
    bw_cap = _bw_cap(peak_bw_gbs, hw)
    siblings = _group_ops(ops, slots, temporaries, rcb_slot, peak_bw_gbs, hw)
    can_relax = relax_barriers and (hw is None or hw.sync.has_concurrent_epochs)
    wave_ends = _wave_ends(siblings, bw_cap) if can_relax else None
    clears = {}
    planner = _plan_scratch(siblings, temporaries, copybacks, wave_ends, clears=clears)
    offsets = planner.offsets
    size = planner.total_bytes if scratch_arena_nbytes is None else scratch_arena_nbytes
    require(type(size) is int and size >= planner.total_bytes, "undersized scratch arena")
    arena = len(slots)
    if size:
        slots += (BufferSlot(arena, "scratch_arena", StorageClass.SCRATCH_TEMP, size),)

    def binding(name, off, index, length, access):
        if name in offsets:
            return BufferBinding(index, arena, offsets[name] + off, access, length or temporaries[name] - off)
        return BufferBinding(index, persistent[name].slot_id, off, access, length)

    groups, kernels = [], {}
    generations, resets = {}, {}
    if ltw_slab_slot >= 0:
        require(ltw_slab_slot < len(slots), "invalid LTW slot")
        slab = slots[ltw_slab_slot]
        generations, resets = _counter_generations(siblings, slab)
        stride = (slab.nbytes + 127) & ~127
        if generations:
            # Preserve the slot layout across widths with different election counts.
            slab = replace(slab, nbytes=(1 + max(generations.values())) * stride)
            slots = (*slots[:ltw_slab_slot], slab, *slots[ltw_slab_slot + 1:])
        groups.append(([FillNode("clear_ltw_slab", ltw_slab_slot, 0, slab.nbytes)], 0.0))

    def launch(op, epoch):
        artifact = KernelArtifactRef(op.kernel_id, op.entry_name, sha256(op.msl_source.encode()).hexdigest(),
                                     op.msl_source, op.support_icb, op.threads)
        require(kernels.setdefault(op.kernel_id, artifact) == artifact,
                f"inconsistent kernel artifact: {op.kernel_id}")
        bindings = tuple(binding(*arg) for arg in _arguments(op))
        if epoch in generations:
            base = generations[epoch] * stride
            bindings = tuple(replace(b, byte_offset=base + b.byte_offset)
                             if b.slot_id == ltw_slab_slot else b for b in bindings)
        return LaunchNode(op.op_id, op.kernel_id, op.grid, op.threads, op.tg_mem_bytes, bindings,
                          uses_rcb=op.uses_rcb, dispatch_threads=op.dispatch_threads,
                          tg_mem_index=op.tg_mem_index, grid_policy=op.grid_policy)

    for epoch, group in enumerate(siblings):
        # Arena ranges may be reused. Clear immediately before first use,
        # after any previous occupant has retired.
        fills = [FillNode(f"clear_atomic_{epoch}_{i}", arena, offsets[name] + lo, hi - lo)
                 for i, (name, lo, hi) in enumerate(clears.get(epoch, ()))]
        fills.extend(FillNode(f"reset_ltw_{epoch}_{i}", ltw_slab_slot, lo, hi - lo)
                     for i, (lo, hi) in enumerate(resets.get(epoch, ())))
        if fills:
            groups.append((fills, 0.0))
        groups.append(([launch(op, epoch) for op in group.ops], group.bandwidth))

    copies = []
    for i, (src, dst, off) in enumerate(copybacks):
        require(dst in persistent and persistent[dst].storage in
                (StorageClass.EPISODE_RW, StorageClass.CTRL_IO), "invalid copyback destination")
        dst_id, length = persistent[dst].slot_id, temporaries[src]
        require(type(off) is int and 0 <= off <= persistent[dst].nbytes - length,
                "invalid blit destination")
        require(all(c.dst_slot != dst_id or off + length <= c.dst_off
                or c.dst_off + c.nbytes <= off for c in copies), "invalid or overlapping copybacks")
        copies.append(CopyNode(f"copyback_{i}_{src}", arena, offsets[src], dst_id, off, length))
    if lower_copybacks_compute:
        aligned, blits = [], []
        for c in copies:
            if (c.src_off | c.dst_off | c.nbytes) % 16 == 0:
                aligned.append(c)
            else:
                blits.append(c)
        if len(aligned) >= 4:
            launches = []
            for start in range(0, len(aligned), 29):
                kernel, op = _copyback_launch(aligned[start:start + 29], start // 29, slots)
                require(kernel.kernel_id not in kernels, "duplicate copyback kernel")
                kernels[kernel.kernel_id] = kernel
                launches.append(op)
            groups.append((launches, 0.0))
            copies = blits
    if clear_ltw_after:
        require(ltw_slab_slot >= 0, "missing LTW slab for final clear")
        copies.append(FillNode("release_ltw_slab", ltw_slab_slot, 0, slots[ltw_slab_slot].nbytes))
    if copies:
        groups.append((copies, 0.0))

    epochs = []
    unfenced, unfenced_bw = BufferEffects(), 0.0
    for i, (group, bandwidth) in enumerate(groups):
        compute = isinstance(group[0], LaunchNode)
        concurrent = len(group) > 1 and compute
        # Keep serial controls ordered. L3 upgrades data hazards to DEVICE_RAW.
        barrier, resources = (BarrierKind.EXEC_WAR if i else BarrierKind.NONE), ()
        # The native blit fence only orders blits before dispatches. Place it
        # before any dispatch even if the first counter use is much later.
        if compute and i and isinstance(groups[i-1][0][0], FillNode):
            resources = tuple(sorted({op.slot_id for op in groups[i-1][0]}))
            barrier = BarrierKind.BLIT_TO_DISPATCH
        if compute and can_relax:
            effects = _compute_effects(group, slots, rcb_slot)
            writes, reads = effects.hazards(unfenced)
            if writes or barrier is BarrierKind.BLIT_TO_DISPATCH:
                unfenced, unfenced_bw = effects, bandwidth
            else:
                if reads or _over_budget(bw_cap, unfenced_bw + bandwidth):
                    # An execution fence retires readers but leaves writes pending.
                    unfenced.reads.clear()
                    unfenced_bw = 0.0
                else:
                    barrier = BarrierKind.NONE
                unfenced.extend(effects)
                unfenced_bw += bandwidth
        epochs.append(EpochStep(i, concurrent, barrier, resources, tuple(group)))
    return build_execution_plan(bucket_m, slots, epochs, kernels.values(), rcb_slot=rcb_slot,
                                out_slot=out_slot, ltw_slab_slot=ltw_slab_slot,
                                force_direct=mode == "direct_m4", auto_barriers=True)


RCB_MSL = """
#include <metal_stdlib>
using namespace metal;
struct alignas(128) RoundControlBlock {
    ulong pos, seed, ltw_epoch;
    uint active_M, bucket_M, tree_depth, conv_cursor, ring_cursor, kv_span;
    uint flash_splits, flags, max_ctx, _rsv0;
    int tokens[8], anc[8];
    uint row_pos[8];
    ushort tree_mask[8];
    uint _pad[20];
};
static_assert(sizeof(RoundControlBlock) == 256, "RCB ABI");
"""


def _synthetic_ops(width, max_ctx, siblings):
    """Exercise bindings, panel reductions, counter arrivals and ring writes.

    The math is scalar per row. This fixture tests replay and scheduling and
    cannot estimate a trained model's GPU execution time.
    """
    ops = []
    visit = ""
    panels = {1: 1, 4: 1563, 8: 3126}[width]
    temps = dict(q=32, attn=32, up=32, partials=32*32, stats=panels*32)
    conv_index = "(rcb.conv_cursor & 3u) * 8u + m"
    kv_index = f"uint(rcb.pos % ulong(min(rcb.max_ctx, {max_ctx}u))) * 8u + m"

    def emit(name, inputs, outputs, *, groups=1, sibling="", direct=False, ltw=False,
             setup="", per_group=False, per_row=False):
        # Every group contributes to LTW before masking, including padded rows.
        args = [(slot, "const float") for slot in inputs]
        args += [(slot, "float") for slot in outputs]
        if ltw:
            args.append(("ltw_slab", "atomic_uint"))
        params = [f"device {dtype} *{slot} [[buffer({i})]]" for i, (slot, dtype) in enumerate(args)]
        params.extend(("constant RoundControlBlock &rcb [[buffer(30)]]",
                       "uint lane [[thread_index_in_threadgroup]]",
                       "uint g [[threadgroup_position_in_grid]]",
                       "uint groups [[threadgroups_per_grid]]"))
        body = ["uint m = lane;"]
        if per_row:
            body = ["if (lane != 0u) return;", "uint m = g;"]
        elif not (per_group or ltw):
            body.append("if (g != 0u) return;")
        body.append("if (m >= 8u) return;")
        if ltw:
            body.extend(("if (m >= rcb.bucket_M) return;",
                         "device atomic_uint *counter = ltw_slab + 32u*m;",
                         "if (atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed)"
                         " + 1u != groups) return;",
                         "atomic_store_explicit(counter, 0u, memory_order_relaxed);"))
        body.append("bool inactive = m >= rcb.active_M || m >= rcb.bucket_M || rcb.anc[m] == -2;")
        if setup:
            body.append(setup)
        for dst, (index, expr) in outputs.items():
            body.append(f"{dst}[{index}] = inactive ? 0.0f : ({expr});")
        source = (RCB_MSL + f"kernel void {name}(" + ",\n    ".join(params)
                  + ") {\n    " + "\n    ".join(body) + "\n}\n")
        bindings = tuple((slot, 0, i, width * 128) if slot == "ltw_slab" else (slot, 0, i)
                         for i, (slot, _) in enumerate(args))
        end = len(inputs) + len(outputs)
        ops.append(CapturedOp(visit + name, name, name, source, (groups, 1, 1), (32, 1, 1),
                              bindings[:len(inputs)], bindings[len(inputs):end],
                              support_icb=not direct, sibling_group=sibling,
                              atomic_slots=bindings[end:]))

    # Read back the clear at the same 128-byte stride as the atomic stores.
    emit("embed", ("weights", "ltw_slab"), {
        "output": ("m", "weights[m] + ltw_slab[32u*m] + float((uint(rcb.tokens[m]) & 65535u)"
                   " + (uint(rcb.pos) & 65535u) + (uint(rcb.seed) & 255u)"
                   " + (uint(rcb.ltw_epoch) & 255u) + rcb.bucket_M)")})
    for layer in range(48):
        visit = f"visit_{layer:02d}_"
        split = width > 1 and siblings.split_proj6_ogate_parallel_attn
        attention_group = "attention" if split else ""
        if split:
            emit("qkv", ("output",), {"q": ("m", "output[m] + 1.0f")}, groups=348, ltw=True)
            emit("o_gate", ("output",), {"gate": ("m", "output[m] + 2.0f")},
                 groups=192, sibling=attention_group)
        else:
            emit("proj6_gemv" if width == 1 else "proj6", ("output",),
                 {"q": ("m", "output[m] + 1.0f"), "gate": ("m", "output[m] + 2.0f")},
                 groups=1 if width == 1 else 540, ltw=True)
        if layer % 6 == 5:
            # Overrides select 20 or 32 groups. The default also works for
            # callers replaying the raw tape with no override.
            emit("global_attn_producer", ("q",), {"partials": ("g*8u + m", "q[m] + float(g)")},
                 groups=32, sibling=attention_group, direct=True, per_group=True,
                 setup="if (g >= min(rcb.flash_splits, 32u)) return;")
            emit("global_attn_merge", ("partials",), {"attn": ("m", "peak + 1.0f")}, direct=True,
                 setup="""float peak = partials[m];
    for (uint s = 1; s < min(rcb.flash_splits, 32u); ++s)
        peak = max(peak, partials[8u*s + m]);""")
        else:
            emit("sliding_attn", ("q",), {"attn": ("m", "q[m] + float(rcb.ring_cursor)")},
                 groups=16*width, sibling=attention_group)
        post_group = "post" if siblings.postconv_parallel_router else ""
        emit("postconv", ("attn", "gate"),
             {"conv": (conv_index, "max(attn[m], gate[m]) + 2.0f"),
              "kv": (kv_index, "attn[m]")}, groups=width, sibling=post_group, per_row=True)
        emit("router", ("attn",), {"route": ("m", "attn[m] + 1.0f")},
             groups=16*width, sibling=post_group)
        emit("moe_up", ("conv", "route"),
             {"up": ("m", f"max(conv[{conv_index}], route[m]) + 1.0f")})
        emit("moe_down", ("up",), {"output": ("m", "up[m] + 1.0f")})
        if width > 1 and layer % 12 == 11:
            tap = "tap" if siblings.tapmix_parallel_draft else ""
            scatter = "scatter" if siblings.kv_scatter_parallel_draft else ""
            emit("tapmix", ("output",), {"conv": (conv_index, "output[m] + 1.0f")},
                 groups=8, sibling=tap, per_row=True)
            emit("draft_tap", ("output",), {"draft": ("m", "output[m] + 2.0f")},
                 groups=32, sibling=tap)
            emit("kv_scatter", ("conv",), {"kv": (kv_index, f"conv[{conv_index}] + 1.0f")},
                 groups=8, sibling=scatter, per_row=True)
            emit("draft_kv", ("draft",), {"child_logits": ("m", "draft[m] + 1.0f")},
                 groups=32, sibling=scatter)
            emit("tap_join", ("kv", "child_logits"),
                 {"output": ("m", f"max(kv[{kv_index}], child_logits[m]) + 1.0f")})

    visit = ""
    if width == 1:
        emit("lm_head_gemv", ("output",), {"stats": ("m", "output[m] + 2.0f")})
        emit("finish_gemv", ("stats",), {"output": ("m", "stats[m] + 1.0f")})
    else:
        head = "head" if siblings.lm_head_parallel_child_logits else ""
        emit("child_logits", ("output",), {"child_logits": ("m", "output[m] + 1.0f")},
             groups=width, sibling=head, per_row=True)
        emit("lm_head", ("output",),
             {"stats": ("g*8u + m", "output[m] + (g + 1u == groups ? 2.0f : 0.0f)")},
             groups=panels, sibling=head, per_group=True)
        emit("finish", ("stats", "child_logits"), {"output": ("m", "peak + 1.0f")},
             setup="""float peak = inactive ? 0.0f : child_logits[m];
    uint count = rcb.bucket_M == 8u ? 3126u : 1563u;
    for (uint p = 0; p < count; ++p)
        peak = max(peak, stats[8u*p + m]);""")
    return ops, temps


def build_target_draft_synthetic_buckets(*, widths=(1, 4, 8), max_ctx=4096,
                                            siblings=SiblingConfig(), mode="hybrid_icb4"):
    """Build the same episode layout even if only a subset of buckets is requested."""
    widths = tuple(widths)
    require(widths and all(type(m) is int and m in (1, 4, 8) for m in widths)
            and len(set(widths)) == len(widths), "invalid synthetic bucket widths")
    require(type(max_ctx) is int and 1 <= max_ctx <= 2**29, "invalid synthetic context capacity")
    rw = StorageClass.EPISODE_RW
    slots = (
        BufferSlot(0, "rcb", StorageClass.CTRL_IO, 256),
        BufferSlot(1, "output", StorageClass.CTRL_IO, 32, dtype="float32", shape=(8,)),
        BufferSlot(2, "weights", StorageClass.WEIGHT_RO, 32, dtype="float32", shape=(8,),
                   wipe_on_exit=False),
        BufferSlot(3, "kv", rw, 32*max_ctx),
        BufferSlot(4, "conv", rw, 4*32),
        BufferSlot(5, "ltw_slab", StorageClass.LTW_SLAB, 8*128),
        BufferSlot(6, "child_logits", rw, 32),
        BufferSlot(7, "draft", rw, 32),
        BufferSlot(8, "gate", rw, 32),
        BufferSlot(9, "route", rw, 32),
    )
    captures = {m: _synthetic_ops(m, max_ctx, siblings) for m in dict.fromkeys((*widths, 8))}
    capacity = ScratchArenaPlanner.unified_nbytes(
        _plan_scratch(_group_ops(ops, slots, temps, 0), temps, ()) for ops, temps in captures.values())
    return tuple(capture_graph_to_execution_plan(
        m, captures[m][0], slots, captures[m][1], rcb_slot=0, out_slot=1, ltw_slab_slot=5,
        scratch_arena_nbytes=capacity, mode=mode) for m in widths)


def reference_synthetic_round(rcb, weights=None):
    """NumPy recurrence independent of tape order, arena placement and MSL generation.

    Pass eight float32 weights (or their bytes). Inactive weights may include
    NaN/Inf. Their values are never used and output always has eight rows.
    """
    if not isinstance(rcb, RoundControlBlock):
        rcb = RoundControlBlock.unpack(rcb)
    require(rcb.flash_splits in (20, 32), "invalid synthetic flash split count")
    if weights is None:
        weights = np.zeros(8, dtype=np.float32)
    elif isinstance(weights, (bytes, bytearray, memoryview)):
        weights = np.frombuffer(weights, dtype="<f4")
    weights = np.asarray(weights, dtype=np.float32)
    require(weights.shape == (8,), "expected eight synthetic weights")
    valid = (np.arange(8) < rcb.active_M) & (np.asarray(rcb.anc) != -2)
    base = (rcb.pos & 65535) + (rcb.seed & 255) + (rcb.ltw_epoch & 255) + rcb.bucket_M
    row = weights[valid] + ((np.asarray(rcb.tokens)[valid] & 65535) + base).astype(np.float32)
    for i in range(1, 49):
        q, gate = row + 1, row + 2
        attention = q + (rcb.flash_splits - 1) + 1 if i % 6 == 0 else q + rcb.ring_cursor
        conv = np.maximum(attention, gate) + 2
        row = np.maximum(conv, attention + 1) + 1 + 1
        if rcb.bucket_M > 1 and i % 12 == 0:
            row = np.maximum(row + 1 + 1, row + 2 + 1) + 1
    result = np.zeros(8, dtype=np.float32)
    result[valid] = row + 2 + 1
    return result
