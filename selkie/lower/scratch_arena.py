"""Final, whole-slot scratch coloring for an already scheduled portable tape."""
from dataclasses import dataclass, replace

from ..contracts import require
from ..ir import AccessMode
from .execution_ir import (
    BarrierKind, BufferSlot, CopyNode, FillNode, LaunchNode, StorageClass,
    expand_binding_effects,
)
from .execution_plan import ExecutionPlan, _plan_backing, build_execution_plan, verify_execution_plan


@dataclass(frozen=True, slots=True)
class ScratchLifetime:
    slot_id: int
    nbytes: int
    alignment: int
    first_epoch: int
    last_epoch: int
    arena_class: str


@dataclass(frozen=True, slots=True)
class ArenaBinding:
    original_slot: int
    physical_slot: int
    byte_offset: int
    nbytes: int


@dataclass(frozen=True, slots=True)
class ArenaResult:
    plan: ExecutionPlan
    bindings: tuple[ArenaBinding, ...]
    reserved_before: int
    reserved_after: int
    live_lower_bound: int
    applied: bool
    reason: str


def logical_storage_witness(result: ArenaResult):
    return tuple((b.original_slot, b.physical_slot, b.byte_offset, b.nbytes)
                 for b in result.bindings)


def _effects(plan, op):
    if isinstance(op, LaunchNode):
        for b in op.bindings:
            for lo, hi, access, _ in expand_binding_effects(plan.slots[b.slot_id], b):
                yield b.slot_id, lo, hi, access
    elif isinstance(op, CopyNode):
        yield op.src_slot, op.src_off, op.src_off + op.nbytes, AccessMode.READ
        yield op.dst_slot, op.dst_off, op.dst_off + op.nbytes, AccessMode.WRITE
    else:
        yield op.slot_id, op.offset, op.offset + op.nbytes, AccessMode.WRITE


def _lifetimes(plan, line):
    pinned = set(_plan_backing(plan))
    pinned.update((plan.rcb_slot, plan.out_slot, plan.ltw_slab_slot))
    if plan.physical is not None:
        # State layout and external certificate owners refer to allocations
        # by name, including round-local journals.
        states = {s.name for s in plan.physical.model.state_slots}
        pinned.update(s.slot_id for s in plan.slots if s.name in states)
    require(not any(s.name.startswith("ssa:") for s in plan.slots), "specialized SSA allocation")
    kernels = {k.kernel_id: k for k in plan.kernels}
    witnesses = {p.source_op_id for e in plan.epochs for p in e.partition_proofs}
    first, last, initialized = {}, {}, {}
    for i, epoch in enumerate(plan.epochs):
        pinned.update(p.slot_id for p in epoch.partition_proofs)
        writes = []
        for op in epoch.ops:
            require(op.work_window is None, "specialized tape")
            if isinstance(op, LaunchNode):
                kernel = kernels[op.kernel_id]
                if op.conditional:
                    pinned.add(op.conditional.counter_slot)
                if (op.op_id in witnesses or kernel.classify_cutoff is not None
                        or kernel.run_owner is not None or op.conditional or op.pdl_overlap):
                    pinned.update(b.slot_id for b in op.bindings)
            for sid, lo, hi, mode in _effects(plan, op):
                if plan.slots[sid].storage is not StorageClass.SCRATCH_TEMP:
                    continue
                first.setdefault(sid, i)
                last[sid] = i
                if mode is AccessMode.WRITE:
                    writes.append((sid, lo, hi))
                elif not any(a <= lo and hi <= b for a, b in initialized.get(sid, ())):
                    # A read or accumulation may depend on initial contents.
                    pinned.add(sid)
        for sid, lo, hi in writes:
            initialized.setdefault(sid, []).append((lo, hi))
    return tuple(ScratchLifetime(s.slot_id, s.nbytes, max(line, s.align),
                                 first[s.slot_id], last[s.slot_id], "scratch")
                 for s in plan.slots if s.slot_id in first and s.slot_id not in pinned)


def _pack(terms):
    live, offsets = [], {}
    peak = lower = 0
    for t in sorted(terms, key=lambda t: t.first_epoch):
        live = sorted(block for block in live if block[2] >= t.first_epoch)
        pos = 0
        for lo, hi, _ in live:
            if pos + t.nbytes <= lo:
                break
            pos = (hi + t.alignment - 1) & -t.alignment
        offsets[t.slot_id] = pos
        live.append((pos, pos + t.nbytes, t.last_epoch))
        peak = max(peak, pos + t.nbytes)
        lower = max(lower, sum(b - a for a, b, _ in live))
    return offsets, peak, lower


def _translate(op, slots, ids, offsets):
    def bind(b):
        sid = b.slot_id
        size = b.nbytes
        if sid in offsets and not size:
            size = slots[sid].nbytes - b.byte_offset
        return replace(b, slot_id=ids[sid], byte_offset=b.byte_offset + offsets.get(sid, 0),
                       nbytes=size)

    if isinstance(op, LaunchNode):
        c = op.conditional
        return replace(op, bindings=tuple(map(bind, op.bindings)),
                       conditional=replace(c, counter_slot=ids[c.counter_slot]) if c else None)
    if isinstance(op, FillNode):
        return replace(op, slot_id=ids[op.slot_id], offset=op.offset + offsets.get(op.slot_id, 0))
    return replace(op, src_slot=ids[op.src_slot], dst_slot=ids[op.dst_slot],
                   src_off=op.src_off + offsets.get(op.src_slot, 0),
                   dst_off=op.dst_off + offsets.get(op.dst_slot, 0))


def _check_relocation(old, new, terms, bindings):
    """Check the witness against actual argument ranges independently of the rewriter."""
    by_id = {b.original_slot: b for b in bindings}
    require(len(by_id) == len(bindings) == len(terms) and len({b.physical_slot for b in bindings}) == 1,
            "incomplete relocation witness")
    retained = {s.name: s.slot_id for s in new.slots}
    live = []
    for t in sorted(terms, key=lambda t: t.first_epoch):
        b = by_id[t.slot_id]
        arena = new.slots[b.physical_slot]
        lo, hi = b.byte_offset, b.byte_offset + b.nbytes
        require(arena.wipe_on_exit and arena.slot_id in new.wipe_slots
                and arena.storage is StorageClass.SCRATCH_TEMP and b.nbytes == t.nbytes
                and 0 <= lo < hi <= arena.nbytes and lo % t.alignment == 0
                and arena.align >= t.alignment, "invalid arena allocation")
        live = [(a, z, e) for a, z, e in live if e >= t.first_epoch]
        require(all(hi <= a or lo >= z for a, z, _ in live), "overlapping live allocations")
        live.append((lo, hi, t.last_epoch))

    def address(sid, offset):
        if sid in by_id:
            b = by_id[sid]
            return b.physical_slot, b.byte_offset + offset
        return retained[old.slots[sid].name], offset

    require({address(i, 0)[0]: address(root, 0)[0] for i, root in _plan_backing(old).items()}
            == _plan_backing(new), "changed physical alias groups")
    for prev, curr in zip(old.epochs, new.epochs, strict=True):
        for src, dst in zip(prev.ops, curr.ops, strict=True):
            require(type(src) is type(dst) and src.op_id == dst.op_id, "changed operation")
            if isinstance(src, LaunchNode):
                for a, b in zip(src.bindings, dst.bindings, strict=True):
                    size = a.nbytes or old.slots[a.slot_id].nbytes - a.byte_offset
                    require(address(a.slot_id, a.byte_offset) == (b.slot_id, b.byte_offset)
                            and (a.arg_index, a.access, a.spans) == (b.arg_index, b.access, b.spans)
                            and b.nbytes == (size if a.slot_id in by_id else a.nbytes),
                            "changed argument range")
            for (sid, lo, hi, access), effect in zip(_effects(old, src), _effects(new, dst), strict=True):
                target, start = address(sid, lo)
                require(effect == (target, start, start + hi - lo, access), "changed byte effect")


def _barriers(plan):
    return sum(e.pre_barrier is not BarrierKind.NONE for e in plan.epochs)


class ScratchArenaPlanner:
    @staticmethod
    def plan(plan, *, cache_line_bytes=128, allow_donation=False, max_extra_barriers=0,
             verification=None) -> ArenaResult:
        """Fail closed. Donation requires an explicit kernel alias contract, absent in this ABI."""
        before = lower = 0
        try:
            opts = dict(verification or {})
            opts["cache_line_bytes"] = cache_line_bytes
            verify_execution_plan(plan, **opts)
            before = sum(s.nbytes for s in plan.slots if s.storage is StorageClass.SCRATCH_TEMP)
            require(type(allow_donation) is bool and type(max_extra_barriers) is int and max_extra_barriers >= 0
                    and not cache_line_bytes & (cache_line_bytes - 1), "invalid arena options")
            require(not opts.get("wipe_contract") and not opts.get("codec_receipts")
                    and not opts.get("strict_wipes"), "external slot evidence")
            terms = _lifetimes(plan, cache_line_bytes)
            offsets, peak, lower = _pack(terms)
            peak = (peak + cache_line_bytes - 1) & -cache_line_bytes
            after = before - sum(t.nbytes for t in terms) + peak
            require(after < before, "no scratch reduction")
            slots, ids = [], {-1: -1}
            arena = len(plan.slots) - len(terms)
            for s in plan.slots:
                if s.slot_id in offsets:
                    ids[s.slot_id] = arena
                else:
                    ids[s.slot_id] = len(slots)
                    slots.append(replace(s, slot_id=len(slots)))
            slots.append(BufferSlot(arena, "$scratch_arena", StorageClass.SCRATCH_TEMP, peak,
                                    align=max(t.alignment for t in terms), wipe_on_exit=True))
            bindings = tuple(ArenaBinding(t.slot_id, arena, offsets[t.slot_id], t.nbytes) for t in terms)
            epochs = tuple(replace(
                e, ops=tuple(_translate(op, plan.slots, ids, offsets) for op in e.ops),
                barrier_slots=tuple(sorted({ids[s] for s in e.barrier_slots})),
                partition_proofs=tuple(replace(p, slot_id=ids[p.slot_id]) for p in e.partition_proofs))
                for e in plan.epochs)
            require(all(ids[i] == i for i in opts.get("shared_prefix_slots", ())),
                    "external prefix slot would move")
            result = build_execution_plan(
                plan.bucket_m, slots, epochs, plan.kernels, rcb_slot=ids[plan.rcb_slot],
                out_slot=ids[plan.out_slot], ltw_slab_slot=ids[plan.ltw_slab_slot],
                physical=plan.physical, force_direct=all(s.kind != "icb" for s in plan.segments),
                cache_policy=plan.cache_policy, **opts)
            require(_barriers(result) <= _barriers(plan) + max_extra_barriers, "barrier budget exceeded")
            _check_relocation(plan, result, terms, bindings)
            return ArenaResult(result, bindings, before, after, lower, True, "compacted")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
            return ArenaResult(plan, (), before, before, lower, False, str(exc))
