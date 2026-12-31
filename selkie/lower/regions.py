"""Derive effects from checked launches and schedule race-free epochs."""
from collections import OrderedDict
from dataclasses import dataclass, replace
from math import inf

from ..contracts import require
from ..ir import SCALE_ONLY_DTYPES, AccessMode, BufferDecl, CheckedPlan, MemSpace, TypedKernel
from ..regions import Effect, RegionOpSpec, RegionSpec, View, verify_siblings
from .counters import BACKING_WORDS, CounterAllocator, CounterReservation, verify_reservations


@dataclass(frozen=True, slots=True)
class RegionEpochPlan:
    epochs: tuple[tuple[str, ...], ...]
    effects: tuple[tuple[Effect, ...], ...]  # indexed in original region order
    barriers: tuple[tuple[str, ...], ...]  # resources before each subsequent epoch
    reservations: tuple[CounterReservation, ...]


def _derive(op: RegionOpSpec, plan: CheckedPlan, reservation: CounterReservation | None):
    """Bindings relocate an entire checked buffer. They cannot narrow its accesses."""
    bindings = dict(op.bindings)
    require(plan.inputs == plan.kernel.spec.inputs, "checked region input signature mismatch")
    abi = {t.name: (t, AccessMode.READ) for t in plan.inputs}
    abi.update((t.name, (t, AccessMode.WRITE)) for t in plan.outputs)
    require(len(abi) == len(plan.inputs) + len(plan.outputs), "duplicate launch resource")
    require(len(abi) + plan.kernel.spec.injected_shape_stride_meta <= 30, "native region binding limit")
    effects = []
    for buf in plan.kernel.buffers:
        require(type(buf) is BufferDecl and type(buf.space) is MemSpace
                and type(buf.access) is AccessMode, "invalid checked buffer")
        require(buf.space is not MemSpace.TMEM, "TMEM cannot be a region buffer")
        require(buf.dtype not in SCALE_ONLY_DTYPES, "scale-only dtype in region buffer")
        if buf.space in (MemSpace.REGISTER, MemSpace.THREADGROUP):
            continue
        require(buf.name in abi, "undeclared or duplicate device buffer")
        tensor, mode = abi.pop(buf.name)
        require((tensor.shape, tensor.dtype) == (buf.shape, buf.dtype)
                and all(type(d) is int and d > 0 for d in buf.shape), "device buffer ABI mismatch")
        name = buf.name
        if name == "slab":
            mode = AccessMode.ATOMIC_ADD
            require(reservation is not None and buf.space is MemSpace.COHERENT_DEVICE
                    and buf.dtype == "uint32" and buf.count == BACKING_WORDS,
                    "invalid LTW counter backing")
            if reservation.slab_id:
                name = f"slab.{reservation.slab_id}"
        require(buf.access is mode, "noncanonical device buffer access")
        view = bindings.pop(buf.name, View(name, 0, buf.nbytes))
        # The checked ABI uses contiguous buffers. A pitched subview may not
        # invent holes inside a flat device access.
        require(view.end - view.offset == view.length * view.count == buf.nbytes
                and view.offset % (buf.nbytes // buf.count) == 0, "invalid bound buffer extent or alignment")
        if mode is AccessMode.ATOMIC_ADD:
            require(view.offset % 128 == 0 and not view.dynamic, "invalid counter slab alignment")
            view = replace(view, offset=view.offset + reservation.base_word * 4,
                           length=reservation.slots * reservation.stride * 4, count=1, pitch=0)
        effects.append(Effect(view, mode))
    require(not abi and not bindings and effects, "incomplete device ABI or unknown binding")
    require(any(e.access is AccessMode.ATOMIC_ADD for e in effects) == (reservation is not None),
            "missing LTW slab")
    verify_siblings(tuple((e,) for e in effects))
    return tuple(effects)


def _hazards(effects: tuple[tuple[Effect, ...], ...]):
    """Sweep contiguous checked bindings, including unresolved whole views.

    View.overlaps accepts either equal allocations or equal tensor names.
    Keep these namespaces separate and deduplicate pairs matching both.
    """
    events = []
    for i, row in enumerate(effects):
        for j, effect in enumerate(row):
            view = effect.view
            lo, hi = (0, inf) if view.dynamic else (view.offset, view.end)
            for key in ((0, view.allocation), (1, view.tensor)):
                events.append((key, lo, True, (i, j)))
                events.append((key, hi, False, (i, j)))
    readers = OrderedDict()
    writers = OrderedDict()
    pairs = set()
    for _, _, entering, index in sorted(events):
        i, j = index
        active = readers if effects[i][j].access is AccessMode.READ else writers
        if not entering:  # End events sort before starts at a touching boundary.
            del active[index]
            continue
        for other in writers:
            pairs.add((other, index) if other < index else (index, other))
        if active is writers:
            for other in readers:
                pairs.add((other, index) if other < index else (index, other))
        active[index] = None
    return pairs


def lower_region(region: RegionSpec, plans: tuple[CheckedPlan, ...], *,
                 reservations: tuple[CounterReservation, ...] | None = None) -> RegionEpochPlan:
    require(type(region) is RegionSpec and type(plans) is tuple and len(plans) == len(region.ops)
            and all(type(p) is CheckedPlan and type(p.kernel) is TypedKernel for p in plans),
            "expected one checked plan per region launch")
    joins = tuple(p.kernel.spec.ltw for p in plans if p.kernel.spec.ltw is not None)
    if reservations is None:
        reservations = CounterAllocator.allocate(j.counter_slots for j in joins)
    require(type(reservations) is tuple and len(reservations) == len(joins),
            "missing or extra counter reservations")
    verify_reservations(reservations)
    require(all((r.slots, r.stride) == (j.counter_slots, j.stride)
                for r, j in zip(reservations, joins)), "LTW reservation mismatch")
    # base_word is a read-only scalar. Ordinary effect checking permits two
    # readers to alias, but then they cannot select distinct counter offsets.
    bases = set()
    for op, plan in zip(region.ops, plans):
        if plan.kernel.spec.ltw is None:
            continue
        base = dict(op.bindings).get("base_word", View("base_word", 0, 4))
        require(any(t.name == "base_word" and t.dtype == "uint32" and t.shape == (1,)
                    for t in plan.inputs) and not base.dynamic
                and not any(base.overlaps(other) for other in bases),
                "LTW launches require distinct static base_word bindings")
        bases.add(base)
    spans = iter(reservations)
    by_name = {op.op_id: _derive(op, p, next(spans) if p.kernel.spec.ltw else None)
               for op, p in zip(region.ops, plans)}
    effects = tuple(by_name.values())
    # Counter pads must remain private for the whole round, even across barriers.
    hazards = _hazards(effects)
    require(all(effects[i][j].access is not AccessMode.ATOMIC_ADD
                for pair in hazards for i, j in pair), "region counter alias")
    require(all(effects[i][j].view not in bases for pair in hazards for i, j in pair),
            "LTW base_word must remain read-only throughout the region")

    ancestors = {}
    epochs = []
    while len(ancestors) < len(region.ops):
        ready = [op for op in region.ops if op.op_id not in ancestors
                 and all(dep in ancestors for dep in op.depends_on)]
        require(ready, "cyclic region dependencies")
        ready.sort(key=lambda op: (-op.lpt_cost_us, op.op_id))
        epochs.append(tuple(op.op_id for op in ready))
        for op in ready:
            ancestors[op.op_id] = set(op.depends_on).union(*(ancestors[k] for k in op.depends_on))

    # Independent operations at different levels are still unordered in the
    # source DAG. Do not rely on their incidental position in this schedule.
    resources = {name: set() for name in by_name}
    unordered = []
    for (i, a), (j, b) in hazards:
        left, right = region.ops[i].op_id, region.ops[j].op_id
        if left in ancestors[right]:
            resources[right].add(effects[i][a].view.allocation)
        elif right in ancestors[left]:
            resources[left].add(effects[j][b].view.allocation)
        else:
            unordered.append((i, j))
    if unordered:
        # Use the original launch and binding order for the first diagnostic.
        i, j = min(unordered)
        verify_siblings((effects[i], effects[j]))
    barriers = tuple(tuple(sorted(set().union(*(resources[name] for name in epoch))))
                     for epoch in epochs[1:])
    return RegionEpochPlan(tuple(epochs), effects, barriers, reservations)


def verify_region(region: RegionSpec, plans: tuple[CheckedPlan, ...]) -> None:
    lower_region(region, plans)
