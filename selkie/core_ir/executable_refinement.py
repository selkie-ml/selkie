"""Ordered Core IR execution stages and a byte-addressed tensor arena.

A stage is a scheduling unit. Every SSA definition, including an intermediate
inside a fused group, has storage and stays live through its last use stage.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum
from hashlib import sha256
import json
from math import prod
import struct
import sys
from typing import Literal

from selkie.contracts import OrderPolicy, require
from .ir import (
    BoundaryABI, CoreGraph, CoreOp, EffectToken, Guard, StateSlotDesc, can_reassociate,
    can_reorder_across, graph_digest, is_rounding_fence, param_dict,
)
from .sym import SymExpr, canonical_key, resolve_shape
from .verify import _boundary_name, verify_graph


class ExecutionPolicy(Enum):
    EXACT = "exact"
    BOUNDED = "bounded"
    FAST = "fast"


@dataclass(frozen=True, slots=True)
class BoundaryContract:
    boundary_abis: tuple[BoundaryABI, ...]
    rounding_fences: tuple[int, ...]
    sync_fences: tuple[int, ...]
    has_effects: bool
    has_state_io: bool
    token_aliases_in: tuple[str, ...]
    token_aliases_out: tuple[str, ...]
    guard_kinds: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FusionGroup:
    group_id: int
    kind: str
    node_ids: tuple[int, ...]
    source_op_ids: tuple[str, ...]
    ops: tuple[CoreOp, ...]
    order_policy: OrderPolicy
    allows_reassociation: bool
    rounding_fence_preserved: bool
    boundary_contract: BoundaryContract


@dataclass(frozen=True, slots=True)
class ArenaBuffer:
    buffer_id: int
    value_id: int
    name: str
    dtype: str
    shape: tuple[int, ...]
    nbytes: int
    offset: int
    aligned_nbytes: int
    birth_stage: int
    death_stage: int
    role: Literal["input", "output", "state", "scratch", "constant", "detached"]
    arena_slot: int


@dataclass(frozen=True, slots=True)
class RefinedStage:
    stage_id: int
    node_ids: tuple[int, ...]
    source_op_ids: tuple[str, ...]
    input_value_ids: tuple[int, ...]
    output_value_ids: tuple[int, ...]
    input_buffer_ids: tuple[int, ...]
    output_buffer_ids: tuple[int, ...]
    order_policy: OrderPolicy
    reassociated: bool
    fusion_group_id: int
    boundary_contract: BoundaryContract
    effects_count: int
    has_regions: bool


@dataclass(frozen=True, slots=True)
class RefinedExecPlan:
    schema_version: int
    graph_digest: str
    policy: ExecutionPolicy
    allow_fast_opt_in: bool
    alignment_bytes: int
    stages: tuple[RefinedStage, ...]
    fusion_groups: tuple[FusionGroup, ...]
    buffers: tuple[ArenaBuffer, ...]
    arena_bytes_raw: int
    arena_bytes_reused: int
    input_value_ids: tuple[int, ...]
    output_value_ids: tuple[int, ...]
    boundary_abis: tuple[BoundaryABI, ...]
    state_slots: tuple[StateSlotDesc, ...]
    tokens_in: tuple[EffectToken, ...]
    tokens_out: tuple[EffectToken, ...]
    guards: tuple[Guard, ...]
    source_node_count: int
    plan_digest: str
    enable_fusion: bool = True
    enable_arena_reuse: bool = True


@dataclass(frozen=True, slots=True)
class RefinementVerificationReport:
    ok: bool
    plan_digest: str
    graph_digest: str
    policy: ExecutionPolicy
    stage_count: int
    source_node_count: int
    fusion_group_count: int
    buffer_count: int
    arena_bytes_raw: int
    arena_bytes_reused: int
    aliasing_violations: int
    order_violations: int
    boundary_violations: int
    provenance_verified: bool = True


def _canonical(value):
    if isinstance(value, SymExpr):
        return {"symbol": canonical_key(value)}
    if isinstance(value, Enum):
        return {type(value).__name__: value.value}
    if is_dataclass(value):
        return {f.name: _canonical(getattr(value, f.name)) for f in fields(value)
                if f.name != "plan_digest"}
    if isinstance(value, tuple):
        return tuple(map(_canonical, value))
    if isinstance(value, float):
        return {"float_bits": struct.pack(">d", value).hex()}
    require(type(value) in (str, int, bool, type(None)), "invalid mutable or unsupported plan field")
    return value


def compute_refined_plan_digest(plan: RefinedExecPlan) -> str:
    payload = json.dumps(_canonical(plan), separators=(",", ":"), sort_keys=True)
    return sha256(payload.encode()).hexdigest()


_ELEMENTWISE = {CoreOp.SemiringMap, CoreOp.View, CoreOp.Broadcast, CoreOp.Cast}
_FAST = _ELEMENTWISE | {CoreOp.IndexedContraction, CoreOp.Reduce, CoreOp.Pad, CoreOp.Concat,
                        CoreOp.Split, CoreOp.Const, CoreOp.Iota}
_STATE = {CoreOp.StateRead, CoreOp.StateWrite}
_ORDER = (OrderPolicy.EXACT, OrderPolicy.ORDERED, OrderPolicy.BOUNDED)


def _options(policy, opt_in, alignment, fusion, reuse):
    require(isinstance(policy, ExecutionPolicy), "policy must be an ExecutionPolicy")
    require(policy is not ExecutionPolicy.FAST or opt_in is True,
            "FAST execution policy requires explicit allow_fast_opt_in=True")
    require(all(type(x) is bool for x in (opt_in, fusion, reuse)), "expected boolean plan options")
    require(type(alignment) is int and 0 < alignment <= sys.maxsize and not alignment & (alignment - 1),
            "alignment_bytes must be a positive power of two")


def _instantiated(graph):
    require(graph.visit_templates is None or graph.visit_templates.visit_count == 0,
            "cannot refine an uninstantiated VisitTemplateTable")
    for node in graph.nodes:
        for region in node.regions:
            _instantiated(region)


def _fenced(sync):
    return sync is not None and (sync.fence_before or sync.fence_after)


class _Schedule:
    """Facts derived solely from the verified graph, independent of arena placement."""

    def __init__(self, graph, policy):
        self.graph = graph
        self.policy = policy
        self.abis = {a.name: a for a in graph.boundary_abis}
        self.guards = {}
        for guard in graph.guards:
            self.guards.setdefault(guard.before_node, []).append(guard.kind)
        fenced = {v.id for v in graph.values if _fenced(v.sync_mem)}
        self.sync = {i for i, n in enumerate(graph.nodes)
                     if _fenced(n.meta.sync_mem) or not fenced.isdisjoint(n.inputs + n.outputs)}

    def pure(self, i):
        n = self.graph.nodes[i]
        return (n.op in _FAST and not n.effects and not n.regions and i not in self.sync
                and not is_rounding_fence(n) and n.meta.order_policy is not OrderPolicy.EXACT
                and param_dict(n).get("op") not in ("argmax_pair", "max_abs_bits"))

    def _connected(self, start, i):
        # Only skip an independent branch if the IR permits that interchange.
        node = self.graph.nodes[i]
        for j in range(i - 1, start - 1, -1):
            prev = self.graph.nodes[j]
            if not set(prev.outputs).isdisjoint(node.inputs):
                return True
            if self.policy is not ExecutionPolicy.FAST or not can_reorder_across(prev, node):
                break
        return False

    def _chain(self, start, stop):
        """Find the longest legal prefix without rescanning a growing chain."""
        end, kind = start + 1, "singleton"
        view = True
        elementwise = self.policy is not ExecutionPolicy.EXACT
        epilogue = algebraic = self.policy is ExecutionPolicy.FAST
        for i in range(start, stop):
            if not self.pure(i) or i > start and (i in self.guards or not self._connected(start, i)):
                break
            n = self.graph.nodes[i]
            view &= (n.op in (CoreOp.View, CoreOp.Broadcast) or
                     n.op is CoreOp.SemiringMap and param_dict(n).get("op", "identity") == "identity")
            elementwise &= n.op in _ELEMENTWISE
            epilogue &= (n.op is CoreOp.IndexedContraction if i == start
                         else n.op in _ELEMENTWISE and n.op is not CoreOp.View)
            algebraic &= can_reassociate(n)
            if not (view or elementwise or epilogue or algebraic):
                break
            if i > start:
                end = i + 1
                kind = ("view_fold" if view else "elementwise_chain" if elementwise else
                        "epilogue_chain" if epilogue else "fast_pure_chain")
        return end, kind

    def partition(self, fusion):
        start, stop = 0, len(self.graph.nodes)
        while start < stop:
            end = self._chain(start, stop)[0] if fusion else start + 1
            yield tuple(range(start, end))
            start = end

    def describe(self, sid, ids, buffer_ids):
        end, kind = self._chain(ids[0], ids[-1] + 1)
        require(end == ids[-1] + 1, f"stage {sid} illegal fusion across dependency, guard, order or fence")
        nodes = tuple(self.graph.nodes[i] for i in ids)
        sources = tuple(n.meta.source_op_id for n in nodes)
        ops = tuple(n.op for n in nodes)
        effects = tuple(e for n in nodes for e in n.effects)
        regions = tuple(r for n in nodes for r in n.regions)
        abis = tuple(self.abis[_boundary_name(param_dict(n))] for n in nodes
                     if n.op is CoreOp.BoundaryContractOp)
        guards = tuple(self.guards.get(ids[0], ()))
        if ids[-1] + 1 == len(self.graph.nodes):
            guards += tuple(self.guards.get(len(self.graph.nodes), ()))
        contract = BoundaryContract(
            abis, tuple(i for i in ids if is_rounding_fence(self.graph.nodes[i])),
            tuple(i for i in ids if i in self.sync), bool(effects),
            bool(effects) or any(op in _STATE for op in ops),
            tuple(e.alias_key for e in effects if e.token_in is not None),
            tuple(e.alias_key for e in effects if e.token_out is not None), guards)
        order = min((n.meta.order_policy for n in nodes), key=_ORDER.index)
        if self.policy is ExecutionPolicy.EXACT:
            order = OrderPolicy.EXACT
        allowed = (order is OrderPolicy.BOUNDED and all(map(self.pure, ids))
                   and all(map(can_reassociate, nodes)))
        group = FusionGroup(sid, kind, ids, sources, ops, order, allowed, True, contract)
        outputs = tuple(v for n in nodes for v in n.outputs)
        internal = set(outputs)
        inputs = tuple(dict.fromkeys(v for n in nodes for v in n.inputs if v not in internal))
        # Fusion retains source arithmetic. Permission to reassociate does not
        # imply a rewrite has actually taken place.
        stage = RefinedStage(sid, ids, sources, inputs, outputs,
                             tuple(buffer_ids[v] for v in inputs), tuple(buffer_ids[v] for v in outputs),
                             order, False, sid, contract, len(effects), bool(regions))
        return stage, group


_WIDTHS = {
    **dict.fromkeys("bool fp8_e4m3fn e4m3fn i8 int8 u8 uint8".split(), 1),
    **dict.fromkeys("bf16 bfloat16 fp16 f16 float16 i16 int16 u16 uint16".split(), 2),
    **dict.fromkeys("fp32 f32 float32 i32 int32 u32 uint32".split(), 4),
    **dict.fromkeys("fp64 f64 float64 i64 int64 u64 uint64".split(), 8),
}


def _size(shape, dtype, alignment):
    require(dtype in _WIDTHS, f"unsupported arena dtype {dtype!r}")
    width = _WIDTHS[dtype]
    require(all(type(x) is int and 0 <= x <= sys.maxsize for x in shape), "invalid or overflowing extent")
    # Ensure every NumPy byte stride is representable even for zero-volume shapes.
    stride = width
    for dim in reversed(shape):
        require(stride <= sys.maxsize, "arena buffer stride overflow")
        if dim > 0:
            require(dim <= sys.maxsize // stride, "arena buffer size overflow")
        stride *= dim
    size = prod(shape) * width
    require(size <= sys.maxsize, "arena buffer size overflow")
    eff_align = max(alignment, width)
    aligned = (size + eff_align - 1) & -eff_align
    require(aligned <= sys.maxsize, "arena buffer size overflow")
    return size, aligned


def _align_up(offset, align):
    aligned = (offset + align - 1) & -align
    require(aligned <= sys.maxsize, "arena offset overflow")
    return aligned


def _lifetimes(inputs, outputs, stages):
    birth = dict.fromkeys(inputs, 0)
    death = birth.copy()
    for s in stages:
        for v in s.input_value_ids:
            require(v in birth, f"stage {s.stage_id} uses value {v} before its producer")
            death[v] = s.stage_id
        for v in s.output_value_ids:
            require(v not in birth, f"duplicate producer for value {v}")
            birth[v] = death[v] = s.stage_id
    for v in outputs:
        require(v in birth, f"undefined graph output {v}")
        death[v] = max(0, len(stages) - 1)
    return birth, death


def _roles(graph):
    roles = {v.id: "detached" if v.detached != "none" else "scratch" for v in graph.values}
    for node in graph.nodes:
        if node.op in _STATE or node.op is CoreOp.Const:
            roles.update(dict.fromkeys(node.outputs, "constant" if node.op is CoreOp.Const else "state"))
    roles.update(dict.fromkeys(graph.outputs, "output"))
    roles.update(dict.fromkeys(graph.inputs, "input"))
    return roles


def _allocate(graph, stages, buffer_ids, alignment, reuse, env, counts):
    birth, death = _lifetimes(graph.inputs, graph.outputs, stages)
    roles = _roles(graph)
    buffers = []
    scratch = []
    end = slot_count = 0
    for t in sorted((t for t in graph.values if t.id in birth), key=lambda t: birth[t.id]):
        v = t.id
        shape = resolve_shape(t.shape, env or {}, counts)
        size, aligned = _size(shape, t.dtype, alignment)
        eff_align = max(alignment, _WIDTHS[t.dtype])
        reusable = reuse and roles[v] == "scratch"
        for index, (slot, offset, capacity, last) in enumerate(scratch if reusable else ()):
            if last < birth[v] and capacity >= aligned and offset % eff_align == 0:
                scratch[index] = slot, offset, capacity, death[v]
                break
        else:
            offset = _align_up(end, eff_align)
            slot = slot_count
            slot_count += 1
            end = offset + aligned
            require(end <= sys.maxsize, "arena offset overflow")
            if reusable:
                scratch.append((slot, offset, aligned, death[v]))
        buffers.append(ArenaBuffer(buffer_ids[v], v, t.name, t.dtype, shape, size, offset,
                                   aligned, birth[v], death[v], roles[v], slot))
    return tuple(sorted(buffers, key=lambda b: b.buffer_id)), end


def refine_core_graph(graph: CoreGraph, *, policy=ExecutionPolicy.BOUNDED, allow_fast_opt_in=False,
                      enable_fusion=True, enable_arena_reuse=True, env=None, counts=None,
                      alignment_bytes=64, allow_boundary=False, verify_result=True) -> RefinedExecPlan:
    _options(policy, allow_fast_opt_in, alignment_bytes, enable_fusion, enable_arena_reuse)
    verified = verify_graph(graph, allow_boundary=allow_boundary)
    _instantiated(graph)
    schedule = _Schedule(graph, policy)
    values = (*graph.inputs, *(v for n in graph.nodes for v in n.outputs))
    buffer_ids = {v: i for i, v in enumerate(values)}
    stages, groups = [], []
    for sid, ids in enumerate(schedule.partition(enable_fusion)):
        stage, group = schedule.describe(sid, ids, buffer_ids)
        stages.append(stage)
        groups.append(group)
    buffers, end = _allocate(graph, stages, buffer_ids, alignment_bytes, enable_arena_reuse, env, counts)
    plan = RefinedExecPlan(
        1, verified.digest, policy, allow_fast_opt_in, alignment_bytes, tuple(stages), tuple(groups),
        buffers, sum(b.aligned_nbytes for b in buffers), end, graph.inputs, graph.outputs,
        graph.boundary_abis, graph.state_slots, graph.tokens_in, graph.tokens_out, graph.guards,
        len(graph.nodes), "", enable_fusion, enable_arena_reuse)
    plan = replace(plan, plan_digest=compute_refined_plan_digest(plan))
    if verify_result:
        verify_refined_plan(plan, graph, env=env, counts=counts,
                            allow_fast_opt_in=allow_fast_opt_in, allow_boundary=allow_boundary)
    return plan


def _verify_stages(plan, graph, buffer_ids, allow_boundary):
    require(len(plan.fusion_groups) == len(plan.stages), "fusion group partition mismatch")
    schedule = _Schedule(graph, plan.policy) if graph is not None else None
    guards = {}
    for h in plan.guards:
        require(type(h.before_node) is int and 0 <= h.before_node <= plan.source_node_count,
                "invalid guard position")
        guards.setdefault(h.before_node, []).append(h.kind)
    cursor = 0
    for sid, (s, group) in enumerate(zip(plan.stages, plan.fusion_groups)):
        require(all(type(i) is int and i == sid for i in (s.stage_id, s.fusion_group_id, group.group_id)),
                "non-contiguous stage/group IDs")
        ids = s.node_ids
        # This schema preserves source order even for independent nodes. Together
        # with verified SSA this proves both inter- and intra-stage topology.
        require(ids and all(type(i) is int for i in ids) and ids == tuple(range(cursor, cursor + len(ids)))
                and ids[-1] < plan.source_node_count, f"stage {sid} node provenance or topological order")
        cursor += len(ids)
        contract = s.boundary_contract
        require(group.node_ids == ids and group.source_op_ids == s.source_op_ids
                and len(ids) == len(s.source_op_ids) == len(group.ops)
                and all(isinstance(op, CoreOp) for op in group.ops)
                and type(group.allows_reassociation) is bool
                and group.order_policy is s.order_policy and isinstance(s.order_policy, OrderPolicy),
                f"stage {sid} inconsistent fusion group or order policy")
        require(group.boundary_contract == contract and group.rounding_fence_preserved is True,
                f"stage {sid} boundary contract or rounding fence mismatch")
        require(allow_boundary or CoreOp.BoundaryContractOp not in group.ops, "boundary disabled")
        expected_guards = tuple(guards.get(ids[0], ()))
        if cursor == plan.source_node_count:
            expected_guards += tuple(guards.get(cursor, ()))
        require(contract.guard_kinds == expected_guards, f"stage {sid} guard mismatch")
        require(type(s.effects_count) is int and s.effects_count >= 0
                and contract.has_effects is bool(s.effects_count), f"stage {sid} stale effects")
        require(set(contract.rounding_fences + contract.sync_fences).issubset(ids)
                and all(i in contract.rounding_fences for i, op in zip(ids, group.ops)
                        if op is CoreOp.QuantDequant), f"stage {sid} incorrect boundary contract fences")
        require(all(abi in plan.boundary_abis for abi in contract.boundary_abis)
                and bool(contract.boundary_abis) == (CoreOp.BoundaryContractOp in group.ops),
                f"stage {sid} boundary ABI mismatch")
        barrier = (contract.rounding_fences or contract.sync_fences or s.effects_count or s.has_regions
                   or contract.has_state_io or contract.boundary_abis or not _FAST.issuperset(group.ops))
        if len(ids) > 1:
            require(plan.enable_fusion and not barrier and guards.keys().isdisjoint(ids[1:]),
                    f"stage {sid} illegal fusion across guard or fence")
            require(group.kind in ("view_fold", "elementwise_chain", "epilogue_chain", "fast_pure_chain")
                    and (plan.policy is ExecutionPolicy.FAST or _ELEMENTWISE.issuperset(group.ops))
                    and (plan.policy is not ExecutionPolicy.EXACT or group.kind == "view_fold"),
                    f"stage {sid} invalid fusion kind or policy")
        else:
            require(group.kind == "singleton", f"stage {sid} incorrect singleton fusion kind")
        if plan.policy is ExecutionPolicy.EXACT:
            require(s.order_policy is OrderPolicy.EXACT, f"stage {sid} weakened EXACT order policy")
        require(not group.allows_reassociation or
                (s.order_policy is OrderPolicy.BOUNDED and not barrier),
                f"stage {sid} forbidden reassociation")
        require(s.reassociated is False, f"stage {sid} unexpected reassociation")
        for values, buffers in ((s.input_value_ids, s.input_buffer_ids),
                                (s.output_value_ids, s.output_buffer_ids)):
            require(len(values) == len(buffers) and
                    all(type(v) is int and type(b) is int and buffer_ids.get(v) == b
                        for v, b in zip(values, buffers)),
                    f"stage {sid} missing or incorrect value/buffer binding")
        if schedule is not None:
            require(all(v in buffer_ids for i in ids for v in graph.nodes[i].inputs + graph.nodes[i].outputs),
                    f"stage {sid} missing source tensor buffer")
            expected, expected_group = schedule.describe(sid, ids, buffer_ids)
            require(s.source_op_ids == expected.source_op_ids, f"stage {sid} source provenance mismatch")
            require(contract == expected.boundary_contract, f"stage {sid} boundary contract mismatch")
            require(s.order_policy is expected.order_policy, f"stage {sid} incorrect order policy")
            require(group == expected_group, f"stage {sid} fusion group or reassociation mismatch")
            require(s == expected, f"stage {sid} source inputs, outputs or effects mismatch")
    require(cursor == plan.source_node_count, "incomplete node provenance partition")


def _verify_buffers(plan, graph, env, counts):
    birth, death = _lifetimes(plan.input_value_ids, plan.output_value_ids, plan.stages)
    require(birth.keys() == {b.value_id for b in plan.buffers}, "arena value coverage mismatch")
    roles = _roles(graph) if graph is not None else {}
    tensors = {v.id: v for v in graph.values} if graph is not None else {}
    inputs, outputs = set(plan.input_value_ids), set(plan.output_value_ids)
    require(len(inputs) == len(plan.input_value_ids), "duplicate graph inputs")
    high = raw = 0
    slots = {}
    # Sweep byte ranges. Only pairs whose ends extend past the next start
    # can overlap, including dedicated tensors with disjoint stage lifetimes.
    active = []
    for b in sorted(plan.buffers, key=lambda b: b.offset):
        v = b.value_id
        require(all(type(x) is int and x >= 0 for x in
                    (b.buffer_id, v, b.arena_slot, b.offset, b.nbytes, b.aligned_nbytes,
                     b.birth_stage, b.death_stage)), f"invalid arena fields for value {v}")
        require(b.offset % max(plan.alignment_bytes, _WIDTHS.get(b.dtype, 1)) == 0,
                f"unaligned offset for value {v}")
        require((b.nbytes, b.aligned_nbytes) == _size(b.shape, b.dtype, plan.alignment_bytes),
                f"incorrect buffer size for value {v}")
        require((b.birth_stage, b.death_stage) == (birth[v], death[v]),
                f"invalid buffer lifetime for value {v}")
        require(b.role in ("input", "output", "state", "scratch", "constant", "detached"),
                f"invalid buffer role for value {v}")
        if v in inputs or v in outputs:
            require(b.role == ("input" if v in inputs else "output"),
                    f"missing dedicated I/O buffer for value {v}")
        if graph is not None:
            require(v in tensors and b.role == roles[v], f"incorrect role for value {v}")
            t = tensors[v]
            require((b.name, b.dtype, b.shape) == (t.name, t.dtype, resolve_shape(t.shape, env or {}, counts)),
                    f"incorrect tensor layout for value {v}")
        active = [a for a in active if a.offset + a.aligned_nbytes > b.offset]
        for a in active:
            if a.offset < b.offset + b.aligned_nbytes:
                require(plan.enable_arena_reuse and a.role == b.role == "scratch"
                        and (a.death_stage < b.birth_stage or b.death_stage < a.birth_stage),
                        f"illegal arena overlap between buffers {a.buffer_id} and {b.buffer_id}")
        active.append(b)
        require(slots.setdefault(b.arena_slot, b.offset) == b.offset, "inconsistent arena slot")
        high = max(high, b.offset + b.aligned_nbytes)
        raw += b.aligned_nbytes
    require(type(plan.arena_bytes_raw) is int and type(plan.arena_bytes_reused) is int
            and plan.arena_bytes_raw == raw and high == plan.arena_bytes_reused <= sys.maxsize,
            "arena byte totals mismatch")


def _strict_equal(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, tuple):
        return len(a) == len(b) and all(_strict_equal(x, y) for x, y in zip(a, b))
    if is_dataclass(a):
        return all(_strict_equal(getattr(a, f.name), getattr(b, f.name)) for f in fields(a))
    if isinstance(a, float):
        return struct.pack(">d", a) == struct.pack(">d", b)
    return a == b


def verify_refined_plan(plan: RefinedExecPlan, graph: CoreGraph | None = None, *, env=None,
                        counts=None, allow_fast_opt_in: bool = False, allow_boundary=False
                        ) -> RefinementVerificationReport:
    """Check the sealed layout. Supply the graph to prove source-level contracts."""
    require(compute_refined_plan_digest(plan) == plan.plan_digest, "refined plan digest mismatch")
    require(type(plan.schema_version) is int and plan.schema_version == 1, "unsupported refined plan schema")
    require(type(plan.source_node_count) is int and plan.source_node_count >= 0, "invalid source node count")
    require(type(allow_fast_opt_in) is bool, "invalid fast opt-in flag")
    _options(plan.policy, plan.allow_fast_opt_in, plan.alignment_bytes,
             plan.enable_fusion, plan.enable_arena_reuse)
    require(plan.policy is not ExecutionPolicy.FAST or allow_fast_opt_in is True,
            "FAST execution policy requires explicit caller allow_fast_opt_in=True")
    provenance_verified = graph is not None
    if graph is not None:
        require(plan.graph_digest == graph_digest(graph), "graph digest mismatch")
        verify_graph(graph, allow_boundary=allow_boundary)
        _instantiated(graph)
        require(plan.source_node_count == len(graph.nodes), "source node count mismatch")
        require(_strict_equal(plan.input_value_ids, graph.inputs)
                and _strict_equal(plan.output_value_ids, graph.outputs),
                "graph I/O mismatch")
        for field in ("boundary_abis", "state_slots", "tokens_in", "tokens_out", "guards"):
            require(_strict_equal(getattr(plan, field), getattr(graph, field)), f"graph {field} mismatch")
    ids = {b.value_id: b.buffer_id for b in plan.buffers}
    require(len(ids) == len(set(ids.values())) == len(plan.buffers), "duplicate buffer or value ID")
    _verify_stages(plan, graph, ids, allow_boundary)
    _verify_buffers(plan, graph, env, counts)
    return RefinementVerificationReport(
        True, plan.plan_digest, plan.graph_digest, plan.policy, len(plan.stages),
        plan.source_node_count, len(plan.fusion_groups), len(plan.buffers),
        plan.arena_bytes_raw, plan.arena_bytes_reused, 0, 0, 0, provenance_verified)
