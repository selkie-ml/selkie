"""Closed, immutable tensor IR. Value and token identifiers are local to a graph."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import Enum, IntEnum
from functools import cache
from hashlib import sha256
from json import dumps
from typing import Any, Literal

import numpy as np

from selkie.contracts import OrderPolicy, require
from .sym import D, SymExpr, canonical_key


FAULT_EMPTY = 0xFFFFFFFF


class TrapCode(IntEnum):
    NONE = 0
    INDEX_BOUNDS = 1
    SCATTER_INJECTIVE = 2
    CAPACITY_CEILING = 3
    SHAPE_MISMATCH = 4
    DIVISIBILITY = 5
    ABI_ALIGNMENT = 6
    NEGATIVE_EXTENT = 7
    BOUNDARY_REJECTED = 8
    NONFINITE = 9
    INVALID_STATE_WRITE = 10
    WHILE_LIMIT = 11


_FAULT_CODES = frozenset(TrapCode) - {TrapCode.NONE}


def new_fault_slot() -> np.ndarray:
    return np.array([FAULT_EMPTY, 0, 0, 0], dtype=np.uint32)


def pack_fault_code(op_ordinal: int, trap_code: TrapCode | int) -> int:
    require(type(op_ordinal) is int and op_ordinal >= 0, "invalid fault ordinal")
    require(type(trap_code) in (TrapCode, int) and trap_code in _FAULT_CODES,
            "invalid trap code")
    packed = (op_ordinal << 8) | int(trap_code)
    require(packed < FAULT_EMPTY, "packed fault exceeds range")
    return packed


def _check_slot(slot):
    require(isinstance(slot, np.ndarray) and slot.shape == (4,) and slot.dtype == np.uint32,
            "fault slot must be uint32[4]")


def latch_fault(fault_slot: np.ndarray, op_ordinal: int, trap_code: TrapCode | int,
                lane_id: int = 0, bad_val: int = 0) -> bool:
    _check_slot(fault_slot)
    packed = pack_fault_code(op_ordinal, trap_code)
    if packed >= int(fault_slot[0]):
        return False
    fault_slot[:] = packed, op_ordinal, int(lane_id) & FAULT_EMPTY, int(bad_val) & FAULT_EMPTY
    return True


def is_faulted(fault_slot: np.ndarray) -> bool:
    _check_slot(fault_slot)
    return int(fault_slot[0]) != FAULT_EMPTY


def decode_fault(fault_slot: np.ndarray) -> tuple[int, TrapCode, int, int] | None:
    if not is_faulted(fault_slot):
        return None
    packed, ordinal, lane, bad = map(int, fault_slot)
    return ordinal, TrapCode(packed & 255), lane, bad


class CoreOp(Enum):
    IndexedContraction = "IndexedContraction"
    SemiringMap = "SemiringMap"
    Reduce = "Reduce"
    AssociativeScan = "AssociativeScan"
    RaggedGather = "RaggedGather"
    RaggedScatter = "RaggedScatter"
    TopK = "TopK"
    View = "View"
    Broadcast = "Broadcast"
    Pad = "Pad"
    Concat = "Concat"
    Split = "Split"
    Iota = "Iota"
    Const = "Const"
    Cast = "Cast"
    QuantDequant = "QuantDequant"
    StructuredCond = "StructuredCond"
    StructuredWhile = "StructuredWhile"
    StateRead = "StateRead"
    StateWrite = "StateWrite"
    SelectSample = "SelectSample"
    BoundaryContractOp = "BoundaryContractOp"


class Uniformity(Enum):
    UNIFORM_GRID = "UniformGrid"
    UNIFORM_TG = "UniformTG"
    UNIFORM_SG = "UniformSG"
    VARYING = "Varying"


_RANK = {u: i for i, u in enumerate(Uniformity)}


def uniformity_rank(u: Uniformity) -> int:
    return _RANK[u]


def join_uniformity(a: Uniformity, b: Uniformity) -> Uniformity:
    return max(a, b, key=uniformity_rank)


class SyncScope(Enum):
    NONE = "none"
    SUBGROUP = "subgroup"
    WORKGROUP = "workgroup"
    DEVICE = "device"
    HOST = "host"


@dataclass(frozen=True, slots=True)
class SyncMemAnnotation:
    uniformity: Uniformity = Uniformity.UNIFORM_TG
    scope: SyncScope = SyncScope.NONE
    mem_space: str = "device"
    fence_before: bool = False
    fence_after: bool = False
    alias_group: str = ""
    wipe_policy: Literal["none", "round_wipe", "episode_wipe"] = "none"


Phase = Literal["committed", "staged_journal", "readonly_snap"]


@dataclass(frozen=True, slots=True)
class EffectToken:
    id: int
    alias_key: str
    version: int
    phase: Phase = "committed"
    slot: str = ""
    lifetime: str = "episode"
    commit_rule: str = "in_place"

    def __post_init__(self):
        require(isinstance(self.alias_key, str) and self.alias_key.strip(), "empty alias key")
        require(type(self.version) is int and self.version >= 0, "invalid token version")
        require(self.phase in ("committed", "staged_journal", "readonly_snap"), "invalid phase")


@dataclass(frozen=True, slots=True)
class Effect:
    slot: str
    version: int
    alias_group: str = ""
    lifetime: str = "episode"
    commit_rule: str = "in_place"
    token_in: int | None = None
    token_out: int | None = None
    phase: Phase = "committed"
    joined_readers: tuple[int, ...] = ()

    @property
    def alias_key(self) -> str:
        return self.alias_group or self.slot


@dataclass(frozen=True, slots=True)
class StateSlotDesc:
    name: str
    shape: tuple[D, ...]
    dtype: str
    alias_group: str = ""
    lifetime: Literal["episode", "prefix_immutable", "round_temp", "persistent_static"] = "episode"
    writable: bool = True
    ring_cap: D | None = None
    space: str = "device"

    @property
    def alias_key(self) -> str:
        return self.alias_group or self.name


@dataclass(frozen=True, slots=True)
class CoreTensor:
    id: int
    name: str
    shape: tuple[D, ...]
    dtype: str
    detached: Literal["none", "discrete", "token", "decision"] = "none"
    uniformity: Uniformity = Uniformity.UNIFORM_TG
    sync_mem: SyncMemAnnotation | None = None


@dataclass(frozen=True, slots=True)
class CoreMeta:
    source_op_id: str = ""
    source_op_kind: str = ""
    visit_id: int | None = None
    order_policy: OrderPolicy = OrderPolicy.ORDERED
    attrs: tuple[tuple[str, Any], ...] = ()
    weight_ids: tuple[str, ...] = ()
    tree_spec: tuple = ()
    uniformity: Uniformity = Uniformity.UNIFORM_TG
    sync_mem: SyncMemAnnotation | None = None
    rounding_fence: bool = False
    raw_attrs: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class Guard:
    kind: str
    args: tuple
    before_node: int
    source_op_id: str = ""
    trap_code: int = TrapCode.INDEX_BOUNDS


@dataclass(frozen=True, slots=True)
class BoundaryABI:
    name: str
    input_types: tuple[tuple[str, tuple[D, ...]], ...]
    output_types: tuple[tuple[str, tuple[D, ...]], ...]
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    order_policy: OrderPolicy = OrderPolicy.ORDERED
    has_fp64_ref: bool = False
    has_vjp: bool = False
    detached: bool = False
    fault_slot_bound: bool = False


def _freeze(value):
    if isinstance(value, np.ndarray):
        return _freeze(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return tuple(map(_freeze, value))
    if isinstance(value, Mapping):
        return make_params(value)
    return value


def make_params(mapping: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    require(all(type(k) is str for k in mapping), "expected string parameter keys")
    return tuple((k, _freeze(mapping[k])) for k in sorted(mapping))


def _check_params(params):
    previous = None
    require(type(params) is tuple, "expected parameter tuple")
    for pair in params:
        require(type(pair) is tuple and len(pair) == 2 and type(pair[0]) is str
                and (previous is None or previous < pair[0]), "expected sorted unique string params")
        previous = pair[0]


@dataclass(frozen=True, slots=True)
class CoreNode:
    op: CoreOp
    inputs: tuple[int, ...] = ()
    outputs: tuple[int, ...] = ()
    params: tuple[tuple[str, Any], ...] = ()
    regions: tuple[CoreGraph, ...] = ()
    effects: tuple[Effect, ...] = ()
    meta: CoreMeta = CoreMeta()

    def __post_init__(self):
        _check_params(self.params)


def param_dict(node: CoreNode) -> dict[str, Any]:
    return dict(node.params)


@dataclass(frozen=True, slots=True)
class VisitTemplate:
    template_id: int
    digest: str
    body: CoreGraph
    param_slots: tuple[str, ...] = ()
    state_slot_params: tuple[str, ...] = ()
    in_token_aliases: tuple[str, ...] = ()
    out_token_aliases: tuple[str, ...] = ()
    uniformity: Uniformity = Uniformity.UNIFORM_TG


@dataclass(frozen=True, slots=True)
class VisitInstance:
    visit_id: int
    template_id: int
    bindings: tuple[tuple[str, Any], ...] = ()
    slot_bindings: tuple[tuple[str, str], ...] = ()
    weight_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class VisitTemplateTable:
    visit_count: int
    templates: tuple[VisitTemplate, ...] = ()
    instances: tuple[VisitInstance, ...] = ()
    fallback_reason: str = ""

    @property
    def template_count(self) -> int:
        return len(self.templates)

    @property
    def used_fallback(self) -> bool:
        return bool(self.fallback_reason)


@dataclass(frozen=True, slots=True)
class CoreGraph:
    values: tuple[CoreTensor, ...]
    inputs: tuple[int, ...]
    nodes: tuple[CoreNode, ...]
    outputs: tuple[int, ...]
    guards: tuple[Guard, ...] = ()
    annotations: tuple[tuple[str, Any], ...] = ()
    tokens_in: tuple[EffectToken, ...] = ()
    tokens_out: tuple[EffectToken, ...] = ()
    state_slots: tuple[StateSlotDesc, ...] = ()
    visit_templates: VisitTemplateTable | None = None
    boundary_abis: tuple[BoundaryABI, ...] = ()


def is_rounding_fence(node: CoreNode) -> bool:
    return (node.op is CoreOp.QuantDequant or node.meta.rounding_fence
            or node.op is CoreOp.Cast and bool(param_dict(node).get("rounding_fence")))


def can_reassociate(node: CoreNode) -> bool:
    return node.meta.order_policy is OrderPolicy.BOUNDED and not is_rounding_fence(node)


def can_reorder_across(node_a: CoreNode, node_b: CoreNode) -> bool:
    for node in (node_a, node_b):
        sync = node.meta.sync_mem
        if (not can_reassociate(node) or node.effects or node.regions
                or sync and (sync.fence_before or sync.fence_after)):
            return False
    return (set(node_a.outputs).isdisjoint(node_b.inputs + node_b.outputs)
            and set(node_b.outputs).isdisjoint(node_a.inputs))


@cache
def _field_names(cls):
    return tuple(f.name for f in fields(cls))


def graph_to_canonical_obj(graph: CoreGraph) -> tuple:
    """Encode fields in declaration order. Memoization is local to this snapshot."""
    memo = {}

    def encode(value):
        cls = type(value)
        if cls in (int, str, bool, type(None)) or (cls is tuple and not value):
            return value
        if cls is float:
            return ("float", value.hex())
        if isinstance(value, Enum):
            return ("enum", cls.__name__, value.name)
        if isinstance(value, SymExpr):
            return ("dimension", canonical_key(value))
        if cls is tuple:
            return ("tuple", *map(encode, value))
        key = id(value)
        if key not in memo:
            require(hasattr(cls, "__dataclass_fields__") and cls.__module__ == __name__,
                    f"unsupported or mutable IR attribute {cls.__name__}")
            memo[key] = (cls.__name__, *(encode(getattr(value, name)) for name in _field_names(cls)))
        return memo[key]

    try:
        return ("core_ir", 1, encode(graph))
    finally:
        # Release the recursive closure and its whole snapshot immediately.
        del encode


def graph_digest(graph: CoreGraph) -> str:
    wire = dumps(graph_to_canonical_obj(graph), separators=(",", ":"))
    return sha256(wire.encode()).hexdigest()
