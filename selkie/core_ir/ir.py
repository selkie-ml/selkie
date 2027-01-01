"""Closed, immutable tensor IR. Value and token identifiers are local to a graph."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import Enum, IntEnum
from functools import cache
from hashlib import sha256
from json import dumps
from operator import attrgetter
from struct import Struct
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


_PACK_Q = Struct("<Q").pack
_PACK_I64 = Struct("<q").pack
_PACK_D = Struct("<d").pack
_LEN_BYTES = tuple(_PACK_Q(i) for i in range(4096))
_SMALL_INTS = tuple(b"I" + _PACK_I64(i) for i in range(-16, 4096))
_DIGEST_PREFIX = b"selkie.core_ir.v2\x00"
_ENUM_BYTES: dict[tuple[type, str], bytes] = {}


@cache
def _dc_info(cls):
    if not (hasattr(cls, "__dataclass_fields__") and cls.__module__ == __name__):
        return None
    names = tuple(f.name for f in fields(cls))
    raw = cls.__name__.encode("utf-8")
    header = b"O" + _PACK_Q(len(raw)) + raw + _PACK_Q(len(names))
    if not names:
        return header, ()
    if len(names) == 1:
        g = attrgetter(names[0])
        return header, lambda obj, _g=g: (_g(obj),)
    return header, attrgetter(*names)


_CORE_ENUMS = frozenset((CoreOp, Uniformity, SyncScope, TrapCode, OrderPolicy))


def _enum_token(cls, value) -> bytes:
    require(cls in _CORE_ENUMS, f"unsupported enum type {cls.__name__}")
    key = (cls, value.name)
    tok = _ENUM_BYTES.get(key)
    if tok is None:
        c = cls.__name__.encode("utf-8")
        n = value.name.encode("utf-8")
        tok = b"E" + _PACK_Q(len(c)) + c + _PACK_Q(len(n)) + n
        _ENUM_BYTES[key] = tok
    return tok


_CORE_TENSOR_HDR = _dc_info(CoreTensor)[0]
_CORE_NODE_HDR = _dc_info(CoreNode)[0]
_CORE_META_HDR = _dc_info(CoreMeta)[0]
_CORE_GRAPH_HDR = _dc_info(CoreGraph)[0]


def _graph_digest_impl(graph: CoreGraph, graph_cache: dict[int, bytes] | None = None) -> bytes:
    """Return raw 32-byte SHA-256 digest of a CoreGraph with zero per-node hashing.

    Only CoreGraph nodes are Merkle-hashed (content-addressed by their 32-byte
    digest), eliminating duplicate hashing of shared VisitTemplate bodies while
    emitting all leaf/record fields directly into a single flat byte list.
    """
    if graph_cache is None:
        graph_cache = {}
    str_memo: dict[str, bytes] = {}
    enum_memo: dict[int, bytes] = {}
    sym_memo: dict[int, bytes] = {}
    small_ints = _SMALL_INTS
    len_bytes = _LEN_BYTES
    pack_q = _PACK_Q
    pack_i64 = _PACK_I64
    pack_d = _PACK_D
    dc_info = _dc_info
    enum_token = _enum_token
    ct_hdr = _CORE_TENSOR_HDR
    cn_hdr = _CORE_NODE_HDR
    cm_hdr = _CORE_META_HDR
    cg_hdr = _CORE_GRAPH_HDR

    def enc_str(s: str, out: list[bytes]) -> None:
        tok = str_memo.get(s)
        if tok is None:
            raw = s.encode("utf-8", "surrogatepass")
            n = len(raw)
            tok = b"S" + (len_bytes[n] if n < 4096 else pack_q(n)) + raw
            str_memo[s] = tok
        out.append(tok)

    def enc_int_tuple(t: tuple, out: list[bytes]) -> None:
        require(type(t) is tuple, f"expected immutable tuple, got {type(t).__name__}")
        n = len(t)
        if not n:
            out.append(b"Z")
            return
        out.append(b"P" + (len_bytes[n] if n < 4096 else pack_q(n)))
        for item in t:
            if type(item) is int and -16 <= item < 4096:
                out.append(small_ints[item + 16])
            else:
                encode_into(item, out)

    def enc_enum(val, cls, out: list[bytes]) -> None:
        eid = id(val)
        tok = enum_memo.get(eid)
        if tok is None:
            tok = enum_token(cls, val)
            enum_memo[eid] = tok
        out.append(tok)

    def encode_graph_digest(g: CoreGraph) -> bytes:
        gid = id(g)
        dg = graph_cache.get(gid)
        if dg is not None:
            return dg
        sub: list[bytes] = [cg_hdr]
        encode_into(g.values, sub)
        enc_int_tuple(g.inputs, sub)
        encode_into(g.nodes, sub)
        enc_int_tuple(g.outputs, sub)
        encode_into(g.guards, sub)
        encode_into(g.annotations, sub)
        encode_into(g.tokens_in, sub)
        encode_into(g.tokens_out, sub)
        encode_into(g.state_slots, sub)
        encode_into(g.visit_templates, sub)
        encode_into(g.boundary_abis, sub)
        dg = b"G" + sha256(b"".join(sub)).digest()
        graph_cache[gid] = dg
        return dg

    def encode_into(value, out: list[bytes]) -> None:
        append = out.append
        cls = type(value)
        if cls is str:
            tok = str_memo.get(value)
            if tok is None:
                raw = value.encode("utf-8", "surrogatepass")
                n = len(raw)
                tok = b"S" + (len_bytes[n] if n < 4096 else pack_q(n)) + raw
                str_memo[value] = tok
            append(tok)
            return
        if cls is int:
            if -16 <= value < 4096:
                append(small_ints[value + 16])
            elif -9223372036854775808 <= value <= 9223372036854775807:
                append(b"I" + pack_i64(value))
            else:
                raw = value.to_bytes((value.bit_length() + 8) // 8, "little", signed=True)
                n = len(raw)
                append(b"J" + (len_bytes[n] if n < 4096 else pack_q(n)) + raw)
            return
        if cls is tuple:
            n = len(value)
            if not n:
                append(b"Z")
                return
            append(b"P" + (len_bytes[n] if n < 4096 else pack_q(n)))
            for item in value:
                it = type(item)
                if it is str:
                    tok = str_memo.get(item)
                    if tok is None:
                        raw = item.encode("utf-8", "surrogatepass")
                        ln = len(raw)
                        tok = b"S" + (len_bytes[ln] if ln < 4096 else pack_q(ln)) + raw
                        str_memo[item] = tok
                    append(tok)
                elif it is int:
                    if -16 <= item < 4096:
                        append(small_ints[item + 16])
                    elif -9223372036854775808 <= item <= 9223372036854775807:
                        append(b"I" + pack_i64(item))
                    else:
                        raw = item.to_bytes((item.bit_length() + 8) // 8, "little", signed=True)
                        ln = len(raw)
                        append(b"J" + (len_bytes[ln] if ln < 4096 else pack_q(ln)) + raw)
                elif it is tuple and not item:
                    append(b"Z")
                elif item is None:
                    append(b"N")
                else:
                    encode_into(item, out)
            return
        if cls is CoreTensor:
            append(ct_hdr)
            vid = value.id
            if type(vid) is int and -16 <= vid < 4096:
                append(small_ints[vid + 16])
            else:
                encode_into(vid, out)
            vname = value.name
            if type(vname) is str:
                tok = str_memo.get(vname)
                if tok is None:
                    raw = vname.encode("utf-8", "surrogatepass")
                    ln = len(raw)
                    tok = b"S" + (len_bytes[ln] if ln < 4096 else pack_q(ln)) + raw
                    str_memo[vname] = tok
                append(tok)
            else:
                encode_into(vname, out)
            vsh = value.shape
            if type(vsh) is tuple:
                ln = len(vsh)
                if not ln:
                    append(b"Z")
                else:
                    append(b"P" + (len_bytes[ln] if ln < 4096 else pack_q(ln)))
                    for s in vsh:
                        if type(s) is int and -16 <= s < 4096:
                            append(small_ints[s + 16])
                        else:
                            encode_into(s, out)
            else:
                encode_into(vsh, out)
            vdtype = value.dtype
            if type(vdtype) is str:
                tok = str_memo.get(vdtype)
                if tok is None:
                    raw = vdtype.encode("utf-8", "surrogatepass")
                    ln = len(raw)
                    tok = b"S" + (len_bytes[ln] if ln < 4096 else pack_q(ln)) + raw
                    str_memo[vdtype] = tok
                append(tok)
            else:
                encode_into(vdtype, out)
            vdet = value.detached
            if type(vdet) is str:
                tok = str_memo.get(vdet)
                if tok is None:
                    raw = vdet.encode("utf-8", "surrogatepass")
                    ln = len(raw)
                    tok = b"S" + (len_bytes[ln] if ln < 4096 else pack_q(ln)) + raw
                    str_memo[vdet] = tok
                append(tok)
            else:
                encode_into(vdet, out)
            vu = value.uniformity
            tok = enum_memo.get(id(vu))
            if tok is not None:
                append(tok)
            elif isinstance(vu, Enum):
                tok = enum_token(type(vu), vu)
                enum_memo[id(vu)] = tok
                append(tok)
            else:
                encode_into(vu, out)
            vs = value.sync_mem
            append(b"N") if vs is None else encode_into(vs, out)
            return
        if cls is CoreNode:
            append(cn_hdr)
            op = value.op
            tok = enum_memo.get(id(op))
            if tok is not None:
                append(tok)
            elif isinstance(op, Enum):
                tok = enum_token(type(op), op)
                enum_memo[id(op)] = tok
                append(tok)
            else:
                encode_into(op, out)
            for idxs in (value.inputs, value.outputs):
                if type(idxs) is tuple:
                    ln = len(idxs)
                    if not ln:
                        append(b"Z")
                    else:
                        append(b"P" + (len_bytes[ln] if ln < 4096 else pack_q(ln)))
                        for idx in idxs:
                            if type(idx) is int and -16 <= idx < 4096:
                                append(small_ints[idx + 16])
                            else:
                                encode_into(idx, out)
                else:
                    encode_into(idxs, out)
            p = value.params
            append(b"Z") if not p and type(p) is tuple else encode_into(p, out)
            r = value.regions
            append(b"Z") if not r and type(r) is tuple else encode_into(r, out)
            ef = value.effects
            append(b"Z") if not ef and type(ef) is tuple else encode_into(ef, out)
            m = value.meta
            if type(m) is CoreMeta:
                append(cm_hdr)
                for ms_val in (m.source_op_id, m.source_op_kind):
                    if type(ms_val) is str:
                        tok = str_memo.get(ms_val)
                        if tok is None:
                            raw = ms_val.encode("utf-8", "surrogatepass")
                            ln = len(raw)
                            tok = b"S" + (len_bytes[ln] if ln < 4096 else pack_q(ln)) + raw
                            str_memo[ms_val] = tok
                        append(tok)
                    else:
                        encode_into(ms_val, out)
                mv = m.visit_id
                if mv is None:
                    append(b"N")
                elif type(mv) is int and -16 <= mv < 4096:
                    append(small_ints[mv + 16])
                else:
                    encode_into(mv, out)
                mop = m.order_policy
                tok = enum_memo.get(id(mop))
                if tok is not None:
                    append(tok)
                elif isinstance(mop, Enum):
                    tok = enum_token(type(mop), mop)
                    enum_memo[id(mop)] = tok
                    append(tok)
                else:
                    encode_into(mop, out)
                for mt_val in (m.attrs, m.weight_ids, m.tree_spec):
                    append(b"Z") if not mt_val and type(mt_val) is tuple else encode_into(mt_val, out)
                mu = m.uniformity
                tok = enum_memo.get(id(mu))
                if tok is not None:
                    append(tok)
                elif isinstance(mu, Enum):
                    tok = enum_token(type(mu), mu)
                    enum_memo[id(mu)] = tok
                    append(tok)
                else:
                    encode_into(mu, out)
                ms = m.sync_mem
                append(b"N") if ms is None else encode_into(ms, out)
                mr = m.rounding_fence
                append(b"T" if mr else b"F") if type(mr) is bool else encode_into(mr, out)
                mra = m.raw_attrs
                append(b"Z") if not mra and type(mra) is tuple else encode_into(mra, out)
            else:
                encode_into(m, out)
            return
        if cls is CoreGraph:
            append(encode_graph_digest(value))
            return
        if value is None:
            append(b"N")
            return
        if cls is bool:
            append(b"T" if value else b"F")
            return
        if cls is float:
            append(b"D" + pack_d(value) if value == value else b"X")
            return
        if isinstance(value, Enum):
            tok = enum_memo.get(id(value))
            if tok is None:
                tok = enum_token(cls, value)
                enum_memo[id(value)] = tok
            append(tok)
            return
        if isinstance(value, SymExpr):
            sid = id(value)
            enc = sym_memo.get(sid)
            if enc is None:
                sub: list[bytes] = [b"Y"]
                encode_into(canonical_key(value), sub)
                enc = b"".join(sub)
                sym_memo[sid] = enc
            append(enc)
            return
        info = dc_info(cls)
        require(info is not None, f"unsupported or mutable IR attribute {cls.__name__}")
        header, getter = info
        append(header)
        if getter:
            for field_val in getter(value):
                encode_into(field_val, out)

    try:
        return sha256(_DIGEST_PREFIX + encode_graph_digest(graph)).digest()
    finally:
        del encode_into, encode_graph_digest, enc_str, enc_int_tuple, enc_enum


def graph_digest(graph: CoreGraph) -> str:
    """Fast, deterministic, collision-free length-prefixed binary SHA-256."""
    return _graph_digest_impl(graph).hex()
