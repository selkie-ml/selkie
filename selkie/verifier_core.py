"""Static checks on the closed logical language, independent of backend code."""

from collections import Counter
from contextvars import ContextVar
from dataclasses import fields, is_dataclass
from enum import Enum
from functools import lru_cache, wraps
from itertools import accumulate
from marshal import dumps
from math import isfinite, prod
from operator import attrgetter
import re

from ._schedule import Schedule
from .contracts import (StaticIsolationProof, StaticIsolationPolicy, CanonicalTarget, DraftKLNeutral, OrderPolicy,
                        PrefixInvariant, VerificationError, require)
from .ir import (DTYPE_BYTES, SCALE_ONLY_DTYPES, AccessMode, Allocation, CommitBinding, EpisodeStoragePlan, LayerVisit,
                 ModelSpec, OpNode, SpeculativePair, StateSlot, TensorSpec, WeightPack,
                 WeightSpec, WipeSpan, block_scale_dtype)
from .numeric import IEEE_F32, project_env, rsqrt_env, validate_env
from .ops import (OP_ATTR_SCHEMAS, V1_OP_ATTR_SCHEMAS, REDUCTION_RULES, OpKind,
                  normalize_op_attrs)
from .regions import Effect, View, verify_siblings


_NAME_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_.]*")
_DTYPES = DTYPE_BYTES.keys() - set(SCALE_ONLY_DTYPES)
_INPUTS = frozenset(("tokens", "position", "ancestors", "active_M", "path", "rng",
                     "x", "q", "k", "v", "cursor", "features"))
_CODECS = {"bf16", "fp16", "f32", "w8a8", "q4_g64", "nvfp4", "mxfp8", "fp8_e4m3fn"}
_RULES = {"kv_ring": "ring_wrap", "kv_linear": "append", "conv_hist": "tree_path_prefix",
          "recurrent": "overwrite", "ring_fifo": "ring_wrap", "token_hist": "append",
          "cursor": "overwrite", "rng": "overwrite", "sequence_length": "advance_length",
          "index_raw": "index_tail_prefix",
          "index_blocks": "index_complete_prefix", "delta_state": "delta_rank1_prefix"}
_Q4_DTYPES = ("float16", "fp16", "float32", "f32", "bf16", "bfloat16")
_ROLES = {"none", "dense_w8a8", "dense_q4", "moe_nvfp4_gu", "moe_nvfp4_down",
          "moe_mxfp8_gu", "moe_mxfp8_down", "qkv_split_ogate", "lm_head", "embedding", "ple_table"}
_MODES = {
    OpKind.PositionalEncode: {"rope", "rel_proj"},
    OpKind.CrossBlockMix: {"softmax_read", "fixed_alpha"},
    OpKind.StochasticSelect: {"greedy", "top_p", "gumbel_coupled", "best_first"},
    OpKind.JoinReduce: {"ltw_slab", "two_stage", "tree", "vmem_fuse"},
    OpKind.RegionEpoch: {"serial", "metal_concurrent", "cuda_graph", "tpu_pipeline", "tpu_ici_overlap"},
    OpKind.HyperConnection: {"init", "read", "inject", "final"},
}


@lru_cache(maxsize=16384)
def _valid_name(s):
    return _NAME_RE.fullmatch(s) is not None


def _name(s):
    return type(s) is str and _valid_name(s)


def _names(items):
    if type(items) is not tuple:
        return False
    valid = _valid_name
    for s in items:
        if type(s) is not str or not valid(s):
            return False
    return True


def _positive(x):
    return type(x) is int and x > 0


def _shape(shape):
    if type(shape) is not tuple or not shape:
        return False
    for x in shape:
        if type(x) is not int or x <= 0:
            return False
    return True


def nonoverlapping_strides(shape, strides, itemsize=1):
    """Prove disjoint elements in stride order, allowing padding and permutation."""
    ndim = len(shape)
    if ndim != len(strides):
        return False
    # Fast path for standard descending non-negative contiguous/padded row-major layouts.
    span = itemsize
    descending = True
    for i in range(ndim - 1, -1, -1):
        n = shape[i]
        if n <= 1:
            continue
        s = strides[i]
        if s < span:
            descending = False
            break
        span += (n - 1) * s
    if descending:
        return True
    span = itemsize
    axes = [(abs(s), n) for n, s in zip(shape, strides) if n > 1]
    axes.sort()
    for stride, size in axes:
        if stride < span:
            return False
        span += (size - 1) * stride
    return True


def _scalar(x):
    return type(x) in (bool, int, str, type(None)) or (type(x) is float and isfinite(x))


_ALLOWED_DESCRIPTOR_MODULES = frozenset((
    "selkie.ir", "selkie.contracts", "selkie._schedule", "selkie.dsl", "selkie.autodiff",
    "selkie.algebra.fidelity",
    "selkie.lower.physical_ir", "selkie.lower.counters", "selkie.lower.execution_plan",
    "selkie.lower.execution_ir",
))
# Plain Enum members have interpreter-owned fields but can also acquire arbitrary
# instance attributes. Use a known plain member as the schema for this Python.
_ENUM_FIELDS = frozenset(vars(OrderPolicy.EXACT))


def _mro_slots(cls):
    names = set()
    for base in cls.__mro__:
        slots = base.__dict__.get("__slots__", ())
        if isinstance(slots, str):
            names.add(slots)
        else:
            names.update(slots)
    return names


_LEAVES = (str, int, bool, bytes)
# These frozen records use generated tuple hashes. Retain the original methods
# so a replacement (including __hash__ = None) takes the normal hash path.
_MODEL_RECORDS = (
    ModelSpec, LayerVisit, WeightPack, WeightSpec, StateSlot, OpNode, TensorSpec,
    CommitBinding, PrefixInvariant, CanonicalTarget, DraftKLNeutral,
)
_MODEL_FIELDS = {cls: tuple(f.name for f in fields(cls)) for cls in _MODEL_RECORDS}
_MODEL_HASHES = {
    cls: (cls.__hash__, getattr(cls.__hash__, "__code__", None))
    for cls in (*_MODEL_RECORDS, OpKind, OrderPolicy)
}
_NEEDS_HASH = object()


def _standard_hashes():
    # Fall back also if a record already had a hand-written method at import.
    return all(cls.__hash__ is method and code is not None and method.__code__ is code
               and (method is Enum.__hash__ or code.co_filename == "<string>")
               for cls, (method, code) in _MODEL_HASHES.items())


def _descriptor_schema(obj):
    cls = type(obj)
    if issubclass(cls, Enum):
        require((cls is OpKind or cls.__module__ in _ALLOWED_DESCRIPTOR_MODULES)
                and not _mro_slots(cls) and vars(obj).keys() == _ENUM_FIELDS
                and all(value is cls if key == "__objclass__" else _scalar(value)
                        for key, value in vars(obj).items()),
                f"non-canonical enum or undeclared attributes on {cls.__name__}")
        return None
    require(is_dataclass(obj) and not isinstance(obj, type) and obj.__dataclass_params__.frozen
            and (cls is View or cls.__module__ in _ALLOWED_DESCRIPTOR_MODULES),
            f"forbidden persistent handle or non-canonical descriptor: {cls.__module__}.{cls.__name__}")
    declared = tuple(f.name for f in fields(obj))
    declared_set = set(declared)
    extra_slots = _mro_slots(cls) - declared_set - {"__weakref__", "__dict__"}
    require(not extra_slots, f"undeclared slots on {cls.__name__}: {sorted(extra_slots)}")
    # Plain slotted records have no instance dictionary. Preserve dynamic
    # lookups for descriptors with custom attribute access.
    check_dict = (cls.__getattribute__ is not object.__getattribute__ or hasattr(cls, "__getattr__")
                  or any("__dict__" in vars(base) for base in cls.__mro__))
    return declared, declared_set if check_dict else None


def _field_getter(names):
    # attrgetter returns a scalar for one field. Always expose a tuple.
    if not names or any(type(name) is not str or "." in name for name in names):
        return lambda obj: tuple(getattr(obj, name) for name in names)
    get = attrgetter(*names)
    return get if len(names) > 1 else lambda obj: (get(obj),)


def _check_pure_descriptor(obj, _seen=None, _snapshot=None, _schemas=None):
    """Prove no bound arrays, handles, or undeclared slots/attributes exist."""
    if obj is None or type(obj) in _LEAVES:
        return
    # Class declarations can change between calls. Only share their layout
    # during this traversal, never the values or checks on individual members.
    _check_value(obj, set() if _seen is None else _seen, _snapshot, {} if _schemas is None else _schemas)


def _check_value(obj, seen, snapshot, schemas):
    leaves = _LEAVES
    cls = type(obj)
    if cls is tuple:
        for item in obj:
            if type(item) not in leaves and item is not None:
                _check_value(item, seen, snapshot, schemas)
        return
    if cls is float:
        if not isfinite(obj):
            raise VerificationError("non-finite float in descriptor")
        return
    oid = id(obj)
    if oid in seen:
        if cls is not OpKind and cls is not OrderPolicy:
            schemas[_NEEDS_HASH] = None  # A repeated record could close a cycle.
        return
    seen.add(oid)
    # Custom metaclasses can override equality and hashing.
    schema = schemas.get(cls) if type(cls) is type else None
    if schema is None:
        layout = _descriptor_schema(obj)
        if isinstance(snapshot, _DescriptorSnapshot):
            snapshot.schemas[id(cls)] = obj, layout
        if layout is None:  # Enum dictionaries must be checked for every member.
            if cls is not OpKind and cls is not OrderPolicy:
                schemas[_NEEDS_HASH] = None
            if snapshot is not None:
                snapshot.dictionaries.append((obj, tuple(vars(obj).items())))
            return
        schema = (*layout, _field_getter(layout[0]))
        if type(cls) is type and cls.__getattribute__ is object.__getattribute__:
            schemas[cls] = schema
        else:
            schemas[_NEEDS_HASH] = None
    declared, names, getter = schema
    if names is not None:
        if (type(cls) is type and cls.__getattribute__ is object.__getattribute__
                and not any("__getattr__" in base.__dict__ for base in cls.__mro__)):
            try:
                attrs = object.__getattribute__(obj, "__dict__")
            except AttributeError:
                attrs = None
        else:
            attrs = vars(obj) if hasattr(obj, "__dict__") else None
        if attrs is not None:
            if len(attrs) != len(declared) or attrs.keys() != names:
                # An unexpected attribute can itself shadow dataclass metadata.
                _descriptor_schema(obj)
                extra = set(attrs.keys()) - names
                raise VerificationError(f"undeclared attributes on {cls.__name__}: {sorted(extra)}")
            if snapshot is not None:
                # Keep the items of a private copy, without allocating one tuple per key.
                items = attrs.copy().items() if type(attrs) is dict else tuple(attrs.items())
                snapshot.dictionaries.append((obj, items))
    try:
        values = getter(obj)
    except AttributeError:
        # Replay in field order so an invalid earlier child still wins.
        for name in declared:
            try:
                value = getattr(obj, name)
            except AttributeError:
                raise VerificationError(f"missing field on {cls.__name__}: {name}") from None
            if value is not None and type(value) not in leaves:
                _check_value(value, seen, snapshot, schemas)
        raise
    if snapshot is not None:
        snapshot.fields.extend((obj, getter, values))
    for value in values:
        vt = type(value)
        if vt in leaves or value is None:
            continue
        # Tuple fields (shapes, operands, attributes) are predominantly leaves.
        if vt is tuple:
            for item in value:
                it = type(item)
                if it is tuple and len(item) == 2 and type(item[0]) is str:
                    item = item[1]
                    it = type(item)
                if it not in leaves and item is not None:
                    _check_value(item, seen, snapshot, schemas)
        else:
            _check_value(value, seen, snapshot, schemas)


def _weights(packs):
    scopes, weights, owners, reserved = {}, {}, {}, set()
    formats = {}
    for pack in packs:
        require(type(pack) is WeightPack and type(pack.pack_id) is int and pack.pack_id >= 0
                and pack.pack_id not in scopes and pack.scope in ("shared_block", "visit_local", "head_embed")
                and type(pack.weights) is tuple and _name(pack.layout_tag), "invalid weight pack")
        scopes[pack.pack_id] = pack.scope
        for w in pack.weights:
            require(type(w) is WeightSpec and w.read_only is True, "weights must be read-only")
            require(_name(w.name) and w.name not in weights and _shape(w.shape)
                    and w.codec in _CODECS and w.placement in ("device", "host_ram")
                    and (w.repack_role in _ROLES or w.codec == "q4_g64" and w.repack_role == "scale_only")
                    and (w.alias_group == "" or _name(w.alias_group)), "invalid or duplicate weight")
            if w.codec in ("nvfp4", "mxfp8"):
                scale = block_scale_dtype(w.codec, w.scale_dtype)
            else:
                require(w.scale_dtype in (*_Q4_DTYPES, "fp8_e4m3fn"),
                        "invalid scale dtype")
                scale = _ALIASES.get(w.scale_dtype, w.scale_dtype)
            for allocation in (w.name, w.alias_group or w.name):
                require(formats.setdefault(allocation, (w.codec, scale)) == (w.codec, scale),
                        "weight alias changes codec or scale format")
            group = {"q4_g64": 64, "nvfp4": 16, "mxfp8": 32}.get(w.codec, 0)
            require(type(w.group_size) is int and w.group_size == group
                    and (not group or w.shape[-1] % group == 0), "invalid weight group size")
            if w.codec == "w8a8":
                require(w.shape[-1] * 128**2 < 2**31, "int32 accumulation overflow")
                require(w.scale_dtype in ("float32", "f32"), "unsupported W8A8 scale type")
            if w.codec == "q4_g64":
                require(w.scale_dtype in _Q4_DTYPES, "unsupported Q4 scale type")
            weights[w.name], owners[w.name] = w, pack.pack_id
            reserved.update((w.name, w.alias_group))
    for w in weights.values():
        if w.tied_to is not None:
            target = weights.get(w.tied_to)
            require(target is not None and target.tied_to is None and w.shape == target.shape
                    and w.codec == target.codec and w.scale_dtype == target.scale_dtype
                    and (w.codec != "nvfp4" or w.repack_role == target.repack_role)
                    and w.placement == target.placement,
                    "invalid tied weight")
    return scopes, owners, reserved, weights


def _slots(items, reserved):
    slots, lifetimes, formats = {}, {}, {}
    for s in items:
        require(type(s) is StateSlot and _name(s.name) and s.name not in slots and _shape(s.shape)
                and s.dtype in _DTYPES and (s.kind in _RULES or s.kind == "slab_temp")
                and (s.alias_group == "" or _name(s.alias_group)),
                "invalid or duplicate state slot")
        require(s.name not in reserved and (not s.alias_group or s.alias_group not in reserved),
                "state aliases a read-only weight")
        require(s.lifetime in ("episode", "round_temp"), "state must have ephemeral lifetime")
        if s.lifetime == "round_temp":
            require(s.commit_rule == "clear_each_round", "round_temp must clear each round")
        else:
            require(s.kind in _RULES and s.commit_rule == _RULES[s.kind],
                    "invalid episode commit rule")
        for allocation in (s.name, s.alias_group or s.name):
            require(lifetimes.setdefault(allocation, s.lifetime) == s.lifetime,
                    "alias crosses lifetime boundary")
            require(formats.setdefault(allocation, _dtype(s)) == _dtype(s),
                    "state alias changes storage format")
        slots[s.name] = s
    return slots, set(lifetimes)


_SORTED_SCHEMA_KEYS = {version: {op: tuple(sorted(keys)) for op, keys in schemas.items()}
                       for version, schemas in ((1, V1_OP_ATTR_SCHEMAS), (2, OP_ATTR_SCHEMAS))}
_ORDERS = (OrderPolicy.EXACT, OrderPolicy.ORDERED)
_GUARD_OFFSETS = {OpKind.GQAAttention: 4, OpKind.KVQuantCommit: 3, OpKind.GatedDeltaNet: 3,
                  OpKind.SparseIndexerAttention: 6, OpKind.PositionalEncode: 2, OpKind.RecurrentCell: 1}
_HYBRID_OPS = (OpKind.HyperConnection, OpKind.GatedDeltaNet, OpKind.SparseIndexerAttention)
_HISTORY_OPS = (OpKind.GQAAttention, OpKind.SparseIndexerAttention, OpKind.GatedDeltaNet)
_POSITION_OPS = (OpKind.PositionalEncode, OpKind.KVQuantCommit, OpKind.GQAAttention)


def _attributes(node, spec):
    kind, items = node.op, node.attrs
    require(type(kind) is OpKind and node.order in _ORDERS,
            "unknown op or uncertified order policy")
    invalid = "attributes must be immutable, finite primitive values"
    require(type(items) is tuple, invalid)
    names = []
    for pair in items:
        if type(pair) is not tuple or len(pair) != 2 or not _name(pair[0]):
            raise VerificationError(invalid)
        key, value = pair
        if not (_scalar(value) or type(value) is tuple and all(map(_scalar, value))):
            raise VerificationError(invalid)
        names.append(key)
    if kind is OpKind.CustomOp:
        attrs = dict(items)
        require(spec.schema_version == 2 and tuple(sorted(attrs.items())) == items
                and _name(attrs.get("op_type")), "CustomOp requires canonical attributes and op_type")
        return attrs
    keys = _SORTED_SCHEMA_KEYS[spec.schema_version].get(kind)
    if keys is None or tuple(names) != keys:
        raise VerificationError(f"{kind.value} requires canonical attributes")
    attrs = normalize_op_attrs(kind, items, spec.schema_version)
    for key, value in attrs.items():
        if key in {"vocab", "d", "dim", "taps", "H", "KV", "HD", "S", "rank", "E", "K",
                   "f", "state_dim", "max_M", "fanin", "slots", "C", "H_k", "H_v", "D_k",
                   "D_v", "chunk_c", "index_heads", "index_dim", "block_size", "budget",
                   "n", "heads_per_order", "shard_rows", "dilation", "page_block",
                   "page_slots", "branches", "router_dim"}:
            require(_positive(value), f"invalid {key}")
        elif key in {"window", "ring_cap", "static_n", "ring_n", "group_size", "head_dim",
                     "rotary_dim", "rope_dim", "seed", "table_index", "eos"}:
            require(type(value) is int and value >= 0, f"invalid {key}")
        elif key in {"eps", "theta", "scale", "q_scale", "top_p"}:
            require(type(value) in (int, float) and value > 0, f"invalid {key}")
        elif key in {"temperature", "gate_cap", "up_cap", "softcap"}:
            require(type(value) in (int, float) and value >= 0, f"invalid {key}")
        elif key in {"per_head", "rot128", "defer_peak", "bias", "dynamic_taps", "res", "rel",
                     "sinks", "o_gate", "residual_blend", "lpt", "fused_conv", "sparse_rows", "coupled",
                     "bf16_before_scale"}:
            require(type(value) is bool, f"invalid flag {key}")
        elif key in {"tree", "tree_path", "tree_mode"}:
            require(type(value) is bool and (value or spec.max_verify_m == 1), "unsafe tree path")
        elif key == "mode":
            require(value in _MODES[kind], "invalid mode")
        elif key in {"codec", "kv_codec"}:
            kv = kind in (OpKind.KVQuantCommit, OpKind.GQAAttention, OpKind.SparseIndexerAttention)
            require(value in ({"fp8", "bf16"} if kv else _CODECS), "unsupported codec")
        elif key == "segments":
            require(_shape(value), "invalid segments")
        elif key == "scaling":
            scalar = type(value) in (int, float) and value > 0
            rope = (type(value) is tuple and len(value) == 4 and attrs["mode"] == "rope"
                    and all(type(x) in (int, float) and x > 0 for x in value)
                    and value[2] > value[1])
            require(scalar or rope, "invalid position scaling")
        elif key == "norm":
            require(value in ("softmax", "sigmoid_bias", "softmax_topk"), "invalid router")
        elif key == "gate":
            require(value in ("none", "sigmoid"), "invalid normalization gate")
        elif key == "scale_offset":
            require(type(value) in (float, int), "invalid normalization offset")
        elif key == "tap_order":
            require(value in ("reverse", "chronological"), "invalid convolution order")
        elif key == "act" and kind is OpKind.CausalConv:
            require(value in ("none", "silu"), "invalid convolution activation")
        elif key in {"op", "act"}:
            require(value in ("swiglu", "silu", "tanh", "mul", "add", "sigmoid", "signed_sqrt"),
                    "invalid activation")
        elif key == "kind":
            require(value in ("gru", "ssm"), "invalid recurrence")
        elif key == "disjoint_effects":
            require(value is True, "unverified region effects")
        elif key == "payload":
            require(_name(value) or _names(value) and value, "invalid deferred payload")
        elif key == "partial_monoid":
            require(REDUCTION_RULES.get(value) is node.order, "invalid partial monoid or order")
        elif key == "slice_dep":
            require(type(value) is tuple and value and all(type(n) is int and n >= 0 for n in value)
                    and tuple(sorted(set(value))) == value, "invalid carrier slice dependency")
        elif key == "g2_guard":
            require(value is True, "carrier requires a verified guard")
        elif key not in ("order", "monoid"):
            raise VerificationError(f"unchecked attribute {key}")
    if "K" in attrs:
        require(attrs["K"] <= attrs["E"], "router top-k exceeds expert count")
    if kind is OpKind.CrossBlockMix:
        require(attrs["S"] <= 4, "too many block sources")
    if kind in (OpKind.GQAAttention, OpKind.SparseIndexerAttention):
        require(attrs["H"] % attrs["KV"] == 0, "invalid grouped attention")
    if kind is OpKind.PositionalEncode:
        size, rotary = attrs["head_dim"], attrs["rotary_dim"]
        if spec.schema_version == 2 and attrs["mode"] == "rope":
            require(rotary > 0, "invalid rotary dimensions")
        require(not rotary % 2 and rotary <= size and size % 2 == 0, "invalid rotary dimensions")
    if kind is OpKind.SparseIndexerAttention:
        require(attrs["rope_dim"] % 2 == 0 and attrs["rope_dim"] <= min(attrs["index_dim"], attrs["HD"])
                and attrs["block_size"] > 1 and attrs["budget"] % attrs["block_size"] == 0,
                "invalid sparse index dimensions")
    if kind is OpKind.GatedDeltaNet:
        require(attrs["H_v"] % attrs["H_k"] == 0, "invalid delta head grouping")
    if kind is OpKind.StochasticSelect:
        require(attrs["top_p"] <= 1, "invalid top_p")
    if kind is OpKind.RowReduce:
        require(REDUCTION_RULES.get(attrs["monoid"]) is node.order
                and attrs["order"] == node.order.value, "invalid reduction order")
        if attrs["monoid"] == "dot":
            require(len(node.inputs) == 2 and len(node.outputs) == 1, "dot requires two operands")
    if kind is OpKind.JoinReduce:
        require(attrs["fanin"] >= 2, "invalid join fan-in")
    if kind is OpKind.TreeVerifyCommit:
        require(attrs["max_M"] == spec.max_verify_m and node.inputs[:1] != ("tokens",) and node.inputs[1:5] ==
                ("tokens", "ancestors", "active_M", "position"), "invalid commit or active_M bound")
    return _check_guards(node, spec, attrs)


def _node_attributes(node, spec, cache):
    kind = node.op
    if (type(kind) is not OpKind or type(node.order) is not OrderPolicy
            or kind in (OpKind.CustomOp, OpKind.TreeVerifyCommit, OpKind.RowReduce)):
        return _attributes(node, spec)
    # Ordinary tuple equality conflates 1, True and 1.0, including in nested
    # segments. Version 2 preserves their exact types without reference IDs.
    raw = node.attrs
    if not raw:
        key = id(kind), id(node.order), b""
    else:
        try:
            key = id(kind), id(node.order), dumps(raw, 2)
        except (ValueError, TypeError, OverflowError):
            return _attributes(node, spec)
    attrs = cache.get(key)
    if attrs is None:
        attrs = cache[key] = _attributes(node, spec)
        return attrs
    return _check_guards(node, spec, attrs)


def _check_guards(node, spec, attrs):
    kind = node.op
    # Guards must occupy the actual operand positions, even when the same
    # names occur elsewhere in an op's parameter list.
    if spec.max_verify_m > 1 or kind in (OpKind.GatedDeltaNet, OpKind.SparseIndexerAttention):
        start = _GUARD_OFFSETS.get(kind)
        if kind is OpKind.CausalConv:
            start = 1 + int(attrs.get("dynamic_taps", False))
        elif kind is OpKind.GroupedMoE and attrs["fused_conv"]:
            start = 3
        if start is not None:
            require(node.inputs[start:start + 2] == ("ancestors", "active_M"),
                    "missing active_M or ancestor guard")
            if kind in _POSITION_OPS or kind is OpKind.SparseIndexerAttention:
                require(node.inputs[start-1] == "position", "missing committed position")
    return attrs


def _visit(visit, scopes, owners, slots):
    require(scopes.get(visit.shared_pack_id) == "shared_block" and type(visit.shared_pack_id) is int
            and (visit.visit_pack_id is None or type(visit.visit_pack_id) is int
                 and scopes.get(visit.visit_pack_id) == "visit_local"), "invalid visit weight pack")
    require(all(owners[w] in (visit.shared_pack_id, visit.visit_pack_id)
                for op in visit.ops for w in op.weights), "weight outside visit scope")
    for field in ("state_reads", "state_writes"):
        declared = getattr(visit, field)
        actual = {s for op in visit.ops for s in getattr(op, field)}
        require(_names(declared) and len(declared) == len(actual) and set(declared) == actual,
                "visit state summary differs from op effects")
    nodes = {op.op_id: op for op in visit.ops}
    require(type(visit.sibling_epochs) is tuple, "invalid sibling epochs")
    seen = set()
    for epoch in visit.sibling_epochs:
        require(_names(epoch) and len(epoch) >= 2 and len(set(epoch)) == len(epoch)
                and set(epoch) <= nodes.keys() and not seen.intersection(epoch), "invalid sibling epoch")
        seen.update(epoch)
        groups = []
        for name in epoch:
            op = nodes[name]
            group = []
            for access, keys in ((AccessMode.READ, op.inputs + op.state_reads),
                                 (AccessMode.WRITE, tuple(t.name for t in op.outputs) + op.state_writes)):
                for key in keys:
                    slot = slots.get(key)
                    group.append(Effect(View(key, 0, slot.nbytes if slot else 1,
                                             alias_group=slot.alias_group if slot else ""), access))
            groups.append(tuple(group))
        verify_siblings(tuple(groups))
    if seen:
        # A sibling runs at the earliest operation in its group. Check state
        # dependencies against the actual order, including aliases in other groups.
        rank = {key: i for i, key in enumerate(nodes)}
        for epoch in visit.sibling_epochs:
            first = min(rank[name] for name in epoch)
            rank.update(dict.fromkeys(epoch, first))
        last_access, last_write = {}, {}
        for op in visit.ops:
            step = rank[op.op_id]
            reads = {slots[k].alias_group or k for k in op.state_reads}
            writes = {slots[k].alias_group or k for k in op.state_writes}
            for key in reads | writes:
                prior = last_access if key in writes else last_write
                require(prior.get(key, -1) < step, "sibling epoch reverses a state dependency")
                last_access[key] = max(last_access.get(key, -1), step)
                if key in writes:
                    last_write[key] = step


_ALIASES = {"bfloat16": "bf16", "float32": "f32", "int32": "i32", "int64": "i64",
            "fp8_e4m3fn": "fp8", "uint32": "u32", "uint64": "u64", "float16": "fp16"}


def _dtype(t):
    return _ALIASES.get(t.dtype, t.dtype)


def numeric_storage(codec):
    """Resolve storage spellings. Legacy FP8 denotes only the signed-zero FN format."""
    require(type(codec) is str, "invalid numeric codec")
    name = codec.lower()
    return {"float32": "f32", "fp32": "f32", "fp16": "f16", "float16": "f16",
            "bfloat16": "bf16", "fp8": "e4m3fn", "fp8_e4m3fn": "e4m3fn",
            "float8_e4m3fn": "e4m3fn", "fp8_e4m3fnuz": "e4m3fnuz",
            "float8_e4m3fnuz": "e4m3fnuz"}.get(name, name)


def _numeric_operands(values, env):
    import numpy as np

    try:
        validate_env(env)
        require(not env.fused, "unsupported arithmetic contraction")
        require(env.rsqrt_mode != "ftz" or (env.compute == "f32" and env.input_ftz),
                "unsupported rsqrt flush contract")
        x = np.asarray(values)
        allowed = {"f32": (np.float32, np.float64), "f16": (np.float16, np.float32)}
        require(x.dtype in allowed.get(env.storage, (np.float32,)) and x.size
                and np.isfinite(x).all(), "expected finite typed numeric operands")
        with np.errstate(over="raise", invalid="raise"):
            projected = project_env(x, env)
        require(np.isfinite(projected).all(), "nonfinite projected operands")
        if env.storage in ("bf16", "e4m3fn", "e4m3fnuz"):
            # NumPy carries these stored values as decoded float32. Rounding
            # arbitrary input here would silently certify a different operand.
            require(projected.tobytes() == x.tobytes(), "unverified storage representation")
        return projected
    except VerificationError:
        raise
    except (AttributeError, TypeError, ValueError, ArithmeticError) as exc:
        raise VerificationError(f"invalid numeric environment or operands: {exc}") from exc


def _check_rsqrt_domain(x, env):
    import numpy as np

    require((x > 0).all(), "rsqrt requires a positive denominator after projection")
    with np.errstate(all="ignore"):
        result = rsqrt_env(x, env)
    require(np.isfinite(result).all() and (result > 0).all(), "invalid rsqrt after input flush")
    return x


def verify_rsqrt_domain(values, env=IEEE_F32):
    """Check the finite-error hypothesis on every projected denominator."""
    return _check_rsqrt_domain(_numeric_operands(values, env), env)


def verify_numeric_env(site, env, values):
    """Validate site declarations and return operands in the target arithmetic domain."""
    x = _numeric_operands(values, env)
    codec = getattr(site, "codec", getattr(site, "storage", None))
    require(numeric_storage(codec) == env.storage, "site codec and numeric storage mismatch")
    for field in ("storage", "compute", "rounding", "input_ftz", "output_ftz",
                  "subnormal_quantum", "rsqrt_mode", "fused"):
        expected = getattr(env, field)
        declared = getattr(site, field, expected)
        require(type(declared) is type(expected) and declared == expected,
                f"site numeric {field} mismatch")
    require(getattr(site, "contract", False) is False, "unsupported site contraction")
    width = getattr(site, "width", None)
    require(width is None or (_positive(width) and x.ndim and x.shape[-1] == width),
            "numeric operand width mismatch")
    if getattr(site, "op", None) == "rsqrt":
        return _check_rsqrt_domain(x, env)
    return x


def verify_row_shapes(kind, attrs, input_shapes, output_shape):
    """Check per-row arithmetic. Only the final feature axis can be regrouped.

    External feature shapes may be unknown in a model. The reference evaluator
    supplies all shapes here before NumPy can broadcast or reshape operands.
    """
    known = [s for s in input_shapes if s is not None]
    require(all(s and s[-1] > 0 for s in known), "missing feature dimension")
    if kind is OpKind.RowReduce:
        require(len(input_shapes) == 2, "dot requires two operands")
        if known:
            x = known[0]
            require(all(s == x for s in known), "dot input rows or widths differ")
            require(output_shape == x[:-1] or
                    (output_shape and output_shape[:-1] == x[:-1] and output_shape[-1] > 0
                     and x[-1] % output_shape[-1] == 0), "dot groups must divide each feature row")
        return

    op = attrs["op"]
    counts = (1, 2) if op == "swiglu" else (2,) if op in ("add", "mul") else (1,)
    require(len(input_shapes) in counts and output_shape, "invalid ElementwiseAct arity or output")
    require(all(s[:-1] == output_shape[:-1] for s in known), "ElementwiseAct row mismatch")
    widths = [s[-1] for s in known]
    out = output_shape[-1]
    if len(input_shapes) == 1:
        require(not widths or widths[0] == out * (2 if op == "swiglu" else 1),
                "invalid unary activation width")
    else:
        broadcast = all(w in (1, out) for w in widths) and (len(widths) < 2 or out in widths)
        # A broadcast product can form an outer product within each row.
        outer = op == "mul" and (out == prod(widths) if len(widths) == 2 else out % prod(widths) == 0)
        require(broadcast or outer, "invalid activation broadcast width")


_FEATURE_INPUTS = frozenset(("x", "q", "k", "v", "features"))
_FEATURE_OPS = frozenset((
    OpKind.Linear, OpKind.RMSNorm, OpKind.RowReduce, OpKind.ElementwiseAct,
    OpKind.PositionalEncode, OpKind.CausalConv, OpKind.KVQuantCommit, OpKind.GQAAttention,
    OpKind.CrossBlockMix, OpKind.GatedLowRankMix, OpKind.TopKRouter, OpKind.GroupedMoE,
    OpKind.RecurrentCell, OpKind.DeferredCarrier, OpKind.ShortlistGather, OpKind.StochasticSelect,
    OpKind.JoinReduce,
))
_TREE_OPERANDS = {
    OpKind.PositionalEncode: 1, OpKind.KVQuantCommit: 2, OpKind.GQAAttention: 3,
    OpKind.GroupedMoE: 3, OpKind.RecurrentCell: 1,
}


def verify_feature_axes(node, attrs, shapes, spec=None, *, static=False):
    """Keep batch and verification axes outside every feature reduction or projection.

    During model verification, external feature shapes are checked at binding.
    """
    kind = node.op
    if kind in _HYBRID_OPS:
        widths = _hybrid_input_widths(kind, attrs)
        rows = node.outputs[0].shape[:2]
        require(len(rows) == 2 and len(shapes) >= len(widths)
                and all(s == rows + (w,) for s, w in zip(shapes, widths)),
                f"invalid {kind.value} feature shape")
        return
    if kind not in _FEATURE_OPS:
        return
    require(node.inputs and node.outputs, f"{kind.value} requires feature inputs and outputs")
    out = node.outputs[0].shape
    rows = (spec.max_batch, spec.max_verify_m) if spec is not None else out[:2]
    if kind is OpKind.JoinReduce:
        # Only an explicitly stacked partials buffer may lose its first axis.
        # When its prefix also looks like [B,M], the layout is ambiguous.
        if len(shapes) == 1:
            stack = shapes[0]
            require(len(node.outputs) == 1 and len(rows) == 2 and out[:2] == rows
                    and (stack is None or stack[1:] == out and stack[:2] != rows),
                    "invalid stacked join shape")
        else:
            require(len(node.outputs) == 1 and len(rows) == 2 and out[:2] == rows
                    and all(shape is None or shape == out for shape in shapes),
                    "join operands must preserve batch and verification rows")
        return
    if kind in (OpKind.RMSNorm, OpKind.GatedLowRankMix):
        require(len(shapes) == len(node.inputs)
                and all(shape == out or static and shape is None for shape in shapes),
                f"{kind.value} input and output shapes differ")
    if kind is OpKind.RMSNorm:
        require(len(shapes) == 1 + (attrs.get("gate") == "sigmoid"), "invalid RMSNorm gate arity")
        require(not attrs.get("rot128") or out and out[-1] % 128 == 0,
                "RMSNorm rotation requires complete 128-channel blocks")
    if kind is OpKind.GQAAttention and attrs.get("o_gate"):
        gate = 4 + 2 * int(attrs.get("tree", False)) + int(attrs.get("rel", False)) + int(attrs.get("sinks", False))
        require(len(shapes) == gate + 1 and shapes[0] in (None, out) and shapes[gate] in (None, out),
                "attention output gate must match query shape")
    if kind is OpKind.StochasticSelect:
        draws = attrs["mode"] != "greedy" and attrs["temperature"] > 0
        operands = len(shapes) - int(draws)
        require(operands in (1, 2) and ("rng" not in node.inputs[:operands])
                and (not draws or node.inputs[-1] == "rng"), "invalid selection operands or missing explicit rng")
        require(len(node.outputs) == 1 and out == rows and _dtype(node.outputs[0]) == "i32"
                and all(s is None or len(s) == 3 for s in shapes[:operands]), "invalid selection rows")
        if operands == 2 and None not in shapes[:2]:
            require(shapes[0] == shapes[1], "shortlist IDs must match logits")
        if draws and shapes[-1] is not None:
            require(shapes[-1] in (rows, rows + (1,)) if attrs["mode"] == "top_p"
                    else shapes[-1] == shapes[0], "invalid uniform draw shape")
    # The single-vector matrix API takes external [1,D] arrays. A computed
    # [1,1] row score is never an implicit feature vector.
    matrix = (kind is OpKind.Linear and spec is not None and rows == (1, 1)
              and node.inputs[0] in _FEATURE_INPUTS
              and len(out) == 2 and out[0] == 1)
    prefix = (1,) if matrix else rows
    # Tree controls are exempt only in their own operand positions. Optional
    # attention features follow the tree operands and still need row checks.
    start = _TREE_OPERANDS.get(kind)
    if kind is OpKind.CausalConv:
        start = 1 + int(attrs.get("dynamic_taps", False))
    controls = ("position", "ancestors", "active_M") if kind in _POSITION_OPS else ("ancestors", "active_M")
    for i, (name, shape) in enumerate(zip(node.inputs, shapes)):
        if start is not None and start <= i < start + len(controls) and name == controls[i - start]:
            continue
        if i and kind is OpKind.StochasticSelect and name == "rng":
            continue
        require(name in _FEATURE_INPUTS or name not in _INPUTS, "invalid external feature input")
        if shape is not None and (len(shape) <= len(prefix) or shape[:len(prefix)] != prefix):
            raise VerificationError(f"{kind.value} requires a feature axis distinct from batch and verification rows")

    if kind is OpKind.ElementwiseAct or (kind is OpKind.RowReduce and attrs["monoid"] == "dot"):
        require(len(node.outputs) == 1, "row arithmetic requires one output")
        verify_row_shapes(kind, attrs, shapes, out)
    for i, tensor in enumerate(node.outputs):
        scalar = (kind is OpKind.StochasticSelect or kind is OpKind.RMSNorm and i == 1
                  or kind is OpKind.RowReduce and attrs["monoid"] != "softmax")
        if tensor.shape[:len(prefix)] != prefix or not scalar and len(tensor.shape) <= len(prefix):
            raise VerificationError(f"{kind.value} must preserve batch and verification rows")
        if kind is OpKind.Linear and shapes[0] is not None:
            require(tensor.shape[:-1] == shapes[0][:-1], "Linear must preserve all row axes")

    # Shortlist selection uses explicit token IDs, so only its gather reads
    # full-vocabulary logits. An unrelated argmax may reduce hidden features.
    if spec is None or shapes[0] is None:
        return
    dense = (kind is OpKind.ShortlistGather or
             kind is OpKind.StochasticSelect and (len(node.inputs) == 1 or node.inputs[1] == "rng") or
             kind is OpKind.RowReduce and attrs["monoid"] == "argmax_pair" and spec.post_ops
             and spec.post_ops[-1].op is OpKind.TreeVerifyCommit
             and spec.post_ops[-1].inputs[:1] == (node.outputs[0].name,))
    if dense:
        require(shapes[0] == rows + (spec.vocab,), "logits width must match model vocabulary")


def _linear(node, attrs, weights, vocab):
    segments = attrs["segments"]
    require(len(node.inputs) == 1 and len(node.outputs) in (1, len(segments)) and node.weights,
            "invalid Linear arity")
    args = tuple(weights[name] for name in node.weights)
    # The byte-feature readout carries an auxiliary projection after its bias.
    if attrs["bias"] and len(args) == 3 and args[0].repack_role == "lm_head" and len(args[1].shape) == 1:
        require(args[-1].shape == (args[0].shape[-1], 128) and args[-1].codec == attrs["codec"],
                "invalid Linear byte-feature projection")
        args = args[:-1]
    if attrs["bias"]:
        require(args[-1].shape == (sum(segments),) and args[-1].codec in ("bf16", "fp16", "f32"),
                "invalid Linear bias")
        args = args[:-1]
    require(args and all(len(w.shape) == 2 and w.codec == attrs["codec"]
                         and w.shape[-1] == args[0].shape[-1] for w in args),
            "invalid Linear matrix or codec")
    # Generic Linear uses the DSL affine layout. Raw BF16 metadata needs a
    # declared repack role so it cannot be interpreted as IEEE half.
    if attrs["codec"] == "q4_g64":
        require(all(w.repack_role != "none" or w.scale_dtype not in ("bf16", "bfloat16")
                    for w in args), "BF16 Q4 Linear requires an explicit repack role")
    require(tuple(w.shape[0] for w in args) in ((sum(segments),), segments),
            "Linear matrices must cover the declared segments")
    widths = tuple(t.shape[-1] for t in node.outputs)
    require(widths == segments or len(widths) == 1 and widths[0] % sum(segments) == 0,
            "invalid Linear output segments")
    if args[0].repack_role == "lm_head":
        require(widths == (vocab,), "language head logits width must match model vocabulary")


def _hybrid_input_widths(kind, p):
    if kind is OpKind.GatedDeltaNet:
        h = p["H_v"]
        return 2 * p["H_k"] * p["D_k"] + h * p["D_v"], h, h
    if kind is OpKind.SparseIndexerAttention:
        q, kv, i = p["H"] * p["HD"], p["KV"] * p["HD"], p["index_dim"]
        return q * (1 + p["o_gate"]), kv, kv, i * p["index_heads"], i
    c, d = p["C"], p["d"]
    return {"init": (d,), "read": (c * d,), "inject": (c * d, d, c), "final": (c * d,)}[p["mode"]]


def _hybrid_shapes(node, p, spec, weights, slots, sources):
    """Verify dimensions that determine the per-row footprint and access domains."""
    rows = spec.max_batch, spec.max_verify_m
    args = tuple(weights[k] for k in node.weights)
    histories = tuple(slots[k] for k in node.state_reads)

    def widths(ins, outs, guards=()):
        require(len(node.inputs) == len(ins) + len(guards) and node.inputs[len(ins):] == guards
                and len(node.outputs) == len(outs), f"invalid {node.op.value} arity")
        for x, width in zip(node.inputs, ins):
            if x in sources:
                source = sources[x][1]
                require(source.shape == rows + (width,) and _dtype(source) in ("bf16", "fp16", "f32"),
                        f"invalid {node.op.value} input")
            else:
                require(x in ("x", "q", "k", "v", "features"), "invalid external feature input")
        require(all(t.shape == rows + (width,) for t, width in zip(node.outputs, outs)),
                f"invalid {node.op.value} output")

    if node.op is OpKind.GatedDeltaNet:
        h = p["H_v"]
        k, v = p["H_k"] * p["D_k"], h * p["D_v"]
        widths(_hybrid_input_widths(node.op, p), (v, k + v + h), ("ancestors", "active_M"))
        require(len(histories) == 1 and histories[0].kind == "delta_state"
                and histories[0].shape == (rows[0], h, p["D_v"], p["D_k"])
                and _dtype(histories[0]) == _dtype(node.outputs[1]) == "f32"
                and tuple(w.shape for w in args) == ((h,), (h,)), "invalid delta state or gates")
    elif node.op is OpKind.SparseIndexerAttention:
        d, i = p["HD"], p["index_dim"]
        q, kv = p["H"] * d, p["KV"] * d
        widths(_hybrid_input_widths(node.op, p),
               (q, kv, kv, i, i), ("position", "ancestors", "active_M"))
        require(tuple(w.shape for w in args) == ((d,), (d,), (i,), (i,))
                and tuple(s.kind for s in histories) == ("kv_linear", "index_blocks", "index_raw"),
                "invalid indexer scales or history order")
    elif node.op is OpKind.HyperConnection:
        c, d, r = p["C"], p["d"], p["rank"]
        wide = c * d
        outs, shapes = {
            "init": ((wide,), ()),
            "read": ((d, c), ((r, wide), (wide, r), (c, wide))),
            "inject": ((wide,), ()),
            "final": ((d,), ((r, wide), (wide, r))),
        }[p["mode"]]
        widths(_hybrid_input_widths(node.op, p), outs)
        require(tuple(w.shape for w in args) == shapes, "invalid hyper-connection weights")


def _bindings(spec, commit, slots, sources):
    """Reconstruct write provenance from actual operands and history consumers."""
    visits = {op.op_id: v.visit_id for v in spec.visits for op in v.ops}
    readers = {}
    for op in spec.ops:
        for key in op.state_reads:
            readers.setdefault(key, []).append(op)
    rows = commit.outputs[0].shape
    if spec.schema_version == 2:
        require(set(commit.state_writes) == {k for k, s in slots.items()
                if s.lifetime == "episode" and s.kind != "rng"}, "missing episode commit binding")
    result = []
    start = 5
    for key in commit.state_writes:
        slot = slots[key]
        kind, shape, dtype = slot.kind, slot.shape, _dtype(slot)
        require(slot.lifetime == "episode" and shape[0] == rows[0], "invalid commit destination")
        count = 2 if kind in ("kv_ring", "kv_linear") else int(kind not in ("cursor", "sequence_length"))
        values = commit.inputs[start:start + count]
        start += count
        require(len(values) == count, "missing pending commit values")
        if count == 0:
            require(shape == (rows[0], 1) and dtype in ("i32", "i64"), "invalid length slot")
            producer = commit.op_id
        elif kind in ("ring_fifo", "token_hist"):
            require(len(shape) == 2 and dtype in ("i32", "i64"), "invalid token history")
            producer = "tokens"
            if values != ("tokens",):
                require(values[0] in sources, "missing token producer")
                node, t = sources[values[0]]
                require(t.shape == rows and _dtype(t) in ("i32", "i64"), "invalid token tensor")
                producer = node.op_id
        else:
            require(all(v in sources for v in values), f"missing pending SSA producer for {key}")
            node, t = sources[values[0]]
            producer = node.op_id
            require(t.shape[:2] == rows and len(t.shape) >= 3, "pending commit row mismatch")
            if kind == "recurrent":
                require(len(shape) >= 2 and dtype == _dtype(t)
                        and t.shape[2:] in (shape[1:], (prod(shape[1:]),)),
                        "invalid recurrent pending tensor")
            else:
                require(len(readers.get(key, ())) == 1, "missing or ambiguous commit history reader")
                reader, = readers[key]
                require(visits.get(producer) == visits.get(reader.op_id), "cross-visit commit producer")
                p = dict(reader.attrs)
                if count == 2:
                    codec = dict(node.attrs)
                    window = p.get("window")
                    context = min(spec.max_len, window or spec.max_len)
                    require(node.op is OpKind.KVQuantCommit and tuple(o.name for o in node.outputs) == values
                            and codec["codec"] == dtype == p["kv_codec"] and len(node.inputs) == 5
                            and node.inputs[2:] == ("position", "ancestors", "active_M")
                            and len(shape) == 5 and shape[1] == 2 and shape[3:] == (p["KV"], p["HD"])
                            and (context <= shape[2] <= spec.max_len if kind == "kv_ring"
                                 else shape[2] == spec.max_len)
                            and codec["ring_cap"] == (shape[2] if kind == "kv_ring" else 0)
                            and all(_dtype(o) == dtype and o.shape == rows + (prod(shape[3:]),)
                                    for o in node.outputs), "invalid pending KV pair or codec")
                    require(all(x in ("k", "v") or x in sources and sources[x][1].shape == t.shape
                                and _dtype(sources[x][1]) in ("bf16", "fp16", "f32")
                                for x in node.inputs[:2]), "invalid KV quantization input")
                    require((reader.op is OpKind.GQAAttention and reader.inputs[1:3] == values)
                            or (reader.op is OpKind.SparseIndexerAttention and node.inputs[:2] ==
                                tuple(o.name for o in reader.outputs[1:3])), "wrong KV producer")
                elif kind == "conv_hist":
                    require(reader.op is OpKind.CausalConv and reader.inputs[:1] == values
                            and shape == (rows[0], (p["taps"] - 1) * p.get("dilation", 1), t.shape[-1])
                            and len(t.shape) == 3 and dtype in ("bf16", "fp16", "f32") and (_dtype(t) == dtype or
                            (spec.schema_version == 1 and _dtype(t) == "bf16" and dtype == "f32")),
                            "invalid unconvolved history input")
                elif kind == "delta_state":
                    require(reader is node and node.op is OpKind.GatedDeltaNet and t is node.outputs[1]
                            and dtype == _dtype(t) == "f32"
                            and shape == (rows[0], p["H_v"], p["D_v"], p["D_k"])
                            and t.shape[2:] == (p["H_k"] * p["D_k"] + p["H_v"] * (p["D_v"] + 1),),
                            "invalid delta journal")
                elif kind in ("index_blocks", "index_raw"):
                    block = kind == "index_blocks"
                    require(reader is node and node.op is OpKind.SparseIndexerAttention
                            and t is node.outputs[3 if block else 4] and dtype == _dtype(t) == "bf16"
                            and t.shape[2:] == (p["index_dim"],), "invalid indexer pending tensor")
                    size = p["block_size"]
                    cap = (spec.max_len + size - 1) // size if block else size - 1
                    require(shape == (rows[0], cap, p["index_dim"]), "invalid index history")
                else:
                    raise VerificationError("unsupported commit destination")
        result.append(CommitBinding(key, slot.commit_rule, values, producer))
    require(start == len(commit.inputs), "unbound pending commit values")
    return tuple(result)


_default_registry = None


def _register_default_registry(registry):
    """Bound once by the package root after the built-in model builders load."""
    global _default_registry
    if _default_registry is not None and _default_registry is not registry:
        raise RuntimeError("A default model registry is already bound")
    _default_registry = registry


def _verify(spec, registry, policy, *, _snapshot=None):
    require(type(spec) is ModelSpec and type(spec.name) is str and spec.name and type(spec.schema_version) is int
            and spec.schema_version in (1, 2) and all(map(_positive, (spec.max_batch, spec.max_len,
            spec.max_verify_m, spec.d_model, spec.vocab))) and spec.max_verify_m <= 8, "invalid model bounds")
    schemas = {}
    _check_pure_descriptor(spec, _snapshot=_snapshot, _schemas=schemas)
    require(spec.eos_token_id is None or (type(spec.eos_token_id) is int
            and 0 <= spec.eos_token_id < spec.vocab), "invalid EOS token")
    require(type(spec.contract) in (PrefixInvariant, CanonicalTarget, DraftKLNeutral), "unknown prefix contract")
    spec.contract.validate()
    require(type(spec.commit_bindings) is tuple and type(spec.weight_packs) is tuple
            and type(spec.state_slots) is tuple and type(spec.pre_ops) is tuple
            and type(spec.visits) is tuple and type(spec.post_ops) is tuple,
            "model descriptors must be immutable tuples")
    scopes, owners, reserved, weights = _weights(spec.weight_packs)
    slots, allocations = _slots(spec.state_slots, reserved)
    ids = set()
    for visit in spec.visits:
        require(type(visit) is LayerVisit and type(visit.visit_id) is int and visit.visit_id >= 0
                and visit.visit_id not in ids and type(visit.ops) is tuple, "invalid or duplicate visit")
        ids.add(visit.visit_id)
    defined, op_ids = set(_INPUTS) - allocations - reserved, set()
    sources = {}
    bindings = ()
    histories = set()
    attr_cache = {}
    weight_names, slot_names = owners.keys(), slots.keys()
    for node in spec.ops:
        require(type(node) is OpNode and type(node.op_id) is str and _valid_name(node.op_id)
                and node.op_id not in op_ids,
                "unknown or duplicate operation")
        op_ids.add(node.op_id)
        require(_names(node.inputs) and _names(node.weights)
                and _names(node.state_reads) and _names(node.state_writes)
                and type(node.outputs) is tuple, "invalid operation bindings")
        attrs = _node_attributes(node, spec, attr_cache)
        for x in node.inputs:
            if x not in defined:
                raise VerificationError("undefined input or SSA dominance failure")
        if node.weights:
            for w in node.weights:
                if w not in weight_names:
                    raise VerificationError("undeclared weight")
        if node.state_reads or node.state_writes:
            for sw in node.state_writes:
                if sw in reserved:
                    raise VerificationError("write to read-only weight")
            for sr in node.state_reads:
                if sr not in slot_names:
                    raise VerificationError("undeclared state")
            for sw in node.state_writes:
                if sw not in slot_names:
                    raise VerificationError("undeclared state")
            if len(node.state_writes) > 1 and len(set(node.state_writes)) != len(node.state_writes):
                raise VerificationError("duplicate state writes")
        if node.op is OpKind.Linear:
            _linear(node, attrs, weights, spec.vocab)
        if node.op in _FEATURE_OPS:
            shapes = tuple(sources[x][1].shape if x in sources else None for x in node.inputs)
            verify_feature_axes(node, attrs, shapes, spec, static=True)
            if node.op is OpKind.StochasticSelect and len(node.inputs) > 1 and node.inputs[1] in sources:
                require(_dtype(sources[node.inputs[1]][1]) in ("i32", "i64"), "expected integer shortlist IDs")
            if node.op is OpKind.JoinReduce and len(node.inputs) == 1:
                source = sources.get(node.inputs[0])
                require(source is not None and source[0].op is OpKind.RegionEpoch,
                        "invalid stacked join shape or producer")
                require(all(x not in sources for x in source[0].inputs),
                        "stacked layout forwarding is unsupported")
        if node.op is OpKind.CustomOp:
            attr_cache.clear()
            schemas[_NEEDS_HASH] = None  # Hooks may change the graph.
            name = attrs["op_type"]
            require(policy.allowed_custom_ops is None or name in policy.allowed_custom_ops,
                    f"CustomOp {name!r} excluded by isolation policy")
            catalog = _default_registry if registry is None else registry
            require(catalog is not None, f"Unregistered CustomOp {name!r}")
            ext = catalog.get_custom_op(name)
            require(not node.state_reads and not node.state_writes,
                    "CustomOp kernels must be pure and pass state through explicit tensors")
            for hook in (ext.schema, ext.verify):
                if hook is not None:
                    try:
                        verdict = hook(node, spec)
                    except Exception as exc:
                        raise VerificationError(f"CustomOp {name!r}: {exc}") from exc
                    require(verdict is None or verdict is True, f"CustomOp {name!r} rejected")
        if node.op in _HYBRID_OPS:
            _hybrid_shapes(node, attrs, spec, weights, slots, sources)
        if node.op in _HISTORY_OPS and node.state_reads:
            if node.op is OpKind.GQAAttention:
                require(len(node.state_reads) == 1 and slots[node.state_reads[0]].kind in ("kv_ring", "kv_linear"),
                        "invalid attention KV history")
            require(all(slots[k].lifetime == "episode" for k in node.state_reads),
                    "attention and delta histories require episode storage")
            histories.update(node.state_reads)
        if node.op is OpKind.TreeVerifyCommit:
            require(spec.post_ops and node is spec.post_ops[-1], "commit must terminate the graph")
            require(len(node.outputs) == 1, "TreeVerifyCommit must produce exactly one output")
            out0 = node.outputs[0]
            require(out0.dtype in ("i32", "int32") and len(out0.shape) == 2
                    and out0.shape[0] <= spec.max_batch and out0.shape[1] <= spec.max_verify_m,
                    "invalid TreeVerifyCommit output shape or dtype")
            require(node.inputs[0] in sources, "TreeVerifyCommit requires selected ids from an SSA producer")
            selected = sources[node.inputs[0]][1]
            require(selected.shape == out0.shape and _dtype(selected) == "i32",
                    "TreeVerifyCommit output shape must match selected ids")
            bindings = _bindings(spec, node, slots, sources)
        for key in node.state_writes:
            require(slots[key].lifetime == "round_temp" or node.op is OpKind.TreeVerifyCommit,
                    "committed state write before TreeVerifyCommit")
        for out in node.outputs:
            require(type(out) is TensorSpec and type(out.name) is str and _valid_name(out.name)
                    and out.dtype in _DTYPES
                    and _shape(out.shape) and _shape(out.strides) and len(out.strides) == len(out.shape)
                    and nonoverlapping_strides(out.shape, out.strides)
                    and out.layout in ("row_major", "col_panel64")
                    and out.space in ("device", "constant", "register", "threadgroup"),
                    "invalid tensor descriptor")
            if out.name == "logits":
                require(out.shape[-1] == spec.vocab, "logits width must match model vocabulary")
            require(out.name not in defined and out.name not in reserved and out.name not in allocations,
                    "SSA output redefinition or state/weight alias")
            defined.add(out.name)
            sources[out.name] = (node, out)
        if node.op is OpKind.RMSNorm:
            require(len(node.outputs) in (1, 2) and len(node.inputs) == 1 + (attrs["gate"] == "sigmoid")
                    and len(node.weights) <= 1, "invalid RMSNorm arity")
            out0 = node.outputs[0]
            dim = attrs["dim"]
            if attrs["per_head"]:
                require(out0.shape[-1] % dim == 0, "RMSNorm per_head dim crosses feature boundary")
            else:
                require(out0.shape[-1] == dim, "RMSNorm dim crosses row boundary")
            if spec.max_verify_m > 1:
                require(len(out0.shape) >= 3 and out0.shape[0] <= spec.max_batch
                        and out0.shape[1] <= spec.max_verify_m,
                        "RMSNorm requires distinct (batch, verify_row, ..., feature) axes")
            group = attrs["group_size"] or dim
            require(out0.shape[-1] % group == 0 and all(weights[w].shape in ((group,), (out0.shape[-1],))
                    for w in node.weights), "invalid RMSNorm group or weight")
            if len(node.outputs) == 2:
                require(attrs["defer_peak"] is True and node.outputs[1].shape == out0.shape[:-1],
                        "invalid RMSNorm deferred peak output")
    for visit in spec.visits:
        _visit(visit, scopes, owners, slots)
    require(histories <= {b.slot for b in bindings}, "missing attention or delta history commit")
    require(not spec.commit_bindings or spec.commit_bindings == bindings, "invalid commit bindings")
    # In a tree of built-in leaves, tuples and these exact classes every
    # subtree is hashable by induction. Preserve actual hash errors otherwise.
    if (not _standard_hashes() or _NEEDS_HASH in schemas
            or any(_MODEL_FIELDS.get(cls) != layout[0] for cls, layout in schemas.items())):
        hash(spec)
    return bindings


_logical_verification = ContextVar("logical_verification", default=None)


class _DescriptorSnapshot:
    """Guard even against bypassing frozen records via object.__setattr__."""

    def __init__(self):
        self.fields = []
        self.dictionaries = []
        self.schemas = {}

    def same_schemas(self):
        # A class can be patched even if all instance identities still match.
        try:
            return _standard_hashes() and all(_descriptor_schema(obj) == schema
                                              for obj, schema in self.schemas.values())
        except (AttributeError, TypeError, ValueError):
            return False  # Replay the verifier in its normal diagnostic order.

    def unchanged(self):
        # Tuple contents and primitive leaves are immutable. Comparing field
        # identities catches even equal-looking substitutions such as 1 -> True.
        records = iter(self.fields)
        for obj, getter, values in zip(records, records, records, strict=True):
            for current, previous in zip(getter(obj), values, strict=True):
                if current is not previous:
                    return False
        for obj, items in self.dictionaries:
            current = vars(obj)
            if len(current) != len(items) or any(current[k] is not v for k, v in items):
                return False
        return True


def _verification_scope(compile_fn):
    """Share one successful logical proof through nested synchronous lowering calls."""
    @wraps(compile_fn)
    def scoped(*args, **kwargs):
        if _logical_verification.get():
            return compile_fn(*args, **kwargs)
        # Emptying the holder also expires any copied context.
        facts = [{}]
        token = _logical_verification.set(facts)
        try:
            return compile_fn(*args, **kwargs)
        finally:
            facts.clear()
            _logical_verification.reset(token)
    return scoped


def derive_commit_bindings(spec: ModelSpec, *, registry=None, policy=None) -> tuple[CommitBinding, ...]:
    """Validate the graph and derive the canonical binding for each committed slot."""
    try:
        policy = StaticIsolationPolicy() if policy is None else policy
        require(type(policy) is StaticIsolationPolicy, "invalid isolation policy")
        facts = _logical_verification.get()
        if not facts:
            return _verify(spec, registry, policy)
        # Only a successfully verified, recursively frozen graph can enter
        # the cache. Retain both objects, so identities cannot be recycled.
        # ModelRegistry updates return new registries. Arbitrary custom hooks
        # may also depend on mutable state and must always run independently.
        catalog = _default_registry if registry is None else registry
        key = (id(spec), id(catalog), policy.allowed_custom_ops)
        cache = facts[0]
        if key in cache:
            _, _, snapshot, bindings = cache[key]
            if snapshot.unchanged() and snapshot.same_schemas():
                return bindings
            del cache[key]
        snapshot = _DescriptorSnapshot()
        bindings = _verify(spec, registry, policy, _snapshot=snapshot)
        if not any(op.op is OpKind.CustomOp for op in spec.ops):
            _check_pure_descriptor(bindings, _snapshot=snapshot)
            cache[key] = (spec, catalog, snapshot, bindings)
        return bindings
    except VerificationError:
        raise
    except (AttributeError, TypeError, ValueError, KeyError, IndexError, OverflowError) as exc:
        raise VerificationError(f"invalid logical model: {exc}") from exc


def verify_model_spec(spec: ModelSpec, *, registry=None, policy=None) -> None:
    """Reject malformed records even when assembled without the model builders."""
    derive_commit_bindings(spec, registry=registry, policy=policy)


def _logical_allocations(spec):
    for slot in spec.state_slots:
        yield Allocation(slot.name, "device", slot.nbytes, 64, slot.lifetime, True, slot.alias_group)
    for op in spec.ops:
        if op.op is OpKind.GatedDeltaNet:
            journal = op.outputs[1]
            yield Allocation(journal.name, "device", 4 * prod(journal.shape), 64, "round_temp", True)


def _coverage(spans, required):
    """Check unions of half-open spans, including split and overlapping wipes."""
    complete, partial = set(), {}
    for span in spans:
        require(type(span) is WipeSpan and _name(span.allocation) and span.allocation in required
                and type(span.start) is int and type(span.stop) is int
                and 0 <= span.start < span.stop <= required[span.allocation], "invalid wipe span")
        if span.start == 0 and span.stop == required[span.allocation]:
            complete.add(span.allocation)
        else:
            partial.setdefault(span.allocation, []).append((span.start, span.stop))
    for name, size in required.items():
        if name in complete:
            continue
        covered = 0
        for start, stop in sorted(partial.get(name, ())):
            if start > covered:
                raise VerificationError(f"wipe gap in {name}")
            covered = max(covered, stop)
        if covered != size:
            raise VerificationError(f"incomplete wipe for {name}")


def _check_storage(spec, storage, bindings):
    require(type(storage) is EpisodeStoragePlan, "invalid episode storage descriptor")
    _check_pure_descriptor(storage)
    require(all(type(getattr(storage, f.name)) is tuple for f in fields(storage))
            and storage.commit_bindings == bindings, "invalid storage commit bindings")
    reserved = {k for pack in spec.weight_packs for w in pack.weights for k in (w.name, w.alias_group) if k}
    allocations, groups, episode, scratch = {}, {}, {}, {}
    for a in storage.allocations:
        require(type(a) is Allocation and _name(a.name) and a.name not in allocations
                and a.space in ("device", "host_ram") and _positive(a.nbytes)
                and _positive(a.alignment) and (a.alignment & (a.alignment - 1)) == 0
                and a.lifetime in ("episode", "round_temp", "static") and type(a.writable) is bool
                and a.writable == (a.lifetime != "static")
                and (a.alias_group == "" or _name(a.alias_group)), "invalid or duplicate allocation")
        allocations[a.name] = a
        for key in (a.name, a.alias_group or a.name):
            require(not a.writable or key not in reserved, "writable allocation aliases a read-only weight")
            owner = a.space, a.lifetime
            require(groups.setdefault(key, owner) == owner, "alias crosses lifetime or memory space")
        if a.writable:
            episode[a.name] = a.nbytes
            if a.lifetime == "round_temp":
                scratch[a.name] = a.nbytes
    for logical in _logical_allocations(spec):
        actual = allocations.get(logical.name)
        require(actual is not None and actual.space == logical.space and actual.nbytes >= logical.nbytes
                and actual.lifetime == logical.lifetime and actual.alias_group == logical.alias_group,
                f"missing or incompatible allocation for {logical.name}")
    _coverage(storage.round_wipe, scratch)
    _coverage(storage.episode_wipe, episode)


def build_episode_storage_plan(spec: ModelSpec, *, extra_allocations=(), host_staging_bytes=0, registry=None):
    """Include all logical state, rank-one journals and declared runtime scratch."""
    bindings = derive_commit_bindings(spec, registry=registry)
    require(type(host_staging_bytes) is int and host_staging_bytes >= 0, "invalid host staging size")
    allocations = (*_logical_allocations(spec), *extra_allocations)
    if host_staging_bytes:
        allocations += (Allocation("host_staging", "host_ram", host_staging_bytes, 64, "round_temp", True),)
    require(all(type(a) is Allocation for a in allocations), "invalid storage allocation")
    scratch = tuple(WipeSpan(a.name, 0, a.nbytes) for a in allocations if a.lifetime == "round_temp")
    episode = tuple(WipeSpan(a.name, 0, a.nbytes) for a in allocations if a.writable)
    plan = EpisodeStoragePlan(allocations, scratch, episode, bindings)
    _check_storage(spec, plan, bindings)
    return plan


def verify_episode_storage_plan(spec: ModelSpec, storage: EpisodeStoragePlan, *, registry=None) -> None:
    """Validate every writable allocation at its own boundary and at teardown."""
    _check_storage(spec, storage, derive_commit_bindings(spec, registry=registry))


def verify_speculative_pair(pair: SpeculativePair) -> None:
    require(type(pair) is SpeculativePair, "invalid speculative pair")
    _check_pure_descriptor(pair)
    target, draft = pair.target, pair.draft
    bindings = derive_commit_bindings(target)
    verify_model_spec(draft)
    require(type(target.contract) is CanonicalTarget and type(draft.contract) is DraftKLNeutral,
            "invalid target or draft contract")
    require(target.vocab == draft.vocab and target.max_batch == draft.max_batch
            and target.max_len == draft.max_len and _positive(pair.max_draft_tokens)
            and pair.max_draft_tokens < target.max_verify_m, "incompatible speculative bounds")
    require(_name(pair.target_hidden) and _name(pair.draft_hidden), "invalid hidden binding")
    hidden = next((t for op in target.ops for t in op.outputs if t.name == pair.target_hidden), None)
    consumers = [op for op in draft.ops if pair.draft_hidden in op.inputs]
    require(hidden is not None and len(hidden.shape) >= 3 and _dtype(hidden) in ("bf16", "f32", "fp16")
            and pair.draft_hidden == "features" and consumers
            and all(op.outputs[0].shape[2:] == hidden.shape[2:] for op in consumers if op.op is OpKind.RMSNorm),
            "invalid target hidden output or draft input")
    recurrent = {s.name for s in target.state_slots if s.kind == "recurrent"}
    if recurrent:
        require(any(b.slot in recurrent and b.values == (pair.target_hidden,) for b in bindings),
                "target hidden must be the committed feature tensor")
    require(type(pair.shared_weights) is tuple and pair.shared_weights
            and all(_names(link) and len(link) == 2 for link in pair.shared_weights)
            and all(len(set(names)) == len(names) for names in zip(*pair.shared_weights)),
            "invalid shared weight bindings")
    left, right = ({w.name: w for p in graph.weight_packs for w in p.weights} for graph in (target, draft))
    for a, b in pair.shared_weights:
        require(a in left and b in right and left[a].shape == right[b].shape
                and left[a].codec == right[b].codec and left[a].scale_dtype == right[b].scale_dtype
                and left[a].placement == right[b].placement and left[a].repack_role == right[b].repack_role,
                "incompatible shared weights")


def _record(value, names):
    """Check the physical descriptor protocol without an upward import."""
    cls = type(value)
    return (is_dataclass(value) and not isinstance(value, type) and value.__dataclass_params__.frozen
            and cls.__module__ in _ALLOWED_DESCRIPTOR_MODULES
            and tuple(f.name for f in fields(value)) == names and not hasattr(value, "__dict__")
            and _mro_slots(cls) <= set(names))


def _metadata(spec, plan, manifest):
    require(_record(plan, ("model", "choices", "windows", "counters", "wipe_manifest", "persistent_handles")),
            "unknown physical plan fields or external handles")
    _check_pure_descriptor(plan)
    require(type(plan.model) is ModelSpec and plan.model == spec, "physical plan model mismatch")
    require(type(plan.persistent_handles) is tuple and not plan.persistent_handles, "persistent handles forbidden")
    wipe = plan.wipe_manifest
    require(type(wipe) is tuple and all(type(item) is tuple and len(item) == 3
            and type(item[0]) is str and type(item[1]) is int and type(item[2]) is int for item in wipe)
            and sorted(wipe) == sorted(manifest), "incomplete or invalid episode wipe manifest")
    require(type(plan.choices) is tuple and len(plan.choices) == len(spec.ops), "invalid schedule count")
    schema = fields(Schedule)
    for choice in plan.choices:
        require(type(choice) is Schedule and len(vars(choice)) == len(schema)
                and all(type(getattr(choice, f.name)) is f.type for f in schema), "invalid schedule metadata")
    require(type(plan.windows) is tuple and all(_record(w, ("op_ids", "concurrent"))
            and _names(w.op_ids) and w.op_ids and type(w.concurrent) is bool
            and w.concurrent == (len(w.op_ids) > 1) for w in plan.windows), "invalid encoder windows")
    declared = {name: group for visit in spec.visits for group in visit.sibling_epochs for name in group}
    completed = set()
    results = {t.name for op in spec.ops for t in op.outputs}
    nodes = {op.op_id: op for op in spec.ops}
    available = set()
    windows = iter(plan.windows)
    for node in spec.ops:
        if node.op_id in completed:
            continue
        window = next(windows, None)
        group = declared.get(node.op_id, (node.op_id,))
        require(window is not None and window.op_ids == group, "unauthorized or reordered encoder window")
        require(all(results.intersection(nodes[name].inputs) <= available for name in group),
                "epoch violates dominance")
        available.update(t.name for name in group for t in nodes[name].outputs)
        completed.update(group)
    require(next(windows, None) is None, "unexpected encoder window")
    names = ("slab_id", "base_word", "slots", "stride")
    require(type(plan.counters) is tuple and all(_record(c, names)
            and all(type(getattr(c, name)) is int for name in names)
            and c.slab_id >= 0 and c.base_word >= 0 and c.slots > 0 and c.stride > 0
            for c in plan.counters),
            "invalid counter metadata")
    spans = sorted((c.slab_id, c.base_word, c.base_word + c.slots * c.stride) for c in plan.counters)
    for (slab, _, end), (next_slab, start, _) in zip(spans, spans[1:]):
        require(slab != next_slab or end <= start, "overlapping counter reservations")


def verify_static_isolation(spec: ModelSpec, plan=None, *, registry=None, policy=None) -> StaticIsolationProof:
    """Synthesize a canonical wipe manifest or check its physical realization.

    The proof covers logical slots. Runtime fences and the two-episode canary
    remain separate obligations of the device executor.
    """
    verify_model_spec(spec, registry=registry, policy=policy)
    manifest = tuple((s.name, 0, s.nbytes) for s in spec.state_slots if s.lifetime == "episode")
    if plan is not None:
        _metadata(spec, plan, manifest)
    return StaticIsolationProof(True, True, True, True, True, True, manifest,
                            sum(n for _, _, n in manifest),
                            sum(a.nbytes for a in _logical_allocations(spec) if a.lifetime == "round_temp"))


_WEIGHT_PLANES = {
    "q4_g64": (".words", ".scales", ".biases"),
    "w8a8": (".codes", ".scales"),
    "nvfp4": (".codes", ".scales", ".global_scale"),
    "mxfp8": (".codes", ".scales"),
}
_NATIVE_PACKS = {
    "qkvz": ("qkv.weight", "z.weight"),
    "ab": ("a.weight", "b.weight"),
    "qkv_idx": ("q_gate_proj.weight", "k_proj.weight", "v_proj.weight", "index_qk.weight"),
    "shared_gu": ("gate_proj.weight", "up_proj.weight"),
}


def _weight_plane_bytes(shape, codec, scale_dtype, *, scale_only=False):
    """Minimum payloads for independently stored planes in ABI order."""
    rows, width = prod(shape[:-1]), shape[-1]
    count = rows * width
    if codec == "w8a8":
        return ((rows + 63) // 64 * 64 * width, rows * 4)
    if codec == "q4_g64":
        groups = count // 64 * DTYPE_BYTES[scale_dtype]
        return (count // 2, groups) if scale_only else (count // 2, groups, groups)
    if codec == "nvfp4":
        return (count // 2, count // 16, shape[0] * 4)
    if codec == "mxfp8":
        return (count, count // 32)
    if codec == "w4a8":
        return (count // 2, count // 16)
    return (count * DTYPE_BYTES[codec],)


def _partition_sizes(plan, slots, weights):
    # Symbolic Metal tapes retain stratified spans only in their specialization
    # keys. Read just the closed span grammar, never evaluate a source key.
    sizes = {}
    if "$topology" not in slots:
        return sizes
    reads = {}
    for epoch in plan.epochs:
        for launch in epoch.ops:
            if hasattr(launch, "bindings"):
                reads.setdefault(launch.kernel_id, set()).update(
                    b.slot_id for b in launch.bindings if b.access is AccessMode.READ)
    for kernel in plan.kernels:
        if "StratifiedPartition(" not in kernel.source_key:
            continue
        signature, separator, _ = kernel.source_key.partition(", PrecisionContract(")
        require(separator and signature.startswith("((('") and re.fullmatch(r"stage_\d+", kernel.entry_name),
                "invalid stratified specialization")
        for name, axis, spans in re.findall(
                r"StratifiedPartition\(weight_name='([\w.]+)', axis='(rows|experts|visits)', "
                r"spans=\(([^)]*\)(?:, \([^)]*\))*,?)\)\)", signature):
            require(name in weights and name in slots
                    and slots[name].slot_id in reads.get(kernel.kernel_id, ()), "unbound partitioned weight")
            shape = weights[name].shape
            require(len(shape) >= (2 if axis == "rows" else 3), "invalid weight partition axis")
            dim = len(shape) - 2 if axis == "rows" else 0
            cursor = size = 0
            records = []
            for lo, hi, codec, dtype in re.findall(r"\((\d+), (\d+), '(\w+)', '(\w+)'\)", spans):
                require(int(lo) == cursor < int(hi) <= shape[dim] and codec in _CODECS | {"w4a8"},
                        "invalid weight partition")
                if codec in ("nvfp4", "mxfp8"):
                    block_scale_dtype(codec, dtype)
                else:
                    require(dtype in _DTYPES and (codec != "q4_g64" or dtype in _Q4_DTYPES),
                            "invalid weight partition")
                records.append((int(lo), int(hi), codec, dtype))
                part = (*shape[:dim], int(hi) - cursor, *shape[dim+1:])
                group = {"q4_g64": 64, "nvfp4": 16, "w4a8": 16, "mxfp8": 32}.get(codec, 1)
                require(part[-1] % group == 0, "invalid partition group")
                planes = _weight_plane_bytes(part, codec, dtype,
                                             scale_only=weights[name].repack_role == "scale_only")
                size += sum(planes[:2] if codec == "nvfp4" else planes)
                cursor = int(hi)
            entry = f"({shape}, StratifiedPartition(weight_name={name!r}, axis={axis!r}, spans={tuple(records)}))"
            require(entry in signature and cursor == shape[dim] and sizes.setdefault(name, size) == size,
                    "incomplete or inconsistent weight partition")
    return sizes


def _verify_weight_slots(plan, slots, mutable):
    """Bind logical weights to named read-only buffers, including native packed projections."""
    model = plan.physical.model
    weights = {w.name: w for pack in model.weight_packs for w in pack.weights}
    required = {name for name, w in weights.items() if not w.tied_to}
    require(mutable.keys().isdisjoint(weights), "writable model weight")
    used = set()
    partitions = _partition_sizes(plan, slots, weights)
    resolved = {}

    def present(name, sources):
        first = weights[sources[0]]
        codec = first.codec
        shape = (sum(weights[key].shape[0] for key in sources), *first.shape[1:])
        planes = tuple(name + suffix for suffix in _WEIGHT_PLANES.get(codec, ()))
        scale_only = codec == "q4_g64" and first.repack_role == "scale_only"
        if codec == "q4_g64":
            require(not scale_only or planes[2] not in slots, f"unexpected Q4 bias for {name}")
            require(name + ".codes" not in slots and name + ".global_scale" not in slots,
                    f"unexpected Q4 plane for {name}")
            if scale_only or (planes[2] not in slots and planes[0] in slots and planes[1] in slots):
                scale_only = True
                planes = planes[:2]
        sizes = _weight_plane_bytes(shape, codec, first.scale_dtype, scale_only=scale_only)
        if any(key in slots for key in planes):
            require(name not in slots and all(key in slots and key not in mutable for key in planes),
                    f"missing or writable weight plane for {name}")
        elif name in slots:
            require(name not in mutable, f"writable weight {name}")
            planes = (name,)
            if codec == "nvfp4":
                tail = 8 * prod(shape[:-1]) if shape[-1] % 256 == 128 else 0
                gains = len(shape) == 3 and first.repack_role in ("moe_nvfp4_gu", "moe_nvfp4_down")
                sizes = (*sizes[:2], tail, sizes[2] if gains else 0)
            sizes = (partitions.get(name, sum(sizes)),)
        else:
            return None
        require(not used.intersection(planes), f"duplicate weight allocation for {name}")
        require(all(slots[key].nbytes >= size for key, size in zip(planes, sizes, strict=True)),
                f"undersized weight allocation for {name}")
        for key in sources:
            resolved[key] = tuple(slots[plane].slot_id for plane in planes)
        used.update(planes)
        return slots[planes[0]]

    missing = {name for name in required if present(name, (name,)) is None}
    if isinstance(model.contract, DraftKLNeutral):
        for key in ("fc_embedding.weight", "fc_hidden.weight", "pre_fc_norm_embedding.weight",
                    "pre_fc_norm_hidden.weight"):
            if key in missing and present("mtp." + key, (key,)):
                missing.remove(key)
    # The certified layout concatenates these complete groups along axis zero.
    # Anonymous packs carry no source mapping in a physical plan.
    for pack in model.weight_packs:
        names = {w.name for w in pack.weights}
        if not missing.intersection(names):
            continue
        for prefix in {k.partition(".")[0] + "." for k in names}:
            bindings = {prefix + role: tuple(prefix + key for key in keys)
                        for role, keys in _NATIVE_PACKS.items()}
            for role, keys in bindings.items():
                if not all(k in names and k in missing for k in keys):
                    continue
                first = weights[keys[0]]
                plane = present(role, keys)
                if plane is None:
                    continue
                shape = (sum(weights[k].shape[0] for k in keys), *first.shape[1:])
                if plane.name == role + ".words":
                    shape = (*shape[:-1], shape[-1] // 8)
                require(plane.shape == shape and all(weights[k].shape[1:] == first.shape[1:]
                        and weights[k].codec == first.codec for k in keys), "invalid fused weight shape")
                missing.difference_update(keys)
    require(not missing, f"missing read-only model weights {sorted(missing)}")
    _verify_weight_reads(plan, slots, weights, resolved)


def _verify_weight_reads(plan, slots, weights, resolved):
    """Require real consumers of each weight, including the exact logical argument on symbolic tapes."""
    ops = {op.op_id: op for op in plan.physical.model.ops if op.weights}
    if not ops:
        return
    roots = {name: resolved[w.tied_to or name] for name, w in weights.items()}
    # Count tied uses by the underlying weight. Several different logical
    # projections can share a single read of a native concatenated plane.
    uses = Counter()
    for op in ops.values():
        uses.update({weights[name].tied_to or name for name in op.weights})
    required = Counter()
    for root, count in uses.items():
        for i in roots[root]:
            required[i] = max(required[i], count)
    launches = [op for epoch in plan.epochs for op in epoch.ops if hasattr(op, "bindings")]
    by_id = {s.slot_id: s for s in slots.values()}
    # A standalone native commit consumes only the verification journal.
    if ("qwen4_ctrl" in slots and "$topology" not in slots and launches
            and plan.physical.model.ops[-1].op is OpKind.TreeVerifyCommit):
        entries = {k.kernel_id: k.entry_name for k in plan.kernels}
        commit = {"q4_validate_commit", "check_committed_length", "selkie_validate_history",
                  "q4_delta_commit_30l", "q4_delta_conv_commit_30l", "q4_qsa_commit_10l",
                  "q4_misc_commit", *("commit_" + kind for kind in _RULES)}
        if (entries.get(launches[0].kernel_id) == "q4_validate_commit"
                and all(entries.get(op.kernel_id) in commit and op.bindings
                        and op.bindings[-1].slot_id == slots["qwen4_ctrl"].slot_id
                        and all(b.slot_id not in required for b in op.bindings) for op in launches)):
            return
    seen = Counter()
    topology = ("$topology",) if "$topology" in slots else ()
    controls = {"tokens", "ancestors", "position", "active_M"} if topology else set()
    # Split projections replace the logical launch ID with one label per
    # slice. Each slice still owns a distinct subset of the SSA outputs.
    projections = {slots[t.name].slot_id: op for op in ops.values()
                   if topology and op.op is OpKind.Linear and len(op.outputs) > 1
                   for t in op.outputs if t.name in slots}
    for launch in launches:
        reads = set()
        for binding in launch.bindings:
            i = binding.slot_id
            if i in required:
                require(binding.access is AccessMode.READ and binding.byte_offset == 0
                        and binding.nbytes in (0, by_id[i].nbytes), "invalid model weight read span")
                reads.add(i)
        seen.update(reads)
        op = ops.get(launch.kernel_id) or ops.get(launch.op_id)
        if op is None and projections:
            outputs = [b.slot_id for b in launch.bindings if b.access is AccessMode.WRITE]
            source = projections.get(outputs[0]) if outputs else None
            if (source and len(outputs) < len(source.outputs)
                    and all(projections.get(i) is source for i in outputs)):
                op = source
        if op is None:
            continue
        # The symbolic ABI coalesces the tree controls into the topology
        # input and deduplicates aliases in first-use order.
        inputs = dict.fromkeys((*topology, *(key for key in op.inputs if key not in controls)))
        planes = dict.fromkeys(i for key in op.weights for i in roots[key])
        args = {b.arg_index: b for b in launch.bindings}
        for index, i in enumerate(planes, len(inputs)):
            require(index in args and args[index].slot_id == i,
                    f"wrong weight binding for {op.op_id} argument {index}")
    require(required <= seen, "model weight missing from execution bindings")


def verify_execution_plan_static_isolation(plan, *, registry=None, policy=None) -> None:
    """Prove static wipe coverage without importing the execution layer."""
    require(_record(plan, ("bucket_m", "plan_digest", "physical", "slots", "rcb_slot",
                           "out_slot", "ltw_slab_slot", "epochs", "segments", "wipe_slots", "kernels",
                           "cache_policy")) and type(plan.cache_policy) is str and plan.cache_policy in
            ("default", "stream_cs", "stream_cs_nc", "stream_nt", "superpage_arena"),
            "unknown execution plan fields or external handles")
    _check_pure_descriptor(plan)
    require(type(plan.slots) is tuple, "expected immutable execution slots")
    slot_fields = ("slot_id", "name", "storage", "nbytes", "align", "dtype", "shape", "wipe_on_exit")
    ids, names, mutable = set(), set(), {}
    for slot in plan.slots:
        require(_record(slot, slot_fields) and type(slot.slot_id) is int and slot.slot_id >= 0
                and slot.slot_id not in ids and type(slot.name) is str and slot.name not in names
                and _positive(slot.nbytes), "invalid or duplicate execution slot")
        require(type(slot.dtype) is str and slot.dtype in _DTYPES and type(slot.shape) is tuple
                and all(map(_positive, slot.shape))
                and prod(slot.shape) * DTYPE_BYTES[slot.dtype] <= slot.nbytes,
                "invalid execution slot dtype, shape or byte capacity")
        ids.add(slot.slot_id)
        names.add(slot.name)
        storage = type(slot.storage)
        require(issubclass(storage, Enum) and storage.__module__ == "selkie.lower.execution_ir"
                and storage.__name__ == "StorageClass", "invalid slot storage class")
        writable = slot.storage is not storage.WEIGHT_RO
        require(slot.wipe_on_exit is writable, f"invalid wipe_on_exit for {slot.name}")
        if writable:
            mutable[slot.name] = slot
    require(type(plan.wipe_slots) is tuple and all(type(i) is int for i in plan.wipe_slots)
            and plan.wipe_slots == tuple(sorted(slot.slot_id for slot in mutable.values())),
            "wipe_slots must contain exactly the mutable slot IDs in sorted order")

    if plan.physical is not None:
        physical = plan.physical
        verify_static_isolation(getattr(physical, "model", None), physical, registry=registry, policy=policy)
        _verify_weight_slots(plan, {s.name: s for s in plan.slots}, mutable)
        for name, _, stop in physical.wipe_manifest:
            require(name in mutable and mutable[name].nbytes >= stop,
                    f"missing or undersized mutable slot for wipe manifest allocation {name}")
