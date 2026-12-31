"""Logical model descriptors and the original typed kernel vocabulary."""
from dataclasses import dataclass, field, replace
from enum import Enum
from hashlib import sha256
from marshal import dumps
from math import prod
import sys
from types import MappingProxyType
from typing import Literal, Mapping
import numpy as np
from ._schedule import Schedule
from .contracts import CanonicalTarget, OrderPolicy, PrefixInvariant, StructuralCertificate, require
from .ops import IntrinsicCall, OpKind


SCALE_ONLY_DTYPES = ("e8m0", "ue8m0")
DTYPE_BYTES = MappingProxyType({dtype: size for size, names in (
    (1, ("fp8", "fp8_e4m3fn", "i8", "u8", "int8", "uint8", "bool", *SCALE_ONLY_DTYPES)),
    (2, ("bf16", "bfloat16", "fp16", "float16", "i16", "int16", "uint16")),
    (4, ("f32", "float32", "i32", "u32", "int32", "uint32")),
    (8, ("float64", "i64", "u64", "int64", "uint64")),
) for dtype in names})


def block_scale_dtype(codec: str, scale_dtype: str) -> str:
    """Resolve fixed wire formats including legacy FP32 defaults and FP16 partition tags."""
    require(type(codec) is str and codec in ("nvfp4", "mxfp8"), "expected a block float codec")
    canonical = "fp8_e4m3fn" if codec == "nvfp4" else "ue8m0"
    require(type(scale_dtype) is str and (scale_dtype in (canonical, "float32", "f32", "float16", "fp16")
            or codec == "nvfp4" and scale_dtype == "e4m3fn"
            or codec == "mxfp8" and scale_dtype == "e8m0"), f"invalid {codec} scale dtype")
    return canonical


@dataclass(frozen=True)
class TensorSpec:
    name: str
    dtype: str
    shape: tuple
    strides: tuple = ()
    layout: str = "row_major"
    space: str = "auto"

    def __post_init__(self):
        shape = tuple(self.shape)
        object.__setattr__(self, "shape", shape)
        strides = tuple(self.strides) or tuple(prod(shape[i+1:]) for i in range(len(shape)))
        object.__setattr__(self, "strides", strides)
        if self.space == "auto":
            object.__setattr__(self, "space", "constant" if prod(shape) < 8 else "device")


@dataclass(frozen=True)
class Value:
    """scope is the path of dominating predicate names, outermost first."""
    name: str
    dtype: str = "float32"
    op: str = "const"
    args: tuple = ()
    scope: tuple = ()
    target: str = ""
    uniformity: str = "UniformTG"


@dataclass(frozen=True)
class SRAMTile:
    name: str
    size: int
    first: int
    last: int
    alignment: int = 16


@dataclass(frozen=True)
class QuantizedContract:
    codec: str
    route_mode: str = "none"
    split_k: int = 1
    epilogue_ops: tuple = ()


@dataclass(frozen=True)
class RowReduceTransform:
    emit_mask: tuple


@dataclass(frozen=True)
class CausalLagWindow:
    mode: str = "linear"
    taps: int = 4
    dynamic: bool = False
    epilogue: str = "sconv_res"


@dataclass(frozen=True)
class GroupedRouteSchedule:
    top_k: int = 8
    max_run_len: int = 4
    emit_leader_masks: bool = True


@dataclass(frozen=True)
class SegmentedGridUnion:
    segments: tuple
    bounds: tuple


@dataclass(frozen=True)
class LastTileWins:
    counter_slots: int
    expected_arrivals: int
    stride: int = 32


@dataclass(frozen=True, slots=True, eq=False)
class _Params(Mapping):
    """Small immutable kernel parameters with the legacy mapping interface."""
    pairs: tuple

    def __iter__(self):
        return (key for key, _ in self.pairs)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, key):
        for name, value in self.pairs:
            if name == key:
                return value
        raise KeyError(key)

    def __hash__(self):
        return hash(frozenset(self.pairs))

    def copy(self):
        return dict(self.pairs)


@dataclass(frozen=True)
class KernelSpec:
    name_prefix: str
    archetype: object
    inputs: tuple
    outputs: tuple
    params: Mapping = field(default_factory=dict)
    sram_tiles: tuple = ()
    ops: tuple = ()
    emit_mask: tuple = ()
    threads: int = 128
    tg_stride: int = 128
    est_vgprs: int = 32
    injected_shape_stride_meta: int = 0
    name: str = ""
    stage: int = 0
    ltw: LastTileWins | None = None

    def __post_init__(self):
        object.__setattr__(self, "params", _Params(tuple(dict(self.params).items())))
        for attr in ("inputs", "outputs", "ops", "sram_tiles", "emit_mask"):
            object.__setattr__(self, attr, tuple(getattr(self, attr)))


class MemSpace(Enum):
    DEVICE = "device"
    COHERENT_DEVICE = "coherent_device"
    THREADGROUP = "threadgroup"
    REGISTER = "register"
    TMEM = "tmem"


@dataclass(frozen=True, slots=True)
class Tcgen05Tile:
    """Dense NVFP4 instruction shape and kernel-local tensor memory allocation."""
    m: int
    n: int
    k: int
    cta_group: int
    scale_layout: Literal["per_128", "per_k"]
    tmem_cols: int

    def validate(self, arch: str) -> None:
        require(type(arch) is str and arch in ("sm100", "sm103"), "unsupported tcgen05 architecture")
        require(all(type(v) is int for v in (self.m, self.n, self.k, self.cta_group, self.tmem_cols))
                and self.cta_group in (1, 2) and self.m == 128 * self.cta_group
                and self.n in (128, 256) and self.k in (64, 96), "invalid tcgen05 tile")
        require(self.k != 96 or arch == "sm103", "tcgen05 K96 requires sm103")
        layout = "per_k" if self.k == 96 and self.n == 256 else "per_128"
        require(type(self.scale_layout) is str and self.scale_layout == layout,
                "invalid tcgen05 scale layout")
        require(self.tmem_cols in (32, 64, 128, 256, 512), "invalid TMEM allocation")


class AccessMode(Enum):
    READ = "read"
    WRITE = "write"
    ATOMIC_ADD = "atomic_add"


class Fence(Enum):
    TG = "threadgroup"
    DEVICE = "device"
    DEVICE_TG = "device_threadgroup"


@dataclass(frozen=True)
class BufferDecl:
    name: str
    dtype: str
    shape: tuple[int, ...]
    space: MemSpace
    access: AccessMode

    @property
    def count(self):
        return prod(self.shape)

    @property
    def nbytes(self):
        return self.count * np.dtype("uint16" if self.dtype == "bfloat16" else self.dtype).itemsize


@dataclass(frozen=True)
class IndexExpr:
    """Half-open range over a flattened tensor. Guards narrow data-dependent gathers."""
    start: int
    stop: int
    step: int = 1
    relation: str = "self"
    dynamic: bool = False
    guarded: bool = False


@dataclass(frozen=True)
class Load:
    buffer: str
    index: IndexExpr


@dataclass(frozen=True)
class Store:
    buffer: str
    index: IndexExpr


@dataclass(frozen=True)
class BoundedLoop:
    var: str
    extent: int
    body: tuple["Statement", ...]
    uniformity: str = "UniformTG"


@dataclass(frozen=True)
class Predicate:
    condition: str
    body: tuple["Statement", ...]
    uniformity: str = "UniformTG"


PUBLICATION = (Fence.DEVICE, IntrinsicCall("atomic_add_acq_rel", writes=("slab", "winner")), Fence.DEVICE_TG)


@dataclass(frozen=True)
class Join:
    """One producer set per domain. IDs are flattened threadgroup indices."""
    domain: tuple[int, ...]
    producers: tuple[tuple[int, ...], ...]
    counter_expr: IndexExpr
    arrival_count: int | tuple[int, ...]
    payload_buffers: tuple[str, ...]
    continuation_stmts: tuple["Statement", ...]
    publication: tuple = PUBLICATION


Statement = Load | Store | IntrinsicCall | BoundedLoop | Predicate | Fence | Join


@dataclass(frozen=True)
class TypedKernel:
    spec: KernelSpec
    schedule: Schedule
    buffers: tuple[BufferDecl, ...]
    body: tuple[Statement, ...]
    grid: tuple[int, int, int]  # threadgroups before conversion to the MLX thread grid
    est_vgprs: int = 56
    contract: PrefixInvariant = CanonicalTarget()


@dataclass(frozen=True)
class CheckedPlan:
    kernel: TypedKernel
    grid: tuple[int, int, int]
    threadgroup: tuple[int, int, int]
    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]
    sram: Mapping[str, int]
    scratch: tuple[BufferDecl, ...]
    certificate: StructuralCertificate

    @property
    def sram_bytes(self):
        return sum(self.sram.values())

    @property
    def contract(self):
        return self.certificate.contract


def kernel_recipe(spec, sched, *, grid, sram, body, est_vgprs=56, outputs=None, relations=None):
    """Bind a closed intrinsic sequence to its external ABI and access domains.

    Inputs are immutable except for the round-local atomic slab. Outputs have
    one logical owner per element. A split recipe supplies its own stores so
    the winner's writes are inside the Join continuation. The LM reducer may
    bind physical intermediate outputs in place of its public logical outputs.
    """
    relations = relations or {}
    outputs = spec.outputs if outputs is None else outputs
    threads = 32 * sched.simdgroups
    spec = replace(spec, threads=threads, tg_stride=threads)
    buffers, loads, stores = [], [], []
    for t in spec.inputs + tuple(outputs):
        mode = AccessMode.READ if t in spec.inputs else AccessMode.WRITE
        if t.name == "slab":
            mode = AccessMode.ATOMIC_ADD
        space = MemSpace.COHERENT_DEVICE if t.name in ("slab", "scratch") else MemSpace.DEVICE
        buffers.append(BufferDecl(t.name, t.dtype, t.shape, space, mode))
        if mode == AccessMode.READ:
            relation = relations.get(t.name, "committed" if t.name.endswith("hist") else "self")
            dynamic = relation != "self" or t.name in ("lags", "inv", "lhs", "work_idx")
            loads.append(Load(t.name, IndexExpr(0, prod(t.shape), 1, relation, dynamic, dynamic)))
        elif mode == AccessMode.WRITE and not spec.ltw:
            stores.append(Store(t.name, IndexExpr(0, prod(t.shape))))
    buffers.extend(BufferDecl(key, "uint8", (size,), MemSpace.THREADGROUP, AccessMode.WRITE)
                   for key, size in sram.items())
    return TypedKernel(spec, sched, tuple(buffers), (*loads, *body, *stores), tuple(grid), est_vgprs)


Scalar = int | float | bool | str | None
Param = Scalar | tuple[Scalar, ...]


@dataclass(frozen=True, slots=True)
class WeightSpec:
    name: str
    shape: tuple[int, ...]
    codec: str
    group_size: int = 0
    scale_dtype: str = "float32"
    tied_to: str | None = None
    repack_role: str = "none"
    read_only: bool = True
    alias_group: str = ""
    placement: str = "device"

    def __post_init__(self):
        if self.codec == "nvfp4" and self.scale_dtype == "e4m3fn":
            object.__setattr__(self, "scale_dtype", "fp8_e4m3fn")


@dataclass(frozen=True, slots=True)
class WeightPack:
    pack_id: int
    scope: str
    weights: tuple[WeightSpec, ...]
    layout_tag: str = "logical"


@dataclass(frozen=True, slots=True)
class StateSlot:
    name: str
    shape: tuple[int, ...]
    dtype: str
    kind: str
    lifetime: str
    commit_rule: str
    alias_group: str = ""

    @property
    def nbytes(self) -> int:
        storage = {"bf16": "uint16", "bfloat16": "uint16", "fp16": "float16",
                   "fp8_e4m3fn": "uint8", "fp8": "uint8", "f32": "float32",
                   "i32": "int32", "u32": "uint32", "u8": "uint8",
                   "i64": "int64", "u64": "uint64", "i16": "int16", "i8": "int8"}
        return prod(self.shape) * np.dtype(storage.get(self.dtype, self.dtype)).itemsize


@dataclass(frozen=True, slots=True)
class OpNode:
    op_id: str
    op: OpKind
    inputs: tuple[str, ...]
    outputs: tuple[TensorSpec, ...]
    weights: tuple[str, ...] = ()
    state_reads: tuple[str, ...] = ()
    state_writes: tuple[str, ...] = ()
    order: OrderPolicy = OrderPolicy.EXACT
    attrs: tuple[tuple[str, Param], ...] = ()

    @classmethod
    def custom(cls, op_id, op_type, inputs, outputs, *, attrs=(), **bindings):
        """Build a passive descriptor. The registered schema runs during verification."""
        values = dict(attrs)
        if "op_type" in values or not isinstance(op_type, str) or not op_type.strip():
            raise ValueError("Expected one nonempty op_type")
        values["op_type"] = op_type
        return cls(op_id, OpKind.CustomOp, tuple(inputs), tuple(outputs),
                   attrs=tuple(sorted(values.items())), **bindings)


@dataclass(frozen=True, slots=True)
class LayerVisit:
    visit_id: int
    shared_pack_id: int
    visit_pack_id: int | None = None
    ops: tuple[OpNode, ...] = ()
    state_reads: tuple[str, ...] = ()
    state_writes: tuple[str, ...] = ()
    sibling_epochs: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class CommitBinding:
    slot: str
    rule: str
    values: tuple[str, ...]
    producer: str
    position_domain: str = "position"
    parent_domain: str = "ancestors"


@dataclass(frozen=True, slots=True)
class Allocation:
    name: str
    space: str
    nbytes: int
    alignment: int
    lifetime: str
    writable: bool
    alias_group: str = ""


@dataclass(frozen=True, slots=True)
class WipeSpan:
    allocation: str
    start: int
    stop: int


@dataclass(frozen=True, slots=True)
class EpisodeStoragePlan:
    allocations: tuple[Allocation, ...]
    round_wipe: tuple[WipeSpan, ...]
    episode_wipe: tuple[WipeSpan, ...]
    commit_bindings: tuple[CommitBinding, ...]


@dataclass(frozen=True, slots=True)
class DeltaJournalLayout:
    """FP32 normalized keys before head expansion, updates and decay factors."""
    layers: int = 30
    key_heads: int = 16
    value_heads: int = 32
    key_dim: int = 128
    value_dim: int = 128

    def bytes_per_candidate(self) -> int:
        return 4 * self.layers * (self.key_heads * self.key_dim + self.value_heads * (self.value_dim + 1))

    def total_bytes(self, max_m: int) -> int:
        return max_m * self.bytes_per_candidate()


@dataclass(frozen=True, slots=True)
class ModelSpec:
    name: str
    vocab: int
    d_model: int
    max_batch: int
    max_len: int
    max_verify_m: int
    weight_packs: tuple[WeightPack, ...]
    state_slots: tuple[StateSlot, ...]
    pre_ops: tuple[OpNode, ...]
    visits: tuple[LayerVisit, ...]
    post_ops: tuple[OpNode, ...]
    contract: PrefixInvariant = CanonicalTarget()
    schema_version: int = 1
    commit_bindings: tuple[CommitBinding, ...] = ()
    eos_token_id: int | None = None

    @property
    def ops(self) -> tuple[OpNode, ...]:
        return self.pre_ops + tuple(op for visit in self.visits for op in visit.ops) + self.post_ops


@dataclass(frozen=True, slots=True)
class VisitTemplateTable:
    """Dense integer columns into the original, immutable operation stream."""
    visit_count: int
    template_ids: tuple[int, ...] = ()
    key_ids: tuple[int, ...] = ()
    representatives: tuple[int, ...] = ()
    op_starts: tuple[int, ...] = ()
    op_stops: tuple[int, ...] = ()
    template_digests: tuple[str, ...] = ()
    fallback_reason: str = ""

    @property
    def template_count(self):
        return len(self.template_digests)

    @property
    def key_count(self):
        return len(self.representatives)

    @property
    def used_fallback(self):
        return bool(self.fallback_reason)


@dataclass(frozen=True, slots=True)
class VisitArguments:
    """Ordered external SSA arguments and local result ordinals for one visit."""
    in_ports: tuple[tuple, ...]
    out_ports: tuple[tuple, ...]
    escape_mask: int
    commit_mask: int


def _visit_arguments(spec, contract):
    tensors = {t.name: t for op in spec.ops for t in op.outputs}
    committed = {x for b in spec.commit_bindings for x in b.values}
    escapes = committed | {x for x, mask in getattr(contract, "roots", ()) if mask}
    escapes.update(x for op in spec.post_ops for x in op.inputs)

    def port(name):
        t = tensors.get(name)
        return (name, t.dtype, t.shape, t.strides, t.layout, t.space) if t else (name,)

    scopes = []
    for v in spec.visits:
        outputs = tuple(t.name for o in v.ops for t in o.outputs)
        local = set(outputs)
        inputs = tuple(x for o in v.ops for x in o.inputs if x not in local)
        escapes.update(inputs)
        scopes.append((inputs, outputs))
    return tuple(VisitArguments(tuple(map(port, inputs)), tuple(map(port, outputs)),
                                sum(1 << i for i, x in enumerate(outputs) if x in escapes),
                                sum(1 << i for i, x in enumerate(outputs) if x in committed))
                 for inputs, outputs in scopes)


def _successor_norms(spec, i):
    v = spec.visits[i]
    last = v.ops[-1].outputs[0].name
    successor = spec.visits[i + 1].ops if i + 1 < len(spec.visits) else spec.post_ops
    inject = v.ops[-1].op is OpKind.HyperConnection and ("mode", "inject") in v.ops[-1].attrs
    return tuple((j, o.attrs if inject else tuple((t.shape, t.dtype) for t in o.outputs),
                  any(u.op is OpKind.RowReduce and ("monoid", "dot") in u.attrs
                      and o.outputs[0].name in u.inputs for u in successor))
                 for j, o in enumerate(successor) if o.op is OpKind.RMSNorm and last in o.inputs)


def _refine_visit_keys(spec, table, args):
    """Keep semantic families stable. Split physical recipes on their interfaces."""
    weights = {w.name: w for p in spec.weight_packs for w in p.weights}
    groups, ids, representatives = {}, [], []
    producers = {}
    for i, (v, ports) in enumerate(zip(spec.visits, args, strict=True)):
        last = v.ops[-1].outputs[0].name
        producers[last] = i
        # A stream injection can absorb exactly one norm unless it feeds a dot.
        # Merge clusters can also consume a successor norm.
        norms = _successor_norms(spec, i)
        # Cluster discovery marks a norm as interior to an incoming merge
        # even if pricing subsequently rejects that merge.
        prev = spec.visits[i - 1].ops[-1] if i else spec.pre_ops[-1]
        merge = (v.ops[0].op is OpKind.RMSNorm and prev.op is OpKind.ElementwiseAct
                 and ("op", "add") in prev.attrs)
        signature = dumps((table.key_ids[i], merge, ports.escape_mask, ports.commit_mask,
                           tuple(p[1:] or p for p in ports.in_ports), norms,
                           tuple(weights[w].tied_to is not None for o in v.ops for w in o.weights)), 2)
        key = groups.setdefault(signature, len(groups))
        if key == len(representatives):
            representatives.append(i)
        ids.append(key)

    # A gated mix refers to the actual previous visit of the same pack. Walk
    # backwards, replacing an unconstrained representative by that producer.
    # Conflicting demands cannot be represented by one instance per key.
    required = {}
    for i in reversed(range(len(ids))):
        if representatives[ids[i]] != i:
            continue
        for o in spec.visits[i].ops:
            if o.op is not OpKind.GatedLowRankMix:
                continue
            j = producers[o.inputs[-1]]
            key = ids[j]
            if key == ids[i] or required.setdefault(key, j) != j:
                return VisitTemplateTable(len(ids), fallback_reason="nonlocal mix producer")
            representatives[key] = j
    return replace(table, key_ids=tuple(ids), representatives=tuple(representatives))


_CONTROLS = {"ancestors": -1, "active_M": -2, "position": -3, "tokens": -4, "features": -5}


def _visit_signature(ops, carry, history, weights, slots, bindings, seen, defined, reads=()):
    """Encode one scope. All temporary name maps die before the next visit."""
    names = _CONTROLS.copy()
    names[carry] = 0
    params, states, body = {}, {}, []
    for i, op in enumerate(ops):
        if op.state_writes or (op.op is OpKind.Linear and op.inputs[0] in _CONTROLS):
            return None
        if op.op is OpKind.CrossBlockMix:
            if i or op.inputs != tuple(history[-len(op.inputs):]):
                return None
            for x in op.inputs:
                names.setdefault(x, len(names))
        elif op.op is OpKind.GatedLowRankMix:
            if i != 1 or ops[0].op is not OpKind.CrossBlockMix:
                return None
            names.setdefault(op.inputs[-1], len(names))
        # Protocol 2 encodes attrs with their scalar tags and IEEE sign bits.
        # Serialize the whole scope once, including all port delimiters.
        body.extend((op.op.value, op.order.value, op.attrs, len(op.inputs)))
        try:
            body.extend(map(names.__getitem__, op.inputs))
        except KeyError:
            return None
        require(op.op_id not in seen, "duplicate template operation")
        seen.add(op.op_id)
        body.append(len(op.outputs))
        for t in op.outputs:
            require(t.name not in defined, "duplicate template SSA output")
            defined[t.name] = op.op_id
            names[t.name] = len(names)
            body.extend((t.shape, t.strides, t.dtype, t.layout, t.space, t.name == "wide_hidden"))
        body.append(len(op.weights))
        for name in op.weights:
            w = weights[name]
            body.extend((params.setdefault(w.tied_to or name, len(params)), w.shape, w.codec,
                         w.scale_dtype, w.group_size, w.repack_role, w.read_only, w.alias_group,
                         w.placement))
        body.append(len(op.state_reads))
        for name in op.state_reads:
            s = slots[name]
            body.extend((states.setdefault(name, len(states)), s.kind, s.shape, s.dtype,
                         s.commit_rule, s.lifetime, s.alias_group))
    if len(reads) != len(states) or states and states.keys() != set(reads):
        return None
    for name in states:
        b = bindings.get(name)
        if b is None or any(x not in names for x in b.values):
            return None
        require(b.values and b.producer == defined[b.values[0]], "unbound template commit producer")
        body.extend((b.rule, b.position_domain, b.parent_domain, tuple(map(names.__getitem__, b.values))))
    return dumps(body, 2)


def build_visit_template_table(spec: ModelSpec, *, domain=b"") -> VisitTemplateTable:
    """Validate the entire source before interning, including nonrepresentative visits."""
    # The package composition root exposes the verifier after loading the IR.
    # Use its public entry point at call time to keep IR initialization acyclic.
    sys.modules[__package__].verify_model_spec(spec)
    return _index_verified_visits(spec, domain)


def _binding_context(spec, weights):
    """Use global port ordinals for ties, ordered publications and the selected IDs."""
    weight_ids = {name: i for i, name in enumerate(weights)}
    slot_ids = {name: i for i, name in enumerate(x for v in spec.visits for x in v.state_reads)}
    for slot in spec.state_slots:
        slot_ids.setdefault(slot.name, len(slot_ids))
    outputs = _CONTROLS.copy()
    use_sites = []
    for op in spec.ops:
        use_sites.extend(map(weight_ids.__getitem__, op.weights))
        for t in op.outputs:
            outputs[t.name] = len(outputs)
    ties = tuple((weight_ids[w.name], weight_ids[w.tied_to])
                 for w in weights.values() if w.tied_to is not None)
    commits = tuple((slot_ids[b.slot], b.rule, b.position_domain, b.parent_domain,
                     tuple(map(outputs.__getitem__, b.values))) for b in spec.commit_bindings)
    return dumps((use_sites, ties, commits, outputs[spec.post_ops[-1].inputs[0]]), 2)


def _index_verified_visits(spec, domain):
    """Internal indexing step shared by both fully verified entry points."""
    n = len(spec.visits)
    if (not n or not spec.pre_ops or not spec.post_ops
            or spec.post_ops[-1].op is not OpKind.TreeVerifyCommit
            or any(not v.ops or v.sibling_epochs or v.state_writes
                   or any(o.state_writes for o in v.ops) for v in spec.visits)):
        return VisitTemplateTable(n, fallback_reason="visit effects or unsupported decoder")
    slots = {s.name: s for s in spec.state_slots}
    bindings = {b.slot: b for b in spec.commit_bindings}
    sink = spec.post_ops[-1]
    if not bindings and sink.state_writes:
        return VisitTemplateTable(n, fallback_reason="implicit commit bindings")
    require(len(slots) == len(spec.state_slots) and len(bindings) == len(spec.commit_bindings)
            and tuple(bindings) == sink.state_writes
            and tuple(x for b in bindings.values() for x in b.values) == sink.inputs[5:],
            "ambiguous template commit ownership")
    if any(s.alias_group or s.kind == "page_rows" for s in slots.values()):
        return VisitTemplateTable(n, fallback_reason="nonlocal state")
    weights = {w.name: w for p in spec.weight_packs for w in p.weights}
    seen, defined, owned = set(), {x: x for x in _CONTROLS}, set()
    history = [spec.pre_ops[-1].outputs[0].name]
    pre = _visit_signature(spec.pre_ops, None, (), weights, slots, bindings, seen, defined)
    starts, stops, families, ids, reps, previous = [], [], {}, [], [], {}
    cursor = len(spec.pre_ops)
    for i, v in enumerate(spec.visits):
        first = v.ops[0].op
        if first not in (OpKind.RMSNorm, OpKind.CrossBlockMix) and not (
                i == n - 1 and first is OpKind.Linear and len(v.ops) > 1
                and v.ops[1].op is OpKind.StochasticSelect):
            return VisitTemplateTable(n, fallback_reason="unrecognized visit prefix")
        if first is OpKind.CrossBlockMix:
            if (len(v.ops) > 1 and v.ops[1].op is OpKind.GatedLowRankMix
                    and v.ops[1].inputs[-1] != previous.get(v.shared_pack_id)):
                return VisitTemplateTable(n, fallback_reason="unsupported mix history")
            previous[v.shared_pack_id] = v.ops[-1].outputs[0].name
        require(owned.isdisjoint(v.state_reads), "duplicate visit slot ownership")
        owned.update(v.state_reads)
        stamp = _visit_signature(v.ops, history[-1], history, weights, slots, bindings, seen, defined,
                                 v.state_reads)
        if stamp is None or not v.ops[-1].outputs:
            return VisitTemplateTable(n, fallback_reason="visit writes or unsupported dataflow")
        history.append(v.ops[-1].outputs[0].name)
        group = families.setdefault(stamp, len(families))
        if group == len(reps):
            reps.append(i)
        ids.append(group)
        starts.append(cursor)
        cursor += len(v.ops)
        stops.append(cursor)
    post = _visit_signature(spec.post_ops[:-1], history[-1], (), weights, slots, bindings, seen, defined)
    if pre is None or post is None:
        return VisitTemplateTable(n, fallback_reason="unsupported boundary")
    # A nonlocal commit must not introduce an extra user of a dropped tensor.
    boundary = []
    continuation = any(o.op is OpKind.StochasticSelect for o in spec.visits[-1].ops)
    for name, b in bindings.items():
        if name in owned:
            continue
        s = slots[name]
        if b.values and b.values != (history[-1],) and not (
                continuation and b.values == (history[-2],)):
            return VisitTemplateTable(n, fallback_reason="nonlocal commit")
        boundary.append((s.kind, s.shape, s.dtype, s.lifetime, b.rule, b.position_domain,
                         b.parent_domain, bool(b.values), b.values == (history[-1],)))
    # The terminal key is distinct even when its syntax occurs in the interior.
    keys = ids.copy()
    if reps[ids[-1]] != n - 1:
        keys[-1] = len(reps)
        reps.append(n - 1)
    context = dumps((spec.schema_version, spec.vocab, spec.d_model, spec.max_batch,
                     spec.max_verify_m, spec.max_len, repr(spec.contract), domain,
                     pre, post, sink.attrs, sink.inputs[1:5], boundary,
                     _binding_context(spec, weights)), 2)
    prefix = sha256(context).digest()
    digests = tuple(sha256(prefix + stamp).hexdigest() for stamp in families)
    require(len(set(digests)) == len(families), "template digest collision")
    return VisitTemplateTable(n, tuple(ids), tuple(keys), tuple(reps), tuple(starts),
                              tuple(stops), digests)


def _operation_parents(nodes, slots=()):
    """SSA producers and ordered RAW, WAR and WAW edges over physical state."""
    aliases = {s.name: s.alias_group or s.name for s in slots}
    producers = {t.name: i for i, node in enumerate(nodes) for t in node.outputs}
    writers, readers = {}, {}
    for i, node in enumerate(nodes):
        deps = {producers[name] for name in node.inputs if name in producers}
        reads = {aliases.get(k, k) for k in node.state_reads}
        writes = {aliases.get(k, k) for k in node.state_writes}
        deps.update(writers[k] for k in reads | writes if k in writers)
        for key in writes:
            deps.update(readers.pop(key, ()))
            writers[key] = i
        for key in reads - writes:
            readers.setdefault(key, set()).add(i)
        yield deps


def discover_sibling_epochs(model: ModelSpec) -> tuple[tuple[tuple[str, ...], ...], ...]:
    """Group operations ready after the same predecessor, preserving explicit visits."""
    result = []
    for visit in model.visits:
        if visit.sibling_epochs:
            result.append(visit.sibling_epochs)
            continue
        # All dependencies precede the first member, including intervening state
        # accesses. Prefer homogeneous fan-outs, then pair remaining ready work.
        stages = {}
        for op, parents in zip(visit.ops, _operation_parents(visit.ops, model.state_slots)):
            stage = stages.setdefault(max(parents, default=-1), {})
            stage.setdefault(op.op, []).append(op.op_id)
        groups = []
        for stage in stages.values():
            groups.extend(tuple(names) for names in stage.values() if len(names) > 1)
            singles = tuple(names[0] for names in stage.values() if len(names) == 1)
            if len(singles) > 1:
                groups.append(singles)
        result.append(tuple(groups))
    return tuple(result)


def materialize_sibling_epochs(model: ModelSpec) -> ModelSpec:
    """Return an immutable schedule with discovered groups attached to their visits."""
    return replace(model, visits=tuple(
        replace(visit, sibling_epochs=groups)
        for visit, groups in zip(model.visits, discover_sibling_epochs(model), strict=True)))


@dataclass(frozen=True, slots=True)
class SpeculativePair:
    target: ModelSpec
    draft: ModelSpec
    shared_weights: tuple[tuple[str, str], ...]
    target_hidden: str
    draft_hidden: str
    max_draft_tokens: int
