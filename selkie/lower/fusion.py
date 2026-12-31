"""Structural fusion before physical lowering.

Regions retain the original nodes in program order for expansion. Weight packs
are proposals for consumers of the region, never mutations of the model.
"""
from collections import defaultdict
from dataclasses import dataclass, field, fields, replace
from heapq import heapify, heappop, heappush
from math import ceil, isfinite, prod
from typing import Literal

from ..contracts import OrderPolicy, require
from ..dsl import (CODEC_REGISTRY, DeploymentOverlay, ObservableContract, verify_overlay_structure,
                   weight_spec_nbytes)
from ..hw_knowledge import HardwareKnowledge
from ..ir import CommitBinding, ModelSpec, OpNode, Param, TensorSpec
from ..ops import OpKind, normalize_op_attrs
from ..target import SYNTHETIC_M5U_PROFILE, TargetProfile
from ..verifier import _check_pure_descriptor, derive_commit_bindings
from . import fusion_cost as cost
from .physical_pricing import (FusionWorkload, kernel_schedule, physical_footprint,
                               price_realizations, pricing_cache_key)
from .prefusion import PrefusionPlan, verify_prefusion


@dataclass(frozen=True, slots=True)
class FusionRule:
    name: str
    priority: int
    roots: tuple[OpKind, ...]
    opt_in: bool = False


@dataclass(frozen=True, slots=True)
class WeightTransformSpec:
    target_name: str
    kind: Literal["concat_axis0", "ple_shard_concat"]
    sources: tuple[str, ...]
    shape: tuple[int, ...]
    codec: str
    scale_dtype: str = "float32"
    group_size: int = 0
    slice_extents: tuple[int, ...] = ()
    placement: str = "device"


@dataclass(frozen=True, slots=True)
class StateLayoutGroup:
    """Physical axes are (stream, member, *per_stream_shape)."""
    group_id: str
    slot_kind: str
    commit_rule: str
    lifetime: str
    dtype: str
    pending_dtype: str
    per_stream_shape: tuple[int, ...]
    max_batch: int
    members: tuple[str, ...]
    pending_inputs: tuple[tuple[str, ...], ...]


@dataclass(frozen=True, slots=True)
class FusedOp:
    fused_id: str
    pattern: str
    member_indices: tuple[int, ...]
    ops: tuple[OpNode, ...]
    inputs: tuple[str, ...]
    outputs: tuple[TensorSpec, ...]
    weights: tuple[str, ...]
    state_reads: tuple[str, ...]
    state_writes: tuple[str, ...]
    weight_transforms: tuple[WeightTransformSpec, ...] = ()
    commit_bindings: tuple[CommitBinding, ...] = ()
    attrs: tuple[tuple[str, Param], ...] = ()
    visit_id: int | None = None
    order: OrderPolicy = OrderPolicy.ORDERED
    weight_cost: tuple[int, float] = (0, 0.)  # decode-row bytes and FLOPs
    expert_banks: tuple[tuple[int, int, int], ...] = ()  # bytes, experts, top-k


@dataclass(frozen=True, slots=True)
class CachePressureReport:
    """Full-model working-set pressure against the target outer cache."""
    model_weight_bytes: int
    round_weight_traffic_bytes: int
    total_kv_bytes: int
    attention_layers: int
    external_cache_pressure_bytes: int
    outer_cache_bytes: int
    headroom_bytes: int
    cold_weight_saturated: bool


@dataclass(frozen=True, slots=True)
class CachePressureCost:
    """Multi-layer cache-pressure pricing for a fusion or split-K/split-KV choice."""
    partials_per_layer_bytes: int
    layers: int
    cumulative_partial_traffic_bytes: int
    total_cache_demand_bytes: int
    cache_pressure_ratio: float
    cache_hit_fraction: float
    effective_rw_gbs: float
    partial_traffic_us: float
    slc_eviction_penalty_us: float
    net_delta_us: float
    recommended: bool


@dataclass(frozen=True, slots=True)
class FusedGraph:
    model: ModelSpec
    overlay: DeploymentOverlay | None
    ops: tuple[FusedOp, ...]
    weight_transforms: tuple[WeightTransformSpec, ...]
    state_groups: tuple[StateLayoutGroup, ...]
    commit_bindings: tuple[CommitBinding, ...]
    enabled_rules: tuple[str, ...]
    ar_inplace: bool = False
    pack_state_slabs: bool = True
    cache_pressure: CachePressureReport | None = None
    allow_sibling_fusion: bool = False
    cost_guided: bool = False
    prefusion_digest: str = ""
    cost_decisions: tuple[tuple[str, bool, float, str], ...] = ()
    variant_selections: tuple[tuple[str, str, float], ...] = ()
    observations: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TemplateFusionResult:
    """Dense region ordinals in source order, with optional expanded descriptors.

    A stitch at offset i joins op i to the region containing op i - 1.
    The ordinary planner always returns its graph on fallback.
    """
    region_labels: tuple[int, ...]
    stitch_links: tuple[int, ...]
    used_fallback: bool
    graph: FusedGraph | None
    compact_graph: FusedGraph | None = field(default=None, compare=False)
    _trace: tuple = field(default=(), repr=False, compare=False)


DEFAULT_FUSION_RULES = (
    FusionRule("mtp_input", 120, (OpKind.ElementwiseAct,)),
    FusionRule("embed_init_hc", 115, (OpKind.HyperConnection,)),
    FusionRule("routed_shared_moe", 105, (OpKind.ElementwiseAct,)),
    FusionRule("delta_block", 100, (OpKind.RMSNorm,)),
    FusionRule("qsa_block", 95, (OpKind.KVQuantCommit,)),
    FusionRule("hc_inject_norm", 90, (OpKind.HyperConnection,)),
    FusionRule("hc_read", 85, (OpKind.HyperConnection,)),
    FusionRule("shortlist_lm_head", 80, (OpKind.StochasticSelect,)),
    FusionRule("lm_head_select", 75, (OpKind.StochasticSelect,)),
    FusionRule("dense_swiglu", 70, (OpKind.ElementwiseAct,)),
    FusionRule("fanout_linear", 65, (OpKind.Linear,)),
    FusionRule("batched_state_commit", 60, (OpKind.TreeVerifyCommit,)),
)


def _rules(enabled, disabled):
    known = {r.name for r in DEFAULT_FUSION_RULES}

    def names(items):
        items = (items,) if isinstance(items, str) else tuple(items)
        require(all(type(k) is str and k in known for k in items), "unknown fusion rule")
        return set(items)

    allow = {r.name for r in DEFAULT_FUSION_RULES if not r.opt_in} if enabled is None else names(enabled)
    allow -= names(disabled)
    return tuple(r.name for r in DEFAULT_FUSION_RULES if r.name in allow)


def _state_groups(model, bindings, packed):
    """Use one group per logical slot when pack_state_slabs=False."""
    pending = {b.slot: b.values for b in bindings}
    types = {t.name: t.dtype for op in model.ops for t in op.outputs}
    types["tokens"] = "i32"
    groups = defaultdict(list)
    for s in model.state_slots:
        values = pending.get(s.name, ())
        dtype = types[values[0]] if values else s.dtype
        key = (s.kind, s.commit_rule, s.lifetime, s.dtype, dtype, s.shape[1:], s.shape[0])
        groups[key, None if packed else s.name].append(s.name)
    return tuple(StateLayoutGroup(f"$state.{i}" if packed else members[0], *key,
                                  tuple(members), tuple(pending.get(k, ()) for k in members))
                 for i, ((key, _), members) in enumerate(groups.items()))


def _unique(names):
    return tuple(dict.fromkeys(names))


def _outputs(op):
    return tuple(t.name for t in op.outputs)


class _Miss(Exception):
    """An optional contraction did not meet its structural preconditions."""


def _need(condition):
    if not condition:
        raise _Miss


class _Graph:
    """Per-pass indices. No state escapes except immutable descriptors."""

    def __init__(self, model, overlay, enabled, ar_inplace, packed, allow_sibling_fusion=False,
                 registry=None, *, bindings=None, observations=()):
        # derive_commit_bindings runs the full verify_model_spec check as well.
        self.bindings = derive_commit_bindings(model, registry=registry) if bindings is None else bindings
        if overlay is not None:
            verify_overlay_structure(model, overlay)
        require(type(ar_inplace) is bool and type(packed) is bool, "invalid fusion options")
        self.model, self.overlay = model, overlay
        self.enabled, self.ar, self.packed = enabled, ar_inplace, packed
        require(type(allow_sibling_fusion) is bool, "invalid sibling fusion policy")
        self.allow_sibling_fusion = allow_sibling_fusion
        self.ops = model.ops
        self.index = {o.op_id: i for i, o in enumerate(self.ops)}
        self.visits = {o.op_id: v.visit_id for v in model.visits for o in v.ops}
        self.weights = {w.name: w for p in model.weight_packs for w in p.weights}
        self.attrs = {o.op_id: normalize_op_attrs(o.op, o.attrs, model.schema_version) for o in self.ops}
        self.sources = {t.name: o for o in self.ops for t in o.outputs}
        self.users = defaultdict(list)
        self.by_kind = defaultdict(list)
        self.claimed = set()
        self.scope = None
        self.transforms = {}
        self.fanouts = None
        self.groups = _state_groups(model, self.bindings, packed)
        self.exports = {x for b in self.bindings for x in b.values}
        require(type(observations) is tuple and all(type(x) is str and x in self.sources
                                                   for x in observations), "invalid observations")
        self.observations = observations
        self.exports.update(observations)
        if overlay is not None and overlay.observable_contract is not None:
            self.exports.update(x for x, mask in overlay.observable_contract.roots if mask)

        # Only scheduling hints are optional. Explicit deployment endpoints
        # and opaque control operations always separate fusion intervals.
        fences = set() if allow_sibling_fusion else {
            k for v in model.visits for epoch in v.sibling_epochs for k in epoch}
        partitions = set()
        if overlay is not None:
            fences.update(k for e in overlay.sync_contracts for k in e.producers + e.consumers)
            fences.update(s.source_op for s in overlay.projection_splits)
            partitions.update(p.weight_name for p in overlay.partitions)
        self.interval = {}
        self.dependencies = []
        aliases = {s.name: s.alias_group or s.name for s in model.state_slots}
        readers, writers = defaultdict(set), {}
        interval = 0
        for i, o in enumerate(self.ops):
            self.by_kind[o.op].append(o)
            for x in dict.fromkeys(o.inputs):
                self.users[x].append(o)
            if (o.op_id in fences or partitions.intersection(o.weights)
                    or o.op in (OpKind.RegionEpoch, OpKind.JoinReduce, OpKind.DeferredCarrier)):
                self.claimed.add(i)
            endpoint = i in self.claimed or o.op is OpKind.TreeVerifyCommit
            self.interval[i] = interval + int(endpoint)
            interval += 2 * int(endpoint)
            deps = {self.index[self.sources[x].op_id] for x in o.inputs if x in self.sources}
            reads = {aliases[k] for k in o.state_reads}
            writes = {aliases[k] for k in o.state_writes}
            deps.update(writers[k] for k in reads | writes if k in writers)
            for key in writes:
                deps.update(readers.pop(key, ()))
                writers[key] = i
            for key in reads:
                readers[key].add(i)
            self.dependencies.append(deps)
        self.ancestors = [0] * len(self.ops)
        self.descendants = [0] * len(self.ops)
        for i, deps in enumerate(self.dependencies):
            for j in deps:
                self.ancestors[i] |= self.ancestors[j] | (1 << j)
        for i in reversed(range(len(self.ops))):
            for j in self.dependencies[i]:
                self.descendants[j] |= self.descendants[i] | (1 << i)

    def is_convex(self, ids: set[int]) -> bool:
        ancestors = descendants = members = 0
        for i in ids:
            ancestors |= self.ancestors[i]
            descendants |= self.descendants[i]
            members |= 1 << i
        return not (ancestors & descendants & ~members)

    def available(self, nodes):
        ids = {self.index[o.op_id] for o in nodes}
        first = min(ids)
        return (ids.isdisjoint(self.claimed)
                and (self.scope is None or ids <= self.scope)
                and self.interval[first] == self.interval[max(ids)]
                and self.is_convex(ids))

    def transform(self, kind, names):
        key = kind, names
        if key not in self.transforms:
            ws = tuple(self.weights[k] for k in names)
            w = ws[0]
            rows = tuple(x.shape[0] for x in ws)
            self.transforms[key] = WeightTransformSpec(
                f"$pack.{len(self.transforms)}", kind, names, (sum(rows), *w.shape[1:]),
                w.codec, w.scale_dtype, w.group_size, rows, w.placement)
        return self.transforms[key]


class _Match:
    """Trace operand producers from a rule root, adding only witnessed edges."""

    def __init__(self, graph, root):
        self.g = graph
        self.nodes = {root}
        self.packs = []
        self.attrs = {}

    def is_op(self, node, kind, **attrs):
        return (node is not None and node.op is kind
                and all(self.g.attrs[node.op_id].get(k) == v for k, v in attrs.items()))

    def source(self, name, kind, **attrs):
        node = self.g.sources.get(name)
        _need(self.is_op(node, kind, **attrs))
        self.nodes.add(node)
        return node

    def split(self, node, act, first, second):
        """Match the two operand roles of a commutative binary operation."""
        _need(self.is_op(node, OpKind.ElementwiseAct, op=act) and len(node.inputs) == 2)
        x, y = node.inputs
        if not self.is_op(self.g.sources.get(x), first):
            x, y = y, x
        return self.source(x, first), self.source(y, second)

    def projection(self, node):
        """Return the compatibility key and infer stream repeat from geometry."""
        _need(self.is_op(node, OpKind.Linear, bias=False)
              and not node.state_reads and not node.state_writes
              and len(node.inputs) == len(node.weights) == 1 and node.outputs)
        a = self.g.attrs[node.op_id]
        w = self.g.weights[node.weights[0]]
        widths = a["segments"]
        _need(w.codec == a["codec"] and len(w.shape) == 2 and sum(widths) == w.shape[0]
              and len(widths) == len(node.outputs))
        t = node.outputs[0]
        repeat = t.shape[-1] // widths[0]
        _need(repeat and all(u.shape == (*t.shape[:-1], repeat * n) and u.dtype == t.dtype
                             for n, u in zip(widths, node.outputs)))
        return (node.inputs[0], w.shape[1], a["rot128"], a["softcap"], repeat,
                t.shape[:-1], t.dtype, w.placement)

    def pack(self, nodes, *, mixed=False):
        _need(len({self.projection(o) for o in nodes}) == 1)
        groups = defaultdict(list)
        for o in nodes:
            w = self.g.weights[o.weights[0]]
            groups[w.codec, w.scale_dtype].append(w.name)
        _need(len(groups) <= (2 if mixed else 1))
        for names in groups.values():
            if len(names) > 1:
                self.packs.append(("concat_axis0", tuple(names)))

    def mtp_input(self, root):
        init, fc = self.split(root, "add", OpKind.HyperConnection, OpKind.Linear)
        _need(self.is_op(init, OpKind.HyperConnection, mode="init"))
        emb = self.source(init.inputs[0], OpKind.Linear)
        _need(self.projection(fc)[4] == self.g.attrs[init.op_id]["C"] and self.projection(emb)[4] == 1)
        e = self.source(emb.inputs[0], OpKind.RMSNorm, gate="none")
        h = self.source(fc.inputs[0], OpKind.RMSNorm, gate="none")
        _need(h.inputs == ("features",))
        self.source(e.inputs[0], OpKind.EmbeddingLookup)

    def embed_init_hc(self, root):
        _need(self.is_op(root, OpKind.HyperConnection, mode="init"))
        self.source(root.inputs[0], OpKind.EmbeddingLookup)

    def _swiglu(self, root):
        _need(self.is_op(root, OpKind.ElementwiseAct, op="swiglu") and len(root.inputs) == 2)
        gate, up = (self.source(x, OpKind.Linear) for x in root.inputs)
        if gate is up:
            self.projection(gate)
            _need(_outputs(gate) == root.inputs)
        else:
            _need(_outputs(gate) + _outputs(up) == root.inputs)
            self.pack((gate, up))
        _need(gate.outputs[0].shape == up.outputs[-1].shape)
        return gate.inputs[0]

    def dense_swiglu(self, root):
        self._swiglu(root)

    def _stream_norm(self, node, d):
        return self.is_op(node, OpKind.RMSNorm, group_size=d, scale_offset=1., gate="none",
                          rot128=False, per_head=False, defer_peak=False, bf16_before_scale=False)

    def _tail(self, inject):
        if "hc_inject_norm" not in self.g.enabled:
            return False
        hidden = inject.outputs[0].name
        norms = [o for o in self.g.users[hidden] if o.op is OpKind.RMSNorm]
        if len(norms) != 1 or not self._stream_norm(norms[0], self.g.attrs[inject.op_id]["d"]):
            return False
        norm = norms[0]
        if (not self.g.available(self.nodes | {norm}) or
                any(self.is_op(o, OpKind.RowReduce, monoid="dot")
                    for o in self.g.users[norm.outputs[0].name])):
            return False
        self.nodes.add(norm)
        self.attrs.update(hidden_out=hidden, normed_out=norm.outputs[0].name)
        return True

    def routed_shared_moe(self, root):
        routed, shared = self.split(root, "add", OpKind.GroupedMoE, OpKind.ElementwiseAct)
        _need(len(routed.inputs) == 3 and len(root.outputs) == 1)
        x, ids, scores = routed.inputs
        router = self.source(ids, OpKind.TopKRouter)
        config = self.g.attrs[router.op_id]
        _need(self.is_op(routed, OpKind.GroupedMoE, E=config["E"], K=config["K"], fused_conv=False))
        _need(router.inputs == (x,) and _outputs(router) == (ids, scores))
        gate, down = self.split(shared, "mul", OpKind.ElementwiseAct, OpKind.Linear)
        _need(self.is_op(gate, OpKind.ElementwiseAct, op="sigmoid") and len(gate.inputs) == 1
              and len(down.inputs) == 1)
        scalar = self.source(gate.inputs[0], OpKind.Linear, segments=(1,))
        _need(scalar.inputs == (x,) and scalar.outputs[0].shape[-1] == 1)
        act = self.source(down.inputs[0], OpKind.ElementwiseAct, op="swiglu")
        _need(self._swiglu(act) == x)
        y = root.outputs[0].name
        tails = [o for o in self.g.users[y] if self.is_op(o, OpKind.HyperConnection, mode="inject")
                 and o.inputs[1] == y]
        if len(tails) == 1 and self.g.available(self.nodes | {tails[0]}):
            self.nodes.add(tails[0])
            self._tail(tails[0])

    def delta_block(self, root):
        """Record qkv, z, a, b SSA names and each role's corresponding <role>_weight."""
        _need(self.is_op(root, OpKind.RMSNorm, gate="sigmoid", bf16_before_scale=True))
        y, z = root.inputs
        delta = self.source(y, OpKind.GatedDeltaNet)
        _need(delta.outputs[0].name == y)
        c, a, b = delta.inputs[:3]
        conv = self.source(c, OpKind.CausalConv, dilation=1, act="silu")
        _need(conv.inputs)
        projections = []
        for role, tensor in (("qkv", conv.inputs[0]), ("z", z), ("a", a), ("b", b)):
            node = self.source(tensor, OpKind.Linear)
            _need(_outputs(node) == (tensor,) and len(node.weights) == 1)
            projections.append(node)
            self.attrs[role] = tensor
            self.attrs[role + "_weight"] = node.weights[0]
        _need(len(set(projections)) == 4 and len({o.inputs for o in projections}) == 1)
        self.pack(projections[:2])
        self.pack(projections[2:])

    def qsa_block(self, root):
        _need(len(root.inputs) >= 2)
        attn = self.source(root.inputs[0], OpKind.SparseIndexerAttention, o_gate=True)
        _need(root.inputs[:2] == _outputs(attn)[1:3])
        q, k, v, index = (self.source(x, OpKind.Linear) for x in attn.inputs[:4])
        _need(all(len(o.outputs) == 1 for o in (q, k, v))
              and _outputs(index) == attn.inputs[3:5] and len({q, k, v, index}) == 4)
        self.pack((q, k, v, index), mixed=True)

    def hc_inject_norm(self, root):
        _need(self.is_op(root, OpKind.HyperConnection, mode="inject") and self._tail(root))

    def hc_read(self, root):
        _need(self.g.attrs[root.op_id]["mode"] in ("read", "final"))
        x = root.inputs[0]
        norm = self.g.sources.get(x)
        if (self._stream_norm(norm, self.g.attrs[root.op_id]["d"])
                and x != "wide_hidden" and self.g.users[x] == [root]
                and self.g.available((norm, root))):
            self.nodes.add(norm)

    def _lm_head(self, root, shortlist):
        _need(root.inputs and (shortlist or self.g.attrs[root.op_id]["mode"] in ("greedy", "best_first")))
        if shortlist:
            gather = self.source(root.inputs[0], OpKind.ShortlistGather)
            _need(root.inputs == _outputs(gather))
            root = gather
        _need(len(root.inputs) == 1)
        head = self.source(root.inputs[0], OpKind.Linear)
        _need(head.weights and self.g.weights[head.weights[0]].repack_role == "lm_head")

    def shortlist_lm_head(self, root):
        self._lm_head(root, True)

    def lm_head_select(self, root):
        self._lm_head(root, False)

    def fanout_linear(self, root):
        # Build once, after higher-priority matches have claimed their nodes.
        # Stateless siblings share the same sole input and can be hoisted
        # together within a fence interval. Pair codecs in first-seen order.
        g = self.g
        if g.fanouts is None:
            groups = defaultdict(dict)
            pairs = defaultdict(list)
            for node in g.by_kind[OpKind.Linear]:
                i = g.index[node.op_id]
                if i in g.claimed:
                    continue
                try:
                    key = g.interval[i], self.projection(node)
                except _Miss:
                    continue
                w = g.weights[node.weights[0]]
                codecs = groups[key]
                pair = codecs.setdefault((w.codec, w.scale_dtype), len(codecs) // 2)
                pairs[key, pair].append(node)
            g.fanouts = {nodes[0].op_id: nodes for nodes in pairs.values() if len(nodes) > 1}
        siblings = g.fanouts.get(root.op_id, ())
        _need(len(siblings) > 1)
        self.pack(siblings, mixed=True)
        self.nodes.update(siblings)

    def batched_state_commit(self, root):
        self.attrs["state_groups"] = tuple(s.group_id for s in self.g.groups
                                          if set(root.state_writes).intersection(s.members))
        self.attrs["ar_inplace"] = self.g.ar


def _region(g, pattern, match):
    indices = tuple(sorted(g.index[o.op_id] for o in match.nodes))
    nodes = tuple(g.ops[i] for i in indices)
    produced = {t.name for o in nodes for t in o.outputs}
    inputs = _unique(x for o in nodes for x in o.inputs if x not in produced)

    def exported(name):
        # Keep terminal values, explicit exports and both sides of a dual
        # output, even when one of them also feeds an internal operation.
        return (not g.users[name] or name == "wide_hidden" or name in g.exports
                or (not g.ar and name == match.attrs.get("norm_c"))
                or name in (match.attrs.get("hidden_out"), match.attrs.get("normed_out"))
                or any(user not in match.nodes for user in g.users[name]))

    outputs = tuple(t for o in nodes for t in o.outputs if exported(t.name))
    packs = tuple(g.transform(*p) for p in match.packs)
    commit = nodes[-1].op is OpKind.TreeVerifyCommit
    return FusedOp(nodes[0].op_id, pattern, indices, nodes, inputs, outputs,
                   _unique(w for o in nodes for w in o.weights),
                   _unique(k for o in nodes for k in o.state_reads),
                   _unique(k for o in nodes for k in o.state_writes),
                   packs, g.bindings if commit else (), tuple(sorted(match.attrs.items())),
                   g.visits.get(nodes[0].op_id),
                   OrderPolicy.ORDERED if any(o.order is OrderPolicy.ORDERED for o in nodes)
                   else OrderPolicy.EXACT, _weight_cost(g, nodes), _expert_banks(g, nodes))


_CLUSTERS = frozenset(("read_norm_quant", "post_qkv", "router_topk", "merge_quant",
                       "conv_res", "reduction_elementwise", "elementwise_chain"))


def _cluster_kind(g, u, v):
    """Classify a witnessed producer-consumer edge, preserving SSA order."""
    act = OpKind.ElementwiseAct
    post = (OpKind.RMSNorm, OpKind.PositionalEncode, act)
    if (u.op in post and v.op in post and u.inputs and u.inputs[0] in g.sources
            and g.sources[u.inputs[0]].op is OpKind.Linear and len(u.inputs) == 1):
        return "post_qkv"
    if u.op is OpKind.HyperConnection and g.attrs[u.op_id]["mode"] == "read" and v.op is OpKind.RMSNorm:
        return "read_norm_quant"
    if u.op is OpKind.RMSNorm:
        if v.op is act or (v.op is OpKind.Linear and not v.state_reads and not v.state_writes
                           and sum(_weight_nbytes(g.weights[w]) for w in v.weights) <= 1 << 20):
            return "read_norm_quant"
    if u.op is OpKind.Linear and v.op in post and (v.op is not act or len(v.inputs) == 1):
        return "post_qkv"
    attrs = g.attrs[u.op_id]
    branch_merge = "branches" in attrs
    if branch_merge or u.op is act and attrs["op"] == "add":
        if v.op is OpKind.RMSNorm or v.op is act and branch_merge:
            return "merge_quant"
    if v.op is act:
        if {"E", "K", "scale"} <= attrs.keys():
            return "router_topk"
        return {OpKind.CausalConv: "conv_res", OpKind.RowReduce: "reduction_elementwise",
                act: "elementwise_chain"}.get(u.op)


def discover_fusion_clusters(spec, overlay=None, *, allow_sibling_fusion=False) -> tuple[FusedOp, ...]:
    """Enumerate maximal local chains. Alternatives may share a producer."""
    g = spec if isinstance(spec, _Graph) else _Graph(spec, overlay, (), False, True, allow_sibling_fusion)

    def users(node):
        return _unique(o for t in node.outputs for o in g.users[t.name] if g.index[o.op_id] not in g.claimed)

    result = []
    interiors = set()
    for i, u in enumerate(g.ops):
        if i in g.claimed or u in interiors:
            continue
        for v in users(u):
            kind = _cluster_kind(g, u, v)
            if not kind or not g.available((u, v)):
                continue
            match = _Match(g, u)
            match.nodes.add(v)
            tail = v
            while len(next_ops := users(tail)) == 1:
                child = next_ops[0]
                if not (child.op is OpKind.ElementwiseAct
                        or kind == "post_qkv" and child.op in (OpKind.PositionalEncode, OpKind.RMSNorm)):
                    break
                if not g.available(match.nodes | {child}):
                    break
                match.nodes.add(child)
                tail = child
            result.append(_region(g, kind, match))
            interiors.update(match.nodes - {u})
    return tuple(result)


def _topological(g, regions):
    """Kahn order of the quotient, including alias hazards as well as SSA."""
    owner = {i: r for r, f in enumerate(regions) for i in f.member_indices}
    outgoing = [set() for _ in regions]
    degree = [0] * len(regions)
    for i, deps in enumerate(g.dependencies):
        dst = owner[i]
        for j in deps:
            src = owner[j]
            if src != dst and dst not in outgoing[src]:
                outgoing[src].add(dst)
                degree[dst] += 1
    ready = [(f.member_indices[0], r) for r, f in enumerate(regions) if not degree[r]]
    heapify(ready)
    ordered = []
    while ready:
        _, r = heappop(ready)
        ordered.append(regions[r])
        for dst in outgoing[r]:
            degree[dst] -= 1
            if not degree[dst]:
                heappush(ready, (regions[dst].member_indices[0], dst))
    return tuple(ordered)


def _plan(g, candidates=None, *, pricing=None, discover_clusters=False, trace=None):
    regions = []

    def take(region):
        priced = pricing and len(region.ops) > 1
        accepted = not priced or pricing.accept(region)
        if trace is not None:
            trace.append((stage, region, pricing.decisions[-1] if priced else None))
        if not accepted:
            return
        regions.append(region)
        g.claimed.update(region.member_indices)

    for stage, rule in enumerate(DEFAULT_FUSION_RULES):
        if rule.name not in g.enabled:
            continue
        for kind in rule.roots:
            roots = g.by_kind[kind] if candidates is None else candidates[rule.name, kind]
            for root in roots:
                if g.index[root.op_id] in g.claimed:
                    continue
                match = _Match(g, root)
                try:
                    getattr(match, rule.name)(root)
                except _Miss:
                    continue
                if g.available(match.nodes):
                    take(_region(g, rule.name, match))
    if discover_clusters:
        proposals = discover_fusion_clusters(g)
        stage = len(DEFAULT_FUSION_RULES)
        if pricing:
            start = len(pricing.decisions)
            proposals = pricing.coordinate(proposals)
            if trace is not None:
                trace.extend((stage, None, row) for row in pricing.decisions[start:])
        stage += 1
        for region in proposals:
            if g.available(region.ops):
                take(region)
    taken = {i for region in regions for i in region.member_indices}
    for i, node in enumerate(g.ops):
        if i not in taken:
            regions.append(_region(g, "op:" + node.op.value, _Match(g, node)))
    ordered = _topological(g, regions)
    if len(ordered) != len(regions):
        if trace is not None:
            raise _Miss
        # Individually convex contractions can jointly create a cycle. Keep
        # the schedulable prefix and expand the stalled suffix to singletons.
        emitted = {i for f in ordered for i in f.member_indices}
        ordered += tuple(_region(g, "op:" + o.op.value, _Match(g, o))
                         for i, o in enumerate(g.ops) if i not in emitted)
        if pricing:
            pricing.rollback(emitted)
    used = {p for f in ordered for p in f.weight_transforms}
    return FusedGraph(g.model, g.overlay, ordered, tuple(p for p in g.transforms.values() if p in used),
                      g.groups, g.bindings, g.enabled, g.ar, g.packed,
                      allow_sibling_fusion=g.allow_sibling_fusion, observations=g.observations)


def _verify_edges(graph, g):
    """Prove coverage, expansion order, effect order and external SSA dominance."""
    seen, ready = set(), set()
    require(type(graph.ops) is tuple, "expected immutable fused operations")
    for f in graph.ops:
        require(type(f) is FusedOp and type(f.member_indices) is tuple and f.member_indices
                and all(type(i) is int and 0 <= i < len(g.ops) for i in f.member_indices)
                and f.member_indices == tuple(sorted(set(f.member_indices)))
                and seen.isdisjoint(f.member_indices), "invalid or duplicate fusion member")
        require(type(f.pattern) is str and type(f.inputs) is tuple and type(f.outputs) is tuple
                and all(type(x) is str for x in f.inputs)
                and all(type(t) is TensorSpec for t in f.outputs)
                and type(f.weight_transforms) is tuple
                and f.ops == tuple(g.ops[i] for i in f.member_indices), "fusion expansion mismatch")
        for i in f.member_indices:
            require(g.dependencies[i] <= seen, "fusion violates topological order")
            seen.add(i)
        require(all(x in ready or x not in g.sources for x in f.inputs), "missing external SSA producer")
        ready.update(t.name for t in f.outputs)
    require(len(seen) == len(g.ops), "incomplete fusion coverage")
    require(all(x not in g.sources or x in ready for b in g.bindings for x in b.values),
            "missing pending commit output")


_KV_STATE_KINDS = frozenset(("kv_ring", "kv_linear", "index_blocks", "index_raw",
                              "delta_state", "conv_hist"))
_ATTN_OPS = frozenset((OpKind.GQAAttention, OpKind.SparseIndexerAttention))
_SCALAR_BYTES = {"bf16": 2, "bfloat16": 2, "fp16": 2, "float16": 2, "f32": 4, "float32": 4,
                 "i32": 4, "u32": 4, "i64": 8, "u64": 8, "i16": 2, "i8": 1, "u8": 1,
                 "fp8": 1, "fp8_e4m3fn": 1}


def _hardware(profile_or_hw) -> HardwareKnowledge:
    hw = profile_or_hw.knowledge if isinstance(profile_or_hw, TargetProfile) else profile_or_hw
    require(type(hw) is HardwareKnowledge, "expected HardwareKnowledge or TargetProfile")
    return hw


def _weight_nbytes(w) -> int:
    if w.placement == "host_ram" or w.tied_to is not None:
        return 0
    if w.codec in CODEC_REGISTRY:
        layout = CODEC_REGISTRY[w.codec]
        if not layout.group_size or w.shape[-1] % layout.group_size == 0:
            return weight_spec_nbytes(w)
    return prod(w.shape) * _SCALAR_BYTES.get(w.codec, 2)


def _expert_banks(g, ops):
    return tuple((_weight_nbytes(g.weights[w]), g.attrs[o.op_id]["E"], g.attrs[o.op_id]["K"])
                 for o in ops if o.op is OpKind.GroupedMoE for w in o.weights
                 if len(g.weights[w].shape) == 3)


def _weight_cost(g, ops):
    """Use the actual pack, including scales and only the routed expert matrices."""
    reads, flops = 0, 0.
    for op in ops:
        attrs = g.attrs[op.op_id]
        for name in op.weights:
            w = g.weights[name]
            if op.op is OpKind.EmbeddingLookup:
                reads += ceil(_weight_nbytes(w) / w.shape[0])
                continue
            share = attrs["K"] / attrs["E"] if op.op is OpKind.GroupedMoE and len(w.shape) == 3 else 1
            reads += ceil(_weight_nbytes(w) * share)
            flops += 2 * prod(w.shape) * share
    return reads, flops


def estimate_model_cache_pressure(spec, profile_or_hw, *, external_cache_pressure_bytes=None,
                                  include_cold_weight_pressure=True) -> CachePressureReport:
    """Measure full-model multi-layer outer-cache pressure from hardware tables only."""
    require(type(spec) is ModelSpec and type(include_cold_weight_pressure) is bool,
            "invalid cache pressure inputs")
    outer = _hardware(profile_or_hw).memory.outer_cache()
    if external_cache_pressure_bytes is None and not include_cold_weight_pressure:
        external_cache_pressure_bytes = 0
    return _cache_pressure(spec, outer.full_hit_bytes if outer else 0, external_cache_pressure_bytes)


def _cache_pressure(spec, outer_cache_bytes, external_cache_pressure_bytes):
    """Derive every model-dependent field from the logical model and cache inputs."""
    pack_bytes = {p.pack_id: sum(_weight_nbytes(w) for w in p.weights) for p in spec.weight_packs}
    model_weight_bytes = sum(pack_bytes.values())
    visit_packs = set()
    round_weight_traffic_bytes = 0
    for v in spec.visits:
        round_weight_traffic_bytes += pack_bytes.get(v.shared_pack_id, 0)
        visit_packs.add(v.shared_pack_id)
        if v.visit_pack_id is not None:
            round_weight_traffic_bytes += pack_bytes.get(v.visit_pack_id, 0)
            visit_packs.add(v.visit_pack_id)
    for pid, size in pack_bytes.items():
        if pid not in visit_packs:
            round_weight_traffic_bytes += size
    total_kv_bytes = sum(s.nbytes for s in spec.state_slots
                         if s.lifetime == "episode" and s.kind in _KV_STATE_KINDS)
    attention_layers = sum(1 for v in spec.visits if any(op.op in _ATTN_OPS for op in v.ops))
    cold_saturated = outer_cache_bytes > 0 and round_weight_traffic_bytes > outer_cache_bytes
    if external_cache_pressure_bytes is None:
        if len(spec.visits) > 1 and cold_saturated:
            external = outer_cache_bytes
        else:
            external = 0
    else:
        require(type(external_cache_pressure_bytes) is int and external_cache_pressure_bytes >= 0,
                "external_cache_pressure_bytes must be a nonnegative integer")
        external = external_cache_pressure_bytes
    headroom = max(0, outer_cache_bytes - external - total_kv_bytes)
    return CachePressureReport(
        model_weight_bytes=model_weight_bytes,
        round_weight_traffic_bytes=round_weight_traffic_bytes,
        total_kv_bytes=total_kv_bytes,
        attention_layers=attention_layers,
        external_cache_pressure_bytes=external,
        outer_cache_bytes=outer_cache_bytes,
        headroom_bytes=headroom,
        cold_weight_saturated=cold_saturated,
    )


def price_fusion_candidate(report, profile_or_hw, *, partials_per_layer_bytes, layers=None,
                           extra_scratch_bytes=0, isolated_speedup_us=0.0) -> CachePressureCost:
    """Price intermediate/partial traffic under full-model multi-layer cache pressure.

    Models cumulative 2 * layers * partials + total_kv + external_cache_pressure_bytes
    against HardwareKnowledge.memory.outer_cache() vs main_level(), including SLC
    eviction amplification when spilled partials displace co-resident KV/weight lines.
    """
    require(type(report) is CachePressureReport, "expected CachePressureReport")
    hw = _hardware(profile_or_hw)
    n_layers = (report.attention_layers or 1) if layers is None else layers
    require(type(partials_per_layer_bytes) is int and partials_per_layer_bytes >= 0
            and type(n_layers) is int and n_layers >= 1
            and type(extra_scratch_bytes) is int and extra_scratch_bytes >= 0
            and type(isolated_speedup_us) in (int, float) and isfinite(isolated_speedup_us),
            "invalid fusion cache pricing inputs")
    cum_partials = 2 * n_layers * partials_per_layer_bytes
    base_demand = report.external_cache_pressure_bytes + report.total_kv_bytes + extra_scratch_bytes
    total_demand = base_demand + cum_partials
    outer = hw.memory.outer_cache()
    main = hw.memory.main_level()
    if outer is None:
        hit_frac = 0.0
        eff_gbs = main.rw_gbs
        partial_us = cum_partials / (1000.0 * main.rw_gbs) if cum_partials else 0.0
        eviction_us = 0.0
        ratio = 0.0
    else:
        cap = outer.full_hit_bytes
        ratio = total_demand / cap
        headroom = max(0, cap - base_demand)
        hit_bytes = min(cum_partials, headroom)
        spill_bytes = cum_partials - hit_bytes
        tail_cap = max(0, outer.partial_hit_tail_bytes - max(cap, base_demand))
        tail_bytes = min(spill_bytes, tail_cap) if outer.tail_gbs is not None else 0
        dram_bytes = spill_bytes - tail_bytes
        hit_frac = (hit_bytes / cum_partials) if cum_partials else (1.0 if headroom > 0 else 0.0)
        partial_us = (
            hit_bytes / outer.rw_gbs
            + (tail_bytes / outer.tail_gbs if tail_bytes else 0.0)
            + dram_bytes / main.rw_gbs
        ) / 1000.0
        eff_gbs = (cum_partials / (1000.0 * partial_us)) if partial_us > 0.0 else (
            outer.rw_gbs if headroom > 0 else main.rw_gbs)
        # Spilled partials written/read through a saturated outer cache displace
        # co-resident KV/weight lines back to main memory (read refill + writeback).
        displaced = min(dram_bytes, report.total_kv_bytes + report.external_cache_pressure_bytes)
        refill_delta = max(0.0, 1.0 / main.read_gbs - 1.0 / outer.read_gbs)
        writeback_delta = max(0.0, 1.0 / main.write_gbs - 1.0 / outer.write_gbs)
        eviction_us = displaced * (refill_delta + 0.5 * writeback_delta) / 1000.0
    net_delta_us = partial_us + eviction_us - float(isolated_speedup_us)
    return CachePressureCost(
        partials_per_layer_bytes=partials_per_layer_bytes,
        layers=n_layers,
        cumulative_partial_traffic_bytes=cum_partials,
        total_cache_demand_bytes=total_demand,
        cache_pressure_ratio=ratio,
        cache_hit_fraction=hit_frac,
        effective_rw_gbs=eff_gbs,
        partial_traffic_us=partial_us,
        slc_eviction_penalty_us=eviction_us,
        net_delta_us=net_delta_us,
        recommended=net_delta_us < 0.0,
    )


def select_model_split_factor(spec, profile_or_hw, *, candidates=(1, 2, 4, 8, 16),
                              partial_bytes_per_split_per_layer, isolated_layer_us,
                              layers=None, extra_scratch_bytes=0,
                              external_cache_pressure_bytes=None,
                              include_cold_weight_pressure=True) -> tuple[int, CachePressureCost]:
    """Minimize full-model latency relative to the first candidate.

    isolated_layer_us excludes partial traffic, including spills and eviction costs.
    """
    require(candidates and all(type(s) is int and s >= 1 for s in candidates)
            and type(partial_bytes_per_split_per_layer) is int and partial_bytes_per_split_per_layer >= 0
            and callable(isolated_layer_us), "invalid split-factor query")
    report = estimate_model_cache_pressure(
        spec, profile_or_hw,
        external_cache_pressure_bytes=external_cache_pressure_bytes,
        include_cold_weight_pressure=include_cold_weight_pressure,
    )
    return _select_split(report, profile_or_hw, candidates, partial_bytes_per_split_per_layer,
                         isolated_layer_us, layers, extra_scratch_bytes)


def _select_split(report, profile_or_hw, candidates, partial_bytes_per_split_per_layer,
                  isolated_layer_us, layers=None, extra_scratch_bytes=0):
    n_layers = (report.attention_layers or 1) if layers is None else layers
    for i, s in enumerate(candidates):
        iso = float(isolated_layer_us(s)) * n_layers
        require(isfinite(iso) and iso >= 0.0, "nonfinite isolated_layer_us")
        partials = 0 if s == 1 else s * partial_bytes_per_split_per_layer
        cost = price_fusion_candidate(
            report, profile_or_hw,
            partials_per_layer_bytes=partials,
            layers=n_layers,
            extra_scratch_bytes=extra_scratch_bytes,
        )
        total = iso + cost.partial_traffic_us + cost.slc_eviction_penalty_us
        if i == 0:
            base_total = total
        if i == 0 or total < best_total:
            best_split, best_cost, best_total = s, cost, total
    delta = best_total - base_total
    return best_split, replace(best_cost, net_delta_us=delta, recommended=delta <= 0.0)


    return best_split, replace(best_cost, net_delta_us=delta, recommended=delta <= 0.0)


class _Pricing:
    """Price structural proposals before backend tile selection."""

    def __init__(self, g: _Graph, profile: cost.FusionCostProfile, hw, pressure: CachePressureReport | None,
                 prefill_rows=None, *, workload: FusionWorkload | None = None):
        self.g, self.profile, self.hw, self.pressure = g, profile, hw, pressure
        self.workload = workload or (FusionWorkload(active_m=prefill_rows, phase="prefill")
                                     if prefill_rows is not None else None)
        self.prefill_rows = self.workload.rows if self.workload else None
        self.pressure_bytes = self.workload.external_pressure_bytes if self.workload else 0
        self.decisions = []
        self.attention_costs = {}
        self.tensors = {t.name: t for o in g.ops for t in o.outputs}

    @staticmethod
    def row_bytes(t: TensorSpec) -> int:
        return prod(t.shape[2:]) * _SCALAR_BYTES.get(t.dtype, 2)

    def _input_bytes(self, inputs):
        return sum(self.row_bytes(self.tensors[x]) for x in inputs if x in self.tensors)

    def footprint(self, ops, inputs, outputs) -> cost.KernelFootprint:
        return kernel_schedule(ops, outputs, _weight_cost(self.g, ops), self.workload,
                               self.profile, self._input_bytes(inputs),
                               expert_banks=_expert_banks(self.g, ops)).kernels[0]

    def _qkv(self, region, cliff):
        """Identify roles from attention ports without changing pack or output order."""
        g = self.g
        ports = {}
        for node in region.ops:
            if len(node.outputs) != 1:
                return None
            t = node.outputs[0]
            w = g.weights[node.weights[0]]
            if t.shape[-1] != w.shape[0] or t.layout != "row_major" or t.strides[-1] != 1:
                return None
            name = t.name
            for kind in (OpKind.RMSNorm, OpKind.PositionalEncode):
                users = g.users[name]
                if len(users) == 1 and users[0].op is kind:
                    step = users[0]
                    if step.inputs[0] != name or len(step.outputs) != 1:
                        return None
                    if kind is OpKind.PositionalEncode and g.attrs[step.op_id]["mode"] != "rope":
                        return None
                    name = step.outputs[0].name
            ports[name] = w
        for name in ports:
            for attn in g.users[name]:
                if attn.op is not OpKind.GQAAttention or attn.inputs[0] != name:
                    continue
                k, v = attn.inputs[1:3]
                commit = g.sources.get(k)
                if commit and commit.op is OpKind.KVQuantCommit:
                    if tuple(t.name for t in commit.outputs) != (k, v):
                        continue
                    k, v = commit.inputs[:2]
                if set(ports) != {name, k, v} or len(ports) != 3:
                    continue
                q, key, value = ports[name], ports[k], ports[v]
                sizes = tuple(map(_weight_nbytes, (q, key, value)))
                x = self.tensors.get(region.ops[0].inputs[0])
                if (key.shape != value.shape or not all(sizes) or x is None
                        or x.shape[-1] != q.shape[1] or x.strides[-1] != 1
                        or x.layout != "row_major" or x.dtype not in ("bf16", "fp16")
                        or x.dtype != region.ops[0].outputs[0].dtype):
                    return None
                return cost.select_qkv(self.profile, self.prefill_rows, q.shape[1], q.shape[0],
                                       key.shape[0], sizes, math_dtype=x.dtype, residency=cliff,
                                       pressure_bytes=self.pressure_bytes)
        return None

    def price(self, region: FusedOp) -> tuple[bool, float, str]:
        p = self.profile
        candidate = physical_footprint(region, self.workload, None, p,
                                       input_row_bytes=self._input_bytes(region.inputs))
        fused, = candidate.kernels
        exports = {t.name for t in region.outputs}
        internal = {t.name for o in region.ops for t in o.outputs if t.name not in exports}
        middle_row = self._input_bytes(internal)
        middle = middle_row * (self.prefill_rows or 1)
        # The round trip pays for one store and one reload per internal edge.
        # Leave additional consumers' reads in their standalone bodies.
        prepaid = internal.copy()
        def reads(op):
            for name in op.inputs:
                if name in prepaid:
                    prepaid.remove(name)
                else:
                    yield name

        parts = tuple(self.footprint((o,), reads(o), (t for t in o.outputs if t.name not in internal))
                      for o in region.ops)
        base = max(parts, key=lambda fp: (fp.tg_mem_bytes, fp.regs_per_thread))
        cliff = cost.check_residency_cliff(base, fused, p)
        if not cliff.fused_occ.feasible:
            # Infinite times are forbidden in immutable descriptors.
            return False, 0., cliff.reason
        if not all(cost.compute_occupancy(fp, p).feasible for fp in parts):
            return False, 0., "infeasible standalone launch"
        if self.prefill_rows and region.pattern == "fanout_linear" and len(region.ops) == 3:
            decision = self._qkv(region, cliff)
            if decision is not None:
                return decision.choice == "fused", -decision.saving_us, decision.reason
        extra = 0.
        if any(o.op in _ATTN_OPS for o in region.ops) and self.pressure:
            partials = sum(self.row_bytes(t) for o in region.ops if o.op in _ATTN_OPS for t in o.outputs)
            traffic = price_fusion_candidate(self.pressure, self.hw,
                                             partials_per_layer_bytes=partials * (self.prefill_rows or 1))
            extra = traffic.net_delta_us / traffic.layers
        io = replace(candidate.io_accounting,
                     materialized_read_bytes=sum(fp.dram_read_bytes for fp in parts) + middle,
                     materialized_write_bytes=sum(fp.dram_write_bytes for fp in parts) + middle)
        capacity = self.workload.capacity_rows if self.workload else 1
        baseline = replace(candidate, kernels=parts, intermediate_bytes=middle, io_accounting=io,
                           peak_live_bytes=candidate.peak_live_bytes + middle_row * capacity)
        delta = price_realizations(baseline, candidate, p, pressure_bytes=self.pressure_bytes,
                                   candidate_extra_us=extra)
        if cliff.rollback_recommended:
            return False, delta.delta_us, cliff.reason
        return delta.accepted, delta.delta_us, "profitable" if delta.accepted else "below saving threshold"

    def accept(self, region):
        decision = self.price(region)
        self.decisions.append((region.fused_id, *decision))
        return decision[0]

    def rollback(self, emitted):
        for i, (name, ok, delta, _) in enumerate(self.decisions):
            if ok and self.g.index[name] not in emitted:
                self.decisions[i] = (name, False, delta, "cyclic contraction")

    def coordinate(self, proposals):
        """Charge setup once for all consumers sharing a local producer."""
        groups = defaultdict(list)
        for f in proposals:
            groups[f.fused_id].append(f)
        result = []
        for name, alternatives in groups.items():
            if len(alternatives) == 1:
                result.extend(alternatives)
                continue
            options, prices = [], {}
            for f in alternatives:
                consumer = f.ops[1].op_id
                prices[consumer] = ok, delta, reason = self.price(f)
                options.append(cost.ConsumerOption(consumer, "separate", max(0., -delta)))
                if ok or reason == "below saving threshold":
                    options.append(cost.ConsumerOption(consumer, "inline", max(0., delta), frozenset((name,))))
            _, choices, _ = cost.select_coordinated_producers({name: self.profile.issue_us}, options)
            chosen = [f for f in alternatives if choices[f.ops[1].op_id] == "inline"]
            for consumer, choice in choices.items():
                if choice == "separate":
                    ok, delta, reason = prices[consumer]
                    self.decisions.append((name, False, delta, "shared setup cost" if ok else reason))
            if chosen and len({f.pattern for f in chosen}) == 1:
                match = _Match(self.g, chosen[0].ops[0])
                match.nodes.update(o for f in chosen for o in f.ops)
                if self.g.available(match.nodes):
                    result.append(_region(self.g, chosen[0].pattern, match))
            # Keep single branches as fallbacks if a joint contraction
            # crosses a resource cliff or would violate convexity.
            if len(chosen) > 1:
                result.extend(sorted(chosen, key=lambda f: prices[f.ops[1].op_id][1]))
        return result

    def attention(self, rewrite, plan: PrefusionPlan):
        p = self.profile
        attrs = self.g.attrs[rewrite.op_ids[0]]
        heads, dim = attrs.get("H", 1), attrs.get("HD", self.g.model.d_model)
        # A decode width changes both work and the number of independent
        # head tiles. A concrete observation contract takes precedence.
        width = plan.regime.removeprefix("decode_m")
        rows = 1
        if width != plan.regime and width.isdecimal() and len(width) <= 3:
            rows = max(1, int(width))
        context = self.g.model.max_len
        if isinstance(plan.contract, ObservableContract):
            rows = plan.contract.n * plan.contract.streams
            context = plan.contract.prefix + plan.contract.n
        if self.workload:
            rows = self.workload.rows
            context = self.workload.context or context
        context = min(attrs.get("window") or context, context)
        shape = pricing_cache_key((heads, dim, rows, context, attrs.get("KV", heads)), p, self.workload)
        if shape in self.attention_costs:
            return self.attention_costs[shape]
        work = max(4 * context * dim * attrs.get("KV", heads) / (1000 * p.dram_read_gbs),
                   4 * context * dim * heads / (1e6 * max(p.vector_tflops, 1e-9)))
        work *= rows
        grid = heads * rows
        partial = 4 * (dim + 2) * grid

        def isolated(s):
            return cost.split_cost_us(work, grid * s, 0, 0., p) + p.issue_us + p.raw_barrier_us

        factors = (2, 4, 8, 16, 32)
        if self.pressure:
            split, traffic = _select_split(self.pressure, self.hw, factors, partial, isolated)
            cascade = isolated(split) + (traffic.partial_traffic_us + traffic.slc_eviction_penalty_us) / traffic.layers
        else:
            cascade = min(cost.split_cost_us(work, grid * s, partial // grid, 0., p) for s in factors)
        strategy, unified, cascade = cost.select_kv_attention_strategy(
            work, cascade, split_k=grid, profile=p)
        result = rewrite.rule, strategy, min(unified, cascade)
        self.attention_costs[shape] = result
        return result


def fuse_model(spec, overlay=None, *, enabled_rules=None, disabled_rules=(),
               ar_inplace=False, pack_state_slabs=True, profile_or_hw=None,
               external_cache_pressure_bytes=None, registry=None, allow_sibling_fusion=None,
               cost_guided=False, prefusion: PrefusionPlan | None = None, discover_clusters=None,
               cost_profile=None, proof_carrying_verify=False, workload: FusionWorkload | None = None,
               prefill_rows=None) -> FusedGraph:
    """Select disjoint matches by priority, then emit in dependency order.

    In-place execution permits a consumer to elide already-applied updates.
    Keep the logical commit edges intact for expansion and provenance checks.
    When profile_or_hw is supplied, attach full-model multi-layer outer-cache pressure.
    Supply workload for explicit pricing, or prefill_rows for a single prefill cohort.
    """
    if prefusion is not None:
        verify_prefusion(spec, prefusion)
    return _fuse_verified(spec, overlay, bindings=None, enabled_rules=enabled_rules,
                          disabled_rules=disabled_rules, ar_inplace=ar_inplace,
                          pack_state_slabs=pack_state_slabs, profile_or_hw=profile_or_hw,
                          external_cache_pressure_bytes=external_cache_pressure_bytes,
                          registry=registry, allow_sibling_fusion=allow_sibling_fusion,
                          cost_guided=cost_guided, prefusion=prefusion,
                          discover_clusters=discover_clusters, cost_profile=cost_profile,
                          proof_carrying_verify=proof_carrying_verify, workload=workload,
                          prefill_rows=prefill_rows)


def effective_workload(workload, contract, pressure):
    if workload is None and isinstance(contract, ObservableContract):
        workload = FusionWorkload(batch=contract.streams, active_m=contract.n, streams=contract.streams,
                                  capacity_m=contract.n, context=contract.prefix + contract.n,
                                  phase=contract.mode)
    if pressure and not (workload and workload.external_pressure_bytes):
        workload = replace(workload or FusionWorkload(), external_pressure_bytes=pressure)
    return workload


def _fuse_verified(spec, overlay=None, *, bindings, full_model=None, trace=None, contract=None,
                   enabled_rules=None, disabled_rules=(), ar_inplace=False, pack_state_slabs=True,
                   profile_or_hw=None, external_cache_pressure_bytes=None, registry=None,
                   allow_sibling_fusion=None, cost_guided=False, prefusion=None,
                   discover_clusters=None, cost_profile=None, proof_carrying_verify=False,
                   workload=None, prefill_rows=None):
    if allow_sibling_fusion is None:
        allow_sibling_fusion = cost_guided
    if discover_clusters is None:
        discover_clusters = cost_guided
    require(all(type(b) is bool for b in (cost_guided, discover_clusters, proof_carrying_verify)),
            "invalid planner policy")
    observed = {x for x, mask in getattr(getattr(prefusion, "contract", None), "roots", ()) if mask}
    exports = tuple(t.name for o in spec.ops for t in o.outputs if t.name in observed) if observed else ()
    g = _Graph(spec, overlay, _rules(enabled_rules, disabled_rules), ar_inplace, pack_state_slabs,
               allow_sibling_fusion, registry, bindings=bindings, observations=exports)
    source = full_model or spec
    pressure = pricing = None
    variants = ()
    if prefill_rows is not None:
        require(workload is None, "conflicting workload and prefill_rows")
        workload = FusionWorkload(active_m=prefill_rows, phase="prefill")
    if workload and workload.external_pressure_bytes:
        external_cache_pressure_bytes = workload.external_pressure_bytes
    if profile_or_hw is not None:
        pressure = estimate_model_cache_pressure(
            source, profile_or_hw, external_cache_pressure_bytes=external_cache_pressure_bytes)
    if cost_guided:
        target = cost_profile or profile_or_hw or SYNTHETIC_M5U_PROFILE
        profile = cost.load_fusion_cost_profile(target)
        hw = profile_or_hw or (None if isinstance(target, cost.FusionCostProfile) else target)
        if hw and pressure is None:
            pressure = estimate_model_cache_pressure(source, hw,
                                                      external_cache_pressure_bytes=external_cache_pressure_bytes)
        contract = (getattr(prefusion, "contract", None) or contract
                    or getattr(overlay, "observable_contract", None))
        workload = effective_workload(workload, contract, external_cache_pressure_bytes)
        pricing = _Pricing(g, profile, hw, pressure, workload=workload)
        if prefusion:
            variants = tuple(pricing.attention(r, prefusion) for r in prefusion.variant_choices
                             if r.rule == "unified_kv_range" and r.op_ids[0] in g.index)
    fences = g.claimed.copy()
    result = _plan(g, pricing=pricing, discover_clusters=discover_clusters, trace=trace)
    result = replace(result, cache_pressure=pressure, cost_guided=cost_guided,
                     prefusion_digest=prefusion.digest if prefusion else "",
                     cost_decisions=tuple(pricing.decisions) if pricing else (),
                     variant_selections=variants)
    _verify_edges(result, g)
    if proof_carrying_verify and bindings is None:
        verify_fused_graph(result, proof_carrying=True, registry=registry)
    elif proof_carrying_verify:
        g.claimed = fences
        _prove_partition(result, g)
    return result


def _region_labels(graph):
    labels = [0] * sum(len(region.ops) for region in graph.ops)
    for label, region in enumerate(graph.ops):
        for i in region.member_indices:
            labels[i] = label
    return tuple(labels)


def _lift_partition(quotient, graph, materialize):
    """Relocate compact ordinals. Only a witnessed stream norm may cross a cut."""
    spec, table = quotient.spec, quotient.table
    n = len(spec.visits)
    require(graph.model is quotient.compact and len(graph.model.visits) == table.key_count
            and table.visit_count == len(table.key_ids) == len(table.template_ids) == n
            and all(type(i) is int and 0 <= i < n and table.key_ids[i] == k
                    for k, i in enumerate(table.representatives))
            and all(type(k) is int and 0 <= k < table.key_count
                    and 0 <= table.template_ids[i] < table.template_count
                    and table.template_ids[i] == table.template_ids[table.representatives[k]]
                    and len(spec.visits[i].ops) == len(spec.visits[table.representatives[k]].ops)
                    for i, k in enumerate(table.key_ids)), "invalid template partition indices")
    compact = _region_labels(graph)
    outgoing = set()
    recipes = {}

    def recipe(start, stop):
        # Preserve Kahn order. Non-contiguous clusters need not appear in
        # first-member order, even within a single representative.
        local = {label: i for i, label in enumerate(sorted(set(compact[start:stop])))}
        offsets = tuple(map(local.__getitem__, compact[start:stop]))
        return offsets, tuple(local)

    def record(key, ops, previous, start):
        stop = start + len(ops)
        _need(ops)
        normal = recipe(start, stop)
        for label in normal[1]:
            indices = graph.ops[label].member_indices
            if indices[0] < start:
                _need(indices[-2:] == (start - 1, start))
                _need(ops[0].op is OpKind.RMSNorm and ops[0].inputs == (previous.outputs[0].name,))
            if indices[-1] >= stop:
                _need(indices[-2:] == (stop - 1, stop))
                outgoing.add(key)
        crossed = graph.ops[compact[start]].member_indices[0] < start
        trimmed = None
        if crossed or (ops[0].op is OpKind.RMSNorm and len(ops) > 1
                       and graph.ops[compact[start]].pattern == "hc_read"
                       and compact[start] == compact[start + 1]
                       and not any(o.op is OpKind.RMSNorm and ops[0].inputs[0] in o.inputs
                                   for o in ops[1:])):
            trimmed = recipe(start + 1, stop)
        recipes[key] = (None if crossed else normal), trimmed
        return ops[-1], stop

    previous, cursor = record(-1, spec.pre_ops, None, 0)
    for index, visit in zip(sorted(table.representatives), graph.model.visits, strict=True):
        previous, cursor = record(table.key_ids[index], visit.ops, previous, cursor)
    record(-2, graph.model.post_ops, previous, cursor)

    labels, stitches, origins = [], [], []
    count = 0

    def append(key, ops, previous, prior_key):
        nonlocal count
        crossed = prior_key in outgoing
        if crossed:
            _need(ops[0].op is OpKind.RMSNorm and ops[0].inputs == (previous.outputs[0].name,))
            stitches.append(len(labels))
            labels.append(labels[-1])
        pattern = recipes[key][crossed]
        _need(pattern is not None)
        offsets, source = pattern
        labels.extend(count + i for i in offsets)
        if materialize:
            origins.extend(source)
        count += len(source)
        return ops[-1]

    previous = append(-1, spec.pre_ops, None, None)
    prior_key = -1
    for key, visit in zip(table.key_ids, spec.visits, strict=True):
        previous = append(key, visit.ops, previous, prior_key)
        prior_key = key
    append(-2, spec.post_ops, previous, prior_key)
    require(len(labels) == len(spec.ops) and all(0 <= label < count for label in labels)
            and (not materialize or len(origins) == count), "invalid template partition coverage")
    return tuple(labels), tuple(stitches), origins


def _relocations(q, graph, trace, prefusion):
    """Order proposal effects by rule pass, then by original program position.

    Even rejected proposals can reserve a pack number. Preserve those events
    separately from the accepted partition and the coordinated cost rows.
    """
    t = q.table
    spans = {o.op_id: (i, 0) for i, o in enumerate(graph.model.pre_ops)}
    starts = {}
    cursor = len(graph.model.pre_ops)
    for i in sorted(t.representatives):
        key = t.key_ids[i]
        starts[key] = cursor
        for o in q.spec.visits[i].ops:
            spans[o.op_id] = cursor, key + 1
            cursor += 1
    for i, o in enumerate(graph.model.post_ops):
        spans[o.op_id] = cursor + i, -1
    scopes = [(0, 0), *((k + 1, start - starts[k]) for k, start in zip(t.key_ids, t.op_starts)),
              (-1, t.op_stops[-1] - cursor)]
    events = defaultdict(list)
    for stage, f, row in trace:
        pos, scope = spans[f.fused_id if f else row[0]]
        packs = []
        if f and f.weight_transforms:
            weights = {w: (i, j) for i, o in zip(f.member_indices, f.ops)
                       for j, w in enumerate(o.weights)}
            packs = [(p.kind, tuple(map(weights.__getitem__, p.sources))) for p in f.weight_transforms]
        if packs or row:
            events[stage, scope].append((pos, tuple(packs), row))
    stages = sorted({stage for stage, _ in events})
    replay = tuple((offset, pos, packs, row) for stage in stages for scope, offset in scopes
                   for pos, packs, row in events.get((stage, scope), ()))
    variants = ()
    if graph.variant_selections:
        choices = (r for r in prefusion.variant_choices if r.rule == "unified_kv_range"
                   and r.op_ids[0] in spans)
        by_scope = defaultdict(list)
        for r, choice in zip(choices, graph.variant_selections, strict=True):
            by_scope[spans[r.op_ids[0]][1]].append(choice)
        variants = tuple(choice for scope, _ in scopes for choice in by_scope[scope])
    return replay, variants


def _expand_partition(spec, bindings, result, prefusion):
    """Instantiate winning regions, without rediscovering or pricing proposals."""
    graph = result.compact_graph
    origins, replay, variants = result._trace
    observed = {x for x, mask in getattr(getattr(prefusion, "contract", None), "roots", ()) if mask}
    exports = tuple(t.name for o in spec.ops for t in o.outputs if t.name in observed) if observed else ()
    g = _Graph(spec, None, graph.enabled_rules, graph.ar_inplace, graph.pack_state_slabs,
               graph.allow_sibling_fusion, bindings=bindings, observations=exports)
    decisions = []
    for offset, pos, packs, row in replay:
        for kind, addresses in packs:
            g.transform(kind, tuple(g.ops[offset+i].weights[j] for i, j in addresses))
        if row:
            decisions.append((g.ops[offset+pos].op_id, *row[1:]))
    members = [[] for _ in origins]
    for i, label in enumerate(result.region_labels):
        members[label].append(i)
    regions = []
    for origin, indices in zip(origins, members, strict=True):
        f = graph.ops[origin]
        nodes = tuple(g.ops[i] for i in indices)
        match = _Match(g, nodes[0])
        match.nodes.update(nodes)
        if f.pattern == "batched_state_commit":
            match.batched_state_commit(nodes[0])
        elif f.attrs or f.weight_transforms:
            _need(len(f.ops) == len(nodes))
            weights = {x: y for a, b in zip(f.ops, nodes) for x, y in zip(a.weights, b.weights)}
            names = {x.name: y.name for a, b in zip(f.ops, nodes) for x, y in zip(a.outputs, b.outputs)}
            match.attrs = {k: (weights if k.endswith("_weight") else names)[x] for k, x in f.attrs}
            match.packs = [(p.kind, tuple(map(weights.__getitem__, p.sources))) for p in f.weight_transforms]
        regions.append(_region(g, f.pattern, match))
    ordered = _topological(g, regions)
    _need(len(ordered) == len(regions))
    used = {p for f in ordered for p in f.weight_transforms}
    expanded = replace(graph, model=spec, ops=ordered, observations=exports,
                       weight_transforms=tuple(p for p in g.transforms.values() if p in used),
                       state_groups=g.groups, commit_bindings=bindings, cost_decisions=tuple(decisions),
                       variant_selections=variants)
    _verify_edges(expanded, g)
    _prove_partition(expanded, g)
    return expanded


def _fuse_quotient(quotient, bindings, *, materialize=False, **options):
    trace = []
    compact = quotient.compact
    graph = _fuse_verified(compact, bindings=compact.commit_bindings, full_model=quotient.spec,
                           trace=trace, **options)
    labels, links, origins = _lift_partition(quotient, graph, True)
    prefusion = options.get("prefusion")
    replay, variants = _relocations(quotient, graph, trace, prefusion)
    result = TemplateFusionResult(labels, links, False, None, graph, (tuple(origins), replay, variants))
    if materialize:
        expanded = _expand_partition(quotient.spec, bindings, result, prefusion)
        result = replace(result, graph=expanded, region_labels=_region_labels(expanded))
    return result


def _scoped_verified(q, bindings, *, materialize, overlay=None, **options):
    options["contract"] = q.contract
    if overlay is None and not q.used_fallback:
        try:
            return _fuse_quotient(q, bindings, materialize=materialize, **options)
        except _Miss:
            pass
    graph = _fuse_verified(q.spec, overlay, bindings=bindings, **options)
    return TemplateFusionResult(_region_labels(graph), (), True, graph, graph)


def fuse_model_template_scoped(spec, overlay=None, *, enabled_rules=None, disabled_rules=(),
                               ar_inplace=False, pack_state_slabs=True, profile_or_hw=None,
                               external_cache_pressure_bytes=None, quotient=None, contract=None,
                               materialize=False, cost_guided=False, discover_clusters=None,
                               allow_sibling_fusion=None, cost_profile=None, prefusion=None,
                               proof_carrying_verify=False, allow_pack_closure=False,
                               workload: FusionWorkload | None = None) -> TemplateFusionResult:
    """Validate public inputs before entering the shared template planner."""
    from .causal_slice import TemplateQuotient, _verified_quotient

    require(type(materialize) is bool, "invalid materialization option")
    if quotient is not None:
        require(type(quotient) is TemplateQuotient, "invalid template quotient")
        quotient.checked(spec, contract)
        contract = quotient.contract
    if prefusion is not None:
        verify_prefusion(spec, prefusion)
        if prefusion.contract is not None:
            require(contract is None or contract == prefusion.contract, "detached observation scope")
            contract = prefusion.contract
    # Preserve the original structural API's explicit fallback for optioned
    # calls. Prepared and priced calls admit those policies on the quotient.
    legacy = not (allow_pack_closure or cost_guided or prefusion or discover_clusters
                  or allow_sibling_fusion is not None or cost_profile or profile_or_hw)
    reason = "legacy options" if legacy and (ar_inplace or not pack_state_slabs
             or enabled_rules is not None or disabled_rules != ()) else ""
    if quotient is not None and quotient.used_fallback and not allow_pack_closure:
        reason = quotient.table.fallback_reason
    # checked() replays the process-local seal over every source and compact
    # column. Its constructor already verified even the dropped visits.
    if quotient is not None and not quotient.used_fallback and not reason:
        bindings = spec.commit_bindings or derive_commit_bindings(spec)
        if quotient.visit_args or (legacy and not any(
                v.ops[-1].op is OpKind.HyperConnection for v in quotient.compact.visits)):
            q = quotient
        else:
            q = _verified_quotient(spec, bindings, contract, allow_pack_closure=True,
                                   table=quotient.table)
    else:
        bindings = derive_commit_bindings(spec)
        q = _verified_quotient(spec, bindings, contract, allow_pack_closure=True,
                               fallback_reason=reason)
    return _scoped_verified(q, bindings, materialize=materialize, overlay=overlay,
                            enabled_rules=enabled_rules, disabled_rules=disabled_rules,
                            ar_inplace=ar_inplace, pack_state_slabs=pack_state_slabs,
                            profile_or_hw=profile_or_hw, cost_guided=cost_guided,
                            external_cache_pressure_bytes=external_cache_pressure_bytes,
                            allow_sibling_fusion=allow_sibling_fusion, cost_profile=cost_profile,
                            discover_clusters=discover_clusters, prefusion=prefusion,
                            proof_carrying_verify=proof_carrying_verify, workload=workload)


def _pure(value, seen=None):
    # The logical verifier deliberately has no dependency on this layer.
    # The graph holds every descriptor alive for this one traversal.
    if seen is None:
        seen = set()
    if type(value) in (FusedGraph, FusedOp, StateLayoutGroup, WeightTransformSpec,
                       CachePressureReport, CachePressureCost):
        for field in fields(value):
            _pure(getattr(value, field.name), seen)
    elif type(value) is tuple:
        for item in value:
            _pure(item, seen)
    else:
        _check_pure_descriptor(value, seen)


def _prove_region(g, f):
    """Rebuild a local expansion without assuming anything about selection order."""
    ids = set(f.member_indices)
    root = f.ops[0]
    match = _Match(g, root)
    if len(ids) > 1:
        require(g.available(f.ops) and all(o.op is not OpKind.TreeVerifyCommit for o in f.ops),
                "nonconvex or fenced fusion")
        require(sum(o.op in _ATTN_OPS or o.op in (OpKind.GroupedMoE, OpKind.GatedDeltaNet)
                    for o in f.ops) <= 1, "multiple macro kernels")
    if f.pattern in _CLUSTERS:
        require(len(ids) > 1, "empty cluster")
        # Branches share the first producer. Each subsequent operation is
        # either a typed first edge or a local continuation of an earlier one.
        trailing = {OpKind.ElementwiseAct}
        if f.pattern == "post_qkv":
            trailing.update((OpKind.PositionalEncode, OpKind.RMSNorm))
        for node in f.ops[1:]:
            parents = {g.sources.get(x) for x in node.inputs}
            require((root in parents and _cluster_kind(g, root, node) == f.pattern)
                    or (node.op in trailing and (parents & match.nodes) - {root}),
                    "invalid cluster edge")
            match.nodes.add(node)
    elif f.pattern != "op:" + root.op.value:
        require(f.pattern in g.enabled, "unknown or disabled fusion rule")
        # Restrict optional tails to the proposed region. All mandatory
        # operands, pack roles and explicit exports are still re-derived.
        g.scope = ids
        if f.pattern == "fanout_linear":
            try:
                _need(len(ids) > 1)
                match.pack(f.ops, mixed=True)
                match.nodes.update(f.ops)
            except _Miss:
                require(False, "invalid projection fanout")
        else:
            roots = next(r.roots for r in DEFAULT_FUSION_RULES if r.name == f.pattern)
            for node in reversed(f.ops):
                if node.op not in roots:
                    continue
                match = _Match(g, node)
                try:
                    getattr(match, f.pattern)(node)
                except _Miss:
                    continue
                if match.nodes == set(f.ops):
                    break
            else:
                require(False, "invalid fusion operands")
        g.scope = None
    expected = _region(g, f.pattern, match)
    # Transform names are assigned globally, independently of topological order.
    require(len(f.weight_transforms) == len(expected.weight_transforms)
            and all(type(p) is WeightTransformSpec and replace(p, target_name=q.target_name) == q
                    and all(w in f.weights for w in p.sources)
                    for p, q in zip(f.weight_transforms, expected.weight_transforms)),
            "invalid region weight layout")
    require(f == replace(expected, weight_transforms=f.weight_transforms),
            "invalid region expansion, exports or effects")


def _prove_partition(graph, g):
    require(graph.enabled_rules == g.enabled and graph.state_groups == g.groups
            and graph.commit_bindings == g.bindings, "invalid rule set, slabs or pending bindings")
    require(len(_topological(g, graph.ops)) == len(graph.ops), "cyclic region partition")
    require(not graph.prefusion_digest or (len(graph.prefusion_digest) == 64 and
            all(c in "0123456789abcdef" for c in graph.prefusion_digest)), "invalid prefusion digest")
    for row in graph.cost_decisions:
        require(type(row) is tuple and len(row) == 4 and type(row[0]) is str and row[0] in g.index
                and type(row[1]) is bool and type(row[2]) in (int, float) and type(row[3]) is str
                and (not row[1] or row[2] < 0), "invalid cost decision")
    for row in graph.variant_selections:
        require(type(row) is tuple and len(row) == 3 and row[0] == "unified_kv_range"
                and row[1] in ("cascade", "unified") and type(row[2]) in (int, float) and row[2] >= 0,
                "invalid variant selection")
    last_interval = 0
    for region in graph.ops:
        interval = g.interval[region.member_indices[0]]
        require(interval >= last_interval, "region moved across a fence")
        last_interval = interval
        _prove_region(g, region)
    packs = graph.weight_transforms
    require(type(packs) is tuple and all(type(p) is WeightTransformSpec and type(p.target_name) is str
            and p.target_name and p.target_name not in g.weights for p in packs)
            and len({p.target_name for p in packs}) == len(packs)
            and set(packs) == {p for f in graph.ops for p in f.weight_transforms},
            "invalid weight transform inventory")


def verify_fused_graph(graph, *, proof_carrying: bool = False, registry=None) -> None:
    """Verify a supplied descriptor independently of its construction history."""
    require(type(graph) is FusedGraph and type(graph.enabled_rules) is tuple,
            "expected a frozen fused graph")
    _pure(graph)
    require(type(graph.cost_guided) is bool and type(graph.prefusion_digest) is str
            and type(graph.cost_decisions) is tuple and type(graph.variant_selections) is tuple
            and type(proof_carrying) is bool, "invalid fusion metadata")
    g = _Graph(graph.model, graph.overlay, _rules(graph.enabled_rules, ()),
               graph.ar_inplace, graph.pack_state_slabs, graph.allow_sibling_fusion, registry,
               observations=graph.observations)
    if graph.cache_pressure is not None:
        cp = graph.cache_pressure
        require(type(cp) is CachePressureReport
                and all(type(n) is int and n >= 0 for n in (
                    cp.model_weight_bytes, cp.round_weight_traffic_bytes, cp.total_kv_bytes,
                    cp.attention_layers, cp.external_cache_pressure_bytes, cp.outer_cache_bytes,
                    cp.headroom_bytes))
                and type(cp.cold_weight_saturated) is bool
                and cp == _cache_pressure(graph.model, cp.outer_cache_bytes, cp.external_cache_pressure_bytes),
                "invalid cache pressure report")
    _verify_edges(graph, g)
    if (proof_carrying or graph.cost_guided or graph.prefusion_digest or graph.allow_sibling_fusion
            or graph.cost_decisions or graph.variant_selections
            or any(f.pattern in _CLUSTERS for f in graph.ops)):
        _prove_partition(graph, g)
        return
    # Replay structural selection to certify operand roles, all region
    # boundaries (including skip edges), transform ordering and slab layouts.
    require(replace(graph, cache_pressure=None) == _plan(g),
            "incorrect fused region, external bindings or layout")


__all__ = ("FusionRule", "WeightTransformSpec", "StateLayoutGroup", "FusedOp", "FusedGraph",
           "CachePressureReport", "CachePressureCost", "DEFAULT_FUSION_RULES",
           "estimate_model_cache_pressure", "price_fusion_candidate", "select_model_split_factor",
           "fuse_model", "verify_fused_graph", "discover_fusion_clusters",
           "TemplateFusionResult", "fuse_model_template_scoped")
