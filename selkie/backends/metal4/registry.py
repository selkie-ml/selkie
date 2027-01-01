"""Metal 4 region dispatch. Registries are values, so extensions stay local to a compile."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from itertools import accumulate
from math import prod

import numpy as np

from ...contracts import require
from ...lower.execution_plan import BufferSlot, StorageClass
from ...lower.fusion import FusedOp
from ...ops import OpKind, normalize_op_attrs
from ...rope import rope_spec_from_op
from ..metal_common import headers
from .glue_kernels import emit_glue, rope_helpers
from . import qwen4_kernels as kernels
from . import qwen4_plan as _native
from .projection import (
    EmitContext, PhysicalWeightDesc, _G_FP8, _g_columns, _g_dot, _g_float, _g_helpers,
    _g_in, _g_linear, _g_out, _g_project_input, _g_rotate, _g_type, _weight_read,
)


@dataclass(frozen=True, slots=True)
class EmitterEntry:
    name: str
    patterns: tuple[str, ...]
    priority: int
    matcher: Callable
    emitter: Callable
    track: str = "core"
    supports_icb: bool = False

    def __post_init__(self):
        require(isinstance(self.name, str) and self.name and type(self.priority) is int
                and type(self.patterns) is tuple and self.patterns and all(
                    isinstance(p, str) and p for p in self.patterns)
                and callable(self.matcher) and callable(self.emitter), "invalid emitter entry")


class MissingEmitter(LookupError):
    """A structural miss can be expanded. Ambiguous choices must fail closed."""


def _members(region):
    for node, index in zip(region.ops, region.member_indices, strict=True):
        yield FusedOp(node.op_id, "op:" + node.op.value, (index,), (node,), node.inputs,
                      node.outputs, node.weights, node.state_reads, node.state_writes,
                      commit_bindings=region.commit_bindings if node.op is OpKind.TreeVerifyCommit else (),
                      visit_id=region.visit_id, order=node.order)


@dataclass(frozen=True, slots=True)
class EmitterRegistry:
    entries: tuple[EmitterEntry, ...] = ()
    epoch_passes: tuple[tuple[str, Callable], ...] = ()

    def __post_init__(self):
        require(type(self.entries) is tuple and type(self.epoch_passes) is tuple,
                "registry entries and passes must be tuples")
        names = [e.name for e in self.entries] + [name for name, _ in self.epoch_passes]
        require(len(set(names)) == len(names), "duplicate emitter or epoch pass name")
        require(all(name and callable(fn) for name, fn in self.epoch_passes), "invalid epoch pass")

    def clone(self):
        return replace(self)

    def register(self, entry):
        require(isinstance(entry, EmitterEntry), "expected an EmitterEntry")
        return replace(self, entries=(*self.entries, entry))

    def register_epoch_pass(self, name, fn):
        """Passes receive (epochs, context) and return epochs before hazard verification."""
        return replace(self, epoch_passes=(*self.epoch_passes, (name, fn)))

    def resolve(self, fused_op, ctx):
        candidates = [e for e in self.entries if fused_op.pattern in e.patterns and e.matcher(fused_op, ctx)]
        if not candidates:
            raise MissingEmitter(f"{fused_op.fused_id}: no emitter for {fused_op.pattern}")
        priority = max(e.priority for e in candidates)
        winners = [e for e in candidates if e.priority == priority]
        require(len(winners) == 1, f"tied emitters for {fused_op.pattern}: {[e.name for e in winners]}")
        return winners[0]

    def resolve_region(self, region, ctx):
        try:
            return ((region, self.resolve(region, ctx)),)
        except MissingEmitter:
            if region.pattern.startswith("op:"):
                raise
        return tuple((op, self.resolve(op, ctx)) for op in _members(region))

    def coverage_report(self, graph, ctx):
        """Return emitter names in execution order for each region, or () on a miss."""
        report = {}
        for region in graph.ops:
            try:
                report[region.fused_id] = tuple(e.name for _, e in self.resolve_region(region, ctx))
            except MissingEmitter:
                report[region.fused_id] = ()
        return report


def register_emitter(entry=None, *, registry=None, **kwargs):
    """Install an entry on a new registry. Pass the result to compile_model_metal4."""
    if entry is None:
        entry = EmitterEntry(**kwargs)
    elif kwargs:
        raise TypeError("supply an entry or its fields")
    return (DEFAULT_REGISTRY if registry is None else registry).register(entry)


def register_epoch_pass(name, fn, *, registry=None):
    return (DEFAULT_REGISTRY if registry is None else registry).register_epoch_pass(name, fn)


# The native kernels share a hidden bus, scratch names and a batched journal.
# Certify that entire ABI before claiming any one region, so a partial match
# can never leave a standalone consumer reading an unmaterialized SSA value.
class _IncompatibleTape(Exception):
    pass


def _compatible(condition):
    if not condition:
        raise _IncompatibleTape


def _member(region, kind):
    node, = (op for op in region.ops if op.op is kind)
    return node


def _native_norm(pattern, a, c):
    """Check the reduction, scale and rounding built into the native kernels."""
    delta = pattern == "delta_block"
    group = c.D_v if delta else (0 if pattern == "mtp_input" else c.d_model)
    _compatible(pattern in ("mtp_input", "hc_read", "hc_inject_norm",
                            "routed_shared_moe", "delta_block")
                and a["gate"] == ("sigmoid" if delta else "none")
                and a["scale_offset"] == (0. if delta else 1.)
                and a["group_size"] == group and a["bf16_before_scale"] is delta
                and not a["per_head"] and not a["rot128"] and not a["defer_peak"]
                and a["eps"] == 1e-6)


def _native_geometry(graph, weights, length):
    model, overlay = graph.model, graph.overlay
    _compatible(model.max_batch == 1 and 1 <= length <= 4096
                and graph.ops[0].pattern in ("embed_init_hc", "mtp_input")
                and (weights is None or isinstance(weights, (_native.Qwen4NativeWeights, Mapping))))
    if overlay is not None:
        _compatible(not (overlay.partitions or overlay.sync_contracts or overlay.projection_splits
                         or overlay.moe_routing or overlay.attention_tiles)
                    and (overlay.batch is None or overlay.batch.max_streams == 1))
    params = dict(max_batch=model.max_batch, max_len=model.max_len, max_verify_m=model.max_verify_m,
                  d_model=model.d_model, vocab=model.vocab, layers=len(model.visits))
    attrs, kinds, ple = {}, [], None

    def dimensions(**values):
        for key, value in values.items():
            _compatible(params.setdefault(key, value) == value)

    for node in model.ops:
        a = attrs[node.op_id] = normalize_op_attrs(node.op, node.attrs, model.schema_version)
        _compatible(a.get("eps", 1e-6) == 1e-6 and not any(a.get(k) for k in
                    ("rot128", "bias", "softcap", "gate_cap", "up_cap", "defer_peak")))
        if node.op is OpKind.EmbeddingLookup:
            _compatible(node.inputs == ("tokens",))
            dimensions(codec=a["codec"])
        elif node.op is OpKind.HyperConnection:
            dimensions(streams=a["C"], hc_rank=a["rank"], d_model=a["d"])
        elif node.op is OpKind.GatedDeltaNet:
            dimensions(**{key: a[key] for key in ("H_k", "H_v", "D_k", "D_v")})
            kinds.append("linear_attention")
        elif node.op is OpKind.SparseIndexerAttention:
            dimensions(n_heads=a["H"], kv_heads=a["KV"], head_dim=a["HD"], kv_codec=a["kv_codec"],
                       **{key: a[key] for key in ("index_heads", "index_dim", "rope_dim", "budget")})
            _compatible(a["theta"] == 1e7 and a["block_size"] == 4)
            kinds.append("full_attention")
        elif node.op is OpKind.KVQuantCommit:
            _compatible(a["codec"] == "bf16" and not a["ring_cap"])
        elif node.op is OpKind.TopKRouter:
            _compatible(a["norm"] == "softmax_topk" and a["scale"] == 1.)
        elif node.op is OpKind.GroupedMoE:
            dimensions(experts=a["E"], top_k=a["K"], expert_dim=a["f"], expert_codec=a["codec"])
        elif node.op is OpKind.StochasticSelect:
            _compatible(a["mode"] == "greedy")
        elif node.op is OpKind.TreeVerifyCommit:
            _compatible(not a["coupled"])
    _compatible(kinds and len(kinds) == len(model.visits) and "experts" in params)
    params.setdefault("eos", model.vocab - 1)
    c = _native.Qwen4Config(**params)
    for region in graph.ops:
        for node in region.ops:
            a = attrs[node.op_id]
            if node.op is OpKind.RMSNorm:
                if node.inputs == ("features",):
                    _compatible(node.outputs[0].dtype in ("bf16", "bfloat16"))
                _native_norm(region.pattern, a, c)
            elif node.op is OpKind.CausalConv:
                dilation = {"delta_block": 1}.get(region.pattern)
                _compatible(a["dilation"] == dilation and a["act"] == "silu"
                            and a["tap_order"] == "chronological" and a["taps"] == 4
                            and not a["bias"] and not a["res"] and not a["dynamic_taps"])
    router_weights = {w for op in model.ops if op.op is OpKind.TopKRouter for w in op.weights}
    _compatible(c.kv_codec == "bf16" and 1 <= c.top_k <= 8 and c.budget % 4 == 0
                and c.rope_dim % 2 == 0 and c.rope_dim <= min(c.index_dim, c.head_dim)
                and all((w.codec in ("bf16", "q4_g64")
                         or (w.codec == "f32" and w.name in router_weights))
                        and not w.tied_to
                        for p in model.weight_packs for w in p.weights))
    if isinstance(weights, _native.Qwen4NativeWeights):
        wc = weights.config
        draft = graph.ops[0].pattern == "mtp_input"
        _compatible((weights.draft is not None if draft else
                     weights.layer_types == tuple(kinds) and weights.ple_layer_idx == ple)
                    and (wc.expert_codec or wc.codec) == c.expert_codec
                    and all(getattr(wc, k) == v for k, v in params.items()
                            if k not in ("max_len", "max_verify_m", "expert_codec", "max_batch")
                            and not (draft and k == "layers")
                            and (ple is not None or k != "eos")))
    return c, tuple(kinds), ple, attrs


_Q4_PLANES = ((".words", 8, "uint32"), (".scales", 64, "float16"), (".biases", 64, "float16"))


class _CertifiedLayout(_native._Layout):
    """Native storage with logical names recovered from actual graph edges."""

    def __init__(self, graph, weights, length):
        self.c, self.kinds, self.ple, self.attrs = _native_geometry(graph, weights, length)
        self.nd = self.kinds.count("linear_attention")
        self.nq = len(self.kinds) - self.nd
        self.max_len = length
        self.ids, self.logical, self.bindings, self.slots = {}, {}, {}, []
        self.mtp = graph.ops[0].pattern == "mtp_input"
        # The native shape-only ABI numbers target bindings inside a paired
        # layout. Live standalone leases never allocate the unused draft.
        self.draft = weights is None and not self.mtp and graph.pack_state_slabs
        self.valid_vocab_size = self.c.vocab
        self.shortlist_size = min(self.valid_vocab_size, 32768) if self.draft else 0
        self.fifo_cap = 2048 if self.draft else 0
        self._specs = {w.name: w for p in graph.model.weight_packs for w in p.weights}
        for name in ("rcb", "qwen4_ctrl"):
            self.add(name, (256,), "uint8", StorageClass.CTRL_IO)
        self.state()
        native = weights if isinstance(weights, _native.Qwen4NativeWeights) else None
        self.prepacked = native is not None
        self.weights(None)  # Native ABI geometry and the small immutable hash constants.
        self.draft = False  # Only target tapes are requested by this compiler.
        if self.mtp:
            self.add("features", (8, self.c.streams, self.c.d_model))
            for op in graph.ops[0].ops:
                if op.op not in (OpKind.RMSNorm, OpKind.Linear):
                    continue
                role = self._input_role(graph.ops[0], op)
                shape = self._specs[op.weights[0]].shape
                packed = _native.is_quantized(self.c, role, shape, True)
                if packed:
                    for part, div, dt in _Q4_PLANES:
                        self.add("mtp." + role + part, (*shape[:-1], shape[-1]//div), dt,
                                 StorageClass.WEIGHT_RO)
                else:
                    dtype = "float32" if op.op is OpKind.RMSNorm else "bf16"
                    self.add("mtp." + role, shape, dtype, StorageClass.WEIGHT_RO)
        if native is not None:
            self._bind_native(native)
        self.descs, self.calls, self.gates, self.views = {}, {}, {}, {}
        self._packs = dict(_native._fusion_groups(self.kinds))
        self._states = {}
        self._trace(graph)
        _compatible(self._states.keys() == {s.name for s in graph.model.state_slots}
                    and len(set(self._states.values())) == len(self._states)
                    and self.descs.keys() == self._specs.keys() | {w.target_name for w in graph.weight_transforms})
        self.logical = {key: self.logical[role] for key, role in self._states.items()}
        _compatible(all(not s.alias_group and s.lifetime == "episode" for s in graph.model.state_slots))

    def _bind_native(self, native):
        """Use the actual planes, including a dense readout on a quantized trunk.

        Sealed buffers expose byte length only. Typed arrays additionally have
        to agree with the ABI dtype. Never export the contents of a sealed buffer.
        """
        group = native.draft if self.mtp else native.target
        slots, bindings = self.slots, self.bindings
        self.ids, self.slots, self.bindings = {}, [], {}
        remap = {}
        for slot in slots:
            key = slot.name
            if slot.storage is not StorageClass.WEIGHT_RO or key == "ple_constants":
                i = remap[slot.slot_id] = self.ids[key] = len(self.slots)
                self.slots.append(replace(slot, slot_id=i))
                if slot.slot_id in bindings:
                    self.bindings[i] = bindings[slot.slot_id]
                continue
            if key.endswith((".scales", ".biases")):
                continue
            role = key.removesuffix(".words")
            value = native.ple_table if role == "ple_table" else group[role.removeprefix("mtp.")]
            shape = slot.shape
            if key != role:
                shape = (*shape[:-1], shape[-1]*8)
            if isinstance(value, tuple):
                _compatible(key != role and len(value) == 3)
                planes = _Q4_PLANES
            else:
                dtype = "bf16" if key != role else slot.dtype
                planes, value = (("", 1, dtype),), (value,)
            for (suffix, divisor, dtype), array in zip(planes, value, strict=True):
                _compatible(array is not None)
                if hasattr(array, "seal"):
                    _compatible(array.sealed)
                elif isinstance(array, np.ndarray) and role != "ple_table":
                    _compatible(array.dtype == np.dtype("uint16" if dtype == "bf16" else dtype))
                dims = (*shape[:-1], shape[-1]//divisor)
                self.add(role + suffix, dims, dtype, StorageClass.WEIGHT_RO, array)
        self.logical = {k: (remap[i], off, n) for k, (i, off, n) in self.logical.items()}

    @staticmethod
    def _input_role(region, op):
        norms = {n.outputs[0].name: n for n in region.ops if n.op is OpKind.RMSNorm}
        norm = op if op.op is OpKind.RMSNorm else norms[op.inputs[0]]
        stem = "pre_fc_norm_" if op is norm else "fc_"
        return stem + ("hidden" if norm.inputs == ("features",) else "embedding") + ".weight"

    def _weight(self, role, key, transform=None):
        spec = transform or self._specs[key]
        if self.prepacked and transform is None:
            _compatible(key == role.removeprefix("mtp."))
        packed = role + ".words" in self.ids
        names = tuple(role + part for part in ((".words", ".scales", ".biases") if packed else ("",)))
        slot = self.slots[self.ids[names[0]]]
        shape = (*slot.shape[:-1], slot.shape[-1] * (8 if packed else 1))
        _compatible(shape == spec.shape and (not packed or spec.codec == "q4_g64"))
        codec = "q4_g64" if packed else ("f32" if slot.dtype == "float32" else "bf16")
        desc = PhysicalWeightDesc(key, codec, "float16" if packed else "float32",
                                  transform.kind if transform else "native", names,
                                  codec == "f32" and "norm" in role, shape)
        _compatible(self.descs.setdefault(key, desc) == desc)
        if transform:
            for source in transform.sources:
                view = replace(desc, logical_name=source, shape=self._specs[source].shape)
                _compatible(self.descs.setdefault(source, view) == view)

    def _pack(self, region, role, sources):
        transform, = (w for w in region.weight_transforms if w.sources == sources)
        self._weight(role, transform.target_name, transform)
        # Logical mappings are assembled in consumer order. Only a prepacked
        # checkpoint fixes the row order independently of the graph edges.
        physical = sources
        if self.prepacked:
            if role == "ple_table":
                physical = tuple(f"l{self.ple}.ple.table.{i}" for i in range(len(sources)))
            else:
                prefix = role.rpartition(".")[0] + "."
                physical = tuple(prefix + k + ".weight" for k in self._packs[role])
            _compatible(sources == physical or (role.endswith(".ab") and sources == physical[::-1]))
        if role.endswith(".ab"):
            ports = self._packs[role]
            self.gates[region.fused_id] = {port: ports[physical.index(key)]
                                           for port, key in zip(ports, sources, strict=True)}

        slots = self.descs[transform.target_name].slot_names
        row = 0
        for name in physical:
            self.views[name] = tuple((slot, row * (self.slots[self.ids[slot]].nbytes // transform.shape[0]))
                                     for slot in slots)
            row += self._specs[name].shape[0]

    def _trace(self, graph):
        regions = iter(graph.ops)
        pending = {b.slot: b.values for b in graph.commit_bindings}

        def state(role, key, *values):
            _compatible(pending.get(key) == values)
            self._states[key] = role

        def take(pattern, prefix="", index=None):
            f = next(regions)
            _compatible(f.pattern == pattern)
            self.calls[f.fused_id] = prefix, index
            return f

        def read(prefix, norm, final=False):
            f = take("hc_read", prefix)
            node = _member(f, OpKind.HyperConnection)
            _compatible(f.inputs == (norm,) and self.attrs[node.op_id]["mode"] == ("final" if final else "read"))
            if len(f.ops) > 1:
                self._weight(prefix + "hc_norm.weight", _member(f, OpKind.RMSNorm).weights[0])
            roles = ("down", "up") if final else ("down", "up", "block_inject")
            for suffix, key in zip(roles, node.weights, strict=True):
                self._weight(prefix + suffix, key)
            return tuple(t.name for t in node.outputs)

        init = take("mtp_input" if self.mtp else "embed_init_hc")
        self._weight("embed_tokens", _member(init, OpKind.EmbeddingLookup).weights[0])
        hidden = norm = _member(init, OpKind.HyperConnection).outputs[0].name
        if self.mtp:
            for op in init.ops:
                if op.op in (OpKind.RMSNorm, OpKind.Linear):
                    self._weight("mtp." + self._input_role(init, op), op.weights[0])
            hidden = norm = init.outputs[0].name
        di = qi = 0
        for ordinal, kind in enumerate(self.kinds):
            prefix = f"l{ordinal}."
            x, alpha = read(prefix + "attn_hc.", norm)
            if kind == "linear_attention":
                f = take("delta_block", prefix, di)
                di += 1
                a = dict(f.attrs)
                conv, delta = _member(f, OpKind.CausalConv), _member(f, OpKind.GatedDeltaNet)
                gated = _member(f, OpKind.RMSNorm)
                self._pack(f, prefix + "qkvz", (a["qkv_weight"], a["z_weight"]))
                producers = {op.outputs[0].name: op.weights[0] for op in f.ops if op.op is OpKind.Linear}
                ports = self._packs[prefix + "ab"]
                operands = tuple(a[port] for port in ports)
                weights = tuple(a[port + "_weight"] for port in ports)
                _compatible(operands == delta.inputs[1:3] and
                            weights == tuple(producers[key] for key in operands)
                            and len(set(weights)) == 2 and all(
                                self._specs[key].shape == (self.c.H_v, self.c.d_model) for key in weights))
                self._pack(f, prefix + "ab", weights)
                self._weight(prefix + "delta_conv.weight", conv.weights[0])
                self._weight(prefix + "delta_norm.weight", gated.weights[0])
                for role, key in zip(("A_log", "dt_bias"), delta.weights, strict=True):
                    self._weight(prefix + role, key)
                state(prefix + "delta_conv_hist", conv.state_reads[0], conv.inputs[0])
                state(prefix + "delta_state", delta.state_reads[0], delta.outputs[1].name)
                attention = gated.outputs[0].name
            else:
                f = take("qsa_block", prefix, qi)
                qi += 1
                attn, kv = _member(f, OpKind.SparseIndexerAttention), _member(f, OpKind.KVQuantCommit)
                pack, = f.weight_transforms
                self._pack(f, prefix + "qkv_idx", pack.sources)
                for role, key in zip(("q", "k", "index_q", "index_k"), attn.weights, strict=True):
                    self._weight(prefix + role + "_norm.weight", key)
                state(prefix + "kv", attn.state_reads[0], *(t.name for t in kv.outputs))
                state(prefix + "index_blocks", attn.state_reads[1], attn.outputs[3].name)
                state(prefix + "index_raw_tail", attn.state_reads[2], attn.outputs[4].name)
                attention = attn.outputs[0].name
            _compatible(all(op.inputs == (x,) for op in f.ops if op.op is OpKind.Linear))
            proj = take("op:Linear", prefix).ops[0]
            _compatible(proj.inputs == (attention,))
            self._weight(prefix + "o_proj.weight", proj.weights[0])
            mlp = prefix + "mlp_hc."
            paired = "hc_inject_norm" in graph.enabled_rules
            f = take("hc_inject_norm" if paired else "op:HyperConnection", mlp)
            inject = _member(f, OpKind.HyperConnection)
            _compatible(inject.inputs == (hidden, proj.outputs[0].name, alpha))
            if paired:
                self._weight(mlp + "hc_norm.weight", _member(f, OpKind.RMSNorm).weights[0])
            residual = inject.outputs[0].name
            x, alpha = read(mlp, dict(f.attrs).get("normed_out", residual))
            f = take("routed_shared_moe", prefix)
            inject = _member(f, OpKind.HyperConnection)
            _compatible(inject.inputs[::2] == (residual, alpha))
            router, experts = _member(f, OpKind.TopKRouter), _member(f, OpKind.GroupedMoE)
            _compatible(router.inputs == (x,))
            self._weight(prefix + "router.weight", router.weights[0])
            for role, key in zip(("experts.gate_up_proj", "experts.down_proj"), experts.weights, strict=True):
                self._weight(prefix + role, key)
            pack, = f.weight_transforms
            self._pack(f, prefix + "shared_gu", pack.sources)
            for op in f.ops:
                if op.op is OpKind.Linear and op.weights[0] not in pack.sources:
                    role = "shared_expert_gate.weight" if op.inputs == (x,) else "down_proj.weight"
                    self._weight(prefix + role, op.weights[0])
            hidden = inject.outputs[0].name
            norm = dict(f.attrs).get("normed_out", hidden)
            if norm != hidden:
                next_prefix = ("mixer." if ordinal + 1 == len(self.kinds)
                               else f"l{ordinal+1}.attn_hc.")
                self._weight(next_prefix + "hc_norm.weight", _member(f, OpKind.RMSNorm).weights[0])
                self.calls[f.fused_id] = prefix, next_prefix

        x, = read("mixer.", norm, final=True)
        head = take("lm_head_select")
        _compatible(head.inputs == (x,))
        self._weight("lm_head", _member(head, OpKind.Linear).weights[0])
        commit = take("batched_state_commit")
        _compatible(next(regions, None) is None and commit.inputs[0] == head.outputs[0].name)
        for slot in graph.model.state_slots:
            if slot.kind == "recurrent":
                state("target.wide_hidden", slot.name, hidden)
            elif slot.kind == "sequence_length":
                state("target.lengths", slot.name)
            elif slot.kind == "rng":
                self._states[slot.name] = "target.rng"


def certified_layout(graph, weights, max_len):
    try:
        return _CertifiedLayout(graph, weights, max_len)
    except (_IncompatibleTape, StopIteration, ValueError, KeyError, IndexError):
        return None


class TapeView(kernels.Tape):
    """A region-at-a-time view of the certified native tape ABI."""

    def __init__(self, layout, bucket, mode):
        super().__init__(layout, bucket, "ar" if mode in ("ar", "target_ar") else "verify")
        self.layout = layout

    def embedding(self, *, draft=False):
        # The native embedding launch is inline in _decoder. An empty block
        # sequence exercises its input setup without walking any model layer.
        # Retain only that launch and its artifact, excluding the readout.
        source = kernels.Tape(self.layout, self.bucket, self.mode)
        kernels._decoder(source, ())
        self.sizes.update(source.sizes)
        self.aliases.update(source.aliases)
        if draft:
            self.aliases["target_pending_hidden"] = "features"
            kernels._draft_input(self)
            del self.aliases["target_pending_hidden"]
            return
        first = source.ops[0]
        self.ops.append(first)
        self.artifacts[first[1]] = source.artifacts[first[1]]


def certified_match(f, ctx):
    return ctx.certified and f.fused_id in ctx.layout.calls


def emit_certified(f, ctx):
    t, c = ctx.tape, ctx.layout.c
    prefix, aux = ctx.layout.calls[f.fused_id]
    match f.pattern:
        case "embed_init_hc":
            t.embedding()
        case "mtp_input":
            t.embedding(draft=True)
        case "hc_read":
            node = _member(f, OpKind.HyperConnection)
            kernels.hc(t, prefix, normalize=len(f.ops) > 1, mixer=ctx.attrs(node)["mode"] == "final")
        case "delta_block":
            kernels.qkvz_ab(t, prefix)
            # Bind the fixed checkpoint outputs to the *consumer's* operand
            # order. Swapping the two equally shaped producers needs no copy.
            gates = ctx.layout.gates[f.fused_id]
            t.aliases.update(gates)
            kernels.delta(t, prefix, aux)
            for name in gates:
                del t.aliases[name]
        case "qsa_block":
            rows = 2 * (c.n_heads + c.kv_heads) * c.head_dim + (c.index_heads + 1) * c.index_dim
            kernels.linear(t, prefix + "qkv_idx", "x", "qkv_idx", rows, c.d_model, name="q4_qkv_idx")
            kernels.qsa(t, prefix, aux)
        case "op:Linear":
            n, k = ctx.weights[f.weights[0]].shape
            kernels.linear(t, prefix + "o_proj.weight", "attn", "y", n, k, name="q4_o_proj")
        case "hc_inject_norm":
            kernels._hc_norm(t, prefix, inject=True)
        case "op:HyperConnection":
            kernels._hc_norm(t, None, inject=True)
        case "routed_shared_moe":
            kernels.moe(t, prefix, aux)
        case "lm_head_select":
            kernels.lm_head(t)
        case "batched_state_commit":
            if ctx.kind == "target_vacr":
                kernels._accept(t)
            if ctx.kind == "target_commit":
                kernels._validate_commit(t)
            if ctx.kind in ("target_commit", "target_vacr"):
                t.commit_start = len(t.ops)
                kernels._commit_all(t)
        case _:
            raise ValueError(f"uncertified region {f.pattern}")


# Tree-aware primitives. Only the commit dispatches have writable episode state.
def _state_grid(width, rows):
    return ((width + 127) // 128, rows, 1)


def _emit_conv(ctx, node, p):
    x, out = node.inputs[0], node.outputs[0]
    hist, taps = node.state_reads[0], node.weights[0]
    width, k, dilation = out.shape[-1], p["taps"], p.get("dilation", 1)
    shape = ctx.weights[taps].shape
    require(shape in ((width, 1, k), (k, width), (width, k)), "invalid depthwise taps")
    # Square 2-D weights are tap-major. A singleton middle axis is channel-major.
    index = "tap*W+j" if shape == (k, width) else "j*K+tap"
    coeff_args, coeff = _weight_read(ctx, taps, "coeff", index)
    args = [("x", _g_type(ctx.tensors.get(x, out).dtype), x),
            ("hist", _g_type(ctx.states[hist].dtype), ctx.state_arg(hist)), *coeff_args]
    dynamic = p.get("dynamic_taps", False)
    if dynamic:
        extra = node.inputs[1]
        dim = prod(ctx.tensors[extra].shape[2:])
        require(dim % k == 0 and width % (dim // k) == 0, "invalid dynamic taps")
        args.append(("dyn", _g_type(ctx.tensors[extra].dtype), extra))
        coeff = f"({coeff} + float(dyn[m*{dim}u+(j/{width // (dim // k)}u)*K+tap]))"
    post = ""
    if len(node.weights) > 1:
        bias_args, bias = _weight_read(ctx, node.weights[1], "bias", "j")
        args.extend(bias_args)
        post += f"acc += {bias};\n"
    if p.get("res"):
        post += f"acc = (acc + float(x[m*W+j])) * {(k*(1+int(dynamic))+1)**-.5!r}f;\n"
    if p.get("act") == "silu":
        post += "acc /= 1.f + exp(-acc);\n"
    lag = "K-1-tap" if p.get("tap_order") == "chronological" else "tap"
    dst = _g_type(out.dtype)
    args.append(("out", dst, out.name, True))
    ctx.tape.emit("causal_conv", _state_grid(width, ctx.bucket), (128, 1, 1), args, f"""
        constexpr uint W={width}, K={k}, D={dilation}, past=(K-1)*D;
        uint m=tg.y, j=tg.x*128+li;
        if (m>=M || j>=W) return;
        float acc=0.f;
        for (uint tap=0; tap<K; ++tap) {{
            int r=int(m);
            for (uint lag=({lag})*D; lag; --lag) r=r<0 ? r-1 : rcb.anc[r];
            float v=r<0 ? float(hist[(int(past)+r)*W+j]) : float(x[uint(r)*W+j]);
            acc=fma(v, {coeff}, acc);
        }}
        {post}
        out[m*W+j]={dst}(acc);
    """, helpers=_g_helpers(args))


def _legacy_full_rope(spec, p):
    """Retain the original full-width NeoX artifact for unfused plan replay."""
    scale = p.get("scaling", 1.)
    if isinstance(scale, tuple):
        factor, low, high, context = map(float, scale)
        adjust = f"""
            float mix_factor=clamp(({context!r}f*freq/6.283185307179586f-{low!r}f)/{high-low!r}f,0.f,1.f);
            freq *= mix_factor+(1.f-mix_factor)/{factor!r}f;"""
    else:
        adjust = f"freq /= {float(scale)!r}f;"
    return f"""
        constexpr uint HD={spec.head_dim}, D={spec.rotary_dim};
        uint offset=j%HD, idx=m*W+j;
        float y=float(x[idx]);
        if (offset<D) {{
            uint pair_idx=offset%(D/2), base=idx-offset+pair_idx;
            float freq=pow({float(p["theta"])!r}f,-float(2*pair_idx)/float(D));
            {adjust}
            float phase=float(rcb.row_pos[m])*freq, co=cos(phase), si=sin(phase);
            float a=float(x[base]), b=float(x[base+D/2]);
            y=offset<D/2 ? a*co-b*si : a*si+b*co;
        }}
        """


def _emit_position(ctx, node, p):
    x, out = node.inputs[0], node.outputs[0]
    src = ctx.tensors.get(x, out)
    width, dst = prod(out.shape[2:]), _g_type(out.dtype)
    args = [("x", _g_type(src.dtype), x), ("out", dst, out.name, True)]
    helpers = ""
    if p["mode"] == "rel_proj":
        w, = node.weights
        n, k = ctx.weights[w].shape
        require(width % n == 0 and width // n * k == prod(src.shape[2:]), "invalid relative projection")
        weights, coeff = _weight_read(ctx, w, "proj", "(j%N)*K+i")
        args.extend(weights)
        helpers = _g_helpers(args)
        compute = f"""
        constexpr uint N={n}, K={k};
        uint start=(m*(W/N)+j/N)*K;
        float y=0.f;
        for (uint i=0; i<K; ++i) y=fma(float(x[start+i]), {coeff}, y);
        """
    else:
        # Legacy schema v1 omitted both dimensions.
        if ctx.graph.model.schema_version == 1:
            hd = src.shape[-1] if len(src.shape) == 4 else min(128, src.shape[-1])
            node = replace(node, attrs=tuple(dict(node.attrs, head_dim=hd, rotary_dim=hd).items()))
        spec = rope_spec_from_op(node, default_layout="neox")
        require(width % spec.head_dim == 0, "invalid rotary dimensions")
        if (getattr(ctx.tape, "legacy_rope", False) and spec.layout == "neox"
                and spec.rotary_dim == spec.head_dim):
            compute = _legacy_full_rope(spec, p)
        else:
            helpers = rope_helpers(spec)
            indices = ("uint pair_idx=offset%(R/2), i=pair_idx, j=i+R/2;" if spec.layout == "neox"
                       else "uint pair_idx=offset/2, i=2*pair_idx, j=i+1;")
            compute = f"""
        constexpr uint HD={spec.head_dim}, R={spec.rotary_dim};
        uint offset=j%HD, idx=m*W+j;
        float y=float(x[idx]);
        if (offset<R) {{
            {indices}
            uint base=idx-offset;
            float2 ab=float2(float(x[base+i]),float(x[base+j]));
            ab=rotate_pair(ab, rcb.row_pos[m], pair_idx);
            y=offset==i ? ab.x : ab.y;
        }}
        """
    ctx.tape.emit("position_encode", _state_grid(width, ctx.bucket), (128, 1, 1), args, f"""
        constexpr uint W={width};
        uint j=tg.x*128+li, m=tg.y;
        if (j>=W || m>=M) return;
        {compute}
        out[m*W+j]={dst}(y*{float(p.get('q_scale', 1.))!r}f);
    """, helpers=helpers)


def _emit_kv(ctx, node, p):
    # Quantize candidate rows even in AR, so attention sees the same rounded
    # values both before and after they enter the committed window.
    width = prod(node.outputs[0].shape[2:])
    fp8 = p["codec"] == "fp8"
    args, stores = [], []
    for name, src, out, gain in zip("kv", node.inputs[:2], node.outputs, (16, 32), strict=True):
        args.extend([(name, _g_type(ctx.tensors[src].dtype), src),
                     ("out_" + name, _g_type(out.dtype), out.name, True)])
        if fp8:
            stores.append(f"out_{name}[i]=pack_e4m3fn(float({name}[i])*{gain}.f);")
        else:
            stores.append(f"out_{name}[i]=bfloat(bf16_fence(float({name}[i])));")
    ctx.tape.emit("quantize_pending_kv", _state_grid(width, ctx.bucket), (128, 1, 1), args, f"""
        uint j=tg.x*128+li;
        if (j>={width}u || tg.y>=M) return;
        uint i=tg.y*{width}u+j;
        {' '.join(stores)}
    """, helpers=_G_FP8 if fp8 else headers._HEADER)


def _emit_gqa(ctx, node, p, *, sparse=None):
    h, kv, d = (p[k] for k in ("H", "KV", "HD"))
    window = p.get("window", 0)
    span = min(window, ctx.max_len) if window else ctx.max_len
    q, k, v = node.inputs[:3]
    extras = iter(node.inputs[6 if p["tree"] else 4:])
    out = node.outputs[0]
    bounds = "uint count=min(last,span), first=last-count;"
    time = "first+t"
    if sparse:
        q, selected = sparse
        k, v = (t.name for t in node.outputs[1:3])
        block, budget = p["block_size"], p["budget"]
        span = min(ctx.max_len, budget + block - 1)
        bounds = f"""
            constexpr uint B={block}, K={budget//block};
            uint full=min(last/B,K)*B, count=full+last%B;
        """
        time = "(t<full ? selected[m*K+t/B]*B+t%B : last-count+t)"
    fp8 = p["kv_codec"] == "fp8"
    fmt = "uchar" if fp8 else "bfloat"
    hist, cap = [], 1
    if node.state_reads:
        name = node.state_reads[0]
        cap = ctx.states[name].shape[2]
        hist.append(("cache", fmt, ctx.state_arg(name)))
    if sparse:
        hist.append(("selected", "uint", selected))

    def load(name, stream):
        expr = f"{name}[source*KW+j]"
        if sparse and fp8:
            # Sparse attention produces logical BF16 K/V before the separate
            # KVQuantCommit. Round fresh rows exactly as that op will.
            expr = f"pack_e4m3fn(float({expr})*{16 << stream}.f)"
        if hist:
            expr = f"(pending ? {expr} : cache[(source+{stream*cap}ul)*KW+j])"
        return f"(unpack_e4m3fn({expr})/{16 << stream}.f)" if fp8 else f"float({expr})"

    # A pending time maps to a unique ancestor, never to a sibling.
    setup = f"""
        constexpr uint H={h}, KV={kv}, D={d}, KW=KV*D, span={span}, cap={cap};
        uint m=tg.y, head=tg.x;
        if (m>=M || rcb.row_pos[m]>={ctx.max_len}u) return;
        uint last=rcb.row_pos[m]+1;
        {bounds}
        uint kh=head/(H/KV), qbase=(m*H+head)*D;
    """
    locate = f"uint time={time}, source=time%cap;" + """
            bool pending=time>=rcb.pos;
            if (pending) {
                source=m;
                for (uint lag=last-1-time; lag; --lag) source=uint(rcb.anc[source]);
            }
    """
    packed = _G_FP8 if fp8 else ""
    args = [("q", "bfloat", q) if sparse else _g_in(ctx, q, "q"),
            _g_in(ctx, k, "k"), _g_in(ctx, v, "v"), *hist]
    # One group owns the entire query. Keep up to 16 KiB of probabilities
    # on chip, retaining a disjoint device slice for longer contexts.
    if span <= 4096:
        storage = "threadgroup float prob[span];"
        fence = "mem_threadgroup"
    else:
        tmp = "$attention." + node.op_id
        ctx.tape.temp(tmp, 4 * ctx.bucket * h * span)
        args.append(("workspace", "float", tmp, True))
        storage = "device float *prob=workspace+(m*H+head)*span;"
        fence = "mem_device"
    relative, sink, gate = "", "-INFINITY", ""
    if p.get("rel"):
        key = next(extras)
        r = prod(ctx.tensors[key].shape[2:]) // h
        args.append(("rel", _g_type(ctx.tensors[key].dtype), key))
        relative = f"""
            uint lag=count-1-t;
            if (lag<{r}u) score+=float(rel[(m*H+head)*{r}u+lag]);"""
    if p.get("sinks"):
        key = next(extras)
        args.append(("sinks", _g_type(ctx.tensors[key].dtype), key))
        sink = "float(sinks[m*H+head])"
    if p["o_gate"]:
        key = node.inputs[0] if sparse else next(extras)
        args.append(("gate", _g_type(ctx.tensors[key].dtype), key))
        index = "2*qbase+D+c" if sparse else "qbase+c"
        gate = f"y /= 1.f + exp(-float(gate[{index}]));"
    args.append(_g_out(out))
    # One SIMD group normalizes the scores. The sink contributes mass only.
    ctx.tape.emit("selkie_gqa", (h, ctx.bucket, 1), (128, 1, 1), args, setup + f"""
        {storage}
        if (!sg) {{
            float sink={sink}, peak=sink;
            for (uint t=lane; t<count; t+=32) {{
                {locate}
                float score=0.f;
                for (uint b=0; b<D; b+=256) {{
                    float acc=0.f;
                    for (uint c=b; c<min(b+256u,D); ++c) {{
                        uint j=kh*D+c;
                        acc=fma(float(q[qbase+c]), {load('k', 0)}, acc);
                    }}
                    score+=acc;
                }}
                score*={d**-.5!r}f;
                {relative}
                prob[t]=score;
                peak=fmax_nan(peak,score);
            }}
            peak=simd_max(peak);
            float mass=lane ? 0.f : flash_weight(sink,peak);
            for (uint t=lane; t<count; t+=32) {{
                float weight=flash_weight(prob[t],peak);
                prob[t]=weight;
                mass+=weight;
            }}
            mass=simd_sum(mass);
            for (uint t=lane; t<count; t+=32) prob[t] /= mass==0.f ? 1.f : mass;
        }}
        threadgroup_barrier(mem_flags::{fence});
        for (uint c=li; c<D; c+=128) {{
            uint j=kh*D+c;
            float y=0.f;
            for (uint b=0; b<count; b+=256) {{
                float acc=0.f;
                for (uint t=b; t<min(b+256u,count); ++t) {{
                    {locate}
                    acc=fma(prob[t], {load('v', 1)}, acc);
                }}
                y+=acc;
            }}
            {gate}
            out[qbase+c]={_g_type(out.dtype)}(y);
        }}
    """, helpers=packed + headers._FLASH_MATH)


def _commit_update(kind, shape, dtype, pending, block, fifo_cap, cursor):
    """One owner per feature, even when a short ring wraps more than once."""
    cap = shape[0]
    token = "rcb.tokens[row]" if not pending else "rows0[row]"
    if kind in ("kv_ring", "kv_linear"):
        _, cap, heads, dim = shape
        return heads * dim, f"""
            for (uint u=0; u<n; ++u) {{
                uint row=uint(ctrl->accept_path[u]);
                ulong index=((rcb.pos+u)%{cap}ul)*W+j;
                state[index]=rows0[row*W+j];
                state[index+{cap}ul*W]=rows1[row*W+j];
            }}
        """
    if kind == "conv_hist":
        src = "rows0[row*W+j]" if kind == "conv_hist" else token
        return prod(shape[1:]), f"""
            for (uint u=0; u<{cap}u; ++u) {{
                uint src=u+n;
                if (src<{cap}u) state[u*W+j]=state[src*W+j];
                else {{
                    uint row=uint(ctrl->accept_path[src-{cap}u]);
                    state[u*W+j]={dtype}({src});
                }}
            }}
        """
    if kind == "recurrent":
        return prod(shape), "state[j]=rows0[uint(ctrl->accept_path[n-1])*W+j];"
    if kind == "delta_state":
        hv, dv, dk = shape
        stride = pending[0][1]
        width = stride - hv * (dv + 1)
        require(width >= dk and width % dk == 0 and hv % (width // dk) == 0, "invalid delta journal")
        return prod(shape), f"""
            uint vh=j/{dv*dk}u, kh=vh/{hv // (width // dk)}u;
            float value=state[j];
            for (uint u=0; u<n; ++u) {{
                uint base=uint(ctrl->accept_path[u])*{stride}u;
                float key=rows0[base+kh*{dk}u+j%{dk}u];
                float update=rows0[base+{width}u+j/{dk}u];
                float gamma=rows0[base+{width+hv*dv}u+vh];
                value=fma(update,key,gamma*value);
            }}
            state[j]=value;
        """
    if kind == "index_blocks":
        return shape[1], f"""
            for (uint u=0; u<n; ++u) {{
                ulong pos=rcb.pos+u;
                if ((pos+1)%{block}ul==0)
                    state[pos/{block}ul*W+j]=rows0[uint(ctrl->accept_path[u])*W+j];
            }}
        """
    if kind == "index_raw":
        # Preserve the old prefix only when none of the accepted rows finished
        # a block. Once a boundary was crossed, all retained rows are pending.
        return shape[1], f"""
            uint rem=uint((rcb.pos+n)%{cap+1}ul);
            for (uint u=0; u<{cap}u; ++u) {{
                if (u>=rem) state[u*W+j]={dtype}(0.f);
                else if (u+n>=rem) state[u*W+j]=rows0[uint(ctrl->accept_path[u+n-rem])*W+j];
            }}
        """
    if kind == "sequence_length":
        return 1, f"state[0]={dtype}(rcb.pos+n);"
    if kind == "cursor":
        require(fifo_cap, "cursor requires a FIFO")
        return 1, f"state[0]={dtype}((ulong(state[0])+n)%{fifo_cap}ul);"
    if kind in ("ring_fifo", "token_hist"):
        start = "ulong(cursor[0])" if kind == "ring_fifo" and cursor else "rcb.pos"
        index = f"(start+u)%{cap}ul" if kind == "ring_fifo" else "start+u"
        encoded = f"({token}+1)" if kind == "ring_fifo" else token
        return 1, f"""
            ulong start={start};
            for (uint u=0; u<n; ++u) {{
                uint row=uint(ctrl->accept_path[u]);
                state[{index}]={dtype}({encoded});
            }}
        """
    raise ValueError(f"Unsupported state update {kind}")


def emit_prediction_control(ctx, selected):
    """Resolve selection even if the decoder has no state to publish."""
    if ctx.kind != "target_commit":
        # The selected tensor is an SSA operand, and may be produced by a
        # reduction or a custom emitter instead of the fused readout.
        ctx.tape.emit("selkie_publish_predictions", (1, 1, 1), (32, 1, 1),
                      [_g_in(ctx, selected, "predictions")],
                      "if (li<M) ctrl->verify_preds[li]=predictions[li];",
                      writable_ctrl=True)
    if ctx.kind == "target_commit":
        kernels._validate_commit(ctx.tape)
    elif ctx.kind != "target_verify":
        kernels._accept(ctx.tape)


def _emit_commits(ctx, node, p):
    writes = [ctx.states[k] for k in node.state_writes]
    require(all(s.shape[1] >= ctx.max_len for s in writes if s.kind == "token_hist"),
            "token history is shorter than the compiled context")
    emit_prediction_control(ctx, node.inputs[0])
    if ctx.kind == "target_verify":
        return
    cursor = next((s for s in writes if s.kind == "cursor"), None)
    fifo_cap = next((s.shape[1] for s in writes if s.kind == "ring_fifo"), None)
    blocks = {op.state_reads[1]: dict(op.attrs)["block_size"] for op in ctx.graph.model.ops
              if op.op is OpKind.SparseIndexerAttention}
    groups = {}
    checked_tokens = {"tokens", node.inputs[0]}
    # The FIFO consumes the old cursor, independent of logical declaration order.
    for binding in ctx.graph.commit_bindings:
        s = ctx.states[binding.slot]
        if s.kind == "sequence_length":
            ctx.tape.emit("check_committed_length", (1, 1, 1), (1, 1, 1),
                          [("length", _g_type(s.dtype), ctx.state_arg(s.name))],
                          "if (ulong(length[0])!=rcb.pos) ctrl->accepted_len=0;",
                          writable_ctrl=True)
        slot, off = ctx.state_arg(s.name)
        values = tuple(v for v in binding.values if v != "tokens")
        if s.kind in ("token_hist", "ring_fifo"):
            # Validate every auxiliary journal before any state update. Only
            # accepted rows count, including on a separate commit tape.
            for value in values:
                if value in checked_tokens:
                    continue
                checked_tokens.add(value)
                ctx.tape.emit("selkie_validate_history", (1, 1, 1), (1, 1, 1),
                              [_g_in(ctx, value, "ids")], f"""
                    for (uint i=0; i<ctrl->accepted_len; ++i) {{
                        uint row=uint(ctrl->accept_path[i]);
                        if (ulong(ids[row]) >= {ctx.graph.model.vocab}u) {{
                            ctrl->accepted_len=0;
                            return;
                        }}
                    }}
                """, writable_ctrl=True)
        pending = tuple((_g_type(ctx.tensors[v].dtype), prod(ctx.tensors[v].shape[2:])) for v in values)
        key = (slot, s.kind, s.shape[1:], _g_type(s.dtype), pending, blocks.get(s.name))
        groups.setdefault(key, []).append((off, values))

    for key in sorted(groups, key=lambda key: key[1] == "cursor"):
        slab, kind, shape, dtype, pending, block = key
        width, update = _commit_update(kind, shape, dtype, pending, block, fifo_cap, cursor)
        fixed = [("slab", "uchar", slab, True)]
        if kind == "ring_fifo" and cursor:
            fixed.append(("cursor", _g_type(cursor.dtype), ctx.state_arg(cursor.name)))
        # One writable slab, potentially many independent SSA journals. The
        # companion control buffer occupies the final available data argument.
        limit = (29-len(fixed)) // max(1, len(pending))
        members = groups[key]
        for first in range(0, len(members), limit):
            chunk = members[first:first+limit]
            args = fixed.copy()
            decl = [f"device {dtype} *state;"]
            decl.extend(f"device const {typ} *rows{i};" for i, (typ, _) in enumerate(pending))
            cases = []
            for member, (off, values) in enumerate(chunk):
                cases.append(f"case {member}: state=reinterpret_cast<device {dtype} *>(slab+{off}ul);")
                for i, value in enumerate(values):
                    var = f"src{member}_{i}"
                    args.append((var, pending[i][0], value))
                    cases.append(f"rows{i}={var};")
                cases.append("break;")
            ctx.tape.emit("commit_" + kind, _state_grid(width, len(chunk)), (128, 1, 1), args, f"""
                constexpr uint W={width};
                uint j=tg.x*128+li, n=ctrl->accepted_len;
                if (j>=W || !fits_context(rcb,n,{ctx.max_len}u)) return;
                {' '.join(decl)}
                switch (tg.y) {{ {' '.join(cases)} default: return; }}
                {update}
            """)


def emit_state(f, ctx):
    node, = f.ops
    emit = {OpKind.CausalConv: _emit_conv, OpKind.PositionalEncode: _emit_position,
            OpKind.KVQuantCommit: _emit_kv, OpKind.GQAAttention: _emit_gqa,
            OpKind.TreeVerifyCommit: _emit_commits}[node.op]
    emit(ctx, node, ctx.attrs(node))


def _g_embed(ctx, node, p):
    out = node.outputs[0]
    d = p["d"]
    args, val = _weight_read(ctx, node.weights[0], "table", f"ulong(token)*{d}u+j")
    token = "rcb.tokens[r]"
    if node.inputs[0] != "tokens":
        args.append(_g_in(ctx, node.inputs[0], "ids"))
        token = "ids[r]"
    _g_columns(ctx, "selkie_embedding", d, [*args, _g_out(out)], f"""
        int token=int({token});
        if (uint(token)>={p['vocab']}u) return;
        out[r*{d}u+j]={_g_type(out.dtype)}({val});
    """)


def _g_norm(ctx, node, p):
    out, *peak = node.outputs
    heads = prod(out.shape[2:-1])
    dim, group = out.shape[-1], p["group_size"] or p["dim"]
    width = heads * dim
    require(dim % group == 0, "invalid normalization group")
    strides = tuple(prod(ctx.tensors[key].shape[2:]) for key in node.inputs)
    require(width <= min(strides), "normalization exceeds input row")
    args = [_g_in(ctx, node.inputs[0], "src")]
    fence = "bf16_fence" if p["bf16_before_scale"] else "float"
    scale = "1.f"
    if node.weights:
        name = node.weights[0]
        desc = ctx.weights[name]
        planes, value = _weight_read(ctx, name, "weight", f"(base+i)%{prod(desc.shape)}u")
        args.extend(planes)
        offset = p["scale_offset"] - float(desc.plus1_folded)
        scale = f"({value}+({_g_float(offset)}))"
    gate_base = gate = ""
    if p["gate"] == "sigmoid":
        args.append(_g_in(ctx, node.inputs[1], "gate"))
        gate_base = f"uint gate_base=tg.y*{strides[1]}u+tg.x*{group}u;"
        gate = f"v={fence}(v*selkie_sigmoid(float(gate[gate_base+i])));"

    def stage(suffix):
        key = node.op_id + suffix
        ctx.tape.temp(key, ctx.bucket*width*4)
        return ("out", "float", key, True)

    target = stage(".pre_peak") if peak else _g_out(out)
    dest = stage(".pre_rotate") if p["rot128"] else target
    args.append(dest)
    ctx.tape.emit("selkie_rmsnorm", (width//group, ctx.bucket, 1), (32, 1, 1), args, f"""
        if (tg.y>=M) return;
        uint src_base=tg.y*{strides[0]}u+tg.x*{group}u;
        {gate_base}
        uint base=tg.y*{width}u+tg.x*{group}u;
        float ss=0.f;
        for (uint i=lane; i<{group}u; i+=32u) {{
            float x=float(src[src_base+i]);
            ss+=x*x;
        }}
        float denom=sqrt(simd_sum(ss)/{group}.f+{_g_float(p['eps'])});
        for (uint i=lane; i<{group}u; i+=32u) {{
            float v={fence}(float(src[src_base+i])/denom);
            v={fence}(v*{scale});
            {gate}
            out[base+i]={dest[1]}(v);
        }}
    """, helpers=_g_helpers(args))
    if p["rot128"]:
        _g_rotate(ctx, ("src", "float", dest[2]), target, width)
    if peak:
        ctx.tape.emit("selkie_norm_peak", (ctx.bucket, heads, 1), (32, 1, 1),
                      [("src", "float", target[2]), _g_out(out), _g_out(peak[0], "peak")], f"""
            if (tg.x>=M) return;
            uint bits=0, row=tg.x*{heads}u+tg.y;
            for (uint i=lane; i<{dim}u; i+=32u) {{
                uint ix=row*{dim}u+i;
                float v=src[ix];
                out[ix]={_g_type(out.dtype)}(v);
                bits=max(bits,as_type<uint>(v)&0x7fffffffu);
            }}
            bits=simd_max(bits);
            if (!lane) peak[row]=bits;
        """)


def _g_activation(op, p, x="x", y="y"):
    if op == "swiglu":
        return f"selkie_glu({x},{y},{_g_float(p['gate_cap'])},{_g_float(p['up_cap'])})"
    return {"add": f"{x}+{y}", "mul": f"{x}*{y}", "sigmoid": f"selkie_sigmoid({x})",
            "tanh": f"(finite_bits({x}) ? tanh({x}) : NAN)",
            "silu": f"{x}*selkie_sigmoid({x})",
            "signed_sqrt": f"sign({x})*sqrt(max(abs({x}),1.e-6f))"}[op]


def _g_act(ctx, node, p):
    out = node.outputs[0]
    width = out.shape[-1]
    args = [_g_in(ctx, key, f"src{i}") for i, key in enumerate(node.inputs)]
    dims = [ctx.tensors[key].shape[-1] for key in node.inputs]
    outer = p["op"] == "mul" and width == prod(dims)
    values = []
    for i, d in enumerate(dims):
        col = f"j/{dims[1]}u" if outer and i == 0 else f"j%{d}u"
        values.append(f"float {'xy'[i]}=float(src{i}[r*{d}u+{col}]);")
    if p["op"] == "swiglu" and len(dims) == 1:
        values.append(f"float y=float(src0[r*{dims[0]}u+j+{width}u]);")
    _g_columns(ctx, "selkie_"+p["op"], width, [*args, _g_out(out)], f"""
        {' '.join(values)}
        out[r*{width}u+j]={_g_type(out.dtype)}({_g_activation(p['op'], p)});
    """, heads=prod(out.shape[2:-1]))


def _g_dense_swiglu(ctx, region):
    *linears, act = region.ops
    out = act.outputs[0]
    f = out.shape[-1]
    pairs = {t.name: (node, i, t) for node in linears for i, t in enumerate(node.outputs)}
    if any(t.name in pairs for t in region.outputs) or any(
            ctx.tensors[n.inputs[0]].shape[-1] != ctx.weights[n.weights[0]].shape[-1]
            for n in linears):
        _g_linear(ctx, linears)
        _g_act(ctx, act, ctx.attrs(act))
        return
    src, width = _g_project_input(ctx, linears[0])
    args, body = [src, _g_out(out)], []
    for key, var in zip(act.inputs, ("x", "y"), strict=True):
        node, segment, t = pairs[key]
        planes, dot = _g_dot(ctx, node.weights[0], var+"w", f"j+{segment*f}u",
                             f"src[r*{width}u+i]", var)
        args.extend(planes)
        cap = _g_float(ctx.attrs(node)["softcap"])
        body.append(f"{dot} {var}=float({_g_type(t.dtype)}(selkie_cap({var},{cap})));")
    _g_columns(ctx, "selkie_dense_swiglu", f, args, f"""
        {' '.join(body)}
        out[r*{f}u+j]={_g_type(out.dtype)}({_g_activation('swiglu', ctx.attrs(act))});
    """, heads=prod(out.shape[2:-1]))


def _capture_prediction(ctx, node):
    if not ctx.debug_logits:
        return False
    last = ctx.graph.model.ops[-1]
    selected = last.inputs[0] if last.op is OpKind.TreeVerifyCommit else last.outputs[0].name
    return node.outputs[0].name == selected


def _g_reduce(ctx, node, p, *, panels=1):
    monoid = p["monoid"]
    x = ctx.tensors[node.inputs[0]]
    grouped = monoid == "dot" and node.outputs[0].shape != x.shape[:-1]
    groups = node.outputs[0].shape[-1] if grouped else panels
    require(x.shape[-1] % groups == 0, "invalid reduction panel width")
    width = x.shape[-1] // groups
    groups *= prod(x.shape[2:-1])
    args = [_g_in(ctx, x.name, "src")]
    args.extend(_g_out(t, f"out{i}") for i, t in enumerate(node.outputs))
    scalar = _g_type(node.outputs[0].dtype)
    if monoid == "max_abs_bits":
        body = """
            uint peak=0;
            for (uint i=0; i<D; ++i) peak=max(peak,as_type<uint>(float(src[base+i]))&0x7fffffffu);
            out0[row]=peak;
        """
    elif monoid in ("sum_sq", "dot"):
        if monoid == "dot":
            args.append(_g_in(ctx, node.inputs[1], "rhs"))
        other = "rhs" if monoid == "dot" else "src"
        factor = _g_float(width**-.5 if grouped else 1.)
        body = f"""
            float total=0.f;
            for (uint i=0; i<D; ++i) total+=float(src[base+i])*float({other}[base+i]);
            out0[row]={scalar}(total*{factor});
        """
    elif monoid == "argmax_pair":
        debug = ""
        if _capture_prediction(ctx, node):
            require(groups == 1 and width == ctx.graph.model.vocab,
                    "argmax logit capture requires one full vocabulary row")
            args.append(("debug", "bfloat", "debug_logits", True))
            debug = "if (ctrl->ctrl_flags & 4u) debug[base+i]=bfloat(x);"
        writes = "".join(f"out{i}[row]={_g_type(t.dtype)}({v});" for i, (t, v) in
                          enumerate(zip(node.outputs, ("idx", "peak", "bad"))))
        body = """
            float peak=-INFINITY;
            int idx=-1;
            bool bad=false;
            for (uint i=0; i<D; ++i) {
                float x=float(src[base+i]);
                """ + debug + """
                if (!finite_bits(x)) bad=true;
                else if (x>peak) { peak=x; idx=int(i); }
            }
            if (as_type<uint>(peak)==0x80000000u) peak=0.f;
        """ + writes
    else:
        body = """
            float peak=-INFINITY;
            bool nan_seen=false;
            for (uint i=0; i<D; ++i) {
                float x=float(src[base+i]);
                nan_seen|=(as_type<uint>(x)&0x7fffffffu)>0x7f800000u;
                peak=max(peak,x);
            }
            if (nan_seen) peak=NAN;
            float total=0.f;
            for (uint i=0; i<D; ++i) total+=exp(float(src[base+i])-peak);
        """
        if monoid == "lse":
            body += f"out0[row]={scalar}(finite_bits(peak) ? peak+log(total) : peak);"
        else:
            body += f"""
                for (uint i=0; i<D; ++i)
                    out0[base+i]={scalar}(as_type<uint>(peak)==0xff800000u ? 0.f :
                                            exp(float(src[base+i])-peak)/total);
            """
    _g_columns(ctx, "selkie_reduce_"+monoid, groups, args, f"""
        constexpr uint D={width}u;
        uint row=r*{groups}u+j, base=row*D;
        {body}
    """)


def _g_mix(ctx, node, p):
    out = node.outputs[0]
    d, count = out.shape[-1], len(node.inputs)
    args = [_g_in(ctx, key, f"x{i}") for i, key in enumerate(node.inputs)]
    planes, coeff = _weight_read(ctx, node.weights[0], "coeff", "i")
    if p["mode"] == "softmax_read":
        scores = []
        for n in range(count):
            scores.append(f"""
                float s{n}=0.f;
                for (uint i=lane; i<{d}u; i+=32u) s{n}+=float(x{n}[base+i])*{coeff};
                a[{n}]=simd_sum(s{n});
            """)
        prep = "".join(scores) + f"""
            float peak=a[0], total=0.f;
            for (uint i=1; i<{count}u; ++i) peak=max(peak,a[i]);
            for (uint i=0; i<{count}u; ++i) {{ a[i]=exp(a[i]-peak); total+=a[i]; }}
            for (uint i=0; i<{count}u; ++i) a[i]/=total;
        """
    else:
        prep = f"for (uint i=0; i<{count}u; ++i) a[i]={coeff};"
    mix = "+".join(f"float(x{n}[base+j])*a[{n}]" for n in range(count))
    args.extend([*planes, _g_out(out)])
    ctx.tape.emit("selkie_cross_block_mix", (ctx.bucket, 1, 1), (32, 1, 1), args, f"""
        if (tg.x>=M) return;
        uint base=tg.x*{d}u;
        float a[{count}];
        {prep}
        for (uint j=lane; j<{d}u; j+=32u) out[base+j]={_g_type(out.dtype)}({mix});
    """, helpers=_g_helpers(args))


def _g_low_rank(ctx, node, p):
    out = node.outputs[0]
    rank, d = p["rank"], out.shape[-1]
    temp = node.op_id + ".low"
    ctx.tape.temp(temp, ctx.bucket*rank*2)
    low, dot = _g_dot(ctx, node.weights[0], "down", "j", f"x[r*{d}u+i]", "v")
    src = _g_in(ctx, node.inputs[0], "x")
    _g_columns(ctx, "selkie_low_rank_down", rank, [src, *low, ("out", "bfloat", temp, True)],
               f"{dot} out[r*{rank}u+j]=bfloat(v);")
    up, dot = _g_dot(ctx, node.weights[1], "up", "j", f"low[r*{rank}u+i]", "v")
    gate = _g_activation(p["act"], p, "v")
    mix = "xv+g*(yv-xv)" if p["residual_blend"] else "g*yv"
    args = [src, _g_in(ctx, node.inputs[1], "y"), ("low", "bfloat", temp), *up, _g_out(out)]
    _g_columns(ctx, "selkie_low_rank_mix", d, args, f"""
        {dot}
        uint ix=r*{d}u+j;
        float g={gate}, xv=float(x[ix]), yv=float(y[ix]);
        out[ix]={_g_type(out.dtype)}({mix});
    """)


def _g_router(ctx, node, p):
    e, k, mode = p["E"], p["K"], p["norm"]
    weights = list(node.weights)
    src = _g_in(ctx, node.inputs[0], "src")
    if weights and len(ctx.weights[weights[0]].shape) == 2:
        key = weights.pop(0)
        d = ctx.weights[key].shape[-1]
        planes, dot = _g_dot(ctx, key, "router", "j", f"src[r*{d}u+i]", "v", weight_only=True)
        temp = node.op_id + ".router_logits"
        ctx.tape.temp(temp, ctx.bucket*e*4)
        _g_columns(ctx, "selkie_router_logits", e, [src, *planes, ("out", "float", temp, True)],
                   f"{dot} out[r*{e}u+j]=v;")
        src = ("src", "float", temp)
    args = [src, _g_out(node.outputs[0], "ids"), _g_out(node.outputs[1], "probs")]
    bias = "0.f"
    if weights and mode != "softmax_topk":
        planes, bias = _weight_read(ctx, weights[0], "bias", "i")
        args.extend(planes)
    norm = ""
    if mode == "softmax":
        norm = """
            float peak=-INFINITY, mass=0.f;
            for (uint i=0; i<E; ++i) peak=max(peak,float(src[r*E+i]));
            for (uint i=0; i<E; ++i) mass+=exp(float(src[r*E+i])-peak);
        """
    score = {"softmax": "exp(x-peak)/mass", "sigmoid_bias": "selkie_sigmoid(x)",
             "softmax_topk": "x"}[mode]
    post = "for (uint a=0; a<K; ++a) chosen[a]=exp(chosen[a]-ranked[0]);" if mode == "softmax_topk" else ""
    _g_columns(ctx, "selkie_router", 1, args, f"""
        constexpr uint E={e}u, K={k}u;
        int best[K];
        float ranked[K], chosen[K];
        bool bad=false;
        {norm}
        for (uint i=0; i<E; ++i) {{
            float x=float(src[r*E+i]), b={bias};
            bad|=!finite_bits(x) || !finite_bits(b);
            float s={score}, rank_score=s+b;
            bool valid_rank=(as_type<uint>(rank_score)&0x7fffffffu)<=0x7f800000u;
            uint a=min(i,K);
            while (a && valid_rank && ((as_type<uint>(ranked[a-1])&0x7fffffffu)>0x7f800000u ||
                                       rank_score>ranked[a-1])) {{
                if (a<K) {{ ranked[a]=ranked[a-1]; chosen[a]=chosen[a-1]; best[a]=best[a-1]; }}
                --a;
            }}
            if (a<K) {{ ranked[a]=rank_score; chosen[a]=s; best[a]=int(i); }}
        }}
        {post}
        float total=0.f;
        for (uint a=0; a<K; ++a) total+=chosen[a];
        for (uint a=0; a<K; ++a) {{
            ids[r*K+a]=best[a];
            probs[r*K+a]=bad ? NAN : chosen[a]*({_g_float(p['scale'])}/(total+1.e-20f));
        }}
    """)


def _g_moe(ctx, node, p):
    out = node.outputs[0]
    d, f, k, e = out.shape[-1], p["f"], p["K"], p["E"]
    tmp = node.op_id + ".expert_hidden"
    ctx.tape.temp(tmp, ctx.bucket*k*f*2)
    ids = _g_in(ctx, node.inputs[1], "ids")
    x = f"src[r*{d}u+i]"
    gu, gate = _g_dot(ctx, node.weights[0], "gu", f"expert*{2*f}u+j", x, "g", fence=True)
    _, up = _g_dot(ctx, node.weights[0], "gu", f"expert*{2*f}u+j+{f}u", x, "u", fence=True)
    act = _g_activation("swiglu", p, "bf16_fence(g)", "bf16_fence(u)")
    args = [_g_in(ctx, node.inputs[0], "src"), ids, *gu, ("hidden", "bfloat", tmp, True)]
    _g_columns(ctx, "selkie_expert_swiglu", f, args, f"""
        uint route=r*{k}u+tg.z, expert=uint(ids[route]);
        if (expert>={e}u) return;
        {gate}
        {up}
        hidden[route*{f}u+j]=bfloat({act});
    """, planes=k)
    down, dot = _g_dot(ctx, node.weights[1], "down", f"expert*{d}u+j",
                       f"hidden[route*{f}u+i]", "v")
    if p["fused_conv"]:
        out = replace(out, name=node.op_id+".pre_conv")
        ctx.tape.temp(out.name, ctx.bucket*d*(4 if _g_type(out.dtype) == "float" else 2))
    args = [ids, _g_in(ctx, node.inputs[2], "probs"), ("hidden", "bfloat", tmp), *down, _g_out(out)]
    _g_columns(ctx, "selkie_expert_reduce", d, args, f"""
        float sum=0.f;
        for (uint a=0; a<{k}u; ++a) {{
            uint route=r*{k}u+a, expert=uint(ids[route]);
            if (expert>={e}u) {{ sum=NAN; break; }}
            {dot}
            sum+=bf16_fence(v)*float(probs[route]);
        }}
        out[r*{d}u+j]={_g_type(out.dtype)}(bf16_fence(sum));
    """)
    if p["fused_conv"]:
        taps = ctx.weights[node.weights[2]].shape
        count = taps[-1] if len(taps) == 3 or taps[0] == d else taps[0]
        conv = replace(node, op=OpKind.CausalConv, inputs=(out.name, *node.inputs[3:]),
                       weights=node.weights[2:])
        _emit_conv(ctx, conv, dict(taps=count, dynamic_taps=False, tree_mode=True,
                                   bias=len(conv.weights)>1, res=True, dilation=1, act="none",
                                   tap_order="reverse"))


def _g_shortlist_ids(ctx, node, p):
    """Static IDs are zero based. The committed FIFO reserves zero for empty."""
    n, ring = p["static_n"], p["ring_n"]
    vocab = ctx.tensors[node.inputs[0]].shape[-1]
    require(all(t.shape[-1] == n+ring for t in node.outputs), "invalid shortlist width")
    args, load = [], ""
    if n:
        require(prod(ctx.weights[node.weights[0]].shape) == n, "invalid static shortlist")
        args, fixed = _weight_read(ctx, node.weights[0], "fixed", "j")
        load = f"""
            if (j<{n}u) {{
                float candidate={fixed};
                if (finite_bits(candidate) && candidate>=0.f && candidate<{vocab}.f)
                    id=int(candidate);
            }}
        """
    if ring:
        fifo = next(k for k in node.state_reads if ctx.states[k].kind == "ring_fifo")
        require(ctx.states[fifo].shape[-1] == ring, "invalid shortlist FIFO")
        args.append(("fifo", _g_type(ctx.states[fifo].dtype), ctx.state_arg(fifo)))
        load += f"""
            if (j>={n}u) {{
                uint candidate=uint(fifo[j-{n}u])-1u;
                if (candidate<{vocab}u) id=int(candidate);
            }}
        """
    return args, load


def _g_shortlist(ctx, node, p):
    scores, ids = node.outputs
    width, logits = scores.shape[-1], node.inputs[0]
    vocab = ctx.tensors[logits].shape[-1]
    planes, load = _g_shortlist_ids(ctx, node, p)
    args = [_g_in(ctx, logits, "logits"), *planes, _g_out(scores), _g_out(ids, "ids")]
    _g_columns(ctx, "selkie_shortlist", width, args, f"""
        int id=-1;
        {load}
        uint ix=r*{width}u+j;
        ids[ix]=id;
        out[ix]={_g_type(scores.dtype)}(id>=0 ? float(logits[r*{vocab}u+uint(id)]) : -INFINITY);
    """)


def _g_debug_scores(ctx, node, args, sparse):
    if not _capture_prediction(ctx, node):
        return ""
    if not sparse:
        args.append(("debug", "bfloat", "debug_logits", True))
        return "if (ctrl->ctrl_flags & 4u) debug[r*V+uint(id)]=bfloat(x);"
    vocab = ctx.graph.model.vocab
    _g_columns(ctx, "selkie_clear_shortlist_logits", vocab,
               [("debug", "bfloat", "debug_logits", True)], f"""
        if (ctrl->ctrl_flags & 4u) debug[r*{vocab}u+j]=bfloat(-INFINITY);
    """)
    # Repeated IDs are separate candidates for probability mass. They may
    # collide in the vocabulary-indexed debug output, even across panels.
    args.append(("debug", "atomic_uint", "debug_logits", True))
    return """
        if (ctrl->ctrl_flags & 4u) {
            uint ix=r*V+uint(id), shift=(ix&1u)*16u;
            device atomic_uint *pair=debug+(ix>>1);
            uint bits=uint(as_type<ushort>(bfloat(x)))<<shift;
            uint old=atomic_load_explicit(pair,memory_order_relaxed);
            while (!atomic_compare_exchange_weak_explicit(pair,&old,
                    (old&~(0xffffu<<shift))|bits,memory_order_relaxed,memory_order_relaxed)) {}
        }
    """


_G_PANEL = """
struct SelkiePanel { float peak; int id; float mass; };
"""


def _g_select(ctx, node, p, *, head=None, gather=None):
    """Reduce 32 candidates at a time, retaining only a rescalable softmax sum."""
    require(p["mode"] == "greedy" or p["temperature"] == 0.,
            "positive-temperature selection needs an explicit sampling emitter")
    scores, *ids = node.inputs
    width, vocab = ctx.tensors[scores].shape[-1], ctx.graph.model.vocab
    args, load = [], "id=int(j);"
    if gather is not None:
        args, load = _g_shortlist_ids(ctx, gather, ctx.attrs(gather))
    elif ids:
        args.append(_g_in(ctx, ids[0], "ids"))
        load = f"id=int(ids[r*{width}u+j]);"
    if head is None:
        args.append(_g_in(ctx, scores, "scores"))
        compute = f"x=float(scores[r*{width}u+j]);"
        label = "selkie_select"
    else:
        src, d = _g_project_input(ctx, head)
        attrs = ctx.attrs(head)
        planes, dot = _g_dot(ctx, head.weights[0], "weights", "id", f"src[r*{d}u+i]", "y")
        args.extend((src, *planes))
        bias = ""
        if attrs["bias"]:
            planes, val = _weight_read(ctx, head.weights[-1], "bias", "id")
            args.extend(planes)
            bias = f"y+={val};"
        # Preserve both logical storage boundaries before comparing scores.
        score = f"{_g_type(head.outputs[0].dtype)}(selkie_cap(y,{_g_float(attrs['softcap'])}))"
        if gather is not None:
            score = f"{_g_type(ctx.tensors[scores].dtype)}({score})"
        compute = f"{dot} {bias} x=float({score});"
        label = "selkie_shortlist_lm_head" if gather is not None else "selkie_lm_head"
    debug = _g_debug_scores(ctx, node, args, bool(ids) or width != vocab)
    panels = (width+31)//32
    key = node.op_id + ".panels"
    ctx.tape.temp(key, ctx.bucket*panels*12)
    args.append(("panels", "SelkiePanel", key, True))
    ctx.tape.emit(label+"_panel", (panels, ctx.bucket, 1), (32, 1, 1), args, f"""
        constexpr uint V={vocab}u;
        uint r=tg.y, j=tg.x*32u+lane;
        if (r>=M) return;
        int id=-1;
        float x=-INFINITY;
        if (j<{width}u) {{
            {load}
            if (uint(id)<V) {{
                {compute}
                {debug}
            }}
        }}
        bool valid=uint(id)<V && finite_bits(x);
        float peak=simd_max(valid ? x : -INFINITY);
        int best=simd_min(valid && x==peak ? id : 0x7fffffff);
        float mass=simd_sum(valid ? exp(x-peak) : 0.f);
        if (!lane) panels[r*{panels}u+tg.x]=SelkiePanel{{peak,best,mass}};
    """, helpers=_g_helpers(args)+_G_PANEL)
    last = ctx.graph.model.ops[-1]
    selected = last.inputs[0] if last.op is OpKind.TreeVerifyCommit else last.outputs[0].name
    publish = ("ctrl->verify_probs[r]=mass>0.f ? 1.f/mass : 0.f;"
               if selected == node.outputs[0].name else "")
    ctx.tape.emit(label+"_reduce", (ctx.bucket, 1, 1), (32, 1, 1),
                  [("panels", "SelkiePanel", key), _g_out(node.outputs[0])], f"""
        constexpr uint P={panels}u;
        uint r=tg.x;
        if (r>=M) return;
        float peak=-INFINITY;
        int best=0x7fffffff;
        for (uint i=lane; i<P; i+=32u) {{
            SelkiePanel p=panels[r*P+i];
            if (p.peak>peak || (p.peak==peak && p.id<best)) {{
                peak=p.peak;
                best=p.id;
            }}
        }}
        float row_peak=simd_max(peak);
        best=simd_min(peak==row_peak ? best : 0x7fffffff);
        float mass=0.f;
        for (uint i=lane; i<P; i+=32u) {{
            SelkiePanel p=panels[r*P+i];
            if (p.mass>0.f) mass+=p.mass*exp(p.peak-row_peak);
        }}
        mass=simd_sum(mass);
        if (!lane) {{
            int token=best==0x7fffffff ? -1 : best;
            out[r]=token;
            {publish}
        }}
    """, helpers=_G_PANEL, writable_ctrl=True)


def _g_head_match(region, ctx):
    # Extra consumers and segmented projections need the standalone SSA writes.
    head, *_, select = region.ops
    return (region.outputs == select.outputs and len(head.outputs) == 1
            and len(head.weights) == 1 + int(ctx.attrs(head)["bias"])
            and ctx.weights[head.weights[0]].shape ==
            (ctx.graph.model.vocab, ctx.tensors[head.inputs[0]].shape[-1]))


def _g_recurrent(ctx, node, p):
    """Keep a float state per candidate. Only its ancestors can affect a row."""
    state = node.state_reads[0]
    x = node.inputs[0]
    width, d = ctx.tensors[x].shape[-1], p["state_dim"]
    rows = 3 if p["kind"] == "gru" else 1
    require(ctx.weights[node.weights[0]].shape == (rows*d, width)
            and ctx.weights[node.weights[1]].shape == (rows*d, d), "invalid recurrent projection")
    journal = node.op_id + ".recurrence"
    ctx.tape.temp(journal, ctx.bucket*d*4)
    wx, first = _g_dot(ctx, node.weights[0], "wx", "gate*D+j", f"src[m*{width}u+i]", "u")
    wh, second = _g_dot(ctx, node.weights[1], "wh", "gate*D+j",
                        "parent<0 ? float(initial[i]) : history[uint(parent)*D+i]", "v")
    update = "float next_value=a[0]+b[0];"
    if rows == 3:
        update = """
            float old=parent<0 ? float(initial[j]) : history[uint(parent)*D+j];
            float z=selkie_sigmoid(a[1]+b[1]);
            float next_value=(1.f-z)*tanh(a[2]+selkie_sigmoid(a[0]+b[0])*b[2])+z*old;
        """
    out, = node.outputs
    args = [_g_in(ctx, x, "src"), ("initial", _g_type(ctx.states[state].dtype), ctx.state_arg(state)),
            *wx, *wh, ("history", "float", journal, True), _g_out(out)]
    ctx.tape.emit("selkie_recurrence", (1, 1, 1), (128, 1, 1), args, f"""
        constexpr uint D={d}, G={rows};
        for (uint m=0; m<M; ++m) {{
            int parent=rcb.anc[m];
            for (uint j=li; j<D; j+=128) {{
                float a[G], b[G];
                for (uint gate=0; gate<G; ++gate) {{
                    {first}
                    {second}
                    a[gate]=u;
                    b[gate]=v;
                }}
                {update}
                history[m*D+j]=next_value;
                out[m*D+j]={_g_type(out.dtype)}(next_value);
            }}
            threadgroup_barrier(mem_flags::mem_device);
        }}
    """, helpers=_g_helpers(args))


def _g_hyper(ctx, node, p):
    mode, c, d, rank = (p[k] for k in ("mode", "C", "d", "rank"))
    wide = c*d
    x, *rest = node.inputs
    out = node.outputs[0]
    src, dst = _g_in(ctx, x, "src"), _g_out(out)
    if mode == "init":
        return _g_columns(ctx, "selkie_hc_init", wide, [src, dst], f"""
            out[r*{wide}u+j]={dst[1]}(src[r*{d}u+j%{d}u]);
        """)
    if mode == "inject":
        args = [src, _g_in(ctx, rest[0], "delta"), _g_in(ctx, rest[1], "alpha"), dst]
        return _g_columns(ctx, "selkie_hc_inject", wide, args, f"""
            uint ix=r*{wide}u+j;
            float v=float(src[ix])+float(alpha[r*{c}u+j/{d}u])*float(delta[r*{d}u+j%{d}u]);
            out[ix]={dst[1]}(v);
        """)

    # Normalization already happened at the preceding SSA edge. Only the
    # declared outputs are rounded, keeping the low-rank SiLU in float.
    low = node.op_id + ".hc_low"
    ctx.tape.temp(low, ctx.bucket*rank*4)
    read = f"src[r*{wide}u+i]"
    down, dot = _g_dot(ctx, node.weights[0], "down", "j", read, "z", weight_only=True)
    _g_columns(ctx, "selkie_hc_down", rank, [src, *down, ("low", "float", low, True)], f"""
        {dot}
        z/={c}.f;
        low[r*{rank}u+j]=z*selkie_sigmoid(z);
    """)
    up, dot = _g_dot(ctx, node.weights[1], "up", "channel", f"low[r*{rank}u+i]", "gate",
                     weight_only=True)
    _g_columns(ctx, "selkie_hc_read", d, [src, ("low", "float", low), *up, dst], f"""
        float sum=0.f;
        for (uint channel=j; channel<{wide}u; channel+={d}u) {{
            {dot}
            sum+=float(src[r*{wide}u+channel])*selkie_sigmoid(gate);
        }}
        out[r*{d}u+j]={dst[1]}(sum/{c}.f);
    """)
    if mode == "read":
        inject, dot = _g_dot(ctx, node.weights[2], "inject", "j", read, "v", weight_only=True)
        alpha = _g_out(node.outputs[1])
        _g_columns(ctx, "selkie_hc_alpha", c, [src, *inject, alpha], f"""
            {dot}
            out[r*{c}u+j]={alpha[1]}(2.f*selkie_sigmoid(v/{c}.f));
        """)


def _g_delta(ctx, node, p):
    """One SIMD group owns one value channel and its private tree of state rows."""
    hk, hv, dk, dv = (p[k] for k in ("H_k", "H_v", "D_k", "D_v"))
    x, a, b = node.inputs[:3]
    state, = node.state_reads
    y, journal = node.outputs
    alog, scale = _weight_read(ctx, node.weights[0], "alog", "vh")
    bias, dt = _weight_read(ctx, node.weights[1], "bias", "vh")
    args = [_g_in(ctx, x, "x"), _g_in(ctx, a, "a"), _g_in(ctx, b, "b"), *alog, *bias,
            ("initial", "float", ctx.state_arg(state)), _g_out(y), _g_out(journal, "journal")]
    ctx.tape.emit("selkie_delta_tree", (hv*dv, 1, 1), (32, 1, 1), args, f"""
        constexpr uint DK={dk}, DV={dv}, HV={hv}, REPEAT={hv//hk};
        constexpr uint K={hk*dk}, V=HV*DV, W=2*K+V, J=K+V+HV, S=(DK+31)/32;
        uint j=tg.x, vh=j/DV, kh=vh/REPEAT;
        float states[{ctx.bucket}][S];
        for (uint m=0; m<M; ++m) {{
            int parent=rcb.anc[m];
            uint base=m*W+kh*DK;
            float q[S], k[S], qs=0.f, ks=0.f;
            for (uint i=lane; i<DK; i+=32) {{
                float qi=float(x[base+i]), ki=float(x[base+K+i]);
                q[i/32]=qi;
                k[i/32]=ki;
                qs+=qi*qi;
                ks+=ki*ki;
            }}
            float qscale=rsqrt(simd_sum(qs)+{_g_float(p['eps'])})*{_g_float(dk**-.5)};
            float kscale=rsqrt(simd_sum(ks)+{_g_float(p['eps'])});
            float step=float(a[m*HV+vh])+{dt};
            // log(1+t) = 2 atanh(t/(2+t)) retains small positive increments.
            float t=exp(-abs(step));
            float gamma=exp(-exp({scale})*(max(step,0.f)+2.f*atanh(t/(2.f+t))));
            float prediction=0.f;
            for (uint i=lane; i<DK; i+=32) {{
                float prev=parent<0 ? initial[j*DK+i] : states[parent][i/32];
                float prior=gamma*prev, key=k[i/32]*kscale;
                states[m][i/32]=prior;
                k[i/32]=key;
                prediction+=prior*key;
                if (j%(DV*REPEAT)==0) journal[m*J+kh*DK+i]=key;
            }}
            float u=selkie_sigmoid(float(b[m*HV+vh]))*(float(x[m*W+2*K+j])-simd_sum(prediction));
            float value=0.f;
            for (uint i=lane; i<DK; i+=32) {{
                float updated=fma(u,k[i/32],states[m][i/32]);
                states[m][i/32]=updated;
                value+=updated*(q[i/32]*qscale);
            }}
            value=simd_sum(value);
            if (!lane) {{
                out[m*V+j]={_g_type(y.dtype)}(value);
                journal[m*J+K+j]=u;
                if (j%DV==0) journal[m*J+K+V+vh]=gamma;
            }}
        }}
    """, helpers=_g_helpers(args))


def _sparse_project(ctx, node, p, index, dst):
    """RMS with a unit-offset gain, then partial NeoX rotation at the logical time."""
    h, kv, d, ih, r, block = (p[k] for k in ("H", "KV", "HD", "index_heads", "index_dim", "block_size"))
    heads, width = ((h, d), (kv, d), (ih, r), (1, r))[index]
    src = node.inputs[(0, 1, 3, 4)[index]]
    stride = width*(2 if index == 0 and p["o_gate"] else 1)
    weight = node.weights[index]
    scales, gain = _weight_read(ctx, weight, "gain", "j")
    offset = "0.f" if ctx.weights[weight].plus1_folded else "1.f"
    args = [_g_in(ctx, src, "src"), *scales, dst]
    load = f"float x=float(src[head*{stride}u+j]);"
    if index == 1:
        args.extend([_g_in(ctx, node.inputs[2], "v"), _g_out(node.outputs[2], "values")])
        load += f"values[base+j]={args[-1][1]}(bf16_fence(float(v[base+j])));"
    if index == 3:
        args.extend([("tail", "bfloat", ctx.state_arg(node.state_reads[2])),
                     _g_out(node.outputs[4], "raw")])
        # Incomplete blocks have no pending index key. Write their raw rows
        # regardless, so a later commit can retain the accepted suffix.
        load = f"""
            raw[base+j]=bfloat(bf16_fence(float(src[base+j])));
            float x=0.f;
            if ((pos+1)%B==0) {{
                for (uint t=pos+1-B; t<=pos; ++t) {{
                    if (t<rcb.pos) x+=float(tail[(t%B)*D+j]);
                    else {{
                        uint row=m;
                        for (uint lag=pos-t; lag; --lag) row=uint(rcb.anc[row]);
                        x+=bf16_fence(float(src[row*D+j]));
                    }}
                }}
                x=bf16_fence(x/float(B));
            }}
        """
    time = "pos+1-B" if index == 3 else "pos"
    rope = p["rope_dim"]
    ctx.tape.emit("selkie_index_project", (heads, ctx.bucket, 1), (32, 1, 1), args, f"""
        constexpr uint D={width}, R={rope}, half_r={max(1, rope//2)};
        {f"constexpr uint B={block};" if index == 3 else ""}
        uint m=tg.y, head=m*{heads}u+tg.x, base=head*D;
        if (m>=M) return;
        uint pos=rcb.row_pos[m];
        threadgroup float buf[D];
        float ss=0.f;
        for (uint j=lane; j<D; j+=32) {{
            {load}
            buf[j]=x;
            ss+=x*x;
        }}
        float inv=rsqrt(simd_sum(ss)/float(D)+{_g_float(p['eps'])});
        for (uint j=lane; j<D; j+=32)
            buf[j]=bf16_fence(buf[j]*inv*({offset}+{gain}));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j=lane; j<D; j+=32) {{
            float z=buf[j];
            if (j<R) {{
                uint pair=j%half_r;
                float phase=float({time})*pow({_g_float(p['theta'])},-float(pair)/float(half_r));
                float other=j<half_r ? -buf[j+half_r] : buf[j-half_r];
                z=z*cos(phase)+other*sin(phase);
            }}
            out[base+j]={dst[1]}(bf16_fence(z));
        }}
    """, helpers=_g_helpers(args))


def _g_sparse(ctx, node, p):
    h, d, ih, r, block, budget = (p[k] for k in ("H", "HD", "index_heads", "index_dim", "block_size", "budget"))
    keep, count = budget//block, max(1, ctx.max_len//block)

    def temp(key, size):
        name = node.op_id + "." + key
        ctx.tape.temp(name, ctx.bucket*size)
        return name

    q = temp("query", 2*h*d)
    iq = temp("index_query", 2*ih*r)
    selected = temp("selected_blocks", 4*keep)
    scores = temp("index_scores", 4*count)
    for i, dst in enumerate((("out", "bfloat", q, True), _g_out(node.outputs[1]),
                             ("out", "bfloat", iq, True), _g_out(node.outputs[3]))):
        _sparse_project(ctx, node, p, i, dst)

    args = [("query", "bfloat", iq), ("blocks", "bfloat", ctx.state_arg(node.state_reads[1])),
            _g_in(ctx, node.outputs[3].name, "fresh"), ("scores", "float", scores, True)]
    ctx.tape.emit("selkie_index_score", (count, ctx.bucket, 1), (32, 1, 1), args, f"""
        constexpr uint R={r}, IH={ih}, B={block}, N={count};
        uint b=tg.x, m=tg.y;
        if (m>=M) return;
        uint length=rcb.row_pos[m]+1;
        if (length>{ctx.max_len}u || length<={budget}u || b>=length/B) return;
        device const bfloat *key;
        if (b<rcb.pos/B) key=blocks+b*R;
        else {{
            uint row=m;
            for (uint lag=length-(b+1)*B; lag; --lag) row=uint(rcb.anc[row]);
            key=fresh+row*R;
        }}
        float score=0.f;
        for (uint head=0; head<IH; ++head) {{
            float s=0.f;
            for (uint j=lane; j<R; j+=32)
                s+=float(query[(m*IH+head)*R+j])*float(key[j]);
            float dot=simd_sum(s);
            score+=finite_bits(dot) ? max(0.f,dot) : (dot<0.f ? 0.f : NAN);
        }}
        if (!lane) scores[m*N+b]=score*{_g_float(r**-.5)};
    """, helpers=headers._HEADER)
    # Rank only complete blocks. Equal scores retain their original order.
    # The partial tail bypasses selection and is appended during GQA.
    _g_columns(ctx, "selkie_index_select", count,
               [("scores", "float", scores), ("selected", "uint", selected, True)], f"""
        constexpr uint N={count}, K={keep};
        uint length=rcb.row_pos[r]+1, n=length/{block}u;
        if (length>{ctx.max_len}u || j>=n) return;
        uint rank=j;
        if (length>{budget}u) {{
            float s=scores[r*N+j];
            if (!finite_bits(s)) s=-INFINITY;
            rank=0;
            for (uint i=0; i<n && rank<K; ++i) {{
                float other=scores[r*N+i];
                if (!finite_bits(other)) other=-INFINITY;
                rank+=uint(other>s || (other==s && i<j));
            }}
        }}
        if (rank<K) selected[r*K+rank]=j;
    """)
    _emit_gqa(ctx, node, p, sparse=(q, selected))


def _g_forward(ctx, node, p):
    """Serialize epochs through SSA dependencies and expose carrier panel reductions."""
    carrier = node.op is OpKind.DeferredCarrier
    forwarded = node.outputs[:1] if carrier else node.outputs
    for key, out in zip(node.inputs, forwarded):
        src = ctx.tensors.get(key)
        require((src is None or src.shape == out.shape) and len(out.shape) >= 2
                and out.shape[0] == ctx.graph.model.max_batch
                and out.shape[1] <= ctx.graph.model.max_verify_m,
                f"unsupported stacked layout forwarding for {node.op_id}")
        width = prod(out.shape[2:])
        _g_columns(ctx, "selkie_forward", width, [_g_in(ctx, key, "src"), _g_out(out)], f"""
            uint ix=r*{width}u+j;
            out[ix]={_g_type(out.dtype)}(src[ix]);
        """)
    if carrier and len(node.outputs) > 1:
        partial, = node.outputs[1:]
        _g_reduce(ctx, replace(node, outputs=(partial,)), {"monoid": p["partial_monoid"]},
                  panels=partial.shape[-1])


def stacked_join_stride(ctx, node):
    """Elements per partial for one stream, with room for every row bucket."""
    out, = node.outputs
    src = ctx.tensors[node.inputs[0]]
    require(src.shape[1:] == out.shape and len(out.shape) >= 2
            and out.shape[0] == ctx.graph.model.max_batch, "invalid stacked join shape")
    return max(ctx.bucket, out.shape[1]) * prod(out.shape[2:])


def _g_join(ctx, node, p):
    out, = node.outputs
    keys = node.inputs
    src = ctx.tensors[keys[0]]
    stacked = len(keys) == 1
    count = src.shape[0] if stacked else len(keys)
    width = prod(out.shape[2:])
    typ = _g_type(src.dtype)
    if typ == "bfloat":
        typ = "float"  # the oracle stores rounded BF16 inputs in FP32
    args = []
    if stacked:
        stride = stacked_join_stride(ctx, node)
        args.append(_g_in(ctx, src.name, "src"))
        load = f"for (uint i=0; i<N; ++i) values[i]={typ}(src[i*{stride}ul+ix]);"
    elif count <= 28:
        args.extend(_g_in(ctx, key, f"src{i}") for i, key in enumerate(keys))
        load = " ".join(f"values[{i}]={typ}(src{i}[ix]);" for i in range(count))
    else:
        # Pack wide joins in bounded argument groups, retaining the requested
        # reduction tree independently of the Metal buffer argument limit.
        temp = node.op_id + ".join_inputs"
        ctx.tape.temp(temp, ctx.bucket*width*count*8)
        for first in range(0, count, 28):
            chunk = keys[first:first+28]
            sources = [_g_in(ctx, key, f"src{i}") for i, key in enumerate(chunk)]
            stores = " ".join(f"dst[ix*{count}u+{first+i}u]={typ}(src{i}[ix]);" for i in range(len(chunk)))
            _g_columns(ctx, "selkie_join_pack", width, [*sources, ("dst", typ, temp, True)],
                       f"uint ix=r*{width}u+j; {stores}")
        args.append(("src", typ, temp))
        load = "for (uint i=0; i<N; ++i) values[i]=src[ix*N+i];"
    _g_columns(ctx, "selkie_join_reduce", width, [*args, _g_out(out)], f"""
        constexpr uint N={count}, F={p['fanin']};
        uint ix=r*{width}u+j;
        {typ} values[N];
        {load}
        for (uint n=N; n>1; n=(n+F-1)/F) {{
            for (uint a=0; a<n; a+=F) {{
                {typ} total=values[a];
                for (uint b=a+1; b<min(n,a+F); ++b) total+=values[b];
                values[a/F]=total;
            }}
        }}
        out[ix]={_g_type(out.dtype)}(values[0]);
    """)


def emit_generic(f, ctx):
    if f.pattern == "dense_swiglu":
        return _g_dense_swiglu(ctx, f)
    if f.pattern == "fanout_linear":
        return _g_linear(ctx, f.ops)
    if f.pattern in ("lm_head_select", "shortlist_lm_head"):
        head, *middle, select = f.ops
        return _g_select(ctx, select, ctx.attrs(select), head=head,
                         gather=middle[0] if middle else None)
    node, = f.ops
    if node.op is OpKind.CustomOp:
        from ...registry import emit_custom_op
        start = len(ctx.tape.ops)
        emit_custom_op(node, "metal4", ctx, registry=ctx.custom_registry)
        require(len(ctx.tape.ops) > start, f"CustomOp {node.op_id!r} emitted no Metal kernels")
        return
    if node.op is OpKind.Linear:
        return _g_linear(ctx, (node,))
    emit = {OpKind.EmbeddingLookup: _g_embed, OpKind.RMSNorm: _g_norm,
            OpKind.ElementwiseAct: _g_act, OpKind.RowReduce: _g_reduce,
            OpKind.TopKRouter: _g_router, OpKind.GroupedMoE: _g_moe,
            OpKind.CrossBlockMix: _g_mix, OpKind.GatedLowRankMix: _g_low_rank,
            OpKind.RecurrentCell: _g_recurrent, OpKind.ShortlistGather: _g_shortlist,
            OpKind.HyperConnection: _g_hyper, OpKind.GatedDeltaNet: _g_delta,
            OpKind.SparseIndexerAttention: _g_sparse,
            OpKind.DeferredCarrier: _g_forward, OpKind.RegionEpoch: _g_forward,
            OpKind.JoinReduce: _g_join,
            OpKind.StochasticSelect: _g_select}[node.op]
    emit(ctx, node, ctx.attrs(node))


def _always(region, ctx):
    return True


def _defaults():
    fast = ("embed_init_hc", "mtp_input", "hc_read", "hc_inject_norm",
            "delta_block", "qsa_block", "routed_shared_moe", "lm_head_select",
            "batched_state_commit", "op:Linear", "op:HyperConnection")
    generic = ("CustomOp", "EmbeddingLookup", "RMSNorm", "Linear", "ElementwiseAct", "RowReduce",
               "CrossBlockMix", "GatedLowRankMix", "TopKRouter", "GroupedMoE", "StochasticSelect",
               "RecurrentCell", "ShortlistGather", "HyperConnection", "GatedDeltaNet",
               "SparseIndexerAttention", "DeferredCarrier", "JoinReduce", "RegionEpoch")
    state = ("PositionalEncode", "KVQuantCommit", "GQAAttention", "CausalConv", "TreeVerifyCommit")
    entries = [EmitterEntry("certified." + p, (p,), 100, certified_match, emit_certified) for p in fast]
    for pattern in ("post_qkv_glue", "residual_rmsnorm", "residual_rmsnorm_quant", "proj_residual"):
        entries.append(EmitterEntry(pattern, (pattern,), 75, _always, emit_glue, supports_icb=True))
    for names, emit in ((generic, emit_generic), (state, emit_state)):
        entries.extend(EmitterEntry(name, ("op:" + name,), 10, _always, emit, supports_icb=True)
                       for name in names)
    for pattern in ("lm_head_select", "shortlist_lm_head"):
        entries.append(EmitterEntry(pattern, (pattern,), 50, _g_head_match, emit_generic, supports_icb=True))
    for pattern in ("dense_swiglu", "fanout_linear", "batched_state_commit"):
        emit = emit_state if pattern == "batched_state_commit" else emit_generic
        entries.append(EmitterEntry(pattern, (pattern,), 50, _always, emit, supports_icb=True))
    return EmitterRegistry(tuple(entries))


DEFAULT_REGISTRY = _defaults()
