"""Logical target and draft graphs. A visit shares weights but owns its history."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import Enum
from math import isclose, isfinite
from typing import Any

from ..contracts import CanonicalTarget, DraftKLNeutral, OrderPolicy
from ..ir import LayerVisit, ModelSpec, OpNode, StateSlot, TensorSpec, WeightPack, WeightSpec
from ..ops import OpKind


_TREE = ("ancestors", "active_M")
_POSITION = ("position", *_TREE)


class CoordinateFrame(str, Enum):
    STANDARD = "standard"
    HADAMARD_128 = "hadamard_128"
    ORTHOGONAL_D = "orthogonal_d"


@dataclass(frozen=True, slots=True)
class FramedTensor:
    name: str
    frame: CoordinateFrame
    group_size: int = 0

    def __post_init__(self):
        if not isinstance(self.name, str) or not isinstance(self.frame, CoordinateFrame):
            raise TypeError("expected a tensor name and CoordinateFrame")
        if type(self.group_size) is not int or self.group_size < 0:
            raise ValueError("group_size must be a nonnegative integer")
        if self.frame is CoordinateFrame.HADAMARD_128 and self.group_size not in (0, 128):
            raise ValueError("HADAMARD_128 requires group_size 0 or 128")


def require_matching_frame(lhs: FramedTensor | CoordinateFrame, rhs: FramedTensor | CoordinateFrame,
                           *, op: str = "dot") -> CoordinateFrame:
    """Reject mixed bases and incompatible explicit group sizes before a contraction."""
    def tensor(value, side):
        if isinstance(value, CoordinateFrame):
            return FramedTensor(side, value)
        if isinstance(value, FramedTensor):
            return value
        raise TypeError(f"{op}: {side} must be a FramedTensor or CoordinateFrame")

    left, right = tensor(lhs, "lhs"), tensor(rhs, "rhs")
    if left.frame is not right.frame or (left.group_size and right.group_size
                                         and left.group_size != right.group_size):
        raise ValueError(f"{op}: incompatible coordinate frames or groups: lhs={left!r}, rhs={right!r}")
    return left.frame


_ALIASES = {
    "hidden_size": "d_model", "num_attention_heads": "n_heads", "num_key_value_heads": "kv_heads",
    "n_routed_experts": "n_experts", "num_experts_per_tok": "top_k", "intermediate_size": "expert_dim",
    "routed_scaling_factor": "route_scale", "mlp_gate_softcap": "gate_cap", "mlp_up_softcap": "up_cap",
    "final_logit_softcapping": "final_logit_softcap", "num_layers": "num_hidden_layers",
}
_CHECKPOINT_FIELDS = ("route_scale", "gate_cap", "up_cap", "log_scaling_n_floor",
                      "log_scaling_alpha", "vocab_size", "unpadded_vocab_size")
_GEOMETRY_FIELDS = ("d_model", "n_heads", "kv_heads", "head_dim", "n_experts", "top_k", "expert_dim",
                    "final_logit_softcap", "sliding_window_size", "rms_norm_eps")


def _checkpoint_values(cfg_dict: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(cfg_dict, Mapping):
        raise TypeError("checkpoint config must be a mapping")
    cfg = cfg_dict.get("text_config", cfg_dict)
    if not isinstance(cfg, Mapping):
        raise TypeError("text_config must be a mapping")
    values = {f.name: cfg[f.name] for f in fields(InklingConfig) if f.name in cfg}
    for alias, name in _ALIASES.items():
        if alias in cfg:
            values.setdefault(name, cfg[alias])
    loop = cfg.get("loop_config", {})
    if not isinstance(loop, Mapping):
        raise TypeError("loop_config must be a mapping")
    for name, key in (("loop_start", "core_start"), ("loop_end", "core_end"), ("loop_passes", "num_passes")):
        for alias in (name, key, name.removeprefix("loop_")):
            if alias in loop:
                values.setdefault(name, loop[alias])
    return values


@dataclass(frozen=True, slots=True)
class InklingConfig:
    d_model: int = 2304
    vocab_size: int = 200058
    unpadded_vocab_size: int | None = None
    n_heads: int = 24
    kv_heads: int = 8
    head_dim: int = 128
    n_experts: int = 128
    top_k: int = 8
    expert_dim: int = 1152
    route_scale: float = 2.5
    gate_cap: float = 7.0
    up_cap: float = 7.0
    final_logit_softcap: float = 30.0
    log_scaling_n_floor: float | None = None
    log_scaling_alpha: float | None = None
    qk_l2_clip_threshold: float | None = None
    rel_l2_clip_threshold: float | None = None
    sliding_window_size: int = 1024
    rms_norm_eps: float = 1e-6
    num_hidden_layers: int = 24
    loop_start: int = 6
    loop_end: int = 18
    loop_passes: int = 3

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None and field.default is None:
                continue
            if field.type in (int, int | None):
                minimum = 0 if field.name == "loop_start" else 1
                if type(value) is not int or value < minimum:
                    raise ValueError(f"{field.name} must be an integer >= {minimum}")
            elif type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"{field.name} must be finite and positive")
        if self.effective_vocab_size > self.vocab_size:
            raise ValueError("unpadded_vocab_size exceeds vocab_size")
        if not self.loop_start < self.loop_end <= self.num_hidden_layers:
            raise ValueError("expected 0 <= loop_start < loop_end <= num_hidden_layers")

    @property
    def effective_vocab_size(self) -> int:
        return self.vocab_size if self.unpadded_vocab_size is None else self.unpadded_vocab_size

    def order(self) -> tuple[int, ...]:
        return (tuple(range(self.loop_start)) + tuple(range(self.loop_start, self.loop_end)) * self.loop_passes
                + tuple(range(self.loop_end, self.num_hidden_layers)))

    @classmethod
    def from_checkpoint_config(cls, cfg_dict: Mapping[str, Any]) -> "InklingConfig":
        return cls(**_checkpoint_values(cfg_dict))

    def validate_against_checkpoint_config(self, cfg_dict: Mapping[str, Any]) -> None:
        values = _checkpoint_values(cfg_dict)
        checkpoint = InklingConfig(**values)
        mismatches = []
        for name in (*_CHECKPOINT_FIELDS, *_GEOMETRY_FIELDS):
            if name in _GEOMETRY_FIELDS and name not in values:
                continue
            actual, expected = getattr(self, name), getattr(checkpoint, name)
            equal = actual == expected
            if actual is not None and expected is not None and (type(actual) is float or type(expected) is float):
                equal = isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12)
            if not equal:
                mismatches.append(f"{name}: logical={actual!r} != checkpoint={expected!r}")
        if mismatches:
            raise ValueError("Inkling checkpoint mismatches:\n" + "\n".join(mismatches))


_DEFAULT = InklingConfig()
_TINY = InklingConfig(d_model=128, vocab_size=256, n_heads=2, kv_heads=1, n_experts=4,
                      top_k=2, expert_dim=128, num_hidden_layers=3, loop_start=1, loop_end=2, loop_passes=2)
_NAME = "Inkling-2-Mini"
_METADATA = ("vocab_size", "unpadded_vocab_size", "log_scaling_n_floor", "log_scaling_alpha",
             "qk_l2_clip_threshold", "rel_l2_clip_threshold")


def _target_name(config):
    # V1 has closed op schemas and no metadata field. Keep only checkpoint facts
    # that cannot be recovered from the active vocabulary and operation attributes.
    if config is None:
        return _NAME
    metadata = {key: getattr(config, key) for key in _METADATA if getattr(config, key) is not None}
    if config.unpadded_vocab_size is None:
        del metadata["vocab_size"]
    return _NAME + " " + json.dumps(metadata, sort_keys=True, separators=(",", ":")) if metadata else _NAME


def validate_inkling_spec_against_checkpoint(spec: ModelSpec, cfg_dict: Mapping[str, Any]) -> None:
    """Read the logical settings from the graph, including every repeated visit."""
    name, _, suffix = spec.name.partition(" ")
    if name != _NAME:
        raise ValueError("expected an Inkling target")
    metadata = json.loads(suffix) if suffix else {}
    if not isinstance(metadata, dict) or metadata.keys() - set(_METADATA):
        raise ValueError("invalid Inkling checkpoint metadata")
    metadata.setdefault("vocab_size", spec.vocab)
    weights = {weight.name: weight for pack in spec.weight_packs for weight in pack.weights}
    values = {}

    def record(field, value):
        if values.setdefault(field, value) != value:
            raise ValueError(f"inconsistent {field} across Inkling operations")

    def check_vocab(op, width):
        if (width != spec.vocab or len(op.weights) != 1 or op.weights[0] not in weights
                or weights[op.weights[0]].shape != (spec.vocab, spec.d_model)):
            raise ValueError(f"vocab_size or d_model disagrees with {op.op_id}")

    record("d_model", spec.d_model)
    embedding, = (op for op in spec.pre_ops if op.op is OpKind.EmbeddingLookup)
    head, = (op for op in spec.post_ops if op.op is OpKind.Linear)
    record("d_model", dict(embedding.attrs)["d"])
    check_vocab(embedding, dict(embedding.attrs)["vocab"])
    check_vocab(head, head.outputs[0].shape[-1])
    record("final_logit_softcap", dict(head.attrs)["softcap"])
    for op in spec.ops:
        attrs = dict(op.attrs)
        if op.op is OpKind.RMSNorm:
            record("rms_norm_eps", attrs["eps"])
        elif op.op is OpKind.GQAAttention:
            record("n_heads", attrs["H"])
            record("kv_heads", attrs["KV"])
            record("head_dim", attrs["HD"])
            if attrs["window"]:
                record("sliding_window_size", attrs["window"])
        elif op.op in (OpKind.TopKRouter, OpKind.GroupedMoE):
            record("n_experts", attrs["E"])
            record("top_k", attrs["K"])
            if op.op is OpKind.TopKRouter:
                record("route_scale", attrs["scale"])
            else:
                record("expert_dim", attrs["f"])
                record("gate_cap", attrs["gate_cap"])
                record("up_cap", attrs["up_cap"])
    missing = [key for key in (*_GEOMETRY_FIELDS, "route_scale", "gate_cap", "up_cap") if key not in values]
    if missing:
        raise ValueError(f"missing Inkling operations for {', '.join(missing)}")
    logical = InklingConfig(**metadata, **values)
    if logical.effective_vocab_size != spec.vocab:
        raise ValueError("effective_vocab_size disagrees with logical graph")
    logical.validate_against_checkpoint_config(cfg_dict)


def inkling_2_mini(*, max_batch=1, max_len=4096, max_verify_m=8, tiny=False,
                   config: InklingConfig | None = None) -> ModelSpec:
    """Use tiny=True for a small fixture. An explicit config determines the entire target geometry."""
    if config is not None and not isinstance(config, InklingConfig):
        raise TypeError("config must be an InklingConfig")
    cfg = config or (_TINY if tiny else _DEFAULT)
    return _build(cfg.order(), max_batch, max_len, max_verify_m, tiny=tiny, config=config)


def _build(order, batch, length, m, *, tiny, draft=None, config=None):
    cfg = config or (_TINY if tiny else _DEFAULT)
    d, vocab, heads, kv_heads = cfg.d_model, cfg.effective_vocab_size, cfg.n_heads, cfg.kv_heads
    experts, top_k, f = cfg.n_experts, cfg.top_k, cfg.expert_dim
    q_width, kv_width = heads * cfg.head_dim, kv_heads * cfg.head_dim
    window = cfg.sliding_window_size
    rows = (batch, m)
    slots, visits, pending, commits = [], [], [], []
    head = len(set(order))
    packs = {i: {} for i in range(head + 1)}
    pack_id, prefix, ops = head, "", []

    def weight(label, shape, codec="bf16", role="none", *, local=False):
        pid = local_id if local else pack_id
        name = f"p{pid}.{label}"
        group = {"nvfp4": 16, "mxfp8": 32}.get(codec, 0)
        packs[pid][name] = WeightSpec(name, shape, codec, group, repack_role=role)
        return name

    def emit(opcode, inputs, outputs, weights=(), *, reads=(), writes=(), **attrs):
        results = tuple(TensorSpec(prefix + name, dtype, rows + ((n,) if n else ()))
                        for name, n, dtype in outputs)
        op = OpNode(results[0].name, OpKind(opcode), inputs, results, weights, reads, writes,
                    OrderPolicy.ORDERED, tuple(sorted(attrs.items())))
        ops.append(op)
        return tuple(t.name for t in results)

    def norm(label, x):
        return emit("RMSNorm", (x,), ((label, d, "bf16"),), (weight(label, (d,)),),
                    dim=d, eps=cfg.rms_norm_eps, per_head=False, rot128=False, defer_peak=False)[0]

    def linear(x, width, parts, *, role="dense_w8a8", cap=0.):
        segments = tuple(size for _, size in parts)
        w = weight(parts[0][0], (sum(segments), width), "w8a8", role)
        return emit("Linear", (x,), tuple((name, size, "bf16") for name, size in parts),
                    (w,), codec="w8a8", rot128=True, segments=segments, softcap=cap, bias=False)

    def add(label, a, b):
        return emit("ElementwiseAct", (a, b), ((label, d, "bf16"),),
                    op="add", gate_cap=0., up_cap=0.)[0]

    def history(label, shape, dtype, kind, rule, *values):
        name = prefix + label
        slots.append(StateSlot(name, (batch, *shape), dtype, kind, "episode", rule))
        commits.append(name)
        pending.extend(values)
        return name

    def conv(label, x, width, taps=None):
        history_name = history(label + "_hist", (3, width), "f32", "conv_hist", "tree_path_prefix", x)
        weights = (weight(label, (4, width)),)
        dynamic = taps is not None
        extra = (taps,) if dynamic else ()
        if not dynamic:
            weights += (weight(label + "_bias", (width,)),)
        return emit("CausalConv", (x, *extra, *_TREE), ((label, width, "bf16"),), weights,
                    reads=(history_name,), taps=4, dynamic_taps=dynamic, tree_mode=True,
                    bias=not dynamic, res=True)[0]

    x, = emit("EmbeddingLookup", ("tokens",), (("embedding", d, "bf16"),),
              (weight("embedding", (vocab, d), role="embedding"),),
              vocab=vocab, d=d, codec="bf16")
    pre = tuple(ops)
    previous, blocks = {}, [x]
    for visit, pack_id in enumerate(order):
        prefix, ops = f"v{visit}.", []
        local_id = None if draft else head + 1 + visit
        sliding = pack_id != 1 if draft else pack_id % 6 != 5
        cap = min(length, window + (0 if draft else m)) if sliding else length
        kv_codec = "bf16" if draft else "fp8"
        sources = tuple(blocks[-4:])
        if draft:
            mix = weight("alpha", (len(sources),))
        else:
            packs[local_id] = {}
            mix = weight("query", (d,), local=True)
        y, = emit("CrossBlockMix", sources, (("mix", d, "bf16"),), (mix,),
                  mode="fixed_alpha" if draft else "softmax_read", S=len(sources))
        if pack_id in previous:
            y, = emit("GatedLowRankMix", (y, previous[pack_id]), (("loop", d, "bf16"),),
                      (weight("down_gate", (64, d)), weight("up_gate", (d, 64))),
                      rank=64, act="tanh", residual_blend=True)
        parts = (("q", q_width), ("k", kv_width), ("v", kv_width))
        if not draft:
            parts += (("r", heads * 16), ("sink", heads), ("gate", q_width))
        normalized = norm("attention_norm", y)
        q, k, v, *extra = linear(normalized, d, parts, role="qkv_split_ogate")
        if draft:
            q, k = draft.rope(emit, weight, q, k, q_width, kv_width)
        else:
            kt = vt = None
            if not sliding:
                size = kv_heads * 4
                kt, vt = emit("Linear", (normalized,), (("key_taps", size, "bf16"), ("value_taps", size, "bf16")),
                              (weight("kv_taps", (2 * size, d)),), codec="bf16", rot128=False,
                              segments=(size, size), softcap=0., bias=False)
            k = conv("key", k, kv_width, kt)
            v = conv("value", v, kv_width, vt)
            extra[0], = emit("PositionalEncode", (extra[0], *_POSITION), (("relative", heads * window, "bf16"),),
                             (weight("relative", (window, 16)),), mode="rel_proj",
                             theta=1., scaling=1., q_scale=1.)
        k, v = emit("KVQuantCommit", (k, v, *_POSITION),
                    (("pending_k", kv_width, kv_codec), ("pending_v", kv_width, kv_codec)),
                    codec=kv_codec, ring_cap=cap if sliding else 0, tree_path=True)
        kv = history("kv", (2, cap, kv_heads, cfg.head_dim), kv_codec, "kv_ring" if sliding else "kv_linear",
                     "ring_wrap" if sliding else "append", k, v)
        a, = emit("GQAAttention", (q, k, v, *_POSITION, *extra), (("attention", q_width, "bf16"),),
                  reads=(kv,), H=heads, KV=kv_heads, HD=cfg.head_dim, window=window if sliding else 0,
                  rel=not draft, sinks=not draft, o_gate=not draft, tree=True, kv_codec=kv_codec)
        a, = linear(a, q_width, (("projected", d),))
        x = add("residual", x, a if draft else conv("output", a, d))
        y = norm("mlp_norm", x)
        if draft:
            z = draft.mlp(emit, linear, y, d)
        else:
            route = emit("TopKRouter", (y,), (("experts", top_k, "i32"), ("scores", top_k, "f32")),
                         (weight("router", (experts, d)), weight("router_bias", (experts,), "f32")),
                         E=experts, K=top_k, norm="sigmoid_bias", scale=cfg.route_scale, lpt=False)
            codec = "nvfp4" if pack_id < 20 else "mxfp8"
            weights = (weight("gu", (experts, 2 * f, d), codec, f"moe_{codec}_gu"),
                       weight("down", (experts, d, f), codec, f"moe_{codec}_down"))
            z, = emit("GroupedMoE", (y, *route), (("moe", d, "bf16"),), weights,
                      E=experts, K=top_k, f=f, codec=codec, gate_cap=cfg.gate_cap, up_cap=cfg.up_cap,
                      fused_conv=False)
            z = conv("mlp", z, d)
        x = add("out", x, z)
        blocks.append(x)
        previous[pack_id] = x
        reads = tuple(slot for op in ops for slot in op.state_reads)
        visits.append(LayerVisit(visit, pack_id, local_id, tuple(ops), reads))

    pack_id, prefix, ops = head, "", []
    x = norm("final_norm", x)
    if draft:
        logits = draft.head(emit, linear, weight, history, slots, x, d, vocab, batch, length)
    else:
        logits = linear(x, d, (("logits", vocab),), role="lm_head", cap=cfg.final_logit_softcap)
    ids, = emit("StochasticSelect", logits, (("selected", 0, "i32"),),
                mode="best_first" if draft else "greedy", temperature=0., top_p=1.)
    emit("TreeVerifyCommit", (ids, "tokens", *_TREE, "position", *pending),
         (("output_ids", 0, "i32"),), writes=tuple(commits), max_M=m, coupled=False)
    weights = tuple(WeightPack(i, "shared_block" if i < head else "head_embed" if i == head else "visit_local",
                               tuple(ws.values())) for i, ws in packs.items())
    return ModelSpec("DSpark" if draft else _target_name(config), vocab, d, batch, length, m,
                     weights, tuple(slots), pre, tuple(visits), tuple(ops),
                     DraftKLNeutral() if draft else CanonicalTarget())
