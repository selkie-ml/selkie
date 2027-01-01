"""Text checkpoints to typed CoreIR.

Templates take a hidden tensor, optional history operands and logical dense
weights. A pack binding supplies the prefix for all local weight names. The
expanded ABI is tokens[B,T], scalar logical_pos (serving only), and weights
by canonical key. State is owned by visits, including on repeated loop passes.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from enum import Enum
from functools import lru_cache
from types import MappingProxyType

from selkie.core_ir import (
    CoreGraph, CoreMeta, CoreNode, CoreOp, CoreTensor, D, Effect, EffectToken,
    Guard, StateSlotDesc, SymExpr, SymSum, SymVar, TrapCode, VerificationReport,
    VisitInstance, VisitTemplate, VisitTemplateTable, graph_digest, sym_add,
    sym_bounds, verify_graph,
)
from .hf_configs import (
    HFTextConfig, _INK, _Q4, _layer_shapes, _order, expected_weight_shapes, expert_count, parse_hf_config,
)


@dataclass(frozen=True, slots=True)
class WeightBinding:
    """Slice on the physical axis, then optionally transpose the last two axes."""
    source: str
    rows: tuple[int, int] | None = None
    expert: int | None = None
    stride: int | None = None
    offset: int = 0
    role: str = "weight"
    axis: int = 0
    transpose: bool = False
    source_shape: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class HFWeightMap:
    parts: Mapping[str, tuple[WeightBinding, ...]]
    aliases: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class Visit:
    tid: int
    visit_state_slots: tuple[str, ...]
    pack_id: int
    token_in: tuple[EffectToken, ...]
    token_out: tuple[EffectToken, ...]
    window_kind: str
    rope_kind: str
    weight_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LayerStack:
    pre: CoreGraph
    table: tuple[CoreGraph, ...]
    visits: tuple[Visit, ...]
    post: CoreGraph


@dataclass(frozen=True, slots=True)
class LoweredHFModel:
    config: HFTextConfig
    weights: HFWeightMap
    stack: LayerStack
    graph: CoreGraph
    mechanics: frozenset[str]
    report: VerificationReport | None
    nvfp4_weights: frozenset[str] | None = None

    def expand(self) -> CoreGraph:
        return _expand(self.stack, self.weights.aliases)

    def structural_sha256(self) -> str:
        return structural_sha256(self.expand())


_PREFIX = re.compile(r"^(?:(?:module|model|language_model|transformer|backbone)\.)+")
_EXPERT = re.compile(r"(.*\.experts\.)([0-9]+)\.(.*)")


def _strip(key):
    return _PREFIX.sub("", key)


def _layout(c, shapes):
    """Validate physical keys first. Rows in stacked tensors refer to each expert plane."""
    p, f = c.params, c.model_type
    raw = {}
    for src, shape in shapes.items():
        key = _strip(src)
        if f == "gpt_oss":
            key = key.replace(".mlp.gate.", ".mlp.router.")
        if key in raw:
            raise ValueError(f"colliding source {src}")
        if not isinstance(shape, (list, tuple)) or any(type(n) is not int for n in shape):
            raise ValueError(f"invalid shape for {src}")
        raw[key] = src, tuple(shape)
    packed = f == "gpt_oss" and any(k.endswith(("_blocks", "_scales")) for k in raw)
    expected = expected_weight_shapes(c, mxfp4=packed if f == "gpt_oss" else None)
    # Some exporters fuse an otherwise separate GQA projection. Require the
    # complete triplet to be replaced, without accepting mixed duplicates.
    for name in tuple(expected):
        if ".self_attn.q_proj." not in name:
            continue
        fused = name.replace(".q_proj.", ".qkv_proj.")
        if _strip(fused) not in raw or f == "qwen3_next":
            continue
        q, k, v = (expected.pop(name.replace(".q_proj.", f".{part}_proj.")) for part in "qkv")
        expected[fused] = (q[0]+k[0]+v[0], *q[1:])
    aliases = {}
    if p["tie_word_embeddings"]:
        aliases["lm_head.weight"] = "embed_tokens.weight"
        if "lm_head.weight" in raw:
            expected["lm_head.weight"] = (p["vocab_size"], p["hidden_size"])
    parts, logical = defaultdict(list), {}

    def bind(name, shape, **kw):
        parts[name].append(WeightBinding(source, source_shape=actual, **kw))
        logical[name] = shape

    for name, shape in expected.items():
        k = _strip(name)
        if k not in raw:
            raise ValueError(f"missing {k}")
        source, actual = raw.pop(k)
        if actual != shape:
            raise ValueError(f"wrong shape for {source}, expected {shape}, got {actual}")
        k = k.replace("block_sparse_moe.", "mlp.").replace("mlp.router.", "mlp.gate.")
        k = {"embeddings.weight": "embed_tokens.weight", "norm_f.weight": "norm.weight"}.get(k, k)
        m = _EXPERT.fullmatch(k)
        if m:
            base, j, label = m.groups()
            label = {"w1.weight": "gate_proj.weight", "w2.weight": "down_proj.weight",
                     "w3.weight": "up_proj.weight"}.get(label, label)
            e = expert_count(p, int(k.split(".")[1]))
            bind(base+label, (e, *shape), expert=int(j))
        elif ".experts." in k:
            base, suffix = k.split(".experts.")
            gate = suffix.startswith("gate_up")
            bias = suffix.endswith("_bias")
            role = "scales" if suffix.endswith("_scales") else "blocks" if suffix.endswith("_blocks") else "weight"
            width = p["intermediate_size"] if gate else p["hidden_size"]
            inp = p["hidden_size"] if gate else p["intermediate_size"]
            for j, label in enumerate(("gate", "up") if gate else ("down",)):
                key = base+".experts."+label+"_proj."+("bias" if bias else "weight")
                dense = f == "gpt_oss" and not packed and not bias
                opts = dict(axis=2 if dense else 1, transpose=dense)
                if gate:
                    if f == "gpt_oss":
                        opts.update(stride=2, offset=j)
                    else:
                        opts.update(rows=(j*width, (j+1)*width))
                bind(key, (shape[0], width) if bias else (shape[0], width, inp), role=role, **opts)
        elif ".qkv_proj." in k or ".gate_up_proj." in k:
            if ".qkv_proj." in k:
                kv = p["num_key_value_heads"]*p["head_dim"]
                labels, widths = "qkv", (p["num_attention_heads"]*p["head_dim"], kv, kv)
                fused = "qkv"
            else:
                labels, widths, fused = ("gate", "up"), (shape[0]//2,)*2, "gate_up"
            start = 0
            for label, size in zip(labels, widths):
                bind(k.replace(fused+"_proj", label+"_proj"), (size, *shape[1:]), rows=(start, start+size))
                start += size
        else:
            bind(k, shape)
    if raw:
        raise ValueError(f"unmapped {next(iter(raw))}")
    weights = HFWeightMap(MappingProxyType({k: tuple(v) for k, v in parts.items()}),
                          MappingProxyType(aliases))
    return weights, logical


def canonicalize_weight_keys(c: HFTextConfig, shapes: Mapping[str, tuple[int, ...]]) -> HFWeightMap:
    if not isinstance(c, HFTextConfig):
        c = parse_hf_config(c)
    return _layout(c, shapes)[0]


def _validate_bindings(c, weights):
    """Reconstruct the physical inventory and require its exact canonical views.

    For GPT-OSS the checkpoint layout determines the precision fences, even
    when the architecture config was obtained from a differently packed copy.
    """
    shapes = {}
    for views in weights.parts.values():
        if not isinstance(views, tuple) or not views:
            raise ValueError("expected non-empty weight bindings")
        for v in views:
            if (not isinstance(v, WeightBinding) or not isinstance(v.source, str)
                    or not v.source_shape or shapes.setdefault(v.source, v.source_shape) != v.source_shape):
                raise ValueError("invalid weight source geometry")
    if c.model_type == "gpt_oss":
        packed = any(k.endswith("_blocks") for k in shapes)
        if packed != c.params["mxfp4"]:
            c = parse_hf_config(dict(c.to_dict(), mxfp4=packed))
    if canonicalize_weight_keys(c, shapes) != weights:
        raise ValueError("incompatible weight map")
    return c


_F = "float64"
_I = "int64"
_NEG = -1.7976931348623157e308
_FENCE = CoreMeta(rounding_fence=True)


class _Builder:
    """Local SSA namespace. Every helper supplies the result type at definition."""
    def __init__(self, shapes=None, config=None, cap=None, state=False, router_dtype="f32", mla_absorb=False,
                 nvfp4_weights=None):
        self.values, self.inputs, self.nodes, self.guards = [], [], [], []
        self.slots, self.entry, self.exit = [], [], []
        self.shapes = shapes or {}
        self.params = config.params if config else {}
        self.family = config.model_type if config else ""
        self.cap, self.state = cap, state
        self.router_dtype = router_dtype
        self.mla_absorb = mla_absorb
        self.nvfp4_weights = nvfp4_weights
        self.named = {}

    def finish(self, *outputs):
        return CoreGraph(tuple(self.values), tuple(self.inputs), tuple(self.nodes),
                         tuple(x.id for x in outputs), tuple(self.guards),
                         tokens_in=tuple(self.entry), tokens_out=tuple(self.exit),
                         state_slots=tuple(self.slots))

    def tensor(self, shape, dtype=_F, name=""):
        value = CoreTensor(len(self.values), name, shape, dtype)
        self.values.append(value)
        return value

    def arg(self, name, shape, dtype=_F):
        if name not in self.named:
            v = self.tensor(shape, dtype, name)
            self.inputs.append(v.id)
            self.named[name] = v
        return self.named[name]

    def weight(self, name, dtype=None, *, projection=False):
        w = self.arg(name, self.shapes[name], _F if dtype is None else dtype)
        mx = self.params.get("mxfp4") and ".experts." in name and name.endswith(".weight")
        if self.nvfp4_weights is not None:
            nv = name in self.nvfp4_weights
        else:
            nv = (self.params.get("nvfp4") and projection and not mx and name.endswith(".weight")
                  and name not in ("embed_tokens.weight", "lm_head.weight", "mlp.gate.weight",
                                   "mlp.router.weight", "self_attn.relative.weight", "self_attn.kv_taps.weight"))
        if nv and len(w.shape) >= 2 and w.shape[-1] % 16 == 0:
            w = self.emit(CoreOp.QuantDequant, (w,), w.shape, dtype=w.dtype, codec="identity", group_size=16,
                          meta=CoreMeta(rounding_fence=True, attrs=(("format", "nvfp4"),)))
        elif mx:
            # The loader supplies decoded planes. MXFP4 is opaque to the IR codec set.
            w = self.emit(CoreOp.QuantDequant, (w,), w.shape, codec="identity", group_size=32,
                          meta=CoreMeta(rounding_fence=True, attrs=(("format", "mxfp4"),)))
        return w

    def node(self, operation, args, results, *, regions=(), effects=(), meta=CoreMeta(), **params):
        self.nodes.append(CoreNode(operation, tuple(x.id for x in args), tuple(x.id for x in results),
                                   tuple(sorted(params.items())), regions, effects, meta))

    def emit(self, kind, args, shape, dtype=_F, meta=CoreMeta(), **params):
        out = self.tensor(shape, dtype)
        self.node(kind, args, (out,), meta=meta, **params)
        return out

    def const(self, value, shape=(), dtype=_F):
        return self.emit(CoreOp.Const, (), shape, dtype, value=value)

    def iota(self, n, start=0):
        return self.emit(CoreOp.Iota, (), (n,), _I, start=start)

    def cast(self, x, dtype=_I):
        return self.emit(CoreOp.Cast, (x,), x.shape, dtype, rounding_fence=True, meta=_FENCE)

    def view(self, x, *shape):
        return x if x.shape == shape else self.emit(CoreOp.View, (x,), shape, x.dtype)

    def perm(self, x, *axes):
        return self.emit(CoreOp.View, (x,), tuple(x.shape[i] for i in axes), x.dtype, perm=axes)

    def broadcast(self, x, *shape):
        return self.emit(CoreOp.Broadcast, (x,), shape, x.dtype)

    def split(self, x, *sizes, axis=-1):
        i = axis % len(x.shape)
        ys = tuple(self.tensor(x.shape[:i]+(n,)+x.shape[i+1:], x.dtype) for n in sizes)
        self.node(CoreOp.Split, (x,), ys, axis=axis)
        return ys

    def cat(self, *xs, axis=-1):
        shape = list(xs[0].shape)
        for x in xs[1:]:
            shape[axis] = sym_add(shape[axis], x.shape[axis])
        return self.emit(CoreOp.Concat, xs, tuple(shape), xs[0].dtype, axis=axis)

    def map(self, fn, *args, dtype=None, meta=CoreMeta(), **params):
        xs = tuple(x if isinstance(x, CoreTensor) else self.const(x) for x in args)
        shape = xs[0].shape
        for x in xs[1:]:
            if x.shape and x.shape != shape:
                n = max(len(shape), len(x.shape))
                a, b = (1,)*(n-len(shape))+shape, (1,)*(n-len(x.shape))+x.shape
                shape = tuple(j if i == 1 else i for i, j in zip(a, b))
        if dtype is None:
            dtype = "bool" if fn in ("eq", "lt", "le", "ge", "gt", "and", "or") else _F
        return self.emit(CoreOp.SemiringMap, xs, shape, dtype, meta=meta, op=fn, **params)

    def affine(self, x, scale=1., bias=0., dtype=None, meta=CoreMeta(), **params):
        if scale == 1.:
            return self.map("affine", x, dtype=dtype, meta=meta, bias=bias, **params)
        if bias == 0.:
            return self.map("affine", x, dtype=dtype, meta=meta, scale=scale, **params)
        return self.map("affine", x, dtype=dtype, meta=meta, scale=scale, bias=bias, **params)

    def reduce(self, fn, x, axis=-1, keep=False, dtype=None, meta=CoreMeta(), **extra):
        i = axis % len(x.shape)
        shape = x.shape[:i]+((1,) if keep else ())+x.shape[i+1:]
        params = {"op": fn}
        if axis != -1:
            params["axis"] = axis
        if keep:
            params["keepdims"] = True
        params.update(extra)
        return self.emit(CoreOp.Reduce, (x,), x.shape if fn == "softmax" else shape,
                         dtype=_F if dtype is None else dtype, meta=meta, **params)

    def dot(self, equation, *xs, dtype=None, meta=CoreMeta(), **params):
        terms, result = equation.split("->")
        dims = {k: n for term, x in zip(terms.split(","), xs) for k, n in zip(term, x.shape)}
        return self.emit(CoreOp.IndexedContraction, xs, tuple(dims[i] for i in result),
                         dtype=_F if dtype is None else dtype, meta=meta, equation=equation, **params)

    def linear(self, x, label, suffix=".weight", dtype=None, weight_dtype=None,
               meta=CoreMeta(), **params):
        w = self.weight(label+suffix, dtype=weight_dtype, projection=True)
        out_dtype = _F if dtype is None else dtype
        y = self.emit(CoreOp.IndexedContraction, (x, w), x.shape[:-1]+(w.shape[0],),
                      dtype=out_dtype, meta=meta, equation="...i,oi->...o", **params)
        if label+".bias" in self.shapes:
            b = self.weight(label+".bias", dtype=weight_dtype)
            map_params = {"out_dtype": params["out_dtype"]} if "out_dtype" in params else {}
            return self.map("add", y, b, dtype=out_dtype, meta=meta, **map_params)
        return y

    def top(self, x, k, dtype=None, meta=CoreMeta(), **params):
        shape = x.shape[:-1]+(k,)
        vals, ids = self.tensor(shape, _F if dtype is None else dtype), self.tensor(shape, _I)
        self.node(CoreOp.TopK, (x,), (vals, ids), meta=meta, k=k, **params)
        return vals, ids

    def ragged(self, base, index, axis=0, updates=None, mask=None):
        extra = () if mask is None else (mask,)
        args = (index.id, base.id, axis)+tuple(x.id for x in extra)
        self.guards.append(Guard("INDEX_BOUNDS", args, len(self.nodes)))
        if updates is not None:
            self.guards.append(Guard("SCATTER_INJECTIVE", args, len(self.nodes),
                                     trap_code=TrapCode.SCATTER_INJECTIVE))
            return self.emit(CoreOp.RaggedScatter, (base, index, updates, *extra), base.shape, axis=axis)
        shape = base.shape[:axis]+index.shape+base.shape[axis+1:]
        return self.emit(CoreOp.RaggedGather, (base, index), shape, base.dtype, axis=axis)

    def begin(self, name, shape, ring=None):
        ordinal = 3*len(self.slots)
        life = "episode" if self.cap else "round_temp"
        self.slots.append(StateSlotDesc(name, shape, _F, lifetime=life, ring_cap=ring))
        self.entry.append(EffectToken(ordinal, name, 0, slot=name, lifetime=life))
        self.exit.append(EffectToken(ordinal+2, name, 1, slot=name, lifetime=life))
        if self.cap:
            eff = Effect(name, 0, token_in=ordinal, token_out=ordinal+1)
            return self.emit(CoreOp.StateRead, (), shape, effects=(eff,))
        return None

    def write(self, name, x):
        if not self.state:
            return
        for tok in reversed(self.exit):
            if tok.slot == name:
                eff = Effect(name, 1, token_in=tok.id-(1 if self.cap else 2),
                             token_out=tok.id, lifetime=tok.lifetime)
                self.node(CoreOp.StateWrite, (x,), (), effects=(eff,))
                return
        raise ValueError(name)

    def initial(self, name, shape):
        initial = self.begin(name, shape) if self.state else None
        return initial if initial is not None else self.const(0., shape)

    def norm(self, x, label, *, offset=None):
        w = self.weight(label+".weight")
        if offset is None:
            offset = self.family.startswith("gemma") or self.family in ("qwen3_next", _Q4)
        if self.family == "cohere":
            x = self.map("sub", x, self.reduce("mean", x, keep=True))
        if self.family in ("llama", "gemma2") and len(x.shape) == 3:
            mean = self.reduce("sum_sq", x)
            inv = self.map("rsqrt", self.affine(mean, 1/x.shape[-1], self.params["rms_norm_eps"]))
            if offset:
                w = self.affine(w, bias=1.)
            return self.dot("bti,bt,i->bti", x, inv, w)
        if offset:
            w = self.affine(w, bias=1.)
        if len(w.shape) == 1 and w.shape[0] != x.shape[-1]:
            w = self.view(w, w.shape[0]//x.shape[-1], x.shape[-1])
        mean = self.reduce("sum_sq", x, keep=True)
        inv = self.map("rsqrt", self.affine(mean, 1/x.shape[-1], self.params["rms_norm_eps"]))
        return self.map("mul", self.map("mul", x, inv), w)


def _gelu(g, x):
    scale = math.sqrt(2/math.pi)
    factor = g.affine(g.map("square", x), .044715*scale, scale)
    inner = g.map("mul", x, factor)
    return g.map("mul", x, g.affine(g.map("tanh", inner), .5, .5))


def _gated(g, gate, up):
    p, m = g.params, g.map
    if g.family == "gpt_oss":
        limit = p["swiglu_limit"]
        gate = m("clamp", gate, max=limit)
        up = m("clamp", up, min=-limit, max=limit)
        return m("mul", m("mul", gate, m("sigmoid", g.affine(gate, p["swiglu_alpha"]))),
                 g.affine(up, bias=1.))
    if g.family == _INK:
        up = m("softcap", up, cap=p["up_cap"])
        capped = m("softcap", gate, cap=p["gate_cap"])
        if p.get("hidden_act") == "geglu":
            return m("mul", _gelu(g, capped), up)
        return m("mul", m("mul", capped, m("sigmoid", gate)), up)
    act = p.get("hidden_activation", p.get("hidden_act"))
    if act == "gelu_pytorch_tanh":
        return m("mul", _gelu(g, gate), up)
    return m("geglu" if act in ("gelu", "geglu") else "swiglu", gate, up)


def _selected(g, ids, n):
    return g.map("eq", g.view(ids, *ids.shape, 1), g.iota(n))


def _ff(g, x, experts):
    p, m = g.params, g.map

    def dense(base):
        activation = _gated(g, g.linear(x, base+"gate_proj"), g.linear(x, base+"up_proj"))
        return g.linear(activation, base+"down_proj")

    if not experts:
        return dense("mlp.")
    k = p["num_experts_per_tok"]
    ds = g.family == "deepseek_v3"
    ink = g.family == _INK
    rdt = g.router_dtype
    exec_f32 = rdt in ("f32", "fp32", "float32")
    r_dot_p = dict(accum_dtype="f32", out_dtype="f32") if exec_f32 else {}
    r_op_p = dict(out_dtype="f32") if exec_f32 else {}
    router_meta = CoreMeta(
        source_op_kind="moe_router",
        attrs=(
            ("accum_dtype", rdt),
            ("compute_dtype", rdt),
            ("logits_dtype", rdt),
            ("role", "moe_router"),
            ("score_dtype", rdt),
            ("topk_dtype", rdt),
        ),
    )
    corr_meta = CoreMeta(
        source_op_kind="moe_router",
        attrs=(
            ("accum_dtype", rdt),
            ("compute_dtype", rdt),
            ("logits_dtype", rdt),
            ("role", "moe_router_correction" if ds else "moe_router_bias"),
            ("score_dtype", rdt),
            ("topk_dtype", rdt),
        ),
    )
    logits = (g.linear(x, "mlp.gate", dtype=rdt, weight_dtype=rdt, meta=router_meta, **r_dot_p)
              if not ink else g.dot("bti,ei->bte", x, g.weight("mlp.gate.weight", dtype=rdt),
                                    dtype=rdt, meta=router_meta, **r_dot_p))
    if ds or ink:
        method = p.get("topk_method") if ds else None
        if ds and p["scoring_func"] == "softmax":
            prob = g.reduce("softmax", logits, dtype=rdt, meta=router_meta, **r_op_p)
        else:
            prob = m("sigmoid", logits, dtype=rdt, meta=router_meta, **r_op_p)
        scores = prob
        if ink or method == "noaux_tc":
            bias = "mlp.gate.e_score_correction_bias" if ds else "mlp.gate.bias"
            scores = m("add", prob, g.weight(bias, dtype=rdt), dtype=rdt, meta=corr_meta, **r_op_p)
        if ds and method != "greedy":
            groups, take = p["n_group"], p["topk_group"]
            grouped = g.view(scores, *x.shape[:2], groups, experts//groups)
            if method == "noaux_tc":
                best = g.reduce("sum", g.top(grouped, 2, dtype=rdt, meta=router_meta, **r_op_p)[0],
                                dtype=rdt, meta=router_meta, **r_op_p)
            else:
                best = g.reduce("max", grouped, dtype=rdt, meta=router_meta, **r_op_p)
            chosen = _selected(g, g.top(best, take, dtype=rdt, meta=router_meta, **r_op_p)[1], groups)
            active = m("gt", g.reduce("sum", chosen, -2), 0.)
            masked = m("where", g.view(active, *active.shape, 1), grouped,
                       -3.4028234663852886e38 if exec_f32 else _NEG,
                       dtype=rdt, meta=router_meta, **r_op_p)
            scores = g.view(masked, *scores.shape)
        ids = g.top(scores, k, dtype=rdt, meta=router_meta, **r_op_p)[1]
        coef = g.dot("btke,bte->btk", _selected(g, ids, experts), prob,
                     dtype=rdt, meta=router_meta, **r_dot_p)
        v2 = ds and p["scoring_func"] == "softmax"
        normalize = (k > 1 and p.get("norm_topk_prob", False)) if v2 else p.get("norm_topk_prob", True)
        if normalize:
            coef = m("div", coef,
                     g.affine(g.reduce("sum", coef, keep=True, dtype=rdt, meta=router_meta, **r_op_p),
                              bias=1e-20, dtype=rdt, meta=router_meta, **r_op_p),
                     dtype=rdt, meta=router_meta, **r_op_p)
        if not (v2 and normalize):
            coef = g.affine(coef, p["routed_scaling_factor"], dtype=rdt, meta=router_meta, **r_op_p)
    else:
        vals, ids = g.top(logits, k, dtype=rdt, meta=router_meta, **r_op_p)
        if p.get("norm_topk_prob", True):
            coef = g.reduce("softmax", vals, dtype=rdt, meta=router_meta, **r_op_p)
        else:
            coef = g.dot("btke,bte->btk", _selected(g, ids, experts),
                         g.reduce("softmax", logits, dtype=rdt, meta=router_meta, **r_op_p),
                         dtype=rdt, meta=router_meta, **r_dot_p)

    def project(label, arg, eq):
        key = "mlp.experts."+label+"_proj."
        out = g.dot(eq, arg, g.ragged(g.weight(key+"weight", projection=True), ids))
        if key+"bias" in g.shapes:
            out = m("add", out, g.ragged(g.weight(key+"bias"), ids))
        return out

    y = _gated(g, *(project(key, x, "bti,btkoi->btko") for key in ("gate", "up")))
    y = g.dot("btko,btk->bto", project("down", y, "btki,btkoi->btko"), coef)
    if ds and p["n_shared_experts"]:
        y = m("add", y, dense("mlp.shared_experts."))
    if g.family in ("qwen3_next", _Q4) and p.get("shared_expert_intermediate_size"):
        shared_meta = CoreMeta(attrs=(("role", "shared_expert_gate"),))
        gate = m("sigmoid", g.linear(x, "mlp.shared_expert_gate", meta=shared_meta), meta=shared_meta)
        y = m("add", y, m("mul", gate, dense("mlp.shared_expert.")))
    return y


def _positions(g, t):
    pos = g.iota(t)
    if g.cap:
        pos = g.map("add", pos, g.arg("logical_pos", (), _I))
    return pos


def _frequencies(p, d, local=False, long=False):
    r = {} if local else p.get("rope_scaling") or {}
    kind = r.get("rope_type", r.get("type"))
    base = p["rope_local_base_freq"] if local else p["rope_theta"]
    factor, amp = r.get("factor", 1.), 1.
    orig = r.get("original_max_position_embeddings")
    inv = [float(base**(-2*i/d)) for i in range(d//2)]
    if kind == "linear":
        inv = [v/factor for v in inv]
    if kind == "llama3":
        lo, hi = r["low_freq_factor"], r["high_freq_factor"]
        for i, v in enumerate(inv):
            a = min(1., max(0., (orig*v/(2*math.pi)-lo)/(hi-lo)))
            inv[i] = (1-a)*v/factor+a*v
    if kind == "yarn":
        def edge(beta):
            return d*math.log(orig/(2*math.pi*beta))/(2*math.log(base))
        start, stop = edge(r.get("beta_fast", 32)), edge(r.get("beta_slow", 1))
        if r.get("truncate", True):
            start, stop = math.floor(start), math.ceil(stop)
        start, stop = (min(d-1, max(0, a)) for a in (start, stop))
        for i, v in enumerate(inv):
            a = min(1., max(0., (i-start)/(stop-start or .001)))
            inv[i] = v*(1-a)+v/factor*a
        scale = .1*math.log(factor)
        amp = (1+scale*r.get("mscale", 1.))/(1+scale*r.get("mscale_all_dim", 0.))
    if kind in ("longrope", "su"):
        factors = r["long_factor" if long else "short_factor"]
        inv = [v/a for v, a in zip(inv, factors)]
        amp = math.sqrt(math.log(p["max_position_embeddings"])/math.log(orig))
    return tuple(inv), r.get("attention_factor", amp)


def _rotate(g, x, pos, d, *, local=False, paired=False, interleaved=False):
    p, m = g.params, g.map
    n, width = d//2, x.shape[-1]
    r = p.get("rope_scaling") or {}
    # A serving episode has one frequency basis, including its cached keys.
    long = (r.get("rope_type", r.get("type")) in ("longrope", "su")
            and (g.cap or pos.shape[0]) > r["original_max_position_embeddings"])
    inv, amp = _frequencies(p, d, local, long)
    freq = g.const(inv, (n,))
    angle = m("mul", g.view(pos, pos.shape[0], 1, 1), freq)
    cos, sin = m("cos", angle), m("sin", angle)
    if amp != 1.:
        cos, sin = g.affine(cos, amp), g.affine(sin, amp)
    prefix, tail = g.split(x, d, width-d) if width > d else (x, None)
    if paired or interleaved:
        prefix = g.view(prefix, *x.shape[:-1], n, 2)
        prefix = g.view(g.perm(prefix, 0, 1, 2, 4, 3), *x.shape[:-1], d)
    a, b = g.split(prefix, n, n)
    y = g.cat(m("sub", m("mul", a, cos), m("mul", b, sin)),
              m("add", m("mul", a, sin), m("mul", b, cos)))
    if interleaved:
        pairs = g.view(y, *x.shape[:-1], 2, n)
        y = g.view(g.perm(pairs, 0, 1, 2, 4, 3), *x.shape[:-1], d)
    return y if tail is None else g.cat(y, tail)


def _cache(g, name, x, pos):
    """Snapshot the old ring before publishing this chunk, even across a wrap."""
    if not g.state:
        return x
    if not g.cap:
        # Prefill owns fresh storage and writes the entire tensor once.
        if g.family in ("llama", "gemma2"):
            # Fresh dense KV slots store contiguous [B,T,KV,2,D] data.
            x = g.view(x, math.prod(x.shape))
        g.begin(name, x.shape)
        g.write(name, x)
        return x
    cap, m = g.cap, g.map
    data = g.perm(x, 1, 0, *range(2, len(x.shape)))
    old = g.begin(name, (cap, *data.shape[1:]), cap)

    def modulo(z):
        return g.cast(m("sub", z, g.affine(g.cast(m("div", z, cap)), cap)))
    start = g.arg("logical_pos", (), _I)
    order = modulo(m("add", g.iota(cap), start))
    past = g.ragged(old, order)
    updated = g.ragged(old, modulo(pos), updates=data)
    g.write(name, updated)
    return g.cat(g.perm(past, 1, 0, *range(2, len(x.shape))), x, axis=1)


def _index_keys(g, raw, pos, keys, rope_dim):
    """Pool only at block ends, using the unfinished prefix from the last call.

    A completed key outlives its first raw row in the KV ring. Snapshot the
    block ring for this call before publishing any newly completed blocks.
    """
    b, t, d = raw.shape
    m = g.map
    tail = g.initial("index_raw_tail", (b, 3, d))
    rows = g.cat(tail, raw, axis=1)
    offsets = m("add", g.view(g.iota(t), t, 1), g.iota(4))
    pooled = g.reduce("mean", g.ragged(rows, g.cast(offsets), 1), 2)
    norm = g.norm(pooled, "self_attn.index_k_norm")
    start = g.affine(pos, bias=-3)
    current = _rotate(g, g.view(norm, b, t, 1, d), start, rope_dim)
    current = g.view(current, b, t, d)
    if not g.state:
        return current

    # Keep the unfinished block right-aligned in the three-row history.
    _, last = g.split(rows, t, 3, axis=1)
    end = g.affine(g.reduce("max", pos), bias=1.)
    remainder = m("sub", end, g.affine(g.cast(g.affine(end, .25)), 4.))
    live = m("ge", remainder, g.const((3, 2, 1), (3,), _I))
    g.write("index_raw_tail", m("mul", last, g.view(live, 3, 1)))

    capacity = ((g.cap or t)+3)//4
    old = g.begin("index_blocks", (capacity, b, d), capacity if g.cap else None)
    if old is None:
        old = g.const(0., (capacity, b, d))

    def block_position(time):
        block = g.cast(g.affine(m("relu", time), .25))
        wraps = g.cast(m("div", block, capacity))
        return g.cast(m("sub", block, g.affine(wraps, capacity)))

    if g.cap:
        past, _ = g.split(keys, g.cap, t, axis=0)
        prior = g.perm(g.ragged(old, block_position(past)), 1, 0, 2)
    ids = block_position(pos)
    complete = m("eq", start, g.affine(g.cast(g.affine(pos, .25)), 4.))
    updated = g.ragged(old, ids, updates=g.perm(current, 1, 0, 2), mask=complete)
    g.write("index_blocks", updated)
    return g.cat(prior, current, axis=1) if g.cap else current


def _sparse(g, x, pos, keys, visible):
    """Select complete four-token blocks, always retaining the partial tail."""
    p, m = g.params, g.map
    b, t, _ = x.shape
    n, d, r = p["index_heads"], p["index_dim"], p["rope_dim"]
    q, raw = g.split(g.linear(x, "self_attn.index_qk"), n*d, d)
    q = _rotate(g, g.norm(g.view(q, b, t, n, d), "self_attn.index_q_norm"), pos, r)
    projected = _index_keys(g, raw, pos, keys, r)
    s = keys.shape[0]
    block = g.cast(g.affine(m("relu", keys), .25))
    ends = g.affine(block, 4., 3.)
    same = m("eq", g.view(block, s, 1), block)
    dot = g.dot("btnd,bsd->btns", q, projected)
    score = g.affine(g.reduce("sum", m("relu", dot), -2), d**-.5)
    valid = m("and", visible, m("eq", ends, keys))
    score = m("where", valid, score, _NEG)
    k = p["budget"]//4
    if isinstance(s, int):
        k = min(s, k)
    elif sym_bounds(s)[0] < k:
        score = g.cat(score, g.const(_NEG, (b, t, k)))
    ids = g.top(score, k)[1]
    chosen = m("eq", g.view(ids, b, t, k, 1), g.iota(s))
    chosen = m("and", m("gt", g.reduce("sum", chosen, -2), 0.), valid)
    selected = m("gt", g.dot("bti,ij->btj", chosen, same), 0.)
    return m("and", visible, m("or", selected, m("gt", ends, g.view(pos, t, 1))))


def _attention(g, x, window):
    p, f, m = g.params, g.family, g.map
    b, t, _ = x.shape
    h, kv, d = p["num_attention_heads"], p["num_key_value_heads"], p["head_dim"]
    a = "self_attn."
    gate = sink = rel = None
    absorbed = f == "deepseek_v3" and g.mla_absorb
    pos = _positions(g, t)
    scale = p.get("attention_multiplier", p.get("query_pre_attn_scalar", d)**-.5)
    if f == "deepseek_v3":
        nr, ro, dv, rank = (p[k] for k in ("qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "kv_lora_rank"))
        kv, d = h, nr+ro
        if p["q_lora_rank"] is None:
            query = g.linear(x, a+"q_proj")
        else:
            qa = g.norm(g.linear(x, a+"q_a_proj"), a+"q_a_layernorm")
            query = g.linear(qa, a+"q_b_proj")
        qn, qr = g.split(g.view(query, b, t, h, d), nr, ro)
        low, kr = g.split(g.linear(x, a+"kv_a_proj_with_mqa"), rank, ro)
        latent = g.norm(low, a+"kv_a_layernorm")
        qr = _rotate(g, qr, pos, ro, paired=True)
        kr = _rotate(g, g.view(kr, b, t, 1, ro), pos, ro, paired=True)
        if absorbed:
            # Move both expansions out of the sequence axis. The rotated key is shared by all heads.
            k = _cache(g, "kv", g.cat(latent, g.view(kr, b, t, ro)), pos)
            expansion = g.weight(a+"kv_b_proj.weight", projection=True)
            uk, uv = g.split(g.view(expansion, h, nr+dv, rank), nr, dv, axis=1)
            q = g.cat(g.dot("bthn,hnr->bthr", qn, uk), qr)
        else:
            high = g.linear(latent, a+"kv_b_proj")
            kn, v = g.split(g.view(high, b, t, h, nr+dv), nr, dv)
            q, k = g.cat(qn, qr), g.cat(kn, g.broadcast(kr, b, t, h, ro))
        r = p.get("rope_scaling") or {}
        scale = (1+.1*r.get("mscale_all_dim", 0.)*math.log(r.get("factor", 1.)))**2 / math.sqrt(d)
    elif f == _INK:
        q, k, v, rel, sink, gate = g.split(g.linear(x, a+"qkv_split_ogate"),
                                           h*d, kv*d, kv*d, h*16, h, h*d)
        taps = (None, None) if window else g.split(g.linear(x, a+"kv_taps"), kv*4, kv*4)
        k, v = (_conv(g, y, label+"_conv", tap) for label, y, tap in zip(("key", "value"), (k, v), taps))
        q, k, v = (g.view(y, b, t, count, d) for y, count in ((q, h), (k, kv), (v, kv)))
        rel = g.linear(g.view(rel, b, t, h, 16), a+"relative")
    else:
        q = g.linear(x, a+("q_gate_proj" if f == _Q4 else "q_proj"))
        k, v = g.linear(x, a+"k_proj"), g.view(g.linear(x, a+"v_proj"), b, t, kv, d)
        if f in ("qwen3_next", _Q4):
            q, gate = g.split(g.view(q, b, t, h, 2*d), d, d)
        local = bool(window and f == "gemma3_text")
        width = p.get("rope_dim", int(d*p.get("partial_rotary_factor", 1.)))

        def prepare(y, name, count):
            norm = a+name+"_norm"
            if f == "olmo2":
                y = g.norm(y, norm)
            y = g.view(y, b, t, count, d)
            if f != "olmo2" and norm+".weight" in g.shapes:
                y = g.norm(y, norm)
            return _rotate(g, y, pos, width, local=local, interleaved=f == "cohere")

        q, k = prepare(q, "q", h), prepare(k, "k", kv)
        if f == "gpt_oss":
            sink = g.weight(a+"sinks")
    if not absorbed:
        dv = v.shape[-1]
        if g.state:
            data = _cache(g, "kv", g.cat(k, v), pos)
            if g.cap:
                k, v = g.split(data, d, dv)
    s = k.shape[1]
    keys = pos if not g.cap else m("add", g.iota(s, -g.cap), g.arg("logical_pos", (), _I))
    age = m("sub", g.view(pos, t, 1), keys)
    visible = m("ge", age, 0.)
    if g.cap:
        visible = m("and", visible, m("ge", keys, 0.))
    if window or g.cap:
        visible = m("and", visible, m("lt", age, min(window or g.cap, g.cap or window)))
    if f == _Q4:
        visible = _sparse(g, x, pos, keys, visible)
    if absorbed:
        scores = g.affine(g.dot("bthd,bsd->bths", q, k), scale)
    else:
        q = g.view(q, b, t, kv, h//kv, d)
        scores = g.dot("btknd,bskd->btkns", q, k)
        scores = g.affine(g.view(scores, b, t, h, s), scale)
    if rel is not None:
        ages = m("eq", g.view(age, t, s, 1), g.iota(rel.shape[-1]))
        scores = m("add", scores, g.dot("bthw,tsw->bths", rel, ages))
    if p.get("attn_logit_softcapping"):
        scores = m("softcap", scores, cap=p["attn_logit_softcapping"])
    scores = m("where", g.view(visible, *visible.shape[:-1], 1, s), scores, _NEG)
    if sink is not None:
        sink = g.broadcast(sink, b, t, h)
        scores = g.cat(scores, g.view(sink, b, t, h, 1))
    prob = g.reduce("softmax", scores)
    if absorbed:
        context = g.dot("bths,bsr->bthr", prob, g.split(k, rank, ro)[0])
        # Expand only the attended activations, never a hidden_size x heads x rank weight.
        values = g.dot("bthr,hvr->bthv", context, uv)
        return g.linear(g.view(values, b, t, h*dv), a+"o_proj")
    if sink is not None:
        prob, _ = g.split(prob, s, 1)
    y = g.dot("btkns,bskv->btknv", g.view(prob, b, t, kv, h//kv, s), v)
    y = g.view(y, b, t, h*dv)
    if gate is not None:
        y = m("mul", y, m("sigmoid", g.view(gate, b, t, h*dv)))
    y = g.linear(y, a+"o_proj")
    return _conv(g, y, "output_conv") if f == _INK else y


def _conv(g, x, name, dynamic=None):
    """Depthwise correlation over committed history and the entire pending chunk."""
    b, t, channels = x.shape
    m = g.map
    ink = g.family == _INK
    w = g.weight(name+".weight")
    if not ink:
        w = g.perm(g.view(w, channels, w.shape[-1]), 1, 0)
    taps = w.shape[0]
    slot = name if ink else "conv"
    hist = g.initial(slot, (b, taps-1, channels))
    buf = g.cat(hist, x, axis=1)
    offsets = g.iota(taps)
    if ink:
        offsets = g.affine(offsets, -1, taps-1)
    ids = g.cast(m("add", g.view(g.iota(t), t, 1), offsets))
    rows = g.ragged(buf, ids, 1)
    if g.state:
        _, tail = g.split(buf, t, taps-1, axis=1)
        g.write(slot, tail)
    if dynamic is not None:
        heads = channels//g.params["head_dim"]
        dyn = g.perm(g.view(dynamic, b, t, heads, taps, 1), 0, 1, 3, 2, 4)
        dyn = g.broadcast(dyn, b, t, taps, heads, channels//heads)
        w = m("add", w, g.view(dyn, b, t, taps, channels))
    y = g.reduce("sum", m("mul", rows, w), -2)
    if name+".bias" in g.shapes:
        y = m("add", y, g.weight(name+".bias"))
    if ink:
        return g.affine(m("add", y, x), (taps*(2 if dynamic is not None else 1)+1)**-.5)
    return m("silu", y)


def _repeat(g, x, h, d):
    b, t, width = x.shape
    n = width//d
    y = g.broadcast(g.view(x, b, t, n, 1, d), b, t, n, h//n, d)
    return g.view(y, b, t, h, d)


def _decay(g, a, base):
    m = g.map
    a = m("add", a, g.weight(base+"dt_bias"))
    # logaddexp(0,a) via stable log-sum-exp.
    a = g.view(a, *a.shape, 1)
    dt = g.reduce("lse", g.cat(g.const(0., a.shape), a))
    if g.family == "mamba2":
        lo, hi = map(float, g.params["time_step_limit"])
        if lo or math.isfinite(hi):
            dt = m("clamp", dt, min=lo, max=hi if math.isfinite(hi) else None)
    rate = m("neg", m("exp", g.weight(base+"A_log")))
    return dt, m("exp", m("mul", rate, dt))


def _delta_loop(g, q, k, v, beta, gamma, state):
    """Carry [B,H,V,K] and project the decayed state before its rank-one update."""
    b, t, h, dv = v.shape
    # An iota endpoint supplies T even for symbolic dimensions.
    stop = g.reduce("max", g.iota(t, 1))
    carry = (g.const(0, dtype=_I), state, g.const(0., v.shape), stop, q, k, v, beta, gamma)
    test, body = _Builder(), _Builder()

    def args(region):
        return tuple(region.arg(str(i), x.shape, x.dtype) for i, x in enumerate(carry))

    check = args(test)
    cond = test.finish(test.map("lt", check[0], check[3]))
    i, prev, out, *fixed = args(body)
    qt, kt, vt, bt, gt = (body.ragged(x, i, 1) for x in fixed[1:])
    m = body.map
    prior = m("mul", prev, body.view(gt, b, h, 1, 1))
    diff = m("sub", vt, body.dot("bhvk,bhk->bhv", prior, kt))
    update = m("mul", body.view(bt, b, h, 1), diff)
    new = m("add", prior, body.dot("bhv,bhk->bhvk", update, kt))
    y = body.dot("bhvk,bhk->bhv", new, qt)
    written = body.ragged(out, i, 1, y)
    step = body.finish(body.cast(body.affine(i, bias=1)), new, written, *fixed)
    result = tuple(g.tensor(x.shape, x.dtype) for x in carry)
    g.node(CoreOp.StructuredWhile, carry, result, regions=(cond, step))
    return result[2], result[1]


def _delta(g, x):
    p, m, base = g.params, g.map, "linear_attn."
    b, t, _ = x.shape
    h, n = p["linear_num_value_heads"], p["linear_num_key_heads"]
    d, v = p["linear_key_head_dim"], p["linear_value_head_dim"]
    if g.family == _Q4:
        raw, z, a, beta = (g.linear(x, base+k) for k in ("qkv", "z", "a", "b"))
    else:
        size = h*v//n
        qkvz = g.view(g.linear(x, base+"in_proj_qkvz"), b, t, n, 2*(d+size))
        q, k, val, z = g.split(qkvz, d, d, size, size)
        raw = g.cat(g.view(q, b, t, n*d), g.view(k, b, t, n*d), g.view(val, b, t, h*v))
        ba = g.view(g.linear(x, base+"in_proj_ba"), b, t, n, 2*h//n)
        beta, a = (g.view(u, b, t, h) for u in g.split(ba, h//n, h//n))
    q, k, val = g.split(_conv(g, raw, base+"conv1d"), n*d, n*d, h*v)

    def unit(y):
        y = _repeat(g, y, h, d)
        norm = g.affine(g.reduce("sum_sq", y, keep=True), bias=p["rms_norm_eps"])
        return m("div", y, m("sqrt", norm))

    _, gamma = _decay(g, a, base)
    initial = g.initial("delta", (b, h, v, d))
    y, state = _delta_loop(g, g.affine(unit(q), d**-.5), unit(k), g.view(val, b, t, h, v),
                           m("sigmoid", beta), gamma, initial)
    g.write("delta", state)
    gate = m("sigmoid" if g.family == _Q4 else "silu", g.view(z, b, t, h, v))
    y = m("mul", g.norm(y, base+"norm", offset=False), gate)
    return g.linear(g.view(y, b, t, h*v), base+"out_proj")


def _ssd(g, x):
    p, m, base = g.params, g.map, "mixer."
    b, t, _ = x.shape
    h, d, n = p["num_heads"], p["head_dim"], p["state_size"]
    size = p["n_groups"]*n
    z, raw, a = g.split(g.linear(x, base+"in_proj"), h*d, h*d+2*size, h)
    y, u, r = g.split(_conv(g, raw, base+"conv1d"), h*d, size, size)
    y = g.view(y, b, t, h, d)
    u, r = _repeat(g, u, h, n), _repeat(g, r, h, n)
    dt, gamma = _decay(g, a, base)
    add = g.dot("bth,bthd,bthn->bthdn", dt, y, u)
    decay = g.view(gamma, b, t, h, 1, 1)
    state = g.initial("ssd", (b, h, d, n))
    # Chunk only the time axis. Pass the exact final lane as the next initial state.
    width = p["chunk_size"]
    sizes = ((width,)*(t//width) + ((t%width,) if t%width else ())) if type(t) is int else (t,)
    chunks = []
    for scale, term in zip(g.split(decay, *sizes, axis=1), g.split(add, *sizes, axis=1)):
        states = g.emit(CoreOp.AssociativeScan, (scale, term, state), term.shape, op="affine", axis=1)
        chunks.append(states)
        last = g.cast(g.reduce("max", g.iota(term.shape[1])))
        state = g.ragged(states, last, 1)
    g.write("ssd", state)
    skip = g.dot("bthd,h->bthd", y, g.weight(base+"D"))
    out = m("add", skip, g.dot("bthdn,bthn->bthd", g.cat(*chunks, axis=1), r))
    groups = p["n_groups"]
    out = g.view(out, b, t, groups, h*d//groups)
    gate = g.view(m("silu", z), *out.shape)
    if not p["norm_before_gate"]:
        out = m("mul", out, gate)
    out = g.norm(out, base+"norm")
    if p["norm_before_gate"]:
        out = m("mul", out, gate)
    return g.linear(g.view(out, b, t, h*d), base+"out_proj")


def _hc(g, hidden, label):
    b, t, s, h = hidden.shape
    m = g.map
    norm = g.view(g.norm(hidden, label+".hc_norm"), b, t, s*h)
    low = g.affine(g.linear(norm, label+".down", ""), 1/s)
    gate = m("sigmoid", g.linear(m("silu", low), label+".up", ""))
    x = g.reduce("mean", g.view(m("mul", norm, gate), b, t, s, h), -2)
    if label == "mixer":
        return x, None
    alpha = g.affine(g.linear(norm, label+".block_inject", ""), 1/s)
    return x, g.affine(m("sigmoid", alpha), 2.)


def _prefill_tables(g, t):
    """Build one RoPE rotation matrix per pair and one mask per policy."""
    p = g.params
    n = p["head_dim"]//2
    amp = 1.
    time = g.emit(CoreOp.Iota, (), (t, 1, 1), _F)
    if not p.get("rope_scaling"):
        lanes = g.emit(CoreOp.Iota, (), (n,), _F)
        frequencies = g.map("exp", g.affine(lanes, -math.log(p["rope_theta"])/n))
    else:
        freq, amp = _frequencies(p, 2*n)
        frequencies = g.const(freq, (n,))
    angle = g.map("mul", time, frequencies)
    cos, sin = g.map("cos", angle), g.map("sin", angle)
    if amp != 1.:
        cos, sin = g.affine(cos, amp), g.affine(sin, amp)
    matrix = g.cat(cos, sin, g.map("neg", sin), cos, axis=1)
    rotation = g.view(matrix, t, 2, 2, n)
    query = g.view(time, t, 1, 1, 1)
    key = g.iota(t)
    causal = g.map("ge", query, key)
    window = p.get("sliding_window")
    sliding = causal
    if window and window < t:
        sliding = g.map("and", causal, g.map("lt", g.affine(query, bias=-window), key))
    return rotation, causal, sliding


def _dense_attention(g, x):
    """Full-width RoPE GQA with a mask selected by the visit."""
    p = g.params
    b, t, _ = x.shape
    n, h, d = p["num_key_value_heads"], p["num_attention_heads"], p["head_dim"]
    q = g.linear(x, "self_attn.q_proj")
    k = g.linear(x, "self_attn.k_proj")
    v = g.view(g.linear(x, "self_attn.v_proj"), b, t, n, 2, d//2)
    q = g.view(q, b, t, n, h//n, 2, d//2)
    k = g.view(k, b, t, n, 2, d//2)
    if t > 1:
        rot = g.arg("rotation", (t, 2, 2, d//2))
        q = g.dot("bthgip,tijp->bthgjp", q, rot)
        k = g.dot("bthip,tijp->bthjp", k, rot)
    if g.state:
        _cache(g, "kv", g.cat(k, v, axis=3), None)
    scores = g.dot("btknjp,bskjp->btkns", q, k)
    scores = g.affine(scores, p.get("attention_multiplier", p.get("query_pre_attn_scalar", d)**-.5))
    if p.get("attn_logit_softcapping"):
        scores = g.map("softcap", scores, cap=p["attn_logit_softcapping"])
    if t > 1:
        mask = g.arg("mask", (t, 1, 1, t), "bool")
        scores = g.map("where", mask, scores, _NEG)
    prob = g.reduce("softmax", scores)
    y = g.dot("btkns,bskjp->btknjp", prob, v)
    return g.linear(g.view(y, b, t, h*d), "self_attn.o_proj")


def _block(g, b, t, kind, window, experts, sources, repeated, shared):
    p, f, m = g.params, g.family, g.map
    h = p["hidden_size"]
    shape = (b, t, p["streams"], h) if f == _Q4 else (b, t, h)
    x = g.arg("hidden", shape)
    if f == "mamba2":
        return m("add", x, _ssd(g, g.norm(x, "norm")))
    if f == _Q4:
        for label in ("attn_hc", "mlp_hc"):
            u, alpha = _hc(g, x, label)
            if label == "mlp_hc":
                y = _ff(g, u, experts)
            else:
                y = _delta(g, u) if kind == "linear_attention" else _attention(g, u, window)
            x = m("add", x, g.dot("bts,btd->btsd", alpha, y))
        return x
    if f == _INK:
        history = [g.arg(f"history.{i}", shape) for i in range(sources-1, 0, -1)]+[x]
        rows = g.cat(*(g.view(u, b, t, 1, h) for u in history), axis=2)
        scores = g.dot("btsd,d->bts", rows, g.arg("query", (h,)))
        u = g.dot("btsd,bts->btd", rows, g.reduce("softmax", scores))
        if repeated:
            gate = m("tanh", g.linear(g.linear(u, "down_gate"), "up_gate"))
            u = m("add", u, m("mul", gate, m("sub", g.arg("previous", shape), u)))
        mid = m("add", x, _attention(g, g.norm(u, "attention_norm"), window))
        return m("add", mid, _conv(g, _ff(g, g.norm(mid, "mlp_norm"), experts), "mlp_conv"))

    post, gem = f == "olmo2", f.startswith("gemma")
    u = x if post else g.norm(x, "input_layernorm")
    if kind == "linear_attention":
        attn = _delta(g, u)
    elif shared:
        attn = _dense_attention(g, u)
    else:
        attn = _attention(g, u, window)

    def residual(x, y, norm):
        if gem or post:
            y = g.norm(y, norm)
        if "residual_multiplier" in p:
            y = g.affine(y, p["residual_multiplier"])
        return m("add", x, y)

    mid = residual(x, attn, "post_attention_layernorm")
    if f != "cohere":
        u = mid if post else g.norm(mid, "pre_feedforward_layernorm" if gem else "post_attention_layernorm")
    return residual(mid, _ff(g, u, experts), "post_feedforward_layernorm")


def _ends(c, shapes, b, t, cap, shared, nvfp4_weights=None):
    p, f = c.params, c.model_type
    g = _Builder(shapes, c, nvfp4_weights=nvfp4_weights)
    tokens = g.arg("tokens", (b, t), _I)
    if cap:
        start = g.arg("logical_pos", (), _I)
        # Reject invalid episode positions before any recurrent or KV mutation.
        tokens = g.cast(g.map("where", g.map("ge", start, 0.), tokens, -1.))
        g.guards.append(Guard("CAPACITY_CEILING", (t, cap), 0, trap_code=TrapCode.CAPACITY_CEILING))
        for dim in (b, t):
            if sym_bounds(dim)[0] == 0:
                g.guards.append(Guard("CAPACITY_CEILING", (1, dim), 0, trap_code=TrapCode.CAPACITY_CEILING))
    active = p.get("unpadded_vocab_size") if f == _INK else None
    embedding = g.weight("embed_tokens.weight")
    if active and active < p["vocab_size"]:
        embedding, _ = g.split(embedding, active, p["vocab_size"]-active, axis=0)
    x = g.ragged(embedding, tokens)
    h = p["hidden_size"]
    if f in ("llama", "gemma2") and not cap and t == 1:
        # Position zero specializes to identity. Preserve its declared basis
        # and window in the expanded semantic fingerprint.
        attrs = (("rope_theta", p["rope_theta"]), ("sliding_window", p.get("sliding_window")),
                 ("rope_scaling", tuple(sorted((p.get("rope_scaling") or {}).items()))))
        g.nodes[-1] = replace(g.nodes[-1], meta=CoreMeta(attrs=attrs))
    if f == _Q4:
        x = g.broadcast(g.view(x, b, t, 1, h), b, t, p["streams"], h)
    if f.startswith("gemma") or f == "granite":
        x = g.affine(x, p.get("embedding_multiplier", math.sqrt(h)))
    tables = _prefill_tables(g, t) if shared else ()
    pre = g.finish(x, *tables)
    g = _Builder(shapes, c, nvfp4_weights=nvfp4_weights)
    x = g.arg("hidden", x.shape)
    x = _hc(g, x, "mixer")[0] if f == _Q4 else g.norm(x, "norm")
    logits = g.linear(x, "embed_tokens" if p["tie_word_embeddings"] else "lm_head")
    if active and active < p["vocab_size"]:
        logits, _ = g.split(logits, active, p["vocab_size"]-active)
    if p.get("final_logit_softcapping"):
        logits = g.map("softcap", logits, cap=p["final_logit_softcapping"])
    scale = p.get("logit_scale", 1.)/p.get("logits_scaling", 1.)
    if scale != 1.:
        logits = g.affine(logits, scale)
    return pre, g.finish(logits)


def _recipe(c, i):
    f, p = c.model_type, c.params
    if f == "mamba2":
        return "ssd", 0, "none"
    if p.get("layer_types"):
        kind = p["layer_types"][i]
        if kind == "linear_attention":
            return kind, 0, "none"
        sliding = kind == "sliding_attention"
    elif f == "gemma2":
        sliding = i % 2 == 0
    elif f in ("gemma3_text", _INK):
        sliding = (i+1) % p.get("sliding_window_pattern", 6) != 0
    elif "use_sliding_window" in p:
        sliding = p["use_sliding_window"] and i >= p.get("max_window_layers", 0)
    else:
        sliding = bool(p.get("sliding_window"))
    window = p.get("sliding_window_size" if f == _INK else "sliding_window") if sliding else 0
    r = p.get("rope_scaling") or {}
    rope = r.get("rope_type", r.get("type", "default"))
    if f == _INK:
        rope = "relative"
    if f == "gemma3_text" and window:
        rope = "local"
    return "sliding_attention" if window else "full_attention", window, rope


def _expand(stack, aliases):
    """Inline each body with fresh SSA and effect IDs. Loop regions own local SSA."""
    g = _Builder()
    history, previous, tables = [], {}, {}

    def inline(body, visit=None, ordinal=None):
        values = {}
        slots = {}
        tokens = {}
        if visit:
            for i, slot in enumerate(body.state_slots):
                actual = visit.visit_state_slots[i]
                slots[slot.name] = actual
                g.slots.append(replace(slot, name=actual))
                start = visit.token_in[i].id
                tokens.update((3*i+j, start+j) for j in range(3))
            g.entry.extend(visit.token_in)
            g.exit.extend(visit.token_out)
        for key in body.inputs:
            v = body.values[key]
            label = v.name
            if label == "mask":
                value = tables[visit.window_kind]
            elif label == "rotation":
                value = tables[label]
            elif label == "hidden":
                value = history[-1]
            elif label.startswith("history."):
                value = history[-1-int(label.split(".")[1])]
            elif label == "previous":
                value = previous[visit.pack_id]
            else:
                if visit and label != "logical_pos":
                    label = f"visits.{ordinal}.query" if label == "query" else f"layers.{visit.pack_id}.{label}"
                value = g.arg(aliases.get(label, label), v.shape, v.dtype)
            values[key] = value.id
        offset = len(g.nodes)
        for node in body.nodes:
            for key in node.outputs:
                v = body.values[key]
                values[key] = g.tensor(v.shape, v.dtype, v.name).id
            eff = tuple(replace(e, slot=slots[e.slot], token_in=tokens[e.token_in],
                                token_out=tokens[e.token_out]) for e in node.effects)
            g.nodes.append(CoreNode(node.op, tuple(values[i] for i in node.inputs),
                                    tuple(values[i] for i in node.outputs), node.params,
                                    node.regions, eff, node.meta))
        for guard in body.guards:
            args = guard.args
            if guard.kind != "CAPACITY_CEILING":
                args = (values[args[0]], values[args[1]], *args[2:3], *(values[i] for i in args[3:]))
            g.guards.append(replace(guard, args=args, before_node=offset+guard.before_node))
        if body is stack.pre:
            for name, key in zip(("rotation", "full_attention", "sliding_attention"), body.outputs[1:]):
                tables[name] = g.values[values[key]]
        result = g.values[values[body.outputs[0]]]
        history.append(result)
        if visit:
            previous[visit.pack_id] = result

    inline(stack.pre)
    for v, visit in enumerate(stack.visits):
        inline(stack.table[visit.tid], visit, v)
    inline(stack.post)
    return g.finish(history[-1])


@dataclass(frozen=True, slots=True, eq=False)
class _DirectBindings(Mapping):
    """Dense checkpoints need no materialized slice lists until a key is requested."""
    names: Mapping[str, tuple[int, ...]]

    def __getitem__(self, name):
        if name not in self.names:
            raise KeyError(name)
        return (WeightBinding(name if name == "lm_head.weight" else "model."+name,
                              source_shape=self.names[name]),)

    def __iter__(self):
        return iter(sorted(self.names))

    def __len__(self):
        return len(self.names)


def _dense_layout(c):
    p = c.params
    emb = (p["vocab_size"], p["hidden_size"])
    shapes = {"embed_tokens.weight": emb, "norm.weight": (p["hidden_size"],)}
    aliases = {}
    if p["tie_word_embeddings"]:
        aliases["lm_head.weight"] = "embed_tokens.weight"
    else:
        shapes["lm_head.weight"] = emb
    layer = _layer_shapes(c, 0)
    by_layer = dict.fromkeys(range(p["num_hidden_layers"]), layer)
    names = dict(shapes)
    for i in by_layer:
        names.update((f"layers.{i}."+key, shape) for key, shape in layer.items())
    return HFWeightMap(_DirectBindings(MappingProxyType(names)), MappingProxyType(aliases)), shapes, by_layer


def _mechanics(c):
    p, f = c.params, c.model_type
    result = {"LayerNorm" if f == "cohere" else "RMSNorm"}
    if p["tie_word_embeddings"]:
        result.add("tied embedding")
    if p["attention_bias"]:
        result.add("QKV bias")
    if f.startswith("gemma"):
        result.update(("1+w RMSNorm", "GeGLU", "sandwich norms", "scaled embedding"))
    if f in (_Q4, "qwen3_next"):
        result.update(("GatedDeltaNet", "causal depthwise convolution", "partial RoPE", "gated shared expert"))
    if f == _Q4:
        result.update(("HyperConnection", "SparseIndexerAttention"))
    elif f == _INK:
        result.update(("CrossBlockMix", "GatedLowRankMix", "dynamic taps", "attention sinks", "capped SwiGLU"))
    elif f == "gpt_oss":
        result.update(("attention sinks", "clamped SwiGLU"))
        if p["mxfp4"]:
            result.add("MXFP4")
    elif f == "deepseek_v3":
        grouped = "" if p["topk_method"] == "greedy" else "grouped "
        result.update(("MLA", grouped+p["scoring_func"]+" TopK"))
        if p["n_shared_experts"]:
            result.add("shared experts")
    elif f == "mamba2":
        result.update(("causal depthwise convolution", "SSD", "diagonal skip"))
    elif f == "olmo2":
        result.update(("full-width QK norm", "post-norm"))
    elif f == "cohere":
        result.add("parallel residual")
    elif f == "granite":
        result.add("embedding, attention, residual and logit scales")
    return result


@lru_cache(maxsize=8)
def _recipes(c, b, t, cap, state, router_dtype="f32", mla_absorb=False, nvfp4_weights=None):
    """Intern immutable layer recipes and their typed pack descriptors."""
    p, f = c.params, c.model_type
    simple = f in ("llama", "gemma2")
    if simple:
        weights, shapes, by_layer = _dense_layout(c)
    else:
        weights, shapes = _layout(c, expected_weight_shapes(c))
        by_layer = defaultdict(dict)
        for k, shape in shapes.items():
            if k.startswith("layers."):
                _, i, key = k.split(".", 2)
                by_layer[int(i)][key] = shape
    scaling = p.get("rope_scaling") or {}
    shared = (simple and not cap and p.get("partial_rotary_factor", 1.) == 1.
              and not p.get("rope_dim") and not p["attention_bias"]
              and _recipe(c, 0)[2] not in ("longrope", "su")
              and (t > 1 or scaling.get("attention_factor", 1.) == 1. and _recipe(c, 0)[2] != "yarn"))
    # Template bodies use local names. Equal architectures can have different
    # precision assignments in different layers of the same checkpoint.
    nv_by_layer = defaultdict(set)
    for name in nvfp4_weights or ():
        if name.startswith("layers."):
            _, index, local = name.split(".", 2)
            nv_by_layer[int(index)].add(local)
    pre, post = _ends(c, shapes, b, t, cap, shared and t > 1, nvfp4_weights)
    # The immutable stem is a separate producer. Verify it when compiling
    # the recipe, and expose its outputs as the compact stack's input ABI.
    # The table runs before the head, replacing the hidden input in place.
    verify_graph(pre, allow_boundary=False)
    extra = []
    for name, key in zip(("rotation", "full_attention", "sliding_attention"), pre.outputs[1:]):
        extra.append(replace(pre.values[key], id=len(post.values)+len(extra), name=name))
    if cap:
        extra.append(CoreTensor(len(post.values)+len(extra), "logical_pos", (), _I))
    outer = replace(post, values=post.values+tuple(extra), inputs=post.inputs+tuple(v.id for v in extra),
                    annotations=(("visit_after", 0),))
    templates, visits, actual, bindings = [], [], [], []
    interned, seen, features = {}, set(), _mechanics(c)
    if nvfp4_weights or (nvfp4_weights is None and p.get("nvfp4")):
        features.add("NVFP4")
    for v, i in enumerate(_order(p)):
        kind, window, rope = _recipe(c, i)
        e = expert_count(p, i)
        sources = min(v+1, 4) if f == _INK else 0
        local_nv = None if nvfp4_weights is None else frozenset(nv_by_layer[i])
        recipe = (kind, window, rope, e, sources, i in seen, local_nv)
        if recipe not in interned:
            tid = len(templates)
            if shared and templates and (local_nv is None or local_nv == nv_by_layer[0]):
                # The visit binds the mask. One-token prefill needs no mask.
                template = replace(templates[0], template_id=tid)
            else:
                g = _Builder(by_layer[i], c, cap, state, router_dtype=router_dtype, mla_absorb=mla_absorb,
                             nvfp4_weights=local_nv)
                output = _block(g, b, t, kind, window, e, sources, i in seen, shared)
                if p.get("rounding_dtype"):
                    output = g.cast(g.cast(output, p["rounding_dtype"]), _F)
                body = g.finish(output)
                names = tuple(s.name for s in body.state_slots)
                params = ("pack", "query") if f == _INK else ("pack",)
                template = VisitTemplate(tid, graph_digest(body), body, params, names, names, names)
            templates.append(template)
            interned[recipe] = tid
            features.update((kind, rope, "moe" if e else "dense"))
        tid = interned[recipe]
        body = templates[tid].body
        seen.add(i)
        slots, entry, exit = [], [], []
        for slot in body.state_slots:
            name = f"v{v}.{slot.name}"
            base = len(actual)*3
            actual.append(StateSlotDesc(name, slot.shape, slot.dtype, lifetime=slot.lifetime, ring_cap=slot.ring_cap))
            slots.append((slot.name, name))
            entry.append(EffectToken(base, name, 0, slot=name, lifetime=slot.lifetime))
            exit.append(EffectToken(base+2, name, 1, slot=name, lifetime=slot.lifetime))
        prefix = f"layers.{i}."
        ids = tuple(f"visits.{v}.query" if key == "query" else prefix+key
                    for key in (body.values[j].name for j in body.inputs)
                    if key == "query" or key in by_layer[i])
        params = (("pack", prefix),)
        if f == _INK:
            params += (("query", f"visits.{v}.query"),)
        visits.append(Visit(tid, tuple(n for _, n in slots), i, tuple(entry), tuple(exit), kind, rope, ids))
        bindings.append(VisitInstance(v, tid, params, tuple(slots), ids))
    stack = LayerStack(pre, tuple(t.body for t in templates), tuple(visits), post)
    policies = tuple((kind, window, rope) for kind, window, rope, *_ in interned)
    outer = replace(outer, annotations=outer.annotations+(("attention_policies", policies),))
    return weights, stack, outer, tuple(templates), tuple(actual), tuple(bindings), frozenset(features)


def lower_hf_config_to_coreir(c: HFTextConfig | Mapping[str, object], w: HFWeightMap | None = None,
                              *, batch: D = 1, seq: D = 1, ring_cap: int | None = None,
                              include_state: bool = True, verify: bool = True,
                              router_dtype: str = "f32", mla_absorb: bool | str = "auto",
                              nvfp4_weights: frozenset[str] | None = None) -> LoweredHFModel:
    if router_dtype not in ("f32", "float64"):
        raise ValueError(f"unsupported router_dtype {router_dtype!r}; expected 'f32' or 'float64'")
    if not isinstance(c, HFTextConfig):
        c = parse_hf_config(c)
    if ring_cap is not None and (type(ring_cap) is not int or ring_cap < 1 or not include_state):
        raise ValueError("serving requires positive capacity and state")
    for size in (batch, seq):
        if type(size) is int:
            if size < 1:
                raise ValueError("expected positive extents")
        elif not ring_cap or not isinstance(size, SymExpr):
            raise ValueError("symbolic extents require serving")
        else:
            lo, hi = sym_bounds(size)
            if lo is None or hi is None or lo < 0 or hi < 1:
                raise ValueError("expected finite nonnegative bounds")
    if w is not None:
        c = _validate_bindings(c, w)
    if type(mla_absorb) is not bool and mla_absorb != "auto":
        raise ValueError("mla_absorb must be True, False or 'auto'")
    if mla_absorb == "auto":
        p = c.params
        mla_absorb = (c.model_type == "deepseek_v3" and
                      p["kv_lora_rank"] + p["qk_rope_head_dim"] < p["num_attention_heads"] *
                      (p["qk_nope_head_dim"] + p["qk_rope_head_dim"] + p["v_head_dim"]))
    default, stack, outer, templates, slots, plan, features = _recipes(
        c, batch, seq, ring_cap, include_state, router_dtype, mla_absorb,
        None if nvfp4_weights is None else tuple(sorted(nvfp4_weights))
    )
    table = VisitTemplateTable(len(plan), templates, plan)
    graph = replace(outer, state_slots=slots, visit_templates=table)
    report = verify_graph(graph, allow_boundary=False) if verify else None
    return LoweredHFModel(c, w or default, stack, graph, features, report, nvfp4_weights)


def structural_sha256(graph: CoreGraph) -> str:
    """Fingerprint expanded semantics independently of diagnostic and checkpoint names."""
    symbols, aliases, slots = {}, {}, {}

    def number(table, key):
        return table.setdefault(key, len(table))

    def encode(x):
        if type(x) is float:
            return ("float64", struct.pack("<d", x).hex())
        if isinstance(x, Enum):
            return x.name
        if isinstance(x, tuple):
            return tuple(map(encode, x))
        if isinstance(x, (SymVar, SymSum)):
            key = x.name if isinstance(x, SymVar) else x.counts_id
            i = number(symbols, (type(x), key, x.provenance_ssa))
            return (type(x).__name__, i, x.lo, x.hi, getattr(x, "divisibility", 1))
        if isinstance(x, SymExpr):
            return (type(x).__name__, *(encode(getattr(x, f.name)) for f in fields(x)))
        if hasattr(x, "__dataclass_fields__"):
            return tuple(encode(getattr(x, f.name)) for f in fields(x))
        return x

    def canonical(g):
        if g.visit_templates is not None:
            raise ValueError("expand templates before structural hashing")
        tensors = {v.id: v for v in g.values}
        ssa, tokens = {}, {}

        def define(key):
            v = tensors[key]
            return (number(ssa, key), v.dtype, encode(v.shape), v.detached,
                    v.uniformity.name, encode(v.sync_mem))

        def token(t):
            return (number(tokens, t.id), number(aliases, t.alias_key), t.version, t.phase,
                    number(slots, t.slot) if t.slot else None, t.lifetime, t.commit_rule)

        def effect(e):
            return (number(slots, e.slot), e.version, number(aliases, e.alias_key), e.lifetime,
                    e.commit_rule, None if e.token_in is None else tokens[e.token_in],
                    None if e.token_out is None else number(tokens, e.token_out), e.phase,
                    tuple(ssa[i] for i in e.joined_readers))

        inputs = [define(i) for i in g.inputs]
        entry = [token(t) for t in g.tokens_in]
        nodes = []
        for node in g.nodes:
            meta = node.meta
            attrs = tuple((k, number(slots, v) if k == "slot" else encode(v)) for k, v in node.params)
            nodes.append((node.op.name, [ssa[i] for i in node.inputs], [define(i) for i in node.outputs],
                          attrs, [canonical(r) for r in node.regions], [effect(e) for e in node.effects],
                          meta.order_policy.name, encode(meta.attrs), encode(meta.tree_spec),
                          meta.uniformity.name, encode(meta.sync_mem), meta.rounding_fence))
        guards = []
        for guard in g.guards:
            a = guard.args
            if guard.kind != "CAPACITY_CEILING":
                a = (ssa[a[0]], ssa[a[1]], *a[2:3], *(ssa[i] for i in a[3:]))
            guards.append((guard.kind, encode(a), guard.before_node, int(guard.trap_code)))
        state = [(number(slots, s.name), number(aliases, s.alias_key), encode(s.shape),
                  s.dtype, s.lifetime, s.writable, encode(s.ring_cap), s.space) for s in g.state_slots]
        return [inputs, nodes, [ssa[i] for i in g.outputs], guards,
                [state, entry, [token(t) for t in g.tokens_out], encode(g.annotations)]]

    wire = json.dumps(canonical(graph), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(b"selkie.hf.v1\0"+wire.encode("utf8")).hexdigest()
