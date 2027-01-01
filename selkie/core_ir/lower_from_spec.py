"""Lower logical tensor programs to the closed CoreIR vocabulary.

Visit bodies have local SSA namespaces. Instance columns bind source names in
definition order. The commit suffix of a visit runs after path selection, with
the same bindings as the compute prefix. Spans are local, half-open intervals.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from marshal import dumps as _marshal_dumps
from math import prod, sqrt

import numpy as np

from selkie.contracts import OrderPolicy, VerificationError, require
from selkie.dsl import codec_weight_nbytes
from selkie.ir import ModelSpec
from selkie.ops import OpKind as K
from selkie.ops import normalize_op_attrs
from selkie.verifier_core import derive_commit_bindings

from .interp import _integral_affine_param
from .ir import (
    CoreGraph,
    CoreMeta,
    CoreNode,
    CoreTensor,
    Effect,
    EffectToken,
    Guard,
    StateSlotDesc,
    SyncMemAnnotation,
    SyncScope,
    TrapCode,
    VisitInstance,
    VisitTemplate,
    VisitTemplateTable,
    graph_digest,
    make_params,
)
from .ir import CoreOp as O
from .sym import SymSum, sym_add
from .verify import _INDEX_DTYPES, verify_graph

_CODECS = {
    "fp8": "fp8_e4m3fn",
    "mxfp8": "fp8_e4m3fn",
    "q4_g64": "q4_g64_affine",
    "w8a8": "int8_sym",
    "q8_row": "q8_row",
    "nvfp4": "nvfp4",
    "q4_g128_sym": "q4_g128_sym",
    "int8_sym": "int8_sym",
    "fp8_e4m3fn": "fp8_e4m3fn",
}


def compute_spec_physical_bytes(spec: ModelSpec) -> tuple[int, dict[str, int]]:
    sizes, layouts = {}, {}
    for pack in spec.weight_packs:
        for w in pack.weights:
            if w.tied_to is not None:
                continue
            key = w.shape, w.codec, w.scale_dtype, w.repack_role
            if key not in layouts:
                layouts[key] = codec_weight_nbytes(
                    w.shape,
                    "fp8_e4m3fn" if w.codec == "fp8" else w.codec,
                    w.scale_dtype,
                    aligned_nvfp4=True,
                    nvfp4_global_scales=w.codec == "nvfp4"
                    and len(w.shape) == 3
                    and w.repack_role in ("moe_nvfp4_gu", "moe_nvfp4_down"),
                    scale_only=w.codec == "q4_g64" and w.repack_role == "scale_only",
                )
            sizes[w.name] = layouts[key]
    return sum(sizes.values()), sizes


def _broadcast(a, b):
    n = max(len(a), len(b))
    return tuple(y if x == 1 else x for x, y in zip((1,) * (n - len(a)) + a, (1,) * (n - len(b)) + b))


class _Builder:
    """Local SSA allocator shared by forward, adjoint and control regions."""

    def __init__(self, slots=(), tokens=()):
        self.values, self.inputs, self.nodes, self.guards = [], [], [], []
        self.slots = {s.name: s for s in slots}
        self.entry = list(tokens)
        self.live = {(t.alias_key, t.phase): t for t in tokens}
        self.serial = max((t.id for t in tokens), default=-1)
        self.meta = CoreMeta()
        self.trig = {}
        self.lags = {}
        self.tree_root = None
        self.staged_kv = {}
        self.rotation = None

    def value(self, shape, dtype="f64", name="", detached="none"):
        i = len(self.values)
        if dtype.startswith(("i", "u", "bool")):
            detached = "discrete"
        t = CoreTensor(i, name or f"v{i}", shape, dtype, detached)
        self.values.append(t)
        return t

    def input(self, name, shape, dtype="f64", detached="none"):
        t = self.value(shape, dtype, name, detached)
        self.inputs.append(t.id)
        return t

    def arguments(self, tensors):
        return tuple(self.input(t.name, t.shape, t.dtype, t.detached) for t in tensors)

    def graph(self, outputs, annotations=(), table=None):
        return CoreGraph(
            tuple(self.values),
            tuple(self.inputs),
            tuple(self.nodes),
            tuple(t.id for t in outputs),
            tuple(self.guards),
            annotations,
            tuple(self.entry),
            tuple(self.live.values()),
            tuple(self.slots.values()),
            table,
        )

    def emit(self, kind, xs, ys, *, regions=(), effects=(), meta=None, **params):
        meta = meta or self.meta
        ids = (xs[0].id,) if len(xs) == 1 else tuple(t.id for t in xs)
        if kind in (O.RaggedGather, O.RaggedScatter):
            args = (ids[1], ids[0], params.get("axis", 0)) + ids[3 if kind is O.RaggedScatter else 2 :]
            self.guards.append(Guard("INDEX_BOUNDS", args, len(self.nodes), meta.source_op_id))
            if kind is O.RaggedScatter and params.get("collision_policy", "injective") == "injective":
                self.guards.append(
                    Guard(
                        "SCATTER_INJECTIVE",
                        args,
                        len(self.nodes),
                        meta.source_op_id,
                        TrapCode.SCATTER_INJECTIVE,
                    )
                )
        if not params:
            frozen = ()
        elif len(params) == 1 and "value" not in params:
            key, item = next(iter(params.items()))
            frozen = ((key, item),) if type(item) in (int, str, bool, float) else make_params(params)
        else:
            frozen = make_params(params)
        self.nodes.append(
            CoreNode(
                kind,
                ids,
                (ys[0].id,) if len(ys) == 1 else tuple(t.id for t in ys),
                frozen,
                regions,
                effects,
                meta,
            )
        )
        return ys

    def one(self, kind, xs, shape=None, dtype=None, **params):
        y = self.value(xs[0].shape if shape is None else shape, dtype or xs[0].dtype)
        self.emit(kind, xs, (y,), **params)
        return y

    def const(self, value, shape=(), dtype="f64"):
        return self.one(O.Const, (), shape, dtype, value=value)

    def map(self, fn, *xs, dtype=None, **params):
        shape = xs[0].shape
        for x in xs[1:]:
            if shape != x.shape:
                shape = _broadcast(shape, x.shape)
        if fn in ("swiglu", "geglu") and len(xs) == 1:
            shape = shape[:-1] + (shape[-1] // 2,)
        if dtype is None:
            dtype = (
                "bool"
                if fn in ("gt", "lt", "le", "ge", "eq", "ne", "or", "and", "not")
                else xs[1].dtype
                if fn == "where"
                else xs[0].dtype
            )
        if params:
            result = self.one(O.SemiringMap, xs, shape, dtype, op=fn, **params)
        else:
            result = self.value(shape, dtype)
            self.nodes.append(
                CoreNode(O.SemiringMap, tuple(t.id for t in xs), (result.id,), (("op", fn),), meta=self.meta)
            )
        # Preserve explicit index fences, including for mixed floating inputs.
        if dtype in _INDEX_DTYPES and fn in ("add", "sub", "mul") and any(x.dtype != dtype for x in xs):
            return self.cast(result, dtype)
        return result

    def affine(self, x, scale=None, bias=None, dtype=None, **params):
        if scale is None:
            scale = 1 if x.dtype in _INDEX_DTYPES else 1.0
        if bias is None:
            bias = 0 if x.dtype in _INDEX_DTYPES else 0.0
        if x.dtype in _INDEX_DTYPES:
            scale, bias = _integral_affine_param(scale), _integral_affine_param(bias)
        return self.map("affine", x, dtype=dtype, scale=scale, bias=bias, **params)

    def view(self, x, shape):
        return x if x.shape == shape else self.one(O.View, (x,), shape)

    def permute(self, x, perm):
        return self.one(O.View, (x,), tuple(x.shape[i] for i in perm), perm=perm)

    def expand(self, x, shape):
        return x if x.shape == shape else self.one(O.Broadcast, (x,), shape)

    def split(self, x, sizes, axis=-1):
        axis %= len(x.shape)
        ys = tuple(self.value(x.shape[:axis] + (n,) + x.shape[axis + 1 :], x.dtype) for n in sizes)
        return self.emit(O.Split, (x,), ys, axis=axis)

    def cat(self, xs, axis=-1):
        shape = list(xs[0].shape)
        size = 0
        for x in xs:
            size = sym_add(size, x.shape[axis])
        shape[axis] = size
        return self.one(O.Concat, xs, tuple(shape), axis=axis)

    def reduce(self, fn, x, axis=-1, keep=False, dtype=None, **params):
        axes = (axis,) if isinstance(axis, int) else axis
        axes = tuple(i % len(x.shape) for i in axes)
        shape = (
            x.shape
            if fn == "softmax"
            else tuple(1 if i in axes else n for i, n in enumerate(x.shape) if keep or i not in axes)
        )
        if fn in ("argmax_pair", "max_abs_bits"):
            params.update(meta=replace(self.meta, order_policy=OrderPolicy.EXACT), dtype="i32")
        elif dtype is not None:
            params["dtype"] = dtype
        return self.one(O.Reduce, (x,), shape, op=fn, axes=axes, keepdims=keep, **params)

    def cast(self, x, dtype, **params):
        return self.one(
            O.Cast,
            (x,),
            dtype=dtype,
            rounding_fence=True,
            meta=replace(self.meta, rounding_fence=True),
            **params,
        )

    def quant(self, x, codec, group=0, **params):
        if codec not in _CODECS:
            return x
        return self.one(
            O.QuantDequant,
            (x,),
            codec=_CODECS[codec],
            group_size=group,
            meta=replace(self.meta, rounding_fence=True),
            **params,
        )

    def contract(self, eq, xs, shape, dtype=None, **params):
        return self.one(O.IndexedContraction, xs, shape, dtype=dtype, equation=eq, **params)

    def linear(self, x, w, dtype=None, **params):
        return self.contract("...i,oi->...o", (x, w), x.shape[:-1] + w.shape[:1], dtype=dtype, **params)

    def gather(self, x, idx, axis=0, mask=(), **params):
        axis %= len(x.shape)
        shape = x.shape[:axis] + idx.shape + x.shape[axis + 1 :]
        return self.one(O.RaggedGather, (x, idx, *mask), shape, axis=axis, **params)

    def scatter(
        self, x, idx, shape, axis=0, base=None, mask=(), collision_policy="accumulate_ordered", **params
    ):
        xs = (x, idx) if base is None else (base, idx, x, *mask)
        return self.one(O.RaggedScatter, xs, shape, axis=axis, collision_policy=collision_policy, **params)

    def top(self, x, k, dtype=None, **params):
        shape = x.shape[:-1] + (k,)
        return self.emit(O.TopK, (x,), (self.value(shape, dtype or x.dtype), self.value(shape, "i32")),
                         k=k, **params)

    def owner(self, name, phase):
        s = self.slots[name]
        key = s.alias_key, phase
        if key not in self.live:
            self.serial += 1
            self.live[key] = EffectToken(self.serial, s.alias_key, 0, phase, name, s.lifetime)
            self.entry.append(self.live[key])
        return self.live[key]

    def state(self, name, value=None, *, phase="committed", rule="in_place", **params):
        s = self.slots[name]
        if s.lifetime == "prefix_immutable":
            phase = "readonly_snap"
        old = self.owner(name, phase)
        commit = rule == "commit_journal"
        write = value is not None or commit
        new = old
        if phase != "readonly_snap":
            self.serial += 1
            new = replace(old, id=self.serial, version=old.version + int(write))
            self.live[s.alias_key, phase] = new
        effects = (Effect(name, new.version, s.alias_group, s.lifetime, rule, old.id, new.id, phase),)
        if commit:
            staged = self.live.pop((s.alias_key, "staged_journal"))
            effects += (
                Effect(
                    name, staged.version, s.alias_group, s.lifetime, token_in=staged.id, phase=staged.phase
                ),
            )
        if write:
            self.emit(
                O.StateWrite, () if commit else (value,), (), effects=effects, commit_rule=rule, **params
            )
        else:
            return self.one(O.StateRead, (), s.shape, s.dtype, effects=effects, **params)


def _rms(b, x, scale, a, gate=None):
    width = a.get("group_size") or a.get("dim") or x.shape[-1]
    groups = x.shape[-1] // width
    y = b.view(x, x.shape[:-1] + ((groups, width) if groups > 1 else (width,)))
    energy = b.reduce("sum_sq", y, keep=True)
    y = b.map("mul", y, b.map("rsqrt", b.affine(energy, 1 / width, a.get("eps", 1e-6))))
    if a.get("bf16_before_scale"):
        y = b.cast(y, "bf16", bf16_before_scale=True)
    if scale:
        if a.get("scale_offset"):
            scale = b.affine(scale, bias=a["scale_offset"])
        if scale.shape[-1] != width:
            scale = b.view(scale, (groups, width))
        y = b.map("mul", y, scale)
    y = b.view(y, x.shape)
    if gate:
        y = b.map("mul", y, b.map("sigmoid", gate))
    return _rotate128(b, y) if a.get("rot128") else y


def _rotate128(b, x):
    """Factor the signed Walsh matrix into seven two-point contractions."""
    require(x.shape[-1] % 128 == 0, "rotation needs complete groups of 128")
    axes = (2,) * 7
    y = b.view(b.cast(x, "bf16"), (prod(x.shape) // 128, *axes))
    if b.rotation is None:
        butterfly = b.const(((1.0, 1.0), (1.0, -1.0)), (2, 2))
        # Four sign masks are interleaved at each of the 32 bit positions.
        masks = (0x81C3725B, 0x45AB239D, 0x0379CAE5, 0x9BD10687)
        signs = tuple(1 - 2 * ((m >> i) & 1) for i in range(32) for m in masks)
        b.rotation = butterfly, b.const(signs, axes, "int32")
    butterfly, sign = b.rotation
    rotated = b.contract(
        "nabcdefg,aA,bB,cC,dD,eE,fF,gG,ABCDEFG->nABCDEFG", (y, *((butterfly,) * 7), sign), y.shape
    )
    return b.view(b.affine(rotated, 1 / sqrt(128)), x.shape)


def _rotary(b, x, pos, a):
    d = a.get("head_dim") or min(128, x.shape[-1])
    r = a.get("rotary_dim") or d
    y = b.view(x, x.shape[:-1] + (x.shape[-1] // d, d))
    parts = b.split(y, (r // 2, r // 2) + ((d - r,) if r < d else ()))
    u, v = parts[:2]
    key = (pos.id, r, a.get("theta"), a.get("scaling"))
    if key not in b.trig:
        freq = a.get("theta", 10000.0) ** (-np.arange(0, r, 2) / r)
        scale = a.get("scaling", 1.0)
        if isinstance(scale, tuple):
            factor, low, high, context = scale
            smooth = np.clip((context * freq / (2 * np.pi) - low) / (high - low), 0.0, 1.0)
            freq *= smooth + (1 - smooth) / factor
        else:
            freq /= scale
        phase = b.map("mul", b.const(freq, (r // 2,)), b.view(pos, pos.shape + (1, 1)))
        b.trig[key] = b.map("cos", phase), b.map("sin", phase)
    c, s = b.trig[key]
    left = b.map("sub", b.map("mul", u, c), b.map("mul", v, s))
    right = b.map("add", b.map("mul", u, s), b.map("mul", v, c))
    return b.view(b.cat((left, right, *parts[2:])), x.shape)


def _activation(b, xs, a):
    fn = a["op"]
    x = xs[0]
    if fn == "signed_sqrt":
        z = b.const(0.0)
        sign = b.map("sub", b.cast(b.map("gt", x, z), "f64"), b.cast(b.map("lt", x, z), "f64"))
        return b.map("mul", sign, b.map("sqrt", b.map("clamp", b.map("abs", x), min=1e-6)))
    if fn == "swiglu" and (a.get("gate_cap") or a.get("up_cap")):
        g, u = xs if len(xs) == 2 else b.split(x, (x.shape[-1] // 2,) * 2)

        def cap(t, limit):
            return b.map("softcap", t, cap=limit) if limit else t

        return b.map("mul", b.map("mul", cap(g, a["gate_cap"]), b.map("sigmoid", g)), cap(u, a["up_cap"]))
    return b.map(fn, *xs)


def _moe(b, x, ids, scores, gu, down, a):
    rows, width = prod(x.shape[:-1]), x.shape[-1]
    routed = ids.shape

    # The standalone FP64 fixture has no storage codec.
    def rounded(t):
        return b.cast(t, "bf16") if "codec" in a else t

    x = rounded(x)
    gate = b.gather(gu, ids)
    weights = b.gather(down, ids)
    pair = b.contract("...koi,...i->...ko", (gate, x), routed + (gu.shape[1],), residual_kind="moe_gu")
    y = rounded(_activation(b, (rounded(pair),), dict(a, op="swiglu")))
    updates = rounded(b.contract("...koi,...ki->...ko", (weights, y), routed + (width,)))
    updates = b.map("mul", updates, b.view(scores, routed + (1,)))
    index = b.one(O.Iota, (), (rows, routed[-1]), "int64")
    updates = b.view(updates, (rows, routed[-1], width))
    return rounded(b.view(b.scatter(updates, index, (rows, width)), x.shape))


def _attention(b, q, k, v, mask=None):
    scores = b.contract("...id,...jd->...ij", (q, k), q.shape[:-1] + (k.shape[-2],))
    scores = b.affine(scores, q.shape[-1] ** -0.5)
    if mask:
        scores = b.map("where", mask, scores, b.const(-float("inf")))
    b.reduce("lse", scores)
    probs = b.reduce("softmax", scores, residual_kind="probabilities")
    return b.contract("...ij,...jd->...id", (probs, v), q.shape[:-1] + (v.shape[-1],))


def build_fp64_graph(kind: str) -> CoreGraph:
    """Small deterministic signatures for reference execution. No model bindings required."""
    b = _Builder()
    x = b.input("x", (2, 4))
    if kind == "matmul":
        y = b.one(O.IndexedContraction, (x, b.input("w", (4, 3))), (2, 3))
    elif kind == "rmsnorm":
        y = _rms(b, x, b.input("scale", (4,)), {})
    elif kind == "swiglu":
        y = b.map("swiglu", x)
    elif kind == "softmax_attention":
        y = _attention(b, x, b.input("k", (3, 4)), b.input("v", (3, 2)))
    elif kind == "rope":
        y = _rotary(b, x, b.one(O.Iota, (), (2,), "f64", start=1), {})
    elif kind == "moe":
        y = _moe(
            b,
            x,
            b.const(((0, 1), (1, 0)), (2, 2), "int64"),
            b.input("scores", (2, 2)),
            b.input("gu", (2, 6, 4)),
            b.input("down", (2, 4, 3)),
            {},
        )
    elif kind == "cast":
        y = b.cast(x, "f64")
    else:
        raise VerificationError(f"unknown FP64 kernel {kind}")
    return b.graph((y,))


def build_mamba2_graph(length=64, width=4, chunk_size=64):
    b = _Builder()
    a = b.input("decay", (length, 1))
    x = b.input("x", (length, width))
    w = b.input("w", (width, width))
    h = b.one(O.AssociativeScan, (a, x), x.shape, op="affine", axis=0, chunk_size=chunk_size)
    return b.graph((b.linear(h, w),))


def build_dit_graph(patches=4, width=4):
    b = _Builder()
    x = b.input("image", (patches * width,))
    w = b.input("projection", (width, width))
    scale, bias = b.input("scale", (width,)), b.input("bias", (width,))
    up, down = b.input("up", (2 * width, width)), b.input("down", (width, 2 * width))
    h = b.linear(b.view(x, (patches, width)), w)
    centered = b.map("sub", h, b.reduce("mean", h, keep=True))
    z = b.map("affine", _rms(b, centered, None, {}), scale, bias)
    y = b.map("add", h, _attention(b, z, z, z))
    return b.graph((b.map("add", y, b.linear(b.map("gelu", b.linear(y, up)), down)),))


def build_ragged_moe_graph(rows=4, width=3, route_counts_id=0):
    b = _Builder()
    n = SymSum(route_counts_id)
    x = b.input("x", (rows, width))
    ids = b.input("dispatch", (n,), "int64")
    w = b.input("routed_weights", (n, width, width))
    y = b.contract("ri,roi->ro", (b.gather(x, ids), w), (n, width))
    return b.graph((b.scatter(y, ids, x.shape),))


def _test_region(args, limit):
    b = _Builder()
    i, *_ = b.arguments(args)
    return b.graph((b.map("lt", i, b.const(limit, (), "int64")),))


def build_early_exit_graph(max_steps=4, width=3):
    require(max_steps >= 0, "negative step bound")
    slot = StateSlotDesc("last", (width,), "f64")
    b = _Builder((slot,))
    b.owner(slot.name, "committed")
    x, stop = b.input("x", (width,)), b.input("exit", (), "bool")
    initial = (b.const(0, (), "int64"), x, stop)
    body = _Builder((slot,), b.entry)
    i, h, pred = args = body.arguments(initial)
    branches = []
    for early in (True, False):
        branch = _Builder((slot,), b.entry)
        step, y = branch.arguments((i, h))
        step = (
            branch.const(max_steps, (), "int64")
            if early
            else branch.map("add", step, branch.const(1, (), "int64"))
        )
        y = branch.affine(y, 0.5 if early else 2.0)
        branch.state(slot.name, y)
        branches.append(branch.graph((step, y)))
    j, out = body.emit(
        O.StructuredCond,
        (pred, i, h),
        (body.value((), "int64"), body.value(h.shape)),
        regions=tuple(branches),
    )
    body.live = b.live = {(slot.name, "committed"): branches[0].tokens_out[0]}
    result = b.emit(
        O.StructuredWhile,
        initial,
        tuple(b.value(t.shape, t.dtype) for t in initial),
        regions=(_test_region(args, max_steps), body.graph((j, out, pred))),
        max_iters=max_steps,
    )
    return b.graph((result[1],))


def _live_rows(b, parents, active):
    batch, time = parents.shape
    limit = b.view(active, (batch, 1)) if active.shape else active
    return b.expand(b.map("lt", b.one(O.Iota, (), (time,), "int64"), limit), parents.shape)


def _tree_lags(b, parents, active, taps, dilation, chronological):
    """Walk the predecessor links, including history, in disjoint batch domains."""
    key = parents.id, active.id, taps, dilation, chronological
    if key in b.lags:
        return b.lags[key]
    batch, time = parents.shape
    # Tree topology depends on the invocation, never on weights or a layer.
    # Compute the table once in the top-level prelude for all visit stages.
    root = b.tree_root
    if root is not None and parents.name == "ancestors" and active.name == "active_M":
        for t in (parents, active):
            if t.name not in root.env:
                root.env[t.name] = root.input(t.name, t.shape, t.dtype)
        domain = f"tree.{taps}.{dilation}.{int(chronological)}"
        ids, mask = _tree_lags(
            root, root.env[parents.name], root.env[active.name], taps, dilation, chronological
        )
        b.lags[key] = tuple(
            b.input(root.tree_port(domain + suffix, t), t.shape, t.dtype)
            for suffix, t in ((".lags", ids), (".live", mask))
        )
        return b.lags[key]
    past = (taps - 1) * dilation
    width = past + time
    live = _live_rows(b, parents, active)
    safe = b.map("where", live, parents, b.const(-1, (), "int64"))
    offsets = np.arange(batch)[:, None] * width + past
    previous = b.map("add", safe, b.const(offsets, (batch, 1), "int64"))
    prefix = b.const(offsets + np.arange(past) - past - 1, (batch, past), "int64")
    links = b.view(b.cat((prefix, previous)), (batch * width,))
    index = b.const(offsets + np.arange(time), parents.shape, "int64")
    columns = [b.view(index, (batch, time, 1))]
    for _ in range(1, taps):
        for _ in range(dilation):
            index = b.gather(links, index)
        columns.append(b.view(index, (batch, time, 1)))
    if chronological:
        columns.reverse()
    b.lags[key] = b.cat(columns), b.view(live, (batch, time, 1))
    return b.lags[key]


def _conv(b, xs, ws, a, history):
    x = xs[0]
    batch, time, width = x.shape
    taps, dilation = a["taps"], a.get("dilation", 1)
    past = (taps - 1) * dilation
    if history:
        stream = b.cat((history, x), 1)
    else:
        stream = b.one(O.Pad, (x,), (batch, time + past, width), pads=((0, 0), (past, 0), (0, 0)))
    # In tree mode the checked lag table indexes the concatenated history and pending rows.
    if a.get("tree_mode"):
        ids, live = _tree_lags(b, *xs[-2:], taps, dilation, a.get("tap_order") == "chronological")
        window = b.gather(b.view(stream, (batch * (time + past), width)), ids)
    else:
        lag = np.arange(taps) * dilation
        if a.get("tap_order") == "chronological":
            lag = lag[::-1]
        ids = b.const(past + np.arange(time)[:, None] - lag, (time, taps), "int64")
        window = b.gather(stream, ids, 1)
    w = ws[0]
    if w.shape != (taps, width):
        w = b.permute(b.view(w, (width, taps)), (1, 0))
    if a.get("dynamic_taps"):
        groups = xs[1].shape[-1] // taps
        delta = b.view(xs[1], (batch, time, groups, taps))
        delta = b.permute(delta, (0, 1, 3, 2))
        delta = b.gather(delta, b.const(np.arange(width) * groups // width, (width,), "int64"), -1)
        w = b.map("add", w, delta)
    y = b.contract("bmtd," + ("bmtd" if len(w.shape) == 4 else "td") + "->bmd", (window, w), x.shape)
    if a.get("bias"):
        y = b.map("add", y, ws[1])
    if a.get("res"):
        y = b.affine(b.map("add", x, y), (1 + taps * (1 + int(a["dynamic_taps"]))) ** -0.5)
    if a.get("act") == "silu":
        y = b.map("silu", y)
    return b.map("where", live, y, b.const(0.0)) if a.get("tree_mode") else y


def _gqa(b, xs, a, history, sparse=None):
    q, k, v = xs[:3]
    batch, time = q.shape[:2]
    h, kv, d = a["H"], a["KV"], a["HD"]
    g = h // kv
    q = b.view(q, (batch, time, kv, g, d))
    if history and batch == 1:
        # With a singleton batch the time-major append also has the exact
        # storage layout needed by the later journal publication.
        flat = (1, time, kv * d)
        fresh = b.view(b.cat((b.view(k, flat), b.view(v, flat))), (time, 1, 2, kv, d))
        b.staged_kv[k.id, v.id] = fresh
        combined = b.cat((history, fresh), 0)
        k, v = (b.view(t, (1, combined.shape[0], kv, d)) for t in b.split(combined, (1, 1), 2))
    else:
        k, v = (b.view(t, (batch, time, kv, d)) for t in (k, v))
    if history and batch != 1:
        # KV slot layout is time-major for the ring addressing primitive.
        length = history.shape[0]
        past = b.split(history, (1, 1), 2)

        def prepend(x, old):
            old = b.permute(b.view(old, (length, batch, kv, d)), (1, 0, 2, 3))
            return b.cat((old, x), 1)

        k, v = prepend(k, past[0]), prepend(v, past[1])
    if a.get("kv_codec") == "fp8":
        k, v = b.affine(k, 1 / 16), b.affine(v, 1 / 32)
    n = k.shape[1]
    shape = (batch, time, kv, g, n)
    scores = b.affine(b.contract("bthgd,bnhd->bthgn", (q, k), shape), d**-0.5)
    # The mask and lag domains are supplied by the checked ancestor table.
    mask = b.input(b.meta.source_op_id + ".visible", (batch, time, 1, 1, n), "bool")
    if sparse:
        mask = b.map("and", mask, sparse)
    if a.get("rel"):
        rel = xs[6]
        lags = b.input(b.meta.source_op_id + ".relative_lag", (batch, time, kv, g, n), "int64")
        bias = b.gather(b.view(rel, (prod(rel.shape),)), lags)
        scores = b.map("add", scores, bias)
    scores = b.map("where", mask, scores, b.const(-float("inf")))
    if a.get("sinks"):
        sink = b.view(xs[6 + int(a["rel"])], shape[:-1] + (1,))
        scores = b.cat((scores, sink))
    b.view(b.reduce("lse", scores, dtype="f32"), (batch, time, h))
    prob = b.reduce("softmax", scores, masked=True, window=a.get("window", 0), residual_kind="probabilities")
    if a.get("sinks"):
        prob = b.split(prob, (n, 1))[0]
    y = b.contract("bthgn,bnhd->bthgd", (prob, v), q.shape)
    y = b.view(y, (batch, time, h * d))
    return b.map("mul", y, b.map("sigmoid", xs[-1])) if a.get("o_gate") else y


def _sparse(b, xs, ws, a, histories):
    q, k, v, query, raw, position = xs[:6]
    batch, time = q.shape[:2]
    d, r, block = a["HD"], a["index_dim"], a["block_size"]
    if a["o_gate"]:
        q, gate = b.split(b.view(q, (batch, time, a["H"], 2 * d)), (d, d))
        q, gate = (b.view(t, (batch, time, a["H"] * d)) for t in (q, gate))

    def project(x, scale, pos):
        width = scale.shape[0]
        x = _rms(b, x, scale, {"dim": width, "scale_offset": 1.0, "eps": a["eps"]})
        return _rotary(b, x, pos, dict(a, head_dim=width, rotary_dim=a["rope_dim"])) if a["rope_dim"] else x

    q, k, query = (project(x, w, position) for x, w in zip((q, k, query), ws))
    tail = b.cat((histories[2], raw), 1)
    windows = b.gather(tail, b.input("index_lags", (time, block), "int64"), 1)
    updates = project(b.reduce("mean", windows, 2), ws[3], position)
    keys = b.cat((histories[1], updates), 1)
    heads, n = a["index_heads"], keys.shape[1]
    query = b.view(query, (batch, time, heads, r))
    logits = b.contract("bthr,bnr->bthn", (query, keys), (batch, time, heads, n))
    logits = b.reduce("sum", b.map("relu", logits), 2)
    valid = b.input("complete_blocks", logits.shape, "bool")
    _, ids = b.top(b.map("where", valid, logits, b.const(-float("inf"))), min(n, a["budget"] // block))
    # Current partial blocks are always visible. Complete blocks compete for the budget.
    total = histories[0].shape[0] + time
    blocks = b.input("kv_block_ids", (batch, time, total, 1), "int64")
    hits = b.map("eq", blocks, b.view(ids, (batch, time, 1, ids.shape[-1])))
    selected = b.map("gt", b.reduce("sum", hits), b.const(0))
    selected = b.map("or", selected, b.map("lt", b.view(blocks, selected.shape), b.const(0)))
    args = (q, k, v) + ((gate,) if a["o_gate"] else ())
    y = _gqa(b, args, a, histories[0], b.view(selected, (batch, time, 1, 1, total)))
    return y, k, b.one(O.View, (v,)), updates, b.one(O.View, (raw,))


def _delta(b, xs, ws, a, state):
    x, alpha, beta = xs[:3]
    batch, time = x.shape[:2]
    hk, h, dk, dv = (a[key] for key in ("H_k", "H_v", "D_k", "D_v"))
    q, k, v = b.split(x, (hk * dk, hk * dk, h * dv))
    ids = b.const(np.arange(h) * hk // h, (h,), "int64")

    def unit(t):
        u = b.view(t, (batch, time, hk, dk))
        inv = b.map("rsqrt", b.affine(b.reduce("sum_sq", u, keep=True), bias=a["eps"]))
        return b.map("mul", u, inv)

    key = unit(k)
    q = b.affine(b.gather(unit(q), ids, 2), dk**-0.5)
    k = b.gather(key, ids, 2)
    z = b.map("add", alpha, ws[1])
    softplus = b.map(
        "add", b.map("relu", z), b.map("log", b.affine(b.map("exp", b.map("neg", b.map("abs", z))), bias=1.0))
    )
    gamma = b.map("exp", b.map("neg", b.map("mul", b.map("exp", ws[0]), softplus)))

    # The rank-one correction depends on the incoming state. Scan one
    # transition per step so the multiplicative factor stays scalar per head.
    def steps(t):
        return b.split(t, (1,) * time, 1)

    parents, active = xs[3:5]
    live = _live_rows(b, parents, active)
    parents = steps(b.map("where", live, parents, b.const(-1, (), "int64")))
    states = [b.view(state, (batch, 1, h, dv, dk))]
    ys, updates = [], []
    for qt, kt, vt, gt, bt in zip(steps(q), steps(k), steps(v), steps(gamma), steps(b.map("sigmoid", beta))):
        if ys:
            depth = len(states)
            base = b.one(O.Iota, (), (batch, 1), "int64", start=1, step=depth)
            index = b.map("add", base, parents[len(ys)])
            stack = b.view(b.cat(states, 1), (batch * depth, h, dv, dk))
            state = b.view(b.gather(stack, index), (batch, h, dv, dk))
        scale = b.view(gt, (batch, 1, h, 1, 1))
        prior = b.map("mul", b.view(state, (batch, 1, h, dv, dk)), scale)
        projection = b.contract("bthvk,bthk->bthv", (prior, kt), (batch, 1, h, dv))
        error = b.map("sub", b.view(vt, projection.shape), projection)
        u = b.map("mul", error, b.view(bt, (batch, 1, h, 1)))
        updates.append(b.view(u, vt.shape))
        delta = b.contract("bthv,bthk->bthvk", (u, kt), prior.shape)
        seq = b.one(
            O.AssociativeScan,
            (scale, delta, state),
            delta.shape,
            op="affine",
            axis=1,
            chunk_size=a["chunk_c"],
        )
        states.append(seq)
        ys.append(b.view(b.contract("bthvk,bthk->bthv", (seq, qt), projection.shape), vt.shape))
    journal = b.cat((b.view(key, (batch, time, hk * dk)), b.cat(updates, 1), gamma))
    mask = b.view(live, (batch, time, 1))
    return tuple(b.map("where", mask, t, b.const(0.0)) for t in (b.cat(ys, 1), journal))


def _cell(b, xs, ws, a, slot, state):
    x, parents, active = xs
    batch, steps, size = *x.shape[:2], a["state_dim"]
    shape = (batch, steps, size)
    # Store the seed in row zero until the root replaces it. Every other
    # live row references a strictly earlier row in its own batch.
    live = _live_rows(b, parents, active)
    nonroot = b.map("and", live, b.map("ge", parents, b.const(0)))
    parent = b.map("where", nonroot, parents, b.const(0, (), "int64"))
    if batch > 1:
        parent = b.map("add", parent, b.one(O.Iota, (), (batch, 1), "int64", step=steps))
    seed = b.expand(b.view(state, (batch, 1, size)), shape)
    initial = (b.const(0, (), "int64"), seed, b.linear(x, ws[0]), ws[1], parent)
    body = _Builder()
    i, output, u, w, links = body.arguments(initial)
    index = body.gather(links, i, 1)
    h = body.gather(body.view(output, (batch * steps, size)), index)
    rec, inp = body.linear(h, w), body.gather(u, i, 1)
    if a["kind"] == "gru":
        r, z, n = body.split(inp, (size,) * 3)
        rr, rz, rn = body.split(rec, (size,) * 3)
        r = body.map("sigmoid", body.map("add", r, rr))
        z = body.map("sigmoid", body.map("add", z, rz))
        n = body.map("tanh", body.map("add", n, body.map("mul", r, rn)))
        y = body.map("add", n, body.map("mul", z, body.map("sub", h, n)))
    else:
        y = body.map("add", inp, rec)
    if y.dtype != h.dtype:
        y = body.cast(y, h.dtype)
    out = body.scatter(y, i, shape, 1, output, collision_policy="injective")
    step = body.map("add", i, body.const(1, (), "int64"))
    region = body.graph((step, out, u, w, links))
    result = b.emit(
        O.StructuredWhile,
        initial,
        tuple(b.value(t.shape, t.dtype) for t in initial),
        regions=(_test_region(initial, steps), region),
        max_iters=steps,
    )[1]
    count = b.expand(active, (batch,))
    last = b.map("add", count, b.one(O.Iota, (), (batch,), "int64", start=-1, step=steps))
    valid = b.map("gt", count, b.const(0))
    final = b.gather(b.view(result, (batch * steps, size)), last, mask=(valid,))
    b.state(slot, b.map("where", b.view(valid, (batch, 1)), final, state))
    return b.map("where", b.view(live, (batch, steps, 1)), result, b.const(0.0))


def lower_gated_conv_glu(b, node, xs, ws):
    """Explicit pure custom lowerer. The convolution is depthwise and causal."""
    x = xs[0]
    if ws:
        attrs = {"taps": ws[0].shape[0], "bias": len(ws) > 1, "dynamic_taps": False}
        attrs.update(node.attrs)
        x = _conv(b, xs, ws, attrs, None)
    gate, up = b.split(x, (x.shape[-1] // 2,) * 2) if len(xs) == 1 else (x, xs[1])
    return (b.map("mul", b.map("sigmoid", gate), up),)


def _row_take(b, x, indices, mask=(), **params):
    rows, width = x.shape[:-1], x.shape[-1]
    extra = (1,) * (len(indices.shape) - len(rows))
    if len(rows) == 2 and rows[0] == 1:
        offsets = b.one(O.Iota, (), rows + extra, "int64", axis=1, step=width)
    else:
        offsets = b.view(b.one(O.Iota, (), (prod(rows),), "int64", step=width), rows + extra)
    flat = b.map("add", indices, offsets)
    return b.gather(b.view(x, (prod(x.shape),)), flat, mask=mask, **params)


def _shortlist(b, x, static, fifo):
    batch, time, vocab = x.shape
    ids = b.expand(b.cast(static, "int64"), (batch, prod(static.shape)))
    if fifo is not None:
        decoded = b.map("sub", b.permute(fifo, (1, 0)), b.const(1, (), "int64"))
        ids = b.cat((ids, decoded))
    ids = b.expand(b.view(ids, (batch, 1, ids.shape[-1])), (batch, time, ids.shape[-1]))
    valid = b.map("and", b.map("ge", ids, b.const(0)), b.map("lt", ids, b.const(vocab)))
    ids = b.map("where", valid, ids, b.const(-1, (), "int64"))
    return _row_take(b, x, ids, (valid,), default_value=-float("inf")), ids


def _sample(b, x, ids, draws, a, active=None):
    """Transform caller draws into scores before the deterministic selection."""
    mode, temperature = a["mode"], a["temperature"]
    b.reduce("lse", x, dtype="f32", residual_kind="ce_lse")
    params = {"source_mode": mode, "temperature": temperature, "top_p": a["top_p"]}
    if "seed" in a or "rng_seed" in a:
        params["rng_seed"] = a.get("rng_seed", a.get("seed"))
    stochastic = mode != "greedy" and temperature > 0
    if stochastic and draws is None:
        require("rng_seed" in params, "sampling needs explicit uniform draws or seed")
        params["mode"] = "top_p" if mode == "top_p" else "categorical"
        index = b.one(O.SelectSample, (x,), x.shape[:-1], "i32", **params)
        return _row_take(b, ids, index) if ids else index

    score = x
    if stochastic or ids:
        finite = b.map("lt", b.map("abs", x), b.const(float("inf")))
        if ids:
            finite = b.map("and", finite, b.map("ge", ids, b.const(0)))
        score = b.map("where", finite, x, b.const(-float("inf")))
        peak = b.reduce("max", score, keep=True)
        valid = b.map("gt", peak, b.const(-float("inf")))
    if stochastic:
        uniform = draws
        if active is not None:
            batch, rows = x.shape[:2]
            limit = b.view(active, (batch, 1)) if active.shape else active
            live = b.map("lt", b.one(O.Iota, (), (rows,), "int64"), limit)
            if mode != "top_p":
                live = b.view(live, live.shape + (1,))
            uniform = b.map("where", live, draws, b.const(0.5))
        peak = b.map("where", valid, peak, b.const(0.0))
        score = b.map("div", b.map("sub", score, peak), b.const(temperature))
        if mode == "top_p":
            width = x.shape[-1]
            if ids:
                # Stable score ordering with token ID as secondary key.
                _, order = b.top(b.map("neg", b.cast(ids, "f64")), width)
                score, ids = _row_take(b, score, order), _row_take(b, ids, order)
            score, order = b.top(score, width)
            ids = _row_take(b, ids, order) if ids else order
            cdf = b.one(O.AssociativeScan, (b.map("exp", score),), axis=-1, op="sum")
            total = b.reduce("max", cdf, keep=True)
            cut = b.map("ge", cdf, b.affine(total, a["top_p"]))
            mass = b.reduce("min", b.map("where", cut, cdf, b.const(float("inf"))), keep=True)
            score = b.map("ge", cdf, b.map("mul", b.view(uniform, mass.shape), mass))
        else:
            noise = b.map("log", b.map("neg", b.map("log", uniform)))
            score = b.map("sub", score, noise)
    if ids and (not stochastic or mode != "top_p"):
        tied = b.map("eq", score, b.reduce("max", score, keep=True) if stochastic else peak)
        score = b.map("where", tied, b.map("neg", b.cast(ids, "f64")), b.const(-float("inf")))
    operands = (score,)
    if draws:
        operands += (draws,)
        params.update(rng_source=draws.name, draw_kind="uniform", coupled=mode == "gumbel_coupled")
    index = b.one(O.SelectSample, operands, x.shape[:-1], "i32", mode="greedy", **params)
    result = _row_take(b, ids, index) if ids else index
    if stochastic or ids:
        result = b.map("where", b.view(valid, result.shape), result, b.const(-1, (), "i32"))
    return result


def _expand(b, o, xs, ws, reads, a, custom):
    kind = o.op
    x = xs[0] if xs else None
    shape = o.outputs[0].shape if o.outputs else ()
    if kind is K.EmbeddingLookup:
        y = b.gather(ws[0], x)
        return (b.quant(y, a["codec"]) if a["codec"] in _CODECS else b.cast(y, o.outputs[0].dtype),)
    if kind is K.RMSNorm:
        y = _rms(b, x, ws[0] if ws else None, a, xs[1] if len(xs) > 1 else None)
        return (y, b.reduce("max_abs_bits", y)) if len(o.outputs) == 2 else (y,)
    if kind is K.Linear:
        if a["rot128"]:
            x = _rotate128(b, x)
        width = ws[0].shape[-1]
        groups = x.shape[-1] // width
        matrices = tuple(w for w in ws if len(w.shape) == 2)
        if a["bias"] and len(ws) == 3 and len(ws[1].shape) == 1:
            matrices = ws[:1]
        if groups > 1:
            x = b.view(x, x.shape[:-1] + (groups, width))
        if a["codec"] == "w8a8":
            x = b.quant(x, "w8a8")
        if groups > 1 and shape[-1] == sum(a["segments"]) and groups == len(a["segments"]):
            w = b.view(ws[0], (groups, shape[-1] // groups, width))
            y = b.contract("...gi,goi->...go", (x, w), x.shape[:-1] + (w.shape[1],))
        else:
            y = b.linear(x, matrices[0] if len(matrices) == 1 else b.cat(matrices, 0))
        if a["bias"]:
            y = b.map("add", y, ws[len(matrices)])
        if a["softcap"]:
            y = b.map("softcap", y, cap=a["softcap"])
        return b.split(y, a["segments"]) if len(o.outputs) > 1 else (b.view(y, shape),)
    if kind is K.PositionalEncode:
        if a["mode"] == "rel_proj":
            d = ws[0].shape[-1]
            y = b.linear(b.view(x, x.shape[:-1] + (x.shape[-1] // d, d)), ws[0])
            y = b.view(y, shape)
        else:
            y = _rotary(b, x, xs[1], a)
        return (b.affine(y, a["q_scale"]) if a["q_scale"] != 1 else y,)
    if kind is K.CausalConv:
        return (_conv(b, xs, ws, a, reads[0] if reads else None),)
    if kind is K.KVQuantCommit:
        params = {"ring_cap": a["ring_cap"], "tree_path": a["tree_path"]}
        if a["codec"] == "fp8":
            return tuple(
                b.quant(b.affine(t, scale), "fp8", **params) for t, scale in zip(xs[:2], (16.0, 32.0))
            )
        return tuple(
            b.quant(t, a["codec"], **params) if a["codec"] in _CODECS else b.cast(t, a["codec"], **params)
            for t in xs[:2]
        )
    if kind is K.GQAAttention:
        return (_gqa(b, xs, a, reads[0] if reads else None),)
    if kind is K.CrossBlockMix:
        stack = b.view(b.cat(xs), shape[:-1] + (len(xs), shape[-1]))
        coeff = ws[0]
        if a["mode"] == "softmax_read":
            coeff = b.reduce("softmax", b.reduce("sum", b.map("mul", stack, coeff)))
        return (b.reduce("sum", b.map("mul", stack, b.view(coeff, coeff.shape + (1,))), -2),)
    if kind is K.GatedLowRankMix:
        low = b.cast(b.linear(x, ws[0]), "bf16")
        gate = _activation(b, (b.linear(low, ws[1]),), {"op": a["act"]})
        if a["residual_blend"]:
            return (b.map("add", x, b.map("mul", gate, b.map("sub", xs[1], x))),)
        return (b.map("mul", gate, xs[1]),)
    if kind is K.TopKRouter:
        prev_meta = b.meta
        router_attrs = make_params(dict(
            prev_meta.attrs,
            role="moe_router",
            compute_dtype="f32",
            accum_dtype="f32",
            logits_dtype="f32",
            score_dtype="f32",
            topk_dtype="f32",
        ))
        b.meta = replace(prev_meta, attrs=router_attrs)
        try:
            rx = x if x.dtype in ("f32", "fp32", "float32") else b.cast(x, "f32")
            if ws and len(ws[0].shape) == 2:
                rw = ws[0] if ws[0].dtype in ("f32", "fp32", "float32") else b.cast(ws[0], "f32")
                logits = b.linear(rx, rw, dtype="f32", out_dtype="f32", accum_dtype="f32")
            else:
                logits = rx
            if a["norm"] == "sigmoid_bias":
                logits = b.map("sigmoid", logits, dtype="f32", out_dtype="f32")
                rbias = ws[-1] if ws[-1].dtype in ("f32", "fp32", "float32") else b.cast(ws[-1], "f32")
                _, ids = b.top(b.map("add", logits, rbias, dtype="f32", out_dtype="f32"), a["K"],
                               dtype="f32", out_dtype="f32")
                offsets = b.one(O.Iota, (), (prod(shape[:-1]), 1), "int64", step=a["E"])
                indices = b.map("add", ids, b.view(offsets, shape[:-1] + (1,)))
                scores = b.gather(b.view(logits, (prod(logits.shape),)), indices)
                denom = b.affine(b.reduce("sum", scores, keep=True, dtype="f32", out_dtype="f32"),
                                 bias=1e-20, dtype="f32", out_dtype="f32")
                scores = b.map("div", scores, denom, dtype="f32", out_dtype="f32")
            else:
                scores, ids = b.top(logits, a["K"], dtype="f32", out_dtype="f32")
                scores = b.reduce("softmax", scores, dtype="f32", out_dtype="f32")
            return ids, b.affine(scores, a["scale"], dtype="f32", out_dtype="f32") if a["scale"] != 1 else scores
        finally:
            b.meta = prev_meta
    if kind is K.GroupedMoE:
        y = _moe(b, *xs[:3], *ws[:2], a)
        if a["fused_conv"]:
            y = _conv(
                b,
                (y, *xs[3:]),
                ws[2:],
                {
                    "taps": ws[2].shape[0],
                    "tree_mode": len(xs) >= 5,
                    "dynamic_taps": False,
                    "res": True,
                    "bias": len(ws) > 3,
                },
                reads[0] if reads else None,
            )
        return (y,)
    if kind is K.ElementwiseAct:
        if a["op"] == "mul" and max(t.shape[-1] for t in xs) < shape[-1]:
            u, v = xs
            return (
                b.view(
                    b.map("mul", b.view(u, u.shape + (1,)), b.view(v, v.shape[:-1] + (1, v.shape[-1]))), shape
                ),
            )
        return (_activation(b, xs, a),)
    if kind is K.RowReduce:
        fn = a["monoid"]
        if fn == "dot":
            z = b.map("mul", *xs)
            if len(shape) == len(x.shape):
                width = x.shape[-1] // shape[-1]
                return (b.affine(b.reduce("sum", b.view(z, shape + (width,))), width**-0.5),)
            return (b.reduce("sum", z),)
        return b.emit(
            O.Reduce,
            (x,),
            tuple(b.value(t.shape, t.dtype) for t in o.outputs),
            op=fn,
            keepdims=len(shape) == len(x.shape),
            meta=replace(b.meta, order_policy=o.order),
        )
    if kind is K.RecurrentCell:
        return (_cell(b, xs, ws, a, o.state_writes[0], reads[0]),)
    if kind is K.ShortlistGather:
        return _shortlist(b, x, ws[0], reads[0] if reads else None)
    if kind is K.StochasticSelect:
        draws = xs[-1] if o.inputs[-1] == "rng" else None
        ids = xs[1] if len(xs) > 1 and xs[1] is not draws else None
        return (_sample(b, x, ids, draws, a, b.env.get("active_M")),)
    if kind is K.DeferredCarrier:
        payload = b.one(O.View, (x,), shape)
        if len(o.outputs) > 1:
            panel = o.outputs[1].shape
            chunks = b.view(payload, panel + (prod(shape) // prod(panel),))
            return payload, b.reduce(a["partial_monoid"], chunks)
        return (payload,)
    if kind is K.JoinReduce:
        stack = xs[0] if len(xs) == 1 else b.cat(tuple(b.view(t, (1,) + shape) for t in xs), 0)
        return (b.reduce("sum", stack, 0),)
    if kind is K.RegionEpoch:
        sync = SyncMemAnnotation(scope=SyncScope.DEVICE, fence_before=True, fence_after=True)
        return (
            b.one(
                O.View,
                (x,),
                shape,
                meta=replace(b.meta, sync_mem=sync),
                epoch_mode=a["mode"],
                disjoint_effects=a["disjoint_effects"],
            ),
        )
    if kind is K.GatedDeltaNet:
        return _delta(b, xs, ws, a, reads[0])
    if kind is K.SparseIndexerAttention:
        return _sparse(b, xs, ws, a, reads)
    if kind is K.HyperConnection:
        c, d = a["C"], a["d"]
        wide = x.shape[:-1] + (c, d)
        if a["mode"] == "init":
            return (b.view(b.expand(b.view(x, x.shape[:-1] + (1, d)), wide), shape),)
        if a["mode"] == "inject":
            u = b.contract("...c,...d->...cd", (xs[2], xs[1]), wide)
            return (b.map("add", x, b.view(u, shape)),)
        low = b.map("silu", b.affine(b.linear(x, ws[0]), 1 / c))
        gate = b.map("sigmoid", b.linear(low, ws[1]))
        y = b.reduce("mean", b.view(b.map("mul", x, gate), wide), -2)
        if a["mode"] == "read":
            return y, b.affine(b.map("sigmoid", b.affine(b.linear(x, ws[2]), 1 / c)), 2.0)
        return (y,)
    if kind is K.CustomOp:
        fn = custom.get(a["op_type"])
        require(callable(fn), f"unregistered CustomOp {a['op_type']}")
        start = len(b.nodes)
        result = tuple(fn(b, o, xs, ws))
        produced = {k for n in b.nodes[start:] for k in n.outputs}
        require(
            produced and all(y.id in produced for y in result) and len({y.id for y in result}) == len(result),
            "CustomOp must emit fresh outputs",
        )
        require(
            all(
                n.op is not O.BoundaryContractOp and not n.effects and not n.regions for n in b.nodes[start:]
            ),
            "custom expansion must be pure",
        )
        return result
    raise VerificationError(f"missing lowering for {kind}")


def _slot(s):
    shape = s.shape
    if s.kind in ("kv_ring", "kv_linear"):
        shape = (shape[2], *shape[:2], *shape[3:])
    elif s.kind == "ring_fifo":
        shape = shape[::-1]
    return StateSlotDesc(
        s.name,
        shape,
        "fp8_e4m3fn" if s.dtype == "fp8" else s.dtype,
        s.alias_group,
        s.lifetime,
        s.lifetime != "prefix_immutable",
        shape[0] if s.commit_rule == "ring_wrap" else None,
    )


def _accepted_path(b, xs):
    """Match proposals to selected parent IDs, preferring the first matching child."""
    selected, tokens, parents, active, _ = xs
    batch, rows = selected.shape
    active = b.view(active, (batch, 1)) if active.shape else active
    col = b.one(O.Iota, (), (rows,), "int64")
    matches = b.map("eq", b.view(selected, (batch, rows, 1)), b.view(tokens, (batch, 1, rows)))
    children = b.map("eq", b.view(parents, (batch, 1, rows)), b.view(col, (rows, 1)))
    choices = b.map("where", b.map("and", children, matches), col, b.const(rows, (), "int64"))
    first = b.reduce("min", choices, keep=True)
    edges = b.map("eq", first, col)
    # Reflexive closure by repeated squaring, bounded by max_verify_m.
    reach = b.map("or", edges, b.const(np.eye(rows, dtype=bool), (rows, rows), "bool"))
    for _ in range((rows - 1).bit_length()):
        reach = b.one(O.IndexedContraction, (reach, reach), reach.shape, "f32")
    root = b.gather(reach, b.const(0, (), "int64"), 1)
    live = b.map("and", b.map("gt", root, b.const(0.0)), b.map("lt", col, active))
    # Sort live local offsets before the padding sentinel. The selected
    # rows retain their chronological order, including across sibling gaps.
    keys = b.map("where", live, col, b.const(rows, (), "int64"))
    path, _ = b.emit(
        O.TopK, (keys,), (b.value(keys.shape, "int64"), b.value(keys.shape, "int64")), k=rows, largest=False
    )
    valid = b.map("lt", path, b.const(rows))
    if batch > 1:
        path = b.map("add", path, b.one(O.Iota, (), (batch, 1), "int64", step=rows))
    result = b.gather(b.view(selected, (batch * rows,)), path, mask=(valid,), default_value=-1)
    return result, path, valid


def _remainder(b, x, size):
    """Floor modulo maps ring positions to [0, size). Callers mask invalid lanes separately."""
    dtype = "uint64" if x.dtype.startswith("u") else "int64"
    if x.dtype != dtype:
        x = b.cast(x, dtype)
    return b.map("mod", x, b.const(size, (), dtype))


def _history_window(b, depth, path, valid):
    """Map the final accepted suffix into each batch's [history, pending] stream."""
    if depth in b.windows:
        return b.windows[depth]
    batch, rows = path.shape
    if b.tree_root is not None:
        b.tree_root.pending_windows.add(depth)
        shape = (depth,) if batch == 1 else (batch, depth)
        indices = b.input(f"tree.window.{depth}", shape, "int64")
    else:
        if b.accepted_count is None:
            b.accepted_count = b.cast(b.reduce("sum", valid, keep=True), "int64")
        offsets = np.arange(batch)[:, None]
        history = b.const(offsets * (depth + rows) + np.arange(depth), (batch, depth), "int64")
        offset = b.const((offsets + 1) * depth, (batch, 1), "int64")
        order = b.cat((history, b.map("add", path, offset)))
        ids = b.map("add", history, b.accepted_count)
        indices = b.gather(b.view(order, (batch * (depth + rows),)), ids)
        if batch == 1:
            indices = b.view(indices, (depth,))
    b.windows[depth] = indices
    return indices


def _positions(b, position, capacity, cursor=None):
    """All visits using a ring domain publish at the same physical offsets."""
    key = capacity, cursor
    if key not in b.positions:
        rows = position.shape[1]
        if b.tree_root is not None and cursor is None and len(b.slots) > 1:
            root = b.tree_root
            if "position" not in root.env:
                root.env["position"] = root.input("position", position.shape, position.dtype)
            source = _positions(root, root.env["position"], capacity)
            name = root.tree_port(f"tree.positions.{capacity}", source)
            b.positions[key] = b.input(name, source.shape, source.dtype)
        elif capacity and cursor is None:
            b.positions[key] = _remainder(b, _positions(b, position, None), capacity)
        else:
            start = cursor or b.split(position, (1, rows - 1), 1)[0]
            indices = b.map("add", start, b.one(O.Iota, (), (rows,), "int64"))
            b.positions[key] = _remainder(b, indices, capacity) if capacity else indices
    return b.positions[key]


def _publish(b, binding, values, old, path, valid):
    """Stage a functional update, then consume both owners exactly once."""
    name = binding.slot
    slot = b.slots[name]
    shape = slot.shape
    vals = [values[key] for key in binding.values]
    batch, rows = path.shape
    if old is None:
        old = b.state(name)

    def chosen(x):
        if x.id not in b.selected:
            flat = b.view(x, (batch * rows, *x.shape[2:]))
            b.selected[x.id] = b.gather(flat, path, mask=(valid,))
        return b.selected[x.id]

    def count():
        if b.accepted_count is None:
            b.accepted_count = b.cast(b.reduce("sum", valid, keep=True), "int64")
        return b.accepted_count

    def append(x, positions, time_major, mask=valid):
        cap = shape[0 if time_major else 1]
        if batch == 1:
            index = positions
        elif time_major:
            index = b.map(
                "add",
                b.map("mul", positions, b.const(batch, (), "int64")),
                b.one(O.Iota, (), (batch, 1), "int64"),
            )
        else:
            index = b.map("add", positions, b.one(O.Iota, (), (batch, 1), "int64", step=cap))
        flat = (batch * cap, *shape[2:])
        y = b.scatter(x, index, flat, base=b.view(old, flat), mask=(mask,), collision_policy="last_wins")
        return b.view(y, shape)

    if binding.rule == "tree_path_prefix":
        # All histories of the same depth use one window into [old, pending].
        # Path indices are already batch-global in the pending tensor.
        depth = shape[1]
        window = _history_window(b, depth, path, valid)
        stream = b.cat((old, vals[0]), 1)
        if batch == 1:
            new = b.gather(stream, window, 1)
        else:
            new = b.gather(b.view(stream, (batch * stream.shape[1], *shape[2:])), window)
    elif binding.rule == "delta_rank1_prefix":
        batch, h, dv, dk = shape
        journal = chosen(vals[0])
        k = journal.shape[-1] - h * (dv + 1)
        key, update, gamma = b.split(journal, (k, h * dv, h))
        key = b.gather(
            b.view(key, (batch, rows, k // dk, dk)), b.const(np.arange(h) * (k // dk) // h, (h,), "int64"), 2
        )
        delta = b.contract(
            "bthv,bthk->bthvk", (b.view(update, (batch, rows, h, dv)), key), (batch, rows, h, dv, dk)
        )
        gamma = b.map("where", b.view(valid, (batch, rows, 1)), gamma, b.const(1.0))
        seq = b.one(
            O.AssociativeScan,
            (b.view(gamma, (batch, rows, h, 1, 1)), delta, old),
            delta.shape,
            op="affine",
            axis=1,
        )
        new = b.gather(seq, b.const(rows - 1, (), "int64"), 1)
    elif not vals:
        new = b.map("add", old, count())
        if binding.rule == "overwrite":
            cap = next((s.shape[0] for s in b.slots.values() if s.ring_cap and len(s.shape) == 2), None)
            if cap:
                new = _remainder(b, new, cap)
    elif binding.rule == "overwrite":
        # The path is sorted, so the largest live ID is the last accepted row.
        index = b.cast(b.reduce("max", b.map("where", valid, path, b.const(-1, (), "int64"))), "int64")
        active = b.map("ge", index, b.const(0))
        last = b.gather(b.view(vals[0], (batch * rows, *shape[1:])), index, mask=(active,))
        new = b.map("where", b.view(active, (batch,) + (1,) * (len(shape) - 1)), last, old)
    else:
        cursor = b.history.get("cursor") if len(vals) == 1 and slot.ring_cap else None
        positions = _positions(b, values["position"], slot.ring_cap, cursor)
        if len(vals) == 2:
            packed = b.staged_kv.get((vals[0].id, vals[1].id))
            if packed is not None:
                pending = b.gather(b.view(packed, (rows, *shape[2:])), path, mask=(valid,))
            else:
                chunks = tuple(b.view(t, (batch, rows, prod(shape[3:]))) for t in vals)
                pending = chosen(b.view(b.cat(chunks), (batch, rows, *shape[2:])))
            new = append(pending, positions, True)
        else:
            data = chosen(vals[0])
            if slot.ring_cap:
                data = b.map("add", data, b.const(1, (), "int64"))
            if binding.rule.startswith("index_"):
                size = next(dict(o.attrs)["block_size"] for o in b.spec.ops if o.op_id == binding.producer)
                if binding.rule == "index_complete_prefix":
                    mask = b.map("and", valid, b.map("eq", _remainder(b, positions, size), b.const(size - 1)))
                    ids = b.map("floordiv", positions, b.const(size, (), positions.dtype))
                else:
                    ids = _remainder(b, positions, size)
                    mask = b.map("and", valid, b.map("lt", ids, b.const(size - 1)))
                new = append(data, ids, False, mask)
            else:
                new = append(data, positions, bool(slot.ring_cap))
    b.state(name, new, phase="staged_journal", rule="staged_journal", source_rule=binding.rule)
    b.state(name, rule="commit_journal")


def _external(o, i, spec, weights):
    name = o.inputs[i]
    rows = (spec.max_batch, spec.max_verify_m)
    if name == "active_M":
        return ((rows[0],) if rows[0] > 1 else ()), "int64"
    if name in ("tokens", "position", "ancestors", "path", "cursor"):
        return (rows if name in ("tokens", "position", "ancestors") else ()), "int64"
    a = dict(o.attrs)
    shape = o.outputs[0].shape
    if o.op is K.CustomOp and a["op_type"] == "GatedConvGLU" and len(o.inputs) == 1:
        return shape[:-1] + (2 * shape[-1],), "f32"
    if o.op is K.Linear:
        return shape[:-1] + (
            weights[o.weights[0]].shape[-1] * shape[-1] // sum(a["segments"])
            if len(o.outputs) == 1
            else weights[o.weights[0]].shape[-1],
        ), "f32"
    if o.op is K.GatedDeltaNet:
        return rows + ((2 * a["H_k"] * a["D_k"] + a["H_v"] * a["D_v"]) if i == 0 else a["H_v"],), "f32"
    if o.op is K.HyperConnection:
        return rows + (
            (a["d"] if a["mode"] == "init" or i == 1 else a["C"] if i == 2 else a["C"] * a["d"]),
        ), "f32"
    if o.op is K.GQAAttention and i in (1, 2):
        return rows + (a["KV"] * a["HD"],), "f32"
    if o.op is K.RowReduce:
        return rows + (spec.d_model,), "f32"
    if o.op is K.SparseIndexerAttention:
        d = a["HD"]
        sizes = (
            a["H"] * d * (1 + a["o_gate"]),
            a["KV"] * d,
            a["KV"] * d,
            a["index_heads"] * a["index_dim"],
            a["index_dim"],
        )
        return rows + (sizes[i],), "f32"
    if o.op is K.StochasticSelect:
        return rows + (spec.vocab,), "f32"
    if o.op is K.ElementwiseAct and a["op"] == "swiglu" and len(o.inputs) == 1:
        return shape[:-1] + (2 * shape[-1],), "f32"
    return (o.outputs[i].shape if o.op is K.KVQuantCommit else shape), "f32"


class _Scope(_Builder):
    def __init__(self, spec, slots, weights, types, custom):
        super().__init__(slots)
        self.spec, self.weights, self.types, self.custom = spec, weights, types, custom
        self.env, self.history, self.spans = {}, {}, []
        self.weight_ids = []
        self.accepted_count = None
        self.positions = {}
        self.windows = {}
        self.tree_ports = {}
        self.pending_windows = set()
        self.selected = {}

    def tree_port(self, name, t):
        self.tree_ports[name] = t.id
        self.values[t.id] = replace(t, name=name)
        return name

    def lower(self, ops, vid, commits=()):
        for o in ops:
            a = normalize_op_attrs(o.op, o.attrs, self.spec.schema_version)
            attrs = o.attrs if len(o.attrs) == len(a) else tuple(sorted(a.items()))
            self.meta = CoreMeta(o.op_id, o.op.value, vid)
            start = len(self.nodes)
            xs, ws = [], []
            names = o.inputs[:5] if o.op is K.TreeVerifyCommit else o.inputs
            for i, key in enumerate(names):
                if key not in self.env:
                    t = self.types.get(key)
                    shape, dtype = (t.shape, t.dtype) if t else _external(o, i, self.spec, self.weights)
                    if key == "rng":
                        if "active_M" not in self.env and any(
                            "active_M" in op.inputs for op in self.spec.ops
                        ):
                            batch = self.spec.max_batch
                            self.env["active_M"] = self.input(
                                "active_M", (batch,) if batch > 1 else (), "int64"
                            )
                        draws = xs[0].shape if a["mode"] != "top_p" else xs[0].shape[:-1]
                        self.env[key] = self.input(key, draws, "f64", "discrete")
                    else:
                        self.env[key] = self.input(key, shape, dtype)
                xs.append(self.env[key])
            if o.op is K.TopKRouter:
                for key in o.weights:
                    w = self.weights[key]
                    if w.codec in _CODECS or w.codec.lower() not in (
                        "f32", "fp32", "float32", "bf16", "bfloat16"
                    ):
                        raise ValueError(
                            f"MoE router weight {key!r} forbids quantized/non-canonical codec "
                            f"{w.codec!r}; expected 'f32' (or opt-in 'bf16')"
                        )
                if len(o.outputs) >= 2 and o.outputs[1].dtype.lower() not in ("f32", "fp32", "float32"):
                    raise ValueError(
                        f"MoE router score output {o.outputs[1].name!r} requires f32, "
                        f"got {o.outputs[1].dtype!r}"
                    )
            for key in o.weights:
                w = self.weights[key]
                if key not in self.env:
                    self.env[key] = self.input(key, w.shape, "f32" if w.codec in _CODECS else w.codec)
                    self.weight_ids.append((self.env[key].id, key))
                t = self.env[key]
                ws.append(t if o.op is K.EmbeddingLookup else self.quant(t, w.codec, w.group_size))
            reads = tuple(
                self.history[key] if key in self.history and key not in self.slots else self.state(key)
                for key in o.state_reads
            )
            self.history.update(zip(o.state_reads, reads))
            if o.op is K.TreeVerifyCommit:
                result, path, valid = _accepted_path(self, xs)
                ys = (result,)
                self.commit_ports = (path.id, valid.id)
                for depth in sorted(self.pending_windows):
                    window = _history_window(self, depth, path, valid)
                    self.tree_port(f"tree.window.{depth}", window)
                for binding in commits:
                    _publish(self, binding, self.env, self.history.get(binding.slot), path, valid)
            else:
                ys = _expand(self, o, xs, ws, reads, a, self.custom)
            require(len(ys) == len(o.outputs), f"output arity for {o.op_id}")
            for t, y in zip(o.outputs, ys):
                require(y.shape == t.shape, f"output shape for {o.op_id}: {y.shape} != {t.shape}")
                if (
                    t.dtype in ("bf16", "bfloat16")
                    and o.op is not K.KVQuantCommit
                    and (o.op is not K.GroupedMoE or a["fused_conv"])
                    and (o.op is not K.EmbeddingLookup or self.nodes[-1].op is not O.Cast)
                ):
                    last = self.nodes[-1]
                    if last.op is O.IndexedContraction and last.outputs == (y.id,):
                        # The contraction primitive supports a single final
                        # cast, so this cannot move rounding across an add.
                        self.nodes[-1] = replace(
                            last,
                            params=make_params(dict(last.params, out_dtype=t.dtype)),
                            meta=replace(last.meta, rounding_fence=True),
                        )
                    else:
                        y = self.cast(y, t.dtype)
                y = replace(y, name=t.name, dtype=t.dtype)
                self.env[t.name] = self.values[y.id] = y
            if o.state_writes and o.op not in (K.RecurrentCell, K.TreeVerifyCommit):
                for key, y in zip(o.state_writes, ys, strict=True):
                    self.state(key, y)
            self.spans.append(
                (
                    o.op_id,
                    o.op.value,
                    vid,
                    start,
                    len(self.nodes),
                    o.attrs,
                    attrs,
                    o.weights,
                    tuple(t.name for t in o.outputs),
                    o.inputs,
                    o.state_reads,
                    o.state_writes,
                    o.order.value,
                )
            )


_SPAN_FIELDS = (
    "op_id",
    "op_kind",
    "visit_id",
    "node_start",
    "node_stop",
    "raw_attrs",
    "attrs",
    "weight_ids",
    "output_ids",
    "input_ids",
    "state_reads",
    "state_writes",
    "order",
)


def recover_source_ops(graph: CoreGraph) -> tuple[dict, ...]:
    """Recover every logical call, including instance-local names and legacy attributes."""
    annotations = dict(graph.annotations)
    before, scopes, after = annotations["op_spans"]
    rows = [dict(zip(_SPAN_FIELDS, row)) for row in before]
    if graph.visit_templates:
        for instance in graph.visit_templates.instances:
            bindings = dict(instance.bindings)
            stages = [(instance.template_id, bindings["ports"])]
            if "before" in bindings:
                stages = [*bindings["before"], *stages, *bindings["after"]]
            for tid, actual in stages:
                template = graph.visit_templates.templates[tid]
                # Names are verified plain identifiers, so this column is lossless.
                formal = dict(template.body.annotations)["ports"]
                env = dict(zip(formal.split(), actual.split(), strict=True))
                if tid == instance.template_id:
                    env.update(instance.slot_bindings)
                for span in scopes[tid]:
                    row = dict(zip(_SPAN_FIELDS, span))
                    row.update(visit_id=instance.visit_id, template_id=tid, op_id=env[row["op_id"]])
                    for key in ("weight_ids", "output_ids", "input_ids", "state_reads", "state_writes"):
                        row[key] = tuple(env.get(name, name) for name in row[key])
                    rows.append(row)
    rows.extend(dict(zip(_SPAN_FIELDS, row)) for row in after)
    attr_table = annotations["op_attributes"]
    for row in rows:
        row["raw_attrs"] = attr_table[row["raw_attrs"]]
        row["attrs"] = attr_table[row["attrs"]]
    return tuple(rows)


def recover_commit_bindings(graph: CoreGraph, *, stored=False) -> tuple[tuple, ...]:
    """Decode slot, rule, values, producer, position domain and parent domain."""
    a = dict(graph.annotations)
    names = a["commit_names"].split()
    slots = a["state_slot_names"]
    result = []
    for index, kind, producer, *values in a[
        "stored_commit_bindings" if stored else "effective_commit_bindings"
    ]:
        rule, position, parent = a["commit_domains"][kind]
        result.append(
            (slots[index], rule, tuple(names[i] for i in values), names[producer], position, parent)
        )
    return tuple(result)


def recover_weight_packs(graph: CoreGraph) -> tuple[tuple, ...]:
    """Pack lengths partition the physical names with tied aliases reinserted."""
    a = dict(graph.annotations)
    names = [name for name, _ in a["weight_bytes_by_name"]]
    for pos, (name, _) in zip(a["tie_positions"], a["weight_ties"], strict=True):
        names.insert(pos, name)
    result = []
    start = 0
    for pid, scope, layout, count in a["weight_packs"]:
        result.append((pid, scope, layout, tuple(names[start : start + count])))
        start += count
    return tuple(result)


def lower_from_spec(
    spec: ModelSpec,
    *,
    registry=None,
    policy=None,
    custom_op_lowerers=None,
    verify: bool = False,
    use_templates: bool = True,
) -> CoreGraph:
    """Compile a verified logical program, retaining both stored and derived bindings.

    Instance parameters bind a column of SSA names and, for heterogeneous
    visits, ordered before/after lists of (pure template id, name column).
    Execute the stateful template up to commit_start between these lists.
    The top-level commit_ports supply the accepted path and validity mask
    used by its delayed suffix. Tree-dependent kernels take checked row
    positions and visibility as arguments. Shared tree_ports supply lag
    indices before compute and history windows after path selection.
    """
    effective = derive_commit_bindings(spec, registry=registry, policy=policy)
    bindings = {t.slot: t for t in effective}
    physical, sizes = compute_spec_physical_bytes(spec)
    weights = {w.name: w for p in spec.weight_packs for w in p.weights}
    slots = {s.name: _slot(s) for s in spec.state_slots}
    ops = spec.ops
    types = {t.name: t for o in ops for t in o.outputs}
    custom = dict(custom_op_lowerers or {})
    if registry is not None:
        for o in ops:
            if o.op is K.CustomOp:
                name = dict(o.attrs)["op_type"]
                custom.setdefault(name, registry.get_custom_op(name).emitters.get("core_ir"))
    root = _Scope(spec, slots.values(), weights, types, custom)
    # All owners crossing a region must already be present at its entry.
    if any(o.op is K.RecurrentCell for o in ops):
        external = {k for v in spec.visits for k in v.state_reads} if use_templates else set()
        for o in ops:
            for key in o.state_reads + o.state_writes:
                if key in external:
                    continue
                s = slots[key]
                root.owner(key, "readonly_snap" if s.lifetime == "prefix_immutable" else "committed")
                if key in bindings:
                    root.owner(key, "staged_journal")
    root.lower(spec.pre_ops, None)
    root.meta = CoreMeta("tree", "TreeTopology")
    families, templates, instances, scopes = {}, [], [], []
    handled = set()
    layouts = {
        w.name: (
            w.shape,
            w.codec,
            w.group_size,
            w.scale_dtype,
            w.repack_role,
            w.alias_group,
            w.placement,
            w.read_only,
        )
        for w in weights.values()
    }

    layout_ids = {}
    layout_index = {k: layout_ids.setdefault(layout, len(layout_ids)) for k, layout in layouts.items()}
    slot_keys = {name: (s.shape, s.dtype, s.alias_group, s.lifetime, s.ring_cap) for name, s in slots.items()}
    def _typed_key(attrs):
        try:
            return _marshal_dumps(attrs, 2)
        except (ValueError, TypeError, OverflowError):
            def _tag(v):
                if type(v) is float:
                    return ("f", v.hex())
                if type(v) is tuple:
                    return ("t", *map(_tag, v))
                return (type(v), v)
            return _tag(attrs)

    span_attrs = {}
    span_attr_list = []

    def _intern_attr(attr):
        key = _typed_key(attr)
        idx = span_attrs.get(key)
        if idx is None:
            idx = len(span_attr_list)
            span_attrs[key] = idx
            span_attr_list.append(attr)
        return idx

    def compact(spans):
        return tuple(
            (
                *row[:5],
                _intern_attr(row[5]),
                _intern_attr(row[6]),
                *row[7:],
            )
            for row in spans
        )

    def intern(v, operations, keys, staged=False, exports=(), borrowed=()):
        local = tuple(bindings[k] for k in keys if k in bindings)
        handled.update(t.slot for t in local)
        # Number uses and definitions in the same local namespace. Port
        # names are relocated by each instance, including shared parameters.
        ports, signature, params = {}, [], []
        add = ports.setdefault
        sig_append = signature.append
        sig_extend = signature.extend
        for o in operations:
            sig_extend((id(o.op), id(o.order), _typed_key(o.attrs), len(o.inputs)))
            for k in o.inputs:
                if k not in ports:
                    if k in types:
                        src = types[k]
                        sig_append((src.shape, src.dtype))
                    else:
                        sig_append(k)
                sig_append(add(k, len(ports)))
            sig_append(len(o.outputs))
            for t in o.outputs:
                sig_extend((add(t.name, len(ports)), t.shape, t.dtype, t.layout, t.strides, t.space))
            sig_append(add(o.op_id, len(ports)))
            if o.weights:
                params.extend(o.weights)
                sig_append(len(o.weights))
                for k in o.weights:
                    sig_extend((add(k, len(ports)), layout_index[k]))
            else:
                sig_append(0)
            if o.state_reads or o.state_writes:
                reads = keys or borrowed
                sig_extend(
                    (tuple(reads.index(r) for r in o.state_reads),
                     tuple(keys.index(w) for w in o.state_writes))
                )
        for name in borrowed:
            signature.extend((add(name, len(ports)), slots[name].shape, slots[name].dtype))
        own_reads = {name for o in operations for name in o.state_reads}
        borrowed_later = tuple(name for name in keys if name not in own_reads and name in bindings)
        for name in borrowed_later:
            for k in bindings[name].values:
                signature.extend((add(k, len(ports)), types[k].shape, types[k].dtype))
        key = (
            staged,
            tuple(ports[k] for k in exports),
            tuple(signature),
            tuple(map(slot_keys.__getitem__, keys)),
            tuple((t.rule, tuple(ports.get(k) for k in t.values)) for t in local),
            tuple(tuple(map(ports.get, epoch)) for epoch in v.sibling_epochs),
        )
        tid = families.setdefault(key, len(families))
        column = " ".join(ports)
        if tid == len(templates):
            body = _Scope(spec, (slots[k] for k in keys), weights, types, custom)
            body.tree_root = root
            for k in borrowed:
                body.history[k] = body.input(k, slots[k].shape, slots[k].dtype)
            body.lower(operations, v.visit_id)
            # Export immutable history to pure suffixes. Their pending
            # tensors return as ports of the delayed commit section.
            snapshots = []
            for name in borrowed_later:
                body.meta = CoreMeta(name, "StateRead", v.visit_id)
                history = body.history[name] = body.state(name)
                body.values[history.id] = replace(history, name=name)
                snapshots.append(history)
                for k in bindings[name].values:
                    if k not in body.env:
                        body.env[k] = body.input(k, types[k].shape, types[k].dtype)
            end = len(body.nodes)
            if local:
                body.meta = CoreMeta(spec.post_ops[-1].op_id, K.TreeVerifyCommit.value)
                domain = (spec.max_batch, spec.max_verify_m)
                path = body.input("path", domain, "int64")
                valid = body.input("path_valid", domain, "bool")
                for t in local:
                    _publish(body, t, body.env, body.history.get(t.slot), path, valid)
            outputs = tuple(body.env[k] for k in exports)
            if not exports and operations:
                outputs = tuple(body.env[t.name] for t in operations[-1].outputs)
            g = body.graph(
                outputs + tuple(snapshots),
                (("ports", column), ("commit_start", end), ("weight_ids", tuple(body.weight_ids))),
            )
            formals = ("ports", "before", "after") if staged else ("ports",)
            templates.append(
                VisitTemplate(
                    tid,
                    graph_digest(g),
                    g,
                    formals,
                    keys,
                    tuple(t.alias_key for t in g.tokens_in),
                    tuple(t.alias_key for t in g.tokens_out),
                )
            )
            scopes.append(compact(body.spans))
        return tid, column, tuple(params)

    for v in spec.visits:
        if not use_templates:
            root.lower(v.ops, v.visit_id)
            continue
        keys = tuple(dict.fromkeys(v.state_reads + v.state_writes))
        # Varying history fan-in and optional low-rank blending otherwise
        # duplicate the entire decoder. Pass the independently verified pure
        # prefix as a template parameter. Its last result feeds the trunk.
        cut = 0
        if len(v.ops) > 2 and v.ops[0].op is K.CrossBlockMix and not v.sibling_epochs:
            cut = 2 if v.ops[1].op is K.GatedLowRankMix else 1
            if any(o.state_reads or o.state_writes for o in v.ops[:cut]):
                cut = 0
        if not cut:
            tid, column, params = intern(v, v.ops, keys)
            args = (("ports", column),)
        else:
            # Keep all aliases and publications in one verified stateful
            # region. Pure regions are called in order by their bound IDs.
            first, last = cut, len(v.ops)
            if len(keys) == 1 and keys[0] in bindings:
                local = bindings[keys[0]]
                effects = [
                    i
                    for i, o in enumerate(v.ops)
                    if o.state_reads or o.state_writes or o.op_id == local.producer
                ]
                first, last = min(effects), max(effects) + 1
            # Separate codec-specific expert computation from attention
            # storage choices. Snapshot reads may be hoisted only across
            # pure operations, with publication deferred to TreeVerifyCommit.
            tail = (v.ops[last:],)
            if len(keys) > 1 and not v.state_writes and all(k in bindings for k in keys):
                attn = next((i for i, o in enumerate(v.ops) if o.op is K.GQAAttention), None)
                moe = next((i for i, o in enumerate(v.ops) if o.op is K.GroupedMoE), None)
                if attn is not None and moe is not None and cut < attn < moe:
                    last = attn + 1
                    tail = (v.ops[last:moe], v.ops[moe : moe + 1], v.ops[moe + 1 :])
            stages = (v.ops[:cut], v.ops[cut:first], v.ops[first:last], *tail)
            before, after, params = [], [], ()
            # Publication runs after all suffix stages. Treat its operands
            # as uses even when the only compute consumer is stage-local.
            publication = {k for name in keys if name in bindings for k in bindings[name].values}
            uses = set()
            exports_by_stage = {}
            for index in range(len(stages) - 1, -1, -1):
                stage = stages[index]
                exports_by_stage[index] = tuple(
                    t.name
                    for o in stage
                    for t in o.outputs
                    if t.name in uses or index != 2 and t.name in publication
                )
                uses.update(k for o in stage for k in o.inputs)
            for index, stage in enumerate(stages):
                if not stage:
                    continue
                exports = exports_by_stage[index]
                borrowed = tuple(dict.fromkeys(k for o in stage for k in o.state_reads)) if index > 2 else ()
                sid, names, arguments = intern(
                    v, stage, keys if index == 2 else (), index == 2, exports, borrowed
                )
                params += arguments
                if index == 2:
                    tid, column = sid, names
                else:
                    (before if index < 2 else after).append((sid, names))
            args = (("ports", column), ("before", tuple(before)), ("after", tuple(after)))
        instances.append(
            VisitInstance(v.visit_id, tid, args, tuple(zip(templates[tid].state_slot_params, keys)), params)
        )
    pre = tuple(root.spans)
    root.spans.clear()
    root.lower(spec.post_ops, None, tuple(t for t in effective if t.slot not in handled))
    table = VisitTemplateTable(len(instances), tuple(templates), tuple(instances)) if instances else None
    contract = type(spec.contract).__name__
    slot_ids = {name: i for i, name in enumerate(slots)}
    domains, names = {}, {}

    def encode_binding(t):
        domain = t.rule, t.position_domain, t.parent_domain
        return (
            slot_ids[t.slot],
            domains.setdefault(domain, len(domains)),
            names.setdefault(t.producer, len(names)),
            *(names.setdefault(k, len(names)) for k in t.values),
        )

    effective_records = tuple(map(encode_binding, effective))
    stored = (
        effective_records
        if spec.commit_bindings == effective
        else tuple(map(encode_binding, spec.commit_bindings))
    )
    packs = tuple((p.pack_id, p.scope, p.layout_tag, len(p.weights)) for p in spec.weight_packs)
    annotations = {
        "spec_name": spec.name,
        "schema_version": spec.schema_version,
        "contract_kind": contract,
        "source_op_count": len(ops),
        "visit_count": len(spec.visits),
        "physical_weight_bytes": physical,
        "weight_bytes_by_name": tuple(sizes.items()),
        "stored_commit_binding_count": len(stored),
        "effective_commit_binding_count": len(effective),
        "stored_commit_bindings": stored,
        "effective_commit_bindings": effective_records,
        "commit_names": " ".join(names),
        "commit_domains": tuple(domains),
        "tie_positions": tuple(i for i, w in enumerate(weights.values()) if w.tied_to is not None),
        "weight_packs": packs,
        "weight_layouts": tuple(layout_ids),
        "weight_layout_ids": tuple(layout_index.values()),
        "visit_packs": tuple((v.visit_id, v.shared_pack_id, v.visit_pack_id) for v in spec.visits),
        "weight_ties": tuple((k, w.tied_to) for k, w in weights.items() if w.tied_to is not None),
        "state_slot_names": tuple(slots),
        "op_spans": (compact(pre), tuple(scopes), compact(root.spans)),
        "op_attributes": tuple(span_attr_list),
        "codec_summary": tuple(sorted(Counter(w.codec for w in weights.values()).items())),
        "prefix_invariant": tuple(vars(spec.contract).items()),
        "weight_ids": tuple(root.weight_ids),
        "commit_ports": getattr(root, "commit_ports", ()),
        "tree_ports": tuple(root.tree_ports.items()),
        "sibling_epochs": tuple((v.visit_id, v.sibling_epochs) for v in spec.visits if v.sibling_epochs),
        "model_bounds": (
            spec.vocab,
            spec.d_model,
            spec.max_batch,
            spec.max_len,
            spec.max_verify_m,
            spec.eos_token_id,
        ),
    }
    outputs = ()
    if ops:
        for t in ops[-1].outputs:
            if t.name not in root.env:
                root.env[t.name] = root.input(t.name, t.shape, t.dtype)
            outputs += (root.env[t.name],)
    graph = root.graph(outputs, tuple(annotations.items()), table)
    if verify:
        verify_graph(graph)
    return graph
