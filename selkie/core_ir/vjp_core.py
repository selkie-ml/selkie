"""Reverse-mode CoreIR construction. The serialized program contains only SSA.

Standalone backward inputs are the original arguments followed by a seed of
the selected output's shape. State snapshots, when needed, are explicit inputs
before the seed. Uninstantiated visits use residual ports instead of duplicating
their forward bodies. No backward node executes a state write.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from enum import Enum
from hashlib import sha256
from math import pi, prod, sqrt
from string import ascii_letters
from typing import Literal

from selkie.contracts import OrderPolicy, VerificationError, require
from selkie.ir import DTYPE_BYTES

from . import ir, sym
from .ir import CoreGraph, VisitTemplate, VisitTemplateTable, graph_digest, param_dict
from .ir import CoreOp as O
from .lower_from_spec import _broadcast, _Builder
from .sym import D, sym_mul, sym_prod, sym_sub
from .verify import VerificationReport, verify_graph


@dataclass(frozen=True, slots=True)
class Save:
    save_id: str
    value_id: int
    producer_id: int
    consumer_ids: tuple[int, ...]
    shape: tuple[D, ...]
    dtype: str
    nbytes: D
    residual_kind: str
    alias_group: str
    protected: bool
    replay_inputs: tuple[int, ...]
    recompute_flops: int = 0
    recompute_cone: tuple[int, ...] = ()
    bound_name: str = ""
    scope: str = ""


SaveAction = Literal["KEEP", "REMAT_ONCE_TRANSIENT", "REVOLVE_DROP", "OFFLOAD_STAGED"]


@dataclass(frozen=True, slots=True)
class VJP:
    backward: CoreGraph
    saves: tuple[Save, ...]
    grad_accum_map: tuple[tuple[str, tuple[str, ...]], ...]
    graph_fingerprint: str
    fwd_digest: str
    detached_inputs: tuple[int, ...] = ()
    tied_grad_roots: tuple[tuple[str, int], ...] = ()
    # (visit, template, formal, actual, root, ordinal). Ordinal zero binds
    # a zero tensor, later ordinals bind the previous dw for that root.
    accumulator_routes: tuple[tuple[int, int, str, str, str, int], ...] = ()
    # Each entry records the graph inputs and the pure producer signatures.
    replay_domains: tuple = ()


@dataclass(frozen=True, slots=True)
class VerifiedForward:
    """Bind the verifier result to this immutable graph, without a global cache."""

    graph: CoreGraph
    report: VerificationReport = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "report", verify_graph(self.graph))


def _float(t):
    return t.detached == "none" and t.dtype.startswith(("f", "bf", "double"))


def _axes(axis, rank):
    if axis is None:
        return tuple(range(rank))
    return tuple(i % rank for i in ((axis,) if isinstance(axis, int) else axis))


def _sum_to(b, x, shape):
    if x.shape == shape:
        return x
    extra = len(x.shape) - len(shape)
    axes = tuple(i for i, n in enumerate(x.shape) if i < extra or shape[i - extra] == 1 and n != 1)
    if axes and not extra:
        return b.reduce("sum", x, axes, True)
    return b.view(b.reduce("sum", x, axes) if axes else x, shape)


def _equation(p, xs):
    if "equation" in p:
        src, arrow, dst = p["equation"].replace(" ", "").partition("->")
        terms = src.split(",")
        if not arrow:
            dst = ("..." if "..." in src else "") + "".join(
                sorted(c for c, n in Counter(src).items() if c.isalpha() and n == 1)
            )
        return terms, dst
    left, right = (len(x.shape) for x in xs)
    if "lhs_axes" in p:
        a, c = _axes(p["lhs_axes"], left), _axes(p["rhs_axes"], right)
        lhs, rhs = ascii_letters[:left], list(ascii_letters[left : left + right])
        for i, j in zip(a, c):
            rhs[j] = lhs[i]
        dst = "".join(k for i, k in enumerate(lhs) if i not in a)
        return [lhs, "".join(rhs)], dst + "".join(k for i, k in enumerate(rhs) if i not in c)
    return ["...ik" if left > 1 else "k", "...kj" if right > 1 else "k"], (
        "..." + ("i" if left > 1 else "") + ("j" if right > 1 else "")
    )


def _contract_grads(b, p, xs, dy, active):
    terms, out = _equation(p, xs)
    if p.get("equation") == "...i,oi->...o":
        # Contract all row axes for dW directly. Materializing an outer
        # product per token can be much larger than the weight matrix.
        x, w = xs
        if x.id in active:
            yield 0, b.contract("...o,oi->...i", (dy, w), x.shape)
        if w.id in active:
            axes = tuple(range(len(x.shape) - 1))
            yield 1, b.one(O.IndexedContraction, (dy, x), w.shape, lhs_axes=axes, rhs_axes=axes)
        return
    for i, (term, x) in enumerate(zip(terms, xs)):
        if x.id not in active:
            continue
        labels = [out] + terms[:i] + terms[i + 1 :]
        args = [dy] + xs[:i] + xs[i + 1 :]
        # A reduced index unique to this input needs a vector of ones.
        # A repeated index needs a Kronecker delta in its adjoint.
        seen = set()
        dst = ""
        for j, c in enumerate(term):
            if c == ".":
                dst += c
                continue
            n = x.shape[j if "..." not in term[:j] else j - len(term)]
            if c in seen:
                fresh = next(k for k in ascii_letters if k not in "".join(terms + labels))
                row = b.one(O.Iota, (), (n, 1), "int64")
                col = b.one(O.Iota, (), (1, n), "int64", axis=1)
                args.append(b.map("eq", row, col))
                labels.append(c + fresh)
                c = fresh
            elif not any(c in t for t in labels):
                labels.append(c)
                args.append(b.const(1.0, (n,)))
            seen.add(c)
            dst += c
        # Preserve any broadcast batch through einsum, then sum its adjoint.
        batch = ()
        for label, arg in zip(labels, args):
            if "..." in label:
                start = label.index("...")
                dims = arg.shape[start : start + len(arg.shape) - len(label) + 3]
                batch = _broadcast(batch, dims)
        shape = x.shape
        if "..." in dst:
            at = dst.index("...")
            rank = len(shape) - len(dst) + 3
            if rank > len(batch):
                batch = (1,) * (rank - len(batch)) + batch
                args.append(b.const(1.0, shape[at : at + rank]))
                labels.append("...")
                batch = shape[at : at + rank]
            shape = shape[:at] + batch + shape[at + rank :]
        elif batch:
            dst = "..." + dst
            shape = batch + shape
        yield i, b.contract(",".join(labels) + "->" + dst, args, shape)


def _activation_prime(b, x, fn):
    m = b.map
    if fn == "silu":
        s = m("sigmoid", x)
        return m("mul", s, b.affine(m("mul", x, b.affine(s, -1.0, 1.0)), bias=1.0))
    # GELU(x)/x is the normal CDF away from zero. Avoid a 0/0 even
    # on eager evaluators of the unselected branch.
    zero = m("eq", x, b.const(0.0))
    denom = m("where", zero, b.const(1.0), x)
    cdf = m("where", zero, b.const(0.5), m("div", m("gelu", x), denom))
    pdf = b.affine(m("exp", b.affine(m("square", x), -0.5)), 1 / sqrt(2 * pi))
    return m("add", cdf, m("mul", x, pdf))


def _map_grads(b, p, xs, y, dy, active=(True, True)):
    m, x, fn = b.map, xs[0], p.get("op", "identity")
    if fn == "identity":
        return (dy,)
    if fn == "neg":
        return (m("neg", dy),)
    if fn in ("add", "sub"):
        return dy, dy if fn == "add" else m("neg", dy)
    if fn == "div":
        dx = m("div", dy, xs[1])
        return dx, m("neg", m("mul", dx, y))
    if fn in ("mod", "rem"):
        if not any(map(_float, xs)):
            return ()
        quotient = (m("truncdiv", x, xs[1], dtype=y.dtype) if fn == "rem"
                    else m("div", m("sub", x, y, dtype=dy.dtype), xs[1]))
        return dy, m("neg", m("mul", dy, quotient))
    if fn == "pow":
        exponent = xs[1]
        dx = dp = None
        if active[0]:
            # At p=0 the function is constant even at x=0. Avoid forming 0**-1.
            one = b.const(1.0)
            base = m("where", m("eq", exponent, b.const(0.0)), one, x)
            power = m("pow", base, m("sub", exponent, one, dtype=dy.dtype))
            dx = m("mul", m("mul", dy, exponent), power)
        if active[1]:
            zero = b.const(0.0)
            masked = m("and", m("eq", x, zero), m("ge", exponent, zero))
            base = m("where", m("lt", x, zero), b.const(float("nan")), x)
            log_x = m("log", m("where", masked, b.const(1.0), base))
            dp = m("where", masked, zero, m("mul", m("mul", dy, y), log_x))
        return dx, dp
    if fn in ("min", "max", "tropical_add"):
        left = m("le" if fn == "min" else "ge", x, xs[1])
        zero = b.const(0.0)
        return m("where", left, dy, zero), m("where", left, zero, dy)
    if fn == "affine":
        if len(xs) == 1:
            scale = p.get("scale", p.get("a", 1.0))
            return (dy if scale == 1 else b.affine(dy, scale),)
        return (m("mul", dy, xs[1]), m("mul", dy, x), dy)[: len(xs)]
    if fn in ("swiglu", "geglu"):
        g, u = xs if len(xs) == 2 else b.split(x, (y.shape[-1],) * 2)
        act = "silu" if fn == "swiglu" else "gelu"
        dg = m("mul", m("mul", dy, u), _activation_prime(b, g, act))
        du = m("mul", dy, m(act, g))
        return (dg, du) if len(xs) == 2 else (b.cat((dg, du)),)
    if fn == "square":
        prime = b.affine(x, 2.0)
    elif fn == "exp":
        prime = y
    elif fn == "log":
        return (m("div", dy, x),)
    elif fn == "sqrt":
        return (b.affine(m("div", dy, y), 0.5),)
    elif fn == "rsqrt":
        prime = b.affine(m("mul", y, m("square", y)), -0.5)
    elif fn == "sigmoid":
        prime = m("mul", y, b.affine(y, -1.0, 1.0))
    elif fn in ("tanh", "softcap"):
        cap = 1.0 if fn == "tanh" else p.get("cap", p.get("limit", p.get("softcap")))
        if not cap:
            return (dy,)
        prime = b.affine(m("square", y), -1.0 / (cap * cap), 1.0)
    elif fn in ("silu", "gelu"):
        prime = _activation_prime(b, x, fn)
    elif fn == "abs":
        prime = m(
            "where",
            m("eq", x, b.const(0.0)),
            b.const(0.0),
            m("where", m("gt", x, b.const(0.0)), b.const(1.0), b.const(-1.0)),
        )
    elif fn in ("relu", "clamp"):
        lo = 0.0 if fn == "relu" else p.get("min", p.get("lo"))
        hi = p.get("max", p.get("hi"))
        for bound, cmp in ((lo, "gt"), (hi, "lt")):
            if bound is not None:
                dy = m("where", m(cmp, x, b.const(bound)), dy, b.const(0.0))
        return (dy,)
    elif fn == "sin":
        prime = m("cos", x)
    elif fn == "cos":
        prime = m("neg", m("sin", x))
    else:
        require(fn in ("eq", "ne", "ge", "le", "gt", "lt", "and", "or", "not",
                       "floordiv", "truncdiv", "bit_xor", "xor", "bit_and", "bit_or",
                       "bit_not", "shl", "shr"), "unknown map adjoint")
        return ()
    return (m("mul", dy, prime),)


def _reduce_grad(b, p, x, y, dy):
    fn, m = p.get("op", "sum"), b.map
    axes = _axes(p.get("axes", p.get("axis", -1)), len(x.shape))
    if fn == "softmax":
        dot = b.reduce("sum", m("mul", dy, y), axes, True)
        return m("mul", y, m("sub", dy, dot))
    shape = tuple(1 if i in axes else n for i, n in enumerate(x.shape))
    dy = b.view(dy, shape)
    if fn in ("sum", "mean"):
        if fn == "mean":
            count = sym_prod(x.shape[i] for i in axes)
            dy = (
                b.affine(dy, 1 / count)
                if type(count) is int
                else m("div", dy, b.reduce("sum", b.const(1.0, x.shape), axes, True))
            )
        return b.expand(dy, x.shape)
    if fn == "sum_sq":
        return m("mul", b.affine(dy, 2.0), x)
    y = b.view(y, shape)
    if fn == "lse":
        return m("mul", dy, m("exp", m("sub", x, y)))
    if fn in ("max", "min"):
        mask = m("eq", x, y)
        share = m("div", dy, b.reduce("sum", mask, axes, True))
        return m("where", mask, share, b.const(0.0))
    if fn == "prod":
        zero, one = b.const(0.0), b.const(1.0)
        mask = m("eq", x, zero)
        count = b.reduce("sum", mask, axes, True)
        safe = m("where", mask, one, x)
        full = b.reduce("prod", safe, axes, True)
        # Keep the product exactly when there are no other zero factors.
        use = m("eq", count, mask)
        return m("where", use, m("div", m("mul", dy, full), safe), zero)
    raise VerificationError(f"no derivative for {fn}")


def _scan_grads(b, p, xs, y, dy):
    axis = p.get("axis", 0) % len(y.shape)
    n = y.shape[axis]
    ids = b.one(O.Iota, (), (n,), "int64", start=sym_sub(n, 1), step=-1)
    reverse = lambda t: b.gather(t, ids, axis)
    if p.get("op", "sum") == "sum":
        return (reverse(b.one(O.AssociativeScan, (reverse(dy),), axis=axis, op="sum")),)
    op = p["op"]
    if n == 0:
        return tuple(b.const(0.0, t.shape) for t in xs)
    shape = y.shape[:axis] + y.shape[axis + 1 :]
    unit = shape[:axis] + (1,) + shape[axis:]
    a = b.expand(xs[0], y.shape)
    # Reverse recurrence: db[i] = dy[i] + a[i+1] * db[i+1].
    # For an extremum the earlier winner retains a tie.
    if op != "affine":
        identity = {"prod": 1.0, "max": -float("inf"), "min": float("inf")}[op]
        prev = b.cat((b.const(identity, unit), b.split(y, (sym_sub(n, 1), 1), axis)[0]), axis)
        if op != "prod":
            a = b.map("ge" if op == "max" else "le", prev, a)
    first, rest = b.split(a, (1, sym_sub(n, 1)), axis)
    coeff = b.cat((rest, b.const(0.0, unit)), axis)
    db = reverse(b.one(O.AssociativeScan, (reverse(coeff), reverse(dy)), axis=axis, op="affine"))
    if op == "prod":
        return (b.map("mul", db, prev),)
    if op in ("max", "min"):
        return (b.map("where", a, b.const(0.0), db),)
    h = b.expand(xs[2], shape) if len(xs) > 2 else b.const(p.get("initial", p.get("h0", 0.0)), shape)
    prev = b.cat((b.view(h, unit), b.split(y, (sym_sub(n, 1), 1), axis)[0]), axis)
    grads = (b.map("mul", db, prev), db)
    if len(xs) > 2:
        dh = b.view(b.map("mul", first, b.split(db, (1, sym_sub(n, 1)), axis)[0]), shape)
        grads += (dh,)
    return grads


def _top_grad(b, x, ids, dy, axis):
    rank = len(x.shape)
    axis %= rank
    perm = tuple(i for i in range(rank) if i != axis) + (axis,)
    if axis != rank - 1:
        ids, dy = b.permute(ids, perm), b.permute(dy, perm)
    width, rows = x.shape[axis], sym_prod(ids.shape[:-1])
    offsets = b.one(O.Iota, (), (rows, 1), "int64", step=width)
    flat = b.map("add", ids, b.view(offsets, ids.shape[:-1] + (1,)))
    out = b.view(b.scatter(dy, flat, (sym_mul(rows, width),)), ids.shape[:-1] + (width,))
    return out if axis == rank - 1 else b.permute(out, tuple(map(perm.index, range(rank))))


def _unpad(b, x, p, dy):
    for axis, (lo, hi) in enumerate(p["pads"]):
        if lo == hi == 0:
            continue
        n = x.shape[axis]
        if p.get("mode") == "edge":
            line = b.one(O.Iota, (), (dy.shape[axis],), "int64", start=-lo)
            ids = b.cast(b.map("clamp", line, min=0, max=n - 1), "int64")
            dy = b.scatter(dy, ids, dy.shape[:axis] + (n,) + dy.shape[axis + 1 :], axis)
        else:
            dy = b.split(dy, (lo, n, hi), axis)[1]
    return dy


def _pure(g):
    """Strip publications during replay. A state read needs a saved snapshot."""
    nodes = []
    positions = []
    for n in g.nodes:
        positions.append(len(nodes))
        require(n.op is not O.StateRead, "capture state as an explicit region carry for replay")
        if n.op is O.StateWrite:
            if n.outputs:
                nodes.append(ir.CoreNode(O.View, n.inputs[:1], n.outputs))
        else:
            nodes.append(replace(n, regions=tuple(map(_pure, n.regions))) if n.regions else n)
    positions.append(len(nodes))
    return CoreGraph(
        g.values,
        g.inputs,
        tuple(nodes),
        g.outputs,
        tuple(replace(h, before_node=positions[h.before_node]) for h in g.guards),
    )


def _fresh(b, xs):
    return tuple(b.value(t.shape, t.dtype, detached=t.detached) for t in xs)


def _inline(b, g, args, *, count=None):
    """Clone pure nodes under a fresh renaming, including guard operand IDs."""
    types = {t.id: t for t in g.values}
    env = dict(zip(g.inputs, args, strict=True))
    for n in g.nodes:
        xs = tuple(map(env.__getitem__, n.inputs))
        ys = _fresh(b, map(types.__getitem__, n.outputs))
        if n.op is O.StateRead:
            ys = b.arguments(ys)
        elif n.op is O.StateWrite:
            ys = xs[: len(n.outputs)]
        elif n.op is O.StructuredWhile and count is not None:
            test, body = map(_pure, n.regions)
            t, step = _Builder(), _Builder()
            args_t = t.arguments(xs)
            args_b = step.arguments(xs)
            t.input("iteration", (), "int64")
            i = step.input("iteration", (), "int64")
            test_g = t.graph(_outputs(test, _inline(t, test, args_t)))
            carry = _outputs(body, _inline(step, body, args_b))
            next_i = step.map("add", i, step.const(1, (), "int64"))
            trips = count[n.outputs] = b.value((), "int64")
            b.emit(
                n.op,
                xs + (b.const(0, (), "int64"),),
                ys + (trips,),
                regions=(test_g, step.graph(carry + (next_i,))),
                **param_dict(n),
            )
        else:
            require(n.op is not O.BoundaryContractOp, "no boundary replay")
            b.emit(n.op, xs, ys, regions=tuple(map(_pure, n.regions)), meta=n.meta, **param_dict(n))
        env.update(zip(n.outputs, ys))
    return env


def _outputs(g, env):
    return tuple(map(env.__getitem__, g.outputs))


def _gradients(b, g, xs, seeds):
    rev = _Reverse(b, g, xs)
    for i, seed in zip(g.outputs, seeds):
        rev.add(i, seed)
    rev.run()
    result = []
    for i in g.inputs:
        t = rev.types[i]
        if _float(t):
            grad = rev.grad(i)
            result.append(grad if grad.dtype == t.dtype else b.cast(grad, t.dtype))
    return tuple(result)


def _control(b, n, xs, seeds, trips):
    """Reconstruct the taken branch or replay a prefix for each reverse step."""
    args = xs[1:] if n.op is O.StructuredCond else xs
    active = [i for i, x in enumerate(args) if _float(x)]
    if n.op is O.StructuredCond:
        branches = []
        for g in n.regions:
            region = _Builder()
            inputs, dys = region.arguments(args), region.arguments(seeds)
            branches.append(region.graph(_gradients(region, g, inputs, dys)))
        grads = b.emit(n.op, xs + seeds, _fresh(b, [args[i] for i in active]), regions=tuple(branches))
    else:
        # Carry the original inputs unchanged, plus the remaining trip count
        # and the current cotangents. This uses constant memory, O(T^2) work.
        body = _pure(n.regions[1])
        carry = (trips, *args, *(seeds[i] for i in active))
        test, step = _Builder(), _Builder()
        counter = test.arguments(carry)[0]
        test_g = test.graph((test.map("gt", counter, test.const(0, (), "int64")),))
        rem, *rest = step.arguments(carry)
        init = tuple(rest[: len(args)])
        remaining = step.map("sub", rem, step.const(1, (), "int64"))
        prefix = (remaining, *init)
        stop, replay = _Builder(), _Builder()
        c = stop.arguments(prefix)[0]
        cond = stop.graph((stop.map("gt", c, stop.const(0, (), "int64")),))
        c, *values = replay.arguments(prefix)
        result = _outputs(body, _inline(replay, body, values))
        inner = replay.graph((replay.map("sub", c, replay.const(1, (), "int64")), *result))
        prior = step.emit(
            O.StructuredWhile, prefix, _fresh(step, prefix), regions=(cond, inner), **param_dict(n)
        )[1:]
        incoming = iter(rest[len(args) :])
        dys = tuple(next(incoming) if i in active else None for i in range(len(args)))
        grads = _gradients(step, body, prior, dys)
        step_g = step.graph((remaining, *init, *grads))
        grads = b.emit(O.StructuredWhile, carry, _fresh(b, carry), regions=(test_g, step_g), **param_dict(n))[
            1 + len(args) :
        ]
    it = iter(grads)
    return tuple(next(it) if _float(x) else None for x in xs)


class _Reverse:
    def __init__(self, b, graph, args=None):
        self.b, self.graph = b, graph
        self.types = {t.id: t for t in graph.values}
        self.partials, self.trips = {}, {}
        # Do not differentiate constants or floating maps of discrete-only
        # data (for example the trigonometric factors of integer positions).
        live = {i for i in graph.inputs if _float(self.types[i])}
        for n in graph.nodes:
            if not live.isdisjoint(n.inputs):
                live.update(i for i in n.outputs if _float(self.types[i]))
        self.live = live
        self.ports = args is None
        if self.ports:
            # Reserve local IDs for residuals. Only referenced ports are
            # materialized when we finish the graph.
            if all(i == t.id for i, t in enumerate(graph.values)):
                self.env = self.types
                b.values.extend(graph.values)
            else:
                self.env = {t.id: b.value(t.shape, t.dtype, t.name, t.detached) for t in graph.values}
        else:
            self.env = _inline(b, graph, args, count=self.trips)

    def grad(self, i):
        if i in self.partials:
            return self.partials[i]
        t = self.types[i]
        return self.b.const(0.0, t.shape, t.dtype)

    def add(self, i, value):
        t = self.types[i]
        if value is None or i not in self.live:
            return
        value = _sum_to(self.b, value, t.shape)
        if i in self.partials:
            value = self.b.map("add", self.partials[i], value)
        self.partials[i] = value

    def run(self):
        for n in reversed(self.graph.nodes):
            if self.partials.keys().isdisjoint(n.outputs):
                continue
            xs = tuple(map(self.env.__getitem__, n.inputs))
            ys = tuple(map(self.env.__getitem__, n.outputs))
            if not any(map(_float, xs)):
                continue
            ds = self.rule(n, xs, ys)
            for i, dx in zip(n.inputs, ds):
                self.add(i, dx)

    def rule(self, n, xs, ys):
        b, op, p = self.b, n.op, param_dict(n)
        x, y = xs[0], ys[0]
        if op is O.Split:
            return (b.cat(tuple(map(self.grad, n.outputs)), p.get("axis", 0)),)
        if op in (O.StructuredCond, O.StructuredWhile):
            seeds = tuple(map(self.grad, n.outputs))
            trips = self.trips.get(n.outputs)
            if op is O.StructuredWhile and trips is None:
                trips = b.input(f"trips.{n.outputs[0]}", (), "int64")
            return _control(b, n, xs, seeds, trips)
        dy = self.grad(n.outputs[0])
        if op is O.IndexedContraction:
            active = {x.id for k, x in zip(n.inputs, xs) if k in self.live}
            ds = dict(_contract_grads(b, p, list(xs), dy, active))
            return tuple(ds.get(i) for i in range(len(xs)))
        if op is O.SemiringMap:
            if p.get("op") == "where":
                zero = b.const(0.0)
                return (
                    None,
                    b.map("where", x, dy, zero) if n.inputs[1] in self.live else None,
                    b.map("where", x, zero, dy) if n.inputs[2] in self.live else None,
                )
            if p.get("op") == "mul":
                return tuple(
                    b.map("mul", dy, xs[1 - j]) if k in self.live else None for j, k in enumerate(n.inputs)
                )
            return _map_grads(b, p, xs, y, dy, tuple(i in self.live for i in n.inputs))
        if op is O.Reduce:
            if p.get("op") == "argmax_pair" and len(ys) > 1:
                peak = 0 if len(ys) == 2 else 1
                ids = ys[1 - peak]
                axes = _axes(p.get("axes", p.get("axis", -1)), len(x.shape))
                outer = tuple(i for i in range(len(x.shape)) if i not in axes)
                perm = outer + axes
                shape = tuple(x.shape[i] for i in outer) + (1,)
                lanes = b.one(O.Iota, (), (sym_prod(x.shape[i] for i in axes),), "int64")
                hit = b.map("eq", lanes, b.view(ids, shape))
                value = b.view(self.grad(n.outputs[peak]), shape)
                dx = b.view(b.map("where", hit, value, b.const(0.0)), tuple(x.shape[i] for i in perm))
                if perm != tuple(range(len(perm))):
                    dx = b.permute(dx, tuple(map(perm.index, range(len(perm)))))
                return (dx,)
            if p.get("op") in ("argmax_pair", "max_abs_bits"):
                return ()
            return (_reduce_grad(b, p, x, y, dy),)
        if op is O.AssociativeScan:
            return _scan_grads(b, p, xs, y, dy)
        if op is O.RaggedGather:
            mask = xs[2:]
            base = b.const(0.0, x.shape) if mask else None
            opts = {"mask": p["mask"]} if "mask" in p else {}
            return (b.scatter(dy, xs[1], x.shape, p.get("axis", 0), base, mask, **opts),)
        if op is O.RaggedScatter:
            axis, idx = p.get("axis", 0), xs[1]
            mask = xs[3:]
            opts = {"mask": p["mask"]} if "mask" in p else {}
            updates = b.gather(dy, idx, axis, mask, **opts)
            base = dy
            policy = p.get("collision_policy", "injective")
            if policy != "accumulate_ordered":
                if len(xs) > 2:
                    base = b.scatter(
                        b.const(0.0, updates.shape),
                        idx,
                        y.shape,
                        axis,
                        dy,
                        mask,
                        collision_policy=policy,
                        **opts,
                    )
                if policy == "last_wins":
                    size = sym_prod(idx.shape)
                    labels = b.view(b.one(O.Iota, (), (size,), "int64", start=1), idx.shape)
                    line = (y.shape[axis],)
                    winners = b.scatter(
                        labels, idx, line, 0, b.const(0, line, "int64"), mask, collision_policy=policy, **opts
                    )
                    hit = b.map("eq", labels, b.gather(winners, idx, 0, mask, **opts))
                    hit = b.view(hit, idx.shape + (1,) * (len(y.shape) - axis % len(y.shape) - 1))
                    updates = b.map("where", hit, updates, b.const(0.0))
            return (updates,) if len(xs) == 2 else (base, None, updates)
        if op is O.TopK:
            return (_top_grad(b, x, ys[1], dy, p.get("axis", -1)),)
        if op is O.View:
            perm = p.get(
                "perm",
                p.get(
                    "permutation",
                    p.get("axes") if p.get("kind", p.get("op", p.get("mode"))) == "permute" else None,
                ),
            )
            if perm is None:
                return (b.view(dy, x.shape),)
            perm = _axes(perm, len(x.shape))
            return (b.permute(dy, tuple(map(perm.index, range(len(perm))))),)
        if op is O.Broadcast:
            return (dy,)
        if op is O.Pad:
            return (_unpad(b, x, p, dy),)
        if op is O.Concat:
            axis = p.get("axis", 0)
            return b.split(dy, tuple(t.shape[axis] for t in xs), axis)
        if op is O.Cast:
            return (b.one(O.Cast, (dy,), dtype=x.dtype, rounding_fence=ir.is_rounding_fence(n), meta=n.meta),)
        if op in (O.QuantDequant, O.StateWrite):
            return (dy,)
        if op in (O.SelectSample, O.StateRead):
            return ()
        raise VerificationError(f"no CoreIR VJP for {op.value}")

    def bind_ports(self, outputs):
        if not self.ports:
            return
        used = {i for n in self.b.nodes for i in n.inputs}
        used.update(t.id for t in outputs)
        ports = {t.id for t in self.env.values() if t.id in used}
        self.b.inputs[:0] = sorted(ports)
        self.b.values = [t for t in self.b.values if t.id >= len(self.env) or t.id in ports]


def _manifest(graph, digest, protected, domains, scope="", required=(), names=None):
    names = names or {}
    pure = tuple(
        (i, n.inputs, n.outputs)
        for i, n in enumerate(graph.nodes)
        if not n.effects
        and not n.regions
        and n.op not in (O.StateRead, O.StateWrite, O.SelectSample, O.BoundaryContractOp)
    )
    domains.append((scope, graph.inputs, pure))
    uses = defaultdict(list)
    special = {}
    for i, n in enumerate(graph.nodes):
        for k in n.inputs:
            uses[k].append(i)
        if n.op is O.StructuredCond:
            special[n.inputs[0]] = "branch_taken"
    values = {t.id: t for t in graph.values}
    result = []
    for index in graph.inputs:
        if index in special:
            sid = f"{digest[:16]}.{scope}-1.{index}.branch_taken"
            result.append(
                Save(
                    sid,
                    index,
                    -1,
                    tuple(uses[index]),
                    (),
                    "bool",
                    1,
                    "branch_taken",
                    "",
                    True,
                    (),
                    scope=scope,
                )
            )
    literals = {}
    for i, n in enumerate(graph.nodes):
        if n.op is O.StructuredWhile and n.outputs:
            sid = f"{digest[:16]}.{scope}{i}.{n.outputs[0]}.trip_count"
            result.append(
                Save(sid, n.outputs[0], i, (), (), "int64", 8, "trip_count", "", True, (), scope=scope)
            )
        if n.regions:
            for j, region in enumerate(n.regions):
                result.extend(_manifest(region, digest, protected, domains, f"{scope}r{i}_{j}.", names=names))
        if not n.outputs:
            continue
        if n.op in (O.Iota, O.Const, O.SelectSample) and not any(k in required for k in n.outputs):
            if n.op in (O.Iota, O.Const):
                literals[n.outputs[0]] = i
            continue
        p = param_dict(n)
        kind = p.get("residual_kind", "activation")
        if n.op is O.Reduce and p.get("op") == "lse":
            kind = p.get("residual_kind", "ce_lse" if "CrossEntropy" in n.meta.source_op_kind else "lse")
        if n.op is O.StateRead:
            kind = "state_read"
        for k in n.outputs:
            t = values[k]
            tag = special.get(k, kind)
            if not _float(t) and tag == "activation":
                if n.op is not O.TopK and k not in required:
                    continue
                tag = "indices"
            alias = n.effects[0].alias_key if n.effects else t.sync_mem.alias_group if t.sync_mem else ""
            sid = f"{digest[:16]}.{scope}{i}.{k}.{tag}"
            bound = names.get(t.name, t.name)
            guard = bool(
                n.effects
                or n.op is O.SelectSample
                or n.regions
                or tag in ("branch_taken", "indices")
                or protected
                and protected.intersection(
                    (tag, sid, bound, names.get(n.meta.source_op_id, n.meta.source_op_id))
                )
            )
            # A constant without a Save must be regenerated before its user.
            cone = () if guard else (i,)
            if cone and literals and not literals.keys().isdisjoint(n.inputs):
                cone = (*sorted({literals[j] for j in n.inputs if j in literals}), i)
            size = prod(t.shape) if all(type(d) is int for d in t.shape) else sym_prod(t.shape)
            width = DTYPE_BYTES.get(t.dtype, {"f64": 8, "fp64": 8, "fp32": 4, "f16": 2}.get(t.dtype, 4))
            result.append(
                Save(
                    sid,
                    k,
                    i,
                    tuple(uses[k]),
                    t.shape,
                    t.dtype,
                    size * width if type(size) is int else sym_mul(size, width),
                    tag,
                    alias,
                    guard,
                    n.inputs,
                    size if type(size) is int else 0,
                    cone,
                    bound,
                    scope,
                )
            )
    return result


def _backward(graph, losses, weights, ties, ports, carried=()):
    b = _Builder()
    types = {t.id: t for t in graph.values}
    args = None if ports else b.arguments(map(types.__getitem__, graph.inputs))
    rev = _Reverse(b, graph, args)
    for i in losses:
        t = types[i]
        if _float(t):
            rev.add(i, b.input("d." + t.name, t.shape, t.dtype))
    rev.run()
    outputs, names, groups, roots = [], [], {}, []
    for i in graph.inputs:
        t = types[i]
        if not _float(t):
            continue
        if i in weights:
            name = weights[i]
            root = ties.get(name, name)
            groups.setdefault(root, []).append((i, name))
        else:
            outputs.append(rev.grad(i))
            names.append("d." + t.name)
    accum = []
    for root, members in groups.items():
        t = types[members[0][0]]
        require(all(types[i].shape == t.shape for i, _ in members), "incompatible tied shapes")
        grad = b.input("accum." + root, t.shape, t.dtype) if root in carried else None
        for i, name in reversed(members):
            value = rev.grad(i)
            grad = value if grad is None else b.map("add", grad, value)
        # A root must have its own definition even when several weights share dy.
        if grad.id in b.inputs or grad in outputs or grad.id < len(rev.env) and ports:
            grad = b.one(O.View, (grad,))
        b.values[grad.id] = replace(grad, name="dw." + root)
        outputs.append(grad)
        names.append("dw." + root)
        roots.append((root, grad.id))
        accum.append((root, tuple(name for _, name in reversed(members))))
    rev.bind_ports(outputs)
    return b.graph(outputs, (("output_names", tuple(names)),)), tuple(accum), tuple(roots)


def _visit_bindings(table, ties, protected):
    """Resolve the weight columns of every call, in reverse execution order."""
    carried, bindings = defaultdict(set), defaultdict(list)
    counts = Counter(ties.get(k, k) for v in table.instances for k in v.weight_ids)
    if not protected and all(n == 1 for n in counts.values()):
        return carried, bindings, (), ()
    columns = {}
    for t in table.templates:
        attrs = dict(t.body.annotations)
        ports = attrs.get("ports", "").split()
        positions = {name: i for i, name in enumerate(ports)}
        columns[t.template_id] = (
            ports,
            tuple((name, positions.get(name)) for _, name in reversed(attrs.get("weight_ids", ()))),
        )
    calls = []
    for v in reversed(table.instances):
        params = dict(v.bindings)
        stages = (
            *params.get("before", ()),
            (v.template_id, params.get("ports", "")),
            *params.get("after", ()),
        )
        for tid, column in reversed(stages):
            ports, positions = columns[tid]
            actuals = column.split()
            require(len(ports) == len(actuals), "invalid weight binding column")
            if protected:
                names = dict(zip(ports, actuals))
                if tid == v.template_id:
                    names.update(v.slot_bindings)
                bindings[tid].append((v.visit_id, names))
            for formal, index in positions:
                actual = formal if index is None else actuals[index]
                root = ties.get(actual, actual)
                if counts[root] > 1:
                    carried[tid].add(formal)
                calls.append((v.visit_id, tid, formal, actual, root))
    contributions = defaultdict(list)
    routes = []
    for vid, tid, formal, actual, root in calls:
        if formal in carried[tid]:
            routes.append((vid, tid, formal, actual, root, len(contributions[root])))
            contributions[root].append(actual)
    accum = tuple((root, tuple(names)) for root, names in contributions.items() if len(names) > 1)
    return carried, bindings, tuple(routes), accum


def build_vjp(
    graph: CoreGraph,
    *,
    loss_output_id: int | None = None,
    weight_ids: Mapping[int, str] | None = None,
    tied_roots: Mapping[str, str] | None = None,
    protected_residuals: frozenset[str] = frozenset(),
    verify: bool = False,
    fwd_report: VerifiedForward | VerificationReport | None = None,
) -> VJP:
    if isinstance(fwd_report, VerifiedForward):
        require(fwd_report.graph is graph, "forward report graph mismatch")
        digest = fwd_report.report.digest
    else:
        digest = verify_graph(graph).digest if verify else graph_digest(graph)
        if fwd_report is not None:
            require(fwd_report.ok and fwd_report.digest == digest, "forward report digest mismatch")
    attrs = dict(graph.annotations)
    weights = dict(attrs.get("weight_ids", ())) if weight_ids is None else dict(weight_ids)
    ties = dict(attrs.get("weight_ties", ())) if tied_roots is None else dict(tied_roots)
    types = {t.id: t for t in graph.values}
    require(set(weights) <= set(graph.inputs), "unknown weight input")
    if loss_output_id is None:
        # Inference graphs end in detached IDs. Expose the differentiable
        # logits port for the training caller in that case.
        loss_output_id = next(
            (t.id for t in graph.values if t.name == "logits" and "spec_name" in attrs),
            graph.outputs[0] if graph.outputs else None,
        )
    require(loss_output_id in types, "unknown loss port")
    table = graph.visit_templates
    losses = [loss_output_id]
    if table and _float(types[loss_output_id]):
        losses.extend(t.id for t in graph.values if t.name == "embedding" and t.id != loss_output_id)
    backward, accum, roots = _backward(graph, losses, weights, ties, bool(table))
    domains, routes = [], ()
    saves = _manifest(
        graph, digest, protected_residuals, domains, required=set(backward.inputs) if table else ()
    )
    if table and _float(types[loss_output_id]):
        templates = []
        carried, bindings, routes, contributions = _visit_bindings(table, ties, protected_residuals)
        accum += contributions
        for t in table.templates:
            local_weights = dict(dict(t.body.annotations).get("weight_ids", ()))
            body, _, _ = _backward(t.body, t.body.outputs, local_weights, {}, True, carried[t.template_id])
            columns = dict(t.body.annotations).get("ports")
            if columns is not None:
                body = replace(body, annotations=body.annotations + (("ports", columns),))
            templates.append(VisitTemplate(t.template_id, graph_digest(body), body, t.param_slots))
            scope = f"t{t.template_id}."
            required = set(body.inputs)
            calls = bindings[t.template_id]
            if calls and any(protected_residuals.intersection(names.values()) for _, names in calls):
                for vid, names in calls:
                    saves.extend(
                        _manifest(
                            t.body, digest, protected_residuals, domains, f"{scope}v{vid}.", required, names
                        )
                    )
            else:
                saves.extend(_manifest(t.body, digest, protected_residuals, domains, scope, required))

        def reverse_instance(v):
            if not v.slot_bindings and len(v.bindings) == 1:
                return v
            bindings = dict(v.bindings)
            if "before" in bindings:
                bindings["before"], bindings["after"] = bindings["after"][::-1], bindings["before"][::-1]
            return ir.VisitInstance(v.visit_id, v.template_id, tuple(bindings.items()), (), v.weight_ids)

        instances = tuple(map(reverse_instance, reversed(table.instances)))
        backward = replace(
            backward, visit_templates=VisitTemplateTable(len(instances), tuple(templates), instances)
        )
    if verify:
        verify_graph(backward)
    fingerprint = sha256(
        repr(
            (
                digest,
                loss_output_id,
                sorted(weights.items()),
                sorted(ties.items()),
                sorted(protected_residuals),
            )
        ).encode()
    ).hexdigest()
    detached = tuple(i for i in graph.inputs if not _float(types[i]))
    return VJP(backward, tuple(saves), accum, fingerprint, digest, detached, roots, routes, tuple(domains))


def validate_save_actions(
    vjp: VJP, actions: Mapping[str, str], *, expected_fingerprint: str | None = None
) -> dict[str, str]:
    require(
        expected_fingerprint is None or expected_fingerprint == vjp.graph_fingerprint,
        "VJP fingerprint mismatch",
    )
    result = {}
    for s in vjp.saves:
        action = actions.get(s.save_id, "KEEP")
        require(
            action in ("KEEP", "REMAT_ONCE_TRANSIENT", "REVOLVE_DROP", "OFFLOAD_STAGED"),
            "invalid save action",
        )
        require(not s.protected or action == "KEEP", "protected residual must be KEEP")
        require(action != "REMAT_ONCE_TRANSIENT" or s.recompute_cone, "missing recompute cone")
        result[s.save_id] = action
    require(set(actions) <= result.keys(), "unknown save id")
    if "REMAT_ONCE_TRANSIENT" in result.values():
        available = {scope: set(inputs) for scope, inputs, _ in vjp.replay_domains}
        producers = {
            scope: {i: (args, out) for i, args, out in pure} for scope, _, pure in vjp.replay_domains
        }
        for s in vjp.saves:
            if s.residual_kind != "trip_count" and result[s.save_id] in ("KEEP", "OFFLOAD_STAGED"):
                available[s.scope].add(s.value_id)
        for s in vjp.saves:
            if result[s.save_id] != "REMAT_ONCE_TRANSIENT":
                continue
            require(s.scope in available and s.recompute_cone[-1] == s.producer_id, "invalid replay cone")
            live = available[s.scope]
            for i in s.recompute_cone:
                require(i in producers[s.scope], "impure replay producer")
                args, out = producers[s.scope][i]
                require(live.issuperset(args), "unavailable replay input")
                live.update(out)
            require(s.value_id in out and args == s.replay_inputs, "invalid replay dependencies")
    return result


# Closed tagged encoding. No import paths, pickles or executable payloads.
_RECORDS = {
    cls.__name__: cls
    for module in (ir, sym)
    for cls in vars(module).values()
    if isinstance(cls, type) and cls.__module__ == module.__name__ and hasattr(cls, "__dataclass_fields__")
}
_RECORDS.update(Save=Save, VJP=VJP)
_ENUMS = {cls.__name__: cls for cls in (O, OrderPolicy, ir.SyncScope, ir.Uniformity, ir.TrapCode)}


def _encode(x):
    if isinstance(x, Enum):
        return {"enum": type(x).__name__, "name": x.name}
    if type(x) is tuple:
        return list(map(_encode, x))
    if type(x) is float:
        return {"float": x.hex()}
    if type(x) in (str, int, bool, type(None)):
        return x
    require(type(x) in _RECORDS.values(), "unknown SSA wire record")
    return {"type": type(x).__name__, **{f.name: _encode(getattr(x, f.name)) for f in fields(x)}}


def _decode(x):
    if isinstance(x, list):
        return tuple(map(_decode, x))
    if isinstance(x, Mapping):
        if "enum" in x:
            return _ENUMS[x["enum"]][x["name"]]
        if "float" in x:
            return float.fromhex(x["float"])
        cls = _RECORDS[x["type"]]
        return cls(**{f.name: _decode(x[f.name]) for f in fields(cls)})
    require(type(x) in (str, int, bool, type(None)), "invalid SSA leaf")
    return x


def vjp_to_canonical_obj(vjp: VJP) -> dict:
    return {"version": 2, **_encode(vjp)}


def vjp_from_canonical_obj(data: Mapping) -> VJP:
    if data.get("version") == 1:
        raise VerificationError("unsupported legacy VJP format version 1 (incompatible with core_ir.v2 digests)")
    require(data.get("version") == 2 and data.get("type") == "VJP", "unsupported VJP format")
    try:
        result = _decode(data)
    except (KeyError, TypeError, ValueError) as exc:
        raise VerificationError("invalid serialized VJP") from exc
    verify_graph(result.backward)
    return result
