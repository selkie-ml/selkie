"""Match verified HF SSA graphs. Plans hold tensor IDs and immutable constants only."""
from collections import defaultdict
from dataclasses import dataclass
from math import pi, sqrt

import numpy as np

from selkie.core_ir import CoreMeta, CoreOp as Op
from selkie.frontend.hf_coreir import _Builder, _cache


@dataclass(frozen=True)
class Step:
    op: str
    inputs: tuple
    params: tuple = ()


class _Mismatch(Exception):
    pass


def _require(ok):
    if not ok:
        raise _Mismatch


class _Match:
    def __init__(self, graph, producer):
        self.graph = graph
        self.producer = producer
        self.used = set()

    def shape(self, key):
        return self.graph.values[key].shape

    def node(self, key):
        _require(key in self.producer)
        return self.graph.nodes[self.producer[key]]

    def is_op(self, key, op, fn=None):
        return (key in self.producer and self.node(key).op == op and
                (fn is None or dict(self.node(key).params).get("op") == fn))

    def take(self, key, opcode, dtype="float64", **params):
        node = self.node(key)
        _require(node.op == opcode and dict(node.params) == params and node.meta == CoreMeta()
                 and not node.effects and not node.regions)
        _require(all(self.graph.values[v].dtype == dtype for v in node.outputs))
        self.used.add(self.producer[key])
        return node.inputs

    def m(self, key, fn, **params):
        return self.take(key, Op.SemiringMap, op=fn, **params)

    def view(self, key, shape, **params):
        _require(self.shape(key) == shape)
        return self.take(key, Op.View, **params)[0]

    def norm(self, out):
        dot = self.is_op(out, Op.IndexedContraction)
        if dot:
            x, inv, w = self.take(out, Op.IndexedContraction, equation="bti,bt,i->bti")
        else:
            scaled, w = self.m(out, "mul")
            x, inv = self.m(scaled, "mul")
        width = self.shape(out)[-1]
        _require(self.shape(x) == self.shape(out) and self.shape(w) == (width,))
        offset = self.is_op(w, Op.SemiringMap, "affine")
        if offset:
            w, = self.m(w, "affine", bias=1.)
        variance, = self.m(inv, "rsqrt")
        eps = dict(self.node(variance).params)["bias"]
        _require(eps >= 0)
        sq, = self.m(variance, "affine", scale=1/width, bias=eps)
        _require(self.take(sq, Op.Reduce, op="sum_sq", **({} if dot else {"keepdims": True})) == (x,))
        center = self.is_op(x, Op.SemiringMap, "sub")
        if center:
            x, mean = self.m(x, "sub")
            _require(self.take(mean, Op.Reduce, op="mean", keepdims=True) == (x,))
        return Step("rmsnorm", (x, w), (eps, float(offset), center))

    def activation(self, out):
        kind = {"silu": 0, "swiglu": 1, "geglu": 5}
        fn = dict(self.node(out).params)["op"]
        p = q = 0.
        if fn in kind:
            inputs = self.m(out, fn)
            k = kind[fn]
            _require(len(inputs) == (1 if k == 0 else 2))
        else:
            left, up = self.m(out, "mul")
            gate, factor = self.m(left, "mul")
            if self.is_op(factor, Op.SemiringMap, "sigmoid"):
                scaled, = self.m(factor, "sigmoid")
                q = dict(self.node(scaled).params)["scale"]
                _require(self.m(scaled, "affine", scale=q) == (gate,))
                p = dict(self.node(gate).params)["max"]
                _require(p >= 0)
                gate, = self.m(gate, "clamp", max=p)
                up, = self.m(up, "affine", bias=1.)
                up, = self.m(up, "clamp", min=-p, max=p)
                k = 2
            else:
                tanh, = self.m(factor, "affine", scale=.5, bias=.5)
                inner, = self.m(tanh, "tanh")
                x, poly = self.m(inner, "mul")
                scale = sqrt(2/pi)
                square, = self.m(poly, "affine", scale=.044715*scale, bias=scale)
                _require(x == gate and self.m(square, "square") == (gate,))
                k = 4
            inputs = (gate, up)
        _require(all(self.shape(i) == self.shape(out) for i in inputs))
        return Step("activation", inputs, (k, p, q))

    def rope(self, out):
        b, t, h, width = self.shape(out)
        y, tail = out, None
        if self.is_op(y, Op.Concat) and self.is_op(self.node(y).inputs[-1], Op.Split):
            y, tail = self.take(y, Op.Concat, axis=-1)
        d = self.shape(y)[-1]
        n = d//2
        _require(n and d == 2*n and d <= width)
        prefix = (b, t, h)
        perm = (0, 1, 2, 4, 3)
        interleaved = self.is_op(y, Op.View)
        if interleaved:
            pairs = self.view(y, (*prefix, d))
            pairs = self.view(pairs, (*prefix, n, 2), perm=perm)
            y = self.view(pairs, (*prefix, 2, n))
        real, imag = self.take(y, Op.Concat, axis=-1)
        ac, bs = self.m(real, "sub")
        a, c = self.m(ac, "mul")
        second, s = self.m(bs, "mul")
        asin, bc = self.m(imag, "add")
        _require(self.m(asin, "mul") == (a, s) and self.m(bc, "mul") == (second, c))
        amp = 1.
        if self.is_op(c, Op.SemiringMap, "affine"):
            amp = dict(self.node(c).params)["scale"]
            c, = self.m(c, "affine", scale=amp)
            s, = self.m(s, "affine", scale=amp)
        angle, = self.m(c, "cos")
        _require(self.m(s, "sin") == (angle,))
        time, freq = self.m(angle, "mul")
        _require(self.shape(time) == (t, 1, 1))
        pos, = self.take(time, Op.View, dtype=self.graph.values[time].dtype)
        _require(self.graph.values[pos].dtype == self.graph.values[time].dtype)
        table = dict(self.node(freq).params)["value"]
        self.take(freq, Op.Const, value=table)
        _require(self.shape(pos) == (t,) and self.shape(freq) == (n,) and len(table) == n)
        _require(self.node(a).outputs == (a, second) and self.shape(a) == (*prefix, n))
        x, = self.take(a, Op.Split, axis=-1)
        paired = self.is_op(x, Op.View) and len(self.shape(self.node(x).inputs[0])) == 5
        if paired:
            pairs = self.view(x, (*prefix, d))
            pairs = self.view(pairs, (*prefix, 2, n), perm=perm)
            x = self.view(pairs, (*prefix, n, 2))
        _require(paired or not interleaved)
        if tail is not None:
            _require(self.node(x).outputs == (x, tail))
            x, = self.take(x, Op.Split, axis=-1)
        _require(self.shape(x) == self.shape(out))
        freqs = np.asarray(table, np.float64)
        _require(freqs.shape == (n,))
        freqs.flags.writeable = False
        return Step("rope", (x, pos), (freqs, d, amp, paired, interleaved))

    def cache(self, data, pos, logical, cap):
        # Compare the whole snapshot/scatter program, including the exact
        # integer modulo casts, permutations and ordered read/write effects.
        _, new = self.node(data).inputs
        shape = self.shape(new)
        _require(shape[1] <= cap)
        ref = _Builder(cap=cap, state=True)
        x = ref.arg("new", shape)
        time = ref.arg("pos", (shape[1],))
        expected = _cache(ref, "kv", x, time)
        ids = {x.id: new, time.id: pos, ref.named["logical_pos"].id: logical}
        end = self.producer[data]+1
        start = end-len(ref.nodes)
        _require(start >= 0)
        slot = None
        for i, pattern in enumerate(ref.nodes, start):
            node = self.graph.nodes[i]
            _require((node.op, node.params, node.meta, node.regions) ==
                     (pattern.op, pattern.params, pattern.meta, pattern.regions)
                     and node.inputs == tuple(ids[v] for v in pattern.inputs)
                     and len(node.effects) == len(pattern.effects))
            if node.effects:
                effect, = node.effects
                if slot is None:
                    slot = effect.slot
                _require(effect.slot == slot and effect.version == pattern.effects[0].version
                         and effect.phase == "committed" and effect.commit_rule == "in_place")
            for a, b in zip(pattern.outputs, node.outputs, strict=True):
                value = self.graph.values[b]
                _require((value.shape, value.dtype) == (ref.values[a].shape, ref.values[a].dtype))
                ids[a] = b
            self.used.add(i)
        _require(ids[expected.id] == data and slot is not None)
        _require(any(s.name == slot and s.ring_cap == cap and not s.alias_group for s in self.graph.state_slots))
        return new, slot

    def mask(self, mask, t, s, cap):
        # Boolean comparisons and index arithmetic are part of the pattern.
        def compare(key, fn):
            return self.take(key, Op.SemiringMap, "bool", op=fn)

        _require(self.shape(mask) == (t, 1, s))
        visible, = self.take(mask, Op.View, "bool")
        _require(self.shape(visible) == (t, s))
        window = 0
        if self.is_op(visible, Op.SemiringMap, "and"):
            visible, limit = compare(visible, "and")
            age, width = compare(limit, "lt")
            window = dict(self.node(width).params)["value"]
            self.take(width, Op.Const, value=window)
            _require(self.shape(width) == () and int(window) == window and window > 0)
        if cap:
            _require(0 < window <= cap)
            visible, valid = compare(visible, "and")
            keys, zero = compare(valid, "ge")
            self.take(zero, Op.Const, value=0.)
            _require(self.shape(zero) == ())
        delta, zero = compare(visible, "ge")
        self.take(zero, Op.Const, value=0.)
        _require(self.shape(zero) == ())
        _require(not window or delta == age)
        query, key = self.m(delta, "sub")
        _require(self.shape(query) == (t, 1) and self.shape(key) == (s,))
        pos, = self.take(query, Op.View, "float64" if cap else "int64")
        _require(self.shape(pos) == (t,))
        logical = None
        if cap:
            _require(keys == key)
            offset, logical = self.m(key, "add")
            self.take(offset, Op.Iota, "int64", start=-cap)
            _require(self.graph.values[logical].name == "logical_pos" and logical in self.graph.inputs
                     and self.graph.values[logical].dtype == "int64" and self.shape(logical) == ())
            line, start = self.node(pos).inputs
            _require(start == logical and self.node(pos).op == Op.SemiringMap
                     and dict(self.node(pos).params) == {"op": "add"} and self.node(pos).meta == CoreMeta())
        else:
            _require(pos == key)
            line = pos
        _require(self.node(line).op == Op.Iota and dict(self.node(line).params) == {"start": 0}
                 and self.node(line).meta == CoreMeta() and self.graph.values[line].dtype == "int64")
        return int(window), pos, logical

    def shared_mask(self, mask, time):
        # Llama/Gemma2 dense visits share the stem's mask. Validate its
        # provenance without claiming those nodes for a particular visit.
        stem = _Match(self.graph, self.producer)
        window = 0
        if stem.is_op(mask, Op.SemiringMap, "and"):
            mask, local = stem.take(mask, Op.SemiringMap, "bool", op="and")
            shifted, keys = stem.take(local, Op.SemiringMap, "bool", op="lt")
            window = -dict(stem.node(shifted).params)["bias"]
            _require(0 < window < time and window == int(window))
            start, = stem.m(shifted, "affine", bias=-window)
        query, key = stem.take(mask, Op.SemiringMap, "bool", op="ge")
        _require(not window or (start, keys) == (query, key))
        line = stem.view(query, (time, 1, 1, 1))
        stem.take(line, Op.Iota)
        stem.take(key, Op.Iota, "int64", start=0)
        _require(stem.shape(line) == (time, 1, 1) and stem.shape(key) == (time,))
        return int(window)

    def attention(self, out, eq, cap):
        shared = eq == "btkns,bskjp->btknjp"
        mla = eq in ("bths,bsr->bthr", "bthr,hvr->bthv")
        uv = sink = None
        if eq == "bthr,hvr->bthv":
            out, uv = self.take(out, Op.IndexedContraction, equation=eq)
            eq = "bths,bsr->bthr"
        prob, value = self.take(out, Op.IndexedContraction, equation=eq)
        if shared:
            b, t, kv, group, pair, half = self.shape(out)
            _require(pair == 2 and not cap)
            h, s, dv = kv*group, t, 2*half
            _require(self.shape(prob) == (b, t, kv, group, t))
        elif mla:
            b, t, h, dv = self.shape(out)
            s = self.shape(value)[1]
            _require(self.node(value).outputs[0] == value)
            data, = self.take(value, Op.Split, axis=-1)
        else:
            b, t, kv, group, dv = self.shape(out)
            h, s = kv*group, self.shape(value)[1]
            prob = self.view(prob, (b, t, kv, group, s))
        _require(shared or (self.shape(prob) == (b, t, h, s) and s == t+cap))
        has_sink = self.is_op(prob, Op.Split)
        if has_sink:
            _require(not mla and self.node(prob).outputs[0] == prob)
            prob, = self.take(prob, Op.Split, axis=-1)
        scores, = self.take(prob, Op.Reduce, op="softmax")
        if has_sink:
            scores, extra = self.take(scores, Op.Concat, axis=-1)
            extra = self.view(extra, (b, t, h, 1))
            sink, = self.take(extra, Op.Broadcast)
            _require(self.shape(sink) == (h,))
        if not shared or t > 1:
            mask, scores, neg = self.m(scores, "where")
            self.take(neg, Op.Const, value=-np.finfo(float).max)
            _require(self.shape(neg) == ())
        softcap = 0.
        if self.is_op(scores, Op.SemiringMap, "softcap"):
            softcap = dict(self.node(scores).params)["cap"]
            _require(softcap > 0)
            scores, = self.m(scores, "softcap", cap=softcap)
        scale = dict(self.node(scores).params).get("scale", 1.)
        scores, = self.m(scores, "affine", **({"scale": scale} if scale != 1 else {"bias": 0.}))
        if shared:
            q, key = self.take(scores, Op.IndexedContraction, equation="btknjp,bskjp->btkns")
            _require(self.shape(key) == self.shape(value) == (b, t, kv, 2, half))
            window = self.shared_mask(mask, t) if t > 1 else 0
            return Step("attention", (q, key, value), (None, scale, window, softcap, dv))
        if mla:
            q, key = self.take(scores, Op.IndexedContraction, equation="bthd,bsd->bths")
            _require(data == key)
        else:
            scores = self.view(scores, (b, t, h, s))
            q, key = self.take(scores, Op.IndexedContraction, equation="btknd,bskd->btkns")
            d = self.shape(key)[-1]
            q = self.view(q, (b, t, kv, group, d))
            _require(self.shape(q) == (b, t, h, d))
            if cap:
                _require(self.node(key).outputs == (key, value))
                data, = self.take(key, Op.Split, axis=-1)
        window, pos, logical = self.mask(mask, t, s, cap)
        slot = None
        if cap:
            key, slot = self.cache(data, pos, logical, cap)
        inputs = (q, key)
        if not mla and not cap:
            inputs += (value,)
        if uv is not None or sink is not None:
            inputs += (uv if mla else sink,)
        return Step("mla_attention" if mla else "attention", inputs, (slot, scale, window, softcap, dv))


def native_steps(graph, capacity):
    """Match from consumers backwards so a larger pattern wins over its parts."""
    producer = {v: i for i, n in enumerate(graph.nodes) for v in n.outputs}
    users = defaultdict(set)
    slots = defaultdict(set)
    for i, node in enumerate(graph.nodes):
        for key in node.inputs:
            users[key].add(i)
        for effect in node.effects:
            slots[effect.slot].add(i)
    for key in graph.outputs:
        users[key].add(-1)
    steps, skip = {}, set()
    for i in reversed(range(len(graph.nodes))):
        node = graph.nodes[i]
        if i in skip or len(node.outputs) != 1:
            continue
        out, = node.outputs
        p = dict(node.params)
        eq, fn = p.get("equation"), p.get("op")
        if eq in ("btkns,bskv->btknv", "btkns,bskjp->btknjp", "bths,bsr->bthr", "bthr,hvr->bthv"):
            patterns = [(_Match.attention, eq, capacity or 0)]
        elif eq == "bti,bt,i->bti":
            patterns = [(_Match.norm,)]
        elif node.op == Op.SemiringMap and fn in ("mul", "silu", "swiglu", "geglu"):
            patterns = [(_Match.activation,)]
            if fn == "mul":
                patterns.append((_Match.norm,))
        elif node.op in (Op.View, Op.Concat) and len(graph.values[out].shape) == 4:
            patterns = [(_Match.rope,)]
        else:
            continue
        for pattern, *args in patterns:
            m = _Match(graph, producer)
            try:
                step = pattern(m, out, *args)
                _require(not (m.used & skip or m.used & steps.keys()))
                _require(all(producer.get(v) not in m.used for v in step.inputs))
                for j in m.used:
                    for v in graph.nodes[j].outputs:
                        _require(v == out or users[v] <= m.used)
                    for effect in graph.nodes[j].effects:
                        _require(slots[effect.slot] <= m.used)
                _require(all(graph.values[v].dtype == "float64" or
                             (step.op == "rope" and v == step.inputs[1] and graph.values[v].dtype == "int64")
                             for v in step.inputs))
            except (_Mismatch, KeyError, IndexError, TypeError, ValueError):
                continue
            steps[i] = step
            skip.update(m.used - {i})
            break
    return steps, skip
