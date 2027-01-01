"""Offline package 61C acceptance tests and independent FP64 equations."""
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from statistics import median
from time import perf_counter_ns

import numpy as np
import pytest

from selkie.core_ir import (
    CoreGraph, CoreOp, CoreTensor, SymVar, TrapCode, decode_fault, is_rounding_fence,
    run_graph, verify_graph,
)
from selkie.frontend import (
    FAMILIES, default_hf_config, expected_weight_shapes, canonicalize_weight_keys,
    lower_hf_config_to_coreir, parse_hf_config,
)
from selkie.frontend.hf_coreir import _Builder, _delta_loop, _gated, _gelu, _recipes, structural_sha256


Q4 = "qwen4_35b_a3b"
INK = "inkling_2_mini"
COUNTS = dict(zip(FAMILIES, (1, 1, 1, 1, 1, 1, 2, 2, 1, 2, 1, 2, 1, 1, 1, 2, 2, 7), strict=True))


@pytest.mark.parametrize("seq", [1, 16])
@pytest.mark.parametrize("family", ["llama", "gemma2"])
def test_latency(family, seq):
    c = parse_hf_config(dict(default_hf_config(family), num_hidden_layers=80))
    _recipes.cache_clear()
    gc.enable()
    gc.collect()
    samples = []
    previous = None
    for _ in range(65):
        start = perf_counter_ns()
        # The public entry point includes a full, uncached verify_graph call.
        model = lower_hf_config_to_coreir(c, seq=seq)
        samples.append((perf_counter_ns()-start)/1e6)
        assert gc.isenabled() and model.report.ok and model is not previous
        assert previous is None or model.graph.visit_templates is not previous.graph.visit_templates
        previous = model
    cold, warm = samples[0], sorted(samples[1:])
    p95, p99 = (warm[math.ceil(q*len(warm))-1] for q in (.95, .99))
    print(f"{family} 80L seq={seq} cold={cold:.6f} median={median(warm):.6f} p95={p95:.6f} p99={p99:.6f} ms "
          f"K={len(model.stack.table)} template_node_count={model.report.template_node_count} "
          f"top_nodes={len(model.graph.nodes)}")
    assert len(model.stack.table) == COUNTS[family]
    assert cold < 5.0 and median(warm) < 2.0 and p99 < 5.0
    assert verify_graph(model.expand(), allow_boundary=False).ok


def _check_ops(g):
    assert g.visit_templates is None
    for node in g.nodes:
        assert type(node.op) is CoreOp and node.op is not CoreOp.BoundaryContractOp
        for region in node.regions:
            _check_ops(region)


@pytest.mark.parametrize("family", FAMILIES)
def test_full_depth(family):
    c = parse_hf_config(default_hf_config(family))
    shapes = expected_weight_shapes(c)
    w = canonicalize_weight_keys(c, shapes)
    assert {a.source for parts in w.parts.values() for a in parts} == set(shapes)
    model = lower_hf_config_to_coreir(c, w)
    graph, stack = model.graph, model.stack
    table = graph.visit_templates
    assert len(CoreOp) == 22
    assert len(stack.table) == table.template_count == COUNTS[family]
    assert model.report == verify_graph(graph, allow_boundary=False)
    assert verify_graph(stack.pre, allow_boundary=False).ok
    assert model.report.ok and not model.report.boundary_count
    assert len(stack.visits) == table.visit_count == (48 if family == INK else c.params["num_hidden_layers"])
    assert len({s.alias_key for s in graph.state_slots}) == len(graph.state_slots)
    for i, (v, instance) in enumerate(zip(stack.visits, table.instances, strict=True)):
        assert table.templates[v.tid].body is stack.table[v.tid]
        assert dict(instance.bindings)["pack"] == f"layers.{v.pack_id}."
        assert tuple(dict(instance.slot_bindings).values()) == v.visit_state_slots
        assert v.token_in and v.visit_state_slots and instance.visit_id == i
        body = stack.table[v.tid]
        inputs = [body.values[j].name for j in body.inputs]
        expected = tuple(f"visits.{i}.query" if k == "query" else f"layers.{v.pack_id}.{k}"
                         for k in inputs if k not in ("hidden", "previous", "rotation", "mask")
                         and not k.startswith("history."))
        assert instance.weight_ids == v.weight_ids == expected
        for a, b in zip(v.token_in, v.token_out, strict=True):
            assert b.alias_key == a.alias_key and b.version == a.version+1 and b.id > a.id
    flat = model.expand()
    _check_ops(flat)
    assert verify_graph(flat, allow_boundary=False).ok
    assert {flat.values[i].name for i in flat.inputs} - {"tokens"} == set(w.parts)
    assert {k for v in stack.visits for k in v.weight_ids} == {
        flat.values[i].name for i in flat.inputs if flat.values[i].name.startswith(("layers.", "visits."))}
    offset = len(stack.pre.nodes)
    for v in stack.visits:
        end = offset+len(stack.table[v.tid].nodes)
        consumed = {flat.values[j].name for node in flat.nodes[offset:end] for j in node.inputs
                    if flat.values[j].name.startswith(("layers.", "visits."))}
        assert consumed == set(v.weight_ids)
        offset = end
    assert offset+len(stack.post.nodes) == len(flat.nodes)
    if family == INK:
        assert [v.pack_id for v in stack.visits] == [*range(6), *list(range(6, 18))*3, *range(18, 24)]
    if family == "gpt_oss":
        assert all(v.window_kind == ("full_attention" if i%2 else "sliding_attention")
                   for i, v in enumerate(stack.visits))
        assert sum(is_rounding_fence(n) for n in flat.nodes) == 3*36
    key = next(iter(shapes))
    for bad in (dict(shapes, unknown=(1,)), {**shapes, "module."+key: shapes[key]},
                {**shapes, key: (1,)}, dict(list(shapes.items())[1:])):
        with pytest.raises(ValueError):
            canonicalize_weight_keys(c, bad)


def test_configuration_and_conservation():
    assert len(set(FAMILIES)) == 18
    c = parse_hf_config(json.dumps({"text_config": dict(default_hf_config("phi3", tiny=True),
                                                       mlp_bias=True, attention_bias=True)}), max_layers=1)
    assert "model_type" not in c.params
    with pytest.raises(TypeError):
        c.params["rope_scaling"]["type"] = "linear"
    shapes = expected_weight_shapes(c)
    w = canonicalize_weight_keys(c, {"module.transformer.language_model.backbone."+k: s for k, s in shapes.items()})
    for name, labels, sizes in (("self_attn", "qkv", (16, 8, 8)), ("mlp", ("gate", "up"), (24, 24))):
        for suffix in ("weight", "bias"):
            views = [w.parts[f"layers.0.{name}.{l}_proj.{suffix}"][0] for l in labels]
            assert len({v.source for v in views}) == 1
            raw = np.arange(sum(sizes)*3).reshape(sum(sizes), 3)
            arrays = [raw[slice(*v.rows)] for v in views]
            assert tuple(map(len, arrays)) == sizes
            assert sum(a.nbytes for a in arrays) == raw.nbytes
            np.testing.assert_array_equal(np.concatenate(arrays), raw)
    c = parse_hf_config(default_hf_config("qwen3_moe", max_layers=1))
    shapes = expected_weight_shapes(c)
    w = canonicalize_weight_keys(c, dict(reversed(shapes.items())))
    assert [a.expert for a in w.parts["layers.0.mlp.experts.up_proj.weight"]] == list(range(128))
    del shapes["model.layers.0.mlp.experts.11.up_proj.weight"]
    with pytest.raises(ValueError):
        canonicalize_weight_keys(c, shapes)
    c = parse_hf_config(default_hf_config("gemma2", max_layers=1))
    assert canonicalize_weight_keys(c, expected_weight_shapes(c)).aliases == {"lm_head.weight": "embed_tokens.weight"}


@pytest.mark.parametrize("packed", [True, False])
def test_oss_bindings(packed):
    c = parse_hf_config(dict(default_hf_config("gpt_oss", tiny=True, max_layers=1),
                             mxfp4=packed, intermediate_size=64))
    shapes = expected_weight_shapes(c)
    shapes = {k.replace(".router.", ".gate."): s for k, s in shapes.items()}
    parts = canonicalize_weight_keys(c, shapes).parts
    assert {v.source for views in parts.values() for v in views} == set(shapes)
    for key in ["self_attn.sinks", "mlp.gate.bias", "mlp.experts.down_proj.bias",
                *(f"self_attn.{l}_proj.bias" for l in "qkvo")]:
        assert "layers.0."+key in parts
    for suffix in ("weight", "bias"):
        gate, up = (parts[f"layers.0.mlp.experts.{k}_proj.{suffix}"] for k in ("gate", "up"))
        assert [a.role for a in gate] == (["blocks", "scales"] if packed and suffix == "weight" else ["weight"])
        for a, b in zip(gate, up, strict=True):
            assert a.source == b.source and (a.stride, b.stride, a.offset, b.offset) == (2, 2, 0, 1)
            shape = shapes[a.source]
            raw = np.arange(math.prod(shape), dtype=np.int64).reshape(shape)
            dense = not packed and suffix == "weight"
            assert a.axis == b.axis == (2 if dense else 1)
            assert a.transpose == b.transpose == dense
            assert a.source_shape == b.source_shape == shape
            if suffix == "weight":
                assert shape == ((6, 128, 1) if a.role == "scales" else
                                 (6, 128, 1, 16) if packed else (6, 32, 128))
            planes = [np.take(raw, range(v.offset, shape[v.axis], v.stride), axis=v.axis) for v in (a, b)]
            assert sum(x.nbytes for x in planes) == raw.nbytes
            np.testing.assert_array_equal(np.stack(planes, a.axis+1).reshape(shape), raw)
            if dense:
                for j, plane in enumerate(planes):
                    np.testing.assert_array_equal(plane.swapaxes(-1, -2), raw.transpose(0, 2, 1)[:, j::2])
    down = parts["layers.0.mlp.experts.down_proj.weight"][0]
    assert down.transpose == (not packed)
    assert down.source_shape == ((6, 32, 2, 16) if packed else (6, 64, 32))
    if packed:
        key = "model.layers.0.mlp.experts.gate_up_proj_scales"
        with pytest.raises(ValueError):
            canonicalize_weight_keys(c, {**shapes, key: (6, 64, 2)})
        del shapes[key]
        with pytest.raises(ValueError):
            canonicalize_weight_keys(c, shapes)
        with pytest.raises(ValueError):
            parse_hf_config(dict(c.to_dict(), hidden_size=31))


@pytest.mark.parametrize("overrides", [
    dict(model_type="other"), dict(hidden_size=0), dict(head_dim=3), dict(num_hidden_layers=True),
    dict(num_key_value_heads=7), dict(hidden_act="unsupported"), dict(rope_scaling={"type": "bad"}),
    dict(model_type="gpt_oss", layer_types=["unknown"]), dict(model_type=INK, loop_start=18),
    dict(model_type="deepseek_v3", n_group=7), dict(model_type="qwen3_next", linear_num_value_heads=31),
])
def test_reject_invalid(overrides):
    with pytest.raises(ValueError):
        parse_hf_config({"model_type": "llama", **overrides})


def test_hash():
    code = """from selkie.frontend import *
for f in FAMILIES:
    print(lower_hf_config_to_coreir(default_hf_config(f)).structural_sha256())
"""
    other = subprocess.check_output([sys.executable, "-c", code], text=True,
                                    env=dict(os.environ, PYTHONHASHSEED="1729")).splitlines()
    for f, sha in zip(FAMILIES, other, strict=True):
        model = lower_hf_config_to_coreir(default_hf_config(f))
        assert model.structural_sha256() == sha == structural_sha256(model.expand())
        assert len(sha) == 64 and bytes.fromhex(sha).hex() == sha
    c = default_hf_config("gemma2", max_layers=2)
    model = lower_hf_config_to_coreir(c, seq=4)
    changed = lower_hf_config_to_coreir(dict(c, rope_theta=12345.), seq=4)
    assert changed.structural_sha256() != model.structural_sha256()
    s = model.stack
    visits = tuple(replace(v, tid=1-v.tid, pack_id=v.pack_id+21) for v in s.visits)
    relabeled = replace(model, stack=replace(s, table=s.table[::-1], visits=visits))
    assert relabeled.structural_sha256() == model.structural_sha256()
    # An independently encoded flat graph fixes the domain and definition order.
    payload = [[[0, "float64", [3], "none", "UNIFORM_TG", None]], [], [0], [], [[], [], [], []]]
    digest = hashlib.sha256(b"selkie.hf.v1\0"+json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
    assert structural_sha256(CoreGraph((CoreTensor(17, "pack", (3,), "float64"),), (17,), (), (17,))) == digest


def _sigmoid(x):
    return 1/(1+np.exp(-x))


def _swish(x):
    return x*_sigmoid(x)


def _softmax(x):
    y = np.exp(x-x.max(-1, keepdims=True))
    return y/y.sum(-1, keepdims=True)


def _rms(x, w, eps):
    return x/np.sqrt((x*x).mean(-1, keepdims=True)+eps)*w


def _tanh_gelu(x):
    return .5*x*(1+np.tanh(np.sqrt(2/np.pi)*(x+.044715*x**3)))


def _rope(x, c, local=False, paired=False, positions=None):
    d = c.get("rope_dim", int(x.shape[-1]*c.get("partial_rotary_factor", 1.)))
    theta = c["rope_local_base_freq"] if local else c["rope_theta"]
    inv = np.power(theta, -np.arange(0, d, 2)/d)
    r = {} if local else c.get("rope_scaling") or {}
    kind = r.get("rope_type", r.get("type"))
    orig = r.get("original_max_position_embeddings")
    factor, amp = r.get("factor", 1), 1.
    if kind == "llama3":
        wavelength = 2*np.pi/inv
        lo, hi = r["low_freq_factor"], r["high_freq_factor"]
        a = (orig/wavelength-lo)/(hi-lo)
        inv = np.where(wavelength < orig/hi, inv, np.where(wavelength > orig/lo, inv/factor,
                                                         (1-a)*inv/factor+a*inv))
    if kind == "linear":
        inv /= factor
    if kind == "yarn":
        edges = d*np.log(orig/(2*np.pi*np.array([r["beta_fast"], r["beta_slow"]])))/(2*np.log(theta))
        if r.get("truncate", True):
            edges = np.array([np.floor(edges[0]), np.ceil(edges[1])])
        left, right = np.clip(edges, 0, d-1)
        a = np.clip((np.arange(d//2)-left)/(right-left or .001), 0, 1)
        inv *= 1-a+a/factor
        amp = (1+.1*r.get("mscale", 1)*np.log(factor))/(1+.1*r.get("mscale_all_dim", 0)*np.log(factor))
    if kind in ("longrope", "su"):
        inv /= r["long_factor"] if len(x) > orig else r["short_factor"]
        amp = np.sqrt(np.log(c["max_position_embeddings"])/np.log(orig))
    z = x[..., :d]
    adjacent = c["model_type"] == "cohere"
    a, b = (z[..., ::2], z[..., 1::2]) if paired or adjacent else np.split(z, 2, -1)
    phase = np.outer(np.arange(len(x)) if positions is None else positions, inv)
    y = (a+1j*b)*np.exp(1j*phase[:, None])*amp
    if adjacent:
        return np.concatenate((np.stack((y.real, y.imag), -1).reshape(z.shape), x[..., d:]), -1)
    return np.concatenate((y.real, y.imag, x[..., d:]), -1)


def _oss(gate, up):
    gate = gate.clip(max=7.)
    return gate/(1+np.exp(-1.702*gate))*(np.clip(up, -7., 7.)+1.)


def test_component_equations():
    rng = np.random.default_rng(52)
    g = _Builder(config=parse_hf_config({"model_type": "gpt_oss"}))
    x, y = (g.arg(k, (100,)) for k in ("x", "y"))
    a, b = rng.normal(size=(2, 100))*9
    graph = g.finish(_gelu(g, x), _gated(g, x, y))
    gelu, oss = run_graph(graph, (a, b)).outputs
    np.testing.assert_allclose(gelu, _tanh_gelu(a), atol=1e-14, rtol=0)
    np.testing.assert_allclose(oss, _oss(a, b), atol=1e-12, rtol=0)
    g = _Builder()
    shapes = ((2, 13, 3, 5), (2, 13, 3, 5), (2, 13, 3, 7), (2, 13, 3), (2, 13, 3), (2, 3, 7, 5))
    args = [g.arg(str(i), s) for i, s in enumerate(shapes)]
    graph = g.finish(*_delta_loop(g, *args))
    data = [rng.normal(0, .3, s) for s in shapes]
    got, state = run_graph(graph, data).outputs
    q, k, v, beta, gamma, carry = data
    for i in range(13):
        key = k[:, i, :, None, :]
        transition = gamma[:, i, :, None, None]*(np.eye(5)-beta[:, i, :, None, None]*key.swapaxes(-2, -1)@key)
        carry = carry@transition+beta[:, i, :, None, None]*v[:, i, :, :, None]*key
        np.testing.assert_allclose(got[:, i], (carry@q[:, i, :, :, None])[..., 0], atol=1e-14, rtol=0)
    np.testing.assert_allclose(state, carry, atol=1e-14, rtol=0)


class _Reference:
    """One sequence at a time, with serial recurrence and explicit expert dispatch."""

    def __init__(self, c, feed):
        self.c, self.f, self.feed = c, c["model_type"], feed
        self.eps = c["rms_norm_eps"]
        self.gem = self.f.startswith("gemma")
        self.offset = self.gem or self.f in ("qwen3_next", Q4)
        self.prefix = ""

    def w(self, key):
        return self.feed[self.prefix+key]

    def linear(self, x, key):
        return x@self.w(key+".weight").T+self.feed.get(self.prefix+key+".bias", 0.)

    def norm(self, x, key):
        if self.f == "cohere":
            x = x-x.mean(-1, keepdims=True)
        return _rms(x, self.w(key+".weight")+self.offset, self.eps)

    def dense(self, x, base):
        gate = self.linear(x, base+"gate_proj")
        act = _tanh_gelu(gate) if self.gem else _swish(gate)
        return self.linear(act*self.linear(x, base+"up_proj"), base+"down_proj")

    def ff(self, x):
        c, f = self.c, self.f
        if self.prefix+"mlp.gate.weight" not in self.feed:
            return self.dense(x, "mlp.")
        logits = x@self.w("mlp.gate.weight").T
        if f == "gpt_oss":
            logits += self.w("mlp.gate.bias")
        p = _sigmoid(logits) if f in (INK, "deepseek_v3") else _softmax(logits)
        out = np.zeros_like(x)
        for i, row in enumerate(x):
            scores = p[i].copy()
            if f == "deepseek_v3":
                scores += self.w("mlp.gate.e_score_correction_bias")
                groups = scores.reshape(c["n_group"], -1)
                sums = np.sort(groups)[:, -2:].sum(1)
                groups[np.argsort(-sums, kind="stable")[c["topk_group"]:]] = -np.inf
            if f == INK:
                scores += self.w("mlp.gate.bias")
            ids = np.argsort(-scores, kind="stable")[:c["num_experts_per_tok"]]
            probs = p[i, ids]
            probs = probs/probs.sum()*c.get("routed_scaling_factor", 1.)
            for j, prob in zip(ids, probs):
                def proj(y, name):
                    key = "mlp.experts."+name+"_proj."
                    bias = self.w(key+"bias")[j] if f == "gpt_oss" else 0.
                    return self.w(key+"weight")[j]@y+bias
                gate, up = proj(row, "gate"), proj(row, "up")
                if f == "gpt_oss":
                    act = _oss(gate, up)
                elif f == INK:
                    act = 7*np.tanh(gate/7)*_sigmoid(gate)*7*np.tanh(up/7)
                else:
                    act = _swish(gate)*up
                out[i] += prob*proj(act, "down")
        if f == "deepseek_v3":
            out += self.dense(x, "mlp.shared_experts.")
        if f in (Q4, "qwen3_next"):
            out += self.dense(x, "mlp.shared_expert.")*_sigmoid(self.linear(x, "mlp.shared_expert_gate"))
        return out

    def conv(self, x, key, dynamic=None):
        ink = self.f == INK
        taps = self.w(key+".weight")
        if not ink:
            taps = taps[:, 0].T
        k = len(taps)
        buf = np.pad(x, ((k-1, 0), (0, 0)))
        out = []
        for i in range(len(x)):
            rows = buf[i:i+k]
            if ink:
                rows = rows[::-1]
            coeff = taps
            if dynamic is not None:
                coeff = taps+dynamic[i].reshape(-1, k).T.repeat(self.c["head_dim"], 1)
            acc = (rows*coeff).sum(0)+self.feed.get(self.prefix+key+".bias", 0.)
            if ink:
                acc = (acc+x[i])/np.sqrt(9 if dynamic is not None else 5)
            out.append(acc)
        return np.array(out) if ink else _swish(np.array(out))

    def recurrent(self, x):
        c, t = self.c, len(x)
        ssd = self.f == "mamba2"
        base = "mixer." if ssd else "linear_attn."
        if ssd:
            h, d, n, groups = (c[k] for k in ("num_heads", "head_dim", "state_size", "n_groups"))
            z, raw, a = np.split(self.linear(x, base+"in_proj"), [h*d, -h], -1)
            y, u, r = np.split(self.conv(raw, base+"conv1d"), [h*d, h*d+groups*n], -1)
            y = y.reshape(t, h, d)
            u, r = [w.reshape(t, groups, n).repeat(h//groups, 1) for w in (u, r)]
            state = np.zeros((h, d, n))
        else:
            h, n, d, v = (c[k] for k in ("linear_num_value_heads", "linear_num_key_heads",
                                         "linear_key_head_dim", "linear_value_head_dim"))
            if self.f == Q4:
                raw, z, a, beta = [self.linear(x, base+k) for k in ("qkv", "z", "a", "b")]
            else:
                qkvz = self.linear(x, base+"in_proj_qkvz").reshape(t, n, -1)
                parts = np.split(qkvz, [d, 2*d, 2*d+h*v//n], -1)
                q, k, val, z = [w.reshape(t, -1) for w in parts]
                raw = np.hstack((q, k, val))
                ba = self.linear(x, base+"in_proj_ba").reshape(t, n, -1)
                beta, a = [w.reshape(t, h) for w in np.split(ba, 2, -1)]
            q, k, val = np.split(self.conv(raw, base+"conv1d"), [n*d, 2*n*d], -1)

            def unit(w):
                w = w.reshape(t, n, d).repeat(h//n, 1)
                return w/np.sqrt((w*w).sum(-1, keepdims=True)+self.eps)

            q, k, val = unit(q)/np.sqrt(d), unit(k), val.reshape(t, h, v)
            state = np.zeros((h, d, v))
        dt = np.logaddexp(0, a+self.w(base+"dt_bias"))
        if ssd:
            dt = np.clip(dt, *map(float, c["time_step_limit"]))
        decay = np.exp(-dt*np.exp(self.w(base+"A_log")))
        out = []
        for i in range(t):
            state *= decay[i, :, None, None]
            if ssd:
                state += dt[i, :, None, None]*y[i, :, :, None]*u[i, :, None, :]
                out.append((state*r[i, :, None, :]).sum(-1)+y[i]*self.w(base+"D")[:, None])
            else:
                diff = val[i]-(state*k[i, :, :, None]).sum(1)
                state += _sigmoid(beta[i])[:, None, None]*k[i, :, :, None]*diff[:, None, :]
                out.append((state*q[i, :, :, None]).sum(1))
        out = np.array(out)
        if ssd:
            def grouped(y):
                rows = y.reshape(t, groups, -1)
                return _rms(rows, 1., self.eps).reshape(t, -1)*self.w(base+"norm.weight")
            y = out.reshape(t, -1)
            y = grouped(y)*_swish(z) if c["norm_before_gate"] else grouped(y*_swish(z))
            return self.linear(y, base+"out_proj")
        y = _rms(out, self.w(base+"norm.weight"), self.eps)
        return self.linear(y.reshape(t, -1)*(_sigmoid(z) if self.f == Q4 else _swish(z)), base+"out_proj")

    def sparse(self, x):
        c, t = self.c, len(x)
        d, h = c["index_dim"], c["index_heads"]
        q, raw = np.split(self.linear(x, "self_attn.index_qk"), [h*d], -1)
        q = _rope(self.norm(q.reshape(t, h, d), "self_attn.index_q_norm"), c)
        pooled = raw[:t//4*4].reshape(t//4, 4, d).mean(1)
        k = _rope(self.norm(pooled, "self_attn.index_k_norm")[:, None], c,
                  positions=np.arange(t//4)*4)[:, 0]
        mask = np.tri(t, dtype=bool)
        for i in range(c["budget"], t):
            count = (i+1)//4
            scores = np.maximum(q[i]@k[:count].T, 0).sum(0)/np.sqrt(d)
            for block in np.argsort(-scores, kind="stable")[c["budget"]//4:]:
                mask[i, 4*block:4*block+4] = False
        return mask

    def attention(self, x, i):
        c, f, t = self.c, self.f, len(x)
        h, kv, d = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        scale = c.get("attention_multiplier", 1/np.sqrt(c.get("query_pre_attn_scalar", d)))
        a = "self_attn."
        local = f == "gemma3_text" and i%6 != 5
        sliding = (local or f in ("gemma2", "gpt_oss") and i%2 == 0 or f in ("mistral", "phi3")
                   or f == "qwen2" and c["use_sliding_window"] and i >= c["max_window_layers"]
                   or f == INK and i%6 != 5)
        gate = sinks = rel = None
        if f == "deepseek_v3":
            qa = self.norm(self.linear(x, a+"q_a_proj"), a+"q_a_layernorm")
            nr = c["qk_nope_head_dim"]
            qn, qr = np.split(self.linear(qa, a+"q_b_proj").reshape(t, h, -1), [nr], -1)
            low, kr = np.split(self.linear(x, a+"kv_a_proj_with_mqa"), [c["kv_lora_rank"]], -1)
            low = self.norm(low, a+"kv_a_layernorm")
            kn, v = np.split(self.linear(low, a+"kv_b_proj").reshape(t, h, -1), [nr], -1)
            kr = kr[:, None].repeat(h, 1)
            q, k = [np.concatenate((z, _rope(r, c, paired=True)), -1) for z, r in ((qn, qr), (kn, kr))]
            scale = (1+.1*np.log(c["rope_scaling"]["factor"]))**2/np.sqrt(q.shape[-1])
        elif f == INK:
            sizes = [h*d, kv*d, kv*d, h*16, h]
            q, k, v, r, sinks, gate = np.split(self.linear(x, a+"qkv_split_ogate"), np.cumsum(sizes), -1)
            rel = self.linear(r.reshape(t, h, 16), a+"relative")
            kt, vt = (None, None) if sliding else np.split(self.linear(x, a+"kv_taps"), 2, -1)
            k = self.conv(k, "key_conv", kt)
            v = self.conv(v, "value_conv", vt)
            q, k, v = [u.reshape(t, -1, d) for u in (q, k, v)]
        else:
            vals = []
            for name in "qkv":
                label = a+name
                y = self.linear(x, label+("_gate_proj" if f == Q4 and name == "q" else "_proj"))
                if name == "q" and f in ("qwen3_next", Q4):
                    y, gate = np.split(y.reshape(t, h, -1), 2, -1)
                if f == "olmo2" and name != "v":
                    y = self.norm(y, label+"_norm")
                y = y.reshape(t, -1, d)
                if name != "v":
                    if f in ("qwen3", "qwen3_moe", "qwen3_next", "gemma3_text", "cohere", Q4):
                        y = self.norm(y, label+"_norm")
                    y = _rope(y, c, local)
                vals.append(y)
            q, k, v = vals
            if f == "gpt_oss":
                sinks = np.broadcast_to(self.w(a+"sinks"), (t, h))
        k, v = [u.repeat(h//u.shape[1], 1).transpose(1, 0, 2) for u in (k, v)]
        logits = (q.transpose(1, 0, 2)@k.transpose(0, 2, 1))*scale
        if f == "gemma2":
            logits = 50*np.tanh(logits/50)
        if rel is not None:
            for j in range(t):
                width = min(j+1, rel.shape[-1])
                logits[:, j, j+1-width:j+1] += rel[j, :, :width][:, ::-1]
        mask = self.sparse(x) if f == Q4 else np.tri(t, dtype=bool)
        if sliding:
            window = c["sliding_window_size"] if f == INK else c["sliding_window"]
            mask &= ~np.tri(t, k=-window, dtype=bool)
        logits = np.where(mask, logits, -np.inf)
        if sinks is not None:
            logits = np.concatenate((logits, sinks.T[..., None]), -1)
        y = (_softmax(logits)[..., :t]@v).transpose(1, 0, 2).reshape(t, -1)
        if gate is not None:
            y *= _sigmoid(gate.reshape(t, -1))
        y = self.linear(y, a+"o_proj")
        return self.conv(y, "output_conv") if f == INK else y

    def hc(self, hidden, label):
        t, s, d = hidden.shape
        w = self.w(label+".hc_norm.weight").reshape(s, d)
        y = _rms(hidden, 1+w, self.eps).reshape(t, -1)
        gate = _sigmoid(_swish(y@self.w(label+".down").T/s)@self.w(label+".up").T)
        x = (y*gate).reshape(t, s, d).mean(1)
        alpha = None if label == "mixer" else 2*_sigmoid(y@self.w(label+".block_inject").T/s)
        return x, alpha

    def run(self, tokens):
        c, f = self.c, self.f
        x = self.w("embed_tokens.weight")[tokens].copy()
        x *= np.sqrt(c["hidden_size"]) if self.gem else c.get("embedding_multiplier", 1.)
        order = range(c["num_hidden_layers"])
        if f == Q4:
            x = np.tile(x[:, None], (1, 4, 1))
        if f == INK:
            a, b = c["loop_start"], c["loop_end"]
            order = [*range(a), *list(range(a, b))*c["loop_passes"], *range(b, len(order))]
            history, previous = [x], {}
        for v, i in enumerate(order):
            self.prefix = f"layers.{i}."
            if f == "mamba2":
                x = x+self.recurrent(self.norm(x, "norm"))
                continue
            if f == Q4:
                u, alpha = self.hc(x, "attn_hc")
                y = self.recurrent(u) if i%4 != 3 else self.attention(u, i)
                x = x+alpha[..., None]*y[:, None]
                u, alpha = self.hc(x, "mlp_hc")
                x = x+alpha[..., None]*self.ff(u)[:, None]
                continue
            if f == INK:
                sources = np.stack(history[-4:], 1)
                weights = _softmax(sources@self.feed[f"visits.{v}.query"])
                u = (weights[..., None]*sources).sum(1)
                if i in previous:
                    gate = np.tanh(self.linear(self.linear(u, "down_gate"), "up_gate"))
                    u = u+gate*(previous[i]-u)
                x = x+self.attention(self.norm(u, "attention_norm"), i)
                x = x+self.conv(self.ff(self.norm(x, "mlp_norm")), "mlp_conv")
                previous[i] = x
                history.append(x)
                continue
            post = f == "olmo2"
            u = x if post else self.norm(x, "input_layernorm")
            attn = self.recurrent(u) if f == "qwen3_next" and i%4 != 3 else self.attention(u, i)
            if post or self.gem:
                attn = self.norm(attn, "post_attention_layernorm")
            x = x+c.get("residual_multiplier", 1.)*attn
            if f != "cohere":
                u = x if post else self.norm(x, "pre_feedforward_layernorm" if self.gem else "post_attention_layernorm")
            out = self.ff(u)
            if post or self.gem:
                out = self.norm(out, "post_feedforward_layernorm")
            x = x+c.get("residual_multiplier", 1.)*out
        self.prefix = ""
        x = self.hc(x, "mixer")[0] if f == Q4 else self.norm(x, "norm")
        logits = x@self.feed.get("lm_head.weight", self.w("embed_tokens.weight")).T
        if c.get("final_logit_softcapping"):
            logits = 30*np.tanh(logits/30)
        return logits[:, :c.get("unpadded_vocab_size")]*c.get("logit_scale", 1.)/c.get("logits_scaling", 1.)


def _feeds(graph):
    rng = np.random.default_rng(6103)
    return {v.name: rng.normal(0, .19, v.shape) for v in (graph.values[i] for i in graph.inputs)
            if v.dtype in ("float64", "f32")}


def _parity(family, seq=9, **overrides):
    c = dict(default_hf_config(family, tiny=True), **overrides)
    graph = lower_hf_config_to_coreir(c, seq=seq, router_dtype="float64").expand()
    feed = _feeds(graph)
    tokens = np.arange(seq)[None]
    got = run_graph(graph, dict(feed, tokens=tokens)).outputs[0]
    want = _Reference(c, feed).run(tokens[0])[None]
    np.testing.assert_allclose(got, want, atol=1e-10, rtol=0)
    return np.max(np.abs(got-want))


@pytest.mark.parametrize("family", FAMILIES)
def test_logits(family):
    print(f"{family} parity_max_abs={_parity(family):.12g}")


def test_variants():
    _parity("qwen2", use_sliding_window=True, max_window_layers=1)
    _parity("qwen3", tie_word_embeddings=True)
    _parity("qwen3_next", num_experts=0)
    _parity("mamba2", seq=8)
    _parity("gpt_oss", mxfp4=False)
    for f in ("llama", "gemma2"):
        _parity(f, seq=1)
    r = default_hf_config("phi3", tiny=True)["rope_scaling"]
    _parity("phi3", rope_scaling=dict(r, type="su", original_max_position_embeddings=5))


@pytest.mark.parametrize("family", ["llama", "mistral", "mamba2", "qwen3_next", Q4, INK, "gpt_oss"])
def test_serving(family):
    depth = 6 if family == INK else 4
    c = default_hf_config(family, tiny=True, max_layers=depth)
    b, t = SymVar("B", 1, 3), SymVar("T", 1, 12)
    cap = 4 if family in ("mistral", "mamba2") else 10
    model = lower_hf_config_to_coreir(c, batch=b, seq=t, ring_cap=cap)
    graph = model.expand()
    assert verify_graph(graph, allow_boundary=False).ok
    assert all(s.lifetime == "episode" for s in graph.state_slots)
    if family != "mamba2":
        assert {"INDEX_BOUNDS", "SCATTER_INJECTIVE"} <= {guard.kind for guard in graph.guards}
        assert any(slot.ring_cap == cap for slot in graph.state_slots)
    feed = _feeds(graph)
    tokens = np.arange(20).reshape(2, 10)
    full = lower_hf_config_to_coreir(c, batch=2, seq=10, include_state=False).expand()
    assert not full.state_slots
    expected = run_graph(full, dict(feed, tokens=tokens)).outputs[0]
    out, state = [], {}
    for start, end in ((0, 3), (3, 7), (7, 10)):
        result = run_graph(graph, dict(feed, tokens=tokens[:, start:end], logical_pos=np.array(start)),
                           env={"B": 2, "T": end-start}, initial_state=state)
        out.append(result.outputs[0])
        state = result.state
        assert set(state) == {s.name for s in graph.state_slots}
        assert result.tokens_out == graph.tokens_out
    np.testing.assert_allclose(np.concatenate(out, 1), expected, atol=1e-12, rtol=0)
    if family == "mistral":
        assert all(v.shape[0] == cap for v in state.values())
        # Attention stores K then V in the final dimension. Compare physical wrap order.
        fresh = lower_hf_config_to_coreir(c, batch=2, seq=10).expand()
        prefill = run_graph(fresh, dict(feed, tokens=tokens)).state
        for name in state:
            np.testing.assert_allclose(state[name], prefill[name][:, [8, 9, 6, 7]].swapaxes(0, 1),
                                       atol=1e-12, rtol=0)
    trap = run_graph(graph, dict(feed, tokens=np.zeros((2, cap+1), dtype=int), logical_pos=np.array(10)),
                     env={"B": 2, "T": cap+1}, initial_state=state, trap_mode="latch")
    assert decode_fault(trap.fault_slot)[1] == TrapCode.CAPACITY_CEILING
    assert not trap.trace
    for name in state:
        np.testing.assert_array_equal(state[name], trap.state[name])


def test_symbolic_bounds_and_hash():
    c = default_hf_config("llama", max_layers=1)
    with pytest.raises(ValueError):
        lower_hf_config_to_coreir(c, seq=SymVar("T", 1, 10))
    with pytest.raises(ValueError):
        lower_hf_config_to_coreir(c, seq=SymVar("T", 1), ring_cap=12)
    left, right = (lower_hf_config_to_coreir(c, seq=SymVar(label, 1, 10), ring_cap=12)
                   for label in ("T", "sequence"))
    assert left.structural_sha256() == right.structural_sha256()


def test_explicit_policy_and_fences():
    c = default_hf_config("gpt_oss", tiny=True, max_layers=2)
    c.update(layer_types=["full_attention", "sliding_attention"], experts_per_token=1)
    m = lower_hf_config_to_coreir(c)
    assert m.config.params["num_experts_per_tok"] == 1
    assert [v.window_kind for v in m.stack.visits] == c["layer_types"]
    rounded = lower_hf_config_to_coreir(dict(c, rounding_dtype="bf16"))
    flat = rounded.expand()
    assert sum(n.op == CoreOp.QuantDequant for n in flat.nodes) == 6
    assert sum(n.op == CoreOp.Cast and is_rounding_fence(n) for n in flat.nodes) == 4
    assert rounded.structural_sha256() != m.structural_sha256()
    verify_graph(flat)


def test_oss_sinks_and_yarn():
    from selkie.frontend.hf_coreir import _attention, _rotate

    c = parse_hf_config(default_hf_config("gpt_oss", max_layers=1))
    g = _Builder(config=c)
    x = np.random.default_rng(14).normal(size=(1, 19, 3, 64))
    graph = g.finish(_rotate(g, g.arg("x", x.shape), g.iota(19), 64))
    actual = run_graph(graph, [x]).outputs[0]
    np.testing.assert_allclose(actual[0], _rope(x[0], c.to_dict()), atol=1e-12, rtol=0)

    c = parse_hf_config(default_hf_config("gpt_oss", tiny=True, max_layers=1))
    shapes = {k.removeprefix("model.layers.0."): v for k, v in expected_weight_shapes(c).items()
              if ".self_attn." in k}
    g = _Builder(shapes, c)
    graph = g.finish(_attention(g, g.arg("x", (1, 5, 32)), 3))
    feed = {v.name: np.zeros(v.shape) for v in (graph.values[i] for i in graph.inputs)}
    feed["self_attn.v_proj.bias"][:] = 1
    feed["self_attn.sinks"][:] = np.log([2., 5.])
    feed["self_attn.o_proj.weight"][:16] = np.eye(16)
    logits = run_graph(graph, feed).outputs[0]
    count = np.minimum(np.arange(1, 6), 3)[:, None]
    expected = count/(count+np.array([2., 5.]))
    np.testing.assert_allclose(logits[0, :, :16], expected.repeat(8, 1), atol=1e-12, rtol=0)


def test_bad_ring_position_and_indices_are_transactional():
    c = default_hf_config("llama", tiny=True, max_layers=1)
    graph = lower_hf_config_to_coreir(c, ring_cap=4).expand()
    feed = dict(_feeds(graph), logical_pos=np.array(-4), tokens=np.array([[0]]))
    result = run_graph(graph, feed, trap_mode="latch")
    assert decode_fault(result.fault_slot)[1] == TrapCode.INDEX_BOUNDS and not result.state
    scatter = next(i for i, n in enumerate(graph.nodes) if n.op == CoreOp.RaggedScatter)
    assert {h.kind for h in graph.guards if h.before_node == scatter} == {"INDEX_BOUNDS", "SCATTER_INJECTIVE"}
    assert scatter < next(i for i, n in enumerate(graph.nodes) if n.op == CoreOp.StateWrite)


@pytest.mark.parametrize("family", [Q4, "phi3", INK])
def test_episode_partition_invariance(family):
    c = default_hf_config(family, tiny=True, max_layers=4 if family == Q4 else 2)
    if family == Q4:
        c["budget"] = 8
    elif family == "phi3":
        c["rope_scaling"]["original_max_position_embeddings"] = 5
    else:
        c.update(loop_start=0, loop_end=2, loop_passes=3)
    model = lower_hf_config_to_coreir(c, seq=SymVar("T", 1, 10), ring_cap=10, router_dtype="float64")
    graph = model.expand()
    feed = _feeds(graph)

    def decode(width):
        outputs, state = [], {}
        for start in range(0, 21, width):
            tokens = np.arange(start, start+width)[None]
            inputs = dict(feed, tokens=tokens, logical_pos=np.array(start))
            result = run_graph(graph, inputs, env={"T": width}, initial_state=state)
            state = result.state
            outputs.append(result.outputs[0])
        return np.concatenate(outputs, axis=1), state

    many, grouped = decode(7)
    one, singles = decode(1)
    np.testing.assert_allclose(many, one, atol=1e-12, rtol=0)
    for k in singles:
        np.testing.assert_allclose(grouped[k], singles[k], atol=1e-12, rtol=0)
    if family == Q4:
        assert singles["v3.index_blocks"].shape == (3, 1, c["index_dim"])
        assert singles["v3.index_raw_tail"].shape == (1, 3, c["index_dim"])
    elif family == "phi3":
        # Ring capacity selects the long schedule for the entire episode.
        want = _Reference(c, feed).run(np.arange(21))
        np.testing.assert_allclose(one[0], want, atol=1e-12, rtol=0)
    else:
        first, repeat, last = model.stack.visits[::2]
        assert not any(k.endswith("down_gate.weight") for k in first.weight_ids)
        assert "layers.0.down_gate.weight" in repeat.weight_ids
        for v in (first, repeat, last):
            assert set(v.visit_state_slots) <= singles.keys()
        assert len(set(first.visit_state_slots+repeat.visit_state_slots+last.visit_state_slots)) == 15
        assert not np.array_equal(singles["v0.kv"], singles["v2.kv"])


@pytest.mark.parametrize("family", ["mamba2", "qwen3_next", Q4])
def test_negative_position_recurrent_only(family):
    c = default_hf_config(family, tiny=True, max_layers=1)
    graph = lower_hf_config_to_coreir(c, ring_cap=4).expand()
    assert not any(slot.name.endswith(".kv") for slot in graph.state_slots)
    feed = dict(_feeds(graph), logical_pos=np.array(-1), tokens=np.array([[1]]))
    result = run_graph(graph, feed, trap_mode="latch")
    assert decode_fault(result.fault_slot)[1] == TrapCode.INDEX_BOUNDS
    assert not result.state and result.tokens_out == graph.tokens_in


def test_reference_yarn_edges_and_cohere_pairs():
    from selkie.frontend.hf_coreir import _frequencies, _rotate

    c = default_hf_config("gpt_oss")
    assert c["rope_scaling"]["truncate"] is False
    edges = np.log(4096/(2*np.pi*np.array([32., 1.]))) * 32/np.log(150000.)
    normal = 150000.**(-np.arange(32)/32)
    for truncate in (False, True):
        c["rope_scaling"]["truncate"] = truncate
        inv, amp = _frequencies(c, 64)
        left, right = (np.floor(edges[0]), np.ceil(edges[1])) if truncate else edges
        expected = normal*np.interp(np.arange(32), [left, right], [1., 1/32])
        np.testing.assert_allclose(inv, expected, atol=1e-16, rtol=0)
        assert abs(amp-(1+.1*np.log(32))) < 1e-15

    c = parse_hf_config(default_hf_config("cohere", tiny=True, max_layers=1))
    g = _Builder(config=c)
    x = np.array([[[[2., -5., 7., 3., 13., -9., 11., 1.]]]])
    result = _rotate(g, g.arg("x", x.shape), g.iota(1, 1), 8, interleaved=True)
    actual = run_graph(g.finish(result), [x]).outputs[0]
    a, b = x[..., ::2], x[..., 1::2]
    angle = c.params["rope_theta"]**(-np.arange(4)/4)
    expected = np.empty_like(x)
    expected[..., ::2] = a*np.cos(angle)-b*np.sin(angle)
    expected[..., 1::2] = b*np.cos(angle)+a*np.sin(angle)
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)


def test_weight_map_validation_and_format_selection():
    c = parse_hf_config(default_hf_config("gpt_oss", tiny=True, max_layers=1))
    packed = canonicalize_weight_keys(c, expected_weight_shapes(c))
    dense = canonicalize_weight_keys(c, expected_weight_shapes(c, mxfp4=False))
    for weights, enabled in ((dense, False), (packed, True)):
        model = lower_hf_config_to_coreir(c, weights)
        assert model.config.params["mxfp4"] is enabled
        assert ("MXFP4" in model.mechanics) is enabled
        assert any(n.op == CoreOp.QuantDequant for n in model.expand().nodes) is enabled
    key = "layers.0.mlp.experts.gate_proj.weight"
    a, b = packed.parts[key]
    for views in ((), (a,), (a, a), (b, a), (replace(a, role="weight"), b),
                  (replace(a, offset=1), b), (replace(a, stride=3), b), (replace(a, axis=2), b),
                  (replace(a, source_shape=(1,)), b), (replace(a, transpose=True), b)):
        invalid = replace(packed, parts={**packed.parts, key: views})
        with pytest.raises(ValueError):
            lower_hf_config_to_coreir(c, invalid, verify=False)
    invalid = replace(dense, parts={**dense.parts, key: (replace(dense.parts[key][0], transpose=False),)})
    with pytest.raises(ValueError):
        lower_hf_config_to_coreir(c, invalid)


def test_ssd_clipping_and_grouped_norm():
    assert default_hf_config("mamba2")["norm_before_gate"] is False
    assert parse_hf_config(dict(model_type="mamba2", architectures=["Mamba2ForCausalLM"],
                                norm_before_gate=True)).params["norm_before_gate"] is False
    assert parse_hf_config(dict(model_type="mamba2", norm_before_gate=True)).params["norm_before_gate"] is True
    for before in (True, False):
        _parity("mamba2", seq=8, norm_before_gate=before, time_step_limit=[.68, .7])
    for limits in ((1, 0), (-1, 1), (0,), (0, "bad")):
        with pytest.raises(ValueError):
            parse_hf_config(dict(model_type="mamba2", time_step_limit=limits))


def test_active_vocabulary():
    c = default_hf_config(INK, tiny=True, max_layers=1)
    for size in (0, 32, -1, 1.5, True):
        with pytest.raises(ValueError):
            parse_hf_config(dict(c, unpadded_vocab_size=size))
    c.update(unpadded_vocab_size=29)
    graph = lower_hf_config_to_coreir(c).expand()
    feed = _feeds(graph)
    logits = run_graph(graph, dict(feed, tokens=np.array([[28]]))).outputs[0]
    assert logits.shape == (1, 1, 29)
    for invalid in (29, 30):
        failed = run_graph(graph, dict(feed, tokens=np.array([[invalid]])), trap_mode="latch")
        assert decode_fault(failed.fault_slot)[1] == TrapCode.INDEX_BOUNDS and not failed.state
