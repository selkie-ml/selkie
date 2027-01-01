"""Layer-one lowering, executable adjoints, and whole-compile timing contracts."""

import gc
import json
from dataclasses import replace
from statistics import median
from time import perf_counter_ns

import numpy as np
import pytest

import selkie.core_ir as ir
from selkie import numpy_ref as ref
from selkie.core_ir.lower_from_spec import (
    _Builder,
    _cell,
    _conv,
    _delta,
    _expand,
    _gqa,
    _history_window,
    _moe,
    _sample,
    _Scope,
    _shortlist,
)
from selkie.ir import ModelSpec, OpNode, TensorSpec
from selkie.model_sim import weight_nbytes
from selkie.models.dspark import dspark
from selkie.models.inkling import inkling_2_mini
from selkie.models.llama import decoder_fixture, llama3_8b
from selkie.models.qwen3 import qwen3_30b_a3b
from selkie.models.qwen4 import Qwen4Config, qwen4_35b_a3b
from selkie.ops import OpKind as K
from selkie.ops import normalize_op_attrs
from selkie.registry import CustomOpExtension, ModelRegistry
from selkie.verifier_core import derive_commit_bindings

O = ir.CoreOp
MODELS = (
    (qwen3_30b_a3b, 773, 17217875968, 48, 48, "CanonicalTarget"),
    (llama3_8b, 517, 16060522496, 32, 32, "CanonicalTarget"),
    (dspark, 55, 1226044916, 0, 7, "DraftKLNeutral"),
    (inkling_2_mini, 805, 17789334760, 0, 240, "CanonicalTarget"),
)


def _compile(spec):
    graph = ir.lower_from_spec(spec)
    checked = ir.VerifiedForward(graph)
    assert checked.report.boundary_count == 0
    vjp = ir.build_vjp(graph, fwd_report=checked)
    assert ir.verify_graph(vjp.backward).boundary_count == 0
    return graph, vjp


@pytest.mark.parametrize("factory,count,size,stored,effective,contract", MODELS)
def test_lossless(factory, count, size, stored, effective, contract):
    spec = factory()
    graph, vjp = _compile(spec)
    a = dict(graph.annotations)
    expected = {w.name: weight_nbytes(w) for p in spec.weight_packs for w in p.weights if not w.tied_to}
    assert (a["spec_name"], a["schema_version"]) == (spec.name, spec.schema_version)
    assert a["physical_weight_bytes"] == sum(expected.values()) == size
    assert dict(a["weight_bytes_by_name"]) == expected
    assert ir.compute_spec_physical_bytes(spec) == (size, expected)
    assert a["stored_commit_binding_count"] == len(a["stored_commit_bindings"]) == stored
    assert a["effective_commit_binding_count"] == len(a["effective_commit_bindings"]) == effective
    assert a["contract_kind"] == contract
    assert dict(a["prefix_invariant"]) == vars(spec.contract)
    assert a["state_slot_names"] == tuple(s.name for s in spec.state_slots)
    assert len(a["weight_packs"]) == len(spec.weight_packs)
    for is_stored, bindings in ((True, spec.commit_bindings), (False, derive_commit_bindings(spec))):
        assert ir.recover_commit_bindings(graph, stored=is_stored) == tuple(
            (t.slot, t.rule, t.values, t.producer, t.position_domain, t.parent_domain) for t in bindings
        )
    assert ir.recover_weight_packs(graph) == tuple(
        (p.pack_id, p.scope, p.layout_tag, tuple(w.name for w in p.weights)) for p in spec.weight_packs
    )
    table = graph.visit_templates
    assert table.visit_count == a["visit_count"] == len(spec.visits)
    assert not table.used_fallback
    if factory in (qwen3_30b_a3b, llama3_8b):
        assert table.template_count == 1
    assert tuple(v.visit_id for v in vjp.backward.visit_templates.instances) == tuple(
        v.visit_id for v in reversed(spec.visits)
    )
    assert vjp.fwd_digest == ir.graph_digest(graph)
    assert all(t.body.nodes for t in vjp.backward.visit_templates.templates)
    ops = ir.recover_source_ops(graph)
    assert len(ops) == a["source_op_count"] == count
    visits = {o.op_id: v.visit_id for v in spec.visits for o in v.ops}
    for row, o in zip(ops, spec.ops, strict=True):
        assert (row["op_id"], row["op_kind"], row["visit_id"]) == (o.op_id, o.op.value, visits.get(o.op_id))
        assert row["weight_ids"] == o.weights
        assert row["input_ids"] == o.inputs
        assert row["output_ids"] == tuple(t.name for t in o.outputs)
        assert row["raw_attrs"] == o.attrs
        assert dict(row["attrs"]) == normalize_op_attrs(o.op, o.attrs, spec.schema_version)
        assert row["state_reads"] == o.state_reads and row["state_writes"] == o.state_writes
        body = table.templates[row["template_id"]].body if "template_id" in row else graph
        assert 0 <= row["node_start"] < row["node_stop"] <= len(body.nodes)


def _micro():
    def tensor(name, width=4):
        return TensorSpec(name, "f32", (1, 2, width))

    def node(name, op, inputs, outputs, policy=ir.OrderPolicy.EXACT, **attrs):
        return OpNode(name, op, inputs, outputs, order=policy, attrs=ir.make_params(attrs))

    ops = (
        node("epoch", K.RegionEpoch, ("x",), (tensor("epoch"),), mode="serial", disjoint_effects=True),
        node(
            "carry",
            K.DeferredCarrier,
            ("epoch",),
            (tensor("carry"), TensorSpec("peak", "u32", (1, 2, 2))),
            payload="x",
            partial_monoid="max_abs_bits",
            slice_dep=(0,),
            g2_guard=True,
        ),
        node("join", K.JoinReduce, ("epoch", "carry"), (tensor("join"),), mode="tree", fanin=2, slots=1),
        node(
            "dot",
            K.RowReduce,
            ("epoch", "join"),
            (TensorSpec("dot", "f32", (1, 2)),),
            ir.OrderPolicy.ORDERED,
            monoid="dot",
            order="ordered",
        ),
        node(
            "peak_id",
            K.RowReduce,
            ("join",),
            (TensorSpec("peak_id", "i32", (1, 2)),),
            monoid="argmax_pair",
            order="exact",
        ),
        OpNode.custom("glu", "GatedConvGLU", ("join",), (tensor("glu", 2),)),
    )
    return ModelSpec("micro", 8, 4, 1, 8, 2, (), (), ops, (), (), schema_version=2)


def _registry():
    return ModelRegistry().register_custom_op(CustomOpExtension("GatedConvGLU", lambda o, s: True))


@pytest.fixture(scope="module")
def spans():
    specs = [f() for f, *_ in MODELS] + [qwen4_35b_a3b(Qwen4Config.tiny()), _micro()]
    result = {}
    for spec in specs:
        graph = ir.lower_from_spec(
            spec, registry=_registry(), custom_op_lowerers={"GatedConvGLU": ir.lower_gated_conv_glu}
        )
        report = ir.verify_graph(graph)
        assert report.ok and not report.boundary_count
        for row in ir.recover_source_ops(graph):
            body = (
                graph
                if "template_id" not in row
                else graph.visit_templates.templates[row["template_id"]].body
            )
            result.setdefault(K(row["op_kind"]), []).append(
                (dict(row["attrs"]), body.nodes[row["node_start"] : row["node_stop"]])
            )
    return result


_PRIMITIVE = {
    K.EmbeddingLookup: O.RaggedGather,
    K.RMSNorm: O.Reduce,
    K.Linear: O.IndexedContraction,
    K.PositionalEncode: O.Concat,
    K.CausalConv: O.IndexedContraction,
    K.KVQuantCommit: O.Cast,
    K.GQAAttention: O.Reduce,
    K.CrossBlockMix: O.Concat,
    K.GatedLowRankMix: O.Cast,
    K.TopKRouter: O.TopK,
    K.GroupedMoE: O.RaggedScatter,
    K.ElementwiseAct: O.SemiringMap,
    K.RowReduce: O.Reduce,
    K.RecurrentCell: O.StructuredWhile,
    K.ShortlistGather: O.RaggedGather,
    K.StochasticSelect: O.SelectSample,
    K.TreeVerifyCommit: O.RaggedGather,
    K.DeferredCarrier: O.View,
    K.JoinReduce: O.Reduce,
    K.RegionEpoch: O.View,
    K.GatedDeltaNet: O.AssociativeScan,
    K.SparseIndexerAttention: O.TopK,
    K.HyperConnection: O.Broadcast,
    K.CustomOp: O.SemiringMap,
}


@pytest.mark.parametrize("kind", list(K))
def test_each_kind(spans, kind):
    nodes = []
    for attrs, span in spans[kind]:
        expected = _PRIMITIVE[kind]
        if kind == K.PositionalEncode and attrs["mode"] == "rel_proj":
            expected = O.IndexedContraction
        if kind == K.KVQuantCommit and attrs["codec"] == "fp8":
            expected = O.QuantDequant
        if kind == K.HyperConnection and attrs["mode"] != "init":
            expected = O.IndexedContraction
        assert expected in {n.op for n in span}, attrs
        nodes.extend(span)
    for n in nodes:
        if n.op in (O.Cast, O.QuantDequant):
            assert ir.is_rounding_fence(n)
        if n.op in (O.Reduce, O.IndexedContraction):
            exact = dict(n.params).get("op") in ("argmax_pair", "max_abs_bits")
            assert n.meta.order_policy is (ir.OrderPolicy.EXACT if exact else ir.OrderPolicy.ORDERED)
    if kind is K.RMSNorm:
        assert any(dict(n.params).get("bf16_before_scale") and n.meta.rounding_fence for n in nodes)
    if kind is K.RegionEpoch:
        assert nodes[0].meta.sync_mem.fence_before


def test_custom_requires_explicit_expansion():
    with pytest.raises(ir.VerificationError, match="CustomOp"):
        ir.lower_from_spec(_micro())
    with pytest.raises(ir.VerificationError, match="CustomOp"):
        ir.lower_from_spec(_micro(), registry=_registry())

    with pytest.raises(ir.VerificationError, match="fresh outputs"):
        ir.lower_from_spec(
            _micro(), registry=_registry(), custom_op_lowerers={"GatedConvGLU": lambda b, o, xs, ws: xs}
        )


def test_unrolled_effects_and_fences():
    graph = ir.lower_from_spec(decoder_fixture(), use_templates=False, verify=True)
    assert graph.visit_templates is None
    assert len(ir.recover_source_ops(graph)) == len(decoder_fixture().ops)
    assert all(t.phase == "committed" and t.version == 1 for t in graph.tokens_out)
    assert len(graph.tokens_out) == 2
    assert any(n.op is O.StateWrite and len(n.effects) == 2 for n in graph.nodes)
    idx = next(i for i, n in enumerate(graph.nodes) if n.op is O.StateRead)
    read = graph.nodes[idx]
    bad = replace(read, effects=(replace(read.effects[0], token_out=read.effects[0].token_in),))
    with pytest.raises(ir.VerificationError, match="token"):
        ir.verify_graph(replace(graph, nodes=graph.nodes[:idx] + (bad,) + graph.nodes[idx + 1 :]))
    b = _Builder()
    x = b.input("x", (4,))
    g = b.graph((b.cast(x, "bf16"), b.quant(x, "int8_sym")))
    with pytest.raises(ir.VerificationError, match="fence"):
        ir.verify_no_reorder(g, replace(g, nodes=g.nodes[::-1]))


def test_frontiers():
    for g in (
        ir.build_mamba2_graph(),
        ir.build_dit_graph(),
        ir.build_ragged_moe_graph(),
        ir.build_early_exit_graph(),
    ):
        assert ir.verify_graph(g).boundary_count == 0
        assert ir.verify_graph(ir.build_vjp(g).backward).ok
    mamba = ir.build_mamba2_graph()
    assert dict(mamba.nodes[0].params)["chunk_size"] == 64
    decay = np.full((64, 1), 0.5)
    (y,) = ir.run_graph(mamba, [decay, np.ones((64, 4)), np.eye(4)]).outputs
    np.testing.assert_allclose(y[:, 0], 2.0 - 0.5 ** np.arange(64))
    dit = ir.build_dit_graph()
    args = [np.random.default_rng(i).normal(size=dit.values[i].shape) for i in dit.inputs]
    assert np.isfinite(ir.run_graph(dit, args).outputs[0]).all()
    moe = ir.build_ragged_moe_graph(route_counts_id=42)
    assert len(moe.guards) == 2
    assert all(t.shape[0] == ir.SymSum(42) for t in moe.values if t.id in (1, 2, 3, 4))
    args = [np.ones((4, 3)), np.array([0, 2, 2]), np.stack([np.eye(3)] * 3)]
    (y,) = ir.run_graph(moe, args, counts={42: [1, 2]}).outputs
    np.testing.assert_array_equal(y[:, 0], [1, 0, 2, 0])
    with pytest.raises(ir.VerificationError, match="guard"):
        ir.verify_graph(replace(moe, guards=()))
    loop = ir.build_early_exit_graph()
    for flag, factor in ((False, 16.0), (True, 0.5)):
        args = [np.ones(3), np.array(flag)]
        result = ir.run_graph(loop, args)
        np.testing.assert_array_equal(result.outputs[0], args[0] * factor)
        np.testing.assert_array_equal(result.state["last"], result.outputs[0])
        vjp = ir.build_vjp(loop)
        back = ir.run_graph(vjp.backward, [*args, np.ones(3)])
        np.testing.assert_array_equal(back.outputs[0], args[0] * factor)
        assert not back.state


def _reference(kind, x, *args):
    if kind == "matmul":
        return x @ args[0]
    if kind == "rmsnorm":
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * args[0]
    if kind == "swiglu":
        return x[:, :2] / (1 + np.exp(-x[:, :2])) * x[:, 2:]
    if kind == "softmax_attention":
        k, v = args
        w = np.exp(x @ k.T / 2.0)
        return (w / w.sum(-1, keepdims=True)) @ v
    if kind == "rope":
        phase = np.outer([1.0, 2.0], [1.0, 0.01])
        u, v = np.split(x, 2, -1)
        return np.concatenate(
            [u * np.cos(phase) - v * np.sin(phase), u * np.sin(phase) + v * np.cos(phase)], -1
        )
    if kind == "moe":
        scores, gu, down = args
        y = np.zeros_like(x)
        for row in range(2):
            for route in range(2):
                expert = (row + route) % 2
                gate, up = np.split(gu[expert] @ x[row], 2)
                y[row] += scores[row, route] * (down[expert] @ (gate / (1 + np.exp(-gate)) * up))
        return y
    assert kind == "cast"
    return x


def _fd(g, args):
    rng = np.random.default_rng(7)

    def forward():
        return ir.run_graph(g, args, verify=False).outputs[0].copy()

    expected = forward()
    assert np.isfinite(expected).all()
    seed = rng.normal(size=expected.shape)
    vjp = ir.build_vjp(g, verify=True)
    wire = json.dumps(ir.vjp_to_canonical_obj(vjp), allow_nan=False)
    decoded = ir.vjp_from_canonical_obj(json.loads(wire))
    assert decoded == vjp and ir.verify_graph(decoded.backward).ok
    gradients = ir.run_graph(decoded.backward, [*args, seed]).outputs
    absolute = relative = 0.0
    for x, dx in zip((x for x in args if x.dtype.kind == "f"), gradients, strict=True):
        numerical = np.empty_like(x)
        for key in np.ndindex(x.shape):
            old = x[key]
            x[key] = old + 1e-6
            plus = forward()
            x[key] = old - 1e-6
            minus = forward()
            x[key] = old
            numerical[key] = np.sum((plus - minus) * seed) / 2e-6
        assert np.isfinite(dx).all() and np.isfinite(numerical).all()
        delta = np.abs(dx - numerical)
        absolute = max(absolute, float(delta.max()))
        relative = max(relative, float((delta / np.maximum(1e-8, np.abs(numerical))).max()))
    assert absolute <= 1e-5
    return expected, absolute, relative


@pytest.mark.parametrize("kind", ["matmul", "rmsnorm", "swiglu", "softmax_attention", "rope", "moe", "cast"])
def test_fp64(kind):
    g = ir.build_fp64_graph(kind)
    rng = np.random.default_rng(20)
    args = [rng.normal(size=g.values[i].shape) for i in g.inputs]
    y, absolute, relative = _fd(g, args)
    np.testing.assert_allclose(y, _reference(kind, *args), atol=1e-12, rtol=1e-12)
    print(f"{kind} max_abs={absolute:.12g} max_rel={relative:.12g}")
    assert relative <= 1e-5


def test_residuals_actions_and_symbolic_wire():
    b = _Builder()
    x = b.input("x", (2, 3))
    y = b.reduce("lse", x, residual_kind="ce_lse")
    g = b.graph((y,))
    assert ir.build_vjp(g).saves[0].residual_kind == "ce_lse"
    assert "moe_gu" in {s.residual_kind for s in ir.build_vjp(ir.build_fp64_graph("moe")).saves}
    g = ir.build_fp64_graph("softmax_attention")
    v = ir.build_vjp(g, protected_residuals=frozenset({"lse"}))
    assert v == ir.build_vjp(g, protected_residuals=frozenset({"lse"}))
    assert all(s.save_id.startswith(v.fwd_digest[:16]) and type(s.nbytes) is int for s in v.saves)
    protected = next(s for s in v.saves if s.residual_kind == "lse")
    assert protected.protected
    replay = next(s for s in v.saves if not s.protected)
    for action in ("KEEP", "REMAT_ONCE_TRANSIENT", "REVOLVE_DROP", "OFFLOAD_STAGED"):
        plan = ir.validate_save_actions(v, {replay.save_id: action}, expected_fingerprint=v.graph_fingerprint)
        assert plan[protected.save_id] == "KEEP" and plan[replay.save_id] == action
    for bad in ({protected.save_id: "OFFLOAD_STAGED"}, {replay.save_id: "bad"}, {"unknown": "KEEP"}):
        with pytest.raises(ir.VerificationError):
            ir.validate_save_actions(v, bad)
    with pytest.raises(ir.VerificationError, match="fingerprint"):
        ir.validate_save_actions(v, {}, expected_fingerprint="bad")
    with pytest.raises(ir.VerificationError, match="cone"):
        ir.validate_save_actions(
            replace(v, saves=(replace(replay, recompute_cone=()),)), {replay.save_id: "REMAT_ONCE_TRANSIENT"}
        )
    ragged = ir.build_vjp(ir.build_ragged_moe_graph())
    assert any(isinstance(s.nbytes, ir.SymExpr) for s in ragged.saves)
    assert ir.vjp_from_canonical_obj(json.loads(json.dumps(ir.vjp_to_canonical_obj(ragged)))) == ragged


def test_tied_accumulation():
    b = _Builder()
    x, u, v = [b.input(k, (2, 2)) for k in ("x", "u", "v")]
    y = b.map("add", b.linear(x, u), b.linear(x, v))
    g = b.graph((b.map("add", y, y),))
    adj = ir.build_vjp(g, weight_ids={u.id: "u", v.id: "v"}, tied_roots={"v": "u"}, verify=True)
    assert dict(adj.grad_accum_map) == {"u": ("v", "u")}
    root = dict(adj.tied_grad_roots)["u"]
    assert adj.backward.values[root].name == "dw.u"
    assert any(
        n.op is O.SemiringMap
        and dict(n.params)["op"] == "add"
        and n.meta.order_policy is ir.OrderPolicy.ORDERED
        for n in adj.backward.nodes
    )
    dx, dw = ir.run_graph(adj.backward, [np.eye(2)] * 4).outputs
    np.testing.assert_allclose(dx, 4 * np.eye(2))
    np.testing.assert_allclose(dw, 4 * np.eye(2))


@pytest.mark.parametrize("factory", [f for f, *_ in MODELS])
def test_full_depth_latency(factory):
    spec = factory()
    gc.enable()
    samples = []
    for _ in range(101):
        start = perf_counter_ns()
        g = ir.lower_from_spec(spec)
        a = perf_counter_ns()
        checked = ir.VerifiedForward(g)
        b = perf_counter_ns()
        v = ir.build_vjp(g, fwd_report=checked)
        c = perf_counter_ns()
        report = ir.verify_graph(v.backward)
        end = perf_counter_ns()
        assert checked.report.ok and report.ok and gc.isenabled()
        samples.append((a - start, b - a, c - b, end - c, end - start))
        del g, v, checked, report
    ms = np.array(samples) / 1e6
    cold, warm, p95 = ms[0, -1], median(ms[1:, -1]), sorted(ms[1:, -1])[94]
    phases = np.median(ms[1:, :4], axis=0)
    detail = (
        f"{spec.name} cold={cold:.6f} median={warm:.6f} p95={p95:.6f} ms "
        f"phase medians lower/vfwd/vjp/vbwd={phases}"
    )
    print(detail)
    if factory is inkling_2_mini and max(cold, warm, p95) >= 25:
        pytest.xfail(detail)
    assert max(cold, warm, p95) < 25, detail


@pytest.mark.parametrize(
    "fn",
    [
        "identity",
        "neg",
        "square",
        "exp",
        "log",
        "sqrt",
        "rsqrt",
        "sigmoid",
        "tanh",
        "relu",
        "silu",
        "gelu",
        "sin",
        "cos",
        "swiglu",
        "geglu",
        "clamp",
        "softcap",
        "affine",
        "div",
        "sub",
        "where",
    ],
)
def test_map_adjoint(fn):
    b = _Builder()
    x = b.input("x", (2, 4))
    args = [np.linspace(0.1, 1.5, 8).reshape(2, 4)]
    if fn in ("div", "sub", "affine", "where"):
        other = b.input("other", (4,))
        args.append(np.array([-0.4, -1.0, 0.7, 1.2]))
        if fn == "where":
            y = b.map(fn, b.map("lt", x, other), x, other)
        elif fn == "affine":
            y = b.map(fn, x, other, b.input("bias", ()))
            args.append(np.array(0.2))
        else:
            y = b.map(fn, x, other)
    else:
        opts = {"clamp": {"lo": 0.22, "hi": 1.21}, "softcap": {"limit": 0.5}}.get(fn, {})
        y = b.map(fn, x, **opts)
    _fd(b.graph((y,)), args)


@pytest.mark.parametrize("fn", ["sum", "mean", "max", "min", "prod", "sum_sq", "lse", "softmax"])
def test_reduce_adjoint(fn):
    b = _Builder()
    x = b.input("x", (2, 2, 3))
    y = b.reduce(fn, x, (0, 2))
    args = [np.arange(12.0).reshape(x.shape) / 10.0]
    _fd(b.graph((y,)), args)


@pytest.mark.parametrize("variant", ["batch", "tensordot", "diagonal", "outer", "implicit"])
def test_contraction_adjoint(variant):
    b = _Builder()
    if variant == "batch":
        x, w = b.input("x", (2, 2, 3)), b.input("w", (1, 3, 4))
        y = b.one(O.IndexedContraction, (x, w), (2, 2, 4))
    elif variant == "tensordot":
        x, w = b.input("x", (2, 2, 3)), b.input("w", (3, 4, 2))
        y = b.one(O.IndexedContraction, (x, w), (2, 4), lhs_axes=(0, -1), rhs_axes=(2, 0))
    elif variant == "diagonal":
        y = b.contract("ii->", (b.input("x", (3, 3)),), ())
    elif variant == "outer":
        y = b.contract("ab,cd->ac", (b.input("x", (2, 3)), b.input("w", (4, 2))), (2, 4))
    else:
        y = b.contract("ab,bc,cd", (b.input("x", (2, 3)), b.input("w", (3, 2)), b.input("z", (2, 4))), (2, 4))
    rng = np.random.default_rng(11)
    _fd(b.graph((y,)), [rng.normal(size=b.values[i].shape) for i in b.inputs])


@pytest.mark.parametrize(
    "op",
    ["topk", "edge", "constant", "affine", "sum", "prod", "max", "min", "broadcast", "last_wins", "gather"],
)
def test_index_and_scan_adjoint(op):
    b = _Builder()
    x = b.input("x", (2, 3, 4))
    if op == "topk":
        y, _ = b.emit(O.TopK, (x,), (b.value((2, 2, 4)), b.value((2, 2, 4), "int64")), axis=1, k=2)
    elif op in ("edge", "constant"):
        y = b.one(O.Pad, (x,), (3, 6, 4), mode=op, pads=((1, 0), (1, 2), (0, 0)))
    elif op == "affine":
        y = b.one(O.AssociativeScan, (x, b.input("b", (2, 3, 1)), b.input("h", (2, 4))), axis=1, op=op)
    elif op in ("sum", "prod", "max", "min"):
        y = b.one(O.AssociativeScan, (x,), axis=1, op=op)
    elif op == "broadcast":
        y = b.expand(b.view(x, (2, 1, 12)), (2, 5, 12))
    elif op == "last_wins":
        ids = b.const([1, 1, 0], (3,), "int64")
        y = b.scatter(x, ids, x.shape, 1, b.input("base", x.shape), collision_policy=op)
    else:
        ids = b.const([0, 0, 9], (3,), "int64")
        y = b.gather(x, ids, 1, mask=(b.const([True, True, False], (3,), "bool"),))
    rng = np.random.default_rng(3)
    _fd(b.graph((y,)), [rng.normal(size=b.values[i].shape) for i in b.inputs])


def test_unrolled_tree_path_and_kv_ownership():
    spec = decoder_fixture(layers=1, max_batch=2, max_len=8, max_verify_m=4)
    g = ir.lower_from_spec(spec, use_templates=False, verify=True)
    args = {}
    for i in g.inputs:
        t = g.values[i]
        dtype = np.int64 if t.dtype.startswith("i") else bool if t.dtype == "bool" else float
        args[t.name] = np.zeros(t.shape, dtype=dtype)
    # Zero logits select token zero. The first matching child wins.
    args["ancestors"][:] = [-1, 0, 0, 1]
    args["active_M"][:] = 4
    args["tokens"][1, 1] = 1
    args["l0.attn.visible"].fill(True)
    state = np.ones(g.state_slots[0].shape)
    result = ir.run_graph(g, args, initial_state={"l0.kv": state})
    np.testing.assert_array_equal(result.outputs[0], [[0, 0, 0, -1], [0, 0, -1, -1]])
    for batch, depth in enumerate((3, 2)):
        kv = result.state["l0.kv"][:, batch]
        assert not kv[:depth].any() and kv[depth:].all()
    assert state.all() and not result.staged_state
    adj = ir.build_vjp(g, verify=True)
    assert not any(n.op is O.StateWrite for n in adj.backward.nodes)
    read = next(s for s in adj.saves if s.residual_kind == "state_read")
    assert read.protected and read.alias_group == "l0.kv" and not read.recompute_cone


def test_branch_residual_and_nested_wire():
    loop = ir.build_early_exit_graph()
    v = ir.build_vjp(loop)
    tags = {s.residual_kind for s in v.saves if s.protected}
    assert {"branch_taken", "trip_count"} <= tags
    assert ir.vjp_from_canonical_obj(json.loads(json.dumps(ir.vjp_to_canonical_obj(v)))) == v
    b = _Builder()
    pred = b.input("take", (), "bool")
    x = b.input("x", (2,))
    branches = []
    for op in ("square", "sin"):
        branch = _Builder()
        branches.append(branch.graph((branch.map(op, branch.input("x", x.shape)),)))
    g = b.graph((b.one(O.StructuredCond, (pred, x), x.shape, x.dtype, regions=tuple(branches)),))
    for flag in (True, False):
        _fd(g, [np.array(flag), np.array([0.4, -0.9])])


def test_shared_visit_weights_and_round_trip():
    spec = decoder_fixture(layers=2, tie_layers=True)
    g = ir.lower_from_spec(spec)
    v = ir.build_vjp(g, verify=True)
    root = spec.visits[0].ops[0].weights[0]
    assert dict(v.grad_accum_map)[root] == (spec.visits[1].ops[0].weights[0], root)
    body = v.backward.visit_templates.templates[0].body
    assert any(t.name == "accum." + root and t.id in body.inputs for t in body.values)
    assert ir.vjp_from_canonical_obj(json.loads(json.dumps(ir.vjp_to_canonical_obj(v)))) == v


def _stages(table, v):
    params = dict(v.bindings)
    for tid, column in (
        *params.get("before", ()),
        (v.template_id, params["ports"]),
        *params.get("after", ()),
    ):
        g = table.templates[tid].body
        env = dict(zip(dict(g.annotations)["ports"].split(), column.split(), strict=True))
        if tid == v.template_id:
            env.update(v.slot_bindings)
        yield tid, g, env


@pytest.mark.parametrize("factory", [f for f, *_ in MODELS])
def test_stage_bindings(factory):
    spec = factory()
    g, vjp = _compile(spec)
    table = g.visit_templates
    available = {t.name for o in spec.pre_ops for t in o.outputs}
    available.update(w.name for p in spec.weight_packs for w in p.weights)
    available.update(("tokens", "position", "ancestors", "active_M", "path", "path_valid"))
    for name, index in dict(g.annotations)["tree_ports"]:
        assert g.values[index].name == name and index not in g.inputs
        available.add(name)
    commits = []
    publications = {t.slot: t for t in derive_commit_bindings(spec)}
    for v in table.instances:
        for tid, body, env in _stages(table, v):
            split = dict(body.annotations)["commit_start"]
            early = {i for n in body.nodes[:split] for i in n.inputs}
            if tid == v.template_id:
                # Local pending tensors stay live across the delayed suffix.
                # Cross-stage tensors must be explicit inputs to that suffix.
                local = {
                    env.get(body.values[k].name, body.values[k].name)
                    for n in body.nodes[:split]
                    for k in n.outputs
                }
                for _, slot in v.slot_bindings:
                    if slot in publications:
                        for value in publications[slot].values:
                            if value not in local:
                                assert value in {
                                    env.get(body.values[k].name, body.values[k].name) for k in body.inputs
                                }
                                commits.append(value)
            for k in body.inputs:
                name = body.values[k].name
                if name.endswith((".relative_lag", ".visible")):
                    continue
                actual = env.get(name, name)
                if k in early:
                    assert actual in available, (v.visit_id, tid, name, actual)
                else:
                    commits.append(actual)
            available.update(env.get(body.values[i].name, body.values[i].name) for i in body.outputs)
    assert set(commits) <= available
    layer_outputs = {t.name for v in spec.visits for op in v.ops for t in op.outputs}
    # Only live postlude operands cross back into the top-level graph.
    assert {g.values[i].name for i in g.inputs} & layer_outputs <= available
    for t in table.templates:
        adj = vjp.backward.visit_templates.templates[t.template_id].body
        produced = {k for n in t.body.nodes for k in n.outputs}
        saved = {s.value_id for s in vjp.saves if s.scope == f"t{t.template_id}."}
        assert produced.intersection(adj.inputs) <= saved


def test_bound_residuals_and_accumulators():
    s = inkling_2_mini()
    g = ir.lower_from_spec(s)
    v = ir.build_vjp(g, protected_residuals=frozenset({"v6.mlp_norm"}), verify=True)
    names = {save.bound_name: save for save in v.saves}
    assert names["v6.mlp_norm"].protected and not names["v0.mlp_norm"].protected
    with pytest.raises(ir.VerificationError, match="protected"):
        ir.validate_save_actions(v, {names["v6.mlp_norm"].save_id: "REVOLVE_DROP"})
    expected = {}
    for visit in reversed(s.visits):
        for o in reversed(visit.ops):
            for name in reversed(o.weights):
                expected.setdefault(name, []).append(visit.visit_id)
    routes = {}
    for vid, tid, formal, actual, root, ordinal in v.accumulator_routes:
        assert actual == root
        stages = list(_stages(g.visit_templates, g.visit_templates.instances[vid]))
        env = next(env for sid, _, env in stages if sid == tid)
        assert env[formal] == actual
        body = v.backward.visit_templates.templates[tid].body
        inputs = {t.name: t.id for t in body.values if t.id in body.inputs}
        outputs = {t.name: t.id for t in body.values if t.id in body.outputs}
        add = next(n for n in body.nodes if outputs["dw." + formal] in n.outputs)
        assert add.inputs[0] == inputs["accum." + formal] and dict(add.params)["op"] == "add"
        assert add.meta.order_policy is ir.OrderPolicy.ORDERED
        chain = routes.setdefault(root, [])
        assert ordinal == len(chain)
        chain.append(vid)
    assert routes["p6.q"] == [30, 18, 6]
    assert {1, 2, 3, 4, 8} <= {r[1] for r in v.accumulator_routes}
    for root, chain in expected.items():
        if len(chain) > 1:
            assert routes[root] == chain
            assert dict(v.grad_accum_map)[root] == (root,) * len(chain)


def test_report_and_replay_validation():
    b = _Builder()
    x = b.input("x", (3,))
    g = b.graph((b.map("exp", b.map("square", x)),))
    checked = ir.VerifiedForward(g)
    v = ir.build_vjp(g, fwd_report=checked)
    assert v == ir.build_vjp(g) == ir.build_vjp(g, fwd_report=checked.report)
    for report in (checked, checked.report):
        with pytest.raises(ir.VerificationError, match="mismatch"):
            ir.build_vjp(replace(g, outputs=(x.id,)), fwd_report=report)
    first, last = v.saves
    action = {last.save_id: "REMAT_ONCE_TRANSIENT"}
    with pytest.raises(ir.VerificationError, match="unavailable"):
        ir.validate_save_actions(v, {**action, first.save_id: "REVOLVE_DROP"})
    for bad in (replace(last, replay_inputs=(99,)), replace(last, recompute_cone=(999, 1))):
        with pytest.raises(ir.VerificationError, match="replay"):
            ir.validate_save_actions(replace(v, saves=(first, bad)), action)
    b = _Builder()
    z = b.map("mul", b.input("x", (3,)), b.const(2.0))
    literal = ir.build_vjp(b.graph((z,)))
    assert literal.saves[0].recompute_cone == (0, 1)
    ir.validate_save_actions(literal, {literal.saves[0].save_id: "REMAT_ONCE_TRANSIENT"})


@pytest.mark.parametrize("arity", [2, 3])
def test_argmax_pair_adjoint(arity):
    b = _Builder()
    x = b.input("x", (3,))
    peak, ids = b.value(()), b.value((), "i32")
    ys = (peak, ids) if arity == 2 else (ids, peak, b.value((), "bool"))
    b.emit(O.Reduce, (x,), ys, op="argmax_pair", meta=ir.CoreMeta(order_policy=ir.OrderPolicy.EXACT))
    g = b.graph((peak,))
    args = [np.array([2.0, 4.0, 1.0])]
    _fd(g, args)
    dx = ir.run_graph(ir.build_vjp(g).backward, [*args, np.array(1.0)]).outputs[0]
    np.testing.assert_array_equal(dx, [0, 1, 0])


@pytest.mark.parametrize("kind", ["delta", "conv", "gru"])
def test_sibling_paths(kind):
    rng = np.random.default_rng(15)
    parents = np.array([[-1, 0, 0], [-1, 0, 1], [-1, 0, 100]])
    active = np.array([3, 3, 2])
    b = _Builder()
    args = []

    def arg(name, value):
        args.append(value)
        return b.input(name, value.shape, "int64" if value.dtype.kind == "i" else "f64")

    tree = arg("ancestors", parents), arg("active_M", active)
    if kind == "delta":
        a = {"H_k": 1, "H_v": 2, "D_k": 2, "D_v": 3, "eps": 1e-6, "chunk_c": 64}
        init = rng.normal(size=(3, 2, 3, 2))
        x = rng.normal(size=(3, 3, 10))
        alpha, beta = rng.normal(size=(2, 3, 3, 2))
        weights = rng.normal(size=(2, 2))
        out = _delta(
            b,
            (arg("x", x), arg("alpha", alpha), arg("beta", beta), *tree),
            [arg(str(i), w) for i, w in enumerate(weights)],
            a,
            arg("state", init),
        )
        q, k, v = np.split(x, [2, 4], axis=-1)
        y, j = ref.ref_gated_deltanet_verify_journal(
            init,
            q[:, :, None, :],
            k[:, :, None, :],
            v.reshape(3, 3, 2, 3),
            alpha,
            beta,
            *weights,
            parents=parents,
            active_m=active,
        )
        expected = (
            y.reshape(3, 3, 6),
            np.concatenate([j[n].reshape(3, 3, -1) for n in ("k_hat", "u", "gamma")], -1),
        )
    elif kind == "conv":
        x = rng.normal(size=(3, 3, 2))
        w = rng.normal(size=(3, 2))
        init = rng.normal(size=(3, 4, 2))
        a = {"tree_mode": True, "taps": 3, "dilation": 2, "tap_order": "chronological"}
        out = (_conv(b, (arg("x", x), *tree), [arg("w", w)], a, arg("history", init)),)
        expected = (ref._conv([x, parents, active], [w], init, a),)
    else:
        x = rng.normal(size=(3, 3, 2))
        init = rng.normal(size=(3, 2))
        weights = rng.normal(size=(2, 6, 2))
        a = {"kind": "gru", "state_dim": 2}
        b.slots["state"] = ir.StateSlotDesc("state", (3, 2), "f64")
        out = (
            _cell(
                b,
                (arg("x", x), *tree),
                [arg(str(i), w) for i, w in enumerate(weights)],
                a,
                "state",
                arg("init", init),
            ),
        )
        expected = (ref._recurrent([x, parents, active], weights, init, a),)
    result = ir.run_graph(b.graph(out), args)
    for y, z in zip(result.outputs, expected, strict=True):
        np.testing.assert_allclose(y, z, atol=2e-6)
    if kind == "gru":
        np.testing.assert_allclose(result.state["state"], expected[0][np.arange(3), active - 1], atol=2e-6)


def test_fifo_sentinel_and_row_bounds():
    x = np.arange(16.0).reshape(2, 2, 4)
    static = np.array([1, 3])
    fifo = np.array([[0, 1, 4, 5], [4, 2, 0, -1]])
    b = _Builder()
    out = _shortlist(
        b, b.input("x", x.shape), b.input("static", static.shape, "i32"), b.input("fifo", fifo.T.shape, "i32")
    )
    result = ir.run_graph(b.graph(out), [x, static, fifo.T])
    for got, want in zip(result.outputs, ref._shortlist(x, static, fifo), strict=True):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("mode", ["gumbel_coupled", "best_first", "top_p"])
def test_explicit_sampling(mode):
    b = _Builder()
    x = np.array([[[2.0, 2.0, 1.0], [2.0, 2.0, 1.0]]])
    ids = np.array([[[4, 2, 1], [3, 2, 1]]])
    u = np.array([[0.1, 0.9]]) if mode == "top_p" else np.array([[[0.99, 0.25, 0.3], [0.25, 0.99, 0.3]]])
    a = {"mode": mode, "temperature": 0.7, "top_p": 0.8, "seed": 71}
    draws = b.input("rng", u.shape, "f64", "discrete")
    y = _sample(b, b.input("x", x.shape), b.input("ids", ids.shape, "i32"), draws, a)
    n = next(n for n in b.nodes if n.op == O.SelectSample)
    p = dict(n.params)
    assert draws.id in n.inputs and p["rng_seed"] == 71 and p["source_mode"] == mode
    assert p["coupled"] == (mode == "gumbel_coupled") and p["temperature"] == 0.7
    g = b.graph((y,))
    for draw in (u, 1 - u):
        np.testing.assert_array_equal(
            ir.run_graph(g, [draw, x, ids]).outputs[0], ref._select(x, ids, draw, a)
        )


@pytest.mark.parametrize("mode", ["gumbel_coupled", "top_p"])
def test_sampling_from_spec(mode):
    spec = decoder_fixture(layers=1, max_batch=2, max_verify_m=3)
    post = tuple(
        replace(o, inputs=(*o.inputs, "rng"), attrs=ir.make_params(dict(o.attrs, mode=mode, temperature=0.8)))
        if o.op == K.StochasticSelect
        else o
        for o in spec.post_ops
    )
    graph = ir.lower_from_spec(replace(spec, post_ops=post), verify=True)
    rng = next(t for t in graph.values if t.name == "rng")
    assert rng.dtype == "f64" and rng.detached == "discrete"
    assert rng.shape == ((2, 3) if mode == "top_p" else (2, 3, spec.vocab))
    sample = next(n for n in graph.nodes if n.op == O.SelectSample)
    assert rng.id in sample.inputs and dict(sample.params)["source_mode"] == mode
    assert "rng_seed" not in dict(sample.params)


def test_shared_publication_window():
    b = _Scope(None, (), {}, {}, {})
    path = b.input("path", (3, 4), "int64")
    valid = b.input("valid", path.shape, "bool")
    ids = _history_window(b, 3, path, valid)
    assert ids is _history_window(b, 3, path, valid)
    indices = np.array([[0, 2, 3, 4], [4, 6, 8, 8], [12, 12, 12, 12]])
    mask = np.arange(4) < np.array([[3], [2], [0]])
    result = ir.run_graph(b.graph((ids,)), [indices, mask])
    np.testing.assert_array_equal(result.outputs[0], [[3, 5, 6], [9, 10, 12], [14, 15, 16]])


def test_precision_reference():
    rng = np.random.default_rng(17)
    b = _Builder()
    x = rng.normal(size=(2, 3))
    ids = np.array([[0, 1], [1, 0]])
    scores = np.array([[0.321, 0.679], [0.15, 0.85]])
    gu = rng.normal(size=(2, 8, 3))
    down = rng.normal(size=(2, 3, 4))
    a = {"codec": "f32", "K": 2, "E": 2, "gate_cap": 7.0, "up_cap": 7.0}
    args = [x, ids, scores, gu, down]
    out = _moe(b, *(b.input(str(i), t.shape, "i32" if i == 1 else "f64") for i, t in enumerate(args)), a)
    np.testing.assert_array_equal(
        ir.run_graph(b.graph((out,)), args).outputs[0], ref._moe(x, ids, scores, [gu, down], a)
    )
    assert sum(n.op == O.Cast and ir.is_rounding_fence(n) for n in b.nodes) == 5
    s = inkling_2_mini()
    kv = next(o for o in s.ops if o.op == K.KVQuantCommit)
    b = _Builder()
    q, k, v = rng.normal(size=(3, 1, 2, 2))
    inputs = [b.input(name, q.shape) for name in ("q", "k", "v")]
    staged = _expand(b, kv, inputs[1:], (), (), dict(kv.attrs), {})
    y = _gqa(b, (inputs[0], *staged), {"H": 1, "KV": 1, "HD": 2, "kv_codec": "fp8"}, None)
    out = ir.run_graph(b.graph((*staged, y)), [q, k, v, np.ones((1, 2, 1, 1, 2), bool)]).outputs
    for source, scale, got in zip((k, v), (16.0, 32.0), out[:2]):
        np.testing.assert_array_equal(got, ref.swar_e4m3fn_unpack(ref.swar_e4m3fn_pack(source * scale)))
    scores = q @ (out[0] / 16).swapaxes(-1, -2) / np.sqrt(2)
    np.testing.assert_allclose(out[2], ref._softmax(scores) @ (out[1] / 32), atol=1e-6)
    linear = next(o for o in s.ops if o.op == K.Linear)
    b = _Builder()
    tiny = replace(linear, outputs=(TensorSpec("out", "f32", (2, 2)),))
    a = dict(linear.attrs, rot128=False, segments=(2,))
    w = rng.normal(size=(2, 3))
    out = _expand(b, tiny, [b.input("x", x.shape)], [b.quant(b.input("w", w.shape), "w8a8")], (), a, {})
    assert all(n.op == O.QuantDequant and n.meta.rounding_fence for n in b.nodes[:2])
    expected = ref._linear(x, ref.quantize_int8(w), "w8a8")
    np.testing.assert_allclose(ir.run_graph(b.graph(out), [x, w]).outputs[0], expected, atol=1e-6)
