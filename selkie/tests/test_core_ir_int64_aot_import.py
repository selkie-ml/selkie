"""Integer semantics, portable artifacts, and the framework-free importer."""
from dataclasses import replace
import importlib.util
import json
import math
import subprocess
import sys
from threading import Event
import timeit
from types import SimpleNamespace
import zlib

import numpy as np
import pytest

import selkie.core_ir as ir
from selkie.backends.cpu_sme.serve_adapter import _CpuCoreIRExecutor, _Episode
from selkie.core_ir import interp
from selkie.core_ir.lower_from_spec import _Builder, _remainder
from selkie.tests import test_core_ir_spine as spine


O = ir.CoreOp
TOKENS = [0, 1, 248318, 248319]
MULT = [23703573157769, 20109073645365, 8052911324071]
SIZES = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
         10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
OFFSETS = [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960,
           90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]


def cpu(graph, args):
    # Exercise the serving evaluator and region dispatcher without native panels.
    executor = object.__new__(_CpuCoreIRExecutor)
    executor.panels, executor.packed = {}, {}
    executor.stats = {"fallback_gemm_calls": 0}
    return executor._region(_Episode(None), graph, tuple(args), Event())


def spec(name, shape=(), dtype="float64"):
    return dict(name=name, shape=list(shape), dtype=dtype)


def ref(name):
    return {"__t__": name}


def wire(inputs, nodes, *outputs):
    return dict(schema=ir.WIRE_IR_SCHEMA, inputs=inputs, nodes=nodes, outputs=list(outputs))


def node(op, args, out, **kwargs):
    return dict(op=op, args=args, out=out, kwargs=kwargs)


def run(op, xs, expected, *extra, kwargs=None, multi=False, args=None):
    xs = tuple(map(np.asarray, xs))
    ins = [spec(str(i), x.shape, x.dtype.name) for i, x in enumerate(xs)]
    ys = tuple(map(np.asarray, expected if multi else (expected,)))
    outs = [spec(f"y{i}", y.shape, y.dtype.name) for i, y in enumerate(ys)]
    if args is None:
        args = [ref(i["name"]) for i in ins] + list(extra)
    n = node(op, args, outs if multi else outs[0], **(kwargs or {}))
    g = ir.import_wire_ir(wire(ins, [n], *(s["name"] for s in outs)))
    for results in (ir.run_graph(g, xs).outputs, cpu(g, xs)):
        for actual, want in zip(results, ys, strict=True):
            assert actual.dtype == want.dtype
            if want.dtype.kind in "iub":
                np.testing.assert_array_equal(actual, want, strict=True)
            else:
                np.testing.assert_allclose(actual, want, rtol=1e-13, atol=1e-13)
    return g


def test_closed_and_integer_aliases():
    assert len(O) == 22
    for prefix, full in (("i", "int"), ("u", "uint")):
        for bits in (8, 16, 32, 64):
            assert ir.cast_with_rounding([1], f"{prefix}{bits}").dtype == f"{full}{bits}"
    run("add", (np.array([2**31 - 1], "int32"), np.int32(1)), np.array([-2**31], "int32"))


@pytest.mark.parametrize("op,fn", [
    ("add", int.__add__), ("sub", int.__sub__), ("mul", int.__mul__), ("mod", int.__mod__),
    ("rem", lambda a, b: (1 if a >= 0 else -1) * (abs(a) % abs(b))),
    ("floordiv", int.__floordiv__), ("max", max), ("min", min), ("xor", int.__xor__),
    ("bit_xor", int.__xor__), ("bit_and", int.__and__), ("bit_or", int.__or__),
    ("shl", int.__lshift__), ("shr", int.__rshift__), ("pow", pow),
])
def test_exact_integer_maps(op, fn):
    values = [2**60 + 3, -2**61 + 1, -13, 13]
    rhs = [1, 3, 2, 5] if op in ("shl", "shr", "pow") else [7, -5, 5, -5]
    expected = [signed(fn(a, b)) for a, b in zip(values, rhs)]
    run(op, (values, rhs), expected)


def signed(n):
    return (n + 2**63) % 2**64 - 2**63


def test_unary_integer_parameters_and_bool():
    x = np.array([2**60 + 17, -2**58 + 3])
    for op, y in (("square", x*x), ("neg", -x), ("abs", abs(x)), ("bit_not", ~x)):
        run(op, (x,), y)
    run("clamp", (x,), [2**60 + 2, -7], -7, 2**60 + 2)
    for params, expected in ((dict(scale=3, bias=7), x*3+7), (dict(a=-1), -x)):
        np.testing.assert_array_equal(interp._map([x], dict(op="affine", **params)), expected, strict=True)
    for params in (dict(op="affine", scale=0.5), dict(op="clamp", min=1.5)):
        assert interp._map([x], params).dtype == np.float64
    run("bit_not", ([True, False],), [False, True])
    run("bit_xor", ([True, True], [False, True]), [True, False])
    run("shr", (np.array([2**64 - 1], "uint64"), [63]), np.array([1], "uint64"))


@pytest.mark.parametrize("op", ["eq", "ne", "lt", "le", "gt", "ge"])
def test_mixed_comparisons(op):
    import operator
    a = np.array([-1, 2**62 + 1, 2**62, 0], "int64")
    b = np.array([2**64-1, 2**62, 2**62+1, 0], "uint64")
    for x, y in ((a, b), (b, a)):
        run(op, (x, y), [getattr(operator, op)(int(i), int(j)) for i, j in zip(x, y)])


@pytest.mark.parametrize("dtype", ["i64", "u64", None])
def test_mixed_arithmetic(dtype):
    a = np.array([2**62 + 1, -1], "int64")
    b = np.array([5, 2**64-1], "uint64")
    result = interp._map([a, b], {"op": "mul"}, out_dtype=dtype)
    assert result.dtype == ("int64" if dtype == "i64" else "uint64")
    assert result.tolist() == [2**62 + 5, 1]
    assert interp._map([np.int64(-1), np.uint64(0)], {"op": "add", "out_dtype": "u64"}) == 2**64-1


@pytest.mark.parametrize("op", ["mod", "rem", "floordiv", "truncdiv"])
def test_division_by_zero(op):
    with pytest.raises(ZeroDivisionError, match="integer division or modulo by zero"):
        run(op, ([1, 2], [2, 0]), [0, 0])


@pytest.mark.parametrize("op", ["bit_xor", "xor", "bit_and", "bit_or", "bit_not", "shl", "shr"])
def test_reject_bad_types(op):
    b = _Builder()
    args = [b.input("x", (), "fp32")]
    if op != "bit_not":
        args.append(b.input("y", (), "int64"))
    with pytest.raises(ir.VerificationError, match="integer"):
        ir.verify_graph(b.graph([b.map(op, *args)]))
    if op in ("shl", "shr"):
        for count in (-1, 64, 65):
            with pytest.raises(ValueError, match="shift"):
                run(op, (1, count), 0)
        with pytest.raises(ir.VerificationError):
            run(op, (True, 1), 0)


def test_exponent_and_vjp():
    with pytest.raises(ValueError, match="negative integer exponent"):
        run("pow", (2, -2), 0)
    run("pow", (2., -2.), 0.25)
    xs = [np.array([0.7, 2.3]), np.array([1.4, 3.2])]
    graph = run("aten.pow.Tensor_Tensor", xs, xs[0]**xs[1])
    backward = ir.build_vjp(graph, verify=True).backward
    seed = np.array([0.2, -1.7])
    grads = ir.run_graph(backward, (*xs, seed)).outputs
    for i, grad in enumerate(grads):
        def f(delta):
            inputs = xs.copy()
            inputs[i] = xs[i] + delta
            return ir.run_graph(graph, inputs).outputs[0] * seed
        np.testing.assert_allclose(grad, (f(1e-6) - f(-1e-6)) / 2e-6, rtol=1e-8)
    assert len(grads) == 2
    masked = ir.run_graph(backward, (np.array([-2., 0.]), np.array([2., 3.]), seed))
    np.testing.assert_array_equal(masked.outputs[1], [np.nan, 0.])
    with np.errstate(divide="raise", invalid="raise"):
        constant = ir.run_graph(backward, (np.zeros(2), np.zeros(2), seed))
        np.testing.assert_array_equal(constant.outputs, np.zeros((2, 2)))
    g = run("floordiv", (3., 2.), 1.)
    assert all(y == 0 for y in ir.run_graph(ir.build_vjp(g).backward, (3., 2., 1.)).outputs)
    for op in ("bit_xor", "mod", "rem", "floordiv"):
        assert ir.build_vjp(run(op, (3, 2), 1)).backward.outputs == ()


@pytest.mark.parametrize("op,fn", [("mod", np.remainder), ("rem", np.fmod)])
def test_remainder_vjp(op, fn):
    xs = (np.array([3., -3., -5., 5.]), np.array([2., 2., -2., -2.]))
    g = run(op, xs, fn(*xs))
    seed = np.array([1., -2., 3., -0.5])
    grads = ir.run_graph(ir.build_vjp(g, verify=True).backward, (*xs, seed)).outputs
    assert len(grads) == 2
    for i, grad in enumerate(grads):
        def f(h):
            return fn(*(x + h if j == i else x for j, x in enumerate(xs))) * seed
        np.testing.assert_allclose(grad, (f(1e-6) - f(-1e-6)) / 2e-6, rtol=1e-8)


@pytest.mark.parametrize("dtype", ["fp64", "fp32", "bf16", "fp16"])
def test_fp_fences(dtype):
    x = ir.cast_with_rounding([1.1, -0.75, 0.33], dtype)
    y = ir.cast_with_rounding([2.3, 0.125, -3.5], dtype)
    b = _Builder()
    a, c = (b.input(k, x.shape, dtype) for k in "ac")
    first = b.map("mul", a, c)
    z = b.map("add", first, a)
    g = b.graph([z, b.map("identity", z, out_dtype=dtype)])
    expected = x.astype("float64") * y.astype("float64") + x.astype("float64")
    for raw, rounded in (ir.run_graph(g, [x, y]).outputs, cpu(g, [x, y])):
        assert raw.dtype == np.float64 and raw.tobytes() == expected.tobytes()
        assert rounded.tobytes() == ir.cast_with_rounding(expected, dtype).tobytes()


def test_remainder_and_multidimensional_iota():
    b = _Builder()
    x = b.input("x", (2,), "int64")
    g = b.graph([_remainder(b, x, 31)])
    assert [n.op for n in g.nodes] == [O.Const, O.SemiringMap]
    assert dict(g.nodes[-1].params) == {"op": "mod"}
    values = [2**62 + 1, -2**62 + 1]
    np.testing.assert_array_equal(ir.run_graph(g, [values]).outputs[0], [v % 31 for v in values])
    for dtype, start in (("u64", 2**64 - 11), ("i64", -2**63 + 1)):
        b = _Builder()
        g = b.graph([b.one(O.Iota, (), (2, 3, 1), dtype, start=start, step=3, axis=1)])
        actual = ir.run_graph(g, ()).outputs[0]
        np.testing.assert_array_equal(actual, cpu(g, ())[0], strict=True)
        assert actual[1, :, 0].tolist() == [start + 3*i for i in range(3)]


def test_unsigned_constants_and_mixed_where():
    b = _Builder()
    large = b.const([1, 12879203528589418395, 2**64 - 1], (3,), "u64")
    small = b.const(-1, (), "i64")
    mask = b.const([False, True, True], (3,), "bool")
    g = b.graph([large, b.map("where", mask, large, small)])
    for values, chosen in (ir.run_graph(g, ()).outputs, cpu(g, ())):
        assert values.tolist() == [1, 12879203528589418395, 2**64 - 1]
        assert chosen.tolist() == [2**64 - 1, 12879203528589418395, 2**64 - 1]


@pytest.mark.parametrize("op,expected", [
    ("aten.remainder.Scalar", 3), ("aten.fmod.Scalar", -1), ("aten.floor_divide.default", -3),
    ("aten.bitwise_xor.Scalar", -13), ("aten.bitwise_or.Scalar", -9),
    ("aten.bitwise_and.Scalar", 4), ("aten.bitwise_left_shift.Scalar", -144),
    ("aten.bitwise_right_shift.Scalar", -1), ("aten.pow.Tensor_Scalar", 6561),
])
def test_aten_integer_aliases(op, expected):
    run(op, (np.int64(-9),), np.int64(expected), 4)


def ple_expected(dtype):
    wrap = signed if dtype == "int64" else lambda n: n
    return [[wrap(t * sum(MULT)) % n + offset for n, offset in zip(SIZES, OFFSETS)] for t in TOKENS]


def ple_wire(dtype):
    inputs = [spec("ids", (4, 1), dtype), spec("sizes", (16,), dtype), spec("offsets", (16,), dtype)]
    nodes = [node("aten.mul.Scalar", [ref("ids"), m], spec(f"p{i}", (4, 1), dtype)) for i, m in enumerate(MULT)]
    for op, a, c, key, width in (("add", "p0", "p1", "partial", 1), ("add", "partial", "p2", "total", 1),
                                 ("aten.remainder.Tensor", "total", "sizes", "mod", 16),
                                 ("add", "mod", "offsets", "result", 16)):
        nodes.append(node(op, [ref(a), ref(c)], spec(key, (4, width), dtype)))
    return wire(inputs, nodes, "p0", "total", "result")


@pytest.mark.parametrize("dtype", ["int64", "uint64"])
def test_qwen_ple(dtype):
    exact = 5886047582964040311
    assert int(np.float64(248319) * np.float64(23703573157769)) != exact
    assert 248319 * MULT[0] == exact
    assert 248319 * sum(MULT) == 12879203528589418395
    graph = ir.import_wire_ir(ple_wire(dtype))
    xs = (np.array(TOKENS, dtype)[:, None], np.array(SIZES, dtype), np.array(OFFSETS, dtype))
    for product, total, result in (ir.run_graph(graph, xs).outputs, cpu(graph, xs)):
        assert product.dtype == total.dtype == result.dtype == dtype
        assert int(product[-1, 0]) == exact
        assert int(total[-1, 0]) == (-5567540545120133221 if dtype == "int64" else 12879203528589418395)
        np.testing.assert_array_equal(result, np.array(ple_expected(dtype), dtype), strict=True)


def graphs():
    n = ir.SymVar("n", 4, 16, 2, "length")
    m = ir.SymSum(0, 1, 8, "counts")
    shape = (n, m, ir.Add(n, m), ir.Sub(n, 1), ir.Mul(n, m), ir.FloorDiv(n, 2),
             ir.CeilDiv(m, 2), ir.Min(n, m), ir.Max(n, m), ir.SymConst(2))
    symbolic = ir.CoreTensor(0, "x", shape, "float32", sync_mem=ir.SyncMemAnnotation(scope=ir.SyncScope.HOST))
    yield ir.CoreGraph((symbolic,), (0,), (), (0,))
    yield replace(spine.empty, annotations=ir.make_params({"floats": (float("nan"), np.inf, -np.inf, -0.)}))
    yield ir.import_wire_ir(ple_wire("uint64"))
    yield spine.ragged()
    yield spine.ragged(True)
    yield spine.loop_graph()
    branch = replace(spine.state_graph((spine.write,)), outputs=(0,))
    yield spine.conditional((branch, branch))
    snap = replace(spine.initial, phase="readonly_snap")
    read = spine.node(O.StateRead, (), (1,), effects=(spine.effect(snap, None),))
    yield spine.state_graph((read,), (snap,), (snap,), replace(spine.slot, writable=False))
    yield spine.boundary()
    yield spine.stack(branch)


@pytest.mark.parametrize("graph", tuple(graphs()))
def test_roundtrip(graph, tmp_path):
    obj = ir.graph_to_canonical_obj(graph)
    digest = ir.graph_digest(graph)
    for tree in (obj, json.loads(json.dumps(obj))):
        restored = ir.graph_from_canonical_obj(tree, allow_boundary=True)
        assert ir.graph_digest(restored) == digest
        assert ir.graph_to_canonical_obj(restored) == obj
    path = tmp_path / "sample.selkie_ir"
    for compressed in (False, True):
        assert ir.save_selkie_ir(graph, path, compress=compressed, allow_boundary=True,
                                 metadata={"z": 3, "a": "example"}) == digest
        assert path.read_bytes().startswith(ir.SELKIE_IR_MAGIC) == compressed
        artifact = ir.load_selkie_ir_artifact(path, allow_boundary=True)
        assert artifact.metadata == (("a", "example"), ("z", 3))
        assert artifact.digest == ir.graph_digest(artifact.graph) == digest
    if graph.boundary_abis:
        with pytest.raises(ir.VerificationError, match="disabled"):
            ir.load_selkie_ir(path)


def test_malformed_objects_and_artifacts(tmp_path):
    tag, version, root = ir.graph_to_canonical_obj(spine.ragged())
    for tree in (None, [], [tag, 1], ["evil", 1, root], [tag, True, root], [tag, 2, root],
                 [tag, 1, ()], [tag, version, root[:-1]], [tag, 1, ("os.system", "hello")],
                 [tag, 1, (root[0], (), ("tuple", False), *root[3:])]):
        with pytest.raises(ir.VerificationError):
            ir.graph_from_canonical_obj(tree, verify=False)
    for malformed in (["enum", "os", "system"], ["enum", "CoreOp", "not_an_op"],
                      ["float", 1], ["float", "invalid"], {"tag": "tuple"}, 1.5,
                      ["dimension", ["int", True]], ["dimension", ["unknown", 1, 2]],
                      ["dimension", ["var", 3, [], 0, [], 1]], ["dimension", ["sum", 2, [], 1, [0], 1]],
                      ["dimension", ["var", "x", [None], 0, [], 1]], ["CoreNode", None]):
        encoded = json.loads(json.dumps([tag, version, root]))
        encoded[2][6] = ["tuple", ["tuple", "attack", malformed]]
        with pytest.raises(ir.VerificationError):
            ir.graph_from_canonical_obj(encoded, verify=False)
    cycle = ["tuple"]
    cycle.append(cycle)
    with pytest.raises(ir.VerificationError):
        ir.graph_from_canonical_obj([tag, 1, cycle])
    path = tmp_path / "g.selkie_ir"
    digest = ir.save_selkie_ir(spine.ragged(), path)
    data = json.loads(path.read_text())
    for field, value in (("schema", "other"), ("format_version", True), ("metadata", []),
                         ("graph_digest", "0" * 64)):
        path.write_text(json.dumps({**data, field: value}))
        with pytest.raises(ir.VerificationError):
            ir.load_selkie_ir(path, verify=False)
    assert ir.load_selkie_ir_artifact(path, check_digest=False).digest == digest
    path.write_bytes(ir.SELKIE_IR_MAGIC + b"bad")
    with pytest.raises(ir.VerificationError):
        ir.load_selkie_ir(path)


def test_load_benchmark(tmp_path):
    def chain(n):
        b = _Builder()
        x = b.input("x", (1, 16))
        for _ in range(n):
            x = b.map("silu", b.map("affine", x, scale=1.5))
        return b.graph([x])

    for label, g in (("folded", spine.stack(chain(1), 80)), ("unrolled", chain(80))):
        for compressed in (False, True):
            path = tmp_path / "timing.selkie_ir"
            digest = ir.save_selkie_ir(g, path, compress=compressed)
            assert ir.graph_digest(ir.load_selkie_ir(path)) == digest
            ms = min(timeit.repeat(lambda: ir.load_selkie_ir(path), number=10, repeat=3)) * 100
            print(f"80 layers {label} compressed={compressed} verified load {ms:.3f} ms")


def test_dense_and_normalization():
    x = np.arange(12.).reshape(3, 4) / 3
    w = np.arange(8.).reshape(2, 4)
    bias = np.array([0.4, -1.])
    run("linear", (x, w, bias), x @ w.T + bias)
    run("aten.mm.default", (x, w.T), x @ w.T)
    run("aten.addmm.default", (bias, x, w.T), 2*bias + 3*x @ w.T, kwargs={"alpha": 3, "beta": 2})
    weight, shift = np.arange(1., 5.), np.arange(4.)
    run("rms_norm", (x, weight), x * weight / np.sqrt(np.mean(x*x, -1, keepdims=True) + 1e-6))
    mean = x.mean(-1, keepdims=True)
    inv = 1. / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
    want = (x - mean) * inv * weight + shift
    run("layer_norm", (x, weight, shift), want)
    run("aten.native_layer_norm.default", (x, weight, shift), (want, mean, inv), multi=True,
        args=[ref("0"), [4], ref("1"), ref("2"), 1e-5])
    run("silu", (x,), x / (1. + np.exp(-x)))
    run("aten.gelu.default", (x,), x * 0.5 * (1. + np.vectorize(math.erf)(x / math.sqrt(2.))))
    for name, fn in (("tanh", np.tanh), ("sqrt", np.sqrt), ("exp", np.exp), ("log", np.log),
                     ("sin", np.sin), ("cos", np.cos), ("sigmoid", lambda a: 1 / (1 + np.exp(-a))),
                     ("rsqrt", lambda a: 1 / np.sqrt(a)), ("relu", lambda a: np.maximum(0., a))):
        run("aten." + name + ".default", (x + 1,), fn(x + 1))
    run("aten.mul.Tensor", (x, weight), x*weight)
    run("aten.add.Scalar", (x,), x + 1., 1.)
    run("aten.true_divide.Tensor", (x, weight), x / weight)
    run("aten.where.self", (x > 1, x, shift), np.where(x > 1, x, shift))
    run("and", (x > 1, x < 2), (x > 1) & (x < 2))
    run("or", (x > 1, x < 2), (x > 1) | (x < 2))


@pytest.mark.parametrize("interleaved", [False, True])
def test_rotary_and_attention(interleaved):
    x = np.arange(24.).reshape(2, 3, 4) / 10.
    theta = np.arange(6.).reshape(3, 2)
    cos, sin = np.cos(theta), np.sin(theta)
    a, c = (x[..., ::2], x[..., 1::2]) if interleaved else np.split(x, 2, axis=-1)
    parts = (a*cos - c*sin, c*cos + a*sin)
    expected = np.stack(parts, -1).reshape(x.shape) if interleaved else np.concatenate(parts, -1)
    run("rope", (x, cos, sin), expected, kwargs={"interleaved": interleaved})
    q, k, v = x, x[:, :2], x[:, :2, :3]
    mask = np.array([[True, False], [True, True], [False, False]])
    scores = q @ k.swapaxes(-1, -2) / 2
    for op, allowed in (("sdpa", mask), ("aten.scaled_dot_product_attention.default", np.tri(3, 2, dtype=bool))):
        weights = np.where(allowed, np.exp(scores), 0.)
        p = weights / np.maximum(1, weights.sum(-1, keepdims=True))
        if op == "sdpa":
            run(op, (q, k, v, mask), p @ v, kwargs={"scale": 0.5})
        else:
            run(op, (q, k, v), p @ v, kwargs={"is_causal": True})
    bias = np.array([0.2, -1.])
    weights = np.exp(scores + bias)
    run("sdpa", (q, k, v, bias), (weights / weights.sum(-1, keepdims=True)) @ v)


def test_layout_gather_and_reduce():
    x = np.arange(12.).reshape(3, 4)
    ids = np.array([2, 0])
    for g in (run("embedding", (x, ids), x[ids]), run("gather", (x, ids), x[:, ids], kwargs={"axis": 1}),
              run("aten.index_select.default", (x, ids), x[:, ids], args=[ref("0"), 1, ref("1")]),
              run("select", (x,), x[-1], 0, -1)):
        assert len(g.guards) == 1 and g.guards[0].kind == "INDEX_BOUNDS"
    for op in ("identity", "aten.detach.default", "aten.clone.default", "aten.contiguous.default",
               "aten.alias.default"):
        assert not run(op, (x,), x).nodes
    run("reshape", (x,), x.reshape(2, 6), [2, 6])
    run("transpose", (x,), x.T, 0, 1)
    run("aten.permute.default", (x,), x.T, [1, 0])
    run("unsqueeze", (x,), x[:, None], 1)
    run("squeeze", (x[:, None],), x)
    run("expand", (x,), np.broadcast_to(x, (2, 3, 4)), [2, 3, 4])
    run("cat", (x, x), np.concatenate([x, x], axis=1), args=[[ref("0"), ref("1")], 1])
    run("slice", (x,), x[:, 1:3], 1, 1, 3)
    assert not run("aten.slice.Tensor", (x,), x, 0, 0, 3, 1).nodes
    run("split", (x,), np.split(x, [1, 3], 1), [1, 2, 1], 1, multi=True)
    run("aten.chunk.default", (x,), np.array_split(x, 2), 2, 0, multi=True)
    run("pad", (x,), np.pad(x, ((0, 1), (1, 2)), constant_values=3), [1, 2, 0, 1], 3.)
    run("mean", (x,), x.mean(axis=0), [0])
    run("sum", (x,), x.sum(), [0, 1])
    run("sum", (np.array([2**60 + 3, 5]),), np.int64(2**60 + 8))
    run("softmax", (x,), np.exp(x) / np.exp(x).sum(-1, keepdims=True), -1)
    run("topk", (x,), (x[:, 3:1:-1], np.tile([3, 2], (3, 1))), 2, multi=True)
    run("cast", (x,), x.astype("int32"), "torch.int32")
    run("aten.div.Tensor_mode", ([-5, 6],), [-3, 3], 2, kwargs={"rounding_mode": "floor"})


@pytest.mark.parametrize("op,category", [
    ("aten.nonzero.default", "DYNAMIC_OP"), ("aten.where.default", "DYNAMIC_OP"),
    ("aten.unique_dim.default", "DYNAMIC_OP"), ("aten.masked_select.default", "DYNAMIC_OP"),
    ("aten.slice.Tensor", "UNSUPPORTED_STRIDED_SLICE"), ("unknown", "UNSUPPORTED_OP"),
    ("neg", "DYNAMIC_SHAPE"),
])
def test_wire_diagnostics(op, category):
    args = [ref("x")] + ([0, 0, 3, 2] if "slice" in op else [])
    bad = node(op, args, spec("y", [-1] if op == "neg" else [3]))
    with pytest.raises(ir.AotImportError) as exc:
        ir.import_wire_ir(wire([spec("x", [3])], [bad], "y"))
    assert (exc.value.category, exc.value.node_index, exc.value.op) == (category, 0, op)
    assert op in str(exc.value)


def test_static_wire_validation():
    valid = wire([spec("x", (4,))], [node("neg", [ref("x")], spec("y", (4,)))], "y")
    for changes in ({"schema": "other"}, {"inputs": [spec("x"), spec("x")]},
                    {"outputs": ["unknown"]}, {"output": "x"}, {"nodes": None}):
        with pytest.raises(ir.AotImportError):
            ir.import_wire_ir({**valid, **changes})
    for bad in (node("neg", [ref("undefined")], spec("y", (4,))),
                node("neg", [ref("x")], spec("x", (4,))),
                node("neg", [ref("x")], spec("y", ("n",))),
                node("neg", [ref("x")], spec("y", (1,))),
                node("aten.div.Tensor_mode", [ref("x"), 2], spec("y", (4,)), rounding_mode="nearest"),
                node("bit_xor", [ref("x"), 3], spec("y", (4,), "int64"))):
        with pytest.raises(ir.AotImportError) as exc:
            ir.import_wire_ir({**valid, "nodes": [bad]})
        assert exc.value.node_index == 0 and exc.value.op == bad["op"]


def test_firewall_and_cli(tmp_path):
    source = tmp_path / "ple.selkie_aten.json"
    source.write_text(json.dumps(ple_wire("uint64")))
    path = tmp_path / "ple.selkie_ir"
    subprocess.run([sys.executable, "-c", """
import sys
blocked = {"torch", "mlx", "transformers", "jax"}
class Block:
    def find_spec(self, fullname, *args):
        if fullname.split(".")[0] in blocked:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
import selkie.core_ir as ir
import numpy as np
import json
g = ir.import_wire_ir_file(sys.argv[1])
ir.save_selkie_ir(g, sys.argv[2], compress=True)
xs = [np.array(json.loads(v), dtype=np.uint64) for v in sys.argv[3:6]]
ys = ir.run_graph(ir.load_selkie_ir(sys.argv[2]), xs).outputs
assert ys[-1].tolist() == json.loads(sys.argv[6])
assert blocked.isdisjoint(sys.modules)
""", str(source), str(path), json.dumps([[v] for v in TOKENS]), json.dumps(SIZES), json.dumps(OFFSETS),
                    json.dumps(ple_expected("uint64"))], check=True)
    for options in (["--wire", str(source), "--out", str(path), "--compress"], ["--verify", str(path)]):
        result = subprocess.check_output([sys.executable, "-m", "selkie", "import-hf", *options, "--json"])
        assert json.loads(result)["graph_digest"] == ir.graph_digest(ir.load_selkie_ir(path))


@pytest.mark.parametrize("builtin", ["qwen4_ple_hash", "llama_mini"])
def test_isolated_exporter(tmp_path, builtin):
    if importlib.util.find_spec("torch") is None:
        pytest.skip("external exporter dependency unavailable")
    path = tmp_path / "model.selkie_ir"
    digest = ir.export_hf_via_subprocess(path, builtin=builtin, exporter_python=sys.executable)
    graph = ir.load_selkie_ir(path)
    assert ir.graph_digest(graph) == digest
    inputs = {"input_ids": np.array([TOKENS])}
    if builtin == "qwen4_ple_hash":
        expected = np.array([ple_expected("int64")])
        np.testing.assert_array_equal(ir.run_graph(graph, inputs).outputs[0], expected, strict=True)
    else:
        rng = np.random.default_rng(3)
        inputs = {t.name: rng.normal(size=t.shape) / 4 for t in graph.values if t.id in graph.inputs}
        inputs["input_ids"] = np.array([[1, 5, 3, 2]])
        inputs["causal_mask"] = np.triu(np.full((1, 1, 4, 4), -1e9), 1)
        def norm(x, i):
            return x / np.sqrt((x*x).mean(-1, keepdims=True) + 1e-5) * inputs["norms"][i]
        def linear(x, name):
            return x @ inputs[name + ".weight"].T
        x = inputs["embed.weight"][inputs["input_ids"]]
        h = norm(x, 0)
        q, k, v = [linear(h, name).reshape(1, 4, -1, 4).swapaxes(1, 2) for name in "qkv"]
        logits = q @ np.repeat(k, 2, 1).swapaxes(-1, -2) * 0.5 + inputs["causal_mask"]
        p = np.exp(logits)
        attention = p / p.sum(-1, keepdims=True) @ np.repeat(v, 2, 1)
        x += linear(attention.swapaxes(1, 2).reshape(x.shape), "o")
        h = norm(x, 1)
        gate = linear(h, "gate")
        x += linear(gate / (1 + np.exp(-gate)) * linear(h, "up"), "down")
        expected = linear(norm(x, 2), "head")
        np.testing.assert_allclose(ir.run_graph(graph, inputs).outputs[0], expected, atol=1e-14, rtol=1e-13)
    assert {"torch", "mlx"}.isdisjoint(sys.modules)


def test_mixed_integer_domains():
    big = 2**60 + 3
    for op, expected in (("add", big+1), ("mul", big), ("sub", big-1)):
        run(op, (big, True), expected)
    run("aten.add.Tensor", (True, True), True)
    run("aten.mul.Tensor", (True, False), False)
    run("aten.relu.default", ([-big, big],), [0, big])
    run("aten.add.Scalar", (np.int8(1),), np.int8(1), 256)
    run("aten.remainder.Scalar", (np.uint8(2),), np.uint8(2), -3)
    run("max", (np.int32(-1), np.uint64(5)), np.uint64(5))
    run("min", (np.int32(5), np.uint64(2**63 + 1)), np.int64(5))
    for op, want in (("mod", 3), ("rem", 3), ("floordiv", 0)):
        run(op, (np.int64(3), np.uint64(2**64 - 1)), np.int64(want))
    run("mod", (np.int64(-3), np.uint64(2**64 - 1)), np.uint64(2**64 - 4))
    run("rem", (np.int64(-3), np.uint64(2**64 - 1)), np.int64(-3))
    run("clamp", (np.uint64(2**63+3),), np.uint64(2**63+3), -1)
    run("pow", (np.int64(1), np.uint64(2**63+1)), np.int64(1))
    with pytest.raises(ValueError, match="negative integer exponent"):
        run("pow", (np.uint64(1), np.int64(-1)), np.uint64(1))
    for kind in ("int64", "uint64", "int32"):
        x = np.array([[big if kind != "int32" else 7]], kind)
        run("aten.mm.default", (x, np.ones_like(x)), x)
    mixed = interp._contraction([np.array([[-1]], "int64"), np.array([[2**63 + 3]], "uint64")],
                                {"equation": "ij,jk->ik", "out_dtype": "int64"})
    np.testing.assert_array_equal(mixed, np.array([[2**63 - 3]], "int64"), strict=True)
    b = _Builder()
    x = b.input("x", (2,), "uint64")
    one = b.const(1, (), "uint64")
    ys = [b.affine(x, scale=1), b.affine(x, bias=0), b.map("add", x, one), _remainder(b, x, 31)]
    g = b.graph(ys)
    assert all(n.op != O.Cast for n in g.nodes)
    values = [1, 2**63 + 3]
    arr = np.asarray(values, "uint64")
    for outputs in (ir.run_graph(g, [values]).outputs, cpu(g, [arr])):
        for actual, want in zip(outputs, (arr, arr, arr + 1, arr % 31), strict=True):
            np.testing.assert_array_equal(actual, want, strict=True)
    b = _Builder()
    x = b.input("x", (2,), "int64")
    g = b.graph([_remainder(b, x, 4), b.affine(x, scale=1)])
    rem, identity = ir.run_graph(g, [[-9, big]]).outputs
    assert rem.tolist() == [3, big % 4] and identity.tolist() == [-9, big]


@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "uint32", "uint64"])
def test_shift_width(dtype):
    width = np.iinfo(dtype).bits
    for op in ("shl", "shr"):
        for count in (-1, width, width+1):
            with pytest.raises(ValueError, match="shift"):
                interp._map([np.asarray(1, dtype), np.asarray(count)], {"op": op})
        run(op, (np.asarray(1, dtype),), np.asarray(1, dtype), 0)


@pytest.mark.parametrize("dtype,threshold", [("float16", 2048), ("bf16", 256),
                                             ("float32", 2**24), ("float64", 2**24)])
def test_wire_rounding(dtype, threshold):
    x = ir.cast_with_rounding([threshold, 0.1], dtype)
    ins = [spec("x", (2,), dtype)]
    nodes = [node("aten.add.Scalar", [ref("x"), 1], spec("y", (2,), dtype)),
             node("aten.sub.Tensor", [ref("y"), ref("x")], spec("z", (2,), dtype)),
             node("aten.eq.Scalar", [ref("x"), 0.1], spec("equal", (2,), "bool"))]
    graph = ir.import_wire_ir(wire(ins, nodes, "z", "equal"))
    for z, eq in (ir.run_graph(graph, [x]).outputs, cpu(graph, [x])):
        assert z.dtype == x.dtype and z[0] == int(dtype == "float64")
        np.testing.assert_array_equal(eq, [False, True])


@pytest.mark.parametrize("dtype", ["float16", "bf16", "float32"])
def test_wire_composite_fences(dtype):
    x = ir.cast_with_rounding([[1.2, 0.1], [0.25, -0.5]], dtype)
    inputs = [spec("x", x.shape, dtype)]
    nodes = []
    for op, args in (("neg", []), ("linear", [ref("x")]), ("matmul", [ref("x")]),
                     ("addmm", [ref("x"), ref("x")]), ("rms_norm", []),
                     ("aten.layer_norm.default", [[2], None, None, 1e-5, True]),
                     ("rope", [ref("x"), ref("x")]), ("sdpa", [ref("x"), ref("x")]),
                     ("softmax", []), ("sum", []), ("mean", [])):
        shape = () if op in ("sum", "mean") else x.shape
        nodes.append(node(op, [ref("x"), *args], spec(op, shape, dtype)))
    graph = ir.import_wire_ir(wire(inputs, nodes, *(n["op"] for n in nodes)))
    outputs = ir.run_graph(graph, [x]).outputs
    for result, other in zip(outputs, cpu(graph, [x]), strict=True):
        assert result.dtype == x.dtype
        np.testing.assert_array_equal(result, ir.cast_with_rounding(result, dtype), strict=True)
        np.testing.assert_array_equal(result, other, strict=True)
    np.testing.assert_array_equal(outputs[2], ir.cast_with_rounding(x.astype("f4") @ x.astype("f4"), dtype))


def test_cpu_precision_and_symbolic_iota():
    b = _Builder()
    a = b.input("x", (2, 2), "float64")
    y = b.contract("ij->ji", [a], (2, 2))
    z = b.contract("ij,jk->ik", [a, y], (2, 2), dtype="float16", accum_dtype="f32", out_dtype="float16")
    s = b.reduce("sum", a, dtype="float16", out_dtype="float16")
    t, _ = b.top(a, 1, dtype="float16", out_dtype="float16")
    i = b.one(O.Iota, (), (2,), "int64", start=ir.SymConst(2), step=ir.SymConst(1))
    graph = b.graph([y, z, s, t, i])
    x = np.array([[1.00001, 0.], [0., 1.]])
    for actual in (ir.run_graph(graph, [x]).outputs, cpu(graph, [x])):
        for value, expected in zip(actual, (x.T, np.eye(2, dtype="f2"), np.ones(2, "f2"),
                                           np.ones((2, 1), "f2"), np.arange(2, 4)), strict=True):
            np.testing.assert_array_equal(value, expected, strict=True)


def test_cpu_discrete_weights_and_fenced_projection():
    b = _Builder()
    ids = b.input("ids", (1,), "uint64")
    x = b.input("x", (1, 2), "float32")
    w = b.input("w", (2, 2), "float32")
    y = b.linear(x, w, dtype="float16", accum_dtype="f32", out_dtype="float16")
    graph = b.graph([ids, y])
    values = {"ids": np.array([2**63+3], "uint64"), "w": np.eye(2, dtype="float32")}
    loaded = SimpleNamespace(hf_config=SimpleNamespace(params={}),
                             lowered=SimpleNamespace(expand=lambda: graph, weights=SimpleNamespace(aliases={})),
                             _bind=lambda *args: values)
    executor = _CpuCoreIRExecutor(loaded, None, 1, {}, 16, None, "bf16")
    assert not executor.projections
    assert executor.weights["ids"].dtype == "uint64" and int(executor.weights["ids"][0]) == 2**63+3
    executor.panels["w"] = object()
    result = executor._region(_Episode(None), graph, (values["ids"], np.ones((1, 2), "f4"), values["w"]), Event())
    np.testing.assert_array_equal(result[1], np.ones((1, 2), "f2"), strict=True)


def test_float_contracts_on_integer_operands():
    b = _Builder()
    x, y = (b.input(key, (1, 1), "int64") for key in "xy")
    eq = "ij,jk->ik"
    graph = b.graph([
        b.contract(eq, (x, y), x.shape, dtype="float64", accum_dtype="f64", out_dtype="float64"),
        b.contract(eq, (x, y), x.shape, dtype="fp64"),
        b.contract(eq, (x, y), x.shape, dtype="float64", accum_dtype="f32"),
        b.map("mul", x, y, dtype="float64", out_dtype="f64"),
        b.map("add", x, x, dtype="float64"),
    ])
    xs = [np.array([[2**62]]), np.array([[4]])]
    for ys in (ir.run_graph(graph, xs).outputs, cpu(graph, xs)):
        for y, power in zip(ys, [64, 64, 64, 64, 63], strict=True):
            assert y.dtype.kind == "f" and y.item() == float(2**power)
        assert ys[2].dtype == np.float32
    # The accumulator contract also applies without a floating output hint.
    acc = interp._contraction(xs, {"accum_dtype": "fp64"})
    assert acc.dtype == np.float64 and acc.item() == float(2**64)


def test_integral_affine_and_integer_array_validation():
    b = _Builder()
    x = b.input("x", (1,), "int64")
    graph = b.graph([b.affine(x, scale=1.0), b.affine(x, scale=-1.0, bias=2.0),
                     b.map("affine", x, scale=1.0, bias=0.0)])
    assert type(dict(graph.nodes[0].params)["scale"]) is int
    assert type(dict(graph.nodes[1].params)["bias"]) is int
    a = np.array([2**60 + 3])
    for ys in (ir.run_graph(graph, [a]).outputs, cpu(graph, [a])):
        for y, expected in zip(ys, (a, 2-a, a), strict=True):
            np.testing.assert_array_equal(y, expected, strict=True)
    b = _Builder()
    x = b.input("x", (1,), "uint64")
    graph = b.graph([b.map("add", x, b.const(2**63 + 3, (), "uint64"))])
    for bad in (np.array([1.]), np.array([True]), np.array([1], object)):
        with pytest.raises(ir.VerificationError, match="integer array"):
            ir.run_graph(graph, [bad])
    assert ir.run_graph(graph, [[1]]).outputs[0].item() == 2**63 + 4


def test_artifact_operation_dtype_consistency():
    for src, dst in (("int64", "bool"), ("bool", "int64")):
        b = _Builder()
        x = b.input("x", (1,), src)
        graph = b.graph([b.map("bit_and", x, x, dtype=dst)])
        with pytest.raises(ir.VerificationError, match="bitwise"):
            ir.graph_from_canonical_obj(ir.graph_to_canonical_obj(graph))
    b = _Builder()
    x = b.input("x", (1, 1), "int64")
    graph = b.graph([b.map("bit_and", x, x), b.cast(x, "int64"),
                     b.contract("ij,jk->ik", (x, x), x.shape), b.reduce("sum", x), *b.top(x, 1)])
    for i, n in enumerate(graph.nodes):
        key = "dtype" if n.op == O.Cast else "out_dtype"
        for dtype in ("i64", "f64" if n.op == O.Cast else "int8"):
            updated = replace(n, params=ir.make_params({**dict(n.params), key: dtype}))
            obj = ir.graph_to_canonical_obj(replace(graph, nodes=graph.nodes[:i] + (updated,) + graph.nodes[i+1:]))
            if dtype == "i64":
                ir.graph_from_canonical_obj(obj)
            else:
                with pytest.raises(ir.VerificationError, match="dtype mismatch"):
                    ir.graph_from_canonical_obj(obj)


def test_cpu_bound_fp64_weight():
    b = _Builder()
    x, w = (b.input(key, (1, 1), "float64") for key in "xw")
    graph = b.graph([b.linear(x, w, dtype="float64", accum_dtype="f64", out_dtype="float64")])
    expected = np.array([[1 + 2**-30]])
    loaded = SimpleNamespace(hf_config=SimpleNamespace(params={}),
                             lowered=SimpleNamespace(expand=lambda: graph, weights=SimpleNamespace(aliases={})),
                             _bind=lambda *args: {"w": expected.copy()})
    executor = _CpuCoreIRExecutor(loaded, None, 1, {}, 16, None, "bf16")
    assert not executor.projections
    np.testing.assert_array_equal(executor.weights["w"], expected, strict=True)
    actual, = executor._region(_Episode(None), graph, (np.ones_like(expected), executor.weights["w"]), Event())
    np.testing.assert_array_equal(actual, expected, strict=True)


def test_aten_shift_promotion_and_raw_width():
    x, count = np.array([1], "i1"), np.array([8], "i4")
    run("aten.bitwise_left_shift.Tensor", (x, count), np.array([256], "i4"))
    run("aten.bitwise_right_shift.Tensor", (-x, count), np.array([-1], "i4"))
    b = _Builder()
    graph = b.graph([b.map("shl", b.input("x", (1,), "int8"), b.input("count", (1,), "int32"))])
    for evaluate in (ir.run_graph, cpu):
        with pytest.raises(ValueError, match="shift count"):
            evaluate(graph, [x, count])


def test_low_precision_scalars_padding_and_reductions():
    x = np.array([49984], "f2")
    run("aten.mul.Tensor", (x,), np.array([50016], "f2"), 1.0004)
    run("aten.div.Scalar_mode", (np.array([1.], "f2"),), np.array([10.], "f2"), .1,
        kwargs={"rounding_mode": "trunc"})
    run("aten.eq.Scalar", (np.array([.1], "f2"),), [True], .1)
    for inputs in ((x, np.float32(32)), (np.float32(32), x)):
        run("aten.add.Tensor", inputs, np.array([50016], "f2"))
    for dtype in ("bf16", "float16"):
        ins = [spec("x", (1,), dtype)]
        pad = node("aten.constant_pad_nd.default", [ref("x"), [1, 1], .1], spec("y", (3,), dtype))
        graph = ir.import_wire_ir(wire(ins, [pad], "y"))
        xs = [ir.cast_with_rounding([1], dtype)]
        expected = ir.cast_with_rounding([.1, 1, .1], dtype)
        if dtype == "bf16":
            assert expected[0] == .10009765625
        for y, in (ir.run_graph(graph, xs).outputs, cpu(graph, xs)):
            np.testing.assert_array_equal(y, expected, strict=True)
    values = np.array([2**24, 1, -2**24], "f4")
    for op in ("sum", "mean"):
        run(f"aten.{op}.default", (values,), np.float32(0))
    b = _Builder()
    x = b.input("x", (3,), "float32")
    graph = b.graph([b.reduce("sum", x), b.reduce("sum", x, accum_dtype="f32")])
    for default, fp32 in (ir.run_graph(graph, [values]).outputs, cpu(graph, [values])):
        assert default == 1 and fp32 == 0


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_truncdiv_and_edge_adjoints(dtype):
    xs = (np.array([1., -1., 1.], dtype), np.array([.1, .1, 0.], dtype))
    graph = run("aten.div.Tensor_mode", xs, np.array([10., -10., np.inf], dtype),
                kwargs={"rounding_mode": "trunc"})
    assert [dict(n.params).get("op") for n in graph.nodes] == ["truncdiv"]
    backward = ir.build_vjp(graph, verify=True).backward
    for grads in (ir.run_graph(backward, (*xs, np.ones(3, dtype))).outputs, cpu(backward, (*xs, np.ones(3, dtype)))):
        np.testing.assert_array_equal(grads, np.zeros((2, 3)))
    for op, a, b, want in (("rem", 1., .1, -10.), ("pow", 0., -1., -np.inf)):
        x, y = np.array([a], dtype), np.array([b], dtype)
        with np.errstate(divide="ignore"):
            graph = run(op, (x, y), (np.fmod if op == "rem" else np.power)(x, y))
            backward = ir.build_vjp(graph, verify=True).backward
            args = (x, y, np.ones_like(x))
            for _, rhs in (ir.run_graph(backward, args).outputs, cpu(backward, args)):
                assert rhs.item() == want


def test_exact_truncdiv():
    a = 2**60 + 3
    run("truncdiv", ([a, -a, a, -a], [3, 3, -3, -3]), [a//3, -(a//3), -(a//3), a//3])
    run("truncdiv", (np.int64(-a), np.uint64(3)), np.int64(-(a//3)))
    run("truncdiv", (np.uint64(2**64-1), np.int64(-3)), np.int64(-((2**64-1)//3)))
    run("truncdiv", (np.uint64(2**64-1), np.uint64(3)), np.uint64((2**64-1)//3))
    run("truncdiv", (np.int64(-2**63), np.int64(-1)), np.int64(-2**63))


def test_fractional_integer_arange_and_safe_softmax():
    run("aten.arange.start_step", (), [0, 1, 2], .5, 4.5, 1.5, kwargs={"dtype": "torch.int64"})
    run("aten.arange.start_step", (), [5, 4, 3, 2], 5.5, .5, -1.5, kwargs={"dtype": "torch.int64"})
    x = np.array([-np.inf, -np.inf])
    for name in ("softmax", "aten._softmax.default", "aten.softmax.int"):
        run(name, (x,), [np.nan, np.nan], -1)
    run("aten._safe_softmax.default", (x,), [0., 0.], -1)
    b = _Builder()
    graph = b.graph([b.reduce("softmax", b.input("x", (2,), "float64"))])
    for y, in (ir.run_graph(graph, [x]).outputs, cpu(graph, [x])):
        np.testing.assert_array_equal(y, [0., 0.])


def test_symbolic_obligations_and_canonical_rejections():
    n = ir.SymVar("n", 1, 5)
    for expr in (ir.Sub(n, n), ir.Add(ir.SymConst(1), n), ir.Add(1, 2), ir.SymConst(2)):
        graph = ir.CoreGraph((ir.CoreTensor(0, "x", (expr,), "int64"),), (0,), (), (0,))
        restored = ir.graph_from_canonical_obj(json.loads(json.dumps(ir.graph_to_canonical_obj(graph))))
        assert restored == graph and ir.graph_digest(restored) == ir.graph_digest(graph)
        if expr == ir.Sub(n, n):
            for g in (graph, restored):
                with pytest.raises(ir.VerificationError, match="bounds"):
                    ir.run_graph(g, [np.empty(0, "int64")], env={"n": -1})
    obj = json.loads(json.dumps(ir.graph_to_canonical_obj(spine.empty)))
    for invalid in (["tuple"], ["dimension", ["sum", True, [], 0, [], 1]],
                    ["dimension", ["var", "n", [], False, [], 1]],
                    ["dimension", ["var", "n", [], 0, [True], 1]],
                    ["dimension", ["var", "n", [], 0, [], True]]):
        obj[2][6] = ["tuple", ["tuple", "key", invalid]]
        with pytest.raises(ir.VerificationError):
            ir.graph_from_canonical_obj(obj, verify=False)


def test_bad_guards_and_params():
    for code in (0, True, 999, ir.TrapCode.NONE, ir.TrapCode.INDEX_BOUNDS):
        guard = ir.Guard("CAPACITY_CEILING", (1, 2), 0, trap_code=code)
        with pytest.raises(ir.VerificationError):
            ir.graph_from_canonical_obj(ir.graph_to_canonical_obj(replace(spine.empty, guards=(guard,))))
    for args in ((True, 2), (1, "n"), (1, 2, 3)):
        with pytest.raises(ir.VerificationError):
            ir.verify_graph(replace(spine.empty, guards=(ir.Guard("CAPACITY_CEILING", args, 0),)))
    b = _Builder()
    graph = b.graph([b.const((1, 2), (2,), "int64")])
    for params in (dict(value=(1, 2, 3)), dict(value=1, dtype="f64"), dict(value=("a", "b")),
                   dict(value=2**63), dict(value=((1,), (1, 2))), dict(value=spine.empty),
                   dict(value=1, other=((graph.values[0],),))):
        bad = replace(graph, nodes=(replace(graph.nodes[0], params=ir.make_params(params)),))
        with pytest.raises(ir.VerificationError):
            ir.verify_graph(bad)
        with pytest.raises(ir.VerificationError):
            ir.graph_from_canonical_obj(ir.graph_to_canonical_obj(bad), verify="other" not in params)
    for fn in ("bit_and", "shl", "lt", "and"):
        b = _Builder()
        x = b.input("x", (1,), "int64")
        with pytest.raises(ir.VerificationError):
            ir.verify_graph(b.graph([b.map(fn, x, x, dtype="float32")]))


def test_artifact_budgets_and_json(tmp_path):
    path = tmp_path / "graph"
    graph = ir.import_wire_ir(ple_wire("int64"))
    ir.save_selkie_ir(graph, path)
    raw = path.read_bytes()
    for opts in (dict(max_nodes=1), dict(max_depth=4), dict(max_uncompressed_bytes=len(raw)-1)):
        with pytest.raises(ir.VerificationError):
            ir.load_selkie_ir(path, verify=False, **opts)
    compressed = ir.SELKIE_IR_MAGIC + zlib.compress(raw)
    path.write_bytes(compressed)
    assert ir.load_selkie_ir(path, max_uncompressed_bytes=len(raw), max_compressed_bytes=len(compressed)) == graph
    with pytest.raises(ir.VerificationError):
        ir.load_selkie_ir(path, max_compressed_bytes=len(compressed)-1)
    for bad in (compressed[:-1], compressed+b"x", ir.SELKIE_IR_MAGIC+zlib.compress(b" " * 2**20)):
        path.write_bytes(bad)
        with pytest.raises(ir.VerificationError):
            ir.load_selkie_ir(path, max_uncompressed_bytes=len(raw))
    for field in ('"a":1,"a":1', '"a":NaN', '"a":Infinity', '"a":-Infinity', '"a":1e999'):
        for data, load in ((raw, ir.load_selkie_ir), (json.dumps(ple_wire("int64")).encode(), ir.import_wire_ir_file)):
            path.write_bytes(b'{"extra":{' + field.encode() + b'},' + data[1:])
            with pytest.raises(ir.VerificationError):
                load(path)


def test_aten_overloads_and_layout_edges():
    a = np.array([-2**60-3, 7], "int64")
    run("aten.div.Scalar_mode", (a,), [-((2**60+3)//3), 2], 3, kwargs={"rounding_mode": "trunc"})
    run("aten.div.Tensor_mode", ([-3, 5], [2, -2]), np.array([-1.5, -2.5], "f4"),
        kwargs={"rounding_mode": None})
    run("aten.div.Tensor_mode", ([-3., 5.], [2., -2.]), [-1., -2.], kwargs={"rounding_mode": "trunc"})
    empty = np.empty((2, 0))
    run("aten.split.Tensor", (empty,), [empty], 0, 1, multi=True)
    for dim in (-1, 0):
        run("aten.squeeze.dim", (2.,), 2., dim)
    x = np.arange(12.).reshape(3, 4)
    run("aten.index_select.default", (x, 1), x[:, 1:2], args=[ref("0"), 1, ref("1")])
    run("aten.constant_pad_nd.default", (x,), np.pad(x[:-1, 1:], ((1, 0), (0, 2))), [-1, 2, 1, -1])
    for a, b in (("f2", "f4"), ("i4", "i8")):
        run("aten.cat.default", (x.astype(a), x.astype(b)), np.vstack((x, x)).astype(b),
            args=[[ref("0"), ref("1")]])
    run("aten.topk.default", ([np.nan, 3., 5., np.inf],), ([np.nan, np.inf], [0, 3]), 2, multi=True)


def test_static_constructors_and_mutations():
    run("aten.arange.default", (), np.arange(5), 5)
    run("aten.arange.start", (), np.arange(-3, 5), -3, 5)
    run("aten.arange.start_step", (), np.arange(8, -3, -2), 8, -3, -2)
    run("aten.arange.start_step", (), np.arange(0., 2., .25, dtype="f4"), 0., 2., .25)
    for name, value in (("ones", 1), ("zeros", 0)):
        run(f"aten.{name}.default", (), np.full((2, 3), value, "f4"), [2, 3])
        run(f"aten.new_{name}.default", (np.int64(2),), np.full((2, 3), value, "i8"), [2, 3])
    run("aten.full.default", (), np.full((3,), 8), [3], 8)
    x = np.arange(6.).reshape(2, 3)
    run("aten.tril.default", (x,), np.tril(x, -1), -1)
    run("aten.triu.default", (x,), np.triu(x, 1), 1)
    run("aten.fill_.Scalar", (x,), np.full_like(x, 3), 3)
    for suffix in ("", "_"):
        run(f"aten.masked_fill{suffix}.Scalar", (x, x > 2), np.where(x > 2, 10., x), 10.)


def test_dtype_and_argument_rejections():
    x = ref("x")
    f = spec("x", [1, 1], "float32")
    boolean = spec("x", [1, 1], "bool")
    y = {**f, "name": "y"}
    stats = [y, {**y, "name": "mean"}, {**y, "name": "inv"}]
    for inp, bad in (
        (boolean, node("aten.sub.Tensor", [x, x], {**boolean, "name": "y"})),
        (boolean, node("aten.div.Tensor", [x, x], y)),
        (boolean, node("aten.add.Tensor", [x, x], y)),
        (f, node("aten.mm.default", [x, x], spec("y", [1, 1], "float16"))),
        (f, node("aten.mul.Tensor", [x, x], spec("y", [1, 1], "int64"))),
        (f, node("aten.neg.default", [x], spec("y", [1, 1], "bool"))),
        (f, node("aten.native_layer_norm.default", [x, [1], None, None, 1e-5], y)),
        (f, node("aten.layer_norm.default", [x, [1], None, None, 1e-5], stats)),
        (f, node("aten.layer_norm.default", [x, [True], None, None, 1e-5], y)),
        (f, node("aten.topk.default", [x, 1, -1, True, "bad"], [y, spec("idx", [1, 1], "int64")])),
        (f, node("aten.addmm.default", [x, x, x], y, alpha=True)),
        (f, node("aten.addmm.default", [x, x, x], y, beta=x)),
        (f, node("sdpa", [x, x, x], y, dropout_p=False)),
        (f, node("sdpa", [x, x, x], y, is_causal=1)),
        (f, node("sdpa", [x, x, x], y, enable_gqa=0)),
        (f, node("aten.arange.default", [True], spec("y", [1], "int64"))),
    ):
        with pytest.raises(ir.AotImportError) as error:
            ir.import_wire_ir(wire([inp], [bad], "y"))
        assert error.value.node_index == 0 and error.value.op == bad["op"]


def test_subprocess_limits_and_custom_script(tmp_path):
    script = tmp_path / "export.py"
    path = tmp_path / "nested" / "model.selkie_ir"

    def export(**kwargs):
        return ir.export_hf_via_subprocess(path, builtin="test", exporter_script=script, **kwargs)

    for body, options, category in (
        (None, {}, "EXPORTER_NOT_FOUND"),
        ("", {"exporter_python": tmp_path / "missing"}, "EXPORTER_NOT_FOUND"),
        ("", {}, "MISSING_EXPORT_OUTPUT"),
        ("import time; time.sleep(5)", {"timeout_s": .1}, "EXPORT_TIMEOUT"),
        ("import sys; sys.stderr.write('a'*100000); sys.exit(2)", {"max_stderr_bytes": 16}, "EXPORT_FAILED"),
    ):
        if body is not None:
            script.write_text(body)
        with pytest.raises(ir.AotImportError) as error:
            export(**options)
        assert error.value.category == category
        if category == "EXPORT_FAILED":
            assert error.value.message == "a"*16
    script.write_text("import pathlib, sys\npathlib.Path(sys.argv[-1]).write_text(" +
                      repr(json.dumps(ple_wire("int64"))) + ")")
    assert export() == ir.load_selkie_ir_artifact(path).digest
    result = subprocess.check_output([sys.executable, "-m", "selkie", "import-hf", "--json",
                                      "--builtin", "llama_mini", "--exporter-script", script, "--out", path])
    assert json.loads(result)["graph_digest"] == ir.graph_digest(ir.import_wire_ir(ple_wire("int64")))


def test_cli_import_errors(tmp_path):
    path = tmp_path / "graph"
    ir.save_selkie_ir(spine.empty, path)
    source = tmp_path / "input"
    source.write_text(json.dumps(wire([], [node("unknown", [], spec("y"))], "y")))
    command = [sys.executable, "-m", "selkie", "import-hf", "--json"]
    for flag in (["--out", path], ["--compress"], ["--exporter-python", "unused"], ["--exporter-script", "unused"]):
        result = subprocess.run([*command, "--verify", path, *flag], capture_output=True)
        assert result.returncode and flag[0] in json.loads(result.stdout)["error"]
    for flag in (["--exporter-python", "unused"], ["--exporter-script", "unused"], []):
        result = subprocess.run([*command, "--wire", source, "--out", path, *flag], capture_output=True)
        assert result.returncode
        error = json.loads(result.stdout)
        if flag:
            assert flag[0] in error["error"]
        else:
            assert (error["category"], error["node_index"], error["op"]) == ("UNSUPPORTED_OP", 0, "unknown")


@pytest.mark.parametrize("mutation", ["aten.fill_.Scalar", "aten.add_.Scalar", "aten.masked_fill_.Scalar"])
@pytest.mark.parametrize("target", ["x", "view"])
def test_reject_mutation_in_aliased_wire(mutation, target):
    shape = (4,) if target == "x" else (2, 2)
    inputs = [spec("x", (4,), "float32"), spec("mask", shape, "bool")]
    args = [ref(target), ref("mask"), 7.] if "masked_fill" in mutation else [ref(target), 7.]
    nodes = [node("aten.view.default", [ref("x"), [2, 2]], spec("view", (2, 2), "float32")),
             node(mutation, args, spec("updated", shape, "float32")),
             node("aten.mul.Tensor", [ref("x"), 2], spec("result", (4,), "float32"))]
    with pytest.raises(ir.AotImportError, match="unsupported in-place mutation on view or aliased tensor"):
        ir.import_wire_ir(wire(inputs, nodes, "result"))


def test_real_recorder_mutations_and_scalar_precision():
    if importlib.util.find_spec("torch") is None:
        pytest.skip("external exporter dependency unavailable")
    program = """
from tools import aot_export_hf as export
import json
t = export.torch
def mutate(x, mode):
    y = x.detach() if mode == 'detach' else x.view(2, 2)
    if mode == 'fill':
        y.fill_(7.)
    elif mode == 'add':
        t.ops.aten.add_.Scalar(y, 1)
    else:
        x.fill_(7.)
    return x * 2
for mode in ('fill', 'add', 'base', 'detach'):
    for device in ('cpu', 'meta'):
        x = t.arange(4, dtype=t.float32, device=device)
        try:
            export.trace_function(lambda x: mutate(x, mode), {'x':x})
        except ValueError as exc:
            assert str(exc) == 'unsupported in-place mutation on view or aliased tensor'
        else:
            raise AssertionError(mode)
        if device == 'cpu':
            assert x.tolist() == [0., 1., 2., 3.]
cases = []
def check(fn, **xs):
    trace = export.trace_function(fn, {k:v.to('meta') for k,v in xs.items()})
    cases.append((trace, [v.tolist() for v in xs.values()], fn(**xs).tolist()))
for dt in (t.float16, t.bfloat16):
    check(lambda x: x * 1.0004, x=t.tensor([49984], dtype=dt))
    check(lambda x: x * 1.003, x=t.tensor([1.5], dtype=dt))
    check(lambda x: x == 0.1, x=t.tensor([0.1], dtype=dt))
    check(lambda x: export.F.pad(x, (1,1), value=0.1), x=t.ones(1, dtype=dt))
    check(lambda x,y: x + y, x=t.ones(2, dtype=dt), y=t.tensor(0.25, dtype=t.float32))
check(lambda x: x.sum(), x=t.tensor([2**24, 1, -2**24], dtype=t.float32))
check(lambda x: t.arange(.5, 4.5, 1.5, dtype=t.int64, device=x.device), x=t.ones(1))
check(lambda x,y: t.bitwise_left_shift(x,y), x=t.tensor([1], dtype=t.int8), y=t.tensor([8], dtype=t.int32))
for dt in (t.float32, t.float64):
    for fn,a,b,expected in ((t.fmod,1.,.1,-10.), (t.pow,0.,-1.,-t.inf)):
        x = t.tensor(a, dtype=dt, requires_grad=True)
        y = t.tensor(b, dtype=dt, requires_grad=True)
        fn(x,y).backward()
        assert y.grad.item() == expected
print(json.dumps(cases, allow_nan=False))
"""
    for trace, inputs, expected in json.loads(subprocess.check_output([sys.executable, "-c", program])):
        graph = ir.import_wire_ir(trace)
        xs = [ir.cast_with_rounding(v, graph.values[i].dtype) for v, i in zip(inputs, graph.inputs, strict=True)]
        expected = ir.cast_with_rounding(expected, graph.values[graph.outputs[0]].dtype)
        for y, in (ir.run_graph(graph, xs).outputs, cpu(graph, xs)):
            np.testing.assert_array_equal(y, expected, strict=True)


def test_real_meta_traces_and_autograd(tmp_path):
    if importlib.util.find_spec("torch") is None:
        pytest.skip("external exporter dependency unavailable")
    # Only the standalone exporter process loads the optional framework.
    program = """
from tools import aot_export_hf as export
import json
t, F = export.torch, export.F
t.set_num_threads(1)
def array(x):
    return x.float().tolist()
cases = []
for dtype in (t.float16, t.bfloat16, t.float32):
    x = t.linspace(-1, 2, 64).reshape(1, 2, 4, 8).to(dtype)
    for fn in (lambda x: F.rms_norm(x, [8]),
               lambda x: F.scaled_dot_product_attention(x, x, x, is_causal=True),
               lambda x: x + t.arange(8, device=x.device),
               lambda x, w, b: t.native_layer_norm(x, [8], w, b, 1e-5)):
        inputs = {'x':x}
        if fn.__code__.co_argcount == 3:
            inputs.update(w=t.linspace(.5, 1.5, 8), b=t.zeros(8))
        trace = export.trace_function(fn, {k:v.to('meta') for k,v in inputs.items()})
        result = fn(**inputs)
        ys = (result,) if isinstance(result, t.Tensor) else result
        cases.append((trace, list(map(array, inputs.values())), list(map(array, ys)), list(map(str, (y.dtype for y in ys)))))
x = t.empty(3, device='meta')
c = t.ones(3, device='meta')
with export.Recorder({'x':x}) as recorder:
    y = x + c
    recorder.__torch_dispatch__(lambda a: (a, None), (), (y,))
assert len(recorder.inputs) == 2 and recorder.nodes[-1]['out'][1] is None
grads = []
for fn in (t.remainder, t.fmod, t.pow):
    a = t.tensor([-3., 3.], dtype=t.float64, requires_grad=True)
    b = t.tensor([2., 2.], dtype=t.float64, requires_grad=True)
    fn(a,b).sum().backward()
    grads.append([[v if v == v else None for v in x.grad.tolist()] for x in (a,b)])
print(json.dumps([cases, grads], allow_nan=False))
"""
    cases, grads = json.loads(subprocess.check_output([sys.executable, "-c", program]))
    for trace, inputs, expected, types in cases:
        path = tmp_path / "trace.json"
        path.write_text(json.dumps(trace, allow_nan=False))
        graph = ir.import_wire_ir_file(path)
        xs = [ir.cast_with_rounding(v, graph.values[i].dtype) for v, i in zip(inputs, graph.inputs, strict=True)]
        for ys in (ir.run_graph(graph, xs).outputs, cpu(graph, xs)):
            for actual, want, kind in zip(ys, expected, types, strict=True):
                assert actual.dtype == ("float16" if kind == "torch.float16" else "float32")
                tol = {"torch.bfloat16": .008, "torch.float16": .001, "torch.float32": 2e-6}[kind]
                np.testing.assert_allclose(actual, want, atol=tol, rtol=tol)
    a, b = np.array([-3., 3.]), np.array([2., 2.])
    for op, fn, want in zip(("mod", "rem", "pow"), (np.remainder, np.fmod, np.power), grads, strict=True):
        graph = run(op, (a, b), fn(a, b))
        actual = ir.run_graph(ir.build_vjp(graph).backward, [a, b, np.ones_like(a)]).outputs
        np.testing.assert_allclose(actual, np.asarray(want, dtype="float64"), equal_nan=True, rtol=1e-13)
