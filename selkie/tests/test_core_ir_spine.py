"""Executable contracts for the compositional tensor IR."""
from dataclasses import FrozenInstanceError, replace
import math
import subprocess
import sys
import time

import numpy as np
import pytest

import selkie.core_ir as ir
from selkie.contracts import OrderPolicy, VerificationError


Op = ir.CoreOp
empty = ir.CoreGraph((), (), (), ())
bounded = ir.CoreMeta(order_policy=OrderPolicy.BOUNDED)


def tensor(key, shape=(), dtype="float64"):
    return ir.CoreTensor(key, f"value_{key}", shape, dtype)


def node(primitive, inputs=(), outputs=(), *, effects=(), regions=(), meta=ir.CoreMeta(), **params):
    return ir.CoreNode(primitive, inputs, outputs, ir.make_params(params), regions, effects, meta)


def single(primitive, inputs, outputs, **params):
    values = inputs + outputs
    args = tuple(t.id for t in inputs)
    results = tuple(t.id for t in outputs)
    return ir.CoreGraph(values, args, (node(primitive, args, results, **params),), results)


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def run_one(primitive, args, expected, **params):
    args = tuple(np.asarray(x) for x in args)
    inputs = tuple(tensor(i, a.shape, a.dtype.name) for i, a in enumerate(args))
    # Emulated BF16 casts have a logical dtype distinct from NumPy storage.
    cast_dtype = params.get("dtype") if primitive is Op.Cast else None
    outputs = tuple(tensor(i + len(args), np.shape(a), cast_dtype or np.asarray(a).dtype.name)
                    for i, a in enumerate(expected))
    graph = single(primitive, inputs, outputs, **params)
    result = ir.run_graph(graph, args)
    assert not ir.is_faulted(result.fault_slot)
    assert len(result.outputs) == len(expected)
    for value, reference in zip(result.outputs, expected):
        if np.asarray(reference).dtype.kind in "iub":
            np.testing.assert_array_equal(value, reference)
        else:
            check(value, reference)
    return result.outputs


def test_schema_and_ssa():
    assert len(Op) == 22
    assert {op.value for op in Op} == set("""
        IndexedContraction SemiringMap Reduce AssociativeScan RaggedGather RaggedScatter
        TopK View Broadcast Pad Concat Split Iota Const Cast QuantDequant StructuredCond
        StructuredWhile StateRead StateWrite SelectSample BoundaryContractOp
    """.split())
    assert ir.make_params({"z": [1, 2], "a": 0}) == (("a", 0), ("z", (1, 2)))
    for params in ((("b", 2), ("a", 3)), (("a", 1), ("a", 2)), ((3, 1),)):
        with pytest.raises(VerificationError):
            ir.CoreNode(Op.Const, params=params)
    for cls in (tensor(0), empty, ir.SymVar("x"), ir.CoreMeta(), ir.EffectToken(0, "x", 0)):
        assert not hasattr(cls, "__dict__")
    with pytest.raises(FrozenInstanceError):
        empty.outputs = (1,)
    graph = single(Op.SemiringMap, (tensor(0),), (tensor(1),), op="neg")
    for invalid in (replace(graph, inputs=()), replace(graph, values=(tensor(0), tensor(0))),
                    replace(graph, nodes=graph.nodes * 2), replace(graph, outputs=(3,)),
                    replace(graph, values=(tensor(0, (-1,)), tensor(1))),
                    replace(graph, nodes=(replace(graph.nodes[0], op="Add"),))):
        with pytest.raises(VerificationError):
            ir.verify_graph(invalid)


def test_symbolic_canonicalization_and_proofs():
    x, y, z = ir.SymVar("x", 1, 8, 2), ir.SymVar("y"), ir.SymVar("z")
    assert ir.dim(ir.SymConst(3)) == 3
    assert ir.sym_mul(x, 0) == 0 and ir.sym_mul(1, x) == x
    assert ir.sym_add(x, 0) == ir.sym_sub(x, 0) == ir.sym_floordiv(x, 1) == x
    assert ir.sym_min(x, x) == ir.sym_max(x, x) == x
    for op in (ir.Add, ir.Mul, ir.Min, ir.Max):
        left, right = op(op(x, y), z), op(y, op(z, x))
        assert ir.dim(left) == ir.dim(right)
        assert ir.canonical_key(left) == ir.canonical_key(right)
        assert ir.sym_hash(left) == ir.sym_hash(right)
    assert len(ir.sym_hash(x)) == 64 and ir.sym_hash(x) != ir.sym_hash(y)
    assert ir.sym_ceildiv(ir.Mul(8, x), 4) == ir.sym_mul(x, 2)
    assert ir.sym_floordiv(ir.Mul(x, y), x) == y
    assert ir.prove_equal(ir.Mul(ir.Add(x, 3), y), ir.Add(ir.Mul(y, x), ir.Mul(3, y)))
    assert ir.prove_equal(x, ir.SymVar("x"))
    assert not ir.prove_equal(x, ir.SymVar("x", provenance_ssa="other"))
    assert not ir.prove_equal(x, y) and not ir.prove_equal(1, 2)
    assert not ir.prove_equal(ir.SymSum(3), ir.SymSum(4))
    facts = ir.SymAssumptions(((x, y), (y, z)), ((y, 8),))
    assert ir.prove_equal(x, z, facts)
    assert ir.prove_equal(ir.Mul(x, 2), ir.Add(z, y), facts)
    assert ir.prove_divisible(ir.Mul(4, z), 32, facts)
    assert ir.prove_divisible(ir.Add(ir.Mul(2, x), 12), 4)
    assert ir.prove_divisible(ir.Add(y, y), 2)
    assert not ir.prove_divisible(ir.Add(y, 1), 2)
    assert ir.prove_divisible(-12, 6)
    assert ir.prove_in_bounds(x, 9) and not ir.prove_in_bounds(x, 8)
    assert not ir.prove_in_bounds(-1, 8)
    assert ir.prove_in_bounds(ir.Sub(x, 1), x)
    assert ir.prove_equal(ir.Add(x, 1), ir.Mul(2, z),
                          ir.SymAssumptions(((ir.Add(x, 1), y), (y, ir.Mul(2, z)))))
    assert ir.prove_in_bounds(y, z, ir.SymAssumptions(bounds=((ir.Sub(z, y), 1, None),)))
    assert ir.prove_reshape_volume((), (1,)) and ir.prove_reshape_volume((x, 0), (0,))
    assert ir.prove_reshape_volume((2, x, y), (ir.Mul(y, 2), x))
    assert not ir.prove_reshape_volume((x, 2), (x, 3))
    assert ir.static_numel(()) == 1 and ir.static_numel((x, 0)) == 0
    assert ir.is_symbolic((x, 2)) and ir.static_numel((x, 2)) is None
    for n in (0, -1):
        with pytest.raises(VerificationError):
            ir.prove_divisible(x, n)


def test_intervals_and_resolution():
    x = ir.SymVar("x", -5, 7)
    y = ir.SymSum(5, hi=9)
    assert ir.sym_bounds(ir.Mul(x, y)) == (-45, 63)
    assert ir.sym_bounds(ir.Sub(x, y)) == (-14, 7)
    assert ir.sym_bounds(ir.Add(x, y)) == (-5, 16)
    assert ir.sym_bounds(ir.Min(x, y)) == (-5, 7)
    assert ir.sym_bounds(ir.Max(x, y)) == (0, 9)
    assert ir.sym_bounds(ir.FloorDiv(x, 3)) == (-2, 2)
    assert ir.sym_bounds(ir.CeilDiv(x, 3)) == (-1, 3)
    assert ir.sym_bounds(ir.SymVar("n"), ir.SymAssumptions(bounds=((ir.SymVar("n"), 4, 9),))) == (4, 9)
    assert ir.resolve(ir.FloorDiv(x, 3), {"x": -4}) == -2
    assert ir.resolve(ir.CeilDiv(x, 3), {"x": -4}) == -1
    assert ir.resolve_shape((ir.Add(y, 1),), {}, {5: np.array([2, 3])}) == (6,)
    for func in (lambda: ir.dim(True), lambda: ir.resolve(x, {"x": True}),
                 lambda: ir.resolve(ir.FloorDiv(x, 0), {"x": 2}),
                 lambda: ir.resolve(x, {}), lambda: ir.resolve(y, {}, {5: [-1]}),
                 lambda: ir.resolve(y, {}), lambda: ir.resolve_shape((-1,), {}),
                 lambda: ir.resolve(y, {}, {5: [True]})):
        with pytest.raises(ValueError):
            func()


def test_shape_proofs():
    x, y = ir.SymVar("x"), ir.SymVar("y")
    for params in ({"equation": "ij,jk->ik"}, {"lhs_axes": (1,), "rhs_axes": (0,)}):
        graph = single(Op.IndexedContraction, (tensor(1, (2, x)), tensor(2, (y, 3))),
                       (tensor(3, (2, 3)),), **params)
        with pytest.raises(VerificationError, match="node 0"):
            ir.verify_graph(graph)
        assert ir.verify_graph(graph, assumptions=ir.SymAssumptions(((x, y),))).ok
    quant = single(Op.QuantDequant, (tensor(0, (x,)),), (tensor(1, (x,)),),
                   codec="q4_g64_affine", group_axis=-1, group_size=64)
    with pytest.raises(VerificationError, match="divisibility"):
        ir.verify_graph(quant)
    ir.verify_graph(quant, assumptions=ir.SymAssumptions(divisibilities=((x, 64),)))
    for op, params in ((Op.View, {}), (Op.Broadcast, {}), (Op.Split, {"sizes": (3,)}),
                       (Op.Concat, {}), (Op.Pad, {"pads": ((2, 1),)}),
                       (Op.QuantDequant, {"group_axis": 0, "group_size": 4})):
        with pytest.raises(VerificationError):
            ir.verify_graph(single(op, (tensor(0, (2,)),), (tensor(1, (3,)),), **params))


def test_contractions_and_tensor_operations():
    a = np.arange(6.).reshape(2, 3)
    b = np.arange(12.).reshape(3, 4)
    for params in ({}, {"equation": "ij,jk->ik"}, {"lhs_axes": (1,), "rhs_axes": (0,)}):
        run_one(Op.IndexedContraction, (a, b), (a @ b,), **params)
    run_one(Op.View, (a,), (a.T,), perm=(1, 0))
    run_one(Op.View, (a,), (a.ravel(),), shape=(6,))
    run_one(Op.View, (a,), (a[None],), kind="unsqueeze", axis=0)
    run_one(Op.View, (a[None],), (a,), kind="squeeze", axis=0)
    run_one(Op.Broadcast, (a[0],), (np.stack((a[0], a[0])),), shape=(2, 3))
    for mode in ("constant", "edge"):
        pads = ((1, 0), (0, 2))
        run_one(Op.Pad, (a,), (np.pad(a, pads, mode),), mode=mode, pads=pads)
    run_one(Op.Concat, (a, a), (np.vstack((a, a)),), axis=0)
    run_one(Op.Split, (a,), (a[:, :1], a[:, 1:]), axis=1, sizes=(1, 2))
    run_one(Op.Iota, (), (np.array([[2, 5, 8]] * 2),), shape=(2, 3), start=2, step=3, axis=1)
    run_one(Op.Const, (), (np.ones((2, 3)),), shape=(2, 3), value=1.)
    run_one(Op.TopK, ([2., 3., 3., 1.],), ([3., 3.], [1, 2]), axis=0, k=2)
    run_one(Op.TopK, ([2., 3., 3., 1.],), ([1., 2.], [3, 0]), axis=0, k=2, largest=False)


def test_semiring_maps():
    x, y = np.array([0.25, 2.]), np.array([1., 1.5])
    sigmoid = 1. / (1. + np.exp(-x))
    gelu = x * .5 * (1 + np.array([math.erf(v / math.sqrt(2)) for v in x]))
    for name, expected in {
        "neg": -x, "abs": abs(x), "exp": np.exp(x), "log": np.log(x), "sqrt": np.sqrt(x),
        "rsqrt": 1 / np.sqrt(x), "silu": x * sigmoid, "gelu": gelu, "sigmoid": sigmoid,
        "tanh": np.tanh(x), "relu": x, "identity": x, "square": x*x, "sin": np.sin(x),
        "cos": np.cos(x), "not": ~x.astype(bool),
    }.items():
        run_one(Op.SemiringMap, (x,), (expected,), op=name)
    for name, expected in {
        "add": x+y, "sub": x-y, "mul": x*y, "div": x/y, "max": np.maximum(x, y),
        "min": np.minimum(x, y), "swiglu": x*sigmoid*y, "geglu": gelu*y,
        "tropical_add": np.maximum(x, y), "eq": x == y, "ne": x != y, "lt": x < y,
        "le": x <= y, "gt": x > y, "ge": x >= y, "and": np.logical_and(x, y),
        "or": np.logical_or(x, y),
    }.items():
        run_one(Op.SemiringMap, (x, y), (expected,), op=name)
    run_one(Op.SemiringMap, (x,), (x*2+3,), op="affine", scale=2, bias=3)
    run_one(Op.SemiringMap, (x,), (2*np.tanh(x/2),), op="softcap", cap=2)
    run_one(Op.SemiringMap, (x,), ([.5, 1.],), op="clamp", lo=.5, hi=1)
    run_one(Op.SemiringMap, (x < y, x, y), (np.minimum(x, y),), op="where")


def test_reductions_and_scans():
    a = np.array([[1., 3., 2.], [-3., 2., 4.]])
    for name in ("sum", "mean", "max", "min", "prod"):
        run_one(Op.Reduce, (a,), (getattr(np, name)(a, axis=1),), op=name)
    run_one(Op.Reduce, (a,), (np.sum(a*a, 0),), op="sum_sq", axis=0)
    run_one(Op.Reduce, (a,), (np.log(np.exp(a).sum(-1)),), op="lse")
    run_one(Op.Reduce, (a,), (np.exp(a)/np.exp(a).sum(-1, keepdims=True),), op="softmax")
    run_one(Op.Reduce, (a,), (a.max(-1), a.argmax(-1)), op="argmax_pair")
    run_one(Op.Reduce, (a,), (abs(a).max(-1).astype(np.float32).view(np.uint32),), op="max_abs_bits")
    for policy in (OrderPolicy.EXACT, OrderPolicy.ORDERED):
        x = np.array([1e20, 1., 1., 1., -1e20, 1., 1., 1.])
        run_one(Op.Reduce, (x,), (3.,), op="sum", meta=ir.CoreMeta(order_policy=policy))
    for name, fn in (("sum", np.add), ("prod", np.multiply), ("max", np.maximum), ("min", np.minimum)):
        run_one(Op.AssociativeScan, (a,), (fn.accumulate(a, axis=1),), op=name, axis=1)
    run_one(Op.AssociativeScan, ([2., 3., 4.], [1., 2., 3.]), ([1., 5., 23.],), op="affine")


def test_rounding_and_quantization():
    x = np.array([1 + 2.**-8, 1 + 3 * 2.**-8, -1 - 2.**-8, 2.**-134, 3 * 2.**-134])
    ref = np.array([1., 1 + 2.**-6, -1., 0., 2.**-132])
    for dtype in ("bfloat16", "bf16"):
        rounded, = run_one(Op.Cast, (x,), (ref,), dtype=dtype, rounding_fence=True)
        assert rounded.dtype == np.float32
        np.testing.assert_array_equal(rounded, ref)
    assert ir.bf16_round_f64(np.nextafter(x[0], 2.)) == 1 + 2.**-7
    x = [1.0625, 1.1875, 2.**-10, 3 * 2.**-10, 500., -np.inf, -430.]
    expected = [1., 1.25, 0., 2.**-8, 448., -448., -416.]
    np.testing.assert_array_equal(ir.fp8_e4m3fn_round_f64(x), expected)
    run_one(Op.QuantDequant, (x,), (expected,), codec="fp8_e4m3fn")
    for dtype in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
                  "float16", "float32", "float64", "bool"):
        z = np.array([0., 1.125, 21.3])
        assert ir.cast_with_rounding(z, dtype).dtype == np.dtype(dtype)
        np.testing.assert_array_equal(ir.cast_with_rounding(z, dtype), z.astype(dtype))
    run_one(Op.QuantDequant, ([1., 2.],), ([1., 2.],), codec="identity")
    for codec, limit in (("q4_g128_sym", 7.), ("q8_row", 127.), ("int8_sym", 127.)):
        run_one(Op.QuantDequant, ([-limit, 1.5, 2.5, limit],), ([-limit, 2., 2., limit],), codec=codec)
    run_one(Op.QuantDequant, ([-5., -.5, 1.5, 10.],), ([-5., 0., 2., 10.],), codec="q4_g64_affine")
    run_one(Op.QuantDequant, ([0., .25, .75, 2.5, 6.],), ([0., 0., 1., 2., 6.],), codec="nvfp4")
    run_one(Op.QuantDequant, ([1.25, 5.],), ([1., 3.],), codec="q4_g64_affine",
            scale=.5, zero_point=9)


def test_sampling():
    for mode in ("argmax", "greedy"):
        run_one(Op.SelectSample, ([1., 4., 4.],), (1,), mode=mode)
    logits = np.array([1., 4., 2.])
    probs = np.exp(logits) / np.exp(logits).sum()
    for seed in (1, 3, 4):
        expected = np.random.default_rng(seed).choice(3, p=probs)
        run_one(Op.SelectSample, (logits,), (expected,), mode="categorical", rng_seed=seed)
        run_one(Op.SelectSample, (logits,), (1,), mode="top_p", top_p=.5, rng_seed=seed)


def ragged(scatter=False, **params):
    base = tensor(0, (3,))
    idx = tensor(1, (2,), "int64")
    args = (base, idx, tensor(2, (2,))) if scatter else (base, idx)
    graph = single(Op.RaggedScatter if scatter else Op.RaggedGather, args,
                   (tensor(3, (3,) if scatter else (2,)),), **params)
    return replace(graph, guards=ir.verify_graph(graph, require_guards=False).guards_required)


@pytest.mark.parametrize("scatter", [False, True])
def test_ragged_guards(scatter):
    graph = ragged(scatter, meta=ir.CoreMeta(source_op_id="route"))
    assert len(graph.guards) == 1 + int(scatter)
    for guard in graph.guards:
        others = tuple(g for g in graph.guards if g != guard)
        for bad in ((), (replace(guard, before_node=1),), (replace(guard, args=(1, 9)),),
                    (replace(guard, source_op_id="different"),)):
            with pytest.raises(VerificationError, match="route"):
                ir.verify_graph(replace(graph, guards=others + bad))
    args = ([1., 2., 3.], [2, 0]) + (([6., 7.],) if scatter else ())
    check(ir.run_graph(graph, args).outputs[0], [7., 2., 6.] if scatter else [3., 1.])
    args = ([1., 2., 3.], [0, 0], [4., 7.])
    if scatter:
        with pytest.raises(ir.CoreTrapError) as error:
            ir.run_graph(graph, args)
        assert error.value.trap_code is ir.TrapCode.SCATTER_INJECTIVE
        for policy, value in (("accumulate_ordered", 12.), ("last_wins", 7.)):
            result = ir.run_graph(ragged(True, collision_policy=policy), args)
            check(result.outputs[0], [value, 2., 3.])
    else:
        result = ir.run_graph(ragged(mask=(True, False), default_value=-2), (args[0], [0, 9]))
        check(result.outputs[0], [1., -2.])


def test_route_count_shared_through_dispatch_and_scatter():
    rows = ir.SymSum(7, hi=1024)
    values = (tensor(0, (rows, 2)), tensor(1, (rows,), "int64"), tensor(2, (rows, 2)),
              tensor(3, (2, 2)), tensor(4, (rows, 2)), tensor(5, (rows, 2)))
    nodes = (node(Op.Iota, (), (1,), shape=(rows,)), node(Op.RaggedGather, (0, 1), (2,)),
             node(Op.IndexedContraction, (2, 3), (4,), equation="ij,jk->ik"),
             node(Op.RaggedScatter, (0, 1, 4), (5,)))
    graph = ir.CoreGraph(values, (0, 3), nodes, (5,))
    x = np.arange(6.).reshape(3, 2)
    result = ir.run_graph(graph, {"value_0": x, 3: np.eye(2)*2}, counts={7: (1, 2)})
    check(result.outputs[0], 2*x)


def test_guard_cannot_use_an_undefined_index():
    graph = ragged()
    indices = node(Op.Iota, (), (1,), start=2)
    graph = replace(graph, inputs=(0,), nodes=(indices,) + graph.nodes)
    with pytest.raises(VerificationError, match="INDEX_BOUNDS"):
        ir.verify_graph(graph)
    ir.verify_graph(replace(graph, guards=(replace(graph.guards[0], before_node=1),)))


slot = ir.StateSlotDesc("memory", (), "float64")
initial = ir.EffectToken(0, "memory", 0)
advanced = replace(initial, id=1, version=1)
journal = replace(initial, id=2, phase="staged_journal")
written = replace(journal, id=3, version=1)


def effect(start, end, rule="in_place"):
    return ir.Effect("memory", start.version, token_in=start.id, token_out=end.id if end else None,
                     phase=start.phase, commit_rule=rule)


def state_graph(nodes, tokens_in=(initial,), tokens_out=(advanced,), desc=slot):
    return ir.CoreGraph((tensor(0), tensor(1), tensor(2)), (0,), nodes, (),
                        tokens_in=tokens_in, tokens_out=tokens_out, state_slots=(desc,))


write = node(Op.StateWrite, (0,), effects=(effect(initial, advanced),))


def test_linear_effects():
    for tokens in ((initial, initial), (initial, replace(initial, id=5))):
        with pytest.raises(VerificationError):
            ir.verify_graph(state_graph((write,), tokens_in=tokens))
    for graph in (state_graph((write, write)), state_graph((write,), tokens_out=()),
                  state_graph((write,), tokens_out=(replace(advanced, version=2),)),
                  state_graph((write,), desc=replace(slot, writable=False)),
                  state_graph((write,), desc=replace(slot, lifetime="prefix_immutable"))):
        with pytest.raises(VerificationError):
            ir.verify_graph(graph)
    for args in ((1, "", 0), (1, "x", -1), (1, "x", 0, "other")):
        with pytest.raises(VerificationError):
            ir.EffectToken(*args)
    snap = replace(initial, phase="readonly_snap")
    reads = tuple(node(Op.StateRead, (), (i,), effects=(effect(snap, None),)) for i in (1, 2))
    graph = state_graph(reads, (snap,), (snap,), replace(slot, writable=False))
    result = ir.run_graph(replace(graph, outputs=(1, 2)), (5.,), initial_state={"memory": np.array(3.)})
    check(result.outputs, (3., 3.))
    with pytest.raises(VerificationError):
        ir.verify_graph(state_graph((replace(write, effects=(effect(snap, advanced),)),), (snap,)))
    immutable = state_graph((write,), desc=replace(slot, lifetime="prefix_immutable"))
    with pytest.raises(ir.CoreTrapError) as exc:
        ir.run_graph(immutable, (2.,), verify=False)
    assert exc.value.trap_code == ir.TrapCode.INVALID_STATE_WRITE


def test_ring_wrap_and_journals():
    desc = replace(slot, shape=(3,), ring_cap=3)
    second = replace(advanced, id=2, version=2)
    read = replace(second, id=3)
    nodes = (node(Op.StateWrite, (0,), logical_pos=4, effects=(effect(initial, advanced, "ring_wrap"),)),
             node(Op.StateWrite, (0,), logical_pos=8, effects=(effect(advanced, second, "ring_wrap"),)),
             node(Op.StateRead, (), (1,), logical_pos=7, effects=(effect(second, read),)))
    graph = state_graph(nodes, tokens_out=(read,), desc=desc)
    original = np.array([1., 2., 3.])
    result = ir.run_graph(replace(graph, outputs=(1,)), (7.,), initial_state={"memory": original})
    check(result.state["memory"], [1., 7., 7.])
    check(original, [1., 2., 3.])
    assert result.outputs[0] == 7. and result.tokens_out == (read,)
    staged = node(Op.StateWrite, (0,), effects=(effect(journal, written, "staged_journal"),))
    consumed = replace(written, id=4)
    peek = node(Op.StateRead, (), (1,), effects=(effect(written, consumed),))
    before = np.array(-0.)
    for commit in (True, False):
        last = (effect(initial, advanced, "commit_journal") if commit
                else effect(consumed, None, "rollback_journal"))
        graph = state_graph((staged, peek, node(Op.StateWrite, effects=(last,))),
                            (initial, journal), (advanced if commit else initial,))
        result = ir.run_graph(replace(graph, outputs=(1,)), (7.,), initial_state={"memory": before})
        assert result.outputs[0] == 7.
        if commit:
            assert result.state["memory"] == 7.
        else:
            assert result.state["memory"].tobytes() == before.tobytes()
        assert np.signbit(before)
    with pytest.raises(VerificationError):
        ir.verify_graph(state_graph((node(Op.StateWrite, (0,), effects=(
            effect(initial, advanced, "staged_journal"),)),)))


def test_explicit_journal_inputs_and_deferred_readers():
    staged = node(Op.StateWrite, (0,), effects=(effect(journal, written, "staged_journal"),))
    promote = node(Op.StateWrite, effects=(effect(initial, advanced, "commit_journal"),
                                           effect(written, None, "commit_journal")))
    graph = state_graph((staged, promote), (initial, journal))
    result = ir.run_graph(graph, (6.,))
    assert result.state["memory"] == 6. and result.tokens_out == (advanced,)
    reads = tuple(node(Op.StateRead, (), (i,), effects=(effect(initial, None),)) for i in (1, 2))
    with pytest.raises(VerificationError, match="unjoined"):
        ir.verify_graph(state_graph((*reads, write)))
    joined = replace(write, effects=(replace(write.effects[0], joined_readers=(1, 2)),))
    graph = replace(state_graph((*reads, joined)), outputs=(1, 2))
    result = ir.run_graph(graph, (42.,), initial_state={"memory": np.array(7.)})
    assert result.state["memory"] == 42.
    check(result.outputs, [7., 7.])


def conditional(branches):
    return replace(single(Op.StructuredCond, (tensor(9, (), "bool"), tensor(0)), (tensor(1),),
                          regions=branches), tokens_in=branches[0].tokens_in,
                   tokens_out=branches[0].tokens_out, state_slots=(slot,))


def test_structured_cond():
    then = replace(state_graph((write,)), outputs=(0,))
    negate = node(Op.SemiringMap, (0,), (1,), op="neg")
    other = replace(then, nodes=(negate, replace(write, inputs=(1,))), outputs=(1,))
    for flag, expected in ((True, 3.), (False, -3.)):
        result = ir.run_graph(conditional((then, other)), (flag, 3.))
        assert result.state["memory"] == result.outputs[0] == expected
        assert len(result.trace) == (2 if flag else 3)
    for bad in (replace(then, nodes=(), tokens_out=(initial,)),
                replace(then, tokens_out=(replace(advanced, alias_key="other"),))):
        with pytest.raises(VerificationError):
            ir.verify_graph(conditional((then, bad)))


def loop_graph():
    test = ir.CoreGraph((tensor(0), tensor(1), tensor(2, (), "bool")), (0,), (
        node(Op.Const, (), (1,), value=3.), node(Op.SemiringMap, (0, 1), (2,), op="lt")),
        (2,), tokens_in=(initial,), tokens_out=(initial,))
    body = replace(state_graph((node(Op.SemiringMap, (0,), (1,), op="affine", bias=1.),
                                replace(write, inputs=(1,)))), outputs=(1,))
    loop = node(Op.StructuredWhile, (0,), (1,), regions=(test, body))
    return replace(state_graph((loop,)), outputs=(1,))


def test_structured_while():
    graph = loop_graph()
    for start, state, tok in ((3., 9., initial), (0., 3., replace(advanced, version=3))):
        result = ir.run_graph(graph, (start,), initial_state={"memory": np.array(9.)})
        assert result.outputs[0] == 3. and result.state["memory"] == state
        assert result.tokens_out == (tok,)
    failed = ir.run_graph(graph, (0.,), max_while_iters=2, trap_mode="latch")
    assert ir.decode_fault(failed.fault_slot)[1] is ir.TrapCode.WHILE_LIMIT
    assert not failed.state
    test, body = graph.nodes[0].regions
    impure = replace(test, nodes=(write,) + test.nodes, tokens_out=(advanced,))
    with pytest.raises(VerificationError, match="effect-pure"):
        ir.verify_graph(replace(graph, nodes=(replace(graph.nodes[0], regions=(impure, body)),)))
    pure = replace(test, tokens_in=(), tokens_out=())
    implicit = replace(graph, nodes=(replace(graph.nodes[0], regions=(pure, body)),))
    assert ir.run_graph(implicit, (2.,)).tokens_out == (advanced,)


def boundary():
    types = (("float64", ()),)
    abi = ir.BoundaryABI("custom", types, types, has_fp64_ref=True, has_vjp=True, fault_slot_bound=True)
    return replace(single(Op.BoundaryContractOp, (tensor(0),), (tensor(1),), name="custom"),
                   boundary_abis=(abi,))


def stack(body, count=80):
    template = ir.VisitTemplate(0, ir.graph_digest(body), body, ("scale",))
    instances = tuple(ir.VisitInstance(i, 0, (("scale", i),)) for i in range(count))
    return replace(empty, visit_templates=ir.VisitTemplateTable(count, (template,), instances))


def test_boundary_admission():
    graph = boundary()
    test = single(Op.Const, (), (tensor(1, (), "bool"),), value=False)
    test = replace(test, values=(tensor(0),) + test.values, inputs=(0,))
    loop = single(Op.StructuredWhile, (tensor(0),), (tensor(1),), regions=(test, graph))
    for nested in (graph, loop, conditional((graph, graph)), stack(graph)):
        with pytest.raises(VerificationError, match="BoundaryContractOp"):
            ir.verify_graph(nested)
        assert ir.verify_graph(nested, allow_boundary=True).boundary_count > 0
    with pytest.raises(VerificationError):
        ir.verify_graph(stack(graph), verify_templates=False)
    abi, = graph.boundary_abis
    for obligation in ("has_fp64_ref", "has_vjp", "fault_slot_bound", "order_policy"):
        with pytest.raises(VerificationError):
            ir.verify_graph(replace(graph, boundary_abis=(replace(abi, **{obligation: False}),)),
                            allow_boundary=True)
    with pytest.raises(ir.CoreTrapError):
        ir.run_graph(graph, (3.,), allow_boundary=True)
    result = ir.run_graph(graph, (3.,), allow_boundary=True, boundary_impls={"custom": lambda x: x*x})
    assert result.outputs[0] == 9.


def test_boundary_state_and_while_test_isolation():
    abi = ir.BoundaryABI("update", (("float64", ()),), (("bool", ()),),
                         writes=("memory",), has_fp64_ref=True, detached=True, fault_slot_bound=True)
    update = node(Op.BoundaryContractOp, (0,), (1,), name="update", effects=write.effects)
    graph = replace(state_graph((update,)), values=(tensor(0), tensor(1, (), "bool")),
                    outputs=(1,), boundary_abis=(abi,))

    def implementation(x, *, state):
        state["memory"][...] = x
        return False

    original = np.array(3.)
    result = ir.run_graph(graph, (9.,), initial_state={"memory": original},
                          boundary_impls={"update": implementation}, allow_boundary=True)
    assert original == 3. and result.state["memory"] == 9. and result.tokens_out == (advanced,)
    loop = loop_graph()
    test_loop = replace(loop.nodes[0], regions=(graph, loop.nodes[0].regions[1]))
    with pytest.raises(VerificationError, match="effect-pure"):
        ir.verify_graph(replace(loop, nodes=(test_loop,)), allow_boundary=True)


def test_fault_slot_and_transaction():
    fault = ir.new_fault_slot()
    assert fault.dtype == np.uint32 and fault.shape == (4,) and ir.FAULT_EMPTY == 0xffffffff
    assert fault.tolist() == [0xffffffff, 0, 0, 0]
    assert ir.decode_fault(fault) is None
    assert ir.latch_fault(fault, 2, 1, 3, -1)
    assert fault.tolist() == [513, 2, 3, 0xffffffff]
    assert not ir.latch_fault(fault, 3, 1)
    assert ir.latch_fault(fault, 1, 2, 3, 4)
    assert ir.decode_fault(fault) == (1, ir.TrapCode.SCATTER_INJECTIVE, 3, 4)
    for pair in ((0, 0), (-1, 1), (0xffffff, 255), (1, 256)):
        with pytest.raises(VerificationError):
            ir.pack_fault_code(*pair)
    graph = ragged(meta=ir.CoreMeta(source_op_id="lookup"))
    end = replace(advanced, id=2, version=2)
    graph = replace(graph, values=graph.values + (tensor(4),), inputs=graph.inputs + (4,),
                    nodes=(replace(write, inputs=(4,)), *graph.nodes,
                           node(Op.StateWrite, (4,), effects=(effect(advanced, end),))),
                    state_slots=(slot,), tokens_in=(initial,), tokens_out=(end,))
    args = ([1., 2., 3.], [1, 5], 7.)
    start = {"memory": np.array(9.)}
    early = ir.run_graph(graph, args, initial_state=start, trap_mode="latch")
    assert ir.decode_fault(early.fault_slot) == (0, ir.TrapCode.INDEX_BOUNDS, 1, 5)
    assert early.trace == ()
    graph = replace(graph, guards=(replace(graph.guards[0], before_node=1),))
    with pytest.raises(ir.CoreTrapError) as caught:
        ir.run_graph(graph, args, initial_state=start)
    err = caught.value
    assert err.source_op_id == "lookup" and err.op_ordinal == 1
    result = ir.run_graph(graph, args, initial_state=start, trap_mode="latch")
    assert result.state["memory"] == start["memory"] == 9.
    assert result.tokens_out == (initial,)
    assert ir.decode_fault(result.fault_slot) == (err.op_ordinal, err.trap_code, err.lane_id, err.bad_val)
    guard = ir.Guard("CAPACITY_CEILING", (ir.SymSum(2), 3), 0)
    result = ir.run_graph(replace(empty, guards=(guard,)), (), counts={2: [2, 2]}, trap_mode="latch")
    assert ir.decode_fault(result.fault_slot)[1] is ir.TrapCode.CAPACITY_CEILING


def test_order_fences():
    plain = node(Op.SemiringMap, (0,), (1,), op="neg", meta=bounded)
    assert ir.can_reassociate(plain) and ir.can_reorder_across(plain, replace(plain, outputs=(2,)))
    cast = node(Op.Cast, (0,), (2,), meta=bounded, dtype="bf16", rounding_fence=True)
    quant = node(Op.QuantDequant, (0,), (2,), meta=bounded, codec="identity")
    assert ir.is_rounding_fence(cast) and ir.is_rounding_fence(quant)
    for fence in (cast, quant, node(Op.Reduce, (0,), (2,), op="sum"),
                  node(Op.Reduce, (0,), (2,), op="sum", meta=ir.CoreMeta(order_policy=OrderPolicy.EXACT))):
        assert not ir.can_reassociate(fence) and not ir.can_reorder_across(fence, plain)
        result = tensor(2, dtype="bf16") if fence is cast else tensor(2)
        graph = ir.CoreGraph((tensor(0), tensor(1), result), (0,), (plain, fence), (1, 2))
        for changed in ((fence, plain), (plain,)):
            with pytest.raises(VerificationError):
                ir.verify_no_reorder(graph, replace(graph, nodes=changed))
        if fence.op is Op.Reduce:
            weak = replace(fence, meta=bounded)
            with pytest.raises(VerificationError, match="weakened"):
                ir.verify_no_reorder(graph, replace(graph, nodes=(plain, weak)), allow_algebraic=True)
            tree = replace(fence, meta=replace(fence.meta, tree_spec=("balanced",)))
            with pytest.raises(VerificationError):
                ir.verify_no_reorder(graph, replace(graph, nodes=(plain, tree)))
            ir.verify_no_reorder(graph, replace(graph, nodes=(plain, tree)), allow_algebraic=True)


def test_template_sharing_and_tampering():
    body = ir.CoreGraph(tuple(tensor(i, (16, 16)) for i in range(102)), (0,), tuple(
        node(Op.SemiringMap, (i,), (i+1,), op="neg", meta=ir.CoreMeta(source_op_id=str(i)))
        for i in range(101)), (101,))
    graph = stack(body)
    table = graph.visit_templates
    assert table.template_count == 1 and not table.used_fallback
    start = time.perf_counter()
    report = ir.verify_graph(graph)
    elapsed = time.perf_counter() - start
    assert elapsed < .005, elapsed
    assert report.template_node_count == 101 and report.node_count == 0
    assert report.digest == ir.graph_digest(graph)
    template, = table.templates
    first = table.instances[0]
    for bad in (replace(table, visit_count=79), replace(table, templates=(replace(template, digest=""),)),
                replace(table, templates=(replace(template, body=boundary()),)),
                replace(table, templates=(replace(template, body=replace(body, outputs=(0,))),)),
                replace(table, instances=(replace(first, template_id=9),) + table.instances[1:]),
                replace(table, instances=(replace(first, bindings=()),) + table.instances[1:])):
        with pytest.raises(VerificationError):
            ir.verify_graph(replace(graph, visit_templates=bad))


def test_template_slot_binding_permissions():
    body = state_graph((write,))
    template = ir.VisitTemplate(4, ir.graph_digest(body), body, state_slot_params=("memory",))
    instance = ir.VisitInstance(0, 4, slot_bindings=(("memory", "cache"),))
    table = ir.VisitTemplateTable(1, (template,), (instance,))
    actual = replace(slot, name="cache")
    graph = replace(empty, visit_templates=table, state_slots=(actual,))
    assert ir.verify_graph(graph).template_node_count == 1
    for invalid in (slot, replace(actual, writable=False), replace(actual, lifetime="prefix_immutable")):
        with pytest.raises(VerificationError):
            ir.verify_graph(replace(graph, state_slots=(invalid,)))


def test_uniformity_and_digest():
    levels = tuple(ir.Uniformity)
    assert list(map(ir.uniformity_rank, levels)) == [0, 1, 2, 3]
    for a in levels:
        for b in levels:
            assert ir.join_uniformity(a, b) == levels[max(levels.index(a), levels.index(b))]
    graph = state_graph((write,))
    digest = ir.graph_digest(graph)
    assert len(digest) == 64 and digest == ir.graph_digest(replace(graph))
    sync = ir.SyncMemAnnotation(scope=ir.SyncScope.WORKGROUP, fence_after=True, wipe_policy="round_wipe")
    for changed in (replace(graph, values=(replace(tensor(0), sync_mem=sync), *graph.values[1:])),
                    replace(graph, nodes=(replace(write, meta=ir.CoreMeta(sync_mem=sync)),)),
                    replace(graph, nodes=(replace(write, meta=ir.CoreMeta(rounding_fence=True)),)),
                    replace(graph, nodes=(replace(write, meta=ir.CoreMeta(uniformity=levels[-1])),)),
                    replace(graph, tokens_out=(replace(advanced, version=3),)),
                    replace(graph, inputs=(1,))):
        assert ir.graph_digest(changed) != digest
    with pytest.raises(VerificationError):
        ir.verify_graph(replace(graph, nodes=(replace(write, meta=ir.CoreMeta(uniformity="bad")),)))


def test_clean_import_and_reproducible_hash():
    code = """
import sys
import selkie.core_ir as ir
bad = {"torch", "mlx", "cuda", "cupy", "triton", "jax", "jaxlib"}
assert not bad.intersection(name.split(".")[0] for name in sys.modules)
print(ir.sym_hash(ir.SymVar("x")), ir.graph_digest(ir.CoreGraph((), (), (), ())))
"""
    result = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert result.strip() == f"{ir.sym_hash(ir.SymVar('x'))} {ir.graph_digest(empty)}"


@pytest.mark.parametrize("scatter", [False, True])
def test_masks_are_boolean_broadcastable_and_bounds_checked(scatter):
    for mask in ((2, 2), (True, False, True)):
        with pytest.raises(VerificationError):
            ragged(scatter, mask=mask)
    graph = ragged(scatter)
    consumer, = graph.nodes
    graph = replace(graph, inputs=graph.inputs + (4,), values=graph.values + (tensor(4, (2,), "bool"),),
                    nodes=(replace(consumer, inputs=consumer.inputs + (4,)),))
    for bad in (tensor(4, (2,), "int64"), tensor(4, (2, 1), "bool")):
        with pytest.raises(VerificationError):
            ir.verify_graph(replace(graph, values=graph.values[:-1] + (bad,)))
    args = ([1., 2., 3.], [1, 99]) + (([6., 7.],) if scatter else ())
    good = ir.run_graph(graph, args + ([True, False],))
    check(good.outputs[0], [1., 6., 3.] if scatter else [2., 0.])
    for mask in ([True, True], [2, 2]):
        for verify in (False, True):
            result = ir.run_graph(graph, args + (mask,), verify=verify, trap_mode="latch")
            assert ir.decode_fault(result.fault_slot)[1] is ir.TrapCode.INDEX_BOUNDS
            with pytest.raises(ir.CoreTrapError) as exc:
                ir.run_graph(graph, args + (mask,), verify=verify)
            assert exc.value.trap_code is ir.TrapCode.INDEX_BOUNDS
    if scatter:
        result = ir.run_graph(graph, (args[0], [1, 1], args[2], [False, True]))
        check(result.outputs[0], [1., 7., 3.])


@pytest.mark.parametrize("algebraic", [False, True])
def test_fences_protect_effective_type_parameters_and_neighbors(algebraic):
    plain = node(Op.SemiringMap, (0,), (1,), op="neg", meta=bounded)
    renamed = replace(plain, meta=replace(bounded, source_op_id="renamed"))
    cast = node(Op.Cast, (0,), (2,), rounding_fence=True, meta=bounded)
    quant = node(Op.QuantDequant, (0,), (2,), codec="int8_sym", group_size=2, scale=1.,
                 zero_point=0, meta=bounded)
    for fence in (cast, quant):
        graph = ir.CoreGraph((tensor(0, (2,)), tensor(1, (2,)), tensor(2, (2,), "bf16")),
                             (0,), (plain, fence), (1, 2))
        ir.verify_no_reorder(graph, replace(graph, nodes=(renamed, fence)), allow_algebraic=algebraic)
        changes = [replace(graph, nodes=(plain,)), replace(graph, nodes=(fence, renamed)),
                   replace(graph, values=graph.values[:2] + (tensor(2, (2,), "float64"),)),
                   replace(graph, values=graph.values[:2] + (tensor(2, (1, 2), "bf16"),))]
        params = ({"dtype": "float64"}, {"rounding_fence": False}) if fence is cast else (
            {"codec": "identity"}, {"group_size": 1}, {"scale": .25}, {"zero_point": 1})
        for change in params:
            updated = replace(fence, params=ir.make_params(dict(fence.params) | change))
            changes.append(replace(graph, nodes=(plain, updated)))
        for changed in changes:
            with pytest.raises(VerificationError):
                ir.verify_no_reorder(graph, changed, allow_algebraic=algebraic)


def test_boundary_trap_uses_executing_site():
    graph = boundary()
    call = replace(graph.nodes[0], inputs=(2,), meta=ir.CoreMeta(source_op_id="external"))
    graph = replace(graph, values=graph.values + (tensor(2),),
                    nodes=(node(Op.SemiringMap, (0,), (2,), op="neg"), call))

    def fail(x):
        raise ir.CoreTrapError(ir.TrapCode.NONFINITE, 99, 5, 42, "private")

    kwargs = dict(allow_boundary=True, boundary_impls={"custom": fail})
    result = ir.run_graph(graph, (1.,), trap_mode="latch", **kwargs)
    assert ir.decode_fault(result.fault_slot) == (1, ir.TrapCode.NONFINITE, 5, 42)
    with pytest.raises(ir.CoreTrapError) as exc:
        ir.run_graph(graph, (1.,), **kwargs)
    err = exc.value
    assert (err.op_ordinal, err.trap_code, err.lane_id, err.bad_val, err.source_op_id) == (
        1, ir.TrapCode.NONFINITE, 5, 42, "external")


def test_pure_region_preserves_parent_owner_and_cannot_recycle_token_id():
    cond = node(Op.StructuredCond, (3,), regions=(empty, empty))
    graph = replace(state_graph((write, cond)), inputs=(0, 3),
                    values=(tensor(0), tensor(1), tensor(3, (), "bool")))
    assert ir.verify_graph(graph).live_tokens_out == (advanced,)
    with pytest.raises(VerificationError):
        ir.verify_graph(replace(graph, tokens_out=(replace(advanced, id=0),)))
    read_out = replace(advanced, id=2)
    read = node(Op.StateRead, (), (1,), effects=(effect(advanced, read_out),))
    graph = replace(graph, nodes=graph.nodes + (read,), outputs=(1,), tokens_out=(read_out,))
    result = ir.run_graph(graph, (3., True))
    assert result.outputs[0] == 3. and result.tokens_out == (read_out,)
    # A region-local ID cannot resurrect a consumed name in its parent either.
    local = replace(initial, id=8)
    branch = replace(state_graph((node(Op.StateWrite, (0,), effects=(
        effect(local, advanced),)),), (local,)), outputs=(0,))
    with pytest.raises(VerificationError):
        ir.verify_graph(replace(conditional((branch, branch)), tokens_in=(initial,),
                                tokens_out=(replace(advanced, id=0),)))


@pytest.mark.parametrize("commit", [True, False])
def test_live_journal_and_boundary_transition(commit):
    stage = node(Op.StateWrite, (0,), effects=(effect(journal, written, "staged_journal"),))
    graph = state_graph((stage,), (initial, journal), (initial, written))
    original = {"memory": np.array(-0.)}
    pending = ir.run_graph(graph, (6.,), initial_state=original)
    assert pending.staged_state["memory"] == 6. and pending.tokens_out == (initial, written)
    assert np.signbit(pending.state["memory"])
    last = (effect(initial, advanced, "commit_journal") if commit
            else effect(written, None, "rollback_journal"))
    abi = ir.BoundaryABI("finish", (), (), writes=("memory",), detached=True,
                         has_fp64_ref=True, fault_slot_bound=True)
    call = node(Op.BoundaryContractOp, effects=(last,), name="finish")
    graph = replace(graph, nodes=(stage, call), boundary_abis=(abi,),
                    tokens_out=(advanced if commit else initial,))
    result = ir.run_graph(graph, (6.,), allow_boundary=True, initial_state=original,
                          boundary_impls={"finish": lambda *, state: None})
    assert result.staged_state == {} and result.tokens_out == graph.tokens_out
    if commit:
        assert result.state["memory"] == 6.
    else:
        assert result.state["memory"].tobytes() == original["memory"].tobytes()


def test_template_substitution_preserves_aliases_and_slot_layout():
    left = replace(slot, shape=(4,), ring_cap=4)
    right = replace(left, name="other")
    tokens = (initial, replace(initial, id=1, alias_key="other"))
    body = replace(empty, state_slots=(left, right), tokens_in=tokens, tokens_out=tokens)
    template = ir.VisitTemplate(1, ir.graph_digest(body), body, state_slot_params=("memory", "other"),
                                in_token_aliases=("memory", "other"))
    instance = ir.VisitInstance(0, 1, slot_bindings=(("memory", "a"), ("other", "b")))
    table = ir.VisitTemplateTable(1, (template,), (instance,))
    a, b = replace(left, name="a"), replace(right, name="b")
    graph = replace(empty, state_slots=(a, b), visit_templates=table)
    assert ir.verify_graph(graph).ok
    for verify in (False, True):
        with pytest.raises(VerificationError, match="does not execute uninstantiated"):
            ir.run_graph(graph, (), verify=verify)
    collision = replace(instance, slot_bindings=(("memory", "a"), ("other", "a")))
    with pytest.raises(VerificationError, match="alias collision"):
        ir.verify_graph(replace(graph, visit_templates=replace(table, instances=(collision,))))
    for bad in (replace(b, ring_cap=None), replace(b, ring_cap=2), replace(b, alias_group="a"),
                replace(b, alias_group="unexpected"), replace(b, dtype="int64"), replace(b, shape=(5,))):
        with pytest.raises(VerificationError):
            ir.verify_graph(replace(graph, state_slots=(a, bad)))


def test_index_proofs_require_nonwrapping_distinct_values():
    graph = ragged(True, injective_proof="permutation")
    assert {h.kind for h in graph.guards} == {"INDEX_BOUNDS", "SCATTER_INJECTIVE"}
    with pytest.raises(VerificationError, match="SCATTER_INJECTIVE"):
        ir.verify_graph(replace(graph, guards=graph.guards[:1]))
    for dtype, start, length in (("int8", 0, 129), ("uint8", 255, 2), ("uint8", -1, 2)):
        iota = node(Op.Iota, (), (1,), start=start, dtype=dtype)
        values = (tensor(0, (300,)), tensor(1, (length,), dtype), tensor(2, (length,)))
        graph = ir.CoreGraph(values, (0,), (iota, node(Op.RaggedGather, (0, 1), (2,))), (2,))
        with pytest.raises(VerificationError, match="Iota"):
            ir.verify_graph(graph)
        result = ir.run_graph(graph, (np.zeros(300),), verify=False, trap_mode="latch")
        assert ir.decode_fault(result.fault_slot)[1] is ir.TrapCode.INDEX_BOUNDS
    graph = ragged(True)
    repeated = node(Op.Iota, (), (1,), step=0)
    with pytest.raises(VerificationError, match="SCATTER_INJECTIVE"):
        ir.verify_graph(replace(graph, inputs=(0, 2), nodes=(repeated,) + graph.nodes, guards=()))


def test_guards_bind_one_consumer_and_require_ready_target_and_mask():
    graph = ragged()
    base = node(Op.Const, (), (0,), value=1.)
    with pytest.raises(VerificationError, match="undefined"):
        ir.verify_graph(replace(graph, inputs=(1,), nodes=(base,) + graph.nodes))
    first = node(Op.RaggedGather, (0, 1, 4), (3,))
    second = node(Op.RaggedGather, (0, 1, 5), (6,))
    mask = node(Op.Const, (), (5,), value=True)
    values = graph.values + (tensor(4, (2,), "bool"), tensor(5, (2,), "bool"), tensor(6, (2,)))
    graph = replace(graph, inputs=(0, 1, 4), values=values, nodes=(first, mask, second))
    with pytest.raises(VerificationError, match="missing dominating"):
        ir.verify_graph(graph)
    guard = ir.Guard("INDEX_BOUNDS", (1, 0, 0, 5), 1)
    with pytest.raises(VerificationError, match="undefined"):
        ir.verify_graph(replace(graph, guards=graph.guards + (guard,)))
    graph = replace(graph, guards=graph.guards + (replace(guard, before_node=2),))
    result = ir.run_graph(graph, ([1., 2., 3.], [0, 99], [True, False]), trap_mode="latch")
    assert ir.decode_fault(result.fault_slot) == (2, ir.TrapCode.INDEX_BOUNDS, 1, 99)


@pytest.mark.parametrize("divide", [ir.FloorDiv, ir.CeilDiv])
def test_dimension_cancellation_preserves_partial_division_domains(divide):
    n = ir.SymVar("n")
    q = divide(1, n)
    factor = ir.Max(q, 1)
    for expr, constant in ((ir.Sub(q, q), 0), (ir.Mul(0, q), 0), (divide(factor, factor), 1)):
        folded = ir.dim(expr)
        assert ir.canonical_key(folded) != ir.canonical_key(ir.SymConst(constant))
        assert not ir.prove_equal(folded, constant)
        assert ir.resolve(folded, {"n": 2}) == constant
        with pytest.raises(VerificationError, match="divisor"):
            ir.resolve(folded, {"n": 0})
        a = replace(empty, values=(tensor(0, (expr,)),))
        b = replace(empty, values=(tensor(0, (ir.SymConst(constant),)),))
        assert ir.graph_digest(a) != ir.graph_digest(b)
    safe = divide(1, ir.SymVar("n", lo=1))
    assert ir.sym_sub(safe, safe) == ir.sym_mul(0, safe) == 0


@pytest.mark.parametrize("writing", [False, True])
def test_dynamic_state_position_must_be_scalar_integer(writing):
    desc = replace(slot, shape=(2,))
    end = advanced if writing else replace(advanced, version=0)
    operation = node(Op.StateWrite if writing else Op.StateRead, (0, 1) if writing else (1,),
                     () if writing else (2,), effects=(effect(initial, end),))
    graph = replace(state_graph((operation,), tokens_out=(end,), desc=desc), inputs=operation.inputs,
                    outputs=operation.outputs, values=(tensor(0), tensor(1, (), "int64"), tensor(2)))
    prefix = (9.,) if writing else ()
    for bad in (np.array(-.75), np.array(True), np.array([0])):
        values = (tensor(0), tensor(1, bad.shape, bad.dtype.name), tensor(2))
        with pytest.raises(VerificationError, match="scalar integer"):
            ir.verify_graph(replace(graph, values=values))
        with pytest.raises(ir.CoreTrapError):
            ir.run_graph(graph, prefix + (bad,), verify=False)
    result = ir.run_graph(graph, prefix + (np.uint16(1),), initial_state={"memory": np.array([3., 4.])})
    if writing:
        check(result.state["memory"], [3., 9.])
    else:
        assert result.outputs[0] == 4.


def test_quantization_defaults_to_last_axis_for_divisibility():
    graph = single(Op.QuantDequant, (tensor(0, (2, 3)),), (tensor(1, (2, 3)),),
                   codec="int8_sym", group_size=2)
    with pytest.raises(VerificationError, match="divisibility"):
        ir.verify_graph(graph)
    good = replace(graph.nodes[0], params=ir.make_params(dict(graph.nodes[0].params) | {"axis": 0}))
    ir.run_graph(replace(graph, nodes=(good,)), (np.ones((2, 3)),))


def test_only_defined_nonzero_fault_codes_can_be_latched():
    fault = ir.new_fault_slot()
    for code in (0, 12, 255, True):
        with pytest.raises(ValueError):
            ir.pack_fault_code(0, code)
        with pytest.raises(ValueError):
            ir.latch_fault(fault, 0, code)
        assert ir.decode_fault(fault) is None
    for code in reversed(tuple(ir.TrapCode)[1:]):
        assert ir.latch_fault(fault, 0, int(code))
        assert ir.decode_fault(fault) == (0, code, 0, 0)
