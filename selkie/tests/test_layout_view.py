"""Layout proofs and address parity without device runtimes."""
import ast
from dataclasses import dataclass, replace
from math import prod
import operator
from random import Random
import re
from time import perf_counter

import numpy as np
import pytest

from selkie.algebra.layout import (
    ComposedLayout, Layout, LayoutView, ScaleLayout, Shape, Stride, Swizzle,
    _MatrixSwizzle, prove_vector,
)
from selkie.codegen import emit_pallas, emit_program, schedule_program
from selkie.codegen.common import _CEmitter
from selkie.lower.subgraph_ir import (
    Load, RowOrBlockReduce, Store, SubgraphProgram, Tensor, eval_subgraph_fp64,
    pack_nvfp4_nibbles, strides, unpack_nvfp4_nibbles,
)


def view(dims, steps=None, bits=32, *, off=0, capacity=None, align=16, sw=None):
    base = Layout(Shape(dims), Stride(steps or strides(dims)), off, bits)
    mapping = ComposedLayout(base, sw) if sw else base
    return LayoutView(base.shape, mapping, (capacity or base.max_index + 1) * bits, align)


def test_large_gqa_and_scales():
    start = perf_counter()
    dense = Layout(Shape((8, 4096, 8, 128)), Stride((4194304, 1024, 128, 1)), unit_bits=16)
    inner = Layout(Shape((8, 4096, 8, 4, 128)), Stride((4194304, 1024, 128, 0, 1)), unit_bits=16)
    broadcast = dense.composition(inner)
    sw = Swizzle(3, 7, 10)
    v = LayoutView(inner.shape, ComposedLayout(broadcast, sw, 128), 16 * dense.size, 16)
    assert dense.is_injective() and not v.is_injective()
    assert prove_vector(v, axis=4, lanes=4, start_multiple=4).legal
    elapsed = (perf_counter() - start) * 1000
    print(f"GQA build and validation {elapsed:.4f} ms")
    assert elapsed < 5
    assert broadcast == inner and inner.size == 134217728
    assert all(broadcast._index(512 + g * 128 + 5) == 133 for g in range(4))
    start = perf_counter()
    data = Layout(Shape((16384, 4096)), Stride((4096, 1)), unit_bits=4)
    ScaleLayout((1, 16), data, 8, "nvfp4", sw)
    assert perf_counter() - start < .005
    with pytest.raises(ValueError, match="non-affine composition"):
        Layout(Shape((8, 4, 128)), Stride((128, 0, 1))).composition(
            Layout(Shape((32, 128)), Stride((128, 1))))


def test_small_layout_oracles():
    rng = Random(927)

    def layout(dims):
        return Layout(Shape(dims), Stride(tuple(rng.randrange(9) for _ in dims)), rng.randrange(4))

    assert Layout(Shape((3, 2)), Stride((2, 3))).is_injective()
    for _ in range(600):
        inner = layout(tuple(rng.randint(1, 4) for _ in range(rng.randint(1, 4))))
        offsets = [inner._index(i) for i in range(inner.size)]
        assert inner.is_injective() == (len(set(offsets)) == inner.size)
        outer = layout((rng.randint(1, 5), rng.randint(1, 5), rng.randint(1, 6)))
        if max(offsets) >= outer.size:
            with pytest.raises(ValueError):
                outer.composition(inner)
            continue
        expected = [outer._index(i) for i in offsets]
        steps = tuple(expected[s] - expected[0] if n > 1 else 0
                      for n, s in zip(inner.shape.dims, strides(inner.shape.dims)))
        if min(steps) >= 0:
            candidate = Layout(inner.shape, Stride(steps), expected[0])
            if expected == [candidate._index(i) for i in range(candidate.size)]:
                assert outer.composition(inner) == candidate
                continue
        with pytest.raises(ValueError, match="non-affine"):
            outer.composition(inner)


def test_atom_boundaries_and_carries():
    sw = Swizzle(3, 7, 10)
    x = Layout(Shape((8, 128, 3)), Stride((128, 1, 0)))
    assert ComposedLayout(x, sw).bit_offset(x.size - 1) == sw(8184)
    with pytest.raises(ValueError, match="noncontiguous"):
        ComposedLayout(x, sw, 128)
    with pytest.raises(ValueError, match="noncontiguous"):
        ComposedLayout(Layout(Shape((3, 8)), Stride((9, 1))), sw, 16)
    with pytest.raises(ValueError, match="bounds"):
        ComposedLayout(Layout(Shape((129,)), Stride((1,))), sw)
    # A binary mode always carries at this origin, even on a very large domain.
    outer = Layout(Shape((100000, 4)), Stride((8, 1)))
    inner = Layout(Shape((100000, 2)), Stride((4, 1)), 3)
    with pytest.raises(ValueError, match="bounds"):
        outer.composition(inner)
    valid = replace(inner, shape=Shape((99999, 2)))
    assert outer.composition(valid) == Layout(valid.shape, Stride((8, 5)), 3)


def copy_program(dims, load, axes="mk", *, store=None):
    return SubgraphProgram(dims=dims, ops=(
        load, store or Store(Tensor("y", axes, load.tensor.dtype), "v")))


def c_value(expr, **names):
    """Evaluate the emitted integer subset with C division on nonnegative indices."""
    ops = {ast.Add: operator.add, ast.Mult: operator.mul, ast.Div: operator.floordiv,
           ast.Mod: operator.mod, ast.RShift: operator.rshift, ast.LShift: operator.lshift,
           ast.BitAnd: operator.and_, ast.BitXor: operator.xor, ast.BitOr: operator.or_}

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.Name):
            return names[node.id]
        if isinstance(node, ast.BinOp):
            return ops[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.Subscript):
            return visit(node.value)[visit(node.slice)]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("uint64_t", "ulong", "int64_t", "long"):
                return np.int64(visit(node.args[0]))
            if node.func.id == "unpack_pair":
                byte, idx = map(visit, node.args)
                return (byte >> (4 * (idx & 1))) & 15
        raise AssertionError(ast.dump(node))

    return visit(ast.parse(expr, mode="eval").body)


def check_copy(p, x, expected, *, active=None):
    load, store = p.ops
    dims = dict(p.dims)
    m = dims["m"] if active is None else active
    result = eval_subgraph_fp64(p, {"x": x}, active_m=m)["y"]
    packed = load.tensor.dtype in ("nvfp4", "q4_g64")
    if packed:
        result = unpack_nvfp4_nibbles(result, expected.shape[-1])
    np.testing.assert_array_equal(result, expected)
    emitter = _CEmitter(schedule_program(p, "cuda"))
    source = emitter.emit("").source
    assert "row >= int(active_M)" in source
    axes = emitter.v["v"].axes
    shape = (m, *(dims[a] for a in axes[1:]))
    ctx = {a: f"c_{a}" for a in axes}
    coords = dict(zip(ctx.values(), np.indices(shape, sparse=True)))
    values = c_value(emitter.load(load, ctx), b_x=x.ravel(), **coords)
    values = np.broadcast_to(values, shape)
    actual = np.zeros_like(result)
    if packed:
        actual[:m] = values
    else:
        address = re.search(r"b_y\[(.*)\] =", source)[1]
        row, i = np.indices((m, prod(shape[1:])), sparse=True)
        actual.ravel()[c_value(address, row=row, i=i)] = values.reshape(m, -1)
    assert actual.tobytes() == result.tobytes()
    return source


@pytest.mark.parametrize("dtype,bits", [("bf16", 16), ("nvfp4", 4), ("q4_g64", 4)])
def test_panel64(dtype, bits):
    dims = dict(m=152, k=64, p=3, l=64)
    v = view((3, 64, 64), (4096, 1, 64), bits)
    p = copy_program(dims, Load("v", Tensor("x", "pkl", dtype), axes="mk", view=v))
    data = Random(123).randbytes(192 * 64)
    padded = np.frombuffer(data, np.uint8).reshape(192, 64) % 16
    padded[152:] = 15
    x = padded.reshape(3, 64, 64).transpose(0, 2, 1).copy()
    x = pack_nvfp4_nibbles(x) if bits == 4 else x.astype(np.float32)
    source = check_copy(p, x, padded[:152])
    assert "active_M > 152u" in source
    check_pallas(p, x, 149)


def test_qkv_transpose_and_broadcast():
    x = np.arange(3 * 6144, dtype=np.float32).reshape(3, 6144)
    v = view((3, 2048), (6144, 1), off=4096)
    p = copy_program(dict(m=3, f=6144, k=2048), Load("v", Tensor("x", "mf"), axes="mk", view=v))
    check_copy(p, x, x[:, 4096:])
    x = np.arange(1024, dtype=np.float32).reshape(2, 8, 4, 16)
    v = view((2, 4, 8, 16), (512, 16, 64, 1))
    p = copy_program(dict(m=2, s=8, h=4, d=16),
                     Load("v", Tensor("x", "mshd"), axes="mhsd", view=v), "mhsd")
    check_copy(p, x, x.transpose(0, 2, 1, 3))
    check_pallas(p, x, 2)
    x = x.reshape(2, 4, 8, 16)
    v = view((2, 4, 8, 4, 16), (512, 128, 16, 0, 1))
    p = copy_program(dict(m=2, s=4, h=8, g=4, d=16),
                     Load("v", Tensor("x", "mshd"), axes="mshgd", view=v), "mshgd")
    check_copy(p, x, np.repeat(x[:, :, :, None, :], 4, axis=3))


@pytest.mark.parametrize("dtype", ["nvfp4", "q4_g64"])
@pytest.mark.parametrize("explicit", [True, False])
def test_strided_odd_nibbles(dtype, explicit):
    codes = np.arange(13 * 17, dtype=np.uint8).reshape(13, 17) % 16
    x = pack_nvfp4_nibbles(codes)
    opts = dict(view=view((13, 5), (18, 3), 4, off=1)) if explicit else dict(strides=(18, 3), offset=1)
    p = copy_program(dict(m=13, f=17, k=5), Load("v", Tensor("x", "mf", dtype), axes="mk", **opts))
    check_copy(p, x, codes[:, 1:16:3])
    check_pallas(p, x, 11)
    p = copy_program(dict(m=13, k=17), Load("v", Tensor("x", "mk", dtype)))
    check_copy(p, x, codes)
    shifted = replace(p.ops[0], offset=1)
    check_copy(replace(p, ops=(shifted, p.ops[1])), x, np.pad(codes[:, 1:], ((0, 0), (0, 1))))


@pytest.mark.parametrize("dtype", ["nvfp4", "q4_g64"])
def test_packed_views_need_a_feature_axis(dtype):
    for src, axes, v in (("mf", "m", view((4,), (2,), 4)),
                         ("m", "mf", view((4, 2), (1, 0), 4))):
        load = Load("v", Tensor("x", src, dtype), axes=axes, view=v)
        with pytest.raises(ValueError, match="distinct feature axis"):
            copy_program(dict(m=4, f=2), load, axes).validate()


@pytest.mark.parametrize("explicit", [True, False])
def test_pallas_large_padded_nibble_address(explicit):
    m, f, pitch = 65542, 32765, 32766
    assert m * f < 2**31 <= (m - 1) * pitch
    opts = dict(view=view((m, 2), (pitch, 1), 4)) if explicit else dict(strides=(pitch, 1))
    load = Load("v", Tensor("x", "mf", "nvfp4"), axes="mk", **opts)
    p = copy_program(dict(m=m, f=f, k=2), load)
    source = emit_pallas(p).source
    # Exercise the emitted last-tile address without allocating the whole cache.
    expr = re.search(r"addr_v = (.*)", source)[1]
    rows = np.arange(m - 8, m, dtype=np.int32)
    assert "row_ids" not in expr
    np.testing.assert_array_equal(eval(expr, dict(jnp=np, row_ids=rows)), np.tile([0, 1], (8, 1)))


def test_pallas_rejects_overflowing_swizzle_address():
    m, f = 65542, 32765
    v = view((m, 2), (f + 1, 1), 4, sw=Swizzle(1, 2, 3))
    load = Load("v", Tensor("x", "mf", "nvfp4"), axes="mk", view=v)
    p = copy_program(dict(m=m, f=f, k=2), load)
    p.validate()
    with pytest.raises(ValueError, match="signed int32"):
        emit_pallas(p)


def test_swizzled_packed_rows():
    sw = Swizzle(3, 5, 10)
    v = view((16, 256), bits=4, sw=sw)
    codes = np.random.default_rng(18).integers(0, 16, (16, 256), dtype=np.uint8)
    x = pack_nvfp4_nibbles(codes)
    p = copy_program(dict(m=16, k=256), Load("v", Tensor("x", "mk", "nvfp4"), view=v))
    rows, cols = np.indices(codes.shape, sparse=True)
    check_copy(p, x, codes[rows, cols ^ ((rows & 7) * 8)])
    check_pallas(p, x, 12)
    with pytest.raises(ValueError, match="packed view stores"):
        replace(p, ops=(p.ops[0], replace(p.ops[1], view=v))).validate()


@pytest.mark.parametrize("dtype,bits", [("bf16", 16), ("f32", 32)])
@pytest.mark.parametrize("m_bits", [5, 6, 7])
def test_swizzle_and_vector_loads(dtype, bits, m_bits):
    sw = Swizzle(3, m_bits, 10)
    v = view((16, 64), bits=bits, align=bits // 2, sw=sw)
    proof = prove_vector(v, axis=1, lanes=4, start_multiple=4)
    legal = 4 * bits <= 1 << m_bits
    assert proof.legal == legal and proof.atom_bits == 4 * bits
    if not legal:
        assert "fracture" in proof.reason
    p = copy_program(dict(m=16, k=64), Load("v", Tensor("x", "mk", dtype), view=v))
    x = (np.arange(1024) % 251).reshape(16, 64).astype(np.float32)
    index = np.arange(x.size) * bits
    physical = (index ^ (((index >> 10) & 7) << m_bits)) // bits
    check_copy(p, x, x.ravel()[physical].reshape(x.shape))
    check_pallas(p, x, 13)
    reduced = replace(p, ops=(p.ops[0], RowOrBlockReduce("z", "sum_sq", "v", "k"),
                              Store(Tensor("y", "m"), "z")))
    for target in ("cuda", "hip", "msl"):
        source = emit_program(reduced, target).source
        assert ("reinterpret_cast<" in source) == legal
        if legal:
            addr = re.search(r"reinterpret_cast<[^>]+>\(b_x \+ \((.*)\)\)\[0\]", source)[1]
            row, j = np.indices((16, 16), sparse=True)
            starts = c_value(addr, row=row, j=j * 4)
            np.testing.assert_array_equal(starts[..., None] + np.arange(4), physical.reshape(16, 16, 4))
        else:
            assert source.count("b_x[") == 5  # four lanes and the guarded tail


def test_matrix_swizzle_and_store():
    sw = _MatrixSwizzle(3, 7, 10, (3, 6, 4))
    v = view((16, 32), sw=sw)
    x = np.arange(512, dtype=np.float32).reshape(16, 32)
    p = copy_program(dict(m=16, k=32), Load("v", Tensor("x", "mk"), view=v))
    indices = np.array([sw(i * 32) // 32 for i in range(x.size)])
    check_copy(p, x, x.ravel()[indices].reshape(x.shape))
    check_pallas(p, x, 14)
    out = Store(Tensor("y", "mk"), "v", view=v)
    p = copy_program(dict(p.dims), replace(p.ops[0], view=None), store=out)
    expected = np.zeros_like(x)
    expected.ravel()[indices[:320]] = x.ravel()[:320]
    check_copy(p, x, expected, active=10)
    with pytest.raises(ValueError, match="strided HBM view unsupported"):
        emit_pallas(p)


def test_transposed_store():
    v = view((13, 2, 4), (8, 1, 2))
    x = np.arange(104, dtype=np.float32).reshape(13, 2, 4)
    out = Store(Tensor("y", "mkd"), "v", view=v)
    p = copy_program(dict(m=13, d=2, k=4), Load("v", Tensor("x", "mdk")), store=out)
    check_copy(p, x, x.transpose(0, 2, 1))
    with pytest.raises(ValueError, match="strided HBM view unsupported"):
        emit_pallas(p)


@pytest.mark.parametrize("k,off,align", [(7, 0, 16), (8, 1, 16), (8, 0, 1)])
def test_scalar_fallback(k, off, align):
    v = view((3, k), (12, 1), off=off, align=align)
    load = Load("v", Tensor("x", "mf"), axes="mk", view=v)
    p = SubgraphProgram(dims=dict(m=3, f=12, k=k), ops=(
        load, RowOrBlockReduce("z", "sum_sq", "v", "k"), Store(Tensor("y", "m"), "z")))
    source = emit_program(p, "cuda").source
    assert "reinterpret_cast<" not in source and "j + 3 <" in source
    assert "make_float4(" in source and source.count("b_x[") == 5


def test_proof_failures_and_large_bit_addresses():
    v = view((4, 8))
    for invalid in (replace(v, base_align_bytes=1), view((4, 8), off=1),
                    view((4, 7)), view((4, 8), (9, 1)), view((4, 8), (8, 0))):
        assert not prove_vector(invalid, axis=1, lanes=4, start_multiple=4).legal
    assert not prove_vector(v, axis=1, lanes=4, start_multiple=2).legal
    assert not prove_vector(v, axis=0, lanes=4, start_multiple=4).legal
    sw = Swizzle(3, 7, 32)
    v = view((1 << 24, 32), sw=sw)
    p = copy_program(dict(m=1 << 24, k=32), Load("v", Tensor("x", "mk"), view=v))
    emitter = _CEmitter(schedule_program(p, "cuda"))
    addr = emitter._view_elem_addr(v, "mk", dict(m="r", k="c"))
    assert "uint64_t" in addr
    assert c_value(addr, r=1 << 23, c=7) == v.bit_offset((1 << 28) + 7) // 32


def test_digest_and_validation():
    load = Load("v", Tensor("x", "mk"))
    p = copy_program(dict(m=2, k=8), load)
    assert p.canonical_digest() == "5d4cee642c112f6b855268f60419126140c250a95bae15035105b92db4bc28af"
    assert schedule_program(p, "cuda").cache_key == "a97c3c1c032049fc2fce3a705982cee981decde3dcb07756bc59592f66a34e46"
    v = view((2, 8))
    broadcast = view((2, 8), (8, 0))
    store = p.ops[1]
    variants = [p, *(replace(p, ops=(replace(load, view=a), store))
                     for a in (v, broadcast, replace(v, base_align_bytes=1))),
                replace(p, ops=(load, replace(store, view=v)))]
    assert len({a.canonical_digest() for a in variants}) == len(variants)
    assert len({schedule_program(a, "cuda").cache_key for a in variants}) == len(variants)
    with pytest.raises(ValueError, match="storage"):
        replace(v, storage_bits=511)
    for invalid in (replace(v, storage_bits=513), view((2, 8), bits=16), view((2, 7)),
                    view((2, 8), (7, 1)), "invalid"):
        with pytest.raises(ValueError):
            replace(p, ops=(replace(load, view=invalid), store)).validate()
    for opts in (dict(strides=(8, 1)), dict(offset=1), dict(broadcast_from="mk"), dict(index="v")):
        with pytest.raises(ValueError):
            replace(p, ops=(replace(load, view=v, **opts), store)).validate()
    for invalid in (replace(store, view=broadcast), replace(store, view=v, flatten=True),
                    replace(store, view=v, tensor=load.tensor), replace(store, view=v, index="v")):
        with pytest.raises(ValueError):
            copy_program(dict(p.dims), load, store=invalid).validate()


class MockPallas:
    @dataclass
    class BlockSpec:
        shape: tuple
        origin: object

        def block(self, x, i):
            return x[tuple(slice(n * j, n * (j + 1)) for n, j in zip(self.shape, self.origin(i)))]

    @staticmethod
    def pallas_call(kernel, *, grid, in_specs, out_specs, out_shape):
        def call(*args):
            outputs = tuple(np.empty_like(x) for x in out_shape)
            for i in range(grid[0]):
                kernel(*(s.block(x, i) for s, x in zip(in_specs + out_specs, args + outputs)))
            return outputs
        return call


def check_pallas(p, x, active):
    emitted = emit_pallas(p)
    scope = {}
    exec(emitted.source, scope)
    got = scope[emitted.entry_points[0]]({"x": x}, active_m=active, pl=MockPallas, jnp=np)
    expected = eval_subgraph_fp64(p, {"x": x}, active_m=active)
    np.testing.assert_array_equal(got["y"], expected["y"])
    return emitted.source


def test_tile_local_and_strided_hbm():
    x = np.arange(17 * 16, dtype=np.float32).reshape(17, 16)
    dims = dict(m=17, f=16, k=4)
    v = view((17, 4), (16, 3), off=2)
    p = copy_program(dims, Load("v", Tensor("x", "mf"), axes="mk", view=v),
                     store=Store(Tensor("y", "mk"), "v", view=view((17, 4))))
    source = check_pallas(p, x, 15)
    assert "jnp.maximum(row_ids, 0)" not in source and "jnp.where(valid" in source
    for st in ((8, 1), (1, 17)):
        with pytest.raises(ValueError, match="strided HBM view unsupported"):
            emit_pallas(replace(p, ops=(replace(p.ops[0], view=view((17, 4), st)), p.ops[1])))
