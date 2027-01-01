"""CPU oracle for the TPU panel ABI, fixed micro-kernel and MoE precision fences."""
import ast
from dataclasses import dataclass
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.algebra.layout import check_memory_bounds, tpu_dense_vmem_bytes
from selkie.backends.tpu_pallas.kernels import repack_q4 as q4
from selkie.lower.atom_repack import build_atom_spec, repack_into, unpack_into
from selkie.lower.tpu_schedule import (load_tpu_v1, moe_panel_tiles, packed_panel_rows,
                                       resident_moe_buffers, resident_moe_bytes, resolve_vmem_limit)
from selkie.numeric import bf16_fence_np


SHAPES = [
    (1, 128, 128, 128, 128, False), (2, 131, 192, 128, 128, False),
    (1, 256, 512, 128, 128, False), (3, 300, 384, 128, 128, False),
    (2, 256, 128, 256, 128, True), (1, 515, 576, 256, 256, False),
    (1, 192, 192, 256, 256, True),
]
KERNELS = Path(q4.__file__).parent


def _weights(e, n, k):
    rng = np.random.default_rng(4303)
    words = rng.integers(0, 2**32, (e, n, k // 8), np.uint32)
    meta = rng.normal(size=(2, e, n, k // 64)).astype(np.float16)
    meta[0, 0, 0, 0] = -0.
    return words, *meta


@pytest.mark.parametrize("e,n,k,bn,bk,split", SHAPES)
def test_panel_abi(e, n, k, bn, bk, split):
    inputs = _weights(e, n, k)
    spec = build_atom_spec("tpu_8x128_panel", n, k, e=e, bn=bn, bk=bk, halves=2 if split else 1)
    reference = {name: np.full(size, 255, np.uint8) for name, size in spec.storage_sizes}
    repack_into(spec, inputs, reference)
    panels = q4.repack_q4_tpu_numpy(*inputs, bn=bn, bk=bk, split=split)
    raw = panels.view(np.uint8).ravel()
    np.testing.assert_array_equal(raw, reference["packed"])
    assert not np.any(panels[..., bk // 8 + bk // 64:, :])
    # The independent inverse checks every padded N column, K group and metadata row.
    oracle = tuple(np.empty_like(a) for a in inputs)
    unpack_into(spec, {"packed": raw}, oracle)
    inverse = q4.unpack_q4_tpu_numpy(panels, n=n, k=k, bn=bn, bk=bk, split=split)
    for src, dst, ref in zip(inputs, inverse, oracle, strict=True):
        assert src.tobytes() == dst.tobytes() == ref.tobytes()
    codes, meta = q4.pack_micro_tiles_q4(*inputs)
    m = e * ((n + 127) // 128) * (k // 64)
    assert codes.shape == q4.micro_tile_batch_shape(e, n, k) == (m, 8, 128)
    assert meta.shape == (m, 1, 128)
    tiles = q4.repack_micro_tiles_q4_numpy(codes, meta)
    assert tiles.shape == (m, 9, 128)
    assert tiles.dtype == np.uint32
    np.testing.assert_array_equal(tiles[:, 8:], meta)
    assert q4.REPACK_MICRO_KERNEL_SIGNATURE == ("q4_g64", "tpu_8x128_panel", 64, 128)


def test_fixed_pallas_calls(monkeypatch):
    """Run the kernel body with NumPy refs and record the actual launch signatures."""
    signatures, builds = set(), []

    def pallas_call(kernel, *, grid, in_specs, out_specs, out_shape, interpret):
        builds.append(grid)
        block = out_specs[0]
        assert all(spec[0] == block for spec in in_specs)

        def launch(*args):
            out = np.empty(*out_shape)
            signatures.add(tuple((a.shape, a.dtype) for a in (*args, out)))
            for i in range(grid[0]):
                sl = slice(i * block, (i + 1) * block)
                kernel(*(a[sl] for a in args), out[sl])
            return out

        return launch

    pl = SimpleNamespace(pallas_call=pallas_call, BlockSpec=lambda shape, mapping: shape)
    jax = SimpleNamespace(numpy=np, jit=lambda fn: fn, ShapeDtypeStruct=lambda *args: args)
    monkeypatch.setitem(sys.modules, "jax", jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", np)
    monkeypatch.setitem(sys.modules, "jax.experimental", SimpleNamespace(pallas=pl))
    q4._pallas_batch.cache_clear()
    try:
        for e, n, k, bn, bk, split in [*SHAPES, (2, 513, 1792, 256, 256, False)]:
            args = _weights(e, n, k)
            opts = dict(bn=bn, bk=bk, split=split)
            actual = q4.repack_q4_tpu_pallas(*args, **opts)
            np.testing.assert_array_equal(actual, q4.repack_q4_tpu_numpy(*args, **opts))
        assert len(builds) == len(signatures) == 1
        batch = q4._BATCH
        assert signatures.pop() == (((batch, 8, 128), np.uint32), ((batch, 128), np.uint16),
                                    ((batch, 128), np.uint16), ((batch, 9, 128), np.uint32))
    finally:
        q4._pallas_batch.cache_clear()


def test_lazy_jax(monkeypatch):
    monkeypatch.setitem(sys.modules, "jax", None)
    q4._pallas_batch.cache_clear()
    with pytest.raises(ImportError, match="JAX"):
        q4.repack_q4_tpu_pallas(*_weights(1, 1, 64))


def _source(module):
    return (KERNELS / (module + ".py")).read_text(encoding="utf-8")


def _host_functions(module, names):
    """Load only host definitions. No device imports or process-wide JAX registration."""
    tree = ast.parse(_source(module))
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]

    @dataclass
    class Shape:
        shape: tuple
        dtype: object

    jax = SimpleNamespace(tree_util=SimpleNamespace(register_pytree_node_class=lambda cls: cls),
                          ShapeDtypeStruct=Shape, core=SimpleNamespace(Tracer=type))
    import math
    env = dict(np=np, math=math, jax=jax, dataclass=dataclass, _checked_f16_bits=q4._checked_f16_bits,
               resolve_vmem_limit=resolve_vmem_limit, load_tpu_v1=load_tpu_v1,
               moe_panel_tiles=moe_panel_tiles, packed_panel_rows=packed_panel_rows,
               resident_moe_buffers=resident_moe_buffers, resident_moe_bytes=resident_moe_bytes,
               tpu_dense_vmem_bytes=tpu_dense_vmem_bytes, check_memory_bounds=check_memory_bounds,
               tile_size=lambda arch: 256 if arch == "v6e" else 128)
    exec(compile(tree, module, "exec"), env)
    return SimpleNamespace(**env)


@pytest.fixture(scope="module")
def moe():
    return _host_functions("ragged_gmm_moe", {
        "PackedTpuMoeWeights", "_round_up", "_weights_vmem_limit", "_weight_shape",
        "q4_packed_panel_rows", "_fill_panels", "_packed_vmem_bytes", "pack_moe_weights_tpu",
    })


@pytest.mark.parametrize("value", [1.000244140625, 70000., np.nan, np.inf])
def test_metadata_narrowing(moe, value):
    words, scale, bias = _weights(1, 32, 64)
    scale = scale.astype(np.float32)
    scale[0, 0, 0] = value
    args = words, scale, bias
    panel = np.zeros((1, 1, 1, 24, 128), np.uint32)
    with pytest.raises(ValueError, match="lossy"):
        q4.repack_q4_tpu_numpy(*args)
    with pytest.raises(ValueError, match="lossy"):
        moe._fill_panels(panel, args, "q4_g64", 128)
    with pytest.raises(ValueError, match="lossy"):
        moe.pack_moe_weights_tpu(args)
    expected = q4.repack_q4_tpu_numpy(*args, allow_lossy=True)
    actual = moe.pack_moe_weights_tpu(args, allow_lossy_meta=True)
    np.testing.assert_array_equal(actual.gu_panels, expected)


def test_metadata_bits(moe):
    raw = np.arange(65536, dtype=np.uint16)
    np.testing.assert_array_equal(q4._checked_f16_bits(raw.view(np.float16)), raw)
    with pytest.raises(ValueError, match="float16"):
        q4._checked_f16_bits(raw, allow_lossy=True)
    words, _, _ = _weights(1, 2, 64)
    scale = np.array([1., -0.], np.float32).reshape(1, 2, 1)
    args = words, scale, scale[:, ::-1]
    panels = q4.repack_q4_tpu_numpy(*args)
    np.testing.assert_array_equal(panels[0, 0, 0, 16, :2], [0x80003c00, 0x3c008000])
    np.testing.assert_array_equal(moe.pack_moe_weights_tpu(args).gu_panels, panels)
    with pytest.raises(ValueError, match="float16"):
        moe.pack_moe_weights_tpu((words, scale.astype(np.uint16), scale))


def test_moe_limit_and_pytree(moe):
    args = _weights(1, 128, 128)
    with pytest.raises(ValueError, match="VMEM"):
        moe.pack_moe_weights_tpu(args, vmem_limit_bytes=1024)
    with pytest.raises(ValueError, match="VMEM"):
        moe.pack_moe_weights_tpu(args, arch="v5e", vmem_limit_bytes=32 << 20)
    packed = moe.pack_moe_weights_tpu(args, arch="v6e", vmem_limit_bytes=32 << 20)
    leaves, metadata = packed.tree_flatten()
    for aux, limit in ((metadata, 32 << 20), (metadata[:10] + (None, metadata[11]), 16 << 20)):
        restored = packed.tree_unflatten(aux, leaves)
        assert restored.gu_panels is packed.gu_panels
        assert moe._weights_vmem_limit(restored) == limit
    # Exercise the largest default resident dimensions without materializing the weights.
    def abstract(n, k):
        meta = moe.jax.ShapeDtypeStruct((64, n, k // 64), np.float16)
        return moe.jax.ShapeDtypeStruct((64, n, k // 8), np.uint32), meta, meta

    resident = moe.pack_moe_weights_tpu(abstract(1024, 4096), abstract(4096, 512),
                                       arch="v6e", tile_k=1024)
    assert resident.fused_panels is not None and moe._weights_vmem_limit(resident) == 16 << 20


def test_dense_reservation_and_compiler_limits():
    dense = _host_functions("w8a8_dense", {"resolve_w8a8_tiles", "_resolve_tiles"})
    size = tpu_dense_vmem_bytes(8, 128, 128, 128)
    opts = dict(tile_m=8, tile_n=128, tile_k=128)
    assert dense.resolve_w8a8_tiles(8, 128, 128, vmem_budget=size, **opts) == (8, 128, 128)
    for budget in (size - 1, 16 << 20):
        with pytest.raises(ValueError, match="VMEM"):
            dense.resolve_w8a8_tiles(8, 128, 128, vmem_budget=budget, **opts)
    assert "32 << 20" not in _source("ragged_gmm_moe")
    tree = ast.parse(_source("ragged_gmm_moe"))
    limits = [kw.value for call in ast.walk(tree) if isinstance(call, ast.Call)
              and getattr(call.func, "attr", None) == "CompilerParams"
              for kw in call.keywords if kw.arg == "vmem_limit_bytes"]
    assert len(limits) == 6 and all(node.func.id == "_weights_vmem_limit" for node in limits)
    compiler = {}
    dense._resolve_tiles(8, 128, 128, False, "v6e", 8, 128, 128, 1, size,
                         scaled=False, compiler_options=compiler)
    assert compiler == {"vmem_limit_bytes": resolve_vmem_limit("v6e")}


def test_fp32_down_projection():
    functions = {node.name: node for node in ast.parse(_source("ragged_gmm_moe")).body
                 if isinstance(node, ast.FunctionDef)}
    for name in ("_project_fused_unrolled_tpu", "_project_fused_vmem_resident_tpu",
                 "_project_packed_tpu"):
        fn = functions[name]
        out, = [kw.value.args[-1] for kw in ast.walk(fn)
                if isinstance(kw, ast.keyword) and kw.arg == "out_shape"]
        code = ast.unparse(fn)
        if name == "_project_packed_tpu":
            assert ast.unparse(out) == "out_dtype"
            assert "out_dtype = jnp.float32 if weights.dn_shape is not None" in code
            assert "acc[f].astype(out_dtype)" in code
            assert "vmem((2, fragments, 4, 8, bn), out_dtype)" in code
        else:
            assert ast.unparse(out) == "jnp.float32"
            if name == "_project_fused_unrolled_tpu":
                assert code.count("vmem((2, 4, 8, bn), jnp.float32)") == 2
            else:
                assert "vmem((m_pad, nt * bn), jnp.float32)" in code
        assert "(jax.nn.silu(gate) * up).astype(bf)" in code
    store, = [f for f in ast.walk(functions["_project_fused_unrolled_tpu"])
              if isinstance(f, ast.FunctionDef) and f.name == "store_half"]
    env = {}
    exec(compile(ast.Module([store], []), "store_half", "exec"), env)
    hidden = np.ones((32, 2), np.float32)
    down = np.array([[1.], [1./256]], np.float32)
    oracle = hidden @ down * np.float32(1.)
    buf = np.empty((1, 4, 8, 1), np.float32)
    env["store_half"](buf, 0, oracle)
    assert np.all(buf == 1.00390625) and np.all(bf16_fence_np(oracle) == 1.)
