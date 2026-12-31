"""CPU execution of the Pass 3 DMA schedules and numerical contracts."""
import ast
import importlib.util
import json
from dataclasses import dataclass, replace
from pathlib import Path
import py_compile
from types import SimpleNamespace as NS

import numpy as np
import pytest

from selkie.algebra.layout import check_memory_bounds, tpu_dense_vmem_bytes
from selkie.backends.tpu_pallas import train_emit
from selkie.lower.tpu_schedule import (fused_w8a8_rows, load_tpu_v1, moe_panel_tiles,
                                      resident_moe_buffers, resident_moe_bytes)
from selkie.numeric import bf16_fence_np
from selkie.numpy_ref import quantize_int8
from selkie.tests.test_tpu_v6e_pass1 import numpy_jax  # noqa: F401
from selkie.tests.test_tpu_v6e_pass2 import Array, MOE, definitions, sdk  # noqa: F401


@dataclass
class Shape:
    shape: tuple
    dtype: object


def setup_sdk(sdk):
    jax = sdk.env["jax"]
    jax.tree_util = NS(register_pytree_node_class=lambda cls: cls)
    jax.Array = np.ndarray
    jax.core = NS(Tracer=type(None))
    jax.ShapeDtypeStruct = Shape
    jax.numpy.zeros = lambda *a, **kw: np.zeros(*a, **kw).view(Array)
    return dict(**sdk.env, dataclass=dataclass, tile_size=lambda arch: load_tpu_v1(arch).mxu_dim)


def dense_kernel(sdk, calls):
    def quant(x):
        calls.append(x.shape)
        return quantize_int8(x)

    return definitions("w8a8_dense", "PackedW8A8Weight", "pack_w8a8_weight", "_panel_grid",
                       "_pack_panels", "_resolve_tiles", "resolve_w8a8_tiles", "w8a8_dense",
                       "_persistent_projection", "w8a8_gate_up_silu", **setup_sdk(sdk),
                       load_tpu_v1=load_tpu_v1, fused_w8a8_rows=fused_w8a8_rows,
                       check_memory_bounds=check_memory_bounds, tpu_dense_vmem_bytes=tpu_dense_vmem_bytes,
                       quantize_int8=quant, _int_dot=lambda a, w: a.astype(np.int32) @ w.astype(np.int32))


@pytest.mark.parametrize("tn,tk", [(512, 512), (512, 1024), (1024, 1024), (1024, 2048),
                                   (2048, 1024), (2048, 2048)])
def test_large_dense(sdk, tn, tk):
    calls = []
    dense = dense_kernel(sdk, calls)
    rng = np.random.default_rng(23)
    x = rng.normal(size=(4, 267)).astype(np.float32)
    w = rng.integers(-127, 128, size=(315, 267), dtype=np.int8)
    sw = rng.random(315, dtype=np.float32)
    packed = dense.pack_w8a8_weight(w, tile_n=tn, tile_k=tk, fused=True)
    assert packed.data.shape == (1, 1, tk, tn)
    codes, sx = quantize_int8(x)
    expected = (codes.astype(np.int32) @ w.T.astype(np.int32)).astype(np.float32) * (sx[:, None]*sw)
    for persistent in (False, True):
        y = dense.w8a8_dense(x, packed, weight_scale=sw, persistent=persistent)
        np.testing.assert_array_equal(y, expected)
    assert sdk.copies == [(tk, tn)]
    options = {}
    dense._resolve_tiles(256, 4096, 8192, True, "v6e", 256, tn, tk, 1, None,
                         scaled=True, compiler_options=options)
    live = tpu_dense_vmem_bytes(256, tn, tk, 8192, scaled=True, fused=True)
    assert live < options["vmem_limit_bytes"] <= 48 << 20
    if tn <= 1024:
        assert options["vmem_limit_bytes"] == 32 << 20
    with pytest.raises(ValueError, match="VMEM"):
        dense.w8a8_dense(x, packed, weight_scale=sw, persistent=True, vmem_budget=100)


def test_decoder_explicit_carrier_and_persistent_budget(sdk):
    dense = dense_kernel(sdk, calls := [])
    opts = dict(tile_n=1024, tile_k=2048)
    rng = np.random.default_rng(38)
    x = rng.normal(size=(1, 14336)).astype(np.float32)
    w = rng.integers(-127, 128, size=(31, 14336), dtype=np.int8)
    codes, sx = quantize_int8(x)
    scale = rng.random(31, dtype=np.float32)
    actual = dense.w8a8_dense(codes, dense.pack_w8a8_weight(w, **opts), sx, scale)
    accum = codes.astype(np.int32) @ w.T.astype(np.int32)
    np.testing.assert_array_equal(actual, accum.astype(np.float32) * (sx[:, None]*scale))
    assert not calls

    # Trace the actual 64-row launch without doing four billion scalar MACs.
    def capture(kernel, *, out_shape, grid_spec, compiler_params, **kw):
        assert grid_spec.grid == (1,)
        assert compiler_params.vmem_limit_bytes == 16 << 20
        return lambda *args: np.empty(out_shape.shape, out_shape.dtype)

    sdk.env["pl"].pallas_call = capture
    x = np.ones((64, 4096), np.float32)
    for gate, n in ((False, 16384), (True, 28672)):
        panels = np.broadcast_to(np.int8(0), (n//1024, 2, 2048, 1024))
        weight = dense.PackedW8A8Weight(panels, n, 4096, "v6e", 1024, 2048, 1)
        sw = np.ones(n, np.float32)
        if gate:
            assert dense._persistent_projection(x, weight, sw, arch="v6e", interpret=False,
                tile_m=None, tile_n=None, tile_k=None, vmem_budget=None, out_dtype=np.float32,
                swiglu=True).shape == (64, n//2)
        else:
            assert dense.w8a8_dense(x, weight, weight_scale=sw, persistent=True).shape == (64, n)


@pytest.mark.parametrize("k,f,packed", [(259, 269, False), (254, 384, True), (128, 128, True)])
def test_carrier_and_gate_dma(sdk, k, f, packed):
    dense = dense_kernel(sdk, calls := [])
    rng = np.random.default_rng(312)
    x = rng.normal(size=(13, k)).astype(np.float32)
    w = rng.integers(-127, 128, size=(2*f, k), dtype=np.int8)
    sw = rng.random(2*f, dtype=np.float32) / 128
    opts = dict(tile_m=8, tile_n=128, tile_k=128, interpret=True)
    weight = dense.pack_w8a8_weight(w, tile_n=128, tile_k=128) if packed else w
    codes, sx = quantize_int8(x)
    ref = (codes.astype(np.int32) @ w.T.astype(np.int32)).astype(np.float32) * (sx[:, None]*sw)
    y = dense.w8a8_dense(x, weight, weight_scale=sw, persistent=True, **opts)
    np.testing.assert_array_equal(y, ref)
    assert len(calls) == 2
    sdk.copies.clear()
    result = dense.w8a8_gate_up_silu(x, weight, sw, **opts)
    g, u = np.split(ref, 2, axis=1)
    np.testing.assert_array_equal(result, sdk.env["jax"].nn.silu(g) * u)
    assert len(calls) == 4
    assert len(sdk.copies) == 4*((f+127)//128)*((k+127)//128)
    bf = sdk.env["jnp"].bfloat16
    y = dense.w8a8_dense(x, weight, weight_scale=sw, persistent=True, out_dtype=bf, **opts)
    np.testing.assert_array_equal(y, ref.astype(bf))
    for bad in (dict(split_k=2), dict(reuse_carrier=False), dict(out_dtype=np.int32)):
        with pytest.raises(ValueError):
            dense.w8a8_dense(x, weight, weight_scale=sw, persistent=True, **opts, **bad)
    with pytest.raises(ValueError):
        dense.w8a8_gate_up_silu(x, w[:-1], sw[:-1], **opts)
    if not packed:
        with pytest.raises(ValueError, match="unaligned"):
            dense.w8a8_gate_up_silu(x, dense.pack_w8a8_weight(w, tile_n=128, tile_k=128), sw, **opts)


def moe_kernel(sdk):
    return definitions(MOE, "PackedTpuMoeWeights", "_weight_shape", "_round_up", "_packed_routes",
                       "_fill_panels", "_packed_vmem_bytes", "_affine_bf16_exact",
                       "pack_moe_weights_tpu", "_packed_moe",
                       "_validate_routes", "_mix", "_project_fused_multitile_tpu", "_project_packed_tpu",
                       "_project_fused_unrolled_tpu", "_multitile_vmem_bytes", "fp16_u16_to_fp32_jax",
                       "_decode_panel_meta", "_decode_rhs", "_unpack_groups", "_q4_panel_dot", "ragged_gmm_moe",
                       **setup_sdk(sdk), quantize_int8=quantize_int8,
                       _int_dot=lambda x, w: x.astype(np.int32) @ w.astype(np.int32),
                       moe_panel_tiles=moe_panel_tiles, resident_moe_buffers=resident_moe_buffers,
                       resident_moe_bytes=resident_moe_bytes, _bf16_dot=sdk.env["jnp"].dot)


@pytest.mark.parametrize("mode", ["legacy", "magic_f32", "bf16_vpu"])
def test_nibble_positions_and_affine_extremes(sdk, mode):
    moe = moe_kernel(sdk)
    # Round exactly when the production decoder requests a BF16 cast.
    # FP32 temporaries model a fused multiply-add before the output cast.
    class BFloat(np.ndarray):
        def astype(self, dtype, *args, **kwargs):
            if dtype is BFloat:
                return bf16_fence_np(self).view(BFloat)
            return super().astype(dtype, *args, **kwargs)

    sdk.env["lax"].bitcast_convert_type = lambda x, dtype: x.view(dtype).view(BFloat)
    sdk.env["jnp"].bfloat16 = BFloat
    shifts = 4*np.arange(8, dtype=np.uint32)
    codes = (np.arange(128, dtype=np.uint32)[:, None] + np.arange(8, dtype=np.uint32)) % 16
    words = np.bitwise_or.reduce(codes << shifts, axis=1)
    buf = np.zeros((1, 24, 128), np.uint32)
    buf[0, :16] = words
    scales = np.array([0, 0, 2**-24, 65504, 1, -0.125, .00317, 2**-23], np.float16)
    biases = np.array([0, -65504, 0, -65504, -7.5, 1, -.023, 65504], np.float16)
    expected = np.repeat(codes.T.astype(np.float32), 8, axis=0)
    for s, b in zip(scales, biases):
        buf[0, 16:] = np.uint32(s.view(np.uint16)) | (np.uint32(b.view(np.uint16)) << 16)
        meta = moe._decode_panel_meta(buf, 0, 128, "q4_g64", None, mode)
        decoded = moe._decode_rhs(buf, 0, 0, "q4_g64", meta, mode)
        ref = expected * np.float32(s) + np.float32(b)
        if mode == "bf16_vpu":
            adj = bf16_fence_np(np.float32(b)-16*np.float32(s))
            ref = (expected+16)*bf16_fence_np(s) + adj
        np.testing.assert_array_equal(decoded, np.tile(bf16_fence_np(ref), (2, 1)))
        assert np.isfinite(decoded).all()


def q4(n, k, e=1, rng=None):
    dims = (e, n, k//8)
    words = np.zeros(dims, np.uint32) if rng is None else rng.integers(0, 2**32, dims, np.uint32)
    scale = np.full((e, n, k//64), 1/128, np.float16)
    return words, scale, -8*scale


@pytest.mark.parametrize("bn,bk,multi", [(512, 1024, False), (768, 768, False), (768, 1024, False),
                                         (1536, 1024, False), (768, 1024, True)])
def test_qwen_layout(sdk, bn, bk, multi):
    moe = moe_kernel(sdk)
    bank = moe.pack_moe_weights_tpu(q4(1536, 2048), q4(2048, 768), tile_n=bn, tile_k=bk,
                                    arch="v6e", fuse_multitile=multi, coarse_panels=False)
    assert bank.tree_unflatten(bank.tree_flatten()[1], bank.tree_flatten()[0]).fused_multitile == multi
    if multi:
        assert bank.gu_panels.shape == (1, 2, 2, 144, 768)
        assert bank.dn_panels.shape == (1, 4, 1, 112, 512)
        assert moe._multitile_vmem_bytes(bk, bn, 2048) < 32 << 20
    elif bn == 1536:
        assert bank.fused_panels.shape == (1, 4, 144, 1536)
    else:
        assert bank.gu_panels.shape[:3] == (1, (1535//bn)+1, 2047//bk+1)
        assert bank.dn_panels.shape[:3] == (1, 2047//bn+1, 1)
    for panel in bank.tree_flatten()[0][:3]:
        if panel is not None:
            assert panel.shape[-2] % 8 == panel.shape[-1] % 128 == 0
    assert moe._packed_vmem_bytes("q4_g64", bk, bn, 2304, 64, True) < 32 << 20


@pytest.mark.parametrize("chunk", [128, 256])
def test_multitile_projection(sdk, chunk):
    moe = moe_kernel(sdk)
    rng = np.random.default_rng(21)
    gu, dn = q4(512, 512, 2, rng), q4(512, 256, 2, rng)
    bank = moe.pack_moe_weights_tpu(gu, dn, tile_n=256, tile_k=256, arch="v6e",
                                    fuse_multitile=True, coarse_panels=False)
    coarse = moe.pack_moe_weights_tpu(gu, dn, tile_n=256, tile_k=256, arch="v6e",
                                      fuse_multitile=True, coarse_panels=True)
    x = rng.integers(-2, 3, size=(10, 512)).astype(np.float32)
    ids = np.array([[0, 1], [1, 0]]*5, np.int32)
    probs = rng.random(ids.shape, dtype=np.float32)

    def unpack(weight):
        codes = (weight[0][..., None] >> (4*np.arange(8, dtype=np.uint32))) & 15
        return (codes.reshape(2, weight[0].shape[1], -1).astype(np.float32)-8)/128

    gate, up = np.split((x @ unpack(gu).swapaxes(1, 2)).astype(np.float16).astype(np.float32), 2, axis=2)
    h = (sdk.env["jax"].nn.silu(gate) * up).astype(np.float16).astype(np.float32)
    # Follow the selected MXU reduction order before the final rounding.
    wt = unpack(dn).swapaxes(1, 2)
    out = sum(h[..., i:i+chunk] @ wt[:, i:i+chunk] for i in range(0, 256, chunk))
    out = out.astype(np.float16).astype(np.float32)
    ref = np.sum(out[ids, np.arange(len(x))[:, None]] * probs[..., None], axis=1)
    for mode in ("legacy", "magic_f32", "bf16_vpu"):
        sdk.copies.clear()
        y = moe.ragged_gmm_moe(x, bank, ids, probs, q4_decode=mode, k_chunk=chunk)
        np.testing.assert_array_equal(y, ref)
        assert sdk.copies.count((40, 256)) == 4*4
        assert sdk.copies.count((40, 512)) == 4
        switched = moe.ragged_gmm_moe(x, coarse, ids, probs, q4_decode=mode, k_chunk=chunk)
        np.testing.assert_array_equal(switched, ref)
    for bad in (dict(q4_decode="other"), dict(k_chunk=512)):
        with pytest.raises(ValueError):
            moe.ragged_gmm_moe(x, bank, ids, probs, **bad)
    with pytest.raises(ValueError, match="packed layout"):
        moe.ragged_gmm_moe(x, replace(bank, dn_panels=bank.dn_panels[..., :-1]), ids, probs)


@pytest.mark.parametrize("bn", [256, 512])
def test_streamed_and_unrolled_q4(sdk, bn):
    moe = moe_kernel(sdk)
    rng = np.random.default_rng(123)
    # E=65 bypasses the small-bank resident path. D=1024 gives an even
    # number of output panels and K steps on the unrolled path.
    gu, dn = q4(512, 1024, 65, rng), q4(1024, 256, 65, rng)
    bank = moe.pack_moe_weights_tpu(gu, dn, tile_n=bn, tile_k=256, arch="v6e")
    x = rng.integers(-2, 3, (3, 1024)).astype(np.float32)
    # Six distinct experts initialize every padded row in the DMA simulator.
    ids = np.arange(6, dtype=np.int32).reshape(3, 2)
    args = x, bank, ids, np.ones_like(ids, np.float32)
    for chunk in (128, 256):
        ref = moe.ragged_gmm_moe(*args, k_chunk=chunk)
        for mode in ("magic_f32", "bf16_vpu"):
            actual = moe.ragged_gmm_moe(*args, k_chunk=chunk, q4_decode=mode)
            np.testing.assert_array_equal(actual, ref)


@pytest.fixture
def bench():
    path = Path(__file__).resolve().parents[2] / "pass3_bench.py"
    if not path.is_file():
        pytest.skip("Phase B driver is local to the benchmark worktree")
    py_compile.compile(str(path), doraise=True)
    spec = importlib.util.spec_from_file_location("pass3_bench", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_licm_and_rates(bench):
    suspect = bench.licm_suspect
    assert not suspect(.72, .955, .235, gb_s=198)
    assert suspect(.01, .711, .235)
    assert suspect(0., .235, .235)
    assert suspect(float("nan"), .9, .2)
    for metric in (dict(gb_s=1470), dict(tflops=1056), dict(tops=1290)):
        assert suspect(.75, 1., .25, **metric)
    timing = dict(dev_ms=2., t1_ms=2.25)
    bench.rates(timing, dict(bytes=400_000_000, logical_bytes=300_000_000, tokens=4, layers=4),
                .25, 1000.)
    assert (timing["packed_GB_s"], timing["logical_GB_s"], timing["hbm_copy_pct"]) == (200, 150, 20)
    assert timing["tokens_s"] == 2000 and timing["extrapolated_32_layer_tokens_s"] == 250
    assert timing["measured_4_layer_ms_per_token"] == .5


def test_abba_and_recovery(bench, tmp_path):
    calls = []

    class Fake:
        def __init__(self, fn, args):
            self.cost = fn
            self.output = 1

        def execute(self, n):
            pass

        def ms(self, n):
            calls.append((self.cost, n))
            return .25 + n*self.cost

    bench.Timed = Fake
    result = bench.measure_two_point_nonhoisted(1, (), baseline=Fake(2, ()), repeats=2)
    assert calls == [(cost, n) for cost in (2, 1, 1, 2) for n in (1, 11)] * 2
    assert result["dev_ms"] == 1 and result["paired_speedup"] == 2
    assert result["abba_base"]["dev_ms"] == 2
    bench.jax = NS(__version__="mock", devices=lambda: [NS(device_kind="mock")])
    path = tmp_path / "receipts.json"
    suite = bench.Suite(path)
    suite.case("roofline", "failure", lambda: 1/0)
    assert "ZeroDivisionError" in json.loads(path.read_text())["roofline"][0]["error"]
    suite.case("roofline", "hbm_copy", lambda: (1, (), dict(bytes=1_000_000_000)))
    saved = json.loads(path.read_text())
    assert saved["hbm_copy_GB_s"] == 1000 and len(saved["roofline"]) == 2
    for name, size in (("hbm_copy_256x1024", 660), ("hbm_copy_1024x1024", 1400)):
        suite.case("roofline", name, lambda: (1, (), dict(bytes=size*1_000_000, calibration=True)))
    assert suite.roof == 1400 and suite.data["roof_source"] == "hbm_copy_1024x1024"
    assert suite.data["roofline"][1]["hbm_copy_pct"] == pytest.approx(100/1.4)


def test_driver_coverage_and_barriers(bench):
    tree = ast.parse(Path(bench.__file__).read_text())
    body, = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "body"]
    barriers = [n for n in ast.walk(body) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute) and n.func.attr == "optimization_barrier"]
    assert len(barriers) == 2
    assert "i, operands" in ast.unparse(barriers[0]) and "fn(*operands)" in ast.unparse(barriers[1])
    assert bench.BATCHES == (1, 4, 16, 64)
    assert len(list(bench.dense_cases())) == 16
    assert sum(n*k for n, k in bench.dense_shapes(14336))*4 < 1.5*2**30


@pytest.mark.parametrize("chunk", [128, 256, 512, 1024])
def test_qwen_coarse_stream(sdk, chunk):
    moe = moe_kernel(sdk)
    rng = np.random.default_rng(9)
    gu, dn = q4(1536, 2048, rng=rng), q4(2048, 768, rng=rng)
    opts = dict(tile_n=768, tile_k=1024, arch="v6e", fuse_multitile=True)
    standard = moe.pack_moe_weights_tpu(gu, dn, coarse_panels=False, **opts)
    coarse = moe.pack_moe_weights_tpu(gu, dn, coarse_panels=True, **opts)
    assert coarse.gu_panels.shape == (1, 1, 1, 288, 1536)
    assert coarse.dn_panels.shape == (1, 1, 1, 112, 2048)
    assert not coarse.dn_panels[..., 108:, :].any()
    leaves, aux = coarse.tree_flatten()
    assert coarse.tree_unflatten(aux, leaves).coarse_panels
    assert coarse.gu_panels.nbytes + coarse.dn_panels.nbytes == 2686976
    with pytest.raises(ValueError, match="requires fuse_multitile"):
        moe.pack_moe_weights_tpu(gu, dn, coarse_panels=True)
    with pytest.raises(ValueError, match="VMEM"):
        # Abstract inputs must fail admission before allocating a large bank.
        def abstract(n, k):
            meta = Shape((1, n, k//64), np.float16)
            return Shape((1, n, k//8), np.uint32), meta, meta
        moe.pack_moe_weights_tpu(abstract(1536, 16384), abstract(16384, 768), coarse_panels=True, **opts)

    x = rng.integers(-1, 2, (1, 2048)).astype(np.float32)
    args = np.zeros((1, 1), np.int32), np.ones((1, 1), np.float32)
    y = moe.ragged_gmm_moe(x, standard, *args, k_chunk=chunk)
    sdk.copies.clear()
    actual = moe.ragged_gmm_moe(x, coarse, *args, k_chunk=chunk, q4_decode="legacy")
    np.testing.assert_array_equal(actual, y)
    assert sdk.copies.count((288, 1536)) == sdk.copies.count((112, 2048)) == 1
    bound = moe._multitile_vmem_bytes(1024, 768, 2048, True)
    assert sdk.sizes[-1] == 2*2686976 + 4*8*2048*2 < bound < 32 << 20
    if chunk == 256:
        magic = moe.ragged_gmm_moe(x, coarse, *args, k_chunk=chunk, q4_decode="magic_f32")
        np.testing.assert_array_equal(magic, y)


@pytest.mark.parametrize("coarse", [False, True])
def test_dma_only_matches_compute_schedule(sdk, coarse):
    moe = moe_kernel(sdk)
    bank = moe.pack_moe_weights_tpu(q4(512, 1024, 2), q4(1024, 256, 2), arch="v6e",
                                    tile_n=256, tile_k=512, fuse_multitile=True, coarse_panels=coarse)
    routes = moe._packed_routes(np.array([1, 0]*9 + [1]*8, np.int32), 2, microtiles=True)
    x = (np.arange(routes[-1]*1024).reshape(-1, 1024) % 5).astype(np.float16) / 8
    run = moe._project_fused_multitile_tpu
    run(x, routes, bank, False, "legacy", 256)
    sequence = sdk.copies.copy()
    sdk.copies.clear()
    run.__globals__["_decode_rhs"] = run.__globals__["_bf16_dot"] = lambda *a: pytest.fail("compute in DMA")
    y = run(x, routes, bank, False, "legacy", 256, dma_only=True)
    assert sdk.copies == sequence
    np.testing.assert_array_equal(y[routes[-2]], x[routes[-2]])


def test_run2_sweep_and_selection(bench):
    names = {case[0] for case in bench.dense_cases()}
    assert {"large_2048x1024", "large_2048x2048", "persistent_1024x2048_fp32",
            "swiglu_1024x2048"} <= names
    assert not any("bf16" in name for name in names)
    cases = []
    bench.moe_sweep(NS(case=lambda section, name, build, **kw: cases.append((name, kw))))
    assert len(cases) == 42
    assert [name for name, kw in cases if kw["dma_only"] and kw["batch"] == 16] == [
        "moe_multitile_dma_only", "moe_coarse_dma_only"]
    assert not any("bf16_vpu" in name for name, kw in cases)
    assert not bench.licm_suspect(.1046, .4715, .3154, gb_s=1363.5, copy_gb_s=1200.)
    for batch in bench.BATCHES:
        row = dict(batch=batch, tile_n=1024, tile_k=2048, persistent=False, fused_swiglu=False,
                   output="fp32", licm_suspect=False, rel_l2=0., paired_speedup=6.86, dev_ms=.1046)
        suite = NS(data={"w8a8_sweep": [row, dict(row, dev_ms=.08, licm_suspect=True),
                                       dict(row, dev_ms=.1, tile_n=2048, tile_k=1024, paired_speedup=6.8)]})
        assert bench.decoder_candidate(suite, batch) == (2048, 1024, False, False)


def test_train_nan_receipt(bench, tmp_path):
    class Fake:
        def __init__(self, fn, args):
            self.output, self.args = fn, args

        def execute(self, n):
            pass

        def ms(self, n):
            return .25 + 10*n

    bench.Timed = Fake
    bench.jnp = np
    bench.jax = NS(__version__="mock", devices=lambda: [NS(device_kind="mock")],
                   jit=lambda fn: fn, tree=NS(leaves=lambda x: x))
    bench.training_fn = lambda fused, diagnose: lambda: dict(
        rms_project=(0, 0), rope_q=(0, 0), bounded_gqa=(5, 0), tiled_linear_ce_vjp=(1, 0))
    suite = bench.Suite(tmp_path / "training.json")
    good = (np.float32(8.), [np.zeros(1)]*8)
    bad = (np.float32(np.nan), [np.zeros(1)]*7 + [np.array([np.nan])])
    base = suite.case("e2e_train", "jax_unfused", lambda: (good, (), {}))
    suite.case("e2e_train", "selkie_fused", lambda: (bad, (), {}), baseline=base)
    row = json.loads(suite.path.read_text())["e2e_train"][-1]
    assert row["dev_ms"] == 10 and row["paired_speedup"] is None and row["loss_abs_err"] is None
    stats = row["train_diagnostics"]
    assert stats["loss_fused"] == "nan" and stats["loss_ref"] == 8
    assert stats["grads"]["input"]["nan_count"] == 1
    assert stats["first_nan_stage"] == "bounded_gqa"


def test_training_forward_contracts(numpy_jax, bench):
    """Exercise 3-D RMS and CE, 2-D labels and the actual 512-token halo mask."""
    def primal(fn):
        fn.defvjp = lambda forward, backward: None
        return fn

    def mapped(fn, xs):
        if isinstance(xs, tuple):
            return tuple(map(np.stack, zip(*(fn(x) for x in zip(*xs)))))
        return np.stack(list(map(fn, xs)))

    numpy_jax.custom_vjp = primal
    numpy_jax.lax.rsqrt = lambda a: 1 / np.sqrt(a)
    numpy_jax.lax.map = mapped
    numpy_jax.nn.silu = lambda x: x / (1 + np.exp(-x))
    bench.jax, bench.jnp, bench.train = numpy_jax, np, train_emit
    rng = np.random.default_rng(2)

    def rand(*shape):
        return rng.standard_normal(shape, np.float32) * .05

    # Keep the production number of stripes and vocabulary tiles with a narrow D.
    x, norm, proj = rand(4, 2048, 4), rand(4), rand(4, 4)
    y = train_emit.rms_projection_vjp(x, norm, proj, interpret=False)
    np.testing.assert_allclose(y, (train_emit._unit_rms(x)*norm) @ proj.T, atol=1e-6)
    labels = rng.integers(0, 4096, (4, 2048), dtype=np.int32)
    loss = train_emit.tiled_linear_ce_vjp(y, np.zeros((4096, 4), np.float32), labels,
                                          chunk_size=128, v_tile=256, interpret=False)
    assert loss == pytest.approx(np.log(4096), rel=1e-6)
    attn = (rand(1, 2048, 2), rand(1, 2048, 1), rand(1, 2048, 1))
    attrs = dict(H=2, KV=1, HD=1, window=512)
    local = train_emit._gqa(attn, attrs, bounded=True, q_tile=128)
    ref = train_emit._gqa(attn, attrs, bounded=False)
    np.testing.assert_allclose(local, ref, atol=1e-6, equal_nan=False)

    # Run the instrumented forward on a short sequence at the real head widths.
    params = (np.ones(2048, np.float32), rand(4096, 2048), rand(2048, 2048),
              np.ones(2048, np.float32), rand(32, 2048), rand(2048, 16), rand(256, 2048))
    stages = bench.training_fn(True, diagnose=True)(params, rand(2, 4, 2048), labels[:2, :4] % 256)
    assert list(stages) == ["rms_project", "rope_q", "rope_k", "bounded_gqa", "attention_residual",
                            "rms_project_mlp", "swiglu", "mlp_residual", "tiled_linear_ce_vjp"]
    assert not np.stack(list(stages.values())).any()
