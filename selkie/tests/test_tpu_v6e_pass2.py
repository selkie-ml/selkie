"""CPU execution of the Pass 2 math, route tables and DMA schedules without an SDK."""
import ast
import inspect
from itertools import product
from pathlib import Path
import py_compile
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from selkie.backends.tpu_pallas import stage_remote, train_emit as train
from selkie.lower.tpu_schedule import moe_panel_tiles, packed_panel_rows, resolve_vmem_limit
from selkie.backends.tpu_pallas.kernels.repack_q4 import _checked_f16_bits
from selkie.numeric import bf16_fence_np, swar_e4m3fn_pack, swar_e4m3fn_unpack
from selkie.segmented_work import capacity_tiles


ROOT = Path(train.__file__).parent
MOE = "ragged_gmm_moe"
SPARSE = "sparse_indexer_attn"


def definitions(module, *names, **bindings):
    import math
    path = ROOT / "kernels" / (module + ".py")
    if module == MOE:
        extra = ["_weights_vmem_limit", "q4_packed_panel_rows", "_integer_activations"]
        if "_project_fused_multitile_tpu" in names:
            extra.extend(["_coarse_swiglu", "_ring_slot"])
        names = tuple(dict.fromkeys((*names, *extra)))
        bindings = {
            "_BYTE_EPI": ("w4a8_byte_factored_epi_bf16", "w4a8_split_u8_factored_epi_bf16"),
            "_BYTE_FACTORED": ("w4a8_byte_factored_bf16", "w4a8_split_u8_factored_bf16",
                               "w4a8_byte_factored_epi_bf16", "w4a8_split_u8_factored_epi_bf16"),
            "_BYTE_MXU_S": ("w4a8_byte_mxu_s_bf16", "w4a8_split_u8_mxu_s_bf16"),
            "_BYTE_FACTORED_I8": ("w4a8_byte_factored_i8", "w4a8_split_u8_factored_i8"),
            "_BYTE_FACTORED_I8_C": ("w4a8_byte_factored_i8_c", "w4a8_split_u8_factored_i8_c"),
            "_FACTORED_BYTES": ("w4a8_byte_factored_bf16", "w4a8_split_u8_factored_bf16",
                                "w4a8_byte_factored_epi_bf16", "w4a8_split_u8_factored_epi_bf16",
                                "w4a8_byte_factored_i8", "w4a8_split_u8_factored_i8",
                                "w4a8_byte_factored_i8_c", "w4a8_split_u8_factored_i8_c"),
            **bindings,
        }
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if getattr(n, "name", None) in names]
    assert len(tree.body) == len(names)
    env = dict(np=np, math=math, capacity_tiles=capacity_tiles, packed_panel_rows=packed_panel_rows,
               resolve_vmem_limit=resolve_vmem_limit, _checked_f16_bits=_checked_f16_bits, **bindings)
    exec(compile(tree, str(path), "exec"), env)
    return NS(**{name: env[name] for name in names})


class Ref:
    def __init__(self, data):
        self.data = data
        self.shape = data.shape

    @property
    def at(self):
        def view(key):
            # Zero-dimensional NumPy index arrays would make an advanced-index copy.
            if isinstance(key, tuple):
                key = tuple(int(i) if isinstance(i, np.ndarray) else i for i in key)
            return Ref(self.data[key])
        return NSIndex(view)

    def __getitem__(self, key):
        return self.data[key]

    def __setitem__(self, key, value):
        self.data[key] = value


class NSIndex:
    def __init__(self, get):
        self.get = get

    def __getitem__(self, index):
        return self.get(index)


class Array(np.ndarray):
    @property
    def at(self):
        def set_at(idx, value, **kw):
            self[idx] = value
            return self
        return NSIndex(lambda idx: NS(set=lambda v, **kw: set_at(idx, v, **kw)))


@pytest.fixture
def sdk(monkeypatch):
    """Run the production loops. Delay DMA until wait, checking shapes and drains."""
    pending, copies, sizes = {}, [], []
    point = ()

    def dma(src, dst, sem):
        key = int(sem.data)
        assert src.shape == dst.shape
        assert src.shape[-2] % 8 == src.shape[-1] % 128 == 0

        def start():
            queue = pending.setdefault(key, [])
            assert not any(np.shares_memory(dst.data, d) for _, d in queue)
            queue.append((src.data, dst.data))
            copies.append(src.shape)

        def wait():
            a, b = pending[key].pop(0)
            assert np.shares_memory(src.data, a) and np.shares_memory(dst.data, b)
            b[...] = a

        return NS(start=start, wait=wait)

    def call(kernel, *, out_shape, grid_spec=None, **kw):
        kw.setdefault("scratch_shapes", ())
        config = grid_spec or NS(num_scalar_prefetch=0, **kw)

        def run(*args):
            nonlocal point
            outputs = [np.empty(o.shape, o.dtype) for o in
                       (out_shape if isinstance(out_shape, tuple) else (out_shape,))]
            sizes.append(sum(np.prod(v.shape) * np.dtype(v.dtype).itemsize
                             for v in config.scratch_shapes if hasattr(v, "dtype")))
            scalar = list(map(Ref, args[:config.num_scalar_prefetch]))

            def view(spec, array):
                if spec.shape is None:
                    return Ref(array)
                index = spec.index_map(*point, *scalar)
                return Ref(array[tuple(i if d is None else slice(i*d, (i+1)*d)
                                       for i, d in zip(index, spec.shape, strict=True))])

            outs = config.out_specs
            for point in product(*(range(n) for n in config.grid)):
                inputs = [view(s, a) for s, a in zip(config.in_specs, args[len(scalar):], strict=True)]
                dest = [view(s, a) for s, a in zip(outs if isinstance(outs, tuple) else (outs,),
                                                   outputs, strict=True)]
                semantics = getattr(kw.get("compiler_params"), "dimension_semantics", ())
                # The legacy raw projection carries its accumulator over an ordered grid axis.
                if not point[-1] or semantics[-1:] != ("arbitrary",):
                    scratch = []
                    for v in config.scratch_shapes:
                        if hasattr(v, "dtype"):
                            buf = np.zeros(v.shape, v.dtype)
                        else:
                            shape = () if callable(v) else v
                            buf = np.arange(np.prod(shape, dtype=int)).reshape(shape) + len(scratch)*100
                        scratch.append(Ref(buf))
                kernel(*scalar, *inputs, *dest, *scratch)
                assert not any(pending.values())
            return tuple(outputs) if isinstance(out_shape, tuple) else outputs[0]
        return run

    def loop(start, end, fn, state):
        for i in range(start, end):
            state = fn(np.int32(i), state)
        return state

    def dot(a, b, **kw):
        return a.astype(kw.get("preferred_element_type", np.float32)) @ b.astype(np.float32)

    jnp = NS(**vars(np))
    jnp.bfloat16 = np.float16  # Storage width only. RMS tests use actual BF16 rounding.
    jnp.bincount = lambda a, length: np.bincount(a, minlength=length)
    jnp.zeros_like = lambda a: np.zeros_like(a).view(Array)
    jnp.dot = dot
    lax = NS(fori_loop=loop, cond=lambda pred, a, b, *args: (a if pred else b)(*args),
             div=np.floor_divide, rem=np.remainder, rsqrt=lambda x: 1 / np.sqrt(x),
             Precision=NS(DEFAULT=0, HIGHEST=1), bitcast_convert_type=lambda a, t: a.view(t))
    tpu = NS(VMEM=lambda shape, dtype: NS(shape=shape, dtype=dtype),
             SemaphoreType=NS(DMA=lambda shape: shape), make_async_copy=dma,
             CompilerParams=NS, PrefetchScalarGridSpec=NS)
    pl = NS(pallas_call=call, ANY="any", program_id=lambda i: np.int32(point[i]), tpu=tpu,
            when=lambda pred: lambda fn: fn() if pred else None,
            ds=lambda start, size: slice(start, start+size),
            BlockSpec=lambda shape=None, index_map=None, **kw: NS(shape=shape, index_map=index_map))
    jax = NS(numpy=jnp, lax=lax, nn=NS(sigmoid=lambda x: 1 / (1 + np.exp(-x)),
                                      silu=lambda x: x / (1 + np.exp(-x))),
             ShapeDtypeStruct=tpu.VMEM, experimental=NS(pallas=pl))
    for name, obj in (("jax", jax), ("jax.numpy", jnp), ("jax.experimental", jax.experimental),
                      ("jax.experimental.pallas", pl)):
        monkeypatch.setitem(sys.modules, name, obj)
    return NS(env=dict(jnp=jnp, jax=jax, lax=lax, pl=pl, pltpu=tpu), copies=copies, sizes=sizes)


@pytest.mark.parametrize("m", [1, 4])
@pytest.mark.parametrize("dtype", [np.float32, np.float16, np.uint8])
def test_sparse_dma(sdk, m, dtype):
    flash = definitions("flash_attn_fp8_kv", "_reset", "_update", **sdk.env)
    decode = definitions("primitives", "swar_e4m3fn_decode_jax", **sdk.env)
    kernel = definitions(SPARSE, "_sparse_gathered_attn", "_sparse_panels", "sparse_indexer_attn",
                         tile_size=lambda arch: 256, default_kv_tile=lambda *args: 256,
                         **vars(flash), **vars(decode), **sdk.env)
    assert inspect.signature(kernel.sparse_indexer_attn).parameters["fuse_gather"].default is True
    rng = np.random.default_rng(917)
    q = rng.normal(size=(1, m, 6, 256)).astype("f")
    source = rng.normal(size=(1, 2, 150, 8, 256)).astype("f")
    source[:, :, 0] = np.nan
    if dtype == np.uint8:
        scales = np.repeat([16., 32.], 4)[:, None]
        source = swar_e4m3fn_pack(source*scales)
        decoded = swar_e4m3fn_unpack(source)/scales
    else:
        source = bf16_fence_np(source).astype(dtype) if dtype == np.float16 else source
        decoded = source.astype("f")
    ids = np.broadcast_to(np.arange(4, 528), (1, m, 524)).copy()
    ids[..., -3:] = -1
    ids[..., 128:132] = -1
    if m > 1:
        ids[:, 1] = -1
    blocks, valid = kernel._sparse_panels(ids, 150, 256)
    assert blocks.min() == 0 and blocks.max() < 150
    np.testing.assert_array_equal(valid.reshape(1, m, -1)[..., :524], ids >= 0)
    assert not valid[..., -1, 12:].any()
    out = kernel._sparse_gathered_attn(q, source, ids, "v6e", False)
    assert np.isfinite(out).all()
    assert sdk.copies == [(8, 256)] * (2*m*3*64)
    assert sdk.sizes == [2*64*8*256*source.itemsize + 8*(256+2*128)*4]
    for i, h in product(range(m), range(6)):
        idx = ids[0, i]
        idx = idx[idx >= 0]
        if not len(idx):
            assert not out[0, i, h].any()
            continue
        bank = decoded[0, h//3]
        scores = bank[idx//4, idx%4] @ q[0, i, h] / 16
        prob = np.exp(scores - scores.max())
        ref = prob @ bank[idx//4, 4 + idx%4] / prob.sum()
        np.testing.assert_allclose(out[0, i, h], ref, atol=1e-5, rtol=0)


def test_staged_runtime():
    for name in ("train_emit", "kernels/" + SPARSE, "kernels/" + MOE):
        assert f"selkie/backends/tpu_pallas/{name}.py" in stage_remote._EXPLICIT_ALLOWLIST


@pytest.mark.parametrize("cap", [64, 128])
def test_exact_route_ownership(sdk, cap):
    moe = definitions(MOE, "_packed_routes", "_round_up", **sdk.env)
    counts = [0, 1, 7, 32, 63, 64, 65, 96, 97, 128, 129, 0, 259]
    flat = np.random.default_rng(917).permutation(np.repeat(np.arange(len(counts)), counts))
    total, expert, start, length, pos, padded = moe._packed_routes(flat, len(counts), cap)
    assert total[0] == sum((n+cap-1)//cap for n in counts)
    assert len(np.unique(pos)) == len(flat) and pos.max() < padded
    j = base = 0
    for e, n in enumerate(counts):
        np.testing.assert_array_equal(pos[flat == e], base + np.arange(n))
        for off in range(0, n, cap):
            assert (expert[j], start[j], length[j]) == (e, base+off, (min(cap, n-off)+7)//8*8)
            j += 1
        base += (n+7)//8*8
    assert not length[j:].any()
    with pytest.raises(ValueError):
        moe._packed_routes(flat, len(counts), 96)


def test_persistent_panel_reuse(sdk):
    moe = definitions(MOE, "_packed_routes", "_round_up", "_packed_vmem_bytes",
                      "_project_packed_tpu", "_decode_rhs", "_decode_panel_meta",
                      _bf16_dot=sdk.env["jnp"].dot, **sdk.env)
    assert moe_panel_tiles("v6e", "q4_g64", 1536, 2048, True) == (1024, 1024)
    cost = moe._packed_vmem_bytes
    assert cost("q4_g64", 1024, 1024, 2048, 128, False) == 3276800 < 16 << 20
    assert cost("q4_g64", 1024, 1024, 1024, 128, False) == 2752512
    assert cost("bf16", 1024, 1024, 32768, 64, True) < 16 << 20
    assert 16 << 20 < cost("bf16", 1024, 1024, 32768, 128, True) < 32 << 20
    w = NS(codec="bf16", tile_k=128, tile_n=128, arch="v6e", dn_shape=None,
           vmem_limit_bytes=None, group_size=64)
    ids = np.repeat(np.arange(5), [128, 8, 65, 0, 129])
    panels = np.ones((5, 1, 2, 128, 128), np.float16)
    panels *= np.arange(1, 6)[:, None, None, None, None]
    for cap, chunks in ((64, 8), (128, 5)):
        routes = moe._packed_routes(ids, 5, cap)
        x = np.zeros((routes[-1], 256), np.float16)
        x[routes[-2]] = 1
        sdk.copies.clear()
        out = moe._project_packed_tpu(x, panels, np.ones((2, 5)), routes, w, False, cap)
        assert sdk.sizes[-1] == cost("bf16", 128, 128, 256, cap, False)
        assert sdk.copies.count((128, 128)) == chunks*2
        np.testing.assert_array_equal(out[routes[-2]], np.broadcast_to((ids[:, None]+1)*256, (len(ids), 128)))


def test_fused_packed_tail(sdk):
    moe = definitions(MOE, "_packed_routes", "_round_up", "_packed_vmem_bytes",
                      "_project_packed_tpu", "_decode_rhs", "_decode_panel_meta",
                      _bf16_dot=sdk.env["jnp"].dot, **sdk.env)
    w = NS(codec="bf16", tile_k=128, tile_n=256, arch="v6e", dn_shape=(1, 128, 128),
           vmem_limit_bytes=None, group_size=64)
    routes = moe._packed_routes(np.zeros(113, dtype=np.int32), 1, 128)
    panels = np.zeros((1, 2, 128, 256), np.float16)
    panels[0, 0, :, :128] = panels[0, 0, :, 128:] = panels[0, 1, :, :128] = np.eye(128)
    x = np.ones((routes[-1], 128), np.float16)
    y = moe._project_packed_tpu(x, panels, np.ones((2, 1)), routes, w, False, 128)
    assert sdk.sizes == [moe._packed_vmem_bytes("bf16", 128, 256, 128, 128, True)]
    np.testing.assert_allclose(y[:113, :128], 1/(1+np.exp(-1)), atol=.001)
    assert not y[:113, 128:].any()


@pytest.mark.parametrize("codec,mode", [("bf16", "w4a16"), ("q4_g64", "w4a16"),
                                         ("q4_g64", "w4a8"), ("nvfp4", "w4a16"), ("nvfp4", "w4a8")])
def test_raw_projection_pipeline(sdk, codec, mode):
    moe = definitions(MOE, "_project", "_bf16_weight", "_unpack", "fp16_u16_to_fp32_jax",
                      "e2m1_to_fp32_jax", swar_e4m3fn_decode_jax=swar_e4m3fn_unpack,
                      _bf16_dot=sdk.env["jnp"].dot, _int_dot=lambda a, b: a.astype("i") @ b.astype("i"),
                      quantize_int8=lambda x: (x.astype("b"), np.ones(len(x), "f")), **sdk.env)
    assert inspect.signature(moe._project).parameters["pipeline_dma"].default is True
    x = np.ones((16, 320), np.float32)
    weights = np.ones((1, 17, 320), np.float32)
    if codec == "q4_g64":
        scale = np.ones((1, 17, 5), np.float16)
        weights = np.full((1, 17, 40), 0x11111111, np.uint32), scale, scale*0
    if codec == "nvfp4":
        weights = (np.full((1, 17, 40), 0x22222222, np.uint32),
                   swar_e4m3fn_pack(np.ones((1, 17, 20))), np.array([2688.]))
    args = x, weights, np.array([0, 1]), 8, 128, codec, mode, False
    y = moe._project(*args)
    np.testing.assert_array_equal(y[:8], 320)
    np.testing.assert_array_equal(y[8:], 0)
    assert len(sdk.copies) == 3 * {"bf16": 2, "nvfp4": 3, "q4_g64": 4}[codec]
    np.testing.assert_array_equal(y, moe._project(*args, pipeline_dma=False))


@pytest.mark.parametrize("caps", [(0., 0.), (1.7, 0.), (0., 2.), (1.7, 2.)])
def test_swiglu_derivative(sdk, caps):
    a, b, g = np.random.default_rng(917).normal(size=(3, 7, 11))
    ca, cb = caps

    def loss(x, y):
        gate = ca*np.tanh(x/ca) if ca else x
        up = cb*np.tanh(y/cb) if cb else y
        return g * gate * up / (1 + np.exp(-x))

    da, db = train.fused_swiglu_bwd(a, b, g, gate_cap=ca, up_cap=cb)
    h = 1e-5
    np.testing.assert_allclose(da, (loss(a+h, b)-loss(a-h, b))/(2*h), atol=1e-9)
    np.testing.assert_allclose(db, (loss(a, b+h)-loss(a, b-h))/(2*h), atol=1e-9)


def test_two_output_swiglu(sdk):
    args = np.random.default_rng(917).normal(size=(3, 64, 512)).astype("f")
    expected = train.fused_swiglu_bwd(*args, gate_cap=2.)
    actual = train._swiglu_bwd_pallas(*args, gate_cap=2.)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("residual", [True, False])
def test_rms_spike(sdk, residual):
    rng = np.random.default_rng(917)
    x, g, r = rng.normal(size=(3, 2, 7, 4096)).astype("f")
    x[..., 0] *= 100
    x = bf16_fence_np(x)
    w = rng.normal(size=4096).astype("f")
    dx, dw = train.fused_rmsnorm_residual_bwd(x, w, g, d_residual=r if residual else None)
    assert dx.dtype == dw.dtype == np.float32
    z = x.astype("d")
    inv = 1 / np.sqrt(np.mean(z*z, -1, keepdims=True) + 1e-6)
    du = g.astype("d") * w
    ref = du*inv - z * np.mean(z*du, -1, keepdims=True)*inv**3
    np.testing.assert_allclose(dx, ref + (r if residual else 0), atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(dw, (g*z*inv).sum((0, 1)), atol=3e-5, rtol=2e-6)


@pytest.mark.parametrize("interleaved", [True, False])
@pytest.mark.parametrize("scale", [2., (8., 1., 4., 8192)])
def test_rope_adjoint(sdk, interleaved, scale):
    x, dy = np.random.default_rng(917).normal(size=(2, 2, 5, 3, 18))
    pos = np.arange(10).reshape(2, 5)
    dx = train.fused_rope_bwd(dy, pos, 16, scaling=scale, interleaved=interleaved)
    y = train._rotary(x, pos, 16, scaling=scale, interleaved=interleaved)
    np.testing.assert_allclose(np.vdot(dx, x), np.vdot(dy, y), atol=1e-12)
    np.testing.assert_array_equal(dx[..., 16:], dy[..., 16:])


def test_vjp_defaults_and_dual_admission():
    moe_fn = definitions(MOE, "ragged_gmm_moe")
    assert inspect.signature(moe_fn.ragged_gmm_moe).parameters["max_chunk_rows"].default is None
    for fn in (train.rms_projection_vjp, train._routed_swiglu_vjp):
        assert inspect.signature(fn).parameters["fused_epilogue"].default is True
    gate = train.can_fuse_tpu_dual_gemm
    for m in (512, 2048, 4096, 8192, 32768):
        gated = gate(m, 4096, 4096)
        assert not gated["eligible"] and gated["geometry_eligible"]
        assert gated["reason"] == "xla_separate_faster_on_v6e"
        plan = gate(m, 4096, 4096, allow_unverified=True)
        assert plan["eligible"] and plan["live_vmem_bytes"] == 5 << 20
        assert plan["split_k"] == 1 and plan["partial_rw_bytes"] == 0
        assert not gate(m, 4096, 4096, vmem_budget_bytes=(5 << 20)-1, allow_unverified=True)["eligible"]
    assert not gate(2048, 4096, 16384, allow_unverified=True)["eligible"]
    for opts in (dict(arch="v5e"), dict(split_k=2), dict(tile_k=128)):
        assert not gate(2048, 4096, 4096, allow_unverified=True, **opts)["eligible"]
    assert gate(2048, 4096, 4096, split_k=2, allow_unverified=True)["partial_rw_bytes"] > 0
    assert not gate(64, 4096, 4096, allow_unverified=True)["eligible"]
    assert not gate(2048, 4097, 4096, allow_unverified=True)["eligible"]


def test_dual_ownership_and_fallback(sdk):
    rng = np.random.default_rng(917)
    g, x, w = (rng.integers(-2, 3, s).astype(np.float16)
               for s in ((512, 768), (512, 512), (768, 512)))
    # Default path stays on XLA separate GEMMs (no Pallas launch).
    gx, gw = train.fused_linear_dx_dw_pallas(g, x, w)
    assert sdk.sizes == [] and sdk.copies == []
    dx, dw = train.fused_linear_dx_dw_pallas(g, x, w, allow_unverified=True)
    rx, rw = train.fused_linear_dx_dw_pallas(g, x, w, vmem_budget_bytes=1, allow_unverified=True)
    sx, sw = train.fused_linear_dx_dw_pallas(g, x, w, split_k=2, allow_unverified=True)
    assert sdk.sizes == [train.can_fuse_tpu_dual_gemm(512, 512, 768, allow_unverified=True)["live_vmem_bytes"]]
    assert len(sdk.copies) == 2 * (2 + 2*3*2 + 2 + 1)
    np.testing.assert_array_equal(gx, rx)
    np.testing.assert_array_equal(gw, rw)
    np.testing.assert_array_equal(dx, rx)
    np.testing.assert_array_equal(dw, rw)
    np.testing.assert_array_equal(dx, sx)
    np.testing.assert_array_equal(dw, sw)
    assert dx.shape == x.shape and dw.shape == w.shape


def test_local_phase_b_script():
    path = stage_remote._ROOT / "pass2_bench.py"
    if not path.exists():
        pytest.skip("Phase B driver is intentionally local to the benchmark worktree")
    py_compile.compile(str(path), doraise=True)
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "torch"
        if isinstance(node, ast.Import):
            assert all(a.name.split(".")[0] != "torch" for a in node.names)
