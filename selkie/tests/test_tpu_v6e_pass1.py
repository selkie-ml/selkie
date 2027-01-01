"""CPU contracts for the v6e kernels, including their static JAX-free launch logic."""
import ast
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import lru_cache
import io
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace as NS
import weakref

import numpy as np
import pytest

from selkie.algebra.layout import check_memory_bounds, tpu_dense_vmem_bytes
from selkie.backends.tpu_pallas import stage_remote, train_emit as training
from selkie.backends.tpu_pallas.kernels.repack_q4 import _checked_f16_bits
from selkie.lower.tpu_schedule import resolve_vmem_limit
from selkie.ir import OpNode, TensorSpec
from selkie.lower.tpu_plan import lower_tpu_execution_plan, verify_tpu_execution_plan
from selkie.lower.tpu_schedule import (load_tpu_v1, moe_panel_tiles, packed_panel_rows,
                                      resident_moe_buffers)
from selkie.models.qwen3 import qwen3_30b_a3b
from selkie.ops import OpKind
from selkie.target import TPU_HARDWARE_PROFILES
from selkie.tests.graphs import stencil_block


ROOT = Path(training.__file__).parent
PROFILE = TPU_HARDWARE_PROFILES["tpu_v6e_1"]


def declarations(module, *names, **bindings):
    """Execute selected production definitions without importing an unavailable SDK."""
    import math
    path = ROOT / (module + ".py")
    tree = ast.parse(path.read_text())
    wanted = set(names)
    if module == "kernels/ragged_gmm_moe":
        wanted.add("q4_packed_panel_rows")
    tree.body = [n for n in tree.body if getattr(n, "name", None) in wanted]
    assert len(tree.body) == len(wanted)
    env = dict(np=np, jnp=np, math=math, resolve_vmem_limit=resolve_vmem_limit,
               _checked_f16_bits=_checked_f16_bits, **bindings)
    exec(compile(tree, str(path), "exec"), env)
    return NS(**{name: env[name] for name in names})


def test_fused_row_budget_and_overrides():
    from selkie.lower.tpu_schedule import fused_w8a8_rows

    kernel = declarations("kernels/w8a8_dense", "resolve_w8a8_tiles", "_resolve_tiles",
                          tile_size=lambda arch: load_tpu_v1(arch).mxu_dim,
                          load_tpu_v1=load_tpu_v1, fused_w8a8_rows=fused_w8a8_rows,
                          tpu_dense_vmem_bytes=tpu_dense_vmem_bytes, check_memory_bounds=check_memory_bounds)
    resolve = kernel.resolve_w8a8_tiles
    for m, expected in ((1, 8), (9, 16), (30, 32), (64, 64), (65, 64), (128, 128), (512, 256)):
        assert resolve(m, 4096, 4095, fused=True) == (min(expected, 64), 2048, 2048)
        assert resolve(m, 4096, 4095, fused=True, tile_n=256, tile_k=256) == (expected, 256, 256)
    costs = [tpu_dense_vmem_bytes(i, 256, 256, 4096, scaled=True, fused=True) for i in (8, 64)]
    assert costs == [471040, 2736128]
    args = 64, 4096, 4096
    assert resolve(*args, fused=True, tile_m=8)[0] == 8
    assert resolve(*args, fused=True, vmem_budget=costs[1])[0] == 64
    assert resolve(*args, fused=True, vmem_budget=costs[1]-1)[0] == 32
    assert resolve(256, 4096, 8192, fused=True, tile_n=256, tile_k=256)[0] == 128
    assert resolve(*args, fused=True, arch="v5e")[0] == 8
    assert resolve(*args, fused=True, tile_n=512, tile_k=128) == (64, 512, 128)
    for options in (dict(tile_m=7), dict(tile_m=64, vmem_budget=costs[1]-1), dict(vmem_budget=1)):
        with pytest.raises(ValueError):
            resolve(*args, fused=True, **options)
    with pytest.raises(ValueError, match="8192"):
        resolve(8, 128, 8193, fused=True)


def test_verified_carrier_launch():
    model = stencil_block(max_batch=8, layers=1)
    visit, = model.visits
    i = next(i for i, op in enumerate(visit.ops) if op.op is OpKind.Linear)
    dot = visit.ops[i]
    carrier = OpNode("carrier", OpKind.DeferredCarrier, dot.inputs,
                     (TensorSpec("carrier", "bf16", (8, 8, 128)),),
                     attrs=(("g2_guard", True), ("partial_monoid", "max_abs_bits"),
                            ("payload", "x"), ("slice_dep", (0,))))
    ops = (*visit.ops[:i], carrier, replace(dot, inputs=("carrier",)), *visit.ops[i+1:])
    model = replace(model, visits=(replace(visit, ops=ops),))
    i = next(i for i, op in enumerate(model.ops) if op is carrier)
    plan = lower_tpu_execution_plan(model, PROFILE)
    verify_tpu_execution_plan(plan, PROFILE)
    launch = plan.launches[i]
    assert launch.grid == (1, 4, 1)
    assert launch.schedule.tile_m == 64
    assert launch.semantics == ("parallel", "arbitrary", "arbitrary")
    assert launch.vmem_bytes == tpu_dense_vmem_bytes(64, 256, 256, 128, scaled=True, fused=True)
    choices = list(plan.portable.choices)
    choices[i+1] = replace(choices[i+1], tile_m=8)
    old = lower_tpu_execution_plan(model, PROFILE, tuple(choices)).launches[i]
    assert old.grid == (8, 4, 1) and old.semantics[1] == "parallel"


def test_staged_target_tables(tmp_path):
    names = {"apple9", "apple10_cpu_ane", "nvidia_sm75", "nvidia_sm80", "nvidia_sm89", "nvidia_sm90",
             "nvidia_sm100", "nvidia_sm103_mig1g", "tpu_v5e", "tpu_v6e"}
    paths, data = stage_remote.pack_selkie_tarball_bytes(stage_remote._ROOT)
    assert {p for p in paths if not p.endswith(".py")} == {f"selkie/tables/{n}.json" for n in names}
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        archive.extractall(tmp_path, filter="data")
    # Exercise normal target initialization from the archive root, without
    # the standalone package's TPU-only registry or modules cached by pytest.
    subprocess.run([sys.executable, "-B", "-c", """
from pathlib import Path
from selkie import target
from selkie.lower import tpu_plan, tpu_schedule
for module in (target, tpu_plan, tpu_schedule):
    assert Path(module.__file__).is_relative_to(Path.cwd())
"""], cwd=tmp_path, env=dict(os.environ, PYTHONPATH=".", PYTHONNOUSERSITE="1"), check=True)


def test_q4_packed_layout_bytes_and_partial_panel():
    def tiles(n, k=2048, **options):
        return moe_panel_tiles("v6e", "q4_g64", n, k, True, **options)

    assert tiles(1536) == (1024, 1024)
    assert tiles(2048) == (1024, 1024)
    assert tiles(1536, tile_n=512, tile_k=1024) == (512, 1024)
    assert tiles(1536, tile_n=256, tile_k=512) == (256, 512)
    assert tiles(1024) == (1024, 512)
    with pytest.raises(ValueError):
        tiles(1536, tile_n=500)
    row_count = packed_panel_rows("q4_g64", 1024)

    pack = declarations("kernels/ragged_gmm_moe", "_fill_panels")._fill_panels
    rng = np.random.default_rng(917)
    words = rng.integers(0, 2**32, (1, 577, 96), np.uint32)
    scale, bias = (rng.normal(size=(1, 577, 12)).astype(np.float16) for _ in range(2))
    panels = np.zeros((1, 2, 1, row_count, 512), np.uint32)
    pack(panels, (words, scale, bias), "q4_g64", 1024)
    data = panels[0, :, 0].transpose(0, 2, 1).reshape(1024, row_count)
    assert not data[577:].any() and not data[:, 96:128].any() and not data[:, 140:].any()
    for r in range(8):
        for s in range(8):
            np.testing.assert_array_equal((data[:577, r:96:8] >> (4*s)) & 15,
                                          (words[0, :, s::8] >> (4*r)) & 15)
    for shift, meta in ((0, scale), (16, bias)):
        np.testing.assert_array_equal((data[:577, 128:140] >> shift) & 65535, meta[0].view(np.uint16))


def test_qwen_q4_opt_in_packing_and_layout_validation():
    # Pack one expert on the host. Empty routes exercise the production
    # layout checks without entering the Mosaic projection.
    jax = NS(tree_util=NS(register_pytree_node_class=lambda cls: cls),
             ShapeDtypeStruct=type(None), core=NS(Tracer=type(None)))
    moe = declarations("kernels/ragged_gmm_moe", "PackedTpuMoeWeights", "_weight_shape", "_round_up",
                       "_fill_panels", "_packed_vmem_bytes", "pack_moe_weights_tpu", "_packed_moe",
                       "_validate_routes", "_mix",
                       dataclass=dataclass, jax=jax, tile_size=lambda arch: load_tpu_v1(arch).mxu_dim,
                       moe_panel_tiles=moe_panel_tiles, packed_panel_rows=packed_panel_rows)

    def expert(n, k):
        meta = np.ones((1, n, k//64), np.float16)
        return np.zeros((1, n, k//8), np.uint32), meta, -meta

    gu, down = expert(1536, 2048), expert(2048, 768)
    default = moe.pack_moe_weights_tpu(gu, down, arch="v6e")
    narrow = moe.pack_moe_weights_tpu(gu, down, arch="v6e", tile_n=512, tile_k=1024)
    sizes = [w.gu_panels.nbytes + w.dn_panels.nbytes for w in (default, narrow)]
    assert sizes == [3538944, 2949120]
    assert (sizes[0] - sizes[1]) * 128 * 48 == 3.375 * 2**30
    assert narrow.gu_panels.shape == (1, 3, 2, 144, 512)
    assert narrow.dn_panels.shape == (1, 4, 1, 144, 512)

    def validate(bank):
        return moe._packed_moe(np.zeros((1, 2048), np.float32), bank, np.empty((1, 0), np.int32),
                               np.empty((1, 0), np.float32), None, False)

    assert validate(narrow).shape == (1, 2048)
    with pytest.raises(ValueError, match="packed layout"):
        validate(replace(narrow, dn_panels=narrow.dn_panels[:, :-1]))


def test_resident_plan_matches_all_four_scratch_buffers():
    model = qwen3_30b_a3b(layers=1, experts=16, top_k=2, expert_dim=512, max_batch=8)
    plan = lower_tpu_execution_plan(model, PROFILE)
    verify_tpu_execution_plan(plan, PROFILE)
    i = next(i for i, x in enumerate(plan.launches) if x.family == "ragged_gmm_moe")
    launch, stage = plan.launches[i], plan.stages[i]
    assert launch.grid == (1,) and "packed_moe_swiglu_vmem" in launch.schedule.phases
    assert (launch.schedule.tile_m, launch.schedule.tile_n, launch.schedule.tile_k) == (64, 1024, 512)
    assert stage.buffers == launch.schedule.buffers == 2
    assert stage.block_shapes == ((64, 2048), (16, 64, 128), (2, 72, 1024), (64, 2048))
    assert stage.vmem_live_bytes == launch.vmem_bytes == 1900544
    for m, e, k in ((65, 16, 2048), (64, 65, 2048), (64, 16, 4608), (64, 16, 1024)):
        assert resident_moe_buffers(m, e, k, 1024, 512, "q4_g64") is None
    assert resident_moe_buffers(9, 16, 2048, 1024, 512, "q4_g64")[0] == (16, 2048)
    generic = lower_tpu_execution_plan(qwen3_30b_a3b(layers=1), PROFILE).launches[i]
    assert "group_routes" in generic.schedule.phases


def test_cascade_macro_budget():
    k = declarations("kernels/cascade_attn", "_vmem_bytes", "_default_q_macro")
    assert [k._vmem_bytes(q, 128, 1, 0, 512) for q in (128, 256)] == [983040, 1703936]
    for width in (1, 2):
        assert k._default_q_macro("v6e", 512, 128, width, 0, 512) == 256
        assert k._default_q_macro("v6e", 255, 128, width, 8, 512) == 128
        assert k._default_q_macro("v6e", 257, 128, width, 8, 512) == 128
        assert k._default_q_macro("v5e", 512, 128, width, 0, 512) == 128
    assert k._default_q_macro("v6e", 256, 256, 4, 8, 128) == 64
    assert k._default_q_macro("v6e", 256, 256, 2, 8, 6144) == 128


def _loop(lo, hi, fn, state):
    for i in range(lo, hi):
        state = fn(i, state)
    return state


@pytest.fixture
def numpy_jax(monkeypatch):
    def softmax(x):
        u = np.exp(x - x.max(-1, keepdims=True))
        return u / u.sum(-1, keepdims=True)

    def slices(x, start, size, axis):
        return np.take(x, np.arange(start, start+size), axis=axis)

    lax = NS(dynamic_slice_in_dim=slices, fori_loop=_loop, map=lambda fn, xs: np.stack(list(map(fn, xs))))
    jax = NS(numpy=np, nn=NS(softmax=softmax), checkpoint=lambda f: f, lax=lax)
    monkeypatch.setitem(sys.modules, "jax", jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", np)
    return jax


@pytest.mark.parametrize("window", [1, 2, 5, 13])
def test_window_halo_tail_and_gradient(numpy_jax, window):
    rng = np.random.default_rng(917)
    a = dict(H=6, KV=2, HD=3, window=window)
    xs = [rng.normal(size=(2, 17, width)) for width in (18, 6, 6)]
    dy = rng.normal(size=xs[0].shape)

    def run(bounded):
        return training._gqa(xs, a, bounded=bounded, q_tile=4)

    np.testing.assert_allclose(run(True), run(False), atol=1e-12)
    for x in xs:
        def derivative(bounded):
            idx = (0, 3, 2)
            saved = x[idx]
            x[idx] = saved + 1e-5
            plus = (run(bounded) * dy).sum()
            x[idx] = saved - 1e-5
            minus = (run(bounded) * dy).sum()
            x[idx] = saved
            return (plus - minus) / 2e-5
        assert derivative(True) == pytest.approx(derivative(False), abs=1e-8)
    ref = run(False)
    xs[2][:, 2] = np.nan
    y = run(True)
    np.testing.assert_allclose(y[:, :2], ref[:, :2], atol=1e-12)
    np.testing.assert_allclose(y[:, 2+window:], ref[:, 2+window:], atol=1e-12)
    assert np.isnan(y[:, 2:2+window]).all()
    assert 4096 / (512+128-1) > 6.4


@pytest.mark.parametrize("cap,ignored", [(0., False), (.7, False), (.7, True)])
def test_ce_backward_without_a_panel(numpy_jax, cap, ignored, monkeypatch):
    class Custom:
        def __init__(self, fn):
            pass

        def defvjp(self, f, b):
            self.f, self.b = f, b

        def __call__(self, *args):
            loss, saved = self.f(*args)
            return loss, *self.b(saved, np.float32(1))[:3]

    def scan(fn, carry, xs):
        ys = []
        for row in zip(*xs):
            carry, y = fn(carry, row)
            ys.append(y)
        return carry, tuple(map(np.stack, zip(*ys))) if isinstance(y, tuple) else np.stack(ys)

    numpy_jax.custom_vjp = Custom
    numpy_jax.lax.scan = scan
    numpy_jax.lax.map = lambda fn, xs: tuple(map(np.stack, zip(*(fn(x) for x in zip(*xs)))))
    rng = np.random.default_rng(917)
    x, w, b = [rng.normal(size=s).astype(np.float32) for s in ((7, 8), (13, 8), (13,))]
    labels = np.array([0, 12, 7, -100, -100, -100, 5])
    if ignored:
        labels[:] = -100
    args = dict(chunk_size=3, v_tile=5, softcap=cap, bias=b)
    def panel(name, fn, *arrays, interpret):
        return fn(*np.broadcast_arrays(*arrays))
    monkeypatch.setattr(training, "_training_panel", panel)
    before = training.tiled_linear_ce_vjp(x, w, labels, panel_grad=True, **args)
    monkeypatch.setattr(training, "_training_panel", lambda *a, **kw: pytest.fail("expanded panel"))
    after = training.tiled_linear_ce_vjp(x, w, labels, **args)
    for old, new in zip(before, after):
        np.testing.assert_allclose(old, new, atol=1e-6)
        if ignored:
            assert not np.any(new)
    assert not after[1][labels == -100].any()


def _flash(**bindings):
    lax = NS(div=np.floor_divide, fori_loop=_loop, Precision=NS(HIGHEST=None))
    k = declarations("kernels/flash_attn_fp8_kv", "_causal_steps", "_causal_valid",
                     "_causal_attention", "_reset", "_update", lax=lax, **bindings)
    k._update.__globals__["jnp"] = NS(**dict(vars(np), dot=lambda x, y, precision: x @ y))
    return k


def test_triangular_schedule():
    flash = _flash()
    assert 4 * sum(flash._causal_steps(i, 128, 4, 4096, 4096, 256) for i in range(128)) == 4352
    assert 4 * 128 * 16 == 8192
    for m, s, group in ((13, 9, 3), (5, 18, 7), (11, 11, 1), (23, 1, 2)):
        r = np.arange(m * group)
        expected = np.arange(s) <= (s - m + r[:, None] // group)
        for i in range(math.ceil(len(r)/8)):
            live = expected[i*8:(i+1)*8]
            steps = flash._causal_steps(i, 8, group, m, s, 4)
            assert steps == math.ceil(live.any(0).sum()/4)
            for j in range(math.ceil(s/4)):
                mask = flash._causal_valid(i, j, 8, group, m, s, 4)
                block = live[:, j*4:(j+1)*4]
                np.testing.assert_array_equal(mask, np.pad(block, ((0, 8-len(block)), (0, 4-block.shape[1]))))


def test_dma_never_requests_future_keys_and_returns_empty_rows():
    # Replay the actual kernel with small synchronous DMA slots. Track starts
    # separately from waits so an unused speculative transfer also fails.
    class Ref(np.ndarray):
        @property
        def at(self):
            return self

    def copy(src, dst, sem):
        def start():
            assert sem not in pending
            pending.add(sem)
            requests.append(int(src[0, 0]))
            dst[...] = src
        return NS(start=start, wait=lambda: pending.remove(sem))

    def call(fn, **kw):
        assert len(kw["in_specs"]) == 3
        def run(q, k, v):
            out = np.empty_like(q)
            for i in range(6):
                pid[2] = i
                sl = slice(i*8, (i+1)*8)
                scratch = [np.empty(shape, dtype).view(Ref) for shape, dtype in kw["scratch_shapes"][:-2]]
                fn(q[0, 0, sl], k.view(Ref), v.view(Ref), out[0, 0, sl], *scratch,
                   np.arange(2).view(Ref), np.arange(2, 4).view(Ref))
                assert not pending
            return out
        return run

    pid, pending, requests = [0, 0, 0], set(), []
    pl = NS(program_id=pid.__getitem__, when=lambda p: lambda fn: fn() if p else None,
            pallas_call=call, BlockSpec=lambda *x, **kw: None, ANY=None)
    tpu = NS(VMEM=lambda *x: x, SemaphoreType=NS(DMA=tuple), make_async_copy=copy, CompilerParams=NS)
    flash = _flash(pl=pl, pltpu=tpu, jax=NS(ShapeDtypeStruct=lambda *x: x))
    q = np.zeros((1, 1, 48, 8), np.float32)
    cache = np.broadcast_to(np.arange(12, dtype=np.float32)[None, None, :, None], (1, 1, 12, 8))
    v = cache.copy()
    v[:, :, 9] = np.nan
    y = flash._causal_attention(q, cache, v, 8, 3, 16, 10, 4, False)
    assert requests == [0, 0] + [0, 0, 4, 4] * 2 + [0, 0, 4, 4, 8, 8]
    np.testing.assert_array_equal(y[0, 0, :18], 0.)
    np.testing.assert_allclose(y[0, 0, 18:45, 0], np.repeat(np.arange(9)/2, 3))
    assert np.isnan(y[0, 0, 45:]).all()


def test_vmem_sweeps_and_receipt_geometry():
    mib = 1 << 20
    sweeps = declarations("probe_driver", "_vmem_sweeps", MIB=mib)._vmem_sweeps
    assert [sweeps(size*mib) for size in (1, 4, 16, 32768)] == [16384, 4096, 1024, 1]
    with pytest.raises(ValueError):
        sweeps(0)
    tree = ast.parse((ROOT / "cert_perf.py").read_text())
    arms = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Tuple) and len(node.elts) == 3:
            name, fn, _ = node.elts
            if isinstance(name, ast.Constant) and isinstance(fn, ast.Call):
                arms[name.value] = {kw.arg: kw.value.value for kw in fn.keywords if kw.arg}
    for prefix in ("opt_256x512x512", "opt_128x256x512_sk2", "base_64x128x128", "base_64x128x128_sk2"):
        dims = tuple(map(int, prefix.split("_")[1].split("x")))
        assert tuple(arms[prefix]["tile_"+key] for key in "mnk") == dims
        assert arms[prefix].get("split_k", 1) == (2 if prefix.endswith("sk2") else 1)
    for label, kv in (("opt_tile_kv_512", 512), ("base_tile_kv_128", 128),
                      ("fp8_u8_t512", 512), ("bf16_t256", 256)):
        assert arms[label]["tile_kv"] == kv


def test_runner_cached_jit_has_no_episode_operands():
    def leaves(tree):
        if isinstance(tree, dict):
            return leaves(tuple(tree.values()))
        if isinstance(tree, (list, tuple)):
            return [x for item in tree for x in leaves(item)]
        return [tree]

    compiled, owned, traces = [], [], set()
    def jit(fn):
        compiled.append(fn)
        def run(*args, **kwargs):
            traces.add((fn, tuple((x.shape, x.dtype) for x in leaves((args, kwargs)))))
            return fn(*args, **kwargs)
        return run

    def emit(launch, **static):
        assert "weight_scale" not in static
        return lambda x, weight_scale: (x, x * weight_scale)

    jax = NS(tree=NS(leaves=leaves), jit=jit, Array=type("DeviceArray", (), {}))
    runner = declarations("runtime", "TpuBackendRunner", "_compile_kernel", "_host_indices",
                          jax=jax, emit=emit, HostPleTable=object, load_tpu_v1=load_tpu_v1,
                          _require_platform=lambda: None,
                          TpuEpisodeWiper=lambda: NS(quarantined=False, own=owned.extend),
                          contextmanager=contextmanager, lru_cache=lru_cache,
                          lower_to_tpu_mlir=lambda fn, *avals, **kw: kw)
    r = runner.TpuBackendRunner(PROFILE, interpret=True)
    with pytest.raises(RuntimeError):
        r.run("w8a8_dense")
    r._active = True
    def episode(m, dtype, tile):
        x = np.ones(m, dtype)
        scale = np.arange(m, dtype=dtype)
        for step in (1, 2):
            scale += 1
            borrowed, y = r.run("w8a8_dense", x, weight_scale=scale, tile_m=tile)
            assert borrowed is x and owned[-1] is y and all(z is not x for z in owned)
            np.testing.assert_array_equal(y, np.arange(m)+step)
        return weakref.ref(x), weakref.ref(scale)
    refs = episode(8, np.float32, 8)
    assert all(ref() is None for ref in refs)
    episode(16, np.float32, 8)
    episode(16, np.float16, 8)
    episode(16, np.float16, 16)
    assert len(compiled) == 2 and len(traces) == 4
    assert r.compile_and_verify("w8a8_dense")["vmem_limit_bytes"] == PROFILE.tpu.mosaic_limit_bytes
    np.testing.assert_array_equal(runner._host_indices(np.array([2**32, 0, -1])), [-2, 0, -1])


def test_carrier_ownership_and_integer_contraction():
    from selkie.numpy_ref import quantize_int8

    calls, pid = [], [0, 0, 0]

    def quantize(x):
        calls.append(tuple(pid))
        return quantize_int8(x)

    def call(fn, **kw):
        def run(x, w, sw):
            tm, tn = kw["out_specs"][0]
            y = np.empty(kw["out_shape"][0], np.float32)
            scratch = [np.empty(shape, dtype) for shape, dtype in kw["scratch_shapes"]]
            for i, j, p in np.ndindex(kw["grid"]):
                pid[:] = i, j, p
                row, col = slice(i*tm, (i+1)*tm), slice(j*tn, (j+1)*tn)
                fn(x[row], w[j, p], sw[:, col], y[row, col], *scratch)
            return y
        return run

    pl = NS(program_id=pid.__getitem__, when=lambda p: lambda fn: fn() if p else None,
            pallas_call=call, BlockSpec=lambda shape, index: (shape, index),
            ds=lambda start, size: slice(start, start+size))
    tpu = NS(VMEM=lambda *x: x, CompilerParams=NS)
    dense = declarations("kernels/w8a8_dense", "w8a8_dense", "_panel_grid", "_pack_panels",
                         pl=pl, pltpu=tpu, jax=NS(ShapeDtypeStruct=lambda *x: x),
                         PackedW8A8Weight=NS, quantize_int8=quantize,
                         _resolve_tiles=lambda *a, **kw: (a[5], 128, 128),
                         _int_dot=lambda x, w: x.astype(np.int32) @ w.astype(np.int32))
    rng = np.random.default_rng(917)
    x = rng.normal(size=(65, 259)).astype(np.float32)
    w = rng.integers(-127, 128, size=(263, 259), dtype=np.int8)
    scales = rng.random(263, dtype=np.float32)
    packed = NS(n=263, k=259, arch="v6e", split_k=1, tile_n=128, tile_k=128,
                data=dense._pack_panels(w, 3, 3, 128, 128))
    a = dense.w8a8_dense(x, w, weight_scale=scales, tile_m=8)
    assert len(calls) == 9 * 3
    calls.clear()
    b = dense.w8a8_dense(x, packed, weight_scale=scales, tile_m=64)
    assert calls == [(0, 0, 0), (1, 0, 0)]
    codes, sx = quantize_int8(x)
    accum = codes.astype(np.int32) @ w.T.astype(np.int32)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(b, accum.astype(np.float32) * (sx[:, None] * scales))


def test_resident_emit_rejects_incompatible_bank(monkeypatch):
    from selkie.backends.tpu_pallas import emit

    model = qwen3_30b_a3b(layers=1, experts=16, top_k=2, expert_dim=512, max_batch=8)
    plan = lower_tpu_execution_plan(model, PROFILE)
    launch = next(x for x in plan.launches if x.family == "ragged_gmm_moe")
    monkeypatch.setitem(sys.modules, emit.__package__ + ".kernels.primitives", NS(tile_size=lambda arch: 256))
    monkeypatch.setitem(sys.modules, emit.__package__ + ".kernels.ragged_gmm_moe", NS(PackedTpuMoeWeights=NS))
    monkeypatch.setattr(emit, "_kernels", lambda: {launch.family: lambda x, weights, ids, **kw: True})
    fn = emit.emit(launch)
    bank = NS(gu_shape=(16, 1024, 2048), codec="q4_g64", arch="v6e", tile_n=1024, tile_k=512,
              fused_panels=True)
    assert fn(np.empty((64, 2048)), bank, None)
    with pytest.raises(ValueError, match="VMEM"):
        fn(np.empty((65, 2048)), bank, None)
    bank.tile_n = 512
    with pytest.raises(ValueError, match="layout"):
        fn(np.empty((64, 2048)), bank, None)
