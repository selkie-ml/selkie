"""Pass 5 numerical contracts and execution of the real Pallas loops on CPU."""
import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from selkie.algebra.layout import check_memory_bounds
from selkie.backends.tpu_pallas import train_emit as train
from selkie.backends.tpu_pallas.kernels.flash_attn_train import flash_attn_train
from selkie.numpy_ref import quantize_int8
from selkie.tests.test_tpu_v6e_pass2 import ROOT, definitions, sdk  # noqa: F401
from selkie.tests.test_tpu_v6e_pass3 import dense_kernel, moe_kernel, q4

DRIVER = ROOT.parents[2] / "pass5_bench.py"
HAS_JAX = importlib.util.find_spec("jax") is not None


@pytest.fixture
def bench():
    if not DRIVER.exists():
        pytest.skip("external pass5_bench.py driver not in checkout")
    spec = importlib.util.spec_from_file_location("pass5_bench", DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference(q, k, v, dy, window):
    group = q.shape[1]//k.shape[1]
    t, d = q.shape[-2:]
    q, k, v, dy = (a.astype(np.float64) for a in (q, k, v, dy))
    k, v = (a.repeat(group, axis=1) for a in (k, v))
    lag = np.arange(t)[:, None] - np.arange(t)
    live = (lag >= 0) & (lag < (window or t))
    score = np.where(live, (q @ k.swapaxes(-2, -1))/np.sqrt(d), -np.inf)
    peak = score.max(-1, keepdims=True)
    p = np.exp(score-peak)
    lse = peak + np.log(p.sum(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    y = p @ v
    dp = dy @ v.swapaxes(-2, -1)
    ds = p*(dp-(p*dp).sum(-1, keepdims=True))/np.sqrt(d)

    def reduce(a):
        return a.reshape(len(a), -1, group, t, d).sum(2)

    return (y, ds @ k, reduce(ds.swapaxes(-1, -2) @ q), reduce(p.swapaxes(-1, -2) @ dy)), lse[..., 0]


def flash_run(sdk, q, k, v, dy, **opts):
    record = {}

    class VJP:
        def __init__(self, fn):
            self.fn = fn

        def defvjp(self, forward, backward):
            self.forward, self.backward = forward, backward

        def __call__(self, *args):
            y, saved = self.forward(*args)
            assert len(saved) == 5
            record["lse"] = saved[-1]
            padded = np.zeros_like(y)
            padded[:, :, :q.shape[2], :q.shape[3]] = dy
            record["grad"] = self.backward(saved, padded)
            return y

    sdk.env["jax"].custom_vjp = VJP
    y = flash_attn_train(q, k, v, **opts)
    grads = tuple(a[:, :, :q.shape[2], :q.shape[3]] for a in record["grad"])
    return (y, *grads), record["lse"]


@pytest.mark.parametrize("t,d,window,qt,kt,interpret", [
    (16, 7, None, 128, 128, True), (32, 32, 1, 128, 256, False),
    (149, 16, 19, 128, 256, False), (259, 128, 139, 256, 128, False),
    (264, 21, None, 128, 128, False), (68, 129, 17, 256, 256, True)])
@pytest.mark.parametrize("bf", [True, False])
def test_flash_online_and_transpose(sdk, t, d, window, qt, kt, interpret, bf):
    rng = np.random.default_rng(5)
    args = [rng.standard_normal((1, h, t, d), dtype=np.float32) for h in (4, 2, 2, 4)]
    expected, stats = reference(*args, window)
    result, ls = flash_run(sdk, *args, window=window, q_tile=qt, k_tile=kt,
                           bf16_matmul=bf, interpret=interpret)
    assert ls.shape == (1, 4, t + (-t % qt))
    assert np.isneginf(ls[..., t:]).all()
    np.testing.assert_allclose(ls[..., :t], stats, rtol=1e-5, atol=1e-5)
    for a, b in zip(result, expected, strict=True):
        assert np.isfinite(a).all()
        assert np.linalg.norm(a-b) <= 1e-3*np.linalg.norm(b)+2e-5
    if not interpret:
        assert sdk.copies and max(sdk.sizes) < 8 << 20


@pytest.mark.parametrize("field,bad", [(1, np.inf), (2, np.nan)])
def test_flash_masked_poison_and_stability(sdk, field, bad):
    rng = np.random.default_rng(93)
    args = [rng.standard_normal((1, h, 150, 16), dtype=np.float32) for h in (4, 2, 2, 4)]
    args[0] *= 80
    args[1] *= 8
    opts = dict(window=7, bf16_matmul=False)
    clean, ls = flash_run(sdk, *args, **opts)
    assert np.isfinite(ls[:, :, :150]).all()
    args[field][0, 1, 126, 0] = bad
    dirty, _ = flash_run(sdk, *args, **opts)
    for i, (x, y) in enumerate(zip(clean, dirty)):
        mask = np.zeros(x.shape[:-1], bool)
        if i < 2:
            mask[:, 2:, 126:133] = True
        else:
            mask[:, 1:, 120:133] = True
        assert np.isnan(y[mask]).all()
        np.testing.assert_array_equal(y[~mask], x[~mask])


def test_flash_guards_and_dispatch(sdk, monkeypatch):
    q = np.ones((1, 4, 16, 8), np.float32)
    for opts in (dict(q_tile=0), dict(k_tile=64), dict(window=-2),
                 dict(q_tile=2048, k_tile=2048), dict(bf16_matmul="unknown")):
        with pytest.raises(ValueError):
            flash_attn_train(q, q, q, **opts)
    with pytest.raises(ValueError):
        flash_attn_train(q, q[:, :3], q[:, :3])
    seen = []

    def capture(q, k, v, **opts):
        seen.append((q.shape, k.shape, opts))
        return q
    monkeypatch.setattr(train, "flash_attn_train", capture)
    for kv in (4, 8):
        inputs = [np.broadcast_to(np.float32(1), (4, 2048, 128*h)) for h in (16, kv, kv)]
        train._gqa(inputs, dict(H=16, KV=kv, HD=128, window=512), use_flash_train=True,
                   q_tile=128, k_tile=256, bf16_matmul=True)
        assert seen[-1] == ((4, 16, 2048, 128), (4, kv, 2048, 128),
                            dict(window=512, q_tile=128, k_tile=256, bf16_matmul=True, interpret=False))


@pytest.mark.skipif(not HAS_JAX, reason="requires JAX Pallas interpreter")
@pytest.mark.parametrize("bf", [False, True])
def test_real_vjp(bf):
    import jax
    import jax.numpy as jnp
    rng = np.random.default_rng(213)
    args = [rng.standard_normal((1, h, 141, 32), dtype=np.float32) for h in (2, 1, 1, 2)]
    ref, _ = reference(*args, 31)
    q, k, v, dy = map(jnp.asarray, args)
    y, pull = jax.vjp(lambda *a: flash_attn_train(*a, window=31, bf16_matmul=bf,
                                                 interpret=jax.default_backend() != "tpu"), q, k, v)
    for actual, expected in zip((y, *pull(dy)), ref, strict=True):
        assert np.linalg.norm(np.asarray(actual)-expected)/np.linalg.norm(expected) <= 1e-3


def launchers(sdk):
    dense = dense_kernel(sdk, [])
    stream = definitions("w8a8_dense", "_decode_stream", "w8a8_fused_decode",
                         **sdk.env, check_memory_bounds=check_memory_bounds, quantize_int8=quantize_int8,
                         _int_dot=lambda a, b: a.astype(np.int32) @ b.astype(np.int32))
    moe = moe_kernel(sdk)
    q4_api = definitions("ragged_gmm_moe", "q4_fused_decode", **sdk.env,
                         _q4_panel_dot=moe._q4_panel_dot, _decode_stream=stream._decode_stream)
    return dense, stream.w8a8_fused_decode, moe, q4_api.q4_fused_decode


@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize("m", [1, 16, 64])
def test_w8_fused_multistage(sdk, count, m):
    dense, launch, _, _ = launchers(sdk)
    rng = np.random.default_rng(7)
    x = rng.standard_normal((m, 256), dtype=np.float32)
    shapes = [(256, 256), (768, 256), (256, 384)] if count == 3 else (
        [(768, 256), (256, 384)] if count == 2 else [(384, 256)])
    pairs = []
    for n, k in shapes:
        w = rng.integers(-90, 90, (2, n, k), np.int8)
        a = w.reshape(2, n//128, 128, k//128, 128).transpose(0, 1, 3, 4, 2)
        pairs.append((dense.PackedW8A8Weight(a, n, k, "v6e", 128, 128, 1),
                      rng.random((2, n), dtype=np.float32)/512))

    def project(a, idx):
        w, s = pairs[idx]
        codes, scale = quantize_int8(a)
        data = w.data[1].transpose(0, 3, 1, 2).reshape(w.n, w.k)
        return (codes.astype(np.int32) @ data.T).astype(np.float32)*(scale[:, None]*s[1])

    kwargs = {}
    a = x
    if count == 3:
        kwargs = dict(residual=x, norm=np.ones(256, np.float32))
        skip = x + project(a, 0)
        a = skip*(1/np.sqrt((skip*skip).mean(1, keepdims=True)+1e-5))
    if count > 1:
        gate, up = np.split(project(a, -2), 2, axis=1)
        a = sdk.env["jax"].nn.silu(gate)*up
    ref = project(a, -1)
    if count == 3:
        ref += skip
    actual = launch(x, pairs, np.int32(1), **kwargs)
    np.testing.assert_array_equal(actual, ref)
    assert len(sdk.copies) == sum(n*k//128**2 for n, k in shapes)
    if count > 1:
        guarded = launch(x, pairs, 1, guard_rounding=True, **kwargs)
        np.testing.assert_array_equal(guarded, ref)
        # N=256 cuts F=384 halfway through a panel, like N=4096 at F=14336.
        wide = [(dense.PackedW8A8Weight(w.data.reshape(2, w.n//256, 2, w.k//128, 128, 128)
                                          .transpose(0, 1, 3, 4, 2, 5)
                                          .reshape(2, w.n//256, w.k//128, 128, 256),
                                        w.n, w.k, "v6e", 256, 128, 1), s) for w, s in pairs]
        np.testing.assert_array_equal(launch(x, wide, 1, guard_rounding=True, **kwargs), ref)
    with pytest.raises(ValueError, match="VMEM"):
        launch(x, pairs, 1, vmem_budget=1024, **kwargs)
    with pytest.raises(ValueError, match="layer_idx"):
        launch(x, pairs, 2, **kwargs)


@pytest.mark.parametrize("mode", ["w4a16_factored_q_pipelined", "w4a8_int8_fast_pipelined",
                                  "w4a16_mxu_pipelined"])
def test_q4_stream_and_moe(sdk, mode):
    _, _, moe, launch = launchers(sdk)
    rng = np.random.default_rng(7)
    gu, down = q4(512, 512, 3, rng), q4(512, 256, 3, rng)
    banks = [moe.pack_moe_weights_tpu(a, tile_n=128, tile_k=256).gu_panels for a in (gu, down)]
    x = rng.integers(-3, 4, (16, 512)).astype(np.float32)
    actual = launch(x, banks, 2, mode=mode, tile_k=256)
    assert len(sdk.copies) == 12

    def project(a, raw):
        words = raw[0][2]
        codes = ((words[..., None] >> (4*np.arange(8, dtype=np.uint32))) & 15)
        rhs = (codes.reshape(len(words), -1).astype(np.float32)-8)/128
        if mode.startswith("w4a8"):
            a, sx = quantize_int8(a)
            return (a.astype(np.float32) @ rhs.T)*sx[:, None]
        return a.astype(np.float16).astype(np.float32) @ rhs.T

    g, u = np.split(project(x, gu), 2, axis=1)
    ref = project(sdk.env["jax"].nn.silu(g)*u, down)
    np.testing.assert_allclose(actual, ref, atol=2e-5)
    for opts in (dict(tile_k=128), dict(tile_k=0), dict(tile_k=256, mode="bad")):
        with pytest.raises(ValueError):
            launch(x, banks, 0, **opts)
    with pytest.raises(ValueError, match="VMEM"):
        launch(x, banks, 1, mode=mode, tile_k=256, vmem_budget=100)
    packed = moe.pack_moe_weights_tpu(gu, down, arch="v6e", tile_n=256, tile_k=256, fuse_multitile=True)
    ids = np.arange(32, dtype=np.int32).reshape(16, 2) % 3
    args = x, packed, ids, np.full(ids.shape, .5, np.float32)
    base = "w4a8_int8_fast" if mode.startswith("w4a8") else "w4a16_factored_q_fast"
    expected = moe.ragged_gmm_moe(*args, q4_decode=base)
    sdk.copies.clear()
    result = moe.ragged_gmm_moe(*args, q4_decode=mode)
    assert sdk.copies.count((72, 512)) == sdk.copies.count((40, 512)) == 6
    assert np.linalg.norm(result-expected)/np.linalg.norm(expected) < 1e-3
    for probe in ("_fast_unpack_only", "_dma_only", "_dot_only"):
        assert np.isfinite(moe.ragged_gmm_moe(*args, q4_decode=probe)).all()


def test_flash_fast_carriers_and_dot_count(sdk, bench):
    rng = np.random.default_rng(7)
    args = [rng.standard_normal((1, h, 61, 32), dtype=np.float32) for h in (2, 1, 1, 2)]
    expected, lse = reference(*args, 12)
    dots, transfers = [], []
    jnp, tpu = sdk.env["jnp"], sdk.env["pltpu"]
    dot, dma = jnp.dot, tpu.make_async_copy

    def record_dot(a, b, **kwargs):
        dots.append((a.dtype, b.dtype, kwargs["preferred_element_type"]))
        return dot(a, b, **kwargs)

    def record_copy(src, dst, sem):
        transfers.append((src.shape, src.data.dtype, dst.data.dtype))
        return dma(src, dst, sem)

    jnp.dot, tpu.make_async_copy = record_dot, record_copy
    actual, ls = flash_run(sdk, *args, window=12, bf16_matmul="bf16_fast")
    assert len(dots) == 2*(2+3+4)
    assert all(a == b == jnp.bfloat16 and acc == np.float32 for a, b, acc in dots)
    assert transfers and all(a == b == (np.float32 if shape[0] == 16 else jnp.bfloat16)
                             for shape, a, b in transfers)
    assert ls.dtype == np.float32
    # The simulator substitutes FP16 for BF16 storage. Compare against
    # unrounded FP64 attention and check the log base independently.
    np.testing.assert_allclose(ls[..., :61]*np.log(2), lse, atol=.003)
    for a, b in zip(actual, expected, strict=True):
        assert a.dtype == np.float32 and np.linalg.norm(a-b)/np.linalg.norm(b) < .01
    dots.clear()
    flash_run(sdk, *args, window=12, bf16_matmul="bf16_comp")
    assert len(dots) == 3*18
    assert set(bench.FAST) == {(q, k, "bf16_fast") for q in (256, 512) for k in (256, 512)}


def test_gqa_nonfinite_diagnostics(bench):
    bench.np = np
    ref = [np.ones((2, 3), np.float32) for _ in range(4)]
    candidate = [a.copy() for a in ref]
    candidate[0][0, 0] = np.nan
    candidate[0][1, 0] = np.inf
    candidate[1] *= 2
    info = bench.json_safe(bench.gqa_check(candidate, ref))
    assert not info["finite"] and not info["within_1e_3"]
    assert info["tensors"]["O"] == dict(nan_count=1, inf_count=1, max_abs=1.)
    assert info["rel_l2"] == dict(O=None, dQ=1., dK=0., dV=0.)
    assert bench.gqa_check(ref)["finite"]


def test_moe_dma_descriptors_and_blockspec(sdk):
    rng = np.random.default_rng(89)
    moe = moe_kernel(sdk)
    gu, down = q4(1536, 512, 3, rng), q4(512, 768, 3, rng)
    weights = moe.pack_moe_weights_tpu(gu, down, arch="v6e", tile_n=768, tile_k=512, fuse_multitile=True)
    ids = np.arange(22, dtype=np.int32).reshape(11, 2) % 3
    args = (rng.standard_normal((11, 512), dtype=np.float32), weights, ids, np.full(ids.shape, .5, np.float32))
    dma = sdk.env["pltpu"].make_async_copy
    descriptors = []

    def track(*args):
        op = dma(*args)
        calls = []
        descriptors.append(calls)

        def invoke(name):
            calls.append(name)
            getattr(op, name)()
        return NS(start=lambda: invoke("start"), wait=lambda: invoke("wait"))

    sdk.env["pltpu"].make_async_copy = track
    for base, shifted, pipelined in (("w4a16_factored_q_fast", "w4a16_factored_q_shift",
                                      "w4a16_factored_q_pipelined"),
                                     ("w4a8_int8_fast", "w4a8_int8_shift", "w4a8_int8_fast_pipelined")):
        ref = moe.ragged_gmm_moe(*args, q4_decode=base)
        np.testing.assert_array_equal(moe.ragged_gmm_moe(*args, q4_decode=shifted), ref)
        moe.ragged_gmm_moe(*args, q4_decode=pipelined)
    ref = moe.ragged_gmm_moe(*args, q4_decode="w4a16_mxu_pipelined")
    assert descriptors and all(descriptors)
    descriptors.clear()
    for chunk in (256, 512):
        y = moe.ragged_gmm_moe(*args, q4_decode="w4a16_mxu_fast", k_chunk=chunk)
        assert np.linalg.norm(y-ref)/np.linalg.norm(ref) < .001
    assert not descriptors


def test_driver_and_receipts(bench):
    text = subprocess.check_output([sys.executable, "-S", str(DRIVER), "--help"], text=True)
    assert all(key in text for key in bench.SECTIONS)
    assert "jax" not in vars(bench)
    for b in bench.BATCHES:
        assert {"fused_ffn", "fused_o_ffn", "fast_scan", "fast_unrolled", "fast_layer_idx"} <= set(
            dict(bench.decode_cases("decode_32l", b, 32)))
        assert set(bench.PIPE) <= set(dict(bench.decode_cases("decode_q4", b, 32)))
        for tile in (2048, 4096):
            q4_cases = dict(bench.decode_cases("decode_q4", b, 32, tile_n=tile))
            assert {f"{name}_n{tile}" for name in ("w4a16_factored_q_fast", "w4a16_mxu",
                                                   "w4a16_mxu_pipelined_o_ffn")} <= q4_cases.keys()
        assert {"fast_unrolled_n4096", "fused_o_ffn_n4096"} <= set(
            dict(bench.decode_cases("decode_32l", b, 32, tile_n=4096)))
    proto = NS(ListFields=lambda: [(NS(name="a"), np.int64(9))])
    compiled = NS(cost_analysis=lambda: [dict(size=np.float32(5), bad=np.nan)],
                  memory_analysis=lambda: NS(temp_size_in_bytes=np.int32(5)))
    assert bench.json_safe(proto) == {"a": 9}
    assert json.loads(json.dumps(bench.analysis(compiled), allow_nan=False)) == {
        "cost_analysis": [dict(size=5, bad=None)], "memory_analysis": dict(temp_size_in_bytes=5)}
    assert bench.analysis(NS(memory_analysis=lambda: None))["cost_analysis"] is None


def test_mosaic_and_backend_imports():
    paths = list(ROOT.rglob("*.py")) + ([DRIVER] if DRIVER.exists() else [])
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "torch"
            if isinstance(node, ast.Import):
                assert all(item.name.split(".")[0] != "torch" for item in node.names)
            if (path.name in {"flash_attn_train.py", "ragged_gmm_moe.py", "w8a8_dense.py", DRIVER.name}
                    and isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "bitcast_convert_type"):
                target = ast.unparse(node.args[1])
                assert target in ("jnp.float32", "jnp.uint32") or (
                    target == "jnp.uint16" and ast.unparse(node.args[0]) == "x")


def test_counter_lifecycle(bench, sdk, tmp_path, monkeypatch):
    from contextlib import nullcontext
    from selkie.backends.tpu_pallas import counter_capture as capture

    # Redirect the profiler root to the pytest workspace and exercise the
    # actual capture/normalization/cleanup code with a decoded plane fixture.
    monkeypatch.setattr(capture, "Path", lambda p: tmp_path if str(p) == "/dev/shm" else Path(p))
    directories = []

    def start(directory):
        path = Path(directory)
        directories.append(path)
        assert path.stat().st_mode & 0o777 == 0o700
        (path / "test.xplane.pb").write_bytes(b"test")

    plane = dict(name="/device:TPU:0", event_metadata={"1": {"name": "MXU op"}},
                 stat_metadata={"2": {"name": "mxu_utilization_pct"}},
                 lines=[dict(events=[dict(metadata_id=1, duration_ps=2500000,
                                          stats=[dict(metadata_id=2, double_value=70.)])])])
    monkeypatch.setattr(capture, "decode_xspace_pb", lambda data: dict(planes=[plane], errors=[]))
    bench.capture = capture
    bench.jax = sdk.env["jax"]
    bench.jax.__version__ = "mock"
    bench.jax.devices = lambda: [NS(device_kind="cpu")]
    bench.jax.block_until_ready = lambda x: x
    bench.jax.profiler = NS(start_trace=start, stop_trace=lambda: None, TraceAnnotation=lambda _: nullcontext())
    bench.jax.jit = lambda fn: NS(lower=lambda *args: NS(compile=lambda: fn))
    suite = bench.Suite(tmp_path / "report.json")

    def broken():
        raise ValueError("candidate failed")

    def compiled():
        return 1

    compiled.cost_analysis = lambda: [dict(flops=4)]
    bench.counter_case(suite, "first", broken)
    bench.counter_case(suite, "second", lambda: (compiled, ()))
    first, second = json.loads(suite.path.read_text())["counters"]
    assert first["error"] == "ValueError: candidate failed"
    assert second["event_metadata_sample"] == ["MXU op"]
    assert second["stat_metadata"] == ["mxu_utilization_pct"]
    assert second["top_records"][0]["mxu_pct"] == 70
    assert second["top_records"][0]["gpu_us"] == 2.5
    assert second["record_count"] == 1 and second["record_summary"]["totals"]["gpu_us"] == 2.5
    assert second["memory_analysis"] is None and second["cost_analysis"][0]["flops"] == 4
    assert second["trace_dir_wiped"] and second["xplane_bytes"] == 4
    assert len(directories) == 1 and not directories[0].exists()

    def stop():
        raise RuntimeError("profile failure")

    bench.jax.profiler.stop_trace = stop
    bench.counter_case(suite, "third", lambda: (compiled, ()))
    assert len(directories) == 2 and not directories[1].exists()
    assert suite.data["counters"][-1]["error"] == "RuntimeError: profile failure"


def test_live_shape_admission(sdk, bench):
    dense, w8, _, w4 = launchers(sdk)
    seen = []

    def inspect_launch(fn, *, grid_spec, out_shape, compiler_params, **options):
        assert grid_spec.num_scalar_prefetch == 1
        assert 16 << 20 <= compiler_params.vmem_limit_bytes <= 48 << 20
        assert grid_spec.scratch_shapes[0].shape[0] == 2
        seen.append(options["name"])
        return lambda *_: np.empty(out_shape.shape, out_shape.dtype)

    sdk.env["pl"].pallas_call = inspect_launch
    x = np.ones((64, 4096), np.float32)
    opts = dict(residual=x, norm=x[0])
    for tile in (1024, 2048, 4096):
        banks = [np.broadcast_to(np.uint32(0), (32, n//tile, k//1024, 144, tile))
                 for n, k in bench.SHAPES[1:]]
        assert w4(x, banks, 31, **opts).shape == x.shape
    for tile in (2048, 4096):
        pairs = []
        for n, k in bench.SHAPES[1:]:
            if tile == 4096:
                for batch in bench.BATCHES:
                    options = {}
                    rows = batch + (-batch % 8)
                    assert dense._resolve_tiles(batch, n, k, True, "v6e", rows, tile, 2048, 1, None,
                                                scaled=True, allow_wide_k=True,
                                                compiler_options=options) == (rows, tile, 2048)
                    assert 16 << 20 < options["vmem_limit_bytes"] <= 48 << 20
            data = np.broadcast_to(np.int8(1), (32, n//tile, k//2048, 2048, tile))
            pairs.append((dense.PackedW8A8Weight(data, n, k, "v6e", tile, 2048, 1), np.ones((32, n))))
        assert w8(x, pairs, 31, **opts).shape == x.shape
    assert seen == ["q4_stream_3"]*3 + ["w8a8_stream_3"]*2
    panels = np.arange(3*4*2*8*128).reshape(3, 4, 2, 8, 128)
    np.testing.assert_array_equal(bench.widen_q4(panels), np.concatenate(
        (panels[:, ::2], panels[:, 1::2]), axis=-1))


def test_compact_counter_totals_and_limit(bench):
    from selkie.backends.tpu_pallas.counter_capture import normalize_xprof_op

    records = [normalize_xprof_op(dict(name=f"op{i}", gpu_us=i, bytes_accessed=i*2,
                                       flops=i*3, model_flops=i*4, dma_stall_pct=i % 2))
               for i in range(1, 31)]
    profile = dict(records=records, trace_dir_wiped=True, planes=["/host:CPU", "/device:TPU:0"],
                   metadata=[dict(plane="/host:CPU", event_metadata=["host"], stat_metadata=["host"]),
                             dict(plane="/device:TPU:0", event_metadata=[f"event{i}" for i in range(43000)],
                                  stat_metadata=["power(W)", "bytes_accessed"])])
    row = bench.compact_profile(profile)
    assert "records" not in row and "metadata" not in row
    assert row["record_count"] == 30 and row["event_metadata_count"] == 43000
    assert len(row["event_metadata_sample"]) == 5 and row["trace_dir_wiped"]
    assert row["stat_metadata"] == ["bytes_accessed", "power(W)"]
    assert [r["gpu_us"] for r in row["top_records"]] == list(range(30, 15, -1))
    assert row["record_summary"]["totals"] == dict(gpu_us=465., bytes_accessed=930,
                                                   expected_ops=1395, model_flops=1860)
    assert row["record_summary"]["nonzero_counts"]["mem_stall_pct"] == 15
    assert len(json.dumps(row, allow_nan=False)) < 25000


def test_fast_masked_nonfinite_and_exp_control(sdk):
    rng = np.random.default_rng(47)
    args = [rng.standard_normal((1, h, 257, 32), dtype=np.float32) for h in (2, 1, 1, 2)]
    opts = dict(window=17, q_tile=256, k_tile=256)
    fast, _ = flash_run(sdk, *args, bf16_matmul="bf16_fast", **opts)
    control, _ = flash_run(sdk, *args, bf16_matmul="bf16_fast_exp", **opts)
    for a, b in zip(fast, control, strict=True):
        assert np.linalg.norm(a-b)/np.linalg.norm(b) < .001
    args[2][:, :, 239, 3] = np.nan
    dirty, _ = flash_run(sdk, *args, bf16_matmul="bf16_fast", **opts)
    for a, b in zip(fast[:2], dirty[:2], strict=True):
        assert np.isnan(b[:, :, 239:256]).all()
        np.testing.assert_array_equal(a[:, :, :239], b[:, :, :239])
        np.testing.assert_array_equal(a[:, :, 256:], b[:, :, 256:])


def test_wider_weight_values(bench):
    qkv = np.arange(3*2*8*128).reshape(3, 2, 8, 128)
    pair = np.arange(14*2*8*128).reshape(14, 2, 8, 128)
    logical = lambda a: a.transpose(0, 3, 1, 2).reshape(-1, 16)
    for q4 in (False, True):
        weights = (None, None, qkv, pair) if q4 else (None, None, (qkv, None), (pair, None))
        _, _, first, widened = bench.wider_weights(weights, q4)
        if not q4:
            first, widened = first[0], widened[0]
        assert first is qkv
        assert widened.shape == (7, 2, 8, 256)
        np.testing.assert_array_equal(logical(pair), logical(widened))


def test_guard_replays_half_step_only(sdk):
    dense, launch, _, _ = launchers(sdk)
    identity = np.eye(128, dtype=np.int8)
    up = identity.copy()
    up[0, 0] = 2
    # Identical gates and a 2:1 up ratio put all but one down input at
    # code 63.5. A zero input has no near ties.
    gu = np.stack((identity, up))[None, :, None]
    down = identity[None, None, None]
    pairs = [(dense.PackedW8A8Weight(bank, n, 128, "v6e", 128, 128, 1), np.ones((1, n), np.float32))
             for bank, n in ((gu, 256), (down, 128))]
    for value, copies in ((0., 3), (1., 6)):
        x = np.full((1, 128), value, np.float32)
        sdk.copies.clear()
        guarded = launch(x, pairs, 0, guard_rounding=True)
        assert len(sdk.copies) == copies
        np.testing.assert_array_equal(guarded, launch(x, pairs, 0))
