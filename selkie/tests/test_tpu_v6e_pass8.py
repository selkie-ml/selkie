"""Pass 8 CPU interpretation and offline TPU export checks."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from selkie.backends.tpu_pallas import counter_capture as counters, train_emit


def test_calibration_coverage():
    def op(name, ps, **kwargs):
        return counters.normalize_xprof_op(dict(name=name, device_duration_ps=ps, **kwargs))
    capture = dict(trace_dir_wiped=True, host_stall_summary=dict(host_dispatch_overhead_pct=12.8),
                   records=[op("fusion", 2e6, read_bytes=1600000, write_bytes=400000, tensor_unit_pct=10),
                            op("copy-start.1", 3e6, bytes_accessed=1000), op("pallas", 4e6),
                            op("custom-call", 1e6, bytes_accessed=0, raw_bytes_accessed=123),
                            op("copy", 5e5, bytes_accessed=999), op("gather", 2e6, bytes_accessed=9000000)])
    args = dict(workload="decode", device="v6e", logical_bytes_per_step=3000000, peak_hbm_gbs=1600)
    summary = counters.sku_calibration_summary(capture, wall_dev_ms=.004, **args)
    assert summary["logical_bw_gbs"] == 750 and summary["leaf_active_dram_bw_gbs"] == 1000
    assert summary["sustained_dram_bw_gbs"] == pytest.approx(2000/3)
    assert summary["host_dispatch_overhead_pct"] == 12.8 and summary["trace_dir_wiped"]
    assert summary["weighted_tensor_unit_pct"] == summary["max_tensor_unit_pct"] == 10
    assert summary["op_count"] == 6 and summary["filtered_sub_floor_count"] == 1
    assert summary["filtered_async_count"] == summary["above_peak_count"] == 1
    coverage = summary["byte_coverage"]
    assert coverage["missing"]["pallas"]["duration_us"] == 4
    assert coverage["zero"]["custom-call"]["raw_bytes_accessed"] == 123
    assert coverage["above_peak"]["gather"]["bytes_accessed"] == 9000000
    json.dumps(summary, allow_nan=False)
    with pytest.raises(ValueError):
        counters.sku_calibration_summary(capture, wall_dev_ms=0, **args)


BACKENDS = ("v6e_pipelined_bf16", "v6e_pipelined_xla_block", "v6e_batched_kv",
            "v6e_batched_kv_exp2", "v6e_fp8_mxu_batched")
XLA_PROBES = ("xla_fp8_dot_pmask", "xla_folded_pmask_exp2", "xla_folded_pmask_chunked")
NATIVE = ("v6e_fp8_mxu_batched", "xla_fp8_dot_pmask")


@pytest.mark.parametrize("backend", BACKENDS)
def test_tpu_carried_bank_lowering(backend):
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.q4_decode import decode_attention
    from selkie.backends.tpu_pallas.kernels.primitives import lower_to_tpu_mlir

    j = jax.numpy
    shape = jax.ShapeDtypeStruct

    def run(q, cache, scale, idx):
        return decode_attention(q, cache, 4095, scale, layer_idx=idx, tile_kv=1024, backend=backend)

    module = lower_to_tpu_mlir(run, shape((64, 8, 4, 128), j.float32),
                               shape((4, 2, 64, 8, 4096, 128), j.float8_e4m3fn),
                               shape((2, 64, 8, 1, 1), j.float32), shape((), j.int32))
    assert "@tpu_custom_call" in module
    assert "stablehlo.dynamic_slice" not in module


def accuracy(actual, expected, tol=.005, cosine=.9999):
    a, b = [np.asarray(x, np.float32).ravel() for x in (actual, expected)]
    assert np.isfinite(a).all()
    assert np.linalg.norm(a-b)/np.linalg.norm(b) <= tol
    assert np.dot(a, b)/(np.linalg.norm(a)*np.linalg.norm(b)) >= cosine


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("raw,block,g", [(False, None, 4), (True, 128, 8)])
def test_pipelined_bank(backend, raw, block, g):
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels import flash_attn_fp8_kv as flash
    j = jax.numpy
    rng = np.random.default_rng(102)
    q = j.asarray(rng.normal(size=(2, 2, g, 128)), j.float32)
    kv = j.asarray(rng.normal(size=(2, 2, 2, 389, 128)), j.bfloat16)
    kv = kv.at[1, :, :, 128:256].multiply(3)
    codes, scales = jax.vmap(lambda a: flash.quantize_fp8_kv(a, block_size=block, as_bytes=raw))(kv)
    k, v = jax.vmap(lambda a, s: flash.dequantize_fp8_kv(a, s, block_size=block))(codes, scales)

    @jax.jit
    def run(q, cache, scales, i, pos):
        return flash.flash_attn_fp8_kv_decode(q, cache, None, pos, k_scale=scales[0], v_scale=scales[1],
                                              layer_idx=i, block_size=block, backend=backend,
                                              tile_kv=256, interpret=True)

    for pos in (-1, 0, 127, 255, 264, 388):
        dirty = codes.at[..., pos+1:, :].set(127 if raw else j.nan)
        bank = j.stack((j.zeros_like(codes), dirty))
        result = run(q, bank, scales, j.int32(1), j.int32(pos))
        if pos < 0:
            np.testing.assert_array_equal(result, 0.)
            continue
        logits = q @ k[..., :pos+1, :].swapaxes(-1, -2) * 128**-.5
        ref = jax.nn.softmax(logits) @ v[..., :pos+1, :]
        if backend in NATIVE:
            accuracy(result, ref, .09, .995)
        else:
            accuracy(result, ref)


@pytest.mark.parametrize("backend", (*BACKENDS, "xla_folded_pmask", *XLA_PROBES))
def test_full_and_partial_planes(backend):
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas import q4_decode as dec
    from selkie.backends.tpu_pallas.kernels.flash_attn_fp8_kv import quantize_fp8_kv
    j = jax.numpy
    rng = np.random.default_rng(77)
    q = j.asarray(rng.normal(size=(1, 2, 4, 128)), j.bfloat16)
    # Include a coherent component so quantization error remains measurable
    # relative to the mean instead of dominating a near-zero residual.
    kv = j.asarray(rng.normal(size=(2, 1, 2, 256, 128)), j.bfloat16).at[1].add(.5)
    codes, scales = jax.vmap(quantize_fp8_kv)(kv)
    for pos in (132, 255):
        dirty = codes.at[..., pos+1:, :].set(j.nan)
        out = dec.decode_attention(q, dirty, pos, scales, backend=backend, interpret=True, tile_kv=256)
        accuracy(out, dec.decode_attention(q, codes, pos, scales), .015 if backend in NATIVE else .005)
        accuracy(out, dec.decode_attention(q, kv, pos), .015, .999)


@pytest.mark.parametrize("backend", XLA_PROBES)
def test_xla_exp2_and_chunked_bank(backend):
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas import q4_decode as dec
    from selkie.backends.tpu_pallas.kernels.flash_attn_fp8_kv import quantize_fp8_kv
    j = jax.numpy
    q = jax.random.normal(jax.random.key(11), (1, 4, 8, 128))
    kv = jax.random.normal(jax.random.key(12), (2, 1, 4, 512, 128)).astype(j.bfloat16)
    codes, scales = jax.vmap(quantize_fp8_kv)(kv)

    @jax.jit
    def run(q, bank, pos, scale, layer):
        return dec.decode_attention(q, bank, pos, scale, layer_idx=layer, backend=backend, tile_kv=128)

    for pos in (-1, 0, 284, 511):
        dirty = codes.at[..., pos+1:, :].set(j.nan)
        bank = j.stack([j.zeros_like(codes), dirty])
        args = q, bank, j.int32(pos), scales, j.int32(1)
        out = run(*args)
        if pos < 0:
            np.testing.assert_array_equal(out, 0.)
            continue
        ref = dec.decode_attention(q, codes, pos, scales, backend="xla_dequant_ref")
        if backend in NATIVE:
            accuracy(out, ref, .09, .995)
            pallas = dec.decode_attention(q, dirty, pos, scales, backend=NATIVE[0],
                                          tile_kv=512, interpret=True)
            accuracy(out, pallas, .002, .99999)
        else:
            accuracy(out, ref)
    hlo = run.lower(*args).as_text()
    if backend in NATIVE:
        dots = [line for line in hlo.splitlines() if "stablehlo.dot_general" in line]
        assert len(dots) == 2 and all(line.count("f8E4M3FN") == 2 for line in dots)
    if backend.endswith("chunked"):
        assert "stablehlo.while" in hlo and "1x4x512x128xbf16" not in hlo


def test_compact_dispatch_and_fused_rms():
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas import q4_decode as dec
    from selkie.backends.tpu_pallas.kernels import ragged_gmm_moe as moe
    j = jax.numpy
    rng = np.random.default_rng(8)
    x = j.asarray(rng.normal(size=(64, 512)), j.float32)
    router = j.asarray(rng.normal(size=(128, 512))*.1, j.float32)
    ids, p = dec.route_top_k(x, router, 8)
    chosen, scores = dec.route_top_k(x, router, 8, logits_first=True)
    np.testing.assert_array_equal(chosen, ids)
    np.testing.assert_allclose(scores, p, atol=2e-7)
    for routes in (ids, ids[:1], j.zeros_like(ids), ids % 7):
        expected = moe._packed_routes(routes, 128, microtiles=True)
        actual = moe._compact_routes(routes, 128)
        n = int(expected[0][0])
        for index in (0, 1, 2, 4):
            limit = n if index in (1, 2) else None
            np.testing.assert_array_equal(expected[index][:limit], actual[index][:limit])
    words = rng.integers(2**32, size=(1, 1, 1, 72, 128), dtype=np.uint32)
    words[..., 64:, :] = int(np.float16(.001).view(np.uint16))
    bank = j.asarray(moe.pack_q4_split_pairs(words, 512, "bf16_pair"))
    norm = j.linspace(.8, 1.2, 512)
    def call(a, weight):
        return moe.q4_fused_decode(a, (bank,), 0, tile_k=512, q4_layout="bf16_pair",
                                   input_norm=weight, interpret=True)
    accuracy(call(x, norm), call(dec.rms_norm(x, norm, 1e-5), None))


def test_training_variants():
    jax = pytest.importorskip("jax")
    j = jax.numpy
    rng = np.random.default_rng(123)
    def matrix(n):
        return j.asarray(rng.normal(0, .02, (n, 32)), j.bfloat16)
    norm = j.ones(32, j.bfloat16)
    params = (norm, matrix(64), matrix(32), norm, matrix(64), matrix(32), matrix(64))
    args = params, matrix(13)[None], j.arange(13)[None]
    def step(**opts):
        return jax.jit(train_emit.build_pass7_training_step(interpret=True, head_dim=16, window=4,
                                                            ce_chunk=8, **opts))(*args)
    _, exact = step(reference=True)
    def flat(g):
        return np.concatenate([np.asarray(a, np.float32).ravel() for a in jax.tree.leaves(g)])
    for opts in (dict(xla_fused_ce=True, gate="pair", bf16_rms=True, bf16_down=True,
                      rope_combined=True, rope_barrier=False, bf16_silu=True),
                 dict(ce_save=False, centered_bf16=True, bf16_dlogits=True, gate="custom")):
        loss, gradients = step(attention="xla", **opts)
        assert np.isfinite(loss)
        accuracy(flat(gradients), flat(exact), .01, .999)
    assert "block_kv_compute" in train_emit.splash_capabilities()["BlockSizes"]


def test_splash_stacked_gradient():
    jax = pytest.importorskip("jax")
    j = jax.numpy
    rng = np.random.default_rng(40)

    def matrix(n, d=256):
        return j.asarray(rng.normal(0, .55/np.sqrt(d), (n, d)), j.bfloat16)

    norm = j.ones(256, j.bfloat16)
    params = (norm, matrix(512), matrix(256), norm, matrix(1024), matrix(256, 512), matrix(512))
    args = params, matrix(256)[None]*16, j.arange(256)[None]
    masters = jax.tree.map(lambda a: a.astype(j.float32) if a.dtype == j.bfloat16 else a, args)
    exact = train_emit.build_pass7_training_step(reference=True, window=128)
    _, grad_ref = jax.jit(exact)(*masters)
    step = train_emit.build_pass7_training_step(
        interpret=True, window=128, attention="splash_tuned", q_tile=128, k_tile=128,
        block_kv_compute=128, block_kv_dkv_compute=128, block_q_dq=128, block_q_dkv=128,
        xla_fused_ce=True, gate="pair", bf16_silu=True, bf16_rms=True, bf16_down=True,
        rope_combined=True, rope_barrier=False)
    loss, grad = jax.jit(step)(*args)
    assert np.isfinite(loss)

    def flat(tree):
        return np.concatenate([np.asarray(x, np.float32).ravel() for x in jax.tree.leaves(tree)])
    accuracy(flat(grad), flat(grad_ref), .01, .999)


@pytest.fixture(scope="module")
def driver():
    path = Path(os.environ.get("PASS8_BENCH", "pass8_bench.py"))
    if not path.is_file():
        pytest.skip("set PASS8_BENCH to run the external driver test")
    pytest.importorskip("jax")
    spec = importlib.util.spec_from_file_location("pass8_bench", path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    driver.load_sdk()
    return driver


def test_driver(driver):
    driver.cpu_check()


def test_interval_fencing_and_retry(driver, monkeypatch):
    from types import SimpleNamespace
    calls, fences = [], []
    def call():
        calls.append(len(calls)+1)
        return calls[-1]
    # Initial interval is nonpositive. Fifty additional steps take 100 ms.
    clocks = iter([0, 1, 2, 3, 4, 9, 10, 14, 15, 20, 21, 126])
    monkeypatch.setattr(driver, "time", SimpleNamespace(perf_counter_ns=lambda: next(clocks)*10**6))
    monkeypatch.setattr(driver.jax, "block_until_ready", fences.append)
    exe = SimpleNamespace(memory_analysis=lambda: SimpleNamespace(argument_size_in_bytes=23))
    metrics, out = driver.timed(call, 1, exe)
    assert fences == [1, 3, 4, 10, 11, 62] and out == 62
    assert metrics["dev_ms"] == 2 and metrics["t1_ms"] == 5
    assert metrics["compiled_buffer_bytes"] == 23 and metrics["interval_steps"] == 50


def test_attention_selection_by_dot_precision(driver):
    def row(backend, ms, passed=True):
        return dict(model=driver.LLAMA, batch=64, ctx=4096, layers=4, backend=backend,
                    tile_kv=1024, dev_ms=4*ms, per_layer_ms=ms, dequant_ok=passed,
                    vs_dequant=dict(nonfinite=0))
    data = dict(rows=[row("bf16", .1), row("xla_folded_pmask_exp2", .7),
                      row("v6e_batched_kv_exp2", .8), row("xla_folded_pmask_chunked", .5, False),
                      row(driver.NATIVE_XLA, .6, False), row(driver.NATIVE_PALLAS, .4, False)])
    args = data, driver.QWEN, 64, 4096
    assert driver.pick_attention(*args)[0] == "xla_folded_pmask_exp2"
    assert driver.pick_attention(*args, True)[0] == "v6e_batched_kv_exp2"
    assert driver.pick_attention(*args, native=True)[0] == driver.NATIVE_PALLAS


def test_counter_progress_and_atomic_output(driver, monkeypatch, tmp_path, capsys):
    from types import SimpleNamespace
    args = SimpleNamespace(out_dir=tmp_path, prefix="test", repeats=1, peak_hbm_gbs=1600.)
    receipt = driver.Receipt(args, "counters")
    op = counters.normalize_xprof_op(dict(name="fusion", device_duration_ps=2e6, bytes_accessed=200000))

    def fake_capture(*args, **kwargs):
        assert "[xprof] start" in capsys.readouterr().out
        return dict(records=[op]*3, trace_dir_wiped=True)

    monkeypatch.setattr(counters, "capture_live_xprof_trace", fake_capture)
    driver.capture(receipt, lambda: None, "test", dict(dev_ms=.002), 200000)
    line = capsys.readouterr().out
    assert "[xprof] end" in line and "trace_dir_wiped" in line and "op_count" in line
    row = json.loads(receipt.path.read_text())["rows"][0]
    assert row["sku_calibration_summary"]["logical_bw_gbs"] == 100
