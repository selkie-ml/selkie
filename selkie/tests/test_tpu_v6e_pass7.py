"""Pass 7 offline numerical, storage, profiling and driver contracts."""
import ast
import importlib.util
import inspect
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from selkie.backends.tpu_pallas import train_emit
from selkie.backends.tpu_pallas.counter_capture import (
    MIN_RATE_DEVICE_DURATION_PS, normalize_xprof_op, summarize_sustained_xprof_metrics,
)


def test_sustained_rates():
    def op(name, ps, size, **kwargs):
        return normalize_xprof_op(dict(name=name, gpu_us=9., device_duration_ps=ps,
                                       bytes_accessed=size, **kwargs))

    short = op("pulse", MIN_RATE_DEVICE_DURATION_PS-1, 201326592,
               flops=10000, peak_teraflops_per_second=800)
    # The actual Pass 6 copy-start event was slightly longer than 1 ns.
    marker = op("%copy-start.6 = (f32[4,2048,2048], ...) copy-start(...)", 1250, 201326592)
    assert 201326592/1250*1000 == pytest.approx(161061273.6)
    assert short.gpu_us == marker.gpu_us == 9
    assert short.dram_bw_gbs is marker.dram_bw_gbs is short.tensor_unit_pct is None
    explicit = op("pulse", 40, 2, memory_bandwidth_gbs=1., mxu_utilization_pct=4)
    assert (explicit.dram_bw_gbs, explicit.tensor_unit_pct) == (1., 4.)
    assert op("at_floor", 1000, 123).dram_bw_gbs == 123.
    rows = [short, marker, explicit, op("dot", 2e6, 2_800_000, mxu_utilization_pct=90),
            op("read", 8e6, 8_000_000, mxu_utilization_pct=10),
            op("impossible", 1e6, 4_000_000), normalize_xprof_op(dict(name="wrapper", gpu_us=300))]
    s = summarize_sustained_xprof_metrics(rows, peak_hbm_gbs=1600, top_n=1)
    assert (s["op_count"], s["filtered_sub_floor_count"], s["above_peak_count"]) == (7, 3, 1)
    assert s["total_duration_us"] == 10 and s["total_bytes_accessed"] == 10_800_000
    assert s["sustained_dram_bw_gbs"] == 1080 and s["duration_filtered_peak_dram_bw_gbs"] == 1400
    with_wait = summarize_sustained_xprof_metrics([rows[3], op("wait", 2e6, 0)])
    assert with_wait["leaf_active_dram_bw_gbs"] == 1400 and with_wait["sustained_dram_bw_gbs"] == 700
    assert s["weighted_tensor_unit_pct"] == 26 and s["max_tensor_unit_pct"] == 90
    assert s["top_bw_ops"][0]["op_name"] == s["top_mxu_ops"][0]["op_name"] == "dot"
    empty = summarize_sustained_xprof_metrics([marker], min_duration_us=0)
    assert empty["sustained_dram_bw_gbs"] is None and empty["filtered_async_count"] == 1


@pytest.mark.parametrize("block", [None, 64])
@pytest.mark.parametrize("raw", [False, True])
def test_scaled_fp8_attention(block, raw):
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels import flash_attn_fp8_kv as flash
    jnp = jax.numpy
    rng = np.random.default_rng(88)
    q = jnp.asarray(rng.standard_normal((1, 3, 4, 128), dtype=np.float32))
    k, v = jnp.asarray(rng.standard_normal((2, 1, 2, 133, 128), dtype=np.float32))
    k = k.at[:, 1].multiply(.1)
    v = v.at[:, 1].multiply(10).at[:, 0, :64].set(0)
    opts = dict(block_size=block, as_bytes=raw)
    kc, ks = flash.quantize_fp8_kv(k, **opts)
    vc, vs = flash.quantize_fp8_kv(v, **opts)
    assert ks.shape == vs.shape == (1, 2, 3 if block else 1, 1)
    assert kc.dtype == (jnp.uint8 if raw else jnp.float8_e4m3fn)
    assert ks[0, 1, 0, 0] < ks[0, 0, 0, 0]/5 and jnp.all(vs > 0)
    kd, vd = [flash.dequantize_fp8_kv(a, scale, block_size=block) for a, scale in ((kc, ks), (vc, vs))]
    for a, b in ((kd, k), (vd, v)):
        assert jnp.linalg.norm(a-b)/jnp.linalg.norm(b) < .032
    for mask in (None, jnp.asarray(rng.random((1, 3, 133)) < .5).at[:, 0].set(False)):
        y = flash.flash_attn_fp8_kv(q, kc, vc, mask, k_scale=ks, v_scale=vs, kv_heads_first=True,
                                    interpret=True, block_size=block, tile_kv=128)
        for i in range(3):
            live = np.arange(133) <= 130+i if mask is None else np.asarray(mask[0, i])
            if not live.any():
                assert not np.any(y[0, i])
                continue
            a = q[0, i].reshape(2, 2, 128)
            logits = a @ kd[0][:, live].swapaxes(-1, -2) * 128**-.5
            expected = jax.nn.softmax(logits) @ vd[0][:, live]
            np.testing.assert_allclose(y[0, i], expected.reshape(4, 128), rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError):
        flash.flash_attn_fp8_kv(q, kc, vc, k_scale=ks, kv_heads_first=True)


def test_legacy_fp8_and_append():
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas import q4_decode as dec
    from selkie.backends.tpu_pallas.kernels import flash_attn_fp8_kv as flash
    jnp = jax.numpy
    x = jax.random.normal(jax.random.key(9), (1, 2, 128, 128))
    ks = jnp.full((1, 2, 1, 1), 1/16)
    k, _ = flash.quantize_fp8_kv(x, scale=ks, as_bytes=True)
    v, _ = flash.quantize_fp8_kv(x, scale=ks/2, as_bytes=True)
    q = x[:, :, :1].swapaxes(1, 2)
    mask = jnp.ones((1, 1, 128), bool)
    opts = dict(interpret=True, kv_heads_first=True, tile_kv=128)
    ref = flash.flash_attn_fp8_kv(q, k, v, mask, **opts)
    y = flash.flash_attn_fp8_kv(q, k, v, mask, k_scale=ks, v_scale=ks/2, **opts)
    np.testing.assert_allclose(y, ref)
    cache = jnp.stack((k, v))[None]
    scales = jnp.stack((ks, ks/2))
    updated = dec.append_kv(cache, 0, 15, jnp.zeros((2, 1, 2, 128)), scales)
    np.testing.assert_array_equal(updated, cache.at[..., 15, :].set(0))
    for backend in ("xla", "chunked", "pallas"):
        out = dec.decode_attention(q.swapaxes(1, 2), cache[0], 15, scales, backend=backend, interpret=True)
        changed = cache.at[..., 16:, :].set(127)
        other = dec.decode_attention(q.swapaxes(1, 2), changed[0], 15, scales, backend=backend, interpret=True)
        assert np.isfinite(out).all()
        np.testing.assert_array_equal(out, other)


def test_chunked_prefix_and_block_scale_append():
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas import q4_decode as dec
    from selkie.backends.tpu_pallas.kernels import flash_attn_fp8_kv as flash
    jnp = jax.numpy
    plane = jax.random.normal(jax.random.key(8), (2, 1, 1, 1024, 128))
    plane = plane.at[..., 512:, :].multiply(3.)
    codes, scales = jax.vmap(lambda a: flash.quantize_fp8_kv(a, block_size=512))(plane)
    q = plane[0, :, :, :4]
    token = plane[..., 700, :]
    updated = dec.append_kv(codes[None], 0, 550, token, scales)
    np.testing.assert_array_equal(updated[0, ..., 550, :], codes[..., 700, :])
    decoded = jax.vmap(flash.dequantize_fp8_kv)(codes, scales).astype(jnp.bfloat16)
    for pos in (24, 811):
        out = dec.decode_attention(q, codes, pos, scales, backend="chunked")
        ref = dec.decode_attention(q, decoded, pos)
        assert jnp.linalg.norm(out-ref)/jnp.linalg.norm(ref) < .015


def test_qwen_spec_and_router():
    jax = pytest.importorskip("jax")
    from selkie.models.qwen3 import qwen3_30b_a3b
    from selkie.backends.tpu_pallas import q4_decode as dec
    s = dec.QWEN3_30B_A3B
    params = inspect.signature(qwen3_30b_a3b).parameters
    for field in ("layers", "d_model", "n_heads", "kv_heads", "head_dim", "experts", "top_k"):
        assert getattr(s, field) == params[field].default
    assert s.intermediate == params["expert_dim"].default and s.qk_norm and s.layers == 48
    for fp8, kv in ((False, 6 << 30), (True, 3 << 30)):
        sizes = s.storage(64, 1024, fp8=fp8)
        assert sizes["weight_bytes"] == 17_044_389_888 and sizes["kv_bytes_total"] == kv
        assert sizes["resident_bytes"] < 22 << 30
    jnp = jax.numpy
    qkv = jnp.ones((1, 5120))
    q, (key, value) = dec.rope_token(qkv, jnp.int32(0), s, (jnp.full(128, 2.), jnp.full(128, 3.)))
    np.testing.assert_allclose(q, 2., atol=2e-6)
    np.testing.assert_allclose(key, 3., atol=2e-6)
    np.testing.assert_array_equal(value, 1.)
    x = jnp.arange(4.)[:, None]
    ids, scores = dec.route_top_k(x, jnp.arange(128.)[:, None], 8)
    np.testing.assert_array_equal(ids[1], np.arange(127, 119, -1))
    np.testing.assert_allclose(scores.sum(-1), 1., atol=2e-7)
    np.testing.assert_allclose(scores[1], jax.nn.softmax(ids[1].astype(float)), atol=1e-7)


@pytest.fixture(scope="module")
def driver():
    path = Path(os.environ.get("PASS7_BENCH", "pass7_bench.py"))
    if not path.is_file():
        pytest.skip("set PASS7_BENCH to the external driver")
    spec = importlib.util.spec_from_file_location("pass7_bench", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_standalone_driver(driver):
    path = Path(driver.__file__)
    ast.parse(path.read_text())
    help_text = subprocess.check_output([sys.executable, "-BS", str(path), "--help"], text=True)
    assert "roofline,fp8_kv,llama_b4,moe30b,train,counters,all,run2" in help_text


@pytest.mark.parametrize("b,layout,mode,control", [
    (1, "bf16_pair", "w4a16_factored_pair", "w4a16_mxu_pair"),
    (4, "byte_pair", "w4a8_byte_pair", "w4a8_split_u8"),
])
def test_small_moe_decode(driver, b, layout, mode, control):
    pytest.importorskip("jax")
    driver.load_sdk()
    dec = driver.dec
    s = dec.DecodeSpec(2, 512, 4, 2, 128, 256, 1e6, 1e-6, True, 8, 8)
    w = driver.weights(s, layout)
    assert sum(a.nbytes for a in driver.jax.tree.leaves(w)) == s.storage(b, 128)["weight_bytes"]

    class Offline:
        section = "moe30b"
        repeats = 1

    def run(mode, choice=None):
        return driver.stack(Offline(), "fixture", s, w, b, 128, mode, choice=choice, interpret=True)
    ref, history, _ = run(control)
    out, ys, row = run(mode)
    np.testing.assert_allclose(ys, history, rtol=5e-4, atol=1e-5)
    assert row["trace_vs_timed"] == 0 and row["expert_panel_reads"] == 16
    assert driver.compare(out, ref)["rel_l2"] < 5e-4
    if b == 1:
        assert driver.compare(run("w4a16_centered_pair")[0], ref)["rel_l2"] < 5e-4
    fast = run(mode, ("xla", False))[0]
    assert np.isfinite(fast).all() and driver.compare(fast, ref)["rel_l2"] < .03


def test_training_path():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    assert set(train_emit.pass7_training_stages()) == {
        "rms_proj", "rope", "flash_attn", "o_proj_residual", "gate_up_swiglu", "down_residual", "linear_ce"}
    rng = np.random.default_rng(36)
    def matrix(n):
        return jnp.asarray(rng.normal(0, .08, (n, 32)), jnp.bfloat16)
    norm = jnp.ones(32, jnp.bfloat16)
    args = ((norm, matrix(64), matrix(32), norm, matrix(64), matrix(32), matrix(64)),
            matrix(8)[None], jnp.arange(8)[None])
    for opts in ({}, dict(preclean_bwd=True), dict(gate="custom"),
                 dict(preclean_bwd=True, ce_save=False, centered_bf16=True, bf16_dlogits=True,
                      rope_combined=True, gate="pair", bf16_silu=True, block_q_dq=256, block_kv_dkv=256),
                 dict(attention="xla", gate="pair", ce_save="bf16")):
        step = train_emit.build_pass7_training_step(interpret=True, q_tile=128, k_tile=128,
                                                   head_dim=16, window=4, **opts)
        result = jax.jit(step)(*args)
        assert all(np.isfinite(a).all() for a in jax.tree.leaves(result))
        if not opts:
            base = result
        else:
            assert abs(float(result[0])-float(base[0])) <= .01


@pytest.mark.parametrize("raw,block,g", [(False, None, 4), (True, None, 8), (True, 128, 4), (False, 128, 8)])
def test_flash_decode_prefix(raw, block, g):
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels import flash_attn_fp8_kv as flash
    jnp = jax.numpy
    q = jax.random.normal(jax.random.key(1), (1, 2, g, 128))
    kv = jax.random.normal(jax.random.key(2), (2, 1, 2, 389, 128))
    kv = kv.at[:, :, 1].multiply(.3).at[1, :, :, 128:256].multiply(5.)
    codes, scales = jax.vmap(lambda a: flash.quantize_fp8_kv(a, block_size=block, as_bytes=raw))(kv)
    k, v = jax.vmap(lambda a, s: flash.dequantize_fp8_kv(a, s, block_size=block))(codes, scales)

    @jax.jit
    def run(q, codes, scales, pos):
        return flash.flash_attn_fp8_kv_decode(q, *codes, pos, k_scale=scales[0], v_scale=scales[1],
                                              block_size=block, tile_kv=256, interpret=True)

    for pos in (0, 122, 255, 256, 388):
        # A poisoned future V must not leak via 0 * NaN in a partial tile.
        poison = 127 if raw else jnp.nan
        dirty = codes.at[..., pos+1:, :].set(poison)
        result = run(q, dirty, scales, jnp.int32(pos))
        logits = q @ k[..., :pos+1, :].swapaxes(-1, -2) * 128**-.5
        ref = jax.nn.softmax(logits) @ v[..., :pos+1, :]
        assert np.isfinite(result).all()
        assert jnp.linalg.norm(result-ref)/jnp.linalg.norm(ref) < .012


def test_scan_decode_bank_and_xla(driver):
    pytest.importorskip("jax")
    driver.load_sdk()
    jax, jnp = driver.jax, driver.jnp
    _, plane = driver.inputs(driver.dec.LLAMA3_8B, 1, 256)
    codes, scales = driver.quantized(plane, False)
    cache = jnp.stack([codes, codes, codes, codes])
    scales = jnp.stack([scales]*4)
    q = jax.random.normal(jax.random.key(5), (4, 1, 8, 4, 128))
    pair = plane[..., 8, :].astype(jnp.float32)
    args = q, pair, jnp.int32(138), scales, cache
    def run(backend):
        return jax.jit(driver.attention_scan(backend, 256, interpret=True))(*args)
    ref, updated = run("xla")
    for backend in ("pallas_decode", "xla_folded_bf16", "xla_bf16_scores"):
        out, bank = run(backend)
        np.testing.assert_array_equal(updated, bank)
        assert driver.compare(out, ref)["rel_l2"] < .015


def test_recomputed_centered_linear_ce_gradient():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    x = jax.random.normal(jax.random.key(1), (13, 32))*.2
    w = jax.random.normal(jax.random.key(2), (67, 32))*.2
    target = jnp.arange(13)*5
    def ce(x, w):
        return train_emit.tiled_linear_ce_vjp(x, w, target, chunk_size=8, matmul_mode="bf16_fast",
                                             save_logits=False, centered_bf16=True, bf16_dlogits=True)
    def ref(x, w):
        return -jax.nn.log_softmax(x @ w.T)[jnp.arange(len(x)), target].mean()
    loss, grads = jax.value_and_grad(ce, (0, 1))(x, w)
    exact, expected = jax.value_and_grad(ref, (0, 1))(x, w)
    assert abs(loss-exact) < .01
    for a, b in zip(grads, expected):
        assert np.isfinite(a).all() and jnp.linalg.norm(a-b)/jnp.linalg.norm(b) < .01


def test_independent_flash_backward_owners():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    from selkie.backends.tpu_pallas.kernels.flash_attn_train import flash_attn_train
    q, k, v, dy = [jax.random.normal(jax.random.key(i), (1, h, 297, 128))*.25
                   for i, h in enumerate((2, 1, 1, 2))]
    def run(**tiles):
        def apply(*xs):
            return flash_attn_train(*xs, window=91, interpret=True, preclean_bwd=True,
                                    bf16_matmul=False, **tiles)
        y, pull = jax.vjp(apply, q, k, v)
        return y, *pull(dy)
    ref = run()
    tuned = run(block_q=256, block_kv=128, block_q_dq=128, block_kv_dq=256,
                block_q_dkv=512, block_kv_dkv=256)
    for a, b in zip(tuned, ref):
        assert jnp.linalg.norm(a-b)/jnp.linalg.norm(b) < 1e-5


def test_centered_pair_reduction_precision():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import pack_q4_split_pairs, q4_fused_decode
    rng = np.random.default_rng(11)
    words = rng.integers(2**32, size=(1, 1, 2, 72, 128), dtype=np.uint32)
    scale = 1/512
    words[..., 64:, :] = int(np.float16(scale).view(np.uint16)) | (int(np.float16(-8*scale).view(np.uint16)) << 16)
    bank = jnp.asarray(pack_q4_split_pairs(words, 512, "bf16_pair"))
    x = jnp.asarray(rng.standard_normal((4, 1024), dtype=np.float32))
    def run(mode, **kwargs):
        return q4_fused_decode(x, (bank,), 0, tile_k=512, mode=mode, q4_layout="bf16_pair",
                               k_chunk=256, interpret=True, **kwargs)
    ref = run("w4a16_mxu_pair")
    centered = run("w4a16_centered_pair")
    assert centered.dtype == jnp.float32
    assert jnp.linalg.norm(centered-ref)/jnp.linalg.norm(ref) < 5e-5
    np.testing.assert_array_equal(run("w4a16_centered_pair", uniform_symmetric_scale=scale), ref)
