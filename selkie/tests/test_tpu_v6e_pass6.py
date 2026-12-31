"""Pass 6 numerical contracts, including CPU execution of production Pallas loops."""
import ast
import importlib.util
import inspect
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from selkie import autodiff as ad
from selkie.backends.tpu_pallas import train_emit as train
from selkie.backends.tpu_pallas.counter_capture import normalize_xprof_op, parse_xprof_trace
from selkie.counters import KernelCounterRecord
from selkie.numeric import bf16_fence_np as bf16
from selkie.tests.test_tpu_pallas import _training_decoder
from selkie.tests.test_tpu_v6e_pass2 import ROOT, definitions, sdk  # noqa: F401
from selkie.tests.test_tpu_v6e_pass3 import q4
from selkie.tests.test_tpu_v6e_pass5 import flash_run, launchers


def relative(a, b):
    return np.linalg.norm(a-b) / max(np.linalg.norm(b), 1e-20)


def test_default_flash_and_emission(sdk, monkeypatch):
    graph = ad.build_training_graph(_training_decoder(), seq_len=512)
    source = train.emit_jax_training_module(graph, None, ad.ShardingPlan())
    module = {}
    exec(compile(ast.parse(source), "<emitted>", "exec"), module)
    for fn in (train.build_jax_training_step, train._build_step, module["build_jax_training_step"],
               module["train_step"], module["_gqa"]):
        assert inspect.signature(fn).parameters["use_flash_train"].default == "auto"
    calls = []

    def capture(q, k, v, **kw):
        calls.append(kw)
        return q

    monkeypatch.setitem(module, "flash_attn_train", capture)
    monkeypatch.setitem(module, "_window_gqa", lambda q, *args, **kw: q)
    attrs = dict(H=2, KV=1, HD=128, window=256)
    xs = [np.ones((1, 512, h*128), np.float32) for h in (2, 1, 1)]

    def run(**kw):
        return module["_run_op"]("GQAAttention", {**attrs, **kw}, (), (), False, xs, ())

    run()
    assert calls.pop() == dict(q_tile=512, k_tile=512, window=256, bf16_matmul="bf16_fast",
                               interpret=False)
    for mode in (True, "bf16_comp", "fp32", "bf16_fast"):
        run(use_flash_train=mode)
        opts = calls.pop()
        assert (opts["bf16_matmul"], opts["q_tile"], opts["k_tile"]) == (mode, 256, 128)
    module["_gqa"]([a.astype(sdk.env["jnp"].bfloat16) for a in xs], attrs, native_bf16=True)
    assert calls.pop()["native_bf16"] is True
    run(use_flash_train=False)
    run(arch="v5e")
    module["_gqa"](xs, attrs, interpret=True)
    module["_gqa"]([a[:, :-1] for a in xs], attrs)
    module["_gqa"]([np.broadcast_to(np.float32(1), (1, 512, h*4096)) for h in (2, 1, 1)],
                   dict(attrs, HD=4096))
    assert not calls


def test_native_flash(sdk):
    rng = np.random.default_rng(11)
    args = [rng.normal(0, .2, (1, h, 128, 128)).astype(np.float16) for h in (2, 1, 1, 2)]
    opts = dict(window=64, bf16_matmul="bf16_fast", interpret=True)
    ref, _ = flash_run(sdk, *args, **opts)
    actual, _ = flash_run(sdk, *args, native_bf16=True, **opts)
    for a, b in zip(actual, ref, strict=True):
        assert a.dtype == np.float16
        np.testing.assert_array_equal(a, b.astype(np.float16))


def custom_vjp(sdk, dy):
    """Expose the production residual and pullback to the reference tests."""
    class Result(tuple):
        def reshape(self, *shape):
            return self[0].reshape(*shape), *self[1:]

    class VJP:
        def __init__(self, fn):
            pass

        def defvjp(self, forward, backward):
            self.forward, self.backward = forward, backward

        def __call__(self, *args):
            out, saved = self.forward(*args)
            return Result((out, self.backward(saved, dy), saved))

    sdk.env["jax"].custom_vjp = VJP


def mxu(sdk):
    calls = []
    # Store rounded values in FP32. Round dot operands and saved pairs to
    # nearest-even BF16, retaining full precision at the accumulator.
    class Accumulator(np.ndarray):
        def astype(self, dtype, *args, **kwargs):
            if dtype == np.float32:
                return bf16(self)
            return super().astype(dtype, *args, **kwargs)

    def dot(a, b, dims, *, precision, preferred_element_type):
        assert dims == (((1,), (0,)), ((), ())) and precision == 0
        assert preferred_element_type == np.float32
        calls.append((a.shape, b.shape))
        return (bf16(a) @ bf16(b)).view(Accumulator)

    def vmap(fn):
        return lambda *args: tuple(map(np.stack, zip(*(fn(*a) for a in zip(*args)))))

    sdk.env["jnp"].bfloat16 = np.float32
    sdk.env["jax"].vmap = vmap
    sdk.env["lax"].dot_general = dot
    return calls


@pytest.mark.parametrize("tile,save", [(5, False), (13, False), (16, True), (13, "bf16")])
@pytest.mark.parametrize("cap,bias", [(0., False), (.7, True)])
def test_fast_ce(sdk, tile, save, cap, bias):
    custom_vjp(sdk, np.float32(1))
    calls = mxu(sdk)
    rng = np.random.default_rng(11)
    x, w, b = [rng.normal(0, .24, shape).astype("f") for shape in ((2, 5, 8), (13, 8), (13,))]
    ids = np.array([[0, 12, 2, -100, 6], [1, 4, 9, 12, 0]], np.int32)
    live = ids != -100
    x[~live] = np.nan
    chunk = ids.size if save == "bf16" else 4
    opts = dict(v_tile=tile, chunk_size=chunk, softcap=cap, bias=b if bias else None, save_logits=save,
                matmul_mode="bf16_fast")
    loss, (dx, dw, db, _, _), saved = train.tiled_linear_ce_vjp(x, w, ids, **opts)
    assert len(calls) == (3 if save else 4)*((ids.size+chunk-1)//chunk)*((13+tile-1)//tile)
    if save == "bf16":
        assert saved[-1].shape == (1, 10, 13) and saved[-1].max() == 0
    z = x[live] @ w.T + (b if bias else 0.)
    scores = cap*np.tanh(z/cap) if cap else z
    p = np.exp(scores-scores.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    idx = np.arange(live.sum()), ids[live]
    assert abs(loss + np.log(p[idx]).mean()) < .001
    p[idx] -= 1
    ds = p/live.sum() * (1-np.tanh(z/cap)**2 if cap else 1)
    for a, ref in ((dx[live], ds @ w), (dw, ds.T @ x[live]), (db, ds.sum(0))):
        assert np.isfinite(a).all() and relative(a, ref) < .006
    assert not dx[~live].any()
    for bad in (-1, 13, 14):
        ids[0, 0] = bad
        assert np.isnan(train.tiled_linear_ce_vjp(x, w, ids, **opts)[0])
    ids[:] = -100
    loss, grads, _ = train.tiled_linear_ce_vjp(x, w, ids, **opts)
    assert loss == 0 and all(not a.any() for a in grads[:3])


@pytest.mark.parametrize("t,d,interleaved,dtype", [(128, 128, False, "f"), (7, 64, False, "f"),
                                                    (7, 128, True, "f"), (128, 128, False, "d")])
@pytest.mark.parametrize("interpret", [True, False])
def test_neox_table_and_pullback(sdk, t, d, interleaved, dtype, interpret):
    rng = np.random.default_rng(19)
    x, dy = rng.normal(size=(2, 2, t, 8, 128)).astype(dtype)
    custom_vjp(sdk, dy)
    sdk.env["pltpu"].roll = np.roll
    scaling = (8., 1., 4., 8192)
    tables = train.precompute_rope_tables(t, d, theta=500000., scaling=scaling)
    freq = 500000. ** (-np.arange(0, d, 2)/d)
    ramp = np.clip((8192*freq/(2*np.pi)-1)/3, 0, 1)
    phase = np.arange(t)[:, None]*freq*(ramp+(1-ramp)/8)
    c, s = np.cos(phase)[:, None], np.sin(phase)[:, None]

    def ref(a, s):
        out = a.copy()
        u, v = (slice(0, d, 2), slice(1, d, 2)) if interleaved else (slice(d//2), slice(d//2, d))
        out[..., u] = a[..., u]*c - a[..., v]*s
        out[..., v] = a[..., u]*s + a[..., v]*c
        return out

    for pallas in (False, True):
        y, (dx, _, _), _ = train.fused_rope_vjp(x, *tables, interleaved=interleaved,
                                                 use_pallas=pallas, interpret=interpret)
        np.testing.assert_allclose(y, ref(x, s), atol=2e-6)
        np.testing.assert_allclose(dx, ref(dy, -s), atol=2e-6)
        np.testing.assert_array_equal(dx[..., d:], dy[..., d:])
    assert bool(sdk.sizes) == (t == d == 128 and dtype == "f")


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("recompute", [False, True])
@pytest.mark.parametrize("caps", [(0., 0.), (.6, .9)])
def test_gate_projection_and_pullback(sdk, fast, recompute, caps):
    rng = np.random.default_rng(90)
    x, scale, w, dy = [rng.normal(0, .4, s).astype("f") for s in ((6, 8), (8,), (10, 8), (6, 5))]
    calls = mxu(sdk)
    inv = 1/np.sqrt((x*x).mean(-1, keepdims=True)+1e-6)
    unit = x*inv
    a = unit*scale
    pair = a @ w.T

    def check_grads(grads, dp):
        dh = dp @ w
        du = dh*scale
        dx = (du-unit*(du*unit).mean(-1, keepdims=True))*inv
        for actual, expected in zip(grads, (dx, (dh*unit).sum(0), dp.T @ a), strict=True):
            assert np.isfinite(actual).all() and relative(actual, expected) < (.015 if fast else 1e-6)

    dp = np.tile(dy, (1, 2))
    custom_vjp(sdk, dp)
    out, grads, _ = train.rms_projection_vjp(x, scale, w, bf16_matmul=fast)
    assert relative(out, pair) < (.005 if fast else 1e-6)
    check_grads(grads, dp)
    assert len(calls) == 3*fast
    calls.clear()
    custom_vjp(sdk, dy)
    out, grads, saved = train.fused_rms_gate_up_swiglu_vjp(
        x, scale, w, bf16_matmul=fast, recompute_pair=recompute, gate_cap=caps[0], up_cap=caps[1])
    assert (saved[-1] is None) == recompute
    assert len(calls) == (3+recompute)*fast
    g, u = np.split(pair, 2, -1)
    sig = 1/(1+np.exp(-g))
    ga, ua = [c*np.tanh(z/c) if c else z for c, z in zip(caps, (g, u))]
    dg, du = [1-np.tanh(z/c)**2 if c else 1. for c, z in zip(caps, (g, u))]
    assert relative(out, ga*sig*ua) < (.01 if fast else 1e-6)
    check_grads(grads, np.concatenate((dy*sig*ua*(dg+ga*(1-sig)), dy*sig*ga*du), -1))


@pytest.mark.parametrize("dtype,mode", [("f", True), ("f", "fp32"), ("d", True)])
def test_projection_dot_inputs(sdk, dtype, mode):
    rng = np.random.default_rng(30)
    x, w, dy = [rng.standard_normal(s).astype(dtype) for s in ((8, 16), (32, 16), (8, 32))]
    calls = mxu(sdk)
    custom_vjp(sdk, dy)
    y, (dx, dw), _ = train.training_linear_vjp(x, w, bf16_matmul=mode)
    fast = dtype == "f" and mode is True
    assert len(calls) == 3*fast
    if fast:
        x, w, dy = map(bf16, (x, w, dy))
    for a, b in ((y, x @ w.T), (dx, dy @ w), (dw, dy.T @ x)):
        np.testing.assert_allclose(a, b, atol=1e-6)


def test_jax_native_training_boundaries():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    rng = np.random.default_rng(83)
    x, s, w = [jnp.asarray(rng.normal(0, .2, shape), jnp.float32)
               for shape in ((8, 16), (16,), (32, 16))]
    for dtype in (jnp.float32, jnp.bfloat16):
        for fn in (train.rms_projection_vjp, train.fused_rms_gate_up_swiglu_vjp):
            y, pull = jax.vjp(lambda a, b, c: fn(a, b, c, bf16_matmul=True, native_bf16=True),
                              x, s, w.astype(dtype))
            assert y.dtype == jnp.bfloat16
            gradients = pull(jnp.ones_like(y))
            assert tuple(g.dtype for g in gradients) == (jnp.float32, jnp.float32, dtype)
            assert all(jnp.isfinite(g).all() for g in gradients)
    ids = jnp.arange(8).at[2].set(-100)

    def ce(a, b, save):
        return train.tiled_linear_ce_vjp(a, b, ids, chunk_size=8, v_tile=32, save_logits=save,
                                         matmul_mode="bf16_fast", softcap=.7)

    run = jax.jit(jax.value_and_grad(ce, (0, 1)), static_argnums=(2,))
    ref, expected = run(x, w, True)
    loss, actual = run(x, w, "bf16")
    np.testing.assert_allclose(loss, ref, atol=1e-6)
    for a, b in zip(actual, expected, strict=True):
        assert relative(np.asarray(a), np.asarray(b)) < .01


@pytest.mark.parametrize("layout,mode", [
    ("bf16_pair", "w4a16_factored_pair"), ("bf16_pair", "w4a16_factored_pair_exact"),
    ("bf16_pair", "w4a16_factored_pair_pipelined"), ("byte_pair", "w4a8_byte_pair_pipelined"),
    ("bf16_pair", "w4a16_mxu_pair"), ("byte_pair", "w4a8_byte_pair"),
    ("byte_pair", "w4a8_split_u8"), ("native_u4", "w4a8_native_u4"),
    ("native_u4", "w4a8_native_i4")])
def test_split_pairs_dense_and_moe(sdk, layout, mode):
    _, _, moe, launch = launchers(sdk)
    split = definitions("ragged_gmm_moe", "pack_q4_split_pairs", "_split_mode", **sdk.env)
    for fn in (launch, moe.pack_moe_weights_tpu):
        fn.__globals__.update(vars(split))
    jnp = sdk.env["jnp"]
    jnp.uint4, jnp.int4 = "u4", "i4"

    def bitcast(words, dtype):
        # Mosaic expands the second-minor axis, low bits first.
        bits = 4 if dtype in ("u4", "i4") else 16 if dtype == jnp.bfloat16 else 8
        pieces = [(words >> i) & ((1 << bits)-1) for i in range(0, 32, bits)]
        lanes = np.stack(pieces, -2).reshape(len(words), -1, words.shape[-1])
        if bits == 16:
            return (lanes << 16).view("f").astype(dtype)
        if bits == 4:
            return np.where((lanes >= 8) & (dtype == "i4"), lanes.astype(int)-16, lanes)
        return lanes.astype(dtype)

    sdk.env["pltpu"].bitcast = bitcast
    rng = np.random.default_rng(62)
    gu, dn = q4(512, 512, 2, rng), q4(512, 256, 2, rng)
    opts = dict(arch="v6e", tile_n=256, tile_k=256, fuse_multitile=True, coarse_panels=True)
    base = moe.pack_moe_weights_tpu(gu, dn, **opts)
    bank = moe.pack_moe_weights_tpu(gu, dn, q4_layout=layout, **opts)
    leaves, metadata = bank.tree_flatten()
    assert bank.tree_unflatten(metadata, leaves).q4_layout == layout
    panel, before = bank.gu_panels, base.gu_panels
    assert panel.dtype == np.uint32 and panel.nbytes == before.nbytes
    assert panel[..., :64, :].nbytes*8 == 4*np.prod(bank.gu_shape)
    np.testing.assert_array_equal(panel[..., 64:, :], before[..., 64:, :])
    codes = moe._unpack_groups(panel[..., :64, :].reshape(-1, 8, 512), mode)
    raw = ((gu[0][..., None] >> (4*np.arange(8, dtype=np.uint32))) & 15).reshape(2, 512, 512)
    offset = 16 if mode in ("w4a16_factored_pair", "w4a16_mxu_pair", "w4a16_factored_pair_pipelined") else 0
    np.testing.assert_array_equal(codes.reshape(raw.shape), raw.swapaxes(1, 2)+offset)
    x = rng.integers(-3, 4, (4, 512)).astype("f")
    integer = mode.startswith("w4a8")
    legacy = "w4a8_int8_fast_pipelined" if integer else "w4a16_mxu_pipelined"
    ref = launch(x, [before], 1, tile_k=512, mode=legacy)
    out = launch(x, [panel], 1, tile_k=512, mode=mode, q4_layout=layout)
    assert relative(out, ref) <= 5e-4
    if mode == "w4a16_mxu_pair":
        wide = q4(256, 1024, 1, rng)
        original = moe.pack_moe_weights_tpu(wide, tile_n=256, tile_k=1024).gu_panels
        packed = split.pack_q4_split_pairs(original, 1024, layout)
        a = np.tile(x, (1, 2))
        expected = launch(a, [original], 0, mode=legacy)
        for chunk in (256, 512, 1024):
            y = launch(a, [packed], 0, mode=mode, q4_layout=layout, k_chunk=chunk)
            np.testing.assert_array_equal(y, expected)
        with pytest.raises(ValueError):
            launch(a, [packed], 0, mode=mode, q4_layout=layout, k_chunk=768)
    if mode == "w4a16_factored_pair":
        # B4 is padded to eight rows. F3 must match external O + RMS2 + F2
        # at both architecture epsilons, even for small residuals.
        def pack(raw):
            base = moe.pack_moe_weights_tpu(raw, tile_n=256, tile_k=256).gu_panels
            return split.pack_q4_split_pairs(base, 256, layout)
        banks = [pack(raw) for raw in (q4(512, 512, 2, rng), gu, dn)]
        kwargs = dict(mode=mode, q4_layout=layout, tile_k=256)
        a, residual = x*.001, x*.0002
        norm = rng.uniform(.7, 1.3, 512).astype("f")
        skip = residual + launch(a, banks[:1], 1, **kwargs)
        for eps in (1e-5, 1e-6):
            z = skip*(1/np.sqrt((skip*skip).mean(-1, keepdims=True)+eps))*norm
            expected = skip + launch(z, banks[1:], 1, **kwargs)
            result = launch(a, banks, 1, residual=residual, norm=norm, rms_eps=eps, **kwargs)
            np.testing.assert_array_equal(result, expected)
    ids = np.arange(8, dtype=np.int32).reshape(4, 2) % 2
    p = np.full(ids.shape, .5, np.float32)
    expected = moe.ragged_gmm_moe(x, base, ids, p, q4_decode="w4a8_int8_fast" if integer else "legacy")
    actual = moe.ragged_gmm_moe(x, bank, ids, p, q4_decode=mode)
    assert relative(actual, expected) <= 5e-4
    with pytest.raises(ValueError, match="layout"):
        moe.ragged_gmm_moe(x, bank, ids, p, q4_decode="legacy")


@pytest.mark.parametrize("ps", [None, 0, 2_000_000])
def test_trillium_rates(ps):
    row = dict(name="dot", gpu_us=4, device_duration_ps=ps, flops=800_000_000,
               model_flops=7, peak_teraflops_per_second=800, bytes_accessed=3_200_000,
               peak_hbm_bw_gigabytes_per_second=1500)
    record = normalize_xprof_op(row)
    assert isinstance(record, KernelCounterRecord)
    assert record.tensor_unit_pct == (50 if ps else 25)
    assert record.dram_bw_gbs == (1600 if ps else 800)
    extra = dict(record.extra_vendor_metrics)
    assert extra["peak_hbm_bw_gbs"] == 1500
    assert extra["dram_bw_pct"] == pytest.approx(100 if ps else 100*800/1500)
    explicit = normalize_xprof_op(dict(row, flop_utilization_pct=0, memory_bandwidth_gbs=42))
    assert (explicit.tensor_unit_pct, explicit.dram_bw_gbs) == (0., 42.)
    for peak in (None, 0, -3, np.nan, np.inf):
        assert normalize_xprof_op(dict(row, peak_teraflops_per_second=peak)).tensor_unit_pct is None


def test_trillium_xspace_stats():
    event = dict(name="mxu", duration_ps=9_000_000,
                 stats=dict(device_duration_ps=1_000_000, flops=0, model_flops=804_000_000,
                            peak_teraflops_per_second=800, bytes_accessed=120_000))
    record, = parse_xprof_trace(dict(name="/device:TPU:0", events=[event]))
    assert record.gpu_us == 9 and record.expected_ops == 804_000_000
    assert record.tensor_unit_pct == 100 and record.dram_bw_gbs == 120
    assert normalize_xprof_op(dict(name="device", device_duration_ps=500_000)).gpu_us == .5
    plane = dict(name="/device:TPU:0", stat_metadata={"7": {"name": "peak_teraflops_per_second"}},
                 stats=[dict(metadata_id=7, double_value=800.)],
                 events=[dict(name="dot", stats=dict(device_duration_ps=500_000, flops=-1,
                                                     model_flops=100_000_000))])
    row, = parse_xprof_trace(plane)
    assert row.tensor_unit_pct == 25.


@pytest.fixture
def bench():
    driver = Path(os.environ.get("PASS6_BENCH", ROOT.parents[2] / "pass6_bench.py"))
    if not driver.exists():
        pytest.skip("set PASS6_BENCH to the external driver")
    spec = importlib.util.spec_from_file_location("pass6_bench", driver)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_driver(bench):
    path = Path(bench.__file__)
    compile(ast.parse(path.read_text()), str(path), "exec")
    help_text = subprocess.check_output([sys.executable, str(path), "--help"], text=True)
    assert bench.SECTIONS == ("roofline", "train", "decode_32l", "decode_q4",
                               "decode_qwen3_8b_w8a8", "decode_qwen3_8b_q4", "moe", "counters")
    assert all(s in help_text for s in bench.SECTIONS)
    for b in bench.BATCHES:
        for tile in (2048, 4096):
            cases = dict(bench.decode_cases("decode_q4", b, 32, tile_n=tile, layout="bf16_pair"))
            assert {c.get("fusion", 0) for c in cases.values()} == {0, 2, 3}
            assert {c["execution"] for c in cases.values()} == {"layer_idx", "indexed_unrolled"}
    assert bench.licm_suspect(.01, 1, .1)
    assert not bench.licm_suspect(1, 1, .1)
    for section in ("decode_q4", "decode_qwen3_8b_q4"):
        cases = dict(bench.focused_q4_cases(section, 64, 32, 4096, "bf16_pair"))
        assert {opts.get("k_chunk", 256) for opts in cases.values()} == {256, 512, 1024}
        assert {opts.get("attn", "xla") for opts in cases.values()} == {"xla", "dot", "bf16_logits"}
        refs = dict(bench.focused_q4_cases(section, 4, 32, 2048, "legacy"))
        assert refs["w4a8_ref"]["mode"] == "w4a8_int8"


def test_driver_parity_and_attention(bench, sdk):
    bench.jnp, bench.jax, bench.lax, bench.np = sdk.env["jnp"], sdk.env["jax"], sdk.env["lax"], np
    bench.jax.tree = type("Tree", (), {"leaves": staticmethod(lambda a: [a])})
    a = np.ones((4, 8), "f")
    refs = {"legacy": a, "w4a8_ref": 2*a}
    result = bench.q4_parity(2*a, refs, "w4a8_byte_pair")
    assert result["vs_legacy"] == 1 and result["vs_w4a8_ref"] == 0 and result["within_5e_4"]
    assert not bench.q4_parity(2*a, refs, "w4a16_factored_pair")["within_5e_4"]
    def dot(x, y, dims, **kw):
        assert dims[1] == ((0, 1), (0, 1))
        y = y.swapaxes(-1, -2) if dims[0][1] == (3,) else y
        return x.astype("f") @ y.astype("f")
    bench.lax.dot_general = dot
    bench.jnp.einsum = lambda spec, x, y, **kw: np.einsum(spec, x.astype("f"), y.astype("f"))
    def softmax(x, axis):
        p = np.exp(x-x.max(axis, keepdims=True))
        return p/p.sum(axis, keepdims=True)
    bench.jax.nn.softmax = softmax
    rng = np.random.default_rng(17)
    q = rng.normal(size=(4, 8, 4, 128)).astype("f")
    kv = rng.normal(size=(2, 4, 8, 64, 128)).astype(np.float16)
    ref = bench.attention(q, kv, 47, "xla")
    for mode in ("dot", "bf16_logits"):
        assert relative(bench.attention(q, kv, 47, mode), ref) < .003


def test_compact_peak_ops(bench):
    records = [normalize_xprof_op(dict(name=f"wrapper{i}", gpu_us=i+2)) for i in range(20)]
    records += [normalize_xprof_op(dict(name="dot", gpu_us=1, mxu_utilization_pct=91)),
                normalize_xprof_op(dict(name="read", gpu_us=.5, memory_bandwidth_gbs=1411))]
    report = bench.compact_profile(dict(records=records, metadata=[]))
    assert report["max_tensor_unit_pct"] == report["max_mxu_pct"] == 91
    assert report["record_summary"]["max_dram_bw_gbs"] == 1411
    assert report["top_compute_records"][0]["op_name"] == "dot"
    assert report["top_bandwidth_records"][0]["op_name"] == "read"
    assert all(r["op_name"].startswith("wrapper") for r in report["top_records"])


def test_qwen_heads(bench, sdk):
    assert bench.QWEN_SHAPES == ((6144, 4096), (4096, 4096), (24576, 4096), (4096, 12288))
    assert bench.QWEN == dict(layers=36, d_model=4096, n_heads=32, kv_heads=8, head_dim=128,
                              intermediate_size=12288, vocab=151936, qk_norm=True, theta=1e6, rms_eps=1e-6)
    bench.jnp, bench.lax, bench.train = sdk.env["jnp"], sdk.env["lax"], train
    bench.lax.dynamic_update_slice = lambda cache, value, start: value
    rng = np.random.default_rng(56)
    qkv = rng.normal(size=(2, 6144)).astype("f")
    scale = rng.uniform(.9, 1.1, (2, 128)).astype("f")
    q, token = bench.rope_update(qkv, np.zeros(1, "f"), 0, np.int32(17), scale)
    for z, weight, result in zip((qkv[:, :4096], qkv[:, 4096:5120]), scale, (q, token[0, 0])):
        a = z.reshape(2, -1, 128)
        norm = a/np.sqrt((a*a).mean(-1, keepdims=True)+1e-6)*weight
        expected = train._rotary(norm, np.int32(17), 128, theta=1e6)
        np.testing.assert_allclose(result.reshape(a.shape), expected, atol=1e-6)
    np.testing.assert_array_equal(token[0, 1].reshape(2, -1), qkv[:, 5120:])


def test_zero_torch_in_tpu():
    for path in ROOT.rglob("*.py"):
        text = path.read_text()
        if path.name in ("stage_remote.py", "live_cert.py"):
            # Only the standing RAM-only cache disables are permitted.
            for key in ("TORCHINDUCTOR_FX_GRAPH_CACHE", "TORCHINDUCTOR_AUTOGRAD_CACHE"):
                text = text.replace(key + '="0"', "").replace(key + "=0", "")
        assert "torch" not in text.lower(), path
