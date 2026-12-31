"""Workstream B CPU, Pallas interpreter and offline Mosaic export tests."""
import ast
from functools import partial
import json
import os
from pathlib import Path

import numpy as np
import pytest

from selkie.backends.tpu_pallas import xprof_calibrate as calib
from selkie.backends.tpu_pallas.counter_capture import (
    normalize_xprof_op, summarize_sustained_xprof_metrics,
)


def _rows():
    work = [(b, 0) for b in (1e6, 1e7, 1e8, 1e9)] + [(1e6, f) for f in (1e10, 1e11, 1e12)]
    return [dict(family="gemm", group_id=str(i), variant=name,
                 dev_ms=factor*(10 + max(b/700e3, f/300e6))/1000, bytes_accessed=b, flops=f)
            for i, (b, f) in enumerate(work) for name, factor in (("slow", 1.05), ("fast", .95))]


def test_irls_huber_physical_recovery_and_outlier():
    rows = _rows()
    report = calib.fit_and_evaluate_logo_cv(rows)
    p = report["families"]["gemm"]
    assert p["effective_hbm_gbs"] == pytest.approx(700, rel=.01)
    assert p["effective_mxu_tflops"] == pytest.approx(300, rel=.01)
    assert p["launch_overhead_us"] == pytest.approx(10, rel=.01)
    assert report["decision"] == "enabled" and report["cv_mape"] < .03
    assert report["baseline_logo_regret"] == pytest.approx(1.05/.95-1)
    assert report["logo_regret"] == 0
    json.dumps(report, allow_nan=False)
    rows[6]["dev_ms"] *= 1000
    robust = calib.fit_and_evaluate_logo_cv(rows)["families"]["gemm"]
    assert robust["effective_hbm_gbs"] == pytest.approx(700, rel=.12)


def test_logo_refits_everything_and_never_predicts_with_held_counters():
    rows = _rows()
    before = calib.fit_and_evaluate_logo_cv(rows)
    for r in rows[:2]:
        r.update(dev_ms=21., sustained_dram_bw_gbs=.01, weighted_tensor_unit_pct=.03)
    after = calib.fit_and_evaluate_logo_cv(rows)
    assert before["folds"]["0"] == after["folds"]["0"]
    assert before["cv_us"][:2] == after["cv_us"][:2]
    assert before["folds"]["2"] != after["folds"]["2"]
    assert calib.fit_and_evaluate_logo_cv(rows[:6])["decision"] == "diagnostic"
    with pytest.raises(ValueError):
        calib.fit_and_evaluate_logo_cv(rows[:2])


def test_wave46_regret_gate():
    obs = np.tile([1., 2.], 4)
    groups = np.arange(8).reshape(4, 2)
    score = partial(calib._logo_metrics, obs, obs*4, groups=groups)
    assert score(obs)["decision"] == "enabled"
    result = score(np.r_[2., 1., obs[2:]])
    assert result["decision"] == "prediction_only"
    assert result["max_group_regret"] == 1 and result["regret_delta"] == .25
    assert score(obs*5)["decision"] == "diagnostic"


def test_counter_bridge_round_trip(tmp_path):
    ops = [normalize_xprof_op(dict(name="dot", gpu_us=2., bytes_accessed=2000000,
                                   device_duration_ps=2e6, mxu_utilization_pct=85.))]
    expected = summarize_sustained_xprof_metrics(ops, peak_hbm_gbs=1440.)
    receipt = tmp_path / "counters.json"
    receipt.write_text(json.dumps({"captures": [{"records": [x.to_dict() for x in ops]}]}))
    assert calib.counter_summaries(receipt) == [expected]
    assert calib.counter_summaries({"records": ops}) == [expected]
    assert calib.counter_summaries({"run": {"sustained": expected}}) == [expected]
    assert expected["sustained_dram_bw_gbs"] == 1000.


def test_counter_rates_are_training_evidence_only():
    rows = _rows()
    base = calib.fit_and_evaluate_logo_cv(rows)
    rows[0].update(sustained_dram_bw_gbs=350., weighted_tensor_unit_pct=20.)
    fitted = calib.fit_and_evaluate_logo_cv(rows)
    assert base["folds"]["0"] == fitted["folds"]["0"]
    assert base["global_rates"] != fitted["global_rates"]
    assert calib.predict_us(rows[0], fitted["folds"]["0"]) == fitted["cv_us"][0]


def test_pass7_live_receipt():
    path = os.getenv("PASS7_COUNTERS", "pass7_run2c_counters.json")
    if not Path(path).is_file() and not os.getenv("PASS7_COUNTERS"):
        pytest.skip("set PASS7_COUNTERS to the Pass 7 JSON receipt")
    summaries = calib.counter_summaries(path)
    assert any(s["op_count"] > 0 and s["sustained_dram_bw_gbs"] > 0
               for s in summaries if s["sustained_dram_bw_gbs"] is not None)
    assert all({"weighted_tensor_unit_pct", "above_peak_count", "filtered_sub_floor_count"} <= s.keys()
               for s in summaries)


def test_backend_imports():
    for path in Path(calib.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                assert all(n.name.split(".")[0] != "torch" for n in node.names)
            if isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "torch"


def _inputs(m, b=1):
    rng = np.random.default_rng(38)
    shapes = [(b, 2, 12, 16), (b, m, 1, 16), (b, m, 1, 16), (b, m, 2, 12)]
    state, q, k, v = [rng.normal(0, .2, s).astype("f") for s in shapes]
    return state, q, k, v, -rng.uniform(.01, .07, (b, m, 2)).astype("f"), rng.random((b, m, 2), dtype="f")


def _sequential(state, q, k, v, log_decay, beta):
    import jax
    import jax.numpy as jnp

    def step(s, inputs):
        qt, kt, vt, gt, bt = inputs
        qt, kt = (jnp.repeat(x, 2, axis=1) for x in (qt, kt))
        prior = jnp.exp(gt)[..., None, None]*s
        u = bt[..., None]*(vt - jnp.einsum("bhij,bhj->bhi", prior, kt, precision="highest"))
        s = prior + u[..., None]*kt[..., None, :]
        return s, jnp.einsum("bhij,bhj->bhi", s, qt, precision="highest")

    final, y = jax.lax.scan(step, state, tuple(x.swapaxes(0, 1) for x in (q, k, v, log_decay, beta)))
    return y.swapaxes(0, 1), final


def _check(x, y, tol=2e-5):
    x, y = np.asarray(x, float), np.asarray(y, float)
    assert np.isfinite(x).all()
    assert np.linalg.norm(x-y) < tol*max(np.linalg.norm(y), 1e-8)
    assert np.max(np.abs(x-y)) < 3*tol*max(1., np.abs(y).max())


@pytest.mark.parametrize("variant", ["wy_fp32_highest", "wy_bf16_mxu", "wy_pallas_pipelined",
                                     "wy_xla_scan", "wy_xla_scan_bf16"])
def test_wy_scan(variant):
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels.chunked_gated_deltanet import chunked_gated_deltanet
    args = _inputs(71)
    args[4][:, 13] = -np.inf
    expected = _sequential(*args)
    fn = jax.jit(partial(chunked_gated_deltanet, variant=variant, interpret=True),
                 static_argnames=("check_nonfinite", "final_state_only"))
    tol = .012 if variant not in ("wy_fp32_highest", "wy_xla_scan") else 2e-5
    for safe in (True, False):
        y, s = fn(*args, check_nonfinite=safe)
        _check(y, expected[0], tol)
        _check(s, expected[1], tol)
    _, final = fn(*args, final_state_only=True)
    _check(final, expected[1], tol)
    for i, poison in [(2, np.inf), (3, np.nan), (4, np.inf), (5, np.nan)]:
        bad = list(args)
        bad[i] = args[i].copy()
        bad[i][:, 47] = poison
        y, s = fn(*bad)
        _check(y[:, :47], expected[0][:, :47], tol)
        assert np.isnan(y[:, 47:]).all() and np.isnan(s).all()


@pytest.mark.parametrize("m", [64, 512, 2048, 4096])
def test_direct_wy_grid_bypasses_portable_verify_bound(m):
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels.chunked_gated_deltanet import chunked_gated_deltanet
    args = _inputs(m)
    graph = jax.make_jaxpr(chunked_gated_deltanet)(*args)
    call, = [eq for eq in graph.jaxpr.eqns if eq.primitive.name == "pallas_call"]
    assert call.params["grid_mapping"].grid[-1] == m//64
    y, s = chunked_gated_deltanet(*args, interpret=True)
    assert y.shape == args[3].shape and s.shape == args[0].shape
    assert np.isfinite(y).all() and np.isfinite(s).all()


def test_wy_reverse_mode():
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels.chunked_gated_deltanet import chunked_gated_deltanet_with_bwd
    args = _inputs(69)

    def grad(fn):
        def loss(*a):
            y, s = fn(*a)
            return (y*y).sum() + (s*s).sum()
        val, grads = jax.jit(jax.value_and_grad(loss, argnums=tuple(range(6))))(*args)
        return val, *grads

    for actual, expected in zip(grad(chunked_gated_deltanet_with_bwd), grad(_sequential)):
        _check(actual, expected)


def test_wy_nonfinite_channel_and_query_isolation():
    pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels.chunked_gated_deltanet import chunked_gated_deltanet
    args = _inputs(70)
    args[1][:, 2] = np.nan
    args[3][:, 48, 0, 3] = np.inf
    y, state = chunked_gated_deltanet(*args, interpret=True, variant="wy_bf16_mxu")
    invalid = np.zeros(y.shape, dtype=bool)
    invalid[:, 2] = True
    invalid[:, 48:, 0, 3] = True
    np.testing.assert_array_equal(~np.isfinite(y), invalid)
    np.testing.assert_array_equal(~np.isfinite(state).all(-1), invalid[:, -1])


@pytest.mark.parametrize("b", [1, 4, 16])
def test_decode(b):
    pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels.chunked_gated_deltanet import (
        commit_delta, gated_deltanet_decode, verify_delta,
    )
    args = _inputs(1, b)
    y, s = _sequential(*args)
    verified, journal = verify_delta(*args, interpret=True)
    _check(verified, y)
    _check(commit_delta(args[0], journal, [0], interpret=True), s)
    for variant in ("xla", "pallas"):
        for bf in (True, False):
            actual, final = gated_deltanet_decode(*args, variant=variant, bf16_state=bf, interpret=True)
            _check(actual, y, .006 if bf else 2e-5)
            _check(final, s, .006 if bf else 2e-5)


@pytest.mark.parametrize("routes,skew", [(64, False), (66, False), (66, True), (128, True)])
def test_segmented_bf16(routes, skew):
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import ragged_gmm_moe, _packed_routes
    rng = np.random.default_rng(19)
    ids = np.arange(routes, dtype="i").reshape(-1, 2) % 8
    if skew:
        ids[:, 0] = 0
    prob = np.full(ids.shape, .5, "f")
    x = jax.numpy.asarray(rng.standard_normal((len(ids), 128)), jax.numpy.bfloat16)
    w = jax.numpy.asarray(rng.standard_normal((8, 128, 128)), jax.numpy.bfloat16)
    ref = np.einsum("md,mknd->mkn", np.asarray(x, float), np.asarray(w, float)[ids]).mean(1)
    for tile in (8, 16, 64):
        y = ragged_gmm_moe(x, w, ids, prob, codec="bf16", tile_m=tile, interpret=True)
        _check(y, ref)
    for cap in (8, 16, 64, 128):
        for micro in (True, False):
            n, _, _, lengths, positions, padded = _packed_routes(ids, 8, cap, microtiles=micro)
            assert lengths.max() <= (8 if micro else cap)
            assert int(n[0]) == np.count_nonzero(lengths)
            assert int(positions.max()) < padded and np.unique(positions).size == routes


def test_packed_bf16_small_route_caps():
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import pack_moe_weights_tpu, ragged_gmm_moe
    rng = np.random.default_rng(81)
    x = jax.numpy.asarray(rng.normal(size=(33, 128)), jax.numpy.bfloat16)
    ids = np.stack((np.zeros(33, "i"), 1+np.arange(33, dtype="i")%3), axis=1)
    weights = jax.numpy.asarray(rng.normal(size=(4, 128, 128)), jax.numpy.bfloat16)
    bank = jax.device_put(pack_moe_weights_tpu(weights, codec="bf16", arch="v6e"))
    ref = np.einsum("md,mknd->mkn", np.asarray(x, float), np.asarray(weights, float)[ids]).mean(1)
    for cap in (8, 16, 64, 128):
        y = ragged_gmm_moe(x, bank, ids, np.full(ids.shape, .5, "f"),
                           max_chunk_rows=cap, interpret=True)
        _check(y, ref, .004)


@pytest.mark.parametrize("layout,mode,routes", [("bf16_pair", "w4a16_factored_pair", 64),
                                                ("byte_pair", "w4a8_byte_pair", 66)])
def test_segmented_q4(layout, mode, routes):
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import pack_moe_weights_tpu, ragged_gmm_moe
    rng = np.random.default_rng(25)

    def weights(n, k):
        words = rng.integers(0, 2**32, (4, n, k//8), dtype=np.uint32)
        scale = np.full((4, n, k//64), 1/128, np.float16)
        dense = ((words[..., None] >> (np.arange(8)*4)) & 15).reshape(4, n, k)
        return (words, scale, -8*scale), (dense.astype("f")-8)/128

    gu, a = weights(256, 512)
    down, b = weights(512, 128)
    bank = pack_moe_weights_tpu(gu, down, arch="v6e", tile_n=128, tile_k=512,
                                fuse_multitile=True, coarse_panels=True, q4_layout=layout)
    ids = np.arange(routes, dtype="i").reshape(-1, 2) % 4
    if routes == 66:
        ids[:, 0] = 0
    x = jax.numpy.asarray(rng.normal(size=(len(ids), 512)), jax.numpy.bfloat16)
    y = ragged_gmm_moe(x, jax.device_put(bank), ids, np.full(ids.shape, .5, "f"),
                       q4_decode=mode, interpret=True)
    gate, up = np.split(np.einsum("md,mknd->mkn", np.asarray(x, "f"), a[ids]), 2, axis=-1)
    ref = np.einsum("mkf,mkdf->mkd", gate/(1+np.exp(-gate))*up, b[ids]).mean(1)
    _check(y, ref, .025)


def test_emitted_mosaic_and_interpreter():
    jax = pytest.importorskip("jax")
    from jax import export
    from selkie.backends.tpu_pallas.emit import emit_pallas_subgraph, rms_rope_swiglu_quant_program
    from selkie.lower.subgraph_ir import eval_subgraph_fp64
    m, d = 11, 256
    program = rms_rope_swiglu_quant_program(m, d)
    obj = emit_pallas_subgraph(program)
    ns = {}
    exec(obj.source, ns)
    fn = ns[obj.entry_points[0]]
    rng = np.random.default_rng(72)
    inputs = {k: rng.normal(size=shape).astype("f") for k, shape in
              dict(x=(m, d), gain=(d,), up=(m, d), cos=(m, d//2), sin=(m, d//2)).items()}
    expected = eval_subgraph_fp64(program, inputs, active_m=9)
    actual = fn(inputs, active_m=9, interpret=True)
    _check(actual["scales"], expected["scales"])
    np.testing.assert_array_equal(actual["packed"], expected["packed"])
    assert "@tpu_custom_call" in export.export(jax.jit(fn), platforms=("tpu",))(inputs).mlir_module()
