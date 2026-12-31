"""Offline checks for reusable INT8 panels and shared-prefix TPU programs."""
from dataclasses import replace
from functools import partial
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tarfile
import tempfile

import numpy as np
import pytest

jax = pytest.importorskip("jax")
from ml_dtypes import float8_e4m3fn

from selkie.backends.tpu_pallas import stage_remote as stage
from selkie.backends.tpu_pallas.kernels.cascade_attn import (
    cascade_prefix_attn_pass1, lower_shared_prefix_attn_tile, merge_lse_monoid,
)
from selkie.backends.tpu_pallas.kernels.flash_attn_fp8_kv import flash_attn_fp8_kv
from selkie.backends.tpu_pallas.kernels.primitives import audit_mosaic_jaxpr, lower_to_tpu_mlir
from selkie.backends.tpu_pallas.kernels.w8a8_dense import pack_w8a8_weight, w8a8_dense
from selkie.dsl import SharedPrefixAttnTile


def test_training_panel_attribution_and_time_coverage():
    from selkie.backends.tpu_pallas import real_model_cert as cert
    from selkie.backends.tpu_pallas.counter_capture import normalize_xprof_op

    assert cert._training_family("moe/swiglu_vjp") == "vector_norm_act"
    assert cert._training_family("attention/signed_rms_vjp") == "vector_norm_act"
    assert cert._training_family("attention_score_vjp") == "attention"
    assert cert._training_family("online_ce_vjp") == "ce_loss"
    rows = [normalize_xprof_op(dict(name=name, gpu_us=us)).to_dict()
            for name, us in [("dot", 22_000), ("%fusion = f32[8] fusion(%dot)", 179_000)]]
    result = {}
    cert._training_calibration(rows, None, None, None, result)
    assert result["matched_time_us"] == 22_000 and result["total_device_time_us"] == 201_000
    assert result["attribution_coverage"] == pytest.approx(22/201)
    assert result["calibration_status"] == "insufficient_attribution_coverage"
    assert not result["calibrated_accepted"] and result["calibrated_step_ms"] is None


def test_live_training_requires_events_but_allows_rejected_calibration(monkeypatch):
    from selkie.backends.tpu_pallas import counter_capture, real_model_cert as cert

    records = []
    monkeypatch.setattr(counter_capture, "capture_live_xprof_trace", lambda *a, **kw: dict(
        records=records, trace_dir_wiped=True, xplane_files=1, xplane_bytes=128,
        planes=["/device:TPU:0"], tpu_plane_found=True))
    ctx = cert._Run("v6e", None, False, False, 1, 0, False)

    def train(row):
        rows = cert._profile(ctx, "training", lambda: None, row)
        cert._training_calibration(rows, None, None, None, row)

    report = {}
    assert not cert._attempt(report, "empty", train)
    assert report["empty"]["tpu_events_count"] == 0 and "no TPU events" in report["empty"]["error"]
    records.append(counter_capture.normalize_xprof_op(dict(name="opaque", gpu_us=20)))
    assert cert._attempt(report, "opaque", train)
    assert report["opaque"]["tpu_events_count"] == 1
    assert report["opaque"]["calibration_status"] == "no_matched_family_records"


def test_masked_dw_mixed_operand_accounting():
    from selkie.backends.tpu_pallas import real_model_cert as cert
    from selkie.target import TPU_HARDWARE_PROFILES

    profile = TPU_HARDWARE_PROFILES["tpu_v6e_1"]
    ctx = cert._Run("v6e", None, True, False, 1, 0, True)
    _, full = cert._masked_dw_certificate(ctx, profile)
    assert (full["batch_size"], full["seq_len"]) == (8, 1024)
    assert full["avoided_input_bytes"] == 192_937_984
    assert (full["flops_dense"], full["flops_compact"]) == (103_079_215_104, 51_539_607_552)
    report = {}
    cert._masked_dw(replace(ctx, quick=True), profile, report)
    row = report["masked_dw"]
    assert (row["x_dtype"], row["dy_dtype"], row["accum_dtype"]) == ("bf16", "fp32", "fp32")
    assert row["input_bytes"] == 2 * row["avoided_input_bytes"] == 1_507_328
    assert row["max_abs_err"] <= 1e-4


def test_section_snapshots_survive_interruption_and_nonfinite_metrics(tmp_path, monkeypatch):
    from selkie.backends.tpu_pallas import real_model_cert as cert

    out = tmp_path / "summary.json"
    monkeypatch.setattr(cert, "_ram_environment", lambda: None)
    monkeypatch.setattr(jax.config, "update", lambda *a: None)
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setattr(cert, "_dense", lambda ctx, row: row.update(ms=2.))

    def cascade(ctx, row):
        assert json.loads(out.read_text())["w8a8_prepacked_abba"]["ms"] == 2.
        row.update(ms=3., samples=[np.float32(np.nan), float("inf")])

    def interrupt(ctx, row):
        raise KeyboardInterrupt

    monkeypatch.setattr(cert, "_cascade", cascade)
    monkeypatch.setattr(cert, "_training", interrupt)
    with pytest.raises(KeyboardInterrupt):
        cert.main(["--mode", "interpret", "--allow-non-ram-out", "--out", str(out)])
    receipt = json.loads(out.read_text())
    assert receipt["partial_certification"] and receipt["in_progress"] and receipt["verdict"] == "✗"
    assert receipt["w8a8_prepacked_abba"]["ms"] == 2.
    row = receipt["cascade_attn_abba"]
    assert row["ms"] == 3. and row["samples"] == [None, None] and row["warnings"]
    json.dumps(receipt, allow_nan=False)


@pytest.mark.parametrize("arch,split", [("v5e", 1), ("v5e", 2), ("v6e", 1), ("v6e", 4)])
@pytest.mark.parametrize("mode", ["codes", "scaled", "fused"])
def test_prepacked_weight_is_a_direct_kernel_operand(arch, split, mode):
    rng = np.random.default_rng(18)
    m, n, k = 9, 267, 513
    x = rng.integers(-128, 128, (m, k), dtype=np.int8)
    w = rng.integers(-128, 128, (n, k), dtype=np.int8)
    sx = rng.uniform(.01, .2, m).astype(np.float32)
    sw = rng.uniform(.01, .2, n).astype(np.float32)
    if mode == "fused":
        x = rng.standard_normal((m, k), dtype=np.float32)
        x[:, -1] = 100
    scales = {"codes": (), "scaled": (sx, sw), "fused": (None, sw)}[mode]
    options = dict(arch=arch, split_k=split, tile_n=256, tile_k=128)
    packed = pack_w8a8_weight(w, **options)
    call = partial(w8a8_dense, **options)
    args = x, packed, *scales
    actual = np.asarray(call(*args, interpret=True))
    raw = np.asarray(call(x, w, *scales, interpret=True))
    if mode == "codes":
        assert actual.dtype == np.int32
        np.testing.assert_array_equal(actual, raw)
        np.testing.assert_array_equal(actual, x.astype(np.int32) @ w.astype(np.int32).T)
    else:
        assert actual.dtype == np.float32
        np.testing.assert_allclose(actual, raw, rtol=1e-5, atol=1e-5, equal_nan=False)

    # Rule out even a hidden jit(_pad), reshape or transpose on the weight.
    graph = jax.make_jaxpr(call)(*args).jaxpr
    weight = graph.invars[1]
    users = [eq.primitive.name for eq in graph.eqns if any(v is weight for v in eq.invars)]
    assert users == ["pallas_call"]
    assert audit_mosaic_jaxpr(call, *args)["launches"] == 1
    assert "@tpu_custom_call" in lower_to_tpu_mlir(call, *args, tpu_arch=arch)


def test_prepacked_weight_rejects_incompatible_layouts():
    x = np.ones((8, 256), np.int8)
    w = np.ones((129, 256), np.int8)
    packed = pack_w8a8_weight(w, arch="v6e", tile_n=128, tile_k=128)
    for options in (dict(arch="v5e"), dict(tile_n=256), dict(tile_k=256), dict(split_k=2)):
        with pytest.raises(ValueError, match="packed weight"):
            w8a8_dense(x, packed, interpret=True, **options)
    with pytest.raises(ValueError, match="packed weight"):
        w8a8_dense(x[:, :-1], packed, interpret=True)
    for data in (packed.data[:-1], packed.data.astype(np.uint8)):
        with pytest.raises(ValueError, match="packed weight"):
            w8a8_dense(x, replace(packed, data=data), interpret=True)
    with pytest.raises(ValueError, match="INT8"):
        pack_w8a8_weight(w.astype(np.float32))


@pytest.mark.parametrize("budget", [None, 64 << 20])
def test_dense_cannot_exceed_arch_vmem(budget):
    x = np.ones((8, 4096), np.int8)
    w = np.broadcast_to(x[0], (4096, 4096))
    opts = dict(arch="v5e", tile_k=4096, tile_n=4096, vmem_budget=budget)
    with pytest.raises(ValueError, match="VMEM"):
        pack_w8a8_weight(w, **opts)
    with pytest.raises(ValueError, match="VMEM"):
        w8a8_dense(x, w, interpret=True, **opts)


_TILE = SharedPrefixAttnTile("attention", shared_only=False, prefix_kv_splits=2,
                             suffix_mode="stream_grouped_cascade")


@pytest.mark.parametrize("key,value", [
    ("suffix_mode", "fallback"), ("shared_only", True), ("require_positive_prefix_span", False),
    ("partial_accum_dtype", "bf16"), ("prefix_kv_splits", 0), ("prefix_kv_splits", 33),
    ("prefix_kv_splits", True), ("kv_tile", False),
])
def test_cascade_lowering_checks_deserialized_contract(key, value):
    tile = replace(_TILE)
    object.__setattr__(tile, key, value)
    with pytest.raises(ValueError):
        lower_shared_prefix_attn_tile(tile)


def test_cascade_rejects_empty_prefix_and_ignores_empty_split():
    q = np.ones((1, 1, 1, 128), np.float32)
    empty = np.empty((0, 1, 128), np.float32)
    call = lower_shared_prefix_attn_tile(_TILE, interpret=True)
    with pytest.raises(ValueError, match="prefix"):
        call(q, empty, empty, q, q)
    nan = np.full((1, 128), np.nan, np.float32)
    acc = q.reshape(1, 128)
    merged, maximum, mass = merge_lse_monoid(nan, np.nan, 0., acc, -50., 1.)
    np.testing.assert_allclose(merged, acc, rtol=1e-5)
    np.testing.assert_allclose([maximum, mass], [-50., 1.], rtol=1e-5)


@pytest.mark.parametrize("mass", [0., -1.])
def test_cascade_empty_single_split_does_not_poison_suffix(mass):
    from selkie.backends.tpu_pallas.kernels.cascade_attn import cascade_prefix_attn_pass2

    q = np.ones((1, 1, 1, 128), np.float32)
    bad = np.full_like(q, np.nan)
    partials = bad, bad, np.full_like(q, mass)
    actual = cascade_prefix_attn_pass2(q, partials, q, q, interpret=True)
    np.testing.assert_allclose(actual, q, rtol=1e-5, atol=1e-5)


def _attention_reference(q, k, v, mask):
    if k.dtype == np.uint8:
        k = k.view(float8_e4m3fn).astype(np.float32) / 16
        v = v.view(float8_e4m3fn).astype(np.float32) / 32
    group = q.shape[2] // k.shape[2]
    scores = np.einsum("bmhd,bshd->bmhs", q, k.repeat(group, axis=2)) / np.float32(q.shape[-1]**.5)
    scores = np.where(mask[:, :, None], scores, -np.inf)
    peak = scores.max(axis=-1, keepdims=True)
    prob = np.exp(scores - np.where(np.isfinite(peak), peak, 0.))
    mass = prob.sum(axis=-1, keepdims=True)
    # Mask before multiplying to exclude NaNs on invisible edges.
    values = np.where(mask[:, :, :, None, None], v[:, None], 0.)
    return np.einsum("bmhs,bmshd->bmhd", prob / np.where(mass > 0., mass, 1.),
                     values.repeat(group, axis=3))


@pytest.mark.parametrize("arch", ["v5e", "v6e"])
@pytest.mark.parametrize("case,p,s,d", [
    ("aligned", 256, 128, 128), ("ragged", 519, 131, 256), ("tree", 129, 4, 128),
    ("all_masked", 129, 4, 128), ("masked_nan", 129, 4, 128),
])
def test_cascade_attention(arch, case, p, s, d):
    rng = np.random.default_rng(42)
    b, m, heads, kv = 2, 4, 4, 2
    if case == "aligned":
        b = 16  # Exactly 128 query rows per shared KV head.
    if case == "ragged":
        b, m = 3, 3  # Both flattened and per-stream rows need padding.
    q = rng.standard_normal((b, m, heads, d), dtype=np.float32)

    def cache(shape):
        a = rng.standard_normal((*shape, kv, d), dtype=np.float32)
        if case != "ragged":
            return (a * 16).astype(float8_e4m3fn).view(np.uint8)
        return a

    pk, pv = cache((p,)), cache((p,))
    sk, sv = cache((b, s)), cache((b, s))
    shared = np.ones(p, bool)
    suffix = np.broadcast_to(np.tri(m, s, k=s-m, dtype=bool), (b, m, s)).copy()
    if case == "tree":
        # Stream 0 has two siblings. Stream 1 is a chain.
        suffix[0, 2:, 1] = False
    if case == "all_masked":
        shared[:] = suffix[:] = False
    if case == "masked_nan":
        shared[:128] = False
        suffix[1, :, -1] = False
        pk[0] = pv[1] = sk[1, -1] = sv[1, -1] = 0x7f
    masks = {} if case == "aligned" else dict(prefix_mask=shared, suffix_mask=suffix)
    call = partial(lower_shared_prefix_attn_tile(_TILE, arch=arch), tile_kv=128, **masks)
    args = q, pk, pv, sk, sv
    if case in ("aligned", "ragged", "tree"):
        assert audit_mosaic_jaxpr(call, *args)["launches"] == 2
        assert lower_to_tpu_mlir(call, *args, tpu_arch=arch).count("@tpu_custom_call") >= 2
    actual = np.asarray(call(*args, interpret=True))
    assert actual.dtype == np.float32 and np.isfinite(actual).all()
    k = np.concatenate([np.broadcast_to(pk, (b, *pk.shape)), sk], axis=1)
    v = np.concatenate([np.broadcast_to(pv, (b, *pv.shape)), sv], axis=1)
    mask = np.concatenate([np.broadcast_to(shared, (b, m, p)), suffix], axis=2)
    stock = flash_attn_fp8_kv(q, k, v, mask, arch=arch, interpret=True)
    np.testing.assert_allclose(actual, stock, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(actual, _attention_reference(q, k, v, mask), rtol=1e-4, atol=1e-5)
    if case == "masked_nan":
        acc, _, mass = cascade_prefix_attn_pass1(
            q, pk, pv, shared, tile_kv=128, prefix_kv_splits=2, arch=arch, interpret=True)
        assert acc.shape == mass.shape == (kv, 2, b*m*heads//kv, 128)
        assert not np.any(mass[:, 0]) and not np.any(acc[:, 0])


def test_xprof_counts_operations_once_per_iteration():
    from selkie.backends.tpu_pallas.real_model_cert import _op_times

    records = [
        dict(op_name='%custom-call.3 = s32[8,128]{1,0} custom-call(s8[8,128]{1,0} %copy.1, '
                     's8[128,128]{1,0:T(8,128)} %copy.2), custom_call_target="tpu_custom_call"',
             gpu_us=40., dispatch_count=2),
        dict(op_name="%copy = s8[16,128] copy(%arg0)", gpu_us=2.),
        dict(op_name="%copy.1 = s8[16,128] copy(%arg1)", gpu_us=4.),
        dict(op_name="%copy.2 = s8[16,128] copy(%tpu_custom_call)", gpu_us=6.),
        dict(op_name="%fusion = s8[16,128] fusion(%tpu_custom_call, %copy)", gpu_us=19.),
        dict(op_name="jit_w8a8_dense", gpu_us=100.),
    ]
    times = _op_times(records, 2)
    assert times["copy_us_per_iter"] == 6.
    assert times["weight_copy_us_per_iter"] == times["other_copy_us_per_iter"] == 3.
    assert times["custom_call_us_per_iter"] == 20.
    assert times["custom_call_dispatch_count"] == 2 and times["weight_operand_identified"]
    alias = dict(op_name="%w8a8_dense = s32[8,128] tpu_custom_call(%copy, %bitcast.5)", gpu_us=8.)
    wrapped = [alias, dict(op_name="%bitcast.5 = s8[4,4,128] bitcast(%reshape)", gpu_us=1.),
               dict(op_name="%reshape = s8[16,128] reshape(%copy.1)", gpu_us=1.), *records[1:]]
    assert _op_times(wrapped, 1)["weight_copy_us_per_iter"] == 4.
    assert not _op_times([alias, *records[1:]], 1)["weight_operand_identified"]
    for name in ("%w8a8_dense", "%w8a8_dense_split_k.1"):
        event = dict(op_name=f"{name} = s32[8,128] tpu_custom_call(%copy, %copy.1)", gpu_us=10.)
        times = _op_times([*records[1:], event], 1)
        assert times["weight_copy_us_per_iter"] == 4. and times["other_copy_us_per_iter"] == 8.
        assert times["custom_call_dispatch_count"] == 1
        times = _op_times([*records[1:], dict(event, op_name=name)], 1)
        assert times["custom_call_dispatch_count"] == 1 and not times["weight_operand_identified"]
        assert times["weight_copy_us_per_iter"] == 0.


@pytest.mark.parametrize("dispatches", [2, 3, 4])
def test_dense_profile_checks_live_dispatches(monkeypatch, dispatches):
    from selkie.backends.tpu_pallas import counter_capture, real_model_cert as cert

    op = counter_capture.normalize_xprof_op(
        dict(name="%w8a8_dense", gpu_us=15., dispatch_count=dispatches))
    monkeypatch.setattr(counter_capture, "capture_live_xprof_trace", lambda *a, **k: dict(
        trace_dir_wiped=True, xplane_files=1, xplane_bytes=256, planes=["TPU"],
        tpu_plane_found=True, records=[op]))
    ctx = cert._Run("v5e", None, False, False, 1, 0, False)
    report = {}
    if dispatches != 3:
        with pytest.raises(RuntimeError, match="dispatch"):
            cert._profile(ctx, "raw", None, report)
        assert report["xprof"]["raw"]["verdict"] == "✗"
    else:
        cert._profile(ctx, "raw", None, report)
        assert report["xprof"]["raw"]["custom_call_us_per_iter"] == 5.


@pytest.mark.parametrize("transport,options,module,expected", [
    ("remote", ["--real-models"], "real_model_cert", ""),
    ("colab", ["--real-models-quick"], "real_model_cert", " --quick"),
    ("remote", ["--real-models", "--real-models-quick"], "real_model_cert", " --quick"),
    ("colab", ["--real-models", "--quick"], "real_model_cert", " --quick"),
    ("remote", ["--perf-abba"], "live_cert", " --perf-abba"),
])
def test_stage_routes_real_models(transport, options, module, expected, monkeypatch, capsys):
    monkeypatch.setattr(stage.subprocess, "run", lambda *a, **k: pytest.fail("unexpected transport"))
    stage.main(["run", "example", "--tag", "probe", "--transport", transport, "--arch", "v5e",
                "--dry-run", "--abba-iters", "4", *options])
    script = capsys.readouterr().out
    assert (f"python3 -B -m selkie.backends.tpu_pallas.{module} --mode live --arch v5e "
            f"--out /dev/shm/selkie_tpu_probe/summary.json{expected} --abba-iters 4") in script


def _check_training(train):
    assert train["finite"] and train["param_count"] > 0
    assert train["step_ms"] > 0 and train["tok_s"] > 0
    assert np.isfinite([train["loss_initial"], train["loss_final"]]).all()
    assert train["raw_step_ms"] > 0 and train["raw_breakdown_ms"]
    error = 100 * (train["raw_step_ms"] / train["step_ms"] - 1)
    assert train["raw_error_pct"] == pytest.approx(error)
    assert train["raw_mape_pct"] == pytest.approx(abs(error))
    assert {"calibrated_accepted", "rejection_reason", "before_mape_pct", "after_mape_pct",
            "family_scales", "calibrated_step_ms", "calibration_status"} <= train.keys()
    assert train["matched_records"] + train["unmatched_records"] == train["total_records"]
    if train["calibrated_accepted"]:
        assert train["calibrated_step_ms"] > 0 and train["family_scales"]
    else:
        assert train["rejection_reason"]
    masked = train["masked_dw"]
    assert masked["verified"] and masked["max_abs_err"] <= 1e-4
    assert len(masked["operands"]) == 4
    assert masked["flops_dense"] == 2 * masked["flops_compact"] > 0
    assert masked["avoided_input_bytes"] > 0


def _check_summary(report):
    assert report["verdict"] == "✓" and report["synthetic"]
    dense = report["w8a8_prepacked_abba"]
    cascade = report["cascade_attn_abba"]
    assert set(dense["pairs"]) == {
        "w8a8_dense_512x4096x4096_prepacked_vs_raw",
        "w8a8_dense_128x4096x4096_sk2_prepacked_vs_raw",
        "w8a8_dense_8x4096x4096_fused_prepacked_vs_raw",
    }
    assert len(cascade["pairs"]) == 3
    for pair in (*dense["pairs"].values(), *cascade["pairs"].values()):
        assert pair["verdict"] == "✓" and pair["max_abs_err"] <= pair["tol_abs"]
        assert np.shape(pair["abba_ms"]) == (1, 4)
        assert pair["a_ms"] > 0 and pair["b_ms"] > 0 and pair["speedup_b_over_a"] > 0
    for pair in dense["pairs"].values():
        assert "copy_eliminated_pct" in pair
        for variant in ("raw", "prepacked"):
            trace = pair["xprof"][variant]
            assert trace["trace_dir_wiped"] and trace["verdict"] == "✓"
            assert trace["copy_us_per_iter"] == pytest.approx(
                trace["weight_copy_us_per_iter"] + trace["other_copy_us_per_iter"])
    for pair in cascade["pairs"].values():
        assert pair["prefix_kv_bytes_stock"] == pair["shape"]["B"] * pair["prefix_kv_bytes_cascade"] > 0
        assert pair["prefix_masked"] == pair["tree"]
        shape = pair["shape"]
        expected = shape["B"] * shape["M"] * shape["S"]
        assert pair["mask_bytes_cascade"] == expected + (shape["P"] if pair["tree"] else 0)
    _check_training(report["training_decoder_training"])
    assert report["training_decoder_training"]["xprof"]["training"]["trace_dir_wiped"]
    serving = report["serving_multilayer_cert"]
    for model in ("llama3_8b", "hybrid_moe_deltanet"):
        row = serving[model]
        assert row["ms_per_step"] > 0 and row["tok_s"] > 0
        assert row["parameter_bytes"] > 0 and row["kv_cache_bytes"] > 0
    hybrid = serving["hybrid_moe_deltanet"]
    assert hybrid["commit_delta_nan_rejected_pass"] and hybrid["moe_output_finite"]
    safety = report["static_isolation"]
    wipe = safety["wipe"]
    assert wipe["passed"] and wipe["verify_zero_u64"] == 0 and wipe["all_deleted"]
    assert wipe["pointer_verified"] is True
    assert safety["canary"]["passed"] and safety["canary"]["leak_bytes"] == 0
    assert safety["all_xprof_trace_dirs_wiped"] is True
    assert safety["xprof_captures"] == 7


@pytest.mark.skipif(not Path("/dev/shm").is_dir(), reason="requires shared memory")
def test_real_model_certificate_from_standalone_archive():
    paths, data = stage.pack_selkie_tarball_bytes(stage._ROOT)
    assert "selkie/backends/tpu_pallas/real_model_cert.py" in paths
    assert "selkie/backends/tpu_pallas/kernels/cascade_attn.py" in paths
    assert all("/tests/" not in p and not p.endswith("/stage_remote.py") for p in paths)
    assert {p for p in paths if p.startswith("selkie/tables/tpu_")} == {
        "selkie/tables/tpu_v5e.json", "selkie/tables/tpu_v6e.json"}
    with tempfile.TemporaryDirectory(dir="/dev/shm") as root:
        dest = Path(root)
        assert stat.S_IMODE(dest.stat().st_mode) == 0o700
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            archive.extractall(dest, filter="data")
        out = dest / "summary.json"
        env = dict(os.environ, PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
                   JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1", TMPDIR=root)
        run = subprocess.run(
            [sys.executable, "-B", "-m", "selkie.backends.tpu_pallas.real_model_cert",
             "--mode", "interpret", "--quick", "--allow-non-ram-out", "--out", str(out),
             "--abba-iters", "1", "--abba-warmup", "0"],
            cwd=dest / "selkie/backends/tpu_pallas/standalone",
            env=env, capture_output=True, text=True, timeout=300)
        assert out.is_file(), run.stderr
        report = json.loads(out.read_text())
        assert run.returncode == 0, (run.stdout, run.stderr, report.get("failure_reasons"))
        _check_summary(report)


@pytest.mark.parametrize("arch,d,t", [("v5e", 384, 1024), ("v6e", 512, 2048)])
def test_live_training_tpu_export(arch, d, t):
    from jax import export
    from selkie.backends.tpu_pallas import real_model_cert as cert

    ctx = cert._Run(arch, None, False, False, 1, 0, True)
    with jax.default_matmul_precision("highest"):
        config, graph, cfg, _, sim, step, args = cert._training_program(ctx)
        assert (config.d_model, config.head_dim, cfg.batch_size, cfg.seq_len) == (d, 64, 1, t)
        assert config.stem_blocks == config.loop_passes == 2
        assert graph.total_params > 30_000_000 and sim.peak_mem_bytes < 8 << 30
        program = export.export(jax.jit(step, donate_argnums=(0, 1)), platforms=("tpu",))(*args)
        assert "@tpu_custom_call" in program.mlir_module()


def test_training_counter_mapping_validation_and_replay():
    from selkie.backends.tpu_pallas import real_model_cert as cert
    from selkie.backends.tpu_pallas.counter_capture import normalize_xprof_op

    ctx = cert._Run("v5e", None, True, True, 1, 0, False)
    _, graph, cfg, profile, sim, _, _ = cert._training_program(ctx)
    names = dict(dense_gemm="dot", moe_gemm="ragged_dot", attention="attention", vector_norm_act="add",
                 ce_loss="cross_entropy", opt_pe6_adam="adam")
    rows = [normalize_xprof_op(dict(name=names[f], gpu_us=ms*1200)).to_dict()
            for f, ms in sim.breakdown_ms if f in names]
    opaque = normalize_xprof_op(dict(name="%fusion = f32[8] fusion(%dot)", gpu_us=10)).to_dict()
    result = {}
    cert._training_calibration([opaque], profile, graph.spec, cfg, result)
    assert result["calibration_status"] == "no_matched_family_records"
    cert._training_calibration([*rows, opaque], profile, graph.spec, cfg, result)
    assert result["matched_records"] == result["validated_records"] == 6
    assert result["unmatched_records"] == 1
    assert result["calibrated_accepted"] and set(result["family_scales"]) == set(names)
    assert result["after_mape_pct"] < result["before_mape_pct"]
    assert result["calibrated_step_ms"] > sim.step_ms


def test_certification_rejects_disk_live_and_publishes_failures(tmp_path):
    from selkie.backends.tpu_pallas import real_model_cert as cert

    out = tmp_path / "failure.json"
    for options in (["--mode", "live", "--allow-non-ram-out"], ["--mode", "interpret"]):
        with pytest.raises(SystemExit):
            cert.main([*options, "--out", str(out)])
    assert not out.exists()
    assert cert.main(["--mode", "interpret", "--allow-non-ram-out", "--out", str(out),
                      "--abba-iters", "0"]) == 1
    report = json.loads(out.read_text())
    assert report["verdict"] == "✗" and report["failure_reasons"]


def test_section_failure_preserves_other_receipts():
    from selkie.backends.tpu_pallas import real_model_cert as cert

    report = {}

    def fail(row):
        row["compile_ms"] = 3.
        raise RuntimeError("injected benchmark failure")

    assert not cert._attempt(report, "failed", fail)
    assert not cert._attempt(report, "invalid", lambda row: row.update(metric=float("nan")))
    assert cert._attempt(report, "last", lambda row: row.update(metric=2.))
    assert report["failed"]["compile_ms"] == 3.
    assert report["failed"]["verdict"] == report["invalid"]["verdict"] == "✗"
    assert report["last"]["verdict"] == "✓"
    json.dumps(report, allow_nan=False)


def test_serving_wipes_full_warmup_timed_and_canary_trees(monkeypatch):
    from selkie.backends.tpu_pallas import real_model_cert as cert
    from selkie.backends.tpu_pallas.wipe import TpuEpisodeWiper

    ctx = cert._Run("v5e", jax.devices("cpu")[0], True, True, 1, 1, True)
    original = TpuEpisodeWiper.run_two_episode_canary
    episodes = []

    def inspect(owner, step, factory):
        def checked(state):
            outputs = step(state)
            x, cache, mask, recurrent = state
            y, partials, delta, moe = outputs
            assert x.shape == y.shape and len(cache) == len(partials) == 2
            assert mask.shape[:2] == x.shape[:2]
            assert len(recurrent) == len(delta) == len(moe)
            episodes.append((bool(recurrent), jax.tree.leaves((state, outputs))))
            return outputs

        return original(owner, checked, factory)

    monkeypatch.setattr(TpuEpisodeWiper, "run_two_episode_canary", inspect)
    buffers, models, summary = {}, {}, {}
    with jax.default_device(ctx.device), jax.default_matmul_precision("highest"):
        cert._serving(ctx, models, buffers)
        cert._teardown(ctx, summary, buffers)
    assert [recurrent for recurrent, _ in episodes] == [False, False, True, True]
    assert all(a.is_deleted() for _, arrays in episodes for a in arrays)
    assert set(summary["canary"]["models"]) == set(models)
    # Two canaries, warmup A/B, timed A/B/B/A, then the Llama episode.
    llama = buffers["llama3_8b"]["wipes"]
    assert [r["buffers_wiped"] for r in llama[2:-1]] == [7, 1, 7, 1, 1, 7]
    # Prefill warmup + timed, two canaries, verification warmup + timed, episode.
    hybrid = buffers["hybrid_moe_deltanet"]["wipes"]
    assert [r["buffers_wiped"] for r in hybrid[:-1]] == [4, 4, 39, 39, 27, 27]
    wipe = summary["wipe"]
    assert wipe["wipe_count"] == len(llama) + len(hybrid)
    assert wipe["buffers_registered"] == wipe["buffers_wiped"] == sum(
        r["buffers_wiped"] for r in llama + hybrid)
    assert wipe["verify_zero_u64"] == 0 and wipe["pointer_verified"] and wipe["all_deleted"]
    # A later successful wipe cannot mask missing evidence in an earlier call.
    llama[2]["pointer_verified"] = False
    with pytest.raises(RuntimeError, match="episode teardown"):
        cert._teardown(ctx, summary, buffers)
    assert not summary["wipe"]["passed"]


def test_serving_fence_failure_still_wipes_outputs_and_episode(monkeypatch):
    from selkie.backends.tpu_pallas import real_model_cert as cert

    ctx = cert._Run("v5e", jax.devices("cpu")[0], True, True, 1, 1, True)
    ready = jax.block_until_ready
    retained = []

    def fail_fence(value):
        if isinstance(value, dict) and "journal" in value:
            raise RuntimeError("injected serving fence failure")
        return ready(value)

    def fail_model(ctx, hybrid, episode, safety, result):
        retained.append(episode.own(jax.numpy.arange(16)))
        outputs = dict(journal=(jax.numpy.arange(8), jax.numpy.ones(4)))
        retained.extend(jax.tree.leaves(outputs))
        cert._serving_time(ctx, lambda: outputs, cert._serving_owner(safety["wipes"]))

    monkeypatch.setattr(jax, "block_until_ready", fail_fence)
    monkeypatch.setattr(cert, "_serving_model", fail_model)
    buffers, models = {}, {}
    with jax.default_device(ctx.device), pytest.raises(RuntimeError, match="serving stacks failed"):
        cert._serving(ctx, models, buffers)
    assert len(retained) == 6 and all(a.is_deleted() for a in retained)
    assert all("injected serving fence failure" in row["error"] for row in models.values())
    for stack in buffers.values():
        assert [row["buffers_wiped"] for row in stack["wipes"]] == [2, 1]
        assert stack["host_verify_zero_u64"] == 0


def test_serving_setup_failure_preserves_cause_and_rejects_host_only_wipe(monkeypatch):
    from selkie.backends.tpu_pallas import real_model_cert as cert

    def fail_setup(*args):
        raise RuntimeError("injected setup failure")

    monkeypatch.setattr(cert, "_serving_model", fail_setup)
    ctx = cert._Run("v5e", None, True, True, 1, 0, True)
    buffers, models, summary = {}, {}, {}
    with pytest.raises(RuntimeError, match="serving stacks failed"):
        cert._serving(ctx, models, buffers)
    assert all("injected setup failure" in row["error"] for row in models.values())
    with pytest.raises(RuntimeError, match="episode teardown"):
        cert._teardown(ctx, summary, buffers)
    assert summary["wipe"]["host_verify_zero_u64"] == 0
    assert not summary["wipe"]["passed"]
