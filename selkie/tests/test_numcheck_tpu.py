"""TPU numerical checks exercised through CPU interpretation and offline export."""
import ast
from dataclasses import FrozenInstanceError, replace
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time
from unittest.mock import Mock

import numpy as np
import pytest

from selkie.backends.tpu_pallas import numcheck as tpu
from selkie.cli import main as unified_main
from selkie.numcheck.bank import ALL_LANES, make_two_pass_inputs
from selkie.numcheck.registry import default_registry
from selkie.numcheck.types import NumcheckReport, Tier


INFERENCE = {
    "tpu_w8a8_dense", "tpu_flash_attn_fp8_kv", "tpu_shortlist_w8a8", "tpu_ragged_gmm_moe",
    "tpu_chunked_gated_deltanet", "tpu_sparse_indexer_attn", "tpu_guarded_dma",
}
PALLAS_VJPS = {
    "tpu_rms_projection_vjp", "tpu_ragged_moe_vjp", "tpu_tiled_ce_vjp",
}
JAX_VJPS = {
    "tpu_deltanet_vjp", "tpu_kv_quant_commit_vjp", "tpu_sparse_indexer_vjp",
}
QUICK = ["--tier", "quick", "--backend", "tpu", "--interpret", "--json"]


@pytest.fixture(scope="module")
def jax():
    return pytest.importorskip("jax")


def test_standalone_source_and_lazy_registration():
    forbidden = ("geo" + "meter", "frontier" + "_4way", "geo" + "meter_frontier",
                 "ink" + "ling", "ds" + "park", "lo" + "d_", "/Users/" + "smat", "/home/" + "lod")
    for path in (Path(tpu.__file__), Path(__file__)):
        source = path.read_text()
        assert not any(word.lower() in source.lower() for word in forbidden)
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            else:
                continue
            for module in modules:
                assert module.split(".")[0] not in {"torch", "mlx", "cuda", "cupy", "triton"}
    subprocess.run([sys.executable, "-B", "-c", """
import sys
from selkie.backends.tpu_pallas.numcheck import build_tpu_registry
registry = build_tpu_registry()
registry.resolve_backend('tpu').info()
assert 'jax' not in sys.modules and 'jaxlib' not in sys.modules
"""], check=True, cwd=Path(__file__).resolve().parents[2])


def test_registry_is_immutable_and_opt_in():
    base = default_registry()
    before = base.clone()
    registered = tpu.register_tpu_backend(base)
    assert registered.list_cases() == before.list_cases()
    assert {"tpu", "tpu_pallas"} <= set(registered.list_backends())
    registry = tpu.build_tpu_registry(base, interpret=True)
    assert set(registry.list_cases()) == INFERENCE | PALLAS_VJPS | JAX_VJPS | {"tpu_episode_wipe"}
    assert registry.resolve_backend("tpu_pallas").interpret
    assert set(base.list_cases()) <= set(tpu.build_tpu_registry(base, include_builtin=True).list_cases())
    for spec in registry.cases:
        expected = "live_pallas" if spec.name in INFERENCE | PALLAS_VJPS else "pure_jax"
        assert dict(spec.metadata)["provenance"] == expected
    assert base == before and "tpu" not in base.list_backends()
    with pytest.raises(FrozenInstanceError):
        registry.cases = ()


def test_missing_tpu_never_enables_interpretation(jax, monkeypatch):
    discover = Mock(return_value=[])
    monkeypatch.setattr(jax, "devices", discover)
    adapter = tpu.make_adapter()
    assert not adapter.available()
    assert adapter.info()["execution_mode"] == "live_tpu"
    discover.assert_called_once_with("tpu")


def test_quick_json_cost_and_replay(jax, capsys):
    start = time.monotonic()
    code = tpu.main(QUICK)
    elapsed = time.monotonic() - start
    data = json.loads(capsys.readouterr().out)
    assert code == 0 and data["ok"] and not data["skipped"], data
    assert elapsed < 30 and data["execution_mode"] == "cpu_interpret"
    cost = data["cost"]
    for key in ("compile_ms", "first_exec_ms", "warm_exec_ms", "upload_ms", "download_ms",
                "reference_ms", "comparison_ms", "wipe_ms", "wall_ms"):
        assert 0 < cost[key] <= cost["wall_ms"], key
    assert cost["compile_count"] == cost["packed_cases"] == len(data["cases"])
    assert cost["cold_vs_warm"] == "unknown" and cost["graph_recaptures"] == 0
    assert data["compile_budget"]["compile_s"] == pytest.approx(cost["compile_ms"] / 1000)
    assert 0 < cost["warm_exec_ms"] <= cost["warm_exec_p95_ms"] <= cost["warm_exec_total_ms"]
    assert cost["launches"] >= 2 * len(data["cases"])
    assert cost["synchronization"] == "block_until_ready"
    assert INFERENCE <= {case["name"] for case in data["cases"]}
    for case in data["cases"]:
        assert case["compile_count"] == 1 and case["execution_mode"] == "cpu_interpret"
        checks = {check["name"]: check for check in case["checks"]}
        assert dict(checks["single_compile_gate"]["details"]) == {"compile_count": 1, "trace_count": 1}
        counters = checks["poison_replay_counters"]
        assert counters["passed"] and dict(counters["details"]) == {
            "delta_compiles": 0, "delta_recaptures": 0,
        }
        assert checks["padding_isolation"]["tol_class"] == "byte_exact"
        assert checks["wipe"]["passed"]


def test_standard_independent_adjoints_and_offline_exports(jax):
    data, report = tpu.run_tpu_numcheck(tier="standard", interpret=True)
    assert isinstance(report, NumcheckReport) and report.ok and data["ok"], data
    assert not report.skipped and report.tier == Tier.STANDARD
    cases = {case["name"]: case for case in report.cases}
    kv = cases["tpu_kv_quant_commit_vjp"]
    assert kv["production_scope"] == "pass_through" and kv["fp8_ste"] == "synthetic_surrogate"
    assert kv["production_operator"] == "train_emit._run_op(KVQuantCommit)"
    for name in ("tpu_sparse_indexer_vjp",):
        assert cases[name]["production_operator"].startswith("train_emit._hybrid_op")
    for name, probes in {
        "tpu_w8a8_dense": {"prime_k_tail"},
        "tpu_flash_attn_fp8_kv": {"causality_bf16", "causality_fp8", "masked_fp8_nan"},
        "tpu_shortlist_w8a8": {"row_zero_poison", "dynamic_count_7_ids"},
        "tpu_chunked_gated_deltanet": {"final_state_only", "rejected_branch"},
        "tpu_sparse_indexer_attn": {"earlier_ties", "dense_before_eviction"},
        "tpu_ragged_gmm_moe": {"routing_isolation"},
        "tpu_guarded_dma": {"active_dma_bits", "holes_and_skipped_tiles"},
        "tpu_deltanet_vjp": {"backward_support"},
        "tpu_sparse_indexer_vjp": {"backward_support"},
        "tpu_kv_quant_commit_vjp": {"surrogate_fd"},
    }.items():
        assert probes <= {c.name for c in cases[name]["checks"] if c.passed}
    for name in PALLAS_VJPS | JAX_VJPS:
        checks = {check.name: check for check in cases[name]["checks"]}
        anchor = checks["anchored_adjoint"]
        details = dict(anchor.details)
        assert anchor.passed and details["vjp_error"] <= details["vjp_threshold"]
    for name in JAX_VJPS:
        assert data["provenance"][name] == "pure_jax"
    assert set(data["mlir_exports"]) == {"v5e", "v6e"}
    for export in data["mlir_exports"].values():
        assert export["passed"], export
        for name in JAX_VJPS:
            row = export["cases"][name]
            assert row["passed"] and row["provenance"] == "pure_jax"
            assert row["tpu_custom_calls"] == row["launches"] == 0
            assert row["export_scope"] == "generic_tpu_stablehlo"
        for name in INFERENCE | PALLAS_VJPS:
            row = export["cases"][name]
            assert row["passed"] and row["provenance"] == data["provenance"][name] == "live_pallas"
            assert 0 < row["vmem_bytes"] <= 16 << 20
            assert row["tpu_custom_calls"] >= row["launches"] > 0


@pytest.fixture
def prepared(jax, request):
    registry = tpu.build_tpu_registry(interpret=True)
    spec = registry.get_case(request.param)
    adapter = registry.resolve_backend("tpu")
    op = adapter.run_case(spec, shape=dict(spec.default_shape), arch=None, cold=False)
    try:
        inputs, masks = spec.make_inputs(30017, dict(spec.default_shape), ALL_LANES)
        yield spec, op, inputs, masks
    finally:
        assert op.wipe()


@pytest.mark.parametrize("prepared", sorted(INFERENCE), indirect=True)
def test_poison_replay_reuses_one_executable(prepared):
    spec, op, inputs, masks = prepared
    clean, poisoned = make_two_pass_inputs(inputs, masks)
    assert any(not np.isfinite(x).all() for x in poisoned.values())
    first = op(clean)
    replay = op(poisoned)
    assert first and first.keys() == replay.keys()
    for key, original in first.items():
        other = replay[key]
        assert np.isfinite(original).all() and original.shape == other.shape
        assert original.dtype == other.dtype and original.tobytes() == other.tobytes()
    if spec.name == "tpu_shortlist_w8a8":
        assert np.isnan(poisoned["scales"][0])
        assert np.all(poisoned["ids"][int(clean["count"]):] == np.iinfo(np.int64).max)
        empty = op(dict(clean, count=np.array(0, np.int32)))
        assert empty["invalid"].all() and not first["invalid"].all()
    assert op.compile_count == 1 and op.graph_recaptures == 0


@pytest.mark.parametrize("prepared,key", [
    ("tpu_rms_projection_vjp", "d_x"), ("tpu_kv_quant_commit_vjp", "d_kv"),
    ("tpu_sparse_indexer_vjp", "d_v"),
], indirect=["prepared"])
def test_adjoint_rejects_doubled_input_gradient(prepared, key):
    spec, op, inputs, _ = prepared
    got = op(inputs)
    ref = spec.make_reference()(inputs)
    got[key] *= 2
    checks = spec.probes(op, inputs, got, ref, Tier.STANDARD, {"adjoint"})
    anchor = next(record for record, *_ in checks if record.name == "anchored_adjoint")
    details = dict(anchor.details)
    assert not anchor.passed and details["vjp_error"] > details["vjp_threshold"]


def test_episode_wipe_and_fence_fault(jax):
    receipt = tpu.verify_episode_wipe(interpret=True)
    assert receipt["passed"] and receipt["verify_zero_u64"] == 0
    assert receipt["deleted"] and receipt["host_clean"] and receipt["clean_parity"]
    assert receipt["bytes_wiped"] > 0 and receipt["host_bytes_wiped"] > 0
    assert receipt["buffers_wiped"] == (5 if receipt["pinned_host"] else 3)
    assert receipt["fault_quarantined"]
    assert receipt["state_poisoned"] and receipt["donation_verified"] == receipt["pointer_verified"]


def test_episode_wipe_exception_is_a_numerical_failure(monkeypatch):
    monkeypatch.setattr(tpu, "verify_episode_wipe", Mock(side_effect=RuntimeError("fence failed")))
    # Exercise the actual episode probe through the CPU runner without requiring JAX.
    case = tpu._episode_case(True)
    spec = replace(tpu._spec("tpu_episode_wipe", "v6e", True),
                   make_candidate=lambda: case.candidate, probes=case.probes)
    report = tpu.run_suite(registry=default_registry().register_case(spec), ops=(spec.name,),
                           checks=("episode",), shrink=False)
    assert report.exit_code == 1 and report.failures[0].check_name == "episode_wipe"
    assert not report.checks_summary["errors"]
    record = next(c for c in report.cases[0]["checks"] if c.name == "episode_wipe")
    assert record == tpu.CheckRecord("episode_wipe", 1., 0., False,
                                     details=(("error", "RuntimeError: fence failed"),))


@pytest.mark.parametrize("ok", [True, False])
def test_certification_forwards_tier_and_verdict(jax, monkeypatch, ok):
    from selkie.backends.tpu_pallas import cert_perf, live_cert
    from selkie.backends.tpu_pallas.emit import KERNELS

    check = Mock(return_value=({"ok": ok}, None))
    publish = Mock()
    monkeypatch.setattr(tpu, "run_tpu_numcheck", check)
    monkeypatch.setattr(live_cert, "_publish", publish)
    monkeypatch.setattr(live_cert, "_ram_environment", lambda: None)
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    groups = [{key: {"verdict": "✓"} for key in KERNELS}, {"causal_slice_lower": {}}, {"train_emit": {}}]
    monkeypatch.setattr(live_cert, "_case_groups", Mock(side_effect=groups))
    monkeypatch.setattr(live_cert, "_static_isolation", dict)
    monkeypatch.setattr(live_cert, "_stage1", Mock(return_value={}))
    monkeypatch.setattr(cert_perf, "abba_perf", Mock(return_value={}))
    x64 = jax.config.x64_enabled
    try:
        code = live_cert.main(["--mode", "interpret", "--arch", "v5e", "--allow-non-ram-out",
                               "--skip-xprof", "--numcheck-tier", "quick"])
    finally:
        jax.config.update("jax_enable_x64", x64)
    check.assert_called_once_with(tier="quick", arch="v5e", interpret=True)
    report = publish.call_args.args[1]
    assert report["numcheck"]["verdict"] == report["verdict"] == ("✓" if ok else "✗")
    assert report["failure_reasons"] == ([] if ok else ["numcheck"])
    assert code == int(not ok)


@pytest.mark.skipif(not Path("/dev/shm").is_dir(), reason="requires shared memory")
def test_archive_quick_from_standalone_package(jax):
    from selkie.backends.tpu_pallas import stage_remote

    paths, data = stage_remote.pack_selkie_tarball_bytes(stage_remote._ROOT)
    assert "selkie/backends/tpu_pallas/numcheck.py" in paths
    assert paths == sorted(set(paths)) == list(stage_remote._EXPLICIT_ALLOWLIST)
    assert {p for p in paths if p.startswith("selkie/numcheck/")} == {
        "selkie/numcheck/" + p.name for p in (stage_remote._ROOT / "selkie/numcheck").glob("*.py")
    }
    with tempfile.TemporaryDirectory(dir="/dev/shm") as root:
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            archive.extractall(root, filter="data")
        cwd = Path(root) / "selkie/backends/tpu_pallas/standalone"
        # Support JAX installed into a separate target directory without
        # exposing any checkout or adding the target to the module path.
        for package in ("jax", "jaxlib", "numpy", "ml_dtypes", "scipy", "opt_einsum"):
            source = Path(importlib.util.find_spec(package).origin).parent
            (cwd / package).symlink_to(source, target_is_directory=True)
        env = dict(os.environ, PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1", JAX_PLATFORMS="cpu",
                   OPENBLAS_NUM_THREADS="1", TMPDIR=root)
        run = subprocess.run([sys.executable, "-B", "-m", "selkie.backends.tpu_pallas.numcheck", *QUICK],
                             cwd=cwd, env=env, capture_output=True, text=True, timeout=90)
        assert run.returncode == 0, (run.stdout, run.stderr)
        assert json.loads(run.stdout)["ok"] is True


def test_json_disk_requires_explicit_interpret_opt_in(monkeypatch, tmp_path):
    with monkeypatch.context() as patch:
        patch.setattr(tpu, "_select", lambda *a: pytest.fail("unexpected case selection"))
        patch.setattr(tpu, "run_tpu_numcheck", lambda **kw: pytest.fail("unexpected launch"))
        for flags in ([], ["--list", "--interpret"], ["--list", "--allow-non-ram-out"]):
            with pytest.raises(SystemExit) as refusal:
                tpu.main([*flags, "--json", "/tmp/receipt.json"])
            assert refusal.value.code == 2
    out = tmp_path / "receipt.json"
    assert tpu.main(["--list", "--interpret", "--allow-non-ram-out", "--json", str(out)]) == 0
    assert INFERENCE <= set(json.loads(out.read_text())["cases"])


@pytest.mark.parametrize("option", ["--json", "--json-path"])
def test_unified_tpu_refuses_disk_before_discovery(monkeypatch, tmp_path, capsys, option):
    monkeypatch.setattr(tpu, "_device", lambda *a: pytest.fail("unexpected device discovery"))
    out = tmp_path / "receipt.json"
    assert unified_main(["numcheck", "--backend", "tpu", option, str(out)]) == 2
    assert "/dev/shm" in json.loads(capsys.readouterr().out)["error"]
    assert not out.exists()


def test_unified_tpu_validates_xla_before_discovery_except_list(monkeypatch, capsys):
    monkeypatch.setenv("XLA_FLAGS", "--xla_dump_to=/tmp")
    monkeypatch.setattr(tpu, "_device", lambda *a: pytest.fail("unexpected device discovery"))
    args = ["numcheck", "--backend", "tpu_pallas", "--json"]
    assert unified_main(args) == 2
    assert "XLA_FLAGS" in json.loads(capsys.readouterr().out)["error"]
    assert unified_main([*args, "--list"]) == 0
    assert "tpu_pallas" in json.loads(capsys.readouterr().out)["backends"]


def test_unified_tpu_missing_ram_reports_unavailable(monkeypatch, tmp_path, capsys):
    from selkie.backends.tpu_pallas import ram_paths

    monkeypatch.delenv("XLA_FLAGS", raising=False)
    monkeypatch.setattr(ram_paths, "RAM", tmp_path / "missing")
    monkeypatch.setattr(tpu, "_device", lambda *a: pytest.fail("unexpected device discovery"))
    assert unified_main(["numcheck", "--backend", "tpu", "--json"]) == 4
    output = json.loads(capsys.readouterr().out)
    assert output["backend"] == "tpu" and "unavailable_on_host" in output["error"]


@pytest.mark.skipif(not Path("/dev/shm").is_dir(), reason="requires shared memory")
def test_unified_tpu_restores_environment_and_pins_output(monkeypatch, capsys):
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    monkeypatch.setenv("TMPDIR", "/tmp")
    monkeypatch.setenv("JAX_ENABLE_COMPILATION_CACHE", "true")
    monkeypatch.delenv("XLA_CACHE_DIR", raising=False)
    monkeypatch.delenv("TPU_LOG_DIR", raising=False)
    before = tempfile.tempdir
    scratch = []

    def unavailable(*args):
        root = Path(os.environ["TMPDIR"])
        scratch.append(root)
        assert root.parent == Path("/dev/shm") and root.is_dir()
        assert tempfile.tempdir == os.environ["XLA_CACHE_DIR"] == str(root)
        assert os.environ["TPU_LOG_DIR"] == "disabled"
        assert os.environ["JAX_ENABLE_COMPILATION_CACHE"] == "false"
        raise RuntimeError("no TPU available")

    monkeypatch.setattr(tpu, "_device", unavailable)
    with tempfile.TemporaryDirectory(dir="/dev/shm") as root:
        out = Path(root) / "receipt.json"
        link = Path(root) / "link.json"
        link.symlink_to(out)
        args = ["numcheck", "--backend", "tpu_pallas", "--json", "--json-path"]
        assert unified_main([*args, str(link)]) == 2
        assert not scratch and not out.exists()
        capsys.readouterr()
        assert unified_main([*args, str(out)]) == 4
        assert json.loads(capsys.readouterr().out) == json.loads(out.read_text())
        assert out.stat().st_mode & 0o777 == 0o600
    assert scratch and all(not path.exists() for path in scratch)
    assert tempfile.tempdir == before and os.environ["TMPDIR"] == "/tmp"
    assert os.environ["JAX_ENABLE_COMPILATION_CACHE"] == "true"
    assert "XLA_CACHE_DIR" not in os.environ and "TPU_LOG_DIR" not in os.environ


@pytest.mark.skipif(not Path("/dev/shm").is_dir(), reason="requires shared memory")
def test_unified_tpu_publication_rechecks_leaf_and_keeps_failure(monkeypatch, capsys):
    with tempfile.TemporaryDirectory(dir="/dev/shm") as root:
        out = Path(root) / "receipt.json"
        target = Path(root) / "other.json"

        def fail(**options):
            out.symlink_to(target)
            report = tpu.run_suite(mutation="oob_pad_poison_read", shrink=False)
            return {}, report

        monkeypatch.setattr(tpu, "run_tpu_numcheck", fail)
        monkeypatch.setattr(tpu, "_human", lambda *args: "failed")
        assert unified_main(["numcheck", "--backend", "tpu", "--out", str(out)]) == 1
        assert "numcheck failed to write JSON" in capsys.readouterr().err
        assert out.is_symlink() and not target.exists()
        assert list(out.parent.iterdir()) == [out]


@pytest.mark.skipif(not Path("/dev/shm").is_dir(), reason="requires shared memory")
def test_json_rejects_symlink_components_before_selection(monkeypatch):
    monkeypatch.setattr(tpu, "_select", lambda *a: pytest.fail("unexpected case selection"))
    with tempfile.TemporaryDirectory(dir="/dev/shm") as root:
        folder = Path(root)
        (folder / "alias").symlink_to(folder, target_is_directory=True)
        (folder / "outside").symlink_to("/tmp", target_is_directory=True)
        (folder / "link").symlink_to(folder / "receipt.json")
        for out in (folder / "alias/receipt.json", folder / "outside/receipt.json", folder / "link"):
            with pytest.raises(SystemExit) as refusal:
                tpu.main(["--list", "--json", str(out)])
            assert refusal.value.code == 2
        assert not (folder / "receipt.json").exists()
        assert (folder / "link").is_symlink()


@pytest.mark.skipif(not Path("/dev/shm").is_dir(), reason="requires shared memory")
def test_json_atomic_ram_receipt_and_cleanup(monkeypatch, capsys):
    assert tpu.main(["--list", "--json", "-"]) == 0
    expected = json.loads(capsys.readouterr().out)
    with tempfile.TemporaryDirectory(dir="/dev/shm") as root:
        out = Path(root) / "receipt.json"
        out.write_text("old")
        original = out.stat()
        args = ["--list", "--json", str(out)]
        assert tpu.main(args) == 0
        assert not capsys.readouterr().out
        assert json.loads(out.read_text()) == expected
        assert out.stat().st_ino != original.st_ino
        assert out.stat().st_mode & 0o777 == 0o600
        monkeypatch.setattr(os, "replace", Mock(side_effect=OSError("publish failed")))
        assert tpu.main(args) == tpu.ExitCode.INFRA_ERROR
        assert json.loads(capsys.readouterr().out)["error"] == "publish failed"
        assert json.loads(out.read_text()) == expected
        assert list(out.parent.iterdir()) == [out]


@pytest.mark.skipif(not Path("/dev/shm").is_dir(), reason="requires shared memory")
def test_json_rechecks_leaf_after_selection(monkeypatch):
    with tempfile.TemporaryDirectory(dir="/dev/shm") as root:
        out = Path(root) / "receipt.json"
        target = Path(root) / "other.json"
        select = tpu._select

        def swap(*args):
            out.symlink_to(target)
            return select(*args)

        monkeypatch.setattr(tpu, "_select", swap)
        assert tpu.main(["--list", "--json", str(out)]) != 0
        assert out.is_symlink() and not target.exists()
        assert list(out.parent.iterdir()) == [out]


@pytest.mark.parametrize("limit,expected", [
    ({"compile_s": 0.}, 0), ({"compile_s": 1e-9}, 1),
    ({"max_new_compiles": 1}, 1), ({"budget_s": 0.}, 0),
])
def test_budget_stops_before_next_compile(jax, limit, expected):
    data, report = tpu.run_tpu_numcheck(interpret=True, ops="guarded_dma,w8a8_dense", **limit)
    assert not report.ok and report.exit_code == tpu.ExitCode.INCOMPLETE_BUDGET
    assert report.status == "skipped_due_to_budget" and "tpu_w8a8_dense" in report.skipped
    assert report.cost.compile_count == expected == data["compile_budget"]["compile_count"]
    assert report.cost.compile_ms / 1000 == pytest.approx(data["compile_budget"]["compile_s"])
    assert not data["mlir_exports"]


def test_failed_first_pass_survives_replay_exception(jax, monkeypatch):
    run = tpu._Prepared.__call__

    def broken(op, inputs):
        if op.times:
            raise TimeoutError("replay interrupted")
        result = run(op, inputs)
        result["acc"][0, 0] += 1
        return result

    monkeypatch.setattr(tpu._Prepared, "__call__", broken)
    _, report = tpu.run_tpu_numcheck(interpret=True, ops="w8a8_dense")
    assert report.exit_code == tpu.ExitCode.NUMERICAL_FAIL
    assert report.failures[0].check_name == "forward.acc"
    assert "replay interrupted" in report.checks_summary["errors"][0]


def test_export_error_survives_next_target_timeout(jax, monkeypatch):
    def fail(spec, arch):
        if arch == "v5e":
            raise ValueError("failed first export")
        raise TimeoutError("deadline")

    monkeypatch.setattr(tpu, "_export", fail)
    data, report = tpu.run_tpu_numcheck(interpret=True, ops="guarded_dma")
    assert report.exit_code == tpu.ExitCode.INFRA_ERROR
    assert "failed first export" in report.checks_summary["errors"][0]
    rows = data["mlir_exports"]
    assert not rows["v5e"]["cases"]["tpu_guarded_dma"]["passed"]
    assert rows["v6e"]["skipped"] == ["tpu_guarded_dma"]
    assert report.skipped and data["mlir_export_ms"] > 0 and rows["v5e"]["export_ms"] > 0


def test_failed_single_compile_gate(jax, monkeypatch):
    run = tpu._Prepared.__call__

    def recompile(op, inputs):
        op.executable = None
        return run(op, inputs)

    monkeypatch.setattr(tpu._Prepared, "__call__", recompile)
    _, report = tpu.run_tpu_numcheck(interpret=True, ops="guarded_dma")
    assert report.exit_code == tpu.ExitCode.NUMERICAL_FAIL
    assert report.cost.compile_count == 2 and report.cost.graph_recaptures == 1
    assert any(c.name == "single_compile_gate" and not c.passed for c in report.cases[0]["checks"])


def test_poison_rejects_leaking_candidate(jax, monkeypatch):
    from selkie.backends.tpu_pallas import emit

    bind = emit.emit

    def leaking(name, **opts):
        kernel = bind(name, **opts)

        def run(x, *args, **kwargs):
            return kernel(x, *args, **kwargs) + (x[-1, 0].astype(jax.numpy.int32) - 1)

        return run

    monkeypatch.setattr(emit, "emit", leaking)
    _, report = tpu.run_tpu_numcheck(interpret=True, ops="w8a8_dense", checks="forward,poison")
    assert report.exit_code == tpu.ExitCode.NUMERICAL_FAIL
    assert report.failures[0].check_name == "padding_isolation"


@pytest.mark.parametrize("name,operator,index", [
    ("w8a8_dense", None, 0), ("flash_attn_fp8_kv", None, 1),
    ("rms_projection_vjp", "rms_projection_vjp", 0),
    ("ragged_moe_vjp", "ragged_moe_ffn_vjp", 0),
    ("deltanet_vjp", "gated_deltanet_vjp", 1),
    ("kv_quant_commit_vjp", "_run_op", 5),
    ("sparse_indexer_vjp", "_hybrid_op", 2),
])
def test_production_operands_change_on_replay(jax, monkeypatch, name, operator, index):
    from selkie.backends.tpu_pallas import emit, train_emit

    captured = []

    def observe(fn):
        def wrapped(*args, **kwargs):
            x = args[index]
            if operator == "_run_op":
                assert args[0] == "KVQuantCommit"
                x = x[2]
            elif operator == "_hybrid_op":
                x = x[4]
            if name == "flash_attn_fp8_kv":
                if x.dtype == np.uint8:
                    jax.debug.callback(lambda k, v: captured.append(np.stack((k, v))), x, args[2])
            elif operator is None or operator.startswith("_") or len(x) > len(ALL_LANES):
                jax.debug.callback(lambda a: captured.append(np.copy(a)), x)
            return fn(*args, **kwargs)
        return wrapped

    if operator:
        monkeypatch.setattr(train_emit, operator, observe(getattr(train_emit, operator)))
    else:
        bind = emit.emit
        monkeypatch.setattr(emit, "emit", lambda *a, **kw: observe(bind(*a, **kw)))
    case = tpu._fixture("tpu_" + name, "v6e", True)
    clean, poisoned = make_two_pass_inputs(case.inputs, case.inactive)
    executable = jax.jit(case.candidate).lower(clean).compile()
    for inputs in (clean, poisoned):
        jax.block_until_ready(executable(inputs))
        jax.effects_barrier()
    first, second = captured
    assert first.tobytes() != second.tobytes()
    if name == "w8a8_dense":
        assert second.dtype == np.int8 and set(second[-1]) == {-128, 127}
    elif name == "flash_attn_fp8_kv":
        assert np.any(second[0] == 0x7f) and np.any(second[1] == 0xff)
    elif name == "kv_quant_commit_vjp":
        assert second.dtype == np.int32 and (first == 0).all() and (second == -1).all()
    else:
        assert np.isfinite(first).all() and np.isnan(second).any()


def test_skipped_host_reset_leaks_into_next_episode(jax, monkeypatch):
    from selkie.backends.tpu_pallas import wipe

    original = wipe.TpuEpisodeWiper.wipe

    def missed_reset(owner):
        state = next((a for a in owner._host if a.size == 32 and np.isnan(a).any()), None)
        original(owner)
        if state is not None:
            state.fill(1.)

    monkeypatch.setattr(wipe.TpuEpisodeWiper, "wipe", missed_reset)
    receipt = tpu.verify_episode_wipe(interpret=True)
    assert not receipt["passed"] and not receipt["clean_parity"]
