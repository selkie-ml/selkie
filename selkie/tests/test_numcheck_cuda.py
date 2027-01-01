"""Offline CUDA contracts, fixture math and failure attribution."""
import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from selkie.backends.cuda_cute import graph_runner as graph, numcheck as nc, stage_open, stage_remote
from selkie.dsl import WorkWindow
from selkie.numcheck import ExitCode, default_registry
from selkie.numcheck.bank import ALL_LANES, make_two_pass_inputs
from selkie.numcheck.runner import run_suite as shared_suite

ROOT = Path(__file__).resolve().parents[1]
MODULE = "selkie.backends.cuda_cute.numcheck"


def test_registry_and_unavailable(monkeypatch):
    base = default_registry()
    assert nc.register(base).list_backends() == ("cpu", "cuda", "cuda_cute")
    assert base.list_backends() == ("cpu",)
    registry = nc.default_cuda_registry()
    assert set(nc._OPS) <= set(registry.list_cases())
    monkeypatch.setattr(nc.cuda_driver, "cuda_available", lambda: False)
    for backend in ("cuda", "cuda_cute"):
        adapter = registry.resolve_backend(backend)
        assert isinstance(adapter, nc.CudaNumcheckAdapter)
        assert not adapter.available()
        assert adapter.info()["needs_compile"] and adapter.info()["torch_ops"] == 0
        result = shared_suite(registry=registry, backend=backend)
        assert result.exit_code == ExitCode.INFRA_ERROR and not result.cases
        with pytest.raises(RuntimeError, match="unavailable_on_host"):
            adapter.run_case(registry.get_case("gemm_fp8"), shape={"size": 1}, arch=None, cold=True)
    assert nc.make_adapter("sm89").info()["arch"] == "sm89"


@pytest.mark.parametrize("arch,version", [("sm80", (12, 4)), ("sm89", (12, 3))])
def test_missing_fp8_support_is_unavailable(monkeypatch, arch, version):
    monkeypatch.setattr(nc.cuda_driver, "cuda_available", lambda: True)
    monkeypatch.setattr(nc.cuda_driver, "nvcc_path", lambda: "nvcc")
    monkeypatch.setattr(nc.nvcc_probe, "_device_arch", lambda: arch)
    monkeypatch.setattr(nc, "_device_name", lambda: "test device")
    monkeypatch.setattr(nc.nvcc_probe, "_checked_toolchain", lambda *args: (*args, version, "test"))
    report = nc.run_suite(ops=("gemm_fp8",))
    assert report.exit_code == ExitCode.INFRA_ERROR and not report.cases
    assert report.checks_summary["errors"] == (
        "unavailable_on_host: the CUDA suite requires native FP8 MMA and CUDA 12.4+",)


def test_cli(tmp_path):
    def run(args, code):
        process = subprocess.run([sys.executable, "-B", "-m", MODULE, *args], text=True,
                                 env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True)
        assert process.returncode == code, (process.stdout, process.stderr)
        return process.stdout

    listing = json.loads(run(["--list", "--json"], 0))
    assert {"cuda", "cuda_cute"} <= set(listing["backends"])
    assert set(nc._OPS) <= set(listing["cases"])
    assert json.loads(run(["--ops", "bad", "--json"], 2))["error"]
    path = tmp_path / "receipt.json"
    run(["--tier", "quick", "--budget-s", "60", "--arch", "sm89", "--cold",
         "--ops", "gemm_fp8,ce_vjp", "--checks", "forward,poison", "--json-path", str(path)], 4)
    result = json.loads(path.read_text())
    assert not result["ok"] and result["status"] == "infra_error" and result["backend"] == "cuda"
    assert "unavailable_on_host" in result["cuda_numcheck"]["errors"][0]
    assert result["cost"]["launches"] == result["cost"]["compile_count"] == 0
    assert result["cuda_numcheck"]["wipe_summary"]["verify_zero_u64"] is None


def test_source_contract():
    banned = ["geo"+"meter", "frontier"+"_4way", "geo"+"meter_frontier", "ink"+"ling",
              "ds"+"park", "lo"+"d_", "/Users/"+"smat", "/home/"+"lod"]
    source = Path(nc.__file__).read_text()
    for text in (source, Path(__file__).read_text(), nc.cuda_source()):
        assert not any(word.lower() in text.lower() for word in banned)
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "torch" for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "torch"
        if isinstance(node, ast.Name):
            assert node.id != "torch"


def test_manifests(tmp_path):
    files = set(stage_remote.collect_selkie_cuda_allowlist())
    required = {"selkie/numcheck/"+p.name for p in (ROOT/"numcheck").glob("*.py")}
    required.add("selkie/backends/cuda_cute/numcheck.py")
    assert required <= files
    assert not any("/tests/" in p or p.endswith(".md") for p in files)
    stage = tmp_path / "open"
    receipt, _ = stage_open.build(stage)
    assert receipt == stage_open.gate(stage)
    assert required <= set(stage_open.manifest())
    subprocess.run([sys.executable, "-B", "-c", """
from selkie.backends.cuda_cute import numcheck
from selkie import epsilon, proof_kernel, w53_api
from selkie.numcheck import cegar, translation
import sys
assert cegar.Cert is epsilon.Cert is w53_api.Cert
assert not {'torch', 'mlx'}.intersection(sys.modules)
assert numcheck.default_cuda_registry().get_case('adamw_step')
assert 'nc_eager' in numcheck.cuda_source('sm103')
assert 'torch' not in sys.modules
"""], cwd=stage, env=dict(os.environ, PYTHONPATH=""), check=True)


def test_graph_mutation_and_scrub():
    plan = graph.build_causal_zero_fill_plan(WorkWindow("rows", 2, 7, 0b01111100),
                                             arch="sm89", bucket_m=8, row_bytes=32)
    driver = graph.MockCudaGraphDriver()
    session = graph.CudaGraphSession(plan, driver=driver)
    a = np.arange(256, dtype=np.uint8)
    b = 255-a
    with pytest.raises(RuntimeError):
        session.write_slot("causal_src", a)
    with session:
        mirror = session.episode_buffers["causal_src"]
        with pytest.raises(ValueError):
            session.write_slot("unknown", a)
        for bad in (b"", b"x"*257, a[::2], memoryview(a[::2]), np.array([None], object),
                    memoryview(np.array([None], object))):
            with pytest.raises(ValueError):
                session.write_slot("causal_src", bad)
        session.quarantined = True
        with pytest.raises(RuntimeError):
            session.write_slot("causal_src", a)
        session.quarantined = False
        for i, data in enumerate((a, b.tobytes(), bytearray(a), memoryview(a), a)):
            session.write_slot("causal_src", data)
            receipt = session.launch_round(nc.pack_round_control_block(bucket_m=8, ltw_epoch=i+1),
                                           staging_offset=nc._OFFSETS[i])
            assert receipt.recaptures == 0 and receipt.exec_updates == i
            snapshot = session.read_slot("causal_dst")
            expected = b if i == 1 else a
            np.testing.assert_array_equal(mirror, expected)
            np.testing.assert_array_equal(snapshot[64:224], expected[64:224])
        session.write_slot("causal_src", b"xyz")
        assert mirror[:3].tobytes() == b"xyz" and mirror[3:].tobytes() == a[3:].tobytes()
    assert driver.instantiations == 1 and session.wipe_receipt.passed
    assert not mirror.any() and not snapshot.any() and a.any()
    with pytest.raises(RuntimeError):
        session.write_slot("causal_src", a)


def test_failed_graph_wipe_blocks_upload():
    driver = graph.MockCudaGraphDriver(inject_wipe_fault=True)
    session = graph.CudaGraphSession(nc._graph_plan("sm89"), driver=driver).open_episode()
    session.write_slot("input", b"test")
    with pytest.raises(RuntimeError):
        session.close_episode()
    assert session.quarantined
    with pytest.raises(RuntimeError):
        session.write_slot("input", b"test")


@pytest.mark.parametrize("arch", ["sm89", "sm90", "sm103"])
def test_native_source_and_dispatch_signatures(arch):
    source = nc.cuda_source(arch)
    assert "torch" not in source.lower() and not re.search(r"@[a-z]", source)
    for symbol in ("selkie_cert_w8a8_mma_int32", "selkie_cert_q4_g64_linear",
                   "selkie_cert_flash_decode", "selkie_cascade_prefix_pass1",
                   "selkie_cascade_suffix_merge_pass2", "delta_chain", "selkie_cert_deltanet_verify_commit",
                   "selkie_sparse_indexer_attention_d256", "head_quantize", "head_dot",
                   "selkie_train_fwd", "selkie_train_dx", "selkie_train_dw",
                   "selkie_train_rmsnorm_bwd", "selkie_train_swiglu_bwd", "selkie_train_ce_bwd",
                   "selkie_train_adamw_step", "selkie_cert_verify_zero_u64", "selkie_graph_transfer",
                   "m16n8k32.row.col.f32.e4m3.e4m3.f32", "m16n8k16.row.col.f32.bf16.bf16.f32"):
        assert symbol in source
    assert source.count("{") == source.count("}")

    def launch(symbol, arrays, *dims):
        signature = re.search(r'extern "C" int '+symbol+r'\(([^)]*)\)', source).group(1)
        params = signature.split(",")
        assert len(params) == len(arrays)+len(dims)+int(symbol.startswith("selkie_cert_"))
        for p, a in zip(params, arrays):
            assert a.flags.c_contiguous and "*" in p
            assert a.itemsize == (2 if any(s in p for s in ("short", "half", "Input", "bfloat16"))
                                  else 1 if "int8_t" in p else 4)

    for spec in nc.cuda_cases():
        if spec.name != "graph_replay":
            data, inactive = spec.make_inputs(32, dict(spec.default_shape), ALL_LANES)
            expected = spec.make_reference()(data)
            out = nc._native(spec.name, make_two_pass_inputs(data, inactive)[1], launch)
            assert {k: v.shape for k, v in out.items()} == {k: v.shape for k, v in expected.items()}


@pytest.mark.parametrize("spec", nc.cuda_cases("standard"), ids=lambda s: s.name)
def test_reference_and_comparator(spec):
    inputs, mask = spec.make_inputs(30017, dict(spec.default_shape), ALL_LANES)
    clean, poison = make_two_pass_inputs(inputs, mask)
    ref = spec.make_reference()(clean)
    replay = spec.make_reference()(poison)
    for key, expected in ref.items():
        assert expected.dtype.kind in "iub" or expected.dtype == np.float64
        assert np.isfinite(expected).all()
        np.testing.assert_array_equal(expected, replay[key])
    checks = frozenset(spec.check_kinds)
    records = list(spec.probes(None, clean, ref, ref, nc.Tier.QUICK, checks))
    assert records and all(record.passed for record, *_ in records)
    if "adjoint" in checks:
        assert records[-1][0].name == "adjoint_dot" and records[-1][0].max_error < 1e-12
        # Differentiate the independent primal along the stored tangent.
        h = 1e-5
        values = []
        for step in (-h, h):
            trial = {k: a.astype(float)+step*clean["v"+k] if "v"+k in clean else a
                     for k, a in clean.items()}
            primal = spec.make_reference()(trial)
            values.append(primal["loss" if "loss" in ref else "y"])
        np.testing.assert_allclose((values[1]-values[0])/(2*h), ref["j"], atol=1e-7, rtol=1e-5)
    broken = {k: a.copy() for k, a in ref.items()}
    next(iter(broken.values())).flat[0] += 1
    assert not all(c.passed for c, *_ in spec.probes(None, clean, broken, ref, nc.Tier.QUICK, checks))


def test_cached_library_and_cold_bypass(monkeypatch, tmp_path):
    compiler = Mock()
    def compile_image(cmd, **kwargs):
        assert "-O3" in cmd and "-std=c++17" in cmd and "-arch=sm_89" in cmd
        assert kwargs["env"]["TMPDIR"] == kwargs["cwd"]
        assert Path(kwargs["cwd"]).parent == tmp_path
        Path(cmd[-1]).write_bytes(b"library")
        return subprocess.CompletedProcess(cmd, 0)
    compiler.side_effect = compile_image
    loader = Mock(return_value=Mock())
    monkeypatch.setattr(nc.subprocess, "run", compiler)
    monkeypatch.setattr(nc.nvcc_probe, "load_ram_cdll", loader)
    monkeypatch.setattr(nc.nvcc_probe, "ram_cache_root", lambda subdir: tmp_path if subdir == "numcheck" else None)
    uncached = nc.make_adapter("sm89")
    uncached.compiler, uncached.nvcc_version = "nvcc", "13"
    monkeypatch.setattr(uncached, "available", lambda: True)
    monkeypatch.setattr(nc, "make_adapter", lambda arch: uncached)
    skipped = nc.run_suite(ops=("gemm_bf16",), max_new_compiles=0)
    assert skipped.status == "skipped_due_to_budget" and not skipped.ok
    assert skipped.exit_code == ExitCode.INCOMPLETE_BUDGET and "gemm_bf16" in skipped.skipped
    assert not compiler.called and not loader.called and not skipped.cost.launches
    for cold, expected in ((True, 1), (False, 0), (True, 1)):
        adapter = nc.CudaNumcheckAdapter("sm89")
        adapter.compiler, adapter.nvcc_version = "nvcc", "13"
        adapter._prepare(cold, allow_compile=cold)
        assert adapter.lib is not None
        adapter._prepare(cold)
        assert adapter.compile_count == expected
        assert (adapter.compile_ms > 0) == bool(expected)
    assert compiler.call_count == 2 and loader.call_count == 3
    assert len(list(tmp_path.glob(f"*{nc.cuda_libs.dll_suffix()}"))) == 1


@pytest.fixture
def simulated_bf16(monkeypatch):
    # Supply a test double only at the launch boundary. Keep the suite, operator,
    # two-pass logic, mutation, comparator and receipt generation intact.
    monkeypatch.setattr(nc.CudaNumcheckAdapter, "available", lambda self: True)
    def prepare(self, cold, allow_compile):
        if allow_compile:
            self.compile_count = 1
            self.lib = object()
    monkeypatch.setattr(nc.CudaNumcheckAdapter, "_prepare", prepare)

    def launch(self, name, arrays, m, n, k):
        assert name == "nc_bf16"
        x, w, y = arrays
        decode = lambda a: (a.astype(np.uint32) << 16).view(np.float32).astype(float)
        y[:] = decode(x)[:m] @ decode(w).T
        self.releases += 1
    monkeypatch.setattr(nc._Operator, "launch", launch)
    return launch


def test_deliberate_corruption_and_repro(simulated_bf16, tmp_path):
    good = nc.run_suite(ops=("gemm_bf16",), cold=True)
    assert good.ok and good.cost.compile_count == 1 and good.cost.launches == 2
    assert [c.name for c in good.cases[0]["checks"]].count("forward.y") == 1
    check = next(c for c in good.cases[0]["checks"] if c.name == "poison_replay_counters")
    assert dict(check.details) == dict(delta_compiles=0, delta_recaptures=0)
    skipped = nc.run_suite(ops=("gemm_bf16",), cold=True, max_new_compiles=0)
    assert skipped.exit_code == ExitCode.INCOMPLETE_BUDGET and not skipped.cost.launches
    dest = tmp_path / "summary.json"
    args = ["--self-check-mutation", "--json-out", str(dest)]
    assert nc.main(args) == ExitCode.NUMERICAL_FAIL
    result = json.loads(dest.read_text())
    assert not result["ok"] and result["failures"] and result["autopsies"]
    assert result["cuda_numcheck"]["wipe_summary"]["passed"]
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps(result["repros"][0]))
    assert nc.main([*args, "--repro", str(recipe)]) == ExitCode.NUMERICAL_FAIL


@pytest.mark.parametrize("timeout", [False, True])
def test_parity_failure_survives_poison_interruption(monkeypatch, simulated_bf16, timeout):
    clock = Mock(return_value=0.)
    monkeypatch.setattr(nc, "_shared_suite", lambda **kwargs: shared_suite(clock=clock, **kwargs))

    def launch(self, *args):
        if not self.first:
            raise RuntimeError("poison launch failed")
        simulated_bf16(self, *args)
        if timeout:
            clock.return_value = nc.TIER_BUDGETS[nc.Tier.QUICK].wall_s + 1.

    monkeypatch.setattr(nc._Operator, "launch", launch)
    report = nc.run_suite(ops=("gemm_bf16",), self_check_mutation=True)
    assert report.exit_code == ExitCode.NUMERICAL_FAIL and not report.ok
    assert len(report.failures) == len(report.autopsies) == len(report.repros) == 1
    assert [c.name for c in report.cases[0]["checks"] if not c.passed] == ["forward.y"]
    if timeout:
        assert report.cost.launches == 1 and "gemm_bf16" in report.skipped
    else:
        assert report.cost.launches == 2 and "poison launch failed" in report.cases[0]["error"]


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("count,extra_ms", [(2, 0), (1, 1), (1, 0)])
def test_compile_limits(monkeypatch, simulated_bf16, late, count, extra_ms):
    limit_ms = 1000 * nc.TIER_BUDGETS[nc.Tier.QUICK].compile_s

    def charge(adapter):
        adapter.compile_count = count
        adapter.compile_ms = limit_ms + extra_ms

    def prepare(self, cold, allow_compile):
        self.lib = object()
        self.compile_count = 1
        if not late:
            charge(self)

    def launch(self, *args):
        simulated_bf16(self, *args)
        charge(self.adapter)

    monkeypatch.setattr(nc.CudaNumcheckAdapter, "_prepare", prepare)
    monkeypatch.setattr(nc._Operator, "launch", launch)
    options = dict(ops=("gemm_bf16",), checks=("forward",), max_new_compiles=1)
    report = nc.run_suite(**options)
    assert report.cost.compile_count == count and report.cost.compile_ms == limit_ms + extra_ms
    if count == 1 and not extra_ms:
        assert report.ok and report.cost.launches == 1
        return
    assert not report.ok and report.status == "skipped_due_to_budget"
    assert report.exit_code == ExitCode.INCOMPLETE_BUDGET and report.checks_summary["verdict"] == "⊘"
    assert "compile budget exceeded" in report.skipped and report.cost.launches == int(late)
    if late:
        failed = nc.run_suite(**options, self_check_mutation=True)
        assert failed.exit_code == ExitCode.NUMERICAL_FAIL and failed.failures and failed.skipped


@pytest.mark.parametrize("fault", [None, "stale", "wipe", "init", "init_wipe"])
def test_bound_graph_native_transfers(monkeypatch, fault):
    import ctypes as ct

    calls, slots = [], {}
    updates = 0
    lib = Mock()
    lib.nc_address.return_value = 12345

    def native(driver, method, *args):
        nonlocal updates
        calls.append(method)
        if method == "session_create":
            driver._handle = ct.c_void_p(42)
        elif method == "slot_pointer":
            args[-1]._obj.value = 100 + args[1]
        elif method == "add_bound_kernel":
            assert args[1] == 12345
            assert [ct.c_void_p.from_address(p).value for p in args[2]] == [100, 101, 102]
        elif method == "instantiate" and fault in ("init", "init_wipe"):
            raise RuntimeError("graph init failed")
        elif method == "transfer":
            _, slot, host, size, upload = args
            if upload:
                assert slot == 0 and size == 128
                if not (fault == "stale" and slot in slots):
                    slots[slot] = np.frombuffer(ct.string_at(host, size), np.float32)
            else:
                assert slot == 1 and size == 96
                ct.memmove(host, slots[slot].ctypes.data, size)
        elif method == "launch":
            epoch = int.from_bytes(args[1][16:24], "little")
            slots[1] = slots[0][:24]*2+epoch
        elif method == "exec_update":
            updates += 1
        elif method == "stats":
            args[2]._obj.value = updates

    def wipe(driver):
        slots.clear()
        return int(fault in ("wipe", "init_wipe")), 0

    def eager(self, symbol, arrays):
        assert symbol == "nc_eager"
        x, rcb, out = arrays
        out[:] = 2*x[:24]+int(rcb.view(np.uint64)[2])
        self.releases += 1

    monkeypatch.setattr(graph.LiveCudaGraphDriver, "_call", native)
    monkeypatch.setattr(graph.LiveCudaGraphDriver, "wipe_and_verify", wipe)
    monkeypatch.setattr(nc._Operator, "launch", eager)
    monkeypatch.setattr(nc.CudaNumcheckAdapter, "available", lambda self: True)
    monkeypatch.setattr(nc.CudaNumcheckAdapter, "_prepare", lambda self, *_: setattr(self, "lib", lib))
    report = nc.run_suite(ops=("graph_replay",), arch="sm89")
    if fault in ("init", "init_wipe"):
        summary = report.checks_summary["wipe_summary"]
        assert "graph init failed" in report.cases[0]["error"] and summary["episodes"] == 0
        assert summary["passed"] == (fault == "init")
        assert report.exit_code == (ExitCode.INFRA_ERROR if fault == "init" else ExitCode.NUMERICAL_FAIL)
        return
    assert calls.count("instantiate") == 1 and calls.count("launch") == 10
    assert report.cost.graph_exec_updates == 8 and report.cost.graph_recaptures == 0
    assert not slots and report.checks_summary["graph_replay"]["rounds"] == 10
    assert report.checks_summary["wipe_summary"]["passed"] == (fault != "wipe")
    assert report.exit_code == (ExitCode.NUMERICAL_FAIL if fault else ExitCode.PASS)


def test_fp8_fp22_and_integer_limits():
    a = np.array([1., 0.])
    for op, delta, ok in (("gemm_fp8", .0019, True), ("gemm_fp8", .0021, False),
                          ("gemm_bf16", .001, False), ("w8a8_mma_int32", 1, False)):
        ref = a.astype(np.int32) if op.startswith("w8") else a
        got = ref.copy()
        got[1] += delta
        record, *_ = next(nc._probes(op, None, None, {"y": got}, {"y": ref}, None, {"parity"}))
        assert bool(record.passed) == ok

