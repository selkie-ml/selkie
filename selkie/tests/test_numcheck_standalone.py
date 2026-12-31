"""Source boundary and independent extension checks."""
import ast
from dataclasses import FrozenInstanceError, replace
import io
import json
from pathlib import Path
import sys

import pytest

from selkie.cli import _imports, _layer, main
from selkie.numcheck.registry import CPUAdapter, NumcheckRegistry, default_registry
from selkie.numcheck.runner import run_suite


ROOT = Path(__file__).resolve().parents[1]


def test_standalone_sources():
    banned = ["geo" + "meter", "frontier" + "_4way", "geo" + "meter_frontier",
              "ink" + "ling", "ds" + "park", "lo" + "d_", "/Users/" + "smat", "/home/" + "lod"]
    paths = [*(ROOT / "numcheck").rglob("*.py"), *(ROOT / "tests").glob("test_numcheck_*.py"),
             *(ROOT / "backends").glob("*/numcheck.py")]
    for path in paths:
        source = path.read_text()
        assert not any(word.lower() in source.lower() for word in banned), path.name
        if path.parent.name == "tests" or path.parent.parent.name == "backends":
            continue
        assert _layer(f"selkie.numcheck.{path.stem}") == 3
        tree = ast.parse(source)
        for _, name in _imports(tree, "selkie.numcheck"):
            assert name.partition(".")[0] in sys.stdlib_module_names | {"selkie", "numpy"}
            assert name != "selkie"
            if name.startswith("selkie."):
                assert _layer(name) <= 3
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                assert getattr(node.func, "id", None) not in {"eval", "exec"}


def test_register_external_case_and_backend():
    base = default_registry()
    case = replace(base.get_case("quant_gemm"), name="external_dot")

    class External(CPUAdapter):
        name = "external"

        def run_case(self, spec, *, shape, arch, cold):
            assert arch == "test" and cold
            return spec.make_candidate()

    registry = base.clone().register_case(case).register_backend(
        "external", External, metadata=(("precision", "fp64"),))
    assert base.clone() == base and base.clone() is not base
    assert case.name not in base.list_cases() and "external" not in base.list_backends()
    assert registry.resolve_backend("external").name == "external"
    report = run_suite(registry=registry, backend="external", ops=(case.name,), cold=True, arch="test")
    assert report.ok and report.cost.cold_vs_warm == "cold"
    with pytest.raises(FrozenInstanceError):
        registry.cases = ()
    with pytest.raises(TypeError):
        NumcheckRegistry(cases=[])
    with pytest.raises(ValueError):
        registry.register_case(case)
    with pytest.raises(ValueError):
        registry.register_backend("external", External)
    with pytest.raises((ValueError, TypeError)):
        registry.register_backend("other", External, metadata=[])


def test_cli_lazy_backend_discovery(capsys):
    assert default_registry().list_backends() == ("cpu",)
    for name in ("cpu", "cuda", "cuda_cute", "tpu", "tpu_pallas", "metal4", "metal4_nax",
                 "cpu_sme", "apple_ane"):
        assert main(["numcheck", "--list", "--backend", name, "--json"]) == 0
        listing = json.loads(capsys.readouterr().out)
        assert name in listing["backends"] and listing["cases"]
        code = main(["numcheck", "--tier", "quick", "--backend", name, "--json"])
        output = capsys.readouterr().out
        report = json.loads(output)
        assert report["backend"] == name and report["exit_code"] == code
        if code == 4:
            assert name != "cpu" and report["ok"] is False and "unavailable_on_host" in output
        else:
            assert code == 0 and report["ok"] and report["cases"]
            assert all(case["name"] in listing["cases"] for case in report["cases"])
    assert default_registry().list_backends() == ("cpu",)
    assert main(["numcheck", "--backend", "nonexistent", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]


def test_cli_lazy_import_failure_and_replay(monkeypatch, capsys):
    import selkie

    def unavailable(module, package):
        assert module == ".backends.tpu_pallas.numcheck"
        raise ImportError("missing SDK")

    monkeypatch.setattr(selkie, "import_module", unavailable)
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"backend": "tpu"}'))
    assert main(["numcheck", "--repro", "-", "--json"]) == 4
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is False and "unavailable_on_host" in result["error"]
    assert main(["numcheck", "--backend", "tpu", "--json", "a", "--out", "b"]) == 2
    assert "destination" in json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize("requested,recorded", [("cpu", "tpu"), ("tpu", "cpu")])
def test_cli_explicit_replay_backend_mismatch(monkeypatch, capsys, requested, recorded):
    import selkie

    monkeypatch.setattr(selkie, "import_module", lambda *a: pytest.fail("unexpected backend import"))
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"backend": recorded})))
    assert main(["numcheck", "--backend", requested, "--repro", "-", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "replay backend does not match requested backend"


@pytest.mark.parametrize("first,second", [("--json-path", "--out"), ("--out", "--json-out"),
                                          ("--json-out", "--json-path"), ("--out", "--out")])
def test_cli_rejects_duplicate_output_paths(capsys, tmp_path, first, second):
    path = str(tmp_path / "report.json")
    assert main(["numcheck", "--json", first, path, second, path]) == 2
    assert "destination" in json.loads(capsys.readouterr().out)["error"]
    assert not Path(path).exists()


@pytest.mark.parametrize("verdict,expected", [(0, 4), (1, 1), (3, 3), (4, 4)])
def test_cli_publication_error_keeps_verdict(monkeypatch, capsys, tmp_path, verdict, expected):
    import selkie

    def dispatch(*args, **kwargs):
        return {"exit_code": verdict}, "report", verdict

    monkeypatch.setattr(selkie, "_dispatch_numcheck_backend", dispatch)
    path = tmp_path / "missing" / "report.json"
    assert main(["numcheck", "--backend", "external", "--json", "--out", str(path)]) == expected
    output = capsys.readouterr()
    assert "numcheck failed to write JSON — " in output.err
    assert json.loads(output.out)["exit_code"] == verdict


def test_cli_errors_and_selection(capsys, tmp_path):
    for opts in (["--ops", "unknown"], ["--checks", "invalid"], ["--backend", "bad"],
                 ["--budget-s", "nan"], ["--max-new-compiles", "-1"]):
        assert main(["numcheck", *opts, "--json"]) == 2
        assert json.loads(capsys.readouterr().out)["error"]
    with pytest.raises(SystemExit) as bad:
        main(["numcheck", "--tier", "bad", "--json"])
    assert bad.value.code == 2
    assert json.loads(capsys.readouterr().out)["error"]
    path = tmp_path / "report.json"
    for opt in ("--json", "--json-path", "--out", "--json-out"):
        assert main(["numcheck", "--ops", "quant_gemm,topk_moe", "--ops", "kv_quant_commit",
                     "--checks", "poison", "--checks", "forward", opt, str(path)]) == 0
        result = json.loads(path.read_text())
        assert result["ok"] and len(result["cases"]) == 3
        assert result["cost"]["compile_count"] == 0
    assert main(["numcheck", "--list", "--json"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert listing["backends"] == ["cpu"] and len(listing["cases"]) == 8
