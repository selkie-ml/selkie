"""Validate imports without importing backends or requiring device SDKs."""
import ast
from graphlib import TopologicalSorter
from pathlib import Path
import sys

from selkie.cli import _imports

ROOT = Path(__file__).resolve().parents[1]
GPU = {"mlx", "torch", "cuda", "cupy", "triton", "jax", "jaxlib"}
METAL_FORBIDDEN = GPU
TPU_FORBIDDEN = {"mlx", "torch", "cuda", "cupy", "triton"}
CUDA_FORBIDDEN = {"torch", "mlx", "jax", "jaxlib"}
L2 = {"target", "schedule", "probe", "sim", "calibrate", "hw_knowledge", "model_sim",
      "hw_catalog", "hw_detect", "hw_bayes", "hw_characterize",
      "sensitivity", "train_sim", "counters"}


ALGEBRA_LAYERS = {"fidelity": 1, "resource_fabric": 2, "timeline": 3, "verify": 3}


def _layer(name):
    parts = name.split(".")
    family = parts[1]
    if family == "algebra":
        return 1 if len(parts) == 2 else ALGEBRA_LAYERS.get(parts[2], 3)
    if family in {"tests", "backends"}:
        return 4
    if family in {"lower", "codegen", "optimize", "runtime", "cli", "__main__", "numcheck", "serve", "jit"}:
        return 3
    return 2 if family in L2 else 1


def test_dynamic_import_aliases(tmp_path):
    from selkie import cli

    root = tmp_path / "selkie"
    root.mkdir()
    code = ("from importlib import import_module as load\n"
            "import importlib as il\n"
            "load('torch')\n"
            "il.import_module(name='cuda')\n"
            "from builtins import __import__ as fetch\n"
            "import builtins\n"
            "fetch('torch')\n"
            "builtins.__import__('jax')\n"
            "import builtins as bi\n"
            "bi.__import__(name='mlx')\n")
    (root / "sim.py").write_text(code)
    expected = [(3, "torch"), (4, "cuda"), (7, "torch"), (8, "jax"), (10, "mlx")]
    assert set(expected) <= set(_imports(ast.parse(code), "selkie"))
    failures = cli._source_checks(root)["No accelerator SDK imports in layers 1–3"]
    assert failures == [f"sim.py:{line} imports {sdk}" for line, sdk in expected]


def test_dynamic_import_alias_discovered_after_call():
    tree = ast.parse("load('outside')\nimport os\nif enabled:\n    from importlib import import_module as load")
    # The top-level Import precedes the Call in breadth-first walk order.
    assert list(_imports(tree, "selkie")) == [(2, "os"), (1, "outside"), (4, "importlib.import_module")]


def test_dag_acyclic():
    paths = {}
    for path in ROOT.rglob("*.py"):
        parts = path.relative_to(ROOT.parent).with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        paths[name] = path
    graph = TopologicalSorter()
    for name, path in paths.items():
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        tree = ast.parse(path.read_text(), filename=str(path))
        for line, target in _imports(tree, package):
            root = target.partition(".")[0]
            detail = f"{path}:{line} imports {target}"
            assert root not in {"experiments", "ops"}, detail
            if name == "selkie":
                continue  # trusted composition root
            if _layer(name) <= 3:
                assert root not in GPU, detail
                assert root in sys.stdlib_module_names | {"numpy", "selkie"}, detail
            if name.startswith("selkie.backends.metal"):
                assert root not in METAL_FORBIDDEN, detail
            if name.startswith("selkie.backends.tpu"):
                assert root not in TPU_FORBIDDEN, detail
            if name.startswith("selkie.backends.cuda"):
                assert root not in CUDA_FORBIDDEN, detail
            if root != "selkie":
                continue
            while target and target not in paths:
                target = target.rpartition(".")[0]
            if name.startswith("selkie.tests.") and target == "selkie":
                continue  # integration tests exercise the public API
            assert target and target != "selkie", detail
            assert _layer(target) <= _layer(name), detail
            if name.startswith("selkie.backends.") and target.startswith("selkie.backends."):
                source, dest = name.split(".")[2], target.split(".")[2]
                assert source == dest or dest in {"base", "metal_common"} and (
                    dest == "base" or source.startswith("metal")
                ), detail
            graph.add(name, target)
    tuple(graph.static_order())


def test_doctor_checks_layer_and_backend_boundaries(tmp_path):
    from selkie import cli

    assert cli._L2 == L2
    assert cli._layer("selkie.codegen") == _layer("selkie.codegen") == 3
    assert cli._layer("selkie.serve.engine") == _layer("selkie.serve.engine") == 3
    for name in ("selkie.jit", "selkie.jit.build_ext", "selkie.jit.dfa_filter"):
        assert cli._layer(name) == _layer(name) == 3
    for family in {*L2, "lower", "codegen", "optimize", "runtime", "cli", "__main__", "serve", "jit",
                   "backends", "tests", "ir", "speculate"}:
        module = "selkie." + family
        assert cli._layer(module) == _layer(module)
    for module, expected in (
        ("selkie.algebra", 1),
        ("selkie.algebra.fidelity", 1),
        ("selkie.algebra.resource_fabric", 2),
        ("selkie.algebra.timeline", 3),
        ("selkie.algebra.verify", 3),
    ):
        assert _layer(module) == cli._layer(module) == expected
    assert _layer("selkie.speculate") == 1 and cli._layer("selkie.speculate") == 1

    root = tmp_path / "selkie"
    cuda = root / "backends" / "cuda_cute"
    cuda.mkdir(parents=True)
    (root / "hw_knowledge.py").write_text("from .lower import plan\n")
    (root / "lower.py").touch()
    (cuda / "driver.py").write_text("import " + ", ".join(sorted(CUDA_FORBIDDEN)) + "\n")
    checks = cli._source_checks(root)
    violations = {line.split(" imports ")[1] for rows in checks.values() for line in rows}
    assert violations == CUDA_FORBIDDEN | {"selkie.lower.plan"}


def test_doctor_reports_loaded_frameworks(monkeypatch, capsys):
    import json
    from selkie import cli

    monkeypatch.setattr(cli, "_source_checks", lambda root: {})
    monkeypatch.setitem(sys.modules, "torch", object())
    monkeypatch.setitem(sys.modules, "mlx.core", object())
    assert cli.main(["doctor", "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    isolation = report["checks"]["Framework isolation"]
    assert not isolation["ok"] and isolation["detail"] == "mlx, torch"
    assert {"torch", "mlx"}.isdisjoint(report["optional_sdks"])
