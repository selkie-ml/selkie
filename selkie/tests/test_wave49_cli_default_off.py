"""The parser, offline output and filesystem stay unchanged without explicit opt-in."""
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import selkie
from selkie import cli
from selkie.counters import KernelCounterRecord


@pytest.fixture
def trace(tmp_path):
    path = tmp_path / "trace.json"
    row = KernelCounterRecord("attn", "attn", "in_situ_whole_graph", 32.)
    path.write_text(json.dumps([row.to_dict()]))
    return str(path)


def _tables():
    return {p.name: sha256(p.read_bytes()).digest()
            for p in (Path(selkie.__file__).parent / "tables").glob("*.json")}


def test_learning_trace_requires_unambiguous_offline_target(trace, monkeypatch, capsys):
    from selkie.target import SkuFingerprint

    monkeypatch.setattr(cli, "_probe_fn", lambda: pytest.fail("implicit live probe"))
    def run(target):
        return cli.main(["profile", trace, "--learn", "--target", target, "--json"])

    for target in ("auto", "cuda_cute", "metal4_nax"):
        assert run(target) == 1
        assert "catalog" in json.loads(capsys.readouterr().out)["error"]
    path = Path(trace)
    records = json.loads(path.read_text())
    sku = SkuFingerprint.from_target_profile(cli._offline_profile("b200_sm100"))
    path.write_text(json.dumps(dict(sku=sku.to_dict(), records=records)))
    for target in ("auto", "cuda_cute"):
        assert run(target) == 0
        assert json.loads(capsys.readouterr().out)["report"]["target_sku"] == "b200_sm100"
    assert run("metal4_nax") == 1
    capsys.readouterr()
    metal = SkuFingerprint.from_target_profile(cli._offline_profile("m5u"))
    path.write_text(json.dumps([dict(records[0], sku=metal.to_dict())]))
    assert run("metal4_nax") == 0
    assert json.loads(capsys.readouterr().out)["report"]["target_sku"] == "m5_ultra_80c"
    path.write_text(json.dumps([dict(records[0], sku=s.to_dict()) for s in (sku, metal)]))
    assert run("auto") == 1


@pytest.mark.parametrize("command", ("sim", "profile", "optimize"))
def test_offline_bytes_and_additive_opt_in(command, trace, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(import_module("selkie.optimize"), "perf_counter", lambda: 1.)
    monkeypatch.setattr(cli.time, "perf_counter_ns", lambda: 0)
    tables = _tables()
    args = [command, trace if command == "profile" else "decoder_fixture", "--target", "m5u"]
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("SELKIE_LEARN_DIR", raising=False)
    for suffix in ([], ["--json"]):
        assert cli.main(args + suffix) == 0
        expected = capsys.readouterr()
        assert expected.err == "" and "learning" not in expected.out.lower()
        monkeypatch.setenv("SELKIE_LEARN_DIR", trace + "/forbidden")
        assert cli.main(args + suffix) == 0
        assert capsys.readouterr() == expected
        monkeypatch.delenv("SELKIE_LEARN_DIR")
    original = json.loads(expected.out)
    if command == "optimize":
        assert original.keys() == {"model", "target", "incumbent", "best", "pareto_frontier", "search_ms"}
    elif command == "profile":
        assert original.keys() == {"report", "proposals"}
    else:
        assert original.keys() == selkie.simulate_model(selkie.build_model_spec("decoder_fixture"), "m5u").to_dict().keys()
    assert cli.main(args + ["--learn", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    learning = payload.pop("learning")
    assert original == payload
    assert learning["schema"] == "selkie.learn.report.v1"
    assert learning["reasons"] == ["no_live_identity"] and not learning["certified_gain"]
    assert list(home.iterdir()) == [] and _tables() == tables


def test_import_barrier_and_zero_store_access(trace, tmp_path):
    program = """
import os, sys
class Block:
    def find_spec(self, name, *args):
        if name.split('.')[0] in {'mlx', 'torch', 'cupy', 'jax', 'jaxlib', 'triton', 'cuda'}:
            raise AssertionError(name)
        if name.startswith(('selkie.backends', 'selkie.runtime.learn_')):
            raise AssertionError(name)
sys.meta_path.insert(0, Block())
import selkie
assert 'selkie.learn_math' not in sys.modules
assert not any(m.startswith(('selkie.backends', 'selkie.runtime.learn_')) for m in sys.modules)
from selkie import cli
def guard(fn):
    def checked(path, *args, **kwargs):
        if str(path).startswith(os.environ['SELKIE_LEARN_DIR']):
            raise AssertionError(path)
        return fn(path, *args, **kwargs)
    return checked
for name in ('stat', 'lstat', 'open', 'mkdir'):
    setattr(os, name, guard(getattr(os, name)))
for command in ('sim', 'optimize', 'profile'):
    arg = sys.argv[1] if command == 'profile' else 'decoder_fixture'
    assert cli.main([command, arg, '--target', 'm5u', '--json']) == 0
assert not any(m.startswith('selkie.runtime.learn_') for m in sys.modules)
"""
    home = tmp_path / "empty"
    home.mkdir()
    result = subprocess.run([sys.executable, "-B", "-c", program, trace], capture_output=True, text=True,
                            env=dict(os.environ, HOME=str(home), SELKIE_LEARN_DIR=str(home / "hostile")))
    assert result.returncode == 0, result.stderr
    assert "learning" not in result.stdout and not list(home.iterdir())


def test_only_exact_tokens(monkeypatch, capsys):
    monkeypatch.setattr(selkie, "open_learning", lambda *a: pytest.fail("opened learning"))
    assert cli._wants_learn(["sim", "--learn", "--"])
    assert not cli._wants_learn(["sim", "--", "--learn"])
    assert cli._wants_tune(["--version", "tune"])
    assert not cli._wants_tune(["sim", "tune"])
    assert not cli._wants_tune(["--", "tune"])
    for option in ("--lea", "--lear", "--learn=true"):
        with pytest.raises(SystemExit) as exc:
            cli.main(["sim", "decoder_fixture", option])
        assert exc.value.code == 2 and "unrecognized arguments" in capsys.readouterr().err
    for args in ([], ["sim"], ["optimize"], ["profile"]):
        with pytest.raises(SystemExit) as exc:
            cli.main([*args, "--help"])
        help_text = capsys.readouterr().out
        assert exc.value.code == 0 and "--learn" not in help_text and "tune," not in help_text
    for args in (["sim", "--", "--learn"], ["optimize", "tune"]):
        assert cli.main(args) == 1
        assert "Unknown model" in capsys.readouterr().err


@pytest.mark.parametrize("args, conflict", [
    (["optimize", "decoder_fixture", "--physical-overlay", "bad"], "--physical-overlay"),
    (["sim", "decoder_fixture", "--physical-overlay", "bad"], "--physical-overlay"),
    (["sim", "decoder_fixture", "--platform", "bad"], "--platform"),
    (["profile", "bad", "--training"], "--training"),
])
def test_conflicts_before_io(args, conflict, monkeypatch, capsys):
    monkeypatch.setattr(selkie, "open_learning", lambda *a: pytest.fail("opened learning"))
    assert cli.main([*args, "--learn", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["error"] == f"--learn cannot be combined with {conflict}"


@pytest.mark.parametrize("module", ["train_sim", "lower.sharding", "lower.checkpointing"])
def test_lazy_solver_registration_preserves_function_identity(module):
    program = f"""
import selkie.{module}
from selkie import solve_remat, solve_sharding, default_interconnect, train_sim
assert train_sim._remat_solver is solve_remat
assert train_sim._sharding_solver is solve_sharding
assert train_sim._default_interconnect is default_interconnect
import selkie.optimize, selkie.sensitivity, selkie.probe
assert all(map(callable, (selkie.optimize, selkie.sensitivity, selkie.probe)))
"""
    subprocess.run([sys.executable, "-B", "-c", program], check=True)
