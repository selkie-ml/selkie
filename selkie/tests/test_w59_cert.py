from copy import deepcopy
import json
import subprocess
import sys

import pytest

from selkie._audit import reserved_identifier
from selkie.jit import policy
from tools.w59 import cert, check, regen, spec


def command(module, *args, **kw):
    return subprocess.run([sys.executable, "-m", "tools.w59." + module, *args],
                          cwd=spec.ROOT, text=True, capture_output=True, **kw)


def test_regeneration():
    result = command("regen", "--target", "auto", "--check")
    assert result.returncode == 0, result.stderr
    for target in ("linux_x86_64", "macos_arm64"):
        assert (spec.JIT / "generated" / f"{target}_stencils_gen.hpp").read_bytes() == regen.generate(target)
    for size, count in [(0, 1), (2049, 0), (2048, 17)]:
        with pytest.raises(ValueError):
            spec.check_limits(size, count)
    spec.check_limits(2048, 16)
    with pytest.raises(ValueError):
        regen.markers(bytes.fromhex("5f2403d501208b52222bb672c0035fd6"), 1)


def test_allowlist():
    assert not (check.A & check.B)
    assert len(check.B) == 23
    for owner, allowed in (("a", check.A), ("b", check.B), ("merged", check.A | check.B)):
        assert command("check", "paths", "--owner", owner, input="\n".join(allowed)).returncode == 0
    for path in ("selkie/serve/engine.py", "selkie/jit/abi.h", "tools/w59/../w59/cert.py",
                 "selkie/backends/example.py", "selkie/cli.py"):
        assert command("check", "paths", "--owner", "b", input=path).returncode != 0


@pytest.fixture(scope="module")
def receipt(tmp_path_factory):
    path = tmp_path_factory.mktemp("w59") / "receipt.json"
    result = command("cert", "--suite", "all", "--warmup", "4", "--rounds", "15",
                     "--batch", "64", "--output", str(path))
    assert result.returncode == 0, result.stdout + result.stderr
    assert command("check", "receipts", str(path)).returncode == 0
    return json.loads(path.read_text())


def test_schema(receipt, monkeypatch, tmp_path):
    assert cert.validate_receipt(receipt)
    kw = dict(target=spec.host_target(), op="fused", shape=(4096,))
    assert policy.validate_receipt(receipt, **kw)
    assert not policy.validate_receipt(receipt, **kw, compiler="different compiler")
    assert not policy.validate_receipt(receipt, **kw, features=[])
    assert not policy.validate_receipt(receipt, **dict(kw, shape=(2048,)))
    assert receipt["negative"]["forced_aot"]
    assert receipt["runtime_mode"] == "mock_runtime_standalone"
    path = tmp_path / "mock.json"
    path.write_text(json.dumps(receipt))
    monkeypatch.setenv("SELKIE_W59_RECEIPT", str(path))
    assert not policy.certified("telemetry", (4096,), 10000)


@pytest.mark.parametrize("mutate", [
    lambda r: r.update(stencil_sha256="0"*64),
    lambda r: r.update(source_sha256="0"*64),
    lambda r: r.update(target="unknown"),
    lambda r: r["host"].update(features=[]),
    lambda r: r["host"].pop("compiler"),
    lambda r: r["cases"].pop(),
    lambda r: r["cases"].clear(),
    lambda r: r["cases"][0].update(jit_ns=None),
    lambda r: r["cases"][0]["speedups"].update(table=float("nan")),
    lambda r: r["cases"][0].update(code_bytes=2049),
    lambda r: r["cases"][0]["baselines_ns"].update(table=42),
    lambda r: r["cases"][0]["n_star"].update(ranges=9999),
    lambda r: r["cases"][0].pop("mismatches"),
    lambda r: r["telemetry"].update(post_switch_increments=1),
    lambda r: r["stress"].update(torn=1),
    lambda r: r["latency_us"]["jit"].update(p50=float("inf")),
])
def test_reject_tampering(receipt, mutate):
    r = deepcopy(receipt)
    mutate(r)
    assert not cert.validate_receipt(r)
    assert not policy.validate_receipt(r, target=spec.host_target(), op="dfa", shape=(12, 151936))


def test_reserved_identifiers():
    for name in check.B:
        assert not reserved_identifier(name.encode()), name
        assert not reserved_identifier((spec.ROOT / name).read_bytes()), name


def test_clean_import():
    snippet = """
import sys
from selkie.jit import dfa_filter, telemetry, micro_ops, policy, _native
from selkie.serve.dfa_sampling import sample_dfa_token
assert not {'torch', 'mlx', 'jax'}.intersection(sys.modules)
assert 'selkie.jit.build_ext' not in sys.modules
assert _native._load.cache_info().currsize == 0
print('ZERO_TORCH_MLX_OK')
"""
    assert subprocess.check_output([sys.executable, "-c", snippet], cwd=spec.ROOT,
                                   text=True).strip() == "ZERO_TORCH_MLX_OK"
