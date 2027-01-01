"""The extension API is explicit and does not change the built-in catalog."""
from hashlib import sha256
from types import SimpleNamespace

import pytest

from selkie import _audit, cli, registry
from selkie.models import build_model_spec
from selkie.models.llama import decoder_fixture


def test_scoped_extensions(monkeypatch):
    base = registry.DEFAULT_REGISTRY
    calls = []

    def register(current):
        return (current.register_model("small-demo", decoder_fixture)
                .register_cost_profile("table", (1, 2))
                .register_kernel("copy", lambda x: x)
                .register_cert_hook("inspect", calls.append)
                .register_plan_validator("validate", lambda *args: calls.append(args)))

    def discover(*, group):
        assert group == "selkie.plugins"
        return [SimpleNamespace(name="demo", load=lambda: register)]

    monkeypatch.setattr(registry.metadata, "entry_points", discover)
    loaded = registry.load_entry_point_plugins()
    assert "small_demo" not in base.list_models()
    assert loaded.list_models() == (*base.list_models(), "small_demo")
    assert build_model_spec("small_demo", registry=loaded) == decoder_fixture()
    assert loaded.list_cost_profiles() == ("table",)
    assert loaded.get_cost_profile("table") == (1, 2)
    assert loaded.list_kernels() == ("copy",)
    assert loaded.get_kernel("copy")(42) == 42
    assert loaded.list_cert_hooks() == ("inspect",)
    loaded.get_cert_hooks()[0]("report")
    loaded.validate_plan(1, "decode")
    assert calls == ["report", (1, "decode")]
    with pytest.raises(ValueError, match="Duplicate"):
        loaded.register_model("SMALL_DEMO", decoder_fixture)
    with pytest.raises(TypeError, match="callable"):
        base.register_kernel("bad", None)


def test_plugin_return_type(monkeypatch):
    invalid = SimpleNamespace(name="bad", load=lambda: lambda r: None)
    monkeypatch.setattr(registry.metadata, "entry_points", lambda **kw: [invalid])
    with pytest.raises(TypeError, match="ModelRegistry"):
        registry.load_entry_point_plugins()


def test_source_checks_reject_imports_and_reserved_substrings(tmp_path, monkeypatch):
    root = tmp_path / "selkie"
    root.mkdir()
    token = b"exampleblocked"
    assert not _audit.reserved_identifier(token)
    prefix = sha256(token[:4]).hexdigest()[:8]
    monkeypatch.setitem(_audit._LENGTHS, prefix, {len(token)})
    other = b"exampleguarded"
    candidates = (sha256(token).hexdigest(), sha256(other).hexdigest())
    monkeypatch.setitem(_audit._RESERVED, (prefix, len(token)), candidates)
    assert _audit.reserved_identifier(other.upper())
    assert _audit.reserved_identifier(b"exampleallowed" + token.upper())
    assert _audit.reserved_identifier(b"\0" * ((1 << 20) - 2) + other)
    forbidden = ("numpy", "outside_package", "torch")
    (root / "model.py").write_text("".join(f"import {name}\n" for name in forbidden))
    (root / "table.json").write_text('{"myExampleBlockedKey": 1}')
    (root / "ExampleBlocked.cpp").touch()
    checks = cli._source_checks(root)
    assert len(checks["Only declared imports"]) == 2
    assert checks["No accelerator SDK imports in layers 1–3"]
    assert set(checks["No reserved identifiers"]) == {"table.json", "ExampleBlocked.cpp"}


def test_short_reserved_tokens_require_exact_boundaries(monkeypatch):
    monkeypatch.setattr(_audit, "_RESERVED_TOKENS", frozenset({sha256(b"abc").hexdigest()}))
    assert _audit.reserved_identifier(b"op.ABC()")
    assert _audit.reserved_identifier(b"abc")
    for allowed in (b"xabc", b"abc123", b"abc_def", b"abcD", b"calcs"):
        assert not _audit.reserved_identifier(allowed)
