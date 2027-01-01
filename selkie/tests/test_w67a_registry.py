"""Provider discovery stays lazy and independent of execution capabilities."""
from dataclasses import replace
from types import SimpleNamespace
import sys

import pytest

import selkie
from selkie.runtime import learn_registry as registry
from selkie.runtime.learn_contracts import ArtifactManifest
from selkie.tests.test_w67a_admission import PROBE, durable_receipt, receipt


class Provider:
    probe_source_digest = PROBE
    backend = "cuda_cute"

    def __init__(self, *args):
        self.packet, self.kw = durable_receipt(*args)
        self.probes = self.closed = 0

    def identity(self):
        return self.kw["identity"]

    def calibration_packet(self, request, *, deadline_ns):
        self.probes += 1
        assert request.regime_digest == self.packet.regime_digest
        return self.packet

    def close(self):
        self.closed += 1


def test_lazy_and_ambiguous_alias(monkeypatch):
    assert set(registry.CALIBRATION_MODULES) == {"cuda_cute", "rocm_hip", "metal4", "metal4_nax",
        "metal3_simdgroup", "tpu_pallas", "cpu_sme", "host_cpu"}
    p = selkie.resolve_profile("m5u")
    monkeypatch.setattr(registry, "import_module", lambda *a: pytest.fail("unexpected import"))
    before = set(sys.modules)
    reg = registry.LearningRegistration("new", ("cuda_cute",), "x", "fake", "open")
    with pytest.raises(ValueError):
        registry.register_learning_backend(reg)
    for target in (p, "m5u", "b300_mig1g_sm103", "synthetic"):
        assert registry.resolve_learning_backend(target) is None
    assert registry.resolve_calibration_backend("auto", learning_mode="prediction_only") is None
    assert not (set(sys.modules) - before) & {"torch", "mlx", "jax", "cuda"}


def test_selected_factory_and_rejected_close(monkeypatch):
    provider = Provider()
    calls = []
    module = SimpleNamespace(open_calibration_backend=lambda target: provider,
                             open_learning_backend=lambda *a: pytest.fail("wrong factory"))
    monkeypatch.setattr(registry, "import_module", lambda name: calls.append(name) or module)
    assert registry.resolve_learning_backend("cuda_cute") is provider
    assert not registry.inspect_capabilities(provider).workload_compile
    assert not provider.closed and calls == ["selkie.backends.cuda_cute.learn"]
    assert registry.resolve_learning_backend("rocm_hip") is None
    assert provider.closed == 1


def test_public_discovery_predictions(monkeypatch, tmp_path):
    provider = Provider()
    monkeypatch.setattr(registry, "import_module", lambda name: SimpleNamespace(
        open_learning_backend=lambda target: provider))
    spec = selkie.build_model_spec("decoder_fixture")
    with selkie.open_learning("cuda_cute", root=tmp_path) as session:
        assert session.backend is provider
        result = session.optimize(spec, ctx=128, speculative_ms=(8,))
        assert result.physical_accepted and not result.certified_gain
        assert result.optimize_result.profile.direct_launch_us == pytest.approx(3.6787, abs=.0001)
    report = selkie.tune(spec, "cuda_cute", root=tmp_path, budget_s=2., ctx=128, draft_ms=(0,))
    assert report.calibrated_channels == ("bw", "direct_launch")
    assert report.cells[0].predicted_ms and not report.certified_gain
    assert provider.probes == 1 and provider.closed == 2


@pytest.mark.parametrize("backend,fmt", [("rocm_hip", "hip_so"), ("cpu_sme", "cpu_so"),
    ("host_cpu", "cpu_so"), ("host_cpu", "shared_lib"), ("cpu_sme", "shared_lib")])
def test_manifest(backend, fmt):
    manifest = ArtifactManifest(*([PROBE]*5), backend, fmt, 1)
    assert manifest == ArtifactManifest.from_dict(manifest.to_dict())
    with pytest.raises(ValueError):
        replace(manifest, format="cubin")


def test_adapter_wire_records():
    from selkie.runtime.learn_contracts import (BatchTimingV1, LaunchDiagnosticsV1,
        LearningCapabilities, RoofPacket, RoofRequest)
    packet, kw = receipt()
    timings = BatchTimingV1("cuda_event", "graph_parallel", 4, 8, (8., 12.), (2., 3.), .2, .5)
    diagnostics = LaunchDiagnosticsV1(3., .5, .7, .2, 2., -.1, "incremental")
    caps = registry.inspect_capabilities(Provider())
    packet = replace(packet, launch_diagnostics=diagnostics, regime_payload={"dma_slots": 2})
    assert LaunchDiagnosticsV1.from_dict(diagnostics.to_dict()) == diagnostics
    assert LearningCapabilities.from_dict(caps.to_dict()) == caps
    assert RoofPacket.from_dict(packet.to_dict()) == packet
    assert RoofRequest.from_dict(kw["request"].to_dict()) == kw["request"]
    assert BatchTimingV1.from_dict(timings.to_dict()) == timings
    with pytest.raises(ValueError):
        replace(timings, raw_us=(2., 2.))
    with pytest.raises(ValueError):
        replace(caps, roof_channels=frozenset({"pmu"}))


def test_native_fit_and_injected_evidence_are_independent(tmp_path):
    from selkie.runtime.learn_artifacts import BoundLearningBackend
    from selkie.runtime.learn_contracts import CalibrationBackend
    class Placeholder(CalibrationBackend):
        def roof_packet(self, request, *, deadline_ns):
            raise NotImplementedError
    for missing in (BoundLearningBackend(), Placeholder()):
        assert not registry.inspect_capabilities(missing).roof_channels
    provider = Provider()
    calls = []
    def fit(packet, *, records, anchors):
        calls.append((packet, records, anchors))
        return {"provider": "ok"}
    provider.fit_calibration = fit
    with selkie.open_learning(backend=provider, evidence=object(), root=tmp_path) as session:
        assert session.calibrate().bw_accepted
        assert session.provider_diagnostics == {"provider": "ok"}
        assert calls == [(provider.packet, (), ())]


def test_discovery_is_in_tune_budget(monkeypatch, tmp_path):
    now = [0]
    provider = Provider()
    def slow_factory(target):
        now[0] += 2_000_000_000
        return provider
    monkeypatch.setattr(registry, "import_module", lambda name: SimpleNamespace(open_calibration_backend=slow_factory))
    result = selkie.tune(selkie.build_model_spec("decoder_fixture"), "cuda_cute", budget_s=.001,
                         clock_ns=lambda: now[0], root=tmp_path, draft_ms=(0,))
    assert result.status == "budget_exhausted" and result.elapsed_s == 2.
    assert provider.closed == 1 and not provider.probes and not list(tmp_path.iterdir())


@pytest.mark.parametrize("partial", [False, True])
def test_explicit_profile_survives_discovery(monkeypatch, tmp_path, partial):
    from selkie.target import replace_profile_consistent
    provider = Provider()
    supplied = replace_profile_consistent(provider.identity().profile, issue_us=.75, direct_launch_us=9.)
    if partial:
        provider.packet = replace(provider.packet, channels=("bw",))
    else:
        provider.packet = replace(provider.packet, validation=())
    monkeypatch.setattr(registry, "import_module", lambda name: SimpleNamespace(
        open_calibration_backend=lambda target: provider))
    monkeypatch.setenv("SELKIE_LEARN_DIR", str(tmp_path))
    result = selkie.optimize(selkie.build_model_spec("decoder_fixture"), supplied, ctx=128, speculative_ms=(8,))
    assert result.profile.issue_us == .75 and result.profile.direct_launch_us == 9.
    if partial:
        assert result.profile.dram_write_gbs == pytest.approx(916.59, abs=.01)
    else:
        assert result.profile == supplied
