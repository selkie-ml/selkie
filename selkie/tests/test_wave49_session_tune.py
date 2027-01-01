"""CPU-only exercises of the live adapter boundaries, budgets and admission gates."""
from dataclasses import replace
from importlib import import_module
import json
import math

import pytest

import selkie
from selkie import cli
from selkie.lower.learn_verify import EmpiricalKellyAbbaGate, SequentialAbbaGate, lifetime_log_threshold
from selkie.tests.test_wave49_nonpoisoning_fit import packet_fixture
from selkie.learn_math import Design, Observation, digest_json, summarize
from selkie.runtime.learn_contracts import (Admission, ArtifactManifest, Bundle, CandidateRef,
                                            CompiledGroup, LiveIdentity, MatchedBlock,
                                            OperationalRow, RoofPacket, SafetyProof, StaticDesignRow)
from selkie.runtime.learn_fit import fit_posterior, physical_priors
from selkie.runtime.learn_session import LearningSession, TuneConfig
from selkie.target import CounterSample, LearnKey, SkuFingerprint, SYNTHETIC_M5U_PROFILE as PROFILE


KEY = LearnKey("0.3.0", digest_json(1), "13.4", digest_json(2))
SKU = SkuFingerprint.from_target_profile(PROFILE)
SPEC = selkie.build_model_spec("decoder_fixture")
DESIGN = Design(key_digest=KEY.digest, physical_priors=physical_priors(PROFILE))


def _posterior():
    rows = [Observation("dense", digest_json(3), digest_json(4), (1.,), -.1)]
    p = fit_posterior(summarize(rows, design=DESIGN), profile=PROFILE, key=KEY, design=DESIGN)
    return replace(p, physical=replace(p.physical, mean=(-.02, 0., 0., 0.)), physical_accepted=True,
                   families=(replace(p.families[0], decision="enabled"),))


def _proof(context, **changes):
    return replace(SafetyProof(True, True, 0, None, True, 0, True, True, True, True, context), **changes)


class Clock:
    now = 0

    def __call__(self):
        return self.now


class Backend:
    def __init__(self, **changes):
        self.changes = changes
        self.calls = []
        self.activations = []
        self.restored = []
        self.deadlines = []

    def identity(self):
        self.calls.append("identity")
        return LiveIdentity(KEY, PROFILE, SKU)

    def roof_packet(self, request, *, deadline_ns):
        self.calls.append("roof")
        self.deadlines.append(deadline_ns)
        packet, _ = packet_fixture()
        return RoofPacket(request.key_digest, request.design_digest, request.implementation_digest,
                          packet.training, packet.validation, _proof(request.key_digest))

    def compile_group(self, request, *, deadline_ns):
        self.calls.append("compile")
        self.deadlines.append(deadline_ns)
        experiment, = request.experiments
        manifest = ArtifactManifest(request.key.digest, request.schedule_digest, request.source_digest,
                                    request.abi_digest, digest_json(6), request.backend, "metallib", 10)
        ref = CandidateRef(experiment.context_digest, experiment.schedule_digest, manifest.executable_digest, True)
        return CompiledGroup(manifest, (ref,), True)

    def verify(self, candidate):
        self.calls.append("verify")
        return _proof(candidate.context_digest, **self.changes)

    def measure_block(self, baseline, candidate, *, order, deadline_ns):
        self.calls.append("measure")
        self.deadlines.append(deadline_ns)
        assert candidate.context_digest == baseline.context_digest and baseline != candidate
        self.baseline = baseline
        self.block = MatchedBlock(order, tuple(1200 if x == "A" else 1000 for x in order), (0, 1200, 2400, 3600),
                                  candidate.context_digest, True, True,
                                  (_proof(candidate.context_digest, **self.changes),) * 4)
        return self.block

    def activate(self, candidate, *, checkpoint):
        assert checkpoint == self.baseline
        self.activations.append((candidate, checkpoint))

    def restore(self, checkpoint):
        self.restored.append(checkpoint)

    def close(self):
        self.calls.append("close")


class Evidence:
    def __init__(self):
        self.accepted = _posterior()
        self.current = replace(self.accepted, physical_accepted=False, families=())
        self.rows = []
        self.roofs = []
        self.reads = 0

    def snapshot(self):
        self.reads += 1
        return self.current

    def ingest_roof(self, packet):
        self.roofs.append(packet)
        self.current = self.accepted
        return Admission(True, "physical", (), 1., .1)

    def ingest_operational(self, rows):
        self.rows.extend(rows)
        return Admission(True, "family", (), 1., .1)


class Promotion(SequentialAbbaGate):
    def begin(self, request):
        self.request = request
        return super().begin(request)


def _advance(session):
    for _ in range(32):
        result = session.optimize(SPEC, ctx=128, speculative_ms=(8,))
        if result.certified_gain or result.reasons:
            return result
    pytest.fail("campaign never reached a decision")


class Scheduler:
    def select(self, request):
        self.request = request
        e = request.experiments[0]
        return Bundle((e.experiment_id,), e.executable_ids, .01, .1, 10.)


def test_planning_bypasses_registered_runner(monkeypatch):
    class Runner:
        def compile_and_verify(self, plan):
            raise AssertionError("hardware runner invoked")

        def benchmark_abba(self, incumbent, candidate, *, blocks=8):
            pytest.fail("unexpected measurement")

    module = import_module("selkie.optimize")
    monkeypatch.setitem(module._runners, PROFILE.key.backend, Runner())
    assert not module._plan_for_learning(SPEC, PROFILE).residuals
    with pytest.raises(AssertionError, match="hardware runner invoked"):
        selkie.optimize(SPEC, PROFILE)


@pytest.mark.parametrize("status", ("pending", "crossed"))
def test_prediction_and_deployment_are_independent(tmp_path, status):
    backend, evidence, promotion, scheduler = Backend(), Evidence(), Promotion(), Scheduler()
    original = PROFILE.to_dict()
    with selkie.open_learning(root=tmp_path, backend=backend, evidence=evidence, promotion=promotion,
                              scheduler=scheduler, clock_ns=Clock()) as session:
        assert not backend.calls and not list(tmp_path.iterdir())
        result = (_advance(session) if status == "crossed" else
                  session.optimize(SPEC, ctx=128, speculative_ms=(8,)))
        assert session.export_snapshot().key_digest == KEY.digest
        assert result.physical_accepted and result.initial_gain and result.active_families == ("dense",)
        assert result.optimize_result.profile.dram_read_gbs < PROFILE.dram_read_gbs
        assert PROFILE.to_dict() == original
        assert result.certified_gain == (status == "crossed") == bool(backend.activations)
        assert result.selection == ("certified_candidate" if status == "crossed" else "safe_incumbent")
        assert (result.log_e >= lifetime_log_threshold(1)) == (status == "crossed")
        assert result.comparison_index == 1 and (result.blocks >= 4 if result.certified_gain else result.blocks == 1)
        assert result.compile_cache_hits == 1
        assert scheduler.request.remaining_s == 4.6 and set(backend.deadlines) == {4_600_000_000}
        assert scheduler.request.posterior == result.posterior
        if result.certified_gain:
            assert backend.activations == [(promotion.request.candidate, promotion.request.baseline)]
        payload = json.loads(json.dumps(result.to_learning_dict(), allow_nan=False))
        assert {"posterior", "optimize_result", "sim_report"}.isdisjoint(payload)
        assert payload["schema"] == "selkie.learn.report.v1"
        session.optimize(SPEC, ctx=128, speculative_ms=(8,))
        assert len(evidence.roofs) == backend.calls.count("identity") == 1
    session.close()
    assert backend.calls.count("close") == 1
    with pytest.raises(RuntimeError):
        session.export_snapshot()


@pytest.mark.parametrize("changes", [
    {"max_ulp": 1}, {"wipe_ok": False}, {"leaked_bytes": 1}, {"parity_ok": False},
    {"coverage_ok": False}, {"finite": False}, {"isolation_ok": False},
    {"resources_ok": False}, {"real_bindings": False},
])
def test_no_promotion_without_safety_proof(tmp_path, changes):
    backend = Backend(**changes)
    with selkie.open_learning(root=tmp_path, backend=backend, promotion=Promotion()) as session:
        result = session.optimize(SPEC, ctx=128, speculative_ms=(8,))
    assert not result.certified_gain and result.selection == "safe_incumbent"
    assert "measure" not in backend.calls and not backend.activations


@pytest.mark.parametrize("step", ("snapshot", "roof_packet", "verify", "measure_block", "observe"))
def test_passive_deadline_at_each_dispatch(tmp_path, monkeypatch, step):
    clock, backend, evidence, promotion = Clock(), Backend(), Evidence(), Promotion()
    service = {"snapshot": evidence, "observe": promotion}.get(step, backend)
    original = getattr(service, step)

    def advance(*args, **kwargs):
        answer = original(*args, **kwargs)
        clock.now = 4_600_000_000
        return answer

    monkeypatch.setattr(service, step, advance)
    with LearningSession(root=tmp_path, backend=backend, evidence=evidence,
                         promotion=promotion, clock_ns=clock) as session:
        result = session.optimize(SPEC, ctx=128, speculative_ms=(8,))
    assert result.status == "budget_exhausted" and "budget_exhausted" in result.reasons
    assert result.wall_s == 4.6 and result.selection == "safe_incumbent" and not result.certified_gain
    assert not backend.activations and evidence.reads >= 1
    if step == "snapshot":
        assert backend.calls == ["close"] and not list(tmp_path.iterdir())
    if step in ("roof_packet", "verify"):
        assert "measure" not in backend.calls


def test_simulation_is_never_evidence_and_profile_requires_provenance(tmp_path, monkeypatch, capsys):
    evidence = Evidence()
    evidence.current = evidence.accepted
    with selkie.open_learning(PROFILE, root=tmp_path, evidence=evidence) as session:
        assert session.simulate(SPEC).physical_accepted
        assert session.ingest_profile([{"raw": "trace"}]).status == "diagnostic"
        with pytest.raises(RuntimeError):
            session.export_snapshot()
        sample = CounterSample("tier0_calibration", SKU, "dense", digest_json(8), digest_json(9),
                               1., 0., 0., .01, 1.02, parity_ok=True)
        row = OperationalRow(KEY.digest, sample.group_id, sample.candidate_id, StaticDesignRow("dense"),
                             1., sample, _proof(digest_json(10)))
        assert not session.ingest_profile([replace(row, sample=replace(sample, diagnostic_only=True))]).certified_gain
        assert not evidence.rows
        assert session.ingest_profile([row]).selection == "safe_incumbent"
    assert evidence.rows == [row] and not list(tmp_path.iterdir())
    monkeypatch.setattr(selkie, "open_learning", lambda target: LearningSession(target, evidence=evidence))
    assert cli.main(["sim", "decoder_fixture", "--target", "m5u", "--learn", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["learning"]["physical_accepted"]
    assert evidence.rows == [row] and not evidence.roofs


def test_profile_validation_first(tmp_path, monkeypatch):
    path = tmp_path / "trace.json"
    path.write_text("[]")
    monkeypatch.setattr(selkie, "open_learning", lambda target: pytest.fail("device work before validation"))
    assert cli.main(["profile", str(path), "--learn", "--target", "m5u"]) == 1


@pytest.mark.parametrize("options", [
    dict(batch_sizes=(1, 2)), dict(batch_sizes=(True,)), dict(batch_sizes=(1, 1), tune_batch=True),
    dict(draft_ms=(-1,)), dict(draft_ms=()), dict(burst_ks=(0,)), dict(burst_ks=(2, 2)),
    dict(kv_dtypes=("fp8",)), dict(kv_dtypes=("q4",)), dict(allow_kv_quant=True),
    dict(allow_kv_quant=True, max_kl=math.nan), dict(allow_kv_quant=True, max_kl=0.), dict(max_kl=.1),
    dict(kv_dtypes=("fp8", "fp8_e4m3fn"), allow_kv_quant=True, max_kl=.1),
    dict(ctx=0), dict(max_ram_fraction=.91), dict(budget_s=math.inf), dict(sla_ms=-1.), dict(max_ram_bytes=0),
])
def test_strict_config(options):
    with pytest.raises(ValueError):
        TuneConfig(**options)


@pytest.mark.parametrize("flags", [
    "--batch-sizes 1,2", "--batch-sizes 1,1 --tune-batch", "--batch-sizes 0", "--draft-m 0,0",
    "--burst-k 1,", "--kv-dtypes fp8", "--allow-kv-quant", "--allow-kv-quant --max-kl nan",
    "--max-kl 1", "--max-ram-gib inf", "--ctx 0", "--sla-ms 0", "--budget-s nan",
])
def test_tune_cli_validation(flags, monkeypatch, capsys):
    monkeypatch.setattr(selkie, "open_learning", lambda *a, **kw: pytest.fail("opened device"))
    assert cli.main(["tune", "decoder_fixture", "--budget-s", "1", "--json", *flags.split()]) == 1
    assert "error" in json.loads(capsys.readouterr().out)


def test_tune_cli_exit_codes(tmp_path, monkeypatch, capsys):
    args = ["tune", "decoder_fixture", "--json", "--target", "m5u", "--draft-m", "0"]
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 2
    capsys.readouterr()
    args += ["--budget-s", "1"]
    assert cli.main(args) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "prediction_only"
    monkeypatch.setattr(selkie, "open_learning", lambda *args, **kw: LearningSession(
        root=tmp_path, backend=Backend(), promotion=Promotion()))
    assert cli.main(args + ["--tune-batch", "--batch-sizes", "1,2"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["certified_gain"] and not data["batch_pinned"]
    assert [c["batch_size"] for c in data["cells"]] == [1, 2]
    assert cli.main(args + ["--max-ram-gib", "0.00001"]) == 1


def test_pair_dimensions_and_non_native_kv():
    report = selkie.tune(selkie.build_model_spec("qwen4"), PROFILE, budget_s=10., draft_ms=(0, 3, 4))
    assert report.kv_locked and report.batch_pinned and not report.certified_gain
    plain, draft, bad = report.cells
    assert (plain.verify_m, draft.verify_m) == (1, 4)
    assert draft.predicted_ms and plain.predicted_ms and bad.status == "unsupported"
    assert bad.reasons == ("unsupported_speculative_pair",)
    report = selkie.tune(SPEC, PROFILE, budget_s=5., kv_dtypes=("fp8",), allow_kv_quant=True,
                         max_kl=.01, draft_ms=(0, 1))
    kv, bad = report.cells
    assert kv.kv_dtype == "fp8_e4m3fn" and kv.reasons == ("kv_simulation_only",)
    assert kv.status == "prediction_only" and not kv.executable and not kv.lossless
    assert bad.status == "unsupported" and not bad.executable


def test_qwen4_fixture_keeps_its_verified_geometry():
    spec = selkie.qwen4_35b_a3b(selkie.Qwen4Config.tiny())
    report = selkie.tune(spec, PROFILE, batch_sizes=(2,), draft_ms=(0, 3), ctx=16, budget_s=5.)
    plain, draft = report.cells
    assert (plain.verify_m, draft.verify_m) == (1, 4)
    assert all(c.batch_size == 2 and c.status == "prediction_only" for c in report.cells)
    invalid = selkie.tune(spec, PROFILE, draft_ms=(3,), ctx=spec.max_len + 1, budget_s=5.)
    assert invalid.cells[0].status == "unsupported"


@pytest.mark.parametrize("kl, status", [(None, "rejected"), (math.inf, "rejected"), (.02, "rejected"),
                                         (.01, "promoted")])
def test_kl_is_a_measured_gate(tmp_path, kl, status):
    backend = Backend(kl_mbpb=kl)
    report = selkie.tune(SPEC, root=tmp_path, backend=backend, promotion=Promotion(), budget_s=5.,
                         draft_ms=(0,), kv_dtypes=("fp8",), allow_kv_quant=True, max_kl=.01)
    cell, = report.cells
    assert cell.status == status and not cell.lossless
    assert report.certified_gain == bool(backend.activations) == (status == "promoted")
    if status == "rejected":
        assert cell.reasons == ("kv_kl_exceeded",)
    json.dumps(report.to_dict(), allow_nan=False)


def test_lossless_parity_ram_sla_and_tune_deadline(tmp_path, monkeypatch):
    backend = Backend(max_ulp=1)
    with LearningSession(root=tmp_path, backend=backend, promotion=Promotion()) as session:
        result = session.tune(selkie.build_model_spec("qwen4"), TuneConfig(draft_ms=(0, 3), burst_ks=(1, 2)))
        assert all(c.reasons == ("lossless_parity_failed",) and c.max_ulp == 1 for c in result.cells)
        assert not backend.activations
    base = selkie.tune(SPEC, PROFILE, budget_s=1., draft_ms=(0,)).cells[0]
    small = replace(PROFILE, ram_bytes=base.peak_ram_bytes + 1)
    limited = selkie.tune(SPEC, small, budget_s=1., max_ram_bytes=PROFILE.ram_bytes, draft_ms=(0,))
    assert limited.cells[0].reasons == ("ram_limit_exceeded",)
    limited = selkie.tune(SPEC, PROFILE, budget_s=1., sla_ms=1e-8, draft_ms=(0,))
    assert limited.cells[0].reasons == ("sla_exceeded",)
    clock, backend = Clock(), Backend()
    original = backend.verify

    def expire(candidate):
        clock.now = 1_000_000_000
        return original(candidate)

    monkeypatch.setattr(backend, "verify", expire)
    report = selkie.tune(SPEC, root=tmp_path, backend=backend, promotion=Promotion(),
                         budget_s=1., clock_ns=clock, burst_ks=(1, 2))
    assert all(c.status == "budget_exhausted" for c in report.cells)
    assert report.status == "budget_exhausted" and report.elapsed_s == 1. and report.remaining_s == 0.
    assert backend.calls.count("verify") == 1 and "measure" not in backend.calls


@pytest.mark.parametrize("failure", [{"wipe_ok": False}, {"parity_ok": False}, {"max_ulp": 1}])
def test_monitor_rollback(tmp_path, failure):
    backend = Backend()
    with LearningSession(root=tmp_path, backend=backend, promotion=Promotion()) as session:
        assert _advance(session).certified_gain
        assert session.observe(backend.block).status == "active"
        bad = replace(backend.block, proofs=(replace(backend.block.proofs[0], **failure),))
        assert session.observe(bad).status == session.observe(bad).status == "rollback"
    assert backend.restored == [backend.baseline]


@pytest.mark.parametrize("name", ("cuda_cute", "metal4", "metal4_nax", "metal3_simdgroup", "tpu_pallas"))
def test_missing_adapter_no_implicit_probe(name, tmp_path, monkeypatch):
    original = selkie.import_module

    def unavailable(path, package):
        if path.endswith(".learn"):
            backend = "metal4" if name.startswith("metal") else name
            assert path == f".backends.{backend}.learn"
            raise OSError("SDK unavailable")
        return original(path, package)

    monkeypatch.setattr(selkie, "import_module", unavailable)
    with selkie.open_learning(name, root=tmp_path) as session:
        assert session.optimize(SPEC, ctx=128, speculative_ms=(8,)).status == "unavailable"
        assert session.simulate(SPEC).reasons == ("no_live_identity",)
        assert session.tune(SPEC, TuneConfig()).status == "unavailable"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failure", ["late", "error", "block"])
def test_failed_or_late_activation_never_certifies(tmp_path, monkeypatch, failure):
    backend, clock = Backend(), Clock()
    if failure == "block":
        measure = backend.measure_block

        def unsafe(*args, **kwargs):
            return replace(measure(*args, **kwargs), proofs=())

        monkeypatch.setattr(backend, "measure_block", unsafe)
    else:
        def activate(candidate, *, checkpoint):
            if failure == "error":
                raise RuntimeError("activation failed")
            clock.now = 4_600_000_000

        monkeypatch.setattr(backend, "activate", activate)
    with LearningSession(root=tmp_path, backend=backend, promotion=Promotion(), clock_ns=clock) as session:
        result = _advance(session)
    assert result.selection == "safe_incumbent" and not result.certified_gain
    if failure == "block":
        assert not backend.activations and result.reasons == ("unsafe_block",)
    else:
        assert backend.restored == [backend.baseline]


def test_scheduler_recommendation_without_promotion(tmp_path):
    backend = Backend()
    with LearningSession(root=tmp_path, backend=backend, scheduler=Scheduler()) as session:
        result = session.optimize(SPEC, ctx=128, speculative_ms=(8,))
    assert result.initial_gain and not result.certified_gain and result.selection == "safe_incumbent"
    assert "compile" not in backend.calls and "verify" not in backend.calls


def test_later_activation_failure_invalidates_earlier_selection(tmp_path):
    class FailsSecond(Backend):
        def activate(self, candidate, *, checkpoint):
            if self.activations:
                raise RuntimeError("second activation failed")
            super().activate(candidate, checkpoint=checkpoint)

    backend = FailsSecond()
    report = selkie.tune(SPEC, root=tmp_path, backend=backend, promotion=Promotion(),
                         budget_s=5., draft_ms=(0,), batch_sizes=(1, 2), tune_batch=True)
    assert report.selection == "safe_incumbent" and not report.certified_gain
    assert report.cells[0].reasons == ("rollback",)
    assert report.cells[1].reasons == ("activation_failed",)
    assert backend.restored == [backend.baseline]


@pytest.mark.parametrize("gate", [SequentialAbbaGate, EmpiricalKellyAbbaGate])
def test_pending_campaign_resumes_with_order_history(tmp_path, gate):
    options = dict(ctx=128, speculative_ms=(8,))
    with LearningSession(root=tmp_path, backend=Backend(), promotion=gate()) as session:
        for i in range(1, 5):
            result = session.optimize(SPEC, **options)
            assert result.blocks == i and not session._completed_experiments
        record, = session._store.read_control().campaigns
        assert len(record.abba_contrasts) == len(record.baab_contrasts) == 2
        assert len(record.log_wealth) == (5 if gate is EmpiricalKellyAbbaGate else 4)
    with LearningSession(root=tmp_path, backend=Backend(), promotion=gate()) as session:
        result = _advance(session)
        assert result.certified_gain and result.comparison_index == record.comparison_index
        assert result.blocks > record.n_blocks


@pytest.mark.parametrize("fault", ["order", "telemetry", "envelope"])
def test_unsafe_block_aborts_permanently(tmp_path, monkeypatch, fault):
    backend = Backend()
    original = backend.measure_block

    def unsafe(*args, **kwargs):
        block = original(*args, **kwargs)
        if fault == "order":
            return replace(block, order="ABBA" if block.order == "BAAB" else "BAAB")
        if fault == "telemetry":
            return replace(block, telemetry_ok=False)
        return replace(block, slot_ns=tuple(100 if x == "B" else 1200 for x in block.order))

    options = dict(ctx=128, speculative_ms=(8,))
    with LearningSession(root=tmp_path, backend=backend, promotion=Promotion()) as session:
        assert session.optimize(SPEC, **options).blocks == 1
        monkeypatch.setattr(backend, "measure_block", unsafe)
        assert not session.optimize(SPEC, **options).certified_gain
        control = session._store.read_control()
        campaign, = control.campaigns
        assert campaign.status == "aborted" and campaign.n_blocks == 1
        assert control.decisions[0].e_outcome == "aborted"
        assert campaign.candidate_digest in session._completed_experiments
    backend = Backend()
    with LearningSession(root=tmp_path, backend=backend, promotion=Promotion()) as session:
        assert not session.optimize(SPEC, **options).certified_gain
        assert "measure" not in backend.calls and session._store.read_control() == control


def test_reopen_during_confirmation_and_keep_contention(tmp_path):
    backend = Backend()
    with LearningSession(root=tmp_path, backend=backend, promotion=Promotion()) as session:
        assert _advance(session).certified_gain
        normal = backend.block
        trigger = replace(normal, slot_ns=tuple(4000 if x == "B" else 1000 for x in normal.order))
        assert session.observe(trigger).trigger_digest is not None
        assert not backend.restored
    backend = Backend()
    with LearningSession(root=tmp_path, backend=backend) as session:
        session._snapshot()
        assert session.observe(replace(trigger)).status == "rollback"
        active = session.observe(normal)
        assert active.status == "active" and active.u == 0 and not session._pending_confirm
        assert session._store.read_control().monitors == (active,) and not backend.restored
        session.observe(trigger)
        assert session.observe(replace(trigger, telemetry_ok=False)).status == "rollback"
        assert len(backend.restored) == 1
        assert session._store.read_control().quarantine[0][2] == "SAFETY_FAILED"


def test_injected_evidence_cannot_bypass_roof_identity(tmp_path, monkeypatch):
    backend, evidence = Backend(), Evidence()
    roof = backend.roof_packet
    def wrong_context(*args, **kwargs):
        return replace(roof(*args, **kwargs), safety=_proof(digest_json("wrong")))
    monkeypatch.setattr(backend, "roof_packet", wrong_context)
    with LearningSession(root=tmp_path, backend=backend, evidence=evidence) as session:
        assert not session.optimize(SPEC).physical_accepted
        assert not evidence.roofs


@pytest.mark.parametrize("approval", [False, None, 1])
def test_gate_must_affirm_dvfs_even_after_crossing(tmp_path, monkeypatch, approval):
    backend, promotion = Backend(), Promotion()
    monkeypatch.setattr(promotion, "dvfs_ok", lambda state: approval)
    with LearningSession(root=tmp_path, backend=backend, promotion=promotion) as session:
        assert not _advance(session).certified_gain
        control = session._store.read_control()
        assert control.campaigns[0].status == "crossed"
        assert control.decisions[0].e_outcome == "rejected"
        assert not backend.activations and not control.monitors


def test_bundle_admission_best_certified_and_cas_retry(tmp_path, monkeypatch):
    from selkie.optimize import _physical_plan_general, _plan_for_learning

    plan = _plan_for_learning(SPEC, PROFILE, ctx=128, speculative_ms=(8,))
    arms = tuple(_physical_plan_general(SPEC, PROFILE, replace(plan.incumbent, flash_splits=k))
                 for k in (1, 2))
    assert all(c.executable for c in arms)
    plan = replace(plan, best=arms[0], candidates=arms)
    class Both(Scheduler):
        def select(self, request):
            self.request = request
            return Bundle(tuple(e.experiment_id for e in request.experiments),
                          tuple(g.digest for g in request.groups), .5, .1, .2)

    class Simultaneous(Promotion):
        def observe(self, state, block):
            updated = super().observe(state, block)
            # Evaluate both valid crossings at the same planned analysis time.
            return replace(updated, status="pending" if updated.n_blocks < 23 else updated.status)

    class TwoArms(Backend):
        def estimate_compile_cost_s(self, ref, experiment):
            return .2

        def compile_group(self, request, **kwargs):
            result = super().compile_group(request, **kwargs)
            return replace(result, cached=request.schedule_digest == scheduler.request.experiments[0].schedule_digest)

        def measure_block(self, baseline, candidate, **kwargs):
            block = super().measure_block(baseline, candidate, **kwargs)
            duration = 1000 if candidate.schedule_digest == scheduler.request.experiments[0].schedule_digest else 970
            return replace(block, slot_ns=tuple(duration if x == "B" else 1200 for x in block.order))

    backend, scheduler = TwoArms(), Both()
    with LearningSession(root=tmp_path, backend=backend, promotion=Simultaneous(), scheduler=scheduler,
                         clock_ns=Clock()) as session:
        session._snapshot()
        assert session._recommend(replace(plan, incumbent=replace(plan.incumbent, executable=False)),
                                  SPEC, 8, 128, 10**9) is None
        for bad in (replace(arms[0], executable=False), replace(arms[0], speculative_m=1)):
            assert session._recommend(replace(plan, best=bad, candidates=(bad,)), SPEC, 8, 128, 10**9) is None
        assert session._recommend(plan, SPEC, 8, 128, 100) is None
        original = session._store.compare_exchange_control
        def contend(gen, new):
            if gen == 0:
                assert original(gen, replace(new, campaigns=()))
            return original(gen, new)
        monkeypatch.setattr(session._store, "compare_exchange_control", contend)
        monkeypatch.setattr("selkie.runtime.learn_session._plan_for_learning", lambda *a, **kw: plan)
        result = _advance(session)
        assert all(g.compile_cost_s == .2 and not g.cached for g in scheduler.request.groups)
        assert result.compile_cache_hits == result.compile_cache_misses == 1
        assert result.certified_gain and len(backend.activations) == 1
        assert result.candidate_digest == scheduler.request.experiments[1].schedule_digest
        assert len(session._completed_experiments) == 2
        assert [d.e_outcome for d in session.export_snapshot().decisions] == ["rejected", "promoted"]
