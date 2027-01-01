"""End-to-end Wave 49 integration: real Pkg A + Pkg B + Pkg C without mocks-only gaps."""
from dataclasses import replace
import sys

import pytest

import selkie
from selkie import cli
from selkie.backends.cuda_cute import learn as cuda_learn
from selkie.backends.metal4 import learn as metal_learn
from selkie.backends.tpu_pallas.xprof_calibrate import fit_local_logo_cv
from selkie.learn_math import Design, Observation, PHYSICAL_PARAM_NAMES, digest_json, summarize
from selkie.lower.learn_verify import ALPHA_LIFETIME_DEFAULT, SequentialAbbaGate, verify_learning_rewrite
from selkie.runtime.learn_artifacts import ArtifactCache, BoundLearningBackend, physical_roof_plan
from selkie.runtime.learn_contracts import (Admission, CandidateRef, LiveIdentity, MatchedBlock,
                                            OperationalRow, RoofPacket, SafetyProof)
from selkie.runtime.learn_export import export_wave56_readonly, snapshot_from_json, snapshot_to_json
from selkie.runtime.learn_fit import admit_roof_packet, fit_posterior, physical_priors
from selkie.runtime.learn_monitor import PromotionRollbackSentinel, start_monitor
from selkie.runtime.learn_session import LearningSession, TuneConfig
from selkie.runtime.learn_store import LearnStore
from selkie.runtime.learn_voi import select_with_policy
from selkie.target import CounterSample, LearnKey, REFERENCE_TARGET_PROFILES, SkuFingerprint

PROFILE = REFERENCE_TARGET_PROFILES["b200_sm100"]


def _live_key_and_sku(probe_digest: str):
    device = replace(PROFILE.key, backend="cuda_cute", driver="570.124", compiler="nvrtc-13.0")
    profile = replace(PROFILE, key=device)
    sku = SkuFingerprint.from_target_profile(profile)
    key = LearnKey.from_live(
        sku, device, selkie_version="0.3.0", driver_version="570.124",
        toolchain_digest=digest_json(("nvrtc-13.0", "sm_103a")),
        ram_bytes=profile.ram_bytes,
        topology_digest=digest_json((True, device.dies, device.partition)),
        probe_source_digest=probe_digest,
    )
    return key, sku, profile


def _proof(context: str, **changes) -> SafetyProof:
    return replace(
        SafetyProof(True, True, 0, None, True, 0, True, True, True, True, context),
        **changes,
    )


def _roof_packet(key: LearnKey, sku: SkuFingerprint, design: Design, probe_digest: str) -> RoofPacket:
    plan = physical_roof_plan(sku.l2_bytes)
    priors = design.physical_priors
    scales = (1.03, 0.98, 1.04, 0.97)  # mild real physical shift relative to stock
    q = plan[-1].read_bytes
    samples = []
    for row in plan:
        dur = (
            row.read_bytes / (1000.0 * priors[0] * scales[0])
            + row.write_bytes / (1000.0 * priors[1] * scales[1])
            + row.launches * priors[2] * scales[2]
            + row.barriers * priors[3] * scales[3]
            + 0.4
        )
        raw = tuple(dur * (1.0 + eps) for eps in (-0.002, 0.0, 0.002, -0.001, 0.001))
        samples.append(CounterSample(
            "tier0_calibration", sku, "stream", row.name, row.name,
            duration_us=dur, raw_us=raw, perturbation_pct=0.0,
            iqr_over_median=0.003, p95_over_median=1.002, anchor_drift_pct=0.25,
            parity_ok=True,
            static_attrs=dict(
                read_bytes=row.read_bytes, write_bytes=row.write_bytes,
                launches=row.launches, barriers=row.barriers,
                pure=True, synthetic=True, flush_ok=True,
                flush_bytes=q // 4 if row.read_bytes else 0,
            ),
            diagnostic_only=False,
        ))
    return RoofPacket(
        key.digest, design.design_digest, probe_digest,
        tuple(samples[:5]), tuple(samples[5:]),
        _proof(key.digest),
    )


class _RealEvidenceService:
    def __init__(self, key: LearnKey, sku: SkuFingerprint, profile, design: Design, root, probe_digest: str):
        self.key = key
        self.sku = sku
        self.profile = profile
        self.design = design
        self.root = root
        self.probe_digest = probe_digest

    def snapshot(self):
        with LearnStore.open(self.key, root=self.root, readonly=True) as store:
            evidence = store.read_evidence(design=self.design)
        return fit_posterior(evidence, profile=self.profile, key=self.key, design=self.design)

    def ingest_roof(self, packet: RoofPacket) -> Admission:
        admission = admit_roof_packet(
            packet, design=self.design, expected_sku=self.sku, expected_context_digest=self.key.digest,
            allowlisted_probe_digests=frozenset({self.probe_digest}),
        )
        if admission.accepted:
            with LearnStore.open(self.key, root=self.root) as store:
                store.merge_evidence(summarize(admission.observations, design=self.design), design=self.design)
        return admission

    def ingest_operational(self, rows: tuple[OperationalRow, ...]) -> Admission:
        return Admission(False, "diagnostic", ("not_used_in_roof_stage",), None, None)


class _RealSchedulerService:
    def __init__(self):
        self.groups = []

    def select(self, request):
        self.groups.append(request.groups)
        return select_with_policy(request, backend_qualified=True, policy="guided").bundle


class _RealPromotionService:
    def __init__(self, alpha_lifetime: float = ALPHA_LIFETIME_DEFAULT):
        self.alpha_lifetime = alpha_lifetime
        self.gate = SequentialAbbaGate(alpha_lifetime=alpha_lifetime)

    def begin(self, request):
        return self.gate.begin(request)

    def observe(self, state, block):
        return self.gate.observe(state, block)


def test_real_pkg_a_b_c_e2e_roof_compile_abba_rollback_and_export(tmp_path, monkeypatch):
    assert not {"torch", "mlx", "jax"} & sys.modules.keys()
    verified = []

    def verify(*args, **kwargs):
        outcome = verify_learning_rewrite(*args, **kwargs)
        assert outcome.accepted and kwargs["dvfs_ok"] is True
        assert kwargs["expected_comparison_digest"] == kwargs["evidence"].comparison_digest
        assert kwargs["expected_context_digest"] == kwargs["proof"].context_digest
        verified.append((kwargs["checkpoint_digest"], args[2].recommended_params["schedule_digest"]))
        return outcome

    monkeypatch.setattr("selkie.runtime.learn_session.verify_learning_rewrite", verify)

    probe_digest = cuda_learn.roof_probe_source_digest()
    key, sku, live_profile = _live_key_and_sku(probe_digest)
    design = Design(key_digest=key.digest, physical_priors=physical_priors(live_profile))
    root = tmp_path / "learn_store"
    cache = ArtifactCache(root)
    packet = _roof_packet(key, sku, design, probe_digest)

    for expected in (None, digest_json("wrong context")):
        rejected = admit_roof_packet(packet, design=design, expected_context_digest=expected, expected_sku=sku)
        assert not rejected.accepted and rejected.reasons == ("IDENTITY_MISMATCH",)
    assert admit_roof_packet(packet, design=design, expected_context_digest=key.digest,
                             expected_sku=sku, allowlisted_probe_digests=frozenset({probe_digest})).accepted
    state = {"orders": [], "activated": [], "restored": [], "compile_calls": 0, "roof_calls": 0}

    def roof_fn(request, *, deadline_ns):
        state["roof_calls"] += 1
        assert request.implementation_digest == probe_digest
        assert request.key_digest == key.digest
        return packet

    def compile_fn(request, *, deadline_ns):
        state["compile_calls"] += 1
        payload = f"cubin:{request.schedule_digest}".encode("utf-8")
        from selkie.runtime.learn_artifacts import artifact_key
        ak = artifact_key(
            request.key, schedule_digest=request.schedule_digest,
            source_digest=request.source_digest, abi_digest=request.abi_digest,
            backend=request.backend,
        )
        refs = tuple(CandidateRef(e.context_digest, e.schedule_digest, ak, e.legal) for e in request.experiments)
        return payload, refs

    def measure_fn(ref, *, deadline_ns):
        # Candidate is consistently 15% faster (log contrast -0.1625, inside 0.25 envelope).
        dur = 1000 if ref.schedule_digest == state.get("incumbent_sched") else 850
        return dur, True, True

    class _WiredBackend(BoundLearningBackend):
        backend = "cuda_cute"
        format_name = "cubin"

        @property
        def probe_source_digest(self) -> str:
            return probe_digest

        def measure_block(self, baseline, candidate, *, order, deadline_ns):
            assert baseline.executable is candidate.executable is True
            state["orders"].append(order)
            state["incumbent_sched"] = baseline.schedule_digest
            block = super().measure_block(baseline, candidate, order=order, deadline_ns=deadline_ns)
            base_t = block.start_ns[0]
            return replace(block, start_ns=(base_t, base_t + 1000, base_t + 2000, base_t + 3000))

    backend = _WiredBackend(
        identity=LiveIdentity(key, live_profile, sku),
        cache=cache,
        roof_fn=roof_fn,
        compile_fn=compile_fn,
        verify_fn=lambda ref: _proof(ref.context_digest),
        measure_fn=measure_fn,
        activate_fn=lambda cand, checkpoint: state["activated"].append((cand, checkpoint)),
        restore_fn=lambda ckpt: state["restored"].append(ckpt),
    )

    evidence_svc = _RealEvidenceService(key, sku, live_profile, design, root, probe_digest)
    promotion_svc = _RealPromotionService()
    scheduler_svc = _RealSchedulerService()
    spec = selkie.build_model_spec("decoder_fixture")

    with selkie.open_learning(
        "cuda_cute", root=root, backend=backend,
        evidence=evidence_svc, promotion=promotion_svc, scheduler=scheduler_svc,
    ) as session:
        assert isinstance(session, LearningSession)
        options = dict(m=spec.max_verify_m, speculative_ms=(spec.max_verify_m,), ctx=128, top_k=5)
        res = session.optimize(spec, **options)
        assert res.physical_accepted and res.posterior.physical_accepted and state["roof_calls"] == 1
        assert res.optimize_result.incumbent.executable is True
        assert any(c.executable and c != res.optimize_result.incumbent for c in res.optimize_result.candidates)
        assert res.blocks == 1 and res.compile_cache_misses == 1
        assert all(g.compile_cost_s > 0 and not g.cached for g in scheduler_svc.groups[0])
        assert not session._completed_experiments
        for _ in range(30):
            res = session.optimize(spec, **options)
            if res.certified_gain:
                break
        assert res.certified_gain is True and res.compile_cache_hits == 1
        assert all(g.compile_cost_s == 0 and g.cached for g in scheduler_svc.groups[-1])
        assert state["compile_calls"] == 1
        assert all(state["orders"].count(order) >= 2 for order in ("ABBA", "BAAB"))
        assert session._monitor is not None and session._monitor.status == "active"
        assert len(state["activated"]) == 1
        context = session._monitor.context_digest
        selected = session._monitor.selected_digest
        assert verified == [(session._monitor.checkpoint_digest, selected)]
        assert selected in session._completed_experiments
        regression = MatchedBlock("ABBA", (1000, 4000, 4000, 1000), (0, 5000, 10000, 15000),
                                  context, True, True, (_proof(context),) * 4)
        assert session.observe(regression).status == "rollback" and session._pending_confirm
        session.observe(regression)
        session.observe(replace(regression))
        assert not state["restored"] and not session._quarantined
        confirmation = replace(regression, start_ns=(20000, 25000, 30000, 35000))
        assert session.observe(confirmation).status == "quarantined"
        assert state["restored"] == [state["activated"][0][1]]
        assert (context, selected) in session._quarantined

        with LearnStore.open(key, root=root, readonly=True) as store:
            control = store.read_control()
        assert control.campaigns and all(c.status == "crossed" for c in control.campaigns)
        assert control.monitors and control.monitors[0].status == "quarantined"
        assert (context, selected, "DRIFT", res.comparison_index) in control.quarantine
        assert [d.e_outcome for d in control.decisions] == ["promoted", "rolled_back"]
        assert all(d.comparison_index == res.comparison_index and d.log_e == res.log_e for d in control.decisions)
        assert [d.regret for d in control.decisions] == [0., 3.]
        snap = export_wave56_readonly(key, res.posterior, root=root)
        assert snap.decisions == control.decisions == session.export_snapshot().decisions
        assert snapshot_from_json(snapshot_to_json(snap)) == snap
        assert snap.key_digest == key.digest and snap.physical.names == PHYSICAL_PARAM_NAMES
        report = session.tune(spec, TuneConfig(draft_ms=(0,), budget_s=30.0))
        assert report.status == "completed" and report.batch_pinned and report.kv_locked

    with LearningSession(root=root, backend=_WiredBackend(identity=LiveIdentity(key, live_profile, sku))) as reopened:
        reopened._snapshot()
        assert (context, selected) in reopened._quarantined
        assert reopened._campaigns[selected].status == "crossed"

    # Verify PromotionRollbackSentinel end-to-end on real ABBA block.
    sentinel = PromotionRollbackSentinel(start_monitor(
        context_digest=key.digest, checkpoint_digest=digest_json("a"),
        selected_digest=digest_json("b"), mu0=-0.05, sigma=0.02, nu=0.01, arl0=1000,
    ))
    for _ in range(8):
        dec = sentinel.observe_timing(0.5)
    assert dec.action == "confirm_needed"
    reg_block = MatchedBlock(
        "ABBA", (1000, 1300, 1300, 1000), (0, 1000, 2300, 3600),
        key.digest, True, True, (_proof(key.digest),) * 4,
    )
    rolled = sentinel.disambiguate_with_abba(reg_block)
    assert rolled.action == "rollback" and rolled.quarantined is True

    # Verify fit_local_logo_cv non-poisoning across families.
    from selkie.backends.tpu_pallas.xprof_calibrate import STOCK
    records = []
    for i in range(5):
        scale = i + 1
        records.append({
            "family": "dense", "group_id": f"dense_{i}", "variant": "base",
            "bytes_accessed": 1e6 * scale, "flops": 1e9 * scale,
            "dev_ms": 0.105 * scale,
        })
        # Outlier-corrupted attention family should never corrupt dense or physical rates.
        records.append({
            "family": "attention", "group_id": f"attn_{i}", "variant": "base",
            "bytes_accessed": 1e6 * scale, "flops": 1e9 * scale,
            "dev_ms": (10.0 if i == 4 else 0.100) * scale,
        })
    fixed_rates = tuple(STOCK.values())
    logo = fit_local_logo_cv(records, physical_rates=fixed_rates, physical_digest=key.digest)
    assert logo["physical_digest"] == key.digest
    assert logo["global_rates"] == dict(zip(STOCK, fixed_rates))

    # Non-poisoning inside LearnStore + fit_posterior across families (exact equality).
    dense_obs = [
        Observation("dense", digest_json(f"dg{i}"), digest_json(f"ds{i}"), (1.0,), 0.05)
        for i in range(4)
    ]
    clean_root = tmp_path / "learn_store_clean"
    with LearnStore.open(key, root=clean_root) as store:
        store.merge_evidence(summarize(dense_obs, design=design), design=design)
        ev_clean = store.read_evidence(design=design)
    post_clean = fit_posterior(ev_clean, profile=live_profile, key=key, design=design)

    poisoned_obs = dense_obs + [
        Observation("flash_attn", digest_json(f"ag{i}"), digest_json(f"as{i}"), (1.0,), 3.5 if i == 3 else 0.0)
        for i in range(4)
    ]
    poison_root = tmp_path / "learn_store_poison"
    with LearnStore.open(key, root=poison_root) as store:
        store.merge_evidence(summarize(poisoned_obs, design=design), design=design)
        ev_poison = store.read_evidence(design=design)
    post_poison = fit_posterior(ev_poison, profile=live_profile, key=key, design=design)
    fam_clean = {f.family: f for f in post_clean.families}
    fam_poison = {f.family: f for f in post_poison.families}
    assert fam_poison["dense"].posterior.mean == fam_clean["dense"].posterior.mean
    assert post_poison.physical == post_clean.physical

    assert not {"torch", "mlx", "jax"} & sys.modules.keys()


def test_default_off_cli_and_probe_digests():
    assert metal_learn.Metal4LearningBackend().probe_source_digest == metal_learn.roof_probe_source_digest()
    assert cuda_learn.CudaLearningBackend().probe_source_digest == cuda_learn.roof_probe_source_digest()
    with pytest.raises(SystemExit) as exc:
        cli.main(["optimize", "--help"])
    assert exc.value.code == 0
    assert "torch" not in sys.modules and "mlx" not in sys.modules


def test_signoff_p1_regressions_fixed(tmp_path, monkeypatch):
    """Verify all 6 sign-off P1 fixes: concurrent abort/rollback, temporal confirm,
    wrong-context isolation, incomplete auto backend fallback, and wipe exception precedence."""
    from selkie.runtime.learn_contracts import Campaign
    from selkie.runtime.learn_monitor import start_monitor

    probe_digest = cuda_learn.roof_probe_source_digest()
    key, sku, live_profile = _live_key_and_sku(probe_digest)
    root = tmp_path / "p1_store"
    ctx_a, ctx_b = digest_json("ctx-a"), digest_json("ctx-b")
    cand, ckpt = digest_json("cand"), digest_json("ckpt")

    # P1-1: Unsafe abort survives concurrent campaign advance (CAS contention).
    with LearningSession(root=root, backend=BoundLearningBackend(identity=LiveIdentity(key, live_profile, sku))) as s:
        s._snapshot()
        c0 = Campaign(1, digest_json("cmp"), ctx_a, ckpt, cand, digest_json("ctr"),
                      0.01, 0.25, 0, (0., 0., 0., 0.), "pending")
        s._persist(campaign=c0)
        # Concurrent session advances n_blocks from 0 -> 1 behind our back.
        with LearnStore.open(key, root=root) as other:
            other.update_control(lambda cur: replace(
                cur, generation=cur.generation + 1,
                campaigns=(replace(cur.campaigns[0], n_blocks=1, log_wealth=(0.1, 0.1, 0.1, 0.1)),),
            ))
        s._persist(campaign=replace(c0, status="aborted"), outcome="aborted")
        with LearnStore.open(key, root=root, readonly=True) as ro:
            ctl = ro.read_control()
        assert ctl.campaigns[0].status == "aborted"
        assert ctl.decisions[-1].e_outcome == "aborted"

    # P1-2 & P1-3 & P1-4: Historical block rejected for confirm; wrong-context ignored;
    # concurrent safety rollback preserves quarantine & rolled_back decision.
    restored = []
    mon_a = replace(start_monitor(context_digest=ctx_a, checkpoint_digest=ckpt, selected_digest=cand,
                                  mu0=-0.02, sigma=0.05, nu=0.01), comparison_index=1)
    mon_b = replace(start_monitor(context_digest=ctx_b, checkpoint_digest=digest_json("ckpt-b"),
                                  selected_digest=digest_json("cand-b"), mu0=-0.02, sigma=0.05, nu=0.01),
                    comparison_index=2)
    b_p1 = BoundLearningBackend(identity=LiveIdentity(key, live_profile, sku),
                                restore_fn=lambda ref: restored.append(ref.context_digest))
    with LearningSession(root=root, backend=b_p1) as s:
        s._snapshot()
        s._persist(monitor=mon_a)
        s._persist(monitor=mon_b)
        s._hydrate(s._store.read_control())
        # P1-4: Valid block for ctx_a must NOT roll back ctx_b.
        early = MatchedBlock("ABBA", (1000, 900, 900, 1000), (100, 200, 300, 400),
                             ctx_a, True, True, (_proof(ctx_a),) * 4)
        assert s.observe(early).context_digest == ctx_a
        assert not restored
        # Trigger confirm_needed on ctx_a at t=5000..6500.
        trig = MatchedBlock("ABBA", (1000, 5000, 5000, 1000), (5000, 10000, 15000, 20000),
                            ctx_a, True, True, (_proof(ctx_a),) * 4)
        assert s.observe(trig).status == "rollback"
        # P1-2: Historical block (both seen earlier and earlier timestamp) cannot clear rollback.
        assert s.observe(early).status == "rollback"
        unseen_old = MatchedBlock("ABBA", (1000, 900, 900, 1000), (2000, 2100, 2200, 2300),
                                  ctx_a, True, True, (_proof(ctx_a),) * 4)
        assert s.observe(unseen_old).status == "rollback"
        assert not restored
        # P1-3: Concurrent monitor advance must NOT drop a safety rollback/quarantine.
        with LearnStore.open(key, root=root) as other:
            other.update_control(lambda cur: replace(
                cur, generation=cur.generation + 1,
                monitors=tuple(replace(m, n=m.n + 5) if m.context_digest == ctx_a else m for m in cur.monitors),
            ))
        bad_proof = replace(_proof(ctx_a), parity_ok=False)
        breach = MatchedBlock("ABBA", (1000, 1000, 1000, 1000), (30000, 31000, 32000, 33000),
                              ctx_a, True, True, (bad_proof,) * 4)
        s.observe(breach)
        assert restored == [ctx_a]
        with LearnStore.open(key, root=root, readonly=True) as ro:
            ctl = ro.read_control()
        assert any(q[:2] == (ctx_a, cand) for q in ctl.quarantine)
        assert any(d.e_outcome == "rolled_back" for d in ctl.decisions)
        assert next(m for m in ctl.monitors if m.context_digest == ctx_b).status == "active"

    # P1-5: Auto-opened backend without compile/verify bindings is closed & falls back to None.
    closed = []
    class _BareCuda:
        backend = "cuda_cute"
        source_fn = None
        _compile = None
        _verify = None
        def close(self):
            closed.append(True)
    monkeypatch.setattr(cuda_learn, "open_learning_backend", lambda target: _BareCuda())
    with selkie.open_learning("cuda_cute", root=root) as s:
        assert s.backend is None and closed == [True]

    # P1-6: TeardownWipeError is NOT masked when collector __exit__ raises RuntimeError.
    from selkie.tests.test_wave49_backend_probes import FakeCollector
    class _WipeFailCollector(FakeCollector):
        def memcpy_dtoh(self, ptr, n):
            return b"\xff" * n if n > 4 else super().memcpy_dtoh(ptr, n)
        def __exit__(self, *args):
            raise RuntimeError("close failed after wipe")
    monkeypatch.setattr(cuda_learn.driver, "CudaTier0Collector", _WipeFailCollector)
    monkeypatch.setattr(cuda_learn.driver, "compile_cubin_nvrtc", lambda *a, **kw: (b"cubin", "12"))
    with pytest.raises(cuda_learn.TeardownWipeError):
        cuda_learn.run_live_roof_smoke(repeats=2, warmups=1)
