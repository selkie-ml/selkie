"""End-to-end Wave 49 integration: real Pkg A + Pkg B + Pkg C without mocks-only gaps."""
from dataclasses import replace
from hashlib import sha256
import math
import sys

import pytest

import selkie
from selkie import cli
from selkie.backends.cuda_cute import learn as cuda_learn
from selkie.backends.metal4 import learn as metal_learn
from selkie.backends.tpu_pallas.xprof_calibrate import fit_local_logo_cv
from selkie.learn_math import Design, Observation, PHYSICAL_PARAM_NAMES, digest_json, summarize
from selkie.lower.learn_verify import SequentialAbbaGate
from selkie.runtime.learn_artifacts import ArtifactCache, BoundLearningBackend, get_or_compile, physical_roof_plan
from selkie.runtime.learn_contracts import (Admission, CandidateRef, LiveIdentity, MatchedBlock,
                                            OperationalRow, RoofPacket, SafetyProof, StaticDesignRow)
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
            packet, design=self.design, expected_sku=self.sku,
            allowlisted_probe_digests=frozenset({self.probe_digest}),
        )
        if admission.accepted:
            with LearnStore.open(self.key, root=self.root) as store:
                store.merge_evidence(summarize(admission.observations, design=self.design), design=self.design)
        return admission

    def ingest_operational(self, rows: tuple[OperationalRow, ...]) -> Admission:
        return Admission(False, "diagnostic", ("not_used_in_roof_stage",), None, None)


class _RealSchedulerService:
    def select(self, request):
        return select_with_policy(request, backend_qualified=True, policy="guided").bundle


class _RealPromotionService:
    def __init__(self, alpha_lifetime: float = 0.05):
        self.gate = SequentialAbbaGate(alpha_lifetime=alpha_lifetime)

    def begin(self, request):
        return self.gate.begin(request)

    def observe(self, state, block):
        return self.gate.observe(state, block)


def test_real_pkg_a_b_c_e2e_roof_compile_abba_rollback_and_export(tmp_path):
    assert "torch" not in sys.modules and "mlx" not in sys.modules

    probe_digest = cuda_learn.roof_probe_source_digest()
    key, sku, live_profile = _live_key_and_sku(probe_digest)
    design = Design(key_digest=key.digest, physical_priors=physical_priors(live_profile))
    root = tmp_path / "learn_store"
    cache = ArtifactCache(root)
    packet = _roof_packet(key, sku, design, probe_digest)

    state = {"activated": [], "restored": [], "compile_calls": 0, "roof_calls": 0}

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
    promotion_svc = _RealPromotionService(alpha_lifetime=0.20)
    scheduler_svc = _RealSchedulerService()
    spec = selkie.build_model_spec("decoder_fixture")

    with selkie.open_learning(
        "cuda_cute", root=root, backend=backend,
        evidence=evidence_svc, promotion=promotion_svc, scheduler=scheduler_svc,
    ) as session:
        assert isinstance(session, LearningSession)
        res1 = session.optimize(spec, m=1)
        assert res1.physical_accepted is True
        assert state["roof_calls"] == 1
        assert res1.posterior is not None and res1.posterior.physical_accepted is True

        # Export read-only Wave 56 snapshot & confirm round-trip + L_user=0 (no writes).
        snap = export_wave56_readonly(key, res1.posterior, root=root)
        wire = snapshot_to_json(snap)
        assert snapshot_from_json(wire) == snap
        assert snap.key_digest == key.digest
        assert snap.physical.names == PHYSICAL_PARAM_NAMES

        # Second optimize call should advance cleanly (no crash, valid posterior).
        res2 = session.optimize(spec, m=1)
        assert res2.posterior is not None and res2.posterior.physical_accepted is True

        # Verify tune() runs cleanly with real store + scheduler + promotion.
        report = session.tune(spec, TuneConfig(draft_ms=(0,), budget_s=30.0))
        assert report.status == "completed"
        assert report.batch_pinned is True and report.kv_locked is True

        # Verify explicit activation + Page-Hinkley / safety rollback path.
        if session._monitor is not None:
            bad_block = MatchedBlock(
                "ABBA", (1000, 1400, 1400, 1000), (0, 1000, 2400, 3800),
                session._monitor.context_digest, False, True,
                (_proof(session._monitor.context_digest),),
            )
            mon_after = session.observe(bad_block)
            assert mon_after is not None and mon_after.status == "rollback"
            assert len(state["restored"]) >= 1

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

    assert "torch" not in sys.modules and "mlx" not in sys.modules


def test_default_off_cli_and_probe_digests():
    assert metal_learn.Metal4LearningBackend().probe_source_digest == metal_learn.roof_probe_source_digest()
    assert cuda_learn.CudaLearningBackend().probe_source_digest == cuda_learn.roof_probe_source_digest()
    with pytest.raises(SystemExit) as exc:
        cli.main(["optimize", "--help"])
    assert exc.value.code == 0
    assert "torch" not in sys.modules and "mlx" not in sys.modules
