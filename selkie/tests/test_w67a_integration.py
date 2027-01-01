"""No hardware needed. The reusable provider replays the Stage-1 raw arrays."""
from dataclasses import replace
import sys
import timeit
from statistics import median

import pytest
import selkie
from selkie.counters import KernelCounterRecord
from selkie.learn_math import digest_json
from selkie.lower.counter_guided import diagnose_rewrites, RewriteRuleId
from selkie.lower.hw_solver import (WorkloadQuery, solve_hardware_plan, evaluate_split_k_cost,
                                    occupancy_penalty, spill_risk)
from selkie.runtime import learn_session
from selkie.runtime.learn_calibration import admit_roof_channels
from selkie.runtime.learn_contracts import (CalibrationDegradedError, KernelAttrsV1, KernelResourceFacts,
                                            StaticDesignRow)
from selkie.runtime.learn_fit import apply_physical, predict_local_us, fit_posterior
from selkie.runtime.learn_session import LearningSession, TuneConfig
from selkie.runtime.learn_store import LearnStore
from selkie.target import TargetProfile
from selkie.tests.test_w67a_admission import B300, L4, PROBE, change_sample, receipt
from selkie.tests.test_w67a_registry import Provider


SPEC = selkie.build_model_spec("decoder_fixture")


@pytest.mark.parametrize("name, direct, read", [(B300, 3.6787, 759.31), (L4, None, 272.27)])
@pytest.mark.parametrize("method", ["optimize", "tune"])
def test_cold_and_warm_cache(tmp_path, monkeypatch, method, name, direct, read):
    provider = Provider(name)
    with LearningSession(backend=provider, root=tmp_path) as s:
        result = (s.optimize(SPEC, ctx=128, speculative_ms=(8,)) if method == "optimize" else
                  s.tune(SPEC, TuneConfig(ctx=128, draft_ms=(0,))))
        assert result.physical_accepted and not result.certified_gain
        assert result.calibration_generation == 1 and provider.probes == 1
        assert s._profile().direct_launch_us == (pytest.approx(direct, abs=.0001) if direct else None)
        assert s._profile().dram_read_gbs == pytest.approx(read, abs=.01)
        assert s._profile() is s._profile()

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected measurement, write or numerical fit")
    monkeypatch.setattr(provider, "calibration_packet", forbidden)
    monkeypatch.setattr(learn_session, "fit_posterior", forbidden)
    monkeypatch.setattr(learn_session, "admit_roof_channels", forbidden)
    monkeypatch.setattr(LearnStore, "compare_exchange_physical", forbidden)
    with LearningSession(backend=provider, root=tmp_path) as warm:
        assert warm.calibrate().bw_accepted
        assert median(timeit.repeat(warm.calibrate, number=30, repeat=5)) / 30 < (.005 if sys.platform == "win32" else .001)
        assert warm.tune(SPEC, TuneConfig(ctx=128, draft_ms=(0,))).calibration_status == "cached"
        assert warm.optimize(SPEC, ctx=128, speculative_ms=(8,)).calibration_status == "cached"


def test_disabled_and_strict(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("offline call touched live service")
    provider = Provider()
    monkeypatch.setattr(provider, "identity", forbidden)
    monkeypatch.setattr(LearnStore, "open", forbidden)
    with selkie.open_learning("m5u", backend=provider, learning_mode="prediction_only", root=tmp_path) as s:
        assert not s.calibrate()
        assert not s.optimize(SPEC, ctx=128, speculative_ms=(8,)).physical_accepted
        assert not s.tune(SPEC, TuneConfig(ctx=128, draft_ms=(0,))).certified_gain
    assert provider.closed == provider.probes == 0 and not list(tmp_path.iterdir())
    with pytest.raises(CalibrationDegradedError):
        selkie.tune(SPEC, "m5u", strict_calibration=True, budget_s=1.)
    with pytest.raises(CalibrationDegradedError):
        selkie.optimize(SPEC, "m5u", strict_calibration=True)


def test_graph_only_idempotent_and_no_double_shift():
    packet, kw = receipt()
    def graph(rows):
        return tuple(change_sample(s, dispatch_mode="graphed") for s in rows)
    fit = admit_roof_channels(replace(packet, training=graph(packet.training), validation=graph(packet.validation),
                                     channels=("graphed_issue",)), **kw)
    p = kw["identity"].profile
    live = apply_physical(p, fit)
    assert live.graphed_issue_us == pytest.approx(3.6787, abs=.0001)
    assert live.knowledge.sync.eager_dispatch_us == p.knowledge.sync.eager_dispatch_us
    assert apply_physical(live, fit) is live
    assert "direct_launch_us" not in p.to_dict() and TargetProfile.from_dict(p.to_dict()) == p
    from selkie.learn_math import summarize
    d = kw["design"]
    post = fit_posterior(summarize((), design=d), design=d, key=kw["identity"].key, profile=p)
    post = replace(post, physical_accepted=True, physical=replace(post.physical, mean=(.05, 0., 0., 0.)))
    row = StaticDesignRow("dense", (1., 0., 0., 0.))
    assert predict_local_us(10., row, post, physical_applied=True) == 10.
    assert predict_local_us(10., row, post) > 10.


def test_split_write_and_dispatch_cost():
    kwargs = dict(grid=8, cores=8, split_k=2, m=32, n=128, weight_bytes=500000, t_tile_us=1.,
                  output_bytes=16000, dram_read_gbs=200.)
    base = evaluate_split_k_cost(**kwargs)
    slow = evaluate_split_k_cost(**kwargs, dram_write_gbs=100.)
    assert slow.memory_us - base.memory_us == pytest.approx(.08)
    assert slow.workspace_us - base.workspace_us == pytest.approx(2*32*128*4/200000)
    packet, kw = receipt()
    p = apply_physical(kw["identity"].profile, admit_roof_channels(packet, **kw))
    for mode, expected in (("direct", 14*p.direct_launch_us), ("graphed", p.graph_us+14*p.issue_us)):
        plan = solve_hardware_plan(p, WorkloadQuery(dispatch_mode=mode))
        assert dict(plan.rationale)["dispatch_us"] == pytest.approx(expected)


def test_static_resources_without_pmu():
    row = KernelCounterRecord("dot", "dense", "in_situ_whole_graph", 100.)
    attrs = KernelAttrsV1("cuda_cute", "dot", digest_json("image"), 256, 0, 128, 124, 0, 1024, 2, 2048, 32, "sm")
    facts = attrs.to_resource_facts(key_digest=PROBE, schedule_digest=PROBE)
    assert facts.theoretical_occupancy == .25
    assert KernelResourceFacts.from_dict(facts.to_dict()) == facts
    assert occupancy_penalty(.5, .25) == .5 and spill_risk(1024) == 1
    for resource in (attrs, facts):
        proposals = diagnose_rewrites([row], selkie.resolve_profile(B300), resources={"dot": resource})
        assert proposals[0].rule_id == RewriteRuleId.MATCHED_GRAPH_TIMING
        assert proposals[0].normalized_metrics["static_spill_risk"] > 0
    assert row.reg_spill_gbs is row.total_spill_gbs is None


@pytest.mark.parametrize("thermal", [True, False])
def test_ram_overlay_only(tmp_path, thermal):
    provider = Provider()
    packet = provider.packet
    def change(s):
        if thermal:
            scale = 1.1
            return replace(s, duration_us=s.duration_us * scale, raw_us=tuple(t*scale for t in s.raw_us))
        # Studio's Stage-1 drift and maximum stream IQR applied to the replay.
        from selkie.counters import timing_quality
        raw = tuple(s.duration_us * (1 + i * .03227 / 4) for i in range(-4, 5))
        return replace(s, anchor_drift_pct=3.8627, raw_us=raw, **timing_quality(raw))
    provider.packet = replace(packet, training=tuple(map(change, packet.training)),
                              validation=tuple(map(change, packet.validation)), throttled=thermal)
    with LearningSession(root=tmp_path, backend=provider) as s:
        fit = s.calibrate()
        assert fit.bw_accepted and not fit.persistable
        assert s._profile().dram_read_gbs == fit.dram_read_gbs
        assert not list(tmp_path.iterdir())


def test_wave56_wire_and_direct_launch_roundtrip():
    from selkie.runtime.learn_contracts import Wave56Snapshot
    from selkie.learn_math import summarize
    packet, kw = receipt()
    p, d = kw["identity"].profile, kw["design"]
    post = fit_posterior(summarize((), design=d), design=d, key=kw["identity"].key, profile=p)
    snapshot = Wave56Snapshot("selkie.learn.wave56.v1", post.key.digest, post.evidence_digest,
        "log_ratio_to_shipped_prior", "affine_huber_working_gaussian_v1", post.physical, (), ())
    wire = snapshot.to_dict()
    applied = apply_physical(p, admit_roof_channels(packet, **kw))
    assert TargetProfile.from_dict(applied.to_dict()) == applied
    assert Wave56Snapshot.from_dict(wire) == snapshot and len(post.physical.mean) == 4
    assert "direct_launch_us" not in str(wire)


def test_signed_drain_preserved():
    from selkie.target import replace_profile_consistent
    packet, kw = receipt()
    p = kw["identity"].profile
    signed = replace(p, hw=replace(p.hw, sync=replace(p.hw.sync, serial_drain_us=-.1)))
    updated = replace_profile_consistent(signed, serial_drain_us=.4, drain_kind="total_step")
    assert updated.knowledge.sync.serial_drain_us == -.1 and updated.serial_drain_us == p.serial_drain_us


def test_public_optimizer_forwards_provenance(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from selkie.runtime import learn_registry
    provider = Provider()
    monkeypatch.setenv("SELKIE_LEARN_DIR", str(tmp_path))
    monkeypatch.setattr(learn_registry, "import_module", lambda name: SimpleNamespace(
        open_calibration_backend=lambda target: provider))
    plan = selkie.optimize(SPEC, "cuda_cute", ctx=128, speculative_ms=(8,), strict_calibration=True)
    assert plan.calibration_provenance.state == "PARTIAL_CALIBRATED"
    assert plan.profile.dram_write_gbs == pytest.approx(916.59, abs=.01)
    assert provider.closed == 1


@pytest.mark.parametrize("attrs", [{"nvml": {"throttle_reasons": 64}},
                                    {"nvml": {"throttle_reasons": "0x40"}},
                                    {"rocm": {"throttle_status": 1}},
                                    {"contention": True}, {"throttled": True}])
def test_thermal_cannot_reach_either_store(tmp_path, monkeypatch, attrs):
    from selkie.runtime.learn_calibration import save_calibration
    from selkie.runtime.learn_fit import admit_roof_packet
    from selkie.tests.test_wave49_session_tune import Backend
    from selkie.tests.test_w67a_admission import clean_blocks
    def flagged(packet):
        return replace(packet, training=(change_sample(packet.training[0], **attrs), *packet.training[1:]))
    packet, kw = receipt()
    v2 = clean_blocks(packet)
    assert admit_roof_channels(v2, **kw).persistable
    fit = admit_roof_channels(flagged(v2), **kw)
    assert fit.bw_accepted and not fit.persistable
    save_calibration(fit, root=tmp_path)
    assert not list(tmp_path.iterdir())
    legacy = Backend()
    collect = legacy.roof_packet
    def contaminated(request, *, deadline_ns):
        clean = collect(request, deadline_ns=deadline_ns)
        args = dict(design=session._design(), expected_context_digest=request.key_digest)
        assert admit_roof_packet(clean, **args).accepted
        assert not admit_roof_packet(replace(clean, throttled=True), **args).accepted
        return flagged(clean)
    legacy.roof_packet = contaminated
    monkeypatch.setattr(LearnStore, "merge_evidence", lambda *a, **k: pytest.fail("thermal evidence merged"))
    with LearningSession(root=tmp_path, backend=legacy) as session:
        assert session.calibrate() is None
        assert "roof" in legacy.calls


@pytest.mark.parametrize("legacy", [False, True])
def test_late_wipe_closes_before_deadline(tmp_path, legacy):
    from selkie.tests.test_wave49_session_tune import Backend, Clock
    provider = Backend() if legacy else Provider()
    clock = Clock()
    method = "roof_packet" if legacy else "calibration_packet"
    collect = getattr(provider, method)
    closed = []
    provider.close = lambda: closed.append(True)
    def late(request, *, deadline_ns):
        packet = collect(request, deadline_ns=deadline_ns)
        clock.now = deadline_ns + 1
        return replace(packet, safety=replace(packet.safety, wipe_ok=False, leaked_bytes=8))
    setattr(provider, method, late)
    with LearningSession(root=tmp_path, backend=provider, clock_ns=clock) as s:
        with pytest.raises(RuntimeError, match="wipe"):
            s.calibrate()
        assert s._closed and closed == [True]


def test_expired_fit_never_survives_failed_read(tmp_path, monkeypatch):
    from selkie.runtime.learn_calibration import DAY_NS
    from selkie.tests.test_wave49_session_tune import Clock
    clock = Clock()
    provider = Provider()
    with LearningSession(root=tmp_path, backend=provider, clock_ns=clock, strict_calibration=True) as s:
        assert s.calibrate() and s._profile() != provider.identity().profile
        clock.now += 9*DAY_NS
        def timeout(*a, **kw):
            assert s._fit is s._generation is s._effective is None
            raise TimeoutError
        monkeypatch.setattr(LearnStore, "read_physical", timeout)
        with pytest.raises(CalibrationDegradedError):
            s.calibrate()
        assert s._profile() == provider.identity().profile


def test_ram_refresh_transaction_and_clock_check(tmp_path):
    provider = Provider()
    provider.packet = replace(provider.packet, clock_memory_mhz=4000., throttled=True)
    with LearningSession(root=tmp_path, backend=provider) as s:
        live = s.calibrate()
        assert live.bw_accepted and not live.persistable
        provider.packet = replace(provider.packet, validation=())
        assert s.calibrate(refresh=True) == live
        provider.sustained_clock_memory_mhz = 3000.
        assert s.calibrate().channels == ("direct_launch",)
        assert s._profile().dram_read_gbs == provider.identity().profile.dram_read_gbs


def test_session_graph_drain_and_signed_contrast(tmp_path):
    from selkie.tests.test_w67a_admission import graph_sweep
    from selkie.runtime.learn_fit import stock_digest
    from selkie.target import replace_profile_consistent
    provider = Provider()
    provider.packet, provider.kw = graph_sweep(B300)
    stock = provider.identity().profile
    with LearningSession(root=tmp_path, backend=provider) as s:
        fit = s.calibrate()
        assert s._profile().serial_drain_us == fit.serial_drain_us
        total = replace(fit, drain_kind="total_step")
        assert apply_physical(stock, total).serial_drain_us == pytest.approx(
            fit.serial_drain_us - fit.graphed_issue_us)
        assert replace_profile_consistent(stock, serial_drain_us=2., drain_kind="total_step"
                                          ).serial_drain_us == pytest.approx(2.-stock.issue_us)
        signed = replace(stock, hw=replace(stock.hw, sync=replace(stock.hw.sync, serial_drain_us=-.4)))
        incompatible = replace(fit, stock_profile_digest=stock_digest(signed))
        assert apply_physical(signed, incompatible) == signed


@pytest.mark.parametrize("working_set", [0, 100_000_000])
def test_forced_graph_falls_back_for_all_prices(working_set):
    from selkie.target import replace_profile_consistent
    _, kw = receipt()
    p = replace_profile_consistent(kw["identity"].profile, direct_launch_us=10., has_graph=False)
    def price(mode):
        q = WorkloadQuery(split_k_candidates=(2,), dispatch_mode=mode, fused_epilogue=False)
        return solve_hardware_plan(p, q, working_set_bytes=working_set)
    direct = price("direct")
    assert direct == price("graphed") == price(None)
    assert not direct.use_graph and direct.sync_mode == "two_stage"
    d = dict(direct.rationale)
    assert d["dispatch_us"] == 140 and d.get("barrier_us", d["reduction_us"]) >= 10.


@pytest.mark.parametrize("use_attrs", [True, False])
def test_bound_static_rewrite_acceptance_and_loop(use_attrs):
    from selkie.counters import ResidualCalibrator
    from selkie.lower.counter_guided import CounterGuidedRewriteLoop, verify_and_accept_rewrite
    p = receipt()[1]["identity"].profile
    image = digest_json("image")
    attrs = KernelAttrsV1("cuda_cute", "dot", image, 256, 0, 128, 124, 0, 1024, 2, 2048, 32, "sm")
    facts = attrs if use_attrs else attrs.to_resource_facts(key_digest=PROBE, schedule_digest=PROBE)
    row = KernelCounterRecord("dot", "dense", "in_situ_whole_graph", 100., executable_digest=image)
    def capture(state):
        t = 30. if state["small"] else 100.
        return ResidualCalibrator(p).attribute([replace(row, gpu_us=t)], total_obs_us=t)
    before, after = capture({"small": False}), capture({"small": True})
    resources = {"dot": facts}
    proposal, = diagnose_rewrites(before, p, resources=resources)
    assert proposal.rule_id is RewriteRuleId.MATCHED_GRAPH_TIMING
    result = verify_and_accept_rewrite(before, after, proposal, p, parity_ok=True)
    assert result.accepted and result.speedup_pct == 70.
    assert not verify_and_accept_rewrite(before, after, proposal, p, parity_ok=False).accepted
    with pytest.raises(ValueError, match="executable"):
        diagnose_rewrites([replace(row, executable_digest=PROBE)], p, resources=resources)
    loop = CounterGuidedRewriteLoop(p, resources=resources)
    outcome = loop.run({"small": False}, capture, lambda state, prop: {"small": True}, lambda *a: True)
    assert outcome.accepted_proposals == (proposal,) and loop.state["small"]


def test_cpu_vendor_and_dma_diagnostic_weighting():
    from selkie.counters import normalize_record, counter_availability
    args = dict(op_name="dot", kernel_family="dense", capture_mode="in_situ_whole_graph", gpu_us=100.)
    cpu = normalize_record("host_cpu", **args, l1d_miss_rate_pct=20.)
    assert cpu.vendor == "generic_cpu"
    assert normalize_record("cpu_sme", **args, platform="linux", l1d_miss_rate_pct=20.).vendor == "generic_cpu"
    epyc = normalize_record("host_cpu", **args, target="AMD EPYC", cycles=1)
    assert counter_availability(epyc)["backend"] == "host_cpu"
    gpu = normalize_record("rocm_hip", **args, mem_stall_pct=40.)
    assert not diagnose_rewrites([gpu], selkie.resolve_profile(B300))
    nv = normalize_record("cuda_cute", **args, mem_stall_pct=40.)
    assert not diagnose_rewrites([nv], selkie.resolve_profile(B300))
    assert not diagnose_rewrites([nv], selkie.resolve_profile("m5u"))
    tpu = normalize_record("tpu_pallas", **args, mem_stall_pct=40., dram_bw_gbs=20.,
        compulsory_read_bytes=1_000_000, extra_vendor_metrics=(("rho_duty", .5),
                                                             ("probe_dram_amplification", 2.)))
    prop, = diagnose_rewrites([tpu], selkie.resolve_profile("tpu_v6e_1"), dma_slots=4, double_buffer=False)
    assert prop.recommended_params["dma_slots"] == 4 and prop.recommended_params["buffers"] == 1
    assert prop.normalized_metrics["relative_dram_amplification"] == 1
    assert prop.priority == pytest.approx(1.4/16)


def test_turnaround_propagates_to_deployed_simulator():
    from selkie.tests.test_w67a_admission import clean_blocks, diagnostic_sweep
    packet, kw = diagnostic_sweep(B300)
    fit = admit_roof_channels(clean_blocks(packet), **kw)
    assert fit.rw_turnaround_us_per_gb is not None and fit.rw_turnaround_us_per_gb > 0
    stock = kw["identity"].profile
    with_tau = apply_physical(stock, fit)
    without_tau = apply_physical(stock, replace(fit, rw_turnaround_us_per_gb=None))
    expected_rw = 2.0 / (1.0 / fit.dram_read_gbs + 1.0 / fit.dram_write_gbs + fit.rw_turnaround_us_per_gb / 1e6)
    assert with_tau.dram_rw_gbs == pytest.approx(expected_rw)
    sim_with = selkie.simulate_model(SPEC, with_tau, m=8, ctx=128)
    sim_without = selkie.simulate_model(SPEC, without_tau, m=8, ctx=128)
    assert sim_with.gpu_ms_per_round != sim_without.gpu_ms_per_round


def test_graphed_drain_does_not_leak_into_forced_direct_split_k():
    from selkie.tests.test_w67a_admission import clean_blocks, graph_sweep
    packet, kw = graph_sweep(B300)
    fit = admit_roof_channels(clean_blocks(packet), **kw)
    base_stock = kw["identity"].profile
    stock = replace(base_stock, hw=replace(base_stock.knowledge,
                    sync=replace(base_stock.knowledge.sync, has_atomic_ltw=False)))
    live = apply_physical(stock, fit, mode="graphed", stock_profile=base_stock)
    assert live.graphed_serial_drain_us == pytest.approx(fit.serial_drain_us)
    assert live.direct_serial_drain_us == pytest.approx(stock.knowledge.sync.serial_drain_us)
    q_direct = WorkloadQuery(M=16, N=128, K=8192, ctx=128, layers=1, ops_per_layer=1,
                             allowed_dtypes=("bf16",), min_acc_bits=32, split_k_candidates=(4,),
                             dispatch_mode="direct")
    q_graph = replace(q_direct, dispatch_mode="graphed")
    stock_direct = solve_hardware_plan(stock, q_direct, working_set_bytes=1 << 26)
    live_direct = solve_hardware_plan(live, q_direct, working_set_bytes=1 << 26)
    assert dict(live_direct.rationale)["barrier_us"] > 0
    assert dict(live_direct.rationale)["barrier_us"] == pytest.approx(dict(stock_direct.rationale)["barrier_us"])
    assert live_direct.estimated_op_us == pytest.approx(stock_direct.estimated_op_us)
    live_graph = solve_hardware_plan(live, q_graph, working_set_bytes=1 << 26)
    assert dict(live_graph.rationale)["barrier_us"] == pytest.approx(
        fit.serial_drain_us + live.graphed_issue_us)
    assert dict(live_graph.rationale)["barrier_us"] != pytest.approx(dict(live_direct.rationale)["barrier_us"])


def test_provider_fit_veto_blocks_durable_publication(tmp_path):
    provider = Provider(B300)
    provider.fit_calibration = lambda packet, records=(), anchors=(): {"decision": "diagnostic", "bw_accepted": False}
    with LearningSession(backend=provider, root=tmp_path) as s:
        fit = s.calibrate()
        assert fit is not None and not fit.bw_accepted and not fit.persistable
        assert "PROVIDER_DIAGNOSTIC" in fit.provenance.reasons
        assert not list(tmp_path.rglob("physical.v2.json"))
