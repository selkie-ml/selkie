"""Wave 69A CPU fixtures. All measurements are synthetic."""
from dataclasses import replace
from importlib import import_module
import json
import math
import time

import pytest

from selkie import core_ir as ir
from selkie import representation_contracts as c
from selkie.core_ir.ir import graph_digest
from selkie.lower import hw_solver as hw
from selkie.lower import w69a_representation as rep
from selkie.lower.learn_verify import (PAIR_FRACTIONS, PairedPromotionService, block_log_contrast,
                                       freeze_aa_tau, lifetime_log_threshold, log_mixture_wealth,
                                       timer_bounded_envelope)
from selkie.runtime.learn_calibration import admit_representation_fit, representation_regime
from selkie.runtime.learn_contracts import Campaign, ComparisonRequest, MatchedBlock
from selkie.runtime.learn_fit import apply_physical, stock_digest
from selkie.runtime.learn_session import LearningSession, TuneConfig, _reference
from selkie.runtime.learn_store import LearnStore
from selkie.sim import HeteroOp
from selkie.target import (REFERENCE_TARGET_PROFILES, SYNTHETIC_M5U_PROFILE as M5, cuda_conditional_graph_supported,
                           cuda_resource_arch, load_hardware_profile, nvidia_profile_from_table,
                           representation_capability_digest)
from selkie.tests.test_wave49_session_tune import Backend, Clock, KEY, SPEC, Promotion, _proof
from selkie.tests.test_w67a_registry import Provider as PhysicalProvider

L4 = nvidia_profile_from_table("l4_sm89")
B300 = nvidia_profile_from_table("b300_sm100")
SM103 = nvidia_profile_from_table("b300_sm103")
BASE = c.RepresentationChoice(c.BindingTime.DYN_TENSOR, c.ControlCarrier.HOST_LOOP,
                              c.MapRealization.ALU_EXACT, c.StorageLayout.NATIVE, c.CachePolicy.DEFAULT,
                              "bit_exact", 0., True, "stock")
TAPE = replace(BASE, is_canonical_baseline=False, kernel_key="tape", binding_time=c.BindingTime.CONST_TAPE,
               control_carrier=c.ControlCarrier.CTA_TAPE_GLOBAL, grid_ctas=1, cta_threads=256, tape_bytes=4096)
CONST = replace(TAPE, control_carrier=c.ControlCarrier.CTA_TAPE_CONST, kernel_key="constant")
KNEE = c.WalkerKnee("mlp", "solo", 4096, 1 << 27, 1, (1, 2, 4, 8, 11, 16),
                    (12.25, 6.12, 3.14, 1.74, 1.16, 1.16), 11, capacity_walks_per_ns=11/12.25,
                    service_ns=12.25)
STREAM = c.StreamProtection("cs", "read", 64, 1 << 27, 1 << 27, 10., 40., 11., 80., 81.,
                            6, .1, True, True, 30., 29., 2., eta_nt=.99)
HIER = c.TranslationHierarchy(key_digest=KEY.digest, source="fixture", engine="cuda",
                              l1i_bytes=192 << 10, l1d_bytes=128 << 10, l2_bytes=4 << 20,
                              page_bytes=4096, superpage_bytes=2 << 20, va_preserves_superpage=True,
                              tlb_l1_entries=8, tlb_l2_entries=64, walk_hit_ns=12.25, walk_miss_ns=100.,
                              supports_cuda_cs=True, pte_shares_cache=True, evidence_digest=c.digest_json("fixture"),
                              walker_knees=(KNEE,), stream_protection=(STREAM,))


def _graph():
    tensors = tuple(ir.CoreTensor(i, f"v{i}", (8,), "float64") for i in range(2))
    node = ir.CoreNode(ir.CoreOp.SemiringMap, (0,), (1,), ir.make_params({"op": "neg"}),
                       meta=ir.CoreMeta(source_op_id="neg", order_policy=ir.OrderPolicy.BOUNDED))
    return ir.CoreGraph(tensors, (0,), (node,), (1,))


def _regime(graph, profile=L4, **options):
    return c.RepresentationRegime(KEY.digest, "physical", representation_capability_digest(profile, **options),
                                  graph_digest(graph), "bindings", "decode", 1, 2048, 4096, 1, 0, 1,
                                  "bf16", "warm", "solo", "pattern", 50)


def _solve(profile=L4, *, graph=None, choices=(BASE, TAPE, CONST), policy=ir.ExecutionPolicy.EXACT, **options):
    graph = graph or _graph()
    return rep.solve_representation_plans(profile, graph, refined=ir.refine_core_graph(graph, policy=policy),
        regime=_regime(graph, profile, translation=options.get("translation"),
                       driver_cuda_version=options.get("driver_cuda_version")),
        bindings_digest="bindings", choices=choices, backend="cuda",
        implementation_digest="implementation", **options)


def test_external_roundtrip_and_provenance():
    graph = _graph()
    before = graph_digest(graph)
    refined = ir.refine_core_graph(graph, policy=ir.ExecutionPolicy.EXACT)
    plan = _solve(graph=graph)[0].representation
    wire = rep.representation_to_obj(plan)
    assert wire["schema"] == c.REPRESENTATION_SCHEMA
    copy = rep.representation_from_obj(json.loads(json.dumps(wire)), graph=graph, refined=refined,
                                       bindings_digest="bindings", regime=_regime(graph))
    assert plan == copy and rep.representation_digest(copy) == plan.canonical_digest()
    assert graph_digest(graph) == before == plan.regime.graph_digest
    with pytest.raises(ValueError):
        rep.representation_from_obj(dict(wire, extra=True))
    for change in (dict(is_canonical_baseline=False), dict(max_error_bound=1.), dict(max_error_bound=math.nan),
                   dict(code_bytes=-1), dict(unknown=True)):
        with pytest.raises(ValueError):
            rep.representation_from_obj(dict(wire, choices=[wire["choices"][0] | change, *wire["choices"][1:]]))
    for bad in (replace(plan, refinement_digest="stale"),
                replace(plan, regime=replace(plan.regime, graph_digest="stale")),
                replace(plan, regime=replace(plan.regime, bindings_digest="stale"))):
        with pytest.raises(ValueError, match="binding"):
            rep.verify_representation_plan(bad, graph, refined=refined, bindings_digest="bindings")
    with pytest.raises(ValueError, match="baseline"):
        _solve(choices=(TAPE, CONST))


def test_carriers_exactness_and_confidence():
    assert _solve(L4)[0].representation.selected_index == 1
    assert _solve(B300)[0].representation.selected_index == 2
    assert _solve(SM103)[0].representation.selected_index == 2
    for options in (dict(uncertainty_us=10.), dict(min_margin_us=20.)):
        assert _solve(**options)[0].representation.selected_index == 0
    multi = replace(TAPE, grid_ctas=2)
    coop = replace(multi, control_carrier=c.ControlCarrier.COOP_TAPE)
    cond = replace(BASE, control_carrier=c.ControlCarrier.COND_GRAPH, is_canonical_baseline=False)
    choices = (BASE, multi, coop, cond)
    assert len(_solve(choices=choices)) == 1
    priced = _solve(choices=choices, driver_cuda_version=(13, 0), max_coop_ctas=2)
    assert [p.representation.selected_index for p in priced] == [3, 0]
    poly = replace(TAPE, map_realization=c.MapRealization.ALU_POLY)
    approx = replace(poly, exactness="bounded_approx", max_error_bound=1e-6)
    lut = replace(TAPE, map_realization=c.MapRealization.INREG_LUT, table_bytes=64)
    table = replace(lut, map_realization=c.MapRealization.MEM_TABLE, table_bytes=1 << 28)
    choices = (BASE, poly, approx, lut, replace(lut, table_bytes=65), table)
    assert [p.representation.selected_index for p in _solve(choices=choices, max_error_bound=1e-5)] == [3, 0]
    assert len(_solve(choices=choices, policy=ir.ExecutionPolicy.BOUNDED, max_error_bound=1e-6)) == 3


def test_shared_cache_and_stream_protection():
    def epoch(size, policy=c.CachePolicy.DEFAULT):
        return rep.price_coupled_epoch(translation=HIER, code_bytes=558 << 10, cache_policy=policy,
            streams=(rep.EpochStream(size, streamable=True, compulsory_bytes=size),
                     rep.EpochStream(512 << 10, traffic_bytes=8 << 20)))
    hot, sparse = epoch(64 << 10), epoch(10 << 20)
    assert hot.code_miss_bytes == sparse.code_miss_bytes == 558 << 10
    assert hot.outer_hit == 1 > sparse.outer_hit and hot.outer_alloc_bytes < 1 << 20
    plain, hinted = epoch(128 << 20), epoch(128 << 20, c.CachePolicy.STREAM_CS_NT)
    assert hinted.outer_alloc_bytes < plain.outer_alloc_bytes
    assert hinted.outer_hit > plain.outer_hit and hinted.tlb_us < plain.tlb_us
    assert hinted.pte_bytes == plain.pte_bytes > 0 and hinted.memory_us < plain.memory_us


def test_walker_ceiling_and_cliff():
    def cost(n, knee=KNEE):
        return rep.price_coupled_epoch(translation=replace(HIER, walker_knees=(knee,), l2_bytes=1 << 30),
                    m_flight=n, tlb_l2_ns=0., streams=(rep.EpochStream(128 << 20, accesses=32768, stride_bytes=4096),))
    one = cost(1)
    for n in (2, 4, 8, 11, 16, 32):
        assert cost(n).tlb_us == pytest.approx(one.tlb_us / min(n, 11))
    cliff = replace(KNEE, cliff_detected=True, cliff_level=16, safe_max_level=8)
    assert not cost(8, cliff).cliff_guard and cost(16, cliff).cliff_guard
    assert cost(16, cliff).tlb_us == pytest.approx(one.tlb_us / 11)
    assert len(_solve(translation=replace(HIER, walker_knees=(cliff,)), m_flight=16,
                      streams=(rep.EpochStream(1 << 27, stride_bytes=4096),))) == 1


def test_half_l1i_and_reuse():
    spec = c.SjGatherPlanSpec("op", "pattern", 69968, 160)
    args = dict(l1i_bytes=192 << 10, expected_reuse_tokens=160)
    rep.verify_sj_gather(spec, **args)
    for bad in (dict(l1i_bytes=None), dict(l1i_bytes=128 << 10), dict(other_code_bytes=69856),
                dict(expected_reuse_tokens=159), dict(expected_reuse_tokens=None)):
        with pytest.raises(ValueError):
            rep.verify_sj_gather(spec, **(args | bad))


def _launches(m, experts=0, **options):
    return rep.enumerate_q4_launches(m=m, n=4096, k=4096, expert_count=experts,
                                     bindings_digest="bindings", **options)


@pytest.mark.parametrize("m", [*range(1, 17), 64])
def test_explicit_launches(m):
    launches = _launches(m)
    for profile in (L4, B300, M5):
        best = rep.select_q4_launch(launches, profile_or_hw=profile)
        assert best.bm == (64 if m == 64 else 16)
    assert rep.select_q4_launch(launches, uncertainty_us=1e6).tile_hint == (16 if m <= 16 else 64)
    if m == 64:
        small = next(q for q in launches if q.bm == 16 and q.split_k == 1)
        assert rep.price_q4_launch(small).weight_reads == 4
        assert rep.price_q4_launch(best).weight_reads == 1
    split = next(q for q in launches if q.split_k == 4)
    assert rep.price_q4_launch(split).reduction_bytes == 8 * m * 4096 * 4
    assert all(q.split_k == 1 for q in _launches(m, max_workspace_bytes=0))
    with pytest.raises(ValueError):
        rep.price_q4_launch(replace(split, workspace_bytes=0))
    with pytest.raises(ValueError):
        rep.select_q4_launch((split,))


@pytest.mark.parametrize("m,grouped", [(1, False), (4, False), (256, True)])
def test_moe_routing(m, grouped):
    hist = tuple(m // 8 + (i < m % 8) for i in range(8))
    launches = _launches(m, 8)
    assert rep.select_q4_launch(launches, histogram=hist).grouped is grouped
    assert not rep.select_q4_launch(launches, histogram=hist, uncertainty_us=1e6).grouped
    assert hw.select_moe_dispatch(L4, weight_codec="q4_g64", m_per_expert=m).dispatch == "grouped_gemm"
    result = hw.select_moe_dispatch(L4, weight_codec="q4_g64", histogram=hist, use_coupled_pricing=True)
    assert (result.dispatch == "grouped_gemm") is grouped


def test_opt_in_hardware_selectors():
    legacy = hw.solve_hardware_plan(M5)
    assert legacy == hw.enumerate_hardware_plans(M5)[0] == hw.solve_hardware_plan(M5, translation=HIER)
    assert legacy.cache_policy == "default"
    opts = dict(translation=HIER, use_coupled_pricing=True)
    assert hw.solve_hardware_plan(M5, use_coupled_pricing=True, translation=replace(
        HIER, supports_cuda_cs=False)) == legacy
    assert hw.solve_hardware_plan(M5, **opts, uncertainty_us=1e9) == legacy
    stream = hw.solve_hardware_plan(L4, working_set_bytes=1 << 20, use_coupled_pricing=True,
                                    translation=replace(HIER, va_preserves_superpage=False))
    assert stream.cache_policy == "default"  # no matching stream geometry
    args = dict(n_buffers=1, total_bytes=64 << 20)
    assert not hw.select_superpage_arena(M5, **args).enabled
    assert not hw.select_superpage_arena(M5, **args, **opts).enabled
    assert hw.select_superpage_arena(L4, **args, **opts).enabled
    assert not hw.select_superpage_arena(M5, n_buffers=4, total_bytes=1024, **opts).enabled
    args = dict(sibling_n=3072, sibling_k=2304, sibling_weight_bytes=4_000_000, sibling_m=4,
                attn_kv_bytes_per_visit=2 << 20, attn_layers=40, attn_us=5., sibling_base_us=10.)
    old = hw.select_spatial_overlap(M5, **args)
    assert old == hw.select_spatial_overlap(M5, translation=HIER, **args)
    assert old == hw.select_spatial_overlap(M5, **args, **opts)
    metal = dict(use_coupled_pricing=True, translation=replace(
        HIER, engine="metal", supports_cuda_cs=False, stream_protection=()))
    new = hw.select_spatial_overlap(M5, **args, **metal)
    assert 0 < dict(new.rationale)["cache_resident"] < 1 and new != old
    assert not hw.select_spatial_overlap(M5, **args, **metal, uncertainty_us=100).enable
    platform = load_hardware_profile().knowledge
    m, n, k = 9, 14336, 4096
    op = HeteroOp("proj", "Linear", "dense", m, n, k, "bf16", 2*k*n, 2*m*k, 2*m*n)
    def placement(**kwargs):
        return hw.plan_heterogeneous((op,), engines=platform.engines, links=platform.links,
            fabric=platform.fabric, allow_fp16_promotion=True, **kwargs).program.regions[0].mode
    assert placement() == "host" and placement(use_coupled_pricing=True) == "column_shard"
    assert placement(**opts) == "host"


def test_dma_quantization_competes_with_pack_cost():
    def precision(m, **kwargs):
        return hw.select_moe_dispatch(REFERENCE_TARGET_PROFILES["tpu_v6e_1"], weight_codec="q4_g64",
                                      group_size=256, m_per_expert=m, **kwargs).precision_mode
    assert precision(96) == "w4a16" and precision(97) == "w4a8"
    assert precision(97, use_coupled_pricing=True) == "w4a16"
    assert precision(1024, use_coupled_pricing=True) == "w4a8"
    assert precision(1024, use_coupled_pricing=True, uncertainty_us=1e6) == "w4a16"


class FastBackend(Backend):
    def __init__(self, log_ratio=-2.629, *, spike_at=None):
        super().__init__()
        self.log_ratio = log_ratio
        self.spike_at = spike_at
        self.blocks = {}

    def measure_block(self, baseline, candidate, **options):
        b = super().measure_block(baseline, candidate, **options)
        x = .01 if self.calls.count("measure") == self.spike_at else self.log_ratio
        slots = tuple(100000 if arm == "A" else round(100000 * math.exp(x)) for arm in b.order)
        origin = self.calls.count("measure") * 10**8
        self.block = replace(b, slot_ns=slots, start_ns=tuple(origin + sum(slots[:i]) for i in range(4)))
        self.blocks[b.context_digest] = self.block
        return self.block


@pytest.mark.parametrize("x", [-1.7, -2.223, -2.629, -4.7, 4.7])
def test_timer_bounded_campaign(tmp_path, x):
    assert freeze_aa_tau((-.03, .01), .02) == .03
    assert timer_bounded_envelope(1., 1000.) == math.log(1000.)
    gate = PairedPromotionService(aa_log_ratios=(.012, -.014))
    with LearningSession(root=tmp_path, backend=FastBackend(x), promotion=gate) as session:
        result = session.tune(SPEC, TuneConfig(draft_ms=(0,)))
        campaign, = session._store.read_control().campaigns
        assert campaign.tau == .014 and campaign.envelope == math.log(100.)
        if abs(x) > gate.envelope:
            assert campaign.status == "aborted" and not result.certified_gain
        else:
            assert campaign.status == "crossed" and result.certified_gain
            assert 16 <= campaign.n_blocks <= 64
            assert len(campaign.abba_contrasts) == len(campaign.baab_contrasts)
            assert log_mixture_wealth(campaign.log_wealth) >= lifetime_log_threshold(1)


def test_paired_floor_and_half_pair_restart(tmp_path):
    ctx = c.digest_json("context")
    a, b = (_reference(KEY, ctx, x) for x in ("baseline", "candidate"))
    gate = PairedPromotionService(alpha_lifetime=.9)
    backend = FastBackend(-3.9)
    req = ComparisonRequest(a, b, ctx, .01, gate.envelope, 1)
    state = gate.begin(req)
    for i in range(16):
        order = ("ABBA", "BAAB")[i % 2]
        prev = state.log_wealth
        state = gate.observe(state, backend.measure_block(a, b, order=order, deadline_ns=10**18))
        if i % 2 == 0:
            assert state.log_wealth == prev
        assert state.status == ("crossed" if i == 15 else "pending")
    for i in range(2):
        with LearningSession(root=tmp_path, backend=backend, promotion=PairedPromotionService()) as s:
            s._snapshot()
            trial, error = s._compare(a, b, 10**18, _proof(ctx))
            assert error is None and trial.state.n_blocks == i + 1
            assert (max(trial.state.log_wealth) > 0) == bool(i)


def test_predeclared_tight_timer_domain(tmp_path):
    # Independent knowledge of the timer domain can shorten a campaign.
    gate = PairedPromotionService(min_timer_us=18., deadline_us=101., max_blocks=24)
    with LearningSession(root=tmp_path, backend=FastBackend(-1.7), promotion=gate) as session:
        assert session.tune(SPEC, TuneConfig(draft_ms=(0,))).certified_gain
        campaign, = session._store.read_control().campaigns
        assert 16 <= campaign.n_blocks <= 24
        assert campaign.envelope == pytest.approx(math.log(101 / 18))


def test_full_campaign_survives_noisy_crossing(tmp_path):
    backend = FastBackend(spike_at=30)
    gate = PairedPromotionService(min_timer_us=2., deadline_us=2. * math.exp(4))
    with LearningSession(root=tmp_path, backend=backend, promotion=gate) as s:
        report = s.tune(SPEC, TuneConfig(draft_ms=(0,)))
        campaign, = s._store.read_control().campaigns
        assert campaign.n_blocks == 30 and report.certified_gain
        assert max(backend.block.slot_ns) > 100000
        assert campaign.arm_times_us[1] < 10 and report.cells[0].measured_ms < .01


def test_context_local_rollback_and_restart(tmp_path):
    backend = FastBackend()
    with LearningSession(root=tmp_path, backend=backend, promotion=PairedPromotionService()) as s:
        # The second cell wins locally despite worse throughput per token.
        report = s.tune(SPEC, TuneConfig(draft_ms=(0,), batch_sizes=(16, 1), tune_batch=True))
        assert [x.status for x in report.cells] == ["promoted", "promoted"]
        (a, checkpoint), (b, _) = backend.activations
        assert a.context_digest != b.context_digest
        block = backend.blocks[a.context_digest]
        s.observe(replace(block, telemetry_ok=False))
        assert backend.restored == [checkpoint]
        assert s.incumbent_by_context == {a.context_digest: checkpoint, b.context_digest: b}
    with LearningSession(root=tmp_path, backend=FastBackend()) as s:
        s._snapshot()
        assert s.incumbent_by_context == {a.context_digest: checkpoint, b.context_digest: b}
        assert (a.context_digest, a.schedule_digest) in s._quarantined


def test_winner_and_compiled_checkpoint(tmp_path):
    ctx = c.digest_json("compiled")
    baseline, fast, slow, third = (_reference(KEY, ctx, x) for x in ("baseline", "fast", "slow", "third"))
    fast = replace(fast, artifact_digest=c.digest_json("compiled payload"))
    clock = Clock()
    backend = FastBackend(spike_at=30)
    gate = PairedPromotionService(min_timer_us=2., deadline_us=2. * math.exp(4))
    with LearningSession(root=tmp_path, backend=backend, promotion=gate, clock_ns=clock) as s:
        s._snapshot()
        def cross(a, b):
            for _ in range(64):
                trial, error = s._compare(a, b, 10**9, _proof(ctx))
                assert error is None
                if trial.state.status == "crossed":
                    return trial
            pytest.fail("campaign failed to cross")
        first = cross(baseline, fast)
        assert max(backend.block.slot_ns) > 100000
        backend.log_ratio = -1.7
        other = cross(baseline, slow)
        assert first.times[1] < other.times[1]
        # Even a caller with a stale latest-block summary cannot reverse the ranking.
        winner = s._finish_trials([other, replace(first, times=(100., 101.))], 10**9)
        assert winner.request.candidate == fast
        assert s._finish_trials([cross(fast, third)], 10**9)
    with LearningSession(root=tmp_path, backend=backend) as s:
        s._snapshot()
        s.observe(replace(backend.block, telemetry_ok=False))
        assert backend.restored == [fast] and s.incumbent_by_context[ctx] == fast


def test_pending_confirmation_is_regime_local(tmp_path):
    backend = FastBackend()
    with LearningSession(root=tmp_path, backend=backend, promotion=PairedPromotionService()) as s:
        regime = _regime(_graph())
        config = TuneConfig(draft_ms=(0,), representation_regime=regime)
        assert s.tune(SPEC, config).certified_gain
        b = backend.block
        trigger = replace(b, slot_ns=tuple(4000 if arm == "B" else 1000 for arm in b.order),
                          start_ns=(0, 5000, 10000, 15000))
        assert s.observe(trigger).trigger_digest
        assert s.tune(SPEC, config).cells[0].reasons == ("confirmation_pending",)
        changed = replace(config, representation_regime=replace(regime, cache_state="cold"))
        assert s.tune(SPEC, changed).certified_gain
        assert len(s.incumbent_by_context) == 2 and s._confirming(b.context_digest)


@pytest.mark.parametrize("fault", ["failure", "stale", "timeout", "late_finalize"])
def test_failed_publish(tmp_path, fault, monkeypatch):
    clock = Clock()
    class Fail(FastBackend):
        def activate(self, candidate, *, checkpoint):
            super().activate(candidate, checkpoint=checkpoint)
            with LearnStore.open(KEY, root=tmp_path) as other:
                assert other.read_control().campaigns[-1].activation_reserved
                if fault == "stale":
                    other.update_control(lambda x: replace(x, generation=x.generation + 1))
                elif fault == "timeout":
                    clock.now = 31_000_000_000
                elif fault == "failure":
                    raise RuntimeError("activation failure")

    backend = Fail()
    with LearningSession(root=tmp_path, backend=backend, promotion=PairedPromotionService(), clock_ns=clock) as s:
        if fault == "late_finalize":
            original = LearnStore.compare_exchange_control
            def late(store, generation, new):
                committed = original(store, generation, new)
                if committed and new.monitors:
                    clock.now = 31_000_000_000
                return committed
            monkeypatch.setattr(LearnStore, "compare_exchange_control", late)
        report = s.tune(SPEC, TuneConfig(draft_ms=(0,)))
        assert not report.certified_gain
    candidate, checkpoint = backend.activations[0]
    assert backend.restored == [checkpoint]
    with LearnStore.open(KEY, root=tmp_path) as store:
        control = store.read_control()
        assert not any(m.status == "active" for m in control.monitors)
        assert not control.campaigns[-1].activation_reserved
        assert not any(d.e_outcome == "promoted" for d in control.decisions)
        assert control.quarantine[0][:2] == (candidate.context_digest, candidate.schedule_digest)


@pytest.mark.parametrize("channel", ["bw", "graphed_issue", "direct_launch", "drain"])
def test_separate_fit(channel):
    regime = _regime(_graph())
    fit = c.RepresentationFit(regime_digest=representation_regime(regime), implementation_digest="impl",
        evidence_digest="evidence", params=(("setup", 1.),), uncertainty_us=.2, train_groups=5,
        holdout_groups=2, generation=1, expires_ns=100, decision="enabled")
    opts = dict(regime=regime, implementation_digest="impl", now_ns=99)
    assert admit_representation_fit(fit, **opts) == fit
    assert len(_solve(calibration=replace(fit, uncertainty_us=100., implementation_digest="implementation"),
                      now_ns=99)) == 1
    with pytest.raises(ValueError, match="physical"):
        admit_representation_fit(replace(fit, params=((channel, 1.),)), **opts)
    with pytest.raises(ValueError):
        admit_representation_fit(replace(fit, expires_ns=99), **opts)
    for item in (fit, HIER):
        with pytest.raises(TypeError):
            apply_physical(L4, item)


@pytest.mark.parametrize("backend", ["cpu_sme", "cuda_cute", "metal4", "rocm_hip", "tpu_pallas"])
def test_provider_and_sidecar(tmp_path, backend):
    module = import_module(f"selkie.backends.{backend}.learn")
    assert (module.discover_translation_provider() is not None) == (backend == "cpu_sme")
    physical = PhysicalProvider()
    identity = physical.identity()
    key = identity.key
    hierarchy = replace(HIER, key_digest=key.digest)
    original = stock_digest(identity.profile)
    class Provider:
        calls = 0
        def probe_translation(self, key_digest, *, deadline_ns, cache_only):
            self.calls += 1
            assert key_digest == key.digest and not cache_only
            return hierarchy
    provider = Provider()
    opts = dict(key_digest=key.digest, deadline_ns=time.monotonic_ns() + 10**9)
    with LearnStore.open(key, root=tmp_path) as store:
        with pytest.raises(ValueError, match="admission"):
            store.write_translation_sidecar(hierarchy)
        assert module.attach_translation_sidecar(store, **opts, provider=provider) is None
        assert provider.calls == 0
    with LearningSession(root=tmp_path, backend=physical) as session:
        assert session.calibrate().channels
    with LearnStore.open(key, root=tmp_path) as store:
        if backend != "cpu_sme":
            assert module.attach_translation_sidecar(store, **opts) is None
        assert module.attach_translation_sidecar(store, **opts, provider=provider, cache_only=True) is None
        assert module.attach_translation_sidecar(store, **opts, provider=provider) == hierarchy
        with pytest.raises(ValueError):
            store.write_translation_sidecar(replace(HIER, key_digest="wrong"))
        with pytest.raises(ValueError):
            store.write_translation_sidecar(replace(HIER, page_bytes=123))
    with LearnStore.open(key, root=tmp_path, readonly=True) as store:
        assert store.read_translation_sidecar() == hierarchy
        assert module.attach_translation_sidecar(store, **opts, cache_only=True) == hierarchy
        assert provider.calls == 1 and store.read_physical().current.fit.channels
    assert original == c.digest_json(identity.profile.to_dict()) == stock_digest(identity.profile)


@pytest.mark.parametrize("profile,digest", [
    (L4, "59162c2b7f10d8113d7e5879e2ed8aaddeef0c2810355bdba86f89d50ed3ca08"),
    (B300, "f96354dc90bada1e97be71031807265142e61b7fc4dfaae6b780f4f93e23e34d"),
    (SM103, "81075b86c8409e26d27d70aabd65e47455873419131978b33f0820d89630bace"),
    (nvidia_profile_from_table("h100_sm90"), "070fab798fc3eb83bc4fc568dfedd9369ed6e3b57f9c1aa6c3cb2d44d64e82fd"),
    (M5, "fc0262d8944e2eba2815e090ae79df8b0ecd2ef7d537cc649cb435ad03e932d5"),
])
def test_conditional_graph_and_stock_identity(profile, digest):
    assert stock_digest(profile) == digest
    before = profile.to_dict()
    for version in ((12, 4), (13, 0), 13000):
        expected = profile != M5 and (version != (12, 4) or profile not in (B300, SM103))
        assert cuda_conditional_graph_supported(profile, driver_cuda_version=version) is expected
    assert not cuda_conditional_graph_supported(profile, driver_cuda_version=(12, 3))
    assert cuda_resource_arch(profile) == (profile.schedule_arch if profile in (B300, SM103) else None)
    assert representation_capability_digest(profile) != representation_capability_digest(profile, translation=HIER)
    assert profile.to_dict() == before and c.digest_json(before) == stock_digest(profile) == digest


def test_timer_domain_null_and_endpoints():
    for lo, hi in ((1., 100.), (.001, 1e6), (18., 101.)):
        support = timer_bounded_envelope(lo, hi)
        assert support == math.log(hi) - math.log(lo)
        assert support == pytest.approx(math.log(hi / lo))
        tau = .01
        # Least favorable null, supported exactly on the two extreme contrasts.
        p = (support + tau) / (2 * support)
        for f in PAIR_FRACTIONS:
            low, high = (1 - f * (z + tau) / (support + tau) for z in (-support, support))
            assert low >= 0 and high >= 0
            assert p * low + (1 - p) * high <= 1 + 1e-15
    ctx = c.digest_json("timer")
    a, b = (_reference(KEY, ctx, arm) for arm in "AB")
    gate = PairedPromotionService()
    request = ComparisonRequest(a, b, ctx, gate.tau, gate.envelope, 1)
    for slots in ((1, 10**9, 10**9, 1), (999,) * 4, (100001,) * 4):
        block = MatchedBlock("ABBA", slots, (0, 1, 2, 3), ctx, True, True, (_proof(ctx),) * 4)
        assert gate.observe(gate.begin(request), block).status == "aborted"


@pytest.mark.parametrize("lo,hi", [(.5, 50.), (1., 200.)])
@pytest.mark.parametrize("sign", [-1, 1])
def test_inclusive_timer_endpoints(lo, hi, sign):
    ctx = c.digest_json("endpoints")
    a, b = (_reference(KEY, ctx, arm) for arm in "AB")
    gate = PairedPromotionService(min_timer_us=lo, deadline_us=hi)
    state = gate.begin(ComparisonRequest(a, b, ctx, gate.tau, gate.envelope, 1))
    for order in ("ABBA", "BAAB"):
        slots = tuple(round(1000 * (hi if (arm == "B") == (sign > 0) else lo)) for arm in order)
        starts = tuple(sum(slots[:i]) for i in range(4))
        block = MatchedBlock(order, slots, starts, ctx, True, True, (_proof(ctx),) * 4)
        state = gate.observe(state, block)
        assert state.status == "pending"
    expected = tuple(1 - f * (sign * gate.envelope + gate.tau) / (gate.envelope + gate.tau)
                     for f in PAIR_FRACTIONS)
    assert tuple(map(math.exp, state.log_wealth)) == pytest.approx(expected)


@pytest.mark.parametrize("order", ["ABBA", "BAAB"])
@pytest.mark.parametrize("speed", [5., 13.86])
def test_sequential_timestamp_symmetry(order, speed):
    slots = tuple(100000 if arm == "A" else round(100000 / speed) for arm in order)
    starts = tuple(sum(slots[:i]) for i in range(4))
    block = MatchedBlock(order, slots, starts, KEY.digest, True, True, (_proof(KEY.digest),) * 4)
    assert block_log_contrast(block) == pytest.approx(-math.log(speed), abs=.0001)
    for skew in ((0, 1000, 2000, 5000), (0, 100, 120, 500)):
        with pytest.raises(ValueError, match="asymmetric"):
            block_log_contrast(replace(block, start_ns=skew))


@pytest.mark.parametrize("speed", [1.285, 1.5, 2., 3., 5., 13.86])
def test_paired_power_and_resumption(tmp_path, speed):
    backend = FastBackend(-math.log(speed))
    config = TuneConfig(draft_ms=(0,))
    if speed == 1.285:
        with LearningSession(root=tmp_path, backend=backend, promotion=PairedPromotionService()) as s:
            assert not s.tune(SPEC, replace(config, blocks_per_call=257)).certified_gain
            pending, = s._store.read_control().campaigns
            assert pending.status == "pending" and pending.n_blocks == 257
    with LearningSession(root=tmp_path, backend=backend, promotion=PairedPromotionService()) as s:
        assert s.tune(SPEC, config).certified_gain
        winner, = s._store.read_control().campaigns
        assert 16 <= winner.n_blocks <= 512 and winner.status == "crossed"
        if speed == 1.285:
            assert winner.n_blocks > 257 and winner.comparison_digest == pending.comparison_digest
            assert winner.envelope == pending.envelope == math.log(100.)


def _cross(session, a, b):
    for _ in range(100):
        trial, error = session._compare(a, b, 10**18, _proof(a.context_digest))
        assert error is None
        if trial.state.status == "crossed":
            return trial
    pytest.fail("expected a synthetic crossing")


def test_stale_activation_resolves_concurrent_rollback(tmp_path):
    ctx = c.digest_json("stale")
    a, b, candidate = (_reference(KEY, ctx, arm) for arm in "ABC")
    class RacingBackend(FastBackend):
        def activate(self, ref, *, checkpoint):
            super().activate(ref, checkpoint=checkpoint)
            self.live = ref
            if ref == candidate:
                # The other session still monitors B while C is reserved.
                with LearningSession(root=tmp_path, backend=self) as other:
                    other._snapshot()
                    assert other.incumbent_by_context[ctx] == b
                    other.observe(replace(self.block, telemetry_ok=False))
                    assert self.live == a

        def restore(self, ref):
            super().restore(ref)
            self.live = ref

    backend = RacingBackend()
    with LearningSession(root=tmp_path, backend=backend, promotion=PairedPromotionService()) as s:
        s._snapshot()
        assert s._finish_trials([_cross(s, a, b)], 10**18)
        assert s._finish_trials([_cross(s, b, candidate)], 10**18) is None
        assert s.incumbent_by_context[ctx] == backend.live == a
        assert b not in backend.restored
        control = s._store.read_control()
        assert {q[1] for q in control.quarantine} == {b.schedule_digest, candidate.schedule_digest}
        assert not any(campaign.activation_reserved for campaign in control.campaigns)
        assert control.monitors[0].checkpoint_digest == a.schedule_digest
        assert control.monitors[0].status == "rollback"


def test_abandoned_reservation_recovery(tmp_path):
    ctx = c.digest_json("abandoned")
    a, b, fresh = (_reference(KEY, ctx, arm) for arm in "ABC")
    backend = FastBackend()
    with LearningSession(root=tmp_path, backend=backend, promotion=PairedPromotionService()) as s:
        s._snapshot()
        _cross(s, a, b)
        campaign = s._campaigns[b.schedule_digest]
        reserved = s._reserve_activation(campaign, a, 10**18)
        lease, = reserved.campaigns
        assert lease.reservation_owner and lease.reservation_expires_ns > time.time_ns()
        with LearningSession(root=tmp_path, backend=backend) as concurrent:
            concurrent._snapshot()
            assert concurrent._campaigns[b.schedule_digest].activation_reserved
        s._store.update_control(lambda ctl: replace(ctl, generation=ctl.generation + 1,
            campaigns=(replace(lease, reservation_expires_ns=1),)))
    with LearningSession(root=tmp_path, backend=backend, promotion=PairedPromotionService()) as s:
        s._snapshot()
        recovered, = s._store.read_control().campaigns
        assert not recovered.activation_reserved and recovered.reservation_owner is None
        assert backend.restored == [a]
        assert s._finish_trials([_cross(s, a, fresh)], 10**18)
        assert s.incumbent_by_context[ctx] == fresh and not s._store.read_control().quarantine


def test_legacy_quarantine_precedes_compile(tmp_path):
    config = TuneConfig(draft_ms=(0,))
    ctx = c.digest_json((KEY.digest, c.digest_json(repr(SPEC)), config.ctx, 1))
    legacy = _reference(KEY, ctx, (0, 1, config.baseline_kv_dtype, 1))
    with LearnStore.open(KEY, root=tmp_path) as store:
        store.fail_candidate(legacy, reason="TELEMETRY_FAILED")
    backend = FastBackend()
    with LearningSession(root=tmp_path, backend=backend, promotion=PairedPromotionService()) as s:
        assert s.tune(SPEC, config).cells[0].reasons == ("quarantined",)
        assert not backend.activations and "measure" not in backend.calls and "compile" not in backend.calls


@pytest.mark.parametrize("kl,expected", [(.009, "kv_kl_exceeded"), (.0005, "already_active")])
def test_active_schedule_tighter_kl(tmp_path, kl, expected):
    backend = Backend(kl_mbpb=kl)
    config = TuneConfig(draft_ms=(0,), kv_dtypes=("fp8",), allow_kv_quant=True, max_kl=.01)
    with LearningSession(root=tmp_path, backend=backend, promotion=Promotion()) as s:
        assert s.tune(SPEC, config).certified_gain
        candidate, checkpoint = backend.activations[0]
        cell, = s.tune(SPEC, replace(config, max_kl=.001)).cells
        assert cell.reasons == (expected,) and backend.calls.count("verify") == 2
        monitor, = s._store.read_control().monitors
        if kl > .001:
            assert cell.status == "rejected" and monitor.status == "rollback"
            assert backend.restored == [checkpoint] and s.incumbent_by_context[candidate.context_digest] == checkpoint
        else:
            assert monitor.max_kl == .001 and monitor.status == "active" and not backend.restored


def test_tighter_kl_survives_observation_in_secondary_context(tmp_path):
    backend = Backend(kl_mbpb=.0005)
    config = TuneConfig(draft_ms=(0,), kv_dtypes=("fp8",), allow_kv_quant=True, max_kl=.01)
    with LearningSession(root=tmp_path, backend=backend, promotion=Promotion()) as s:
        assert s.tune(SPEC, config).certified_gain
        first = backend.block
        assert s.tune(SPEC, replace(config, batch_sizes=(16,), tune_batch=True)).certified_gain
        assert s.tune(SPEC, replace(config, max_kl=.001)).cells[0].reasons == ("already_active",)
        assert s.observe(first).max_kl == .001
        bad = replace(first, proofs=(_proof(first.context_digest, kl_mbpb=.009),) * 4)
        assert s.observe(bad).status == "rollback"
        assert backend.restored == [backend.activations[0][1]]


def test_confirmation_watermark_survives_restart(tmp_path):
    backend = FastBackend()
    with LearningSession(root=tmp_path, backend=backend, promotion=PairedPromotionService()) as s:
        assert s.tune(SPEC, TuneConfig(draft_ms=(0,))).certified_gain
        seen = replace(backend.block, start_ns=(40000, 45000, 50000, 55000),
                       slot_ns=tuple(1000 if arm == "A" else 500 for arm in backend.block.order))
        assert s.observe(seen).status == "active"
        trigger = replace(seen, start_ns=(5000, 10000, 15000, 20000),
                          slot_ns=tuple(1000 if arm == "A" else 4000 for arm in seen.order))
        pending = s.observe(trigger)
        assert pending.trigger_end_ns == 20000 + trigger.slot_ns[-1] and pending.trigger_digest
    with LearningSession(root=tmp_path, backend=backend) as s:
        s._snapshot()
        for replay in (seen, trigger, replace(seen, start_ns=(0, 1000, 2000, 3000))):
            assert s.observe(replay) == pending
        assert s.observe(replace(seen, start_ns=(60000, 65000, 70000, 75000))).status == "active"
        assert not s._pending_confirm and not backend.restored


def test_legacy_pending_campaign_replaced(tmp_path):
    ctx = c.digest_json("legacy")
    a, b = (_reference(KEY, ctx, arm) for arm in "AB")
    with LearnStore.open(KEY, root=tmp_path) as store:
        index = store.reserve_comparison(ctx)
        old = Campaign(index, ctx, ctx, a.schedule_digest, b.schedule_digest, c.digest_json("old"),
                       .01, .25, 2, (0.,) * 4, "pending", (-.1,), (-.1,))
        wire = old.to_dict()
        for key in ("arm_timing_blocks", "baseline_log_us", "candidate_log_us"):
            del wire[key]
        legacy = Campaign.from_dict(wire)
        assert legacy.arm_times_us is None
        store.update_control(lambda ctl: replace(ctl, generation=ctl.generation + 1, campaigns=(legacy,)))
    with LearningSession(root=tmp_path, backend=FastBackend(), promotion=PairedPromotionService()) as s:
        s._snapshot()
        assert s._finish_trials([_cross(s, a, b)], 10**18)
        retired, winner = s._store.read_control().campaigns
        assert retired.status == "superseded" and retired.arm_times_us is None
        assert winner.comparison_index > index and winner.arm_times_us[0] == pytest.approx(100.)


def test_joint_l1d_and_device_tape_accounting():
    streams = (rep.EpochStream(128 << 10),) * 2
    price = rep.price_coupled_epoch(streams=streams, translation=replace(HIER, page_bytes=None))
    assert price.outer_alloc_bytes == 128 << 10 and price.memory_us > 0
    coop = replace(TAPE, control_carrier=c.ControlCarrier.COOP_TAPE)
    assert len(_solve(choices=(BASE, coop), max_coop_ctas=1)) == 1
    for candidate in (TAPE, CONST):
        plan = _solve(choices=(BASE, candidate), max_coop_ctas=1)[0].representation
        assert plan.selected_index == 1 and plan.peak_device_bytes == candidate.tape_bytes


def test_hip_grouped_manifest_inventory():
    assert rep.moe_group_workspace_bytes(512, 128) == 5696
    grouped = [q for q in _launches(512, 128) if q.grouped]
    assert {q.tile_hint for q in grouped} == {32}
    assert all(q.bm == 16 and q.workspace_bytes == 5696 for q in grouped)
    assert not any(q.grouped for q in _launches(512, 128, max_workspace_bytes=5695))
    assert not any(q.grouped for q in _launches(512, 129))
    with pytest.raises(ValueError):
        rep.moe_group_workspace_bytes(512, 129)
    with pytest.raises(ValueError, match="layout"):
        _launches(16, weight_layout="invalid")
    for layout in ("interleaved", "row_major", "packed"):
        for m, hint in ((16, 16), (17, 64)):
            assert rep.select_q4_launch(_launches(m, weight_layout=layout), uncertainty_us=1e6).tile_hint == hint


def test_cache_policy_requires_exposed_time_savings():
    h = replace(HIER, va_preserves_superpage=False, tlb_l1_entries=1 << 25,
                tlb_l2_entries=1 << 25, l2_bytes=32 << 20,
                stream_protection=(replace(STREAM, stride_bytes=4096, span_bytes=72 << 20, stream_bytes=72 << 20),))
    opts = dict(translation=h, working_set_bytes=8 << 20, min_margin_us=.1)
    q = hw.WorkloadQuery(M=64, N=8192, K=2304, allowed_dtypes=("fp32",))
    assert hw.solve_hardware_plan(B300, q, **opts, use_coupled_pricing=True) == hw.solve_hardware_plan(
        B300, q, **opts)
    exposed = hw.solve_hardware_plan(B300, replace(q, M=1), **opts, use_coupled_pricing=True)
    assert exposed.cache_policy == "stream_cs_nt" and dict(exposed.rationale)["coupled_savings_us"] > .1


def test_production_translation_after_admission(tmp_path, monkeypatch):
    class Live(PhysicalProvider):
        translations = 0
        def probe_translation(self, key_digest, *, deadline_ns, cache_only):
            assert not cache_only
            with LearnStore.open(self.identity().key, root=tmp_path, readonly=True) as store:
                assert store.read_physical().current.fit.channels
            self.translations += 1
            return replace(HIER, key_digest=key_digest)

    provider = Live()
    with LearningSession(root=tmp_path, backend=provider) as s:
        s._ensure_physical(time.monotonic_ns() + 10**9, cache_only=True)
        assert provider.translations == provider.probes == 0
        assert s.calibrate().channels and provider.translations == 1
        assert s.translation.key_digest == provider.identity().key.digest
    with LearningSession(root=tmp_path, backend=provider) as s:
        s._ensure_physical(time.monotonic_ns() + 10**9, cache_only=True)
        assert s.translation and provider.translations == provider.probes == 1
        monkeypatch.setattr(s, "_now", lambda: 10**20)
        s._expire()
        assert s._fit is None and s.translation is None and s._translation_generation is None


def test_optional_translation_fault_preserves_admission(tmp_path):
    class Fault(PhysicalProvider):
        def probe_translation(self, *args, **kwargs):
            raise RuntimeError("telemetry unavailable")
    with LearningSession(root=tmp_path, backend=Fault()) as s:
        assert s.calibrate().channels and s.translation is None
