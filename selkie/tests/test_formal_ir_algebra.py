"""Tests for Selkie's unifying formal IR algebras (pure CPU, zero SDK imports).

Covers:
1. L1 Fidelity-Indexed Stochastic Execution Algebra (quantale, DAG, speculation typing,
   context-cap-aware KKT ragged allocation, realized token-credit slack law).
2. L2 ResourceFabricGraph & polymatroid SharedBus water-filling (conservation, duty-cycle
   continuity, fail-closed capabilities, opaque renaming invariance across all 9 references).
3. L3 TimelineGraph, wave replay, exact 0/1 pin packing, spatial/temporal crossover, and
   read-only bridges to ExecutionPlan, FusedGraph, StaggerLoweringReport, and CostSurface.
4. All 5 live silicon sign inversions on opaque renamed tables ("chip_alpha".."chip_delta")
   and <= 6% zero-fit overlap MAPE against saved live receipts.
5. Static compile-time safety rejections (100% catch rate, 0 false positives) and zero
   chip/vendor/SDK literals across selkie/algebra/*.py.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import random
import re

import pytest

from selkie.algebra.fidelity import (
    BitPlaneRefineWitness,
    DEFAULT_APPROX_BUDGET_MBPB,
    Fidelity,
    RealizedCreditBudget,
    RngDomain,
    SlotSlice,
    StochasticNode,
    StochasticTransitionDAG,
    StreamSpec,
    check_coupled_verify_typing,
    check_reject_verify_typing,
    compose_sequential,
    effective_verify_fidelity,
    exhaustive_ragged_optimum,
    fidelity_rank,
    join_parallel,
    kkt_ragged_allocate,
)
from selkie.algebra.resource_fabric import (
    EngineNode,
    MemoryTier,
    ResourceFabricGraph,
    Scope,
    SharedBus,
)
from selkie.algebra.timeline import (
    PinItem,
    SyncEdge,
    TimelineGraph,
    TimelineNode,
    compare_split_vs_merged_cohorts,
    evaluate_timeline,
    lift_execution_plan,
    lift_fused_graph,
    lift_stagger_plan,
    price_partial_slot_inversion,
    solve_pin_packing,
    spatial_vs_temporal_crossover,
    synthesize_ring_strategy,
    synthesize_two_phase_pair,
)
from selkie.algebra.verify import (
    assert_formal_ir_valid,
    check_static_isolation_timeline,
    check_execution_plan_line_aliasing,
    check_pin_capacities,
    verify_formal_ir,
)
from selkie.contracts import VerificationError
from selkie.hw_knowledge import REFERENCE_HW_NAMES, reference_hw_knowledge
from selkie.ir import AccessMode
from selkie.lower.execution_plan import (
    BarrierKind,
    BufferBinding,
    BufferSlot,
    EpochStep,
    FillNode,
    KernelArtifactRef,
    LaunchNode,
    RCB_SIZE,
    StorageClass,
    build_execution_plan,
)
from selkie.lower.fusion import fuse_model
from selkie.lower.stagger import lower_stagger_plan
from selkie.models import llama3_8b
from selkie.speculate.types import CandidateTree, DecodeMode, SamplingConfig
from selkie.speculate.verifier import audit_losslessness_enumeration, verify_tree_exact
from selkie.target import load_hardware_profile

# Embedded anchors from verified solo live receipts:
# - apple10_barrier_bypass_receipt.json (h1_multi_queue, h4_ping_pong_none, h5_icb_and_ring)
# - out_stage5_autopsy_48l_v3/summary.json (48L cold-weight slots=16 vs slots=2)
# - selkie/tables/apple10_cpu_ane.json (fabric_gbs [493.7287, 252.3417] -> 637.8456 GB/s)
_H1_1Q_2CBS = (1.2466, 1.3090, 1.3154)
_H1_2Q = (1.2500, 1.3094, 1.3273)
_H1_2Q_DRAM = (0.2587, 1.3132, 1.3345)
_RING_BARRIER_US = 4.2410
_RING_SPIN_US = 0.8896
_CPU_ANE_DEMANDS = (493.72868104805116, 252.34173833040583)
_CPU_ANE_OBS_GBS = 637.8455525742245
_AUTOPSY_DELTAS_HW_MS = (
    13.852 - 13.445,   # 2k_m4 C_tilem_only - A_stock
    16.2279 - 15.9587, # 2k_m8 C_tilem_only - A_stock
    16.615 - 15.7949,  # 4k_m8 C_tilem_only - A_stock
)


def _opaque_fabrics() -> dict[str, ResourceFabricGraph]:
    """Build opaque renamed ResourceFabricGraphs with zero chip names passed downstream."""
    hw_alpha = reference_hw_knowledge("m5_ultra_80c")
    hw_beta = reference_hw_knowledge("b200_sm100")
    hw_gamma = reference_hw_knowledge("tpu_v6e_1")
    plat_alpha = load_hardware_profile("apple10_cpu_ane").knowledge
    hw_delta = replace(hw_alpha, sync=replace(hw_alpha.sync, supports_device_forward_progress=True))
    return {
        "chip_alpha": ResourceFabricGraph.from_hardware(
            hw_alpha, plat_alpha, label="chip_alpha",
            l1_write_visibility_scope=Scope.DEVICE,
            l1_read_invalidate_scope=Scope.DEVICE,
            supports_streaming_bypass=False,
            persisting_cap_bytes=0,
        ),
        "chip_beta": ResourceFabricGraph.from_hardware(
            hw_beta, label="chip_beta",
            l1_write_visibility_scope=Scope.DEVICE,
            l1_read_invalidate_scope=Scope.TG,
            supports_streaming_bypass=True,
            persisting_cap_bytes=hw_beta.memory.outer_cache().full_hit_bytes,
        ),
        "chip_gamma": ResourceFabricGraph.from_hardware(
            hw_gamma, label="chip_gamma",
            l1_write_visibility_scope=Scope.DEVICE,
            l1_read_invalidate_scope=Scope.TG,
            supports_streaming_bypass=True,
            persisting_cap_bytes=0,
        ),
        "chip_delta": ResourceFabricGraph.from_hardware(
            hw_delta, plat_alpha, label="chip_delta",
            l1_write_visibility_scope=Scope.DEVICE,
            l1_read_invalidate_scope=Scope.DEVICE,
            supports_streaming_bypass=False,
            persisting_cap_bytes=0,
        ),
    }


def _small_llama():
    return llama3_8b(layers=2, d_model=64, n_heads=2, head_dim=32, kv_heads=1,
                     ffn_dim=128, vocab=96, max_len=256)


# ---------------------------------------------------------------------------
# 1. L1 Fidelity Quantale, Stochastic DAG, Speculation Typing, KKT, Credit
# ---------------------------------------------------------------------------
def test_fidelity_quantale_ordering_and_composition():
    z = Fidelity.exact()
    p = Fidelity.distribution()
    a1 = Fidelity.approx(0.4, 0.1)
    a2 = Fidelity.approx(0.5, 0.2)
    a3 = Fidelity.approx(0.7, 0.3)
    bot = Fidelity.bottom("impossible")

    assert fidelity_rank(z) < fidelity_rank(p) < fidelity_rank(a1) < fidelity_rank(bot)
    assert join_parallel(z, p) == p
    j = join_parallel(a1, a2)
    assert j.kind == "A" and j.kl_mbpb == pytest.approx(0.9) and j.tv == pytest.approx(0.3)
    assert join_parallel(a1, a3).kind == "BOTTOM"
    assert join_parallel(a1, bot).kind == "BOTTOM"
    assert DEFAULT_APPROX_BUDGET_MBPB == 1.0

    # Sequential A;A without certified sensitivity MUST collapse to BOTTOM.
    assert compose_sequential(a1, a2).kind == "BOTTOM"
    assert compose_sequential(a1, a2).reason == "uncertified_approx_composition"
    # Certified sensitivity propagates KL and TV safely or collapses when >= 1.0.
    ok = compose_sequential(a1, a2, sensitivity_l=1.0)
    assert ok.kind == "A" and ok.kl_mbpb == pytest.approx(0.9)
    assert compose_sequential(a1, a2, sensitivity_l=2.0).kind == "BOTTOM"
    joint = Fidelity.approx(0.55, 0.05)
    assert compose_sequential(a1, a3, joint_override=joint) == joint


def test_stochastic_dag_ordering_dedup_and_errors():
    a = StochasticNode("a", fidelity=Fidelity.approx(0.3, 0.05))
    b = StochasticNode("b", parents=("a",), fidelity=Fidelity.exact())
    c = StochasticNode("c", parents=("a",), fidelity=Fidelity.exact())
    d = StochasticNode("d", parents=("b", "c"), fidelity=Fidelity.exact())
    dag = StochasticTransitionDAG((d, c, b, a))
    order = [n.node_id for n in dag.topological_order()]
    assert order.index("a") < order.index("b") < order.index("d")
    assert order.index("a") < order.index("c") < order.index("d")
    # Shared ancestor 'a' counted once across fork/join (0.3, not 0.6).
    agg = dag.aggregate_fidelity()
    assert agg.kind == "A" and agg.kl_mbpb == pytest.approx(0.3)

    with pytest.raises(ValueError, match="duplicate"):
        StochasticTransitionDAG((a, a))
    with pytest.raises(ValueError, match="unknown parent"):
        StochasticTransitionDAG((b,))
    x = StochasticNode("x", parents=("y",))
    y = StochasticNode("y", parents=("x",))
    with pytest.raises(ValueError):
        StochasticTransitionDAG((x, y))


def test_speculation_typing_and_verifier_bridge():
    audit = audit_losslessness_enumeration()
    assert audit["passed"] and audit["max_mass_error"] < 1e-12 and audit["max_kl_mbpb"] <= 1e-12

    draft_rej = StochasticNode(
        "d", rng_domain=RngDomain("draft_rng", "independent_prng"),
        has_rollback=True, rollback_kind="shadow_copy", is_draft_only=True,
        state_writes=(SlotSlice(0, "episode_rw", 0, 16),),
    )
    target_rej = StochasticNode(
        "t", rng_domain=RngDomain("target_rng", "independent_prng"),
        verify_mode="rejection", ancestor_mask=frozenset({0}), row_coupling_axes=frozenset({0}),
    )
    assert check_reject_verify_typing(draft_rej, target_rej) == ()
    assert effective_verify_fidelity(draft_rej, target_rej, "rejection").kind == "P"

    bad_rng = replace(draft_rej, rng_domain=RngDomain("target_rng", "independent_prng"))
    assert "rng_lineage_conflict" in check_reject_verify_typing(bad_rng, target_rej)
    bad_meas = replace(draft_rej, offer_measurable_pre_draw=False)
    assert "offer_not_measurable_pre_draw" in check_reject_verify_typing(bad_meas, target_rej)
    bad_rb = replace(draft_rej, has_rollback=False, rollback_kind="none")
    assert "draft_rollback_required" in check_reject_verify_typing(bad_rb, target_rej)
    bad_joint = replace(draft_rej, fidelity=Fidelity.approx(0.6))
    bad_tgt = replace(target_rej, fidelity=Fidelity.approx(0.6))
    assert "joint_approx_budget_exceeded" in check_reject_verify_typing(bad_joint, bad_tgt)

    gumbel = RngDomain("shared_g", "gumbel_field", "episode")
    draft_c = StochasticNode("dc", rng_domain=gumbel, has_rollback=True,
                             rollback_kind="shadow_copy", is_draft_only=True)
    target_c = StochasticNode("tc", rng_domain=gumbel, verify_mode="coupled", full_vocab_argmax=True)
    assert check_coupled_verify_typing(draft_c, target_c) == ()
    assert effective_verify_fidelity(draft_c, target_c, "coupled").kind == "P"
    assert "gumbel_field_mismatch" in check_coupled_verify_typing(
        replace(draft_c, rng_domain=RngDomain("other", "gumbel_field")), target_c)
    assert "full_vocab_argmax_required" in check_coupled_verify_typing(
        draft_c, replace(target_c, full_vocab_argmax=False))
    assert effective_verify_fidelity(draft_c, replace(target_c, verify_mode="greedy"), "greedy").kind == "Z"

    tree = CandidateTree((0,), (-1,), {}, 1, "root", 1.0)
    for mode in DecodeMode:
        dec = verify_tree_exact(tree, [[0.0, 8.0]], SamplingConfig(mode), 0, random.Random(7))
        assert dec.path_nodes == (0,) and dec.bonus == 1


def test_kkt_ragged_allocation_context_cap_and_exhaustive_parity():
    # Context-cap regression: stream 'a' sits at 32767/32768 so it can only keep 1 root.
    streams = (
        StreamSpec("a", (0.99, 0.99), max_m=4, ctx_len=32767, max_ctx_cap=32768),
        StreamSpec("b", (0.50, 0.50), max_m=4, ctx_len=1, max_ctx_cap=32768),
    )
    plans = {p.cap_m: p for p in kkt_ragged_allocate(streams, row_budget=3, allowed_caps=(1, 4))}
    assert plans[4].widths == (1, 2)

    rng = random.Random(42)
    for _ in range(50):
        k = rng.randint(1, 4)
        ss = tuple(
            StreamSpec(
                f"s{i}",
                tuple(round(rng.uniform(0.0, 1.0), 3) for _ in range(rng.randint(0, 4))),
                max_m=rng.randint(1, 4),
                ctx_len=rng.randint(0, 5),
                max_ctx_cap=rng.randint(6, 9),
                draft_ms_per_token=round(rng.uniform(0.0, 0.5), 2),
            )
            for i in range(k)
        )
        budget = rng.randint(k, k + 4)
        cap = rng.choice((1, 2, 3, 4))
        got = kkt_ragged_allocate(ss, budget, allowed_caps=(cap,))[0]
        ref = exhaustive_ragged_optimum(ss, budget, cap)
        assert got.expected_gain == pytest.approx(ref.expected_gain, abs=1e-12)
        assert sum(got.widths) <= budget


def test_realized_credit_budget_preemption_and_expected_rejection():
    # Carbon counterexample #5: c=1, r=0.05 -> 20 ms budget, step=17.5, self=8.9, jitter=2.0 -> miss!
    preempted = RealizedCreditBudget(
        "s0", committed_tokens=1, expected_accept_len=5.2, rate_tok_per_ms=0.05,
        elapsed_ms=0.0, step_ms=17.5, min_self_step_ms=8.9, switch_ms=0.0,
        jitter_guard_ms=2.0, stream_in_step=False, funding_uses_expected=False,
    )
    assert preempted.slack_ms() == pytest.approx(20.0 - 17.5 - 8.9 - 2.0)
    assert preempted.diagnostic_expected_slack_ms() > 0.0
    assert preempted.violations() == ("negative_realized_credit_slack",)

    expected_funded = replace(preempted, committed_tokens=4, funding_uses_expected=True)
    assert expected_funded.slack_ms() > 0.0
    assert expected_funded.violations() == ("expected_credit_hard_deadline",)

    ok = RealizedCreditBudget(
        "s1", committed_tokens=2, expected_accept_len=5.2, rate_tok_per_ms=0.05,
        elapsed_ms=0.0, step_ms=17.5, min_self_step_ms=8.9, switch_ms=0.0,
        jitter_guard_ms=2.0, stream_in_step=False, funding_uses_expected=False,
    )
    assert ok.slack_ms() == pytest.approx(40.0 - 17.5 - 8.9 - 2.0)
    assert ok.violations() == ()


# ---------------------------------------------------------------------------
# 2. L2 ResourceFabricGraph, SharedBus Polymatroid, Opaque Renaming
# ---------------------------------------------------------------------------
def test_shared_bus_conservation_duty_continuity_and_asymmetric_retention():
    bus = SharedBus("main", cap_gbs=1228.0, joint_eff=0.855, marginal_conc_kappa=0.5711,
                    bw_concurrency_cap=1.0)
    eff, rates = bus.water_fill(_CPU_ANE_DEMANDS, engine_caps_gbs=_CPU_ANE_DEMANDS)
    combined = sum(rates)
    assert abs(combined - _CPU_ANE_OBS_GBS) / _CPU_ANE_OBS_GBS < 0.0001
    assert eff == pytest.approx(combined / sum(_CPU_ANE_DEMANDS), rel=1e-12)

    # Low-duty compute-bound kernels experience negligible collision (zero 1.273x bogus stretch).
    low_eff, low_rates = bus.water_fill((50.0, 50.0), engine_caps_gbs=(840.0, 840.0))
    assert low_eff >= 0.995 and sum(low_rates) == pytest.approx(100.0 * low_eff, rel=1e-12)

    # Asymmetric retention saturates highest-retention demand first.
    _, asym = bus.water_fill((600.0, 600.0), retentions=(1.0, 0.5))
    assert asym[0] > asym[1]
    assert sum(asym) == pytest.approx(bus.subset_cap((600.0, 600.0)), rel=1e-9)

    # Continuity sweep across saturation boundary (zero cliff).
    prev = None
    for d in (400.0, 600.0, 839.0, 840.0, 841.0, 1000.0):
        _, rs = bus.water_fill((d, 500.0), engine_caps_gbs=(840.0, 840.0))
        cur = sum(rs)
        if prev is not None:
            assert abs(cur - prev) < 250.0
        prev = cur


def test_from_hardware_fail_closed_and_opaque_renaming_invariance():
    hw = reference_hw_knowledge("m5_ultra_80c")
    plat = load_hardware_profile("apple10_cpu_ane").knowledge
    fab = ResourceFabricGraph.from_hardware(hw, plat, label="opaque_x")
    assert fab.label == "opaque_x"
    assert not hasattr(fab, "platform_id") and not hasattr(fab, "bindings")
    # Fail-closed defaults when capabilities are omitted.
    assert fab.outer_cache_tier().supports_streaming_bypass is False
    assert fab.outer_cache_tier().persisting_cap_bytes == 0
    assert fab.engine("gpu").forward_progress_scope is Scope.NONE
    assert fab.engine("gpu").barrier_isolation_scope is Scope.CB
    # Queue-scope fallback when concurrent epochs exist without multi-CB isolation.
    queue_hw = replace(hw, sync=replace(hw.sync, has_multi_cb_barrier_isolation=False,
                                        has_concurrent_epochs=True))
    assert ResourceFabricGraph.from_hardware(queue_hw).engine("gpu").barrier_isolation_scope is Scope.QUEUE

    for i, name in enumerate(REFERENCE_HW_NAMES):
        ref_hw = reference_hw_knowledge(name)
        f1 = ResourceFabricGraph.from_hardware(ref_hw, label=f"orig_{name}")
        f2 = ResourceFabricGraph.from_hardware(ref_hw, label=f"anon_{i}")
        assert f1.bus.water_fill((300.0, 400.0)) == f2.bus.water_fill((300.0, 400.0))
        assert synthesize_ring_strategy(f1, barrier_step_us=_RING_BARRIER_US, ring_step_us=_RING_SPIN_US) == (
            synthesize_ring_strategy(f2, barrier_step_us=_RING_BARRIER_US, ring_step_us=_RING_SPIN_US)
        )
        assert synthesize_two_phase_pair(
            f1, visits=2, phase_a_us=5.0, phase_b_us=2.0,
            bytes_a_shared=1 << 20, bytes_b_shared=1 << 20,
        ) == synthesize_two_phase_pair(
            f2, visits=2, phase_a_us=5.0, phase_b_us=2.0,
            bytes_a_shared=1 << 20, bytes_b_shared=1 << 20,
        )

    items = (PinItem("a", 6, 7.0), PinItem("b", 5, 5.0), PinItem("c", 5, 5.0))
    allocation = solve_pin_packing(items, 10)
    assert allocation.pinned_ids == ("b", "c")
    assert allocation.pinned_bytes == 10
    assert allocation.net_benefit == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# 3. L3 Timeline, Wave Replay, Exact 0/1 Packing, Crossover & Bridges
# ---------------------------------------------------------------------------
def test_evaluate_timeline_unequal_saturated_transfers_finish_in_11ms():
    # Bus cap = 100 GB/s, kappa = 0 -> strictly serialized total capacity.
    # 10 ms transfer = 1.0 GB; 1 ms transfer = 0.1 GB -> total 1.1 GB / 100 GB/s = 11.0 ms.
    tier = MemoryTier("main", 0, "main", "device_main", 1 << 30, 1 << 30, 100.0, 100.0, 100.0)
    eng = EngineNode("eng", "gpu", 1, 1, False, Scope.CB, Scope.DEVICE, peak_read_gbs=100.0)
    bus = SharedBus("bus", cap_gbs=100.0, marginal_conc_kappa=0.0, bw_concurrency_cap=1.0)
    fab = ResourceFabricGraph("unequal_bus", (tier,), (eng,), bus)
    tl = TimelineGraph((
        TimelineNode("t10", 0, "eng", "lane_0", "q0", "cb0", 0, dram_bytes=1_000_000_000),
        TimelineNode("t1", 0, "eng", "lane_1", "q0", "cb1", 0, dram_bytes=100_000_000),
    ))
    rep = evaluate_timeline(tl, fab)
    assert rep.makespan_us == pytest.approx(11_000.0, rel=1e-4)


def test_synthesize_two_phase_pair_wave_replay_exact():
    fabs = _opaque_fabrics()
    alpha = fabs["chip_alpha"]
    # 2 visits, A=3 us, G=1 us, zero bytes/barriers/handoff:
    # ping_pong: A0(3), G0||A1(3), G1||A0(3), G0||A1(3), G1(1) -> 13 us
    # batch_seq overlap: 2 * (max(3,3) + max(1,1)) -> 8 us
    # batch_seq serial: 2 * (3+3 + 1+1) -> 16 us
    ov = synthesize_two_phase_pair(
        alpha, visits=2, phase_a_us=3.0, phase_b_us=1.0,
        bytes_a_shared=0, bytes_b_shared=0, barriers_per_phase=0, like_phases_overlap=True,
    )
    assert ov.ping_pong_ms == pytest.approx(0.013, abs=1e-9)
    assert ov.batch_seq_ms == pytest.approx(0.008, abs=1e-9)
    ser = synthesize_two_phase_pair(
        alpha, visits=2, phase_a_us=3.0, phase_b_us=1.0,
        bytes_a_shared=0, bytes_b_shared=0, barriers_per_phase=0, like_phases_overlap=False,
    )
    assert ser.batch_seq_ms == pytest.approx(0.016, abs=1e-9)
    assert ser.ping_pong_ms == pytest.approx(0.013, abs=1e-9)


def test_spatial_vs_temporal_crossover_and_exact_pin_dp():
    win = spatial_vs_temporal_crossover(0.9, 0.8, 1000.0, 40.0, 10.0, chunk_work_us=200.0, slack_us=200.0)
    assert win["spatial_wins"] is True and win["chunks"] == 4
    lose_chunk = spatial_vs_temporal_crossover(0.9, 0.15, 1000.0, 40.0, 10.0, chunk_work_us=200.0, slack_us=200.0)
    assert lose_chunk["chunks"] == 0 and lose_chunk["spatial_wins"] is False
    lose_slack = spatial_vs_temporal_crossover(0.8, 0.8, 1000.0, 40.0, 10.0, slack_us=100.0)
    assert lose_slack["feasible"] is False and lose_slack["spatial_wins"] is False

    # Density greedy chooses (6,7) = 7; exact 0/1 DP MUST choose (5,5)+(5,5) = 10.
    plan = solve_pin_packing((PinItem("a", 6, 7.0), PinItem("b", 5, 5.0), PinItem("c", 5, 5.0)), 10)
    assert plan.pinned_bytes == 10 and plan.net_benefit == pytest.approx(10.0)
    assert set(plan.pinned_ids) == {"b", "c"}

    # Self-thrash eviction avoidance: 95.5 / 96 MiB pin triggers huge eviction tax.
    cap = 96 << 20
    big_items = (
        PinItem("small", 16 << 20, 32.0),
        PinItem("huge", int(95.5 * (1 << 20)), 100.0),
    )
    safe = solve_pin_packing(
        big_items, cap,
        victim_eviction_fn=lambda rem: 150.0 if rem < (40 << 20) else 0.0,
    )
    assert safe.pinned_ids == ("small",) and safe.net_benefit == pytest.approx(32.0)


def test_read_only_bridges_execution_fused_stagger_and_cohorts():
    # 1. ExecutionPlan bridge (concurrent siblings + blit + PDL)
    slots = (
        BufferSlot(0, "rcb", StorageClass.CTRL_IO, RCB_SIZE),
        BufferSlot(1, "out", StorageClass.CTRL_IO, 256),
        BufferSlot(2, "buf", StorageClass.EPISODE_RW, 512),
    )
    kernels = (KernelArtifactRef("k", "k", "k"),)
    epochs = (
        EpochStep(0, False, BarrierKind.NONE, (), (FillNode("f0", 2, 0, 512, 0),)),
        EpochStep(1, True, BarrierKind.BLIT_TO_DISPATCH, (2,), (
            LaunchNode("l0", "k", (1, 1, 1), (1, 1, 1), 0,
                       (BufferBinding(0, 2, 0, AccessMode.WRITE, 128),)),
            LaunchNode("l1", "k", (2, 1, 1), (1, 1, 1), 0,
                       (BufferBinding(0, 2, 256, AccessMode.WRITE, 128),)),
        )),
        EpochStep(2, False, BarrierKind.DEVICE_RAW, (2,), (
            LaunchNode("publish", "k", (1, 1, 1), (1, 1, 1), 0,
                       (BufferBinding(0, 2, 0, AccessMode.WRITE, 128),), pdl_overlap=True),
        )),
        EpochStep(3, False, BarrierKind.PDL_OVERLAP, (2,), (
            LaunchNode("l2", "k", (1, 1, 1), (1, 1, 1), 0,
                       (BufferBinding(0, 2, 0, AccessMode.READ, 128),
                        BufferBinding(1, 1, 0, AccessMode.WRITE, 128)), pdl_overlap=True),
        )),
    )
    ep = build_execution_plan(1, slots, epochs, kernels, rcb_slot=0, out_slot=1, auto_barriers=False)
    ep_tl = lift_execution_plan(ep)
    assert any(n.is_blit for n in ep_tl.nodes)
    assert any(e.kind == "blit_to_dispatch" for e in ep_tl.edges)
    assert any(e.kind == "pdl" for e in ep_tl.edges)

    # 2. FusedGraph bridge
    spec = _small_llama()
    fg = fuse_model(spec)
    fg_tl = lift_fused_graph(fg)
    assert len(fg_tl.nodes) == len(fg.ops) and fg_tl.topological_order()

    # 3. StaggerLoweringReport bridge
    hw = reference_hw_knowledge("m5_ultra_80c")
    st = lower_stagger_plan(spec, hw, B=4, M=1, ctx=128)
    st_tl = lift_stagger_plan(st, hw)
    assert st_tl.topological_order() and len(st_tl.nodes) >= len(st.plan.stages)

    # 4. compare_split_vs_merged_cohorts with deterministic fake estimator (no magic constants)
    def fake_estimate_merged_wins(_model, batch, verify_m, _ctx):
        key = type("Key", (), {"batch_size": batch, "verify_m": verify_m})()
        if batch == 4:
            return 15.0, 14.5, 560.0, 0.56, key
        return 17.0, 16.5, 700.0, 0.70, key

    def fake_estimate_split_wins(_model, batch, verify_m, _ctx):
        key = type("Key", (), {"batch_size": batch, "verify_m": verify_m})()
        if batch == 4:
            return 10.0, 9.5, 200.0, 0.20, key
        return 17.0, 16.5, 700.0, 0.70, key

    fab = _opaque_fabrics()["chip_alpha"]
    cmp_m = compare_split_vs_merged_cohorts(fake_estimate_merged_wins, "m", split_b=4, verify_m=1, ctx_len=128, fabric=fab)
    assert cmp_m["winner"] == "merged" and cmp_m["merged_ms"] < cmp_m["split_ms"]
    cmp_s = compare_split_vs_merged_cohorts(fake_estimate_split_wins, "m", split_b=4, verify_m=1, ctx_len=128, fabric=fab)
    assert cmp_s["winner"] == "split" and cmp_s["split_ms"] < cmp_s["merged_ms"]


# ---------------------------------------------------------------------------
# 4. Five Live Silicon Sign Inversions & <= 6% Zero-Fit Overlap MAPE
# ---------------------------------------------------------------------------
def test_five_live_silicon_sign_inversions_and_overlap_mape():
    fabs = _opaque_fabrics()
    alpha, beta, gamma, delta = fabs["chip_alpha"], fabs["chip_beta"], fabs["chip_gamma"], fabs["chip_delta"]

    # Inversion 1: 1L Hot-SLC vs 48L Cold-Weight Tile-M (slots=16 vs slots=2)
    p16, p2 = int(1.57 * (1 << 20)), int(0.196 * (1 << 20))
    one_l_16 = price_partial_slot_inversion(alpha, partials_per_layer_bytes=p16, layers=1,
                                            kv_bytes=2 << 20, external_pressure_bytes=0,
                                            isolated_kv_saving_us_per_layer=2.5)
    one_l_2 = price_partial_slot_inversion(alpha, partials_per_layer_bytes=p2, layers=1,
                                           kv_bytes=2 << 20, external_pressure_bytes=0,
                                           isolated_kv_saving_us_per_layer=0.0)
    full_16 = price_partial_slot_inversion(alpha, partials_per_layer_bytes=p16, layers=40,
                                           kv_bytes=80 << 20, external_pressure_bytes=128 << 20,
                                           isolated_kv_saving_us_per_layer=2.5)
    full_2 = price_partial_slot_inversion(alpha, partials_per_layer_bytes=p2, layers=40,
                                          kv_bytes=80 << 20, external_pressure_bytes=128 << 20,
                                          isolated_kv_saving_us_per_layer=0.0)
    assert one_l_16["net_delta_us"] < one_l_2["net_delta_us"]
    assert full_16["net_delta_us"] > full_2["net_delta_us"]
    assert all(d > 0 for d in _AUTOPSY_DELTAS_HW_MS)

    # Inversion 2. With free handoff, both schedules tie while the two
    # sibling reads fit inside the compute window on one physical engine.
    shared_pair = synthesize_two_phase_pair(
        alpha, visits=40, phase_a_us=30.0, phase_b_us=90.0,
        bytes_a_shared=4 << 20, bytes_b_shared=20 << 20, like_phases_overlap=True,
    )
    assert shared_pair.selected_mode == "batch_seq"
    assert shared_pair.batch_seq_ms < shared_pair.ping_pong_ms
    assert shared_pair.batch_seq_ms == pytest.approx(shared_pair.sibling_cb_ms)
    # Shorten the compute window until the duplicate fetch becomes visible.
    bandwidth_limited = synthesize_two_phase_pair(
        alpha, visits=40, phase_a_us=30.0, phase_b_us=30.0,
        bytes_a_shared=4 << 20, bytes_b_shared=20 << 20, like_phases_overlap=True,
    )
    assert bandwidth_limited.batch_seq_ms < bandwidth_limited.sibling_cb_ms
    assert bandwidth_limited.selected_mode == "batch_seq"
    disjoint_pair = synthesize_two_phase_pair(
        alpha, visits=40, phase_a_us=30.0, phase_b_us=30.0,
        bytes_a_shared=0, bytes_b_shared=0, bytes_a_private=4 << 20, bytes_b_private=4 << 20,
        barriers_per_phase=1,
    )
    assert disjoint_pair.batch_seq_ms == pytest.approx(disjoint_pair.sibling_cb_ms)
    assert disjoint_pair.sibling_cb_ms < disjoint_pair.serial_ms
    assert disjoint_pair.selected_mode == "batch_seq"

    # Inversion 3: GPU M=1 || Dual-ANE sp=512 (super-additive) vs GPU MoE || ANE sp=32 / CPU 24c
    eff_light, _ = alpha.bus.water_fill((420.0, 68.4), engine_caps_gbs=(alpha.bus.cap_gbs, 252.34))
    assert (1.0 / eff_light) <= 1.07
    eff_sp32, _ = alpha.bus.water_fill((1109.0, 293.0), engine_caps_gbs=(alpha.bus.cap_gbs, 310.9))
    assert (1.0 / eff_sp32) >= 1.25
    eff_cpu, _ = alpha.bus.water_fill((1109.0, 387.0), engine_caps_gbs=(alpha.bus.cap_gbs, 493.7))
    assert (1.0 / eff_cpu) >= 1.30

    # Inversion 4: beta (L2 persisting) & gamma (VMEM) pinning vs alpha two-cut ceiling & delta ring
    items = (
        PinItem("loop_o_proj", int(42.5e6), 42.5, pool_id=alpha.outer_cache_tier().pool_id),
        PinItem("loop_proj6", int(53.0e6), 53.0, pool_id=alpha.outer_cache_tier().pool_id),
        PinItem("loop_rest", int(160.0e6), 160.0, pool_id=alpha.outer_cache_tier().pool_id),
    )
    beta_pool = beta.outer_cache_tier().pool_id
    gamma_pool = gamma.scratchpad_tier().pool_id
    beta_plan = solve_pin_packing(tuple(replace(x, pool_id=beta_pool) for x in items),
                                  beta.controllable_pin_capacity(beta_pool), pool_id=beta_pool, visits=3)
    gamma_plan = solve_pin_packing(tuple(replace(x, pool_id=gamma_pool) for x in items),
                                   gamma.controllable_pin_capacity(gamma_pool), pool_id=gamma_pool, visits=3)
    assert beta_plan.avoided_miss_bytes >= int(190e6)
    assert gamma_plan.avoided_miss_bytes >= int(84e6)
    assert alpha.outer_cache_tier().supports_streaming_bypass is False
    assert alpha.outer_cache_tier().persisting_cap_bytes == 0
    two_cut_alpha = 2 * alpha.outer_cache_tier().full_hit_bytes
    assert 1.07 <= 3.75e9 / (3.75e9 - two_cut_alpha) <= 1.085
    assert synthesize_ring_strategy(alpha, barrier_step_us=_RING_BARRIER_US, ring_step_us=_RING_SPIN_US) == (
        "barrier", _RING_BARRIER_US)
    ring_mode, ring_us = synthesize_ring_strategy(delta, barrier_step_us=_RING_BARRIER_US, ring_step_us=_RING_SPIN_US)
    assert ring_mode == "persistent_ring" and _RING_BARRIER_US / ring_us > 4.7

    # Zero-fit overlap MAPE <= 6.0% across h1_1q_2cbs, h1_2q, h1_2q_dram, and cpu_ane fabric_gbs.
    errors = []
    for (solo_a, solo_b, obs), queue_b in (
        (_H1_1Q_2CBS, "q0"),
        (_H1_2Q, "q1"),
        (_H1_2Q_DRAM, "q1"),
    ):
        tl = TimelineGraph((
            TimelineNode("a", 0, "gpu", "lane_0", "q0", "cb0", 0, solo_compute_us=solo_a * 1000.0),
            TimelineNode("b", 0, "gpu", "lane_1", queue_b, "cb1", 0, solo_compute_us=solo_b * 1000.0),
        ))
        pred_ms = evaluate_timeline(tl, alpha).makespan_us / 1000.0
        errors.append(abs(pred_ms - obs) / obs * 100.0)
    _, rates = alpha.bus.water_fill(_CPU_ANE_DEMANDS, engine_caps_gbs=_CPU_ANE_DEMANDS)
    errors.append(abs(sum(rates) - _CPU_ANE_OBS_GBS) / _CPU_ANE_OBS_GBS * 100.0)
    assert sum(errors) / len(errors) <= 6.0


# ---------------------------------------------------------------------------
# 5. Complete Static Safety Rejections & Zero Forbidden Literals
# ---------------------------------------------------------------------------
def test_static_safety_rejections_and_zero_false_positives():
    fabs = _opaque_fabrics()
    alpha, beta, delta = fabs["chip_alpha"], fabs["chip_beta"], fabs["chip_delta"]
    s_noncoh = SlotSlice(1, "episode_rw", 0, 64, "noncoherent_l1")
    s_coh = SlotSlice(1, "episode_rw", 0, 64, "coherent_device")

    # Sticky cross-round / blit noncoh_read without L1 invalidate on alpha -> reject.
    w = TimelineNode("w", 0, "gpu", "l0", "q0", "cb0", 0, write_slices=(s_noncoh,), is_blit=True)
    r_bad = TimelineNode("r", 1, "gpu", "l0", "q0", "cb0", 1, round_id=1,
                         slot_slices=(replace(s_noncoh, offset=64),))
    tl_bad = TimelineGraph((w, r_bad), (SyncEdge("w", "r", Scope.CB, "blit_to_dispatch"),))
    assert "noncoh_read_without_l1_invalidate" in verify_formal_ir(None, alpha, tl_bad).codes
    # Coherent read after write-through noncoh_write passes on alpha (l1_write_visibility_scope=DEVICE).
    r_coh = replace(r_bad, slot_slices=(replace(s_coh, offset=64),))
    assert assert_formal_ir_valid(None, alpha, TimelineGraph((w, r_coh), (SyncEdge("w", "r", Scope.CB),))).ok
    # Noncoherent read after TG barrier passes on beta (l1_read_invalidate_scope=TG).
    assert assert_formal_ir_valid(None, beta, tl_bad).ok
    # Write-back L1 (l1_write_visibility_scope=TG) without TG edge rejects coherent read.
    wb_tier = replace(alpha.outer_cache_tier(), l1_write_visibility_scope=Scope.TG)
    wb_fab = replace(alpha, tiers=tuple(wb_tier if t is alpha.outer_cache_tier() else t for t in alpha.tiers))
    tl_wb = TimelineGraph((w, r_coh), (SyncEdge("w", "r", Scope.THREAD),))
    assert "noncoh_write_without_visibility" in verify_formal_ir(None, wb_fab, tl_wb).codes

    # 128B false sharing on TimelineGraph & ExecutionPlan.
    t_fs = TimelineGraph((
        TimelineNode("a", 0, "gpu", "l0", "q0", "cb0", 0,
                     write_slices=(SlotSlice(0, "episode_rw", 0, 4),), is_concurrent_epoch=True),
        TimelineNode("b", 0, "gpu", "l1", "q0", "cb0", 0,
                     write_slices=(SlotSlice(0, "episode_rw", 64, 4),), is_concurrent_epoch=True),
    ))
    assert "cache_line_false_sharing" in verify_formal_ir(None, beta, t_fs).codes
    t_atom = TimelineGraph(tuple(replace(n, is_atomic=True) for n in t_fs.nodes))
    assert assert_formal_ir_valid(None, beta, t_atom).ok

    slots = (BufferSlot(0, "out", StorageClass.CTRL_IO, 256), BufferSlot(1, "s", StorageClass.EPISODE_RW, 256))
    k = (KernelArtifactRef("k", "k", "k"),)
    def _mk_ep(off_b, access=AccessMode.WRITE):
        return build_execution_plan(
            1, slots, (EpochStep(0, True, BarrierKind.NONE, (), (
                LaunchNode("la", "k", (1, 1, 1), (1, 1, 1), 0, (BufferBinding(0, 1, 0, access, 4),)),
                LaunchNode("lb", "k", (1, 1, 1), (1, 1, 1), 0, (BufferBinding(0, 1, off_b, access, 4),)),
            )),), k, rcb_slot=0, out_slot=0, auto_barriers=False,
        )
    assert "cache_line_false_sharing" in [v.code for v in check_execution_plan_line_aliasing(_mk_ep(124))]
    assert not check_execution_plan_line_aliasing(_mk_ep(124), cache_line_bytes=64)
    assert not check_execution_plan_line_aliasing(_mk_ep(4, AccessMode.ATOMIC_ADD))

    # Forward-progress gate.
    spin = TimelineGraph((TimelineNode("ring", 0, "gpu", "l0", "q0", "cb0", 0, is_spin_pool=True),))
    assert "spin_pool_without_forward_progress" in verify_formal_ir(None, alpha, spin).codes
    assert assert_formal_ir_valid(None, delta, spin).ok

    # Unverified A-fidelity KV commit vs draft rollback vs Z/P repair vs nested bit-plane.
    bad_kv = StochasticNode("e8", fidelity=Fidelity.approx(0.3), state_writes=(s_coh,))
    with pytest.raises(VerificationError, match="unverified_approx_kv_commit"):
        assert_formal_ir_valid(StochasticTransitionDAG((bad_kv,)), alpha, None)
    draft_ok = replace(bad_kv, is_draft_only=True, has_rollback=True, rollback_kind="shadow_copy")
    assert assert_formal_ir_valid(StochasticTransitionDAG((draft_ok,)), alpha, None).ok
    repair_ok = StochasticNode("rep", parents=("e8",), fidelity=Fidelity.exact(), state_writes=(s_coh,))
    assert assert_formal_ir_valid(StochasticTransitionDAG((bad_kv, repair_ok)), alpha, None).ok
    bp = BitPlaneRefineWitness(s_coh.slot_id, 99, "nested_lattice", True, True)
    bp_ok = StochasticNode("bp", parents=("e8",), fidelity=Fidelity.exact(),
                           state_reads=(s_coh, SlotSlice(99, "scratch_temp")), state_writes=(s_coh,),
                           bit_plane_witness=bp)
    assert assert_formal_ir_valid(StochasticTransitionDAG((bad_kv, bp_ok)), alpha, None).ok

    # Pass-3 loop skip & non-idempotent cursor rollback.
    skip_bad = StochasticNode("p3", is_loop_skip=True, kv_reconstructed=False)
    assert "loop_skip_without_kv_reconstruction" in verify_formal_ir(
        StochasticTransitionDAG((skip_bad,)), alpha, None).codes
    assert assert_formal_ir_valid(
        StochasticTransitionDAG((replace(skip_bad, kv_reconstructed=True),)), alpha, None).ok
    nonidem_bad = StochasticNode("ni", is_draft_only=True, has_rollback=True,
                                 rollback_kind="cursor_only", is_non_idempotent_state=True,
                                 state_writes=(s_coh,))
    assert "non_idempotent_cursor_rollback" in verify_formal_ir(
        StochasticTransitionDAG((nonidem_bad,)), alpha, None).codes
    assert assert_formal_ir_valid(
        StochasticTransitionDAG((replace(nonidem_bad, rollback_kind="shadow_copy"),)), alpha, None).ok

    # PrefixInv rejected across ALL 3 verify modes (+ uncoupled rejection specific code).
    for mode in ("greedy", "coupled", "rejection"):
        bad_p = StochasticNode("vp", verify_mode=mode, row_coupling_axes=frozenset({2}),
                               ancestor_mask=frozenset({0}))
        codes = verify_formal_ir(StochasticTransitionDAG((bad_p,)), alpha, None).codes
        assert "prefix_invariant_violation" in codes
        if mode == "rejection":
            assert "cross_row_coupling_under_uncoupled_rejection" in codes

    # Pin overflow, implicit-cache SMEM rejection, and self-thrash eviction.
    smem_pool = alpha.scratchpad_tier().pool_id
    assert "pin_exceeds_controllable_capacity" in check_pin_capacities(
        TimelineGraph((), pinned_bytes_by_pool=((smem_pool, 1024),)), alpha,
    )[0].code
    beta_pool = beta.outer_cache_tier().pool_id
    assert "pin_exceeds_controllable_capacity" in [
        v.code for v in check_pin_capacities(
            TimelineGraph((), pinned_bytes_by_pool=((beta_pool, 80 << 20),),
                          scratch_bytes_by_pool=((beta_pool, 20 << 20),)),
            beta,
        )
    ]
    assert "pin_self_thrash_eviction" in [
        v.code for v in check_pin_capacities(
            TimelineGraph((), pinned_bytes_by_pool=((beta_pool, 16 << 20),)),
            beta, eviction_tax_by_pool={beta_pool: 50.0}, saved_benefit_by_pool={beta_pool: 10.0},
        )
    ]

    # Static isolation rejections on DAG and TimelineGraph.
    bb_dag = StochasticNode("bb", has_persistent_write=True, state_writes=(s_coh,))
    assert "static_isolation_violation" in verify_formal_ir(
        StochasticTransitionDAG((bb_dag,)), alpha, None).codes
    bb_tl = TimelineGraph((TimelineNode("bbt", 0, "gpu", "l0", "q0", "cb0", 0,
                                        write_slices=(s_coh,), wipes_on_exit=False),))
    assert "static_isolation_violation" in [v.code for v in check_static_isolation_timeline(bb_tl)]


def test_zero_chip_vendor_sdk_literals_in_algebra():
    forbidden = re.compile(
        r"\b(apple\d*|m[45]|b[23]00|h100|t4|a100|l4|nvidia|cuda|metal\d*|tpu|"
        r"v[56]e|sm(75|80|89|90|100)|ane|mxu|mlx|jax|torch|sparse_moe|qwen)\b",
        re.IGNORECASE,
    )
    algebra_dir = Path(__file__).resolve().parents[1] / "algebra"
    files = sorted(algebra_dir.glob("*.py"))
    assert {p.name for p in files} == {
        "__init__.py", "fidelity.py", "layout.py", "resource_fabric.py", "ring.py", "timeline.py", "verify.py",
    }
    for path in files:
        hits = forbidden.findall(path.read_text(encoding="utf-8"))
        assert not hits, f"forbidden literals in {path.name}: {hits}"


# ---------------------------------------------------------------------------
# 6. Counterexample Regressions (1 P0 + 6 P1)
# ---------------------------------------------------------------------------
def test_regression_p0_reject_weight_ro_writes_both_verifiers():
    fab = _opaque_fabrics()["chip_alpha"]
    w_ro = SlotSlice(0, "weight_ro", 0, 16, "read_only")
    for wipes in (True, False):
        dag_node = StochasticNode("mut_w", state_writes=(w_ro,),
                                  is_ephemeral_only=True, wipes_on_exit=wipes)
        dag_rep = verify_formal_ir(StochasticTransitionDAG((dag_node,)), fab, None)
        assert not dag_rep.ok and "immutable_weight_write" in dag_rep.codes

        tl_node = TimelineNode("mut_tl", 0, "gpu", "l0", "q0", "cb0", 0,
                               write_slices=(w_ro,), wipes_on_exit=wipes)
        tl = TimelineGraph((tl_node,))
        assert "immutable_weight_write" in [v.code for v in check_static_isolation_timeline(tl)]
        tl_rep = verify_formal_ir(None, fab, tl)
        assert not tl_rep.ok and "immutable_weight_write" in tl_rep.codes

    # Reading weight_ro in a blit without explicitly writing it must remain valid.
    blit_read = TimelineGraph((
        TimelineNode("rd_w", 0, "gpu", "l0", "q0", "cb0", 0,
                     slot_slices=(w_ro,), weight_slices=(w_ro,), is_blit=True, wipes_on_exit=False),
    ))
    assert assert_formal_ir_valid(None, fab, blit_read).ok


def test_regression_p1_coherence_partial_order_independent_of_list_order():
    fabs = _opaque_fabrics()
    alpha = fabs["chip_alpha"]
    s_noncoh = SlotSlice(1, "episode_rw", 0, 64, "noncoherent_l1")
    s_coh = SlotSlice(1, "episode_rw", 0, 64, "coherent_device")
    writer = TimelineNode("w", 0, "gpu", "l0", "q0", "cb0", 0, write_slices=(s_noncoh,))
    reader = TimelineNode("r", 0, "gpu", "l1", "q0", "cb0", 0, slot_slices=(s_noncoh,))

    for nodes in ((writer, reader), (reader, writer)):
        rep = verify_formal_ir(None, alpha, TimelineGraph(nodes))
        assert "noncoh_read_without_l1_invalidate" in rep.codes

    # Write-back L1 must also reject unordered coherent readers in either order.
    wb_tier = replace(alpha.outer_cache_tier(), l1_write_visibility_scope=Scope.TG)
    wb_fab = replace(alpha, tiers=tuple(wb_tier if t is alpha.outer_cache_tier() else t for t in alpha.tiers))
    coh_reader = TimelineNode("rc", 0, "gpu", "l1", "q0", "cb0", 0, slot_slices=(s_coh,))
    for nodes in ((writer, coh_reader), (coh_reader, writer)):
        rep = verify_formal_ir(None, wb_fab, TimelineGraph(nodes))
        assert "noncoh_write_without_visibility" in rep.codes

    # True causal WAR (reader strictly precedes writer) must not flag a future write.
    war_tl = TimelineGraph((reader, writer), (SyncEdge("r", "w", Scope.CB),))
    assert assert_formal_ir_valid(None, alpha, war_tl).ok


def test_regression_p1_concurrent_non_atomic_waw_race():
    beta = _opaque_fabrics()["chip_beta"]
    s_a = SlotSlice(0, "episode_rw", 0, 8)
    s_b = SlotSlice(0, "episode_rw", 4, 8)

    # Identical bytes in a concurrent epoch (and even without is_concurrent_epoch / same CB).
    same_epoch = TimelineGraph((
        TimelineNode("a", 0, "gpu", "l0", "q0", "cb0", 0, write_slices=(s_a,), is_concurrent_epoch=True),
        TimelineNode("b", 0, "gpu", "l1", "q0", "cb0", 0, write_slices=(s_a,), is_concurrent_epoch=True),
    ))
    assert "concurrent_write_race" in verify_formal_ir(None, beta, same_epoch).codes
    diff_cb = TimelineGraph((
        TimelineNode("a", 0, "gpu", "l0", "q0", "cb0", 0, write_slices=(s_a,), is_concurrent_epoch=False),
        TimelineNode("b", 0, "gpu", "l1", "q0", "cb1", 1, write_slices=(s_b,), is_concurrent_epoch=False),
    ))
    assert "concurrent_write_race" in verify_formal_ir(None, beta, diff_cb).codes
    mixed_atomic = TimelineGraph((
        TimelineNode("a", 0, "gpu", "l0", "q0", "cb0", 0, write_slices=(s_a,), is_atomic=True),
        TimelineNode("b", 0, "gpu", "l1", "q0", "cb0", 0, write_slices=(s_a,), is_atomic=False),
    ))
    assert "concurrent_write_race" in verify_formal_ir(None, beta, mixed_atomic).codes

    # Unordered coherent same-byte read and write on separate lanes must fail.
    coh_rw = TimelineGraph((
        TimelineNode("cw", 0, "gpu", "l0", "q0", "cb0", 0, write_slices=(s_a,)),
        TimelineNode("cr", 0, "gpu", "l1", "q0", "cb0", 0, slot_slices=(s_a,)),
    ))
    assert "concurrent_read_write_race" in verify_formal_ir(None, beta, coh_rw).codes
    # Same-lane exclusive writes without explicit edges do not race.
    same_lane = TimelineGraph((
        TimelineNode("a", 0, "gpu", "l0", "q0", "cb0", 0, write_slices=(s_a,)),
        TimelineNode("b", 1, "gpu", "l0", "q0", "cb0", 1, write_slices=(s_a,)),
    ))
    assert "concurrent_write_race" not in verify_formal_ir(None, beta, same_lane).codes
    # Mixed atomic + ordinary write on a lifted ExecutionPlan launch must not mask false sharing.
    slots = (
        BufferSlot(0, "out", StorageClass.CTRL_IO, 256),
        BufferSlot(1, "s", StorageClass.EPISODE_RW, 256),
        BufferSlot(2, "ctr", StorageClass.EPISODE_RW, 64),
    )
    k = (KernelArtifactRef("k", "k", "k"),)
    mixed_ep = build_execution_plan(
        1, slots, (EpochStep(0, True, BarrierKind.NONE, (), (
            LaunchNode("la", "k", (1, 1, 1), (1, 1, 1), 0, (
                BufferBinding(0, 1, 0, AccessMode.WRITE, 4),
                BufferBinding(1, 2, 0, AccessMode.ATOMIC_ADD, 4),
            )),
            LaunchNode("lb", "k", (1, 1, 1), (1, 1, 1), 0, (
                BufferBinding(0, 1, 64, AccessMode.WRITE, 4),
            )),
        )),), k, rcb_slot=0, out_slot=0, auto_barriers=False,
    )
    assert "cache_line_false_sharing" in verify_formal_ir(None, beta, lift_execution_plan(mixed_ep)).codes
    # Scratch-only reservation on a nonexistent pool must fail.
    assert "pin_exceeds_controllable_capacity" in [
        v.code for v in check_pin_capacities(TimelineGraph((), scratch_bytes_by_pool=((999, 64),)), beta)
    ]

    both_atomic = TimelineGraph((
        TimelineNode("a", 0, "gpu", "l0", "q0", "cb0", 0, write_slices=(s_a,), is_atomic=True),
        TimelineNode("b", 0, "gpu", "l1", "q0", "cb0", 0, write_slices=(s_a,), is_atomic=True),
    ))
    assert assert_formal_ir_valid(None, beta, both_atomic).ok
    ordered = TimelineGraph((
        TimelineNode("a", 0, "gpu", "l0", "q0", "cb0", 0, write_slices=(s_a,)),
        TimelineNode("b", 1, "gpu", "l0", "q0", "cb0", 1, write_slices=(s_a,)),
    ), (SyncEdge("a", "b", Scope.DEVICE),))
    assert assert_formal_ir_valid(None, beta, ordered).ok


def test_regression_p1_consecutive_weight_scan_reuse_capacity():
    w_size = 10_000_000
    w_slice = SlotSlice(0, "weight_ro", 0, w_size, "read_only")
    eng = EngineNode("eng", "gpu", 1, 1, False, Scope.CB, Scope.DEVICE, peak_read_gbs=100.0)
    main = MemoryTier("main", 0, "main", "device_main", 1 << 30, 1 << 30, 100.0, 100.0, 100.0)
    bus = SharedBus("bus", cap_gbs=100.0)
    seq_tl = TimelineGraph((
        TimelineNode("s0", 0, "eng", "l0", "q0", "cb0", 0, dram_bytes=w_size, weight_slices=(w_slice,)),
        TimelineNode("s1", 1, "eng", "l0", "q0", "cb0", 1, dram_bytes=w_size, weight_slices=(w_slice,)),
    ), (SyncEdge("s0", "s1", Scope.CB),))

    # No shared cache -> zero reuse.
    rep_none = evaluate_timeline(seq_tl, ResourceFabricGraph("nocache", (main,), (eng,), bus))
    assert rep_none.reused_weight_bytes == 0
    assert rep_none.missed_reuse_bytes == w_size
    assert rep_none.dram_bytes_total == 2 * w_size

    # Footprint exceeds cache capacity (even with streaming bypass) -> zero reuse.
    for bypass in (False, True):
        small_cache = MemoryTier("c", 1, "hw_cache", "chip_shared", 4_000_000, 8_000_000,
                                 500.0, 500.0, 500.0, supports_streaming_bypass=bypass)
        rep_small = evaluate_timeline(seq_tl, ResourceFabricGraph("small", (main, small_cache), (eng,), bus))
        assert rep_small.reused_weight_bytes == 0
        assert rep_small.missed_reuse_bytes == w_size

    # Two-knee partial cache (4 MB full, 16 MB tail) for 10 MB scan -> exact harmonic retention.
    partial_cache = MemoryTier("c", 1, "hw_cache", "chip_shared", 4_000_000, 16_000_000,
                               500.0, 500.0, 500.0)
    rep_part = evaluate_timeline(seq_tl, ResourceFabricGraph("part", (main, partial_cache), (eng,), bus))
    expected_hit = partial_cache.hit_rate(w_size)
    assert 0.0 < expected_hit < 1.0
    assert rep_part.reused_weight_bytes == pytest.approx(round(w_size * expected_hit), abs=1)

    # Footprint fits entirely in cache -> 100% reuse.
    big_cache = MemoryTier("c", 1, "hw_cache", "chip_shared", 16_000_000, 32_000_000,
                           500.0, 500.0, 500.0)
    rep_big = evaluate_timeline(seq_tl, ResourceFabricGraph("big", (main, big_cache), (eng,), bus))
    assert rep_big.reused_weight_bytes == w_size and rep_big.missed_reuse_bytes == 0

    # Bypass-capable 128 B cache cannot keep two distinct 128 B weights resident across alternating scans.
    wa = SlotSlice(0, "weight_ro", 0, 128, "read_only")
    wb = SlotSlice(1, "weight_ro", 0, 128, "read_only")
    alt_nodes = tuple(
        TimelineNode(f"a{i}", i, "eng", "l0", "q0", "cb0", i, dram_bytes=128,
                     weight_slices=(wa if i % 2 == 0 else wb,))
        for i in range(6)
    )
    alt_edges = tuple(SyncEdge(f"a{i}", f"a{i + 1}", Scope.CB) for i in range(5))
    tiny_bypass = MemoryTier("c", 1, "hw_cache", "chip_shared", 128, 128,
                             500.0, 500.0, 500.0, supports_streaming_bypass=True)
    rep_alt = evaluate_timeline(
        TimelineGraph(alt_nodes, alt_edges),
        ResourceFabricGraph("tiny_bypass", (main, tiny_bypass), (eng,), bus),
    )
    assert rep_alt.reused_weight_bytes == 0
    # Streaming non-weight traffic may bypass without evicting resident weights.
    stream_tl = TimelineGraph((
        TimelineNode("r0", 0, "eng", "l0", "q0", "cb0", 0, dram_bytes=128, weight_slices=(wa,)),
        TimelineNode("act", 1, "eng", "l0", "q0", "cb0", 1, dram_bytes=4096),
        TimelineNode("r1", 2, "eng", "l0", "q0", "cb0", 2, dram_bytes=128, weight_slices=(wa,)),
    ), (SyncEdge("r0", "act", Scope.CB), SyncEdge("act", "r1", Scope.CB)))
    rep_stream = evaluate_timeline(
        stream_tl, ResourceFabricGraph("tiny_bypass", (main, tiny_bypass), (eng,), bus),
    )
    assert rep_stream.reused_weight_bytes == 128


def test_regression_p1_dag_aggregate_fidelity_honors_verify_mode():
    draft_rej = StochasticNode(
        "d", rng_domain=RngDomain("draft_rng", "independent_prng"),
        has_rollback=True, rollback_kind="shadow_copy", is_draft_only=True, fidelity=Fidelity.exact(),
    )
    target_rej = StochasticNode(
        "t", parents=("d",), rng_domain=RngDomain("target_rng", "independent_prng"),
        verify_mode="rejection", fidelity=Fidelity.exact(),
    )
    assert StochasticTransitionDAG((draft_rej, target_rej)).aggregate_fidelity() == Fidelity.distribution()

    standalone_rej = StochasticNode("sr", verify_mode="rejection", fidelity=Fidelity.exact())
    assert StochasticTransitionDAG((standalone_rej,)).aggregate_fidelity() == Fidelity.distribution()

    approx_rej = replace(target_rej, fidelity=Fidelity.approx(0.3))
    agg_a = StochasticTransitionDAG((draft_rej, approx_rej)).aggregate_fidelity()
    assert agg_a.kind == "A" and agg_a.kl_mbpb == pytest.approx(0.3)

    # Rolled-back approximate draft verified by an exact rejection target yields exact P (0.000 mBPB).
    approx_draft = replace(draft_rej, fidelity=Fidelity.approx(0.3))
    assert StochasticTransitionDAG((approx_draft, target_rej)).aggregate_fidelity() == Fidelity.distribution()
    # Standalone A(0.6) rejection must not double-charge itself to BOTTOM.
    standalone_a = StochasticNode("sa", verify_mode="rejection", fidelity=Fidelity.approx(0.6))
    agg_sa = StochasticTransitionDAG((standalone_a,)).aggregate_fidelity()
    assert agg_sa.kind == "A" and agg_sa.kl_mbpb == pytest.approx(0.6)

    bad_rng_draft = replace(draft_rej, rng_domain=RngDomain("target_rng", "independent_prng"))
    assert StochasticTransitionDAG((bad_rng_draft, target_rej)).aggregate_fidelity().kind == "BOTTOM"

    gumbel = RngDomain("g0", "gumbel_field")
    draft_c = StochasticNode("dc", rng_domain=gumbel, has_rollback=True,
                             rollback_kind="shadow_copy", is_draft_only=True)
    target_c = StochasticNode("tc", parents=("dc",), rng_domain=gumbel,
                              verify_mode="coupled", full_vocab_argmax=True)
    assert StochasticTransitionDAG((draft_c, target_c)).aggregate_fidelity() == Fidelity.distribution()

    target_g = StochasticNode("tg", verify_mode="greedy", fidelity=Fidelity.exact())
    assert StochasticTransitionDAG((target_g,)).aggregate_fidelity() == Fidelity.exact()


def test_regression_p1_polymatroid_water_fill_all_subset_caps():
    bus = SharedBus("b", cap_gbs=100.0, marginal_conc_kappa=0.0, bw_concurrency_cap=1.0)
    demands = (100.0, 10.0, 10.0)
    for rets in (None, (1.0, 1.0, 1.0), (0.2, 1.0, 1.0), (1.0, 0.5, 0.8)):
        _, alloc = bus.water_fill(demands, retentions=rets)
        assert alloc[1] + alloc[2] <= bus.subset_cap((demands[1], demands[2])) + 1e-9
        assert sum(alloc) == pytest.approx(bus.subset_cap(demands), abs=1e-9)
        for mask in range(1, 1 << len(demands)):
            sub_d = tuple(demands[i] for i in range(len(demands)) if mask & (1 << i))
            sub_x = sum(alloc[i] for i in range(len(demands)) if mask & (1 << i))
            assert sub_x <= bus.subset_cap(sub_d) + 1e-9

    # Duty adjustment must not leak low-duty slack from engine 0 into saturated pair {1, 2}.
    duty_bus = SharedBus("d", cap_gbs=1000.0, marginal_conc_kappa=0.0, bw_concurrency_cap=1.0)
    _, duty_alloc = duty_bus.water_fill((100.0, 10.0, 10.0), engine_caps_gbs=(1000.0, 10.0, 10.0))
    assert duty_alloc[1] + duty_alloc[2] <= 10.0 + 1e-9

    rng = random.Random(123)
    for _ in range(40):
        m = rng.randint(2, 5)
        cap = rng.uniform(50.0, 200.0)
        kappa = rng.choice((0.0, 0.25, 0.5, 0.8, 1.0))
        bw_cap = rng.choice((0.8, 1.0))
        use_active = rng.choice((True, False))
        test_bus = SharedBus("r", cap_gbs=cap, marginal_conc_kappa=kappa, bw_concurrency_cap=bw_cap)
        ds = tuple(rng.uniform(1.0, 150.0) for _ in range(m))
        rs = None if rng.random() < 0.3 else tuple(rng.uniform(0.05, 1.0) for _ in range(m))
        eff, xs = test_bus.water_fill(ds, retentions=rs, use_active_cap=use_active)
        expected = test_bus.subset_cap(ds, use_active_cap=use_active)
        assert sum(xs) == pytest.approx(min(sum(ds), expected), abs=1e-7)
        assert eff == pytest.approx(min(1.0, expected / sum(ds)), rel=1e-9)
        for mask in range(1, 1 << m):
            sub_d = tuple(ds[i] for i in range(m) if mask & (1 << i))
            sub_x = sum(xs[i] for i in range(m) if mask & (1 << i))
            assert sub_x <= test_bus.subset_cap(sub_d, use_active_cap=use_active) + 1e-7


def test_regression_p1_exhausted_context_gets_zero_rows_and_tokens():
    for ctx in (32768, 32770):
        done = StreamSpec("done", (0.99, 0.99), max_m=4, ctx_len=ctx, max_ctx_cap=32768,
                          draft_ms_per_token=1.5)
        for budget in (0, 4):
            kkt = kkt_ragged_allocate((done,), row_budget=budget, allowed_caps=(4,))[0]
            ref = exhaustive_ragged_optimum((done,), row_budget=budget, cap_m=4)
            assert kkt.widths == (0,) and kkt.expected_gain == 0.0 and kkt.draft_delay_ms == 0.0
            assert ref == kkt

        live = StreamSpec("live", (0.5, 0.5), max_m=4, ctx_len=10, max_ctx_cap=32768)
        for budget, exp_widths, exp_gain in ((1, (0, 1), 1.0), (3, (0, 3), 1.75)):
            kkt = kkt_ragged_allocate((done, live), row_budget=budget, allowed_caps=(4,))[0]
            ref = exhaustive_ragged_optimum((done, live), row_budget=budget, cap_m=4)
            assert kkt.widths == exp_widths and kkt.expected_gain == pytest.approx(exp_gain)
            assert ref.widths == kkt.widths and ref.expected_gain == pytest.approx(kkt.expected_gain)
