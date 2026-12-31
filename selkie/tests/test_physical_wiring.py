"""Offline SKU boundaries, cost caches and physical calibration consumers."""
from dataclasses import replace
import json
from pathlib import Path

import pytest

from selkie import sim, train_sim
from selkie.counters import KernelCounterRecord, ResidualCalibrator
from selkie.lower.counter_guided import diagnose_rewrites, verify_and_accept_rewrite
from selkie.lower.fusion_cost import (KernelFootprint, check_residency_cliff, estimate_kernel_body_us,
                                      load_fusion_cost_profile, load_fusion_cost_profile_from_table)
from selkie.lower.hw_solver import select_attention_splits, select_attention_tiling, solve_hardware_plan
from selkie.model_sim import resolve_profile, simulate_model
from selkie.models import build_model_spec
from selkie.target import (PhysicalCalibrationOverlay, RegimeCalibration, SkuFingerprint,
                           SkuFingerprintMismatch, apply_tier_b_overlay, save_physical_overlay)


MIG = resolve_profile("b300_mig1g_sm103")
FULL = resolve_profile("b300_288gb_sm103")
L4 = resolve_profile("l4_24gb_sm89")
GQA = "gqa_paged_decode"
TABLE = Path(__file__).parents[1] / "tables" / "nvidia_sm103_mig1g.json"


def _overlay(profile=MIG, stream=800.75, gather=236.5, decision="enabled"):
    return PhysicalCalibrationOverlay(
        SkuFingerprint.from_target_profile(profile, driver_major=13),
        dict(bw_stream_read_gbs=stream, bw_write_gbs=751., tau_launch_us=.55, raw_barrier_us=.42),
        (RegimeCalibration(GQA, decision, {"bw_gather_read_gbs": gather}),), True)


def test_physical_rates_and_regime_isolation():
    overlay = _overlay()
    base = load_fusion_cost_profile(MIG, physical=overlay)
    assert (base.dram_read_gbs, base.dram_write_gbs, base.issue_us, base.raw_barrier_us) == (
        800.75, 751., .55, .42)
    assert base.physical_overlay_sha256 == overlay.payload_sha256
    assert base.physical_sku_fingerprint == overlay.sku.device_key_sha256
    assert base.bw_gather_read_gbs == 236.5
    assert base == load_fusion_cost_profile(MIG, overlay=overlay.to_dict())
    stock = load_fusion_cost_profile_from_table(TABLE, sku=MIG.key.sku)
    table = load_fusion_cost_profile_from_table(TABLE, sku=MIG.key.sku, physical=overlay)
    assert table == replace(base, pdl_overlap_us=stock.pdl_overlap_us)
    gather = base.for_kernel_class(GQA)
    assert gather.dram_read_gbs == 236.5
    assert gather == load_fusion_cost_profile(MIG, overlay=overlay, regime=GQA)
    for cls in ("dense_stream", "stream", "dense_gemm", "fused_epilogue_elemwise", "quant_gemm_w8a8"):
        assert base.for_kernel_class(cls) == gather.for_kernel_class(cls) == base
    fp = KernelFootprint(18 * 16, 32, 0, 0, 80075000, 0, 0, 0., False)
    assert estimate_kernel_body_us(fp, base) == pytest.approx(100.)
    assert estimate_kernel_body_us(fp, gather) == pytest.approx(80075 / 236.5)
    assert base.dram_read_gbs == 800.75


def test_diagnostic_gather_does_not_leak_into_other_classes():
    diagnostic = _overlay(decision="diagnostic")
    moe = RegimeCalibration("moe_gather", "prediction_only", {"bw_gather_read_gbs": 305.})
    overlay = replace(diagnostic, regimes=(*diagnostic.regimes, moe))
    base = load_fusion_cost_profile(MIG, physical=overlay)
    assert base.regime_param_map(GQA) == {}
    assert base.bw_gather_read_gbs == base.for_kernel_class("moe_gather").dram_read_gbs == 305.
    assert base.for_kernel_class(GQA).dram_read_gbs == 800.75
    with pytest.raises(ValueError, match="rejected"):
        load_fusion_cost_profile(MIG, physical=replace(overlay, accepted=False))
    with pytest.raises(ValueError, match="combine"):
        load_fusion_cost_profile(MIG, overlay={"dram_read_gbs": 1.}, physical=overlay)
    with pytest.raises(SkuFingerprintMismatch):
        load_fusion_cost_profile(MIG.knowledge, physical=overlay)


def test_explicit_live_fingerprint_survives_compute_specialization(tmp_path):
    sku = SkuFingerprint("nvidia", "sm_103a", "nvidia b300 sxm6 ac mig 1g.34gb", 18, 15859712, 13)
    live = replace(_overlay(), sku=sku)
    path = save_physical_overlay(live, tmp_path / "live.json")
    spec = build_model_spec("training_moe")
    with pytest.raises(SkuFingerprintMismatch):
        simulate_model(spec, MIG, ctx=32, physical_overlay=path)
    assert simulate_model(spec, MIG, ctx=32, physical_overlay=path, expected_sku=sku) == (
        simulate_model(spec, MIG, ctx=32, physical_overlay=_overlay()))
    with pytest.raises(SkuFingerprintMismatch):
        load_fusion_cost_profile(MIG, physical=live.to_dict(), expected_sku=replace(sku, driver_major=14))


def test_exact_legacy_sku_and_immutable_geometry():
    scoped = {"by_sku": {L4.key.sku: {"fusion_cost_v1": {"dram_read_gbs": 244.88}}},
              "dram_read_gbs": 99.}
    assert load_fusion_cost_profile(L4, overlay=scoped).dram_read_gbs == 244.88
    with pytest.raises(SkuFingerprintMismatch, match="missing from by_sku"):
        load_fusion_cost_profile(MIG, overlay=scoped)
    ambiguous = dict(scoped, fusion_cost_v1={"dram_read_gbs": 244.88})
    with pytest.raises(ValueError, match="ambiguous legacy overlay"):
        load_fusion_cost_profile(MIG, overlay=ambiguous)
    with pytest.raises(ValueError, match="ambiguous legacy overlay"):
        load_fusion_cost_profile_from_table(ambiguous, sku=MIG.key.sku)
    with pytest.raises(ValueError, match="profiles"):
        load_fusion_cost_profile_from_table(scoped)
    scoped["by_sku"][MIG.key.sku] = dict(n_cores=148, wave_size=2, tg_mem_bytes=1, tmem_cols=0,
                                        has_pdl=False, l2_bytes=1, issue_us=.77)
    table = dict(json.loads(TABLE.read_text()), **scoped)
    with pytest.raises(ValueError, match="explicit SKU"):
        load_fusion_cost_profile_from_table(table)
    p = load_fusion_cost_profile_from_table(table, sku=MIG.key.sku)
    stock = load_fusion_cost_profile_from_table(TABLE, sku=MIG.key.sku)
    assert p == load_fusion_cost_profile(stock, overlay={"issue_us": .77})
    assert p.dram_read_gbs == MIG.dram_read_gbs


def test_tensor_memory_uses_hardware_and_mig_cannot_price_full_device():
    assert (MIG.key.cores, FULL.key.cores) == (18, 148)
    renamed = replace(L4, key=replace(L4.key, sku="b300_lookalike"))
    assert load_fusion_cost_profile(renamed).tmem_cols == 0
    base = KernelFootprint(18, 32, 0, 0, 0, 0, 0, 0., False)
    for profile in (MIG, FULL):
        p = load_fusion_cost_profile(profile)
        assert p.tmem_cols == 512 and p.n_cores == profile.key.cores
        for fused in (replace(base, tg_mem_bytes=232449), replace(base, tmem_cols=513)):
            assert check_residency_cliff(base, fused, p).crossed_cliff
    for other in (L4, FULL):
        with pytest.raises(SkuFingerprintMismatch):
            load_fusion_cost_profile(other, physical=_overlay())
        with pytest.raises(SkuFingerprintMismatch):
            load_fusion_cost_profile(other, physical=_overlay(), expected_sku=_overlay().sku)


def test_prepared_costs_key_includes_payload_and_regime():
    profile = resolve_profile("tpu_v6e_1")
    stages = tuple(sim.TpuStage(family, 80075000, 0, 0, 1024, 0, "", 0, "", 1, 1)
                   for family in ("quant_gemm_w8a8", GQA))
    sim._prepared_costs.cache_clear()

    def price(overlay):
        engine = sim.SelkieSim(profile, physical_overlay=overlay)
        assert engine.physical_overlay_sha256 == overlay.payload_sha256
        costs = engine.prepare_tpu_stages(stages)
        assert costs == tuple(map(engine.tpu_stage_cost, stages))
        return costs

    overlay = _overlay(profile)
    dense, gather = price(overlay)
    assert price(overlay) == (dense, gather)
    assert price(_overlay(profile, stream=600.))[0].hbm_us > dense.hbm_us
    other = price(_overlay(profile, gather=150.))
    assert other[0] == dense and other[1].hbm_us > gather.hbm_us
    assert price(replace(overlay, created_utc="2026-01-01T00:00:00Z")) == (dense, gather)
    info = sim._prepared_costs.cache_info()
    assert (info.hits, info.misses) == (1, 4)


def test_training_search_and_remat_key_include_overlay(tmp_path):
    spec = build_model_spec("training_moe")
    cfg = train_sim.TrainingConfig(seq_len=32, remat_policy="selective_moe")
    train_sim._costs.cache_clear()
    train_sim._plan.cache_clear()

    def step(overlay):
        return train_sim.simulate_training(spec, MIG, cfg, physical_overlay=overlay).step_ms

    path = save_physical_overlay(_overlay(), tmp_path / "overlay.json")
    first = step(path)
    assert step(_overlay()) == first
    assert train_sim._costs.cache_info().currsize == 1
    assert step(_overlay(stream=425.)) != first
    save_physical_overlay(_overlay(gather=134.), path)
    assert step(path) == first
    assert train_sim._costs.cache_info().currsize == train_sim._plan.cache_info().currsize == 3
    assert train_sim.auto_tune_training(spec, MIG, cfg, chips=1, remat_policies=("selective_moe",),
                                       physical_overlay=path)
    assert train_sim._costs.cache_info().currsize == 3
    # Direct graph replay and the checkpoint callback must use the same digest.
    train_sim._simulate_graph(train_sim._graph(spec, cfg), MIG, cfg, physical_overlay_sha256="a" * 64)
    assert train_sim._costs.cache_info().currsize == 4


def test_rewrite_checks_both_reports_and_each_overlay_against_request():
    def report(us, partials):
        r = KernelCounterRecord("proj", "proj", "in_situ_whole_graph", us, partials_bytes=partials)
        return ResidualCalibrator(L4).attribute([r], total_obs_us=us)

    before, after = report(100., 64 << 20), report(90., 0)
    proposal = diagnose_rewrites(before, L4)[0]
    outcome = verify_and_accept_rewrite(before, after, proposal, MIG, parity_ok=True)
    assert not outcome.accepted and "target_mismatch" in outcome.rejection_reasons
    wrong = _overlay(L4)
    for options in (dict(before_overlay=wrong, after_overlay=wrong), dict(physical_overlay=wrong),
                    dict(before_overlay=_overlay(), after_overlay=wrong), dict(expected_sku=wrong.sku)):
        with pytest.raises(SkuFingerprintMismatch):
            verify_and_accept_rewrite(before, after, proposal, MIG, parity_ok=True, **options)


def test_solver_separates_kv_and_dense_reads():
    overlay = _overlay(decision="prediction_only")
    tier_b = apply_tier_b_overlay(MIG, overlay)
    assert solve_hardware_plan(MIG, physical_overlay=overlay) == solve_hardware_plan(tier_b)
    dims = dict(kv_heads=8, q_heads=32, head_dim=128, m=1, seq_len=32768)
    tiled = select_attention_tiling(MIG, **dims, physical_overlay=overlay)
    assert tiled.estimated_us > select_attention_tiling(tier_b, **dims).estimated_us
    assert select_attention_tiling(MIG, **dims, physical_overlay=_overlay(decision="diagnostic")) == (
        select_attention_tiling(tier_b, **dims))
    splits = dict(kv_heads=6, m=1, seq_len=4096)
    assert select_attention_splits(MIG, **splits, physical_overlay=overlay) == 2
    assert select_attention_splits(tier_b, **splits) == 3
    for fn, kwargs in ((solve_hardware_plan, {}), (select_attention_tiling, dims),
                       (select_attention_splits, splits)):
        for target in (L4, MIG.knowledge):
            with pytest.raises(SkuFingerprintMismatch):
                fn(target, **kwargs, physical_overlay=overlay)


def test_model_training_and_paths_verify_sku(tmp_path):
    spec = build_model_spec("training_moe")
    path = save_physical_overlay(_overlay(), tmp_path / "physical.json")
    for fn in (simulate_model, train_sim.simulate_training, train_sim.auto_tune_training):
        with pytest.raises(SkuFingerprintMismatch):
            fn(spec, L4.key.sku, physical_overlay=path)
    with pytest.raises(TypeError):
        sim.SelkieSim(MIG, physical_overlay={})
    fast = simulate_model(spec, MIG, ctx=32, physical_overlay=path)
    save_physical_overlay(_overlay(stream=425.), path)
    assert simulate_model(spec, MIG, ctx=32, physical_overlay=path).gpu_ms_per_round > fast.gpu_ms_per_round
