"""Workload, cache residency, and physical schedule accounting on offline profiles."""
from dataclasses import dataclass, replace
from math import isfinite, prod

import pytest

from selkie import llama3_8b, numeric, resolve_profile
from selkie.dsl import DeploymentOverlay, ObservableContract
from selkie.lower import fusion, fusion_cost as cost, joint_selection as joint, template_compile as tc
from selkie.lower.physical_pricing import (FusionWorkload, IOAccounting, ScheduleFootprint,
                                           physical_footprint, price_realizations, pricing_cache_key,
                                           read_bandwidth_gbs, roundtrip_us)

H100 = resolve_profile("h100_sm90")
P = cost.load_fusion_cost_profile(H100)
NAMES = ("l0.gate_proj", "l0.residual")


@pytest.fixture(scope="module")
def model():
    return llama3_8b(layers=1)


def decisions(model, **kwargs):
    graph = fusion.fuse_model(model, profile_or_hw=H100, cost_guided=True, **kwargs)
    assert all(isfinite(d) for _, _, d, _ in graph.cost_decisions)
    return {name: d for name, _, d, _ in graph.cost_decisions if name in NAMES}


def test_audited_rows(model):
    previous = dict.fromkeys(NAMES, 0.)
    for exponent in range(12):
        m = 1 << exponent
        actual = decisions(model, workload=FusionWorkload(active_m=m))
        for name in NAMES:
            assert actual[name] < 0 and actual[name] <= previous[name] + 1e-10
        if m in (1, 2048):
            overlay = DeploymentOverlay(observable_contract=ObservableContract("prefill_for_decode", m))
            assert actual == decisions(model, overlay=overlay) == decisions(model, prefill_rows=m)
            print(f"C7 h100_sm90 m={m} " + " ".join(f"{k}={actual[k]} us" for k in NAMES))
        if m == 1:
            one = actual
        previous = actual
    assert all(actual[k] < one[k] for k in NAMES)
    assert decisions(model, workload=FusionWorkload(batch=4, active_m=512)) == actual


def test_audited_l2():
    assert P.l2_bytes == 52_428_800
    a, b = [cost.delta_fuse_us(1, 1, 22, n, P) for n in (P.l2_bytes, P.l2_bytes + 128)]
    diff = abs(b.saving_us - a.saving_us)
    print(f"C7 h100_sm90 delta_fuse_us(1,1,22,n,p) saving_us L2={a.saving_us} us "
          f"L2+128={b.saving_us} us |diff|={diff} us")
    assert 0 < diff < .001 and not a.accepted and not b.accepted
    assert a.saving_us == pytest.approx(-6.563811764705882)
    assert a.threshold_us == b.threshold_us == .5
    assert cost.delta_fuse_us(1, 1, 2, 0, P, sigma_delta_us=1).threshold_us == 2
    assert cost.delta_fuse_us(1, 1, 2, 0, P, sigma_delta_us=1, use_gate=False).accepted


@pytest.mark.parametrize("tail,rate", [(0, 0), (None, 0), (P.l2_bytes, P.l2_gbs),
                                       (2 * P.l2_bytes, 5000), (3 * P.l2_bytes, 1)])
def test_residency(tail, rate):
    p = replace(P, l2_tail_bytes=tail, l2_tail_gbs=rate)
    full = p.l2_bytes
    end = tail if tail and tail > full else 2 * full
    sizes = set(range(0, 4 * full + 1, 4096))
    for n in (full, end):
        sizes.update((n - 128, n - 1, n, n + 1, n + 128))
        assert roundtrip_us(n + 128, p) - roundtrip_us(n - 128, p) < .001
    previous = -1
    for n in sorted(sizes):
        t = roundtrip_us(n, p)
        assert previous < t and isfinite(t)
        previous = t
    assert read_bandwidth_gbs(full, p) == p.l2_gbs
    assert read_bandwidth_gbs(end, p) == p.dram_read_gbs
    assert read_bandwidth_gbs(end, p, rw=True) == p.dram_rw_gbs
    assert roundtrip_us(128, p, pressure_bytes=end) > roundtrip_us(128, p)
    assert roundtrip_us(128, replace(p, l2_bytes=0)) == 256 / (1000 * p.dram_rw_gbs)
    with pytest.raises(ValueError):
        roundtrip_us(128, replace(p, l2_tail_bytes=full-1))


def test_attention_boundary():
    # Both the QKV input and the expanded MLA cache use 128 bytes per row.
    lengths = (P.l2_bytes // 128, P.l2_bytes // 128 + 1)
    for fn in (lambda n: cost.select_qkv(P, n, 64, 8, 8, (1024,) * 3),
               lambda n: cost.select_mla(P, 1, n, 1, 1, 8, 24, 16, 24, cache="latent")):
        a, b = map(fn, lengths)
        assert a.choice == b.choice
        for key in ("baseline_us", "candidate_us", "saving_us"):
            assert abs(getattr(a, key) - getattr(b, key)) < .001


def test_geometry_and_accounting(model):
    region = next(r for r in fusion.fuse_model(model).ops if r.fused_id == "l0.down_proj")
    schedule = dict(tile_m=16, tile_n=128, tile_k=32, split_k=2)
    work = FusionWorkload(batch=2, active_m=17, capacity_m=64)
    fp = physical_footprint(region, work, schedule, P, input_row_bytes=256)
    assert fp.grid == (32, 3, 2) and fp.issued_rows == 48
    main, reduction = fp.kernels
    assert main.grid_tgs == prod(fp.grid) and main.dram_read_bytes == region.weight_cost[0] + 34 * 256
    assert reduction.dram_write_bytes == 34 * 4096 * 2
    assert main.flops >= 48 * region.weight_cost[1] and main.dram_write_bytes == 0
    assert fp.intermediate_bytes == 34 * 4096 * 4 * 2
    assert fp.peak_live_bytes == 128 * 4096 * (2 + 4 * 2)
    io = fp.io_accounting
    assert isinstance(io, IOAccounting)
    assert io.floor_model == "compulsory:v1"
    assert io.io_floor_bytes == 117_727_744
    assert io.actual_io_bytes == io.materialized_read_bytes + io.materialized_write_bytes
    assert io.excess_io_bytes == 2 * fp.intermediate_bytes == 2_228_224
    assert io.excess_io_ratio == pytest.approx(2_228_224 / 117_727_744)
    assert io.actual_over_floor == pytest.approx(1 + 2_228_224 / 117_727_744)
    assert io.floor_underflow_reason is None
    assert io.fast_memory_bytes == P.l2_bytes + P.n_cores * P.tg_mem_bytes
    assert io.compulsory_read_bytes == main.dram_read_bytes
    assert io.compulsory_write_bytes == reduction.dram_write_bytes
    assert io.materialized_read_bytes - io.compulsory_read_bytes == fp.intermediate_bytes
    assert io.materialized_write_bytes - io.compulsory_write_bytes == fp.intermediate_bytes
    assert physical_footprint(region, work, fp, P) is fp
    assert price_realizations(fp, fp, P).saving_us == 0
    with pytest.raises(ValueError):
        replace(fp, kernels=(replace(main, regs_per_thread=-1),))
    with pytest.raises(ValueError):
        replace(work, external_pressure_bytes=-1)


def test_materialization_charged_once():
    kernel = cost.KernelFootprint(132, 128, 0, 32, 0, 0, 0, 0, False)
    args = ("u", "v"), 1, 128, 1, 1, (132, 1, 1), 1
    baseline = ScheduleFootprint(*args, (kernel, kernel), P.l2_bytes, P.l2_bytes)
    candidate = ScheduleFootprint(*args, (kernel,), 0, 0)
    assert candidate.io_accounting is None
    assert price_realizations(baseline, candidate, P) == cost.delta_fuse_us(0, 0, 0, P.l2_bytes, P)
    assert price_realizations(baseline, candidate, P, noise_us=100).accepted is False


def test_unscoped_decode_charges_logits_once(model):
    def logits(work):
        g = fusion.fuse_model(model, profile_or_hw=H100, cost_guided=True, workload=work)
        return next(delta for name, _, delta, _ in g.cost_decisions if name == "logits")
    assert logits(None) == logits(FusionWorkload())


@dataclass(frozen=True, slots=True)
class Calibrated(cost.FusionCostProfile):
    physical_overlay_sha256: str = ""
    physical_sku_fingerprint: str = ""
    regime_params: tuple = ()


def test_pricing_identity_and_prepared_cache(model, monkeypatch):
    monkeypatch.setattr(numeric, "precision_env_key", lambda: b"physical", raising=False)
    p = Calibrated(**{k: getattr(P, k) for k in P.__slots__})
    w = FusionWorkload(active_m=32)
    overlay = cost.load_fusion_cost_profile(p, overlay={"issue_us": p.issue_us + 1})
    profiles = [p, overlay, replace(p, physical_overlay_sha256="a"),
                replace(p, physical_sku_fingerprint="b"), replace(p, regime_params=(("foo", 2),))]
    keys = {pricing_cache_key("shape", x, w) for x in profiles}
    assert len(keys) == len(profiles)
    for field in w.__slots__:
        other = replace(w, **{field: "prefill" if field == "phase" else getattr(w, field) + 1})
        assert pricing_cache_key("shape", p, other) not in keys
    prepared = [tc.prepare_fusion(model, profile_or_hw=H100, workload=w, cost_profile=x) for x in profiles]
    assert len({t.spec_digest for t in prepared}) == len(prepared)
    assert tc.prepare_fusion(model, profile_or_hw=H100, workload=w, cost_profile=p) is prepared[0]
    prices = [tc.compile_prepared_fusion(t, workload=w).cost_decisions for t in prepared]
    assert prices[0] == prices[2] == prices[3] == prices[4]
    residual = [next(d for k, _, d, _ in rows if k == "l0.residual") for rows in prices]
    assert residual[0] - residual[1] == pytest.approx(1.)
    with pytest.raises(ValueError, match="stale"):
        tc.compile_prepared_fusion(prepared[0], workload=replace(w, active_m=33))


def test_joint_and_prepared_workload(model):
    regions = fusion.fuse_model(model).ops
    pressure = fusion.estimate_model_cache_pressure(model, H100)
    a, b = (joint.select_joint(regions, H100, pressure, workload=FusionWorkload(active_m=m))
            for m in (1, 2048))
    assert 0 < a.estimated_us < b.estimated_us < float("inf")
    work = FusionWorkload(active_m=4, context=32)
    prepared = tc.prepare_fusion(model, profile_or_hw=H100, workload=work, optimize=True,
                                 contract=ObservableContract("prefill_chunk", 4))
    compact = tc.compile_prepared_fusion(prepared, materialize=False).compact_graph
    assert prepared.selection == joint.select_joint(compact.ops, H100, compact.cache_pressure, workload=work)


def test_joint_uses_inferred_prefill_workload(model):
    scope = ObservableContract("prefill_chunk", 2048)
    prepared = tc.prepare_fusion(model, profile_or_hw=H100, optimize=True, contract=scope)
    compact = tc.compile_prepared_fusion(prepared, materialize=False).compact_graph
    work = FusionWorkload(active_m=2048, capacity_m=2048, context=2048, phase=scope.mode)
    assert prepared.workload == work
    assert prepared.selection == joint.select_joint(compact.ops, H100, compact.cache_pressure, workload=work)


def test_distinct_moe_banks():
    from selkie.models import sparse_decoder
    model = sparse_decoder(tiny=True, experts=64, max_batch=33, max_verify_m=1)
    r = next(r for r in fusion.fuse_model(model, enabled_rules=()).ops if r.pattern == "op:GroupedMoE")
    for batch, banks in ((1, 2), (10, 20), (33, 64)):
        fp = physical_footprint(r, FusionWorkload(batch=batch), None, P)
        assert fp.io_accounting.compulsory_read_bytes == banks * 98304
        assert fp.io_accounting.io_floor_bytes is not None
        assert fp.io_accounting.floor_model == "compulsory:v1"
