"""CPU contracts and physical regressions for the multi-batch envelope."""
from dataclasses import asdict, replace
import json
import math
import sys

import pytest

from selkie import resolve_profile
from selkie.contracts import OrderPolicy
from selkie.lower import contraction_schedule as cs, fusion, hw_solver as hw
from selkie.lower.contraction_ir import (
    CodecPackLayout, CoissueMode, ContractionFamily, ContractionSchedule, ContractionSpec,
    EpilogueSpec, family_numeric_contract,
)
from selkie.lower.fusion_cost import load_fusion_cost_profile
from selkie.lower.io_floor import expected_active_experts, moe_io_floor
from selkie.lower.kink_detector import (
    ParetoPoint, RooflineParams, StructuralKnobs, Wave49KinkRecord, detect_pareto_kinks,
)
from selkie.lower.physical_pricing import (
    FusionWorkload, SplitCostOverlay, physical_footprint, price_realizations,
)
from selkie.models import sparse_decoder
from selkie.target import REFERENCE_TARGET_PROFILES


def test_experts():
    active = [expected_active_experts(b, 128, 8) for b in range(65)]
    assert [active[b] for b in (1, 4, 16, 64)] == pytest.approx(
        [8., 29.123, 82.423, 125.942], abs=.001)
    assert all(a < b < c and b - a > c - b for a, b, c in zip(active, active[1:], active[2:]))
    assert active[0] == expected_active_experts(3, 4, 0) == 0.
    assert expected_active_experts(3, 4, 4) == 4.
    assert expected_active_experts(1, 10**18, 1) == pytest.approx(1.)
    floor = moe_io_floor(tokens=4, hidden=1, expert_ffn_bytes=100, num_experts=128, top_k=8,
                         fast_memory_bytes=4096, mode="static_balanced", certified=True)
    assert floor.compulsory_bytes == 3016 and not floor.certified


@pytest.mark.parametrize("args", [(-1, 4, 2), (1, 0, 0), (1, 2, -1), (1, 2, 3),
                                  (True, 2, 1), (1, False, 0), (1, 2, True), (1., 2, 1)])
def test_invalid_routing(args):
    with pytest.raises(ValueError):
        expected_active_experts(*args)


# Stage 1 atlas summary.json, source d5ac0cc. All primary observations as
# (batch, T_ms, T_roof_ratio_kv_moe, eff_bw_true_gbs), then Table 2B endpoints.
ATLAS = (
    ("AMD MI300X Qwen3-8B (4-bit) Q4", (
        (1, 3.498, 1.0, 1515.9),
        (4, 5.517, 1.0854, 1043.3),
        (16, 7.591, 1.4271, 996.9),
        (64, 16.092, 2.7939, 920.7),
    ), (4,)),
    ("NVIDIA B300 MIG Qwen3-8B (4-bit AWQ) AWQ", (
        (1, 8.208, 1.0, 602.3),
        (4, 12.382, 1.0057, 401.6),
        (16, 12.99, 1.0286, 391.5),
        (64, 41.504, 1.1203, 133.4),
    ), (4, 64)),
    ("NVIDIA B300 MIG Qwen3-30B-A3B (MoE 4-bit) AWQ", (
        (1, 5.181, 1.0, 419.5),
        (4, 12.928, 2.3083, 388.1),
        (16, 19.24, 5.8146, 656.9),
        (64, 48.948, 10.4467, 463.9),
    ), (64,)),
    ("NVIDIA B300 MIG Llama-3-8B (BF16) BF16", (
        (1, 20.811, 1.0, 727.7),
        (4, 23.176, 1.0266, 670.8),
        (16, 31.618, 1.1329, 542.6),
    ), (16,)),
    ("NVIDIA L4 Qwen3-8B (4-bit AWQ) AWQ", (
        (1, 22.144, 1.0, 223.3),
        (4, 21.615, 1.0057, 230.0),
        (16, 22.978, 1.0286, 221.3),
        (64, 48.497, 1.1203, 114.2),
    ), (64,)),
    ("NVIDIA L4 Qwen3-30B-A3B (MoE 4-bit) AWQ", (
        (1, 9.876, 1.0, 220.1),
        (4, 18.003, 2.3083, 278.7),
        (16, 23.475, 5.8146, 538.4),
        (64, 54.527, 10.4467, 416.4),
    ), (64,)),
    ("NVIDIA L4 Llama-3-8B (BF16) BF16", (
        (1, 60.092, 1.0, 252.0),
        (4, 63.334, 1.0266, 245.5),
        (16, 70.639, 1.1329, 242.9),
    ), ()),
    ("Apple M5 Ultra Qwen3-8B (4-bit) Q4", (
        (1, 6.037, 1.0, 730.2),
        (4, 9.345, 1.1028, 520.2),
        (16, 12.03, 1.5138, 554.7),
        (32, 17.468, 2.0619, 520.3),
        (64, 26.063, 3.158, 534.1),
    ), (4,)),
    ("Apple M5 Ultra Qwen3-30B-A3B (MoE 4-bit) Q4", (
        (1, 4.818, 1.0, 376.0),
        (4, 9.474, 2.6522, 507.1),
        (16, 15.985, 7.0673, 800.9),
        (64, 30.352, 12.7951, 763.7),
    ), ()),
    ("Google TPU v6e Llama-3-8B (Q4) W4A8/W4A16", (
        (1, 3.73, 1.0, 1352.2),
        (4, 3.969, 1.0399, 1321.5),
        (16, 5.375, 1.1996, 1125.6),
        (64, 10.862, 1.8383, 853.6),
    ), (16, 64)),
    ("Google TPU v6e Llama-3-8B (Q4) W8A8", (
        (1, 6.513, 1.0, 1253.5),
        (4, 6.942, 1.0493, 1234.1),
        (16, 8.479, 1.2466, 1200.3),
        (64, 14.418, 2.0357, 1152.7),
    ), ()),
    ("Google TPU v6e Qwen3-8B (Q4) W4A8/W4A16", (
        (1, 3.805, 1.0, 1373.8),
        (4, 4.086, 1.0433, 1334.7),
        (16, 5.637, 1.2166, 1128.2),
        (64, 11.464, 1.9099, 870.9),
    ), (16, 64)),
    ("Google TPU v6e Qwen3-8B (Q4) W8A8", (
        (1, 6.506, 1.0, 1282.1),
        (4, 6.918, 1.0543, 1271.2),
        (16, 8.598, 1.2715, 1233.6),
        (64, 15.398, 2.1404, 1159.5),
    ), ()),
    ("Google TPU v6e Qwen3-30B-A3B (MoE Q4) W4A8", (
        (1, 2.868, 1.0, 631.7),
        (4, 4.794, 2.5411, 960.2),
        (16, 11.265, 6.6228, 1065.1),
        (64, 18.907, 11.0169, 1055.6),
    ), ()),
    ("Google TPU v6e Qwen3-30B-A3B (MoE Q4) W4A16", (
        (1, 4.901, 1.0, 369.6),
        (4, 9.293, 2.6522, 517.0),
        (16, 21.711, 7.0673, 589.7),
        (64, 35.195, 12.7951, 658.6),
    ), ()),
)


def test_atlas():
    hits = smooth = 0
    for name, rows, kinks in ATLAS:
        points = [ParetoPoint(b, t, bw, roof_latency_ms=r, label=name) for b, t, r, bw in rows]
        # The paired roofs win even when a different modeled slope is supplied.
        roof = RooflineParams(100, 20, 1e8, 1e6)
        report = detect_pareto_kinks(points, policy="envelope", roofline=roof)
        assert set(kinks) <= set(report.flagged_batches)
        if not kinks:
            assert not report.flagged_batches
        for i, p in enumerate(points[1:], 1):
            # Test each smooth step independently of any earlier unresolved cliff.
            pair = points[i-1:i+1]
            f = detect_pareto_kinks(pair, policy="envelope", roofline=roof).findings[1]
            assert f.excess_ratio == pytest.approx(report.findings[i].excess_ratio)
            if p.batch in kinks:
                hits += 1
                assert f.flagged and f.score >= 1 and f.excess_ratio > .12
            else:
                smooth += 1
                assert f.excess_ratio < .09 and not f.flagged, (name, p.batch)
        if "L4" in name and "MoE" in name:
            assert report.findings[-1].delta_ms == pytest.approx(12.34, abs=.02)
    assert (hits, smooth) == (12, 32)


def test_roofs_and_anchor():
    moe = RooflineParams(270, 108, 1e9, 4096, 1e10, .1, num_experts=128, top_k=8,
                         expert_ffn_bytes=1e8, shared_expert_bytes=2e8,
                         context=1024, kv_bytes_per_token=128, routing_mode="static_balanced")
    assert moe.traffic_bytes(4) == pytest.approx(1.2e9 + 29.123046875e8 + 4 * (4096 + 1024 * 128))
    assert replace(moe, routing_mode="upper_bound").traffic_bytes(4) > moe.traffic_bytes(4)
    for roof in (moe, RooflineParams(100, 1, 1e8, 0., 1e8), replace(moe, flops_per_token=1e11)):
        points = []
        for b in (1, 4, 16, 64, 128):
            time = 2.7 * roof.latency_ms(b)
            points.append(ParetoPoint(b, time, roof.traffic_bytes(b) / (time * 1e6)))
        assert not detect_pareto_kinks(points, roofline=roof, policy="envelope").flagged_batches
        points[1] = replace(points[1], latency_ms=points[1].latency_ms * 1.3,
                            bandwidth_gbs=points[1].bandwidth_gbs / 1.3)
        report = detect_pareto_kinks(points, roofline=roof, policy="envelope")
        assert report == detect_pareto_kinks(points, roofline=roof, policy="envelope",
                                             use_anchored_roof=False)
        assert report.flagged_batches == (4,)
        assert report.findings[1].normalized_bw_drop == pytest.approx(.3 / 1.3, abs=1e-12)
        if roof.traffic_aware:
            assert detect_pareto_kinks(points, roofline=roof) == report
        else:
            assert [f.regime for f in report.findings[1:]] == [
                "SUB_RIDGE", "RIDGE_CROSSING", "COMPUTE_BOUND", "COMPUTE_BOUND"]


def test_policy_and_cumulative_drift():
    pts = [ParetoPoint(b, t, 100 / t) for b, t in ((1, 1), (4, 1.2), (16, 1.21))]
    assert not detect_pareto_kinks(pts, policy="legacy").flagged_batches
    assert detect_pareto_kinks(pts, policy="envelope").findings[1].reason == "first_interval"
    drift = [ParetoPoint(b, t, 100 / t) for b, t in ((1, 1), (4, 1.08), (16, 1.1664))]
    f = detect_pareto_kinks(drift, policy="envelope").findings[-1]
    assert f.flagged and f.excess_env == pytest.approx(.1664)
    with pytest.raises(ValueError):
        detect_pareto_kinks(pts, policy="bad")
    for bad in (dict(context=True), dict(num_experts=1, top_k=2), dict(routing_mode="bad"),
                dict(kv_bytes_per_token=-1), dict(expert_ffn_bytes=math.inf)):
        with pytest.raises(ValueError):
            RooflineParams(1, 1, **bad)


VEC, MMA, NAX = ContractionFamily
MATRIX = ContractionSchedule(MMA, 8, 32, 64, 1, 4, stage_b="sram")
SPEC = ContractionSpec(4, 4096, 4096, CodecPackLayout("bf16"))
AWQ = replace(SPEC, rhs_layout=CodecPackLayout("awq_u4"), approx_firewall=False,
              numeric=family_numeric_contract(MMA, rtol=.01, ulp_limit=10))
HOIST = replace(MATRIX, hoist_zero_point=True, hoist_bias=128.)


def test_schedule_hooks():
    fields = dict(transpose_mn=True, hoist_zero_point=True, coissue_mode=CoissueMode.SAME_TG_HYBRID,
                  prologue_ops=("norm",), epilogue_ops=("rope",))
    s = replace(HOIST, cache_policy="cs_nc", **fields)
    assert ContractionSchedule.from_dict(json.loads(json.dumps(asdict(s)))) == s
    assert s.physical_mn == (32, 8)
    v = replace(MATRIX, family=VEC, stage_b="reg")
    assert replace(v, bm=16).dispatch_family is VEC
    for key, value in fields.items():
        with pytest.raises(ValueError, match="REG_VEC"):
            AWQ.validate_schedule(replace(v, **{key: value}))
        assert cs.native_rejection(SPEC, replace(MATRIX, **{key: value}), "sm89")
    for invalid in (dict(transpose_mn=1), dict(hoist_zero_point=0), dict(hoist_scope="row"),
                    dict(hoist_bias=-1), dict(hoist_bias=math.nan), dict(cache_policy="auto"),
                    dict(coissue_mode="none"), dict(prologue_ops=["norm"]), dict(epilogue_ops=("",))):
        with pytest.raises(ValueError):
            replace(s, **invalid)
    assert not cs.native_rejection(SPEC, MATRIX, "sm89")
    assert cs.native_rejection(AWQ, MATRIX, "sm89")


def test_transpose_and_mpp():
    transposed = replace(MATRIX, transpose_mn=True)
    for spec in (SPEC, AWQ, replace(SPEC, rhs_layout=CodecPackLayout("q4_g64")),
                 replace(SPEC, lhs_dtype="f16", rhs_layout=CodecPackLayout("fp16"))):
        spec.validate_schedule(transposed, atom_mnk=(16, 8, 16), arch="apple10")
    for codec in ("fp8", "nvfp4", "fp16"):
        with pytest.raises(ValueError):
            replace(SPEC, rhs_layout=CodecPackLayout(codec)).validate_schedule(transposed)
    for atom in ((64, 8, 16), (16, 16, 16), (16, 8, 128)):
        with pytest.raises(ValueError):
            SPEC.validate_schedule(transposed, atom_mnk=atom)
    for arch in ("apple10", "metal40", "metal41"):
        with pytest.raises(ValueError, match="MPP"):
            SPEC.validate_schedule(replace(MATRIX, bn=8), arch=arch)
        SPEC.validate_schedule(replace(MATRIX, bm=16), arch=arch)
        SPEC.validate_schedule(replace(MATRIX, bm=32, bn=8), arch=arch)


def test_hoist():
    AWQ.validate_schedule(HOIST)
    AWQ.validate_schedule(replace(HOIST, hoist_bias=0.))
    for lhs in ("fp16", "f16"):
        replace(AWQ, lhs_dtype=lhs).validate_schedule(replace(HOIST, hoist_bias=1024.))
        with pytest.raises(ValueError):
            replace(AWQ, lhs_dtype=lhs).validate_schedule(HOIST)
    for spec in (replace(AWQ, numeric=SPEC.numeric, approx_firewall=True),
                 replace(AWQ, numeric=replace(AWQ.numeric, rtol=1e-6)),
                 replace(AWQ, epilogue=EpilogueSpec("argmax_partial"), out_aux_dtype="i32"),
                 replace(AWQ, k=4095), replace(AWQ, rhs_layout=CodecPackLayout("q4_g64")),
                 *(replace(AWQ, numeric=family_numeric_contract(MMA, rtol=.01, **{name: "f16"}))
                   for name in ("reduce_dtype", "acc_dtype"))):
        with pytest.raises(ValueError):
            spec.validate_schedule(HOIST)
    with pytest.raises(ValueError):
        AWQ.validate_schedule(HOIST, order=OrderPolicy.EXACT)
    for bad in (dict(hoist_scope="none"), dict(hoist_bias=1024.), dict(hoist_bias=1.)):
        with pytest.raises(ValueError):
            AWQ.validate_schedule(replace(HOIST, **bad))


def test_expert_pricing():
    model = sparse_decoder(tiny=True, experts=64, max_batch=1, max_verify_m=1)
    region = next(r for r in fusion.fuse_model(model, enabled_rules=()).ops if r.pattern == "op:GroupedMoE")
    profile = load_fusion_cost_profile(resolve_profile("h100_sm90"))
    expected = math.ceil(98304 * expected_active_experts(4, 64, 2))
    for mode, total in (("upper_bound", 8 * 98304), ("static_balanced", expected),
                        ("exact_routed", 2 * 98304)):
        work = FusionWorkload(batch=4, expert_mode=mode, expert_counts=(4, 4) + (0,) * 62)
        fp = physical_footprint(region, work, None, profile)
        assert fp.io_accounting.compulsory_read_bytes == total
        if mode != "exact_routed":
            ops = hw.extract_hetero_ops(model, m=4, routing_mode=mode)
            assert next(o.weight_bytes_native for o in ops if o.op_kind == "GroupedMoE") == total
    assert FusionWorkload().expert_mode == "upper_bound"
    with pytest.raises(ValueError):
        FusionWorkload(expert_mode="worst")


@pytest.mark.parametrize("field,value", [
    ("barrier_drain_us", -1.), ("barrier_drain_us", math.nan), ("issue_us", math.inf),
    ("issue_us", -1), ("coherent_1tg_gbs", 0), ("cache_hit_override", -1),
    ("cache_hit_override", 1.1), ("wave_eff_override", 0), ("wave_eff_override", 1.1),
])
def test_invalid_overlay(field, value):
    with pytest.raises(ValueError):
        replace(SplitCostOverlay(0), **{field: value})


@pytest.mark.parametrize("value", [-1., math.nan, math.inf, True, None])
def test_invalid_serial_k_rate(value):
    with pytest.raises(ValueError):
        SplitCostOverlay(0., serial_k_us_per_4k=value)
    with pytest.raises(ValueError):
        hw.evaluate_split_k_cost(grid=1, cores=1, split_k=1, m=1, n=1, weight_bytes=1,
                                 t_tile_us=1., dram_read_gbs=1., serial_k_us_per_4k=value)


@pytest.mark.parametrize("k", [-1, True, 4096.])
def test_invalid_split_k_depth(k):
    with pytest.raises(ValueError):
        hw.evaluate_split_k_cost(grid=1, cores=1, split_k=1, m=1, n=1, weight_bytes=1,
                                 t_tile_us=1., dram_read_gbs=1., k=k)


def test_barrier_replacement():
    profile = load_fusion_cost_profile(resolve_profile("h100_sm90"))
    model = sparse_decoder(tiny=True, experts=64, max_batch=1, max_verify_m=1)
    region = next(r for r in fusion.fuse_model(model, enabled_rules=()).ops if r.pattern == "op:GroupedMoE")
    single = physical_footprint(region, FusionWorkload(), None, profile)
    split = replace(single, kernels=single.kernels * 2, intermediate_bytes=4096, split_k=2)
    before = price_realizations(split, single, profile)
    overlay = SplitCostOverlay(7., profile.sku, issue_us=.25)
    after = price_realizations(split, single, profile, split_overlay=overlay)
    assert after.fused_us == before.fused_us
    assert after.baseline_us - before.baseline_us == pytest.approx(7.25-profile.raw_barrier_us-profile.issue_us)
    with pytest.raises(ValueError, match="SKU"):
        price_realizations(split, single, profile, split_overlay=replace(overlay, sku_fingerprint="wrong"))


# A common 4096x4096 G128 AWQ projection with 64 output panels. The tile
# service time is a synthetic assumption, not a measured end-to-end time.
# Hold the unpack work fixed at 96 warp-us, plus .25 us per TG for setup.
# Four warps cover the small tile, eight cover the larger row tiles.
@pytest.mark.parametrize("cores,dram,l2,capacity,one_tg,alu,barrier,small_split", [
    pytest.param(18, 800.75, 1933.45, 15_859_712, 24.043, 8.65, .5, 4, id="b300-mig"),
    pytest.param(80, 1017.82, 2200., 128 << 20, 35., 32.95, 7.82, 1, id="m5-ultra"),
    pytest.param(58, 270., 1900., 50_331_648, 28., 27., .5, 4, id="l4"),
])
def test_split_sweep(cores, dram, l2, capacity, one_tg, alu, barrier, small_split):
    for b in range(1, 65):
        warps = min(8, max(4, 2 ** (b - 1).bit_length() // 4))
        costs = {s: hw.evaluate_split_k_cost(
            grid=64, cores=cores, split_k=s, m=b, n=4096, k=4096, alu_tops=alu,
            weight_bytes=4096**2 * (.5 + 2.5 / 128), replicated_input_bytes=8192*b,
            output_bytes=8192*b, working_set_bytes=4_900_000_000, l2_bytes=capacity,
            dram_read_gbs=dram, l2_gbs=l2, t_tile_us=96 / (warps*s) + .25,
            split_overlay=SplitCostOverlay(barrier, coherent_1tg_gbs=one_tg))
            for s in (1, 2, 4, 8)}
        if b <= 16 or b >= 32 or small_split == 1:
            assert min(costs, key=lambda s: costs[s].total_us) == (small_split if b <= 16 else 1)
        hit = capacity / 4.9e9
        for s, cost in costs.items():
            assert cost.serial_k_us == 0.
            assert cost.memory_gbs == pytest.approx(1 / (hit/l2 + (1-hit)/dram))
            assert cost.eta_wave == pytest.approx(64*s / (cores * math.ceil(64*s/cores)))
            assert cost.compute_us == pytest.approx(cost.waves * (96 / (warps*s) + .25))
            assert cost.barrier_us == (barrier if s > 1 else 0.)


# Stage 3 M5 Ultra, 36-layer cold replay. Estimate effective Q4 bandwidth
# independently from the two gate_up weights and the profiled body time.
@pytest.mark.parametrize("b,drain,rate,gate_up_us", [
    (4, .6, 62., 92.24), (16, .6, 62., 99.45),
    (32, 1.7, 69., 134.24), (64, 2., 96., 178.63),
])
def test_cold_dram_split_sweep(b, drain, rate, gate_up_us):
    target = cs.get_target_descriptor("m5_ultra_apple10")
    bm, bn = (16, 32) if b <= 16 else (b, 64)
    q4_bytes = .5 + 4 / 64
    dram = 2 * 4096 * 12288 * q4_bytes / (1000 * gate_up_us)
    for k, barrier, winner in ((4096, drain, 4), (12288, drain, 4), (256, 7.82, 1)):
        overlay = SplitCostOverlay(barrier, coherent_1tg_gbs=35., serial_k_us_per_4k=rate)
        costs = {}
        for s in (1, 2, 4, 8):
            cost = hw.evaluate_split_k_cost(
                grid=4096 // bn, cores=target.active_cores, split_k=s, m=b, n=4096, k=k,
                weight_bytes=k * 4096 * q4_bytes, replicated_input_bytes=2 * b * k,
                output_bytes=2 * b * 4096, working_set_bytes=4_900_000_000,
                dram_read_gbs=dram, l2_bytes=128 << 20, l2_gbs=target.l2_gbs,
                t_tile_us=2 * bm * bn * k / (s * target.matrix_tops_core * 1e6),
                alu_tops=target.valu_tops_core * target.active_cores, split_overlay=overlay)
            assert cost.serial_k_us == (k / 4096) * rate / s
            assert cost.body_us == max(cost.compute_us, cost.memory_us, cost.serial_k_us)
            costs[s] = cost.total_us
        assert all(costs[winner] < costs[s] for s in costs if s != winner)


def test_serial_k_floor_and_overlay_precedence():
    common = dict(grid=4, cores=1, split_k=2, m=4, n=64, weight_bytes=1000,
                  dram_read_gbs=1., t_tile_us=1., rho=.5)
    base = hw.evaluate_split_k_cost(**common)
    assert hw.evaluate_split_k_cost(**common, k=4096) == base
    assert hw.evaluate_split_k_cost(**common, serial_k_us_per_4k=62.) == base
    for rate, expected in ((0., 31.), (96., 48.)):
        cost = hw.evaluate_split_k_cost(**common, k=4096, serial_k_us_per_4k=62.,
                                        split_overlay=SplitCostOverlay(2., serial_k_us_per_4k=rate))
        assert cost.body_us == cost.serial_k_us == expected
        assert cost.total_us == expected + cost.join_us


def test_ltw_flip():
    common = dict(grid=8, cores=16, m=8, n=256, weight_bytes=1_000_000, dram_read_gbs=500,
                  t_tile_us=0., alu_tops=10, serial_drain_us=100, issue_us=200)
    one = hw.evaluate_split_k_cost(**common, split_k=1)
    overlay = SplitCostOverlay(0., issue_us=.2)
    split = hw.evaluate_split_k_cost(**common, split_k=2, split_overlay=overlay)
    gain = one.body_us - split.body_us
    threshold = gain - 2 * (2 * 8 * 256 * 4) / 500_000 - (8 * 256) / 1e7 - .2
    assert threshold > 0 and split.barrier_us == .2
    for offset in (-1e-6, 0., 1e-6):
        calibrated = replace(overlay, barrier_drain_us=threshold + offset)
        staged = hw.evaluate_split_k_cost(**common, split_k=2, split_overlay=calibrated)
        assert staged.total_us - one.total_us == pytest.approx(offset, abs=1e-12)
        ltw = hw.evaluate_split_k_cost(**common, split_k=2, join="ltw_slab", split_overlay=calibrated)
        assert ltw.barrier_us == 0 and ltw.workspace_us == pytest.approx(staged.workspace_us / 4)
        assert ltw.join_us < gain
        if offset > 0:
            assert ltw.join_us < gain < staged.join_us
    with pytest.raises(ValueError, match="SKU"):
        hw.evaluate_split_k_cost(**common, split_k=2, expected_sku="a",
                                 split_overlay=replace(overlay, sku_fingerprint="b"))


def test_solver_panels_and_overlay(monkeypatch):
    profile = REFERENCE_TARGET_PROFILES["m4_max_40c"]
    query = hw.WorkloadQuery(M=8, N=4096, K=4096, allowed_dtypes=("s8",), split_k_candidates=(2,))
    overlay = SplitCostOverlay(3., issue_us=.5, serial_k_us_per_4k=62.)
    widths = []
    candidate = hw._candidate

    def visit(*args, **kwargs):
        widths.append(args[6])
        return candidate(*args, **kwargs)

    monkeypatch.setattr(hw, "_candidate", visit)
    plan = hw.solve_hardware_plan(profile, query, split_overlay=overlay)
    assert widths[:5] == [64, 32, 16, 8, 128]
    assert plan.tile_n < 64
    assert plan.sync_mode == "two_stage" and dict(plan.rationale)["barrier_us"] == 3.5
    assert dict(plan.rationale)["serial_k_us"] == 31.
    changed = replace(profile.hw, sync=replace(profile.hw.sync, serial_drain_us=100., issue_us=99.))
    assert hw.solve_hardware_plan(changed, query, split_overlay=overlay).estimated_op_us == plan.estimated_op_us
    with pytest.raises(ValueError, match="SKU"):
        hw.solve_hardware_plan(profile, query, split_overlay=replace(overlay, sku_fingerprint="other"))


def test_exact_plan_rejects_zero_point_hoisting():
    knowledge = REFERENCE_TARGET_PROFILES["m5_ultra_80c"].hw
    query = hw.WorkloadQuery(allowed_dtypes=("s8",), order=OrderPolicy.EXACT)
    plan = hw.solve_hardware_plan(knowledge, query)
    assert dict(hw.check_hardware_guardrails(knowledge, plan, query))["G6_NO_EMULATED_CLIFF"]
    hoisted = replace(plan, hoist_zero_point=True)
    assert not dict(hw.check_hardware_guardrails(knowledge, hoisted, query))["G6_NO_EMULATED_CLIFF"]


def test_overlay_prices_padded_workspace():
    knowledge = REFERENCE_TARGET_PROFILES["m5_ultra_80c"].hw
    query = hw.WorkloadQuery(M=1, N=4096, K=4096, allowed_dtypes=("s8",), split_k_candidates=(2,))
    plan = hw.solve_hardware_plan(knowledge, query, split_overlay=SplitCostOverlay(1.))
    atom = next(a for a in knowledge.atoms if a.tag == plan.atom_tag)
    assert dict(plan.rationale)["workspace_bytes"] == hw._matrix_bytes(query, atom, plan.split_k, plan.layout)[2]


def test_schedule_merge_overlay():
    target = cs.get_target_descriptor("l4_sm89")
    vector = ContractionSchedule(VEC, 4, 64, 32, 4, 4)
    overlay = SplitCostOverlay(0., issue_us=.5)
    before = cs.estimate_schedule_cost(SPEC, vector, target, split_overlay=overlay)
    after = cs.estimate_schedule_cost(SPEC, vector, target,
                                      split_overlay=replace(overlay, barrier_drain_us=7.82))
    assert after.t_merge_us - before.t_merge_us == pytest.approx(7.82)
    assert after.total_us - before.total_us == pytest.approx(7.82)
    single = cs.estimate_schedule_cost(SPEC, replace(vector, split_k=1), target, split_overlay=overlay)
    assert single.t_merge_us == 0
    # Force the serial floor above the existing memory and compute estimates.
    slow = replace(overlay, serial_k_us_per_4k=1000.)
    limited = cs.estimate_schedule_cost(SPEC, vector, target, split_overlay=slow)
    assert limited.total_us == pytest.approx(target.issue_us + 250. + before.t_merge_us)
    assert cs.build_cache_key(SPEC, target, split_overlay=slow)[0] != cs.build_cache_key(
        SPEC, target, split_overlay=overlay)[0]


def test_serial_k_floor_uses_longest_partition():
    target = cs.get_target_descriptor("l4_sm89")
    spec = replace(SPEC, k=12288)
    vector = ContractionSchedule(VEC, 4, 64, 32, 4, 4)
    overlay = SplitCostOverlay(1., serial_k_us_per_4k=1000.)
    cost = cs.estimate_schedule_cost(spec, vector, target, split_overlay=overlay)
    # The padded tree assigns 4096 K elements to the longest split.
    assert cost.total_us == pytest.approx(target.issue_us + 1000. + cost.t_merge_us)


@pytest.mark.parametrize("issue", [None, 0., .5])
def test_overlay_keeps_single_active_partition_merge(issue):
    target = cs.get_target_descriptor("l4_sm89")
    spec = replace(SPEC, k=32)
    vector = ContractionSchedule(VEC, 4, 64, 32, 2, 4)
    overlay = SplitCostOverlay(3., issue_us=issue, serial_k_us_per_4k=1000.)
    cost = cs.estimate_schedule_cost(spec, vector, target, split_overlay=overlay)
    assert cost.split_k_traffic_bytes == 2 * spec.m * spec.n * 4
    workspace_us = cost.split_k_traffic_bytes / (1000 * target.dram_gbs)
    assert cost.t_merge_us == pytest.approx(3. + (target.issue_us if issue is None else issue) + workspace_us)
    assert cost.total_us == pytest.approx(target.issue_us + 1000. * 32 / 4096 + cost.t_merge_us)


def test_autotune_overlay_receipts_round_trip():
    target = cs.get_target_descriptor("l4_sm89")
    overlay = SplitCostOverlay(7., issue_us=.5)
    candidates = [cs.ScheduleCandidate(ContractionSchedule(VEC, 4, 64, 32, 2, 4))]
    specs = {b: replace(SPEC, m=b) for b in (1, 4)}
    options = dict(cache=cs.MicroAutotuneCache(), candidates=candidates, split_overlay=overlay)
    receipts = {}
    for b, spec in specs.items():
        tuned = cs.autotune_contraction(spec, target, timer_fn=lambda _: (200_000, cs.CompilerResourceReport(32, 0, 0)),
                                        **options)
        assert tuned.winner.t_merge_us >= 7.5
        hit = cs.autotune_contraction(spec, target, timer_fn=pytest.fail, **options)
        assert hit.cache_hit and hit.winner == tuned.winner
        receipts[b] = tuned.receipts
    report = cs.evaluate_pareto_envelope(specs, target, roofline=RooflineParams(270, 108, 32e6),
        candidates_by_batch={b: candidates for b in specs}, receipts_by_batch=receipts, split_overlay=overlay)
    assert [p.measured_us for p in report.points] == [200, 200]


def test_cache_and_wave_overrides():
    common = dict(grid=64, cores=58, split_k=1, m=4, n=4096, weight_bytes=1e7,
                  t_tile_us=3., dram_read_gbs=270., working_set_bytes=4.9e9,
                  l2_gbs=1900., l2_bytes=50_331_648, coherent_1tg_gbs=28.)
    cost = hw.evaluate_split_k_cost(**common)
    assert cost.eta_mem == pytest.approx(64 / (58 + cost.memory_gbs / 28))
    assert cost.eta_wave == pytest.approx(64 / 116)
    calibrated = hw.evaluate_split_k_cost(**common, split_overlay=SplitCostOverlay(
        0., cache_hit_override=1., wave_eff_override=.8))
    assert calibrated.memory_gbs == pytest.approx(1900.)
    assert calibrated.eta_mem == calibrated.eta_wave == .8
    assert hw.evaluate_split_k_cost(**dict(common, l2_gbs=200.)).memory_gbs == pytest.approx(200.)


def test_coissue_and_scope():
    assert hw.coissue_overlap_frac(.98, 0., 0., .13, .98) == pytest.approx(.870)
    assert hw.coissue_overlap_frac(.98, 0., 0., .303, .98) == pytest.approx(.697)
    assert hw.coissue_overlap_frac(.98, 1., .9, .13, .98) == 0.
    assert hw.coissue_overlap_frac(.98, 0., 0., .13, .98, False) == 0.
    knowledge = replace(REFERENCE_TARGET_PROFILES["m5_ultra_80c"].hw, schedule_arch="apple10")
    q = hw.WorkloadQuery(allowed_dtypes=("s8",))
    plan = hw.solve_hardware_plan(knowledge, q)

    def scope(p, execution_scope="uniform"):
        return dict(hw.check_hardware_guardrails(knowledge, p, q, execution_scope=execution_scope))[
            "G4c_MPP_EXECUTION_SCOPE"]

    assert scope(plan) and scope(replace(plan, transpose_mn=True, tile_m=32, tile_n=8))
    assert not scope(replace(plan, tile_m=8, tile_n=8))
    assert not scope(plan, "if (sg<4) execution_simdgroups<4>")
    knowledge = replace(knowledge, schedule_arch=None)
    assert not scope(plan, "divergent")


def test_measured_envelope_retry():
    target = cs.get_target_descriptor("l4_sm89")
    roof = RooflineParams(270, 108, 32e6)
    specs = {b: replace(SPEC, m=b) for b in (1, 4, 16)}
    basic = cs.ScheduleCandidate(ContractionSchedule(VEC, 4, 64, 32, 1, 4))
    alternate = cs.ScheduleCandidate(replace(basic.schedule, bn=16, split_k=2))

    def timing(c, us):
        return cs.TimingReceipt(c.schedule_id, median_ns=us*1000, family=c.schedule.family)

    timings = {1: [timing(basic, 200)], 4: [timing(basic, 300)], 16: [timing(basic, 212)]}
    choices = {b: [basic] for b in specs}
    unresolved = cs.evaluate_pareto_envelope(specs, target, roofline=roof,
        candidates_by_batch=choices, receipts_by_batch=timings)
    assert not unresolved.continuity_ok and unresolved.kink_report.flagged_batches == (4,)
    assert dict(unresolved.wave49_record.excess_us_by_batch)[4] == pytest.approx(100.)
    timings[4].append(timing(alternate, 205))
    result = cs.evaluate_pareto_envelope(reversed(specs.values()), target, roofline=roof,
        candidates_by_batch=choices, receipts_by_batch=timings)
    assert isinstance(result, cs.ParetoEnvelopeReport) and result.continuity_ok
    assert result.retried_batches == (4,)
    assert result.points[0] == unresolved.points[0]
    assert result.points[1].winner.candidate == alternate
    assert [p.measured_us for p in result.points] == [200, 205, 212]
    record = result.wave49_record
    assert isinstance(record, Wave49KinkRecord) and record.kink_report == result.kink_report
    assert all(isinstance(k, StructuralKnobs) for b, k in record.knobs_by_batch)
    assert dict(record.knobs_by_batch)[4].sync_mode == "two_stage"
    assert set(e.schedule.bn for e in result.points[1].fallbacks) >= {8, 16, 32, 64, 128}
    json.dumps(asdict(record), allow_nan=False)


def test_registered_implementation_is_exact_and_resource_checked():
    target = cs.get_target_descriptor("l4_sm89")
    roof = RooflineParams(270, 108, 1e7)
    specs = [replace(AWQ, m=1), AWQ]
    transformed = replace(HOIST, transpose_mn=True, cache_policy="cs_nc", epilogue_ops=("norm",))
    special = cs.ScheduleCandidate(transformed, implementation_id="fused", is_approximate=True)
    registration = cs.RegisteredImplementation(target.name, AWQ.digest(), special, "m16n8", (16, 8, 16))
    registered = replace(target, registered_implementations=(registration,))
    fallback = cs.ScheduleCandidate(ContractionSchedule(VEC, 4, 32, 32, 1, 4))
    overlay = SplitCostOverlay(1.)
    assert cs.build_cache_key(AWQ, target)[0] != cs.build_cache_key(AWQ, target, split_overlay=overlay)[0]
    assert cs.build_cache_key(AWQ, target)[0] != cs.build_cache_key(AWQ, registered)[0]
    assert cs.native_rejection(AWQ, transformed, registered.arch)

    def run(t, strict=False, report=None):
        receipts = {b: [cs.TimingReceipt(fallback.schedule_id, median_ns=200_000),
                        cs.TimingReceipt(special.schedule_id, median_ns=180_000, family=MMA,
                                         compiler_report=report)] for b in (1, 4)}
        return cs.evaluate_pareto_envelope(specs, t, roofline=roof, strict_ulp=strict,
            candidates_by_batch={b: [fallback, special] for b in receipts}, receipts_by_batch=receipts,
            split_overlay=overlay)

    assert run(target).points[1].winner.candidate == fallback
    result = run(registered)
    assert result.points[0].winner.candidate == fallback
    assert result.points[1].knobs.atom_tag == "m16n8" and result.points[1].knobs.hoist_zero_point
    assert run(registered, True).points[1].winner.candidate == fallback
    assert run(registered, report=cs.CompilerResourceReport(32, 4, 0)).points[1].winner.candidate == fallback


def test_no_accelerator_modules():
    assert "torch" not in sys.modules and "mlx" not in sys.modules
