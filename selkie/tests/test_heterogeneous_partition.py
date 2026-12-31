"""Offline platform validation against the Stage 1 measurements and an exact oracle."""
from collections import Counter
from dataclasses import FrozenInstanceError, replace
from itertools import product
import json
from math import ceil
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import selkie
from selkie.cli import main
from selkie.lower import hw_solver
from selkie.model_sim import backend_for_profile, simulate_model, state_slot_bytes, weight_pack_bytes
from selkie.sim import SelkieSim, chain_cout_shards, predict_column_shard
from selkie.target import (EngineLink, HETEROGENEOUS_PROFILES, HardwareProfile,
                           REFERENCE_TARGET_PROFILES, load_hardware_profile)


PROFILE = load_hardware_profile()
HW = PROFILE.knowledge
HOST, ACCEL = HW.engines
POOL, LAW = HOST.pool[0], ACCEL.chain[0]
MODELS = ("qwen4_mtp", "qwen4_35b_a3b", "llama3_8b", "qwen3_30b_a3b")
CHECKS = {"hetero.H1_CAPABILITY", "hetero.H2_PRECISION", "hetero.H3_SRAM_RESIDENCY",
          "hetero.H4_ZERO_GPU", "hetero.H5_RAM_BUDGET", "hetero.H6_DEPENDENCY_ORDER"}


def _linear(i, *, m=256, k=3072, n=3072, **changes):
    op = selkie.HeteroOp(f"projection.{i}", "Linear", "dense", m, n, k, "bf16", 2*k*n,
                         2*m*k, 2*m*n, preds=(i-1,) if i else ())
    return replace(op, **changes)


def _partition(ops, hw=HW, **options):
    return selkie.partition_heterogeneous(
        ops, engines=hw.engines, fabric=hw.fabric, links=hw.links, m=ops[0].M,
        allow_fp16_promotion=True, **options)


def test_platform_json_schema_and_legacy_compatibility():
    assert len(REFERENCE_TARGET_PROFILES) == 9
    assert PROFILE.platform_id not in REFERENCE_TARGET_PROFILES
    assert HETEROGENEOUS_PROFILES["m5_ultra_cpu_ane"] == PROFILE
    assert load_hardware_profile("m5_ultra_cpu_ane") == PROFILE
    assert PROFILE.bindings[1].placement == "dual_unbound"
    assert PROFILE.gpu_used is False
    for record in (PROFILE, HW, *HW.engines, *HW.links, POOL, LAW, *HOST.gathers,
                   *HOST.gemm_tops, HW.fabric, *PROFILE.bindings, *HW.points):
        data = json.loads(json.dumps(record.to_dict(), allow_nan=False))
        copy = type(record).from_dict(data)
        assert copy == record and hash(copy) == hash(record)
        with pytest.raises(ValueError):
            type(record).from_dict(dict(data, spurious=1))
    with pytest.raises(FrozenInstanceError):
        HW.schema_rev = 2
    with pytest.raises(TypeError):
        HETEROGENEOUS_PROFILES["extra"] = PROFILE
    for record, edits in (
        (HW, dict(schema_rev=2)), (HW, dict(engines=(HOST,))),
        (HW, dict(links=(HW.links[0],)*2)), (HW, dict(links=(EngineLink(0, 2, 0., 0., True),))),
        (HW.fabric, dict(retention=(1.1, 0.5))), (HW.fabric, dict(cap_gbs=float("inf"))),
        (HOST, dict(pool=(POOL, POOL))), (HOST, dict(instances=True)),
        (HOST.gemm_tops[0], dict(tops=0.)), (HOST.gathers[0], dict(asymptotic_gbs=-1.)),
        (POOL, dict(workers=(32, 12))), (LAW, dict(depths=(1, 1))),
        (LAW, dict(hot_weight_bytes=LAW.hot_live_bytes + 1)),
        (LAW, dict(dma_overlap_eff=float("nan"))), (PROFILE, dict(bindings=())),
        (PROFILE.bindings[1], dict(placement="auto")),
    ):
        with pytest.raises(ValueError):
            replace(record, **edits)
    with pytest.raises(ValueError):
        HardwareProfile.from_dict(dict(PROFILE.to_dict(), gpu_used=True))


def test_engine_gpu_flags_roundtrip_and_legacy_default():
    legacy = PROFILE.to_dict()
    for engine in legacy["knowledge"]["engines"]:
        assert engine.pop("uses_gpu") is False
    assert HardwareProfile.from_dict(legacy) == PROFILE
    with pytest.raises(ValueError):
        replace(HOST, uses_gpu=1)
    with pytest.raises(ValueError):
        replace(PROFILE, gpu_used=0)
    gpu = replace(ACCEL, uses_gpu=True)
    hw = replace(HW, engines=(HOST, gpu))
    with pytest.raises(ValueError, match="gpu_used"):
        replace(PROFILE, knowledge=hw)
    for prefix in ("metal", "cuda", "rocm", "gpu", "vulkan"):
        binding = replace(PROFILE.bindings[1], backend=prefix.upper() + "_test")
        bindings = (PROFILE.bindings[0], binding)
        with pytest.raises(ValueError, match="GPU"):
            replace(PROFILE, bindings=bindings)
        valid = replace(PROFILE, bindings=bindings, knowledge=hw, gpu_used=True)
        assert HardwareProfile.from_dict(valid.to_dict()) == valid
        # A declaration on a different engine cannot cover this binding.
        with pytest.raises(ValueError, match="GPU"):
            replace(valid, knowledge=replace(HW, engines=(replace(HOST, uses_gpu=True), ACCEL)))


@pytest.mark.parametrize("backend", ["cuda_cute", "tpu_pallas"])
def test_explicit_component_probes_do_not_change_discovery(monkeypatch, backend):
    from selkie.backends import apple_ane, cpu_sme
    from selkie.probe import SyntheticProbeDriver, get_probe_driver, register_probe_driver

    monkeypatch.setattr(selkie._hardware, "_DRIVERS", {"synthetic": SyntheticProbeDriver})
    monkeypatch.setattr(selkie._hardware, "_AVAILABILITY", {})
    default = SyntheticProbeDriver()
    register_probe_driver("synthetic", lambda: default)
    for component, name, factory in ((cpu_sme, "cpu_sme", "CpuSmeProbeDriver"),
                                     (apple_ane, "apple_ane", "AppleAneProbeDriver")):
        driver = SyntheticProbeDriver()
        monkeypatch.setattr(component, "available", lambda: True)
        monkeypatch.setattr(component, factory, lambda d=driver: d)
        selkie._register_target(name)
        assert get_probe_driver(name) is driver
    assert get_probe_driver("auto") is default
    preferred = SyntheticProbeDriver()
    register_probe_driver(backend, lambda: preferred)
    assert get_probe_driver("auto") is preferred


def test_anonymous_platform_has_identical_plan_and_timeline():
    bindings = tuple(replace(b, backend=f"renamed.{i}",
                             endpoints=tuple(f"port.{i}.{j}" for j in range(len(b.endpoints))))
                     for i, b in enumerate(PROFILE.bindings))
    renamed = replace(PROFILE, platform_id="renamed", bindings=bindings)
    spec = selkie.llama3_8b(layers=2)
    original, expected = selkie.simulate_platform(spec, PROFILE, m=512, phase="prefill")
    plan, report = selkie.simulate_platform(spec, renamed, m=512, phase="prefill")
    assert report.platform_id == renamed.platform_id
    assert plan == original and plan.plan_digest == original.plan_digest
    assert report == expected
    ops = (_linear(0), _linear(1))
    assert _partition(ops).plan_digest == _partition(
        tuple(replace(op, op_id=str(i)) for i, op in enumerate(ops))).plan_digest
    assert _partition(ops).plan_digest != _partition((ops[0], _linear(1, n=4096))).plan_digest


@pytest.mark.parametrize("backend", [b.backend for b in PROFILE.bindings])
def test_soc_architecture_alone_cannot_enable_sparse_moe_overlay(backend):
    p = REFERENCE_TARGET_PROFILES["m5_ultra_80c"]
    p = replace(p, key=replace(p.key, backend=backend))
    assert backend_for_profile(p) == backend
    assert not simulate_model(selkie.qwen3_30b_a3b(), p).used_calibrated_draft


def test_extraction_preserves_repeated_visits_and_slot_hazards():
    spec = selkie.qwen3_30b_a3b()
    ops = selkie.extract_hetero_ops(spec, m=4)
    assert [op.op_id for op in ops] == [node.op_id for node in spec.ops]
    producers, writers = {}, {}
    for i, (op, node) in enumerate(zip(ops, spec.ops, strict=True)):
        assert all(0 <= p < i for p in op.preds)
        assert {producers[x] for x in node.inputs if x in producers} <= set(op.preds)
        assert {writers[x] for x in node.state_reads + node.state_writes if x in writers} <= set(op.preds)
        producers.update((t.name, i) for t in node.outputs)
        writers.update((s, i) for s in node.state_writes)
    assert writers
    assert any(op.dynamic_routing and op.active_experts > 0 for op in ops)


def _exhaustive_serial(ops, hw):
    """Enumerate all contiguous groupings and placements on a warm, single-lane fixture."""
    host, accel = hw.engines
    law = accel.chain[0]
    links = {(link.src, link.dst): link.sync_us for link in hw.links}
    best = float("inf")
    for splits in product((False, True), repeat=len(ops) - 1):
        ends = [0, *(i+1 for i, cut in enumerate(splits) if cut), len(ops)]
        groups = list(zip(ends, ends[1:]))
        for assignment in product((0, 1), repeat=len(groups)):
            owner, cost = {}, 0.
            for (i, j), engine in zip(groups, assignment, strict=True):
                group = ops[i:j]
                if engine == 0:
                    if j-i > 1:
                        break
                    cost += SelkieSim.predict_pool_op(host, ops[i])["us"]
                else:
                    # Every interior output must flow only to the following projection.
                    if any(ops[t+1].preds != (t,) or ops[t+1].K != ops[t].N
                           or ops[t+1].M != ops[t].M
                           or any(t in later.preds for later in ops[t+2:])
                           for t in range(i, j-1)):
                        break
                    if j-i > law.max_layers or any(
                        op.dynamic_routing or op.stateful_recurrent or not op.fp16_safe
                        or op.requires_fp32_range for op in group
                    ):
                        break
                    cost += SelkieSim.predict_chain_region(
                        accel, group, spatial_bucket=law.spatial[0])["us"]
                for p in {p for op in group for p in op.preds if p < i}:
                    if owner[p] != engine:
                        cost += links[owner[p], engine]
                        cost += 2 * ops[p].act_out_bytes / (1000 * hw.fabric.cast_gbs)
                owner.update((idx, engine) for idx in range(i, j))
            else:
                best = min(best, cost)
    return best


@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("reverse_us", [13., 3000.])
def test_exact_dp_against_all_fusions_and_placements(residual, reverse_us):
    host = replace(HOST, pool=(replace(POOL, spin_us=1e6),))
    accel = replace(ACCEL, instances=1, chain=(replace(LAW, max_layers=2, spatial=(256,)),))
    hw = replace(HW, engines=(host, accel),
                 links=(EngineLink(0, 1, 7., 1., True), EngineLink(1, 0, reverse_us, 2., True)))
    ops = (_linear(0, dynamic_routing=True), _linear(1), _linear(2),
           _linear(3, stateful_recurrent=True, preds=(1, 2) if residual else (2,)),
           _linear(4, requires_fp32_range=True))
    plan = _partition(ops, hw, allow_chunk_pipeline=False, allow_column_sharding=False)
    assert plan.estimated_us == pytest.approx(_exhaustive_serial(ops, hw))
    fused = any(r.op_indices == (1, 2) and r.engine_idx == 1 for r in plan.program.regions)
    assert fused == (reverse_us == 13. and not residual)
    if reverse_us == 13.:
        assert len(plan.program.boundaries) == 2 + int(residual)
        assert all(b.cast_needed for b in plan.program.boundaries)
    else:
        assert all(r.engine_idx == 0 for r in plan.program.regions)


def test_residency_and_automatic_column_subtiling():
    op = _linear(0, m=512, k=4096, n=14336)
    assert SelkieSim.predict_chain_region(ACCEL, (op,), spatial_bucket=512)["sram_spilled"]
    plan = _partition((op,))
    region, = plan.program.regions
    assert region.engine_idx == 1 and region.cout_shards > 1
    assert not region.sram_spilled
    assert ceil(op.weight_bytes_native / (region.cout_shards * region.instances)) <= LAW.hot_weight_bytes
    cost = SelkieSim.predict_chain_region(
        ACCEL, (op,), spatial_bucket=region.spatial_bucket, instances=region.instances,
        async_depth=region.async_depth, cout_shards=region.cout_shards)
    assert not cost["sram_spilled"] and cost["us"] == pytest.approx(region.estimated_us)


@pytest.mark.parametrize("invalid", ["parallel", "wrong_width", "external_user"])
def test_chain_candidates_and_guards_reject_invalid_fusion(invalid):
    ops = (_linear(0), _linear(1, preds=() if invalid == "parallel" else (0,),
                               k=2048 if invalid == "wrong_width" else 3072),
           _linear(2, preds=(0, 1) if invalid == "external_user" else (1,)))
    links = {(link.src, link.dst): link for link in HW.links}
    first = next(hw_solver._candidates(ops, HW.engines, HW.fabric, True, False, False,
                                       hw_solver._last_uses(ops), links))
    assert any(r.engine_idx == 1 for r in first)
    assert all(r.op_indices == (0,) for r in first)
    # Replay a forged plan independently of candidate generation.
    regions = (selkie.HeteroRegion(0, 1, (0, 1), "chain", 256),
               selkie.HeteroRegion(1, 0, (2,), "host"))
    program = selkie.HeteroProgram("invalid fusion", ops, regions, (), 0, 0, 0, 256, 1)
    checks = hw_solver._hetero_checks(program, HW.engines, HW.fabric, True, links)
    assert set(checks.failures) & {"hetero.H1_CAPABILITY", "hetero.H6_DEPENDENCY_ORDER"}


def test_chain_output_split_duplicates_prefix_while_spatial_twins_split_chunks():
    sp = 256
    prefix = _linear(0, k=2048, n=3072, m=sp)
    final = _linear(1, k=3072, n=4096, m=sp)
    predict = SelkieSim.predict_chain_region
    split = predict(ACCEL, (prefix, final), instances=2, spatial_bucket=sp)
    assert not split["sram_spilled"]
    traffic = (2*prefix.weight_bytes_native + final.weight_bytes_native
               + 2*prefix.act_in_bytes + final.act_out_bytes)
    assert split["memory_us"] == pytest.approx(traffic / (1000 * LAW.async_dual_dram_gbs))
    work = 2*sp * (prefix.K*prefix.N + final.K*final.N/2)
    assert split["compute_us"] == pytest.approx(work / (LAW.hot_tops_per_instance * 1e6))
    chunks = tuple(replace(op, M=2*sp) for op in (prefix, final))
    twin = predict(ACCEL, chunks, instances=2, spatial_bucket=sp, cout_shards=2)
    solo = predict(ACCEL, (prefix, final), spatial_bucket=sp, cout_shards=2)
    assert twin["chunks"] == 2 and not twin["sram_spilled"]
    assert twin["compute_us"] == pytest.approx(solo["compute_us"])
    traffic = 2 * (prefix.weight_bytes_native + final.weight_bytes_native
                   + prefix.act_in_bytes + final.act_out_bytes)
    assert twin["memory_us"] == pytest.approx(traffic / (1000 * LAW.async_dual_dram_gbs))


def test_decode_is_dependent_and_chunk_depth_is_bounded():
    single = _linear(0, m=1)
    direct = SelkieSim.predict_chain_region(ACCEL, (single,))
    deep = SelkieSim.predict_chain_region(ACCEL, (single,), async_depth=4)
    assert deep["async_depth"] == 1 and deep["us"] == pytest.approx(direct["us"])
    # The receipt sampled depths 1, 2 and 4. Exercise depth 3 independently.
    for depth in (1, 2, 3, 4):
        cost = SelkieSim.predict_chain_region(ACCEL, (_linear(0, m=96),),
                                              spatial_bucket=32, async_depth=depth)
        assert cost["async_depth"] == min(depth, 3)


def _emit_graph(block, sp, instances):
    """Exercise MIL tile and concatenation checks without packing the weight blob."""
    from selkie.backends.apple_ane.mil_emit import _Graph

    split = instances == 2 and ceil(block[0].M / sp) == 1
    last = block[-1].N
    pivot = (last // 128) * 64
    widths = (pivot, last - pivot) if split else (last,)
    for width in widths:
        graph = _Graph(block[0].K, sp, LAW.hot_live_bytes)
        x = "x"
        for i, op in enumerate(block):
            n = width if i == len(block) - 1 else op.N
            x = graph.conv(x, np.broadcast_to(np.float16(0), (n, op.K)))
        assert graph.peak <= LAW.hot_live_bytes


def test_logits_concat_exceeds_sram_even_with_small_convolution_tiles():
    logits = _linear(0, k=4096, n=128256, m=512, family="lm_head")
    block = (logits,)
    with pytest.raises(ValueError, match="concat"):
        _emit_graph(block, 128, 2)
    for sp in (128, 512):
        with pytest.raises(ValueError, match="concat"):
            chain_cout_shards(ACCEL, block, spatial_bucket=sp, instances=2)
        cost = SelkieSim.predict_chain_region(ACCEL, block, spatial_bucket=sp,
                                              instances=2, cout_shards=64)
        assert cost["sram_spilled"]


def test_prefill_selected_chains_are_emittable_and_logits_stay_on_host():
    plan, _ = selkie.simulate_platform(selkie.llama3_8b(), PROFILE, m=512, phase="prefill")
    emitted = 0
    head = False
    for region in plan.program.regions:
        block = tuple(plan.program.ops[i] for i in region.op_indices)
        if any(op.family == "lm_head" for op in block):
            assert region.mode == "host"
            head = True
        if region.engine_idx == 1:
            assert all(op.preds == (i-1,) for i, op in zip(region.op_indices[1:], block[1:]))
            _emit_graph(block, region.spatial_bucket, region.instances)
            emitted += 1
    assert head and emitted


@pytest.mark.parametrize("depth", [2, 4])
def test_async_single_instance_uses_available_bandwidth_after_first_request(depth):
    op = _linear(0, k=4096, n=3584, m=32*8)
    cost = SelkieSim.predict_chain_region(ACCEL, (op,), spatial_bucket=32,
                                          async_depth=depth, instances=1, cout_shards=2)
    traffic = op.weight_bytes_native + 2*32*(op.K + op.N)
    assert cost["latency_us"] >= LAW.async_dispatch_us + traffic/(1000*LAW.single_dram_gbs)
    assert cost["memory_us"] == pytest.approx(8*traffic/(1000*LAW.async_dual_dram_gbs))
    assert LAW.single_dram_gbs < cost["demand_gbs"] <= LAW.async_dual_dram_gbs


def test_shared_bandwidth():
    shared = SelkieSim.shared_fabric_contention
    for demands in ((493.7, 0.), (0., 252.3)):
        gamma, rates = shared(demands, HW.fabric)
        assert gamma == 1. and rates == demands
    gamma, (host, accel) = shared((493.7, 252.3), HW.fabric)
    assert gamma == pytest.approx(.855, abs=1e-4)
    assert host + accel == pytest.approx(493.7 + HW.fabric.marginal_conc_kappa * 252.3)
    assert (host, accel) == pytest.approx((407.9, 229.9), abs=.1)
    gamma, rates = shared((50., 1000.), replace(HW.fabric, cap_gbs=600.))
    assert sum(rates) == pytest.approx(600.) and rates[0] <= 50.
    assert gamma == pytest.approx(600 / 1050)


def test_stage_one_measurements_and_holdout():
    # Supply only laws to the predictors. The packaged table also stores
    # the observations so CI needs neither the original probe files nor SDKs.
    rows = [p.to_dict() for p in HW.points]
    assert Counter(p.metric for p in HW.points) == dict(
        chain_us=34, async_us=12, gather_us=15, gemm_us=2, fabric_gbs=1)
    assert {(p.axes[0], p.axes[2]) for p in HW.points if p.metric == "gather_us"} == set(
        product(("q4_g64", "nvfp4", "w8a8"), (1, 4, 8, 16, 32)))
    assert {p.axes[1] for p in HW.points if p.metric == "async_us"} == {1, 2, 4}
    assert {p.axes[0] for p in HW.points if p.metric == "chain_us"} == {1, 4, 12}
    assert [p.values[0] for p in HW.points if p.metric == "fabric_gbs"] == [637.8455525742245]
    laws_only = replace(HW, points=())
    overall = selkie.evaluate_platform_mape(laws_only, rows)
    held = tuple(row for row in rows if row["grade"] == "heldout")
    subset = selkie.evaluate_platform_mape(laws_only, held)
    assert overall["n_points"] == 64 and subset["n_points"] == 13
    for result in (overall, subset):
        assert result["passed"] and 0 < result["overall_mape_pct"] < 10., result
        assert result["max_err_pct"] >= result["overall_mape_pct"]
    bad = dict(held[0], values=[held[0]["values"][0] * 10])
    assert not selkie.evaluate_platform_mape(laws_only, [bad])["passed"]


def _check_plan(plan, report):
    assert report.gpu_used is False and report.fits_ram
    assert report.wall_ms > 0 and report.speedup_vs_host == pytest.approx(report.solo_host_ms / report.wall_ms)
    assert report.tok_per_s == pytest.approx(1000 * report.e_l / report.wall_ms)
    assert len(report.region_costs_us) == len(plan.program.regions)
    assert set(dict(plan.guardrails.checks)) == CHECKS and plan.guardrails.passed
    assert all(not r.sram_spilled for r in plan.program.regions)
    assert tuple(i for r in plan.program.regions for i in r.op_indices) == tuple(range(len(plan.program.ops)))


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("m", [1, 512, 2048])
def test_builtin_projections(model, m, reference_model):
    spec = reference_model(model)
    phase = "decode" if m == 1 else "prefill"
    plan, report = selkie.simulate_platform(spec, PROFILE, phase=phase, m=m)
    _check_plan(plan, report)
    assert report.m == m and report.e_l == m and spec.max_verify_m <= 8
    assert plan.program.total_weight_bytes == sum(weight_pack_bytes(spec))
    assert plan.program.state_bytes == state_slot_bytes(spec, ctx=2048)
    if model == "llama3_8b":
        if phase == "decode":
            assert any(r.mode == "column_shard" for r in plan.program.regions)
            assert report.overlap_ms > 0 and report.speedup_vs_host > 1.15
            assert all(r.async_depth == 1 for r in plan.program.regions)
        else:
            if m > LAW.spatial[-1]:
                assert any(r.mode == "pipeline" and r.async_depth > 1 for r in plan.program.regions)
                assert report.overlap_ms > 0.
            assert report.speedup_vs_host > 3.
    baseline, solo = selkie.simulate_platform(spec, PROFILE, phase=phase, m=m, allow_fp16_promotion=False)
    _check_plan(baseline, solo)
    assert all(r.engine_idx == 0 and not r.shard_fractions for r in baseline.program.regions)
    assert solo.accel_busy_ms == 0 and solo.speedup_vs_host == pytest.approx(1.)
    assert report.solo_host_ms == pytest.approx(solo.wall_ms)


@pytest.mark.parametrize("model,codec", tuple(product(MODELS, ("q4_g64", "nvfp4"))))
def test_no_low_bit_upcast_on_decode(model, codec, reference_model):
    plan, report = selkie.simulate_platform(reference_model(model), PROFILE, codec_override=codec)
    _check_plan(plan, report)
    assert any(op.weight_codec == codec for op in plan.program.ops)
    assert report.accel_busy_ms == report.overlap_ms == 0.
    assert all(r.mode == "host" for r in plan.program.regions)


def test_verify_limit_and_accepted_tokens():
    spec = selkie.llama3_8b()
    plan, report = selkie.simulate_platform(spec, phase="verify", m=4, e_l=2.5)
    _check_plan(plan, report)
    assert report.e_l == plan.program.e_l == 2.5
    for args in (dict(m=512), dict(phase="verify", m=9), dict(m=1, e_l=2), dict(ctx=0),
                 dict(m=True), dict(phase="other"), dict(phase="prefill", m=spec.max_len+1)):
        with pytest.raises(ValueError):
            selkie.simulate_platform(spec, **args)


def test_digest_tracks_final_acceptance_and_extrapolation():
    spec = selkie.llama3_8b(layers=1)
    plan, _ = selkie.simulate_platform(spec, phase="verify", m=4, e_l=2.5)
    other, _ = selkie.simulate_platform(spec, phase="verify", m=4, e_l=4.)
    projected = other.with_workload(HW, e_l=4., extrapolated=True)
    prompt, report = selkie.simulate_platform(spec, phase="prefill", m=512)
    assert replace(plan.program, e_l=4.) == other.program
    assert replace(other.program, extrapolated=True) == projected.program
    assert report.extrapolated and prompt.program.extrapolated and prompt.program.e_l == 512.
    assert len({p.plan_digest for p in (plan, other, projected)}) == 3
    for p in (plan, other, projected, prompt):
        assert p.plan_digest == hw_solver._plan_digest(p.program, HW.engines, HW.fabric, HW.links)


def test_cli(capsys):
    def run(*args):
        assert main([*args, "--json"]) == 0
        return json.loads(capsys.readouterr().out)

    # Exercise the module entry point once. Keep the matrix in process.
    result = json.loads(subprocess.check_output(
        [sys.executable, "-B", "-m", "selkie", "doctor", "--json"],
        cwd=Path(__file__).resolve().parents[2],
    ))
    label = f"Heterogeneous platform {PROFILE.platform_id}"
    assert result["ok"] and result["checks"][label]["verdict"] == "✓"
    platform = ("--platform", PROFILE.platform_id)
    assert HardwareProfile.from_dict(run("probe", *platform)) == PROFILE
    args = ("sim", "llama3_8b", *platform, "--phase", "prefill", "--m", "512")
    result = run(*args)
    assert result["gpu_used"] is False and result["speedup_vs_host"] > 3.
    assert result["phase"] == "prefill" and result["m"] == 512
    assert result["guardrails"] == dict.fromkeys(CHECKS, True)
    assert run(*args, "--no-fp16-promotion")["accel_busy_ms"] == 0
    assert run(*args, "--allow-fp16-promotion") == result
    assert main(["probe", *platform]) == 0
    assert "dual_unbound" in capsys.readouterr().out
    assert main(list(args)) == 0
    assert "0% GPU" in capsys.readouterr().out


@pytest.mark.parametrize("links", [(), HW.links])
@pytest.mark.parametrize("spin_us", [500., 1e6])
def test_cut_cost_is_lock_cast_and_conditional_wake_only(spin_us, links):
    pool = replace(POOL, spin_us=spin_us)
    hw = replace(HW, engines=(replace(HOST, pool=(pool,)), ACCEL), links=links)
    ops = (_linear(0, fp16_safe=False), _linear(1, k=4096, n=14336),
           _linear(2, fp16_safe=False))
    plan = _partition(ops, hw, allow_chunk_pipeline=False)
    assert len(plan.program.boundaries) == 2
    handoff = 0.
    for edge in plan.program.boundaries:
        cost = (0. if links else HW.fabric.iosurf_lock_us) + 2*edge.nbytes/(1000*HW.fabric.cast_gbs)
        assert edge.exposed_us == pytest.approx(cost)
        handoff += cost
    report = SelkieSim.simulate_heterogeneous(plan.program, hw)
    assert 500 < report.accel_busy_ms * 1000 < 1e6
    if spin_us == 500:
        handoff += pool.cold_wake_us
    assert report.boundary_ms == pytest.approx(handoff / 1000)
    assert report.wall_ms * 1000 == pytest.approx(sum(report.region_costs_us) + handoff)
    assert report.wall_ms * 1000 == pytest.approx(plan.estimated_us)


def test_depth_does_not_multiply_total_dual_bandwidth():
    op = _linear(0, k=4096, n=3584, m=32*11)
    timing = SelkieSim.predict_chain_region(ACCEL, (op,), spatial_bucket=32,
                                           async_depth=4, instances=2)
    assert timing["chunks"] == 11
    assert timing["us"] >= 11*op.weight_bytes_native / (1000*LAW.async_dual_dram_gbs)
    assert timing["demand_gbs"] <= LAW.async_dual_dram_gbs
    serial = SelkieSim.predict_chain_region(ACCEL, (replace(op, stateful_recurrent=True),),
                                           spatial_bucket=32, async_depth=4, instances=2)
    assert serial["async_depth"] == 1 and serial["us"] > timing["us"]


def test_invalid_dependency_and_over_budget_plan():
    with pytest.raises(ValueError, match="hetero.H6_DEPENDENCY_ORDER"):
        _partition((_linear(0, preds=(1,)), _linear(1)))
    hw = replace(HW, fabric=replace(HW.fabric, ram_bytes=1))
    plan = _partition((_linear(0),), hw)
    assert plan.guardrails.failures == ("hetero.H5_RAM_BUDGET",)
    assert not SelkieSim.simulate_heterogeneous(plan.program, hw).fits_ram


def test_worker_tiers_and_gather_crossover():
    small = _linear(0, m=1, k=256, n=256)
    assert SelkieSim.predict_pool_op(HOST, small)["workers"] == 12
    large = _linear(0, m=1)
    wide = SelkieSim.predict_pool_op(HOST, large, workers=36)
    assert POOL.workers == (12, 24)
    assert wide["workers"] == 24 and wide["barrier_us"] == POOL.barrier_wide_us
    assert {p.axes[-1] for p in HW.points if p.metric == "gemm_us"} == {36}
    moe = replace(large, op_kind="GroupedMoE", family="moe", weight_codec="w8a8",
                  active_experts=8, total_experts=128, dynamic_routing=True)
    gather = SelkieSim.predict_pool_op(HOST, replace(moe, M=4))
    matrix = SelkieSim.predict_pool_op(HOST, replace(moe, M=5))
    assert gather["workers"] == 24 and gather["startup_us"] > gather["barrier_us"]
    assert matrix["workers"] == 24 and matrix["startup_us"] == matrix["barrier_us"]


@pytest.mark.parametrize("direction", [0, 1])
def test_column_shard_prices_each_directed_link_and_fallback(direction):
    op = _linear(0, m=1, k=4096, n=14336)
    fwd, rev = HW.links
    zero = predict_column_shard(HOST, ACCEL, op, HW.fabric, fwd_link=fwd, rev_link=rev)
    fallback = predict_column_shard(HOST, ACCEL, op, HW.fabric)
    cast_bytes = op.act_in_bytes + op.act_out_bytes * zero["accel_fraction"]
    assert zero["boundary_us"] == pytest.approx(2*cast_bytes/(1000*HW.fabric.cast_gbs))
    assert fallback["us"] - zero["us"] == pytest.approx(2*HW.fabric.iosurf_lock_us)
    plan = _partition((op,))
    assert plan.program.regions[0].mode == "column_shard"
    assert plan.estimated_us == pytest.approx(zero["us"])
    assert _partition((op,), replace(HW, links=())).estimated_us == pytest.approx(fallback["us"])
    links = tuple(replace(link, sync_us=10000.) if i == direction else link
                  for i, link in enumerate(HW.links))
    slow = replace(HW, links=links)
    cost = predict_column_shard(HOST, ACCEL, op, HW.fabric, fwd_link=links[0], rev_link=links[1])
    assert cost["us"] - zero["us"] == pytest.approx(10000.)
    replay = SelkieSim.simulate_heterogeneous(plan.program, slow)
    assert replay.wall_ms * 1000 == pytest.approx(cost["us"])
    rerouted = _partition((op,), slow)
    assert rerouted.program.regions[0].mode == "host"
    assert zero["us"] < rerouted.estimated_us < cost["us"]


def test_column_shard_enforces_both_compute_floors():
    op = _linear(0, m=1, k=4096, n=14336)
    slow_accel = replace(ACCEL, chain=(replace(LAW, hot_tops_per_instance=.001),))
    slow_host = replace(HOST, gemm_tops=tuple(replace(r, tops=.001) for r in HOST.gemm_tops))
    cost = predict_column_shard(slow_host, slow_accel, op, HW.fabric)
    cols = round(cost["accel_fraction"] * op.N)
    assert cost["host_us"] >= 2 * op.M * op.K * (op.N-cols) / 1000
    assert cost["accel_us"] >= 2 * LAW.spatial[0] * op.K * cols / (1000*ACCEL.instances)
    slow = replace(HW, engines=(HOST, slow_accel))
    assert _partition((op,), slow).program.regions[0].mode == "host"


def test_integer_only_pool_cannot_execute_bf16_linear():
    engine = replace(HOST, dots=("s8/s8/s32",),
                     gemm_tops=tuple(rate for rate in HOST.gemm_tops if rate.key == "s8_s32"))
    hw = replace(HW, engines=(engine,), links=(), points=(),
                 fabric=replace(HW.fabric, retention=(1.,)))
    op = _linear(0)
    for unsupported in (engine, replace(engine, dots=HOST.dots), replace(engine, gemm_tops=HOST.gemm_tops)):
        with pytest.raises(ValueError, match="compatible dot"):
            SelkieSim.predict_pool_op(unsupported, op)
        with pytest.raises(ValueError, match="H2_PRECISION"):
            _partition((op,), replace(hw, engines=(unsupported,)))
    assert _partition((replace(op, weight_codec="s8"),), hw).guardrails.passed


@pytest.mark.parametrize("mode", ["host", "chain", "column_shard", "unused"])
def test_gpu_guard_and_report_depend_on_selected_resources(mode):
    host = replace(HOST, uses_gpu=mode == "host")
    accel = replace(ACCEL, uses_gpu=mode != "host")
    hw = replace(HW, engines=(host, accel))
    op = _linear(0, k=4096, n=14336, m=512 if mode == "chain" else 1,
                 fp16_safe=mode not in ("host", "unused"))
    plan = _partition((op,), hw, allow_chunk_pipeline=False)
    assert plan.program.regions[0].mode == ("host" if mode == "unused" else mode)
    report = SelkieSim.simulate_heterogeneous(plan.program, hw)
    assert report.gpu_used == (mode != "unused")
    assert plan.guardrails.failures == (() if mode == "unused" else ("hetero.H4_ZERO_GPU",))


def test_pipeline_and_shard_controls():
    spec = selkie.llama3_8b(layers=2)
    serial, _ = selkie.simulate_platform(spec, allow_column_sharding=False)
    assert all(not r.shard_fractions for r in serial.program.regions)
    options = dict(m=2048, phase="prefill")
    direct, baseline = selkie.simulate_platform(spec, allow_chunk_pipeline=False, **options)
    streamed, report = selkie.simulate_platform(spec, **options)
    assert all(r.async_depth == 1 for r in direct.program.regions)
    assert any(r.async_depth > 1 for r in streamed.program.regions)
    assert report.wall_ms <= baseline.wall_ms
    assert report.wall_ms == pytest.approx(
        report.cpu_busy_ms + report.accel_busy_ms - report.overlap_ms + report.boundary_ms)


def test_column_pair_overlaps_an_independent_engine_and_prices_three_way_contention():
    links = (EngineLink(0, 1, 10000., 0., True), EngineLink(1, 0, 10000., 0., True),
             EngineLink(0, 2, 0., 0., True), EngineLink(2, 0, 0., 0., True))
    fabric = replace(HW.fabric, retention=(.826, .911, .911), marginal_conc_kappa=1.)
    hw = replace(HW, engines=(HOST, ACCEL, ACCEL), links=links, fabric=fabric, points=())
    op = _linear(0, m=1, k=4096, n=14336)
    pair = _partition((op,), hw)
    region, = pair.program.regions
    assert region.mode == "column_shard" and region.shard_engine_idx == 2
    isolated = SelkieSim.simulate_heterogeneous(pair.program, hw)
    assert isolated.per_engine_ms[1] == 0 and isolated.per_engine_ms[2] > 0
    assert isolated.wall_ms * 1000 == pytest.approx(pair.estimated_us)
    independent = _linear(1, m=1, k=4096, n=2048, preds=())
    standalone = SelkieSim.predict_chain_region(ACCEL, (independent,), spatial_bucket=32)
    program = replace(pair.program, ops=(op, independent),
                      regions=(region, selkie.HeteroRegion(1, 1, (1,), "chain", 32)),
                      total_weight_bytes=op.weight_bytes_native + independent.weight_bytes_native)
    free = SelkieSim.simulate_heterogeneous(program, hw)
    assert free.wall_ms == pytest.approx(max(isolated.wall_ms, standalone["us"]/1000))
    assert free.overlap_ms > free.wall_ms
    limited = replace(hw, fabric=replace(fabric, cap_gbs=520.))
    congested = SelkieSim.simulate_heterogeneous(program, limited)
    assert congested.wall_ms > free.wall_ms
    assert all(b > a for a, b in zip(free.per_engine_ms, congested.per_engine_ms, strict=True))
    for report in (free, congested):
        assert report.wall_ms == pytest.approx(
            sum(report.per_engine_ms) - report.overlap_ms + report.boundary_ms)


def test_three_engine_shared_fabric_partition_and_sim():
    """Verify arbitrary N-engine (3-engine) partitioning & shared-fabric contention."""
    wide_pool = replace(
        HOST,
        cores_each=80,
        pool=(replace(POOL, workers=(32, 64, 80), reserve=0, dram_read_gbs=840.0,
                      dram_write_gbs=760.0, dram_rw_gbs=780.0, fast_tier_gbs=840.0,
                      barrier_fast_us=0.5, barrier_wide_us=1.0),),
        gemm_tops=tuple(replace(r, tops=r.tops * 12.0) for r in HOST.gemm_tops),
    )
    fabric3 = replace(HW.fabric, cap_gbs=1228.8, retention=(0.826, 0.911, 0.88))
    links3 = (
        *HW.links,
        EngineLink(0, 2, 12.0, 2.0, True),
        EngineLink(2, 0, 12.0, 2.0, True),
        EngineLink(1, 2, 20.0, 4.0, True),
        EngineLink(2, 1, 20.0, 4.0, True),
    )
    hw3 = selkie.PlatformKnowledge(1, fabric3, (HOST, ACCEL, wide_pool), links3, ())
    gamma, rates = SelkieSim.shared_fabric_contention((493.7, 252.3, 840.0), fabric3)
    assert sum(rates) <= fabric3.cap_gbs + 1e-6 and 0 < gamma < 1.0 and len(rates) == 3

    ops = (
        _linear(0, m=1, k=256, n=256, dynamic_routing=True),
        _linear(1, m=256, k=4096, n=4096, preds=(0,)),
        _linear(2, m=256, k=4096, n=4096, preds=(1,)),
    )
    plan = selkie.partition_heterogeneous(
        ops, engines=hw3.engines, fabric=hw3.fabric, links=hw3.links, m=256,
        allow_fp16_promotion=True, allow_column_sharding=False)
    assert plan.guardrails.passed
    report = SelkieSim.simulate_heterogeneous(plan.program, hw3, platform_id="three_engine_test")
    assert len(report.per_engine_ms) == 3
    assert report.wall_ms > 0 and report.speedup_vs_host > 1.0
    # Engine 2 (wide_pool) handles the heavy dense layers faster than Engine 0 (HOST).
    assert any(r.engine_idx == 2 for r in plan.program.regions)


def test_spatial_replication_first_chunk_latency_and_incomplete_wave():
    # Direct check on Llama-3 512-token Gate/Up/Down at sp=128 (spatial replicas).
    gate512 = _linear(0, m=512, k=4096, n=14336)
    g_shards = chain_cout_shards(ACCEL, (gate512,), spatial_bucket=128, instances=2)
    g_cost = SelkieSim.predict_chain_region(
        ACCEL, (gate512,), spatial_bucket=128, instances=2, async_depth=4, cout_shards=g_shards)
    single_gate_floor = 2 * 128 * 4096 * 14336 / (LAW.hot_tops_per_instance * 1e6)
    assert g_cost["latency_us"] >= LAW.async_dispatch_us + single_gate_floor - 1e-6
    assert g_cost["chunk_durations"][0] == pytest.approx(g_cost["latency_us"])
    assert sum(g_cost["chunk_durations"]) == pytest.approx(g_cost["us"])

    # Full platform simulation at M=1024 selects multi-chunk spatial pipelines.
    plan, _ = selkie.simulate_platform(selkie.llama3_8b(layers=1), PROFILE, m=1024, phase="prefill")
    checked = 0
    for region in plan.program.regions:
        if region.engine_idx != 1 or region.instances <= 1:
            continue
        block = tuple(plan.program.ops[i] for i in region.op_indices)
        chunks = ceil(block[0].M / region.spatial_bucket)
        if chunks < region.instances:
            continue
        timing = SelkieSim.predict_chain_region(
            ACCEL, block, spatial_bucket=region.spatial_bucket,
            instances=region.instances, async_depth=region.async_depth,
            cout_shards=region.cout_shards)
        single_floor = sum(2 * region.spatial_bucket * op.K * op.N / (LAW.hot_tops_per_instance * 1e6)
                           for op in block)
        dispatch = LAW.sync_dispatch_us if timing["async_depth"] == 1 else LAW.async_dispatch_us
        assert timing["latency_us"] >= dispatch + single_floor - 1e-6
        if region.mode == "pipeline":
            assert timing["chunk_durations"][0] == pytest.approx(timing["latency_us"])
            assert sum(timing["chunk_durations"]) == pytest.approx(timing["us"])
        checked += 1
    assert checked >= 5

    op3 = _linear(0, m=384, k=4096, n=14336)
    op4 = _linear(0, m=512, k=4096, n=14336)
    shards = chain_cout_shards(ACCEL, (op4,), spatial_bucket=128, instances=2)
    sync3 = SelkieSim.predict_chain_region(ACCEL, (op3,), spatial_bucket=128,
                                           instances=2, async_depth=1, cout_shards=shards)
    sync4 = SelkieSim.predict_chain_region(ACCEL, (op4,), spatial_bucket=128,
                                           instances=2, async_depth=1, cout_shards=shards)
    assert sync3["us"] == pytest.approx(2 * sync3["latency_us"])
    assert sync4["us"] == pytest.approx(sync3["us"])
    pipe3 = SelkieSim.predict_chain_region(ACCEL, (op3,), spatial_bucket=128,
                                           instances=2, async_depth=4, cout_shards=shards)
    pipe4 = SelkieSim.predict_chain_region(ACCEL, (op4,), spatial_bucket=128,
                                           instances=2, async_depth=4, cout_shards=shards)
    assert pipe3["us"] > pipe3["latency_us"] + 2 * LAW.async_submit_floor_us
    assert pipe4["us"] - pipe3["us"] == pytest.approx(LAW.async_submit_floor_us)


def test_unaligned_output_split_rejected_across_solver_guards_and_emitter():
    from selkie.backends.apple_ane.mil_emit import emit_sharded_pair

    op = _linear(0, m=256, k=4096, n=4097)
    plan = _partition((op,), allow_chunk_pipeline=False)
    assert plan.guardrails.passed
    for region in plan.program.regions:
        if region.engine_idx == 1 and region.instances > 1:
            assert ceil(op.M / region.spatial_bucket) >= region.instances
    with pytest.raises(ValueError, match="aligned shards"):
        chain_cout_shards(ACCEL, (op,), spatial_bucket=256, instances=2)
    with pytest.raises(ValueError, match="aligned shards"):
        SelkieSim.predict_chain_region(ACCEL, (op,), spatial_bucket=256, instances=2)
    with pytest.raises(ValueError, match="aligned shards"):
        emit_sharded_pair([np.zeros((4097, 64), np.float16)], spatial=256, shard_mode="cout")
    forged = selkie.HeteroProgram(
        "bad_split", (op,), (selkie.HeteroRegion(0, 1, (0,), "chain", 256, 1, 2, 1),),
        (), op.weight_bytes_native, 0, 0, 256, 1)
    checks = hw_solver._hetero_checks(forged, HW.engines, HW.fabric, True)
    assert not checks.passed and "hetero.H1_CAPABILITY" in checks.failures


def test_cli_gpu_display_derives_from_profile_and_report(capsys, monkeypatch):
    import argparse
    from selkie import cli, model_sim, target as target_mod

    gpu_host = replace(HOST, uses_gpu=True)
    gpu_hw = replace(HW, engines=(gpu_host, ACCEL))
    gpu_profile = replace(PROFILE, platform_id="gpu_test_platform", gpu_used=True, knowledge=gpu_hw)

    monkeypatch.setattr(target_mod, "load_hardware_profile", lambda name: gpu_profile)
    cli._probe(argparse.Namespace(platform="gpu_test_platform", force=False, cache_dir=None,
                                  list_targets=False, json=False, target="auto"))
    probe_out = capsys.readouterr().out
    assert "GPU active" in probe_out and "0% GPU" not in probe_out

    spec = selkie.llama3_8b(layers=1)
    plan, rep = selkie.simulate_platform(spec, gpu_profile, phase="decode", m=1)
    monkeypatch.setattr(model_sim, "simulate_platform", lambda *a, **kw: (plan, rep))
    cli._simulate_platform(argparse.Namespace(
        model="llama3_8b", platform="gpu_test_platform", phase="decode", m=1, ctx=2048,
        el=1.0, codec=None, promotion=True, kv_codec=None, allow_extrapolation=False, json=False))
    sim_out = capsys.readouterr().out
    assert "GPU active" in sim_out and "0% GPU" not in sim_out
