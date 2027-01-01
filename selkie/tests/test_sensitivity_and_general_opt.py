"""Offline integration checks for whole-model simulation, search and reporting."""
from dataclasses import replace
from functools import cache
from itertools import count
import json
from math import isfinite
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import pytest

import selkie
from selkie import cli, model_sim
from selkie.cli import main
from selkie.schedule import NVIDIA_ARCHES, load_nvidia_table
from selkie.sim import load_metal4_overlay
from selkie.target import CalibrationCoeffs, REFERENCE_TARGET_PROFILES
from selkie.target import SYNTHETIC_M5U_PROFILE as P


LLAMA, QWEN3, QWEN4 = MODELS = ("llama3_8b", "qwen3_30b_a3b", "qwen4_35b_a3b")
ALL_MODELS = (*MODELS, "qwen4_mtp")
SPARSE_MOE, DRAFT = QWEN3, "shortlist_decoder"
CODECS = ("bf16", "w8a8", "w4a8", "mxfp8", "q4_g64", "nvfp4")
M5, CUDA, V5, V6 = "m5_ultra_80c", "h100_sm90", "tpu_v5e_1", "tpu_v6e_1"
SMALL_MACS = ("m5_pro_20c", "m4_pro_20c")
CHIPS = selkie.ALL_PROJECTION_CHIPS
FAMILIES = {"dense", "moe", "attention", "deltanet", "ple", "norm_act", "lm_head", "overheads"}
_model = cache(selkie.build_model_spec)


def _json(report):
    return json.loads(json.dumps(report.to_dict(), allow_nan=False))


def _warm_ms(call):
    call()
    samples = []
    for _ in range(7):
        start = perf_counter_ns()
        call()
        samples.append(perf_counter_ns() - start)
    return median(samples) / 1e6


@pytest.mark.parametrize("name", ALL_MODELS)
@pytest.mark.parametrize("chip", CHIPS)
def test_simulation_accounting(name, chip):
    spec = _model(name)
    result = selkie.simulate_model(spec, chip)
    assert (result.model_name, result.target_sku) == (spec.name, chip)
    assert all(isfinite(t) and t > 0 for t in (
        result.gpu_ms_per_round, result.wall_ms_per_round, result.tok_per_s))
    parts = dict(result.breakdown)
    assert len(result.breakdown) == 8
    assert parts == {key: getattr(result, key) for key in FAMILIES}
    assert sum(parts.values()) == pytest.approx(result.gpu_ms_per_round, abs=1e-12)
    profile = selkie.resolve_profile(chip)
    unified = result.host_weight_bytes if profile.key.arch.startswith("apple") else 0
    assert result.peak_ram_bytes == result.weight_bytes + unified + result.state_bytes + result.scratch_bytes
    assert result.ram_budget_bytes == 9 * profile.ram_bytes // 10
    assert result.fits_ram is (result.peak_ram_bytes <= result.ram_budget_bytes)
    oom = chip == V5 and name not in (DRAFT, "qwen4_mtp")
    assert result.fits_ram is not oom
    if chip == V5 and name in (SPARSE_MOE, QWEN3, QWEN4):
        assert 16 <= result.peak_ram_bytes / (1 << 30) < 19
    assert _json(result)["tok_per_s"] == result.tok_per_s


@pytest.mark.parametrize("m,accepted", [(1, 1.), (4, 2.4), (8, 2.8)])
def test_calibrated_sparse_moe(m, accepted):
    from selkie.model_sim import calibrated_draft_profile
    with calibrated_draft_profile(_model(SPARSE_MOE)):
        coeffs = CalibrationCoeffs(P.key, host_us=(("full", 200.), ("greedy", 37.)))
        expected = selkie.SelkieSim(P, coeffs).simulate_round(m, 2048, "greedy", accepted)
        result = selkie.simulate_model(_model(SPARSE_MOE), P, m=m, ctx=2048, e_l=accepted, coeffs=coeffs)
        assert result.used_calibrated_draft
        assert result.host_us == 37.
        assert result.gpu_ms_per_round == expected["gpu_ms_per_round"]
        assert result.wall_ms_per_round == expected["wall_ms_per_round"]
        assert result.tok_per_s == expected["wall_tok_s"]
        assert result.gpu_tok_per_s == expected["gpu_tok_s"]


@pytest.mark.parametrize("runtime", ["m4_direct", "direct_m4", "hybrid_icb4"])
def test_metal4_model_clocks(runtime):
    from selkie.model_sim import calibrated_draft_profile
    with calibrated_draft_profile(_model(SPARSE_MOE)):
        overlay = load_metal4_overlay()
        if runtime == "direct_m4":
            overlay["runtimes"]["m4_direct"]["host_us"]["4"]["greedy"] = 72.
        expected = selkie.SelkieSim(P, runtime=runtime, metal4_overlay=overlay).simulate_round(
            4, 2048, "greedy", 2.)
        for model in (SPARSE_MOE, LLAMA):
            result = selkie.simulate_model(_model(model), P, m=4, e_l=2., runtime=runtime,
                                           metal4_overlay=overlay)
            assert result.host_us == expected["host_us"]
            assert sum(dict(result.breakdown).values()) == pytest.approx(result.gpu_ms_per_round)
            assert result.wall_ms_per_round == pytest.approx(result.gpu_ms_per_round + result.host_us / 1000)
            if model == SPARSE_MOE:
                assert result.wall_ms_per_round == pytest.approx(expected["wall_ms_per_round"])


def test_sparse_moe_calibration_is_single_batch_only():
    from selkie.model_sim import calibrated_draft_profile
    with calibrated_draft_profile(_model(SPARSE_MOE)):
        coeffs = CalibrationCoeffs(P.key, host_us=(("full", 200.), ("greedy", 37.)))
        options = dict(m=8, ctx=2048, e_l=2.8, coeffs=coeffs)
        single = selkie.simulate_model(_model(SPARSE_MOE), P, **options)
        batched = selkie.simulate_model(selkie.qwen3_30b_a3b(max_batch=4), P, **options)
        assert single.used_calibrated_draft and not batched.used_calibrated_draft
        assert batched.gpu_ms_per_round > single.gpu_ms_per_round
        # Hold the pricing model fixed to isolate the cost of the larger batch.
        generic = selkie.simulate_model(_model(SPARSE_MOE), P, use_calibrated_draft=False, **options)
        assert batched.gpu_ms_per_round > generic.gpu_ms_per_round


def test_reject_dependent_draft_and_lm_head_overlap():
    with pytest.raises(ValueError, match="dependent"):
        selkie.simulate_model(_model(DRAFT), M5, concurrent_pairs=(("lm_head", "draft"),))


def test_verification_bounds():
    spec = _model(LLAMA)
    with pytest.raises(ValueError):
        selkie.simulate_model(spec, P, m=1, e_l=10)
    with pytest.raises(ValueError):
        selkie.sensitivity(spec, P, m=1, e_l=10)
    with pytest.raises(ValueError):
        selkie.optimize(spec, P, m=64)
    with pytest.raises(ValueError):
        selkie.optimize(spec, P, ctx=spec.max_len + 1)
    with pytest.raises(ValueError):
        selkie.optimize(spec, P, speculative_ms=(1, 64))


@pytest.mark.parametrize("outside", [dict(m=8), dict(ctx=4097)])
def test_extrapolation_requires_opt_in(outside):
    spec = _model(QWEN4)
    with pytest.raises(ValueError):
        selkie.simulate_model(spec, P, **outside)
    assert selkie.simulate_model(spec, P, **outside, allow_extrapolation=True).extrapolated
    assert not selkie.simulate_model(spec, P, allow_extrapolation=True).extrapolated
    assert selkie.sensitivity(spec, P, **outside).baseline.extrapolated


def test_qwen4_extrapolated_width_is_diagnostic_only():
    matrix = selkie.cross_chip_projection(m=8, chips=(M5,))
    assert {name for name in MODELS if matrix.get(name, M5).extrapolated} == {QWEN4}
    report = selkie.sensitivity(_model(QWEN4), M5)
    lever = next(x for x in report.algorithmic_levers if x.name == "speculative_m" and x.perturbed_value == 8)
    assert "exceeds model limit M=4" in lever.delta_label
    proposal = next(x for x in report.next_20pct_table if x.required_change == lever.delta_label)
    assert not proposal.feasible


def test_qwen4_memory_pools():
    spec = _model(QWEN4)
    small, large, tpu = (selkie.simulate_model(spec, chip)
                         for chip in ("m5_pro_20c", "m5_max_40c", V6))
    assert small.fits_ram and large.fits_ram and tpu.fits_ram
    assert small.host_weight_bytes == tpu.host_weight_bytes == 0
    assert small.peak_ram_bytes / (1 << 30) == pytest.approx(18.525, abs=.001)


def test_qwen4_index_storage_rounds_up_to_whole_blocks():
    spec = _model(QWEN4)
    fixed = sum(s.nbytes for s in spec.state_slots if s.kind not in ("kv_linear", "index_blocks"))
    kv_row = sum(s.nbytes // spec.max_len for s in spec.state_slots if s.kind == "kv_linear")
    block = sum(s.nbytes // s.shape[1] for s in spec.state_slots if s.kind == "index_blocks")
    assert block > 0
    assert model_sim.state_slot_bytes(spec, ctx=5) == fixed + 5 * kv_row + 2 * block


def test_decode_latency_ranges():
    draft = selkie.simulate_model(_model(DRAFT), P, m=8)
    target = selkie.simulate_model(_model(QWEN4), P, m=1)
    assert .5 <= draft.gpu_ms_per_round <= 1.5
    assert 5 <= target.gpu_ms_per_round <= 18
    assert .15 <= target.gpu_ms_per_round / len(_model(QWEN4).visits) <= .45


@pytest.mark.parametrize("chip", [V5, V6])
def test_tpu_stages_and_ple_overlap(chip, monkeypatch):
    profile = selkie.resolve_profile(chip)
    assert not profile.ltw_enabled and not profile.tpu.ltw_enabled
    sim = selkie.SelkieSim(profile)
    stages = []
    prepare = selkie.SelkieSim.prepare_tpu_stages

    def capture(self, batch):
        batch = tuple(batch)
        stages.extend(batch)
        return prepare(self, batch)

    monkeypatch.setattr(selkie.SelkieSim, "prepare_tpu_stages", capture)
    # Use a distinct width and context so earlier projections cannot supply cached stages.
    spec = _model(QWEN4)
    m = 3
    exposed, hidden = (selkie.simulate_model(spec, profile, m=m, ctx=2019, ple_overlap_us=us)
                       for us in (0., 70.))
    assert stages and all(isinstance(stage, selkie.TpuStage) for stage in stages)
    assert all(dict(sim.check_tpu_guardrails(stage).checks)["G5_TPU"] for stage in stages)
    assert "host_ple_prefetch" not in {stage.family for stage in stages}
    with pytest.raises(ValueError, match="G5_TPU"):
        sim.tpu_stage_cost(replace(stages[0], family="ltw"))
    assert exposed.overheads == hidden.overheads
    assert exposed.host_weight_bytes == hidden.host_weight_bytes == 0
    assert exposed.peak_ram_bytes == exposed.weight_bytes + exposed.state_bytes + exposed.scratch_bytes


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("chip", [M5, V6])
def test_warm_simulation(name, chip):
    spec = _model(name)
    assert _warm_ms(lambda: selkie.simulate_model(spec, chip)) < 2


@pytest.mark.parametrize("settings,failure", [
    (dict(k_per_call=64), None),
    (dict(manual_k_loop=True, k_per_call=64), "G9"),
    (dict(manual_k_loop=True, k_per_call=256), None),
    (dict(dynamic_k_in_loop=True), "G9"),
    (dict(tile_m=16, tile_n=64, simdgroups=8), "G10"),
    (dict(tile_m=32, tile_n=64, simdgroups=8), "G10"),
    (dict(accum_ilp=4), "G10"),
    (dict(tile_m=16, tile_n=64, simdgroups=2, accum_ilp=2), None),
    (dict(tile_m=32, tile_n=64, simdgroups=4, accum_ilp=2), None),
    (dict(tile_m=64, tile_n=128, simdgroups=8, accum_ilp=2), None),
])
def test_apple10_guardrails(settings, failure):
    report = selkie.check_arch_guardrails(P, **settings)
    assert report.passed is (failure is None)
    assert set(report.failures) == ({failure} if failure else set())
    assert dict(report.checks)["G9"] is (failure != "G9")
    assert dict(report.checks)["G10"] is (failure != "G10")
    if failure:
        assert report.reasons
    assert report.namespaced_checks == (("arch.G9", failure != "G9"), ("arch.G10", failure != "G10"))
    assert dict(_json(report)["namespaced_checks"]) == dict(report.namespaced_checks)


def test_apple10_layout_swizzle_and_spill():
    laws = selkie.arch_laws(P)
    assert laws.direct_device_preferred and laws.swizzle_rows == 8
    assert laws.manual_loop_k_min == 256 and laws.dynamic_k_in_loop_forbidden
    assert laws.max_accum_ilp == 2 and laws.swizzle_llc_boost > 0
    assert _json(laws)["arch"] == "apple10"
    spec = _model(LLAMA)
    nt = selkie.simulate_model(spec, P, m=8, weight_layout="nt")
    panel = selkie.simulate_model(spec, P, m=8, weight_layout="col_panel64")
    assert nt.weight_layout == "nt" and panel.weight_layout == "col_panel64"
    assert nt.gpu_ms_per_round < panel.gpu_ms_per_round
    off, on = (selkie.simulate_model(spec, P, m=64, swizzle_2d=flag, allow_extrapolation=True)
               for flag in (False, True))
    assert on.swizzle_2d and not off.swizzle_2d
    assert on.gpu_ms_per_round < off.gpu_ms_per_round
    spill = selkie.simulate_model(spec, P, m=8, manual_k_loop=True, k_per_call=64, simdgroups=8)
    assert not spill.g9_passed and not spill.g10_passed


@pytest.mark.parametrize("chip,preferred,other", [
    (M5, "direct_device", "threadgroup_sram"),
    (CUDA, "cp_async_smem", "direct_device"),
    (V6, "vmem_async_dma", None),
])
def test_operand_staging(chip, preferred, other):
    profile = selkie.resolve_profile(chip)
    policy = selkie.arch_laws(profile).staging_policy
    assert policy == ("direct_device_l1" if chip == M5 else preferred)
    spec = _model(LLAMA)
    automatic = selkie.simulate_model(spec, profile, m=8)
    assert automatic.operand_staging in (policy, preferred)
    if other:
        fast, slow = (selkie.simulate_model(spec, profile, m=8, operand_staging=policy)
                      for policy in (preferred, other))
        assert fast.gpu_ms_per_round < slow.gpu_ms_per_round


def test_f32_tiers():
    rates = selkie.dtype_pair_tiers(P)
    assert {"f32_alu", "f32_strict", "f32_relaxed"} <= rates.keys()
    assert rates["f32_relaxed"] > rates["f32_strict"]


def test_dtype_pair_tiers():
    assert model_sim.SUPPORTED_CODECS == CODECS
    tiers = selkie.dtype_pair_tiers(P)
    assert {"fp16", *CODECS} <= tiers.keys()
    assert all(isfinite(t) and t > 0 for t in tiers.values())
    assert all(tiers[c] == selkie.dtype_pair_tops(P, c) for c in CODECS)
    for codec, rate in {"bf16": 132.3, "w8a8": 261.5, "w4a8": 212., "q4_g64": 128.7,
                        "mxfp8": 117., "nvfp4": 117.}.items():
        assert tiers[codec] == pytest.approx(rate, rel=.05)


def test_nvidia_catalog_and_tiers():
    assert (len(selkie.DEFAULT_PROJECTION_CHIPS), len(CHIPS)) == (10, 14)
    for arch in NVIDIA_ARCHES:
        for sku, row in load_nvidia_table(arch)["profiles"].items():
            profile = selkie.resolve_profile(sku)
            assert profile.key.sku == sku
            assert model_sim.backend_for_profile(profile) == "cuda_cute"
            assert dict(profile.matrix_tops) == row["matrix_tops"]
    for chip, sku in (("rtx4090_sm89", "rtx4090_24gb_sm89"), (CUDA, "h100_80gb_sm90"),
                      ("l4_sm89", "l4_24gb_sm89"), ("b200_sm100", "b200_180gb_sm100")):
        profile = selkie.resolve_profile(chip)
        assert profile.key.sku == chip
        row = load_nvidia_table(profile.key.arch)["profiles"][sku]["matrix_tops"]
        rates = selkie.dtype_pair_tiers(profile)
        assert rates["bf16"] == row["bf16_16x8x16"]
        assert rates["mxfp8"] == row["fp8_e4m3_16x8x32"]
        if chip == "b200_sm100":
            assert profile.key.cores == 148
            assert rates["nvfp4"] == row["nvfp4_tcgen05_128x128x64"]
            assert profile.knowledge == REFERENCE_TARGET_PROFILES[chip].knowledge
            atoms = {atom.tag: atom for atom in profile.knowledge.atoms}
            burst = load_nvidia_table(profile.key.arch)["profiles"][sku]["burst_tops"]
            for dtype, codec in (("bf16", "bf16"), ("s8", "w8a8"), ("fp8", "mxfp8"), ("fp4", "nvfp4")):
                assert atoms[dtype].sustained_tops == rates[codec] < atoms[dtype].burst_tops
                assert atoms[dtype].burst_tops == burst[dtype]
    live = REFERENCE_TARGET_PROFILES["tesla_t4_sm75"]
    assert selkie.resolve_profile("tesla_t4_sm75") is live
    assert selkie.resolve_profile("t4") is selkie.resolve_profile("sm75") is live
    assert selkie.arch_laws(live).staging_policy != "cp_async_smem"
    assert selkie.resolve_profile("l4").key.sku == "l4_sm89"
    assert selkie.resolve_profile("b300").key.cores == selkie.resolve_profile("b300_288gb_sm100").key.cores
    for arch in ("sm75", "sm120", "unknown"):
        assert model_sim.backend_for_profile(replace(live, key=replace(live.key, arch=arch))) == "cuda_cute"


@pytest.mark.parametrize("sku", [M5, "tesla_t4_sm75", "b200_sm100", V5, V6])
def test_sensitivity_with_hardware_knowledge(sku):
    profile = REFERENCE_TARGET_PROFILES[sku]
    report = selkie.sensitivity(_model(LLAMA), profile)
    assert report.target_sku == sku
    assert all(isfinite(lever.pct_tok_per_s) for lever in report.hardware_levers)


@pytest.mark.parametrize("m", [1, 4, 64])
def test_codec_crossover(m):
    times = {c: selkie.simulate_model(_model(LLAMA), P, m=m, codec_override=c,
                                      allow_extrapolation=m == 64).gpu_ms_per_round
             for c in CODECS}
    if m == 64:
        assert times["w4a8"] < min(times["q4_g64"], times["nvfp4"])
    else:
        assert max(times[c] for c in ("q4_g64", "w4a8", "nvfp4")) < times["w8a8"] < times["bf16"]


def test_dense_projection_is_limited_by_reload_throughput():
    def latency(scale):
        reloads = tuple((name + "_reload", rate * scale) for name, rate in P.matrix_tops)
        profile = replace(P, matrix_tops=P.matrix_tops + reloads)
        return selkie.simulate_model(_model(LLAMA), profile, m=64, allow_extrapolation=True).gpu_ms_per_round

    assert latency(.01) > 2 * latency(1.)


def test_optimization_rechecks_mutated_contract():
    spec = selkie.llama3_8b()
    selkie.optimize(spec, P)
    object.__setattr__(spec.contract, "ancestor_only", False)
    with pytest.raises(selkie.VerificationError):
        selkie.optimize(spec, P)


def test_simulation_recomputes_mutated_summary():
    spec = selkie.llama3_8b()
    token = model_sim.summary_token(spec)
    assert token == (id(spec), hash(spec))
    before = selkie.simulate_model(spec, P)
    # Move one weight between memory pools without replacing the model object.
    weight = spec.weight_packs[0].weights[0]
    size = model_sim.weight_nbytes(weight)
    object.__setattr__(weight, "placement", "host_ram")
    assert model_sim.summary_token(spec) != token
    after = selkie.simulate_model(spec, P)
    assert after.weight_bytes == before.weight_bytes - size
    assert after.host_weight_bytes == before.host_weight_bytes + size


def test_sensitivity_refreshes_hardware_projections_after_mutation():
    spec = selkie.llama3_8b()
    before = selkie.sensitivity(spec, P)
    weight = next(w for w in spec.weight_packs[0].weights if len(w.shape) == 2)
    object.__setattr__(weight, "codec", "w8a8")
    after = selkie.sensitivity(spec, P)
    fresh = selkie.sensitivity(replace(spec), P)
    assert after.baseline.gpu_ms_per_round != before.baseline.gpu_ms_per_round
    assert after.hardware_levers == fresh.hardware_levers


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("chip", CHIPS)
def test_general_search(name, chip):
    spec = _model(name)
    # An explicit width also exercises generalized search on Apple Sparse MoE.
    settings = dict(m=spec.max_verify_m, allow_bounded_reassoc=chip in (V5, "b200_sm100"))
    if chip == V5 and name in (QWEN3, QWEN4):
        with pytest.raises(ValueError, match="RAM"):
            selkie.optimize(spec, chip, **settings)
        return
    result = selkie.optimize(spec, chip, **settings)
    assert result.candidates and result.pareto_frontier
    assert result.best in result.pareto_frontier and result.incumbent in result.candidates
    checked = set()
    for candidate in (*result.candidates, *result.pareto_frontier):
        assert candidate.g9_passed and candidate.g10_passed
        assert candidate.arch_notes and candidate.simdgroups > 0
        assert candidate.operand_staging == selkie.arch_laws(result.profile).staging_policy
        assert 0 < candidate.gpu_ms_per_tok < float("inf")
        assert 0 < candidate.peak_ram_bytes <= 9 * result.profile.ram_bytes // 10
        plan = candidate.physical_plan
        native = candidate.codec == candidate.kv_codec == "model_default"
        if not native:
            assert settings["allow_bounded_reassoc"] and candidate.numeric_tier >= 2
        executable = native and not candidate.concurrent_pairs and candidate.speculative_m == spec.max_verify_m
        assert candidate.executable is executable
        if not executable:
            assert plan is None
            continue
        assert isinstance(plan, selkie.PhysicalPlan) and plan.model == spec
        if id(plan) not in checked:
            selkie.verify_plan(plan, result.profile)
            checked.add(id(plan))
    if chip == V5 and name in (SPARSE_MOE, LLAMA):
        fitting = {"q4_g64", "w4a8"} if name == SPARSE_MOE else {"w8a8", "q4_g64", "w4a8"}
        assert all(c.codec in fitting for c in (*result.candidates, *result.pareto_frontier))


def test_memory_limits():
    spec = _model(LLAMA)
    with pytest.raises(ValueError, match="RAM"):
        selkie.optimize(spec, P, max_ram_bytes=1)
    with pytest.raises(ValueError, match="RAM"):
        selkie.optimize(spec, V5, codecs=("bf16",), allow_bounded_reassoc=True)
    for codec in ("q4_g64", "w4a8", "w8a8"):
        assert selkie.simulate_model(spec, V5, codec_override=codec).fits_ram


def test_runner_only_receives_executable_schedules():
    class Runner:
        def __init__(self):
            self.submitted = []

        def compile_and_verify(self, plan):
            self.submitted.append(plan)
            return True

        def benchmark_abba(self, incumbent, candidate, *, blocks):
            self.submitted.extend((incumbent, candidate))
            return incumbent.gpu_ms_per_round, candidate.gpu_ms_per_round

    spec = _model(LLAMA)
    runner = Runner()
    lossy = selkie.optimize(spec, V5, allow_bounded_reassoc=True, runner=runner)
    assert lossy.candidates and not runner.submitted
    for candidate in (*lossy.candidates, *lossy.pareto_frontier):
        assert candidate.codec != "model_default" and candidate.numeric_tier >= 2
        assert not candidate.executable and candidate.physical_plan is None

    mixed = selkie.optimize(spec, P, runner=runner, top_k=5)
    assert any(c.concurrent_pairs for c in mixed.candidates)
    assert any(c.speculative_m != spec.max_verify_m for c in mixed.candidates)
    assert runner.submitted and mixed.incumbent in runner.submitted
    for candidate in runner.submitted:
        assert candidate.executable and not candidate.concurrent_pairs
        assert candidate.codec == "model_default" and candidate.speculative_m == spec.max_verify_m
        selkie.verify_plan(candidate.physical_plan, P)


def test_lossy_search_requires_explicit_opt_in():
    spec = _model(LLAMA)
    with pytest.raises(ValueError, match="RAM"):
        selkie.optimize(spec, V5)
    with pytest.raises(ValueError, match="allow_bounded_reassoc"):
        selkie.optimize(spec, "b200_sm100", codecs=("nvfp4",))
    native = selkie.optimize(spec, "b200_sm100")
    assert all(c.codec == "model_default" for c in (*native.candidates, *native.pareto_frontier))
    converted = selkie.optimize(spec, "b200_sm100", codecs=("nvfp4",), allow_bounded_reassoc=True)
    assert any(c.codec == "nvfp4" for c in converted.candidates)


def test_bounded_requires_opt_in_and_empirical_certificate():
    # ModelSpec has no certificate slot. Exercise the optimizer's shape-only
    # input here, separately from structural validation of executable plans.
    source = _model(SPARSE_MOE)
    fixture = SimpleNamespace(name=source.name, visits=source.visits, order=selkie.OrderPolicy.BOUNDED,
                              max_len=2048, max_verify_m=8)
    fixture.certificate = selkie.StructuralCertificate(source.contract, ())
    with pytest.raises(ValueError, match="certificate"):
        selkie.optimize(fixture, P, allow_bounded_reassoc=True)
    fixture.certificate = replace(fixture.certificate, empirical_verified=True)
    with pytest.raises(ValueError, match="opt-in"):
        selkie.optimize(fixture, P)
    assert selkie.optimize(fixture, P, allow_bounded_reassoc=True).best.numeric_tier == 2


def test_exact_keeps_native_codec():
    def exact(ops):
        return tuple(replace(op, order=selkie.OrderPolicy.EXACT) for op in ops)

    spec = _model(LLAMA)
    spec = replace(spec, pre_ops=exact(spec.pre_ops), post_ops=exact(spec.post_ops),
                   visits=tuple(replace(v, ops=exact(v.ops)) for v in spec.visits))
    result = selkie.optimize(spec, P, codecs=CODECS, allow_bounded_reassoc=True)
    for c in (*result.candidates, *result.pareto_frontier):
        assert c.codec == "model_default" and c.numeric_tier == 0 and not c.concurrent_pairs
        assert c.split_k_qkv == c.split_k_oproj == c.flash_splits == 1
        assert all(p.proj6.split_k == p.o_proj.split_k == 1 for p in c.choices)


def test_sparse_moe_overlay_incumbent():
    from selkie.model_sim import calibrated_draft_profile
    with calibrated_draft_profile(selkie.qwen3_30b_a3b(max_len=2048)):
        spec = selkie.qwen3_30b_a3b(max_len=2048)
        result = selkie.optimize(spec, "synthetic")
        assert result.profile == P
        expected = selkie.SelkieSim(P).simulate_round(8, 2048, "greedy", 1.)
        assert result.incumbent.gpu_ms_per_round == expected["gpu_ms_per_round"]
        for candidate in result.candidates:
            assert candidate.executable is True
            assert candidate.backend == "metal4_nax" and candidate.weight_layout == "col_panel64"
            assert candidate.simdgroups == 8 and not candidate.g10_passed
            assert all((p.proj6.tile_m, p.proj6.tile_n, p.proj6.simdgroups) == (16, 64, 8)
                       for p in candidate.choices)


def test_warm_five_model_search():
    specs = tuple(map(_model, MODELS))
    # Vary an ample budget by one byte to avoid reusing an entire shortlist.
    # Measure search separately from mandatory fresh verification of each plan.
    budgets = count(64 << 30)

    def batch():
        budget = next(budgets)
        return sum(selkie.optimize(spec, P, m=spec.max_verify_m, max_ram_bytes=budget).search_ms
                   for spec in specs)

    batch()
    assert median(batch() for _ in range(3)) < 50


_DIAGNOSTICS = {
    "g9_k_loop_spill": (dict(manual_k_loop=False), dict(manual_k_loop=True, k_per_call=64)),
    "g10_tile_sg_ilp": (dict(simdgroups=2, accum_ilp=1), dict(simdgroups=8, accum_ilp=4)),
}


def _check_diagnostics(spec, report, *, m, codec=None):
    levers = {x.name: x for x in report.algorithmic_levers}
    for name, controls in _DIAGNOSTICS.items():
        before, after = (selkie.simulate_model(
            spec, P, m=m, codec_override=codec, use_calibrated_draft=False,
            allow_extrapolation=m > spec.max_verify_m, **options,
        ) for options in controls)
        lever = levers[name]
        assert lever.is_discrete and lever.delta_tok_per_s <= 0
        assert lever.delta_tok_per_s == pytest.approx(after.tok_per_s - before.tok_per_s)
        assert lever.delta_ms_per_round == pytest.approx(after.wall_ms_per_round - before.wall_ms_per_round)


def test_compute_bound_diagnostics():
    # DRAM can hide the extra arithmetic at M=1. Both penalties should
    # become observable once the same weights serve many rows.
    spec = _model(LLAMA)
    report = selkie.sensitivity(spec, P, m=64, codec_override="q4_g64")
    _check_diagnostics(spec, report, m=64, codec="q4_g64")
    for lever in report.algorithmic_levers:
        if lever.name in _DIAGNOSTICS:
            assert lever.delta_tok_per_s < 0 and lever.delta_ms_per_round > 0


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("chip", [M5, CUDA, V6])
def test_sensitivity(name, chip):
    report = selkie.sensitivity(_model(name), chip)
    hardware = {x.name: x for x in report.hardware_levers}
    assert len(report.hardware_levers) == 8
    assert hardware.keys() == {"dram_read_gbs", "cache_bytes", "cache_gbs", "matrix_tops",
                               "alu_f32_tops", "issue_us", "serial_drain_us", "host_us"}
    assert hardware["dram_read_gbs"].elasticity_tok_per_s >= 0
    assert hardware["issue_us"].elasticity_tok_per_s <= 0
    assert hardware["serial_drain_us"].elasticity_tok_per_s <= 0
    algorithmic = {x.name: x for x in report.algorithmic_levers}
    assert {"speculative_m", "speculative_decode_m4", "weight_codec", "kv_cache",
            "concurrent_overlap", "elim_enc_switch_host", "e_l"} <= algorithmic.keys()
    assert algorithmic["e_l"].perturbed_value == 1.
    assert algorithmic["e_l"].pct_tok_per_s == 0.
    for lever in (*report.hardware_levers, *report.algorithmic_levers):
        assert isfinite(lever.elasticity_tok_per_s) and isfinite(lever.pct_tok_per_s_per_10pct)
    codecs = {value for lever in report.algorithmic_levers if lever.name == "weight_codec"
              for value in (lever.baseline_value, lever.perturbed_value)}
    assert set(CODECS) <= codecs
    if chip != V6:
        expected = {"weight_layout": ("col_panel64", "nt"),
                    "operand_staging": (("threadgroup_sram", "direct_device") if chip == M5
                                        else ("direct_device", "cp_async_smem"))}
        if selkie.arch_laws(selkie.resolve_profile(chip)).swizzle_rows > 0:
            expected["slc_swizzle_2d"] = (False, True)
        for key, values in expected.items():
            x = algorithmic[key]
            assert x.is_discrete and (x.baseline_value, x.perturbed_value) == values
    diagnostics = _DIAGNOSTICS.keys()
    if chip == M5:
        _check_diagnostics(_model(name), report, m=1)
    else:
        assert diagnostics.isdisjoint(algorithmic)
    assert diagnostics.isdisjoint(item.lever for item in report.next_20pct_table)
    actions = report.next_20pct_table
    assert actions and [item.rank for item in actions] == list(range(1, len(actions) + 1))
    assert isinstance(report.arch_insights, tuple) and report.arch_insights
    table = report.format_table()
    assert "Architectural constraints & strengths" in table and "+20%" in table
    assert all(line.strip() and line in table for line in report.arch_insights)
    assert _json(report)["arch_insights"] == list(report.arch_insights)


@pytest.mark.parametrize("m,accepted", [(1, 1.), (4, 3.9)])
def test_acceptance_sensitivity_respects_verifier_width(m, accepted):
    report = selkie.sensitivity(_model(LLAMA), P, m=m, e_l=accepted)
    lever = next(x for x in report.algorithmic_levers if x.name == "e_l")
    assert lever.perturbed_value == m
    assert lever.pct_tok_per_s == pytest.approx(100 * (m / accepted - 1))
    assert lever.elasticity_tok_per_s == pytest.approx(1. if m > accepted else 0.)
    proposal = next(x for x in report.next_20pct_table if x.lever == "e_l")
    assert not proposal.feasible


@pytest.mark.parametrize("chip,expected", [
    (M5, ("Apple10", "16×16", "G9", "G10", "w4a8", "direct_device")),
    ("m4_max_40c", ("Apple9", "8×8", "threadgroup_sram")),
    (CUDA, ("CUDA", "16×8", "cp_async_smem")),
    (V5, ("TPU", "128×128", "MXU", "vmem_async_dma")),
    (V6, ("TPU", "256×256", "MXU", "vmem_async_dma")),
])
def test_architecture_insights(chip, expected):
    report = selkie.sensitivity(_model(LLAMA), chip, m=8)
    insights = "\n".join(report.arch_insights)
    assert all(term in insights for term in expected)
    if chip != M5:
        assert "G9" not in insights and "G10" not in insights
        assert _DIAGNOSTICS.keys().isdisjoint(
            lever.name for lever in report.algorithmic_levers)


def test_high_m_paired_sensitivities():
    spec = _model(LLAMA)
    report = selkie.sensitivity(spec, P, m=64)
    levers = {x.name: x for x in report.algorithmic_levers}
    assert report.baseline.weight_layout == "nt" and report.baseline.swizzle_2d
    assert report.baseline.operand_staging in ("direct_device", "direct_device_l1")
    recommended = {item.lever for item in report.next_20pct_table}
    for name, field, initial, final in (
        ("weight_layout", "weight_layout", "col_panel64", "nt"),
        ("slc_swizzle_2d", "swizzle_2d", False, True),
        ("operand_staging", "operand_staging", "threadgroup_sram", "direct_device"),
    ):
        before, after = (selkie.simulate_model(spec, P, m=64, allow_extrapolation=True, **{field: value})
                         for value in (initial, final))
        assert levers[name].delta_tok_per_s == pytest.approx(after.tok_per_s - before.tok_per_s)
        assert levers[name].delta_ms_per_round == pytest.approx(
            after.wall_ms_per_round - before.wall_ms_per_round)
        assert levers[name].delta_tok_per_s > 0
        assert "already enabled" in levers[name].delta_label and name not in recommended


def test_high_m_weight_codec_comparisons():
    spec = _model(LLAMA)
    report = selkie.sensitivity(spec, P, m=64)
    pairs = {(x.baseline_value, x.perturbed_value): x for x in report.algorithmic_levers
             if x.name == "weight_codec"}
    after = selkie.simulate_model(spec, P, m=64, codec_override="w4a8", allow_extrapolation=True)
    for codec in ("q4_g64", "nvfp4"):
        before = selkie.simulate_model(spec, P, m=64, codec_override=codec, allow_extrapolation=True)
        lever = pairs[codec, "w4a8"]
        assert lever.is_discrete and lever.delta_tok_per_s > 0
        assert lever.delta_tok_per_s == pytest.approx(after.tok_per_s - before.tok_per_s)
        assert f"{codec} -> w4a8" in report.format_table()


def test_sensitivity_hashes_model_once_per_invocation(monkeypatch):
    spec = selkie.llama3_8b()
    summary_token = model_sim.summary_token
    calls = []

    def counted(model):
        calls.append(model)
        return summary_token(model)

    monkeypatch.setattr(model_sim, "summary_token", counted)
    for _ in range(2):
        calls.clear()
        selkie.sensitivity(spec, P)
        assert len(calls) == 1 and calls[0] is spec


@pytest.mark.parametrize("name", MODELS)
def test_warm_sensitivity(name):
    spec = _model(name)
    assert _warm_ms(lambda: selkie.sensitivity(spec, P)) < 5


@pytest.mark.parametrize("all_chips", [False, True])
def test_cross_chip_projection(all_chips):
    chips = CHIPS if all_chips else selkie.DEFAULT_PROJECTION_CHIPS
    assert len(set(chips)) == len(chips) == (14 if all_chips else 10)

    def project():
        return selkie.cross_chip_projection(chips=chips) if all_chips else selkie.cross_chip_projection()

    matrix = project()
    assert matrix.models == MODELS and matrix.chips == chips
    assert len(matrix.entries) == len(_json(matrix)["entries"]) == len(MODELS) * len(chips)
    table = matrix.format_table()
    assert "tok/s" in table and "OOM" in table
    for name in MODELS:
        for chip in chips:
            entry = matrix.get(name, chip)
            assert (entry.model_name, entry.target_sku) == (_model(name).name, chip)
            assert name in table and chip in table
    with pytest.raises(KeyError):
        matrix.get(LLAMA, "unknown")
    assert _warm_ms(project) < 15


@pytest.fixture
def cli_models(monkeypatch, reference_model):
    # Reuse frozen inputs across output formats. Each CLI call still resolves
    # its bounds and runs its own simulation, search and verification.
    monkeypatch.setattr(cli, "build_model_spec", reference_model)


def _cli(capsys, *args):
    assert main(list(args)) == 0
    table = capsys.readouterr().out
    assert main([*args, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    json.dumps(data, allow_nan=False)
    return table, data


@pytest.mark.parametrize("name", ALL_MODELS)
def test_cli_model_commands(capsys, name, cli_models):
    args = (name, "--target", M5)
    table, result = _cli(capsys, "sim", *args)
    assert "tok/s" in table and result["model_name"] == _model(name).name
    table, result = _cli(capsys, "sensitivity", *args)
    assert "Architectural constraints & strengths" in table and result["arch_insights"]
    table, result = _cli(capsys, "optimize", *args)
    assert "Pareto frontier" in table and result["model"] == name and result["pareto_frontier"]
    assert result["best"]["g9_passed"] and result["best"]["g10_passed"] is True
    assert "Exec" in table
    for entry in (result["incumbent"], result["best"], *result["pareto_frontier"]):
        assert isinstance(entry["executable"], bool)


def test_cli_json_argument_errors(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["sim", DRAFT, "--m", "abc", "--json"])
    assert exc.value.code == 2
    assert json.loads(capsys.readouterr().out)["error"]


def test_cli_matrix_preserves_kv_codec(capsys):
    assert main(["sensitivity", LLAMA, "--target", M5, "--kv-codec", "fp8", "--matrix", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert {entry["kv_codec"] for entry in result["matrix"]["entries"]} == {"fp8"}


def test_cli_expands_model_bounds(capsys, cli_models):
    args = (QWEN4, "--target", M5, "--m", "8", "--ctx", "8192")
    _, report = _cli(capsys, "sim", *args)
    assert (report["m"], report["ctx"], report["extrapolated"]) == (8, 8192, False)
    _, result = _cli(capsys, "optimize", *args)
    assert result["incumbent"]["speculative_m"] == 8 and result["incumbent"]["executable"]


@pytest.mark.parametrize("command,model", [("sim", QWEN4), ("optimize", LLAMA)])
def test_cli_requests_high_width_before_verification(monkeypatch, command, model):
    # The verifier currently caps executable graphs at eight. Inspect the
    # CLI handoff without fabricating an executable graph or a search result.
    class RequestedBounds(Exception):
        pass

    def record_bounds(name, **options):
        if options:
            raise RequestedBounds(name, options)
        return selkie.build_model_spec(name)

    monkeypatch.setattr("selkie.cli.build_model_spec", record_bounds)
    with pytest.raises(RequestedBounds) as request:
        main([command, model, "--target", M5, "--m", "64", "--el", "64", "--ctx", "8192"])
    assert request.value.args == (model, {"max_verify_m": 64, "max_len": 8192})


def test_cli_prediction_only_codec_search(capsys, cli_models):
    table, result = _cli(capsys, "optimize", LLAMA, "--target", V5, "--allow-bounded")
    assert "Exec" in table and "pred" in table
    assert result["best"]["executable"] is False and result["best"]["numeric_tier"] >= 2


def test_cli_heterogeneous_sparse_moe_splits(capsys, monkeypatch, cli_models):
    result = selkie.optimize(_model(DRAFT), P)
    base = result.incumbent
    alternate = next(c for c in result.candidates if c.choices[0] != base.choices[0])
    choices = (alternate.choices[0], *base.choices[1:])
    mixed = replace(base, choices=choices, speculative_m=0)
    monkeypatch.setattr(selkie, "optimize", lambda *a, **kw: replace(result, best=mixed))
    table, data = _cli(capsys, "optimize", SPARSE_MOE, "--target", M5)
    assert data["best"]["split_k_qkv"] == [p.proj6.split_k for p in choices]
    assert data["best"]["split_k_oproj"] == [p.o_proj.split_k for p in choices]
    assert ", ".join(f"{p.proj6.split_k}/{p.o_proj.split_k}" for p in choices) in table


def test_cli_inventory_probe_and_doctor(capsys, monkeypatch, cli_models):
    table, models = _cli(capsys, "models")
    assert {row["model"] for row in models} == set(selkie.DEFAULT_MODEL_REGISTRY.list_models())
    assert all(name in table for name in ALL_MODELS)
    table, profile = _cli(capsys, "probe", "--target", M5)
    assert M5 in table and profile["key"]["sku"] == M5
    table, profiles = _cli(capsys, "probe", "--list-targets")
    assert {row["sku"] for row in profiles} >= set(CHIPS)
    # Both output modes inspect the same checkout. Share only this scan.
    monkeypatch.setattr(cli, "_source_checks", cache(cli._source_checks))
    table, doctor = _cli(capsys, "doctor")
    assert "✓ Overall" in table and doctor["ok"] and doctor["verdict"] == "✓"
    assert all(check["verdict"] == "✓" for check in doctor["checks"].values())


def test_turn2_counterexample_regressions(capsys):
    from selkie.model_sim import calibrated_draft_profile
    with calibrated_draft_profile(_model(SPARSE_MOE)):
        # 1. Executable RAM accounting: Llama ctx=1 under 16.2 GB cap cannot be marked
        #    executable because lowered episode storage requires 16.597 GB > 16.2 GB.
        res_llama = selkie.optimize(_model(LLAMA), P, ctx=1, max_ram_bytes=16_200_000_000)
        assert all(not c.executable and c.physical_plan is None
                   for c in (*res_llama.candidates, *res_llama.pareto_frontier))

        # 2. TPU executable correspondence: Qwen4 M=8 on v6e fails lower_tpu_execution_plan
        #    (verify_delta max M=4), so candidates must not be marked executable.
        q4_m8 = selkie.qwen4_35b_a3b(max_verify_m=8)
        res_q4_tpu = selkie.optimize(q4_m8, selkie.TPU_HARDWARE_PROFILES["tpu_v6e_1"])
        assert all(not c.executable and c.physical_plan is None
                   for c in (*res_q4_tpu.candidates, *res_q4_tpu.pareto_frontier))

        # 3. Mixed numerical policies: one EXACT BF16 q_proj alongside ORDERED ops must
        #    force split_k_qkv == 1 without reassociation.
        llama_tiny = selkie.llama3_8b(layers=1, d_model=64, n_heads=2, head_dim=32, kv_heads=1, ffn_dim=128, vocab=96)
        v0 = llama_tiny.visits[0]
        mixed_ops = tuple(
            replace(op, order=selkie.OrderPolicy.EXACT)
            if op.op.value == "Linear" and op.op_id.endswith("q_proj") else op
            for op in v0.ops
        )
        mixed_spec = replace(llama_tiny, visits=(replace(v0, ops=mixed_ops),))
        res_mixed = selkie.optimize(mixed_spec, P)
        assert all(c.split_k_qkv == 1 for c in (*res_mixed.candidates, *res_mixed.pareto_frontier))

        # 4. Per-tile resident and reload ceilings preserved (not collapsed to single min).
        p_tiles = replace(P, matrix_tops=(
            ("s8_16x64x256", 24.0), ("s8_16x64x256_reload", 24.0),
            ("s8_32x64x128", 22.0), ("s8_32x64x128_reload", 0.22),
            ("bf16_32x64x128", 18.0), ("bf16_32x64x128_reload", 18.0),
        ))
        eng = model_sim._gpu_engine(model_sim._simulator(p_tiles, None), 1.0)
        rates = dict(eng.profile.matrix_tops)
        assert rates["w8a8_16x64x128_reload"] == pytest.approx(rates["w8a8_16x64x128"])
        assert rates["w8a8_32x64x128_reload"] == pytest.approx(0.01 * rates["w8a8_32x64x128"])

        # 5. Legacy Sparse MoE incumbent reports truthful SRAM staging and 4/12 split counts.
        sparse_result = selkie.optimize(_model(SPARSE_MOE), P)
        assert sparse_result.incumbent.operand_staging == "threadgroup_sram"
        assert (sparse_result.incumbent.split_k_qkv, sparse_result.incumbent.split_k_oproj) == (4, 12)
        assert sparse_result.incumbent.g10_passed is False

        # 6. Qwen4 index_blocks declared 4-token block size: max_len=5, ctx=4 -> 1 block (256 B/slot).
        q4_small = selkie.qwen4_35b_a3b(selkie.Qwen4Config.tiny(max_len=5))
        idx_slot = next(s for s in q4_small.state_slots if s.kind == "index_blocks")
        assert idx_slot.nbytes == 2 * idx_slot.shape[-1] * 2  # 2 blocks for max_len=5
        assert model_sim._slot_bytes(idx_slot, 5, 4, None, block_size=4) == idx_slot.nbytes // 2

        # 7. CLI rejects Sparse MoE M=64 without --allow-extrapolation and flags extrapolated=True with it.
        assert main(["sim", SPARSE_MOE, "--target", M5, "--m", "64", "--el", "64", "--json"]) == 1
        assert "error" in json.loads(capsys.readouterr().out)
        assert main(["sim", SPARSE_MOE, "--target", M5, "--m", "64", "--el", "64", "--allow-extrapolation", "--json"]) == 0
        ext = json.loads(capsys.readouterr().out)
        assert ext["m"] == 64 and ext["extrapolated"] is True
