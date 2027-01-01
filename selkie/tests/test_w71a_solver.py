"""Wave 71A offline search, pricing, wire parity and legacy digest tests."""
from dataclasses import asdict, replace
from math import ceil, inf

import numpy as np
import pytest

from selkie.hw_knowledge import reference_hw_knowledge
from selkie.insights_contracts import PredicateCompare, PredicatedDominancePruner, RobustInsightBank
from selkie.lower import hw_solver
from selkie.lower.fusion_cost import load_fusion_cost_profile
from selkie.lower.launch_geometry import (
    ChipletTopology, LaunchGeometryV1, SubbyteDequantContractV1, validate_launch_geometry,
)
from selkie.lower.physical_pricing import SplitCostOverlay
from selkie.lower.w71a_fusion import (
    ALPHA_DRAIN_DENSE_B64, ALPHA_DRAIN_MOE_B1, ALPHA_DRAIN_MOE_B64, ALPHA_DRAIN_SYNTHETIC,
    WAVE67_MI300X_SERIAL_DRAIN_US, FusionCandidateSpec, estimate_reg_pressure_cost_us,
    price_fusion_candidate, recommend_wave71_fusions,
)
from selkie.lower.w71a_insights import (
    WAVE71_FALSIFIER_PROVENANCE_DIGEST as RECEIPT, chiplet_topology_for_target,
    default_wave71_insight_bank, resolve_target_hardware,
)
from selkie.lower.w71a_solver import (
    LaunchSolveQuery, enumerate_wave_aligned_splits, solve_launch_geometry,
    solve_launch_geometry_detailed,
)
from selkie.lower.w71a_subbyte import (
    certify_subbyte_group, certify_subbyte_tensor, step_f16_toward_zero, to_f16,
)
from selkie.model_sim import EXTENDED_HARDWARE_PROFILES
from selkie.representation_contracts import (
    CachePolicy, ContractValidationError, Q4LaunchV1, canonical_json, canonical_q4_launch,
    digest_json, strict_loads_json,
)
from selkie.target import HETEROGENEOUS_PROFILES

MI = "mi300x_gfx942"
MIG = "b300_mig1g_sm103"
L4 = "l4_24gb_sm89"
M5 = "m5_ultra_80c"
V6 = "tpu_v6e_1"
V5 = "tpu_v5e_1"
MFMA = "mfma_16x16x16"
BANK = default_wave71_insight_bank()
ERROR = ContractValidationError


def test_receipt():
    assert RECEIPT == "8be744c178f73a0a63737d679f44c999f74663b5412c5a1d7eb485113fffe8da"
    assert RobustInsightBank.from_json(BANK.to_json()) == BANK
    assert {r.provenance_digest for r in BANK.priors + BANK.pruners + BANK.certificates} == {RECEIPT}
    assert all(p.non_binding and p.always_retain_canonical_rho0 for p in BANK.priors)
    assert all(p.fail_open_on_unknown for p in BANK.pruners)
    certs = {c.candidate: c for c in BANK.certificates}
    assert set(certs) == {"64x32_s4_xcd", "v2h4_s8", "cta1_s1", "mat_bf16_finite"}
    assert certs["mat_bf16_finite"].downside_class == "structural_hard"
    assert all(c.requires_lcb_rollback for c in BANK.certificates if c.candidate != "mat_bf16_finite")
    assert "64x32_s4_xcd" not in BANK.filter_by_robustness_budget(tuple(certs), .1, .1, "rho0")


@pytest.mark.parametrize("loser,winner,context", [
    ("moe_mfma_bm8", "moe_mfma_bm16", dict(op_kind="moe_grouped_gemm", atom_kind=MFMA)),
    ("stream_cs_nt", "default", dict(r_intra=2)),
    ("stream_cs_nt", "default", dict(arch="gfx942", atom_kind=MFMA)),
    ("stream_cs_nt", "default", dict(arch="gfx942", batch=16)),
    ("domain_swizzle_on", "domain_swizzle_off", dict(atom_kind="gemv", batch=4)),
    ("v2h4_s7", "v2h4_s8", dict(arch="gfx942", op_kind="flash_decode")),
    ("magic_bias", "native_cvt", dict(arch="gfx942")),
])
def test_dominance(loser, winner, context):
    pool = (loser, winner)
    assert BANK.evaluate_pruners(context, pool, winner) == (winner,)
    assert BANK.evaluate_pruners({}, pool, winner) == pool
    assert BANK.evaluate_pruners(context, pool, loser) == pool
    assert loser in BANK.evaluate_pruners(context, (loser,), "rho0")


@pytest.mark.parametrize("motif,first,gain", [
    ("dense_gemm:o_proj:b64", "64x32_s4_xcd", 1.5825),
    ("flash_decode:b16", "v2h4_s8", 1.0748),
    ("flash_decode:moe:b64", "cta1_s1", 1.0369),
    ("gemv:b1", "stream_cs_nt", 1.0176),
])
def test_nonbinding_prior(motif, first, gain):
    key = "gfx942:" + motif
    prior = next(p for p in BANK.priors if p.motif_key == key)
    assert prior.expected_gain_ratio == gain
    ordered = BANK.evaluate_priors(key, prior.ranked_candidates[::-1], "rho0")
    assert ordered == (*prior.ranked_candidates, "rho0") and ordered[0] == first


def _mig20():
    hw = EXTENDED_HARDWARE_PROFILES[MIG].knowledge
    return replace(hw, execution=replace(hw.execution, cores=20), schedule_arch="sm103")


@pytest.mark.parametrize("target,cores", [
    (MI, 304), (MIG, 18), (_mig20(), 20), (M5, 80), (L4, 58), (V6, 1), (V5, 1), ("cpu", 24),
], ids=["MI300X", "MIG18", "MIG20", "M5", "L4", "v6e", "v5e", "CPU"])
def test_offline_targets_and_wave_tails(target, cores):
    hw = resolve_target_hardware(target)
    assert hw.cores == cores
    topo = chiplet_topology_for_target(target)
    if target == MI:
        assert topo == ChipletTopology(8, 4 << 20, 256 << 20, 1, True)
    elif target == M5:
        assert topo == ChipletTopology(2, hw.l2_bytes // 2, hw.l2_bytes)
    else:
        assert topo == ChipletTopology(1, hw.l2_bytes or 1 << 20, 0)
    for query in (LaunchSolveQuery("dense_gemm", 33, 2065, 3072, occ_per_cu=2),
                  LaunchSolveQuery("moe_grouped_gemm", 33, 2048, 3072, expert_counts=(32, 0, 1)),
                  LaunchSolveQuery("flash_decode", batch=3, h_q=8, h_kv=2, seq_len=4097)):
        best, candidates = solve_launch_geometry_detailed(query, target)
        assert best == min(candidates, key=lambda c: c.conservative_us)
        assert best.geometry == solve_launch_geometry(query, target)
        assert len({c.candidate_id for c in candidates}) == len(candidates)
        for item in candidates:
            g = item.geometry
            validate_launch_geometry(g, topology=topo)
            assert g.waves == item.waves == ceil(item.grid / (cores * query.occ_per_cu))
            assert g.cu_fill_fraction == item.cu_fill_fraction == item.grid / (cores * query.occ_per_cu * g.waves)
            assert item.estimated_us == max(item.compute_us, item.memory_us) + item.join_us
            if g.split_k * g.split_kv > 1:
                assert item.workspace_bytes > 0 and item.join_us > hw.serial_drain_us + hw.issue_us
            else:
                assert item.join_us == item.workspace_bytes == 0
            if g.op_kind == "moe_grouped_gemm":
                assert item.grid == (ceil(32 / g.bm) + 1) * ceil(query.N / g.bn) * g.split_k
                if g.atom_kind == MFMA:
                    assert g.bm >= 16
            if g.op_kind != "flash_decode":
                assert g.swizzle_group * 2 * g.bm * query.K <= topo.domain_l2_bytes
                assert query.K % (g.split_k * 64) == 0
            if g.r_intra > 1 or target == MI and g.atom_kind == MFMA:
                assert g.cache_policy == CachePolicy.DEFAULT


def test_record_resolution_and_unknown_sku():
    assert resolve_target_hardware(EXTENDED_HARDWARE_PROFILES[M5]) == resolve_target_hardware(M5)
    assert resolve_target_hardware(HETEROGENEOUS_PROFILES["apple10_cpu_ane"].knowledge) == resolve_target_hardware("cpu")
    anonymous = replace(resolve_target_hardware(MI).knowledge, schedule_arch=None)
    assert chiplet_topology_for_target(anonymous) == chiplet_topology_for_target(MI)
    assert not chiplet_topology_for_target(replace(anonymous, execution=replace(
        anonymous.execution, dies=1))).supports_domain_swizzle
    with pytest.raises(ValueError):
        resolve_target_hardware("not_a_device")


def test_wave_neighbors():
    assert enumerate_wave_aligned_splits(42, 304, 1, 16) == (1, 2, 4, 7, 8, 14, 15, 16)
    assert enumerate_wave_aligned_splits(42, 152, 2, 16, allow_non_pow2=False,
                                         extra_splits=(3, 7)) == (1, 2, 4, 8, 16)
    assert enumerate_wave_aligned_splits(42, 304, 1, 16, k=42 * 64, required_divisor_k=64,
                                         extra_splits=(-1, 0, 3, 17)) == (1, 2, 3, 7, 14)
    assert enumerate_wave_aligned_splits(100, 18, 1, 5) == (1, 2, 3, 4, 5)
    with pytest.raises(ValueError):
        enumerate_wave_aligned_splits(0, 18, 1, 8)


@pytest.mark.parametrize("target,split", [(MIG, 9), (_mig20(), 10), ("cpu", 12)])
def test_wave_fill_can_promote_nonpow2(target, split):
    q = LaunchSolveQuery("flash_decode", batch=1, h_q=8, h_kv=2, seq_len=8192)
    g = solve_launch_geometry(q, target)
    assert g.split_kv == split and g.cu_fill_fraction == 1.
    locked = solve_launch_geometry(replace(q, allow_non_pow2=False), target)
    assert not locked.split_kv & (locked.split_kv - 1)


@pytest.mark.parametrize("width", [2048, 4096])
def test_oproj_and_join_exposure(width):
    q = LaunchSolveQuery("dense_gemm", 64, width, 4096, batch=64, op_role="o_proj")
    best, options = solve_launch_geometry_detailed(q, MI)
    assert best.candidate_id == "64x32_s4_xcd" and best.observed
    g = best.geometry
    assert (g.bm, g.bn, g.split_k, g.domain_swizzle) == (64, 32, 4, True)
    control = next(c for c in options if c.candidate_id == "64x16_s1_xcd")
    assert control.observed
    assert 1 - best.estimated_us / control.estimated_us == pytest.approx(
        .5817 if width == 2048 else .4410, abs=.0005)
    assert solve_launch_geometry(replace(q, serial_drain_us=100.), MI).split_k == 1
    assert control.geometry.swizzle_group == 8
    # Empty bank uses 100% pure analytical pricing (zero receipt lookups).
    _, pure = solve_launch_geometry_detailed(q, MI, RobustInsightBank())
    assert all(not c.observed for c in pure)
    # Unmeasured MI300X shape uses pure analytical pricing even with default bank.
    _, unmeasured = solve_launch_geometry_detailed(
        LaunchSolveQuery("dense_gemm", 64, 3072, 3072, batch=64, op_role="o_proj"), MI)
    assert all(not c.observed for c in unmeasured)


@pytest.mark.parametrize("batch,kv,winner", [(16, 4, "v2h4_s8"), (16, 8, "v2h4_s8"), (64, 4, "cta1_s1")])
def test_decode(batch, kv, winner):
    q = LaunchSolveQuery("flash_decode", batch=batch, h_kv=kv, extra_splits=(7,))
    best, candidates = solve_launch_geometry_detailed(q, MI)
    assert best.candidate_id == winner and best.geometry.domain_swizzle == (batch == 64)
    assert all(not c.geometry.split_kv & (c.geometry.split_kv - 1) for c in candidates)
    if batch == 16:
        assert best.workspace_bytes == 528 * 8 * batch * q.h_q
        assert solve_launch_geometry(replace(q, alpha_drain=100.), MI).split_kv == 1
        # Exact measured F3 receipt for v2h4_s4 (not collapsed to control time).
        s4 = next(c for c in candidates if c.candidate_id == "v2h4_s4")
        cta0 = next(c for c in candidates if c.candidate_id == "cta0_s1")
        assert s4.observed and cta0.observed and s4.estimated_us > cta0.estimated_us
    if batch == 64 and kv == 4:
        # Qwen3-30B B64 gqa_cta_split<4,8>: 4 heads/CTA -> 2 groups per KV head -> 512 CTAs.
        assert best.geometry.bm == 4 and best.grid == 512


def test_odd_gqa_ratio_and_coherent_saturation():
    # Odd GQA ratio=3 has no 2- or 4-head divisor -> uses executable 1-head width.
    q_odd = LaunchSolveQuery("flash_decode", batch=2, h_q=15, h_kv=5, seq_len=1024)
    _, items = solve_launch_geometry_detailed(q_odd, L4)
    assert all(c.geometry.bm == 1 and (q_odd.h_q // q_odd.h_kv) % c.geometry.bm == 0 for c in items)
    # MI300X coherent_1tg_gbs=22.302 -> saturation ~203 < 304 CUs: grid=256 saturates memory
    # while remaining a partial compute wave across occ_per_cu in (1, 2).
    for occ in (1, 2):
        q = LaunchSolveQuery("dense_gemm", 64, 2048, 4096, occ_per_cu=occ)
        _, opts = solve_launch_geometry_detailed(q, MI, RobustInsightBank())
        cand = next(c for c in opts if c.candidate_id == "64x32_s4_xcd")
        assert cand.grid == 256 and cand.cu_fill_fraction == 256 / (304 * occ)
        assert cand.eta_mem == pytest.approx(1.0)


def test_hard_gates_without_hints_and_rho0_protection():
    empty = RobustInsightBank()
    q = LaunchSolveQuery("dense_gemm", 1, 2048, 4096)
    assert solve_launch_geometry(q, MI).cache_policy == CachePolicy.STREAM_CS_NT
    assert solve_launch_geometry(q, MI, empty).cache_policy == CachePolicy.DEFAULT
    for reuse, batch, atom in [(2, 1, "gemv"), (1, 16, "gemv"), (1, 1, MFMA)]:
        items = solve_launch_geometry_detailed(replace(q, r_intra=reuse, batch=batch, atom_kind=atom), MI, empty)[1]
        assert all(c.geometry.cache_policy == CachePolicy.DEFAULT for c in items)
    assert not any(c.geometry.domain_swizzle for c in solve_launch_geometry_detailed(q, MI, empty)[1])
    # Protect canonical_rho0 against candidate-level, swizzle-level, AND NT-policy pruners.
    rule = PredicatedDominancePruner("test", "cta0_s1", "cta1_s1", PredicateCompare("==", 1, 1), .01, RECEIPT)
    bank = RobustInsightBank(pruners=(rule,))
    query = LaunchSolveQuery("flash_decode", batch=64, h_kv=4, canonical_rho0="cta0_s1")
    assert "cta0_s1" in {x.candidate_id for x in solve_launch_geometry_detailed(query, MI, bank)[1]}
    query = replace(query, canonical_rho0="cta1_s1")
    assert "cta0_s1" not in {x.candidate_id for x in solve_launch_geometry_detailed(query, MI, bank)[1]}

    kill_swizzle = PredicatedDominancePruner(
        "kill_swiz", "domain_swizzle_on", "domain_swizzle_off", PredicateCompare("==", 1, 1), .01, RECEIPT)
    _, kept_swiz = solve_launch_geometry_detailed(
        LaunchSolveQuery("flash_decode", batch=64, h_kv=4, canonical_rho0="cta1_s1"),
        MI, RobustInsightBank(pruners=(kill_swizzle,)))
    assert "cta1_s1" in {x.candidate_id for x in kept_swiz}

    kill_nt = PredicatedDominancePruner(
        "kill_nt", "stream_cs_nt", "default", PredicateCompare("==", 1, 1), .01, RECEIPT)
    _, kept_nt = solve_launch_geometry_detailed(
        LaunchSolveQuery("dense_gemm", 1, 2048, 4096, canonical_rho0="1x64_s1_linear_nt"),
        MI, RobustInsightBank(pruners=(kill_nt,)))
    assert "1x64_s1_linear_nt" in {x.candidate_id for x in kept_nt}


def test_codec_pricing_tpu_single_core_and_t4_drain():
    # Codec registry byte accounting: bf16 > fp8 > q4_g64, unknown codec rejected.
    _, q4 = solve_launch_geometry_detailed(LaunchSolveQuery("dense_gemm", 1, 4096, 4096, quant_codec="q4_g64"), L4)
    _, fp8 = solve_launch_geometry_detailed(LaunchSolveQuery("dense_gemm", 1, 4096, 4096, quant_codec="fp8"), L4)
    _, bf16 = solve_launch_geometry_detailed(LaunchSolveQuery("dense_gemm", 1, 4096, 4096, quant_codec="bf16"), L4)
    q4_m = next(c.memory_us for c in q4 if c.candidate_id == "1x64_s1_linear")
    fp8_m = next(c.memory_us for c in fp8 if c.candidate_id == "1x64_s1_linear")
    bf16_m = next(c.memory_us for c in bf16 if c.candidate_id == "1x64_s1_linear")
    assert q4_m < fp8_m < bf16_m
    with pytest.raises(ValueError):
        LaunchSolveQuery("dense_gemm", 1, 4096, 4096, quant_codec="mystery_q3")

    # Single-core TPU prohibits split-K on GEMM/MoE and rejects explicit split_k > 1 Q4 launch.
    for tpu in (V6, V5):
        _, opts = solve_launch_geometry_detailed(LaunchSolveQuery("dense_gemm", 32, 2048, 4096), tpu)
        assert all(c.geometry.split_k == 1 for c in opts)
        bad_q4 = canonical_q4_launch(m=64, n=2048, k=4096, bindings_digest=RECEIPT, tile_hint=6432, split_k=4)
        with pytest.raises(ERROR):
            solve_launch_geometry(LaunchSolveQuery("dense_gemm", q4_launch=bad_q4), tpu)

    # T4 reference has signed negative serial_drain_us (-0.535 us); Wave 71 exposure must never go negative.
    t4 = reference_hw_knowledge("tesla_t4_sm75")
    assert t4.sync.serial_drain_us < 0
    _, t4_opts = solve_launch_geometry_detailed(
        LaunchSolveQuery("dense_gemm", 64, 2048, 4096, alpha_drain=4.0), t4)
    assert all(c.join_us >= 0. for c in t4_opts)
    t4_plan = hw_solver.solve_hardware_plan(
        t4, hw_solver.WorkloadQuery(M=64, N=2048, K=4096, allowed_dtypes=("fp16",), split_k_candidates=(2, 4)),
        use_wave71_pricing=True, alpha_drain=4.0)
    assert dict(t4_plan.rationale)["barrier_us"] >= 0.


def test_independent_analytical_cost_oracle():
    # Verify exact analytical memory, compute and split-K join cost against first-principles formula.
    l4 = resolve_target_hardware(L4)
    q = LaunchSolveQuery("dense_gemm", 64, 2048, 4096, quant_codec="bf16", alpha_drain=1.5)
    _, opts = solve_launch_geometry_detailed(q, L4, RobustInsightBank())
    cand = next(c for c in opts if c.candidate_id == "64x64_s2_linear")
    assert not cand.observed and cand.uncertainty_us == 0.
    base, split, cores = 32, 2, l4.cores  # 58 SMs
    grid = base * split  # 64
    waves = ceil(grid / cores)  # 2
    eta_wave = grid / (cores * waves)  # 64/116
    sat = min(cores, l4.dram_read_gbs / l4.coherent_1tg_gbs)
    eta_mem = grid / (cores + max(grid - cores, sat))
    assert cand.grid == grid and cand.waves == waves
    assert cand.cu_fill_fraction == pytest.approx(eta_wave)
    assert cand.eta_mem == pytest.approx(eta_mem)
    partials = 4 * split * 64 * 2048
    expected_join = (l4.serial_drain_us * 1.5 + l4.issue_us
                     + partials * (1 / l4.dram_write_gbs + 1 / l4.dram_read_gbs) / 1000
                     + 64 * 2048 * (split - 1) / (1e6 * l4.vector_tops))
    assert cand.join_us == pytest.approx(expected_join)


@pytest.mark.parametrize("grouped", [False, True])
def test_generated_and_explicit_q4_wire_parity(grouped):
    kind = "moe_grouped_gemm" if grouped else "dense_gemm"
    q = LaunchSolveQuery(kind, 64, 2048, 4096, expert_count=128 if grouped else 0,
                         link_q4_launch=True, op_role="o_proj")
    best, options = solve_launch_geometry_detailed(q, MI)
    for item in options:
        launch = Q4LaunchV1.from_dict(strict_loads_json(canonical_json(item.q4_launch.to_dict())))
        geom = LaunchGeometryV1.from_dict(strict_loads_json(canonical_json(item.geometry.to_dict())))
        assert geom.canonical_digest() == item.geometry.canonical_digest()
        assert geom.q4_launch_key == launch.cache_key()
        geom.validate_q4_launch_match(launch)
        assert launch.workspace_bytes == item.workspace_bytes
        with pytest.raises(ERROR):
            geom.validate_q4_launch_match(replace(launch, bindings_digest="11" * 32))
    launch = best.q4_launch
    assert (launch.bm, launch.bn, launch.bk, launch.split_k) == (
        (16, 32, 256, 1) if grouped else (64, 32, 64, 4))
    assert solve_launch_geometry(LaunchSolveQuery(kind, q4_launch=launch), MI) == best.geometry
    with pytest.raises(ERROR):
        solve_launch_geometry(replace(q, q4_launch=replace(launch, bk=17)), MI)
    with pytest.raises(ERROR):
        solve_launch_geometry(replace(q, q4_launch=launch, K=2048), MI)


def test_q4_rejections_and_small_tile():
    launch = canonical_q4_launch(m=16, n=128, k=512, bindings_digest=RECEIPT, tile_hint=16)
    assert solve_launch_geometry(LaunchSolveQuery("dense_gemm", q4_launch=launch), MI).bk == 512
    with pytest.raises(ERROR):
        solve_launch_geometry(LaunchSolveQuery("moe_grouped_gemm", q4_launch=launch), MI)
    with pytest.raises(ERROR):
        LaunchSolveQuery("flash_decode", q4_launch=launch)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_affine_repair(sign):
    assert step_f16_toward_zero(sign * 2186.) == sign * 2184.
    assert step_f16_toward_zero(0.) == 0.
    assert to_f16(2185.) == 2184.
    a = certify_subbyte_group(-9. * sign, 2186. * sign, codes=np.arange(16, dtype=np.uint8))
    assert a.contract.admit_branchless_finite and a.repaired and a.recoded
    assert a.certified_scale_f16 == sign * 2184. and a.scale_steps == 1
    assert a.max_endpoint == 32751. and a.codes == tuple(range(16))
    assert a.contract.provenance_digest == digest_json(
        ("q4_g64", 4, -9. * sign, 2184. * sign, 32768., "gfx942", "native_cvt", True))
    assert SubbyteDequantContractV1.from_dict(a.contract.to_dict()) == a.contract
    b = certify_subbyte_group(sign * -9., sign * 2186., allow_repair=False)
    assert b.max_endpoint == 32781. and not b.contract.admit_branchless_finite
    assert not b.repaired and not b.recoded


def test_tensor_endpoint_and_zero_scale():
    groups = certify_subbyte_tensor(
        [-9., 0., 40000.], [2186., 1., -1.], raw_values=[[0., 2185., 40000.], [1.], [2.]])
    assert groups.repaired_groups == groups.rejected_groups == 1
    assert groups.max_endpoint == 40000 and not groups.all_finite_certified
    assert not groups.summary_contract.admit_branchless_finite
    assert groups.groups[0].codes == (0, 1, 15)
    assert groups.summary_contract.provenance_digest == groups.provenance_digest
    good = certify_subbyte_tensor(np.array([[-9., 9.]]), [[2186., -2186.]], codes=np.array([[[0, 15], [1, 2]]]))
    assert good.all_finite_certified and good.repaired_groups == 2
    assert good.summary_contract.admit_branchless_finite and good.max_endpoint == 32751.
    tiny = certify_subbyte_group(0., 2**-24, endpoint_limit=2**-25, codes=(0, 15))
    assert tiny.scale_steps == 1 and tiny.certified_scale_f16 == 0. and tiny.codes == (0, 0)
    assert certify_subbyte_group(0., 1., quant_codec="u8_g64", bits=8).contract.q_max == 255
    # P0 regression: mismatched codec width & signed codecs must be rejected.
    with pytest.raises(ERROR, match="bits=4"):
        certify_subbyte_group(0., 4608., quant_codec="q4_g64", bits=3)
    for bad_codec, bad_bits in [("q4_g64", 8), ("w4a8", 4), ("nvfp4", 4), ("bf16", 4), ("u8_g64", 4)]:
        with pytest.raises(ERROR):
            certify_subbyte_group(0., 1., quant_codec=bad_codec, bits=bad_bits)
    # P1 regression: raw_values and code lengths validated unconditionally (even with 0 repair steps).
    with pytest.raises(ERROR, match="nonfinite"):
        certify_subbyte_group(0., 1., raw_values=[1., float("nan")])
    with pytest.raises(ERROR, match="mismatched"):
        certify_subbyte_group(0., 1., codes=(0, 1), raw_values=[0.])
    with pytest.raises(ERROR, match="nonfinite"):
        certify_subbyte_group(-9., 2186., allow_repair=False, raw_values=[inf])


@pytest.mark.parametrize("value", [inf, -inf, float("nan"), 65536.])
def test_reject_nonfinite(value):
    with pytest.raises(ERROR):
        certify_subbyte_group(value, 1.)
    with pytest.raises(ERROR):
        certify_subbyte_group(1., value)


@pytest.mark.parametrize("kwargs", [
    dict(bits=0), dict(bits=9), dict(endpoint_limit=0), dict(endpoint_limit=32769),
    dict(extraction_kind="magic_bias"), dict(codes=(16,)), dict(provenance_digest=""),
])
def test_invalid_metadata(kwargs):
    with pytest.raises(ERROR):
        certify_subbyte_group(0., 1., **kwargs)


def test_fusion_pricing_and_atomic_order():
    spec = FusionCandidateSpec("combine", "EXACT", 2, 1., 1.5, 1_000_000, 1000.,
                               4., 8, True, extra_body_savings_us=.75, layers=3)
    result = price_fusion_candidate(spec)
    assert result.decision is None and not result.admitted and not result.should_fuse
    assert result.rejection_reason == "EXACT forbids FP32 atomicAdd"
    with pytest.raises(ERROR, match="EXACT forbids"):
        price_fusion_candidate(spec, strict=True)
    bounded = replace(spec, order_policy="BOUNDED")
    result = price_fusion_candidate(bounded)
    assert result.should_fuse and result.decision.drain_savings_us == 3.
    assert result.decision.traffic_savings_us == 1. and result.total_step_savings_us == 2.25
    assert not price_fusion_candidate(bounded, min_margin_us=.75).should_fuse
    profile = load_fusion_cost_profile(resolve_target_hardware(MI).knowledge)
    assert estimate_reg_pressure_cost_us(-8, 48, 10., profile) == 0.
    assert estimate_reg_pressure_cost_us(96, 48, 10., profile) == 10.
    assert estimate_reg_pressure_cost_us(224, 48, 10., profile) == inf
    # Nonfinite register pressure returns an explicit rejected evaluation (non-strict) and raises (strict).
    infeasible = replace(bounded, reg_pressure_cost_us=inf)
    rej = price_fusion_candidate(infeasible)
    assert not rej.admitted and not rej.should_fuse and rej.decision is None
    assert rej.rejection_reason == "infeasible register pressure"
    with pytest.raises(ERROR):
        price_fusion_candidate(infeasible, strict=True)


def test_fusion_ranking():
    assert (ALPHA_DRAIN_SYNTHETIC, ALPHA_DRAIN_DENSE_B64, ALPHA_DRAIN_MOE_B1,
            ALPHA_DRAIN_MOE_B64, WAVE67_MI300X_SERIAL_DRAIN_US) == (1., 1.043, 1.653, 1.727, 1.0005)
    router, combine, atomic = recommend_wave71_fusions(MI, include_atomic_candidate=True)
    assert router.fusion_id == "router_topk_parallel_group_build" and router.should_fuse
    assert router.total_step_savings_us == pytest.approx(2679.10)
    assert router.decision.alpha_drain == 1.727 and router.decision.serial_drain_us == pytest.approx(2 * 1.0005)
    assert combine.fusion_id == "moe_combine_only" and combine.total_step_savings_us == pytest.approx(100.53)
    assert not atomic.admitted and atomic.fusion_id == "moe_down_atomic_combine"
    assert all(r.admitted for r in recommend_wave71_fusions(MI, include_atomic_candidate=True,
                                                            order_policy="BOUNDED"))
    attn, router, combine = recommend_wave71_fusions(MI, batch=1)
    assert attn.fusion_id == "attn_reduce_single_pass" and attn.should_fuse
    assert attn.total_step_savings_us == pytest.approx(1208.36)
    assert attn.decision.intermediate_bytes == 2 * 528 * 1 * 32 * 64
    assert router.should_fuse and router.total_step_savings_us == pytest.approx(702.15)
    assert router.decision.serial_drain_us == pytest.approx(1.0005)  # no moe_group_build at B=1
    assert router.decision.alpha_drain == 1.653
    assert combine.roi_rank_score < router.roi_rank_score
    # Check B=4 and B=16 exact measured receipts & split counts.
    b4 = {r.fusion_id: r for r in recommend_wave71_fusions(MI, batch=4)}
    assert b4["attn_reduce_single_pass"].total_step_savings_us == pytest.approx(609.80)
    assert b4["attn_reduce_single_pass"].decision.intermediate_bytes == 2 * 528 * 4 * 32 * 32
    assert b4["router_topk_parallel_group_build"].decision.serial_drain_us == pytest.approx(1.0005)
    b16 = {r.fusion_id: r for r in recommend_wave71_fusions(MI, batch=16)}
    assert b16["attn_reduce_single_pass"].total_step_savings_us == pytest.approx(164.07)
    assert b16["attn_reduce_single_pass"].decision.intermediate_bytes == 2 * 528 * 16 * 32 * 8
    assert b16["router_topk_parallel_group_build"].decision.serial_drain_us == pytest.approx(2 * 1.0005)
    assert b16["router_topk_parallel_group_build"].total_step_savings_us == pytest.approx(732.91 + 692.27)
    dense, = recommend_wave71_fusions(MI, batch=1, is_moe=False, layers=32)
    assert dense.total_step_savings_us == pytest.approx(802.73)
    assert recommend_wave71_fusions(L4)[0].decision.alpha_drain == 1.


# Canonical SHA-256 of the entire ordered plan list at a5151b374, before opt-in changes.
@pytest.mark.parametrize("sku,legacy", [
    (MI, "c059e42e8eb813676b5e244550c0dcd89c9015a8bec65f9ae4b0c093931bf11c"),
    (MIG, "ecaf88f8cbc557507d7a1833ac41798ac1a4494ed6563f4db897f76872f19e9f"),
    (L4, "73508cd01ef178432fc08fa9b66181962d7955edb52664b1b2c8cfc36358182c"),
    (M5, "2550c03779cb54514751165584584d058c6c5f45d8cb09a9ab01c8e00cb0053d"),
    (V6, "8d574a5a9a81fe6b379e0240ae5eb36a3bb96b426e485de2e79bdc84eb05f221"),
    (V5, "aed545d0aa74e474a8ebc0f3f3f73b71d7502e597aecf64c9bcccbbeae7826a6"),
])
def test_legacy_plan_digest(sku, legacy):
    target = resolve_target_hardware(MI).knowledge if sku == MI else EXTENDED_HARDWARE_PROFILES[sku]
    plans = hw_solver.enumerate_hardware_plans(target)
    assert digest_json([asdict(p) for p in plans]) == legacy
    options = dict(use_wave71_pricing=False, occ_per_cu=3, alpha_drain=1.727)
    assert plans == hw_solver.enumerate_hardware_plans(target, **options)
    assert plans[0] == hw_solver.solve_hardware_plan(target, **options) == hw_solver.solve_hardware_plan(target)
    # Also verify legacy invariance on working_set_bytes and split_overlay paths when disabled.
    ws_base = hw_solver.enumerate_hardware_plans(target, working_set_bytes=16 << 20)
    ws_off = hw_solver.enumerate_hardware_plans(target, working_set_bytes=16 << 20, **options)
    assert digest_json([asdict(p) for p in ws_base]) == digest_json([asdict(p) for p in ws_off])
    ov = SplitCostOverlay(1.5, issue_us=.5)
    ov_base = hw_solver.enumerate_hardware_plans(target, split_overlay=ov)
    ov_off = hw_solver.enumerate_hardware_plans(target, split_overlay=ov, **options)
    assert digest_json([asdict(p) for p in ov_base]) == digest_json([asdict(p) for p in ov_off])
    opt = hw_solver.solve_hardware_plan(target, use_wave71_pricing=True)
    assert dict(opt.rationale)["waves"] >= 1 and all(ok for _, ok in opt.guardrails)


def test_wave71_calls_evaluator_and_slices_lhs(monkeypatch):
    hw = resolve_target_hardware(MI).knowledge
    q = hw_solver.WorkloadQuery(M=64, N=6464, K=3072, allowed_dtypes=("bf16",),
                                split_k_candidates=(1, 3, 4, 7), dispatch_mode="device")
    calls = []
    evaluate = hw_solver.evaluate_split_k_cost

    def capture(**args):
        calls.append(args)
        return evaluate(**args)

    monkeypatch.setattr(hw_solver, "evaluate_split_k_cost", capture)
    hw_solver.enumerate_hardware_plans(hw, q)
    assert not calls
    plans = hw_solver.enumerate_hardware_plans(hw, q, use_wave71_pricing=True,
                                               alpha_drain=1.727, occ_per_cu=2)
    assert len(calls) == len(plans) and {p.split_k for p in plans} == {1, 3, 4}
    assert all(dict(hw_solver.check_hardware_guardrails(hw, p, q))["G5_SPLIT_K_LEGAL"] for p in plans)
    for args in calls:
        assert args["cores"] == 608
        assert args["serial_drain_us"] == hw.sync.serial_drain_us * 1.727
        traffic = args["weight_bytes"] + args["split_k"] * args["replicated_input_bytes"]
        assert traffic == 2 * q.K * (q.N + q.M * args["grid"])
    for plan in plans:
        detail = dict(plan.rationale)
        grid = detail["grid"] * plan.split_k
        assert detail["waves"] == ceil(grid / 608)
        assert detail["eta_wave"] == grid / (608 * detail["waves"])
        if plan.split_k > 1:
            assert plan.sync_mode == "two_stage"
            assert detail["barrier_us"] == hw.sync.serial_drain_us * 1.727 + hw.sync.issue_us
            assert detail["workspace_bytes"] == 4 * plan.split_k * q.M * q.N
            assert detail["workspace_us"] > 0
    overlay = SplitCostOverlay(2., issue_us=.5)
    plan = hw_solver.solve_hardware_plan(hw, replace(q, split_k_candidates=(3,)),
                                         use_wave71_pricing=True, alpha_drain=1.5, split_overlay=overlay)
    assert dict(plan.rationale)["barrier_us"] == 3.5
