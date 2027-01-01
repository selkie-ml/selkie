"""CPU integration of Wave 63 transforms, exact allocation, lowering and admission."""
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction
import subprocess
import sys

import numpy as np
import pytest

import selkie as sk
from selkie.codegen.quality_emit import ref_r1_topk_lmhead_q8
from selkie.contracts import VerificationError
from selkie.core_ir import CoreGraph, CoreNode, CoreOp, CoreTensor, verify_graph
from selkie.core_ir.lower_from_spec import lower_from_spec
from selkie.core_ir.quality_epilogue import (
    R1TopKEpilogueSpec, attach_quality_epilogue, extract_quality_epilogue, verify_quality_epilogue,
)
from selkie.lower import fusion, quality_plan as quality
from selkie.lower.joint_selection import select_joint
from selkie.lower.sku_planner import nvidia_profile_from_table, plan_model_on_sku, plan_sku_execution
from selkie.quality_uplift import apply_smoothquant_then_lsq, kv_k_smooth_paired_dyadic
from selkie.quality_uplift_budget import (
    MINIMAX_SLICES, MicroPanelSlice, Supernode, SupernodeVariant, check_primal_duality,
    profile_post_tier0_minimax, verify_allocation_plan,
)
from selkie.rope import RoPESpec
from selkie.target import SYNTHETIC_M5U_PROFILE as PROFILE


DIGESTS = dict(bundle_sha256="a" * 64, cal_sha256="b" * 64, spec_sha256="c" * 64)
DEFAULT = quality.build_default_transform_manifest(**DIGESTS)


def _manifest(paired):
    rng = np.random.default_rng(63)
    weights = (rng.standard_normal((8, 4096), dtype=np.float32),)
    s, gamma, ((codes, _, reconstructed),) = apply_smoothquant_then_lsq(
        np.ones(4096, "f4"), weights, rng.uniform(0.1, 4, 4096))
    assert codes.dtype == np.int8 and np.isfinite(reconstructed).all()
    scales = None
    if paired:
        k = np.ones((4, 8, 128), "f4")
        k[:, 0] *= 256
        k[:, 1] /= 256
        q = np.ones((4, 32, 128), "f4")
        scales = kv_k_smooth_paired_dyadic(k, q, RoPESpec("neox", 128, 128))[None]
    return quality.build_default_transform_manifest(
        **DIGESTS, smooth_s=np.stack([s, s])[None], gamma_fp32=np.stack([gamma, gamma])[None],
        kv_s_paired=scales)


def _profile(manifest):
    state = quality.tier0_state_from_manifest(manifest)
    panel = tuple(MicroPanelSlice(name, (9, i, 3), L_user=0)
                  for i, name in enumerate(MINIMAX_SLICES))

    def matrix(role, size, errors):
        base = SupernodeVariant("base", "Q4_G64", 0, Fraction(), tuple(map(Fraction, errors)))
        upgrade = SupernodeVariant("upgrade", "Q8_G64", size, Fraction(1, 10), (Fraction(1),) * 4)
        return Supernode(role, "matrix", role, 0, (base, upgrade))

    nodes = (matrix("up_proj", 64, (6, 2, 4, 2)), matrix("down_proj", 128, (2, 6, 4, 2)))
    return profile_post_tier0_minimax(state, panel, nodes, L_user=0)


def _graph():
    x = CoreTensor(0, "x", (4096,), "f32")
    node = CoreNode(CoreOp.SemiringMap, (0,), (1,))
    return CoreGraph((x, replace(x, id=1, name="y")), (0,), (node,), (1,))


@pytest.mark.parametrize("paired", [False, True], ids=["fwht_b64", "paired_smooth"])
def test_transform_to_verified_kernels(paired):
    manifest = _manifest(paired)
    profile = _profile(manifest)
    table = profile.table
    state = table.tier0_state
    assert profile.L_user == table.L_user == state.L_user == 0
    assert state.transform_digest == bytes.fromhex(manifest.content_sha256)
    assert state.kv_transform == ("paired_dyadic_smooth" if paired else "kv_fwht_b64")
    assert state.kv_scales_paired_dyadic is paired and state.fwht_block_size == 64
    assert state.kv_scales_log2 == ((-4, 0, 4) if paired else ())
    assert manifest.kv_mode == ("paired_smooth" if paired else "fwht_b64")
    assert manifest.fp32_master_residual and manifest.res_fp32_chunk == 2048

    limits = dict(max_extra_ms=Fraction(1, 10), max_linf_margin=0)
    forward = quality.build_tier0_quality_plan(
        manifest, profile=profile, max_extra_bytes=64, head_q4_active=True,
        r1_byte_budget=33792, **limits)
    bound = forward.allocation_plan.d_minimax_mbpb
    reverse = quality.build_tier0_quality_plan(
        manifest, supernode_table=table, max_distortion_mbpb=bound, head_q4_active=True, **limits)
    dual, left, right = check_primal_duality(table, 64, bound, **limits)
    assert dual and left == forward.allocation_plan and right == reverse.allocation_plan
    assert left.mode == "min_distortion" and right.mode == "min_cost"
    for plan in (forward, reverse):
        quality.validate_quality_plan(plan, table=table)
        allocation = plan.allocation_plan
        assert verify_allocation_plan(table, allocation)
        assert allocation.proven_optimal and allocation.duality_gap == 0
        assert allocation.chosen_variant_ids == ("upgrade", "base")
        assert allocation.total_delta_bytes == 64 and allocation.max_linf_margin == 0
        assert plan.verified_table_digest == allocation.table_digest == table.table_digest
        assert plan.tier0_state == state and plan.r1_auto_selected
        assert plan.attrs.q_rope_mul_s is plan.cost.q_rope_mul_s is paired
        assert plan.attrs.k_pack_op == plan.cost.k_pack_op == (
            "paired_dyadic_div" if paired else "fwht_b64")
        assert not plan.precision.flash_attn_inner_loop_modified

    graph = _graph()
    attached, report = quality.attach_and_verify_quality_plan(graph, forward, require_r1_topk=True)
    assert not graph.annotations and verify_graph(attached).digest == report.graph_digest
    assert report.ok and report.manifest_authenticated
    assert report.core_op_count == len(CoreOp) == 22
    assert report.flash_attn_vgpr_delta == forward.cost.flash_attn_vgpr_delta == 0
    assert report.res_fp32_chunk == 2048 and report.scratch_bytes == 32 << 20
    assert report.r1_topk_enabled and report.r1_topk_read_bytes == 33792
    assert extract_quality_epilogue(attached)["attrs"] == forward.attrs
    expected = {"chunked_fp32_residual", "r1_topk_lmhead_q8", "k_pack_" + report.k_pack_op}
    if paired:
        expected.add("q_rope_dyadic_scale")
    else:
        expected.add("q_fwht_b64")
    keys = set()
    for target in ("cuda", "hip", "metal4", "tpu_pallas"):
        kernel = quality.emit_quality_plan_kernels(target, forward)
        assert set(kernel.entry_points) == expected
        assert all(f"{name}(" in kernel.source for name in expected)
        assert kernel.metadata["flash_attn_vgpr_delta"] == 0
        assert kernel.metadata["scratch_bytes"] == forward.cost.res_fp32_scratch_bytes
        assert kernel.metadata["r1_topk_read_bytes"] == forward.cost.r1_topk_read_bytes
        assert kernel.cache_key == quality.emit_quality_plan_kernels(target, reverse).cache_key
        keys.add(kernel.cache_key)
    assert len(keys) == 4


def test_defaults_and_r1_admission():
    base = quality.build_tier0_quality_plan(DEFAULT)
    assert base.tier0_state.kv_transform == "kv_fwht_b64"
    assert base.attrs.k_pack_op == "fwht_b64" and not base.attrs.q_rope_mul_s
    assert base.r1_topk is base.allocation_plan is base.verified_table_digest is None
    assert not base.r1_auto_selected and base.cost.total_extra_bytes == 32 << 20
    assert base.cost.r1_topk_read_bytes == base.cost.r1_topk_latency_us == 0
    assert base.cost.total_extra_us == base.cost.kv_epilogue_latency_us > 0
    with pytest.raises(FrozenInstanceError):
        base.r1_auto_selected = True
    with pytest.raises(FrozenInstanceError):
        base.cost.total_extra_us = 1
    for options in ({}, {"r1_byte_budget": 33792}, {"max_extra_bytes": 33792}):
        plan = quality.build_tier0_quality_plan(DEFAULT, head_q4_active=True, **options)
        assert plan.r1_auto_selected and plan.r1_topk == R1TopKEpilogueSpec()
        assert plan.cost.r1_topk_read_bytes == 33792
        assert plan.cost.r1_topk_latency_us == 12.3
        assert plan.cost.total_extra_bytes == (32 << 20) + 33792
        assert plan.cost.total_extra_us == base.cost.total_extra_us + 12.3
    for options in ({"r1_topk": False}, {"r1_byte_budget": 33791}, {"max_extra_bytes": 0}):
        plan = quality.build_tier0_quality_plan(DEFAULT, head_q4_active=True, **options)
        assert plan.r1_topk is None and not plan.r1_auto_selected and plan.cost == base.cost
    explicit = quality.build_tier0_quality_plan(DEFAULT, r1_topk=True, r1_byte_budget=33792)
    assert explicit.r1_topk.enabled and not explicit.r1_auto_selected
    with pytest.raises(ValueError, match="budget"):
        quality.build_tier0_quality_plan(DEFAULT, r1_topk=True, r1_byte_budget=33791)


def test_r1_uses_unspent_allocation_budget():
    profile = _profile(DEFAULT)
    for remaining in (33791, 33792):
        cap = remaining + 192
        plan = quality.build_tier0_quality_plan(
            DEFAULT, profile=profile, head_q4_active=True, max_extra_bytes=cap)
        assert plan.allocation_plan.total_delta_bytes == 192
        assert plan.r1_auto_selected == (remaining == 33792)
        assert plan.cost.r1_topk_read_bytes + plan.allocation_plan.total_delta_bytes <= cap
    for explicit in (True, R1TopKEpilogueSpec()):
        with pytest.raises(ValueError, match="insufficient R1 byte budget"):
            quality.build_tier0_quality_plan(DEFAULT, profile=profile, r1_topk=explicit,
                                              max_extra_bytes=192 + 33791)
        for key in ("max_extra_bytes", "r1_byte_budget"):
            with pytest.raises(ValueError, match="insufficient R1 byte budget"):
                quality.build_tier0_quality_plan(DEFAULT, r1_topk=explicit, **{key: 0})


@pytest.mark.parametrize("key", ["max_extra_bytes", "r1_byte_budget", "kv_rows", "kv_heads",
                                 "head_dim", "rotary_dim", "hidden_dim", "vocab_size",
                                 "r1_extra_resident_bytes"])
def test_quality_integer_inputs_reject_booleans(key):
    for flag in (True, False):
        with pytest.raises(ValueError):
            quality.build_tier0_quality_plan(DEFAULT, r1_topk=False, **{key: flag})


def test_disabled_r1_and_budget_validation_before_early_returns():
    disabled = R1TopKEpilogueSpec(enabled=False, stateless=False, prefix_deterministic=False,
                                 hidden_dim=64, vocab_size=10)
    for spec in (False, None, disabled, R1TopKEpilogueSpec()):
        with pytest.raises(ValueError, match="budget"):
            quality.maybe_select_r1_topk(head_q4_active=False, hidden_dim=4096, vocab_size=151936,
                                         r1_topk=spec, available_bytes=False)
    plan = quality.build_tier0_quality_plan(DEFAULT, r1_topk=disabled, head_q4_active=True,
                                            r1_byte_budget=0)
    graph = attach_quality_epilogue(_graph(), DEFAULT, r1_topk=disabled)
    report = verify_quality_epilogue(graph, manifest=DEFAULT)
    assert report.ok and not report.r1_topk_enabled and report.r1_topk_read_bytes == 0
    assert quality.estimate_quality_epilogue_cost(plan.attrs, r1_topk=disabled) == plan.cost
    assert plan.cost.r1_topk_latency_us == plan.cost.r1_topk_read_bytes == 0
    assert "r1_topk_lmhead_q8" not in quality.emit_quality_plan_kernels("cuda", plan).entry_points


@pytest.mark.parametrize("mode", ["overwrite_q8", "delta_q8"])
def test_r1_exact_group_scaling_ties_and_repeated_calls(mode):
    spec = R1TopKEpilogueSpec(top_k=3, hidden_dim=128, vocab_size=6, mode=mode)
    plan = quality.build_tier0_quality_plan(DEFAULT, hidden_dim=128, vocab_size=6, r1_topk=spec)
    assert plan.r1_topk is spec and not plan.r1_auto_selected
    assert plan.cost.r1_topk_read_bytes == 3 * (128 + 4)
    assert plan.cost.r1_topk_latency_us == 12.3 * (396 / 33792)
    h = np.arange(128, dtype=np.float32) - 64
    logits = np.array([3, 4, 4, 9, 4, 1], "f4")
    weights = np.arange(6 * 128).reshape(6, 128).astype(np.int8)
    scales = np.tile(np.array([0.5, 2], "f2"), (6, 1))
    expected = logits.copy()
    ids = [3, 1, 2]
    for i in ids:
        score = sum(int(x) * int(w) * float(scales[i, j // 64])
                    for j, (x, w) in enumerate(zip(h, weights[i])))
        expected[i] = score + (logits[i] if mode == "delta_q8" else 0)
    for _ in range(2):
        actual, selected, nbytes = ref_r1_topk_lmhead_q8(
            h, logits, weights, scales, top_k=spec.top_k, mode=spec.mode)
        np.testing.assert_array_equal(selected, ids)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(logits, [3, 4, 4, 9, 4, 1])
        assert nbytes == plan.cost.r1_topk_read_bytes


def test_cost_scaling_and_resident_weights():
    for paired in (False, True):
        attrs = quality.build_tier0_quality_plan(_manifest(paired)).attrs
        one = quality.estimate_quality_epilogue_cost(attrs, kv_heads=1, head_dim=64)
        many = quality.estimate_quality_epilogue_cost(
            attrs, kv_rows=3, kv_heads=2, head_dim=128, r1_topk=R1TopKEpilogueSpec(),
            r1_extra_resident_bytes=1 << 28)
        assert many.kv_epilogue_latency_us == 12 * one.kv_epilogue_latency_us > 0
        assert many.r1_extra_resident_bytes == 1 << 28
        assert many.total_extra_bytes == (32 << 20) + 33792
        batch = quality.estimate_quality_epilogue_cost(attrs, r1_rows=8, r1_topk=R1TopKEpilogueSpec())
        assert batch.r1_topk_read_bytes == 8 * 33792 and batch.r1_topk_latency_us == 8 * 12.3
        if not paired:
            assert one.kv_epilogue_latency_us == 2 * 15 * .004


def test_allocation_rejects_stale_or_ambiguous_inputs():
    profile = _profile(DEFAULT)
    stale = replace(DEFAULT, cal_sha256="d" * 64)
    with pytest.raises(VerificationError, match="digest"):
        quality.build_tier0_quality_plan(stale, profile=profile, max_extra_bytes=64)
    with pytest.raises(VerificationError, match="KV mode"):
        quality.build_tier0_quality_plan(
            DEFAULT, supernode_table=profile.table, max_extra_bytes=64, kv_cache_mode="kv_int8")
    for options in ({}, dict(max_extra_bytes=64, max_distortion_mbpb=10)):
        with pytest.raises(ValueError, match="max_extra_bytes"):
            quality.build_tier0_quality_plan(DEFAULT, profile=profile, **options)


def test_allocation_requires_replay_and_closed_bounds(monkeypatch):
    profile = _profile(DEFAULT)
    valid = quality.solve_min_distortion(profile.table, 64)
    for invalid, message in ((replace(valid, total_delta_bytes=0), "verification"),
                             (replace(valid, proven_optimal=False), "optimal")):
        monkeypatch.setattr(quality, "solve_min_distortion", lambda *args, **kwargs: invalid)
        with pytest.raises(VerificationError, match=message):
            quality.build_tier0_quality_plan(DEFAULT, profile=profile, max_extra_bytes=64)


def test_allocation_full_state_and_compiled_integrity():
    manifest = _manifest(True)
    table = _profile(manifest).table
    mismatched = replace(table, tier0_state=replace(table.tier0_state, kv_scales_log2=(0,)))
    with pytest.raises(VerificationError, match="state mismatch"):
        quality.build_tier0_quality_plan(manifest, supernode_table=mismatched, max_extra_bytes=192)
    plan = quality.build_tier0_quality_plan(manifest, supernode_table=table, max_extra_bytes=192)
    assert plan.allocation_plan.chosen_variant_ids == ("upgrade", "upgrade")
    base = replace(table, supernodes=tuple(replace(n, variants=n.variants[:1]) for n in table.supernodes))
    object.__setattr__(table, "_compiled", base._compiled._replace(source_digest=table.table_digest))
    with pytest.raises(ValueError, match="compiled"):
        quality.solve_min_distortion(table, 192)
    with pytest.raises(ValueError, match="compiled"):
        quality.build_tier0_quality_plan(manifest, supernode_table=table, max_extra_bytes=192)
    with pytest.raises(ValueError, match="compiled"):
        quality.validate_quality_plan(plan, table=table)


def test_allocation_replay_binds_requested_budget(monkeypatch):
    table = _profile(DEFAULT).table
    valid = quality.solve_min_distortion(table, 192)
    assert valid.total_delta_bytes == 192
    monkeypatch.setattr(quality, "solve_min_distortion", lambda *args, **kwargs: valid)
    for options in (dict(max_extra_bytes=0), dict(max_extra_bytes=192, max_extra_ms=0),
                    dict(max_extra_bytes=192, max_linf_margin=0)):
        with pytest.raises(VerificationError, match="budget mismatch"):
            quality.build_tier0_quality_plan(DEFAULT, supernode_table=table, **options)
    reverse = quality.solve_min_cost(table, 8)
    monkeypatch.setattr(quality, "solve_min_cost", lambda *args, **kwargs: reverse)
    with pytest.raises(VerificationError, match="budget mismatch"):
        quality.build_tier0_quality_plan(DEFAULT, supernode_table=table, max_distortion_mbpb=1)


def test_invalid_policy_dimensions_and_annotation_limits():
    for chunk in (0, 2049):
        with pytest.raises(ValueError, match="res_fp32_chunk"):
            quality.build_default_transform_manifest(**DIGESTS, res_fp32_chunk=chunk)
    with pytest.raises(ValueError, match="scratch"):
        quality.build_tier0_quality_plan(DEFAULT, hidden_dim=4097)
    with pytest.raises(ValueError, match="fp32_master_residual"):
        quality.build_tier0_quality_plan(replace(DEFAULT, fp32_master_residual=False))
    with pytest.raises(ValueError, match="A8_all"):
        quality.build_tier0_quality_plan(DEFAULT, a8_all_rfwht128=True)
    with pytest.raises(ValueError, match="L_user"):
        quality.tier0_state_from_manifest(DEFAULT, l_user=1)
    for options in (dict(hidden_dim=2048), dict(vocab_size=128)):
        with pytest.raises(ValueError, match="mismatch"):
            quality.build_tier0_quality_plan(DEFAULT, r1_topk=R1TopKEpilogueSpec(), **options)
    plan = quality.build_tier0_quality_plan(DEFAULT)
    graph, _ = quality.attach_and_verify_quality_plan(_graph(), plan)
    with pytest.raises(VerificationError, match="scratch_bytes"):
        quality.attach_and_verify_quality_plan(graph, plan, overwrite=True, max_scratch_bytes=1024)
    with pytest.raises(VerificationError, match="R1_topK"):
        quality.attach_and_verify_quality_plan(graph, plan, overwrite=True, require_r1_topk=True)


@pytest.mark.parametrize("m,batch", [(1, 1), (4, 2), (8, 2)])
def test_sku_workspace_and_exact_ram_boundary(m, batch):
    resident = 128256 * 4224
    plan = quality.build_tier0_quality_plan(DEFAULT, head_q4_active=True, vocab_size=128256,
                                            r1_extra_resident_bytes=resident)
    args = dict(model_name="llama3_8b", kv_bytes=4096, m=m, max_batch=batch)
    base = plan_sku_execution(PROFILE, model_bytes=0, **args)
    assert base == plan_sku_execution(PROFILE, model_bytes=0, quality_plan=None, **args)
    assert base.quality_plan is None
    assert base.quality_scratch_bytes == base.quality_extra_us == base.r1_topk_read_bytes == 0
    read = m * batch * 33792
    extra = (32 << 20) + read
    actual = plan_sku_execution(PROFILE, model_bytes=0, quality_plan=plan, **args)
    assert actual == replace(
        base, quality_plan=plan, quality_scratch_bytes=32 << 20, r1_topk_read_bytes=read,
        quality_extra_us=plan.cost.kv_epilogue_latency_us + m * batch * 12.3,
        scratch_bytes=base.scratch_bytes + extra, r1_extra_resident_bytes=resident,
        peak_ram_bytes=base.peak_ram_bytes + extra + resident)
    limit = base.ram_budget_bytes - base.peak_ram_bytes - extra - resident
    fits = plan_sku_execution(PROFILE, model_bytes=limit, quality_plan=plan, **args)
    assert fits.peak_ram_bytes == fits.ram_budget_bytes
    with pytest.raises(VerificationError, match="OOM"):
        plan_sku_execution(PROFILE, model_bytes=limit + 1, quality_plan=plan, **args)
    model = sk.llama3_8b(layers=1, codec="q4_g64", max_verify_m=m, max_batch=batch)
    baseline = plan_model_on_sku(PROFILE, model)
    assert baseline == plan_model_on_sku(PROFILE, model, quality_plan=None)
    model_plan = plan_model_on_sku(PROFILE, model, quality_plan=plan)
    assert model_plan.quality_plan is plan
    assert model_plan.peak_ram_bytes == baseline.peak_ram_bytes + extra + resident


def test_r1_resident_weights_survive_layer_offload():
    gpu = nvidia_profile_from_table("l4_24gb_sm89")
    plan = quality.build_tier0_quality_plan(DEFAULT, head_q4_active=True, vocab_size=128256,
                                            r1_extra_resident_bytes=1 << 29)
    args = dict(model_name="llama3_8b", model_bytes=30 << 30, allow_layer_offload=True, quality_plan=plan)
    base = plan_sku_execution(gpu, kv_bytes=0, **args)
    kv = base.ram_budget_bytes - base.scratch_bytes - (2 << 30) - (1 << 29)
    fits = plan_sku_execution(gpu, kv_bytes=kv, **args)
    assert fits.layer_streamed and fits.peak_ram_bytes == fits.ram_budget_bytes
    assert fits.offload_bytes == 28 << 30
    with pytest.raises(VerificationError, match="OOM"):
        plan_sku_execution(gpu, kv_bytes=kv + 1, **args)


def test_model_compatibility_and_lowered_graph_bounds():
    model = sk.llama3_8b(layers=1, codec="q4_g64")
    graph = lower_from_spec(model, verify=True)
    matching = quality.build_tier0_quality_plan(DEFAULT, head_q4_active=True, vocab_size=128256)
    assert quality.attach_and_verify_quality_plan(graph, matching)[1].ok
    with pytest.raises(VerificationError, match="lm_head"):
        plan_model_on_sku(PROFILE, sk.llama3_8b(layers=1), quality_plan=matching)
    for options in (dict(vocab_size=151936), dict(vocab_size=128256, hidden_dim=2048)):
        bad = quality.build_tier0_quality_plan(DEFAULT, head_q4_active=True, **options)
        with pytest.raises(VerificationError, match="mismatch"):
            plan_model_on_sku(PROFILE, model, quality_plan=bad)
        with pytest.raises(VerificationError, match="mismatch"):
            quality.attach_and_verify_quality_plan(graph, bad)


def test_joint_latency_is_charged_once_and_invalid_costs_fail_closed():
    model = sk.llama3_8b(layers=1)
    regions = fusion.fuse_model(model).ops
    report = fusion.estimate_model_cache_pressure(model, PROFILE)
    base = select_joint(regions, PROFILE, report)
    assert base == select_joint(regions, PROFILE, report, quality_plan=None)
    plan = quality.build_tier0_quality_plan(DEFAULT, head_q4_active=True)
    actual = select_joint(regions, PROFILE, report, quality_plan=plan)
    assert actual == replace(base, estimated_us=base.estimated_us + plan.cost.total_extra_us)
    for latency in (-1.0, float("inf"), float("nan")):
        bad = replace(plan, cost=replace(plan.cost, total_extra_us=latency))
        with pytest.raises(VerificationError, match="latency"):
            select_joint(regions, PROFILE, report, quality_plan=bad)
    bad = replace(plan, cost=replace(plan.cost, flash_attn_vgpr_delta=1))
    with pytest.raises(VerificationError, match="VGPR"):
        select_joint(regions, PROFILE, report, quality_plan=bad)
    with pytest.raises(VerificationError, match="VGPR"):
        plan_sku_execution(PROFILE, model_name=model.name, model_bytes=0, kv_bytes=0, quality_plan=bad)


def test_all_consumers_revalidate_detached_plans():
    model = sk.llama3_8b(layers=1, codec="q4_g64")
    regions = fusion.fuse_model(model).ops
    pressure = fusion.estimate_model_cache_pressure(model, PROFILE)
    table = _profile(DEFAULT).table
    plan = quality.build_tier0_quality_plan(DEFAULT, vocab_size=model.vocab, head_q4_active=True,
                                            supernode_table=table, max_extra_bytes=64, r1_byte_budget=33792)
    for bad in (
        object(),
        replace(plan, cost=replace(plan.cost, res_fp32_scratch_bytes=-(2**32))),
        replace(plan, cost=replace(plan.cost, total_extra_us=0.)),
        replace(plan, cost=replace(plan.cost, r1_extra_resident_bytes=False)),
        replace(plan, precision=replace(plan.precision, flash_attn_vgpr_delta=1)),
        replace(plan, manifest=replace(DEFAULT, lsq_enabled=False)),
        replace(plan, attrs=replace(plan.attrs, quant_regime="W8A8")),
        replace(plan, allocation_plan=replace(plan.allocation_plan, proven_optimal=False)),
        replace(plan, allocation_plan=quality.solve_min_distortion(table, 192)),
        replace(plan, verified_table_digest=bytes(32)),
        replace(plan, layout="interleaved"),
        replace(plan, kv_rows=True),
    ):
        with pytest.raises(ValueError):
            plan_sku_execution(PROFILE, model_name=model.name, model_bytes=0, kv_bytes=0, quality_plan=bad)
        with pytest.raises(ValueError):
            select_joint(regions, PROFILE, pressure, quality_plan=bad)
        with pytest.raises(ValueError):
            quality.attach_and_verify_quality_plan(_graph(), bad)
        with pytest.raises(ValueError):
            quality.emit_quality_plan_kernels("cuda", bad)


def test_authenticated_transform_and_emission_geometry():
    plan = quality.build_tier0_quality_plan(DEFAULT)
    for manifest in (
        replace(DEFAULT, kv_mode="paired_smooth", kv_s_paired=np.ones((1, 1, 1), "f2")),
        replace(DEFAULT, smooth_s=np.ones((1, 2, 64), "f4")),
        replace(DEFAULT, gamma_fp32=np.ones((1, 2, 64), "f4")),
    ):
        with pytest.raises(VerificationError, match="mismatch"):
            quality.build_tier0_quality_plan(manifest)
        with pytest.raises(VerificationError, match="mismatch"):
            quality.emit_quality_plan_kernels("cuda", replace(plan, manifest=manifest))
    manifest = replace(DEFAULT, kv_mode="paired_smooth", kv_s_paired=np.ones((1, 2, 16), "f2"))
    geometry = dict(head_dim=64, rotary_dim=32, layout="interleaved")
    paired = quality.build_tier0_quality_plan(manifest, kv_heads=2, **geometry)
    kernel = quality.emit_quality_plan_kernels("cuda", paired)
    assert kernel.cache_key == quality.emit_quality_plan_kernels("cuda", paired, **geometry).cache_key
    assert "interleaved" in kernel.source and "* 16ull + j" in kernel.source
    for override in (dict(head_dim=128), dict(rotary_dim=64), dict(layout="neox"), dict(head_dim=64.0)):
        with pytest.raises(ValueError, match="emission geometry mismatch"):
            quality.emit_quality_plan_kernels("cuda", paired, **override)


def test_planning_imports_are_cpu_only():
    subprocess.run([sys.executable, "-B", "-c", """
import sys
import selkie.lower.quality_plan
import selkie.lower.sku_planner
import selkie.lower.joint_selection
import selkie.quality_uplift
import selkie.quality_uplift_budget
import selkie.core_ir.quality_epilogue
import selkie.codegen.quality_emit
assert not ({"torch", "mlx"} & {name.partition(".")[0] for name in sys.modules})
"""], check=True)
