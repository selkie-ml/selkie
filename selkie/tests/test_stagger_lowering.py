"""Offline conservation, capability selection and tape proofs for two microbatches."""
import ast
from dataclasses import replace
from functools import cache
import math
from pathlib import Path
import re
import sys
from uuid import uuid4

import pytest

from selkie.cli import _imports
from selkie.contracts import VerificationError
from selkie.ir import AccessMode
from selkie.lower.execution_plan import (
    BarrierKind, compute_plan_digest, order_concurrent_ops, verify_execution_plan,
)
from selkie.lower.stagger import (
    StaggerMode, compute_cache_eviction_pressure, extract_weight_split, lower_stagger_plan,
    price_stagger_conservation, select_stagger_mode, select_stagger_sync_mechanism, verify_stagger_plan,
)
from selkie.model_sim import resolve_profile, state_slot_bytes, weight_nbytes
from selkie.models import sparse_decoder, llama3_8b, qwen3_30b_a3b, qwen4_35b_a3b
from selkie.ops import OpKind
from selkie.target import REFERENCE_TARGET_PROFILES


APPLE, HOPPER, BLACKWELL, TPU = TARGETS = (
    "m5_ultra_80c", "h100_sm90", "b200_sm100", "tpu_v6e_1",
)
MODELS = {
    "sparse_moe": sparse_decoder,
    "qwen4": qwen4_35b_a3b,
    "llama_bf16": llama3_8b,
    "llama_q4": lambda: llama3_8b(codec="q4_g64"),
    "qwen3": qwen3_30b_a3b,
}


@cache
def _model(name):
    return MODELS[name]()


def _runtime(target):
    return "m4_direct" if target == APPLE else "auto"


@pytest.mark.parametrize("name", MODELS)
def test_weight_split_counts_device_packs_once(name):
    model = _model(name)
    split = extract_weight_split(model)
    expert_names = {w for op in model.ops if op.op is OpKind.GroupedMoE for w in op.weights}
    expert = dense = head = 0
    for pack in model.weight_packs:
        for w in pack.weights:
            if w.placement == "host_ram":
                continue
            if w.name in expert_names:
                expert += weight_nbytes(w)
            elif pack.scope == "head_embed":
                head += weight_nbytes(w)
            else:
                dense += weight_nbytes(w)
    assert (split.moe_bytes, split.dense_layer_bytes, split.head_embed_bytes) == (expert, dense, head)
    assert split.n_visits == len(model.visits)
    if expert_names:
        assert (split.experts, split.top_k) == (256 if name == "qwen4" else 128, 8)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("B,M,ctx", [(2, 1, 4096), (5, 4, 512)])
def test_conservation_and_selection(target, name, B, M, ctx):
    profile = REFERENCE_TARGET_PROFILES[target]
    cost = select_stagger_mode(_model(name), profile, B=B, M=M, ctx=ctx, runtime=_runtime(target))
    assert cost.full_stagger_dram_bytes >= cost.lockstep_dram_bytes > 0
    assert 0 <= cost.h_slc <= 1 and cost.dram_weight_ratio >= 1
    assert 0 < cost.coalesced_ms < math.inf and cost.lockstep_ms < math.inf
    assert 0 < cost.best_ms <= cost.lockstep_ms
    assert cost.speedup_vs_lockstep == pytest.approx(cost.lockstep_ms / cost.best_ms)
    candidates = {
        StaggerMode.LOCKSTEP: cost.lockstep_ms,
        StaggerMode.BATCH_SEQ: cost.batch_seq_ms,
        StaggerMode.STAGGER_COALESCED: cost.coalesced_ms,
        StaggerMode.STAGGER_FULL: cost.full_stagger_ms,
    }
    assert cost.best_ms == candidates[cost.selected_mode]
    fastest = min(candidates.values())
    assert cost.best_ms == (fastest if fastest <= .995 * cost.lockstep_ms else cost.lockstep_ms)
    if name == "llama_bf16" and ctx == 4096:
        assert cost.full_stagger_dram_bytes > cost.lockstep_dram_bytes
        assert cost.selected_mode is not StaggerMode.STAGGER_FULL


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("shared", [True, False])
def test_device_identity_cannot_change_the_price_or_sync(target, name, shared):
    profile = REFERENCE_TARGET_PROFILES[target]
    key = replace(profile.key, sku=uuid4().hex, arch=uuid4().hex, device_uuid=uuid4().hex,
                  backend="opaque")
    renamed = replace(profile, key=key)
    model = _model(name)
    options = dict(B=2, M=1, runtime=_runtime(target), shares_cold_weights=shared)
    original = select_stagger_mode(model, profile, **options)
    for anonymous in (renamed, profile.knowledge):
        other = price_stagger_conservation(model, anonymous, **options)
        assert original.selected_mode is other.selected_mode
        assert original.mechanism == other.mechanism
        assert original == other
    if not shared:
        assert original.full_stagger_dram_bytes == original.lockstep_dram_bytes
        assert original.dram_weight_ratio == 1
        assert original.best_ms <= original.lockstep_ms
        assert math.isfinite(original.full_stagger_ms)
        isolated = select_stagger_sync_mechanism(
            profile, shares_cold_weights=False, barriers_isolated=2 * len(model.visits) - 1)
        if isolated.uses_multi_cb:
            assert math.isfinite(original.multi_cb_ms)
        else:
            assert math.isinf(original.multi_cb_ms)
            if name == "qwen4":
                assert original.selected_mode is StaggerMode.STAGGER_FULL


def test_multi_cb_requires_a_strict_net_saving_and_disjoint_weights():
    hw = REFERENCE_TARGET_PROFILES[APPLE].knowledge
    sync = replace(hw.sync, serial_drain_us=2., cross_stream_event_us=6.)
    hw = replace(hw, sync=sync)
    for shared, count in ((False, 0), (False, 3), (True, 4)):
        choice = select_stagger_sync_mechanism(hw, shares_cold_weights=shared, barriers_isolated=count)
        assert choice.tag == "concurrent_epoch_none_barrier" and not choice.uses_multi_cb
        assert choice.overlap_rho == .72
        assert choice.barrier_saved_us == 2. - sync.scope_us
    choice = select_stagger_sync_mechanism(hw, shares_cold_weights=False, barriers_isolated=4)
    assert choice.tag == "multi_cb_barrier_isolation" and choice.uses_multi_cb
    assert choice.overlap_rho == .88 and choice.barrier_saved_us == 2.
    legacy = resolve_profile(APPLE)
    assert not legacy.knowledge.sync.has_multi_cb_barrier_isolation
    decision = select_stagger_mode(_model("qwen4"), legacy, B=2, runtime="m4_direct",
                                   shares_cold_weights=False)
    assert decision.selected_mode is StaggerMode.STAGGER_FULL


def test_pdl_and_forward_progress_are_independent():
    hw = REFERENCE_TARGET_PROFILES[HOPPER].knowledge
    choice = select_stagger_sync_mechanism(hw)
    assert choice.tag == "pdl_dual_wave_overlap" and choice.uses_forward_progress
    assert choice.barrier_saved_us == hw.sync.pdl_saved_us and choice.overlap_rho == .65
    limited = replace(hw, sync=replace(hw.sync, supports_device_forward_progress=False))
    assert select_stagger_sync_mechanism(limited) == replace(choice, uses_forward_progress=False)
    fallback = select_stagger_sync_mechanism(replace(limited, sync=replace(limited.sync, has_pdl=False)))
    assert fallback.tag == "serial_barrier_fallback" and not fallback.uses_forward_progress
    assert fallback.barrier_saved_us == 0 and fallback.overlap_rho == 0


@pytest.mark.parametrize("shared", [True, False])
def test_serial_hardware_cannot_price_overlap(shared):
    hw = REFERENCE_TARGET_PROFILES[APPLE].knowledge
    hw = replace(hw, sync=replace(hw.sync, has_concurrent_epochs=False, has_pdl=False),
                 execution=replace(hw.execution, requires_explicit_staging=False))
    cost = select_stagger_mode(_model("qwen4"), hw, B=2, shares_cold_weights=shared)
    assert cost.mechanism.overlap_rho == cost.barrier_saved_ms == 0
    assert cost.selected_mode is StaggerMode.LOCKSTEP and cost.speedup_vs_lockstep == 1
    assert cost.lockstep_ms <= min(cost.batch_seq_ms, cost.coalesced_ms,
                                   cost.full_stagger_ms, cost.multi_cb_ms)


def test_disjoint_dense_models_pay_for_both_heads_and_layer_weights():
    model = _model("llama_bf16")
    weights = extract_weight_split(model)
    assert weights.head_embed_bytes > 0
    cost = price_stagger_conservation(model, REFERENCE_TARGET_PROFILES[APPLE], B=2,
                                       shares_cold_weights=False)
    expected = 2 * (weights.dense_layer_bytes + weights.head_embed_bytes)
    assert cost.lockstep_dram_bytes == cost.full_stagger_dram_bytes == expected


def test_siblings_each_pay_the_full_issue_cost():
    hw = REFERENCE_TARGET_PROFILES[APPLE].knowledge
    model = _model("llama_bf16")
    outer = len(model.pre_ops) + len(model.post_ops)
    layers = sum(len(visit.ops) for visit in model.visits)

    def price(issue_us):
        return price_stagger_conservation(
            model, replace(hw, sync=replace(hw.sync, issue_us=issue_us)), B=2)

    # Increase only the serial issue cost by 1 ms per operation.
    low, high = price(1000.), price(2000.)
    assert high.lockstep_ms - low.lockstep_ms == pytest.approx(outer + layers)
    assert high.batch_seq_ms - low.batch_seq_ms == pytest.approx(outer + 2 * layers)
    assert high.full_stagger_ms - low.full_stagger_ms == pytest.approx(outer + 2 * layers)
    assert outer + layers < high.coalesced_ms - low.coalesced_ms < outer + 2 * layers


def _with_level(hw, old, new):
    levels = tuple(new if level is old else level for level in hw.memory.levels)
    return replace(hw, memory=replace(hw.memory, levels=levels))


def test_sparse_moe_partial_slots_can_evict_hot_kv_and_spill_themselves():
    profile = REFERENCE_TARGET_PROFILES[APPLE]
    memory = profile.knowledge.memory
    mib = 1 << 20
    kv, cold = 80 * mib, 16 * mib
    layers = len(_model("sparse_moe").visits)
    ms_per_miss = (1 / memory.main_level().read_gbs - 1 / memory.outer_cache().read_gbs) / 1e6

    def pressure(slots):
        # Total partial allocations include both ping-pong buffers at every layer.
        per_layer = round({16: 126, 2: 7.8}[slots] * mib / (2 * layers))
        live = 2 * layers * per_layer
        result = compute_cache_eviction_pressure(
            profile, live_buffer_bytes=live, reuse_dist_bytes=cold, victim_hot_bytes=kv,
            total_kv_bytes=kv, layers=layers, partials_per_layer_bytes=per_layer)
        assert result.cache_capacity_bytes == 128 * mib
        assert result.working_set_bytes == live + kv and result.reuse_dist_bytes == cold
        assert result.baseline_victim_hit_rate == 1
        assert result.direct_spill_ms == pytest.approx(live * (1 - result.direct_hit_rate) * ms_per_miss)
        assert result.collateral_eviction_ms == pytest.approx(
            kv * (1 - result.post_victim_hit_rate) * ms_per_miss)
        assert result.total_eviction_tax_ms == pytest.approx(
            result.direct_spill_ms + result.collateral_eviction_ms)
        return result

    large, small = pressure(16), pressure(2)
    assert 0 < large.direct_hit_rate < small.direct_hit_rate == 1
    assert 0 < large.post_victim_hit_rate < small.post_victim_hit_rate == 1
    assert large.direct_spill_ms > 0 and large.collateral_eviction_ms > 0
    assert large.total_eviction_tax_ms > small.total_eviction_tax_ms == 0
    # A standalone live buffer larger than the cache must occupy the cache and spill.
    live_only = compute_cache_eviction_pressure(profile, live_buffer_bytes=1 << 30)
    assert live_only.working_set_bytes == 1 << 30
    assert live_only.direct_hit_rate == pytest.approx((128 << 20) / (1 << 30))
    assert live_only.direct_spill_ms > 0


def test_only_explicit_staging_can_substitute_scratchpad_for_absent_outer_cache():
    hw = REFERENCE_TARGET_PROFILES[TPU].knowledge
    assert hw.memory.outer_cache() is None
    passive = replace(hw, execution=replace(hw.execution, requires_explicit_staging=False))
    args = dict(live_buffer_bytes=1024, total_kv_bytes=1024)
    staged = compute_cache_eviction_pressure(hw, **args)
    uncached = compute_cache_eviction_pressure(passive, **args)
    assert staged.cache_capacity_bytes == hw.memory.scratchpad().alloc_cap_bytes
    assert staged.direct_hit_rate == 1 and staged.direct_spill_ms == 0
    assert uncached.cache_capacity_bytes == uncached.direct_hit_rate == 0
    assert uncached.direct_spill_ms == pytest.approx(1024 / (hw.memory.main_level().read_gbs * 1e6))


def test_histogram_and_cache_inputs_reach_pricing_selection_and_verification():
    model = qwen3_30b_a3b(layers=4)
    profile = REFERENCE_TARGET_PROFILES[APPLE]
    counts = (2,) * 8 + (0,) * 120
    partials, external = 6 << 20, 24 << 20
    options = dict(B=2, ctx=2048, expert_counts=counts, partials_per_layer_bytes=partials,
                   external_cache_pressure_bytes=external)
    cost = price_stagger_conservation(model, profile, **options)
    assert select_stagger_mode(model, profile, **options) == cost
    report = lower_stagger_plan(model, profile, **options)
    assert report.cost == cost
    verify_stagger_plan(report, profile)
    weights = extract_weight_split(model)
    cold = weights.dense_layer_bytes + 8 * weights.moe_bytes // 128
    assert cost.lockstep_dram_bytes == cold + weights.head_embed_bytes
    kv = 2 * state_slot_bytes(model, ctx=2048)
    full, seq = cost.cache_pressure, cost.batch_seq_cache_pressure
    assert full.working_set_bytes == kv + 2 * 4 * partials + external
    # External pressure and partials are counted once in working_set, never again in reuse_dist.
    assert full.reuse_dist_bytes == (cold + kv) // 4
    assert seq.reuse_dist_bytes == 0
    assert full.direct_hit_rate < seq.direct_hit_rate
    assert full.total_eviction_tax_ms > seq.total_eviction_tax_ms
    unpressured = select_stagger_mode(model, profile, **dict(options, external_cache_pressure_bytes=0))
    assert cost.full_stagger_ms > unpressured.full_stagger_ms
    assert cost.full_stagger_ms - unpressured.full_stagger_ms == pytest.approx(
        full.total_eviction_tax_ms - unpressured.cache_pressure.total_eviction_tax_ms)
    with pytest.raises(VerificationError):
        verify_stagger_plan(replace(report, cost=unpressured), profile)


def test_partial_cache_misses_only_reload_the_intersection_of_experts():
    model = _model("qwen3")
    split = extract_weight_split(model)
    hw = REFERENCE_TARGET_PROFILES[HOPPER].knowledge
    level = hw.memory.outer_cache()
    hw = _with_level(hw, level, replace(level, full_hit_bytes=32 << 20, partial_hit_tail_bytes=256 << 20))
    # B=5, M=4 gives groups of 8 and 12 tokens. Neither saturates the expert pool.
    cost = price_stagger_conservation(model, hw, B=5, M=4, ctx=1024)
    u0, u1, union = (8 * rows ** .58 for rows in (8, 12, 20))
    per_expert = split.moe_bytes / 128
    weights = split.dense_layer_bytes + union * per_expert
    kv = 5 * state_slot_bytes(model, ctx=1024)
    reuse = round((weights + kv) / split.n_visits)
    assert cost.cache_pressure.reuse_dist_bytes == reuse
    expected_hit = (32 << 20) / (kv + reuse)
    assert 0 < expected_hit < 1
    assert cost.h_slc == pytest.approx(expected_hit, rel=1e-12)
    assert cost.lockstep_dram_bytes == pytest.approx(weights + split.head_embed_bytes, abs=1)
    shared = split.dense_layer_bytes + (u0 + u1 - union) * per_expert
    extra = cost.full_stagger_dram_bytes - cost.lockstep_dram_bytes
    assert extra == pytest.approx((1 - expected_hit) * shared, abs=1)


def test_explicit_staging_must_fit_both_buffers():
    hw = REFERENCE_TARGET_PROFILES[TPU].knowledge
    assert hw.execution.requires_explicit_staging
    scratch = hw.memory.scratchpad()
    choice = select_stagger_sync_mechanism(hw)
    assert choice.tag == "async_mxu_vpu_dma_pipeline"
    assert choice.overlap_rho == .8 * scratch.dma_overlap_eff
    assert choice.barrier_saved_us == .5 * hw.sync.serial_drain_us
    # Both arms stage simultaneously live projections (e.g., gate + up + swiglu
    # + residual in FFN, and q + k + v + norm in attention) plus residual, tile
    # and FP32 accumulator. Three streams can occupy the larger FFN stage.
    model = _model("llama_bf16")
    # Simultaneous live-set per row:
    #   attn: l0.attention_norm(8192) + l0.q_proj(8192) + l0.q_rope(8192) = 24576
    #   ffn:  l0.residual(8192) + gate_proj(28672) + up_proj(28672) + swiglu(28672) = 94208
    #   overhead per row: BF16 residual + BF16 staging tile + FP32 accum = 8 * 4096 = 32768
    attn = 24576 + 8 * 4096
    ffn = 94208 + 8 * 4096
    single_out_ffn = 28672 + 6 * 4096
    assert ffn > 2 * single_out_ffn
    limit = 4 * (3 * ffn + 2 * attn)
    exact = _with_level(hw, scratch, replace(scratch, alloc_cap_bytes=limit))
    assert select_stagger_mode(model, exact, B=5, M=3).vmem_ok
    limited = _with_level(hw, scratch, replace(scratch, alloc_cap_bytes=limit - 1))
    # M=3 occupies four physical rows per stream. Coalescing can still fit
    # two attention stages when an attention/FFN pair cannot.
    cost = select_stagger_mode(model, limited, B=5, M=3)
    assert not cost.vmem_ok and cost.selected_mode is not StaggerMode.STAGGER_FULL
    assert math.isfinite(cost.coalesced_ms) and math.isinf(cost.full_stagger_ms)
    lower_stagger_plan(model, limited, B=5, M=3, force_mode=StaggerMode.STAGGER_COALESCED)
    with pytest.raises(VerificationError):
        lower_stagger_plan(model, limited, B=5, M=3, force_mode=StaggerMode.STAGGER_FULL)


@pytest.mark.parametrize("mode", [
    StaggerMode.BATCH_SEQ, StaggerMode.STAGGER_COALESCED, StaggerMode.STAGGER_FULL,
])
def test_explicit_staging_gates_every_overlap_mode(mode):
    model = _model("qwen4")
    hw = REFERENCE_TARGET_PROFILES[TPU].knowledge
    # Give the staged target the capability required to exercise each mode.
    if mode is StaggerMode.BATCH_SEQ:
        hw = replace(hw, sync=REFERENCE_TARGET_PROFILES[APPLE].knowledge.sync)
    scratch = hw.memory.scratchpad()
    tiny = _with_level(hw, scratch, replace(scratch, alloc_cap_bytes=128))
    options = dict(B=2, shares_cold_weights=True)
    report = lower_stagger_plan(model, hw, **options, force_mode=mode)
    assert report.plan.mode is mode
    automatic = lower_stagger_plan(model, tiny, **options)
    assert automatic.plan.mode is automatic.cost.selected_mode is StaggerMode.LOCKSTEP
    assert not automatic.cost.vmem_ok and automatic.cost.speedup_vs_lockstep == 1
    with pytest.raises(VerificationError):
        lower_stagger_plan(model, tiny, **options, force_mode=mode)
    with pytest.raises(VerificationError):
        verify_stagger_plan(report, tiny)


def test_measured_histogram_supersedes_power_law():
    model = _model("qwen3")
    hw = REFERENCE_TARGET_PROFILES[TPU].knowledge
    split = extract_weight_split(model)
    # Each expert is either present in both rows or unique to one of them.
    shared = (2,) * 8 + (0,) * 120
    disjoint = (1,) * 16 + (0,) * 112
    a = price_stagger_conservation(model, hw, B=2, expert_counts=shared)
    b = price_stagger_conservation(model, hw, B=2, expert_counts=disjoint)
    assert b.lockstep_dram_bytes - a.lockstep_dram_bytes == 8 * split.moe_bytes / 128
    for cost in (a, b):
        reused = split.dense_layer_bytes + (8 * split.moe_bytes / 128 if cost is a else 0)
        assert cost.full_stagger_dram_bytes == pytest.approx(
            cost.lockstep_dram_bytes + reused * (1 - cost.h_slc))
    with pytest.raises(VerificationError):
        price_stagger_conservation(model, hw, B=2, expert_counts=(3,) + (0,) * 127)


def test_lowerer_is_sdk_free_and_has_no_device_identifiers():
    source = Path(__file__).parents[1] / "lower" / "stagger.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    for line, module in _imports(tree, "selkie.lower"):
        assert module.split(".")[0] in sys.stdlib_module_names | {"numpy", "selkie"}, (line, module)
        assert not module.startswith(("selkie.runtime", "selkie.backends", "selkie.tests")), (line, module)
    chips = re.compile(r"apple|nvidia|h100|b200|a100|sm_?\d+|m[345]|(?<![a-z])tpu|v[56]e|hopper|blackwell", re.I)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in {"sku", "arch", "name", "device_uuid", "schedule_arch"}, node.lineno
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value not in {"m4_direct", "direct_m4"}:
                assert not chips.search(node.value), (node.lineno, node.value)


@cache
def _report(target, mode=StaggerMode.STAGGER_FULL):
    return lower_stagger_plan(
        _model("qwen4"), REFERENCE_TARGET_PROFILES[target], B=5, M=8, runtime=_runtime(target),
        shares_cold_weights=mode is not StaggerMode.MULTI_CB_ISOLATED, force_mode=mode,
        build_tape=True,
    )


@pytest.mark.parametrize("target,mode", [
    *((target, StaggerMode.STAGGER_FULL) for target in TARGETS),
])
def test_odd_split_wipes_and_tape(target, mode):
    report = _report(target, mode)
    verify_stagger_plan(report, REFERENCE_TARGET_PROFILES[target])
    plan, tape = report.plan, report.tape
    assert plan.mode is mode
    assert (plan.split.B0, plan.split.B1) == (2, 3)
    assert (plan.topology.max_streams, plan.topology.verify_width_per_stream) == (5, 8)
    left, right = plan.slices
    assert (left.stream_indices, right.stream_indices) == ((0, 1), (2, 3, 4))
    assert not left.view.overlaps(right.view)
    assert len(report.isolation.stream_wipes) == 5
    for part in plan.slices:
        assert part.view.length == len(part.stream_indices) * 8 * report.model.d_model * 2
        assert part.wipe_spans == tuple(span for i in part.stream_indices
                                        for span in report.isolation.stream_wipes[i])
        assert part.wipe_spans and not part.view.dynamic
    verify_execution_plan(tape)
    assert tape.plan_digest == compute_plan_digest(tape)
    # One unpaired launch at each end brackets a full pipeline of mixed phases.
    visits = len(report.model.visits)
    assert len(plan.stages) == 2 * visits + 1
    assert plan.stages[0].right is plan.stages[-1].right is None
    assert all(stage.right for stage in plan.stages[1:-1])
    assert sum(len(e.ops) for e in tape.epochs) == 4 * visits
    for epoch in tape.epochs:
        for op in epoch.ops:
            assert op.bindings and all(b.nbytes > 0 for b in op.bindings)
        if epoch.concurrent:
            assert epoch.ops == order_concurrent_ops(epoch.ops)
    if target == APPLE:
        assert plan.mechanism.uses_multi_cb is (mode is StaggerMode.MULTI_CB_ISOLATED)
        assert sum(epoch.concurrent for epoch in tape.epochs) == 2 * visits - 1
        assert any(c.kind == "concurrent_region" for c in plan.sync_contracts)
    elif target in (HOPPER, BLACKWELL):
        raw, pdl = BarrierKind.DEVICE_RAW, BarrierKind.PDL_OVERLAP
        assert [e.pre_barrier for e in tape.epochs] == [
            b for stage in plan.stages for b in ([raw, pdl] if stage.right else [raw])]
        assert all(s.contract.kind == ("pdl_overlap" if s.right else "barrier_device")
                   for s in plan.stages)
        assert all(not epoch.concurrent and epoch.ops[0].pdl_overlap for epoch in tape.epochs)
    else:
        assert plan.mechanism.tag == "async_mxu_vpu_dma_pipeline"
        assert report.cost.vmem_ok
        assert all(not epoch.concurrent for epoch in tape.epochs)
        assert any(epoch.pre_barrier is BarrierKind.EXEC_WAR for epoch in tape.epochs)


@pytest.mark.parametrize("mode,paired_per_visit", [
    (StaggerMode.LOCKSTEP, 0), (StaggerMode.STAGGER_COALESCED, 1), (StaggerMode.BATCH_SEQ, 2),
])
def test_non_pipeline_tape_shapes(mode, paired_per_visit):
    report = _report(APPLE, mode)
    verify_stagger_plan(report, REFERENCE_TARGET_PROFILES[APPLE])
    assert report.plan.mode is mode
    visits = len(report.model.visits)
    assert len(report.tape.epochs) == 2 * visits
    assert sum(epoch.concurrent for epoch in report.tape.epochs) == paired_per_visit * visits
    for i, epoch in enumerate(report.tape.epochs):
        phase = "ffn" if i % 2 else "attn"
        assert epoch.concurrent is (i % 2 < paired_per_visit)
        arms = ("ub0", "ub1") if epoch.concurrent else ("all",)
        assert tuple(op.op_id for op in epoch.ops) == tuple(f"{a}.{phase}.{i // 2}" for a in arms)


def test_multi_cb_isolated_unlocked_strictly_for_disjoint_profitable_targets():
    profile = REFERENCE_TARGET_PROFILES[APPLE]
    model = _model("qwen4")
    isolated = select_stagger_sync_mechanism(
        profile, shares_cold_weights=False, barriers_isolated=2 * len(model.visits) - 1)
    assert isolated.uses_multi_cb
    report = lower_stagger_plan(model, profile, B=5, M=8, runtime=_runtime(APPLE),
                                shares_cold_weights=False, force_mode=StaggerMode.MULTI_CB_ISOLATED,
                                build_tape=True)
    assert report.plan.mode is StaggerMode.MULTI_CB_ISOLATED
    assert report.plan.mechanism.uses_multi_cb
    assert math.isfinite(report.cost.multi_cb_ms)
    assert len(report.plan.command_buffer_groups) == 2
    verify_stagger_plan(report, profile)
    with pytest.raises(VerificationError):
        lower_stagger_plan(model, profile, B=5, M=8, runtime=_runtime(APPLE),
                           shares_cold_weights=True, force_mode=StaggerMode.MULTI_CB_ISOLATED,
                           build_tape=True)
    unprofitable = replace(profile.knowledge, sync=replace(
        profile.knowledge.sync, cross_stream_event_us=10_000.0))
    no_gain = lower_stagger_plan(model, unprofitable, B=5, M=8, runtime=_runtime(APPLE),
                                 shares_cold_weights=False, build_tape=True)
    assert math.isinf(no_gain.cost.multi_cb_ms)
    with pytest.raises(VerificationError):
        lower_stagger_plan(model, unprofitable, B=5, M=8, runtime=_runtime(APPLE),
                           shares_cold_weights=False, force_mode=StaggerMode.MULTI_CB_ISOLATED,
                           build_tape=True)
    # Insufficient staging capacity keeps multi_cb_ms unavailable.
    legacy = replace(profile.knowledge, sync=replace(
        profile.knowledge.sync, has_multi_cb_barrier_isolation=False))
    assert math.isinf(select_stagger_mode(model, legacy, B=5, M=8, runtime=_runtime(APPLE),
                                          shares_cold_weights=False).multi_cb_ms)


def test_context_extrapolation_expands_the_kv_allocation_and_wipe_spans():
    model = llama3_8b(layers=2, max_len=4096)
    profile = REFERENCE_TARGET_PROFILES[APPLE]
    with pytest.raises(VerificationError):
        lower_stagger_plan(model, profile, B=2, ctx=4097)
    report = lower_stagger_plan(model, profile, B=2, ctx=4097, allow_extrapolation=True)
    assert report.ctx == report.model.max_len == 4097 and model.max_len == 4096
    per_stream = state_slot_bytes(model, ctx=4097)
    assert report.cost.cache_pressure.working_set_bytes == state_slot_bytes(report.model) == 2 * per_stream
    for wipes in report.isolation.stream_wipes:
        assert sum(w.stop - w.start for w in wipes) == per_stream
    verify_stagger_plan(report, profile)
    with pytest.raises(VerificationError):
        verify_stagger_plan(replace(report, ctx=4098), profile)


@pytest.mark.parametrize("logical,physical", [(2, 4), (3, 4), (5, 8), (7, 8)])
def test_logical_verification_rows_are_distinct_from_replay_storage(logical, physical):
    profile = REFERENCE_TARGET_PROFILES[APPLE]
    model = qwen3_30b_a3b(layers=2)
    counts = (2 * logical,) * 8 + (0,) * 120
    report = lower_stagger_plan(model, profile, B=2, M=logical, expert_counts=counts,
                                build_tape=True, force_mode=StaggerMode.STAGGER_FULL)
    split = report.plan.split
    assert report.verify_m == split.verify_m == report.plan.topology.verify_width_per_stream == logical
    assert report.replay_bucket_m == split.replay_bucket_m == report.tape.bucket_m == physical
    assert all(part.view.length == physical * model.d_model * 2 for part in report.plan.slices)
    assert {op.grid[0] for epoch in report.tape.epochs for op in epoch.ops} == {physical}
    for change in (dict(verify_m=physical), dict(replay_bucket_m=logical)):
        with pytest.raises(VerificationError):
            verify_stagger_plan(replace(report, **change), profile)


def test_serial_fallback_expands_batch_and_width():
    model = llama3_8b(max_batch=1, max_verify_m=1)
    hw = REFERENCE_TARGET_PROFILES[HOPPER].knowledge
    hw = replace(hw, sync=replace(hw.sync, has_pdl=False))
    report = lower_stagger_plan(model, hw, B=3, M=4, force_mode=StaggerMode.STAGGER_FULL,
                                build_tape=True)
    verify_stagger_plan(report, hw)
    topology = report.plan.topology
    assert (topology.max_streams, topology.verify_width_per_stream) == (3, 4)
    assert len(report.isolation.stream_wipes) == 3
    assert report.plan.mechanism.tag == "serial_barrier_fallback"
    assert report.tape.bucket_m == 4
    assert all(not e.concurrent and e.pre_barrier is BarrierKind.DEVICE_RAW for e in report.tape.epochs)
    assert {e.ops[0].grid[0] for e in report.tape.epochs} == {4, 8}


def test_verifier_rejects_impossible_costs_and_requires_target():
    report = _report(APPLE)
    cost = report.cost
    profile = REFERENCE_TARGET_PROFILES[APPLE]
    with pytest.raises(TypeError):
        verify_stagger_plan(report)
    with pytest.raises(VerificationError):
        verify_stagger_plan(report, None)
    zeroed = replace(cost, lockstep_dram_bytes=0., full_stagger_dram_bytes=0., dram_weight_ratio=1.)
    for changed in (zeroed,
                    replace(cost, full_stagger_dram_bytes=cost.lockstep_dram_bytes / 2,
                            dram_weight_ratio=.5),
                    replace(cost, best_ms=cost.lockstep_ms * 2, speedup_vs_lockstep=.5)):
        with pytest.raises(VerificationError):
            verify_stagger_plan(replace(report, cost=changed), profile)


def test_verifier_reprices_internally_consistent_fabrications():
    report = _report(APPLE)
    cost = report.cost
    profile = REFERENCE_TARGET_PROFILES[APPLE]
    cold, full = cost.lockstep_dram_bytes, cost.full_stagger_dram_bytes
    # Preserve the ratio or adjust it to agree with the fabricated traffic.
    scaled = replace(cost, lockstep_dram_bytes=cold * 2, full_stagger_dram_bytes=full * 2)
    inflated = replace(cost, full_stagger_dram_bytes=full * 2, dram_weight_ratio=2 * full / cold)
    # Rescaling all times preserves the winning mode, threshold and speedup.
    timings = replace(cost, lockstep_ms=2 * cost.lockstep_ms, batch_seq_ms=2 * cost.batch_seq_ms,
                      coalesced_ms=2 * cost.coalesced_ms, full_stagger_ms=2 * cost.full_stagger_ms,
                      multi_cb_ms=2 * cost.multi_cb_ms, best_ms=2 * cost.best_ms)
    pressure = replace(cost.cache_pressure, reuse_dist_bytes=0)
    for changed in (scaled, inflated, timings, replace(cost, cache_pressure=pressure)):
        with pytest.raises(VerificationError):
            verify_stagger_plan(replace(report, cost=changed), profile)


def test_verifier_rejects_dirty_digest():
    report = _report(APPLE)
    changed = replace(report.tape, plan_digest="stale")
    with pytest.raises(VerificationError, match="digest"):
        verify_stagger_plan(replace(report, tape=changed), REFERENCE_TARGET_PROFILES[APPLE])


def test_tampered_stream_ownership_and_wipe_manifest():
    report = _report(APPLE)
    profile = REFERENCE_TARGET_PROFILES[APPLE]
    plan = report.plan
    left, right = plan.slices
    for change in (dict(wipe_spans=right.wipe_spans[1:]), dict(stream_indices=(1, 2, 3))):
        with pytest.raises(VerificationError):
            altered = replace(plan, slices=(left, replace(right, **change)))
            verify_stagger_plan(replace(report, plan=altered), profile)
    with pytest.raises(VerificationError):
        altered = replace(plan, split=replace(plan.split, B=4))
        verify_stagger_plan(replace(report, plan=altered), profile)


def test_tape_bucket_must_match_the_verified_width():
    report = _report(APPLE)
    assert report.tape.bucket_m == 8
    changed = replace(report.tape, bucket_m=1)
    changed = replace(changed, plan_digest=compute_plan_digest(changed))
    verify_execution_plan(changed)
    with pytest.raises(VerificationError):
        verify_stagger_plan(replace(report, tape=changed), REFERENCE_TARGET_PROFILES[APPLE])


def test_verify_rechecks_staging_capacity_on_new_hardware():
    report = _report(TPU)
    hw = REFERENCE_TARGET_PROFILES[TPU].knowledge
    scratch = hw.memory.scratchpad()
    smaller = _with_level(hw, scratch, replace(scratch, alloc_cap_bytes=128))
    with pytest.raises(VerificationError):
        verify_stagger_plan(report, smaller)


def test_single_stream_cannot_stagger():
    profile = REFERENCE_TARGET_PROFILES[APPLE]
    report = lower_stagger_plan(_model("qwen4"), profile, B=1)
    assert report.plan.mode is report.cost.selected_mode is StaggerMode.LOCKSTEP
    assert report.cost.best_ms == report.cost.lockstep_ms
    assert len(report.plan.slices) == 1 and report.tape is None
    verify_stagger_plan(report, profile)
    forced = lower_stagger_plan(_model("qwen4"), profile, B=1,
                                force_mode=StaggerMode.STAGGER_FULL)
    assert forced.plan.mode is StaggerMode.LOCKSTEP


@pytest.mark.parametrize("bad", [
    dict(B=0), dict(M=0), dict(ctx=0), dict(B=-2), dict(M=-1), dict(ctx=-1),
    dict(shares_cold_weights=1), dict(shares_cold_weights="false"), dict(shares_cold_weights=None),
    dict(partials_per_layer_bytes=-1), dict(external_cache_pressure_bytes=True),
])
def test_invalid_inputs(bad):
    for entry in (price_stagger_conservation, select_stagger_mode, lower_stagger_plan):
        with pytest.raises((ValueError, TypeError)):
            entry(_model("qwen4"), REFERENCE_TARGET_PROFILES[APPLE], **({"B": 2} | bad))


def test_bandwidth_cap_limits_batch_seq_speedup():
    hw = REFERENCE_TARGET_PROFILES[APPLE].knowledge
    limited = replace(hw, sync=replace(hw.sync, bw_concurrency_cap=.0001))
    normal = price_stagger_conservation(_model("qwen4"), hw, B=2, runtime="m4_direct")
    capped = price_stagger_conservation(_model("qwen4"), limited, B=2, runtime="m4_direct")
    assert capped.lockstep_ms == normal.lockstep_ms
    assert capped.batch_seq_ms > normal.batch_seq_ms
    assert capped.best_ms <= capped.lockstep_ms


def test_overlapping_views_and_excess_bandwidth_are_rejected():
    report = _report(APPLE)
    hw = REFERENCE_TARGET_PROFILES[APPLE].knowledge
    left, right = report.plan.slices
    with pytest.raises(VerificationError):
        overlapping = replace(right, view=left.view)
        plan = replace(report.plan, slices=(left, overlapping))
        verify_stagger_plan(replace(report, plan=plan), hw)
    stage = next(s for s in report.plan.stages if s.contract.kind == "concurrent_region")
    with pytest.raises(VerificationError):
        alias = replace(stage, contract=replace(stage.contract, views=(left.view, left.view)))
        stages = tuple(alias if s is stage else s for s in report.plan.stages)
        verify_stagger_plan(replace(report, plan=replace(report.plan, stages=stages)), hw)
    limit = hw.sync.bw_concurrency_cap * hw.memory.main_level().read_gbs
    assert stage.contract.est_bw_gbs <= limit
    with pytest.raises(VerificationError):
        overflow = replace(stage, contract=replace(stage.contract, est_bw_gbs=limit + 1))
        stages = tuple(overflow if s is stage else s for s in report.plan.stages)
        verify_stagger_plan(replace(report, plan=replace(report.plan, stages=stages)), hw)


def _edit_epoch(tape, epoch, **changes):
    # Recompute the digest so a checksum mismatch cannot mask a missing safety check.
    epochs = tuple(replace(e, **changes) if e is epoch else e for e in tape.epochs)
    changed = replace(tape, epochs=epochs)
    return replace(changed, plan_digest=compute_plan_digest(changed))


def test_zero_length_binding_aliases_the_other_microbatch():
    report = _report(APPLE)
    epoch = next(e for e in report.tape.epochs if e.concurrent)
    first, second = epoch.ops
    binding = next(b for b in first.bindings if b.access is AccessMode.WRITE and any(
        b.slot_id == other.slot_id and b.byte_offset + b.nbytes <= other.byte_offset
        for other in second.bindings))
    bindings = tuple(replace(b, nbytes=0) if b is binding else b for b in first.bindings)
    tape = _edit_epoch(report.tape, epoch, ops=(replace(first, bindings=bindings), second))
    with pytest.raises(VerificationError, match="conflicting concurrent bindings"):
        verify_execution_plan(tape)
    with pytest.raises(VerificationError):
        verify_stagger_plan(replace(report, tape=tape), REFERENCE_TARGET_PROFILES[APPLE])


@pytest.mark.parametrize("target", [HOPPER, BLACKWELL])
def test_pdl_requires_an_explicit_entry_fence(target):
    report = _report(target)
    assert report.plan.mechanism.inter_epoch_barrier is BarrierKind.DEVICE_RAW
    tape = _edit_epoch(report.tape, report.tape.epochs[0], pre_barrier=BarrierKind.NONE)
    # No prior hazards are visible to the generic verifier at entry.
    verify_execution_plan(tape)
    with pytest.raises(VerificationError):
        verify_stagger_plan(replace(report, tape=tape), REFERENCE_TARGET_PROFILES[target])
