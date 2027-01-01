"""CPU-only tests for opt-in block-level MoE pruning policies and SelkieSim pricing."""
import pytest

import selkie
from selkie.model_sim import simulate_model
from selkie.models import sparse_decoder, qwen3_30b_a3b, qwen4_35b_a3b
from selkie.sim import (
    MOE_PRUNE_PRESETS,
    MoePrunePolicy,
    SelkieSim,
    expected_unique_experts,
    resolve_moe_prune_policy,
)
from selkie.target import SYNTHETIC_M5U_PROFILE as P


def test_public_exports_and_presets():
    assert selkie.MoePrunePolicy is MoePrunePolicy
    assert selkie.MOE_PRUNE_PRESETS is MOE_PRUNE_PRESETS
    assert selkie.resolve_moe_prune_policy is resolve_moe_prune_policy
    assert selkie.expected_unique_experts is expected_unique_experts

    off = resolve_moe_prune_policy(None)
    assert off == MOE_PRUNE_PRESETS["off"] and not off.enabled
    cons = resolve_moe_prune_policy("conservative")
    fast = resolve_moe_prune_policy("fast")
    assert cons.enabled and cons.mode == "l2" and cons.stage_taus == (0.0, 0.09, 0.0)
    assert cons.root_protect is True and cons.k_min == 4 and cons.small_block_scale == pytest.approx(0.875)
    assert fast.enabled and fast.mode == "l2" and fast.stage_taus == (0.05, 0.10, 0.05)
    assert fast.root_protect is True and fast.k_min == 4 and fast.small_block_scale == pytest.approx(0.875)
    assert cons.tau_for_stage(0, 8) == 0.0 and cons.tau_for_stage(2, 8) == 0.0
    assert cons.tau_for_stage(1, 8) == pytest.approx(0.09)
    assert cons.tau_for_stage(1, 4) == pytest.approx(0.09 * 0.875)
    assert cons.tau_for_stage(1, 1) == 0.0


@pytest.mark.parametrize("bad", [
    dict(name=""),
    dict(mode="bad"),
    dict(stage_taus=(0.0, 0.1)),
    dict(stage_taus=(-0.01, 0.0, 0.0)),
    dict(stage_taus=(0.0, 0.6, 0.0)),
    dict(stage_taus=(0.0, float("nan"), 0.0)),
    dict(k_min=0),
    dict(k_min=9),
    dict(k_min=True),
    dict(root_protect=1),
    dict(small_block_scale=0.0),
    dict(small_block_scale=2.5),
])
def test_policy_validation_rejects_invalid(bad):
    with pytest.raises(ValueError):
        MoePrunePolicy(**bad)


def test_resolve_rejects_unknown_name_or_type():
    with pytest.raises(ValueError, match="Unknown moe_prune"):
        resolve_moe_prune_policy("turbo")
    with pytest.raises(TypeError):
        resolve_moe_prune_policy(123)


@pytest.mark.parametrize("E,K", [(128, 8), (256, 8)])
def test_expected_unique_experts_invariants(E, K):
    # M=1 is an exact no-op for every policy.
    for preset in ("off", "conservative", "fast"):
        assert expected_unique_experts(E, K, 1, preset, stage=1) == pytest.approx(float(K))

    # Monotonic reduction: off > conservative > fast on M=4 and M=8 (loop stage).
    for m in (4, 8):
        u_off = expected_unique_experts(E, K, m, "off", stage=1)
        u_cons = expected_unique_experts(E, K, m, "conservative", stage=1)
        u_fast = expected_unique_experts(E, K, m, "fast", stage=1)
        assert u_off > u_cons > u_fast >= float(K)

    # Prelude and coda are exact no-ops under conservative, pruned under fast.
    for st in (0, 2):
        u_off = expected_unique_experts(E, K, 8, "off", stage=st)
        assert expected_unique_experts(E, K, 8, "conservative", stage=st) == u_off
        assert expected_unique_experts(E, K, 8, "fast", stage=st) < u_off

    # root_protect=False allows more reduction than root_protect=True.
    p_rp = MoePrunePolicy("rp", "l2", (0.0, 0.10, 0.0), 4, True, 0.875)
    p_no = MoePrunePolicy("no", "l2", (0.0, 0.10, 0.0), 4, False, 0.875)
    assert expected_unique_experts(E, K, 8, p_no, stage=1) < expected_unique_experts(E, K, 8, p_rp, stage=1)

    # l2 prunes weakly-supported doubletons too -> slightly lower unique than singleton at M>=4.
    p_sing = MoePrunePolicy("s", "singleton", (0.0, 0.09, 0.0), 4, True, 0.875)
    p_l2 = MoePrunePolicy("l", "l2", (0.0, 0.09, 0.0), 4, True, 0.875)
    assert expected_unique_experts(E, K, 8, p_l2, stage=1) < expected_unique_experts(E, K, 8, p_sing, stage=1)


@pytest.mark.parametrize("runtime", ("auto", "m4_direct"))
@pytest.mark.parametrize("M", (1, 4, 8))
@pytest.mark.parametrize("domain", ("greedy", "coupled"))
def test_selkie_sim_off_exact_and_pruned_gains(runtime, M, domain):
    base = SelkieSim(P, runtime=runtime)
    off = SelkieSim(P, runtime=runtime, moe_prune="off")
    cons = SelkieSim(P, runtime=runtime, moe_prune="conservative")
    fast = SelkieSim(P, runtime=runtime, moe_prune="fast")
    args = (M, 2048, domain, min(M, 3.0))

    assert base.simulate_round(*args) == off.simulate_round(*args)
    assert base.breakdown("full", *args) == off.breakdown("full", *args)
    assert base.sensitivity(*args) == off.sensitivity(*args)

    r_off = off.simulate_round(*args)
    r_cons = cons.simulate_round(*args)
    r_fast = fast.simulate_round(*args)
    if M == 1:
        assert r_cons == r_off
        assert r_fast == r_off
    else:
        assert r_fast["moe_ms"] < r_cons["moe_ms"] < r_off["moe_ms"]
        assert r_fast["gpu_ms_per_round"] < r_cons["gpu_ms_per_round"] < r_off["gpu_ms_per_round"]
        # Sensitivity must retain moe_prune policy cleanly.
        sens = fast.sensitivity(*args)
        assert sens["moe_ms"]["baseline"] == pytest.approx(r_fast["moe_ms"])


@pytest.mark.parametrize("model_fn,target,width", [
    (sparse_decoder, "m5_ultra_80c", 8),
    (qwen4_35b_a3b, "m5_ultra_80c", 4),
    (lambda: qwen4_35b_a3b(max_verify_m=8), "m5_ultra_80c", 8),
    (qwen3_30b_a3b, "m5_ultra_80c", 8),
    (qwen4_35b_a3b, "tpu_v6e_1", 4),
])
def test_simulate_model_generalizes_across_models_and_backends(model_fn, target, width):
    spec = model_fn()
    r_def = simulate_model(spec, target, m=width, ctx=2048, e_l=min(width, 3.0))
    r_off = simulate_model(spec, target, m=width, ctx=2048, e_l=min(width, 3.0), moe_prune="off")
    assert r_def == r_off

    # M=1 is always exact no-op.
    r_m1_off = simulate_model(spec, target, m=1, ctx=2048, e_l=1.0, moe_prune="off")
    r_m1_fast = simulate_model(spec, target, m=1, ctx=2048, e_l=1.0, moe_prune="fast")
    assert r_m1_off == r_m1_fast

    # M>1 strictly reduces MoE time and increases tok/s vs off; on non-wave-quantized
    # geometries fast also strictly beats conservative.
    r_cons = simulate_model(spec, target, m=width, ctx=2048, e_l=min(width, 3.0), moe_prune="conservative")
    r_fast = simulate_model(spec, target, m=width, ctx=2048, e_l=min(width, 3.0), moe_prune="fast")
    assert r_cons.moe_ms < r_off.moe_ms and r_fast.moe_ms < r_off.moe_ms
    assert r_cons.gpu_ms_per_round < r_off.gpu_ms_per_round and r_fast.gpu_ms_per_round < r_off.gpu_ms_per_round
    assert r_cons.tok_per_s > r_off.tok_per_s and r_fast.tok_per_s > r_off.tok_per_s
    if not (spec.name == "Qwen4-35B-A3B" and target == "m5_ultra_80c" and width == 4):
        assert r_fast.moe_ms < r_cons.moe_ms
        assert r_fast.tok_per_s > r_cons.tok_per_s

    if target == "m5_ultra_80c" and spec.name == "Qwen3-30B-A3B":
        r_m4_off = simulate_model(spec, target, m=width, ctx=2048, e_l=3.0, runtime="m4_direct", moe_prune="off")
        r_m4_fast = simulate_model(spec, target, m=width, ctx=2048, e_l=3.0, runtime="m4_direct", moe_prune="fast")
        assert r_m4_fast.moe_ms < r_m4_off.moe_ms
        assert r_m4_fast.wall_ms_per_round < r_m4_off.wall_ms_per_round


def test_batched_single_token_is_exact_noop():
    # P1.3: batch > 1 with m=1 must never receive simulated block-pruning savings.
    spec = qwen3_30b_a3b(max_batch=4)
    for target in ("m5_ultra_80c", "tpu_v6e_1"):
        r_off = simulate_model(spec, target, m=1, ctx=2048, e_l=1.0, moe_prune="off")
        r_fast = simulate_model(spec, target, m=1, ctx=2048, e_l=1.0, moe_prune="fast")
        assert r_fast == r_off


def test_retained_route_bound_and_k_min_validation():
    # P1.4: exact removable-route bound (m - root_protect) * (top_k - k_min) and k_min > top_k rejection.
    pol_k7 = MoePrunePolicy("k7", "l2", (0.2, 0.2, 0.2), k_min=7, root_protect=True)
    assert expected_unique_experts(128, 8, 8, pol_k7, stage=1, base_unique=64.0) >= 57.0
    assert expected_unique_experts(128, 8, 8, pol_k7, stage=1, exponent=1.0, base_unique=64.0) >= 57.0

    pol_k8 = MoePrunePolicy("k8", "l2", (0.2, 0.2, 0.2), k_min=8, root_protect=True)
    assert expected_unique_experts(128, 8, 8, pol_k8, stage=1, base_unique=32.0) == 32.0

    with pytest.raises(ValueError, match="exceeds top_k"):
        expected_unique_experts(16, 2, 8, "fast", stage=1)


def _asymmetric():
    from dataclasses import replace
    model = sparse_decoder(layers=8)
    # Use a larger expert bank in the last visit for an asymmetric cost signal.
    last = sparse_decoder(layers=8, expert_dim=1536)
    return replace(model, visits=(*model.visits[:-1], last.visits[-1]),
                   weight_packs=(*model.weight_packs[:-2], *last.weight_packs[-2:]))


def test_generic_sparse_moe_distinguishes_prelude_vs_coda_stages():
    # P1.5: generic (uncalibrated) pricing preserves stage-specific geometry.
    spec = _asymmetric()
    pre_only = MoePrunePolicy("pre_only", "l2", (0.2, 0.0, 0.0), k_min=4, root_protect=True)
    coda_only = MoePrunePolicy("coda_only", "l2", (0.0, 0.0, 0.2), k_min=4, root_protect=True)
    r_pre = simulate_model(spec, "m5_ultra_80c", m=8, ctx=2048, e_l=3.0,
                           use_calibrated_draft=False, moe_prune=pre_only)
    r_coda = simulate_model(spec, "m5_ultra_80c", m=8, ctx=2048, e_l=3.0,
                            use_calibrated_draft=False, moe_prune=coda_only)
    # The final visit has twice the expert width -> strictly more savings.
    assert r_coda.moe_ms < r_pre.moe_ms


def test_disabled_generic_tpu_and_gpu_match_baseline_exact():
    # P1.1: moe_prune='off' must preserve exact 1b3db4ec grouping & op pricing across TPU and GPU.
    spec = sparse_decoder()
    r_tpu = simulate_model(spec, "tpu_v6e_1", m=4, ctx=2048, e_l=1.0, moe_prune="off")
    r_tpu_def = simulate_model(spec, "tpu_v6e_1", m=4, ctx=2048, e_l=1.0)
    assert r_tpu == r_tpu_def
    assert r_tpu.norm_act_ms == pytest.approx(0.054334543610649884, rel=0, abs=1e-12)
    assert r_tpu.wall_ms_per_round == pytest.approx(9.146103326674167, rel=0, abs=1e-12)

    r_gpu = simulate_model(spec, "m5_ultra_80c", m=8, ctx=2048, e_l=3.0,
                           use_calibrated_draft=False, moe_prune="off")
    r_gpu_def = simulate_model(spec, "m5_ultra_80c", m=8, ctx=2048, e_l=3.0,
                               use_calibrated_draft=False)
    assert r_gpu == r_gpu_def


def test_tpu_pricing_respects_retained_expert_bound_and_stages():
    # P1.2: _stage_pruned_unique and _tpu_stage must respect (m - root_protect) * (top_k - k_min).
    from selkie.model_sim import _stage_pruned_unique, _summary, _tpu_stage, resolve_profile
    from selkie.sim import SelkieSim

    pol_k7 = MoePrunePolicy("k7", "l2", (0.2, 0.2, 0.2), k_min=7, root_protect=True)
    unique, active_routes = _stage_pruned_unique(128, 8, 8, 1, pol_k7, stage=1, base_unique=64.0)
    assert unique >= 57.0
    assert active_routes >= 57.0
    assert round(unique) >= 57

    # Exercise actual _tpu_stage weight scaling on a real Sparse MoE GroupedMoE op.
    spec = sparse_decoder()
    summ = _summary(spec)
    moe_op = next(op for _, ops in summ.sections for op in ops if op.kind == "GroupedMoE")
    sim_off = SelkieSim(resolve_profile("tpu_v6e_1"), moe_prune="off")
    sim_k7 = SelkieSim(resolve_profile("tpu_v6e_1"), moe_prune=pol_k7)
    st_off, _ = _tpu_stage(moe_op, spec, sim_off, 8, 2048, None, None, {}, stage=1)
    st_k7, _ = _tpu_stage(moe_op, spec, sim_k7, 8, 2048, None, None, {}, stage=1)
    # Ratio of priced tiles (active_k7 / active_off) must be >= 57 / 64.
    assert st_k7.tiles * 64 >= st_off.tiles * 57

    spec = _asymmetric()
    pre_only = MoePrunePolicy("pre_only", "l2", (0.2, 0.0, 0.0), k_min=4, root_protect=True)
    coda_only = MoePrunePolicy("coda_only", "l2", (0.0, 0.0, 0.2), k_min=4, root_protect=True)
    r_pre = simulate_model(spec, "tpu_v6e_1", m=8, ctx=2048, e_l=3.0, moe_prune=pre_only)
    r_coda = simulate_model(spec, "tpu_v6e_1", m=8, ctx=2048, e_l=3.0, moe_prune=coda_only)
    assert r_coda.moe_ms != r_pre.moe_ms
