"""Regression tests for autodiff, training estimates, lowering and counter-guided rewrites."""
from dataclasses import replace as R
from math import prod

import numpy as np
import pytest
from selkie.tests.graphs import stencil_block, routed_block

import selkie as s
from selkie import autodiff as ad


# FP64 autodiff


@pytest.mark.parametrize("shape", [(1, 2, 64), (2, 1, 64)])
def test_ad_rotation_never_spans_rows(shape):
    def first(x):
        return ad.kernel_numpy("RMSNorm", (x,), attrs=dict(dim=x.shape[-1], rot128=True))[0][0, 0, 0]

    with pytest.raises(ValueError):
        ad.vjp_numpy(first, np.zeros(shape))
    _, (grad,) = ad.vjp_numpy(first, np.zeros((*shape[:2], 128)))
    assert np.count_nonzero(grad.reshape(2, 128)[0]) == 128
    assert not grad.reshape(2, 128)[1].any()


def _ad_delta(x, alpha, rate):
    return ad.kernel_numpy("GatedDeltaNet", (x, alpha, np.zeros_like(alpha.data)),
                           (rate, [0.]), dict(H_k=1, H_v=1, D_k=1, D_v=1))[0][0, 1, 0]


@pytest.mark.parametrize("rate", [710., 1000.])
def test_ad_delta_compensating_rate(rate):
    x, alpha = np.ones((1, 4, 3)), np.full((1, 4, 1), -rate)
    with np.errstate(over="raise", invalid="raise"):
        y, (_, da, dr) = ad.vjp_numpy(_ad_delta, x, alpha, np.array([rate]))
    p = .5 / (1 + 1e-6)
    change = p * (1-p) * np.exp(-1.)
    np.testing.assert_allclose(y, p + change, atol=1e-12)
    np.testing.assert_allclose(dr, -change, atol=1e-12)
    np.testing.assert_allclose(da.ravel(), [0., -change, 0., 0.], atol=1e-12)


def _ad_compare_prefix(fn, *args, poison):
    expected, gradients = ad.vjp_numpy(fn, *args)
    assert any(np.linalg.norm(g) > 0 for g in gradients)
    args[poison][:, -1] = np.nan
    actual, got = ad.vjp_numpy(fn, *args)
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-12)
    for gradient, target in zip(got, gradients, strict=True):
        np.testing.assert_allclose(gradient, target, rtol=0., atol=1e-12)


def test_ad_delta_poisoned_suffix():
    _ad_compare_prefix(_ad_delta, np.ones((1, 4, 3)), np.zeros((1, 4, 1)), np.zeros(1), poison=0)


def test_ad_attention_bad_future_query():
    def attend(*args):
        return ad.kernel_numpy("GQAAttention", args, attrs=dict(H=1, KV=1, HD=2))[0]

    args = np.random.default_rng(16).normal(size=(3, 1, 3, 2))
    _ad_compare_prefix(lambda *xs: attend(*xs)[:, :2], *args, poison=0)
    assert np.isnan(attend(*args).data[:, -1]).all()


def test_ad_indexer_mask_before_projection():
    attrs = dict(H=1, KV=1, HD=4, index_dim=4, block_size=2, budget=2, eps=1e-6,
                 rope_dim=2, theta=10000.)
    x = np.random.default_rng(33).normal(size=(1, 4, 4))

    def index(k, w, raw):
        return ad.kernel_numpy("SparseIndexerAttention", (x, k, x, x, raw),
                               ([0.], w, [0.], [0.]), attrs)

    _ad_compare_prefix(lambda k, w: index(k, w, x)[0][:, :2], x.copy(), np.zeros(4), poison=0)
    raw = x.copy()
    raw[0, 1] = np.nan
    pending = index(x, np.zeros(4), raw)[3].data
    np.testing.assert_allclose(pending[:, ::2], 0., atol=1e-12)
    assert np.isnan(pending[:, 1]).all()
    assert np.linalg.norm(pending[:, 3]) > 0


def _ad_small_model():
    return s.llama3_8b(layers=1, d_model=8, n_heads=1, kv_heads=1, head_dim=8, ffn_dim=12, vocab=16)


@pytest.mark.parametrize("bias", [False, True])
def test_ad_repeated_split_vocab(bias):
    model = _ad_small_model()
    n, h, *tail = model.post_ops
    pack = model.weight_packs[-1]
    w = R(pack.weights[-1], shape=(4, 4))
    pieces = (w, R(w, name="other"))
    if bias:
        pieces += (R(w, name="bias", shape=(8,), repack_role="none"),)
    pack = R(pack, weights=(*pack.weights[:-1], *pieces))
    attrs = dict(h.attrs, segments=(4, 4), bias=bias)
    h = R(h, weights=tuple(weight.name for weight in pieces), attrs=tuple(sorted(attrs.items())))
    repeated = R(model, weight_packs=(*model.weight_packs[:-1], pack), post_ops=(n, h, *tail))
    g = ad.build_training_graph(repeated, seq_len=3)
    rng = np.random.default_rng(16)
    params = {p.name: rng.normal(scale=.25, size=p.shape) for p in g.canonical_weights}
    ws = tuple(params[p.name] for p in pieces)
    x = rng.normal(size=(1, 3, 8))
    y, grads = ad.vjp_numpy(lambda *p: ad.kernel_numpy("Linear", (x,), p, dict(attrs, outputs=1))[0], *ws)
    shared = np.concatenate(ws[:2])
    dense = np.kron(np.eye(2), shared)
    expected = x @ dense.T + (np.tile(ws[2], 2) if bias else 0.)
    np.testing.assert_allclose(y, expected, atol=1e-12)
    assert all(np.linalg.norm(gw) > 0 for gw in grads)
    tokens, labels = np.array([[1, 2, 3]]), np.array([[0, 7, 15]])
    loss, dw = ad.eval_training_step_numpy(g, params, tokens, labels)
    assert ad.numpy_vjp_check(g, params, tokens, labels)["max_abs"] < 1e-8
    assert all(np.linalg.norm(dw[p.name]) > 0 for p in pieces)
    if not bias:
        full = ad.build_training_graph(model, seq_len=3)
        ref, grad = ad.eval_training_step_numpy(full, dict(params, lm_head=dense), tokens, labels)
        np.testing.assert_allclose(loss, ref, atol=1e-12)
        np.testing.assert_allclose(dw["embed_tokens"], grad["embed_tokens"], atol=1e-12)
        expected = grad["lm_head"][:8, :4] + grad["lm_head"][8:, 4:]
        np.testing.assert_allclose(np.concatenate([dw[p.name] for p in pieces]), expected, atol=1e-12)


@pytest.mark.parametrize("fn", [ad.eval_training_step_numpy, ad.numpy_vjp_check])
def test_ad_reject_wrong_checkpoint_shape(fn):
    graph = ad.build_training_graph(_ad_small_model(), seq_len=2)
    params = {w.name: np.ones(w.shape) for w in graph.canonical_weights}
    x = np.array([[1, 2]])
    params["lm_head"] = np.ones((8, 8))
    with pytest.raises(ValueError, match="lm_head"):
        fn(graph, params, x, x)


def test_ad_peak_bits_are_detached():
    x = np.array([[[1., 2., 3., 4.]]])
    result = ad.numpy_vjp_check(lambda z: ad.kernel_numpy("RMSNorm", (z,), attrs=dict(defer_peak=True)), x)
    assert result["max_abs"] < 1e-8
    # Keep checking floating outputs, including deliberately disconnected ones.
    assert ad.numpy_vjp_check(lambda z: ad._Var(z.data), x)["max_abs"] > .01


@pytest.mark.parametrize("mode", ["softmax_topk", "sigmoid_bias"])
def test_ad_router_poisoned_unselected(mode):
    x = np.array([[2., 1., np.nan], [2., 1., -1.]])
    _, gates = ad.kernel_numpy("TopKRouter", (x,), attrs=dict(E=3, K=2, norm=mode))
    assert np.isnan(gates.data[0]).all()
    assert np.isfinite(gates.data[1]).all()


@pytest.mark.parametrize("index", [-.9, .2, np.nan, np.inf])
def test_ad_moe_invalid_index(index):
    x = np.ones((1, 1, 1))
    with np.errstate(invalid="raise"), pytest.raises(ValueError, match="expert"):
        ad.kernel_numpy("GroupedMoE", (x, index*x, x), (np.ones((1, 2, 1)), x), dict(E=1, K=1, f=1))


@pytest.mark.parametrize("name", ["x.load_balance", "byte_features", "x.coda_in", "jepa.predictions"])
def test_ad_hidden_name_does_not_enable_aux(name):
    model = _ad_small_model()
    n, h, *tail = model.post_ops
    norm = R(n, outputs=(R(n.outputs[0], name=name),))
    head = R(h, inputs=(name,))
    original = ad.build_training_graph(model, seq_len=2)
    renamed = ad.build_training_graph(R(model, post_ops=(norm, head, *tail)), seq_len=2)
    params = {w.name: np.ones(w.shape) for w in original.canonical_weights}
    x = np.array([[1, 2]])
    ref, expected = ad.eval_training_step_numpy(original, params, x, x)
    value, grads = ad.eval_training_step_numpy(renamed, params, x, x)
    np.testing.assert_allclose(value, ref, atol=1e-12)
    for key in grads:
        np.testing.assert_allclose(grads[key], expected[key], atol=1e-12)
    assert ad.analytical_training_flops(original) == ad.analytical_training_flops(renamed)


def test_ad_head_name_is_not_a_byte_projection():
    model = _ad_small_model()
    norm, head, *tail = model.post_ops
    pack = model.weight_packs[-1]
    renamed = R(pack.weights[-1], name="ordinary.q_out.weight")
    pack = R(pack, weights=(*pack.weights[:-1], renamed))
    model = R(model, weight_packs=(*model.weight_packs[:-1], pack),
              post_ops=(norm, R(head, weights=(renamed.name,)), *tail))
    graph = ad.build_training_graph(model, seq_len=2)
    params = {w.name: np.ones(w.shape) for w in graph.canonical_weights}
    x = np.array([[1, 2]])
    loss, _ = ad.eval_training_step_numpy(graph, params, x, x)
    assert loss == pytest.approx(np.log(model.vocab))


def test_ad_two_hidden_names_are_not_auxiliary_heads():
    model = _ad_small_model()
    visit, = model.visits
    last = visit.ops[-1]
    norm, head, *tail = model.post_ops
    last = R(last, outputs=(R(last.outputs[0], name="jepa.predictions"),))
    norm = R(norm, inputs=("jepa.predictions",), outputs=(R(norm.outputs[0], name="jepa.gates"),))
    model = R(model, visits=(R(visit, ops=(*visit.ops[:-1], last)),),
              post_ops=(norm, R(head, inputs=("jepa.gates",)), *tail))
    graph = ad.build_training_graph(model, seq_len=2)
    assert not graph.loss.aux_losses
    assert graph.forward_ops[-1].inputs == ("jepa.gates", "labels")


def test_solver_ordered_scratch_cannot_overwrite_counter_bases():
    from selkie.lower.regions import lower_region
    from selkie.regions import RegionOpSpec, RegionSpec, View
    from selkie.tests.test_metal4_nax import _projection, verify_typed_kernel

    def build(*_):
        return _projection("proj6_post_qkv_n64", 4, 2, m=1)

    plan = verify_typed_kernel(build(), build_typed_kernel=build)
    size = next(b.nbytes for b in plan.kernel.buffers if b.name == "scratch")

    def lower(offset):
        ops = (RegionOpSpec("first"), *(
            RegionOpSpec(name, (("base_word", View(name + ".base", offset + j, 4,
                                                   alias_group="scratch")),
                                ("scratch", View(name, 0, size))), ("first",))
            for name, j in (("left", 0), ("right", 4))))
        return lower_region(RegionSpec(ops), (plan,) * 3)

    assert lower(size).epochs == (("first",), ("left", "right"))
    with pytest.raises(ValueError, match="base_word"):
        lower(0)


@pytest.mark.parametrize("key, alias, hazard", [
    ("old", "temp", True), ("new", "temp", True), ("new", "distinct", False),
])
def test_solver_tpu_state_readers_precede_conflicting_writes(key, alias, hazard):
    from selkie.ir import StateSlot
    from selkie.lower.tpu_plan import lower_tpu_execution_plan, verify_tpu_execution_plan

    profile = s.resolve_profile("tpu_v6e_1")
    model = s.llama3_8b(layers=1)
    visit, = model.visits
    ops = list(visit.ops)
    ops[1] = R(ops[1], state_reads=("old",))
    ops[3] = R(ops[3], state_writes=(key,))
    visit = R(visit, ops=tuple(ops), state_reads=(*visit.state_reads, "old"), state_writes=(key,))
    slots = tuple(StateSlot(name, (1, 1, 32), "bf16", "recurrent", "round_temp",
                            "clear_each_round", group) for name, group in {"old": "temp", key: alias}.items())
    model = R(model, visits=(visit,), state_slots=(*model.state_slots, *slots))
    plan = lower_tpu_execution_plan(model, profile)
    verify_tpu_execution_plan(plan, profile)
    assert (2 in plan.launches[4].dependencies) is hazard
    if hazard:
        forged = R(plan.launches[4], dependencies=(1,))
        with pytest.raises(ValueError, match="noncanonical"):
            verify_tpu_execution_plan(R(plan, launches=(*plan.launches[:4], forged, *plan.launches[5:])),
                                      profile)


def test_solver_concurrent_activation_lifetimes():
    from selkie.sim import simulate_heterogeneous
    from selkie.tests.test_heterogeneous_partition import _linear, HOST, HW

    ops = (_linear(0, dynamic_routing=True), _linear(1, dynamic_routing=True),
           _linear(2, preds=()), _linear(3))
    weights = sum(o.weight_bytes_native for o in ops)
    size = ops[0].act_out_bytes
    fast = R(HOST, dynamic_routes=False, gemm_tops=tuple(R(g, tops=1.5*g.tops) for g in HOST.gemm_tops))
    hw = R(HW, engines=(HOST, fast), points=(), links=(),
           fabric=R(HW.fabric, ram_bytes=weights + 2*size))
    plan = s.partition_heterogeneous(ops, engines=hw.engines, fabric=hw.fabric)
    assert [r.engine_idx for r in plan.program.regions] == [0, 0, 1, 1]
    assert plan.program.scratch_bytes >= 4*size
    assert "hetero.H5_RAM_BUDGET" in plan.guardrails.failures
    assert not simulate_heterogeneous(plan.program, hw).fits_ram
    serial = s.partition_heterogeneous(ops, engines=(HOST,), fabric=R(hw.fabric, retention=(1.,)))
    assert serial.program.scratch_bytes == 2*size and serial.guardrails.passed


def test_solver_topk_requires_dynamic_routes():
    from selkie.tests.test_heterogeneous_partition import HOST, HW

    slow = R(HOST, pool=(R(HOST.pool[0], barrier_fast_us=30.),))
    plan = s.partition_heterogeneous(routed_block(),
                                     engines=(slow, R(HOST, dynamic_routes=False)), fabric=HW.fabric)
    routers = [(op.dynamic_routing, r.engine_idx) for r in plan.program.regions
               for i in r.op_indices if (op := plan.program.ops[i]).op_kind == "TopKRouter"]
    assert routers and set(routers) == {(True, 0)}


def test_solver_tpu_sparse_budget_survives_lowering():
    from selkie.lower.tpu_plan import lower_tpu_execution_plan, verify_tpu_execution_plan

    profile = s.resolve_profile("tpu_v6e_1")
    for budget in (8, 12):
        plan = lower_tpu_execution_plan(s.qwen4_mtp(max_len=16, budget=budget), profile)
        verify_tpu_execution_plan(plan, profile)
        i = next(i for i, l in enumerate(plan.launches) if l.family == "sparse_indexer_attn")
        assert plan.launches[i].budget == budget
        assert all(l.budget is None for l in plan.launches if l.family != "sparse_indexer_attn")
        forged = R(plan.launches[i], budget=20-budget)
        with pytest.raises(ValueError, match="noncanonical"):
            verify_tpu_execution_plan(R(plan, launches=(*plan.launches[:i], forged, *plan.launches[i+1:])),
                                      profile)


@pytest.mark.parametrize("batch, width", [(9, 7), (8, 8), (13, 5)])
def test_solver_tpu_expert_padded_gate_workspace(batch, width):
    from selkie.lower.tpu_plan import lower_tpu_execution_plan

    model = s.qwen4_mtp(s.Qwen4Config.tiny(max_batch=batch, max_verify_m=width, budget=2048, top_k=1))
    plan = lower_tpu_execution_plan(model, s.resolve_profile("tpu_v6e_1"))
    launch = next(l for l in plan.launches if l.family == "ragged_gmm_moe")
    # Segmented routing keeps eight-row tiles on both sides of 64 routes.
    assert launch.schedule.tile_m == 8
    padded_rows = launch.grid[0] * launch.schedule.tile_m
    assert padded_rows >= batch * width
    # Routed BF16 inputs must coexist with the padded FP32 gate/up result.
    assert plan.scratch_bytes >= padded_rows * (2*model.d_model + 4*256)


@pytest.mark.parametrize("spin, expected", [(1., [0, 0]), (1e6, [0, 1])])
def test_solver_secondary_pool_cold_wake(spin, expected):
    from selkie.sim import simulate_heterogeneous
    from selkie.tests.test_heterogeneous_partition import _linear, HOST, HW

    pool = R(HOST.pool[0], spin_us=spin, dram_read_gbs=1000.)
    hw = R(HW, engines=(HOST, R(HOST, dynamic_routes=False, pool=(pool,))), links=(), points=())
    ops = (_linear(0, m=1, dynamic_routing=True), _linear(1, m=1))
    plan = s.partition_heterogeneous(ops, engines=hw.engines, fabric=hw.fabric)
    assert [r.engine_idx for r in plan.program.regions] == expected
    assert plan.estimated_us == pytest.approx(simulate_heterogeneous(plan.program, hw).wall_ms * 1000)


def test_solver_prices_windowed_history():
    model = routed_block()
    short, full, long = (next(o for o in s.extract_hetero_ops(model, ctx=ctx)
                              if o.op_kind == "GQAAttention") for ctx in (8, 16, 32))
    assert (short.K, full.K, long.K) == (16, 32, 32)
    assert full.act_in_bytes - short.act_in_bytes == 2 * 1 * 32 * 8 * 2
    assert long.act_in_bytes == full.act_in_bytes


@pytest.mark.parametrize("allowed", [(), ("lazy_f4",), ("lazy_h4",)])
def test_solver_unpack_fallback_respects_allowlist(allowed):
    from selkie.lower.hw_solver import select_unpack_mode
    from selkie.tests.test_hw_unpack import MEASURED

    assert select_unpack_mode(MEASURED, codec="q4_g64", rows=9,
                              supported_modes=("stock_f32",)).mode == "stock_f32"
    with pytest.raises(ValueError, match="unpack"):
        select_unpack_mode(MEASURED, codec="q4_g64", rows=9, supported_modes=allowed)


# Training and deployment memory, communication and speculative verification.
_MEM_TPU = s.resolve_profile("tpu_v6e_1")
_MEM_MAC = s.resolve_profile("m5_ultra_80c")


def _mem_llama(layers=1, vocab=8192):
    return s.llama3_8b(layers=layers, d_model=128, n_heads=2, kv_heads=2,
                       head_dim=64, ffn_dim=256, vocab=vocab)


def test_mem_context_replicates_vocabulary_table():
    from selkie.tests.graphs import byte_decoder
    m = byte_decoder(vocab=32768)
    graph = s.build_training_graph(m, seq_len=32, batch_size=2)

    def saved(plan):
        result = s.solve_remat(graph, _MEM_TPU, policy="none", sharding=plan)
        assert "byte_features" in result.checkpoint_tensors
        return result.saved_act_bytes

    local = saved(s.ShardingPlan(cp=2))
    assert local >= 32768 * 128 * 2
    assert local == saved(s.ShardingPlan(dp=2)) < saved(s.ShardingPlan())


def test_mem_ce_caps_the_local_vocabulary():
    cfg = s.TrainingConfig(seq_len=512, loss=s.LossSpec(chunk_size=512, v_tile=4096),
                           hbm_headroom_frac=(36 << 20) / _MEM_TPU.ram_bytes)
    plan = s.ShardingPlan(tp=2)
    small = s.simulate_training(_mem_llama(vocab=4096), _MEM_TPU, cfg, sharding=plan)
    large = s.simulate_training(_mem_llama(), _MEM_TPU, cfg, sharding=plan)
    assert small.workspace_bytes == 4 * 512 * 2048 and small.fits_mem
    assert large.workspace_bytes == 4 * 512 * 4096 and not large.fits_mem


def test_mem_pipeline_owns_whole_head_and_final_layer():
    from selkie.lower.sharding import _persistent_floor

    m = _mem_llama(3, 262144)
    graph = s.build_training_graph(m, seq_len=16)
    cfg = s.TrainingConfig(seq_len=16, hbm_headroom_frac=(640 << 20) / _MEM_TPU.ram_bytes)
    stage = s.simulate_training(m, _MEM_TPU, cfg, sharding=s.ShardingPlan(pp=3))
    owners = {k for op in (*m.visits[-1].ops, *m.post_ops) for k in op.weights}
    groups = {name: g for g in graph.optimizer_groups for name in g.weights}
    required = 0
    for w in graph.canonical_weights:
        if w.name in owners:
            g = groups[w.name]
            required += prod(w.shape) * (g.weight_bytes_per_param + g.master_bytes_per_param
                                         + g.state_bytes_per_param + g.ema_bytes_per_param + 4)
    persistent = (stage.weight_bytes + stage.master_bytes + stage.opt_state_bytes
                  + stage.ema_bytes + stage.grad_bytes)
    assert persistent == pytest.approx(required, abs=1, rel=0)
    assert _persistent_floor(graph, stage.sharding_plan) == persistent - stage.grad_bytes
    assert not stage.fits_mem and stage.peak_mem_bytes > stage.mem_budget_bytes
    assert stage.weight_bytes < s.simulate_training(m, _MEM_TPU, cfg).weight_bytes


def test_mem_ema_offload_keeps_unified_memory_resident():
    m = s.llama3_8b(layers=56)
    cfg = s.TrainingConfig(seq_len=64)
    offload = s.ShardingPlan(offload_ema_to_host=True)
    base = s.simulate_training(m, _MEM_MAC, cfg)
    assert base.ema_bytes > 0 and not base.fits_mem
    assert s.simulate_training(m, _MEM_TPU, cfg, sharding=offload).ema_bytes == 0
    result = s.simulate_training(m, _MEM_MAC, cfg, sharding=offload)
    assert result.ema_bytes == base.ema_bytes
    assert result.peak_mem_bytes == base.peak_mem_bytes and not result.fits_mem


def test_mem_sku_unified_host_weights():
    from selkie.lower.sku_planner import estimate_model_resident_bytes, plan_model_on_sku

    m = s.qwen4_35b_a3b()
    first, *rest = m.weight_packs
    weight, *tail = first.weights
    m = R(m, weight_packs=(R(first, weights=(R(weight, placement="host_ram"), *tail)), *rest))
    device, state = estimate_model_resident_bytes(m)
    unified, _ = estimate_model_resident_bytes(m, include_host_ram=True)
    assert unified > device
    discrete = plan_model_on_sku(s.resolve_profile("h100_sm90"), m)
    assert discrete.peak_ram_bytes == device + state + discrete.scratch_bytes
    mac = plan_model_on_sku(s.resolve_profile("m5_pro_20c"), m)
    assert mac.peak_ram_bytes == unified + state + mac.scratch_bytes


@pytest.mark.parametrize("streams", [2, 4])
def test_mem_metal_features_match_draft_bus(streams):
    pair = s.qwen4_speculative_pair(s.Qwen4Config.tiny(max_batch=2, streams=streams))
    hidden = next(t for op in pair.target.ops for t in op.outputs if t.name == pair.target_hidden)
    result = s.lower_overlay_to_target(pair.draft, s.DeploymentOverlay(), _MEM_MAC, ctx=16)
    slots = {slot.name: slot.nbytes for slot in result.execution_plan.slots}
    assert slots["features"] == 2 * prod(hidden.shape)


@pytest.mark.parametrize("output", ["l0.attention", "l0.moe", "l0.out"])
def test_mem_cuda_fp32_writer(output):
    m = stencil_block(max_verify_m=4)
    result = s.lower_overlay_to_target(m, s.DeploymentOverlay(), "h100_sm90", ctx=16)
    sizes = {name: size for name, _, size in result.cuda_storage[0]}
    tensors = {t.name: t for op in m.ops for t in op.outputs}
    assert sizes["l0.pending_k"] == prod(tensors["l0.pending_k"].shape)
    assert sizes[output] == 4 * prod(tensors[output].shape)


@pytest.mark.parametrize("dilation", [1, 2])
def test_mem_context_conv_halo_both_passes(dilation):
    from selkie.models.llama import _Decoder
    from selkie.models.qwen4 import _conv

    decoder = _Decoder(64, 128, 1, 16, 1, "bf16", "bf16", 1e-6)
    x = decoder.embed()
    with decoder.layer(0):
        y = _conv(decoder, "a", decoder.norm("n", x, 64), 64, dilation)
    m = decoder.finish("conv", y)
    link = s.InterconnectSpec(chips=2, mesh=(2,), intra_bw_gbs=1., overlap_eff=0.)
    cfg = s.TrainingConfig(batch_size=2, seq_len=16)
    dp = s.simulate_training(m, _MEM_TPU, cfg, sharding=s.ShardingPlan(dp=2), interconnect=link)
    cp = s.simulate_training(m, _MEM_TPU, cfg, sharding=s.ShardingPlan(cp=2), interconnect=link)
    assert dp.grad_bytes == cp.grad_bytes
    halo = 2 * 3 * dilation * 64 * 2
    assert cp.comm_total_ms - dp.comm_total_ms == pytest.approx(2 * halo / 1e6)


def test_mem_delta_and_convolution_cross_the_same_context_boundary():
    model = s.qwen4_35b_a3b(s.Qwen4Config.tiny(layers=1))
    cfg = s.TrainingConfig(batch_size=2, seq_len=16)
    link = s.InterconnectSpec(chips=2, mesh=(2,), intra_bw_gbs=1., overlap_eff=0.)
    dp, cp = (s.simulate_training(model, _MEM_TPU, cfg, sharding=p, interconnect=link)
              for p in (s.ShardingPlan(dp=2), s.ShardingPlan(cp=2)))
    state = 4 * 2 * 4 * 8 * 16
    halo = 2 * 2 * 3 * 96
    assert cp.comm_total_ms - dp.comm_total_ms == pytest.approx(2 * (state + halo) / 1e6)


def test_mem_nvfp4_half_record_padding():
    from selkie.lower.sku_planner import _packed_bytes

    w = next(w for p in stencil_block().weight_packs for w in p.weights
             if w.repack_role == "moe_nvfp4_down")
    w = R(w, shape=(*w.shape[:2], 384))
    experts, rows, k = w.shape
    assert k % 256 == 128
    full = R(w, shape=(experts, rows, k - 128))
    assert _packed_bytes(full) == experts * (rows * (k // 256) * 144 + 4)
    assert _packed_bytes(w) - _packed_bytes(full) == 80 * experts * rows


def test_mem_trailing_empty_visit_preserves_liveness():
    from selkie.ir import LayerVisit
    from selkie.lower.checkpointing import analyze_liveness

    m = _mem_llama()
    v, = m.visits
    extra = R(m, visits=(v, LayerVisit(1, v.shared_pack_id)))
    a, b = (s.build_training_graph(spec, seq_len=8) for spec in (m, extra))
    assert analyze_liveness(a) == analyze_liveness(b)
    for policy in ("per_layer", "loop_boundary"):
        assert (s.solve_remat(a, _MEM_TPU, policy=policy).recompute_op_ids
                == s.solve_remat(b, _MEM_TPU, policy=policy).recompute_op_ids)


@pytest.mark.parametrize("active", [4., 4.5])
def test_mem_speculation_checks_priced_tree_prefixes(active):
    from selkie.dsl import SpeculationTopology, ProposerTier, DeploymentOverlay, BatchTopology

    pair = s.qwen4_speculative_pair(s.Qwen4Config.tiny(max_batch=2, max_verify_m=5))
    topology = SpeculationTopology("custom", 5, 3, "coupled", (ProposerTier(0, "lookup", 4),),
                                   (1., 1., 1.), active)
    parents = ((-1, 0, 1, 2, 3), (-1, 0, 0, 2, 3))
    overlay = DeploymentOverlay(batch=BatchTopology(2, 5, parents_per_stream=parents))
    full = s.simulate_speculative_round(pair, R(topology, expected_active_m=5.),
                                        _MEM_MAC, ctx=16, overlay=overlay)
    assert full.expected_accept_len == 4.
    with pytest.raises(ValueError, match="depth|accept"):
        s.simulate_speculative_round(pair, topology, _MEM_MAC, ctx=16, overlay=overlay)


# Cache lines, state ordering and staggered microbatches

def _check_writers(writes):
    from types import SimpleNamespace
    from selkie.lower import execution_plan as tape

    slot = tape.BufferSlot(0, "scratch", tape.StorageClass.LTW_SLAB, 128 * 512)
    ops = tuple(tape.LaunchNode(name, "write", (1, 1, 1), (1, 1, 1), 0,
                                tuple(tape.BufferBinding(i, 0, offset, tape.AccessMode[mode], size)
                                      for i, (offset, mode, size) in enumerate(bindings)))
                for name, bindings in writes)
    epoch = tape.EpochStep(0, True, tape.BarrierKind.NONE, (), ops)
    plan = SimpleNamespace(slots=(slot,))
    return lambda: tape._check_cache_lines(plan, epoch, 128)


def test_cache_line_sweep_scales():
    from selkie.tests.test_compile_scaling import LIMIT, _count

    def steps(n):
        check = _check_writers((str(i), [(128 * i, "WRITE", 4)]) for i in range(n))
        return _count(check)[0]

    small, large = steps(32), steps(256)
    assert large <= LIMIT * small, (small, large, large / small)


def test_cache_line_sweep_preserves_atomic_and_launch_exceptions():
    from selkie.contracts import VerificationError

    atomic = (0, "ATOMIC_ADD", 0)
    _check_writers([("a", [atomic]), ("b", [atomic]), ("c", [(128, "WRITE", 4)])])()
    _check_writers([("a", [(0, "WRITE", 16), (4, "WRITE", 4)]), ("b", [(4, "READ", 4)])])()
    for writes in (
        [("a", [(124, "WRITE", 8)]), ("b", [(252, "WRITE", 4)])],
        [("a", [atomic]), ("b", [(64, "WRITE", 4)])],
        [("a", [(128, "WRITE", 0)]), ("b", [(512, "WRITE", 4)])],
        [("a", [(0, "ATOMIC_ADD", 1024)]), ("b", [(0, "ATOMIC_ADD", 2048),
                                                  (256, "WRITE", 4)])],
    ):
        with pytest.raises(VerificationError, match="cache line"):
            _check_writers(writes)()


@pytest.mark.parametrize("mode", ["batch_seq", "stagger_full"])
def test_stagger_narrow_stream_uses_target_line(mode):
    from selkie.contracts import VerificationError
    from selkie.lower.execution_plan import verify_execution_plan
    from selkie.lower.stagger import StaggerMode, lower_stagger_plan, verify_stagger_plan

    mac = s.resolve_profile("m5_ultra_80c")
    line = mac.knowledge.memory.cache_line_bytes
    model = s.llama3_8b(layers=2, d_model=32, n_heads=2, kv_heads=1,
                         head_dim=16, ffn_dim=128, vocab=128)
    r = lower_stagger_plan(model, mac, B=2, M=1, ctx=16,
                           force_mode=StaggerMode(mode), build_tape=True)
    verify_execution_plan(r.tape, cache_line_bytes=line)
    left, right = r.plan.slices
    assert right.view.offset == line and r.tape.slots[2].nbytes >= 2 * line
    bad = R(right, view=R(right.view, offset=64))
    with pytest.raises(VerificationError):
        verify_stagger_plan(R(r, plan=R(r.plan, slices=(left, bad))), mac)


def _state_siblings(first, second, *, delayed=False, grouped=True):
    from selkie.ir import StateSlot

    m = s.llama3_8b(layers=1)
    v, = m.visits
    ops = list(v.ops)
    slots = tuple(StateSlot(key, (1, 1, 32), "bf16", "recurrent", "round_temp",
                            "clear_each_round", "shared") for key in ("a", "b"))
    for i, access, key in zip((1, 3) if delayed else (3, 5), (first, second), ("a", "b")):
        ops[i] = R(ops[i], **{access: (key,)})
    group = (ops[1].op_id, ops[5].op_id)
    v = R(v, ops=tuple(ops), sibling_epochs=(group,) if grouped else (),
          state_reads=tuple(k for op in ops for k in op.state_reads),
          state_writes=tuple(k for op in ops for k in op.state_writes))
    return R(m, visits=(v,), state_slots=m.state_slots + slots)


@pytest.mark.parametrize("profile", [None, "tpu_v6e_1"])
@pytest.mark.parametrize("first,second", [("state_reads", "state_writes"),
                                          ("state_writes", "state_reads"),
                                          ("state_writes", "state_writes")])
def test_sibling_cannot_cross_intervening_state_access(profile, first, second):
    from selkie.contracts import VerificationError
    from selkie.lower.plan import lower

    target = s.resolve_profile(profile) if profile else None
    lower(_state_siblings("state_reads", "state_reads"), target)
    with pytest.raises(VerificationError, match="state"):
        lower(_state_siblings(first, second), target)


@pytest.mark.parametrize("first,second", [("state_reads", "state_writes"),
                                          ("state_writes", "state_reads"),
                                          ("state_writes", "state_writes")])
def test_tpu_verifier_independently_checks_aliased_state(first, second, monkeypatch):
    from selkie.contracts import VerificationError
    from selkie.lower import tpu_plan

    profile = s.resolve_profile("tpu_v6e_1")
    model = _state_siblings(first, second, grouped=False)
    source, consumer = (model.visits[0].ops[i].op_id for i in (3, 5))
    original = tpu_plan._visit_dependencies

    def omit_edge(ops, slots):
        for op, deps in zip(ops, original(ops, slots), strict=True):
            yield tuple(p for p in deps if op.op_id != consumer or ops[p].op_id != source)

    good = tpu_plan.lower_tpu_execution_plan(model, profile)
    tpu_plan.verify_tpu_execution_plan(good, profile)
    # Simulate a planner regression so regenerating the plan repeats the error.
    monkeypatch.setattr(tpu_plan, "_visit_dependencies", omit_edge)
    broken = tpu_plan.lower_tpu_execution_plan(model, profile)
    assert broken != good
    with pytest.raises(VerificationError, match="state"):
        tpu_plan.verify_tpu_execution_plan(broken, profile)


def test_delayed_metal_sibling_cannot_move_past_a_reader():
    from selkie.contracts import VerificationError
    from selkie.dsl import DeploymentOverlay, SyncContract
    from selkie.regions import View

    m = _state_siblings("state_writes", "state_reads", delayed=True, grouped=False)
    visit, = m.visits
    q, v = (visit.ops[i].op_id for i in (1, 5))
    # Keep the consumer of the delayed projection after both siblings.
    ops = list(visit.ops)
    ops.insert(5, ops.pop(2))
    m = R(m, visits=(R(visit, ops=tuple(ops)),))
    edge = SyncContract("parallel", "concurrent_region", (q,), (v,), est_bw_gbs=10,
                        views=(View(q, 0, 64), View(v, 0, 64)))
    overlay = DeploymentOverlay(sync_contracts=(edge,))
    with pytest.raises(VerificationError, match="state"):
        s.lower_overlay_to_target(m, overlay, "m5_ultra_80c", ctx=16)


# Counter coverage, dispatch identity and calibration replay

def test_launch_fusion_needs_real_dispatch_reduction_and_surviving_ids():
    from selkie.tests.test_hardening_counters_conc_audit import _record, _verify

    x = _record(granularity="dispatch", op_ids=("first",), launch_limiter_pct=60)
    y = R(x, gpu_us=90, launch_limiter_pct=0)
    before = [x, R(x, op_ids=("second",))]
    for prior, candidate in ((before, [y, y]), (before + [R(x, op_ids=("third",))], [y, y]),
                             (before, [R(y, op_ids=())])):
        verdict = _verify(prior, candidate, (100 * len(prior), 90 * len(candidate)))
        assert "incomplete_graph_coverage" in verdict.rejection_reasons
    assert _verify(before, [y], (200, 90)).accepted


def _spill_rewrite(before, after):
    from selkie.counters import ResidualCalibrator
    from selkie.lower.counter_guided import diagnose_rewrites, verify_and_accept_rewrite
    from selkie.tests.test_hardening_counters_conc_audit import M5, _record

    target = _record(stack_spill_gbs=500)
    improved = R(target, gpu_us=90, stack_spill_gbs=0)
    cal = ResidualCalibrator(M5)
    base = cal.attribute([target, *before], total_obs_us=300)
    candidate = cal.attribute([improved, *after], total_obs_us=290)
    proposal = next(p for p in diagnose_rewrites(base, M5) if p.op_name == target.op_name)
    return verify_and_accept_rewrite(base, candidate, proposal, M5, parity_ok=True)


@pytest.mark.parametrize("identified", [False, True])
def test_repeated_mmu_pathology_cannot_hide_a_second_spike(identified):
    from selkie.tests.test_hardening_counters_conc_audit import _record

    a = _record("other", granularity="dispatch", mmu_limiter_pct=70,
                op_ids=("a",) if identified else ())
    b = R(a, op_ids=("b",) if identified else (), mmu_limiter_pct=0)
    assert _spill_rewrite([a, b], [b, a]).accepted
    result = _spill_rewrite([a, b], [a, R(b, mmu_limiter_pct=100)])
    assert not result.accepted and "other:mmu_thrash" in result.new_pathologies


def test_pathology_moving_between_dispatch_ids_is_new():
    from selkie.tests.test_hardening_counters_conc_audit import _record

    a = _record("other", granularity="dispatch", mmu_limiter_pct=70, op_ids=("a",))
    b = R(a, op_ids=("b",), mmu_limiter_pct=0)
    result = _spill_rewrite([a, b], [R(a, mmu_limiter_pct=0), R(b, mmu_limiter_pct=70)])
    assert "other:mmu_thrash" in result.new_pathologies


def test_unidentified_repeat_cannot_hide_increased_peak():
    from selkie.tests.test_hardening_counters_conc_audit import _record

    a = _record("other", granularity="dispatch", mmu_limiter_pct=32)
    b = R(a, mmu_limiter_pct=0)
    verdict = _spill_rewrite([a, b], [b, R(a, mmu_limiter_pct=100)])
    assert "other:mmu_thrash" in verdict.new_pathologies


def test_repeated_direct_prediction_is_apportioned_on_replay():
    from selkie.counters import PredictedPhysics, ResidualCalibrator, validate_counter_record
    from selkie.tests.test_hardening_counters_conc_audit import M5, _record

    rows = [R(_record("a", us), kernel_family="other") for us in (40, 80)]
    baseline = {"a": PredictedPhysics(100)}
    cal = ResidualCalibrator(M5)
    assert cal.attribute(rows, baseline).total_pred_us == pytest.approx(100)
    result = cal.fit_overlay([validate_counter_record(r, M5) for r in rows], baseline,
                             sim_evaluator=lambda _: {"a": PredictedPhysics(120)})
    assert result.accepted and result.after_mape_pct == pytest.approx(0)


@pytest.mark.parametrize("missing", [None, 0])
def test_overlay_requires_complete_positive_replay(missing):
    from selkie.counters import PredictedPhysics, ResidualCalibrator, validate_counter_record
    from selkie.tests.test_hardening_counters_conc_audit import M5, _record

    cal = ResidualCalibrator(M5)
    records = [validate_counter_record(_record(name, 120), M5) for name in ("a", "b")]
    baseline = {name: PredictedPhysics(100) for name in ("a", "b")}
    replay = {"a": PredictedPhysics(120)}
    if missing is not None:
        replay["b"] = PredictedPhysics(missing)
    update = cal.fit_overlay(records, baseline, sim_evaluator=lambda _: replay)
    assert not update.accepted and update.updated_coeffs == update.base_coeffs
    assert not update.family_scales and "replay" in update.rejection_reason.lower()
    replay["b"] = PredictedPhysics(120)
    assert cal.fit_overlay(records, baseline, sim_evaluator=lambda _: replay).accepted


def test_one_prediction_cannot_pay_for_both_an_op_and_an_unrelated_family():
    from selkie.counters import PredictedPhysics, ResidualCalibrator
    from selkie.tests.test_hardening_counters_conc_audit import M5, _record

    cal = ResidualCalibrator(M5)
    records = [R(_record("a", 120), kernel_family="b"), R(_record("c", 120), kernel_family="a")]
    with pytest.raises(ValueError, match="ambiguous"):
        cal.attribute(records, {"a": PredictedPhysics(100)})
    full = cal.attribute(records, {"a": PredictedPhysics(100), "c": PredictedPhysics(100)})
    assert full.total_pred_us == pytest.approx(200)
