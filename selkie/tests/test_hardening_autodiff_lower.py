"""Regression tests for training numerics, placement and lowering invariants."""
from dataclasses import replace

import numpy as np
import pytest
from selkie.models import training_decoder


# FP64 training oracle
def _ad_spec():
    from selkie.models import llama3_8b

    return llama3_8b(layers=1, d_model=8, n_heads=1, kv_heads=1, head_dim=8, ffn_dim=12, vocab=9)


@pytest.mark.parametrize("bias", [False, True])
def test_ad_split_vocab_head(bias):
    from selkie import autodiff as ad

    spec = _ad_spec()
    pack = spec.weight_packs[-1]
    matrix = pack.weights[-1]
    parts = (replace(matrix, name="left", shape=(4, 8)), replace(matrix, name="right", shape=(5, 8)))
    if bias:
        parts += (replace(matrix, name="bias", shape=(9,), repack_role="none"),)
    pack = replace(pack, weights=pack.weights[:-1] + parts)
    norm, head, *tail = spec.post_ops
    attrs = dict(head.attrs, segments=(4, 5), bias=bias)
    head = replace(head, weights=tuple(p.name for p in parts), attrs=tuple(sorted(attrs.items())))
    split = replace(spec, post_ops=(norm, head, *tail), weight_packs=(*spec.weight_packs[:-1], pack))
    graph = ad.build_training_graph(split, seq_len=3)
    rng = np.random.default_rng(332)
    params = {w.name: rng.normal(scale=.25, size=w.shape) for w in graph.canonical_weights}
    tokens, labels = np.array([[2, 3, 4]]), np.array([[0, 4, 8]])
    loss, grads = ad.eval_training_step_numpy(graph, params, tokens, labels)
    assert ad.numpy_vjp_check(graph, params, tokens, labels)["max_abs"] < 1e-8
    assert all(np.linalg.norm(grads[p.name]) > 0 for p in parts)
    if not bias:
        from selkie import TrainingConfig, simulate_training
        from selkie.lower.hw_solver import extract_hetero_ops

        full = ad.build_training_graph(spec, seq_len=3)
        params["lm_head"] = np.concatenate((params["left"], params["right"]))
        expected, dense = ad.eval_training_step_numpy(full, params, tokens, labels)
        np.testing.assert_allclose(loss, expected, atol=1e-12)
        np.testing.assert_allclose(np.concatenate((grads["left"], grads["right"])), dense["lm_head"], atol=1e-12)
        np.testing.assert_allclose(grads["embed_tokens"], dense["embed_tokens"], atol=1e-12)
        assert ad.analytical_training_flops(graph) == ad.analytical_training_flops(full)
        cfg = TrainingConfig(seq_len=3)
        assert simulate_training(split, "tpu_v6e_1", cfg).fwd_ms == pytest.approx(
            simulate_training(spec, "tpu_v6e_1", cfg).fwd_ms, rel=1e-12, abs=1e-15)
        # Concatenated vocabulary segments are one row, unlike a repeated matrix.
        projection = next(op for op in extract_hetero_ops(split, m=2) if op.op_id == head.op_id)
        assert (projection.M, projection.N, projection.K) == (2, 9, 8)


def test_ad_topk_bias_selection():
    from selkie import autodiff as ad, numpy_ref

    x = np.array([[3., 2., 0.]])
    bias = np.array([0., 0., 10.])
    attrs = dict(E=3, K=2, norm="softmax_topk")
    ids, weights = ad.kernel_numpy("TopKRouter", (x,), (bias,), attrs)
    expected, prob = numpy_ref._router(x, (bias,), attrs)
    assert not np.array_equal(expected, np.argsort(-(x + bias))[:, :2])
    np.testing.assert_array_equal(ids.data, expected)
    np.testing.assert_allclose(weights.data, prob, atol=1e-6)
    assert ad.kernel_numpy("TopKRouter", (x,), (bias,), dict(attrs, norm="sigmoid_bias"))[0].data[0, 0] == 2


@pytest.mark.parametrize("operand", ["key", "value"])
def test_ad_masked_nan_value_isolation(operand):
    from selkie import autodiff as ad

    q, k, v = np.random.default_rng(16).normal(size=(3, 1, 3, 2))

    def attend(*xs):
        return ad.kernel_numpy("GQAAttention", xs, attrs=dict(H=1, KV=1, HD=2))[0]

    def prefix(*xs):
        return attend(*xs)[:, :2]

    ref, expected = ad.vjp_numpy(prefix, q, k, v)
    assert np.linalg.norm(expected[0]) > 0
    (k if operand == "key" else v)[:, -1] = np.nan
    assert np.isnan(attend(q, k, v).data[:, -1]).all()
    out, actual = ad.vjp_numpy(prefix, q, k, v)
    np.testing.assert_allclose(out, ref, rtol=0., atol=1e-12)
    for grad, target in zip(actual, expected):
        np.testing.assert_allclose(grad, target, rtol=0., atol=1e-12)


def test_ad_qwen4_routing_uses_configured_eos():
    from selkie import Qwen4Config, autodiff as ad, qwen4_35b_a3b

    cfg = Qwen4Config.tiny(layers=2)
    spec = qwen4_35b_a3b(cfg)
    graph = ad.build_training_graph(spec, seq_len=1, loss=ad.LossSpec(aux_losses=("load_balance",)))
    rng = np.random.default_rng(18)
    params = {w.name: rng.normal(scale=.1, size=w.shape) for w in graph.canonical_weights}
    tokens, labels = np.array([[1]]), np.array([[cfg.eos]])
    loss, _, counts = ad.eval_training_step_numpy(graph, params, tokens, labels, return_counts=True)
    plain, _ = ad.eval_training_step_numpy(ad.build_training_graph(spec, seq_len=1), params, tokens, labels)
    assert loss > plain
    assert counts and all(abs(c.sum() - 1.) < 1e-12 for c in counts.values())
    loss, _, counts = ad.eval_training_step_numpy(graph, params, labels, tokens, return_counts=True)
    plain, _ = ad.eval_training_step_numpy(ad.build_training_graph(spec, seq_len=1), params, labels, tokens)
    np.testing.assert_allclose(loss, plain, rtol=0., atol=1e-12)
    assert counts and all(not np.any(c) for c in counts.values())


@pytest.mark.parametrize("token", [1, 3])
def test_ad_load_balance_excludes_ignored_and_eos(token):
    from selkie import autodiff as ad
    from selkie.models import training_decoder

    from selkie.models import sparse_decoder
    from selkie.tests.graphs import routed_block
    spec = routed_block()
    graph = ad.build_training_graph(spec, seq_len=1, loss=ad.LossSpec(aux_losses=("load_balance",)))
    rng = np.random.default_rng(18)
    params = {w.name: rng.normal(scale=.1, size=w.shape) for w in graph.canonical_weights}
    tokens, labels = np.array([[token]]), np.array([[2 if token == 1 else -100]])
    loss, grads, counts = ad.eval_training_step_numpy(graph, params, tokens, labels, return_counts=True)
    plain = ad.build_training_graph(spec, seq_len=1)
    expected, ref = ad.eval_training_step_numpy(plain, params, tokens, labels)
    np.testing.assert_allclose(loss, expected, atol=1e-12)
    assert counts and all(not np.any(c) for c in counts.values())
    for name in grads:
        np.testing.assert_allclose(grads[name], ref[name], atol=1e-12)


@pytest.mark.parametrize("op", ["softmax", "logsumexp"])
def test_ad_shifted_normalization(op):
    from selkie import autodiff as ad

    x = np.array([[0., -2., -4.], [0., 0., 0.]])
    fn = lambda z: getattr(z, op)()
    offset = 1e16
    ref, (expected,) = ad.vjp_numpy(fn, x)
    y, (grad,) = ad.vjp_numpy(fn, x + offset)
    if op == "softmax":
        np.testing.assert_allclose(y, ref, atol=1e-12)
    np.testing.assert_allclose(grad, expected, atol=1e-12)
    # Plant the old rounded normalization error on the uniform row.
    rounded = np.exp(x[1] + offset - (np.log(3.) + offset))
    assert abs(rounded.sum() - 1.) > .1


def test_ad_shifted_tiled_cross_entropy_dense():
    from selkie import autodiff as ad

    x = np.eye(2)
    w = np.array([[0., -6.], [0., -4.], [0., -2.], [0., 0.]])
    bias = np.full(4, 1e16)
    labels = np.array([2, 0])
    fn = lambda a, b, c: ad.linear_ce_numpy(a, b, labels, c, v_tile=1, chunk_size=1)
    loss, grads = ad.vjp_numpy(fn, x, w, bias)
    logits = x @ w.T + bias
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(loss, -np.log(probs[np.arange(2), labels]).mean(), atol=1e-12)
    dz = (probs - np.eye(4)[labels]) / len(labels)
    for grad, expected in zip(grads, (dz @ w, dz.T @ x, dz.sum(0)), strict=True):
        np.testing.assert_allclose(grad, expected, atol=1e-12)


@pytest.mark.parametrize("case", ["cumsum", "power", "mean", "logsumexp"])
def test_ad_reduction_edge_cases(case):
    from selkie import autodiff as ad

    x = np.arange(6.).reshape(3, 2)
    if case == "cumsum":
        _, (grad,) = ad.vjp_numpy(lambda a: a.cumsum(None), x)
        np.testing.assert_array_equal(grad, np.arange(6, 0, -1).reshape(x.shape))
    elif case == "power":
        with np.errstate(all="raise"):
            _, (grad,) = ad.vjp_numpy(lambda a: a**0, x)
        np.testing.assert_array_equal(grad, np.zeros_like(x))
    elif case == "mean":
        y, (grad,) = ad.vjp_numpy(lambda a: a.mean(-1), x[:0])
        assert y.shape == (0,) and grad.shape == (0, 2)
    else:
        y, (grad,) = ad.vjp_numpy(lambda a: a.logsumexp(None), x)
        assert y.shape == () and y == pytest.approx(np.log(np.exp(x).sum()))
        np.testing.assert_allclose(grad, np.exp(x) / np.exp(x).sum(), atol=1e-12)


def test_ad_deferred_peak():
    from selkie import autodiff as ad, numpy_ref

    spec = _ad_spec()
    norm, *tail = spec.post_ops
    peak = ad.TensorSpec("peak", "u32", norm.outputs[0].shape[:-1])
    attrs = dict(norm.attrs, defer_peak=True)
    norm = replace(norm, outputs=(*norm.outputs, peak), attrs=tuple(sorted(attrs.items())))
    graph = ad.build_training_graph(replace(spec, post_ops=(norm, *tail)), seq_len=3)
    rng = np.random.default_rng(76)
    params = {w.name: rng.normal(scale=.1, size=w.shape) for w in graph.canonical_weights}
    assert ad.numpy_vjp_check(graph, params, np.array([[2, 3, 4]]), np.array([[3, 4, 5]]))["max_abs"] < 1e-8
    fn = lambda a: ad.kernel_numpy("RMSNorm", (a,), attrs=dict(attrs, outputs=2))
    (y, bits), (grad,) = ad.vjp_numpy(fn, rng.normal(size=(1, 3, 8)), cotangent=(0., 1.))
    np.testing.assert_array_equal(bits, numpy_ref.max_abs_bits(y))
    np.testing.assert_array_equal(grad, 0.)


# Training placement, communication, and activation lifetimes.
@pytest.mark.parametrize("tiny", [True, False])
def test_sim_fsdp_only_partitions_eligible_matrices(tiny):
    from math import prod
    from selkie import ShardingPlan, TrainingConfig, build_training_graph, simulate_training
    from selkie.lower.sharding import _persistent_floor

    spec = training_decoder(tiny=tiny)
    graph = build_training_graph(spec, batch_size=2, seq_len=16)
    shapes = {w.name: w.shape for w in graph.canonical_weights}
    shardable = [(prod(shapes[w]), g.weight_bytes_per_param)
                 for g in graph.optimizer_groups if g.algo == "adamw"
                 for w in g.weights if len(shapes[w]) == 2 and shapes[w][0] % 2 == 0]
    assert 0 < sum(n for n, _ in shardable) < graph.total_params

    def run(p):
        return simulate_training(spec, "tpu_v6e_1", TrainingConfig(batch_size=2, seq_len=16), sharding=p)

    base = run(ShardingPlan())
    one, two, three = (run(ShardingPlan(fsdp=2, zero_stage=i)) for i in (1, 2, 3))
    assert base.weight_bytes == one.weight_bytes == two.weight_bytes
    assert base.grad_bytes == one.grad_bytes
    assert base.weight_bytes - three.weight_bytes == sum(n * b for n, b in shardable) // 2
    assert two.grad_bytes == three.grad_bytes == base.grad_bytes - 2 * sum(n for n, _ in shardable)
    persistent = three.weight_bytes + three.master_bytes + three.opt_state_bytes + three.ema_bytes
    assert persistent - len(graph.optimizer_groups) <= _persistent_floor(graph, three.sharding_plan) <= persistent


@pytest.mark.parametrize("kind,legal", [("adamw", True), ("muon_pe6", False)])
def test_sim_tensor_split_must_divide_muon_long_axis(kind, legal):
    from selkie import OptimizerSpec, ShardingPlan, build_training_graph, llama3_8b
    from selkie.lower.sharding import enumerate_sharding_candidates, valid

    graph = build_training_graph(llama3_8b(layers=1, ffn_dim=4097), seq_len=16,
                                 opt=OptimizerSpec(kind=kind))
    assert valid(graph, ShardingPlan())
    assert valid(graph, ShardingPlan(tp=2, pe6_sharding_mode="gram_allreduce")) == legal
    assert any(p.tp == 2 for p in enumerate_sharding_candidates(graph, 2)) == legal


@pytest.mark.parametrize("label", ["internal.l0.swiglu", "d.l0.swiglu"])
@pytest.mark.parametrize("policy", ["none", "per_layer"])
def test_sim_tensor_names_are_independent_of_private_buffers(label, policy):
    from selkie import build_training_graph, llama3_8b, solve_remat
    from selkie.lower.checkpointing import analyze_liveness

    spec = llama3_8b(layers=1)
    visit, = spec.visits
    rename = lambda name: label if name == "l0.gate_proj" else name
    ops = tuple(replace(op, inputs=tuple(map(rename, op.inputs)),
                        outputs=tuple(replace(t, name=rename(t.name)) for t in op.outputs))
                for op in visit.ops)
    baseline = build_training_graph(spec, seq_len=8)
    changed = build_training_graph(replace(spec, visits=(replace(visit, ops=ops),)), seq_len=8)
    expected = solve_remat(baseline, "tpu_v6e_1", policy=policy)
    plan = solve_remat(changed, "tpu_v6e_1", policy=policy)
    live = analyze_liveness(changed)
    assert live.live_bytes == analyze_liveness(baseline).live_bytes
    assert len({x for x, _, _ in live.intervals}) == len(live.intervals)
    assert (plan.peak_act_bytes, plan.saved_act_bytes) == (expected.peak_act_bytes, expected.saved_act_bytes)
    if policy == "none":
        assert label in plan.checkpoint_tensors


@pytest.mark.parametrize("tower", [False, True])
def test_sim_data_replicas_retain_full_vocabulary_features(tower):
    from selkie import ShardingPlan, build_training_graph, solve_remat

    from selkie.tests.graphs import byte_decoder
    spec = byte_decoder() if tower else training_decoder(tiny=True)
    small = build_training_graph(spec, batch_size=1, seq_len=16)
    large = build_training_graph(spec, batch_size=2, seq_len=16)
    local = solve_remat(small, "tpu_v6e_1", policy="none")
    dp = solve_remat(large, "tpu_v6e_1", policy="none", sharding=ShardingPlan(dp=2))
    assert ("byte_features" in local.checkpoint_tensors) == tower
    assert (dp.saved_act_bytes, dp.peak_act_bytes) == (local.saved_act_bytes, local.peak_act_bytes)


def test_sim_delta_context_transmits_boundary_and_adjoint():
    from selkie import (InterconnectSpec, Qwen4Config, ShardingPlan, TrainingConfig,
                        qwen4_35b_a3b, simulate_training)

    spec = qwen4_35b_a3b(Qwen4Config.tiny(layers=1))
    cfg = TrainingConfig(batch_size=2, seq_len=16)
    link = InterconnectSpec(chips=2, mesh=(2,), intra_bw_gbs=1., overlap_eff=0.)
    dp, cp = (simulate_training(spec, "tpu_v6e_1", cfg, sharding=p, interconnect=link)
              for p in (ShardingPlan(dp=2), ShardingPlan(cp=2)))
    # Both layouts reduce the same gradients. Only CP exchanges DeltaNet state + CausalConv boundary (fwd + bwd).
    state = 4 * cfg.batch_size * 4 * 8 * 16
    conv = 2 * cfg.batch_size * 3 * 96
    assert cp.comm_total_ms - dp.comm_total_ms == pytest.approx(2 * (state + conv) / 1e6)


def test_sim_canonical_expert_placement_independent_of_alias():
    from selkie import OpKind, OptimizerSpec, ShardingPlan, TrainingConfig, simulate_training

    from selkie.models import sparse_decoder
    spec = sparse_decoder(tiny=True)
    name = next(op.weights[0] for op in spec.ops if op.op is OpKind.GroupedMoE)
    packs = []
    for pack in spec.weight_packs:
        weights = []
        for w in pack.weights:
            if w.name == name:
                weights.append(replace(w, name="canonical." + name))
                w = replace(w, tied_to="canonical." + name)
            weights.append(w)
        packs.append(replace(pack, weights=tuple(weights)))
    aliased = replace(spec, weight_packs=tuple(packs))

    def run(model, opt):
        cfg = TrainingConfig(batch_size=2, seq_len=16, opt=OptimizerSpec(kind=opt))
        row = simulate_training(model, "tpu_v6e_1", cfg, sharding=ShardingPlan(ep=2))
        return row.weight_bytes, row.grad_bytes, row.comm_total_ms

    baseline = run(spec, "four_clock")
    assert run(aliased, "four_clock") == baseline
    adam = run(spec, "adamw")
    assert run(aliased, "adamw") == adam
    # AdamW replicates expert banks. Routed splits them across two ranks.
    assert (adam[1], baseline[1]) == (5_849_344, 3_490_048)
    assert adam[0] - baseline[0] == (adam[1] - baseline[1]) // 2
    assert adam[2] > baseline[2]


@pytest.mark.parametrize("axis", ["dp", "fsdp", "cp", "tp", "ep", "pp"])
def test_sim_standalone_remat_validates_mesh(axis):
    from selkie import ShardingPlan, build_training_graph, llama3_8b, solve_remat

    graph = build_training_graph(llama3_8b(layers=1), batch_size=2, seq_len=8)
    solve_remat(graph, "tpu_v6e_1", sharding=ShardingPlan(dp=2), policy="none")
    with pytest.raises(ValueError):
        solve_remat(graph, "tpu_v6e_1", sharding=ShardingPlan(**{axis: 3}), policy="none")


def test_sim_auto_search_retains_only_quadratic_candidate_metadata():
    from selkie import build_training_graph, llama3_8b
    from selkie.lower.checkpointing import _edges, _tape
    from selkie.train_sim import _Ref

    def retained_entries(layers):
        graph = build_training_graph(llama3_8b(layers=layers), seq_len=8)
        tape = _tape(_Ref(graph))
        edges = _edges(tape, "auto")
        return sum(1 + len(getattr(e, "replay", ())) + len(getattr(e, "dropped", ()))
                   for i in tape.trunk[:-1] for e in edges[i] if e.stop in tape.trunk)

    small, large = retained_entries(6), retained_entries(24)
    assert 0 < small < large <= 20 * small


def test_sim_auto_search_visits_each_operation_once_per_start():
    from selkie import build_training_graph, llama3_8b
    from selkie.lower.checkpointing import _edges, _region, _Tape

    class Operations(tuple):
        reads = 0

        def __getitem__(self, index):
            self.reads += 1
            return super().__getitem__(index)

    graph = build_training_graph(llama3_8b(layers=24), seq_len=8)
    tape = _Tape(graph, 1, 1)
    tape.ops = Operations(tape.ops)
    edges = _edges(tape, "auto")
    # Summaries can extend a cut without rescanning the whole preceding prefix.
    assert tape.ops.reads < 8 * len(tape.ops) * len(tape.trunk)
    replay = {}
    for i in reversed(range(len(tape.ops))):
        for edge in edges[i][1:]:
            indices = replay.setdefault(edge.stop, set())
            indices.update(edge.replay)
            exact = _region(tape, i, edge.stop, None)
            assert (edge.peak, edge.freed, indices) == (exact.peak, exact.freed, set(exact.replay))


# Hardware planning, activation lifetimes and deployment policies.
def _hw_profile():
    from selkie.target import REFERENCE_TARGET_PROFILES
    return REFERENCE_TARGET_PROFILES["m5_ultra_80c"]


def test_hw_alias_group_hazards():
    from selkie.ir import ModelSpec, OpNode, StateSlot
    from selkie.lower.hw_solver import extract_hetero_ops
    from selkie.ops import OpKind

    slots = tuple(StateSlot(k, (1,), "bf16", "kv_linear", "episode", "append", "cache")
                  for k in ("a", "b"))
    ops = tuple(OpNode(f"use{i}", OpKind.ElementwiseAct, (), (), state_reads=reads,
                       state_writes=writes) for i, (reads, writes) in enumerate((
                           ((), ("a",)), (("b",), ()), ((), ("a", "b")), (("a",), ()))))
    model = ModelSpec("alias", 32, 16, 1, 16, 1, (), slots, ops, (), ())
    distinct = replace(model, state_slots=tuple(replace(s, alias_group="") for s in slots))
    assert extract_hetero_ops(distinct)[1].preds == ()
    assert [o.preds for o in extract_hetero_ops(model)] == [(), (0,), (0, 1), (2,)]


def test_hw_int8_dot_bound_includes_negative_endpoint_and_split_join():
    from selkie.lower.hw_solver import WorkloadQuery, solve_hardware_plan, check_hardware_guardrails

    hw = _hw_profile().hw
    q = WorkloadQuery(K=131008, N=64, allowed_dtypes=("s8",), split_k_candidates=(2,))
    safe = solve_hardware_plan(hw, q)
    assert all(dict(safe.guardrails).values())
    unsafe = replace(q, K=131072)
    assert unsafe.K * (-128)**2 == 2**31
    assert not all(dict(check_hardware_guardrails(hw, safe, unsafe)).values())
    with pytest.raises(ValueError):
        solve_hardware_plan(hw, unsafe)


@pytest.mark.parametrize("change", (dict(allowed_dtypes=("bf16",)), dict(min_acc_bits=64)))
def test_hw_precision_rechecked_after_query_edit(change):
    from selkie.lower.hw_solver import WorkloadQuery, check_hardware_guardrails, solve_hardware_plan

    hw = _hw_profile().hw
    q = WorkloadQuery(allowed_dtypes=("s8",))
    plan = solve_hardware_plan(hw, q)
    assert not dict(check_hardware_guardrails(hw, plan, replace(q, **change)))["G6_NO_EMULATED_CLIFF"]


def test_hw_core_thread_limit():
    from selkie.lower.hw_solver import WorkloadQuery, check_hardware_guardrails, solve_hardware_plan

    hw = _hw_profile().hw
    q = WorkloadQuery(allowed_dtypes=("s8",))
    excessive = solve_hardware_plan(hw, q)
    assert excessive.simdgroups > 2
    tiny = replace(hw, execution=replace(hw.execution, max_threads_per_core=2*hw.execution.warp_size))
    assert not dict(check_hardware_guardrails(tiny, excessive, q))["G4_THREADS_CAP"]
    assert solve_hardware_plan(tiny, q).simdgroups == 2


def test_hw_batch_scratch_counts_all_streams():
    from selkie import llama3_8b
    from selkie.lower.sku_planner import plan_model_on_sku

    def plan(b):
        return plan_model_on_sku(_hw_profile(), llama3_8b(layers=1, max_batch=b), m=1)

    assert plan(3).scratch_bytes == 3 * plan(1).scratch_bytes


@pytest.mark.parametrize("planner", ("sku", "fusion"))
def test_hw_nvfp4_expert_gains(planner):
    from selkie.ir import WeightSpec
    from selkie.lower.sku_planner import _packed_bytes
    from selkie.lower.fusion import _weight_nbytes

    calc = _packed_bytes if planner == "sku" else _weight_nbytes
    weight = WeightSpec("down", (3, 8, 32), "nvfp4", 16)
    assert calc(replace(weight, codec="mxfp8", group_size=32)) == 3 * 8 * 33
    assert calc(replace(weight, repack_role="moe_nvfp4_down")) == 3 * (8 * (16 + 2) + 4)
    assert calc(weight) == 3 * 8 * (16 + 2)
    assert calc(replace(weight, shape=(8, 32))) == 8 * (16 + 2)


def test_hw_repeated_projection_work():
    from selkie import qwen4_mtp
    from selkie.lower.hw_solver import extract_hetero_ops

    model = qwen4_mtp()
    ops = {o.op_id: o for o in extract_hetero_ops(model, m=2)}
    h, e = ops["fc_hidden"], ops["fc_embedding"]
    assert h.weight_bytes_native == e.weight_bytes_native
    assert h.M * h.N * h.K == 4 * e.M * e.N * e.K


def test_hw_empty_launch_map():
    from selkie.ir import ModelSpec
    from selkie.verifier import verify_model_spec
    from selkie.lower.physical_ir import verify_launch_policies, LaunchPolicy

    empty = ModelSpec("empty", 32, 16, 1, 16, 1, (), (), (), (), ())
    verify_model_spec(empty)
    with pytest.raises(ValueError):
        verify_launch_policies(empty, {"spurious": LaunchPolicy()}, has_pdl=False)
    verify_launch_policies(empty, {}, has_pdl=False)


def _hw_fan_in(width):
    from selkie.sim import HeteroOp

    leaves = tuple(HeteroOp(f"branch{i}", "Linear", "dense", 1, 32, 32, "bf16", 2048, 64, 64)
                   for i in range(width))
    return (*leaves, replace(leaves[0], op_id="join", preds=tuple(range(width))))


def test_hw_liveness_linear_storage(monkeypatch):
    from selkie.lower import hw_solver

    ops = _hw_fan_in(256)
    copies = 0

    def count_sorted(items):
        nonlocal copies
        result = sorted(items)
        copies += len(result)
        return result

    monkeypatch.setattr(hw_solver, "sorted", count_sorted, raising=False)
    _, peak = hw_solver._liveness(ops)
    assert peak == 64 * len(ops)
    assert copies <= 2 * len(ops)


def test_hw_wide_partition_bounds_branch_assignments(monkeypatch):
    from selkie.lower import hw_solver
    from selkie.sim import HeteroRegion
    from selkie.target import load_hardware_profile

    hw = load_hardware_profile().knowledge
    ops = _hw_fan_in(12)
    choices = [[HeteroRegion(0, e, (i,), mode, estimated_us=1 + e)
                for e, mode in enumerate(("host", "chain"))] for i in range(len(ops))]
    live, _ = hw_solver._liveness(ops)
    count = 0
    original = hw_solver._incoming_for_src

    def counted(*args):
        nonlocal count
        count += 1
        return original(*args)

    monkeypatch.setattr(hw_solver, "_incoming_for_src", counted)
    regions, cuts, cost = hw_solver._partition(ops, choices, hw.engines, live, hw.fabric, {})
    assert len(regions) == len(ops) and not cuts and cost == len(ops)
    assert count <= 512 * len(ops)


def test_hw_fanout_groups_by_signature_once(monkeypatch):
    from selkie import llama3_8b
    from selkie.lower import fusion

    model = llama3_8b(layers=1)
    proj = model.visits[0].ops[1]
    nodes = tuple(replace(proj, op_id=f"proj{i}", inputs=("embedding",),
                          outputs=(replace(proj.outputs[0], name=f"proj{i}"),),
                          attrs=tuple((k, float(i % 32) if k == "softcap" else v)
                                      for k, v in proj.attrs)) for i in range(64))
    model = replace(model, visits=(), state_slots=(), commit_bindings=(), post_ops=(),
                    pre_ops=model.pre_ops + nodes)
    original = fusion._Match.projection
    calls = 0

    def counted(self, node):
        nonlocal calls
        calls += 1
        return original(self, node)

    monkeypatch.setattr(fusion._Match, "projection", counted)
    graph = fusion.fuse_model(model, enabled_rules=("fanout_linear",))
    assert [op.member_indices for op in graph.ops[1:]] == [(i, i + 32) for i in range(1, 33)]
    assert calls <= 4 * len(nodes)


def test_hw_stagger_peak_across_phase_boundary():
    from selkie.ir import OpNode, TensorSpec, ModelSpec
    from selkie.ops import OpKind
    from selkie.lower.stagger import _per_row_live
    from types import SimpleNamespace

    class Visits(list):
        reads = 0

        def __getitem__(self, key):
            self.reads += 1
            return super().__getitem__(key)

    model = ModelSpec("chain", 32, 16, 2, 16, 1, (), (), (), (), ())
    ops = Visits(OpNode(f"op{i}", OpKind.ElementwiseAct, (f"t{i-1}", "t0") if i else (),
                        (TensorSpec(f"t{i}", "bf16", (2, 1, 16)),)) for i in range(64))
    assert _per_row_live(SimpleNamespace(ops=ops), 32, 64, model) == 3 * 32 + 8 * 16
    assert ops.reads <= 3 * len(ops)


def test_hw_launch_edges_indexed_by_consumer(monkeypatch):
    from selkie import llama3_8b
    from selkie.dsl import SyncContract, DeploymentOverlay
    from selkie.lower.physical_ir import launch_policies

    m = llama3_8b(layers=4)
    nodes = [o.op_id for o in m.ops]
    edges = tuple(SyncContract(f"edge{i}", "barrier_device", (src,), (dst,))
                  for i, (src, dst) in enumerate(zip(nodes, nodes[1:])))
    overlay = DeploymentOverlay(sync_contracts=edges)
    descriptor = SyncContract.consumers
    reads = 0

    def counted(edge):
        nonlocal reads
        reads += 1
        return descriptor.__get__(edge)

    monkeypatch.setattr(SyncContract, "consumers", property(counted))
    policies = launch_policies(m, overlay)
    assert [policies[k].waits for k in nodes] == [(), *((e,) for e in edges)]
    assert reads <= 3 * len(edges)


# Whole-round admission and launch geometry
def test_cuda_replay_bounded_by_recurrent_journal():
    from selkie.backends.cuda_cute.graph_runner import build_cuda_graph_plan
    from selkie.lower.plan import cuda_launches, lower
    from selkie.models import qwen4_35b_a3b

    physical = lower(qwen4_35b_a3b(layers=1, max_verify_m=4))
    graph = build_cuda_graph_plan(physical, arch="sm80", bucket_m=4)
    assert any("journal" in name for name, _, _ in graph.wipe_spans)
    with pytest.raises(ValueError, match="bucket"):
        cuda_launches(physical, "sm80", 8, 16)
    with pytest.raises(ValueError, match="bucket"):
        build_cuda_graph_plan(physical, arch="sm80", bucket_m=8)


def test_counter_base_word_alias():
    from selkie._schedule import Schedule
    from selkie.contracts import StructuralCertificate, VerificationError
    from selkie.ir import CheckedPlan, KernelSpec, LastTileWins, TensorSpec, kernel_recipe
    from selkie.lower.counters import BACKING_WORDS
    from selkie.lower.regions import lower_region
    from selkie.regions import RegionOpSpec, RegionSpec, View

    args = (TensorSpec("slab", "uint32", (BACKING_WORDS,)), TensorSpec("base_word", "uint32", (1,)))
    spec = KernelSpec("split", None, args, (), ltw=LastTileWins(1, 2))
    kernel = kernel_recipe(spec, Schedule(split_k=2, sync_mode="ltw_slab"),
                           grid=(1, 1, 1), sram={}, body=())
    plan = CheckedPlan(kernel, kernel.grid, (128, 1, 1), args, (), {}, (),
                       StructuralCertificate(kernel.contract, ()))

    def region(second):
        a = RegionOpSpec("left", (("base_word", View("a", 0, 4, alias_group="bases")),))
        b = RegionOpSpec("right", (("base_word", second),))
        return lower_region(RegionSpec((a, b)), (plan, plan))

    base = View("b", 4, 4, alias_group="bases")
    assert region(base).epochs == (("left", "right"),)
    with pytest.raises(VerificationError, match="base_word"):
        region(replace(base, offset=0))


def test_counter_serial_reuse_needs_zero_fill():
    from selkie.contracts import VerificationError
    from selkie.tests.test_execution_plan import (
        ATOMIC, SLAB, BufferBinding, FillNode, _build, _epoch, _launch,
    )

    clear = _epoch(0, FillNode("clear", SLAB, 0, 256))
    first = _epoch(1, _launch("wide", BufferBinding(0, SLAB, 0, ATOMIC, 256)))
    second = _epoch(3, _launch("tail", BufferBinding(0, SLAB, 128, ATOMIC)))
    reset = _epoch(2, FillNode("reset", SLAB, 128, 128))
    _build(clear, first, reset, second, slab=True)
    for middle in ((), (_epoch(2, FillNode("wrong_line", SLAB, 0, 128)),),
                   (_epoch(2, FillNode("short", SLAB, 128, 64)),)):
        with pytest.raises(VerificationError, match="counter"):
            _build(clear, first, *middle, second, slab=True)


def test_concurrent_writes_check_target_line_size():
    from selkie.contracts import VerificationError
    from selkie.lower.execution_plan import verify_execution_plan
    from selkie.tests.test_execution_plan import TEMP, WRITE, BufferBinding, _build, _epoch, _launch

    pair = _epoch(0, _launch("lo", BufferBinding(0, TEMP, 0, WRITE, 4)),
                  _launch("hi", BufferBinding(0, TEMP, 124, WRITE, 4)))
    plan = _build(pair, cache_line_bytes=64)
    verify_execution_plan(plan, cache_line_bytes=64)
    with pytest.raises(VerificationError, match="cache line"):
        _build(pair, cache_line_bytes=128)
    with pytest.raises(VerificationError, match="cache line"):
        verify_execution_plan(plan, cache_line_bytes=128)


def test_disjoint_hazard_query_comparisons():
    from selkie.lower.execution_plan import BufferEffects

    class Endpoint(int):
        comparisons = 0

        def __lt__(self, other):
            Endpoint.comparisons += 1
            return super().__lt__(other)

    prior, current = BufferEffects(), BufferEffects()
    n = 256
    prior.writes[0] = [(Endpoint(i), Endpoint(i + 2)) for i in range(0, n * 4, 4)]
    current.reads[0] = [(Endpoint(i + 2), Endpoint(i + 4)) for i in reversed(range(0, n * 4, 4))]
    assert current.hazards(prior) == (set(), set())
    assert Endpoint.comparisons < 32 * n
    prior.writes[0].append((3, 9))
    assert current.hazards(prior) == ({0}, set())


def test_cuda_dense_output_memory_admission():
    from selkie.contracts import VerificationError
    from selkie.dsl import DeploymentOverlay
    from selkie.hw_knowledge import reference_hw_knowledge
    from selkie.lower.dsl import lower_overlay_to_target
    from selkie.lower.counters import BACKING_WORDS
    from selkie.model_sim import weight_pack_bytes
    from selkie.models import llama3_8b
    from selkie.tests.test_dsl_refinements import _memory_limit

    model = llama3_8b(layers=1, max_verify_m=4, max_len=64)
    hw = reference_hw_knowledge("h100_sm90")
    # Even just the FP32 dense vocabulary result exceeds this budget.
    minimum = (weight_pack_bytes(model)[0] + sum(s.nbytes for s in model.state_slots)
               + BACKING_WORDS * 4 + 256 + 4 * model.vocab * model.max_verify_m)
    lower_overlay_to_target(model, DeploymentOverlay(), hw, ctx=16)
    with pytest.raises(VerificationError, match="memory"):
        lower_overlay_to_target(model, DeploymentOverlay(), _memory_limit(hw, minimum - 1), ctx=16)


def test_cuda_implicit_multiple_streams():
    from selkie.contracts import VerificationError
    from selkie.dsl import BatchTopology, DeploymentOverlay
    from selkie.lower.dsl import lower_overlay_to_target
    from selkie.models import sparse_decoder

    model = sparse_decoder(tiny=True, max_batch=2, max_verify_m=4)
    single = DeploymentOverlay(batch=BatchTopology(1, 4))
    lower_overlay_to_target(model, single, "h100_sm90", ctx=16)
    with pytest.raises(VerificationError, match="single-stream"):
        lower_overlay_to_target(model, DeploymentOverlay(), "h100_sm90", ctx=16)


def _tpu_draft(length=4096):
    from selkie.lower.tpu_plan import lower_tpu_execution_plan
    from selkie.models import Qwen4Config, qwen4_mtp
    from selkie.target import TPU_HARDWARE_PROFILES

    draft = qwen4_mtp(Qwen4Config.tiny(max_len=length, max_batch=3, budget=2048))
    return lower_tpu_execution_plan(draft, TPU_HARDWARE_PROFILES["tpu_v6e_1"])


def test_tpu_sparse_gather_scratch():
    rows, kv, hd = 3 * 4, 2, 16
    packed = rows * 2 * (2048 + 4) * kv * hd * 2
    assert _tpu_draft(2048).scratch_bytes < packed
    assert _tpu_draft(2049).scratch_bytes >= packed
    assert _tpu_draft().scratch_bytes >= packed


def test_tpu_shared_hidden_projection():
    plan = _tpu_draft()
    launch, stage = next((l, s) for l, s in zip(plan.launches, plan.stages) if "fc_hidden" in l.op_ids)
    assert (stage.logical_m, stage.logical_n, stage.logical_k) == (3 * 4 * 4, 64, 64)
    assert launch.grid[0] * stage.tile_m >= stage.logical_m


def test_tpu_skewed_moe_row_tiles():
    plan = _tpu_draft()
    launch = next(l for l in plan.launches if l.family == "ragged_gmm_moe")
    # Two unique experts per row. Four nonempty experts can require six tiles.
    counts = (12, 10, 1, 1)
    assert sum(counts) == 3 * 4 * 2
    assert launch.grid[0] >= sum((count + 7) // 8 for count in counts)
