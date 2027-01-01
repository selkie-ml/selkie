"""CPU checks for protected training replay and exact offline checkpointing."""
from dataclasses import replace
import json

import numpy as np
import pytest

from selkie import autodiff as ad
from selkie.contracts import VerificationError
from selkie.dsl import ObservableContract
from selkie.ir import TensorSpec
from selkie.lower import checkpointing as cp
from selkie.lower.causal_slice import specialize_training_causal_slice
from selkie.lower.revolve import (build_revolve_schedule, prove_kv_identity_op,
                                  require_kv_identity_proof, revolve_binomial_advances,
                                  revolve_min_advances, select_revolve_slots, verify_revolve_trace)
from selkie.models import llama3_8b, training_decoder
from selkie.models.qwen4 import Qwen4Config, qwen4_35b_a3b
from selkie.ops import OpKind
from selkie.train_sim import TrainingConfig, simulate_training


TARGET = "tpu_v6e_1"


def _routed(layers):
    config = Qwen4Config.tiny(d_model=128, layers=layers, experts=8, top_k=2,
                              expert_dim=128, max_batch=2, max_len=64)
    return ad.build_training_graph(qwen4_35b_a3b(config), batch_size=2, seq_len=64)


def _floor(graph):
    return cp._bounds(cp._Tape(graph, 1, 1), "auto")[0][0]


def test_router_ties_survive_every_policy():
    graph = _routed(4)
    routers = [op for op in graph.forward_ops if op.op is OpKind.TopKRouter]
    assert len(routers) == 4
    # BF16 makes positions 1 and 2 equal, flipping the second selected expert.
    scores = np.broadcast_to([2., 1., 1.0001, 0., 0., 0., 0., 0.], (2, 64, 8))
    attrs = routers[0].attrs
    ids = ad.kernel_numpy(OpKind.TopKRouter, (scores,), attrs=attrs)[0].data
    rounded = ad.kernel_numpy(OpKind.TopKRouter, (ad._bf16_round_f32(scores),), attrs=attrs)[0].data
    assert np.count_nonzero(ids != rounded) == 128
    floor = _floor(graph)
    peak = cp.analyze_liveness(graph).peak_act_bytes
    budgets = (1, floor // 2, floor - 1, floor, floor + 1, (floor + peak) // 2, peak - 1, peak)
    protected = set(ad.default_protected_remat_ops(graph))
    assert {op.op_id for op in graph.forward_ops if op.state_writes or op.op in (
        OpKind.TopKRouter, OpKind.GatedDeltaNet, OpKind.EmbeddingLookup,
        ad.TrainingOp.FusedLinearCrossEntropy)} <= protected
    for policy in ("none", "per_layer", "selective_attn", "selective_moe", "selective", "auto"):
        for budget in budgets:
            plan = cp.solve_remat(graph, TARGET, policy=policy, act_budget_bytes=budget)
            ad.build_protected_remat_plan(graph, plan)
            replay = set(plan.recompute_op_ids)
            for action in plan.revolve_actions:
                replay.update(action.turn_recompute_ops)
            assert replay.isdisjoint(protected)
            frozen = {op.outputs[0].name: ids.copy() for op in routers
                      if op.outputs[0].name in plan.checkpoint_tensors}
            for op in routers:
                assert all(t.name in plan.checkpoint_tensors for t in op.outputs)
                backward = rounded if op.op_id in replay else frozen[op.outputs[0].name]
                assert np.count_nonzero(backward != ids) == 0


def test_trunk_replay_pins_routing_and_recurrent_state():
    graph = _routed(8)
    # Top-2 reconstruction removes one 131,072-byte pair from the active turn.
    assert _floor(graph) == 1_993_728
    one = cp.solve_remat(graph, TARGET, act_budget_bytes=1_946_112)
    assert one.peak_act_bytes == 1_946_112 and dict(one.segments)["revolve_slots"] == 1
    assert dict(one.segments)["fits"]
    assert not dict(cp.solve_remat(graph, TARGET, act_budget_bytes=1_946_111).segments)["fits"]
    graph = _routed(12)
    plan = cp.solve_remat(graph, TARGET, act_budget_bytes=_floor(graph) - 1)
    assert plan.revolve_actions
    protected = ad.build_protected_remat_plan(graph, plan)
    assert plan.extra_flops == ad.analytical_training_flops(graph, plan)["remat_matmul_flops"]
    for op in graph.forward_ops:
        if op.op in (OpKind.TopKRouter, OpKind.GatedDeltaNet):
            assert op.op_id in protected.protected_op_ids
            assert all(t.name in plan.checkpoint_tensors for t in op.outputs)
    for action in plan.revolve_actions:
        assert set(protected.protected_op_ids).isdisjoint(action.turn_recompute_ops)


@pytest.fixture(scope="module")
def dense():
    return ad.build_training_graph(training_decoder(d_model=768, loop_passes=12),
                                   batch_size=4, seq_len=2048)


def test_regenerated_stats_and_typed_residuals(dense):
    ad.verify_training_graph(dense)
    private = ad._internal_residual_map(dense)
    live = cp.analyze_liveness(dense)
    assert live.peak_act_bytes == 2_861_039_616  # Previously 4,227,858,432 bytes.
    assert all("inv_rms" not in x and not x.endswith(".swiglu") for x in private.values())
    assert not any(name.startswith("internal.") and name.endswith(".swiglu")
                   for name, _, _ in live.intervals)
    for b in dense.backward_ops:
        if b.op is OpKind.RMSNorm:
            assert not b.saved_residuals and all("inv_rms" not in name for name in b.saved)
        if b.op is OpKind.PositionalEncode:
            assert b.saved == ()
        if b.op is OpKind.GQAAttention:
            assert b.saved_residuals == (TensorSpec(f"internal.{b.fwd_op_id}.lse", "f32", (4, 2048, 12)),)
    ce = dense.backward_ops[0]
    assert ce.saved_residuals == (TensorSpec("internal.loss.ce_lse", "f32", (4, 2048)),)
    with pytest.raises(VerificationError, match="reverse dominance"):
        ad.verify_training_graph(replace(dense, backward_ops=(replace(ce, saved_residuals=()),
                                                             *dense.backward_ops[1:])))
    moe = next(b for b in _routed(4).backward_ops if b.op is OpKind.GroupedMoE)
    assert moe.saved_residuals == (TensorSpec(f"internal.{moe.fwd_op_id}.moe_gu", "bf16", (2, 64, 2, 256)),)
    rope = next(o for o in dense.forward_ops if o.op is OpKind.PositionalEncode)
    tape = tuple(replace(o, attrs=(("mode", "rel_proj"),)) if o is rope else o for o in dense.forward_ops)
    backward, _, _ = ad._reverse_tape(tape, ad._weight_roots(dense.spec))
    assert next(b.saved for b in backward if b.fwd_op_id == rope.op_id) == rope.inputs[:1]


@pytest.mark.parametrize("n", (4, 8, 12, 32))
@pytest.mark.parametrize("c", range(1, 9))
def test_optimal_traces(n, c):
    actions = build_revolve_schedule(n, c)
    report = verify_revolve_trace(actions, n, c, boundary_bytes=10, turn_workspace_bytes=50)
    assert report.advances == revolve_min_advances(n, c) == revolve_binomial_advances(n, c)
    assert actions[-1] == ad.RevolveAction("drop_slot", 0, 0, slot_idx=0)
    assert [a.visit_start for a in actions if a.kind == "turn"] == list(reversed(range(n)))
    slots = set()
    for action in actions:
        if action.kind == "save_slot":
            slots.add(action.slot_idx)
        elif action.kind == "drop_slot":
            slots.remove(action.slot_idx)
        assert len(slots) <= c
    assert not slots and report.live_at_exit == ()
    assert report.modeled_reservation_bytes == 50 + min(c, n - 1) * 10


def test_distinct_first_fit_orders_and_slot_capacity():
    report = verify_revolve_trace(build_revolve_schedule(4, 2), 4, 2, boundary_bytes=2,
                                  turn_workspace_bytes=42, visit_intervals=((0, 0, 10), (0, 3, 3), (2, 3, 13)))
    assert report.modeled_reservation_bytes == 42
    assert report.logical_peak_size_desc_bytes == 20
    assert report.logical_peak_birth_order_bytes == 28
    assert [select_revolve_slots(b, 2, 42, 3) for b in (41, 42, 43, 44, 46, 99)] == [0, 1, 1, 2, 3, 3]
    assert select_revolve_slots(42, 0, 42, 4) == 4
    with pytest.raises(VerificationError, match="optimal"):
        verify_revolve_trace(build_revolve_schedule(4, 1), 4, 2)


@pytest.fixture(scope="module")
def four_slots(dense):
    return cp.solve_remat(dense, TARGET, act_budget_bytes=342_228_992 + 4 * 12_582_912)


def test_below_native_floor(dense, four_slots):
    floor = _floor(dense)
    assert floor == 452_984_832
    native = cp.solve_remat(dense, TARGET, act_budget_bytes=floor)
    assert native.peak_act_bytes == floor and not native.revolve_actions
    ad.build_protected_remat_plan(dense, native)
    meta = dict(four_slots.segments)
    assert meta["fits"] and meta["tier"] == "revolve" and meta["ranges"] == ()
    assert meta["revolve_slots"] == 4 and meta["revolve_advances"] == 18
    assert four_slots.extra_flops == 2_928_320_446_464 and four_slots.extra_ms > 0
    assert four_slots.extra_flops == ad.analytical_training_flops(dense, four_slots)["remat_matmul_flops"]
    assert four_slots.peak_act_bytes == meta["modeled_reservation_bytes"] == 392_560_640 < floor
    assert four_slots.peak_act_bytes <= four_slots.act_budget_bytes
    assert meta["logical_peak_size_desc_bytes"] == 392_560_640
    assert meta["logical_peak_birth_order_bytes"] == 427_819_008
    assert "embedding" in four_slots.checkpoint_tensors
    ad.build_protected_remat_plan(dense, four_slots)
    smaller = cp.solve_remat(dense, TARGET, act_budget_bytes=379_977_728)
    assert dict(smaller.segments)["revolve_slots"] == 3
    one = cp.solve_remat(dense, TARGET, act_budget_bytes=354_811_904)
    assert dict(one.segments)["revolve_slots"] == 1
    assert four_slots.saved_act_bytes == one.saved_act_bytes + 3 * 12_582_912
    impossible = cp.solve_remat(dense, TARGET, act_budget_bytes=354_811_903)
    assert not dict(impossible.segments)["fits"] and not impossible.revolve_actions


def test_pipeline_retains_restart_stack():
    spec = llama3_8b(layers=12, d_model=128, n_heads=2, kv_heads=1, head_dim=64,
                     ffn_dim=512, vocab=256)
    graph = ad.build_training_graph(spec, seq_len=64)
    shard = ad.ShardingPlan(pp=2)
    plan = cp.solve_remat(graph, TARGET, sharding=shard, act_budget_bytes=295_167)
    assert dict(plan.segments)["revolve_slots"] == 7
    assert plan.saved_act_bytes == 16_512 + 6 * 8192
    cfg = TrainingConfig(batch_size=2, micro_batches=2, seq_len=64)
    report = simulate_training(spec, TARGET, cfg, remat=plan, sharding=shard)
    assert report.act_peak_bytes == plan.peak_act_bytes + plan.saved_act_bytes


def test_replay_pricing_and_json(dense, four_slots):
    cfg = TrainingConfig(batch_size=8, micro_batches=2, seq_len=2048)
    for plan in (four_slots, cp.solve_remat(dense, TARGET, policy="per_layer")):
        report = simulate_training(dense.spec, TARGET, cfg, remat=plan)
        assert report.remat_flops == 2 * plan.extra_flops > 0
        assert report.remat_ms == pytest.approx(2 * plan.extra_ms)
        assert report.remat_flops == 2 * ad.analytical_training_flops(dense, plan)["remat_matmul_flops"]
        data = json.loads(json.dumps(report.to_dict(), allow_nan=False))
        proofs = dict(data["remat_plan"]["segments"])["kv_identity_proofs"]
        assert proofs[0]["op"]["op"] == "KVQuantCommit"
        assert dict(plan.segments)["kv_identity_proofs"][0].op.op is OpKind.KVQuantCommit
        assert not set(ad._replay_op_ids(dense, plan)).intersection(p["op_id"] for p in proofs)


def test_revolve_bindings_use_turn_producers(dense, four_slots):
    from selkie.lower.backward_plan import (BackwardPlan, CheckpointPoolSpec, CheckpointSlotSpec,
                                            FusedSwiGLUBwd, verify_backward_bindings)

    ce, = dense.backward_ops[0].saved_residuals
    slot = CheckpointSlotSpec(0, ce.name, 4 * dense.batch_size * dense.seq_len, dtype=ce.dtype,
                              shape=ce.shape, last_consumer_step=len(dense.forward_ops))
    plan = BackwardPlan("trunk", CheckpointPoolSpec((slot,)), (FusedSwiGLUBwd,),
                        epilogue_op_ids=("bwd.l5.swiglu",))
    verify_backward_bindings(dense, four_slots, plan)
    with pytest.raises(VerificationError, match="missing checkpoint slot"):
        verify_backward_bindings(dense, four_slots, replace(plan, pool=CheckpointPoolSpec(())))


def test_emitters_reject_revolve(dense, four_slots):
    from selkie.backends.cuda_cute.train_emit import emit_cuda_training_plan
    from selkie.backends.metal4.train_emit import emit_metal4_training_tape
    from selkie.backends.tpu_pallas.train_emit import emit_jax_training_module

    with pytest.raises(ValueError, match="Revolve"):
        emit_jax_training_module(dense, four_slots, ad.ShardingPlan())
    with pytest.raises(VerificationError, match="Revolve"):
        emit_cuda_training_plan(dense, four_slots)
    with pytest.raises(VerificationError, match="Revolve"):
        emit_metal4_training_tape(remat=four_slots)
    with pytest.raises(VerificationError, match="Revolve"):
        emit_metal4_training_tape(protected_remat=ad.build_protected_remat_plan(dense, four_slots))


def test_jax_native_ranges_exclude_protected_producers():
    from selkie.backends.tpu_pallas.train_emit import _replay_ranges

    graph = _routed(4)
    plan = cp.solve_remat(graph, TARGET, policy="per_layer")
    ranges, _ = _replay_ranges(graph, plan, plan.sharding)
    included = {op.op_id for i, j in ranges for op in graph.forward_ops[i:j]}
    assert included.issuperset(plan.recompute_op_ids) and included
    assert included.isdisjoint(ad.default_protected_remat_ops(graph))
    delta = next(op for op in graph.forward_ops if op.op is OpKind.GatedDeltaNet)
    with pytest.raises(ValueError, match="protected"):
        _replay_ranges(graph, replace(plan, recompute_op_ids=(delta.op_id,)), plan.sharding)


def test_sharded_reservation_and_pruning(dense, four_slots):
    local = cp.solve_remat(dense, TARGET, act_budget_bytes=four_slots.peak_act_bytes // 2,
                           sharding=ad.ShardingPlan(dp=2))
    assert local.revolve_actions == four_slots.revolve_actions
    assert local.peak_act_bytes * 2 == four_slots.peak_act_bytes
    for mode in ("train_fwd_bwd", "eval_loss_only"):
        contract = ObservableContract(mode, dense.seq_len, streams=dense.batch_size, finite_scope="declared")
        sliced = specialize_training_causal_slice(dense.spec, contract)
        pruned = cp.prune_dead_checkpoint_saves(four_slots, sliced)
        assert not pruned.graph_fingerprint
        if mode == "train_fwd_bwd":
            assert pruned.revolve_actions == four_slots.revolve_actions
        else:
            assert not pruned.revolve_actions and not pruned.checkpoint_tensors


def test_kv_identity_requires_a_matching_witness(dense, four_slots):
    op = next(o for o in dense.forward_ops if o.op is OpKind.KVQuantCommit)
    proof = prove_kv_identity_op(op, dense)
    assert proof is not None
    require_kv_identity_proof((op,), (proof,))
    actions = build_revolve_schedule(4, 2)
    for witnesses in ((), (replace(proof, op_id="other"),), (replace(proof, inputs=proof.inputs[::-1]),)):
        with pytest.raises(VerificationError, match="identity proof"):
            verify_revolve_trace(actions, 4, 2, kv_commit_op_ids=(op.op_id,), kv_identity_proofs=witnesses)
    verify_revolve_trace(actions, 4, 2, kv_commit_op_ids=(op.op_id,), kv_identity_proofs=(proof,))
    for bad in (replace(op, state_writes=("cache",)), replace(op, attrs=(("codec", "int8"),))):
        ops = tuple(bad if o is op else o for o in dense.forward_ops)
        assert prove_kv_identity_op(bad, replace(dense, forward_ops=ops)) is None
        with pytest.raises(VerificationError, match="identity proof"):
            require_kv_identity_proof((bad,), (proof,))
    missing = tuple(row for row in four_slots.segments if row[0] != "kv_identity_proofs")
    with pytest.raises(VerificationError, match="identity proof"):
        ad.build_protected_remat_plan(dense, replace(four_slots, segments=missing))


def test_quantizing_commit_blocks_otherwise_feasible_trunk_replay():
    from selkie.backends.tpu_pallas.train_emit import _replay_ranges

    spec = llama3_8b(layers=8, d_model=128, n_heads=2, kv_heads=1, head_dim=64,
                     ffn_dim=512, vocab=256, kv_codec="fp8")
    graph = ad.build_training_graph(spec, seq_len=64)
    budget = _floor(graph) - 1
    assert cp._visit_storage(cp._Tape(graph, 1, 1), 1)[2] <= budget
    plan = cp.solve_remat(graph, TARGET, act_budget_bytes=budget)
    assert not plan.revolve_actions and not dict(plan.segments)["fits"]
    assert all(op.op_id not in plan.recompute_op_ids for op in graph.forward_ops
               if op.op is OpKind.KVQuantCommit)
    ad.build_protected_remat_plan(graph, plan)
    layer = cp.solve_remat(graph, TARGET, policy="per_layer")
    ranges, _ = _replay_ranges(graph, layer, layer.sharding)
    assert ranges and all(op.op is not OpKind.KVQuantCommit
                          for start, stop in ranges for op in graph.forward_ops[start:stop])


def test_reject_malformed_traces(dense, four_slots):
    protected = ad.build_protected_remat_plan(dense, four_slots)
    actions = four_slots.revolve_actions
    i = next(i for i, a in enumerate(actions) if a.kind == "turn")
    bad_turn = replace(actions[i], turn_recompute_ops=protected.protected_op_ids[:1])
    empty_turn = replace(actions[i], turn_recompute_ops=())
    for trace in (actions[:-1], actions[:i] + actions[i + 1:], actions[:i + 1] + actions[i:],
                  actions[:i] + (empty_turn,) + actions[i + 1:],
                  actions[:i] + (bad_turn,) + actions[i + 1:],
                  actions[:1] + (ad.RevolveAction("restore_slot", 0, 0, 1),) + actions[1:]):
        with pytest.raises(VerificationError):
            ad.verify_protected_remat_plan(dense, replace(protected, remat=replace(four_slots, revolve_actions=trace)))
