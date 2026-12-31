"""Regression tests for Selkie verification, reference execution and cost accounting."""

from dataclasses import replace

import numpy as np
import pytest
from selkie.tests.graphs import stencil_block, routed_block

from selkie import dsl, model_sim, numpy_ref as ref
from selkie.cli import _candidate
from selkie.contracts import OrderPolicy, VerificationError
from selkie.ir import ModelSpec, OpNode, StateSlot, TensorSpec, WeightPack, WeightSpec
from selkie.lower.counters import CounterReservation
from selkie.lower.execution_plan import BufferSlot, ExecutionPlan, StorageClass
from selkie.lower.physical_ir import PhysicalPlan
from selkie.model_sim import arch_laws, simulate_model
from selkie.models import Qwen4Config, shortlist_decoder, sparse_decoder, qwen4_35b_a3b, qwen4_mtp
from selkie.ops import OpKind
from selkie.optimize import _physical_plan_general, _resident_bytes, optimize
from selkie.pack import repack_weights
from selkie.probe import SyntheticProbeDriver
from selkie.regions import View
from selkie.sensitivity import _arch_insights
from selkie.sim import global_flash_splits
from selkie.target import REFERENCE_TARGET_PROFILES, replace_profile_consistent
from selkie.verifier import (verify_static_isolation, verify_execution_plan_static_isolation,
                             verify_model_spec)


# Logical and physical verification


def _verification_model(*ops, weights=()):
    return ModelSpec("check", 16, 4, 2, 8, 2, (WeightPack(0, "head_embed", weights),),
                     (), (), (), ops)


def _verification_norm(name, shape):
    return OpNode(name, OpKind.RMSNorm, ("x",), (TensorSpec(name, "f32", shape),),
                  attrs=(("defer_peak", False), ("dim", shape[-1]), ("eps", 1e-6),
                         ("per_head", False), ("rot128", False)))


def _swap_projection(source, shape):
    return OpNode("project", OpKind.Linear, (source,), (TensorSpec("y", "f32", shape),),
                  ("w",), attrs=(("bias", False), ("codec", "f32"), ("rot128", False),
                                 ("segments", (2,)), ("softcap", 0.)))


@pytest.mark.parametrize("op", [
    _swap_projection("scores", (2, 2)),
    _swap_projection("scores", (2, 2, 2)),
    OpNode("normalize", OpKind.RowReduce, ("scores",), (TensorSpec("y", "f32", (2, 2)),),
           order=OrderPolicy.ORDERED, attrs=(("monoid", "softmax"), ("order", "ordered"))),
])
def test_verify_row_scores_cannot_be_used_as_features(op):
    dot = OpNode("score", OpKind.RowReduce, ("x", "x"), (TensorSpec("scores", "f32", (2, 2)),),
                 order=OrderPolicy.ORDERED, attrs=(("monoid", "dot"), ("order", "ordered")))
    model = _verification_model(dot, op, weights=(WeightSpec("w", (2, 2), "f32"),))
    with pytest.raises(VerificationError):
        verify_static_isolation(model)


def test_verify_linear_preserves_verification_rows():
    model = _verification_model(_verification_norm("features_in", (2, 2, 2)),
                                _swap_projection("features_in", (2, 1, 2)),
                                weights=(WeightSpec("w", (2, 2), "f32"),))
    with pytest.raises(VerificationError):
        verify_model_spec(model)


def test_verify_single_row_dot_still_has_no_feature_axis():
    dot = OpNode("score", OpKind.RowReduce, ("x", "x"), (TensorSpec("scores", "f32", (1, 1)),),
                 order=OrderPolicy.ORDERED, attrs=(("monoid", "dot"), ("order", "ordered")))
    model = _verification_model(dot, _swap_projection("scores", (1, 2)),
                                weights=(WeightSpec("w", (2, 1), "f32"),))
    with pytest.raises(VerificationError):
        verify_model_spec(replace(model, max_batch=1, max_verify_m=1))


@pytest.mark.parametrize("extra", [{}, {"active_M": np.array([2, 2])}])
def test_ref_linear_cannot_swap_verification_rows(extra):
    inputs = {"x": np.array([[1., 9.], [4., 16.]]), **extra}
    with pytest.raises(ValueError):
        ref.eval_op(_swap_projection("x", (2, 2)), inputs, {"w": np.array([[0., 1.], [1., 0.]])})


def _token_model(*, external=False, greedy=False):
    source = "x" if external else "scores"
    ids = TensorSpec("ids", "i32", (1, 1))
    if greedy:
        select = OpNode("select", OpKind.StochasticSelect, (source,), (ids,),
                        attrs=(("mode", "greedy"), ("temperature", 0.), ("top_p", 1.)))
    else:
        select = OpNode("select", OpKind.RowReduce, (source,), (ids,),
                        attrs=(("monoid", "argmax_pair"), ("order", "exact")))
    commit = OpNode("commit", OpKind.TreeVerifyCommit,
                    ("ids", "tokens", "ancestors", "active_M", "position", "ids"),
                    (TensorSpec("out", "i32", (1, 1)),), state_writes=("hist",),
                    attrs=(("coupled", False), ("max_M", 1)))
    slot = StateSlot("hist", (1, 4), "i32", "token_hist", "episode", "append")
    pre = () if external else (_verification_norm("scores", (1, 1, 4)),)
    return ModelSpec("tokens", 3, 4, 1, 4, 1, (), (slot,), pre, (), (select, commit))


@pytest.mark.parametrize("greedy", [False, True])
def test_verify_declared_logits_width(greedy):
    with pytest.raises(VerificationError):
        verify_static_isolation(_token_model(greedy=greedy))


def test_verify_language_head_width_even_without_selection():
    head = WeightSpec("w", (2, 2), "f32", repack_role="lm_head")
    with pytest.raises(VerificationError):
        verify_model_spec(_verification_model(_swap_projection("x", (2, 2, 2)), weights=(head,)))


def test_verify_terminal_logits_width_without_weight_role():
    with pytest.raises(VerificationError):
        verify_model_spec(_verification_model(_verification_norm("logits", (2, 2, 4))))


@pytest.mark.parametrize("scores", [[1., 2., 3., 4.], [4., 3., 2., 1.], [1., 2.]])
def test_ref_external_logits_width_is_checked_before_commit(scores):
    inputs = dict(x=np.array([[scores]]), tokens=np.array([[0]]), ancestors=np.array([-1]),
                  active_M=1, position=0)
    state = {"hist": np.full((1, 4), -1, np.int32)}
    with pytest.raises(ValueError):
        ref.eval_numpy(_token_model(external=True), {}, inputs, state)
    np.testing.assert_array_equal(state["hist"], -1)


def test_ref_commit_rejects_out_of_vocabulary_id_before_any_write():
    ids = np.array([[2, 3]], np.int32)
    slot = StateSlot("hist", (1, 4), "i32", "token_hist", "episode", "append")
    hist = np.full(slot.shape, -1, np.int32)
    args = [ids, np.array([[0, 2]]), np.array([-1, 0]), 2, 0, ids]
    with pytest.raises(ValueError):
        ref._commit(args, ("hist",), {"hist": hist}, {"hist": slot}, {"max_M": 2, "vocab": 3})
    np.testing.assert_array_equal(hist, -1)


def test_ref_commit_uses_model_vocab_for_preselected_ids():
    model = _token_model(external=True)
    select, commit = model.post_ops
    ids = OpNode("forward", OpKind.RegionEpoch, ("x",), select.outputs,
                 attrs=(("disjoint_effects", True), ("mode", "serial")))
    model = replace(model, post_ops=(ids, commit))
    inputs = dict(x=np.array([[2]], np.int32), tokens=np.array([[0]]), ancestors=np.array([-1]),
                  active_M=1, position=0)
    state = {"hist": np.full((1, 4), -1, np.int32)}
    np.testing.assert_array_equal(ref.eval_numpy(model, {}, inputs, state)["out"], [[2]])
    inputs["x"][0, 0] = 3
    with pytest.raises(ValueError, match="invalid token"):
        ref.eval_numpy(model, {}, inputs, state)
    np.testing.assert_array_equal(state["hist"], [[2, -1, -1, -1]])


@pytest.mark.parametrize("kind", [OpKind.RowReduce, OpKind.ElementwiseAct])
@pytest.mark.parametrize("right,output", [
    ((2, 2, 4), (2, 1, 8)),  # same element count as the inputs, different row boundaries
    ((2, 1, 4), (2, 2, 4)),
    ((1, 2, 4), (2, 2, 4)),
])
def test_verify_no_cross_row_broadcast_or_reshape(kind, right, output):
    attrs = ((("monoid", "dot"), ("order", "ordered")) if kind is OpKind.RowReduce else
             (("gate_cap", 0.), ("op", "mul"), ("up_cap", 0.)))
    op = OpNode("combine", kind, ("a", "b"), (TensorSpec("y", "f32", output),),
                order=OrderPolicy.ORDERED, attrs=attrs)
    with pytest.raises(VerificationError):
        verify_model_spec(_verification_model(_verification_norm("a", (2, 2, 4)),
                                             _verification_norm("b", right), op))


def test_verify_commit_requires_selected_ssa():
    model = shortlist_decoder(tiny=True)
    commit = model.post_ops[-1]
    changed = replace(commit, inputs=("path", *commit.inputs[1:]))
    with pytest.raises(VerificationError):
        verify_model_spec(replace(model, post_ops=(*model.post_ops[:-1], changed)))


@pytest.mark.parametrize("failure", ["uncommitted", "temporary", "too_short", "no_window"])
def test_verify_attention_history(failure):
    model = shortlist_decoder(tiny=True, max_len=32)
    visit, *rest = model.visits
    slot, *slots = model.state_slots
    assert slot.kind == "kv_ring"
    if failure in ("uncommitted", "temporary"):
        if failure == "temporary":
            slot = replace(slot, lifetime="round_temp", commit_rule="clear_each_round")
        model = replace(model, post_ops=model.post_ops[:-1])
    else:
        cap = 31 if failure == "no_window" else 16
        slot = replace(slot, shape=(*slot.shape[:2], cap, *slot.shape[3:]))

        def change(op):
            attrs = dict(op.attrs)
            if op.op is OpKind.KVQuantCommit:
                attrs["ring_cap"] = cap
            if op.op is OpKind.GQAAttention and failure == "no_window":
                attrs["window"] = 0
            return replace(op, attrs=tuple(sorted(attrs.items())))

        visit = replace(visit, ops=tuple(map(change, visit.ops)))
    with pytest.raises(VerificationError):
        verify_model_spec(replace(model, visits=(visit, *rest), state_slots=(slot, *slots)))


@pytest.mark.parametrize("change", [{"inputs": ()}, {"weights": ()}, {"outputs": ()},
                                    {"inputs": ("x", "q")}, {"weights": ("w", "w")},
                                    {"codec": "bf16"}, {"scale": "bf16"}])
def test_verify_linear_contract(change):
    w = WeightSpec("w", (4, 64), "q4_g64", 64, change.get("scale", "float16"))
    op = OpNode("project", OpKind.Linear, ("x",), (TensorSpec("y", "f32", (2, 2, 4)),),
                ("w",), attrs=(("bias", False), ("codec", change.get("codec", "q4_g64")),
                              ("rot128", False), ("segments", (4,)), ("softcap", 0.)))
    op = replace(op, **{k: v for k, v in change.items() if k in ("inputs", "outputs", "weights")})
    with pytest.raises(VerificationError):
        verify_model_spec(_verification_model(op, weights=(w,)))


def test_verify_incompatible_nvfp4_tie():
    w = WeightSpec("table", (16, 16), "nvfp4", 16, repack_role="embedding")
    head = replace(w, name="head", tied_to=w.name, repack_role="lm_head")
    with pytest.raises(VerificationError):
        verify_model_spec(_verification_model(weights=(w, head)))


@pytest.mark.parametrize("change", [{"layout": "imaginary"}, {"strides": (4, 4, 1)}])
def test_verify_tensor_layout(change):
    op = _verification_norm("y", (2, 2, 4))
    with pytest.raises(VerificationError):
        verify_model_spec(_verification_model(replace(op, outputs=(replace(op.outputs[0], **change),))))


@pytest.mark.parametrize("dtype,shape", [("unknown", ()), ("bf16", (5,)), ("float32", (2, 2))])
def test_verify_execution_slot_storage(dtype, shape):
    slot = BufferSlot(0, "data", StorageClass.EPISODE_RW, 8, dtype=dtype, shape=shape)
    plan = ExecutionPlan(1, "", None, (slot,), 0, 0, -1, (), (), (0,), ())
    with pytest.raises(VerificationError):
        verify_execution_plan_static_isolation(plan)


def test_verify_counter_reservations_disjoint_per_slab():
    model = _verification_model()
    first = CounterReservation(0, 0, 2)
    other = CounterReservation(1, 32, 1)
    plan = PhysicalPlan(model, (), (), (first, other), ())
    verify_static_isolation(model, plan)
    executable = ExecutionPlan(1, "", plan, (), 0, 0, -1, (), (), (), ())
    verify_execution_plan_static_isolation(executable)
    overlap = replace(plan, counters=(replace(other, slab_id=0), first))
    with pytest.raises(VerificationError):
        verify_execution_plan_static_isolation(replace(executable, physical=overlap))
    with pytest.raises(VerificationError):
        verify_static_isolation(model, overlap)


# Reference execution


@pytest.mark.parametrize("op", ["add", "mul", "swiglu", "dot"])
def test_ref_forbids_row_broadcast(op):
    dot = op == "dot"
    node = OpNode("pair", OpKind.RowReduce if dot else OpKind.ElementwiseAct,
                  ("x", "y"), (TensorSpec("z", "f32", (1, 2) if dot else (1, 2, 2)),),
                  attrs=(("monoid" if dot else "op", op),))
    # NumPy right alignment would put the row axis of y on the feature axis.
    with pytest.raises(ValueError):
        ref.eval_op(node, {"x": np.ones((1, 2, 2)), "y": np.array([[1., np.nan]])})


def test_ref_grouped_dot_preserves_rows():
    x = np.arange(8, dtype=np.float32).reshape(1, 2, 4)

    def dot(shape):
        node = OpNode("dot", OpKind.RowReduce, ("x", "x"), (TensorSpec("z", "f32", shape),),
                      attrs=(("monoid", "dot"),))
        return ref.eval_op(node, {"x": x})["z"]

    expected = np.array([[[1, 13], [41, 85]]]) / np.sqrt(2)
    np.testing.assert_allclose(dot((1, 2, 2)), expected, rtol=1e-5)
    with pytest.raises(ValueError):
        dot((1, 1, 2))


@pytest.mark.parametrize("kind,attrs,shapes", [
    (OpKind.PositionalEncode, {"mode": "rel_proj"}, [(2, 2)]),
    (OpKind.CrossBlockMix, {"mode": "fixed_alpha"}, [(2,)]),
    (OpKind.GatedLowRankMix, {"act": "sigmoid"}, [(1, 2), (2, 1)]),
    (OpKind.RecurrentCell, {"kind": "linear", "state_dim": 2}, [(2, 2), (2, 2)]),
])
def test_ref_packed_bf16(kind, attrs, shapes):
    x = np.ones((1, 1, 2), np.float32)
    weights = {f"w{i}": np.full(shape, .25, np.float32) for i, shape in enumerate(shapes)}
    packed = {name: (w.view(np.uint32) >> 16).astype(np.uint16) for name, w in weights.items()}
    inputs = {"x": x, "other": np.array([0]) if kind is OpKind.PositionalEncode else x}
    reads = ("hidden",) if kind is OpKind.RecurrentCell else ()
    node = OpNode("op", kind, ("x",) if reads else tuple(inputs), (TensorSpec("y", "f32", x.shape),),
                  tuple(weights), reads, attrs=tuple(attrs.items()))
    state = {"hidden": x[:, 0]}
    np.testing.assert_allclose(ref.eval_op(node, inputs, packed, state)["y"],
                               ref.eval_op(node, inputs, weights, state)["y"], rtol=1e-5)


def _ref_draw(logits, u, p, **extra):
    node = OpNode("sample", OpKind.StochasticSelect, ("x", "rng"),
                  (TensorSpec("ids", "i32", logits.shape[:2]),),
                  attrs=(("mode", "top_p"), ("temperature", 1.), ("top_p", p)))
    return ref.eval_op(node, dict(x=logits, rng=u, **extra))["ids"]


def test_ref_top_p_prefix_and_tail():
    u = np.array([[np.nextafter(1., 0.)]])
    # One third lies just below the cutoff in FP64 but rounds above in FP32.
    assert _ref_draw(np.zeros((1, 1, 3), "f4"), u, .33333334).item() == 1
    logits = np.zeros((1, 1, 13), "f4")
    assert _ref_draw(logits, u, 12/13).item() == 11
    logits[..., -1] = -np.inf
    assert _ref_draw(logits, u, 1.).item() == 11


def test_ref_top_p_inactive_draw():
    x = np.zeros((1, 2, 3), "f4")
    u = np.array([[.8, np.nan]])
    assert _ref_draw(x, u, 1., active_M=1)[0, 0] == 2
    with pytest.raises(ValueError):
        _ref_draw(x, u, 1., active_M=2)
    node = OpNode("sample", OpKind.StochasticSelect, ("x", "rng"), (TensorSpec("ids", "i32", (1, 2)),),
                  attrs=(("mode", "top_p"), ("temperature", 1.), ("top_p", 1.)))
    model = ModelSpec("sample", 3, 3, 1, 2, 2, (), (), (), (), (node,))
    out = ref.eval_numpy(model, {}, dict(x=x, rng=u, active_M=1), {})
    np.testing.assert_array_equal(out["ids"], [[2, 0]])


def _ref_delta_inputs():
    rows = np.ones((1, 3, 1, 1), np.float64)
    return (np.zeros((1, 1, 1, 1)), rows.copy(), rows.copy(), rows.copy(),
            rows[..., 0].copy(), rows[..., 0].copy(), np.zeros(1), np.zeros(1))


@pytest.mark.parametrize("future", [2, 3, 4, 5])
def test_ref_delta_future_nan(future):
    args = _ref_delta_inputs()
    expected, _ = ref.ref_gated_deltanet_chunked(*args, dtype=np.float64)
    args[future][:, -1] = np.nan
    with np.errstate(invalid="ignore"):
        got, _ = ref.ref_gated_deltanet_chunked(*args, dtype=np.float64)
    np.testing.assert_allclose(got[:, :2], expected[:, :2], atol=1e-12, rtol=0)
    assert np.isnan(got[:, -1]).all()


def test_ref_delta_journal_iterators():
    args = _ref_delta_inputs()
    _, journal = ref.ref_gated_deltanet_verify_journal(*args)
    replay = ref.ref_gated_deltanet_commit_journal
    expected = replay(args[0], journal, [[0, 1]])
    for paths in ([iter((0, 1))], iter([iter((0, 1))])):
        np.testing.assert_allclose(replay(args[0], journal, paths), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("bad", ["zero", "partial", "narrow", "position"])
def test_ref_commit_atomic_validation(bad):
    slot = StateSlot("hist", (2, 3), "i32", "token_hist", "episode", "append")
    data = np.zeros((2, 3), np.int8 if bad == "narrow" else np.int32)
    if bad in ("zero", "partial"):
        data = np.lib.stride_tricks.as_strided(data, (2, 3), (0 if bad == "zero" else 4, 4))
    ids = np.full((2, 1), 200, np.int32)
    pos = np.array([0, 2**64 - 1 if bad == "position" else 0], np.uint64)
    with pytest.raises(ValueError):
        ref._commit([ids, ids, np.array([-1]), 1, pos, ids], ("hist",),
                    {"hist": data}, {"hist": slot}, {"max_M": 1})
    assert not data.any()


def test_ref_read_overlapping_state():
    node = OpNode("cell", OpKind.RecurrentCell, ("x",), (TensorSpec("y", "f32", (2, 1, 2)),),
                  ("w", "w"), ("hidden",), attrs=(("kind", "linear"), ("state_dim", 2)))
    with pytest.raises(ValueError):
        ref.eval_op(node, {"x": np.ones((2, 1, 2))}, {"w": np.eye(2)},
                    {"hidden": np.broadcast_to(np.zeros(2), (2, 2))})


# Simulation and optimization


def test_cost_concurrent_pair_alias_cannot_reprice_contract():
    model = stencil_block()
    edge = dsl.SyncContract("siblings", "concurrent_region", ("l0.key",), ("l0.value",),
                            views=(View("l0.key", 0, 64), View("l0.value", 0, 64)))
    overlay = dsl.DeploymentOverlay(sync_contracts=(edge,))
    base = simulate_model(model, "m5_ultra_80c", overlay=overlay)
    both = simulate_model(model, "m5_ultra_80c", overlay=overlay,
                          concurrent_pairs=(("l0.value", "l0.key"),))
    assert both.breakdown == base.breakdown


def test_cost_sparse_moe_mixed_order_attention_must_be_unsplit():
    model = sparse_decoder(max_len=2048)
    first, *rest = model.visits
    ops = tuple(replace(op, order=OrderPolicy.EXACT) if op.op.value == "GQAAttention" else op
                for op in first.ops)
    model = replace(model, visits=(replace(first, ops=ops), *rest))
    with model_sim.calibrated_draft_profile(model):
        result = optimize(model, "synthetic")
    assert result.incumbent.speculative_m == 0  # The specialized Apple search.
    assert all(c.flash_splits == 1 for c in (*result.candidates, *result.pareto_frontier))


def test_cost_physical_admission_accounts_for_full_state_plus_scratch():
    model = sparse_decoder(tiny=True)
    result = optimize(model, "synthetic", ctx=16, speculative_ms=(model.max_verify_m,))
    plan = result.incumbent
    full = sum(model_sim.weight_pack_bytes(model)) + model_sim.state_slot_bytes(model)
    cap = full + plan.scratch_bytes
    admitted = _physical_plan_general(model, result.profile, plan, cap)
    assert admitted.executable and admitted.peak_ram_bytes == cap
    assert not _physical_plan_general(model, result.profile, plan, cap - 1).executable


@pytest.mark.parametrize("batch,width,accepted", [(3, 2, 1.5), (1, 1, .5)])
def test_cost_aggregate_rate_and_explicit_single_row_acceptance(batch, width, accepted):
    model = sparse_decoder(tiny=True, max_batch=batch, max_verify_m=width)
    result = optimize(model, "synthetic", m=width, e_l=accepted, speculative_ms=(width,))
    for plan in result.candidates:
        rate = 1000 * batch * accepted / plan.gpu_ms_per_round
        assert _candidate(plan, width)["tok_per_s"] == pytest.approx(rate)


def test_cost_sparse_moe_calibration_requires_matching_moe_and_graph():
    model = sparse_decoder()
    first, *rest = model.visits
    ops = tuple(replace(op, attrs=tuple(sorted(dict(op.attrs, K=4).items())))
                if op.op.value in ("GroupedMoE", "TopKRouter") else op for op in first.ops)
    assert not model_sim.is_calibrated_draft_spec(model)
    with model_sim.calibrated_draft_profile(model):
        assert model_sim.is_calibrated_draft_spec(model)
        assert model_sim.is_calibrated_draft_spec(replace(model, name="renamed"))
        for modified in (replace(first, ops=ops), replace(first, ops=first.ops[:-1])):
            assert not model_sim.is_calibrated_draft_spec(replace(model, visits=(modified, *rest)))


def test_cost_disabled_graph_does_not_charge_graph_launch():
    model = sparse_decoder(tiny=True)
    profile = replace_profile_consistent(model_sim.resolve_profile("h100_sm90"), has_graph=False)
    expensive = replace_profile_consistent(profile, graph_us=profile.graph_us + 100)
    assert simulate_model(model, profile).overheads == pytest.approx(simulate_model(model, expensive).overheads)


def test_cost_sparse_moe_short_context_reports_priced_splits():
    with model_sim.calibrated_draft_profile(sparse_decoder()):
        report = simulate_model(sparse_decoder(), "synthetic", ctx=512)
    assert report.used_calibrated_draft
    assert report.flash_splits == (global_flash_splits(512) or 2)


def _cost_mtp_stage(role, length=32, *, m=4, ctx=16):
    model = qwen4_mtp(Qwen4Config.tiny(max_len=length, max_batch=2))
    op = next(op for _, ops in model_sim._summary(model).sections for op in ops if op.role == role)
    sim = model_sim.SelkieSim(model_sim.resolve_profile("tpu_v6e_1"))
    stage, _ = model_sim._tpu_stage(op, model, sim, m, ctx, None, None, {})
    return op, stage


def test_cost_mtp_hidden_projection_applies_shared_matrix_to_every_stream():
    op, stage = _cost_mtp_stage("fc_hidden")
    sim = model_sim.SelkieSim(model_sim.resolve_profile("synthetic"))
    *_, (_, kernel) = model_sim._gpu_op(op, sim, 4, None, 1, 16, None, False, {}, 1., 1., True, 16)
    assert (kernel.M, stage.logical_m) == (2 * 4 * 4, 2 * 4 * 4)


def test_cost_mtp_commit_writes_only_new_index_blocks():
    _, short = _cost_mtp_stage("output_ids")
    _, long = _cost_mtp_stage("output_ids", length=4096)
    assert long.write_bytes == short.write_bytes
    _, partial = _cost_mtp_stage("output_ids", m=1, ctx=14)
    _, complete = _cost_mtp_stage("output_ids", m=1, ctx=15)
    assert complete.write_bytes - partial.write_bytes == 2 * 8 * 2  # batch × index width × BF16


# Packing and profiles


class _PackArena(dict):
    def put(self, name, arrays):
        self[name] = arrays

    def alias(self, name, target):
        self[name] = self[target]

    def seal(self):
        self.sealed = True


def _pack_model(*weights):
    return ModelSpec("weights", 8, 64, 1, 4, 1, (WeightPack(0, "head_embed", weights),),
                     (), (), (), ())


def test_pack_nvfp4_tied_physical_layout():
    w = WeightSpec("gate", (1, 2, 256), "nvfp4", 16, repack_role="moe_nvfp4_gu")
    tied = replace(w, name="alias", tied_to=w.name)
    values = {w.name: (np.zeros((1, 2, 32), np.uint32), np.zeros((1, 2, 16), np.uint8))}
    arena = _PackArena()
    repack_weights(_pack_model(w, tied), values, None, arena)
    assert arena["gate"] is arena["alias"]
    with pytest.raises(VerificationError):
        repack_weights(_pack_model(w, replace(tied, repack_role="moe_nvfp4_down")),
                       values, None, _PackArena())


@pytest.mark.parametrize("index", [1, 2])
def test_pack_checks_every_affine_row(index):
    w = WeightSpec("q4", (128, 64), "q4_g64", 64)
    shard = (np.zeros((128, 8), np.uint32), np.ones((128, 1), np.float32),
             np.zeros((128, 1), np.float32))
    shard[index][17] = np.nan
    with pytest.raises(VerificationError):
        repack_weights(_pack_model(w), {"q4": shard}, None, _PackArena())


@pytest.mark.parametrize("codec,group,bad", [("mxfp8", 32, 255), ("nvfp4", 16, 127),
                                             ("nvfp4", 16, 255)])
def test_pack_rejects_encoded_nan_scales(codec, group, bad):
    w = WeightSpec("expert", (5, 2, 128), codec, group, repack_role=f"moe_{codec}_down")
    scales = np.ones((5, 2, 128 // group), np.uint8)
    scales[1, 0, 0] = bad
    shard = (np.zeros((5, 2, group), np.uint32), scales)
    with pytest.raises(VerificationError):
        repack_weights(_pack_model(w), {w.name: shard}, None, _PackArena())


@pytest.mark.parametrize("family", ["m5_ultra_80c", "tpu_v6e_1", "a100_sm80"])
def test_pack_opaque_architecture(family):
    profile = REFERENCE_TARGET_PROFILES[family]
    opaque = replace(profile, key=replace(profile.key, arch="opaque"))
    w = WeightSpec("w", (4, 8), "bf16")

    def layout(p):
        return repack_weights(_pack_model(w), {"w": np.zeros(w.shape, np.uint16)}, p,
                              _PackArena())[0].layout_tag

    assert layout(opaque) == layout(profile)


@pytest.mark.parametrize("k", [128, 256, 384])
def test_pack_nvfp4_tail_size(k):
    words = np.zeros((3, 5, k // 8), np.uint32)
    scales = np.zeros((3, 5, k // 16), np.uint8)
    packed = ref.pack_nvfp4_down_aligned(words, scales)
    assert dsl.codec_weight_nbytes((3, 5, k), "nvfp4") == packed.nbytes


def test_cost_specialized_search_charges_the_whole_packed_weight():
    weight = WeightSpec("down", (2, 8, 384), "nvfp4", 16, repack_role="moe_nvfp4_down")
    assert _resident_bytes(_pack_model(weight), 1) - _resident_bytes(_pack_model(), 1) == 2 * 8 * 224


def test_pack_duplicate_concurrent_endpoints():
    spec = stencil_block()
    edge = dsl.SyncContract("left", "concurrent_region", ("l0.key",), ("l0.value",),
                            views=(View("l0.key", 0, 64), View("l0.value", 0, 64)))
    reverse = replace(edge, edge_id="right", producers=edge.consumers, consumers=edge.producers)
    dsl.verify_overlay_structure(spec, dsl.DeploymentOverlay(sync_contracts=(edge,)))
    with pytest.raises(VerificationError):
        dsl.verify_overlay_structure(spec, dsl.DeploymentOverlay(sync_contracts=(edge, reverse)))


def test_profile_mesh_edits():
    p = REFERENCE_TARGET_PROFILES["tpu_v6e_1"]
    caps = replace(p.tpu, chips=4, mesh=(2, 2), ici_bw_gbs=300., ici_latency_us=2.)
    edited = replace_profile_consistent(p, tpu=caps)
    assert edited.knowledge.mesh == edited.tpu.mesh == (2, 2)
    assert edited.knowledge.ici_bw_gbs == caps.ici_bw_gbs
    assert edited.knowledge.ici_latency_us == caps.ici_latency_us


def test_ref_padded_strided_state():
    slot = StateSlot("hist", (2, 3), "i32", "token_hist", "episode", "append")
    base = np.zeros((2, 8), np.int32)
    data = base[:, 6:0:-2]
    ids = np.array([[10], [20]], np.int32)
    ref._commit([ids, ids, np.array([-1]), 1, np.array([0, 1]), ids], ("hist",),
                {"hist": data}, {"hist": slot}, {"max_M": 1})
    np.testing.assert_array_equal(data, [[10, 0, 0], [0, 20, 0]])


def test_profile_cpu_insights():
    p = REFERENCE_TARGET_PROFILES["m5_ultra_80c"]
    cpu = replace(p, key=replace(p.key, backend="cpu_sme", arch="portable"), schedule_arch=None)
    lines = _arch_insights(cpu, arch_laws(cpu))
    assert "CPU" in lines[0] and all("CUDA" not in line for line in lines)


@pytest.mark.parametrize("profile", REFERENCE_TARGET_PROFILES.values(),
                         ids=REFERENCE_TARGET_PROFILES.keys())
def test_profile_matrix_probe(profile):
    returned, rows = SyntheticProbeDriver(profile).probe()
    assert returned == profile
    shapes = {r.shape for r in rows if r.kind == "matrix"}
    if profile.tpu:
        assert (1, 2048, 2048, 16) in shapes and (8, 2048, 2048, 8) in shapes
    else:
        assert shapes == {(a.atom_m, a.atom_n, a.atom_k, a.a_bits) for a in profile.knowledge.atoms}
