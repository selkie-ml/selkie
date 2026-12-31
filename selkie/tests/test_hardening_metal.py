"""Regression checks for Metal state, compilation, training and runtime contracts."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from selkie.models import shortlist_decoder


@pytest.mark.parametrize("case", ["routed", "moe", "rope_mutated", "aux_loss"])
def test_train_requires_explicit_dense_projection(case):
    from selkie import autodiff as ad
    from selkie.backends.metal4.train_emit import emit_metal4_training_tape
    from selkie.models import training_decoder, llama3_8b, qwen3_30b_a3b

    dims = dict(layers=1, d_model=64, n_heads=2, kv_heads=1, head_dim=32,
                vocab=256, max_len=16)
    if case == "routed":
        spec = training_decoder(tiny=True)
    elif case == "rope_mutated":
        spec = llama3_8b(**dims, ffn_dim=128)
        visit, = spec.visits
        ops = tuple(replace(op, attrs=tuple(sorted(dict(op.attrs, theta=42.).items())))
                    if dict(op.attrs).get("mode") == "rope" else op for op in visit.ops)
        assert ops != visit.ops
        spec = replace(spec, visits=(replace(visit, ops=ops),))
    else:
        spec = qwen3_30b_a3b(**dims, experts=4, top_k=2, expert_dim=128, codec="bf16")
    graph = ad.build_training_graph(
        spec, seq_len=8, opt=ad.OptimizerSpec(kind="adamw", emb_lr_scale=1., mup_width_scale=False),
        loss=ad.LossSpec(aux_losses=("load_balance",) if case == "aux_loss" else ()))
    with pytest.raises(ValueError, match="allow_dense_projection"):
        emit_metal4_training_tape(graph)
    tape = emit_metal4_training_tape(graph, allow_dense_projection=True)
    assert tape.strict_labels and tape.config.vocab_size == spec.vocab
    assert tape.param_shapes != {w.name: w.shape for w in graph.canonical_weights}


@pytest.mark.parametrize("vocab", [3, 65539])
def test_train_ce_keeps_peak_separate_across_tiles(vocab):
    from selkie.backends.metal4.train_emit import emit_chunked_ce_v2_tape

    # At this offset, adding log(3) to the peak rounds away the entire loss.
    peak = np.float32(33554432)
    log_mass = np.log(np.float32(3))
    assert not np.isclose((peak + log_mass) - peak, log_mass)
    tape = emit_chunked_ce_v2_tape(7, 32, vocab, chunk=4, v_tile=65536)
    slot = tape.plan.slots[tape.slots["ce.lse"]]
    assert slot.nbytes == 7 * 2 * np.dtype("float32").itemsize
    sources = [k.msl_source for k in tape.plan.kernels]
    forward = [s for s in sources if "threadgroup float2 partial" in s]
    backward = [s for s in sources if "float4 prob =" in s]
    assert forward and backward
    for src in forward:
        assert "float2(gmax, log_mass)" in src and "(loss + gmax) + log_mass" in src
        assert "peak = lse[r].x" in src and "mass = exp(lse[r].y)" in src
    for src in backward:
        assert src.count(" - gmax - log_mass)") == 2  # vector and scalar tail


def test_train_attention_backward_uses_separate_peak_and_log_mass():
    from selkie.backends.metal4.train_emit import emit_metal4_training_tape
    from selkie.tests.test_training_metal4 import _config

    tape = emit_metal4_training_tape(_config())
    forward = next(k.msl_source for k in tape.plan.kernels if "attention_fwd" in k.kernel_id)
    backward = next(k.msl_source for k in tape.plan.kernels if "attention_dq" in k.kernel_id)
    assert "float2(peak, log(total))" in forward
    assert "exp(score - lse[i].x - lse[i].y)" in backward


@pytest.mark.parametrize("beta", ["beta1", "beta2"])
def test_train_rejects_betas_that_round_to_one(beta):
    from selkie.backends.metal4.train_emit import Metal4TrainConfig

    with pytest.raises(ValueError, match="beta"):
        Metal4TrainConfig(**{beta: 1. - 1e-9})


def test_train_adam_bias_correction_uses_transmitted_betas():
    from selkie.backends.metal4.train_emit import emit_metal4_training_tape
    from selkie.backends.metal4.train_runner import Metal4TrainingRunner
    from selkie.tests.test_training_metal4 import _MemoryMetal, _batch, _config

    tape = emit_metal4_training_tape(_config(beta1=.9999999, beta2=.99999996))
    ext = _MemoryMetal(tape)
    weights, x, targets = _batch(tape)
    with Metal4TrainingRunner(ext=ext).open_session(tape, weights) as session:
        for step in (0, 12345):
            session.step(x, targets, lr=.001, wd=0., step_idx=step)
            b1, b2, bc1, bc2 = ext.calls[-1][1][3:7]
            np.testing.assert_allclose([bc1, bc2], [1 - b1**(step + 1), 1 - b2**(step + 1)],
                                       rtol=1e-5, atol=0.)


@pytest.fixture(scope="module")
def engine_model():
    from selkie.backends.metal4_nax.qwen4_engine import Qwen4Engine, load_qwen4_weights_from_mapping
    from selkie.models.qwen4 import Qwen4Config
    from selkie.tests.test_qwen4_direct_m4 import _tensors

    config = Qwen4Config.tiny(max_batch=2)
    weights = load_qwen4_weights_from_mapping(config, *_tensors(config), xp=np)
    return Qwen4Engine(config, weights, xp=np)


def test_engine_empty_commits_release_wiped_round_buffers(engine_model):
    with engine_model.open_episode() as ep:
        retained = set(ep._buffers)
        for _ in range(100):
            pending = engine_model.verify_candidates(ep, [7])
            assert engine_model.commit_candidates(ep, pending, []) == 0
            assert not pending.tokens.any() and not pending.logits.any()
        assert ep.pos == 0 and not ep.round_temps
        assert set(ep._buffers) == retained


def test_engine_released_pending_preserves_slot_history_and_original_handles(engine_model):
    with engine_model.open_episode() as ep:
        pending = engine_model.verify_candidates(ep, [7])
        original = pending.logits
        pending.logits = np.ones_like(original)
        key = "target.wide_hidden"
        old = ep.slots[key]
        pending.wide_hidden = pending.wide_hidden[:, 0]
        ep.slots[key] = pending.wide_hidden
        ep.slots[key] = old
        engine_model.commit_candidates(ep, pending, [])
        assert not original.any() and not pending.logits.any()
        pending.wide_hidden.fill(3)
    assert not pending.wide_hidden.any()


def test_engine_readonly_pending_blocks_wipe_receipt(engine_model):
    ep = engine_model.open_episode()
    pending = engine_model.verify_candidates(ep, [7])
    pending.tokens.setflags(write=False)
    try:
        engine_model.commit_candidates(ep, pending, [])
        with pytest.raises(RuntimeError, match="wipe"):
            engine_model.close_episode(ep)
        assert ep.receipt is None
    finally:
        pending.tokens.setflags(write=True)
        engine_model.close_episode(ep)
    assert not pending.tokens.any()


def test_engine_wipes_every_superseded_binding(engine_model):
    model = engine_model
    ep = model.open_episode()
    key = "target.wide_hidden"
    # Exercise the whole-handle publication used on Metal, even on a CPU host.
    first = model.dispatch.export_buffer_table(ep)[key]
    first.fill(1)
    second = np.full_like(first, 2)
    model._publish([(ep.slots, key, None, second)])
    third = np.full_like(first, 3)
    model._publish([(ep.slots, key, None, third)])
    assert model.dispatch.export_buffer_table(ep)[key] is third
    ep.slots[key] = np.full_like(first, 4)
    handles = [first, second, third, *ep.slots.values()]
    receipt = model.close_episode(ep)
    assert receipt.all_bitwise_zero
    assert all(not a.view(np.uint8).any() for a in handles)
    assert receipt.wiped_bytes >= sum(a.nbytes for a in handles)
    assert model.close_episode(ep) is receipt


def test_engine_refuses_receipt_for_unwiped_export(engine_model):
    ep = engine_model.open_episode()
    old = engine_model.dispatch.export_buffer_table(ep)["target.lengths"]
    old.fill(7)
    old.setflags(write=False)
    ep.slots["target.lengths"] = np.ones_like(old)
    try:
        with pytest.raises(RuntimeError, match="wipe"):
            engine_model.close_episode(ep)
        assert ep.receipt is None
        assert not ep.slots["target.lengths"].any()
    finally:
        old.setflags(write=True)
        engine_model.close_episode(ep)
    assert not old.any()


def test_engine_active_width_is_per_batch_row(engine_model):
    with engine_model.open_episode(batch_size=2) as ep:
        flat = [1, 2, -1, 3, 4, -1]
        pending = engine_model.verify_candidates(ep, flat, active_m=2, parents=[-1, 0, 1])
        np.testing.assert_array_equal(pending.tokens, [[1, 2], [3, 4]])
        engine_model.commit_candidates(ep, pending, [0, 1])
        assert ep.pos == 2
        with pytest.raises(ValueError):
            engine_model.verify_candidates(ep, [1, 2, 3, 4], active_m=3)


@pytest.mark.parametrize("commit", [True, False])
def test_engine_mtp_rejects_wrong_root_without_advancing(engine_model, commit):
    model = engine_model
    with model.open_episode() as ep:
        root = model.prefill(ep, [1, 2]).next_token
        for _ in range(2):
            pos = ep.pos
            draft = model.draft_mtp(ep).tokens
            wrong = (root + 1) % model.config.vocab
            with pytest.raises(ValueError, match="root"):
                model.verify_mtp(ep, wrong, draft, commit=commit)
            assert ep.pos == ep.draft_pos == pos
            assert not ep.round_temps
            root = model.verify_mtp(ep, root, draft).bonus_token


@pytest.mark.parametrize("failure", ["scan", "verify", "mtp"])
def test_engine_failed_begin_cleans_pending_and_allows_retry(engine_model, failure):
    from selkie.backends.metal4_nax.qwen4_engine import MlxMetalDispatch, Qwen4Engine

    captured = []

    class FailOnce(MlxMetalDispatch):
        def begin_round(self, episode, kind):
            if kind == failure and not captured:
                captured.append(next(reversed(episode.round_temps)).tokens)
                raise RuntimeError("begin failed")

    model = Qwen4Engine(engine_model.config, engine_model.weights, dispatch_hook=FailOnce(),
                        wipe_round_temps=False, draft_shortlist_ids=8)
    with model.open_episode() as ep:
        with pytest.raises(RuntimeError, match="begin failed"):
            if failure == "verify":
                model.verify_candidates(ep, [21, 22])
            else:
                model.prefill(ep, [21, 22])
        assert not ep.round_temps
        assert not captured[0].any()
        assert ep.pos == ep.draft_pos == 0 and not ep.draft_fifo
        model.prefill(ep, [21, 22])
        assert ep.pos == ep.draft_pos == 2


def test_engine_numpy_q4_rounds_before_fp32_accumulation():
    from selkie.backends.metal4_nax.qwen4_engine import MlxMetalDispatch
    from selkie.pack import pack_q4_g64, unpack_q4_g64

    weight = pack_q4_g64(np.ones((1, 64), np.float32))
    x = np.full((2, 64), 1.0004, np.float32)
    for dtype in (np.float32, np.float16):
        out = MlxMetalDispatch().linear_q4(np, x, weight, dtype)
        expected = x.astype(dtype).astype(np.float32) @ unpack_q4_g64(*weight).T
        assert out.dtype == np.float32
        np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)


def test_runtime_native_pending_only_consumed_by_wait():
    from selkie.backends.metal4 import runner

    source = Path(runner.__file__).with_suffix(".cpp").read_text()
    wait = source.split("Receipt wait(", 1)[1].split("\n    }", 1)[0]
    commit = source.split("Receipt commitRound(", 1)[1].split("\n    }", 1)[0]
    assert "pending.emplace(ticket, result)" in commit
    assert "pending.erase" not in commit and "pending.clear" not in commit
    assert wait.index("retire(ticket") < wait.index("pending.find(ticket)") < wait.index("pending.erase(it)")
    assert source.count("pending.erase") == 1 and "pending.clear" not in source


def test_runtime_delayed_first_wait_across_ring_reuse():
    from selkie.tests.test_metal4_runner import Metal4Runner, _Metal, _small, _weight, make_rcb

    ext = _Metal()
    runner = Metal4Runner(ext=ext)
    with runner.open_episode(runner.compile_buckets((_small(),)), _weight(bytes(32))) as ep:
        first = ep.submit(1, make_rcb(), sync=True, profile="hw")
        tickets = [ep.submit(1, make_rcb(pos=i), sync=False, profile=True) for i in range(70)]
        for ticket in reversed(tickets):
            assert ep.wait(ticket).ticket == replace(ticket, completed=True)
        assert len(ep._recent) <= 64
        assert ep.wait(first).gpu_ms == 1.25
        assert ext.waits == len(tickets)


def test_runtime_fused_leaders_require_bijective_inverse():
    from selkie.backends.metal4_nax.emit import _moe
    from selkie.ir import Schedule

    params = dict(m=8, top_k=8, d=4096, f=4608, n_experts=256, hist_w=11,
                  fused_conv_res=True, fast_scale=False, has_bias=False)
    # Duplicating a slot within the same row passes the lhs check alone.
    slots = list(range(64))
    slots[34] = slots[35]
    assert all(slot // 8 == q // 8 for q, slot in enumerate(slots))
    assert len(set(slots)) == 63
    for mode in ("sorted", "leaders"):
        body = _moe("nvfp4_down", params, Schedule(route_mode=mode), {})
        checks = body.split("for(uint run=warp", 1)[0]
        assert "slot<live && lhs[slot]==check/Top" in checks
        assert "popcount(simd_or(lo))+popcount(simd_or(hi))==live" in checks


def test_runtime_q4_finite_large_values_stay_float():
    from selkie.backends.metal3_simdgroup.emit import emit_draft_q4_ring_metal3, run_draft_q4_ring_metal3

    q = np.zeros((1, 1, 64), dtype=np.float32)
    words = np.full((1, 1, 8), 0xffffffff, dtype=np.uint32)
    scales = np.full((1, 1, 1), 8192., dtype=np.float32)
    out = run_draft_q4_ring_metal3(q, words, words, scales, scales)
    np.testing.assert_allclose(out, 15 * 8192., rtol=1e-5)
    body = emit_draft_q4_ring_metal3()
    assert "simdgroup_matrix<float,8,8>" in body and "half(" not in body
    assert "threadgroup float queries" in body and "as_type<uint>(kv[" in body


def test_runtime_join_trials_clear_payload_before_timing():
    from selkie.backends.metal_common.probe_driver import _NATIVE

    preparation = _NATIVE.split("if (join) {", 1)[1].split("auto start = Clock::now()", 1)[0]
    assert "memset(rows.contents, 0, " in preparation
    assert "memset(counters.contents" in preparation and "memset(sink.contents" in preparation


def test_runtime_metal3_join_publication_fences():
    from selkie.backends.metal3_simdgroup.probe import _producer_metal3

    for arm in ("A", "J"):
        source = _producer_metal3(arm)
        before, after = source.split("atomic_fetch_add_explicit")
        assert "threadgroup_barrier(mem_flags::mem_device)" in before
        fence = "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device)"
        assert fence in before and fence in after
        assert "threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup)" in after


def test_runtime_shadow_rejects_noncanonical_register_estimate():
    from selkie.contracts import VerificationError
    from selkie.tests.test_metal4_nax import _projection, _projection_source

    kernel = _projection("proj6_post_qkv_n64", 4, 4)
    with pytest.raises(VerificationError, match="noncanonical"):
        _projection_source(replace(kernel, est_vgprs=kernel.est_vgprs + 1))


def _decoder():
    from selkie.tests.test_full_model_dsl_compile import _tiny_decoder

    return _tiny_decoder("llama")


def test_fp8_dense_encoding_and_preencoded_payload():
    from selkie.backends.metal4.compile_model import _encode
    from selkie.ir import WeightSpec
    from selkie.numeric import swar_e4m3fn_pack

    values = np.array([[1., -1., .001953125, -0., 448., 512., .5, np.nan]], np.float32)
    w = WeightSpec("matrix", values.shape, "fp8_e4m3fn")
    expected = swar_e4m3fn_pack(values)
    assert expected[0, 0] == 56
    for payload in (values, values.astype(np.float16), expected):
        _, _, parts = _encode(w, payload)
        np.testing.assert_array_equal(parts[0][-1], expected)


@pytest.mark.parametrize("kind", ["verify", "vacr", "ar"])
@pytest.mark.parametrize("invalid", [-1, 96])
def test_invalid_completion_never_publishes_state(kind, invalid):
    from selkie import compile_model_metal4
    from selkie.tests.test_models_m2 import _fixture
    from selkie.tests.test_qwen4_direct_m4 import _HostOracle

    class BadPrediction(_HostOracle):
        def read_output(self, ep):
            return replace(ep["ctrl"], verify_preds=(invalid,) + (0,) * 7).pack()

    model = _decoder()
    compiled = compile_model_metal4(model, weights=_fixture(model), ext=BadPrediction())
    with compiled.open_episode() as ep:
        with pytest.raises((RuntimeError, FloatingPointError), match="prediction"):
            if kind == "ar":
                ep.step_ar(7)
            elif kind == "vacr":
                ep.step_vacr((7, 8))
            else:
                ep.verify_candidates((7, 8))
        assert ep.closed and ep.pos == 0 and ep.pending is None


@pytest.mark.parametrize("prompt,repair", [(126, False), (123, True)])
def test_native_rejects_invalid_draft_seed_before_publication(engine_model, prompt, repair):
    from selkie.backends.metal4.qwen4_plan import Qwen4NativeMetal4Engine, pack_qwen4_native_weights
    from selkie.tests.test_qwen4_direct_m4 import _Allocator, _HostOracle

    weights = pack_qwen4_native_weights(engine_model.weights, ext=_Allocator())
    model = Qwen4NativeMetal4Engine(weights, ext=_HostOracle(), draft_shortlist_size=32,
                                    draft_fifo_cap=8)
    with model.open_episode() as ep:
        if repair:
            root = model.prefill(ep, [prompt]).next_token
        # The host predicts (128, 130) on prefill or (126, 128) on repair.
        with pytest.raises(FloatingPointError, match="vocabulary"):
            if repair:
                model.step_verify_accept_commit_repair(ep, [root])
            else:
                model.prefill(ep, [prompt])
        assert ep.closed and ep.pos == ep.draft_pos == 0
        assert ep.seed is ep.expected_root is ep.pending is None


def test_acceptance_rejects_bad_ids_before_any_commit_or_fifo_update():
    from selkie import Qwen4Config, compile_model_metal4
    from selkie.backends.metal4.qwen4_plan import build_qwen4_execution_plans

    native = build_qwen4_execution_plans(Qwen4Config.tiny(), max_len=16)
    for bundle, vocab in ((compile_model_metal4(_decoder()), 96), (native, native.config.vocab)):
        plan = bundle.named_plans["target_vacr"][0]
        src = next(k.msl_source for k in plan.kernels if k.entry_name == "q4_accept_resolve")
        prefix = "".join(src.split()).split("ctrl->accept_path[0]")[0]
        assert f"uint(ctrl->verify_preds[i])>={vocab}u" in prefix
        assert "ctrl->accepted_len=0;" in prefix


def test_native_ar_stages_state_until_valid_prediction():
    from selkie import Qwen4Config
    from selkie.backends.metal4.qwen4_plan import build_qwen4_execution_plans, pack_qwen4_native_weights
    from selkie.backends.metal4_nax.qwen4_engine import load_qwen4_weights_from_mapping
    from selkie.tests.test_qwen4_direct_m4 import _Allocator, _tensors

    c = Qwen4Config.tiny()
    weights = load_qwen4_weights_from_mapping(c, *_tensors(c), xp=np)
    native = pack_qwen4_native_weights(weights, ext=_Allocator())
    plan, = build_qwen4_execution_plans(c, native, max_len=16).named_plans["target_ar"]
    ops = [o.op_id for e in plan.epochs for o in e.ops]
    assert any(o.startswith("q4_accept_resolve") for o in ops)
    accept = next(i for i, o in enumerate(ops) if o.startswith("q4_accept_resolve"))
    assert any(o.startswith("q4_qsa_commit") for o in ops[accept+1:])
    src = next(k.msl_source for k in plan.kernels if k.entry_name == "q4_lm_head_global_reduce")
    assert "p.first : -1" in src


def test_commit_uses_declared_argmax_even_with_another_select():
    from selkie import OpKind, compile_model_metal4
    from selkie.ir import OpNode

    spec = _decoder()
    *head, select, commit = spec.post_ops
    pred = replace(select.outputs[0], name="chosen")
    reduce = OpNode("argmax", OpKind.RowReduce, ("logits",), (pred,),
                    attrs=(("monoid", "argmax_pair"), ("order", "exact")))
    commit = replace(commit, inputs=(pred.name, *commit.inputs[1:]))
    spec = replace(spec, post_ops=(*head, reduce, select, commit))
    compiled = compile_model_metal4(spec)
    for kind in ("target_verify", "target_vacr", "target_ar"):
        plan, = compiled.named_plans[kind]
        launches = [o for e in plan.epochs for o in e.ops]
        writer = next(o for o in launches if o.op_id.startswith("selkie_reduce_argmax_pair"))
        dst = writer.bindings[1]
        publication = [o for o in launches if o.op_id.startswith("selkie_publish_predictions")]
        assert len(publication) == 1
        src = publication[0].bindings[0]
        assert (src.slot_id, src.byte_offset) == (dst.slot_id, dst.byte_offset)
        assert launches.index(publication[0]) > launches.index(writer)


@pytest.mark.parametrize("explicit_commit", [False, True])
def test_no_state_decoder_can_verify_then_commit(explicit_commit):
    from selkie import compile_model_metal4
    from selkie.tests.test_models_m2 import _fixture
    from selkie.tests.test_qwen4_direct_m4 import _HostOracle

    spec = _decoder()
    norm, *head, commit = spec.post_ops
    post = (replace(norm, inputs=("embedding",)), *head)
    if explicit_commit:
        post += (replace(commit, inputs=commit.inputs[:5], state_writes=()),)
    spec = replace(spec, visits=(), state_slots=(), commit_bindings=(), post_ops=post)
    compiled = compile_model_metal4(spec, weights=_fixture(spec), ext=_HostOracle())
    with compiled.open_episode() as ep:
        ep.verify_candidates([7, 8])
        assert ep.commit_candidates([0, 1]) == 2 and ep.pos == 2


def test_history_cannot_be_shorter_than_accepted_context():
    from selkie import VerificationError, compile_model_metal4

    model = shortlist_decoder(tiny=True, max_len=16, max_verify_m=4)
    from selkie.ir import StateSlot

    history = StateSlot("history", (1, 7), "i32", "token_hist", "episode", "append")
    commit = model.post_ops[-1]
    commit = replace(commit, inputs=(*commit.inputs, "tokens"),
                     state_writes=(*commit.state_writes, history.name))
    short = replace(model, state_slots=(*model.state_slots, history),
                    post_ops=(*model.post_ops[:-1], commit), commit_bindings=())
    with pytest.raises(VerificationError, match="token history"):
        compile_model_metal4(short)
    assert compile_model_metal4(short, max_len=7).max_len == 7


def _batch_deployment(width=4):
    from selkie import dsl

    return dsl.DeploymentOverlay(batch=dsl.BatchTopology(
        1, width, parents_per_stream=((-1,) + (0,) * (width - 1),)))


def test_deployment_limits_default_and_explicit_buckets():
    from selkie import VerificationError, compile_model_metal4

    spec = _decoder()
    overlay = _batch_deployment(1)
    assert set(compile_model_metal4(spec, overlay).named_plans) == {"target_ar"}
    with pytest.raises(VerificationError, match="bucket"):
        compile_model_metal4(spec, overlay, buckets=(1, 4))


def test_deployment_applies_parent_tree_and_active_bound():
    from selkie import VerificationError, compile_model_metal4
    from selkie.tests.test_models_m2 import _fixture
    from selkie.tests.test_qwen4_direct_m4 import _HostOracle

    spec = _decoder()
    compiled = compile_model_metal4(spec, _batch_deployment(3), weights=_fixture(spec), ext=_HostOracle())
    with compiled.open_episode() as ep:
        ep.verify_candidates([5, 6, 7])
        assert ep.pending.anc[:3] == (-1, 0, 0)
        assert ep.pending.tree_mask[:3] == (1, 3, 5)
        with pytest.raises(VerificationError, match="parent"):
            ep.verify_candidates([5, 6, 7], parents=(-1, 0, 1))
        with pytest.raises(VerificationError, match="width"):
            ep.step_vacr([5, 6, 7, 8])


@pytest.mark.parametrize("dtype", ["f32", "fp16"])
def test_feature_input_serialization_matches_slot(dtype):
    from selkie import Qwen4Config, compile_model_metal4, qwen4_mtp
    from selkie.tests.test_models_m2 import _fixture
    from selkie.tests.test_qwen4_direct_m4 import _HostOracle

    class FeatureOracle(_HostOracle):
        def write_slot_range(self, ep, slot, offset, data):
            if slot == 1:
                return super().write_slot_range(ep, slot, offset, data)
            self.features = bytes(data)

    model = qwen4_mtp(Qwen4Config.tiny())
    norm = next(op for op in model.pre_ops if op.inputs == ("features",))
    out = replace(norm.outputs[0], dtype=dtype)
    model = replace(model, pre_ops=tuple(replace(op, outputs=(out,)) if op is norm else op
                                         for op in model.pre_ops))
    ext = FeatureOracle()
    compiled = compile_model_metal4(model, weights=_fixture(model), enabled_rules=(), ext=ext)
    rows = np.linspace(-1., 1., 2*out.shape[-1], dtype=np.float32).reshape(2, -1)
    with compiled.open_episode() as ep:
        ep.write_features(rows)
        assert ep.feature_rows == 2
        np.testing.assert_allclose(np.frombuffer(ext.features, "f4" if dtype == "f32" else "f2"),
                                   rows.ravel(), rtol=5e-4, atol=1e-5)


def test_inherited_precision_no_draft_codec_substitution():
    from selkie import VerificationError, compile_model_metal4, dsl
    from selkie.contracts import DraftKLNeutral
    from selkie.tests.test_full_model_dsl_compile import _biased_head
    from selkie.tests.test_models_m2 import _fixture

    spec = replace(_biased_head("w8a8"), contract=DraftKLNeutral())
    for overlay in (None, dsl.DeploymentOverlay()):
        with pytest.raises(VerificationError, match="draft proposal"):
            compile_model_metal4(spec, overlay, weights=_fixture(spec))


@pytest.mark.parametrize("draft", [False, True])
def test_native_q4_dense_embedding_preserves_packed_projections(draft):
    from selkie import Qwen4Config, VerificationError, compile_model_metal4, qwen4_35b_a3b, qwen4_mtp
    from selkie.backends.metal4.qwen4_plan import pack_qwen4_native_weights
    from selkie.backends.metal4_nax.qwen4_engine import load_qwen4_weights_from_mapping
    from selkie.tests.test_qwen4_direct_m4 import _Allocator, _tensors

    c = Qwen4Config.tiny(codec="q4_g64")
    spec = qwen4_mtp(c) if draft else qwen4_35b_a3b(c)
    weights = load_qwen4_weights_from_mapping(c, *_tensors(c), xp=np)
    native = pack_qwen4_native_weights(weights, ext=_Allocator())
    compiled = compile_model_metal4(spec, weights=native, buckets=(4,))
    assert compiled.weight_descs["embed_tokens"].physical_codec == "bf16"
    assert compiled.weight_descs["lm_head"].physical_codec == "q4_g64"
    if draft:
        dense = np.zeros((c.vocab, c.d_model), dtype=np.uint16)
        changed = replace(native, draft=dict(native.draft, lm_head=dense))
        with pytest.raises(VerificationError, match="draft proposal"):
            compile_model_metal4(spec, weights=changed, buckets=(4,))
        # Declaring a packed projection in a normally dense role is also a change.
        packs = tuple(replace(p, weights=tuple(
            replace(w, codec="q4_g64", group_size=64) if w.name == "l0.attn_hc.block_inject" else w
            for w in p.weights)) for p in spec.weight_packs)
        with pytest.raises(VerificationError, match="draft proposal"):
            compile_model_metal4(replace(spec, weight_packs=packs), weights=native, buckets=(4,))


def test_draft_packs_float_q4_projection():
    from selkie import compile_model_metal4
    from selkie.contracts import DraftKLNeutral
    from selkie.tests.test_full_model_dsl_compile import _biased_head
    from selkie.tests.test_models_m2 import _fixture

    spec = replace(_biased_head("q4_g64"), contract=DraftKLNeutral())
    weights = _fixture(spec)
    weights["lm_head"] = np.ones((spec.vocab, spec.d_model), np.float32)
    compiled = compile_model_metal4(spec, weights=weights)
    desc = compiled.weight_descs["lm_head"]
    assert desc.physical_codec == "q4_g64" and len(desc.slot_names) == 3


@pytest.mark.parametrize("codec", ["nvfp4", "mxfp8"])
def test_draft_rejects_unpacked_float_projection(codec):
    from selkie import VerificationError, compile_model_metal4
    from selkie.contracts import DraftKLNeutral
    from selkie.tests.test_full_model_dsl_compile import _biased_head
    from selkie.tests.test_models_m2 import _fixture

    spec = replace(_biased_head(codec), contract=DraftKLNeutral())
    with pytest.raises(VerificationError, match="draft proposal"):
        compile_model_metal4(spec, weights=_fixture(spec))


def test_rmsnorm_features_only_used_as_gate():
    from selkie import compile_model_metal4

    spec = _decoder()
    norm, *tail = spec.post_ops
    attrs = tuple(sorted(dict(norm.attrs, gate="sigmoid").items()))
    gated = replace(norm, inputs=(*norm.inputs, "features"), attrs=attrs)
    compiled = compile_model_metal4(replace(spec, post_ops=(gated, *tail)), enabled_rules=(), buckets=(4,))
    assert compiled.requires_features
    assert compiled.slots[compiled.slot_ids["features"]].shape == (8, spec.d_model)


@pytest.mark.parametrize("head_shape", [(3,), (2, 3)])
def test_rmsnorm_covers_all_heads_and_deferred_peaks(head_shape):
    from selkie import Qwen4Config, compile_model_metal4, qwen4_mtp
    from selkie.ir import TensorSpec

    model = qwen4_mtp(Qwen4Config.tiny())
    base = next(op for op in model.pre_ops if op.inputs == ("features",))
    shape = (1, 4, *head_shape, 64)
    out = TensorSpec("heads", "bf16", shape)
    peaks = TensorSpec("peaks", "u32", shape[:-1])
    attrs = tuple(sorted(dict(base.attrs, dim=64, defer_peak=True).items()))
    extra = replace(base, op_id="heads", weights=(), outputs=(out, peaks), attrs=attrs)
    gated = replace(extra, op_id="gated", inputs=("heads", "features"),
                    attrs=tuple(sorted(dict(attrs, gate="sigmoid", defer_peak=False).items())),
                    outputs=(replace(out, name="gated_heads"),))
    model = replace(model, pre_ops=(extra, gated, *model.pre_ops))
    plan = compile_model_metal4(model, enabled_rules=(), buckets=(4,)).execution_plan
    ops = [o for e in plan.epochs for o in e.ops]
    features = next(s for s in plan.slots if s.name == "features")
    stride = features.nbytes // (8 * np.dtype("uint16").itemsize)
    width = np.prod(shape[2:])
    full_width = np.prod(base.outputs[0].shape[2:])
    assert stride == max(width, full_width)
    norm, full = [o for o in ops if o.op_id.startswith("selkie_rmsnorm")
                  and o.bindings[0].slot_id == features.slot_id]
    assert norm.grid == (np.prod(head_shape), 4, 1)
    for op, output_width in ((norm, width), (full, full_width)):
        src = next(k.msl_source for k in plan.kernels if k.kernel_id == op.kernel_id)
        assert f"uint src_base=tg.y*{stride}u" in src
        assert src.count("src[src_base+i]") == 2
        assert f"uint base=tg.y*{output_width}u" in src
    gate = next(o for o in ops if o.op_id.startswith("selkie_rmsnorm")
                and o.bindings[1].slot_id == features.slot_id)
    src = next(k.msl_source for k in plan.kernels if k.kernel_id == gate.kernel_id)
    assert f"uint src_base=tg.y*{width}u" in src
    assert f"uint gate_base=tg.y*{stride}u" in src and "gate[gate_base+i]" in src
    peak = next(o for o in ops if o.op_id.startswith("selkie_norm_peak"))
    assert peak.grid == (4, np.prod(head_shape), 1)


def test_atomic_scratch_zeroes_only_uninitialized_ranges_once():
    from selkie.lower.execution_plan import FillNode
    from selkie.tests.test_metal4_runner import _capture, _sibling

    first = _sibling("seed", outputs=(("sum", 0, 0, 16),))
    add = _sibling("add", atomic_slots=(("sum", 0, 0),))
    again = replace(add, op_id="again")
    plan = _capture(first, add, again, temps={"sum": 64})
    fills = [(e.epoch_id, o) for e in plan.epochs for o in e.ops if isinstance(o, FillNode)]
    assert len(fills) == 1
    when, clear = fills[0]
    assert (clear.offset, clear.nbytes, clear.value) == (16, 48, 0)
    assert when < next(e.epoch_id for e in plan.epochs if any(o.op_id == "add" for o in e.ops))


def test_atomic_scratch_overlapping_arguments_share_one_initialization():
    from selkie.lower.execution_plan import FillNode
    from selkie.tests.test_metal4_runner import _capture, _sibling

    add = _sibling("sum", atomic_slots=(("x", 0, 0, 32), ("x", 16, 1, 32)))
    plan = _capture(add, temps={"x": 48})
    fills = [op for e in plan.epochs for op in e.ops if isinstance(op, FillNode)]
    assert sum(o.nbytes for o in fills) == 48
    assert plan.epochs[0].ops == tuple(fills)


def test_overlay_cannot_be_bypassed_by_direct_dispatch():
    from selkie import compile_model_metal4
    from selkie.backends.metal4.qwen4_plan import Qwen4Ctrl, _control
    from selkie.tests.test_models_m2 import _fixture
    from selkie.tests.test_qwen4_direct_m4 import _HostOracle

    model = _decoder()
    ext = _HostOracle()
    compiled = compile_model_metal4(model, _batch_deployment(3), weights=_fixture(model), ext=ext)
    with compiled.open_episode() as ep:
        rcb = _control(ep, (1, 2, 3))
        assert rcb.anc[:3] == (-1, 0, 0)
        chain = replace(rcb, anc=(-1, 0, 1, *rcb.anc[3:]), tree_depth=2, kv_span=3,
                        row_pos=(0, 1, 2, *rcb.row_pos[3:]), tree_mask=(1, 3, 7, *rcb.tree_mask[3:]))
        with pytest.raises(ValueError, match="parent"):
            ep.dispatch("target_verify", chain, Qwen4Ctrl(), False)
        assert not ext.submissions


def test_counter_reuse_starts_from_an_independently_cleared_range():
    from selkie.lower.execution_plan import FillNode, LaunchNode
    from selkie.tests.test_metal4_runner import _capture, _sibling

    a = _sibling("first", atomic_slots=(("slab", 0, 0, 256),))
    b = _sibling("second", atomic_slots=(("slab", 128, 0, 128),))
    plan = _capture(a, b, slab=True)
    fresh = set()
    for epoch in plan.epochs:
        for op in epoch.ops:
            if isinstance(op, FillNode):
                assert op.value == 0
                fresh.update((op.slot_id, i) for i in range(op.offset, op.offset + op.nbytes, 128))
            if isinstance(op, LaunchNode):
                counter, = op.bindings
                for i in range(counter.byte_offset, counter.byte_offset + counter.nbytes, 128):
                    fresh.remove((counter.slot_id, i))


def test_counter_release_covers_every_private_election():
    from selkie.lower.execution_plan import FillNode, LaunchNode
    from selkie.tests.test_metal4_runner import _capture, _sibling

    plan = _capture(*(_sibling(name, atomic_slots=(("slab", 0, 0),)) for name in ("a", "b")),
                    slab=True, clear_ltw_after=True)
    released = {o.slot_id for o in plan.epochs[-1].ops if isinstance(o, FillNode)
                and o.value == 0 and o.offset == 0 and o.nbytes == plan.slots[o.slot_id].nbytes}
    assert {b.slot_id for e in plan.epochs for o in e.ops if isinstance(o, LaunchNode)
            for b in o.bindings} <= released


def test_counter_plain_write_retains_declared_slot_and_tail():
    from selkie.lower.execution_plan import LaunchNode
    from selkie.tests.test_metal4_runner import _capture, _sibling

    election = _sibling("a", atomic_slots=(("slab", 0, 0),))
    publish = _sibling("b", outputs=(("slab", 0, 0),))
    plan = _capture(election, publish, slab=True)
    output, = next(o.bindings for e in plan.epochs for o in e.ops
                   if isinstance(o, LaunchNode) and o.op_id == "b")
    assert output.slot_id == plan.ltw_slab_slot
    assert output.nbytes in (0, 256)


def test_engine_round_buffer_rebinding_and_result_exports(engine_model):
    with engine_model.open_episode() as ep:
        released = np.ones((3,), dtype=np.float32)
        ep.round_temps["round"] = released
        ep.round_temps["round"] = np.ones_like(released)
        result = engine_model.prefill(ep, [4, 5])
        results = (result.logits, result.wide_hidden, result.mtp_logits, result.mtp_wide_hidden)
        assert all(a.any() for a in results)
    assert ep.receipt.all_bitwise_zero
    for handle in (released, *results):
        assert not handle.view(np.uint8).any()


def test_engine_numpy_reference_precision_and_requested_q4_precision(engine_model):
    from selkie.backends.metal4_nax.qwen4_engine import Qwen4Engine
    from selkie.pack import pack_q4_g64

    # The NumPy reference preserves the original FP32 bottleneck. Callers
    # requesting FP16 get the same input rounding as the device path.
    model = Qwen4Engine(engine_model.config, engine_model.weights, q4_act_dtype="float16")
    w = pack_q4_g64(np.ones((1, 64), np.float32))
    x = np.full((1, 64), 1.0004, np.float32)
    np.testing.assert_allclose(engine_model._linear(x, w, raw=True), x.sum(axis=-1, keepdims=True),
                               rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(model._linear(x, w, raw=True), [[64.]], rtol=1e-5, atol=1e-5)


def test_cuda_deployment_graph_wipes_every_activation():
    from selkie.backends.cuda_cute.graph_runner import (
        CudaGraphSession, MockCudaGraphDriver, build_cuda_graph_plan,
    )
    from selkie.dsl import DeploymentOverlay
    from selkie.lower.dsl import lower_overlay_to_target
    from selkie.models import llama3_8b

    model = llama3_8b(layers=1, max_verify_m=4, max_len=64)
    report = lower_overlay_to_target(model, DeploymentOverlay(), "h100_sm90", ctx=16)
    spans, clears, rcb = report.cuda_storage
    assert len(spans) == 25 and ("logits", 0, 2_052_096) in spans
    graph = build_cuda_graph_plan(report, arch="sm90")
    assert graph.wipe_spans == spans
    assert graph.rcb_slot == rcb
    assert tuple((n.dst_slot, n.offset, n.nbytes) for n in graph.nodes if n.op_id == "ltw_clear") == clears
    buffers = {name: np.full(size, 0xa5, np.uint8) for name, _, size in spans}
    session = CudaGraphSession(graph, driver=MockCudaGraphDriver(), episode_buffers=buffers)
    session.open_episode()
    receipt = session.close_episode()
    assert receipt.passed and receipt.wiped_slots == len(spans)
    assert receipt.wiped_bytes == sum(size for _, _, size in spans)
    assert all(not data.any() for data in buffers.values())


def test_metal_counter_generations_share_one_slab_across_buckets():
    from selkie.backends.metal4 import Metal4Runner
    from selkie.backends.metal4.buckets import capture_graph_to_execution_plan
    from selkie.lower.execution_plan import BufferSlot, LaunchNode, StorageClass
    from selkie.tests.test_metal4_runner import _Metal, _sibling

    slots = (BufferSlot(0, "rcb", StorageClass.CTRL_IO, 256),
             BufferSlot(1, "out", StorageClass.CTRL_IO, 32),
             BufferSlot(2, "slab", StorageClass.LTW_SLAB, 256))
    increment = replace(_sibling("increment", atomic_slots=(("slab", 128, 0),)),
                        msl_source="kernel void increment() {}")

    def capture(width, *ops):
        return capture_graph_to_execution_plan(width, ops, slots, {}, rcb_slot=0, out_slot=1,
                                               ltw_slab_slot=2, clear_ltw_after=True)

    narrow = capture(1, increment)
    wide = capture(4, increment, replace(increment, op_id="again"))
    runner = Metal4Runner(ext=_Metal())
    compiled = runner.compile_buckets((narrow, wide))
    buckets = compiled.handle.buckets
    assert buckets[1]["slots"] == buckets[4]["slots"]
    assert len(buckets[1]["slots"]) == len(slots)
    assert buckets[1]["slots"][2]["nbytes"] == 512
    for bucket in buckets.values():
        for epoch in (bucket["epochs"][0], bucket["epochs"][-1]):
            fill, = epoch["ops"]
            assert (fill["slot_id"], fill["offset"], fill["nbytes"], fill["value"]) == (2, 0, 512, 0)
    assert narrow.wipe_slots == wide.wipe_slots == (0, 1, 2)
    assert [(b.slot_id, b.byte_offset) for e in wide.epochs for o in e.ops
            if isinstance(o, LaunchNode) for b in o.bindings] == [(2, 128), (2, 384)]
    for epoch in (wide.epochs[0], wide.epochs[-1]):
        fill, = epoch.ops
        assert (fill.slot_id, fill.offset, fill.nbytes, fill.value) == (2, 0, 512, 0)
