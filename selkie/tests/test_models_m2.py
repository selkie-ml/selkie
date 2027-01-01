"""Logical model, storage, quantization and reference-math regression tests."""
from collections import Counter
from dataclasses import replace
from math import prod
from types import SimpleNamespace
import weakref

import numpy as np
import pytest
from selkie.tests.graphs import stencil_block

from selkie.contracts import OrderPolicy, VerificationError
from selkie.ir import (Allocation, DeltaJournalLayout, ModelSpec, OpNode,
                       TensorSpec, WeightPack, WeightSpec, WipeSpan)
from selkie.models import (Qwen4Config, build_model_spec, shortlist_decoder, sparse_decoder,
                           llama3_8b, qwen3_30b_a3b, qwen4_35b_a3b, qwen4_speculative_pair)
from selkie.numeric import bf16_fence_np as bf
from selkie.numpy_ref import (
    eval_numpy, eval_numpy_outputs, eval_op, ref_gated_deltanet_chunked,
    ref_gated_deltanet_commit_journal, ref_gated_deltanet_step,
    ref_gated_deltanet_verify_journal, ref_hyper_connection_inject,
    ref_hyper_connection_read,
    ref_rmsnorm, ref_sparse_indexer_attention, ref_sparse_indexer_indices,
)
from selkie.ops import (CATALOG, OP_ATTR_SCHEMAS, V1_OP_ATTR_SCHEMAS, OpKind,
                        normalize_op_attrs)
from selkie.pack import pack_q4_g64, repack_weights, unpack_q4_g64
from selkie.verifier import (build_episode_storage_plan, verify_static_isolation,
                             verify_episode_storage_plan, verify_model_spec, verify_speculative_pair)


def _weights(model):
    return {w.name: w for pack in model.weight_packs for w in pack.weights}


def _ops(model, kind):
    return [op for op in model.ops if op.op is kind]


def test_schema_normalization_and_canonical_order():
    assert len(CATALOG) == 38 and len(V1_OP_ATTR_SCHEMAS) == 20
    assert CATALOG["nax_i4"] == replace(CATALOG["nax_i8"], name="nax_i4")
    spec = shortlist_decoder(max_len=16, max_verify_m=2)
    verify_model_spec(spec)
    def legacy(op):
        return tuple((k, v) for k, v in op.attrs if k in V1_OP_ATTR_SCHEMAS[op.op])
    for op in spec.ops:
        assert normalize_op_attrs(op.op, legacy(op), 1).keys() == OP_ATTR_SCHEMAS[op.op]
    norm = _ops(spec, OpKind.RMSNorm)[-1]
    attrs = normalize_op_attrs(norm.op, legacy(norm), 1)
    assert (attrs["scale_offset"], attrs["group_size"], attrs["gate"], attrs["bf16_before_scale"]) == (
        0., 0, "none", False)
    with pytest.raises(VerificationError):
        verify_model_spec(replace(spec, post_ops=(replace(norm, attrs=legacy(norm)), *spec.post_ops[1:])))
    toy = llama3_8b(layers=1, d_model=64, n_heads=2, head_dim=32, kv_heads=1, ffn_dim=64, vocab=96)
    assert toy.schema_version == 2
    first = toy.pre_ops[0]
    for attrs in (first.attrs[::-1], first.attrs[:-1], first.attrs + first.attrs[:1]):
        with pytest.raises(VerificationError):
            verify_model_spec(replace(toy, pre_ops=(replace(first, attrs=attrs), *toy.pre_ops[1:])))


@pytest.mark.parametrize("name,layers", [
    ("llama", 32), ("llama3", 32), ("llama3_8b", 32),
    ("qwen3", 48), ("qwen3_30b_a3b", 48), ("qwen4", 40), ("qwen4_35b_a3b", 40), ("qwen4_mtp", 1),
])
def test_builders(name, layers):
    model = build_model_spec(name, max_len=16, max_verify_m=2)
    assert len(model.visits) == layers
    verify_model_spec(model)
    assert hash(model) == hash(build_model_spec(name, max_len=16, max_verify_m=2))


def test_full_llama_and_qwen3():
    llama = llama3_8b()
    verify_model_spec(llama)
    rope = _ops(llama, OpKind.PositionalEncode)
    assert len(rope) == 64
    assert all(dict(op.attrs)["theta"] == 500000. and
               dict(op.attrs)["scaling"] == (8., 1., 4., 8192) for op in rope)
    assert sum(dict(op.attrs)["op"] == "swiglu" for op in _ops(llama, OpKind.ElementwiseAct)) == 32
    model = qwen3_30b_a3b()
    proof = verify_static_isolation(model)
    assert sum(dict(op.attrs)["per_head"] for op in _ops(model, OpKind.RMSNorm)) == 96
    assert len(_ops(model, OpKind.GroupedMoE)) == 48
    for op in _ops(model, OpKind.TopKRouter):
        p = dict(op.attrs)
        assert (p["E"], p["K"], p["norm"]) == (128, 8, "softmax")
    size = proof.episode_slot_bytes
    for w in _weights(model).values():
        if w.codec == "q4_g64":
            assert w.scale_dtype == "float16"
            size += prod(w.shape) // 64 * 36
        elif w.name.endswith("router.weight"):
            assert w.codec == "f32"
            size += prod(w.shape) * 4
        else:
            assert w.codec == "bf16"
            size += prod(w.shape) * 2
    assert size / 1e9 == pytest.approx(17.6, abs=.1)
    assert size / 2**30 <= 22.5


@pytest.mark.parametrize("codec,mib", [("bf16", 152.2), ("fp8", 108.2)])
def test_qwen4_pair(codec, mib):
    pair = qwen4_speculative_pair(kv_codec=codec)
    verify_speculative_pair(pair)
    target, draft = pair.target, pair.draft
    assert len(pair.shared_weights) == 2
    indices = [v.visit_id for v in target.visits if any(op.op is OpKind.SparseIndexerAttention for op in v.ops)]
    assert indices == list(range(3, 40, 4))
    assert len(_ops(target, OpKind.GatedDeltaNet)) == 30
    assert len(_ops(target, OpKind.GroupedMoE)) == 40
    assert len(_ops(draft, OpKind.SparseIndexerAttention)) == 1
    assert all(dict(op.attrs)["norm"] == "softmax_topk" for op in _ops(target, OpKind.TopKRouter))
    hc = Counter(dict(op.attrs)["mode"] for op in _ops(target, OpKind.HyperConnection))
    assert hc == dict(init=1, read=80, inject=80, final=1)
    assert not any(w.placement == "host_ram" for w in _weights(target).values())
    pre = [dict(op.attrs) for op in draft.pre_ops if op.op is OpKind.RMSNorm]
    assert sorted((p["dim"], p["group_size"], p["scale_offset"]) for p in pre) == [(2048, 0, 1.), (8192, 0, 1.)]
    slots = [s for s in target.state_slots + draft.state_slots if s.lifetime == "episode"]
    assert len(slots) == 99
    assert Counter(s.kind for s in slots) == dict(delta_state=30, conv_hist=30, kv_linear=11,
        index_blocks=11, index_raw=11, recurrent=2, sequence_length=2, rng=2)
    assert sum(s.nbytes for s in slots) / 2**20 == pytest.approx(mib, abs=.06)
    layout = DeltaJournalLayout()
    assert layout.bytes_per_candidate() == 741120 and layout.total_bytes(4) == 2964480
    for dtype, width in (("i64", 8), ("u64", 8), ("i16", 2), ("i8", 1)):
        assert replace(slots[0], dtype=dtype, shape=(2, 3)).nbytes == 6 * width


def test_pair_rejects_missing_or_mismatched_interfaces():
    pair = qwen4_speculative_pair(Qwen4Config.tiny())
    for change in (dict(target_hidden="tokens"), dict(shared_weights=(("missing", "missing"),)),
                   dict(draft=pair.target), dict(target=pair.draft)):
        with pytest.raises(VerificationError):
            verify_speculative_pair(replace(pair, **change))
    key = pair.shared_weights[0][1]
    packs = tuple(replace(p, weights=tuple(replace(w, scale_dtype="float16") if w.name == key else w
                                           for w in p.weights)) for p in pair.draft.weight_packs)
    with pytest.raises(VerificationError):
        verify_speculative_pair(replace(pair, draft=replace(pair.draft, weight_packs=packs)))


@pytest.mark.parametrize("model,kinds", [
    (stencil_block, {"conv_hist", "kv_ring"}),
    (sparse_decoder, {"kv_linear"}),
    (shortlist_decoder, {"kv_ring", "kv_linear", "ring_fifo", "cursor"}),
    (lambda: qwen4_35b_a3b(Qwen4Config.tiny()),
     {"kv_linear", "conv_hist", "delta_state", "index_blocks", "index_raw", "recurrent"}),
])
def test_commit_provenance(model, kinds):
    # Re-derive from SSA so stale explicit metadata cannot mask a provenance bug.
    spec = replace(model(), commit_bindings=())
    bindings = build_episode_storage_plan(spec).commit_bindings
    slots = {s.name: s.kind for s in spec.state_slots}
    commit = spec.post_ops[-1]
    seen = set()
    for binding in bindings:
        kind = slots[binding.slot]
        if kind in kinds - seen:
            seen.add(kind)
            for value in binding.values:
                bad = replace(commit, inputs=tuple(("selected" if value == "tokens" else "tokens") if x == value else x for x in commit.inputs))
                with pytest.raises(VerificationError):
                    verify_static_isolation(replace(spec, post_ops=(*spec.post_ops[:-1], bad)))
    assert seen == kinds
    # Correct type, wrong visit.
    group = [b for b in bindings if slots[b.slot] == slots[bindings[0].slot]]
    if len(group) < 2:
        group = [b for b in bindings if slots[b.slot].startswith("kv_")]
    a, b = group[:2]
    changed = tuple(b.values[0] if x == a.values[0] else x for x in commit.inputs)
    with pytest.raises(VerificationError):
        verify_model_spec(replace(spec, post_ops=(*spec.post_ops[:-1], replace(commit, inputs=changed))))


def test_storage_requires_complete_wipes_and_valid_provenance():
    model = qwen4_35b_a3b(Qwen4Config.tiny())
    scratch = Allocation("scratch", "device", 128, 16, "round_temp", True)
    plan = build_episode_storage_plan(model, extra_allocations=(scratch,), host_staging_bytes=32768)
    assert any(a.space == "host_ram" and a.nbytes == 32768 for a in plan.allocations)
    first, *rest = plan.episode_wipe
    left, right = replace(first, stop=1), replace(first, start=1)
    verify_episode_storage_plan(model, replace(plan, episode_wipe=(right, *rest, left)))
    for change in (dict(episode_wipe=(replace(right, start=2), left, *rest)),
                   dict(episode_wipe=(replace(first, stop=first.stop + 1), *rest)),
                   dict(episode_wipe=(*plan.episode_wipe, WipeSpan("unknown", 0, 1))),
                   dict(round_wipe=plan.round_wipe[:-1]), dict(commit_bindings=plan.commit_bindings[:-1])):
        with pytest.raises(VerificationError):
            verify_episode_storage_plan(model, replace(plan, **change))
    for extra in (replace(scratch, alias_group=first.allocation), replace(scratch, lifetime="static"),
                  replace(scratch, name=next(iter(_weights(model))))):
        with pytest.raises(VerificationError):
            build_episode_storage_plan(model, extra_allocations=(extra,))
    forged = replace(plan.commit_bindings[0], producer="tokens")
    with pytest.raises(VerificationError):
        verify_model_spec(replace(model, commit_bindings=(forged, *plan.commit_bindings[1:])))


def _delta_data(m, dtype):
    random = np.random.default_rng(45)
    def sample(*shape):
        return random.normal(size=shape).astype(dtype)
    return (sample(2, 4, 5, 3), sample(2, m, 2, 3), sample(2, m, 2, 3), sample(2, m, 4, 5),
            sample(2, m, 4), sample(2, m, 4), sample(4), sample(4))


def _sequential(state, args, path):
    ys = []
    for i in path:
        y, state = ref_gated_deltanet_step(state, *(a[:, i] for a in args[:5]), *args[5:])
        ys.append(y)
    return np.stack(ys, 1), state


@pytest.mark.parametrize("parents,paths", [
    (None, [list(range(a)) for a in range(1, 5)]),
    ([-1, 0, 0, 1], [[0], [0, 1], [0, 2], [0, 1, 3]]),
])
def test_delta_journal_exact_rollback(parents, paths):
    state, *args = _delta_data(4, np.float32)
    before = state.copy()
    y, journal = ref_gated_deltanet_verify_journal(state, *args, parents=parents)
    assert journal["k_hat"].shape == (2, 4, 2, 3)
    assert journal["u"].shape == (2, 4, 4, 5) and journal["gamma"].shape == (2, 4, 4)
    for path in paths:
        expected_y, expected_state = _sequential(state, args, path)
        replay = ref_gated_deltanet_commit_journal(state, journal, [path, path])
        np.testing.assert_array_equal(expected_state, replay)
        np.testing.assert_allclose(expected_y, y[:, path], atol=1e-6)
    np.testing.assert_array_equal(before, state)
    with pytest.raises(ValueError):
        ref_gated_deltanet_commit_journal(state, journal, [[1], [0]])


@pytest.mark.parametrize("dtype,tol", [(np.float64, 1e-12), (np.float32, 1e-4)])
def test_delta_wy_asymmetric_with_partial_chunk(dtype, tol):
    state, *args = _delta_data(69, dtype)
    expected = _sequential(state, args, range(69))
    actual = ref_gated_deltanet_chunked(state, *args, dtype=dtype)
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b, atol=tol, rtol=0)


@pytest.mark.parametrize("length", [*range(2047, 2054), 4096])
def test_sparse_boundary_and_interleaved_gate(length):
    scores = np.zeros(length // 4, np.float32)
    blocks, ids = ref_sparse_indexer_indices(scores, length)
    np.testing.assert_array_equal(blocks, np.arange(min(512, length // 4)))
    assert len(set(ids)) == len(ids) == min(length, 2048 + length % 4)
    assert ids.max() < length and (len(ids) < length) == (length >= 2052)
    if length > 2051:
        scores[-1] = 1.
        best, _ = ref_sparse_indexer_indices(scores, length)
        np.testing.assert_array_equal(best, [len(scores) - 1, *range(511)])

    # With uniform attention, exactly one cached token contributes a nonzero value.
    kv = np.zeros((1, 2, length, 1, 2), np.float32)
    kv[0, 1, 0] = 2.
    qg = np.array([[[[0., 0., 1., -1.], [0., 0., -2., 3.]]]], np.float32)
    x = np.zeros((1, 1, 2), np.float32)
    w = np.zeros(2, np.float32)
    out, *_ = ref_sparse_indexer_attention(
        qg, x, x, x, x, w, w, w, w, kv, np.zeros((1, 1024, 2), np.float32),
        np.zeros((1, 3, 2), np.float32), length - 1, H=2, KV=1, HD=2,
        index_heads=1, index_dim=2, rope_dim=2)
    expected = 2. / (1 + np.exp(-qg[..., 2:])) / len(ids)
    np.testing.assert_allclose(out, expected.reshape(1, 1, 4), rtol=1e-5)


def test_router_activation_dot_and_partial_rope():
    logits = np.array([[0., -110., -105.], [1., 1., 1.]], np.float32)
    router = OpNode("router", OpKind.TopKRouter, ("x",),
                    (TensorSpec("ids", "i32", (2, 2)), TensorSpec("p", "f32", (2, 2))),
                    attrs=(("E", 3), ("K", 2), ("lpt", False), ("norm", "softmax_topk"), ("scale", 1.)))
    result = eval_op(router, {"x": logits})
    np.testing.assert_array_equal(result["ids"], [[0, 2], [0, 1]])
    np.testing.assert_allclose(result["p"], [[1., 0.], [.5, .5]], atol=1e-7)
    roots = OpNode("roots", OpKind.ElementwiseAct, ("x",), (TensorSpec("y", "f32", (3,)),),
                   attrs=(("gate_cap", 0.), ("op", "signed_sqrt"), ("up_cap", 0.)))
    np.testing.assert_allclose(eval_op(roots, {"x": [-4., 0., 1e-9]})["y"], [-2., 0., .001])
    dot = OpNode("dot", OpKind.RowReduce, ("q", "k"), (TensorSpec("y", "f32", (2,)),),
                 order=OrderPolicy.ORDERED, attrs=(("monoid", "dot"), ("order", "ordered")))
    np.testing.assert_allclose(eval_op(dot, {"q": logits, "k": -logits})["y"], -(logits**2).sum(-1))
    x = np.arange(8, dtype=np.float32).reshape(1, 1, 8)
    rope = OpNode("rope", OpKind.PositionalEncode, ("x", "position"), (TensorSpec("y", "f32", x.shape),),
                  attrs=(("head_dim", 4), ("mode", "rope"), ("q_scale", 1.), ("rotary_dim", 2),
                         ("scaling", 1.), ("theta", 1e7)))
    out = eval_op(rope, dict(x=x, position=1))["y"].reshape(2, 4)
    expected = x.copy().reshape(2, 4)
    c, s = np.cos(1.), np.sin(1.)
    expected[:, :2] = expected[:, :2] @ [[c, s], [-s, c]]
    np.testing.assert_allclose(out, expected, atol=1e-6)


def test_grouped_gated_rmsnorm_and_hyperconnection():
    x = np.array([[[2., -4., 6., 1.]]], np.float32)
    rows = x.reshape(1, 1, 2, 2)
    norm = (rows / np.sqrt((rows**2).mean(-1, keepdims=True) + 1e-6)).reshape(x.shape)
    for w in (np.arange(4, dtype=np.float32), np.array([.12, -.7], np.float32)):
        scale = np.resize(w, 4)
        np.testing.assert_allclose(ref_rmsnorm(x, w, group_size=2, scale_offset=1.), norm * (scale + 1))
        actual = ref_rmsnorm(x, w, group_size=2, gate=x, bf16_before_scale=True)
        np.testing.assert_allclose(actual, bf(bf(scale * bf(norm)) / (1 + np.exp(-x))), atol=1e-5)
    z = np.zeros((2, 4), np.float32)
    read, alpha = ref_hyper_connection_read(x, np.zeros(4), z, z.T, z, C=2)
    np.testing.assert_allclose(read, norm.reshape(1, 1, 2, 2).mean(-2) * .5)
    np.testing.assert_allclose(alpha, 1.)
    np.testing.assert_allclose(ref_hyper_connection_inject(x, alpha, read), x + np.tile(read, 2))


@pytest.mark.parametrize("dtype,width", [(np.float16, 36), (np.float32, 40)])
def test_affine_storage_and_repacking(dtype, width):
    x = np.random.default_rng(0).normal(size=(2, 129, 128)).astype(np.float32)
    x[0, 0] = -3.25
    x[0, 1] = np.arange(128) % 16 - 8
    x[0, 2:4] += 1000
    x[0, 4:6] -= 10000
    with np.errstate(all="raise"):
        words, s, b = pack_q4_g64(x, scale_dtype=dtype)
    assert words.dtype == np.uint32 and s.dtype == b.dtype == dtype
    assert sum(a.nbytes for a in (words, s, b)) == width * x.size // 64
    assert not words[0, 0].any() and not s[0, 0].any() and np.all(b[0, 0] == -3.25)
    assert words[0, 1, :2].tolist() == [0x76543210, 0xfedcba98]
    y = unpack_q4_g64(words, s, b)
    np.testing.assert_array_equal(y[0, :2], x[0, :2])
    np.testing.assert_array_equal(y, unpack_q4_g64(*pack_q4_g64(y, scale_dtype=dtype)))
    np.testing.assert_array_equal(unpack_q4_g64(words, s) + b.astype(np.float32).repeat(64, -1), y)
    lookup = OpNode("lookup", OpKind.EmbeddingLookup, ("tokens",), (TensorSpec("y", "f32", (2, 128)),),
                    ("table",), attrs=(("codec", "q4_g64"), ("d", 128), ("vocab", 129)))
    result = eval_op(lookup, dict(tokens=[1, 128]), dict(table=(words[0], s[0], b[0])))
    np.testing.assert_array_equal(result["y"], y[0, [1, 128]])


@pytest.mark.parametrize("arch", [None, "apple9", "apple10", "sm80", "v5e", "v6e"])
def test_streaming_arena_releases_each_input(arch):
    descriptors = (WeightSpec("a", (5, 64), "q4_g64", 64, "float16"),
                   WeightSpec("b", (5, 64), "q4_g64", 64, "float32"),
                   WeightSpec("host", (7, 2), "bf16", repack_role="ple_table", placement="host_ram"))
    spec = ModelSpec("stream", 8, 64, 1, 4, 1, (WeightPack(0, "head_embed", descriptors),), (), (), (), ())
    refs = []
    class Arena:
        def put(self, name, arrays):
            assert arrays[1].dtype == (np.float16 if name == "a" else np.float32)
            refs.append(weakref.ref(arrays[0]))

        def put_host(self, name, arrays):
            assert name == "host" and arrays[0].dtype == np.uint16
            refs.append(weakref.ref(arrays[0]))

        def seal(self):
            assert len(refs) == 3 and all(ref() is None for ref in refs)

    def load(name):
        assert all(ref() is None for ref in refs)
        if name == "host":
            return np.zeros((7, 2), np.uint16)
        return pack_q4_g64(np.arange(320).reshape(5, 64), scale_dtype=np.float16 if name == "a" else np.float32)

    profile = None if arch is None else SimpleNamespace(key=SimpleNamespace(arch=arch))
    source = load if arch else ((w.name, load(w.name)) for w in descriptors)
    repack_weights(spec, source, profile, Arena())


def _fixture(model):
    rng = np.random.default_rng(51)
    weights = {}
    for name, w in _weights(model).items():
        x = rng.normal(0., .045, w.shape).astype("f4")
        if name.endswith("static_ids"):
            x = np.arange(w.shape[0], dtype="f4")
        if w.codec == "q4_g64":
            x = pack_q4_g64(x)
        weights[name] = x
    return weights


def _empty(model):
    types = {"bf16": "f4", "fp8": "u1", "f32": "f4", "i64": "i8", "u64": "u8", "i32": "i4"}
    return {s.name: np.zeros(s.shape, types.get(s.dtype, s.dtype)) for s in model.state_slots
            if s.lifetime == "episode"}


def _input(tokens, pos=0, active=None):
    return dict(tokens=np.array([tokens], np.int32), position=pos,
                ancestors=np.arange(len(tokens)) - 1, active_M=len(tokens) if active is None else active)


@pytest.mark.parametrize("builder,options", [
    (sparse_decoder, dict(tiny=True)), (shortlist_decoder, dict(tiny=True)),
    (llama3_8b, dict(layers=2, d_model=64, n_heads=2, head_dim=32, kv_heads=1, ffn_dim=128, vocab=96)),
    (qwen3_30b_a3b, dict(layers=2, d_model=64, n_heads=2, head_dim=32, kv_heads=1,
                         experts=4, top_k=2, expert_dim=64, vocab=96)),
])
def test_toy_decoder_graph(builder, options):
    model = builder(max_len=8, max_verify_m=2, **options)
    weights = _fixture(model)
    result, extra = eval_numpy_outputs(model, weights, _input([4, 6]), _empty(model), extra_outputs=("logits",))
    assert extra["logits"].shape == (1, 2, model.vocab) and np.isfinite(extra["logits"]).all()
    assert 0 <= result["output_ids"][0, 0] < model.vocab


@pytest.mark.parametrize("codec", ["bf16", "fp8"])
def test_toy_target_draft_incremental_and_atomic_commit(codec):
    config = Qwen4Config.tiny(kv_codec=codec)
    pair = qwen4_speculative_pair(config)
    verify_speculative_pair(pair)
    model = pair.target
    weights = _fixture(model)
    # Force greedy selection of token zero so all four rows can be committed.
    weights["lm_head"].fill(0)
    state = _empty(model)
    inputs = _input([7, 0, 0, 0])
    result, extra = eval_numpy_outputs(model, weights, inputs, state, extra_outputs=(pair.target_hidden,))
    np.testing.assert_array_equal(result["output_ids"], np.zeros((1, 4)))
    wide = extra[pair.target_hidden]
    assert wide.shape == (1, 4, config.d_model * config.streams) and np.isfinite(wide).all()
    assert np.any(wide)
    assert state["target.lengths"].item() == 4
    np.testing.assert_allclose(state["target.wide_hidden"].reshape(1, -1), wide[:, -1])
    incremental = _empty(model)
    for pos, token in enumerate([7, 0, 0, 0]):
        one = _input([token, -1, -1, -1], pos, active=1)
        _, hidden = eval_numpy_outputs(model, weights, one, incremental, extra_outputs=(pair.target_hidden,))
        np.testing.assert_allclose(hidden[pair.target_hidden][:, 0], wide[:, pos], atol=5e-3)
    for key, array in state.items():
        np.testing.assert_allclose(incremental[key], array, atol=5e-3)
    draft_weights = _fixture(pair.draft)
    for source, target in pair.shared_weights:
        draft_weights[target] = weights[source]
    draft_inputs = {**inputs, pair.draft_hidden: wide}
    draft_state = _empty(pair.draft)
    ids = eval_numpy(pair.draft, draft_weights, draft_inputs, draft_state)
    np.testing.assert_array_equal(ids["output_ids"], result["output_ids"])
    # Failure on the last write must leave even the earliest journal unapplied.
    damaged = _empty(model)
    damaged["target.lengths"][0, 0] = 1
    with pytest.raises(ValueError):
        eval_numpy(model, weights, inputs, damaged)
    assert all(not a.any() for k, a in damaged.items() if k != "target.lengths")


def test_grouped_norm_verifier_and_extended_execution_modes():
    attrs = dict(dim=8, eps=1e-6, group_size=4, gate="sigmoid", scale_offset=1.,
                 rot128=False, defer_peak=False, per_head=False, bf16_before_scale=False)
    y = TensorSpec("normalized", "f32", (1, 2, 8))
    norm = OpNode("norm", OpKind.RMSNorm, ("x", "q"), (y,), ("w",), attrs=tuple(sorted(attrs.items())))
    def spec(width, node=norm):
        pack = WeightPack(0, "head_embed", (WeightSpec("w", (width,), "bf16"),))
        return ModelSpec("grouped", 16, 8, 1, 4, 2, (pack,), (), (), (), (node,), schema_version=2)

    verify_model_spec(spec(4))
    verify_model_spec(spec(8))
    for invalid in (spec(3), spec(8, replace(norm, inputs=("x",))),
                    spec(8, replace(norm, attrs=tuple(sorted(dict(attrs, group_size=3).items()))))):
        with pytest.raises(VerificationError):
            verify_model_spec(invalid)
    for mode in ("tpu_pipeline", "tpu_ici_overlap"):
        epoch = OpNode("epoch", OpKind.RegionEpoch, ("x",), (y,),
                       attrs=(("disjoint_effects", True), ("mode", mode)))
        verify_model_spec(spec(4, epoch))
    join = OpNode("join", OpKind.JoinReduce, ("x", "q"), (y,),
                  attrs=(("fanin", 2), ("mode", "vmem_fuse"), ("slots", 1)))
    verify_model_spec(spec(4, join))


def test_quantized_tree_commits_only_the_selected_branch():
    model = qwen4_35b_a3b(Qwen4Config.tiny(codec="q4_g64", budget=4))
    weights = _fixture(model)
    weights["lm_head"] = pack_q4_g64(np.zeros(_weights(model)["lm_head"].shape, np.float32))
    state, chain = _empty(model), _empty(model)
    # Start just before a block boundary. The rejected sibling must never
    # participate in the next block's mean or in the rolling token suffix.
    for cache in (state, chain):
        eval_numpy(model, weights, _input([5, 0, -1, -1], active=2), cache)
    tree = _input([8, 9, 0, 0], pos=2)
    tree["ancestors"] = np.array([-1, 0, 0, 2])
    result = eval_numpy(model, weights, tree, state)
    np.testing.assert_array_equal(result["output_ids"], [[0, 0, 0, -1]])
    eval_numpy(model, weights, _input([8, 0, 0, -1], pos=2, active=3), chain)
    for key in state:
        np.testing.assert_allclose(state[key], chain[key], atol=5e-3, err_msg=key)
    assert state["target.lengths"].item() == 5
    assert np.any(state["l3.index_blocks"][:, 0]) and np.any(state["l3.index_raw_tail"][:, 0])
    assert not np.any(state["l3.index_raw_tail"][:, 1:])
