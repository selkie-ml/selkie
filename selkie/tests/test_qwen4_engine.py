"""NumPy and optional Metal Qwen4 checks using generated weights and local shards."""
from dataclasses import asdict
import json
from unittest.mock import Mock

import numpy as np
import pytest

from selkie.backends.metal4_nax import qwen4_engine as engine
from selkie.backends.metal4_nax.emit_generalized import run_softmax_topk_router
from selkie.backends.metal_common.runtime import metal_available
from selkie.ir import DeltaJournalLayout
from selkie.models.qwen4 import Qwen4Config, qwen4_speculative_pair
from selkie.numeric import bf16_fence_np
from selkie.numpy_ref import (
    eval_numpy_outputs, ref_sparse_indexer_attention, ref_sparse_indexer_indices,
)
from selkie.pack import pack_q4_g64, unpack_q4_g64
from selkie.target import SYNTHETIC_M5U_PROFILE


@pytest.fixture(scope="module")
def tensors():
    rng = np.random.default_rng(51)
    pair = qwen4_speculative_pair(Qwen4Config.tiny())

    def generate(spec):
        return {w.name: bf16_fence_np(rng.normal(0, .045, w.shape))
                for pack in spec.weight_packs for w in pack.weights}

    target, draft = generate(pair.target), generate(pair.draft)
    for _, name in pair.shared_weights:
        del draft[name]
    return target, draft


def _engine(c, tensors, *, xp=np, **kwargs):
    weights = engine.load_qwen4_weights_from_mapping(c, *tensors, xp=xp)
    return engine.Qwen4Engine(c, weights, xp=xp, **kwargs)


@pytest.fixture(scope="module")
def decoder(tensors):
    return _engine(Qwen4Config.tiny(), tensors)


def _reference_weights(spec, weights):
    # Pack directly from the input checkpoint, before norm folding or gate fusion.
    return {w.name: pack_q4_g64(weights[w.name])
            if w.codec == "q4_g64" and w.name != "embed_tokens" and ".ple." not in w.name
            else weights[w.name] for pack in spec.weight_packs for w in pack.weights}


def _reference(spec, weights, tokens, features=None):
    weights = _reference_weights(spec, weights)
    types = {"bf16": "f4", "f32": "f4", "i64": "i8", "i32": "i4"}
    state = {s.name: np.zeros(s.shape, types.get(s.dtype, s.dtype))
             for s in spec.state_slots if s.lifetime == "episode"}
    # One live row per call lets us teacher-force arbitrary prompt tokens.
    outputs = []
    for i, token in enumerate(tokens):
        inputs = dict(tokens=np.array([[token, -1, -1, -1]], np.int32),
                      position=i, active_M=1, ancestors=np.arange(4) - 1)
        if features is not None:
            inputs["features"] = np.zeros((1, 4, features.shape[-1]), np.float32)
            inputs["features"][:, 0] = features[:, i]
        _, values = eval_numpy_outputs(spec, weights, inputs, state,
                                       extra_outputs=("logits", "wide_hidden"))
        outputs.append(values)
    logits, wide = (np.stack([out[key][:, 0] for out in outputs], axis=1)
                    for key in ("logits", "wide_hidden"))
    return logits, wide, state


def _close(actual, expected, label=""):
    np.testing.assert_allclose(actual, expected, rtol=1e-2, atol=5e-3, equal_nan=False, err_msg=label)


def _host(xp, x):
    return np.asarray(x.astype(xp.float32))


def _check_values(xp, actual, expected, label=""):
    """Allow rounding differences in recomputed values while keeping IDs exact."""
    assert actual.dtype == expected.dtype, label
    if actual.dtype == xp.float32:
        tol = 1e-4
    elif xp is not np and actual.dtype == xp.bfloat16:
        tol = 1e-2
    else:
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected), err_msg=label)
        return
    np.testing.assert_allclose(_host(xp, actual), _host(xp, expected), rtol=tol, atol=tol,
                               equal_nan=False, err_msg=label)


def _check_logits(actual, expected):
    _check_values(np, actual, expected)
    np.testing.assert_array_equal(actual.argmax(axis=-1), expected.argmax(axis=-1))


def _same_slots(actual, expected, *, unchanged=False):
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if unchanged:
            assert actual[key].dtype == value.dtype, key
            np.testing.assert_array_equal(actual[key].view(np.uint32), value.view(np.uint32), err_msg=key)
        else:
            _check_values(np, actual[key], value, key)


@pytest.mark.parametrize("codec", ["bf16", "q4_g64"])
def test_prefill_matches_target_and_shifted_mtp_reference(backend, tensors, codec):
    c = Qwen4Config.tiny(codec=codec)
    pair = qwen4_speculative_pair(c)
    target, draft = tensors
    prompt = [7, c.eos, 8, 6, 4]
    logits, wide, state = _reference(pair.target, target, prompt)
    token = int(logits[0, -1].argmax())
    draft = {**draft, **{dst: target[src] for src, dst in pair.shared_weights}}
    dl, dw, ds = _reference(pair.draft, draft, prompt[1:] + [token], wide)
    state.update({("mtp." if k.startswith("l0.") else "") + k: v for k, v in ds.items()})
    if backend is not np and codec == "q4_g64":
        # Hold the quantizer fixed when comparing arithmetic across backends.
        tensors = _reference_weights(pair.target, target), _reference_weights(pair.draft, draft)
    model = _engine(c, tensors, xp=backend)

    def check(actual, expected, label=""):
        if backend is np:
            _close(actual, expected, label)
        else:
            np.testing.assert_allclose(_host(backend, actual), expected, rtol=2e-2, atol=2e-2,
                                       equal_nan=False, err_msg=label)

    with model.open_episode() as ep:
        result = model.prefill(ep, prompt)
        assert result.next_token == token
        assert result.mtp_seed_token == int(dl[0, -1].argmax())
        assert result.wide_hidden.shape == (1, len(prompt), c.streams, c.d_model)
        check(result.logits, logits)
        check(result.wide_hidden.reshape(wide.shape), wide)
        check(result.mtp_logits, dl)
        check(result.mtp_wide_hidden.reshape(dw.shape), dw)
        assert ep.slots.keys() == state.keys()
        for name, value in state.items():
            if value.dtype.kind in "iu":
                np.testing.assert_array_equal(np.asarray(ep.slots[name]), value, err_msg=name)
            else:
                check(ep.slots[name], value, name)


def test_two_layer_hybrid_prefill_vs_step(tensors):
    c = Qwen4Config.tiny(layers=2)
    target, draft = tensors
    hybrid = {k.replace("l3.", "l1."): v for k, v in target.items()
              if not k.startswith(("l1.", "l2."))}
    types = ("linear_attention", "full_attention")
    weights = engine.load_qwen4_weights_from_mapping(
        c, hybrid, draft, layer_types=types, xp=np)
    model = engine.Qwen4Engine(c, weights, layer_types=types, xp=np)
    prompt = [11, 9, 0, 5, 3, 8, 4, 1, 7, 2, 6, 9]
    with model.open_episode() as batch, model.open_episode() as single:
        result = model.prefill(batch, prompt, init_mtp=False)
        steps = [model.step(single, t) for t in prompt]
        _close(result.logits, np.concatenate([s.logits for s in steps], axis=1))
        _close(result.wide_hidden, np.concatenate([s.wide_hidden for s in steps], axis=1))
        for name, array in batch.slots.items():
            _close(single.slots[name], array, name)


@pytest.mark.parametrize("path", [[0], [0, 1], [0, 1, 2], [0, 1, 2, 3], [0, 2, 3]])
def test_verify_is_read_only_then_commits_only_selected_rows(decoder, path):
    parents = [-1, 0, 0, 2] if path == [0, 2, 3] else [-1, 0, 1, 2]
    tokens = [8, 11, 2, 9]
    with decoder.open_episode() as ep, decoder.open_episode() as sequential:
        for episode in (ep, sequential):
            decoder.prefill(episode, [7, 6], init_mtp=False)
        pending = decoder.verify_candidates(ep, tokens, parents=parents)
        assert ep.pos == 2
        _same_slots(ep.slots, sequential.slots, unchanged=True)
        c = Qwen4Config.tiny()
        layout = DeltaJournalLayout(3, c.H_k, c.H_v, c.D_k, c.D_v)
        assert len(pending.delta_journals) == 3
        size = sum(a.nbytes for key, update, decay in pending.delta_journals.values()
                   for a in (key, update, decay))
        assert pending.journal_bytes == size == layout.total_bytes(4)
        for i in path:
            step = decoder.step(sequential, tokens[i])
            _close(pending.logits[:, i], step.logits[:, 0])
            _close(pending.wide_hidden[:, i], step.wide_hidden[:, 0])
        assert decoder.commit_candidates(ep, pending, path) == len(path)
        assert ep.pos == 2 + len(path)
        _same_slots(ep.slots, sequential.slots)


@pytest.mark.parametrize("codec", ["bf16", "q4_g64"])
def test_mtp_greedy_matches_ar(backend, tensors, codec):
    model = _engine(Qwen4Config.tiny(codec=codec), tensors, xp=backend, max_verify_m=8)
    prompt = [11, 5, 6]
    ar = model.generate_ar(prompt, 12, eos_ids=[])
    assert len(ar.tokens) == 12
    for k in (1, 2, 3):
        mtp = model.generate_mtp(prompt, 12, num_draft=k, eos_ids=[])
        assert mtp.telemetry["rounds"] > 1 and mtp.telemetry["proposed"] >= k
        assert mtp.tokens == ar.tokens, f"draft length {k}"


@pytest.mark.parametrize("accepted", [0, 1, 2, 3])
def test_mtp_repairs_draft_cache_after_rejection(decoder, accepted):
    prompt = [2, 8, 4]
    greedy = decoder.generate_ar(prompt, 5).tokens
    proposals = greedy[1:4]
    if accepted < 3:
        proposals[accepted] = (proposals[accepted] + 1) % 128
    with decoder.open_episode() as ep, decoder.open_episode() as replay:
        decoder.prefill(ep, prompt)
        assert len(decoder.draft_mtp(ep, num_draft=3).tokens) == 3
        result = decoder.verify_mtp(ep, greedy[0], proposals)
        assert result.accepted == accepted and result.bonus_token == greedy[1 + accepted]
        assert ep.pos == ep.draft_pos == len(prompt) + accepted + 1
        decoder.prefill(replay, prompt + greedy[:accepted + 1])
        for name, array in replay.slots.items():
            _close(ep.slots[name], array, name)


@pytest.mark.parametrize("budget", [8, 2048])
def test_sparse_tail_and_new_block_match_reference(budget):
    # The first query has tied scores and a three-token tail. The next query
    # completes a block which outranks the first cached block.
    c = Qwen4Config.tiny(max_len=budget + 4, budget=budget, rope_dim=4)
    rng = np.random.default_rng(19)

    def sample(*shape):
        return bf16_fence_np(rng.normal(size=shape))

    h, kv, d, ih, r = c.n_heads, c.kv_heads, c.head_dim, c.index_heads, c.index_dim
    query = np.zeros((1, 2, ih, r), np.float32)
    query[:, 1, :, -1] = 1
    raw = np.zeros((1, 2, r), np.float32)
    raw[..., -1] = 1
    args = (sample(1, 2, 2*h*d), sample(1, 2, kv*d), sample(1, 2, kv*d),
            query.reshape(1, 2, ih*r), raw)
    norms = [np.zeros(n, np.float32) for n in (d, d, r, r)]
    blocks = np.zeros((1, budget // 4 + 1, r), np.float32)
    blocks[:, 1:-1, -1] = 4
    tail = np.zeros((1, 3, r), np.float32)
    tail[:, :2, -1] = 1
    cache = (sample(1, 2, c.max_len, kv, d), blocks, tail, budget + 2)
    expected = ref_sparse_indexer_attention(
        *args, *norms, *cache, H=h, KV=kv, HD=d, index_heads=ih, index_dim=r,
        budget=budget, rope_dim=c.rope_dim)
    *actual, selected = engine.sparse_indexer_attention(
        np, c, *args, *(1 + w for w in norms), *cache)
    for got, want in zip(actual, expected, strict=True):
        _close(got.reshape(want.shape), want)
    scores = np.zeros(budget // 4)
    _, with_tail = ref_sparse_indexer_indices(scores, budget + 3, budget=budget)
    scores = np.r_[0, np.full(len(scores) - 1, 4), 2]
    _, completed = ref_sparse_indexer_indices(scores, budget + 4, budget=budget)
    np.testing.assert_array_equal(selected[0], with_tail[None])
    np.testing.assert_array_equal(selected[1], completed[None])


def test_episode_wipes_all_slots_and_rejects_reuse(decoder):
    pair = qwen4_speculative_pair()
    shapes = {s.name: s.shape for s in pair.target.state_slots}
    shapes.update({("mtp." if s.name.startswith("l0.") else "") + s.name: s.shape
                   for s in pair.draft.state_slots})
    specs = engine.qwen4_slot_specs(Qwen4Config())
    assert len(specs) == 99 and {k: shape for k, (shape, _) in specs.items()} == shapes
    ep = decoder.open_episode()
    decoder.prefill(ep, [3, 8, 6])
    pending = decoder.verify_candidates(ep, [7, 4, 6])
    arrays = list(ep.slots.values())
    for value in arrays:
        value.fill(1)
    receipt = decoder.close_episode(ep)
    assert receipt.slot_count == len(arrays) and receipt.all_bitwise_zero
    assert receipt.wiped_bytes >= sum(x.nbytes for x in arrays)
    assert ep.closed and not ep.round_temps
    assert all(not x.view(np.uint8).any() for x in arrays)
    assert not pending.logits.any() and not pending.wide_hidden.any()
    assert not pending.tokens.any()
    with pytest.raises(RuntimeError):
        decoder.step(ep, 3)
    with pytest.raises(RuntimeError):
        decoder.verify_mtp(ep, 3, [1])


def test_exception_wipes_and_next_episode_matches_fresh(tensors):
    c = Qwen4Config.tiny()
    model = _engine(c, tensors)
    with pytest.raises(RuntimeError, match="interrupted"):
        with model.open_episode() as ep:
            model.prefill(ep, [1, 2, 3, 4])
            arrays = list(ep.slots.values())
            assert any(x.any() for x in arrays)
            raise RuntimeError("interrupted")
    assert ep.closed and all(not x.view(np.uint8).any() for x in arrays)
    fresh = _engine(c, tensors)
    with model.open_episode() as a, fresh.open_episode() as b:
        left, right = model.prefill(a, [7, 4]), fresh.prefill(b, [7, 4])
        _check_logits(left.logits, right.logits)
        _same_slots(a.slots, b.slots)


def test_dispatch_hook_observes_prefill_verify_and_commit(tensors):
    events = []

    class TracingDispatch(engine.MlxMetalDispatch):
        def begin_round(self, *args, **kwargs):
            events.append("begin")
            return super().begin_round(*args, **kwargs)

        def end_round(self, *args, **kwargs):
            events.append("end")
            return super().end_round(*args, **kwargs)

        def linear_q4(self, *args, **kwargs):
            events.append("q4")
            return super().linear_q4(*args, **kwargs)

        def linear_bf16(self, *args, **kwargs):
            events.append("bf16")
            return super().linear_bf16(*args, **kwargs)

        def moe_grouped(self, *args, **kwargs):
            events.append("moe")
            return super().moe_grouped(*args, **kwargs)

        def delta_scan(self, *args, **kwargs):
            events.append("scan")
            return super().delta_scan(*args, **kwargs)

        def delta_verify(self, *args, **kwargs):
            events.append("verify")
            return super().delta_verify(*args, **kwargs)

        def delta_commit(self, *args, **kwargs):
            events.append("commit")
            return super().delta_commit(*args, **kwargs)

    hook = TracingDispatch()
    model = _engine(Qwen4Config.tiny(codec="q4_g64"), tensors, dispatch_hook=hook)
    with model.open_episode() as ep:
        model.prefill(ep, [9, 5])
        exported = hook.export_buffer_table(ep)
        assert exported.keys() == ep.slots.keys()
        assert all(exported[k] is a for k, a in ep.slots.items())
        pending = model.verify_candidates(ep, [1, 2, 3])
        model.commit_candidates(ep, pending, [0, 1])
    assert {"begin", "end", "q4", "bf16", "moe", "scan", "verify", "commit"} <= set(events)
    assert events.count("begin") == events.count("end")
    assert events.index("scan") < events.index("verify") < events.index("commit")


def test_simulation_responds_to_weight_bytes_and_accepted_length():
    predict = engine.predict_qwen4_selkie_sim
    bf16, q4 = predict(codec="bf16"), predict(codec="q4_g64")
    mtp = predict(codec="q4_g64", m=2, e_l=2., mtp_steps=1)
    for estimate in (bf16, q4, mtp):
        for key in ("gpu_ms_per_round", "gpu_tok_s", "active_bytes_per_round"):
            assert 0 < estimate[key] < np.inf
        assert estimate["family_ms"]
        assert all(0 <= ms < np.inf for ms in estimate["family_ms"].values())
    assert q4["active_bytes_per_round"] < bf16["active_bytes_per_round"]
    assert bf16["gpu_tok_s"] < q4["gpu_tok_s"] < mtp["gpu_tok_s"]


@pytest.mark.parametrize("layers,m,mtp_steps", [(40, 1, 0), (4, 4, 2), (1, 2, 0)])
def test_simulation_serial_drain_counts_dependencies(layers, m, mtp_steps):
    profile = SYNTHETIC_M5U_PROFILE
    estimate = engine.predict_qwen4_selkie_sim(profile, Qwen4Config(layers=layers),
                                               m=m, mtp_steps=mtp_steps)
    edges = 10 * (layers + mtp_steps) + 2  # Final mixer and head
    if m > 1:
        edges += layers - layers // 4  # One commit per DeltaNet layer
    assert estimate["family_ms"]["serial_drain"] == pytest.approx(edges * profile.serial_drain_us / 1000)


def _write_checkpoint(directory, c, tensors):
    """Emit two interleaved BF16 shards without the optional safetensors package."""
    target, draft = tensors
    named = {**target, **{"mtp." + k: v for k, v in draft.items()}}
    names = {
        "embed_tokens": "model.language_model.embed_tokens.weight",
        "lm_head": "lm_head.weight",
        "l0.router.weight": "model.language_model.layers.0.mlp.gate.weight",
        "l0.qkv.weight": "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "l3.q_gate_proj.weight": "model.language_model.layers.3.self_attn.q_proj.weight",
        "l3.q_norm.weight": "model.language_model.layers.3.self_attn.q_norm.weight",
        "mtp.l0.o_proj.weight": "mtp.layers.0.self_attn.o_proj.weight",
    }
    for canonical, hf in names.items():
        named[hf] = named.pop(canonical)
    named["model.visual.patch_embed.proj.weight"] = np.ones((2, 2), np.float32)
    index = {}
    for i in range(2):
        filename = f"part-{i}.safetensors"
        header, payload = {}, bytearray()
        for key in sorted(named)[i::2]:
            data = named[key]
            dtype = "I64" if data.dtype == np.int64 else "BF16"
            if dtype == "BF16":
                data = (data.view(np.uint32) >> 16).astype("<u2")
            offset = len(payload)
            payload.extend(data.tobytes())
            header[key] = dict(dtype=dtype, shape=data.shape, data_offsets=[offset, len(payload)])
            index[key] = filename
        encoded = json.dumps(header).encode()
        encoded += b" " * (-len(encoded) % 8)
        (directory / filename).write_bytes(len(encoded).to_bytes(8, "little") + encoded + payload)
    (directory / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=index)))
    (directory / "config.json").write_text(json.dumps(asdict(c)))
    return index


@pytest.mark.parametrize("codec", ["bf16", "q4_g64"])
def test_shard_loader_matches_in_memory_checkpoint(tmp_path, tensors, codec):
    c = Qwen4Config.tiny(codec=codec)
    target, draft = tensors
    _write_checkpoint(tmp_path, c, tensors)
    weights = engine.load_qwen4_weights(tmp_path, codec=codec, xp=np)
    assert weights.config == c
    stats = weights.stats
    assert stats.shards_read == 2 and stats.vision_excluded == 1
    assert stats.tensors_loaded == len(target) + len(draft)
    assert stats.total_bytes == stats.quantized_bytes + stats.unquantized_bytes
    assert stats.ple_bytes == 0 and not weights.ple_shards
    for name in ("l3.q_norm.weight", "mixer.hc_norm.weight"):
        _close(weights.target[name], 1 + target[name], name)
    _close(weights.target["l0.delta_norm.weight"], target["l0.delta_norm.weight"])
    _close(weights.draft["pre_fc_norm_hidden.weight"], 1 + draft["pre_fc_norm_hidden.weight"])
    for name in ("embed_tokens", "lm_head"):
        assert weights.target[name] is weights.draft[name]
    for name in ("l0.qkv.weight", "l3.q_gate_proj.weight", "l0.experts.gate_up_proj",
                 "l1.shared_gu", "lm_head"):
        assert isinstance(weights.target[name], tuple) == (codec == "q4_g64")
    if codec == "q4_g64":
        assert stats.quantized_bytes_per_weight == pytest.approx(.5625)
        assert stats.quantized_bytes > 0
        for key in ("embed_tokens",
                    "l0.router.weight", "l0.shared_expert_gate.weight", "l0.attn_hc.block_inject",
                    "l0.a.weight", "l0.b.weight", "l0.delta_conv.weight", "l0.A_log", "l0.dt_bias"):
            np.testing.assert_array_equal(weights.target[key], target[key], err_msg=key)
    else:
        assert stats.quantized_bytes == 0
    from_disk = engine.Qwen4Engine(c, weights, xp=np)
    from_memory = _engine(c, tensors)
    with from_disk.open_episode() as a, from_memory.open_episode() as b:
        left = from_disk.prefill(a, [2, 9, 8])
        right = from_memory.prefill(b, [2, 9, 8])
        _check_logits(left.logits, right.logits)
        _check_logits(left.mtp_logits, right.mtp_logits)
        _same_slots(a.slots, b.slots)


def test_checkpoint_rejects_missing_weight_and_bad_shapes(tmp_path, tensors):
    c = Qwen4Config.tiny()
    target, draft = tensors
    index = _write_checkpoint(tmp_path, c, tensors)
    del index["l0.A_log"]
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=index)))
    with pytest.raises(ValueError, match="A_log"):
        engine.load_qwen4_weights(tmp_path, xp=np)
    damaged = {**target, "l0.delta_conv.weight": np.ones((1, 1, 4), np.float32)}
    with pytest.raises(ValueError, match="delta_conv"):
        engine.load_qwen4_weights_from_mapping(c, damaged, draft, xp=np)


@pytest.mark.parametrize("codec", ["bf16", "q4_g64"])
def test_longer_prefix_matches_sequential_replay_across_sparse_boundary(codec, tensors):
    config = Qwen4Config.tiny(codec=codec, max_batch=2)
    model = _engine(config, tensors)
    tokens = np.random.default_rng(66).integers(0, config.vocab, (2, 16))
    with model.open_episode(batch_size=2) as batch, model.open_episode(batch_size=2) as steps:
        for start in range(0, tokens.shape[1], 4):
            rows = tokens[:, start:start+4]
            pending = model.verify_candidates(batch, rows)
            for i, token in enumerate(rows.T):
                result = model.step(steps, token)
                _check_logits(pending.logits[:, i], result.logits[:, 0])
            model.commit_candidates(batch, pending, range(4))
            _same_slots(batch.slots, steps.slots)
            assert not batch.round_temps
            assert not any(a.view(np.uint8).any() for journal in pending.delta_journals.values()
                           for a in journal)


def test_short_names_packed_experts_and_aliases(tensors):
    c = Qwen4Config.tiny(codec="q4_g64")
    target, draft = map(dict, tensors)
    target["l0.qkv"] = target.pop("l0.qkv.weight")
    target["l0.attn_hc.hc_norm"] = target.pop("l0.attn_hc.hc_norm.weight")
    packed = target["l0.moe_gu"] = pack_q4_g64(target.pop("l0.experts.gate_up_proj"))
    draft["fc_embedding"] = draft.pop("fc_embedding.weight")
    weights = engine.load_qwen4_weights_from_mapping(c, target, draft, xp=np, quantize_lm_head=False)
    assert weights.target["l0.experts.gate_up_proj"] is packed
    assert weights.target["lm_head"].dtype == np.float32


@pytest.mark.parametrize("codec", ["bf16", "q4_g64"])
def test_full_layer_schedule_with_reduced_width(backend, codec):
    c = Qwen4Config.tiny(layers=40, codec=codec)
    pair = qwen4_speculative_pair(c)
    rng = np.random.default_rng(24)
    named = {}
    for prefix, spec in (("", pair.target), ("mtp.", pair.draft)):
        for pack in spec.weight_packs:
            for w in pack.weights:
                if prefix and w.name in ("embed_tokens", "lm_head"):
                    continue
                named[prefix+w.name] = bf16_fence_np(rng.normal(0, .04, w.shape))
    weights = engine.load_qwen4_weights_from_mapping(c, named, xp=backend)
    assert not weights.ple_shards
    assert weights.stats.tensors_loaded == len(named)
    model = engine.Qwen4Engine(c, weights)
    with model.open_episode() as ep:
        assert len(ep.slots) == 99
        result = model.prefill(ep, [2, 9, 6, 4])
        assert np.isfinite(_host(backend, result.logits)).all()
        assert np.isfinite(_host(backend, result.mtp_logits)).all()
        states = {k: np.asarray(v).copy() for k, v in ep.slots.items() if k.endswith("delta_state")}
        assert len(states) == 30
        rejected = model.verify_candidates(ep, [1, 2, 3, 4])
        assert model.commit_candidates(ep, rejected, []) == 0 and ep.pos == 4
        for name, before in states.items():
            np.testing.assert_array_equal(np.asarray(ep.slots[name]), before, err_msg=name)
        pending = model.verify_candidates(ep, [result.next_token, result.mtp_seed_token])
        assert len(pending.delta_journals) == 30 and len(pending.attention) == 10
        assert model.commit_candidates(ep, pending, [0]) == 1
    assert ep.receipt.slot_count == 99 and ep.receipt.all_bitwise_zero


def test_invalid_path_stale_and_foreign_pending_are_atomic(decoder):
    with decoder.open_episode() as ep, decoder.open_episode() as other:
        pending = decoder.verify_candidates(ep, [7, 9, 4, -1], parents=[-1, 0, 0, 2], active_m=3)
        with pytest.raises(ValueError):
            decoder.commit_candidates(ep, pending, [0, 1, 2])
        with pytest.raises(RuntimeError):
            decoder.commit_candidates(other, pending, [0])
        _same_slots(ep.slots, other.slots, unchanged=True)
        decoder.step(ep, 9)
        with pytest.raises(RuntimeError):
            decoder.commit_candidates(ep, pending, [0])
        assert ep.pos == 1
    assert not pending.logits.any()


def test_mtp_preview_and_chained_draft_never_change_committed_state(decoder):
    with decoder.open_episode() as ep:
        root = decoder.prefill(ep, [5, 1, 9]).next_token
        before = {k: v.copy() for k, v in ep.slots.items()}
        draft = decoder.draft_mtp(ep, 3)
        assert draft.tokens[0] == ep.mtp_seed_token and draft.probs[0] == ep.mtp_seed_prob
        preview = decoder.verify_mtp(ep, root, draft.tokens, commit=False)
        _same_slots(ep.slots, before, unchanged=True)
        committed = decoder.verify_mtp(ep, root, draft.tokens)
        assert preview.accepted == committed.accepted and preview.bonus_token == committed.bonus_token
        assert not ep.round_temps


@pytest.mark.parametrize("accepted", [0, 1, 3])
def test_generation_with_controlled_proposals(decoder, monkeypatch, accepted):
    prompt = [1, 4, 3]
    expected = decoder.generate_ar(prompt, 10, eos_ids=[]).tokens
    draft = decoder.draft_mtp

    def controlled(ep, k):
        result = draft(ep, k)
        start = ep.pos - len(prompt) + 1
        result.tokens[:] = expected[start:start+k]
        if accepted < k:
            result.tokens[accepted] = (result.tokens[accepted] + 1) % decoder.config.vocab
        return result

    monkeypatch.setattr(decoder, "draft_mtp", controlled)
    actual = decoder.generate_mtp(prompt, 10, num_draft=3, eos_ids=[])
    assert actual.tokens == expected
    assert actual.telemetry["proposed"] > 0
    if accepted == 0:
        assert actual.telemetry["acceptance_rate"] == 0
    elif accepted == 3:
        assert actual.telemetry["acceptance_rate"] == 1
    else:
        assert 0 < actual.telemetry["acceptance_rate"] < 1


@pytest.fixture(params=["numpy", "metal"])
def backend(request):
    if request.param == "numpy":
        return np
    if not metal_available():
        pytest.skip("Metal unavailable")
    import mlx.core as mx
    return mx


def _bf_array(xp, x):
    return bf16_fence_np(x) if xp is np else xp.array(x, dtype=xp.bfloat16)


def _check_rows(xp, operation, *args):
    """Compare every candidate with its own single-token evaluation on this backend."""
    single = [operation(*(a[:, i:i+1] for a in args)) for i in range(8)]
    for m in range(2, 9):
        batch = operation(*(a[:, :m] for a in args))
        for name, actual in batch.items():
            expected = xp.concatenate([row[name] for row in single[:m]], axis=1)
            _check_values(xp, actual, expected, f"{name}, M={m}")
    return batch


def _matrix(xp, rng, shape, codec, scale=.045):
    dense = bf16_fence_np(rng.normal(0, scale, shape))
    if codec == "bf16":
        return _bf_array(xp, dense), dense
    parts = pack_q4_g64(dense)
    return tuple(xp.array(a) for a in parts), unpack_q4_g64(*parts)


@pytest.mark.parametrize("codec", ["bf16", "q4_g64"])
@pytest.mark.parametrize("streams", [False, True])
def test_linear_row_invariance(backend, codec, streams):
    xp = backend
    rng = np.random.default_rng(215)
    dispatch = engine.MlxMetalDispatch()
    # The draft hidden projection has four streams per token, so M=3 already
    # flattens to twelve vectors while its one-token counterpart has only four.
    x = bf16_fence_np(rng.normal(size=(1, 8, 4, 320) if streams else (1, 8, 320)))
    weight, ref = _matrix(xp, rng, (129, 320), codec)

    def project(rows):
        if codec == "bf16":
            return {"linear_bf16": dispatch.linear_bf16(xp, rows, weight)}
        dtypes = (xp.float16, xp.float32) if xp is np else (xp.float16, xp.float32, xp.bfloat16)
        return {f"linear_q4 {dtype}": dispatch.linear_q4(xp, rows, weight, dtype) for dtype in dtypes}

    for name, actual in _check_rows(xp, project, _bf_array(xp, x)).items():
        if codec == "q4_g64":
            assert actual.dtype == xp.float32  # The caller chooses the BF16 fence.
        elif xp is not np:
            assert actual.dtype == xp.bfloat16
        tol = 1e-5 if actual.dtype == xp.float32 else 5e-3
        np.testing.assert_allclose(_host(xp, actual), x @ ref.T, rtol=tol, atol=tol, err_msg=name)


def test_projection_launch_geometry_and_prefill_precision():
    # Capture dispatch even on hosts without Metal. FP16 stands in for BF16
    # here only to check dtype routing. The backend tests cover arithmetic.
    mx = Mock(bfloat16=np.float16, float32=np.float32, matmul=np.matmul)
    launch = mx.fast.metal_kernel.return_value
    launch.side_effect = lambda **kwargs: [kwargs]
    x = np.full((1, 65, 64), 1025.25, np.float32)
    w = np.ones((5, 64), np.float16)
    for m in (1, 2, 3, 4, 8):
        call = engine._linear_bf16(mx, x[:, :m], w)
        assert call["grid"] == (32, 8, 1) and call["threadgroup"] == (32, 4, 1)
        assert call["output_dtypes"] == [mx.bfloat16]
        assert dict(call["template"])["M"] == m
    assert engine._linear_bf16(mx, np.zeros_like(x[:, :9]), w).shape == (1, 9, 5)

    packed = pack_q4_g64(w)
    for shape, tiles in (((1, 8), 1), ((1, 9), 2), ((2, 5), 2), ((1, 9, 4), 5), ((1, 64), 8)):
        launch.reset_mock()
        rows = x[:, :np.prod(shape)].reshape(*shape, 64)
        call = engine._linear_q4(mx, rows, packed, np.float16)
        launch.assert_called_once()
        assert call["grid"] == (32, 8, tiles) and call["threadgroup"] == (32, 4, 1)
        assert call["output_shapes"] == [(*shape, 5)] and call["output_dtypes"] == [mx.float32]
        assert dict(call["template"])["Rows"] == np.prod(shape)
        assert dict(call["template"])["M"] == 8
    mx.quantized_matmul.side_effect = lambda a, *parts, **kwargs: a @ unpack_q4_g64(*parts).T
    long = engine._linear_q4(mx, x, packed, np.float16)
    assert mx.quantized_matmul.call_args.args[0].dtype == np.float32
    assert long.dtype == np.float32
    np.testing.assert_allclose(long, 1025 * 64, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("shape", [(1, 9), (2, 5), (1, 9, 4), (1, 64), (1, 65)])
def test_q4_projection_finite_above_fp16_range(backend, shape):
    xp = backend
    rng = np.random.default_rng(216)
    x = rng.uniform(256, 512, (*shape, 320)).astype(np.float16)
    packed = pack_q4_g64(rng.uniform(1, 2, (17, 320)))
    weight = tuple(xp.array(part) for part in packed)
    dispatch = engine.MlxMetalDispatch()
    actual = dispatch.linear_q4(xp, xp.array(x), weight, xp.float16)
    assert actual.dtype == xp.float32 and actual.shape == (*shape, 17)
    values = _host(xp, actual)
    assert np.isfinite(values).all() and (values > 65536).all()
    expected = x.astype(np.float32) @ unpack_q4_g64(*packed).T
    np.testing.assert_allclose(values, expected, rtol=1e-4, atol=1e-4)
    # Compare the same eight rows both alone and inside a longer projection.
    prefix = dispatch.linear_q4(xp, xp.array(x.reshape(-1, 320)[:8]), weight, xp.float16)
    _check_values(xp, actual.reshape(-1, 17)[:8], prefix)


def test_router_and_dot_row_invariance(backend, tensors):
    xp = backend
    model = _engine(Qwen4Config.tiny(), tensors, xp=xp)
    rng = np.random.default_rng(116)
    x = bf16_fence_np(rng.normal(size=(1, 8, 320)))
    gate = rng.normal(0, .07, (256, 320)).astype(np.float32)
    weight = xp.array(gate)

    def route(rows):
        ids, probs = engine._router_topk(xp, rows, weight, 8)
        return dict(ids=ids, probs=probs, shared_gate=model._dot(rows, weight[:1]),
                    block_inject=model._dot(rows, weight[:4]))

    actual = _check_rows(xp, route, _bf_array(xp, x))
    logits = x @ gate.T
    ids, probs = run_softmax_topk_router(np, logits, 8)
    np.testing.assert_array_equal(np.asarray(actual["ids"]), ids)
    np.testing.assert_allclose(np.asarray(actual["probs"]), probs, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(_host(xp, actual["shared_gate"]), logits[..., :1], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(_host(xp, actual["block_inject"]), logits[..., :4], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("codec", ["bf16", "q4_g64"])
def test_grouped_experts_row_invariance_at_sort_threshold(backend, codec):
    xp = backend
    rng = np.random.default_rng(117)
    dispatch = engine.MlxMetalDispatch()
    x = bf16_fence_np(rng.normal(size=(1, 8, 128)))
    gu, gu_ref = _matrix(xp, rng, (16, 256, 128), codec)
    down, down_ref = _matrix(xp, rng, (16, 128, 128), codec)
    # Eight distinct experts per token in unsorted order. M=8 has 64 routes.
    ids = np.argsort(rng.random((1, 8, 16)), axis=-1)[..., :8].astype(np.int32)
    probs = rng.dirichlet(np.ones(8), size=(1, 8)).astype(np.float32)

    def route(rows, experts, weights):
        y = dispatch.moe_grouped(xp, rows, experts, weights, gu, down, xp.float16)
        return {"moe_grouped": y}

    actual = _check_rows(xp, route, _bf_array(xp, x), xp.array(ids), xp.array(probs))
    g, u = np.split(np.einsum("bmd,bmkfd->bmkf", x, gu_ref[ids]), 2, axis=-1)
    hidden = g * u / (1 + np.exp(-g))
    expected = np.einsum("bmk,bmkf,bmkdf->bmd", probs, hidden, down_ref[ids])
    _close(_host(xp, actual["moe_grouped"]), expected)


def _stream_norm(h, gain):
    rms = np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + 1e-6)
    return bf16_fence_np(h / rms * gain.reshape(h.shape[-2:]))


@pytest.mark.parametrize("m", [1, 4])
def test_hc_inject_norm_uses_unrounded_sum(backend, decoder, m):
    xp, d = backend, 320  # More than one 256-thread reduction stripe.
    rng = np.random.default_rng(29)
    h = bf16_fence_np(rng.normal(size=(2, m, 4, d)))
    alpha = bf16_fence_np(rng.uniform(.2, 1.8, h.shape[:-1]))
    y = bf16_fence_np(rng.normal(size=(2, m, d)))
    gain = rng.uniform(.6, 1.4, 4*d).astype(np.float32)
    val = h + alpha[..., None] * y[..., None, :]
    expected = _stream_norm(val, gain)
    if xp is np:
        hidden = decoder._inject(h, alpha, y)
        norm = engine._rms(np, val.reshape(2, m, -1), gain, d).reshape(h.shape)
    else:
        hidden, norm = engine._hc_inject_norm(xp, _bf_array(xp, h), _bf_array(xp, alpha),
                                              _bf_array(xp, y), xp.array(gain))
        assert hidden.dtype == norm.dtype == xp.bfloat16
    _close(_host(xp, hidden), bf16_fence_np(val))
    normalized = _host(xp, norm)
    _close(normalized, expected)
    # Distinguish normalizing the FP32 sum from re-reading the rounded residual.
    rounded = _stream_norm(bf16_fence_np(val), gain)
    assert np.linalg.norm(normalized - expected) < np.linalg.norm(normalized - rounded)


@pytest.mark.parametrize("m", [1, 4])
@pytest.mark.parametrize("has_inject", [False, True])
@pytest.mark.parametrize("codec", ["bf16", "q4_g64"])
def test_hc_read_matches_numpy_oracle(backend, decoder, m, has_inject, codec):
    xp, c = backend, decoder.config
    rng = np.random.default_rng(934)
    streams, d, rank = c.streams, c.d_model, 128  # Two Q4 groups per up-projection row.
    wide = streams*d
    h = bf16_fence_np(rng.normal(size=(2, m, streams, d)))
    gain = rng.uniform(.4, 1.6, wide).astype(np.float32)
    norm = _stream_norm(h, gain)

    down, down_ref = _matrix(xp, rng, (rank, wide), codec, .09)
    up, up_ref = _matrix(xp, rng, (wide, rank), codec, .09)
    block = bf16_fence_np(rng.normal(0, .12, (streams, wide))) if has_inject else None
    flat = norm.reshape(2, m, wide)
    low = (flat @ down_ref.T) / streams
    u = low / (1 + np.exp(-low))
    gate = 1 / (1 + np.exp(-(u @ up_ref.T)))
    expected = bf16_fence_np((norm * gate.reshape(h.shape)).mean(axis=-2))
    if xp is np:
        weights = {"hc_norm.weight": gain, "down": down, "up": up}
        if has_inject:
            weights["block_inject"] = block
        mixed, alpha = decoder._read(h, weights, "")
    else:
        actual_norm = engine._hc_norm(xp, _bf_array(xp, h), xp.array(gain))
        _close(_host(xp, actual_norm), norm)
        # Isolate the projections from any upstream BF16 rounding difference.
        input_norm = _bf_array(xp, norm)
        actual_u, alpha = engine._hc_down_inject(
            xp, input_norm, down, _bf_array(xp, block) if has_inject else None)
        assert actual_u.dtype == xp.float32 and actual_norm.dtype == xp.bfloat16
        np.testing.assert_allclose(_host(xp, actual_u), u, rtol=2e-2, atol=2e-2)
        mixed = engine._hc_up_mix(xp, input_norm, actual_u, up)
        assert mixed.dtype == xp.bfloat16
    _close(_host(xp, mixed), expected)
    if has_inject:
        alpha_ref = 2 / (1 + np.exp(-(flat @ block.T) / streams))
        assert alpha.dtype == (np.float32 if xp is np else xp.bfloat16)
        _close(_host(xp, alpha), bf16_fence_np(alpha_ref))
    else:
        assert alpha is None


@pytest.mark.parametrize("codec", ["bf16", "q4_g64"])
def test_hc_read_row_invariance(backend, decoder, codec):
    xp, c = backend, decoder.config
    rng = np.random.default_rng(219)
    wide = c.streams * c.d_model
    h = _bf_array(xp, rng.normal(size=(1, 8, c.streams, c.d_model)))
    down, _ = _matrix(xp, rng, (128, wide), codec)
    up, _ = _matrix(xp, rng, (wide, 128), codec)
    block = _bf_array(xp, rng.normal(0, .1, (c.streams, wide)))
    gain = xp.array(rng.uniform(.4, 1.6, wide).astype(np.float32))

    def read(rows):
        if xp is np:
            weights = {"hc_norm.weight": gain, "down": down, "up": up, "block_inject": block}
            mixed, alpha = decoder._read(rows, weights, "")
            return dict(mixed=mixed, alpha=alpha)
        norm = engine._hc_norm(xp, rows, gain)
        u, alpha = engine._hc_down_inject(xp, norm, down, block)
        mixed = engine._hc_up_mix(xp, norm, u, up)
        return dict(norm=norm, u=u, alpha=alpha, mixed=mixed)

    _check_rows(xp, read, h)


@pytest.mark.parametrize("m,width", [(1, 16), (4, 128), (8, 128)])
def test_gated_rmsnorm_matches_headwise_reference(backend, m, width):
    xp = backend
    rng = np.random.default_rng(8)
    y = rng.standard_normal((2, m, 4, width), dtype=np.float32)
    y[0, 0, 0] *= 1e-4  # Make the epsilon significant.
    w = bf16_fence_np(rng.normal(size=width))
    # Preserve the token stride of a gate sliced out of a larger projection.
    packed = bf16_fence_np(rng.normal(size=(2, m, 10, width)))
    z = packed[:, :, -4:]
    expected = engine._rms(np, y, w, group=width, gate=z)

    def gated(rows, gates):
        return {"gated_rmsnorm": engine._gated_rmsnorm(xp, rows, _bf_array(xp, w), gates[:, :, -4:])}

    args = xp.array(y), _bf_array(xp, packed)
    actual = (_check_rows(xp, gated, *args) if m == 8 else gated(*args))["gated_rmsnorm"]
    _close(_host(xp, actual), expected)


@pytest.mark.parametrize("m", [1, 4])
def test_router_dot_and_topk(backend, m):
    xp = backend
    rng = np.random.default_rng(103)
    x = bf16_fence_np(rng.normal(size=(2, m, 320)))
    gate = rng.normal(0, .07, (256, 320)).astype(np.float32)
    expected_ids, expected_probs = run_softmax_topk_router(np, x @ gate.T, 8, norm="softmax_topk")
    ids, probs = engine._router_topk(xp, _bf_array(xp, x), xp.array(gate), 8)
    assert ids.dtype == xp.int32 and probs.dtype == xp.float32
    np.testing.assert_array_equal(np.asarray(ids), expected_ids)
    np.testing.assert_allclose(np.asarray(probs), expected_probs, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("logits", [[3., 3., 3.], [0., -110., -105.], [2., 1., np.nan]])
def test_router_ties_underflow_and_nonfinite(backend, logits):
    xp = backend
    x = np.ones((1, 1, 64), np.float32)
    gate = np.zeros((3, 64), np.float32)
    gate[:, 0] = logits
    expected_ids, expected_probs = run_softmax_topk_router(np, x @ gate.T, 2, norm="softmax_topk")
    ids, probs = engine._router_topk(xp, _bf_array(xp, x), xp.array(gate), 2)
    np.testing.assert_array_equal(np.asarray(ids), expected_ids)
    np.testing.assert_allclose(np.asarray(probs), expected_probs, rtol=1e-5, atol=1e-5, equal_nan=True)
    if not np.isfinite(logits).all():
        assert np.isnan(np.asarray(probs)).all()


@pytest.mark.parametrize("codec", ["bf16", "q4_g64"])
def test_projection_rows_and_q4_metadata(backend, tensors, codec):
    xp = backend
    c = Qwen4Config.tiny(codec=codec)
    weights = engine.load_qwen4_weights_from_mapping(c, *tensors, xp=xp)

    def check(dest, source, prefix, merged, names):
        keys = [prefix + key + ".weight" for key in names]
        if xp is np:
            assert prefix + merged not in dest
            for key in keys:
                expected = source[key]
                if codec == "q4_g64" and merged != "ab":
                    _close(unpack_q4_g64(*dest[key]), unpack_q4_g64(*pack_q4_g64(expected)))
                else:
                    _close(dest[key], expected)
            return
        assert not any(key in dest for key in keys)
        actual = dest[prefix + merged]
        if codec == "bf16" or merged == "ab":
            assert actual.dtype == xp.bfloat16
            _close(_host(xp, actual), np.concatenate([source[key] for key in keys]))
        else:
            parts = [xp.quantize(xp.array(source[key], dtype=xp.float16),
                                 group_size=64, bits=4, mode="affine") for key in keys]
            for dst, rows in zip(actual, zip(*parts, strict=True), strict=True):
                # Check storage layout, including the packed words, scales and biases.
                assert dst.dtype == rows[0].dtype
                np.testing.assert_array_equal(np.asarray(dst), np.concatenate([np.asarray(r) for r in rows]))

    for i in range(3):
        check(weights.target, tensors[0], f"l{i}.", "qkvz", ("qkv", "z"))
        check(weights.target, tensors[0], f"l{i}.", "ab", ("a", "b"))
    qkv_idx = ("q_gate_proj", "k_proj", "v_proj", "index_qk")
    check(weights.target, tensors[0], "l3.", "qkv_idx", qkv_idx)
    check(weights.draft, tensors[1], "l0.", "qkv_idx", qkv_idx)


_TREE8 = (-1, 0, 0, 1, 1, 2, 3, 4)


@pytest.mark.parametrize("dilation", [1, 3])
def test_tree_conv_matches_parent_history(backend, dilation):
    xp = backend
    rng = np.random.default_rng(110)
    x, history, w = [_bf_array(xp, rng.normal(size=shape))
                     for shape in ((1, 8, 128), (1, 3*dilation, 128), (128, 1, 4))]
    batch = engine.conv1d_silu(xp, x, history, w, dilation, _TREE8)
    states = {-1: history}
    for i, parent in enumerate(_TREE8):
        row = x[:, i:i+1]
        single = engine.conv1d_silu(xp, row, states[parent], w, dilation)
        _check_values(xp, batch[:, i:i+1], single, f"conv node {i}")
        states[i] = xp.concatenate([states[parent][:, 1:], row], axis=1)


@pytest.mark.parametrize("m", [4, 8])
def test_scan_and_branch_replay_match_single_steps(backend, m):
    xp = backend
    rng = np.random.default_rng(42)
    state = xp.array(rng.standard_normal((2, 4, 16, 35), dtype=np.float32))
    # An incomplete second SIMD stripe and a shared key for each pair of value heads.
    rows = [xp.array(bf16_fence_np(rng.normal(size=(2, m, *shape))))
            for shape in ((2, 35), (2, 35), (4, 16), (4,), (4,))]
    gains = [xp.array(rng.standard_normal((4,), dtype=np.float32)) for _ in range(2)]

    branch = ([0, 2, 3], [-1, 0, 0, 2]) if m == 4 else ([0, 1, 4, 7], _TREE8)
    for path, parents in ((list(range(m)), None), branch):
        single = state
        expected = []
        for i in path:
            step, single = engine.delta_scan(xp, single, *(a[:, i:i+1] for a in rows), *gains)
            expected.append(step)
        y, journal = engine.delta_verify(xp, state, *rows, *gains, parents)
        replay = engine.delta_commit(xp, state, journal, path)
        _check_values(xp, replay, single)
        _check_values(xp, y[:, path], xp.concatenate(expected, axis=1))
        if parents is None:
            scan, final = engine.delta_scan(xp, state, *rows, *gains)
            _check_values(xp, final, single)
            _check_values(xp, scan, y)


@pytest.mark.parametrize("codec", ["bf16", "q4_g64"])
def test_backend_prefill_sorted_routes_and_tree_commit(backend, tensors, codec):
    xp = backend
    c = Qwen4Config.tiny(codec=codec, max_len=40)
    weights = engine.load_qwen4_weights_from_mapping(c, *tensors, xp=xp)
    model = engine.Qwen4Engine(c, weights)
    with model.open_episode() as ep:
        first = model.prefill(ep, list(range(32)))
        assert np.isfinite(np.asarray(first.logits.astype(xp.float32))).all()
        pending = model.verify_candidates(ep, [4, 5, 6, 7], parents=[-1, 0, 0, 2])
        assert np.isfinite(np.asarray(pending.logits.astype(xp.float32))).all()
        model.commit_candidates(ep, pending, [0, 2, 3])
        assert np.any(np.asarray(ep.slots["l0.delta_state"]))
        assert np.any(np.asarray(ep.slots["target.wide_hidden"].astype(xp.float32)))
    assert ep.receipt.all_bitwise_zero


@pytest.mark.parametrize("max_m,adaptive", [(4, False), (4, True), (8, False), (8, True)])
@pytest.mark.parametrize("codec", ["bf16", "q4_g64"])
def test_tree_mtp_level_batched_and_lossless_parity(backend, tensors, max_m, adaptive, codec):
    xp = backend
    c = Qwen4Config.tiny(codec=codec, max_len=40)
    weights = engine.load_qwen4_weights_from_mapping(c, *tensors, xp=xp)
    model = engine.Qwen4Engine(c, weights, max_verify_m=8)
    prompt = [11, 5, 6, 3]
    ar = model.generate_ar(prompt, 10, eos_ids=[])
    tree = model.generate_tree_mtp(prompt, 10, max_m=max_m, adaptive=adaptive, eos_ids=[])
    assert len(ar.tokens) == 10 and tree.telemetry["rounds"] > 1
    assert tree.telemetry["proposed"] >= (2 if adaptive else max_m - 1)
    assert tree.tokens == ar.tokens
    assert tree.telemetry["avg_mtp_calls"] <= 2.0


def test_tree_mtp_p_top1_gating_and_block_boundary_wave2(backend, tensors):
    xp = backend
    c = Qwen4Config.tiny(codec="bf16", max_len=40, budget=8)
    weights = engine.load_qwen4_weights_from_mapping(c, *tensors, xp=xp)
    model = engine.Qwen4Engine(c, weights, max_verify_m=8)
    # Prompt length 3 puts pos=3 so Wave 1 completes block 0 ((pos+1)%4==0) before Wave 2!
    with model.open_episode(max_len=40) as ep:
        model.prefill(ep, [7, 2, 9])
        assert ep.pos == 3
        ep.target_p_top1 = 0.40
        low = model.draft_tree_mtp(ep, max_m=8, adaptive=True)
        assert len(low.tokens) == 2 and low.parents == (-1, 0, 0) and low.mtp_calls == 0
        ep.target_p_top1 = 0.65
        mid = model.draft_tree_mtp(ep, max_m=8, adaptive=True)
        assert len(mid.tokens) == 3 and mid.mtp_calls in (1, 2)
        ep.target_p_top1 = 0.90
        high = model.draft_tree_mtp(ep, max_m=8, adaptive=True)
        assert len(high.tokens) == 7 and high.mtp_calls == 2
        assert len(high.parents) == 8 and high.parents[0] == -1
        for i, p in enumerate(high.parents[1:], start=1):
            assert 0 <= p < i
        # Also verify Wave 2 above sparse budget boundary (pos=11 -> (pos+1)%4==0, n_blk0=2).
    with model.open_episode(max_len=40) as ep2:
        pf2 = model.prefill(ep2, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
        assert ep2.pos == 11
        hi2 = model.draft_tree_mtp(ep2, max_m=8, adaptive=False)
        assert len(hi2.tokens) == 7 and hi2.mtp_calls == 2
        res = model.verify_mtp(ep2, ep2.mtp_root, hi2.tokens, parents=hi2.parents)
        assert res.accepted >= 0 and ep2.pos == ep2.draft_pos


def test_draft_shortlist_is_lossless_and_wipes_cleanly(backend, tensors):
    xp = backend
    c = Qwen4Config.tiny(codec="q4_g64", max_len=40)
    weights = engine.load_qwen4_weights_from_mapping(c, *tensors, xp=xp)
    model = engine.Qwen4Engine(c, weights, max_verify_m=8, draft_shortlist_ids=64, draft_fifo_cap=16)
    lm_before = tuple(np.asarray(a).copy() for a in weights.target["lm_head"])
    shortlist_before = model._shortlist_ids_np.copy()
    # Regression test (P0 #1): empty-FIFO episode cleanup must NEVER zero shared _shortlist_ids_np!
    in_shortlist_prompt = [3, 5, 7, 11]
    with model.open_episode(max_len=40) as ep_a, model.open_episode(max_len=40) as ep_b:
        ra = model.prefill(ep_a, in_shortlist_prompt)
    with model.open_episode(max_len=40) as ep_c:
        rc = model.prefill(ep_c, in_shortlist_prompt)
    assert ra.mtp_seed_token == rc.mtp_seed_token
    np.testing.assert_array_equal(model._shortlist_ids_np, shortlist_before)
    # Include OOV tokens (>64) to exercise FIFO capture, replacement wipe, and caching.
    prompt = [95, 101, 5, 112]
    ar = model.generate_ar(prompt, 8, eos_ids=[])
    tree = model.generate_tree_mtp(prompt, 8, max_m=4, adaptive=False, eos_ids=[])
    assert tree.tokens == ar.tokens
    with model.open_episode(max_len=40) as ep:
        r0 = model.prefill(ep, prompt)
        assert {95, 101, 112} <= ep.draft_fifo_set
        d = model.draft_tree_mtp(ep, max_m=4, adaptive=False)
        assert len(d.tokens) == 3
        first_fifo_head = ep.draft_fifo_head
        # Trigger FIFO head replacement via another OOV token.
        model._record_draft_fifo(ep, [119])
        model.draft_tree_mtp(ep, max_m=4, adaptive=False)
        if first_fifo_head is not None:
            parts = first_fifo_head if isinstance(first_fifo_head, tuple) else (first_fifo_head,)
            assert all(not np.ascontiguousarray(np.asarray(a)).view(np.uint8).any() for a in parts)
        model.verify_mtp(ep, int(r0.next_token), d.tokens, parents=d.parents)
        fifo_head = ep.draft_fifo_head
    assert ep.receipt.all_bitwise_zero and not ep.draft_fifo and ep.draft_fifo_head is None
    if fifo_head is not None:
        parts = fifo_head if isinstance(fifo_head, tuple) else (fifo_head,)
        assert all(not np.ascontiguousarray(np.asarray(a)).view(np.uint8).any() for a in parts)
    # Immutable target lm_head must NEVER be mutated by episode wipe!
    for before, after in zip(lm_before, weights.target["lm_head"], strict=True):
        np.testing.assert_array_equal(before, np.asarray(after))


def _check_attention_rows(xp, pos, m, parents):
    # Production index and rotary widths, including the nonrotary suffix.
    c = Qwen4Config.tiny(max_len=2064, budget=2048, head_dim=64, rope_dim=64,
                         index_heads=4, index_dim=128)
    rng = np.random.default_rng(77 + pos)
    h, kv, d, ih, r = c.n_heads, c.kv_heads, c.head_dim, c.index_heads, c.index_dim

    def sample(*shape):
        return rng.normal(0, .2, shape).astype(np.float32)

    cache = _bf_array(xp, sample(1, 2, c.max_len, kv, d))
    blocks = sample(1, c.max_len // 4, r)
    # Adjacent blocks differ by about one FP32 score ULP, or tie exactly.
    # Shared positive channels keep scores off the ReLU plateau and make
    # the newly pooled block win even after rotation.
    blocks[:, 1::2] = blocks[:, ::2]
    blocks[..., -1] = .5
    blocks[..., -2] = 0
    blocks[:, 1::4, -2] = 2**-22
    tail, qi, kr = sample(1, 3, r), sample(1, m, ih, r), sample(1, m, r)
    for a in (tail, qi, kr):
        a[..., -1] = 2
    qi[..., -2] = 1
    args = [_bf_array(xp, a) for a in (sample(1, m, 2*h*d), sample(1, m, kv*d),
                                       sample(1, m, kv*d), qi.reshape(1, m, -1), kr)]
    norms = [xp.array(rng.normal(1., .05, n).astype(np.float32)) for n in (d, d, r, r)]
    initial = cache, _bf_array(xp, blocks), _bf_array(xp, tail), pos
    *batch, indices = engine.sparse_indexer_attention(xp, c, *args, *norms, *initial, parents=parents)
    assert len(indices) == m
    if pos in (13, 2051):
        # Independent check of rotary positions, BF16 rounding and branch pooling.
        ref = ref_sparse_indexer_attention(
            *(_host(xp, a) for a in args), *(_host(xp, w) - 1 for w in norms),
            *(_host(xp, a) for a in initial[:3]), pos, parents=parents,
            H=h, KV=kv, HD=d, index_heads=ih, index_dim=r, budget=c.budget, rope_dim=c.rope_dim)
        for actual, expected in zip(batch, ref, strict=True):
            _close(_host(xp, actual), expected)

    # Single-token calls inherit only their parent's committed state.
    states = {-1: initial}
    for i, parent in enumerate(range(-1, m-1) if parents is None else parents):
        kv_s, blk_s, tail_s, cur = states[parent]
        rows = [a[:, i:i+1] for a in args]
        *single, selected = engine.sparse_indexer_attention(xp, c, *rows, *norms, *states[parent])
        label = f"prefix={pos}, node={i}, length={cur+1}"
        np.testing.assert_array_equal(np.asarray(indices[i]), np.asarray(selected[0]), err_msg=label)
        if cur + 1 == c.budget + 4:
            np.testing.assert_array_equal(np.asarray(indices[i])[0, :4], np.arange(cur-3, cur+1))
        for name, actual, expected in zip(("out", "k", "v", "block", "raw"), batch, single, strict=True):
            _check_values(xp, actual[:, i:i+1], expected, f"{name}, {label}")
        _, k, v, block, raw = single
        kv_s, blk_s, tail_s = (xp.array(a) for a in (kv_s, blk_s, tail_s))
        kv_s[:, 0, cur:cur+1] = k
        kv_s[:, 1, cur:cur+1] = v
        if cur % 4 == 3:
            blk_s[:, cur//4:cur//4+1] = block
            tail_s = xp.zeros_like(tail_s)
        else:
            tail_s[:, cur%4:cur%4+1] = raw
        states[i] = kv_s, blk_s, tail_s, cur + 1


@pytest.mark.parametrize("m,parents", [(4, None), (4, (-1, 0, 0, 2)), (8, _TREE8)],
                         ids=["chain4", "tree4", "tree8"])
def test_sparse_eviction_boundary_2051_to_2052_tree_and_chain_exact(backend, m, parents):
    for pos in range(2048, 2053):
        _check_attention_rows(backend, pos, m, parents)


@pytest.mark.parametrize("parents", [None, _TREE8], ids=["chain8", "tree8"])
def test_dense_attention_row_invariance(backend, parents):
    _check_attention_rows(backend, 13, 8, parents)


def test_p0_p1_regressions_atomic_wipe_bounds_codecs_and_hooks(backend, tensors, monkeypatch):
    xp = backend
    # P0 #2: External verify_candidates + empty commit wipes pending even when wipe_round_temps=False.
    c = Qwen4Config.tiny(codec="bf16", max_len=16)
    weights = engine.load_qwen4_weights_from_mapping(c, *tensors, xp=xp)
    model = engine.Qwen4Engine(c, weights, xp=xp, wipe_round_temps=False, max_verify_m=2)
    with model.open_episode(max_len=16) as ep:
        model.prefill(ep, [1, 2])
        # P1 #1: Consecutive prefill(..., init_mtp=True) must raise rather than silently diverge.
        with pytest.raises(RuntimeError, match="fresh episode"):
            model.prefill(ep, [3, 4], init_mtp=True)
        # P1 #2: max_verify_m=2 limits draft_mtp to num_draft=1.
        with pytest.raises(ValueError):
            model.draft_mtp(ep, num_draft=2)
        pending = model.verify_candidates(ep, [3, 4])
        assert model.commit_candidates(ep, pending, []) == 0
        assert not pending.tokens.any()
        assert all(not np.ascontiguousarray(np.asarray(a)).view(np.uint8).any()
                   for j in pending.delta_journals.values() for a in j)

    # P0 #3: Failed publication / oversized prefill must leave ep.slots, ep.pos, and FIFO untouched!
    model_short = engine.Qwen4Engine(c, weights, xp=xp, draft_shortlist_ids=64, max_verify_m=4)
    with model_short.open_episode(max_len=4) as ep:
        with pytest.raises(ValueError, match="capacity"):
            model_short.prefill(ep, [99, 100, 101, 102, 103])
        assert ep.pos == 0 and not ep.draft_fifo
        model_short.prefill(ep, [1, 2, 3, 4])
        # P1 #2: Full episode cannot draft even 1 token.
        with pytest.raises(ValueError, match="capacity"):
            model_short.draft_mtp(ep, num_draft=1)

    with model_short.open_episode(max_len=8) as ep:
        def boom(*args, **kwargs):
            raise RuntimeError("injected seed failure")
        monkeypatch.setattr(engine, "_top2_host", boom)
        with pytest.raises(RuntimeError, match="injected seed failure"):
            model_short.prefill(ep, [99, 2])
        assert ep.pos == 0 and ep.draft_pos == 0 and not ep.draft_fifo
        assert int(np.asarray(ep.slots["target.lengths"]).item()) == 0
        assert int(np.asarray(ep.slots["draft.lengths"]).item()) == 0
        assert ep.draft_fifo_head is None and ep.draft_fifo_head_ver == -1
        # Retry cleanly after rollback must match a brand-new episode (zero stale FIFO head!).
        monkeypatch.undo()
        retry = model_short.prefill(ep, [1, 2])
    with model_short.open_episode(max_len=8) as fresh_ep:
        fresh = model_short.prefill(fresh_ep, [1, 2])
    assert retry.mtp_seed_token == fresh.mtp_seed_token
    assert retry.mtp_logits.shape == fresh.mtp_logits.shape

    # Turn-2 P0 #2: Exception during _batched_mtp_wave still scrubs host fifo_ids!
    leaked_fifos = []
    orig_top2 = engine._top2_from_logits

    def capture_and_fail(xp_arg, logits, *, static_ids=None, fifo_ids=None):
        leaked_fifos.append(fifo_ids)
        raise RuntimeError("injected wave seed failure")

    with model_short.open_episode(max_len=16) as ep:
        model_short.prefill(ep, [99, 100])
        monkeypatch.setattr(engine, "_top2_from_logits", capture_and_fail)
        with pytest.raises(RuntimeError, match="injected wave seed failure"):
            model_short.draft_tree_mtp(ep, max_m=4, adaptive=False)
        monkeypatch.setattr(engine, "_top2_from_logits", orig_top2)
    assert leaked_fifos and leaked_fifos[0] is not None and not leaked_fifos[0].any()

    # Turn-2 P0 #2: Replaced batched seed arrays are scrubbed immediately on overwrite!
    c_b2 = Qwen4Config.tiny(codec="bf16", max_batch=2, max_len=16)
    w_b2 = engine.load_qwen4_weights_from_mapping(c_b2, *tensors, xp=xp)
    m_b2 = engine.Qwen4Engine(c_b2, w_b2, xp=xp, draft_shortlist_ids=[71, 72, 73, 74])
    with m_b2.open_episode(max_len=16, batch_size=2) as ep:
        res = m_b2.prefill(ep, [[1, 2], [3, 4]])
        assert set(np.asarray(res.mtp_seed_token).tolist()) <= {71, 72, 73, 74}
        old_seed_tok, old_seed_prob = ep.mtp_seed_token, ep.mtp_seed_prob
        m_b2.step(ep, [5, 6])
        assert not old_seed_tok.any() and not old_seed_prob.any()

    # P1 #4 & Turn-2 P1 #4: _top2_from_logits ranks strictly by logits with global vocab-ID ties!
    tied = xp.array([[[1.0, 1.0, 1.0, 0.5]]], dtype=xp.float32)
    t_rows = engine._top2_from_logits(xp, tied)[0]
    assert t_rows[0][0] == 0 and t_rows[1][0] == 1
    close_hi = xp.array([[[10.0, 10.0 + 1e-5, 0.0]]], dtype=xp.float32)
    c_rows = engine._top2_from_logits(xp, close_hi)[0]
    assert c_rows[0][0] == 1 and c_rows[1][0] == 0
    # Unsorted FIFO appended after static shortlist must still tie-break by lowest global ID (0, 1)!
    tied_fifo = xp.array([[[2.0, 2.0, 2.0, 2.0, 2.0]]], dtype=xp.float32)
    tf_rows = engine._top2_from_logits(
        xp, tied_fifo, static_ids=np.array([71, 72], np.int32), fifo_ids=np.array([1, 2, 0], np.int32),
    )[0]
    assert tf_rows[0][0] == 0 and tf_rows[1][0] == 1

    # P1 #5: expert_codec="bf16" override respected on codec="q4_g64" in loader and simulator.
    c_mix = Qwen4Config.tiny(codec="q4_g64", expert_codec="bf16")
    w_mix = engine.load_qwen4_weights_from_mapping(c_mix, *tensors, xp=xp)
    assert not isinstance(w_mix.target["l0.experts.gate_up_proj"], tuple)
    assert not isinstance(w_mix.target["l0.experts.down_proj"], tuple)
    sim_q4 = engine.predict_qwen4_selkie_sim(config=Qwen4Config(codec="q4_g64"), codec="q4_g64")
    sim_mix = engine.predict_qwen4_selkie_sim(config=Qwen4Config(codec="q4_g64", expert_codec="bf16"), codec="q4_g64")
    assert sim_mix["active_bytes_per_round"] > sim_q4["active_bytes_per_round"]

    # P1 #6: _batched_mtp_wave triggers dispatch begin_round / end_round("mtp").
    rounds_seen = []

    class RoundHook(engine.MlxMetalDispatch):
        def begin_round(self, episode, kind):
            rounds_seen.append(("begin", kind))
        def end_round(self, episode, kind):
            rounds_seen.append(("end", kind))

    m_hook = engine.Qwen4Engine(c, weights, xp=xp, dispatch_hook=RoundHook(), max_verify_m=8)
    with m_hook.open_episode(max_len=16) as ep:
        m_hook.prefill(ep, [1, 2, 3])
        rounds_seen.clear()
        d = m_hook.draft_tree_mtp(ep, max_m=8, adaptive=False)
        assert d.mtp_calls == 2
        assert rounds_seen.count(("begin", "mtp")) == 2
        assert rounds_seen.count(("end", "mtp")) == 2


def test_delta_verify_commit_8node_and_empty_path(backend):
    xp = backend
    rng = np.random.default_rng(109)
    state = xp.array(rng.standard_normal((1, 4, 16, 35), dtype=np.float32))
    rows = [xp.array(bf16_fence_np(rng.normal(size=(1, 8, *shape))))
            for shape in ((2, 35), (2, 35), (4, 16), (4,), (4,))]
    gains = [xp.array(rng.standard_normal((4,), dtype=np.float32)) for _ in range(2)]
    y, journal = engine.delta_verify(xp, state, *rows, *gains, _TREE8)
    # Empty path [] returns exact bitwise-identical state
    empty_state = engine.delta_commit(xp, state, journal, [])
    np.testing.assert_array_equal(np.asarray(empty_state).view(np.uint32),
                                  np.asarray(state).view(np.uint32))
    # Compare the depth-four branch with an independently computed scan.
    path = [0, 1, 4, 7]
    single = state
    for node in path:
        _, single = engine.delta_scan(xp, single, *(a[:, node:node+1] for a in rows), *gains)
    replay = engine.delta_commit(xp, state, journal, path)
    _check_values(xp, replay, single)
