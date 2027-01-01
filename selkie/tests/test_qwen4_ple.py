"""Portable PLE oracles, indexed checkpoint fixtures and optional Metal 4 parity."""
from dataclasses import asdict, replace
import json
import platform
import subprocess
import sys
import unittest

import numpy as np

from selkie.backends.metal4 import qwen4_plan as native, serve_adapter as adapter
from selkie.backends.metal4.runner import plan_to_ext_specs
from selkie.backends.metal4_nax import qwen4_engine as reference
from selkie.lower.execution_plan import StorageClass, verify_execution_plan
from selkie.models.qwen4 import (
    Qwen4Config, ShardedPLETable, compute_ple_layer_multipliers, compute_ple_ngram_ids,
    _ple_gated_value, ple_embedding_keys, ple_forward_numpy, qwen4_35b_a3b, qwen4_ple_weight_shapes,
)
from selkie.numeric import bf16_fence_np
from selkie.serve import BackendUnavailableError, load_hf_model
from selkie.serve.hf_loader import validate_qwen4_ple_config
from selkie.serve.tokenizer import EchoTokenizer
from selkie.tests.test_qwen4_direct_m4 import _Allocator, _HostOracle, _tensors
from selkie.tests.test_wave61d_unified_serve import _tokenizer

EOS = 248044
MULT = [23703573157769, 20109073645365, 8052911324071]
SIZES = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
         10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
OFFSETS = [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
           80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]
PREFIX = "model.language_model.layers.1.ple."
CONV, TOK = "l1.ple_conv_hist", "l1.ple_token_hist"


def _hash(path, eos=EOS, mult=MULT, sizes=SIZES, offsets=OFFSETS):
    # Python ints, independent of NumPy integer promotion and vector indexing.
    start = max((j+1 for j, t in enumerate(path[:-1]) if t == eos), default=0)
    a, b, c = [int(path[-i-1]) if i < len(path)-start else eos for i in range(3)]
    bigram = a*int(mult[0]) ^ b*int(mult[1])
    trigram = bigram ^ c*int(mult[2])
    return [(bigram if i < len(sizes)//2 else trigram) % int(n) + int(offsets[i])
            for i, n in enumerate(sizes)]


def test_real_hash_tree_mask_chunks():
    np.testing.assert_array_equal(compute_ple_layer_multipliers(248320, 3, 0), MULT)
    assert int(float(MULT[0]*248319)) != MULT[0]*248319
    tokens = [248319, 229171, EOS, EOS, 312, 208200, 361, EOS, 248011, 15]
    expected = [_hash(tokens[:i+1]) for i in range(len(tokens))]
    context = None
    results = []
    for start, stop in ((0, 3), (3, 4), (4, 9), (9, 10)):
        ids, context = compute_ple_ngram_ids([tokens[start:stop]], context, EOS, MULT, SIZES, OFFSETS)
        results.extend(ids[0].tolist())
        np.testing.assert_array_equal(context, [tokens[stop-2:stop]])
    assert results == expected
    parents = [-1, 0, 0, 2, 1, 4]
    tree = [17, 18, 19, 20, 21, 22]
    ids, tail = compute_ple_ngram_ids(tree, context[0], EOS, MULT, SIZES, OFFSETS, parents=parents,
                                      conv_mask=[1, 1, 0, 1, 1, 1])
    tree[2] = EOS
    for i, row in enumerate(ids):
        path = []
        while i >= 0:
            path.insert(0, tree[i])
            i = parents[i]
        np.testing.assert_array_equal(row, _hash(tokens+path))
    np.testing.assert_array_equal(tail, [21, 22])


def _write(path, values, *, sparse=None):
    header, payload = {}, bytearray()
    for key, val in values.items():
        if val.dtype == np.int64:
            dtype = "I64"
        else:
            dtype = "BF16"
            if val.dtype != np.uint16:
                val = (bf16_fence_np(val).view(np.uint32) >> 16).astype("<u2")
        start = len(payload)
        payload.extend(val.tobytes())
        header[key] = dict(dtype=dtype, shape=val.shape, data_offsets=[start, len(payload)])
    size = len(payload)
    for key, shape in (sparse or {}).items():
        start = size
        size += 2*int(np.prod(shape))
        header[key] = dict(dtype="BF16", shape=shape, data_offsets=[start, size])
    raw = json.dumps(header).encode()
    with path.open("wb") as stream:
        stream.write(len(raw).to_bytes(8, "little")+raw+payload)
        stream.truncate(8+len(raw)+size)
    return dict.fromkeys(header, path.name)


def test_all_128_shards_sparse_real_extents(tmp_path):
    meta, shards = ple_embedding_keys(1, 128)
    index = _write(tmp_path/"meta.safetensors", dict(zip(meta, map(np.array, (MULT, SIZES, OFFSETS)))))
    # Sparse files preserve the real 38 GiB address geometry. Touch one word per probe.
    rows = 1250028
    probes = [i*rows for i in range(128)] + [1250027, 1250028, 160003085, 160003583]*4
    for start in range(0, 128, 12):
        path = tmp_path/f"rows-{start}.safetensors"
        entries = {}
        for j, key in enumerate(shards[start:start+12]):
            index[key] = path.name
            entries[key] = dict(dtype="BF16", shape=[rows, 128],
                                data_offsets=[j*rows*256, (j+1)*rows*256])
        header = json.dumps(entries).encode()
        base = len(header)+8
        with path.open("wb") as f:
            f.write(len(header).to_bytes(8, "little")+header)
            f.truncate(base+len(entries)*rows*256)
            for row in probes:
                if start <= row//rows < start+len(entries):
                    f.seek(base+(row-start*rows)*256)
                    f.write((1+row%65534).to_bytes(2, "little"))
    table = ShardedPLETable.from_safetensors_dir(tmp_path, index, 1, EOS, 3, 8, 2048, 128)
    maps = list(table._maps.values())
    try:
        assert len(maps) == 11 and table.nbytes == 160003584*256
        assert all(not a.flags.owndata and not a.flags.writeable for a, _, _ in table.shards)
        ids = np.array(probes).reshape(1, -1, 16)
        bits = table.lookup_bf16_bits(ids)
        assert bits.shape == (1, 9, 2048) and bits.flags.c_contiguous
        np.testing.assert_array_equal(bits.reshape(-1, 128)[:, 0], 1+np.array(probes)%65534)
        with np.testing.assert_raises(ValueError):
            table.lookup_f32(ids*0+160003584)
    finally:
        table.close()
    assert all(m.closed for m in maps)
    table.close()


def _tiny(**changes):
    c = Qwen4Config.tiny(ple_layer_ids=(2,), ple_embed_dim=64, heads_per_ngram=2,
                         max_batch=4, split_ngram_parts=3)
    return replace(c, **changes)


def _fixture(c):
    target, draft = _tensors(replace(c, ple_layer_ids=()))
    rng = np.random.default_rng(213)
    meta, keys = ple_embedding_keys(1, 3)
    target.update(dict(zip(meta, (compute_ple_layer_multipliers(c.vocab, 3, 0),
                                  np.array([11, 13, 17, 19]), np.array([0, 11, 24, 41])))))
    for name, size in zip(keys, (21, 21, 18)):
        target[name] = bf16_fence_np(rng.normal(0, .3, (size, 16)))
    for name, shape in qwen4_ple_weight_shapes(c, 1).items():
        target[name] = bf16_fence_np(rng.normal(0, .045, shape))
    return target, draft


def _checkpoint(root, *, real_ids=False):
    c = _tiny()
    raw = asdict(c)
    for source, dest in (("layers", "num_hidden_layers"), ("d_model", "hidden_size"), ("eos", "eos_token_id"),
                         ("streams", "hc_count"), ("hc_rank", "hc_lowrank"), ("index_heads", "indexer_n_heads"),
                         ("index_dim", "indexer_head_dim"), ("budget", "indexer_budget")):
        raw[dest] = raw.pop(source)
    raw["partial_rotary_factor"] = raw.pop("rope_dim")/raw["head_dim"]
    raw.update(model_type="qwen4_moe_text", dtype="bfloat16",
               layer_types=["linear_attention"]*3+["full_attention"])
    if real_ids:
        raw.update(vocab=248320, eos_token_id=EOS)
    config = dict(model_type="qwen4_moe", text_config=raw)
    (root/"config.json").write_text(json.dumps(config))
    if not real_ids:
        _tokenizer(root, c.vocab)
    values, _ = _fixture(c)
    values = {key.replace("l1.ple.", PREFIX): v for key, v in values.items()}
    sparse = {}
    if real_ids:
        for key in ("embed_tokens", "lm_head"):
            del values[key]
            sparse[key] = (248320, c.d_model)
        values[ple_embedding_keys(1, 3)[0][0]] = np.array(MULT)
    index = _write(root/"text.safetensors", values, sparse=sparse)
    (root/"model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    return config, index


def _oracle(h, tokens, weights, bf16):
    """Evaluate a chain one token and stream at a time, starting with empty state."""
    cast = bf16_fence_np if bf16 else lambda x: x
    names, shards = ple_embedding_keys(1, 3)
    table = np.concatenate([weights[k] for k in shards])
    meta = [weights[k].tolist() for k in names]
    gains = {k.split(".")[2]: v for k, v in weights.items() if k.startswith("l1.ple.")}
    hist = [np.zeros(256, np.float32) for _ in range(9)]
    out = []

    def norm(x, key, stream):
        gain = gains[key].reshape(4, 64)[stream]
        return cast(x/np.sqrt(np.mean(x*x)+np.float32(1e-6))*(1+gain))

    for i, bus in enumerate(h):
        emb = table[_hash(tokens[:i+1], 127, *meta)].flatten()
        value = cast(gains["value_proj"] @ emb)
        key = cast(gains["key_proj"] @ emb).reshape(4, 64)
        skip, rows = [], []
        for j, q in enumerate(bus.reshape(4, 64)):
            products = cast(norm(key[j], "norm_key", j)*norm(q, "norm_query", j))
            g = cast(cast(products.sum(dtype=np.float32))/np.float32(8))
            g = cast(np.sign(g)*np.sqrt(np.maximum(np.abs(g), np.float32(1e-6))))
            v = cast(value*cast(1/(1+np.exp(-g))))
            skip.append(v)
            rows.append(norm(v, "norm_conv", j))
        hist.append(np.concatenate(rows))
        conv = cast(sum(hist[-10+3*t]*gains["conv1d"][:, 0, t] for t in range(4)))
        out.append(cast(np.concatenate(skip)+cast(conv/(1+np.exp(-conv)))))
    return cast(h+np.array(out)), np.array(hist[-9:]), np.array(out)


def test_bf16_product_cancellation():
    key = np.array([1.0078125, 1.0]*1024, np.float32)
    query = np.array([1.0078125, -1.015625]*1024, np.float32)
    assert (key*query).sum() != 0
    assert bf16_fence_np(key*query).sum(dtype=np.float32) == 0
    gated = _ple_gated_value(key, query, np.ones_like(key), bf16_fence_np)
    np.testing.assert_array_equal(gated, .5)


def test_bf16_convolution_rounds_before_silu():
    c = _tiny()
    target, _ = _fixture(c)
    target["l1.ple.value_proj.weight"].fill(0)
    target["l1.ple.conv1d.weight"][:] = [1, 1, 0, 0]
    hist = np.zeros((9, 256), np.float32)
    hist[0], hist[3] = 1., 2.**-9
    acc = hist[0, 0]+hist[3, 0]
    assert acc == 1.001953125 and bf16_fence_np(acc) == 1.
    table = ShardedPLETable.load(c, 1, target)
    _, _, _, branch = ple_forward_numpy(np.zeros((1, 256), np.float32), [1], target, table,
                                        hist, prefix="l1.ple.", bf16_fence=True)
    np.testing.assert_array_equal(branch, .73046875)
    assert bf16_fence_np(acc/(1+np.exp(-acc))) != .73046875


def test_reference_and_engine_ple_equations():
    c = _tiny()
    target, _ = _fixture(c)
    weights = reference.load_qwen4_weights_from_mapping(c, target)
    table = weights.ple_table
    tokens = [6, 7, 127, 8, 4, 3, 11, 7, 9, 21, 4, 77, 19]
    h = bf16_fence_np(np.random.default_rng(902).normal(size=(len(tokens), 256)))
    h[0] = 0  # signed-sqrt must preserve a zero dot
    for rounded, tol in ((False, 1e-6), (True, 1e-3)):
        expected, hist, branch = _oracle(h, tokens, target, rounded)
        y, conv, tail, out = ple_forward_numpy(h, tokens, target, table, prefix="l1.ple.", bf16_fence=rounded)
        for actual, want in ((y, expected), (conv, hist), (out, branch)):
            np.testing.assert_allclose(actual, want, atol=tol, rtol=0)
        np.testing.assert_array_equal(tail, tokens[-2:])
        previous = context = None
        for i in range(len(tokens)):
            step, previous, context, _ = ple_forward_numpy(
                h[i:i+1], tokens[i:i+1], target, table, previous, context, prefix="l1.ple.", bf16_fence=rounded)
            np.testing.assert_array_equal(step[0], y[i])
        np.testing.assert_array_equal(previous, conv)
    engine = reference.Qwen4Engine(c, weights)
    with engine.open_episode() as ep:
        pending = reference.PendingVerify(0, None, np.array([tokens]))
        result = engine._ple(h.reshape(1, -1, 4, 64), "l1.", ep.slots, pending)
        np.testing.assert_allclose(result.reshape(h.shape), expected, atol=1e-3, rtol=0)
        np.testing.assert_array_equal(pending.histories[CONV][0, -9:], hist)


def test_numpy_batch_tree_commit_and_wipe():
    for codec in ("bf16", "q4_g64"):
        c = _tiny(codec=codec)
        w = reference.load_qwen4_weights_from_mapping(c, *_fixture(c))
        engine = reference.Qwen4Engine(c, w)
        prefix = [3, 6, 127, 12, 4, 9, 2, 3, 18, 7]
        with engine.open_episode() as ep, engine.open_episode() as seq:
            engine.prefill(ep, prefix)
            for token in prefix:
                engine.step(seq, token)
            for key in (TOK, CONV):
                np.testing.assert_array_equal(ep.slots[key], seq.slots[key])
            pending = engine.verify_candidates(ep, [6, 90, 127, 25], parents=(-1, 0, 0, 2))
            for key in (TOK, CONV):
                np.testing.assert_array_equal(ep.slots[key], seq.slots[key])
            for i in (0, 2, 3):
                row = engine.step(seq, [6, 90, 127, 25][i])
                np.testing.assert_array_equal(pending.logits[:, i], row.logits[:, 0])
            engine.commit_candidates(ep, pending, (0, 2, 3))
            for key in (TOK, CONV):
                np.testing.assert_array_equal(ep.slots[key], seq.slots[key])
            np.testing.assert_array_equal(engine.step(ep, 32).logits, engine.step(seq, 32).logits)
        outputs = []
        for siblings in ([0]*4, range(4), [0]*4):
            with engine.open_episode(batch_size=4) as ep:
                np.testing.assert_array_equal(ep.slots[TOK], np.full((4, 2), c.eos))
                batch = np.array(prefix)+np.array(list(siblings))[:, None]
                result = engine.prefill(ep, batch % 128, init_mtp=False)
                logits = engine.step(ep, [9, 13, 27, 41]).logits
                outputs.append(np.concatenate((result.logits[0], logits[0])).copy())
                assert ep.slots[CONV].any()
            assert not ep.slots[TOK].any() and not ep.slots[CONV].any()
        for other in outputs[1:]:
            np.testing.assert_array_equal(outputs[0], other)


def test_indexed_loader_and_ragged_table(tmp_path):
    raw, index = _checkpoint(tmp_path)
    stops = [125, 127, 125, True, -1, 128, "3", 4.5]
    (tmp_path/"generation_config.json").write_text(json.dumps(dict(eos_token_id=stops)))
    assert validate_qwen4_ple_config(raw, directory=tmp_path, names=index) == 1
    assert adapter.supports_hf_family("qwen4_35b_a3b", "bf16", ple_layer_ids=[2], tensor_names=index)
    assert adapter.accepts_checkpoint(tmp_path, raw, "bf16", "auto")
    for codec in ("bf16", "q4_g64"):
        alloc = _Allocator()
        ref = reference.load_qwen4_weights(tmp_path, codec=codec)
        disk = native.load_qwen4_native_weights(tmp_path, ext=alloc, codec=codec)
        packed = native.pack_qwen4_native_weights(ref, ext=alloc)
        assert ref.generation_eos_ids == disk.generation_eos_ids == packed.generation_eos_ids == (125, 127)
        assert disk.config == _tiny(codec=codec)
        assert disk.target == packed.target and packed.ple_table is ref.ple_table
        assert sum(alloc.sizes) == disk.stats.total_bytes*2
        assert disk.stats.ple_bytes == 60*16*2
        ids = np.array([[20, 21, 42, 59]])
        np.testing.assert_array_equal(disk.ple_table.lookup_f32(ids), ref.ple_table.lookup_f32(ids))
        for table in (ref.ple_table, disk.ple_table):
            table.close()
    subprocess.run([sys.executable, "-c", """
import sys
class Guard:
    def find_spec(self, name, *args):
        if name.split('.')[0] in ('torch', 'mlx'):
            raise AssertionError('ZERO_IMPORT_' + name.upper())
sys.meta_path.insert(0, Guard())
from selkie.serve import load_hf_model
for quant in ('auto', 'bf16'):
    with load_hf_model(sys.argv[1], 'metal4', quant=quant, strict_backend=False) as model:
        assert model.backend == 'metal4' and model.quant_format == ('q4_g64' if quant == 'auto' else quant)
        assert all('.ple.' not in key for key in model.bundle.entries)
assert not {'torch', 'mlx'}.intersection(sys.modules)
""", str(tmp_path)], check=True)


def test_compat_tokenizer_generation_stops_and_generic_graph_guards(tmp_path, monkeypatch):
    from selkie.serve import hf_loader

    def unexpected_lowering(*args, **kwargs):
        raise AssertionError("PLE cannot be lowered to generic CoreIR")

    monkeypatch.setattr(hf_loader, "lower_hf_config_to_coreir", unexpected_lowering)
    raw, _ = _checkpoint(tmp_path, real_ids=True)
    (tmp_path/"tiktoken.model").write_bytes(b"")
    compat = tmp_path/"tokenizer-compat"
    compat.mkdir()
    vocab = {"a": 1, "<end>": 248046, "<boundary>": EOS}
    vocab.update({"<|im_start|>": 2, "<|im_end|>": 3, "<think>": 4, "</think>": 5})
    (compat/"tokenizer.json").write_text(json.dumps(dict(model=dict(type="BPE", vocab=vocab))))
    (compat/"tokenizer_config.json").write_text(json.dumps(dict(eos_token_id=248046)))
    (compat/"chat_template.jinja").write_text("{{ messages[0].content }}")
    (tmp_path/"generation_config.json").write_text(json.dumps(dict(eos_token_id=[248046, EOS])))
    with load_hf_model(tmp_path, "metal4", strict_backend=False) as loaded:
        assert loaded.tokenizer.eos_token_ids == (248046, EOS)
        assert loaded.has_ple and loaded.hf_config.params["eos_token_id"] == EOS
        assert loaded._lowered is None and loaded.mechanics == frozenset({"qwen4_ple"})
        with np.testing.assert_raises_regex(BackendUnavailableError, "PLE"):
            _ = loaded.lowered
        with np.testing.assert_raises_regex(BackendUnavailableError, "native metal4"):
            loaded.bind_weights()
    (compat/"chat_template.jinja").write_text("{% macro prompt() %}<think></think>{% endmacro %}{{ prompt() }}")
    tokenizer = hf_loader.load_checkpoint_tokenizer(tmp_path, hf_loader.BackendChecks("metal4", "HF"))
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": "Hi"}], add_generation_prompt=True)
    assert rendered == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>"
    c, _, _ = native._weight_config(raw, "bf16", None, ...)
    assert c.eos == EOS
    ids, _ = compute_ple_ngram_ids([1, 248046, 2, EOS, 3], None, c.eos, MULT, SIZES, OFFSETS)
    np.testing.assert_array_equal(ids[2], _hash([1, 248046, 2]))
    np.testing.assert_array_equal(ids[-1], _hash([3]))
    with np.testing.assert_raises_regex(ValueError, "Generic Qwen4 ModelSpec does not represent PLE"):
        qwen4_35b_a3b(c)


def test_ple_rejected_before_binding(tmp_path):
    raw, index = _checkpoint(tmp_path)
    config = raw["text_config"]
    for changes in (dict(ple_conv_kernel_size=3), dict(ngram_size=4), dict(ple_layer_ids=[4]),
                    dict(ple_layer_ids=[]), dict(ple_layer_ids=[2, 3]), dict(ple_layer_ids=[True]),
                    dict(heads_per_ngram=3), dict(split_ngram_parts=4), dict(ple_embed_dim=32),
                    dict(eos_token_id=None), dict(layer_types=["linear_attention"])):
        (tmp_path/"config.json").write_text(json.dumps(dict(raw, text_config=dict(config, **changes))))
        with np.testing.assert_raises_regex(BackendUnavailableError, "PLE"):
            load_hf_model(tmp_path, "metal4", quant="bf16", strict_backend=False)
    (tmp_path/"config.json").write_text(json.dumps(raw))
    for backend, codec in (("metal", "q8"), ("cpu", "bf16")):
        with np.testing.assert_raises_regex(BackendUnavailableError, "PLE"):
            load_hf_model(tmp_path, backend, quant=codec, strict_backend=False)
    legacy = PREFIX+"ngram_embeddings.0.weight"
    assert not adapter.supports_hf_family("qwen4_35b_a3b", "bf16", ple_layer_ids=[2], tensor_names=[legacy])
    manifest = tmp_path/"model.safetensors.index.json"
    for bad in (dict(index, **{legacy: "text.safetensors"}),
                {k: v for k, v in index.items() if "shard_1" not in k}, None):
        if bad is None:
            manifest.unlink()
        else:
            manifest.write_text(json.dumps(dict(weight_map=bad)))
        with np.testing.assert_raises_regex(BackendUnavailableError, "PLE"):
            adapter.create_serve_engine(tmp_path, quant="auto")


def test_portable_native_ple_and_scratch():
    c = Qwen4Config(ple_layer_ids=(2,), codec="bf16")
    bundle = native.build_qwen4_execution_plans(c)
    ids = bundle.slot_ids
    assert "ple_table" not in ids
    assert bundle.slots[ids["ple_embed_in"]].storage == StorageClass.CTRL_IO
    assert bundle.slots[ids["ple_embed_in"]].nbytes == 32768
    for key in qwen4_ple_weight_shapes(c, 1):
        assert bundle.slots[ids[key]].storage == StorageClass.WEIGHT_RO
    for kind, plans in bundle.named_plans.items():
        for plan in plans:
            verify_execution_plan(plan)
            assert ids["ple_conv_hist"] in plan.wipe_slots
            ops = [op for epoch in plan.epochs for op in epoch.ops]
            if kind == "target_commit":
                assert any(op.op_id.startswith("q4_ple_conv_commit") for op in ops)
            elif kind.startswith("mtp"):
                assert not any("q4_ple" in op.op_id for op in ops)
            else:
                names = [op.op_id.rsplit("_", 1)[0] for op in ops]
                i = names.index("q4_ple_gate_norm")-2
                assert names[i-1] == "q4_moe_reduce_hc_inject"
                assert set(names[i:i+2]) == {"q4_ple_key_proj", "q4_ple_value_proj"}
                assert names[i+2:i+5] == ["q4_ple_gate_norm", "q4_ple_conv_silu_add", "q4_hc_norm"]
                gain = ids["l1.attn_hc.hc_norm.weight"]
                assert gain not in {b.slot_id for op in ops[:i] for b in op.bindings}
                assert gain in {b.slot_id for b in ops[i+4].bindings}
                assert any(e.concurrent and e.ops[0] == ops[i] for e in plan.epochs)
    plan_to_ext_specs((), named_plans=bundle.named_plans)
    layout = native._Layout(c, None, c.max_len, 32768, 2048)
    for kind, width in (("target_ar", 1), ("target_verify", 4), ("target_vacr", 8)):
        tape = native.kernels.make_tape(layout, kind, width)
        tape.allocate()
        for epoch in tape._epoch_ranges():
            used = {name for j in epoch for name, _, _ in tape.ops[j][-1] if name in tape.offsets}
            spans = sorted((tape.scratch_slot(k), tape.offsets[k], tape.sizes[k]) for k in used)
            for (slot, a, n), (other, b, _) in zip(spans, spans[1:]):
                assert slot != other or a+n <= b


def test_portable_batch_programs():
    c = Qwen4Config(ple_layer_ids=(2,), codec="bf16")
    for batch in (1, 4, 16, 64):
        sources, buckets, ids = native.build_qwen4_batched_program_spec(c, max_batch=batch)
        assert ("prefill_c8", 1) in buckets and ("reset_batch", 1) in buckets
        assert {name for name, _ in buckets if name.startswith("decode")} == {
            f"decode_b{n}" for n in (1, 4, 16, 64) if n <= batch}
        spec = buckets[f"decode_b{batch}", 1]
        for key in ("target_wide_hidden", "delta_states", "delta_conv_hists", "ple_conv_hist", "qsa_kv",
                    "qsa_index_blocks", "qsa_index_raw_tail"):
            assert spec["slots"][ids[key]]["shape"][0] == batch
            assert ids[key] in spec["wipe_slots"]
        assert ids["target_pending_hidden"] != ids["target_wide_hidden"]
        assert any(k["name"] == "q4_reset_target_wide_hidden" and "ulong(slot)" in k["source"]
                   for k in sources.values())
        assert any(e["barrier_slots"] or e["pre_barrier"] for e in spec["epochs"])
        assert all(np.prod(k["threads"]) <= 1024 for k in sources.values())
        for epoch in spec["epochs"]:
            for op in epoch["ops"]:
                kernel = sources[op["kernel_id"]]
                name, src = kernel["name"], kernel["source"]
                assert "Qwen4BatchCtrl" in src and "kernel void "+name in src
                assert src.count("{") == src.count("}")
                if name in ("q4_delta_scan_ar", "q4_qsa_prep", "q4_ple_conv_silu_add"):
                    assert op["grid"][2] == batch
                    assert "ulong(slot)" in src and "batch->pos[slot]" in src
                if name == "q4_hc_down_silu_alpha" and c.d_model*c.streams >= 1024:
                    assert "j+=128u" in src and "partial[4][CAP]" in src
                if name in ("q4_moe_gu_swiglu_combined", "q4_moe_down_combined"):
                    assert "count==1" not in src and "dot(a,w)" in src and "j+=32" in src
                if name in ("q4_batch_lm_head", "q4_ple_key_proj"):
                    assert f"constexpr uint CAP = {min(8, batch)}" in src
                if name == "q4_batch_argmax":
                    assert "0x7f800000u" in src and src.count("simd_any") == 2 and "? -1" in src


class _StagingOracle(_HostOracle):
    def __init__(self):
        super().__init__()
        self.staging = []

    def write_slot_range(self, ep, slot, offset, data):
        name = next(iter(ep["program"].values()))["slots"][slot]["name"]
        if name == "ple_embed_in":
            self.staging.append(bytes(data))
        elif name == "qwen4_ctrl":
            super().write_slot_range(ep, slot, offset, data)
        else:
            assert name == "ctrl" and len(data) == 544

    def submit(self, ep, width, data, *, sync, plan_kind, **kwargs):
        if plan_kind.startswith(("decode", "prefill", "reset")):
            assert (plan_kind, width) in ep["program"] and not ep["busy"]
            self.submissions.append((plan_kind, width))
            ep["ticket"] += 1
            ep["busy"] = not sync
            ep["receipt"] = dict(hw_gpu_ms=.1, ticket_id=ep["ticket"], completed=sync)
            return ep["receipt"]
        return super().submit(ep, width, data, sync=sync, plan_kind=plan_kind, **kwargs)


def test_native_generation_stops_preserve_ple_boundary(tmp_path):
    _checkpoint(tmp_path, real_ids=True)
    (tmp_path/"generation_config.json").write_text(json.dumps(dict(eos_token_id=[248046, EOS])))
    weights = native.load_qwen4_native_weights(tmp_path, codec="bf16", ext=_Allocator())
    table = weights.ple_table
    try:
        engine = native.Qwen4NativeMetal4Engine(weights, ext=_StagingOracle())
        assert engine.generate_ar([248045], 3).tokens == [248046]
        assert engine.generate_ar([248043], 3).tokens == [EOS]
        assert engine.generate_ar([248045], 2, eos_ids=[]).tokens == [248046, 248047]
        assert engine.config.eos == table.eos_token_id == EOS
        ids, _ = table.hash([1, 248046, 2, EOS, 3], None)
        layout = dict(sizes=table.head_vocab_sizes, offsets=table.head_offsets)
        np.testing.assert_array_equal(ids[2], _hash([1, 248046, 2], **layout))
        np.testing.assert_array_equal(ids[-1], _hash([3], **layout))
    finally:
        table.close()


def test_reference_generation_stops_for_ar_and_mtp():
    c = _tiny()
    weights = reference.load_qwen4_weights_from_mapping(c, *_fixture(c))
    engine = reference.Qwen4Engine(c, weights)
    first = engine.generate_ar([1], 1).tokens[0]
    assert first != c.eos
    engine = reference.Qwen4Engine(c, replace(weights, generation_eos_ids=(first,)))
    for generate in (engine.generate_ar, engine.generate_mtp, engine.generate_tree_mtp):
        assert generate([1], 3).tokens == [first]
        assert len(generate([1], 2, eos_ids=[]).tokens) == 2


def test_target_host_staging_and_batched_protocol():
    c = _tiny()
    w = reference.load_qwen4_weights_from_mapping(c, *_fixture(c))
    weights = native.pack_qwen4_native_weights(w, ext=_Allocator())
    ext = _StagingOracle()
    single = native.Qwen4NativeMetal4Engine(weights, ext=ext)
    batch = native.Qwen4BatchedMetal4Engine(weights, ext=ext)
    assert single.weights is batch.weights is weights
    table = weights.ple_table
    with single.open_episode() as ep:
        single.prefill(ep, [1, 2, 3])
        single.step_ar(ep, 4)
        single.verify_candidates(ep, [5, 75, 6, 7], parents=(-1, 0, 0, 2))
        np.testing.assert_array_equal(ep._ple_token_hist, [[3, 4]])
        ids, _ = table.hash([[5, 75, 6, 7]], [[3, 4]], [-1, 0, 0, 2])
        assert ext.staging[-1] == table.lookup_bf16_bits(ids).tobytes()
        single.commit_candidates(ep, [0, 2, 3])
        np.testing.assert_array_equal(ep._ple_token_hist, [[6, 7]])
    assert not ep._ple_token_hist.any()
    with batch.open_episode(max_batch=16) as ep:
        ep.prefill(range(11), batch_idx=1)
        ep.prefill([11], batch_idx=2)
        ids, _ = table.hash([[71], [72], [73]], [[127, 127], [9, 10], [127, 11]])
        result = ep.step_decode([71, 72, 73], positions=[0, 11, 1], capture_logits=True)
        assert ext.staging[-1] == table.lookup_bf16_bits(ids).tobytes()
        assert ext.submissions[-1] == ("decode_b4", 1)
        assert result.logits.shape == (3, 128) and result.gpu_ms == .1
        ep.reset_batch(1)
        np.testing.assert_array_equal(ep._ple_token_hist[:3], [[127, 71], [127, 127], [11, 73]])
        ep.step_decode(range(16))
        ep.reset_batch()
        assert (ep._ple_token_hist == 127).all()
    assert not ep._ple_token_hist.any() and ep.close()["wipe_verified"]


def test_nonfinite_row_resets_only_its_own_slot():
    class OneInvalid(_StagingOracle):
        fail = False

        def read_slot_range(self, ep, slot, offset, nbytes):
            if self.fail and next(iter(ep["program"].values()))["slots"][slot]["name"] == "out":
                self.fail = False
                return np.array([2, -1, 5, 7], "<i4").tobytes()
            return super().read_slot_range(ep, slot, offset, nbytes)

    c, ext = _tiny(), OneInvalid()
    w = reference.load_qwen4_weights_from_mapping(c, *_fixture(c))
    engine = native.Qwen4BatchedMetal4Engine(native.pack_qwen4_native_weights(w, ext=_Allocator()),
                                             ext=ext, max_batch=4)
    with engine.open_episode() as ep:
        ep.step_decode([2, 3, 4, 5])
        ext.fail = True
        result = ep.step_decode([6, 7, 8, 9])
        np.testing.assert_array_equal(result.valid_mask, [True, False, True, True])
        assert ext.submissions.count(("reset_batch", 1)) == 1
        assert ep.wipe_receipt is None and ep._positions == [2, 0, 2, 2]
        np.testing.assert_array_equal(ep._ple_token_hist, [[2, 6], [127, 127], [4, 8], [5, 9]])
        assert ep.step_decode([1, 2, 3, 4], positions=[2, 0, 2, 2]).valid_mask.all()


def test_hfq4_batch_delegation():
    class Native:
        def open_episode(self, *, max_batch, max_len):
            return max_batch, max_len

    engine = adapter._HFQ4MetalEngine(EchoTokenizer(), "test", Native(), quant="q4_g64", max_model_len=32)
    assert engine.open_batched_episode(max_batch=4) == (4, 32)
    engine.close()
    with np.testing.assert_raises_regex(RuntimeError, "Closed"):
        engine.open_batched_episode()


def test_serve_adapter_shares_and_closes_table(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from selkie.backends.metal4 import build_ext

    _checkpoint(tmp_path)
    (tmp_path/"generation_config.json").write_text(json.dumps(dict(eos_token_id=125)))
    ext = _StagingOracle()
    ext.alloc_weight_buffer = _Allocator().alloc_weight_buffer
    ext.device_info = lambda: dict(supports_metal4=True)
    ext.is_quarantined = lambda: False
    monkeypatch.setattr(adapter, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(adapter, "platform", SimpleNamespace(system=lambda: "Darwin", machine=lambda: "arm64",
                                                            mac_ver=lambda: ("26.0",)))
    monkeypatch.setattr(build_ext, "load_metal4_ext", lambda: ext)
    for route in ("direct", "bundle", "instantiate"):
        if route == "direct":
            engine = adapter.create_serve_engine(tmp_path, max_model_len=32)
        elif route == "bundle":
            with load_hf_model(tmp_path, "metal4", max_model_len=32, strict_backend=False) as loaded:
                engine = adapter.from_hf_bundle(loaded)
        else:
            engine = load_hf_model(tmp_path, "metal4", quant="bf16", max_model_len=32,
                                   strict_backend=False, instantiate_engine=True)
        weights = engine._native.weights
        assert weights.generation_eos_ids == (125,)
        assert engine.info.eos_token_ids == (2, 125)
        maps = list(weights.ple_table._maps.values())
        assert len(maps) == 1 and weights.config.codec == ("bf16" if route == "instantiate" else "q4_g64")
        single = engine._native
        with single.open_episode() as ar, engine.open_batched_episode(max_batch=4) as ep:
            assert ep.engine.weights is weights
            assert weights.ple_table._borrowers == 2
            engine.close()
            assert not maps[0].closed
            with np.testing.assert_raises_regex(RuntimeError, "Closed"):
                engine.open_batched_episode()
            with np.testing.assert_raises_regex(RuntimeError, "Closed PLE"):
                single.open_episode()
            single.step_ar(ar, 1)
            ar.close()
            assert not maps[0].closed
            ep.step_decode([1, 2, 3, 4])
        assert maps[0].closed and weights.ple_table._borrowers == 0
        with np.testing.assert_raises_regex(RuntimeError, "Closed PLE"):
            weights.ple_table.lookup_f32(np.zeros((1, 4), np.int64))


@unittest.skipUnless(sys.platform == "darwin" and platform.machine() == "arm64"
                     and int(platform.mac_ver()[0].split(".")[0]) >= 26, "Requires Apple Silicon Metal 4")
def test_metal_ple_parity_commit_and_batch_isolation():
    from selkie.backends.metal4.build_ext import load_metal4_ext

    ext = load_metal4_ext()
    if not ext.device_info()["supports_metal4"]:
        raise unittest.SkipTest("Requires Metal 4")
    c = _tiny()
    target, draft = _fixture(c)
    # Zero the other residual branches to expose the actual injected bus.
    for name, value in target.items():
        if name.endswith((".o_proj.weight", ".down_proj.weight", ".experts.down_proj")):
            value.fill(0)
    w = reference.load_qwen4_weights_from_mapping(c, target, draft)
    single = native.Qwen4NativeMetal4Engine(w, ext=ext)
    batch = native.Qwen4BatchedMetal4Engine(single.weights, ext=ext)
    prompt = [3, 19, 27, 127, 71, 32, 25, 18, 9, 77, 10]
    h = np.tile(target["embed_tokens"][prompt], (1, 4))
    expected, _, _ = _oracle(h, prompt, target, True)

    def decode(raw):
        return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)

    with single.open_episode() as ep:
        single.prefill(ep, prompt)
        np.testing.assert_allclose(decode(ep.read("target_wide_hidden")), expected[-1], atol=.001, rtol=0)
        single.verify_candidates(ep, [8, 77, 9, 10], parents=(-1, 0, 0, 2))
        single.commit_candidates(ep, [0, 2, 3])
        result = single.step_ar(ep, 13, capture_logits=True)
    assert not ep._ple_token_hist.any()
    with single.open_episode() as ep:
        single.prefill(ep, prompt, init_mtp=False)
        for token in (8, 9, 10, 13):
            step = single.step_ar(ep, token, capture_logits=True)
        np.testing.assert_array_equal(result.logits, step.logits)
    for width in (4, 16):
        outputs = []
        for distinct in (False, True, False):
            with batch.open_episode(max_batch=width) as ep:
                for i in range(width):
                    ep.prefill(prompt if not distinct or not i else [i, 12, i+1], batch_idx=i)
                    if not i:
                        raw = ext.read_slot_range(ep._episode, ep._slots["target_wide_hidden"], 0, 512)
                        np.testing.assert_allclose(decode(raw), expected[-1], atol=.001, rtol=0)
                for token in (8, 9, 10, 13):
                    inputs = [token+i if distinct else token for i in range(width)]
                    logits = ep.step_decode(inputs, capture_logits=True).logits
                outputs.append(logits[0].copy())
                slot = ep._slots["target_wide_hidden"]
                sibling = ext.read_slot_range(ep._episode, slot, 512, 512)
                ep.reset_batch(0)
                assert ext.read_slot_range(ep._episode, slot, 0, 1024) == bytes(512)+sibling
                assert (ep._ple_token_hist[0] == c.eos).all()
            assert not ep._ple_token_hist.any() and ep.wipe_receipt["wipe_verified"]
        np.testing.assert_array_equal(outputs[0], outputs[1])
        np.testing.assert_array_equal(outputs[0], outputs[2])
        np.testing.assert_allclose(outputs[0], step.logits[0, 0], atol=.001, rtol=0)


def test_zero_based_config_and_invalid_ple_metadata(tmp_path):
    raw, index = _checkpoint(tmp_path)
    text = raw["text_config"]
    del text["ple_layer_ids"]
    text["ple_layer_idx"] = 1
    assert validate_qwen4_ple_config(raw, directory=tmp_path) == 1
    (tmp_path/"config.json").write_text(json.dumps(raw))
    meta, shards = ple_embedding_keys(1, 3)
    for key, value in ((meta[1], np.array([11, 13, 17, 20])),
                       (meta[2], np.array([0, 11, 24, 40])),
                       (shards[1], np.zeros((21, 17), np.uint16)),
                       (shards[0], np.ones((21, 16), np.int64)),
                       (PREFIX+"norm_conv.weight", np.ones(255, np.uint16))):
        values, _ = _fixture(_tiny())
        values = {k.replace("l1.ple.", PREFIX): v for k, v in values.items()}
        values[key] = value
        _write(tmp_path/"text.safetensors", values)
        with np.testing.assert_raises_regex(BackendUnavailableError, "PLE"):
            load_hf_model(tmp_path, backend="metal4", strict_backend=False)
    with (tmp_path/"text.safetensors").open("r+b") as stream:
        stream.truncate(100)
    with np.testing.assert_raises(ValueError):
        ShardedPLETable.from_safetensors_dir(tmp_path, index, 1, 127, 3, 2, 64, 3)


def test_tree_dilated_taps_follow_only_selected_ancestors():
    c = _tiny()
    target, _ = _fixture(c)
    table = ShardedPLETable.load(c, 1, target)
    parents = [-1, 0, 0, 1, 2, 4, 4, 5, 7, 8, 9, 10, 11, 12]
    tokens = np.array([15, 127, 19, 5, 6, 7, 8, 127, 11, 12, 13, 14, 16, 17])
    hidden = bf16_fence_np(np.random.default_rng(713).normal(size=(len(tokens), 256)))
    kwargs = dict(prefix="l1.ple.", bf16_fence=True)
    y, hist, tail, _ = ple_forward_numpy(hidden, tokens, target, table, parents=parents, **kwargs)
    for node in range(len(tokens)):
        path = []
        i = node
        while i >= 0:
            path.insert(0, i)
            i = parents[i]
        linear, conv, context, _ = ple_forward_numpy(hidden[path], tokens[path], target, table, **kwargs)
        np.testing.assert_array_equal(y[node], linear[-1])
    np.testing.assert_array_equal(tail, context)
    np.testing.assert_array_equal(hist, conv)


def test_failed_batch_submission_and_incomplete_wipe():
    class Failed(_StagingOracle):
        def submit(self, *args, **kwargs):
            raise RuntimeError("lost submission")

        def close_episode(self, ep):
            return dict(super().close_episode(ep), wiped_slots=())

    c = _tiny()
    w = reference.load_qwen4_weights_from_mapping(c, *_fixture(c))
    engine = native.Qwen4BatchedMetal4Engine(native.pack_qwen4_native_weights(w, ext=_Allocator()),
                                             ext=Failed(), max_batch=4)
    ep = engine.open_episode()
    with np.testing.assert_raises_regex(RuntimeError, "lost submission"):
        ep.step_decode([7, 8, 9])
    assert not ep._ple_token_hist.any()
    with np.testing.assert_raises_regex(RuntimeError, "wipe verification"):
        ep.close()


@unittest.skipUnless(sys.platform == "darwin" and platform.machine() == "arm64"
                     and int(platform.mac_ver()[0].split(".")[0]) >= 26, "Requires Apple Silicon Metal 4")
def test_metal_nonzero_full_decoder_slot_isolation():
    from selkie.backends.metal4.build_ext import load_metal4_ext

    ext = load_metal4_ext()
    if not ext.device_info()["supports_metal4"]:
        raise unittest.SkipTest("Requires Metal 4")
    c = _tiny()
    w = reference.load_qwen4_weights_from_mapping(c, *_fixture(c))
    engine = native.Qwen4BatchedMetal4Engine(w, ext=ext)
    prompt = [6, 3, 1, 127, 8, 10, 15, 24, 93]
    with engine.open_episode() as ep:
        expected = ep.prefill(prompt, capture_logits=True).logits[0].copy()
        steps = [ep.step_decode([token], capture_logits=True).logits[0].copy() for token in (23, 12, 55)]
        for width in (4, 16, 64):
            for distinct in (False, True):
                ep.reset_batch()
                for row in range(width):
                    prefix = prompt if not distinct or not row else [row, row+1, row+2]
                    result = ep.prefill(prefix, batch_idx=row, capture_logits=not row)
                    if not row:
                        np.testing.assert_array_equal(result.logits[0], expected)
                for token, target in zip((23, 12, 55), steps):
                    tokens = [token+i if distinct else token for i in range(width)]
                    batch = ep.step_decode(tokens, capture_logits=True)
                    np.testing.assert_array_equal(batch.logits[0], target)
                    if not distinct:
                        np.testing.assert_array_equal(batch.logits, np.broadcast_to(target, batch.logits.shape))
