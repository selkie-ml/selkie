"""Offline Track 5A contracts from model metadata to CPU generation."""
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import http.client
from io import BytesIO
import json
from math import prod
from pathlib import Path
import struct
from threading import Barrier, Event
import urllib.error
import urllib.request
from unittest.mock import Mock

import numpy as np
import pytest

import selkie
from selkie import cli, hw_detect
from selkie.backends.metal4 import inkling_ms_spec_kernels as kernels
from selkie.backends.metal4.inkling_ms_spec_glue_fuse import glue_fuse_source
from selkie.backends.metal4.inkling_ms_spec_plan import InklingMSConfig
from selkie.core_ir import CoreOp, is_rounding_fence, run_graph
from selkie.frontend import (FAMILIES, default_hf_config, expected_weight_shapes,
                             lower_hf_config_to_coreir, parse_hf_config)
from selkie.frontend.hf_coreir import _Builder
from selkie.serve import GenerationRequest, hf_hub, load_hf_model, server
from selkie.serve.hf_loader import _gg_name, _gg_tokenizer, gguf_metadata_to_hf_config
from selkie.tests.test_wave61d_unified_serve import _checkpoint, _write_safetensors
from selkie.tests.test_wave61c_hf_coreir import _Reference, _feeds, _rope, _softmax, _swish
from selkie.weight_bundle import encode_gguf_blocks, read_gguf_metadata


def test_deepseek_alias():
    assert len(FAMILIES) == 18
    c = parse_hf_config({"model_type": "deepseek_v2"})
    assert c.model_type == "deepseek_v3"
    assert c.to_dict() == default_hf_config("deepseek_v2")
    p = c.params
    assert (p["q_lora_rank"], p["scoring_func"], p["topk_method"]) == (None, "softmax", "greedy")
    assert p["rope_scaling"]["mscale_all_dim"] == .707
    assert (p["hidden_size"], p["num_hidden_layers"], p["n_routed_experts"]) == (2048, 27, 64)
    shapes = expected_weight_shapes(c)
    assert shapes["model.layers.0.self_attn.q_proj.weight"] == (3072, 2048)
    assert not any("correction_bias" in k or "q_a_proj" in k for k in shapes)
    v3 = default_hf_config("deepseek_v3", tiny=True, max_layers=4)
    assert (v3["topk_method"], v3["scoring_func"]) == ("noaux_tc", "sigmoid")
    assert any("correction_bias" in k for k in expected_weight_shapes(v3))


def test_inkling2_loop_alias():
    c = parse_hf_config({"model_type": "inkling2_loop"})
    assert c.model_type == "inkling_2_mini"
    assert c.to_dict() == default_hf_config("inkling_2_mini")
    assert default_hf_config("inkling2_loop") == default_hf_config("inkling_2_mini")


@pytest.mark.parametrize("bad", [dict(q_lora_rank=0), dict(scoring_func="broken"),
                                 dict(topk_method="noaux_tc"), dict(topk_method="unknown"),
                                 dict(topk_method="group_limited_greedy", n_group=3),
                                 dict(topk_method="group_limited_greedy", n_group=64),
                                 dict(topk_method="group_limited_greedy", topk_group=2)])
def test_routing_errors(bad):
    with pytest.raises(ValueError):
        parse_hf_config(dict(model_type="deepseek_v2", **bad))


class _LiteReference(_Reference):
    """Independent NumPy attention and router, reusing 61C's RMSNorm, RoPE and residuals."""

    def attention(self, x, i):
        c = self.c
        h, n, t = c["num_attention_heads"], c["qk_nope_head_dim"], len(x)
        q, qr = np.split(self.linear(x, "self_attn.q_proj").reshape(t, h, -1), [n], -1)
        low, kr = np.split(self.linear(x, "self_attn.kv_a_proj_with_mqa"), [c["kv_lora_rank"]], -1)
        high = self.linear(self.norm(low, "self_attn.kv_a_layernorm"), "self_attn.kv_b_proj")
        k, v = np.split(high.reshape(t, h, -1), [n], -1)
        qr = _rope(qr, c, paired=True)
        kr = _rope(kr[:, None], c, paired=True)
        scores = np.einsum("thd,shd->hts", q, k) + np.einsum("thd,sd->hts", qr, kr[:, 0])
        r = c["rope_scaling"]
        scores *= (1 + .1*r["mscale_all_dim"]*np.log(r["factor"]))**2 / np.sqrt(n+qr.shape[-1])
        scores[:, np.triu(np.ones((t, t), dtype=bool), 1)] = -np.inf
        output = np.einsum("hts,shd->thd", _softmax(scores), v)
        return self.linear(output.reshape(t, -1), "self_attn.o_proj")

    def ff(self, x):
        if self.prefix+"mlp.gate.weight" not in self.feed:
            return self.dense(x, "mlp.")
        c = self.c
        probs = _softmax(self.linear(x, "mlp.gate"))
        result = self.dense(x, "mlp.shared_experts.")
        for i, prob in enumerate(probs):
            scores = prob.copy()
            if c["topk_method"] == "group_limited_greedy":
                groups = scores.reshape(c["n_group"], -1)
                groups[np.argsort(-groups.max(1), kind="stable")[c["topk_group"]:]] = -np.inf
            ids = np.argsort(-scores, kind="stable")[:c["num_experts_per_tok"]]
            weights = prob[ids]
            if len(ids) > 1 and c["norm_topk_prob"]:
                weights /= weights.sum()+1e-20
            else:
                weights *= c["routed_scaling_factor"]
            for j, weight in zip(ids, weights):
                gate, up, down = (self.w(f"mlp.experts.{p}_proj.weight")[j] for p in ("gate", "up", "down"))
                result[i] += weight * (down @ (_swish(gate @ x[i]) * (up @ x[i])))
        return result


@pytest.mark.parametrize("grouped,k,normalize", [(False, 2, False), (True, 2, True),
                                                  (False, 1, True), (False, 2, True)])
def test_lite_reference(grouped, k, normalize):
    c = default_hf_config("deepseek_v2", tiny=True, max_layers=3)
    assert c["q_lora_rank"] is None
    c.update(routed_scaling_factor=2.5, num_experts_per_tok=k, norm_topk_prob=normalize)
    if grouped:
        c.update(topk_method="group_limited_greedy", n_group=3, topk_group=2)
    g = lower_hf_config_to_coreir(c, seq=7, router_dtype="float64").expand()
    feed = _feeds(g)
    ids = np.arange(7)
    actual = run_graph(g, dict(feed, tokens=ids[None])).outputs[0]
    ref = _LiteReference(c, feed).run(ids)[None]
    np.testing.assert_allclose(actual, ref, atol=1e-12, rtol=0)
    print("Lite grouped", grouped, "max error", np.max(abs(actual-ref)))


@pytest.mark.parametrize("k", [1, 2])
def test_v3_normalize_then_scale(k):
    c = dict(default_hf_config("deepseek_v3", tiny=True, max_layers=4),
             num_experts_per_tok=k, norm_topk_prob=True, routed_scaling_factor=2.5)
    graph = lower_hf_config_to_coreir(c, seq=5, router_dtype="float64").expand()
    feed = _feeds(graph)
    tokens = np.arange(5)
    logits = run_graph(graph, dict(feed, tokens=tokens[None])).outputs[0]
    np.testing.assert_allclose(logits[0], _Reference(c, feed).run(tokens), atol=1e-12, rtol=0)


def _kv_bytes(graph):
    return sum(prod(s.shape)*np.dtype(s.dtype).itemsize for s in graph.state_slots if s.name.endswith(".kv"))


@pytest.mark.parametrize("family,ratio", [("deepseek_v2", 80/9), ("deepseek_v3", 640/9)])
def test_full_mla_slots(family, ratio):
    c = default_hf_config(family)
    plain, auto = [lower_hf_config_to_coreir(c, ring_cap=8, mla_absorb=a).graph for a in (False, "auto")]
    assert len(auto.state_slots) == c["num_hidden_layers"]
    assert _kv_bytes(plain)/_kv_bytes(auto) == ratio
    assert all(s.shape == (8, 1, 576) for s in auto.state_slots)


@pytest.mark.parametrize("family", ["deepseek_v2", "deepseek_v3"])
@pytest.mark.parametrize("decode", [False, True])
def test_absorption(family, decode):
    c = default_hf_config(family, tiny=True, max_layers=4)
    c.update(num_attention_heads=4, num_key_value_heads=4)
    graphs = [lower_hf_config_to_coreir(c, seq=1 if decode else 9, ring_cap=5 if decode else None,
                                        router_dtype="float64", mla_absorb=a).expand() for a in (False, True)]
    assert _kv_bytes(graphs[0])/_kv_bytes(graphs[1]) >= 4
    equations = [dict(n.params).get("equation") for n in graphs[1].nodes]
    assert "ohv,hvr->ohr" not in equations and "bthr,hvr->bthv" in equations
    weights = _feeds(graphs[0])

    def logits(graph):
        if not decode:
            return run_graph(graph, dict(weights, tokens=np.arange(9)[None])).outputs[0]
        state, rows = {}, []
        for step in range(12):  # crosses the ring boundary twice
            result = run_graph(graph, dict(weights, tokens=np.array([[step]]), logical_pos=np.array(step)),
                               initial_state=state)
            state = result.state
            rows.append(result.outputs[0])
        return np.concatenate(rows, axis=1)

    plain, absorbed = map(logits, graphs)
    diff = np.max(abs(plain-absorbed))
    p, q = map(_softmax, (plain, absorbed))
    # Synthetic tokens represent one byte each.
    mbpb = 1000 * np.mean(np.sum(p*np.log2(p/q), axis=-1))
    print(f"{family} decode={decode} max error {diff:.6g}, {abs(mbpb):.3f} mBPB")
    assert diff < 1e-12 and abs(mbpb) < 1e-10


def test_absorption_policy():
    c = dict(default_hf_config("deepseek_v2", tiny=True, max_layers=1), kv_lora_rank=40, attention_bias=True)
    plain, auto, forced = [lower_hf_config_to_coreir(c, seq=4, mla_absorb=a).expand() for a in (False, "auto", True)]
    assert _kv_bytes(auto) == _kv_bytes(plain) < _kv_bytes(forced)
    feed = dict(_feeds(plain), tokens=np.arange(4)[None])
    np.testing.assert_allclose(*(run_graph(g, feed).outputs[0] for g in (plain, forced)), rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="mla_absorb"):
        lower_hf_config_to_coreir(c, mla_absorb="yes")


def _string(value):
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def _metadata(key, value):
    def scalar(item):
        if isinstance(item, str):
            return 8, _string(item)
        kind, fmt = {bool: (7, "?"), float: (6, "f"), int: (4, "I")}[type(item)]
        return kind, struct.pack("<"+fmt, item)

    if isinstance(value, list):
        raw = struct.pack("<IQ", scalar(value[0])[0], len(value)) + b"".join(scalar(v)[1] for v in value)
        kind = 9
    else:
        kind, raw = scalar(value)
    return _string(key)+struct.pack("<I", kind)+raw


def _tiny_gguf(path, kind):
    rng = np.random.default_rng(51)
    tokens = ["<s>", "</s>", "<unk>", *"abcdefghijklmnopqrstuvwxyz", "ab", "!", "Ġ"]
    meta = {
        "general.architecture": "llama", "llama.block_count": 1, "llama.embedding_length": 256,
        "llama.context_length": 32, "llama.attention.head_count": 4, "llama.feed_forward_length": 256,
        "llama.attention.layer_norm_rms_epsilon": 1e-6, "llama.rope.freq_base": 10000.,
        "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.merges": ["a b"],
        "tokenizer.ggml.bos_token_id": 0, "tokenizer.ggml.eos_token_id": 1, "tokenizer.ggml.add_bos_token": True,
        "tokenizer.ggml.token_type": [3, 3, 2] + [1]*29, "tokenizer.ggml.scores": [-1.5]*32,
        "tokenizer.chat_template": "{{ messages[0].content }}",
    }
    names = ["token_embd", "output_norm", *("blk.0."+name for name in (
        "attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"))]
    records = {}
    for name in names:
        codec = kind
        shape = (256, 256)
        if name.endswith("norm"):
            codec, shape, a = 0, (256,), np.ones(256, "<f4")
        elif name == "token_embd":
            codec, shape = 0, (len(tokens), 256)
            a = rng.normal(0, .1, shape).astype("<f4")
        elif kind == 12:
            codes = rng.integers(0, 16, shape)
            a = encode_gguf_blocks(codes, "gguf_q4_k", np.full(256, 1/1024), scales=np.ones((256, 8), int),
                                   mins=np.full((256, 8), 8), dmin=np.full(256, 1/1024))
        elif kind == 8:
            a = encode_gguf_blocks(rng.integers(-10, 11, shape), "gguf_q8_0", np.full(256*8, 1/1024))
        else:
            a = rng.normal(0, .005, shape).astype("<f4")
        records[name] = (shape, codec, a)
    return _write_gguf(path, meta, records)


def _write_gguf(path, meta, records):
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(records), len(meta)))
    for key, value in meta.items():
        header += _metadata(key, value)
    data = bytearray()
    for name, (shape, codec, a) in records.items():
        data.extend(bytes(-len(data) % 32))
        header += _string(name+".weight") + struct.pack("<I", len(shape))
        header += struct.pack("<"+"Q"*len(shape)+"IQ", *shape[::-1], codec, len(data))
        data += a.tobytes()
    path.write_bytes(header + bytes(-len(header) % 32) + data)
    return path


@pytest.mark.parametrize("kind", [12, 8, 0])
def test_standalone_gguf(tmp_path, kind, capsys):
    path = _tiny_gguf(tmp_path/"tiny.gguf", kind)
    assert list(tmp_path.iterdir()) == [path]
    meta = read_gguf_metadata(path)
    assert meta["tokenizer.ggml.scores"] == [-1.5]*32
    assert meta["tokenizer.ggml.token_type"][:3] == [3, 3, 2]
    with load_hf_model(tmp_path, backend="cpu_sme") as loaded:
        assert loaded.bundle.gguf_metadata == meta
        tok = loaded.tokenizer
        ids = tok.encode("abc!")
        assert ids == [0, 29, 5, 30] and tok.decode(ids) == "abc!"
        assert tok.chat_template == meta["tokenizer.chat_template"]
        assert loaded.hf_config.params["tie_word_embeddings"] and loaded.quant_format == "gguf"
        graph = lower_hf_config_to_coreir(loaded.hf_config, seq=len(ids)).expand()
        feed = loaded.bind_weights(dtype=np.float64)
        reference = run_graph(graph, dict(feed, tokens=np.array([ids]))).outputs[0][0, -1]
    with closing(load_hf_model(path, backend="cpu_sme", instantiate_engine=True)) as engine:
        logits = engine.batch_logits([ids])[0]
        assert logits.shape == (32,) and np.isfinite(logits).all() and logits.std() > 0
        np.testing.assert_allclose(logits, reference, atol=1e-4, rtol=0)
        events = list(engine.generate(GenerationRequest(ids, 2, temperature=0)))
        assert events[0].token_id == int(reference.argmax()) and events[-1].completion_tokens == 2
    with closing(selkie._resolve_serve_engine(path, backend="cpu_sme")) as engine:
        assert engine.info.max_model_len == 32
    assert cli.main(["run", str(path), "abc!", "--backend", "cpu_sme", "--quant", "gguf",
                     "--max-tokens", "2", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["backend"] == "cpu_sme" and result["completion_tokens"] == 2
    assert result["text"] == "".join(e.text_delta for e in events)
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("arch,family", [
    ("llama", "llama"), ("qwen2", "qwen2"), ("qwen3", "qwen3"), ("qwen3moe", "qwen3_moe"),
    ("mistral", "mistral"), ("gemma2", "gemma2"), ("gemma3", "gemma3_text"), ("phi3", "phi3"),
    ("deepseek2", "deepseek_v2"), ("mixtral", "mixtral")])
def test_metadata_mapping(arch, family):
    fields = {"block_count": 2, "embedding_length": 128, "attention.head_count": 4,
              "attention.head_count_kv": 2, "attention.key_length": 32, "rope.dimension_count": 16,
              "attention.sliding_window": 256, "rope.scaling.type": "linear", "rope.scaling.factor": 2.,
              "feed_forward_length": 640, "attn_logit_softcapping": 30., "final_logit_softcapping": 20.}
    if arch in ("qwen3moe", "mixtral", "deepseek2"):
        fields.update(expert_count=8, expert_used_count=2, expert_feed_forward_length=40, expert_shared_count=1)
    meta = {"general.architecture": arch, **{arch+"."+k: v for k, v in fields.items()}}
    shapes = {"token_embd.weight": (57, 128), "blk.0.attn_q.bias": (128,),
              "blk.0.ffn_gate.bias": (640,), "output.weight": (57, 128)}
    if "expert_count" in fields:
        shapes["blk.0.ffn_gate_exps.weight"] = (8, 40, 128)
    raw = gguf_metadata_to_hf_config(meta, shapes)
    assert raw["model_type"] == family and raw["vocab_size"] == 57
    assert raw["attention_bias"] and raw["mlp_bias"] and not raw["tie_word_embeddings"]
    assert raw["rope_dim"] == 16 and raw["rope_scaling"] == dict(type="linear", factor=2.)
    assert raw["sliding_window"] == 256 and raw["final_logit_softcapping"] == 20.
    assert parse_hf_config(raw).params["head_dim"] == 32
    if arch in ("qwen2", "qwen3", "qwen3moe"):
        assert raw["use_sliding_window"] and raw["max_window_layers"] == 2
        model = lower_hf_config_to_coreir(raw)
        assert all(v.window_kind == "sliding_attention" for v in model.stack.visits)
    if "expert_count" in fields:
        key = dict(qwen3moe="num_experts", mixtral="num_local_experts", deepseek2="n_routed_experts")[arch]
        assert (raw[key], raw["num_experts_per_tok"], raw["moe_intermediate_size"], raw["n_shared_experts"]) == (8, 2, 40, 1)


def test_gguf_names_and_bounds(tmp_path):
    for proj in ("gate", "up", "down"):
        for src, dest in (("_exps", "experts"), ("_shexp", "shared_expert"), (".7", "experts.7")):
            assert _gg_name(f"blk.3.ffn_{proj}{src}.weight") == f"layers.3.mlp.{dest}.{proj}_proj.weight"
    assert _gg_name("blk.2.ffn_gate_inp.weight") == "layers.2.mlp.gate.weight"
    assert _gg_name("blk.2.attn_qkv.weight") == "layers.2.self_attn.qkv_proj.weight"
    path = tmp_path/"broken.gguf"
    path.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 1)+_string("v")+struct.pack("<IIQ", 9, 8, 2**63))
    with pytest.raises(ValueError, match="array"):
        read_gguf_metadata(path)


class _Response(BytesIO):
    def __init__(self, data, status=200, **headers):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Length": str(len(data)), **headers}


def _mock_hub(monkeypatch, respond):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("HF_ENDPOINT", "https://hub.test")
    monkeypatch.setattr(urllib.request, "build_opener", lambda redirect: Mock(open=respond))


def _hub_file(monkeypatch, respond, **metadata):
    info = dict(sha="abc", siblings=[dict(rfilename="tiny.gguf", **metadata)])

    def open_url(req, timeout):
        if "/api/models/" in req.full_url:
            return _Response(json.dumps(info).encode())
        return respond(req)

    _mock_hub(monkeypatch, open_url)


def _snapshot(tmp_path):
    return tmp_path/"models--org--model/snapshots/abc"


@pytest.mark.parametrize("status", [200, 206])
def test_hub_download(tmp_path, monkeypatch, status):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    assert hf_hub.hf_cache_dir() == tmp_path/"hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path/"cache"))
    monkeypatch.setenv("HF_ENDPOINT", "https://hub.test")
    monkeypatch.setenv("HF_TOKEN", "test-token")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    root = tmp_path/"cache/models--org--repo"
    snapshot = root/"snapshots/abc123"
    snapshot.mkdir(parents=True)
    part = snapshot/"model.safetensors.part"
    part.write_bytes(b"abc")
    digest = sha256(b"abcdef").hexdigest()
    (snapshot/"model.safetensors.part.meta").write_text(json.dumps(dict(etag='"v1"', size=6, sha256=digest)))
    names = ["config.json", "tokenizer.json", "model.safetensors", "other.gguf", "readme.md", "trash.bin"]
    calls = []

    def respond(req, timeout):
        assert req.get_header("Authorization") == "Bearer test-token"
        calls.append(req.full_url)
        if req.full_url == "https://hub.test/api/models/org/repo/revision/main?blobs=true":
            return _Response(json.dumps(dict(sha="abc123", siblings=[dict(rfilename=n) for n in names])).encode())
        assert req.full_url.startswith("https://hub.test/org/repo/resolve/abc123/")
        assert not (root/"refs/main").exists()
        if req.full_url.endswith("model.safetensors"):
            assert req.get_header("Range") == "bytes=3-"
            assert req.get_header("If-range") == '"v1"'
            assert not (snapshot/"model.safetensors").exists()
            if status == 206:
                return _Response(b"def", 206, ETag='"v1"', **{"Content-Range": "bytes 3-5/6"})
            return _Response(b"abcdef")
        return _Response(b"{}")

    _mock_hub(monkeypatch, respond)
    assert hf_hub.resolve_or_download_hf_repo("org/repo") == snapshot
    assert len(calls) == 4 and (root/"refs/main").read_text() == "abc123"
    assert {p.name for p in snapshot.iterdir()} == set(names[:3]) | {".selkie_manifest.json"}
    assert (snapshot/"model.safetensors").read_bytes() == b"abcdef"
    monkeypatch.setattr(urllib.request, "build_opener", lambda *a: pytest.fail("offline network"))
    for flag in ("1", "YES", "True"):
        monkeypatch.setenv("HF_HUB_OFFLINE", flag)
        assert hf_hub.resolve_or_download_hf_repo("org/repo") == snapshot
        with pytest.raises(RuntimeError, match="HF_HUB_OFFLINE=1"):
            hf_hub.resolve_or_download_hf_repo("org/missing")
    (snapshot/"model.safetensors").unlink()
    with pytest.raises(RuntimeError, match="HF_HUB_OFFLINE"):
        hf_hub.resolve_or_download_hf_repo("org/repo")


def test_hub_validation(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert hf_hub.is_hf_repo_id("org/name-1.0_a")
    assert not hf_hub.is_hf_repo_id(Path("org/name"))
    Path("org/repo").mkdir(parents=True)
    assert not hf_hub.is_hf_repo_id("org/repo")
    monkeypatch.setattr(urllib.request, "build_opener", lambda *a: pytest.fail("unexpected network"))
    for bad in ("../escape", "/etc/passwd", "org/repo/../../bad", "org\\bad", "org/bad\0", "C:/repo", "a/./b"):
        assert not hf_hub.is_hf_repo_id(bad)
        with pytest.raises(ValueError):
            hf_hub.validate_relative_path(bad)
        with pytest.raises(ValueError):
            hf_hub.resolve_or_download_hf_repo("org/model", revision=bad)
    for bad in (".org/model", "org/model?x", "org/..bad", "org/model#x", "org/repo/sub"):
        assert not hf_hub.is_hf_repo_id(bad)
        with pytest.raises(ValueError):
            hf_hub.resolve_or_download_hf_repo(bad)
    monkeypatch.setenv("HF_ENDPOINT", "http://hub.test")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    with pytest.raises(ValueError, match="HTTPS"):
        hf_hub.resolve_or_download_hf_repo("org/model", cache_dir=tmp_path)
    dest = tmp_path/"models--org--model/snapshots/abc"
    dest.mkdir(parents=True)
    (dest/"nested").symlink_to(tmp_path, target_is_directory=True)
    info = dict(sha="abc", siblings=[dict(rfilename="nested/weights.gguf")])
    _mock_hub(monkeypatch, lambda *a, **kw: _Response(json.dumps(info).encode()))
    with pytest.raises(ValueError, match="cache path"):
        hf_hub.resolve_or_download_hf_repo("org/model", cache_dir=tmp_path, endpoint="https://hub.test",
                                           allow_patterns=["*.gguf"])
    assert not (tmp_path/"weights.gguf").exists()


def test_hub_incomplete(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    info = dict(sha="abc", siblings=[dict(rfilename="tiny.gguf")])
    responses = iter([_Response(json.dumps(info).encode()), _Response(b"abc", **{"Content-Length": "9"})])
    _mock_hub(monkeypatch, lambda *a, **kw: next(responses))
    with pytest.raises(RuntimeError, match="Incomplete"):
        hf_hub.resolve_or_download_hf_repo("org/model", cache_dir=tmp_path, endpoint="https://hub.test")
    root = tmp_path/"models--org--model"
    assert not (root/"snapshots/abc/tiny.gguf.part").exists()
    assert not (root/"snapshots/abc/tiny.gguf").exists() and not (root/"refs/main").exists()


@pytest.mark.parametrize("backend,quant", [("cpu_sme", "q8"), ("tpu_pallas", "mxfp4"),
                                           ("cpu_sme", "gguf"), ("tpu_pallas", "awq"), ("auto", "fp16")])
def test_cli_hub_and_adapter(tmp_path, monkeypatch, backend, quant):
    resolve = Mock(return_value=tmp_path)
    monkeypatch.setattr(hf_hub, "resolve_or_download_hf_repo", resolve)
    monkeypatch.setattr(hw_detect, "detect_hardware", lambda: hw_detect.HardwareProbeResult(platform="google_tpu"))
    adapter = Mock()
    imports = Mock(return_value=adapter)
    monkeypatch.setattr(selkie, "import_module", imports)
    run = Mock(return_value=0)
    monkeypatch.setattr(server, "run_server", run)
    assert cli.main(["serve", "org/repo", "--backend", backend, "--quant", quant]) == 0
    resolve.assert_called_once_with("org/repo")
    key = "tpu_pallas" if backend == "auto" else backend
    imports.assert_called_once_with(f".backends.{key}.serve_adapter", "selkie")
    adapter.create_serve_engine.assert_called_once_with(tmp_path, quant=quant, max_model_len=4096,
                                                        served_model_name="org/repo")
    assert run.call_args.args[0] is adapter.create_serve_engine.return_value


def test_run_echo(capsys, monkeypatch):
    monkeypatch.setattr(hf_hub, "resolve_or_download_hf_repo", lambda *a: pytest.fail("echo used network"))
    args = ["run", "org/demo", "hello", "--backend", "echo"]
    assert cli.main(args) == 0
    assert capsys.readouterr().out == "Echo: hello\n"
    assert cli.main(args+["--max-tokens", "3", "--temperature", "0.1", "--json",
                          "--served-model-name", "demo"]) == 0
    assert json.loads(capsys.readouterr().out) == dict(model="demo", backend="echo", prompt="hello", text="Ech",
                                                       prompt_tokens=5, completion_tokens=3, finish_reason="length")


def test_router_sources():
    stock = kernels._router_source("scalar", False)
    glue = glue_fuse_source(InklingMSConfig(), standalone=False)
    b1 = kernels.b1_completion_msl(glue)
    for source, name in ((stock, "router_top8"), (glue, "glue_top8"), (b1, "b1_top8")):
        assert f"inline void {name}(" in source
        assert "atomic_fetch_add_explicit(&counts" not in source and "atomic_uint counts" not in source
        assert "threadgroup uint counts[128]" in source and "uint routes=8*ctl.live;" in source
        assert source.count("for(uint q=0;q<routes;q++)") == 2
        assert "simd_prefix_exclusive_sum(count)" in source and "uint dst=starts[tid]" in source
        assert "a.inv[q]=dst;" in source and "a.lhs[dst]=q/8;" in source
    assert "ms_router_top8_t8(LAYER,FP(bias,3),GRID)" in stock
    assert "ms_glue_router_top8_t8(LAYER,FP(bias,3),GRID)" in glue
    assert "ms_glue_router_gemv_top8_1tg(LAYER,BF(w,3),FP(bias,4),GRID)" in glue
    assert "ms_b1_router_gemv_top8_t8(LAYER,BF(w,3),FP(bias,4),device atomic_uint *parts [[buffer(5)]]" in b1
    assert "device atomic_uint *tmp [[buffer(6)]]" in b1


@pytest.mark.parametrize("batch", [*range(9), 16, 32, 128])
def test_scatter_order(batch):
    rng = np.random.default_rng(72)
    scores = rng.integers(0, 3, (batch, 128))
    scores[:10] = 0
    chosen = np.argsort(-scores, kind="stable")[:, :8].ravel()

    def scatter(order):
        counts = np.zeros(128, int)
        for tid in order:
            counts[tid] = sum(chosen == tid)
        starts = counts.cumsum()-counts
        tiles = (counts+7)//8
        runs = tiles.cumsum()-tiles
        expert, start, length = np.empty((3, tiles.sum()), int)
        inv, lhs = np.empty((2, len(chosen)), int)
        for tid in order:
            run, dst = runs[tid], starts[tid]
            for j in range(0, counts[tid], 8):
                expert[run], start[run], length[run] = tid, dst+j, min(8, counts[tid]-j)
                run += 1
            for q, e in enumerate(chosen):
                if e == tid:
                    inv[q], lhs[dst] = dst, q//8
                    dst += 1
        return inv, lhs, starts, expert, start, length, tiles.sum()

    expected = scatter(range(128))
    inv, lhs, starts, expert, start, length, n_runs = expected
    ordered = np.argsort(chosen, kind="stable")
    np.testing.assert_array_equal(inv[ordered], np.arange(batch*8))
    np.testing.assert_array_equal(lhs, ordered//8)
    np.testing.assert_array_equal(np.repeat(expert, length), np.sort(chosen))
    np.testing.assert_array_equal(start, length.cumsum()-length)
    assert n_runs == len(length) and max(length, default=0) == min(8, batch)
    for _ in range(8):
        for a, b in zip(expected, scatter(rng.permutation(128))):
            np.testing.assert_array_equal(a, b)
    # A legal reversed arrival order changes atomic offsets within repeated experts.
    next_slot = starts.copy()
    atomic = np.empty_like(inv)
    for q in reversed(range(len(chosen))):
        atomic[q] = next_slot[chosen[q]]
        next_slot[chosen[q]] += 1
    assert np.array_equal(atomic, inv) == (batch < 2)


@pytest.mark.parametrize("family", ["llama", "inkling_2_mini"])
def test_nvfp4_fence(family):
    c = default_hf_config(family, tiny=True, max_layers=2)
    off = lower_hf_config_to_coreir(dict(c, nvfp4=False))
    assert off.structural_sha256() == lower_hf_config_to_coreir(c).structural_sha256()
    g = lower_hf_config_to_coreir(dict(c, nvfp4=True)).expand()
    fences = [n for n in g.nodes if n.op == CoreOp.QuantDequant]
    assert fences
    if family == "inkling_2_mini":
        assert any(".experts." in g.values[n.inputs[0]].name for n in fences)
    for n in fences:
        assert is_rounding_fence(n) and dict(n.meta.attrs)["format"] == "nvfp4"
        assert dict(n.params) == dict(codec="identity", group_size=16)


@pytest.mark.parametrize("span,tag", [(None, "v1"), ("bad", "v1"), ("bytes 2-5/6", "v1"),
                                       ("bytes 3-4/6", "v1"), ("bytes 3-5/6", "v2")])
def test_reject_invalid_resume(tmp_path, monkeypatch, span, tag):
    dest = _snapshot(tmp_path)
    dest.mkdir(parents=True)
    (dest/"tiny.gguf.part").write_bytes(b"abc")
    (dest/"tiny.gguf.part.meta").write_text(json.dumps(dict(etag="v1", size=6, sha256=None)))
    headers = {} if span is None else {"Content-Range": span}
    _hub_file(monkeypatch, lambda req: _Response(b"def", 206, ETag=tag, **headers))
    with pytest.raises(RuntimeError, match="Content-Range|ETag"):
        hf_hub.resolve_or_download_hf_repo("org/model", cache_dir=tmp_path)
    assert not list(dest.glob("tiny.gguf*"))


@pytest.mark.parametrize("saved", [None, "bad", json.dumps(dict(etag="old", size=8, sha256=None))])
def test_orphan_part_restart(tmp_path, monkeypatch, saved):
    dest = _snapshot(tmp_path)
    dest.mkdir(parents=True)
    (dest/"tiny.gguf.part").write_bytes(b"bad")
    if saved:
        (dest/"tiny.gguf.part.meta").write_text(saved)

    def restart(req):
        assert not req.has_header("Range") and not req.has_header("If-range")
        return _Response(b"abcdef")

    _hub_file(monkeypatch, restart, lfs=dict(size=6, sha256=sha256(b"abcdef").hexdigest()))
    hf_hub.resolve_or_download_hf_repo("org/model", cache_dir=tmp_path)
    assert (dest/"tiny.gguf").read_bytes() == b"abcdef"
    assert not list(dest.glob("*.part*"))


@pytest.mark.parametrize("source", ["lfs", "ETag", "X-Linked-Etag", "X-Linked-Size", "size"])
def test_authoritative_integrity(tmp_path, monkeypatch, source):
    digest = sha256(b"original").hexdigest()
    lfs, headers = {}, {}
    if source == "lfs":
        lfs["sha256"] = digest
    elif source == "size":
        lfs["size"] = 10
    else:
        headers[source] = "10" if source.endswith("Size") else f'"{digest}"'
    _hub_file(monkeypatch, lambda req: _Response(b"modified", **headers), lfs=lfs)
    with pytest.raises(RuntimeError, match="SHA-256|size"):
        hf_hub.resolve_or_download_hf_repo("org/model", cache_dir=tmp_path)
    assert not list(_snapshot(tmp_path).glob("tiny.gguf*"))


def test_interruption_resume_and_full_digest(tmp_path, monkeypatch):
    class Interrupted(_Response):
        def read(self, size=-1):
            if self.tell():
                raise http.client.IncompleteRead(b"", 3)
            return super().read(size)

    digest = sha256(b"abcdef").hexdigest()
    _hub_file(monkeypatch, lambda req: Interrupted(b"abc", ETag="v1", **{"Content-Length": "6"}),
              lfs=dict(size=6, sha256=digest))
    with pytest.raises(RuntimeError, match="Hub download failed"):
        hf_hub.resolve_or_download_hf_repo("org/model", cache_dir=tmp_path)
    snapshot = _snapshot(tmp_path)
    assert json.loads((snapshot/"tiny.gguf.part.meta").read_text()) == dict(etag="v1", size=6, sha256=digest)
    assert (snapshot/"tiny.gguf.part").read_bytes() == b"abc"
    (snapshot/"tiny.gguf.part").write_bytes(b"xyz")

    def resume(req):
        assert req.get_header("Range") == "bytes=3-" and req.get_header("If-range") == "v1"
        return _Response(b"def", 206, ETag="v1", **{"Content-Range": "bytes 3-5/6"})

    _hub_file(monkeypatch, resume, lfs=dict(size=6, sha256=digest))
    with pytest.raises(RuntimeError, match="SHA-256"):
        hf_hub.resolve_or_download_hf_repo("org/model", cache_dir=tmp_path)
    assert not list(snapshot.glob("tiny.gguf*"))


def test_concurrent_download_once(tmp_path, monkeypatch):
    ready = Barrier(2, timeout=5)
    entered, release = Event(), Event()
    info = json.dumps(dict(sha="abc", siblings=[dict(rfilename="tiny.gguf")])).encode()
    downloads = []

    def respond(req, timeout):
        if "/api/models/" in req.full_url:
            ready.wait()
            return _Response(info)
        downloads.append(req)
        entered.set()
        assert release.wait(5)
        return _Response(b"one complete model")

    _mock_hub(monkeypatch, respond)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(hf_hub.resolve_or_download_hf_repo, "org/model", cache_dir=tmp_path) for _ in range(2)]
        assert entered.wait(5)
        release.set()
        assert all(f.result(timeout=5) == _snapshot(tmp_path) for f in futures)
    assert len(downloads) == 1
    assert (_snapshot(tmp_path)/"tiny.gguf").read_bytes() == b"one complete model"


def test_hub_redirects(monkeypatch, tmp_path):
    def inspect_redirect(handler):
        def request(req, timeout):
            assert req.get_header("Authorization") == "Bearer private"
            for target in ("http://other.test", "https://user:pass@hub.test/a", "file:///local", "ftp://host/f",
                           "http://127.0.0.1:9001/a", "http://localhost:9000/a"):
                with pytest.raises(ValueError, match="Unsafe Hub redirect"):
                    handler.redirect_request(req, None, 302, "Found", {}, target)
            redirect = handler.redirect_request(req, None, 302, "Found", {}, "https://cdn.test/a")
            assert not redirect.has_header("Authorization")
            assert handler.redirect_request(req, None, 302, "Found", {}, "http://127.0.0.1:9000/a")
            return _Response(json.dumps(dict(sha="abc", siblings=[dict(rfilename="tiny.gguf")])).encode())
        return Mock(open=request)

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(urllib.request, "build_opener", inspect_redirect)
    hf_hub.resolve_or_download_hf_repo("org/model", cache_dir=tmp_path, token="private",
                                       endpoint="http://127.0.0.1:9000")
    with pytest.raises(ValueError, match="Unsafe Hub redirect"):
        hf_hub._HubRedirect().redirect_request(None, None, 302, "", {}, "http://127.0.0.1:9000")


def test_redirect_lfs_digest_is_verified(monkeypatch, tmp_path):
    def response(req):
        headers = {"X-Linked-Etag": sha256(b"original").hexdigest(), "X-Linked-Size": "8"}
        hf_hub._HubRedirect().redirect_request(req, None, 302, "Found", headers, "https://cdn.test/file")
        return _Response(b"modified")

    _hub_file(monkeypatch, response)
    with pytest.raises(RuntimeError, match="SHA-256"):
        hf_hub.resolve_or_download_hf_repo("org/model", cache_dir=tmp_path)
    assert not list(_snapshot(tmp_path).glob("tiny.gguf*"))


def test_external_hub_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    snapshot = _snapshot(tmp_path)
    snapshot.mkdir(parents=True)

    def resolve(pattern=None):
        return hf_hub.resolve_or_download_hf_repo("org/model", revision="abc", cache_dir=tmp_path,
                                                 allow_patterns=pattern)

    with pytest.raises(RuntimeError, match="OFFLINE"):
        resolve()
    blobs = snapshot.parent.parent/"blobs"
    blobs.mkdir()
    (blobs/"weights").write_bytes(b"model")
    (snapshot/"tiny.gguf").symlink_to("../../blobs/weights")
    assert resolve() == resolve("*.gguf") == snapshot
    with pytest.raises(RuntimeError, match="OFFLINE"):
        resolve("*.safetensors")
    partial = snapshot/"other.part"
    partial.touch()
    with pytest.raises(RuntimeError, match="OFFLINE"):
        resolve()
    partial.unlink()
    (snapshot/"escape").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="cache path"):
        resolve()


def test_filtered_manifest(tmp_path, monkeypatch):
    _hub_file(monkeypatch, lambda req: _Response(b"model"))
    snapshot = hf_hub.resolve_or_download_hf_repo("org/model", cache_dir=tmp_path, allow_patterns="*.gguf")
    monkeypatch.setenv("HF_HUB_OFFLINE", "true")
    assert hf_hub.resolve_or_download_hf_repo("org/model", cache_dir=tmp_path, allow_patterns="*.gguf") == snapshot
    with pytest.raises(RuntimeError, match="OFFLINE"):
        hf_hub.resolve_or_download_hf_repo("org/model", cache_dir=tmp_path, allow_patterns="*.json")


@pytest.mark.parametrize("error", [http.client.IncompleteRead(b"a", 3), urllib.error.URLError("offline"),
                                   OSError("connection lost")])
def test_cli_hub_network_json(monkeypatch, tmp_path, capsys, error):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    _hub_file(monkeypatch, Mock(side_effect=error))
    assert cli.main(["run", "org/model", "hello", "--json"]) == 1
    captured = capsys.readouterr()
    assert "Hub download failed" in json.loads(captured.out)["error"]
    assert "Traceback" not in captured.err


def _architecture_gguf(tmp_path, arch, *, experts=None, bf16=False):
    fields = {"embedding_length": 16, "attention.head_count": 2, "attention.head_count_kv": 2,
              "attention.key_length": 8, "block_count": 1, "feed_forward_length": 24, "context_length": 64}
    records = {}

    def tensor(name, *shape, gain=0.):
        a = np.full(shape, gain, "<f4")
        codec = 0
        if bf16 and name.endswith("norm"):
            a = (a.view("<u4") >> 16).astype("<u2")
            codec = 30
        records[name] = (shape, codec, a)

    tensor("token_embd", 4, 16)
    for name in ("output_norm", "blk.0.attn_norm", "blk.0.ffn_norm"):
        tensor(name, 16, gain=1.25)
    tensor("blk.0.attn_output", 16, 16)
    if arch == "phi3":
        fields.update({"rope.scaling.type": "longrope", "rope.scaling.original_context_length": 16})
        tensor("rope_factors_short", 4, gain=1.)
        tensor("rope_factors_long", 4, gain=2.)
        tensor("blk.0.attn_qkv", 48, 16)
        tensor("blk.0.ffn_up", 48, 16)
        tensor("blk.0.ffn_down", 16, 24)
    else:
        for proj in "qkv":
            tensor("blk.0.attn_"+proj, 16, 16)
        if arch.startswith("gemma"):
            tensor("blk.0.attn_post_norm", 16, gain=.875)
            tensor("blk.0.ffn_post_norm", 16, gain=1.75)
            if arch == "gemma3":
                for proj in "qk":
                    tensor("blk.0.attn_"+proj+"_norm", 8, gain=1.5)
        if experts:
            fields.update(expert_count=8, expert_used_count=2)
            tensor("blk.0.ffn_gate_inp", 8, 16)
        for proj, shape in (("gate", (24, 16)), ("up", (24, 16)), ("down", (16, 24))):
            label = "blk.0.ffn_"+proj
            if experts == "stacked":
                tensor(label+"_exps", 8, *shape, gain=2.)
            elif experts == "separate":
                for i in range(8):
                    tensor(f"{label}.{i}", *shape, gain=2.)
            else:
                tensor(label, *shape)
        if arch == "llama":
            tensor("rope_freqs", 4, gain=1.)
    meta = {"general.architecture": arch, "tokenizer.ggml.tokens": ["a", "b", "c", "d"],
            **{f"{arch}.{k}": v for k, v in fields.items()}}
    return _write_gguf(tmp_path/"model.gguf", meta, records)


@pytest.mark.parametrize("arch", ["gemma2", "gemma3"])
@pytest.mark.parametrize("bf16", [False, True])
def test_gemma_effective_norm(tmp_path, arch, bf16):
    path = _architecture_gguf(tmp_path, arch, bf16=bf16)
    expected = {"norm": 1.25, "layers.0.input_layernorm": 1.25, "layers.0.post_attention_layernorm": .875,
                "layers.0.pre_feedforward_layernorm": 1.25, "layers.0.post_feedforward_layernorm": 1.75}
    if arch == "gemma3":
        expected.update({f"layers.0.self_attn.{p}_norm": 1.5 for p in "qk"})
    with load_hf_model(path, "cpu", strict_backend=False) as loaded:
        wire, feed = loaded._bind(None), loaded.bind_weights(dtype=np.float64)
        for label, gain in expected.items():
            key = label+".weight"
            assert wire[key].dtype == np.float32
            np.testing.assert_array_equal(wire[key], gain-1)
            width = feed[key].size
            x = np.arange(1., width+1).reshape(1, 1, width)
            g = _Builder({key: (width,)}, loaded.hf_config)
            graph = g.finish(g.norm(g.arg("x", x.shape), label))
            y = run_graph(graph, {"x": x, key: feed[key]}).outputs[0]
            ref = x/np.sqrt((x*x).mean()+loaded.hf_config.params["rms_norm_eps"])*gain
            np.testing.assert_allclose(y, ref, rtol=0, atol=1e-15)


@pytest.mark.parametrize("arch", ["llama", "phi3"])
def test_gguf_auxiliary_rope(tmp_path, arch):
    with load_hf_model(_architecture_gguf(tmp_path, arch), "cpu", strict_backend=False) as loaded:
        assert loaded.lowered.report.ok
        assert not any("rope_" in k for k in loaded.bind_weights())
        if arch == "phi3":
            scaling = loaded.hf_config.params["rope_scaling"]
            assert scaling["short_factor"] == (1.,)*4 and scaling["long_factor"] == (2.,)*4


@pytest.mark.parametrize("mode", ["stacked", "separate"])
def test_llama_mixtral(tmp_path, mode):
    with load_hf_model(_architecture_gguf(tmp_path, "llama", experts=mode), "cpu", strict_backend=False) as loaded:
        assert loaded.family == "mixtral"
        p = loaded.hf_config.params
        assert (p["num_local_experts"], p["num_experts_per_tok"], p["intermediate_size"]) == (8, 2, 24)
        assert "layers.0.block_sparse_moe.gate.weight" in loaded._sources
        feed = loaded.bind_weights()
        for name, label in (("gate", "w1"), ("up", "w3"), ("down", "w2")):
            assert f"layers.0.block_sparse_moe.experts.7.{label}.weight" in loaded._sources
            w = feed[f"layers.0.mlp.experts.{name}_proj.weight"]
            assert w.shape == ((8, 16, 24) if name == "down" else (8, 24, 16))
            np.testing.assert_array_equal(w, 2.)


@pytest.mark.parametrize("layers,experts,planes", [(1000000, 0, 0), (1, 100000, 0), (5, 0, 0),
                                                  (1, 8, 0), (1, 8, 4), (1, 4096, 4097)])
def test_gguf_bounds_before_expansion(tmp_path, monkeypatch, layers, experts, planes):
    records = {"token_embd": ((4, 16), 0, np.zeros((4, 16), "<f4"))}
    if planes:
        shape = (planes, 1, 1)
        records["blk.0.ffn_gate_exps"] = (shape, 0, np.zeros(shape, "<f4"))
    path = _write_gguf(tmp_path/"bad.gguf", {"general.architecture": "llama", "llama.block_count": layers,
                                           "llama.expert_count": experts}, records)
    monkeypatch.setattr("selkie.serve.hf_loader.parse_hf_config", lambda *a: pytest.fail("too late"))
    with pytest.raises(ValueError, match="GGUF (block_count|expert)"):
        load_hf_model(path, "cpu", strict_backend=False)


@pytest.mark.parametrize("pre,expected", [("llama-bpe", [2, 0]), ("llama3", [2, 0]), ("qwen2", [0]*4),
                                          ("deepseek-llm", [0]*4), ("deepseek-r1-qwen", [0]*4)])
def test_gguf_modern_bpe(pre, expected):
    meta = {"tokenizer.ggml.pre": pre, "tokenizer.ggml.tokens": ["1", "11", "111", "1111"],
            "tokenizer.ggml.merges": ["1 1", "11 1", "11 11"]}
    assert _gg_tokenizer(meta, {}).encode("1111") == expected


@pytest.mark.parametrize("kind", ["llama", "spm", "unigram", "t5"])
def test_gguf_piece_types_and_stops(kind):
    meta = {"tokenizer.ggml.model": kind,
            "tokenizer.ggml.tokens": ["<unk>", "a", "b", "ab", "<stop>", "!", "<end>", "<0x43>"],
            "tokenizer.ggml.token_type": [2, 1, 1, 5, 3, 4, 3, 6],
            "tokenizer.ggml.scores": [0., -1., -1., 100., 100., 100., 100., 100.],
            "tokenizer.ggml.eos_token_id": 4, "tokenizer.ggml.eot_token_id": 6,
            "tokenizer.ggml.eom_token_id": 5, "tokenizer.ggml.eos_token_ids": [4, 2]}
    tok = _gg_tokenizer(meta, {})
    assert tok.encode("ab!C") == [1, 2, 5, 7]
    assert "ab" not in tok.vocab and "<stop>" not in (tok._sp_scores if kind == "llama" else tok._scores)
    assert tok.eos_token_ids == (4, 6, 5, 2)


def test_auto_gguf_cli(tmp_path, monkeypatch, capsys):
    path = _tiny_gguf(tmp_path/"tiny.gguf", 0)
    monkeypatch.setattr(hw_detect, "detect_hardware", lambda: pytest.fail("unexpected device discovery"))
    assert cli.main(["run", str(path), "abc!", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["backend"] == "cpu_sme"

    def serve(engine, **kwargs):
        with closing(engine):
            assert engine.info.backend == "cpu_sme"
    monkeypatch.setattr(server, "run_server", serve)
    assert cli.main(["serve", str(path)]) == 0


def _fences(graph):
    return {graph.values[n.inputs[0]].name: dict(n.meta.attrs)["format"]
            for n in graph.nodes if n.op == CoreOp.QuantDequant}


@pytest.mark.parametrize("family", ["inkling_2_mini", "cohere", "gpt_oss"])
def test_nvfp4_exclusions(family):
    c = dict(default_hf_config(family, tiny=True, max_layers=2), nvfp4=True, tie_word_embeddings=False)
    if family == "cohere":
        c.update(head_dim=16, use_qk_norm=True)
    graph = lower_hf_config_to_coreir(c).expand()
    fences = _fences(graph)
    assert "nvfp4" in fences.values()
    assert not any(any(label in key for label in ("_conv", "relative", "kv_taps", "norm", "mlp.gate.",
                                                   "mlp.router.", "lm_head", "embed_tokens")) for key in fences)
    if family == "gpt_oss":
        assert sum(fmt == "mxfp4" for fmt in fences.values()) == 6


def test_nvfp4_layer_specific_templates():
    c = dict(default_hf_config("llama", tiny=True, max_layers=3), nvfp4=True)
    for name in ("layers.0.self_attn.q_proj.weight", "layers.1.mlp.gate_proj.weight"):
        g = lower_hf_config_to_coreir(c, nvfp4_weights=frozenset([name])).expand()
        assert _fences(g) == {name: "nvfp4"}
    assert not _fences(lower_hf_config_to_coreir(c, nvfp4_weights=frozenset()).expand())


def test_nvfp4_physical_binding(tmp_path):
    arrays = _checkpoint(tmp_path, "llama", "nvfp4_g16")
    base = "model.layers.0.mlp.down_proj."
    n, k = arrays[base+"weight"].shape
    arrays[base+"weight"] = np.full((n, k//2), 0x22, np.uint8)
    arrays[base+"weight_scale"] = np.full((n, k//16), 56, np.uint8)
    arrays[base+"weight_scale_2"] = np.array([.125], "f4")
    _write_safetensors(tmp_path/"model.safetensors", arrays)
    expected = {"layers.0.mlp.down_proj.weight": "nvfp4"}
    with load_hf_model(tmp_path, "cpu") as loaded:
        assert _fences(loaded.lowered.expand()) == expected
    with closing(load_hf_model(tmp_path, "cpu", instantiate_engine=True)) as engine:
        assert _fences(engine._executor.plan(1, 1, 8)[0]) == expected
        assert np.isfinite(engine.batch_logits([[3, 4]])).all()
