"""Qwen4 PLE + speculative decoding, with optional live Metal 4 execution."""
from contextlib import closing
from dataclasses import asdict, replace
import json
import platform
import re
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.metal4 import build_ext, qwen4_plan as native, serve_adapter as adapter
from selkie.backends.metal4_nax import qwen4_engine as reference
from selkie.models.qwen4 import Qwen4Config
from selkie.numeric import bf16_fence_np as bf
from selkie.serve import load_hf_model
from selkie.serve.engine import GenerationRequest
from selkie.tests.test_qwen4_direct_m4 import _Allocator, _decode_bf16, _tensors, metal
from selkie.tests.test_qwen4_ple import CONV, TOK, _StagingOracle, _checkpoint, _fixture, _tiny, _write
from selkie.tests.test_wave61d_unified_serve import _tokenizer


PROMPT = [3, 19, 27, 127, 71, 32, 25, 18, 9, 77, 10, 90, 33]
INDEX = "model.safetensors.index.json"


def _manifest(c):
    """HF names and unfused shapes, independent of the loader's aliases and graph."""
    d, w, r = c.d_model, 4*c.d_model, c.hc_rank
    e, f, h = c.experts, c.expert_dim, c.head_dim
    a, kv = c.n_heads*h, c.kv_heads*h
    names = {
        "fc_embedding.weight": ("fc_embedding.weight", (d, d)),
        "fc_hidden.weight": ("fc_hidden.weight", (d, d)),
        "pre_fc_norm_embedding.weight": ("pre_fc_norm_embedding.weight", (d,)),
        "pre_fc_norm_hidden.weight": ("pre_fc_norm_hidden.weight", (w,)),
    }
    for prefix, dest in (("hyper_connection_mixer", "mixer"),
                         ("layers.0.attn_hyper_connection", "l0.attn_hc"),
                         ("layers.0.mlp_hyper_connection", "l0.mlp_hc")):
        names[prefix+".hc_norm.weight"] = dest+".hc_norm.weight", (w,)
        names[prefix+".input_mix_weight_down.weight"] = dest+".down", (r, w)
        names[prefix+".input_mix_weight_up.weight"] = dest+".up", (w, r)
        if dest != "mixer":
            names[prefix+".block_inject_weight.weight"] = dest+".block_inject", (4, w)
    layer = {
        "mlp.experts.down_proj": ("experts.down_proj", (e, d, f)),
        "mlp.experts.gate_up_proj": ("experts.gate_up_proj", (e, 2*f, d)),
        "mlp.gate.weight": ("router.weight", (e, d)),
        "mlp.shared_expert.down_proj.weight": ("down_proj.weight", (d, f)),
        "mlp.shared_expert.gate_proj.weight": ("gate_proj.weight", (f, d)),
        "mlp.shared_expert.up_proj.weight": ("up_proj.weight", (f, d)),
        "mlp.shared_expert_gate.weight": ("shared_expert_gate.weight", (1, d)),
        "self_attn.indexer.index_qk_proj.weight": ("index_qk.weight", ((c.index_heads+1)*c.index_dim, d)),
        "self_attn.indexer.k_layernorm.weight": ("index_k_norm.weight", (c.index_dim,)),
        "self_attn.indexer.q_layernorm.weight": ("index_q_norm.weight", (c.index_dim,)),
        "self_attn.k_norm.weight": ("k_norm.weight", (h,)),
        "self_attn.k_proj.weight": ("k_proj.weight", (kv, d)),
        "self_attn.o_proj.weight": ("o_proj.weight", (d, a)),
        "self_attn.q_norm.weight": ("q_norm.weight", (h,)),
        "self_attn.q_proj.weight": ("q_gate_proj.weight", (2*a, d)),
        "self_attn.v_proj.weight": ("v_proj.weight", (kv, d)),
    }
    names.update({"layers.0."+k: ("l0."+v, shape) for k, (v, shape) in layer.items()})
    assert len(names) == 31
    return {"mtp."+k: v for k, v in names.items()}


def _indexed(root, *, ple=True, per_expert=False):
    c = _tiny() if ple else Qwen4Config.tiny()
    if ple:
        raw, index = _checkpoint(root)
    else:
        raw = dict(asdict(c), model_type="qwen4_35b_a3b")
        target = _tensors(c)[0]
        if per_expert:
            for i in range(c.layers):
                gu = target.pop(f"l{i}.experts.gate_up_proj")
                down = target.pop(f"l{i}.experts.down_proj")
                for j in range(c.experts):
                    prefix = f"layers.{i}.mlp.experts.{j}."
                    target[prefix+"gate_proj.weight"], target[prefix+"up_proj.weight"] = np.split(gu[j], 2)
                    target[prefix+"down_proj.weight"] = down[j]
        index = _write(root/"text.safetensors", target)
    _tokenizer(root, 120)  # Padded embeddings and LM head have 128 rows.
    text = raw.get("text_config", raw)
    text.update(mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False,
                mtp=dict(hybrid=True, layer_types=["full_attention"], num_hidden_layers=1,
                         mtp_use_hidden_state_from_layer=None, rope_theta=10000000))
    (root/"config.json").write_text(json.dumps(raw))
    draft = _tensors(replace(c, ple_layer_ids=()))[1]
    tensors = {key: draft[name] for key, (name, _) in _manifest(c).items()}
    for i in range(3):
        index.update(_write(root/f"draft-{i}.safetensors", {k: tensors[k] for k in sorted(tensors)[i::3]}))
    (root/INDEX).write_text(json.dumps(dict(weight_map=index)))
    return raw, index, draft


def test_exact_mtp_checkpoint(tmp_path):
    real = Qwen4Config(ple_layer_ids=(2,), codec="bf16")
    _, kinds, ple = native._weight_config(real, None, None, ...)
    target, draft = native._source_shapes(real, kinds, ple)
    manifest = _manifest(real)
    aliases = native._weight_aliases(draft, ("full_attention",))
    assert len(target)+len(manifest) == 1002
    assert {k: (aliases[k[4:]], draft[aliases[k[4:]]]) for k in manifest} == manifest

    _, index, raw = _indexed(tmp_path)
    index["mtp.layers.0.rotary_emb.inv_freq"] = "ignored.safetensors"
    (tmp_path/INDEX).write_text(json.dumps(dict(weight_map=index)))
    for flag in (True, False):
        w = native.load_qwen4_native_weights(tmp_path, codec="bf16", ext=object(), use_mtp=flag)
        try:
            assert w.stats.shards_read == (4 if flag else 1)
            assert w.stats.tensors_loaded == 107 + 31*flag
            if not flag:
                assert w.draft is None
                continue
            for key in ("embed_tokens", "lm_head"):
                assert w.target[key] is w.draft[key]
            assert w.draft["embed_tokens"] is not w.draft["lm_head"]
            assert sum("norm" in k for k in raw) == 9
            expected = raw.copy()
            for dest, keys in (("qkv_idx", ("q_gate_proj", "k_proj", "v_proj", "index_qk")),
                               ("shared_gu", ("gate_proj", "up_proj"))):
                expected["l0."+dest] = np.concatenate([expected.pop("l0."+k+".weight") for k in keys])
            assert set(w.draft) == set(expected) | {"embed_tokens", "lm_head"}
            for key, value in expected.items():
                if "norm" in key:
                    value = value + 1.
                elif key not in ("l0.router.weight", "l0.shared_expert_gate.weight"):
                    value = (value.view("u4") >> 16).astype("u2")
                assert w.draft[key].dtype == value.dtype
                np.testing.assert_array_equal(w.draft[key], value, err_msg=key)
        finally:
            w.ple_table.close()


def test_mtp_tensor_rejection_and_opt_out(tmp_path):
    _, index, _ = _indexed(tmp_path)
    shapes = native._source_shapes(_tiny(), ("linear_attention",)*3+("full_attention",), 1)
    for name in _manifest(_tiny()):
        with pytest.raises(ValueError, match="missing Qwen4 tensor"):
            native._select_shards(tmp_path, {k: v for k, v in index.items() if k != name}, shapes,
                                  ("linear_attention",)*3+("full_attention",))
    for key in ("mtp.embed_tokens.weight", "mtp.lm_head.weight", "mtp.norm.weight",
                "model.language_model.mtp.layers.0.ple.key_proj.weight", "mtp.vision.weight"):
        (tmp_path/INDEX).write_text(json.dumps(dict(weight_map=index | {key: "absent"})))
        with pytest.raises(ValueError, match="unexpected Qwen4 MTP tensor"):
            native.load_qwen4_native_weights(tmp_path, ext=object())
    bad = {k: v for k, v in index.items() if not k.startswith("mtp.")}
    bad["mtp.rotary_emb.inv_freq"] = "absent"
    (tmp_path/INDEX).write_text(json.dumps(dict(weight_map=bad)))
    with pytest.raises(ValueError, match="missing Qwen4 tensor"):
        native.load_qwen4_native_weights(tmp_path, ext=object())
    key = "mtp.pre_fc_norm_hidden.weight"
    index.update(_write(tmp_path/"bad.safetensors", {key: np.zeros((4, 64), "f")}))
    (tmp_path/INDEX).write_text(json.dumps(dict(weight_map=index)))
    with pytest.raises(ValueError, match="expected"):
        native.load_qwen4_native_weights(tmp_path, ext=object())
    with pytest.raises(TypeError, match="use_mtp"):
        native.load_qwen4_native_weights(tmp_path, use_mtp=1)
    weights = native.load_qwen4_native_weights(tmp_path, ext=object(), use_mtp=False)
    with closing(weights.ple_table):
        assert weights.draft is None


@pytest.mark.parametrize("change", [
    {"mtp_num_hidden_layers": v} for v in (True, 0, 2, 1.0)
] + [{"mtp": v} for v in (None, [], "1")] + [
    {"mtp": {"num_hidden_layers": v}} for v in (False, 1.0, 2)
] + [
    {"mtp_use_dedicated_embeddings": True}, {"mtp": {"mtp_use_hidden_state_from_layer": 0}},
    {"mtp": {"layer_types": None}}, {"mtp": {"layer_types": ["linear_attention"]}},
    {"mtp": {"rope_theta": "10000000"}}, {"mtp": {"rope_theta": 1e6}},
])
def test_mtp_config(change):
    with pytest.raises(ValueError):
        native._validate_mtp_config({"text_config": {"mtp_num_hidden_layers": 1, **change}})


def test_mtp_config_only_for_enabled_draft(tmp_path):
    raw, index, _ = _indexed(tmp_path)
    raw["text_config"]["mtp"] = None
    (tmp_path/"config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="mtp"):
        native.load_qwen4_native_weights(tmp_path, ext=object())
    for flag in (False, True):
        if flag:
            index = {k: v for k, v in index.items() if not k.startswith("mtp.")}
            (tmp_path/INDEX).write_text(json.dumps(dict(weight_map=index)))
        weights = native.load_qwen4_native_weights(tmp_path, ext=object(), use_mtp=flag)
        weights.ple_table.close()
        assert weights.draft is None


class _ServeOracle(_StagingOracle):
    alloc_weight_buffer = _Allocator().alloc_weight_buffer
    cancel = None

    def device_info(self):
        return dict(supports_metal4=True)

    def is_quarantined(self):
        return False

    def compile_program(self, kernels, buckets, mode):
        program = super().compile_program(kernels, buckets, mode)
        source = next(k["source"] for k in kernels.values() if k["name"] == "q4_lm_head_panel_top2")
        program["target_ar", 1]["valid"] = int(re.search(r"V_VALID = (\d+)", source)[1])
        return program

    def submit(self, ep, *args, **kwargs):
        result = super().submit(ep, *args, **kwargs)
        # The fake head has one positive logit and ties at zero elsewhere.
        # Restrict top IDs using the compiled limit, retaining all debug rows.
        valid = ep["program"]["target_ar", 1]["valid"]
        ctrl = ep["ctrl"]
        ep["raw_bonus"] = ctrl.bonus_token
        ep["ctrl"] = replace(ctrl, bonus_token=ctrl.bonus_token if ctrl.bonus_token < valid else 0,
                             emitted_tokens=tuple(v if v < valid else 0 for v in ctrl.emitted_tokens),
                             mtp_top2_id=tuple(v if v < valid else 0 for v in ctrl.mtp_top2_id))
        if self.cancel:
            self.cancel.set()
        return result

    def read_slot_range(self, ep, slot, offset, nbytes):
        if next(iter(ep["program"].values()))["slots"][slot]["name"] == "debug_logits":
            bits = np.zeros((nbytes//256, 128), "<u2")
            bits[-1, ep["raw_bonus"]] = 0x3f80
            return bits.tobytes()
        return super().read_slot_range(ep, slot, offset, nbytes)


def _mock_metal(patch):
    ext = _ServeOracle()
    patch.setattr(adapter, "sys", SimpleNamespace(platform="darwin"))
    patch.setattr(adapter, "platform", SimpleNamespace(system=lambda: "Darwin", machine=lambda: "arm64",
                                                        mac_ver=lambda: ("26.0",)))
    patch.setattr(build_ext, "load_metal4_ext", lambda: ext)
    return ext


@pytest.mark.parametrize("ple", [True, False])
@pytest.mark.parametrize("route", ["direct", "bundle", "instantiate"])
def test_serve_mtp(tmp_path, monkeypatch, route, ple):
    _indexed(tmp_path, ple=ple)
    ext = _mock_metal(monkeypatch)
    for flag in (True, False):
        opts = dict(use_mtp=flag, mtp_num_draft=2, mtp_use_shortlist=True)
        args = dict(quant="bf16", max_model_len=32)
        if route == "direct":
            engine = adapter.create_serve_engine(tmp_path, **args, **opts)
        elif route == "bundle":
            with load_hf_model(tmp_path, "metal4", strict_backend=False, **args) as loaded:
                engine = adapter.from_hf_bundle(loaded, **opts)
        else:
            engine = load_hf_model(tmp_path, "metal4", instantiate_engine=True, strict_backend=False,
                                   **args, **opts)
        with closing(engine):
            assert engine.has_mtp is flag and hasattr(engine, "_greedy_stream") is flag
            assert engine.info.vocab_size == 120 < engine._native.config.vocab
            assert engine._mtp_num_draft == 2 and engine._mtp_use_shortlist
            ext.submissions.clear()
            ext.chunks.clear()
            events = list(engine.generate(GenerationRequest(list(range(21, 34)), 8, temperature=0)))
            assert [e.token_id for e in events] == list(range(34, 42))
            assert ext.chunks == [(0, 8, 29 if flag else -1), (8, 5, -1)]
            assert ext.submissions.count(("mtp_wave", 4)) == (2 if flag else 0)
            assert ext.submissions.count(("target_ar", 1)) == (1 if flag else 7)
        assert not engine.has_mtp


@pytest.mark.parametrize("route", ["direct", "instantiate"])
def test_non_ple_per_expert_mtp(tmp_path, monkeypatch, route):
    _indexed(tmp_path, ple=False, per_expert=True)
    _mock_metal(monkeypatch)
    target, draft = _tensors(Qwen4Config.tiny())
    monkeypatch.setattr(native, "load_qwen4_native_weights", lambda *a, **kw: pytest.fail("bypassed HF binding"))
    if route == "direct":
        engine = adapter.create_serve_engine(tmp_path, quant="bf16", max_model_len=32)
    else:
        engine = load_hf_model(tmp_path, "metal4", quant="bf16", max_model_len=32, strict_backend=False,
                               instantiate_engine=True)
    with closing(engine):
        w = engine._native.weights
        assert engine.has_mtp and w.ple_table is None
        assert w.stats.tensors_loaded == len(target)+31
        for raw, packed in ((target, w.target), (draft, w.draft)):
            for name, array in raw.items():
                if ".experts." in name:
                    assert bytes(packed[name]) == native._bf16_bits(array).tobytes()
        assert w.target["lm_head"] is w.draft["lm_head"]
        assert w.target["embed_tokens"] is w.draft["embed_tokens"]


@pytest.mark.parametrize("field,value", [("indexer_compress_ratio", 8), ("hc_per_branch_norm", False),
                                         ("output_gate_type", "other")])
def test_fixed_math_config(field, value):
    raw = dict(asdict(Qwen4Config.tiny()), model_type="qwen4_35b_a3b")
    with pytest.raises(ValueError, match=field):
        adapter.validate_checkpoint(raw | {field: value}, (), "bf16", "bf16")


@pytest.mark.parametrize("options", [dict(use_mtp=1), dict(mtp_use_shortlist=None)] +
                         [dict(mtp_num_draft=n) for n in (True, 2., 0, 4)])
def test_invalid_options(options):
    with pytest.raises((TypeError, ValueError), match="mtp"):
        adapter.create_serve_engine(".", **options)


def test_cancel_stop_and_vocab_cleanup(tmp_path, monkeypatch):
    _indexed(tmp_path)
    ext = _mock_metal(monkeypatch)
    with closing(adapter.create_serve_engine(tmp_path, max_model_len=32)) as engine:
        episodes = []
        original = engine._native.open_episode

        def track(**kw):
            episodes.append(original(**kw))
            return episodes[-1]

        monkeypatch.setattr(engine._native, "open_episode", track)
        request = GenerationRequest(list(range(21, 34)), 8, temperature=0)
        ext.cancel = threading.Event()
        assert list(engine.generate(request, ext.cancel)) == []
        assert len(ext.chunks) == 1
        ext.cancel = None
        cancel = threading.Event()
        stream = engine.generate(request, cancel)
        assert [next(stream).token_id for _ in range(2)] == [34, 35]
        cancel.set()
        assert list(stream) == []
        stream = engine.generate(request)
        next(stream)
        stream.close()
        events = list(engine.generate(replace(request, stop_token_ids=[36])))
        assert [e.token_id for e in events] == [34, 35, 36] and events[-1].finish_reason == "stop"
        ext.submissions.clear()
        list(engine.generate(replace(request, stop_strings=["never"])))
        assert ("mtp_wave", 4) not in ext.submissions
        assert len(episodes) == 5
        assert all(ep.closed and ep.wipe_receipt.verified_zero and not ep._ple_token_hist.any()
                   for ep in episodes)


def test_padded_vocab_serve_parity(tmp_path, monkeypatch):
    _indexed(tmp_path)
    ext = _mock_metal(monkeypatch)
    outputs = []
    for flag in (False, True):
        with closing(adapter.create_serve_engine(tmp_path, max_model_len=32, use_mtp=flag)) as engine:
            assert engine.info.vocab_size == 120 < engine._native.config.vocab
            ext.submissions.clear()
            outputs.append([[event.token_id for event in engine.generate(
                GenerationRequest([token], n, temperature=0, ignore_eos=True))]
                for token, n in ((119, 1), (117, 8))])
            assert (("mtp_wave", 4) in ext.submissions) == flag
    assert outputs[0] == outputs[1] == [[0], [118, 119, 0, 1, 2, 3, 4, 5]]


def test_framework_free_serve_subprocess(tmp_path):
    _indexed(tmp_path)
    subprocess.run([sys.executable, "-B", "-c", """
import sys
class Guard:
    attempts = []
    def find_spec(self, fullname, *args):
        if fullname.partition('.')[0] in ('torch', 'mlx'):
            self.attempts.append(fullname)
            raise ImportError(fullname)
sys.meta_path.insert(0, Guard())
from selkie.tests.test_qwen4_ple_mtp import _mock_metal, load_hf_model, GenerationRequest, closing, pytest
with pytest.MonkeyPatch.context() as patch:
    _mock_metal(patch)
    with closing(load_hf_model(sys.argv[1], 'metal4', max_model_len=32, strict_backend=False,
                               instantiate_engine=True, use_mtp=True)) as engine:
        assert engine.has_mtp
        assert len(list(engine.generate(GenerationRequest([3,4], 7, temperature=0)))) == 7
assert not Guard.attempts and not {'torch', 'mlx'}.intersection(sys.modules)
""", str(tmp_path)], check=True)


def _oracle(c, target, w, features, shifted):
    """Independent NumPy MTP from raw BF16 weights and the target's pre-mixer bus."""
    d, n, h = c.d_model, len(shifted), c.head_dim

    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    def softmax(x):
        p = np.exp(x - x.max(axis=-1, keepdims=True))
        return p / p.sum(axis=-1, keepdims=True)

    def rms(x, name):
        gain = 1 + w[name+".weight"]
        if name.endswith(".hc_norm"):
            gain = gain.reshape(4, d)
        return bf(x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-6) * gain)

    def linear(x, weight):
        return bf(x @ weight.T)

    # One denominator across all four streams, followed by four identical linear maps.
    e = rms(target["embed_tokens"][shifted], "pre_fc_norm_embedding")
    z = rms(features.reshape(n, 4*d), "pre_fc_norm_hidden")
    bus = bf(linear(z.reshape(n, 4, d), w["fc_hidden.weight"]) +
             linear(e, w["fc_embedding.weight"])[:, None])

    def mix(bus, name):
        norm = rms(bus, name+".hc_norm")
        flat = norm.reshape(n, 4*d)
        low = (flat @ w[name+".down"].T) / 4
        gate = sigmoid((low*sigmoid(low)) @ w[name+".up"].T).reshape(bus.shape)
        x = bf((norm*gate).mean(axis=1))
        if name == "mixer":
            return x
        alpha = bf(2 * sigmoid((flat @ w[name+".block_inject"].T) / 4))
        return x, alpha[..., None]

    def rope(x, gain, stride=1):
        x = rms(x, "l0."+gain)
        r = c.rope_dim
        phase = (np.arange(len(x), dtype="f")[:, None, None] * stride *
                 1e7**(-np.arange(0, r, 2, dtype="f")/r))
        a, b = np.split(x[..., :r], 2, axis=-1)
        return bf(np.concatenate([a*np.cos(phase)-b*np.sin(phase),
                                  a*np.sin(phase)+b*np.cos(phase), x[..., r:]], axis=-1))

    x, alpha = mix(bus, "l0.attn_hc")
    qg = linear(x, w["l0.q_gate_proj.weight"]).reshape(n, c.n_heads, 2*h)
    q = rope(qg[..., :h], "q_norm")
    k = rope(linear(x, w["l0.k_proj.weight"]).reshape(n, c.kv_heads, h), "k_norm")
    v = linear(x, w["l0.v_proj.weight"]).reshape(k.shape)
    idx = linear(x, w["l0.index_qk.weight"]).reshape(n, c.index_heads+1, c.index_dim)
    iq = rope(idx[:, :-1], "index_q_norm")
    pooled = idx[:n//4*4, -1].reshape(-1, 4, c.index_dim).mean(axis=1)
    blocks = rope(bf(pooled[:, None]), "index_k_norm", 4)[:, 0]
    heads = np.arange(c.n_heads)//(c.n_heads//c.kv_heads)
    rows = []
    for i in range(n):
        length = i+1
        at = np.arange(length)
        if length > c.budget:
            scores = np.maximum(iq[i] @ blocks[:length//4].T, 0).sum(axis=0) / np.sqrt(c.index_dim)
            keep = np.argsort(-scores, kind="stable")[:c.budget//4]
            at = np.r_[(4*keep[:, None]+np.arange(4)).ravel(), at[length//4*4:]]
        scores = (q[i]*k[at][:, heads]).sum(axis=-1).T * np.float32(h**-.5)
        y = (softmax(scores).T[..., None] * v[at][:, heads]).sum(axis=0)
        rows.append(bf(y*sigmoid(qg[i, :, h:])))
    bus = bf(bus + alpha*linear(np.reshape(rows, (n, -1)), w["l0.o_proj.weight"])[:, None])

    x, alpha = mix(bus, "l0.mlp_hc")
    scores = x @ w["l0.router.weight"].T
    ids = np.argsort(-scores, axis=-1, kind="stable")[:, :c.top_k]
    probs = softmax(np.take_along_axis(scores, ids, axis=1))
    routed = []
    for row, experts, prob in zip(x, ids, probs):
        values = []
        for j in experts:
            g, u = np.split(linear(row, w["l0.experts.gate_up_proj"][j]), 2)
            values.append(linear(bf(g*sigmoid(g)*u), w["l0.experts.down_proj"][j]))
        routed.append(bf(prob @ values))
    g = linear(x, w["l0.gate_proj.weight"])
    u = linear(x, w["l0.up_proj.weight"])
    shared = linear(bf(g*sigmoid(g)*u), w["l0.down_proj.weight"])
    gate = bf(sigmoid(bf(x @ w["l0.shared_expert_gate.weight"].T)))
    bus = bf(bus + alpha * bf(routed + bf(gate*shared))[:, None])
    logits = linear(mix(bus, "mixer"), target["lm_head"])
    ids = np.argsort(-logits[-1], kind="stable")[:2]
    return bus, ids, softmax(logits[-1])[ids]


@pytest.fixture(scope="module", params=["numpy", "metal4"])
def device(request):
    if request.param == "numpy":
        return None
    if (sys.platform != "darwin" or platform.machine() != "arm64" or
            int(platform.mac_ver()[0].split(".")[0]) < 26):
        pytest.skip("Requires Apple Silicon and macOS 26+")
    ext = build_ext.load_metal4_ext()
    if not ext.device_info()["supports_metal4"]:
        pytest.skip("Requires Metal 4")
    return ext


def _engine(c, target, draft, device):
    weights = reference.load_qwen4_weights_from_mapping(c, target, draft, xp=np)
    if device is None:
        return reference.Qwen4Engine(c, weights, draft_fifo_cap=8)
    return native.Qwen4NativeMetal4Engine(weights, ext=device, draft_shortlist_size=32, draft_fifo_cap=8)


@pytest.fixture(scope="module")
def engine(device):
    c = _tiny(max_verify_m=8)
    return _engine(c, *_fixture(c), device)


def _draft_state(ep):
    if isinstance(ep, reference.Qwen4Episode):
        hidden = ep.slots["draft.wide_hidden"].copy().ravel()
        top = ep.mtp_seed_top2 or ()
        return hidden, tuple(t for t, _ in top), tuple(p for _, p in top)
    hidden = _decode_bf16(ep.read("draft_wide_hidden"))
    if ep.seed is None:
        return hidden, (), ()
    return hidden, ep.seed.mtp_top2_id[:2], ep.seed.mtp_top2_p[:2]


@pytest.mark.parametrize("width", [64, 2048])
def test_independent_mtp_oracle(device, width):
    # Run the actual 8192 -> 4 x 2048 fusion as well as an over-budget QSA sequence.
    # Keep the expert count and attention geometry small for portable execution.
    c = _tiny(d_model=width, ple_embed_dim=width, layers=2 if width == 2048 else 4)
    target, draft = _fixture(c)
    if width == 2048:
        for name, array in target.items():
            if "ngram_embedding.shard_" in name:
                target[name] = np.tile(array, (1, 32))
        for group in (target, draft):
            for name, array in group.items():
                if array.ndim >= 2 and array.shape[-1] >= width:
                    array /= 8
    # Limit the BF16 ulp of the residual while retaining all nonzero branches.
    for key in ("fc_hidden.weight", "fc_embedding.weight", "l0.o_proj.weight",
                "l0.down_proj.weight", "l0.experts.down_proj"):
        draft[key] /= 8
    model = _engine(c, target, draft, device)
    prompt = PROMPT if width == 64 else [3, 127, 5]
    with model.open_episode() as ep:
        if device is None:
            result = model.prefill(ep, prompt)
            features = result.wide_hidden[0]
        else:
            features = []
            for i in range(0, len(prompt), 8):
                chunk = prompt[i:i+8]
                lookahead = prompt[i+8] if i+8 < len(prompt) else -1
                result = model._target(ep, "target_vacr", chunk, prompt=True, repair=True, lookahead=lookahead)
                features.extend(_decode_bf16(ep.read("target_pending_hidden")).reshape(8, 4, width)[:len(chunk)])
            features = np.asarray(features)
        shifted = prompt[1:]+[result.next_token]
        bus, ids, probs = _oracle(c, target, draft, features, shifted)
        hidden, actual, p = _draft_state(ep)
        np.testing.assert_allclose(hidden, bus[-1].ravel(), atol=.001, rtol=0)
        np.testing.assert_array_equal(actual, ids)
        np.testing.assert_allclose(p, probs, atol=.001, rtol=0)
        if device is None:
            np.testing.assert_allclose(result.mtp_wide_hidden[0], bus, atol=.001, rtol=0)
        if width == 64:
            # Each wave consumes the previous draft bus, starting at the shifted
            # prefill's last row. Recompute the whole causal sequence independently.
            if device is None:
                proposals = model.draft_mtp(ep, 3)
            for depth in (0, 1):
                token = int(ids[0])
                shifted.append(token)
                features = np.concatenate((features, bus[-1:]))
                bus, ids, probs = _oracle(c, target, draft, features, shifted)
                if device is None:
                    assert proposals.tokens[depth+1] == ids[0]
                    assert proposals.probs[depth+1] == pytest.approx(probs[0], abs=.001)
                else:
                    wave = model.draft_mtp_wave(ep, [token], depth=depth)
                    np.testing.assert_array_equal(wave.ctrl.mtp_top2_id[:2], ids)
                    np.testing.assert_allclose(wave.ctrl.mtp_top2_p[:2], probs, atol=.001, rtol=0)
            np.testing.assert_array_equal(_draft_state(ep)[0], hidden)


def _history(ep):
    if isinstance(ep, reference.Qwen4Episode):
        return ep.slots[CONV].copy(), ep.slots[TOK].copy()
    return ep.read("ple_conv_hist"), ep._ple_token_hist.copy()


def _ar(engine, ep, token):
    if isinstance(ep, reference.Qwen4Episode):
        return engine.step(ep, token)
    return engine.step_ar(ep, token, capture_logits=True)


def _same_state(a, b):
    for left, right in zip((*_history(a), *_draft_state(a)), (*_history(b), *_draft_state(b)), strict=True):
        np.testing.assert_array_equal(left, right)
    assert a.pos == b.pos and a.draft_pos == b.draft_pos


def _wiped(ep):
    if isinstance(ep, reference.Qwen4Episode):
        assert ep.receipt.all_bitwise_zero
    else:
        assert ep.wipe_receipt.verified_zero and not ep._ple_token_hist.any()


def test_valid_vocab_plans_and_nonfinite_guards():
    c = _tiny()
    engine = _engine(c, *_fixture(c), _ServeOracle())
    for invalid in (0, -1, True, 120., c.vocab+1):
        with pytest.raises(ValueError, match="valid_vocab_size"):
            engine.open_episode(valid_vocab_size=invalid)
        with pytest.raises(ValueError, match="valid_vocab_size"):
            native.build_qwen4_execution_plans(c, valid_vocab_size=invalid)
    for size in (None, 120, 1, 128, 120):
        with engine.open_episode(valid_vocab_size=size) as ep:
            bundle = ep.bundle
            ids = np.frombuffer(bundle.bindings[bundle.slot_ids["shortlist_ids"]][2], "<i4")
            assert len(ids) == min(size or c.vocab, 32)
            assert np.all((ids >= 0) & (ids < (size or c.vocab)))
    assert set(engine._programs) == {(32, 128), (32, 120), (32, 1)}
    assert engine.runner.ext.programs == 3
    for kind in ("target_verify", "target_ar", "target_vacr", "mtp_wave"):
        for plan in bundle.named_plans[kind]:
            src = {k.entry_name: "".join(k.msl_source.split()) for k in plan.kernels}
            if kind in ("mtp_wave", "target_vacr"):
                draft = src["q4_draft_lm_head_shortlist_panel_top2"]
                assert "V_VALID=120" in draft and "uintlength=V_VALID;" in draft
                assert "length=min(V_VALID," in draft
            if kind == "mtp_wave":
                continue
            panel = src["q4_lm_head_panel_top2"]
            reduce = src["q4_lm_head_global_reduce"]
            assert "V_VALID=120" in panel and "?V:length" in panel and "debug[r*V+wr]" in panel
            assert "valid=begin+lane<length" in panel and "if(valid)q4_offer" in panel
            assert "bad=valid&&" in panel and "simd_any(bad))p.mass=-1.f" in panel
            assert "q.mass<0.f" in reduce and "simd_any(poisoned)" in reduce
            assert "simd_any(lane<8&&partial[lane].mass<0.f)" in reduce
            assert "!poisoned&&p.first<int(V_VALID)" in reduce and "poisoned?NAN:" in reduce
            if kind != "target_verify":
                guard = src["q4_accept_resolve"].split("ctrl->accept_path[0]")[0]
                assert "uint(ctrl->verify_preds[i])>=120u" in guard and "ctrl->accepted_len=0;" in guard


def _controlled_head(c, ext, bad=None):
    # Constant, positive mixer inputs make each selected weight the only
    # contribution to its logit. Preserve the complete PLE and MTP tapes.
    target, draft = _fixture(c)
    for weights in (target, draft):
        for key, value in weights.items():
            if key.endswith(("o_proj.weight", "down_proj.weight", "experts.down_proj",
                             "ple.value_proj.weight", "mixer.down", "mixer.hc_norm.weight")):
                value.fill(0)
    target["embed_tokens"].fill(1)
    draft["fc_hidden.weight"].fill(0)
    draft["fc_embedding.weight"][:] = np.eye(c.d_model)
    draft["pre_fc_norm_embedding.weight"].fill(0)
    head = target["lm_head"]
    head.fill(0)
    head[119, 0] = 2
    if bad is None:
        head[120, 0] = 16
        head[127, 0] = np.nan  # Padding must not poison valid predictions.
    else:
        head[1100, 0] = bad  # Panel 34, outside the first SIMD group.
    return _engine(c, target, draft, ext)


def test_metal_padded_vocab(metal):
    model = _controlled_head(_tiny(), metal)
    with model.open_episode(valid_vocab_size=120) as ep:
        first = model.prefill(ep, [119], capture_logits=True)
        assert first.logits.shape == (1, 1, 128)
        logits = first.logits[0, 0]
        assert logits[120] > logits[119] and np.isnan(logits[127])
        assert first.next_token == np.argmax(logits[:120]) == 119
        assert first.ctrl.target_p_top1 == pytest.approx(1/np.exp(logits[:120]-logits[119]).sum(), rel=1e-5)
        assert first.ctrl.mtp_top2_id[:2] == (119, 0)
        for short in (False, True):
            wave = model.draft_mtp_wave(ep, [119], use_shortlist=short)
            assert wave.ctrl.mtp_top2_id[:2] == (119, 0)
            result = model.step_verify_accept_commit_repair(ep, [119]*4, use_shortlist=short)
            assert result.emitted_tokens == (119,)*4
            assert result.ctrl.mtp_top2_id[:2] == (119, 0)
        assert model.step_ar(ep, 119).next_token == 119
    _wiped(ep)


def _invalid_round(model, kind, monkeypatch):
    ep = model.open_episode()
    observed = {}
    read = ep.session.read_output

    def snapshot():
        raw = bytes(read())
        observed["ctrl"] = native.Qwen4Ctrl.unpack(raw)
        # Inspect persistent slots after the GPU wait, before the host wipes
        # the failed episode. Pending verification rows may be nonzero.
        names = [*ep.bundle.logical_slot_map, "draft_fifo_bitmap", "draft_fifo_cursor"]
        observed["changed"] = [name for name in names if any(ep.read(name))]
        return raw

    monkeypatch.setattr(ep.session, "read_output", snapshot)
    with pytest.raises(FloatingPointError):
        if kind == "ar":
            model.step_ar(ep, 5)
        elif kind == "verify":
            model.verify_candidates(ep, [5, 6, 7, 8])
        else:
            model.step_verify_accept_commit_repair(ep, [5, 6, 7, 8])
    ctrl = observed["ctrl"]
    assert ctrl.verify_preds[0] == -1 and np.isnan(ctrl.verify_probs[0])
    assert ctrl.accepted_len == 0 and not observed["changed"]
    assert ep.closed
    _wiped(ep)


@pytest.mark.parametrize("kind", ["ar", "verify", "vacr"])
def test_host_rejects_poisoned_prediction(kind, monkeypatch):
    class Poisoned(_ServeOracle):
        def read_output(self, ep):
            return native.Qwen4Ctrl(verify_preds=(-1,)*8, verify_probs=(float("nan"),)*8).pack()

    _invalid_round(_engine(_tiny(), *_fixture(_tiny()), Poisoned()), kind, monkeypatch)


@pytest.mark.parametrize("bad", [np.nan, np.inf], ids=["nan", "inf"])
@pytest.mark.parametrize("kind", ["ar", "verify", "vacr"])
def test_metal_nonfinite_target(metal, bad, kind, monkeypatch):
    _invalid_round(_controlled_head(_tiny(vocab=1152, eos=1151), metal, bad), kind, monkeypatch)


def test_branch_local_eos_and_dilated_taps(engine, device):
    # Two siblings straddle EOS. The deepest path reaches the lag-6 tap
    # inside the pending rows, while the lag-9 tap still uses committed history.
    parents = (-1, 0, 0, 2, 3, 4, 5, 6)
    tokens = [8, engine.config.eos, 19, 2, engine.config.eos, 5, 9, 16]
    with engine.open_episode() as ep:
        engine.prefill(ep, PROMPT)
        pending = engine.verify_candidates(ep, tokens, parents=parents, **(
            {} if device is None else dict(capture_logits=True)))
        for path in ([0, 1], [0, 2, 3, 4, 5, 6, 7]):
            with engine.open_episode() as fresh:
                engine.prefill(fresh, PROMPT)
                for node in path:
                    row = _ar(engine, fresh, tokens[node])
                    np.testing.assert_array_equal(pending.logits[0, node], row.logits[0, 0])
                if len(path) == 7:
                    args = (pending, path) if device is None else (path,)
                    assert engine.commit_candidates(ep, *args) == 7
                    _same_state(ep, fresh)
            _wiped(fresh)
    _wiped(ep)


@pytest.mark.parametrize("parents,path", [
    (None, [0, 1, 2]),
    ((-1, 0, 0, 2), [0, 2, 3]),
    ((-1, 0, 0, 1, 2, 4, 5, 6), [0, 2, 4]),
], ids=["linear4", "tree4", "tree8"])
@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize("repair", [False, True], ids=["split", "fused"])
def test_partial_accept_rollback(engine, device, parents, path, count, repair):
    path = path[:count]
    eos = engine.config.eos
    with engine.open_episode() as clean, engine.open_episode() as ep:
        token = engine.prefill(clean, PROMPT).next_token
        assert engine.prefill(ep, PROMPT).next_token == token
        accepted, expected_logits = [], []
        candidates = [eos] * (len(parents) if parents else 4)
        for node in path:
            assert token != eos
            candidates[node] = token
            accepted.append(token)
            step = _ar(engine, clean, token)
            token = step.next_token
            expected_logits.append(step.logits[0, -1].copy())
        assert token != eos
        before = _history(ep)
        pending = engine.verify_candidates(ep, candidates, parents=parents, **(
            {} if device is None else dict(capture_logits=True)))
        for left, right in zip(before, _history(ep)):
            np.testing.assert_array_equal(left, right)
        np.testing.assert_array_equal(pending.logits[0, path], expected_logits)
        if repair:
            if device is None:
                result = engine.verify_mtp(ep, candidates[0], candidates[1:], parents=parents)
            else:
                result = engine.step_verify_accept_commit_repair(ep, candidates, parents=parents)
            assert list(result.accepted_path) == path
            assert list(result.emitted_tokens) == accepted[1:]+[token]
            # AR deliberately leaves the draft prefix behind. Rebuild its shifted
            # inputs from only the accepted branch and compare the full repair.
            with engine.open_episode() as shifted:
                assert engine.prefill(shifted, PROMPT+accepted).next_token == token
                _same_state(ep, shifted)
                assert len(_draft_state(ep)[1]) == 2
                for name in ("mtp.l0.kv", "mtp.l0.index_blocks", "mtp.l0.index_raw_tail"):
                    if device is None:
                        np.testing.assert_array_equal(ep.slots[name], shifted.slots[name])
                    else:
                        assert ep.read(name) == shifted.read(name)
            _wiped(shifted)
        else:
            args = (pending, path) if device is None else (path,)
            assert engine.commit_candidates(ep, *args) == count
            _same_state(ep, clean)
        assert ep.pos == len(PROMPT)+count
        np.testing.assert_array_equal(_history(ep)[1], [(PROMPT+accepted)[-2:]])
        for a, b in zip(_history(ep), _history(clean)):
            np.testing.assert_array_equal(a, b)
        # Compare against fresh AR through a complete nine-row convolution
        # history turnover. Include another real EOS in the continuation.
        frozen = _draft_state(ep)[0]
        for new in (token, 19, 12, eos, 8, 7, 9, 32, 14, 1, 56):
            expected = _ar(engine, clean, new)
            actual = _ar(engine, ep, new)
            np.testing.assert_array_equal(actual.logits, expected.logits)
            for a, b in zip(_history(ep), _history(clean)):
                np.testing.assert_array_equal(a, b)
            hidden, ids, _ = _draft_state(ep)
            np.testing.assert_array_equal(hidden, frozen)
            assert not ids
    _wiped(ep)
    _wiped(clean)


def _timing(out):
    t = out.telemetry
    assert out.wipe_receipt.verified_zero
    assert t["emitted"] == len(out.tokens)-1
    assert t["E_L"] == t["emitted"]/max(t["rounds"], 1)
    for clock in ("wall", "gpu"):
        total, draft, verify = (t[p+clock+"_ms_per_round"] for p in ("", "draft_", "verify_"))
        if total is None:
            assert clock == "gpu" and draft is verify is None
        else:
            assert draft >= 0 and verify >= 0 and draft+verify == pytest.approx(total)


@pytest.mark.parametrize("shortlist", [False, True])
def test_greedy_parity(engine, device, shortlist, monkeypatch):
    if device is None:
        engine = reference.Qwen4Engine(engine.config, engine.weights, draft_fifo_cap=8,
                                        draft_shortlist_ids=32 if shortlist else None)
        original = engine.close_episode

        def close(ep):
            receipt = original(ep)
            assert receipt.all_bitwise_zero
            return receipt

        monkeypatch.setattr(engine, "close_episode", close)
    common = dict(eos_ids=[])
    flags = {}
    if device is not None:
        common["profile"] = "hw"
        flags["use_shortlist"] = shortlist
    ar = engine.generate_ar(PROMPT, 13, **common)
    assert len(ar.tokens) == 13
    if device is not None:
        _timing(ar)
        assert ar.telemetry["draft_wall_ms_per_round"] == 0
    modes = [(engine.generate_mtp, dict(num_draft=k)) for k in (1, 2, 3)]
    modes.extend((engine.generate_tree_mtp, dict(max_m=m, adaptive=adaptive))
                 for m in (4, 8) for adaptive in (False, True))
    for generate, options in modes:
        result = generate(PROMPT, 13, **common, **flags, **options)
        assert result.tokens == ar.tokens, options
        if device is not None:
            _timing(result)


@pytest.mark.parametrize("gpu", [True, False])
def test_native_telemetry_without_device(gpu):
    class Timed(_StagingOracle):
        def submit(self, *args, plan_kind, **kwargs):
            receipt = super().submit(*args, plan_kind=plan_kind, **kwargs)
            receipt["hw_gpu_ms"] = (2. if plan_kind.startswith("mtp_wave") else 5.) if gpu else None
            return receipt

    c = _tiny()
    w = reference.load_qwen4_weights_from_mapping(c, *_fixture(c))
    engine = native.Qwen4NativeMetal4Engine(native.pack_qwen4_native_weights(w, ext=_Allocator()), ext=Timed())
    for fn, opts in [(engine.generate_ar, {}), (engine.generate_mtp, dict(num_draft=1)),
                     (engine.generate_mtp, dict(num_draft=3)),
                     (engine.generate_tree_mtp, dict(max_m=8, adaptive=False))]:
        result = fn([3, 4, 5], 14, profile="hw", **opts)
        assert result.tokens == list(range(6, 20))
        _timing(result)
        t = result.telemetry
        if not t["avg_mtp_calls"]:
            assert t["draft_wall_ms_per_round"] == 0.
        if gpu:
            assert t["verify_gpu_ms_per_round"] == 5.
            assert t["draft_gpu_ms_per_round"] == 2*t["avg_mtp_calls"]
        else:
            assert t["gpu_ms_per_round"] is None
    _timing(engine.generate_mtp([1], 1))


@pytest.mark.parametrize("width", [4, 8])
def test_vacr_ple_draft_lifetimes(width):
    c = Qwen4Config(ple_layer_ids=(2,), codec="bf16")
    layout = native._Layout(c, None, 4096, 32768, 2048)
    tape = native.kernels.make_tape(layout, "target_vacr", width)
    sizes = {"scratch": tape.allocate(), "draft_scratch": tape.draft_bytes}
    uses = {}
    names = [op[0] for op in tape.ops]
    assert names.count("q4_ple_conv_silu_add") == names.count("q4_ple_conv_commit") == 1
    assert names.index("q4_ple_conv_commit") < names.index("q4_mtp_input_norm")
    assert tape.sizes["input_h"] == width*8192*2
    for epoch in tape._epoch_ranges():
        for i in epoch:
            for key, _, _ in tape.ops[i][-1]:
                if key in tape.offsets:
                    uses.setdefault(key, []).append(epoch.start)
    for epoch in tape._epoch_ranges():
        # Include values that live across this epoch without being touched by it.
        ends = dict.fromkeys(sizes, 0)
        for key, start in sorted(tape.offsets.items(), key=lambda row: row[1]):
            if uses[key][0] <= epoch.start <= uses[key][-1]:
                slot = tape.scratch_slot(key)
                assert ends[slot] <= start and start+tape.sizes[key] <= sizes[slot]
                ends[slot] = start+tape.sizes[key]
