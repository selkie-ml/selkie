"""Local wire-to-logits and adapter contract checks. No accelerator discovery."""
from contextlib import closing
import json
import struct
import subprocess
import sys
from threading import Event
from types import ModuleType

import numpy as np
import pytest

from selkie.backends.cpu_sme import serve_adapter as cpu
from selkie.core_ir import run_graph
from selkie.frontend import FAMILIES, default_hf_config, expected_weight_shapes, lower_hf_config_to_coreir
from selkie.numeric import bf16_fence_np
from selkie.pack import pack_q4_g64
from selkie.serve import BackendUnavailableError, GenerationRequest, LoadedHFModel, load_hf_model
from selkie.serve.hf_loader import (
    BackendCapability, backend_family_matrix, normalize_backend_name, resolve_backend_adapter,
)
from selkie.tests.test_move1_wave61_e2e import _feed_from_bundle, _pb_field, _write_safetensors
from selkie.tests.test_wave61a_weight_bundle import ggfile


def _tokenizer(root, vocab):
    # A real SentencePiece BPE ModelProto with a complete tiny vocabulary.
    words = ["<unk>", "<s>", "</s>", "▁", *"abcdefghijklmnopqrstuvwxyz!"]
    words.extend(f"x{i}" for i in range(vocab - len(words)))
    body = bytearray()
    for i, word in enumerate(words):
        piece = (_pb_field(1, word.encode(), 2) + _pb_field(2, struct.pack("<f", -1.), 5)
                 + _pb_field(3, (2, 3, 3)[i] if i < 3 else 1))
        body.extend(_pb_field(1, piece, 2))
    spec = _pb_field(3, 2) + _pb_field(40, 0) + _pb_field(41, 1) + _pb_field(42, 2)
    (root / "tokenizer.model").write_bytes(body + _pb_field(2, spec, 2))
    template = ("{% for m in messages %}{{ m.role }} {{ m.content }}{% endfor %}"
                "{% if add_generation_prompt %} assistant{% endif %}")
    (root / "tokenizer_config.json").write_text(json.dumps(dict(chat_template=template)))


def _checkpoint(root, family="qwen3", fmt="f32", *, fused=False):
    rng = np.random.default_rng(6104)
    layers = {"inkling_2_mini": 2, "qwen4_35b_a3b": 4, "deepseek_v3": 4, "gpt_oss": 2}.get(family, 1)
    raw = default_hf_config(family, tiny=True, max_layers=layers)
    if fmt != "f32":
        raw.update(hidden_size=64, intermediate_size=128, head_dim=16, num_attention_heads=4,
                   num_key_value_heads=2, vocab_size=64)
    if family == "inkling_2_mini":
        raw.update(loop_start=0, loop_end=2, loop_passes=2)
    if fused:
        raw.update(attention_bias=True, tie_word_embeddings=True)
    (root / "config.json").write_text(json.dumps(raw))
    _tokenizer(root, raw["vocab_size"])
    arrays, types = {}, {}
    for name, shape in expected_weight_shapes(raw).items():
        if name.endswith("_blocks"):
            arrays[name] = rng.integers(0, 256, shape, np.uint8)
        elif name.endswith("_scales"):
            arrays[name] = rng.integers(120, 124, shape, np.uint8)
        else:
            value = rng.normal(0, .08, shape).astype(np.float32)
            if "norm" in name and not family.startswith("gemma"):
                value += 1
            if fmt == "bf16":
                value = (bf16_fence_np(value).view(np.uint32) >> 16).astype(np.uint16)
            if name.endswith("_proj.weight") and fmt == "q4_g64":
                value, scale, bias = pack_q4_g64(value)
                arrays[name[:-6]+"scales"] = scale
                arrays[name[:-6]+"biases"] = bias
            if name.endswith("_proj.weight") and fmt == "q8":
                value = rng.integers(-127, 128, shape, np.int8).view(np.uint8)
                types[name] = "I8"
                arrays[name[:-6]+"scales"] = np.full((shape[0], shape[1]//64), .001, np.float32)
            if name.endswith("_proj.weight") and fmt.startswith("fp8"):
                value = rng.integers(0, 56, shape, np.uint8)
                types[name] = "F8_" + fmt[4:].upper()
                arrays[name[:-6]+"weight_scale"] = np.array([.25], np.float32)
            arrays[name] = value
    if fused:
        prefix = "model.layers.0.self_attn."
        for suffix in ("weight", "bias"):
            arrays[prefix+"qkv_proj."+suffix] = np.concatenate(
                [arrays.pop(prefix+q+"_proj."+suffix) for q in "qkv"])
    if fmt == "gguf":
        labels = {"model.embed_tokens": "token_embd", "model.norm": "output_norm", "lm_head": "output",
                  "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm",
                  "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
                  "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate",
                  "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}
        records = {}
        for key, a in arrays.items():
            label = key.removesuffix(".weight")
            name = labels[label] if label in labels else "blk.0." + labels[label.removeprefix("model.layers.0.")]
            if name in ("blk.0.attn_q", "blk.0.attn_k"):
                # Write adjacent real/imaginary pairs from known HF split halves.
                d = raw["head_dim"]
                order = [base + part + j for base in range(0, len(a), d)
                         for j in range(d//2) for part in (0, d//2)]
                a = a[order]
            records[name + ".weight"] = (0, a.shape[-1], [row.tobytes() for row in np.atleast_2d(a)])
        ggfile(root / "model.gguf", records)
    else:
        _write_safetensors(root / "model.safetensors", arrays, types)
    return arrays


def _reference(loaded, ids, weights):
    graph = lower_hf_config_to_coreir(loaded.hf_config, seq=len(ids)).expand()
    return run_graph(graph, dict(weights, tokens=np.array([ids]))).outputs[0][0, -1]


def _single(engine, ids, steps):
    with closing(engine._logits(ids, Event())) as episode:
        rows, token = [], None
        for _ in range(steps):
            row = episode.send(token)
            assert row.dtype == np.float32 and row.shape == (engine.info.vocab_size,)
            assert np.isfinite(row).all()
            token = int(row.argmax())
            rows.append(row)
    return np.stack(rows)


@pytest.mark.parametrize("family", FAMILIES)
def test_serve_parity(tmp_path, family):
    _checkpoint(tmp_path, family)
    prompt = [3, 4, 6, 8, 13, 11, 12]
    with load_hf_model(tmp_path, backend="cpu", max_model_len=16) as loaded:
        assert isinstance(loaded, LoadedHFModel) and loaded.lowered.report.ok
        assert loaded.quant_format == ("mxfp4_g32" if family == "gpt_oss" else "f32")
        weights, _ = _feed_from_bundle(loaded.lowered.expand(), loaded.bundle, loaded.lowered.weights)
        with closing(cpu.from_hf_bundle(loaded, workers=2)) as engine:
            single = _single(engine, prompt, 3)
            assert engine.stats["tokens_processed"] == len(prompt)+2
            assert engine.stats["decode_calls"] == 2
            expect, greedy = [], []
            for _ in range(3):
                ref = _reference(loaded, prompt + greedy, weights)
                expect.append(ref)
                greedy.append(int(ref.argmax()))
            error = np.max(np.abs(single - expect))
            print(f"{family}: max_abs={error:.10g}, greedy={greedy}")
            assert error <= 1e-4
            assert single.argmax(-1).tolist() == greedy
            req = GenerationRequest(prompt, 3, temperature=0, ignore_eos=True)
            assert [event.token_id for event in engine.generate(req)] == greedy
            other = prompt[::-1]
            batch = engine.batch_logits([prompt, other], max_new_tokens=3)
            assert engine.stats["max_batch"] == 2
            np.testing.assert_allclose(batch, [single, _single(engine, other, 3)], atol=1e-4, rtol=0)
            assert engine.wipe_count == 4 and engine.last_wipe_bytes > 0
            assert engine.stats["last_wipe_nz"] == 0


@pytest.mark.parametrize("fmt", ["f32", "bf16", "q4_g64", "q8"])
def test_native(tmp_path, fmt):
    _checkpoint(tmp_path, fmt=fmt)
    with load_hf_model(tmp_path, "cpu") as loaded, closing(cpu.from_hf_bundle(loaded, workers=2)) as engine:
        assert loaded.quant_format == fmt
        weights = loaded.bind_weights(dtype=np.float64)
        ids = [5, 7, 9]
        ref = _reference(loaded, ids, weights)
        result = _single(engine, ids, 1)[0]
        stats = engine.stats
        print(fmt, "max_abs", np.max(np.abs(ref-result)), dict(stats))
        assert stats["native_gemm_calls"] and stats["workers"] >= 2
        assert stats["native_vector_calls"] > 0
        assert stats[{"f32": "f32_gemm_calls", "bf16": "bf16_gemm_calls",
                      "q4_g64": "native_moe_calls", "q8": "int8_gemm_calls"}[fmt]] > 0
        np.testing.assert_allclose(result, ref, atol=1e-4, rtol=0)


def test_reset_cancel_wipe_and_interleaving(tmp_path):
    _checkpoint(tmp_path)
    with closing(load_hf_model(tmp_path, backend="cpu", instantiate_engine=True, workers=2)) as engine:
        assert engine.info.backend == "cpu_sme"
        a, b = [4, 5, 8], [10, 11, 2, 6]
        expect = _single(engine, a, 2)
        cancel = Event()
        with closing(engine._logits(a, cancel)) as first, closing(engine._logits(b, Event())) as second:
            np.testing.assert_array_equal(next(first), expect[0])
            next(second)
            states = [v for ep in engine._active for v in ep.state.values()]
            assert len(states) == 2 and all(np.any(v) for v in states)
            cancel.set()
            assert next(first, None) is None
            assert engine.wipe_count == 2 and sum(bool(np.any(v)) for v in states) == 1
            engine.reset()
            assert next(second, None) is None
            assert engine.wipe_count == 3 and not any(np.any(v) for v in states)
        np.testing.assert_array_equal(_single(engine, a, 2), expect)
        batch = engine.batch_logits([a, b, a])
        np.testing.assert_allclose(batch, [expect[0], _single(engine, b, 1)[0], expect[0]], atol=1e-4, rtol=0)
        with closing(engine._logits(a, Event())) as active:
            next(active)
            slabs = next(iter(engine._active)).slabs.copy()
            before = engine.wipe_count
            engine.close()
            assert engine.wipe_count == before+1 and engine.stats["last_wipe_nz"] == 0
            assert not any(s.any() for s in slabs)


def test_vector_binding_tied_and_chat(tmp_path):
    raw = _checkpoint(tmp_path, "llama", fused=True)
    with load_hf_model(tmp_path, "cpu") as loaded:
        feed = loaded.bind_weights()
        prefix = "layers.0.self_attn."
        name = "model." + prefix + "qkv_proj.bias"
        assert loaded.bundle[name].shape == (1, 32)
        for part, expected in zip("qkv", np.split(raw[name], (16, 24))):
            np.testing.assert_array_equal(feed[prefix + part + "_proj.bias"], expected)
        assert feed["lm_head.weight"] is feed["embed_tokens.weight"]
        text = loaded.apply_chat_template([{"role": "user", "content": "hi"}])
        assert text == "user hi assistant"
        assert loaded.tokenizer.decode(loaded.tokenizer.encode(text)) == text
    with pytest.raises(RuntimeError, match="closed"):
        loaded.bind_weights()


def test_padded_vocab_and_direct_codec_override(tmp_path):
    _checkpoint(tmp_path, fmt="bf16")
    _tokenizer(tmp_path, 32)
    with load_hf_model(tmp_path, "cpu") as loaded:
        with pytest.raises(BackendUnavailableError, match="Cannot load bf16 as awq_g128"):
            cpu.from_hf_bundle(loaded, quant="awq")
        with closing(cpu.from_hf_bundle(loaded, workers=2)) as engine:
            ids = [4, 5]
            single = _single(engine, ids, 2)
            assert single.shape == (2, 32)
            np.testing.assert_allclose(single[0], _reference(loaded, ids, loaded.bind_weights())[:32],
                                       atol=1e-4, rtol=0)
            np.testing.assert_array_equal(single, engine.batch_logits([ids], 2)[0])


def test_auto_checks_layout_before_selecting_device(tmp_path, monkeypatch):
    _checkpoint(tmp_path, fmt="bf16")
    cuda = resolve_backend_adapter("cuda")
    monkeypatch.setattr(cuda, "available", lambda: True)
    for other in ("metal", "hip", "tpu"):
        monkeypatch.setattr(resolve_backend_adapter(other), "available", lambda: False)
    with load_hf_model(tmp_path) as loaded:
        assert loaded.backend == "cuda_cute"
    config = tmp_path / "config.json"
    raw = json.loads(config.read_bytes())
    config.write_text(json.dumps(dict(raw, use_sliding_window=True, sliding_window=8)))
    with load_hf_model(tmp_path) as loaded:
        assert loaded.backend == "cpu_sme"


@pytest.mark.parametrize("fmt", ["fp8_e4m3fn", "fp8_e4m3fnuz"])
def test_fp8_hip_conversion(tmp_path, fmt):
    _checkpoint(tmp_path, fmt=fmt)
    with load_hf_model(tmp_path, "hip", strict_backend=False) as hip, load_hf_model(tmp_path, "cpu") as host:
        assert hip.source_format == host.quant_format == fmt
        expected = host.bind_weights()
        for name, value in hip.bind_weights().items():
            np.testing.assert_array_equal(value, expected[name])
        adapter = resolve_backend_adapter("hip")
        assert "E4M3FNUZ" in adapter.supports_hf_family("qwen3", fmt).notes
        with adapter._bundle_reader(hip) as reader:
            key = "layers.0.self_attn.k_proj.weight"
            bits = reader.get_tensor_view("model."+key)
            np.testing.assert_array_equal(bits.astype(np.uint32) << 16, bf16_fence_np(expected[key]).view(np.uint32))


def test_gguf_discovery(tmp_path):
    from selkie.weight_bundle import WeightBundle
    expected = _checkpoint(tmp_path, "llama", "gguf")
    selected = WeightBundle(tmp_path / "model.gguf", include=lambda name: name.startswith("blk.0.attn_q."))
    assert selected.list_logical_tensors() == ("blk.0.attn_q.weight",)
    for path in (tmp_path, tmp_path / "model.gguf"):
        with load_hf_model(path, backend="cpu") as loaded:
            assert loaded.quant_format == "gguf"
            weights = loaded.bind_weights(dtype=np.float64)
            wire = loaded._bind(None)
            for label in ("q", "k"):
                key = f"layers.0.self_attn.{label}_proj.weight"
                np.testing.assert_array_equal(weights[key], expected["model."+key])
                np.testing.assert_array_equal(wire[key], expected["model."+key])
            ref = _reference(loaded, [5, 7], {k.removeprefix("model."): a for k, a in expected.items()})
            with closing(cpu.from_hf_bundle(loaded, workers=2)) as engine:
                np.testing.assert_allclose(_single(engine, [5, 7], 1)[0], ref, atol=1e-4, rtol=0)


def test_capabilities(tmp_path):
    aliases = ("cpu", "cuda", "metal", "tpu", "rocm")
    assert resolve_backend_adapter("rocm") is resolve_backend_adapter("hip")
    for fmt in ("bf16", "fp16", "q4_g64", "awq_g128", "mxfp4_g32", "fp8_e4m3fn", "fp8_e4m3fnuz",
                "gptq_sym", "ct_sym_g128", "q8", "nvfp4_g16", "gguf"):
        matrix = backend_family_matrix(fmt)
        assert len(matrix) == 5
        for alias in aliases:
            adapter = resolve_backend_adapter(alias)
            assert callable(adapter.from_hf_bundle)
            key = normalize_backend_name(alias)
            assert set(matrix[key]) == set(FAMILIES)
            for f, v in matrix[key].items():
                assert isinstance(v, BackendCapability)
                assert (v.backend, v.family, v.quant_format) == (key, f, fmt)
                assert bool(v) == v.supported
                if not v:
                    assert v.reason and v.hint and v.missing_ops and alias != "cpu"
    assert resolve_backend_adapter("cuda").supports_hf_family("qwen3_moe", "gptq_sym")
    assert not resolve_backend_adapter("cuda").supports_hf_family("qwen3_moe", "bf16")
    assert not resolve_backend_adapter("metal").supports_hf_family("inkling_2_mini", "q4_g64")
    assert not cpu.supports_hf_family("llama", "invalid")
    _checkpoint(tmp_path, "mamba2")
    for key in aliases[1:]:
        with pytest.raises(BackendUnavailableError) as exc:
            load_hf_model(tmp_path, key, strict_backend=False)
        message = str(exc.value)
        assert all(word in message for word in (normalize_backend_name(key), "mamba2", "f32", "SSD", "cpu_sme"))


def test_tpu_unavailable(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "jax", None)
    _checkpoint(tmp_path, fmt="bf16")
    adapter = resolve_backend_adapter("tpu")
    with load_hf_model(tmp_path, "tpu", strict_backend=False) as loaded:
        with pytest.raises(BackendUnavailableError, match="JAX/TPU"):
            adapter.from_hf_bundle(loaded)
        with pytest.raises(BackendUnavailableError, match="JAX/TPU"):
            adapter.create_serve_engine(tmp_path)


def test_engine_target_contract(tmp_path):
    _checkpoint(tmp_path)
    prompts = [[5, 8, 10], [9, 8, 7]]
    with closing(cpu.create_serve_engine(tmp_path, served_model_name="tiny", workers=2)) as engine:
        assert engine.info.model_name == "tiny" and engine.tokenizer.vocab_size == engine.info.vocab_size
        batch_logits_fn, reset_fn = engine.batch_logits, engine.reset
        contexts = [p.copy() for p in prompts]
        for _ in range(3):
            rows = batch_logits_fn(contexts)
            assert rows.shape == (2, engine.info.vocab_size)
            for row, ids in zip(rows, contexts):
                np.testing.assert_allclose(row, _single(engine, ids, 1)[0], atol=1e-4, rtol=0)
                ids.append(int(row.argmax()))
        reset_fn()
        for p, ids in zip(prompts, contexts):
            events = engine.generate(GenerationRequest(p, 3, temperature=0., ignore_eos=True))
            assert [event.token_id for event in events] == ids[len(p):]


def test_engine_target(tmp_path, monkeypatch):
    _checkpoint(tmp_path)
    prompts = [[5, 8, 10], [9, 8, 7]]
    with closing(cpu.create_serve_engine(tmp_path, served_model_name="tiny", workers=2)) as engine:
        assert engine.info.model_name == "tiny" and engine.tokenizer.vocab_size == engine.info.vocab_size
        source = subprocess.run(["git", "show", "544b0f7:selkie/serve/quality_sanity.py"], capture_output=True)
        if source.returncode:
            pytest.skip("544b0f7 unavailable. EngineTarget protocol checked separately.")
        mod = ModuleType("_wave61d_quality")
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
        exec(compile(source.stdout, "544b0f7:quality_sanity.py", "exec"), mod.__dict__)
        target = mod.EngineTarget(engine, batch_logits_fn=engine.batch_logits, reset_fn=engine.reset)
        batch = target.run(prompts, 3)
        target.reset_fn()
        for row, prompt in zip(batch, prompts):
            single, = target.run([prompt], 3)
            assert row.ids == single.ids
            np.testing.assert_allclose(row.logits, single.logits, atol=1e-4, rtol=0)


def test_imports_without_frameworks():
    subprocess.run([sys.executable, "-B", "-c", """
import sys
class Block:
    attempts = []
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'mlx', 'jax'):
            self.attempts.append(fullname)
            raise ImportError(fullname)
sys.meta_path.insert(0, Block())
import selkie.serve.hf_loader as loader
assert len(loader.backend_family_matrix()) == 5
assert not Block.attempts and not {'torch', 'mlx', 'jax'}.intersection(sys.modules)
"""], check=True)


@pytest.mark.parametrize("evidence", ["config", "index", "unindexed"])
def test_qwen4_rejects_ple_before_binding(tmp_path, evidence):
    family = "qwen4_35b_a3b"
    config = default_hf_config(family, tiny=True, max_layers=4)
    tensor = "model.language_model.layers.1.ple.ngram_embeddings.0.weight"
    if evidence == "config":
        config["ple_layer_ids"] = [2]
    elif evidence == "index":
        index = {"weight_map": {tensor: "not-opened.safetensors"}}
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    else:
        _write_safetensors(tmp_path / "model.safetensors", {tensor: np.zeros((2, 8), np.float32)})
    (tmp_path / "config.json").write_text(json.dumps({"text_config": config}))
    for backend in ("metal", "cpu"):
        adapter = resolve_backend_adapter(backend)
        for options in (dict(ple_layer_ids=[2]), dict(tensor_names=[tensor])):
            verdict = adapter.supports_hf_family(family, "q4_g64", **options)
            if backend == "metal" and "ple_layer_ids" in options:
                assert verdict and verdict.quant_format == "q4_g64"
            else:
                assert not verdict and "PLE" in verdict.missing_ops and "PLE-capable" in verdict.hint
        with pytest.raises(BackendUnavailableError, match="PLE") as err:
            load_hf_model(tmp_path, backend, quant="q4_g64")
        assert ("[2]" if evidence == "config" else tensor) in str(err.value)
        with pytest.raises(BackendUnavailableError, match="PLE"):
            adapter.create_serve_engine(tmp_path, quant="q4_g64")


def test_indexed_qwen4_framework_free(tmp_path, monkeypatch):
    from dataclasses import asdict
    from types import SimpleNamespace
    from selkie.backends.metal4 import build_ext, qwen4_plan as plan, serve_adapter as metal
    from selkie.models.qwen4 import Qwen4Config
    from selkie.weight_bundle import WeightBundle

    class Block:
        attempts = []

        def find_spec(self, fullname, path=None, target=None):
            if fullname.partition(".")[0] in ("torch", "mlx"):
                self.attempts.append(fullname)
                raise ImportError(fullname)

    monkeypatch.setattr(sys, "meta_path", [Block(), *sys.meta_path])
    c = Qwen4Config.tiny()
    raw = dict(asdict(c), model_type="qwen4_35b_a3b", ple_layer_ids=[])
    (tmp_path / "config.json").write_text(json.dumps(raw))
    _tokenizer(tmp_path, c.vocab)
    _, kinds, ple = plan._weight_config(c, None, None, None)
    shapes, _ = plan._source_shapes(c, kinds, ple)
    rng = np.random.default_rng(61)
    arrays = {k: (rng.normal(0., .03, shape).astype("f4").view("u4") >> 16).astype("u2")
              for k, shape in shapes.items()}
    arrays["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"] = arrays.pop("l0.qkv.weight")
    arrays["model.language_model.layers.3.self_attn.q_proj.weight"] = arrays.pop("l3.q_gate_proj.weight")
    index = {}
    for i in range(33):
        shard = f"part-{i:02}.safetensors"
        part = {k: arrays[k] for k in list(arrays)[i::33]}
        _write_safetensors(tmp_path / shard, part)
        index.update(dict.fromkeys(part, shard))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))

    original = WeightBundle.mapped
    groups = []

    def mapped(bundle, **kwargs):
        paths = {dict(bundle[name].parts[0][3])["codes"].path for name in kwargs["names"]}
        assert len(paths) == 1
        groups.append(paths.pop())
        return original(bundle, **kwargs)

    monkeypatch.setattr(WeightBundle, "mapped", mapped)
    with closing(cpu.create_serve_engine(tmp_path, max_model_len=16, workers=2)) as engine:
        _single(engine, [4, 5], 2)
        assert engine.stats["native_gemm_calls"] > 0
    assert len(set(groups)) == len(groups) == 33
    # Exercise both Metal entry points with host arrays and no device calls.
    host = SimpleNamespace(device_info=lambda: dict(supports_metal4=True), is_quarantined=lambda: False)
    monkeypatch.setattr(metal, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(metal, "platform", SimpleNamespace(system=lambda: "Darwin", machine=lambda: "arm64",
                                                           mac_ver=lambda: ("26.1", "", "")))
    monkeypatch.setattr(build_ext, "load_metal4_ext", lambda: host)
    monkeypatch.setattr(plan, "Qwen4NativeMetal4Engine", lambda weights, ext: weights)
    monkeypatch.setattr(plan, "load_qwen4_native_weights", lambda *a, **kw: pytest.fail("legacy loader"))
    for codec in ("auto", "bf16", "q4_g64"):
        groups.clear()
        with closing(metal.create_serve_engine(tmp_path, quant=codec, max_model_len=16)) as direct:
            expected = direct._native
            assert len(set(groups)) == len(groups) == 33
        groups.clear()
        with load_hf_model(tmp_path, "metal", quant=codec, max_model_len=16, strict_backend=False) as loaded, \
                closing(metal.from_hf_bundle(loaded)) as engine:
            weights = engine._native
            assert weights.stats.shards_read == len(set(groups)) == len(groups) == 33
            assert weights.stats == expected.stats
            assert weights.stats.codec == ("q4_g64" if codec == "auto" else codec)
            assert weights.target.keys() == expected.target.keys()
            for name, planes in weights.target.items():
                if isinstance(planes, tuple):
                    for a, b in zip(planes, expected.target[name], strict=True):
                        np.testing.assert_array_equal(a, b)
                else:
                    np.testing.assert_array_equal(planes, expected.target[name])
            assert "l0.qkvz" in weights.target and "l3.qkv_idx" in weights.target
            gu = weights.target["l1.experts.gate_up_proj"]
            if codec == "bf16":
                np.testing.assert_array_equal(gu, arrays["l1.experts.gate_up_proj"])
            else:
                assert isinstance(gu, tuple) and gu[0].dtype == np.uint32
    assert not Block.attempts


def test_stacked_q4_experts(tmp_path):
    from selkie.pack import unpack_q4_g64
    raw = default_hf_config("qwen3_moe", tiny=True, max_layers=1)
    raw.update(hidden_size=64, moe_intermediate_size=64, num_experts=4)
    (tmp_path / "config.json").write_text(json.dumps(raw))
    _tokenizer(tmp_path, raw["vocab_size"])
    rng = np.random.default_rng(62)
    arrays = {k: rng.normal(0., .03, v).astype("f4") for k, v in expected_weight_shapes(raw).items()
              if ".experts." not in k}
    for label in ("up", "gate", "down"):
        prefix = "model.layers.0.mlp.switch_mlp." + label + "_proj."
        planes = pack_q4_g64(rng.normal(0., .03, (4, 64, 64)).astype("f4"))
        for suffix, plane in zip(("weight", "scales", "biases"), planes):
            arrays[prefix+suffix] = plane
    _write_safetensors(tmp_path / "model.safetensors", arrays)
    with load_hf_model(tmp_path, "cpu") as loaded:
        assert loaded.quant_format == "q4_g64"
        values = loaded.bind_weights()
        np.testing.assert_array_equal(values["layers.0.mlp.experts.down_proj.weight"], unpack_q4_g64(*planes))
        with closing(cpu.from_hf_bundle(loaded, workers=2)) as engine:
            ids = [5, 7, 9]
            np.testing.assert_allclose(_single(engine, ids, 1)[0], _reference(loaded, ids, values),
                                       atol=1e-4, rtol=0)
            assert engine.stats["native_moe_calls"] == 3


@pytest.mark.parametrize("fmt", ["awq_g128", "gptq_sym", "gptq_asym", "ct_sym_g128", "ct_asym_g128",
                                  "nvfp4_g16", "q4_g128", "fp16"])
def test_packed_projection_discovery(tmp_path, fmt):
    from selkie.tests.test_wave61a_weight_bundle import words

    arrays = _checkpoint(tmp_path, "llama", fmt)
    key = "model.layers.0.mlp.down_proj."
    matrix = arrays.pop(key+"weight")
    n, k = matrix.shape
    q = np.full((n, k), 9, np.uint8)
    scale = np.full((n, 1), 1/32, np.float16)
    zero = np.full_like(scale, 8 if "sym" in fmt and "asym" not in fmt else 6, dtype=np.uint8)
    expected = (q.astype(np.float32) - zero) * scale
    if fmt == "fp16":
        arrays = {name: a.astype(np.float16) for name, a in arrays.items()}
        planes = dict(weight=matrix.astype(np.float16))
        expected = planes["weight"]
    elif fmt == "nvfp4_g16":
        planes = dict(weight=np.full((n, k//2), 0x22, np.uint8),
                      weight_scale=np.full((n, k//16), 56, np.uint8), weight_scale_2=np.array([.125], "f4"))
        expected = np.full((n, k), .125, np.float32)
    elif fmt.startswith("ct"):
        planes = dict(weight_packed=words(q), weight_scale=scale)
        if fmt == "ct_asym_g128":
            planes["weight_zero_point"] = zero
    elif fmt == "q4_g128":
        planes = dict(weight=words(q), scales=scale, biases=-zero.astype("f4")*scale)
    elif fmt == "awq_g128":
        planes = dict(qweight=words(q.T, True), scales=scale.T, qzeros=words(zero.T, True))
    else:
        planes = dict(qweight=words(q).T, scales=scale.T, qzeros=words(zero.T - 1))
    arrays.update({key+suffix: data for suffix, data in planes.items()})
    _write_safetensors(tmp_path / "model.safetensors", arrays)
    with load_hf_model(tmp_path, "cpu") as loaded:
        assert loaded.quant_format == fmt
        weights = loaded.bind_weights()
        np.testing.assert_array_equal(weights["layers.0.mlp.down_proj.weight"], expected)
        with closing(cpu.from_hf_bundle(loaded, workers=2)) as engine:
            ids = [3, 9, 5]
            np.testing.assert_allclose(_single(engine, ids, 1)[0], _reference(loaded, ids, weights),
                                       atol=1e-4, rtol=0)


@pytest.mark.parametrize("bf_index", [0, 1])
def test_mixed_expert_stack_decodes_wire_bits(tmp_path, bf_index):
    arrays = _checkpoint(tmp_path, "qwen3_moe")
    prefix = "model.layers.0.mlp.experts."
    for i, dtype in enumerate((np.float32, np.float32, np.float16)):
        key = prefix + f"{i}.gate_proj.weight"
        arrays[key] = (np.full_like(arrays[key], 0x3f80, dtype=np.uint16) if i == bf_index
                       else np.full_like(arrays[key], .375, dtype=dtype))
    _write_safetensors(tmp_path / "model.safetensors", arrays)
    with load_hf_model(tmp_path, "cpu") as loaded, closing(cpu.from_hf_bundle(loaded, workers=2)) as engine:
        stack = engine._executor.weights["layers.0.mlp.experts.gate_proj.weight"]
        assert stack.dtype == np.float32
        np.testing.assert_array_equal(stack[bf_index], 1.)
        np.testing.assert_array_equal(stack[1-bf_index], .375)
        np.testing.assert_array_equal(stack[2], .375)
        ids = [3, 4, 8]
        np.testing.assert_allclose(_single(engine, ids, 1)[0], _reference(loaded, ids, loaded.bind_weights()),
                                   atol=1e-4, rtol=0)


def test_phi3_longrope_basis_survives_capacity_growth(tmp_path):
    _checkpoint(tmp_path, "phi3")
    path = tmp_path / "config.json"
    raw = json.loads(path.read_bytes())
    raw.update(original_max_position_embeddings=8, max_position_embeddings=32)
    raw["rope_scaling"].update(original_max_position_embeddings=8, short_factor=[1.]*4, long_factor=[8.]*4)
    path.write_text(json.dumps(raw))
    ids = [4, 8, 6, 3, 2, 10, 7, 9, 11]
    with load_hf_model(tmp_path, "cpu", max_model_len=16) as loaded, closing(
            cpu.from_hf_bundle(loaded, workers=2)) as engine:
        with closing(engine._logits(ids[:8], Event())) as stream:
            next(stream)
            incremental = stream.send(ids[-1])
        full = _single(engine, ids, 1)[0]
        np.testing.assert_allclose(incremental, full, atol=1e-4, rtol=0)
        np.testing.assert_allclose(full, _reference(loaded, ids, loaded.bind_weights()), atol=1e-4, rtol=0)
        with closing(cpu.from_hf_bundle(loaded, max_model_len=8, workers=2)) as short:
            np.testing.assert_allclose(_single(short, ids[:8], 1)[0],
                                       _reference(loaded, ids[:8], loaded.bind_weights()), atol=1e-4, rtol=0)


@pytest.mark.parametrize("action", ["reset", "close"])
def test_suspended_episode_wipes_staging(tmp_path, monkeypatch, action):
    _checkpoint(tmp_path, fmt="q8")
    buffers = []
    allocate = cpu._Episode.empty

    def capture(self, *args, **kwargs):
        value = allocate(self, *args, **kwargs)
        buffers.append(value)
        return value

    monkeypatch.setattr(cpu._Episode, "empty", capture)
    with closing(cpu.create_serve_engine(tmp_path, workers=2)) as engine:
        prompt = [4, 5, 6]
        with closing(engine._logits(prompt, Event())) as stream:
            row = next(stream)
            saved = row.copy()
            stream.send(7)
            assert any(a.any() for a in buffers)
            getattr(engine, action)()
            assert not any(a.any() for a in buffers)
            frame = stream.gi_frame.f_locals
            assert "prompt_ids" not in frame and "token" not in frame
            assert not any(x.any() for x in frame.values() if isinstance(x, np.ndarray))
            assert engine.stats["last_wipe_nz"] == 0 and engine.wipe_count == 1
            np.testing.assert_array_equal(saved, row)
            assert prompt == [4, 5, 6] and row.any()
            assert next(stream, None) is None


@pytest.mark.parametrize("action", ["cancel", "error"])
def test_abandoned_batch_wipes_partial_results(tmp_path, monkeypatch, action):
    _checkpoint(tmp_path)
    cancel = Event()
    captured = []
    original = cpu._Episode.forward

    def interrupt(self, tokens, event, next_ids, destination):
        original(self, tokens, event, next_ids, destination)
        captured.extend((tokens, next_ids, destination[0]))
        assert captured[-1][:, 0].any()
        if action == "cancel":
            cancel.set()
        else:
            raise ValueError("injected failure")

    monkeypatch.setattr(cpu._Episode, "forward", interrupt)
    with closing(cpu.create_serve_engine(tmp_path, workers=2)) as engine:
        prompts = [[4, 8], [6, 7]]
        if action == "cancel":
            assert engine.batch_logits(prompts, 3, cancel) is None
        else:
            with pytest.raises(ValueError, match="injected failure"):
                engine.batch_logits(prompts, 3, cancel)
        assert captured and not any(a.any() for a in captured)
        assert engine.wipe_count == 1 and engine.stats["last_wipe_nz"] == 0


def test_rope_parameters_and_conflicts(tmp_path):
    _checkpoint(tmp_path)
    path = tmp_path / "config.json"
    raw = json.loads(path.read_bytes())
    del raw["rope_theta"]
    raw["rope_parameters"] = {"rope_theta": 123456, "rope_type": "linear", "factor": 2.}
    raw["rope_scaling"] = {"type": "linear", "factor": 2.}
    path.write_text(json.dumps({"text_config": raw}))
    with load_hf_model(tmp_path, "cpu") as loaded:
        assert loaded.hf_config.params["rope_theta"] == 123456
        assert loaded.hf_config.params["rope_scaling"]["rope_type"] == "linear"
        assert "rope_theta" not in loaded.raw_config["text_config"]
    for updates in (dict(rope_theta=777), dict(rope_scaling=dict(type="default")),
                    dict(rope_scaling=dict(factor=3.)), dict(rope_scaling=dict(rope_theta=456))):
        path.write_text(json.dumps(dict(raw, **updates)))
        with pytest.raises(ValueError, match="Conflicting RoPE"):
            load_hf_model(tmp_path, "cpu")


def test_missing_tokenizer_diagnostic(tmp_path):
    _checkpoint(tmp_path)
    (tmp_path / "tokenizer.model").unlink()
    with pytest.raises(BackendUnavailableError) as error:
        load_hf_model(tmp_path, "cpu")
    assert error.value.backend == "cpu_sme" and error.value.requirement == "tokenizer.json"
    assert "Restore" in error.value.hint


@pytest.mark.parametrize("overrides", [
    dict(attention_bias=True), dict(mlp_bias=True), dict(hidden_act="gelu"),
    dict(layer_types=["sliding_attention"], sliding_window=16, use_sliding_window=False),
    dict(norm_topk_prob=False), dict(mlp_only_layers=[0]), dict(decoder_sparse_step=2),
    dict(shared_expert_intermediate_size=256), dict(scoring_func="sigmoid"), dict(routed_scaling_factor=2.),
])
def test_hip_rejects_unsupported_mechanics(tmp_path, overrides):
    hip = resolve_backend_adapter("hip")
    raw = dict(model_type="qwen3_moe", **overrides)
    (tmp_path / "config.json").write_text(json.dumps(raw))
    verdict = hip.supports_hf_family("qwen3_moe", config=raw)
    assert not verdict and verdict.reason
    assert not hip.accepts_checkpoint(tmp_path, raw, "bf16", "bf16")
    with pytest.raises(BackendUnavailableError) as direct:
        hip.create_serve_engine(tmp_path)
    assert verdict.reason in direct.value.format_user_message()
    _checkpoint(tmp_path, fmt="bf16")
    with load_hf_model(tmp_path, "cpu") as loaded:
        loaded.raw_config = raw
        with pytest.raises(BackendUnavailableError) as bundle:
            hip.from_hf_bundle(loaded)
        assert verdict.reason in str(bundle.value)


@pytest.mark.parametrize("name", ["self_attn.qkv_proj.weight", "mlp.experts.gate_up_proj",
                                  "mlp.experts.down_proj.weight", "mlp.switch_mlp.gate_proj.weight",
                                  "self_attn.q_proj.bias"])
def test_hip_rejects_fused_and_stacked_layouts(tmp_path, name):
    hip = resolve_backend_adapter("hip")
    name = "model.layers.0." + name
    raw = {"model_type": "qwen3_moe"}
    (tmp_path / "config.json").write_text(json.dumps(raw))
    _write_safetensors(tmp_path / "model.safetensors", {name: np.ones((4, 2, 8), np.float32)})
    assert not hip.supports_hf_family("qwen3_moe", tensor_names=(name,))
    assert not hip.accepts_checkpoint(tmp_path, raw, "bf16", "bf16")
    with pytest.raises(BackendUnavailableError) as err:
        hip.create_serve_engine(tmp_path)
    assert name in err.value.format_user_message()


@pytest.mark.parametrize("exc", [subprocess.CalledProcessError(1, "hipcc"),
                                  subprocess.TimeoutExpired("hipcc", 5), OSError("compiler unavailable")])
def test_hip_probe_subprocess_failure(monkeypatch, exc):
    from pathlib import Path
    from unittest.mock import Mock
    from selkie.backends.rocm_hip import graph_runner
    hip = resolve_backend_adapter("hip")
    monkeypatch.setattr(Path, "exists", lambda self: True)
    driver = Mock(side_effect=exc)
    monkeypatch.setattr(graph_runner, "LiveHipGraphDriver", driver)
    assert hip.available() is False
    driver.assert_called_once()


def test_tpu_sliding_layers_override_global_flag(tmp_path, monkeypatch):
    adapter = resolve_backend_adapter("tpu")
    _checkpoint(tmp_path, fmt="bf16")
    with load_hf_model(tmp_path, "cpu") as loaded:
        raw = loaded.raw_config
        assert adapter.accepts_checkpoint(tmp_path, raw, "bf16", "bf16")
        raw.update(layer_types=["sliding_attention"], use_sliding_window=False, sliding_window=16)
        assert not adapter.accepts_checkpoint(tmp_path, raw, "bf16", "bf16")
        monkeypatch.setattr(adapter, "_device", lambda: pytest.fail("premature TPU discovery"))
        with pytest.raises(BackendUnavailableError, match="sliding attention"):
            adapter.from_hf_bundle(loaded)
        (tmp_path / "config.json").write_text(json.dumps(raw))
        with pytest.raises(BackendUnavailableError, match="sliding attention"):
            load_hf_model(tmp_path, "tpu", strict_backend=False)


@pytest.mark.parametrize("key,value", [("rope_theta", 123456), ("rms_norm_eps", 1e-5),
                                       ("linear_conv_kernel_dim", 8), ("o_gate", False),
                                       ("norm_topk_prob", False), ("index_block_size", 8),
                                       ("rope_parameters", {"rope_theta": 9000}),
                                       ("rope_scaling", {"rope_type": "linear", "factor": 2})])
def test_metal_qwen4_fixed_kernel_parameters(tmp_path, key, value):
    metal = resolve_backend_adapter("metal")
    raw = {"model_type": "qwen4_35b_a3b", key: value}
    (tmp_path / "config.json").write_text(json.dumps(raw))
    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map":{}}')
    assert not metal.accepts_checkpoint(tmp_path, raw, "bf16", "q4_g64")
    with pytest.raises(BackendUnavailableError) as error:
        metal.create_serve_engine(tmp_path)
    assert ("rope" if key.startswith("rope") else key) in error.value.format_user_message().lower()


@pytest.mark.parametrize("family", ["llama", "qwen2", "qwen3"])
def test_affine_metal_fixture_normalization(tmp_path, family):
    from selkie.tests.test_metal4_hf_q4_serve import _checkpoint as affine
    c, _ = affine(tmp_path, family)
    _tokenizer(tmp_path, c.vocab_size)
    with load_hf_model(tmp_path, "metal", strict_backend=False) as loaded:
        assert loaded.quant_format == "q4_g64"
        assert not loaded.hf_config.params["attention_bias"]
        assert "num_experts_per_tok" not in loaded.hf_config.params
        assert "moe_intermediate_size" not in loaded.hf_config.params
        assert loaded.bind_weights()["layers.0.self_attn.q_proj.weight"].shape == (128, 128)


def test_cuda_distinguishes_runtime_q4_from_affine_checkpoint(tmp_path):
    cuda = resolve_backend_adapter("cuda")
    assert not cuda.supports_hf_family("qwen3", "q4_g64")
    assert cuda.supports_runtime_quant("qwen3", "q4_g64")
    _checkpoint(tmp_path, fmt="q4_g64")
    with pytest.raises(BackendUnavailableError, match="q4_g64"):
        load_hf_model(tmp_path, "cuda", strict_backend=False)
    _checkpoint(tmp_path)
    raw = json.loads((tmp_path / "config.json").read_bytes())
    assert not cuda.accepts_checkpoint(tmp_path, raw, "f32", "q4_g64")
    with pytest.raises(BackendUnavailableError, match="divisible by 64"):
        load_hf_model(tmp_path, "cuda", quant="q4", strict_backend=False)
    _checkpoint(tmp_path, fmt="bf16")
    raw = json.loads((tmp_path / "config.json").read_bytes())
    assert cuda.accepts_checkpoint(tmp_path, raw, "bf16", "q4_g64")
    with load_hf_model(tmp_path, "cuda", quant="q4", strict_backend=False) as loaded:
        assert loaded.source_format == "bf16" and loaded.quant_format == "q4_g64"
    with pytest.raises(ValueError, match="divisible by 4"):
        cuda.validate_checkpoint(dict(raw, intermediate_size=65), (), "bf16", "q4_g64")


def test_q8_public_validation_and_per_expert_rows():
    from dataclasses import replace
    from selkie.weight_bundle import PackedPlanes, QuantSchemeSpec, decode_packed
    s = QuantSchemeSpec("q8", 8, 4, scale_dtype="f32")
    codes = np.arange(-12, 12, dtype=np.int8).reshape(2, 3, 4)
    scales = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
    planes = PackedPlanes(codes, scales)
    np.testing.assert_array_equal(decode_packed(s, planes), codes * scales[..., None])
    groups = np.repeat(scales[..., None], 2, axis=2)
    np.testing.assert_array_equal(decode_packed(replace(s, group_size=2), PackedPlanes(codes, groups)),
                                  codes * scales[..., None])
    for scheme, bad in [
        (s, PackedPlanes(codes.view(np.uint8), scales)),
        (s, PackedPlanes(codes, scales.astype(np.int32))),
        (s, PackedPlanes(codes, scales.astype(np.float16))),
        (s, PackedPlanes(codes, scales.T)),
        (s, PackedPlanes(codes, scales[0])),
        (s, PackedPlanes(codes, None)),
        (s, PackedPlanes(codes, np.full_like(scales, np.nan))),
        (s, PackedPlanes(codes, groups)),
        (s, PackedPlanes(codes, scales, zeros=scales)),
        (replace(s, group_size=-1), planes),
        (replace(s, group_size=0), planes),
        (replace(s, group_size=3), planes),
        (replace(s, group_size=2), planes),
    ]:
        with pytest.raises(ValueError, match="Q8"):
            decode_packed(scheme, bad)


def test_q8_destination_rejected_before_reserve(tmp_path):
    from unittest.mock import Mock
    from selkie.weight_bundle import QuantSchemeSpec, TargetSlotSpec, WeightBundle, classify_repack_route
    _write_safetensors(tmp_path / "model.safetensors", {"w.weight": np.ones((3, 64), np.float32)})
    bundle = WeightBundle(tmp_path)
    target = TargetSlotSpec(QuantSchemeSpec("q8", 8, 64, scale_dtype="f32"))
    arena = Mock()
    with pytest.raises(ValueError, match="Q8 destination"):
        classify_repack_route(bundle["w.weight"].scheme, target)
    with pytest.raises(ValueError, match="Q8 destination"):
        bundle.stream_repack(bundle["w.weight"], target, arena, allow_requant=True)
    arena.reserve.assert_not_called()


def test_multipart_dense_bundle_shard_groups(tmp_path, monkeypatch):
    from selkie.weight_bundle import WeightBundle
    from contextlib import contextmanager
    index = {}
    for i in range(2):
        shard, key = f"part-{i}.safetensors", f"e{i}.weight"
        _write_safetensors(tmp_path / shard, {key: np.full((3, 4), i+1, np.float32)})
        index[key] = shard
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    bundle = WeightBundle(tmp_path)
    stack = bundle.stack_experts(tuple(index))
    bundle._entries[stack.name] = stack
    calls = []
    original = bundle.mapped

    @contextmanager
    def mapped(*, names):
        calls.append(tuple(names))
        with original(names=names) as planes:
            yield planes

    monkeypatch.setattr(bundle, "mapped", mapped)
    result = {}
    bundle.visit_shards(["e0.weight", stack.name], lambda name, planes: result.update({name: planes.codes.copy()}))
    assert calls == [("e0.weight",), (stack.name,)]
    np.testing.assert_array_equal(result[stack.name], np.stack([result["e0.weight"], 2*result["e0.weight"]]))


def test_q8_bounded_digit_workspace_and_coverage(tmp_path, monkeypatch):
    _checkpoint(tmp_path, fmt="q8")
    with closing(cpu.create_serve_engine(tmp_path, workers=2)) as engine:
        assert engine.stats["q8_packed_projections"] == 7
        assert engine.stats["q8_float_projections"] == 1
        assert engine.stats["q8_float_names"] == ("lm_head.weight",)
        executor = engine._executor
        allocate = cpu._Episode.empty
        peaks = []

        def measure(ep, *args, **kwargs):
            value = allocate(ep, *args, **kwargs)
            peaks[-1] = max(peaks[-1], sum(buf.nbytes for buf in ep.scratch.values()))
            return value

        monkeypatch.setattr(cpu._Episode, "empty", measure)
        for groups in (1, 2, 32):
            peaks.append(0)
            x = np.full((8, groups*64), .125, np.float32)
            codes = np.ones((64, groups*64), np.int8)
            scales = np.full((64, groups), .25, np.float32)
            executor._pack_int8("test", codes, scales)
            with cpu._Episode(engine) as ep:
                result = executor._int8(ep, x, *executor.packed["test"][1:])
                assert len(ep.scratch) == 1
                np.testing.assert_allclose(result, x @ codes.T * .25)
            assert not result.any() and engine.stats["last_wipe_nz"] == 0
        assert peaks[0] == peaks[1] == peaks[2]
        print("Q8 scratch peaks", peaks)
    _checkpoint(tmp_path)
    with closing(cpu.create_serve_engine(tmp_path, quant="q8", workers=2)) as engine:
        assert engine.stats["q8_packed_projections"] == 0
        assert engine.stats["q8_float_projections"] == 8
