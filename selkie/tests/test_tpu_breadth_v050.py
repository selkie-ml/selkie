"""TPU serving contracts, including CPU-executable checks of the native decoder."""
from contextlib import closing
import json
import struct
import subprocess
import sys
from threading import Event

import numpy as np
import pytest

from selkie.backends.tpu_pallas import serve_adapter as adapter
from selkie.core_ir import run_graph
from selkie.frontend import default_hf_config, expected_weight_shapes, lower_hf_config_to_coreir
from selkie.numeric import bf16_fence_np
from selkie.pack import pack_q4_g64
from selkie.serve.hf_loader import load_hf_model
from selkie.serve.quality_sanity import (
    EngineTarget, QualitySanityConfig, build_reference_receipt, run_quality_sanity,
)


FAMILIES = ("llama", "qwen3", "qwen3_moe", "deepseek_v2", "deepseek_v3", "gemma3_text", "mamba2")
NEW = ("deepseek_v2", "gemma3_text", "mamba2")


@pytest.mark.parametrize("family", FAMILIES)
def test_capabilities(family):
    canonical = "deepseek_v3" if family == "deepseek_v2" else family
    raw = dict(model_type=family)
    for fmt in ("bf16", "q4_g64"):
        assert adapter.supports_hf_family(canonical, fmt)
        assert adapter.accepts_checkpoint(None, raw, fmt, fmt)
        adapter.validate_checkpoint(raw, (), "bf16", fmt)
    assert adapter.supports_runtime_quant(canonical, "q4_g64")
    for fmt in ("f32", "q8"):
        assert not adapter.supports_hf_family(canonical, fmt)
        assert not adapter.supports_runtime_quant(canonical, fmt)
        assert not adapter.accepts_checkpoint(None, raw, fmt, fmt)
        assert not adapter.accepts_checkpoint(None, raw, fmt, "q4_g64")
    assert not adapter.accepts_checkpoint(None, raw, "q4_g64", "bf16")


def test_rejections():
    verdict = adapter.supports_hf_family("mamba2", "f32")
    assert verdict.missing_ops == ("SSD",) and "cpu_sme" in verdict.hint
    with pytest.raises(ValueError, match="sliding attention"):
        adapter.validate_checkpoint(dict(model_type="qwen3", layer_types=["sliding_attention"]), (), "bf16", "bf16")
    for family, bad in (
        ("deepseek_v2", dict(kv_lora_rank=0)), ("deepseek_v3", dict(qk_rope_head_dim=3)),
        ("deepseek_v3", dict(hidden_act="gelu")), ("gemma3_text", dict(mlp_bias=True)),
        ("gemma3_text", dict(attn_logit_softcapping=-1)), ("gemma3_text", dict(hidden_activation="silu")),
        ("mamba2", dict(use_bias=True)), ("mamba2", dict(time_step_limit=[2, 1])),
    ):
        assert not adapter.accepts_checkpoint(None, dict(model_type=family, **bad), "bf16", "bf16")


def test_lazy_imports():
    subprocess.run([sys.executable, "-B", "-c", """
import sys
class Block:
    def find_spec(self, name, *args):
        if name.split('.')[0] in ('jax', 'jaxlib', 'torch', 'mlx'):
            raise AssertionError(name)
sys.meta_path.insert(0, Block())
from selkie.backends.tpu_pallas import serve_adapter, breadth_serve
assert not set(sys.modules).intersection(('jax', 'jaxlib', 'torch', 'mlx'))
"""], check=True)


def _checkpoint(path, family, variant=False):
    raw = default_hf_config(family, tiny=True, max_layers=2)
    raw.update(model_type=family, vocab_size=128, hidden_size=64, intermediate_size=128)
    if family == "mamba2":
        raw.update(num_heads=8, head_dim=16, norm_before_gate=variant, use_conv_bias=not variant,
                   time_step_limit=[.01, .5], state_size=8)
    elif family.startswith("deepseek"):
        raw.update(first_k_dense_replace=1, q_lora_rank=32 if variant else None, kv_lora_rank=16,
                   qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=16, moe_intermediate_size=64,
                   num_attention_heads=2, n_shared_experts=1, routed_scaling_factor=1.3)
    else:
        raw.update(num_attention_heads=4, num_key_value_heads=2, head_dim=16)
        if family == "gemma3_text":
            cap = 50. if variant else None
            raw.update(sliding_window=4, sliding_window_pattern=2, attn_logit_softcapping=cap,
                       final_logit_softcapping=cap, query_pre_attn_scalar=16)
            if variant:
                raw["layer_types"] = ["sliding_attention", "full_attention"]
        if family == "qwen3_moe":
            raw["moe_intermediate_size"] = 64
    (path / "config.json").write_text(json.dumps(raw))
    # A random model must have visible completions for quality_sanity to score.
    vocab = {chr(i) if 33 <= i < 127 else f"<{i}>": i for i in range(128)}
    model = dict(type="BPE", vocab=vocab, merges=[], unk_id=32)
    (path / "tokenizer.json").write_text(json.dumps(dict(model=model)))
    (path / "chat_template.jinja").write_text("{{ messages[0].content }}>")
    rng = np.random.default_rng(501)
    header, data = {}, bytearray()
    for key, shape in expected_weight_shapes(raw).items():
        value = rng.uniform(-.055, .055, shape).astype(np.float32)
        if "norm" in key and family != "gemma3_text":
            value += 1.
        if key.endswith(".D"):
            value += 1.
        if "post_" in key and family == "gemma3_text":
            value -= .85
        if key.endswith(("mlp.gate.weight", "lm_head.weight")):
            value *= 4.0
        start = len(data)
        data.extend((bf16_fence_np(value).view(np.uint32) >> 16).astype("<u2").tobytes())
        header[key] = dict(shape=shape, dtype="BF16", data_offsets=[start, len(data)])
    hdr = json.dumps(header).encode()
    (path / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + data)


def _load(path, quant="bf16", capacity=128):
    return load_hf_model(path, backend="tpu_pallas", strict_backend=False, quant=quant,
                         max_model_len=capacity)


def _cos(a, b):
    return np.sum(a*b, -1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


@pytest.mark.parametrize("family,variant", [
    ("deepseek_v2", False), ("deepseek_v3", True), ("gemma3_text", False),
    ("gemma3_text", True), ("mamba2", True), ("mamba2", False),
    ("llama", False), ("qwen3", False), ("qwen3_moe", False),
])
def test_coreir(tmp_path, family, variant):
    jax = pytest.importorskip("jax")
    _checkpoint(tmp_path, family, variant)
    ids = [3, 6, 9, 5, 7, 8, 11]
    with _load(tmp_path) as loaded, closing(adapter._TpuEngine(loaded, jax.devices()[0])) as engine:
        weights = loaded.bind_weights()
        if family == "gemma3_text":
            assert engine.weights["lm_head.weight"] is engine.weights["embed_tokens.weight"]
        with closing(engine._logits(ids, Event())) as gen:
            token = None
            for _ in range(4):
                row = gen.send(token)
                graph = lower_hf_config_to_coreir(loaded.hf_config, seq=len(ids)).expand()
                ref = run_graph(graph, dict(weights, tokens=np.array([ids]))).outputs[0][0, -1]
                assert np.isfinite(row).all()
                assert _cos(row, ref) >= .9999
                assert np.max(np.abs(row-ref)) < .025
                token = int(ref.argmax())
                assert row.argmax() == token
                ids.append(token)
        assert not engine._active


@pytest.mark.parametrize("family", NEW)
def test_batches_and_quality(tmp_path, family):
    jax = pytest.importorskip("jax")
    _checkpoint(tmp_path, family)
    with _load(tmp_path) as loaded, closing(adapter._TpuEngine(loaded, jax.devices()[0])) as engine:
        target = EngineTarget(engine, batch_logits_fn=engine.batch_logits, reset_fn=engine.reset)
        for size in (4, 16):
            prompts = [[i+1, *range(1, 3+i%8)] for i in range(size)]
            batch = target.run(prompts, 3)
            for prompt, row in zip(prompts, batch):
                solo, = target.run([prompt], 3)
                assert row.ids == solo.ids and not row.nonfinite
                if jax.default_backend() == "cpu":
                    np.testing.assert_allclose(row.logits, solo.logits, atol=5e-4, rtol=5e-4)
                else:
                    assert float(_cos(row.logits, solo.logits).min()) >= 0.99
            if family == "gemma3_text":
                assert [pair[0].shape[1] for pair in engine._batch] == [4, 128]
            handles = jax.tree.leaves(engine._batch)
            engine.reset()
            assert all(a.is_deleted() for a in handles) and engine._contexts is None
            result = engine.benchmark_decode(size, 8, warmup=1, iters=2)
            assert result["nonfinite_count"] == 0
            for metric in ("ms_per_step", "tok_per_s", "active_bytes_per_step", "achieved_hbm_bw_gb_s",
                           "pct_peak_hbm_bw"):
                assert result[metric] > 0
        cfg = QualitySanityConfig(parity_max_new_tokens=2, batch_isolation_max_new_tokens=2,
                                  smoke_max_new_tokens=2, needle_lengths=(128,), needle_reply_reserve=3, max_wall_s=600.)
        ref = build_reference_receipt(target, config=cfg)
        result = run_quality_sanity(target, config=cfg, reference=ref)
        parity = result["checks"]["parity"]
        assert parity["passed"] and parity["reference_present"] and parity["batch_mode"] == "native"
        iso = result["checks"]["batch_isolation"]
        assert iso["sibling_leak_count"] == 0 and iso["nonfinite_count"] == 0 and iso["wipe_passed"]
        assert result["summary"]["nonfinite_count"] == result["summary"]["batch_leak_count"] == 0
        assert (result["summary"]["batch_sibling_kl_mbpb"] or 0.0) <= 0.05
        if jax.default_backend() == "cpu":
            assert iso["passed"], iso
        assert result["checks"]["needle"]["lengths"]["128"].get("reason") == "passkey not recalled"


@pytest.mark.parametrize("family", NEW)
def test_long_ragged_continuation(tmp_path, family):
    jax = pytest.importorskip("jax")
    _checkpoint(tmp_path, family)
    # Hit both query tiling boundaries and an incomplete SSD chunk.
    with _load(tmp_path, capacity=533) as loaded, closing(adapter._TpuEngine(loaded, jax.devices()[0])) as engine:
        prompts = [[i % 128 for i in range(519)], [2, 5, 9]]
        target = EngineTarget(engine, batch_logits_fn=engine.batch_logits, reset_fn=engine.reset)
        rows = target.run(prompts, 3)
        for prompt, row in zip(prompts, rows):
            solo, = target.run([prompt], 3)
            assert not row.nonfinite and row.ids == solo.ids
            tol = 5e-4 if jax.default_backend() == "cpu" else 2e-2
            np.testing.assert_allclose(row.logits, solo.logits, atol=tol, rtol=tol)
            assert float(_cos(row.logits, solo.logits).min()) >= 0.9999
        with closing(engine._logits([3], Event())) as gen:
            next(gen)
            engine.reset()
            assert next(gen, None) is None


def test_group_limited_routing():
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.breadth_serve import _route

    logits = jax.numpy.array([[3., 1., 2., 0.]])
    p = dict(num_experts_per_tok=2, scoring_func="softmax", topk_method="group_limited_greedy",
             n_group=2, topk_group=1, norm_topk_prob=True, routed_scaling_factor=3.)
    ids, probs = _route(logits, {}, p, True)
    np.testing.assert_array_equal(ids, [[0, 1]])
    np.testing.assert_allclose(probs, jax.nn.softmax(logits[:, :2]), rtol=1e-5)
    p.update(topk_method="noaux_tc", scoring_func="sigmoid", norm_topk_prob=False)
    correction = jax.numpy.array([0., 0., 1., 2.])
    ids, probs = _route(logits, {"mlp.gate.e_score_correction_bias": correction}, p, True)
    np.testing.assert_array_equal(ids, [[3, 2]])
    np.testing.assert_allclose(probs, 3*jax.nn.sigmoid(logits[:, [3, 2]]), rtol=1e-5)


@pytest.mark.parametrize("family", FAMILIES)
def test_runtime_pack(tmp_path, family):
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.breadth_serve import _Q4

    _checkpoint(tmp_path, family, family == "deepseek_v3")
    prompts = [[3, 5, 8, 11, 7], [4, 9]]
    outputs = []
    for quant in ("bf16", "q4_g64"):
        with _load(tmp_path, quant) as loaded, closing(adapter._TpuEngine(loaded, jax.devices()[0])) as engine:
            assert loaded.source_format == "bf16" and engine.info.quant == quant
            if quant == "q4_g64":
                banks = [w for w in engine.weights.values() if isinstance(w, _Q4)]
                assert banks and all(w.codes.dtype == jax.numpy.uint4 for w in banks)
            outputs.append(np.stack([engine.batch_logits(prompts), engine.batch_logits([p+[2] for p in prompts])]))
    assert np.isfinite(outputs).all()
    assert _cos(*outputs).min() >= .99


@pytest.mark.parametrize("family", NEW)
def test_narrow_state(tmp_path, family):
    jax = pytest.importorskip("jax")
    _checkpoint(tmp_path, family)
    with _load(tmp_path) as loaded, closing(adapter._TpuEngine(
            loaded, jax.devices()[0], kv_dtype="e5m2", state_dtype="bf16")) as engine:
        for i in (6, 7):
            assert np.isfinite(engine.batch_logits([list(range(i)), list(range(i-2))])).all()
        dtype = jax.numpy.bfloat16 if family == "mamba2" else jax.numpy.float8_e5m2
        assert engine._batch[0][1].dtype == dtype


def test_mamba2_state_dtype_invariant_across_batch_sizes(tmp_path):
    jax = pytest.importorskip("jax")
    _checkpoint(tmp_path, "mamba2")
    with _load(tmp_path) as loaded, closing(adapter._TpuEngine(loaded, jax.devices()[0])) as engine:
        prompt = [3, 5, 7, 9]
        solo = engine.batch_logits([prompt])
        assert engine._batch[0][1].dtype == jax.numpy.float32
        big = engine.batch_logits([prompt] + [[2, 4, 6]] * 19)
        assert engine._batch[0][1].dtype == jax.numpy.float32
        tol = 5e-4 if jax.default_backend() == "cpu" else 2e-2
        np.testing.assert_allclose(big[0], solo[0], atol=tol, rtol=tol)
        assert float(_cos(big[0], solo[0])) >= 0.9999
        nxt_big = engine.batch_logits([prompt + [11]] + [[2, 4, 6, 8]] * 19)
        engine.reset()
        engine.batch_logits([prompt])
        nxt_solo = engine.batch_logits([prompt + [11]])
        np.testing.assert_allclose(nxt_big[0], nxt_solo[0], atol=tol, rtol=tol)
        assert float(_cos(nxt_big[0], nxt_solo[0])) >= 0.9999


def test_pack_panels():
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.breadth_serve import _pack_moe_layer_pallas_jax, _panel_from_q4
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import pack_moe_weights_tpu

    rng = np.random.default_rng(1234)
    arrays = [jax.numpy.asarray(rng.normal(0, .1, shape), jax.numpy.bfloat16)
              for shape in [(2, 128, 512)]*2 + [(2, 512, 128)]]
    gate, up, down = (np.asarray(a, np.float32) for a in arrays)
    gu_q4 = pack_q4_g64(np.concatenate([gate, up], 1))
    dn_q4 = pack_q4_g64(down)
    expected = pack_moe_weights_tpu(gu_q4, dn_q4, arch="v6e", tile_n=128, tile_k=512,
                                    fuse_multitile=True, coarse_panels=True, q4_layout="byte_pair")

    def unpack_codes(words):
        nibbles = (words[..., None] >> (4 * np.arange(8, dtype=np.uint32))) & 15
        return nibbles.reshape(words.shape[0], words.shape[1], -1, 64)

    # 1. Exact bit-for-bit panel layout match on identical quantized nibbles/metadata.
    gu_panel = jax.jit(_panel_from_q4)(jax.numpy.asarray(unpack_codes(gu_q4[0])),
                                       jax.numpy.asarray(gu_q4[1]), jax.numpy.asarray(gu_q4[2]))
    dn_panel = jax.jit(_panel_from_q4)(jax.numpy.asarray(unpack_codes(dn_q4[0])),
                                       jax.numpy.asarray(dn_q4[1]), jax.numpy.asarray(dn_q4[2]))
    np.testing.assert_array_equal(gu_panel, expected.gu_panels)
    np.testing.assert_array_equal(dn_panel, expected.dn_panels)

    # 2. End-to-end on-device BF16 -> Q4 panel packer matches expected geometry and scales.
    actual = jax.jit(_pack_moe_layer_pallas_jax)(*arrays)
    assert actual.gu_panels.shape == expected.gu_panels.shape
    assert actual.dn_panels.shape == expected.dn_panels.shape
    np.testing.assert_array_equal(actual.gu_panels[..., 64:, :], expected.gu_panels[..., 64:, :])
    np.testing.assert_array_equal(actual.dn_panels[..., 16:, :], expected.dn_panels[..., 16:, :])


def test_streaming_experts(monkeypatch):
    """Exercise the same independent projection arrivals as a sharded checkpoint."""
    jax = pytest.importorskip("jax")
    from types import SimpleNamespace
    from selkie.backends.tpu_pallas.breadth_serve import _experts, stream_weights
    from selkie.backends.tpu_pallas.kernels import ragged_gmm_moe as moe

    rng = np.random.default_rng(44)
    d, f, e = 512, 128, 4
    raw = {name: jax.numpy.asarray(rng.normal(0, .04, (e, *shape)), jax.numpy.bfloat16)
           for name, shape in (("down", (d, f)), ("up", (f, d)), ("gate", (f, d)))}

    def bind(dtype, consume):
        assert dtype is None
        for key, value in raw.items():
            assert consume("layers.0.mlp.experts."+key+"_proj.weight", np.asarray(value).view(np.uint16))

    loaded = SimpleNamespace(_bind=bind, hf_config=SimpleNamespace(params=dict(hidden_size=d, moe_intermediate_size=f)),
                             lowered=SimpleNamespace(weights=SimpleNamespace(aliases={})))
    weights = stream_weights(loaded, "q4_g64", True)
    assert set(weights) == {"layers.0.mlp.packed"}
    packed = weights["layers.0.mlp.packed"]
    if jax.default_backend() == "cpu":
        from functools import partial
        monkeypatch.setattr(moe, "ragged_gmm_moe", partial(moe.ragged_gmm_moe, interpret=True))
    x = jax.numpy.asarray(rng.normal(size=(4, d)), jax.numpy.float32)
    ids = jax.numpy.array([[0, 1], [2, 1], [3, 0], [1, 3]])
    coef = jax.numpy.full(ids.shape, .5)
    out = jax.jit(_experts)(x, ids, coef, {"mlp.packed": packed})
    w = {f"mlp.experts.{key}_proj.weight": val for key, val in raw.items()}
    ref = _experts(x, ids, coef, w)
    assert np.isfinite(out).all() and _cos(out, ref).min() > .96
