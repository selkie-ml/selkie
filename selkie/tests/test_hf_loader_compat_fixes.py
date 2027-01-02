"""Regression tests for v0.5.1 50-model fuzzing fixes (P0/P1/P2)."""
from __future__ import annotations

import http.client
import json
import math
import struct

import numpy as np
import pytest

from selkie.frontend.hf_configs import default_hf_config, parse_hf_config
from selkie.lower.batch_regime_solver import (
    BatchRegimeSolver,
    RegimeQuery,
    gfx942_caps,
    weight_bytes_per_element,
)
from selkie.lower.kink_detector import ParetoPoint, RooflineParams, detect_pareto_kinks
from selkie.serve import EchoServeEngine, hf_loader
from selkie.serve.jinja_mini import TemplateError, render
from selkie.serve.tokenizer import Tokenizer
from selkie.tests._http_helpers import running


# ---------------------------------------------------------------------------
# P0-1: _DEFAULTS must not leak onto real HF configs
# ---------------------------------------------------------------------------

def test_p0_1_hf_configs_no_defaults_leakage():
    # TinyLlama / SmolLM2: hidden_size=2048, num_attention_heads=32, no head_dim
    tiny = parse_hf_config({
        "model_type": "llama",
        "hidden_size": 2048,
        "intermediate_size": 5632,
        "num_hidden_layers": 22,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "vocab_size": 32000,
    })
    assert tiny.params["head_dim"] == 64
    assert tiny.params["rope_scaling"] is None

    # Llama-2 / custom Llama omitting rope_scaling and num_key_value_heads
    llama2 = parse_hf_config({
        "model_type": "llama",
        "hidden_size": 4096,
        "intermediate_size": 11008,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "vocab_size": 32000,
    })
    assert llama2.params["head_dim"] == 128
    assert llama2.params["num_key_value_heads"] == 32
    assert llama2.params["rope_scaling"] is None

    # Phi-4 omitting rope_scaling must not inherit Phi-3.5 48-element longrope
    phi4 = parse_hf_config({
        "model_type": "phi3",
        "hidden_size": 5120,
        "intermediate_size": 17920,
        "num_hidden_layers": 40,
        "num_attention_heads": 40,
        "num_key_value_heads": 10,
        "vocab_size": 100352,
    })
    assert phi4.params["head_dim"] == 128
    assert phi4.params["rope_scaling"] is None
    assert phi4.params["sliding_window"] is None

    # Mistral omitting sliding_window must not force 4096
    mistral = parse_hf_config({
        "model_type": "mistral",
        "hidden_size": 5120,
        "intermediate_size": 32768,
        "num_hidden_layers": 40,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 131072,
    })
    assert mistral.params["sliding_window"] is None

    # Cohere omitting use_qk_norm must default to False
    cohere = parse_hf_config({
        "model_type": "cohere",
        "hidden_size": 4096,
        "intermediate_size": 11008,
        "num_hidden_layers": 16,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "vocab_size": 256000,
    })
    assert cohere.params["use_qk_norm"] is False

    # Reference default_hf_config snapshots remain intact
    assert default_hf_config("llama")["rope_scaling"]["rope_type"] == "llama3"
    assert default_hf_config("mistral")["sliding_window"] == 4096


# ---------------------------------------------------------------------------
# P0-2: GGUF partial rotary de-interleaving & fused attn_qkv.weight
# ---------------------------------------------------------------------------

def _write_gguf_v3(path, metadata, tensors):
    """Minimal GGUF v3 writer (F32 tensors, 32-byte aligned)."""
    def put_str(buf, s):
        b = s.encode("utf-8")
        buf += struct.pack("<Q", len(b)) + b

    def put_val(buf, typ, val):
        buf += struct.pack("<I", typ)
        if typ == 4:      # uint32
            buf += struct.pack("<I", val)
        elif typ == 6:    # float32
            buf += struct.pack("<f", val)
        elif typ == 7:    # bool
            buf += struct.pack("<?", val)
        elif typ == 8:    # string
            put_str(buf, val)
        elif typ == 9:    # array (sub_type, items)
            sub_t, items = val
            buf += struct.pack("<IQ", sub_t, len(items))
            for item in items:
                if sub_t == 8:
                    put_str(buf, item)
                elif sub_t == 4:
                    buf += struct.pack("<I", item)
                elif sub_t == 6:
                    buf += struct.pack("<f", item)
        else:
            raise ValueError(typ)

    hdr = bytearray(b"GGUF")
    hdr += struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for k, (typ, val) in metadata.items():
        put_str(hdr, k)
        put_val(hdr, typ, val)

    align = 32
    data_chunks = []
    offset = 0
    for name, arr in tensors:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        put_str(hdr, name)
        # GGML dimension order is reversed relative to numpy (cols, rows, ...).
        dims = list(reversed(a.shape))
        hdr += struct.pack("<I", len(dims))
        for d in dims:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<IQ", 0, offset)  # type=0 (F32)
        raw = a.tobytes()
        pad = (-len(raw)) % align
        data_chunks.append(raw + b"\x00" * pad)
        offset += len(raw) + pad

    pad_hdr = (-len(hdr)) % align
    hdr += b"\x00" * pad_hdr
    path.write_bytes(bytes(hdr) + b"".join(data_chunks))


def _base_llama_gguf_meta(head_dim=16, rope_dim=16, heads=2, kv_heads=1, hidden=32, inter=48, vocab=16):
    tokens = [f"t{i}" for i in range(vocab)]
    return {
        "general.architecture": (8, "llama"),
        "llama.block_count": (4, 1),
        "llama.embedding_length": (4, hidden),
        "llama.attention.head_count": (4, heads),
        "llama.attention.head_count_kv": (4, kv_heads),
        "llama.attention.key_length": (4, head_dim),
        "llama.feed_forward_length": (4, inter),
        "llama.context_length": (4, 64),
        "llama.rope.dimension_count": (4, rope_dim),
        "llama.rope.freq_base": (6, 10000.0),
        "llama.attention.layer_norm_rms_epsilon": (6, 1e-5),
        "tokenizer.ggml.model": (8, "gpt2"),
        "tokenizer.ggml.tokens": (9, (8, tokens)),
        "tokenizer.ggml.bos_token_id": (4, 1),
        "tokenizer.ggml.eos_token_id": (4, 2),
    }


def test_p0_2_gguf_partial_rotary_preserves_non_rotary_rows(tmp_path):
    gguf_path = tmp_path / "partial_rope.gguf"
    h, d, r, heads, kv, inter, vocab = 32, 16, 8, 2, 1, 48, 16
    q_in = np.arange(heads * d * h, dtype=np.float32).reshape(heads * d, h)
    k_in = np.arange(kv * d * h, dtype=np.float32).reshape(kv * d, h) + 1000.0
    v_in = np.arange(kv * d * h, dtype=np.float32).reshape(kv * d, h) + 2000.0
    tensors = [
        ("token_embd.weight", np.zeros((vocab, h), np.float32)),
        ("output_norm.weight", np.ones((h,), np.float32)),
        ("output.weight", np.zeros((vocab, h), np.float32)),
        ("blk.0.attn_norm.weight", np.ones((h,), np.float32)),
        ("blk.0.ffn_norm.weight", np.ones((h,), np.float32)),
        ("blk.0.attn_q.weight", q_in),
        ("blk.0.attn_k.weight", k_in),
        ("blk.0.attn_v.weight", v_in),
        ("blk.0.attn_output.weight", np.zeros((h, heads * d), np.float32)),
        ("blk.0.ffn_gate.weight", np.zeros((inter, h), np.float32)),
        ("blk.0.ffn_up.weight", np.zeros((inter, h), np.float32)),
        ("blk.0.ffn_down.weight", np.zeros((h, inter), np.float32)),
    ]
    _write_gguf_v3(gguf_path, _base_llama_gguf_meta(head_dim=d, rope_dim=r), tensors)
    with hf_loader.load_hf_model(gguf_path, backend="cpu_sme", strict=False) as loaded:
        w = loaded.bind_weights()
    q_out = w["layers.0.self_attn.q_proj.weight"].reshape(heads, d, h)
    k_out = w["layers.0.self_attn.k_proj.weight"].reshape(kv, d, h)
    # Rotary rows [0..7] de-interleaved: [0,2,4,6,1,3,5,7]
    expected_rot = [0, 2, 4, 6, 1, 3, 5, 7]
    for head in range(heads):
        np.testing.assert_array_equal(q_out[head, :r], q_in.reshape(heads, d, h)[head, expected_rot])
        # Non-rotary pass-through half [8..15] MUST be untouched!
        np.testing.assert_array_equal(q_out[head, r:], q_in.reshape(heads, d, h)[head, r:])
    np.testing.assert_array_equal(k_out[0, :r], k_in.reshape(kv, d, h)[0, expected_rot])
    np.testing.assert_array_equal(k_out[0, r:], k_in.reshape(kv, d, h)[0, r:])


def test_p0_2_gguf_fused_attn_qkv_deinterleaves_q_and_k_only(tmp_path):
    gguf_path = tmp_path / "fused_qkv.gguf"
    h, d, r, heads, kv, inter, vocab = 32, 16, 8, 2, 1, 48, 16
    q_in = np.arange(heads * d * h, dtype=np.float32).reshape(heads * d, h)
    k_in = np.arange(kv * d * h, dtype=np.float32).reshape(kv * d, h) + 5000.0
    v_in = np.arange(kv * d * h, dtype=np.float32).reshape(kv * d, h) + 9000.0
    qkv_in = np.concatenate([q_in, k_in, v_in], axis=0)
    tensors = [
        ("token_embd.weight", np.zeros((vocab, h), np.float32)),
        ("output_norm.weight", np.ones((h,), np.float32)),
        ("output.weight", np.zeros((vocab, h), np.float32)),
        ("blk.0.attn_norm.weight", np.ones((h,), np.float32)),
        ("blk.0.ffn_norm.weight", np.ones((h,), np.float32)),
        ("blk.0.attn_qkv.weight", qkv_in),
        ("blk.0.attn_output.weight", np.zeros((h, heads * d), np.float32)),
        ("blk.0.ffn_gate.weight", np.zeros((inter, h), np.float32)),
        ("blk.0.ffn_up.weight", np.zeros((inter, h), np.float32)),
        ("blk.0.ffn_down.weight", np.zeros((h, inter), np.float32)),
    ]
    _write_gguf_v3(gguf_path, _base_llama_gguf_meta(head_dim=d, rope_dim=r), tensors)
    with hf_loader.load_hf_model(gguf_path, backend="cpu_sme", strict=False) as loaded:
        w = loaded.bind_weights()
    expected_rot = [0, 2, 4, 6, 1, 3, 5, 7]
    q_out = w["layers.0.self_attn.q_proj.weight"].reshape(heads, d, h)
    k_out = w["layers.0.self_attn.k_proj.weight"].reshape(kv, d, h)
    v_out = w["layers.0.self_attn.v_proj.weight"]
    for head in range(heads):
        np.testing.assert_array_equal(q_out[head, :r], q_in.reshape(heads, d, h)[head, expected_rot])
        np.testing.assert_array_equal(q_out[head, r:], q_in.reshape(heads, d, h)[head, r:])
    np.testing.assert_array_equal(k_out[0, :r], k_in.reshape(kv, d, h)[0, expected_rot])
    np.testing.assert_array_equal(k_out[0, r:], k_in.reshape(kv, d, h)[0, r:])
    np.testing.assert_array_equal(v_out, v_in)


# ---------------------------------------------------------------------------
# P0-3 & P1-3: DeepSeek-V3/R1 GGUF routing + exp_probs_b.bias + Gemma post_ffw_norm
# ---------------------------------------------------------------------------

def test_p0_3_deepseek_v3_gguf_routing_and_bias_mapping():
    meta = {
        "general.architecture": "deepseek2",
        "deepseek2.block_count": 4,
        "deepseek2.embedding_length": 64,
        "deepseek2.feed_forward_length": 128,
        "deepseek2.attention.head_count": 4,
        "deepseek2.attention.head_count_kv": 4,
        "deepseek2.attention.key_length": 24,
        "deepseek2.attention.value_length": 16,
        "deepseek2.rope.dimension_count": 8,
        "deepseek2.attention.q_lora_rank": 32,
        "deepseek2.attention.kv_lora_rank": 16,
        "deepseek2.expert_count": 16,
        "deepseek2.expert_used_count": 4,
        "deepseek2.expert_feed_forward_length": 32,
        "deepseek2.expert_shared_count": 1,
        "deepseek2.leading_dense_block_count": 1,
        "deepseek2.expert_gating_func": 2,
        "deepseek2.expert_group_count": 4,
        "deepseek2.expert_group_used_count": 2,
        "deepseek2.vocab_size": 256,
    }
    shapes = {
        "token_embd.weight": (256, 64),
        "output.weight": (256, 64),
        "blk.1.exp_probs_b.bias": (1, 16),
        "blk.1.ffn_gate_exps.weight": (16, 32, 64),
    }
    raw = hf_loader.gguf_metadata_to_hf_config(meta, shapes)
    cfg = parse_hf_config(raw)
    assert cfg.model_type == "deepseek_v3"
    assert cfg.params["scoring_func"] == "sigmoid"
    assert cfg.params["topk_method"] == "noaux_tc"
    assert cfg.params["n_group"] == 4
    assert cfg.params["topk_group"] == 2
    assert cfg.params["q_lora_rank"] == 32
    assert hf_loader._gg_name("blk.1.exp_probs_b.bias") == "layers.1.mlp.gate.e_score_correction_bias"


def test_p1_3_gemma_post_ffw_norm_alias():
    assert hf_loader._gg_name("blk.0.post_ffw_norm.weight") == "layers.0.post_feedforward_layernorm.weight"
    assert hf_loader._gg_name("blk.3.ffn_post_norm.weight") == "layers.3.post_feedforward_layernorm.weight"


# ---------------------------------------------------------------------------
# P0-5: kink_detector guards ZeroDivisionError / inf / NaN on extreme inputs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("policy", ["auto", "legacy", "envelope", "traffic_chord"])
def test_p0_5_kink_detector_no_zerodiv_or_nonfinite(policy):
    extreme_cases = [
        (
            [ParetoPoint(1, 1.0, 100.0, roof_latency_ms=1e-300),
             ParetoPoint(2, 1.0, 100.0, roof_latency_ms=1e300)],
            None,
        ),
        (
            [ParetoPoint(1, 1.0, 100.0, roof_latency_ms=1e300),
             ParetoPoint(2, 1.0, 100.0, roof_latency_ms=1e-300)],
            None,
        ),
        (
            [ParetoPoint(1, 1e307, 1e-300), ParetoPoint(2, 1e308, 1e-300)],
            None,
        ),
        (
            [ParetoPoint(1, 1e-300, 1e300), ParetoPoint(2, 1e300, 1e-300)],
            None,
        ),
        (
            [ParetoPoint(1, 5e-324, 100.0), ParetoPoint(2, 1e-323, 200.0)],
            None,
        ),
        (
            [ParetoPoint(1, 1.0, 100.0), ParetoPoint(1 << 60, 2.0, 200.0)],
            RooflineParams(1000.0, 100.0, base_bytes=1e6, num_experts=128, top_k=8,
                           expert_ffn_bytes=1e6, routing_mode="static_balanced"),
        ),
    ]
    for pts, roof in extreme_cases:
        try:
            rep = detect_pareto_kinks(pts, roofline=roof, policy=policy)
        except ValueError:
            continue
        for f in rep.findings:
            assert math.isfinite(f.score)
            for opt in (f.tau, f.excess_ratio, f.excess_env, f.chord_excess, f.delta_ms, f.bw_drop, f.rebound):
                if opt is not None:
                    assert math.isfinite(opt)


# ---------------------------------------------------------------------------
# P1-2: jinja_mini supports Falcon3, Mistral-Small-3.1, Granite-3.1, Qwen3-Coder, Qwen3.5
# ---------------------------------------------------------------------------

def test_p1_2_jinja_mini_five_live_hf_constructs():
    # Falcon3: inline if without else
    assert render("{{- '<|assistant|>' if add_generation_prompt }}", add_generation_prompt=True) == "<|assistant|>"
    assert render("{{- '<|assistant|>' if add_generation_prompt }}", add_generation_prompt=False) == ""

    # Mistral-Small-3.1 & Granite-3.1: strftime_now + membership on undefined var
    date_out = render("{{ strftime_now('%Y-%m-%d') }}{% if 'x' in controls %}!{% endif %}")
    assert len(date_out) == 10 and date_out[4] == "-" and date_out[7] == "-"

    # Qwen3-Coder & Qwen3.5: macro with defaults, ~ concat, | safe, loop.previtem/nextitem/revindex
    tpl = (
        "{%- macro fmt(x, tag='p') %}{{ '<' ~ tag ~ '>' ~ (x | tojson | safe) ~ '</' ~ tag ~ '>' }}{% endmacro %}"
        "{%- for m in messages %}"
        "{{ loop.revindex }}:"
        "{% if loop.previtem %}prev={{ loop.previtem.role }},{% endif %}"
        "{{ fmt(m.content) }}"
        "{% if loop.nextitem %},next={{ loop.nextitem.role }}{% endif %}|"
        "{%- endfor %}"
    )
    out = render(tpl, messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}])
    assert out == '2:<p>"hi"</p>,next=assistant|1:prev=user,<p>"yo"</p>|'

    # Sandbox guards: recursive macro and oversized/malformed strftime_now / raise_exception rejected
    with pytest.raises(TemplateError):
        render("{% macro rec(x) %}{{ rec(x) }}{% endmacro %}{{ rec(1) }}")
    with pytest.raises(TemplateError):
        render("{{ strftime_now('" + "%Y" * 40 + "') }}")
    with pytest.raises(TemplateError):
        render("{{ strftime_now() }}")
    with pytest.raises(TemplateError):
        render("{{ strftime_now('%Y', '%m') }}")
    with pytest.raises(TemplateError):
        render("{{ raise_exception() }}")
    with pytest.raises(TemplateError):
        render("{{ raise_exception('a', 'b') }}")

    # Jinja2 ~ precedence: tighter than +/-, looser than */% and unary -, tighter than comparisons
    assert render("{{ 'a' ~ 1 + 'b' }}") == "a1b"
    assert render("{{ 'a' ~ 2 * 3 }}") == "a6"
    assert render("{{ 'a' ~ (1 + 2) }}") == "a3"
    assert render("{{ 'a' ~ 5 % 3 }}") == "a2"
    assert render("{{ 'a' ~ -1 }}") == "a-1"
    assert render("{{ 'a' ~ -2 * 3 }}") == "a-6"
    assert render("{% for x in [10, 20] %}{{ 'Tool #' ~ (loop.index0 + 1) }} {% endfor %}") == "Tool #1 Tool #2 "
    assert render("{{ 'a' ~ 1 + 'b' == 'a1b' }}") == "True"
    assert render("{{ (1 + 2) is equalto 3 }}") == "True"
    assert render("{{ -1 is number }}") == "True"
    with pytest.raises(TemplateError):
        render("{{ 'a' ~ 1 + 2 }}")
    with pytest.raises(TemplateError):
        render("{{ 'a' ~ 1 - 2 }}")


# ---------------------------------------------------------------------------
# P1-4: BatchRegimeSolver supports canonical hf_loader quant strings
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("quant", [
    "q4", "q4_g128", "awq", "awq_g128", "gptq", "compressed_tensors", "gguf",
    "mxfp4_g32", "nvfp4_g16", "fp8_e4m3fn", "fp8_e4m3fnuz", "q8",
    "q4_1", "q5_0", "q5_1", "q5_k",
    "gguf_q4_0", "gguf_q4_1", "gguf_q4_k", "gguf_q4_k_m",
    "gguf_q5_0", "gguf_q5_1", "gguf_q5_k", "gguf_q6_k", "gguf_q8_0",
])
def test_p1_4_batch_regime_solver_canonical_quants(quant):
    bpe = weight_bytes_per_element(quant)
    assert 0.4 < bpe <= 4.0
    solver = BatchRegimeSolver(gfx942_caps())
    plan = solver.solve(RegimeQuery("dense_proj", 4, (4096,), 4096, quant))
    assert plan.estimated_us > 0 and plan.runs


# ---------------------------------------------------------------------------
# P2: HEAD /health, CORS X-Stainless-*, lone UTF-16 surrogates, assistant tool_calls
# ---------------------------------------------------------------------------

def test_p2_head_health_and_models():
    with running() as client:
        for path in ("/health", "/v1/models"):
            conn = client.connect()
            try:
                conn.request("HEAD", path)
                resp = conn.getresponse()
                body = resp.read()
                assert resp.status == 200
                assert int(resp.getheader("Content-Length", "0")) > 0
                assert body == b""
            finally:
                conn.close()
        # HEAD on POST-only route must still be 405
        conn = client.connect()
        try:
            conn.request("HEAD", "/v1/chat/completions")
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 405
        finally:
            conn.close()


def test_p2_cors_includes_stainless_headers():
    with running(cors_origin="https://app.local") as client:
        headers = client("/v1/chat/completions", method="OPTIONS", status=204)
        allow_hdrs = headers.get("Access-Control-Allow-Headers", "")
        assert "X-Stainless-*" not in allow_hdrs
        assert "X-Stainless-Lang" in allow_hdrs
        assert "X-Stainless-Package-Version" in allow_hdrs
        assert "HEAD" in headers.get("Access-Control-Allow-Methods", "")


def test_p2_lone_surrogates_return_clean_400_and_valueerror():
    tok = Tokenizer({"model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}})
    with pytest.raises(ValueError, match="surrogate"):
        tok.encode("bad \ud800 text")

    with running(EchoServeEngine("test")) as client:
        for route, payload in (
            ("/v1/completions", '{"model":"test","prompt":"hi \\ud800 there"}'),
            ("/v1/chat/completions", '{"model":"test","messages":[{"role":"user","content":"hi \\ud800"}]}'),
        ):
            conn = client.connect()
            try:
                raw = payload.encode("utf-8")
                conn.request("POST", route, body=raw, headers={
                    "Content-Type": "application/json",
                    "Content-Length": str(len(raw)),
                })
                resp = conn.getresponse()
                data = json.loads(resp.read().decode("utf-8"))
                assert resp.status == 400
                assert "surrogate" in data["error"]["message"].lower()
            finally:
                conn.close()


def test_p2_assistant_tool_calls_without_content():
    with running(EchoServeEngine("test")) as client:
        resp = client("/v1/chat/completions", {
            "model": "test",
            "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}]},
                {"role": "tool", "content": "72F"},
            ],
        })
        assert resp["choices"][0]["message"]["role"] == "assistant"
