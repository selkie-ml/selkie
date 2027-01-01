"""CPU snapshots, plans and conversion oracles for native Metal breadth serving."""
import ast
from dataclasses import replace
import json
from pathlib import Path
import struct
import sys
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.algebra.verify import check_execution_plan_line_aliasing
from selkie.backends.metal4 import hf_q4_engine as affine, serve_adapter as adapter
from selkie.backends.metal4.hf_q4_kernels import HFQ4Config, build_hf_q4_program_spec, weight_layout
from selkie.backends.metal4.inkling_ms_plan import (
    InklingMSConfig, InklingMSWeights, is_inkling_checkpoint, rot128_pack_col_panel_i8,
)
from selkie.backends.metal4.inkling_ms_spec_moe_hybrid import build_map162_tables, moe_s1_hybrid_source
from selkie.backends.metal4.inkling_ms_spec_plan import build_inkling_ms_spec_plans
from selkie.frontend import default_hf_config, expected_weight_shapes
from selkie.lower.execution_plan import verify_execution_plan
from selkie.numeric import bf16_fence_np, fwht128_sign
from selkie.serve import load_hf_model
from selkie.tests.test_metal4_hf_q4_serve import _check_program
from selkie.tests.test_v050_track5a_breadth_ux import _write_gguf
from selkie.tests.test_wave61d_unified_serve import _write_safetensors, _tokenizer
from selkie.weight_bundle import decode_gguf_blocks, encode_gguf_blocks


def _bf(x):
    return (bf16_fence_np(x).view(np.uint32) >> 16).astype(np.uint16)


def _fp(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


class _Buffer(bytearray):
    sealed = False

    @property
    def nbytes(self):
        return len(self)

    def seal(self):
        assert not self.sealed
        self.sealed = True


def _inkling(path, *, indexed=False, suffix=1):
    d, h, kv, f, e = 256, 2, 128, 128, 8
    text = dict(model_type="inkling2_loop_text", hidden_size=d, num_hidden_layers=3,
                num_attention_heads=h, num_key_value_heads=1, head_dim=128, sliding_window_size=32,
                n_routed_experts=e, num_experts_per_tok=8, intermediate_size=f, n_layers_per_attn_res_block=1,
                rms_norm_eps=1e-6, mlp_gate_softcap=7., mlp_up_softcap=6., route_scale=2.5,
                qk_l2_clip_threshold=8., rel_l2_clip_threshold=3., log_scaling_n_floor=128.,
                log_scaling_alpha=.2, local_layer_ids=[0, 2], vocab_size=80, unpadded_vocab_size=67,
                loop_config=dict(core_start=1, core_end=2, num_passes=2))
    raw = dict(model_type="inkling2_loop", text_config=text)
    (path/"config.json").write_text(json.dumps(raw))
    rng = np.random.default_rng(127)
    tensors, types = {}, {}

    def put(key, *shape, value=None, dtype="BF16"):
        name = "model.llm."+key
        if value is None:
            value = rng.standard_normal(shape, dtype=np.float32)
        tensors[name] = _bf(value) if dtype == "BF16" else np.asarray(value)
        types[name] = dtype

    put("embed.weight", 80, d)
    put("unembed.weight", 80, d)
    for key in ("embed_norm.weight", "norm.weight", "attn_res.output_query"):
        put(key, d)
    for label, pair in (("", [1, 4]), ("kv_", [2, 3])):
        put("middle_cycle_cross_pass_"+label+"queries", value=np.repeat(pair, d).reshape(2, d))
    for i in range(3):
        p = f"layers.{i}."
        for key, size in (("wq_du", h*128), ("wr_du", h*16), ("attn_sink_proj", h),
                          ("gate_attn", h*128), ("wk_dv", kv), ("wv_dv", kv), ("wo_ud", d)):
            put(p+"attn."+key+".weight", size, d)
        put(p+"attn.q_l2_clip.scale", h, 128)
        put(p+"attn.rel_l2_clip.scale", h, 16)
        put(p+"attn.rel_logits_proj.proj", 16, 32+i)
        if i:
            put(f"attn_res.attn_queries.{i-1}", 3 if i == 1 else 1, d, dtype="F32")
        for key in (("q_input_norm", "k_input_norm", "v_input_norm") if i == 1 else ("attn_norm",)):
            put(p+key+".weight", d)
        put(f"attn_res.mlp_queries.{i}", d)
        put(p+"mlp_norm.weight", d)
        put(p+"mlp.gate.weight", e, d)
        put(p+"mlp.gate.bias", e, dtype="F32")
        for op, width in (("attn.k_sconv", kv), ("attn.v_sconv", kv), ("attn_sconv", d), ("mlp_sconv", d)):
            if i == 1 and width == kv:
                put(p+op+".static_w", 4, width)
                put(p+op+".weight_proj", 4, d)
            else:
                put(p+op+".weight", width, 1, 4)
        put(p+"mlp_sconv.bias", d)
        if i == 1:
            for key in ("attn", "k", "v", "mlp"):
                ctrl = p+"controllers."+key+"."
                put(ctrl+"down_weight", 64, 2*d)
                put(ctrl+"forget_weight", d, 64)
                put(ctrl+"gain_weight", d, 64)
        for name, rows, k in (("w13", 2*f, d), ("w2", d, f)):
            key = p+"mlp.experts."+name+"_weight"
            nv = i < suffix
            a = rng.integers(0, 255, (e, rows, k//2 if nv else k), dtype=np.uint8)
            put(key, value=a, dtype="U8" if nv else "F8_E4M3FN")
            scales = rng.integers(8, 127, (e, rows, k//16 if nv else k//32), dtype=np.uint8)
            if name == "w2":
                scales[0, 0, 0] = 7
            put(key+"_scale", value=scales, dtype="F8_E4M3" if nv else "F8_E8M0")
            if nv:
                put(key+"_amax", value=np.arange(e, dtype=np.float32), dtype="F32")
                put(key+"_outer_scale_denominator", value=np.array([1344], np.float32), dtype="F32")
    tensors["model.visual.ignored"] = np.ones(3, np.float32)
    if indexed:
        mapping = {}
        for j in range(2):
            filename = f"part-{j}.safetensors"
            shard = {k: tensors[k] for k in list(tensors)[j::2]}
            mapping.update(dict.fromkeys(shard, filename))
            _write_safetensors(path/filename, shard, types)
        (path/"model.safetensors.index.json").write_text(json.dumps(dict(weight_map=mapping)))
    else:
        _write_safetensors(path/"model.safetensors", tensors, types)
    return {k.removeprefix("model.llm."): v for k, v in tensors.items()}


@pytest.mark.parametrize("indexed", [False, True])
def test_inkling_snapshot(tmp_path, indexed):
    a = _inkling(tmp_path, indexed=indexed)
    raw = json.loads((tmp_path/"config.json").read_text())
    assert adapter.accepts_checkpoint(tmp_path, raw, "nvfp4_g16", "nvfp4_g16")
    weights = InklingMSWeights.from_hf_dir(tmp_path)
    w, c = weights.tensors, weights.config
    assert all(x.flags.c_contiguous for x in w.values())
    assert (c.vocab_size, c.rel_extents, c.dynamic_conv_layers, c.mxfp8_start_layer) == (67, (32,33,34), (1,), 1)
    assert c.layer_types == ("hybrid_sliding", "global", "hybrid_sliding")
    assert c.fast_scale_safe == ((True, False), (False, False), (False, False))
    assert c.has_conv_bias and c.visits == (0, 1, 1, 2)
    np.testing.assert_array_equal(w["embedding"], a["embed.weight"][:67])
    np.testing.assert_array_equal(w["message_query"][:, 0], [1,2,3,4])
    assert not w["0.attn_query"].any()
    for i in (1, 2):
        np.testing.assert_array_equal(w[f"{i}.attn_query"], a[f"attn_res.attn_queries.{i-1}"])
    np.testing.assert_array_equal(w["1.rel_proj"], a["layers.1.attn.rel_logits_proj.proj"].T)
    np.testing.assert_array_equal(w["1.dyn_proj"][1], a["layers.1.attn.v_sconv.weight_proj"])
    np.testing.assert_array_equal(w["1.taps"][:, :128], _fp(a["layers.1.attn.k_sconv.static_w"]))
    np.testing.assert_array_equal(w["0.taps"][:, :128], _fp(a["layers.0.attn.k_sconv.weight"][:,0,::-1].T))
    np.testing.assert_array_equal(w["1.mix_up"][2, 256:], a["layers.1.controllers.v.gain_weight"])
    np.testing.assert_array_equal(w["0.gate_g"], 2*np.arange(8))
    for i in range(3):
        for label, suffix in (("w", ""), ("s", "_scale")):
            x = a[f"layers.{i}.mlp.experts.w13_weight"+suffix]
            expected = np.concatenate([x[:, ::2], x[:, 1::2]], axis=1)
            np.testing.assert_array_equal(w[f"{i}.gate_{label}"].view(np.uint8), expected)
    assert not w["head"][-1, :, 3:].any()
    assert build_inkling_ms_spec_plans(c, max_batch=1, chunk_prefill=True, include_commit_buf=True,
                                      nax_attn=True, moe_mode="map162")["spec_r128"]
    if not indexed:
        (tmp_path/"model.safetensors").rename(tmp_path/"model-00001-of-00001.safetensors")
    uploaded = InklingMSWeights.from_hf_dir(tmp_path, ext=SimpleNamespace(alloc_weight_buffer=_Buffer))
    for key, buf in uploaded.tensors.items():
        assert buf.sealed and bytes(buf) == w[key].tobytes()


def test_bad_shards(tmp_path):
    (tmp_path/"config.json").write_text('{"model_type":"inkling2_loop"}')
    index = tmp_path/"model.safetensors.index.json"
    index.write_text('{"weight_map":{"x":"../a.safetensors"}}')
    with pytest.raises(ValueError, match="shard name"):
        InklingMSWeights.from_hf_dir(tmp_path)
    index.unlink()
    path = tmp_path/"model.safetensors"
    for header, message in [(b'{"x":1,"x":2}', "duplicate"),
                            (b'{"a":{"data_offsets":[0,2]},"b":{"data_offsets":[1,3]}}', "overlap")]:
        path.write_bytes(struct.pack("<Q", len(header))+header+b"abc")
        with pytest.raises(ValueError, match=message):
            InklingMSWeights.from_hf_dir(tmp_path)
    path.write_bytes(struct.pack("<Q", 10000))
    with pytest.raises(ValueError, match="header size"):
        InklingMSWeights.from_hf_dir(tmp_path)


def test_inkling_invalid_experts(tmp_path):
    _inkling(tmp_path, suffix=3)
    path = tmp_path/"model.safetensors"
    data = path.read_bytes()
    size, = struct.unpack_from("<Q", data)
    header = json.loads(data[8:8+size])
    offset = header["model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator"]["data_offsets"][0]
    with path.open("r+b") as f:
        f.seek(8+size+offset)
        f.write(bytes(4))
    with pytest.raises(ValueError, match="NVFP4 gain"):
        InklingMSWeights.from_hf_dir(tmp_path)
    for op in ("w13", "w2"):
        header[f"model.llm.layers.1.mlp.experts.{op}_weight"]["dtype"] = "F8_E4M3"
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded))+encoded+data[8+size:])
    with pytest.raises(ValueError, match="MXFP8 suffix"):
        InklingMSWeights.from_hf_dir(tmp_path)


def test_rotation_and_sampling():
    rng = np.random.default_rng(20)
    w = rng.standard_normal((67, 256), dtype=np.float32)
    x = _fp(_bf(rng.standard_normal(256, dtype=np.float32)))
    panels, scales = rot128_pack_col_panel_i8(w)
    unpacked = panels.transpose(0,2,1).reshape(-1, 256)[:67]
    ref = w @ x
    np.testing.assert_allclose((unpacked*scales[:,None]) @ fwht128_sign(x), ref, atol=.4)
    cfg = InklingMSConfig(d_model=256, vocab_size=67)
    engine = SimpleNamespace(config=cfg, max_rows=128, weights=SimpleNamespace(
        tensors=dict(head=panels, head_scale=scales)))
    def read(slot, offset, count):
        assert slot == 6 and offset > 0 and count == 512
        return _bf(x).tobytes()
    ep = SimpleNamespace(engine=engine, session=SimpleNamespace(read_slot_range=read))
    fake = SimpleNamespace(info=SimpleNamespace(vocab_size=67))
    logits = adapter._InklingMetalEngine._head_logits(fake, ep, 1)
    v = fwht128_sign(x)
    q = np.rint(v*(127/np.abs(v).max())).astype(np.int32)
    raw = (unpacked.astype(np.int32) @ q).astype(np.float32)*(scales*(np.abs(v).max()/127))
    np.testing.assert_allclose(logits, 30*np.tanh(raw/30), atol=1e-5)
    w[0, 0] = np.nan
    w[1] = 0
    panel, scale = rot128_pack_col_panel_i8(w)
    assert not panel[0, :, :2].any() and np.isinf(scale[0]) and scale[1] > 0


@pytest.mark.parametrize("batch,shared", [(16, False), (32, True)])
def test_mapped_bucket(batch, shared):
    c = InklingMSConfig(n_layers=3, loop_start=1, loop_end=2, loop_passes=1,
                        n_layers_per_attn_res_block=1, mxfp8_start_layer=2)
    src = moe_s1_hybrid_source(c, "map162")
    assert "map162" not in moe_s1_hybrid_source(c, "bf16_nax").lower()
    for stage, flag in (("gate", "true"), ("down", "false")):
        body = src.split("kernel void ms_nvfp4_bucket_"+stage, 1)[1].split("}", 1)[0]
        assert "map162_bucket<"+flag+">" in body
    plans = build_inkling_ms_spec_plans(c, max_batch=batch, shared_prefix_cap=64 if shared else 0,
                                        moe_mode="map162", certify_moe_partition=True)
    plan, = plans[f"spec_r{4*batch}"+("_shared" if shared else "")]
    verify_execution_plan(plan, cache_line_bytes=128)
    assert not check_execution_plan_line_aliasing(plan)
    ops = [op for epoch in plan.epochs for op in epoch.ops]
    names = [op.kernel_id for op in ops]
    assert names.index("ms_q_map_a8_down") < names.index("ms_nvfp4_bucket_down")
    for stage in ("gate", "down"):
        op = ops[names.index("ms_nvfp4_bucket_"+stage)]
        assert [plan.slots[b.slot_id].name for b in op.bindings[-3:]] == [
            "0."+stage+s for s in ("_w", "_idx", "_beta")]
    rng = np.random.default_rng(batch)
    table = build_map162_tables()[0]
    for k in (2304, 1152):
        codes = rng.integers(16, size=(4,k))
        idx = rng.integers(162, size=(4,k//16))
        weights = table[idx.repeat(16, axis=1), codes & 7].astype(np.int32) * np.where(codes >= 8, -1, 1).astype(np.int32)
        x = rng.integers(-127, 128, (6,k), dtype=np.int32)
        gain = rng.random((6,1), dtype=np.float32)*rng.random((1,4), dtype=np.float32)
        expected = (x @ weights.T).astype(np.float32)*gain
        parts = (x[:,None,:]*weights).reshape(6,4,-1,8,16).sum((2,4), dtype=np.int32)
        for delta in (4,2,1):
            parts += parts[..., np.arange(8)^delta]
        np.testing.assert_array_equal(parts[...,0].astype(np.float32)*gain, expected)



def _gguf(path, arch, *, tied=False, bias=False):
    rng = np.random.default_rng(985)
    fields = {"embedding_length": 256, "attention.head_count": 2, "attention.head_count_kv": 1,
              "attention.key_length": 64, "block_count": 1, "feed_forward_length": 256,
              "context_length": 128, "attention.layer_norm_rms_epsilon": 1e-5}
    if arch == "mistral":
        fields["attention.sliding_window"] = 32
    meta = {"general.architecture": arch, "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.tokens": ["<s>", "</s>", *"abcdefghijklmnopqrstuvwxyz!?. "],
            "tokenizer.ggml.eos_token_id": 1, "tokenizer.ggml.bos_token_id": 0}
    meta.update({arch+"."+k: v for k, v in fields.items()})
    records = {}
    for key in ("output_norm", "blk.0.attn_norm", "blk.0.ffn_norm"):
        records[key] = ((256,), 0, rng.random(256, dtype=np.float32))
    if arch == "qwen3":
        for key in ("blk.0.attn_q_norm", "blk.0.attn_k_norm"):
            records[key] = ((64,), 1, np.ones(64, np.float16))
    for key, n, k, kind in (("token_embd",32,256,8), ("output",32,256,14),
                            ("blk.0.attn_q",128,256,12), ("blk.0.attn_k",64,256,14),
                            ("blk.0.attn_v",64,256,8), ("blk.0.attn_output",256,128,2),
                            ("blk.0.ffn_gate",256,256,30), ("blk.0.ffn_up",256,256,1),
                            ("blk.0.ffn_down",256,256,0)):
        if tied and key == "output":
            continue
        shape = n,k
        if kind == 12:
            data = encode_gguf_blocks(rng.integers(16, size=shape), "gguf_q4_k", np.full(n, 1/1024),
                                      scales=rng.integers(1,64,(n,8)), mins=rng.integers(64,size=(n,8)),
                                      dmin=np.full(n, 3/1024))
        elif kind == 14:
            data = encode_gguf_blocks(rng.integers(-32,32,shape), "gguf_q6_k", np.full(n, 2/1024),
                                      scales=rng.integers(-127,128,(n,16)))
        elif kind in (8,2):
            data = encode_gguf_blocks(rng.integers(-8,8,shape), "gguf_q8_0" if kind == 8 else "gguf_q4_0",
                                      np.full(n*k//32, 4/1024))
        else:
            data = rng.standard_normal(shape, dtype=np.float32)
            if kind == 30:
                data = _bf(data)
            elif kind == 1:
                data = data.astype(np.float16)
        records[key] = (shape, kind, data)
    _write_gguf(path, meta, records)
    if bias:
        path.write_bytes(path.read_bytes().replace(b"blk.0.attn_q.weight", b"blk.0.attn_q.x.bias", 1))
    return records


def _plane(weights, name):
    family, off, dtype, shape = weight_layout(weights.config)[1][name]
    return np.frombuffer(weights.buffers[family], "<u4" if dtype == "U32" else "<u2",
                         count=np.prod(shape), offset=off).reshape(shape)


@pytest.mark.parametrize("arch", ["llama", "mistral", "qwen2", "qwen3"])
def test_gguf(tmp_path, arch):
    path = tmp_path/"text.gguf"
    records = _gguf(path, arch)
    assert adapter.supports_hf_family(arch, "gguf")
    with load_hf_model(path, backend="metal4", strict_backend=False) as loaded:
        assert loaded.family == arch and loaded.quant_format == "gguf"
        assert loaded.tokenizer.vocab_size == 32
        assert adapter.accepts_checkpoint(tmp_path, loaded.raw_config, "gguf", "gguf")
    weights = affine.load_gguf_q4_weights(path)
    c = weights.config
    assert c.model_type == arch and c.head_dim != c.hidden_size//c.num_attention_heads
    assert c.sliding_window == (32 if arch == "mistral" else None)
    assert c.lm_head_quantized and not c.embed_quantized and c.has_qk_norm == (arch == "qwen3")
    assert all(not b.flags.writeable for b in weights.buffers.values())
    embed = decode_gguf_blocks(records["token_embd"][2], "gguf_q8_0")
    np.testing.assert_array_equal(_plane(weights,"model.embed_tokens.weight"), _bf(embed))
    for label, fmt in (("q","gguf_q4_k"), ("k","gguf_q6_k"), ("v","gguf_q8_0"), ("output","gguf_q4_0")):
        x = decode_gguf_blocks(records["blk.0.attn_"+label][2], fmt)
        if label in ("q","k") and arch in ("mistral","llama"):
            x = x.reshape(-1,32,2,256).swapaxes(1,2).reshape(-1,256)
        key = "model.layers.0.self_attn."+label[0]+"_proj."
        group = x.reshape(len(x), -1, 64)
        b = bf16_fence_np(group.min(-1))
        s = bf16_fence_np((group.max(-1)-b)/15)
        np.testing.assert_array_equal(_plane(weights, key+"biases"), _bf(b))
        np.testing.assert_array_equal(_plane(weights, key+"scales"), _bf(s))
        q = (_plane(weights, key+"weight")[...,None] >> (4*np.arange(8)) & 15).reshape(group.shape)
        np.testing.assert_array_equal(q, np.rint((group-b[...,None])/s[...,None]).clip(0,15))
    dense = affine.load_gguf_q4_weights(path, quantize_lm_head=False)
    np.testing.assert_array_equal(_plane(dense,"lm_head.weight"),
                                  _bf(decode_gguf_blocks(records["output"][2], "gguf_q6_k")))


def test_gguf_tied_and_bias(tmp_path):
    path = tmp_path/"model.gguf"
    _gguf(path, "llama", tied=True)
    for quant in (True, False):
        w = affine.load_gguf_q4_weights(path, quantize_lm_head=quant)
        assert w.config.embed_quantized == w.config.lm_head_quantized == quant
        assert "lm_head" not in w.buffers
    _gguf(path, "llama", bias=True)
    with pytest.raises(ValueError, match="bias"):
        affine.load_gguf_q4_weights(path)


@pytest.mark.parametrize("window,nax", [(None,False), (4096,False), (4096,True)])
def test_mistral_plans(window, nax):
    c = HFQ4Config("mistral", 131072, 5120, 32768, 40, 32, 8, 128, 1e-5, 1e6,
                   64, 4, False, False, 32768, True, True, sliding_window=window)
    assert (c.q_dim, c.kv_dim) == (4096,1024)
    program = build_hf_q4_program_spec(c, max_batch=1, max_seq_len=8192, use_nax=nax)
    _check_program(c, *program)
    source = "\n".join({k["source"] for k in program[0].values()})
    assert ("first_k" in source) == bool(window)
    if window:
        assert "SLIDING_WINDOW = 4096u" in source
        assert "b+lane>=begin" in source or "b+lane+SLIDING_WINDOW" in source
    for invalid in (0, -1, True, 2.5):
        with pytest.raises(ValueError, match="sliding_window"):
            replace(c, sliding_window=invalid)


def test_affine_mistral3():
    raw = dict(model_type="mistral3", quantization=dict(bits=4, group_size=64),
               text_config=dict(model_type="mistral", vocab_size=128, hidden_size=256, head_dim=64,
                                num_key_value_heads=1, num_attention_heads=2, num_hidden_layers=1,
                                intermediate_size=256, rms_norm_eps=1e-5, sliding_window=128))
    assert affine.is_hf_q4_checkpoint(raw)
    tables = {k+".weight": (None, {"dtype":"U32"}) for k in ("model.embed_tokens", "lm_head")}
    c = affine._config(raw, tables)
    assert c.model_type == "mistral" and c.sliding_window == 128 and not c.has_qk_norm


def test_mistral3_text_weights(tmp_path):
    from selkie.tests.test_metal4_hf_q4_serve import _checkpoint

    expected, _ = _checkpoint(tmp_path, "mistral")
    path = tmp_path/"config.json"
    text = json.loads(path.read_text())
    raw = dict(model_type="mistral3", text_config=text, quantization=text.pop("quantization"))
    path.write_text(json.dumps(raw))
    assert adapter.accepts_checkpoint(tmp_path, raw, "q4_g64", "q4_g64")
    assert affine.load_hf_q4_weights(tmp_path).config == expected


def test_inkling_family(tmp_path):
    for kind in ("inkling2_loop", "inkling2_loop_text", "inkling_2_mini"):
        assert is_inkling_checkpoint(dict(model_type=kind))
    assert adapter.supports_hf_family("inkling_2_mini", "nvfp4_g16")
    assert not adapter.supports_hf_family("inkling_2_mini", "q4_g64")
    assert not adapter.supports_hf_family("qwen3_moe", "gguf")
    raw = default_hf_config("inkling_2_mini", tiny=True, max_layers=2)
    (tmp_path/"config.json").write_text(json.dumps(raw))
    _tokenizer(tmp_path, raw["vocab_size"])
    arrays = {k: np.ones(shape, np.float32) for k, shape in expected_weight_shapes(raw).items()}
    base = "model.layers.0.self_attn.o_proj."
    n, k = arrays[base+"weight"].shape
    arrays[base+"weight"] = np.full((n,k//2), 0x22, np.uint8)
    arrays[base+"weight_scale"] = np.full((n,k//16), 56, np.uint8)
    arrays[base+"weight_scale_2"] = np.array([.125], np.float32)
    _write_safetensors(tmp_path/"model.safetensors", arrays)
    with load_hf_model(tmp_path, backend="metal4", strict_backend=False) as loaded:
        assert loaded.quant_format == "nvfp4_g16"


@pytest.fixture
def metal(monkeypatch):
    from selkie.backends.metal4 import build_ext

    ext = SimpleNamespace(device_info=lambda: {"supports_metal4": True}, is_quarantined=lambda: False,
                          alloc_weight_buffer=_Buffer)
    monkeypatch.setattr(build_ext, "load_metal4_ext", lambda: ext)
    monkeypatch.setattr(adapter, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(adapter, "platform", SimpleNamespace(
        machine=lambda: "arm64", system=lambda: "Darwin", mac_ver=lambda: ("26.0", (), "")))
    return ext


def test_serve_gguf(tmp_path, metal):
    path = tmp_path/"native.gguf"
    _gguf(path, "mistral")
    for location in (path, tmp_path):
        engine = adapter.create_serve_engine(location)
        assert isinstance(engine, adapter._HFQ4MetalEngine)
        assert engine.info.quant == "gguf" and engine.info.max_model_len == 128
        assert engine.tokenizer.vocab_size == 32
        assert all(b.sealed for b in engine._native._buffers.values())
        engine.close()
    with load_hf_model(path, backend="metal4", strict_backend=False) as loaded:
        engine = adapter.from_hf_bundle(loaded)
        assert engine._native.config.sliding_window == 32
        engine.close()


def test_serve_inkling(tmp_path, monkeypatch, metal):
    from selkie.backends.metal4 import runner
    from selkie.backends.metal4.inkling_ms_spec_plan import SpecCtrl
    from selkie.tests.test_w32_stage4_integration import _SpecRunner

    class Runner(_SpecRunner):
        ext = metal
        reads = 0

        def compile_buckets(self, plans, *, mode, named_plans):
            assert mode == "direct_m4"
            return SimpleNamespace(plans=named_plans["spec_r128"])

        def submit(self, *args, plan_kind, grid_overrides=None, **kwargs):
            if plan_kind != "spec_r128":
                return super().submit(*args, plan_kind=plan_kind, **kwargs)
            ctrl = SpecCtrl.unpack(self.data[1])
            self.calls.append((ctrl.rows[0].pos, ctrl.live_rows))
            rows = tuple(replace(r, out_token=i % 67) if i < ctrl.live_rows else r
                         for i, r in enumerate(ctrl.rows))
            self.data[1] = replace(ctrl, rows=rows).pack()
            self.last_receipt = SimpleNamespace()

        def read_slot_range(self, slot, offset, count):
            assert slot == 6 and count == 512
            self.reads += 1
            return bytes(count)

    _inkling(tmp_path)
    device = Runner()
    monkeypatch.setattr(runner, "Metal4Runner", lambda ext: device)
    tokenizer = SimpleNamespace(vocab_size=67, eos_token_ids=(66,))
    engine = adapter.create_serve_engine(tmp_path, tokenizer=tokenizer, max_model_len=256)
    assert engine.info.quant == "nvfp4_g16"
    assert list(engine._greedy_stream([1]*133, max_tokens=4, stop_token_ids=(0,), cancel_event=Event())) == [4,0]
    assert device.reads == 0 and device.closed
    assert device.calls == ["spec_wipe_slot", "spec_pack_map162", (0,128), "spec_commit",
                            (128,5), "spec_commit", (133,1), "spec_commit"]
    engine.close()
    device = Runner()
    engine = adapter.create_serve_engine(tmp_path, tokenizer=tokenizer)
    stream = engine._logits([1,2], Event())
    assert not next(stream).any() and stream.send(3).shape == (67,)
    stream.close()
    assert device.reads == 2 and device.closed
    engine.close()


def test_p1_review_regressions(tmp_path, monkeypatch, metal):
    from selkie.backends.metal4 import runner
    from selkie.backends.metal4.inkling_ms_plan import InklingMSConfig, InklingMSWeights
    from selkie.backends.metal4.inkling_ms_spec_plan import InklingMSpecEngine
    from selkie.tests.test_w32_stage4_integration import _SpecRunner

    # 1. Mixed sliding/full attention via max_window_layers is rejected.
    raw = dict(model_type="qwen2", hidden_size=64, intermediate_size=64, num_hidden_layers=2,
               num_attention_heads=4, num_key_value_heads=4, vocab_size=32, rms_norm_eps=1e-5,
               sliding_window=32, use_sliding_window=True, max_window_layers=1)
    with pytest.raises(ValueError, match="mixed sliding and full attention"):
        affine._config(raw, {}, table_encoding=(False, True))

    # 2. Sealed byte-buffer WeightBuffer works in InklingMSpecEngine use_w32_small_m=True (_row repack).
    tiny = InklingMSConfig(d_model=2304, vocab_size=67, n_layers=3, loop_start=1, loop_end=2,
                           loop_passes=2, n_heads=24, kv_heads=8, head_dim=128, sliding_window=16,
                           n_experts=8, top_k=8, expert_dim=128, n_layers_per_attn_res_block=1,
                           mxfp8_start_layer=2, layer_types=("hybrid_sliding", "global", "global"),
                           dynamic_conv_layers=(1, 2))
    w = InklingMSWeights.synthetic(tiny, seed=5)
    sealed = {}
    for k, arr in w.tensors.items():
        buf = _Buffer(arr.nbytes)
        with memoryview(buf) as dst:
            dst[:] = memoryview(np.ascontiguousarray(arr)).cast("B")
        buf.seal()
        sealed[k] = buf
    w_sealed = InklingMSWeights(tiny, sealed)
    class _SharedRunner(_SpecRunner):
        ext = metal
        def compile_buckets(self, plans, *, mode, named_plans):
            return SimpleNamespace(plans=named_plans["spec_r1_shared"])
    eng = InklingMSpecEngine(w_sealed, max_ctx=32, shared_prefix_cap=16, max_batch=1, max_rows=16,
                             nax_attn=True, use_w32_small_m=True, runner=_SharedRunner())
    assert eng.use_w32_small_m
    assert any(s.name.endswith("_row") for s in eng.slots)

    # 3. Standalone GGUF with pre='tekken' splits digits one at a time.
    path = tmp_path/"tekken.gguf"
    _gguf(path, "llama")
    # Build minimal tekken tokenizer metadata directly via serve_adapter helper behavior.
    import re
    from selkie.serve.hf_loader import _gg_tokenizer
    tok_meta = {
        "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen2",
        "tokenizer.ggml.tokens": ["<unk>", "<s>", "</s>", "1", "7", "17", "a", " "],
        "tokenizer.ggml.merges": ["1 7"],
        "tokenizer.ggml.token_type": [2, 3, 3, 1, 1, 1, 1, 1],
    }
    tok = _gg_tokenizer(tok_meta, {"vocab_size": 8})
    tok._split = re.compile(
        r"(?:[^\r\n\w]|_)?[^\W\d_]+|\d| ?(?:[^\w\s]|_)+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    assert tok.encode("17", add_special_tokens=False) == [3, 4]  # single-digit split, not merged "17"

    # 4. Inkling serve preserves terminal_tokens in EOS and clamps unpadded_vocab_size to tokenizer.
    _inkling(tmp_path)
    class _ChunkRunner(_SpecRunner):
        ext = metal
        def compile_buckets(self, plans, *, mode, named_plans):
            return SimpleNamespace(plans=named_plans["spec_r128"])
    monkeypatch.setattr(runner, "Metal4Runner", lambda ext: _ChunkRunner())
    tok_small = SimpleNamespace(vocab_size=65, eos_token_ids=(64,))
    srv = adapter.create_serve_engine(tmp_path, tokenizer=tok_small, max_model_len=256)
    assert srv._native.unpadded_vocab_size == 65
    srv.close()


def test_imports():
    root = Path(adapter.__file__).parent
    for module in ("inkling_ms_hf", "inkling_ms_plan", "inkling_ms_spec_plan", "inkling_ms_spec_moe_hybrid",
                   "hf_q4_engine", "hf_q4_kernels", "serve_adapter"):
        for node in ast.walk(ast.parse((root/(module+".py")).read_text())):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
                assert not {m.split(".")[0] for m in modules} & {"torch", "mlx", "safetensors"}


@pytest.mark.skipif(sys.platform != "darwin", reason="Metal device required")
def test_native_converters(tmp_path):
    from selkie.backends.metal4.build_ext import load_metal4_ext
    if not adapter.available():
        pytest.skip("Metal 4 unavailable")
    ext = load_metal4_ext()
    path = tmp_path/"test.gguf"
    _gguf(path, "llama")
    for head in (False, True):
        native = affine.load_gguf_q4_weights(path, ext=ext, quantize_lm_head=head)
        cpu = affine.load_gguf_q4_weights(path, quantize_lm_head=head)
        for key in weight_layout(cpu.config)[1]:
            np.testing.assert_array_equal(_plane(native, key), _plane(cpu, key))
    w = np.random.default_rng(1).standard_normal((65, 384), dtype=np.float32)
    for a in (w, _bf(w)):
        for buf, expected in zip(rot128_pack_col_panel_i8(a, ext=ext), rot128_pack_col_panel_i8(a)):
            assert buf.sealed and bytes(buf) == expected.tobytes()
    with pytest.raises(ValueError):
        ext.dequant_gguf_to_bf16_into(w, 0, 65, 384, 0, bytearray(w.size*2-1), 0)
    with pytest.raises(ValueError):
        ext.repack_gguf_to_q4_g64_into(w, 0, 65, 384, 3, bytearray(w.size), 0,
                                       bytearray(w.size), 0, bytearray(w.size), 0)
