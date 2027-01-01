"""CUDA breadth contracts, offline arithmetic and optional live parity."""
from contextlib import ExitStack, closing
import ctypes as ct
import importlib.util
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from threading import RLock
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.cuda_cute import (
    core_ir_shadow, cuda_driver, cuda_libs, graph_runner, numcheck, nvcc_probe,
    pure_batch, pure_deepseek_v2 as lite, pure_gguf as gg, pure_gpt_oss as oss,
    pure_serve_engine as native, serve_adapter as cuda,
)
from selkie.backends.cuda_cute.nvcc_probe import cuda_available
from selkie.core_ir import run_graph
from selkie.frontend import default_hf_config, expected_weight_shapes, lower_hf_config_to_coreir
from selkie.pack import pack_q4_g64
from selkie.serve import load_hf_model
from selkie.tests.test_v050_track5a_breadth_ux import _write_gguf
from selkie.tests.test_wave61c_hf_coreir import _feeds
from selkie.tests.test_wave61d_unified_serve import _checkpoint, _tokenizer, _write_safetensors
from selkie.weight_bundle import (
    PackedPlanes, QuantSchemeSpec, decode_gguf_blocks, decode_packed, encode_gguf_blocks,
)

gpu = pytest.mark.skipif(not cuda_available(), reason="requires live CUDA device and toolkit")
FORMATS = {"gguf_q4_k": 12, "gguf_q6_k": 14, "gguf_q8_0": 8, "gguf_q4_0": 2}


def test_mxfp4_all_exponents_and_nibbles():
    exp = np.arange(255, dtype=np.uint8)[:, None]
    u = np.full((255, 1, 16), 0x22, np.uint8)
    values = oss.numpy_mxfp4_dequant(u, exp)
    assert values[0, 0] == 2.**-127
    np.testing.assert_array_equal(values[:, 0], np.ldexp(np.ones(255, np.float32), np.arange(-127, 128, dtype=np.int32)))
    u = np.tile(np.arange(0x10, 256, 0x22, dtype=np.uint8), 2).reshape(1, 1, 16)
    assert np.signbit(oss.numpy_mxfp4_dequant(u, np.array([[127]]))[0, 8])
    with pytest.raises(ValueError):
        oss.numpy_mxfp4_dequant(u, np.array([[255]]))


@pytest.mark.parametrize("rows", [1, 7, 64])
def test_mxfp4_products(rows):
    rng = np.random.default_rng(3)
    blocks = rng.integers(256, size=(5, 3, 16), dtype=np.uint8)
    scales = rng.integers(118, 128, (5, 3), dtype=np.uint8)
    x = rng.standard_normal((rows, 96), dtype=np.float32)
    scheme = QuantSchemeSpec("mxfp4_g32", 4, 32, scale_dtype="e8m0", packing_order="lsb")
    expected = decode_packed(scheme, PackedPlanes(blocks.reshape(5, -1), scales))
    actual = oss.numpy_mxfp4_dequant(blocks, scales)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(x @ actual.T, x @ expected.T)


def test_clamps_and_router_ties():
    gate = np.array([-12., 9., 1., 1.])
    up = np.array([9., -15., -1., 0.])
    g = np.array([-12., 7., 1., 1.])
    expected = g/(1+np.exp(-1.702*g))*[8, -6, 0, 1]
    np.testing.assert_allclose(oss.numpy_clamped_swiglu(gate, up), expected, atol=0)
    ids, p = oss.numpy_router(np.ones((1, 2)), np.ones((5, 2)), np.array([0., 1., 1., 4., 1.]), 3)
    np.testing.assert_array_equal(ids, [[3, 1, 2]])
    np.testing.assert_allclose(p, oss.softmax(np.array([[4., 1., 1.]])), rtol=1e-6)
    assert p.dtype == np.float32


def test_yarn_windows_sinks_and_chunk_offset():
    c = pure_batch.layout(dict(model_type="gpt_oss", num_hidden_layers=24, num_local_experts=32), "mxfp4_g32")
    assert c.windows == (128, 0)*12 and c.amp == pytest.approx(1+.1*math.log(32))
    x = np.arange(64, dtype=np.float32).reshape(1, 1, 64)
    np.testing.assert_allclose(oss.numpy_rope(x, c.params), c.amp*x)
    q = np.zeros((132, 2, 64), np.float32)
    v = np.ones((132, 1, 64), np.float32)
    sinks = np.log([1., 2.])
    result = oss.numpy_attention(q, v, v, sinks, 128)
    np.testing.assert_allclose(result[-1, :, 0], [128/129, 128/130])
    np.testing.assert_allclose(result[:1, :, 0], [[.5, 1/3]])
    np.testing.assert_allclose(oss.numpy_attention(q[64:], v, v, sinks, 128, 64), result[64:])
    counts = oss.byte_counts(c, 201088, 2, [127, 255])
    assert counts["kv_bytes"] == 4*8*64*12*(128+128+128+256)
    assert counts["active_bytes_per_step"] < counts["total_weight_bytes"]


@pytest.mark.parametrize("family,options", [
    ("gpt_oss", {}), ("gpt_oss", {"mxfp4": False, "layer_types": ["full_attention"]*3}),
    ("deepseek_v2", {}), ("deepseek_v2", dict(q_lora_rank=6, attention_bias=True, n_group=3, topk_group=2,
      topk_method="group_limited_greedy", norm_topk_prob=True, routed_scaling_factor=2.5)),
    ("deepseek_v2", dict(num_experts_per_tok=1, norm_topk_prob=True, routed_scaling_factor=2.5)),
])
def test_multilayer_coreir(family, options):
    p = dict(default_hf_config(family, tiny=True, max_layers=3), **options)
    graph = lower_hf_config_to_coreir(p, seq=7, mla_absorb=False).expand()
    w, ids = _feeds(graph), np.arange(7)
    ref = run_graph(graph, dict(w, tokens=ids[None])).outputs[0][0]
    x = w["embed_tokens.weight"][ids]
    if family == "deepseek_v2":
        a = {k.split("self_attn.")[1]: v for k, v in w.items() if k.startswith("layers.0.self_attn.")}
        full, cache = lite.numpy_mla(x, a, p)
        assert cache.shape == (7, p["kv_lora_rank"]+p["qk_rope_head_dim"])
        suffix, _ = lite.numpy_mla(x[3:], a, p, cache[:3])
        np.testing.assert_allclose(suffix, full[3:], atol=1e-12)
    fn = oss.numpy_gpt_oss_layer if family == "gpt_oss" else lite.numpy_deepseek_v2_layer
    for i in range(3):
        x = fn(x, w, p, i)
    out = oss.norm(x, w["norm.weight"], p["rms_norm_eps"]) @ w["lm_head.weight"].T
    np.testing.assert_allclose(out, ref, atol=2e-6, rtol=1e-6)


def _blocks(fmt, rows=8):
    rng = np.random.default_rng(50)
    lo, hi = {"gguf_q4_0": (-8, 8), "gguf_q4_k": (0, 16),
              "gguf_q8_0": (-128, 128), "gguf_q6_k": (-32, 32)}[fmt]
    q = rng.integers(lo, hi, (rows, 256))
    fields = {}
    if fmt == "gguf_q4_k":
        fields.update(scales=rng.integers(64, size=(rows, 8)), mins=rng.integers(64, size=(rows, 8)),
                      dmin=np.full(rows, 2.**-13))
    if fmt == "gguf_q6_k":
        fields.update(scales=rng.integers(-128, 128, (rows, 16)))
    return encode_gguf_blocks(q, fmt, np.full(rows if fmt.endswith("_k") else rows*8, 2.**-16), **fields)


def _mistral(path, fmt, *, arch="mistral", window=3, tied=True):
    meta = {"general.architecture": "mistral", "mistral.block_count": 1,
            "mistral.attention.head_count": 4, "mistral.embedding_length": 256,
            "mistral.feed_forward_length": 256,
            "mistral.context_length": 64, "tokenizer.ggml.tokens": list("abcd")}
    if window is not None:
        meta["mistral.attention.sliding_window"] = window
    meta = {k.replace("mistral.", arch+"."): v for k, v in meta.items()}
    meta["general.architecture"] = arch
    records = {"token_embd": ((4, 256), 0, np.random.default_rng(44).normal(0, .02, (4, 256)).astype("<f4"))}
    if not tied:
        records["output"] = ((4, 256), FORMATS[fmt], _blocks(fmt, 4))
    for key in ("output_norm", "blk.0.attn_norm", "blk.0.ffn_norm"):
        records[key] = ((256,), 0, np.ones(256, "<f4"))
    for key in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
        records["blk.0."+key] = ((256, 256), FORMATS[fmt], _blocks(fmt, 256))
    return _write_gguf(path/"mistral.gguf", meta, records)


def _lite_gguf(path):
    fields = {"embedding_length": 16, "feed_forward_length": 24, "block_count": 1, "context_length": 64,
              "attention.head_count": 2, "attention.key_length": 12, "attention.value_length": 3,
              "attention.kv_lora_rank": 5, "rope.dimension_count": 8, "leading_dense_block_count": 0,
              "expert_count": 6, "expert_used_count": 2, "expert_shared_count": 2, "expert_feed_forward_length": 6}
    meta = {"general.architecture": "deepseek2", "tokenizer.ggml.tokens": list("abcd"),
            **{"deepseek2."+k: v for k, v in fields.items()}}
    shapes = dict(token_embd=(4, 16), output_norm=(16,), **{"blk.0."+k: v for k, v in dict(
        attn_norm=(16,), ffn_norm=(16,), attn_q=(24, 16), attn_kv_a_mqa=(13, 16), attn_kv_a_norm=(5,),
        attn_kv_b=(14, 5), attn_output=(16, 6), ffn_gate_inp=(6, 16), ffn_gate_exps=(6, 6, 16),
        ffn_up_exps=(6, 6, 16), ffn_down_exps=(6, 16, 6), ffn_gate_shexp=(12, 16),
        ffn_up_shexp=(12, 16), ffn_down_shexp=(16, 12)).items()})
    rng = np.random.default_rng(33)
    return _write_gguf(path/"lite.gguf", meta, {k: (s, 0, rng.normal(float("norm" in k), .05, s).astype("<f4"))
                                                for k, s in shapes.items()})


@pytest.mark.parametrize("fmt", FORMATS)
def test_gguf_oracle_and_metadata(tmp_path, fmt):
    raw = _blocks(fmt)
    x = decode_gguf_blocks(raw, fmt)
    order = [0, 2, 4, 6, 1, 3, 5, 7]
    np.testing.assert_array_equal(gg.rotary_halves(np.arange(8), 8), order)
    codes, pairs = gg.gguf_to_q4_g64_numpy(raw, fmt, 8)
    q, s, b = pack_q4_g64(x[order])
    np.testing.assert_array_equal(codes, q.reshape(2, 4, 32).transpose(0, 2, 1))
    np.testing.assert_array_equal(pairs, np.stack([s, b], -1).view("u4").reshape(2, 4, 4).transpose(0, 2, 1))
    with load_hf_model(_mistral(tmp_path, fmt), "cuda_cute", strict_backend=False) as loaded:
        assert loaded.family == "mistral" and loaded.source_format == "gguf"
        assert loaded.hf_config.params["sliding_window"] == 3
        assert loaded.hf_config.params["tie_word_embeddings"]
        assert loaded._sources["layers.0.self_attn.q_proj.weight"].name == "blk.0.attn_q.weight"
        w = loaded.bind_weights()
        assert w["lm_head.weight"] is w["embed_tokens.weight"]
        np.testing.assert_array_equal(w["layers.0.self_attn.q_proj.weight"],
                                      gg.rotary_halves(decode_gguf_blocks(_blocks(fmt, 256), fmt), 64))


def test_mistral_window():
    p = default_hf_config("mistral", tiny=True)
    assert cuda._layout(dict(p, sliding_window=None)).sliding_window == 0
    assert cuda._layout(dict(p, sliding_window=4096)).sliding_window == 4096
    assert "#define SELKIE_WINDOW 4096" in native._source(8, False, window=4096)
    q = np.zeros((6, 1, 2))
    v = np.arange(6)[:, None, None]
    np.testing.assert_allclose(oss.numpy_attention(q, q, v, window=3).ravel(), [0, .5, 1, 2, 3, 4])


def test_capability_matrix():
    dense = {"f32", "fp16", "bf16"}
    matrix = {family: dense | {"awq_g128", "gguf"} for family in ("llama", "mistral", "qwen2", "qwen3")}
    matrix.update(qwen3_moe={"ct_sym_g128", "gptq_sym"}, gpt_oss=dense | {"mxfp4_g32"},
                  deepseek_v3=dense | {"gguf"}, mamba2=set())
    for family, formats in matrix.items():
        for fmt in set.union(*matrix.values()) | {"q4_g64"}:
            assert bool(cuda.supports_hf_family(family, fmt)) == (fmt in formats)
        assert bool(cuda.supports_runtime_quant(family, "q4_g64")) == (family not in ("gpt_oss", "qwen3_moe", "mamba2"))
    with pytest.raises(ValueError, match="softmax"):
        cuda.validate_checkpoint(dict(model_type="deepseek_v3"), (), "bf16", "bf16")
    with pytest.raises(ValueError):
        cuda.validate_checkpoint(dict(model_type="gpt_oss"), (), "f32", "q4_g64")


def _model(path, family):
    if family == "lite_gguf":
        return _lite_gguf(path)
    if family == "gguf":
        return _mistral(path, "gguf_q4_k")
    if family not in ("deepseek_v2", "dense_oss"):
        _checkpoint(path, family)
        return path
    p = default_hf_config("gpt_oss" if family == "dense_oss" else family, tiny=True, max_layers=3)
    if family == "dense_oss":
        p.update(mxfp4=False)
    _tokenizer(path, p["vocab_size"])
    (path/"config.json").write_text(json.dumps(p))
    rng = np.random.default_rng(33)
    arrays = {k: rng.normal(float("norm" in k), .07, shape).astype("f4")
              for k, shape in expected_weight_shapes(p).items()}
    _write_safetensors(path/"model.safetensors", arrays)
    return path


class _TraceDriver:
    """Check address ownership, kernel symbols and graph scheduling without a CUDA context."""
    compute_major, compute_minor = 8, 9
    blas = None
    stream = None

    def __init__(self, stack):
        self.stack, self.lock = stack, RLock()
        self.address, self.buffers, self.calls, self.wipes = 4096, [], [], []
        self.lib = self
        self.functions = {}

    def _module(self, source, names):
        for name in names:
            assert "void "+name+"(" in source
        return dict.fromkeys(names)

    def alloc(self, size, owner):
        self.address += size+256
        return self.address-size

    def pinned(self, size, owner):
        self.buffers.append(ct.create_string_buffer(size))
        return ct.addressof(self.buffers[-1])

    def upload(self, a):
        assert a.flags.c_contiguous
        return self.alloc(a.nbytes, self.stack)

    def launch(self, name, blocks, threads, pointers, dims=()):
        assert name in self.functions and blocks > 0
        self.calls.append((name, pointers, dims))

    def launch_grid(self, name, grid, block, pointers, dims, **kwargs):
        self.launch(name, grid[0], block[0], pointers, dims)

    def capture(self, record, owner):
        record()
        return 1

    def wipe(self, ptr, size):
        self.wipes.append((ptr, size))

    def read(self, dst, src, size):
        ct.memset(dst, 0, size)

    def noop(self, *args):
        return 0

    def prepare(self, cfg, bf16):
        self.bf16 = bf16

    sync = bind = write = replay = cuMemcpyHtoD_v2 = cuMemsetD32Async = noop


@pytest.mark.parametrize("arch", ["llama", "mistral"])
def test_full_context_gguf_and_large_head_chunks(tmp_path, monkeypatch, arch):
    from selkie.serve.hf_loader import gguf_metadata_to_hf_config

    path = _mistral(tmp_path, "gguf_q6_k", arch=arch, window=None, tied=False)
    monkeypatch.setattr(native, "Driver", _TraceDriver)
    with closing(cuda.create_serve_engine(path)) as engine:
        assert engine._decoder.windows == (0,)
        assert engine._weights["lm_head.weight"] != engine._weights["model.embed_tokens.weight"]
        assert engine.info.vocab_size == 4

    shape = (131072, 5120)
    fields = {"block_count": 40, "embedding_length": 5120, "attention.head_count": 40,
              "attention.head_count_kv": 8, "feed_forward_length": 32768, "attention.key_length": 128}
    meta = {"general.architecture": arch, **{arch+"."+k: v for k, v in fields.items()}}
    inventory = {f"blk.{i}.attn_q.weight": (5120, 5120) for i in range(40)}
    inventory.update({"token_embd.weight": shape, "output.weight": shape})
    raw = gguf_metadata_to_hf_config(meta, inventory)
    cfg = pure_batch.layout(dict(raw, sliding_window=None), "q4_g64")
    assert cfg.windows == (0,)*40
    d, weights = _TraceDriver(None), {}
    for key, fmt, block in (("model.embed_tokens.weight", "gguf_q4_k", 144),
                            ("lm_head.weight", "gguf_q6_k", 210)):
        assert cfg.shapes[key] == shape
        # Simulate just the physical row geometry without allocating the checkpoint.
        codes = np.broadcast_to(np.uint8(0), (shape[0], shape[1]//256*block))
        chunks = []

        def upload(chunk, codec, dst, pairs, k, dim):
            assert codec == fmt and pairs is None and not dim
            assert chunk.nbytes <= 32 << 20 and len(chunk)*k*4 <= 32 << 20
            assert dst == weights[key]+2*k*sum(chunks)
            chunks.append(len(chunk))

        staging = SimpleNamespace(size=32 << 20, upload=upload)
        gg._matrix(d, weights, key, codes, fmt, shape, 1, 0, True, True, 0, staging)
        assert sum(chunks) == shape[0] and len(chunks) > 1


def test_shard_reuse_and_strided_mxfp4(tmp_path, monkeypatch):
    path = _model(tmp_path, "gpt_oss")
    read, mappings = gg._planes, []

    def planes(files, roles, expert):
        p = read(files, roles, expert)
        mappings.extend(files.values())
        if p.scales is not None:
            return PackedPlanes(p.codes[..., ::-1], p.scales[..., ::-1])
        return p

    monkeypatch.setattr(gg, "_planes", planes)
    monkeypatch.setattr(native, "Driver", _TraceDriver)
    with closing(cuda.create_serve_engine(path)):
        assert len(mappings) > 1 and all(mm is mappings[0] and mm.closed for mm in mappings)


@pytest.mark.parametrize("batch,splits", [(1, 32), (4, 8), (16, 2), (64, 1)])
def test_split_policy_and_short_windows(batch, splits):
    cfg = pure_batch.layout(dict(model_type="gpt_oss", num_hidden_layers=2), "mxfp4_g32")
    with ExitStack() as stack:
        d = _TraceDriver(stack)
        d.functions = dict.fromkeys(oss.KERNELS)
        for overrides in ({2: 7}, {batch: 5}):
            with closing(oss.BatchEpisode(d, cfg, {}, 4096, 1, 16, batch, attn_splits_override=overrides)) as ep:
                assert ep.splits == overrides.get(batch, splits)
                for window in (0, 128, 256, 257):
                    d.calls.clear()
                    ep.attend(batch, True, 10, 20, window, .125, sinks=30)
                    expected = overrides.get(batch, 1 if 0 < window <= 256 else splits)
                    assert d.calls[0][2][-2] == expected and d.calls[0][1][3] == 30
                    assert [n for n, *_ in d.calls] == ["batch_attention"] + ["batch_merge"]*(expected > 1)


def test_mxfp4_schedule_and_bank_mapping():
    assert oss.max_tiles(0, 257) == 0
    for experts in (1, 32, 128, 257):
        for pairs in (1, 7, 8, 9, 64, 256, 4096):
            ids = np.minimum(np.arange(pairs), experts-1)
            assert oss.max_tiles(pairs, experts) == sum((np.bincount(ids)+7)//8)
    # Reading a fixed pair across 32 groups and storing a fixed word
    # across eight groups must each hit every bank exactly once.
    def bank(group, word):
        return (16*group + (word ^ ((group//2) & 15))) % 32

    for word in range(16):
        assert len({bank(g, word) for g in range(32)}) == 32
    for start in range(0, 32, 8):
        for i in range(4):
            assert len({bank(start+j//4, j%4*4+i) for j in range(32)}) == 32


@pytest.mark.parametrize("kd,vd", [(64, 64), (13, 5)])
def test_host_ragged_attention(tmp_path, kd, vd):
    """Run the device loops with 32 host lanes and poison all unused slots."""
    from selkie.tests.test_cuda_serve_pass2 import _HOST_SHIM
    from selkie.tests.test_cuda_serve_pass4 import _compile

    host = _HOST_SHIM.split("thread_local int reads;")[0]
    code = pure_batch._COMMON
    body = code[code.index("constexpr int QITEMS"):code.index('extern "C" __global__ void router_logits')]
    source = host + f"constexpr int KD={kd}, VD={vd};\n" + r"""
#include <algorithm>
using std::min;
struct int2 { int x,y; };
thread_local int idx;
int tid() { return idx; }
""" + body + r"""
extern "C" void run(const B* q,const B* k,const B* v,const float* sinks,const int2* slots,
                    B* out,float* parts,int rows,int cap,int window,int splits,float scale) {
    std::thread lanes[32];
    for(int t=0;t<32;t++) lanes[t]=std::thread([=] {
        threadIdx.x=t;
        for(idx=t;idx<rows*2*splits*32;idx+=32)
            batch_attention(q,k,v,sinks,slots,out,parts,rows,2,1,cap,1,window,splits,scale);
        sync_lanes.arrive_and_wait();
        if(splits>1) for(idx=t;idx<rows*2*32;idx+=32)
            batch_merge(parts,sinks,slots,out,rows,2,window,splits);
    });
    for(auto& lane: lanes) lane.join();
}
"""
    lib = _compile(tmp_path/"attention.so", source)
    lib.run.argtypes = [ct.c_void_p]*7 + [ct.c_int]*4 + [ct.c_float]
    lib.run.restype = None
    rng = np.random.default_rng(505)
    slots = np.array([[0, p] for p in [0, 4, 1, 2]*4], "i4")
    q, k, v = [rng.standard_normal((16, n, kd)).astype("f2") for n in (2, 6, 6)]
    for row, (_, pos) in enumerate(slots):
        k[row, pos+1:] = v[row, pos+1:] = np.nan
    sinks = np.array([1., -2.], "f4") if kd == vd else None
    if kd != vd:
        v = k
    scale = kd**-.5
    for window, splits in ((0, 8), (3, 8), (3, 1)):
        parts = np.full((16, 2, splits, vd+2), np.nan, "f4")
        out = np.full((16, 2, vd), np.nan, "f2")
        args = [a.ctypes.data if a is not None else None for a in (q, k, v, sinks, slots, out, parts)]
        lib.run(*args, 16, 6, window, splits, scale)
        for row, (_, pos) in enumerate(slots):
            end = pos+1
            expected = oss.numpy_attention(q[row:row+1].astype("f4"), k[row, :end, None].astype("f4"),
                                           v[row, :end, None, :vd].astype("f4"), sinks, window, pos)
            np.testing.assert_allclose(out[row], expected[0], rtol=.0005, atol=2e-6)
            active = min(end, window or end, splits)
            assert np.isnan(parts[row, :, active:]).all()


@pytest.mark.parametrize("family", ["gpt_oss", "dense_oss", "mistral", "deepseek_v2", "gguf", "lite_gguf"])
def test_stream_graph_and_wipe(tmp_path, monkeypatch, family):
    path = _model(tmp_path, family)
    monkeypatch.setattr(native, "Driver", _TraceDriver)
    with load_hf_model(path, backend="cuda_cute", strict_backend=False) as loaded:
        assert loaded.backend == "cuda_cute"
        with closing(cuda.from_hf_bundle(loaded)) as engine:
            d = engine._driver
            with engine.episode(9, 16, chunk=4, attn_splits_override={1: 3}) as ep:
                with pytest.raises(ValueError, match="KV cache range"):
                    ep.forward([1], 1)
                ep.forward([1]*9, 0)
                ep.forward([1], 9)
                ep.forward([2], 10)
                assert ep.graph and sum(n == "batch_embed" for n, *_ in d.calls) == 4
                assert any(n == "batch_merge" for n, *_ in d.calls)
                if family == "gpt_oss":
                    assert any(n == "gpt_oss_mxfp4_gate_up_swiglu_grouped" for n, *_ in d.calls)
                if family in ("deepseek_v2", "lite_gguf"):
                    assert ep.stride == 16*(5+8)*2
                ct.memset(ep.host, 0xa5, ep.host_size)
            assert d.wipes == [(ep.base, ep.size)] and not any(d.buffers[-1].raw)
            for batch in (1, 4, 16, 64, 65):
                with engine.episode(1, 3, batch_size=batch) as ep:
                    assert ep.step([1]*batch, [0]*batch, greedy=False).shape == (batch, engine.info.vocab_size)
                    assert ep.graph
    with closing(cuda.create_serve_engine(path, max_model_len=16)) as engine:
        with engine.episode(2, 4, batch_size=2) as ep:
            ep.prefill([[1, 2], [2]])
            ep.step([2, 1], [2, 1])


def test_hf_runtime_q4_lockstep(tmp_path, monkeypatch):
    _checkpoint(tmp_path, "qwen3", "bf16")
    monkeypatch.setattr(native, "Driver", _TraceDriver)
    tok = SimpleNamespace(vocab_size=64, eos_token_ids=())
    with closing(cuda.create_serve_engine(tmp_path, quant="q4", tokenizer=tok)) as engine:
        with engine.episode(1, 2, batch_size=16) as ep:
            ep.step([1]*16, [0]*16)
            assert sum(name == "panel_gemv_batch" for name, *_ in engine._driver.calls) == 7


def _load_cert_module():
    mod = sys.modules.get("cert_cuda_breadth_v050")
    if mod is None:
        path = Path(__file__).resolve().parents[2] / "tools" / "cert_cuda_breadth_v050.py"
        spec = importlib.util.spec_from_file_location("cert_cuda_breadth_v050", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["cert_cuda_breadth_v050"] = mod
        spec.loader.exec_module(mod)
    return mod


def test_cert_native_target_and_failure_receipt(tmp_path, monkeypatch):
    cert = _load_cert_module()
    path = _model(tmp_path, "gpt_oss")
    monkeypatch.setattr(native, "Driver", _TraceDriver)
    with closing(cuda.create_serve_engine(path)) as engine:
        config = cert.quality.QualitySanityConfig(parity_max_new_tokens=1, parity_batches=(1,))
        reference = cert.fp32_reference(engine, config)
        assert set(reference["batches"]["1"]) == set(cert.quality._PARITY)
        target = cert.NativeTarget(engine, config)
        for size in (1, 4, 16):
            target.run([[1, 2]]*size, 2)
            assert engine._driver.calls[-1][0] == "argmax"
            assert not engine._episodes
        engine._driver.event = lambda owner: object()
        engine._driver.elapsed_ms = lambda a, b: 10.
        engine._driver.memory = lambda: (2**30, 3*2**30)
        speed = cert.benchmark(engine, 4, 7, 2, 300.)
        assert speed["ms_per_step"] == 5 and speed["tok_s"] == 800
        assert speed["peak_vram_gib"] == 2
        assert speed["peak_bw_pct"] == pytest.approx(speed["active_bytes_per_step"]/5e6/3)
    receipt = tmp_path/"receipt.json"
    def unavailable(*args, **kwargs):
        raise RuntimeError("CUDA unavailable")
    monkeypatch.setattr(cuda, "create_serve_engine", unavailable)
    assert cert.main(["--model-path", str(path), "--model-label", "tiny", "--out", str(receipt)]) == 1
    result = json.loads(receipt.read_text())
    assert not result["passed"] and "CUDA unavailable" in result["error"]


def test_cert_ragged_slots_and_limits(tmp_path, monkeypatch):
    cert = _load_cert_module()

    monkeypatch.setattr(native, "Driver", _TraceDriver)
    with closing(cuda.create_serve_engine(_model(tmp_path, "gpt_oss"), max_model_len=6)) as engine:
        target = cert.NativeTarget(engine, cert.quality.QualitySanityConfig())
        writes = []
        engine._driver.write = lambda dst, src, size: writes.append(np.frombuffer(ct.string_at(src, size), "i4"))
        for lengths in ([1]*16, [1, 2, 3, 5]*4):
            prompts = [np.arange(1, n+1) for n in lengths]
            replies = target.run(prompts, 2)
            steps = min(6-max(lengths), 2)
            assert all(len(r.ids) == steps for r in replies)
            np.testing.assert_array_equal(writes[-steps][::2], lengths)
            np.testing.assert_array_equal(writes[-steps][1::2], np.array(lengths)-1)
            assert not engine._episodes and target.episode is None
        for prompts in ([], [[]], [[1]*6], [[1]*7]):
            with pytest.raises(ValueError):
                target.run(prompts, 1)


@pytest.mark.parametrize("batch", [1, 4, 16, 64])
def test_cert_benchmark_at_1024(tmp_path, monkeypatch, batch):
    cert = _load_cert_module()

    monkeypatch.setattr(native, "Driver", _TraceDriver)
    with closing(cuda.create_serve_engine(_model(tmp_path, "mistral"))) as engine:
        d = engine._driver
        d.event = lambda owner: object()
        d.elapsed_ms = lambda a, b: 10.
        samples = iter([7, 3, 6, 5])
        d.memory = lambda: (next(samples)*2**30, 8*2**30)
        result = cert.benchmark(engine, batch, 1024, 2, 300.)
        assert result["sampled_device_used_gib"] == 5 and result["tok_s"] == batch*200
        assert not engine._episodes


def test_driver_peak_includes_transient_scratch():
    d = object.__new__(native.Driver)
    d.lib = SimpleNamespace(cuMemAlloc_v2=lambda *a: 0, cuMemFree_v2=lambda *a: 0)
    d.allocated_bytes = d.peak_allocated_bytes = 0
    with ExitStack() as weights:
        d.alloc(4096, weights)
        with ExitStack() as scratch:
            d.alloc(2048, scratch)
        assert d.allocated_bytes == 4096 and d.peak_allocated_bytes == 6144
    assert d.allocated_bytes == 0


@pytest.mark.parametrize("arch", ["sm103", "sm_103a", "103", "sm103a"])
def test_flags(arch):
    assert cuda_libs.nvcc_arch_flags(arch) == ("-gencode", "arch=compute_103a,code=sm_103a")
    assert cuda_libs.nvcc_arch_flags(arch, shared=False) == ("-arch=sm_103a",)
    assert cuda_libs.nvcc_arch_flags("sm89") == ("-arch=sm_89",)
    assert cuda_libs.nvcc_arch_flags("sm100", accelerated=True)[1] == "arch=compute_100a,code=sm_100a"


def test_nvcc_shared_commands(tmp_path, monkeypatch):
    class CommandSeen(Exception):
        pass

    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        raise CommandSeen

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(nvcc_probe, "ram_cache_root", lambda name: tmp_path)
    monkeypatch.setattr(nvcc_probe, "ram_cuda_env", lambda root: {})
    monkeypatch.setattr(nvcc_probe, "_device_arch", lambda: "sm103")
    for module in (nvcc_probe, cuda_driver):
        monkeypatch.setattr(module, "nvcc_path", lambda: "nvcc")
    monkeypatch.setattr(cuda_driver, "nvcc_version", lambda path: (13, 2))
    monkeypatch.setattr(cuda_driver, "_check_toolkit", lambda *args: None)
    monkeypatch.setattr(graph_runner, "supports_cuda_conditional_graph", lambda *a, **kw: True)
    adapter = numcheck.CudaNumcheckAdapter("sm103")
    adapter.compiler, adapter.nvcc_version = "nvcc", "13.2"
    for call in (lambda: graph_runner.compile_cuda_library("tcgen05.", "sm103"),
                 lambda: nvcc_probe.NvccProbeDriver()._nvcc_device_key(
                     "nvcc", "sm103", (13, 2), "13.2", nvcc_probe._build, None),
                 lambda: adapter._prepare(True), lambda: core_ir_shadow.run_live_cuda_stage_check([1.]),
                 lambda: graph_runner._condition_image("sm103")):
        with pytest.raises(CommandSeen):
            call()
    assert len(calls) == 5
    for cmd in calls[:4]:
        assert cmd[cmd.index("-gencode")+1] == "arch=compute_103a,code=sm_103a"
        assert not any(s.startswith("-arch") for s in cmd)
    assert "-cubin" in calls[-1] and "-arch=sm_103a" in calls[-1] and "-gencode" not in calls[-1]


def test_nvrtc_and_imports(monkeypatch):
    cfg = pure_batch.layout(dict(model_type="gpt_oss"), "mxfp4_g32")
    src = oss.source(cfg)
    assert "0x00400000u" in src and "TILE_M=8" in src and "slots[r].y" in src
    assert "tcgen05." not in src and "-gencode" not in src
    monkeypatch.setattr(native, "_compile_targets", lambda s, targets: targets)
    assert native._compile(src, 8, 9)[0] == "sm_89"
    assert native._compile(src, 10, 3)[0] == "sm_103a"
    for module in (native, cuda, lite, gg, pure_batch, oss, graph_runner, cuda_libs, nvcc_probe, numcheck, core_ir_shadow):
        assert not re.search(r"\b(?:import|from)\s+(?:torch|mlx)\b", Path(module.__file__).read_text())


@gpu
def test_gpu_schedule_empty_and_many_experts():
    cfg = pure_batch.layout(dict(model_type="gpt_oss", num_local_experts=257), "mxfp4_g32")
    ids = np.minimum(np.arange(512, dtype="i4"), 256)
    with ExitStack() as stack:
        d = native.Driver(stack)
        d.functions = d._module(oss.source(cfg), oss.KERNELS)
        src = d.upload(ids)
        native._check(d.lib.cuStreamSynchronize, None)
        count = oss.max_tiles(len(ids), 257)
        size = 4*(1+9*count)
        tiles, host = d.alloc(size, stack), d.pinned(size, stack)
        for pairs in (len(ids), 0):
            d.launch("gpt_oss_build_schedule", 1, 128, (src, tiles), (pairs, 257))
            d.read(host, tiles, size)
            data = np.frombuffer(ct.string_at(host, size), "i4")
            assert data[0] == oss.max_tiles(pairs, 257)
            routes = []
            for tile in data[1:].reshape(-1, 9)[:data[0]]:
                assert 1 <= tile[0] <= 8
                row = tile[1:1+tile[0]]
                assert len(set(ids[row])) == 1
                routes.extend(row)
            assert sorted(routes) == list(range(pairs))


@gpu
@pytest.mark.parametrize("rows", [1, 17])
def test_gpu_mxfp4_products(rows):
    rng = np.random.default_rng(27)
    k, n, experts, top = 1056, 13, 3, 2
    x = rng.normal(0, .1, (rows*top, k)).astype("f2")
    ids = np.arange(rows*top, dtype="i4")%experts
    blocks = rng.integers(256, size=(experts, n, k//32, 16), dtype="u1")
    scales = rng.integers(116, 124, size=(experts, n, k//32), dtype="u1")
    bias = rng.normal(0, .05, (experts, n)).astype("f2")
    scheme = QuantSchemeSpec("mxfp4_g32", 4, 32, scale_dtype="e8m0", packing_order="lsb")
    w = decode_packed(scheme, PackedPlanes(blocks.reshape(experts, n, -1), scales))
    expected = np.einsum("rmk,rk->rm", w[ids], x.astype("f4"))+bias[ids]
    with ExitStack() as stack:
        d = native.Driver(stack)
        cfg = pure_batch.layout(default_hf_config("gpt_oss", tiny=True), "mxfp4_g32")
        d.functions = d._module(oss.source(cfg, False), oss.KERNELS)
        args = tuple(d.upload(a) for a in (x, blocks, scales, bias, ids))
        native._check(d.lib.cuStreamSynchronize, None)
        tiles = oss.max_tiles(rows*top, experts)
        schedule = d.alloc(4*(1+tiles*9), stack)
        out, host = d.alloc(expected.nbytes, stack), d.pinned(expected.nbytes, stack)
        if rows > 1:
            d.launch("gpt_oss_build_schedule", 1, 128, (args[-1], schedule), (rows*top, experts))
        d.launch_grid("gpt_oss_mxfp4_down"+("_grouped" if rows > 1 else ""),
                      (tiles*((n+7)//8),), (256,), (*args, schedule, out),
                      (n, k, top, 1.702, 7.), dynamic_smem=16384 if rows > 1 else 2*k)
        d.read(host, out, expected.nbytes)
        result = np.frombuffer(ct.string_at(host, expected.nbytes), "f4").reshape(expected.shape)
        np.testing.assert_allclose(result, expected, atol=2e-6, rtol=2e-5)


@gpu
@pytest.mark.parametrize("fmt", FORMATS)
def test_gpu_repack(fmt):
    raw = _blocks(fmt)
    with ExitStack() as stack:
        d = native.Driver(stack)
        staging = gg.Repack(d, True, stack, 65536)
        expected = gg.gguf_to_q4_g64_numpy(raw, fmt, 8)
        ptrs = [d.alloc(a.nbytes, stack) for a in expected]
        staging.upload(raw, fmt, *ptrs, 256, 8)
        for ptr, a in zip(ptrs, expected):
            d.read(staging.host, ptr, a.nbytes)
            np.testing.assert_array_equal(np.frombuffer(ct.string_at(staging.host, a.nbytes), "u4").reshape(a.shape), a)


@gpu
@pytest.mark.parametrize("family", ["gpt_oss", "dense_oss", "deepseek_v2", "mistral", "gguf", "lite_gguf"])
def test_gpu_chunked_and_batched(tmp_path, family):
    path = _model(tmp_path, family)
    ids = [1, 2, 3, 1, 2, 1, 3]
    with load_hf_model(path, "cuda_cute", max_model_len=16) as loaded:
        graph = lower_hf_config_to_coreir(loaded.hf_config, seq=len(ids)).expand()
        ref = run_graph(graph, dict(loaded.bind_weights(), tokens=np.array([ids]))).outputs[0][0, -1]
        with closing(cuda.from_hf_bundle(loaded, attn_splits_override={1: 3, 4: 3})) as engine:
            with engine.episode(6, 16, chunk=3) as ep:
                ep.forward(ids[:-1], 0)
                single = ep.forward(ids[-1:], 6)
            np.testing.assert_allclose(single, ref, atol=.04, rtol=.04)
            prompts = [ids[:-1], [1], [2, 3], [1, 1, 1]]
            tokens = [ids[-1], 2, 3, 1]
            solos = [single]
            for prompt, token in zip(prompts[1:], tokens[1:]):
                with engine.episode(6, 16) as ep:
                    ep.forward(prompt, 0)
                    solos.append(ep.forward([token], len(prompt)))
            with engine.episode(6, 16, batch_size=4) as ep:
                ep.prefill(prompts)
                result = ep.step(tokens, [6, 1, 2, 3], greedy=False)
                np.testing.assert_allclose(result, solos, atol=.025, rtol=.025)
                np.testing.assert_allclose(ep.step([3, 2, 3, 1], [6, 1, 2, 3], greedy=False), result)
