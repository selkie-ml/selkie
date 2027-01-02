"""Host execution of Qwen3MoE packing, routing and both expert projections."""
from contextlib import ExitStack, closing
import ctypes as ct
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from selkie.backends.cuda_cute import bench_pure_serve as bench, pure_decode, pure_moe as moe
from selkie.backends.cuda_cute import pure_serve_engine as native, serve_adapter as cuda
from selkie.tests.test_cuda_serve_pass2 import _HOST_SHIM
from selkie.tests.test_cuda_serve_pass3 import _MMA_HOST
from selkie.tests.test_cuda_serve_pass4 import _compile, _LAUNCH, _ProfileDriver
from selkie.tests.test_zero_pytorch_serve import MockDriver, _blocked


def _config(fmt="compressed_tensors", **options):
    if fmt == "gptq":
        quant = dict(quant_method="gptq", bits=4, group_size=128, sym=True, desc_act=False)
    else:
        weights = dict(num_bits=4, group_size=128, symmetric=True)
        quant = dict(quant_method="compressed-tensors", format="pack-quantized",
                     config_groups={"group_0": {"weights": weights}},
                     ignore=["lm_head", "model.layers.*.mlp.gate"])
    return dict(model_type="qwen3_moe", architectures=["Qwen3MoeForCausalLM"],
                num_hidden_layers=48, hidden_size=2048, num_attention_heads=32,
                head_dim=128, num_key_value_heads=4, intermediate_size=6144,
                moe_intermediate_size=768, num_experts=128, num_experts_per_tok=8,
                norm_topk_prob=True, mlp_only_layers=[], decoder_sparse_step=1,
                rope_theta=1e6 if fmt == "gptq" else 1e7, rms_norm_eps=1e-6, vocab_size=151936,
                torch_dtype="float16" if fmt == "gptq" else "bfloat16", quantization_config=quant) | options


@pytest.mark.parametrize("fmt,count", [("compressed_tensors", 56115), ("gptq", 74739)])
def test_layout(fmt, count):
    c = cuda._layout(_config(fmt))
    assert (c.quant_format, c.moe_experts, c.moe_top_k, c.moe_ffn) == (fmt, 128, 8, 768)
    assert c.norm_topk_prob and c.group_size == 128 and len(c.shapes) == count
    assert c.shapes["model.layers.47.mlp.gate.weight"] == (128, 2048)
    prefix = "model.layers.47.mlp.experts.127.down_proj."
    if fmt == "gptq":
        assert c.shapes[prefix+"qweight"] == (96, 2048)
        assert c.shapes[prefix+"qzeros"] == (6, 256)
        assert c.shapes[prefix+"g_idx"] == (768,)
    else:
        assert c.shapes[prefix+"weight_packed"] == (2048, 96)
        assert c.shapes[prefix+"weight_scale"] == (2048, 6)
        assert c.shapes[prefix+"weight_shape"] == (2,)
    info = moe.byte_counts(c, 151936)
    attn, expert = 2048*9216, 3*2048*768
    assert info["active_bytes_per_step"] == bench._bytes(c, 151936) == (
        48*(attn//2 + 3*attn//128 + 128*2048*2 + 8*(expert//2 + expert//64)) + 151936*2048*2)
    assert info["router_readbacks"] == 0
    assert 15.54 < info["total_weight_bytes"]/2**30 < 15.55
    assert info["total_weight_bytes"] + (96 << 20) < 15.7*2**30


@pytest.mark.parametrize("bad", [dict(num_shared_experts=1), dict(num_experts_per_tok=129),
                                  dict(mlp_only_layers=[0]), dict(decoder_sparse_step=2),
                                  dict(moe_intermediate_size=767), dict(norm_topk_prob=1),
                                  dict(architectures=["Qwen3ForCausalLM"])])
def test_invalid_layout(bad):
    with pytest.raises(ValueError):
        cuda._layout(_config(**bad))


def test_quant_validation():
    for name in ("num_experts", "moe_intermediate_size", "num_experts_per_tok", "norm_topk_prob"):
        config = _config()
        del config[name]
        with pytest.raises(ValueError):
            cuda._layout(config)
    for field, value in (("desc_act", True), ("bits", 8), ("sym", False), ("group_size", 64)):
        config = _config("gptq")
        config["quantization_config"][field] = value
        with pytest.raises(ValueError, match="GPTQ"):
            cuda._layout(config)
    config = _config()
    config["quantization_config"]["config_groups"]["group_0"]["weights"]["num_bits"] = 3
    with pytest.raises(ValueError, match="4-bit"):
        cuda._layout(config)
    with pytest.raises(ValueError, match="duplicate"):
        json.loads('{"num_experts":8,"num_experts":9}', object_pairs_hook=native._unique)
    assert moe.resolve_quant("compressed_tensors", "awq") == "compressed_tensors"
    with pytest.raises(ValueError):
        moe.resolve_quant("gptq", "awq")


def test_metadata_and_overflow():
    values = np.array([0x3f80, 0xc000], np.uint16)
    np.testing.assert_array_equal(moe._fp16(values), [1, -2])
    for word in (0x4780, 0x7f80, 0x7fc0):
        with pytest.raises(ValueError, match="FP16"):
            moe._fp16(np.array([word], np.uint16))
    with pytest.raises(ValueError, match="weight_shape"):
        moe._linear({"weight_shape": np.array([128, 8])}, "", 8, 128, "compressed_tensors")
    meta = {"g_idx": np.arange(128, dtype=np.int32)//128, "qzeros": np.array([0x77777776])}
    with pytest.raises(ValueError, match="qzeros"):
        moe._linear(meta, "", 8, 128, "gptq")
    meta["g_idx"][2] = 1
    with pytest.raises(ValueError, match="g_idx"):
        moe._linear(meta, "", 8, 128, "gptq")


# Execute the production CUDA bodies using the Pass 3 register ABI emulator.
# Replace the single-warp shuffle from Pass 2 with a barrier per warp.
_SHIM = r"""
template<class T> T shuffle(unsigned mask,T value,int step) {
    Warp& warp=warps[threadIdx.x/32];
    int lane=threadIdx.x%32;
    memcpy(warp.words+lane,&value,4);
    warp.ready.arrive_and_wait();
    T v;
    memcpy(&v,warp.words+(lane^step),4);
    warp.ready.arrive_and_wait();
    return v;
}
#define __shfl_xor_sync shuffle
struct float4 { float x,y,z,w; };
void __syncwarp() { warps[threadIdx.x/32].ready.arrive_and_wait(); }
int __shfl_up_sync(unsigned mask, int x, int step) {
    int lane=threadIdx.x%32;
    return shuffle(mask,x,lane>=step ? lane^(lane-step) : 0);
}
unsigned __match_any_sync(unsigned mask, int x) {
    Warp& w=warps[threadIdx.x/32];
    w.words[threadIdx.x%32]=unsigned(x);
    __syncwarp();
    unsigned peers=0;
    for(int i=0;i<32;++i) if(w.words[i]==unsigned(x)) peers|=1u<<i;
    __syncwarp();
    return peers;
}
#define __popc __builtin_popcount
#define __ffs __builtin_ffs
"""

_WRAPPERS = r"""
extern "C" void convert(unsigned* src, unsigned* pair, uint4* mma, uint4* via, int n,int k,int count,int gptq) {
    blockIdx.x=0;
    for(threadIdx.x=0;threadIdx.x<n*k/8;++threadIdx.x)
        moe_repack_pair(src,pair,n,k,1,gptq);
    for(threadIdx.x=0;threadIdx.x<n*k/32;++threadIdx.x)
        repack_pair_to_mma((uint4*)pair,via,n,k/128);
    for(threadIdx.x=0;threadIdx.x<count*n*k/32;++threadIdx.x)
        moe_repack_mma(src,mma,n,k,count,gptq);
}
extern "C" void schedule(int* ids,int* order,int* tiles,int pairs,int e) {
    launch(1,256,[=] { moe_build_schedule(ids,order,tiles,pairs,e); });
}
extern "C" void route(uint4* x,uint4* w,int* ids,float* probs,int norm,int rows,int d,int e) {
    std::vector<float> storage(rows*e);
    float* logits=storage.data();
    launch(rows*((e+3)/4),128,[=] { moe_router_logits(x,w,logits,d,e); });
    launch(rows,32,[=] { moe_router_topk(logits,ids,probs,e,8,norm); });
}
extern "C" void attention_host(uint4* q,uint4* k,uint4* v,int* slot,uint4* out,MoePart* parts,
                                int batch,int h,int kv,int cap,int splits) {
    launch(batch*kv*((h/kv+7)/8)*splits,128,[=] {
        moe_attention_decode_gqa(q,k,v,slot,out,parts,h,kv,cap,splits);
    });
    if(splits>1) launch(batch*h,32,[=] { moe_attention_merge(parts,slot,(uint2*)out,h,splits); });
}
extern "C" void project(EXPERT_ARGS,int* order,int* tiles,int gate,int mode,int k) {
    // Two tiles, N=32. Indexed mode uses one token with two experts.
    launch(2,128,[=] {
        if(mode==0) moe_dequant_gemm(src,w,s,uw,us,ids,probs,dst,32,k,2,gate);
        else if(mode==1) {
            if(gate) moe_gate_up_swiglu_b1(src,w,s,uw,us,ids,probs,dst,32,k,2);
            else moe_down_b1(src,w,s,uw,us,ids,probs,dst,32,k,2);
        } else {
            if(gate) moe_gate_up_swiglu_grouped_mma(src,w,s,uw,us,ids,probs,dst,order,tiles,32,k,2);
            else moe_down_grouped_mma(src,w,s,uw,us,ids,probs,dst,order,tiles,32,k,2);
        }
    });
}
"""


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    src = (_HOST_SHIM + _MMA_HOST + _SHIM + _LAUNCH.split('extern "C"')[0]
           + pure_decode._REPACK_DIRECT_MMA + moe._REPACK + moe._ROUTING
           + moe._INDEXED + moe._GROUPED + moe._GQA + _WRAPPERS)
    lib = _compile(tmp_path_factory.mktemp("pass5")/"host.so", src)
    for fn, pointers, ints in ((lib.convert, 4, 4), (lib.route, 4, 4), (lib.schedule, 3, 2),
                               (lib.project, 10, 3), (lib.attention_host, 6, 5)):
        fn.argtypes = [ct.c_void_p]*pointers + [ct.c_int]*ints
        fn.restype = None
    return lib


def _ptrs(*arrays):
    return [a.ctypes.data for a in arrays]


@pytest.mark.parametrize("gptq", [False, True])
def test_layout_roundtrip(host, gptq):
    rng = np.random.default_rng(81)
    e, n, k = 3, 16, 384
    codes = rng.integers(0, 16, (e, n, k), dtype=np.uint32)
    words = np.bitwise_or.reduce(codes.reshape(e, n, -1, 8) << (4*np.arange(8, dtype=np.uint32)), axis=-1)
    raw = (words.transpose(0, 2, 1).copy() if gptq else words).view(np.int32)
    scales = rng.random((e, n, k//128)).astype(np.float16)
    pair = np.empty((n//4, k//8, 4), np.uint32)
    direct = np.empty((e, n//8, k//128, 32, 4), np.uint32)
    via = np.empty_like(direct[0])
    host.convert(*_ptrs(raw, pair, direct, via), n, k, e, gptq)
    np.testing.assert_array_equal(via, direct[0])
    np.testing.assert_array_equal(pair, moe.numpy_pack(raw[0], gptq=gptq, pair=True))
    for i in range(e):
        np.testing.assert_array_equal(direct[i], moe.numpy_pack(raw[i], gptq=gptq))
        expected = (codes[i].astype(np.float32)-8)*np.repeat(scales[i], 128, axis=1)
        np.testing.assert_array_equal(moe.numpy_dequant(direct[i], scales[i]), expected)


@pytest.mark.parametrize("normalize", [False, True])
def test_router(host, normalize):
    x = np.ones((1, 128), np.float16)
    router = np.zeros((128, 128), np.float16)
    router[10:16, 0], router[127, 1] = 2, 3
    ids, probs = np.empty((1, 8), np.int32), np.empty((1, 8), np.float32)
    host.route(*_ptrs(x, router, ids, probs), normalize, 1, 128, 128)
    want_ids, want_probs = moe.numpy_router(x, router, 8, normalize)
    np.testing.assert_array_equal(ids, [[127, 10, 11, 12, 13, 14, 15, 0]])
    np.testing.assert_array_equal(ids, want_ids)
    np.testing.assert_allclose(probs, want_probs, rtol=1e-6)


@pytest.mark.parametrize("experts", [33, 128, 256])
def test_router_multiple_rows(host, experts):
    rng = np.random.default_rng(992)
    x = rng.standard_normal((3, 2048)).astype(np.float16)
    w = (rng.standard_normal((experts, 2048))/32).astype(np.float16)
    ids, probs = np.empty((3, 8), np.int32), np.empty((3, 8), np.float32)
    host.route(*_ptrs(x, w, ids, probs), 1, 3, 2048, experts)
    ref_ids, ref_probs = moe.numpy_router(x, w, 8)
    np.testing.assert_array_equal(ids, ref_ids)
    np.testing.assert_allclose(probs, ref_probs, rtol=4e-6)


@pytest.mark.parametrize("ratio,splits", [(8, 1), (8, 4), (3, 2), (10, 1), (1, 16)])
def test_gqa_decode(host, ratio, splits):
    # Uneven lengths, multiple ping-pong stages, inactive splits and tail heads.
    batch, kv, cap = 2, 2, 39
    h = kv*ratio
    rng = np.random.default_rng(88)
    q = rng.standard_normal((batch, h, 128)).astype(np.float16)
    k, v = rng.standard_normal((2, batch, kv, cap, 128)).astype(np.float16)
    slot = np.array([[0, 36], [0, 1]], np.int32)
    out = np.full_like(q, np.nan)
    parts = np.full((batch, h, splits, 132), np.nan, np.float32)
    ref = np.empty_like(out)
    for b, length in enumerate(slot[:, 1]+1):
        k[b, :, length:] = v[b, :, length:] = np.nan
        for head in range(h):
            scores = k[b, head//ratio, :length].astype(np.float32) @ q[b, head].astype(np.float32)
            p = np.exp((scores-scores.max())/np.float32(np.sqrt(128)))
            ref[b, head] = (p/p.sum()) @ v[b, head//ratio, :length].astype(np.float32)
    host.attention_host(*_ptrs(q, k, v, slot, out, parts), batch, h, kv, cap, splits)
    np.testing.assert_allclose(out, ref, atol=1e-6, rtol=.001)
    if splits == 1:
        assert np.isnan(parts).all()
    else:
        assert np.isnan(parts[1, :, 2:]).all()


@pytest.mark.parametrize("splits", [1, 16])
def test_gqa_ctx1024(host, splits):
    rng = np.random.default_rng(87)
    q = rng.standard_normal((8, 128)).astype(np.float16)
    k, v = rng.standard_normal((2, 1024, 128)).astype(np.float16)
    out = np.full_like(q, np.nan)
    slot = np.array([0, 1023], np.int32)
    parts = np.full((8, splits, 132), np.nan, np.float32)
    host.attention_host(*_ptrs(q, k, v, slot, out, parts), 1, 8, 1, 1024, splits)
    scores = (q.astype(np.float32) @ k.astype(np.float32).T)/np.float32(np.sqrt(128))
    p = np.exp(scores-scores.max(axis=1, keepdims=True))
    expected = (p/p.sum(axis=1, keepdims=True)) @ v.astype(np.float32)
    np.testing.assert_allclose(out, expected, atol=1e-6, rtol=.001)


def test_attention_splits():
    assert [moe.attention_splits(b, 4, 1024) for b in (1, 4, 16, 64)] == [16, 8, 2, 1]
    assert moe.attention_splits(1, 4, 17) == 1
    c = cuda._layout(_config(num_hidden_layers=1))
    for batch in (1, 4, 16, 64):
        calls = []
        ep = SimpleNamespace(cfg=c, batch_size=batch, prompt_len=1, fast_path=True,
                             awq_mode="h2_w", capacity=1024, driver=SimpleNamespace(
                                 launch=lambda *args: calls.append(args)))
        sizes = dict(gate=0, up=0, expanded=0)
        moe.workspace(ep, sizes, "mma")
        ep.buf = dict(q=1, parts=2, context=3)
        for rows in {1, batch}:
            calls.clear()
            moe.attention(ep, rows, 4, 5, 6)
            splits = moe.attention_splits(rows, c.kv_heads, 1024)
            assert calls[0][:3] == ("moe_attention_decode_gqa", rows*4*splits, 128)
            if splits == 1:
                assert len(calls) == 1
            else:
                assert calls[1][:3] == ("moe_attention_merge", rows*32, 32)
                assert sizes["parts"] >= rows*32*splits*132*4


@pytest.mark.parametrize("batch", [1, 4, 16, 64])
@pytest.mark.parametrize("skew", [False, True])
def test_schedule(host, batch, skew):
    ids = np.arange(batch*8, dtype=np.int32).reshape(batch, 8) % (8 if skew else 128)
    limit = moe.max_tiles(ids.size, 128)
    order = np.empty(ids.size, np.int32)
    tiles = np.full(1+3*limit, -1, np.int32)
    host.schedule(*_ptrs(ids, order, tiles), ids.size, 128)
    expected, desc = moe.numpy_schedule(ids, 128)
    np.testing.assert_array_equal(order, expected)
    assert tiles[0] == len(desc) <= min(batch*8, 128+batch*8//16)
    np.testing.assert_array_equal(tiles[1:1+3*len(desc)].reshape(-1, 3), desc)
    seen = []
    for expert, start, length in desc:
        part = order[start:start+length]
        assert 0 < length <= 16 and (ids.ravel()[part] == expert).all()
        seen.extend(part)
    assert sorted(seen) == list(range(ids.size))


@pytest.mark.parametrize("experts,pairs", [(13, 52), (128, 512), (256, 1024)])
def test_schedule_irregular(host, experts, pairs):
    rng = np.random.default_rng(51)
    ids = rng.integers(experts, size=pairs, dtype=np.int32)
    ids[::3] = experts-1
    order = np.full_like(ids, -1)
    tiles = np.full(1+3*moe.max_tiles(pairs, experts), -1, np.int32)
    host.schedule(*_ptrs(ids, order, tiles), pairs, experts)
    expected, desc = moe.numpy_schedule(ids, experts)
    np.testing.assert_array_equal(order, expected)
    assert tiles[0] == len(desc)
    np.testing.assert_array_equal(tiles[1:1+3*len(desc)].reshape(-1, 3), desc)


@pytest.mark.parametrize("gate", [True, False])
def test_expert_kernels(host, gate):
    rng = np.random.default_rng(101)
    x = rng.integers(-4, 5, (2, 256)).astype(np.float16)/np.float16(8)
    ids, probs = np.array([1, 0], np.int32), np.array([.75, .25], np.float32)
    order, tiles = np.array([1, 0], np.int32), np.array([2, 0, 0, 1, 1, 1, 1], np.int32)
    packed, dense = [], []
    for _ in range(2):
        raw = rng.integers(0, 2**32, (2, 32, 32), np.uint32)
        scales = rng.integers(1, 5, (2, 32, 2)).astype(np.float16)/np.float16(128)
        mma = np.stack([moe.numpy_pack(a) for a in raw])
        packed.extend([mma, scales.reshape(2, 8, 4, 2).transpose(0, 1, 3, 2).copy()])
        dense.append(np.stack([moe.numpy_dequant(a, s) for a, s in zip(mma, scales)]))
    for mode in (0, 1, 2):
        src = x.astype(np.float32) if not gate and mode == 0 else x
        y = np.empty((2, 32), np.float32 if mode == 0 else np.float16)
        host.project(*_ptrs(src, *packed, ids, probs, y, order, tiles), gate, mode, 256)
        if gate:
            g, u = (a @ x[0].astype(np.float32) for a in dense)
            expected = (g/(1+np.exp(-g))*u)[ids if mode != 2 else [0, 1]]
        else:
            inputs = x[order] if mode == 2 else x
            expected = np.stack([dense[0][e] @ v for e, v in zip(ids, inputs)])*probs[:, None]
        np.testing.assert_allclose(y, expected.astype(y.dtype), rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize("gate,k", [(True, 2048), (False, 768), (False, 2176)])
def test_indexed_half2(host, gate, k):
    rng = np.random.default_rng(409)
    x = rng.standard_normal((2, k)).astype(np.float16)
    ids, probs = np.array([1, 0], np.int32), np.array([.75, .25], np.float32)
    packed = []
    for _ in range(2):
        words = rng.integers(0, 2**32, (2, 32, k//8), np.uint32)
        scales = rng.uniform(.001, .006, (2, 8, k//128, 4)).astype(np.float16)
        packed.extend([np.stack([moe.numpy_pack(a) for a in words]), scales])
    ref, y = np.empty((2, 32), np.float32), np.empty((2, 32), np.float16)
    for mode, out in enumerate((ref, y)):
        src = x if gate or mode else x.astype(np.float32)
        host.project(*_ptrs(src, *packed, ids, probs, out, ids, ids), gate, mode, k)
    np.testing.assert_allclose(y, ref, atol=.0015, rtol=.002)


def test_grouped_full_tile_and_scatter(host):
    rng = np.random.default_rng(402)
    order = rng.permutation(18).astype(np.int32)
    tiles = np.array([2, 1, 0, 16, 0, 16, 2], np.int32)
    ids = np.repeat([1, 0], [16, 2]).astype(np.int32)[order.argsort()]
    probs = rng.integers(1, 9, 18).astype(np.float32)/8
    x = rng.integers(-4, 5, (18, 256)).astype(np.float16)/np.float16(8)
    raw = rng.integers(0, 2**32, (2, 32, 32), np.uint32)
    mma = np.stack([moe.numpy_pack(a) for a in raw])
    scales = np.full((2, 32, 2), 1/64, np.float16)
    w = np.stack([moe.numpy_dequant(a, s) for a, s in zip(mma, scales)])
    y = np.empty((18, 32), np.float16)
    for gate in (True, False):
        host.project(*_ptrs(x, mma, scales, mma, scales, ids, probs, y, order, tiles), gate, 2, 256)
        expected = np.empty_like(y)
        for pos, slot in enumerate(order):
            dot = w[ids[slot]] @ x[slot//2 if gate else pos].astype(np.float32)
            if gate:
                expected[pos] = dot/(1+np.exp(-dot))*dot
            else:
                expected[slot] = dot*probs[slot]
        np.testing.assert_allclose(y, expected, rtol=.001, atol=1e-7)


def test_numpy_moe_reference():
    x = np.eye(2, dtype=np.float32)
    router = np.zeros((3, 2), np.float32)
    gate = np.stack([x, 2*x, 3*x])
    up = np.stack([x, x, x])
    actual = moe.numpy_moe_reference(x, router, gate, up, up, 2)
    expected = (1/(1+np.exp(-1))+2/(1+np.exp(-2)))/2
    np.testing.assert_allclose(actual, x*expected)


def _checkpoint(path, fmt, bad=None):
    config = _config(fmt, num_hidden_layers=1, hidden_size=128, num_attention_heads=1,
                     num_key_value_heads=1, moe_intermediate_size=128, vocab_size=128)
    (path/"config.json").write_text(json.dumps(config))
    c = cuda._layout(config)
    files = {}
    shards = 4 if fmt == "compressed_tensors" else 1
    for i in range(shards):
        name = f"model-{i}.safetensors"
        data, header = bytearray(), {}
        for key, shape in list(c.shapes.items())[i::shards]:
            files[key] = name
            suffix = key.split(".")[-1]
            if suffix == "weight_shape":
                dtype, a = "I64", np.array([128, 128], np.int64)
            elif suffix in ("weight_packed", "qweight", "qzeros", "g_idx"):
                dtype = "I32"
                a = np.full(shape, {"g_idx": 0, "qzeros": 0x77777777}.get(suffix, 1234), np.int32)
            elif fmt == "gptq":
                dtype, a = "F16", np.ones(shape, np.float16)
            else:
                dtype, a = "BF16", np.full(shape, 0x3f80, np.uint16)
            if suffix == bad:
                dtype = "I32" if bad == "weight_shape" else "F32"
                a = np.zeros(shape, np.int32)
            header[key] = dict(dtype=dtype, shape=shape, data_offsets=[len(data), len(data)+a.nbytes])
            data.extend(a.tobytes())
        meta = json.dumps(header).encode()
        (path/name).write_bytes(len(meta).to_bytes(8, "little")+meta+data)
    if shards > 1:
        (path/"model.safetensors.index.json").write_text(json.dumps(dict(weight_map=files)))
    return c


@pytest.mark.parametrize("fmt,bad", [("compressed_tensors", "weight_shape"), ("compressed_tensors", "weight_packed"),
                                      ("gptq", "qzeros"), ("gptq", "qweight"), ("gptq", "g_idx")])
def test_shard_dtype(tmp_path, fmt, bad):
    c = _checkpoint(tmp_path, fmt, bad)
    with pytest.raises(ValueError, match=bad):
        native._shards(tmp_path, c.shapes)


class _Driver(_ProfileDriver):
    kernel_profile = "p4"
    fences = 0
    free = 2**30

    def memory(self):
        return self.free, self.free

    def sync(self):
        self.fences += 1

    def launch(self, name, blocks, threads, pointers, dims=()):
        if name in moe.KERNELS:
            assert threads == moe.KERNELS[name]
            MockDriver.launch(self, name, blocks, threads, pointers, dims)
        else:
            super().launch(name, blocks, threads, pointers, dims)

    def replay(self, graph):
        super().replay(graph)
        if graph[0][0] == "embed_lookup_batch":
            self.last_pos = ct.c_int.from_address(graph[0][1][1]+4).value

    def kernel_attributes(self, name, threads):
        return dict(block_threads=threads, local_bytes=0)


_TOKENIZER = SimpleNamespace(vocab_size=37, eos_token_ids=(), decode=lambda ids: str(ids))


def test_streamed_vocab():
    with ExitStack() as stack:
        driver = _Driver(stack)
        data = np.arange(137*4, dtype=np.float16).reshape(137, 4)
        buf = (ct.c_byte*(4*2*68))()
        address = moe._upload_vocab(driver, data, 3, buf)
        output = np.frombuffer(ct.string_at(address, 140*4*2), np.float16).reshape(-1, 4)
        np.testing.assert_array_equal(output, np.pad(data, ((0, 3), (0, 0))))
        assert driver.fences == 3


@pytest.mark.parametrize("fmt", ["compressed_tensors", "gptq"])
def test_mock_engine(tmp_path, fmt):
    _checkpoint(tmp_path, fmt)
    with patch.object(native, "Driver", _Driver), closing(
            cuda.create_serve_engine(tmp_path, tokenizer=_TOKENIZER)) as engine:
        driver, weights = engine._driver, engine._weights
        assert not driver.bf16 and engine.info.quant == fmt
        assert driver.fences == 9  # seven projections plus embedding and lm_head
        batches = [(ptrs[0], dims[2]) for name, ptrs, dims in driver.ops if name.startswith("moe_repack")]
        assert len({p for p, _ in batches}) == 1
        assert [n for _, n in batches] == [1]*4 + [128]*3
        assert all("weight_shape" not in key and "g_idx" not in key for key in weights)
        assert len([k for k in weights if ".experts." in k]) == 6
        assert len([k for k in weights if k.endswith("qzeros")]) == 4
        assert ct.c_float.from_address(weights["freq"]).value == 1
        assert ct.c_ushort.from_address(weights["model.layers.0.mlp.experts.gate.scales"]).value == 0x3c00
        for batch, mode in ((1, "mma"), (4, "gemv"), (4, "mma"), (16, "mma"), (64, "mma")):
            driver.free = 0 if batch == 64 else 2**30
            with engine.episode(2, 4, batch_size=batch, fast_path=True, moe_b4_mode=mode) as ep:
                ep.prefill([[1, 2]]*batch)
                assert any(name == "moe_dequant_gemm" for name, *_ in driver.ops)
                ep.step([2]*batch, [2]*batch)
                calls = [name for name, *_ in ep.graph]
                assert calls.count("moe_router_logits") == calls.count("moe_router_topk") == 1
                assert calls.count("moe_attention_decode_gqa") == 1
                assert "moe_router_logits_topk" not in calls
                assert "moe_attention_merge" not in calls and "merge_fast" not in calls
                grouped = batch > 1 and mode == "mma"
                assert ("moe_build_schedule" in calls) == grouped
                assert ("moe_down_grouped_mma" in calls) == grouped
                assert ("moe_gate_up_swiglu_b1" in calls) != grouped
                assert calls.count("moe_combine_residual") == 1
                assert calls.count("repack_pair_to_mma") == (4 if batch == 64 else 0)
                assert "swiglu" not in calls
                assert not any(key.endswith("w_mma") for key in weights)
        with engine.episode(1, 4, batch_size=1, fast_path=False) as ep:
            assert "expanded" not in ep.buf
            ep.step([1], [0])
            assert [name for name, *_ in ep.graph].count("moe_dequant_gemm") == 2


def test_ctx_and_telemetry(tmp_path):
    _blocked("from selkie.tests.test_cuda_serve_pass5 import _check_ctx_and_telemetry\n"
             f"_check_ctx_and_telemetry({str(tmp_path)!r})")


def _check_ctx_and_telemetry(directory):
    tmp_path = Path(directory)
    _checkpoint(tmp_path, "gptq")
    prompts, output = tmp_path/"prompts.json", tmp_path/"report.json"
    prompts.write_text("[[1,2]]")
    with patch.object(native, "Driver", _Driver), patch.object(
            cuda.BackendChecks, "tokenizer", return_value=_TOKENIZER):
        with closing(cuda.create_serve_engine(tmp_path)) as engine, patch.object(
                cuda, "create_serve_engine", return_value=engine):
            bench.main(["--model", str(tmp_path), "--quant", "gptq", "--ctx", "1024", "--batches", "1,4",
                        "--prompts-file", str(prompts), "--moe-b4-mode", "gemv", "--telemetry",
                        "--warmup", "0", "--iters", "1", "--out-json", str(output)])
            assert engine._driver.last_pos == 1023
            assert 2*2*1024*128*4 in engine._driver.wipes
    rows = json.loads(output.read_text())["results"]
    assert rows[0]["prompt_greedy_text"] == [str([36]*16)]
    for row in rows:
        assert row["parity_ok"] and row["is_moe"] and row["ctx"] == 1024
        assert row["moe_b4_mode"] == "gemv" and row["router_readbacks"] == 0
        assert row["achieved_gbs_gpu"] == row["active_bytes_per_step"]/1e6
        assert moe.KERNELS.keys() <= row["kernel_attributes"].keys()
        assert not row["torch_in_sys_modules"]
    with pytest.raises(SystemExit):
        bench.main(["--model", str(tmp_path), "--ctx", "0"])


def test_source_and_legacy_contracts():
    _blocked("from selkie.backends.cuda_cute import pure_moe, serve_adapter")
    src = moe.source()
    assert "mma.sync.aligned.m16n8k16" in src and "0x64086408u" in src
    assert "atomicAdd" not in src and "qzeros" not in src
    assert all(f"void {name}(" in src for name in moe.KERNELS)
    assert ".read(" not in inspect.getsource(moe._layer)
    assert native.BatchEpisode.close is native.Episode.close
    assert pure_decode.DEFAULT_PROFILE == "p4"
    assert pure_decode.PROFILES["p4"].direct_mma and pure_decode.PROFILES["p4"].grouped_attn
    assert "awq_panel_gemm_qkv_mma_b64" in pure_decode.kernel_names("p4")
    assert "moe_" not in native._source(128, False, pair_packed=True)
    assert "moe_" not in native._source(128, True)


@pytest.mark.parametrize("major,minor,profile", [(8, 9, "p4_l4"), (10, 3, "p4")])
def test_auto_profile_and_batch_quarantine(tmp_path, major, minor, profile):
    _checkpoint(tmp_path, "gptq")
    with patch.object(native, "Driver", _Driver), patch.object(_Driver, "compute_major", major), \
            patch.object(_Driver, "compute_minor", minor), closing(
                cuda.create_serve_engine(tmp_path, tokenizer=_TOKENIZER)) as engine:
        driver = engine._driver
        with pytest.raises(RuntimeError, match="wipe failed"):
            with patch.object(driver, "wipe", side_effect=RuntimeError("wipe failed")), \
                    engine.episode(1, 4, batch_size=4) as ep:
                assert ep.kernel_profile == driver.kernel_profile == profile
                with patch.object(driver, "write", side_effect=RuntimeError("transfer failed")), \
                        pytest.raises(RuntimeError, match="transfer failed"):
                    ep.step([1]*4, [0]*4)
        assert ep in engine._episodes and ep._device_quarantined and not ep._host_wiped
        with pytest.raises(RuntimeError, match="closed"):
            ep.step([1]*4, [0]*4)
    assert ep.closed and ep._device_wiped and ep._host_wiped
