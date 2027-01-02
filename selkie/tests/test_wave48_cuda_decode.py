"""CPU contracts for the dense Wave 48 kernels and graph arguments."""
import ast
from contextlib import ExitStack, closing
import ctypes as ct
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from selkie.backends.cuda_cute import bench_pure_serve as bench, pure_decode as decode, pure_moe
from selkie.backends.cuda_cute import pure_serve_engine as native, pure_wave48 as wave, serve_adapter as adapter
from selkie.cli import _imports
from selkie.tests.test_cuda_serve_pass2 import BatchDriver, _HOST_SHIM
from selkie.tests.test_cuda_serve_pass3 import _MMA_HOST, _telemetry_driver
from selkie.tests.test_cuda_serve_pass4 import _ATTN_HOST, _LAUNCH, _compile


def test_imports():
    files = (bench, decode, pure_moe, native, wave, adapter, sys.modules[__name__])
    for module in files:
        tree = ast.parse(Path(module.__file__).read_text())
        for line, target in _imports(tree, module.__package__):
            assert target.partition(".")[0] not in {"torch", "mlx"}, (module, line)
    subprocess.run([sys.executable, "-B", "-c", """
import sys
from selkie.backends.cuda_cute import bench_pure_serve, pure_wave48
assert not {"torch", "mlx"}.intersection(sys.modules)
"""], check=True)


def _config():
    return dict(model_type="qwen3", num_hidden_layers=1, num_attention_heads=4,
                num_key_value_heads=1, hidden_size=512, intermediate_size=768, head_dim=128,
                rms_norm_eps=1e-6, vocab_size=37, attention_bias=True, mlp_bias=True,
                quantization_config=dict(quant_method="awq", version="gemm", group_size=128,
                                         bits=4, zero_point=True))


@pytest.mark.parametrize("device,profile,legacy", [((10, 3, 18), "p48_mig", "p4"),
                                                   ((8, 9, 58), "p48_l4", "p4_l4")])
def test_profile_selection(device, profile, legacy):
    major, minor, sms = device
    d = SimpleNamespace(compute_major=major, compute_minor=minor, sm_count=sms)
    cfg = adapter._layout(_config())
    assert native.select_kernel_profile(d, cfg, False) == profile
    assert native.select_kernel_profile(d, cfg, False, legacy) == legacy
    assert native.select_kernel_profile(d, cfg, False, "p3") == "p3"
    assert native.select_kernel_profile(d, cfg, True, profile) == legacy
    assert wave.eligible_profile(d, cfg, bf16=False, pair_packed=False) is None
    for compatible in (dict(moe_experts=8), dict(quant_format="gptq"), dict(heads=8)):
        assert native.select_kernel_profile(d, replace(cfg, **compatible), False) == profile
    for bad in (dict(group_size=64), dict(quant_format=""), dict(head_dim=64), dict(width=520), dict(ffn=800)):
        assert native.select_kernel_profile(d, replace(cfg, **bad), False) == legacy
    d.sm_count += 1
    assert native.select_kernel_profile(d, cfg, False, profile) == legacy
    d.sm_count, d.compute_minor = sms, 0
    assert native.select_kernel_profile(d, cfg, False) == "p4"


def test_adapter_resolves_before_load(tmp_path):
    import json

    (tmp_path/"config.json").write_text(json.dumps(_config()))
    with patch.object(native, "Driver", BatchDriver), patch.object(BatchDriver, "sm_count", 58, create=True), \
            patch.object(native, "load_weights", return_value={}) as load, closing(
                adapter.create_serve_engine(tmp_path, tokenizer=SimpleNamespace(vocab_size=37, eos_token_ids=()),
                                            attn_splits_override={3: 16})) as engine:
        assert load.call_args.args[0].kernel_profile == "p48_l4"
        with engine.episode(1, 4, batch_size=3, awq_mode="h2_w") as ep:
            assert ep.attention_splits == 16


def test_b2_pair_comparison():
    c = adapter._layout(_config())
    w = dict.fromkeys(c.shapes, 1024) | {"freq": 2048}
    with ExitStack() as stack:
        d = BatchDriver(stack)
        d.sm_count, d.kernel_profile, d.launch = 58, "p48_l4", Mock()
        with closing(native.BatchEpisode(d, c, w, 2, 1, 37, 2, awq_mode="h2_w")) as ep:
            ep._record()
            names = [call.args[0] for call in d.launch.call_args_list]
            assert "awq_panel_gemm_qkv_h2_w_b2" in names and "attention_decode_gqa_db" in names
            assert "tmma_partial" not in ep.buf and not any(k.endswith(".w_mma") for k in w)


def test_b1_attention_splits_match_launch():
    cfg = adapter._layout(_config())
    weights = dict.fromkeys(cfg.shapes, 1024) | {"freq": 2048}
    with ExitStack() as stack:
        d = BatchDriver(stack)
        d.sm_count, d.kernel_profile, d.launch = 58, "p48_l4", Mock()
        with closing(native.BatchEpisode(d, cfg, weights, 640, 1, 37, 1)) as ep:
            ep._record()
            launch = next(c.args for c in d.launch.call_args_list if c.args[0] == "attention_decode_fast")
            assert ep.dispatch["qkv"].attn_splits == 8
            assert ep.attention_splits == launch[-1][-1] == 5
        d.launch.reset_mock()
    with ExitStack() as stack:
        d = BatchDriver(stack)
        d.sm_count, d.kernel_profile, d.pair_packed = 58, "p48_l4", True
        d.sync, d.launch, d.wipe = Mock(), Mock(), Mock()
        d.alloc = Mock(return_value=0x10000)
        with closing(native.BatchEpisode(d, cfg, weights, 64, 1, 37, 32, kv_splits=1,
                                         attn_splits_override={1: 16})) as ep:
            d.launch.reset_mock()
            ep._record()
            launch = next(c.args for c in d.launch.call_args_list if c.args[0] == "attention_decode_gqa_db")
            assert ep.dispatch["qkv"].attn_splits == 1
            assert ep.attention_splits == launch[-1][-1] == 1


_BATCHES = (1, 2, 3, 4, 6, 8, 12, 16, 32, 64)


def test_split_k_scratch_offsets_use_size_t():
    src = native._source(128, False, pair_packed=True, kernel_profile="p48_l4")
    src = "".join(src.split())
    assert "partial[((size_t(plane)*SK+sp)*BM+m)*size_t(width)+size_t(offset)+size_t(r)]=y" in src
    assert "size_tidx=size_t(blockIdx.x)*blockDim.x+threadIdx.x" in src
    assert "size_tstride=size_t(BM)*size_t(width)" in src
    assert "partial[size_t(s)*stride+idx]" in src
    assert "partial[size_t(SK+s)*stride+idx]" in src


@pytest.mark.parametrize("profile", ["p48_mig", "p48_l4"])
def test_source_and_dispatch(profile):
    assert decode.BATCHES == (1, 4, 16, 64) and wave.EXTENDED_BATCHES == _BATCHES
    src = native._source(128, False, pair_packed=True, kernel_profile=profile)
    names = decode.kernel_names(profile)
    for b in (4, 16, 64):
        kg = decode.mma_geometry_2d(b, "qkv", profile)[2]
        assert wave.tmma_smem_bytes(b, kg) <= 34816
    assert set(wave.kernel_names(profile)) <= set(names)
    assert all(f"void {name}(" in src for name in wave.kernel_names(profile))
    assert {"attention_decode_gqa_db", "merge_fast", "repack_pair_to_mma", "rmsnorm_fast", "rmsnorm",
            "qknorm_rope_kv_append", "argmax_fast", "argmax_finish"} <= set(names)
    assert "atomicAdd" not in src and "NO_DQ" not in src
    for token in ("ld.global.cs.nc.v4.u32", "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
                  "__hsub2(biased_digits(word),zero)", "0x64006400u", "if(start<groups)",
                  "if(g>=groups) continue", "if(base+stride<groups)", "for(int s=0;s<SK;++s)"):
        assert token in src
    mig = profile == "p48_mig"
    splits = (8, 4, 4, 4, 2, 2, 1, 1, 1, 1) if mig else (8, 8, 8, 8, 4, 4, 2, 2, 1, 1)
    for batch, attn, sk in zip(_BATCHES, splits, (1, 4, 4, 4, 4, 4, 4, 4, 1, 1)):
        warps = 8 if batch >= 32 or (mig and batch == 8) else 4
        nt = 1
        kg = 2 if 1 < batch < 32 else 1
        for op in wave.EPILOGUES:
            p = wave.dispatch(profile, batch, op)
            assert p.name in names
            assert (p.warps, p.nt_w, p.kg, p.split_k, p.attn_splits) == (warps, nt, kg, sk, attn)
            assert p.use_double_buf_gqa == p.use_tmma == (batch > 1)
            assert wave.tmma_smem_bytes(batch, kg) <= 34816
            assert p.attention_bytes(32) == (528*batch*32*attn if attn > 1 else 0)
            if batch == 1:
                assert p.attention(32, 8) == ("attention_decode_fast", 256, 256)
            else:
                assert p.attention(32, 8) == ("attention_decode_gqa_db", batch*8*attn, 128)
                assert p.name in names and (p.reduction in names) == (sk > 1)
            cols = {"qkv": 6144, "residual": 4096, "gate_up": 8192,
                    "gate_up_swiglu": 8192 if sk > 1 else 4096}[op]
            assert p.grid(4096, 1024) == (sk*cols//(warps*(16*nt if batch > 1 else 4)), warps*32)
            assert p.partial_bytes(4096, 1024) == (4*sk*batch*cols if sk > 1 else 0)
        if batch in (4, 16):
            assert p.partial_bytes(12288) == batch*384*1024
        for s in (1, 2, 4, 8, 16):
            assert wave.dispatch(profile, batch, "qkv", {batch: s}).attn_splits == s
    with pytest.raises(FrozenInstanceError):
        p.warps = 1
    with pytest.raises(AssertionError):
        wave.tmma_smem_bytes(64, 2)
    with pytest.raises(ValueError):
        wave.dispatch(profile, 3, "qkv", {3: 3})


@pytest.mark.parametrize("batch", _BATCHES)
@pytest.mark.parametrize("device,profile", list(wave.DEVICES.items()))
def test_capture_and_arena(batch, device, profile):
    cfg = adapter._layout(_config())
    weights = dict.fromkeys(cfg.shapes, 0x1000) | {"freq": 0x2000}
    with ExitStack() as stack:
        d = BatchDriver(stack)
        d.compute_major, d.compute_minor, d.sm_count = device
        d.pair_packed, d.kernel_profile = True, profile
        d.sync, d.launch, d.wipe = Mock(), Mock(), Mock()
        d.alloc = Mock(return_value=0x10000)
        with closing(native.BatchEpisode(d, cfg, weights, 64, 1, 37, batch, kv_splits=1,
                                         attn_splits_override={batch: 16} if batch > 1 else None)) as ep:
            assert sum(k.endswith("w_mma") for k in weights) == (7 if batch > 1 else 0)
            d.launch.reset_mock()
            ep._run(1, seq=batch-1)
            prompt = {call.args[0]: call.args for call in d.launch.call_args_list}
            assert "awq_panel_gemv_qkv_h2_w" in prompt and prompt["attention_decode_fast"][-1][-1] == 1
            d.launch.reset_mock()
            before = d.alloc.call_count
            d.capture(ep._record, ep.owner)
            assert d.alloc.call_count == before and d.captures == 1
            calls = [call.args for call in d.launch.call_args_list]
            assert all(call[0] in native._BASE_KERNELS + decode.kernel_names(profile) for call in calls)
            p = ep.dispatch["qkv"]
            expected_attn = ("attention_decode_fast", cfg.heads, 256) if batch == 1 else p.attention(cfg.heads, cfg.kv_heads)
            assert expected_attn in [c[:3] for c in calls]
            assert ep.buf["logits"]-ep.buf["parts"] >= max(p.attention_bytes(4), 8*4*528)
            scratch = 4*batch*p.split_k*2*cfg.ffn if p.split_k > 1 else 0
            if batch == 4:
                scratch = 0 if profile == "p48_mig" else 4*batch*4*(512+2*128)
            assert ("tmma_partial" in ep.buf) == bool(scratch)
            if scratch:
                assert ep.base+ep.size-ep.buf["tmma_partial"] == scratch
            if batch > 1:
                separate = ep.profile.separate_gate_up("mma", batch)
                assert any(c[0] == "swiglu" for c in calls) == separate
                ops = [("qkv", 512), ("residual", 512),
                       ("gate_up" if separate else "gate_up_swiglu", 768), ("residual", 512)]
                projections = [i for i, c in enumerate(calls) if c[0].startswith("tmma_") and "reduce" not in c[0]]
                assert len(projections) == len(ops)
                for i, (op, n) in zip(projections, ops):
                    proj = ep.tmma_plans[op, n, calls[i][-1][1]]
                    assert calls[i][:3] == (proj.name, *proj.grid(n, 128))
                    assert calls[i][3][-1] == ep.buf.get("tmma_partial")
                    if proj.reduction:
                        assert calls[i+1] == (proj.reduction, *proj.reduce_grid(n, 128), *calls[i][3:])
                expected = (0 if profile == "p48_mig" else 3) if batch == 4 else (4 if p.split_k > 1 else 0)
                assert sum("splitk_reduce" in c[0] for c in calls) == expected
        d.wipe.assert_called_once_with(ep.base, ep.size)


def test_head_tails():
    for batch in range(1, 65):
        kernel, tiles, arg = decode.head_geometry(batch)
        tile = 16 if kernel.endswith("b16") else 4
        rows = [t*tile+m for t in range(tiles) for m in range(tile)
                if kernel != "gemv_batch_tail" or t*tile+m < arg]
        assert rows == list(range(batch))
    assert "valid && m<rows" in decode._DOT and "if(m<rows) logits" in decode._PROJECTION


def test_local_bytes_telemetry():
    with ExitStack() as stack:
        d = _telemetry_driver(stack)
        d.functions["tmma_qkv_b4"] = 1234
        ep = SimpleNamespace(driver=d, cfg=adapter._layout(_config()), _gemm=None,
                             _record=lambda: d.launch("tmma_qkv_b4", 1, 128, ()))
        report = bench._profile(ep, False, True)
        attrs = report["kernel_attributes"]["tmma_qkv_b4"]
        assert attrs["local_size_bytes"] == attrs["local_bytes"] == report["non_zero_local_bytes"] == 0
        d.functions.clear()
        assert bench._profile(ep, False, True)["non_zero_local_bytes"] is None


def _matrix(rng, n, k, cancel=False):
    groups = k//128
    q = rng.integers(16, size=(k, n), dtype=np.uint32)
    z = rng.integers(16, size=(groups, n), dtype=np.uint32)
    z[0, :16] = np.arange(16)
    if cancel:
        q[16] = q[0]
        q[0, ::2] = q[16, ::2] = z[0, ::2]
    sc = rng.uniform(.0001, .003, size=z.shape).astype(np.float16)
    bias = rng.normal(0, .1, size=n).astype(np.float16)
    shifts = np.array(native._AWQ_SHIFTS, np.uint32)*4

    def interleave(a):
        return (a.reshape(len(a), -1, 8) << shifts).sum(-1, dtype=np.uint32)

    def unpack(a):
        return ((a[..., None] >> shifts) & 15).reshape(len(a), n)

    raw = interleave(q), interleave(z), sc
    # repack_awq_pair: uint4[panel, K/8], one word per output.
    digits = unpack(raw[0]).reshape(k//8, 8, n//4, 4).transpose(2, 0, 3, 1)
    pair = (digits << shifts).sum(-1, dtype=np.uint32).copy()
    zeros = unpack(raw[1]).reshape(groups, -1, 4).transpose(1, 0, 2).astype(np.uint8, order="C")
    scales = sc.reshape(groups, -1, 4).transpose(1, 0, 2).copy()
    # repack_pair_to_mma: gather four successive K8 chunks into each
    # component c of the lane's uint4, then separate adjacent digits by 16 bits.
    direct = np.zeros((n//8, groups, 32, 4), np.uint32)
    for lane in range(32):
        row, p = divmod(lane, 4)
        words = pair[row//4::2, :, row%4].reshape(n//8, groups, 4, 4)
        for j in range(4):
            word = words[..., j]
            lo, hi = (word >> (4*p)) & 15, (word >> (4*(p+4))) & 15
            direct[:, :, lane] |= (lo << (4*j)) | (hi << (16+4*j))
    dense = (q.astype(np.float64)-z.repeat(128, 0))*sc.repeat(128, 0)
    return (direct, zeros, scales, bias), dense, (raw, pair, q, z)


def _fragments(x, matrix, kg, sk):
    """Rebuild the PTX A/B registers, execute K16 products and scatter C registers."""
    w, z, sc, _ = matrix
    batch, k = x.shape
    n, groups, nb = len(w)*8, k//128, (batch+7)//8
    lane = np.arange(32)
    row, pair = lane//4, lane%4
    partial = np.full((sk, batch, n), np.nan, np.float32)
    xs = np.full((batch, 68), 0xffffffff, np.uint32)
    for split in range(sk):
        for nt in range(n//16):
            sums = np.zeros((nb, 32, 4), np.float32)
            for base in range(split*kg, groups, sk*kg):
                for g in range(base, min(groups, base+kg)):
                    xs[:, :64] = x[:, 128*g:128*g+128].view(np.uint32)
                    acc = np.zeros_like(sums)
                    a = np.empty((16, 16), np.float32)
                    b = np.zeros((nb, 8, 16), np.float32)
                    for step in range(8):
                        for half in range(2):
                            off = ((2*nt+half)*groups+g)*32+lane
                            word = w.reshape(-1, 4)[off, step//2]
                            panel = 4*nt+2*half+row//4
                            zero = z[panel, g, row%4].astype(np.uint16)
                            for high in range(2):
                                # a0/a1 select N halves, a2/a3 add eight to K.
                                sh = 8*(step%2)+4*high
                                bits = ((word >> sh) & 0x000f000f) | 0x64006400
                                digits = bits.view(np.float16).reshape(32, 2)
                                centered = digits - (0x6400+zero).view(np.float16)[:, None]
                                a.reshape(16, 8, 2)[row+8*half, pair+4*high] = centered
                        for j in range(nb):
                            valid = 8*j+row < batch
                            for high in range(2):
                                # b0 and b1 use the padded SMEM stride and the same K pairs.
                                u = (8*j+row[valid])*68+step*8+pair[valid]+4*high
                                frag = xs.ravel()[u].view(np.float16).reshape(-1, 2)
                                b[j].reshape(8, 8, 2)[row[valid], pair[valid]+4*high] = frag
                        c = b @ a.T
                        for i in range(4):
                            acc[:, :, i] += c[:, 2*pair+i%2, row+8*(i//2)]
                    for i in range(4):
                        scale = sc[4*nt+2*(i//2)+row//4, g, row%4]
                        # One FP32 rounding after the product and addition.
                        sums[:, :, i] = acc[:, :, i].astype(np.float64)*scale+sums[:, :, i]
            for j in range(nb):
                for i in range(4):
                    m, col = j*8+2*pair+i%2, 16*nt+row+8*(i//2)
                    live = m < batch
                    partial[split, m[live], col[live]] = sums[j, live, i]
    assert np.isfinite(partial).all()
    return partial


def _epilogue(op, values, matrices, residual):
    if op == "residual":
        return [(residual.astype(np.float32)+(values[0].astype(np.float16).astype(np.float32)
                                              + matrices[0][3])).astype(np.float16)]
    rounded = [(v.astype(np.float16)+m[3]).astype(np.float32) for v, m in zip(values, matrices)]
    if op == "gate_up_swiglu":
        g, u = rounded
        return [(g/(1+np.exp(-g))*u).astype(np.float16)]
    return [v.astype(np.float16) for v in rounded]


@pytest.mark.parametrize("batch", _BATCHES)
@pytest.mark.parametrize("sk", (1, 2, 4))
def test_lane_abi_and_exclusive_split_k(batch, sk):
    rng = np.random.default_rng(101+batch)
    k = 5*128
    x = rng.normal(0, .2, (batch, k)).astype(np.float16)
    x[0, [0, 16]] = [500, -500]  # equal digits across two K16 steps
    x[-1, 133] = 91              # isolated outlier in a different scale group
    kg = 1 if batch >= 32 else 2
    matrices, dense, _ = zip(*(_matrix(rng, 32, k, cancel=True) for _ in range(3)))
    planes = [_fragments(x, m, kg, sk) for m in matrices]
    reference = [x.astype(np.float64) @ a for a in dense]
    residual = rng.normal(size=(batch, 32)).astype(np.float16)
    for op, count in (("qkv", 3), ("residual", 1), ("gate_up_swiglu", 2), ("gate_up", 2)):
        fused = op == "gate_up_swiglu"
        if sk == 1:
            values = [p[0] for p in planes[:count]]
        else:
            shape = (2 if fused else 1, sk, batch, 32 if fused else 32*count)
            scratch = np.full(shape, np.nan, np.float32)
            for i in range(count):
                if fused:
                    scratch[i] = planes[i]
                else:
                    scratch[0, :, :, 32*i:32*(i+1)] = planes[i]
            assert np.isfinite(scratch).all()
            if sk == 4 and kg == 2:
                assert not scratch[:, -1].any()
            result = np.zeros((shape[0], batch, shape[-1]), np.float32)
            for s in range(sk):
                result += scratch[:, s]
            values = result if fused else np.split(result[0], count, axis=-1)
        for actual, expected in zip(values, reference):
            assert np.max(np.abs(actual-expected)) < .001
        got = _epilogue(op, values, matrices, residual)
        ref = _epilogue(op, reference[:count], matrices, residual)
        assert np.isfinite(got).all() and np.max(np.abs(np.array(got)-ref)) < .01


# Run selected production specializations too. The existing host shims replace
# the PTX instructions and CTA barriers, leaving the indexing and stores intact.
_CASES = (("p48_mig", 3, "qkv"), ("p48_l4", 16, "qkv"),
          ("p48_mig", 4, "gate_up_swiglu"), ("p48_l4", 6, "residual"),
          ("p48_mig", 12, "gate_up"), ("p48_l4", 32, "gate_up"),
          ("p48_mig", 64, "gate_up_swiglu"))


@pytest.fixture(scope="module")
def projections(tmp_path_factory):
    entries = []
    calls = []
    for i, (profile, batch, op) in enumerate(_CASES):
        p = wave.dispatch(profile, batch, op)
        source = dict(wave._entries(profile))
        entries.append(source[p.name])
        if p.reduction:
            entries.append(source[p.reduction])
        calls.append(f"case {i}: kernel={p.name}; reduce={p.reduction or 'nullptr'}; break;")
    src = (_HOST_SHIM + _MMA_HOST + decode._PROJECTION + decode._MMA + decode._REPACK_DIRECT_MMA
           + wave._TMMA + "\n".join(entries) + _LAUNCH.split('extern "C"')[0] + r"""
extern "C" void repack(uint4* src,uint4* dst,int n,int groups) {
    blockIdx.x=0;
    for(threadIdx.x=0;threadIdx.x<n/8*groups*32;++threadIdx.x)
        repack_pair_to_mma(src,dst,n,groups);
}
extern "C" void logits_tail(uint4* x,uint4* w,float* y,int batch) {
    // One vocabulary entry uses only warp zero.
    launch((batch+3)/4,32,[=] { gemv_batch_tail(x,w,y,1,256,batch); });
}
extern "C" void run(int index,int blocks,int threads,int reductions,TMMA_ARGS) {
    decltype(&tmma_qkv_b3) kernel=nullptr, reduce=nullptr;
    switch(index) {
""" + "\n".join(calls) + r"""
    }
    auto invoke=[&] {
        kernel(x,w0,z0,s0,b0,w1,z1,s1,b1,w2,z2,s2,b2,y0,y1,y2,partial,N,K,KV);
    };
    launch(blocks,threads,invoke);
    if(reduce) {
        kernel=reduce;
        blockDim.x=256;
        for(blockIdx.x=0;blockIdx.x<reductions;++blockIdx.x)
            for(threadIdx.x=0;threadIdx.x<256;++threadIdx.x) invoke();
    }
}
""")
    lib = _compile(tmp_path_factory.mktemp("wave48")/"tmma.so", src)
    lib.pack.argtypes = [ct.c_void_p]*6 + [ct.c_int]*2
    lib.repack.argtypes = [ct.c_void_p]*2 + [ct.c_int]*2
    lib.logits_tail.argtypes = [ct.c_void_p]*3 + [ct.c_int]
    lib.logits_tail.restype = None
    lib.run.argtypes = [ct.c_int]*4 + [ct.c_void_p]*17 + [ct.c_int]*3
    lib.pack.restype = lib.repack.restype = lib.run.restype = None
    return lib


@pytest.mark.parametrize("batch", [2, 3, 6, 17, 63])
def test_masked_head(projections, batch):
    x = np.arange(1, batch+1, dtype=np.float16)[:, None].repeat(256, axis=1)
    w = np.ones(256, np.float16)
    y = np.full(batch+4, np.nan, np.float32)
    projections.logits_tail(*_ptrs(x, w, y), batch)
    np.testing.assert_array_equal(y[:batch], 256*np.arange(1, batch+1))
    assert np.isnan(y[batch:]).all()


def _ptrs(*args):
    return [a.ctypes.data if a is not None else None for a in args]


def test_bitwise_layout(projections):
    n, k = 48, 7*128
    (wt, zt, st, _), _, (raw, pair, q, z) = _matrix(np.random.default_rng(916), n, k)
    panel = np.empty_like(pair)
    zeros, scales = np.empty(zt.shape, np.uint8), np.empty_like(st)
    direct = np.empty_like(wt)
    projections.pack(*_ptrs(*raw, panel, zeros, scales), n, k)
    projections.repack(*_ptrs(panel, direct), n, k//128)
    for actual, expected in ((panel, pair), (direct, wt), (zeros, zt), (scales, st)):
        assert actual.tobytes() == expected.tobytes()
    np.testing.assert_array_equal(zeros.transpose(1, 0, 2).reshape(z.shape), z)
    assert scales.transpose(1, 0, 2).tobytes() == raw[2].tobytes()
    for lane in range(32):
        for step in range(8):
            for half in range(2):
                for digit in range(2):
                    shift = 8*(step%2)+4*half+16*digit
                    recovered = (direct[:, :, lane, step//2] >> shift) & 15
                    offset = 16*step+8*half+2*(lane%4)+digit
                    np.testing.assert_array_equal(recovered.T, q[offset::128, lane//4::8])


@pytest.mark.parametrize("case", _CASES)
def test_production_tmma(projections, case):
    profile, batch, op = case
    p = wave.dispatch(profile, batch, op)
    n, kv, k = 48, 16, 5*128
    rng = np.random.default_rng(907+batch)
    widths = (n, kv, kv) if op == "qkv" else (n,) if op == "residual" else (n, n)
    packed, dense, _ = zip(*(_matrix(rng, cols, k) for cols in widths))
    args = [np.ascontiguousarray(a) for m in packed for a in m]
    args += [None]*(12-len(args))
    x = rng.normal(size=(batch, k)).astype(np.float16)
    residual = rng.normal(size=(batch, n)).astype(np.float16)
    reference = _epilogue(op, [x.astype(np.float64) @ w for w in dense], packed, residual)
    first = None
    for poison in (np.nan, -9876.):
        outputs = [np.full_like(y, np.nan) for y in reference]
        if op == "residual":
            outputs[0][:] = residual
        partial = np.full(p.partial_bytes(n, kv)//4, poison, np.float32) if p.reduction else None
        projections.run(_CASES.index(case), *p.grid(n, kv), p.reduce_grid(n, kv)[0],
                        *_ptrs(x, *args, *outputs, *([None]*(3-len(outputs))), partial), n, k, kv)
        if partial is not None:
            assert np.isfinite(partial).all() and not (partial == poison).any()
            if p.split_k == 4 and p.kg == 2:
                planes = 2 if op == "gate_up_swiglu" else 1
                assert not partial.reshape(planes, 4, batch, -1)[:, -1].any()
        for actual, expected in zip(outputs, reference):
            assert np.max(np.abs(actual.astype(float)-expected)) < .01
        bits = [a.tobytes() for a in outputs]
        if first is not None:
            assert bits == first
        first = bits


@pytest.fixture(scope="module")
def gqa(tmp_path_factory):
    point = decode._POINTWISE
    src = (_ATTN_HOST + decode._LOAD[decode._LOAD.index("__device__ __forceinline__ float2 pair_float"):]
           + point[point.index("__device__ __forceinline__ float sum16"):point.index('extern "C" __global__ void qknorm')]
           + decode._ATTENTION + wave._GQA + _LAUNCH.split('extern "C"')[0] + r"""
extern "C" void attention_host(uint4* q,uint4* k,uint4* v,int* slot,uint4* out,SoftmaxPart* parts,
                               int batch,int kv,int cap,int splits) {
    launch(batch*kv*splits,128,[=] {
        attention_decode_gqa_db(q,k,v,slot,out,parts,kv*4,kv,cap,splits);
    });
    if(splits>1) launch(batch*kv*4,16,[=] { merge_fast(parts,slot,out,kv*4,splits); });
}
""")
    lib = _compile(tmp_path_factory.mktemp("gqa48")/"gqa.so", src)
    lib.attention_host.argtypes = [ct.c_void_p]*6 + [ct.c_int]*4
    lib.attention_host.restype = None
    return lib


def test_attention_source():
    assert wave.GQA_SMEM_BYTES == 20608
    for token in ("cp.async.ca.shared.global", "valid ? 16 : 0", "cp.async.commit_group",
                  "cp.async.wait_group 0", "__syncthreads()", "tiles[buf^1]", "if(valid<=0) continue",
                  "if(split>=active) return", "expf(scores[j]-next)", "combine(tmp+index"):
        assert token in wave._GQA
    assert "exp2" not in wave._GQA


@pytest.mark.parametrize("length", [1, 7, 15, 16, 17, 33, 1024])
def test_online_softmax(length):
    rng = np.random.default_rng(length)
    q = rng.normal(size=(4, 128))
    k, v = rng.normal(size=(2, length, 128))
    scores = (q @ k.T)/np.sqrt(128.)
    weights = np.exp(scores-scores.max(axis=1, keepdims=True))
    ref = (weights/weights.sum(axis=1, keepdims=True)) @ v

    def merge(parts):
        peaks, masses, nums = map(np.stack, zip(*parts))
        peak = peaks.max(axis=0)
        rescale = np.exp(peaks-peak)
        return peak, (masses*rescale).sum(axis=0), (nums*rescale).sum(axis=0)

    for splits in wave.ATTENTION_SPLITS:
        parts = []
        for indices in np.array_split(np.arange(length), min(splits, length)):
            halves = []
            for offset in (0, 8):
                state = None
                for t in range(offset, len(indices), 16):
                    tile = indices[t:t+8]
                    peak = scores[:, tile].max(axis=1, keepdims=True)
                    p = np.exp(scores[:, tile]-peak)
                    block = peak, p.sum(axis=1, keepdims=True), p @ v[tile]
                    state = block if state is None else merge([state, block])
                if state is not None:
                    halves.append(state)
            parts.append(merge(halves))
        _, mass, num = merge(parts)
        np.testing.assert_allclose(num/mass, ref, atol=2e-14, rtol=1e-13)


@pytest.mark.parametrize("length,splits", [(1, 8), (7, 1), (15, 2), (16, 1), (17, 1), (33, 1), (1024, 16)])
def test_production_gqa(gqa, length, splits):
    rng = np.random.default_rng(471)
    batch = kv = 1 if length == 1024 else 2
    cap = length
    q = rng.normal(size=(batch, 4*kv, 128)).astype(np.float16)
    k, v = rng.normal(size=(2, batch, kv, cap, 128)).astype(np.float16)
    slot = np.array([[0, length-1], [0, min(2, length-1)]], np.int32)
    k[1:, :, 3:] = v[1:, :, 3:] = np.nan
    result = np.full_like(q, np.nan)
    parts = np.full((batch, 4*kv, splits, 132), np.nan, np.float32)
    gqa.attention_host(*_ptrs(q, k, v, slot, result, parts), batch, kv, cap, splits)
    for b, size in enumerate(slot[:batch, 1]+1):
        if splits == 1:
            assert np.isnan(parts[b]).all()
        else:
            assert np.isnan(parts[b, :, size:]).all()
        for head in range(4*kv):
            scores = k[b, head//4, :size].astype(float) @ q[b, head] / np.sqrt(128.)
            weights = np.exp(scores-scores.max())
            ref = (weights/weights.sum()) @ v[b, head//4, :size]
            np.testing.assert_allclose(result[b, head], ref, rtol=.0005, atol=2e-6)


def test_moe_receipts():
    c = SimpleNamespace(layers=48, width=2048, heads=32, kv_heads=4, head_dim=128, moe_experts=128,
                        moe_top_k=8, moe_ffn=768, shapes={"lm_head.weight": (151669, 2048)})
    common, expert, head = 10403840, 2433024, 2*2048*151669
    legacy = dict(is_moe=True, num_experts=128, num_experts_per_tok=8, router_readbacks=0,
                  active_bytes_per_step=48*(common+8*expert)+head,
                  total_weight_bytes=48*(common+128*expert)+head)
    assert pure_moe.byte_counts(c, 151669) == legacy
    assert bench._bytes(c, 151669) == legacy["active_bytes_per_step"]
    for b, unique, gb in ((1, 8., 2.156), (4, 29.123, 4.924), (16, 82.423, 12.357), (64, 125.942, 22.271)):
        positions = [1023]*b
        info = pure_moe.byte_counts(c, 151669, batch=b, positions=positions)
        assert info["expected_active_experts"] == pytest.approx(unique, abs=.0005)
        assert info["routing_mode"] == "expected_unique" and info["router_readbacks"] == 0
        assert info["common_bytes"] == 48*common and info["lm_head_bytes"] == head
        assert info["expert_bytes"] == pytest.approx(expert*48*info["expected_active_experts"])
        assert info["kv_bytes"] == 4*48*4*128*1024*b
        assert info["total_bytes"]/1e9 == pytest.approx(gb, abs=.0005)
        assert info["total_bytes"] == info["active_bytes_per_step"] == bench._bytes(
            c, 151669, batch=b, positions=positions)
    counts = [8, 9, 10]*16
    info = pure_moe.byte_counts(c, 151669, batch=2, positions=[0, 7], expert_counts=counts)
    assert info["expert_bytes"] == expert*sum(counts) and info["kv_bytes"] == 4*48*4*128*9
    assert info["routing_mode"] == "exact_traced" and info["router_readbacks"] == 0
    assert bench._bytes(c, 151669, batch=2, positions=[0, 7], expert_counts=counts) == info["total_bytes"]
    c.moe_top_k = 128
    info = pure_moe.byte_counts(c, 151669, batch=4)
    assert info["expected_active_experts"] == 128 and info["kv_bytes"] == 4*48*4*128*4


def test_strict_parity():
    tokens = list(range(16))
    ref = (tokens, [0., 0.], [0., 0.])
    assert bench._compare(ref, (tokens, [0., .01], [.001, 0.]))["parity_ok"]
    for bad in ([np.nan, 0.], [np.inf, 0.], [0., .01001], [.1, .1]):
        for candidate in ((tokens, bad, ref[2]), (tokens, ref[1], bad)):
            check = bench._compare(ref, candidate)
            assert not check["parity_ok"] and check["finite"] == np.isfinite(bad).all()
    for ids in (tokens[:-1], tokens[:-1]+[42]):
        assert not bench._compare(ref, (ids, *ref[1:]))["parity_ok"]
    assert not bench._compare((*ref, [0., 0.]), (*ref, [1., 0.]))["parity_ok"]
    with patch.object(bench, "_errors", return_value=dict(max_abs=.001, kl_mbits=.1)):
        assert not bench._compare(ref, ref)["parity_ok"]
