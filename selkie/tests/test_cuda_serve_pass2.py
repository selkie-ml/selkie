"""Host numeric and graph contracts for native CUDA decode."""
from contextlib import ExitStack, closing
import ctypes as ct
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from selkie.backends.cuda_cute import bench_pure_serve as bench, pure_decode as kernels
from selkie.backends.cuda_cute import pure_serve_engine as native, serve_adapter as cuda
from selkie.tests.test_zero_pytorch_serve import MockDriver, _blocked


def test_native_imports():
    _blocked("from selkie.backends.cuda_cute import bench_pure_serve, pure_decode\n")


_HOST_SHIM = r"""
#include <cmath>
#include <thread>
#include <barrier>
#include <cstring>
#define AWQ_PAIR 1
#define __global__
#define __shared__ static
#define __device__
#define __forceinline__ inline
constexpr int AWQ_GROUP=128;
using B=_Float16;
using __half=B;
struct uint4 { unsigned x,y,z,w; };
struct uint2 { unsigned x,y; };
struct float2 { float x,y; };
struct __half2 { B x,y; };
thread_local struct { int x; } threadIdx;
std::barrier sync_lanes(32);
unsigned __activemask() { return ~0u; }
template<class T> T __shfl_xor_sync(unsigned, T value, int step) {
    static T lanes[32];
    lanes[threadIdx.x]=value;
    sync_lanes.arrive_and_wait();
    T other=lanes[threadIdx.x^step];
    sync_lanes.arrive_and_wait();
    return other;
}
float warp_sum(float x) {
    for(int i=16;i;i>>=1) x+=__shfl_xor_sync(~0u,x,i);
    return x;
}
thread_local int reads;
uint4 stream_weight(const uint4* w) { ++reads; return *w; }
int idx;
int tid() { return idx; }
uint4 make_uint4(unsigned a,unsigned b,unsigned c,unsigned d) { return {a,b,c,d}; }
float q4_digit(unsigned w, unsigned z=0) { return float(w&15)-float(z); }
__half2 half_bits(unsigned bits) { __half2 v; memcpy(&v,&bits,4); return v; }
__half2 biased_digits(unsigned w) { return half_bits((w&0x000f000fu)|0x64006400u); }
__half2 __halves2half2(B a,B b) { return {a,b}; }
float2 __half22float2(__half2 a) { return {a.x,a.y}; }
float2 pair_float(uint4 a,int i) { return __half22float2(((__half2*)&a)[i]); }
__half2 __hsub2(__half2 a,__half2 b) { return {B(a.x-b.x),B(a.y-b.y)}; }
__half2 __hadd2(__half2 a,__half2 b) { return {B(a.x+b.x),B(a.y+b.y)}; }
__half2 __hfma2(__half2 a,__half2 b,__half2 c) {
    return {B(fmaf(a.x,b.x,c.x)),B(fmaf(a.y,b.y,c.y))};
}
""" + native._AWQ_PANEL.replace("AWQ_SHIFTS", ",".join(map(str, native._AWQ_SHIFTS))) + kernels._DOT


def test_panel_math(tmp_path):
    """Run the device dot loops with 32 host lanes, including subgroup shuffles."""
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("needs host C++")
    source = _HOST_SHIM + r"""
extern "C" void pack(unsigned* src,uint4* w,unsigned* z,uint2* sc,uint4* out,int k) {
    for(idx=0;idx<k/4;++idx) repack_awq_pair(src,w,8,k/8,0);
    for(idx=0;idx<k/4;++idx) expand_awq_panel(w,z,sc,out,8,k);
}
template<int BM> int batch_dot(uint4* x,Matrix w,float* y,int k) {
    std::thread threads[32];
    int counts[32];
    for(int i=0;i<32;++i) threads[i]=std::thread([=,&counts] {
        threadIdx.x=i;
        float sums[1][BM][4]={};
        Matrix mat[1]={w};
        multiply<BM,H2_W>(x,mat,0,k,0,1,sums);
        counts[i]=reads;
        if(!i) memcpy(y,sums,sizeof(sums));
    });
    int count=0;
    for(int i=0;i<32;++i) { threads[i].join(); count+=counts[i]; }
    return count;
}
extern "C" int batch(uint4* x,uint4* w,unsigned* z,uint2* sc,float* y,int k,int bm) {
    Matrix mat={w,z,sc,nullptr};
    if(bm==1) return batch_dot<1>(x,mat,y,k);
    if(bm==4) return batch_dot<4>(x,mat,y,k);
    return batch_dot<16>(x,mat,y,k);
}

template<int MODE> void run(const uint4* x, Matrix w, float* y, int k) {
    std::thread threads[32];
    for(int i=0;i<32;++i) threads[i]=std::thread([=] {
        threadIdx.x=i;
        float s[2][4][MODE==DENSE ? 1 : 4]={};
        Matrix mat[2]={w,w};
        mat[0].w+=k/8;
        if constexpr(MODE!=DENSE) {
            mat[0].zeros+=k/128;
            mat[0].scales+=k/128;
        }
        multiply<4,MODE,2>(x,mat,0,k,0,1,s);
        if(!i) memcpy(y,s,sizeof(s));
    });
    for(auto& t:threads) t.join();
}
extern "C" void test(uint4* x,uint4* w,unsigned* z,uint2* sc,float* y,int k,int mode) {
    Matrix mat={w,z,sc,nullptr};
    void (*f[])(const uint4*,Matrix,float*,int)={run<DENSE>,run<BASELINE>,run<FP32_HOIST>,
        run<H2_W>,run<H2>,run<H2_ROW>};
    f[mode](x,mat,y,k);
}
"""
    path = tmp_path / "dot.so"
    subprocess.run([compiler, "-x", "c++", "-std=c++20", "-pthread", "-O2", "-fno-strict-aliasing",
                    "-shared", "-fPIC", "-o", path, "-"], input=source, text=True, check=True)
    lib = ct.CDLL(str(path))
    run = lib.test
    lib.pack.argtypes = [ct.c_void_p]*5 + [ct.c_int]
    lib.pack.restype = None
    lib.batch.argtypes = [ct.c_void_p]*5 + [ct.c_int]*2
    run.argtypes = [ct.c_void_p]*5 + [ct.c_int]*2
    run.restype = None
    rng = np.random.default_rng(19)
    # An odd final group exercises zero padding in the half-warp reduction.
    k = 2176
    x = rng.integers(-2, 3, (4, k)).astype(np.float16)
    q = rng.integers(0, 16, (2, k//8, 4, 8), dtype=np.uint32)
    z = rng.integers(0, 16, (2, k//128, 4), dtype=np.uint8)
    z[1, 0] = [0, 15, 1, 14]
    sc = rng.integers(1, 10, z.shape).astype(np.float16)/np.float16(32)
    shifts = 4*np.array(native._AWQ_SHIFTS, np.uint32)
    w = np.empty(q.shape[:-1], np.uint32)
    digits = q.transpose(0, 1, 3, 2).reshape(2, k, 4).astype(np.float32)
    expected = (digits-z.repeat(128, 1))*sc.repeat(128, 1)
    src = (digits.transpose(1, 0, 2).reshape(k, 8).astype(np.uint32) << shifts).sum(-1, dtype=np.uint32)
    expanded = np.empty((8, k), np.float16)
    lib.pack(*(a.ctypes.data for a in (src, w, z, sc, expanded)), k)
    np.testing.assert_array_equal(w, (q << shifts).sum(-1, dtype=np.uint32))
    np.testing.assert_array_equal(expanded, expected.transpose(0, 2, 1).reshape(8, k))
    dense = rng.standard_normal((2, k)).astype(np.float16)
    for mode in range(6):
        y = np.empty((2, 4, 4 if mode else 1), np.float32)
        run(*(a.ctypes.data for a in (x, w if mode else dense, z, sc, y)), k, mode)
        target = x.astype(np.float32) @ (expected if mode else dense[:, :, None])[::-1]
        np.testing.assert_allclose(y, target, rtol=1e-6, atol=1e-5)

    # Fractional data exercises half2 rounding. Count the actual uint4 reads,
    # including the partial final group of eight.
    activations = rng.normal(size=(16, k)).astype(np.float16)

    def batch_dot(a):
        y = np.empty((len(a), 4), np.float32)
        count = lib.batch(*(v.ctypes.data for v in (a, w, z, sc, y)), k, len(a))
        assert count == k//8
        return y

    single = np.concatenate([batch_dot(row[None]) for row in activations])
    for bm in (4, 16):
        np.testing.assert_array_equal(batch_dot(activations[:bm]), single[:bm])


class BatchDriver(MockDriver):
    bf16 = False

    def pinned(self, size, owner):
        self.pin = ct.create_string_buffer(size)
        return ct.addressof(self.pin)

    def capture(self, record, owner):
        self.captures += 1
        before = len(self.ops)
        record()
        return self.ops[before:]

    def replay(self, graph):
        self.replays.append(graph)
        for name, pointers, dims in graph:
            self._output(name, pointers, dims)

    def launch(self, name, blocks, threads, pointers, dims=()):
        assert name in native._KERNELS
        super().launch(name, blocks, threads, pointers, dims)
        self._output(name, pointers, dims)

    @staticmethod
    def _output(name, pointers, dims):
        if name == "argmax":
            ct.c_int.from_address(pointers[1]).value = dims[0]-1
        elif name.startswith("gemv_batch"):
            n, _, tiles = dims
            batch = int(name.split("_b")[-1])*tiles
            np.ctypeslib.as_array((ct.c_float*(n*batch)).from_address(pointers[2]))[:] = np.tile(np.arange(n), batch)
        elif name == "argmax_finish":
            # All test fixtures have vocabulary 37.
            ct.c_int.from_address(pointers[1]).value = 36


def _model(awq=True):
    quant = dict(quant_method="awq", version="gemm", bits=4, group_size=128, zero_point=True)
    c = cuda._layout(dict(model_type="qwen3" if awq else "llama", hidden_size=512, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, intermediate_size=1024,
                          rms_norm_eps=1e-6, vocab_size=40, attention_bias=True, mlp_bias=True,
                          quantization_config=quant if awq else None))
    w = {name: (i+1)*256 for i, name in enumerate(c.shapes)}
    w["freq"] = 256
    return c, w


@pytest.mark.parametrize("batch", [1, 4, 16])
@pytest.mark.parametrize("awq", [True, False])
def test_batch_graph_and_wipe(batch, awq):
    c, w = _model(awq)
    with ExitStack() as stack:
        driver = BatchDriver(stack)
        with closing(native.BatchEpisode(driver, c, w, 16, 4, 37, batch, kv_splits=2,
                                         awq_mode="h2_w" if awq else None)) as ep:
            prompts = [[1]*(2+i%3) for i in range(batch)]
            positions = list(map(len, prompts))
            got = ep.prefill(prompts)
            np.testing.assert_array_equal(got, np.tile(np.arange(37), (batch, 1)))
            rope = [ptrs for name, ptrs, _ in driver.ops if name == "rope_kv_append"]
            for i, ptrs in enumerate(rope):
                seq, layer = divmod(i, c.layers)
                assert ptrs[3] == ep.buf["cache"] + (2*layer*batch+seq)*ep.stride
                assert ptrs[4] == ptrs[3]+batch*ep.stride
            tokens = list(range(batch))
            got = ep.step(tokens, positions, greedy=False)
            np.testing.assert_array_equal(got, np.tile(np.arange(37), (batch, 1)))
            assert list((ct.c_int*(2*batch)).from_address(ep.buf["slot"])) == [
                v for pair in zip(tokens, positions) for v in pair]
            assert ep.step(tokens, [p+1 for p in positions]).shape == (batch,)
            assert ep.step(tokens, positions, eager=True).shape == (batch,)
            assert driver.captures == 1 and len(driver.replays) == 2
            ops = [name for name, _, _ in ep.graph]
            separate = awq and batch > 1
            assert len(ops) == (8+separate)*c.layers+6
            assert ops.count("swiglu") == separate*c.layers
            assert ops.count("qknorm_rope_kv_append") == ops.count("attention_decode_fast") == c.layers
            assert ops[-2:] == ["argmax_fast", "argmax_finish"]
            assert "merge_fast" not in ops
            for op in kernels.EPILOGUES:
                if separate and op == "gate_up_swiglu":
                    op = "gate_up"
                name = kernels.linear_name("h2_w" if awq else None, op, batch if awq else min(batch, 4))
                assert ops.count(name) == (2 if op == "residual" else 1)*c.layers
            _, ptrs, dims = ep.graph[3]
            assert dims == (512, 512, 256, 1 if awq else max(1, batch//4), 2 if awq else 1)
            assert ptrs[4] == w["model.layers.0.self_attn.q_proj.bias"]
            assert ep.graph[-3][2][0] == (37 if batch == 1 else 128)
            with pytest.raises(ValueError):
                ep.step(tokens, [15]*batch)
            with pytest.raises(ValueError):
                ep.step([37]*batch, positions)
            assert any(driver.pin.raw)
        ep.close()
        assert driver.wipes == [ep.size] and not any(driver.pin.raw)
        with pytest.raises(RuntimeError, match="closed"):
            ep.step(tokens, positions)


def test_long_context_and_mode():
    c, w = _model()
    with ExitStack() as stack:
        d = BatchDriver(stack)
        d.bf16 = True
        with closing(native.Episode(d, c, w, 1025, 1, 37)) as ep:
            ep.forward([3], 0)
            assert ep.fast_splits == 9
            assert ep.awq_mode == "fp32_hoist"
            assert [op[0] for op in ep.graph].count("merge_fast") == c.layers
        with pytest.raises(ValueError, match="FP16"):
            native.BatchEpisode(d, c, w, 4, 1, 37, 4, awq_mode="h2")
        with closing(native.BatchEpisode(d, c, w, 4, 1, 37, 4, fast_path=False)) as ep:
            ep.prefill([[2]]*4)
            ep.step([1]*4, [1]*4)
            assert sum(name == "awq_panel_gemv" for name, *_ in ep.graph) == 7*c.layers*4


@pytest.mark.parametrize("awq", [False, True])
@pytest.mark.parametrize("batch", [4, 16])
def test_lt_capture_and_profile(awq, batch):
    c, w = _model(awq)
    with ExitStack() as stack:
        d = BatchDriver(stack)
        d.stream, d.sync = None, Mock()
        d.blas = Mock()
        d.blas.gemm.return_value = True
        with closing(native.BatchEpisode(d, c, w, 4, 1, 37, batch)) as ep:
            ep.step([1]*batch, [0]*batch)
            d.sync.assert_called_once()
            count = 1 if awq else 7*c.layers+1
            calls = d.blas.gemm.call_args_list
            # Prime once outside capture and record once. Replays issue no host GEMMs.
            assert len(calls) == 2*count and calls[:count] == calls[count:]
            assert calls[-1].args == (None, w["lm_head.weight"], ep.buf["norm"],
                                      ep.buf["logits"], batch, 128, 512)
            assert calls[-1].kwargs == {"fp32": True}
            if not awq:
                assert [call.args[-2:] for call in calls[:7]] == [
                    (512, 512), (256, 512), (256, 512), (512, 512),
                    (1024, 512), (1024, 512), (512, 1024)]
                ops = [name for name, *_ in ep.graph]
                assert ops.count("add_residual") == 2*c.layers
                assert ops.count("bias_add") == 5*c.layers
                assert ops.count("swiglu") == c.layers
            assert bench._profile(ep, False)["total_ops"] == len(ep.graph)+count
            ep.step([2]*batch, [1]*batch)
            assert len(calls) == 2*count
        d.blas.gemm.return_value = False
        with closing(native.BatchEpisode(d, c, w, 4, 1, 37, batch)) as ep:
            ep.step([1]*batch, [0]*batch)
            assert ep.graph[-3][0] == f"gemv_batch_b{batch}"
            assert ep.graph[-3][2] == (128, 512, 1)


def test_lt_fp32_output_descriptor():
    lt = object.__new__(native._Blas)
    with ExitStack() as lt.stack:
        lt.dtype, lt.layouts = 14, {}
        lt.handle = lt.desc = None
        lt.lib = Mock()
        create = lt.lib.cublasLtMatrixLayoutCreate
        create.return_value = lt.lib.cublasLtMatrixLayoutDestroy.return_value = 0
        lt.lib.cublasLtMatmul.return_value = 0
        assert lt.gemm(None, 1, 2, 3, 16, 37, 512, fp32=True)
        assert [(c.args[1], *(v.value for v in c.args[2:])) for c in create.call_args_list] == [
            (14, 512, 37, 512), (14, 512, 16, 512), (0, 37, 16, 37)]
        assert lt.layout(37, 16) is not lt.layout(37, 16, True)


def test_failed_capture_wipes_batch():
    c, w = _model()
    with ExitStack() as stack:
        d = BatchDriver(stack)
        with pytest.raises(RuntimeError, match="capture failed"):
            with closing(native.BatchEpisode(d, c, w, 8, 2, 37, 4)) as ep:
                ep.prefill([[1], [2, 3], [4], [5, 6]])
                with patch.object(d, "capture", side_effect=RuntimeError("capture failed")):
                    ep.step([3]*4, ep.lengths)
        assert d.wipes == [ep.size] and not any(d.pin.raw)


def test_benchmark(tmp_path):
    # Earlier optional SDK tests can have imported frameworks in the pytest process.
    _blocked("from selkie.tests.test_cuda_serve_pass2 import _check_benchmark\n"
             f"_check_benchmark({str(tmp_path)!r})\n")


def _check_benchmark(path):
    tmp_path = Path(path)
    c, w = _model()
    d = BatchDriver(ExitStack())
    d.stream = None
    d.lib = SimpleNamespace(cuEventRecord=lambda *args: 0)
    d.sync = lambda: None
    d.event = lambda owner: 0
    d.elapsed_ms = lambda a, b: 1.
    engine = cuda._CudaEngine(SimpleNamespace(vocab_size=37, eos_token_ids=()), "tiny", d, c, w,
                              d.stack, quant="awq", max_model_len=32)
    inputs, output = tmp_path/"prompts.json", tmp_path/"report.json"
    inputs.write_text("[[1,2],[3,4,5]]")
    with patch.object(bench.serve_adapter, "create_serve_engine", return_value=engine):
        bench.main(["--model", "tiny", "--prompts-file", str(inputs), "--out-json", str(output),
                    "--max-new", "3", "--warmup", "0", "--iters", "1", "--profile-ops", "--sweep-awq"])
    rows = json.loads(output.read_text())["results"]
    assert [r["awq_mode"] for r in rows[::3]] == ["baseline", "fp32_hoist", "h2_w", "h2"]
    for r in rows:
        assert r["parity_ok"] and r["batch_parity_ok"] and r["kl_mbits"] == 0
        assert r["tok_s_gpu"] == r["batch"]*1000 and r["decode0"]["max_abs"] == 0
        assert len(r["sequences"]) == r["batch"] and not r["torch_in_sys_modules"]
        assert sum(op["calls"] for op in r["profile_ops"].values()) == r["total_ops"]
    assert bench._baseline(output, [1, 2], ([], [], []))[0] == [36]*3
    assert bench._errors([1, 2], [1, 3])["kl_mbits"] > 0
    assert bench._bytes(SimpleNamespace(layers=36, width=4096, heads=32, kv_heads=8,
                        head_dim=128, ffn=12288, group_size=128), 151669) == 4_851_015_680
