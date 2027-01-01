"""CPU contracts for tensor-core AWQ, padded logits, and CUDA graph telemetry."""
from contextlib import ExitStack, closing
import ctypes as ct
from dataclasses import replace
import json
from pathlib import Path
import shutil
import struct
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from selkie.backends.cuda_cute import bench_pure_serve as bench, pure_decode as kernels
from selkie.backends.cuda_cute import pure_serve_engine as native, serve_adapter as cuda
from selkie.tests.test_cuda_serve_pass2 import BatchDriver, _HOST_SHIM, _model
from selkie.tests.test_zero_pytorch_serve import MockDriver, _blocked


# The host shim supplies the same stream_weight, biased_digits and half2
# operations as the Pass 2 dot tests. Run the actual repackers and projections.
_MMA_HOST = r"""
#include <algorithm>
#include <vector>
using std::min;
#define __launch_bounds__(...)
thread_local struct { int x; } blockIdx;
thread_local struct { int x; } blockDim;
std::barrier<>* cta;
void __syncthreads() { cta->arrive_and_wait(); }

struct Warp {
    std::barrier<> ready{32};
    B a[16][16], b[8][16];
    unsigned words[32];
} warps[16];

thread_local const unsigned* expected[2];
thread_local int nt, shuffles, errors;
unsigned stream_word(const unsigned* p) { ++reads; return *p; }
unsigned __shfl_sync(unsigned mask, unsigned value, int src) {
    Warp& w=warps[threadIdx.x/32];
    w.words[threadIdx.x%32]=value;
    w.ready.arrive_and_wait();
    unsigned result=w.words[src];
    w.ready.arrive_and_wait();
    // The two broadcasts for tile t must yield consecutive packed K words
    // from this output row, independently of which lane loaded each one.
    int t=shuffles/2%nt, j=2*(shuffles/(2*nt))+shuffles%2;
    if(mask!=~0u || result!=(expected[t] ? expected[t][4*j] : 0)) ++errors;
    ++shuffles;
    return result;
}

// Decode the PTX register ABI independently of the kernel's addressing.
// Every lane contributes to A and B, then reads its four output elements.
void mma_m16n8k16_f32_f16(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                         unsigned b0, unsigned b1) {
    int lane=threadIdx.x%32, group=lane>>2, col=2*(lane&3);
    Warp& w=warps[threadIdx.x/32];
    memcpy(&w.a[group][col],&a0,4);
    memcpy(&w.a[group+8][col],&a1,4);
    memcpy(&w.a[group][col+8],&a2,4);
    memcpy(&w.a[group+8][col+8],&a3,4);
    memcpy(&w.b[group][col],&b0,4);
    memcpy(&w.b[group][col+8],&b1,4);
    w.ready.arrive_and_wait();
    for(int j=0;j<16;++j) {
        d[0]+=float(w.a[group][j])*float(w.b[col][j]);
        d[1]+=float(w.a[group][j])*float(w.b[col+1][j]);
        d[2]+=float(w.a[group+8][j])*float(w.b[col][j]);
        d[3]+=float(w.a[group+8][j])*float(w.b[col+1][j]);
    }
    w.ready.arrive_and_wait();
}
extern "C" void pack(unsigned* q, unsigned* z, unsigned* s,
                     uint4* w, unsigned* zeros, uint2* scales, int n, int k) {
    for(idx=0;idx<n*k/32;++idx) repack_awq_pair(q,w,n,k/8,0);
    for(idx=0;idx<n*k/512;++idx) {
        repack_awq(z,zeros,n,k/128,1);
        repack_awq(s,scales,n,k/128,2);
    }
}
"""

_LAUNCH = r"""
extern "C" int launch(int op, int bm, int n, int k, int kv, int nw, int tiles,
                      uint4* x, Matrix* mat, B** y) {
    auto kernel=entries[3*(bm==4 ? 0 : bm==16 ? 1 : 2)+op];
    int widths[]={n,op==0 ? kv : op==1 ? n : 0,op==0 ? kv : 0};
    std::vector<const uint4*> panels;
    for(int m=0;m<3;++m) {
        for(int col=0;col<widths[m];col+=8) panels.push_back(mat[m].w+col/4*(k/8));
        while(panels.size()%tiles) panels.push_back(nullptr);
    }
    int blocks=(panels.size()+nw*tiles-1)/(nw*tiles);
    std::barrier sync(nw*32);
    cta=&sync;
    std::vector<int> failures(nw*32);
    std::vector<std::thread> threads(nw*32);
    for(int t=0;t<nw*32;++t) threads[t]=std::thread([=,&panels,&failures] {
        threadIdx.x=t;
        blockDim.x=nw*32;
        nt=tiles;
        for(blockIdx.x=0;blockIdx.x<blocks;++blockIdx.x) {
            int row=t%32/4, active=0;
            for(int i=0;i<nt;++i) {
                int panel=(blockIdx.x*nw+t/32)*nt+i;
                const uint4* p=panel<panels.size() ? panels[panel] : nullptr;
                expected[i]=p ? (const unsigned*)(p+row/4*(k/8))+row%4 : nullptr;
                active+=p!=nullptr;
            }
            reads=shuffles=0;
            kernel(x,mat[0].w,mat[0].zeros,mat[0].scales,mat[0].bias,
                     mat[1].w,mat[1].zeros,mat[1].scales,mat[1].bias,
                     mat[2].w,mat[2].zeros,mat[2].scales,mat[2].bias,
                     y[0],y[1],y[2],n,k,kv,1,1);
            if(shuffles!=nt*k/8 || reads!=active*k/32) ++errors;
            __syncthreads();
        }
        failures[t]=errors;
    });
    for(auto& worker:threads) worker.join();
    return *std::max_element(failures.begin(),failures.end());
}
"""

# Serialize each 256-thread reduction, visiting thread zero last. The real
# vector load, tail loop, candidate comparison and both kernels run unchanged.
_REDUCE = r"""
struct float4 { float x,y,z,w; };
Candidate best_block(Candidate a) {
    static Candidate best;
    if(threadIdx.x==255) best=a;
    else take(best,a.value,a.index);
    return best;
}
"""
_ARGMAX = r"""
extern "C" void argmax_rows(float* x, int* ids, int batch, int n, int stride) {
    auto partial=new Candidate[64*batch];
    for(blockIdx.x=0;blockIdx.x<64*batch;++blockIdx.x)
        for(threadIdx.x=255;threadIdx.x>=0;--threadIdx.x) argmax_fast(x,partial,n,stride);
    for(blockIdx.x=0;blockIdx.x<batch;++blockIdx.x)
        for(threadIdx.x=255;threadIdx.x>=0;--threadIdx.x) argmax_finish(partial,ids);
    delete[] partial;
}
"""


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("needs host C++")
    entries = [kernels.linear_name("mma", op, bm)
               for bm in (4, 16, 64) for op in ("qkv", "gate_up", "residual")]
    wrappers = dict(kernels._projection_sources(True))
    pointwise = kernels._POINTWISE
    start = pointwise.index("struct Candidate")
    end = pointwise.index("__device__ __forceinline__ Candidate best_warp")
    source = (_HOST_SHIM + _MMA_HOST + kernels._PROJECTION + kernels._MMA
              + "\n".join(wrappers[name] for name in entries)
              + "\ndecltype(&"+entries[0]+") entries[]={"+",".join(entries)+"};\n" + _LAUNCH
              + pointwise[start:end] + _REDUCE
              + pointwise[pointwise.index('extern "C" __global__ void argmax_fast'):] + _ARGMAX)
    path = tmp_path_factory.mktemp("mma")/"host.so"
    subprocess.run([compiler, "-x", "c++", "-std=c++20", "-pthread", "-O2", "-fno-strict-aliasing",
                    "-shared", "-fPIC", "-o", path, "-"], input=source, text=True, check=True)
    lib = ct.CDLL(str(path))
    lib.pack.argtypes = [ct.c_void_p]*6 + [ct.c_int]*2
    lib.launch.argtypes = [ct.c_int]*7 + [ct.c_void_p]*3
    lib.argmax_rows.argtypes = [ct.c_void_p]*2 + [ct.c_int]*3
    lib.pack.restype = lib.argmax_rows.restype = None
    return lib


def _matrix(lib, rng, n, k):
    shifts = np.array([0, 4, 1, 5, 2, 6, 3, 7], np.uint32)*4

    def interleave(a):
        return (a.reshape(len(a), -1, 8) << shifts).sum(-1, dtype=np.uint32)

    q = rng.integers(16, size=(k, n), dtype=np.uint32)
    z = rng.integers(16, size=(k//128, n), dtype=np.uint32)
    z[0, :16] = np.arange(16)
    scales = rng.integers(1, 16, z.shape).astype(np.float16)/np.float16(128)
    bias = rng.integers(-17, 18, n).astype(np.float16)/np.float16(32)
    raw = interleave(q), interleave(z), scales
    w = np.empty((n//4, k//8, 4), np.uint32)
    zeros = np.empty((n//4, k//128, 4), np.uint8)
    sc = np.empty_like(zeros, dtype=np.float16)
    lib.pack(*(a.ctypes.data for a in (*raw, w, zeros, sc)), n, k)
    # Extract all four adjacent pairs directly from the repacked words.
    for t in range(4):
        pair = w >> (4*t)
        for offset in (0, 1):
            got = ((pair >> (16*offset)) & 15).transpose(1, 0, 2).reshape(-1, n)
            np.testing.assert_array_equal(got, q[2*t+offset::8])
    return (w, zeros, sc, bias), native._dequant_awq(*raw)


@pytest.mark.parametrize("bm", [4, 16, 64])
@pytest.mark.parametrize("op", ["qkv", "gate_up", "residual"])
@pytest.mark.parametrize("n,kv", [(40, 16), (136, 24)])
def test_mma(host, bm, op, n, kv):
    warps, nt, kg = kernels.mma_geometry(bm, op)
    assert kg in (1, 2)
    assert 2*kg*bm*17*16 <= 48*1024
    # Exercise both buffers and wrap back to the first with an odd KG=2 tail.
    k = 256 if n == 40 else (512 if kg == 1 else 640)
    rng = np.random.default_rng(163+bm+k)
    widths = {"qkv": [n, kv, kv], "gate_up": [n, n], "residual": [n]}[op]
    # Dyadic inputs keep the FP32 reference exact through every group.
    x = rng.integers(-31, 32, (bm, k)).astype(np.float16)/np.float16(32)
    matrices, outputs, expected = [], [], []
    for width in widths:
        packed, ref = _matrix(host, rng, width, k)
        matrices.extend(packed)
        out = rng.standard_normal((bm, width)).astype(np.float16)
        dot = (x.astype(np.float32) @ ref).astype(np.float16)
        y = dot.astype(np.float32) + packed[-1]
        if op == "residual":
            y += out
        outputs.append(out)
        expected.append(y.astype(np.float16))
    args = (ct.c_void_p*12)(*(a.ctypes.data for a in matrices))
    dst = (ct.c_void_p*3)(*(a.ctypes.data for a in outputs))
    errors = host.launch(("qkv", "gate_up", "residual").index(op), bm, n, k, kv,
                         warps, nt, x.ctypes.data, args, dst)
    assert errors == 0
    for actual, target in zip(outputs, expected):
        np.testing.assert_array_equal(actual, target)


@pytest.mark.parametrize("vocab,stride", [(37, 128), (151669, 151680)])
def test_argmax_valid_columns(host, vocab, stride):
    logits = np.full((4, stride), -11., np.float32)
    logits[:, vocab::2] = 1e9
    logits[:, vocab+1::2] = np.inf
    logits[0, vocab-1] = logits[1, 0] = logits[2, 17] = logits[3, 4] = logits[3, 19] = -2
    tokens = np.empty(4, np.int32)
    host.argmax_rows(logits.ctypes.data, tokens.ctypes.data, 4, vocab, stride)
    np.testing.assert_array_equal(tokens, np.argmax(logits[:, :vocab], axis=1))


@pytest.mark.parametrize("vocab,stride", [(37, 128), (128, 128), (151669, 151680)])
@pytest.mark.parametrize("tied", [True, False])
def test_head_upload(tmp_path, vocab, stride, tied):
    embed, head = "model.embed_tokens.weight", "lm_head.weight"
    # Keep the full vocabulary but use a narrow synthetic checkpoint.
    shapes = {key: (vocab, 8) for key in ([embed] if tied else [embed, head])}
    cfg = replace(_model(False)[0], width=8, shapes=shapes)
    rng = np.random.default_rng(22)
    arrays = {key: rng.integers(-31, 32, shape).astype(np.float16) for key, shape in shapes.items()}
    header, data = {}, bytearray()
    for key, a in arrays.items():
        start = len(data)
        data.extend(a.tobytes())
        header[key] = dict(dtype="F16", shape=a.shape, data_offsets=[start, len(data)])
    raw = json.dumps(header).encode()
    (tmp_path/"model.safetensors").write_bytes(struct.pack("<Q", len(raw))+raw+data)
    with ExitStack() as stack:
        driver = MockDriver(stack)
        weights = native.load_weights(driver, tmp_path, cfg, False, False)
        uploaded = {a.ctypes.data: a for a in driver.uploads}
        np.testing.assert_array_equal(uploaded[weights[embed]], arrays[embed])
        assert (weights[embed] == weights[head]) == (tied and vocab == stride)
        w = uploaded[weights[head]]
        assert w.shape == (stride, 8)
        assert not w[vocab:].any()
        ref = arrays[embed if tied else head]
        np.testing.assert_array_equal(w[:vocab], ref)
        x = rng.integers(-31, 32, (4, 8)).astype(np.float32)
        np.testing.assert_array_equal((x @ w.T)[:, :vocab], x @ ref.T)


@pytest.mark.parametrize("batch", kernels.BATCHES)
def test_graph_geometry_and_wipe(batch):
    cfg, weights = _model()
    with ExitStack() as stack:
        d = BatchDriver(stack)
        with closing(native.BatchEpisode(d, cfg, weights, 8, 2, 37, batch, kv_splits=4)) as ep:
            assert ep.vocab_pad == 128
            assert ep.awq_mode == ("mma" if batch > 1 else "h2_w")
            assert ep.kv_splits == (1 if batch > 1 else 4)
            prompts = [[1] if i%2 == 0 else [2, 3] for i in range(batch)]
            expected = np.tile(np.arange(37), (batch, 1))
            np.testing.assert_array_equal(ep.prefill(prompts), expected)
            np.testing.assert_array_equal(bench._logits(ep), expected)
            assert all("mma_b1" not in name for name, *_ in d.ops)
            with patch.object(d, "launch", wraps=d.launch) as launch:
                got = ep.step([1]*batch, ep.lengths, greedy=False)
            np.testing.assert_array_equal(got, expected)
            calls = {c.args[0]: c.args[1:3] for c in launch.call_args_list}
            assert calls["embed_lookup_batch"] == (native._ceil(batch*64, 128), 128)
            assert calls["angles_batch"] == (native._ceil(batch*64, 128), 128)
            assert calls["qknorm_rope_kv_append"] == (batch*6, 16)
            assert calls["attention_decode_fast"] == (batch*4, 256)
            assert calls["rmsnorm_fast"] == (batch, 256)
            assert calls["argmax_fast"] == (batch*64, 256)
            assert calls["argmax_finish"] == (batch, 256)
            assert ep.graph[-2][2] == (37, 128)
            if batch > 1:
                for epilogue, widths in (("qkv", (512, 256, 256)), ("gate_up", (1024, 1024)), ("residual", (512,))):
                    warps, nt, _ = kernels.mma_geometry(batch, epilogue)
                    total_warps = sum(native._ceil(w, nt*8) for w in widths)
                    assert calls[f"awq_panel_gemm_{epilogue}_mma_b{batch}"] == (
                        native._ceil(total_warps, warps), warps*32)
                assert calls["swiglu"] == (batch*4, 256)
                assert ep.graph[3][2] == (512, 512, 256, 1, 1)
                assert ep.graph[-3][2] == (128, 512, max(1, batch//16))
            else:
                assert "awq_panel_gemv_qkv_h2_w" in calls
                assert ep.graph[-3][2] == (37, 512)
            ep.step([2]*batch, ep.lengths)
            assert d.captures == 1 and len(d.replays) == 2
            assert ep.buf["token"]-ep.buf["logits"] == 128*batch*4
            assert ep.buf["expanded"]-ep.buf["candidates"] == batch*64*8
        assert d.wipes == [ep.size] and not any(d.pin.raw)


def test_qwen_b64_long_context():
    cfg = cuda._layout(dict(model_type="qwen3", hidden_size=4096, num_hidden_layers=36,
                            num_attention_heads=32, num_key_value_heads=8, intermediate_size=12288,
                            rms_norm_eps=1e-6, vocab_size=151669,
                            quantization_config=dict(quant_method="awq", version="gemm", bits=4,
                                                     group_size=128, zero_point=True)))
    weights = dict.fromkeys(cfg.shapes, 256)
    weights["freq"] = 512
    with ExitStack() as stack:
        d = BatchDriver(stack)
        d.compute_major = 10
        # Trace only. No allocation or dereference of the multi-GiB device arena.
        d.alloc = lambda size, owner: 0x10000
        d.launch, d.wipe = Mock(), Mock()
        with closing(native.BatchEpisode(d, cfg, weights, 1025, 1, 151669, 64)) as ep:
            ep._record()
            ops = {c.args[0]: c.args for c in d.launch.call_args_list}
            assert ops["awq_panel_gemm_qkv_mma_b64"][1:3] == (96, 256)
            assert ops["awq_panel_gemm_gate_up_mma_b64"][1:3] == (384, 256)
            assert ops["awq_panel_gemm_residual_mma_b64"][1:3] == (64, 256)
            assert ops["gemv_batch_b16"][1] == 151680
            assert ops["argmax_fast"][4] == (151669, 151680)
            assert ops["attention_decode_fast"][1] == 64*32*9
            assert ops["merge_fast"][1] == 64*32
            assert ep.buf["logits"] - ep.buf["parts"] >= 4*64*32*9*132
            assert ep.buf["token"] - ep.buf["logits"] == 4*64*151680
            last_values = ops["qknorm_rope_kv_append"][3][4]
            assert last_values > 2**32 and last_values+64*ep.stride == ep.buf["x"]


@pytest.mark.parametrize("accepted", [True, False])
def test_b64_lt_and_fallback(accepted):
    cfg, weights = _model()
    with ExitStack() as stack:
        d = BatchDriver(stack)
        d.stream, d.sync = None, Mock()
        d.blas = Mock()
        d.blas.gemm.return_value = accepted
        with closing(native.BatchEpisode(d, cfg, weights, 8, 1, 37, 64, awq_mode="mma")) as ep:
            raw = np.ctypeslib.as_array((ct.c_float*(64*128)).from_address(ep.buf["logits"])).reshape(64, 128)
            raw[:] = np.inf
            raw[:, :37] = np.arange(64*37).reshape(64, 37)
            expected = raw[:, :37].copy() if accepted else np.tile(np.arange(37), (64, 1))
            result = ep.step([1]*64, [0]*64, greedy=False)
            np.testing.assert_array_equal(result, expected)
            np.testing.assert_array_equal(bench._logits(ep), expected)
            assert d.blas.gemm.call_count == (2 if accepted else 1)
            assert d.blas.gemm.call_args.args[-3:] == (64, 128, 512)
            assert d.blas.gemm.call_args.kwargs == {"fp32": True}
            if not accepted:
                assert ep.graph[-3][0] == "gemv_batch_b16"
                assert ep.graph[-3][2] == (128, 512, 4)


@pytest.mark.parametrize("mode", ["baseline", "h2_w", "h2", "fp32_hoist", "h2_row"])
def test_opt_in_simt(mode):
    cfg, weights = _model()
    with ExitStack() as stack:
        d = BatchDriver(stack)
        with closing(native.BatchEpisode(d, cfg, weights, 2, 1, 37, 64, awq_mode=mode)) as ep:
            ep.step([1]*64, [0]*64)
            name, _, dims = ep.graph[3]
            assert name == f"awq_panel_gemm_qkv_{mode}_b16" and dims[-2:] == (4, 1)


def test_dispatch_guards():
    cfg, weights = _model()
    with ExitStack() as stack:
        d = BatchDriver(stack)
        with closing(native.BatchEpisode(d, cfg, weights, 2, 1, 37, 1, awq_mode="mma")) as ep:
            assert ep.awq_mode == "h2_w"
        for d.compute_major, d.bf16, d.pair_packed in [(7, False, True), (8, True, False), (8, False, False)]:
            with closing(native.BatchEpisode(d, cfg, weights, 2, 1, 37, 4)) as ep:
                assert ep.awq_mode == ("fp32_hoist" if d.bf16 else "h2_w")
            with pytest.raises(ValueError, match="mma"):
                native.BatchEpisode(d, cfg, weights, 2, 1, 37, 4, awq_mode="mma")


@pytest.mark.parametrize("major,minor,target", [(8, 9, "sm_89"), (10, 3, "sm_103a"), (7, 5, "sm_75")])
def test_nvrtc_registration(major, minor, target):
    cfg, _ = _model()
    d = object.__new__(native.Driver)
    d.compute_major, d.compute_minor, d.functions = major, minor, {}
    d.max_smem_per_block_optin = kernels.tc_gqa_smem_bytes(4)
    d.lib = SimpleNamespace(cuModuleLoadData=lambda *args: 0, cuModuleUnload=lambda *args: 0,
                            cuFuncSetAttribute=Mock(return_value=0),
                            cuModuleGetFunction=lambda *args: 0)

    def create(prog, source, *args):
        assert b"#define AWQ_PAIR 1" in source
        assert b"#if __CUDA_ARCH__ >= 800" in source
        assert b"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in source
        assert b"cp.async.ca.shared.global" in source and b"ld.global.cs.nc.u32" in source
        for b in (4, 16, 64):
            for op in ("qkv", "gate_up", "residual"):
                warps, nt, kg = kernels.mma_geometry(b, op)
                name = kernels.linear_name("mma", op, b)
                assert f"__launch_bounds__({warps*32}) {name}".encode() in source
                assert f"project_mma<{b},{op.upper()},{warps},{nt},{kg}>".encode() in source
        return 0

    def compile_program(prog, count, opts):
        assert f"--gpu-architecture={target}".encode() in list(opts)
        return 0

    rtc = SimpleNamespace(nvrtcCreateProgram=create, nvrtcCompileProgram=compile_program,
                          nvrtcGetCUBINSize=lambda *args: 0, nvrtcGetCUBIN=lambda *args: 0,
                          nvrtcDestroyProgram=lambda *args: 0)
    with ExitStack() as d.stack, patch.object(native, "_library", return_value=rtc):
        d.load_kernels(cfg, False, kernel_profile="p3")
        assert set(d.functions) == set(native._KERNELS)
        assert d.lib.cuFuncSetAttribute.call_count == len(kernels.TC_GQA_G_TIERS)
        assert d.pair_packed


def _telemetry_driver(stack):
    d = BatchDriver(stack)
    d.stream, d.sync = None, Mock()
    d.event = lambda owner: 0
    d.elapsed_ms = lambda a, b: 1.
    d.functions = dict.fromkeys(native._KERNELS, 1234)
    d.device_telemetry = native.Driver.device_telemetry.__get__(d)
    d.kernel_attributes = native.Driver.kernel_attributes.__get__(d)

    def query(out, index, device):
        out._obj.value = {75: 8, 76: 9, 16: 58, 36: 6250000, 37: 192}.get(index, index)
        return 0

    def memory(free, total):
        free._obj.value, total._obj.value = 123, 456
        return 0

    def name(buf, length, device):
        buf.value = b"Example GPU"
        return 0

    def function(out, index, handle):
        assert handle == 1234
        out._obj.value = {1: 34816, 3: 0, 4: 72}.get(index, index)
        return int(index == 8)  # optional attribute unsupported

    def occupancy(out, handle, block, dynamic):
        assert dynamic.value == 0
        out._obj.value = 2
        return 0

    d.lib = SimpleNamespace(cuEventRecord=lambda *args: 0, cuDeviceGetAttribute=query,
                            cuDeviceGetName=name, cuMemGetInfo_v2=memory, cuFuncGetAttribute=function,
                            cuOccupancyMaxActiveBlocksPerMultiprocessor=occupancy)
    return d


def test_telemetry_is_optional():
    d = object.__new__(native.Driver)
    assert d.device_telemetry() == {}
    assert d.kernel_attributes("absent", 64) == dict(block_threads=64, dynamic_smem_bytes=0)
    with ExitStack() as stack:
        d = _telemetry_driver(stack)
        cfg, weights = _model()
        with closing(native.BatchEpisode(d, cfg, weights, 2, 1, 37, 4)) as ep:
            ep.step([1]*4, [0]*4)
            report = bench._profile(ep, False, True)
            assert report["device_telemetry"]["sm_count"] == 58
            assert set(report["kernel_attributes"]) == {name for name, *_ in ep.graph}
            assert "profile_ops" not in report
            assert "kernel_attributes" in bench._profile(ep, True)


@pytest.mark.parametrize("flags", [("--profile-ops", "--telemetry"), ("--profile-ops",), ("--telemetry",)])
def test_benchmark_without_torch(tmp_path, flags):
    _blocked("from selkie.backends.cuda_cute import pure_decode, pure_serve_engine, bench_pure_serve\n"
             "from selkie.tests.test_cuda_serve_pass3 import _check_report\n"
             f"_check_report({str(tmp_path)!r}, {flags!r})\n")


def _check_report(path, flags):
    cfg, weights = _model()
    d = _telemetry_driver(ExitStack())
    engine = cuda._CudaEngine(SimpleNamespace(vocab_size=37, eos_token_ids=()), "tiny", d, cfg, weights,
                              d.stack, quant="awq", max_model_len=32)
    inputs, output = Path(path)/"prompts.json", Path(path)/"report.json"
    inputs.write_text("[[1],[3,4,5]]")
    with patch.object(bench.serve_adapter, "create_serve_engine", return_value=engine):
        bench.main(["--model", "tiny", "--prompts-file", str(inputs), "--out-json", str(output),
                    "--max-new", "3", "--warmup", "0", "--iters", "1", "--roof-gbs", "300",
                    "--batches", "1,4,16,64", *flags])
    report = json.loads(output.read_text())
    assert report["device_telemetry"] == report["results"][0]["device_telemetry"]
    assert not report["torch_in_sys_modules"]
    assert [r["batch"] for r in report["results"]] == [1, 4, 16, 64]
    for row in report["results"]:
        batch = row["batch"]
        assert row["awq_mode"] == ("h2_w" if batch == 1 else "mma")
        assert row["parity_ok"] and row["batch_parity_ok"] and not row["torch_in_sys_modules"]
        assert row["decode0"]["max_abs"] == row["max_abs"] == 0
        assert row["vocab_pad"] == 128
        device = row["device_telemetry"]
        assert device["device_name"] == "Example GPU"
        assert device["free_mem_bytes"] == 123 and device["total_mem_bytes"] == 456
        assert device["theoretical_dram_gbs"] == 300
        assert row["pct_roof_device"] == row["pct_roof"] == 100*row["achieved_gbs_gpu"]/300
        assert row["pct_roof_800"] == 100*row["achieved_gbs_gpu"]/800.75
        name = kernels.linear_name(row["awq_mode"], "qkv", batch)
        attrs = row["kernel_attributes"][name]
        expected_threads = 128 if batch == 1 else kernels.mma_geometry(batch, "qkv")[0]*32
        assert attrs["block_threads"] == expected_threads and attrs["local_bytes"] == 0
        assert attrs["num_regs"] == 72 and attrs["active_blocks_per_sm"] == 2
        assert "max_dynamic_shared_bytes" not in attrs
        if "--profile-ops" not in flags:
            assert "profile_ops" not in row
            continue
        ops = row["profile_ops"]
        assert sum(op["pct_total_op_ms"] for op in ops.values()) == pytest.approx(100)
        assert sum(op["calls"] for op in ops.values()) == row["total_ops"]
        assert all(op["mean_us"] == 1000 and op["gpu_ms"] == op["calls"] for op in ops.values())
