"""Host execution of Pass 4 CUDA projections, grouped attention and profile dispatch."""
from contextlib import ExitStack, closing
import ctypes as ct
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from selkie.backends.cuda_cute import bench_pure_serve as bench, pure_decode as kernels
from selkie.backends.cuda_cute import pure_serve_engine as native, serve_adapter as cuda
from selkie.tests.test_cuda_serve_pass2 import BatchDriver, _HOST_SHIM, _model
from selkie.tests.test_cuda_serve_pass3 import _MMA_HOST, _matrix
from selkie.tests.test_zero_pytorch_serve import MockDriver, _blocked


def _compile(path, source):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("needs host C++")
    subprocess.run([compiler, "-x", "c++", "-std=c++20", "-pthread", "-O2", "-fno-strict-aliasing",
                    "-shared", "-fPIC", "-o", path, "-"], input=source, text=True, check=True)
    return ct.CDLL(str(path))


# Reuse the Pass 3 PTX register emulator and repackers. The old broadcast
# checker assumes two tiles and a fixed shuffle order. Check the complete
# fragment independently here, including the new XOR stages.
_SHUFFLES = r"""
thread_local int first_shuffle_reads=-1;
unsigned stream_word(const unsigned* p) { ++reads; return *p; }
unsigned __shfl_sync(unsigned mask,unsigned value,int src) {
    if(first_shuffle_reads<0) first_shuffle_reads=reads;
    if(mask!=~0u || src<0 || src>=32) std::abort();
    Warp& w=warps[threadIdx.x/32];
    w.words[threadIdx.x%32]=value;
    w.ready.arrive_and_wait();
    unsigned result=w.words[src];
    w.ready.arrive_and_wait();
    return result;
}
unsigned __shfl_xor_sync(unsigned mask,unsigned value,int step) {
    return __shfl_sync(mask,value,(threadIdx.x%32)^step);
}
"""

_LAUNCH = r"""
template<class F> void launch(int blocks,int threads,F run) {
    std::barrier sync(threads);
    cta=&sync;
    std::vector<std::thread> workers;
    for(int i=0;i<threads;++i) workers.emplace_back([=] {
        threadIdx.x=i;
        blockDim.x=threads;
        for(blockIdx.x=0;blockIdx.x<blocks;++blockIdx.x) {
            run();
            __syncthreads();
        }
    });
    for(auto& t:workers) t.join();
}
extern "C" void fragments(Matrix* a,MmaWeight* scalar,MmaWeight* vec,int* counts) {
    launch(1,32,[=] {
        int lane=threadIdx.x;
        reads=0;
        scalar[lane]=issue_mma_weight<false>(*a,8,16,1,3);
        transpose_mma_weight<false>(scalar[lane]);
        counts[lane]=reads;
        reads=0;
        vec[lane]=issue_mma_weight<true>(*a,8,16,1,3);
        vec[96+lane]=vec[lane];
        transpose_mma_weight<true>(vec[lane]);
        counts[32+lane]=reads;
        vec[32+lane]=issue_mma_weight<true>(*a,16,16,1,3);
        vec[64+lane]=issue_mma_weight<true>(*a,8,16,3,3);
        transpose_mma_weight<true>(vec[32+lane]);
        transpose_mma_weight<true>(vec[64+lane]);
        counts[64+lane]=reads;
    });
}
extern "C" int project_host(int index,int blocks,int threads,int n,int k,int kv,
                            uint4* x,Matrix* a,B** y) {
    int issued=-1;
    launch(blocks,threads,[=,&issued] {
        entries[index](x,a[0].w,a[0].zeros,a[0].scales,a[0].bias,
                         a[1].w,a[1].zeros,a[1].scales,a[1].bias,
                         a[2].w,a[2].zeros,a[2].scales,a[2].bias,
                         y[0],y[1],y[2],n,k,kv,1,1);
        if(!blockIdx.x && !threadIdx.x) issued=first_shuffle_reads;
    });
    return issued;
}
"""

_OPS = ("qkv", "gate_up", "gate_up_swiglu", "residual")
_TILES = [(bm, profile) for bm in (4, 16, 64) for profile in ("p4", "v_wm1_fused")]
_TILES += [(64, name) for name in ("s_grp_fused", "v_grp_fused", "s_wm2_fused", "v_wm2_fused")]
_H2_OPS = ("qkv", "gate_up", "residual")


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    wrappers, names = [], []
    for bm, profile in _TILES:
        vector = str(kernels.PROFILES[profile].vec_w).lower()
        for op in _OPS:
            warps, nt, kg, wm = kernels.mma_geometry_2d(bm, op, profile)
            name = f"entry{len(names)}"
            names.append(name)
            wrappers.append(f"void {name}(PROJECTION_ARGS) {{ project_mma<"
                            f"{bm},{op.upper()},{warps},{nt},{kg},{wm},{vector}>(PROJECTION_INPUTS); }}")
    projections = dict(kernels._projection_sources(True, "p4"))
    for op in _H2_OPS:
        h2 = kernels.linear_name("h2_w", op, 4)
        wrappers.append(projections[h2])
        names.append(h2)
    code = ("#define B4_H2W_OPT 1\n" + _HOST_SHIM
            + _MMA_HOST[:_MMA_HOST.index("thread_local const unsigned* expected")] + _SHUFFLES
            + _MMA_HOST[_MMA_HOST.index("void mma_m16n8k16_f32_f16"):]
            + kernels._PROJECTION + kernels._MMA + "\n".join(wrappers)
            + "\ndecltype(&entry0) entries[]={" + ",".join(names) + "};\n" + _LAUNCH)
    lib = _compile(tmp_path_factory.mktemp("pass4")/"host.so", code)
    lib.pack.argtypes = [ct.c_void_p]*6 + [ct.c_int]*2
    lib.fragments.argtypes = [ct.c_void_p]*4
    lib.project_host.argtypes = [ct.c_int]*6 + [ct.c_void_p]*3
    lib.pack.restype = lib.fragments.restype = None
    lib.project_host.restype = ct.c_int
    return lib


def test_butterfly(host):
    w = np.arange(4*3*16*4, dtype=np.uint32).reshape(4, 3, 16, 4)
    meta = np.arange(24, dtype=np.uint32)
    mat = (ct.c_void_p*4)(w.ctypes.data, meta.ctypes.data, meta.ctypes.data, None)
    scalar = np.empty((32, 6), np.uint32)
    vec = np.empty((4, 32, 6), np.uint32)
    counts = np.zeros((3, 32), np.int32)
    host.fragments(mat, scalar.ctypes.data, vec.ctypes.data, counts.ctypes.data)
    np.testing.assert_array_equal(scalar, vec[0])
    for lane in range(32):
        row, pair = divmod(lane, 4)
        np.testing.assert_array_equal(vec[3, lane, :4], w[2+row//4, 1, lane%16])
        np.testing.assert_array_equal(vec[0, lane, :4], w[2+row//4, 1, pair::4, row%4])
    assert not vec[1:3].any()
    assert (counts[0] == 4).all() and (counts[1:] == 1).all()


def _project(host, index, bm, op, k, warps, tile_width, wm):
    # Exercise all column tiles and a second CTA in the wide fused case.
    n = 136 if bm == 64 and tile_width > 8 and op == "gate_up_swiglu" else 40
    kv = 24
    rng = np.random.default_rng(71+index)
    widths = [n, kv, kv] if op == "qkv" else [n] if op == "residual" else [n, n]
    # Small dyadic inputs also keep the half2 products and reductions exact.
    x = rng.integers(-4, 5, (bm, k)).astype(np.float16)/np.float16(8)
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
    if op == "gate_up_swiglu":
        gate, up = (a.astype(np.float32) for a in expected)
        expected = [(gate/(1+np.exp(-gate))*up).astype(np.float16)]
        outputs.pop()
        widths.pop()
    args = (ct.c_void_p*12)(*(a.ctypes.data for a in matrices))
    dst = (ct.c_void_p*3)(*(a.ctypes.data for a in outputs))
    blocks = native._ceil(sum(native._ceil(width, tile_width) for width in widths), warps//wm)
    issued = host.project_host(index, blocks, 32*warps, n, k, kv, x.ctypes.data, args, dst)
    for actual, target in zip(outputs, expected):
        if op == "gate_up_swiglu":
            np.testing.assert_allclose(actual, target, rtol=1e-3, atol=6e-8)
        else:
            np.testing.assert_array_equal(actual, target)
    return issued


@pytest.mark.parametrize("bm,profile", _TILES)
@pytest.mark.parametrize("op", _OPS)
def test_mma(host, bm, profile, op):
    warps, nt, kg, wm = kernels.mma_geometry_2d(bm, op, profile)
    assert 2*kg*bm*17*16 <= 48*1024
    index = _TILES.index((bm, profile))*len(_OPS) + _OPS.index(op)
    config = kernels.PROFILES[profile]
    odd = config.vec_w == (kg == 2)
    issued = _project(host, index, bm, op, 384 if odd else 256, warps, nt*8, wm)
    if op == "gate_up_swiglu" or (bm == 64 and config.wide_b64):
        # The first warp must issue the following fragment before even
        # the first transpose or broadcast of the current fragment.
        assert issued == 2*(1 if config.vec_w else 4)


@pytest.mark.parametrize("op", _H2_OPS)
def test_h2_w_b4(host, op):
    # One warp per host block uses the Pass 2 warp_sum shim.
    index = len(_TILES)*len(_OPS) + _H2_OPS.index(op)
    _project(host, index, 4, op, 1152, 1, 4, 1)


_ATTN_HOST = r"""
#include <algorithm>
#include <barrier>
#include <bit>
#include <cmath>
#include <thread>
#include <vector>
using std::min;
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __global__
thread_local struct { int x; } blockIdx,threadIdx,blockDim;
std::barrier<>* cta;
void __syncthreads() { cta->arrive_and_wait(); }
struct uint4 { unsigned x,y,z,w; };
struct float2 { float x,y; };
#if IS_BF16
struct B {
    unsigned short bits;
    B(float f) {
        unsigned x=std::bit_cast<unsigned>(f);
        bits=(x+0x7fff+((x>>16)&1))>>16;
    }
    operator float() const { return std::bit_cast<float>(unsigned(bits)<<16); }
};
struct __nv_bfloat162 { B x,y; };
float2 __bfloat1622float2(__nv_bfloat162 v) { return {v.x,v.y}; }
#else
using B=_Float16;
struct __half2 { B x,y; };
float2 __half22float2(__half2 v) { return {v.x,v.y}; }
#endif
float rsqrtf(float x) { return 1.f/sqrtf(x); }
struct Subwarp {
    std::barrier<> ready{16};
    float lanes[16];
} subs[16];
float __shfl_sync(unsigned mask,float value,int src,int width) {
    int t=threadIdx.x;
    if(width!=16 || mask!=(0xffffu<<(t&16)) || src<0 || src>=16) std::abort();
    auto& s=subs[t/16];
    s.lanes[t%16]=value;
    s.ready.arrive_and_wait();
    float result=s.lanes[src];
    s.ready.arrive_and_wait();
    return result;
}
float __shfl_xor_sync(unsigned mask,float value,int step,int width) {
    return __shfl_sync(mask,value,(threadIdx.x%16)^step,width);
}
"""

_ATTN_LAUNCH = r"""
extern "C" void attention_host(uint4* q,uint4* k,uint4* v,int* slot,uint4* out,
                              int batch,int h,int kv,int cap,int splits,int grouped) {
    std::vector<SoftmaxPart> parts(batch*h*splits);
    int heads=grouped ? kv*((h/kv+3)/4) : h;
    auto kernel=grouped ? attention_decode_grouped : attention_decode_fast;
    launch(batch*heads*splits,grouped ? GROUPED_THREADS : 256,[&] {
        kernel(q,k,v,slot,out,parts.data(),h,kv,cap,splits);
    });
    if(splits>1) launch(batch*h,16,[&] { merge_fast(parts.data(),slot,out,h,splits); });
}
"""


@pytest.fixture(scope="module", params=[False, True], ids=["fp16", "bf16"])
def attention(request, tmp_path_factory):
    bf16 = request.param
    flags = f"#define IS_BF16 {int(bf16)}\n#define GROUPED_THREADS {kernels.GROUPED_THREADS}\n"
    pair = kernels._LOAD[kernels._LOAD.index("__device__ __forceinline__ float2 pair_float"):]
    pointwise = kernels._POINTWISE
    sum16 = pointwise[pointwise.index("__device__ __forceinline__ float sum16"):
                      pointwise.index('extern "C" __global__ void qknorm')]
    source = (flags + _ATTN_HOST + pair + sum16 + kernels._ATTENTION + kernels._GROUPED
              + _LAUNCH[:_LAUNCH.index('extern "C"')] + _ATTN_LAUNCH)
    lib = _compile(tmp_path_factory.mktemp("attention")/"host.so", source)
    lib.attention_host.argtypes = [ct.c_void_p]*5 + [ct.c_int]*6
    lib.attention_host.restype = None
    return bf16, lib


@pytest.mark.parametrize("g", [2, 3, 4, 6])
@pytest.mark.parametrize("splits", [1, 4])
def test_grouped_attention(attention, g, splits):
    bf16, lib = attention
    rng = np.random.default_rng(75+g)
    batch, kv, cap = 2, 2 if g == 6 else 1, 39
    h = kv*g
    slot = np.array([[0, 34], [0, 1]], np.int32)  # uneven splits and inactive CTAs
    q, k, v = [native._cast(rng.standard_normal(shape).astype(np.float32), bf16)
               for shape in [(batch, h, 128), (batch, kv, cap, 128), (batch, kv, cap, 128)]]
    fq, fk, fv = map(native._float32, (q, k, v))
    ref = np.empty_like(fq)
    for b in range(batch):
        length = slot[b, 1]+1
        for head in range(h):
            score = fk[b, head//g, :length] @ fq[b, head] / np.float32(np.sqrt(128))
            weight = np.exp(score - score.max())
            ref[b, head] = (weight/weight.sum()) @ fv[b, head//g, :length]
    results = []
    for grouped in (0, 1):
        out = np.zeros_like(q)
        lib.attention_host(*(x.ctypes.data for x in (q, k, v, slot, out)), batch, h, kv, cap, splits, grouped)
        results.append(native._float32(out))
    tol = 0.004 if bf16 else 0.0005
    for actual in results:
        np.testing.assert_allclose(actual, ref, atol=2e-6, rtol=tol)
    np.testing.assert_allclose(*results, atol=3e-6, rtol=2*tol)


def test_sweep_profiles():
    assert kernels.DEFAULT_PROFILE == "p4"
    assert kernels.PROFILES["p4"] == kernels.PROFILES["s_wm1_fused"]
    assert kernels.PROFILES["p4_wm1"] == kernels.PROFILES["v_wm1_fused"]
    for prefix in ("s", "v"):
        for variant in ("grp", "grp_fused", "wm1_fused", "wm1_nogrp", "wm2_fused", "fused", "wm1_nf"):
            if prefix == "v" and variant in ("fused", "wm1_nf"):
                continue
            cfg = kernels.PROFILES[f"{prefix}_{variant}"]
            assert cfg.vec_w == (prefix == "v")
            assert cfg.grouped_attn == (variant not in ("wm1_nogrp", "fused"))
            assert cfg.fused_gate_up == (variant not in ("grp", "wm1_nf"))
            assert cfg.wide_b64 == {"wm1": 1281, "wm2": 128}.get(variant.split("_")[0], 0)
            assert cfg.b4_h2w_opt


@pytest.mark.parametrize("profile", kernels.PROFILES)
def test_module_and_graph(profile):
    cfg, weights = _model()
    cfg = replace(cfg, heads=12)  # G=6, including a partial second tile
    d = object.__new__(native.Driver)
    d.compute_major, d.compute_minor = 10, 3
    d.lib = SimpleNamespace(cuModuleLoadData=lambda *args: 0, cuModuleUnload=lambda *args: 0,
                            cuModuleGetFunction=lambda *args: 0)
    config = kernels.PROFILES[profile]
    with ExitStack() as d.stack, patch.object(native, "_compile", return_value=b"") as compile_module:
        d.load_kernels(cfg, False, kernel_profile=profile)
        src = compile_module.call_args.args[0]
        assert ("void attention_decode_grouped(" in src) == config.grouped_attn
        assert ("attention_decode_grouped" in d.functions) == config.grouped_attn
        assert "attention_decode_fast" in d.functions
        assert f"#define B4_H2W_OPT {int(config.b4_h2w_opt)}" in src
        for op in _H2_OPS:
            name = kernels.linear_name("h2_w", op, 4)
            assert f"__launch_bounds__(128,{8 if config.b4_h2w_opt else 5}) {name}" in src
        # Trace without allocating the long-context device buffer.
        d.alloc = lambda size, owner: 0x10000
        host = MockDriver(d.stack)
        d.pinned, d.lock = host.pinned, host.lock
        d.wipe, d.bind, d.launch, d.blas = Mock(), Mock(), Mock(), None
        with closing(native.BatchEpisode(d, cfg, weights, 1025, 1, 37, 64, kernel_profile=profile)) as ep:
            ep._record()
            calls = {c.args[0]: c.args[1:3] for c in d.launch.call_args_list}
            assert calls.keys() <= d.functions.keys()
            if config.grouped_attn:
                assert calls["attention_decode_grouped"] == (64*2*2*9, kernels.GROUPED_THREADS)
            else:
                assert calls["attention_decode_fast"] == (64*12*9, 256)
            assert calls["merge_fast"] == (64*12, 16)
            assert ("swiglu" in calls) != config.fused_gate_up
            width = 128 if config.wide_b64 else 64
            for op in ("gate_up", "gate_up_swiglu"):
                name = kernels.linear_name("mma", op, 64)
                active = (op == "gate_up_swiglu") == config.fused_gate_up
                assert (name in d.functions) == (name in src) == active
                if active:
                    assert calls[name] == (cfg.ffn//width*(1 if config.fused_gate_up else 2), 256)
            assert calls[kernels.linear_name("mma", "qkv", 64)] == ((12+2*2)*128//width, 256)
        other = "p3" if profile != "p3" else "p4"
        with pytest.raises(ValueError, match="kernel profile"):
            native.Episode(d, cfg, weights, 2, 1, 37, kernel_profile=other)


@pytest.mark.parametrize("batch,g,capacity", [(1, 2, 512), (4, 1, 513), (4, 2, 512), (4, 2, 32768)])
def test_attention_fallback_and_splits(batch, g, capacity):
    cfg, weights = _model()
    cfg = replace(cfg, heads=cfg.kv_heads*g)
    with ExitStack() as stack:
        d = BatchDriver(stack)
        d.alloc = lambda size, owner: 0x10000
        d.launch, d.wipe = Mock(), Mock()
        with closing(native.BatchEpisode(d, cfg, weights, capacity, 1, 37, batch,
                                         kernel_profile="p4", awq_mode="h2_w")) as ep:
            ep._record()
            calls = {c.args[0]: c.args[1:3] for c in d.launch.call_args_list}
            splits = 1 if capacity == 512 else 5 if capacity == 513 else 128
            assert ep.fast_splits == splits
            if batch == 1 or g == 1:
                assert calls["attention_decode_fast"] == (batch*cfg.heads*splits, 256)
            else:
                assert calls["attention_decode_grouped"] == (batch*cfg.kv_heads*splits, kernels.GROUPED_THREADS)
            assert ("merge_fast" in calls) == (splits > 1)
            assert ("swiglu" in calls) == (batch > 1)


class _ProfileDriver(BatchDriver):
    stream = None
    lib = SimpleNamespace(cuEventRecord=lambda *args: 0)
    sync = staticmethod(lambda: None)
    event = staticmethod(lambda owner: 0)
    elapsed_ms = staticmethod(lambda start, end: 1.)

    def launch(self, name, blocks, threads, pointers, dims=()):
        assert name in native._BASE_KERNELS + kernels.kernel_names(self.kernel_profile)
        MockDriver.launch(self, name, blocks, threads, pointers, dims)
        self._output(name, pointers, dims)


def _check_cli(directory):
    assert "torch" not in sys.modules
    path = Path(directory)
    inputs, output = path/"prompts.json", path/"report.json"
    inputs.write_text("[[1,2],[3]]")
    (path/"config.json").write_text(json.dumps(dict(
        model_type="qwen3", hidden_size=512, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, intermediate_size=1024, rms_norm_eps=1e-6, vocab_size=40,
        quantization_config=dict(quant_method="awq", version="gemm", bits=4, group_size=128, zero_point=True))))
    tokenizer = SimpleNamespace(vocab_size=37, eos_token_ids=())

    def run(profile, *options):
        flags = [] if profile == "p4" else ["--kernel-profile", profile]
        with patch.object(native, "Driver", _ProfileDriver), patch.object(
                cuda.BackendChecks, "tokenizer", return_value=tokenizer), patch.object(
                native, "load_weights", return_value=_model()[1]) as load:
            bench.main(["--model", directory, "--prompts-file", str(inputs), "--out-json", str(output),
                        "--max-new", "2", "--warmup", "0", "--iters", "1", *flags, *options])
            assert load.call_args.args[0].kernel_profile == profile
        rows = json.loads(output.read_text())["results"]
        assert all(row["kernel_profile"] == profile and not row["torch_in_sys_modules"] for row in rows)
        return rows

    for profile in ("p4", "p3", "s_wm1_nf", "v_wm1_nogrp"):
        rows = run(profile, "--batches", "1,4", "--profile-ops")
        assert rows[0]["awq_mode"] == "h2_w" and "attention_decode_fast" in rows[0]["profile_ops"]
        ops = rows[1]["profile_ops"]
        assert ("swiglu" in ops) == (profile in ("p3", "s_wm1_nf"))
        assert ("attention_decode_grouped" in ops) == (profile in ("p4", "s_wm1_nf"))
    for profile, config in kernels.PROFILES.items():
        if not config.b4_h2w_opt:
            continue
        row, = run(profile, "--batches", "4", "--awq-mode", "h2_w", "--telemetry")
        assert row["awq_mode"] == "h2_w"
        assert "swiglu" in row["kernel_attributes"]
        for op in _H2_OPS:
            assert kernels.linear_name("h2_w", op, 4) in row["kernel_attributes"]


def test_cli(tmp_path):
    _blocked("from selkie.tests.test_cuda_serve_pass4 import _check_cli\n"
             f"_check_cli({str(tmp_path)!r})\n")
