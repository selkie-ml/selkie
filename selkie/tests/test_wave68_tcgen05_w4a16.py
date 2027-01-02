"""CPU contracts for the dedicated Blackwell W4A16 module and captured decode."""
import ast
from contextlib import ExitStack, closing
import ctypes as ct
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import re
import subprocess
import sys
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from selkie.backends.cuda_cute import pure_decode, pure_moe, pure_serve_engine as native, pure_wave48
from selkie.backends.cuda_cute import tcgen05_w4a16 as tc
from selkie.cli import _imports
from selkie.tests.test_cuda_serve_pass2 import _HOST_SHIM
from selkie.tests.test_cuda_serve_pass4 import _compile


def _model(moe=False):
    """Two layers with Qwen3-8B or Qwen3-30B-A3B projection dimensions."""
    d, kv, f = (2048, 512, 6144) if moe else (4096, 1024, 12288)
    cfg = native._Decoder(2, 32, kv//128, 128, 1e-6, 1e6, 1., {}, d, f, group_size=128,
                          moe_experts=128 if moe else 0, moe_top_k=8 if moe else 0,
                          moe_ffn=768 if moe else 0, quant_format="awq")
    weights = dict.fromkeys(("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight", "freq"), 256)
    for i in range(cfg.layers):
        layer = f"model.layers.{i}."
        weights[layer+"input_layernorm.weight"] = weights[layer+"post_attention_layernorm.weight"] = 512
        matrices = [("self_attn."+name, n, k) for name, n, k in pure_moe._attention(cfg)]
        if moe:
            weights[layer+"mlp.gate.weight"] = 768
            for proj in ("gate", "up", "down"):
                for tensor in ("qweight", "scales"):
                    weights[layer+f"mlp.experts.{proj}.{tensor}"] = 1024
        else:
            matrices.extend((("mlp.gate", f, d), ("mlp.up", f, d), ("mlp.down", d, f)))
        for proj, n, k in matrices:
            key = layer+proj+"_proj."
            cfg.shapes[key+"qweight"] = (k, n//8)
            for suffix in ("qweight", "qzeros", "scales", "bias"):
                weights[key+suffix] = (len(weights)+1)*256
    return cfg, weights


@pytest.mark.parametrize("cc,ok", [((10, 3), True), ((10, 0), True), ((8, 9), False),
                                   ((8, 0), False), ((9, 0), False), ((10, 1), False), ((12, 0), False)])
def test_eligibility(cc, ok):
    d = SimpleNamespace(compute_major=cc[0], compute_minor=cc[1], max_smem_per_block_optin=98352)
    cfg, _ = _model()
    assert tc.supports_driver(d) is ok
    assert tc.supports_model(d, cfg, bf16=False, pair_packed=True) is ok
    for changes in (dict(group_size=64), dict(head_dim=64), dict(width=4095), dict(ffn=12287)):
        assert not tc.supports_model(d, replace(cfg, **changes), bf16=False, pair_packed=True)
    assert not tc.supports_model(d, cfg, bf16=True, pair_packed=True)
    assert not tc.supports_model(d, cfg, bf16=False, pair_packed=False)
    assert tc.supports_model(d, replace(cfg, moe_experts=128, ffn=1), bf16=False, pair_packed=True) is ok
    d.max_smem_per_block_optin -= 1
    assert not tc.supports_driver(d)
    del d.max_smem_per_block_optin
    assert not tc.supports_driver(d)


@pytest.mark.parametrize("op,n,k,kv,ctas,split16,bk64", [
    ("qkv", 4096, 4096, 1024, 48, 1, 64),
    ("residual", 4096, 4096, 0, 32, 3, 128),
    ("gate_up_swiglu", 12288, 4096, 0, 96, 1, 64),
    ("residual", 4096, 12288, 0, 32, 3, 128),
    ("qkv", 4096, 2048, 512, 40, 1, 64),
    ("residual", 2048, 4096, 0, 16, 3, 128),
    ("qkv", 4096, 2048, 256, 36, 1, 128),
    ("residual", 4608, 384, 0, 36, 1, 128),
    ("residual", 4736, 384, 0, 37, 1, 64),
    ("residual", 128, 256, 0, 1, 1, 128),
    ("residual", 128, 384, 0, 1, 3, 128),
])
def test_plans(op, n, k, kv, ctas, split16, bk64):
    fused = op == "gate_up_swiglu"
    for batch in (1, 4, 32):
        assert tc.select_plan(batch, op, n, k, kv) is None
    p = tc.select_plan(16, op, n, k, kv)
    suffix = "seq_s2_bk128" if fused else "s2_bk128"
    assert p == tc.Tcgen05Plan(f"tcgen05_w4a16_m16_{op}_{suffix}",
                              "tcgen05_w4a16_reduce_residual" if split16 > 1 else None,
                              16, op, 160, 73776, ctas*split16, split16,
                              16*n//256 if split16 > 1 else 0, 4*16*3*n if split16 > 1 else 0)
    suffix = "s2_bk64_dual_p8" if fused else f"s2_bk{bk64}_p8"
    size = 81968 if fused else (98352 if bk64 == 128 else 49200)
    assert tc.select_plan(64, op, n, k, kv) == tc.Tcgen05Plan(
        f"tcgen05_w4a16_m64_{op}_{suffix}", None, 64, op, 288, size, ctas, 1, 0, 0)
    with pytest.raises(FrozenInstanceError):
        p.sk = 1


def test_plan_limits():
    for args in (("unknown", 128, 128), ("qkv", 128, 128), ("qkv", 128, 128, 129),
                 ("residual", 0, 128), ("residual", 128, 127), ("gate_up_swiglu", 129, 128),
                 ("gate_up_swiglu", 262144, 262144)):
        assert tc.select_plan(16, *args) is None
    assert tc.select_plan(16, "residual", 4096, 4096, sm_count=16).sk == 1
    assert tc.select_plan(64, "qkv", 4096, 4096, 1024, sm_count=24).smem_bytes == 98352
    assert tc.tensor_sizes(128, 128) == {"w_tc": 8192, "z_tc": 256, "s_tc": 256}


def test_isolated_source():
    src = tc.source()
    assert "tcgen05.mma.cta_group::1.kind::f16" in src
    assert "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64" in src
    assert "Fault" not in src and "atomic" not in src
    assert "static_assert(sizeof(Control<2>) == 48)" in src
    assert src.index("if(count<=0)") < src.index("unsigned d=setup(")
    assert tc.MAX_DYNAMIC_SMEM_BYTES == 98352
    for size, count in ((73776, 3), (49200, 2), (98352, 2), (81968, 1)):
        assert src.count(f"static_assert(P::bytes == {size});") == count
    expected = {"repack_pair_to_tcgen05", "repack_meta_to_tcgen05"}
    for op in ("qkv", "residual", "gate_up_swiglu"):
        expected.add("tcgen05_w4a16_reduce_"+op)
        for m in (16, 64):
            for n in (128, 8192):
                expected.add(tc.select_plan(m, op, n, 4096, 128).name)
    entries = re.findall(r'extern "C" __global__ (?:__launch_bounds__\([^)]+\)\s+)?void (\w+)\(', src)
    assert len(entries) == 13 and set(entries) == expected == set(tc.KERNELS)
    assert src.count("__launch_bounds__(288, 4)") == 5
    assert src.count("__launch_bounds__(160, 6)") == 3
    for profile in pure_wave48.DEVICES.values():
        assert "tcgen05" not in pure_wave48.source(profile)
        assert "tcgen05" not in pure_decode.source(False, True, profile)
    assert "tcgen05" not in pure_moe.source()


@pytest.mark.parametrize("minor", [0, 3])
def test_nvrtc_targets(monkeypatch, minor):
    rtc = Mock()
    rtc.nvrtcCreateProgram.return_value = rtc.nvrtcDestroyProgram.return_value = 0
    rtc.nvrtcGetProgramLogSize.return_value = rtc.nvrtcGetProgramLog.return_value = 0
    rtc.nvrtcGetPTXSize.return_value = rtc.nvrtcGetPTX.return_value = 0
    rtc.nvrtcCompileProgram.side_effect = [1, 0]
    monkeypatch.setattr(native, "_library", lambda *names: rtc)
    with pytest.raises(ValueError):
        native._compile_tcgen05("source", 8, 9)
    native._compile_tcgen05("source", 10, minor)
    assert [c.args[2][2] for c in rtc.nvrtcCompileProgram.call_args_list] == [
        f"--gpu-architecture={arch}_10{minor}a".encode() for arch in ("sm", "compute")]
    assert rtc.nvrtcDestroyProgram.call_count == 2
    rtc.nvrtcGetPTX.assert_called_once()


class _Driver(native.Driver):
    """Exercise real module loading and episode geometry with synthetic addresses."""
    def __init__(self, stack, cc=(10, 3), free=80 << 30):
        self.stack, self.lock, self.blas = stack, RLock(), None
        self.compute_major, self.compute_minor = cc
        self.max_smem_per_block_optin = 101376 if cc == (8, 9) else 232448
        self.sm_count = 58 if cc == (8, 9) else 18
        self.memory = lambda: (free, free)
        self.addr = 1 << 32
        self.bind, self.sync, self.wipe = Mock(), Mock(), Mock()
        self.launch, self.launch_grid = Mock(), Mock()
        self.lib = SimpleNamespace(cuModuleLoadData=Mock(return_value=0), cuModuleUnload=Mock(return_value=0),
                                   cuModuleGetFunction=Mock(return_value=0), cuFuncSetAttribute=Mock(return_value=0))

    def alloc(self, size, owner):
        self.addr += size
        return self.addr-size

    def pinned(self, size, owner):
        buf = ct.create_string_buffer(size)
        owner.callback(lambda: buf)
        return ct.addressof(buf)


@pytest.fixture
def compiler(monkeypatch):
    compile_targets = Mock(return_value=b"binary")
    monkeypatch.setattr(native, "_compile_targets", compile_targets)
    return compile_targets


@pytest.mark.parametrize("cc,bf16,group,profile", [
    ((8, 9), False, 128, None), ((9, 0), False, 128, None), ((8, 0), False, 128, None),
    ((10, 3), True, 128, None), ((10, 3), False, 64, None), ((10, 3), False, 128, "p3"),
])
def test_no_module(compiler, cc, bf16, group, profile):
    cfg, w = _model()
    with ExitStack() as stack:
        d = _Driver(stack, cc)
        d.load_kernels(replace(cfg, group_size=group), bf16, profile)
        compiler.assert_called_once()
        assert "tcgen05" not in compiler.call_args.args[0]
        d.lib.cuModuleLoadData.assert_called_once()
        assert not d.tcgen05_functions and set(tc.KERNELS).isdisjoint(d.functions)
        if cc == (8, 9):
            with closing(native.Episode(d, cfg, w, 128, 1, 256, batch_size=64)) as ep:
                assert not ep.use_tcgen05
                ep._decode(64)
                names = [c.args[0] for c in d.launch.call_args_list]
                assert "tmma_qkv_b64" in names and "repack_pair_to_mma" in names
                assert not any("tcgen05" in c.args[0] for c in d.launch_grid.call_args_list)


def _check_module(d, compiler):
    assert compiler.call_args.args == (tc.source(), ["sm_103a", "compute_103a"])
    assert set(d.tcgen05_functions) == set(tc.KERNELS) <= d.functions.keys()
    assert tc.has_kernels(d)
    attrs = {name: (index, size.value) for fn, index, size in (c.args for c in d.lib.cuFuncSetAttribute.call_args_list)
             for name, handle in d.tcgen05_functions.items() if handle is fn}
    assert attrs == {name: (8, size) for name, size in tc.KERNEL_SMEM.items()}


def _check_launches(ep):
    d, cfg, b, w = ep.driver, ep.cfg, ep.buf, ep.weights
    batch, kv = ep.batch_size, cfg.kv_heads*128
    calls = [c for c in d.launch_grid.call_args_list if c.args[0] in tc.KERNELS]
    expected = [("qkv", "self_attn", ("q", "k", "v"), "norm", "q", 4096, cfg.width),
                ("residual", "self_attn", ("o",), "context", "x", cfg.width, 4096)]
    if not cfg.moe_experts:
        expected.extend([("gate_up_swiglu", "mlp", ("gate", "up"), "norm", "gate", cfg.ffn, cfg.width),
                         ("residual", "mlp", ("down",), "gate", "x", cfg.width, cfg.ffn)])
    assert len(calls) == cfg.layers*len(expected)
    reductions = []
    for j, call in enumerate(calls):
        layer, idx = divmod(j, len(expected))
        op, prefix, names, src, dst, n, k = expected[idx]
        p = tc.select_plan(batch, op, n, k, kv)
        args = [b[src]]
        for name in names:
            key = f"model.layers.{layer}.{prefix}.{name}_proj."
            args.extend(w[key+s] for s in ("w_tc", "z_tc", "s_tc", "bias"))
        args.extend([None]*(13-len(args)))
        args.extend((b[dst], b["k"] if op == "qkv" else None, b["v"] if op == "qkv" else None,
                     b.get("tcgen05_partial")))
        dims = (batch, n, k, kv, p.sk)
        assert call.args == (p.name, (p.grid_x,), (p.threads,), tuple(args), dims)
        assert call.kwargs == {"dynamic_smem": p.smem_bytes}
        if p.sk > 1:
            reductions.append((p.reduce_name, p.reduce_grid_x, 256, tuple(args), dims))
    assert [c.args for c in d.launch.call_args_list if c.args[0].startswith("tcgen05_w4a16_reduce")] == reductions
    assert ("tcgen05_partial" in b) == (batch == 16)
    assert "tmma_partial" not in b
    assert not any(c.args[0].startswith(("tmma_", "repack_pair_to_mma")) for c in d.launch.call_args_list)


def test_dense_episodes(compiler):
    cfg, w = _model()
    with ExitStack() as stack:
        d = _Driver(stack)
        d.load_kernels(cfg, False)
        _check_module(d, compiler)
        assert compiler.call_count == d.lib.cuModuleLoadData.call_count == 2
        for batch in (1, 16, 64, 4):
            d.launch.reset_mock()
            d.launch_grid.reset_mock()
            with closing(native.Episode(d, cfg, w, 128, 1, 256, batch_size=batch)) as ep:
                assert ep.use_tcgen05 == (batch in (16, 64))
                ep._decode(batch)
                names = [c.args[0] for c in d.launch.call_args_list]
                if ep.use_tcgen05:
                    _check_launches(ep)
                    for repack in ("repack_pair_to_tcgen05", "repack_meta_to_tcgen05"):
                        assert names.count(repack) == (cfg.layers*7 if batch == 16 else 0)
                    d.launch.reset_mock()
                    ep._decode(1)
                    assert any(c.args[0] == "awq_panel_gemv_qkv_h2_w" for c in d.launch.call_args_list)
                else:
                    assert ("awq_panel_gemv_qkv_h2_w" if batch == 1 else "tmma_qkv_b4_sk1") in names
                    assert not any(c.args[0] in tc.KERNELS for c in d.launch_grid.call_args_list)
    assert d.lib.cuModuleUnload.call_count == 2


def test_failed_repack_can_retry(compiler):
    cfg, w = _model()
    with ExitStack() as stack:
        d = _Driver(stack)
        d.load_kernels(cfg, False)
        d.launch.side_effect = [None, RuntimeError("metadata repack failed")]
        with pytest.raises(RuntimeError, match="metadata repack failed"):
            native.Episode(d, cfg, w, 128, 1, 256, batch_size=16)
        assert not any(key.endswith("_tc") for key in w)
        d.launch.side_effect = None
        with closing(native.Episode(d, cfg, w, 128, 1, 256, batch_size=16)) as ep:
            assert ep.use_tcgen05
            assert sum(key.endswith("_tc") for key in w) == cfg.layers*7*3


def test_failed_smem_optin_disables_dispatch(compiler):
    cfg, w = _model()
    with ExitStack() as stack:
        d = _Driver(stack)
        d.lib.cuFuncSetAttribute.side_effect = lambda fn, attr, size: int(size.value == 98352)
        d.load_kernels(cfg, False)
        assert not tc.has_kernels(d)
        with closing(native.Episode(d, cfg, w, 128, 1, 256, batch_size=64)) as ep:
            assert not ep.use_tcgen05
            ep._decode(64)
            assert "tmma_qkv_b64" in [c.args[0] for c in d.launch.call_args_list]


@pytest.mark.parametrize("stage", ["compile", "load"])
def test_optional_module_failure_falls_back(compiler, stage):
    cfg, w = _model()
    with ExitStack() as stack:
        d = _Driver(stack)
        if stage == "compile":
            compiler.side_effect = [b"base", RuntimeError("nvrtc rejected sm_103a")]
        else:
            d.lib.cuModuleLoadData.__name__ = "cuModuleLoadData"
            d.lib.cuModuleLoadData.side_effect = [0, 209]
        d.load_kernels(cfg, False)
        assert not d.tcgen05_functions and not tc.has_kernels(d)
        assert d.tcgen05_error
        for batch, expected in ((1, "awq_panel_gemv_qkv_h2_w"), (4, "tmma_qkv_b4_sk1"), (64, "tmma_qkv_b64")):
            d.launch.reset_mock()
            with closing(native.Episode(d, cfg, w, 128, 1, 256, batch_size=batch)) as ep:
                assert not ep.use_tcgen05
                ep._decode(batch)
                assert expected in [c.args[0] for c in d.launch.call_args_list]


def test_dense_mixed_batch_memory_admission(compiler):
    class _ExactBoundedDriver(_Driver):
        def __init__(self, stack, budget):
            super().__init__(stack, free=budget)
            self.budget = budget
            self.used = 0
            self.memory = lambda: (self.budget - self.used, self.budget)

        def alloc(self, size, owner):
            if self.used + size > self.budget:
                raise RuntimeError("CUDA OOM")
            self.used += size
            addr = super().alloc(size, owner)

            def _free(s=size):
                self.used -= s

            owner.callback(_free)
            return addr

    # Forward order: B=4 -> B=16 -> B=4 (fits one layout + arena + 128 MiB, not two layouts)
    cfg, w = _model()
    with ExitStack() as stack:
        d = _ExactBoundedDriver(stack, budget=345 << 20)
        d.load_kernels(cfg, False)
        with closing(native.Episode(d, cfg, w, 128, 1, 256, batch_size=4)) as ep4:
            assert not ep4.use_tcgen05 and ep4.awq_mode == "mma"
        with closing(native.Episode(d, cfg, w, 128, 1, 256, batch_size=16)) as ep16:
            assert not ep16.use_tcgen05 and ep16.awq_mode == "mma"
            ep16._decode(16)
            assert "tmma_qkv_b16" in [c.args[0] for c in d.launch.call_args_list]
        assert not any(key.endswith("_tc") for key in w)
        with closing(native.Episode(d, cfg, w, 128, 1, 256, batch_size=4)) as ep4b:
            assert not ep4b.use_tcgen05 and ep4b.awq_mode == "mma"

    # Reverse order: B=16 -> B=4 -> B=16 (TC succeeds, B=4 cleanly falls back to h2_w, B=16 still succeeds)
    cfg2, w2 = _model()
    with ExitStack() as stack:
        d = _ExactBoundedDriver(stack, budget=345 << 20)
        d.load_kernels(cfg2, False)
        with closing(native.Episode(d, cfg2, w2, 128, 1, 256, batch_size=16)) as ep16:
            assert ep16.use_tcgen05
        d.launch.reset_mock()
        with closing(native.Episode(d, cfg2, w2, 128, 1, 256, batch_size=4)) as ep4:
            assert not ep4.use_tcgen05 and ep4.awq_mode == "h2_w"
            ep4._decode(4)
            assert "awq_panel_gemm_qkv_h2_w_b4" in [c.args[0] for c in d.launch.call_args_list]
        assert not any(key.endswith("w_mma") for key in w2)
        with closing(native.Episode(d, cfg2, w2, 128, 1, 256, batch_size=16)) as ep16b:
            assert ep16b.use_tcgen05

    # Transactional rollback of _ensure_direct_mma on mid-repack failure
    cfg3, w3 = _model()
    with ExitStack() as stack:
        d = _ExactBoundedDriver(stack, budget=400 << 20)
        d.load_kernels(cfg3, False)
        used_before = d.used
        d.launch.side_effect = [None, RuntimeError("mma repack failed")]
        with pytest.raises(RuntimeError, match="mma repack failed"):
            native.Episode(d, cfg3, w3, 128, 1, 256, batch_size=4)
        assert not any(key.endswith("w_mma") for key in w3)
        assert d.used == used_before


@pytest.mark.parametrize("batch", [16, 64])
@pytest.mark.parametrize("cached", [True, False])
def test_moe_episodes(compiler, batch, cached):
    cfg, w = _model(moe=True)
    with ExitStack() as stack:
        d = _Driver(stack, free=80 << 30 if cached else 128 << 20)
        d.load_kernels(cfg, False)
        _check_module(d, compiler)
        assert compiler.call_count == d.lib.cuModuleLoadData.call_count == 3
        with closing(native.Episode(d, cfg, w, 128, 2, 256, batch_size=batch)) as ep:
            assert ep.use_tcgen05 and "attention_mma" not in ep.buf
            assert ("attention_tc" in ep.buf) == cached
            assert not any(key.endswith("_tc") for key in w)
            start = ep.buf["attention_tc" if cached else "moe_scratch"]
            ptr = start
            for i in range(cfg.layers):
                if not cached:
                    ptr = start
                for proj, n, k in pure_moe._attention(cfg):
                    key = f"model.layers.{i}.self_attn.{proj}_proj."
                    for suffix, size in tc.tensor_sizes(n, k).items():
                        assert ep.weights[key+suffix] == ptr and ptr % 256 == 0
                        ptr += size
            assert ptr <= ep.base+ep.size
            assert len(d.launch.call_args_list) == (8*cfg.layers if cached else 0)
            d.launch.reset_mock()
            ep._decode(batch)
            _check_launches(ep)
            names = [c.args[0] for c in d.launch.call_args_list]
            assert names.count("moe_gate_up_swiglu_grouped_mma") == cfg.layers
            for repack in ("repack_pair_to_tcgen05", "repack_meta_to_tcgen05"):
                assert names.count(repack) == (0 if cached else 4*cfg.layers)


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    """Run the real pair and TC repackers, half2 operations and split epilogues on CPU."""
    src = tc.source()
    cuda = src[src.index("#define DEVICE"):src.index("DEVICE uint4 stream_weight")]
    scale = src[src.index("struct Bias"):src.index("// PTX register widths")]
    # Emulate the one upper-nibble lop3 instruction. The shared host shim
    # already implements the corresponding low-nibble instruction.
    scale = scale.replace('asm("lop3.b32 %0,%1,0x00f000f0,0x64006400,0xea;" : "=r"(upper) : "r"(word));',
                          'upper=(word&0x00f000f0u)|0x64006400u;')
    reduce = src[src.index("template<int OP>\nDEVICE void reduce_split"):src.index('extern "C" __global__ __launch')]
    code = _HOST_SHIM.removesuffix(pure_decode._DOT) + r"""
struct { int x; } blockIdx, blockDim;
#define __hsub2_rn __hsub2
uint2 make_uint2(unsigned x,unsigned y) { return {x,y}; }
__half2 __hmul2_rn(__half2 a,__half2 b) { return {B(a.x*b.x),B(a.y*b.y)}; }
""" + cuda + scale + reduce + r"""
extern "C" void dequant(const unsigned* q,const unsigned* z,const unsigned* s,
        uint4* panel,unsigned* zeros,B* scales,uint4* w,unsigned char* ztc,B* stc,
        uint4* out,int n,int k) {
    int groups=k/128;
    for(idx=0;idx<n*(k/32);++idx) repack_awq_pair(q,panel,n,k/8,0);
    for(idx=0;idx<n*groups/4;++idx) {
        repack_awq(z,zeros,n,groups,1);
        repack_awq(s,scales,n,groups,2);
        zeros[idx]|=0xf0f0f0f0u;
    }
    blockDim.x=256;
    for(int i=0;i<n*(k/32);++i) {
        blockIdx.x=i/256;
        threadIdx.x=i%256;
        repack_pair_to_tcgen05(panel,w,n,k);
        repack_meta_to_tcgen05(zeros,scales,ztc,stc,n,groups);
    }
    for(int i=0;i<n*(k/32);++i) {
        int meta=i/(4*n)*n+i%n;
        B val=stc[meta];
        for(int j=0;j<4;++j)
            out[4*i+j]=scaled8(((unsigned*)(w+i))[j],make_bias(ztc[meta]),{val,val});
    }
}
extern "C" void reduce_host(int op,float* partial,B* y0,B* y1,B* y2,B* b0,B* b1,B* b2,
                            int m,int n,int kv,int sk) {
    Args a={};
    a.partial=partial; a.y0=y0; a.y1=y1; a.y2=y2;
    a.a.bias=b0; a.b.bias=b1; a.c.bias=b2;
    a.M=m; a.N=n; a.KV=kv; a.sk=sk;
    blockDim.x=256;
    for(int i=0;i<m*(n+2*kv);++i) {
        blockIdx.x=i/256;
        threadIdx.x=i%256;
        if(op==0) reduce_split<QKV>(a);
        if(op==1) reduce_split<RESIDUAL>(a);
        if(op==2) reduce_split<GATE_UP_SWIGLU>(a);
    }
}
"""
    lib = _compile(tmp_path_factory.mktemp("wave68")/"host.so", code)
    lib.dequant.argtypes = [ct.c_void_p]*10 + [ct.c_int]*2
    lib.reduce_host.argtypes = [ct.c_int] + [ct.c_void_p]*7 + [ct.c_int]*4
    lib.dequant.restype = lib.reduce_host.restype = None
    return lib


@pytest.mark.parametrize("n,k", [(128, 128), (384, 640)])
def test_bit_exact_dequant(host, n, k):
    rng = np.random.default_rng(68)
    groups = k//128
    q = rng.integers(16, size=(k, n), dtype=np.uint32)
    z = rng.integers(16, size=(groups, n), dtype=np.uint32)
    scales = rng.normal(0, .02, (groups, n)).astype(np.float16)
    # Exercise every (digit, zero) combination, signed zeros, subnormals,
    # and values near the high end of the finite FP16 product range.
    q[:16, :16] = np.arange(16)[:, None]
    z[0, :16] = np.arange(16)
    scales[0, :16] = [0., -0., 2**-24, -2**-24, 1e-6, -1e-6, 1e-4, -1e-4,
                      .01999, -.01999, 1., -1., 32., -32., 4000., -4000.]

    def pack(a):
        return np.bitwise_or.reduce(a.reshape(len(a), -1, 8) << (4*np.array(native._AWQ_SHIFTS, np.uint32)), -1)

    raw = (pack(q), pack(z), scales)
    panel = np.empty((n//4, k//8, 4), np.uint32)
    zeros = np.empty((n//4, groups), np.uint32)
    s_panel = np.empty((n//4, groups, 4), np.float16)
    w = np.empty((k//32, n, 4), np.uint32)
    ztc, stc = np.empty(z.shape, np.uint8), np.empty_like(scales)
    out = np.empty((k//32, n, 32), np.float16)
    arrays = (*raw, panel, zeros, s_panel, w, ztc, stc, out)
    host.dequant(*(a.ctypes.data for a in arrays), n, k)
    np.testing.assert_array_equal(w, panel.reshape(n//4, k//32, 4, 4).transpose(1, 0, 3, 2).reshape(w.shape))
    np.testing.assert_array_equal(ztc, z)
    np.testing.assert_array_equal(stc.view(np.uint16), scales.view(np.uint16))
    got = out.transpose(0, 2, 1).reshape(k, n)
    expected = native._dequant_awq(*raw).astype(np.float16)
    np.testing.assert_array_equal(got.view(np.uint16), expected.view(np.uint16))


@pytest.mark.parametrize("op", [0, 1, 2], ids=["qkv", "residual", "gate_up_swiglu"])
@pytest.mark.parametrize("bias", [False, True])
def test_split_epilogue(host, op, bias):
    rng = np.random.default_rng(68)
    m, n, kv, sk = 16, 256, 128 if op == 0 else 0, 3
    parts = rng.normal(size=(2 if op == 2 else 1, sk, m, n+2*kv)).astype(np.float32)
    outputs = [rng.normal(size=(m, width)).astype(np.float16) for width in (n, kv, kv)]
    residual = outputs[0].astype(np.float32)
    biases = [rng.normal(size=width).astype(np.float16) for width in (n, kv or n, kv)]
    host.reduce_host(op, parts.ctypes.data, *(y.ctypes.data for y in outputs),
                     *(b.ctypes.data if bias else None for b in biases), m, n, kv, sk)
    y = parts.sum(axis=1).astype(np.float16).astype(np.float32)

    def biased(a, j):
        return (a + (biases[j] if bias else 0)).astype(np.float16).astype(np.float32)

    if op == 0:
        for j, a in enumerate(np.split(y[0], [n, n+kv], axis=1)):
            np.testing.assert_array_equal(outputs[j], biased(a, j))
    elif op == 1:
        expected = (residual + (y[0] + (biases[0] if bias else 0))).astype(np.float16)
        np.testing.assert_array_equal(outputs[0], expected)
    else:
        g = biased(y[0], 0)
        expected = (g/(1+np.exp(-g))*biased(y[1], 1)).astype(np.float16)
        np.testing.assert_allclose(outputs[0], expected, rtol=1e-3, atol=2**-24)


def test_imports():
    for mod in (tc, pure_moe, pure_decode, pure_wave48, native, sys.modules[__name__]):
        for line, name in _imports(ast.parse(Path(mod.__file__).read_text()), mod.__package__):
            assert name.partition(".")[0] not in {"torch", "mlx"}, (mod, line)
    subprocess.run([sys.executable, "-B", "-c", """
import sys
from selkie.backends.cuda_cute import pure_serve_engine, tcgen05_w4a16
assert not {"torch", "mlx"}.intersection(sys.modules)
"""], check=True)
