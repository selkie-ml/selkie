"""CPU contracts for CUDA glue and HIP checkpoint and decode lowering."""

import ctypes as ct
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from selkie.backends.cuda_cute import glue_kernels as cuda
from selkie.backends.rocm_hip import live_cert, serve_adapter
from selkie.backends.rocm_hip.real_model import MODELS
from selkie.ir import OpNode, TensorSpec
from selkie.ops import OpKind
from selkie.rope import RoPESpec, compute_inv_freq_f32, compute_rope_mscale_f32


def test_import_is_cpu_only():
    probe = """
import sys
def sentinel(event, args):
    if event == "ctypes.dlopen" and any(s in str(args[0]).lower() for s in ("cuda", "nvrtc")):
        raise AssertionError(args)
sys.addaudithook(sentinel)
from selkie.backends.cuda_cute.glue_kernels import CudaGlueRuntime
from selkie.backends.rocm_hip import serve_adapter, live_cert
CudaGlueRuntime().close()
assert "torch" not in sys.modules
"""
    subprocess.run([sys.executable, "-B", "-c", probe], check=True, cwd=Path(__file__).resolve().parents[2])


BASE = dict(num_attention_heads=32, num_key_value_heads=8, hidden_size=4096, rope_theta=500000.)
LLAMA3 = dict(rope_type="llama3", factor=8, low_freq_factor=1, high_freq_factor=4,
              original_max_position_embeddings=8192)
YARN = dict(rope_type="yarn", factor=4, original_max_position_embeddings=8192)
LINEAR = dict(type="linear", factor=2)
BAD_NUMBERS = [True, False, None, "1", 0, -1, float("nan"), float("inf"), -float("inf")]


@pytest.mark.parametrize("cfg,dim,theta", [
    (dict(BASE, model_type="llama", rope_scaling=None, rope_parameters=None), 128, 500000.),
    (dict(model_type="qwen2", hidden_size=3584, num_attention_heads=28,
          num_key_value_heads=4, rope_parameters=dict(rope_theta=1e6, rope_type="default")), 128, 1e6),
    (dict(model_type="qwen3", hidden_size=2048, head_dim=128, num_attention_heads=32), 128, 10000.),
    (dict(num_attention_heads=4, hidden_size=256, rope_layout="neox", rope_traditional=False), 64, 10000.),
])
def test_unscaled_config(cfg, dim, theta):
    assert cuda.validate_cuda_rope_config(cfg) == RoPESpec("neox", dim, dim, theta)


@pytest.mark.parametrize("source", ["rope_scaling", "rope_parameters"])
def test_llama31_config(source):
    cfg = dict(BASE, **{source: LLAMA3})
    expected = RoPESpec("neox", 128, 128, 500000., "llama3", (8., 1., 4., 8192.))
    assert cuda.validate_cuda_rope_config(cfg) == expected
    assert cuda.validate_cuda_rope_config(dict(cfg, rope_parameters=dict(LLAMA3, type="llama3"),
                                               rope_scaling=LLAMA3)) == expected


@pytest.mark.parametrize("changes", [
    dict(num_attention_heads=True), dict(num_attention_heads=0), dict(num_attention_heads=-2),
    dict(num_key_value_heads=False), dict(num_key_value_heads=0), dict(num_key_value_heads=3),
    dict(head_dim=True), dict(head_dim=0), dict(head_dim=127), dict(head_dim=512), dict(head_dim=128.),
    dict(hidden_size=True), dict(hidden_size=4097), dict(rope_parameters=[]), dict(rope_scaling=0),
    dict(rope_type="dynamic"), dict(type="mrope"), dict(rope_type="base", type="linear"),
    dict(rope_scaling=dict(factor=2)),
    dict(rope_scaling=LINEAR), dict(rope_parameters=YARN), dict(rope_scaling=dict(type="llama3")),
    dict(rope_parameters=dict(LLAMA3, low_freq_factor=4)), dict(rope_scaling=dict(LLAMA3, type="base")),
    dict(rope_traditional=True), dict(rope_pairing="interleaved"), dict(rope_layout="interleaved"),
    dict(rope_scaling=dict(rope_traditional=True)), dict(rope_parameters=dict(rope_pairing="interleaved")),
    dict(partial_rotary_factor=.5), dict(rotary_dim=64), dict(rope_parameters=dict(rotary_dim=64)),
])
def test_reject_unsupported_cuda_config(changes):
    with pytest.raises(ValueError):
        cuda.validate_cuda_rope_config(dict(BASE, **changes))


@pytest.mark.parametrize("cfg", [None, [], {}, dict(num_attention_heads=1)])
def test_incomplete_cuda_config(cfg):
    with pytest.raises(ValueError):
        cuda.validate_cuda_rope_config(cfg)


@pytest.mark.parametrize("changes", [
    dict(rope_theta=10000., rope_scaling=dict(rope_theta=500000.)),
    dict(rope_parameters=dict(LLAMA3, factor=2), rope_scaling=LLAMA3),
    dict(rope_parameters=dict(type="base"), rope_scaling=LLAMA3),
    dict(rope_parameters=dict(rope_layout="interleaved"), rope_pairing="neox"),
    dict(rope_parameters=dict(rope_traditional=False), rope_layout="interleaved"),
    dict(rope_traditional=1), dict(rope_layout="split"), dict(rope_pairing="other"),
    dict(rotary_dim=64, rope_parameters=dict(rotary_dim=128)), dict(rotary_dim=True),
    dict(partial_rotary_factor=.5, rope_scaling=dict(partial_rotary_factor=1)),
    dict(partial_rotary_factor=.5, rotary_dim=128), dict(partial_rotary_factor=.51),
    dict(rope_scaling=dict(YARN, truncate=0)), dict(rope_parameters=dict(type="yarn", factor=4)),
    dict(rope_parameters=dict(type="linear")), dict(rope_parameters=dict(LLAMA3, high_freq_factor=0.5)),
])
def test_invalid_even_with_opt_ins(changes):
    with pytest.raises(ValueError):
        cuda.validate_cuda_rope_config(dict(BASE, **changes), allow_interleaved=True,
                                       allow_partial=True, allowed_schedules=("base", "linear", "llama3", "yarn"))


@pytest.mark.parametrize("field", [
    "rope_theta", "factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings",
    "beta_fast", "beta_slow", "attention_factor", "partial_rotary_factor",
])
def test_invalid_rope_numbers(field):
    for bad in BAD_NUMBERS:
        with pytest.raises(ValueError, match=field):
            cuda.validate_cuda_rope_config(dict(BASE, rope_scaling={field: bad}))


def test_cuda_opt_ins_preserve_policy():
    cfg = dict(BASE, rope_traditional=True, rope_scaling=dict(LINEAR, partial_rotary_factor=.5),
               rope_parameters=dict(rope_layout="interleaved", rotary_dim=64))
    spec = cuda.validate_cuda_rope_config(cfg, allow_interleaved=True, allow_partial=True,
                                          allowed_schedules=("linear",))
    assert spec == RoPESpec("interleaved", 128, 64, 500000., "linear", (2.,))
    yarn = dict(YARN, beta_fast=16, beta_slow=2, attention_factor=1.2, truncate=False)
    spec = cuda.validate_cuda_rope_config(dict(BASE, rope_parameters=yarn), allowed_schedules=("yarn",))
    assert spec == RoPESpec("neox", 128, 128, 500000., "yarn", (4, 8192, 16, 2),
                            truncate=False, attention_factor=1.2)


def _kernels(source):
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack = []
    for ch in re.sub(r"//.*", "", source):
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in pairs.values():
            assert stack.pop() == ch
    assert not stack
    assert source.count("#ifndef") == source.count("#endif")
    symbols = re.findall(r'extern "C" __global__ void (\w+)\(', source)
    assert symbols and len(symbols) == len(set(symbols))
    return set(symbols)


SPECS = [RoPESpec(layout, 128, r) for layout in ("neox", "interleaved") for r in (64, 128)]
WIDTHS = (2048, 4096, 8192, 16384)
UNFUSED = {"qk_norm_unfused", "angles", "rope_kv_append_unfused", "add_residual_unfused", "rmsnorm_unfused"}


@pytest.mark.parametrize("spec", SPECS)
def test_qkv_and_standalone(spec):
    r, layout = spec.rotary_dim, spec.layout
    name, src = cuda.emit_post_qkv_glue_cuda(spec)
    suffix = "" if (r, layout) == (128, "neox") else f"_{layout}_h128_r{r}"
    assert name == "qk_norm_rope_kv_append" + suffix
    assert _kernels(src) == {name}
    assert "__shared__" not in src and "__syncthreads" not in src
    assert f"post_qkv<128,{r},{int(layout == 'interleaved')},32,8>" in src
    assert "blockIdx.x*4+threadIdx.x/32" in src and "row=blockIdx.y" in src
    assert "if (lane==s) partial=stripe" in src and "warp_sum(partial)/HD" in src
    assert "pos_ids[row]" in src and "cache_slot[row]" in src
    assert "for (int s=R/32;s<N;++s)" in src and src.count("values[dst+lane+32*s]") == 1
    rope, standalone = cuda.emit_rope_spec_cuda(spec)
    assert _kernels(standalone) == {rope}
    assert "if (j>=R/2)" in standalone and "pos_ids[blockIdx.x/KV]" in standalone
    custom, both = cuda.emit_post_qkv_glue_cuda(spec, kernel_name="custom_qkv", h_q=6, h_kv=2,
                                                include_rope_spec=True, include_unfused=True)
    assert custom == "custom_qkv" and _kernels(both) == {custom, rope} | UNFUSED
    assert ",6,2>(" in both


@pytest.mark.parametrize("hd,r,h,kv", [
    (128, 32, 32, 8), (96, 96, 32, 8), (100, 64, 32, 8), (512, 128, 32, 8),
    (128, 128, 31, 8), (128, 128, 0, 8), (128, 128, 32, 0), (128, 64, 32, True),
])
def test_invalid_qkv(hd, r, h, kv):
    with pytest.raises(ValueError):
        cuda.emit_post_qkv_glue_cuda(RoPESpec("neox", hd, r), h_q=h, h_kv=kv)


def test_invalid_kernel_arguments():
    with pytest.raises(TypeError):
        cuda.emit_post_qkv_glue_cuda(None)
    with pytest.raises(ValueError):
        cuda.emit_rope_spec_cuda(SPECS[0], h_kv=0)
    with pytest.raises(ValueError):
        cuda.emit_rmsnorm_cuda(4096, kernel_name="bad()")


@pytest.mark.parametrize("d", (*WIDTHS, 1024, 3072))
def test_vector_norms(d):
    for emit in (cuda.emit_post_proj_glue_cuda, cuda.emit_rmsnorm_cuda):
        name, src = emit(d)
        assert _kernels(src) == {name}
        assert src.count("__shared__") == 1 and "__shared__ float partial[8]" in src
        assert "uint2 r_buf[ITEMS4]" in src and "ITEMS4=D/(256*4)" in src
        assert "reinterpret_cast<const uint2*>" in src and "reinterpret_cast<uint2*>" in src
        assert "unpack(r_buf[idx],z)*rrms*unpack(w,z)" in src
    name, src = cuda.emit_post_proj_glue_cuda(d)
    assert name == f"residual_rmsnorm_optB_d{d}"
    assert "B(unpack(x,z)+(unpack(p,z)+unpack(b,z)))" in src
    assert "if (rrms_out) rrms_out[blockIdx.x]=rrms" in src
    assert "reinterpret_cast<uint2*>(x_new)[i]=packed" in src


@pytest.mark.parametrize("d", [0, -1024, 512, 3073, 32768, True, False, 4096.0])
def test_invalid_norm_widths(d):
    for emit in (cuda.emit_post_proj_glue_cuda, cuda.emit_rmsnorm_cuda):
        with pytest.raises(ValueError):
            emit(d)


def test_combined_source():
    variants = SPECS + [replace(SPECS[0], theta=1e6, schedule_kind="linear", schedule_params=(2.,))]
    src = cuda.build_glue_cuda_source(variants, WIDTHS + WIDTHS, WIDTHS, variants,
                                      include_rope_spec=True, include_unfused=True)
    expected = {emit(s)[0] for s in SPECS for emit in (cuda.emit_post_qkv_glue_cuda, cuda.emit_rope_spec_cuda)}
    expected.update(emit(d)[0] for d in WIDTHS for emit in (cuda.emit_post_proj_glue_cuda, cuda.emit_rmsnorm_cuda))
    assert len(expected) == 16
    assert _kernels(src) == expected | UNFUSED
    for helper in ("float warp_sum(", "float block_rrms(", "void rotate_pair(", "void post_qkv(",
                   "float unpack(", "void residual_rmsnorm_optB(", "void rope_spec_kernel("):
        assert src.count(helper) == 1
    assert _kernels(cuda.build_glue_cuda_source(include_unfused=True)) == UNFUSED
    assert cuda.nvrtc_targets(89) == ["sm_89", "compute_89"]
    assert cuda.nvrtc_targets(103) == ["sm_103a", "compute_103", "sm_100", "compute_89"]


@pytest.mark.parametrize("target,kind", [("sm_89", "CUBIN"), ("compute_89", "PTX")])
def test_in_memory_nvrtc(target, kind):
    lib = Mock()
    lib.nvrtcCreateProgram.return_value = lib.nvrtcDestroyProgram.return_value = 0
    lib.nvrtcCompileProgram.return_value = 0

    def size(program, dst):
        dst._obj.value = 4
        return 0

    def image(program, dst):
        dst.raw = b"test"
        return 0

    getattr(lib, "nvrtcGet" + kind + "Size").side_effect = size
    getattr(lib, "nvrtcGet" + kind).side_effect = image
    result = cuda._compile_image(lib, Path("."), target, "source", "test.cu")
    assert result.raw == b"test"
    assert lib.nvrtcCreateProgram.call_args.args[1:3] == (b"source", b"test.cu")
    assert f"--gpu-architecture={target}".encode() in lib.nvrtcCompileProgram.call_args.args[2]
    lib.nvrtcDestroyProgram.assert_called_once()
    lib.nvrtcCompileProgram.return_value = 1
    lib.nvrtcGetProgramLogSize.side_effect = size
    lib.nvrtcGetProgramLog.side_effect = image
    with pytest.raises(RuntimeError, match="test"):
        cuda._compile_image(lib, Path("."), target, "invalid", "test.cu")
    assert lib.nvrtcDestroyProgram.call_count == 2


def test_runtime_abi_and_cleanup(monkeypatch):
    calls = []
    data = np.arange(64, dtype=np.uint16)
    address = 2**40 + 256
    spec = RoPESpec("neox", 128, 64, schedule_kind="yarn", schedule_params=(4., 8192.))

    def driver_call(name, *args):
        calls.append(name)
        if name == "cuDeviceGetAttribute":
            args[0]._obj.value = {75: 8, 76: 9, 16: 58}[args[1]]
        elif name == "cuMemGetInfo_v2":
            args[0]._obj.value, args[1]._obj.value = 3 << 20, 8 << 20
        elif name == "cuFuncGetAttribute":
            args[0]._obj.value = {0: 1024, 1: 32, 3: 0, 4: 24}[args[1]]
        elif name == "cuMemAlloc_v2":
            args[0]._obj.value = address
        elif name == "cuMemcpyHtoD_v2":
            assert args[0] == address
            assert ct.string_at(args[1], args[2]) == compute_inv_freq_f32(spec).tobytes()
        elif name == "cuMemcpyDtoH_v2":
            ct.memmove(args[0], data.ctypes.data, args[2])
        elif name == "cuMemsetD16_v2":
            assert args == (address, 0x7FC1, 64)
        elif name == "cuLaunchKernel":
            assert args[1:7] == (10, 5, 1, 128, 1, 1)
            params = args[-2]
            assert ct.c_uint64.from_address(params[0]).value == address
            assert ct.c_int.from_address(params[1]).value == 128
            assert ct.c_float.from_address(params[2]).value == compute_rope_mscale_f32(spec)
        elif name == "cuStreamEndCapture":
            args[1]._obj.value = 1
        return 0

    driver = SimpleNamespace(**{name: Mock(side_effect=lambda *a, n=name: driver_call(n, *a))
                                for name in cuda._DRIVER_ABI})
    monkeypatch.setattr(ct, "CDLL", lambda _: driver)
    monkeypatch.setattr(cuda, "_nvrtc_candidates", lambda: [(None, "test", Path("."))])
    compile_image = Mock(side_effect=[RuntimeError("unsupported target"), b"ptx"])
    monkeypatch.setattr(cuda, "_compile_image", compile_image)
    with cuda.CudaGlueRuntime() as gpu:
        attrs = gpu.compile_and_load("source", ["example"])
        assert attrs["example"] == dict(max_threads_per_block=1024, static_smem_bytes=32,
                                        local_bytes=0, num_regs=24)
        assert gpu.free_mem_mb() == 3 and gpu.device_info()["nvrtc_target"] == "compute_89"
        assert [call.args[2] for call in compile_image.call_args_list] == ["sm_89", "compute_89"]
        ptr, scale = gpu.upload_rope(spec)
        assert gpu.upload(None) == 0
        gpu.memset_u16(ptr, 0x7FC1, 64)
        graph = gpu.capture_graph(lambda: gpu.launch("example", 10, 128, ptr, ct.c_int(128), scale, rows=5))
        gpu.replay_graph(graph)
        gpu.sync()
        np.testing.assert_array_equal(gpu.read(ptr, data.shape), data)
        with pytest.raises(ValueError, match="capture"):
            gpu.capture_graph(Mock(side_effect=ValueError("capture failed")))
    gpu.close()
    assert calls.count("cuGraphDestroy") == 2
    assert calls[-7:] == ["cuStreamSynchronize", "cuGraphExecDestroy", "cuMemFree_v2", "cuModuleUnload",
                          "cuStreamDestroy_v2", "cuCtxSetCurrent", "cuDevicePrimaryCtxRelease_v2"]
    with pytest.raises(RuntimeError, match="closed"):
        gpu.sync()


def _checkpoint(name="Qwen3-8B", **changes):
    shape = MODELS[name]
    cfg = dict(model_type="qwen3_moe" if shape.experts else "qwen3" if shape.qk_norm else "llama",
               num_hidden_layers=shape.layers, hidden_size=shape.d, num_attention_heads=shape.heads,
               num_key_value_heads=shape.kv, head_dim=shape.hd, vocab_size=shape.vocab,
               rms_norm_eps=shape.eps, rope_theta=shape.theta)
    cfg.update(changes)
    checks = SimpleNamespace(config=lambda _: cfg, model_len=Mock())
    return serve_adapter._checkpoint_shape(Path(name), 128, checks)


@pytest.mark.parametrize("name", MODELS)
def test_hip_checkpoints(name):
    shape = MODELS[name]
    base = dict(rope_type="default", rope_theta=shape.theta, partial_rotary_factor=1.)
    assert _checkpoint(name, rope_scaling=None, rope_parameters=None) == shape
    assert _checkpoint(name, rope_scaling={"rope_type": "default"}) == shape
    assert _checkpoint(name, rope_scaling=base, rope_parameters=dict(base, type="base"),
                       rope_pairing="neox", rotary_dim=128, rope_traditional=False) == shape


@pytest.mark.parametrize("kind", ["linear", "llama3", "yarn", "mrope", "dynamic", "unknown"])
@pytest.mark.parametrize("key", ["type", "rope_type"])
def test_hip_rejects_scaling_anywhere(kind, key):
    for source in ("rope_parameters", "rope_scaling", None):
        fields = {key: kind}
        with pytest.raises(ValueError, match=kind):
            _checkpoint(**({source: fields} if source else fields))


@pytest.mark.parametrize("changes", [
    dict(rope_parameters=[]), dict(rope_scaling=0), dict(rope_scaling=dict(factor=2)),
    dict(rope_parameters=dict(rope_theta=500000)), dict(rope_parameters=dict(rope_layout="interleaved")),
    dict(rope_parameters=dict(type="linear"), rope_scaling=dict(type="default")),
    dict(rope_parameters=dict(rotary_dim=64), rope_scaling=dict(rotary_dim=128)),
    dict(rope_parameters=dict(partial_rotary_factor=.5), partial_rotary_factor=1.),
    dict(rope_layout="neox", rope_scaling=dict(rope_pairing="interleaved")),
    dict(rope_scaling=dict(rope_traditional=True)), dict(rope_traditional=0),
    dict(rope_traditional=True), dict(rope_layout="interleaved"), dict(rope_pairing="unknown"),
    dict(rotary_dim=64), dict(partial_rotary_factor=.5), dict(head_dim=64),
    dict(rms_norm_eps=1e-5), dict(num_experts=False), dict(rope_theta=500000.),
    dict(max_position_embeddings=float("nan")), dict(max_position_embeddings=True),
    dict(rope_parameters=dict(extra=2), rope_scaling=dict(extra=1)),
])
def test_hip_rejects_incompatible_config(changes):
    with pytest.raises(ValueError):
        _checkpoint(**changes)


@pytest.mark.parametrize("key", ["head_dim", "rope_theta", "partial_rotary_factor", "rotary_dim",
                                 "rms_norm_eps", "factor", "attention_factor"])
def test_hip_rejects_invalid_numbers(key):
    for bad in BAD_NUMBERS:
        with pytest.raises(ValueError, match=key):
            _checkpoint(**{key: bad})
        with pytest.raises(ValueError, match=key):
            _checkpoint(rope_parameters={key: bad})


def _decode(**overrides):
    attrs = dict(mode="rope", head_dim=128, rotary_dim=128, theta=500000., scaling=1.)
    attrs.update(overrides)
    op = OpNode("q_rope", OpKind.PositionalEncode, ("tokens", "position"),
                (TensorSpec("logits", "bf16", (2, 384)),), attrs=tuple(attrs.items()))
    model = SimpleNamespace(max_verify_m=2, d_model=384, vocab=384, ops=(op,), pre_ops=(), weight_packs=())
    driver = Mock()
    driver.upload.return_value = 256
    driver.alloc.return_value = 4096
    decode = live_cert.Decode(driver, model, 17, 0)
    return [call.args for call in decode.calls[:-1]], decode.rope_specs


@pytest.mark.parametrize("r", [64, 128])
def test_base_lowering(r):
    calls, records = _decode(rotary_dim=r)
    assert calls == [("rope", [256, 4096], [2, 3, 128, r, 17], [500000.], 0)]
    spec = RoPESpec("neox", 128, r, 500000.)
    assert records == [dict(name="logits", op_id="q_rope", spec=spec, digest=spec.digest(),
                            layout="neox", head_dim=128, rotary_dim=r, theta=500000.,
                            schedule_kind="base", schedule_params=(), q_scale=1., position=17, route="rope")]


def test_llama3_and_scale_lowering():
    params = (8., 1., 4., 8192)
    calls, (record,) = _decode(scaling=params, q_scale=.125)
    assert calls == [("rotary", 768, [256, 0, 4096], [128, 3, 17, 8192], [500000., 8., 1., 4.]),
                     ("scale", 768, [4096, 0, 4096], [128], [.125])]
    assert type(calls[0][3][-1]) is int
    spec = RoPESpec("neox", 128, 128, 500000., "llama3", params)
    assert record["spec"] == spec and record["digest"] == spec.digest()
    assert record["schedule_params"] == params and record["schedule_kind"] == "llama3"
    assert record["q_scale"] == .125 and record["route"] == "rotary"


@pytest.mark.parametrize("theta", [1., 10000., 500000.])
def test_linear_lowering(theta):
    calls, (record,) = _decode(theta=theta, scaling=4.)
    assert calls == [("rotary", 768, [256, 0, 4096], [128, 3, 17, 1], [theta, 4., 1., 2.])]
    assert record["schedule_kind"] == "linear" and record["schedule_params"] == (4.,)
    _, factor, low, high = calls[0][4]
    freq = theta ** (-np.arange(64) / 64.)
    smooth = np.clip((calls[0][3][-1] * freq / (2 * np.pi) - low) / (high - low), 0., 1.)
    assert np.all(smooth == 0)
    np.testing.assert_array_equal((freq / factor).astype(np.float32), compute_inv_freq_f32(record["spec"]))


@pytest.mark.parametrize("changes,message", [
    (dict(rope_layout="interleaved"), "interleaved"),
    (dict(rotary_dim=64, scaling=2.), "linear"),
    (dict(rotary_dim=64, scaling=(8., 1., 4., 8192)), "llama3"),
    (dict(theta=.5, scaling=2.), "theta"),
    (dict(scaling=(8., 1., 4., 8192.5)), "context"),
    (dict(schedule_kind="yarn"), "yarn"), (dict(rope_type="mrope"), "mrope"),
])
def test_unsupported_hip_lowering(changes, message):
    with pytest.raises(ValueError, match=message):
        _decode(**changes)


@pytest.mark.parametrize("value", BAD_NUMBERS)
def test_invalid_q_scale(value):
    with pytest.raises(ValueError, match="q_scale"):
        _decode(q_scale=value)


def test_unsupported_canonical_schedule(monkeypatch):
    spec = RoPESpec("neox", 128, 128, schedule_kind="yarn", schedule_params=(4., 8192.))
    monkeypatch.setattr(live_cert, "rope_spec_from_node", lambda op, **kwargs: spec)
    with pytest.raises(ValueError, match="yarn"):
        _decode()


def test_vendor_ceilings_without_tensor_dependencies(monkeypatch):
    inputs = []

    def bench(command, *, text):
        assert text and command[0].endswith("hipblaslt-bench")
        options = dict(zip(command[1::2], command[2::2], strict=True))
        assert options["-m"] == options["-n"] == options["-k"] == "4096"
        assert options["--cold_iters"] == "4" and options["--iters"] == "10"
        dtype = options["--a_type"]
        assert options["--b_type"] == dtype
        inputs.append(dtype)
        if dtype == "bf8_fnuz_r":
            raise subprocess.CalledProcessError(1, command)
        if dtype == "i8_r":
            assert options["--compute_type"] == options["--d_type"] == "i32_r"
        us = inputs.count(dtype) * 100
        return f"device\nm,n,hipblaslt-Gflops,us,solution_index\n4096,4096,123, {us},7\n"

    monkeypatch.setattr(subprocess, "check_output", bench)
    rates = live_cert._ceilings()
    assert set(inputs) == {"bf16_r", "f16_r", "f8_fnuz_r", "bf8_fnuz_r", "i8_r", "f32_r"}
    assert rates.pop("float8_e5m2fnuz")["status"] == "error"
    assert len(rates) == 5
    for result in rates.values():
        assert result == {"status": "ok", "ms": .4, "tops": 2 * 4096**3 / 4e8}
