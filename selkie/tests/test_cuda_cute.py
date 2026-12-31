"""CUDA contracts on CPU, with optional NVRTC compilation. No GPU or weights required."""
import ast
import ctypes as ct
from ctypes.util import find_library
from dataclasses import replace
import gc
import importlib.util
import json
import os
from pathlib import Path
import re
from statistics import median
import struct
import subprocess
import sys
import weakref

import numpy as np
import pytest
from selkie.tests.graphs import stencil_block

from selkie import numeric
from selkie.lower import sku_planner as planner
from selkie.models import sparse_decoder, llama3_8b, qwen4_35b_a3b
from selkie.sim import SelkieSim
from selkie.target import ProbeMeasurement, TargetProfile, detect_cache_knee
from .test_dag_acyclic import _imports
from .test_hw_knowledge import simulated_cuda_wipe


ROOT = Path(__file__).resolve().parents[1]
CUDA = ROOT / "backends" / "cuda_cute"
T4 = "t4_15gb_sm75"
L4 = "l4_24gb_sm89"
A40 = "a100_40gb_sm80"
A80 = "a100_80gb_sm80"
H100 = "h100_80gb_sm90"
B200 = "b200_180gb_sm100"
B300 = "b300_288gb_sm100"
SKUS = {T4: (15, 4), L4: (24, 48), A40: (40, 40), A80: (80, 40), H100: (80, 50),
        B200: (180, 96), B300: (288, 128)}
ARCHES = ("sm75", "sm80", "sm89", "sm90", "sm100")
FP8_ARCHES = ("sm89", "sm90", "sm100")
PDL_ARCHES = ("sm90", "sm100")


def test_cuda_imports_stay_inside_backend():
    files = list(CUDA.rglob("*.py"))
    assert files
    for path in files:
        package = ".".join(path.parent.relative_to(ROOT.parent).parts)
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module != "selkie", f"{path}:{node.lineno} imports the root API"
        for line, name in _imports(tree, package):
            detail = f"{path}:{line} imports {name}"
            assert name.partition(".")[0] not in {
                "mlx", "jax", "jaxlib", "experiments", "ops"
            }, detail
            if name == "selkie" or name.startswith("selkie."):
                # Resolve imported symbols to their defining modules.
                prefix = name
                while prefix:
                    module = ROOT.parent.joinpath(*prefix.split("."))
                    if module.with_suffix(".py").exists() or (module / "__init__.py").exists():
                        break
                    prefix = prefix.rpartition(".")[0]
                assert prefix and prefix != "selkie", detail
                if prefix.startswith("selkie.backends"):
                    assert prefix.split(".")[2:3] in (["base"], ["cuda_cute"]), detail


@pytest.mark.parametrize("explicit_first", [False, True], ids=["fresh", "after-explicit-cuda"])
def test_auto_probe_on_cpu(explicit_first):
    # Use a fresh registry even if a preceding test installed a custom driver.
    script = """
import sys
for name in ("mlx", "jax", "jaxlib", "cuda", "cupy", "torch", "triton"):
    sys.modules[name] = None
import selkie
import selkie.backends.cuda_cute as backend
assert all(hasattr(backend, name) for name in backend.__all__)
if sys.argv[1] == "1":
    try:
        selkie.probe("cuda_cute", force=True)
    except (RuntimeError, ValueError):
        pass
    else:
        raise AssertionError("explicit CUDA probing must fail without a visible device")
assert selkie.probe("auto", force=True).key.backend == "synthetic"
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PATH="")
    subprocess.run([sys.executable, "-B", "-c", script, str(int(explicit_first))], env=env, cwd=ROOT.parent,
                   check=True, timeout=20)


@pytest.mark.parametrize("sku", SKUS)
def test_nvidia_table(sku):
    arch = sku.rsplit("_", 1)[1]
    ram_gib, knee_mib = SKUS[sku]
    table = planner.load_nvidia_table(arch)
    assert table == json.loads((ROOT / "tables" / f"nvidia_{arch}.json").read_text())
    assert (table["version"], table["arch"]) == (4, arch)
    row = table["profiles"][sku]
    assert (arch, row) == planner.load_nvidia_sku(sku)
    assert (row["ram_gib"], row["l2_mib"]) == (ram_gib, knee_mib)
    assert len(row["flash_splits"]) == 2 and min(row["flash_splits"]) > 0
    assert table["has_pdl"] is (arch in PDL_ARCHES)
    assert table["fp8_tensor_cores"] is (arch in FP8_ARCHES)
    assert table["fp4_tensor_cores"] is (arch == "sm100")
    if arch == "sm75":
        assert table["mma_shapes"] == {"s8": [8, 8, 16], "fp16": [16, 8, 8]}
        assert not table["bf16_tensor_cores"] and not table["has_cp_async"]
        assert planner.load_nvidia_sku("t4_sm75") == (arch, row)
        alias = planner.nvidia_profile_from_table("t4_sm75")
        assert alias.key.arch == arch and alias.key.cores == row["cores"] == 40
        assert (alias.ram_bytes, alias.cache_bytes, alias.has_pdl) == (15 << 30, 4 << 20, False)
        assert not any(name.startswith(("bf16", "fp8")) for name, _ in alias.matrix_tops)
    else:
        assert table["mma_shapes"]["bf16"] == [16, 8, 16]
        assert table["mma_shapes"]["s8"] == [16, 8, 32]
    assert ("fp8_e4m3" in table["mma_shapes"]) == table["fp8_tensor_cores"]
    profile = planner.nvidia_profile_from_table(sku)
    assert (profile.key.sku, profile.key.arch) == (sku, arch)
    assert profile.has_pdl is table["has_pdl"]
    assert dict(profile.matrix_tops) == row["matrix_tops"]
    assert profile.warp_size == 32 and profile.ram_bytes == ram_gib << 30
    assert profile.cache_bytes == detect_cache_knee(profile.cache_sweep) == knee_mib << 20
    assert profile.graph_us > 0 and profile.event_us > 0 and profile.enc_switch_us is None
    assert profile == TargetProfile.from_dict(json.loads(json.dumps(profile.to_dict())))
    assert planner.select_backend_for_profile(profile) == "cuda_cute"


# Resident bytes from the actual model shapes, grouped quantization metadata and
# 4K state. Qwen3 is 17.60 GB decimal. Qwen4's host PLE stays outside device RAM.
@pytest.mark.parametrize("name,gib", [
    ("llama3_8b", 4.71),
    ("qwen3_30b_a3b", 16.39), ("qwen4_35b_a3b", 18.54),
])
@pytest.mark.parametrize("sku", SKUS)
def test_nvidia_model_admission(name, gib, sku, reference_model):
    profile = planner.nvidia_profile_from_table(sku)
    options = {"codec": "q4_g64"} if name == "llama3_8b" else {}
    spec = reference_model(name, max_len=4096, **options)
    if sku == T4 and gib > .9 * SKUS[T4][0]:
        with pytest.raises(ValueError, match="OOM"):
            planner.plan_model_on_sku(profile, spec, ctx=4096, m=4)
        streamed = planner.plan_model_on_sku(profile, spec, ctx=4096, m=4, allow_layer_offload=True)
        assert streamed.layer_streamed and streamed.offload_bytes > 0
        assert streamed.peak_ram_bytes <= streamed.ram_budget_bytes
        return
    plan = planner.plan_model_on_sku(profile, spec, ctx=4096, m=4)
    assert (plan.backend, plan.sku, plan.model_name) == ("cuda_cute", sku, name)
    _, row = planner.load_nvidia_sku(sku)
    assert plan.has_pdl is profile.has_pdl
    assert plan.fp8_tensor_cores is (profile.key.arch in FP8_ARCHES)
    assert plan.flash_splits == plan.global_splits == row["flash_splits"][1]
    assert [plan.proj6_split_k, plan.o_proj_split_k] == row["model_defaults"][name]
    single = planner.plan_model_on_sku(profile, spec, ctx=1024, m=1)
    assert single.standalone_gemv and single.proj6_split_k == single.o_proj_split_k == 1
    assert single.global_splits == 0 and single.flash_splits == row["flash_splits"][0]
    assert single.peak_ram_bytes - single.scratch_bytes == plan.peak_ram_bytes - plan.scratch_bytes
    assert not plan.layer_streamed and plan.offload_bytes == 0
    assert 0 < plan.scratch_bytes < plan.peak_ram_bytes <= plan.ram_budget_bytes
    assert plan.ram_budget_bytes == 9 * profile.ram_bytes // 10
    assert (plan.peak_ram_bytes - plan.scratch_bytes) / 2**30 == pytest.approx(gib, abs=.05)


@pytest.mark.parametrize("builder,options", [
    (llama3_8b, {"max_len": 65536}), (qwen4_35b_a3b, {"max_len": 4096}),
])
def test_l4_offload_is_opt_in(builder, options):
    profile = planner.nvidia_profile_from_table(L4)
    spec = builder(codec="bf16", **options)
    with pytest.raises(ValueError, match="OOM"):
        planner.plan_model_on_sku(profile, spec)
    streamed = planner.plan_model_on_sku(profile, spec, allow_layer_offload=True)
    assert streamed.layer_streamed and streamed.offload_bytes > 0
    assert streamed.scratch_bytes < streamed.peak_ram_bytes <= streamed.ram_budget_bytes
    full = planner.plan_model_on_sku(planner.nvidia_profile_from_table(B200), spec)
    assert streamed.peak_ram_bytes < full.peak_ram_bytes
    assert (streamed.peak_ram_bytes - streamed.scratch_bytes + streamed.offload_bytes
            == full.peak_ram_bytes - full.scratch_bytes)
    assert not full.layer_streamed and full.offload_bytes == 0


def test_plan_model_rejects_out_of_bounds_decode():
    profile = planner.nvidia_profile_from_table(L4)
    spec = sparse_decoder(max_len=1024, max_verify_m=4)
    assert planner.plan_model_on_sku(profile, spec, ctx=1024, m=4).peak_ram_bytes > 0
    for ctx, m, limit in ((1025, 4, "max_len"), (1024, 5, "max_verify_m")):
        with pytest.raises(ValueError, match=limit):
            planner.plan_model_on_sku(profile, spec, ctx=ctx, m=m)


def test_l4_bf16_llama_short_context_fits_even_with_offload_enabled():
    profile = planner.nvidia_profile_from_table(L4)
    plan = planner.plan_model_on_sku(profile, llama3_8b(), allow_layer_offload=True)
    assert not plan.layer_streamed and plan.offload_bytes == 0
    assert plan.peak_ram_bytes / 2**30 == pytest.approx(15.46, abs=.05)


def test_l4_offload_cannot_evict_episode_state():
    profile = planner.nvidia_profile_from_table(L4)
    with pytest.raises(ValueError, match="OOM"):
        planner.plan_model_on_sku(profile, llama3_8b(max_len=262144), allow_layer_offload=True)


@pytest.mark.parametrize("ctx", [2048, 4096])
@pytest.mark.parametrize("m", [1, 4, 8])
def test_nvidia_simulated_round(ctx, m):
    times = {}
    for sku in SKUS:
        p = planner.nvidia_profile_from_table(sku)
        args = (m, ctx, "greedy", 2.)
        result = SelkieSim(p).simulate_round(*args)
        times[sku] = result["gpu_ms_per_round"]
        assert result["gpu_tok_s"] * times[sku] == pytest.approx(2000.)
        assert result["overhead_ms"] >= p.graph_us / 1000
        without_graph = SelkieSim(replace(p, graph_us=0.)).simulate_round(*args)
        assert result["overhead_ms"] - without_graph["overhead_ms"] == pytest.approx(p.graph_us / 1000)
        if m == 1:
            assert result["joins_ms"] == pytest.approx(0.)
        else:
            assert result["joins_ms"] != 0
    for a100 in (A40, A80):
        assert 0 < times[B300] <= times[B200] < times[H100] < times[a100] < times[L4] < times[T4]


@pytest.mark.parametrize("key", ["s8_16x64x256", "s8_32x64x128"])
def test_nvidia_int8_throughput(key):
    rates = {sku: planner.nvidia_profile_from_table(sku).matrix_rate_exact(key) for sku in SKUS}
    for a100 in (A40, A80):
        assert rates[B300] >= rates[B200] > rates[H100] > rates[a100] > rates[L4] > rates[T4] > 0


def test_fp8_reference_all_codes_and_midpoints():
    from selkie.backends.cuda_cute import ops_cuh

    codes = np.arange(256, dtype=np.uint8)
    expected = numeric.swar_e4m3fn_unpack(codes)
    actual = ops_cuh.prmt_swar_e4m3fn_unpack_ref(codes)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    np.testing.assert_array_equal(np.signbit(actual[[0, 128]]), [False, True])
    np.testing.assert_array_equal(ops_cuh.prmt_swar_e4m3fn_pack_ref(actual), codes)

    # Exercise both tie directions and adjacent representable FP32 values on
    # every subnormal, exponent and normal rounding boundary.
    mid = (expected[:126] + expected[1:127]) * np.float32(.5)
    positive = np.concatenate([np.nextafter(mid, -np.inf, dtype=np.float32), mid,
                               np.nextafter(mid, np.inf, dtype=np.float32),
                               np.array([0., 448., 449., np.inf, np.nan], np.float32)])
    inputs = np.concatenate([positive, -positive])
    np.testing.assert_array_equal(ops_cuh.prmt_swar_e4m3fn_pack_ref(inputs),
                                  numeric.swar_e4m3fn_pack(inputs))


def test_mxfp8_exponent_boundaries():
    from selkie.backends.cuda_cute.ops_cuh import mxfp8_scale_decode_ref

    decoded = mxfp8_scale_decode_ref(np.array([0, 1, 126, 127, 128, 254, 255], dtype=np.uint8))
    assert decoded.view(np.uint32)[0] == 0x00400000
    np.testing.assert_allclose(decoded, [2.**-127, 2.**-126, .5, 1., 2., 2.**127, np.nan],
                               atol=0., rtol=1e-5, equal_nan=True)


@pytest.mark.parametrize("codec,words_per_group", [("nvfp4", 2), ("mxfp8", 8), ("q4_g64", 8)])
def test_cuda_weight_layout_matches_device_addresses(codec, words_per_group):
    from selkie.backends.cuda_cute.emit import repack_weights_cuda, unpack_weights_cuda

    # Cross a 128-row tile, a four-group scale panel and an expert boundary.
    rng = np.random.default_rng(17)
    codes = rng.integers(2**32, size=(2, 131, 5 * words_per_group), dtype=np.uint32)
    scales = rng.integers(1, 127, size=(2, 131, 5), dtype=np.uint8)
    original = (codes, scales)
    if codec == "q4_g64":
        original = (codes, scales.astype(np.float16), -scales.astype(np.float16))
    packed = repack_weights_cuda(original, codec)
    # Compare bytes to the kernel's address arithmetic independently of the
    # inverse, which could otherwise hide a matched host packing error.
    raw = codes.view(np.uint8).ravel()
    i = np.arange(raw.size)
    address = i ^ ((i >> 3) & 112)
    physical = packed["codes"].view(np.uint8).ravel()
    np.testing.assert_array_equal(physical[address], raw)
    assert np.count_nonzero(physical) == np.count_nonzero(raw)
    e, n, g = np.indices(scales.shape)
    panel = (e * 2 + n // 128) * 2 + g // 4
    offset = panel * 512 + (n % 32) * 16 + ((n // 32) % 4) * 4 + g % 4
    np.testing.assert_array_equal(packed["scales"].ravel()[offset], original[1])
    assert np.count_nonzero(packed["scales"]) == scales.size
    for actual, expected in zip(unpack_weights_cuda(packed), original, strict=True):
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == expected.dtype and not np.shares_memory(actual, expected)


def test_nvfp4_metal_gain_conversion_is_applied_once():
    from selkie.backends.cuda_cute import emit

    gain = np.array([.75, 2.5], np.float32)
    metal = gain * np.float32(16384)
    packed = emit.repack_weights_cuda({"metal_global_scale": metal}, "nvfp4")
    assert packed["metal_nvfp4_factor_stripped"]
    np.testing.assert_allclose(packed["global_scale"], gain, rtol=1e-5)
    np.testing.assert_allclose(emit.unpack_weights_cuda(packed)["metal_global_scale"], metal, rtol=1e-5)
    raw = emit.repack_weights_cuda({"global_scale": gain}, "nvfp4")
    np.testing.assert_allclose(raw["global_scale"], gain, rtol=1e-5)
    source = emit.emit_grouped_moe_kernel("sm89", 2, 1, 128, 128, codec="nvfp4")
    assert "16384" not in source and re.search(r"/\s*2688(?:\.0*)?f", source)


# Quoted text includes the PTX templates. Ignore it only for C++ nesting.
_CPP_TOKEN = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[(){}\[\]]', re.S)
_PDL = ("cudaGridDependencySynchronize", "cudaTriggerProgrammaticLaunchCompletion")
_QWEN_EXPORTS = ("selkie_delta_step_dk128", "selkie_delta_verify_dk128",
                 "selkie_delta_commit_dk128", "selkie_sparse_indexer_attention_d256")


@pytest.fixture(scope="module")
def nvrtc():
    names = [find_library("nvrtc"), "libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"]
    for root in sys.path:
        for package in ("cu13", "cuda_nvrtc"):
            names.extend(Path(root, "nvidia", package, "lib").glob("libnvrtc.so*"))
    for name in filter(None, names):
        try:
            lib = ct.CDLL(name)
        except OSError:
            continue
        major, minor = ct.c_int(), ct.c_int()
        assert lib.nvrtcVersion(ct.byref(major), ct.byref(minor)) == 0
        return lib, (major.value, minor.value)
    pytest.skip("libnvrtc.so unavailable")


def _compile_ptx(nvrtc, arch, source):
    """Compile in memory without a CUDA driver or host compiler."""
    lib, version = nvrtc
    if arch == "sm100" and version < (12, 8):
        pytest.skip("SM100 requires NVRTC 12.8+")
    program = ct.c_void_p()
    options = (ct.c_char_p * 2)(b"--std=c++17", f"--gpu-architecture=compute_{arch[2:]}".encode())
    assert lib.nvrtcCreateProgram(ct.byref(program), source.encode(), b"selkie.cu", 0, None, None) == 0
    try:
        status = lib.nvrtcCompileProgram(program, len(options), options)
        nbytes = ct.c_size_t()
        if status:
            assert lib.nvrtcGetProgramLogSize(program, ct.byref(nbytes)) == 0
            log = ct.create_string_buffer(nbytes.value)
            assert lib.nvrtcGetProgramLog(program, log) == 0
            pytest.fail(f"NVRTC {version} {arch} error {status}\n{log.value.decode(errors='replace')}")
        assert lib.nvrtcGetPTXSize(program, ct.byref(nbytes)) == 0
        ptx = ct.create_string_buffer(nbytes.value)
        assert lib.nvrtcGetPTX(program, ptx) == 0
        return ptx.value.decode()
    finally:
        assert lib.nvrtcDestroyProgram(ct.byref(program)) == 0


def _check_mma(ptx, arch, fp8):
    if arch == "sm75":
        assert "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32" in ptx
        assert "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32" in ptx
        for forbidden in ("m16n8k32", ".bf16", "__reduce_add_sync"):
            assert forbidden not in ptx
    else:
        assert "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32" in ptx
        assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in ptx
    assert (".e4m3.e4m3." in ptx) == fp8


@pytest.mark.parametrize("arch", ARCHES)
def test_nvrtc_probe_and_graph(nvrtc, arch):
    from selkie.backends.cuda_cute import graph_cuda_source
    from selkie.backends.cuda_cute.probe_driver import probe_cuda_source

    graph = _compile_ptx(nvrtc, arch, graph_cuda_source())
    assert "selkie_graph_noop_touch_kernel" in graph and "selkie_verify_zero_u64_kernel" in graph
    for op in ("griddepcontrol.wait", "griddepcontrol.launch_dependents"):
        assert (op in graph) == (arch in PDL_ARCHES)
    # Host launch sites are absent in NVRTC. Instantiate the real probe
    # templates explicitly so the compiler has to lower the MMA bodies.
    fp8 = arch in FP8_ARCHES and nvrtc[1] >= (12, 4)
    formats = ["S8", "FP16"]
    if arch != "sm75":
        formats.append("BF16")
    if fp8:
        formats.append("FP8")
    instantiations = "".join(
        f"\ntemplate __global__ void matrix<{fmt},16,false>(const U*,float*,U);" for fmt in formats
    )
    probe = _compile_ptx(nvrtc, arch, probe_cuda_source() + instantiations)
    _check_mma(probe, arch, fp8)


@pytest.mark.parametrize("arch", ARCHES)
def test_nvrtc_emitted_ptx(nvrtc, arch):
    from selkie.backends.cuda_cute import emit

    pdl = arch in PDL_ARCHES
    fp8 = arch in FP8_ARCHES and nvrtc[1] >= (12, 4)
    dense = emit.emit_dense_fp16_kernel if arch == "sm75" else emit.emit_dense_bf16_kernel
    sources = [
        emit.emit_dense_w8a8_kernel(arch, 17, 33, 256, split_k=2, pdl_overlap=pdl),
        dense(arch, 17, 33, 256, pdl_overlap=pdl),
        emit.emit_q4_g64_linear_kernel(arch, 4, 128, 256, pdl_overlap=pdl),
        emit.emit_qwen4_kernels(arch, pdl_overlap=pdl),
        emit.emit_flash_decoding_kernel(arch, 24, 8, 128, pdl_overlap=pdl),
        emit.emit_prefill_attention_kernel(arch, 24, 8, 128, pdl_overlap=pdl),
        emit.emit_grouped_moe_kernel(arch, 128, 8, 2048, 768, codec="nvfp4", pdl_overlap=pdl),
    ]
    if fp8:
        sources.append(emit.emit_dense_fp8_kernel(arch, 4, 128, 256, pdl_overlap=pdl))
    ptx = _compile_ptx(nvrtc, arch, "\n".join(sources))
    _check_mma(ptx, arch, fp8)
    entries = set(re.findall(r"\.visible\s+\.entry\s+(\w+)\s*\(", ptx))
    assert entries.issuperset(_QWEN_EXPORTS)
    assert {"selkie_dilated_conv4", "selkie_flash_decode",
            "selkie_grouped_moe_gate_up", "selkie_dense_w8a8_split_k_reduce"} <= entries
    for op in ("griddepcontrol.wait", "griddepcontrol.launch_dependents"):
        assert (op in ptx) == pdl
    cert = _compile_ptx(nvrtc, arch, emit.emit_certification_bundle(arch))
    for name in ("selkie_flash_decode", "selkie_verify_zero_u64_kernel",
                 "selkie_delta_verify_dk128", "selkie_dense_w8a8", "cert_rotate", "cert_roundtrip"):
        assert name in cert


def _check_cuda_source(source):
    assert isinstance(source, str) and source.strip()
    assert not re.search(r"\b(?:TODO|FIXME|PLACEHOLDER|NotImplemented)\b|\$\{|@\w+|\{\{[a-zA-Z_]\w*\}\}", source)
    stack = []
    for token in _CPP_TOKEN.finditer(source):
        text = token.group()
        if text in "([{":
            stack.append(text)
        elif text in ")]}":
            assert stack and stack.pop() == {")": "(", "]": "[", "}": "{"}[text], token.start()
    assert not stack

    # Validate register constraints independently of CUDA compilation. Check
    # each reference against its asm's operands, including tied accumulators.
    for asm in re.finditer(r"\basm\s*(?:volatile\s*)?\((.*?)\)\s*;", source, re.S):
        body = asm[1]
        refs = {int(i) for i in re.findall(r"(?<!%)%(\d+)", body)}
        operands = re.findall(r'"[=+&]*[hlrfnd]"\s*\(', body)
        assert refs == set(range(len(operands))), body
        if "mma.sync.aligned." in body:
            groups = re.findall(r"\{([^{}]*%\d[^{}]*)\}", body)
            shape = re.search(r"mma\.sync\.aligned\.(m\d+n\d+k\d+)", body)[1]
            expected = {"m8n8k16": [2, 1, 1, 2], "m16n8k8": [4, 2, 1, 4],
                        "m16n8k16": [4, 4, 2, 4], "m16n8k32": [4, 4, 2, 4]}
            assert [len(re.findall(r"%\d+", group)) for group in groups] == expected[shape], body


def _check_pdl(source, enabled):
    seen = set()
    guards = []
    for line in source.splitlines():
        directive = line.lstrip()
        if directive.startswith("#if"):
            guards.append(directive)
        elif directive.startswith("#endif"):
            guards.pop()
        elif directive.startswith(("#else", "#elif")):
            guards[-1] = directive
        for call in _PDL:
            if re.search(rf"\b{call}\s*\(", line):
                assert any(re.search(r"__CUDA_ARCH__\s*>=\s*900\b", g) and
                           re.search(r"__CUDACC_VER_MAJOR__\s*>=\s*12\b", g) for g in guards), line
                seen.add(call)
    assert seen == (set(_PDL) if enabled else set())


def test_native_graph_source():
    source = (CUDA / "graph.cu").read_text()
    _check_cuda_source(source)
    _check_pdl(source, True)
    for symbol in ("cudaGraphCreate", "cudaGraphAddKernelNode", "cudaGraphAddMemsetNode",
                   "cudaGraphAddMemcpyNode", "cudaGraphAddDependencies", "cudaGraphInstantiate",
                   "cudaGraphExecUpdate", "cudaGraphLaunch", "cudaGraphExecDestroy", "cudaGraphDestroy",
                   "cudaMemsetAsync", "cudaEventRecord", "cudaStreamWaitEvent", "cudaStreamSynchronize",
                   "cudaStreamDestroy", "cudaEventDestroy", "cudaLaunchAttributeProgrammaticStreamSerialization",
                   "selkie_verify_zero_u64_kernel", "atomicOr", "selkie_graph_noop_touch_kernel"):
        assert symbol in source
    # Compare the complete public ABI against ctypes, including pointer widths.
    from types import SimpleNamespace
    from selkie.backends.cuda_cute.graph_runner import _native_api

    names = re.findall(r'extern "C" int (selkie_graph_\w+)\(', source)
    library = _native_api(SimpleNamespace(**{n: SimpleNamespace() for n in names}))
    types = {"void*": ct.c_void_p, "Session*": ct.c_void_p, "void**": ct.POINTER(ct.c_void_p),
             "unsigned": ct.c_uint, "int": ct.c_int, "size_t": ct.c_size_t, "float": ct.c_float}
    types.update({key+"*": ct.POINTER(value) for key, value in types.items() if "*" not in key})
    for name, args in re.findall(r'extern "C" int (selkie_graph_\w+)\((.*?)\)\s*\{', source, re.S):
        params = [re.sub(r'\w+$', '', arg.strip()).replace("const", "").replace(" ", "")
                  for arg in args.split(",")]
        assert getattr(library, name).argtypes == [types[p] for p in params], name


def test_probe_source():
    source = (CUDA / "probe.cu").read_text()
    _check_cuda_source(source)
    for symbol in ("cudaEventElapsedTime", "cudaGraphLaunch",
                   "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32",
                   "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32",
                   "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32",
                   "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32", "f16.f16"):
        assert symbol in source
    for arm in "QXCAJ":
        assert f"ltw{arm}<<<" in source
    guard = re.search(r"__CUDA_ARCH__\s*>=\s*890\b([^#]+)", source)
    assert guard and "m16n8k32.row.col.f32.e4m3.e4m3.f32" in guard[1]
    assert re.search(r"__CUDACC_VER_MINOR__\s*>=\s*4\b", guard[1])
    assert "__reduce_add_sync" not in source


@pytest.mark.skipif(not hasattr(os, "memfd_create"), reason="Linux anonymous RAM files required")
def test_noexec_ram_loader_uses_unique_fds_and_closes_on_error(monkeypatch):
    from selkie.backends.cuda_cute.probe_driver import load_ram_cdll

    opened = []

    def load(path):
        path = Path(path)
        assert path.parent == Path("/proc/self/fd")
        assert not os.get_inheritable(int(path.name))
        opened.append(path)
        if path.read_bytes() == b"invalid":
            raise OSError("dlopen failed")
        return path.read_bytes()

    monkeypatch.setattr(ct, "CDLL", load)
    assert load_ram_cdll(b"first") == b"first"
    assert load_ram_cdll(b"second") == b"second"
    with pytest.raises(OSError, match="dlopen"):
        load_ram_cdll(b"invalid")
    assert len(set(opened)) == 3
    assert not any(path.exists() for path in opened)


def test_blackwell_toolkit_guard_precedes_compilation(monkeypatch):
    from selkie.backends.cuda_cute.graph_runner import compile_cuda_library
    from selkie.backends.cuda_cute import probe_driver as probe

    monkeypatch.setattr(probe, "nvcc_path", lambda: "nvcc")
    monkeypatch.setattr(probe, "_device_arch", lambda: "sm100")
    monkeypatch.setattr(probe, "_active_device", lambda: (1, "sm100"))
    monkeypatch.setattr(probe.subprocess, "check_output",
                        lambda *a, **kw: "Cuda compilation tools, release 12.7, V12.7.1")
    monkeypatch.setattr(probe, "_build", lambda *a: pytest.fail("unsupported target sent to nvcc"))
    monkeypatch.setattr(probe, "_identity", lambda: pytest.fail("active discovery before toolkit check"))
    assert probe.nvcc_version() == (12, 7)
    for mode in ("auto", "active", "nvcc"):
        with pytest.raises(RuntimeError, match=r"12\.8"):
            probe.CudaProbeDriver(mode).device_key()
    with pytest.raises(RuntimeError, match=r"12\.8"):
        compile_cuda_library("", "sm100")


@pytest.mark.parametrize("mode,available,expected", [
    ("auto", True, "active"), ("auto", False, "nvcc"), ("auto", RuntimeError, "nvcc"),
    ("active", False, "active"), ("nvcc", True, "nvcc"),
])
def test_cuda_probe_dispatch(monkeypatch, mode, available, expected):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from selkie.backends.cuda_cute import probe_driver as probe

    check = Mock(side_effect=RuntimeError) if available is RuntimeError else Mock(return_value=available)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=check)))
    monkeypatch.setattr(probe, "nvcc_path", lambda: "/mock/nvcc")
    monkeypatch.setattr(probe, "_device_arch", lambda: "sm100")
    monkeypatch.setattr(probe, "_active_device", lambda: (1, "sm100"))
    monkeypatch.setattr(probe.subprocess, "check_output", Mock(return_value="release 12.8"))
    monkeypatch.setattr(probe, "_identity", lambda *_: SimpleNamespace(sku="active"))
    monkeypatch.setattr(probe, "_device_key", lambda identity: identity)

    def device_info(ptr, *args):
        info = ct.cast(ptr, ct.POINTER(probe._Device)).contents
        info.name, info.pci, info.sm, info.warp, info.cores, info.l2 = b"nvcc", b"pci", 100, 32, 8, 512
        return 0

    lib = SimpleNamespace(selkie_cuda_device_info=device_info, selkie_cuda_probe_run=lambda *args: 0)
    build = Mock(return_value=(lib, "12.8", 0.25))
    plan = Mock(return_value=([], []))
    profile = Mock(return_value="nvcc")
    monkeypatch.setattr(probe, "_build", build)
    monkeypatch.setattr(probe, "_plan_cuda_probe", plan)
    monkeypatch.setattr(probe, "_profile_from_cuda_measurements", profile)
    driver = probe.CudaProbeDriver(mode)
    monkeypatch.setattr(driver, "_probe_active", lambda *_: ("active", ()))
    assert driver.device_key().sku == expected
    assert driver.probe() == (expected, ())
    assert check.called == (mode == "auto")
    if expected == "nvcc":
        plan.assert_called_once_with(8, "sm100", 512, (12, 8))
        profile.assert_called_once()
        assert driver.compile_s == 0.25
    else:
        build.assert_not_called()


@pytest.mark.parametrize("arch", ARCHES)
def test_emitted_cuda_kernels(arch):
    from selkie.backends.cuda_cute import emit, ops_cuh

    header = ops_cuh.emit_ops_cuh(arch)
    _check_cuda_source(header)
    for token in ("RoundControlBlock", "prmt.b32", "selkie_verify_zero_u64_kernel",
                  "gated_deltanet_verify_journal_device", "gated_deltanet_commit_journal_device"):
        assert token in header
    shape = (4, 128, 256)
    sources = [
        emit.emit_dense_w8a8_kernel(arch, *shape, split_k=4),
        emit.emit_dense_fp16_kernel(arch, *shape),
        emit.emit_q4_g64_linear_kernel(arch, *shape),
        emit.emit_flash_decoding_kernel(arch, 24, 8, 128, kv_codec="fp8", o_gate=True),
        emit.emit_prefill_attention_kernel(arch, 24, 8, 128, sliding_window=1024, o_gate=True),
        *(emit.emit_grouped_moe_kernel(arch, 128, 8, 2048, 768, codec=codec)
          for codec in ("nvfp4", "mxfp8", "q4_g64")),
    ]
    if arch == "sm75":
        with pytest.raises(ValueError, match="BF16"):
            emit.emit_dense_bf16_kernel(arch, *shape)
    else:
        sources.extend([emit.emit_dense_bf16_kernel(arch, *shape),
                        emit.emit_flash_decoding_kernel(arch, 32, 8, 128, kv_codec="bf16"),
                        emit.emit_grouped_moe_kernel(arch, 128, 8, 2048, 768, codec="bf16")])
    if arch not in FP8_ARCHES:
        with pytest.raises(ValueError):
            emit.emit_dense_fp8_kernel(arch, *shape)
    else:
        sources.append(emit.emit_dense_fp8_kernel(arch, *shape))
    qwen = emit.emit_qwen4_kernels(arch)
    for name in _QWEN_EXPORTS:
        assert f'extern "C" __global__ void {name}(' in qwen
    for name in ("delta_step", "delta_verify", "delta_commit",
                 "sparse_indexer_attention", "hyper_connection_read", "hyper_connection_inject",
                 "dilated_conv4"):
        assert "__global__ void selkie_" + name + "(" in qwen
    for name in ("dilated_conv4",):
        body = qwen.split(f"__global__ void selkie_{name}(", 1)[1].split("\n}", 1)[0]
        assert re.search(r"\bparents\[", body)
        assert re.search(r"\bactive(?:_m)?\[", body)
        assert re.search(r"\baccepted_path\[", body)
        assert "selkie_accepted_count(" in body
    sources.append(qwen)
    for source in sources:
        _check_cuda_source(source)
        assert "__global__" in source
    unit = "\n".join([header, *sources])
    _check_mma(unit, arch, arch in FP8_ARCHES)


@pytest.mark.parametrize("arch", ARCHES)
def test_grouped_mxfp8_activation_quantization_is_opt_in(arch):
    from selkie.backends.cuda_cute import emit_grouped_moe_kernel

    args = (arch, 128, 8, 2048, 768)
    exact = emit_grouped_moe_kernel(*args, codec="mxfp8")
    assert ".e4m3.e4m3." not in exact
    if arch not in FP8_ARCHES:
        with pytest.raises(ValueError, match="FP8"):
            emit_grouped_moe_kernel(*args, codec="mxfp8", quantize_activations_fp8=True)
        return
    quantized = emit_grouped_moe_kernel(*args, codec="mxfp8", quantize_activations_fp8=True)
    assert ".e4m3.e4m3." in quantized and ".bf16.bf16." not in quantized
    assert re.search(r"__CUDACC_VER_MINOR__\s*>=\s*4\b", quantized)
    assert '#error "FP8' in quantized


@pytest.mark.parametrize("arch", ARCHES)
def test_fp8_flash_decoding_scales(arch):
    from selkie.backends.cuda_cute import emit

    def kv_scales(source):
        calls = re.findall(r"kv_load4\(([kv])\+offset,d,D,([\d.]+)f\)", source)
        return [(arg, float(scale)) for arg, scale in calls]

    expected = [("k", 1 / 16), ("v", 1 / 32)]
    for codec in ("fp8", "fp8_e4m3fn"):
        source = emit.emit_flash_decoding_kernel(arch, 24, 8, 128, kv_codec=codec)
        assert kv_scales(source) == expected
        assert all(f"v.{lane}*scale" in source for lane in "xyzw")
    assert kv_scales(emit.emit_certification_bundle(arch)) == expected
    if arch != "sm75":
        bf16 = emit.emit_flash_decoding_kernel(arch, 24, 8, 128, kv_codec="bf16")
        assert kv_scales(bf16) == [("k", 1.), ("v", 1.)]


@pytest.mark.parametrize("arch", ARCHES)
def test_cuda_certification_bundle(arch):
    from selkie.backends.cuda_cute.emit import emit_certification_bundle

    unit = emit_certification_bundle(arch)
    _check_cuda_source(unit)
    _check_pdl(unit, False)
    for name in ("e4m3fn_roundtrip", "rotate128", "w8a8_mma_int32", "q4_g64_linear",
                 "deltanet_verify_commit", "flash_decode", "verify_zero_u64"):
        assert unit.count('extern "C" int selkie_cert_' + name + "(") == 1
    # Each host entry point must name a kernel in the same translation unit.
    declarations = set(re.findall(r"__global__\s+void\s+(\w+)\s*\(", unit))
    launches = re.findall(r"\b(\w+)(?:<\d+>)?<<<", unit)
    assert launches and set(launches) <= declarations


@pytest.mark.parametrize("arch", ARCHES)
def test_pdl_is_explicit_and_arch_guarded(arch):
    from selkie.backends.cuda_cute import emit

    dense = (4, 128, 256)
    calls = [(emit.emit_dense_w8a8_kernel, dense), (emit.emit_dense_fp16_kernel, dense),
             (emit.emit_q4_g64_linear_kernel, dense), (emit.emit_flash_decoding_kernel, (24, 8, 128)),
             (emit.emit_prefill_attention_kernel, (24, 8, 128)), (emit.emit_qwen4_kernels, ()),
             (emit.emit_grouped_moe_kernel, (128, 8, 2048, 768))]
    if arch != "sm75":
        calls.append((emit.emit_dense_bf16_kernel, dense))
    if arch in FP8_ARCHES:
        calls.append((emit.emit_dense_fp8_kernel, dense))
    for kernel, dims in calls:
        _check_pdl(kernel(arch, *dims, pdl_overlap=False), False)
        if arch not in PDL_ARCHES:
            with pytest.raises(ValueError, match="PDL"):
                kernel(arch, *dims, pdl_overlap=True)
        else:
            source = kernel(arch, *dims, pdl_overlap=True)
            _check_cuda_source(source)
            _check_pdl(source, True)


@pytest.mark.parametrize("arch", ARCHES)
def test_cute_descriptors_and_dtype_guards(arch):
    from selkie.backends.cuda_cute import emit

    table = planner.load_nvidia_table(arch)
    assert emit.arch_supports_bf16(arch) is (arch != "sm75")
    assert emit.arch_supports_cp_async(arch) is (arch != "sm75")
    for codec in ("w8a8", "fp16", "bf16", "nvfp4", "mxfp8", "q4_g64"):
        if arch == "sm75" and codec == "bf16":
            with pytest.raises(ValueError, match="BF16"):
                emit.emit_cute_dsl_descriptor("linear", arch, (4, 128, 256), codec)
            continue
        desc = emit.emit_cute_dsl_descriptor("linear", arch, (4, 128, 256), codec,
                                             pdl_overlap=table["has_pdl"])
        assert desc.has_pdl is table["has_pdl"] and desc.has_tma is table["has_tma"]
        assert desc.uses_fp8 is (codec == "mxfp8" and table["fp8_tensor_cores"])
        assert desc.uses_fp4 is (codec == "nvfp4" and table["fp4_tensor_cores"])
        assert 0 < desc.shared_bytes <= table["shared_bytes"]
        assert 0 < desc.threads <= table["max_threads"]
        if arch == "sm75":
            assert desc.cta_tile == ((8, 8, 16) if codec == "w8a8" else (16, 8, 8))
            assert desc.mma_atom.startswith("SM75_")
    if arch not in FP8_ARCHES:
        for codec in ("fp8", "fp8_e4m3fn"):
            with pytest.raises(ValueError, match="FP8"):
                emit.emit_cute_dsl_descriptor("linear", arch, (4, 128, 256), codec)
    with pytest.raises(ValueError):
        emit.emit_q4_g64_linear_kernel(arch, 4, 128, 65)
    with pytest.raises(ValueError):
        emit.emit_dense_w8a8_kernel(arch, 4, 128, 131072)


def test_round_control_block_layout():
    from selkie.backends.cuda_cute.ops_cuh import pack_round_control_block

    # A three-row tree in a width-four bucket. Parent and token padding use
    # different signed sentinels and both arrays occupy all eight lanes.
    seed, epoch = 2**62 + 3, 2**36 + 7
    raw = pack_round_control_block(
        pos=1025, seed=seed, ltw_epoch=epoch, active_m=3, bucket_m=4, tree_depth=2,
        conv_cursor=2, ring_cursor=1, kv_span=1028, flash_splits=20, flags=5, max_ctx=4096,
        tokens=(42, 7, 11, 99), anc=(-1, 0, 0, 2), row_pos=(1025, 1026, 1026, 1027),
        tree_mask=(1, 3, 5, 13),
    )
    assert len(raw) == 256
    assert struct.unpack_from("<3Q", raw, 0) == (1025, seed, epoch)
    assert struct.unpack_from("<10I", raw, 24) == (3, 4, 2, 2, 1, 1028, 20, 5, 4096, 0)
    assert struct.unpack_from("<8i", raw, 64) == (42, 7, 11) + (-1,) * 5
    assert struct.unpack_from("<8i", raw, 96) == (-1, 0, 0) + (-2,) * 5
    assert struct.unpack_from("<8I", raw, 128) == (1025, 1026, 1026) + (0,) * 5
    assert struct.unpack_from("<8H", raw, 160) == (1, 3, 5) + (0,) * 5
    assert raw[176:] == bytes(80)
    with pytest.raises(ValueError):
        pack_round_control_block(active_m=5, bucket_m=4)


def _cuda_probe_rows(profile, toolkit_version=None):
    from selkie.backends.cuda_cute.probe_driver import _plan_cuda_probe

    trials, recipes = _plan_cuda_probe(profile.key.cores, profile.key.arch, profile.cache_bytes,
                                      toolkit_version=toolkit_version)
    fp8 = profile.key.arch in FP8_ARCHES and (toolkit_version is None or toolkit_version >= (12, 4))
    assert any(t.name.startswith(b"fp8_") for t in trials) == fp8
    assert any(t.name.startswith(b"bf16_") for t in trials) == (profile.key.arch != "sm75")
    rows = []
    for fields, indices in recipes:
        kind, shape, variant, blocks, launches, _, read, write, ops = fields
        assert len(indices) == blocks == 7 and indices[-1] < len(trials)
        intercept = 70_000
        if kind == "dram":
            rate = {"read": 256, "write": 128, "copy": 192}[variant]
            ns = (read + write) / rate
        elif kind in ("slc", "coherent"):
            rate = 32 if kind == "coherent" else 2048 if shape[0] <= profile.cache_bytes else 256
            ns = intercept + read / rate
        elif kind == "alu":
            ns = intercept + ops / (1000 * 16)
        elif kind == "matrix":
            rate = 64 if variant.endswith("resident") else 32
            ns = intercept + ops / (1000 * rate)
        elif kind == "ltw":
            ns = intercept + dict(Q=5000, X=5200, C=3000, A=3400, J=4700)[variant]
        else:
            cost = dict(independent=400, independent_wide=750, raw_wide=2000,
                        replay=1500, fork_join=600)[variant]
            ns = intercept + launches * cost
        samples = tuple(round(ns) + jitter for jitter in (-3, 2, 0, 1, -2, -1, 3))
        wall = tuple(t + 11_000 for t in samples)
        rows.append(ProbeMeasurement(*fields, samples, wall, 1, True, True))
    return tuple(rows)


@pytest.mark.parametrize("sku,version", [(T4, None), (A40, None), (L4, None), (L4, (12, 2)),
                                         (L4, (12, 3)), (L4, (12, 4)), (H100, (12, 3)), (B200, (12, 8))])
def test_replay_cuda_measurements(sku, version):
    from selkie.backends.cuda_cute.probe_driver import _profile_from_cuda_measurements

    p = planner.nvidia_profile_from_table(sku)
    rows = _cuda_probe_rows(p, version)

    def replay(measurements):
        limits = (p.max_threads, p.shared_bytes, p.max_vgprs)
        return _profile_from_cuda_measurements(p.key, limits, p.ram_bytes, measurements,
                                               arch=p.key.arch, toolkit_version=version)

    measured = replay(reversed(rows))
    assert measured.key == p.key and measured.measurement_basis == "probed_realized"
    assert measured.has_pdl is (p.key.arch in PDL_ARCHES)
    # The sweep may straddle the nominal size (e.g. 48 and 64 MiB around a 50 MiB L2).
    last_hot = max(r.shape[0] for r in rows if r.kind == "slc" and r.shape[0] <= p.cache_bytes)
    assert measured.cache_bytes == last_hot and measured.cache_gbs == pytest.approx(2048.)
    assert (measured.dram_read_gbs, measured.dram_write_gbs,
            measured.dram_rw_gbs) == pytest.approx((256., 128., 192.))
    assert measured.bw_coh_1tg_gbs == pytest.approx(32.)
    # Raw samples round each timing independently to whole nanoseconds.
    assert measured.alu_f32_tops == pytest.approx(16., rel=2e-5)
    assert measured.matrix_rate_exact("s8_16x64x256") == pytest.approx(64., rel=2e-5)
    assert measured.matrix_rate_exact("fp16_32x64x128_reload") == pytest.approx(32., rel=2e-5)
    if sku == T4:
        assert not any(name.startswith("bf16") for name, _ in measured.matrix_tops)
    else:
        assert measured.matrix_rate_exact("bf16_32x64x128_reload") == pytest.approx(32., rel=2e-5)
    fp8 = p.key.arch in FP8_ARCHES and (version is None or version >= (12, 4))
    assert any(name.startswith("fp8") for name, _ in measured.matrix_tops) == fp8
    if fp8:
        assert measured.matrix_rate_exact("fp8_e4m3_16x64x256") == pytest.approx(64., rel=2e-5)
    # The RAW control is paired with the wide issue chain. Fork/join subtracts
    # the narrow issue chain, while graph replay measures its own full slope.
    assert (measured.issue_us, measured.serial_drain_us, measured.graph_us,
            measured.event_us) == pytest.approx((.4, 1.25, 1.5, .2))
    assert measured.enc_switch_us is None
    assert len(measured.joins) == 24
    for j in measured.joins:
        shape = (j.fanin, j.domains, j.partial_bytes)
        arms = {r.variant: median(r.gpu_ns) / 1000 for r in rows if r.kind == "ltw" and r.shape == shape}
        assert set(arms) == set("QXCAJ")
        assert j.bypass_us == pytest.approx(arms["X"] - arms["Q"])
        assert j.election_us == pytest.approx(arms["A"] - arms["C"])
        assert j.removed_us == pytest.approx(measured.issue_us + measured.serial_drain_us)
        assert j.delta_us == pytest.approx(arms["J"] - arms["Q"])
        assert j.delta_us == pytest.approx(j.bypass_us + j.election_us + j.collapse_us - j.removed_us)
    with pytest.raises(ValueError, match="join arm"):
        replay(r for r in rows if r.variant != "A")
    with pytest.raises(ValueError, match="raw_wide"):
        replay(r for r in rows if r.variant != "raw_wide")
    with pytest.raises(ValueError, match="checksum"):
        replay((replace(rows[0], checksum=0), *rows[1:]))


@pytest.fixture(scope="module")
def physical_round():
    from selkie.lower.plan import lower
    from selkie.schedule import Schedule

    model = stencil_block(max_len=32, max_verify_m=4)
    first = replace(model.visits[0], sibling_epochs=(("l0.key", "l0.value"),))
    model = replace(model, visits=(first, *model.visits[1:]))
    split = Schedule(split_k=2, sync_mode="ltw_slab")
    return lower(model, choices=tuple(split if op.op_id == "l0.q" else Schedule()
                                      for op in model.ops))


def _assert_fork_join(graph, names):
    siblings = [node for node in graph.nodes if node.op_id in names]
    assert [n.op_id for n in siblings] == names
    assert [n.stream_id for n in siblings] == [0, 1]
    parents = [{e.src_id for e in graph.edges if e.dst_id == n.node_id} for n in siblings]
    children = [{e.dst_id for e in graph.edges if e.src_id == n.node_id} for n in siblings]
    assert parents[0] == parents[1] and parents[0]
    assert children[0] == children[1] and children[0]


@pytest.mark.parametrize("arch", ARCHES)
def test_physical_cuda_graph(physical_round, arch):
    from selkie.backends.cuda_cute import (
        build_cuda_graph_plan, CudaGraphNodeKind as Kind, kernel_launch_geometry,
    )

    graph = build_cuda_graph_plan(physical_round, arch=arch)
    assert graph.is_topology_only
    assert graph.concurrent_epochs == 1 and graph.stream_count == 2
    assert graph.persistent_handles == ()
    assert set(graph.wipe_spans) >= set(physical_round.wipe_manifest)
    clear, copy = graph.nodes[:2]
    assert clear.kind == Kind.MEMSET and clear.value == 0
    assert copy.kind == Kind.MEMCPY and copy.nbytes == 256
    assert graph.edges[0].kind == "BLIT_TO_DISPATCH"
    _assert_fork_join(graph, ["l0.key", "l0.value"])
    by_id = {n.op_id: n for n in graph.nodes}
    assert len(by_id) == len(graph.nodes)
    # Four active rows, 802 concatenated projection columns, two heads,
    # and two expert routes per token in the tiny model.
    q = by_id["l0.q"]
    assert q.kernel_shape == (4, 802, 128) and q.split_k == 2
    assert q.shared_bytes == kernel_launch_geometry(q.kernel_name, q.kernel_shape, split_k=q.split_k)[2]
    attention, moe = by_id["l0.attention"], by_id["l0.moe"]
    assert attention.kernel_shape == (4, 2, 16) and moe.kernel_shape == (4, 128)
    for start, expected in (
        (q, [("dense_w8a8", (101, 1, 2)), ("dense_w8a8_split_k_reduce", (13, 1, 1))]),
        (attention, [("flash_decode", (8, 16, 1)), ("flash_merge", (8, 1, 1))]),
        (moe, [("grouped_moe_gate_up", (16, 4, 1)), ("grouped_moe_down", (16, 4, 1)),
               ("grouped_moe_reduce", (4, 1, 1))]),
    ):
        for step, (name, grid) in enumerate(expected):
            node = graph.nodes[start.node_id + step]
            assert (node.kernel_name, node.grid) == ("selkie_" + name, grid)
            assert node.threads == ((256, 1, 1) if "split_k_reduce" in name else (32, 1, 1))
            if step:
                assert any(edge.src_id == node.node_id - 1 and edge.dst_id == node.node_id
                           and edge.kind == "DEVICE_RAW" for edge in graph.edges)
    if arch not in PDL_ARCHES:
        with pytest.raises(ValueError, match="PDL"):
            build_cuda_graph_plan(physical_round, arch=arch, pdl_overlap=True)
    else:
        assert build_cuda_graph_plan(physical_round, arch=arch, pdl_overlap=True).has_pdl
    with pytest.raises(ValueError):
        build_cuda_graph_plan(replace(physical_round, wipe_manifest=()))
    with pytest.raises(ValueError):
        build_cuda_graph_plan(replace(physical_round, persistent_handles=(object(),)))


def _round_bytes():
    from selkie.backends.cuda_cute import pack_round_control_block

    return pack_round_control_block(bucket_m=4)


def _execution_round():
    from types import SimpleNamespace as Record

    slots = tuple(Record(slot_id=i, storage=kind, nbytes=size, wipe_on_exit=i != 0)
                  for i, (kind, size) in enumerate((
                      ("WEIGHT_RO", 1024), ("EPISODE_RW", 17), ("SCRATCH_TEMP", 21),
                      ("LTW_SLAB", 128), ("CTRL_IO", 256))))
    return Record(slots=slots, wipe_slots=(1, 2, 3, 4), rcb_slot=4, ltw_slab_slot=3, epochs=(
        Record(concurrent=False, ops=(
            Record(op_id="fill", slot_id=1, offset=2, nbytes=9, value=55),
            Record(op_id="copy", src_slot=1, src_off=1, dst_slot=2, dst_off=5, nbytes=11))),
        Record(concurrent=True, ops=(Record(op_id="large", grid=(2, 7, 1)),
                                     Record(op_id="small", grid=(3, 1, 1)))),
        Record(concurrent=False, pre_barrier="EXEC_WAR", ops=(Record(op_id="join"),))))


@pytest.mark.parametrize("codec", ["w8a8", "fp16", "bf16", "fp8"])
def test_dense_launch_geometry(codec):
    from selkie.backends.cuda_cute import kernel_launch_geometry

    kernel = f"selkie_dense_{codec}"
    for shape, split, expected in [((16, 8, 128), 1, (1, 1, 1)), ((17, 33, 256), 4, (5, 2, 4))]:
        assert kernel_launch_geometry(kernel, shape, split_k=split) == (expected, (32, 1, 1), 768)


@pytest.mark.parametrize("field,value", [("grid", (1, 1, 1)), ("threads", (64, 1, 1)),
                                          ("shared_bytes", 64)])
def test_binding_mismatch_rejected_before_instantiate(physical_round, field, value):
    from selkie.backends.cuda_cute import (
        CudaGraphNodeKind, CudaGraphSession, CudaKernelBinding, MockCudaGraphDriver,
        build_cuda_graph_plan, validate_kernel_binding_geometry,
    )

    def forbidden(*args):
        pytest.fail("invalid binding reached a kernel factory")

    graph = build_cuda_graph_plan(physical_round)
    kernels = [n for n in graph.nodes if n.kind == CudaGraphNodeKind.KERNEL]
    bindings = {n.op_id: CudaKernelBinding(n.grid, n.threads, n.shared_bytes, forbidden, forbidden)
                for n in kernels}
    dense = next(n for n in kernels if n.op_id == "l0.q")
    validate_kernel_binding_geometry(dense, bindings[dense.op_id])
    bindings[dense.op_id] = replace(bindings[dense.op_id], **{field: value})
    driver = MockCudaGraphDriver()
    with pytest.raises(ValueError, match=field):
        CudaGraphSession(graph, driver=driver, kernel_bindings=bindings).open_episode()
    assert driver.instantiations == 0 and not driver.active and not driver.lease.locked()
    with pytest.raises(ValueError, match="geometry"):
        replace(graph, nodes=tuple(replace(n, **{field: value}) if n == dense else n for n in graph.nodes))


def test_graph_execution_plan_blits_and_pdl():
    from selkie.backends.cuda_cute import CudaGraphSession, MockCudaGraphDriver, build_cuda_graph_plan

    plan = _execution_round()
    graph = build_cuda_graph_plan(plan, arch="sm90", pdl_overlap=True)
    _assert_fork_join(graph, ["small", "large"])
    assert [e.kind for e in graph.edges[-2:]] == ["PDL_OVERLAP"] * 2
    assert graph.nodes[-1].pdl_overlap
    driver = MockCudaGraphDriver()
    with CudaGraphSession(graph, driver=driver) as session:
        driver.buffers[3].fill(255)
        session.launch_round(_round_bytes())
        assert not driver.buffers[3].any()
        assert driver.buffers[2].tolist() == [0]*6 + [55]*9 + [0]*6
    assert session.wipe_receipt.wiped_bytes == 422
    for invalid in ((1, 3, 4), (0, 1, 2, 3, 4), (1, 2, 2, 3, 4)):
        plan.wipe_slots = invalid
        with pytest.raises(ValueError, match="wipe_slots"):
            build_cuda_graph_plan(plan)


@pytest.mark.parametrize("arch", PDL_ARCHES)
@pytest.mark.parametrize("barrier,per_op", [
    ("DEVICE_RAW", False), ("DEVICE_RAW", True), ("PDL_OVERLAP", True),
])
def test_cuda_pdl_visibility_and_binding_provenance(arch, barrier, per_op):
    from selkie.backends.cuda_cute import graph_runner as cuda

    plan = _execution_round()
    join = plan.epochs[-1]
    join.pre_barrier = barrier
    join.ops[0].pdl_overlap = per_op
    disabled = cuda.build_cuda_graph_plan(plan, arch=arch)
    assert all(e.kind == "DEVICE_RAW" for e in disabled.edges[-2:])
    graph = cuda.build_cuda_graph_plan(plan, arch=arch, pdl_overlap=True, pdl_raw=not per_op)
    assert all(e.kind == "PDL_OVERLAP" and e.raw_pdl for e in graph.edges[-2:])
    assert all(e.kind == "BLIT_TO_DISPATCH" and not e.raw_pdl for e in graph.edges[:-2])
    assert [n.op_id for n in graph.nodes if n.pdl_overlap] == ["join"]

    def forbidden(*args):
        pytest.fail("binding validation reached the kernel factory")

    bindings = {n.op_id: cuda.CudaKernelBinding(n.grid, n.threads, n.shared_bytes, forbidden, forbidden)
                for n in graph.nodes if n.kind is cuda.CudaGraphNodeKind.KERNEL}
    driver = cuda.MockCudaGraphDriver()
    # Even a single RAW input requires synchronization at the join.
    mixed = replace(graph, edges=(*graph.edges[:-1], replace(graph.edges[-1], raw_pdl=False)))
    with pytest.raises(ValueError, match="join.*supports_pdl_sync"):
        cuda.CudaGraphSession(mixed, driver=driver, kernel_bindings=bindings).open_episode()
    assert driver.instantiations == 0 and not driver.active and not driver.lease.locked()

    war = cuda.build_cuda_graph_plan(_execution_round(), arch=arch, pdl_overlap=True)
    assert not any(e.raw_pdl for e in war.edges)
    assert war.plan_digest != graph.plan_digest
    # Every hazardous PDL consumer (including WAR-only edges) requires supports_pdl_sync.
    with pytest.raises(ValueError, match="join.*supports_pdl_sync"):
        cuda._validate_bindings(war, bindings)
    bindings["join"] = replace(bindings["join"], supports_pdl_sync=True)
    cuda._validate_bindings(war, bindings)
    cuda._validate_bindings(graph, bindings)
    # Explicit PDL_OVERLAP epoch without an opted-in consumer is rejected before lowering.
    unflagged = _execution_round()
    unflagged.epochs[-1].pre_barrier = "PDL_OVERLAP"
    with pytest.raises(ValueError, match="pdl_overlap"):
        cuda.build_cuda_graph_plan(unflagged, arch=arch, pdl_overlap=True)


@pytest.mark.parametrize("arch", ["sm75", "sm80", "sm89"])
def test_cuda_rejects_unsupported_pdl_in_tape_and_direct_graph(arch):
    from selkie.backends.cuda_cute import build_cuda_graph_plan

    plan = _execution_round()
    plan.epochs[-1].pre_barrier = "PDL_OVERLAP"
    plan.epochs[-1].ops[0].pdl_overlap = True
    with pytest.raises(ValueError, match="PDL"):
        build_cuda_graph_plan(plan, arch=arch)
    graph = build_cuda_graph_plan(plan, arch="sm90", pdl_overlap=True)
    with pytest.raises(ValueError, match="PDL"):
        replace(graph, arch=arch)
    plain = build_cuda_graph_plan(_execution_round(), arch=arch)
    with pytest.raises(ValueError, match="PDL"):
        replace(plain, edges=graph.edges)


def test_cuda_pdl_blit_endpoint_and_provenance_guards():
    from selkie.backends.cuda_cute import build_cuda_graph_plan

    plan = _execution_round()
    plan.epochs[-1].pre_barrier = "DEVICE_RAW"
    plain = build_cuda_graph_plan(plan, arch="sm90", pdl_overlap=True)
    assert all(e.kind == "DEVICE_RAW" for e in plain.edges[-2:])
    with pytest.raises(ValueError, match="RAW PDL"):
        replace(plain, edges=(*plain.edges[:-1], replace(plain.edges[-1], raw_pdl=True)))
    first, *rest = plain.nodes
    with pytest.raises(ValueError, match="PDL"):
        replace(plain, nodes=(replace(first, pdl_overlap=True), *rest))
    graph = build_cuda_graph_plan(plan, arch="sm90", pdl_overlap=True, pdl_raw=True)
    with pytest.raises(ValueError, match="PDL"):
        replace(graph, edges=(*graph.edges[:-1], replace(graph.edges[-1], src_id=0)))


def test_cuda_pdl_promotes_physical_kernel_stages_only(physical_round):
    from selkie.backends.cuda_cute import build_cuda_graph_plan, CudaGraphNodeKind

    graph = build_cuda_graph_plan(physical_round, arch="sm100", pdl_overlap=True, pdl_raw=True)
    for edge in graph.edges:
        src, dst = graph.nodes[edge.src_id], graph.nodes[edge.dst_id]
        if src.kind is dst.kind is CudaGraphNodeKind.KERNEL:
            assert edge.kind == "PDL_OVERLAP" and edge.raw_pdl and dst.pdl_overlap
        else:
            assert edge.kind == "BLIT_TO_DISPATCH" and not edge.raw_pdl


def test_graph_soak_200_rounds(physical_round):
    from selkie.backends.cuda_cute import (
        CudaGraphSession, MockCudaGraphDriver, build_cuda_graph_plan, pack_round_control_block,
    )

    graph = build_cuda_graph_plan(physical_round)
    driver = MockCudaGraphDriver()
    buffers = {name: np.full(size, 0xa5, np.uint8) for name, _, size in graph.wipe_spans}
    with CudaGraphSession(graph, driver=driver, episode_buffers=buffers) as session:
        for i in range(200):
            rcb = pack_round_control_block(ltw_epoch=i+1, pos=i, bucket_m=4)
            receipt = session.launch_round(rcb, staging_offset=(i // 50)*256)
            assert receipt.is_topology_only
            assert buffers[graph.rcb_slot].tobytes() == rcb
            assert receipt.round_index == i and receipt.rcb_epoch == i+1
            assert receipt.recaptures == 0 and receipt.exec_updates == i // 50
        assert driver.instantiations == 1
        driver.canary(0x55)
        assert all(buf[-1] for buf in buffers.values())
    wipe = session.wipe_receipt
    assert wipe.passed and wipe.is_topology_only and wipe.verify_zero_status == wipe.leaked_bytes == 0
    assert wipe.graph_destroyed and wipe.stream_destroyed
    assert not driver.buffers and not session.episode_buffers
    assert all(not buf.any() for buf in buffers.values())
    with pytest.raises(RuntimeError):
        session.launch_round(bytes(256))


@pytest.mark.parametrize("wipe_fault", [False, True])
def test_abandoned_session_wipes_and_releases_driver(wipe_fault):
    from selkie.backends.cuda_cute import CudaGraphSession, MockCudaGraphDriver, build_cuda_graph_plan

    graph = build_cuda_graph_plan(_execution_round())
    driver = MockCudaGraphDriver(inject_wipe_fault=wipe_fault)
    session = CudaGraphSession(graph, driver=driver).open_episode()
    session.write_canary()
    buffers = tuple(driver.buffers.values())
    assert driver.lease.locked() and all(b.any() for b in buffers)
    ref = weakref.ref(session)
    del session
    gc.collect()
    assert ref() is None and all(not b.any() for b in buffers)
    assert not driver.active and not driver.lease.locked() and not driver.buffers
    assert driver.quarantined is wipe_fault
    if wipe_fault:
        with pytest.raises(RuntimeError, match="quarantined"):
            CudaGraphSession(graph, driver=driver).open_episode()
    else:
        with CudaGraphSession(graph, driver=driver) as reused:
            assert reused.launch_round(_round_bytes()).is_topology_only


@pytest.mark.parametrize("when", ["instantiate", "launch", "body", "wipe"])
def test_graph_teardown_and_quarantine(when):
    from selkie.backends.cuda_cute import CudaGraphSession, MockCudaGraphDriver, build_cuda_graph_plan

    def fail(*args):
        raise LookupError("episode interrupted")

    buf = np.full(17, 0xff, np.uint8)
    driver = MockCudaGraphDriver(inject_wipe_fault=when == "wipe")
    if when in ("instantiate", "launch"):
        setattr(driver, when, fail)
    graph = build_cuda_graph_plan(_execution_round())
    session = CudaGraphSession(graph, driver=driver, episode_buffers={1: buf})
    with pytest.raises(RuntimeError if when == "wipe" else LookupError):
        with session:
            session.launch_round(_round_bytes())
            if when == "body":
                fail()
    assert not driver.active and not driver.buffers
    assert session.quarantined == driver.quarantined == (when == "wipe")
    assert session.wipe_receipt.graph_destroyed and session.wipe_receipt.stream_destroyed
    assert session.wipe_receipt.passed == (when != "wipe")
    assert bool(session.wipe_receipt.verify_zero_status) == (when == "wipe")
    assert not buf.any()
    if when == "wipe":
        with pytest.raises(RuntimeError):
            CudaGraphSession(graph, driver=driver).open_episode()


@pytest.mark.parametrize("failure", ["dirty", "leak", "exception"])
def test_failed_instantiate_and_failed_wipe_quarantine(failure):
    from selkie.backends.cuda_cute import CudaGraphSession, MockCudaGraphDriver, build_cuda_graph_plan

    class BrokenDriver(MockCudaGraphDriver):
        def instantiate(self):
            self.canary(0xAC)
            raise LookupError("failed to instantiate")

        def wipe_and_verify(self):
            if failure == "exception":
                raise RuntimeError("wipe unavailable")
            return super().wipe_and_verify()[0], int(failure == "leak")

    driver = BrokenDriver(inject_wipe_fault=failure == "dirty")
    host = np.ones(17, np.uint8)
    graph = build_cuda_graph_plan(_execution_round())
    session = CudaGraphSession(graph, driver=driver, episode_buffers={1: host})
    with pytest.raises(LookupError, match="instantiate"):
        session.open_episode()
    assert session.quarantined and driver.quarantined and not session.wipe_receipt.passed
    assert not driver.active and not driver.lease.locked() and not host.any()
    with pytest.raises(RuntimeError, match="quarantined"):
        CudaGraphSession(graph, driver=driver).open_episode()


def test_graph_tail_and_alias_guards():
    from selkie.backends.cuda_cute import (
        CudaGraphSession, MockCudaGraphDriver, build_cuda_graph_plan, verify_zero_u64,
    )

    buf = np.zeros(23, np.uint8)
    for i in range(len(buf)):
        buf[i] = 128
        assert verify_zero_u64(buf)
        buf[i] = 0
    assert verify_zero_u64(buf) == 0
    graph = build_cuda_graph_plan(_execution_round())
    with pytest.raises(ValueError, match="overlapping"):
        CudaGraphSession(graph, driver=MockCudaGraphDriver(), episode_buffers={1: buf[:17], 2: buf[2:]})


def test_graph_backend_cache_and_abba(physical_round):
    from selkie.backends.cuda_cute import CudaBackendRunner, CudaGraphPlan

    profile = planner.nvidia_profile_from_table(L4)
    runner = CudaBackendRunner(profile, allow_mock=True)
    graph = runner.compile_plan(physical_round)
    assert runner.compile_plan(physical_round) is graph
    assert runner.compile_and_verify(graph)
    assert runner.driver.instantiations == 2
    assert set(runner._cache) == {(graph.plan_digest, graph.arch, profile.key.fingerprint_sha256())}
    with pytest.raises(ValueError, match="bucket"):
        runner.compile_plan(physical_round, bucket_m=8)
    assert runner.compile_plan(physical_round, flash_splits=8).plan_digest != graph.plan_digest
    with runner.open_episode(graph) as session:
        with pytest.raises(ValueError):
            session.launch_round(bytes(255))
    assert runner.close_episode(session).passed
    a, b = runner.benchmark_abba(graph, graph, blocks=2)
    assert a == b and a > 0 and runner.driver.instantiations == 11
    assert all(type(g) is CudaGraphPlan and g.persistent_handles == () for g in runner._cache.values())
    assert not runner.driver.buffers and not runner.driver.active


def test_live_verification_requires_kernel_bindings(physical_round):
    from selkie.backends.cuda_cute import CudaBackendRunner, MockCudaGraphDriver

    driver = MockCudaGraphDriver()
    runner = CudaBackendRunner(planner.nvidia_profile_from_table(T4), driver=driver)
    graph = runner.compile_plan(physical_round)
    assert graph.arch == "sm75" and graph.is_topology_only
    with pytest.raises(ValueError, match="bind"):
        runner.compile_and_verify(graph)
    with pytest.raises(ValueError, match="bind"):
        runner.benchmark_abba(graph, graph)
    assert driver.instantiations == 0
    assert runner.verify_topology_and_wipe(graph)
    assert driver.instantiations == 2
    assert runner.compile_and_verify(graph, allow_topology_only=True)
    assert driver.instantiations == 4
    assert not driver.active and not driver.buffers


def test_optimize_with_mock_cuda_runner():
    import selkie
    from selkie.backends.cuda_cute import CudaBackendRunner

    profile = planner.nvidia_profile_from_table(L4)
    runner = CudaBackendRunner(profile, allow_mock=True)
    result = selkie.optimize(llama3_8b(layers=2), target=profile, runner=runner)
    assert result.profile == profile and result.best in result.candidates
    assert len(result.candidates) >= 2 and not result.residuals and not result.alerts
    assert result.best.gpu_ms_per_round == min(c.gpu_ms_per_round for c in result.candidates)
    assert all(plan.physical_plan is not None for plan in result.candidates)
    assert runner.driver.instantiations > 2 and runner._cache
    assert all(graph.arch == "sm89" and graph.is_topology_only for graph in runner._cache.values())
    assert not runner.driver.active and not runner.driver.buffers and not runner.driver.lease.locked()


@pytest.fixture
def native_driver(monkeypatch):
    """Run through the ctypes ABI while replacing only the CUDA library."""
    from types import SimpleNamespace
    from selkie.backends.cuda_cute import graph_runner as graph, probe_driver

    calls = []
    fault = SimpleNamespace(partial_init=False, wipe=False)
    canaries = {}

    def symbol(name):
        def invoke(*args):
            calls.append(name)
            if name == "session_create":
                assert args[1:4] == (89, 0, 4)
                assert list(args[4][:4]) == [17, 21, 128, 256]
                if fault.partial_init:
                    # cudaErrorIllegalState after a failed partial-allocation wipe.
                    return 401
                args[0][0] = 1234
            else:
                assert args[0] == 1234
            if name == "launch":
                if fault.wipe:
                    assert ct.string_at(args[1], 256) == _round_bytes()
                args[2][0] = 1.25
            if name == "stats":
                args[2][0] = calls.count("exec_update")
            if name == "transfer":
                _, slot, ptr, size, upload = args
                if upload and size == 1:
                    canaries[slot] = ct.c_ubyte.from_address(ptr).value
                if not upload:
                    ct.memset(ptr, canaries[slot] if size == 1 else 0x3C, size)
            if name == "wipe_and_destroy":
                args[1][0], args[2][0] = (128, 17) if fault.wipe else (0, 0)
                return 999 if fault.wipe else 0
            return 0
        return invoke

    names = re.findall(r'extern "C" int selkie_graph_(\w+)\(', graph.graph_cuda_source())
    api = graph._native_api(SimpleNamespace(**{"selkie_graph_"+n: SimpleNamespace() for n in names}))
    # CFUNCTYPE cannot forward assertion errors from callbacks. Record the
    # arguments here and check call counts and receipts outside the C frames.
    errors = []

    def callback(name):
        def checked(*args):
            try:
                return symbol(name)(*args)
            except Exception as exc:
                errors.append(exc)
                return 1
        return checked

    lib = SimpleNamespace(**{name: ct.CFUNCTYPE(fn.restype, *fn.argtypes)(
        callback(name.removeprefix("selkie_graph_"))) for name, fn in vars(api).items()})
    monkeypatch.setattr(probe_driver, "cuda_available", lambda: True)
    monkeypatch.setattr(graph, "compile_cuda_library", lambda source, arch: lib)
    yield graph.LiveCudaGraphDriver("sm89"), calls, fault
    assert not errors


def test_bound_live_verification_requires_successful_reference(native_driver):
    from selkie.backends.cuda_cute import CudaBackendRunner, CudaGraphNodeKind, CudaKernelBinding

    driver, calls, _ = native_driver
    runner = CudaBackendRunner(planner.nvidia_profile_from_table(L4), driver=driver)
    graph = runner.compile_plan(_execution_round())
    checked = []

    def reject(node, session):
        assert not session.plan.is_topology_only
        checked.append(node.op_id)
        return False

    bindings = {n.op_id: CudaKernelBinding(n.grid, n.threads, n.shared_bytes,
                                          lambda *_: (123, (ct.c_int(1),)), reject)
                for n in graph.nodes if n.kind == CudaGraphNodeKind.KERNEL}
    incomplete = dict(bindings, join=replace(bindings["join"], reference_check=None))
    with pytest.raises(ValueError, match="reference"):
        runner.compile_and_verify(graph, bindings=incomplete)
    assert not calls
    assert not runner.compile_and_verify(graph, bindings=bindings)
    assert checked and calls.count("add_bound_kernel") == len(bindings)
    assert calls.count("wipe_and_destroy") == 1 and not driver.quarantined
    assert graph.is_topology_only and not driver.active and not driver.lease.locked()


def test_bound_replay_and_abba_wipe_reference_readbacks(native_driver):
    from selkie.backends.cuda_cute import CudaBackendRunner, CudaGraphNodeKind, CudaKernelBinding

    driver, calls, _ = native_driver
    runner = CudaBackendRunner(planner.nvidia_profile_from_table(L4), driver=driver)
    graph = runner.compile_plan(_execution_round())
    references = []

    def check(node, session):
        assert not session.plan.is_topology_only
        data = session.read_slot(1)
        references.append(data)
        return data.tobytes() == bytes([0x3C])*17

    bindings = {n.op_id: CudaKernelBinding(n.grid, n.threads, n.shared_bytes,
                                          lambda *_: (123, (ct.c_int(1),)), check)
                for n in graph.nodes if n.kind is CudaGraphNodeKind.KERNEL}
    assert runner.compile_and_verify(graph, bindings=bindings)
    assert runner.benchmark_abba(graph, graph, blocks=1, bindings=(bindings, bindings)) == (.00125, .00125)
    assert calls.count("wipe_and_destroy") == 6 and "add_kernel" not in calls
    assert len(references) == 6*len(bindings) and all(not data.any() for data in references)
    assert graph.is_topology_only and not driver.active and not driver.lease.locked()


@pytest.mark.parametrize("partial_init", [False, True])
def test_native_driver_offline_calls(native_driver, partial_init):
    from selkie.backends.cuda_cute import graph_runner as graph

    driver, calls, fault = native_driver
    fault.partial_init, fault.wipe = partial_init, not partial_init
    plan = graph.build_cuda_graph_plan(_execution_round())
    host = np.full(17, 255, dtype=np.uint8)
    session = graph.CudaGraphSession(plan, driver=driver, episode_buffers={1: host})
    if partial_init:
        with pytest.raises(RuntimeError, match="401"):
            session.open_episode()
        assert calls == ["session_create"]
        assert session.quarantined and driver.quarantined
        assert not session.wipe_receipt.passed and session.wipe_receipt.verify_zero_status == 401
        assert not host.any() and not driver.active and not driver.lease.locked()
        with pytest.raises(RuntimeError, match="quarantined"):
            graph.CudaGraphSession(plan, driver=driver).open_episode()
        assert calls == ["session_create"]
        return
    with pytest.raises(RuntimeError, match="status=128"):
        with session:
            for offset in (0, 256, 256):
                receipt = session.launch_round(_round_bytes(), staging_offset=offset)
            assert receipt.exec_updates == 1 and receipt.gpu_us == 1.25
    assert calls.count("instantiate") == calls.count("wipe_and_destroy") == 1
    assert calls.count("add_dep") == len(plan.edges)
    assert not host.any() and not driver.active and not driver._handle.value
    assert session.quarantined and driver.quarantined
    assert session.wipe_receipt.verify_zero_status == 128
    assert session.wipe_receipt.leaked_bytes == 17
    assert not session.wipe_receipt.passed



@pytest.fixture(scope="module")
def cert_script():
    from selkie.tests import _cuda_cert_helpers
    return _cuda_cert_helpers


@pytest.mark.parametrize("sku,dtype", [(T4, "fp16"), (A80, "bf16")])
def test_held_out_decode_traffic(cert_script, sku, dtype):
    profile = planner.nvidia_profile_from_table(sku)
    assert cert_script.matrix_dtype(profile.key.arch) == dtype
    for m in (4, 17):
        ops = list(cert_script.decode_ops(m, 512, "full", profile))
        matrices = [op for op in ops if op.M]
        assert [op.family for op in matrices] == ["dense"] + ["moe"]*4
        for op in matrices:
            assert op.matrix == dtype and op.grid > 0 and op.schedule.split_k == 1
            assert op.reusable_bytes > 0
            assert op.read_bytes - op.reusable_bytes >= 2*op.K*op.N
        dense = matrices[0]
        assert dense.read_bytes - dense.reusable_bytes == 2*dense.K*(dense.N+m)
        warm = next(cert_script.decode_ops(m, 512, "full", profile, warm_input=True))
        assert warm.reusable_bytes == dense.reusable_bytes + 2*m*dense.K
        assert dense.grid == 32*((m+15)//16)
        assert all(cost > 0 for cost in cert_script.predict(SelkieSim(profile), m, 512, "full").values())


def test_certification_cmp_tiers(cert_script):
    result = {}
    x = np.array([-1., 1.], dtype=np.float32)
    actual = np.nextafter(x, np.float32(2.))
    cert_script.compare(result, "one_ulp", actual, x, atol=1e-4)
    assert result["one_ulp"]["passed"] and result["one_ulp"]["max_ulp"] == 1
    assert result["one_ulp"]["max_abs_err"] == 2**-23
    cert_script.compare(result, "bits", actual.view(np.uint32), x.view(np.uint32))
    assert not result["bits"]["passed"]
    for tol, passed in ((1e-4, False), (5e-3, True)):
        cert_script.compare(result, "fp32", x + np.float32(.002), x, atol=tol)
        assert result["fp32"]["passed"] is passed
    cert_script.compare(result, "nan", np.full_like(x, np.nan), x, atol=5e-3)
    assert not result["nan"]["passed"]


@pytest.mark.parametrize("fault", [None, "dirty", "error"])
def test_certification_verifies_every_owned_buffer(cert_script, fault):
    from types import SimpleNamespace

    class Buffer(np.ndarray):
        def data_ptr(self):
            return self.ctypes.data

        def element_size(self):
            return self.itemsize

        def zero_(self):
            self.fill(0)

        def is_contiguous(self):
            return self.flags.c_contiguous

        def cpu(self):
            return self

        def numpy(self):
            return self

    buffers = [np.ones(n, np.uint8).view(Buffer) for n in (17, 32, 1)]
    stream = SimpleNamespace(device=0, cuda_stream=123, synchronize=lambda: None)
    torch = SimpleNamespace(int32=np.int32, full=lambda shape, x, device, dtype:
                            np.full(shape, x, dtype).view(Buffer))
    seen = []

    def verify(ptr, status, size, cuda_stream):
        assert cuda_stream == stream.cuda_stream and not any(ct.string_at(ptr, size))
        seen.append((ptr, size))
        ct.c_uint32.from_address(status).value = int(fault == "dirty" and len(seen) == 1)
        return int(fault == "error" and len(seen) == 1)

    library = SimpleNamespace(selkie_cert_verify_zero_u64=verify)
    receipt = {}
    if fault:
        with pytest.raises(RuntimeError, match="quarantined"):
            cert_script.wipe_device(torch, stream, buffers, library, receipt)
        assert not receipt["passed"] and receipt["quarantined"]
    else:
        cert_script.wipe_device(torch, stream, buffers, library, receipt)
        assert receipt["passed"] and receipt["verify_zero_status"] == 0
        assert receipt["verified_tensors"] == 3 and receipt["verified_bytes"] == 50
    assert seen == [(x.data_ptr(), x.nbytes) for x in buffers]


def test_turn2_review_regressions(nvrtc):
    from selkie.backends.cuda_cute import emit
    from selkie.backends.cuda_cute.emit import repack_weights_cuda, unpack_weights_cuda

    # 1. Branched tree with null accepted_path must preserve committed history (return 0).
    qwen_src = emit.emit_qwen4_kernels("sm75")
    assert "if (parents[i] != i - 1) return 0;" in qwen_src

    # 2. SM75 MXFP8 grouped MoE keeps unscaled E4M3FN in FP16 MMA and applies E8M0 in FP32.
    sm75_mxfp8 = emit.emit_grouped_moe_kernel("sm75", 4, 2, 64, 64, codec="mxfp8")
    assert "moe_mxfp8_unscaled" in sm75_mxfp8 and 'asm("mul.rn.f32' in sm75_mxfp8
    ptx = _compile_ptx(nvrtc, "sm75", sm75_mxfp8)
    assert "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32" in ptx and ".bf16" not in ptx

    # 3. Scalar NVFP4 global gain broadcasts across experts and round-trips losslessly.
    codes = np.arange(2 * 4 * 8, dtype=np.uint8).reshape(2, 4, 8)
    scales = np.full((2, 4, 1), 64, dtype=np.uint8)
    scalar_gain = np.float32(1.75)
    packed = repack_weights_cuda((codes, scales, scalar_gain), "nvfp4", arch="sm89")
    assert packed["global_scale"].shape == (2,)
    np.testing.assert_allclose(packed["global_scale"], [1.75, 1.75])
    rec_c, rec_s, rec_g = unpack_weights_cuda(packed)
    assert rec_g.shape == () and float(rec_g) == pytest.approx(1.75)
    np.testing.assert_array_equal(rec_c, codes)
    np.testing.assert_array_equal(rec_s, scales)
    assert "w.gain[e*w.gain_stride]" in emit.emit_grouped_moe_kernel("sm89", 2, 1, 64, 64, codec="nvfp4")


def test_optimizer_binds_cuda_graph_and_preserves_flash_splits():
    from selkie.backends.cuda_cute import CudaBackendRunner, CudaKernelBinding, MockCudaGraphDriver
    from selkie.lower.execution_plan import RoundControlBlock
    from selkie.lower.sku_planner import nvidia_profile_from_table
    from selkie.optimize import optimize

    class _StubLiveDriver:
        def __init__(self):
            self._inner = MockCudaGraphDriver()
            self.lease = self._inner.lease
            self.bound_count = 0
            self.uploads = []

        @property
        def quarantined(self):
            return self._inner.quarantined

        @quarantined.setter
        def quarantined(self, val):
            self._inner.quarantined = val

        def create(self, plan, buffers):
            self.rcb_slot = plan.rcb_slot
            self._inner.create(plan, buffers)

        def add_memset_node(self, node):
            self._inner.add_memset_node(node)

        def add_memcpy_node(self, node):
            self._inner.add_memcpy_node(node)

        def add_kernel_node(self, node, binding=None):
            assert binding is not None
            self.bound_count += 1
            self._inner.add_kernel_node(node)

        def add_dep(self, edge):
            self._inner.add_dep(edge)

        def instantiate(self):
            self._inner.instantiate()

        def exec_update(self, offset):
            self._inner.exec_update(offset)

        def launch(self, rcb):
            receipt = self._inner.launch(rcb)
            self.uploads.append(RoundControlBlock.unpack(self._inner.buffers[self.rcb_slot].tobytes()))
            return receipt

        def canary(self, value):
            self._inner.canary(value)

        def wipe_and_verify(self):
            return self._inner.wipe_and_verify()

        def destroy(self):
            self._inner.destroy()

        def slot_pointer(self, slot):
            return self._inner.buffers[slot].ctypes.data

        def __getattr__(self, name):
            return getattr(self._inner, name)

    for sku, expected_splits in (("l4_24gb_sm89", 16), ("a100_40gb_sm80", 32)):
        prof = nvidia_profile_from_table(sku)
        driver = _StubLiveDriver()

        def make_bindings(graph):
            return {
                node.op_id: CudaKernelBinding(
                    node.grid, node.threads, node.shared_bytes,
                    lambda n, slot_ptr: (0x1000, ()),
                    lambda n, sess: True,
                )
                for node in graph.nodes
                if node.kind.value == "kernel"
            }

        runner = CudaBackendRunner(prof, driver=driver, allow_mock=False, binding_factory=make_bindings)
        res = optimize(llama3_8b(layers=2, max_len=4096), prof, runner=runner)
        assert driver.bound_count > 0
        assert res.best.flash_splits == expected_splits
        graph = runner.compile_plan(res.best, bucket_m=res.best.physical_plan.model.max_verify_m)
        assert graph.flash_splits == expected_splits
        flash_nodes = [n for n in graph.nodes if n.kernel_name == "selkie_flash_decode"]
        assert flash_nodes and all(n.grid[1] == expected_splits for n in flash_nodes)
        assert res.residuals and [rcb.ltw_epoch for rcb in driver.uploads[:2]] == [1, 2]
        assert any(rcb.ltw_epoch == 0 for rcb in driver.uploads)  # first ABBA block
        for rcb in driver.uploads:
            assert rcb.flash_splits == expected_splits
            assert rcb.active_M == rcb.bucket_M == 8
            assert (rcb.pos, rcb.kv_span, rcb.max_ctx) == (4088, 4096, 4096)
            assert rcb.tree_depth == 8 and rcb.anc == tuple(range(-1, 7))
            assert rcb.row_pos == tuple(range(4088, 4096))
            assert rcb.tree_mask == (1, 3, 7, 15, 31, 63, 127, 255)


def _thread_dispatch_plan():
    from .test_execution_plan import _build, _epoch, _launch

    node = replace(_launch("thread_grid"), grid=(33, 5, 3), threads=(16, 4, 2),
                   dispatch_threads=True)
    return _build(_epoch(0, node))


def test_cuda_thread_dispatch_uses_blocks():
    from selkie.backends.cuda_cute import build_cuda_graph_plan

    kernel = build_cuda_graph_plan(_thread_dispatch_plan()).nodes[-1]
    assert kernel.grid == (3, 2, 2) and kernel.threads == (16, 4, 2)


@pytest.mark.parametrize("tape", [False, True])
def test_cuda_graph_width_from_plan(tape):
    from selkie.backends.cuda_cute import build_cuda_graph_plan, CudaBackendRunner
    from selkie.lower.plan import lower

    plan = _thread_dispatch_plan() if tape else lower(sparse_decoder(tiny=True, max_len=32))
    runner = CudaBackendRunner(planner.nvidia_profile_from_table(L4), allow_mock=True)
    for compile_graph in (build_cuda_graph_plan, runner.compile_plan):
        assert compile_graph(plan).bucket_m == 8
        with pytest.raises(ValueError, match="bucket"):
            compile_graph(plan, bucket_m=4)


@pytest.mark.parametrize("active,bucket", [(1, 8), (0, 4), (5, 4)])
def test_cuda_graph_rcb_checked_before_update(active, bucket):
    from selkie.backends.cuda_cute import CudaGraphSession, MockCudaGraphDriver, build_cuda_graph_plan

    graph = build_cuda_graph_plan(_execution_round())
    data = bytearray(_round_bytes())
    struct.pack_into("<II", data, 24, active, bucket)
    with CudaGraphSession(graph, driver=MockCudaGraphDriver()) as session:
        with pytest.raises(ValueError, match="(?i)bucket|active"):
            session.launch_round(bytes(data), staging_offset=256)
        assert session.round_index == session.driver.exec_updates == 0


def test_cuda_readback_is_detached_and_scrubbed():
    from selkie.backends.cuda_cute import CudaGraphSession, MockCudaGraphDriver, build_cuda_graph_plan

    graph = build_cuda_graph_plan(_execution_round())
    with CudaGraphSession(graph, driver=MockCudaGraphDriver()) as session:
        session.launch_round(_round_bytes())
        data = session.read_slot(1)
        data.fill(42)
        assert session.read_slot(1)[2] == 55
    assert not data.any()


def test_cuda_wipe_host_continues_on_error():
    from selkie.backends.cuda_cute.graph_runner import _wipe_host

    class FaultyArray(np.ndarray):
        def fill(self, value):
            raise RuntimeError("fill failed")

    other = np.ones(17, np.uint8)
    with pytest.raises(RuntimeError, match="fill failed"):
        _wipe_host({0: other.copy().view(FaultyArray), 1: other})
    assert not other.any()


def test_cuda_wipe_continues_on_other_devices(simulated_cuda_wipe, monkeypatch):
    from selkie.backends.cuda_cute import CudaWipeError

    torch = pytest.importorskip("torch")
    sim = simulated_cuda_wipe
    first, second, third = sim.alias(0, 9), sim.alias(10, 20), sim.alias(21, 36)
    second.device, third.device = torch.device("cuda:1"), torch.device("cuda:2")

    def fence(device):
        if device == first.device:
            raise RuntimeError("first fence")

    def sync(stream):
        raise RuntimeError("stream sync")

    monkeypatch.setattr(torch.cuda, "synchronize", fence)
    sim.driver.cuStreamSynchronize = sync
    with pytest.raises(CudaWipeError) as exc:
        sim.wipe(first, second, third)
    assert (10, 10) in sim.calls and (21, 15) in sim.calls
    assert "first fence" in str(exc.value) and "stream sync" in str(exc.value)


def test_cuda_wipe_continues_after_memset_failure(simulated_cuda_wipe):
    from selkie.backends.cuda_cute import CudaWipeError

    sim = simulated_cuda_wipe
    memset = sim.driver.cuMemsetD8Async

    def fail_first(ptr, *args):
        if ptr == sim.allocation.data_ptr():
            raise RuntimeError("first memset")
        memset(ptr, *args)

    sim.driver.cuMemsetD8Async = fail_first
    with pytest.raises(CudaWipeError, match="first memset"):
        sim.wipe(sim.alias(0, 9), sim.alias(10, 20))
    assert sim.calls == ["fence", (10, 10), "sync"]


def test_cuda_s4_probe_counts_all_warps(monkeypatch):
    from types import SimpleNamespace
    from selkie.backends.cuda_cute import probe_driver

    torch = pytest.importorskip("torch")
    randint = torch.randint
    monkeypatch.setattr(torch, "randint", lambda *args, device, dtype: randint(*args, dtype=dtype))
    bench = SimpleNamespace(cores=1, occupancy=lambda *_: 1, kernel=lambda *_: None)

    def samples(bench, calls, rows, out, refs):
        for row in rows.values():
            assert row["output_elements"] == out.numel() == row["grid"] * 4 * 4 * 8 * 8
            assert row["ops"] == 2 * out.numel() * 32 * row["passes"]
        return rows

    monkeypatch.setattr(probe_driver, "_matrix_samples", samples)
    assert probe_driver._tc_probe(bench, "s4_s32")


def test_cuda_sparse_nonfinite_rank_below_finite_zero():
    from selkie.backends.cuda_cute import emit_qwen4_kernels

    source = emit_qwen4_kernels("sm89")
    topk = source.split("void sparse_index_topk_device(", 1)[1].split("\n}", 1)[0]
    assert topk.count("sparse_index_rank(scores[m])") == 3
    rank = source.split("unsigned sparse_index_rank(", 1)[1].split("\n}", 1)[0]
    assert "if (!finite_bits(score)) return 0" in rank
    assert "(__float_as_uint(score) & 0x7fffffffu) + 1u" in rank


def test_cuda_split_k_wide_partition_math():
    from selkie.backends.cuda_cute import emit_dense_fp16_kernel

    source = emit_dense_fp16_kernel("sm89", 16, 8, 2**31 - 1, split_k=64)
    assert "unsigned long long tiles" in source
    assert "K + step - 1)" not in source
    assert "tiles * blockIdx.z" in source and "tiles * (blockIdx.z + 1" in source


def test_cuda_fp8_request_requires_mxfp8():
    from selkie.backends.cuda_cute import emit_grouped_moe_kernel

    with pytest.raises(ValueError, match="FP8"):
        emit_grouped_moe_kernel("sm89", 4, 2, 64, 64, codec="nvfp4", quantize_activations_fp8=True)


def test_cuda_conv_bias_residual_and_activation_order():
    from selkie.backends.cuda_cute import emit_qwen4_kernels

    source = emit_qwen4_kernels("sm89")
    body = source.split("void selkie_dilated_conv4(", 1)[1].split("\n}", 1)[0]
    assert "const float* bias" in body and "bool residual" in body
    assert body.index("bias[d]") < body.index("rsqrtf(") < body.index("selkie_sigmoid(y)")
    assert "taps[3]" in body


def test_cuda_conv_dynamic_taps_per_head():
    from selkie.backends.cuda_cute import emit_qwen4_kernels

    source = emit_qwen4_kernels("sm89")
    body = source.split("void selkie_dilated_conv4(", 1)[1].split("\n}", 1)[0]
    assert "const float* dynamic" in body and "d / (D / heads)" in body
    assert "dynamic ? 9.f : 5.f" in body
