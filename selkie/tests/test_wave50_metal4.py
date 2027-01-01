"""Wave 50 Apple10 scope, runner ABI and numerical boundary checks."""
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.metal4 import wave50_coissue as w
from selkie.backends.metal4.hf_q4_engine import HFQ4Metal4Engine
from selkie.contracts import OrderPolicy
from selkie.numeric import bf16_fence_np, swar_e4m3fn_pack


SPEC = w.Wave50CoissueSpec()
TILE = w.Wave50TileConfig()
REPORT = w.Metal4ResourceReport(max_regs=128, static_tg_bytes=16368, dynamic_tg_bytes=16)
QUANT = replace(SPEC, epilogue_op=w.EPILOGUE_WARP_QUANT_INT8)


@pytest.mark.parametrize("mode", ["atomic_bf162", "atomic_f32_twopass", "foo_ATOMIC_bar"])
def test_apple10_forbids_atomic_even_before_scope_check(mode):
    spec = replace(SPEC, scatter_mode=mode, execution_scope="partial")
    assert w.check_wave50_metal4_legality(spec, TILE) == "atomic_scatter_forbidden"


@pytest.mark.parametrize("spec,tile,error", [
    (SPEC, TILE, None),
    (replace(SPEC, m=7), replace(TILE, bm=7), None),
    (replace(SPEC, n=7), replace(TILE, bn=7, execution_scope="uniform"), None),
    (replace(SPEC, m=7, n=24), TILE, "G4c_MPP_EXECUTION_SCOPE"),
    (SPEC, replace(TILE, bm=8, bn=24), "G4c_MPP_EXECUTION_SCOPE"),
    (replace(SPEC, execution_scope="sg < 4"), TILE, "G4c_MPP_EXECUTION_SCOPE"),
    (SPEC, replace(TILE, execution_scope="execution_simdgroups<4>"), "G4c_MPP_EXECUTION_SCOPE"),
    (SPEC, replace(TILE, tg_mem_bytes=16384), None),
    (SPEC, replace(TILE, tg_mem_bytes=16385), "threadgroup_cap_exceeded"),
    (SPEC, replace(TILE, static_tg_bytes=8192, dynamic_tg_bytes=8193), "threadgroup_cap_exceeded"),
    (replace(QUANT, group_size=4), TILE, "quant_group"),
    (replace(QUANT, group_size=256, n=256), replace(TILE, bn=256, bn_per_simdgroup=256), "quant_group"),
    (replace(QUANT, n=120), TILE, "quant_group"),
    (QUANT, replace(TILE, bn=48), "quant_group"),
    (QUANT, replace(TILE, bn_per_simdgroup=16), "quant_group"),
])
def test_legal_dimensions_scope_and_budget(spec, tile, error):
    assert w.check_wave50_metal4_legality(spec, tile) == error


def test_split_k_and_numeric_firewall():
    check = w.check_wave50_metal4_legality
    assert check(SPEC, TILE, split_k=2) == "split_k_terminal_fusion"
    assert check(replace(SPEC, terminal_fusion=False), TILE, split_k=2) is None
    for op in (w.EPILOGUE_WARP_QUANT_INT8, w.EPILOGUE_WARP_QUANT_FP8):
        unfenced = replace(SPEC, epilogue_op=op, pre_quant_fence=False)
        assert check(unfenced, TILE, order=OrderPolicy.BOUNDED) == "numeric_fence"
        assert check(unfenced, TILE, approx_firewall=False, order=OrderPolicy.EXACT) == "numeric_fence"
        assert check(unfenced, TILE, approx_firewall=False, order=OrderPolicy.ORDERED) is None
        with pytest.raises(ValueError, match="numeric_fence"):
            w.build_wave50_program_spec(unfenced, TILE)


@pytest.mark.parametrize("report,error", [
    (REPORT, None),
    (replace(REPORT, max_regs=129), "regs_exceeded"),
    (replace(REPORT, spills=1), "spills_nonzero"),
    (replace(REPORT, dynamic_tg_bytes=17), "threadgroup_cap_exceeded"),
    (replace(REPORT, max_total_threads_per_tg=127), "threads_exceeded"),
    (replace(REPORT, thread_execution_width=64), "bad_simd_width"),
])
def test_resource_report_and_reflection(report, error):
    assert w.check_wave50_metal4_legality(SPEC, TILE, report=report) == error
    info = asdict(report)
    dynamic = info.pop("dynamic_tg_bytes")
    assert w.check_pso_reflection(info, launched_threads=128, dynamic_tg_bytes=dynamic) == error


def test_missing_evidence():
    assert w.check_wave50_metal4_legality(
        SPEC, TILE, require_resource_evidence=True) == "missing_resource_evidence"
    info = dict(max_total_threads_per_tg=128, thread_execution_width=32, static_tg_bytes=2048)
    assert w.check_pso_reflection(info, launched_threads=128) is None
    assert w.check_pso_reflection(info, launched_threads=128, require_regs=True) == "missing_resource_evidence"


def test_one_library_and_uniform_mpp():
    src = w.WAVE50_COISSUE_MSL
    w.validate_msl_legality(src)
    names = ("EPILOGUE_OP", "HAS_BIAS", "HAS_RESIDUAL", "QUANT_G", "PRE_QUANT_FENCE",
             "STRICT_MATH", "OUT_F32", "RESIDUAL_PRE_FENCE", "SPLIT_TILES", "QUANT_FMT")
    assert src.count("[[function_constant(") == len(names)
    for index, name in enumerate(names):
        assert f"FC_{name} [[function_constant({index})]]" in src
        assert f"is_function_constant_defined(FC_{name})" in src
    assert set(re.findall(r"kernel void (\w+)", src)) == {
        "w50_same_tg_simt_epilogue", "w50_nax_simd_xor_quant", "w50_unfused_gemm",
        "w50_unfused_swiglu_res_norm", "w50_unfused_quant"}
    assert "execution_simdgroups<" not in src
    assert "matmul2d<desc, execution_simdgroup> op" in src
    assert "matmul2d_descriptor(16, 32, 64, false, true, false" in src
    assert "static_assert(sizeof(t) <= 16384)" in src
    assert "static_assert(sizeof(qtile) <= 16384)" in src
    quant = src.split("// BEGIN_SIMD_XOR_QUANT")[1].split("// END_SIMD_XOR_QUANT")[0]
    assert "threadgroup_barrier" not in quant and "threadgroup " not in quant
    assert "simd_xor(amax, ushort(mask))" in quant and "simd_shuffle_xor" in quant
    assert quant.index("f32_to_bf16(v)") < quant.index("fabs(v)")
    assert "div_rn(amax, qmax)" in quant and "div_rn(vals[j], scale)" in quant
    fused = src.split("kernel void w50_nax_simd_xor_quant")[1].split("kernel void")[0]
    assert "simdgroup_barrier" in fused
    assert "qtile[16][128]" in fused and fused.count("gemm_tile(") == 1
    assert "if (G <= 32u)" in fused


@pytest.mark.parametrize("violation,match", [
    ("if (sg < 4) { matmul2d<d, execution_simdgroups<4>> op; }", "G4c"),
    ("execution_simdgroups<4>", "G4c"),
    ("if (sg < 4) { if (x) { foo(); } matmul2d<d, execution_simdgroup> op; }", "G4c"),
    ("if (simdgroup_id == 1) matmul2d<desc, execution_simdgroup> op;", "G4c"),
    ("if (sg < 4) { auto acc = gemm_tile(x, w, p, r, c); }", "G4c"),
    ("static_assert(sizeof(t) <= 16385);", "threadgroup_cap"),
    ("// BEGIN_SIMD_XOR_QUANT\nthreadgroup_barrier(0);\n// END_SIMD_XOR_QUANT", "threadgroup_barrier"),
    ("atomic_fetch_add_explicit(ptr, x, memory_order_relaxed);", "atomic_scatter"),
])
def test_reject_illegal_msl(violation, match):
    with pytest.raises(ValueError, match=match):
        w.validate_msl_legality(w.WAVE50_COISSUE_MSL + violation)


def test_legality_ignores_comments_and_closed_branches():
    w.validate_msl_legality("""/* execution_simdgroups<4> */
        static_assert(sizeof(t) <= 16384);
        if (sg == 0) { f(); } matmul2d<d, execution_simdgroup> op; // atomic_fetch
        // BEGIN_SIMD_XOR_QUANT
        // threadgroup_barrier(0)
        // END_SIMD_XOR_QUANT""")
    with pytest.raises(ValueError, match="threadgroup_cap"):
        w.validate_msl_legality("// static_assert(sizeof(t) <= 16384);")


@pytest.mark.parametrize("g", [8, 16, 32, 64, 128])
@pytest.mark.parametrize("fmt", ["int8", "fp8_e4m3fn"])
def test_quant_complete_groups_ties_and_zero(g, fmt):
    fp8 = fmt == "fp8_e4m3fn"
    spec = replace(QUANT, group_size=g, epilogue_op=4 if fp8 else 3)
    assert w.check_wave50_metal4_legality(spec, TILE, order=OrderPolicy.EXACT) is None
    peak = 448 if fp8 else 127
    x = np.zeros((2, 3*g), np.float32)
    x[0, :6] = ([1.0625, 1.1875, -1.0625, -1.1875, 2**-10, 3*2**-10] if fp8
                else [.5, 1.5, 2.5, -.5, -1.5, -2.5])
    x[0, g-1] = peak
    x[0, -1] = -2*peak
    x[1, g] = peak/4
    codes, scales = w.reference_quant_group(x, group_size=g, fmt=fmt)
    assert codes.dtype == (np.uint8 if fp8 else np.int8) and scales.dtype == np.float32
    np.testing.assert_array_equal(scales, [[1, 0, 2], [0, .25, 0]])
    expected = np.zeros_like(codes)
    expected[0, :6] = [56, 58, 184, 186, 0, 2] if fp8 else [0, 2, 2, 0, -2, -2]
    expected[0, g-1] = expected[1, g] = 126 if fp8 else 127
    expected[0, -1] = 254 if fp8 else -127
    np.testing.assert_array_equal(codes, expected)


@pytest.mark.parametrize("g", w.SUPPORTED_QUANT_GROUPS)
@pytest.mark.parametrize("fmt", w.QUANT_FORMATS)
def test_quant_precision_boundaries(g, fmt):
    x = np.random.default_rng(g).normal(size=(2, 3, 256)).astype("f4")
    rounded = bf16_fence_np(x)
    raw = (rounded.view("u4") >> 16).astype("u2")
    for fence in (True, False):
        codes, scales = w.reference_quant_group(x, group_size=g, fmt=fmt, pre_quant_fence=fence)
        v = rounded if fence else x
        expected = np.max(np.abs(v.reshape(2, 3, -1, g)), axis=-1) / np.float32(127 if fmt == "int8" else 448)
        np.testing.assert_array_equal(scales, expected)
        z = v / np.repeat(expected, g, axis=-1)
        encoded = np.rint(z).astype("i1") if fmt == "int8" else swar_e4m3fn_pack(z)
        np.testing.assert_array_equal(codes, encoded)
        if fence:
            packed = w.reference_quant_group(raw, group_size=g, fmt=fmt, pre_quant_fence=False)
            np.testing.assert_array_equal(codes, packed[0])
            np.testing.assert_array_equal(scales, packed[1])


@pytest.mark.parametrize("op", range(6))
def test_epilogue_fp32_and_bf16(op):
    gate = np.array([[-1000, -2, .123, 5], [0, -1, 2, 3]], np.float32)
    up = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], np.float32)
    bias = np.array([0, .125, .25, .5], np.float32) if op not in (3, 4) else None
    residual = np.full_like(gate, .375) if op in (0, 2, 5) else None
    gamma = np.array([.25, .5, 1, 2], np.float32) if op == 5 else None
    g = gate if bias is None else gate + bias
    if op in (1, 2, 5):
        e = np.exp(-np.abs(g))
        g = (g * np.where(g >= 0, 1 / (1 + e), e / (1 + e))) * up
    for fence in (True, False):
        h = g if residual is None else (bf16_fence_np(g) if fence else g) + residual
        for dtype in ("f32", "bf16"):
            expected = h
            if op == 5:
                inv = 1 / np.sqrt(np.sum(h*h, axis=1, keepdims=True) / 4 + np.float32(1e-6))
                expected = (bf16_fence_np(h) if dtype == "bf16" else h) * inv * gamma
            if dtype == "bf16":
                expected = bf16_fence_np(expected)
            with np.errstate(over="raise"):
                actual = w.reference_same_tg_epilogue(
                    gate, up if op in (1, 2, 5) else None, epilogue_op=op, bias=bias, residual=residual,
                    gamma=gamma, residual_pre_fence=fence, out_dtype=dtype)
            np.testing.assert_array_equal(actual, expected)


def test_epilogue_fast_and_invalid_arguments():
    with pytest.raises(ValueError, match="up"):
        w.reference_same_tg_epilogue([1.0])
    fast = w.reference_same_tg_epilogue([-1000, 0, 1000], [1, 2, 3], strict_math=False, out_dtype="f32")
    np.testing.assert_array_equal(fast, [0, 0, 3000])
    with pytest.raises(ValueError, match="quant_group"):
        w.reference_quant_group(np.ones((2, 12)), group_size=8)


@pytest.mark.parametrize("fp16,phi", [(False, .870), (True, .697)])
def test_coissue_cost(fp16, phi):
    cost = w.estimate_coissue_cost(SPEC, TILE, is_fp16=fp16, eliminated_drains=2,
                                   simt_alu_us=10, unfused_bw_us=3, barrier_stall_us=.25)
    assert cost.overlap == phi and cost.drain_credit_us == 14
    assert cost.exposed_simt_us == pytest.approx((1 - phi)*10)
    assert cost.net_savings_us == pytest.approx(14 + 3 - (1 - phi)*10 - .25)


def test_package_a_duck_typed_nodes(monkeypatch):
    def node(op, args=(), **attrs):
        return SimpleNamespace(op=SimpleNamespace(value=op), args=args, **attrs)

    pro = SimpleNamespace(nodes=(node("gather", coord="row", top_k=4),))
    quant = node("warp_quant", (0,), dtype="fp8_e4m3fn", group_size=64, pre_quant_fence=True)
    epi = SimpleNamespace(nodes=(node("acc", coord="col"), quant))
    spec = w.spec_from_functor(pro, epi, m=16, n=256, k=128)
    assert spec.quant_format == "fp8_e4m3fn" and spec.group_size == 64 and spec.pre_quant_fence
    assert spec.prologue[0].coord == "row" and spec.epilogue[0].coord == "col"
    assert spec.epilogue[1].args == (0,) and spec.epilogue[1].dtype == "fp8_e4m3fn"
    assert spec.top_k == 4 and (spec.m, spec.n, spec.k) == (16, 256, 128)
    assert w.check_wave50_metal4_legality(spec, TILE) is None
    epi = SimpleNamespace(nodes=(node("bias"), node("dual_swiglu", (1, 0)), node("residual", (0,)),
                                 node("rmsnorm", (0,), dtype="fp32"), node("scatter", (0,),
                                 scatter_mode="atomic_f32_twopass")))
    spec = w.spec_from_functor(pro, epi)
    assert spec.has_bias and spec.has_residual and spec.epilogue_op == 5 and spec.out_dtype == "f32"
    assert spec.epilogue[1].args == (1, 0)
    assert w.check_wave50_metal4_legality(spec, TILE) == "atomic_scatter_forbidden"
    name = "selkie.lower.contraction_functor"
    monkeypatch.setitem(sys.modules, name, None)
    assert w.load_contraction_functor() is None
    monkeypatch.setitem(sys.modules, name, epi)
    assert w.load_contraction_functor() is epi
    # Negative regression test: reject composed SwiGLU/RMS/bias/residual + quant instead of dropping ops.
    for composed_op in ("dual_swiglu", "rmsnorm", "bias", "residual_add", "linear_comb"):
        composed = SimpleNamespace(nodes=(node(composed_op), quant))
        with pytest.raises(ValueError, match="unsupported_composed_epilogue"):
            w.spec_from_functor(pro, composed, m=16, n=256, k=128)
    bad_spec = replace(QUANT, epilogue=(w._FunctorNode("dual_swiglu", (), "mn", "f32"),))
    with pytest.raises(ValueError, match="unsupported_composed_epilogue"):
        w.build_wave50_program_spec(bad_spec, TILE)


@pytest.mark.parametrize("op", range(6))
@pytest.mark.parametrize("unfused", [False, True])
def test_runner_plan_bindings_and_grids(op, unfused):
    spec = dict(M=65, N=384, K=97, split_tiles=2, epilogue_op=op, group_size=128)
    kernels, plans, ids = w.build_wave50_program_spec(spec, unfused=unfused)
    assert len({kernel["source"] for kernel in kernels.values()}) == 1
    plan = plans["wave50", 1]
    slots = plan["slots"]
    assert slots[plan["rcb_slot"]]["nbytes"] == 256
    assert set(plan["wipe_slots"]) == set(ids.values())
    assert struct.unpack_from("<4I", plan["params_bytes"]) == (65, 384, 97, 3 if op == 5 else 2)
    epochs = plan["epochs"]
    assert plan["segments"] == [dict(kind="direct", start_epoch=0, end_epoch=len(epochs))]
    for j, epoch in enumerate(epochs):
        assert epoch["pre_barrier"] == (2 if j else 0)
        launch, = epoch["ops"]
        kernel = kernels[launch["kernel_id"]]
        assert kernel["threads"] == launch["threads"] == (128, 1, 1)
        assert not launch["uses_rcb"]
        assert "function_constant" not in kernel["source"]
        signature = kernel["source"].split(f"kernel void {kernel['name']}(")[1].split(") {")[0]
        args = launch["bindings"]
        assert [a["arg_index"] for a in args] == [int(s) for s in re.findall(r"buffer\((\d+)\)", signature)]
        assert args[-1]["slot_id"] == ids["params"]
        if j < len(epochs)-1:
            assert launch["kernel_id"] == "w50_unfused_gemm"
            assert "#define W50_RUNNER" in kernel["source"]
            assert "constant bool gemm_f32 = true;" in kernel["source"]
            assert launch["grid"] == (3, 5, 1)
    if op in (3, 4):
        assert slots[ids["scales"]]["nbytes"] == 65*3*4
        assert slots[plan["out_slot"]]["nbytes"] == 65*384
        assert launch["grid"] == ((3, 17, 1) if unfused else (3, 5, 1))
    else:
        assert slots[plan["out_slot"]]["nbytes"] == 65*384*2
        assert launch["grid"] == ((1 if op == 5 or unfused else 2), 5, 1)
    assert len(epochs) == (1 if not unfused else 2 if op in (0, 3, 4) else 3)


def test_engine_opt_in_preserves_default_cache():
    weights = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=2048), buffers={})
    ext = SimpleNamespace(device_info=lambda: {"supports_apple10": True})
    default = HFQ4Metal4Engine(weights, ext=ext)
    assert default.wave50_coissue is False
    with pytest.raises(ValueError, match="wave50_coissue"):
        default.build_wave50_coissue_plan(QUANT, TILE)
    enabled = HFQ4Metal4Engine(weights, ext=ext, wave50_coissue=True)
    assert enabled.wave50_coissue is True
    kernels, _, _ = enabled.build_wave50_coissue_plan(QUANT, TILE)
    assert set(kernels) == {"w50_nax_simd_xor_quant"}
    assert enabled._programs == default._programs == {}


def test_no_framework_imports():
    script = """
import sys
class Block:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'mlx'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
from selkie.backends.metal4.hf_q4_engine import HFQ4Metal4Engine
assert 'selkie.backends.metal4.wave50_coissue' not in sys.modules
from selkie.backends.metal4 import wave50_coissue as w
assert 'selkie.lower.contraction_functor' not in sys.modules
w.reference_quant_group([0]*128, group_size=128)
w.build_wave50_program_spec(w.Wave50CoissueSpec())
"""
    subprocess.run([sys.executable, "-B", "-c", script], check=True)


@pytest.mark.parametrize("fail", [False, True])
def test_compiler_artifacts_and_diagnostics(tmp_path, monkeypatch, fail):
    commands = []

    def run(cmd, **kwargs):
        commands.append(cmd)
        assert cmd[:3] == ["xcrun", "-sdk", "macosx"]
        if fail:
            return subprocess.CompletedProcess(cmd, 1, "", "metal compile error")
        Path(cmd[-1]).write_bytes(cmd[3].encode())
        return subprocess.CompletedProcess(cmd, 0, "", "warning\n")

    monkeypatch.setattr(w.subprocess, "run", run)
    result = w.compile_wave50_metallib(tmp_path, metal_std="4.1")
    assert Path(result["out_dir"]).stat().st_mode & 0o777 == 0o700
    assert "-std=metal4.1" in commands[0]
    if fail:
        assert len(commands) == 1 and result["returncode"] == 1
        assert result["diagnostics"] == "metal compile error" and result["sha256"] is None
    else:
        assert [cmd[3] for cmd in commands] == ["metal", "metallib"]
        assert result["returncode"] == 0 and result["diagnostics"] == "warning\n"*2
        assert result["air_bytes"] == 5 and result["metallib_bytes"] == 8
        assert result["sha256"] == sha256(b"metallib").hexdigest()


def test_live_wave50_metallib(tmp_path):
    if sys.platform != "darwin" or not shutil.which("xcrun"):
        pytest.skip("requires macOS and the Metal 4 compiler")
    sdk = subprocess.run(["xcrun", "-sdk", "macosx", "--show-sdk-version"], capture_output=True, text=True)
    if sdk.returncode or int(sdk.stdout.split(".")[0]) < 26:
        pytest.skip("requires a Metal 4 SDK")
    if subprocess.run(["xcrun", "-sdk", "macosx", "metal", "--version"], capture_output=True).returncode:
        pytest.skip("Metal toolchain unavailable")
    result = w.compile_wave50_metallib(tmp_path)
    assert result["returncode"] == 0, result["diagnostics"]
    assert result["air_bytes"] > 0 and result["metallib_bytes"] > 0
    assert result["sha256"] == sha256(Path(result["metallib"]).read_bytes()).hexdigest()


@pytest.mark.parametrize("op,g", [(3, 8), (4, 128), (5, 32)])
def test_live_apple10_runner_parity(op, g):
    from selkie.backends.metal4 import build_ext

    if not build_ext.metal4_ext_available():
        pytest.skip("requires a Metal 4 device")
    ext = build_ext.load_metal4_ext()
    if not ext.device_info().get("supports_apple10"):
        pytest.skip("requires Apple10")
    m, n, k = 17, 256, 128
    spec = w.Wave50CoissueSpec(m, n, k, epilogue_op=op, group_size=g, has_bias=op == 5,
                               has_residual=op == 5, out_dtype="f32", split_tiles=2)
    rng = np.random.default_rng(50)

    def matrix(*shape):
        return rng.integers(-8, 9, shape).astype("f4") / 16

    def bf16(a):
        return (a.view("u4") >> 16).astype("<u2").tobytes()

    x, gate, up = matrix(m, k), matrix(n, k), matrix(n, k)
    bias, residual, gamma = matrix(n), matrix(m, n), matrix(n)
    inputs = dict(x=bf16(x), w_gate=bf16(gate), w_up=bf16(up), bias=bias.tobytes(),
                  residual=bf16(residual), gamma=bf16(gamma))
    rcb = struct.pack("<3Q10I8i8i128x", 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0,
                      *([-1] * 8), *([-2] * 8))
    for unfused in (False, True):
        kernels, plans, ids = w.build_wave50_program_spec(spec, unfused=unfused)
        program = ext.compile_program(kernels, plans, mode="direct_m4")
        for info in ext.program_pipeline_info(program).values():
            assert w.check_pso_reflection(info, launched_threads=128) is None
        inputs["params"] = plans["wave50", 1]["params_bytes"]
        bindings = {i: ("owned", "shared", inputs.get(name)) for name, i in ids.items()}
        handle = ext.open_episode(program, bindings)
        try:
            ext.submit(handle, 1, rcb, sync=True, plan_kind="wave50")
            data = ext.read_output(handle)
            if op == 5:
                expected = w.reference_same_tg_epilogue(
                    x @ gate.T, x @ up.T, epilogue_op=op, bias=bias, residual=residual,
                    gamma=gamma, out_dtype="f32")
                np.testing.assert_allclose(np.frombuffer(data, "f4").reshape(m, n), expected,
                                           rtol=2e-5, atol=2e-6)
            else:
                q, scales = w.reference_quant_group(x @ gate.T, group_size=g, fmt=spec.quant_format)
                np.testing.assert_array_equal(np.frombuffer(data, q.dtype).reshape(q.shape), q)
                raw = ext.read_slot_range(handle, ids["scales"], 0, scales.nbytes)
                np.testing.assert_array_equal(np.frombuffer(raw, "f4").reshape(scales.shape), scales)
        finally:
            assert ext.close_episode(handle)["wipe_verified"]
