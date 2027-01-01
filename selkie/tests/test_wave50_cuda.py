"""CPU contracts and optional device certification for the Wave 50 CUDA kernels."""
import ast
from contextlib import ExitStack, closing
import ctypes as ct
from dataclasses import FrozenInstanceError, asdict, replace
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from selkie.backends.cuda_cute import pure_serve_engine as serve, pure_wave50 as wave
from selkie.contracts import OrderPolicy
from selkie.lower import contraction_ir as ir, contraction_schedule as cs
from selkie.tests.test_cuda_serve_pass2 import BatchDriver


def test_no_accelerator_imports():
    for module in (serve, wave):
        for node in ast.walk(ast.parse(Path(module.__file__).read_text())):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            else:
                continue
            assert not any(set(name.split(".")) & {"torch", "mlx", "cublas"} for name in names)
    subprocess.run([sys.executable, "-B", "-c", """
import sys
from selkie.backends.cuda_cute import pure_serve_engine
assert 'selkie.backends.cuda_cute.pure_wave50' not in sys.modules
from selkie.backends.cuda_cute import pure_wave50
assert not {'mlx', 'torch', 'cublas', 'selkie.lower.contraction_functor'} & set(sys.modules)
"""], check=True)


def test_params():
    params = wave.FunctorParams(2**62 + 9, 7, 11, .5, .125)
    assert ct.sizeof(wave.FunctorParamsC) == 32
    assert [getattr(wave.FunctorParamsC, field).offset for field in asdict(params)] == [0, 8, 16, 24, 28]
    assert params.pack() == struct.pack("=QQQff", *asdict(params).values())
    with pytest.raises(FrozenInstanceError):
        params.alpha = 3.


def _report(**changes):
    return replace(wave.Wave50ResourceReport(
        "tc_pair_128x64", 256, 40960, 0, 400, 0, 125, 2, 16, 100/3, 0, 0, 0, 0,
        True, True, 40960), **changes)


def _spec():
    layout = ir.CodecPackLayout("fp16")
    return ir.ContractionSpec(16, 64, 64, layout, lhs_dtype="fp16", rhs_up_layout=layout,
                              epilogue=ir.EpilogueSpec("dual_swiglu", "fp16"))


def test_lazy_package_and_registrations():
    name = "selkie.lower.contraction_functor"
    pkg = wave.try_load_contraction_functor()
    assert pkg.__name__ == name
    spec = _spec()
    with patch.dict(sys.modules, {name: None}):
        assert wave.try_load_contraction_functor() is None
        reg, = wave.build_wave50_registrations(spec, arch="sm_89", resources=[_report()])
    assert isinstance(reg, cs.RegisteredImplementation)
    assert reg.target_name == "l4_sm89" and reg.spec_digest == spec.digest()
    assert reg.candidate.compiler_report == cs.CompilerResourceReport(125, 0, 40960)
    assert not reg.candidate.strict_ulp_safe
    for report in (_report(num_regs=129), _report(spill_bytes=8), _report(local_size_bytes=4),
                   _report(symbol="tc_plain_128x64"), _report(active_blocks_per_sm=1)):
        assert not wave.build_wave50_registrations(spec, arch="sm_89", resources=[report])
    acc = pkg.FunctorNode("INPUT", (), "MN", "f32", role="acc")
    dag = pkg.EpilogueDAG((acc, replace(acc, role="up"), pkg.FunctorNode("DUAL_SWIGLU", (1, 0), "MN", "f32")))
    spec = replace(spec, epilogue_digest=pkg.functor_digest(dag))
    args = dict(arch="sm_89", resources={"pair": _report()}, dag=dag)
    with pytest.raises(ValueError, match="digest"):
        wave.build_wave50_registrations(spec, dag_digest="b"*64, **args)
    reg, = wave.build_wave50_registrations(spec, dag_digest=dag.digest(), **args)
    assert reg.candidate.atom_digest == dag.digest()


def test_pair_gates():
    def l4(bm=128, bn=64, dyn=40960, regs=128, blocks=2):
        return wave.check_pair_tile_admissible(bm, bn, arch="sm_89", dyn_smem_bytes=dyn,
                                                num_regs=regs, active_blocks_per_sm=blocks)

    assert l4() == (True, "")
    assert l4(64, 128) == (False, "wide_64x128_cliff")
    assert l4(dyn=50688)[0] and l4(dyn=51200) == (False, "exceeds_half_pool_smem")
    assert l4(regs=129) == (False, "regs_exceed_128")
    assert l4(blocks=1) == (False, "below_2_ctas_per_sm")
    assert [wave.align32(i) for i in (0, 1, 32, 33)] == [0, 32, 32, 64]
    for arch in ("sm_103", "sm_103a"):
        for bn, cols, ok in ((64, 128, True), (256, 512, True), (288, 0, False), (64, 513, False)):
            assert wave.check_pair_tile_admissible(
                128, bn, arch=arch, dyn_smem_bytes=73728, tmem_cols=cols)[0] is ok


def test_quant_and_full_k():
    for g in (8, 16, 32, 64, 128):
        assert wave.check_warp_quant_admissible(128, 128+g, g)[0]
    for args in ((128, 4096, 24), (128, 100, 128), (64, 4096, 8), (128, 0, 16)):
        assert not wave.check_warp_quant_admissible(*args)[0]
    for n, splits, free, ok in ((128, 1, 1024, True), (129, 1, 1024, False),
                                (128, 2, 1024, False), (128, 1, 1023, False)):
        assert wave.check_full_k_reduce_admissible(n, 128, splits, 16, 32, 2, free)[0] is ok


def test_affine():
    assert wave.select_scale_affine_mode(64, predicted_gain_us=.1) == "rf_pass"
    for m, consumers, gain in ((128, 1, 1), (65, 1, 1), (16, 2, 1), (1, 1, 0), (64, 1, -.1)):
        assert wave.select_scale_affine_mode(
            m, fanout=consumers, predicted_gain_us=gain) == "hoisted_rms_apply"


@pytest.mark.parametrize("arch", ["sm_89", "sm_90", "sm_90a", "sm_103", "sm_103a",
                                   "sm_100", "apple10", "tpu_v6e", "tpu_v6e_1"])
def test_scatter(arch):
    def mode(t=16, k=8, **kwargs):
        opts = dict(arch=arch, l2_bytes=wave.L4_L2_BYTES, order=OrderPolicy.BOUNDED,
                    approx_firewall=False)
        return wave.select_moe_scatter_mode(t, 2048, k, **(opts | kwargs))

    exact = "exclusive_gather"
    for kw in (dict(order="ORDERED"), dict(order="EXACT"), dict(approx_firewall=True),
               dict(l2_bytes=0), dict(t=8192)):
        assert mode(**kw) == exact
    if not arch.startswith("sm"):
        assert mode() == exact
    else:
        assert mode(out_dtype="fp16") == "atomic_f32_twopass"
        assert mode(k=3, out_dtype="fp16") == exact
        assert mode() == (exact if arch in ("sm_89", "sm_100") else "atomic_bf162")
        assert mode(t=4096) == (exact if arch in ("sm_89", "sm_100") else "atomic_bf162")


@pytest.mark.parametrize("native", [False, True])
def test_source(native):
    src, meta = wave.build_cuda_source(arch="sm_103a" if native else "sm_89",
                                       include_sm103_tcgen05=native)
    assert "#include" not in src and "__expf" not in src and "expf(-fabsf(g))" in src
    for insn in ("div.rn.f32", "cp.async.cg.shared.global", "ldmatrix.sync.aligned.m8n8.x4.shared.b16",
                 "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"):
        assert insn in src
    assert set(re.findall(r'extern "C" __global__ __launch_bounds__\([^)]+\) void (\w+)', src)) == set(meta)
    assert meta["tc_pair_128x64"] == wave.KernelMeta(256, 40960, 0, "pair")
    assert "tc_pair_64x128" not in src
    assert {"tc_plain_128x64", "tc_plain_64x128", "tc_plain_16x128", "tc_res_64x128",
            "tc_res_128x64", "tc_rf_affine_16x128", "tc_rf_affine_64x128", "rmsnorm_full_fp16",
            "rmsnorm_rstd_only", "rms_apply_fp16", "tc_plain_4x1_64x128", "quant_tile_standalone",
            "tc_int8_smem2x2_g128_64x128", "moe_down_atomic_f32_64x128", "moe_token_gather_combine",
            "moe_down_write_disp_64x128", "moe_down_token_combine_t2",
            *(f"{op}_{dtype}" for op in ("swiglu_elem", "residual_add", "cast_f32_to")
              for dtype in ("fp16", "bf16"))} <= meta.keys()
    quant = src.split("DEV float quad_max")[1].split("// Stage 1 control")[0]
    assert "__syncthreads()" not in quant and "__shared__" not in quant
    assert "Tile<64,128,128,1>" in quant and "mate16 << 16" in quant
    for mask in (1, 2):
        assert f"__shfl_xor_sync(0xffffffffu, mx, {mask})" in quant
    for codec in ("fp8", "int8"):
        for group in ("g8", "g16", "g32", "g64", "g128", "e8m0_g128"):
            assert meta[f"tc_wq_{codec}_{group}_64x128"].threads == 128
    assert ("bf16x2" in src) == native
    assert ("tcgen05." in src) == native
    if native:
        for insn in ("tcgen05.alloc.", "tcgen05.mma.", "tcgen05.ld.sync.aligned.32x32b.x16.b32",
                     "tcgen05.ld.sync.aligned.32x32b.x8.b32", "tcgen05.wait::ld", "tcgen05.dealloc.",
                     "red.relaxed.gpu.global.add.noftz.bf16x2", "columns <= 512", "dest+h*WIDTH"):
            assert insn in src
        assert src.index("tok < 0 || tok >= T") < src.index("router_w[row]")
        assert "moe_down_atomic_bf162_64x128" in meta
        for width in (64, 128):
            for p, op in enumerate(("plain", "pair"), 1):
                info = meta[f"tc103_{op}_128x{width}"]
                assert info.tmem_cols == p*width <= 512
                assert info.dynamic_smem_bytes == 192*(128+p*width)


def test_e4m3fn():
    codes = np.arange(256, dtype=np.uint8)
    values = wave.e4m3fn_to_f32(codes)
    np.testing.assert_equal(values, ir.decode_e4m3(codes))
    codes[255] = 127
    np.testing.assert_array_equal(wave.f32_to_e4m3fn_rne(values), codes)
    assert np.signbit(values[128]) and not np.signbit(values[0])
    x = wave._codec_inputs()
    # Scalar RNE algorithm used in CUDA, checked independently of searchsorted.
    def encode(v):
        if np.isnan(v):
            return 127
        sign = int(np.signbit(v))*128
        a = min(abs(float(v)), 448.)
        if a < 2**-6:
            return sign | round(a*512)
        bits = int(np.float32(a).view(np.uint32)) - (120 << 23)
        return sign | ((bits + 0x7ffff + ((bits >> 20) & 1)) >> 20)

    np.testing.assert_array_equal(wave.f32_to_e4m3fn_rne(x), [encode(v) for v in x])
    np.testing.assert_array_equal(wave.f32_to_e4m3fn_rne(
        [0., -0., 2**-10, 3*2**-10, 448., -448., 1000., -1000., np.nan]),
        [0, 128, 0, 2, 126, 254, 126, 254, 127])


def test_e8m0_and_int8():
    codes = np.arange(256, dtype=np.uint8)
    value = wave.e8m0_to_f32(codes)
    assert np.isnan(value[-1]) and value[0] == 2**-127
    np.testing.assert_array_equal(wave.f32_to_e8m0_ceil(value), codes)
    above = np.nextafter(value[:-2], np.float32(np.inf))
    np.testing.assert_array_equal(wave.f32_to_e8m0_ceil(above), codes[1:-1])
    np.testing.assert_array_equal(wave.f32_to_e8m0_ceil([-1., 0., .5, 1., 1.01, 3., np.inf]),
                                  [0, 0, 126, 127, 128, 129, 254])
    v = [-500., -5., -3., -1., 1., 3., 5., 500.]
    np.testing.assert_array_equal(wave.int8_quant_rne(v, 2), [-127, -2, -2, 0, 0, 2, 2, 127])
    assert not wave.int8_quant_rne(v, 0).any()


@pytest.mark.parametrize("group", wave.QUANT_GROUP_SIZES)
def test_quad_ownership_and_quant(group):
    visits = np.zeros((64, 128), np.int32)
    for warp in range(4):
        for lane in range(0, 32, 2):
            for t in range(2):
                row = warp*16 + lane//4 + t*8
                for j in range(16):
                    col = j*8 + 2*(lane%4)
                    assert col//group == (col+3)//group
                    visits[row, col:col+4] += 1
    assert (visits == 1).all()
    for fp8 in (False, True):
        for e8 in (False, True):
            y = np.zeros((2, 128), np.float16)
            y[1, ::group] = -1
            q, s = wave._quant_ref(y, group, fp8, e8)
            assert not q[0].any() and not s[:128//group].any()
            if not e8:
                assert (q[1, ::group] == (254 if fp8 else 129)).all()


def test_strict_silu():
    spec = _spec()
    schedule = ir.ContractionSchedule("REG_VEC", 4, 64, 32, 1, 1)
    rng = np.random.default_rng(5)
    x = np.eye(16, 64, dtype=np.float32)
    w, up = rng.standard_normal((2, 64, 64)).astype(np.float32)
    w[:3, 0] = -1000, 0, 1000
    ref, _ = ir.reference_contract(spec, x, w, schedule=schedule, w_up=up)
    np.testing.assert_array_equal(wave.strict_silu_mul(w.T[:16], up.T[:16]), ref)


def test_spill_evidence_and_gates():
    log = """
ptxas info : Function properties for one
ptxas      .  0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info : Function properties for missing
ptxas info : Function properties for two
    24 bytes stack frame, 16 bytes spill stores, 8 bytes spill loads
"""
    assert wave.parse_spills(log) == {"one": (0, 0), "two": (16, 8)}
    assert (wave.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, wave.CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES,
            wave.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, wave.CU_FUNC_ATTRIBUTE_NUM_REGS,
            wave.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) == (1, 2, 3, 4, 8)
    reports = {name: asdict(_report(symbol=name)) for name in
               ("tc_res_64x128", "tc_plain_64x128", "tc_pair_128x64")}
    receipt = dict(arch="sm_89", resources=reports, gate_summary={})
    wave._resource_gates(receipt)
    assert all(receipt["gate_summary"].values())
    reports["tc_pair_128x64"].update(spill_bytes=None, spill_gate_pass=False)
    wave._resource_gates(receipt)
    assert not receipt["all_spill_zero"] and receipt["all_local_zero"]


def test_stats():
    assert wave.abba_orders(8) == ("ABBA", "BAAB", "ABBA", "BAAB")
    a, b = [10, 60, 20, 60, 20], [5, 30, 5, 20, 10]
    stats = wave.paired_stats(a, b)
    assert stats == wave.paired_stats(a, b)
    assert stats["paired_median_speedup"] == 2
    assert stats["bootstrap_80_ci"][0] <= 2 <= stats["bootstrap_80_ci"][1]
    np.testing.assert_allclose(stats["empirical_p10_p90"], [2, 3.6])
    assert stats["baseline"]["min_us"] == 10 and stats["fused"]["p95_us"] == 28
    with pytest.raises(ValueError):
        wave.paired_stats([1], [0])


def test_receipt_precedes_failure():
    with patch.object(wave, "_Cuda", side_effect=AssertionError("compile")), \
            patch.object(Path, "write_text") as write:
        with pytest.raises(AssertionError, match="compile"):
            wave.run_live_cert("unused", pairs=1, warmups=1)
    data = json.loads(write.call_args.args[0])
    assert data["warmups"] == 10 and data["pairs"] == 20
    assert "compile" in data["error"] and not data["all_parity_pass"]


def test_live_launch_contracts_without_device():
    """Dry run both harnesses against the generated C signatures and buffer sizes."""
    src, meta = wave.build_cuda_source(arch="sm_103a", include_sm103_tcgen05=True)
    signatures = dict(re.findall(r"void (\w+)\(([^)]+)\) \{", src))
    called = set()

    class DryRun:
        native = True
        bf162_atomic = True
        dev = {"l2_cache_bytes": wave.L4_L2_BYTES}

        def alloc(self, stack, size):
            return size

        def upload(self, stack, a):
            return a.nbytes

        def read(self, ptr, shape, dtype=np.float16):
            a = np.zeros(shape, dtype)
            assert a.nbytes <= ptr
            return a

        def poison(self, ptr, size):
            assert size <= ptr

        def zero(self, ptr, size):
            assert size <= ptr and not size % 4
            return lambda: None

        def call(self, name, grid, *args):
            called.add(name)
            assert len(signatures[name].split(",")) == len(args), name
            return lambda: None

        def elapsed_us(self, ops, flush):
            return 1.

    gpu = DryRun()
    wave._parity(gpu, [])
    assert called == meta.keys()
    receipt = dict(benchmarks=[], resources={name: {"num_regs": 128} for name in meta})
    wave._benchmarks(gpu, receipt, 10, 20, True)
    assert receipt["eviction_bytes"] >= 2*wave.L4_L2_BYTES
    rows = receipt["benchmarks"]
    assert {r["cache"] for r in rows} == {"warm", "flushed"}
    assert all(len(r["fused"]["samples_us"]) == 20 for r in rows)
    assert all(r["zero_bytes"] == r["v_out_bytes"] for r in rows
               if r.get("mode", "").startswith("atomic"))


def test_moe_padded_layout():
    tokens, slots, expert, blocks = wave._moe_layout(67, 4, 4, padded=True)
    assert slots[-1, -1] == tokens[0] == -1
    for e, start, end in blocks.T:
        assert 0 < end-start <= 64 and (expert[start:end] == e).all()
    scatter_pairs = {(int(tok), int(m)) for m, tok in enumerate(tokens) if tok >= 0}
    gather_pairs = {
        (t, int(idx))
        for t, row in enumerate(slots)
        for idx in row
        if idx >= 0 and tokens[idx] == t
    }
    assert scatter_pairs == gather_pairs
    for t, row in enumerate(slots):
        for j, idx in enumerate(row):
            if idx > 0:
                assert tokens[idx] == t and expert[idx] == (t+j) % 4


def test_review_fixes_odd_n_and_nonfinite_quant():
    assert wave.select_moe_scatter_mode(
        16, 129, 8, arch="sm_103a", l2_bytes=48 << 20, order="BOUNDED",
        approx_firewall=False, out_dtype="bf16") == "exclusive_gather"
    assert wave.select_moe_scatter_mode(
        16, 128, 8, arch="sm_89", l2_bytes=48 << 20, order="BOUNDED",
        approx_firewall=False, out_dtype="bf16") == "exclusive_gather"
    assert wave.select_moe_scatter_mode(
        16, 128, 8, arch="sm_89", l2_bytes=48 << 20, order="BOUNDED",
        approx_firewall=False, out_dtype="fp16") == "atomic_f32_twopass"
    with np.errstate(invalid="raise"):
        assert int(wave.int8_quant_rne(np.float32(np.inf), np.float32(np.inf))) == 0


def test_episode_opt_in():
    from selkie.backends.cuda_cute import serve_adapter
    from selkie.tests.test_wave48_cuda_decode import _config

    cfg = serve_adapter._layout(_config())
    weights = dict.fromkeys(cfg.shapes, 1024) | {"freq": 2048}
    launches = []
    with ExitStack() as owner:
        driver = BatchDriver(owner)
        driver.sm_count, driver.kernel_profile = 58, "p48_l4"
        for opts in ({}, {"wave50_fusion": True}):
            driver.launch = Mock()
            with closing(serve.BatchEpisode(driver, cfg, weights, 2, 1, 37, 2,
                                             awq_mode="h2_w", **opts)) as ep:
                assert ep.wave50_fusion is bool(opts)
                if opts:
                    assert ep.wave50_plan.config.batch_size == 2 and not ep.wave50_plan.symbols
                else:
                    assert ep.wave50_plan is None
                ep._record()
                launches.append([(c.args[:3], c.args[-1]) for c in driver.launch.call_args_list])
    assert launches[0] == launches[1] and launches[0]


def test_verified_dense_dispatch():
    cfg = SimpleNamespace(width=256, ffn=384, group_size=0, moe_experts=0)
    report = _report()
    driver = SimpleNamespace(compute_major=8, compute_minor=9, launch_grid=Mock(),
                             functions={report.symbol: 1})
    config = wave.build_episode_plan(driver, cfg, 16).config
    driver.wave50_verified = {config: {report.symbol: report}}
    plan = wave.build_episode_plan(driver, cfg, 16)
    weights = {"gate_proj.weight": 1, "up_proj.weight": 2}
    args = driver, weights, "gate_up_swiglu", "", ("gate", "up"), 3, 4
    assert not plan.try_project(*args, 1, 384, 256)
    assert plan.try_project(*args, 16, 384, 256)
    driver.launch_grid.assert_called_once_with(report.symbol, (6, 1), (256,), (3, 1, 2, 4),
                                               (16, 384, 256), 40960)
    weights["gate_proj.bias"] = 5
    assert not plan.try_project(*args, 16, 384, 256)


def test_live_cert(tmp_path):
    try:
        lib = ct.CDLL("libcuda.so.1")
    except OSError:
        pytest.skip("CUDA driver unavailable")
    count = ct.c_int()
    if lib.cuInit(0) or lib.cuDeviceGetCount(ct.byref(count)) or not count.value:
        pytest.skip("no CUDA device")
    path = tmp_path/"wave50.json"
    wave.run_live_cert(path, quick=True)
    receipt = json.loads(path.read_text())
    assert all(receipt["gate_summary"].values())
    assert {r["cache"] for r in receipt["benchmarks"]} == {"warm", "flushed"}
