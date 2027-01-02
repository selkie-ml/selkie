"""CUDA kink regressions using production plans, captured launch arguments and host MMA emulation."""
from contextlib import ExitStack, closing, contextmanager
import ctypes as ct
from dataclasses import replace
from itertools import count
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from selkie.backends.cuda_cute import bench_pure_serve as bench, pure_decode, pure_moe as moe
from selkie.backends.cuda_cute import pure_serve_engine as native, pure_wave48 as wave
from selkie.lower.batch_regime_solver import sm103a_mig_caps, sm89_caps
from selkie.tests.test_cuda_serve_pass2 import BatchDriver, _HOST_SHIM
from selkie.tests.test_cuda_serve_pass3 import _MMA_HOST
from selkie.tests.test_cuda_serve_pass4 import _compile, _LAUNCH
from selkie.tests.test_cuda_serve_pass5 import host as expert_host
from selkie.tests.test_wave48_cuda_decode import _epilogue, _matrix, _ptrs
from selkie.tests.test_wave68_tcgen05_w4a16 import _model
from selkie.tests.test_zero_pytorch_serve import _blocked


MIG, L4 = (10, 3, 18), (8, 9, 58)


def _device(device):
    major, minor, sms = device
    return SimpleNamespace(compute_major=major, compute_minor=minor, sm_count=sms)


def test_backend_caps():
    for device, expected in ((MIG, sm103a_mig_caps()), (L4, sm89_caps())):
        d = _device(device)
        d.device_telemetry = Mock(side_effect=AssertionError)
        assert wave.cuda_backend_caps(d) == expected
    assert wave.cuda_backend_caps(SimpleNamespace()) == sm89_caps()
    d = _device((10, 0, 72))
    d.device_telemetry = lambda: {"theoretical_dram_gbs": 2123.5}
    assert wave.cuda_backend_caps(d) == replace(sm103a_mig_caps(), cores=72, hbm_gbs=2123.5)
    for sms, bw in ((-2, -1), (0, float("nan")), (True, float("inf")), (4.5, None)):
        d = _device((9, 0, sms))
        d.device_telemetry = lambda: {"theoretical_dram_gbs": bw}
        assert wave.cuda_backend_caps(d) == sm89_caps()


@pytest.mark.parametrize("device", [MIG, L4])
def test_projection_abi_and_attention_are_independent(device):
    d = _device(device)
    cfg, _ = _model()
    assert wave.device_profile(d) == wave.DEVICES[device]
    assert wave.eligible_gqa_db(cfg)
    abi = dict(bf16=False, pair_packed=True)
    sparse, _ = _model(moe=True)
    for fmt in ("compressed_tensors", "gptq"):
        for c in (replace(sparse, quant_format=fmt, ffn=1), replace(cfg, quant_format=fmt, kv_heads=4)):
            assert wave.eligible_tmma_abi(c, **abi)
            assert not wave.eligible_gqa_db(c)
            assert wave.eligible_profile(d, c, **abi) == wave.DEVICES[device]
    assert not wave.eligible_gqa_db(replace(sparse, kv_heads=8))
    for changes in (dict(group_size=64), dict(width=4095), dict(ffn=12287),
                    dict(head_dim=64), dict(quant_format="unknown")):
        assert wave.eligible_profile(d, replace(cfg, **changes), **abi) is None
    assert wave.eligible_profile(d, cfg, bf16=True, pair_packed=True) is None
    assert wave.eligible_profile(d, cfg, bf16=False, pair_packed=False) is None
    d.sm_count += 1
    assert wave.device_profile(d) is None and wave.eligible_profile(d, cfg, **abi) is None


@pytest.mark.parametrize("kind,n,k,kv,sk,blocks", [
    ("residual", 2048, 4096, 0, 2, 64),
    ("qkv", 4096, 2048, 512, 1, 80),
    ("gate_up_swiglu", 12288, 4096, 0, 1, 192),
    ("qkv", 4096, 4096, 1024, 1, 96),
    ("residual", 4096, 4096, 0, 2, 128),
    ("residual", 4096, 12288, 0, 4, 256),
])
def test_mig_split_k(kind, n, k, kv, sk, blocks):
    plan = wave.solve_dispatch("p48_mig", 4, kind, n, k, kv, {4: 8})
    assert (plan.split_k, plan.attn_splits) == (sk, 8)
    expected_name = f"tmma_{kind}_b4" if sk == 4 else f"tmma_{kind}_b4_sk{sk}"
    assert plan.name == expected_name
    assert plan.grid(n, kv) == (blocks, 128)
    expected_red = None if sk == 1 else (f"tmma_splitk_reduce_{kind}_b4" if sk == 4 else f"tmma_splitk_reduce_{kind}_b4_sk{sk}")
    assert plan.reduction == expected_red
    assert plan.partial_bytes(n, kv) == (4*4*sk*n if sk > 1 else 0)


@pytest.mark.parametrize("profile", ["p48_mig", "p48_l4"])
def test_split_k_specializations(profile):
    names = wave.kernel_names(profile)
    assert len(names) == len(set(names))
    assert set(names) <= set(pure_decode.kernel_names(profile))
    for kind in wave.EPILOGUES:
        for sk in (1, 2, 4):
            p = wave.dispatch(profile, 4, kind, split_k=sk)
            suffix = "" if sk == 4 else f"_sk{sk}"
            assert p.name == f"tmma_{kind}_b4{suffix}" and p.name in names
            if sk > 1:
                assert p.reduction == f"tmma_splitk_reduce_{kind}_b4{suffix}" and p.reduction in names
            else:
                assert p.reduction is None
        assert wave.dispatch(profile, 4, kind) == wave.dispatch(profile, 4, kind, split_k=4)
        assert wave.solve_dispatch(profile, 16, kind, 128, 128) == wave.dispatch(profile, 16, kind)
    for batch, sk in ((4, 3), (4, True), (16, 2)):
        with pytest.raises(ValueError):
            wave.dispatch(profile, batch, "residual", split_k=sk)
    # A shape outside the solver's alignment constraints takes the unsplit fallback.
    assert wave.solve_dispatch(profile, 4, "residual", 31, 128).split_k == 1


@contextmanager
def _capture(device, batch, *, sparse=True, fmt=None, ratio=None, **options):
    cfg, weights = _model(moe=sparse)
    cfg = replace(cfg, layers=1, quant_format=fmt or ("compressed_tensors" if sparse else "awq"))
    if ratio:
        cfg = replace(cfg, kv_heads=cfg.heads//ratio)
        for op in ("k", "v"):
            cfg.shapes[f"model.layers.0.self_attn.{op}_proj.qweight"] = (cfg.width, cfg.kv_heads*16)
    with ExitStack() as stack:
        d = BatchDriver(stack)
        d.compute_major, d.compute_minor, d.sm_count = device
        d.kernel_profile = native.select_kernel_profile(d, cfg, False)
        d.pair_packed = True
        d.alloc = Mock(side_effect=count(1 << 32, 1 << 32))
        d.sync, d.wipe, d.read = Mock(), Mock(), Mock(side_effect=AssertionError)
        d.launch = lambda *args: d.ops.append(args)
        with closing(native.BatchEpisode(d, cfg, weights, 64, 1, 128, batch, **options)) as ep:
            assert ep.profile.direct_mma and not ep.use_tcgen05
            assert ep.awq_mode == ("mma" if batch > 1 else "h2_w")
            if batch > 1:
                repacked = {ptrs[1] for name, _, _, ptrs, _ in d.ops if name == "repack_pair_to_mma"}
                assert len(repacked) == (4 if sparse else 7)
                assert repacked == {v for k, v in ep.weights.items() if k.endswith(".w_mma")}
            before = d.alloc.call_count
            with patch.object(moe, "solve_moe_regime", side_effect=AssertionError), \
                    patch.object(wave, "solve_dispatch", side_effect=AssertionError):
                graph = d.capture(ep._record, ep.owner)
            assert d.captures == 1 and d.alloc.call_count == before
            d.read.assert_not_called()
            if batch > 1:
                projections = [c for c in graph if c[0].startswith("tmma_") and "reduce" not in c[0]]
                assert projections[0][3][1:10:4] == tuple(
                    ep.weights[f"model.layers.0.self_attn.{op}_proj.w_mma"] for op in ("q", "k", "v"))
                assert projections[1][3][1] == ep.weights["model.layers.0.self_attn.o_proj.w_mma"]
            yield ep, [c[:3] for c in graph]


@pytest.mark.parametrize("device", [MIG, L4])
@pytest.mark.parametrize("batch,mean", [(1, 1.), (4, 1.10), (16, 1.55), (64, 4.07)])
def test_moe_auto_capture(device, batch, mean):
    with _capture(device, batch) as (ep, graph):
        plan = ep.moe_regime_plan
        grouped = batch >= 16
        assert ep.moe_b4_mode == "auto"
        assert ep.moe_regime_mode == plan.mode == ("grouped_mma" if grouped else "direct_indexed_simt")
        assert plan.expected_m_per_expert == pytest.approx(mean, abs=.005)
        if batch == 4:
            assert plan.expected_unique_experts == pytest.approx(29.12, abs=.005)
        assert ("moe_attention_decode_gqa", batch*4, 128) in graph
        assert not any(name == "attention_decode_gqa_db" for name, *_ in graph)
        # Check the entire expert sequence, including router order and schedule count.
        expected = [("moe_router_logits", batch*32, 128), ("moe_router_topk", batch, 32)]
        if grouped:
            expected.append(("moe_build_schedule", 1, 256))
        tiles = moe.max_tiles(batch*8, 128) if grouped else batch*8
        suffix = "_grouped_mma" if grouped else "_b1"
        expected.extend([("moe_gate_up_swiglu"+suffix, tiles*24, 128),
                         ("moe_down"+suffix, tiles*64, 128), ("moe_combine_residual", batch*8, 256)])
        assert [c for c in graph if c[0].startswith("moe_") and "attention" not in c[0]] == expected
        if device == MIG and batch == 4:
            assert [c for c in graph if c[0].startswith("tmma_")] == [
                ("tmma_qkv_b4_sk1", 80, 128), ("tmma_residual_b4_sk2", 64, 128),
                ("tmma_splitk_reduce_residual_b4_sk2", 32, 256)]
            assert ep.buf["topk_ids"] - ep.buf["tmma_partial"] == 4*4*2*2048


@pytest.mark.parametrize("device", [MIG, L4])
def test_gptq_capture(device):
    with _capture(device, 4, fmt="gptq") as (ep, graph):
        assert ep.kernel_profile == wave.DEVICES[device]
        assert not ep.gqa_db_ok and not any(c[0] == "attention_decode_gqa_db" for c in graph)


@pytest.mark.parametrize("ratio", [4, 8])
def test_dense_capture(ratio):
    with _capture(MIG, 4, sparse=False, ratio=ratio) as (ep, graph):
        assert ep.gqa_db_ok == (ratio == 4)
        assert ("attention_decode_gqa_db" in [c[0] for c in graph]) == (ratio == 4)
        qkv = ([("tmma_qkv_b4_sk1", 96, 128)] if ratio == 4 else
               [("tmma_qkv_b4_sk2", 160, 128), ("tmma_splitk_reduce_qkv_b4_sk2", 80, 256)])
        assert [c for c in graph if c[0].startswith("tmma_")] == qkv + [
            ("tmma_residual_b4_sk2", 128, 128),
            ("tmma_splitk_reduce_residual_b4_sk2", 64, 256), ("tmma_gate_up_swiglu_b4_sk1", 192, 128),
            ("tmma_residual_b4", 256, 128), ("tmma_splitk_reduce_residual_b4", 64, 256)]
        assert "swiglu" not in [c[0] for c in graph]
        assert ep.base+ep.size-ep.buf["tmma_partial"] == 4*4*4*4096


@pytest.mark.parametrize("batch,mode,grouped", [(4, "auto", False), (4, "gemv", False),
                                                 (4, "mma", True), (16, "gemv", True)])
def test_overrides(batch, mode, grouped):
    with _capture(MIG, batch, moe_b4_mode=mode) as (ep, graph):
        names = [c[0] for c in graph]
        assert ep.moe_b4_mode == mode
        assert names.count("moe_build_schedule") == int(grouped)
        assert ("moe_down_grouped_mma" in names) == grouped
        assert ("moe_gate_up_swiglu_b1" in names) != grouped


def test_mode_validation_and_different_rows():
    with pytest.raises(ValueError, match="expected moe_b4_mode auto, gemv or mma"):
        moe.workspace(None, {}, "invalid")
    with _capture(MIG, 16) as (ep, _):
        ep.driver.ops.clear()
        moe.decode(ep, "model.layers.0.mlp.", 4)
        assert "moe_down_b1" in [c[0] for c in ep.driver.ops]
        # Small-E high-batch MoE (e.g. E=8, top_k=2, rows=64) must stay single-run grouped_mma
        # and never fall back to B=1 direct_indexed_simt via unrealized hybrid_cut.
        small_cfg = replace(ep.cfg, moe_experts=8, moe_top_k=2)
        plan = moe.solve_moe_regime(ep.driver, small_cfg, 64)
        assert plan.mode == "grouped_mma" and len(plan.runs) == 1
        ep.cfg = small_cfg
        ep.driver.ops.clear()
        moe.decode(ep, "model.layers.0.mlp.", 64)
        launched = [c[0] for c in ep.driver.ops]
        assert "moe_gate_up_swiglu_grouped_mma" in launched and "moe_down_grouped_mma" in launched
        assert "moe_gate_up_swiglu_b1" not in launched and "moe_down_b1" not in launched
        ep.driver.compute_major = 7
        ep.driver.ops.clear()
        moe.decode(ep, "model.layers.0.mlp.", 16)
        assert "moe_down_b1" in [c[0] for c in ep.driver.ops]


def test_benchmark_modes_and_telemetry():
    with patch.object(bench.serve_adapter, "create_serve_engine"), patch.object(bench, "benchmark") as run:
        for mode in (None, "auto", "mma", "gemv"):
            bench.main(["--model", "."] + (["--moe-b4-mode", mode] if mode else []))
            assert run.call_args.args[1].moe_b4_mode == (mode or "auto")
    with _capture(MIG, 4, moe_b4_mode="mma") as (ep, _):
        args = SimpleNamespace(ctx=None, warmup=0, iters=1, profile_ops=False, telemetry=False, roof_gbs=917.)
        ep.driver.lib = Mock()
        ep.driver.lib.cuEventRecord.return_value = 0
        ep.driver.stream, ep.driver.event = None, Mock()
        ep.driver.elapsed_ms, ep.driver.replay, ep.step = Mock(return_value=1.), Mock(), Mock()
        row = bench._time(ep, [[1]]*4, [[[1]]]*4, args)
        assert row["moe_b4_mode"] == "mma" and row["moe_regime_mode"] == "grouped_mma"
        assert row["router_readbacks"] == 0


@pytest.mark.parametrize("length", [1, 2, 16, 18])
@pytest.mark.parametrize("k", [128, 256, 768, 2048])
def test_grouped_prefetch(expert_host, length, k):
    rng = np.random.default_rng(128 + k + length)
    order = rng.permutation(length).astype(np.int32)
    ids = np.zeros(length, np.int32)
    # A run of 18 spans one full tile and a two-row tail.
    tiles = np.array([2, 0, 0, 16, 0, 16, 2] if length == 18 else [1, 0, 0, length], np.int32)
    x = rng.integers(-4, 5, (length, k)).astype(np.float16)/np.float16(8)
    probs = rng.integers(1, 9, length).astype(np.float32)/8
    packed, dense = [], []
    for _ in range(2):
        words = rng.integers(0, 2**32, (32, k//8), np.uint32)
        mma = moe.numpy_pack(words)
        scales = rng.integers(1, 5, (32, k//128)).astype(np.float16)/np.float16(256)
        packed.extend((mma, scales.reshape(8, 4, -1).transpose(0, 2, 1).copy()))
        dense.append(moe.numpy_dequant(mma, scales))
    # Dyadic inputs and scales keep the intermediate FP32 dot products exact.
    for gate in (True, False):
        y = np.full((length, 32), np.nan, np.float16)
        expert_host.project(*_ptrs(x, *packed, ids, probs, y, order, tiles), gate, 2, k)
        if gate:
            g, u = (x[order//2].astype(np.float32) @ w.T for w in dense)
            expected = g/(1+np.exp(-g))*u
        else:
            expected = np.empty(y.shape, np.float32)
            expected[order] = (x.astype(np.float32) @ dense[0].T)*probs[order, None]
        np.testing.assert_array_equal(y, expected.astype(np.float16))


_B4_OPS = (("gate_up_swiglu", 1), ("residual", 2), ("qkv", 1))


@pytest.fixture(scope="module")
def tmma_host(tmp_path_factory):
    entries = dict(wave._entries("p48_mig"))
    kernels = []
    for op, sk in _B4_OPS:
        p = wave.dispatch("p48_mig", 4, op, split_k=sk)
        kernels.append(entries[p.name])
        if p.reduction:
            kernels.append(entries[p.reduction])
    src = (_HOST_SHIM + _MMA_HOST + pure_decode._PROJECTION + pure_decode._MMA
           + wave._TMMA + "\n".join(kernels) + _LAUNCH.split('extern "C"')[0] + r"""
extern "C" void run(decltype(&tmma_qkv_b4_sk1) kernel, int blocks, int threads, TMMA_ARGS) {
    launch(blocks,threads,[=] {
        kernel(x,w0,z0,s0,b0,w1,z1,s1,b1,w2,z2,s2,b2,y0,y1,y2,partial,N,K,KV);
    });
}
""")
    lib = _compile(tmp_path_factory.mktemp("b4")/"tmma.so", src)
    lib.run.argtypes = [ct.c_void_p, ct.c_int, ct.c_int] + [ct.c_void_p]*17 + [ct.c_int]*3
    lib.run.restype = None
    return lib


@pytest.mark.parametrize("op,sk", _B4_OPS)
def test_tmma_host(tmma_host, op, sk):
    p = wave.dispatch("p48_mig", 4, op, split_k=sk)
    rng = np.random.default_rng(157)
    n, kv, k = 48, 16, 7*128
    widths = (n, kv, kv) if op == "qkv" else (n, n) if op == "gate_up_swiglu" else (n,)
    packed, dense, _ = zip(*(_matrix(rng, width, k) for width in widths))
    weights = [np.ascontiguousarray(v) for m in packed for v in m]
    weights += [None]*(12-len(weights))
    x = rng.normal(size=(4, k)).astype(np.float16)
    residual = rng.normal(size=(4, n)).astype(np.float16)
    reference = _epilogue(op, [x.astype(np.float64) @ w for w in dense], packed, residual)
    outputs = [np.full_like(y, np.nan) for y in reference]
    if op == "residual":
        outputs[0][:] = residual
    partial = np.full(p.partial_bytes(n, kv)//4, np.nan, np.float32) if p.reduction else None
    args = _ptrs(x, *weights, *outputs, *([None]*(3-len(outputs))), partial)
    tmma_host.run(getattr(tmma_host, p.name), *p.grid(n, kv), *args, n, k, kv)
    if p.reduction:
        assert np.isfinite(partial).all()
        tmma_host.run(getattr(tmma_host, p.reduction), *p.reduce_grid(n, kv), *args, n, k, kv)
    for actual, expected in zip(outputs, reference):
        np.testing.assert_allclose(actual, expected, atol=.002, rtol=.001)


@pytest.mark.parametrize("free,fail,workspace", [
    (144 << 20, False, 16 << 20),
    (None, False, 16 << 20),
    ((144 << 20)-1, False, 0),
    (256 << 20, True, 0),
])
def test_blas_workspace(free, fail, workspace):
    log = []
    ws, tmp = 0x100000000, 0x200000000

    def alloc(size, stack):
        log.append(("alloc", size))
        if size == 16 << 20 and fail:
            raise RuntimeError("out of memory")
        ptr = ws if size == 16 << 20 else tmp
        stack.callback(log.append, ("free", ptr))
        return ptr

    driver = SimpleNamespace(alloc=alloc, event=Mock(), _in_capture=False,
                             wipe=lambda p, size: log.append(("wipe", p, size)),
                             elapsed_ms=Mock(side_effect=[3., 2., 1.]))
    if free is not None:
        driver.memory = lambda: (free, free)
    lib = Mock()
    for suffix in ("Create", "Destroy", "MatmulDescCreate", "MatmulDescDestroy", "MatmulDescSetAttribute",
                   "MatmulPreferenceCreate", "MatmulPreferenceDestroy", "MatmulPreferenceSetAttribute",
                   "MatrixLayoutCreate", "MatrixLayoutDestroy", "Matmul"):
        getattr(lib, "cublasLt"+suffix).return_value = 0

    def heuristic(*args):
        limit, results, returned = args[-3:]
        assert limit == len(results) == 16
        sizes = [0, 1, 16 << 20, (16 << 20)+1, 0]
        for i, size in enumerate(sizes):
            results[i].algo.data[0] = i+1
            results[i].workspaceSize = size
            results[i].state = 1 if i == 4 else 0
        returned._obj.value = len(sizes)
        return 0

    lib.cublasLtMatmulAlgoGetHeuristic.side_effect = heuristic
    with patch.object(native.cuda_libs, "load_cublaslt", return_value=lib), ExitStack() as stack:
        blas = native._Blas(stack, True, driver)
        assert blas.workspace_bytes == workspace and blas.workspace_ptr == (ws if workspace else 0)
        assert log == ([("alloc", 16 << 20)] if workspace or fail else [])
        pref_calls = [
            (c.args[1], c.args[2]._obj.value, c.args[3].value)
            for c in lib.cublasLtMatmulPreferenceSetAttribute.call_args_list
        ]
        expected_prefs = [(1, workspace, ct.sizeof(ct.c_size_t))]
        if workspace:
            expected_prefs.append((1, 0, ct.sizeof(ct.c_size_t)))
        assert pref_calls == expected_prefs
        args = (None, 1, 2, 3, 4, 4096, 2048)
        assert blas.gemm(*args)
        assert log.count(("wipe", tmp, 4*4096*2)) == 2
        assert log[-1] == ("free", tmp)
        assert log.count(("wipe", ws, workspace)) == int(bool(workspace))
        before = log.copy()
        driver._in_capture = True
        assert blas.gemm(*args)  # cached winner
        assert blas.gemm(*args, beta_one=True)  # uncached shape must skip tuning
        assert log == before
        assert lib.cublasLtMatmulAlgoGetHeuristic.call_count == (2 if workspace else 1)
        # Each candidate runs 1 probe + 3 warmups + 8 timed = 12 matmuls.
        trials = [(1, 0), (2, workspace), (3, workspace)] if workspace else [(1, 0)]
        expected = [(i, w) for i, w in trials for _ in range(12)] + [trials[-1], trials[-1], (None, workspace)]
        actual = []
        for call in lib.cublasLtMatmul.call_args_list:
            algo, ptr, size, _ = call.args[-4:]
            actual.append((algo._obj.data[0] if algo is not None else None, size.value))
            assert (ptr.value if ptr else None) == (ws if size.value else None)
        assert actual == expected
    if workspace:
        assert log[-2:] == [("wipe", ws, workspace), ("free", ws)]
    else:
        assert log == before


def test_blas_tuning_failure_and_context_teardown():
    lib = Mock()
    for name in native.cuda_libs._CUBLASLT:
        getattr(lib, name).return_value = 0
    lib.cublasLtMatmulAlgoGetHeuristic.side_effect = lambda *args: setattr(args[-1]._obj, "value", 1) or 0
    lib.cublasLtMatmul.side_effect = RuntimeError("trial failed")
    driver = SimpleNamespace(alloc=Mock(side_effect=[101, 102]), wipe=Mock())
    with patch.object(native.cuda_libs, "load_cublaslt", return_value=lib), ExitStack() as stack:
        blas = native._Blas(stack, True, driver)
        with pytest.raises(RuntimeError, match="trial failed"):
            blas.gemm(None, 1, 2, 3, 4, 128, 128)
        assert [c.args for c in driver.wipe.call_args_list][-2:] == [(102, 1024), (101, 16 << 20)]
        driver.wipe.side_effect = RuntimeError("context destroyed")
    assert driver.wipe.call_count == 4


def test_blas_tuning_oom_falls_back_cleanly():
    lib = Mock()
    for name in native.cuda_libs._CUBLASLT:
        getattr(lib, name).return_value = 0
    lib.cublasLtMatmulAlgoGetHeuristic.side_effect = lambda *args: setattr(args[-1]._obj, "value", 1) or 0
    driver = SimpleNamespace(alloc=Mock(side_effect=[0x4000, RuntimeError("CUDA OOM")]), wipe=Mock())
    with patch.object(native.cuda_libs, "load_cublaslt", return_value=lib), ExitStack() as stack:
        blas = native._Blas(stack, True, driver)
        assert blas.workspace_bytes == 16 << 20
        assert blas.gemm(None, 1, 2, 3, 64, 151936, 2048, fp32=True) is True
        assert blas.algo_cache[(64, 151936, 2048, True, False)] is None
        algo, ptr, size, _ = lib.cublasLtMatmul.call_args.args[-4:]
        assert algo is None and ptr.value == 0x4000 and size.value == 16 << 20


def test_episode_close_wipes_blas_workspace():
    cfg, weights = _model()
    with ExitStack() as stack:
        d = BatchDriver(stack)
        d.compute_major, d.compute_minor, d.sm_count = MIG
        d.pair_packed, d.kernel_profile = True, "p48_mig"
        d.wipe = Mock()
        d.blas = SimpleNamespace(workspace_ptr=0x99000, workspace_bytes=16 << 20)
        ep = native.Episode(d, cfg, weights, 32, 1, 256, batch_size=1)
        ep.close()
        assert [c.args for c in d.wipe.call_args_list] == [(ep.base, ep.size), (0x99000, 16 << 20)]
        assert ep.closed and ep._device_wiped and not ep._device_quarantined


def test_indexed_fp32_overflow_immunity(expert_host):
    # Large finite SwiGLU activation x=8192 * digit=-8 = -65536 overflows FP16,
    # while scaled result (-65536 / 256 = -256) is finite in FP16.
    x = np.zeros((2, 256), np.float16)
    x[:, 0] = np.float16(8192.0)
    ids, probs = np.array([0, 1], np.int32), np.array([1.0, 1.0], np.float32)
    raw = np.zeros((2, 32, 32), np.uint32)  # digit 0 -> q - 8 = -8
    mma = np.stack([moe.numpy_pack(a) for a in raw])
    scales = np.full((2, 8, 2, 4), np.float16(1.0 / 256.0), np.float16)
    y = np.full((2, 32), np.nan, np.float16)
    expert_host.project(x.ctypes.data, mma.ctypes.data, scales.ctypes.data,
                        mma.ctypes.data, scales.ctypes.data, ids.ctypes.data,
                        probs.ctypes.data, y.ctypes.data, ids.ctypes.data, ids.ctypes.data, 0, 1, 256)
    assert np.isfinite(y).all()
    np.testing.assert_allclose(y, -256.0, atol=0.0, rtol=0.0)


def test_framework_free_sources():
    _blocked("from selkie.backends.cuda_cute import bench_pure_serve, pure_serve_engine, pure_moe, pure_wave48\n"
             "assert 'mlx' not in sys.modules")
    for profile in wave.DEVICES.values():
        source = native._source(128, False, pair_packed=True, kernel_profile=profile)
        assert "atomicAdd" not in source
        assert all(f"void {name}(" in source for name in wave.kernel_names(profile))
    assert "atomicAdd" not in moe.source()
    assert moe._GROUPED.count("__syncthreads();") == 1
    for token in ("cp.async.ca.shared.global", "cp.async.commit_group", "cp.async.wait_group 0",
                  "xs[2][16*17]", "next_wa", "next_wu"):
        assert token in moe._GROUPED


def _has_nvrtc():
    try:
        native._library()
    except (OSError, AttributeError, RuntimeError):
        return False
    return True


@pytest.mark.skipif(not _has_nvrtc(), reason="local NVRTC unavailable")
def test_nvrtc_sm103a():
    for source in (moe.source(), native._source(128, False, pair_packed=True, kernel_profile="p48_mig")):
        assert native._compile_targets(source, ["sm_103a"]).startswith(b"\x7fELF")
