"""Phase A. CPU oracles, validated bindings, and native ARM64 execution."""
import ast
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from dataclasses import replace
from itertools import product
from pathlib import Path
import platform
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from selkie import representation_contracts as rc
from selkie.backends.cuda_cute import graph_runner as cuda
from selkie.backends.metal4 import qwen4_plan as q4, runner as metal
from selkie.backends.rocm_hip import graph_runner as hip, real_model as real
from selkie.jit import _native as native
from selkie.jit.build_ext import jit_probe_all
from selkie.jit.micro_ops import GatherReducePlan
from selkie.lower import w69c_tape as tape
from selkie.representation_contracts import TapeOp as T, TapeOpcode as O
from selkie.target import cuda_resource_arch
from selkie import resolve_profile
from selkie.tests import test_execution_plan as ir


def program(*ops, bound=4, producers=()):
    latch = next((i for i, op in enumerate(ops) if op.code == O.BRANCH_BACK), -1)
    header = -1 if latch < 0 else ops[latch].target
    return tape.LoopPlan(rc.pack_flat_tape(ops), len(ops), (), header, latch, bound,
                         0, 1, 2, "probe", producers)


def test_wire_and_digest():
    op = T(O.RUN, phase=9)
    assert rc.pack_tape_op(op) == bytes([11]) + bytes(15) + bytes([9]) + bytes(47)
    assert rc.unpack_tape_op(rc.pack_tape_op(op)) == op
    ops = (T(O.NOOP),)*63 + (T(O.HALT),)
    image = rc.pack_flat_tape(ops)
    assert len(image) == 4096 and rc.unpack_flat_tape(image) == ops
    assert [int(o) for o in O] == list(range(16))
    p = tape.f1b_plan(4)
    device = tape.lower_schedule_tape(p, representation=rc.ControlCarrier.CTA_TAPE_CONST)
    assert device != tape.lower_schedule_tape(p, representation=rc.ControlCarrier.CTA_TAPE_GLOBAL)
    assert rc.fnv1a_u32_words([0]) == 0xaf63bd4c8601b7df
    assert tape.production_checksum(0, 1, [7], [9, 8], 3) == rc.fnv1a_u32_words([0,1,1,2,3,7,9,8])
    assert tape.execution_offers(rc.RepresentationDemand("k", "x", (1,), 1, 8, 0, 1, "exact", ""),
                                 rc.LayoutOffer("a", "b", 0, 0, "e")) == ()


@pytest.mark.parametrize("steps,early,iters,taken,golden", [
    (4, False, 4, 3, 0xd62781d3e7f56945), (4, True, 2, 1, 0x8a01f2c5a020f30d),
    (48, False, 48, 26, 0x7ff267d5d243df4f), (48, True, 19, 9, 0x528e9d6bf069592c)])
def test_f1b(steps, early, iters, taken, golden):
    p = tape.f1b_plan(steps)
    result = tape.interpret_tape(p, early_exit=early)
    assert (result.iters, result.taken, result.checksum) == (iters, taken, golden)
    assert result == tape.interpret_tape(p, requested=iters)
    assert tape.interpret_tape(p, requested=0).iters == 0


BACK, HALT = T(O.BRANCH_BACK, limit=4), T(O.HALT)


@pytest.mark.parametrize("ops", [
    (T(0),), (HALT, HALT), (T(7, 2), HALT, T(0)), (T(7, 8), HALT),
    (T(0), T(8, 0), HALT), (T(0), T(5), HALT), (T(0), T(5, limit=5), HALT),
    (T(0), BACK, BACK, HALT), (T(0), T(5, 1, 3), HALT), (T(8, 2), BACK, HALT),
    (T(9, 2), BACK, HALT), (T(3, 2, pred=1), BACK, HALT),
    (T(12), T(13), T(9, 5), T(14), T(15), BACK, HALT),
    (T(12), T(8, 3), T(13), T(14), T(15), BACK, HALT),
    (T(11, phase=1), HALT), (T(0, limit=1), HALT)])
def test_invalid_programs(ops):
    with pytest.raises(ValueError):
        tape.verify_loop_plan(program(*ops))


def test_structural_corruption_and_predicate_dominance():
    p = tape.f1b_plan(4)
    for changes in (dict(max_iters=2**63), dict(max_iters=True), dict(control_slot=2),
                    dict(journal_slot=-1), dict(result_slot=7), dict(latch_pc=0), dict(abi=0)):
        with pytest.raises(ValueError):
            tape.verify_loop_plan(replace(p, **changes))
    for byte in (0, 20, 4095):
        data = bytearray(p.tape)
        data[byte] = 255
        with pytest.raises(ValueError):
            tape.verify_loop_plan(replace(p, tape=bytes(data)))
    with pytest.raises(ValueError, match="predicate"):
        tape.verify_loop_plan(program(T(8, 2), T(1), T(3, 3, pred=1), BACK, HALT, producers=(1,)))
    p = program(T(12), T(13), T(14), T(15), T(10), T(3, 7), T(4), BACK, HALT)
    assert tape.interpret_tape(p) == tape.interpret_tape(tape.f1b_plan(4))
    p = program(T(11), T(2), T(9, 4, pred=1), T(0), BACK, HALT, producers=(1,))
    assert tape.interpret_tape(p).iters < 4
    assert tape.interpret_tape(program(T(7, 1), HALT)).iters == 0


def test_cuda_sources_and_capabilities():
    source = cuda.graph_cuda_source()
    for part in ("struct alignas(16) TapeOp", "sizeof(TapeOp) == 64", "alignof(TapeOp) == 16",
                 "offsetof(TapeOp, phase) == 16", "using FlatTape = TapeOp[64]",
                 "sizeof(FlatTape) == 4096", "__constant__ TapeOp c_tape[64]",
                 "selkie_tape_cta<true>", "selkie_tape_cta<false>", "__syncthreads()",
                 "uint64_t fuel", "1099511628211ULL", "selkie_loop_control", "selkie_graph_add_loop",
                 "CU_GRAPH_COND_TYPE_WHILE", "launches.data()", "launches.size()", "s->arch_sm == 89",
                 "CUDA_VERSION >= 12040 && CUDART_VERSION >= 12040", "cudaErrorNotSupported"):
        assert part in source
    for i in range(16):
        assert f"case {i}:" in source
    supports = cuda.supports_cuda_conditional_graph
    for arch in ("sm_89", "sm90", "sm100", "sm_103a"):
        assert supports(arch, cuda_version=(13, 0))
        assert not supports(arch, cuda_version="12.3")
        assert not supports(arch, SimpleNamespace(supports_conditional_graph=False))
    assert supports("sm_89", cuda_version=12040) and supports("sm90", cuda_version=12040)
    assert not supports("sm100", cuda_version=12040) and supports("sm100", cuda_version=12080)
    assert not supports("sm_103a", cuda_version=12080) and supports("sm_103a", cuda_version=12090)
    assert "struct StepOutcome" in source and "step.committed_delta" in source
    assert not supports("sm80", SimpleNamespace(supports_conditional_graph=True))
    l4 = resolve_profile("l4_24gb_sm89")
    assert not supports("sm89", l4) and cuda_resource_arch(l4) is None


def test_bound_loop_and_native_call():
    profile = resolve_profile("l4_24gb_sm89")
    profile = replace(profile, key=replace(profile.key, driver="12040"))
    a = ir._launch("produce", ir.BufferBinding(0, ir.TEMP, 0, ir.WRITE), groups=3)
    b = ir._launch("consume", ir.BufferBinding(0, ir.TEMP, 0, ir.READ))
    phase = ir._build(ir._epoch(0, a), ir._epoch(1, b), profile=profile)
    base = cuda.build_cuda_graph_plan(phase, profile=profile)
    loop = replace(program(T(O.RUN), BACK, HALT), phases=(phase,), control_slot=ir.RING,
                   journal_slot=ir.TEMP, result_slot=ir.STATE, binding_digest=base.plan_digest,
                   step_outcome_producer="produce")
    bindings = {n.op_id: cuda.CudaKernelBinding(
        n.grid, n.threads, 0, lambda *_: (123, [ct.c_void_p(128)]), lambda *_: True,
        resource_plan_digest=base.plan_digest, step_outcome_arg=0 if n.op_id == "produce" else None)
        for n in base.nodes[1:]}

    def build(**kwargs):
        return cuda.build_cuda_loop_plan(loop, arch="sm_89", profile=profile,
                                         kernel_bindings=bindings, **kwargs)
    graph = build(requested=0)
    assert graph.loop.requested == 0 and graph.plan_digest != build(requested=6).plan_digest
    driver = cuda.LiveCudaGraphDriver(library=MagicMock())
    driver.indices = {k: i for i, (k, _, _) in enumerate(graph.wipe_spans)}
    driver._call = MagicMock()
    driver._slot_pointer = lambda slot: ct.c_void_p(128)
    driver.add_loop(graph, bindings)
    calls = driver._call.call_args_list
    assert [c.args[0] for c in calls] == ["add_memcpy", "add_loop", "add_dep"]
    assert calls[1].args[-1] == 2 and calls[1].args[-2][0].gx == 3
    with pytest.raises(ValueError):
        build(cuda_version=12030)
    with pytest.raises(ValueError):
        tape.verify_loop_plan(replace(loop, control_slot=ir.WEIGHT), profile=profile)
    # Phase kernels must not write the private control_slot owned by preheader/latch.
    bad_ctrl = ir._launch("corrupt", ir.BufferBinding(0, ir.RING, 0, ir.WRITE),
                          ir.BufferBinding(1, ir.OUT, 0, ir.WRITE))
    bad_phase = ir._build(ir._epoch(0, bad_ctrl), profile=profile)
    with pytest.raises(ValueError, match="control"):
        tape.verify_loop_plan(replace(loop, phases=(bad_phase,)), profile=profile)
    # PROPOSE/VERIFY must not mutate committed output state.
    propose_mut = ir._build(ir._epoch(0, ir._launch("p", ir.BufferBinding(0, ir.OUT, 0, ir.WRITE))),
                            profile=profile)
    with pytest.raises(ValueError, match="committed"):
        tape.verify_loop_plan(replace(program(T(O.PROPOSE), T(O.VERIFY), T(O.COMMIT), T(O.REPAIR), BACK, HALT),
                                      phases=(propose_mut,), control_slot=ir.RING,
                                      journal_slot=ir.TEMP, result_slot=ir.STATE,
                                      binding_digest=base.plan_digest), profile=profile)
    bindings["produce"] = replace(bindings["produce"], resource_plan_digest="wrong")
    with pytest.raises(ValueError, match="provenance"):
        build()


@pytest.fixture(scope="module")
def burst_bundle():
    return q4.build_qwen4_execution_plans(q4.Qwen4Config.tiny(), guarded_burst=True)


def test_guarded_metal_burst(burst_bundle):
    ext = MagicMock()
    compiled = metal.Metal4Runner(ext=ext).compile_buckets((), named_plans=burst_bundle.named_plans)
    session = metal.Metal4EpisodeSession(ext, object(), compiled)
    rcb = ir.make_rcb()
    for change in [*(dict(k=k) for k in (0, 17, True, 1.5, "4")), dict(plan_kind=""),
                   dict(plan_kind="unknown"), dict(init_kind=1), dict(advance_kind="bad"),
                   dict(publish_kind="x\0"), dict(plan_kind="target_verify")]:
        with pytest.raises(ValueError):
            session.submit_burst(1, rcb, **({"plan_kind": "loop_body"} | change))
    session._pending[1] = None
    with pytest.raises(ValueError):
        session.submit_burst(1, rcb, plan_kind="loop_body")
    session._pending.clear()
    ext.submit_burst.assert_not_called()
    ext.submit_burst.return_value = dict(ticket_id=1, cpu_encode_us=1, completed=False)
    session.submit_burst(1, rcb, k=16, plan_kind="loop_body", init_kind="loop_init",
                         advance_kind="loop_advance")
    with pytest.raises(RuntimeError):
        session.submit_burst(1, rcb, plan_kind="loop_body")
    assert ext.submit_burst.call_count == 1
    for k in burst_bundle.named_plans["loop_body"][0].kernels:
        assert "[[buffer(30)]]" in k.msl_source and "rcb = *working" in k.msl_source
    assert "q4_loop_advance" in burst_bundle.named_plans["loop_advance"][0].kernels[0].msl_source
    native_src = Path(metal.__file__).with_suffix(".cpp").read_text()
    assert native_src.count("steps >= 1 && steps <= 16") >= 2


def test_fifo_commit_order_and_clipping(burst_bundle):
    plan = burst_bundle.named_plans["target_vacr"][0]
    names = [o.op_id for e in plan.epochs for o in e.ops]
    positions = [next(i for i, name in enumerate(names) if name.startswith(prefix))
                 for prefix in ("q4_accept_resolve", "q4_misc_commit", "q4_fifo_commit", "q4_mtp_input")]
    assert positions == sorted(positions)
    src = next(k.msl_source for k in plan.kernels if k.entry_name == "q4_accept_resolve")
    assert "seen[" not in src and "eos_plus_one" in src
    ctrl = q4.Qwen4Ctrl(max_emit=2, eos_ids=(0, 4))
    assert q4.Qwen4Ctrl.unpack(ctrl.pack()) == ctrl
    accept = q4.accept_fifo_reference
    opts = dict(capacity=3, vocab=10)
    path, emitted, fifo = accept([1,2,3,4], [2,3,4,5], eos_ids=(3,), **opts)
    assert path == (0,1) and emitted == (2,3) and fifo.ids == (2,3)
    assert accept([1,2,3], [7,8,9], **opts)[:2] == ((0,), (7,))
    assert accept([1,2,3], [2,3,8], max_emit=2, **opts)[2] == fifo
    assert accept([1,7,2,3], [2,4,3,8], parents=(-1,0,0,2), **opts)[:2] == ((0,2,3), (2,3,8))
    for kw in (dict(max_emit=0), dict(context_left=1), dict(commit=False)):
        assert accept([1,2], [2,3], fifo=fifo, **kw, **opts) == ((), (), fifo)
    for invalid in (-1, 10):
        assert accept([1,2], [2,invalid], fifo=fifo, **opts) == ((), (), fifo)
    with pytest.raises(ValueError, match="FIFO"):
        accept([1], [2], fifo=q4.DraftFIFO((1,), cursor=1), **opts)
    first = accept([1,2], [4,5], prompt=True, lookahead=3, **opts)[2]
    assert first.ids == (1,2)
    second = accept([3,4], [5,6], prompt=True, fifo=first, **opts)[2]
    assert second.ids == (4,6,3) and second.cursor == 2


def test_fifo_exhaustive_wrap_and_duplicate_eviction():
    for capacity, width in product((1,2,3), range(1,6)):
        for tokens in product(range(4), repeat=width):
            _, _, fifo = q4.accept_fifo_reference(tokens, [0]*width, vocab=4, capacity=capacity,
                                                  fixed=(0,), prompt=True)
            expected = []
            for token in tokens:
                if token and token not in expected:
                    expected = (expected + [token])[-capacity:]
            assert fifo.bitmap == set(expected)
            assert fifo.ids[fifo.cursor:] + fifo.ids[:fifo.cursor] == tuple(expected)


def test_rocm_launch_manifest_and_dispatch():
    from selkie.tests.test_rocm_hip import _one_layer_q4
    weights = _one_layer_q4(2)
    calls = []
    session = real.Session(SimpleNamespace(launch=lambda *a: calls.append(a)), int, weights, 64, 16)
    launches = session.q4_launches
    assert all(isinstance(d, rc.Q4LaunchV1) for d in launches.values())
    assert session.q4_partial == max(d.workspace_bytes for d in launches.values())
    session.forward(False)
    splits = [a for a in calls if a[0] == "q4_g64_mfma_split"]
    for name, (_, pointers, dims, *_) in zip(("o", "down"), splits, strict=True):
        launch = launches["decode.0."+name]
        assert launch.bm == 64 and launch.bn == 32 and launch.bk == 64
        assert dims[-2:] == [launch.tile_hint, launch.split_k] and pointers[-1] == session.q4_partial
    for enabled in (False, True):
        launch = real.build_q4_launch("decode.0.o", "q4_g64_mfma_gemm", 64, 2048, 4096,
            variant=2, model_dim=2048, experts=128, split_moe_o=enabled)
        assert (launch.split_k > 1) == enabled
    l_2col = real.build_q4_launch("decode.0.o", "q4_g64_gemv_bf16", 4, 2048, 4096,
        variant=2, model_dim=2048, m4_mode="2col", m4_stream="1")
    l_1col = real.build_q4_launch("decode.0.o", "q4_g64_gemv_bf16", 4, 2048, 4096,
        variant=2, model_dim=2048, m4_mode="1col", m4_stream="1")
    assert l_2col.bn == 2 and l_1col.bn == 1 and l_2col.cache_key() != l_1col.cache_key()


def test_hip_capture_and_fallback():
    calls = []
    graph = MagicMock()
    driver = SimpleNamespace(capture=lambda f: (f(), graph)[1])
    for enabled, supported in product((False, True), repeat=2):
        calls.clear()
        loop = hip.capture_guarded_loop(driver, lambda: calls.append("forward"),
            lambda: calls.append("advance"), k=4, enabled=enabled, supported=supported)
        hip.replay_guarded_loop(loop)
        if enabled and supported:
            assert calls == ["forward","advance"]*4
            graph.replay.assert_called_with()
        else:
            assert calls == ["forward"]
            graph.replay.assert_called_with(4)
    source = Path(hip.__file__).with_name("transformer.hip").read_text()
    assert "state[row / tokens].done" in source
    assert "__global__ void hip_loop_advance" in source and "s.nonfinite = bad[r]" in source


def jit_available():
    return platform.machine() in ("aarch64", "arm64") and jit_probe_all().available


@pytest.mark.parametrize("count", [1,4,16,64,256])
def test_native_gather_images(count):
    rng = np.random.default_rng(100+count)
    x = rng.standard_normal((count,32), dtype=np.float32)
    pool = rng.standard_normal((65540,32), dtype=np.float32)
    ids = rng.integers(65540, size=count, dtype=np.uint32)
    ids[0] = 65539
    opts = dict(source_blocks=len(pool), expected_reuse=2048)
    with GatherReducePlan.compile(ids, **opts, l1i_bytes=65536) as jit, \
            GatherReducePlan.compile(ids, **opts) as data:
        assert jit.using_jit == jit_available() and not data.using_jit
        if jit.using_jit:
            assert jit.emitted_bytes == jit.code_bytes
            assert count < 64 or jit.emitted_bytes > 2048
        y = jit.run(x, pool)
        assert y.tobytes() == data.run(x, pool).tobytes()
        np.testing.assert_allclose(y[0], np.sum(x*pool[ids], dtype=np.float64), rtol=2e-5, atol=1e-4)
        ids.fill(0)
        assert jit.run(x, pool).tobytes() == y.tobytes()


def test_native_gather_c_api_and_v1():
    lib = native.load_native()
    assert lib and lib.sj_abi_version() == 1 and ct.sizeof(native.SjArgs) == 64
    assert ct.sizeof(native.SjVariant) == 88 and native.SjArgs.n.offset == 48
    handle = native.Handle()
    ids = (native.U32*2)(1, 0)
    for abi, ptr, count, blocks, width, budget, status in [
            (0, ids, 2, 2, 128, 256, 3), (1, None, 2, 2, 128, 256, 3),
            (1, ids, 0, 2, 128, 256, 3), (1, ids, 2, 2, 0, 256, 3),
            (1, ids, 2, 2, 5, 256, 3), (1, ids, 2, 1, 128, 256, 3),
            (1, ids, 2, 2**63, 128, 256, 3), (1, ids, 2, 2, 128, 199, 4)]:
        assert lib.sjg_create(abi, ptr, count, blocks, width, budget, ct.byref(handle)) == status
        assert not handle
    assert lib.sjg_create(1, ids, 2, 2, 128, 200, ct.byref(handle)) == 0
    try:
        size, jit = native.Size(), native.U32()
        assert lib.sjg_info(handle, ct.byref(size), ct.byref(jit)) == 0
        assert jit.value == jit_available() and size.value == 200*jit.value
        x = np.arange(64,dtype=np.float32)
        y = np.zeros(1,np.float32)
        args = native.SjArgs(native._ptr(x), native._ptr(x), native._ptr(y))
        count, ticket = native.U64(), native.U64()
        assert lib.sjg_run(handle, None, ct.byref(count), ct.byref(ticket)) == 3
        assert lib.sjg_run(handle, ct.byref(args), ct.byref(count), ct.byref(ticket)) == 0
        assert count.value == 2 and ticket.value and y[0] == np.dot(x, np.roll(x,32))
    finally:
        assert lib.sjg_destroy(handle) == 0


def test_gather_guards_and_icache_reuse():
    opts = dict(source_blocks=4, expected_reuse=160, l1i_bytes=65536)
    ids = np.arange(64) % 4
    for change in (dict(l1i_bytes=None), dict(l1i_bytes=2*(48+76*64)-1),
                   dict(expected_reuse=159), dict(cyclic_layers=32), dict(code_budget=1024)):
        with GatherReducePlan.compile(ids, **(opts | change)) as plan:
            assert not plan.using_jit
        with pytest.raises(ValueError):
            GatherReducePlan.compile(ids, require_jit=True, **(opts | change))
    for invalid in ([4], [-1], [], [True], [1.0]):
        with pytest.raises(ValueError):
            GatherReducePlan.compile(invalid, **opts)
    with pytest.raises(ValueError):
        GatherReducePlan.compile(ids, **(opts | dict(min_reuse_tokens=1)))
    pool = np.arange(128,dtype=np.float32).reshape(4,32)
    x = np.ones((64,32),np.float32)
    with ThreadPoolExecutor(4) as workers:
        for i in range(8):
            with GatherReducePlan.compile(np.full(64,i%4), require_jit=jit_available(), **opts) as plan:
                results = list(workers.map(lambda _: plan.run(x,pool)[0], range(16)))
                assert results == [64*pool[i%4].sum()]*16
                with pytest.raises(ValueError):
                    plan.run(x, pool, out=x.ravel()[:1])
            with pytest.raises(RuntimeError):
                plan.run(x,pool)


def test_framework_isolation():
    root = Path(__file__).parents[1]
    for path in [*root.rglob("w69c_*.py"), Path(__file__), *(
        root/name for name in ("jit/_native.py", "jit/build_ext.py", "jit/micro_ops.py",
            "lower/execution_plan.py", "backends/cpu_sme/cpu58_ops.py",
            "backends/cuda_cute/graph_runner.py", "backends/cuda_cute/compact_moe.py",
            "backends/cuda_cute/serve_adapter.py", "backends/metal4/runner.py",
            "backends/metal4/qwen4_kernels.py", "backends/metal4/qwen4_plan.py",
            "backends/rocm_hip/graph_runner.py", "backends/rocm_hip/real_model.py"))]:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] not in {"torch", "mlx"}
            if isinstance(node, ast.Import):
                assert all(a.name.split(".")[0] not in {"torch", "mlx"} for a in node.names)


def test_guarded_hip_session_records_one_graph():
    from selkie.tests.test_rocm_hip import _one_layer_q4
    calls, spans = [], []

    def alloc(n):
        spans.append(n)
        return len(spans) << 32

    graph = MagicMock()
    driver = SimpleNamespace(launch=lambda *a: calls.append(a),
                             capture=lambda callback: (callback(), graph)[1])
    session = real.Session(driver, alloc, _one_layer_q4(2), 4, 16)
    loop = session.capture_guarded_loop(k=4, max_steps=3, eos=8, enabled=True)
    names = [a[0] for a in calls]
    assert names[0] == "hip_loop_init" and names.count("hip_loop_embed") == 4
    assert names.count("hip_loop_rope") == names.count("hip_loop_attention") == 4
    assert [n for n in names if n.endswith(("advance", "select"))] == [
        "hip_loop_select", "hip_loop_advance"]*4
    assert calls[-1][1][0] == session.loop_state and calls[-1][1][-1] == session.loop_history
    assert calls[-1][2][-2:] == [3, 8]
    hip.replay_guarded_loop(loop)
    graph.replay.assert_called_once_with()
    loop.close()
    graph.close.assert_called_once()
    with pytest.raises(ValueError, match="fallback"):
        session.capture_guarded_loop(k=4, max_steps=3, eos=-1, enabled=False)
    with pytest.raises(ValueError, match="fallback"):
        session.capture_guarded_loop(k=4, max_steps=4, eos=8, enabled=False)
    fb = session.capture_guarded_loop(k=4, max_steps=4, eos=-1, enabled=False)
    assert not fb.guarded
    fb.replay()
    with pytest.raises(RuntimeError, match="max_steps"):
        fb.replay()
    fb.close()


def test_hip_per_row_publication_cpu(tmp_path):
    """Exercise the actual HIP state transition with CPU thread indices."""
    import shutil
    import subprocess

    cxx = shutil.which("c++")
    if not cxx:
        pytest.skip("no host C++ compiler")
    src = Path(hip.__file__).with_name("transformer.hip").read_text()
    init = src[src.index("struct HipLoopState"):src.index("// A null metadata pointer")]
    advance = src[src.index("__global__ void hip_loop_advance"):src.index("// Diagnostic path:")]
    context = src[src.index("struct Context {"):src.index("// Each wave rotates")]
    code = """
#include <cassert>
#include <cstddef>
#define __global__
#define __device__
struct Index { int x; } blockIdx{}, threadIdx{}, blockDim{256};
""" + init + advance + context + """
int main() {
    HipLoopConfig cfg{4, 10, 8, 2, 9};
    HipLoopState s[4]{};
    int cursor = 2, tokens[]{1,2,3,9}, selected[]{9,4,7,8}, bad[]{0,1,0,0};
    int out[4]{}, history[8]{};
    for (int i=0; i<4; ++i) {
        threadIdx.x = i;
        hip_loop_init(s, &cursor, tokens, cfg);
    }
    Context ctx{1, 1, 1, 8, 0, nullptr, s};
    assert(ctx.position(3) == -1 && ctx.position(2) == 2);
    for (int j=0; j<4; ++j) {
        for (int i=0; i<4; ++i) {
            threadIdx.x = i;
            hip_loop_advance(s, selected, bad, tokens, out, history, cfg);
        }
        selected[0] = 5;
        selected[2] = 6;
    }
    assert(s[0].steps == 1 && s[0].cursor == 3 && tokens[0] == 9 && !history[4]);
    assert(s[1].steps == 0 && s[1].nonfinite && tokens[1] == 2 && !out[1]);
    assert(s[2].steps == 2 && history[2] == 7 && history[6] == 6);
    assert(tokens[3] == 9 && !out[3]);
    for (int i=0; i<4; ++i) assert(ctx.position(i) == -1);
    s[0] = {8,0,0,0};
    threadIdx.x = 0;
    hip_loop_advance(s, selected, bad, tokens, out, history, cfg);
    assert(s[0].done && s[0].cursor == 8 && tokens[0] == 9);
}
"""
    exe = tmp_path / "advance"
    subprocess.run([cxx, "-std=c++17", "-x", "c++", "-", "-o", exe],
                   input=code, text=True, check=True)
    subprocess.run([exe], check=True)


def test_kv_specialized_key_uses_page_contents(monkeypatch):
    from selkie.backends.cpu_sme import cpu58_ops as cpu
    monkeypatch.setattr(cpu._Plan, "__init__", lambda *a: None)
    monkeypatch.setattr(cpu._Plan, "_run", lambda *a: None)
    init = MagicMock()
    monkeypatch.setattr(cpu._Plan, "_init", init)
    x = np.ones((4, 16), np.float32)
    for specialized in (False, True):
        pages = np.array([1, 2], np.uint32)
        plan = cpu.KvGatherPlan(specialized=specialized)
        init.reset_mock()
        plan.run(x, x, pages)
        plan.run(x, x, pages.copy())
        pages[0] = 3
        plan.run(x, x, pages)
        assert init.call_count == 1 + int(specialized)


def test_arena_permissions_and_exact_half_budget():
    size = 48 + 76*64
    with GatherReducePlan.compile([0]*64, source_blocks=1, expected_reuse=160,
                                  l1i_bytes=2*size, require_jit=jit_available()) as plan:
        if plan.using_jit and platform.system() == "Linux":
            permissions = {line.split()[1] for line in Path("/proc/self/maps").read_text().splitlines()
                           if "memfd:selkie-jit" in line}
            assert {"rw-s", "r-xs"} <= permissions
            assert all("wx" not in p for p in permissions)
        with pytest.raises(AttributeError):
            plan.spec = replace(plan.spec, source_blocks=0)
