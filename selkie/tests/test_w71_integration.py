"""Wave 71 host integration across the real dispatch, solver and receipt boundaries."""
import ctypes as ct
from copy import deepcopy
from dataclasses import replace
import io
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.rocm_hip import graph_runner, learn, learn_probes, real_model as real, stage_open
from selkie.backends.rocm_hip import w71c_cert as cert
from selkie.contracts import VerificationError
from selkie.learn_math import Design
from selkie.lower import execution_plan as ep, w71a_solver, w71c_binding as binding
from selkie.lower.w71a_subbyte import certify_subbyte_tensor
from selkie.representation_contracts import ContractValidationError
from selkie.runtime.learn_calibration import admit_roof_channels
from selkie.runtime.learn_contracts import RoofRequest
from selkie.runtime.learn_fit import physical_priors
from selkie.tests import test_execution_plan as plans
from selkie.tests.test_rocm_hip import _HOST_HIP
from selkie.tests.test_w67b_hip import DATA, DIGEST, Replay, host_bridge
from selkie.tests.test_w71c_binding import MOE, _session, _weights


HIP = Path(real.__file__).parent
CAPS = graph_runner._workload_capabilities(
    (HIP / "gfx942_kernels.hip").read_text() + (HIP / "transformer.hip").read_text())
BRIDGE = graph_runner._patch_workload_query_source(learn_probes.ROCM_LEARN_PROBES_SOURCE)


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    """Compile the query bridge through its last return, omitting event collection."""
    compiler = shutil.which("g++")
    if not compiler or not sys.platform.startswith("linux"):
        pytest.skip("Linux g++ required for HIP host dispatch")
    root = tmp_path_factory.mktemp("host")
    stub = root / "hip"
    stub.mkdir()
    (stub / "hip_fp16.h").touch()
    (stub / "hip_runtime.h").write_text(_HOST_HIP + """
#define __forceinline__ inline
struct hipFuncAttributes { size_t localSizeBytes, sharedSizeBytes; int numRegs, maxThreadsPerBlock; };
HIP_STUB(hipFuncGetAttributes)
HIP_STUB(hipOccupancyMaxActiveBlocksPerMultiprocessor)
""")
    # Compare resolved function addresses, including all template arguments.
    source = BRIDGE.split("struct HipWindow {")[0] + r"""
extern "C" const char *selection() {
#define MATCH(...) if (selected_kernel == reinterpret_cast<const void *>(__VA_ARGS__)) return #__VA_ARGS__
    MATCH(q4_vec_v2<4,false,false,uint16_t,__half,true>);
    MATCH(q4_g64_gemv_m4_flat<2,false,true>);
    MATCH(q4_g64_gemv_m4_flat<2,true,true>);
    MATCH(q4_g64_gemv_m4<64,2,true>);
    MATCH(q4_m4_split_reduce);
    MATCH(q4_g64_mfma_finite_dual<64>);
    MATCH(q4_g64_mfma_finite_gemm<64,32,true,__half>);
    MATCH(q4_split_reduce);
    return "unknown";
}
"""
    so = root / "query.so"
    subprocess.run([compiler, "-std=c++17", "-shared", "-fPIC", "-DSELKIE_QUERY_WORKLOAD",
                    "-I", root, "-I", HIP, "-x", "c++", "-", "-o", so], input=source,
                   text=True, check=True)
    lib = ct.CDLL(str(so))
    lib.selection.restype = ct.c_char_p
    lib.launch.argtypes = [ct.c_char_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int]
    driver = object.__new__(graph_runner.LiveHipGraphDriver)
    driver.learn_workload = driver.kernels = lib
    driver._capturing, driver._kernel_flags, driver.stream = False, (), None
    driver.lib = SimpleNamespace(hipGetErrorString=lambda rc: b"invalid host dispatch")
    return driver


def test_real_workload_resource_query_masks(native, monkeypatch):
    for key in ("GFX942_Q4_M4_MODE", "GFX942_Q4_M4_MFMA", "GFX942_Q4_M4_STREAM"):
        monkeypatch.delenv(key, raising=False)
    assert BRIDGE == learn_probes.ROCM_LEARN_PROBES_SOURCE
    m4 = [4, 4096, 4096, 1, 1]
    for op, dims, mask, index, symbol in (
        ("gemv_bf16", m4, 0, 0, "q4_vec_v2<4,false,false,uint16_t,__half,true>"),
        ("gemv_bf16", m4, 8, 0, "q4_g64_gemv_m4_flat<2,false,true>"),
        ("gemv_dual", m4, 72, 0, "q4_g64_gemv_m4_flat<2,true,true>"),
        ("gemv_m4_split", m4 + [0, 4], 8, 0, "q4_g64_gemv_m4<64,2,true>"),
        ("gemv_m4_split", m4 + [0, 4], 8, 1, "q4_m4_split_reduce"),
        ("mfma_finite_dual", [64, 4096, 4096, 1, 1], 72, 0, "q4_g64_mfma_finite_dual<64>"),
        ("mfma_finite_split", [64, 2048, 4096, 2, 1, 0, 6432, 4], 8, 0,
         "q4_g64_mfma_finite_gemm<64,32,true,__half>"),
        ("mfma_finite_split", [64, 2048, 4096, 2, 1, 0, 6432, 4], 8, 1, "q4_split_reduce"),
    ):
        provenance = {}
        words = dims + [0] * (15 - len(dims)) + [index]
        attrs = native.query_kernel_attrs("q4_g64_" + op, 2, words, 0, provenance=provenance,
                                          interleaved=False if not mask else None)
        assert attrs.block_threads == 256 and provenance["null_ptr_mask"] == mask
        assert native.kernels.selection().decode() == symbol
    # Bit zero really nulls the required input, even when offset 3 is also null.
    with pytest.raises(RuntimeError, match="unavailable"):
        native.query_kernel_attrs("q4_g64_gemv_bf16", 2, m4, 0, null_ptr_mask=9)


def _native_session(native, model, batch, prefix, **options):
    calls = {}
    def launch(op, pointers, dims, *args):
        native.launch(op, pointers, dims, *args)
        calls[op] = (pointers, dims)

    driver = SimpleNamespace(launch=launch, fill=lambda *args: None)
    weights = options.pop("weights", None) or _weights(model)
    session = real.Session(driver, lambda n: 256, weights, batch, prefix,
                           capabilities=CAPS, w71_binding=True, **options)
    return session, calls


@pytest.mark.parametrize("batch,prefix", [(1, 65535), (16, 4096), (64, 1023), (64, 1024)])
def test_moe_prefill_router_boundary(native, batch, prefix):
    cfg = binding.W71BindingConfig(enabled=True, use_fused_moe_router=True)
    session, calls = _native_session(native, MOE, batch, prefix, w71_config=cfg)
    for prefill in (True, False):
        calls.clear()
        session.forward(prefill)
        rows = batch * (prefix if prefill else 1)
        fused = rows <= 65535
        router = "moe_router_topk_fused" if fused else "moe_router_topk"
        phase = "prefill" if prefill else "decode"
        region = session.moe_bindings[f"{phase}.0.gate"]
        assert region.router_kernel == router and calls[router][1][0] == rows
        assert region.fusion.intermediate_bytes == (8 * rows * session.w.shape.experts if fused else 0)
        assert region.fusion.serial_drain_us == (1.0005 if fused else 0.)
        assert (region.fusion.net_savings_us > 0) == fused


def _packet(collector):
    backend = learn.RocmLearningBackend(collector=collector)
    request = RoofRequest(backend.identity().key.digest, DIGEST, backend.probe_source_digest,
                          "selkie.learn.roof.v2", ("bw",), cold_proof=backend.cold_proof,
                          arena_bytes=backend.arena_bytes)
    return backend.calibration_packet(request, deadline_ns=2**63 - 1)


def _check_bandwidth(packet, inner):
    rows = packet.training + packet.validation
    assert len(rows) == 33
    for row in rows:
        attrs = row.static_attrs
        assert attrs["inner_rows"] == inner and attrs["launches"] == 1
        key = f'bw_{attrs["read_bytes"] >> 20}_{attrs["write_bytes"] >> 20}'
        assert row.raw_us == tuple(DATA["blocks"][int(attrs["block_id"])][key])
        assert attrs["batch_us"] == tuple(t * inner for t in row.raw_us)


def test_rotating_grid_and_event_cleanup(host_bridge):
    source = learn_probes.ROCM_LEARN_PROBES_SOURCE
    for op in ("read", "write", "copy", "mixed"):
        assert f"selkie_hip_stream_{op}<<<launch_grid,256,0,s>>>" in source
    assert "first_wave_checksum(final_offset+wb/16, (rb-wb)/16, launch_grid)" in source
    assert host_bridge.exercise_read_grid(2432, 4) == 608
    assert host_bridge.exercise_read_grid(2432, 1) == 2432
    assert host_bridge.exercise_read_grid(1, 4) == 1


def test_turnaround_block_median_and_spread():
    def fit(taus):
        d = Replay()

        def sweep(stream, src, dst, sink, grid, arena, rb, wb, cursor, warmups, repeats, inner, times):
            block = d.calls.get((rb, wb), 0)
            d.calls[rb, wb] = block + 1
            us = 1.9 + rb / 4200e3 + wb / 4400e3 + min(rb, wb) * taus[block] / 1e9
            times[:] = [us * inner] * repeats
            return 0

        d.selkie_hip_bw_sweep_rotating = sweep
        backend = learn.RocmLearningBackend(collector=d)
        identity = backend.identity()
        design = Design(key_digest=identity.key.digest, physical_priors=physical_priors(identity.profile))
        request = RoofRequest(identity.key.digest, design.design_digest, backend.probe_source_digest,
                              "selkie.learn.roof.v2", ("bw",), cold_proof=backend.cold_proof,
                              arena_bytes=backend.arena_bytes)
        packet = backend.calibration_packet(request, deadline_ns=2**63 - 1)
        return admit_roof_channels(packet, identity=identity, request=request, design=design)

    # Fixed directional rates isolate ~12% turnaround jitter from ~1% RW spread.
    stable = fit((47., 50., 53.))
    assert stable.bw_accepted, stable.decisions
    assert stable.rw_turnaround_us_per_gb == pytest.approx(50.)
    assert fit((47., 50., 110.)).decisions[0].reasons == ("BLOCK_SPREAD",)


def test_rotating_calibration_host_driver():
    d = Replay()
    cursors = []

    def sweep(stream, src, dst, sink, grid, arena, rb, wb, cursor, warmups, repeats, inner, times):
        assert stream == d.stream and grid == 8 * d.device["multiProcessorCount"]
        assert inner == 4 and repeats == 15 and warmups == max(6, arena // max(rb, wb))
        assert cursor == (cursors[-1] if cursors else 0)
        cursors.append(cursor + warmups + repeats * inner)
        return d._emit(f"bw_{rb >> 20}_{wb >> 20}", times, inner)

    d.selkie_hip_bw_sweep_rotating = sweep
    d.selkie_hip_bw_sweep = lambda *args: pytest.fail("unexpected legacy retry")
    _check_bandwidth(_packet(d), 4)
    assert len(cursors) == 33
    d.selkie_hip_bw_sweep_rotating = lambda *args: -5
    with pytest.raises(RuntimeError, match="verification failed"):
        _packet(d)
    assert not d.allocations


def test_legacy_calibration_collector():
    _check_bandwidth(_packet(Replay()), 1)
    d = Replay()
    d.selkie_hip_bw_sweep = lambda *args: -5
    with pytest.raises(RuntimeError, match="verification failed"):
        _packet(d)
    assert not d.allocations


def test_independent_reference_fail_closed():
    verify = cert.verify_independent_reference_parity
    x, ids = [[0., 1.], [0., 1.]], [1, 1]
    with pytest.raises(ValueError, match="self-reference"):
        verify(x, x, ids, ids)
    for invalid in ([-1, 1], [999, 1], [0, 1], [True, True]):
        for a, b in ((invalid, ids), (ids, invalid)):
            with pytest.raises(ValueError):
                verify(x, deepcopy(x), a, b, require_exact_greedy=False)
    check = cert.certify_quality_sanity_with_reference
    item = dict(logits=x, token_ids=ids)
    ref = dict(batches={"1": {"a": item}, "4": {"a": item}})
    target = deepcopy(ref)
    for digest in (None, "", "  ", "same"):
        with pytest.raises(ValueError):
            verify(x, deepcopy(x), ids, ids, candidate_digest="same", reference_digest=digest)
        with pytest.raises(ValueError):
            check(target, ref, candidate_digest="same", reference_digest=digest)
    with pytest.raises(ValueError):
        check(ref, ref)
    for sizes in ((1, 4, 16), {1: ("a",), 4: ("a", "b")}):
        with pytest.raises(ValueError, match="coverage"):
            check(target, ref, expected_batches=sizes)
    for key, value in (("token_ids", [999, 999]), ("token_ids", [0, 0]), ("logits", x[:1])):
        bad = deepcopy(target)
        bad["batches"]["4"]["a"][key] = value
        for a, b in ((bad, ref), (ref, bad)):
            with pytest.raises(ValueError):
                check(a, b)
    assert check(target, ref, expected_batches=(1, 4), candidate_digest="hip",
                 reference_digest="external")["zero_zero_mbpb_claim_admitted"]
    target["batches"]["1"]["a"]["logits"][0][0] = .02
    result = check(target, ref, max_kl_mbpb=1.)
    assert result["release_gate_passed"] and not result["zero_zero_mbpb_claim_admitted"]


def test_live_reference_all_tokens_and_rows(tmp_path):
    prompt = np.arange(8, dtype=np.int32).reshape(4, 2)
    ref = np.zeros((16, 4, 8), np.float32)
    ref[:, :, 1] = 1
    path = tmp_path / "ref.npz"
    np.savez(path, model="tiny", tokenizer_digest="tokenizer", quant="q4_g64", lm_head_bf16=False,
             reference_digest="external", prompt_ids_4=prompt, token_ids_4=ref.argmax(-1), logits_4=ref)
    spec = (path, "tiny", "tokenizer", False)
    with pytest.raises(ValueError, match="prompts mismatch"):
        real._reference_options(spec, prompt[::-1])
    options = real._reference_options(spec, prompt)
    scores = ref.copy()
    step = 0

    def replay():
        nonlocal step
        step += 1

    def download(ptr, size, dtype=np.float32):
        if ptr == session.logits:
            assert size == (4, 8)
            return scores[step]
        if ptr == session.out:
            return scores[step].argmax(-1).astype(dtype)
        return np.zeros(size, dtype)

    driver = SimpleNamespace(download=download, launch=lambda *args: None)
    shape = replace(real.MODELS["Qwen3-8B"], vocab=8)
    weights = SimpleNamespace(shape=shape, variant=2, q4=False)
    session = real.Session(driver, int, weights, 4, 2)
    for drift in (False, True):
        step = 0
        if drift:
            scores[15, 3, 0] = .2
        record, _ = session.parity(SimpleNamespace(replay=replay), **options)
        result = record["independent_reference"]
        assert result["tokens"] == 64
        assert result["passed"] == result["zero_zero_mbpb_claim_admitted"] == (not drift)


def test_real_solver_without_monkeypatch():
    queries = []
    def trace(frame, event, arg):
        if event == "call" and frame.f_code is w71a_solver.solve_launch_geometry.__code__:
            queries.append(frame.f_locals["query"])

    previous = sys.getprofile()
    try:
        sys.setprofile(trace)
        session, calls = _session(MOE, 64, caps=CAPS, w71_binding=True)
    finally:
        sys.setprofile(previous)
    assert {q.op_kind for q in queries} == {"dense_gemm", "moe_grouped_gemm", "flash_decode"}
    bound = session.q4_bindings["decode.0.o"]
    query = next(q for q in queries if q.bindings_digest == bound.q4_launch.bindings_digest)
    assert query.link_q4_launch and query.q4_launch is None
    winner, _ = w71a_solver.solve_launch_geometry_detailed(query, "mi300x_gfx942")
    assert winner.candidate_id == "64x32_s4_xcd"
    assert winner.geometry.q4_launch_key == bound.geometry.q4_launch_key == bound.q4_launch.cache_key()
    assert winner.workspace_bytes == bound.workspace_bytes == session.q4_partial_bytes
    assert bound.dispatch_kernel == "q4_g64_mfma_finite_split"
    assert calls[bound.dispatch_kernel][1][6:8] == [6432, 4]


@pytest.mark.parametrize("model", real.MODELS)
@pytest.mark.parametrize("batch", [1, 4, 16, 64])
@pytest.mark.parametrize("mfma", [0, 1])
@pytest.mark.parametrize("finite", [False, True])
def test_dispatch_matrix(native, monkeypatch, model, batch, mfma, finite):
    monkeypatch.delenv("SELKIE_W71_FUSED_ROUTER", raising=False)
    monkeypatch.setenv("W71B_ATTN_MFMA", str(mfma))
    session, calls = _native_session(native, model, batch, 1024, weights=_weights(model, finite))
    attn = session.attn_binding
    moe = bool(session.w.shape.experts)
    flags = {1: 0, 4: 0, 16: 4, 64: mfma | (2 if moe else 0)}[batch]
    assert attn.dispatch_flags == flags
    assert attn.reduce_kernel == {1: "attn_reduce_coop", 4: "attn_reduce_coop",
                                  16: "attn_reduce_coop", 64: "none"}[batch]
    combined = batch in (1, 4, 16) or flags != 0
    for guarded in (False, True):
        calls.clear()
        session.forward(False, loop=(256, 512, 768) if guarded else None)
        if guarded:
            key = "hip_loop_attention_w71b" if combined else "hip_loop_attention"
        else:
            key = "gqa_decode_attn_w71b_bf16" if combined else "gqa_decode_attn_bf16"
        assert calls[key][1][8:] == ([flags] if combined else [])
        proj = session.q4_bindings["decode.0.o"]
        assert proj.dispatch_kernel in calls
        assert proj.finite_dequant_active == (finite and batch >= 16)
        assert any("_finite" in name for name in calls) == (finite and batch >= 16)
        if moe:
            router = calls["moe_router_topk"]
            assert router[0][4] == (None if guarded else session.routes)
            assert ("moe_bf16_grouped_finite" in calls) == (finite and batch >= 16)


def test_router_environment_opt_in(monkeypatch):
    monkeypatch.setenv("SELKIE_W71_FUSED_ROUTER", "1")
    _, calls = _session(MOE, 1, caps=CAPS, w71_binding=True)
    assert "moe_router_topk_fused" in calls
    cfg = binding.W71BindingConfig(enabled=True)
    session, calls = _session(MOE, 1, caps=CAPS, w71_config=cfg)
    assert session.moe_bindings["decode.0.gate"].router_kernel == "moe_router_topk"
    assert "moe_router_topk" in calls


def test_explicit_toggles_and_b1_grid(monkeypatch):
    for enabled in (True, False):
        monkeypatch.setenv("W71B_ATTN_MFMA", str(int(not enabled)))
        cfg = binding.W71BindingConfig(enabled=True, use_mfma_flash_decode=enabled,
                                       use_fused_moe_router=False)
        session, calls = _session(MOE, 64, caps=CAPS, w71_config=cfg)
        assert bool(session.attn_binding.dispatch_flags & 1) == enabled
        assert "moe_router_topk" in calls
        assert session.moe_bindings["decode.0.gate"].fusion.net_savings_us == 0
    for one_col, width in (("0", 8), ("1", 4)):
        monkeypatch.setenv("GFX942_Q4_M1_1COL", one_col)
        session, _ = _session(MOE, 1, caps=CAPS, w71_binding=True)
        g = session.launch_geometries["decode.0.o"]
        assert g.waves * 304 * g.cu_fill_fraction == pytest.approx(session.w.shape.d / width)


@pytest.mark.parametrize("bias,scale", [(32768, 0), (65504, 0), (65520, 0), (0, 2200),
                                         (0, -2 ** -24), (9, -2184), (-9, 2185.1),
                                         (np.nan, 1), (1, np.inf), (-np.inf, 0)])
def test_subbyte_cross_certification(bias, scale):
    b, s = np.array([1., bias]), np.array([0., scale])
    proof = binding.verify_q4_finite_endpoints(s, b)
    if not np.isfinite(proof.max_endpoint_magnitude):
        with pytest.raises(ContractValidationError, match="nonfinite"):
            certify_subbyte_tensor(b, s, allow_repair=False)
        assert not proof.certified and proof.contract is None
        return
    tensor = certify_subbyte_tensor(b, s, allow_repair=False)
    assert not tensor.repaired_groups
    assert tensor.all_finite_certified == proof.certified
    assert tensor.max_endpoint == proof.max_endpoint_magnitude
    assert tensor.provenance_digest == tensor.summary_contract.provenance_digest == proof.metadata_digest
    if proof.certified:
        assert proof.contract == tensor.summary_contract


def test_bound_plan_workspace_and_transform():
    plan = plans._build(plans._epoch(0, plans.FillNode("clear", plans.SLAB, 0, 256)),
                        plans._epoch(1, plans.HEAD, plans.CHILD), plans._epoch(2, plans.OUTPUT), slab=True)
    session, _ = _session(MOE, 64, caps=CAPS, w71_binding=True)
    for bound in (session.q4_bindings["decode.0.o"], session.moe_bindings["decode.0.gate"]):
        q, g = bound.q4_launch, bound.geometry
        assert q.workspace_bytes > 0
        forged = replace(q, workspace_bytes=0)
        with pytest.raises(VerificationError, match="workspace"):
            ep.with_launch_geometries(plan, (("lm_head", replace(g, q4_launch_key=forged.cache_key())),),
                                      q4_launches={"lm_head": forged})
        attached = ep.with_launch_geometries(plan, (("lm_head", g),), q4_launches={"lm_head": q})
        rebuilt = attached.with_epochs(attached.epochs)
        assert rebuilt.q4_launches == {"lm_head": q} and rebuilt == attached
        ep.verify_execution_plan(rebuilt, q4_launches=rebuilt.q4_launches)
        new_head = replace(plans.HEAD, op_id="new_head")
        changed = attached.with_epochs((plan.epochs[0], plans._epoch(1, new_head, plans.CHILD), plan.epochs[2]))
        assert not changed.launch_geometries and not changed.q4_launches


def test_isolated_archive_profiles(tmp_path, monkeypatch):
    monkeypatch.setenv("SELKIE_W71_BINDING", "1")
    monkeypatch.setenv("W71B_ATTN_MFMA", "1")
    monkeypatch.setenv("SELKIE_W71_FUSED_ROUTER", "1")
    expected = "export SELKIE_W71_BINDING=1 W71B_ATTN_MFMA=1 SELKIE_W71_FUSED_ROUTER=1"
    assert expected in stage_open.script("dry", "pass4-cert")
    audit, payload = stage_open.build()
    assert audit["hits"] == 0
    root = tmp_path / "runtime"
    with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
        archive.extractall(root, filter="data")
    # -S skips all .pth files. Load only the NumPy dependency before removing
    # its distribution directory, so no installed selkie can satisfy imports.
    script = """
import sys
from pathlib import Path
sys.path.append(sys.argv[1])
import numpy
sys.path.pop()
import selkie
from selkie.backends.rocm_hip import real_model, graph_runner, live_cert, w71c_cert
from selkie.lower import w71c_binding as b, launch_geometry
root = Path(sys.argv[2])
assert all(Path(m.__file__).is_relative_to(root) for m in
           (selkie, real_model, graph_runner, live_cert, w71c_cert, b, launch_geometry))
cfg = b.W71BindingConfig(enabled=True)
q = real_model.build_q4_launch("decode.0.o", "q4_g64_mfma_gemm", 64, 2048, 4096,
                               variant=2, model_dim=2048, unified_split_k=True)
bound = b.bind_dense_q4_launch("o", q, batch=64, cu_count=304, config=cfg)
assert bound.workspace_bytes == 2097152 and bound.geometry.split_k == 4
assert b.normalize_q4_resource_query("q4_g64_gemv_dual", 2, [4,4096,4096,1,1]).dims[14] == 72
q = real_model.build_q4_launch("decode.0.gate", "moe_bf16_grouped", 64, 768, 2048,
                              variant=2, model_dim=2048, experts=128, top=8)
region = b.bind_moe_grouped_launch("gate", q, batch=64, cu_count=304, experts=128, top=8,
                                  d_model=2048, f_dim=768, config=cfg)
assert region.fusion.net_savings_us == 0
assert not {"torch", "mlx", "selkie.lower.hw_solver", "selkie.lower.w71a_solver"} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-B", "-S", "-c", script, Path(np.__file__).parents[1], root],
                   env={"PYTHONPATH": str(root)}, cwd=tmp_path, check=True)


@pytest.mark.parametrize("batch", [16, 64])
def test_moe_trace_complete_window(batch):
    fills = []
    driver = SimpleNamespace(fill=lambda *args: fills.append(args))
    s = real.Session(driver, int, _weights(MOE), batch, 1024, w71_binding=True, capabilities=CAPS)
    c = s.w.shape
    width = batch * c.top
    assert fills == [(s.routes, 4 * c.layers * s.capacity * width, 0xff)]
    start = s.prefix + real.WARMUP
    cursor = start + 2
    ids = np.full((c.layers, 2, width), -1, np.int32)
    def download(ptr, shape, dtype):
        if ptr == s.pos:
            return np.array([cursor], dtype)
        assert ptr == s.routes
        # Model the two completed steps without backing the entire cache.
        buf = np.full(shape, -1, dtype)
        buf[:, s.prefix:start] = 0
        buf[:, start:start + 2] = ids
        return buf

    driver.download = download
    with pytest.raises(ValueError, match="expert id"):
        s.route_trace_summary(start, 2)
    ids[:] = np.arange(width) % 4
    ids[0] = 0
    report = s.route_trace_summary(start)
    assert report["steps"] == 2 and report["total_routes_per_layer_step"] == width
    assert report["per_layer_unique_mean"] == (1.,) + (4.,) * (c.layers - 1)
    for cursor in (s.prefix, start + 1, s.capacity + 1):
        with pytest.raises(ValueError):
            s.route_trace_summary(start, 2)


def test_all_w71_gfx942_descriptors(tmp_path):
    hipcc = shutil.which("hipcc")
    if not hipcc:
        pytest.skip("hipcc unavailable for gfx942 device descriptors")
    query = tmp_path / "query.hip"
    query.write_text(BRIDGE)
    names = ("router_fused_w71b", "experts_grouped_finite_mfma", "gqa_decode_mfma_bf16",
             "dequantize_q4_g64_to_bf16_finite_vec", "q4_g64_mfma_finite_gemm",
             "q4_g64_mfma_finite_qkv", "q4_g64_mfma_finite_dual", "attn_reduce_coop",
             "q4_g64_gemv_m4", "q4_vec_2col", "moe_group_build", "gqa_cta_split")
    images = []
    for source in (HIP / "gfx942_kernels.hip", query):
        output = tmp_path / (source.stem + ".s")
        flags = ["-DSELKIE_QUERY_WORKLOAD"] if source == query else []
        subprocess.run([hipcc, "--offload-arch=gfx942", "--offload-device-only", "-O3", "-std=c++17",
                        *graph_runner._kernel_build_flags(), *flags, "-I", HIP, "-x", "hip", "-S",
                        source, "-o", output], check=True)
        desc = re.findall(r"\.amdhsa_kernel\s+(\S+)\s+(.*?)\.end_amdhsa_kernel", output.read_text(), re.S)
        kernels = {name for name, body in desc if any(token in name for token in names)}
        for token in names:
            assert any(token in name for name in kernels), token
        for name, body in desc:
            if name in kernels:
                assert re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", body), name
        images.append(kernels)
    assert images[0] == images[1]
