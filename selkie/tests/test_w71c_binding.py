"""CPU fixtures for Wave 71 host binding, query selection and certification."""
from dataclasses import replace
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.rocm_hip import graph_runner, learn_probes, real_model as real, stage_open
from selkie.backends.rocm_hip import w71c_cert as cert
from selkie.contracts import VerificationError
from selkie.lower import execution_plan as ep, hw_solver, w71c_binding as binding
from selkie.lower.launch_geometry import validate_launch_geometry
from selkie.numcheck.oracle import kl_metrics
from selkie.representation_contracts import CachePolicy, moe_group_workspace_bytes
from selkie.serve import quality_sanity
from selkie.tests import test_execution_plan as plans
from selkie.tests.test_quality_sanity import Faithful


MOE = "Qwen3-30B-A3B"
CAPS = frozenset({"mat_bf16_finite", "moe_group_build_warp_lds", "moe_router_topk_fused",
                  "attn_reduce_fast", "gqa_v2h4_s8", "gqa_cta_xcd", "gqa_decode_mfma_bf16"})


def _weights(model, finite=True):
    c = real.MODELS[model]
    q, kv = c.heads * c.hd, c.kv * c.hd

    def matrix(n, k):
        return real.Matrix(128, 256, n, k, finite, 5. if finite else None)

    layer = dict(pre=16, post=16, qw=16, kw=16, router=32,
                 q=matrix(q, c.d), k=matrix(kv, c.d), v=matrix(kv, c.d), o=matrix(c.d, q),
                 gate=matrix(c.f, c.d), up=matrix(c.f, c.d), down=matrix(c.d, c.f))
    return SimpleNamespace(shape=c, variant=2, q4=True, embed=16, norm=16, layers=[layer],
                           head=matrix(c.vocab, c.d))


def _session(model, batch, *, caps=(), weights=None, cus=304, **options):
    calls = []
    driver = SimpleNamespace(info=lambda: {"multiProcessorCount": cus},
                             launch=lambda *args: calls.append(args),
                             w71b_capabilities=lambda: frozenset(caps))
    session = real.Session(driver, int, weights or _weights(model), batch, 1024, **options)
    session.forward(False)
    return session, {op: (p, dims) for op, p, dims, *_ in calls}


@pytest.mark.parametrize("model", real.MODELS)
@pytest.mark.parametrize("batch", [1, 4, 16, 64])
@pytest.mark.parametrize("enabled,caps", [(False, CAPS), (True, frozenset()), (True, CAPS)])
def test_sessions(model, batch, enabled, caps, monkeypatch):
    monkeypatch.delenv("SELKIE_W71_BINDING", raising=False)
    monkeypatch.delenv("SELKIE_W71_FUSED_ROUTER", raising=False)
    for opt in ("GFX942_Q4_M4_MFMA", "GFX942_ATTN_M4_SPLITS", "GFX942_GQA_B4_T4"):
        monkeypatch.delenv(opt, raising=False)
    s, calls = _session(model, batch, caps=caps, w71_binding=True if enabled else None)
    c = s.w.shape
    active = enabled and bool(caps)
    assert s.w71_binding == enabled
    assert set(s.launch_geometries) == set(s.q4_launches) | {"decode.attn"}
    for name, launch in s.q4_launches.items():
        g = s.launch_geometries[name]
        validate_launch_geometry(g, topology=s.w71_config.topology)
        g.validate_q4_launch_match(launch)
        bound = (s.moe_bindings if launch.expert_count else s.q4_bindings)[name]
        assert bound.geometry == g and g.finite_certified
        stream = launch.m == 4 and launch.kernel_key.startswith("q4_g64_gemv_")
        assert g.cache_policy is (CachePolicy.STREAM_CS_NT if stream else CachePolicy.DEFAULT)
        # CAPS contains only a generic flag, without any finite dispatcher keys.
        assert not bound.finite_dequant_active
        assert bound.dispatch_kernel == launch.kernel_key
        assert bound.workspace_bytes == launch.workspace_bytes
        if launch.expert_count:
            assert g.op_kind == "moe_grouped_gemm" and not g.domain_swizzle
            assert not launch.grouped or g.bm >= 16
        else:
            assert g.domain_swizzle == ("mfma" in launch.kernel_key)
    with pytest.raises(TypeError):
        s.launch_geometries["x"] = None
    a = s.attn_binding
    assert a.geometry.op_kind == "flash_decode" and a.geometry.q4_launch_key is None
    assert a.geometry.split_k == 1 and a.split_kv == {1: 64, 4: 32, 16: 8, 64: 1}[batch]
    assert a.gqa_heads == (1 if batch == 1 else 2 if batch == 16 and not active else 4)
    assert (s.split_tmp or 0) == a.workspace_bytes == (
        0 if batch == 64 else 4 * batch * c.heads * s.splits * 132)
    assert a.reduce_kernel == ("none" if batch == 64 else "attn_reduce")
    assert a.geometry.domain_swizzle == bool(active and c.experts and batch == 64)
    assert a.attn_kernel == ("gqa_decode_attn_cta_xcd_bf16" if active and c.experts and batch == 64
                             else "gqa_decode_attn_bf16")
    assert a.attn_kernel in calls
    if batch == 1 and active:
        assert calls[a.attn_kernel][1][9] == 1
    if batch == 16:
        if active:
            assert calls[a.attn_kernel][1][7:9] == [8, 4]
        else:
            assert len(calls[a.attn_kernel][1]) == 8
    proj = s.q4_bindings["decode.0.o"]
    assert proj.geometry.split_k == (4 if batch >= 16 else 1)
    if batch == 64:
        assert (proj.geometry.bm, proj.geometry.bn) == (64, 32)
        grid = 4 * c.d // 32
        assert proj.geometry.waves == (grid + 303) // 304
        assert proj.geometry.cu_fill_fraction == grid / (304 * proj.geometry.waves)
    assert len(calls[proj.dispatch_kernel][1]) <= 8
    if c.experts:
        region = s.moe_bindings["decode.0.gate"]
        assert s.trace_routes and calls[region.router_kernel][0][4] == s.routes
        assert region.router_kernel == "moe_router_topk"
        assert region.fusion.alpha_drain == (1.727 if batch == 64 else 1.653)
        assert s.moe_work == moe_group_workspace_bytes(batch * 1024 * c.top, c.experts)
        if batch >= 16:
            assert s.q4_partial == 4 * (4 if enabled else 8) * batch * c.d
            assert (region.group_build_kernel == "moe_group_build_warp_lds") == active
            assert region.workspace_bytes == moe_group_workspace_bytes(batch * c.top, c.experts)
            if active:
                assert calls["moe_bf16_grouped"][1][8:] == [0, 1]
    receipt = s.geometry_receipt()
    assert receipt["geometries"]["decode.0.o"]["digest"] == proj.geometry.canonical_digest()
    assert receipt["geometry_digest"] == s.geometry_receipt()["geometry_digest"]
    json.dumps(receipt, allow_nan=False)


def test_solver_hook_and_config(monkeypatch):
    seen = []

    def solve(op, q4_launch, *, cu_count, fallback, **options):
        seen.append(op)
        assert cu_count == 256
        if q4_launch:
            fallback.validate_q4_launch_match(q4_launch)
        return replace(fallback, provenance_digest="a" * 64)

    monkeypatch.setattr(hw_solver, "solve_launch_geometry_v1", solve, raising=False)
    monkeypatch.setenv("SELKIE_W71_BINDING", "1")
    cfg = binding.W71BindingConfig(use_mfma_flash_decode=True, use_b1_b4_stream_nt=True)
    s, calls = _session(MOE, 64, caps=CAPS, w71_config=cfg, split_moe_o=False, cus=256)
    assert set(seen) == set(s.launch_geometries)
    assert "gqa_decode_mfma_bf16" in calls
    assert s.launch_geometries["decode.0.o"].provenance_digest == "a" * 64
    assert s.q4_launches["decode.0.o"].split_k == 4
    small, _ = _session(MOE, 4, w71_config=cfg, cus=256)
    assert small.launch_geometries["decode.0.o"].cache_policy is CachePolicy.STREAM_CS_NT
    default, _ = _session(MOE, 64, caps=CAPS, w71_binding=False, split_moe_o=False)
    assert default.q4_launches["decode.0.o"].split_k == 1
    assert not default.capabilities
    monkeypatch.setattr(hw_solver, "solve_launch_geometry_v1",
                        lambda fallback, **kw: replace(fallback, q4_launch_key="b" * 64)
                        if kw["q4_launch"] else fallback)
    with pytest.raises(ValueError, match="mismatch"):
        _session(MOE, 64)


def test_hardware_and_proof_gates():
    for count in (None, 0, -1, True, 0.5, "304"):
        assert binding.resolve_cu_count(SimpleNamespace(info=lambda: {"multiProcessorCount": count})) == 304
    assert binding.resolve_cu_count(fallback=44) == 44
    w = _weights(MOE)
    for key in ("k", "up"):
        w.layers[0][key] = replace(w.layers[0][key], finite_certified=False)
    s, calls = _session(MOE, 64, weights=w, caps=CAPS, cus=128, w71_binding=True)
    assert s.q4_launches["decode.0.o"].split_k == 1
    assert not s.q4_bindings["decode.0.q"].finite_dequant_active
    assert not s.moe_bindings["decode.0.gate"].finite_dequant_active
    assert calls["moe_bf16_grouped"][1][8:] == [0, 1]
    # P2-8: disabled binding preserves incumbent 304-CU dispatch even on 128-CU driver.
    incumbent, _ = _session(MOE, 64, cus=128, w71_binding=False)
    assert incumbent.cu_count == real.MI300X_CUS and incumbent.q4_launches["decode.0.o"].split_k == 4
    # P1-2: distinct kernel specializations and MoE options never share geometry digests.
    specialized = "q4_g64_mfma_finite_split"
    s_base, _ = _session(MOE, 64, caps=frozenset(), w71_binding=True)
    s_fin, calls = _session(MOE, 64, caps={specialized}, w71_binding=True)
    assert specialized in calls
    assert (s_base.launch_geometries["decode.0.o"].canonical_digest()
            != s_fin.launch_geometries["decode.0.o"].canonical_digest())
    s_moe_par, _ = _session(MOE, 64, caps={"moe_group_build_warp_lds"}, w71_binding=True)
    assert (s_base.launch_geometries["decode.0.gate"].canonical_digest()
            != s_moe_par.launch_geometries["decode.0.gate"].canonical_digest())
    # P2-11: Qwen3-30B B=64 fused QKV covers Q + K + V (4096 + 512 + 512 = 5120 -> 320 CTAs -> 2 waves).
    assert s_base.launch_geometries["decode.0.q"].waves == 2
    assert s_base.launch_geometries["decode.0.q"].cu_fill_fraction == pytest.approx(320 / 608)
    # P1-4: mutating fused operand after planning is rejected before dispatch.
    s_mut, _ = _session(MOE, 64, caps=CAPS, w71_binding=True)
    s_mut.w.layers[0]["k"] = replace(s_mut.w.layers[0]["k"], finite_certified=False)
    with pytest.raises(ValueError, match="operands changed"):
        s_mut.forward(False)
    s_mut2, _ = _session(MOE, 64, caps=CAPS, w71_binding=True)
    s_mut2.w.layers[0]["down"] = replace(s_mut2.w.layers[0]["down"], finite_certified=False)
    with pytest.raises(ValueError, match="operands changed"):
        s_mut2.forward(False)
    s, _ = _session(MOE, 64, caps=CAPS, w71_config=binding.W71BindingConfig(
        enabled=True, use_finite_dequant=False, use_unified_split_k=False), split_moe_o=False)
    assert not s.q4_bindings["decode.0.o"].finite_dequant_active and s.q4_partial is None


def test_combined_workload_dispatch():
    discover = graph_runner._workload_capabilities
    assert not discover('is("check_finite") || is("moe_bf16_grouped")')
    caps = discover("""
        is("q4_g64_mfma_finite_split") || is("q4_g64_mfma_finite_qkv")
        is("gqa_decode_attn_w71b_bf16") || is("moe_router_topk_fused")
        is("moe_bf16_grouped_finite") || is("q4_g64_gemv_bf16_stream")
        int s_wave_counts[4][257];
    """)
    cfg = binding.W71BindingConfig(enabled=True, use_b1_b4_stream_nt=True, use_fused_moe_router=True)
    for batch, flags in ((1, 0), (16, 4), (64, 2)):
        s, calls = _session(MOE, batch, caps=caps, w71_config=cfg)
        assert calls["gqa_decode_attn_w71b_bf16"][1][8:] == [flags]
        assert "moe_router_topk_fused" in calls
        if batch == 1:
            assert "q4_g64_gemv_bf16_stream" in calls
        else:
            assert "q4_g64_mfma_finite_split" in calls and "q4_g64_mfma_finite_qkv" in calls
            assert "moe_bf16_grouped_finite" in calls
            assert s.moe_bindings["decode.0.gate"].group_build_kernel == "moe_group_build_warp_lds"
    s, calls = _session(MOE, 64, caps=caps, w71_config=replace(cfg, use_mfma_flash_decode=True))
    assert calls["gqa_decode_attn_w71b_bf16"][1][8:] == [3]
    assert s.attn_binding.gqa_heads == 8


def _bf16(values):
    return (np.asarray(values, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def test_affine_endpoints_and_bf16_packing():
    check = binding.verify_q4_finite_endpoints
    good = check(2184., -9.)
    assert good.certified and good.max_endpoint_magnitude == 32751.
    assert good.contract.admit_branchless_finite and good.contract.extraction_kind == "native_cvt"
    assert check(np.array([[2184., -9.]], np.float32)) == good
    assert check(2185., -9., round_fp16=False).max_endpoint_magnitude == 32766.
    bad = check([[0., 1.], [2186., -9.]])
    assert not bad.certified and bad.contract is None and bad.max_endpoint_magnitude == 32781.
    # P2-10: q4_g64 metadata rounds to FP16 on device (2185.1 -> FP16 2186 -> 32781 > 32768).
    assert not check(2185.1, -9.).certified
    assert check(np.float16(0), -32768).certified
    for val in (np.inf, -np.inf, np.nan):
        assert not check(val, 0).certified and not check(1, val).certified
        with pytest.raises(ValueError):
            check(1, val, strict=True)
    with pytest.raises(ValueError):
        check(2186, -9, strict=True)
    pack = binding.verify_bf16_pack_finite_endpoints
    edge = _bf16([-9.] * 63 + [32768.])
    assert not pack(edge).certified and pack(edge).worst_scale_f16 == 2186.
    assert pack(_bf16([0.] * 63 + [1.e-11])).worst_scale_f16 == 2.**-24
    assert not pack(_bf16([np.nan] + [0.] * 63)).certified
    proof = pack(_bf16(np.arange(128) % 16))
    assert proof.certified and proof.group_count == 2
    assert proof.metadata_digest == check([[1, 0], [1, 0]]).metadata_digest


def test_weights_aggregate_expert_proof():
    shape = real.Shape("tiny", 1, 64, 64, 1, 64, heads=1, hd=64, experts=2, top=1)
    def view(name):
        if "norm" in name:
            return np.zeros(64, np.uint16)
        if name.endswith("mlp.gate.weight"):
            return np.zeros((2, 64), np.uint16)
        result = np.zeros((64, 64), np.uint16)
        if "experts.1.gate_proj" in name:
            result[0, :2] = _bf16([-9, 32768])
        return result

    def noop(*args):
        pass

    driver = SimpleNamespace(alloc=int, write=noop, call=noop, sync=noop, stream=1, launch=noop,
                             fill=noop, free=noop, verify_zero_u64=lambda *_: 0)
    receipt = {}
    w = real.Weights(driver, int, SimpleNamespace(get_tensor_view=view), shape, "q4_g64", 2, receipt)
    summary = receipt["q4_finite_cert"]
    assert not summary["certified"] and summary["certified_matrices"] == 7
    assert w.layers[0]["gate"].finite_max_endpoint == summary["max_endpoint_magnitude"] == 32781.
    assert not w.layers[0]["gate"].finite_certified and w.head.finite_certified


@pytest.mark.parametrize("op,mode,mask", [
    ("gemv_bf16", 1, 8), ("gemv_m4_split", 1, 8), ("2col", 1, 8),
    ("gemv_dual", 1, 72), ("mfma_dual", 1, 72), ("mfma_gemm", 2, 8),
    ("mfma_finite_dual", 1, 72), ("mfma_finite_split", 2, 8),
    ("mfma_split", 2, 8), ("mfma_gemm", 1, 0), ("gemv_qkv", 4096, 0),
])
def test_query_mask(op, mode, mask):
    spec = binding.normalize_q4_resource_query("q4_g64_" + op, 2, [4, 4096, 4096, mode, 1])
    assert spec.null_ptr_mask == spec.dims[14] == mask
    assert spec.interleaved == bool(mask)


def test_workload_query(monkeypatch):
    monkeypatch.delenv("GFX942_Q4_M4_MODE", raising=False)
    monkeypatch.delenv("GFX942_Q4_M4_MFMA", raising=False)
    op = "q4_g64_gemv_bf16"
    dims = [4, 4096, 4096, 1, 1] + [0] * 10 + [7]
    normalize = binding.normalize_q4_resource_query
    assert normalize(op, 2, dims, interleaved=False).specialization_id == "q4_g64_gemv_m4_noninterleaved"
    assert normalize(op, 2, [1, 4096, 4096, 1]).specialization_id == "q4_g64_gemv_m1_interleaved"
    assert normalize(op, 1, dims).null_ptr_mask == 0
    with pytest.raises(ValueError):
        normalize("q4_g64_gemv_dual", 2, dims, null_ptr_mask=8)
    patch = graph_runner._patch_workload_query_source
    text = patch(learn_probes.ROCM_LEARN_PROBES_SOURCE)
    assert patch(text) == text and "dims[14]" in text
    assert text.index("dims[14]") < text.index("launch(op, nullptr, p, dims")
    assert "p[i] = nullptr" in text and "dims[15]" in text
    shorthand = "if (dims[14] & 1) p[3] = p[6] = nullptr; selected_index = dims[15];"
    assert "p[i] = nullptr" in patch(shorthand) == patch(patch(shorthand))

    def query(name, variant, words, threads, shared, out):
        assert name == op.encode() and (words[14], words[15]) == (8, 7)
        out._obj.regs = 64
        out._obj.valid_mask = learn_probes.VALID_REGS
        return 0

    driver = object.__new__(graph_runner.LiveHipGraphDriver)
    driver._capturing, driver.kernels, driver._kernel_flags = False, None, ()
    driver.learn_workload = SimpleNamespace(selkie_hip_kernel_attrs=query, _kernel_flags=())
    provenance = {}
    attrs = driver.query_kernel_attrs(op, 2, dims, 256, provenance=provenance, image_digest="c" * 64)
    assert attrs.regs == 64 and dims[14] == 0
    assert provenance["specialization_id"] == "q4_g64_gemv_m4_interleaved_2col"
    assert provenance["null_ptr_mask"] == 8
    driver._kernel_flags = ("-DOTHER",)
    with pytest.raises(ValueError, match="flags"):
        driver.query_kernel_attrs(op, 2, dims, 256)
    assert driver.w71b_capabilities() == frozenset()
    driver.kernels = SimpleNamespace(mat_bf16_finite=object())
    assert driver.w71b_capabilities() == {"mat_bf16_finite"}


@pytest.mark.parametrize("batch", [1, 4, 16, 64])
def test_route_trace_window(batch):
    s, _ = _session(MOE, batch)
    c = s.w.shape
    width = batch * c.top
    ids = np.zeros((c.layers, 2, width), np.int32)
    ids[:, 1] = np.arange(width) % 2
    options = dict(experts=c.experts, layers=c.layers, d_model=c.d, f_dim=c.f, batch=batch, top=c.top)
    report = cert.summarize_moe_route_trace(ids, **options)
    assert report.unique_mean == report.unique_p50 == 1.5 and report.unique_max == report.unique_p95 == 2
    assert report.per_layer_unique_mean == (1.5,) * c.layers
    assert report.total_routes_per_layer_step == width
    assert report.compulsory_moe_bytes_per_step == 1.5 * c.layers * 3 * c.d * c.f * 9 / 16
    for bm, total in ((16, report.tiles_bm16), (8, report.tiles_bm8)):
        assert total == c.layers * ((width + bm - 1) // bm + 2 * ((width // 2 + bm - 1) // bm))

    def download(ptr, shape, dtype):
        if ptr == s.pos:
            return np.array([1029], dtype)
        assert ptr == s.routes
        result = np.full(shape, -1, dtype)
        result[:, 1027:1029] = ids
        return result

    s.driver.download = download
    assert s.route_trace_summary(1027, 2) == report.to_dict()
    for bad in (ids[:, 0], ids[:, :, :-1], ids - 1, ids + c.experts):
        with pytest.raises(ValueError):
            cert.summarize_moe_route_trace(bad, **options)
    disabled, calls = _session(MOE, batch, trace_routes=False)
    assert disabled.routes is None and calls["moe_router_topk"][0][4] is None
    with pytest.raises(ValueError):
        disabled.route_trace_summary()


def test_independent_parity():
    verify = cert.verify_independent_reference_parity
    x = np.array([[0., 1.], [0., 1.]])
    ids = [1, 1]
    for logits, tokens in ((None, ids), (x, None)):
        with pytest.raises(ValueError, match="reference"):
            verify(x, logits, ids, tokens)
    exact = verify(x, x.copy(), ids, ids)
    assert exact.exact_zero_kl and exact.can_claim_zero_zero_mbpb
    changed = x.copy()
    changed[1, 0] += .004
    result = verify(changed, x, ids, ids)
    peak = kl_metrics(changed[1], x[1])["kl_mbpb"]
    assert result.reference_present and result.passed and not result.exact_zero_kl
    assert result.display_kl_mbpb == "0.00 mBPB" and result.can_claim_zero_zero_mbpb
    assert result.per_token_kl_mbpb == (0., peak) and result.raw_max_kl_mbpb == peak
    assert result.raw_mean_kl_mbpb == peak / 2
    assert not verify(changed, x, ids, ids, max_kl_mbpb=peak).passed
    changed[1, 0] = .012
    high = verify(changed, x, ids, ids)
    assert high.raw_mean_kl_mbpb < .005 <= high.raw_max_kl_mbpb and not high.passed
    # P1-6: relaxed caller threshold or disabled greedy check cannot admit public 0.00 mBPB claim.
    relaxed = verify(changed, x, ids, ids, max_kl_mbpb=0.02)
    assert relaxed.passed and not relaxed.can_claim_zero_zero_mbpb
    other = np.array([[0., 1.], [1., 0.]])
    mismatch = verify(x, other, ids, [1, 0])
    assert not mismatch.passed and mismatch.first_mismatch_pos == 1
    assert not verify(x, other, ids, [1, 0], require_exact_greedy=False).can_claim_zero_zero_mbpb
    for bad_lim in (0.0, -0.001, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="max_kl_mbpb"):
            verify(x, x, ids, ids, max_kl_mbpb=bad_lim)
    receipt = cert.build_w71c_cert_receipt(
        model_name=MOE, batch=1, prefix=1024, geometry_receipt={}, parity_report=result,
        finite_cert=binding.verify_q4_finite_endpoints(np.inf, 0))
    assert json.loads(json.dumps(receipt, allow_nan=False)) == receipt


def test_quality_reference_gate():
    run = cert.certify_quality_sanity_with_reference
    with pytest.raises(ValueError, match="reference"):
        run(None, None)
    ref = quality_sanity.build_reference_receipt(Faithful())
    row = ref["batches"]["4"]["prose"]
    row["logits"][0][0] = .1
    low = run(Faithful(), ref)
    assert low["checks"]["parity"]["reference_present"]
    assert low["zero_zero_mbpb_claim_admitted"] and 0 < low["raw_kl_mbpb"] < .005
    row["logits"][0][0] = .8
    high = run(Faithful(), ref)
    assert high["raw_kl_mbpb"] >= .005 and not high["zero_zero_mbpb_claim_admitted"]
    assert not high["release_gate_passed"]
    # P1-6: relaxed threshold passes gate but NEVER admits the 0.00 mBPB public claim.
    relaxed = run(Faithful(), ref, max_kl_mbpb=1.0)
    assert relaxed["release_gate_passed"] and not relaxed["zero_zero_mbpb_claim_admitted"]
    # P1-7: truncated reference logits must be rejected.
    truncated = json.loads(json.dumps(ref))
    truncated["batches"]["4"]["prose"]["logits"] = truncated["batches"]["4"]["prose"]["logits"][:1]
    with pytest.raises(ValueError, match="truncated"):
        run(Faithful(), truncated)


def test_plan_attachment_and_legacy_digest():
    epochs = (plans._epoch(0, plans.FillNode("clear", plans.SLAB, 0, 256)),
              plans._epoch(1, plans.HEAD, plans.CHILD), plans._epoch(2, plans.OUTPUT))
    plan = plans._build(*epochs, slab=True)
    assert plan.plan_digest == "a1cc7c9d7e629a891b896df84bc8d5f7bcdf755522c8fe8aeeba65031ce20d7c"
    session, _ = _session(MOE, 64)
    q = session.q4_bindings["logits.head"]
    pairs = (("lm_head", q.geometry), ("child_logits", session.attn_binding.geometry))
    q4_map = {"lm_head": q.q4_launch}
    attached = ep.with_launch_geometries(plan, pairs, q4_launches=q4_map)
    rebuilt = plans._build(*epochs, slab=True, launch_geometries=pairs[::-1], q4_launches=q4_map)
    assert attached.plan_digest == rebuilt.plan_digest
    assert attached.plan_digest != plan.plan_digest
    assert attached.kernel_cache_key("lm_head") != plan.kernel_cache_key("lm_head")
    assert attached.kernel_cache_key("direct") == plan.kernel_cache_key("direct")
    ep.verify_execution_plan(attached, q4_launches=q4_map)
    # P1-1: Q4-bound plans require matching q4_launches; no fabricated keys, missing maps,
    # unmatched entries, or batch mismatches.
    with pytest.raises(VerificationError):
        ep.verify_execution_plan(attached)
    with pytest.raises(VerificationError):
        ep.verify_execution_plan(attached, q4_launches={})
    with pytest.raises(VerificationError):
        ep.verify_execution_plan(attached, q4_launches={"lm_head": session.q4_launches["decode.0.o"]})
    with pytest.raises(VerificationError):
        ep.verify_execution_plan(attached, q4_launches={"lm_head": q.q4_launch, "extra": q.q4_launch})
    with pytest.raises(VerificationError):
        ep.verify_execution_plan(plan, q4_launches=q4_map)
    bad_batch = replace(q.geometry, batch=q.q4_launch.m + 1)
    with pytest.raises(VerificationError):
        ep.with_launch_geometries(plan, (("lm_head", bad_batch),), q4_launches=q4_map)
    for invalid in (pairs * 2, (("", q.geometry),), (("missing", q.geometry),)):
        with pytest.raises(VerificationError):
            ep.verify_execution_plan(replace(plan, launch_geometries=invalid), q4_launches=q4_map)
    assert ep.with_launch_geometries(attached, ()) == plan


def test_root_precedence(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_MODELS_ROOT", "generic")
    monkeypatch.setenv("SELKIE_HF_MODELS_ROOT", "specific")
    assert real.resolve_models_root("explicit") == Path("explicit")
    assert real.resolve_models_root() == Path("specific")
    monkeypatch.delenv("SELKIE_HF_MODELS_ROOT")
    assert real.resolve_models_root() == Path("generic")
    monkeypatch.delenv("HF_MODELS_ROOT")
    # P2-12: empty /var/tmp/hf_models must not shadow legacy ROOT.
    monkeypatch.setattr(Path, "is_dir", lambda self: str(self) == "/var/tmp/hf_models")
    monkeypatch.setattr(Path, "iterdir", lambda self: iter(()))
    assert real.resolve_models_root() == real.ROOT
    monkeypatch.setattr(Path, "iterdir", lambda self: iter((Path("/var/tmp/hf_models/x"),)))
    assert real.resolve_models_root() == Path("/var/tmp/hf_models")
    monkeypatch.setattr(Path, "is_dir", lambda self: False)
    assert real.resolve_models_root() == real.ROOT


def test_minimal_archive(tmp_path):
    audit, payload = stage_open.build()
    assert not audit["hits"]
    with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
        archive.extractall(tmp_path, filter="data")
    subprocess.run([sys.executable, "-E", "-B", "-c", """
import sys
sys.meta_path = [f for f in sys.meta_path if "selkie" not in repr(f)]
sys.path = [p for p in sys.path if "selkie" not in p]
from selkie.backends.rocm_hip import real_model, w71c_cert
from selkie.lower import w71c_binding as b
try:
    import selkie.serve
    raise AssertionError("stripped archive must not import selkie.serve")
except ModuleNotFoundError:
    pass
q = real_model.build_q4_launch("decode.0.o", "q4_g64_mfma_gemm", 64, 2048, 4096,
                               variant=2, model_dim=2048)
assert b.bind_dense_q4_launch("o", q, batch=64, cu_count=304, config=b.W71BindingConfig(enabled=True))
assert w71c_cert.verify_independent_reference_parity([[1.]], [[1.]], [0], [0]).passed
ref = {"batches": {"1": {"prose": {"token_ids": [1, 1], "logits": [[0., 1.], [0., 1.]]}}}}
candidate = {"batches": {"1": {"prose": {"token_ids": [1, 1], "logits": [[0., 1.], [0., 1.]]}}}}
res = w71c_cert.certify_quality_sanity_with_reference(candidate, ref)
assert res["release_gate_passed"] and res["zero_zero_mbpb_claim_admitted"]
bad = {"batches": {"1": {"prose": {"token_ids": [1, 1], "logits": [[0., 1.], [0.02, 1.]]}}}}
fail = w71c_cert.certify_quality_sanity_with_reference(bad, ref)
assert not fail["release_gate_passed"] and not fail["zero_zero_mbpb_claim_admitted"]
assert not {"torch", "mlx"}.intersection(sys.modules)
"""], cwd=tmp_path, check=True)
