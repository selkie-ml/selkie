"""Wave 63C graph contracts, offline emitters and bitwise reference certification."""
from dataclasses import FrozenInstanceError, replace
import sys

import numpy as np
import pytest

from selkie.codegen.common import BACKEND_TARGETS
from selkie.codegen.quality_emit import (
    emit_chunked_fp32_residual, emit_k_pack_epilogue, emit_q_rope_dyadic_scale,
    emit_quality_epilogues, emit_r1_topk_lmhead_q8, ref_chunked_fp32_residual,
    ref_k_pack_dyadic_div_bf16, ref_k_pack_kv_fwht_b64, ref_q_rope_dyadic_scale_bf16,
    ref_q_fwht_b64, ref_r1_topk_lmhead_q8,
)
from selkie.core_ir import (
    CoreGraph, CoreMeta, CoreNode, CoreOp, CoreTensor, Effect, EffectToken, StateSlotDesc,
    VerificationError, VisitInstance, VisitTemplate, VisitTemplateTable, graph_digest,
    graph_to_canonical_obj, make_params, verify_graph,
)
from selkie.core_ir.quality_epilogue import (
    CLOSED_CORE_OP_COUNT, EPILOGUE_ATTRS_KEY, MAX_RES_FP32_SCRATCH_BYTES, PRECISION_CONTRACT_KEY,
    R1_TOPK_SPEC_KEY, TRANSFORM_MANIFEST_KEY, PrecisionContract, R1TopKEpilogueSpec,
    attach_quality_epilogue, extract_quality_epilogue, from_canonical_tuple, to_canonical_tuple,
    verify_quality_epilogue,
)
from selkie.numeric import bf16_fence_np
from selkie.quality_uplift import (
    EpilogueAttrs, TransformManifest, apply_dyadic_qk_scale, epilogue_attrs_from_manifest,
    kv_fwht_b64,
)
from selkie.rope import RoPESpec
from selkie.weight_bundle import decode_bf16


MANIFEST = TransformManifest("a" * 64, "b" * 64, "c" * 64)
PAIRED = replace(MANIFEST, kv_mode="paired_smooth", kv_s_paired=np.ones((1, 8, 64), "f2"),
                 smooth_s=np.ones((1, 2, 64), "f4"), gamma_fp32=np.ones((1, 2, 64), "f4"))
R1 = R1TopKEpilogueSpec()
X = CoreTensor(0, "x", (4,), "f32")
Y = replace(X, id=1, name="y")


def _graph(source="", attrs=None, **params):
    meta = CoreMeta(source_op_kind=source, attrs=make_params(attrs or {}))
    node = CoreNode(CoreOp.SemiringMap, (0,), (1,), make_params(params), meta=meta)
    return CoreGraph((X, Y), (0,), (node,), (1,), annotations=(("other", 5),))


def _nested(leaf):
    cond = CoreNode(CoreOp.StructuredCond, (2, 0), (1,), regions=(_graph(), leaf))
    body = CoreGraph((X, Y, CoreTensor(2, "test", (), "bool")), (0, 2), (cond,), (1,))
    template = VisitTemplate(0, graph_digest(body), body)
    table = VisitTemplateTable(1, (template,), (VisitInstance(0, 0),))
    return replace(_graph(), visit_templates=table)


def _tamper(graph, key, **changes):
    annotations = dict(graph.annotations)
    data = from_canonical_tuple(annotations[key])
    annotations[key] = to_canonical_tuple(dict(data, **changes))
    return replace(graph, annotations=tuple(annotations.items()))


def _reject(graph, match, **options):
    report = verify_quality_epilogue(graph, raise_on_error=False, **options)
    assert not report.ok and report.violations
    with pytest.raises(VerificationError, match=match):
        verify_quality_epilogue(graph, **options)


def test_canonical_primitive_round_trip():
    value = {"y": [(), {}, [], None, -0.25, True], "x": (("list", ()), ("a", 2))}
    encoded = to_canonical_tuple(value)
    assert encoded == to_canonical_tuple(dict(reversed(value.items())))
    assert from_canonical_tuple(encoded) == value
    for bad in (float("nan"), float("inf"), -float("inf"), {4: "x"}, object()):
        with pytest.raises(ValueError):
            to_canonical_tuple({"nested": [bad]})
    for bad in ((("x", 1), ("x", 2)), (("y", 1), ("x", 2)), [], float("inf")):
        with pytest.raises(ValueError):
            from_canonical_tuple(bad)


def test_annotations_and_closed_core_graph():
    assert len(CoreOp) == CLOSED_CORE_OP_COUNT == 22
    base = _nested(_graph("rope", compute_dtype="f32"))
    digest = graph_digest(base)
    graph = attach_quality_epilogue(base, PAIRED, r1_topk=R1)
    assert base.annotations == (("other", 5),) and graph_digest(base) == digest
    assert dict(graph.annotations)["other"] == 5 and graph.nodes is base.nodes
    assert verify_graph(graph).digest == graph_digest(graph) != digest
    again = attach_quality_epilogue(base, PAIRED, r1_topk=R1)
    assert graph_to_canonical_obj(graph) == graph_to_canonical_obj(again)
    assert extract_quality_epilogue(graph) == dict(
        manifest_meta=PAIRED.to_metadata_dict(), attrs=epilogue_attrs_from_manifest(PAIRED),
        precision=PrecisionContract(), r1_topk=R1)
    report = verify_quality_epilogue(graph, manifest=PAIRED, require_r1_topk=True)
    assert report.ok and report.checks and not report.violations
    assert report.graph_digest == graph_digest(again) and report.core_op_count == 22
    assert report.scratch_bytes == MAX_RES_FP32_SCRATCH_BYTES == 32 << 20
    assert report.flash_attn_vgpr_delta == 0 and report.res_fp32_chunk == 2048
    assert report.q_rope_mul_s and report.k_pack_op == "paired_dyadic_div"
    assert report.r1_topk_enabled and report.r1_topk_k == 8 and report.r1_topk_read_bytes == 33792
    assert R1.row_bytes_q8_g64 == 4224
    with pytest.raises(FrozenInstanceError):
        R1.top_k = 1
    for changes in (dict(precision=PrecisionContract(hidden_dim=2048)),
                    dict(r1_topk=replace(R1, trigger_tau=0.25)),
                    dict(manifest=replace(PAIRED, lsq_enabled=False))):
        args = dict(manifest=PAIRED, r1_topk=R1)
        assert graph_digest(attach_quality_epilogue(base, **(args | changes))) != report.graph_digest
    with pytest.raises(ValueError, match="duplicate"):
        attach_quality_epilogue(graph, MANIFEST)
    replaced = attach_quality_epilogue(graph, MANIFEST, overwrite=True)
    assert extract_quality_epilogue(replaced)["r1_topk"] is None
    assert verify_quality_epilogue(replaced).r1_topk_read_bytes == 0
    _reject(replaced, "R1_topK", require_r1_topk=True)
    _reject(graph, "content_sha256", manifest=replace(PAIRED, cal_sha256="d" * 64))
    _reject(graph, "scratch_bytes", max_scratch_bytes=(32 << 20) - 1)
    _reject(base, "missing")
    _reject(replace(graph, annotations=graph.annotations + graph.annotations), "duplicate")


@pytest.mark.parametrize("field,value", [
    ("residual_dtype", "bf16"), ("rstd_dtype", "f16"), ("rope_dtype", "bf16"),
    ("lse_dtype", "fp16"), ("gamma_fold_dtype", "f16"), ("hidden_dim", 4097),
    ("flash_attn_inner_loop_modified", True), ("flash_attn_vgpr_delta", -1),
])
def test_precision_contract(field, value):
    contract = PrecisionContract(**{field: value})
    _reject(attach_quality_epilogue(_graph(), PAIRED, precision=contract),
            field if field != "hidden_dim" else "scratch_bytes")
    if field == "gamma_fold_dtype":
        assert verify_quality_epilogue(attach_quality_epilogue(_graph(), MANIFEST, precision=contract)).ok


def test_manifest_and_malformed_contracts():
    for changes in (dict(hidden_dim=0), dict(hidden_dim=True), dict(flash_attn_vgpr_delta=False)):
        with pytest.raises(ValueError):
            PrecisionContract(**changes)
    _reject(attach_quality_epilogue(_graph(), replace(MANIFEST, fp32_master_residual=False)),
            "fp32_master_residual")
    _reject(attach_quality_epilogue(_graph(), PAIRED, epilogue_attrs_from_manifest(MANIFEST)), "kv_mode")
    graph = attach_quality_epilogue(_graph(), PAIRED)
    tensors = PAIRED.to_metadata_dict()["tensors"]
    tensors["gamma_fp32"]["dtype"] = "float16"
    _reject(_tamper(graph, TRANSFORM_MANIFEST_KEY, tensors=tensors), "gamma_fp32")
    _reject(_tamper(graph, TRANSFORM_MANIFEST_KEY, content_sha256=""), "content_sha256")
    _reject(_tamper(graph, EPILOGUE_ATTRS_KEY, q_rope_mul_s=False), "q_rope_mul_s")
    _reject(_tamper(graph, EPILOGUE_ATTRS_KEY, a8_all_rfwht128=True), "A8_all")
    _reject(_tamper(graph, PRECISION_CONTRACT_KEY, bogus=0), "invalid fields")
    for key in (EPILOGUE_ATTRS_KEY, TRANSFORM_MANIFEST_KEY):
        for chunk in (0, 2049, True):
            _reject(_tamper(graph, key, res_fp32_chunk=chunk), "res_fp32_chunk")


@pytest.mark.parametrize("leaf,match", [
    (_graph("rstd", {"precision": "bf16"}), "rstd"),
    (_graph("q_rope", output_dtype="f16"), "rope"),
    (_graph("RoPE", compute_dtype="bf16"), "rope"),
    (_graph("PositionalEncode", mode="rope", compute_dtype="bf16"), "rope"),
    (_graph("GQAAttention", flash_attn_vgpr_delta=8), "vgpr_delta"),
    (_graph("gqa_attention", flash_attn_vgpr_delta=8), "vgpr_delta"),
    (_graph("k_pack", quant_regime="W8A8"), "quant_regime"),
    (_graph("", {"kind": "lse"}, compute_dtype="fp16"), "lse"),
    (_graph("", tag="gamma_fold", dtype="bf16"), "gamma_fold"),
    (_graph("", rope_compute_dtype="fp16"), "rope"),
    (_graph("flash_attn", {"kv_k_smooth": True}), "kv_k_smooth"),
    (_graph("flash_attention", transform_op="paired_dyadic_div"), "paired_dyadic_div"),
    (_graph("", {"stage": "attn_inner"}, q_rope_mul_s=True), "q_rope_mul_s"),
    (_graph("", kind="wgmma_attn", kv_fwht_b64=True), "kv_fwht_b64"),
    (_graph("fa_inner", k_pack_op="fwht_b64"), "k_pack_op"),
    (_graph("fa_inner", vgpr_delta=1), "vgpr_delta"),
    (_graph("flash_attn", {"flash_attn_vgpr_delta": 2}), "vgpr_delta"),
    (_graph("flash_attn", flash_attn_inner_loop_modified=True), "inner loop"),
    (_graph("", transform_op="fwht_b128"), "fwht_b128"),
    (_graph("", {"transform_op": "rfwht_b128"}), "rfwht_b128"),
    (_graph("", config={"transform_op": "q5_svd"}), "Q5"),
    (_graph("", transform_op="q5_sparse"), "Q5"),
    (_graph("", q5_svd_residual=True), "Q5"),
    (_graph("", zero_mode="int_zp"), "int_zp"),
    (_graph("R1_topK", rolling_quantile=0.99), "rolling_quantile"),
    (_graph("lmhead_q8", {"stateful": True}), "stateful"),
    (_graph("", tag="r1_topk", episode_quantile=True), "episode_quantile"),
    (_graph("lmhead_q8", state_slot="quantile"), "state_slot"),
    (_graph("lmhead_q8", prefix_deterministic=False), "prefix_deterministic"),
])
def test_recurses_into_visit_then_region(leaf, match):
    graph = attach_quality_epilogue(_nested(leaf), MANIFEST, r1_topk=R1)
    assert verify_graph(graph).ok
    _reject(graph, match)


def test_r1_state_write_and_policy_positive():
    token = EffectToken(0, "history", 0)
    node = CoreNode(CoreOp.StateWrite, (0,), effects=(Effect("history", 0, token_in=0, token_out=1),),
                    meta=CoreMeta(source_op_kind="R1_topK_lmhead_q8"))
    graph = CoreGraph((X,), (0,), (node,), (0,), tokens_in=(token,),
                      tokens_out=(replace(token, id=1, version=1),),
                      state_slots=(StateSlotDesc("history", X.shape, X.dtype),))
    assert verify_graph(graph).ok
    _reject(attach_quality_epilogue(graph, MANIFEST, r1_topk=R1), "StateWrite")
    a8 = replace(MANIFEST, quant_regime="A8_all")
    attrs = epilogue_attrs_from_manifest(a8, a8_all_rfwht128=True)
    assert verify_quality_epilogue(attach_quality_epilogue(
        _nested(_graph("flash_attn", vgpr_delta=0)), a8, attrs)).ok
    _reject(attach_quality_epilogue(_graph("", quant_regime="Q4", transform_op="q5_svd"), a8), "Q5")


@pytest.mark.parametrize("field,bad", [
    ("stateless", False), ("prefix_deterministic", False), ("top_k", 0), ("top_k", True),
    ("top_k", 151937), ("top_k", 1.0), ("group_size", 32), ("hidden_dim", 65),
    ("residual_format", "Q4_G64"), ("mode", "rolling"), ("trigger_tau", -1.0),
    ("hysteresis_gamma", -1.0), ("trigger_tau", np.inf), ("hysteresis_gamma", np.nan),
])
def test_r1_invalid(field, bad):
    with pytest.raises(ValueError, match=field):
        replace(R1, **{field: bad})
    if not isinstance(bad, float) or np.isfinite(bad):
        graph = attach_quality_epilogue(_graph(), MANIFEST, r1_topk=R1)
        _reject(_tamper(graph, R1_TOPK_SPEC_KEY, **{field: bad}), field)


@pytest.mark.parametrize("alias", [*BACKEND_TARGETS, "metal", "metal4", "tpu_pallas"])
@pytest.mark.parametrize("manifest", [MANIFEST, PAIRED])
@pytest.mark.parametrize("r1", [None, R1, replace(R1, mode="delta_q8")])
def test_translation_units(alias, manifest, r1):
    attrs = epilogue_attrs_from_manifest(manifest)
    kernel = emit_quality_epilogues(alias, attrs, r1_topk=r1)
    meta, source = kernel.metadata, kernel.source
    assert kernel.cache_key == emit_quality_epilogues(kernel.target, attrs, r1_topk=r1).cache_key
    assert len(bytes.fromhex(kernel.cache_key)) == 32
    assert meta["scratch_bytes"] == 32 << 20 and meta["res_fp32_chunk"] == 2048
    assert meta["flash_attn_vgpr_delta"] == 0 and meta["kv_mode"] == manifest.kv_mode
    assert meta["k_pack_op"] == attrs.k_pack_op and meta["q_rope_mul_s"] == attrs.q_rope_mul_s
    assert meta["r1_topk_read_bytes"] == (33792 if r1 else 0)
    assert kernel.entry_points == meta["epilogue_ops"]
    assert all(f"{name}(" in source for name in kernel.entry_points)
    assert ("q_rope_dyadic_scale" in source) == attrs.q_rope_mul_s
    assert ("q_fwht_b64" in kernel.entry_points) == (manifest.kv_mode == "fwht_b64")
    assert ("r1_topk_lmhead_q8" in source) == bool(r1)
    assert all(name not in source.lower() and name not in sys.modules for name in ("torch", "mlx"))
    if r1:
        assert "read_bytes=33792" in source and "topk_ids" in source and r1.mode in source
        assert ("delta_W_lm_q8" in source) == (r1.mode == "delta_q8")
    if attrs.q_rope_mul_s:
        assert "ldexp" in source and "FlashAttention" in source
    else:
        assert "1, 2, 4, 8, 16, 32" in source and "0.125" in source
    markers = {"cuda": ("<cuda_bf16.h>", "__nv_bfloat16", "__global__"),
               "hip": ("<hip/hip_bfloat16.h>", "hip_bfloat16", "__global__"),
               "msl": ("MTLLanguageVersion4_1 MTLMathModeSafe", "bfloat", "kernel void"),
               "pallas": ("pallas as pl", "jnp.float32", "jnp.bfloat16")}
    assert all(marker in source for marker in markers[kernel.backend])
    if kernel.backend == "pallas":
        compile(source, "<quality_epilogues>", "exec")


def test_emitter_specialization_and_limits():
    attrs = epilogue_attrs_from_manifest(PAIRED)
    keys = {emit_quality_epilogues(target, attrs, layout=layout, r1_topk=spec).cache_key
            for target in ("sm_89", "sm_90") for layout in ("neox", "interleaved")
            for spec in (R1, replace(R1, mode="delta_q8"), None)}
    assert len(keys) == 12
    disabled = replace(R1, enabled=False)
    assert disabled.topk_read_bytes == 0
    assert "r1_topk" not in emit_quality_epilogues("cuda", attrs, r1_topk=disabled).source
    _reject(attach_quality_epilogue(_graph(), MANIFEST, r1_topk=disabled),
            "R1_topK", require_r1_topk=True)
    for fn, kwargs in [(emit_chunked_fp32_residual, dict(hidden_dim=4097)),
                       (emit_chunked_fp32_residual, dict(chunk_size=0)),
                       (emit_q_rope_dyadic_scale, dict(rotary_dim=17)),
                       (emit_k_pack_epilogue, dict(op="fwht_b128")),
                       (emit_k_pack_epilogue, dict(op="fwht_b64", head_dim=63)),
                       (emit_r1_topk_lmhead_q8, dict(mode="adaptive"))]:
        with pytest.raises(ValueError):
            fn("cuda", **kwargs)


@pytest.mark.parametrize("layout", ["neox", "interleaved"])
def test_exact_gqa_paired_scaling(layout):
    rng = np.random.default_rng(63)
    spec = RoPESpec(layout, 128, 96)
    scales = np.exp2(rng.integers(-4, 5, (8, 48))).astype("f2")

    def heads(n):
        x = bf16_fence_np(rng.normal(size=(2, 3, n, 128)))
        return (x.view("u4") >> 16).astype("u2")

    q, k = heads(32), heads(8)
    qb, qf = ref_q_rope_dyadic_scale_bf16(q, scales, spec)
    kb, kf = ref_k_pack_dyadic_div_bf16(k, scales, spec)
    q0, k0 = apply_dyadic_qk_scale(q, k, scales, spec)
    np.testing.assert_array_equal(qb, q0)
    np.testing.assert_array_equal(kb, k0)
    np.testing.assert_array_equal(qb[..., 96:], q[..., 96:])
    before = decode_bf16(q).astype("f8") * decode_bf16(k).repeat(4, axis=-2)
    after = qf.astype("f8") * kf.repeat(4, axis=-2)
    np.testing.assert_array_equal(before.sum(axis=-1), after.sum(axis=-1))
    with pytest.raises(ValueError):
        ref_q_rope_dyadic_scale_bf16(q[..., :31, :], scales, spec)


def test_bf16_subnormal_zero_and_range_guards():
    spec = RoPESpec("neox", 2, 2)
    bits = np.arange(65536, dtype="u2")
    for power in range(-4, 5):
        finite = ((bits >> 7) & 255) < 255 - max(0, power)
        x = bits[finite].reshape(-1, 1, 2)
        scaled, decoded = ref_q_rope_dyadic_scale_bf16(x, np.array([[2. ** power]], "f2"), spec)
        expected = bf16_fence_np(np.ldexp(decode_bf16(x), power))
        np.testing.assert_array_equal(decoded.view("u4"), expected.view("u4"))
        np.testing.assert_array_equal(scaled, expected.view("u4") >> 16)
    for bad in (0x7f7f, 0x7f80, 0xffff):
        with pytest.raises(ValueError):
            ref_k_pack_dyadic_div_bf16(np.array([[bad, 0]], "u2"), np.array([[0.5]], "f2"), spec)


def test_fwht_orthogonality_energy_and_involution():
    x = np.random.default_rng(64).normal(size=(2, 8, 128))
    y = ref_k_pack_kv_fwht_b64(x)
    np.testing.assert_array_equal(y, kv_fwht_b64(x))
    basis = ref_k_pack_kv_fwht_b64(np.eye(64))
    np.testing.assert_array_equal(basis @ basis.T, np.eye(64))
    np.testing.assert_allclose(ref_k_pack_kv_fwht_b64(y), x, atol=1e-15)
    np.testing.assert_allclose((y*y).sum(-1), (x*x).sum(-1), rtol=1e-15)


def test_chunk_and_suffix_bitwise_invariance():
    rng = np.random.default_rng(512)
    x, *layers = rng.standard_normal((6, 2051, 73), dtype=np.float32)
    full = ref_chunked_fp32_residual(x, iter(layers))
    small = ref_chunked_fp32_residual(x, layers, chunk_size=512)
    prefix = ref_chunked_fp32_residual(x[:1031], (a[:1031] for a in layers))
    np.testing.assert_array_equal(full.view("u4"), sum(layers, x).view("u4"))
    np.testing.assert_array_equal(full.view("u4"), small.view("u4"))
    np.testing.assert_array_equal(full[:1031].view("u4"), prefix.view("u4"))
    assert ref_chunked_fp32_residual(np.zeros((1, 4096)), []).dtype == np.float32
    for chunk, d in ((2048, 4097), (2049, 1), (0, 1), (True, 1)):
        with pytest.raises(ValueError):
            ref_chunked_fp32_residual(np.zeros((1, d)), [], chunk_size=chunk)


@pytest.mark.parametrize("mode", ["overwrite_q8", "delta_q8"])
def test_r1_sparse_exact_full_head_parity_and_prefix(mode):
    rng = np.random.default_rng(8)
    d, vocab = 4096, 23
    w = rng.integers(-128, 128, size=(vocab, d), dtype=np.int8)
    s = rng.uniform(0.001, 0.1, (vocab, d // 64)).astype("f2")
    h = rng.standard_normal((5, d), dtype=np.float32)
    logits = rng.standard_normal((5, vocab), dtype=np.float32)
    logits[0] = 0
    logits[0, [15, 12]] = 1
    original = logits.copy()
    out, ids, read = ref_r1_topk_lmhead_q8(h, logits, w, s, mode=mode)
    assert read == 33792
    np.testing.assert_array_equal(ids[0], [12, 15, 0, 1, 2, 3, 4, 5])
    np.testing.assert_array_equal(logits, original)
    dense = w.astype("f4") * s.astype("f4").repeat(64, axis=1)
    expected = logits.copy()
    for i, x in enumerate(h):
        top = np.lexsort((np.arange(vocab), -logits[i]))[:8]
        np.testing.assert_array_equal(ids[i], top)
        scores = np.sum(dense * x, axis=1, dtype=np.float32)
        if mode == "delta_q8":
            scores += logits[i]
        expected[i, top] = scores[top]
    np.testing.assert_array_equal(out.view("u4"), expected.view("u4"))
    for index in (0, slice(0, 3)):
        result, chosen, cost = ref_r1_topk_lmhead_q8(h[index], logits[index], w, s, mode=mode)
        np.testing.assert_array_equal(result.view("u4"), out[index].view("u4"))
        np.testing.assert_array_equal(chosen, ids[index])
        assert cost == read
    # Unselected scale rows must never participate in the dot products.
    s[np.setdiff1d(np.arange(vocab), ids[0])] = np.nan
    result, _, _ = ref_r1_topk_lmhead_q8(h[0], logits[0], w, s, mode=mode)
    np.testing.assert_array_equal(result, out[0])


# --- Regression tests for Astra 6.3 high adversarial review (P0 #1-#5, P1 #6-#12) ---

def test_regression_fp32_actual_output_tensor_dtype():
    bf16_y = CoreTensor(1, "lse_out", (4,), "bf16")
    node = CoreNode(CoreOp.Reduce, (0,), (1,), make_params({"op": "lse"}),
                    meta=CoreMeta(source_op_kind="lse"))
    graph = CoreGraph((X, bf16_y), (0,), (node,), (1,))
    _reject(attach_quality_epilogue(graph, MANIFEST), "requires f32")
    # Also catch acc_dtype override and unrelated attr non-regression.
    _reject(attach_quality_epilogue(_graph("rope", acc_dtype="float16"), MANIFEST), "acc_dtype")
    ok_proj = attach_quality_epilogue(
        CoreGraph((X, bf16_y), (0,), (
            CoreNode(CoreOp.IndexedContraction, (0,), (1,), make_params({"rope_layout": "neox"}),
                     meta=CoreMeta(source_op_kind="linear_proj")),
        ), (1,)),
        MANIFEST,
    )
    assert verify_quality_epilogue(ok_proj).ok


def test_regression_r1_dataflow_and_template_binding_statelessness():
    # (a) Untagged mutable StateRead feeding R1_topK node.
    tok0 = EffectToken(0, "history", 0)
    h_val = CoreTensor(1, "h_state", (4,), "f32")
    out_val = CoreTensor(2, "logits", (4,), "f32")
    read_node = CoreNode(CoreOp.StateRead, (), (1,),
                         effects=(Effect("history", 0, token_in=0, token_out=0),))
    r1_node = CoreNode(CoreOp.SemiringMap, (0, 1), (2,),
                       meta=CoreMeta(source_op_kind="R1_topK_lmhead_q8"))
    g_flow = CoreGraph((X, h_val, out_val), (0,), (read_node, r1_node), (2,),
                       tokens_in=(tok0,), tokens_out=(tok0,),
                       state_slots=(StateSlotDesc("history", (4,), "f32", writable=True),))
    _reject(attach_quality_epilogue(g_flow, MANIFEST, r1_topk=R1), "mutable state dataflow")

    # (b) Read-only template formal bound to writable actual slot via VisitInstance.slot_bindings.
    formal_slot = StateSlotDesc("formal_buf", (4,), "f32", writable=False, lifetime="prefix_immutable")
    t_read = CoreNode(CoreOp.StateRead, (), (1,),
                      effects=(Effect("formal_buf", 0, token_in=0, token_out=0),),
                      meta=CoreMeta(source_op_kind="R1_topK_lmhead_q8"))
    t_body = CoreGraph((X, h_val), (0,), (t_read,), (1,),
                       tokens_in=(EffectToken(0, "formal_buf", 0, phase="readonly_snap"),),
                       tokens_out=(EffectToken(0, "formal_buf", 0, phase="readonly_snap"),),
                       state_slots=(formal_slot,))
    tmpl = VisitTemplate(0, graph_digest(t_body), t_body, state_slot_params=("formal_buf",))
    actual_slot = StateSlotDesc("actual_buf", (4,), "f32", writable=True, lifetime="episode")
    table = VisitTemplateTable(1, (tmpl,), (VisitInstance(0, 0, slot_bindings=(("formal_buf", "actual_buf"),)),))
    g_tmpl = CoreGraph((X, h_val), (0,), (CoreNode(CoreOp.SemiringMap, (0,), (1,)),), (1,),
                       state_slots=(actual_slot,), visit_templates=table)
    _reject(attach_quality_epilogue(g_tmpl, MANIFEST, r1_topk=R1), "mutable state slot")

    # Disabled stateful=False on R1_topK must NOT trigger a false positive.
    ok_r1 = attach_quality_epilogue(_graph("R1_topK", stateful=False, state_slot="none"), MANIFEST, r1_topk=R1)
    assert verify_quality_epilogue(ok_r1).ok


def test_regression_flash_isolation_and_nested_policy_bypasses():
    # CamelCase FlashAttention with active q_rope_mul_s=True.
    _reject(attach_quality_epilogue(_graph("FlashAttention", q_rope_mul_s=True), MANIFEST), "q_rope_mul_s")
    # flash_attn with transform_op="fwht_b64" or "paired_smooth".
    _reject(attach_quality_epilogue(_graph("flash_attn", transform_op="fwht_b64"), MANIFEST), "fwht_b64")
    _reject(attach_quality_epilogue(_graph("flash_attn", transform_op="paired_smooth"), MANIFEST), "paired_smooth")
    # Disabled flags on flash_attn must NOT trigger false positives.
    ok_fa = attach_quality_epilogue(
        _graph("flash_attn", q_rope_mul_s=False, k_pack_op="none", vgpr_delta=0), MANIFEST
    )
    assert verify_quality_epilogue(ok_fa).ok
    # Mappings nested inside a list/sequence.
    nested_policy = _graph("", config=[{"zero_mode": "int_zp", "transform_op": "fwht_b128"}])
    rep = verify_quality_epilogue(attach_quality_epilogue(nested_policy, MANIFEST), raise_on_error=False)
    assert not rep.ok
    assert any("int_zp" in v for v in rep.violations)
    assert any("fwht_b128" in v for v in rep.violations)


def test_regression_manifest_and_verifier_emitter_agreement():
    graph = attach_quality_epilogue(_graph(), PAIRED, r1_topk=R1)
    # Impossible tensor metadata must be rejected even without live manifest.
    bad_tensors = PAIRED.to_metadata_dict()["tensors"]
    bad_tensors["kv_s_paired"]["dtype"] = "int8"
    _reject(_tamper(graph, TRANSFORM_MANIFEST_KEY, tensors=bad_tensors), "kv_s_paired")

    bad_gamma = PAIRED.to_metadata_dict()["tensors"]
    bad_gamma["gamma_fp32"]["shape"] = [1, 3, 64]
    _reject(_tamper(graph, TRANSFORM_MANIFEST_KEY, tensors=bad_gamma), "gamma_fp32")

    unknown_t = PAIRED.to_metadata_dict()["tensors"]
    unknown_t["rogue"] = {"shape": [1, 2, 4], "dtype": "float32", "sha256": "0" * 64}
    _reject(_tamper(graph, TRANSFORM_MANIFEST_KEY, tensors=unknown_t), "unexpected manifest tensor")

    # Verifier rejects R1 hidden_dim != precision.hidden_dim.
    _reject(attach_quality_epilogue(_graph(), MANIFEST, precision=PrecisionContract(hidden_dim=64), r1_topk=R1),
            "hidden_dim")
    # Passing max_scratch_bytes > 32 MiB MUST NOT bypass the 32 MiB ceiling.
    _reject(attach_quality_epilogue(_graph(), MANIFEST, precision=PrecisionContract(hidden_dim=4097)),
            "scratch_bytes", max_scratch_bytes=64 << 20)
    # Unauthenticated report flag vs authenticated live manifest flag.
    assert not verify_quality_epilogue(graph).manifest_authenticated
    assert verify_quality_epilogue(graph, manifest=PAIRED).manifest_authenticated


def test_r1_conditional_region_inherits_mutable_ssa_arguments():
    token = EffectToken(0, "history", 0)
    read = CoreNode(CoreOp.StateRead, (), (7,),
                    effects=(Effect("history", 0, token_in=0, token_out=1),))
    cond = CoreNode(CoreOp.StructuredCond, (2, 7), (1,), regions=(_graph("R1_topK"), _graph()))
    g = CoreGraph((replace(X, id=7), Y, CoreTensor(2, "test", (), "bool")), (2,), (read, cond), (1,),
                  tokens_in=(token,), tokens_out=(replace(token, id=1),),
                  state_slots=(StateSlotDesc("history", (4,), "f32"),))
    graph = attach_quality_epilogue(g, MANIFEST, r1_topk=R1)
    assert verify_graph(graph).ok
    _reject(graph, "mutable state dataflow")


def test_fwht_qk_preserves_scores_and_prescales_before_overflow():
    basis = np.eye(64)[0]
    assert ref_q_fwht_b64(basis) @ ref_k_pack_kv_fwht_b64(basis) == 1.
    q, k = np.random.default_rng(63).normal(size=(2, 4, 128))
    np.testing.assert_allclose(ref_q_fwht_b64(q) @ ref_k_pack_kv_fwht_b64(k).T,
                               q @ k.T, atol=1e-13)
    attrs = epilogue_attrs_from_manifest(MANIFEST)
    for target in ("cuda", "hip", "metal4", "tpu_pallas"):
        kernel = emit_quality_epilogues(target, attrs)
        assert {"q_fwht_b64", "k_pack_fwht_b64"} <= set(kernel.entry_points)
        if kernel.backend != "pallas":
            assert kernel.source.count("stride == 1 || stride == 4 || stride == 16") == 2
            assert kernel.source.count("a = scale * v[j], b = scale * v[j + stride]") == 2
    # Execute the actual Pallas butterfly with NumPy arrays as tile references.
    namespace = {"jnp": np}
    exec(emit_k_pack_epilogue("tpu_pallas", op="fwht_b64"), namespace)
    x = np.full(64, 3e37, dtype=np.float32)
    result = np.empty_like(x)
    with np.errstate(over="raise", invalid="raise"):
        namespace["k_pack_fwht_b64"](x, result)
    assert np.isfinite(result).all() and np.isclose(result[0], 2.4e38)
    np.testing.assert_array_equal(result, ref_k_pack_kv_fwht_b64(x))


def test_regression_emit_nvrtc_u64_pallas_and_fwht_overflow():
    attrs = epilogue_attrs_from_manifest(PAIRED)
    cuda_k = emit_quality_epilogues("cuda", attrs, r1_topk=replace(R1, vocab_size=32000))
    assert "#if !defined(__CUDACC_RTC__)" in cuda_k.source
    assert "unsigned int " in cuda_k.source
    assert "uint " not in cuda_k.source.replace("unsigned int ", "")
    assert "unsigned long long" in cuda_k.source
    assert "__bfloat162float" in cuda_k.source and "__float2bfloat16_rn" in cuda_k.source
    # Scale both operands before addition on alternate stages.
    fwht_cuda = emit_k_pack_epilogue("cuda", op="fwht_b64")
    assert "stride == 1 || stride == 4 || stride == 16" in fwht_cuda
    assert "0.5f" in fwht_cuda
    # MSL uses ulong 64-bit offsets too.
    msl_r1 = emit_r1_topk_lmhead_q8("metal4", top_k=8, hidden_dim=32768, vocab_size=151936)
    assert "ulong" in msl_r1
    # Pallas batched R1 + VMEM tiling stays within v5e 16 MiB even for huge K=8192.
    pallas_big = emit_quality_epilogues("v5e", attrs, r1_topk=replace(R1, top_k=8192, vocab_size=151936))
    assert pallas_big.vmem_bytes <= (16 << 20)
    assert "jax.vmap(_one_token)" in pallas_big.source
    assert "bf16_ldexp_exact" in pallas_big.source
    compile(pallas_big.source, "<pallas_big>", "exec")
    # Pallas fwht_b64 overflow-safe 0.5 scaling.
    fwht_pallas = emit_k_pack_epilogue("v6e", op="fwht_b64")
    assert "stride in (1, 4, 16)" in fwht_pallas
    compile(fwht_pallas, "<fwht_pallas>", "exec")
