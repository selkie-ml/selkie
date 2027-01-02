"""Wave 64 Package 64-MoE: mandatory unquantized FP32 MoE router gate tests."""
from dataclasses import replace
import json
import math
import struct
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from selkie.backends.metal4.hf_q4_engine import _config
from selkie.backends.metal4.hf_q4_kernels import (
    HFQ4Config, build_hf_q4_program_spec, weight_layout,
)
from selkie.codegen.quality_emit import emit_quality_epilogues
from selkie.contracts import VerificationError
from selkie.core_ir import (
    CoreGraph, CoreMeta, CoreNode, CoreOp, CoreTensor, make_params, run_graph, verify_graph,
)
from selkie.core_ir.lower_from_spec import lower_from_spec
from selkie.core_ir.quality_epilogue import (
    CLOSED_CORE_OP_COUNT, PrecisionContract, attach_quality_epilogue, verify_quality_epilogue,
)
from selkie.frontend import default_hf_config, lower_hf_config_to_coreir
from selkie.models.qwen3 import qwen3_30b_a3b
from selkie.numeric import bf16_fence_np
from selkie.quality_uplift import (
    TransformManifest, apply_smoothquant_then_lsq, compute_smoothquant_scales,
    epilogue_attrs_from_manifest, fold_smoothquant, repack_bundle_with_manifest,
    validate_quality_policy,
)
from selkie.weight_bundle import (
    QuantSchemeSpec, RepackRoute, TargetSlotSpec, TensorSliceEntry, WeightBundle,
    find_moe_router_tensors, is_moe_router_tensor, validate_moe_router_storage,
)


MANIFEST = TransformManifest("a" * 64, "b" * 64, "c" * 64)


# ---------------------------------------------------------------------------
# 1. Exact MoE router classifier across all model families
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name,shape", [
    # Qwen3-MoE
    ("model.layers.0.mlp.gate.weight", (128, 2048)),
    # Qwen4-35B-A3B
    ("model.language_model.layers.12.mlp.gate.weight", (256, 2048)),
    ("l0.router.weight", (256, 2048)),
    ("model.layers.0.mlp.router.weight", (256, 2048)),
    # Mixtral
    ("model.layers.3.block_sparse_moe.gate.weight", (8, 4096)),
    # DeepSeek-V3
    ("model.layers.5.mlp.gate.weight", (256, 7168)),
    ("model.layers.5.mlp.gate.e_score_correction_bias", (256,)),
    ("model.layers.5.mlp.gate.e_score_correction_bias", (1, 256)),
    # GPT-OSS
    ("model.layers.2.mlp.router.weight", (32, 2880)),
    ("model.layers.2.mlp.router.bias", (32,)),
    # OLMoE
    ("model.layers.0.mlp.gate.weight", (64, 2048)),
    # Additional variants
    ("model.layers.0.feed_forward.gate.weight", (8, 1024)),
    ("model.layers.0.moe.gate.weight", (8, 1024)),
    ("router.classifier.weight", (8, 1024)),
    ("router.gate.weight", (8, 1024)),
    ("router.weight", (8, 1024)),
    ("model.layers.0.mlp.gate.weight[0:64]", (64, 2048)),
])
def test_is_moe_router_tensor_positive(name, shape):
    assert is_moe_router_tensor(name, shape=shape)


@pytest.mark.parametrize("name", [
    # SwiGLU / dense MLP projections
    "model.layers.0.mlp.gate_proj.weight",
    "model.layers.0.mlp.gate_up_proj.weight",
    "model.layers.0.mlp.up_proj.weight",
    "model.layers.0.mlp.down_proj.weight",
    # Routed expert projections
    "model.layers.0.mlp.experts.0.gate_proj.weight",
    "model.layers.0.mlp.experts.0.w1.weight",
    "model.layers.0.mlp.experts.0.w2.weight",
    "model.layers.0.mlp.experts.0.w3.weight",
    "model.layers.0.mlp.experts.gate.weight",
    # Shared expert & continuous sigmoid shared_expert_gate (strictly separate!)
    "model.layers.0.mlp.shared_expert_gate.weight",
    "model.layers.0.mlp.shared_expert.gate_proj.weight",
    "model.layers.0.mlp.shared_experts.gate_proj.weight",
    "model.layers.0.mlp.shared_expert.gate.weight",
    # Attention & LM head
    "model.layers.0.self_attn.gate.weight",
    "model.layers.0.linear_attn.gate.weight",
    "model.layers.0.cross_attention.router.weight",
    "lm_head.weight",
    "model.embed_tokens.weight",
])
def test_is_moe_router_tensor_excluded(name):
    assert not is_moe_router_tensor(name)


def test_router_role_priority_and_shape_validation():
    assert is_moe_router_tensor("custom.tensor.weight", shape=(8, 64), role="moe_router")
    assert is_moe_router_tensor("custom.bias", shape=(8,), role="moe_router_bias")
    assert is_moe_router_tensor("custom.corr", shape=(1, 8), role="moe_router_correction")
    for neg_role in ("swiglu", "expert", "attention", "lm_head", "shared_expert_gate"):
        assert not is_moe_router_tensor("custom.tensor.weight", role=neg_role)
        with pytest.raises(ValueError, match="contradictory role"):
            is_moe_router_tensor("model.layers.0.mlp.gate.weight", role=neg_role)
    for name, bad_shape in (
        ("model.layers.0.mlp.gate.weight", (128,)),
        ("model.layers.0.mlp.gate.weight", (2, 128, 64)),
        ("model.layers.0.mlp.gate.weight", (0, 128)),
        ("model.layers.0.mlp.router.bias", (2, 128)),
        ("model.layers.0.mlp.gate.e_score_correction_bias", (4, 256)),
    ):
        with pytest.raises(ValueError, match="invalid router shape"):
            is_moe_router_tensor(name, shape=bad_shape)


@pytest.mark.parametrize("pattern,n_layers,include_extra", [
    ("model.layers.{i}.mlp.gate.weight", 16, ["model.layers.{i}.mlp.gate_proj.weight",
                                               "model.layers.{i}.mlp.shared_expert_gate.weight"]),
    ("model.layers.{i}.block_sparse_moe.gate.weight", 32, ["model.layers.{i}.block_sparse_moe.experts.0.w1.weight"]),
    ("model.layers.{i}.mlp.gate.weight", 61, ["model.layers.{i}.mlp.gate.e_score_correction_bias"]),
    ("model.layers.{i}.mlp.router.weight", 24, ["model.layers.{i}.mlp.router.bias"]),
])
def test_find_moe_router_tensors_layer_count(pattern, n_layers, include_extra):
    tensors = {}
    for i in range(n_layers):
        tensors[pattern.format(i=i)] = (128, 2048)
        for extra in include_extra:
            name = extra.format(i=i)
            tensors[name] = (128,) if "bias" in name else (128, 2048)
    found = find_moe_router_tensors(tensors, num_moe_layers=n_layers)
    assert len(found) == n_layers
    assert all("gate_proj" not in n and "shared_expert_gate" not in n for n in found)
    with pytest.raises(ValueError, match=f"expected {n_layers + 1}"):
        find_moe_router_tensors(tensors, num_moe_layers=n_layers + 1)


def test_tensor_slice_entry_preserves_role(tmp_path):
    path = tmp_path / "m.safetensors"
    arr = np.zeros((4, 8), dtype=np.float32)
    header = json.dumps({
        "model.layers.0.mlp.gate.weight": dict(dtype="F32", shape=[4, 8], data_offsets=[0, arr.nbytes]),
    }).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + arr.tobytes())
    bundle = WeightBundle(path)
    e = bundle["model.layers.0.mlp.gate.weight"]
    tagged = replace(e, role="moe_router")
    bundle._entries[e.name] = tagged
    a, b = bundle.slice_fused(e.name, (2, 2))
    assert a.role == "moe_router" and b.role == "moe_router"
    assert is_moe_router_tensor(a.name, shape=a.shape, role=a.role)


# ---------------------------------------------------------------------------
# 2. Policy & repack rejection of <16-bit router storage (even allow_requant=True)
# ---------------------------------------------------------------------------

def _write_bf16_bundle(tmp_path):
    path = tmp_path / "moe.safetensors"
    router = np.arange(1, 8 * 128 + 1, dtype=np.float32).reshape(8, 128) / 1024
    swiglu = np.arange(1, 8 * 128 + 1, dtype=np.float32).reshape(8, 128) / 512
    r_u16 = (bf16_fence_np(router).view(np.uint32) >> 16).astype(np.uint16)
    s_u16 = (bf16_fence_np(swiglu).view(np.uint32) >> 16).astype(np.uint16)
    r_bytes, s_bytes = r_u16.tobytes(), s_u16.tobytes()
    header = json.dumps({
        "model.layers.0.mlp.gate.weight": dict(dtype="BF16", shape=[8, 128], data_offsets=[0, len(r_bytes)]),
        "model.layers.0.mlp.gate_proj.weight": dict(
            dtype="BF16", shape=[8, 128], data_offsets=[len(r_bytes), len(r_bytes) + len(s_bytes)]),
    }).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + r_bytes + s_bytes)
    return WeightBundle(path), router, swiglu


@pytest.mark.parametrize("bad_scheme", [
    QuantSchemeSpec("q4_g64", 4, 64, zero_mode="sym"),
    QuantSchemeSpec("mlx_affine_g64", 4, 64, zero_mode="affine_f16"),
    QuantSchemeSpec("awq_g128", 4, 128, zero_mode="asym_int_u4"),
    QuantSchemeSpec("gptq_sym", 4, 128, zero_mode="sym_off8"),
    QuantSchemeSpec("ct_sym_g128", 4, 128, zero_mode="sym_off8"),
    QuantSchemeSpec("fp8_block128", 8, 128, scale_dtype="f32"),
    QuantSchemeSpec("mxfp4_g32", 4, 32, scale_dtype="e8m0"),
    QuantSchemeSpec("nvfp4_g16", 4, 16, scale_dtype="e4m3fn"),
    QuantSchemeSpec("gguf_q4_0", 4, 32, zero_mode="sym_off8"),
    QuantSchemeSpec("gguf_q8_0", 8, 32, zero_mode="sym"),
    QuantSchemeSpec("fp16", 16),
])
def test_repack_rejects_quantized_router_before_reserve(tmp_path, bad_scheme):
    bundle, _, _ = _write_bf16_bundle(tmp_path)
    router_entry = bundle["model.layers.0.mlp.gate.weight"]
    dst = TargetSlotSpec(bad_scheme, allow_bf16_rounding=True)
    arena = Mock()
    with pytest.raises(ValueError, match="MoE router"):
        repack_bundle_with_manifest(
            bundle, router_entry, dst, arena, MANIFEST,
            allow_requant=True, allow_rounding_widen=True, allow_bf16_router_weights=True, tier=1,
        )
    arena.reserve.assert_not_called()
    with pytest.raises(ValueError, match="MoE router"):
        bundle.stream_repack(
            router_entry, dst, arena,
            allow_requant=True, allow_rounding_widen=True, allow_bf16_router_weights=True,
        )
    arena.reserve.assert_not_called()


def test_repack_router_fp32_default_bf16_optin_and_swiglu_q4_allowed(tmp_path):
    bundle, _, _ = _write_bf16_bundle(tmp_path)
    router_entry = bundle["model.layers.0.mlp.gate.weight"]
    swiglu_entry = bundle["model.layers.0.mlp.gate_proj.weight"]

    def _arena():
        store = {}
        return store, Mock(
            write_span=lambda name, role, off, data: store.setdefault((name, role), bytearray()).extend(data.tobytes())
        )

    # 1) Router BF16 -> FP32 default succeeds losslessly.
    store, arena = _arena()
    route = repack_bundle_with_manifest(
        bundle, router_entry, TargetSlotSpec(QuantSchemeSpec("f32", 32)), arena, MANIFEST,
    )
    assert route == RepackRoute.LOSSLESS_WIDEN
    assert len(store[(router_entry.name, "codes")]) == 8 * 128 * 4

    # 2) Router BF16 -> BF16 rejected by default, allowed ONLY with opt-in.
    _, arena_fail = _arena()
    with pytest.raises(ValueError, match="allow_bf16_router_weights=True"):
        repack_bundle_with_manifest(
            bundle, router_entry, TargetSlotSpec(QuantSchemeSpec("bf16", 16)), arena_fail, MANIFEST,
        )
    arena_fail.reserve.assert_not_called()

    store_bf16, arena_ok = _arena()
    route_bf16 = repack_bundle_with_manifest(
        bundle, router_entry, TargetSlotSpec(QuantSchemeSpec("bf16", 16)), arena_ok, MANIFEST,
        allow_bf16_router_weights=True,
    )
    assert route_bf16 == RepackRoute.IDENTITY
    assert len(store_bf16[(router_entry.name, "codes")]) == 8 * 128 * 2

    # 3) SwiGLU gate_proj MUST still pack to W4A16 cleanly!
    store_sw, arena_sw = _arena()
    sw_dst = TargetSlotSpec(QuantSchemeSpec("mlx_affine_g64", 4, 64, zero_mode="affine_f16"))
    route_sw = repack_bundle_with_manifest(
        bundle, swiglu_entry, sw_dst, arena_sw, MANIFEST, allow_requant=True, tier=1,
    )
    assert route_sw == RepackRoute.REQUANT
    assert len(store_sw[(swiglu_entry.name, "codes")]) == 8 * 128 // 2

    # 4) Already-quantized router source rejected even when widening to FP32.
    q_src = QuantSchemeSpec("q4_g64", 4, 64, zero_mode="sym")
    with pytest.raises(ValueError, match="discarded precision"):
        validate_moe_router_storage(
            "model.layers.0.mlp.gate.weight", q_src, TargetSlotSpec(QuantSchemeSpec("f32", 32)),
        )


def test_validate_quality_policy_router_rules():
    for tier in (0, 1):
        validate_quality_policy(
            quant_regime="W4A16", tensor_name="model.layers.0.mlp.gate.weight",
            storage_dtype="f32", storage_bits=32, tier=tier,
        )
        validate_quality_policy(
            quant_regime="W4A16", tensor_name="model.layers.0.mlp.gate.weight",
            storage_dtype="bf16", storage_bits=16, allow_bf16_router_weights=True, tier=tier,
        )
        for bad in (
            dict(storage_dtype="bf16", storage_bits=16),
            dict(storage_dtype="fp16", storage_bits=16),
            dict(storage_dtype="int4", storage_bits=4, allow_requant=True),
            dict(storage_dtype="int8", storage_bits=8, allow_requant=True),
            dict(storage_dtype="fp8", storage_bits=8, allow_requant=True),
            dict(storage_dtype="f32", storage_bits=32, router_lsq=True),
            dict(storage_dtype="f32", storage_bits=32, router_activation_quant=True),
            dict(storage_dtype="f32", storage_bits=32, zero_mode="sym"),
            dict(storage_dtype="f32", storage_bits=32, transform_op="lsq_sym_scale"),
            dict(),  # inheriting quantized regime W4A16
        ):
            with pytest.raises(ValueError, match="MoE router"):
                validate_quality_policy(
                    quant_regime="W4A16", tensor_name="model.layers.0.mlp.gate.weight",
                    tier=tier, **bad,
                )


# ---------------------------------------------------------------------------
# 3. SmoothQuant x W4A16 MoE default alpha=0.0 & FP32 fold excluding router
# ---------------------------------------------------------------------------

def test_smoothquant_w4a16_moe_defaults_alpha_zero_and_excludes_router_from_lsq():
    rng = np.random.default_rng(64)
    d = 128
    gamma = rng.uniform(0.5, 2.0, d).astype(np.float32)
    act = rng.uniform(0.1, 10.0, d).astype(np.float32)
    expert_w = rng.normal(0, 0.2, (16, d)).astype(np.float32)
    router_w = rng.normal(0, 0.1, (8, d)).astype(np.float32)
    names = ("model.layers.0.mlp.experts.0.gate_proj.weight", "model.layers.0.mlp.gate.weight")

    # Default alpha=0.0 for W4A16 MoE (dense W4A16 retains alpha=0.3).
    s_moe = compute_smoothquant_scales(
        act, (expert_w, router_w), quant_regime="W4A16", group_size=None, is_moe=True,
    )
    s_zero = compute_smoothquant_scales(
        act, (expert_w, router_w), quant_regime="W4A16", group_size=None, alpha=0.0,
    )
    s_dense = compute_smoothquant_scales(
        act, (expert_w, router_w), quant_regime="W4A16", group_size=None, is_moe=False,
    )
    np.testing.assert_array_equal(s_moe, s_zero)
    assert not np.array_equal(s_moe, s_dense)

    # With weight_names identifying router: auto-defaults alpha=0.0 and skips LSQ on router.
    s_auto, gamma_auto, res_auto = apply_smoothquant_then_lsq(
        gamma, (expert_w, router_w), act, quant_regime="W4A16", group_size=64, weight_names=names,
    )
    s_zero_g = compute_smoothquant_scales(
        act, (expert_w, router_w), quant_regime="W4A16", group_size=64, alpha=0.0,
    )
    np.testing.assert_array_equal(s_auto, s_zero_g)
    assert res_auto[0][0] is not None and res_auto[0][0].dtype == np.int8
    assert res_auto[1][0] is None and res_auto[1][1] is None and res_auto[1][2].dtype == np.float32

    # When alpha > 0 explicitly, FP32 fold equivalence holds across RMSNorm fanout incl. router.
    s_a, gamma_f, res_a = apply_smoothquant_then_lsq(
        gamma, (expert_w, router_w), act, quant_regime="W4A16", alpha=0.5, weight_names=names,
    )
    exp_g, (exp_ew, exp_rw) = fold_smoothquant(gamma, (expert_w, router_w), s_a)
    np.testing.assert_array_equal(gamma_f, exp_g)
    np.testing.assert_array_equal(res_a[1][2], exp_rw)
    x = rng.normal(size=(4, d)).astype(np.float32)
    ref_logits = (x * gamma) @ router_w.T
    folded_logits = (x * gamma_f) @ res_a[1][2].T
    np.testing.assert_allclose(folded_logits, ref_logits, rtol=1e-6, atol=1e-6)
    assert res_a[1][0] is None and res_a[1][1] is None


# ---------------------------------------------------------------------------
# 4. CoreIR lowering: explicit FP32 routing, semantic tags & DeepSeek semantics
# ---------------------------------------------------------------------------

def test_lower_from_spec_topk_router_is_explicitly_f32():
    spec = qwen3_30b_a3b(layers=1, d_model=128, n_heads=4, kv_heads=2, head_dim=32,
                         experts=8, top_k=2, expert_dim=64, vocab=64, max_len=64)
    g = lower_from_spec(spec)
    bodies = [g]
    if g.visit_templates:
        bodies.extend(t.body for t in g.visit_templates.templates)
    router_nodes = []
    contractions = []
    topks = []
    softmaxes = []
    for body in bodies:
        values = {v.id: v for v in body.values}
        for n in body.nodes:
            if dict(n.meta.attrs).get("role") != "moe_router":
                continue
            router_nodes.append(n)
            if n.op is CoreOp.IndexedContraction:
                contractions.append((n, values))
            elif n.op is CoreOp.TopK:
                topks.append((n, values))
            elif n.op is CoreOp.Reduce and dict(n.params).get("op") == "softmax":
                softmaxes.append((n, values))
    assert router_nodes and contractions and topks and softmaxes
    for n, values in contractions:
        assert values[n.outputs[0]].dtype == "f32"
        assert dict(n.params).get("out_dtype") == "f32"
        assert dict(n.params).get("accum_dtype") == "f32"
    for n, values in topks:
        assert values[n.outputs[0]].dtype == "f32"
        assert values[n.outputs[1]].dtype == "i32"
    for n, values in softmaxes:
        assert values[n.outputs[0]].dtype == "f32"


@pytest.mark.parametrize("family", ["qwen3_moe", "mixtral", "deepseek_v3", "gpt_oss", "qwen4_35b_a3b"])
def test_hf_coreir_router_tags_and_f32_outputs(family):
    c = default_hf_config(family, tiny=True, max_layers=1)
    if family == "deepseek_v3":
        c = dict(c, first_k_dense_replace=0)
    model = lower_hf_config_to_coreir(c, seq=4)
    flat = model.expand()
    values = {v.id: v for v in flat.values}
    router_nodes = [
        n for n in flat.nodes
        if dict(n.meta.attrs).get("role") in ("moe_router", "moe_router_bias", "moe_router_correction")
    ]
    assert router_nodes
    for n in router_nodes:
        attrs = dict(n.meta.attrs)
        assert attrs["compute_dtype"] == "f32"
        assert attrs["accum_dtype"] == "f32"
        assert attrs["logits_dtype"] == "f32"
        for out_id in n.outputs:
            dt = values[out_id].dtype
            assert dt in ("f32", "int64", "bool"), f"unexpected router output dtype {dt} in {family}"
    if family == "qwen4_35b_a3b":
        shared_nodes = [n for n in flat.nodes if dict(n.meta.attrs).get("role") == "shared_expert_gate"]
        assert shared_nodes
    if family == "deepseek_v3":
        corr_nodes = [n for n in flat.nodes if dict(n.meta.attrs).get("role") == "moe_router_correction"]
        assert corr_nodes


def test_router_ordering_1_00078_vs_1_0_and_norm_modes():
    # In BF16 both 1.00078 and 1.0 round to 1.0; in FP32 1.00078 strictly wins!
    pair = np.array([1.0, 1.00078], dtype=np.float32)
    assert bf16_fence_np(pair)[0] == bf16_fence_np(pair)[1] == np.float32(1.0)
    assert pair[1] > pair[0]
    for norm_topk_prob in (True, False):
        c = dict(default_hf_config("qwen3_moe", tiny=True, max_layers=1), norm_topk_prob=norm_topk_prob)
        graph = lower_hf_config_to_coreir(c, seq=2).expand()
        router_top = [n for n in graph.nodes
                      if n.op is CoreOp.TopK and dict(n.meta.attrs).get("role") == "moe_router"]
        assert router_top
        if norm_topk_prob:
            # topk -> softmax(vals)
            sm = [n for n in graph.nodes
                  if n.op is CoreOp.Reduce and dict(n.meta.attrs).get("role") == "moe_router"
                  and dict(n.params).get("op") == "softmax"]
            assert sm and sm[0].inputs[0] == router_top[0].outputs[0]
        else:
            # softmax(logits) -> gather topk
            sm = [n for n in graph.nodes
                  if n.op is CoreOp.Reduce and dict(n.meta.attrs).get("role") == "moe_router"
                  and dict(n.params).get("op") == "softmax"]
            assert sm and sm[0].inputs[0] == router_top[0].inputs[0]

    # DeepSeek correction bias affects selection only, not gathered probabilities.
    ds_cfg = dict(default_hf_config("deepseek_v3", tiny=True, max_layers=1), first_k_dense_replace=0)
    ds_graph = lower_hf_config_to_coreir(ds_cfg, seq=2).expand()
    assert verify_graph(ds_graph, allow_boundary=False).ok
    feed = {v.name: np.zeros(v.shape) for v in (ds_graph.values[i] for i in ds_graph.inputs)
            if v.dtype in ("float64", "f32")}
    corr_key = next(k for k in feed if k.endswith("mlp.gate.e_score_correction_bias"))
    feed[corr_key][-1] = 100.0
    out_with_bias = run_graph(ds_graph, dict(feed, tokens=np.zeros((1, 2), dtype=int))).outputs[0]
    assert np.isfinite(out_with_bias).all()
    # Verify correction bias is NOT fed into the final coefficient gather dot product.
    corr_node = next(n for n in ds_graph.nodes
                     if dict(n.meta.attrs).get("role") == "moe_router_correction")
    prob_id = corr_node.inputs[0]
    coef_dots = [n for n in ds_graph.nodes
                 if n.op is CoreOp.IndexedContraction and dict(n.params).get("equation") == "btke,bte->btk"]
    assert coef_dots and coef_dots[0].inputs[1] == prob_id


# ---------------------------------------------------------------------------
# 5. CoreIR quality verifier & emitter metadata/cache contract
# ---------------------------------------------------------------------------

def _router_graph(src_dtype="f32", out_dtype="f32", op=CoreOp.IndexedContraction,
                  role="moe_router", source_kind="moe_router", extra_attrs=None,
                  with_quant_input=False):
    x = CoreTensor(0, "x", (4, 8), "f32")
    w = CoreTensor(1, "model.layers.0.mlp.gate.weight", (8, 8), src_dtype)
    y = CoreTensor(2, "logits", (4, 8), out_dtype)
    nodes = []
    inp = 1
    if with_quant_input:
        wq = CoreTensor(3, "wq", (8, 8), src_dtype)
        nodes.append(CoreNode(CoreOp.QuantDequant, (1,), (3,), make_params({"codec": "q4_g64"})))
        vals = (x, w, y, wq)
        inp = 3
    else:
        vals = (x, w, y)
    attrs = {"role": role}
    if extra_attrs:
        attrs.update(extra_attrs)
    nodes.append(CoreNode(op, (0, inp) if op is not CoreOp.QuantDequant else (1,), (2,),
                          meta=CoreMeta(source_op_kind=source_kind, attrs=make_params(attrs))))
    return CoreGraph(vals, (0, 1), tuple(nodes), (2,))


def test_quality_epilogue_router_contract_and_rejections():
    assert len(CoreOp) == CLOSED_CORE_OP_COUNT == 22
    ok_g = attach_quality_epilogue(_router_graph(), MANIFEST)
    rep = verify_quality_epilogue(ok_g)
    assert rep.ok and rep.flash_attn_vgpr_delta == 0

    # BF16 router weights permitted ONLY with explicit opt-in contract.
    bf16_g = _router_graph(src_dtype="bf16")
    with pytest.raises(VerificationError, match="allow_bf16_router_weights"):
        verify_quality_epilogue(attach_quality_epilogue(bf16_g, MANIFEST))
    assert verify_quality_epilogue(
        attach_quality_epilogue(bf16_g, MANIFEST, precision=PrecisionContract(
            router_weight_dtype="bf16", allow_bf16_router_weights=True))
    ).ok

    # Reject invalid PrecisionContract router fields.
    for field in ("router_compute_dtype", "router_accum_dtype", "router_logits_dtype",
                  "router_score_dtype", "router_topk_dtype"):
        with pytest.raises(VerificationError, match=field):
            verify_quality_epilogue(attach_quality_epilogue(
                _router_graph(), MANIFEST, precision=PrecisionContract(**{field: "bf16"})))
    with pytest.raises(VerificationError, match="router_weight_dtype"):
        verify_quality_epilogue(attach_quality_epilogue(
            _router_graph(), MANIFEST, precision=PrecisionContract(router_weight_dtype="fp16")))

    # Reject node-level violations.
    for bad_g, match in (
        (_router_graph(op=CoreOp.QuantDequant), "QuantDequant"),
        (_router_graph(with_quant_input=True), "QuantDequant"),
        (_router_graph(out_dtype="bf16"), "requires f32"),
        (_router_graph(src_dtype="f16"), "forbids dtype"),
        (_router_graph(src_dtype="int4"), "forbids dtype"),
        (_router_graph(extra_attrs={"compute_dtype": "tf32"}), "requires f32"),
        (_router_graph(extra_attrs={"logits_dtype": "bf16"}), "requires f32"),
        (_router_graph(extra_attrs={"router_weight_dtype": "int4"}), "forbids"),
        (_router_graph(extra_attrs={"allow_bf16_router_weights": True}), "forbidden by contract"),
        (_router_graph(role="", source_kind="", extra_attrs={"router_topk_dtype": "bf16"}), "requires f32"),
    ):
        with pytest.raises(VerificationError, match=match):
            verify_quality_epilogue(attach_quality_epilogue(bad_g, MANIFEST))

    # shared_expert_gate is NOT flagged as an MoE router.
    shared_g = _router_graph(src_dtype="bf16", out_dtype="bf16", role="shared_expert_gate",
                             source_kind="shared_expert_gate")
    assert verify_quality_epilogue(attach_quality_epilogue(shared_g, MANIFEST)).ok


def test_quality_emit_router_metadata_and_cache_separation():
    attrs = epilogue_attrs_from_manifest(MANIFEST)
    k_f32 = emit_quality_epilogues("cuda", attrs, precision=PrecisionContract())
    k_bf16 = emit_quality_epilogues(
        "cuda", attrs,
        precision=PrecisionContract(router_weight_dtype="bf16", allow_bf16_router_weights=True),
    )
    assert k_f32.cache_key != k_bf16.cache_key
    assert k_f32.metadata["flash_attn_vgpr_delta"] == 0
    assert k_f32.metadata["router_weight_dtype"] == "f32"
    assert k_bf16.metadata["router_weight_dtype"] == "bf16"
    assert k_f32.source == k_bf16.source  # metadata-only: 0 FlashAttention kernel delta!
    with pytest.raises(ValueError, match="router_logits_dtype"):
        emit_quality_epilogues("cuda", attrs, precision=PrecisionContract(router_logits_dtype="bf16"))
    with pytest.raises(ValueError, match="router_weight_dtype"):
        emit_quality_epilogues("cuda", attrs, precision=PrecisionContract(router_weight_dtype="bf16"))


# ---------------------------------------------------------------------------
# 6. Metal 4 Q4 MoE router bug fix & zero PyTorch/MLX invariant
# ---------------------------------------------------------------------------

def _qwen3_moe_cfg(**overrides):
    base = dict(
        model_type="qwen3_moe", vocab_size=151936, hidden_size=2048,
        intermediate_size=6144, num_hidden_layers=48, num_attention_heads=32,
        num_key_value_heads=4, head_dim=128, rms_norm_eps=1e-6, rope_theta=1e6,
        group_size=64, bits=4, has_qk_norm=True, tie_word_embeddings=False,
        max_position_embeddings=40960, embed_quantized=True, lm_head_quantized=True,
        num_experts=128, num_experts_per_tok=8, moe_intermediate_size=768,
        norm_topk_prob=True, shared_expert=False,
    )
    base.update(overrides)
    return HFQ4Config(**base)


def test_metal4_router_is_not_q4_and_rejects_quantized_router():
    c = _qwen3_moe_cfg()
    sizes, layout = weight_layout(c)
    assert sizes["router"] == 48 * 128 * 2048 * 4
    assert layout["model.layers.0.mlp.gate.weight"] == ("router", 0, "F32", (128, 2048))
    assert "model.layers.0.mlp.gate.scales" not in layout
    assert "model.layers.0.mlp.gate.biases" not in layout

    kernels, plans, _ = build_hf_q4_program_spec(c, max_batch=16, prefill_chunk=64, use_nax=False)
    assert "hf_moe_router_f32" in kernels
    assert "hf_moe_router_q4" not in kernels
    src = kernels["hf_moe_router_f32"]["source"]
    assert "device const float* words" in src or "float *words" in src or "const float *words" in src
    assert "float acc=0.f;" in src and "simd_sum(acc)" in src

    # Reject forbidden router dtypes on HFQ4Config.
    for bad in ("U32", "F16", "INT8", "Q4"):
        with pytest.raises(ValueError, match="router_dtype"):
            _qwen3_moe_cfg(router_dtype=bad)

    # Reject Q4 (U32) checkpoint router tensor in hf_q4_engine._config.
    raw = dict(
        model_type="qwen3_moe", architectures=["Qwen3MoeForCausalLM"], hidden_size=2048,
        intermediate_size=6144, moe_intermediate_size=768, num_hidden_layers=1,
        num_attention_heads=32, num_key_value_heads=4, head_dim=128, num_experts=128,
        num_experts_per_tok=8, norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[],
        vocab_size=151936, tie_word_embeddings=False, max_position_embeddings=40960,
        rms_norm_eps=1e-6, rope_theta=1e6, quantization=dict(bits=4, group_size=64),
    )
    tensors = {
        "model.embed_tokens.weight": (None, {"dtype": "U32"}),
        "lm_head.weight": (None, {"dtype": "U32"}),
        "model.layers.0.mlp.gate.weight": (None, {"dtype": "U32"}),
    }
    with pytest.raises(ValueError, match="Q4/quantized MoE router"):
        _config(raw, tensors)

    # Opt-in BF16 router uses dense BF16 weights + FP32 accumulation (never Q4!).
    c_bf16 = _qwen3_moe_cfg(router_dtype="BF16")
    sizes_b, layout_b = weight_layout(c_bf16)
    assert sizes_b["router"] == 48 * 128 * 2048 * 2
    assert layout_b["model.layers.0.mlp.gate.weight"] == ("router", 0, "BF16", (128, 2048))
    k_bf16, _, _ = build_hf_q4_program_spec(c_bf16, max_batch=16, prefill_chunk=64, use_nax=True)
    assert "hf_moe_router_bf16" in k_bf16 and "hf_moe_router_nax" in k_bf16
    assert "hf_moe_router_q4" not in k_bf16


def test_zero_torch_mlx():
    code = """
import sys
class Block:
    def find_spec(self, name, *args):
        if name.partition('.')[0] in ('torch', 'mlx'):
            raise AssertionError(name)
sys.meta_path.insert(0, Block())
import selkie.weight_bundle, selkie.quality_uplift
import selkie.core_ir.quality_epilogue, selkie.codegen.quality_emit
import selkie.backends.metal4.hf_q4_kernels, selkie.backends.metal4.hf_q4_moe_kernels
assert 'torch' not in sys.modules and 'mlx' not in sys.modules
print('ZERO_TORCH_MLX_OK')
"""
    out = subprocess.check_output([sys.executable, "-B", "-c", code], text=True)
    assert "ZERO_TORCH_MLX_OK" in out


# ---------------------------------------------------------------------------
# 7. Adversarial review P1 #1-#10 & P2 #1-#5 closure regression tests
# ---------------------------------------------------------------------------

def test_review_p1_1_default_lowered_graphs_pass_precision_contract():
    # HF MoE families have zero MoE router violations under the default PrecisionContract.
    # (Pre-existing FP64 attention Reduce lse nodes in hf_coreir are outside 64-MoE scope.)
    for family in ("qwen3_moe", "mixtral", "deepseek_v3", "gpt_oss", "qwen4_35b_a3b"):
        cfg = default_hf_config(family, tiny=True, max_layers=1)
        if family == "deepseek_v3":
            cfg = dict(cfg, first_k_dense_replace=0)
        flat = lower_hf_config_to_coreir(cfg, seq=2).expand()
        rep = verify_quality_epilogue(attach_quality_epilogue(flat, MANIFEST), raise_on_error=False)
        router_viols = [v for v in rep.violations if "router" in v.lower() or "moe" in v.lower()]
        assert not router_viols, f"{family} router violations: {router_viols}"
    # ModelSpec qwen3_30b_a3b also defaults router.weight to f32 and passes cleanly.
    spec = qwen3_30b_a3b(layers=1, d_model=128, n_heads=4, kv_heads=2, head_dim=32,
                         experts=8, top_k=2, expert_dim=64, vocab=64, max_len=64)
    g = lower_from_spec(spec)
    rep = verify_quality_epilogue(attach_quality_epilogue(g, MANIFEST))
    assert rep.ok, f"qwen3_30b_a3b failed default PrecisionContract: {rep.violations}"


def test_review_p1_2_interpreter_executes_fp32_tie_and_ordering():
    # [1.0, 1.0 + 2**-26] must tie at 1.0 in FP32 and select expert 0 (FP64 would pick 1).
    x = CoreTensor(0, "x", (1, 2), "f64")
    w = CoreTensor(1, "mlp.gate.weight", (2, 2), "f32")
    logits = CoreTensor(2, "logits", (1, 2), "f32")
    vals = CoreTensor(3, "vals", (1, 1), "f32")
    ids = CoreTensor(4, "ids", (1, 1), "i32")
    n_mm = CoreNode(CoreOp.IndexedContraction, (0, 1), (2,),
                    make_params({"equation": "...i,oi->...o", "accum_dtype": "f32", "out_dtype": "f32"}),
                    meta=CoreMeta(source_op_kind="moe_router", attrs=(("role", "moe_router"),)))
    n_top = CoreNode(CoreOp.TopK, (2,), (3, 4), make_params({"k": 1, "out_dtype": "f32"}),
                     meta=CoreMeta(source_op_kind="moe_router", attrs=(("role", "moe_router"),)))
    g = CoreGraph((x, w, logits, vals, ids), (0, 1), (n_mm, n_top), (3, 4))
    eps = np.float64(2.0 ** -26)
    res_tie = run_graph(g, {
        "x": np.array([[1.0, 1.0]], dtype=np.float64),
        "mlp.gate.weight": np.array([[1.0, 0.0], [1.0 + eps, 0.0]], dtype=np.float64),
    })
    assert int(res_tie.outputs[1][0, 0]) == 0
    # 1.00078 vs 1.0 strictly selects expert 1 in FP32!
    res_win = run_graph(g, {
        "x": np.array([[1.0, 1.0]], dtype=np.float64),
        "mlp.gate.weight": np.array([[1.0, 0.0], [1.00078, 0.0]], dtype=np.float64),
    })
    assert int(res_win.outputs[1][0, 0]) == 1


def test_review_p1_3_modelspec_rejects_q4_router_and_bf16_scores():
    base = qwen3_30b_a3b(layers=1, d_model=128, n_heads=4, kv_heads=2, head_dim=32,
                         experts=8, top_k=2, expert_dim=64, vocab=64, max_len=64)
    # Replace router weight codec with q4_g64 inside weight_packs.
    q4_packs = tuple(
        replace(
            pack,
            weights=tuple(
                replace(w, codec="q4_g64", group_size=64) if w.name.endswith("router.weight") else w
                for w in pack.weights
            ),
        )
        for pack in base.weight_packs
    )
    with pytest.raises(ValueError, match="MoE router weight"):
        lower_from_spec(replace(base, weight_packs=q4_packs))

    # Replace TopKRouter score output dtype with bf16 inside visits.
    bad_visits = tuple(
        replace(
            v,
            ops=tuple(
                replace(o, outputs=(o.outputs[0], replace(o.outputs[1], dtype="bf16")))
                if o.op.value == "TopKRouter" else o
                for o in v.ops
            ),
        )
        for v in base.visits
    )
    with pytest.raises(ValueError, match="requires f32"):
        lower_from_spec(replace(base, visits=bad_visits))

    # Verifier recognizes normalized "top_krouter" from source_op_kind="TopKRouter".
    g_tk = _router_graph(src_dtype="f32", out_dtype="bf16", role="", source_kind="TopKRouter")
    with pytest.raises(VerificationError, match="requires f32"):
        verify_quality_epilogue(attach_quality_epilogue(g_tk, MANIFEST))


def test_review_p1_4_5_role_spoof_stacking_and_real_names(tmp_path):
    # Real router names: Inkling & GGUF.
    for nm, shape in (
        ("p0.router", (128, 2048)),
        ("p0.router_bias", (128,)),
        ("blk.0.ffn_gate_inp.weight", (8, 4096)),
    ):
        assert is_moe_router_tensor(nm, shape=shape)

    # Contradictory negative role on canonical router name raises.
    with pytest.raises(ValueError, match="contradictory role"):
        is_moe_router_tensor("model.layers.0.mlp.gate.weight", role="expert")

    # Slice deduplication & bias slice not counted as weight.
    assert find_moe_router_tensors({
        "model.layers.0.mlp.gate.weight[0:64]": (64, 2048),
        "model.layers.0.mlp.gate.weight[64:128]": (64, 2048),
        "model.layers.0.mlp.gate.bias[0:1]": (1,),
    }, num_moe_layers=1) == ("model.layers.0.mlp.gate.weight[0:64]",)

    # stack_experts & stream_repack reject stacked router tensors before arena.reserve.
    path = tmp_path / "stk.safetensors"
    arr = np.zeros((4, 128), dtype=np.float32)
    b = arr.tobytes()
    header = json.dumps({
        "model.layers.0.mlp.gate.weight": dict(dtype="F32", shape=[4, 128], data_offsets=[0, len(b)]),
        "model.layers.0.mlp.experts.0.w1.weight": dict(dtype="F32", shape=[4, 128], data_offsets=[len(b), 2 * len(b)]),
    }).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b + b)
    bundle = WeightBundle(path)
    with pytest.raises(ValueError, match="router tensor"):
        bundle.stack_experts(("model.layers.0.mlp.gate.weight",))
    with pytest.raises(ValueError, match="router tensor"):
        bundle.stack_experts(("model.layers.0.mlp.gate.weight", "model.layers.0.mlp.experts.0.w1.weight"))
    # Even a forged TensorSliceEntry with stack(...) name is rejected before reserve.
    forged = TensorSliceEntry(
        "stack(model.layers.0.mlp.gate.weight,model.layers.0.mlp.experts.0.w1.weight)",
        (2, 4, 128), QuantSchemeSpec("f32", 32), bundle["model.layers.0.mlp.gate.weight"].parts,
    )
    arena = Mock()
    with pytest.raises(ValueError, match="stacked as experts"):
        bundle.stream_repack(forged, TargetSlotSpec(QuantSchemeSpec("q4_g64", 4, 64, zero_mode="sym")),
                             arena, allow_requant=True)
    arena.reserve.assert_not_called()

    # Noncanonical dense descriptor & auxiliary plane rejection.
    with pytest.raises(ValueError, match="non-canonical"):
        validate_moe_router_storage(
            "model.layers.0.mlp.gate.weight",
            QuantSchemeSpec("f32", 32, packing_order="column_major"),
            TargetSlotSpec(QuantSchemeSpec("f32", 32)),
        )
    with pytest.raises(ValueError, match="auxiliary planes"):
        validate_moe_router_storage(
            "model.layers.0.mlp.gate.weight",
            QuantSchemeSpec("f32", 32),
            TargetSlotSpec(QuantSchemeSpec("f32", 32)),
            parts=((0, 0, 4, (("codes", Mock(dtype="F32")), ("scales", Mock(dtype="F16")))),),
        )


def test_review_p1_6_and_p2_1_smoothquant_bias_and_standalone_policy():
    rng = np.random.default_rng(7)
    d = 128
    gamma = rng.uniform(0.5, 2.0, d).astype(np.float32)
    act = rng.uniform(0.1, 5.0, d).astype(np.float32)
    exp_w = rng.normal(0, 0.2, (8, d)).astype(np.float32)
    bias_w = rng.normal(0, 0.5, (1, d)).astype(np.float32)

    # is_moe=True without identities must fail closed.
    with pytest.raises(ValueError, match="requires weight_names or weight_roles"):
        apply_smoothquant_then_lsq(gamma, (exp_w,), act, quant_regime="W4A16", is_moe=True)

    # Router bias/correction is excluded from BOTH scaling/folding AND LSQ.
    _, _, res = apply_smoothquant_then_lsq(
        gamma, (exp_w, bias_w), act, quant_regime="W4A16", alpha=0.5,
        weight_names=("model.layers.0.mlp.experts.0.w1.weight", "model.layers.0.mlp.router.bias"),
    )
    assert res[1][0] is None and res[1][1] is None
    np.testing.assert_array_equal(res[1][2], bias_w)

    # Standalone policy fails closed without tensor identity and rejects ambiguous 16-bit.
    with pytest.raises(ValueError, match="LSQ"):
        validate_quality_policy(quant_regime="W4A16", router_lsq=True)
    with pytest.raises(ValueError, match="activation"):
        validate_quality_policy(quant_regime="W4A16", router_activation_quant=True)
    with pytest.raises(ValueError, match="storage_dtype='bf16'"):
        validate_quality_policy(
            quant_regime="W4A16", tensor_name="model.layers.0.mlp.gate.weight",
            storage_bits=16, allow_bf16_router_weights=True,
        )


def test_review_p1_7_8_10_provenance_metadata_and_legacy_contract():
    # (a) QuantDequant -> Cast(f32) -> router rejected!
    x = CoreTensor(0, "x", (4, 8), "f32")
    w = CoreTensor(1, "model.layers.0.mlp.gate.weight", (8, 8), "f32")
    wq = CoreTensor(2, "wq", (8, 8), "f32")
    wc = CoreTensor(3, "wc", (8, 8), "f32")
    y = CoreTensor(4, "logits", (4, 8), "f32")
    g_qcast = CoreGraph(
        (x, w, wq, wc, y), (0, 1),
        (
            CoreNode(CoreOp.QuantDequant, (1,), (2,), make_params({"codec": "q4_g64"})),
            CoreNode(CoreOp.Cast, (2,), (3,), make_params({"dtype": "f32"})),
            CoreNode(CoreOp.IndexedContraction, (0, 3), (4,), meta=CoreMeta(source_op_kind="moe_router")),
        ),
        (4,),
    )
    with pytest.raises(VerificationError, match="QuantDequant"):
        verify_quality_epilogue(attach_quality_epilogue(g_qcast, MANIFEST))

    # (b) Cast(bf16) -> Cast(f32) -> router weight rejected!
    wb = CoreTensor(2, "wb", (8, 8), "bf16")
    g_ncast = CoreGraph(
        (x, w, wb, wc, y), (0, 1),
        (
            CoreNode(CoreOp.Cast, (1,), (2,), make_params({"dtype": "bf16"})),
            CoreNode(CoreOp.Cast, (2,), (3,), make_params({"dtype": "f32"})),
            CoreNode(CoreOp.IndexedContraction, (0, 3), (4,), meta=CoreMeta(source_op_kind="moe_router")),
        ),
        (4,),
    )
    with pytest.raises(VerificationError, match="narrowed"):
        verify_quality_epilogue(attach_quality_epilogue(g_ncast, MANIFEST))

    # (c) Untagged contraction with canonical router input name caught!
    g_untagged = _router_graph(src_dtype="bf16", out_dtype="f32", role="", source_kind="")
    with pytest.raises(VerificationError, match="allow_bf16_router_weights"):
        verify_quality_epilogue(attach_quality_epilogue(g_untagged, MANIFEST))

    # (d) Forbidden metadata & int32 contraction output caught!
    for bad_g, match in (
        (_router_graph(extra_attrs={"transform_op": "lsq_sym_scale"}), "LSQ"),
        (_router_graph(extra_attrs={"router_activation_quant": True}), "activation"),
        (_router_graph(extra_attrs={"accumulator_dtype": "tf32"}), "requires f32"),
        (_router_graph(extra_attrs={"allow_bf16_router_weights": 1}), "boolean"),
        (_router_graph(out_dtype="i32"), "requires f32"),
    ):
        with pytest.raises(VerificationError, match=match):
            verify_quality_epilogue(attach_quality_epilogue(bad_g, MANIFEST))

    # (e) Exact 8-field legacy Wave-63 PrecisionContract migrates cleanly with strict f32 defaults.
    from selkie.core_ir.quality_epilogue import (
        PRECISION_CONTRACT_KEY, from_canonical_tuple, to_canonical_tuple,
    )
    g_cur = attach_quality_epilogue(_router_graph(), MANIFEST)
    ann = dict(g_cur.annotations)
    pc = from_canonical_tuple(ann[PRECISION_CONTRACT_KEY])
    for new_f in ("router_weight_dtype", "router_compute_dtype", "router_accum_dtype",
                  "router_logits_dtype", "router_score_dtype", "router_topk_dtype",
                  "allow_bf16_router_weights"):
        pc.pop(new_f)
    ann[PRECISION_CONTRACT_KEY] = to_canonical_tuple(pc)
    g_legacy = replace(g_cur, annotations=tuple(ann.items()))
    assert verify_quality_epilogue(g_legacy).ok
    # Partially missing current contract still rejected.
    pc["router_weight_dtype"] = "f32"
    ann[PRECISION_CONTRACT_KEY] = to_canonical_tuple(pc)
    with pytest.raises(VerificationError, match="invalid fields"):
        verify_quality_epilogue(replace(g_cur, annotations=tuple(ann.items())))


def test_review_p1_9_and_p2_4_metal_bf16_optin_and_all_layers():
    raw = dict(
        model_type="qwen3_moe", architectures=["Qwen3MoeForCausalLM"], hidden_size=2048,
        intermediate_size=6144, moe_intermediate_size=768, num_hidden_layers=2,
        num_attention_heads=32, num_key_value_heads=4, head_dim=128, num_experts=128,
        num_experts_per_tok=8, norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[],
        vocab_size=151936, tie_word_embeddings=False, max_position_embeddings=40960,
        rms_norm_eps=1e-6, rope_theta=1e6, quantization=dict(bits=4, group_size=64),
    )
    base_t = {
        "model.embed_tokens.weight": (None, {"dtype": "U32"}),
        "lm_head.weight": (None, {"dtype": "U32"}),
    }
    # BF16 router checkpoint rejected unless caller explicitly sets allow_bf16_router_weights=True.
    bf16_t = dict(base_t, **{
        "model.layers.0.mlp.gate.weight": (None, {"dtype": "BF16"}),
        "model.layers.1.mlp.gate.weight": (None, {"dtype": "BF16"}),
    })
    with pytest.raises(ValueError, match="allow_bf16_router_weights=True"):
        _config(raw, bf16_t)
    assert _config(raw, bf16_t, allow_bf16_router_weights=True).router_dtype == "BF16"

    # Layer 0 F32 + layer 1 U32 must be rejected by _config!
    mixed_t = dict(base_t, **{
        "model.layers.0.mlp.gate.weight": (None, {"dtype": "F32"}),
        "model.layers.1.mlp.gate.weight": (None, {"dtype": "U32"}),
    })
    with pytest.raises(ValueError, match="layer"):
        _config(raw, mixed_t)

